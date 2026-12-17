"""How a character feels about the user in one chat, and how an exchange changes it. Stdlib only.

After a reply, one short LLM request (the attitude check, beside the turn like the action decision pass)
answers two questions about what the user just said or did:

  act      what it does to the character, whatever the tone: hurtful, unkind, neutral, kind, generous
  manner   how this character, with this personality, takes the way it was said: hates ... loves

The code turns the two into points. One question ("does this change how they feel, -3 to +3?") did worse:
a character who likes plain talk took insults and lies as a plus (docs/ARCHITECTURE.md, Attitude). So the
manner decides for everything neutral, such as a firm order, and can never make up for a hurtful act.

The score runs from -100 to 100 and starts at 0, or at the character's `attitude_start`. It is kept in the
meta of the message it was judged after ({"score", "points", "why"}), so deleting a message (rollback,
regenerate) takes its effect back. From LEVELS on, a line in the prompt's tail says how the character feels.

In a group chat each character has their own: the main character's under the meta's `attitude`, every other
one's under `attitudes`, keyed by the character's id as a string (its "slot"; None is the main character).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .chunker import display_text
from .prompt import macros, truncate_tokens
from .temperament import DEFAULT

KINDS = ("reply", "react")              # the turns that answer something the user said or did
ATTITUDE_MARK = "[Attitude check]"
MOMENT_MARK = "The moment:"
ACTS = {"hurtful": -22, "unkind": -8, "neutral": 0, "kind": 5, "generous": 14}
MANNERS = {"hates": -10, "dislikes": -4, "indifferent": 0, "likes": 4, "loves": 9}
LIMIT = 100
NOTABLE = 4                             # points from which a change is worth a reason in the prompt
REASONS = 3                             # how many reasons the prompt carries
MAX_TOKENS = 48
TEXT_MAX = 300                          # characters in a card's wins_over and puts_off

# (from this score on, the level's name, what the prompt says)
LEVELS = [
    (65, "devoted", "{char} adores {user} by now: full trust, and {char} goes out of {char}'s way for {user}"),
    (35, "fond", "{char} has grown really fond of {user}: relaxed, generous, glad of the company"),
    (12, "warm", "{char} is warming to {user}: more open and readier to smile than at first"),
    (-11, "neutral", ""),
    (-34, "annoyed", "{char} is put off by {user}: less open and less patient than at first"),
    (-64, "cold", "{char} is angry with {user}: short, guarded, and not about to forget it"),
    (-LIMIT, "hostile", "{char} has had it with {user}: no patience and no favours, and it would take a lot to make up for it"),
]

INSTRUCTION = """{mark} How does a moment change what {char} thinks of {user}? Two separate questions.

{who}

{moment_mark}
{moment}

act: what {user}'s words or deeds do to {char}, whatever the tone.
- hurtful: an insult, contempt, a lie, a broken promise, a threat
- unkind: brushing {char} off, blaming, not caring; also owning up to new harm, such as breaking or losing something of {char}'s, even with a quick sorry
- neutral: questions, requests, news, opinions, orders, disagreement, small talk
- kind: thanks, praise, care, an apology for something from before, doing {char} a small favour
- generous: real help, loyalty or a sacrifice for {char}

manner: how {char}, with exactly this personality, takes the way {user} speaks or acts. The same tone can win one person over and annoy another.
- loves or likes: it is the way {char} respects or enjoys
- indifferent: an everyday way of talking, or a question or remark that isn't personal
- dislikes or hates: it is what {char}'s personality can't stand

Answer on one line, like these about other people:
{user} asked the way; act: neutral; manner: indifferent
{user} mocked the song she wrote; act: hurtful; manner: hates
{user} ordered the soldier to hurry; act: neutral; manner: likes"""
_ANSWER_RE = re.compile(r"\s*(?P<why>[^\n;]{2,120}?)\s*;\s*act:\s*(?P<act>[a-z]+)\s*;\s*manner:\s*(?P<manner>[a-z]+)", re.I)


@dataclass
class Attitude:
    score: int = 0
    points: int = 0         # the last change
    why: str = ""           # what it was for
    reasons: tuple = ()     # the latest notable ones, oldest first

    def to_dict(self) -> dict:
        return {"score": self.score, "level": level(self.score), "change": self.points, "why": self.why}


def extension(card: dict) -> dict:
    ext = ((card or {}).get("extensions") or {}).get("parley")
    return ext if isinstance(ext, dict) else {}


def start_score(card: dict) -> int:
    value = extension(card).get("attitude_start")
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    return clamp(value) if ok else 0


def clamp(score) -> int:
    return max(-LIMIT, min(LIMIT, round(score)))


def level(score: int) -> str:
    return next(name for floor, name, _ in LEVELS if score >= floor)


def entry(meta: dict | None, slot: str | None = None) -> dict | None:
    """The attitude a message's meta keeps for a character: the main one's (slot None) or another's."""
    meta = meta or {}
    found = meta.get("attitude") if slot is None else (meta.get("attitudes") or {}).get(slot)
    return found if isinstance(found, dict) else None


def with_entry(meta: dict | None, slot: str | None, value: dict) -> dict:
    """A copy of a message's meta that keeps `value` for the character of `slot`."""
    meta = dict(meta or {})
    if slot is None:
        meta["attitude"] = value
    else:
        meta["attitudes"] = dict(meta.get("attitudes") or {}, **{slot: value})
    return meta


def current(messages: list[dict], card: dict, slot: str | None = None) -> Attitude:
    """The attitude after the newest of `messages` (oldest first) that carries one for this character."""
    out, reasons = Attitude(start_score(card)), []
    for m in messages:
        a = entry(m.get("meta"), slot)
        if isinstance(a, dict):
            out = Attitude(clamp(a.get("score") or 0), int(a.get("points") or 0), str(a.get("why") or ""))
            if a.get("set"):
                reasons = []            # set by hand: what came before no longer explains it
            elif abs(out.points) >= NOTABLE and out.why:
                reasons.append(out.why)
    out.reasons = tuple(reasons[-REASONS:])
    return out


def unjudged(messages: list[dict], user: str, slot: str | None = None) -> list[dict]:
    """What the user said and did since this character's last attitude check (a check that a new turn
    stopped is made up for by the next one), oldest first; at most 4. An event counts only when it names
    the user: asked about the rain, the model invents something kind the user did."""
    named = re.compile(rf"\b({re.escape(user)}|user|player)\b", re.I)
    out = []
    for m in reversed(messages):
        if entry(m.get("meta"), slot) is not None:
            break
        text = str(m.get("text") or "").strip()
        if text and (m["role"] == "user" or m["role"] == "event" and named.search(text)):
            out.append(m)
    return out[:4][::-1]


# ---- the check --------------------------------------------------------------------------

def grammar(user: str) -> str:
    """A GBNF grammar (llama.cpp) for the answer's one line."""
    name = re.sub(r'["\\\n]', "", user)
    words = lambda names: " | ".join(f'"{n}"' for n in names)      # noqa: E731
    return (f'root ::= "{name} " [^\\n";:]{{4,70}} "; act: " ({words(ACTS)}) "; manner: " ({words(MANNERS)})')


def check_messages(card: dict, char: str, user: str, moments: list[dict]) -> list[dict]:
    """The check's request, one user message: who the character is, and what the user said or did."""
    m = lambda text: macros(str(text or ""), char, user).strip()    # noqa: E731
    ext = extension(card)
    who = [truncate_tokens(m(card.get("description")), 400)]
    for label, text in (("personality", card.get("personality")), ("soft spot: what wins them over", ext.get("wins_over")),
                        ("sore spot: what puts them off", ext.get("puts_off"))):
        if m(text):
            who.append(f"{char}'s {label}: {truncate_tokens(m(text), 200)}")
    lines = []
    for x in moments:
        text = " ".join(m(x["text"]).split())[:400]
        lines.append(f'{user} said: "{display_text(text)}"' if x["role"] == "user" else f"What happened: {text}")
    return [{"role": "user", "content": INSTRUCTION.format(
        mark=ATTITUDE_MARK, moment_mark=MOMENT_MARK, char=char, user=user,
        who="\n".join(p for p in who if p) or f"{char} is a person with a will of their own.", moment="\n".join(lines))}]


def parse(answer: str) -> tuple[int, str] | None:
    """(points, why) of an answer, or None when it isn't one."""
    found = _ANSWER_RE.match(answer or "")
    if not found or found["act"].lower() not in ACTS or found["manner"].lower() not in MANNERS:
        return None
    return points(found["act"].lower(), found["manner"].lower()), " ".join(found["why"].split()).rstrip(".,")


def reason(why: str, moments: list[dict], char: str, user: str) -> str:
    """What to remember it by: the model's words for something said, an event's own words for a deed (the
    model adds things that didn't happen)."""
    if any(x["role"] == "user" for x in moments):
        return why
    text = " ".join(macros(str(moments[-1]["text"]), char, user).split()).rstrip(".")
    return text if len(text) <= 120 else text[:120].rsplit(" ", 1)[0] + "…"


def points(act: str, manner: str) -> int:
    a, m = ACTS[act], MANNERS[manner]
    if a < 0 and m > 0:
        return a // 2           # said in a way they like: it hurts less, but it hurts
    return a + m


def swung(by: int, swing: float) -> int:
    """A change as big as the character's temperament makes it, and never lost altogether."""
    return round(by * swing) or (by > 0) - (by < 0)


def moved(score: int, by: int) -> int:
    """The score after a change. The further out it is, the less it takes it further; the way back is full."""
    if score * by > 0:
        by = round(by * (1 - abs(score) / 140)) or (1 if by > 0 else -1)
    return clamp(score + by)


# ---- the prompt ------------------------------------------------------------------------------

def prompt_line(state: Attitude, char: str, user: str, shows: str = DEFAULT.shows) -> str:
    """The line for the prompt's tail; "" while the character feels neutral."""
    text = next(text for floor, _, text in LEVELS if state.score >= floor)
    if not text:
        return ""
    why = f" It comes from this: {'; '.join(state.reasons)}." if state.reasons else ""
    return f"{text.format(char=char, user=user)}.{why} {shows.format(char=char)}"
