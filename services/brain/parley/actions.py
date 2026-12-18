"""Client-declared actions and the decision pass (docs/PROTOCOL.md, Actions). Stdlib only.

A client declares what its character can do ("sit_down", "wave"), each with a description for
the model and optional rules:

  when      a flag expression (chatstate); the action is eligible only while it holds
  once      it fires at most once per chat (stored, so a reconnect to the chat keeps it)
  cooldown  seconds after it fired during which it is not eligible (stored too)
  flags     {set, clear}, as `flags.set` takes them, applied on the server when it fires
  note      a line added to the history when it fires ("{{char}} sits down."), so the model
            knows it happened
  role      in a chat with several characters: the binding role of the one who can do it. Only
            that character's replies get it in their decision pass; without it, any character's do

The decision pass: after a reply's text is complete, one short LLM request picks at most one
eligible action. It stands by itself: the eligible actions as "name: description", what the reply
answers (the user's lines since the character last spoke, or the events) and the reply. A GBNF
grammar limits the answer to "none" or one of the names; an endpoint that refuses grammars
answers in plain text, and only an exact name counts.

Speech timing (`at_chunk`): the action goes with the reply chunk that shares the most word stems
with the action's name, description and note (`speech_chunk`), so a client can play it while that
sentence is spoken. No extra LLM request.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .chatstate import Flags, FlagExprError, StateError, compile_flag_expr
from .prompt import macros

NAME_RE = re.compile(r"[a-z0-9_.-]{1,40}")
MAX_ACTIONS = 32
MAX_DESCRIPTION = 200
MAX_NOTE = 500
NONE = "none"                   # the decision pass's answer when no action fits (a reserved name)
KINDS = ("reply", "react", "continue", "say", "follow_up")   # the turns a decision pass follows (not the greeting or narration)
MAX_TOKENS = 16                 # the decision pass's answer: one name
DECIDE_MARK = "[Action check]"
EXCHANGE_MARK = "Now this exchange:"
# Asked by itself, without the conversation: a long history drowned the question. On the same 18 lines
# the model got 6 right with the whole prompt in front of it, 18 like this (docs/ARCHITECTURE.md, Actions).
DECIDE_INSTRUCTION = """{mark} Pick the action that goes with an exchange between {user} and {char}, or "none" when it is just talk.

What {char} can do now:
{actions}
none: just talk, praise, feelings or questions; nothing new is asked for or announced

How to pick, with other actions as examples: "Wave at me" -> wave. "Sit down, will you?" -> sit_down. "You have a lovely voice." -> none.

{exchange_mark}
{exchange}
The action {char} does now (its name only, or none):"""
_LISTED_RE = re.compile(r"^([a-z0-9_.-]{1,40}): ", re.MULTILINE)


class ActionError(ValueError):
    """A bad `actions.declare`; the text names the action."""


@dataclass
class Action:
    name: str
    description: str
    when: str = ""
    once: bool = False
    cooldown: float = 0.0
    set_flags: list = field(default_factory=list)
    clear_flags: list = field(default_factory=list)
    note: str = ""
    test: object = None             # the compiled `when`: set of flag names -> bool
    role: str = ""                  # the binding role of the character who can do it ("": any)

    def eligible(self, flags, fired: dict | None, now: float) -> bool:
        """Whether it may fire now. `flags`: the active flag names; `fired`: its {"count",
        "last"} in this chat, or None if it never fired there."""
        if fired:
            if self.once and fired.get("count"):
                return False
            if self.cooldown and now < fired.get("last", 0.0) + self.cooldown:
                return False
        test = self.test or compile_flag_expr(self.when)
        return bool(test(set(flags)))

    def ready_at(self, fired: dict | None) -> float | None:
        """When its cooldown ends (Unix time), if it is cooling down after firing; else None."""
        if fired and self.cooldown and not (self.once and fired.get("count")):
            return fired.get("last", 0.0) + self.cooldown
        return None


def _what(index: int, raw) -> str:
    name = raw.get("name") if isinstance(raw, dict) else None
    return f"Action '{name[:40]}'" if isinstance(name, str) and name else f"Action {index + 1}"


def parse_action(raw, index: int = 0) -> Action:
    """One declared action from a client. Raises ActionError, naming the action."""
    what = _what(index, raw)
    if not isinstance(raw, dict):
        raise ActionError(f"{what} must be an object {{name, description, when?, once?, cooldown?, flags?, note?, "
                          "role?}}.")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ActionError(f"{what}: 'name' is 1-40 characters of a-z, 0-9, _ . and - (lower case).")
    if name == NONE:
        raise ActionError(f"{what}: 'none' is reserved (it is the answer when no action fits).")
    description = raw.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ActionError(f"{what}: 'description' is required: what the action is and when it fits.")
    description = " ".join(description.split())
    if len(description) > MAX_DESCRIPTION:
        raise ActionError(f"{what}: 'description' is longer than {MAX_DESCRIPTION} characters.")
    when = raw.get("when")
    if when is None:
        when = ""
    if not isinstance(when, str):
        raise ActionError(f"{what}: 'when' is a flag expression (a string).")
    try:
        test = compile_flag_expr(when)
    except FlagExprError as e:
        raise ActionError(f"{what}: 'when': {e}.") from None
    once = raw.get("once", False)
    if once is None:
        once = False
    if not isinstance(once, bool):
        raise ActionError(f"{what}: 'once' must be true or false.")
    cooldown = raw.get("cooldown", 0)
    if cooldown is None:
        cooldown = 0
    if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) or not math.isfinite(cooldown) \
            or cooldown < 0:
        raise ActionError(f"{what}: 'cooldown' is a number of seconds, 0 or more.")
    flags = raw.get("flags")
    if flags is None:
        flags = {}
    if not isinstance(flags, dict) or set(flags) - {"set", "clear"}:
        raise ActionError(f"{what}: 'flags' is {{set: [...], clear: [...]}}, as flags.set takes them.")
    set_flags, clear_flags = flags.get("set") or [], flags.get("clear") or []
    try:
        Flags().apply(set_flags, clear_flags)       # the same checks flags.set makes, on a scratch set
    except StateError as e:
        raise ActionError(f"{what}: 'flags': {e}.") from None
    note = raw.get("note")
    if note is None:
        note = ""
    if not isinstance(note, str):
        raise ActionError(f"{what}: 'note' must be a string.")
    note = note.strip()
    if len(note) > MAX_NOTE:
        raise ActionError(f"{what}: 'note' is longer than {MAX_NOTE} characters.")
    role = raw.get("role")
    if role is None:
        role = ""
    if not isinstance(role, str) or len(role.strip()) > 40:
        raise ActionError(f"{what}: 'role' is a binding role of the chat (a string of at most 40 characters).")
    return Action(name, description, when.strip(), once, float(cooldown), list(set_flags), list(clear_flags),
                  note, test, role.strip())


def parse_actions(raw) -> list[Action]:
    """The `actions` list of an `actions.declare`. Raises ActionError."""
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ActionError("'actions' is a list of {name, description, when?, once?, cooldown?, flags?, note?, role?}.")
    if len(raw) > MAX_ACTIONS:
        raise ActionError(f"At most {MAX_ACTIONS} actions can be declared.")
    out, seen = [], set()
    for i, item in enumerate(raw):
        action = parse_action(item, i)
        if action.name in seen:
            raise ActionError(f"Action '{action.name}' is declared twice.")
        seen.add(action.name)
        out.append(action)
    return out


# ---- the decision pass ------------------------------------------------------------------

def grammar(names) -> str:
    """A GBNF grammar (llama.cpp) whose only sentences are "none" and the given names."""
    return "root ::= " + " | ".join(f'"{n}"' for n in [NONE, *names])


def one_line(text: str, limit: int = 300) -> str:
    """`text` on one line, cut at `limit` characters."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def decision_messages(answered: list[str], reply: str, actions: list[Action], char: str, user: str) -> list[dict]:
    """The decision pass's request, one user message: the available actions, what the reply answers
    (the user's lines, or what happened) and the reply."""
    listed = "\n".join(f"{a.name}: {one_line(macros(a.description, char, user))}" for a in actions)
    exchange = "\n".join([*answered, f'{char} {"answers" if answered else "says"}: "{one_line(reply)}"'])
    return [{"role": "user", "content": DECIDE_INSTRUCTION.format(
        mark=DECIDE_MARK, exchange_mark=EXCHANGE_MARK, user=user, char=char, actions=listed, exchange=exchange)}]


def listed_actions(instruction: str) -> list[str]:
    """The action names a decision instruction lists (the fake LLM reads them)."""
    if DECIDE_MARK not in instruction:
        return []
    body = instruction.split(DECIDE_MARK, 1)[1].rpartition(EXCHANGE_MARK)[0]
    return [m.group(1) for m in _LISTED_RE.finditer(body) if m.group(1) != NONE]


def pick(answer: str, names) -> str | None:
    """The action an answer names: exactly one of `names` (case, whitespace, quotes and a final
    full stop aside), else None ("none", or anything else)."""
    text = (answer or "").strip().strip("\"'`*").strip().rstrip(".!").strip().lower()
    return text if text != NONE and text in set(names) else None


# ---- speech timing (at_chunk) ----------------------------------------------------------------

STOP_WORDS = frozenset("""
the and but for nor with from into onto upon over under about after before again then than
are was were been being this that these those there here its not yes does did doing done
have has had having will would can could should may might must shall
you your yours she her hers him his they them their theirs our ours who whom whose
what which when where why how all any some just now very too also only own same other such
each more most let out off while once both even still yet really quite one
""".split())
_MACRO_RE = re.compile(r"\{\{\s*(?:char|user)\s*\}\}|<BOT>|<USER>", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W\d_]+")         # letters only


def stem(word: str) -> str:
    """A crude stem of a lower-case word: one trailing "ing", "ed", "es" or "s" goes (the stem keeps
    3 letters at least), then a doubled final consonant ("sitt" -> "sit") and a final "e" ("wave" ->
    "wav"), so "wave", "waves", "waved" and "waving" all give "wav"."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[:-len(suffix)]
            break
    if len(word) >= 4 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    if len(word) >= 4 and word.endswith("e"):
        word = word[:-1]
    return word


def stems(text: str) -> set[str]:
    """The word stems of a text: lower case, letters only, words of 3 letters or more, stop words
    and {{char}}/{{user}} left out."""
    words = _WORD_RE.findall(_MACRO_RE.sub(" ", text or "").lower())
    return {stem(w) for w in words if len(w) >= 3 and w not in STOP_WORDS}


def speech_chunk(action: Action, chunks: list[str]) -> int | None:
    """`at_chunk` for an action that follows a reply: the index of the chunk (of `chunks`, the
    reply's chunk texts in order) that shares the most word stems with the action's name (split
    at "_"), description and note. Ties go to the earliest chunk. None (play it at once) when no
    chunk shares a stem, or the reply has fewer than 2 chunks."""
    if len(chunks) < 2:
        return None
    words = stems(" ".join((action.name.replace("_", " "), action.description, action.note)))
    best, best_shared = None, 0
    for index, text in enumerate(chunks):
        shared = len(words & stems(text))
        if shared > best_shared:
            best, best_shared = index, shared
    return best
