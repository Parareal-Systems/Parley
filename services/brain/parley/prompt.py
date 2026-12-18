"""Prompt assembly with a cache-stable layout (docs/ARCHITECTURE.md, Prompt layout). Stdlib only.

llama.cpp reuses its KV cache for everything up to the first token that differs from the
previous request, so the prompt is ordered from "never changes" to "changes every turn":

  1. static system block: role-play frame, style and output rules, emotion-tag vocabulary
  2. character card, user persona, scenario text (the card's, then the chat's scenario setting),
     example dialogue
  3. lore entries (the card's, then the scenario's, each in a stable order), then the long-term
     summary; then contexts the client pinned to position "system"
  4. recent history, as many messages as the budget allows (newest kept first), without the
     character's lines that repeat one of its last few word for word (the first one stays)
  5. volatile tail: time floored to 15 minutes, active contexts, coalesced events not yet in
     history, one-off instructions (continue, a prompted `say`, new words after a repeat),
     post-history instructions (a narrator turn has the narrator's instruction instead)

1-3 are the system block. 4 becomes user/assistant messages. 5 is appended to the last
user message (or sent as a final user message when history ends with the character), so a
change in the tail never invalidates the cached history above it.

Where the system block goes depends on `system_role`:
  "merge"  (default) it opens the FIRST user turn and no "system" message is sent. For chat
           templates without a system role, such as Mistral v3 Tekken.
           Mistral's own templates would put a system message into the LAST user turn, which
           changes every turn and defeats the prompt cache; at the start of the first turn it is
           the same leading text in every request.
  "native" a real system message, for templates that have one.

The messages alternate strictly user / assistant / user ... and end with the user:
consecutive messages with the same role are merged (narration, notes and events are user-side
lines), and history never starts with the assistant. Several templates (Mistral, Gemma)
reject anything else.

A group chat (more than one character in `cast`) has one prompt whoever speaks, but for its tail:
the system block holds every character's card under GROUP_FRAME, the history labels every
character's line with its name ("Ada: …"), and the tail says whose turn it is and how that
character tags emotions. So the cached prefix holds across speakers; {{char}} above the tail is
the main character (cast[0]), in the tail the one who speaks.

Token counts are estimates: about 4 characters per token.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from . import temperament
from .chunker import display_text, history_text, strip_labels

MESSAGE_OVERHEAD = 4        # tokens a chat template adds around each message, roughly
MARGIN = 10                 # a tenth of the context is left free: the estimates run 5-10 % low on short lines
DROP_STEP = 8               # old lines leave the prompt an 8th of the context at a time
TAIL_MARK = "(Stage notes for the next reply, not spoken aloud:"
OPENER = "(The conversation begins.)"
CONTINUE_INSTRUCTION = "Continue speaking as {{char}}, carrying on from your last line without repeating it."
# One-off instructions for a turn the client asked for (event routes `say` and `narrate`). They go in
# the volatile tail and are never stored in the history.
SAY_MARK = "talks about the following"
SAY_INSTRUCTION = "In this reply, {{char}} " + SAY_MARK + ", in their own words: {text}"
NARRATE_MARK = "narrate the following"
NARRATE_INSTRUCTION = ("For this one turn you are the narrator, not {{char}}: " + NARRATE_MARK + " in one or two "
                       "sentences, in the third person and the present tense: {text}\n"
                       "Write only the narration. Never speak as {{char}} or {{user}}: no dialogue, no quotes, "
                       "no emotion tags, no name label.")
# Reply loops: a model that sees one of its lines a few times may copy it into every reply. A line of the
# character's that repeats one of its last REPEAT_WINDOW lines word for word is left out of the history,
# and a reply that is one of them again, or the start of one, is written again once with this note
# (turns.ChatRuntime._run_turn).
REPEAT_WINDOW = 6
REPEAT_MARK = "say something new, in other words"
REPEAT_INSTRUCTION = "This time don't repeat a line {{char}} has already said: " + REPEAT_MARK + "."
DEFAULT_EMOTIONS = ["neutral", "happy", "sad", "angry", "surprised", "worried", "playful", "tender",
                    "laughing", "whispering"]

DEFAULT_FRAME = """You are {{char}}, talking with {{user}} in a live, spoken role-play conversation. Stay in character at all times and never mention being an AI or a language model.

Your words are turned into speech, so write only what {{char}} says out loud:
- no narration, no actions or stage directions in asterisks, no emoji, no lists, no markdown;
- natural spoken sentences, contractions welcome;
- usually {max_sentences} short sentences or fewer, unless {{user}} asks for more;
- no name label: never start with "{{char}}:".

Talk like a real person in the middle of a conversation, not like a host or an assistant:
- answer what {{user}} just said; a short line like "yeah" or "why" is about what came right before it;
- bring in {{char}}'s own life, opinions and memories, with particular details instead of general remarks;
- let the length follow the moment: sometimes a few words are enough;
- no stock phrases, no summing up what {{user}} feels, and don't begin replies the same way.

{tagging}{laughing} Tags: {emotions}."""
# A group chat's frame (more than one character in `cast`): the same whoever speaks, so the tail says whose turn
# it is, and carries that character's tagging rule and tags.
GROUP_FRAME = """You play {names} in a live, spoken role-play conversation with {{user}}. Each reply is one character's turn, and the note at the end says whose. Stay in character at all times and never mention being an AI or a language model.

Your words are turned into speech, so write only what that character says out loud:
- no narration, no actions or stage directions in asterisks, no emoji, no lists, no markdown;
- natural spoken sentences, contractions welcome;
- usually {max_sentences} short sentences or fewer, unless {{user}} asks for more;
- only that one character's words: no name label, and never another character's lines.

Talk like real people in the middle of a conversation, not like hosts or assistants:
- answer what was just said; a short line like "yeah" or "why" is about what came right before it;
- each character brings in their own life, opinions and memories, with particular details instead of general remarks;
- let the length follow the moment: sometimes a few words are enough;
- no stock phrases, no summing up what {{user}} feels, and don't begin replies the same way."""
# A group reply that began with another character's name label is written again once with this note
OWN_WORDS_MARK = "own words, with no name label"
OWN_WORDS_INSTRUCTION = "Write only {{char}}'s " + OWN_WORDS_MARK + ", and never another character's lines."
# A follow-up (a second character answers the first before the user speaks again): one turn, in the tail
FOLLOW_MARK = "answers what"
FOLLOW_INSTRUCTION = "{{char}} " + FOLLOW_MARK + " {name} just said."
# Only for characters whose emotions include it: Breeze voices speak the tag as a real laugh
LAUGHING_NOTE = " [laughing] makes {{char}} laugh out loud, so keep it for something truly funny."

DEFAULT_INSTRUCTION = "Reply as {{char}} with spoken words only."


def estimate_tokens(text: str) -> int:
    return (len(text) + 3) // 4 if text else 0


def macros(text: str, char: str, user: str) -> str:
    """Card macros: {{char}} / {{user}} (any case) and the older <BOT> / <USER>."""
    if not text:
        return ""
    text = re.sub(r"\{\{\s*char\s*\}\}", lambda _: char, text, flags=re.I)
    text = re.sub(r"\{\{\s*user\s*\}\}", lambda _: user, text, flags=re.I)
    return text.replace("<BOT>", char).replace("<USER>", user)


def truncate_tokens(text: str, tokens: int, keep_end: bool = False) -> str:
    """Cut `text` to about `tokens` tokens at a word boundary, marking the cut with "…"."""
    limit = max(0, tokens * 4 - 1)
    if len(text) <= tokens * 4:
        return text
    if keep_end:
        cut = text[-limit:]
        space = cut.find(" ")
        return "…" + (cut[space + 1:] if 0 <= space < 40 else cut)
    cut = text[:limit]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit - 40 else cut) + "…"


def line_words(text: str) -> tuple[str, ...]:
    """A line's words, to spot a repeat: lower case, without emotion tags, directions, markup or punctuation."""
    return tuple(re.findall(r"\w+", display_text(text).lower().replace("'", "").replace("\u2019", "")))


def join_names(names) -> str:
    """"Wren", "Wren and Ada", "Wren, Ada and Bea"."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def follow_instruction(name: str) -> str:
    """The tail instruction for a follow-up: the character answers what `name` just said."""
    return FOLLOW_INSTRUCTION.replace("{name}", name)


def say_instruction(text: str) -> str:
    """The tail instruction for a prompted `say`: the character speaks about `text`."""
    return SAY_INSTRUCTION.replace("{text}", " ".join(str(text).split()))


def narrate_instruction(text: str) -> str:
    """The closing instruction for a narrator turn: one or two sentences of narration about `text`."""
    return NARRATE_INSTRUCTION.replace("{text}", " ".join(str(text).split()))


def floor_time(now: datetime, minutes: int = 15) -> datetime:
    return now.replace(minute=now.minute - now.minute % minutes, second=0, microsecond=0)


def select_lore(book, scan_text: str) -> list[str]:
    """Card `character_book` entries that apply: constant ones, plus those whose keys appear
    in `scan_text`. Returned in a stable order (insertion_order, then position in the book)."""
    if not isinstance(book, dict):
        return []
    picked = []
    haystack = scan_text.lower()
    for position, entry in enumerate(book.get("entries") or []):
        if not isinstance(entry, dict) or entry.get("enabled") is False:
            continue
        content = str(entry.get("content") or "").strip()
        if not content:
            continue
        keys = [str(k) for k in (entry.get("keys") or []) if str(k).strip()]
        if entry.get("case_sensitive"):
            hit = any(k in scan_text for k in keys)
        else:
            hit = any(k.lower() in haystack for k in keys)
        if entry.get("constant") or hit:
            order = entry.get("insertion_order")
            picked.append((order if isinstance(order, (int, float)) else 0, position, content))
    picked.sort(key=lambda p: (p[0], p[1]))
    return [content for _, _, content in picked]


@dataclass
class Budgets:
    context: int = 8192
    system: int = 1500      # frame + card + persona + scenario + examples
    lore: int = 800
    summary: int = 500
    tail: int = 600
    reply: int = 200        # reserved for the answer

    @classmethod
    def from_settings(cls, s, holds: int | None = None) -> "Budgets":
        """`holds`: the model's own context, when it is known."""
        return cls(context=s.context_for(holds), system=s.budget_system, lore=s.budget_lore,
                   summary=s.budget_summary, tail=s.budget_tail, reply=s.llm_max_tokens)

    @property
    def prompt(self) -> int:
        """What the prompt may take: the context without the answer and a margin, since the counts
        are estimates and a request over the context is refused."""
        return self.context - self.reply - self.context // MARGIN


@dataclass
class Prompt:
    messages: list[dict]                        # the OpenAI chat-completions "messages" list
    stats: dict = field(default_factory=dict)   # estimated tokens per part, what was cut

    def to_dict(self):
        return {"messages": self.messages, "stats": self.stats}


# How non-dialogue history lines read to the model. They are sent on the user side.
LINE_FORMATS = {
    "note": "({text})",
    "narration": "(Narrator: {text})",
    "event": "({text})",
    "system": "(System: {text})",
}


class PromptBuilder:
    def __init__(self, budgets: Budgets | None = None, frame: str = DEFAULT_FRAME, system_role: str = "merge"):
        if system_role not in ("merge", "native"):
            raise ValueError("system_role is 'merge' or 'native'")
        self.budgets = budgets or Budgets()
        self.frame = frame
        self.system_role = system_role

    def build(self, *, card: dict, user_name: str, history: list[dict], persona: str = "",
              scenario: str = "", summary: str = "", contexts: list[dict] = (), events: list[str] = (),
              instruction: str = "", now: datetime | None = None, max_sentences: int = 3,
              lore: list[str] | None = None, scenario_lore: dict | None = None, closing: str = "",
              attitude: str = "", cast: list[dict] = ()) -> Prompt:
        """Assemble the messages for the next reply.

        card       Character Card V2 fields (name, description, personality, scenario,
                   mes_example, system_prompt, post_history_instructions, character_book,
                   extensions)
        history    [{role: user|char|note|narration|event|system, text, sender?, id?}], oldest first.
                   For the character, pass what the user actually heard. With ids, stats
                   say which message the kept history starts at (`first_kept_id`).
        scenario   the chat's scenario setting, shown after the card's own scenario field
        contexts   [{key, text, position: "system"|"tail"}] already filtered to the active ones
        events     coalesced event lines not yet in history
        instruction  an extra instruction for this turn (e.g. CONTINUE_INSTRUCTION, say_instruction)
        lore       entries to use; None = select them from the card's character_book, then
                   from `scenario_lore` (a character_book too), by the same keyword rules
        closing    replaces the closing instruction (the card's post-history instructions, or the
                   default) for this turn only: the narrator's (narrate_instruction)
        attitude   how the character feels about the user (attitude.prompt_line), for the tail
        cast       a group chat: every character's card, the main character's first, `card` being the
                   one who speaks. Its system block holds them all (each card's own system prompt and
                   usual situation are left out, but the main character's situation), and only the tail
                   depends on who speaks (module docstring)
        """
        b = self.budgets
        cast = [c for c in cast if isinstance(c, dict)]
        group = len(cast) > 1
        members = cast if group else [card]
        char = str(card.get("name") or "Character")             # who speaks
        user = user_name or "User"
        m = lambda text: macros(text, char, user).strip()  # noqa: E731
        main_name = str(members[0].get("name") or "Character")
        # above the tail of a group prompt {{char}} is the main character, whoever speaks
        ms = (lambda text: macros(text, main_name, user).strip()) if group else m  # noqa: E731
        stats = {"truncated": []}
        if group:
            stats["speaker"] = char

        # 1 + 2: frame, cards, persona, scenario, examples
        temper = temperament.of(card)
        emotions = ((card.get("extensions") or {}).get("parley") or {}).get("emotions")
        vocabulary = list(emotions) if isinstance(emotions, dict) and emotions else DEFAULT_EMOTIONS
        tags = (("{tagging}{laughing} Tags: {emotions}.")
                .replace("{tagging}", temper.tagging)
                .replace("{laughing}", LAUGHING_NOTE if "laughing" in vocabulary else "")
                .replace("{emotions}", ", ".join(f"[{e}]" for e in vocabulary)))
        if group:
            names = [str(c.get("name") or "Character") for c in members]
            frame = GROUP_FRAME.replace("{names}", join_names(names)).replace("{max_sentences}", str(max_sentences or 3))
        else:
            frame = self.frame.replace("{max_sentences}", str(max_sentences or 3)) \
                              .replace("{tagging}", temper.tagging) \
                              .replace("{laughing}", LAUGHING_NOTE if "laughing" in vocabulary else "") \
                              .replace("{emotions}", ", ".join(f"[{e}]" for e in vocabulary))
            if str(card.get("system_prompt") or "").strip():
                # Card V2: the card's system prompt replaces ours; {{original}} pulls ours back in
                frame = re.sub(r"\{\{\s*original\s*\}\}", lambda _: frame, str(card["system_prompt"]), flags=re.I)
        frame = ms(frame)
        card_parts, example_parts = [], []
        for member in members:
            name = str(member.get("name") or "Character")
            mc = lambda text, n=name: macros(text, n, user).strip()  # noqa: E731
            if mc(member.get("description", "")):
                card_parts.append(f"## {name}\n{mc(member['description'])}")
            if mc(member.get("personality", "")):
                card_parts.append(f"{name}'s personality: {mc(member['personality'])}")
            nature = temperament.of(member).nature
            if nature:
                card_parts.append(f"{name}'s temperament: {mc(nature)}")
            example = mc(re.sub(r"<START>\s*", "", str(member.get("mes_example") or ""), flags=re.I))
            if example:
                example_parts.append(example)
        if ms(persona):
            card_parts.append(f"## {user}\n{ms(persona)}")
        scene = "\n\n".join(p for p in (ms(members[0].get("scenario", "")), ms(scenario)) if p)
        if scene:
            card_parts.append(f"## Scenario\n{scene}")
        examples = "\n\n".join(example_parts)
        card_text = "\n\n".join(card_parts)
        examples_text = f"## Example dialogue (style only; these did not happen)\n{examples}" if examples else ""

        # a group gets a system budget per character, up to half of what the prompt may take
        system_budget = min(b.system * len(members), max(b.system, b.prompt // 2)) if group else b.system
        sys_tokens = estimate_tokens(frame) + estimate_tokens(card_text) + estimate_tokens(examples_text)
        if examples_text and sys_tokens > system_budget:
            examples_text = ""
            stats["truncated"].append("example_dialogue")
        room = system_budget - estimate_tokens(frame)
        if estimate_tokens(card_text) > room:
            card_text = truncate_tokens(card_text, max(room, 50))
            stats["truncated"].append("card")
        system_parts = [frame, card_text, examples_text]
        stats["system"] = sum(estimate_tokens(p) for p in system_parts)

        # 3: lore, summary, contexts pinned to the system block
        if lore is None:
            recent = " ".join(str(h.get("text") or "") for h in history[-4:])
            picked = [(entry, str(c.get("name") or "Character")) for c in members
                      for entry in select_lore(c.get("character_book"), recent)]
            picked += [(entry, main_name) for entry in select_lore(scenario_lore, recent)]
        else:
            picked = [(entry, main_name) for entry in lore]
        lore_lines, used = [], 0
        for entry, name in picked:
            text = macros(entry, name, user).strip()          # an entry's {{char}} is its card's character
            cost = estimate_tokens(text) + 1
            if used + cost > b.lore:
                stats["truncated"].append("lore")
                continue
            lore_lines.append(text)
            used += cost
        lore_text = ("## Background\n" + "\n".join(lore_lines)) if lore_lines else ""
        stats["lore"] = estimate_tokens(lore_text)
        summary_text = ms(summary)
        if estimate_tokens(summary_text) > b.summary:
            summary_text = truncate_tokens(summary_text, b.summary, keep_end=True)
            stats["truncated"].append("summary")
        summary_text = f"## Earlier in this conversation\n{summary_text}" if summary_text else ""
        stats["summary"] = estimate_tokens(summary_text)
        pinned = [ms(c.get("text", "")) for c in sorted(contexts, key=lambda c: c.get("key", ""))
                  if c.get("position") == "system" and ms(c.get("text", ""))]
        pinned_text = ("## Standing notes\n" + "\n".join(pinned)) if pinned else ""
        stats["system_contexts"] = estimate_tokens(pinned_text)
        system = "\n\n".join(p for p in system_parts + [lore_text, summary_text, pinned_text] if p)

        # 5 (built before 4, because history gets what is left): the volatile tail
        tail_lines = []
        if now is not None:
            tail_lines.append("Time: " + floor_time(now).strftime("%A %d %B %Y, %H:%M"))
        if attitude:
            tail_lines.append(attitude)
        kept_lines = len(tail_lines)
        for c in sorted(contexts, key=lambda c: c.get("key", "")):
            if c.get("position", "tail") != "system" and m(c.get("text", "")):
                tail_lines.append(m(c["text"]))
        event_lines = [m(e) for e in events if m(e)]
        post = m(card.get("post_history_instructions", ""))
        default_instruction = m(DEFAULT_INSTRUCTION)
        post = re.sub(r"\{\{\s*original\s*\}\}", lambda _: default_instruction, post, flags=re.I) if post \
            else default_instruction
        closing_lines = [m(tags)] if group and not closing else []      # the speaker's own tagging, in a group
        closing_lines += [m(instruction)] if instruction else []
        closing_lines.append(m(closing) if closing else post)

        def render_tail(ctx_lines, ev_lines):
            lines = list(ctx_lines)
            if ev_lines:
                lines.append("Just now: " + " ".join(ev_lines))
            lines += closing_lines
            return TAIL_MARK + "\n" + "\n".join(lines) + ")"

        tail = render_tail(tail_lines, event_lines)
        while estimate_tokens(tail) > b.tail and event_lines:
            event_lines.pop(0)                                  # oldest events go first
            stats["truncated"].append("events")
            tail = render_tail(tail_lines, event_lines)
        while estimate_tokens(tail) > b.tail and len(tail_lines) > kept_lines:
            tail_lines.pop()                                    # then contexts, last key first
            stats["truncated"].append("contexts")
            tail = render_tail(tail_lines, event_lines)
        if estimate_tokens(tail) > b.tail:
            tail = truncate_tokens(tail, b.tail)
            stats["truncated"].append("tail")
        stats["tail"] = estimate_tokens(tail)

        # 4: history, newest first, into whatever the budget leaves
        lines = []                                              # (role, text, message id or None)
        said = {}                                               # each character's lines, as words
        repeats = 0
        cast_names = {str(c.get("name") or "Character") for c in members}
        for h in history:
            role, text, mid = h.get("role"), ms(str(h.get("text") or "")), h.get("id")    # a typed {{user}} too
            if not text:
                continue
            if role == "user":
                lines.append(("user", text, mid))
            elif role == "char":
                sender = h.get("sender")
                who = (sender or main_name) if group else (sender or char)
                if who in cast_names if group else who == char:
                    text = strip_labels(text, [who]) or text       # older replies may carry "Name:"
                    text = history_text(text) or text              # no [stage directions] to copy
                    words = line_words(text)
                    window = said.setdefault(who, [])
                    repeat = bool(words) and words in window[-REPEAT_WINDOW:]
                    window.append(words)
                    if repeat:                  # the model would copy it (REPEAT_WINDOW); the first one stays
                        repeats += 1
                        continue
                    lines.append(("assistant", f"{who}: {text}" if group else text, mid))
                else:
                    lines.append(("assistant", f"{sender}: {text}", mid))
            elif role in LINE_FORMATS:
                lines.append(("user", LINE_FORMATS[role].format(text=text), mid))
        fixed = estimate_tokens(system) + stats["tail"] + MESSAGE_OVERHEAD * 2
        room = b.prompt - fixed
        kept, used = [], 0
        for line in reversed(lines):
            cost = estimate_tokens(line[1]) + MESSAGE_OVERHEAD
            if kept and used + cost > room:
                break
            kept.append(line)
            used += cost
        kept.reverse()
        # What is dropped ends at a step of DROP_STEP of the context, counted from the oldest line, so
        # the prompt's start moves once in a while and not every turn: the model keeps its cache between.
        first, step = len(lines) - len(kept), max(1, b.context // DROP_STEP)
        if first:
            dropped = sum(estimate_tokens(x[1]) + MESSAGE_OVERHEAD for x in lines[:first])
            target = -(-dropped // step) * step
            while len(kept) > 1 and dropped < target and used > room // 2:
                cost = estimate_tokens(kept.pop(0)[1]) + MESSAGE_OVERHEAD
                dropped += cost
                used -= cost
        stats["history"] = used
        stats["history_messages"] = len(kept)
        stats["repeats"] = repeats                              # the character's lines left out as repeats
        stats["dropped_messages"] = len(lines) - len(kept)
        stats["first_kept_id"] = kept[0][2] if kept else None     # where the summary has to reach
        if stats["dropped_messages"]:
            stats["truncated"].append("history")

        # Assemble: merge same-role runs, never start with the assistant, tail goes last
        messages = [{"role": "system", "content": system}]
        for role, text, _mid in kept:
            if len(messages) > 1 and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n\n" + text
            else:
                messages.append({"role": role, "content": text})
        if len(messages) > 1 and messages[1]["role"] == "assistant":
            messages.insert(1, {"role": "user", "content": OPENER})
        if messages[-1]["role"] == "user" and len(messages) > 1:
            messages[-1]["content"] += "\n\n" + tail
        else:
            messages.append({"role": "user", "content": tail})
        if self.system_role == "merge":
            # messages[1] is a user turn: the opener, the first history line or the tail
            messages[1]["content"] = system + "\n\n" + messages[1]["content"]
            del messages[0]
        stats["total"] = sum(estimate_tokens(x["content"]) + MESSAGE_OVERHEAD for x in messages)
        stats["budget"] = b.prompt
        stats["system_role"] = self.system_role
        stats["truncated"] = sorted(set(stats["truncated"]))
        return Prompt(messages, stats)
