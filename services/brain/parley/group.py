"""Group chats: who answers when a line names nobody (docs/PROTOCOL.md, Group chats). Stdlib only.

When the user's line, or a `react` event without a role, calls no character by name, one short LLM
request (the pick) asks which of the chat's characters answers it, before the reply starts. A line of
SHORT words or fewer ("And then?", "Why that one?") goes to whoever spoke last without one: the model
gave "And then?" to the other character after a story (Rocinante-X, 2 of 2, 2026-12-17). The one who
spoke last is listed first, since a small model leans toward the first name. Like the
action decision pass it stands by itself: who is there (a line about each), the last few lines of the
conversation, who spoke last, and the new line. A GBNF grammar limits the answer to one of the names;
an endpoint that refuses grammars answers in plain text, and the first name in it counts. With no
usable answer in PICK_TIMEOUT seconds, whoever spoke last answers.
"""
from __future__ import annotations

import re

from .actions import one_line
from .prompt import join_names

PICK_MARK = "[Who answers]"
LINE_MARK = "The new line:"
MAX_TOKENS = 8                  # the answer: one name
PICK_TIMEOUT = 6.0              # seconds the pick may take: the reply waits for it
RECENT = 6                      # lines of the conversation it is shown
ABOUT = 160                     # characters of each character's description
SHORT = 3                       # a line of this many words or fewer goes to whoever spoke last
PICK_INSTRUCTION = """{mark} {user} is talking with {names}. Pick the one who answers the new line: the one it is meant for, or else the one it suits best. A short follow-up ("why?", "and then?") goes to whoever {user} was just talking to.

Who is here:
{about}

The conversation so far:
{recent}
{last} spoke last.

{line_mark}
{line}
Who answers it ({choices}), the name only:"""


def is_short(line: str) -> bool:
    """A line too short to be about anything new: it carries on with whoever spoke last."""
    return len(re.findall(r"\w+", line or "")) <= SHORT


def about_line(name: str, card: dict) -> str:
    """A character in one line: the start of their description, or else their personality."""
    text = str(card.get("description") or "").strip() or str(card.get("personality") or "").strip()
    text = re.sub(r"\{\{\s*char\s*\}\}", name, text, flags=re.I)
    return f"- {name}: {one_line(text, ABOUT)}" if text else f"- {name}"


def pick_messages(user: str, members: list[tuple[str, dict]], recent: list[str], last: str, line: str) -> list[dict]:
    """The pick request. `members`: (name, card) of every character, whoever spoke last first;
    `recent`: the last lines as "Name: text", oldest first; `last`: who spoke last; `line`: what is
    to be answered."""
    names = [n for n, _ in members]
    choices = " or ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + " or " + names[-1]
    text = PICK_INSTRUCTION.format(
        mark=PICK_MARK, user=user, names=join_names(names),
        about="\n".join(about_line(n, c) for n, c in members),
        recent="\n".join(one_line(r) for r in recent[-RECENT:]) or "(nothing yet)",
        last=last, line_mark=LINE_MARK, line=one_line(line, 600), choices=choices)
    return [{"role": "user", "content": text}]


def grammar(names) -> str:
    """A GBNF grammar (llama.cpp) whose only sentences are the given names."""
    return "root ::= " + " | ".join('"' + n.replace("\\", "\\\\").replace('"', '\\"') + '"' for n in names)


def parse(answer: str, names) -> str | None:
    """The name an answer gives: exactly one of `names` (case and punctuation aside), else the first one
    named in it; None if there is none."""
    text = (answer or "").strip().strip(".!\"'*` ").strip()
    for n in names:
        if text.lower() == n.lower():
            return n
    found = [(m.start(), n) for n in names for m in [re.search(rf"(?<!\w){re.escape(n)}(?!\w)", answer or "", re.I)] if m]
    return min(found)[1] if found else None
