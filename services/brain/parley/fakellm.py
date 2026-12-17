"""A fake LLM backend (PARLEY_LLM=fake): streams a deterministic multi-sentence reply with
small delays, for tests and for trying the studio without a model. Stdlib only.

The reply echoes the user's last line, so a test can tell which turn produced which reply. A
prompted `say` (prompt.say_instruction) echoes its topic instead, and a narrator turn
(prompt.narrate_instruction) answers with three sentences of narration that echo what to narrate
(the turn keeps two). A follow-up in a group chat (prompt.follow_instruction) adds to what the
other character said, by name. Asked for new words after a repeat (prompt.REPEAT_INSTRUCTION), it
puts "Let me put that another way." in front of what it would have said.

It also fakes model switching (docs/ARCHITECTURE.md, Models): three models, "fake-small"
loaded at the start, "fake-large", and "fake-broken", which always fails. A load takes
`load_seconds` (PARLEY_FAKE_LOAD), reporting progress 0, 0.5 and 1. `unload_models` (a GPU
hold) unloads at once.

`complete` (the short background requests) answers deterministically too:
  * an action decision pass (actions.py): the first listed action whose name, with "_" read as a
    space ("sit_down" -> "sit down"), appears in the reply or in the user's last words; else
    "none";
  * a summary request (summary.py): the summary so far, then "Then N more lines, the last: "
    and the start of the last new line;
  * an attitude check (attitude.py): thanks and "love" in the user's words are kind and liked, "stupid"
    and "hate" hurtful and hated, "listen" a firm tone that is liked; else nothing changes;
  * who answers in a group chat (group.py): the first character whose line under "Who is here" shares a
    word of four letters or more with the new line; else whoever spoke last;
  * anything else: the reply `stream` would give.
"""
from __future__ import annotations

import asyncio
import re
from collections import deque

from .attitude import ATTITUDE_MARK, MOMENT_MARK
from .actions import DECIDE_MARK, EXCHANGE_MARK, NONE, listed_actions
from .group import LINE_MARK, PICK_MARK
from .chunker import TAG_RE
from .prompt import CONTINUE_INSTRUCTION, FOLLOW_MARK, NARRATE_MARK, REPEAT_MARK, SAY_MARK, TAIL_MARK
from .sse import LLMError
from .summary import NEXT, NONE_YET, SO_FAR, SUMMARY_MARK

FAKE_MODELS = ("fake-small", "fake-large", "fake-broken")


class FakeLLM:
    name = "fake"
    default_model = FAKE_MODELS[0]

    def __init__(self, delay: float = 0.03, load_seconds: float = 2.0):
        self.delay = max(0.0, delay)
        self.load_seconds = max(0.0, load_seconds)
        self.loaded: str | None = self.default_model
        self.requests = deque(maxlen=20)    # the latest requests, for tests
        self.completions = deque(maxlen=20)  # the latest `complete` requests (action passes, summaries)
        self.complete_delay: float | None = None    # seconds a `complete` takes; None: 3 tokens' worth
        self.unloads: list[str] = []        # models unload_models took out, for tests

    async def start(self):
        pass

    async def close(self):
        pass

    async def check(self) -> dict:
        return {"reachable": True, "detail": "fake backend (canned replies)"}

    async def list_models(self, rescan: bool = False) -> list[dict]:
        return [{"id": m, "status": "loaded" if m == self.loaded else "unloaded", "path": None} for m in FAKE_MODELS]

    async def load_model(self, model_id: str, on_progress):
        self.loaded = None
        on_progress(0.0)
        await asyncio.sleep(self.load_seconds / 2)
        on_progress(0.5)
        await asyncio.sleep(self.load_seconds / 2)
        if model_id not in FAKE_MODELS or model_id == "fake-broken":
            raise LLMError(f"The fake backend cannot load '{model_id}' (it never can).")
        on_progress(1.0)
        await asyncio.sleep(min(0.1, self.load_seconds / 10))     # "finishing", so 1.0 is seen
        self.loaded = model_id

    async def unload_models(self) -> list[str]:
        gone = [self.loaded] if self.loaded else []
        self.unloads += gone
        self.loaded = None
        return gone

    @staticmethod
    def _user_line(messages) -> tuple[str, str]:
        """(the user's own words in the last message, the tail block) of a Parley prompt."""
        last = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        marker = last.find(TAIL_MARK)
        words, tail = (last[:marker], last[marker:]) if marker >= 0 else (last, "")
        paragraphs = [p.strip() for p in words.split("\n\n") if p.strip()]
        return (paragraphs[-1] if paragraphs else ""), tail

    @staticmethod
    def _echo(text: str) -> str:
        echo = re.sub(r"[.!?…\n\[\]*]+", " ", text)
        return " ".join(echo.split())[:60] or "nothing at all"

    def reply_for(self, messages) -> str:
        said, tail = self._user_line(messages)
        reply = self._reply(said, tail)
        if REPEAT_MARK in tail:
            return "[playful] Let me put that another way. " + TAG_RE.sub("", reply, count=1)
        return reply

    def _reply(self, said: str, tail: str) -> str:
        narrate = re.search(re.escape(NARRATE_MARK) + r"[^:\n]*: ([^\n]*)", tail)
        if narrate:
            return (f"The narrator tells of {self._echo(narrate.group(1))}. Everything in the room goes quiet "
                    f"for a moment. Somewhere far away, a clock ticks on, steady and slow.")
        topic = re.search(re.escape(SAY_MARK) + r"[^:\n]*: ([^\n]*)", tail)
        if topic:
            return (f"[happy] Oh, about {self._echo(topic.group(1))}, let me tell you. It is something I care "
                    f"about a great deal. Ask me more about it whenever you like!")
        follow = re.search(re.escape(FOLLOW_MARK) + r" (.+?) just said", tail)
        if follow:
            return (f"[playful] Let me add to what {follow.group(1)} said. I see it a little differently, "
                    f"to be honest. But we agree on most of it!")
        if CONTINUE_INSTRUCTION.split("{", 1)[0] in tail:
            return ("[playful] And another thing, since you asked me to keep going. "
                    "I could talk about this all afternoon. Stop me whenever you like!")
        if not said and "Just now:" in tail:
            return ("[surprised] Oh, did something just happen? I definitely noticed that. "
                    "Give me a moment to take it in.")
        echo = self._echo(said)
        return (f"[happy] Oh, hello there! You said: {echo}. That is a lovely thing to hear, "
                f"and I am glad you told me. [tender] I am the fake model, so my replies always have "
                f"this same shape. Ask me anything else and I will answer the same way!")

    async def stream(self, messages, max_tokens=None, stop=None, model=None, **sampling):
        self.requests.append({"messages": messages, "max_tokens": max_tokens, "stop": stop, "model": model,
                              **sampling})
        for token in re.findall(r"\S+\s*", self.reply_for(messages)):
            await asyncio.sleep(self.delay)
            yield token

    async def complete(self, messages, max_tokens=None, model=None, grammar=None, timeout=None, **sampling) -> str:
        self.completions.append({"messages": messages, "max_tokens": max_tokens, "model": model,
                                 "grammar": grammar, **sampling})
        await asyncio.sleep(self.delay * 3 if self.complete_delay is None else self.complete_delay)
        last = messages[-1]["content"] if messages else ""
        if DECIDE_MARK in last:
            return self.decide(messages)
        if SUMMARY_MARK in last:
            return self.summarize(last)
        if ATTITUDE_MARK in last:
            return self.judge(last)
        if PICK_MARK in last:
            return self.pick(last)
        return self.reply_for(messages)

    @staticmethod
    def pick(request: str) -> str:
        """Who answers in a group chat: a shared word with the new line, else whoever spoke last."""
        here = re.findall(r"^- ([^:\n]+)(?::(.*))?$", request.partition("Who is here:")[2].partition("\n\n")[0], re.M)
        line = request.partition(LINE_MARK)[2].strip().split("\n")[0]
        words = {w for w in re.findall(r"[a-z]{4,}", line.lower())}
        for name, about in here:
            if words & set(re.findall(r"[a-z]{4,}", (about or "").lower())):
                return name
        last = re.search(r"^(.+) spoke last\.$", request, re.M)
        return last.group(1) if last else (here[0][0] if here else NONE)

    @staticmethod
    def judge(request: str) -> str:
        """The attitude check."""
        moment = request.split(MOMENT_MARK, 1)[1].split("\n\n", 1)[0].strip()
        said = moment.lower()
        for words, act, manner in ((("stupid", "hate"), "hurtful", "hates"), (("thank", "love"), "kind", "loves"),
                                   (("listen",), "neutral", "likes")):
            if any(w in said for w in words):
                return f"Someone used the word {next(w for w in words if w in said)}; act: {act}; manner: {manner}"
        return "Someone just talked; act: neutral; manner: indifferent"

    def decide(self, messages) -> str:
        """The decision pass: one message with the actions, then what was said and the reply."""
        names = listed_actions(messages[-1]["content"])
        haystack = messages[-1]["content"].rpartition(EXCHANGE_MARK)[2].lower()
        for name in names:
            if name.replace("_", " ") in haystack:
                return name
        return NONE

    @staticmethod
    def summarize(text: str) -> str:
        before, _, lines = text.partition(NEXT)
        so_far = before.partition(SO_FAR)[2].strip()
        lines = [line for line in lines.splitlines() if line.strip()]
        out = "" if so_far in ("", NONE_YET) else so_far + " "
        return out + f"Then {len(lines)} more lines, the last: {lines[-1][:60] if lines else ''}"
