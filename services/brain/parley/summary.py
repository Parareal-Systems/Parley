"""The rolling summary (docs/ARCHITECTURE.md, Rolling summary). Stdlib only.

When a chat's history no longer fits the prompt, the oldest messages fall out of it. Once at
least `summary_min_messages` of them have fallen out since the last summary, the LLM folds them
into the chat's stored summary: the summary so far plus the newly dropped lines give the new
summary, so it rolls. The prompt shows it under "Earlier in this conversation", and the history
in the prompt starts after the last message it covers.

It runs in the background, one request at a time for the whole server, and only while every open
chat is idle (no turn, speech, event or action pass) and the model is loaded and not held. Any new
turn or event cancels a request in flight; it runs again after the next idle spell
(`summary_idle` seconds). A long backlog (an old chat) is folded in a few lines-budgets at a
time. Deleting messages it covers (rollback, regenerate) drops the summary (store.delete_messages);
it is then written again from the start.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass

from . import log
from .chunker import display_text, strip_labels
from .prompt import LINE_FORMATS, estimate_tokens, macros, truncate_tokens
from .sse import LLMError

SUMMARY_MARK = "[Summary update]"
SO_FAR = "Summary so far:"
NEXT = "What happened next:"
NONE_YET = "(none yet)"
INSTRUCTION = """{mark} You keep the running summary of a role-play conversation between {char} and {user}. Below are the summary so far and the lines that came after it. Write the updated summary: one text that covers both, in the third person and the past tense. Keep the facts, what was decided or promised, names and places, and how {char} and {user} stand with each other; leave out small talk and word-for-word quotes. Use at most {words} words. Write only the summary, as plain prose.

{so_far}
{summary}

{next}
{lines}"""
CHUNK_TOKENS = 3000         # at most this much transcript per request; a longer backlog takes several
TIMEOUT = 180.0             # seconds one summary request may take
TEMPERATURE = 0.3
AGAIN = 0.5                 # seconds before looking for more once a summary is written
_LABEL_RE = re.compile(r"^\s*(?:\*\*)?(?:updated |new )?summary(?:\*\*)?\s*:\s*(?:\*\*)?\s*", re.IGNORECASE)


@dataclass
class Job:
    chat_id: int
    base: dict | None           # the stored summary it builds on ({text, upto_id, updated}), or None
    lines: list[str]            # the newly dropped messages, one line each
    upto_id: int                # the last of them


def transcript_line(message: dict, char: str, user: str) -> str:
    """One stored message as a line of the transcript the summary is written from: what the
    user heard of the character's lines, without tags or markup."""
    role, text = message["role"], message["text"] or ""
    if role == "char":
        if message.get("heard_text") is not None:
            text = message["heard_text"]
        sender = message.get("sender") or char
        text = display_text(strip_labels(text, [sender, char]), [sender, char])
        line = f"{sender}: {text}"
    elif role == "user":
        line = f"{message.get('sender') or user}: {text}"
    elif role == "narration":               # the narrator's turns: what was heard, as display text
        if message.get("heard_text") is not None:
            text = message["heard_text"]
        text = display_text(text, [message.get("sender") or "Narrator"])
        line = LINE_FORMATS[role].format(text=text)
    elif role in LINE_FORMATS:
        line = LINE_FORMATS[role].format(text=text)
    else:
        return ""
    return " ".join(macros(line, char, user).split()) if text.strip() else ""


def chunk_budget(settings, holds: int | None = None) -> int:
    """Transcript tokens for one request: room for the old and new summary and the instruction."""
    room = settings.context_for(holds) - int(settings.budget_summary * 2.5) - 300
    return max(200, min(CHUNK_TOKENS, room))


def plan(store, chat_id: int, first_kept_id, settings, char: str, user: str, holds: int | None = None) -> Job | None:
    """The next summary for a chat, or None: the messages between the stored summary and the
    first one the prompt still holds (`first_kept_id`), once there are at least
    `summary_min_messages` of them, oldest first and at most one chunk's worth."""
    if first_kept_id is None:
        return None
    base = store.get_summary(chat_id)
    after = base["upto_id"] if base else 0
    lines = []
    for m in store.list_messages(chat_id):
        if after < m["id"] < first_kept_id:
            line = transcript_line(m, char, user)
            if line:
                lines.append((m["id"], line))
    if len(lines) < max(1, settings.summary_min_messages):
        return None
    budget, used, take = chunk_budget(settings, holds), 0, []
    for mid, line in lines:
        cost = estimate_tokens(line) + 1
        if take and used + cost > budget:
            break
        take.append((mid, truncate_tokens(line, budget)))
        used += cost
    return Job(chat_id, base, [line for _, line in take], take[-1][0])


def summary_messages(job: Job, char: str, user: str, budget: int) -> list[dict]:
    """The request: one user message, so it suits any chat template."""
    words = max(40, int(budget * 0.6))
    text = INSTRUCTION.format(mark=SUMMARY_MARK, char=char, user=user, words=words, so_far=SO_FAR,
                              summary=(job.base or {}).get("text") or NONE_YET, next=NEXT,
                              lines="\n".join(job.lines))
    return [{"role": "user", "content": text}]


def clean_summary(text: str, budget: int) -> str:
    """The model's answer as a summary: a leading "Summary:" label and extra blank lines gone,
    and at most twice the budget (the prompt cuts it to the budget, keeping the newest part)."""
    text = _LABEL_RE.sub("", (text or "").strip()).strip().strip('"').strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return truncate_tokens(text, budget * 2, keep_end=True) if text else ""


def _quiet(task: asyncio.Task):
    if not task.cancelled():
        task.exception()


class Summarizer:
    """The background writer for every open chat's summary (one per server, owned by turns.Hub).

    `poke()` is called on every bit of activity (a turn starting or ending, input, an event, a
    session opening): it cancels a request in flight and restarts the idle timer. When the
    timer runs out and everything is idle, the first open chat with enough dropped messages
    gets its summary written."""

    def __init__(self, hub):
        self.hub = hub
        self.settings = hub.settings
        self.timer: asyncio.Task | None = None
        self.task: asyncio.Task | None = None       # the request in flight
        self.task_chat: int | None = None

    def poke(self, delay: float | None = None):
        if not self.settings.summary:
            return
        if self.task is not None and not self.task.done():
            self.task.cancel()
            log(f"[summary] chat {self.task_chat}: stopped for new activity; it runs again when all is idle")
        if self.timer is not None and not self.timer.done():
            self.timer.cancel()
        delay = self.settings.summary_idle if delay is None else delay
        self.timer = asyncio.get_running_loop().create_task(self._later(delay))
        self.timer.add_done_callback(_quiet)

    async def close(self):
        tasks = [t for t in (self.timer, self.task) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks)

    async def _later(self, delay: float):
        await asyncio.sleep(delay)
        self.start()

    def start(self) -> bool:
        """Begin the next summary now, if everything is idle and one is due. True if one began."""
        if self.task is not None and not self.task.done():
            return False
        runtimes = list(self.hub.runtimes.values())
        if not all(rt.idle for rt in runtimes):
            return False                    # the turn that is running pokes again when it ends
        models = self.hub.models
        model = None
        if models is not None:
            model = models.ready()
            if model is None:
                return False                # loading, failed or held: a later turn pokes again
        for rt in runtimes:
            job = rt.summary_job()
            if job is not None:
                self.task_chat = rt.chat_id
                own = models.ready_for(getattr(rt, "last_model", None)) if models is not None else None
                self.task = asyncio.get_running_loop().create_task(self._run(rt, job, own or model))
                self.task.add_done_callback(_quiet)
                return True
        return False

    async def _run(self, rt, job: Job, model):
        store, budget = self.hub.store, self.settings.budget_summary
        t0 = time.monotonic()
        messages = summary_messages(job, rt.char_name, rt.user_name, budget)
        try:
            text = await self.hub.llm.complete(messages, max_tokens=int(budget * 1.3) + 20, model=model,
                                               temperature=TEMPERATURE, timeout=TIMEOUT)
        except LLMError as e:
            log(f"[summary] chat {job.chat_id}: the request failed: {e}")
            return
        text = clean_summary(text, budget)
        if not text:
            log(f"[summary] chat {job.chat_id}: the LLM returned nothing; it is tried again later")
            return
        now = store.get_summary(job.chat_id)
        if (now or {}).get("upto_id") != (job.base or {}).get("upto_id") or store.get_message(job.upto_id) is None:
            return                          # messages were deleted meanwhile: plan again next time
        store.set_summary(job.chat_id, text, job.upto_id)
        log(f"[summary] chat {job.chat_id}: {len(job.lines)} message(s) up to #{job.upto_id} folded in, "
            f"about {estimate_tokens(text)} tokens ({time.monotonic() - t0:.1f} s)")
        if self.task is asyncio.current_task():
            self.task = None                # done: the poke below must not cancel it
        self.poke(AGAIN)                    # more backlog, or another chat
