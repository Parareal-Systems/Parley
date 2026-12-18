"""Turn engine and event scheduler (docs/ARCHITECTURE.md). No aiohttp: the LLM and voice backends
are passed in.

One ChatRuntime per chat that has at least one connected session. It owns:
  * the turn: at most one reply at a time, from the first token to the end of its speech.
    User input that arrives meanwhile cancels it (asyncio task cancel): pending speech
    synthesis is dropped, no further chunk goes out, the clients get `reply.cancel` with
    what was heard, and the message is stored cut back to that `heard_text`. A new turn
    then starts. Nothing is ever merged into a pending reply.
  * speech (P1): when an audio client (hello capability audio "wav-http") listens, every
    chunk is voiced through the voice service as soon as its text is final, with at most
    `tts_in_flight` requests open. Chunks go out strictly in order, each once its WAV is
    ready. If the voice service fails, the chunk goes out without audio, the clients get one `notice`
    per turn, and the rest of that reply is text only.
  * the state the clients see: idle / thinking / speaking. With an audio client, speaking
    lasts until the last voiced chunk is reported finished or skipped, or (no report) until
    its expected end plus `playback_grace` seconds. Text-only clients keep P0's behaviour:
    speaking from the first chunk to reply.end.
  * contexts (in memory; clients push them again after a reconnect) and flags (stored).
  * the event scheduler: `react` events within the coalescing window become one turn, are
    held while a turn runs (speech included), and at most one held turn is kept (older
    events fold into it). Event-driven replies are spaced by the chat's reply profile's
    minimum gap (its own profile, else the server's).
  * forced lines (event routes `say` and `narrate`): the character says something, or the
    narrator narrates it, exactly as given or written by the LLM from a one-off instruction
    that is never stored. An urgent one cancels the turn in progress; any other waits for it
    to end (at most one waits; a newer one replaces it) and goes before held react events.
    A narrator turn is stored with role "narration" and voiced with the narrator's voice.
  * repeats: a reply that is one of the character's last few lines again, or the start of one,
    is written again once, with a note asking for new words (prompt.REPEAT_INSTRUCTION). Chunks
    that could still be such a repeat are voiced but held back, so nothing of it goes out.
  * the cast: every character the chat's bindings name speaks, the main one (the chat's character)
    first. A user's line goes to the character it names first, else to the one a short LLM
    request picks (group.py; whoever spoke last if it fails); a reply that names another
    character makes that one answer it once (a follow-up turn) before the user speaks again.
    One prompt for all of them (prompt.py, group chats).
  * the model: a reply (not a greeting) waits in "thinking" while the server-wide model
    loads (models.ModelManager), and fails with model_unavailable if there is none.
  * actions (P3): what each connection declared (actions.py). After a reply's text is complete,
    one constrained LLM request (the decision pass) may pick an eligible action; its effects
    (flags, once, cooldown, a note in the history) run here, and every client gets `action`.
    The pass never holds up the reply, and a new turn drops it.
  * the summary (P3): the history in the prompt starts after the last message the chat's
    rolling summary covers; Hub.summaries (summary.py) writes it while everything is idle.

Every message for the clients goes through `broadcast`, so several clients can watch the
same chat (the studio page next to an app).
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime

from . import log
from . import actions as act
from .chatstate import Contexts, Flags, StateError
from .chunker import TAG_RE, Chunk, SentenceChunker, display_text, label_re, split_text, strip_labels
from .config import PROFILES
from .cards import card_model
from .models import ModelError, ModelUnavailable
from .prompt import (CONTINUE_INSTRUCTION, OWN_WORDS_INSTRUCTION, REPEAT_INSTRUCTION, REPEAT_WINDOW, Budgets,
                     PromptBuilder, follow_instruction, line_words, macros, narrate_instruction, say_instruction)
from .providers import system_role_for
from .scenarios import lore_book, scenario_view
from . import attitude as att
from . import group as grp
from . import temperament
from .speech import Timeline, VoiceError, emotion_voice, heard_chunks, heard_text, voice_params
from .sse import LLMError
from .summary import Summarizer, plan

EVENT_ROUTES = ("state", "note", "react", "narrate", "say", "drop")
FOLLOW_UP = "follow_up"     # the kind of a turn where a second character answers the first
# Words that may open a character's name but don't call them ("The Captain" is called by its whole name)
NOT_A_NAME = {"the", "a", "an", "old", "young", "little", "big", "mr", "mrs", "ms", "miss", "dr", "sir", "lady",
              "lord", "captain", "uncle", "aunt", "auntie", "grandma", "grandpa", "professor", "doctor"}
FORCED_ROUTES = {"say": "say", "narrate": "narration"}     # event route -> the turn's kind
PRIORITIES = ("low", "normal", "urgent")
NARRATOR = "Narrator"       # the narrator's name: reply.start speaker, message sender
NARRATOR_ROLE = "narrator"  # reply.start role of a narrator turn
NARRATION_SENTENCES = 2     # chunks in a narration the LLM writes
PLAYBACK_STATES = ("started", "finished", "skipped")
AUDIO_CAPABILITY = "wav-http"
MAX_PENDING_EVENTS = 12
MAX_PLAYBACK_REPORTS = 200
MAX_SPEAK = 500             # characters in one `tts` request
DECIDE_TIMEOUT = 20.0       # seconds the action decision pass may take


class ProtocolError(Exception):
    """A request that cannot be served; becomes an `error` frame with this code and text
    (`ref`: the error's ref instead of the message type)."""

    def __init__(self, code: str, text: str, ref=None):
        super().__init__(text)
        self.code = code
        self.text = text
        self.ref = ref


@dataclass
class Reply:
    """The reply being generated or spoken."""
    id: int
    kind: str
    t0: float
    chunker: SentenceChunker
    voiced: bool = False                           # chunks are voiced (an audio client listens)
    params: dict = field(default_factory=dict)     # voice service /tts parameters for this reply
    timeline: Timeline = field(default_factory=Timeline)
    queued: list = field(default_factory=list)     # chunks accepted, in order (the sentence limit counts these)
    sent: list = field(default_factory=list)       # chunks sent to the clients
    audio: dict = field(default_factory=dict)      # chunk index -> (audio path or None, duration or None)
    model: str | None = None                       # the model that wrote it (the decision pass uses it too)
    tts: list = field(default_factory=list)        # synthesis tasks
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)   # (chunk, task or None); None ends it
    sender: asyncio.Task | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)    # a playback report or a listener change
    first_text: float | None = None                # monotonic time chunk 0's text was final
    first: float | None = None                     # ... chunk 0 was sent
    first_audio: float | None = None               # ... the first chunk with audio was sent
    limited: bool = False                          # stopped at the sentence limit
    voice_failed: str | None = None                # why the voice service failed: the rest of this reply is text only
    noticed: bool = False                          # the voice notice went out
    playback: list = field(default_factory=list)   # reports that arrived while the reply was current
    finished: bool = False                         # stored and announced (reply.end or reply.cancel)
    settled: bool = False                          # heard_text is final; later reports go to the store
    interrupted: bool = False                      # cancelled while speaking, after reply.end
    text: str = ""                                 # the stored text
    meta: dict = field(default_factory=dict)
    speaker: str = ""                              # the character's name, or NARRATOR
    attitudes: dict = field(default_factory=dict)  # attitude slot -> what the check or attitude.set kept on it
    who: dict | None = None                        # the character who speaks it (None: a narration)
    repeats: list = field(default_factory=list)    # the words of the lines it must not be (empty: no check)
    held: list = field(default_factory=list)       # (chunk, task) that could still be a repeat, not sent yet
    again: str = ""                                # why it was written again: "repeat" or "speaker" (first try)
    others: object = None                          # group: the other characters' name labels, while checked
    wrong: bool = False                            # it began with another character's name label
    labels: list = field(default_factory=list)     # the name labels cut from it (default: the speaker's)


def heard_from_playback(text: str, chunks: list[dict], reports: list[dict], assumed=()) -> str:
    """The part of `text` the user heard: up to the end of the last chunk reported as started
    or finished, or counted as heard when the reply was settled (`assumed`). Skipped chunks
    were not heard."""
    return heard_text(text, chunks, heard_chunks(chunks, reports, assumed))


def _quiet(task: asyncio.Task):
    """Done callback: fetch a task's exception so asyncio does not log it as never retrieved."""
    if not task.cancelled():
        task.exception()


class ChatRuntime:
    def __init__(self, hub, chat: dict, character: dict):
        self.hub = hub
        self.settings = hub.settings
        self.store = hub.store
        self.llm = hub.llm
        self.chat_id = chat["id"]
        self.chat = chat
        self.character = character
        self.subscribers: set = set()
        self.contexts = Contexts()
        self.flags = Flags(self.store.load_flags(self.chat_id))
        self.state = "idle"
        self.state_speaker: str | None = None           # who the last `state` frame named
        self.turn: asyncio.Task | None = None
        self.current: Reply | None = None
        self.pending_events: list[dict] = []
        self.react_timer: asyncio.Task | None = None
        self.last_event_reply = float("-inf")
        self.lock = asyncio.Lock()
        self.turn_seq = 0                               # counts turns started: a stale decision pass is dropped
        self.last_model: str | None = None              # the model of the last reply (summaries use it too)
        self.model_warned: set[str] = set()             # the card's models already reported as unusable
        self.actions: dict = {}                         # subscriber -> [actions.Action] it declared
        self.fired = self.store.load_actions_fired(self.chat_id)    # name -> {count, last}
        self.actions_sent: list = []                    # the last `actions` list sent
        self.actions_timer: asyncio.Task | None = None  # wakes up when a cooldown or a flag's time runs out
        self.deciding: asyncio.Task | None = None       # the decision pass after a reply
        self.judging: asyncio.Task | None = None        # the attitude check after a reply (attitude.py)
        self.forced: dict | None = None                 # a `say` / `narrate` line waiting for the turn to end
        self.forced_timer: asyncio.Task | None = None   # starts it once the chat is free
        self.others: list[dict] = self._load_others()  # the other characters of the chat's bindings
        self.follow: dict | None = None                 # a follow-up waiting for the turn to end: {who, after}
        self.follow_timer: asyncio.Task | None = None   # starts it

    # ---- basics -------------------------------------------------------------------

    @property
    def card(self) -> dict:
        return self.character.get("card") or {}

    # ---- the cast: the main character, then the other bindings' --------------------------

    def _load_others(self) -> list[dict]:
        out, seen = [], {self.character.get("id")}
        for b in self.chat.get("bindings") or []:
            cid = b.get("character_id") if isinstance(b, dict) else None
            if cid is None or cid in seen:
                continue
            seen.add(cid)
            other = self.store.get_character(cid)
            if other is not None:                       # deleted since: the chat goes on without it
                out.append(other)
        return out

    @property
    def cast(self) -> list[dict]:
        """The chat's characters: the main one first, then each other binding's, once each."""
        return [self.character] + self.others

    @property
    def group(self) -> bool:
        return bool(self.others)

    def is_main(self, who: dict | None) -> bool:
        return who is None or who.get("id") == self.character.get("id")

    @staticmethod
    def card_of(who: dict) -> dict:
        return who.get("card") or {}

    def name_of(self, who: dict | None) -> str:
        who = who or self.character
        return self.card_of(who).get("name") or who.get("name") or "Character"

    def role_of(self, who: dict | None) -> str:
        """The binding role of a character ("main" unless the session said otherwise)."""
        cid = (who or self.character).get("id")
        for b in self.chat.get("bindings") or []:
            if isinstance(b, dict) and b.get("character_id") == cid and b.get("role"):
                return str(b["role"])
        return "main"

    def by_role(self, role: str) -> dict | None:
        """The character a binding role names, or None."""
        for b in self.chat.get("bindings") or []:
            if isinstance(b, dict) and b.get("role") == role:
                return next((c for c in self.cast if c.get("id") == b.get("character_id")), None)
        return None

    def by_name(self, name: str | None) -> dict | None:
        return next((c for c in self.cast if self.name_of(c) == name), None) if name else None

    def max_sentences_of(self, who: dict | None) -> int:
        value = ((self.card_of(who or self.character).get("extensions") or {}).get("parley") or {}).get("max_sentences")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return self.settings.max_sentences

    def named(self, text: str, skip: dict | None = None) -> dict | None:
        """The character `text` names first (whole name, or the first word of it), but `skip`; or None."""
        best = None
        for c in self.cast:
            if skip is not None and c.get("id") == skip.get("id"):
                continue
            name = self.name_of(c)
            calls = {name}
            first = name.split()[0] if name.split() else ""
            if first and first != name and first.lower().strip(".") not in NOT_A_NAME:
                calls.add(first)
            for call in calls:
                found = re.search(rf"(?<!\w){re.escape(call)}(?!\w)", text or "", re.IGNORECASE)
                if found and (best is None or found.start() < best[0]):
                    best = (found.start(), c)
        return best[1] if best else None

    def last_speaker(self) -> dict:
        """The character who spoke last in the chat, else the main one."""
        if self.group:
            for m in reversed(self.store.list_messages(self.chat_id)):
                if m["role"] == "char" and (m["text"] or "").strip():
                    return self.by_name(m["sender"]) or self.character
        return self.character

    def answerer(self, text: str) -> dict:
        """Who answers a line of the user's without asking the model: the character it names first, else
        whoever spoke last."""
        if not self.group:
            return self.character
        return self.named(text) or self.last_speaker()

    def _recent_lines(self, skip_id: int | None = None) -> list[str]:
        """The last lines of the chat as "Name: text", for the pick (group.pick_messages)."""
        out = []
        for h in self.history()[-(grp.RECENT + 1):]:
            if h["id"] == skip_id or not (h["text"] or "").strip():
                continue
            if h["role"] == "user":
                out.append(f"{self.user_name}: {h['text']}")
            elif h["role"] in ("char", "narration"):
                name = h["sender"] or (NARRATOR if h["role"] == "narration" else self.char_name)
                out.append(f"{name}: {display_text(h['text'], [name])}")
            elif h["role"] in ("event", "note"):
                out.append(f"({h['text']})")
        return out[-grp.RECENT:]

    async def _pick(self, line: str, model, fallback: dict, skip_id: int | None = None) -> dict:
        """Who answers `line` in a group chat when it names nobody: one short LLM request (group.py),
        else `fallback` (whoever spoke last)."""
        order = [fallback] + [c for c in self.cast if not self.is_same(c, fallback)]   # a small model leans first
        names = [self.name_of(c) for c in order]
        request = grp.pick_messages(self.user_name, [(self.name_of(c), self.card_of(c)) for c in order],
                                    self._recent_lines(skip_id), self.name_of(fallback), line)
        extra = {"dry_multiplier": 0} if self.settings.llm_dry_multiplier > 0 else {}   # no penalty for a name
        t0 = time.monotonic()
        try:
            async with asyncio.timeout(grp.PICK_TIMEOUT + 1):
                answer = await self.llm.complete(request, max_tokens=grp.MAX_TOKENS, model=model,
                                                 grammar=grp.grammar(names), temperature=0, timeout=grp.PICK_TIMEOUT,
                                                 **extra)
        except (LLMError, TimeoutError) as e:
            log(f"[turn] chat {self.chat_id}: the pick failed ({e or 'too slow'}); "
                f"{self.name_of(fallback)} answers, having spoken last")
            return fallback
        who = self.by_name(grp.parse(answer, names))
        log(f"[turn] chat {self.chat_id}: {self.name_of(who or fallback)} answers "
            f"({'picked' if who else 'no usable pick: spoke last'}, {time.monotonic() - t0:.2f} s)")
        return who or fallback

    @property
    def char_name(self) -> str:
        return self.card.get("name") or self.character.get("name") or "Character"

    @property
    def user_name(self) -> str:
        return self.settings.user_name

    @property
    def role(self) -> str:
        """The main character's binding role."""
        return self.role_of(self.character)

    @property
    def max_sentences(self) -> int:
        return self.max_sentences_of(self.character)

    @property
    def profile(self) -> str:
        """The chat's reply profile: its own (profile.set, or its scenario's), else the server's."""
        own = self.chat.get("profile") or ""
        return own if own in PROFILES else self.settings.reply_profile

    @property
    def react_gap(self) -> float:
        """Minimum seconds between event-driven replies: the profile's, unless react_gap is set."""
        return self.settings.gap_for(self.profile)

    @property
    def busy(self) -> bool:
        return self.turn is not None and not self.turn.done()

    @property
    def idle(self) -> bool:
        """Nothing running or about to: no turn (speech included), no held events or line, no decision pass."""
        return (not self.busy and not self.pending_events and self.forced is None and self.follow is None
                and (self.react_timer is None or self.react_timer.done())
                and (self.deciding is None or self.deciding.done())
                and (self.judging is None or self.judging.done()))

    def audio_listeners(self) -> bool:
        """Whether a subscriber plays audio (said hello with capabilities.audio "wav-http")."""
        return any(getattr(s, "audio", False) for s in self.subscribers)

    def listeners_changed(self):
        """A client came, went or changed its capabilities: re-check the speech wait."""
        if self.current is not None:
            self.current.wake.set()

    async def broadcast(self, msg: dict):
        for sub in list(self.subscribers):
            await sub.send(msg)

    async def set_state(self, state: str, speaker: str | None = None):
        """`speaker`: who is thinking or speaking (the character unless it is the narrator). The same state
        goes out again only with another speaker: in a group chat, once the pick says who answers."""
        speaker = (speaker or self.char_name) if state in ("thinking", "speaking") else None
        if state == self.state and speaker == self.state_speaker:
            return
        self.state = state
        self.state_speaker = speaker
        await self.broadcast({"type": "state", "state": state, "speaker": speaker})

    def message_count(self) -> int:
        return self.store.count_messages(self.chat_id)

    def flag_names(self) -> list[str]:
        return self.flags.names(time.time(), self.message_count())

    # ---- prompt -------------------------------------------------------------------

    def summary(self) -> dict | None:
        """The chat's rolling summary ({text, upto_id, updated}), when summaries are on."""
        return self.store.get_summary(self.chat_id) if self.settings.summary else None

    def history(self, after: int = 0) -> list[dict]:
        """The messages for the prompt, from the first one after `after` (what the summary covers)."""
        out = []
        for m in self.store.list_messages(self.chat_id):
            if m["id"] <= after:
                continue
            text = m["text"]
            if m["role"] in ("char", "narration") and m["heard_text"] is not None:
                text = m["heard_text"]          # only what the user actually heard
            if m["role"] == "narration":
                text = display_text(text, [m["sender"] or NARRATOR])   # no tags or markup in "(Narrator: ...)"
            out.append({"role": m["role"], "text": text, "sender": m["sender"], "id": m["id"]})
        return out

    def recent_lines(self, who: dict | None = None) -> list[tuple]:
        """The words of a character's last few lines (prompt.REPEAT_WINDOW), as the prompt has them."""
        name, out = self.name_of(who), []
        for h in reversed(self.history()):
            if h["role"] == "char" and (h["sender"] or self.char_name) == name and h["text"].strip():
                out.append(line_words(h["text"]))
                if len(out) >= REPEAT_WINDOW:
                    break
        return [w for w in out if w]

    def scenario(self) -> dict | None:
        """The chat's scenario (scenarios.scenario_view), read afresh so edits apply from the next turn."""
        scenario_id = self.chat.get("scenario_id")
        return scenario_view(self.store.get_scenario(scenario_id)) if scenario_id else None

    def build_prompt(self, kind: str = "reply", events: list[dict] = (), line: str | None = None, model=None,
                     again: bool = False, who: dict | None = None, after: str = "", own_words: bool = False):
        """The prompt for a turn of `kind`. `line`: what a prompted `say` is about, or what a
        narrator turn narrates; its instruction goes in the tail and is never stored. `model`
        (default: the current one) decides the system role: hosted models get a native one.
        `again`: the first try repeated a line, so the tail asks for new words. `who`: the character
        who speaks (default: the main one). `after`: for a follow-up, whose line it answers.
        `own_words`: the first try began with another character's name, so the tail asks for this one's."""
        flags = self.flag_names()
        contexts = [c.to_dict() for c in self.contexts.active(flags)]
        scenario = self.scenario()
        instruction, closing = "", ""
        if kind == "continue":
            instruction = CONTINUE_INSTRUCTION
        elif kind == "say" and line:
            instruction = say_instruction(line)
        elif kind == "narration":
            closing = narrate_instruction(line or "")
        elif kind == FOLLOW_UP and after:
            instruction = follow_instruction(after)
        if again:
            instruction = " ".join(i for i in (instruction, REPEAT_INSTRUCTION) if i)
        if own_words:
            instruction = " ".join(i for i in (instruction, OWN_WORDS_INSTRUCTION) if i)
        summary = self.summary()
        if model is None and self.hub.models is not None:
            model = self.own_model() or self.hub.models.chosen()
        holds = self.hub.models.context_of(model) if self.hub.models is not None else None
        builder = PromptBuilder(Budgets.from_settings(self.settings, holds), system_role=system_role_for(self.settings, model))
        return builder.build(
            card=self.card_of(who or self.character), user_name=self.user_name,
            history=self.history(summary["upto_id"] if summary else 0),
            scenario=scenario["setting"] if scenario else "", scenario_lore=lore_book(scenario),
            summary=summary["text"] if summary else "",
            contexts=contexts, events=[e["text"] for e in events], instruction=instruction, closing=closing,
            now=datetime.now(), max_sentences=self.max_sentences,
            attitude=self.attitude_line(who) if kind != "narration" else "",
            cast=[self.card_of(c) for c in self.cast] if self.group else ())

    # ---- attitude -----------------------------------------------------------------

    def attitude_slot(self, who: dict | None) -> str | None:
        """Where a character's attitude is kept in a message's meta (attitude.entry): None for the main one."""
        return None if self.is_main(who) else str(who.get("id"))

    def attitude(self, who: dict | None = None) -> att.Attitude:
        """How a character (default: the main one) feels about the user by now, from the messages there are."""
        who = who or self.character
        return att.current(self.store.list_messages(self.chat_id), self.card_of(who), self.attitude_slot(who))

    def attitudes(self) -> list[dict]:
        """Every character's attitude, with their binding role and name (session.started, the inspector)."""
        return [dict(self.attitude(c).to_dict(), role=self.role_of(c), name=self.name_of(c)) for c in self.cast]

    def attitude_line(self, who: dict | None = None) -> str:
        if not self.settings.attitude:
            return ""
        return att.prompt_line(self.attitude(who), self.name_of(who), self.user_name, self.temperament(who).shows)

    def temperament(self, who: dict | None = None) -> temperament.Temperament:
        return temperament.of(self.card_of(who or self.character))

    async def send_attitude(self, who: dict | None = None):
        """Every client in the chat gets `attitude`: one character's after a check or attitude.set, every
        character's (`who` None) when messages were deleted."""
        if self.settings.attitude:
            for c in [who] if who is not None else self.cast:
                await self.broadcast({"type": "attitude", "chat_id": self.chat_id, **self.attitude(c).to_dict(),
                                      "role": self.role_of(c), "name": self.name_of(c)})

    async def set_attitude(self, score: int, role: str = ""):
        """`attitude.set`: kept with the newest message, so a rollback takes it back too. `role`: whose
        (default: the main character's)."""
        if not self.settings.attitude:
            raise ProtocolError("feature_off", "Attitude is switched off on this server (PARLEY_ATTITUDE).")
        who = self.by_role(role) if role else self.character
        if who is None:
            raise ProtocolError("bad_request", f"No character of this chat has the role '{role[:40]}'.")
        messages = self.store.list_messages(self.chat_id)
        if not messages:
            raise ProtocolError("bad_request", "There is no message in this chat yet.")
        self._keep_attitude(messages[-1]["id"], {"score": att.clamp(score), "points": 0, "why": "", "set": True}, who)
        log(f"[attitude] chat {self.chat_id}: {self.name_of(who)}'s set to {att.clamp(score)}")
        await self.send_attitude(who)

    def _keep_attitude(self, message_id: int, value: dict, who: dict | None = None):
        slot = self.attitude_slot(who)
        if self.current is not None and self.current.id == message_id:
            self.current.attitudes[slot] = value    # the reply is written again when it ends and when its speech does
        message = self.store.get_message(message_id)
        if message is not None:
            self.store.update_message(message_id, meta=att.with_entry(message["meta"], slot, value))

    def _judge_after(self, cur: "Reply"):
        """Every chunk is out: start the attitude check beside the turn. It isn't
        urgent, so it leaves the GPU to the reply's voice first. Never awaited by the turn; a new turn
        stops it, and the next check makes up for it."""
        if not self.settings.attitude or cur.kind not in att.KINDS or not cur.queued or cur.who is None:
            return
        moments = att.unjudged([m for m in self.store.list_messages(self.chat_id) if m["id"] < cur.id],
                               self.user_name, self.attitude_slot(cur.who))
        if not moments:
            return
        model = None
        if self.hub.models is not None:
            model = self.hub.models.ready_for(cur.model) if cur.model else self.hub.models.ready()
            if model is None:
                return
        self._cancel_judging()
        self.judging = asyncio.get_running_loop().create_task(
            self._judge(self.turn_seq, cur.id, moments, model, self.deciding, cur.who))
        self.judging.add_done_callback(_quiet)

    async def _judge(self, seq: int, message_id: int, moments: list[dict], model, first: asyncio.Task | None,
                     who: dict | None = None):
        """How `who` (the reply's speaker; default: the main character) takes the moments."""
        who = who or self.character
        name = self.name_of(who)
        if first is not None and not first.done():
            await asyncio.wait({first})         # one slot: an action comes before this
        t0 = time.monotonic()
        extra = {"dry_multiplier": 0} if self.settings.llm_dry_multiplier > 0 else {}
        try:
            answer = await self.llm.complete(
                att.check_messages(self.card_of(who), name, self.user_name, moments), max_tokens=att.MAX_TOKENS,
                model=model, grammar=att.grammar(self.user_name), temperature=0, timeout=DECIDE_TIMEOUT, **extra)
        except LLMError as e:
            log(f"[attitude] chat {self.chat_id} #{message_id}: the check failed: {e}")
            return
        finally:
            self.hub.summaries.poke()
        found = att.parse(answer)
        if found is None or self.turn_seq != seq or self.store.get_message(message_id) is None:
            if found is None:
                log(f"[attitude] chat {self.chat_id} #{message_id}: no usable answer")
            return
        points, why = att.swung(found[0], self.temperament(who).swing), att.reason(found[1], moments, name, self.user_name)
        before = self.attitude(who).score
        score = att.moved(before, points)
        self._keep_attitude(message_id, {"score": score, "points": points, "why": why}, who)
        log(f"[attitude] chat {self.chat_id} #{message_id}: {name} {points:+d}, {before} -> {score} "
            f"({att.level(score)}, {time.monotonic() - t0:.2f} s)")
        if points:
            await self.send_attitude(who)

    def _cancel_judging(self):
        if self.judging is not None and not self.judging.done():
            self.judging.cancel()
        self.judging = None

    def inspect(self) -> dict:
        """What the next reply would be built from (the studio inspector)."""
        return {"prompt": self.build_prompt("react" if self.pending_events else "reply",
                                            self.pending_events, who=self.last_speaker()).to_dict(),
                "summary": self.summary(),
                "profile": self.profile,
                "scenario": self.scenario(),
                "flags": self.flag_names(),
                "contexts": [c.to_dict() for c in self.contexts.all()],
                "actions": self.action_states(),
                "pending_events": [dict(e) for e in self.pending_events],
                "pending_line": dict(self.forced) if self.forced else None,
                "attitude": self.attitude().to_dict() if self.settings.attitude else None,
                "attitudes": self.attitudes() if self.settings.attitude else None,
                "state": self.state}

    def summary_job(self):
        """The summary this chat needs next (summary.plan), or None."""
        if not self.settings.summary:
            return None
        prompt = self.build_prompt("reply")
        models = self.hub.models
        holds = models.context_of(self.own_model() or models.chosen()) if models is not None else None
        return plan(self.store, self.chat_id, prompt.stats.get("first_kept_id"), self.settings,
                    self.char_name, self.user_name, holds)

    # ---- input ----------------------------------------------------------------------

    async def say(self, text: str, reply: bool = True, meta: dict | None = None):
        """User input, typed (`say`) or spoken (an accepted stt.final, `meta` {"input": "speech"})."""
        self.hub.summaries.poke()
        async with self.lock:
            await self._cancel_turn()
            self._cancel_react_timer()
            self._drop_follow("the user spoke")
            self._flush_events()            # held events happened before this message
            self.store.add_message(self.chat_id, "user", self.user_name, text, meta=meta)
            if reply:                           # a waiting line goes after this reply
                who = self.named(text) if self.group else self.character
                if who is None and grp.is_short(text):
                    who = self.last_speaker()   # "And then?": carries on with whoever spoke last
                self._start_turn("reply", who=who, pick=text if who is None else "")
            else:
                await self.set_state("idle")
                await self.refresh_actions()
                if self.forced is not None:
                    self._start_forced()

    async def interrupt(self) -> bool:
        self.hub.summaries.poke()
        async with self.lock:
            cancelled = await self._cancel_turn()
            self._cancel_react_timer()
            self._drop_follow("interrupt")
            self._flush_events()
            self._drop_forced("interrupt")
            await self.set_state("idle")
            return cancelled

    async def command(self, name: str):
        if name == "summarize":
            raise ProtocolError("not_implemented", "There is no summarize command: the summary is written in "
                                                   "the background while the chat is idle (GET /api/chats/{id}/summary).")
        if name not in ("regenerate", "rollback", "continue"):
            raise ProtocolError("unknown_command", f"Unknown command '{name[:40]}'. "
                                "Known: regenerate, rollback, continue, new_chat, summarize.")
        self.hub.summaries.poke()
        async with self.lock:
            try:
                await self._command(name)
            finally:
                if self.forced is not None and not self.busy:
                    self._start_forced()        # rollback, or a command that failed, left the chat free

    async def _command(self, name: str):
        """regenerate, rollback or continue, under the lock."""
        await self._cancel_turn()
        self._cancel_react_timer()
        self._drop_follow(name)
        self._flush_events()
        messages = self.store.list_messages(self.chat_id)
        if name == "continue":
            self._start_turn("continue", who=self.last_speaker())
        elif name == "regenerate":
            if not messages:
                raise ProtocolError("nothing_to_regenerate", "There is no reply to regenerate yet.")
            last = messages[-1]
            if last["role"] == "char" and last["meta"].get("kind") == "greeting" and len(messages) == 1:
                raise ProtocolError("nothing_to_regenerate", "The greeting comes from the card; "
                                    "say something first.")
            removed, who = [], None
            if last["role"] == "char":
                removed = [last["id"]]
                who = self.by_name(last["sender"])      # the same character says it again
                self._delete(removed)
            if who is None:
                said = next((m["text"] for m in reversed(messages) if m["role"] == "user"), "")
                who = self.answerer(said)
            await self.broadcast({"type": "notice", "level": "info", "text": "Regenerating the last reply.",
                                  "command": "regenerate", "removed": removed})
            await self.send_attitude()
            self._start_turn("reply", who=who)
        else:  # rollback: the last user message and everything after it
            last_user = next((i for i in range(len(messages) - 1, -1, -1)
                              if messages[i]["role"] == "user"), None)
            if last_user is None:
                raise ProtocolError("nothing_to_roll_back", "There is no message of yours to roll back.")
            removed = [m["id"] for m in messages[last_user:]]
            self._delete(removed)
            await self.broadcast({"type": "notice", "level": "info",
                                  "text": f"Rolled back {len(removed)} message(s).",
                                  "command": "rollback", "removed": removed})
            await self.send_attitude()
            await self.set_state("idle")
            await self.refresh_actions()

    def _delete(self, ids: list[int]):
        """Delete messages; a summary that covered one of them goes too (store.delete_messages)."""
        if self.chat_id in self.store.delete_messages(ids):
            log(f"[summary] chat {self.chat_id}: dropped, it covered deleted messages; it is written again later")

    async def set_flags(self, set_items, clear_items):
        changed = self.flags.apply(set_items, clear_items, time.time(), self.message_count())
        if changed:
            self.store.save_flags(self.chat_id, self.flags.rows())
        await self.broadcast({"type": "flags", "flags": self.flag_names()})
        await self.refresh_actions()

    async def set_profile(self, profile: str):
        """`profile.set`: the chat's reply profile, stored with it. Every client in the chat gets
        `profile`. Events already waiting out the gap are rescheduled with the new one."""
        if profile not in PROFILES:
            raise ProtocolError("bad_request", f"'profile' is one of {', '.join(PROFILES)}.")
        self.store.set_chat_profile(self.chat_id, profile)
        self.chat["profile"] = profile
        log(f"[turn] chat {self.chat_id}: reply profile {profile} ({self.react_gap:g} s between event replies)")
        await self.broadcast({"type": "profile", "profile": self.profile})
        if self.pending_events and not self.busy and self.react_timer is not None and not self.react_timer.done():
            self._cancel_react_timer()
            self._schedule_react()

    async def event(self, route: str, text: str, key: str = "", priority: str = "normal",
                    source: str = "", ttl=None, exact: bool = False, role: str = ""):
        """`role`: for `say` and `react`, the binding role of the character who speaks or answers."""
        if route == "drop":
            return
        if role and self.by_role(role) is None:
            raise ProtocolError("bad_request", f"No character of this chat has the role '{role[:40]}'.")
        self.hub.summaries.poke()
        if route == "state":
            key = key or f"event.{source or 'client'}"
            if text:
                self.contexts.set(key, text, position="tail", ttl=ttl)
            else:
                self.contexts.clear(key=key)
            return
        if not text:
            raise ProtocolError("bad_request", f"A '{route}' event needs a text.")
        if route == "note":
            self.store.add_message(self.chat_id, "note", source, text)
            await self.refresh_actions()
            return
        if route == "react":
            self.pending_events.append({"text": text, "key": key, "source": source, "priority": priority,
                                        "at": time.time(), "role": role})
            del self.pending_events[:-MAX_PENDING_EVENTS]       # fold: keep the newest
            self._schedule_react(urgent=priority == "urgent")
            return
        if route in FORCED_ROUTES:
            await self.force(route, text, exact=exact, urgent=priority == "urgent", source=source,
                             role=role if route == "say" else "")
            return
        raise ProtocolError("not_implemented", f"The '{route}' event route arrives in a later phase.")

    # ---- forced lines: the `say` and `narrate` routes ------------------------------------

    async def force(self, route: str, text: str, exact: bool = False, urgent: bool = False, source: str = "",
                    role: str = ""):
        """A line the client asks for: the character says it (`say`) or the narrator narrates it
        (`narrate`), word for word with `exact`, else written by the LLM from a one-off instruction.
        Urgent: the turn in progress is cancelled and the line starts now. Otherwise it starts
        now if the chat is free, or waits for the turn to end; one line waits at most, the newest.
        `role`: who says a `say` line (default: the main character)."""
        line = {"route": route, "text": text, "exact": bool(exact), "source": source, "role": role}
        self.hub.summaries.poke()
        async with self.lock:
            self._drop_follow(f"a '{route}' line")
            if urgent:
                await self._cancel_turn()
                self._drop_forced(f"an urgent '{route}'")
                self._start_line(line)
            elif self.busy:
                self._drop_forced(f"a newer '{route}'")
                self.forced = line
            else:
                self._drop_forced(f"a newer '{route}'")     # one about to start after the last turn
                self._start_line(line)

    def _drop_forced(self, why: str):
        if self.forced is not None:
            log(f"[turn] chat {self.chat_id}: the waiting '{self.forced['route']}' line was dropped ({why})")
        self.forced = None
        if self.forced_timer is not None and not self.forced_timer.done():
            self.forced_timer.cancel()
        self.forced_timer = None

    def _start_line(self, line: dict) -> asyncio.Task:
        """Start the turn for a forced line (under the lock, with no turn running)."""
        kind = FORCED_ROUTES[line["route"]]
        who = (self.by_role(line["role"]) if line.get("role") else None) or self.character
        if line["exact"]:
            return self._start_turn(kind, text=macros(line["text"], self.name_of(who), self.user_name).strip(), who=who)
        return self._start_turn(kind, line=line["text"], who=who)

    def _start_forced(self):
        """The waiting line starts (under the lock, with no turn running)."""
        line, self.forced = self.forced, None
        if line is not None:
            self._start_line(line)

    def _schedule_forced(self):
        """A turn ended with a line waiting: start it once the lock is free, unless something else
        took the chat first (that turn starts it when it ends)."""
        if self.forced_timer is None or self.forced_timer.done():
            self.forced_timer = asyncio.get_running_loop().create_task(self._forced_later())
            self.forced_timer.add_done_callback(_quiet)

    async def _forced_later(self):
        async with self.lock:
            if not self.busy:
                self._start_forced()

    async def playback(self, message_id: int, chunk: int, state: str, t=None):
        report = {"chunk": chunk, "state": state, "t": t, "at": time.time()}
        cur = self.current
        if cur is not None and cur.id == message_id and not cur.settled:
            cur.playback.append(report)     # applied when the reply is settled
            del cur.playback[:-MAX_PLAYBACK_REPORTS]
            cur.timeline.report(chunk, state, time.monotonic())
            cur.wake.set()
            return
        msg = self.store.get_message(message_id)
        if msg is None or msg["chat_id"] != self.chat_id or msg["role"] not in ("char", "narration"):
            raise ProtocolError("not_found", f"There is no reply {message_id} in this chat.")
        meta = msg["meta"]
        reports = (meta.get("playback") or [])[-(MAX_PLAYBACK_REPORTS - 1):] + [report]
        meta["playback"] = reports
        heard = heard_from_playback(msg["text"], meta.get("chunks") or [], reports, meta.get("assumed") or ())
        self.store.update_message(message_id, heard_text=heard, meta=meta)

    # ---- actions ---------------------------------------------------------------------

    def declared(self) -> list:
        """The chat's actions: every connection's. A name a later connection declares again
        takes that connection's definition."""
        merged = {}
        for declared in self.actions.values():
            for a in declared:
                merged[a.name] = a
        return list(merged.values())

    def _find_action(self, name: str):
        return next((a for a in self.declared() if a.name == name), None)

    def eligible_actions(self) -> list:
        flags, now = set(self.flag_names()), time.time()
        return [a for a in self.declared() if a.eligible(flags, self.fired.get(a.name), now)]

    def action_states(self) -> list[dict]:
        """[{name, available}] for the `actions` frame and session.started."""
        flags, now = set(self.flag_names()), time.time()
        return [{"name": a.name, "available": a.eligible(flags, self.fired.get(a.name), now)}
                for a in self.declared()]

    async def declare_actions(self, subscriber, actions: list):
        """`actions.declare`: replace this connection's actions (an empty list clears them).
        Every client in the chat gets `actions`."""
        for a in actions:
            if a.role and self.by_role(a.role) is None:
                raise ProtocolError("bad_request", f"Action '{a.name}': no character of this chat has the role "
                                                   f"'{a.role}'.")
        self.actions.pop(subscriber, None)
        if actions:
            self.actions[subscriber] = actions
        log(f"[action] chat {self.chat_id}: {getattr(subscriber, 'name', 'a client')} declared "
            f"{len(actions)} action(s){': ' + ', '.join(a.name for a in actions) if actions else ''}")
        await self.refresh_actions(force=True)

    async def forget_actions(self, subscriber):
        """A connection left the chat: its actions go."""
        if self.actions.pop(subscriber, None) is not None:
            await self.refresh_actions()

    async def refresh_actions(self, force: bool = False):
        """Send `actions` when an action's eligibility changed (always with `force`), and wake up
        again when a cooldown ends or a flag runs out of time."""
        if not force and not self.actions and not self.actions_sent:
            return
        states = self.action_states()
        if force or states != self.actions_sent:
            self.actions_sent = states
            await self.broadcast({"type": "actions", "actions": states})
        self._actions_timer()

    def _actions_timer(self):
        if self.actions_timer is not None and not self.actions_timer.done():
            self.actions_timer.cancel()
        self.actions_timer = None
        if not self.actions:
            return
        now = time.time()
        times = [a.ready_at(self.fired.get(a.name)) for a in self.declared()]
        times += [f.get("expires_at") for f in self.flags.rows()]
        times = [t for t in times if t is not None and t > now]
        if times:
            self.actions_timer = asyncio.get_running_loop().create_task(self._actions_later(min(times) - now + 0.05))
            self.actions_timer.add_done_callback(_quiet)

    async def _actions_later(self, delay: float):
        await asyncio.sleep(delay)
        self.actions_timer = None
        await self.refresh_actions()

    async def run_action(self, name: str):
        """`action.run`: fire a declared action as if the decision pass had picked it."""
        action = self._find_action(name)
        if action is None:
            raise ProtocolError("not_found", f"No action '{name[:40]}' is declared in this chat.")
        if not action.eligible(self.flag_names(), self.fired.get(name), time.time()):
            raise ProtocolError("action_unavailable", f"The action '{name}' is not available now "
                                                      "(its 'when', 'once' or 'cooldown').")
        log(f"[action] chat {self.chat_id}: {name} (action.run)")
        await self.fire_action(action, None)

    async def fire_action(self, action, message_id: int | None, at_chunk: int | None = None,
                          who: dict | None = None):
        """An action fires: its flags, once and cooldown, its note in the history; then every
        client gets `action` (and `flags`, and `actions` if eligibility changed). `at_chunk`: the
        chunk of reply `message_id` it goes with (actions.speech_chunk), or None: at once. Who does
        it: the character of its `role`, else `who` (the reply's speaker), else the main one."""
        who = (self.by_role(action.role) if action.role else None) or who or self.character
        now = time.time()
        flagged = bool(action.set_flags or action.clear_flags)
        if flagged:
            try:
                if self.flags.apply(action.set_flags, action.clear_flags, now, self.message_count()):
                    self.store.save_flags(self.chat_id, self.flags.rows())
            except StateError as e:
                log(f"[action] chat {self.chat_id}: {action.name}: its flags were not applied: {e}")
        self.fired[action.name] = self.store.action_fired(self.chat_id, action.name, now)
        note = macros(action.note, self.name_of(who), self.user_name).strip() if action.note else ""
        if note:
            self.store.add_message(self.chat_id, "event", "action", note, meta={"action": action.name})
        await self.broadcast({"type": "action", "name": action.name, "message_id": message_id, "args": {},
                              "at_chunk": at_chunk, "role": self.role_of(who)})
        if flagged:
            await self.broadcast({"type": "flags", "flags": self.flag_names()})
        await self.refresh_actions()

    def _answered(self, reply_id: int, events: list[dict]) -> list[str]:
        """What a reply answers, for the decision pass: the user's lines since the character last
        spoke, then the events of this turn."""
        lines = []
        for m in reversed(self.store.page_messages(self.chat_id, before_id=reply_id)[0]):
            if m["role"] == "char":
                break
            if m["role"] == "user":
                lines.append(f'{self.user_name} says: "{act.one_line(m["text"])}"')
        happened = [f"({act.one_line(macros(e['text'], self.char_name, self.user_name))})" for e in events]
        return lines[:3][::-1] + happened[-3:]

    def _decide_after(self, cur: "Reply", events: list[dict]):
        """The reply's text is complete: start the decision pass beside the turn, if an action
        is eligible and the model is ready. Never awaited by the turn."""
        if cur.kind not in act.KINDS or not self.actions or not cur.queued:
            return
        if not getattr(self.settings, "auto_actions", True):
            return                          # PARLEY_AUTO_ACTIONS off: only action.run fires actions
        reply = display_text(self._reply_text(cur), [cur.speaker])
        role = self.role_of(cur.who)
        eligible = [a for a in self.eligible_actions() if not a.role or a.role == role]   # this character's
        if not reply or not eligible:
            return
        model = None
        if self.hub.models is not None:
            model = self.hub.models.ready_for(cur.model) if cur.model else self.hub.models.ready()
            if model is None:
                return                      # loading or held: no pass for this reply
        self._cancel_decision()
        chunks = [c.text for c in cur.queued]       # every chunk of the reply: its text is complete
        self.deciding = asyncio.get_running_loop().create_task(
            self._decide(self.turn_seq, cur.id, self._answered(cur.id, events), reply, eligible, model, chunks,
                         cur.who))
        self.deciding.add_done_callback(_quiet)

    async def _decide(self, seq: int, message_id: int, answered: list[str], reply: str, eligible: list, model,
                      chunks: list[str] = (), who: dict | None = None):
        names = [a.name for a in eligible]
        request = act.decision_messages(answered, reply, eligible, self.name_of(who), self.user_name)
        extra = {"dry_multiplier": 0} if self.settings.llm_dry_multiplier > 0 else {}   # no penalty for naming one
        t0 = time.monotonic()
        try:
            answer = await self.llm.complete(request, max_tokens=act.MAX_TOKENS, model=model,
                                             grammar=act.grammar(names), temperature=0, timeout=DECIDE_TIMEOUT,
                                             **extra)
        except LLMError as e:
            log(f"[action] chat {self.chat_id} #{message_id}: the decision pass failed: {e}")
            return
        took = time.monotonic() - t0
        if self.turn_seq != seq:
            return                          # a new turn started meanwhile
        if self.deciding is asyncio.current_task():
            self.deciding = None            # from here on, a new turn doesn't stop it
        self.hub.summaries.poke()
        name = act.pick(answer, names)
        if name is None:
            log(f"[action] chat {self.chat_id} #{message_id}: none ({took:.2f} s)")
            return
        action = self._find_action(name)
        if action is None or not action.eligible(self.flag_names(), self.fired.get(name), time.time()):
            log(f"[action] chat {self.chat_id} #{message_id}: {name} picked, but it is no longer available")
            return
        at_chunk = act.speech_chunk(action, list(chunks))
        log(f"[action] chat {self.chat_id} #{message_id}: {name}"
            f"{f' at chunk {at_chunk}' if at_chunk is not None else ''} ({took:.2f} s)")
        await self.fire_action(action, message_id, at_chunk, who)

    def _cancel_decision(self):
        if self.deciding is not None and not self.deciding.done():
            self.deciding.cancel()
        self.deciding = None

    # ---- greeting -------------------------------------------------------------------

    async def greet(self):
        """A new chat opens with the card's first message, sent (and voiced) like any reply.

        For text-only listeners it is out before this returns, as in P0. When it is voiced,
        this returns at once: the client must stay free to send playback reports."""
        text = macros(str(self.card.get("first_mes") or ""), self.char_name, self.user_name).strip()
        if not text:
            return
        async with self.lock:
            await self._cancel_turn()
            voiced = self._voiced()
            task = self._start_turn("greeting", text=text)
            if not voiced:
                await asyncio.wait({task})

    # ---- the turn ---------------------------------------------------------------------

    def _voiced(self) -> bool:
        return self.hub.speaks and self.audio_listeners()

    def voice_settings(self, kind: str, who: dict | None = None) -> dict:
        """Voice service /tts parameters for a turn: the speaking character's voice, or for a narrator
        turn PARLEY_NARRATOR_VOICE (else the default voice) in the main character's language."""
        if kind != "narration":
            return voice_params(self.card_of(who or self.character), self.settings.default_voice)
        ext = (self.card.get("extensions") or {}).get("parley")
        language = ext.get("language") if isinstance(ext, dict) else None
        narrator = {"extensions": {"parley": {"voice": self.settings.narrator_voice, "language": language}}}
        return voice_params(narrator, self.settings.default_voice)

    def _start_turn(self, kind: str, events: list[dict] = (), text: str | None = None,
                    line: str | None = None, who: dict | None = None, after: str = "", pick: str = "") -> asyncio.Task:
        """`text`: the words to speak as they are (the greeting, an exact `say` or `narrate`), with
        no LLM. `line`: what a prompted `say` or narrator turn is about. `who`: the character who
        speaks (default: the main one). `after`: for a follow-up, whose line it answers. `pick`: in a
        group chat with `who` None, the line the model picks a character to answer (`_pick`)."""
        self.turn_seq += 1
        self._cancel_decision()
        self._cancel_judging()
        self._drop_follow()                 # any other turn takes the chat first
        self.hub.summaries.poke()           # the LLM is needed: a summary in progress stops
        if who is None and not (pick and self.group):
            who = self.character
        self.turn = asyncio.get_running_loop().create_task(
            self._run_turn(kind, list(events), text, line, who, after, pick))
        return self.turn

    async def _cancel_turn(self) -> bool:
        self._cancel_decision()
        self._cancel_judging()
        task = self.turn
        if task is None or task.done():
            return False
        task.cancel()
        await asyncio.wait({task})          # unlike `await task`, never re-raises its cancellation
        return True

    def own_model(self) -> str:
        """The character's own chat model, or "" (none, or PARLEY_CHARACTER_MODELS off)."""
        return card_model(self.card) if getattr(self.settings, "character_models", True) else ""

    async def turn_model(self) -> str | None:
        """The model for this chat's next reply, ready to answer: the character's own (extensions.parley
        .model; loaded first when it is local and another one is in use), else the server-wide choice
        (loaded again if a character's own model replaced it). A switch of the local model interrupts
        replies in other chats first, as model.select does. A character's model that can't be used
        (gone from the list, a provider without its key) falls back to the server-wide choice, with a
        notice once per chat. Raises ModelUnavailable (a GPU hold, a failed load)."""
        models = self.hub.models
        if models is None:
            return None
        own = self.own_model()
        want = own or models.chosen()
        if not want or (not own and want == models.current):
            return await models.wait_ready()
        try:
            if models.switches_for(want):
                stopped = await self.hub.interrupt_all(skip=self)
                log(f"[models] chat {self.chat_id}: {self.char_name if own else 'the server'} uses '{want}'"
                    + (f"; interrupted {stopped} repl{'y' if stopped == 1 else 'ies'} in other chats" if stopped else ""))
            return await models.ensure_loaded(want)
        except ModelError as e:
            if isinstance(e, ModelUnavailable) or not own:
                raise e if isinstance(e, ModelUnavailable) else ModelUnavailable(e.text)
            if own not in self.model_warned:
                self.model_warned.add(own)
                log(f"[models] chat {self.chat_id}: {self.char_name}'s model '{own}' can't be used: {e.text}")
                await self.broadcast({"type": "notice", "level": "warning", "code": "model_unavailable",
                                      "text": f"{self.char_name}'s chat model '{own[:80]}' can't be used ({e.text}) "
                                              "Replies use the server's model."})
            fallback = models.chosen()
            if fallback and fallback != models.current:
                if models.switches_for(fallback):
                    await self.hub.interrupt_all(skip=self)
                return await models.ensure_loaded(fallback)
            return await models.wait_ready()

    def prepare_model(self):
        """When a chat opens: start getting the character's own model ready, so its first reply
        doesn't wait for the whole load. Nothing when the card names none."""
        if self.hub.models is None or not self.own_model():
            return
        task = asyncio.get_running_loop().create_task(self.turn_model())
        task.add_done_callback(_quiet)

    async def _run_turn(self, kind: str, events: list[dict], text: str | None = None, line: str | None = None,
                        who: dict | None = None, after: str = "", pick: str = ""):
        me = asyncio.current_task()
        t0 = time.monotonic()
        cur = None
        follow = None
        picking = who is None and bool(pick) and text is None
        who = who or self.last_speaker()        # while picking: until the pick says otherwise
        narration = kind == "narration"
        speaker = NARRATOR if narration else self.name_of(who)
        role = "narration" if narration else "char"
        try:
            if text is not None:                # the greeting or an exact line: no LLM, no wait for the model
                prompt = None
                msg = self.store.add_message(self.chat_id, role, speaker, text, meta={"kind": kind})
            else:
                await self.set_state("thinking", speaker)
                try:
                    model = await self.turn_model()
                except ModelUnavailable:
                    for e in events:            # they happened; keep them in history
                        self.store.add_message(self.chat_id, "event", e.get("source") or "", e["text"])
                    raise
                if picking:
                    said = self.store.list_messages(self.chat_id)[-1:] if kind == "reply" else []
                    who = await self._pick(pick, model, who, said[0]["id"] if said and said[0]["role"] == "user" else None)
                    speaker = self.name_of(who)
                    await self.set_state("thinking", speaker)       # again, if the pick named another
                prompt = self.build_prompt(kind, events, line, model=model, who=who, after=after)
                for e in events:                # in history from now on, before the reply
                    self.store.add_message(self.chat_id, "event", e.get("source") or "", e["text"])
                msg = self.store.add_message(self.chat_id, role, speaker, "", meta={"kind": kind})
            voiced = self._voiced()
            cur = self.current = Reply(msg["id"], kind, t0, SentenceChunker(speakers=[speaker]), voiced=voiced,
                                       timeline=Timeline(self.settings.playback_grace),
                                       params=self.voice_settings(kind, who) if voiced else {}, speaker=speaker,
                                       who=None if narration else who, labels=[speaker])
            if prompt is not None:
                cur.model = self.last_model = model
            await self.broadcast({"type": "reply.start", "message_id": cur.id, "speaker": speaker,
                                  "role": NARRATOR_ROLE if narration else self.role_of(who), "kind": kind})
            cur.sender = asyncio.get_running_loop().create_task(self._sender(cur))
            if prompt is None:
                self._queue_chunks(cur, cur.chunker.feed(text) + cur.chunker.flush(), 0)
            else:
                limit = NARRATION_SENTENCES if narration else self.max_sentences_of(who)
                # the user's name, and every character's but the speaker's, ends the reply where it starts a line
                stop = [f"\n{self.user_name}:"] + [f"\n{self.name_of(c)}:" for c in self.cast
                                                   if narration or not self.is_same(c, who)]
                if not narration:
                    cur.repeats = self.recent_lines(who)
                    if self.group:          # a reply that opens with another's name is that one's line
                        cur.others = label_re([self.name_of(c) for c in self.cast if not self.is_same(c, who)])
                while True:
                    stream = self.llm.stream(prompt.messages, max_tokens=self.settings.llm_max_tokens,
                                             stop=stop, model=model)
                    async with contextlib.aclosing(stream) as deltas:
                        async for delta in deltas:
                            if not cur.chunker.raw:
                                delta = delta.lstrip()      # chunk ranges then index the stored text
                                if not delta:
                                    continue
                            if self._queue_chunks(cur, cur.chunker.feed(delta), limit):
                                break
                        else:
                            self._queue_chunks(cur, cur.chunker.flush(), limit)
                    if cur.held:
                        # All of it is one of the last lines, or the start of one: a reply loop. Nothing of
                        # it went out. Write it again once, asking for new words; the events are stored by now.
                        log(f"[turn] chat {self.chat_id} #{cur.id}: the reply repeats one of the last "
                            f"{REPEAT_WINDOW} lines; writing it again")
                        self._restart(cur, "repeat")
                    elif cur.wrong:
                        # It opened with another character's name: that one's line. Nothing went out. Write
                        # it again once, asking for this character's own words; a name then is cut.
                        log(f"[turn] chat {self.chat_id} #{cur.id}: {speaker}'s reply began as another "
                            "character's line; writing it again")
                        self._restart(cur, "speaker")
                        cur.labels = [self.name_of(c) for c in self.cast]
                        cur.chunker = SentenceChunker(speakers=cur.labels)
                    else:
                        break
                    prompt = self.build_prompt(kind, (), line, model=model, again=cur.again == "repeat", who=who,
                                               after=after, own_words=cur.again == "speaker")
                self._decide_after(cur, events)
            cur.queue.put_nowait(None)
            await cur.sender                    # every chunk is out (each once its audio was ready)
            await self._finish(cur)
            if prompt is not None and cur.text:
                self._judge_after(cur)
            if not cur.settled:
                await self._await_playback(cur)
                self._write(cur, settle=True)
                spoken = cur.meta["timing"].get("spoken")
                log(f"[turn] chat {self.chat_id} #{cur.id}: speech ended {spoken:.2f} s after the start")
            follow = self._follow_up_for(cur)
            await self.set_state("idle")
        except asyncio.CancelledError:
            if cur is not None:
                await self._stop_pipeline(cur)
                if not cur.finished:
                    await self._finish(cur, cancelled=True)
                elif not cur.settled:           # cancelled while speaking: cut back to what was heard
                    cur.interrupted = True
                    heard = self._write(cur, settle=True)
                    await self.broadcast({"type": "reply.cancel", "message_id": cur.id,
                                          "heard_text": display_text(heard)})
                    log(f"[turn] chat {self.chat_id} #{cur.id}: speech interrupted, "
                        f"{len(heard)} of {len(cur.text)} characters heard")
            raise
        except ModelUnavailable as e:
            log(f"[turn] chat {self.chat_id}: no model: {e.text}")
            await self.broadcast({"type": "error", "code": e.code, "text": e.text})
            await self.set_state("idle")
        except Exception as e:  # noqa: BLE001  (LLMError, or a bug: either way the chat must go on)
            if not isinstance(e, LLMError):
                traceback.print_exc()
            code = "llm_error" if isinstance(e, LLMError) else "internal"
            if cur is not None:
                await self._stop_pipeline(cur)
                if not cur.finished:
                    await self._finish(cur, cancelled=True, error=str(e))
                elif not cur.settled:
                    self._write(cur, settle=True)
            log(f"[turn] chat {self.chat_id}: {e}")
            await self.broadcast({"type": "error", "code": code, "text": str(e)})
            await self.set_state("idle")
        finally:
            if self.turn is me:
                self.turn = None
            if self.current is cur:
                self.current = None
        if kind == "react":
            self.last_event_reply = time.monotonic()
        if self.forced is not None:
            self._schedule_forced()             # a line the client asked for goes before held events
        elif self.pending_events:
            self._schedule_react(held=True)
        elif follow is not None:
            self._schedule_follow(follow)       # nothing else waits: the character the reply named answers it
        self.hub.summaries.poke()
        await self.refresh_actions()

    # ---- follow-ups: a second character answers the first --------------------------------

    @staticmethod
    def is_same(a: dict | None, b: dict | None) -> bool:
        return a is not None and b is not None and a.get("id") == b.get("id")

    def _follow_up_for(self, cur: Reply) -> dict | None:
        """After a reply to the user or to events, in a group: the other character it names, if any,
        answers it next ({who, after}). A follow-up is never followed up, so one per user line."""
        if not self.group or cur.kind not in ("reply", "react") or cur.who is None:
            return None
        stored = self.store.get_message(cur.id)
        heard = (stored or {}).get("heard_text")
        text = display_text(heard if heard is not None else cur.text, [cur.speaker])
        other = self.named(text, skip=cur.who)
        return {"who": other, "after": cur.speaker} if other is not None else None

    def hearing(self) -> bool:
        """Whether a client's microphone is in the middle of an utterance (the user is talking)."""
        return any(getattr(s, "hearing", None) and s.hearing() for s in self.subscribers)

    def _schedule_follow(self, follow: dict):
        self.follow = follow
        self.follow_timer = asyncio.get_running_loop().create_task(self._follow_later())
        self.follow_timer.add_done_callback(_quiet)

    async def _follow_later(self):
        async with self.lock:
            follow, self.follow = self.follow, None
            if follow is None or self.busy:
                return
            if self.hearing():
                log(f"[turn] chat {self.chat_id}: {self.name_of(follow['who'])}'s follow-up was dropped "
                    "(the user is talking)")
                return
            self._start_turn(FOLLOW_UP, who=follow["who"], after=follow["after"])

    def _drop_follow(self, why: str = ""):
        if self.follow is not None and why:
            log(f"[turn] chat {self.chat_id}: {self.name_of(self.follow['who'])}'s follow-up was dropped ({why})")
        self.follow = None
        timer = self.follow_timer
        if timer is not None and not timer.done() and timer is not asyncio.current_task():
            timer.cancel()
        self.follow_timer = None

    # ---- the speech pipeline -------------------------------------------------------------

    def _queue_chunks(self, cur: Reply, chunks: list[Chunk], limit: int) -> bool:
        """Accept chunks whose text is final: start voicing each at once, and queue it for the
        sender. True once the sentence limit is reached (the rest is dropped). While the reply so
        far is the start of one of `cur.repeats`, its chunks are held instead: the first one that
        differs sends them all, and if none does, the reply is written again (`_run_turn`)."""
        loop = asyncio.get_running_loop()
        for c in chunks:
            if limit and len(cur.queued) >= limit:
                break
            if cur.others is not None and not cur.queued and self._begins_as_another(cur):
                cur.wrong = True                # nothing of it is queued: `_run_turn` writes it again
                return True
            if cur.first_text is None:
                cur.first_text = time.monotonic()
            cur.queued.append(c)
            task = None
            if cur.voiced:
                task = loop.create_task(self._synth(cur, c))
                task.add_done_callback(_quiet)
                cur.tts.append(task)
            if cur.repeats:
                cur.held.append((c, task))
                words = line_words(" ".join(h[0].text for h in cur.held))
                if words and any(r[:len(words)] == words for r in cur.repeats):
                    continue
                cur.repeats = []                # it says something new: no more checks
                for item in cur.held:
                    cur.queue.put_nowait(item)
                cur.held = []
            else:
                cur.queue.put_nowait((c, task))
        cur.limited = bool(limit and len(cur.queued) >= limit)
        return cur.limited

    @staticmethod
    def _begins_as_another(cur: Reply) -> bool:
        """Whether the reply opens, after an emotion tag if any, with another character's name label."""
        raw = cur.chunker.raw.lstrip()
        tag = TAG_RE.match(raw)
        return cur.others.match(raw[tag.end():] if tag else raw) is not None

    @staticmethod
    def _restart(cur: Reply, why: str):
        """Forget a reply none of whose chunks went out, to write it again without a check."""
        for _chunk, task in cur.held:
            if task is not None:
                task.cancel()
                cur.tts.remove(task)
        cur.held, cur.repeats, cur.queued, cur.others, cur.wrong = [], [], [], None, False
        cur.chunker = SentenceChunker(speakers=[cur.speaker])
        cur.first_text, cur.limited, cur.again = None, False, why

    async def _synth(self, cur: Reply, chunk: Chunk):
        names = None
        if chunk.emotion and str(cur.params.get("voice") or "").lower().startswith("clone:"):
            names = await self.hub.voice_names()    # for a per-emotion clip (speech.emotion_voice)
        async with self.hub.tts_slots:          # at most `tts_in_flight` requests open, oldest first
            if cur.voice_failed:
                raise VoiceError(cur.voice_failed)
            # cur.params as of now: a voice edited mid-reply applies from the next chunk voiced
            params = cur.params
            clip = emotion_voice(params.get("voice"), chunk.emotion, names)
            if clip:
                params = dict(params, voice=clip)
            if chunk.emotion:               # for voices that take directions
                params = dict(params, emotion=chunk.emotion)
            try:
                return await self.hub.voice.synthesize(chunk.text, params)
            except VoiceError as e:
                if not cur.voice_failed:
                    cur.voice_failed = str(e)
                    log(f"[voice] chat {self.chat_id} #{cur.id} chunk {chunk.index}: {e}. "
                        "The rest of this reply is text only.")
                raise

    async def _sender(self, cur: Reply):
        """Send the queued chunks strictly in order, each once its audio is ready (or failed)."""
        while True:
            item = await cur.queue.get()
            if item is None:
                return
            chunk, task = item
            audio = duration = None
            if task is not None:
                try:
                    audio_id, duration = await task
                    audio = f"/audio/{audio_id}.wav"
                except VoiceError:
                    duration = None             # cur.voice_failed says why
            now = time.monotonic()
            if not cur.sent:
                cur.first = now
                await self.set_state("speaking", cur.speaker)
            if task is not None and audio is None and not cur.noticed:
                cur.noticed = True
                await self.broadcast({"type": "notice", "level": "warning", "code": "voice_unavailable",
                                      "message_id": cur.id,
                                      "text": f"No voice for this reply ({cur.voice_failed or 'the voice service failed'}); "
                                              "it goes on as text only."})
            if audio is not None and cur.first_audio is None:
                cur.first_audio = now
            cur.sent.append(chunk)
            cur.audio[chunk.index] = (audio, duration)
            cur.timeline.sent(chunk.index, duration if audio else None, time.monotonic())
            await self.broadcast(self._chunk_msg(cur.id, chunk, audio, duration))

    async def _stop_pipeline(self, cur: Reply):
        """Cancel the sender and every synthesis still running; nothing more goes out."""
        tasks = [t for t in cur.tts if not t.done()]
        if cur.sender is not None and not cur.sender.done():
            tasks.append(cur.sender)
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks)

    async def _await_playback(self, cur: Reply):
        """Speaking lasts until the last voiced chunk is reported finished or skipped, or its
        expected end plus the grace time passes, or no audio client is left."""
        while True:
            cur.wake.clear()
            if not self.audio_listeners():
                return
            end = cur.timeline.end_time()
            if end is None:
                return
            delay = end - time.monotonic()
            if delay <= 0:
                return
            # Not asyncio.wait_for: on Python 3.11 it swallows a cancel that arrives just as the
            # event is set (a playback report right before a new `say`), and the turn would then
            # run on until the speech timeout. asyncio.timeout keeps the two apart.
            try:
                async with asyncio.timeout(delay):
                    await cur.wake.wait()
            except TimeoutError:
                pass

    @staticmethod
    def _chunk_msg(message_id: int, c: Chunk, audio: str | None = None, duration: float | None = None) -> dict:
        return {"type": "reply.chunk", "message_id": message_id, "index": c.index, "text": c.text,
                "emotion": c.emotion, "audio": audio, "duration": duration, "range": [c.start, c.end]}

    @staticmethod
    def _reply_text(cur: Reply) -> str:
        """The reply as stored: the raw text, cut after the last chunk when the sentence limit stopped it."""
        raw = cur.chunker.raw
        return (raw[:cur.queued[-1].end] if cur.limited and cur.queued else raw).strip()

    def _write(self, cur: Reply, settle: bool) -> str:
        """Store the reply with what has been heard so far; returns that heard text (raw)."""
        now = time.monotonic()
        heard_set = cur.timeline.heard(now)
        speakers = cur.labels or [cur.speaker or self.char_name]
        heard = strip_labels(heard_text(cur.text, cur.meta["chunks"], heard_set), speakers)
        meta = dict(cur.meta)
        meta["assumed"] = sorted(heard_set - cur.timeline.reported())
        if cur.playback:
            meta["playback"] = cur.playback[-MAX_PLAYBACK_REPORTS:]
        if cur.interrupted:
            meta["interrupted"] = True
        for slot, value in cur.attitudes.items():
            meta = att.with_entry(meta, slot, value)
        if settle:
            cur.settled = True
            if cur.voiced and cur.timeline.has_audio:
                meta["timing"] = dict(meta["timing"], spoken=round(now - cur.t0, 3))
        cur.meta = meta
        self.store.update_message(cur.id, text=strip_labels(cur.text, speakers), heard_text=heard, meta=meta)
        return heard

    async def _finish(self, cur: Reply, cancelled: bool = False, error: str | None = None):
        """All chunks are out (reply.end) or the turn was cancelled (reply.cancel): store it."""
        cur.finished = True     # the store is updated before the first await below
        text = self._reply_text(cur)
        now = time.monotonic()

        def since(t):
            return round(t - cur.t0, 3) if t is not None else None
        timing = {"first_chunk": since(cur.first), "first_text": since(cur.first_text),
                  "first_audio": since(cur.first_audio), "total": round(now - cur.t0, 3)}
        if not text or (not cur.sent and not cancelled):
            # Nothing usable: drop the placeholder rather than keep an empty message
            cur.settled = True
            self.store.delete_messages([cur.id])
            await self.broadcast({"type": "reply.cancel", "message_id": cur.id, "heard_text": ""})
            if not cancelled and not error:
                await self.broadcast({"type": "error", "code": "empty_reply",
                                      "text": "The LLM returned nothing speakable."})
            log(f"[turn] chat {self.chat_id} #{cur.id} {cur.kind}: "
                f"{'cancelled' if cancelled else 'empty'} after {timing['total']:.2f} s")
            return
        chunks = []
        for c in cur.sent:
            audio, duration = cur.audio.get(c.index, (None, None))
            chunks.append(dict(c.to_dict(), audio=audio, duration=duration))
        cur.text = text
        cur.meta = {"kind": cur.kind, "chunks": chunks, "timing": timing}
        if cur.voiced:
            cur.meta["voiced"] = True
        if cur.voice_failed:
            cur.meta["voice_error"] = cur.voice_failed
        if cancelled:
            cur.meta["cancelled"] = True
        if cur.limited:
            cur.meta["limited"] = True
        if cur.again == "repeat":
            cur.meta["repeat"] = True       # the first try repeated a line and was written again
        elif cur.again == "speaker":
            cur.meta["wrong_speaker"] = True    # the first try began as another character's line
        if error:
            cur.meta["error"] = error
        # With audio still to play, the heard text is settled when speech ends; else now.
        speech_left = cur.voiced and cur.timeline.has_audio and not cancelled
        heard = self._write(cur, settle=not speech_left)
        if cancelled:
            await self.broadcast({"type": "reply.cancel", "message_id": cur.id, "heard_text": display_text(heard)})
        else:
            await self.broadcast({"type": "reply.end", "message_id": cur.id, "speaker": cur.speaker or self.char_name,
                                  "text": " ".join(c.text for c in cur.sent), "chunks": len(cur.sent),
                                  "timing": timing})
        parts = [f"{label} {timing[key]:.2f} s" for key, label in
                 (("first_text", "first text"), ("first_audio", "first audio"), ("first_chunk", "first chunk"))
                 if timing[key] is not None]
        log(f"[turn] chat {self.chat_id} #{cur.id} {cur.kind}: {', '.join(parts + [''])}"
            f"{timing['total']:.2f} s total, {len(cur.sent)} chunk(s)"
            f"{', voiced' if cur.voiced else ''}{', cancelled' if cancelled else ''}"
            f"{', limited' if cur.limited else ''}{', voice failed' if cur.voice_failed else ''}")

    # ---- event scheduler ----------------------------------------------------------------

    def _schedule_react(self, urgent: bool = False, held: bool = False):
        if self.react_timer is not None and not self.react_timer.done():
            if not urgent:
                return                      # this event joins the turn already scheduled
            self.react_timer.cancel()
        delay = 0.0 if (urgent or held) else self.settings.react_window
        gap_left = self.last_event_reply + self.react_gap - time.monotonic()
        self.react_timer = asyncio.get_running_loop().create_task(self._react_later(max(delay, gap_left)))

    async def _react_later(self, delay: float):
        if delay > 0:
            await asyncio.sleep(delay)
        async with self.lock:
            if self.busy:
                return                      # held: the running turn schedules it when it ends
            if self.forced is not None:
                self._start_forced()        # a waiting `say` / `narrate` line goes first; it schedules these
                return
            if not self.pending_events:
                return
            events, self.pending_events = self.pending_events, []
            roles = [e["role"] for e in events if e.get("role")]
            who = self.by_role(roles[-1]) if roles else None
            if who is None and not self.group:
                who = self.character
            self._start_turn("react", events, who=who,
                             pick=" ".join(f"({e['text']})" for e in events) if who is None else "")

    def _cancel_react_timer(self):
        if self.react_timer is not None and not self.react_timer.done():
            self.react_timer.cancel()
        self.react_timer = None

    def _flush_events(self):
        """Write held react events into history without replying to them."""
        for e in self.pending_events:
            self.store.add_message(self.chat_id, "event", e.get("source") or "", e["text"])
        self.pending_events = []

    async def close(self):
        self._cancel_react_timer()
        self._drop_forced("the chat closed")
        self._drop_follow("the chat closed")
        if self.actions_timer is not None and not self.actions_timer.done():
            self.actions_timer.cancel()
        async with self.lock:
            await self._cancel_turn()
            self._flush_events()


class Hub:
    """The runtimes of the chats that have a session open."""

    def __init__(self, settings, store, llm, voice=None, models=None):
        self.settings = settings
        self.store = store
        self.llm = llm
        self.voice = voice              # CoquiVoice (or a test double); None: text only
        self.models = models            # models.ModelManager; None: replies never wait for a model
        self.tts_slots = asyncio.Semaphore(settings.tts_in_flight)
        self.runtimes: dict[int, ChatRuntime] = {}
        self.summaries = Summarizer(self)   # the rolling summaries, written while all is idle

    @property
    def speaks(self) -> bool:
        """Whether replies are spoken: a voice service, and PARLEY_TTS on (off: text only; the
        voice lists still work)."""
        return self.voice is not None and getattr(self.settings, "tts", True)

    def attach(self, chat: dict, character: dict, subscriber) -> ChatRuntime:
        rt = self.runtimes.get(chat["id"])
        if rt is None:
            rt = self.runtimes[chat["id"]] = ChatRuntime(self, chat, character)
        rt.subscribers.add(subscriber)
        rt.listeners_changed()
        self.summaries.poke()               # a resumed chat may have messages to fold in
        return rt

    async def detach(self, rt: ChatRuntime, subscriber):
        rt.subscribers.discard(subscriber)
        rt.listeners_changed()
        if not rt.subscribers and self.runtimes.get(rt.chat_id) is rt:
            del self.runtimes[rt.chat_id]
            await rt.close()
        else:
            await rt.forget_actions(subscriber)     # actions belong to the connection that declared them

    async def voice_names(self) -> list[str]:
        """The voice service's voices, cached briefly (for per-emotion clips); [] if unknown."""
        fetch = getattr(self.voice, "cached_voices", None)
        return await fetch() if fetch is not None else []

    def runtime_for(self, chat: dict, character: dict) -> ChatRuntime:
        """The live runtime, or a detached one for inspecting a chat nobody has open."""
        return self.runtimes.get(chat["id"]) or ChatRuntime(self, chat, character)

    def character_changed(self, character: dict):
        """A character was edited: open chats build their next prompt from the new card, and its
        voice settings apply from the next chunk voiced (even mid-reply)."""
        for rt in self.runtimes.values():
            cid = character.get("id")
            if rt.character.get("id") == cid:
                rt.character = character
            rt.others = [character if c.get("id") == cid else c for c in rt.others]
            cur = rt.current
            if cur is not None and cur.voiced and (cur.who is None or cur.who.get("id") == cid):
                if cur.who is not None:
                    cur.who = character
                cur.params = rt.voice_settings(cur.kind, cur.who)

    def scenario_deleted(self, scenario_id: int):
        """A scenario was deleted: its open chats go on without one (the store already says so)."""
        for rt in self.runtimes.values():
            if rt.chat.get("scenario_id") == scenario_id:
                rt.chat["scenario_id"] = None

    async def interrupt_all(self, skip=None) -> int:
        """Stop every reply in progress, in every chat (but `skip`'s), as `interrupt` does. Returns how many."""
        stopped = 0
        for rt in list(self.runtimes.values()):
            if rt is not skip:
                stopped += bool(await rt.interrupt())
        return stopped

    async def speak(self, text: str, character: dict | None) -> tuple[str, str, float]:
        """One-off speech outside any chat (`tts`): (the clean text spoken, audio id, duration).
        The same text cleanup and voice settings as reply chunks, and the same in-flight limit;
        nothing is stored in a chat. Raises ProtocolError (nothing to speak) or VoiceError."""
        card = (character or {}).get("card") or {}
        name = str(card.get("name") or (character or {}).get("name") or "")
        # chunker.speakable, keeping the first emotion tag for a per-emotion clip
        chunks = [c for c in split_text(macros(text, name, self.settings.user_name), min_words=1,
                                        max_chars=10 ** 6, speakers=[name] if name else ()) if c.text]
        clean = " ".join(c.text for c in chunks)
        if not clean:
            raise ProtocolError("bad_request", "There is nothing to speak once tags and markup are removed.")
        if self.voice is None:
            raise VoiceError("speech is off (PARLEY_VOICE_URL is empty)")
        if not self.speaks:
            raise VoiceError("speech output is off on this server (PARLEY_TTS=off)")
        params = voice_params(card, self.settings.default_voice)
        if chunks[0].emotion and str(params.get("voice") or "").lower().startswith("clone:"):
            clip = emotion_voice(params["voice"], chunks[0].emotion, await self.voice_names())
            if clip:
                params = dict(params, voice=clip)
        if chunks[0].emotion:
            params = dict(params, emotion=chunks[0].emotion)
        async with self.tts_slots:
            audio_id, duration = await self.voice.synthesize(clean, params)
        return clean, audio_id, duration

    async def end_character(self, character_id: int, reason: str):
        """Close every open chat of a character that is about to be deleted; chats it is only in go on
        without it."""
        for rt in self.runtimes.values():
            rt.others = [c for c in rt.others if c.get("id") != character_id]
        for rt in [r for r in self.runtimes.values() if r.character.get("id") == character_id]:
            for sub in list(rt.subscribers):
                await sub.session_closed(rt, reason)
            self.runtimes.pop(rt.chat_id, None)
            await rt.close()

    async def close(self):
        await self.summaries.close()
        for rt in list(self.runtimes.values()):
            await rt.close()
        self.runtimes.clear()
