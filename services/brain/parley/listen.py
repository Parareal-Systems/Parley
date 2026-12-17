"""Speech input (docs/ARCHITECTURE.md, Speech input; docs/PROTOCOL.md, Microphone).

A client streams microphone PCM (`mic.start`, binary frames, `mic.stop`). Per connection:

    PCM at the device rate -> Resampler (16 kHz) -> Stream: VAD windows and endpointing
        -> stt.state (speaking or not), stt.partial (a re-decode about every second)
        -> stt.final once an utterance ends, after the hallucination guard (`judge`)
        -> an accepted final goes to the chat exactly like `say`

Everything here runs in stream time (sample counts), so endpointing is deterministic and the
tests can feed audio faster than real time. Only the push-to-talk audio timeout uses the clock.

Standard library only: the Whisper backend is whisper.py and the resampler resample.py (both
numpy), imported only when needed. The fake backend (PARLEY_STT=fake) needs neither: an energy
VAD and the transcript "test speech of N.N seconds".
"""
from __future__ import annotations

import array
import asyncio
import math
import re
import sys
import traceback
import unicodedata
from collections import deque
from dataclasses import dataclass

from . import log

RATE = 16000                    # what the VAD and Whisper take
MIN_RATE, MAX_RATE = 8000, 96000
MAX_FRAME = 256 * 1024          # bytes in one binary frame (2.7 s at 48 kHz); larger ones are refused
MODES = ("open", "ptt")
REASONS = ("too_short", "no_speech", "low_confidence", "phantom", "empty", "backchannel")
TAIL_SECONDS = 0.3              # silence kept after the last speech window
NEG_OFFSET = 0.15               # once speaking, a window stays speech down to threshold - this (Silero's rule)


class STTError(Exception):
    """Speech input cannot work (no model, the model failed to load, a decode failed)."""


# ---- the hallucination guard -------------------------------------------------------------

# Whisper's well-known outputs for silence, noise and music: subtitle credits and video
# sign-offs from its training data. Compared after `normalize` (case, punctuation and
# apostrophes ignored). Plain "thank you" is left out on purpose: it is a real thing to say
# to a character, and the VAD plus the no-speech and log-probability checks come first.
PHANTOM_PHRASES = {
    "you", "thank you for watching", "thanks for watching", "thank you so much for watching",
    "thank you very much for watching", "thank you for watching and see you next time",
    "thanks for watching and see you next time", "thank you for watching please subscribe",
    "please subscribe", "like and subscribe", "please like and subscribe",
    "dont forget to like and subscribe", "subscribe to my channel", "please subscribe to my channel",
    "see you in the next video", "see you next video", "i will see you in the next video",
    "music", "upbeat music", "soft music", "blank audio", "silence", "applause", "laughter", "inaudible",
    "no audio", "foreign", "foreign language", "speaking foreign language",
    # the same in other languages
    "untertitel im auftrag des zdf", "untertitelung im auftrag des zdf", "untertitel der amara org community",
    "sous titres réalisés para la communauté damara org", "sous titrage st 501",
    "продолжение следует", "субтитры сделал dimatorzok", "ご視聴ありがとうございました", "谢谢观看",
    "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
}
PHANTOM_PREFIXES = (
    "subtitles by", "subtitle by", "subtitled by", "subtitling by", "subtitles made by", "captions by",
    "captioned by", "captioning by", "closed captioning by", "transcribed by", "transcription by",
    "translated by", "translation by", "untertitel von", "untertitel im auftrag", "sous titres par",
    "sous titrage", "subtítulos por", "subtítulos realizados por", "sottotitoli a cura di",
    "sottotitoli creati dalla comunità",
)
PHANTOM_PARTS = ("amara org",)
# A whole utterance in brackets is an annotation ("[Music]", "(upbeat music)", "* sighs *", "♪ ♪").
ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|♪+[^♪]*♪*|♫+")

# Short listener noises that must not interrupt a character who is speaking (barge-in).
BACKCHANNEL_WORDS = {
    "mhm", "mmhm", "mhmm", "mmhmm", "mm", "mmm", "hm", "hmm", "hmmm", "uh", "huh", "uhhuh", "um", "uhm",
    "ah", "aha", "ahh", "oh", "ooh", "yeah", "yea", "yep", "yup", "yes", "ok", "okay", "right", "sure", "alright",
}
MAX_BACKCHANNEL_WORDS = 4


def normalize(text: str) -> str:
    """Lower case, no apostrophes, punctuation and symbols as spaces, single spaces."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = re.sub(r"['’ʼ`]", "", text)
    text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
    return " ".join(text.split())


def is_phantom(text: str) -> bool:
    """A known Whisper hallucination (see PHANTOM_PHRASES), or only bracketed annotations."""
    raw = (text or "").strip()
    if raw and not normalize(ANNOTATION.sub(" ", raw)) and ANNOTATION.search(raw):
        return True
    norm = normalize(raw)
    if not norm:
        return False
    return (norm in PHANTOM_PHRASES or norm.startswith(PHANTOM_PREFIXES)
            or any(part in norm for part in PHANTOM_PARTS))


def is_backchannel(text: str) -> bool:
    """"mhm", "uh-huh", "yeah, okay", ...: up to a few words, all from BACKCHANNEL_WORDS."""
    words = normalize(text).split()
    return 0 < len(words) <= MAX_BACKCHANNEL_WORDS and all(w in BACKCHANNEL_WORDS for w in words)


@dataclass
class Transcript:
    text: str
    no_speech: float = 0.0      # Whisper's no-speech probability (the highest of its segments)
    logprob: float = 0.0        # average token log probability
    language: str | None = None
    seconds: float = 0.0        # decode time


def judge(t: Transcript, settings) -> str | None:
    """Why a transcript is rejected (a REASONS entry), or None to accept it."""
    if not normalize(ANNOTATION.sub(" ", t.text or "")) and not ANNOTATION.search(t.text or ""):
        return "empty"
    if t.no_speech >= settings.stt_no_speech:
        return "no_speech"
    if t.logprob < settings.stt_logprob:
        return "low_confidence"
    if is_phantom(t.text):
        return "phantom"
    return None


# ---- voice activity ----------------------------------------------------------------------

class EnergyVAD:
    """The fake backend's VAD: speech when a 30 ms window's RMS is above -40 dBFS."""
    window = 480
    threshold_db = -40.0

    def __call__(self, pcm: bytes) -> float:
        samples = array.array("h")
        samples.frombytes(pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        if not samples:
            return 0.0
        rms = math.sqrt(sum(s * s for s in samples) / len(samples))
        db = 20 * math.log10(rms / 32768) if rms > 0 else -120.0
        return 1.0 if db > self.threshold_db else 0.0


@dataclass
class Utterance:
    id: int
    pcm: bytes          # 16 kHz s16le: pre-roll, the speech, and up to TAIL_SECONDS of silence after it
    speech: float       # seconds of speech the VAD heard (the `duration` in stt.final)
    cause: str          # silence (open mic), max (cut at stt_max_seconds), stop (mic.stop), timeout (ptt)


class Stream:
    """One microphone stream's endpointing at 16 kHz. No I/O: `feed`, `stop` and `timeout`
    return events for the caller to act on, in order:
        ("speaking", bool)                      the VAD's speech start / end
        ("partial", utterance id, pcm, speech)  time for a partial decode (about every stt_partial_every)
        ("final", Utterance)                    an utterance ended

    open: an utterance starts at the first speech window, with stt_preroll_ms of audio before
          it, and ends after stt_silence_ms of silence.
    ptt:  the same start, but silence does not end it: mic.stop does, or the audio stopping
          for stt_ptt_timeout (the caller's clock). A mic.stop with no speech at all still
          gives a final (speech 0), so a push-to-talk client always gets one per press.
    Both cut an utterance at stt_max_seconds and carry on."""

    def __init__(self, vad, mode: str, settings):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.vad = vad
        self.mode = mode
        self.window = int(vad.window)
        self.wbytes = self.window * 2
        self.threshold = settings.stt_vad_threshold
        self.neg_threshold = max(self.threshold - NEG_OFFSET, 0.01)
        self.silence = int(settings.stt_silence_ms * RATE / 1000)
        self.preroll = deque(maxlen=max(0, math.ceil(settings.stt_preroll_ms * RATE / 1000 / self.window)))
        self.max_samples = int(settings.stt_max_seconds * RATE)
        self.partial_every = int(settings.stt_partial_every * RATE)
        self.tail_bytes = 2 * min(self.silence, int(TAIL_SECONDS * RATE))
        self.pending = bytearray()
        self.utt: bytearray | None = None
        self.utt_id = 0
        self.speaking = False
        self.speech_samples = 0
        self.silent = 0                 # samples since the last speech window
        self.last_speech_end = 0        # byte offset in utt just after the last speech window
        self.partial_at = 0             # utterance length (samples) at the last partial
        self.produced = False           # a final came out of this stream
        self.windows = 0                # for summary(): windows seen, all-zero ones, peak, top VAD score
        self.zero_windows = 0
        self.peak = 0
        self.top_p = 0.0
        self.starts = 0                 # utterances the VAD started

    @property
    def in_utterance(self) -> bool:
        return self.utt is not None

    def feed(self, pcm: bytes) -> list:
        events: list = []
        self.pending += pcm
        while len(self.pending) >= self.wbytes:
            window = bytes(self.pending[:self.wbytes])
            del self.pending[:self.wbytes]
            self._window(window, events)
        return events

    def stop(self) -> list:
        """End now (mic.stop): the rest of the audio (padded to a window), then the utterance."""
        events = self._flush()
        if self.utt is not None:
            self._end("stop", events)
        elif self.mode == "ptt" and not self.produced:
            self.utt_id += 1
            events.append(("final", Utterance(self.utt_id, b"", 0.0, "stop")))
            self.produced = True
        return events

    def timeout(self) -> list:
        """Push-to-talk audio stopped arriving: end the utterance in progress, if any."""
        if self.utt is None:
            return []
        events = self._flush()
        if self.utt is not None:
            self._end("timeout", events)
        return events

    def _flush(self) -> list:
        events: list = []
        if self.pending:
            window = bytes(self.pending) + bytes(self.wbytes - len(self.pending))
            self.pending.clear()
            self._window(window, events)
        return events

    def summary(self) -> str:
        """What this stream heard, for the log: how much arrived as digital silence (all zeros: a
        client muting its mic), the loudest sample, and the VAD's top score against its threshold."""
        if not self.windows:
            return "no audio"
        peak = f"{20 * math.log10(self.peak / 32768):.0f} dBFS" if self.peak else "none"
        return (f"{self.windows * self.window / RATE:.1f} s of audio, {self.zero_windows / self.windows:.0%} of it "
                f"zeros, peak {peak}, speech score up to {self.top_p:.2f} (speech starts at {self.threshold:.2f}), "
                f"{self.starts} utterance(s)")

    def _stats(self, window: bytes, p: float):
        self.windows += 1
        self.top_p = max(self.top_p, p)
        if window.count(0) == len(window):
            self.zero_windows += 1
            return
        samples = array.array("h")
        samples.frombytes(window)
        if sys.byteorder != "little":
            samples.byteswap()
        self.peak = max(self.peak, max(samples), -min(samples))

    def _window(self, window: bytes, events: list):
        p = self.vad(window)
        self._stats(window, p)
        if self.utt is None:
            if p < self.threshold:
                self.preroll.append(window)
                return
            self.starts += 1
            self.utt = bytearray(b"".join(self.preroll))
            self.preroll.clear()
            self.utt_id += 1
            self.speech_samples = self.silent = self.partial_at = 0
            self.speaking = False
            voiced = True
        else:
            voiced = p >= (self.neg_threshold if self.speaking else self.threshold)
        self.utt += window
        if voiced:
            self.speech_samples += self.window
            self.silent = 0
            self.last_speech_end = len(self.utt)
            if not self.speaking:
                self.speaking = True
                events.append(("speaking", True))
        else:
            self.silent += self.window
            if self.speaking and self.silent >= self.silence:
                self.speaking = False
                events.append(("speaking", False))
                if self.mode == "open":
                    self._end("silence", events)
                    return
        length = len(self.utt) // 2
        if length >= self.max_samples:
            self._end("max", events)
            return
        if self.speaking and self.partial_every > 0 and length - self.partial_at >= self.partial_every:
            self.partial_at = length
            events.append(("partial", self.utt_id, self._audio(), self.speech_samples / RATE))

    def _audio(self) -> bytes:
        return bytes(self.utt[:min(len(self.utt), self.last_speech_end + self.tail_bytes)])

    def _end(self, cause: str, events: list):
        if self.speaking:
            self.speaking = False
            events.append(("speaking", False))
        events.append(("final", Utterance(self.utt_id, self._audio(), self.speech_samples / RATE, cause)))
        self.produced = True
        self.utt = None
        self.silent = self.speech_samples = 0
        self.preroll.clear()


# ---- backends -----------------------------------------------------------------------------

class FakeSTT:
    """PARLEY_STT=fake: the energy VAD, and "test speech of N.N seconds" (N.N = the seconds of
    speech) as every transcript, partials included. No model, no numpy at 16 kHz.
    Tests may queue the next finals' texts in `script`."""
    name = "fake"
    languages = None            # any language code is accepted

    def __init__(self, settings=None):
        self.model = "fake"
        self.script: deque[str] = deque()
        self.delay = 0.0
        self.calls: list[dict] = []

    async def start(self):
        pass

    async def close(self):
        pass

    def unavailable(self) -> str | None:
        return None

    async def wait_vad(self, timeout: float) -> bool:
        return True

    def new_vad(self):
        return EnergyVAD()

    @property
    def partial_busy(self) -> bool:
        return False

    def status(self) -> dict:
        return {"backend": "fake", "model": "fake", "state": "ready", "detail": "fake transcripts (PARLEY_STT=fake)"}

    async def transcribe(self, pcm: bytes, speech: float, language: str | None = None,
                         partial: bool = False) -> Transcript:
        self.calls.append({"bytes": len(pcm), "speech": speech, "language": language, "partial": partial})
        if self.delay:
            await asyncio.sleep(self.delay)
        if not partial and self.script:
            return Transcript(self.script.popleft(), language=language)
        return Transcript(f"test speech of {speech:.1f} seconds", language=language)


def make_stt(settings):
    """(the backend, None), or (None, why speech input is off)."""
    if settings.stt == "off":
        return None, "speech input is off (PARLEY_STT=off)"
    if settings.stt == "fake":
        return FakeSTT(settings), None
    try:
        from .whisper import WhisperSTT
    except ImportError as e:
        return None, f"faster-whisper is not installed ({e})"
    engine = WhisperSTT(settings)
    problem = engine.unavailable()
    return (None, problem) if problem else (engine, None)


def make_resampler(rate: int):
    """bytes -> bytes at 16 kHz. 16 kHz input passes through without numpy."""
    if rate == RATE:
        return lambda pcm: pcm
    from .resample import Resampler
    return Resampler(rate, RATE).process


def language_code(value) -> str | None:
    """'en', 'EN', 'zh-cn' -> 'en', 'en', 'zh'; '', 'auto', None -> None (detect)."""
    if not isinstance(value, str):
        return None
    code = value.strip().lower().split("-")[0].split("_")[0]
    return None if code in ("", "auto") else code


# ---- one connection's microphone -------------------------------------------------------------

@dataclass
class MicOptions:
    rate: int
    mode: str = "open"
    barge_in: bool = False
    language: str | None = None     # from mic.start; None: settings, then the character's voice language


class Ears:
    """A connection's microphone: the current Stream, its transcriptions, and the stt.* frames.

    `owner` is the connection: `await owner.send(msg)`, and `owner.runtime`, the chat (or None).
    Finals are delivered strictly in order (each waits for the one before), and an accepted one
    goes to `runtime.say` exactly like typed input. Partials never hold a final up: at most one
    runs at a time (server-wide), a round is skipped while one is running, and the Whisper backend
    gives finals their own worker."""

    def __init__(self, engine, settings, owner):
        self.engine = engine
        self.settings = settings
        self.owner = owner
        self.stream: Stream | None = None
        self.opts: MicOptions | None = None
        self.resample = None
        self.carry = b""                # an odd trailing byte, completed by the next frame
        self.last_final: asyncio.Task | None = None
        self.partial: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.ptt_timer: asyncio.TimerHandle | None = None
        self.busy_seen = False          # a reply was running at some point of the current utterance
        self.bytes_in = 0
        self.closed = False

    @property
    def listening(self) -> bool:
        return self.stream is not None

    def hearing(self) -> bool:
        """Whether an utterance is going on: the user is talking."""
        return self.stream is not None and self.stream.in_utterance

    async def send(self, msg: dict):
        if not self.closed:
            await self.owner.send(msg)

    async def state(self):
        await self.send({"type": "stt.state", "listening": self.stream is not None,
                         "speaking": bool(self.stream is not None and self.stream.speaking)})

    # ---- control -------------------------------------------------------------------------

    def _ended(self, stream: Stream | None, why: str):
        """Logs an open-mic stream's summary: with no push-to-talk press to frame it, this line
        is how to tell a muted, quiet or noisy mic apart afterwards."""
        if stream is not None and stream.mode == "open":
            log(f"[mic] {self.owner.name}: open mic ended ({why}): {stream.summary()}")

    async def start(self, opts: MicOptions):
        """mic.start: a new stream (a running one is dropped, its utterance untranscribed)."""
        self._ended(self.stream, "restarted")
        self.resample = make_resampler(opts.rate)
        self._cancel_timer()
        self.stream = Stream(self.engine.new_vad(), opts.mode, self.settings)
        self.opts = opts
        self.carry = b""
        self.busy_seen = False
        self.bytes_in = 0
        await self.state()

    async def feed(self, data: bytes):
        """A binary frame: s16le mono at the stream's rate."""
        stream = self.stream
        if stream is None:
            return
        self.bytes_in += len(data)
        data = self.carry + data
        if len(data) & 1:
            data, self.carry = data[:-1], data[-1:]
        else:
            self.carry = b""
        events = stream.feed(self.resample(data))
        if self.opts.mode == "ptt":
            self._arm_timer()
        await self._handle(stream, events)

    async def stop(self):
        """mic.stop: end the utterance (transcribed when it passes the guard), stop listening."""
        stream, self.stream = self.stream, None
        self._cancel_timer()
        events = stream.stop() if stream is not None else []
        self._ended(stream, "mic.stop")
        await self._handle(stream, [e for e in events if e[0] != "speaking"])
        await self.state()

    async def end_session(self):
        """The connection's session ended: stop listening; nothing more reaches the chat."""
        if self.stream is None and not self.tasks:
            return
        self._ended(self.stream, "session ended")
        self.stream = None
        self._cancel_timer()
        for task in list(self.tasks):
            task.cancel()
        await self.state()

    def close(self):
        """The connection is gone."""
        self.closed = True
        self._ended(self.stream, "disconnected")
        self.stream = None
        self._cancel_timer()
        for task in list(self.tasks):
            task.cancel()

    # ---- push-to-talk timeout ---------------------------------------------------------------

    def _arm_timer(self):
        self._cancel_timer()
        if self.stream is not None and self.stream.in_utterance:
            loop = asyncio.get_running_loop()
            self.ptt_timer = loop.call_later(self.settings.stt_ptt_timeout, self._ptt_timeout, self.stream)

    def _cancel_timer(self):
        if self.ptt_timer is not None:
            self.ptt_timer.cancel()
            self.ptt_timer = None

    def _ptt_timeout(self, stream: Stream):
        self.ptt_timer = None
        if stream is self.stream and stream.in_utterance:
            self._spawn(self._handle(stream, stream.timeout()))

    # ---- events -----------------------------------------------------------------------------

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task):
        self.tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            e = task.exception()
            traceback.print_exception(type(e), e, e.__traceback__)

    def _busy(self) -> bool:
        rt = self.owner.runtime
        return bool(rt is not None and rt.busy)

    async def _handle(self, stream: Stream | None, events: list):
        for event in events:
            kind = event[0]
            if kind == "speaking":
                self.busy_seen |= self._busy()
                if stream is self.stream:
                    await self.state()
            elif kind == "partial":
                self._maybe_partial(stream, *event[1:])
            elif kind == "final":
                busy, self.busy_seen = self.busy_seen or self._busy(), False
                prev = self.last_final
                self.last_final = self._spawn(self._final(prev, event[1], self.opts, busy))

    def _language(self, opts: MicOptions) -> str | None:
        if opts.language:
            return opts.language
        if self.settings.stt_language:
            return language_code(self.settings.stt_language)
        rt = self.owner.runtime
        card = (getattr(rt, "character", None) or {}).get("card") or {}
        lang = language_code(((card.get("extensions") or {}).get("parley") or {}).get("language"))
        known = getattr(self.engine, "languages", None)
        return lang if lang and (known is None or lang in known) else None

    def _maybe_partial(self, stream: Stream, utt_id: int, pcm: bytes, speech: float):
        if (self.partial is not None and not self.partial.done()) or self.engine.partial_busy:
            return              # the last round is still decoding: skip this one
        if speech < self.settings.stt_min_speech:
            return
        self.partial = self._spawn(self._partial(stream, utt_id, pcm, speech, self._language(self.opts)))

    async def _partial(self, stream: Stream, utt_id: int, pcm: bytes, speech: float, language):
        try:
            t = await self.engine.transcribe(pcm, speech, language, partial=True)
        except STTError:
            return
        text = (t.text or "").strip()
        # only while that utterance is still going: a partial never follows its final
        if stream is self.stream and stream.utt_id == utt_id and stream.in_utterance and text \
                and not is_phantom(text):
            await self.send({"type": "stt.partial", "text": text})

    async def _final(self, prev: asyncio.Task | None, utt: Utterance, opts: MicOptions, busy: bool):
        if prev is not None:
            await asyncio.wait({prev})          # finals go out in order
        s = self.settings
        text, reason, decode = "", None, None
        if utt.speech <= 0:
            reason = "no_speech"
        elif utt.speech < s.stt_min_speech:
            reason = "too_short"
        else:
            try:
                t = await self.engine.transcribe(utt.pcm, utt.speech, self._language(opts), partial=False)
            except STTError as e:
                log(f"[stt] {self.owner.name}: {e}")
                await self.send({"type": "error", "code": "stt_unavailable", "text": str(e), "ref": "mic.start"})
                return
            text, decode = (t.text or "").strip(), t.seconds
            reason = judge(t, s)
        rt = self.owner.runtime
        if rt is None:
            return                          # the session ended meanwhile (end_session cancels this anyway)
        # A reply running when the speech started, when it ended, or now: the character was
        # talking, and a backchannel is not an interruption.
        if reason is None and opts.barge_in and (busy or rt.busy) and is_backchannel(text):
            reason = "backchannel"
        accepted = reason is None
        await self.send({"type": "stt.final", "text": text, "duration": round(utt.speech, 2),
                         "accepted": accepted, "reason": reason})
        log(f"[stt] {self.owner.name}: {utt.speech:.2f} s of speech ({utt.cause})"
            + (f", decoded in {decode:.2f} s" if decode is not None else "")
            + (", accepted" if accepted else f", rejected: {reason}"))
        if accepted:
            await rt.say(text, meta={"input": "speech", "duration": round(utt.speech, 2)})

