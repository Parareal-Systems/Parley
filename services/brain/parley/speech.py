"""Speech output helpers (docs/ARCHITECTURE.md, Speech output). Stdlib only, so the tests also run on a bare host Python.

  * `wav_info`: duration and format from a WAV header (the voice service writes RIFF/fmt/data plus a
    LIST/INFO chunk after the data).
  * `AudioStore`: generated WAVs in <data>/audio/<id>.wav. Ids are 32 random hex digits, so
    a file can only be fetched by whoever was sent its id. Files older than `max_age` go.
  * `voice_params`: the voice service's /tts parameters for a character (card extensions.parley).
  * `emotion_voice`: the reference clip for a chunk's emotion, for `clone:` voices.
  * `Timeline`: when each chunk of a reply plays, from send times, WAV durations and the
    client's playback reports. It decides when "speaking" ends and what was heard.
  * `heard_chunks` / `heard_text`: the part of a reply the user actually heard.

The aiohttp half (the voice service client) is in voice.py.
"""
from __future__ import annotations

import math
import os
import re
import secrets
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from .temperament import TEMPERAMENTS

AUDIO_ID_RE = re.compile(r"[0-9a-f]{32}")


class VoiceError(Exception):
    """The voice service could not voice a chunk (down, timed out, an error, or not a WAV)."""


# ---- WAV ---------------------------------------------------------------------------------

@dataclass
class WavInfo:
    duration: float      # seconds
    rate: int
    channels: int
    bits: int
    data_bytes: int


def wav_info(data: bytes) -> WavInfo:
    """Read the fmt and data chunks of a RIFF/WAVE file. Raises ValueError if it is not one."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, size_data = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt " and size >= 16 and body + 16 <= len(data):
            fmt = struct.unpack("<HHIIHH", data[body:body + 16])
        elif cid == b"data":
            size_data = min(size, len(data) - body)     # a streamed header may say 0xFFFFFFFF
        if fmt is not None and size_data is not None:
            break
        pos = body + size + (size & 1)
    if fmt is None or size_data is None:
        raise ValueError("a WAV needs a fmt and a data chunk")
    _format, channels, rate, byte_rate, block_align, bits = fmt
    if not byte_rate:
        byte_rate = block_align * rate or rate * channels * max(1, bits // 8)
    if not rate or not byte_rate:
        raise ValueError("the WAV header has no sample rate")
    return WavInfo(size_data / byte_rate, rate, channels, bits, size_data)


# ---- files -------------------------------------------------------------------------------

class AudioStore:
    def __init__(self, folder):
        self.folder = Path(folder)

    @staticmethod
    def valid_id(audio_id: str) -> bool:
        return bool(AUDIO_ID_RE.fullmatch(audio_id or ""))

    def path(self, audio_id: str) -> Path | None:
        """The file for an id, or None for anything that is not a well-formed id."""
        return self.folder / f"{audio_id}.wav" if self.valid_id(audio_id) else None

    def save(self, data: bytes) -> str:
        """Write a WAV and return its new id (written to a temp name first, then renamed)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        audio_id = secrets.token_hex(16)
        final = self.folder / f"{audio_id}.wav"
        tmp = self.folder / f"{audio_id}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, final)
        return audio_id

    def read(self, audio_id: str) -> bytes | None:
        path = self.path(audio_id)
        if path is None:
            return None
        try:
            return path.read_bytes()
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            return None

    def cleanup(self, max_age: float, now: float | None = None) -> int:
        """Delete WAVs (and stray temp files) older than `max_age` seconds. Returns how many."""
        if not self.folder.is_dir():
            return 0
        cutoff = (time.time() if now is None else now) - max_age
        removed = 0
        for f in self.folder.iterdir():
            if f.suffix not in (".wav", ".tmp") or not f.is_file():
                continue
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    removed += 1
            except FileNotFoundError:
                pass
        return removed


# ---- voices --------------------------------------------------------------------------------

# extensions.parley keys a client may set with PATCH /api/characters/{id}: (kind, low, high)
VOICE_FIELDS = {
    "voice": ("str", 0, 200),
    "fx": ("fx", 0, 100),
    "rate": ("num", -10, 10),
    "pitch": ("num", -12, 12),
    "volume": ("num", 0, 100),
    "language": ("str", 0, 10),
    "max_sentences": ("int", 0, 20),
    # attitude.py: what wins the character over, what puts them off, and how they feel at the start
    "wins_over": ("str", 0, 300),
    "puts_off": ("str", 0, 300),
    "attitude_start": ("int", -100, 100),
    "temperament": ("temperament", 0, 0),       # temperament.py: how emotional they are
}
FX_RE = re.compile(r"[a-z0-9]+(?:[+, ]+[a-z0-9]+)*")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def voice_params(card: dict, default_voice: str = "") -> dict:
    """Voice service /tts query parameters (all strings) for a character, without the text."""
    ext = ((card or {}).get("extensions") or {}).get("parley") or {}
    if not isinstance(ext, dict):
        ext = {}
    out = {}
    voice = ext.get("voice")
    voice = voice.strip() if isinstance(voice, str) else ""
    voice = voice or (default_voice or "").strip()
    if voice:
        out["voice"] = voice
    for key in ("rate", "volume", "pitch"):
        value = ext.get(key)
        if _number(value):
            _kind, lo, hi = VOICE_FIELDS[key]
            value = max(lo, min(hi, value))
            out[key] = f"{value:g}"
    fx = ext.get("fx")
    if isinstance(fx, str) and fx.strip() and fx.strip() != "none":
        out["fx"] = fx.strip()
    language = ext.get("language")
    if isinstance(language, str) and language.strip():
        out["language"] = language.strip()
    return out


CLONE_RE = re.compile(r"clone:\s*(.+?)\.wav", re.IGNORECASE)


def emotion_voice(voice: str | None, emotion: str | None, names) -> str | None:
    """The voice for a chunk tagged with `emotion`: when `voice` is `clone: <name>.wav` and the
    voice service lists `clone: <name>.<emotion>.wav` (in `names`), that one; else None (keep
    `voice`). Only `clone:` voices have per-emotion clips."""
    if not voice or not emotion or not names:
        return None
    m = CLONE_RE.fullmatch(voice.strip())
    if not m:
        return None
    wanted = f"{m.group(1)}.{emotion}".lower()
    for name in names:
        other = CLONE_RE.fullmatch(name.strip()) if isinstance(name, str) else None
        if other and other.group(1).lower() == wanted:
            return name.strip()
    return None


def patch_parley_extension(card: dict, patch: dict) -> dict:
    """A copy of `card` with `patch` merged into extensions.parley. null or "" removes a key.
    Raises ValueError for unknown keys or values out of range."""
    if not isinstance(patch, dict):
        raise ValueError("'parley' must be an object, e.g. {\"voice\": \"clone: wren.wav\"}")
    card = dict(card or {})
    extensions = dict(card.get("extensions") or {})
    ext = dict(extensions.get("parley") or {}) if isinstance(extensions.get("parley"), dict) else {}
    for key, value in patch.items():
        if key not in VOICE_FIELDS:
            raise ValueError(f"Unknown setting '{str(key)[:40]}'. Known: {', '.join(VOICE_FIELDS)}")
        if value is None or value == "":
            ext.pop(key, None)
            continue
        kind, lo, hi = VOICE_FIELDS[key]
        if kind in ("str", "fx"):
            if not isinstance(value, str) or len(value.strip()) > hi:
                raise ValueError(f"'{key}' must be a string of at most {hi} characters")
            value = value.strip()
            if kind == "fx" and value != "none" and not FX_RE.fullmatch(value):
                raise ValueError("'fx' is one or more voice effect names joined by '+', e.g. 'deeper+hall'")
        elif kind == "int":
            if not _number(value) or int(value) != value or not lo <= value <= hi:
                raise ValueError(f"'{key}' must be a whole number from {lo} to {hi}")
            value = int(value)
        elif kind == "temperament":
            if not isinstance(value, str) or value not in TEMPERAMENTS:
                raise ValueError(f"'{key}' is one of {', '.join(TEMPERAMENTS)}, or null for what the personality says")
        else:
            if not _number(value) or not lo <= value <= hi:
                raise ValueError(f"'{key}' must be a number from {lo} to {hi}")
        ext[key] = value
    extensions["parley"] = ext
    card["extensions"] = extensions
    return card


# ---- playback ------------------------------------------------------------------------------

@dataclass
class _Sent:
    index: int
    duration: float | None    # None: no audio (text only)
    at: float                 # monotonic time it was sent


class Timeline:
    """When each chunk of one reply plays, as far as the server can tell.

    A chunk's expected start is its `started` report, or else the later of when it was sent
    and when the chunk before it ended. It ends at its `finished` or `skipped` report, or else
    at start + duration. A chunk without audio has duration 0: it is shown, not played.

    * Speaking ends when the last chunk with audio is reported finished or skipped, or else
      `grace` seconds after its expected end (acknowledgements never stall: docs/ARCHITECTURE.md).
    * Heard: a chunk reported started or finished; not a chunk reported only as skipped; an
      unreported chunk without audio once its expected start has passed (it is on screen);
      and an unreported chunk with audio once its expected end plus `grace` has passed (the
      same point at which a missing report stops holding up the turn).
    """

    def __init__(self, grace: float = 3.0):
        self.grace = grace
        self.chunks: list[_Sent] = []
        self.reports: dict[int, dict[str, float]] = {}

    def sent(self, index: int, duration: float | None, at: float):
        self.chunks.append(_Sent(index, duration, at))

    def report(self, index: int, state: str, at: float) -> bool:
        """Record a playback report (the first of each state counts). False for unknown chunks."""
        if not any(c.index == index for c in self.chunks):
            return False
        self.reports.setdefault(index, {}).setdefault(state, at)
        return True

    @property
    def has_audio(self) -> bool:
        return any(c.duration is not None for c in self.chunks)

    def walk(self):
        """(chunk, expected start, end, closed by a report) for each chunk, in order."""
        prev_end = None
        for c in sorted(self.chunks, key=lambda s: s.index):
            r = self.reports.get(c.index, {})
            start = r.get("started")
            if start is None:
                start = c.at if prev_end is None else max(c.at, prev_end)
            if "finished" in r:
                end = r["finished"]
            elif "skipped" in r:    # skipped before it was due takes no time
                end = r["skipped"] if "started" in r else max(start, r["skipped"])
            else:
                end = start + (c.duration or 0.0)
            yield c, start, end, "finished" in r or "skipped" in r
            prev_end = end

    def end_time(self) -> float | None:
        """When speaking ends if no further report comes; None if it already has ended (or there
        is no audio at all)."""
        last = None
        for c, _start, end, closed in self.walk():
            if c.duration is not None:
                last = (end, closed)
        if last is None or last[1]:
            return None
        return last[0] + self.grace

    def heard(self, now: float) -> set[int]:
        out = set()
        for c, start, end, _closed in self.walk():
            r = self.reports.get(c.index, {})
            if "started" in r or "finished" in r:
                out.add(c.index)
            elif "skipped" in r:
                continue
            elif c.duration is None:
                if now >= start:
                    out.add(c.index)
            elif now >= end + self.grace:
                out.add(c.index)
        return out

    def reported(self) -> set[int]:
        return set(self.reports)


def heard_chunks(chunks: list[dict], reports: list[dict], assumed=()) -> set[int]:
    """Indexes of the chunks heard, from stored reports: started or finished counts; skipped
    does not; an unreported chunk counts if it is in `assumed` (what the turn engine counted
    as heard when the reply was settled)."""
    states: dict[int, set] = {}
    for r in reports:
        states.setdefault(r.get("chunk"), set()).add(r.get("state"))
    assumed = set(assumed)
    out = set()
    for c in chunks:
        i = c.get("index")
        s = states.get(i, set())
        if "started" in s or "finished" in s:
            out.add(i)
        elif "skipped" not in s and i in assumed:
            out.add(i)
    return out


def heard_text(text: str, chunks: list[dict], heard: set[int]) -> str:
    """`text` up to the end of the last heard chunk (chunk ranges index into `text`)."""
    ends = [c["range"][1] for c in chunks if c.get("index") in heard and c.get("range")]
    return text[:max(ends)].strip() if ends else ""
