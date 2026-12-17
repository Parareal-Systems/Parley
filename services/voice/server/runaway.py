"""Catch lines from autoregressive models (XTTS) that run on past their text. numpy only.

XTTS writes speech a token at a time and stops when it predicts the end of the text.
Sometimes it misses the end. The line then goes on with invented words ("Really? I, her,
and the world..."), repeats a word, or trails off into seconds of breath and noise. Short
lines suffer most, and so do voices fine-tuned on a few long clips: they never learned
where a short sentence stops.

A line's text gives it a plausible length, so:
  1. quiet audio after the last speech is trimmed (0.25 s is kept);
  2. a take longer than its text could take (`max_seconds`) is synthesised again, up to
     `attempts` takes in all. The first plausible take wins; otherwise the shortest is kept;
  3. if every take runs on, the shortest is cut at its first pause after the point where
     the text should have ended (`expected_seconds`), with a short fade.
"""
import re

import numpy as np

CHARS_PER_SECOND = 14.0         # an ordinary reading pace, spaces and punctuation included
SLOW_CHARS_PER_SECOND = 8.0     # a slow, careful one: past this a take is implausible
HEAD_ROOM = 1.5                 # seconds for a slow start, breaths and pauses
TAIL_KEEP = 0.25                # seconds kept after the last speech
FRAME = 0.02                    # seconds per loudness frame
BELOW_PEAK_DB = 35.0            # quieter than the loud part of the line by this much = silence
MIN_SPEECH_FRAMES = 3           # 60 ms: shorter blips (clicks) are not speech
MIN_PAUSE = 0.12                # seconds of silence that count as a pause to cut at
FADE = 0.03                     # seconds of fade-out where a take is cut


def text_chars(text):
    return len(re.sub(r"\s+", " ", text or "").strip())


def expected_seconds(text, speed=1.0):
    """How long the line usually takes."""
    return 0.3 + text_chars(text) / CHARS_PER_SECOND / max(speed, 0.1)


def max_seconds(text, speed=1.0):
    """Longer than this, the take has run on."""
    return HEAD_ROOM + text_chars(text) / SLOW_CHARS_PER_SECOND / max(speed, 0.1)


def _active(x, sr):
    """Per 20 ms frame: is it speech? (frames, samples per frame)"""
    frame = max(1, int(FRAME * sr))
    n = len(x) // frame
    if n == 0:
        return np.zeros(0, dtype=bool), frame
    rms = np.sqrt(np.mean(x[:n * frame].astype(np.float64).reshape(n, frame) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    loud = float(np.percentile(db, 95))
    return db > max(loud - BELOW_PEAK_DB, -60.0), frame


def _speech_runs(active):
    """Frame indexes where a run of at least MIN_SPEECH_FRAMES speech frames ends."""
    if len(active) < MIN_SPEECH_FRAMES:
        return np.flatnonzero(active)
    ok = np.convolve(active.astype(np.int32), np.ones(MIN_SPEECH_FRAMES, dtype=np.int32), mode="valid")
    return np.flatnonzero(ok == MIN_SPEECH_FRAMES) + MIN_SPEECH_FRAMES - 1


def trim_tail(x, sr, keep=TAIL_KEEP):
    """`x` without the quiet audio after its last speech (`keep` seconds of it stay)."""
    x = np.asarray(x, dtype=np.float32)
    active, frame = _active(x, sr)
    ends = _speech_runs(active)
    if len(ends) == 0:
        return x
    end = (int(ends[-1]) + 1) * frame + int(keep * sr)
    return x[:min(len(x), end)]


def _fade_out(x, sr):
    y = x.copy()
    n = min(len(y), int(FADE * sr))
    if n > 1:
        y[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return y


def cut_at_pause(x, sr, after, limit):
    """Cut `x` at its first pause that starts after `after` seconds (or at `limit` seconds
    if it has none before then), keeping 0.1 s of the pause, with a short fade."""
    x = np.asarray(x, dtype=np.float32)
    active, frame = _active(x, sr)
    gap = max(1, int(round(MIN_PAUSE / FRAME)))
    start = int(after / FRAME)
    quiet = 0
    for i in range(min(start, len(active)), len(active)):
        quiet = 0 if active[i] else quiet + 1
        if quiet >= gap:
            pause_start = (i - quiet + 1) * frame
            return _fade_out(x[:min(len(x), pause_start + int(0.1 * sr))], sr)
    return _fade_out(x[:min(len(x), int(limit * sr))], sr)


def guard(make, text, sr, speed=1.0, attempts=3):
    """Run `make()` (one take: float audio at `sr`) until a take has a plausible length.
    Returns (audio, takes made, whether the audio was cut)."""
    limit = max_seconds(text, speed)
    best = None
    for take in range(1, attempts + 1):
        y = trim_tail(make(), sr)
        if len(y) <= limit * sr:
            return y, take, False
        if best is None or len(y) < len(best):
            best = y
    return cut_at_pause(best, sr, expected_seconds(text, speed), limit), attempts, True
