"""Streaming sample-rate conversion for microphone audio (docs/ARCHITECTURE.md, Speech input).

Clients send 16-bit mono PCM at their device's native rate (8000-96000 Hz, usually 48000);
the VAD and Whisper want 16 kHz. `Resampler` is a rational polyphase resampler (up L, down M)
with a Kaiser-windowed sinc low-pass, the same design as scipy.signal.resample_poly (cut-off
at the lower Nyquist, 10 * max(L, M) taps each side, beta 5), but it keeps its filter history
between calls, so audio can arrive in frames of any length with no seams at frame edges.

numpy only (BSD), which faster-whisper already needs. listen.py imports this lazily, so the
fake speech backend still runs at 16 kHz on a bare Python.
"""
from __future__ import annotations

from math import gcd

import numpy as np

TARGET_RATE = 16000


def design(up: int, down: int, half_taps: int = 10, beta: float = 5.0) -> np.ndarray:
    """The low-pass prototype at the upsampled rate, scaled for a pass-band gain of 1."""
    n = half_taps * max(up, down)
    cutoff = 1.0 / max(up, down)                # of the upsampled Nyquist
    t = np.arange(-n, n + 1, dtype=np.float64)
    h = cutoff * np.sinc(cutoff * t) * np.kaiser(2 * n + 1, beta)
    return h * (up / h.sum())                   # each polyphase branch then sums to about 1


class Resampler:
    """int16 mono PCM at `rate_in` -> int16 mono PCM at `rate_out`, chunk by chunk.

    Output sample k sits at input time k * M / L; the filter adds a fixed delay of about
    half its length (under 1 ms at 48 kHz)."""

    def __init__(self, rate_in: int, rate_out: int = TARGET_RATE):
        if rate_in <= 0 or rate_out <= 0:
            raise ValueError("sample rates must be positive")
        g = gcd(rate_in, rate_out)
        self.up, self.down = rate_out // g, rate_in // g
        self.rate_in, self.rate_out = rate_in, rate_out
        self.passthrough = self.up == self.down
        if self.passthrough:
            return
        h = design(self.up, self.down)
        self.taps = -(-len(h) // self.up)                       # taps per polyphase branch
        h = np.concatenate([h, np.zeros(self.taps * self.up - len(h))])
        # bank[p, i] = h[p + i * up]: the branch for output phase p, newest input first
        self.bank = h.reshape(self.taps, self.up).T.astype(np.float32).copy()
        self.offsets = np.arange(self.taps)
        self.history = np.zeros(self.taps - 1, dtype=np.float32)
        self.start = -(self.taps - 1)       # input index of history[0] (the zeros before the stream)
        self.k = 0                          # the next output sample's index

    def process(self, pcm: bytes) -> bytes:
        """Feed int16 little-endian samples (an even number of bytes); returns what is ready."""
        if self.passthrough or not pcm:
            return bytes(pcm)
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        buf = np.concatenate([self.history, x])
        end = self.start + len(buf)                             # one past the newest input index
        last = (end * self.up - 1) // self.down                 # the last output that has its input
        out = b""
        if last >= self.k:
            ks = np.arange(self.k, last + 1, dtype=np.int64)
            pos = ks * self.down
            base, phase = pos // self.up, pos % self.up
            idx = (base - self.start)[:, None] - self.offsets[None, :]
            y = np.einsum("ij,ij->i", self.bank[phase], buf[idx])
            out = np.clip(np.rint(y), -32768, 32767).astype("<i2").tobytes()
            self.k = last + 1
        # keep only the input the next output still needs
        keep_from = (self.k * self.down) // self.up - (self.taps - 1)
        if keep_from > self.start:
            buf = buf[keep_from - self.start:]
            self.start = keep_from
        self.history = buf
        return out
