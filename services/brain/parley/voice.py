"""The voice service client (docs/ARCHITECTURE.md, Speech output): GET {voice_url}/tts for each chunk, the WAV stored in
<data>/audio, and the voice list for the studio.

The voice service rewrites the text for speaking itself (its `spoken` rewrite, on by default) and caches
every line on disk, so a repeated line comes back at once. It synthesises one line at a time
under a lock; the turn engine keeps at most `tts_in_flight` requests open (turns.Hub).

`cached_voices` is the voice list for picking per-emotion clips (speech.emotion_voice): fetched at
most every NAMES_TTL seconds, shared by the chunks that ask at once, and quick to give up.
"""
from __future__ import annotations

import asyncio
import time

import aiohttp

from .speech import AudioStore, VoiceError, wav_info

__all__ = ["CoquiVoice", "VoiceError"]

NAMES_TTL = 30.0            # seconds the cached voice list is used
NAMES_RETRY = 10.0          # ... and how soon to ask again after the voice service failed to answer
NAMES_TIMEOUT = 3.0         # the most a chunk waits for the list


def _describe(e: BaseException) -> str:
    if isinstance(e, aiohttp.ClientConnectorError):
        return "not reachable"
    if isinstance(e, asyncio.TimeoutError):
        return "timed out"
    return str(e) or type(e).__name__


class CoquiVoice:
    def __init__(self, base_url: str, audio: AudioStore, timeout: float = 30.0):
        self.base = base_url.rstrip("/")
        self.audio = audio
        self.timeout = timeout
        self.session: aiohttp.ClientSession | None = None
        self._names: list[str] = []
        self._names_until = 0.0             # monotonic time the cached list goes stale
        self._names_fetch: asyncio.Task | None = None

    async def start(self):
        if self.session is None:
            self.session = aiohttp.ClientSession()

    async def close(self):
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def synthesize(self, text: str, params: dict) -> tuple[str, float]:
        """Voice one chunk: (audio id, duration in seconds). Raises VoiceError."""
        await self.start()
        query = {"text": text, **params}
        try:
            async with self.session.get(f"{self.base}/tts", params=query,
                                        timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=3)) as resp:
                if resp.status != 200:
                    detail = " ".join((await resp.text(errors="replace"))[:200].split())
                    raise VoiceError(f"The voice service answered HTTP {resp.status}" + (f": {detail}" if detail else ""))
                data = await resp.read()
        except VoiceError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise VoiceError(f"The voice service at {self.base}: {_describe(e)}") from None
        try:
            info = wav_info(data)
        except ValueError as e:
            raise VoiceError(f"The voice service sent something that is not a WAV ({e})") from None
        audio_id = await asyncio.to_thread(self.audio.save, data)
        return audio_id, round(info.duration, 3)

    async def voices(self, timeout: float = 60.0) -> list[str]:
        """The voice service's voice names (GET /voices, one per line). The first call may load a model."""
        await self.start()
        try:
            async with self.session.get(f"{self.base}/voices",
                                        timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=3)) as resp:
                text = await resp.text(errors="replace")
                if resp.status != 200:
                    raise VoiceError(f"The voice service answered HTTP {resp.status}: {' '.join(text[:200].split())}")
        except VoiceError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise VoiceError(f"The voice service at {self.base}: {_describe(e)}") from None
        names = [line.strip() for line in text.splitlines() if line.strip()]
        self._names, self._names_until = names, time.monotonic() + NAMES_TTL
        return names

    async def cached_voices(self) -> list[str]:
        """The voice list, at most NAMES_TTL seconds old; the last one known (or []) when the voice
        service doesn't answer within NAMES_TIMEOUT. Never raises."""
        if time.monotonic() < self._names_until:
            return self._names
        if self._names_fetch is None or self._names_fetch.done():
            self._names_fetch = asyncio.get_running_loop().create_task(self._fetch_names())
        try:
            return await asyncio.shield(self._names_fetch)
        except Exception:  # noqa: BLE001
            return self._names

    async def _fetch_names(self) -> list[str]:
        try:
            return await self.voices(timeout=NAMES_TIMEOUT)
        except VoiceError:
            self._names_until = time.monotonic() + NAMES_RETRY
            return self._names

    async def effects(self) -> list[dict]:
        """The voice service's voice effects ({id, label}) from its /api/info; [] when it does not say."""
        await self.start()
        try:
            async with self.session.get(f"{self.base}/api/info",
                                        timeout=aiohttp.ClientTimeout(total=5, sock_connect=3)) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError):
            return []
        fx = data.get("fx") if isinstance(data, dict) else None
        return [{"id": str(f.get("id")), "label": str(f.get("label") or f.get("id"))}
                for f in (fx or []) if isinstance(f, dict) and f.get("id")]
