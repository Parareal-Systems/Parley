"""The Whisper speech backend (PARLEY_STT=whisper, the default): faster-whisper on the CPU.

- **Model:** a CTranslate2 Whisper in <stt_dir>/<stt_model>/ (sttmodel.py), run in int8 with
  `stt_threads` threads per decode. The GPU stays free for the LLM and the client's own rendering.
  Two CTranslate2 workers, so a final never queues behind a partial (listen.Ears runs at most one
  partial at a time, server-wide).
- **VAD:** Silero VAD v6, the ONNX file faster-whisper bundles, run by onnxruntime one 32 ms
  window (512 samples at 16 kHz) at a time with its LSTM state kept per stream.
- **Loading:** the VAD at startup (about a second, mostly imports); the Whisper model right after,
  in a thread. A final that comes in before the model is ready waits for it.

Only this module and resample.py import numpy, onnxruntime and faster_whisper.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # never reach out: the model is a local folder

import numpy as np  # noqa: E402

from . import log  # noqa: E402
from .listen import STTError, Transcript  # noqa: E402
from .sttmodel import MODELS, problem  # noqa: E402

SILERO_FILE = "silero_vad_v6.onnx"
SILERO_WINDOW, SILERO_CONTEXT = 512, 64


def silero_path() -> Path:
    spec = importlib.util.find_spec("faster_whisper")
    if spec is None or not spec.submodule_search_locations:
        raise STTError("faster-whisper is not installed")
    return Path(list(spec.submodule_search_locations)[0]) / "assets" / SILERO_FILE


def load_silero():
    import onnxruntime
    opts = onnxruntime.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    return onnxruntime.InferenceSession(str(silero_path()), providers=["CPUExecutionProvider"], sess_options=opts)


class SileroVAD:
    """Streaming Silero: speech probability per 512-sample window. The model takes the window
    with the previous window's last 64 samples in front, and its LSTM state (h, c) carries over."""
    window = SILERO_WINDOW

    def __init__(self, session):
        self.session = session
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(SILERO_CONTEXT, dtype=np.float32)

    def __call__(self, pcm: bytes) -> float:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        frame = np.concatenate([self.context, x])[None, :]
        prob, self.h, self.c = self.session.run(None, {"input": frame, "h": self.h, "c": self.c})
        self.context = x[-SILERO_CONTEXT:]
        return float(np.asarray(prob).reshape(-1)[0])


class WhisperSTT:
    name = "whisper"

    def __init__(self, settings):
        self.settings = settings
        self.model_name = settings.stt_model
        self.folder = Path(settings.stt_dir) / settings.stt_model
        self.problem = problem(self.folder, self.model_name)
        self.vad_session = None
        self.model = None
        self.languages: set[str] | None = None
        self.error: str | None = None
        self.vad_ready = asyncio.Event()
        self.loaded: asyncio.Future | None = None
        self.loader: asyncio.Task | None = None
        self._partials = 0
        self.load_seconds: float | None = None

    def unavailable(self) -> str | None:
        if self.problem:
            hint = (" ./ParleyServer.sh downloads it." if self.model_name in MODELS
                    else " Put a CTranslate2 Whisper model there, or pick another PARLEY_STT_MODEL.")
            return f"{self.problem}.{hint}"
        return self.error

    def status(self) -> dict:
        state = ("failed" if self.unavailable() else "ready" if self.model is not None
                 else "loading")
        out = {"backend": "whisper", "model": self.model_name, "state": state,
               "threads": self.settings.stt_threads, "beam_size": self.settings.stt_beam_size}
        if state == "failed":
            out["detail"] = self.unavailable()
        return out

    async def start(self):
        if self.problem:
            return
        loop = asyncio.get_running_loop()
        self.loaded = loop.create_future()
        self.loader = loop.create_task(self._load())

    async def close(self):
        if self.loader is not None and not self.loader.done():
            self.loader.cancel()

    async def _load(self):
        try:
            t0 = time.monotonic()
            self.vad_session = await asyncio.to_thread(load_silero)
            self.vad_ready.set()
            model, languages = await asyncio.to_thread(self._load_model)
            self.model, self.languages = model, languages
            self.load_seconds = time.monotonic() - t0
            log(f"Speech input: Whisper {self.model_name} loaded in {self.load_seconds:.1f} s "
                f"(CPU, int8, {self.settings.stt_threads} threads)")
            self.loaded.set_result(True)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001  (the brain carries on without speech input)
            self.error = f"the speech model at {self.folder} failed to load: {type(e).__name__}: {e}"
            log(f"Speech input: off, {self.error}")
            self.vad_ready.set()
            if not self.loaded.done():
                self.loaded.set_result(False)

    def _load_model(self):
        from faster_whisper import WhisperModel
        from faster_whisper.tokenizer import _LANGUAGE_CODES
        model = WhisperModel(str(self.folder), device="cpu", compute_type="int8",
                             cpu_threads=self.settings.stt_threads, num_workers=2, local_files_only=True)
        # The first decode is slow (CTranslate2 sets itself up): do it now rather than on the
        # user's first sentence.
        segments, _ = model.transcribe(np.zeros(RATE_WARMUP, dtype=np.float32), language="en", beam_size=1,
                                       without_timestamps=True, condition_on_previous_text=False)
        list(segments)
        languages = set(_LANGUAGE_CODES) if model.model.is_multilingual else {"en"}
        return model, languages

    async def wait_vad(self, timeout: float) -> bool:
        """True once the VAD is loaded (a second or so after startup) and nothing failed."""
        if self.unavailable():
            return False
        try:
            async with asyncio.timeout(timeout):
                await self.vad_ready.wait()
        except TimeoutError:
            return False
        return self.vad_session is not None and not self.unavailable()

    def new_vad(self) -> SileroVAD:
        return SileroVAD(self.vad_session)

    @property
    def partial_busy(self) -> bool:
        return self._partials > 0 or self.model is None

    async def transcribe(self, pcm: bytes, speech: float, language: str | None = None,
                         partial: bool = False) -> Transcript:
        if self.model is None:
            if self.loaded is None:
                raise STTError(self.unavailable() or "speech input is off")
            await asyncio.shield(self.loaded)
            if self.model is None:
                raise STTError(self.unavailable() or "the speech model did not load")
        if language is not None and self.languages is not None and language not in self.languages:
            language = None
        if partial:
            self._partials += 1
        try:
            return await asyncio.to_thread(self._run, pcm, language, partial)
        except STTError:
            raise
        except Exception as e:  # noqa: BLE001
            raise STTError(f"transcription failed: {type(e).__name__}: {e}") from None
        finally:
            if partial:
                self._partials -= 1

    def _run(self, pcm: bytes, language: str | None, partial: bool) -> Transcript:
        t0 = time.monotonic()
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        # No fallback re-decodes and no built-in skipping: listen.judge decides, with a reason.
        segments, info = self.model.transcribe(
            audio, language=language, beam_size=1 if partial else self.settings.stt_beam_size,
            temperature=0.0, vad_filter=False, condition_on_previous_text=False, without_timestamps=True,
            no_speech_threshold=None, log_prob_threshold=None, compression_ratio_threshold=None)
        segments = list(segments)
        text = "".join(s.text for s in segments).strip()
        tokens = sum(max(1, len(s.tokens)) for s in segments)
        logprob = sum(s.avg_logprob * max(1, len(s.tokens)) for s in segments) / tokens if segments else 0.0
        no_speech = max((s.no_speech_prob for s in segments), default=1.0)
        return Transcript(text=text, no_speech=float(no_speech), logprob=float(logprob),
                          language=getattr(info, "language", None), seconds=time.monotonic() - t0)


RATE_WARMUP = 16000     # one second of silence
