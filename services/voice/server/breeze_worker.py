"""Breeze 2 in a process of its own (breeze.py starts and stops it): a small loop around audio.cpp's C
library. Standard library only.

    python breeze_worker.py <libaudiocpp.so> <model.gguf> [backend: cuda (default) or metal]

Requests come in as JSON lines on stdin: {"text", "wav": <16-bit mono WAV path>, "reference_text",
"options": {...}}. Each answer is a JSON line on stdout, {"rate", "bytes"} followed by that many bytes
of float32 audio, or {"error"}. The first line, sent once the model is loaded, is {"ready": true}.

A process, not a thread, because ending it is the one sure way to give back all of its GPU memory, and
because a crash in the library then costs one line of speech. It ends when stdin closes, so it never
outlives the voice service, also when that starts itself again.
"""
import array
import ctypes
import json
import os
import sys
import wave
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint32, c_void_p

ABI_MAJOR, ABI_MINOR = 0, 6         # what the signatures below were written for (audiocpp.h)
WARNING = 3                         # audiocpp_log_level


class Config(ctypes.Structure):
    _fields_ = [("backend", c_char_p), ("device", c_int), ("threads", c_int)]


class ModelConfig(ctypes.Structure):
    _fields_ = [(name, c_char_p) for name in ("family_hint", "config_id", "weight_id", "model_spec_override")]


LogCallback = ctypes.CFUNCTYPE(None, c_int, c_char_p, c_void_p)


@LogCallback
def _log(level, text, _):
    if level in (WARNING, WARNING + 1) and text:
        print("[breeze]", text.decode("utf-8", "replace").strip(), file=sys.stderr, flush=True)


class Library:
    def __init__(self, path):
        lib = self.lib = ctypes.CDLL(path)
        lib.audiocpp_abi_version.restype = c_uint32
        version = lib.audiocpp_abi_version()
        if version >> 16 != ABI_MAJOR or (version >> 8) & 255 < ABI_MINOR:
            raise RuntimeError(f"this audio.cpp library has interface {version >> 16}.{(version >> 8) & 255}, not {ABI_MAJOR}.{ABI_MINOR}")
        lib.audiocpp_last_error.restype = c_char_p
        for name in ("audiocpp_options_create", "audiocpp_request_create"):
            getattr(lib, name).restype = c_void_p
            getattr(lib, name).argtypes = []
        for name in ("options", "request", "result"):
            getattr(lib, f"audiocpp_{name}_free").argtypes = [c_void_p]
            getattr(lib, f"audiocpp_{name}_free").restype = None
        lib.audiocpp_log_set.argtypes = [LogCallback, c_void_p]
        lib.audiocpp_log_set.restype = None
        for name, *args in (
            ("options_set", c_void_p, c_char_p, c_char_p),
            ("registry_create", c_char_p, POINTER(c_void_p)),
            ("model_load", c_void_p, c_char_p, POINTER(ModelConfig), c_void_p, POINTER(c_void_p)),
            ("session_create", c_void_p, c_char_p, c_char_p, POINTER(Config), c_void_p, POINTER(c_void_p)),
            ("session_run", c_void_p, c_void_p, POINTER(c_void_p)),
            ("request_set_text", c_void_p, c_char_p, c_char_p),
            ("request_set_voice_audio", c_void_p, POINTER(c_float), c_size_t, c_int, c_int),
            ("request_set_option", c_void_p, c_char_p, c_char_p),
            ("result_audio", c_void_p, POINTER(POINTER(c_float)), POINTER(c_size_t), POINTER(c_int), POINTER(c_int)),
        ):
            getattr(lib, "audiocpp_" + name).argtypes = args
            getattr(lib, "audiocpp_" + name).restype = c_int
        lib.audiocpp_log_set(_log, None)

    def call(self, name, *args):
        if getattr(self.lib, "audiocpp_" + name)(*args):
            detail = (self.lib.audiocpp_last_error() or b"").decode("utf-8", "replace")
            raise RuntimeError(" ".join(detail.split())[:300] or f"{name} failed")


class Session:
    def __init__(self, library, model, backend="cuda"):
        self.lib = Library(library)
        registry, loaded, self.session = c_void_p(), c_void_p(), c_void_p()
        self.lib.call("registry_create", None, byref(registry))
        self.lib.call("model_load", registry, os.fsencode(model), byref(ModelConfig(family_hint=b"breeze_tts")), None, byref(loaded))
        options = c_void_p(self.lib.lib.audiocpp_options_create())
        self.lib.call("options_set", options, b"breeze_tts.reference_cache_slots", b"4")     # 4 voices stay prepared
        config = Config(backend.encode(), 0, min(8, os.cpu_count() or 1))
        self.lib.call("session_create", loaded, b"clon", b"offline", byref(config), options, byref(self.session))
        self.lib.lib.audiocpp_options_free(options)

    def run(self, job):
        """One line -> (sample rate, float32 bytes, mono)."""
        with wave.open(job["wav"]) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise ValueError("the reference is not 16-bit mono")
            rate, pcm = w.getframerate(), array.array("h", w.readframes(w.getnframes()))
        samples = (c_float * len(pcm))(*(s / 32768.0 for s in pcm))
        request, result = c_void_p(self.lib.lib.audiocpp_request_create()), c_void_p()
        try:
            self.lib.call("request_set_text", request, job["text"].encode("utf-8"), None)
            self.lib.call("request_set_voice_audio", request, samples, len(pcm), rate, 1)
            for key, value in {"reference_text": job["reference_text"], **job.get("options", {})}.items():
                self.lib.call("request_set_option", request, key.encode(), str(value).encode("utf-8"))
            self.lib.call("session_run", self.session, request, byref(result))
            data, frames, out_rate, channels = POINTER(c_float)(), c_size_t(), c_int(), c_int()
            self.lib.call("result_audio", result, byref(data), byref(frames), byref(out_rate), byref(channels))
            audio = array.array("f", data[:frames.value * channels.value])
            return out_rate.value, audio[::channels.value].tobytes()
        finally:
            self.lib.lib.audiocpp_result_free(result)
            self.lib.lib.audiocpp_request_free(request)


def main(library, model, backend="cuda"):
    # The answers get the real stdout; whatever the library prints there goes to the log instead.
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def answer(head, body=b""):
        answers.write(json.dumps(head).encode() + b"\n" + body)
        answers.flush()

    try:
        session = Session(library, model, backend)
    except Exception as e:  # noqa: BLE001
        return answer({"error": str(e) or type(e).__name__})
    answer({"ready": True})
    for line in sys.stdin:
        try:
            rate, body = session.run(json.loads(line))
        except Exception as e:  # noqa: BLE001  (one line failed; the next may not)
            answer({"error": str(e) or type(e).__name__})
        else:
            answer({"rate": rate, "bytes": len(body)}, body)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:4])
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    os._exit(0)         # at once: the library's own clean-up on exit isn't needed and can crash
