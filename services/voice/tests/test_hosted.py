"""Hosted voices (server/hosted.py): ElevenLabs, OpenAI, Gemini and OpenAI-compatible speech servers,
each played by a fake server on a loopback port. Nothing here reaches a real provider: every base URL
points at 127.0.0.1, the keys are made up, and the suite runs with --network none.

The settings and routing tests need only the standard library; the audio ones need numpy and ffmpeg,
and the Engines and HTTP ones need the image (Coqui TTS):
    docker run --rm --network none -v "$PWD/services/voice/tests:/tests:ro" --entrypoint python \
        parley-voice -m unittest discover -s /tests
"""
import base64
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")

import hosted  # noqa: E402
from hosted import ElevenLabs, Gemini, Hosted, OpenAI, ProviderError, SpeechServer  # noqa: E402

try:
    import numpy as np
except ImportError:      # a bare host
    np = None
try:
    import TTS  # noqa: F401
    import engines
except ImportError:
    engines = None

AUDIO = np is not None and shutil.which("ffmpeg") is not None
KEY = "test-key-7f3a9c"                 # made up; must never show up in a message, a log or /api/info
SECRET = "RAW-BODY-MARKER"              # put in every fake error body; must never be echoed
SR = 24000


def tone(seconds=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def pcm(seconds=0.5):
    return (tone(seconds) * 32767).astype("<i2").tobytes()


def mp3(seconds=0.5):
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                           "-i", "pipe:0", "-f", "mp3", "pipe:1"], input=tone(seconds).tobytes(), capture_output=True, check=True)
    return proc.stdout


def as_json(obj, status=200):
    return status, json.dumps(obj).encode(), "application/json"


class Fake:
    """A stand-in provider: `handle(request)` -> (status, body, content type[, headers]). It records
    every request (method, path, query, headers in lower case, body)."""

    def __init__(self, handle=None):
        self.requests = []
        self.handle = handle or (lambda req: as_json({"error": SECRET}, 404))
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _any(self):
                url = urllib.parse.urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                req = {"method": self.command, "path": url.path, "query": urllib.parse.parse_qs(url.query),
                       "headers": {k.lower(): v for k, v in self.headers.items()},
                       "body": self.rfile.read(length) if length else b""}
                fake.requests.append(req)
                status, body, ctype, *extra = fake.handle(req)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for name, value in (extra[0] if extra else {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _any

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *a):
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def json_body(self, i=-1):
        return json.loads(self.requests[i]["body"])

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Clean(unittest.TestCase):
    """Checks shared by the provider tests: a message is ours, never the key or the provider's body."""

    def assertSafe(self, text):
        self.assertNotIn(KEY, text)
        self.assertNotIn(SECRET, text)

    def assertFails(self, call, status, *words):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(ProviderError) as e:
            call()
        self.assertEqual(e.exception.status, status, str(e.exception))
        for word in words:
            self.assertIn(word, str(e.exception))
        self.assertSafe(str(e.exception))
        self.assertSafe(out.getvalue())          # the log line too
        return str(e.exception)


# ---- settings and routing (standard library only) ---------------------------------------------------

class Settings(Clean):
    def test_nothing_configured_changes_nothing(self):
        h = Hosted.from_env({})
        self.assertFalse(h)
        self.assertEqual((h.models(), h.voices()), ([], []))
        for voice in ("", "Speaker One", "clone: wren.wav", "trained: wren"):
            self.assertIsNone(h.route(voice, None))
            self.assertIsNone(h.route(voice, "xtts"))

    def test_keys_turn_providers_on_and_are_never_shown(self):
        env = {"HOSTED_VOICES": "on", "ELEVENLABS_API_KEY": KEY, "OPENAI_API_KEY": f" {KEY} ", "GEMINI_API_KEY": KEY,
               "OPENAI_TTS_MODEL": "tts-1-hd", "SPEECH_SERVERS": "local=http://127.0.0.1:9/v1"}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            h = Hosted.from_env(env)
        self.assertEqual(list(h.providers), ["elevenlabs", "openai", "gemini", "local"])
        self.assertEqual(h.providers["openai"]._key, KEY)               # stripped
        self.assertEqual(h.providers["openai"].model, "tts-1-hd")
        self.assertEqual(h.providers["gemini"].model, "gemini-2.5-flash-preview-tts")
        self.assertIn("Hosted voices:", out.getvalue())
        for entry in h.models():
            self.assertEqual((entry["clones"], entry["hosted"]), (False, True))
        self.assertSafe(out.getvalue() + json.dumps(h.models()) + " ".join(map(repr, h.providers.values())))
        self.assertEqual(h.providers["openai"].voices(), OpenAI.TTS1_VOICES)  # tts-1-hd has fewer voices

    def test_the_switch_is_off_by_default_whatever_keys_are_set(self):
        env = {"OPENAI_API_KEY": KEY, "ELEVENLABS_API_KEY": KEY, "SPEECH_SERVERS": "local=http://127.0.0.1:9/v1"}
        for switch in (None, "off", "0", "maybe"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                h = Hosted.from_env(dict(env, **({} if switch is None else {"HOSTED_VOICES": switch})))
            self.assertFalse(h)
            self.assertFalse(h.enabled)
            self.assertEqual((h.models(), h.voices()), ([], []))
            with self.assertRaises(ValueError) as e:        # a line in a hosted voice says why it can't
                h.route("openai: alloy", None)
            self.assertIn("PARLEY_HOSTED_VOICES=on", str(e.exception))
            self.assertIsNone(h.route("clone: wren.wav", None))
            self.assertIn("Hosted voices: off (PARLEY_HOSTED_VOICES)", out.getvalue())
            self.assertIn("ElevenLabs, OpenAI", out.getvalue())
            if switch == "maybe":
                self.assertIn("neither on nor off", out.getvalue())
            self.assertSafe(out.getvalue())

    def test_the_switch_alone_offers_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            h = Hosted.from_env({"HOSTED_VOICES": "on"})
        self.assertFalse(h)
        self.assertTrue(h.enabled)
        self.assertEqual(out.getvalue(), "")

    def test_an_unconfigured_provider_says_what_it_needs(self):
        h = Hosted()
        for voice, model, needs in (("openai: alloy", None, "OPENAI_API_KEY"), ("", "elevenlabs", "ELEVENLABS_API_KEY"),
                                    ("gemini: Kore", "xtts", "GEMINI_API_KEY")):
            with self.assertRaises(ValueError) as e:
                h.route(voice, model)
            self.assertIn(needs, str(e.exception))
        with self.assertRaises(ValueError):
            h.voices("gemini")

    def test_speech_servers(self):
        servers, problems = hosted.parse_servers(
            "local=http://127.0.0.1:8000; qwen=http://127.0.0.1:8088/v1/ model=qwen3-tts voices=calm,bright\n"
            "openai=http://127.0.0.1:1/v1; xtts=http://127.0.0.1:1; nameless; ftp=ftp://127.0.0.1/; "
            "odd=http://127.0.0.1:1 colour=red; tok=http://user:SECRETTOKEN@ host; Local=http://127.0.0.1:2",
            taken={"openai", "xtts"})
        self.assertEqual([s.id for s in servers], ["local", "qwen"])
        local, qwen = servers
        self.assertEqual((local.base, local.model), ("http://127.0.0.1:8000/v1", "tts-1"))     # /v1 added
        self.assertEqual((qwen.base, qwen.model, qwen.voices()), ("http://127.0.0.1:8088/v1", "qwen3-tts", ["calm", "bright"]))
        self.assertEqual(len(problems), 7, problems)
        self.assertNotIn("SECRETTOKEN", " ".join(problems))
        self.assertIn("already taken", problems[0])

    def test_routing(self):
        h = Hosted([OpenAI(KEY), Gemini(KEY), SpeechServer("local", "http://127.0.0.1:1", voices=["calm"])])
        name = lambda r: (r[0].id, r[1])  # noqa: E731
        self.assertEqual(name(h.route("openai: alloy")), ("openai", "alloy"))
        self.assertEqual(name(h.route("  OpenAI:  coral ")), ("openai", "coral"))
        self.assertEqual(name(h.route("alloy", "openai")), ("openai", "alloy"))
        self.assertEqual(name(h.route("", "gemini")), ("gemini", "Kore"))                 # the provider's default
        self.assertEqual(name(h.route("local: calm", "xtts")), ("local", "calm"))         # the voice wins over a local model
        self.assertEqual(name(h.route("openai:", None)), ("openai", "alloy"))
        self.assertIsNone(h.route("clone: wren.wav", "xtts"))
        with self.assertRaises(ValueError):
            h.route("openai: alloy", "gemini")                                         # two providers
        with self.assertRaises(ValueError):
            h.route("clone: wren.wav", "openai")                                       # a local voice on a hosted model
        self.assertEqual(h.voices("local"), ["local: calm"])
        self.assertEqual(h.voices()[:2], ["openai: alloy", "openai: ash"])


# ---- providers against fake servers ------------------------------------------------------------------

@unittest.skipUnless(AUDIO, "needs numpy and ffmpeg (run in the parley-voice image)")
class Providers(Clean):
    def setUp(self):
        self.fake = Fake()
        self.addCleanup(self.fake.close)

    # OpenAI

    def openai(self, model=""):
        return OpenAI(KEY, model, base=self.fake.url + "/v1")

    def test_openai_speaks(self):
        self.fake.handle = lambda req: (200, pcm(0.5), "application/octet-stream")
        wav, sr = self.openai().say("Alloy", "Hello there.")
        self.assertEqual(sr, SR)
        self.assertAlmostEqual(len(wav) / sr, 0.5, delta=0.01)
        req = self.fake.requests[-1]
        self.assertEqual((req["method"], req["path"], req["query"]), ("POST", "/v1/audio/speech", {}))
        self.assertEqual(req["headers"]["authorization"], f"Bearer {KEY}")
        self.assertEqual(self.fake.json_body(), {"model": "gpt-4o-mini-tts", "voice": "alloy", "input": "Hello there.",
                                                 "response_format": "pcm"})

    def test_openai_rate_is_applied_here(self):
        self.fake.handle = lambda req: (200, pcm(1.2), "application/octet-stream")
        wav, sr = self.openai().say("alloy", "Hello there.", speed=1.5)
        self.assertAlmostEqual(len(wav) / sr, 0.8, delta=0.05)
        self.assertNotIn("speed", self.fake.json_body())

    def test_openai_errors(self):
        cases = [
            (401, {"code": "invalid_api_key", "message": f"Incorrect API key provided: {KEY}. {SECRET}"}, 502, "OPENAI_API_KEY"),
            (429, {"code": "insufficient_quota", "message": SECRET}, 402, "quota"),
            (429, {"code": "rate_limit_exceeded", "message": SECRET}, 429, "rate-limiting"),
            (400, {"param": "voice", "message": f"Invalid value for 'voice'. {SECRET}"}, 400, "no voice 'nobody'"),
            (404, {"code": "model_not_found", "message": SECRET}, 502, "OPENAI_TTS_MODEL"),
            (503, {"message": SECRET}, 502, "HTTP 503"),
        ]
        for status, error, ours, words in cases:
            with self.subTest(status=status, code=error.get("code")):
                self.fake.handle = lambda req, s=status, e=error: as_json({"error": e}, s)
                self.assertFails(lambda: self.openai().say("nobody", "Hi."), ours, words)

    def test_too_long_text_is_refused_before_any_request(self):
        with self.assertRaises(ValueError):
            self.openai().say("alloy", "a" * (hosted.MAX_CHARS + 1))
        self.assertEqual(self.fake.requests, [])

    # ElevenLabs

    VOICES = {"voices": [{"voice_id": "A" * 20, "name": "Wren"}, {"voice_id": "B" * 20, "name": "Narrator"},
                         {"voice_id": "C" * 20, "name": "Narrator"}, {"name": "no id"}]}

    def eleven(self, voices=None):
        listed = voices if voices is not None else self.VOICES

        def handle(req):
            if req["path"] == "/v1/voices":
                return as_json(listed)
            if req["path"].startswith("/v1/text-to-speech/"):
                return 200, mp3(0.5), "audio/mpeg"
            return as_json({"detail": SECRET}, 404)
        self.fake.handle = handle
        return ElevenLabs(KEY, base=self.fake.url + "/v1")

    def test_elevenlabs_voices_and_speech(self):
        p = self.eleven()
        self.assertEqual(p.voices(), [f"Narrator ({'B' * 20})", f"Narrator ({'C' * 20})", "Wren"])
        self.assertEqual(self.fake.requests[-1]["headers"]["xi-api-key"], KEY)
        wav, sr = p.say("wren", "Hello there.")                          # by name, any case
        self.assertEqual(sr, SR)
        self.assertAlmostEqual(len(wav) / sr, 0.5, delta=0.1)
        req = self.fake.requests[-1]
        self.assertEqual(req["path"], f"/v1/text-to-speech/{'A' * 20}")
        self.assertEqual(req["query"], {"output_format": ["mp3_44100_128"]})
        self.assertEqual(json.loads(req["body"]), {"text": "Hello there.", "model_id": "eleven_multilingual_v2"})
        p.say(f"Narrator ({'C' * 20})", "Hi.")                         # a listed duplicate
        self.assertEqual(self.fake.requests[-1]["path"], f"/v1/text-to-speech/{'C' * 20}")
        p.say("D" * 20, "Hi.")                                          # a voice id, listed or not
        self.assertEqual(self.fake.requests[-1]["path"], f"/v1/text-to-speech/{'D' * 20}")
        with self.assertRaises(ValueError) as e:
            p.say("Nobody", "Hi.")
        self.assertIn("no voice called 'Nobody'", str(e.exception))

    def test_elevenlabs_finds_a_voice_added_since_the_list_was_fetched(self):
        p = self.eleven()
        p.voices()
        self.VOICES["voices"].append({"voice_id": "E" * 20, "name": "Calm"})
        self.addCleanup(self.VOICES["voices"].pop)
        old, hosted.REFETCH_AFTER = hosted.REFETCH_AFTER, 0
        self.addCleanup(setattr, hosted, "REFETCH_AFTER", old)
        p.say("Calm", "Hi.")
        self.assertEqual(self.fake.requests[-1]["path"], f"/v1/text-to-speech/{'E' * 20}")

    def test_elevenlabs_errors(self):
        cases = [
            (401, {"status": "invalid_api_key", "message": SECRET}, 502, "ELEVENLABS_API_KEY"),
            (401, {"status": "quota_exceeded", "message": SECRET}, 402, "out of credits"),
            (429, {"status": "too_many_requests", "message": SECRET}, 429, "rate-limiting"),
            (400, {"status": "voice_not_found", "message": SECRET}, 400, "no voice"),
            (401, {"status": "missing_permissions", "message": SECRET}, 502, "permission"),
            (500, SECRET, 502, "HTTP 500"),
        ]
        p = self.eleven()
        p.voices()
        for status, detail, ours, words in cases:
            with self.subTest(status=status, detail=detail):
                self.fake.handle = lambda req, s=status, d=detail: as_json({"detail": d}, s)
                self.assertFails(lambda: p.say("A" * 20, "Hi."), ours, words)

    def test_elevenlabs_bad_key_on_the_voice_list(self):
        self.fake.handle = lambda req: as_json({"detail": {"status": "invalid_api_key", "message": SECRET}}, 401)
        p = ElevenLabs(KEY, base=self.fake.url + "/v1")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(p.voices(), [])                             # /voices still answers
        self.assertFails(lambda: p.say("Wren", "Hi."), 502, "ELEVENLABS_API_KEY")

    # Gemini

    def gemini_ok(self, req):
        return as_json({"candidates": [{"content": {"parts": [{"inlineData": {
            "mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(pcm(0.5)).decode()}}]},
            "finishReason": "STOP"}]})

    def test_gemini_speaks(self):
        self.fake.handle = self.gemini_ok
        wav, sr = Gemini(KEY, base=self.fake.url + "/v1beta").say("kore", "Hello there.")
        self.assertEqual(sr, SR)
        self.assertAlmostEqual(len(wav) / sr, 0.5, delta=0.01)
        req = self.fake.requests[-1]
        self.assertEqual((req["path"], req["query"]), ("/v1beta/models/gemini-2.5-flash-preview-tts:generateContent", {}))
        self.assertEqual(req["headers"]["x-goog-api-key"], KEY)
        body = self.fake.json_body()
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "Hello there.")
        self.assertEqual(body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"], "Kore")

    def test_gemini_errors(self):
        invalid = {"code": 400, "status": "INVALID_ARGUMENT", "message": f"API key not valid. {SECRET}",
                   "details": [{"reason": "API_KEY_INVALID"}]}
        cases = [
            (400, {"error": invalid}, 502, "GEMINI_API_KEY"),
            (429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": SECRET}}, 429, "quota"),
            (404, {"error": {"status": "NOT_FOUND", "message": SECRET}}, 502, "GEMINI_TTS_MODEL"),
            (400, {"error": {"message": f"Voice name nobody is not supported. {SECRET}"}}, 400, "no voice"),
            (200, {"candidates": [{"finishReason": "OTHER"}]}, 502, "no audio (OTHER)"),
            (200, {"candidates": [{"finishReason": SECRET}]}, 502, "no audio."),
        ]
        p = Gemini(KEY, base=self.fake.url + "/v1beta")
        for status, body, ours, words in cases:
            with self.subTest(status=status, body=body):
                self.fake.handle = lambda req, s=status, b=body: as_json(b, s)
                self.assertFails(lambda: p.say("nobody", "Hi."), ours, words)

    # Speech servers

    def test_speech_server_lists_and_speaks_without_a_key(self):
        def handle(req):
            if req["path"] == "/v1/voices":
                return as_json({"voices": ["calm", {"id": "bright"}], "languages": ["en"]})
            if req["path"] == "/v1/audio/speech":
                return 200, mp3(0.5), "audio/mpeg"
            return as_json({"detail": "Not Found"}, 404)
        self.fake.handle = handle
        s = SpeechServer("local", self.fake.url, model="qwen3-tts")
        self.assertEqual(s.voices(), ["calm", "bright"])                 # after /v1/audio/voices said 404
        wav, sr = s.say("calm", "Hello there.")
        self.assertEqual(sr, SR)
        self.assertEqual(self.fake.json_body(), {"model": "qwen3-tts", "voice": "calm", "input": "Hello there.",
                                                 "response_format": "mp3"})
        self.assertTrue(all("authorization" not in r["headers"] for r in self.fake.requests))

    def test_speech_server_without_a_voice_list_gets_the_standard_names(self):
        self.assertEqual(SpeechServer("local", self.fake.url).voices(), SpeechServer.STANDARD)

    def test_speech_server_errors(self):
        s = SpeechServer("local", self.fake.url)
        self.fake.handle = lambda req: as_json({"detail": SECRET}, 422)
        self.assertFails(lambda: s.say("calm", "Hi."), 400, "The speech server 'local' refused", "'calm'")
        self.fake.handle = lambda req: as_json({"detail": SECRET}, 404)
        self.assertFails(lambda: s.say("calm", "Hi."), 502, "/v1")
        down = SpeechServer("down", f"http://127.0.0.1:{free_port()}")
        self.assertFails(lambda: down.say("calm", "Hi."), 504, "isn't reachable (connection refused)")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(down.voices(), [])                          # an unreachable server lists nothing

    def test_a_slow_provider_times_out(self):
        self.fake.handle = lambda req: (time.sleep(1.0), (200, pcm(), "application/octet-stream"))[1]
        old, hosted.SPEAK_TIMEOUT = hosted.SPEAK_TIMEOUT, 0.3
        self.addCleanup(setattr, hosted, "SPEAK_TIMEOUT", old)
        self.assertFails(lambda: self.openai().say("alloy", "Hi."), 504, "within 0.3 s")

    def test_a_redirect_is_not_followed(self):
        elsewhere = Fake(lambda req: (200, pcm(), "application/octet-stream"))
        self.addCleanup(elsewhere.close)
        self.fake.handle = lambda req: (307, b"", "text/plain", {"Location": elsewhere.url + "/v1/audio/speech"})
        self.assertFails(lambda: self.openai().say("alloy", "Hi."), 502, "redirect")
        self.assertEqual(elsewhere.requests, [])                         # the key went nowhere else


# ---- the pipeline: Engines ---------------------------------------------------------------------------

def wav_props(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes() / w.getframerate()


@unittest.skipIf(engines is None or not AUDIO, "needs the parley-voice image (Coqui TTS)")
class Pipeline(Clean):
    def setUp(self):
        self.fake = Fake(lambda req: (200, pcm(1.0), "application/octet-stream"))
        self.addCleanup(self.fake.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "voices").mkdir()
        self.eng = engines.Engines(model="xtts", language="en", device="cpu", voices_dir=Path(tmp.name) / "voices",
                                   cache_dir=Path(tmp.name) / "cache",
                                   hosted=Hosted([OpenAI(KEY, base=self.fake.url + "/v1"),
                                                  SpeechServer("local", "http://127.0.0.1:1", voices=["calm"])]))
        self.eng.cache_dir.mkdir()
        local_model(self.eng)

    def test_voice_lists(self):
        self.assertEqual(self.eng.list_voices()[:1], ["Speaker One"])
        self.assertEqual(self.eng.list_voices()[1:3], ["openai: alloy", "openai: ash"])
        self.assertEqual(self.eng.list_voices()[-1], "local: calm")
        self.assertEqual(self.eng.list_voices("openai"), [f"openai: {v}" for v in OpenAI.VOICES])
        self.assertEqual(self.eng.list_voices("xtts"), ["Speaker One"])          # a local model: its own voices only

    def test_a_line_goes_through_the_pipeline_and_the_cache(self):
        data = self.eng.synthesize("Hello there.", "openai: alloy")
        sr, channels, width, seconds = wav_props(data)
        self.assertEqual((sr, channels, width), (SR, 1, 2))                       # like every other model's
        self.assertAlmostEqual(seconds, 1.0, delta=0.02)
        self.assertEqual(len(self.fake.requests), 1)
        self.assertEqual(self.eng.synthesize("Hello there.", "openai: alloy"), data)   # cached: no second request
        self.assertEqual(self.eng.synthesize("Hello there.", "alloy", model="openai"), data)
        self.assertEqual(len(self.fake.requests), 1)
        faster = self.eng.synthesize("Hello there.", "openai: alloy", rate=10)    # speed 1.5
        self.assertAlmostEqual(wav_props(faster)[3], 1.0 / 1.5, delta=0.05)
        self.assertEqual(len(self.fake.requests), 2)
        self.eng.synthesize("Hello there.", "openai: alloy", fx="radio")          # the effect goes on the cached line
        quieter = self.eng.synthesize("Hello there.", "openai: alloy", volume=50)  # the shared tail: pitch, volume
        self.assertEqual(len(self.fake.requests), 3)
        level = lambda d: float(np.abs(np.frombuffer(d[44:44 + 2 * SR // 2], "<i2")).mean())  # noqa: E731
        self.assertAlmostEqual(level(quieter) / level(data), 0.5, delta=0.02)

    def test_hosted_voices_work_while_the_gpu_is_held(self):
        self.eng.reserve("Training a voice")
        self.assertEqual(wav_props(self.eng.synthesize("Hello.", "openai: alloy"))[0], SR)
        with self.assertRaises(engines.Busy):
            self.eng.synthesize("Hello.", "Speaker One")

    def test_info_lists_providers_as_models_that_cannot_clone(self):
        info = self.eng.info()
        hosted_models = [m for m in info["models"] if m["hosted"]]
        self.assertEqual([m["id"] for m in hosted_models], ["openai", "local"])
        self.assertTrue(all(m["clones"] is False for m in hosted_models))
        self.assertSafe(json.dumps(info))

    def test_made_by(self):
        self.assertEqual(self.eng.made_by("openai: alloy"), {"model": "openai", "provider_model": "gpt-4o-mini-tts", "engine": "OpenAI"})
        self.assertEqual(self.eng.made_by("Speaker One")["model"], "xtts")


def local_model(eng):
    """Pretend the default model is loaded with one speaker, so nothing is downloaded."""
    eng._pool[eng.default] = object()
    eng._speakers[eng.default] = ["Speaker One"]


# ---- the HTTP API: voice_server ----------------------------------------------------------------------

@unittest.skipIf(engines is None or not AUDIO, "needs the parley-voice image (Coqui TTS)")
class Api(Clean):
    @classmethod
    def setUpClass(cls):
        argv, sys.argv = sys.argv, ["voice_server.py", "--ui-port", "0"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                import voice_server
        finally:
            sys.argv = argv
        cls.vs = voice_server
        cls.fake = Fake()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.saved = (voice_server.engines.hosted, voice_server.engines.cache_dir)
        voice_server.engines.hosted = Hosted([OpenAI(KEY, base=cls.fake.url + "/v1")])
        voice_server.engines.cache_dir = Path(cls.tmp.name)
        cls.server = voice_server.Server(("127.0.0.1", 0), voice_server.Handler)
        threading.Thread(target=cls.server.serve_forever, args=(0.05,), daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.vs.engines.hosted, cls.vs.engines.cache_dir = cls.saved
        cls.fake.close()
        cls.tmp.cleanup()

    def setUp(self):
        local_model(self.vs.engines)
        self.fake.handle = lambda req: (200, pcm(0.5), "application/octet-stream")

    def get(self, path, **query):
        url = f"{self.base}{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        try:
            with self.opener.open(url, timeout=30) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type"), e.read()

    def test_voices(self):
        status, _, body = self.get("/voices")
        self.assertEqual(status, 200)
        self.assertIn("openai: alloy", body.decode().splitlines())
        status, _, body = self.get("/api/voices", model="openai")
        self.assertEqual(json.loads(body)["voices"][0], "openai: alloy")

    def test_tts(self):
        status, ctype, data = self.get("/tts", text="Hello there, Wren.", voice="openai: coral")
        self.assertEqual((status, ctype), (200, "audio/wav"))
        meta = self.vs.audio.read_metadata(data)
        self.assertEqual((meta["voice"], meta["model"], meta["provider_model"]), ("openai: coral", "openai", "gpt-4o-mini-tts"))
        self.assertEqual(meta["software"], "Parley voice service (OpenAI)")
        self.assertEqual(self.fake.json_body()["input"], meta["spoken_text"])       # the rewrite is what was sent

    def test_errors_in_the_usual_format(self):
        self.fake.handle = lambda req: as_json({"error": {"code": "invalid_api_key", "message": f"{KEY} {SECRET}"}}, 401)
        with contextlib.redirect_stdout(io.StringIO()):
            status, ctype, body = self.get("/tts", text="Something new to say.", voice="openai: alloy")
        self.assertEqual((status, ctype), (502, "text/plain; charset=utf-8"))
        self.assertIn("OPENAI_API_KEY", body.decode())
        self.assertSafe(body.decode())
        status, ctype, body = self.get("/api/voices", model="elevenlabs")
        self.assertEqual((status, ctype), (400, "application/json"))
        self.assertIn("ELEVENLABS_API_KEY", json.loads(body)["error"])

    def test_info_never_shows_a_key(self):
        status, _, body = self.get("/api/info")
        self.assertEqual(status, 200)
        self.assertIn({"id": "openai", "label": "OpenAI - hosted (gpt-4o-mini-tts)", "loaded": True, "clones": False,
                       "hosted": True}, json.loads(body)["models"])
        self.assertSafe(body.decode())

    def test_gpu_check_before_a_training(self):
        smi = self.vs.engines_module.subprocess.CompletedProcess([], 0, "16376, 7573\n", "")
        with mock.patch.object(self.vs.engines_module.subprocess, "run", return_value=smi):
            status, _, body = self.get("/api/studio/gpu")
        out = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual((out["gpu"]["total_gb"], out["gpu"]["free_gb"]), (16.0, 7.4))
        self.assertEqual((out["trainer"]["running"], out["hold"]["held"]), (False, False))
        with mock.patch.object(self.vs.engines_module.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(json.loads(self.get("/api/studio/gpu")[2])["gpu"])       # no GPU here

    def test_the_trainer_has_the_gpu(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(self.vs.studio, "gpu_wanted", return_value="The voice 'wren' is training"):
                self.vs.gpu_hold.look()
            try:
                hosted_line = self.get("/tts", text="Still here.", voice="openai: alloy")
                local_line = self.get("/tts", text="Still here.", voice="Speaker One")
                info = json.loads(self.get("/api/info")[2])
            finally:
                self.vs.gpu_hold.look()         # no trainer wants it any more
        self.assertEqual((info["gpu_hold"]["held"], info["gpu_hold"]["reason"]), (True, "The voice 'wren' is training"))
        self.assertIsNone(json.loads(self.get("/api/info")[2])["busy"])
        self.assertEqual(hosted_line[0], 200)
        self.assertEqual(local_line[0], 503)
        self.assertIn("hosted voices still work", info["busy"])


if __name__ == "__main__":
    unittest.main()
