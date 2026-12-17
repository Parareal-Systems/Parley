"""Speech input over the WebSocket (P2, docs/PROTOCOL.md, Microphone): the brain with the fake LLM and
the fake speech backend (PARLEY_STT=fake: an energy VAD, transcripts "test speech of N.N seconds"),
driven like a client app. Needs aiohttp, so it runs in the brain image.

RealWhisper runs the real backend when faster-whisper is installed and a model folder is there
(PARLEY_TEST_STT_DIR, else /stt, else the repo's stt/), and is skipped otherwise:

    docker run --rm --network none -v "$PWD/tests:/app/tests:ro" -v "$PWD/stt:/stt:ro" parley-brain \\
        python -m unittest discover -s tests -p test_mic_protocol.py -v
"""
import asyncio
import importlib.util
import os
import time
import unittest
from pathlib import Path

import support
from test_stt import silence, tone

if support.HAVE_AIOHTTP:
    from parley.config import Settings
    from parley.server import PARLEY, create_app
    from test_tts_pipeline import Pipeline
else:  # pragma: no cover
    Pipeline = unittest.IsolatedAsyncioTestCase

RATE = 48000
FRAME = RATE * 2 // 10          # 100 ms of 48 kHz mono s16le


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Mic(Pipeline):
    SETTINGS = {"stt": "fake", "stt_ptt_timeout": 0.5}

    async def connect(self, audio=False):
        return await super().connect(audio=audio)

    async def send_audio(self, ws, pcm: bytes, frame: int = FRAME):
        for i in range(0, len(pcm), frame):
            await ws.send_bytes(pcm[i:i + frame])

    async def mic(self, ws, **extra):
        await ws.send_json({"type": "mic.start", "rate": RATE, "channels": 1, "format": "s16le", **extra})
        state, _ = await self.until(ws, lambda m: m["type"] in ("stt.state", "error"))
        self.assertEqual(state, {"type": "stt.state", "listening": True, "speaking": False, "_t": state["_t"]})
        return state

    @staticmethod
    def strip(m):
        return {k: v for k, v in m.items() if k != "_t"}

    async def expect_error(self, ws, msg, code):
        await ws.send_json(msg)
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], code, msg)
        return err

    async def test_mic_start_needs_a_session_and_a_valid_stream(self):
        ws = await self.connect()
        good = {"type": "mic.start", "rate": RATE, "channels": 1, "format": "s16le"}
        await self.expect_error(ws, good, "no_session")
        await ws.send_bytes(tone(0.5, RATE))                   # no stream: ignored
        await self.start_session(ws)
        for bad in ({"rate": 7999}, {"rate": 96001}, {"rate": None}, {"rate": "fast"}, {"channels": 2},
                    {"format": "f32le"}, {"mode": "loud"}, {"barge_in": "yes"}, {"language": "klingon!"},
                    {"language": "12"}, {"language": 5}):
            err = await self.expect_error(ws, {**good, **bad}, "bad_request")
            self.assertEqual(err["ref"], "mic.start")
        await self.expect_error(ws, {"type": "mic.stop"}, "no_mic_stream")
        for rate, language in ((8000, "en"), (44100, "zh-cn"), (96000, "auto")):
            await self.mic(ws, rate=rate, mode="ptt", barge_in=True, language=language)
        await ws.send_json({"type": "mic.stop"})
        stopped, _ = await self.until(ws, lambda m: m["type"] == "stt.state")
        self.assertEqual(self.strip(stopped), {"type": "stt.state", "listening": False, "speaking": False})
        await ws.close()

    async def test_open_mic_speech_becomes_the_users_message_and_gets_a_reply(self):
        ws = await self.connect()
        started, _ = await self.start_session(ws)
        await self.mic(ws)
        await self.send_audio(ws, silence(0.5, RATE) + tone(1.0, RATE) + silence(1.2, RATE))
        final, frames = await self.until(ws, lambda m: m["type"] == "stt.final")
        kinds = [m["type"] if m["type"] != "stt.state" else f"speaking:{m['speaking']}" for m in frames]
        self.assertEqual(kinds[0], "speaking:True")
        self.assertIn("stt.partial", kinds)
        self.assertEqual(kinds[-2:], ["speaking:False", "stt.final"])
        partial = next(m for m in frames if m["type"] == "stt.partial")
        self.assertRegex(partial["text"], r"^test speech of 0\.\d seconds$")
        # 1 s of tone; the energy VAD's 30 ms windows at its edges may add a window or two
        self.assertAlmostEqual(final["duration"], 1.0, delta=0.07)
        text = f"test speech of {final['duration']:.1f} seconds"
        self.assertEqual(self.strip(final), {"type": "stt.final", "text": text, "duration": final["duration"],
                                             "accepted": True, "reason": None})
        r = await self.reply(ws)                                # exactly as if the client had sent `say`
        self.assertEqual(r["start"]["kind"], "reply")
        self.assertIn("You said: " + text.replace(".", " "), " ".join(c["text"] for c in r["chunks"]))
        msgs = await self.messages(started["chat_id"])
        user = [m for m in msgs if m["role"] == "user"][-1]
        self.assertEqual(user["text"], text)
        self.assertEqual(user["meta"]["input"], "speech")
        await ws.close()

    async def test_ptt_stop_transcribes_at_once(self):
        ws = await self.connect()
        await self.start_session(ws)
        await self.mic(ws, mode="ptt")
        await self.send_audio(ws, tone(0.8, RATE) + silence(0.1, RATE))
        t0 = time.monotonic()
        await ws.send_json({"type": "mic.stop"})
        stopped, _ = await self.until(ws, lambda m: m["type"] == "stt.state" and not m["listening"])
        self.assertFalse(stopped["speaking"])
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertLess(final["_t"] - t0, 0.5)                  # no 700 ms of endpointing silence
        self.assertEqual((final["text"], final["accepted"]), ("test speech of 0.8 seconds", True))
        await self.reply(ws)
        await ws.close()

    async def test_ptt_audio_that_stops_arriving_ends_the_utterance(self):
        ws = await self.connect()
        await self.start_session(ws)
        await self.mic(ws, mode="ptt")
        await self.send_audio(ws, tone(0.6, RATE))
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final", timeout=3)    # stt_ptt_timeout 0.5
        self.assertEqual(final["text"], "test speech of 0.6 seconds")
        await ws.close()

    async def test_rejected_speech_gets_no_reply(self):
        ws = await self.connect()
        await self.start_session(ws)
        await self.mic(ws)
        await self.send_audio(ws, tone(0.15, RATE) + silence(1.0, RATE))
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertEqual((final["accepted"], final["reason"], final["text"]), (False, "too_short", ""))
        self.assertEqual([m for m in await self.quiet(ws, 0.4) if m["type"].startswith("reply.")], [])
        self.app[PARLEY].stt.script.append("Thanks for watching!")
        await self.send_audio(ws, tone(0.6, RATE) + silence(1.0, RATE))
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertEqual((final["accepted"], final["reason"]), (False, "phantom"))
        self.assertEqual([m for m in await self.quiet(ws, 0.4) if m["type"].startswith("reply.")], [])
        await ws.close()

    async def test_binary_frame_limits(self):
        ws = await self.connect()
        await self.start_session(ws)
        await self.mic(ws)
        await ws.send_bytes(bytes(300 * 1024))
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("too_large", "mic.audio"))
        audio = tone(1.0, RATE) + silence(1.0, RATE)
        for i in range(0, len(audio), 4801):                    # odd sizes split samples across frames
            await ws.send_bytes(audio[i:i + 4801])
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertEqual(final["text"], "test speech of 1.0 seconds")
        await ws.send_json({"type": "ping", "t": 1})            # still up
        await ws.close()

    async def test_session_stop_stops_listening(self):
        ws = await self.connect()
        await self.start_session(ws)
        await self.mic(ws)
        await ws.send_json({"type": "session.stop"})
        state, frames = await self.until(ws, lambda m: m["type"] == "stt.state")
        self.assertIn("session.ended", [m["type"] for m in frames])
        self.assertFalse(state["listening"])
        await self.send_audio(ws, tone(1.0, RATE) + silence(1.0, RATE))     # ignored now
        await self.expect_error(ws, {"type": "mic.stop"}, "no_mic_stream")
        await ws.close()

    async def test_a_second_mic_start_restarts_the_stream(self):
        ws = await self.connect()
        await self.start_session(ws)
        await self.mic(ws)
        await self.send_audio(ws, tone(0.6, RATE))              # mid-utterance ...
        await self.until(ws, lambda m: m["type"] == "stt.state" and m["speaking"])
        await self.mic(ws, mode="ptt", rate=16000)              # ... dropped by the restart
        await self.send_audio(ws, tone(0.5, 16000), frame=3200)
        await ws.send_json({"type": "mic.stop"})
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertEqual(final["text"], "test speech of 0.5 seconds")
        await ws.close()

    async def test_barge_in_interrupts_but_backchannels_do_not(self):
        self.settings.playback_grace = 5.0
        self.coqui.seconds = lambda text: 3.0
        ws = await self.connect(audio=True)
        started, _ = await self.start_session(ws)
        await self.mic(ws, barge_in=True)
        await ws.send_json({"type": "say", "text": "tell me about ferns"})
        r1 = await self.reply(ws)
        await ws.send_json({"type": "playback", "message_id": r1["id"], "chunk": 0, "state": "started"})
        stt = self.app[PARLEY].stt
        stt.script.append("Mhm.")
        await self.send_audio(ws, tone(0.5, RATE) + silence(1.0, RATE))
        final, frames = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertEqual((final["accepted"], final["reason"], final["text"]), (False, "backchannel", "Mhm."))
        self.assertFalse([m for m in frames + await self.quiet(ws, 0.3) if m["type"] == "reply.cancel"])
        stt.script.append("Wait, are they hard to grow?")
        await self.send_audio(ws, tone(0.8, RATE) + silence(1.0, RATE))
        final, _ = await self.until(ws, lambda m: m["type"] == "stt.final")
        self.assertTrue(final["accepted"])
        cancel, _ = await self.until(ws, lambda m: m["type"] == "reply.cancel")
        self.assertEqual(cancel["message_id"], r1["id"])
        self.assertEqual(cancel["heard_text"], r1["chunks"][0]["text"])          # only what was heard
        r2 = await self.reply(ws)
        self.assertIn("Wait, are they hard to grow", " ".join(c["text"] for c in r2["chunks"]))
        msgs = await self.messages(started["chat_id"])
        self.assertEqual([m["text"] for m in msgs if m["role"] == "user"][-2:],
                         ["tell me about ferns", "Wait, are they hard to grow?"])
        await ws.close()

    async def test_info_reports_speech_input(self):
        status, _headers, body = await self.fetch("/api/info")
        self.assertEqual(status, 200)
        import json
        self.assertEqual(json.loads(body)["stt"]["backend"], "fake")


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class MicOff(Pipeline):
    SETTINGS = {"stt": "off"}

    async def test_stt_unavailable(self):
        ws = await self.connect()
        await self.start_session(ws)
        await ws.send_json({"type": "mic.start", "rate": RATE, "channels": 1, "format": "s16le"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("stt_unavailable", "mic.start"))
        self.assertIn("PARLEY_STT=off", err["text"])
        await ws.send_bytes(tone(0.5, RATE))                    # still no stream: ignored
        await ws.close()


def _stt_folder():
    """(stt dir, model name) of a model to test with, or None."""
    if importlib.util.find_spec("faster_whisper") is None:
        return None
    from parley.sttmodel import DEFAULT_MODEL, problem
    wanted = os.environ.get("PARLEY_TEST_STT_MODEL") or DEFAULT_MODEL
    for d in (os.environ.get("PARLEY_TEST_STT_DIR"), "/stt", os.path.join(support.HERE, "..", "stt")):
        if d and not problem(Path(d) / wanted, wanted):
            return d, wanted
    return None


REAL = _stt_folder()


@unittest.skipUnless(REAL, "needs faster-whisper and a model in stt/ (see the module docstring)")
class RealWhisper(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import tempfile
        from parley.whisper import WhisperSTT
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings.load(env={}, data_dir=self.tmp.name, stt_dir=REAL[0], stt_model=REAL[1])
        self.stt = WhisperSTT(self.settings)
        self.assertIsNone(self.stt.unavailable())
        await self.stt.start()
        await asyncio.wait_for(asyncio.shield(self.stt.loaded), 120)

    async def asyncTearDown(self):
        await self.stt.close()
        self.tmp.cleanup()

    async def test_streaming_vad_matches_faster_whispers_own(self):
        import numpy as np
        from faster_whisper.vad import get_vad_model
        rng = np.random.default_rng(5)
        t = np.arange(16000 * 3) / 16000
        audio = (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) * (np.sin(2 * np.pi * 3 * t) > 0)
                 + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
        audio = audio[:len(audio) // 512 * 512]
        batch = (await asyncio.to_thread(get_vad_model(), audio)).reshape(-1)
        vad = self.stt.new_vad()
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        stream = [vad(pcm[i:i + 512].tobytes()) for i in range(0, len(pcm), 512)]
        np.testing.assert_allclose(stream, batch, atol=2e-3)

    async def test_silence_and_noise_are_not_speech(self):
        from parley.listen import judge
        vad = self.stt.new_vad()
        self.assertLess(max(vad(silence(0.032)) for _ in range(30)), 0.5)
        t = await self.stt.transcribe(silence(1.5), 1.5, "en")
        self.assertIsNotNone(judge(t, self.settings), t)         # whatever it heard in silence is rejected

    async def test_a_speech_recording(self):
        path = os.environ.get("PARLEY_TEST_SPEECH_WAV")
        if not path:
            self.skipTest("set PARLEY_TEST_SPEECH_WAV to a 16-bit mono WAV of speech")
        import wave
        from parley.listen import judge
        from parley.resample import Resampler
        with wave.open(path) as w:
            pcm = Resampler(w.getframerate()).process(w.readframes(w.getnframes()))
        t = await self.stt.transcribe(pcm, len(pcm) / 32000, "en")
        self.assertIsNone(judge(t, self.settings), t)
        self.assertGreater(len(t.text.split()), 1)


if __name__ == "__main__":
    unittest.main()
