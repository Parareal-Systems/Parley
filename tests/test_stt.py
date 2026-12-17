"""Speech input (P2): endpointing, the hallucination guard, barge-in rules and the resampler.

The endpointing and guard tests use the fake backend's energy VAD at 16 kHz and need only the
standard library; the resampler tests need numpy (skipped without it). The WebSocket tests are in
test_mic_protocol.py, and the real Whisper model is tested there too when it is available.
"""
import asyncio
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401  (puts the brain on the path, quiet)

from parley.config import Settings
from parley.listen import (EnergyVAD, Ears, FakeSTT, MicOptions, Stream, Transcript, is_backchannel, is_phantom,
                           judge, language_code, make_stt, normalize)
from parley import sttmodel

try:
    import numpy as np
    from parley.resample import Resampler
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

TMP = tempfile.TemporaryDirectory()


def settings(**over) -> Settings:
    return Settings.load(env={}, data_dir=TMP.name, **{"stt": "fake", **over})


def tone(seconds: float, rate: int = 16000, hz: float = 440.0, db: float = -10.0) -> bytes:
    n = int(round(seconds * rate))
    amp = 32767 * 10 ** (db / 20)
    return struct.pack(f"<{n}h", *(int(amp * math.sin(2 * math.pi * hz * i / rate)) for i in range(n)))


def silence(seconds: float, rate: int = 16000) -> bytes:
    return bytes(2 * int(round(seconds * rate)))


def run(stream: Stream, audio: bytes, chunk: int = 3200) -> list:
    events = []
    for i in range(0, len(audio), chunk):
        events += stream.feed(audio[i:i + chunk])
    return events


def kinds(events) -> list:
    return [e[0] if e[0] != "speaking" else f"speaking:{e[1]}" for e in events]


def finals(events) -> list:
    return [e[1] for e in events if e[0] == "final"]


class Guard(unittest.TestCase):
    def setUp(self):
        self.s = settings()

    def test_normalize(self):
        self.assertEqual(normalize("  Thanks for WATCHING!! "), "thanks for watching")
        self.assertEqual(normalize("Don't — stop."), "dont stop")
        self.assertEqual(normalize("Uh-huh..."), "uh huh")

    def test_phantoms(self):
        for text in ("Thank you for watching!", "THANKS FOR WATCHING.", "Subtitles by the Amara.org community",
                     "you", "You.", "[Music]", "(upbeat music)", "♪ ♪", "Please subscribe to my channel.",
                     "Untertitel im Auftrag des ZDF, 2021", "ご視聴ありがとうございました"):
            self.assertTrue(is_phantom(text), text)
        for text in ("Thank you!", "Could you water the ferns?", "You're welcome.", "Thanks, that helps.",
                     "I watched it twice", ".", ""):
            self.assertFalse(is_phantom(text), text)

    def test_backchannels(self):
        for text in ("Mhm.", "uh-huh", "Yeah, okay.", "hmm", "Mm-hmm", "Oh, right.", "OK"):
            self.assertTrue(is_backchannel(text), text)
        for text in ("yeah but why", "Okay, tell me more about the plants.", "Stop.", "", "...",
                     "yeah yeah yeah yeah yeah"):
            self.assertFalse(is_backchannel(text), text)

    def test_judge(self):
        s = self.s
        self.assertIsNone(judge(Transcript("Could you water the ferns, please?", 0.01, -0.1), s))
        self.assertEqual(judge(Transcript("", 0.0, 0.0), s), "empty")
        self.assertEqual(judge(Transcript(" . ", 0.0, 0.0), s), "empty")
        self.assertEqual(judge(Transcript("you", 0.86, -0.64), s), "no_speech")          # small.en on silence
        self.assertEqual(judge(Transcript("I'm", 0.1, -1.68), s), "low_confidence")
        self.assertEqual(judge(Transcript("Thanks for watching!", 0.0, -0.4), s), "phantom")
        self.assertEqual(judge(Transcript("[Music]", 0.0, -0.2), s), "phantom")
        strict = settings(stt_no_speech=0.0)
        self.assertEqual(judge(Transcript("hello", 0.0, -0.1), strict), "no_speech")

    def test_language_codes(self):
        self.assertEqual(language_code("EN"), "en")
        self.assertEqual(language_code("zh-cn"), "zh")
        self.assertIsNone(language_code("auto"))
        self.assertIsNone(language_code(""))
        self.assertIsNone(language_code(None))

    def test_settings(self):
        for bad in ({"stt": "loud"}, {"stt_model": "../x"}, {"stt_max_seconds": 31}, {"stt_vad_threshold": 1},
                    {"stt_silence_ms": 50}, {"stt_threads": 0}, {"stt_ptt_timeout": 0}):
            with self.assertRaises(ValueError, msg=bad):
                settings(**bad)
        s = Settings.load(env={"PARLEY_STT": "off", "PARLEY_STT_SILENCE_MS": "900"}, data_dir=TMP.name)
        self.assertEqual((s.stt, s.stt_silence_ms), ("off", 900))
        engine, why = make_stt(s)
        self.assertIsNone(engine)
        self.assertIn("PARLEY_STT=off", why)
        engine, why = make_stt(settings())
        self.assertIsInstance(engine, FakeSTT)


class Models(unittest.TestCase):
    def test_problem_checks_names_and_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "small.en"
            self.assertIn("no speech model", sttmodel.problem(folder, "small.en"))
            folder.mkdir()
            for name, (size, _sha) in sttmodel.MODELS["small.en"]["files"].items():
                with open(folder / name, "wb") as f:
                    f.truncate(size if name != "model.bin" else 10)
            self.assertIn("not 483545366", sttmodel.problem(folder, "small.en"))
            with open(folder / "model.bin", "wb") as f:
                f.truncate(483545366)
            self.assertIsNone(sttmodel.problem(folder, "small.en"))
            other = Path(d) / "my-own-model"
            other.mkdir()
            (other / "model.bin").write_bytes(b"x")
            self.assertIn("config.json", sttmodel.problem(other, "my-own-model"))
            (other / "config.json").write_text("{}")
            (other / "tokenizer.json").write_text("{}")
            self.assertIsNone(sttmodel.problem(other, "my-own-model"))

    def test_registry_is_pinned(self):
        self.assertIn(Settings().stt_model, sttmodel.MODELS)
        for name, spec in sttmodel.MODELS.items():
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$", name)
            self.assertEqual(spec["license"], "MIT")
            for fname, (size, sha) in spec["files"].items():
                self.assertGreater(size, 0)
                self.assertRegex(sha, r"^[0-9a-f]{64}$", f"{name}/{fname}")


class Endpointing(unittest.TestCase):
    def stream(self, mode="open", **over):
        return Stream(EnergyVAD(), mode, settings(**over))

    def test_energy_vad_threshold_is_minus_40_dbfs(self):
        vad = EnergyVAD()
        self.assertEqual(vad(silence(0.03)), 0.0)
        self.assertEqual(vad(tone(0.03, db=-46)), 0.0)          # RMS of a -46 dB-peak sine: -49 dBFS
        self.assertEqual(vad(tone(0.03, db=-34)), 1.0)          # -37 dBFS

    def test_summary_tells_muted_quiet_and_heard_apart(self):
        st = self.stream()
        self.assertEqual(st.summary(), "no audio")
        st.feed(silence(0.96))                                   # zeros: a muted client
        self.assertIn("1.0 s of audio, 100% of it zeros, peak none, speech score up to 0.00", st.summary())
        self.assertIn("0 utterance(s)", st.summary())
        st = self.stream()
        st.feed(tone(0.48, db=-50))                              # too quiet for the VAD
        self.assertIn("0% of it zeros, peak -50 dBFS, speech score up to 0.00 (speech starts at 0.50)", st.summary())
        st.feed(tone(0.48) + silence(1.0))                       # heard
        self.assertIn("peak -10 dBFS, speech score up to 1.00", st.summary())
        self.assertIn("1 utterance(s)", st.summary())

    def test_one_utterance_with_preroll_and_silence_end(self):
        st = self.stream()
        ev = run(st, silence(0.5) + tone(1.0) + silence(1.0))
        self.assertEqual(kinds(ev), ["speaking:True", "partial", "speaking:False", "final"])
        utt = finals(ev)[0]
        self.assertAlmostEqual(utt.speech, 1.0, delta=0.04)
        self.assertEqual(utt.cause, "silence")
        seconds = len(utt.pcm) / 32000
        self.assertAlmostEqual(seconds, 0.3 + utt.speech + 0.3, delta=0.04)    # pre-roll + speech + tail
        self.assertFalse(st.speaking)
        self.assertFalse(st.in_utterance)

    def test_silence_ends_after_700_ms(self):
        st = self.stream()
        ev = run(st, tone(1.0) + silence(0.6), chunk=480 * 2)
        self.assertEqual(finals(ev), [])                        # 600 ms of silence: still going
        ev = run(st, silence(0.15), chunk=480 * 2)
        self.assertEqual(len(finals(ev)), 1)

    def test_short_pauses_stay_in_one_utterance(self):
        ev = run(self.stream(), tone(0.5) + silence(0.4) + tone(0.5) + silence(1.0))
        self.assertEqual(len(finals(ev)), 1)
        self.assertAlmostEqual(finals(ev)[0].speech, 1.0, delta=0.05)
        ev = run(self.stream(), tone(0.5) + silence(0.9) + tone(0.5) + silence(1.0))
        self.assertEqual(len(finals(ev)), 2)

    def test_quiet_audio_is_not_speech(self):
        ev = run(self.stream(), tone(2.0, db=-50) + silence(1.0))
        self.assertEqual(ev, [])

    def test_long_speech_is_cut_at_the_maximum(self):
        ev = run(self.stream(stt_max_seconds=2.5, stt_partial_every=0), tone(3.5) + silence(1.0))
        utts = finals(ev)
        self.assertEqual([u.cause for u in utts], ["max", "silence"])
        self.assertAlmostEqual(len(utts[0].pcm) / 32000, 2.5, delta=0.04)
        self.assertAlmostEqual(utts[0].speech + utts[1].speech, 3.5, delta=0.1)
        self.assertEqual(kinds(ev), ["speaking:True", "speaking:False", "final", "speaking:True",
                                     "speaking:False", "final"])

    def test_partials_about_every_second(self):
        ev = run(self.stream(), tone(3.2) + silence(1.0))
        partials = [e for e in ev if e[0] == "partial"]
        self.assertEqual(len(partials), 3)
        speech = [p[3] for p in partials]
        self.assertEqual(speech, sorted(speech))
        self.assertTrue(all(p[1] == finals(ev)[0].id for p in partials))
        self.assertNotIn("partial", kinds(run(self.stream(stt_partial_every=0), tone(3.2) + silence(1.0))))

    def test_chunk_size_does_not_matter(self):
        audio = silence(0.3) + tone(0.8) + silence(0.3) + tone(0.6) + silence(1.0)
        whole = run(self.stream(), audio, chunk=len(audio))
        rng = random.Random(7)
        st, ev, i = self.stream(), [], 0
        while i < len(audio):
            n = rng.choice((2, 160, 962, 4800))
            ev += st.feed(audio[i:i + n])
            i += n
        self.assertEqual(kinds(ev), kinds(whole))
        self.assertEqual([u.pcm for u in finals(ev)], [u.pcm for u in finals(whole)])

    def test_ptt_ignores_silence_and_ends_on_stop(self):
        st = self.stream("ptt", stt_partial_every=0)
        ev = run(st, silence(0.4) + tone(0.6) + silence(1.5) + tone(0.4) + silence(0.2))
        self.assertEqual(finals(ev), [])
        self.assertEqual(kinds(ev), ["speaking:True", "speaking:False", "speaking:True"])
        ev = st.stop()
        self.assertEqual(kinds(ev), ["speaking:False", "final"])
        utt = finals(ev)[0]
        self.assertEqual(utt.cause, "stop")
        self.assertAlmostEqual(utt.speech, 1.0, delta=0.08)    # two tones, each rounded up to 30 ms windows
        self.assertEqual(st.stop(), [])                         # nothing more

    def test_ptt_stop_without_speech_still_gives_a_final(self):
        st = self.stream("ptt")
        run(st, silence(0.5))
        ev = st.stop()
        self.assertEqual(kinds(ev), ["final"])
        self.assertEqual(finals(ev)[0].speech, 0.0)
        self.assertEqual(st.stop(), [])

    def test_open_stop_flushes_speech_in_progress(self):
        st = self.stream()
        ev = run(st, tone(0.5) + silence(0.1))
        self.assertEqual(finals(ev), [])
        ev = st.stop()
        self.assertEqual(finals(ev)[0].cause, "stop")
        self.assertEqual(self.stream().stop(), [])              # open mic, nothing said: no final

    def test_ptt_timeout(self):
        st = self.stream("ptt")
        self.assertEqual(st.timeout(), [])
        run(st, tone(0.5))
        ev = st.timeout()
        self.assertEqual([u.cause for u in finals(ev)], ["timeout"])


class FakeRuntime:
    def __init__(self):
        self.busy = False
        self.said = []
        self.character = {"card": {"extensions": {"parley": {"language": "en"}}}}

    async def say(self, text, reply=True, meta=None):
        self.said.append((text, meta))


class FakeOwner:
    name = "test@local"

    def __init__(self):
        self.runtime = FakeRuntime()
        self.sent = []

    async def send(self, msg):
        self.sent.append(msg)

    def of(self, kind):
        return [m for m in self.sent if m["type"] == kind]


class EarsLogic(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.owner = FakeOwner()
        self.engine = FakeSTT()
        self.ears = Ears(self.engine, settings(stt_ptt_timeout=0.2), self.owner)

    async def feed(self, audio, chunk=3200):
        for i in range(0, len(audio), chunk):
            await self.ears.feed(audio[i:i + chunk])
            await asyncio.sleep(0)          # the receive loop waits for the next frame

    async def settle(self):
        for _ in range(50):
            if not self.ears.tasks:
                return
            await asyncio.sleep(0.01)

    async def test_open_mic_end_to_end(self):
        await self.ears.start(MicOptions(rate=16000))
        self.assertEqual(self.owner.sent[0], {"type": "stt.state", "listening": True, "speaking": False})
        await self.feed(silence(0.3) + tone(1.0) + silence(1.0))
        await self.settle()
        kinds_sent = [m["type"] if m["type"] != "stt.state" else f"state:{m['speaking']}" for m in self.owner.sent]
        self.assertEqual(kinds_sent, ["state:False", "state:True", "stt.partial", "state:False", "stt.final"])
        final = self.owner.of("stt.final")[0]
        self.assertEqual(final, {"type": "stt.final", "text": "test speech of 1.0 seconds", "duration": 1.02,
                                 "accepted": True, "reason": None})
        self.assertEqual(self.owner.runtime.said, [("test speech of 1.0 seconds",
                                                    {"input": "speech", "duration": 1.02})])
        self.assertEqual(self.engine.calls[-1]["language"], "en")          # the character's voice language

    async def test_too_short_is_rejected_without_decoding(self):
        await self.ears.start(MicOptions(rate=16000))
        await self.feed(tone(0.15) + silence(1.0))
        await self.settle()
        final = self.owner.of("stt.final")[0]
        self.assertEqual((final["accepted"], final["reason"], final["text"]), (False, "too_short", ""))
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.owner.runtime.said, [])

    async def test_guard_rejections_reach_the_client(self):
        await self.ears.start(MicOptions(rate=16000, mode="ptt"))
        self.engine.script.append("Thanks for watching!")
        await self.feed(tone(0.8))
        await self.ears.stop()
        await self.settle()
        final = self.owner.of("stt.final")[0]
        self.assertEqual((final["accepted"], final["reason"], final["text"]), (False, "phantom", "Thanks for watching!"))
        self.assertEqual(self.owner.runtime.said, [])

    async def test_ptt_stop_transcribes_at_once(self):
        await self.ears.start(MicOptions(rate=16000, mode="ptt"))
        await self.feed(tone(0.8) + silence(0.05))
        self.assertEqual(self.owner.of("stt.final"), [])
        await self.ears.stop()
        self.assertEqual(self.owner.sent[-1], {"type": "stt.state", "listening": False, "speaking": False})
        await self.settle()
        self.assertEqual(self.owner.of("stt.final")[0]["text"], "test speech of 0.8 seconds")
        await self.ears.feed(tone(0.5))                         # after mic.stop: ignored
        self.assertEqual(len(self.owner.of("stt.final")), 1)

    async def test_ptt_stop_with_nothing_said(self):
        await self.ears.start(MicOptions(rate=16000, mode="ptt"))
        await self.feed(silence(0.5))
        await self.ears.stop()
        await self.settle()
        final = self.owner.of("stt.final")[0]
        self.assertEqual((final["accepted"], final["reason"], final["duration"]), (False, "no_speech", 0.0))

    async def test_ptt_audio_timeout_ends_the_utterance(self):
        await self.ears.start(MicOptions(rate=16000, mode="ptt"))
        await self.feed(tone(0.6))
        await asyncio.sleep(0.4)                                # stt_ptt_timeout = 0.2
        await self.settle()
        self.assertEqual(self.owner.of("stt.final")[0]["text"], "test speech of 0.6 seconds")
        self.assertTrue(self.ears.listening)                    # the stream stays open

    async def test_barge_in_drops_backchannels_while_the_character_talks(self):
        rt = self.owner.runtime
        rt.busy = True
        await self.ears.start(MicOptions(rate=16000, barge_in=True))
        self.engine.script.extend(["Mhm.", "Wait, I have a question."])
        await self.feed(tone(0.5) + silence(1.0) + tone(0.5) + silence(1.0))
        await self.settle()
        f1, f2 = self.owner.of("stt.final")
        self.assertEqual((f1["accepted"], f1["reason"]), (False, "backchannel"))
        self.assertEqual((f2["accepted"], f2["reason"]), (True, None))
        self.assertEqual([t for t, _ in rt.said], ["Wait, I have a question."])

    async def test_backchannels_count_when_nobody_is_talking_or_without_barge_in(self):
        rt = self.owner.runtime
        await self.ears.start(MicOptions(rate=16000, barge_in=True))
        self.engine.script.append("Yeah.")                      # idle: an answer
        await self.feed(tone(0.5) + silence(1.0))
        await self.settle()
        rt.busy = True
        await self.ears.start(MicOptions(rate=16000, barge_in=False))
        self.engine.script.append("Okay.")                      # no barge-in: like typed input
        await self.feed(tone(0.5) + silence(1.0))
        await self.settle()
        self.assertEqual([t for t, _ in rt.said], ["Yeah.", "Okay."])

    async def test_a_backchannel_said_during_a_reply_is_dropped_even_if_the_reply_ends_first(self):
        rt = self.owner.runtime
        self.engine.delay = 0.1
        await self.ears.start(MicOptions(rate=16000, barge_in=True))
        self.engine.script.append("Uh-huh.")
        rt.busy = True
        await self.feed(tone(0.5) + silence(0.2))
        rt.busy = False                                         # the reply ends while the user is quiet
        await self.feed(silence(0.8))
        await self.settle()
        self.assertEqual(self.owner.of("stt.final")[0]["reason"], "backchannel")
        self.assertEqual(rt.said, [])

    async def test_finals_stay_in_order_and_partials_never_follow_their_final(self):
        self.engine.delay = 0.05
        await self.ears.start(MicOptions(rate=16000))
        self.engine.script.extend(["first", "second"])
        await self.feed(tone(1.2) + silence(0.8) + tone(0.4) + silence(1.0))
        await self.settle()
        texts = [m.get("text") for m in self.owner.sent if m["type"] in ("stt.final", "stt.partial")]
        self.assertEqual(texts[-2:], ["first", "second"])
        self.assertEqual(texts.count("first"), 1)
        last_final = max(i for i, m in enumerate(self.owner.sent) if m["type"] == "stt.final")
        partial_after = [m for m in self.owner.sent[last_final:] if m["type"] == "stt.partial"]
        self.assertEqual(partial_after, [])

    async def test_restart_drops_the_utterance_in_progress(self):
        await self.ears.start(MicOptions(rate=16000))
        await self.feed(tone(0.6))
        await self.ears.start(MicOptions(rate=16000, mode="ptt"))
        self.assertEqual(self.owner.sent[-1], {"type": "stt.state", "listening": True, "speaking": False})
        await self.ears.stop()
        await self.settle()
        finals_sent = self.owner.of("stt.final")
        self.assertEqual([f["reason"] for f in finals_sent], ["no_speech"])     # the ptt press, nothing said

    async def test_odd_frames_are_stitched(self):
        await self.ears.start(MicOptions(rate=16000))
        audio = tone(1.0) + silence(1.0)
        for i in range(0, len(audio), 801):                     # odd lengths split samples
            await self.ears.feed(audio[i:i + 801])
        await self.settle()
        self.assertEqual(self.owner.of("stt.final")[0]["text"], "test speech of 1.0 seconds")

    async def test_end_session_and_close(self):
        await self.ears.start(MicOptions(rate=16000))
        await self.ears.end_session()
        self.assertEqual(self.owner.sent[-1], {"type": "stt.state", "listening": False, "speaking": False})
        self.assertFalse(self.ears.listening)
        self.ears.close()
        await self.ears.feed(tone(1.0))
        self.assertEqual(self.owner.of("stt.final"), [])


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class Resampling(unittest.TestCase):
    @staticmethod
    def sine(hz, rate, seconds=1.0, amp=0.5):
        t = np.arange(int(rate * seconds)) / rate
        return (amp * 32767 * np.sin(2 * np.pi * hz * t)).astype("<i2").tobytes()

    @staticmethod
    def spectrum(pcm, rate):
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)[400:-400]
        mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        return np.fft.rfftfreq(len(x), 1 / rate), mag

    def test_a_1khz_tone_keeps_its_frequency_and_level(self):
        for rate in (8000, 22050, 44100, 48000, 96000):
            out = Resampler(rate).process(self.sine(1000, rate))
            self.assertAlmostEqual(len(out) / 2, 16000, delta=2, msg=rate)
            freqs, mag = self.spectrum(out, 16000)
            self.assertAlmostEqual(freqs[np.argmax(mag)], 1000, delta=2, msg=rate)
            x = np.frombuffer(out, dtype="<i2").astype(np.float64)[400:-400]
            rms_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) / (0.5 * 32767 / np.sqrt(2)))
            self.assertLess(abs(rms_db), 0.2, msg=rate)        # the level is kept

    def test_aliasing_is_suppressed(self):
        # 10 kHz and 13 kHz are above 16 kHz's Nyquist: plain decimation would fold them to 6 and 3 kHz
        for rate, hz in ((48000, 10000), (48000, 13000), (44100, 12000), (96000, 20000)):
            out = np.frombuffer(Resampler(rate).process(self.sine(hz, rate)), dtype="<i2").astype(np.float64)
            level = 20 * np.log10(max(np.sqrt(np.mean(out[400:-400] ** 2)), 1e-9) / (0.5 * 32767 / np.sqrt(2)))
            self.assertLess(level, -50, msg=(rate, hz))

    def test_streaming_matches_one_block(self):
        audio = self.sine(700, 44100, 0.7) + self.sine(3100, 44100, 0.5)
        whole = Resampler(44100).process(audio)
        r, out, i = Resampler(44100), b"", 0
        rng = random.Random(3)
        while i < len(audio):
            n = 2 * rng.randint(1, 3000)
            out += r.process(audio[i:i + n])
            i += n
        self.assertEqual(out, whole)

    def test_16khz_passes_through(self):
        audio = self.sine(1000, 16000, 0.1)
        self.assertEqual(Resampler(16000).process(audio), audio)


if __name__ == "__main__":
    unittest.main()
