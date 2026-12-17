"""Speech helpers: WAV headers, the audio store, voice parameters, the playback timeline and
heard text. Stdlib only."""
import io
import os
import struct
import tempfile
import time
import unittest
import wave

import support  # noqa: F401

from parley.speech import (AudioStore, Timeline, emotion_voice, heard_chunks, heard_text, patch_parley_extension,
                           voice_params, wav_info)


def make_wav(seconds: float, rate: int = 24000, info: bool = True) -> bytes:
    """A silent 16-bit mono WAV; with `info`, a LIST/INFO chunk after the data, as coqui writes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(round(seconds * rate)))
    data = buf.getvalue()
    if not info:
        return data
    body = b"INFO" + b"INAM" + struct.pack("<I", 3) + b"hi\0" + b"\0"
    chunk = b"LIST" + struct.pack("<I", len(body)) + body
    rest = data[12:] + chunk
    return b"RIFF" + struct.pack("<I", 4 + len(rest)) + b"WAVE" + rest


class WavTest(unittest.TestCase):
    def test_duration_from_the_header(self):
        self.assertAlmostEqual(wav_info(make_wav(1.5)).duration, 1.5, places=4)
        self.assertAlmostEqual(wav_info(make_wav(0.25, rate=22050, info=False)).duration, 0.25, places=3)
        info = wav_info(make_wav(0.1))
        self.assertEqual((info.rate, info.channels, info.bits), (24000, 1, 16))

    def test_chunks_before_the_data_and_odd_sizes(self):
        plain = make_wav(0.5, info=False)
        odd = b"junk" + struct.pack("<I", 3) + b"abc" + b"\0"          # odd size, padded
        rest = plain[12:36] + odd + plain[36:]                           # fmt, junk, data
        data = b"RIFF" + struct.pack("<I", 4 + len(rest)) + b"WAVE" + rest
        self.assertAlmostEqual(wav_info(data).duration, 0.5, places=4)

    def test_not_a_wav(self):
        for data in (b"", b"RIFF", b"<html>nope</html>", b"RIFF\0\0\0\0WAVEdata\0\0\0\0"):
            with self.assertRaises(ValueError):
                wav_info(data)


class AudioStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = AudioStore(os.path.join(self.tmp.name, "audio"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_read_and_ids(self):
        a = self.store.save(b"one")
        b = self.store.save(b"two")
        self.assertNotEqual(a, b)
        self.assertRegex(a, r"^[0-9a-f]{32}$")
        self.assertEqual(self.store.read(a), b"one")
        self.assertIsNone(self.store.read("0" * 32))
        for bad in ("../parley", "ABC", a + "0", a[:-1], "", a + ".wav"):
            self.assertIsNone(self.store.path(bad), bad)
            self.assertIsNone(self.store.read(bad), bad)
        self.assertEqual(sorted(os.listdir(self.store.folder)), sorted([a + ".wav", b + ".wav"]))

    def test_cleanup_removes_only_old_files(self):
        self.assertEqual(self.store.cleanup(60), 0)          # no folder yet: nothing to do
        old, new = self.store.save(b"old"), self.store.save(b"new")
        stray = self.store.folder / "x.tmp"
        stray.write_bytes(b"")
        keep = self.store.folder / "notes.txt"
        keep.write_text("not ours")
        past = time.time() - 7 * 3600
        for f in (self.store.path(old), stray, keep):
            os.utime(f, (past, past))
        self.assertEqual(self.store.cleanup(6 * 3600), 2)
        self.assertIsNone(self.store.read(old))
        self.assertEqual(self.store.read(new), b"new")
        self.assertTrue(keep.exists())


class VoiceParamsTest(unittest.TestCase):
    def test_from_the_card_or_the_default(self):
        self.assertEqual(voice_params({}), {})
        self.assertEqual(voice_params({}, "clone: wren.wav"), {"voice": "clone: wren.wav"})
        card = {"extensions": {"parley": {"voice": "trained: wren", "fx": "deeper+hall", "rate": 2,
                                          "pitch": -1.5, "volume": 80, "language": "en"}}}
        self.assertEqual(voice_params(card, "clone: other.wav"),
                         {"voice": "trained: wren", "fx": "deeper+hall", "rate": "2", "pitch": "-1.5",
                          "volume": "80", "language": "en"})
        odd = {"extensions": {"parley": {"voice": "  ", "fx": "none", "rate": 99, "pitch": True, "volume": "x"}}}
        self.assertEqual(voice_params(odd, "Ana Florence"), {"voice": "Ana Florence", "rate": "10"})
        self.assertEqual(voice_params({"extensions": {"parley": "x"}}), {})

    def test_patch(self):
        card = {"name": "Ada", "extensions": {"other": {"a": 1}, "parley": {"max_sentences": 2}}}
        out = patch_parley_extension(card, {"voice": " clone: wren.wav ", "fx": "deeper+hall", "rate": -3,
                                            "pitch": 1.5, "volume": 90})
        self.assertEqual(out["extensions"]["parley"], {"max_sentences": 2, "voice": "clone: wren.wav",
                                                       "fx": "deeper+hall", "rate": -3, "pitch": 1.5, "volume": 90})
        self.assertEqual(out["extensions"]["other"], {"a": 1})
        self.assertEqual(card["extensions"]["parley"], {"max_sentences": 2})      # the input is not changed
        cleared = patch_parley_extension(out, {"fx": None, "voice": ""})
        self.assertNotIn("fx", cleared["extensions"]["parley"])
        self.assertNotIn("voice", cleared["extensions"]["parley"])
        for bad in ({"colour": "red"}, {"rate": 11}, {"rate": "fast"}, {"pitch": True}, {"volume": -1},
                    {"fx": "deeper; rm -rf"}, {"voice": 5}, {"voice": "x" * 201}, {"max_sentences": 1.5}):
            with self.assertRaises(ValueError, msg=bad):
                patch_parley_extension(card, bad)
        with self.assertRaises(ValueError):
            patch_parley_extension(card, ["voice"])


class EmotionVoiceTest(unittest.TestCase):
    NAMES = ["Ana Florence", "clone: Wren.wav", "clone: Wren.happy.wav", "clone: Wren.Laughing.wav",
             "clone: other.sad.wav", "trained: Wren"]

    def test_a_clone_voice_takes_its_emotion_clip(self):
        self.assertEqual(emotion_voice("clone: Wren.wav", "happy", self.NAMES), "clone: Wren.happy.wav")
        self.assertEqual(emotion_voice("clone:Wren.wav", "happy", self.NAMES), "clone: Wren.happy.wav")
        self.assertEqual(emotion_voice("clone: Wren.wav", "laughing", self.NAMES), "clone: Wren.Laughing.wav")

    def test_otherwise_the_voice_stays(self):
        for voice, emotion in (("clone: Wren.wav", "sad"), ("clone: Wren.wav", None), ("trained: Wren", "happy"),
                               ("Ana Florence", "happy"), ("", "happy"), (None, "happy"),
                               ("clone: Wren.happy.wav", "happy")):
            self.assertIsNone(emotion_voice(voice, emotion, self.NAMES), (voice, emotion))
        self.assertIsNone(emotion_voice("clone: Wren.wav", "happy", []))


class TimelineTest(unittest.TestCase):
    def test_no_reports_chain_and_grace(self):
        tl = Timeline(grace=3.0)
        tl.sent(0, 2.0, at=10.0)
        tl.sent(1, 1.0, at=10.5)            # sent while chunk 0 plays: starts when it ends
        tl.sent(2, None, at=11.0)           # text only (no audio): takes no time
        tl.sent(3, 1.5, at=14.0)            # sent after a gap: starts when sent
        walk = [(c.index, s, e) for c, s, e, _ in tl.walk()]
        self.assertEqual(walk, [(0, 10.0, 12.0), (1, 12.0, 13.0), (2, 13.0, 13.0), (3, 14.0, 15.5)])
        self.assertEqual(tl.end_time(), 15.5 + 3.0)
        self.assertEqual(tl.heard(12.5), set())          # chunk 0 is not assumed heard before end + grace
        self.assertEqual(tl.heard(13.0), {2})            # the text-only chunk is on screen
        self.assertEqual(tl.heard(15.0), {0, 2})
        self.assertEqual(tl.heard(18.5), {0, 1, 2, 3})

    def test_reports(self):
        tl = Timeline(grace=3.0)
        tl.sent(0, 2.0, at=0.0)
        tl.sent(1, 2.0, at=0.1)
        tl.sent(2, 2.0, at=0.2)
        self.assertTrue(tl.report(0, "started", 0.5))     # the client started late
        self.assertFalse(tl.report(9, "started", 0.5))    # no such chunk
        self.assertEqual(tl.end_time(), 0.5 + 6.0 + 3.0)
        tl.report(0, "finished", 2.4)
        tl.report(1, "started", 2.5)
        self.assertEqual(tl.heard(2.6), {0, 1})
        tl.report(1, "skipped", 3.0)                     # stopped part way: still heard
        tl.report(2, "skipped", 3.0)                     # never played
        self.assertEqual(tl.heard(100), {0, 1})
        self.assertIsNone(tl.end_time())                 # the last chunk was reported: speech is over
        self.assertEqual(tl.reported(), {0, 1, 2})

    def test_skipped_before_it_was_due_takes_no_time(self):
        tl = Timeline(grace=1.0)
        tl.sent(0, 2.0, at=0.0)
        tl.sent(1, 2.0, at=0.0)
        tl.sent(2, 2.0, at=0.0)
        tl.report(1, "skipped", 0.5)
        walk = {c.index: (s, e) for c, s, e, _ in tl.walk()}
        self.assertEqual(walk[1], (2.0, 2.0))
        self.assertEqual(walk[2], (2.0, 4.0))
        self.assertEqual(tl.end_time(), 5.0)

    def test_text_only(self):
        tl = Timeline()
        tl.sent(0, None, at=1.0)
        self.assertFalse(tl.has_audio)
        self.assertIsNone(tl.end_time())
        self.assertEqual(tl.heard(1.0), {0})


class HeardTest(unittest.TestCase):
    TEXT = "[happy] One two three four. Five six seven eight. Nine ten eleven twelve."
    CHUNKS = [{"index": 0, "range": [0, 27]}, {"index": 1, "range": [28, 49]}, {"index": 2, "range": [50, 73]}]

    def test_reports_and_assumed(self):
        self.assertEqual(heard_chunks(self.CHUNKS, []), set())
        self.assertEqual(heard_chunks(self.CHUNKS, [], assumed=[0, 1, 2]), {0, 1, 2})
        reports = [{"chunk": 0, "state": "started"}, {"chunk": 1, "state": "skipped"}, {"chunk": 2, "state": "skipped"}]
        self.assertEqual(heard_chunks(self.CHUNKS, reports, assumed=[0, 1, 2]), {0})
        self.assertEqual(heard_text(self.TEXT, self.CHUNKS, {0}), "[happy] One two three four.")
        self.assertEqual(heard_text(self.TEXT, self.CHUNKS, {0, 2}), self.TEXT)
        self.assertEqual(heard_text(self.TEXT, self.CHUNKS, set()), "")


if __name__ == "__main__":
    unittest.main()
