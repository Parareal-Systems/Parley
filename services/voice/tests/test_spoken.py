"""Spoken-text rewrite and WAV metadata. Runs anywhere; with coqui-tts installed (inside the
container) the number / abbreviation / symbol expansions are checked too.

    python3 -m unittest discover -s tests          (from the repo root)
    docker exec <container> python3 -m unittest discover -s /app/tests
"""
import io
import os
import sys
import unittest
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
# The repo's server/ folder; inside the image (no repo next to the tests) the code is in /app.
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")

import spoken  # noqa: E402

try:
    import audio  # noqa: E402  (needs numpy)
except ImportError:  # pragma: no cover
    audio = None

COQUI = spoken.expand_numbers_multilingual is not None


class SpokenText(unittest.TestCase):
    def s(self, text):
        return spoken.spoken_text(text, "en")

    def test_markup_and_emoji(self):
        self.assertEqual(self.s("**Hello** _there_ 👋"), "Hello there.")
        self.assertEqual(self.s("See [the docs](https://x.io) now"), "See the docs now.")

    def test_pauses(self):
        self.assertEqual(self.s("Wait — what?"), "Wait, what?")
        self.assertEqual(self.s("It works (mostly)."), "It works, mostly.")
        self.assertEqual(self.s("Line one\nLine two"), "Line one. Line two.")
        self.assertEqual(self.s("No way!!!"), "No way!")

    def test_stage_directions_are_not_read(self):
        self.assertEqual(self.s("[gestures to the wine] Try this one."), "Try this one.")
        self.assertEqual(self.s("I love it [laughs] so much."), "I love it so much.")
        self.assertEqual(self.s("(smiling) Here you go. (She sets it down.) Enjoy!"), "Here you go. Enjoy!")
        self.assertEqual(self.s("(softly) (slowly) Hello there"), "Hello there.")
        self.assertEqual(self.s("Line one\n(beat)\nLine two"), "Line one. Line two.")
        self.assertEqual(self.s("See [the docs](https://x.io) now"), "See the docs now.")
        self.assertEqual(self.s("[waves]"), "")
        self.assertEqual(self.s("Try this one (she smiles). Oh (laughing) stop."), "Try this one. Oh stop.")
        self.assertEqual(self.s("It works (mostly)."), "It works, mostly.")

    def test_acronyms_and_shouting(self):
        self.assertEqual(self.s("The TTS works"), "The T T S works.")
        self.assertEqual(self.s("NASA called"), "Nasa called.")
        self.assertEqual(self.s("STOP RIGHT NOW"), "Stop right now.")
        self.assertEqual(self.s("Call the FBI"), "Call the F B I.")

    def test_closing_punctuation(self):
        self.assertTrue(self.s("hello there").endswith("."))
        self.assertTrue(self.s("Is it?").endswith("?"))

    @unittest.skipUnless(COQUI, "coqui-tts not installed")
    def test_numbers_symbols_abbreviations(self):
        out = self.s("Dr. Wren paid $12.50 for 2 items, 25% off & 3/4 done.")
        self.assertIn("Doctor Wren", out)
        self.assertIn("twelve dollars", out)
        self.assertIn("twenty-five percent", out)
        self.assertIn(" and ", out)
        self.assertIn("three out of four", out)
        self.assertNotRegex(out, r"\d")
        self.assertEqual(self.s("Meet me at 9:30 or 10:05 pm, at 7:00."),
                         "Meet me at nine thirty or ten oh five p m, at seven o'clock.")
        self.assertEqual(self.s("It weighs 3kg and goes 60 mph."), "It weighs three kilograms and goes sixty miles per hour.")
        self.assertIn("five pounds", self.s("It costs £5."))


@unittest.skipIf(audio is None, "numpy not available")
class Metadata(unittest.TestCase):
    def wav(self):
        import numpy as np
        return audio.wav_bytes(np.zeros(2400, np.float32), 24000)

    def test_round_trip_and_still_a_valid_wav(self):
        meta = {"source_text": "Dr. Wren — hi!", "spoken_text": "Doctor Wren, hi!", "voice": "clone: wren.wav",
                "model": "xtts", "language": "en", "rate": 0}
        data = audio.with_metadata(self.wav(), meta)
        back = audio.read_metadata(data)
        self.assertEqual(back["source_text"], meta["source_text"])
        self.assertEqual(back["spoken_text"], meta["spoken_text"])
        self.assertEqual(back["voice"], "clone: wren.wav")
        self.assertEqual(back["model"], "xtts")
        with wave.open(io.BytesIO(data)) as w:          # players still read it
            self.assertEqual(w.getnframes(), 2400)
        again = audio.with_metadata(data, dict(meta, spoken_text="Changed."))
        self.assertEqual(audio.read_metadata(again)["spoken_text"], "Changed.")
        self.assertEqual(again.count(b"LIST"), 1)        # replaced, not stacked

    def test_unicode(self):
        data = audio.with_metadata(self.wav(), {"source_text": "Grüße — 你好", "spoken_text": "Grüße, 你好."})
        self.assertEqual(audio.read_metadata(data)["source_text"], "Grüße — 你好")


if __name__ == "__main__":
    unittest.main()
