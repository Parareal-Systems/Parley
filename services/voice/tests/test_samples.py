"""The recordings that come with the voice service (server/samples): found beside the user's own, which win when
two have the same name; and each one short, clean to pass on, and credited."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

import numpy as np

import audio
import breeze
import engines

SAMPLES = Path(audio.__file__).with_name("samples")


class Samples(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.own, self.samples = Path(tmp.name) / "voices", Path(tmp.name) / "samples"
        for folder, names in ((self.own, ("wren.wav", "a note.txt")), (self.samples, ("Wren.wav", "Wren_2.wav"))):
            folder.mkdir()
            for name in names:
                audio.write_wav(folder / name, np.zeros(1000, dtype=np.float32), audio.STUDIO_SR)

    def test_yours_wins_over_a_sample_with_its_name(self):
        eng = engines.Engines(model="xtts", language="en", device="cpu", voices_dir=self.own, cache_dir=self.own, samples_dir=self.samples)
        self.assertEqual(eng.clone_files(), ["Wren_2.wav", "wren.wav"])
        self.assertEqual(eng._references("clone: wren.wav", for_vc=False), ([self.own / "wren.wav"], "wren"))
        self.assertEqual(eng._references("clone: Wren_2.wav", for_vc=True), ([self.samples / "Wren_2.wav"], "Wren_2"))
        for gone in ("clone: nobody.wav", "clone: ../samples/nobody.wav"):
            with self.assertRaises(FileNotFoundError):
                eng._references(gone, for_vc=False)

    def test_breeze_copies_them_too(self):
        b = breeze.Breeze(voices_dir=self.own, samples_dir=self.samples)
        self.assertEqual(b.clip("breeze: Wren_2"), self.samples / "Wren_2.wav")
        self.assertEqual(list(b.clips()), ["wren", "Wren_2"])

    def test_no_samples_folder_is_fine(self):
        self.assertEqual(list(audio.clips(self.own, None)), list(audio.clips(self.own, self.own / "nowhere")))

    def test_what_ships_is_short_and_credited(self):
        credits = json.loads((SAMPLES / "credits.json").read_text(encoding="utf-8"))
        self.assertEqual(set(audio.clips(SAMPLES)), set(credits))
        for name, path in audio.clips(SAMPLES).items():
            with self.subTest(name):
                x, sr = audio.read_wav(path)
                self.assertEqual(sr, audio.STUDIO_SR)
                self.assertTrue(8 <= len(x) / sr <= 30, f"{len(x) / sr:.1f} s")
                for key in ("title", "source", "license", "license_url", "credit", "text"):
                    self.assertTrue(credits[name].get(key), key)


if __name__ == "__main__":
    unittest.main()
