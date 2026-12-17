"""How long content is kept (KEEP_HOURS): cached lines older than that are deleted, and so is the
training material of a Voice Studio voice nobody has worked on for that long (takes, uploads,
imported lines' text, training transcripts), never while it imports, waits to train or trains. The
outputs stay: <name>.wav, model/ and trial/. Needs numpy (the studio imports it): run it in the image.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")
try:
    import numpy  # noqa: F401
    import engines
    import studio
except ImportError:      # numpy missing: on a bare host
    studio = None

HOUR = 3600.0


class FakeEngines:
    device = "cpu"

    def forget(self, key):
        pass


def age(path, hours):
    """Set the time of a file, or of a folder and everything in it."""
    t = time.time() - hours * HOUR
    path = Path(path)
    for p in [*path.rglob("*"), path] if path.is_dir() else [path]:
        os.utime(p, (t, t))


@unittest.skipIf(studio is None, "needs numpy (run in the parley-voice image)")
class Cache(unittest.TestCase):
    def test_old_lines_go_and_speaker_data_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "voices" / "trained-wren").mkdir(parents=True)
            latents = cache / "voices" / "trained-wren" / "latents.pth"
            latents.write_bytes(b"x")
            for name, hours in (("old", 5), ("new", 1)):
                (cache / f"{name}.wav").write_bytes(b"RIFF")
                age(cache / f"{name}.wav", hours)
            age(latents, 100)
            self.assertEqual(engines.sweep_cache(cache, 4 * HOUR), 1)
            self.assertEqual(sorted(p.name for p in cache.glob("*.wav")), ["new.wav"])
            self.assertTrue(latents.exists())
            self.assertEqual(engines.sweep_cache(cache, 0), 0)          # 0: keep everything


@unittest.skipIf(studio is None, "needs numpy (run in the parley-voice image)")
class TrainingMaterial(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.voices = Path(self.tmp.name)
        self.studio = studio.Studio(self.voices, FakeEngines(), engines.LANGUAGES)

    def voice(self, name, hours_ago, imported=2):
        """A voice with two script takes and `imported` imported ones, compiled and trained."""
        self.studio.create(name)
        d = self.voices / name
        project = json.loads((d / "project.json").read_text())
        script = (d / "script.txt").read_text().splitlines()
        script += [f"an imported line {i}" for i in range(imported)]
        (d / "script.txt").write_text("\n".join(script) + "\n")
        for i in [0, 1] + list(range(project["base_lines"], len(script))):
            (d / "segments" / f"{i:04d}.wav").write_bytes(b"RIFF")
            project["segments"][str(i)] = {"text": script[i], "recorded": "then", "duration": 1.0, "issues": []}
        (d / "project.json").write_text(json.dumps(project))
        (d / "metadata_train.csv").write_text("a|b\n")
        (d / "imports").mkdir()
        (d / "model").mkdir()
        (d / "model" / "model.pth").write_bytes(b"model")
        (d / "model" / "reference.wav").write_bytes(b"RIFF")
        (d / "trial").mkdir()
        (d / "trial" / "model.pth").write_bytes(b"trial")
        (self.voices / f"{name}.wav").write_bytes(b"RIFF compiled")
        age(d, hours_ago)
        return d, project["base_lines"]

    def test_material_goes_and_outputs_stay(self):
        d, base = self.voice("wren", 5)
        self.assertEqual(self.studio.expire_training(4 * HOUR), ["wren"])
        self.assertEqual(list((d / "segments").iterdir()), [])
        self.assertFalse((d / "metadata_train.csv").exists())
        self.assertFalse((d / "imports").exists())
        project = json.loads((d / "project.json").read_text())
        self.assertEqual(project["segments"], {})
        script = (d / "script.txt").read_text().splitlines()
        self.assertEqual(len(script), base)                     # the imported lines' text is gone
        self.assertNotIn("an imported line 0", script)
        for kept in (self.voices / "wren.wav", d / "model" / "model.pth", d / "model" / "reference.wav",
                     d / "trial" / "model.pth"):
            self.assertTrue(kept.exists(), kept)
        self.assertEqual(self.studio.expire_training(4 * HOUR), [])     # nothing left to clear

    def test_recent_work_stays(self):
        d, _ = self.voice("wren", 5)
        age(d / "project.json", 1)                              # a take an hour ago
        self.assertEqual(self.studio.expire_training(4 * HOUR), [])
        self.assertTrue(any((d / "segments").iterdir()))

    def test_a_voice_waiting_to_train_or_training_stays(self):
        for flag in ("train.request", "train.claimed"):
            with self.subTest(flag=flag):
                d, _ = self.voice(f"wren-{flag[6:]}", 5)
                (d / flag).write_text("{}")
                age(d / flag, 5)
                self.assertEqual(self.studio.expire_training(4 * HOUR), [])
                self.assertTrue(any((d / "segments").iterdir()))
                shutil.rmtree(d)

    def test_a_voice_being_imported_into_stays(self):
        d, _ = self.voice("wren", 5)
        self.studio._importing = "wren"
        self.assertEqual(self.studio.expire_training(4 * HOUR), [])
        self.studio._importing = None
        self.assertEqual(self.studio.expire_training(4 * HOUR), ["wren"])

    def test_zero_keeps_everything(self):
        d, _ = self.voice("wren", 1000)
        self.assertEqual(self.studio.expire_training(0), [])
        self.assertTrue(any((d / "segments").iterdir()))


if __name__ == "__main__":
    unittest.main()
