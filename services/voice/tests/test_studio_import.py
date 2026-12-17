"""The Voice Studio's import queue: several uploads per voice, worked through one after another in a
background thread, each cut into clips and transcribed. The audio functions and the speech recogniser
are stand-ins here, so this checks the queue, not the audio.

Needs numpy (the studio imports it), so run it in the image:
    docker run --rm --network none -v "$PWD/services/voice/tests:/tests:ro" --entrypoint python \
        parley-voice -m unittest discover -s /tests
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")

try:
    import numpy as np
    import studio  # noqa: E402
except ImportError:      # numpy missing: on a bare host
    studio = None


class FakeEngines:
    device = "cpu"

    def forget(self, key):
        pass

    def _free(self):
        pass


def fake_decode(data):
    """b"clips:N" is N seconds of 'speech', one clip a second; anything else is not audio."""
    if not data.startswith(b"clips:"):
        raise studio.audio.AudioError("That file is not audio")
    return np.zeros(int(data[6:]) * studio.audio.STUDIO_SR, dtype=np.float32)


def fake_split(x, sr, _clip_seconds):
    return [(i * sr, (i + 1) * sr) for i in range(len(x) // sr)]


@unittest.skipIf(studio is None, "needs numpy (run in the parley-voice image)")
class ImportQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.voices = Path(self.tmp.name)
        self.saved = {name: getattr(studio.audio, name) for name in ("decode", "split_speech", "clean_take", "write_wav")}
        self.saved_asr = studio._Transcriber
        studio.audio.decode = fake_decode
        studio.audio.split_speech = fake_split
        studio.audio.clean_take = lambda seg, sr, taps=True: (seg, {"duration": len(seg) / sr, "issues": []})
        studio.audio.write_wav = lambda path, wav, sr: Path(path).write_bytes(b"RIFF")
        self.gate = None             # a threading.Event: when set, every clip waits for it
        self.heard = []
        test = self

        class Asr:
            def __init__(self, device):
                pass

            def __call__(self, wav, sr, language):
                if test.gate is not None:
                    test.gate.wait(5)
                test.heard.append(language)
                return f"Wren says line {len(test.heard)}."
        studio._Transcriber = Asr
        self.st = studio.Studio(self.voices, FakeEngines(), ["en", "de"])
        self.slug = self.st.create("Wren", "en")["slug"]

    def tearDown(self):
        if self.gate is not None:
            self.gate.set()
        try:
            self.wait_idle()          # before the real ones are back: a late worker would load Whisper
        finally:
            for name, fn in self.saved.items():
                setattr(studio.audio, name, fn)
            studio._Transcriber = self.saved_asr
        self.tmp.cleanup()

    def wait_idle(self, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            with self.st.lock:
                if self.st._worker is None:
                    return
            time.sleep(0.01)
        self.fail("the import queue did not finish")

    def state(self):
        return self.st.get(self.slug)["import"]

    def test_several_uploads_are_imported_in_order(self):
        base = self.st.get(self.slug)["lines"]
        for n, name in ((2, "memo 1.m4a"), (3, "memo 2.m4a"), (1, "memo 3.m4a")):
            self.st.import_audio(self.slug, f"clips:{n}".encode(), name)
        self.wait_idle()
        im = self.state()
        self.assertEqual(im["state"], "done")
        self.assertEqual(im["added"], 6)
        self.assertEqual([(f["file"], f["added"]) for f in im["files"]], [("memo 1.m4a", 2), ("memo 2.m4a", 3), ("memo 3.m4a", 1)])
        v = self.st.get(self.slug)
        self.assertEqual(v["lines"], base + 6)
        self.assertEqual(v["script"][-1]["text"], "Wren says line 6.")
        self.assertEqual(list((self.voices / self.slug / "imports").iterdir()), [])     # uploads are removed

    def test_a_bad_file_does_not_stop_the_rest(self):
        self.st.import_audio(self.slug, b"not audio", "notes.txt")
        self.st.import_audio(self.slug, b"clips:2", "memo.m4a")
        self.wait_idle()
        im = self.state()
        self.assertEqual(im["state"], "done")
        self.assertEqual(im["files"][0]["file"], "notes.txt")
        self.assertIn("not audio", im["files"][0]["error"])
        self.assertEqual(im["files"][1]["added"], 2)

    def test_nothing_usable_fails(self):
        self.st.import_audio(self.slug, b"not audio", "notes.txt")
        self.wait_idle()
        im = self.state()
        self.assertEqual(im["state"], "failed")
        self.assertIn("not audio", im["error"])

    def test_waiting_count_and_stop(self):
        self.gate = threading.Event()
        self.st.import_audio(self.slug, b"clips:5", "long.m4a")
        self.st.import_audio(self.slug, b"clips:2", "next.m4a")
        self.st.import_audio(self.slug, b"clips:2", "last.m4a")
        end = time.time() + 5
        while self.state()["state"] != "transcribing" and time.time() < end:
            time.sleep(0.01)
        self.assertEqual(self.state()["queued"], 2)
        with self.assertRaises(studio.StudioError) as e:        # its files are in use
            self.st.delete(self.slug)
        self.assertEqual(e.exception.status, 409)
        self.st.cancel_import(self.slug)
        self.gate.set()
        self.wait_idle()
        im = self.state()
        self.assertEqual(im["state"], "done")
        self.assertIn("Stopped", im["message"])
        self.assertLessEqual(im["added"], 2)                     # the clip in hand, at most one more
        self.assertEqual([f["file"] for f in im["files"]], ["long.m4a", "next.m4a", "last.m4a"])
        self.assertEqual(im["files"][1]["error"], "Stopped before it started")
        self.assertEqual(list((self.voices / self.slug / "imports").iterdir()), [])

    def test_no_recogniser_stops_the_rest(self):
        ready = threading.Event()

        class Broken:
            def __init__(self, device):
                ready.wait(5)                     # until all three are queued
                raise OSError("no model files")
        studio._Transcriber = Broken
        other = self.st.create("Wren two", "en")["slug"]
        self.st.import_audio(self.slug, b"clips:2", "one.m4a")
        self.st.import_audio(self.slug, b"clips:2", "two.m4a")
        self.st.import_audio(other, b"clips:2", "three.m4a")
        ready.set()
        self.wait_idle()
        im = self.state()
        self.assertEqual(im["state"], "failed")
        self.assertEqual([f["file"] for f in im["files"]], ["one.m4a", "two.m4a"])
        self.assertIn("could not be loaded: no model files", im["files"][0]["error"])
        self.assertEqual(im["files"][1]["error"], "Not imported: the speech recogniser could not be loaded")
        theirs = self.st.get(other)["import"]
        self.assertEqual(theirs["state"], "failed")
        self.assertEqual(theirs["files"][0]["error"], "Not imported: the speech recogniser could not be loaded")

    def test_no_training_while_importing(self):
        self.gate = threading.Event()
        self.st.import_audio(self.slug, b"clips:3", "memo.m4a")
        (self.st.voices_dir / ".trainer.json").write_text(json.dumps({"updated": time.time(), "needs": {"seconds": 100, "clip_seconds": 11.5}}))
        with self.assertRaises(studio.StudioError) as e:
            self.st.train(self.slug)
        self.assertEqual(e.exception.status, 409)
        self.assertIn("still being imported", str(e.exception))
        self.gate.set()

    def test_a_new_batch_starts_over(self):
        self.st.import_audio(self.slug, b"clips:1", "one.m4a")
        self.wait_idle()
        self.st.import_audio(self.slug, b"clips:2", "two.m4a")
        self.wait_idle()
        im = self.state()
        self.assertEqual([f["file"] for f in im["files"]], ["two.m4a"])
        self.assertEqual(im["added"], 2)

    def test_uploads_left_from_before_a_restart_are_dropped(self):
        folder = self.voices / self.slug / "imports"
        folder.mkdir(exist_ok=True)
        (folder / "123-0001.m4a").write_bytes(b"clips:2")
        studio.Studio(self.voices, FakeEngines(), ["en"])
        self.assertEqual(list(folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
