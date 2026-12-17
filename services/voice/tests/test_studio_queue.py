"""The Voice Studio's side of training: it queues a job for the trainer and reads its progress
through files in the voices folder (the ParleyTrainer project is the other side).

Needs numpy (the studio imports it), so run it in the image:
    docker run --rm --network none -v "$PWD/services/voice/tests:/tests:ro" --entrypoint python \
        parley-voice -m unittest discover -s /tests
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")

try:
    import studio  # noqa: E402
except ImportError as e:      # numpy missing: on a bare host
    studio = None
    MISSING = str(e)


class FakeEngines:
    device = "cuda"

    def __init__(self):
        self.forgotten = []

    def forget(self, key):
        self.forgotten.append(key)


# What the trainer's heartbeat says a training needs (NEEDS in its worker.py)
NEEDS = {"gpu_gb": 9.6, "gpu_full_gb": 12.0, "seconds": 100, "clip_seconds": 11.5}


@unittest.skipIf(studio is None, "needs numpy (run in the parley-voice image)")
class TrainingQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.voices = Path(self.tmp.name)
        self.beat()

    def tearDown(self):
        self.tmp.cleanup()

    def project(self, slug, seconds=150.0, state=None):
        d = self.voices / slug
        (d / "segments").mkdir(parents=True)
        segments = {str(i): {"duration": 10.0, "issues": [], "text": f"line {i}"} for i in range(int(seconds // 10))}
        (d / "project.json").write_text(json.dumps({"name": slug, "language": "de", "segments": segments}))
        (d / "script.txt").write_text("".join(f"line {i}\n" for i in range(max(1, len(segments)))))
        for i in segments:
            (d / "segments" / f"{int(i):04d}.wav").write_bytes(b"")
        if state:
            (d / "train.json").write_text(json.dumps(state))
        return d

    def make(self):
        st = studio.Studio(self.voices, FakeEngines(), ["en", "de"])
        st.build = lambda slug: {"voice": f"clone: {slug}.wav"}     # compiling needs real takes
        return st

    def beat(self, job=None, age=0.0, **fields):
        (self.voices / ".trainer.json").write_text(json.dumps(
            {"updated": time.time() - age, "job": job, "hold": None, "needs": NEEDS, **fields}))

    def test_train_queues_a_request(self):
        d = self.project("v")
        st = self.make()
        out = st.train("v", epochs=6)
        request = json.loads((d / "train.request").read_text())
        self.assertEqual((request["epochs"], request["language"]), (6, "de"))
        self.assertEqual(json.loads((d / "train.json").read_text())["state"], "queued")
        self.assertTrue(out["running"])
        self.assertEqual(out["state"], "queued")
        self.assertEqual(out["message"], "Waiting for the trainer…")
        self.beat(age=60)                                           # it went away meanwhile: the job waits
        self.assertIn("isn't running", st.training_status("v")["message"])
        self.assertTrue(st.training_status("v")["running"])

    def test_no_trainer_means_no_training(self):
        d = self.project("v")
        st = self.make()
        self.beat(job="v")
        self.assertEqual(st.trainer(), {"running": True, "job": "v", "needs": NEEDS})
        self.assertEqual(st.get("v")["limits"]["train_seconds"], 100)
        gone = {"running": False, "job": None, "needs": None}
        for why, heartbeat in (("stale", lambda: self.beat(age=60)),
                               ("from before it said what it needs", lambda: self.beat(needs=None)),
                               ("damaged", lambda: (self.voices / ".trainer.json").write_text("{")),
                               ("none", (self.voices / ".trainer.json").unlink)):
            with self.subTest(why):
                heartbeat()
                self.assertEqual(st.trainer(), gone)
                self.assertIsNone(st.get("v")["limits"]["train_seconds"])
                with self.assertRaises(studio.StudioError) as e:
                    st.train("v")
                self.assertEqual(e.exception.status, 409)
                self.assertFalse((d / "train.request").exists())

    def test_a_long_take_is_only_a_problem_for_a_training(self):
        d = self.project("v")
        project = json.loads((d / "project.json").read_text())
        project["segments"]["0"].update(duration=12.0, issues=["quiet"])
        project["segments"]["1"].update(duration=13.0, issues=["long"])      # stored by an older version
        (d / "project.json").write_text(json.dumps(project))
        st = self.make()
        issues = lambda: [line["take"]["issues"] for line in st.get("v")["script"][:3]]
        self.assertEqual((issues(), st.get("v")["flagged"]), ([["quiet", "long"], ["long"], []], 2))
        self.beat(age=60)
        self.assertEqual((issues(), st.get("v")["flagged"]), ([["quiet"], [], []], 1))

    def test_a_finished_training_can_be_saved_without_the_trainer(self):
        d = self.project("v")
        (d / "trial").mkdir()
        (d / "trial" / "model.pth").write_bytes(b"x")
        self.beat(age=60)
        out = self.make().save_trial("v")
        self.assertTrue(out["trained"])
        self.assertTrue((d / "model" / "model.pth").is_file())

    def test_the_trainer_asks_for_the_gpu(self):
        st = self.make()
        self.assertIsNone(st.gpu_wanted())
        self.beat(job="v", hold="The voice 'v' is training")
        self.assertEqual(st.gpu_wanted(), "The voice 'v' is training")
        self.beat(job="v", hold="The voice 'v' is training", age=60)        # it died
        self.assertIsNone(st.gpu_wanted())

    def test_one_voice_at_a_time(self):
        self.project("a")
        self.project("b")
        st = self.make()
        st.train("a")
        with self.assertRaises(studio.StudioError) as e:
            st.train("b")
        self.assertIn("'a' is training", str(e.exception))

    def test_too_little_audio_is_refused(self):
        self.project("v", seconds=40)
        with self.assertRaises(studio.StudioError) as e:
            self.make().train("v")
        self.assertIn("at least", str(e.exception))

    def test_cancel_before_the_trainer_claims_it(self):
        d = self.project("v")
        st = self.make()
        st.train("v")
        st.cancel_training("v")
        self.assertFalse((d / "train.request").exists())
        state = json.loads((d / "train.json").read_text())
        self.assertEqual(state["state"], "cancelled")
        self.assertFalse(st.training_status("v")["running"])

    def test_cancel_a_claimed_job_asks_the_trainer(self):
        d = self.project("v")
        st = self.make()
        st.train("v")
        os.rename(d / "train.request", d / "train.claimed")          # what the trainer does
        st.cancel_training("v")
        self.assertTrue((d / "train.cancel").exists())
        self.assertTrue(st.training_status("v")["running"])           # until the trainer stops it

    def test_cancel_with_nothing_running(self):
        self.project("v")
        with self.assertRaises(studio.StudioError):
            self.make().cancel_training("v")

    def test_files_are_safe_while_training(self):
        d = self.project("v")
        st = self.make()
        st.train("v")
        os.rename(d / "train.request", d / "train.claimed")
        with self.assertRaises(studio.StudioError) as e:
            st.delete("v")
        self.assertIn("cancel the training first", str(e.exception))

    def test_restart_leaves_the_trainers_jobs_alone(self):
        claimed = self.project("busy", state={"state": "training"})
        (claimed / "train.claimed").write_text("{}")
        queued = self.project("queued", state={"state": "queued"})
        (queued / "train.request").write_text("{}")
        old = self.project("old", state={"state": "training"})        # neither queued nor claimed
        self.make()
        self.assertEqual(json.loads((claimed / "train.json").read_text())["state"], "training")
        self.assertEqual(json.loads((queued / "train.json").read_text())["state"], "queued")
        state = json.loads((old / "train.json").read_text())
        self.assertEqual(state["state"], "failed")
        self.assertIn("restarted", state["error"])


if __name__ == "__main__":
    unittest.main()
