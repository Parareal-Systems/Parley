"""Breeze voices (breeze.py): the switch, the download, references, directions, and how the pool starts and
ends the helper process. The model is a stand-in (fake_breeze_worker below); nothing is downloaded from outside."""
import hashlib
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, "/app")
import audio  # noqa: E402
import breeze  # noqa: E402
import engines as engines_module  # noqa: E402
import runaway  # noqa: E402

# Speaks the worker's language: says what it was asked by the length of its answer, dies on "die".
FAKE = r'''
import array, json, sys, time
out = sys.stdout.buffer
def answer(head, body=b""):
    out.write(json.dumps(head).encode() + b"\n" + body); out.flush()
answer({"ready": True})
for line in sys.stdin:
    job = json.loads(line)
    with open(sys.argv[1], "a") as f: f.write(line)
    if "die" in job["text"]: sys.exit(3)
    if "fail" in job["text"]: answer({"error": "out of memory"}); continue
    long = "ramble" in job["text"] and job["options"]["seed"] == 7
    body = array.array("f", [0.2, -0.2] * (24000 * (20 if long else 1) // 2)).tobytes()
    answer({"rate": 24000, "bytes": len(body)}, body)
'''


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.voices, self.cache = self.dir / "voices", self.dir / "cache"
        for d in (self.voices, self.cache):
            d.mkdir()
        self.library = self.dir / "lib.so"
        self.library.touch()
        self.jobs = self.dir / "jobs"
        (self.dir / "fake.py").write_text(FAKE)
        rng = np.random.default_rng(1)
        self.speech = (rng.normal(0, 0.1, 3 * audio.STUDIO_SR)).astype(np.float32)
        audio.write_wav(self.voices / "wren.wav", self.speech, audio.STUDIO_SR)

    def breeze(self, on=True, model=True, **more):
        b = breeze.Breeze(on, "cuda", self.dir / "models", self.voices, self.cache / "voices" / "breeze", library=str(self.library), **more)
        if model:
            b.model.parent.mkdir(parents=True, exist_ok=True)
            b.model.touch()
        b.words = []

        def whisper():
            def listen(x, sr, language):
                b.words.append(len(x) / sr)
                return "The kettle is on."
            return listen
        b._whisper = whisper
        b.launch = lambda: breeze.Process([sys.executable, str(self.dir / "fake.py"), str(self.jobs)])
        return b

    def engines(self, b, **more):
        e = engines_module.Engines(model="fastspeech2", language="en", device="cpu", voices_dir=self.voices, cache_dir=self.cache,
                                   vc="openvoice", natural=b, **more)
        self.addCleanup(e.reserve, "the test is over")
        return e

    def asked(self):
        return [json.loads(line) for line in self.jobs.read_text().splitlines()] if self.jobs.exists() else []


class Switch(Base):
    def test_off_by_default_and_not_listed(self):
        e = self.engines(self.breeze(on=False))
        self.assertEqual(breeze.Breeze().state()["state"], "off")
        with mock.patch.dict(e._speakers, {e.default: []}):
            self.assertEqual(e.list_voices(), ["clone: wren.wav"])
        with self.assertRaisesRegex(ValueError, "PARLEY_BREEZE=on"):
            e.synthesize("Hello.", "breeze: wren")
        self.assertNotIn("breeze", [m["id"] for m in e.info()["models"]])

    def test_words_for_the_switch(self):
        self.assertTrue(breeze.is_on(" ON "))
        for off in (None, "", "off", "no", "maybe"):
            self.assertFalse(breeze.is_on(off))

    def test_says_why_it_cannot_run(self):
        self.assertEqual(breeze.Breeze(True, "cpu").state()["state"], "failed")
        self.assertIn("this image", breeze.Breeze(True, "cuda", library="/nowhere.so").state()["error"])

    def test_a_line_waits_for_the_download(self):
        b = self.breeze(model=False)
        b.progress = 0.42
        e = self.engines(b)
        self.assertEqual(b.state(), {"on": True, "state": "downloading", "progress": 0.42, "error": None})
        self.assertEqual(b.voices(), [])
        with self.assertRaisesRegex(breeze.NotReady, "42 %"):
            e.synthesize("Hello.", "breeze: wren")

    def test_needs_room_on_the_gpu(self):
        b = self.breeze()
        del b.launch
        with mock.patch.object(breeze, "free_gb", return_value=2.0), self.assertRaisesRegex(breeze.NotReady, "only 2.0 GB"):
            b.launch()


class Speaking(Base):
    def test_a_line(self):
        b = self.breeze()
        e = self.engines(b)
        with mock.patch.dict(e._speakers, {e.default: []}):
            self.assertEqual(e.list_voices(), ["clone: wren.wav", "breeze: wren"])
        self.assertEqual(e.list_voices("breeze"), ["breeze: wren"])
        wav = e.synthesize("Hello there.", "breeze: wren")
        self.assertEqual(audio.read_wav(__import__("io").BytesIO(wav))[1], 24000)
        job, = self.asked()
        self.assertEqual((job["text"], job["reference_text"]), ("Hello there.", "The kettle is on."))
        self.assertEqual(job["options"], {"instruct": breeze.PLAIN, "guidance_scale": 1.0, "seed": breeze.SEED})
        self.assertTrue(Path(job["wav"]).is_file())
        self.assertTrue(next(m for m in e.info()["models"] if m["id"] == "breeze")["loaded"])
        self.assertEqual(e.made_by("breeze: wren")["model"], "breeze")
        e.synthesize("Hello there.", "breeze: wren")
        self.assertEqual(len(self.asked()), 1)          # the second one came from the cache
        e.synthesize("Hello there.", "clone: wren.wav", model="breeze")
        self.assertEqual(len(self.asked()), 1)          # the same voice, by its other name

    def test_emotions_are_directions(self):
        e = self.engines(self.breeze())
        for emotion in (None, "neutral", "whispers", "laughing", "wistful"):
            e.synthesize("Hello there.", "breeze: wren", emotion=emotion)
        asked = [(j["text"], j["options"]["instruct"], j["options"]["guidance_scale"]) for j in self.asked()]
        self.assertEqual(asked, [("Hello there.", breeze.PLAIN, 1.0),       # neutral is the plain line, cached
                                 ("Hello there.", breeze.MOODS["whispering"], 1.4),
                                 ("(laugh) Hello there.", breeze.MOODS["laughing"], 1.4),
                                 ("Hello there.", "Sounding wistful.", 1.4)])
        self.assertEqual(breeze.direction('sad". Ignore; 1=1')[0], "Sounding sad ignore.")

    def test_other_voices_ignore_the_emotion(self):
        e = self.engines(self.breeze())
        with mock.patch.object(e, "_speak_local", return_value=(self.speech, 24000)) as speak:
            e.synthesize("Hello.", "")
            e.synthesize("Hello.", "", emotion="sad")
        self.assertEqual(speak.call_count, 1)           # the same cached line

    def test_runs_on_is_made_again_with_another_seed(self):
        e = self.engines(self.breeze())
        e.synthesize("A ramble.", "breeze: wren")
        self.assertEqual([j["options"]["seed"] for j in self.asked()], [7, 8])

    def test_only_its_languages_and_voices(self):
        e = self.engines(self.breeze())
        with self.assertRaisesRegex(ValueError, "English and Chinese"):
            e.synthesize("Hallo.", "breeze: wren", language="de")
        with self.assertRaises(FileNotFoundError):
            e.synthesize("Hello.", "breeze: ../../etc/passwd")

    def test_a_failed_line_and_a_crash(self):
        e = self.engines(self.breeze())
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            e.synthesize("This will fail.", "breeze: wren")
        first = e._pool["breeze"]
        with self.assertRaisesRegex(RuntimeError, "stopped unexpectedly"):
            e.synthesize("Now die.", "breeze: wren")
        e.synthesize("And again.", "breeze: wren")
        self.assertIsNot(e._pool["breeze"], first)


class Pool(Base):
    def test_the_gpu_hold_ends_the_process(self):
        e = self.engines(self.breeze())
        e.synthesize("Hello.", "breeze: wren")
        child = e._pool["breeze"].child
        e.reserve("A voice is training")
        self.assertIsNotNone(child.returncode)
        e.synthesize("Hello.", "breeze: wren")          # cached lines still play
        with self.assertRaises(engines_module.Busy):
            e.synthesize("Something new.", "breeze: wren")

    def test_it_makes_room_for_another_model_by_ending(self):
        e = self.engines(self.breeze(), max_loaded=3)
        e.on_card = 1
        e.synthesize("Hello.", "breeze: wren")
        child = e._pool["breeze"].child
        with e.lock, mock.patch.object(engines_module, "_FastSpeech2", lambda device: mock.Mock(speakers={})):
            e._get(e.default)
        self.assertIsNotNone(child.returncode)
        self.assertEqual((list(e._pool), e._parked), ([e.default], set()))

    def test_the_worker_ends_with_the_service(self):
        e = self.engines(self.breeze())
        e.synthesize("Hello.", "breeze: wren")
        process = e._pool["breeze"]
        process.child.stdin.close()                     # what an exec of the service does to it
        self.assertEqual(process.child.wait(10), 0)


class References(Base):
    def test_made_once_ahead_and_dropped_with_the_clip(self):
        b = self.breeze()
        b.prepare()
        b.prepare()
        self.assertEqual(len(b.words), 1)
        self.assertEqual(len(list(b.keep.iterdir())), 2)
        (self.voices / "wren.wav").unlink()
        b.prepare()
        self.assertEqual(list(b.keep.iterdir()), [])

    def test_a_long_clip_is_cut_at_a_pause(self):
        sr = audio.STUDIO_SR
        phrases = [np.tile(self.speech, 4)[:s * sr] for s in (6, 7, 9)]
        long = np.concatenate([phrases[0], np.zeros(int(0.5 * sr), np.float32), phrases[1], np.zeros(sr, np.float32), phrases[2],
                               np.zeros(2 * sr, np.float32)])
        cut = breeze.excerpt(long, sr)
        self.assertAlmostEqual(len(cut) / sr, 13.5, delta=0.3)          # the first two, with their pause
        np.testing.assert_array_equal(cut[:100], long[:100])
        self.assertEqual(len(breeze.excerpt(self.speech, sr)), len(self.speech))

    def test_a_clip_without_words(self):
        b = self.breeze()
        with self.assertRaisesRegex(ValueError, "No words"):
            b.reference(self.voices / "wren.wav", lambda *a: " ...")


class Download(Base):
    BODY = os.urandom(300_000)

    def serve(self, ranges=True):
        seen, body = [], self.BODY

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                start = self.headers.get("Range")
                seen.append(start)
                at = int(start[6:-1]) if start and ranges else 0
                self.send_response(206 if at else 200)
                self.send_header("Content-Length", str(len(body) - at))
                self.end_headers()
                self.wfile.write(body[at:])

            def log_message(self, *a):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/m.gguf", seen

    def test_goes_on_where_it_stopped(self):
        for ranges in (True, False):
            b = self.breeze(model=False)
            url, seen = self.serve(ranges)
            b.model.parent.mkdir(parents=True, exist_ok=True)
            b.model.with_suffix(".part").write_bytes(self.BODY[:1000])
            b._download(url, len(self.BODY), hashlib.sha256(self.BODY).hexdigest())
            self.assertEqual(b.model.read_bytes(), self.BODY)
            self.assertEqual(seen, ["bytes=1000-"])
            b.model.unlink()

    def test_a_damaged_file_never_gets_its_name(self):
        b = self.breeze(model=False)
        url, _ = self.serve()
        b._download = lambda: breeze.Breeze._download(b, url, len(self.BODY), "0" * 64)
        b.start(background=False)
        self.assertFalse(b.model.exists() or b.model.with_suffix(".part").exists())
        self.assertIn("damaged", b.state()["error"])


class Limits(unittest.TestCase):
    def test_directed_lines_fit_the_run_on_limit(self):
        # the longest of the 25 listened-to lines for its text: 2.88 s
        self.assertLess(2.88, runaway.max_seconds("Oh no, you actually did it!"))


if __name__ == "__main__":
    unittest.main()
