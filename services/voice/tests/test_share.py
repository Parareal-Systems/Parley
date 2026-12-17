"""Trained voices copied from another Parley (share.py, Studio.install_model): what the source lists and
serves, and a follower against a stand-in source on loopback. Nothing leaves the machine."""
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")
import share  # noqa: E402

try:
    import studio  # noqa: E402
except ImportError:         # numpy missing: on a bare host
    studio = None

KEY = "a-key-for-tests"


class FakeEngines:
    device = "cpu"

    def __init__(self):
        self.forgotten = []

    def forget(self, key):
        self.forgotten.append(key)


def save(voices, name, saved, weights=b"weights"):
    """A saved voice, as Studio.save_trial leaves it."""
    model = Path(voices) / name / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "model.pth").write_bytes(weights)
    (model / "config.json").write_text("{}")
    (model / "voice.json").write_text(json.dumps({"saved": saved}))
    return model


def serve(test, handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return server


class Source(http.server.BaseHTTPRequestHandler):
    """The two routes of voice_server.py, from share.py, over a folder."""
    voices = None
    key = KEY
    asked = []
    short = False       # send one byte less than the list says

    def log_message(self, *a):
        pass

    def do_GET(self):
        Source.asked.append(self.path)
        allowed = share.allowed(self.key, self.headers.get(share.HEADER))
        if not allowed:
            return self._send(404 if allowed is None else 403, b"no")
        parts = [unquote(p) for p in urlsplit(self.path).path.split("/")[4:]]
        if not parts:
            return self._send(200, json.dumps(share.listing(self.voices)).encode())
        path = share.file_path(self.voices, *parts) if len(parts) == 2 else None
        if path is None:
            return self._send(404, b"no")
        data = path.read_bytes()
        self._send(200, data[:-1] if Source.short and parts[1] == "model.pth" else data, length=len(data))

    def _send(self, code, body, length=None):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        self.wfile.write(body)


class TheSource(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_off_without_a_key_and_closed_without_the_right_one(self):
        self.assertIsNone(share.allowed("", KEY))
        self.assertFalse(share.allowed(KEY, None))
        self.assertFalse(share.allowed(KEY, KEY + "x"))
        self.assertTrue(share.allowed(KEY, KEY))

    def test_lists_saved_voices_only(self):
        save(self.dir, "Wren", "2026-12-17T10:00:00Z")
        (self.dir / "Wren" / "model" / share.MARK).write_text("{}")         # what a follower notes is its own
        (self.dir / "Unsaved" / "trial").mkdir(parents=True)                  # a training result nobody saved
        (self.dir / "Unsaved" / "trial" / "model.pth").write_bytes(b"x")
        (self.dir / "Wren.wav").write_bytes(b"RIFF")                          # a compiled clip
        meta = len(json.dumps({"saved": "2026-12-17T10:00:00Z"}))
        self.assertEqual(share.listing(self.dir), {"voices": [
            {"name": "Wren", "saved": "2026-12-17T10:00:00Z", "files": {"config.json": 2, "model.pth": 7, "voice.json": meta}}]})

    def test_only_files_of_a_saved_model(self):
        save(self.dir, "Wren", "s")
        (self.dir / "Wren" / "project.json").write_text("{}")
        self.assertEqual(share.file_path(self.dir, "Wren", "model.pth"), self.dir / "Wren" / "model" / "model.pth")
        for name, file in (("Wren", "../project.json"), ("..", "model.pth"), ("Wren", share.MARK), ("Wren", "gone.pth"),
                           ("Nobody", "model.pth"), ("Wren", "")):
            self.assertIsNone(share.file_path(self.dir, name, file), (name, file))


@unittest.skipIf(studio is None, "needs numpy (run in the parley-voice image)")
class AFollower(unittest.TestCase):
    def setUp(self):
        self.there = Path(tempfile.mkdtemp())
        self.here = Path(tempfile.mkdtemp())
        Source.voices, Source.key, Source.asked, Source.short = self.there, KEY, [], False
        self.server = serve(self, Source)
        self.engines = FakeEngines()
        self.studio = studio.Studio(self.here, self.engines, ["en"])
        self.said = []
        self.follower = self.follow()

    def follow(self, url=None, key=KEY):
        url = url or f"http://127.0.0.1:{self.server.server_address[1]}"
        return share.Follower(url, key, self.here, self.studio.install_model, log=self.said.append, timeout=5)

    def model(self, name="Wren"):
        return self.here / name / "model"

    def test_copies_a_saved_voice_once(self):
        save(self.there, "Wren", "s1")
        self.assertEqual(self.follower.step(), ["Wren"])
        self.assertEqual((self.model() / "model.pth").read_bytes(), b"weights")
        self.assertFalse((self.here / "Wren" / share.INCOMING).exists())
        self.assertEqual(self.follower.state()["copied"], 1)
        self.assertIn("copied 'Wren'", self.said[-1])
        Source.asked.clear()
        self.assertEqual(self.follower.step(), [])
        self.assertEqual(Source.asked, ["/api/studio/shared"])         # only the list

    def test_saved_again_replaces_it_and_unloads_the_old_one(self):
        save(self.there, "Wren", "s1")
        self.follower.step()
        save(self.there, "Wren", "s2", weights=b"better weights")
        self.assertEqual(self.follower.step(), ["Wren"])
        self.assertEqual((self.model() / "model.pth").read_bytes(), b"better weights")
        self.assertIn("trained:Wren", self.engines.forgotten)
        self.assertFalse((self.here / "Wren" / "model.old").exists())

    def test_a_voice_deleted_there_stays_here(self):
        save(self.there, "Wren", "s1")
        self.follower.step()
        import shutil
        shutil.rmtree(self.there / "Wren")
        self.assertEqual(self.follower.step(), [])
        self.assertTrue((self.model() / "model.pth").is_file())

    def test_a_voice_copied_some_other_way_is_not_fetched_again(self):
        save(self.there, "Wren", "s1")
        save(self.here, "Wren", "s1")
        self.assertEqual(self.follower.step(), [])
        self.assertTrue((self.model() / share.MARK).is_file())
        self.assertEqual(Source.asked, ["/api/studio/shared"])

    def test_the_wrong_key_copies_nothing_and_is_said_once(self):
        Source.key = "another key"
        save(self.there, "Wren", "s1")
        self.assertEqual(self.follower.step(), [])
        self.follower.step()
        self.assertEqual(self.follower.state()["error"], "HTTP 403: the sharing keys differ")
        self.assertEqual(len(self.said), 1)
        self.assertNotIn(KEY, self.said[0])
        self.assertFalse((self.here / "Wren").exists())

    def test_sharing_off_there(self):
        Source.key = ""
        self.assertEqual(self.follower.step(), [])
        self.assertEqual(self.follower.state()["error"], "HTTP 404: sharing is off there (no key set)")

    def test_an_incomplete_file_is_never_put_in_place(self):
        save(self.there, "Wren", "s1")
        Source.short = True
        self.assertEqual(self.follower.step(), [])
        self.assertFalse(self.model().exists())
        self.assertFalse((self.here / "Wren" / share.INCOMING).exists())
        self.assertIn("not copied", self.said[-1])
        Source.short = False
        self.assertEqual(self.follower.step(), ["Wren"])

    def test_names_that_could_leave_the_folder_are_ignored(self):
        class Liar(Source):
            def do_GET(self):
                body = json.dumps({"voices": [{"name": "../out", "saved": "", "files": {"model.pth": 1}},
                                              {"name": "Wren", "saved": "", "files": {"../../x": 1, "model.pth": 1}}]}).encode()
                self._send(200, body)
        liar = serve(self, Liar)
        self.assertEqual(self.follow(f"http://127.0.0.1:{liar.server_address[1]}").step(), [])
        self.assertEqual(list(self.here.iterdir()), [])

    def test_the_key_never_follows_a_redirect(self):
        heard = []

        class Elsewhere(Source):
            def do_GET(self):
                heard.append(self.headers.get(share.HEADER))
                self._send(200, b'{"voices": []}')
        elsewhere = serve(self, Elsewhere)

        class Mover(Source):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{elsewhere.server_address[1]}/api/studio/shared")
                self.send_header("Content-Length", "0")
                self.end_headers()
        mover = serve(self, Mover)
        follower = self.follow(f"http://127.0.0.1:{mover.server_address[1]}")
        follower.step()
        self.assertEqual(heard, [])
        self.assertEqual(follower.state()["error"], "HTTP 302")

    def test_a_copy_cut_off_by_a_restart_is_cleared(self):
        (self.here / "Wren" / share.INCOMING).mkdir(parents=True)
        self.follow()
        self.assertFalse((self.here / "Wren" / share.INCOMING).exists())

    def test_waits_while_an_import_runs_into_that_voice(self):
        save(self.there, "Wren", "s1")
        self.studio._importing = "Wren"
        self.assertEqual(self.follower.step(), [])
        self.assertFalse(self.model().exists())
        self.studio._importing = None
        self.assertEqual(self.follower.step(), ["Wren"])


if __name__ == "__main__":
    unittest.main()
