"""ParleyServer.sh on a new copy: the offers to download the default chat model and Breeze voices. Docker and curl are
stand-ins, so nothing is downloaded or started. Needs the repo, so it runs on the host."""
import hashlib
import os
import pty
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "ParleyServer.sh"
MODEL = "gemma-4-12B-it-Q4_K_M.gguf"
CONTENT = b"a stand-in for the model"


@unittest.skipUnless(SCRIPT.is_file(), "needs the repo")
class FirstStart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.models = self.dir / "models"
        (self.dir / "bin").mkdir()
        (self.dir / "published").write_bytes(CONTENT)
        text = SCRIPT.read_text()
        for name, value in (("MODEL_BYTES", len(CONTENT)), ("MODEL_SHA256", hashlib.sha256(CONTENT).hexdigest())):
            text, n = re.subn(rf"^{name}=.*$", f"{name}={value}", text, flags=re.M)
            self.assertEqual(n, 1)
        (self.dir / "ParleyServer.sh").write_text(text)
        self.env = self.dir / ".env"
        self.env.write_text("PARLEY_TTS=on\nPARLEY_BREEZE=off\nPARLEY_STT=whisper\n")
        self.tool("uname", "echo x86_64")
        # The script has its model once it starts to build: the stand-in stops it there
        self.tool("docker", 'case "$*" in "compose build"*) echo BUILDING; exit 7 ;; esac')
        # Like curl -C -: adds what the file doesn't have yet
        self.tool("curl", 'echo "$*" >> curl.log\n'
                          'while [ "$1" != -o ]; do shift; done\n'
                          'have=0; [ ! -f "$2" ] || have=$(wc -c < "$2")\n'
                          'tail -c +$((have + 1)) published >> "$2"')

    def tool(self, name, body):
        path = self.dir / "bin" / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)

    def start(self, answer=None, *options):
        """Runs the script, at a terminal if there is an answer to type (one per line). Returns (exit code, output)."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("PARLEY_")}
        env["PATH"] = f"{self.dir / 'bin'}:{env['PATH']}"
        ours, its = pty.openpty()
        try:
            if answer is not None:
                os.write(ours, answer.encode() + b"\n")
            run = subprocess.run(["bash", str(self.dir / "ParleyServer.sh"), *options], env=env, text=True, timeout=30,
                                 stdin=subprocess.DEVNULL if answer is None else its,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        finally:
            os.close(ours)
            os.close(its)
        return run.returncode, run.stdout

    def files(self):
        return sorted(p.name for p in self.models.iterdir())

    def asked_curl(self):
        log = self.dir / "curl.log"
        return log.read_text() if log.exists() else ""

    def test_yes_downloads_it_and_goes_on(self):
        code, out = self.start("y")
        self.assertEqual((code, self.files()), (7, [MODEL]), out)
        self.assertIn("BUILDING", out)
        self.assertEqual((self.models / MODEL).read_bytes(), CONTENT)
        self.assertRegex(self.asked_curl(), rf"https://huggingface\.co/\S+/resolve/[0-9a-f]{{40}}/{re.escape(MODEL)}")

    def test_no_says_how_to_add_one(self):
        for answer in ("n", ""):
            code, out = self.start(answer)
            self.assertEqual((code, self.files(), self.asked_curl()), (1, [], ""), out)
            self.assertIn("To add one yourself", out)

    def test_without_a_terminal_it_does_not_ask(self):
        code, out = self.start()
        self.assertEqual((code, self.asked_curl()), (1, ""), out)
        self.assertNotIn("Download it now?", out)
        self.assertIn("To add one yourself", out)

    def test_a_download_that_was_cut_off_goes_on(self):
        self.models.mkdir()
        (self.models / (MODEL + ".part")).write_bytes(CONTENT[:9])
        code, out = self.start("yes")
        self.assertEqual((code, self.files()), (7, [MODEL]), out)
        self.assertEqual((self.models / MODEL).read_bytes(), CONTENT)

    def test_a_failed_download_keeps_what_it_has(self):
        self.tool("curl", f'printf half > models/{MODEL}.part; exit 18')
        code, out = self.start("y")
        self.assertEqual((code, self.files()), (1, [MODEL + ".part"]), out)
        self.assertIn("go on where it left off", out)

    def test_a_wrong_file_is_deleted(self):
        (self.dir / "published").write_bytes(b"x" * len(CONTENT))
        code, out = self.start("y")
        self.assertEqual((code, self.files()), (1, []), out)
        self.assertIn("SHA-256", out)

    def test_a_full_disk_is_said_first(self):
        self.tool("df", 'printf "head\\nfake 1 1 0 100%% /\\n"')
        code, out = self.start("y")
        self.assertEqual((code, self.files(), self.asked_curl()), (1, [], ""), out)
        self.assertIn("Not enough room", out)

    # ---- Breeze voices: asked about while .env doesn't say

    def breeze(self, line="PARLEY_BREEZE="):
        self.env.write_text(f"PARLEY_TTS=on\n{line}\nPARLEY_STT=whisper\n")
        self.models.mkdir()
        (self.models / MODEL).write_bytes(CONTENT)

    def test_breeze_is_asked_about_once(self):
        for answer, word in (("y", "on"), ("no", "off")):
            with self.subTest(answer=answer):
                self.env.write_text("PARLEY_TTS=on\nPARLEY_BREEZE=\nPARLEY_STT=whisper\n")
                self.models.mkdir(exist_ok=True)
                (self.models / MODEL).write_bytes(CONTENT)
                code, out = self.start(answer)
                self.assertEqual(code, 7, out)
                self.assertIn("non-commercial", out)
                self.assertEqual(self.env.read_text(), f"PARLEY_TTS=on\nPARLEY_BREEZE={word}\nPARLEY_STT=whisper\n")
                self.assertNotIn("Breeze", self.start("y")[1])

    def test_breeze_is_asked_about_before_the_model_is_fetched(self):
        self.env.write_text("PARLEY_BREEZE=\n")
        self.tool("curl", "cp .env env.then; cp published models/%s.part" % MODEL)
        code, out = self.start("y\ny")
        self.assertEqual((code, self.files()), (7, [MODEL]), out)
        self.assertEqual((self.dir / "env.then").read_text(), "PARLEY_BREEZE=on\n")
        self.assertEqual(out.count("Breeze voices sound"), 1, out)

    def test_an_env_without_the_line_gets_one(self):
        self.breeze("# nothing about it")
        self.start("y")
        self.assertTrue(self.env.read_text().endswith("PARLEY_STT=whisper\n\nPARLEY_BREEZE=on\n"))

    def test_no_answer_is_asked_again(self):
        self.breeze()
        before = self.env.read_text()
        for _ in range(2):
            code, out = self.start("")
            self.assertEqual((code, self.env.read_text()), (7, before), out)
            self.assertIn("Breeze voices sound", out)

    def test_breeze_is_not_asked_about_where_it_makes_no_sense(self):
        self.breeze()
        for options in (["--cpu"], ["--no-voice"]):
            self.assertNotIn("Breeze", self.start("y", *options)[1])
        self.assertNotIn("Breeze", self.start()[1])                       # nobody there to answer
        changed = self.dir / "data/overrides/voice/overrides.env"         # the Settings page has said
        changed.write_text("BREEZE='off'\n")
        self.assertNotIn("Breeze", self.start("y")[1])
        changed.unlink()
        self.tool("uname", "echo aarch64")
        self.assertNotIn("Breeze", self.start("y")[1])


if __name__ == "__main__":
    unittest.main()
