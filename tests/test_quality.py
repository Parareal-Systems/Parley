"""The quality tiers: the voice service (machine.py) and the chat model's script (llm.sh) must read a
machine the same way. Needs the repo, so it runs on the host (skipped in the image)."""
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "charts" / "parley" / "files" / "llm.sh"
SERVER = REPO / "services" / "voice" / "server"


@unittest.skipUnless(SCRIPT.is_file() and SERVER.is_dir(), "needs the repo")
class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.append(str(SERVER))
        import machine
        cls.machine = machine

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "bin").mkdir()
        (self.dir / "changes").mkdir()
        self.tool("server", 'echo "ARGS $*"; [ -z "${STAY:-}" ] || exec sleep 60')
        self.memory(16376, 31)

    def tool(self, name, body):
        path = self.dir / "bin" / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)

    def memory(self, gpu_mib, ram_gb):
        self.tool("nvidia-smi", f"echo {gpu_mib}" if gpu_mib else "exit 9")
        (self.dir / "meminfo").write_text(f"MemTotal:  {int(ram_gb * 2**20)} kB\n")

    def env(self, **more):
        return {"PATH": f"{self.dir / 'bin'}:{os.environ['PATH']}", "LLAMA_SERVER": str(self.dir / "bin" / "server"),
                "MEMINFO": str(self.dir / "meminfo"), "MODELS": str(self.dir / "models"),
                "OVERRIDES_DIR": str(self.dir / "changes"), "OVERRIDES_EVERY": "0.1", **more}

    def run_script(self, **env):
        out = subprocess.run(["bash", str(SCRIPT), "--port", "1"], env=self.env(**env), capture_output=True, text=True, timeout=20)
        args = next((line for line in out.stdout.splitlines() if line.startswith("ARGS")), "")
        return out, args

    def test_both_pick_the_same_tier(self):
        for gpu, ram, reserve in ((0, 64, 0), (8188, 32, 0), (10240, 32, 0), (12282, 32, 0), (12282, 32, 4), (16376, 8, 0),
                                  (16376, 31, 0), (16376, 31, 6.5), (20480, 64, 0), (24564, 64, 0), (24564, 64, 5), (24564, 11, 0)):
            with self.subTest(gpu=gpu, ram=ram, reserve=reserve):
                self.memory(gpu, ram)
                tier = self.machine.tier("auto", gpu / 1024, ram, reserve)
                out, _ = self.run_script(GPU_RESERVE_GB=str(reserve))
                self.assertIn(f"auto -> {tier} (", out.stdout)

    def test_low_parks_nothing(self):
        self.assertEqual(self.machine.TIERS["low"], {"loaded": 1, "on_card": 1})

    def test_layers_fit_unless_they_are_set(self):
        _, args = self.run_script()
        self.assertIn("--port 1 -c 8192 --fit on --fit-target 2800", args)
        _, args = self.run_script(GPU_RESERVE_GB="1.5")
        self.assertIn("--fit-target 4336", args)
        _, args = self.run_script(LLM_GPU_LAYERS="32", LLM_CTX="4096", QUALITY="high")
        self.assertIn("-c 4096 -ngl 32", args)
        self.assertNotIn("--fit", args)

    def test_the_cpu_build_gets_no_gpu_flags(self):
        out, args = self.run_script(DEVICE="cpu", LLM_GPU_LAYERS="32")      # nvidia-smi shows a card here
        self.assertIn("auto -> low (0 GB GPU", out.stdout)
        self.assertTrue(args.endswith("--port 1 -c 4096"), args)
        _, args = self.run_script(DEVICE="cpu", QUALITY="mid")
        self.assertTrue(args.endswith("-c 8192"), args)

    def test_both_setups_switch_thinking_off(self):
        # --reasoning-budget 0 alone still asks the model to think, and it then speaks its plans
        for file in ("docker-compose.yml", "charts/parley/templates/llm.yaml"):
            flags = re.findall(r'^\s*- "?([^"\s#]+)"?', (REPO / file).read_text(), re.M)
            self.assertIn(("--reasoning", "off"), list(zip(flags, flags[1:])), file)

    def test_presets_only_when_there(self):
        self.assertNotIn("--models-preset", self.run_script()[1])
        (self.dir / "models").mkdir()
        (self.dir / "models" / "presets.ini").write_text("version = 1\n")
        self.assertIn("--models-preset", self.run_script()[1])

    def test_a_wrong_word_stops_both(self):
        for env in ({"DEVICE": "tpu"}, {"QUALITY": "best"}, {"GPU_RESERVE_GB": "lots"}, {"LLM_CTX": "8k"}, {"LLM_GPU_LAYERS": "-1"}):
            out, args = self.run_script(**env)
            self.assertNotEqual(out.returncode, 0, env)
            self.assertEqual(args, "")
            self.assertIn("PARLEY_", out.stderr)
        with self.assertRaises(ValueError):
            self.machine.tier("best", 16, 32)
        for bad in ("lots", "-1", "nan", "inf"):
            with self.assertRaises(ValueError):
                self.machine.reserve_gb(bad)
        self.assertEqual(self.machine.reserve_gb(""), 0)

    def test_a_change_in_the_studio_starts_it_again(self):
        log = self.dir / "log"
        with open(log, "w") as out:
            p = subprocess.Popen(["bash", str(SCRIPT)], env=self.env(STAY="1", LLM_GPU_LAYERS="32"), stdout=out, stderr=out)
        self.addCleanup(p.kill)

        def wait_for(text, count=1):
            until = time.monotonic() + 10
            while time.monotonic() < until:
                if log.read_text().count(text) >= count:
                    return
                time.sleep(0.05)
            self.fail(f"{text!r} not in: {log.read_text()}")
        wait_for("-ngl 32")
        changes = self.dir / "changes" / "overrides.env"
        changes.write_text("# a comment alone is no change\n")
        time.sleep(0.5)
        self.assertNotIn("again", log.read_text())
        changes.write_text("LLM_GPU_LAYERS='auto'\nQUALITY=\"low\"\nPATH='/nowhere'\nLLM_CTX='$(touch x)'\n")
        wait_for("-c 4096 --fit on")            # only the known names, and nothing in it is run
        changes.unlink()
        wait_for("-ngl 32", 2)                  # taken back: .env's value again
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(timeout=10), 0)


DEVICES = REPO / "docker-compose.devices.yml"


@unittest.skipUnless(DEVICES.is_file(), "needs the repo")
class Devices(unittest.TestCase):
    """PARLEY_DEVICE: the GPU and the CPU builds, in compose and in the cluster's script."""

    @classmethod
    def setUpClass(cls):
        text = DEVICES.read_text()
        parts = re.split(r"^  ([a-z]+-[a-z]+):.*\n", text[text.index("\nservices:"):], flags=re.M)
        cls.services = dict(zip(parts[1::2], parts[2::2]))

    def image(self, name):
        return re.search(r"image: (\S+)", self.services[name])[1]

    def test_each_service_has_both(self):
        used = re.findall(r"service: (\w+)-\$\{PARLEY_DEVICE:-gpu\}", (REPO / "docker-compose.yml").read_text())
        self.assertEqual(sorted(used), ["llm", "voice"])
        self.assertEqual(sorted(self.services), sorted(f"{s}-{d}" for s in used for d in ("gpu", "cpu")))
        for s in used:
            self.assertIn("deploy: *nvidia", self.services[f"{s}-gpu"])
            self.assertNotIn("nvidia", self.services[f"{s}-cpu"])
            self.assertNotEqual(self.image(f"{s}-gpu"), self.image(f"{s}-cpu"))     # one can't replace the other

    def test_only_the_devices_file_asks_for_a_card(self):
        self.assertNotIn("driver: nvidia", (REPO / "docker-compose.yml").read_text())
        self.assertIn("TORCH_INDEX_URL: https://download.pytorch.org/whl/cpu\n", self.services["voice-cpu"])

    def test_the_cluster_script_takes_the_same_images(self):
        script = (REPO / "ParleyCluster.sh").read_text()
        for name in ("voice-gpu", "voice-cpu", "llm-gpu", "llm-cpu"):
            entry = f"[{name.split('-')[0]}]={self.image(name)}"
            self.assertTrue(re.search(re.escape(entry) + r"[\s)]", script), entry)

    def test_the_published_images_are_the_ones_the_workflow_makes(self):
        script = (REPO / "ParleyCluster.sh").read_text()
        workflow = (REPO / ".github" / "workflows" / "images.yml").read_text()
        made = re.findall(r"- name: (\w+)\n(?:\s+suffix: (\S+)\n)?\s+description:", workflow)
        self.assertEqual(sorted(made), [("brain", ""), ("mcp", ""), ("voice", ""), ("voice", "-cpu")])
        self.assertEqual(sorted(re.findall(r"IMAGE\[(\w+)\]=\$registry/parley-(\w+):\$PUBLISHED", script)),
                         [("brain", "brain"), ("mcp", "mcp"), ("voice", "voice")])
        self.assertIn('[ "$PARLEY_DEVICE" = gpu ] || suffix=-cpu', script)


if __name__ == "__main__":
    unittest.main()
