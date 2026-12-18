"""The voice service on an Apple silicon Mac, outside Docker (README, On a Mac): memory from macOS instead of
/proc, Breeze on audio.cpp's Metal backend, and MPS's cache. sys.platform is pretended; nothing needs a Mac."""
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")
try:
    import breeze
    import engines
    import machine
except ImportError:         # numpy and the rest live in the image
    breeze = None

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                 12345.
Pages active:                              200000.
Pages inactive:                            100000.
Pages speculative:                           5000.
Pages throttled:                                0.
Pages wired down:                          300000.
Pages purgeable:                             2000.
"Translation faults":                   123456789.
Pages stored in compressor:                 40000.
"""


def on_a_mac():
    return mock.patch.object(sys, "platform", "darwin")


@unittest.skipIf(breeze is None, "needs the voice service's packages (run in the image)")
class Memory(unittest.TestCase):
    def test_available_is_what_macos_can_give_without_swapping(self):
        ran = subprocess.CompletedProcess(["vm_stat"], 0, stdout=VM_STAT)
        with on_a_mac(), mock.patch.object(machine.subprocess, "run", return_value=ran):
            # free + inactive + speculative + purgeable; wired, active and compressed pages don't count
            self.assertAlmostEqual(machine.ram_available_gb(cgroup="/nowhere"), (12345 + 100000 + 5000 + 2000) * 16384 / 2**30)

    def test_without_vm_stat_nothing_is_available(self):
        with on_a_mac(), mock.patch.object(machine.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(machine.ram_available_gb(cgroup="/nowhere"), 0.0)

    def test_total_from_the_page_count(self):
        pages = {"SC_PAGE_SIZE": 16384, "SC_PHYS_PAGES": 1048576}
        with on_a_mac(), mock.patch.object(machine.os, "sysconf", pages.get):
            self.assertEqual(machine.ram_total_gb(), 16.0)


@unittest.skipIf(breeze is None, "needs the voice service's packages (run in the image)")
class BreezeOnMetal(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.library = self.dir / "libaudiocpp.dylib"
        self.library.touch()

    def test_metal_whatever_device_pytorch_uses(self):
        with on_a_mac():
            for device in ("mps", "cpu"):
                b = breeze.Breeze(True, device, self.dir, library=str(self.library))
                self.assertEqual((b.backend, b.error), ("metal", None))
            self.assertIn("Metal library", breeze.Breeze(True, "mps", self.dir, library="/nowhere.dylib").error)
        self.assertEqual(breeze.Breeze(True, "cpu", self.dir, library=str(self.library)).error, "Breeze needs an NVIDIA GPU.")

    def test_the_worker_is_told_metal_and_gets_no_cuda_path(self):
        started = []
        with on_a_mac(), mock.patch.object(breeze, "free_gb", return_value=9.0), \
                mock.patch.object(breeze, "Process", lambda command, env: started.append((command, env))), \
                mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/before"}):
            b = breeze.Breeze(True, "mps", self.dir, library=str(self.library))
            b.check = lambda: None
            b.launch()
        (command, env), = started
        self.assertEqual(command[-3:], [str(self.library), str(b.model), "metal"])
        self.assertEqual(env["LD_LIBRARY_PATH"], "/before")

    def test_room_is_the_memory_macos_can_give(self):
        with on_a_mac(), mock.patch.object(machine, "ram_available_gb", return_value=3.5), \
                mock.patch.object(breeze.subprocess, "run", side_effect=AssertionError("no nvidia-smi on a Mac")):
            self.assertEqual(breeze.free_gb(), 3.5)


@unittest.skipIf(breeze is None, "needs the voice service's packages (run in the image)")
class MpsCache(unittest.TestCase):
    def test_free_empties_the_cache_of_the_device_in_use(self):
        torch = types.SimpleNamespace(cuda=mock.Mock(), mps=mock.Mock())
        with mock.patch.dict(sys.modules, {"torch": torch}), mock.patch.object(machine, "give_back_ram"):
            for device in ("mps", "cuda", "cpu"):
                engines.Engines._free(types.SimpleNamespace(device=device))
        torch.mps.empty_cache.assert_called_once_with()
        torch.cuda.empty_cache.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
