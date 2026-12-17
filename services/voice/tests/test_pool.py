"""Which speech models stay loaded, and where (Engines._get, machine.py), with stand-in models."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")
try:
    import engines
    import machine
except ImportError:
    engines = None


class Model:
    """Remembers where it is."""
    speakers = {}

    def __init__(self, device="cuda", **_):
        self.where = device

    def move(self, device):
        if device == "cpu" and Model.ram_full:
            raise MemoryError
        self.where = device


@unittest.skipIf(engines is None, "needs the parley-voice image (Coqui TTS)")
class Pool(unittest.TestCase):
    def setUp(self):
        Model.ram_full = False
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for p in (mock.patch.object(engines, "_CoquiTTS", Model), mock.patch.object(engines, "_Converter", Model),
                  mock.patch.object(engines.Engines, "_free", lambda self: None),
                  mock.patch.object(machine, "ram_available_gb", lambda: self.ram)):
            p.start()
            self.addCleanup(p.stop)
        self.ram = 20

    def pool(self, tier):
        keep = machine.TIERS[tier]
        self.eng = engines.Engines(model="xtts", language="en", device="cuda", voices_dir=self.dir, cache_dir=self.dir,
                                   max_loaded=keep["loaded"], on_card=keep["on_card"])
        return self.eng

    def get(self, *keys):
        with contextlib.redirect_stdout(io.StringIO()):
            for key in keys:
                self.eng._get(key)
                self.assertEqual(self.eng._pool[key].where, "cuda")
                self.assertEqual({k for k, m in self.eng._pool.items() if m.where == "cpu"}, self.eng._parked)
        return {k: m.where for k, m in self.eng._pool.items()}

    def test_low_keeps_one_and_parks_nothing(self):
        d = self.pool("low").default
        self.assertEqual(self.get(d), {d: "cuda"})
        self.assertEqual(self.get("tts_models/en/ljspeech/vits"), {"tts_models/en/ljspeech/vits": "cuda"})
        self.assertEqual(self.get(d), {d: "cuda"})

    def test_mid_has_one_on_the_card_and_parks_the_rest(self):
        d = self.pool("mid").default
        a, b, c = "tts_models/en/ljspeech/vits", "tts_models/en/vctk/vits", "tts_models/en/ljspeech/glow-tts"
        first = self.eng._get(d)
        self.assertEqual(self.get(a), {d: "cpu", a: "cuda"})
        self.assertEqual(self.get(d), {d: "cuda", a: "cpu"})
        self.assertIs(self.eng._pool[d], first)                     # moved, not loaded again
        self.assertEqual(self.get(a, b, c), {d: "cpu", b: "cpu", c: "cuda"})    # the oldest goes, the default stays

    def test_high_keeps_them_all_on_the_card(self):
        d = self.pool("high").default
        a, b = "tts_models/en/ljspeech/vits", "tts_models/en/vctk/vits"
        self.assertEqual(self.get(d, a, b), {d: "cuda", a: "cuda", b: "cuda"})

    def test_short_of_ram_nothing_is_parked(self):
        d = self.pool("mid").default
        self.get(d)
        self.ram = machine.PARK_RAM_GB - 1
        self.assertEqual(self.get("tts_models/en/ljspeech/vits"), {"tts_models/en/ljspeech/vits": "cuda"})
        self.ram, Model.ram_full = 20, True                         # it said there was room, and there was not
        self.assertEqual(self.get(d), {d: "cuda"})

    def test_a_hold_lets_go_of_the_parked_ones_too(self):
        d = self.pool("mid").default
        self.get(d, "tts_models/en/ljspeech/vits")
        with contextlib.redirect_stdout(io.StringIO()):
            self.eng.reserve("Training a voice")
        self.assertEqual((dict(self.eng._pool), self.eng._parked), ({}, set()))


@unittest.skipIf(engines is None, "needs the parley-voice image (Coqui TTS)")
class SavedVoices(unittest.TestCase):
    def test_a_saved_voice_goes_where_the_converter_is(self):
        """The second line with a cloned voice on VITS failed: its file was read into RAM, the model was on the GPU."""
        import torch
        from TTS.utils.voices import CloningMixin

        class Converter(CloningMixin):
            device = torch.device("meta")           # any device but the one files are read to

        model = Converter()
        engines._saved_voices_follow(model)
        with tempfile.TemporaryDirectory() as d:
            torch.save({"speaker_embedding": torch.zeros(1, 4), "metadata": {"name": "x"}}, Path(d) / "wren.pth")
            voice = model.clone_voice(None, "wren", d)
        self.assertEqual(voice["speaker_embedding"].device.type, "meta")
        self.assertEqual(voice["metadata"], {"name": "x"})


if __name__ == "__main__":
    unittest.main()
