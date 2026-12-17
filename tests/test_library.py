"""The character library: every card in library.json is complete and valid, and the two routes that list and
add them (those need aiohttp: run the suite in the brain image)."""
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import support
from parley import library
from parley.prompt import DEFAULT_EMOTIONS
from parley.seed import DEFAULT_CARD, VOICE, seed_if_empty
from parley.store import Store
from parley.temperament import TEMPERAMENTS

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley.config import Settings
    from parley.server import create_app

RAW = json.loads(library.FILE.read_text(encoding="utf-8"))
SAMPLES = Path(__file__).resolve().parent.parent / "services" / "voice" / "server" / "samples"
TEXTS = ("description", "personality", "scenario", "first_mes", "mes_example")


class Cards(unittest.TestCase):
    def test_every_card_is_complete_and_has_its_own_name_and_voice(self):
        for f in RAW:
            with self.subTest(f["name"]):
                self.assertTrue(all(f[k].strip() for k in (*TEXTS, "voice")))
                self.assertIn(f["temperament"], (None, *TEMPERAMENTS))       # None: the personality decides
                self.assertTrue(f["attitude"]["wins_over"] and f["attitude"]["puts_off"])
        for k in ("name", "voice"):
            self.assertEqual(len({f[k] for f in RAW}), len(RAW), k)
        self.assertEqual(len(library.cards()), len(RAW) + 1)            # no two ids alike; and the sample character

    def test_they_use_known_emotion_tags_and_say_only_spoken_words(self):
        for f in RAW:
            with self.subTest(f["name"]):
                said = [f["first_mes"]] + re.findall(r"^\{\{char\}\}: (.*)$", f["mes_example"], re.M)
                self.assertGreater(len(said), 2)
                for line in said:
                    self.assertLessEqual(set(re.findall(r"\[(.*?)\]", line)), set(DEFAULT_EMOTIONS))
                    self.assertNotIn("*", line)

    def test_they_name_nobody_but_by_the_macro(self):
        for f in RAW:
            with self.subTest(f["name"]):
                texts = " ".join(f[k] for k in TEXTS) + json.dumps(f["attitude"])
                self.assertNotIn(f["name"], texts)

    def test_everybody_is_named_after_the_voice(self):
        for c in library.cards().values():
            voice = c["extensions"]["parley"]["voice"].removeprefix("clone: ").removesuffix(".wav").replace("_", " ")
            self.assertEqual(c["name"], voice)

    def test_the_cloned_voices_are_the_ones_that_ship(self):
        cloned = {v.split(": ")[1] for v in [c["extensions"]["parley"]["voice"] for c in library.cards().values()] if ": " in v}
        self.assertEqual({v.split(": ")[0] for v in [f["voice"] for f in RAW] if ": " in v}, {"clone"})
        if not SAMPLES.is_dir():
            self.skipTest("needs the repo: run it on the host")
        self.assertEqual(cloned, {f.name for f in SAMPLES.glob("*.wav")})

    def test_the_list_says_who_is_there_already(self):
        sample = DEFAULT_CARD["data"]["name"]
        got = library.entries([sample])
        self.assertEqual([got[0]["name"], got[0]["added"]], [sample, True])
        self.assertFalse(any(e["added"] for e in got[1:]))
        self.assertEqual({e["voice"] for e in got[1:]}, {f["voice"] for f in RAW})

    def test_a_server_with_its_own_default_voice_keeps_it(self):
        for default, voice in (("Claribel Dervla", ""), ("", VOICE)):
            store = Store(":memory:")
            self.addCleanup(store.close)
            self.assertEqual(seed_if_empty(store, default)["card"]["extensions"]["parley"]["voice"], voice)
            self.assertIsNone(seed_if_empty(store, default))            # only into an empty list
        self.assertEqual(DEFAULT_CARD["data"]["extensions"]["parley"]["voice"], VOICE)

    def test_a_card_is_a_copy(self):
        key = library.entry_id(DEFAULT_CARD["data"]["name"])
        library.card(key)["name"] = "changed"
        self.assertEqual(library.card(key)["name"], DEFAULT_CARD["data"]["name"])
        self.assertIsNone(library.card("nobody"))


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Routes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = Settings.load(env={}, data_dir=tmp.name, llm="fake", voice_url="", stt_dir=os.path.join(tmp.name, "stt"))
        self.runner = web.AppRunner(create_app(settings), access_log=None)
        await self.runner.setup()
        self.addAsyncCleanup(self.runner.cleanup)
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        self.http = aiohttp.ClientSession()
        self.addAsyncCleanup(self.http.close)

    async def get(self, path):
        async with self.http.get(self.base + path) as r:
            return (await r.json())["characters"]

    async def test_add_one(self):
        self.assertEqual(len(await self.get("/api/characters")), 1)         # an empty server starts with one
        key, fields = next((library.entry_id(f["name"]), f) for f in RAW)
        async with self.http.ws_connect(self.base + "/ws") as ws:
            await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2, "capabilities": {}})
            async with self.http.post(f"{self.base}/api/library/{key}") as r:
                self.assertEqual(r.status, 201)
                made = await r.json()
            self.assertEqual((made["name"], made["source"]), (fields["name"], "library"))
            self.assertEqual(made["card"]["extensions"]["parley"]["voice"], fields["voice"])
            while True:                                                     # every client hears of it
                frame = json.loads((await ws.receive(timeout=20)).data)
                if frame["type"] == "lists" and any(c["name"] == fields["name"] for c in frame["characters"]):
                    break
        self.assertTrue(next(e for e in await self.get("/api/library") if e["id"] == key)["added"])
        async with self.http.post(self.base + "/api/library/nobody") as r:
            self.assertEqual(r.status, 404)


if __name__ == "__main__":
    unittest.main()
