"""How long content is kept (PARLEY_KEEP_HOURS, README.md, Keeping data): chats nobody has used for
that long are deleted with everything in them, except chats that are open, and generated WAVs
older than that go too; 0 keeps everything. The store parts run on a bare host Python; the sweep
needs aiohttp and runs in the brain image.
"""
import os
import tempfile
import time
import unittest

import support

from parley.cards import normalize
from parley.config import Settings, retired_in
from parley.store import Store
from test_models import Base

if support.HAVE_AIOHTTP:
    from parley.server import PARLEY

HOUR = 3600.0


class Setting(unittest.TestCase):
    def test_four_hours_by_default_and_zero_keeps_everything(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(Settings.load(env={}, data_dir=tmp).keep_hours, 4.0)
            self.assertEqual(Settings.load(env={"PARLEY_KEEP_HOURS": "0.5"}, data_dir=tmp).keep_hours, 0.5)
            self.assertEqual(Settings.load(env={"PARLEY_KEEP_HOURS": "0"}, data_dir=tmp).keep_hours, 0.0)
            with self.assertRaises(ValueError) as e:
                Settings.load(env={"PARLEY_KEEP_HOURS": "-1"}, data_dir=tmp)
            self.assertIn("PARLEY_KEEP_HOURS", str(e.exception))

    def test_the_retired_audio_age_still_loads_and_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "settings.json"), "w") as f:
                f.write('{"audio_max_age": 21600}')
            settings = Settings.load(env={"PARLEY_AUDIO_MAX_AGE": "60"}, data_dir=tmp)
            self.assertEqual(settings.keep_hours, 4.0)
            notes = retired_in({"PARLEY_AUDIO_MAX_AGE": "60"}, tmp)
            self.assertEqual(len(notes), 1)
            self.assertIn("PARLEY_AUDIO_MAX_AGE and settings.json", notes[0])
            self.assertIn("PARLEY_KEEP_HOURS", notes[0])
            self.assertEqual(retired_in({}, None), [])


class StoreChats(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(os.path.join(self.tmp.name, "parley.sqlite"))
        self.addCleanup(self.store.close)
        self.wren = self.store.add_character(normalize({"name": "Wren"}), "json")

    def chat(self, hours_ago):
        chat = self.store.create_chat(self.wren["id"], [])
        self.store.add_message(chat["id"], "user", "Sam", "a secret line")
        with self.store.db:
            self.store.db.execute("UPDATE chats SET updated = ? WHERE id = ?", (time.time() - hours_ago * HOUR, chat["id"]))
        return chat["id"]

    def count(self, table):
        return self.store.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_stale_chats_and_their_contents_are_deleted(self):
        old, older, recent = self.chat(5), self.chat(9), self.chat(1)
        self.assertEqual(self.store.stale_chats(time.time() - 4 * HOUR), [older, old])
        self.assertEqual(self.count("messages"), 3)
        self.assertEqual(self.store.delete_chats([older, old]), 2)
        self.assertEqual([c["id"] for c in self.store.list_chats()], [recent])
        self.assertEqual(self.count("messages"), 1)                 # theirs went with them
        self.assertEqual(self.store.delete_chats([]), 0)

    def test_deleted_text_is_overwritten(self):
        self.store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.store.delete_chats([self.chat(5)])
        with open(self.store.path, "rb") as f:
            self.assertNotIn(b"a secret line", f.read())
        wal = self.store.path + "-wal"
        self.assertTrue(not os.path.exists(wal) or os.path.getsize(wal) == 0)


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Sweep(Base):
    async def brain(self, **options):
        await self.start_brain(llm="fake", **options)
        await self.loaded()
        return self.app[PARLEY]

    def age(self, p, chat_id, hours):
        with p.store.db:
            p.store.db.execute("UPDATE chats SET updated = ? WHERE id = ?", (time.time() - hours * HOUR, chat_id))

    async def test_old_closed_chats_go_and_open_ones_stay(self):
        p = await self.brain()
        ws, _ = await self.connect()
        open_chat = (await self.session(ws))["chat_id"]
        closed = p.store.create_chat(p.store.list_characters()[0]["id"], [])["id"]
        recent = p.store.create_chat(p.store.list_characters()[0]["id"], [])["id"]
        self.age(p, open_chat, 6)
        self.age(p, closed, 6)
        self.assertEqual(await p.sweep_chats(), 1)
        lists, _ = await self.until(ws, lambda m: m["type"] == "lists")
        ids = [c["id"] for c in lists["chats"]]
        self.assertNotIn(closed, ids)
        self.assertIn(open_chat, ids)                               # open: kept, however old
        self.assertIn(recent, ids)
        self.assertEqual(await p.sweep_chats(), 0)
        await ws.close()

    async def test_old_audio_goes(self):
        p = await self.brain()
        folder = p.audio.folder
        os.makedirs(folder, exist_ok=True)
        for name, hours in (("old", 5), ("new", 1)):
            path = os.path.join(folder, f"{name}.wav")
            with open(path, "wb") as f:
                f.write(b"RIFF")
            os.utime(path, (time.time() - hours * HOUR,) * 2)
        self.assertEqual(p.sweep_audio(), 1)
        self.assertEqual(sorted(os.listdir(folder)), ["new.wav"])

    async def test_zero_keeps_everything(self):
        p = await self.brain(keep_hours=0)
        chat = p.store.create_chat(p.store.list_characters()[0]["id"], [])["id"]
        self.age(p, chat, 1000)
        path = os.path.join(p.audio.folder, "old.wav")
        os.makedirs(p.audio.folder, exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"RIFF")
        os.utime(path, (time.time() - 1000 * HOUR,) * 2)
        self.assertEqual((await p.sweep_chats(), p.sweep_audio()), (0, 0))
        self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
