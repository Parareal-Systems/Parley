"""SQLite store, settings and the default character. Stdlib only."""
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401

from parley.cards import normalize
from parley.config import ENV_NAMES, Settings
from parley.seed import SCENARIOS, seed_if_empty, seed_scenarios
from parley.store import Store


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "sub", "parley.sqlite"))

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_seed_once(self):
        first = seed_if_empty(self.store)
        self.assertEqual(first["name"], "Wren")
        self.assertEqual(first["source"], "seed")
        self.assertIsNone(seed_if_empty(self.store))
        self.assertEqual(self.store.count_characters(), 1)

    def test_example_scenarios_come_once(self):
        self.assertEqual(seed_scenarios(self.store), len(SCENARIOS))
        self.assertEqual(seed_scenarios(self.store), 0)
        for s in self.store.list_scenarios():
            self.store.delete_scenario(s["id"])
        self.assertEqual((seed_scenarios(self.store), self.store.list_scenarios()), (0, []))      # deleted: they stay away

    def test_no_examples_for_somebody_with_scenarios_of_their_own(self):
        self.store.add_scenario("Rainy shop", {"setting": "A rainy afternoon."})
        self.assertEqual(seed_scenarios(self.store), 0)
        self.assertEqual([s["name"] for s in self.store.list_scenarios()], ["Rainy shop"])

    def test_characters(self):
        a = self.store.add_character(normalize({"name": "Ada", "tags": ["x"]}), "json")
        self.store.add_character(normalize({"name": "bob"}), "png")
        self.assertEqual([c["name"] for c in self.store.list_characters()], ["Ada", "bob"])
        self.assertNotIn("card", self.store.list_characters()[0])
        got = self.store.get_character(a["id"])
        self.assertEqual(got["card"]["tags"], ["x"])
        self.assertTrue(self.store.delete_character(a["id"]))
        self.assertFalse(self.store.delete_character(a["id"]))
        self.assertIsNone(self.store.get_character(a["id"]))

    def test_chats_messages_and_heard_text(self):
        c = self.store.add_character(normalize({"name": "Ada"}))
        chat = self.store.create_chat(c["id"], [{"role": "main", "character_id": c["id"], "target": "avatar-1"}], title="t")
        self.assertEqual(chat["bindings"][0]["target"], "avatar-1")
        u = self.store.add_message(chat["id"], "user", "Sam", "hello")
        r = self.store.add_message(chat["id"], "char", "Ada", "", meta={"kind": "reply"})
        self.store.update_message(r["id"], text="Hi there. More.", heard_text="Hi there.", meta={"cancelled": True})
        msgs = self.store.list_messages(chat["id"])
        self.assertEqual([m["id"] for m in msgs], [u["id"], r["id"]])
        self.assertIsNone(msgs[0]["heard_text"])
        self.assertEqual((msgs[1]["text"], msgs[1]["heard_text"], msgs[1]["meta"]),
                         ("Hi there. More.", "Hi there.", {"cancelled": True}))
        self.assertEqual(self.store.get_chat(chat["id"])["messages"], 2)
        self.assertEqual([x["id"] for x in self.store.list_chats(character_id=c["id"])], [chat["id"]])
        self.assertEqual(self.store.list_chats(character_id=c["id"] + 1), [])
        self.store.delete_messages([r["id"]])
        self.assertEqual(self.store.count_messages(chat["id"]), 1)

    def test_ids_are_never_reused(self):
        c = self.store.add_character(normalize({"name": "Ada"}))
        chat = self.store.create_chat(c["id"])
        last = self.store.add_message(chat["id"], "char", "Ada", "a reply")
        self.store.delete_messages([last["id"]])      # regenerate deletes the newest message...
        again = self.store.add_message(chat["id"], "char", "Ada", "another reply")
        self.assertGreater(again["id"], last["id"])    # ...and its replacement gets a new id

    def test_flags_round_trip(self):
        c = self.store.add_character(normalize({"name": "Ada"}))
        chat = self.store.create_chat(c["id"])
        rows = [{"name": "pose.sitting", "set_at": 1.0, "expires_at": None, "expires_msgs": 4}]
        self.store.save_flags(chat["id"], rows)
        self.assertEqual(self.store.load_flags(chat["id"]), rows)
        self.store.save_flags(chat["id"], [])
        self.assertEqual(self.store.load_flags(chat["id"]), [])

    def test_deleting_a_character_deletes_its_chats(self):
        c = self.store.add_character(normalize({"name": "Ada"}))
        chat = self.store.create_chat(c["id"])
        self.store.add_message(chat["id"], "user", "Sam", "hello")
        self.store.delete_character(c["id"])
        self.assertIsNone(self.store.get_chat(chat["id"]))
        self.assertEqual(self.store.list_messages(chat["id"]), [])

    def test_scenarios(self):
        s = self.store.add_scenario("Rainy shop", {"setting": "A rainy afternoon."})
        self.assertEqual(self.store.get_scenario(s["id"])["data"]["setting"], "A rainy afternoon.")
        self.assertEqual([x["name"] for x in self.store.list_scenarios()], ["Rainy shop"])
        park = self.store.add_scenario("A walk in the park", {"setting": "A sunny morning."})
        self.assertEqual([x["name"] for x in self.store.list_scenarios()], ["A walk in the park", "Rainy shop"])
        updated = self.store.update_scenario(s["id"], "Rainy café", {"setting": "Rain on the café windows."})
        self.assertEqual((updated["name"], updated["data"]), ("Rainy café", {"setting": "Rain on the café windows."}))
        self.assertIsNone(self.store.update_scenario(999, "x", {}))
        # a chat in a scenario goes on without it once it is deleted
        c = self.store.add_character(normalize({"name": "Ada"}))
        chat = self.store.create_chat(c["id"], scenario_id=park["id"], profile="quiet")
        self.assertEqual((chat["scenario_id"], chat["profile"]), (park["id"], "quiet"))
        self.assertTrue(self.store.delete_scenario(park["id"]))
        self.assertFalse(self.store.delete_scenario(park["id"]))
        self.assertIsNone(self.store.get_scenario(park["id"]))
        self.assertIsNone(self.store.get_chat(chat["id"])["scenario_id"])

    def test_chat_profile(self):
        c = self.store.add_character(normalize({"name": "Ada"}))
        chat = self.store.create_chat(c["id"])
        self.assertEqual(chat["profile"], "")               # the server's
        self.store.set_chat_profile(chat["id"], "talkative")
        self.assertEqual(self.store.get_chat(chat["id"])["profile"], "talkative")
        self.assertEqual(self.store.list_chats()[0]["profile"], "talkative")

    def test_an_older_database_gains_the_profile_column(self):
        path = os.path.join(self.tmp.name, "old.sqlite")
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE characters (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, card TEXT NOT NULL,
                                     source TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL);
            CREATE TABLE chats (id INTEGER PRIMARY KEY AUTOINCREMENT,
                                character_id INTEGER NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
                                scenario_id INTEGER, bindings TEXT NOT NULL DEFAULT '[]',
                                title TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL);
            INSERT INTO characters (name, card, created, updated) VALUES ('Ada', '{"name": "Ada"}', 1, 1);
            INSERT INTO chats (character_id, title, created, updated) VALUES (1, 'An old chat', 1, 1);
            PRAGMA user_version = 2;""")
        db.commit()
        db.close()
        store = Store(path)
        try:
            chat = store.get_chat(1)
            self.assertEqual((chat["title"], chat["profile"]), ("An old chat", ""))
            store.set_chat_profile(1, "quiet")
            self.assertEqual(store.get_chat(1)["profile"], "quiet")
            self.assertEqual(store.db.execute("PRAGMA user_version").fetchone()[0], 3)
        finally:
            store.close()
        store = Store(path)                                 # and opening it again changes nothing
        try:
            self.assertEqual(store.get_chat(1)["profile"], "quiet")
        finally:
            store.close()

    def test_reopen_keeps_data(self):
        path = self.store.path
        self.store.add_character(normalize({"name": "Ada"}))
        self.store.close()
        self.store = Store(path)
        self.assertEqual(self.store.count_characters(), 1)


class SettingsTest(unittest.TestCase):
    def test_defaults(self):
        s = Settings.load(env={})
        self.assertEqual((s.bind, s.port, s.llm, s.llm_url), ("127.0.0.1", 8770, "openai", "http://127.0.0.1:8771/v1"))
        self.assertEqual(s.react_gap_seconds, 8.0)

    def test_env_and_file_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "settings.json"), "w") as f:
                json.dump({"llm_temperature": 0.5, "port": 9000, "reply_profile": "talkative"}, f)
            s = Settings.load(env={"PARLEY_DATA": tmp, "PARLEY_PORT": "9100", "PARLEY_LLM_URL": "http://x:1/v1/"})
            self.assertEqual((s.port, s.llm_temperature, s.llm_url), (9100, 0.5, "http://x:1/v1"))
            self.assertEqual(s.react_gap_seconds, 3.0)
            self.assertTrue(str(s.db_path).endswith("parley.sqlite"))

    def test_llm_defaults_and_sampling(self):
        s = Settings.load(env={})
        self.assertEqual((s.llm_system_role, s.llm_max_tokens), ("merge", 200))
        self.assertEqual(s.llm_sampling, {"temperature": 0.7, "top_p": 1.0, "min_p": 0.05, "dry_multiplier": 0.8,
                                          "dry_base": 1.75, "dry_allowed_length": 2})

    def test_llama_extras_can_be_left_out_and_extra_fields_added(self):
        s = Settings.load(env={"PARLEY_LLM_MIN_P": "0", "PARLEY_LLM_DRY_MULTIPLIER": "0",
                               "PARLEY_LLM_EXTRA": '{"seed": 7, "top_p": 0.9}'})
        self.assertEqual(s.llm_sampling, {"temperature": 0.7, "top_p": 0.9, "seed": 7})
        with tempfile.TemporaryDirectory() as tmp:     # an object in settings.json works too
            with open(os.path.join(tmp, "settings.json"), "w") as f:
                json.dump({"llm_extra": {"repeat_penalty": 1.1}, "llm_system_role": "native"}, f)
            s = Settings.load(env={"PARLEY_DATA": tmp})
            self.assertEqual((s.llm_sampling["repeat_penalty"], s.llm_system_role), (1.1, "native"))

    def test_summary_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Settings.load(env={"PARLEY_DATA": tmp})
            self.assertEqual((s.summary, s.summary_min_messages, s.summary_idle), (True, 16, 8.0))
            for off in ("0", "false", "off", "no"):
                self.assertFalse(Settings.load(env={"PARLEY_DATA": tmp, "PARLEY_SUMMARY": off}).summary)
            self.assertTrue(Settings.load(env={"PARLEY_DATA": tmp, "PARLEY_SUMMARY": "on"}).summary)
            for env in ({"PARLEY_SUMMARY_MIN_MESSAGES": "0"}, {"PARLEY_SUMMARY_IDLE": "-1"}):
                with self.subTest(env=env), self.assertRaises(ValueError):
                    Settings.load(env=dict(env, PARLEY_DATA=tmp))

    def test_env_names(self):
        self.assertEqual(ENV_NAMES["data_dir"], "PARLEY_DATA")
        self.assertEqual(ENV_NAMES["llm"], "PARLEY_LLM")
        self.assertEqual(ENV_NAMES["llm_max_tokens"], "PARLEY_LLM_MAX_TOKENS")
        self.assertEqual(ENV_NAMES["narrator_voice"], "PARLEY_NARRATOR_VOICE")

    def test_narrator_voice_and_profile_gaps(self):
        s = Settings.load(env={"PARLEY_NARRATOR_VOICE": "  clone: narrator.wav "})
        self.assertEqual((s.narrator_voice, Settings.load(env={}).narrator_voice), ("clone: narrator.wav", ""))
        self.assertEqual((s.gap_for("quiet"), s.gap_for("talkative"), s.gap_for(""), s.gap_for("unknown")),
                         (20.0, 3.0, 8.0, 8.0))            # "" and unknown: the server's profile
        s = Settings.load(env={"PARLEY_REACT_GAP": "1.5"})
        self.assertEqual((s.gap_for("quiet"), s.react_gap_seconds), (1.5, 1.5))     # an explicit gap wins

    def test_bad_values(self):
        for env in ({"PARLEY_PORT": "abc"}, {"PARLEY_LLM": "gpt"}, {"PARLEY_REPLY_PROFILE": "loud"},
                    {"PARLEY_LLM_SYSTEM_ROLE": "first"}, {"PARLEY_LLM_EXTRA": "{bad"}, {"PARLEY_LLM_EXTRA": "[1]"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                Settings.load(env=env)
        with self.assertRaises(ValueError):
            Settings.load(env={}, nonsense=1)


if __name__ == "__main__":
    unittest.main()


class DamagedFiles(unittest.TestCase):
    """Store.open sets a damaged database file aside (renamed, with its -wal and -shm files) and
    starts a new one; a good file is used as it is, and other errors are raised untouched."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "parley.sqlite")

    def files(self):
        return sorted(os.listdir(self.tmp.name))

    def test_a_file_that_is_not_a_database_is_set_aside(self):
        junk = os.urandom(4096)
        with open(self.path, "wb") as f:
            f.write(junk)
        with open(self.path + "-wal", "wb") as f:
            f.write(b"old wal")
        store = Store.open(self.path)
        self.addCleanup(store.close)
        self.assertIn("not a database", store.damage)
        self.assertRegex(os.path.basename(store.set_aside), r"^parley\.sqlite\.broken-\d{8}-\d{6}$")
        with open(store.set_aside, "rb") as f:
            self.assertEqual(f.read(), junk)                    # kept, byte for byte
        with open(store.set_aside + "-wal", "rb") as f:
            self.assertEqual(f.read(), b"old wal")              # its companion moved with it
        store.add_character(normalize({"name": "Wren"}), "json")  # the new database works
        self.assertEqual(store.count_characters(), 1)

    def test_a_corrupted_database_is_set_aside(self):
        store = Store(self.path)
        for i in range(40):
            store.add_character(normalize({"name": f"Wren {i}", "description": "x" * 2000}), "json")
        store.close()
        size = os.path.getsize(self.path)
        self.assertGreater(size, 8 * 4096)
        with open(self.path, "r+b") as f:                       # wreck pages 2-5 (page 1 is the header)
            f.seek(4096)
            f.write(b"\xff" * 4 * 4096)
        store = Store.open(self.path)
        self.addCleanup(store.close)
        self.assertIsNotNone(store.set_aside)
        self.assertEqual(os.path.getsize(store.set_aside), size)
        self.assertEqual(store.count_characters(), 0)

    def test_a_good_database_is_used_as_it_is(self):
        store = Store(self.path)
        store.add_character(normalize({"name": "Wren"}), "json")
        store.close()
        store = Store.open(self.path)
        self.addCleanup(store.close)
        self.assertIsNone(store.set_aside)
        self.assertEqual(store.count_characters(), 1)
        self.assertFalse([n for n in self.files() if ".broken-" in n])

    def test_an_empty_file_is_a_new_database(self):
        open(self.path, "wb").close()
        store = Store.open(self.path)
        self.addCleanup(store.close)
        self.assertIsNone(store.set_aside)
        self.assertEqual(store.count_characters(), 0)

    def test_other_errors_are_raised_and_nothing_moves(self):
        os.mkdir(self.path)                                     # a folder where the file should be
        with self.assertRaises(sqlite3.OperationalError):
            Store.open(self.path)
        self.assertEqual(self.files(), ["parley.sqlite"])
        self.assertTrue(os.path.isdir(self.path))

    def test_set_aside_twice_in_one_second(self):
        from parley.store import set_aside
        for _ in range(2):
            with open(self.path, "wb") as f:
                f.write(b"junk")
            set_aside(Path(self.path))
        broken = [n for n in self.files() if ".broken-" in n]
        self.assertEqual(len(broken), 2)
        self.assertFalse(os.path.exists(self.path))


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class DamagedAtStartup(unittest.IsolatedAsyncioTestCase):
    async def test_the_brain_starts_on_a_new_database(self):
        from parley.server import PARLEY, create_app
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "parley.sqlite"), "wb") as f:
                f.write(b"this is not a database" * 100)
            app = create_app(Settings.load(env={}, data_dir=tmp, llm="fake", stt="off", voice_url=""))
            p = app[PARLEY]
            try:
                self.assertTrue(p.store.set_aside.startswith(os.path.join(tmp, "parley.sqlite.broken-")))
                self.assertIsNotNone(p.seeded)                  # the default character is back
                self.assertEqual(p.store.count_characters(), 1)
            finally:
                p.store.close()
