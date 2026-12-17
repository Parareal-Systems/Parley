"""Settings changed in the studio: what is stored, who gets it, what is shown and who may ask."""
import contextlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import support  # noqa: F401
from parley import overrides
from parley.config import ENV_NAMES, Settings, app_file, read_app
from parley.overrides import BY_NAME, NOT_HERE, SETTINGS, SettingError, clean, describe, merged, save

REPO = Path(__file__).resolve().parent.parent
SECRET = "sk-very-secret-0123"

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web
    from parley.server import PARLEY, create_app


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.folder = self.data / "overrides"

    def change(self, env=None, unset=(), **values):
        return save(self.data, merged(read_app(self.data), values, list(unset)), env or {})

    def item(self, name, env=None):
        return next(i for i in describe(self.data, env or {})["items"] if i["name"] == name)


class Catalogue(unittest.TestCase):
    def test_every_setting_of_the_brain_is_listed_or_explained(self):
        listed = {s.field for s in SETTINGS if s.field}
        missing = [var for name, var in ENV_NAMES.items() if name not in listed and var not in NOT_HERE]
        self.assertEqual(missing, [], "add it to overrides.SETTINGS, or to NOT_HERE with the reason")
        self.assertEqual([n for n in NOT_HERE if n in BY_NAME], [])
        self.assertEqual(len(BY_NAME), len(SETTINGS))

    @unittest.skipUnless((REPO / "example.env").is_file(), "needs the repo")
    def test_everything_in_example_env_is_listed(self):
        names = set(re.findall(r"^(?:# )?([A-Z][A-Z0-9_]+)=", (REPO / "example.env").read_text(), re.M))
        self.assertGreater(len(names), 20)
        self.assertEqual(sorted(names - set(BY_NAME)), [])

    @unittest.skipUnless((REPO / "docker-compose.yml").is_file(), "needs the repo")
    def test_compose_shows_the_brain_every_listed_setting(self):
        text = (REPO / "docker-compose.yml").read_text()
        brain = text[text.index("\n  brain:"):text.index("\n  voice:")]
        self.assertEqual([s.name for s in SETTINGS if not re.search(rf"^      - {s.name}\b", brain, re.M)], [])

    def test_the_defaults_and_options_are_valid(self):
        for s in SETTINGS:
            with self.subTest(s.name):
                self.assertIn(s.group, [g[0] for g in overrides.GROUPS])
                self.assertTrue(s.applies)
                self.assertEqual(clean(s, s.built_in()), s.built_in())

    def test_keys_are_secret_and_stay_with_those_who_use_them(self):
        for s in SETTINGS:
            if s.name.endswith(("_KEY", "_TOKEN")):
                self.assertEqual(s.kind, "secret", s.name)
            if s.kind == "secret":
                self.assertNotIn("llm", s.to)
                self.assertNotIn("setup", s.to)

    @unittest.skipUnless((REPO / "services" / "mcp").is_dir(), "needs the repo")
    def test_the_services_share_one_reader(self):
        self.assertEqual((REPO / "services/mcp/overrides.py").read_text(), (REPO / "services/voice/server/overrides.py").read_text())


class Values(unittest.TestCase):
    def ok(self, name, value, expected):
        self.assertEqual(clean(BY_NAME[name], value), expected)

    def bad(self, name, *values):
        for value in values:
            with self.subTest(name=name, value=value), self.assertRaises(SettingError) as e:
                clean(BY_NAME[name], value)
            self.assertNotIn(SECRET, str(e.exception))

    def test_checked_by_kind(self):
        self.ok("PARLEY_TTS", True, "on")
        self.ok("PARLEY_TTS", "No", "off")
        self.bad("PARLEY_TTS", "maybe", 3, None, [1])
        self.ok("PARLEY_QUALITY", "HIGH", "high")
        self.bad("PARLEY_QUALITY", "best")
        self.ok("PARLEY_GPU_RESERVE_GB", "1.50", "1.5")
        self.bad("PARLEY_GPU_RESERVE_GB", "-1", "nan", "inf", "x", "1e9")
        self.ok("PARLEY_LLM_GPU_LAYERS", "All", "all")
        self.ok("PARLEY_LLM_GPU_LAYERS", 32, "32")
        self.bad("PARLEY_LLM_GPU_LAYERS", "3.5", "-1", "some")
        self.bad("PARLEY_LLM_CTX", "all", "12")
        self.bad("PARLEY_LLM_URL", "ftp://x/v1", "example", "http://")
        self.ok("PARLEY_VOICE_DIR", "/mnt/voice/", "/mnt/voice")
        self.bad("PARLEY_VOICE_DIR", "voice", "/", "/mnt/../etc")
        self.bad("PARLEY_VOICE_UI_BIND", "everywhere")

    def test_nothing_can_break_out_of_its_line(self):
        self.bad("PARLEY_USER", "Sam\nPARLEY_TOKEN=x", "a\rb", "a\x00b", "x" * 5000, "'$(id)")
        self.bad("PARLEY_TOKEN", SECRET + "'\"")
        self.ok("PARLEY_USER", "Sam O'Neil", "Sam O'Neil")
        self.ok("PARLEY_USER", "$(id) `id` \"x\"", "$(id) `id` \"x\"")


class Storing(Tmp):
    def test_they_win_over_env_and_go_back_to_it(self):
        env = {"PARLEY_USER": "Sam", "PARLEY_MAX_SENTENCES": "5"}
        self.assertEqual(self.change(env, PARLEY_USER="Sam II"), ["brain"])
        load = lambda: Settings.load(env, data_dir=str(self.data))      # noqa: E731
        self.assertEqual((load().user_name, load().max_sentences), ("Sam II", 5))
        self.change(env, PARLEY_MAX_SENTENCES="")                       # empty: the default, whatever .env says
        self.assertEqual(load().max_sentences, 3)
        self.assertEqual(self.change(env, unset=["PARLEY_USER", "PARLEY_MAX_SENTENCES"]), ["brain"])
        self.assertEqual((load().user_name, load().max_sentences), ("Sam", 5))

    def test_either_name_of_a_key_is_replaced(self):
        for var in ("OPENAI_API_KEY", "PARLEY_OPENAI_API_KEY"):
            self.change({var: "old"}, OPENAI_API_KEY=SECRET)
            self.assertEqual(Settings.load({var: "old"}, data_dir=str(self.data)).openai_api_key, SECRET)

    def test_each_service_gets_its_own_and_no_more(self):
        applies = self.change(PARLEY_QUALITY="low", OPENAI_API_KEY=SECRET, PARLEY_TOKEN="t0ken", PARLEY_LAN="on")
        self.assertEqual(applies, ["brain", "voice", "llm", "mcp", "setup"])
        text = {s: (self.folder / s / "overrides.env").read_text() for s in overrides.SERVICES}
        self.assertIn(f"OPENAI_API_KEY='{SECRET}'\n", text["voice"])
        self.assertIn("QUALITY='low'\n", text["llm"])
        self.assertIn("PARLEY_TOKEN='t0ken'\n", text["mcp"])
        for service in ("llm", "mcp"):
            self.assertNotIn(SECRET, text[service])
        self.assertNotIn("t0ken", text["llm"] + text["voice"])
        setup = (self.folder / "setup.env").read_text()
        self.assertIn("PARLEY_LAN='on'\n", setup)
        self.assertNotIn(SECRET, setup)
        for path in [app_file(self.data), self.folder / "setup.env", *self.folder.glob("*/overrides.env")]:
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path)
        # Only those it concerns start again
        self.assertEqual(self.change(PARLEY_QUALITY="mid"), ["voice", "llm"])
        self.assertEqual(self.change(PARLEY_QUALITY="mid"), [])
        self.assertEqual(self.change(PARLEY_KEEP_HOURS=0), ["brain", "voice"])

    def test_a_set_that_does_not_fit_together_is_not_stored(self):
        for values in ({"PARLEY_LLM_EXTRA": "{"}, {"PARLEY_CONTEXT_TOKENS": 100}, {"PARLEY_BIND": "0.0.0.0"}, {"HOME": "/"}):
            with self.subTest(values), self.assertRaises(SettingError):
                self.change(PARLEY_USER="Sam", **values)
        self.assertEqual(read_app(self.data), {})

    def test_a_stored_one_that_no_longer_works_does_not_stop_the_brain(self):
        self.folder.mkdir()
        app_file(self.data).write_text(json.dumps({"PARLEY_USER": "Sam II", "PARLEY_REPLY_PROFILE": "gone"}))
        s = Settings.load({"PARLEY_USER": "Sam"}, data_dir=str(self.data))
        self.assertEqual(s.user_name, "Sam")
        self.assertIn("reply_profile", s.app_problem)
        app_file(self.data).write_text("not json")
        self.assertEqual(Settings.load({}, data_dir=str(self.data)).app_problem, "")


class Shown(Tmp):
    def test_where_a_value_comes_from(self):
        env = {"PARLEY_LLM_GPU_LAYERS": "32"}
        self.assertEqual((self.item("PARLEY_LLM_GPU_LAYERS")["value"], self.item("PARLEY_LLM_GPU_LAYERS")["source"]), ("auto", "default"))
        self.assertEqual((self.item("PARLEY_LLM_GPU_LAYERS", env)["value"], self.item("PARLEY_LLM_GPU_LAYERS", env)["source"]), ("32", "env"))
        self.change(env, PARLEY_LLM_GPU_LAYERS="auto")
        item = self.item("PARLEY_LLM_GPU_LAYERS", env)
        self.assertEqual((item["value"], item["source"], item["outside"]["value"]), ("auto", "app", "32"))
        (self.data / "settings.json").write_text('{"summary": false}')
        self.assertEqual((self.item("PARLEY_SUMMARY")["value"], self.item("PARLEY_SUMMARY")["source"]), ("off", "file"))

    def test_secrets_never_leave(self):
        env = {"ANTHROPIC_API_KEY": SECRET, "PARLEY_CUSTOM_URL": f"https://me:{SECRET}@host/v1"}
        self.change(env, OPENAI_API_KEY=SECRET, PARLEY_LLM_URL=f"http://u:{SECRET}@host/v1")
        self.assertNotIn(SECRET, json.dumps(describe(self.data, env)))
        self.assertEqual(self.item("OPENAI_API_KEY", env)["set"], True)
        self.assertIsNone(self.item("PARLEY_CUSTOM_URL", env)["value"])
        self.assertEqual(self.item("GEMINI_API_KEY", env)["set"], False)


@unittest.skipUnless((REPO / "services" / "mcp").is_dir(), "needs the repo")
class Reader(Tmp):
    """services/*/overrides.py, the other end."""

    def setUp(self):
        super().setUp()
        import importlib.util
        spec = importlib.util.spec_from_file_location("service_overrides", REPO / "services/mcp/overrides.py")
        self.reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.reader)

    def test_it_reads_what_the_brain_writes(self):
        self.change(OPENAI_API_KEY="a'b", OPENAI_TTS_MODEL='x "y" $(id)', PARLEY_KEEP_HOURS="")
        env = {"KEEP_HOURS": "9", "HOME": "/tmp"}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            changes, before = self.reader.apply(env, self.folder / "voice")
        self.assertEqual(env, {"HOME": "/tmp", "OPENAI_API_KEY": "a'b", "OPENAI_TTS_MODEL": 'x "y" $(id)'})
        self.assertEqual(before, {"KEEP_HOURS": "9", "HOME": "/tmp"})
        self.assertNotIn("a'b", out.getvalue())

    def test_it_starts_again_once_nothing_is_in_the_way(self):
        again, free = threading.Event(), threading.Event()
        self.reader.watch(({}, {}), free.is_set, self.folder / "voice", 0.02, lambda before: again.set())
        self.change(PARLEY_QUALITY="low")
        self.assertFalse(again.wait(0.2))
        free.set()
        self.assertTrue(again.wait(5))


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp (run it in the brain image)")
class Api(unittest.IsolatedAsyncioTestCase):
    async def start(self, **more):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = tmp.name
        self.app = create_app(Settings.load(env={}, data_dir=tmp.name, llm="fake", stt="off", voice_url="", **more))
        runner = web.AppRunner(self.app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{runner.addresses[0][1]}/api/settings"
        self.http = aiohttp.ClientSession()
        self.addAsyncCleanup(self.http.close)
        self.restarts = []
        self.app[PARLEY].restart = lambda: self.restarts.append(1)

    async def ask(self, body=None, **headers):
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        async with self.http.request("GET" if body is None else "POST", self.url, json=body, headers=headers) as r:
            return r.status, await r.json()

    async def test_change_and_take_back(self):
        await self.start()
        status, got = await self.ask({"set": {"PARLEY_USER": "Sam", "OPENAI_API_KEY": SECRET}})
        self.assertEqual((status, got), (200, {"applies": ["brain", "voice"]}))
        status, got = await self.ask()
        items = {i["name"]: i for i in got["items"]}
        self.assertEqual((items["PARLEY_USER"]["value"], items["PARLEY_USER"]["source"]), ("Sam", "app"))
        self.assertNotIn(SECRET, json.dumps(got))
        import asyncio
        await asyncio.sleep(0.5)
        self.assertEqual(self.restarts, [1])
        self.assertEqual((await self.ask({"unset": ["PARLEY_USER", "OPENAI_API_KEY"]}))[0], 200)
        self.assertEqual(read_app(self.data), {})

    async def test_bad_requests_change_nothing(self):
        await self.start()
        for body in ([], {"set": []}, {"set": {"PARLEY_TTS": "perhaps"}}, {"set": {"PATH": "/"}}, {"unset": "PARLEY_TTS"}, {"unset": [["x"]]}):
            status, got = await self.ask(body)
            self.assertEqual((status, got["code"]), (400, "bad_request"), body)
        self.assertEqual(read_app(self.data), {})

    async def test_only_this_machine_without_a_token(self):
        await self.start(settings_hosts="10.43.0.80")
        for headers in ({"Host": "192.168.1.5:8780"}, {"Host": "10.43.0.82"}, {"X_Forwarded_For": "192.168.1.9"}, {"Host": "brain:8770"}):
            for body in (None, {"set": {"PARLEY_USER": "x"}}):
                status, got = await self.ask(body, **headers)
                self.assertEqual(status, 403, headers)
                self.assertNotIn("items", got)
        self.assertEqual((await self.ask(Host="10.43.0.80", X_Forwarded_For="10.42.0.1"))[0], 200)
        self.assertEqual((await self.ask({"set": {}}, Origin="http://evil.example"))[0], 403)

    async def test_a_token_is_enough_from_anywhere(self):
        await self.start(token="t0ken")
        self.assertEqual((await self.ask(Host="192.168.1.5:8780"))[0], 401)
        self.assertEqual((await self.ask(Host="192.168.1.5:8780", Authorization="Bearer t0ken"))[0], 200)

    async def test_not_while_a_voice_trains(self):
        await self.start()
        await self.app[PARLEY].hold_gpu("trainer", "Training a voice", 60)
        status, got = await self.ask({"set": {"PARLEY_USER": "x"}})
        self.assertEqual((status, got["code"]), (409, "gpu_held"))


class ContextSize(unittest.TestCase):
    def test_the_prompt_follows_the_model(self):
        s = Settings.load({}, data_dir="/nonexistent")
        self.assertEqual([s.context_for(n) for n in (None, 4096, 16384)], [8192, 4096, 16384])
        s = Settings.load({"PARLEY_CONTEXT_TOKENS": "6000"}, data_dir="/nonexistent")
        self.assertEqual([s.context_for(n) for n in (None, 4096, 16384)], [6000, 4096, 6000])


if __name__ == "__main__":
    unittest.main()
