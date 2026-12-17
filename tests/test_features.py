"""The feature switches (example.env; config.Settings): their defaults, what an on/off setting may
say, and what each switch turns off: hosted models, a chat model per character, speech output and
the action decision pass. welcome.features and /api/info report them. The parts that need aiohttp
run in the brain image; the rest runs on a bare host Python too.
"""
import tempfile
import unittest

import support

from parley import providers
from parley.config import FEATURES, Settings, features
from parley.speech import VoiceError
from test_actions import SIT, WAVE, Runtime
from test_forced import Chat, Voice
from test_models import OTHER, RouterBase

KEY = "sk-test-openai-0123456789abcdef"


class Switches(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def load(self, **env):
        return Settings.load(env=env, data_dir=self.tmp.name)

    def test_the_defaults(self):
        self.assertEqual(features(self.load()), {"hosted_models": False, "character_models": True, "tts": True,
                                                 "stt": True, "summary": True, "auto_actions": True, "attitude": True})
        self.assertEqual(tuple(features(self.load())), FEATURES)

    def test_on_and_off_words(self):
        s = self.load(PARLEY_HOSTED_MODELS="On", PARLEY_CHARACTER_MODELS=" no ", PARLEY_TTS="0",
                      PARLEY_STT="off", PARLEY_SUMMARY="false", PARLEY_AUTO_ACTIONS="off",
                      PARLEY_ATTITUDE="no")
        self.assertEqual(features(s), {"hosted_models": True, "character_models": False, "tts": False,
                                       "stt": False, "summary": False, "auto_actions": False, "attitude": False})
        s = self.load(PARLEY_TTS="yes", PARLEY_SUMMARY="1", PARLEY_AUTO_ACTIONS="TRUE")
        self.assertTrue(s.tts and s.summary and s.auto_actions)

    def test_a_word_that_is_neither_is_refused(self):
        for word in ("of", "enabled", "2"):
            with self.assertRaises(ValueError) as e:
                self.load(PARLEY_TTS=word)
            self.assertIn("PARLEY_TTS", str(e.exception))
            self.assertIn("is not on or off", str(e.exception))

    def test_links(self):
        """PARLEY_LINKS: other pages of the installation, for the studio. It makes links of the urls."""
        self.assertEqual(self.load().link_list(), [])
        good = '[{"label": "Logs", "url": "//10.0.0.5/logs", "note": "here", "x": "y"}, {"label": "Tools", "address": "http://10.0.0.6/mcp"}]'
        self.assertEqual(self.load(PARLEY_LINKS=good).link_list(),
                         [{"label": "Logs", "url": "//10.0.0.5/logs", "note": "here"}, {"label": "Tools", "address": "http://10.0.0.6/mcp"}])
        for bad in ("[", "{}", '["x"]', '[{"url": "http://x/"}]', '[{"label": "x"}]', '[{"label": "x", "url": "javascript:alert(1)"}]'):
            with self.assertRaises(ValueError, msg=bad) as e:
                self.load(PARLEY_LINKS=bad)
            self.assertIn("PARLEY_LINKS", str(e.exception))

    def test_hosted_models_off_lists_none_even_with_a_key(self):
        off = providers.Hosted(self.load(OPENAI_API_KEY=KEY))
        self.assertEqual(off.models(), [])
        self.assertFalse(off.enabled)
        openai = next(s for s in off.status() if s["provider"] == "openai")
        self.assertEqual((openai["enabled"], openai["key"], openai["models"]), (False, True, []))
        self.assertIn("PARLEY_HOSTED_MODELS=on", off.why_not("openai:gpt-4.1-mini"))
        self.assertNotIn(KEY, repr(off.status()) + off.why_not("openai:gpt-4.1-mini"))
        on = providers.Hosted(self.load(OPENAI_API_KEY=KEY, PARLEY_HOSTED_MODELS="on"))
        self.assertEqual([e.id for e in on.models()], ["openai:gpt-4.1-mini", "openai:gpt-4.1"])
        self.assertTrue(all(s["enabled"] for s in on.status()))

    def test_local_servers_need_the_switch_too(self):
        env = dict(PARLEY_OLLAMA_MODELS="llama3.2:3b", PARLEY_CUSTOM_URL="http://127.0.0.1:9/v1",
                   PARLEY_CUSTOM_MODELS="mine")
        self.assertEqual(providers.Hosted(self.load(**env)).models(), [])
        self.assertEqual([e.id for e in providers.Hosted(self.load(PARLEY_HOSTED_MODELS="on", **env)).models()],
                         ["ollama:llama3.2:3b", "custom:mine"])


class AutoActionsOff(Runtime):
    SETTINGS = {"auto_actions": False}      # Runtime switches the attitude check off too

    async def test_no_decision_pass_but_action_run_still_works(self):
        await self.declare(SIT, WAVE)
        await self.rt.say("Please sit down for a moment.")
        await self.settle()
        self.assertEqual(self.client.frames("action"), [])
        self.assertEqual(list(self.llm.completions), [])    # no decision request at all
        self.assertEqual(self.roles(), ["user", "char"])
        await self.rt.run_action("sit_down")
        await self.settle()
        self.assertEqual([a["name"] for a in self.client.frames("action")], ["sit_down"])


class AutoActionsOn(Runtime):
    async def test_the_pass_runs_by_default(self):
        await self.declare(SIT, WAVE)
        await self.rt.say("Please sit down for a moment.")
        await self.settle()
        self.assertEqual([a["name"] for a in self.client.frames("action")], ["sit_down"])


class SpeechOff(Chat):
    SETTINGS = {"tts": False, "playback_grace": 0.05}

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.voice = Voice()
        self.hub.voice = self.voice
        self.client.audio = True

    async def test_replies_are_text_only(self):
        self.assertFalse(self.hub.speaks)
        await self.rt.say("Hello there.")
        await self.settle()
        self.assertEqual(self.voice.calls, [])
        chunks = self.client.frames("reply.chunk")
        self.assertTrue(chunks)
        self.assertTrue(all(c.get("audio") is None for c in chunks))
        self.assertEqual(self.client.frames("reply.end")[-1]["type"], "reply.end")

    async def test_one_off_speech_is_refused(self):
        with self.assertRaises(VoiceError) as e:
            await self.hub.speak("Hello there.", self.character)
        self.assertIn("PARLEY_TTS=off", str(e.exception))
        self.assertEqual(self.voice.calls, [])


class SpeechOn(Chat):
    SETTINGS = {"playback_grace": 0.05}

    async def test_replies_are_spoken_by_default(self):
        self.hub.voice = voice = Voice()
        self.client.audio = True
        self.assertTrue(self.hub.speaks)
        await self.rt.say("Hello there.")
        await self.settle()
        self.assertTrue(voice.calls)


class OwnModel(Runtime):
    """The chat's view of a card's own model with the switch on and off."""

    def with_model(self, model):
        card = dict(self.rt.card)
        card["extensions"] = {"parley": {"model": model}}
        self.rt.character = dict(self.rt.character, card=card)

    async def test_the_switch_decides_whether_the_card_counts(self):
        self.with_model(OTHER)
        self.assertEqual(self.rt.own_model(), OTHER)
        self.settings.character_models = False
        self.assertEqual(self.rt.own_model(), "")


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Reported(RouterBase):
    async def hello(self):
        ws = await self.http.ws_connect(self.base + "/ws")
        await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2, "capabilities": {}})
        welcome = await self.recv(ws)
        self.assertEqual(welcome["type"], "welcome")
        self.lists = await self.recv(ws)
        await self.recv(ws)                             # models
        return ws, welcome

    async def test_welcome_and_info_say_what_is_on(self):
        await self.start(character_models=False, auto_actions=False, links='[{"label": "Logs", "url": "http://10.0.0.5/"}]')
        await self.loaded()
        ws, welcome = await self.hello()
        expected = {"hosted_models": False, "character_models": False, "tts": True, "stt": True, "summary": True,
                    "auto_actions": False, "attitude": True}
        self.assertEqual(welcome["features"], expected)
        async with self.http.get(self.base + "/api/info") as r:
            info = await r.json()
        self.assertEqual(info["features"], expected)
        self.assertEqual(info["links"], [{"label": "Logs", "url": "http://10.0.0.5/"}])
        self.assertTrue(all(h["enabled"] is False for h in info["hosted"]))
        await ws.close()

    async def test_a_character_model_is_refused_while_off(self):
        await self.start(character_models=False)
        await self.loaded()
        ws, _ = await self.hello()
        wren = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "character.update", "id": wren, "fields": {"model": OTHER}})
        err, _ = await self.until(ws, lambda m: m["type"] in ("character", "error"))
        self.assertEqual((err["type"], err["code"]), ("error", "feature_off"))
        self.assertIn("PARLEY_CHARACTER_MODELS=on", err["text"])
        await ws.send_json({"type": "character.update", "id": wren, "fields": {"model": None}})
        ok, _ = await self.until(ws, lambda m: m["type"] in ("character", "error"))
        self.assertEqual(ok["type"], "character")      # clearing one is always allowed
        self.assertIsNone(ok["character"]["model"])
        await ws.close()


if __name__ == "__main__":
    unittest.main()
