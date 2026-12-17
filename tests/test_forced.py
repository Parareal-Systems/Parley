"""Forced lines and reply profiles (docs/PROTOCOL.md, Turns): the event routes `say` and `narrate`
(the character or the narrator speaks a line, word for word or written by the fake LLM from a
one-off instruction that is never stored), urgent lines that cut in and others that wait for the
turn, the narrator's voice, and the per-chat reply profile that spaces event replies. Driven
through turns.ChatRuntime with a stand-in connection and a stand-in voice service, so it runs on
a bare host Python; test_protocol.py and test_tts_pipeline.py cover the frames over the wire.
"""
import asyncio
import json
import time
import unittest
from unittest import mock

import support  # noqa: F401  (makes the brain importable)

from parley import config
from parley.prompt import DEFAULT_INSTRUCTION, NARRATE_MARK, SAY_MARK, TAIL_MARK, macros
from parley.turns import NARRATOR, ProtocolError
from test_actions import WAVE, Client, Runtime


class Voice:
    """The voice service as the turn engine sees it: every line takes `seconds` to speak."""

    def __init__(self, seconds=0.05):
        self.seconds = seconds
        self.calls = []             # (text, params)

    async def synthesize(self, text, params):
        self.calls.append((text, dict(params)))
        return f"{len(self.calls):032x}", self.seconds

    def voices_for(self, words):
        return {p.get("voice") for text, p in self.calls if words in text}


class Chat(Runtime):
    async def settle(self, rt=None, timeout=5.0):
        """Until nothing runs or waits: no turn, no line or event waiting, no decision pass."""
        rt = rt or self.rt
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await asyncio.sleep(0.01)
            if rt.idle and rt.state == "idle":
                return
        self.fail("the chat did not settle")

    async def until(self, condition, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                self.fail("timed out")
            await asyncio.sleep(0.01)

    def messages(self):
        return self.store.list_messages(self.chat["id"])

    def kinds(self):
        return [m["kind"] for m in self.client.frames("reply.start")]


class ForcedLines(Chat):
    """An audio client is attached, so every turn is voiced (by the stand-in voice)."""
    SETTINGS = {"playback_grace": 0.05, "default_voice": "Ana Florence", "narrator_voice": "clone: narrator.wav"}

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.voice = Voice()
        self.hub.voice = self.voice
        self.client.audio = True

    async def test_an_exact_say_is_spoken_word_for_word(self):
        await self.rt.event("say", "Welcome in, {{user}}! The kettle is on.", exact=True, source="studio")
        await self.settle()
        start = self.client.frames("reply.start")[-1]
        self.assertEqual((start["speaker"], start["role"], start["kind"]), ("Wren", "main", "say"))
        self.assertEqual(self.client.frames("reply.end")[-1]["text"], "Welcome in, Sam! The kettle is on.")
        msg = self.messages()[-1]
        self.assertEqual((msg["role"], msg["sender"], msg["text"], msg["meta"]["kind"]),
                         ("char", "Wren", "Welcome in, Sam! The kettle is on.", "say"))
        self.assertEqual((len(self.llm.requests), len(self.llm.completions)), (0, 0))   # no LLM at all
        self.assertEqual({p.get("voice") for _, p in self.voice.calls}, {"Ana Florence"})  # the character's voice

    async def test_a_prompted_say_follows_a_one_off_instruction_that_is_not_stored(self):
        await self.rt.say("Hello!")
        await self.settle()
        await self.rt.event("say", "the new seedlings in the window")
        await self.settle()
        self.assertEqual(self.kinds(), ["reply", "say"])
        request = self.llm.requests[-1]["messages"]
        tail = request[-1]["content"]
        self.assertTrue(tail.startswith(TAIL_MARK))         # the instruction is in the volatile tail only ...
        self.assertIn(f"Wren {SAY_MARK}, in their own words: the new seedlings in the window", tail)
        self.assertLess(tail.index(SAY_MARK), tail.index(macros(DEFAULT_INSTRUCTION, "Wren", "Sam")))
        self.assertFalse(any(SAY_MARK in m["content"] for m in request[:-1]))     # ... so the cached prefix holds
        msgs = self.messages()
        self.assertEqual([m["role"] for m in msgs], ["user", "char", "char"])
        self.assertIn("about the new seedlings in the window", msgs[-1]["text"])
        self.assertEqual(msgs[-1]["meta"]["kind"], "say")
        self.assertFalse(any(SAY_MARK in m["text"] for m in msgs))           # ... and it is not history
        await self.rt.say("Tell me more.")
        await self.settle()
        self.assertNotIn(SAY_MARK, json.dumps(self.llm.requests[-1]["messages"]))

    async def test_a_prompted_say_gets_a_decision_pass_and_a_narration_does_not(self):
        await self.declare(dict(WAVE, once=False))
        await self.rt.event("say", "how to wave hello")
        await self.settle()
        self.assertEqual(len(self.llm.completions), 1)
        self.assertEqual(self.client.frames("action")[-1]["name"], "wave")
        await self.rt.event("narrate", "Sam starts to wave")                # "wave" is in the narration too
        await self.settle()
        self.assertEqual(self.kinds(), ["say", "narration"])
        self.assertEqual(len(self.llm.completions), 1)                       # no pass after a narration
        self.assertEqual(len(self.client.frames("action")), 1)

    async def test_an_exact_narration(self):
        await self.rt.event("narrate", "Rain starts to drum on the glass roof. {{char}} looks up.", exact=True)
        await self.settle()
        start = self.client.frames("reply.start")[-1]
        self.assertEqual((start["speaker"], start["role"], start["kind"]), (NARRATOR, "narrator", "narration"))
        self.assertEqual(self.client.frames("reply.end")[-1]["speaker"], "Narrator")
        states = [(m["state"], m["speaker"]) for m in self.client.frames("state")]
        self.assertEqual(states, [("speaking", "Narrator"), ("idle", None)])     # no LLM, so no thinking
        msg = self.messages()[-1]
        self.assertEqual((msg["role"], msg["sender"], msg["text"], msg["meta"]["kind"]),
                         ("narration", "Narrator", "Rain starts to drum on the glass roof. Wren looks up.", "narration"))
        self.assertEqual(msg["heard_text"], msg["text"])
        self.assertEqual(len(self.llm.requests), 0)
        self.assertEqual({p.get("voice") for _, p in self.voice.calls}, {"clone: narrator.wav"})

    async def test_a_generated_narration(self):
        await self.declare(dict(WAVE, once=False))
        await self.rt.say("Shall we go outside?")
        await self.settle()
        completions = len(self.llm.completions)
        await self.rt.event("narrate", "Sam opens the door to the garden")
        await self.settle()
        self.assertEqual(self.kinds(), ["reply", "narration"])
        request = self.llm.requests[-1]["messages"]
        tail = request[-1]["content"]
        self.assertIn(f"{NARRATE_MARK} in one or two sentences, in the third person and the present tense: "
                      "Sam opens the door to the garden", tail)
        self.assertNotIn(macros(DEFAULT_INSTRUCTION, "Wren", "Sam"), tail)     # the narrator's closing replaces it
        self.assertFalse(any(NARRATE_MARK in m["content"] for m in request[:-1]))
        self.assertIn(("thinking", "Narrator"), [(m["state"], m["speaker"]) for m in self.client.frames("state")])
        msg = self.messages()[-1]
        self.assertEqual((msg["role"], msg["sender"], msg["meta"]["kind"]), ("narration", "Narrator", "narration"))
        self.assertEqual(msg["text"], "The narrator tells of Sam opens the door to the garden. "
                                      "Everything in the room goes quiet for a moment.")   # two sentences of three
        self.assertEqual(len(msg["meta"]["chunks"]), 2)
        self.assertTrue(msg["meta"]["limited"])
        self.assertFalse(any(NARRATE_MARK in m["text"] for m in self.messages()))
        self.assertEqual(len(self.llm.completions), completions)               # no decision pass
        self.assertEqual(self.voice.voices_for("narrator tells"), {"clone: narrator.wav"})
        self.assertEqual(self.voice.voices_for("You said"), {"Ana Florence"})
        # The next prompt has it as the narrator's line, on the user's side, never as the character's
        await self.rt.say("Lovely.")
        await self.settle()
        prompt = self.llm.requests[-1]["messages"]
        self.assertIn("(Narrator: The narrator tells of Sam opens the door to the garden. Everything in the room "
                      "goes quiet for a moment.)\n\nLovely.", prompt[-1]["content"])
        self.assertFalse(any("narrator tells" in m["content"] for m in prompt if m["role"] == "assistant"))

    async def test_the_narrator_voice(self):
        card = dict(self.character["card"], extensions={"parley": {"voice": "Claribel Dervla", "language": "de",
                                                                   "rate": 2}})
        self.rt.character = dict(self.character, card=card)
        self.assertEqual(self.rt.voice_settings("reply"), {"voice": "Claribel Dervla", "rate": "2", "language": "de"})
        self.assertEqual(self.rt.voice_settings("narration"), {"voice": "clone: narrator.wav", "language": "de"})
        self.settings.narrator_voice = ""                                     # none: the default voice
        self.assertEqual(self.rt.voice_settings("narration"), {"voice": "Ana Florence", "language": "de"})
        self.settings.default_voice = ""                                      # nor that: the voice service's own
        self.assertEqual(self.rt.voice_settings("narration"), {"language": "de"})

    async def test_a_line_waits_for_the_turn_and_a_newer_one_replaces_it(self):
        await self.rt.say("Tell me about ferns.")
        await self.rt.event("narrate", "A bell rings.", exact=True)          # the reply's turn is running
        await self.rt.event("narrate", "A second bell rings, louder.", exact=True)
        self.assertEqual(self.rt.forced["text"], "A second bell rings, louder.")
        await self.settle()
        self.assertEqual(self.kinds(), ["reply", "narration"])
        self.assertEqual(self.client.frames("reply.cancel"), [])            # the reply was not cut short
        msgs = self.messages()
        self.assertEqual([m["role"] for m in msgs], ["user", "char", "narration"])
        self.assertEqual(msgs[-1]["text"], "A second bell rings, louder.")
        self.assertNotIn("cancelled", msgs[1]["meta"])

    async def test_an_urgent_line_cuts_in(self):
        self.voice.seconds = 0.5                                             # the reply speaks for a while
        await self.rt.say("Tell me a story.")
        await self.rt.event("narrate", "A bell rings.", exact=True)          # waits for the turn ...
        await self.until(lambda: self.client.frames("reply.end"))           # ... which is now being spoken
        await self.rt.event("say", "Oh! Mind the step!", exact=True, priority="urgent")
        await self.settle()
        self.assertEqual(self.kinds(), ["reply", "say"])                     # the waiting line went too
        first = self.client.frames("reply.start")[0]["message_id"]
        self.assertEqual([m["message_id"] for m in self.client.frames("reply.cancel")], [first])
        msgs = self.messages()
        self.assertEqual([m["role"] for m in msgs], ["user", "char", "char"])
        self.assertTrue(msgs[1]["meta"]["interrupted"])                      # cut back to what was heard
        self.assertEqual((msgs[2]["text"], msgs[2]["meta"]["kind"]), ("Oh! Mind the step!", "say"))

    async def test_interrupt_drops_a_waiting_line(self):
        await self.rt.say("Tell me about ferns.")
        await self.rt.event("say", "the watering schedule")
        self.assertIsNotNone(self.rt.forced)
        await self.rt.interrupt()
        await self.settle()
        self.assertNotIn("say", self.kinds())
        self.assertFalse([m for m in self.messages() if m["meta"].get("kind") == "say"])

    async def test_held_react_events_follow_the_line(self):
        await self.rt.say("Tell me about ferns.")
        await self.rt.event("react", "Sam taps the counter.", source="test")
        await self.rt.event("narrate", "The shop bell rings.", exact=True)
        await self.settle()
        self.assertEqual(self.kinds(), ["reply", "narration", "react"])

    async def test_a_message_without_a_reply_lets_a_waiting_line_start(self):
        await self.rt.say("Tell me about ferns.")
        await self.rt.event("narrate", "The shop bell rings.", exact=True)
        await self.rt.say("Never mind.", reply=False)
        await self.settle()
        msgs = self.messages()
        self.assertEqual((msgs[-2]["role"], msgs[-2]["text"]), ("user", "Never mind."))
        self.assertEqual((msgs[-1]["role"], msgs[-1]["text"]), ("narration", "The shop bell rings."))

    async def test_a_late_playback_report_reaches_a_narration(self):
        await self.rt.event("narrate", "The shop bell rings twice.", exact=True)
        await self.settle()
        msg = self.messages()[-1]
        self.assertEqual(msg["heard_text"], "The shop bell rings twice.")
        await self.rt.playback(msg["id"], 0, "skipped")                     # after the turn: still accepted
        self.assertEqual(self.store.get_message(msg["id"])["heard_text"], "")


class Profiles(Chat):
    SETTINGS = {"react_gap": -1}            # from the profile

    async def test_the_chat_profile_and_its_gap(self):
        self.assertEqual((self.rt.profile, self.rt.react_gap), ("balanced", 8.0))      # the server's
        await self.rt.set_profile("talkative")
        self.assertEqual(self.client.frames("profile"), [{"type": "profile", "profile": "talkative"}])
        self.assertEqual(self.store.get_chat(self.chat["id"])["profile"], "talkative")
        self.assertEqual((self.rt.profile, self.rt.react_gap), ("talkative", 3.0))
        with self.assertRaises(ProtocolError) as cm:
            await self.rt.set_profile("chatty")
        self.assertEqual(cm.exception.code, "bad_request")
        self.settings.react_gap = 0.5                                     # an explicit gap wins over any profile
        self.assertEqual(self.rt.react_gap, 0.5)
        self.settings.react_gap = -1
        # the chat keeps it: a runtime made later (the chat resumed) reads it from the store
        await self.hub.detach(self.rt, self.client)
        rt = self.hub.attach(self.store.get_chat(self.chat["id"]), self.character, Client())
        self.assertEqual(rt.profile, "talkative")

    async def test_event_replies_are_spaced_by_the_chats_profile(self):
        with mock.patch.dict(config.PROFILES, {"quiet": 30.0, "talkative": 0.2}):
            await self.rt.set_profile("quiet")
            await self.rt.event("react", "Sam waves.", source="test")
            await self.settle()
            self.assertEqual(self.kinds(), ["react"])
            await self.rt.event("react", "Sam waves again.", source="test")
            await asyncio.sleep(0.4)
            self.assertEqual(self.kinds(), ["react"])                         # quiet: 30 s between them
            await self.rt.set_profile("talkative")                           # the waiting event takes the new gap
            await self.settle()
            self.assertEqual(self.kinds(), ["react", "react"])


if __name__ == "__main__":
    unittest.main()
