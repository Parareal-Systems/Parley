"""Reply loops (docs/ARCHITECTURE.md, Turns and events, Repeats): a reply that is one of the
character's last few lines again, or the start of one, is held back and written again once with a
note that asks for new words; a reply that only starts like one goes out as usual. Driven through
turns.ChatRuntime with a stand-in connection, a stand-in voice service and a scripted fake LLM, so
it runs on a bare host Python. test_prompt.py covers the repeats left out of the prompt's history.
"""
import json

import support  # noqa: F401  (makes the brain importable)

from parley.fakellm import FakeLLM
from parley.prompt import REPEAT_MARK, REPEAT_WINDOW, TAIL_MARK
from test_forced import Chat, Voice

LOOP = "Well, well, look who it is."


class Scripted(FakeLLM):
    """The fake LLM, but its replies come from a list while the list lasts."""

    def __init__(self, *replies):
        super().__init__(delay=0.001)
        self.replies = list(replies)

    def reply_for(self, messages):
        return self.replies.pop(0) if self.replies else super().reply_for(messages)


class Repeats(Chat):
    SETTINGS = {"playback_grace": 0.05}

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.voice = Voice()
        self.hub.voice = self.voice
        self.client.audio = True

    def script(self, *replies):
        self.llm = self.rt.llm = Scripted(*replies)

    async def turn(self, text):
        await self.rt.say(text)
        await self.settle()
        return self.messages()[-1]

    def chunks_of(self, message_id):
        return [c["text"] for c in self.client.frames("reply.chunk") if c["message_id"] == message_id]

    async def test_a_repeat_is_written_again_with_a_note_and_never_sent(self):
        self.script(f"[happy] {LOOP} You came back.", "Hm. Nice weather today, isn't it?", f"[happy] {LOOP}",
                    "Fine, the kettle has just boiled, sit down.")
        await self.turn("Hello!")
        await self.turn("Yes, it is.")
        msg = await self.turn("What now?")
        self.assertEqual(msg["text"], "Fine, the kettle has just boiled, sit down.")
        self.assertTrue(msg["meta"]["repeat"])
        self.assertEqual(self.chunks_of(msg["id"]), ["Fine, the kettle has just boiled, sit down."])
        self.assertEqual(sum(m["text"] == "Fine, the kettle has just boiled, sit down."
                             for m in self.client.frames("reply.end")), 1)
        self.assertEqual(len([s for s in self.client.frames("reply.start") if s["message_id"] == msg["id"]]), 1)
        self.assertEqual(len(self.llm.requests), 4)
        first, again = self.llm.requests[-2]["messages"], self.llm.requests[-1]["messages"]
        self.assertNotIn(REPEAT_MARK, json.dumps(first))
        tail = again[-1]["content"]
        self.assertIn(REPEAT_MARK, tail[tail.index(TAIL_MARK):])        # in the volatile tail only
        self.assertFalse(any(REPEAT_MARK in m["content"] for m in again[:-1]))
        self.assertFalse(any(REPEAT_MARK in m["text"] for m in self.messages()))   # and never stored
        self.assertNotIn(LOOP, " ".join(c["text"] for c in self.client.frames("reply.chunk")
                                        if c["message_id"] == msg["id"]))
        self.assertNotIn("repeat", self.messages()[1]["meta"])
        await self.turn("And then?")
        self.assertNotIn(REPEAT_MARK, json.dumps(self.llm.requests[-1]["messages"]))

    async def test_tags_case_and_punctuation_do_not_hide_a_repeat(self):
        self.script("[happy] Oh, it's YOU again!", "[sad] oh its you again", "Well, hello there, stranger.")
        await self.turn("Hi.")
        msg = await self.turn("Hi again.")
        self.assertEqual(msg["text"], "Well, hello there, stranger.")
        self.assertEqual(len(self.llm.requests), 3)

    async def test_a_reply_that_only_starts_like_a_recent_one_goes_out(self):
        self.script(f"{LOOP} Tea?", f"{LOOP} Coffee this time? I have a new tin.")
        await self.turn("Hello!")
        msg = await self.turn("Hello again!")
        self.assertEqual(msg["text"], f"{LOOP} Coffee this time? I have a new tin.")
        self.assertNotIn("repeat", msg["meta"])
        self.assertEqual(len(self.llm.requests), 2)
        self.assertEqual(" ".join(self.chunks_of(msg["id"])), msg["text"])         # every chunk, in order
        self.assertEqual(msg["heard_text"], msg["text"])
        self.assertEqual(sum(LOOP in text for text, _ in self.voice.calls), 2)     # held, voiced once each

    async def test_the_start_of_a_recent_reply_alone_is_a_repeat(self):
        self.script(f"{LOOP} Come in, it's pouring.", LOOP, "Sit by the radiator, you're soaked.")
        await self.turn("Hello!")
        msg = await self.turn("Thanks.")
        self.assertEqual(msg["text"], "Sit by the radiator, you're soaked.")
        self.assertTrue(msg["meta"]["repeat"])

    async def test_only_one_more_try(self):
        self.script(LOOP, LOOP, LOOP)
        await self.turn("Hello!")
        msg = await self.turn("Hello?")
        self.assertEqual((msg["text"], msg["meta"]["repeat"]), (LOOP, True))
        self.assertEqual(len(self.llm.requests), 3)
        self.assertEqual(self.chunks_of(msg["id"]), [LOOP])

    async def test_only_the_last_few_lines_count(self):
        lines = [f"Line number {i} of the afternoon." for i in range(REPEAT_WINDOW + 1)]
        self.script(*lines, lines[0], lines[2], "Something new to say here.")
        for i in range(REPEAT_WINDOW + 1):
            await self.turn(f"Question {i}?")
        msg = await self.turn("And the first again?")
        self.assertEqual((msg["text"], msg["meta"].get("repeat")), (lines[0], None))    # gone from the window
        msg = await self.turn("And the third?")
        self.assertEqual((msg["text"], msg["meta"].get("repeat")), ("Something new to say here.", True))

    async def test_narration_and_other_speakers_are_not_checked(self):
        self.script(LOOP)
        await self.turn("Hello!")
        self.store.add_message(self.chat["id"], "char", "Robin", "Morning, everyone, morning.")
        self.store.add_message(self.chat["id"], "narration", "Narrator", "The rain goes on and on.")
        self.script("Morning, everyone, morning.")
        msg = await self.turn("Who is that?")
        self.assertNotIn("repeat", msg["meta"])
        self.script("The rain goes on and on.")
        await self.rt.event("narrate", "the rain")
        await self.settle()
        self.assertEqual(len(self.llm.requests), 1)

    async def test_text_only_clients(self):
        self.client.audio = False
        self.script(LOOP, LOOP, "Something else entirely, then.")
        await self.turn("Hello!")
        msg = await self.turn("Hello?")
        self.assertEqual(msg["text"], "Something else entirely, then.")
        self.assertEqual(self.chunks_of(msg["id"]), ["Something else entirely, then."])
        self.assertEqual(self.voice.calls, [])

    async def test_the_fake_llm_finds_new_words(self):
        await self.turn("Hello!")
        msg = await self.turn("Hello!")                 # the same echo: a repeat
        self.assertTrue(msg["meta"]["repeat"])
        self.assertTrue(msg["text"].startswith("[playful] Let me put that another way."))
