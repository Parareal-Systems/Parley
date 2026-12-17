"""Group chats (docs/PROTOCOL.md, Group chats): every character the chat's bindings name speaks.
Who answers a line (named, or picked by the model), follow-ups, voices, roles on events and actions,
attitude and the repeat guard per character. Driven through turns.ChatRuntime with a stand-in connection, a stand-in voice
service and the fake LLM, so it runs on a bare host Python; test_prompt.py covers the group
prompt and test_protocol.py the frames over the wire.
"""
import json
import unittest
from unittest import mock

import support  # noqa: F401  (makes the brain importable)

from parley import group as grp
from parley.sse import LLMError
from parley.attitude import ATTITUDE_MARK
from parley.cards import normalize
from parley.prompt import FOLLOW_MARK, OWN_WORDS_MARK, TAIL_MARK
from parley.turns import FOLLOW_UP, ProtocolError
from test_forced import Chat, Voice
from test_repeats import Scripted

ADA = {"spec": "chara_card_v2", "data": {
    "name": "Ada", "description": "{{char}} runs the bakery next door and comes over for tea.",
    "first_mes": "Is the kettle on?", "extensions": {"parley": {"voice": "Claribel Dervla"}}}}


class Pick(unittest.TestCase):
    MEMBERS = [("Wren", {"description": "{{char}} runs a small plant shop."}), ("Ada", {"personality": "brisk"}),
               ("Bea \"B\"", {})]

    def test_the_request(self):
        text = grp.pick_messages("Sam", self.MEMBERS, ["Sam: hi", "Wren: Hello!"], "Wren", "And yours?")[0]["content"]
        self.assertTrue(text.startswith(grp.PICK_MARK + ' Sam is talking with Wren, Ada and Bea "B".'))
        for part in ("- Wren: Wren runs a small plant shop.", "- Ada: brisk", '- Bea "B"\n', "Sam: hi\nWren: Hello!",
                     "Wren spoke last.", grp.LINE_MARK + "\nAnd yours?", '(Wren, Ada or Bea "B"), the name only:'):
            self.assertIn(part, text)

    def test_grammar_and_answers(self):
        names = ["Wren", "Ada", 'Bea "B"']
        self.assertEqual(grp.grammar(names), 'root ::= "Wren" | "Ada" | "Bea \\"B\\""')
        for answer, name in (("Ada", "Ada"), (" ada.", "Ada"), ("I think Wren should, or Ada", "Wren"),
                             ('Bea "B"', 'Bea "B"'), ("nobody", None), ("", None)):
            self.assertEqual(grp.parse(answer, names), name, answer)


class GroupChat(Chat):
    """Wren (role main) and Ada (role side) in one chat, an audio client and a stand-in voice."""
    SETTINGS = {"playback_grace": 0.05, "default_voice": "Ana Florence"}

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.voice = Voice()
        self.hub.voice = self.voice
        self.client.audio = True
        self.ada = self.store.add_character(normalize(ADA), "json")
        await self.hub.detach(self.rt, self.client)
        self.chat = self.store.create_chat(self.character["id"], [
            {"role": "main", "character_id": self.character["id"], "target": "avatar-1"},
            {"role": "side", "character_id": self.ada["id"], "target": "avatar-2"}])
        self.rt = self.hub.attach(self.chat, self.character, self.client)

    async def turn(self, text):
        await self.rt.say(text)
        await self.settle()

    def starts(self):
        return [(m["speaker"], m["role"], m["kind"]) for m in self.client.frames("reply.start")]

    def chunks_of(self, message_id):
        return [c["text"] for c in self.client.frames("reply.chunk") if c["message_id"] == message_id]

    def tail(self, request=-1):
        content = self.llm.requests[request]["messages"][-1]["content"]
        return content[content.index(TAIL_MARK):]


class Group(GroupChat):
    async def test_the_user_picks_who_answers(self):
        self.assertEqual([c["name"] for c in self.rt.cast], ["Wren", "Ada"])
        await self.turn("Ada, how is the bakery?")
        await self.turn("And the bread?")                   # nobody named: whoever spoke last
        await self.turn("What do you think, wren?")
        self.assertEqual(self.starts(), [("Ada", "side", "reply"), ("Ada", "side", "reply"),
                                         ("Wren", "main", "reply")])
        self.assertEqual([m["sender"] for m in self.messages() if m["role"] == "char"], ["Ada", "Ada", "Wren"])
        self.assertIn("Reply as Ada", self.tail(0))
        self.assertIn("Reply as Wren", self.tail(-1))

    async def test_the_model_picks_who_answers_a_line_that_names_nobody(self):
        await self.turn("Wren, hello.")                     # named: no pick
        self.assertFalse(any(grp.PICK_MARK in c["messages"][-1]["content"] for c in self.llm.completions))
        await self.turn("Is the bakery busy today?")        # the fake picks Ada: "bakery" is in her line
        request = self.llm.completions[-1]
        self.assertIn(grp.PICK_MARK, request["messages"][-1]["content"])
        self.assertIn("Wren spoke last.", request["messages"][-1]["content"])
        self.assertEqual((request["grammar"], request["max_tokens"]), (grp.grammar(["Wren", "Ada"]), grp.MAX_TOKENS))
        self.assertEqual(self.starts()[-1], ("Ada", "side", "reply"))
        states = [(m["state"], m["speaker"]) for m in self.client.frames("state")][-4:]
        self.assertEqual(states, [("thinking", "Wren"), ("thinking", "Ada"), ("speaking", "Ada"), ("idle", None)])
        await self.turn("And how are you?")                 # nothing in common: whoever spoke last
        self.assertEqual(self.starts()[-1][0], "Ada")
        await self.rt.event("react", "A customer asks about plant shop prices.")
        await self.settle()
        self.assertEqual(self.starts()[-1], ("Wren", "main", "react"))      # events are picked for too

    async def test_a_short_line_goes_to_whoever_spoke_last(self):
        await self.turn("Ada, tell me about the storm of 1987.")
        picks = len(self.llm.completions)
        await self.turn("And then?")
        await self.turn("Why that one?")
        self.assertEqual([s[0] for s in self.starts()], ["Ada", "Ada", "Ada"])
        self.assertEqual(len(self.llm.completions), picks)  # no pick for a short line
        await self.turn("Who of you likes the rain best?")
        request = self.llm.completions[-1]["messages"][-1]["content"]
        self.assertIn("Who is here:\n- Ada", request)     # whoever spoke last is listed first
        self.assertIn("(Ada or Wren)", request)

    async def test_a_reply_that_begins_as_another_characters_line(self):
        self.llm = self.rt.llm = Scripted("Wren: Oh, I just thought of something.", "I brought scones today.",
                                          "[happy] Wren: Shall I put the kettle on?", "Wren: Hm. Kettle, then.")
        await self.turn("Ada, what did you bring?")         # Wren's line first: written again
        msg = self.messages()[-1]
        self.assertEqual((msg["sender"], msg["text"], msg["meta"].get("wrong_speaker")),
                         ("Ada", "I brought scones today.", True))
        self.assertIn(OWN_WORDS_MARK, self.tail())
        self.assertEqual(self.chunks_of(msg["id"]), ["I brought scones today."])
        await self.turn("Ada, and now?")                    # twice: the name is cut
        msg = self.messages()[-1]
        self.assertEqual((msg["text"], msg["heard_text"]), ("Hm. Kettle, then.", "Hm. Kettle, then."))
        self.assertEqual(self.chunks_of(msg["id"]), ["Hm. Kettle, then."])
        self.assertNotIn("Wren", json.dumps([c["text"] for c in self.client.frames("reply.chunk")
                                             if c["message_id"] in (msg["id"], msg["id"] - 2)]))

    async def test_without_a_usable_pick_whoever_spoke_last_answers(self):
        await self.turn("Ada, hello.")
        with mock.patch.object(grp, "PICK_TIMEOUT", 0.05):
            self.llm.complete_delay = 2.0                   # too slow
            await self.turn("Is the plant shop open?")
        self.llm.complete_delay = None
        with mock.patch.object(type(self.llm), "pick", staticmethod(lambda request: "Someone else")):
            await self.turn("Is the plant shop open?")
        async def broken(*args, **kwargs):
            raise LLMError("no")
        with mock.patch.object(self.llm, "complete", broken):
            await self.turn("Is the plant shop open?")
        self.assertEqual([s[0] for s in self.starts()], ["Ada"] * 4)

    async def test_the_first_word_of_a_name_calls_too(self):
        captain = self.store.add_character(normalize({"name": "The Captain"}), "json")
        robin = self.store.add_character(normalize({"name": "Robin Ashby"}), "json")
        self.rt.others += [captain, robin]
        self.assertEqual(self.rt.named("Morning, robin!")["name"], "Robin Ashby")
        self.assertEqual(self.rt.named("Is the captain in?"), captain)
        self.assertIsNone(self.rt.named("Read me the news."))           # "the" alone calls nobody
        self.assertEqual(self.rt.named("Ada and Wren, sit down")["name"], "Ada")    # the first one named

    async def test_a_reply_that_names_another_character_gets_one_follow_up(self):
        await self.turn("Hi Wren, is Ada coming over?")     # Wren is named first; her reply repeats both names
        self.assertEqual(self.starts(), [("Wren", "main", "reply"), ("Ada", "side", FOLLOW_UP)])
        self.assertIn(f"Ada {FOLLOW_MARK} Wren just said.", self.tail())
        self.assertIn("Let me add to what Wren said.", self.messages()[-1]["text"])    # the fake LLM's follow-up
        self.assertNotIn(FOLLOW_MARK, json.dumps([m["text"] for m in self.messages()]))    # never stored
        self.assertEqual(len(self.llm.requests), 2)         # a follow-up is never followed up
        await self.turn("Thanks, both of you.")             # Ada spoke last
        self.assertEqual(self.starts()[-1], ("Ada", "side", "reply"))

    async def test_no_follow_up_while_the_user_is_talking(self):
        self.client.hearing = lambda: True
        await self.turn("Hi Wren, is Ada coming over?")
        self.assertEqual(self.starts(), [("Wren", "main", "reply")])

    async def test_input_drops_a_waiting_follow_up(self):
        self.rt._schedule_follow({"who": self.ada, "after": "Wren"})
        await self.rt.interrupt()
        await self.settle()
        self.assertEqual(self.starts(), [])

    async def test_each_character_speaks_in_their_own_voice(self):
        await self.turn("Ada, hello.")
        await self.turn("Wren, hello.")
        self.assertEqual(self.voice.voices_for("Ada, hello"), {"Claribel Dervla"})
        self.assertEqual(self.voice.voices_for("Wren, hello"), {"Ana Florence"})

    async def test_one_prompt_whoever_speaks(self):
        await self.turn("Ada, how is the bakery?")
        await self.turn("Wren, and the shop?")
        await self.rt.say("So, who wants tea?", reply=False)
        wren, ada = self.rt.build_prompt(who=self.character), self.rt.build_prompt(who=self.ada)
        self.assertEqual(wren.messages[:-1], ada.messages[:-1])
        w, a = wren.messages[-1]["content"], ada.messages[-1]["content"]
        self.assertEqual(w[:w.index(TAIL_MARK)], a[:a.index(TAIL_MARK)])
        self.assertIn("Reply as Ada", a)
        text = json.dumps(ada.messages)
        for part in ("You play Wren and Ada", "## Wren", "## Ada", "Ada runs the bakery", "Ada: ", "Wren: "):
            self.assertIn(part, text)
        self.assertEqual(ada.stats["speaker"], "Ada")
        stops = self.llm.requests[0]["stop"]                # Ada's reply: Wren's name ends it, not her own
        self.assertIn("\nWren:", stops)
        self.assertNotIn("\nAda:", stops)

    async def test_events_and_lines_by_role(self):
        await self.rt.event("react", "The door bell rings.", role="side")
        await self.settle()
        await self.rt.event("say", "Fresh bread for everyone, {{user}}!", exact=True, role="side")
        await self.settle()
        await self.rt.event("say", "Welcome in!", exact=True)                # no role: the main character
        await self.settle()
        self.assertEqual(self.starts(), [("Ada", "side", "react"), ("Ada", "side", "say"), ("Wren", "main", "say")])
        self.assertEqual(self.messages()[-2]["text"], "Fresh bread for everyone, Sam!")
        with self.assertRaises(ProtocolError):
            await self.rt.event("react", "Someone waves.", role="nobody")

    async def test_actions_by_role(self):
        await self.declare({"name": "knead", "description": "Knead the dough.", "role": "side"},
                           {"name": "wave", "description": "Wave at {{user}}."})
        await self.turn("Ada, will you knead the dough?")
        self.assertEqual([(a["name"], a["role"]) for a in self.client.frames("action")], [("knead", "side")])
        await self.turn("Wren, you knead it.")
        self.assertNotIn("knead:", self.llm.completions[-1]["messages"][-1]["content"])    # not Wren's to do
        self.assertEqual(len(self.client.frames("action")), 1)
        with self.assertRaises(ProtocolError):
            await self.declare({"name": "fly", "description": "Fly away.", "role": "nobody"})

    async def test_repeats_count_per_character(self):
        self.llm = self.rt.llm = Scripted("Lovely weather for baking.", "Lovely weather for baking.",
                                          "Lovely weather for baking.", "The oven is warming up.")
        await self.turn("Wren?")
        await self.turn("Ada?")                             # what Wren said: not Ada's repeat
        self.assertNotIn("repeat", self.messages()[-1]["meta"])
        await self.turn("Ada, again?")                      # her own line again: written anew
        msg = self.messages()[-1]
        self.assertEqual((msg["sender"], msg["text"], msg["meta"].get("repeat")),
                         ("Ada", "The oven is warming up.", True))

    async def test_regenerate_and_continue_keep_the_speaker(self):
        await self.turn("Ada, hello.")
        await self.rt.command("regenerate")
        await self.settle()
        await self.rt.command("continue")
        await self.settle()
        self.assertEqual([s[0] for s in self.starts()], ["Ada", "Ada", "Ada"])

    async def test_a_deleted_character_leaves_the_chat(self):
        await self.hub.end_character(self.ada["id"], "deleted")
        self.assertEqual(self.rt.cast, [self.character])
        await self.turn("Ada, are you there?")
        self.assertEqual(self.starts(), [("Wren", "main", "reply")])

    async def test_an_edited_character_is_used_from_the_next_turn(self):
        edited = dict(self.ada, card=dict(self.ada["card"], name="Ada", extensions={"parley": {"voice": "Daisy"}}))
        self.hub.character_changed(edited)
        await self.turn("Ada, hello.")
        self.assertEqual(self.voice.voices_for("Ada, hello"), {"Daisy"})


class GroupAttitude(GroupChat):
    """Attitude in a group chat: each character's own, checked after their own replies."""
    SETTINGS = dict(GroupChat.SETTINGS, attitude=True)

    async def test_each_character_has_their_own(self):
        await self.turn("Ada, thank you so much.")
        frame = self.client.frames("attitude")[-1]
        self.assertEqual((frame["role"], frame["name"], frame["score"]), ("side", "Ada", 14))
        self.assertEqual((self.rt.attitude().score, self.rt.attitude(self.ada).score), (0, 14))
        meta = self.messages()[-1]["meta"]
        self.assertEqual((meta["attitudes"][str(self.ada["id"])]["score"], meta.get("attitude")), (14, None))
        tail = lambda who: self.rt.build_prompt(who=who).messages[-1]["content"]   # noqa: E731
        self.assertIn("Ada is warming to Sam", tail(self.ada))
        self.assertNotIn("warming", tail(self.character))
        await self.turn("Wren, I hate this shop.")
        frame = self.client.frames("attitude")[-1]
        self.assertEqual((frame["role"], frame["name"]), ("main", "Wren"))
        self.assertLess(frame["score"], 0)
        self.assertEqual(self.rt.attitude(self.ada).score, 14)
        await self.rt.set_attitude(-50, role="side")
        self.assertEqual((self.client.frames("attitude")[-1]["name"], self.rt.attitude(self.ada).score), ("Ada", -50))
        with self.assertRaises(ProtocolError):
            await self.rt.set_attitude(10, role="nobody")
        self.assertEqual([(a["name"], a["role"]) for a in self.rt.inspect()["attitudes"]],
                         [("Wren", "main"), ("Ada", "side")])
        sent = len(self.client.frames("attitude"))
        await self.rt.command("rollback")                   # takes back Wren's check and Ada's setting
        await self.settle()
        frames = self.client.frames("attitude")[sent:]
        self.assertEqual([(f["name"], f["score"]) for f in frames], [("Wren", 0), ("Ada", 14)])
