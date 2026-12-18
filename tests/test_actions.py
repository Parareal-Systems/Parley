"""Client-declared actions (docs/PROTOCOL.md, Actions): declaring and validating them, when they
are eligible, the decision pass after a reply (with the fake LLM), their effects, `action.run`,
and what happens to them when a client leaves. Driven through turns.ChatRuntime with a stand-in
connection, so it runs on a bare host Python; test_protocol.py covers the frames over the wire.
"""
import asyncio
import tempfile
import time
import unittest

import support  # noqa: F401  (makes the brain importable)

from parley.prompt import estimate_tokens
from parley.actions import (MAX_ACTIONS, ActionError, decision_messages, grammar, listed_actions, parse_action,
                            parse_actions, pick, speech_chunk, stem, stems)
from parley.cards import normalize
from parley.config import Settings
from parley.fakellm import FakeLLM
from parley.store import Store
from parley.turns import Hub, ProtocolError

CARD = {"spec": "chara_card_v2", "data": {"name": "Wren", "description": "{{char}} runs a small plant shop.",
                                          "first_mes": "Hello! Please sit down, I will wave you over."}}
SIT = {"name": "sit_down", "description": "Sit down on the nearest chair.", "when": "!pose.sitting",
       "flags": {"set": [{"name": "pose.sitting", "exclusive": True}]}, "note": "{{char}} sits down."}
WAVE = {"name": "wave", "description": "Wave at {{user}}.", "once": True}
POUR = {"name": "pour_drink", "description": "Pour {{user}} a cup of tea.", "cooldown": 0.4}


class Client:
    """A connection as a ChatRuntime sees it: it keeps every frame it is sent."""

    def __init__(self, name="test@local"):
        self.name = name
        self.audio = False
        self.sent = []

    async def send(self, msg):
        self.sent.append(msg)

    def frames(self, kind):
        return [m for m in self.sent if m["type"] == kind]


class NoModel:
    """models.ModelManager as a turn sees it while a model can answer replies but `ready()` says
    no (for example a GPU hold that began a moment ago)."""

    async def wait_ready(self):
        return "fake-small"

    def ready(self):
        return None


class Runtime(unittest.IsolatedAsyncioTestCase):
    """A chat with Wren on a Hub with the fake LLM, no voice, and one stand-in client."""
    SETTINGS = {}

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        options = dict(env={}, data_dir=self.tmp.name, llm="fake", fake_delay=0.0, user_name="Sam", voice_url="",
                       summary=False, attitude=False, react_window=0.05, react_gap=0)
        options.update(self.SETTINGS)
        self.settings = Settings.load(**options)
        self.store = Store(":memory:")
        self.llm = FakeLLM(delay=0.001)
        self.hub = Hub(self.settings, self.store, self.llm, voice=None, models=None)
        self.character = self.store.add_character(normalize(CARD), "json")
        self.chat = self.store.create_chat(self.character["id"], [{"role": "main", "character_id": self.character["id"],
                                                                   "target": "avatar-1"}])
        self.client = Client()
        self.rt = self.hub.attach(self.chat, self.character, self.client)

    async def asyncTearDown(self):
        await self.hub.close()
        self.store.close()
        self.tmp.cleanup()

    async def settle(self, rt=None, timeout=5.0):
        """Until the turn and its decision pass are over."""
        rt = rt or self.rt
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await asyncio.sleep(0.01)
            if (rt.turn is None or rt.turn.done()) and (rt.deciding is None or rt.deciding.done()):
                return
        self.fail("the turn did not end")

    async def declare(self, *actions, client=None):
        await self.rt.declare_actions(client or self.client, parse_actions(list(actions)))

    def roles(self):
        return [m["role"] for m in self.store.list_messages(self.chat["id"])]


class Declaring(unittest.TestCase):
    def test_a_full_declaration(self):
        a = parse_action(dict(SIT, cooldown=5))
        self.assertEqual((a.name, a.description, a.when, a.once, a.cooldown), ("sit_down", SIT["description"],
                                                                              "!pose.sitting", False, 5.0))
        self.assertEqual((a.set_flags, a.clear_flags, a.note), ([{"name": "pose.sitting", "exclusive": True}], [],
                                                                "{{char}} sits down."))
        self.assertEqual(parse_actions(None), [])
        self.assertEqual([x.name for x in parse_actions([SIT, WAVE, POUR])], ["sit_down", "wave", "pour_drink"])

    def test_bad_declarations_name_the_action(self):
        cases = [
            ({"name": "Sit_Down", "description": "x"}, "Action 'Sit_Down'.*lower case"),
            ({"name": "x" * 41, "description": "x"}, "1-40 characters"),
            ({"name": "sit down", "description": "x"}, "a-z"),
            ({"name": "none", "description": "x"}, "reserved"),
            ({"description": "x"}, "Action 1: 'name'"),
            ({"name": "wave"}, "Action 'wave': 'description' is required"),
            ({"name": "wave", "description": "  "}, "'description' is required"),
            ({"name": "wave", "description": "x" * 201}, "longer than 200"),
            ({"name": "wave", "description": "x", "when": "pose &"}, "Action 'wave': 'when'"),
            ({"name": "wave", "description": "x", "when": 3}, "'when' is a flag expression"),
            ({"name": "wave", "description": "x", "once": "yes"}, "'once' must be true or false"),
            ({"name": "wave", "description": "x", "cooldown": -1}, "'cooldown'"),
            ({"name": "wave", "description": "x", "cooldown": True}, "'cooldown'"),
            ({"name": "wave", "description": "x", "flags": ["pose.sitting"]}, "'flags' is"),
            ({"name": "wave", "description": "x", "flags": {"add": []}}, "'flags' is"),
            ({"name": "wave", "description": "x", "flags": {"set": ["no spaces"]}}, "Action 'wave': 'flags'"),
            ({"name": "wave", "description": "x", "flags": {"set": "pose.sitting"}}, "'flags'"),
            ({"name": "wave", "description": "x", "note": 5}, "'note' must be a string"),
            ({"name": "wave", "description": "x", "note": "x" * 501}, "'note' is longer"),
            ("wave", "Action 1 must be an object"),
        ]
        for raw, pattern in cases:
            with self.subTest(raw=raw), self.assertRaisesRegex(ActionError, pattern):
                parse_actions([raw])
        with self.assertRaisesRegex(ActionError, "declared twice"):
            parse_actions([WAVE, WAVE])
        with self.assertRaisesRegex(ActionError, f"At most {MAX_ACTIONS}"):
            parse_actions([{"name": f"a{i}", "description": "x"} for i in range(MAX_ACTIONS + 1)])
        with self.assertRaisesRegex(ActionError, "'actions' is a list"):
            parse_actions({"name": "wave"})

    def test_eligibility(self):
        sit, wave, pour = parse_actions([SIT, WAVE, POUR])
        now = 1000.0
        self.assertTrue(sit.eligible(set(), None, now))
        self.assertFalse(sit.eligible({"pose.sitting"}, None, now))            # when
        self.assertTrue(wave.eligible(set(), None, now))
        self.assertFalse(wave.eligible(set(), {"count": 1, "last": 1.0}, now))  # once
        self.assertFalse(pour.eligible(set(), {"count": 1, "last": now - 0.1}, now))     # cooling down
        self.assertTrue(pour.eligible(set(), {"count": 3, "last": now - 0.5}, now))
        self.assertEqual(pour.ready_at({"count": 1, "last": now}), now + 0.4)
        self.assertIsNone(wave.ready_at({"count": 1, "last": now}))


class DecisionRequest(unittest.TestCase):
    def test_grammar_and_answers(self):
        self.assertEqual(grammar(["sit_down", "wave", "pour.drink-2"]),
                         'root ::= "none" | "sit_down" | "wave" | "pour.drink-2"')
        names = ["sit_down", "wave"]
        for answer, want in (("sit_down", "sit_down"), (" Wave.\n", "wave"), ('"wave"', "wave"), ("none", None),
                             ("sit", None), ("I would wave", None), ("", None), (None, None)):
            self.assertEqual(pick(answer, names), want, answer)

    def test_the_request_is_the_actions_and_the_exchange(self):
        actions = parse_actions([SIT, WAVE])
        msgs = decision_messages(['Sam says: "Please sit down."'], "Of course.", actions, "Wren", "Sam")
        self.assertEqual([m["role"] for m in msgs], ["user"])      # by itself: no history in front of it
        text = msgs[0]["content"]
        self.assertIn("\nsit_down: Sit down on the nearest chair.\n", text)
        self.assertIn("\nwave: Wave at Sam.\n", text)              # macros filled in
        self.assertIn('\nSam says: "Please sit down."\nWren answers: "Of course."\n', text)
        self.assertEqual(listed_actions(text), ["sit_down", "wave"])
        alone = decision_messages([], "Let me sit " + "down " * 200, actions, "Wren", "Sam")[0]["content"]
        self.assertIn('\nWren says: "Let me sit down', alone)       # a reply to nothing; long lines are cut
        self.assertLess(len(alone), 1500)

    def test_the_fake_llm_decides_deterministically(self):
        fake = FakeLLM(delay=0)
        actions = parse_actions([SIT, WAVE, POUR])

        def decide(said, reply):
            return asyncio.run(fake.complete(decision_messages([f'Sam says: "{said}"'], reply, actions, "Wren", "Sam"),
                                             grammar=grammar([a.name for a in actions])))
        self.assertEqual(decide("Would you sit down?", "Gladly."), "sit_down")
        self.assertEqual(decide("Hello.", "I'll pour drink for you."), "pour_drink")
        self.assertEqual(decide("Hello.", "Hi there."), "none")
        self.assertEqual(fake.completions[-1]["grammar"], 'root ::= "none" | "sit_down" | "wave" | "pour_drink"')


class SpeechTiming(unittest.TestCase):
    """at_chunk: the reply chunk an action goes with, by shared word stems (actions.speech_chunk)."""

    def test_the_chunk_that_mentions_the_action_wins(self):
        pour = parse_action(POUR)                               # "pour_drink": "Pour {{user}} a cup of tea."
        reply = ["You look tired after that long walk.", "Let me make you some tea."]
        self.assertEqual(speech_chunk(pour, reply), 1)
        self.assertEqual(speech_chunk(pour, ["I will pour it now.", "Here, some tea for you."]), 0)    # a tie: the earliest
        self.assertEqual(speech_chunk(pour, ["Hello there, Sam.", "How was the walk?"]), None)        # nothing shared
        self.assertEqual(speech_chunk(pour, ["Let me make you some tea."]), None)                     # one chunk: at once
        self.assertEqual(speech_chunk(pour, []), None)
        # the name, the description and the note all count; the most shared stems win
        sit = parse_action(SIT)             # sit_down, "Sit down on the nearest chair.", "{{char}} sits down."
        self.assertEqual(speech_chunk(sit, ["Oh, you found the chair.", "Sitting down sounds lovely, sit down here."]), 1)
        self.assertEqual(speech_chunk(sit, ["Wren is here.", "Sam is too."]), None)    # names are not action words

    def test_words_and_stems(self):
        for words, want in ((("wave", "waves", "waved", "waving"), "wav"), (("sit", "sits", "sitting"), "sit"),
                            (("glass", "glasses"), "glas"), (("pour", "pours", "poured", "pouring"), "pour"),
                            (("tea", "teas"), "tea"), (("bus", "buses"), "bus")):
            for w in words:
                self.assertEqual(stem(w), want, w)
        self.assertEqual(stems("Pour {{user}} a cup of tea, and THEN the 2 biscuits!"), {"pour", "cup", "tea", "biscuit"})
        self.assertEqual(stems("It is what it is, so do as you like"), {"lik"})        # stop words and short words go
        self.assertEqual(stems(""), set())


class Actions(Runtime):
    async def test_the_action_frame_says_which_chunk_it_goes_with(self):
        # The fake's reply: chunk 0 echoes the user's words, chunk 1 "That is a lovely thing to hear ...",
        # chunk 2 "I am the fake model, so my replies always have this same shape."
        nod = {"name": "nod", "description": "Nod, the way the fake model always does."}
        await self.declare(nod)
        await self.rt.say("Could you nod for me?")
        await self.settle()
        reply = self.store.list_messages(self.chat["id"])[-1]
        self.assertEqual(len(reply["meta"]["chunks"]), 3)
        self.assertEqual(self.client.frames("action"), [{"type": "action", "name": "nod", "message_id": reply["id"],
                                                         "args": {}, "at_chunk": 2, "role": "main"}])

    async def test_declaring_answers_actions_and_a_second_declare_replaces_the_first(self):
        await self.declare(SIT, WAVE)
        self.assertEqual(self.client.frames("actions")[-1]["actions"],
                         [{"name": "sit_down", "available": True}, {"name": "wave", "available": True}])
        await self.declare(POUR)
        self.assertEqual(self.client.frames("actions")[-1]["actions"], [{"name": "pour_drink", "available": True}])
        self.assertEqual([a.name for a in self.rt.declared()], ["pour_drink"])
        await self.declare()
        self.assertEqual(self.client.frames("actions")[-1]["actions"], [])
        self.assertEqual(len(self.client.frames("actions")), 3)      # every declare is answered

    async def test_eligibility_changes_are_sent(self):
        await self.declare(SIT, WAVE, POUR)
        self.client.sent.clear()
        await self.rt.set_flags(["pose.sitting"], [])
        self.assertEqual([m["type"] for m in self.client.sent], ["flags", "actions"])
        self.assertEqual(self.client.sent[-1]["actions"][0], {"name": "sit_down", "available": False})
        await self.rt.set_flags(["mood.calm"], [])                  # nothing changed for the actions
        self.assertEqual([m["type"] for m in self.client.sent], ["flags", "actions", "flags"])

        await self.rt.run_action("pour_drink")                       # cooldown 0.4 s
        states = {a["name"]: a["available"] for a in self.client.frames("actions")[-1]["actions"]}
        self.assertEqual(states, {"sit_down": False, "wave": True, "pour_drink": False})
        with self.assertRaises(ProtocolError) as cm:
            await self.rt.run_action("pour_drink")
        self.assertEqual(cm.exception.code, "action_unavailable")
        sent = len(self.client.frames("actions"))
        await asyncio.sleep(0.6)                                     # the cooldown ends by itself
        self.assertEqual(len(self.client.frames("actions")), sent + 1)
        self.assertTrue(self.client.frames("actions")[-1]["actions"][2]["available"])

        # a flag that runs out of time is an eligibility change too
        await self.rt.set_flags([{"name": "pose.sitting", "ttl": 0.3}], [])
        self.assertFalse(self.client.frames("actions")[-1]["actions"][0]["available"])
        await asyncio.sleep(0.5)
        self.assertTrue(self.client.frames("actions")[-1]["actions"][0]["available"])

    async def test_once_is_kept_for_the_chat(self):
        await self.declare(WAVE)
        await self.rt.run_action("wave")
        self.assertEqual(self.client.frames("action")[-1], {"type": "action", "name": "wave", "message_id": None,
                                                            "args": {}, "at_chunk": None, "role": "main"})
        self.assertFalse(self.client.frames("actions")[-1]["actions"][0]["available"])
        # the client leaves and comes back to the same chat: still used up
        await self.hub.detach(self.rt, self.client)
        again = Client()
        rt = self.hub.attach(self.chat, self.character, again)
        self.assertIsNot(rt, self.rt)
        self.assertEqual(rt.action_states(), [])                    # its actions went with the connection
        await rt.declare_actions(again, parse_actions([WAVE]))
        self.assertEqual(again.frames("actions")[-1]["actions"], [{"name": "wave", "available": False}])
        with self.assertRaises(ProtocolError) as cm:
            await rt.run_action("wave")
        self.assertEqual(cm.exception.code, "action_unavailable")
        with self.assertRaises(ProtocolError) as cm:
            await rt.run_action("dance")
        self.assertEqual(cm.exception.code, "not_found")

    async def test_the_pass_picks_an_action_and_runs_its_effects(self):
        await self.declare(SIT, WAVE)
        await self.rt.say("Please sit down for a moment.")
        await self.settle()
        reply = self.store.list_messages(self.chat["id"])[-2]
        self.assertEqual(reply["role"], "char")
        action = self.client.frames("action")
        # at_chunk 0: the first chunk echoes "sit down", the words of the action's name and note
        self.assertEqual(action, [{"type": "action", "name": "sit_down", "message_id": reply["id"], "args": {},
                                   "at_chunk": 0, "role": "main"}])
        self.assertEqual(self.client.frames("flags")[-1]["flags"], ["pose.sitting"])
        self.assertEqual(self.client.frames("actions")[-1]["actions"],
                         [{"name": "sit_down", "available": False}, {"name": "wave", "available": True}])
        note = self.store.list_messages(self.chat["id"])[-1]
        self.assertEqual((note["role"], note["sender"], note["text"]), ("event", "action", "Wren sits down."))
        self.assertEqual(self.roles(), ["user", "char", "event"])
        # The pass: one message with the actions, what was said and the reply; a grammar; temperature 0
        decision = self.llm.completions[-1]
        self.assertEqual(len(decision["messages"]), 1)
        self.assertIn('\nSam says: "Please sit down for a moment."\nWren answers: "', decision["messages"][0]["content"])
        self.assertIn(reply["text"].split("] ")[-1][:30], decision["messages"][0]["content"])
        self.assertEqual(decision["grammar"], 'root ::= "none" | "sit_down" | "wave"')
        self.assertEqual((decision["temperature"], decision["max_tokens"], decision["dry_multiplier"]), (0, 16, 0))
        # The next reply's prompt knows it happened
        await self.rt.say("Thanks.")
        await self.settle()
        self.assertIn("(Wren sits down.)", self.llm.requests[-1]["messages"][-1]["content"])
        self.assertEqual(len(self.client.frames("action")), 1)
        # sit_down is not eligible now, so only wave was offered
        self.assertEqual(self.llm.completions[-1]["grammar"], 'root ::= "none" | "wave"')

    async def test_a_long_chat_does_not_weigh_on_the_pass(self):
        for i in range(400):
            role, sender = ("user", "Sam") if i % 2 else ("char", "Wren")
            self.store.add_message(self.chat["id"], role, sender, f"line {i}, some more of the talk")
        self.settings.context_tokens = 2048
        await self.declare(SIT, WAVE)
        await self.rt.say("Please sit down for a moment.")
        await self.settle()
        text = self.llm.completions[-1]["messages"][0]["content"]
        # what the user said since the character last spoke, and nothing older
        self.assertIn('\nSam says: "line 399, some more of the talk"\nSam says: "Please sit down for a moment."\n', text)
        self.assertNotIn("line 398", text)
        self.assertLess(estimate_tokens(text), 400)
        prompt = self.llm.requests[-1]["messages"]
        self.assertLessEqual(sum(estimate_tokens(m["content"]) + 4 for m in prompt) + 200 + 2048 // 10, 2048)

    async def test_an_event_is_what_the_reply_answers(self):
        await self.declare(SIT, WAVE)
        await self.rt.event("react", "{{user}} points at a chair.", source="room")
        await asyncio.sleep(0.1)
        await self.settle()
        self.assertIn('\n(Sam points at a chair.)\nWren answers: "', self.llm.completions[-1]["messages"][0]["content"])

    async def test_none_changes_nothing(self):
        await self.declare(SIT)
        await self.rt.say("How is the shop today?")
        await self.settle()
        self.assertEqual(len(self.llm.completions), 1)               # the pass ran ...
        self.assertEqual(self.client.frames("action"), [])          # ... and answered none
        self.assertEqual(self.roles(), ["user", "char"])

    async def test_no_pass_without_an_eligible_action_or_a_ready_model(self):
        await self.rt.say("Please sit down.")                       # nothing declared
        await self.settle()
        await self.declare(dict(SIT, when="pose.standing"))          # declared, not eligible
        await self.rt.say("Please sit down.")
        await self.settle()
        self.assertEqual(len(self.llm.completions), 0)
        await self.declare(SIT)
        self.hub.models = NoModel()                                   # held, or loading
        await self.rt.say("Please sit down.")
        await self.settle()
        self.assertEqual(len(self.llm.completions), 0)
        self.assertEqual(self.client.frames("action"), [])

    async def test_no_pass_for_the_greeting(self):
        await self.declare(SIT, WAVE)
        await self.rt.greet()                                        # its text says "sit down" and "wave"
        await self.settle()
        self.assertEqual(self.roles(), ["char"])
        self.assertEqual(len(self.llm.completions), 0)
        self.assertEqual(self.client.frames("action"), [])

    async def test_react_continue_and_regenerate_get_a_pass(self):
        await self.declare(WAVE)
        await self.rt.event("react", "Sam walks in.", source="test")
        await asyncio.sleep(self.settings.react_window + 0.1)
        await self.settle()
        await self.rt.command("continue")
        await self.settle()
        await self.rt.say("Hi.")
        await self.settle()
        await self.rt.command("regenerate")
        await self.settle()
        self.assertEqual(len(self.llm.completions), 4)

    async def test_a_new_turn_drops_a_pass_in_flight(self):
        await self.declare(SIT)
        self.llm.complete_delay = 0.5
        await self.rt.say("Please sit down.")
        while self.rt.deciding is None:                              # the reply is out; the pass is running
            await asyncio.sleep(0.01)
        await self.rt.say("Actually, never mind.")
        await self.settle()
        await asyncio.sleep(0.6)
        self.assertEqual(self.client.frames("action"), [])
        self.assertEqual(self.roles(), ["user", "char", "user", "char"])

    async def test_eligibility_is_checked_again_when_the_pass_returns(self):
        await self.declare(SIT)
        self.llm.complete_delay = 0.3
        await self.rt.say("Please sit down.")
        while self.rt.deciding is None:
            await asyncio.sleep(0.01)
        await self.rt.set_flags(["pose.sitting"], [])                 # sat down some other way meanwhile
        await self.settle()
        self.assertEqual(self.client.frames("action"), [])

    async def test_a_leaving_client_takes_its_actions_along(self):
        other = Client("studio@local")
        self.hub.attach(self.chat, self.character, other)
        await self.declare(SIT)
        await self.rt.declare_actions(other, parse_actions([dict(WAVE, description="Wave hello.")]))
        self.assertEqual([a["name"] for a in other.frames("actions")[-1]["actions"]], ["sit_down", "wave"])
        await self.hub.detach(self.rt, self.client)
        self.assertEqual(other.frames("actions")[-1]["actions"], [{"name": "wave", "available": True}])
        await self.hub.detach(self.rt, other)
        self.assertNotIn(self.chat["id"], self.hub.runtimes)

    async def test_a_name_declared_by_two_clients_takes_the_later_definition(self):
        other = Client("studio@local")
        self.hub.attach(self.chat, self.character, other)
        await self.declare(SIT)
        await self.rt.declare_actions(other, parse_actions([dict(SIT, when="")]))
        self.assertEqual(len(self.rt.declared()), 1)
        self.assertEqual(self.rt.declared()[0].when, "")
        await self.hub.detach(self.rt, other)
        self.assertEqual(self.rt.declared()[0].when, "!pose.sitting")


if __name__ == "__main__":
    unittest.main()
