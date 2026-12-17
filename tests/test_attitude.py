"""How a character comes to feel about the user (attitude.py): the points, the levels, the prompt line, and
the check after a reply, with the fake LLM ("thank" is kind and loved, "stupid" hurtful and hated, "listen"
a tone it likes). Runs on a bare host Python."""
import asyncio
import unittest

import support  # noqa: F401  (makes the brain importable)

from parley import attitude as att
from parley.cards import card_view, edit_card, normalize
from parley.speech import patch_parley_extension
from parley.turns import ProtocolError
from test_actions import CARD, WAVE, Runtime

ANSWER = "Sam thanked Wren; act: kind; manner: loves"


class Points(unittest.TestCase):
    def test_the_manner_decides_unless_the_act_hurts(self):
        self.assertEqual(att.points("neutral", "likes"), 4)             # a firm order, to someone who likes that
        self.assertEqual(att.points("neutral", "hates"), -10)           # the same order, to someone who doesn't
        self.assertEqual(att.points("kind", "dislikes"), 1)             # flattery that bores
        self.assertLess(att.points("kind", "hates"), 0)
        for manner in att.MANNERS:
            self.assertLess(att.points("hurtful", manner), 0, manner)   # no tone makes up for an insult or a lie
            self.assertLess(att.points("unkind", manner), 0, manner)

    def test_it_slows_down_toward_the_ends_but_not_on_the_way_back(self):
        self.assertEqual(att.moved(0, 14), 14)
        self.assertEqual(att.moved(70, 14), 77)
        self.assertEqual(att.moved(70, -14), 56)
        self.assertEqual(att.moved(99, 1), 100)
        score = 0
        for _ in range(100):
            score = att.moved(score, -32)
        self.assertEqual(score, -100)

    def test_levels(self):
        names = [att.level(s) for s in (-100, -65, -64, -35, -34, -12, -11, 0, 11, 12, 35, 65, 100)]
        self.assertEqual(names, ["hostile", "hostile", "cold", "cold", "annoyed", "annoyed", "neutral", "neutral",
                                 "neutral", "warm", "fond", "devoted", "devoted"])

    def test_answers(self):
        self.assertEqual(att.parse(ANSWER), (14, "Sam thanked Wren"))
        for bad in ("", "none", "Sam waved; act: odd; manner: likes", "act: kind; manner: likes", None):
            self.assertIsNone(att.parse(bad))
        self.assertNotIn('"S"am', att.grammar('S"am'))                  # a quote in a name can't break the grammar


class Wording(unittest.TestCase):
    def test_the_line_for_the_prompt(self):
        self.assertEqual(att.prompt_line(att.Attitude(5), "Wren", "Sam"), "")
        line = att.prompt_line(att.Attitude(-50, -22, "", ("Sam lied about the money",)), "Wren", "Sam")
        self.assertTrue(line.startswith("Wren is angry with Sam"), line)
        self.assertIn("It comes from this: Sam lied about the money.", line)

    def test_the_request_names_the_characters_tastes(self):
        card = {"name": "Wren", "description": "{{char}} runs a shop.", "personality": "dry",
                "extensions": {"parley": {"wins_over": "people who take charge", "puts_off": "dithering"}}}
        text = att.check_messages(card, "Wren", "Sam", [{"role": "user", "text": "Sit down, {{char}}."},
                                                        {"role": "event", "text": "{{user}} pulls up a chair."}])[0]["content"]
        for part in ("Wren runs a shop.", "personality: dry", "what wins them over: people who take charge",
                     "what puts them off: dithering", 'Sam said: "Sit down, Wren."\nWhat happened: Sam pulls up a chair.'):
            self.assertIn(part, text)

    def test_only_events_with_the_user_count(self):
        def message(role, text, **meta):
            return {"role": role, "text": text, "meta": meta}
        old = message("user", "Old news.")
        judged = message("char", "Hm.", attitude={"score": 0})
        new = [message("user", "Hi."), message("event", "The rain gets louder."), message("event", "Sam waves."),
               message("event", "{{user}} sits down."), message("note", "Sam is here.")]
        self.assertEqual([m["text"] for m in att.unjudged([old, judged, *new], "Sam")], ["Hi.", "Sam waves.", "{{user}} sits down."])
        self.assertEqual(att.reason("Sam gave advice", new[3:4], "Wren", "Sam"), "Sam sits down")      # not the model's words
        self.assertEqual(att.reason("Sam said hi", new[:3], "Wren", "Sam"), "Sam said hi")

    def test_card_settings(self):
        card = normalize(CARD)
        self.assertEqual(att.start_score(card), 0)
        card, changed = edit_card(card, {"attitude": {"wins_over": " honesty ", "attitude_start": -40}})
        self.assertEqual(changed, {"attitude"})
        self.assertEqual(card_view({"id": 1, "card": card})["attitude"],
                         {"wins_over": "honesty", "puts_off": None, "attitude_start": -40})
        self.assertEqual(att.current([], card).to_dict(), {"score": -40, "level": "cold", "change": 0, "why": ""})
        for bad in ({"attitude_start": 101}, {"wins_over": "x" * 301}, {"mood": "x"}):
            with self.assertRaises(ValueError):
                edit_card(card, {"attitude": bad})
        self.assertNotIn("wins_over", patch_parley_extension(card, {"wins_over": None})["extensions"]["parley"])


class Chat(Runtime):
    SETTINGS = {"attitude": True}

    async def talk(self, text):
        await self.rt.say(text)
        await self.settle()
        for _ in range(200):
            if self.rt.judging is None or self.rt.judging.done():
                return
            await asyncio.sleep(0.01)
        self.fail("the attitude check did not end")

    def prompt(self):
        return self.llm.requests[-1]["messages"][-1]["content"]

    async def test_it_builds_up_is_told_to_the_model_and_to_clients(self):
        await self.talk("Thank you, that was kind of you.")
        self.assertEqual(self.client.frames("attitude")[-1], {"type": "attitude", "chat_id": self.chat["id"], "score": 14,
                         "level": "warm", "change": 14, "why": "Someone used the word thank",
                         "role": "main", "name": "Wren"})
        self.assertNotIn("warming to", self.prompt())                   # that reply came before the check
        kinds = [m["type"] for m in self.client.sent]
        self.assertLess(kinds.index("reply.end"), kinds.index("attitude"))
        sent = len(self.client.frames("attitude"))
        await self.talk("What time is it?")
        self.assertIn("Wren is warming to Sam", self.prompt())
        self.assertIn("It comes from this: Someone used the word thank.", self.prompt())
        self.assertEqual(len(self.client.frames("attitude")), sent)     # nothing changed, nothing sent
        await self.talk("You are so stupid.")
        await self.talk("And I hate this place.")
        self.assertEqual(self.rt.attitude().score, att.moved(14 - 32, -32))
        self.assertEqual(self.rt.inspect()["attitude"]["level"], "cold")
        check = self.llm.completions[-1]
        self.assertEqual((check["temperature"], check["grammar"]), (0, att.grammar("Sam")))

    async def test_rollback_and_regenerate_take_it_back(self):
        await self.talk("Thank you!")
        await self.talk("You are stupid.")
        self.assertEqual(self.rt.attitude().score, -18)
        await self.rt.command("regenerate")
        await self.settle()
        await asyncio.sleep(0.1)
        self.assertEqual(self.rt.attitude().score, -18)                 # judged again with the new reply, not twice
        await self.rt.command("rollback")
        self.assertEqual(self.rt.attitude().score, 14)
        self.assertEqual(self.client.frames("attitude")[-1]["score"], 14)

    async def test_it_is_remembered_with_the_chat(self):
        await self.talk("Thank you!")
        await self.hub.detach(self.rt, self.client)
        rt = self.hub.attach(self.store.get_chat(self.chat["id"]), self.character, self.client)
        self.assertEqual(rt.attitude().score, 14)
        self.assertEqual(self.store.list_messages(self.chat["id"])[-1]["meta"]["attitude"]["points"], 14)
        other = self.hub.attach(self.store.create_chat(self.character["id"]), self.character, self.client)
        self.assertEqual(other.attitude().score, 0)

    async def test_a_check_that_a_new_turn_stopped_is_made_up_for(self):
        self.llm.complete_delay = 5
        await self.rt.say("Thank you!")
        await self.settle()
        self.assertFalse(self.rt.judging.done())
        self.assertFalse(self.rt.idle)
        self.llm.complete_delay = None
        await self.talk("What time is it?")
        self.assertEqual(self.rt.attitude().score, 14)
        self.assertIn("Thank you!", self.llm.completions[-1]["messages"][0]["content"])

    async def test_an_action_is_decided_first(self):
        await self.declare(WAVE)
        await self.talk("Thank you for that wave.")
        marks = [c["messages"][0]["content"].split("]")[0] for c in self.llm.completions]
        self.assertEqual(marks, ["[Action check", "[Attitude check"])

    async def test_set_by_hand(self):
        with self.assertRaises(ProtocolError):
            await self.rt.set_attitude(40)                              # no message to keep it with
        await self.talk("Thank you!")
        await self.rt.set_attitude(-70)
        self.assertEqual(self.client.frames("attitude")[-1]["level"], "hostile")
        await self.talk("What time is it?")
        self.assertIn("Wren has had it with Sam", self.prompt())
        self.assertNotIn("It comes from", self.prompt())                # what came before doesn't explain it


class Off(Runtime):
    async def test_off_means_neither_asked_nor_told(self):
        await self.rt.say("Thank you!")
        await self.settle()
        self.assertEqual(len(self.llm.completions), 0)
        self.assertEqual(self.client.frames("attitude"), [])
        self.assertIsNone(self.rt.inspect()["attitude"])
        with self.assertRaises(ProtocolError):
            await self.rt.set_attitude(10)


if __name__ == "__main__":
    unittest.main()
