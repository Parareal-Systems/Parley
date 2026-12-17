"""How emotional a character is (temperament.py): the card setting, what the prompt says, and how far an
exchange moves its attitude. Runs on a bare host Python."""
import unittest

import support  # noqa: F401  (makes the brain importable)

from parley import attitude as att
from parley import temperament
from parley.cards import card_view, edit_card, normalize
from parley.prompt import PromptBuilder
from parley.speech import patch_parley_extension
from parley.temperament import TEMPERAMENTS
import test_attitude
from test_actions import CARD, Runtime


def wren(name=None):
    return patch_parley_extension(normalize(CARD), {"temperament": name})


class Card(unittest.TestCase):
    def test_the_setting(self):
        card, changed = edit_card(normalize(CARD), {"temperament": "volatile"})
        self.assertEqual((changed, card_view({"id": 1, "card": card})["temperament"]), ({"temperament"}, "volatile"))
        self.assertEqual(edit_card(card, {"temperament": "volatile"})[1], set())
        card, changed = edit_card(card, {"temperament": None})
        self.assertEqual((changed, card_view({"id": 1, "card": card})["temperament"]), ({"temperament"}, None))
        for bad in ("furious", 3, ["stoic"], {"a": 1}):
            with self.assertRaises(ValueError):
                edit_card(card, {"temperament": bad})

    def test_a_card_from_elsewhere_with_another_word_counts_as_unset(self):
        for value in ("furious", 7, ["stoic"], None):
            card = {"name": "Wren", "extensions": {"parley": {"temperament": value}}}
            self.assertIs(temperament.of(card), temperament.DEFAULT)
        self.assertIs(temperament.of({"extensions": {"parley": "x"}}), temperament.DEFAULT)


class Prompt(unittest.TestCase):
    def system(self, card):
        return PromptBuilder().build(card=card, user_name="Sam", history=[{"role": "user", "text": "Hi."}]).messages[0]["content"]

    def test_each_one_says_its_own(self):
        unset = self.system(wren())
        self.assertNotIn("temperament", unset)
        self.assertIn("Use one only where Wren's feeling clearly shows", unset)
        for name, t in TEMPERAMENTS.items():
            text = self.system(wren(name))
            self.assertIn("Wren's temperament: Wren is " if name != "emotional" else "Wren's temperament: Wren feels", text)
            self.assertIn(t.tagging.replace("{{char}}", "Wren"), text)
            self.assertIn("Tags: [neutral]", text)
            self.assertNotIn("{", text)

    def test_a_cards_own_system_prompt_keeps_it(self):
        text = self.system(dict(wren("stoic"), system_prompt="You are {{char}}."))
        self.assertTrue(text.startswith("You are Wren.\n"))
        self.assertIn("Wren's temperament: Wren is ruled by reason", text)


class Swing(unittest.TestCase):
    def test_from_stoic_to_volatile(self):
        order = [TEMPERAMENTS[n].swing for n in ("stoic", "steady")] + [1.0] + [TEMPERAMENTS[n].swing for n in ("emotional", "volatile")]
        self.assertEqual(order, sorted(order))
        self.assertEqual([att.swung(-32, s) for s in order], [-13, -22, -32, -45, -64])
        self.assertEqual((att.swung(1, 0.4), att.swung(-1, 0.4), att.swung(0, 2.0)), (1, -1, 0))

    def test_how_it_shows(self):
        angry = att.Attitude(-50)
        self.assertIn("doesn't announce it", att.prompt_line(angry, "Wren", "Sam"))
        self.assertIn("stay level", att.prompt_line(angry, "Wren", "Sam", TEMPERAMENTS["stoic"].shows))
        self.assertIn("bursts out", att.prompt_line(angry, "Wren", "Sam", TEMPERAMENTS["volatile"].shows))


class InAChat(Runtime):
    SETTINGS = {"attitude": True}
    talk, prompt = test_attitude.Chat.talk, test_attitude.Chat.prompt

    async def test_the_same_insult_goes_further(self):
        await self.talk("You are so stupid.")
        self.assertEqual(self.rt.attitude().score, -32)
        self.rt.character = self.store.update_character(self.character["id"], wren("volatile"))
        await self.talk("I hate this place.")
        self.assertEqual(self.client.frames("attitude")[-1]["change"], -64)
        await self.talk("Anyway.")
        self.assertIn("it bursts out in what Wren says", self.prompt())


if __name__ == "__main__":
    unittest.main()
