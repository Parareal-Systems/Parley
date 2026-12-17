"""Scenarios: validation of a client's fields and how stored data is read back (parley.scenarios),
and a chat that runs in one (its setting and lore in the prompt, edits from the next turn).
Stdlib only."""
import unittest

import support  # noqa: F401

from parley.prompt import select_lore
from parley.scenarios import (MAX_FLAGS, MAX_KEYS, MAX_LORE, MAX_LORE_TEXT, MAX_NAME, MAX_SETTING, blank_scenario,
                              brief, copy_scenario, edit_scenario, lore_book, scenario_data, scenario_view)
from parley.seed import SCENARIOS
from test_actions import Runtime

CAFE = {"name": "  Rainy   café ", "setting": " Rain drums on the café windows. ", "flags": ["weather.rain", " time.evening"],
        "lore": [{"keys": ["umbrella", " the  stand "], "text": " The café lends umbrellas from a stand. "}],
        "profile": "talkative"}


class Fields(unittest.TestCase):
    def test_a_full_set_of_fields(self):
        view, changed = edit_scenario(blank_scenario(), CAFE)
        self.assertEqual(view, {"name": "Rainy café", "setting": "Rain drums on the café windows.",
                                "flags": ["weather.rain", "time.evening"],
                                "lore": [{"keys": ["umbrella", "the stand"],
                                          "text": "The café lends umbrellas from a stand."}],
                                "profile": "talkative"})
        self.assertEqual(changed, {"name", "setting", "flags", "lore", "profile"})
        again, changed = edit_scenario(view, {"setting": "Rain drums on the café windows.", "flags": ["weather.rain",
                                                                                                    "time.evening"]})
        self.assertEqual((again, changed), (view, set()))                    # nothing new: nothing changed
        cleared, changed = edit_scenario(view, {"setting": None, "flags": None, "lore": None, "profile": None})
        self.assertEqual((cleared["setting"], cleared["flags"], cleared["lore"], cleared["profile"]), ("", [], [], ""))
        self.assertEqual(changed, {"setting", "flags", "lore", "profile"})
        self.assertEqual(view["setting"], "Rain drums on the café windows.")   # the view itself is left alone

    def test_bad_fields(self):
        base = blank_scenario()
        for fields in ("x", {"title": "x"}, {"name": ""}, {"name": "   "}, {"name": 3},
                       {"name": "x" * (MAX_NAME + 1)}, {"setting": 5}, {"setting": "x" * (MAX_SETTING + 1)},
                       {"flags": "weather.rain"}, {"flags": ["no spaces allowed"]},
                       {"flags": [f"f{i}" for i in range(MAX_FLAGS + 1)]}, {"profile": "loud"}, {"profile": 1},
                       {"lore": {"keys": ["a"], "text": "b"}}, {"lore": ["text"]},
                       {"lore": [{"keys": ["a"], "text": "b"}] * (MAX_LORE + 1)},
                       {"lore": [{"keys": ["a"], "text": " "}]}, {"lore": [{"keys": [], "text": "b"}]},
                       {"lore": [{"keys": "a", "text": "b"}]}, {"lore": [{"keys": [" "], "text": "b"}]},
                       {"lore": [{"keys": ["k"] * (MAX_KEYS + 1), "text": "b"}]},
                       {"lore": [{"keys": ["x" * 101], "text": "b"}]},
                       {"lore": [{"keys": ["a"], "text": "x" * (MAX_LORE_TEXT + 1)}]},
                       {"lore": [{"keys": ["a"], "text": "b", "constant": True}]}):
            with self.subTest(fields=str(fields)[:80]), self.assertRaises(ValueError):
                edit_scenario(base, fields)
        # at the limits it is fine
        edit_scenario(base, {"name": "x" * MAX_NAME, "setting": "x" * MAX_SETTING,
                             "flags": [f"f{i}" for i in range(MAX_FLAGS)],
                             "lore": [{"keys": [f"k{i}" for i in range(MAX_KEYS)], "text": "x" * MAX_LORE_TEXT}]})

    def test_stored_data_is_read_defensively(self):
        row = {"id": 4, "name": "Park", "data": {"setting": 7, "flags": ["a", 3], "profile": "loud",
                                                  "lore": [{"keys": ["duck", 2], "text": "Ducks."}, "junk",
                                                           {"keys": "x", "text": "y"}], "extra": 1}}
        self.assertEqual(scenario_view(row), {"id": 4, "name": "Park", "setting": "", "flags": ["a"],
                                              "lore": [{"keys": ["duck"], "text": "Ducks."}], "profile": ""})
        self.assertEqual(scenario_view({"id": 5, "name": "Empty", "data": None})["lore"], [])
        self.assertIsNone(scenario_view(None))

    def test_helpers(self):
        view = dict(edit_scenario(blank_scenario(), CAFE)[0], id=3)
        self.assertEqual(brief(view), {"id": 3, "name": "Rainy café"})
        self.assertIsNone(brief(None))
        self.assertEqual(set(scenario_data(view)), {"setting", "flags", "lore", "profile"})
        copy = copy_scenario(view)
        self.assertEqual((copy["name"], copy["lore"], "id" in copy), ("Rainy café (copy)", view["lore"], False))
        copy["lore"][0]["keys"].append("rain")
        self.assertEqual(view["lore"][0]["keys"], ["umbrella", "the stand"])          # a deep copy
        self.assertEqual(len(copy_scenario(dict(view, name="x" * MAX_NAME))["name"]), MAX_NAME)
        self.assertEqual(lore_book(view), {"entries": [{"keys": ["umbrella", "the stand"],
                                                        "content": "The café lends umbrellas from a stand."}]})
        self.assertIsNone(lore_book(dict(view, lore=[])))
        self.assertIsNone(lore_book(None))


class Examples(unittest.TestCase):
    """The scenarios a new server starts with (seed.SCENARIOS): people copy them, so they have to be right."""

    def test_the_server_takes_them_as_they_are(self):
        for fields in SCENARIOS:
            with self.subTest(fields["name"]):
                view, _ = edit_scenario(blank_scenario(), fields)
                self.assertEqual(view, dict(blank_scenario(), **fields))
        self.assertEqual(len({s["name"] for s in SCENARIOS}), len(SCENARIOS))

    def test_they_fit_any_character(self):
        for fields in SCENARIOS:
            with self.subTest(fields["name"]):
                self.assertIn("{{char}}", fields["setting"])
                self.assertIn("{{user}}", fields["setting"])
                texts = [fields["setting"], *(e["text"] for e in fields.get("lore", []))]
                self.assertNotRegex(" ".join(texts), r"\b(Wren|Sam|shop|you|your)\b")

    def test_together_they_show_every_field(self):
        for field in ("lore", "flags", "profile"):
            self.assertTrue(any(s.get(field) for s in SCENARIOS), field)
        self.assertTrue(any(set(s) == {"name", "setting"} for s in SCENARIOS))          # a setting alone is enough

    def test_a_fact_waits_for_its_word(self):
        small_talk = ("Hello there, how are you today? I took a vacation and the weather was nice. The clock on the block "
                      "stopped, a monkey stole it, and I began with it all over again.")
        for fields in SCENARIOS:
            book = lore_book(fields)
            self.assertEqual(select_lore(book, small_talk), [], fields["name"])
            for entry in fields.get("lore", []):
                self.assertIn(entry["text"], select_lore(book, f"Tell me about {entry['keys'][0]}."))


class AChatInAScenario(Runtime):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        view, _ = edit_scenario(blank_scenario(), {"name": "Rainy café", "setting": "SETTING-RAIN rain outside.",
                                                   "lore": [{"keys": ["umbrella"], "text": "LORE-UMBRELLA spare ones."}]})
        self.scenario = scenario_view(self.store.add_scenario(view["name"], scenario_data(view)))
        self.store.db.execute("UPDATE chats SET scenario_id = ? WHERE id = ?", (self.scenario["id"], self.chat["id"]))
        self.store.db.commit()
        self.rt.chat["scenario_id"] = self.scenario["id"]

    def system_text(self):
        return self.llm.requests[-1]["messages"][0]["content"]

    async def test_setting_and_lore_reach_the_prompt_and_edits_apply_next_turn(self):
        await self.rt.say("Hello!")
        await self.settle()
        self.assertIn("SETTING-RAIN rain outside.", self.system_text())
        self.assertNotIn("LORE-UMBRELLA", self.system_text())
        await self.rt.say("Could I borrow an umbrella?")
        await self.settle()
        self.assertIn("LORE-UMBRELLA spare ones.", self.system_text())
        self.assertEqual(self.rt.inspect()["scenario"]["name"], "Rainy café")
        view, _ = edit_scenario(self.scenario, {"setting": "SETTING-SUN the sun is out."})
        self.store.update_scenario(view["id"], view["name"], scenario_data(view))
        await self.rt.say("Oh, look outside.")
        await self.settle()
        self.assertIn("SETTING-SUN", self.system_text())
        self.assertNotIn("SETTING-RAIN", self.system_text())
        # deleted: the chat goes on without one
        self.store.delete_scenario(view["id"])
        self.hub.scenario_deleted(view["id"])
        self.assertIsNone(self.rt.chat["scenario_id"])
        await self.rt.say("And now?")
        await self.settle()
        self.assertNotIn("SETTING-SUN", self.system_text())
        self.assertIsNone(self.rt.inspect()["scenario"])


if __name__ == "__main__":
    unittest.main()
