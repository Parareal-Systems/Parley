"""Prompt builder: cache-stable ordering and budgets (docs/ARCHITECTURE.md, Prompt layout). Stdlib only."""
import json
import unittest
from datetime import datetime

import support  # noqa: F401

from parley.prompt import (CONTINUE_INSTRUCTION, FOLLOW_MARK, NARRATE_MARK, OPENER, REPEAT_WINDOW, SAY_MARK, TAIL_MARK,
                           Budgets, PromptBuilder, estimate_tokens, floor_time, follow_instruction, line_words, macros,
                           narrate_instruction, say_instruction, select_lore)

CARD = {
    "name": "Wren",
    "description": "{{char}} runs a plant shop. {{user}} is a regular.",
    "personality": "playful",
    "scenario": "A rainy afternoon in the shop.",
    "mes_example": "<START>\n{{user}}: Hi\n{{char}}: Hello, love.",
    "post_history_instructions": "",
    "system_prompt": "",
    "character_book": {"entries": [
        {"keys": ["fern"], "content": "LORE-FERN: the fern is called Gerald.", "insertion_order": 2},
        {"keys": [], "constant": True, "content": "LORE-ALWAYS: the shop opened in 2019.", "insertion_order": 1},
        {"keys": ["cactus"], "content": "LORE-CACTUS: never shown.", "enabled": False},
    ]},
    "extensions": {},
}
NOW = datetime(2026, 12, 10, 14, 52, 31)


def history(n=4):
    out = []
    for i in range(n):
        out.append({"role": "user", "text": f"user line {i}"})
        out.append({"role": "char", "text": f"char line {i}", "sender": "Wren"})
    return out


class Ordering(unittest.TestCase):
    """Layout with a real system message (system_role="native"), where the order is easiest to see."""

    def build(self, system_role="native", **kw):
        args = dict(card=CARD, user_name="Sam", history=history(), now=NOW)
        args.update(kw)
        return PromptBuilder(system_role=system_role).build(**args)

    def test_layout(self):
        p = self.build(summary="SUMMARY: they talked about tea.", events=["EVENT: Sam waves."],
                       contexts=[{"key": "scene", "text": "CTX-TAIL: rain on the roof.", "position": "tail"},
                                 {"key": "rules", "text": "CTX-SYS: keep it cosy.", "position": "system"}],
                       history=history() + [{"role": "user", "text": "tell me about the fern"}])
        msgs = p.messages
        system = msgs[0]["content"]
        self.assertEqual(msgs[0]["role"], "system")
        # 1-3 in the system message, in order: frame, card, scenario, examples, lore, summary, pinned contexts
        order = [system.index(s) for s in ("You are Wren", "Wren runs a plant shop", "A rainy afternoon",
                                           "Hello, love", "LORE-ALWAYS", "LORE-FERN", "SUMMARY", "CTX-SYS")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("LORE-CACTUS", system)
        self.assertNotIn("CTX-TAIL", system)
        # 4: history in order, alternating, after the system message
        self.assertEqual([m["role"] for m in msgs[1:]], ["user", "assistant"] * 4 + ["user"])
        self.assertEqual(msgs[1]["content"], "user line 0")
        self.assertEqual(msgs[-2]["content"], "char line 3")
        # 5: the tail is the very end of the last message, after the user's words
        last = msgs[-1]["content"]
        self.assertTrue(last.startswith("tell me about the fern"))
        tail = last[last.index(TAIL_MARK):]
        for s in ("Time: Thursday 10 December 2026, 14:45", "CTX-TAIL", "Just now: EVENT: Sam waves.",
                  "Reply as Wren"):
            self.assertIn(s, tail)
        self.assertLess(tail.index("CTX-TAIL"), tail.index("Just now"))
        self.assertLess(tail.index("Just now"), tail.index("Reply as Wren"))

    def test_volatile_changes_leave_the_prefix_alone(self):
        """Only the last message differs when time, contexts or events change: llama.cpp's
        prompt cache can reuse everything before it."""
        a = self.build(now=datetime(2026, 12, 10, 9, 0), contexts=[{"key": "scene", "text": "sunny"}])
        b = self.build(now=datetime(2026, 12, 10, 21, 7), contexts=[{"key": "scene", "text": "stormy"}],
                       events=["a door slams"])
        self.assertEqual(a.messages[:-1], b.messages[:-1])
        self.assertNotEqual(a.messages[-1], b.messages[-1])

    def test_next_turn_extends_the_previous_prompt(self):
        """Turn N+1's prompt starts with turn N's prompt minus the tail."""
        h = history(2) + [{"role": "user", "text": "a question"}]
        a = self.build(history=h)
        b = self.build(history=h + [{"role": "char", "text": "a reply"}, {"role": "user", "text": "next"}])
        self.assertEqual(a.messages[:-1], b.messages[:len(a.messages) - 1])
        self.assertTrue(a.messages[-1]["content"].startswith(b.messages[len(a.messages) - 1]["content"]))

    def test_time_is_floored_to_15_minutes(self):
        self.assertEqual(floor_time(NOW), datetime(2026, 12, 10, 14, 45))
        self.assertEqual(floor_time(datetime(2026, 1, 1, 0, 14, 59)), datetime(2026, 1, 1, 0, 0))

    def test_macros(self):
        p = self.build()
        self.assertIn("Wren runs a plant shop. Sam is a regular.", p.messages[0]["content"])
        self.assertEqual(macros("<USER> meets <BOT>, {{ Char }}", "W", "S"), "S meets W, W")

    def test_macros_typed_into_the_chat(self):
        # an event's names are filled in the turn it arrives, and must stay so once it is history
        p = self.build(history=[{"role": "event", "text": "{{user}} and {{char}} sit down."},
                                {"role": "char", "text": "Comfy?"}, {"role": "user", "text": "Very, {{char}}."}])
        sent = "\n".join(m["content"] for m in p.messages)
        self.assertIn("(Sam and Wren sit down.)", sent)
        self.assertIn("Very, Wren.", sent)
        self.assertNotIn("{{", sent)

    def test_card_system_prompt_replaces_the_frame(self):
        card = dict(CARD, system_prompt="CUSTOM FRAME for {{char}}. {{original}}")
        system = self.build(card=card).messages[0]["content"]
        self.assertTrue(system.startswith("CUSTOM FRAME for Wren. You are Wren"))

    def test_the_laughing_rule_needs_the_laughing_emotion(self):
        rule = "[laughing] makes Wren laugh out loud"
        self.assertIn(rule, self.build().messages[0]["content"])
        few = dict(CARD, extensions={"parley": {"emotions": {"calm": "", "sad": ""}}})
        system = self.build(card=few).messages[0]["content"]
        self.assertIn("Tags: [calm], [sad].", system)
        self.assertNotIn("laughing", system)
        self.assertNotIn("{laughing}", system)

    def test_post_history_instructions(self):
        card = dict(CARD, post_history_instructions="Stay brief. {{original}}")
        last = self.build(card=card).messages[-1]["content"]
        self.assertIn("Stay brief. Reply as Wren", last)

    def test_history_starting_with_the_character_gets_an_opener(self):
        msgs = self.build(history=[{"role": "char", "text": "[happy] Welcome in!"}]).messages
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"], OPENER)
        self.assertTrue(msgs[3]["content"].startswith(TAIL_MARK))

    def test_same_roles_merge_and_lines_are_labelled(self):
        h = [{"role": "user", "text": "hi"}, {"role": "note", "text": "Sam sits down."},
             {"role": "event", "text": "Sam touches Wren's hand."}, {"role": "char", "text": "Oh!"},
             {"role": "char", "text": "Hello."}, {"role": "user", "text": "  "}]
        msgs = self.build(history=h).messages
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"], "hi\n\n(Sam sits down.)\n\n(Sam touches Wren's hand.)")
        self.assertEqual(msgs[2]["content"], "Oh!\n\nHello.")

    def test_continue_instruction(self):
        last = self.build(history=history(1), instruction=CONTINUE_INSTRUCTION).messages[-1]
        self.assertEqual(last["role"], "user")
        self.assertIn("Continue speaking as Wren", last["content"])

    def test_lore_selection(self):
        self.assertEqual(select_lore(CARD["character_book"], "nothing relevant"),
                         ["LORE-ALWAYS: the shop opened in 2019."])
        self.assertEqual(select_lore(CARD["character_book"], "the FERN looks sad"),
                         ["LORE-ALWAYS: the shop opened in 2019.", "LORE-FERN: the fern is called Gerald."])
        self.assertEqual(select_lore(None, "x"), [])

    def test_the_scenario_setting_and_lore(self):
        book = {"entries": [{"keys": ["umbrella"], "content": "LORE-UMBRELLA: the shop lends umbrellas."},
                            {"keys": ["fern", "rain"], "content": "LORE-DRIP: the roof drips onto the ferns."}]}
        h = [{"role": "user", "text": "Is the fern all right in this rain?"}]
        system = self.build(history=h, scenario="SETTING: a storm outside.", scenario_lore=book).messages[0]["content"]
        # the card's scenario, then the chat's setting, in one section
        self.assertIn("## Scenario\nA rainy afternoon in the shop.\n\nSETTING: a storm outside.", system)
        # the card's entries first, then the scenario's, each in its own stable order
        self.assertEqual([line.split(":")[0] for line in system.split("## Background\n")[1].splitlines()[:3]],
                         ["LORE-ALWAYS", "LORE-FERN", "LORE-DRIP"])
        self.assertNotIn("LORE-UMBRELLA", system)
        self.assertNotIn("## Scenario", self.build(card=dict(CARD, scenario="")).messages[0]["content"])

    def test_say_and_narrate_instructions(self):
        last = self.build(history=history(1), instruction=say_instruction("the  new\nseedlings")).messages[-1]
        self.assertIn(f"In this reply, Wren {SAY_MARK}, in their own words: the new seedlings\n"
                      "Reply as Wren", last["content"])
        last = self.build(history=history(1), closing=narrate_instruction("The bell rings.")).messages[-1]
        self.assertIn(f"For this one turn you are the narrator, not Wren: {NARRATE_MARK}", last["content"])
        self.assertTrue(last["content"].endswith("no name label.)"))                 # last in the tail
        self.assertIn("Never speak as Wren or Sam", last["content"])
        self.assertNotIn("Reply as Wren", last["content"])                  # it replaces the closing


def assert_alternates(test, messages, system_role):
    roles = [m["role"] for m in messages]
    if system_role == "native":
        test.assertEqual(roles[0], "system")
        roles = roles[1:]
    test.assertNotIn("system", roles)
    test.assertEqual(roles, ["user", "assistant"] * (len(roles) // 2) + ["user"], roles)


class MergedSystemBlock(unittest.TestCase):
    """system_role="merge", the default (templates such as Mistral v3 Tekken have no system
    role): the system block opens the first user turn."""

    def build(self, system_role="merge", **kw):
        args = dict(card=CARD, user_name="Sam", history=history(), now=NOW)
        args.update(kw)
        return PromptBuilder(system_role=system_role).build(**args)

    def test_merge_is_the_default(self):
        self.assertEqual(PromptBuilder().system_role, "merge")
        with self.assertRaises(ValueError):
            PromptBuilder(system_role="sometimes")

    def test_no_system_message_and_the_block_opens_the_first_user_turn(self):
        merged, native = self.build(), self.build(system_role="native")
        self.assertNotIn("system", [m["role"] for m in merged.messages])
        self.assertEqual(merged.messages[0]["role"], "user")
        self.assertEqual(merged.messages[0]["content"],
                         native.messages[0]["content"] + "\n\n" + native.messages[1]["content"])
        self.assertEqual(merged.messages[1:], native.messages[2:])
        self.assertEqual(merged.stats["system_role"], "merge")

    def test_the_leading_text_is_the_same_in_every_request(self):
        """The system block is the first text of every request, whatever the history and tail,
        so llama.cpp's prompt cache always reuses it."""
        native_system = self.build(system_role="native").messages[0]["content"]
        variants = [
            self.build(),
            self.build(now=datetime(2026, 12, 11, 8, 0), events=["a door slams"],
                       contexts=[{"key": "scene", "text": "stormy"}]),
            self.build(history=[]),
            self.build(history=[{"role": "char", "text": "Welcome in!"}]),
            self.build(history=history(30)[-5:]),        # older history already dropped
        ]
        for p in variants:
            self.assertTrue(p.messages[0]["content"].startswith(native_system + "\n\n"))

    def test_volatile_changes_and_next_turns_keep_the_prefix(self):
        a = self.build(now=datetime(2026, 12, 10, 9, 0), contexts=[{"key": "scene", "text": "sunny"}])
        b = self.build(now=datetime(2026, 12, 10, 21, 7), contexts=[{"key": "scene", "text": "stormy"}])
        self.assertEqual(a.messages[:-1], b.messages[:-1])
        h = history(2) + [{"role": "user", "text": "a question"}]
        c = self.build(history=h)
        d = self.build(history=h + [{"role": "char", "text": "a reply"}, {"role": "user", "text": "next"}])
        self.assertEqual(c.messages[:-1], d.messages[:len(c.messages) - 1])
        self.assertTrue(c.messages[-1]["content"].startswith(d.messages[len(c.messages) - 1]["content"]))

    def test_a_single_turn_holds_system_words_and_tail_in_order(self):
        msgs = self.build(history=[{"role": "user", "text": "hello there"}]).messages
        self.assertEqual(len(msgs), 1)
        text = msgs[0]["content"]
        self.assertLess(text.index("You are Wren"), text.index("hello there"))
        self.assertLess(text.index("hello there"), text.index(TAIL_MARK))

    def test_strict_alternation_for_any_history(self):
        shapes = [
            [],
            [{"role": "char", "text": "greeting"}],
            [{"role": "user", "text": "u"}],
            [{"role": "char", "text": "c1"}, {"role": "char", "text": "c2 (continue)"}],
            [{"role": "event", "text": "e1"}, {"role": "event", "text": "e2"}],
            [{"role": "char", "text": "g"}, {"role": "note", "text": "n"}, {"role": "event", "text": "e"},
             {"role": "user", "text": "u"}, {"role": "narration", "text": "r"}, {"role": "char", "text": "c"},
             {"role": "char", "text": "c again"}, {"role": "system", "text": "s"}],
            [{"role": "user", "text": "u1"}, {"role": "user", "text": "u2"}, {"role": "char", "text": ""},
             {"role": "char", "text": "c"}, {"role": "user", "text": "u3"}],
        ]
        for mode in ("merge", "native"):
            for h in shapes:
                with self.subTest(mode=mode, history=[x["role"] for x in h]):
                    assert_alternates(self, self.build(system_role=mode, history=h).messages, mode)

    def test_events_and_notes_merge_into_the_users_turn(self):
        h = [{"role": "char", "text": "g"}, {"role": "event", "text": "Sam waves."},
             {"role": "user", "text": "hi"}, {"role": "note", "text": "Sam sits."}]
        msgs = self.build(history=h).messages
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertTrue(msgs[2]["content"].startswith("(Sam waves.)\n\nhi\n\n(Sam sits.)\n\n" + TAIL_MARK))


class BudgetLimits(unittest.TestCase):
    def grown(self, n, context=4096):
        h = [{"role": ("user", "char", "note", "event")[i % 4], "text": f"line {i} " + "word " * (3 + i % 9), "id": i}
             for i in range(n)]
        budgets = Budgets(context=context, reply=200)
        return budgets, PromptBuilder(budgets).build(card=CARD, user_name="Sam", history=h, now=NOW)

    def test_room_is_left_for_the_answer_and_a_wrong_estimate(self):
        budgets, p = self.grown(900)
        self.assertGreater(p.stats["dropped_messages"], 0)
        self.assertLessEqual(p.stats["total"] + 200 + 4096 // 10, 4096)
        self.assertEqual(p.stats["budget"], budgets.prompt)
        self.assertGreater(p.stats["total"], 2000)

    def test_the_start_of_the_history_moves_in_steps(self):
        # one more line a turn: the first kept line stays put for many turns, so the model's cache holds
        starts = [self.grown(n)[1].stats["first_kept_id"] for n in range(600, 700)]
        self.assertEqual(starts, sorted(starts))
        self.assertLessEqual(len(set(starts)), 5)
        self.assertGreater(starts[-1], starts[0])

    def test_history_keeps_the_newest_messages(self):
        budgets = Budgets(context=1700, reply=200)
        long_history = [{"role": "user" if i % 2 == 0 else "char", "text": f"message {i} " + "word " * 40}
                        for i in range(40)]
        p = PromptBuilder(budgets).build(card=CARD, user_name="Sam", history=long_history, now=NOW)
        self.assertGreater(p.stats["dropped_messages"], 0)
        self.assertIn("history", p.stats["truncated"])
        self.assertLessEqual(p.stats["total"], budgets.context - budgets.reply + 50)
        # history ends with the character, so the tail is its own final user message
        self.assertTrue(p.messages[-1]["content"].startswith(TAIL_MARK))
        self.assertEqual((p.messages[-2]["role"], p.messages[-2]["content"][:11]), ("assistant", "message 39 "))
        self.assertEqual((p.messages[-3]["role"], p.messages[-3]["content"][:11]), ("user", "message 38 "))
        joined = " ".join(m["content"] for m in p.messages)
        self.assertNotIn("message 0 ", joined)

    def test_the_newest_message_always_stays(self):
        p = PromptBuilder(Budgets(context=600, reply=200, system=300, tail=100)).build(
            card=CARD, user_name="Sam", history=[{"role": "user", "text": "x " * 2000}], now=NOW)
        self.assertEqual(p.stats["history_messages"], 1)

    def test_examples_go_first_when_the_system_block_is_too_big(self):
        card = dict(CARD, mes_example="<START>\n" + "{{char}}: example line. " * 200)
        p = PromptBuilder(Budgets(system=800)).build(card=card, user_name="Sam", history=history(1), now=NOW)
        self.assertIn("example_dialogue", p.stats["truncated"])
        self.assertNotIn("example line", p.messages[0]["content"])
        self.assertIn("Wren runs a plant shop", p.messages[0]["content"])

    def test_card_is_cut_to_the_system_budget(self):
        card = dict(CARD, description="long " * 3000, mes_example="")
        p = PromptBuilder(Budgets(system=600)).build(card=card, user_name="Sam", history=history(1), now=NOW)
        self.assertIn("card", p.stats["truncated"])
        self.assertLessEqual(p.stats["system"], 620)

    def test_lore_budget(self):
        entries = [f"LORE-{i}: " + "detail " * 50 for i in range(10)]
        p = PromptBuilder(Budgets(lore=200)).build(card=CARD, user_name="Sam", history=history(1), now=NOW, lore=entries)
        self.assertLessEqual(p.stats["lore"], 210)
        self.assertIn("LORE-0", p.messages[0]["content"])
        self.assertNotIn("LORE-9", p.messages[0]["content"])

    def test_summary_keeps_its_end(self):
        summary = "OLDEST " + "filler " * 1000 + "NEWEST"
        p = PromptBuilder(Budgets(summary=100)).build(card=CARD, user_name="Sam", history=history(1), now=NOW,
                                                      summary=summary)
        self.assertIn("NEWEST", p.messages[0]["content"])
        self.assertNotIn("OLDEST", p.messages[0]["content"])

    def test_tail_budget_drops_old_events_first(self):
        events = [f"EVENT-{i} " + "happened " * 30 for i in range(10)]
        p = PromptBuilder(Budgets(tail=200)).build(card=CARD, user_name="Sam", history=history(1), now=NOW,
                                                   events=events)
        tail = p.messages[-1]["content"]
        self.assertIn("EVENT-9", tail)
        self.assertNotIn("EVENT-0 ", tail)
        self.assertLessEqual(p.stats["tail"], 200)

    def test_estimate(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("a" * 400), 100)


if __name__ == "__main__":
    unittest.main()


class SpeakerLabelHistory(unittest.TestCase):
    """Older replies stored as "Wren: ..." must not teach the model to keep labelling itself."""

    def test_labels_are_removed_from_assistant_history(self):
        hist = [{"role": "user", "text": "hi"}, {"role": "char", "sender": "Wren", "text": "Wren: [happy] Hello!"},
                {"role": "user", "text": "how are you?"}]
        p = PromptBuilder(system_role="merge").build(card=CARD, user_name="Sam", history=hist, now=NOW)
        assistant = [m["content"] for m in p.messages if m["role"] == "assistant"]
        self.assertIn("[happy] Hello!", assistant)
        self.assertFalse(any(a.startswith("Wren:") for a in assistant))

    def test_frame_forbids_the_label(self):
        p = PromptBuilder(system_role="merge").build(card=CARD, user_name="Sam", history=[{"role": "user", "text": "hi"}], now=NOW)
        self.assertIn('never start with "Wren:"', p.messages[0]["content"])


class RepeatedLines(unittest.TestCase):
    """A line of the character's that repeats one of its last few is left out of the history (the
    first one stays), so a model in a reply loop doesn't see the line again and again."""

    def build(self, hist):
        return PromptBuilder(system_role="native").build(card=CARD, user_name="Sam", history=hist, now=NOW)

    def loop(self, times):
        hist = [{"role": "user", "text": "hi"}, {"role": "char", "sender": "Wren", "text": "[happy] Well, well!"}]
        for i in range(times):
            hist += [{"role": "user", "text": f"question {i}"}, {"role": "char", "sender": "Wren", "text": "well, WELL."}]
        return hist + [{"role": "user", "text": "stop it"}]

    def test_a_run_of_one_line_keeps_the_first(self):
        p = self.build(self.loop(5))
        self.assertEqual([m["role"] for m in p.messages], ["system", "user", "assistant", "user"])
        self.assertEqual(p.messages[2]["content"], "[happy] Well, well!")
        self.assertTrue(p.messages[3]["content"].startswith(
            "\n\n".join([f"question {i}" for i in range(5)] + ["stop it", TAIL_MARK])))   # every user line stays
        self.assertEqual(p.stats["repeats"], 5)
        self.assertEqual(self.build(history(3)).stats["repeats"], 0)

    def test_the_next_repeat_leaves_the_prefix_alone(self):
        a, b = self.build(self.loop(2)), self.build(self.loop(3))
        self.assertEqual(a.messages[:-1], b.messages[:-1])

    def test_only_the_last_few_lines_count(self):
        hist = [{"role": "char", "sender": "Wren", "text": "Same old line."}]
        for i in range(REPEAT_WINDOW):
            hist += [{"role": "user", "text": f"q{i}"}, {"role": "char", "sender": "Wren", "text": f"Line {i}."}]
        hist += [{"role": "user", "text": "again"}, {"role": "char", "sender": "Wren", "text": "Same old line."}]
        self.assertEqual(self.build(hist).stats["repeats"], 0)
        hist[-1:-1] = [{"role": "char", "sender": "Wren", "text": "Line 0."}]      # in the window: out
        self.assertEqual(self.build(hist).stats["repeats"], 1)

    def test_other_lines_stay(self):
        hist = [{"role": "user", "text": "Hello there."}, {"role": "char", "sender": "Wren", "text": "Hello there."},
                {"role": "char", "sender": "Robin", "text": "Hello there."},
                {"role": "narration", "text": "Hello there."}, {"role": "user", "text": "Hello there."}]
        p = self.build(hist)
        self.assertEqual(p.stats["repeats"], 0)
        self.assertEqual(json.dumps(p.messages).count("Hello there."), 5)

    def test_line_words(self):
        self.assertEqual(line_words("[happy] *grins* Don’t you DARE, Sam!"), ("dont", "you", "dare", "sam"))
        self.assertEqual(line_words("[sad]"), ())


class GroupPrompts(unittest.TestCase):
    """A chat with several characters: one system block and history whoever speaks, the speaker in the tail."""
    ADA = {"name": "Ada", "description": "{{char}} bakes bread next door.", "personality": "brisk",
           "mes_example": "<START>\n{{user}}: Hi\n{{char}}: Bread's out in ten.", "system_prompt": "SYSTEM-OF-ADA",
           "scenario": "ADA-SITUATION",
           "character_book": {"entries": [{"keys": ["oven"], "content": "{{char}}'s oven is older than she is."}]},
           "extensions": {"parley": {"emotions": {"cheerful": "", "tired": ""}}}}

    def build(self, speaker, hist=None, **kw):
        hist = hist if hist is not None else [
            {"role": "user", "text": "hi both, how is the oven?"}, {"role": "char", "sender": "Wren", "text": "[happy] Hello!"},
            {"role": "char", "sender": "Ada", "text": "Ada: Morning."}, {"role": "user", "text": "tea?"}]
        return PromptBuilder(system_role="merge").build(card=speaker, user_name="Sam", history=hist, now=NOW,
                                                        cast=[CARD, self.ADA], **kw)

    def test_one_system_block_and_history_whoever_speaks(self):
        wren, ada = self.build(CARD), self.build(self.ADA)
        self.assertEqual(wren.messages[:-1], ada.messages[:-1])
        w, a = wren.messages[-1]["content"], ada.messages[-1]["content"]
        self.assertEqual(w[:w.index(TAIL_MARK)], a[:a.index(TAIL_MARK)])
        self.assertIn("Reply as Ada", a)
        self.assertIn("Reply as Wren", w)
        self.assertEqual((wren.stats["speaker"], ada.stats["speaker"]), ("Wren", "Ada"))

    def test_the_system_block_holds_every_card(self):
        system = self.build(self.ADA).messages[0]["content"]
        for part in ("You play Wren and Ada", "## Wren\nWren runs a plant shop", "## Ada\nAda bakes bread",
                     "Ada's personality: brisk", "Wren: Hello, love.", "Ada: Bread's out in ten.",
                     "A rainy afternoon in the shop.", "Ada's oven is older than she is."):
            self.assertIn(part, system)
        for part in ("SYSTEM-OF-ADA", "ADA-SITUATION"):       # a card's own frame and situation stay out
            self.assertNotIn(part, system)

    def test_every_character_line_is_labelled(self):
        assistant = [m["content"] for m in self.build(self.ADA).messages if m["role"] == "assistant"]
        self.assertEqual(assistant, ["Wren: [happy] Hello!\n\nAda: Morning."])

    def test_the_tail_has_the_speakers_tags(self):
        a, w = self.build(self.ADA).messages[-1]["content"], self.build(CARD).messages[-1]["content"]
        self.assertIn("Tags: [cheerful], [tired].", a)
        self.assertIn("[neutral]", w)
        self.assertNotIn("[cheerful]", w)

    def test_repeats_count_per_character(self):
        hist = [{"role": "user", "text": "hi"}, {"role": "char", "sender": "Wren", "text": "Lovely day."},
                {"role": "char", "sender": "Ada", "text": "Lovely day."}, {"role": "user", "text": "yes"},
                {"role": "char", "sender": "Ada", "text": "lovely DAY!"}, {"role": "user", "text": "and?"}]
        p = self.build(self.ADA, hist)
        self.assertEqual(p.stats["repeats"], 1)                 # Ada's second, not her first after Wren's
        self.assertIn("Wren: Lovely day.\n\nAda: Lovely day.", json.loads(json.dumps(p.messages))[1]["content"])

    def test_one_card_is_no_group(self):
        self.assertEqual(PromptBuilder().build(card=CARD, user_name="Sam", history=history(2), now=NOW, cast=[CARD]).messages,
                         PromptBuilder().build(card=CARD, user_name="Sam", history=history(2), now=NOW).messages)

    def test_follow_instruction(self):
        last = self.build(self.ADA, instruction=follow_instruction("Wren")).messages[-1]["content"]
        self.assertIn(f"Ada {FOLLOW_MARK} Wren just said.", last[last.index(TAIL_MARK):])
