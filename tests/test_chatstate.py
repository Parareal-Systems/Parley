"""Contexts, flags and flag expressions (docs/ARCHITECTURE.md, Data model), and how they reach the prompt. Stdlib only."""
import unittest
from datetime import datetime

import support  # noqa: F401

from parley.chatstate import Contexts, FlagExprError, Flags, StateError, compile_flag_expr, eval_flag_expr
from parley.prompt import PromptBuilder

CARD = {"name": "Wren", "description": "A shopkeeper."}


class FlagExpressions(unittest.TestCase):
    def test_truth_table(self):
        flags = {"pose.sitting", "mood.calm", "door.open"}
        cases = {
            "": True, "pose.sitting": True, "pose.standing": False, "!pose.standing": True,
            "pose.sitting & mood.calm": True, "pose.sitting, mood.angry": False,
            "pose.standing | mood.calm": True, "!(pose.sitting & door.open)": False,
            "(pose.standing | door.open) & !mood.angry": True, "pose.*": True, "weather.*": False,
            "!!pose.sitting": True,
        }
        for expr, expected in cases.items():
            with self.subTest(expr=expr):
                self.assertIs(eval_flag_expr(expr, flags), expected)

    def test_precedence_and_binds_tighter_than_or(self):
        self.assertTrue(eval_flag_expr("a | b & c", {"a"}))
        self.assertFalse(eval_flag_expr("a | b & c", {"b"}))

    def test_syntax_errors(self):
        for expr in ("a &", "(a | b", "a b", "&", "a ) b", "a $ b"):
            with self.subTest(expr=expr), self.assertRaises(FlagExprError):
                compile_flag_expr(expr)


class ContextEntries(unittest.TestCase):
    def test_set_replaces_only_the_same_key(self):
        c = Contexts()
        c.set("scene", "It is raining.", now=0)
        c.set("body.wren", "Wren is sitting.", now=0)
        c.set("scene", "The rain stopped.", now=1)
        self.assertEqual([(x.key, x.text) for x in c.all(now=2)],
                         [("body.wren", "Wren is sitting."), ("scene", "The rain stopped.")])

    def test_clear_by_key_and_prefix(self):
        c = Contexts()
        for key in ("body.wren", "body.sam", "scene", "client.music"):
            c.set(key, key, now=0)
        self.assertEqual(c.clear(key="scene"), 1)
        self.assertEqual(c.clear(key="missing"), 0)
        self.assertEqual(c.clear(prefix="body."), 2)
        self.assertEqual([x.key for x in c.all(now=0)], ["client.music"])
        with self.assertRaises(StateError):
            c.clear()

    def test_ttl(self):
        c = Contexts()
        c.set("flash", "A camera flash.", ttl=5, now=100)
        self.assertEqual(len(c.all(now=104)), 1)
        self.assertEqual(len(c.all(now=105)), 0)

    def test_when_filters_by_flags(self):
        c = Contexts()
        c.set("seat", "Wren is on the sofa.", when="pose.sitting", now=0)
        c.set("scene", "The shop is quiet.", now=0)
        self.assertEqual([x.key for x in c.active({"pose.sitting"}, now=0)], ["scene", "seat"])
        self.assertEqual([x.key for x in c.active(set(), now=0)], ["scene"])

    def test_validation(self):
        c = Contexts()
        bad = [dict(key="", text="x"), dict(key="has space", text="x"), dict(key=5, text="x"),
               dict(key="k", text=None), dict(key="k", text="x" * 5000), dict(key="k", text="x", position="middle"),
               dict(key="k", text="x", when="a &"), dict(key="k", text="x", ttl=0), dict(key="k", text="x", ttl="5")]
        for kwargs in bad:
            with self.subTest(**{k: str(v)[:20] for k, v in kwargs.items()}), self.assertRaises(StateError):
                c.set(**kwargs)


class FlagSet(unittest.TestCase):
    def test_set_clear_and_namespaces(self):
        f = Flags()
        self.assertTrue(f.apply(["pose.sitting", "mood.calm", "mood.happy"], [], now=0))
        self.assertEqual(f.names(now=0), ["mood.calm", "mood.happy", "pose.sitting"])
        self.assertTrue(f.apply([], ["mood.*"], now=0))
        self.assertEqual(f.names(now=0), ["pose.sitting"])
        self.assertFalse(f.apply([], ["not.there"], now=0))

    def test_exclusive_clears_the_rest_of_its_namespace(self):
        f = Flags()
        f.apply(["pose.sitting", "pose.kneeling", "mood.calm"], [], now=0)
        f.apply([{"name": "pose.standing", "exclusive": True}], [], now=0)
        self.assertEqual(f.names(now=0), ["mood.calm", "pose.standing"])

    def test_expiry_by_time_and_by_messages(self):
        f = Flags()
        f.apply([{"name": "cooldown.wave", "ttl": 10}, {"name": "topic.tea", "ttl_msgs": 2}], [], now=0, msg_count=5)
        self.assertEqual(f.names(now=9, msg_count=6), ["cooldown.wave", "topic.tea"])
        self.assertEqual(f.names(now=10, msg_count=6), ["topic.tea"])
        self.assertEqual(f.names(now=10, msg_count=7), [])

    def test_rows_round_trip(self):
        f = Flags()
        f.apply([{"name": "a.b", "ttl": 5}], [], now=1)
        g = Flags(f.rows())
        self.assertEqual(g.names(now=2), ["a.b"])
        self.assertEqual(g.names(now=7), [])

    def test_validation(self):
        f = Flags()
        for set_items, clear_items in ((["bad name"], []), ([{"name": ""}], []), ([5], []), ("a", []),
                                       ([{"name": "a", "ttl": -1}], []), ([], ["bad*"]), ([], [7])):
            with self.subTest(set=set_items, clear=clear_items), self.assertRaises(StateError):
                f.apply(set_items, clear_items, now=0)
        self.assertEqual(f.names(now=0), [])     # nothing half-applied


class IntoThePrompt(unittest.TestCase):
    def test_active_contexts_go_to_the_tail_and_system_block(self):
        c, f = Contexts(), Flags()
        f.apply(["weather.rain"], [], now=0)
        c.set("scene", "CTX-RAIN: rain drums on the glass roof.", when="weather.rain", now=0)
        c.set("scene.sun", "CTX-SUN: the sun is out.", when="weather.sun", now=0)
        c.set("rules", "CTX-RULES: Wren never swears.", position="system", now=0)
        active = [x.to_dict() for x in c.active(f.names(now=0), now=0)]
        p = PromptBuilder().build(card=CARD, user_name="Sam", history=[{"role": "user", "text": "hi"}],
                                  contexts=active, now=datetime(2026, 12, 10, 12, 0))
        self.assertIn("CTX-RULES", p.messages[0]["content"])
        self.assertIn("CTX-RAIN", p.messages[-1]["content"])
        joined = "".join(m["content"] for m in p.messages)
        self.assertNotIn("CTX-SUN", joined)


if __name__ == "__main__":
    unittest.main()
