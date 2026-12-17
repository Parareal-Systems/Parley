"""The rolling summary (docs/ARCHITECTURE.md, Rolling summary): messages that no longer fit the
prompt are folded into the chat's stored summary in the background, with the fake LLM, while
nothing else runs. Driven through turns.Hub with a stand-in connection, so it runs on a bare host
Python; test_protocol.py covers the REST view.
"""
import asyncio
import time
import unittest

import support  # noqa: F401  (makes the brain importable)
from test_actions import Client, NoModel, Runtime

from parley import summary as summary_module
from parley.config import Settings
from parley.fakellm import FakeLLM
from parley.store import Store
from parley.summary import NONE_YET, SUMMARY_MARK, Job, clean_summary, plan, transcript_line

FILLER = "the quick brown fox jumps over the lazy dog and then it naps in the sun"
SMALL = dict(summary=True, summary_idle=0.05, summary_min_messages=4, context_tokens=1000, budget_system=500,
             budget_summary=100, budget_tail=100, llm_max_tokens=60)


class SummaryBase(Runtime):
    SETTINGS = SMALL

    async def asyncSetUp(self):
        await super().asyncSetUp()
        saved = summary_module.AGAIN
        summary_module.AGAIN = 0.01
        self.addCleanup(setattr, summary_module, "AGAIN", saved)

    def fill(self, n: int) -> list[int]:
        ids = []
        for i in range(n):
            role, sender = ("user", "Sam") if i % 2 == 0 else ("char", "Wren")
            ids.append(self.store.add_message(self.chat["id"], role, sender, f"line {i}: {FILLER}.")["id"])
        return ids

    def summary_requests(self) -> list[str]:
        return [c["messages"][-1]["content"] for c in self.llm.completions
                if SUMMARY_MARK in c["messages"][-1]["content"]]

    async def quiet(self, timeout=8.0):
        """Until the summarizer has nothing in flight or scheduled."""
        s = self.hub.summaries
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await asyncio.sleep(0.02)
            if (s.task is None or s.task.done()) and (s.timer is None or s.timer.done()):
                return
        self.fail("the summarizer did not settle")


class Summaries(SummaryBase):

    async def test_dropped_messages_roll_into_the_summary(self):
        ids = self.fill(60)
        self.assertGreater(self.rt.build_prompt().stats["dropped_messages"], 4)
        self.hub.summaries.poke(0)
        await self.quiet()
        stored = self.store.get_summary(self.chat["id"])
        self.assertIsNotNone(stored)
        prompt = self.rt.build_prompt()
        first_kept = prompt.stats["first_kept_id"]
        self.assertLess(stored["upto_id"], first_kept)
        left = [i for i in ids if stored["upto_id"] < i < first_kept]
        self.assertLess(len(left), 4)                  # fewer than summary_min_messages wait for the next one
        # It rolled: several requests, each starting from the summary the one before wrote
        requests = self.summary_requests()
        self.assertGreaterEqual(len(requests), 2)
        self.assertIn(f"Summary so far:\n{NONE_YET}", requests[0])
        self.assertIn("Sam: line 0: the quick brown fox", requests[0])
        self.assertIn(FakeLLM.summarize(requests[0]), requests[1])
        self.assertTrue(stored["text"].startswith(FakeLLM.summarize(requests[0])))
        # The prompt shows it, and its history starts after the last message it covers
        system = prompt.messages[0]["content"]
        self.assertIn("## Earlier in this conversation\n" + stored["text"], system)
        covered = self.store.get_message(stored["upto_id"])["text"]
        self.assertNotIn(covered, str(prompt.messages))
        after = self.store.get_message(first_kept)["text"]
        self.assertIn(after, str(prompt.messages))
        self.assertEqual(self.rt.inspect()["summary"]["upto_id"], stored["upto_id"])

    async def test_a_turn_stops_a_summary_which_runs_again_later(self):
        self.fill(60)
        self.llm.complete_delay = 1.0
        self.hub.summaries.poke(0)
        while self.hub.summaries.task is None:
            await asyncio.sleep(0.01)
        task = self.hub.summaries.task
        self.llm.complete_delay = 0.01
        await self.rt.say("Hello again.")
        await asyncio.sleep(0.05)
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.store.get_summary(self.chat["id"]))
        await self.settle()
        await self.quiet()
        self.assertIsNotNone(self.store.get_summary(self.chat["id"]))

    async def test_nothing_runs_while_the_model_is_not_ready(self):
        self.fill(60)
        self.hub.models = NoModel()
        self.hub.summaries.poke(0)
        await self.quiet()
        self.assertEqual(self.summary_requests(), [])

    async def test_nothing_runs_while_another_chat_is_busy(self):
        self.fill(60)
        other_chat = self.store.create_chat(self.character["id"], [])
        other = self.hub.attach(other_chat, self.character, Client())
        other.pending_events.append({"text": "A bell rings.", "source": "test"})     # a turn is about to start
        self.hub.summaries.poke(0)
        await self.quiet()
        self.assertEqual(self.summary_requests(), [])
        other.pending_events.clear()
        self.hub.summaries.poke(0)
        await self.quiet()
        self.assertTrue(self.summary_requests())

    async def test_deleting_what_it_covers_drops_it(self):
        ids = self.fill(60)
        self.hub.summaries.poke(0)
        await self.quiet()
        upto = self.store.get_summary(self.chat["id"])["upto_id"]
        # deleting newer messages keeps it ...
        self.assertEqual(self.store.delete_messages([i for i in ids if i > upto]), [])
        self.assertIsNotNone(self.store.get_summary(self.chat["id"]))
        # ... a rollback into what it covers drops it, and it is written again later
        await self.rt.command("rollback")
        self.assertIsNone(self.store.get_summary(self.chat["id"]))
        self.assertEqual(self.client.frames("notice")[-1]["command"], "rollback")

    async def test_a_summary_does_not_replace_messages_that_still_fit(self):
        self.fill(10)                                   # everything fits: nothing to summarise
        self.hub.summaries.poke(0)
        await self.quiet()
        self.assertEqual(self.summary_requests(), [])
        self.assertEqual(self.rt.build_prompt().stats["dropped_messages"], 0)


class Debounced(SummaryBase):
    SETTINGS = dict(SMALL, summary_min_messages=60)

    async def test_too_few_dropped_messages_wait(self):
        self.fill(60)
        self.hub.summaries.poke(0)
        await self.quiet()
        self.assertEqual(self.summary_requests(), [])


class Off(SummaryBase):
    SETTINGS = dict(SMALL, summary=False)

    async def test_off_means_neither_written_nor_used(self):
        self.fill(60)
        self.hub.summaries.poke(0)
        await self.quiet()
        self.assertEqual(self.summary_requests(), [])
        self.store.set_summary(self.chat["id"], "An old summary.", 10)
        prompt = self.rt.build_prompt()
        self.assertNotIn("An old summary.", str(prompt.messages))
        self.assertIsNone(self.rt.inspect()["summary"])


class Parts(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        cid = self.store.add_character({"name": "Wren"})["id"]
        self.chat = self.store.create_chat(cid)["id"]

    def test_transcript_lines(self):
        def line(role, text, heard=None, sender="Wren"):
            return transcript_line({"role": role, "text": text, "heard_text": heard, "sender": sender}, "Wren", "Sam")
        self.assertEqual(line("user", "Hi  there", sender="Sam"), "Sam: Hi there")
        self.assertEqual(line("char", "[happy] *waves* Hello! [tender] Come in."), "Wren: Hello! Come in.")
        self.assertEqual(line("char", "[happy] Hello! Come in.", heard="[happy] Hello!"), "Wren: Hello!")
        self.assertEqual(line("event", "A bell rings.", sender="test"), "(A bell rings.)")
        self.assertEqual(line("event", "{{user}} waves at {{char}}.", sender="test"), "(Sam waves at Wren.)")
        self.assertEqual(line("narration", "Night falls."), "(Narrator: Night falls.)")
        self.assertEqual(line("char", ""), "")
        self.assertEqual(line("char", "[happy]"), "")

    def test_plan_takes_what_fell_out_oldest_first_one_chunk_at_a_time(self):
        settings = Settings.load(env={}, data_dir="/nonexistent", summary_min_messages=3, context_tokens=1000,
                                 budget_summary=100)
        ids = [self.store.add_message(self.chat, "user", "Sam", f"line {i}: {FILLER}")["id"] for i in range(40)]
        self.assertIsNone(plan(self.store, self.chat, ids[2], settings, "Wren", "Sam"))       # 2 < 3
        job = plan(self.store, self.chat, ids[3], settings, "Wren", "Sam")
        self.assertEqual((job.lines[0][:11], job.upto_id, job.base), ("Sam: line 0", ids[2], None))
        job = plan(self.store, self.chat, ids[39], settings, "Wren", "Sam")
        self.assertLess(job.upto_id, ids[38])                                       # one chunk's worth
        self.store.set_summary(self.chat, "Before.", job.upto_id)
        nxt = plan(self.store, self.chat, ids[39], settings, "Wren", "Sam")
        self.assertEqual(nxt.base["text"], "Before.")
        self.assertTrue(nxt.lines[0].startswith(f"Sam: line {ids.index(job.upto_id) + 1}:"))
        self.assertIsNone(plan(self.store, self.chat, None, settings, "Wren", "Sam"))

    def test_clean_summary(self):
        self.assertEqual(clean_summary("Summary: Sam met Wren.", 100), "Sam met Wren.")
        self.assertEqual(clean_summary("**Updated summary:** Sam met Wren.\n\n\n\nThey had tea.", 100),
                         "Sam met Wren.\n\nThey had tea.")
        self.assertEqual(clean_summary("  ", 100), "")
        self.assertLessEqual(len(clean_summary("word " * 1000, 10)), 80)

    def test_the_fake_llm_summarises_deterministically(self):
        job = Job(1, {"text": "Sam met Wren."}, ["Sam: Hello.", "Wren: Hi."], 5)
        from parley.summary import summary_messages
        text = summary_messages(job, "Wren", "Sam", 100)[0]["content"]
        self.assertIn("at most 60 words", text)
        self.assertEqual(FakeLLM.summarize(text), "Sam met Wren. Then 2 more lines, the last: Wren: Hi.")

    def test_the_store_keeps_one_summary_per_chat(self):
        a = self.store.add_message(self.chat, "user", "Sam", "a")["id"]
        b = self.store.add_message(self.chat, "user", "Sam", "b")["id"]
        self.store.set_summary(self.chat, "First.", a)
        self.store.set_summary(self.chat, "Second.", b)
        self.assertEqual({k: v for k, v in self.store.get_summary(self.chat).items() if k != "updated"},
                         {"text": "Second.", "upto_id": b})
        self.assertEqual(self.store.delete_messages([b]), [self.chat])               # it covered b
        self.assertIsNone(self.store.get_summary(self.chat))
        self.store.set_summary(self.chat, "Again.", a)
        self.assertTrue(self.store.clear_summary(self.chat))
        self.assertFalse(self.store.clear_summary(self.chat))


if __name__ == "__main__":
    unittest.main()
