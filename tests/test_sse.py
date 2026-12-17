"""Server-sent events parsing and the fake LLM. Stdlib only."""
import asyncio
import json
import unittest

import support  # noqa: F401

from parley.fakellm import FakeLLM
from parley.prompt import PromptBuilder
from parley.sse import LLMError, SSEParser, openai_delta


def event(content=None, finish=None):
    delta = {} if content is None else {"content": content}
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                                  ensure_ascii=False) + "\n\n"


class Parser(unittest.TestCase):
    def test_events_split_across_reads(self):
        stream = (event("Hel") + event("lo") + ": keep-alive\n\n" + event(finish="stop") + "data: [DONE]\n\n").encode()
        p, texts, done = SSEParser(), [], False
        for i in range(0, len(stream), 7):              # awkward read sizes
            for _name, data in p.feed(stream[i:i + 7]):
                text, finished = openai_delta(data)
                texts.append(text)
                done = done or finished
        self.assertEqual("".join(texts), "Hello")
        self.assertTrue(done)

    def test_crlf_multiline_and_event_names(self):
        p = SSEParser()
        out = p.feed(b"event: update\r\ndata: one\r\ndata: two\r\n\r\n")
        self.assertEqual(out, [("update", "one\ntwo")])

    def test_utf8_split_mid_character(self):
        raw = event("café ☕").encode()
        cut = raw.index("☕".encode()) + 1
        p = SSEParser()
        out = p.feed(raw[:cut]) + p.feed(raw[cut:])
        self.assertEqual(openai_delta(out[0][1])[0], "café ☕")

    def test_finish_flushes_an_unterminated_event(self):
        p = SSEParser()
        self.assertEqual(p.feed(b"data: {\"x\": 1}"), [])
        self.assertEqual(p.finish(), [("message", '{"x": 1}')])

    def test_deltas(self):
        self.assertEqual(openai_delta('{"choices":[{"delta":{"role":"assistant"}}]}'), ("", False))
        self.assertEqual(openai_delta('{"choices":[{"text":"legacy"}]}'), ("legacy", False))
        self.assertEqual(openai_delta('{"choices":[]}'), ("", False))
        with self.assertRaisesRegex(LLMError, "context size"):
            openai_delta('{"error":{"message":"context size exceeded"}}')
        with self.assertRaises(LLMError):
            openai_delta("not json")


class Fake(unittest.TestCase):
    def collect(self, llm, messages):
        async def run():
            return "".join([t async for t in llm.stream(messages)])
        return asyncio.run(run())

    def test_echoes_the_users_last_line_and_is_deterministic(self):
        llm = FakeLLM(delay=0)
        msgs = PromptBuilder().build(card={"name": "Wren"}, user_name="Sam",
                                     history=[{"role": "user", "text": "first"}, {"role": "char", "text": "ok"},
                                              {"role": "user", "text": "How is the fern?"}]).messages
        a, b = self.collect(llm, msgs), self.collect(llm, msgs)
        self.assertEqual(a, b)
        self.assertIn("You said: How is the fern", a)
        self.assertTrue(a.startswith("[happy]"))
        self.assertEqual(len(llm.requests), 2)


if __name__ == "__main__":
    unittest.main()
