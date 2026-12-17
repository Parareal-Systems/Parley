"""The OpenAI-compatible streaming client against a local stand-in server (loopback only).
Needs aiohttp, so it runs in the brain image and is skipped on a bare host Python."""
import asyncio
import json
import unittest

import support

if support.HAVE_AIOHTTP:
    from aiohttp import web

    from parley.llm import LLMError, OpenAIClient


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Client(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.disconnected = asyncio.Event()
        self.mode = "ok"
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.completions)
        app.router.add_get("/v1/models", self.models)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = f"http://127.0.0.1:{self.runner.addresses[0][1]}/v1"
        self.sampling = {"temperature": 0.7, "top_p": 1.0, "min_p": 0.05, "dry_multiplier": 0.8,
                         "dry_base": 1.75, "dry_allowed_length": 2}
        self.client = OpenAIClient(self.base, model="test-model", api_key="k", max_tokens=50,
                                   sampling=self.sampling)

    async def asyncTearDown(self):
        await self.client.close()
        await self.runner.cleanup()

    async def models(self, _request):
        return web.json_response({"object": "list", "data": [{"id": "test-model"}]})

    async def completions(self, request):
        body = await request.json()
        self.requests.append({"body": body, "auth": request.headers.get("Authorization")})
        if self.mode == "error":
            return web.json_response({"error": {"message": "the model is not loaded"}}, status=503)
        if self.mode in ("no_grammar", "bad_request") and ("grammar" in body or self.mode == "bad_request"):
            # what an OpenAI-compatible server without llama.cpp's extras says
            return web.json_response({"error": {"message": "Unrecognized request argument supplied: grammar",
                                                "type": "invalid_request_error"}}, status=400)
        if not body.get("stream"):
            return web.json_response({"choices": [{"index": 0, "finish_reason": "stop",
                                                   "message": {"role": "assistant", "content": " sit_down"}}]})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        pieces = ["Hello", " there", ", friend.", " How", " are you?"]
        if self.mode == "slow":
            pieces = pieces * 50
        try:
            await resp.write(b": ping\n\n")
            await resp.write(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
            if self.mode == "reasoning":
                await resp.write(b'data: {"choices":[{"delta":{"reasoning_content":"Let me think..."}}]}\n\n')
            for p in pieces:
                data = json.dumps({"choices": [{"delta": {"content": p}, "finish_reason": None}]})
                await resp.write(f"data: {data}\n\n".encode())
                if self.mode == "slow":
                    await asyncio.sleep(0.02)
            await resp.write(b"data: [DONE]\n\n")
        except ConnectionResetError:        # the client went away: what the cancel test waits for
            self.disconnected.set()
        return resp

    async def test_stream(self):
        text = "".join([t async for t in self.client.stream([{"role": "user", "content": "hi"}], stop=["\nSam:"])])
        self.assertEqual(text, "Hello there, friend. How are you?")
        body = self.requests[0]["body"]
        self.assertEqual((body["model"], body["stream"], body["max_tokens"], body["stop"]),
                         ("test-model", True, 50, ["\nSam:"]))
        for name, value in self.sampling.items():       # DRY and min_p go through as llama.cpp extras
            self.assertEqual(body[name], value, name)
        self.assertEqual(self.requests[0]["auth"], "Bearer k")

    async def test_per_request_sampling_override(self):
        _ = [t async for t in self.client.stream([{"role": "user", "content": "hi"}], temperature=0.2)]
        self.assertEqual((self.requests[0]["body"]["temperature"], self.requests[0]["body"]["min_p"]), (0.2, 0.05))

    async def test_reasoning_deltas_are_ignored(self):
        self.mode = "reasoning"
        text = "".join([t async for t in self.client.stream([{"role": "user", "content": "hi"}])])
        self.assertEqual(text, "Hello there, friend. How are you?")

    async def test_http_error_becomes_llm_error(self):
        self.mode = "error"
        with self.assertRaisesRegex(LLMError, "503.*not loaded"):
            async for _ in self.client.stream([{"role": "user", "content": "hi"}]):
                pass

    async def test_unreachable(self):
        client = OpenAIClient("http://127.0.0.1:9/v1")
        try:
            with self.assertRaisesRegex(LLMError, "not reachable"):
                async for _ in client.stream([{"role": "user", "content": "hi"}]):
                    pass
            self.assertFalse((await client.check())["reachable"])
        finally:
            await client.close()

    async def test_check(self):
        state = await self.client.check()
        self.assertTrue(state["reachable"])
        self.assertEqual(state["models"], ["test-model"])

    async def test_complete_sends_the_grammar(self):
        text = await self.client.complete([{"role": "user", "content": "which?"}], max_tokens=16,
                                          grammar='root ::= "none" | "sit_down"', temperature=0)
        self.assertEqual(text, " sit_down")
        body = self.requests[0]["body"]
        self.assertEqual((body["stream"], body["max_tokens"], body["temperature"], body["model"]),
                         (False, 16, 0, "test-model"))
        self.assertEqual(body["grammar"], 'root ::= "none" | "sit_down"')
        self.assertEqual(body["min_p"], 0.05)                 # the other sampling fields still go
        self.assertTrue(self.client.grammar_ok)

    async def test_complete_without_grammar_support_falls_back_to_plain_text(self):
        self.mode = "no_grammar"
        text = await self.client.complete([{"role": "user", "content": "which?"}], grammar='root ::= "none"')
        self.assertEqual(text, " sit_down")
        self.assertEqual(["grammar" in r["body"] for r in self.requests], [True, False])
        self.assertIs(self.client.grammar_ok, False)
        # from now on the grammar is left out at once
        await self.client.complete([{"role": "user", "content": "again?"}], grammar='root ::= "none"')
        self.assertEqual(["grammar" in r["body"] for r in self.requests], [True, False, False])

    async def test_complete_errors(self):
        self.mode = "bad_request"               # refused with or without a grammar: an error, and nothing learnt
        with self.assertRaisesRegex(LLMError, "400.*Unrecognized"):
            await self.client.complete([{"role": "user", "content": "x"}], grammar='root ::= "none"')
        self.assertEqual(len(self.requests), 2)
        self.assertIsNone(self.client.grammar_ok)
        self.mode = "error"
        with self.assertRaisesRegex(LLMError, "503.*not loaded"):
            await self.client.complete([{"role": "user", "content": "x"}], grammar='root ::= "none"')
        self.assertEqual(len(self.requests), 3)    # no retry for anything but 400 / 422
        self.mode = "ok"
        self.assertEqual(await self.client.complete([{"role": "user", "content": "x"}]), " sit_down")

    async def test_cancel_closes_the_request(self):
        self.mode = "slow"
        got = []

        async def consume():
            async for t in self.client.stream([{"role": "user", "content": "hi"}]):
                got.append(t)

        task = asyncio.create_task(consume())
        while len(got) < 3:
            await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.disconnected.wait(), 2)    # the server saw the client go away
        self.assertLess(len(got), 50)


if __name__ == "__main__":
    unittest.main()
