"""The API page's examples (the JSON block apExamples in web/index.html) against a running brain: the same
addresses, HTTP statuses and fields, so an example can't quietly go stale. The voice service's examples are
checked for being there (test_web_pages.py), not against the service. Needs aiohttp: runs in the brain image.
"""
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import support

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley.config import Settings
    from parley.server import create_app

PAGES = [p for p in (Path(__file__).resolve().parent.parent / "web" / "index.html",
                     Path(__file__).resolve().parent.parent / "services" / "brain" / "web" / "index.html") if p.is_file()]


def examples():
    page = PAGES[0].read_text(encoding="utf-8")
    return json.loads(re.search(r'<script type="application/json" id="apExamples">(.*?)</script>', page, re.S).group(1))


def missing(example, real, at=""):
    """Fields of the example that the real answer hasn't got, or has as another type."""
    if example is None or real is None:
        return []
    if isinstance(example, dict):
        if not isinstance(real, dict):
            return [f"{at}: not an object"]
        out = []
        for key, value in example.items():
            out += missing(value, real[key], f"{at}.{key}") if key in real else [f"{at}.{key}"]
        return out
    if isinstance(example, list):
        if not isinstance(real, list):
            return [f"{at}: not a list"]
        return missing(example[0], real[0], at + "[0]") if example and real else []
    number = (int, float)
    same = isinstance(real, number) and not isinstance(real, bool) if type(example) in number else type(example) is type(real)
    return [] if same else [f"{at}: {type(real).__name__}, not {type(example).__name__}"]


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Examples(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = Settings.load(env={}, data_dir=tmp.name, llm="fake", voice_url="", stt_dir=os.path.join(tmp.name, "stt"))
        self.runner = web.AppRunner(create_app(settings), access_log=None)
        await self.runner.setup()
        self.addAsyncCleanup(self.runner.cleanup)
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        self.http = aiohttp.ClientSession()
        self.addAsyncCleanup(self.http.close)

    async def chat(self):
        """A chat with a reply in it -> its id."""
        async with self.http.ws_connect(self.base + "/ws") as ws:
            async def until(kind):
                while True:
                    frame = json.loads((await ws.receive(timeout=20)).data)
                    if frame["type"] == kind:
                        return frame
            await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2, "capabilities": {}})
            await until("welcome")
            await ws.send_json({"type": "session.start", "chat_id": "new", "character_id": 1})
            chat = (await until("session.started"))["chat_id"]
            await ws.send_json({"type": "say", "text": "Hi! What are you working on?"})
            await until("reply.end")
            return chat

    async def test_the_brain_answers_like_its_examples(self):
        chat = await self.chat()
        ids = {"character": 1, "chat": chat, "scenario": 1}
        todo = {k: v for k, v in examples().items() if " /api/" in k and not k.startswith("DELETE")}
        # what makes a thing goes before what reads it; the model is switched and the settings changed last
        last = ("POST /api/models/select", "POST /api/settings", "POST /api/gpu/hold", "POST /api/gpu/release")
        order = sorted(todo, key=lambda k: (last.index(k) + 1 if k in last else 0, not k.startswith("POST")))
        for key in order:
            example, (method, path) = todo[key], key.split(" ", 1)
            path = re.sub(r"\{(\w+)\}", lambda m: str(ids[m.group(1)]), path)
            body = example.get("req")
            if key == "POST /api/models/select":
                body = {"model": "fake-large"}
            elif key == "POST /api/gpu/hold":
                body = {"by": "me", "reason": "testing", "ttl": 60}
            elif key in ("POST /api/settings", "GET /api/voices"):
                continue                                    # test_overrides.py changes settings; no voice service here
            with self.subTest(key):
                async with self.http.request(method, self.base + path, json=body) as r:
                    self.assertEqual(r.status, example.get("status", 200), await r.text())
                    self.assertEqual(missing(example["res"], await r.json()), [])


if __name__ == "__main__":
    unittest.main()
