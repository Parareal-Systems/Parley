"""End to end: the brain with the fake LLM on a free loopback port, driven over WebSocket the way
a client app drives it (Parley protocol v2, docs/PROTOCOL.md). Needs aiohttp, so it runs
in the brain image and is skipped on a bare host Python.
"""
import asyncio
import json
import struct
import os
import tempfile
import unittest
import zlib

import support

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley.config import Settings
    from parley.seed import SCENARIOS
    from parley.server import PARLEY, create_app


def png_card(card: dict) -> bytes:
    import base64

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    payload = base64.b64encode(json.dumps(card).encode())
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
            + chunk(b"tEXt", b"chara\0" + payload) + chunk(b"IDAT", zlib.compress(b"\0\0\0\0\0")) + chunk(b"IEND", b""))


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Protocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        settings = Settings.load(env={}, data_dir=self.tmp.name, llm="fake", fake_delay=0.02, react_window=0.15,
                                 react_gap=0, voice_url="http://127.0.0.1:9", user_name="Sam",
                                 stt_dir=os.path.join(self.tmp.name, "stt"))     # never a real speech model
        self.app = create_app(settings)
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = self.runner.addresses[0][1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.http = aiohttp.ClientSession()

    async def asyncTearDown(self):
        await self.http.close()
        await self.runner.cleanup()
        self.tmp.cleanup()

    # ---- helpers ------------------------------------------------------------------------

    async def connect(self, hello=True):
        ws = await self.http.ws_connect(self.base + "/ws")
        if hello:
            await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2,
                                "capabilities": {"audio": "wav-http", "vision": False, "mic": True}})
            welcome = await self.recv(ws)
            self.assertEqual(welcome["type"], "welcome")
            self.lists = await self.recv(ws)
            self.assertEqual(self.lists["type"], "lists")
            self.models = await self.recv(ws)
            self.assertEqual(self.models["type"], "models")
        return ws

    async def recv(self, ws, timeout=5.0):
        while True:
            msg = await ws.receive(timeout=timeout)
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise AssertionError(f"expected a text frame, got {msg.type!r}")
            data = json.loads(msg.data)
            if data.get("type") != "pong":
                return data

    async def until(self, ws, pred, timeout=8.0):
        """Read frames until one matches; returns (that frame, every frame read)."""
        seen = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            m = await self.recv(ws, max(0.05, deadline - loop.time()))
            seen.append(m)
            if pred(m):
                return m, seen

    async def reply(self, ws, timeout=8.0):
        """Frames up to the reply.end / reply.cancel that closes the next reply.start."""
        start, seen = await self.until(ws, lambda m: m["type"] == "reply.start", timeout)
        mid = start["message_id"]
        end, more = await self.until(ws, lambda m: m["type"] in ("reply.end", "reply.cancel")
                                     and m["message_id"] == mid, timeout)
        frames = seen + more
        chunks = [m for m in frames if m["type"] == "reply.chunk" and m["message_id"] == mid]
        return {"start": start, "end": end, "chunks": chunks, "frames": frames, "id": mid}

    async def start_session(self, ws, **extra):
        msg = {"type": "session.start", "chat_id": "new",
               "bindings": [{"role": "main", "character_id": self.lists["characters"][0]["id"], "target": "avatar-1"}]}
        msg.update(extra)
        await ws.send_json(msg)
        started, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        greeting = await self.reply(ws)            # a new chat opens with the card's first message
        self.assertEqual(greeting["start"]["kind"], "greeting")
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        return started

    async def messages(self, chat_id):
        async with self.http.get(f"{self.base}/api/chats/{chat_id}/messages") as r:
            self.assertEqual(r.status, 200)
            return (await r.json())["messages"]

    # ---- tests ---------------------------------------------------------------------------

    async def test_hello_session_say_reply(self):
        ws = await self.connect()
        self.assertEqual([c["name"] for c in self.lists["characters"]], ["Wren"])     # seeded
        started = await self.start_session(ws)
        self.assertFalse(started["resumed"])
        self.assertEqual(started["character"]["name"], "Wren")
        self.assertEqual(started["bindings"][0]["target"], "avatar-1")
        self.assertEqual(started["actions"], [])

        await ws.send_json({"type": "say", "text": "How is the shop today?"})
        r = await self.reply(ws)
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        kinds = [m["type"] if m["type"] != "state" else "state:" + m["state"] for m in r["frames"]]
        self.assertEqual(kinds[0], "state:thinking")
        self.assertEqual(kinds[1], "reply.start")
        self.assertEqual(kinds[2], "state:speaking")             # announced before the first chunk
        self.assertEqual(kinds[-1], "reply.end")
        self.assertEqual(idle["state"], "idle")
        self.assertEqual(r["start"]["speaker"], "Wren")

        chunks = r["chunks"]
        self.assertEqual(len(chunks), 3)                         # max_sentences = 3; the fake says more
        self.assertEqual([c["index"] for c in chunks], [0, 1, 2])
        self.assertTrue(all(c["audio"] is None and c["duration"] is None for c in chunks))
        self.assertEqual(chunks[0]["emotion"], "happy")
        self.assertEqual(chunks[2]["emotion"], "tender")
        self.assertNotIn("[", "".join(c["text"] for c in chunks))
        self.assertIn("You said: How is the shop today", chunks[0]["text"])
        self.assertEqual(r["end"]["text"], " ".join(c["text"] for c in chunks))
        self.assertNotIn("Ask me anything", r["end"]["text"])
        self.assertIsNotNone(r["end"]["timing"]["first_chunk"])

        msgs = await self.messages(started["chat_id"])
        self.assertEqual([m["role"] for m in msgs], ["char", "user", "char"])
        reply = msgs[-1]
        self.assertTrue(reply["text"].startswith("[happy] Oh, hello there!"))   # stored as written
        self.assertEqual(reply["heard_text"], reply["text"])
        self.assertEqual(reply["display"], r["end"]["text"])
        self.assertTrue(reply["meta"]["limited"])
        await ws.close()

    async def test_a_group_chat(self):
        card = {"spec": "chara_card_v2", "data": {"name": "Ada", "first_mes": "Is the kettle on?"}}
        async with self.http.post(self.base + "/api/characters", json=card) as r:
            self.assertEqual(r.status, 201)
            ada = await r.json()
        ws = await self.connect()
        wren = next(c for c in self.lists["characters"] if c["name"] == "Wren")
        started = await self.start_session(ws, bindings=[
            {"role": "main", "character_id": wren["id"], "target": "avatar-1"},
            {"role": "side", "character_id": ada["id"], "target": "avatar-2"}])
        self.assertEqual([(b["role"], b["name"], b["target"]) for b in started["bindings"]],
                         [("main", "Wren", "avatar-1"), ("side", "Ada", "avatar-2")])
        await ws.send_json({"type": "say", "text": "Ada, is the bread ready?"})
        r = await self.reply(ws)
        self.assertEqual((r["start"]["speaker"], r["start"]["role"], r["start"]["kind"]), ("Ada", "side", "reply"))
        self.assertEqual(r["end"]["speaker"], "Ada")
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        await ws.send_json({"type": "event", "route": "say", "text": "Welcome in!", "exact": True, "role": "main"})
        r = await self.reply(ws)
        self.assertEqual((r["start"]["speaker"], r["start"]["role"], r["start"]["kind"]), ("Wren", "main", "say"))
        await ws.send_json({"type": "event", "route": "react", "text": "The bell rings.", "role": "nobody"})
        error, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(error["code"], "bad_request")
        senders = [(m["role"], m["sender"]) for m in await self.messages(started["chat_id"])]
        self.assertEqual(senders, [("char", "Wren"), ("user", "Sam"), ("char", "Ada"), ("char", "Wren")])
        await ws.send_json({"type": "session.start", "chat_id": "new",
                            "bindings": [{"character_id": wren["id"]}, {"role": "side", "character_id": 999}]})
        error, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(error["code"], "not_found")
        await ws.close()

    async def test_say_during_generation_cancels_and_keeps_the_partial_reply(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "first question"})
        start1, _ = await self.until(ws, lambda m: m["type"] == "reply.start")
        first_chunk, _ = await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await ws.send_json({"type": "say", "text": "second question"})

        cancel, frames = await self.until(ws, lambda m: m["type"] == "reply.cancel")
        self.assertEqual(cancel["message_id"], start1["message_id"])
        sent_before_cancel = [m["text"] for m in [first_chunk] + frames
                              if m["type"] == "reply.chunk" and m["message_id"] == start1["message_id"]]
        self.assertEqual(cancel["heard_text"], " ".join(sent_before_cancel))
        self.assertIn("first question", cancel["heard_text"])

        r2 = await self.reply(ws)
        self.assertNotEqual(r2["id"], start1["message_id"])
        self.assertEqual(r2["end"]["type"], "reply.end")
        self.assertFalse([m for m in r2["frames"] if m.get("message_id") == start1["message_id"]],
                         "nothing about the cancelled reply after its reply.cancel")
        self.assertIn("second question", r2["end"]["text"])
        self.assertNotIn("first question", r2["end"]["text"])  # never merged into the new reply

        msgs = await self.messages(started["chat_id"])
        self.assertEqual([m["role"] for m in msgs], ["char", "user", "char", "user", "char"])
        partial = msgs[2]
        self.assertTrue(partial["meta"]["cancelled"])
        self.assertTrue(partial["text"].startswith(partial["heard_text"]))
        self.assertIn("first question", partial["heard_text"])
        # The new turn's prompt holds only what was heard of the cancelled reply
        fake = self.app[PARLEY].llm
        prompt = fake.requests[-1]["messages"]
        assistant = [m["content"] for m in prompt if m["role"] == "assistant"]
        self.assertEqual(assistant[-1], partial["heard_text"])
        await ws.close()

    async def test_interrupt(self):
        ws = await self.connect()
        await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "tell me a story"})
        start, _ = await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await ws.send_json({"type": "interrupt"})
        cancel, _ = await self.until(ws, lambda m: m["type"] in ("reply.cancel", "reply.end"))
        self.assertEqual(cancel["type"], "reply.cancel")
        state, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(state["state"], "idle")
        # interrupting when nothing runs is harmless
        await ws.send_json({"type": "interrupt"})
        await ws.send_json({"type": "ping", "t": 1})
        await ws.send_json({"type": "flags.set", "set": ["x"]})
        flags, _ = await self.until(ws, lambda m: m["type"] in ("flags", "error"))
        self.assertEqual(flags["type"], "flags")
        await ws.close()

    async def test_malformed_and_unknown_messages_never_kill_the_connection(self):
        ws = await self.connect(hello=False)

        async def expect_error(frame, code):
            if isinstance(frame, str):
                await ws.send_str(frame)
            else:
                await ws.send_json(frame)
            err = await self.recv(ws)
            self.assertEqual((err["type"], err["code"]), ("error", code), f"for {frame!r}")
            return err

        await expect_error({"type": "say", "text": "too early"}, "hello_required")
        await ws.send_json({"type": "hello", "protocol": 2, "client": "test"})
        self.assertEqual((await self.recv(ws))["type"], "welcome")
        self.lists = await self.recv(ws)
        self.assertEqual((await self.recv(ws))["type"], "models")
        await expect_error("this is not json", "bad_json")
        await expect_error("[1, 2, 3]", "bad_message")
        await expect_error({"type": 5}, "bad_message")
        await expect_error({"no": "type"}, "bad_message")
        err = await expect_error({"type": "launch.rockets"}, "unknown_type")
        self.assertEqual(err["ref"], "launch.rockets")
        for other in (1, 3):
            await expect_error({"type": "hello", "protocol": other}, "unsupported_protocol")
        await expect_error({"type": "say", "text": "no session yet"}, "no_session")
        await expect_error({"type": "actions.declare", "actions": []}, "no_session")
        await expect_error({"type": "action.run", "name": "wave"}, "no_session")
        await expect_error({"type": "profile.set", "profile": "quiet"}, "no_session")
        await expect_error({"type": "session.start", "chat_id": "new", "scenario_id": 999}, "not_found")
        await expect_error({"type": "session.start", "chat_id": "new", "scenario_id": "x"}, "bad_request")
        await expect_error({"type": "session.start", "chat_id": "abc"}, "bad_request")
        await expect_error({"type": "session.start", "chat_id": 999}, "not_found")
        await expect_error({"type": "session.start", "bindings": "avatar-1"}, "bad_request")
        await ws.send_bytes(b"\x00\x01" * 100)          # audio without mic.start: ignored silently
        await self.start_session(ws)
        await expect_error({"type": "say", "text": 42}, "bad_request")
        await expect_error({"type": "say", "text": "   "}, "bad_request")
        await expect_error({"type": "say", "text": "hi", "reply": "yes"}, "bad_request")
        await expect_error({"type": "command", "name": "self_destruct"}, "unknown_command")
        await expect_error({"type": "command", "name": "summarize"}, "not_implemented")
        await expect_error({"type": "event", "route": "teleport", "text": "x"}, "bad_route")
        await expect_error({"type": "event", "route": "react", "text": "x", "priority": "max"}, "bad_request")
        await expect_error({"type": "event", "route": "narrate", "text": "x", "exact": "yes"}, "bad_request")
        await expect_error({"type": "event", "route": "say", "text": "  "}, "bad_request")
        await expect_error({"type": "profile.set", "profile": "chatty"}, "bad_request")
        await expect_error({"type": "profile.set"}, "bad_request")
        await expect_error({"type": "scenario.get", "id": 999}, "not_found")
        await expect_error({"type": "scenario.update", "id": "x", "fields": {}}, "bad_request")
        await expect_error({"type": "context.set", "key": "scene", "text": "x", "when": "a &"}, "bad_request")
        await expect_error({"type": "context.set", "key": "bad key!", "text": "x"}, "bad_request")
        await expect_error({"type": "context.clear"}, "bad_request")
        await expect_error({"type": "flags.set", "set": ["no spaces allowed"]}, "bad_request")
        await expect_error({"type": "playback", "message_id": 1, "chunk": 0, "state": "paused"}, "bad_request")
        await expect_error({"type": "playback", "message_id": 999999, "chunk": 0, "state": "started"}, "not_found")
        await expect_error({"type": "mic.stop"}, "no_mic_stream")
        await expect_error({"type": "mic.start", "rate": 3}, "bad_request")
        await expect_error({"type": "suggest"}, "not_implemented")
        err = await expect_error({"type": "actions.declare", "actions": [{"name": "Wave", "description": "x"}]},
                                 "bad_request")
        self.assertIn("Action 'Wave'", err["text"])
        await expect_error({"type": "actions.declare", "actions": "wave"}, "bad_request")
        await expect_error({"type": "action.run", "name": "wave"}, "not_found")
        await expect_error({"type": "action.run"}, "bad_request")
        await expect_error("x" * (300 * 1024), "too_large")
        # still alive and working
        await ws.send_json({"type": "say", "text": "still there?"})
        r = await self.reply(ws)
        self.assertEqual(r["end"]["type"], "reply.end")
        self.assertFalse(ws.closed)
        await ws.close()

    async def test_actions_over_the_wire(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        self.assertEqual(started["actions"], [])
        sit = {"name": "sit_down", "description": "Sit down on the nearest chair.", "when": "!pose.sitting",
               "flags": {"set": [{"name": "pose.sitting", "exclusive": True}]}, "note": "{{char}} sits down."}
        wave = {"name": "wave", "description": "Wave at {{user}}.", "once": True}
        await ws.send_json({"type": "actions.declare", "actions": [sit, wave]})
        frame, _ = await self.until(ws, lambda m: m["type"] == "actions")
        self.assertEqual(frame, {"type": "actions", "actions": [{"name": "sit_down", "available": True},
                                                                {"name": "wave", "available": True}]})
        # a second client in the same chat sees them in session.started
        studio = await self.connect()
        await studio.send_json({"type": "session.start", "chat_id": started["chat_id"]})
        joined, _ = await self.until(studio, lambda m: m["type"] == "session.started")
        self.assertEqual([a["name"] for a in joined["actions"]], ["sit_down", "wave"])

        await ws.send_json({"type": "say", "text": "Please sit down for a moment."})
        # The pass starts once the reply's text is complete, so `action` may come before reply.end
        _, frames = await self.until(ws, lambda m: m["type"] == "actions")
        start = next(m for m in frames if m["type"] == "reply.start")
        action = next(m for m in frames if m["type"] == "action")
        self.assertEqual(action, {"type": "action", "name": "sit_down", "message_id": start["message_id"], "args": {},
                                  "at_chunk": 0, "role": "main"})
        flags = next(m for m in frames if m["type"] == "flags")
        self.assertEqual(flags["flags"], ["pose.sitting"])
        self.assertEqual(frames[-1]["actions"][0], {"name": "sit_down", "available": False})
        if not any(m["type"] == "state" and m["state"] == "idle" for m in frames):
            await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        seen, _ = await self.until(studio, lambda m: m["type"] == "action")     # every client in the chat
        self.assertEqual(seen["name"], "sit_down")
        msgs = await self.messages(started["chat_id"])
        self.assertEqual((msgs[-1]["role"], msgs[-1]["text"]), ("event", "Wren sits down."))

        await ws.send_json({"type": "action.run", "name": "wave"})
        ran, _ = await self.until(ws, lambda m: m["type"] == "action")
        self.assertEqual((ran["name"], ran["message_id"]), ("wave", None))
        await ws.send_json({"type": "action.run", "name": "wave"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("action_unavailable", "action.run"))

        # the declaring client leaves: its actions go, and the other client is told
        await ws.close()
        gone, _ = await self.until(studio, lambda m: m["type"] == "actions" and not m["actions"])
        self.assertEqual(gone["actions"], [])
        await studio.close()

    async def test_scenarios_over_the_wire(self):
        ws = await self.connect()
        other = await self.connect()                     # no session: it still hears about scenarios
        examples = self.lists["scenarios"]
        self.assertEqual({s["name"] for s in examples}, {s["name"] for s in SCENARIOS})       # a new server has some
        mine = lambda lists: [s for s in lists["scenarios"] if s not in examples]       # noqa: E731
        cafe = {"name": "Rainy café", "setting": "SETTING-RAIN Rain drums on the windows.", "flags": ["weather.rain"],
                "lore": [{"keys": ["umbrella"], "text": "LORE-UMBRELLA The café lends umbrellas."}],
                "profile": "talkative"}
        await ws.send_json({"type": "scenario.create", "fields": cafe})
        frame, _ = await self.until(ws, lambda m: m["type"] == "scenario")
        view = frame["scenario"]
        self.assertEqual(view, dict(cafe, id=view["id"]))
        lists, _ = await self.until(ws, lambda m: m["type"] == "lists")
        self.assertEqual(mine(lists), [{"id": view["id"], "name": "Rainy café"}])
        seen, _ = await self.until(other, lambda m: m["type"] == "scenario")
        self.assertEqual(seen["scenario"], view)
        await ws.send_json({"type": "scenario.create", "copy_from": view["id"], "fields": {"profile": ""}})
        copy, _ = await self.until(ws, lambda m: m["type"] == "scenario")
        self.assertEqual((copy["scenario"]["name"], copy["scenario"]["profile"], copy["scenario"]["lore"]),
                         ("Rainy café (copy)", "", cafe["lore"]))
        for bad in ({"type": "scenario.create", "fields": {"name": "x" * 101}},
                    {"type": "scenario.create", "fields": {"lore": [{"keys": [], "text": "x"}]}},
                    {"type": "scenario.update", "id": view["id"], "fields": {"colour": "red"}}):
            await ws.send_json(bad)
            err, _ = await self.until(ws, lambda m: m["type"] == "error")
            self.assertEqual(err["code"], "bad_request")
        await ws.send_json({"type": "scenario.get", "id": view["id"]})
        got, _ = await self.until(ws, lambda m: m["type"] == "scenario")
        self.assertEqual(got["scenario"], view)

        # a new chat in it: its flags, its profile, its setting; its lore once a key comes up
        started = await self.start_session(ws, scenario_id=view["id"])
        cid = started["chat_id"]
        self.assertEqual((started["scenario"], started["profile"], started["flags"]),
                         ({"id": view["id"], "name": "Rainy café"}, "talkative", ["weather.rain"]))

        async def inspect():
            async with self.http.get(f"{self.base}/api/chats/{cid}/prompt") as r:
                return await r.json()
        data = await inspect()
        self.assertEqual((data["profile"], data["scenario"]), ("talkative", view))
        self.assertIn("SETTING-RAIN", json.dumps(data["prompt"]))
        self.assertNotIn("LORE-UMBRELLA", json.dumps(data["prompt"]))
        await ws.send_json({"type": "say", "text": "Could I borrow an umbrella?"})
        await self.reply(ws)
        self.assertIn("LORE-UMBRELLA", json.dumps((await inspect())["prompt"]))

        # edits reach the open chat from its next turn
        await ws.send_json({"type": "scenario.update", "id": view["id"], "fields": {"setting": "SETTING-SUN Sunny."}})
        edited, _ = await self.until(ws, lambda m: m["type"] == "scenario")
        self.assertEqual(edited["scenario"]["setting"], "SETTING-SUN Sunny.")
        await self.until(ws, lambda m: m["type"] == "lists")
        prompt = json.dumps((await inspect())["prompt"])
        self.assertIn("SETTING-SUN", prompt)
        self.assertNotIn("SETTING-RAIN", prompt)

        # the same over REST
        async with self.http.get(f"{self.base}/api/scenarios") as r:
            listed = (await r.json())["scenarios"]
        self.assertEqual([s["name"] for s in listed if s["id"] not in {e["id"] for e in examples}],
                         ["Rainy café", "Rainy café (copy)"])
        async with self.http.get(f"{self.base}/api/scenarios/{view['id']}") as r:
            self.assertEqual((await r.json())["setting"], "SETTING-SUN Sunny.")
        async with self.http.post(f"{self.base}/api/scenarios", json={"name": "A walk in the park"}) as r:
            self.assertEqual(r.status, 201)
            park = await r.json()
        self.assertEqual(park, {"id": park["id"], "name": "A walk in the park", "setting": "", "flags": [], "lore": [],
                                "profile": ""})
        async with self.http.patch(f"{self.base}/api/scenarios/{park['id']}", json={"flags": ["weather.sun"]}) as r:
            self.assertEqual((await r.json())["flags"], ["weather.sun"])
        async with self.http.patch(f"{self.base}/api/scenarios/{park['id']}", json={"profile": "loud"}) as r:
            self.assertEqual((r.status, (await r.json())["code"]), (400, "bad_request"))
        async with self.http.post(f"{self.base}/api/scenarios", data=b"[1, 2]") as r:
            self.assertEqual(r.status, 400)
        async with self.http.get(f"{self.base}/api/scenarios/999") as r:
            self.assertEqual(r.status, 404)
        async with self.http.patch(f"{self.base}/api/scenarios/999", json={}) as r:
            self.assertEqual(r.status, 404)
        async with self.http.delete(f"{self.base}/api/scenarios/{park['id']}") as r:
            self.assertEqual(await r.json(), {"deleted": park["id"]})
        deleted, _ = await self.until(other, lambda m: m["type"] == "scenario.deleted")
        self.assertEqual(deleted, {"type": "scenario.deleted", "id": park["id"], "name": "A walk in the park"})
        async with self.http.delete(f"{self.base}/api/scenarios/{park['id']}") as r:
            self.assertEqual(r.status, 404)

        # deleting the chat's own scenario: the chat goes on without one
        await ws.send_json({"type": "scenario.delete", "id": view["id"]})
        deleted, _ = await self.until(ws, lambda m: m["type"] == "scenario.deleted" and m["id"] == view["id"])
        self.assertEqual(deleted["name"], "Rainy café")
        lists, _ = await self.until(ws, lambda m: m["type"] == "lists")
        self.assertEqual([s["name"] for s in mine(lists)], ["Rainy café (copy)"])
        data = await inspect()
        self.assertIsNone(data["scenario"])
        self.assertNotIn("SETTING-SUN", json.dumps(data["prompt"]))
        self.assertEqual(data["flags"], ["weather.rain"])                   # what it started with stays
        await ws.send_json({"type": "say", "text": "Still raining?"})
        self.assertEqual((await self.reply(ws))["end"]["type"], "reply.end")
        await ws.close()
        await other.close()

    async def test_the_reply_profile_over_the_wire(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        self.assertEqual(started["profile"], "balanced")                   # the server's
        self.assertIsNone(started["scenario"])
        studio = await self.connect()
        await studio.send_json({"type": "session.start", "chat_id": started["chat_id"]})
        await self.until(studio, lambda m: m["type"] == "session.started")
        await ws.send_json({"type": "profile.set", "profile": "quiet"})
        for client in (ws, studio):                                       # every client in the chat
            frame, _ = await self.until(client, lambda m: m["type"] == "profile")
            self.assertEqual(frame, {"type": "profile", "profile": "quiet"})
        await studio.close()
        await ws.close()
        ws = await self.connect()
        await ws.send_json({"type": "session.start", "chat_id": started["chat_id"]})
        resumed, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        self.assertEqual(resumed["profile"], "quiet")                     # kept with the chat
        await ws.close()

    async def test_say_and_narrate_routes(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        cid = started["chat_id"]
        await ws.send_json({"type": "event", "route": "say", "text": "Welcome in, {{user}}!", "exact": True})
        r = await self.reply(ws)
        self.assertEqual((r["start"]["speaker"], r["start"]["role"], r["start"]["kind"]), ("Wren", "main", "say"))
        self.assertEqual(r["end"]["text"], "Welcome in, Sam!")
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")

        await ws.send_json({"type": "event", "route": "narrate", "text": "The shop bell rings.", "exact": True})
        r = await self.reply(ws)
        self.assertEqual((r["start"]["speaker"], r["start"]["role"], r["start"]["kind"]),
                         ("Narrator", "narrator", "narration"))
        self.assertEqual((r["end"]["speaker"], r["end"]["text"]), ("Narrator", "The shop bell rings."))
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")

        await ws.send_json({"type": "event", "route": "narrate", "text": "Sam steps outside", "source": "studio"})
        r = await self.reply(ws)
        self.assertEqual(r["start"]["kind"], "narration")
        self.assertEqual(len(r["chunks"]), 2)                             # at most two sentences
        self.assertTrue(r["end"]["text"].startswith("The narrator tells of Sam steps outside."))
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        await ws.send_json({"type": "event", "route": "note", "text": "{{user}} nods at {{char}}"})
        await ws.send_json({"type": "event", "route": "say", "text": "the weather", "priority": "urgent"})
        r = await self.reply(ws)
        self.assertEqual(r["start"]["kind"], "say")
        self.assertIn("about the weather", r["end"]["text"])

        msgs = await self.messages(cid)
        self.assertEqual([(m["role"], m["sender"]) for m in msgs],
                         [("char", "Wren"), ("char", "Wren"), ("narration", "Narrator"), ("narration", "Narrator"),
                          ("note", ""), ("char", "Wren")])
        self.assertEqual(msgs[4]["display"], "Sam nods at Wren")
        self.assertEqual(msgs[2]["display"], "The shop bell rings.")
        # a client that joins sees the narration in its history
        studio = await self.connect()
        await studio.send_json({"type": "session.start", "chat_id": cid})
        history, _ = await self.until(studio, lambda m: m["type"] == "history")
        self.assertEqual([(m["role"], m["sender"]) for m in history["messages"]][2:4],
                         [("narration", "Narrator"), ("narration", "Narrator")])
        self.assertEqual(history["messages"][2]["text"], "The shop bell rings.")
        self.assertEqual(history["messages"][4]["text"], "Sam nods at Wren")
        await studio.close()
        await ws.close()

    async def test_the_summary_over_rest(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        cid = started["chat_id"]
        async with self.http.get(f"{self.base}/api/chats/{cid}/summary") as r:
            self.assertEqual(await r.json(), {"chat_id": cid, "summary": None, "upto_id": None, "updated": None,
                                              "enabled": True})
        store = self.app[PARLEY].store
        first = (await self.messages(cid))[0]["id"]
        store.set_summary(cid, "Sam came in out of the rain and Wren put the kettle on.", first)
        async with self.http.get(f"{self.base}/api/chats/{cid}/summary") as r:
            data = await r.json()
        self.assertEqual((data["summary"], data["upto_id"]), ("Sam came in out of the rain and Wren put the kettle on.",
                                                              first))
        async with self.http.get(f"{self.base}/api/chats/{cid}/prompt") as r:
            data = await r.json()
        self.assertEqual(data["summary"]["upto_id"], first)
        system = data["prompt"]["messages"][0]["content"]
        self.assertIn("## Earlier in this conversation\nSam came in out of the rain", system)
        self.assertNotIn("Perfect timing", json.dumps(data["prompt"]))       # the greeting is covered by it
        async with self.http.get(f"{self.base}/api/chats/999/summary") as r:
            self.assertEqual(r.status, 404)
        await ws.close()

    async def test_react_events_coalesce_and_wait_for_a_running_turn(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        for text in ("Sam taps the counter.", "Sam taps it again.", "Sam drums his fingers."):
            await ws.send_json({"type": "event", "route": "react", "text": text, "source": "test"})
        r = await self.reply(ws)
        self.assertEqual(r["start"]["kind"], "react")
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        prompt = self.app[PARLEY].llm.requests[-1]["messages"][-1]["content"]
        self.assertIn("Just now: Sam taps the counter. Sam taps it again. Sam drums his fingers.", prompt)

        # One reply for three events: nothing else is pending
        await ws.send_json({"type": "ping"})
        await ws.send_json({"type": "flags.set", "set": []})
        nxt, _ = await self.until(ws, lambda m: m["type"] in ("flags", "reply.start"))
        self.assertEqual(nxt["type"], "flags")

        # A react event during a running turn is held until that turn ends, then answered
        await ws.send_json({"type": "say", "text": "hello again"})
        await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await ws.send_json({"type": "event", "route": "react", "text": "A bell rings.", "source": "test"})
        first, _ = await self.until(ws, lambda m: m["type"] in ("reply.end", "reply.cancel"))
        self.assertEqual(first["type"], "reply.end")             # the event did not cut the reply short
        held = await self.reply(ws)
        self.assertEqual(held["start"]["kind"], "react")

        msgs = await self.messages(started["chat_id"])
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles, ["char", "event", "event", "event", "char", "user", "char", "event", "char"])
        await ws.close()

    async def test_note_and_state_routes(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        cid = started["chat_id"]
        await ws.send_json({"type": "event", "route": "note", "text": "Sam sits on a stool.", "source": "pose"})
        await ws.send_json({"type": "event", "route": "state", "key": "body.wren", "text": "Wren is holding a watering can."})
        await ws.send_json({"type": "event", "route": "drop", "text": "ignored"})
        await ws.send_json({"type": "flags.set", "set": []})       # a round trip, so the above are processed
        await self.until(ws, lambda m: m["type"] == "flags")
        msgs = await self.messages(cid)
        self.assertEqual([m["role"] for m in msgs], ["char", "note"])     # note: no reply
        async with self.http.get(f"{self.base}/api/chats/{cid}/prompt") as r:
            data = await r.json()
        self.assertIn("Wren is holding a watering can.", data["prompt"]["messages"][-1]["content"])
        self.assertIn("(Sam sits on a stool.)", json.dumps(data["prompt"]["messages"]))
        await ws.close()

    async def test_context_and_flags_reach_the_prompt(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        cid = started["chat_id"]

        async def prompt_text():
            # callers wait for a `flags` reply first, so the frames before it have been handled
            async with self.http.get(f"{self.base}/api/chats/{cid}/prompt") as r:
                return await r.json()

        await ws.send_json({"type": "context.set", "key": "scene", "text": "CTX-RAIN rain on the roof.",
                            "when": "weather.rain"})
        await ws.send_json({"type": "context.set", "key": "rules", "text": "CTX-SYS no swearing.", "position": "system"})
        await ws.send_json({"type": "flags.set", "set": ["weather.rain", {"name": "pose.sitting", "exclusive": True}]})
        flags, _ = await self.until(ws, lambda m: m["type"] == "flags")
        self.assertEqual(flags["flags"], ["pose.sitting", "weather.rain"])
        data = await prompt_text()
        self.assertIn("CTX-RAIN", data["prompt"]["messages"][-1]["content"])
        self.assertIn("CTX-SYS", data["prompt"]["messages"][0]["content"])
        self.assertEqual(sorted(c["key"] for c in data["contexts"]), ["rules", "scene"])

        await ws.send_json({"type": "flags.set", "clear": ["weather.*"]})
        await self.until(ws, lambda m: m["type"] == "flags")
        self.assertNotIn("CTX-RAIN", json.dumps((await prompt_text())["prompt"]))

        await ws.send_json({"type": "context.clear", "prefix": "rul"})
        await ws.send_json({"type": "flags.set", "set": ["weather.rain"]})
        await self.until(ws, lambda m: m["type"] == "flags")
        data = await prompt_text()
        self.assertIn("CTX-RAIN", json.dumps(data["prompt"]))
        self.assertNotIn("CTX-SYS", json.dumps(data["prompt"]))

        # Flags are stored: a second client resuming the chat sees them
        ws2 = await self.connect()
        await ws2.send_json({"type": "session.start", "chat_id": cid})
        resumed, _ = await self.until(ws2, lambda m: m["type"] == "session.started")
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["flags"], ["pose.sitting", "weather.rain"])
        await ws2.close()
        await ws.close()

    async def test_commands(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        cid = started["chat_id"]
        await ws.send_json({"type": "command", "name": "regenerate"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "nothing_to_regenerate")    # only the greeting so far

        await ws.send_json({"type": "say", "text": "what tea do you have"})
        first = await self.reply(ws)
        await ws.send_json({"type": "command", "name": "regenerate"})
        notice, _ = await self.until(ws, lambda m: m["type"] == "notice")
        self.assertEqual(notice["removed"], [first["id"]])
        again = await self.reply(ws)
        self.assertNotEqual(again["id"], first["id"])
        self.assertEqual(again["end"]["text"], first["end"]["text"])      # the fake is deterministic

        await ws.send_json({"type": "command", "name": "continue"})
        cont = await self.reply(ws)
        self.assertEqual(cont["start"]["kind"], "continue")
        self.assertIn("another thing", cont["end"]["text"])
        roles = [m["role"] for m in await self.messages(cid)]
        self.assertEqual(roles, ["char", "user", "char", "char"])

        await ws.send_json({"type": "command", "name": "rollback"})
        notice, _ = await self.until(ws, lambda m: m["type"] == "notice")
        self.assertEqual(notice["command"], "rollback")
        self.assertEqual(len(notice["removed"]), 3)
        self.assertEqual([m["role"] for m in await self.messages(cid)], ["char"])

        await ws.send_json({"type": "command", "name": "new_chat"})
        ended, _ = await self.until(ws, lambda m: m["type"] == "session.ended")
        self.assertEqual(ended["chat_id"], cid)
        new, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        self.assertNotEqual(new["chat_id"], cid)
        self.assertEqual((await self.reply(ws))["start"]["kind"], "greeting")
        await ws.send_json({"type": "session.stop"})
        ended, _ = await self.until(ws, lambda m: m["type"] == "session.ended")
        self.assertEqual(ended["chat_id"], new["chat_id"])
        await ws.close()

    async def test_playback_reports_set_heard_text(self):
        ws = await self.connect()
        started = await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        for chunk, state in ((0, "started"), (0, "finished"), (1, "skipped"), (2, "skipped")):
            await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": chunk, "state": state, "t": 0.5})
        await ws.send_json({"type": "flags.set", "set": []})
        await self.until(ws, lambda m: m["type"] == "flags")
        reply = (await self.messages(started["chat_id"]))[-1]
        self.assertEqual(reply["heard_text"], reply["text"][:r["chunks"][0]["range"][1]])
        self.assertEqual(len(reply["meta"]["playback"]), 4)
        await ws.close()

    async def test_mic_without_a_speech_model(self):
        # These tests have no speech model (PARLEY_STT is the default, whisper): speech input is
        # off, and the protocol says so. test_mic_protocol.py covers it with the fake backend.
        ws = await self.connect()
        await ws.send_json({"type": "mic", "mode": "ptt", "ptt": "down"})       # superseded; still accepted
        mic_start = {"type": "mic.start", "rate": 16000, "format": "s16le", "channels": 1}
        await ws.send_json(mic_start)
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "no_session")
        await self.start_session(ws)
        await ws.send_json(mic_start)
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("stt_unavailable", "mic.start"))
        await ws.send_bytes(b"\x00\x00" * 800)         # no stream: ignored
        await ws.send_json({"type": "mic.stop"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "no_mic_stream")
        await ws.close()

    async def test_timeout_closes_silent_clients(self):
        from parley import server
        old = server.WS_RECEIVE_TIMEOUT
        server.WS_RECEIVE_TIMEOUT = 0.3
        try:
            ws = await self.connect()
            msg = await ws.receive(timeout=3)
            self.assertIn(msg.type, (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED))
        finally:
            server.WS_RECEIVE_TIMEOUT = old

    async def test_rest(self):
        async with self.http.get(self.base + "/api/info") as r:
            info = await r.json()
        self.assertEqual((info["server"], info["protocol"]), ("parley-brain", 2))
        self.assertEqual((info["llm"]["backend"], info["llm"]["reachable"]), ("fake", True))
        self.assertFalse(info["voice"]["reachable"])
        self.assertEqual(info["voice"]["url"], "http://127.0.0.1:9")

        card = {"spec": "chara_card_v2", "data": {"name": "Ada", "first_mes": "Hello, {{user}}."}}
        async with self.http.post(self.base + "/api/characters", json=card) as r:
            self.assertEqual(r.status, 201)
            ada = await r.json()
        form = aiohttp.FormData()
        form.add_field("file", png_card({"spec": "chara_card_v2", "data": {"name": "Bea"}}),
                       filename="bea.png", content_type="image/png")
        async with self.http.post(self.base + "/api/characters", data=form) as r:
            self.assertEqual(r.status, 201)
            bea = await r.json()
        self.assertEqual((bea["name"], bea["source"]), ("Bea", "png"))
        async with self.http.post(self.base + "/api/characters", data=b"garbage") as r:
            self.assertEqual(r.status, 400)
            self.assertIn("error", await r.json())
        async with self.http.get(self.base + "/api/characters") as r:
            names = [c["name"] for c in (await r.json())["characters"]]
        self.assertEqual(names, ["Ada", "Bea", "Wren"])
        async with self.http.get(f"{self.base}/api/characters/{ada['id']}") as r:
            self.assertEqual((await r.json())["card"]["first_mes"], "Hello, {{user}}.")
        async with self.http.get(f"{self.base}/api/characters/{ada['id']}/export") as r:
            self.assertEqual((r.status, r.content_type), (200, "application/json"))
            self.assertIn('filename="Ada.json"', r.headers["Content-Disposition"])
            exported = await r.json()
        self.assertEqual((exported["spec"], exported["data"]["first_mes"]), ("chara_card_v2", "Hello, {{user}}."))
        async with self.http.get(f"{self.base}/api/characters/999/export") as r:
            self.assertEqual(r.status, 404)

        # a chat with Ada, then list and read it over REST
        ws = await self.connect()
        await ws.send_json({"type": "session.start", "bindings": [{"character_id": ada["id"]}]})
        greeting = await self.reply(ws)
        self.assertEqual(greeting["end"]["text"], "Hello, Sam.")
        async with self.http.get(f"{self.base}/api/chats?character={ada['id']}") as r:
            chats = (await r.json())["chats"]
        self.assertEqual(len(chats), 1)
        async with self.http.get(f"{self.base}/api/chats?character={bea['id']}") as r:
            self.assertEqual((await r.json())["chats"], [])
        async with self.http.get(f"{self.base}/api/chats?character=x") as r:
            self.assertEqual(r.status, 400)

        # deleting Ada ends the open session and removes her chats
        async with self.http.delete(f"{self.base}/api/characters/{ada['id']}") as r:
            self.assertEqual(r.status, 200)
        ended, _ = await self.until(ws, lambda m: m["type"] == "session.ended")
        self.assertIn("deleted", ended["reason"])
        async with self.http.get(f"{self.base}/api/chats/{chats[0]['id']}/messages") as r:
            self.assertEqual(r.status, 404)
        await ws.close()

        for path in ("/audio/1.wav", "/api/characters/999", "/api/nothing"):
            async with self.http.get(self.base + path) as r:
                self.assertEqual(r.status, 404, path)
                self.assertIn("error", await r.json())
        async with self.http.get(self.base + "/") as r:
            self.assertEqual(r.status, 200)
            self.assertIn("Parley Studio", await r.text())

    async def test_models_frame_shows_a_gpu_hold(self):
        # `models.hold`: null, or who holds the GPU and why. `error` carries the reason too, so a
        # client that doesn't know the field still shows something sensible.
        ws = await self.connect()
        self.assertIsNone(self.models["hold"])
        started = await self.start_session(ws)
        async with self.http.post(self.base + "/api/gpu/hold", json={"by": "trainer", "reason": "Training a voice"}) as r:
            self.assertEqual(r.status, 200)
        held, _ = await self.until(ws, lambda m: m["type"] == "models")
        self.assertEqual((held["current"], held["status"]), (None, "none"))
        self.assertEqual(held["hold"], {"by": "trainer", "reason": "Training a voice"})
        self.assertIn("Training a voice", held["error"])
        await ws.send_json({"type": "say", "text": "hello?"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "model_unavailable")
        self.assertIn("Training a voice", err["text"])
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        await ws.send_json({"type": "model.select", "model": "fake-large"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("model_unavailable", "model.select"))
        async with self.http.post(self.base + "/api/gpu/release") as r:
            self.assertEqual(await r.json(), {"held": False, "reloading": "fake-small"})
        back, _ = await self.until(ws, lambda m: m["type"] == "models" and m["status"] == "loaded")
        self.assertIsNone(back["hold"])
        self.assertEqual(back["current"], "fake-small")
        self.assertEqual([m["role"] for m in await self.messages(started["chat_id"])], ["char", "user"])
        await ws.close()

    async def test_browser_guards(self):
        async with self.http.post(self.base + "/api/characters", json={"name": "X"},
                                  headers={"Origin": "http://evil.example"}) as r:
            self.assertEqual(r.status, 403)
        async with self.http.get(self.base + "/api/info", headers={"Host": "evil.example"}) as r:
            self.assertEqual(r.status, 403)
        with self.assertRaises(aiohttp.WSServerHandshakeError) as cm:
            await self.http.ws_connect(self.base + "/ws", origin="http://evil.example")
        self.assertEqual(cm.exception.status, 403)
        # same-origin page and Origin-less clients (native apps) are fine
        ws = await self.http.ws_connect(self.base + "/ws", origin=self.base)
        await ws.close()
        async with self.http.post(self.base + "/api/characters", json={"name": "Y"},
                                  headers={"Origin": self.base}) as r:
            self.assertEqual(r.status, 201)


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class AllowedSites(unittest.IsolatedAsyncioTestCase):
    SITE, OTHER = "https://app.example.com", "https://app.example.com.evil.example"

    async def start(self, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = create_app(Settings.load(env={}, data_dir=tmp.name, stt="off", llm="fake", voice_url="http://127.0.0.1:9", **settings))
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.http = aiohttp.ClientSession()
        self.addAsyncCleanup(self.http.close)
        self.base = f"http://127.0.0.1:{runner.addresses[0][1]}"

    async def ask(self, method, path, origin, **more):
        headers = {"Origin": origin, **more.pop("headers", {})}
        async with self.http.request(method, self.base + path, headers=headers, **more) as r:
            await r.read()
            return r.status, r.headers

    async def test_a_page_on_a_named_site(self):
        await self.start(allowed_origins=f" {self.SITE.upper()}/ , http://192.168.1.20:8800")
        status, h = await self.ask("OPTIONS", "/api/characters", self.SITE, headers={"Access-Control-Request-Method": "POST"})
        self.assertEqual((status, h["Access-Control-Allow-Origin"], h["Vary"]), (204, self.SITE, "Origin"))
        self.assertIn("DELETE", h["Access-Control-Allow-Methods"])
        self.assertIn("Authorization", h["Access-Control-Allow-Headers"])
        for method, path, body, expected in (("GET", "/api/models", None, 200), ("POST", "/api/characters", {"name": "X"}, 201),
                                             ("GET", "/api/characters/999", None, 404), ("GET", "/audio/nothing.wav", None, 404),
                                             ("GET", "/voice/voices", None, 502)):
            with self.subTest(path=path):
                status, h = await self.ask(method, path, self.SITE, json=body)
                self.assertEqual((status, h["Access-Control-Allow-Origin"]), (expected, self.SITE))
        ws = await self.http.ws_connect(self.base + "/ws", origin=self.SITE)
        await ws.close()
        self.assertEqual((await self.ask("GET", "/api/models", "http://192.168.1.20:8800"))[1]["Access-Control-Allow-Origin"],
                         "http://192.168.1.20:8800")

    async def test_what_stays_shut_to_it(self):
        await self.start(allowed_origins=self.SITE, token="s3cret")
        auth = {"Authorization": "Bearer s3cret"}
        for method, path in (("GET", "/api/settings"), ("POST", "/api/settings"), ("POST", "/api/gpu/hold"), ("POST", "/api/gpu/release"),
                             ("GET", "/voice/api/studio/voices"), ("POST", "/voice/api/gpu/hold")):
            with self.subTest(path=path):
                self.assertEqual((await self.ask(method, path, self.SITE, headers=auth))[0], 403)
        # whether it's lent out may be seen
        self.assertEqual((await self.ask("GET", "/api/gpu", self.SITE, headers=auth))[0], 200)

    def test_no_way_around_by_spelling(self):
        from parley.server import closed_to_sites
        for path in ("/voice/api/x", "/voice//api/x", "/voice/a/../api/x", "/voice/./api", "/voice/../../api/x", "/api/settings/"):
            self.assertTrue(closed_to_sites(path), path)
        for path in ("/voice/voices", "/voice/tts", "/api/gpu", "/api/characters", "/ws"):
            self.assertFalse(closed_to_sites(path), path)

    async def test_the_token_still_counts(self):
        await self.start(allowed_origins=self.SITE, token="s3cret")
        # the browser asks first without it, and may read the refusal
        self.assertEqual((await self.ask("OPTIONS", "/api/models", self.SITE, headers={"Access-Control-Request-Method": "GET"}))[0], 204)
        status, h = await self.ask("GET", "/api/models", self.SITE)
        self.assertEqual((status, h["Access-Control-Allow-Origin"]), (401, self.SITE))
        with self.assertRaises(aiohttp.WSServerHandshakeError) as cm:
            await self.http.ws_connect(self.base + "/ws", origin=self.SITE)
        self.assertEqual(cm.exception.status, 401)

    async def test_everybody_else_is_turned_away(self):
        for allowed in (self.SITE, ""):
            await self.start(allowed_origins=allowed)
            for origin in (self.OTHER, "http://app.example.com", "https://app.example.com:444", "null", *([] if allowed else [self.SITE])):
                with self.subTest(allowed=allowed, origin=origin):
                    for method in ("OPTIONS", "POST"):
                        status, h = await self.ask(method, "/api/characters", origin, headers={"Access-Control-Request-Method": "POST"})
                        self.assertEqual(status, 403)
                        self.assertNotIn("Access-Control-Allow-Origin", h)
                    self.assertNotIn("Access-Control-Allow-Origin", (await self.ask("GET", "/api/models", origin))[1])
                    with self.assertRaises(aiohttp.WSServerHandshakeError):
                        await self.http.ws_connect(self.base + "/ws", origin=origin)

    def test_only_whole_addresses(self):
        load = lambda v: Settings.load(env={"PARLEY_ALLOWED_ORIGINS": v}).origin_list()      # noqa: E731
        self.assertEqual(load("https://App.example.com:443/, http://localhost:5174,"), ["https://app.example.com", "http://localhost:5174"])
        for bad in ("*", "null", "https://*.example.com", "app.example.com", "https://app.example.com/page", "https://a@b.example", "ftp://x"):
            with self.subTest(bad), self.assertRaises(ValueError):
                load(bad)


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class LLMDown(unittest.IsolatedAsyncioTestCase):
    async def test_an_unreachable_llm_gives_an_error_and_the_chat_goes_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(Settings.load(env={}, data_dir=tmp, stt="off", llm="openai", llm_url="http://127.0.0.1:9/v1",
                                           voice_url="http://127.0.0.1:9"))
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            base = f"http://127.0.0.1:{runner.addresses[0][1]}"
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.get(base + "/api/info") as r:
                        llm = (await r.json())["llm"]
                    self.assertEqual((llm["backend"], llm["reachable"]), ("openai", False))
                    ws = await http.ws_connect(base + "/ws")
                    await ws.send_json({"type": "hello", "protocol": 2})
                    await ws.send_json({"type": "session.start"})
                    await ws.send_json({"type": "say", "text": "anyone there?"})
                    frames = []
                    while not (frames and frames[-1].get("type") == "state" and frames[-1]["state"] == "idle"
                               and any(f["type"] == "error" for f in frames)):
                        frames.append(json.loads((await ws.receive(timeout=5)).data))
                    error = next(f for f in frames if f["type"] == "error")
                    self.assertEqual(error["code"], "llm_error")
                    self.assertIn("not reachable", error["text"])
                    cancel = [f for f in frames if f["type"] == "reply.cancel" and f["heard_text"] == ""]
                    self.assertTrue(cancel)
                    chat_id = next(f for f in frames if f["type"] == "session.started")["chat_id"]
                    async with http.get(f"{base}/api/chats/{chat_id}/messages") as r:
                        roles = [m["role"] for m in (await r.json())["messages"]]
                    self.assertEqual(roles, ["char", "user"])        # no empty reply left behind
                    await ws.send_json({"type": "ping", "t": 5})
                    self.assertEqual(json.loads((await ws.receive(timeout=5)).data)["type"], "pong")
                    await ws.close()
            finally:
                await runner.cleanup()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Token(unittest.IsolatedAsyncioTestCase):
    async def test_token_required_when_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(Settings.load(env={}, data_dir=tmp, llm="fake", token="s3cret", stt="off"))
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            base = f"http://127.0.0.1:{runner.addresses[0][1]}"
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.get(base + "/api/info") as r:
                        self.assertEqual(r.status, 401)
                    async with http.get(base + "/api/info", headers={"Authorization": "Bearer s3cret"}) as r:
                        self.assertEqual(r.status, 200)
                    async with http.get(base + "/") as r:          # the page itself loads; it passes ?token= on
                        self.assertEqual(r.status, 200)
                    with self.assertRaises(aiohttp.WSServerHandshakeError):
                        await http.ws_connect(base + "/ws")
                    ws = await http.ws_connect(base + "/ws?token=s3cret")
                    await ws.close()
            finally:
                await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
