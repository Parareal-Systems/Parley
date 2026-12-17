"""Chat history, character editing, voices and one-off speech over the WebSocket
(docs/PROTOCOL.md): the brain with the fake LLM and a fake coqui. Needs aiohttp, so it runs
in the brain image and is skipped on a bare host Python.
"""
import asyncio
import json
import unittest

import support
from parley.seed import VOICE

if support.HAVE_AIOHTTP:
    from parley.server import PARLEY
    from test_tts_pipeline import CHUNK0, CHUNK2, FakeCoqui, Pipeline
else:  # pragma: no cover
    Pipeline = unittest.IsolatedAsyncioTestCase


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class History(Pipeline):
    async def test_history_follows_every_session_started(self):
        ws = await self.connect(audio=False)
        cid = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "session.start", "chat_id": "new", "bindings": [{"character_id": cid}]})
        started, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        history = await self.recv(ws)                       # right after session.started, before the greeting
        self.assertEqual(history["type"], "history")
        self.assertEqual((history["chat_id"], history["messages"], history["more"]), (started["chat_id"], [], False))
        await self.reply(ws)
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")

        chat_id = started["chat_id"]
        store = self.app[PARLEY].store
        store.add_message(chat_id, "user", "Sam", "Hello *there*!")
        full = store.add_message(chat_id, "char", "Wren", "Wren: [happy] *waves* Hi **there**, Sam! [tender] Nice to see you.",
                                 heard_text="Wren: [happy] *waves* Hi **there**, Sam! [tender] Nice to see you.")
        cut = store.add_message(chat_id, "char", "Wren", "[sad] I lost my fern. Wren: It was old.",
                                heard_text="[sad] I lost my fern.")
        store.add_message(chat_id, "note", "pose", "Sam sits down.")

        other = await self.connect(audio=False)
        await other.send_json({"type": "session.start", "chat_id": chat_id})
        resumed, _ = await self.until(other, lambda m: m["type"] == "session.started")
        self.assertTrue(resumed["resumed"])
        history = await self.recv(other)
        self.assertEqual(history["type"], "history")
        self.assertFalse(history["more"])
        msgs = history["messages"]
        self.assertEqual([m["role"] for m in msgs], ["char", "user", "char", "char", "note"])
        for m in msgs:
            self.assertEqual(set(m), {"id", "role", "sender", "text", "heard_text", "created"})
        self.assertEqual(msgs[0]["text"], "Oh, hi there! Perfect timing, I just put the kettle on. "
                                          "Come in out of the rain. What can I do for you today?")
        self.assertIsNone(msgs[0]["heard_text"])
        self.assertEqual((msgs[1]["text"], msgs[1]["heard_text"]), ("Hello *there*!", None))   # user text as typed
        self.assertEqual(msgs[2]["id"], full["id"])
        self.assertEqual((msgs[2]["text"], msgs[2]["heard_text"]), ("Hi there, Sam! Nice to see you.", None))
        self.assertEqual(msgs[3]["id"], cut["id"])
        self.assertEqual((msgs[3]["text"], msgs[3]["heard_text"]), ("I lost my fern. It was old.", "I lost my fern."))
        self.assertEqual((msgs[4]["sender"], msgs[4]["text"]), ("pose", "Sam sits down."))
        await ws.close()
        await other.close()

    async def test_chat_history_pages_backwards(self):
        ws = await self.connect(audio=False)
        started, _ = await self.start_session(ws, report=False)
        chat_id = started["chat_id"]
        store = self.app[PARLEY].store
        for i in range(60):
            store.add_message(chat_id, "user", "Sam", f"line {i}")
        # 61 messages: the greeting and 60 lines
        await ws.send_json({"type": "chat.history"})
        page, _ = await self.until(ws, lambda m: m["type"] == "history")
        self.assertEqual((page["chat_id"], len(page["messages"]), page["more"]), (chat_id, 50, True))
        self.assertEqual(page["messages"][-1]["text"], "line 59")
        self.assertEqual(page["messages"][0]["text"], "line 10")
        ids = [m["id"] for m in page["messages"]]
        self.assertEqual(ids, sorted(ids))
        await ws.send_json({"type": "chat.history", "before_id": ids[0], "limit": 8})
        older, _ = await self.until(ws, lambda m: m["type"] == "history")
        self.assertEqual([m["text"] for m in older["messages"]], [f"line {i}" for i in range(2, 10)])
        self.assertTrue(older["more"])
        await ws.send_json({"type": "chat.history", "before_id": older["messages"][0]["id"]})
        oldest, _ = await self.until(ws, lambda m: m["type"] == "history")
        self.assertEqual([m["role"] for m in oldest["messages"]], ["char", "user", "user"])
        self.assertFalse(oldest["more"])
        await ws.send_json({"type": "chat.history", "limit": 500})
        capped, _ = await self.until(ws, lambda m: m["type"] == "history")
        self.assertEqual((len(capped["messages"]), capped["more"]), (61, False))

        # Without a session: a chat_id is enough; without one it is no_session
        lone = await self.connect(audio=False)
        await lone.send_json({"type": "chat.history", "chat_id": chat_id, "limit": 3})
        page, _ = await self.until(lone, lambda m: m["type"] == "history")
        self.assertEqual([m["text"] for m in page["messages"]], ["line 57", "line 58", "line 59"])
        for frame, code in (({"type": "chat.history"}, "no_session"),
                            ({"type": "chat.history", "chat_id": 9999}, "not_found"),
                            ({"type": "chat.history", "chat_id": "x"}, "bad_request"),
                            ({"type": "chat.history", "chat_id": chat_id, "limit": 0}, "bad_request"),
                            ({"type": "chat.history", "chat_id": chat_id, "before_id": "x"}, "bad_request")):
            await lone.send_json(frame)
            err, _ = await self.until(lone, lambda m: m["type"] == "error")
            self.assertEqual((err["code"], err["ref"]), (code, "chat.history"), frame)
        await ws.close()
        await lone.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Characters(Pipeline):
    async def error(self, ws, frame, code):
        await ws.send_json(frame)
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], code, frame)
        return err

    async def test_get_and_update_reach_every_client(self):
        a = await self.connect(audio=False)
        b = await self.connect(audio=False)
        wren = self.lists["characters"][0]["id"]
        await a.send_json({"type": "character.get", "id": wren})
        got, _ = await self.until(a, lambda m: m["type"] == "character")
        c = got["character"]
        self.assertEqual(set(c), {"id", "name", "description", "personality", "scenario", "first_mes", "mes_example",
                                  "system_prompt", "post_history_instructions", "creator_notes", "tags", "voice",
                                  "attitude", "temperament", "model"})
        self.assertIsNone(c["model"])                       # the server's model
        self.assertEqual((c["id"], c["name"], c["tags"]), (wren, "Wren", ["parley", "default", "sfw"]))
        self.assertEqual(c["voice"], {"voice": VOICE, "fx": None, "rate": None, "pitch": None, "volume": None,
                                      "language": "en"})

        # A description and voice change: everyone gets `character`, nobody gets `lists`
        await a.send_json({"type": "character.update", "id": wren,
                           "fields": {"description": "{{char}} grows EDITED-ORCHIDS now.",
                                      "voice": {"voice": "Ana Florence", "rate": 2, "language": None}}})
        for ws in (a, b):
            msg, seen = await self.until(ws, lambda m: m["type"] == "character")
            self.assertEqual(msg["character"]["description"], "{{char}} grows EDITED-ORCHIDS now.")
            self.assertEqual(msg["character"]["voice"], {"voice": "Ana Florence", "fx": None, "rate": 2, "pitch": None,
                                                         "volume": None, "language": None})
        self.assertEqual(await self.quiet(b, 0.3), [])           # no `lists`: neither name nor tags changed
        stored = self.app[PARLEY].store.get_character(wren)["card"]
        self.assertEqual(stored["extensions"]["parley"]["max_sentences"], 3)      # other settings kept
        self.assertNotIn("language", stored["extensions"]["parley"])

        # A rename: `character` and then `lists`, to everyone
        await b.send_json({"type": "character.update", "id": wren, "fields": {"name": "  Wren   Ashford ",
                                                                            "tags": ["shop", "shop", " tea "]}})
        for ws in (a, b):
            msg, _ = await self.until(ws, lambda m: m["type"] == "character")
            self.assertEqual((msg["character"]["name"], msg["character"]["tags"]), ("Wren Ashford", ["shop", "tea"]))
            lists, _ = await self.until(ws, lambda m: m["type"] == "lists")
            self.assertEqual(lists["characters"][0]["name"], "Wren Ashford")

        for frame, code in (({"type": "character.get", "id": 999}, "not_found"),
                            ({"type": "character.get", "id": "x"}, "bad_request"),
                            ({"type": "character.update", "id": 999, "fields": {}}, "not_found"),
                            ({"type": "character.update", "id": wren, "fields": {"name": "  "}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"name": "x" * 101}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"description": "x" * 40000}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"description": 5}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"colour": "red"}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"tags": "a, b"}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"voice": {"rate": 99}}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"voice": {"speed": 1}}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": {"voice": "loud"}}, "bad_request"),
                            ({"type": "character.update", "id": wren, "fields": [1]}, "bad_request"),
                            ({"type": "character.update", "id": wren}, "bad_request")):
            err = await self.error(a, frame, code)
            self.assertEqual(err["ref"], frame["type"])
        self.assertEqual(self.app[PARLEY].store.get_character(wren)["name"], "Wren Ashford")
        await a.close()
        await b.close()

    async def test_an_open_chat_uses_the_edited_card_from_its_next_turn(self):
        ws = await self.connect(audio=False)
        started, _ = await self.start_session(ws, report=False)
        wren = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "character.update", "id": wren,
                            "fields": {"name": "Robin", "personality": "PERSONALITY-EDITED"}})
        await self.until(ws, lambda m: m["type"] == "lists")
        await ws.send_json({"type": "say", "text": "who are you?"})
        r = await self.reply(ws)
        self.assertEqual(r["start"]["speaker"], "Robin")
        prompt = json.dumps(self.app[PARLEY].llm.requests[-1]["messages"])
        self.assertIn("PERSONALITY-EDITED", prompt)
        self.assertIn("You are Robin", prompt)
        await ws.close()

    async def created(self, *sockets):
        """Each socket gets `character` and then `lists`; returns the character."""
        made = None
        for ws in sockets:
            msg, _ = await self.until(ws, lambda m: m["type"] == "character")
            lists, _ = await self.until(ws, lambda m: m["type"] == "lists")
            self.assertIn(msg["character"]["id"], [c["id"] for c in lists["characters"]])
            made = made or msg["character"]
            self.assertEqual(msg["character"], made)
        return made, lists

    async def test_create_blank_and_copy(self):
        a = await self.connect(audio=False)
        b = await self.connect(audio=False)
        wren = self.lists["characters"][0]["id"]
        await a.send_json({"type": "character.update", "id": wren, "fields": {"voice": {"voice": "Ana Florence"}}})
        for ws in (a, b):
            await self.until(ws, lambda m: m["type"] == "character")

        await a.send_json({"type": "character.create"})
        blank, _ = await self.created(a, b)
        self.assertEqual((blank["name"], blank["description"], blank["tags"]), ("New character", "", []))
        self.assertEqual(set(blank["voice"].values()), {None})

        await b.send_json({"type": "character.create", "fields": {"name": "Ada", "first_mes": "Hello, {{user}}."}})
        ada, _ = await self.created(a, b)
        self.assertEqual((ada["name"], ada["first_mes"]), ("Ada", "Hello, {{user}}."))

        await a.send_json({"type": "character.create", "copy_from": wren, "fields": {"tags": ["copied"]}})
        copy, lists = await self.created(a, b)
        original = self.app[PARLEY].store.get_character(wren)
        self.assertNotEqual(copy["id"], wren)
        self.assertEqual(copy["name"], "Wren (copy)")
        self.assertEqual(copy["description"], original["card"]["description"])
        self.assertEqual(copy["voice"]["voice"], "Ana Florence")
        self.assertEqual(copy["tags"], ["copied"])
        stored = self.app[PARLEY].store.get_character(copy["id"])
        self.assertEqual(stored["card"]["extensions"]["parley"]["max_sentences"], 3)
        self.assertEqual(stored["source"], "copy")
        self.assertEqual(sorted(c["name"] for c in lists["characters"]), ["Ada", "New character", "Wren", "Wren (copy)"])

        for frame, code in (({"type": "character.create", "copy_from": 999}, "not_found"),
                            ({"type": "character.create", "fields": {"name": ""}}, "bad_request"),
                            ({"type": "character.create", "fields": {"oops": 1}}, "bad_request"),
                            ({"type": "character.create", "fields": "Ada"}, "bad_request")):
            await self.error(a, frame, code)
        self.assertEqual(self.app[PARLEY].store.count_characters(), 4)
        await a.close()
        await b.close()

    async def test_delete_ends_its_chats_and_tells_every_client(self):
        a = await self.connect(audio=False)
        await self.start_session(a, report=False)
        b = await self.connect(audio=False)
        wren = self.lists["characters"][0]["id"]
        await b.send_json({"type": "character.create", "fields": {"name": "Ada"}})
        ada, _ = await self.created(a, b)
        store = self.app[PARLEY].store
        self.assertTrue(store.list_chats(character_id=wren))

        await b.send_json({"type": "character.delete", "id": wren})
        ended, _ = await self.until(a, lambda m: m["type"] == "session.ended")
        self.assertEqual(ended["reason"], "Wren was deleted")
        for ws in (a, b):
            gone, _ = await self.until(ws, lambda m: m["type"] == "character.deleted")
            self.assertEqual((gone["id"], gone["name"]), (wren, "Wren"))
            lists, _ = await self.until(ws, lambda m: m["type"] == "lists")
            self.assertEqual([c["name"] for c in lists["characters"]], ["Ada"])
            self.assertEqual(lists["chats"], [])
        self.assertIsNone(store.get_character(wren))
        self.assertEqual(store.list_chats(character_id=wren), [])

        for frame, code in (({"type": "character.delete", "id": wren}, "not_found"),
                            ({"type": "character.delete"}, "bad_request"),
                            ({"type": "character.delete", "id": "x"}, "bad_request")):
            await self.error(b, frame, code)
        self.assertEqual(store.count_characters(), 1)
        self.assertEqual(ada["name"], "Ada")
        await a.close()
        await b.close()

    async def test_a_voice_change_applies_to_the_next_chunk(self):
        self.settings.tts_in_flight = 1
        self.app[PARLEY].hub.tts_slots = asyncio.Semaphore(1)
        self.coqui.delay = lambda text: 0.4
        ws = await self.connect()
        await self.start_session(ws)
        wren = self.lists["characters"][0]["id"]
        self.coqui.requests.clear()
        await ws.send_json({"type": "say", "text": "hi"})
        first, _ = await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await ws.send_json({"type": "character.update", "id": wren, "fields": {"voice": {"voice": "trained: wren"}}})
        r = await self.reply_rest(ws, first["message_id"])
        self.assertEqual(len(r), 2)
        voices = {q["text"]: q.get("voice") for q in self.coqui.requests}
        chunk0 = next(t for t in voices if CHUNK0 in t)
        chunk2 = next(t for t in voices if CHUNK2 in t)
        self.assertEqual(voices[chunk0], VOICE)                 # voiced before the change
        self.assertEqual(voices[chunk2], "trained: wren")  # still waiting for coqui when it changed
        await ws.close()

    async def reply_rest(self, ws, message_id):
        end, frames = await self.until(ws, lambda m: m["type"] in ("reply.end", "reply.cancel")
                                       and m["message_id"] == message_id)
        return [m for m in frames if m["type"] == "reply.chunk" and m["message_id"] == message_id]

    async def test_rest_patch_is_broadcast_too(self):
        ws = await self.connect(audio=False)
        wren = self.lists["characters"][0]["id"]
        async with self.http.patch(f"{self.base}/api/characters/{wren}", json={"parley": {"fx": "deeper"}}) as r:
            self.assertEqual(r.status, 200)
        msg, _ = await self.until(ws, lambda m: m["type"] == "character")
        self.assertEqual(msg["character"]["voice"]["fx"], "deeper")
        await ws.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Voices(Pipeline):
    async def test_voices_list(self):
        ws = await self.connect(audio=False)
        await ws.send_json({"type": "voices.list"})
        msg, _ = await self.until(ws, lambda m: m["type"] == "voices")
        self.assertEqual(msg["voices"], ["Claribel Dervla", "Ana Florence", "clone: wren.wav", "trained: wren"])
        self.assertEqual(msg["effects"], [{"id": "deeper", "label": "Deeper"}, {"id": "hall", "label": "Large hall"}])
        self.assertIsNone(msg["default"])
        self.assertNotIn("error", msg)
        await self.coqui.stop()
        await ws.send_json({"type": "voices.list"})
        msg, _ = await self.until(ws, lambda m: m["type"] == "voices")
        self.assertEqual((msg["voices"], msg["effects"]), ([], []))
        self.assertIn("voice service", msg["error"])
        self.coqui = FakeCoqui()
        await self.coqui.start()
        await ws.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Speak(Pipeline):
    async def test_tts_with_the_sessions_character(self):
        ws = await self.connect(audio=False)
        started, _ = await self.start_session(ws, report=False)
        wren = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "character.update", "id": wren,
                            "fields": {"voice": {"voice": "clone: wren.wav", "fx": "hall", "pitch": -2}}})
        await self.until(ws, lambda m: m["type"] == "character")
        before = len(await self.messages(started["chat_id"]))
        self.coqui.requests.clear()
        await ws.send_json({"type": "tts", "ref": "bark-1",
                            "text": "Wren: [happy] *waves at you* Hello **there**, {{user}}! [tender] Nice day."})
        audio, _ = await self.until(ws, lambda m: m["type"] == "tts.audio")
        self.assertEqual(set(audio) - {"_t"}, {"type", "ref", "audio", "duration", "text"})
        self.assertEqual(audio["ref"], "bark-1")
        self.assertEqual(audio["text"], "Hello there, Sam! Nice day.")
        self.assertRegex(audio["audio"], r"^/audio/[0-9a-f]{32}\.wav$")
        self.assertAlmostEqual(audio["duration"], 0.3, places=2)
        status, headers, body = await self.fetch(audio["audio"])
        self.assertEqual((status, body[:4]), (200, b"RIFF"))
        self.assertEqual(len(self.coqui.requests), 1)
        q = self.coqui.requests[0]
        self.assertEqual(q, {"text": "Hello there, Sam! Nice day.", "voice": "clone: wren.wav", "fx": "hall",
                             "pitch": "-2", "language": "en", "emotion": "happy"})
        self.assertEqual(len(await self.messages(started["chat_id"])), before)     # not stored in the chat
        await ws.close()

    async def test_tts_without_a_session(self):
        ws = await self.connect(audio=False)
        wren = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "character.update", "id": wren, "fields": {"voice": {"voice": "Ana Florence"}}})
        await self.until(ws, lambda m: m["type"] == "character")
        self.coqui.requests.clear()
        await ws.send_json({"type": "tts", "text": "Good morning!", "character_id": wren, "ref": 7})
        audio, _ = await self.until(ws, lambda m: m["type"] == "tts.audio")
        self.assertEqual((audio["ref"], audio["text"]), (7, "Good morning!"))
        self.assertEqual(self.coqui.requests[-1]["voice"], "Ana Florence")
        await ws.send_json({"type": "tts", "text": "No one in particular."})
        audio, _ = await self.until(ws, lambda m: m["type"] == "tts.audio")
        self.assertIsNone(audio["ref"])
        self.assertEqual(self.coqui.requests[-1], {"text": "No one in particular."})      # coqui's default voice
        await ws.close()

    async def test_tts_errors(self):
        ws = await self.connect(audio=False)
        for frame, code, ref in (({"type": "tts", "text": "hi", "character_id": 999, "ref": "r1"}, "not_found", "r1"),
                                 ({"type": "tts", "text": "x" * 501, "ref": "r2"}, "bad_request", "r2"),
                                 ({"type": "tts", "text": "   "}, "bad_request", "tts"),
                                 ({"type": "tts", "text": "[happy] *smiles*", "ref": "r3"}, "bad_request", "r3"),
                                 ({"type": "tts", "text": "hi", "ref": {"a": 1}}, "bad_request", "tts")):
            await ws.send_json(frame)
            err, _ = await self.until(ws, lambda m: m["type"] == "error")
            self.assertEqual((err["code"], err["ref"]), (code, ref), frame)
        self.coqui.fail = lambda text: 500
        await ws.send_json({"type": "tts", "text": "Can you hear me?", "ref": "r4"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("voice_unavailable", "r4"))
        self.assertIn("500", err["text"])
        await ws.close()

    async def test_tts_shares_the_in_flight_limit_and_does_not_block_the_connection(self):
        self.settings.tts_in_flight = 1
        self.app[PARLEY].hub.tts_slots = asyncio.Semaphore(1)
        self.coqui.delay = lambda text: 0.3
        ws = await self.connect(audio=False)
        for i in range(3):
            await ws.send_json({"type": "tts", "text": f"Line number {i}.", "ref": i})
        await ws.send_json({"type": "ping", "t": "x"})
        await ws.send_json({"type": "character.get", "id": self.lists["characters"][0]["id"]})
        first, _ = await self.until(ws, lambda m: m["type"] in ("character", "tts.audio"))
        self.assertEqual(first["type"], "character")            # answered while the lines synthesise
        refs = []
        while len(refs) < 3:
            m, _ = await self.until(ws, lambda m: m["type"] == "tts.audio")
            refs.append(m["ref"])
        self.assertEqual(sorted(refs), [0, 1, 2])
        self.assertEqual(self.coqui.max_open, 1)
        await ws.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class SpeakWithoutVoice(Pipeline):
    SETTINGS = {"voice_url": ""}

    async def test_speech_off(self):
        ws = await self.connect(audio=False)
        await ws.send_json({"type": "tts", "text": "hello", "ref": "x"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("voice_unavailable", "x"))
        await ws.send_json({"type": "voices.list"})
        msg, _ = await self.until(ws, lambda m: m["type"] == "voices")
        self.assertEqual((msg["voices"], msg["effects"]), ([], []))
        self.assertIn("off", msg["error"])
        await ws.close()


if __name__ == "__main__":
    unittest.main()
