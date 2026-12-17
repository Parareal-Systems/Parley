"""The MCP server against a real brain (fake LLM, no speech input) and a stand-in voice service, all
on loopback. Needs the parley-mcp image and the brain's code:

  docker run --rm --network none -v "$PWD/services/mcp/tests:/app/tests:ro" \
      -v "$PWD/services/brain:/brain:ro" parley-mcp python -m unittest discover -s tests
"""
import asyncio
import io
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mcp import Client

TOKEN = "s3cret"


def wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes(b"\0\0" * 2400)
    return out.getvalue()


class FakeVoice(BaseHTTPRequestHandler):
    asked = []

    def do_GET(self):
        self.asked.append(self.path)
        body, kind = (wav(), "audio/wav") if self.path.startswith("/tts") else \
            (b"clone: wren.wav\nOther", "text/plain") if self.path.startswith("/voices") else (b"{}", "application/json")
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port):
    for _ in range(100):
        try:
            return socket.create_connection(("127.0.0.1", port), 1).close()
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"nothing on port {port}")


class McpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.voice = ThreadingHTTPServer(("127.0.0.1", 0), FakeVoice)
        threading.Thread(target=cls.voice.serve_forever, daemon=True).start()
        port = free_port()
        cls.brain = subprocess.Popen(
            [sys.executable, "-m", "parley"], cwd=os.environ.get("PARLEY_TEST_BRAIN", "/brain"),
            env={**os.environ, "PARLEY_LLM": "fake", "PARLEY_STT": "off", "PARLEY_DATA": cls.tmp.name, "PARLEY_PORT": str(port),
                 "PARLEY_VOICE_URL": f"http://127.0.0.1:{cls.voice.server_port}", "PARLEY_TOKEN": TOKEN},
            stdout=subprocess.DEVNULL)
        wait_for(port)
        os.environ.update(PARLEY_MCP_BRAIN_URL=f"http://127.0.0.1:{port}", PARLEY_TOKEN=TOKEN,
                          PARLEY_MCP_HOSTS="mcp.parley.internal")
        import server
        cls.server = server

    @classmethod
    def tearDownClass(cls):
        cls.brain.terminate()
        cls.brain.wait()
        cls.voice.shutdown()
        cls.voice.server_close()
        cls.tmp.cleanup()

    def call(self, tool, /, **args):
        async def go():
            async with Client(self.server.server) as client:
                return await client.call_tool(tool, args)
        return asyncio.run(go())

    def ok(self, tool, /, **args):
        r = self.call(tool, **args)
        self.assertFalse(r.is_error, r.content)
        data = r.structured_content
        return data["result"] if set(data) == {"result"} else data

    def refused(self, tool, /, **args):
        r = self.call(tool, **args)
        self.assertTrue(r.is_error)
        return r.content[0].text

    def test_status_and_lists(self):
        s = self.ok("status")
        self.assertEqual(s["model"]["status"], "loaded")
        self.assertIn(s["model"]["current"], s["models"])
        self.assertEqual(s["voice_service"], "ok")
        self.assertIn("Wren", [c["name"] for c in self.ok("list_characters")])
        self.assertIn("clone: wren.wav", self.ok("list_voices")["voices"])
        self.assertEqual(self.ok("get_character", character="wren")["name"], "Wren")

    def test_chat_starts_and_goes_on(self):
        first = self.ok("chat", message="Hello there", character="Wren")
        self.assertEqual(first["character"], "Wren")
        self.assertTrue(first["greeting"])
        self.assertTrue(first["reply"])
        second = self.ok("chat", message="And again", chat_id=first["chat_id"])
        self.assertEqual(second["chat_id"], first["chat_id"])
        self.assertNotIn("greeting", second)
        history = self.ok("chat_history", chat_id=first["chat_id"])
        self.assertEqual([m["role"] for m in history], ["char", "user", "char", "user", "char"])
        self.assertEqual([m["text"] for m in history if m["role"] == "user"], ["Hello there", "And again"])
        self.assertEqual(history[-1]["text"], second["reply"])
        self.assertEqual(history[0]["text"], first["greeting"])     # not cut off by the first message

    def test_a_character_without_a_greeting(self):
        made = self.ok("create_character", name="Quiet Wren", description="Says little.", voice="clone: wren.wav")
        self.assertEqual(self.ok("get_character", character=str(made["id"]))["voice"]["voice"], "clone: wren.wav")
        answer = self.ok("chat", message="Hi", character="quiet wren")
        self.assertNotIn("greeting", answer)
        self.assertTrue(answer["reply"])

    def test_speak(self):
        for args in ({}, {"character": "Wren"}, {"voice": "clone: wren.wav"}):
            r = self.call("speak", text="Good morning.", **args)
            self.assertFalse(r.is_error, r.content)
            self.assertEqual(r.content[0].type, "audio")
            self.assertEqual(r.content[0].mime_type, "audio/wav")
        self.assertIn("voice=clone:+wren.wav", FakeVoice.asked[-1])

    def test_mistakes_are_explained(self):
        self.assertIn("Wren", self.refused("chat", message="Hi", character="Nobody"))
        self.assertIn("not_found", self.refused("chat", message="Hi", chat_id=99999))
        self.assertIn("500", self.refused("speak", text="x" * 501))
        self.assertIn("not both", self.refused("speak", text="Hi", character="Wren", voice="Other"))
        self.assertTrue(self.refused("select_model", model="no-such-model"))

    def test_over_http(self):
        """Both protocol generations, the token, the host names and no web pages."""
        import uvicorn
        port = free_port()
        web = uvicorn.Server(uvicorn.Config(self.server.make_app(), port=port, log_level="error"))
        thread = threading.Thread(target=web.run, daemon=True)
        thread.start()
        wait_for(port)
        url = f"http://127.0.0.1:{port}/mcp"

        def post(**headers):
            body = (b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
                    b'"capabilities":{},"clientInfo":{"name":"test","version":"1"}}}')
            request = urllib.request.Request(url, body, {
                "Content-Type": "application/json", "Accept": "application/json, text/event-stream", **headers})
            try:
                with urllib.request.urlopen(request, timeout=10) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()
        try:
            bearer = {"Authorization": f"Bearer {TOKEN}"}
            status, body = post(**bearer)
            self.assertEqual(status, 200)
            self.assertIn(b'"protocolVersion":"2025-06-18"', body.replace(b" ", b""))
            self.assertEqual(post()[0], 401)
            self.assertEqual(post(Authorization="Bearer wrong")[0], 401)
            self.assertEqual(post(**bearer, Host="mcp.parley.internal")[0], 200)
            self.assertEqual(post(**bearer, Host="elsewhere.example")[0], 421)
            self.assertEqual(post(**bearer, Origin="https://elsewhere.example")[0], 403)
        finally:
            web.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    unittest.main()
