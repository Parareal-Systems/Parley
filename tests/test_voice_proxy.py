"""The voice service passed on at /voice/ (server.voice_proxy): the studio shows the Voice Studio and the
voice API from the brain's own address. Bodies and answers go through unchanged, the brain's own checks
(origin, token) apply, and nothing that identifies the caller is passed on.
Needs aiohttp, so it runs in the brain image.
"""
import io
import os
import tempfile
import unittest

import support

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley.config import Settings
    from parley.server import create_app


class FakeVoice:
    """A stand-in for the voice service: records what reaches it."""

    def __init__(self):
        self.seen = []                  # (method, path, query, headers, body length)
        self.bodies = []
        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app.router.add_route("*", "/{tail:.*}", self.any)
        self.runner = None

    async def start(self):
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        return f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def stop(self):
        await self.runner.cleanup()

    async def any(self, request):
        body = await request.read()
        self.seen.append((request.method, request.path, dict(request.query), dict(request.headers), len(body)))
        self.bodies.append(body)
        if request.path == "/":
            return web.Response(text="<!doctype html><title>Voice Studio</title>", content_type="text/html")
        if request.path == "/tts":
            return web.Response(body=b"RIFF0000WAVE", content_type="audio/wav",
                                headers={"X-Spoken-Text": "hello%20there", "Set-Cookie": "a=b"})
        if request.path.endswith("/import"):
            return web.json_response({"state": "splitting"}, status=202)
        if request.path == "/missing":
            return web.json_response({"error": "No such voice"}, status=404)
        return web.json_response({"ok": True, "path": request.path})


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class VoiceProxy(unittest.IsolatedAsyncioTestCase):
    SETTINGS = {}

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.voice = FakeVoice()
        voice_url = await self.voice.start()
        options = dict(env={}, data_dir=self.tmp.name, llm="fake", voice_url=voice_url,
                       stt_dir=os.path.join(self.tmp.name, "stt"))
        options.update(self.SETTINGS)
        self.runner = web.AppRunner(create_app(Settings.load(**options)), access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        self.http = aiohttp.ClientSession()

    async def asyncTearDown(self):
        await self.http.close()
        await self.runner.cleanup()
        await self.voice.stop()
        self.tmp.cleanup()

    async def test_page_and_redirect(self):
        async with self.http.get(self.base + "/voice?x=1", allow_redirects=False) as r:
            self.assertEqual(r.status, 302)
            self.assertEqual(r.headers["Location"], "/voice/?x=1")
        async with self.http.get(self.base + "/voice/") as r:
            self.assertEqual(r.status, 200)
            self.assertIn("text/html", r.headers["Content-Type"])
            self.assertIn("Voice Studio", await r.text())
        self.assertEqual(self.voice.seen[-1][1], "/")

    async def test_upload_goes_through_whole(self):
        body = os.urandom(3 * 1024 * 1024 + 17)
        headers = {"Content-Type": "audio/mpeg", "Origin": self.base, "Cookie": "c=1", "Referer": self.base + "/"}
        async with self.http.post(self.base + "/voice/api/studio/voices/wren/import?name=memo%201.m4a",
                                  data=io.BytesIO(body), headers=headers) as r:
            self.assertEqual(r.status, 202)
            self.assertEqual(await r.json(), {"state": "splitting"})
        method, path, query, seen, length = self.voice.seen[-1]
        self.assertEqual((method, path, query), ("POST", "/api/studio/voices/wren/import", {"name": "memo 1.m4a"}))
        self.assertEqual(self.voice.bodies[-1], body)
        self.assertEqual(seen.get("Content-Length"), str(len(body)))     # the voice service needs it
        self.assertNotIn("Transfer-Encoding", seen)
        for name in ("Origin", "Cookie", "Referer", "Authorization"):
            self.assertNotIn(name, seen)
        self.assertEqual(seen["Content-Type"], "audio/mpeg")

    async def test_answers_pass_through(self):
        async with self.http.get(self.base + "/voice/tts", params={"text": "hello there", "voice": "clone: a.wav"}) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers["Content-Type"], "audio/wav")
            self.assertEqual(r.headers["X-Spoken-Text"], "hello%20there")
            self.assertNotIn("Set-Cookie", r.headers)
            self.assertEqual(await r.read(), b"RIFF0000WAVE")
        self.assertEqual(self.voice.seen[-1][2], {"text": "hello there", "voice": "clone: a.wav"})
        async with self.http.get(self.base + "/voice/missing") as r:
            self.assertEqual(r.status, 404)
            self.assertEqual((await r.json())["error"], "No such voice")
        async with self.http.delete(self.base + "/voice/api/studio/voices/wren/takes/3") as r:
            self.assertEqual(r.status, 200)
        self.assertEqual(self.voice.seen[-1][:2], ("DELETE", "/api/studio/voices/wren/takes/3"))

    async def test_cross_site_writes_refused(self):
        async with self.http.post(self.base + "/voice/api/studio/voices", json={"name": "x"},
                                  headers={"Origin": "http://evil.example"}) as r:
            self.assertEqual(r.status, 403)
        self.assertEqual(self.voice.seen, [])

    async def test_voice_service_down(self):
        await self.voice.stop()
        async with self.http.get(self.base + "/voice/api/info") as r:
            self.assertEqual(r.status, 502)
            self.assertEqual((await r.json())["code"], "voice_unreachable")
        self.voice.runner = web.AppRunner(web.Application())     # for asyncTearDown
        await self.voice.runner.setup()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class VoiceProxyToken(VoiceProxy):
    SETTINGS = {"token": "s3cret"}

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.http._default_headers = {"Authorization": "Bearer s3cret"}      # the inherited tests pass

    async def test_token_needed_and_kept_here(self):
        async with aiohttp.ClientSession() as bare:
            async with bare.get(self.base + "/voice/api/info") as r:
                self.assertEqual(r.status, 401)
            self.assertEqual(self.voice.seen, [])
            async with bare.get(self.base + "/voice/api/info?token=s3cret&x=1") as r:
                self.assertEqual(r.status, 200)
        self.assertEqual(self.voice.seen[-1][2], {"x": "1"})                # the token stays here
        async with self.http.get(self.base + "/voice/api/info") as r:
            self.assertEqual(r.status, 200)
        self.assertNotIn("Authorization", self.voice.seen[-1][3])


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class NoVoiceService(unittest.IsolatedAsyncioTestCase):
    async def test_no_voice_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings.load(env={}, data_dir=tmp, llm="fake", voice_url="", stt_dir=os.path.join(tmp, "stt"))
            runner = web.AppRunner(create_app(settings), access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.get(f"http://127.0.0.1:{runner.addresses[0][1]}/voice/api/info") as r:
                        self.assertEqual(r.status, 404)
                        self.assertEqual((await r.json())["code"], "no_voice")
            finally:
                await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
