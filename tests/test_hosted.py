"""Hosted LLM providers (services/brain/parley/providers.py, llm.HostedLLM): settings and keys,
request bodies, error texts, and the brain end to end against a fake provider on loopback that
speaks OpenAI-compatible chat completions and Anthropic's Messages API. Nothing leaves the
machine: every provider URL points at 127.0.0.1. The parts that need aiohttp run in the brain
image; the rest runs on a bare host Python too.
"""
import asyncio
import json
import socket
import tempfile
import unittest

import support
from test_gpu_hold import REASON, HoldMixin
from test_models import Base

from parley import actions as act
from parley import providers
from parley.config import Settings
from parley.sse import LLMError

if support.HAVE_AIOHTTP:
    from aiohttp import web

    from parley.llm import HostedLLM
    from parley.server import PARLEY

OPENAI_KEY = "sk-test-openai-0123456789abcdef"
ANTHROPIC_KEY = "sk-ant-test-0123456789abcdef"
THOUGHT = "SECRET-THOUGHT about what to say"
REPLY = "Hello from far away. Nice to meet you."
# Fields only llama.cpp takes: a hosted request never carries them
LLAMA_ONLY = ("min_p", "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "grammar",
              "cache_prompt", "n_probs", "top_k", "repeat_penalty", "samplers", "id_slot", "reasoning_format")
MESSAGES = [{"role": "system", "content": "You are Wren."}, {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "How are you?"}]


def hosted_options(url: str, **more) -> dict:
    """Settings for OpenAI, Anthropic and a custom endpoint, all at the fake provider."""
    return dict(hosted_models=True, openai_api_key=OPENAI_KEY, openai_url=url + "/oa/v1", openai_models="gpt-test,gpt-other",
                anthropic_api_key=ANTHROPIC_KEY, anthropic_url=url + "/an/v1",
                anthropic_models="claude-opus-5-5,claude-haiku-5-5",
                custom_url=url + "/oa/v1", custom_models="local-test", **more)


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def settings(self, env=None, **options):
        options.setdefault("hosted_models", True)       # the switch is tested in test_features.py
        return Settings.load(env=env or {}, data_dir=self.tmp.name, **options)


class SettingsAndList(Tmp):

    def test_keys_come_from_the_usual_names_and_the_parley_name_wins(self):
        s = self.settings(env={"OPENAI_API_KEY": "sk-plain-aaaaaaaa", "ANTHROPIC_API_KEY": "sk-ant-bbbbbbbb",
                               "PARLEY_ANTHROPIC_API_KEY": " sk-ant-cccccccc ", "GEMINI_API_KEY": ""})
        self.assertEqual((s.openai_api_key, s.anthropic_api_key, s.gemini_api_key),
                         ("sk-plain-aaaaaaaa", "sk-ant-cccccccc", ""))

    def test_keys_stay_out_of_repr(self):
        s = self.settings(openai_api_key=OPENAI_KEY, anthropic_api_key=ANTHROPIC_KEY, llm_key="sk-local-secret-1234")
        for key in (OPENAI_KEY, ANTHROPIC_KEY, "sk-local-secret-1234"):
            self.assertNotIn(key, repr(s))
        entry = providers.Hosted(s).find("openai:gpt-4.1-mini")
        req = providers.build_request(entry, MESSAGES, max_tokens=64, stream=True)
        self.assertNotIn(OPENAI_KEY, repr(entry) + repr(req))

    def test_a_provider_lists_its_allowlist_once_it_has_a_key(self):
        s = self.settings(openai_api_key=OPENAI_KEY, openai_models="gpt-a, gpt-b,gpt-a", gemini_models="gemini-x",
                          ollama_models="llama-test", anthropic_models="")
        h = providers.Hosted(s)
        self.assertEqual([e.id for e in h.models()], ["openai:gpt-a", "openai:gpt-b", "ollama:llama-test"])
        st = {x["provider"]: x for x in h.status()}
        self.assertEqual(list(st), ["openai", "anthropic", "gemini", "moonshot", "openrouter", "ollama", "custom"])
        self.assertEqual((st["openai"]["key"], st["openai"]["models"]), (True, ["openai:gpt-a", "openai:gpt-b"]))
        self.assertEqual((st["gemini"]["key"], st["gemini"]["allowlist"], st["gemini"]["models"]),
                         (False, ["gemini-x"], []))
        self.assertEqual((st["ollama"]["key"], st["ollama"]["models"]), (None, ["ollama:llama-test"]))
        self.assertEqual((st["custom"]["url"], st["custom"]["models"]), ("", []))
        self.assertNotIn(OPENAI_KEY, json.dumps(h.status()))
        self.assertTrue(h.find("ollama:llama-test").shares_gpu)        # on this machine: a GPU hold pauses it
        self.assertFalse(h.find("openai:gpt-a").shares_gpu)
        self.assertIn("GEMINI_API_KEY (or PARLEY_GEMINI_API_KEY)", h.why_not("gemini:gemini-x"))
        self.assertIn("not in the OpenAI list (PARLEY_OPENAI_MODELS: gpt-a, gpt-b)", h.why_not("openai:gpt-z"))
        self.assertIn("PARLEY_CUSTOM_URL", h.why_not("custom:anything"))
        self.assertIsNone(providers.split("fake-small"))
        self.assertIsNone(providers.split("openai:"))
        self.assertEqual(providers.split("openai:gpt-a")[1], "gpt-a")

    def test_urls_shown_without_credentials(self):
        s = self.settings(custom_url="https://user:pw@example.invalid/v1?token=abc", custom_models="m")
        st = {x["provider"]: x for x in providers.Hosted(s).status()}
        self.assertEqual(st["custom"]["url"], "https://example.invalid/v1")

    def test_settings_are_checked(self):
        for bad in (dict(openai_url="api.openai.com/v1"), dict(hosted_max_tokens=8),
                    dict(hosted_extra='{"nope": {"seed": 1}}'), dict(hosted_extra="[1]"),
                    dict(hosted_extra='{"openai": 5}')):
            with self.assertRaises(ValueError, msg=bad):
                self.settings(**bad)

    def test_hosted_models_get_a_native_system_role(self):
        s = self.settings()
        self.assertEqual(providers.system_role_for(s, "openai:gpt-a"), "native")
        self.assertEqual(providers.system_role_for(s, "anthropic:claude-haiku-5-5"), "native")
        self.assertEqual(providers.system_role_for(s, "custom:x"), s.llm_system_role)   # follows the setting
        self.assertEqual(providers.system_role_for(s, "fake-small"), s.llm_system_role)


class Requests(Tmp):

    def setUp(self):
        super().setUp()
        s = self.settings(**hosted_options("http://127.0.0.1:9"), moonshot_api_key="sk-moon-00000000",
                          gemini_api_key="AIza-test-0000000000000", custom_api_key="",
                          hosted_extra='{"openai": {"user": "parley"}, "openai:gpt-test": {"seed": 7}, '
                                       '"anthropic:claude-haiku-5-5": {"output_config": null}}')
        self.h = providers.Hosted(s)

    def test_openai_style_body(self):
        e = self.h.find("openai:gpt-test")
        r = providers.build_request(e, MESSAGES, max_tokens=1024, stop=["\nSam:", " ", "a", "b", "c", "d"],
                                    temperature=0.7, top_p=1.0, stream=True)
        self.assertEqual(r.url, "http://127.0.0.1:9/oa/v1/chat/completions")
        self.assertEqual(r.body["max_completion_tokens"], 1024)
        self.assertNotIn("max_tokens", r.body)
        self.assertEqual(r.body["messages"][0], {"role": "system", "content": "You are Wren."})
        self.assertEqual((r.body["temperature"], r.body["stop"]), (0.7, ["\nSam:", "a", "b", "c"]))
        self.assertNotIn("top_p", r.body)                   # 1.0 is everyone's default
        self.assertEqual((r.body["user"], r.body["seed"]), ("parley", 7))
        for field in LLAMA_ONLY:
            self.assertNotIn(field, r.body)
        self.assertEqual(r.headers["Authorization"], f"Bearer {OPENAI_KEY}")
        self.assertEqual(r.headers["Accept"], "text/event-stream")
        plain = providers.build_request(e, MESSAGES, max_tokens=1024, stop=["\nSam:"], temperature=0.7, stream=False,
                                        plain=True)
        self.assertFalse(plain.optional)
        self.assertEqual(set(plain.body), {"model", "messages", "stream", "max_completion_tokens"})
        self.assertNotIn("seed", self.h.find("openai:gpt-other").extra)

    def test_token_field_per_provider(self):
        gemini = providers.Hosted(self.settings(gemini_api_key="AIza-test-0000000000000")).find("gemini:gemini-2.5-flash")
        self.assertIn("max_tokens", providers.build_request(gemini, MESSAGES, max_tokens=99, stream=True).body)
        k3 = self.h.find("moonshot:kimi-k3")
        body = providers.build_request(k3, MESSAGES, max_tokens=99, stream=True).body
        self.assertEqual((body["max_completion_tokens"], body["reasoning_effort"]), (99, "low"))
        custom = self.h.find("custom:local-test")
        r = providers.build_request(custom, MESSAGES, max_tokens=99, stream=True, tokens_field="max_completion_tokens")
        self.assertNotIn("max_tokens", r.body)
        self.assertNotIn("Authorization", r.headers)        # no key, no header

    def test_anthropic_body(self):
        e = self.h.find("anthropic:claude-opus-5-5")
        r = providers.build_request(e, MESSAGES, max_tokens=1024, stop=["\nSam:"], stream=True)
        self.assertEqual(r.url, "http://127.0.0.1:9/an/v1/messages")
        self.assertEqual((r.headers["x-api-key"], r.headers["anthropic-version"], r.headers["anthropic-beta"]),
                         (ANTHROPIC_KEY, providers.ANTHROPIC_VERSION, providers.FALLBACK_BETA))
        self.assertNotIn("Authorization", r.headers)
        b = r.body
        self.assertEqual(b["system"], [{"type": "text", "text": "You are Wren.", "cache_control": {"type": "ephemeral"}}])
        self.assertEqual([m["role"] for m in b["messages"]], ["user", "assistant", "user"])
        self.assertEqual(b["messages"][1]["content"],
                         [{"type": "text", "text": "Hello.", "cache_control": {"type": "ephemeral"}}])
        self.assertEqual(b["messages"][2]["content"], "How are you?")
        self.assertEqual((b["max_tokens"], b["stop_sequences"], b["output_config"], b["fallbacks"]),
                         (1024, ["\nSam:"], {"effort": "low"}, "default"))
        for field in ("temperature", "top_p", "top_k", "thinking") + LLAMA_ONLY:
            self.assertNotIn(field, b)
        haiku = providers.build_request(self.h.find("anthropic:claude-haiku-5-5"), MESSAGES, max_tokens=64, stream=False)
        self.assertNotIn("fallbacks", haiku.body)           # Haiku takes no server-side fallbacks
        self.assertNotIn("output_config", haiku.body)       # PARLEY_HOSTED_EXTRA removed it (null)
        self.assertNotIn("anthropic-beta", haiku.headers)

    def test_anthropic_merges_same_role_turns(self):
        e = self.h.find("anthropic:claude-haiku-5-5")
        b = providers.build_request(e, [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
                                    max_tokens=64, stream=True).body
        self.assertEqual(b["messages"], [{"role": "user", "content": "a\n\nb"}])
        self.assertNotIn("system", b)


class Answers(Tmp):

    def setUp(self):
        super().setUp()
        h = providers.Hosted(self.settings(**hosted_options("http://127.0.0.1:9")))
        self.oa, self.an = h.find("openai:gpt-test"), h.find("anthropic:claude-opus-5-5")

    def test_openai_stream_events(self):
        ev = lambda obj: providers.stream_event(self.oa, "", json.dumps(obj))   # noqa: E731
        self.assertEqual(ev({"choices": [{"delta": {"reasoning_content": THOUGHT}}]}), ("", None, False))
        self.assertEqual(ev({"choices": [{"delta": {"content": "Hi"}}]}), ("Hi", None, False))
        self.assertEqual(ev({"choices": [{"delta": {}, "finish_reason": "stop"}]}), ("", "stop", False))
        self.assertEqual(providers.stream_event(self.oa, "", "[DONE]"), ("", None, True))
        with self.assertRaises(LLMError) as cm:
            ev({"error": {"message": "The server is overloaded", "type": "server_error", "code": 529}})
        self.assertIn("overloaded", str(cm.exception))

    def test_anthropic_stream_events(self):
        ev = lambda obj: providers.stream_event(self.an, obj["type"], json.dumps(obj))  # noqa: E731
        self.assertEqual(ev({"type": "content_block_delta", "index": 0,
                             "delta": {"type": "thinking_delta", "thinking": THOUGHT}}), ("", None, False))
        self.assertEqual(ev({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi"}}),
                         ("Hi", None, False))
        self.assertEqual(ev({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}), ("", "end_turn", False))
        self.assertEqual(ev({"type": "message_stop"}), ("", None, True))
        self.assertEqual(ev({"type": "ping"}), ("", None, False))
        with self.assertRaises(LLMError) as cm:
            ev({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
        self.assertIn("Anthropic is overloaded", str(cm.exception))

    def test_endings_without_text(self):
        providers.check_ending(self.an, True, "refusal", 1024)          # some text came: kept
        with self.assertRaises(LLMError) as cm:
            providers.check_ending(self.an, False, "refusal", 1024)
        self.assertIn("declined", str(cm.exception))
        with self.assertRaises(LLMError) as cm:
            providers.check_ending(self.oa, False, "length", 1024)
        self.assertIn("PARLEY_HOSTED_MAX_TOKENS", str(cm.exception))
        self.assertIn("1024", str(cm.exception))


class Errors(Tmp):

    def setUp(self):
        super().setUp()
        h = providers.Hosted(self.settings(**hosted_options("http://127.0.0.1:9"), gemini_api_key="AIza-test-0000000000000"))
        self.oa, self.an = h.find("openai:gpt-test"), h.find("anthropic:claude-opus-5-5")
        self.gm = h.find("gemini:gemini-2.5-flash")

    def text(self, entry, status, body):
        out = providers.error_text(entry, status, body if isinstance(body, str) else json.dumps(body))
        for key in (OPENAI_KEY, ANTHROPIC_KEY, "AIza-test-0000000000000"):
            self.assertNotIn(key, out)
        return out

    def test_openai_errors(self):
        bad_key = {"error": {"message": f"Incorrect API key provided: {OPENAI_KEY}. You can find your API key at "
                                        "https://platform.openai.com/account/api-keys.",
                             "type": "invalid_request_error", "code": "invalid_api_key"}}
        self.assertEqual(self.text(self.oa, 401, bad_key),
                         "OpenAI refused the API key (HTTP 401). Check OPENAI_API_KEY (or PARLEY_OPENAI_API_KEY).")
        quota = {"error": {"message": "You exceeded your current quota, please check your plan and billing details.",
                           "type": "insufficient_quota", "code": "insufficient_quota"}}
        self.assertIn("out of credit", self.text(self.oa, 429, quota))
        rate = {"error": {"message": "Rate limit reached for requests", "type": "requests", "code": "rate_limit_exceeded"}}
        self.assertIn("rate-limiting", self.text(self.oa, 429, rate))
        missing = {"error": {"message": "The model `gpt-test` does not exist", "type": "invalid_request_error",
                             "code": "model_not_found"}}
        self.assertIn("does not know the model 'gpt-test'", self.text(self.oa, 404, missing))
        self.assertIn("PARLEY_OPENAI_MODELS", self.text(self.oa, 404, missing))
        self.assertIn("had a problem answering (HTTP 502)", self.text(self.oa, 502, f"<html>Bad gateway {OPENAI_KEY}</html>"))
        self.assertEqual(self.text(self.oa, 400, "<html>nope</html>"), "OpenAI refused the request (HTTP 400).")

    def test_a_refused_request_shows_the_cleaned_message(self):
        body = {"error": {"message": "Invalid value for 'stop' near sk-live-abcdef123456 and Bearer xyz.abc, "
                                     + "and more " * 40, "type": "invalid_request_error"}}
        out = self.text(self.oa, 400, body)
        self.assertTrue(out.startswith("OpenAI refused the request (HTTP 400): Invalid value for 'stop' near [key] "
                                       "and [key]"), out)
        self.assertNotIn("sk-live", out)
        self.assertLessEqual(len(out.split(": ", 1)[1]), providers.DETAIL_CHARS)
        self.assertEqual(providers.error_kind(json.dumps(body)), "invalid_request_error")

    def test_gemini_errors(self):
        bad_key = [{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                              "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}]
        self.assertIn("refused the API key", self.text(self.gm, 400, bad_key))
        # Gemini says "quota" for its rate limits: that is not an empty account
        rate = {"error": {"code": 429, "message": "Quota exceeded for metric: generate_content_free_tier_requests",
                          "status": "RESOURCE_EXHAUSTED"}}
        self.assertIn("Google Gemini is rate-limiting", self.text(self.gm, 429, rate))

    def test_anthropic_errors(self):
        def err(kind, message="x", **extra):
            return {"type": "error", "error": {"type": kind, "message": message, **extra}}
        self.assertIn("out of credit", self.text(self.an, 402, err("billing_error")))
        self.assertIn("out of credit", self.text(self.an, 400, err("invalid_request_error",
                                                                   "Your credit balance is too low to access the API.")))
        spend = err("rate_limit_error", details={"error_code": "enforced_spend_limit_reached"})
        self.assertIn("spending limit", self.text(self.an, 429, spend))
        self.assertIn("rate-limiting", self.text(self.an, 429, err("rate_limit_error")))
        self.assertIn("overloaded", self.text(self.an, 529, err("overloaded_error")))
        self.assertIn("refused the API key", self.text(self.an, 401, err("authentication_error", "invalid x-api-key")))
        self.assertIn("refused access to 'claude-opus-5-5'", self.text(self.an, 403, err("permission_error")))
        self.assertIn("does not know the model", self.text(self.an, 404, err("not_found_error", "model: claude-x")))
        self.assertIn("did not answer in time", self.text(self.an, 504, err("timeout_error")))
        self.assertIn("had a problem answering", self.text(self.an, 500, err("api_error")))
        self.assertIn("ANTHROPIC_API_KEY", self.text(self.an, 401, err("authentication_error")))


# ---- against a fake provider ------------------------------------------------------------------------

class FakeProvider:
    """OpenAI-compatible chat completions (POST /oa/v1/chat/completions) and Anthropic's Messages
    API (POST /an/v1/messages) on loopback, as far as Parley uses them. Streams start with
    thinking (reasoning_content; a thinking block), which must never reach a reply."""

    def __init__(self):
        self.requests = []          # (api, headers, body)
        self.reply = REPLY
        self.decide = "none"        # the answer to a decision pass
        self.errors = []            # (status, body) answered in order before anything works
        self.reject = {}            # field -> message: a 400 to every request carrying the field
        self.stop = None            # e.g. "refusal", "length", "max_tokens": stop so, without text
        self.mid_error = False      # Anthropic: an overloaded error event after two words
        self.word_delay = 0.0
        self.app = web.Application()
        self.app.router.add_post("/oa/v1/chat/completions", self.openai)
        self.app.router.add_post("/an/v1/messages", self.anthropic)
        self.runner = None

    async def start(self) -> str:
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        return f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def close(self):
        if self.runner is not None:
            await self.runner.cleanup()

    def bodies(self, api=None):
        return [b for a, _, b in self.requests if api is None or a == api]

    def _refuse(self, body):
        if self.errors:
            status, err = self.errors.pop(0)
            if isinstance(err, str):
                return web.Response(status=status, text=err, content_type="text/html")
            return web.json_response(err, status=status)
        for field, message in self.reject.items():
            if field in body:
                return web.json_response({"error": {"message": message, "type": "invalid_request_error",
                                                    "param": field, "code": "unsupported_parameter"}}, status=400)
        return None

    def _text(self, body):
        if self.stop:
            return ""
        last = body["messages"][-1]["content"]
        if isinstance(last, list):
            last = "".join(b.get("text", "") for b in last)
        return self.decide if act.DECIDE_MARK in last else self.reply

    @staticmethod
    async def _send(resp, data, event=None):
        await resp.write(((f"event: {event}\n" if event else "") + f"data: {json.dumps(data)}\n\n").encode())

    async def openai(self, request):
        body = await request.json()
        self.requests.append(("openai", dict(request.headers), body))
        refused = self._refuse(body)
        if refused is not None:
            return refused
        text, finish = self._text(body), self.stop or "stop"
        if not body.get("stream"):
            return web.json_response({"object": "chat.completion", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text, "reasoning_content": THOUGHT},
                 "finish_reason": finish}]})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        try:
            await self._send(resp, {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": THOUGHT}}]})
            for word in text.split(" ") if text else []:
                await self._send(resp, {"choices": [{"index": 0, "delta": {"content": word + " "}}]})
                await asyncio.sleep(self.word_delay)
            await self._send(resp, {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            await resp.write(b"data: [DONE]\n\n")
        except ConnectionResetError:
            pass
        return resp

    async def anthropic(self, request):
        body = await request.json()
        self.requests.append(("anthropic", dict(request.headers), body))
        refused = self._refuse(body)
        if refused is not None:
            return refused
        text, stop = self._text(body), self.stop or "end_turn"
        if not body.get("stream"):
            content = [{"type": "thinking", "thinking": "", "signature": "c2ln"}]
            content += [{"type": "text", "text": text}] if text else []
            return web.json_response({"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                                      "content": content, "stop_reason": stop})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)

        async def send(data):
            await self._send(resp, data, data["type"])
        try:
            await send({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                                                             "content": [], "model": body["model"], "stop_reason": None}})
            await send({"type": "content_block_start", "index": 0,
                        "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            await send({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": THOUGHT}})
            await send({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "c2ln"}})
            await send({"type": "content_block_stop", "index": 0})
            await send({"type": "ping"})
            if text:
                await send({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})
                for n, word in enumerate(text.split(" ")):
                    await send({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": word + " "}})
                    if self.mid_error and n == 1:
                        await send({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
                        return resp
                    await asyncio.sleep(self.word_delay)
                await send({"type": "content_block_stop", "index": 1})
            await send({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}})
            await send({"type": "message_stop"})
        except ConnectionResetError:
            pass
        return resp


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Client(unittest.IsolatedAsyncioTestCase):
    """llm.HostedLLM against the fake provider."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.provider = FakeProvider()
        self.url = await self.provider.start()
        self.settings = Settings.load(env={}, data_dir=self.tmp.name, **hosted_options(self.url))
        self.client = HostedLLM(providers.Hosted(self.settings), self.settings)

    async def asyncTearDown(self):
        await self.client.close()
        await self.provider.close()
        self.tmp.cleanup()

    async def collect(self, model, messages=MESSAGES, **kw):
        return "".join([d async for d in self.client.stream(messages, model=model, **kw)])

    async def test_openai_stream(self):
        text = await self.collect("openai:gpt-test", max_tokens=200, stop=["\nSam:"])
        self.assertEqual(text.strip(), REPLY)
        self.assertNotIn("SECRET", text)
        (api, headers, body), = self.provider.requests
        self.assertEqual((body["model"], body["stream"], body["max_completion_tokens"]), ("gpt-test", True, 1024))
        self.assertEqual((body["stop"], body["temperature"]), (["\nSam:"], self.settings.llm_temperature))
        for field in LLAMA_ONLY + ("max_tokens",):
            self.assertNotIn(field, body)
        self.assertEqual(headers["Authorization"], f"Bearer {OPENAI_KEY}")

    async def test_anthropic_stream(self):
        text = await self.collect("anthropic:claude-opus-5-5", temperature=0.2)
        self.assertEqual(text.strip(), REPLY)
        self.assertNotIn("SECRET", text)
        (api, headers, body), = self.provider.requests
        for field in ("temperature", "top_p", "top_k"):         # sampling is refused on this API version
            self.assertNotIn(field, body)
        self.assertEqual((headers["x-api-key"], headers["anthropic-beta"]), (ANTHROPIC_KEY, providers.FALLBACK_BETA))
        self.assertEqual(body["system"][0]["text"], "You are Wren.")

    async def test_complete_ignores_grammar(self):
        self.provider.decide = "wave"
        decide = MESSAGES + [{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": act.DECIDE_MARK + " wave"}]
        self.assertEqual(await self.client.complete(decide, max_tokens=16, model="openai:gpt-test",
                                                    grammar='root ::= "wave" | "none"', temperature=0), "wave")
        self.assertEqual(await self.client.complete(decide, max_tokens=16, model="anthropic:claude-haiku-5-5"), "wave")
        oa, an = self.provider.bodies()
        self.assertNotIn("grammar", oa)
        self.assertEqual((oa["stream"], oa["temperature"], oa["max_completion_tokens"]), (False, 0, 1024))
        self.assertEqual((an["stream"], an["max_tokens"]), (False, 1024))

    async def test_errors_are_clear_texts(self):
        cases = [
            (401, {"error": {"message": f"Incorrect API key provided: {OPENAI_KEY}", "code": "invalid_api_key"}},
             "OpenAI refused the API key (HTTP 401)"),
            (429, {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}, "out of credit"),
            (429, {"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}}, "rate-limiting"),
            (404, {"error": {"message": "The model does not exist", "code": "model_not_found"}}, "does not know the model"),
            (503, "<html>upstream down</html>", "had a problem answering (HTTP 503)"),
        ]
        for status, body, expected in cases:
            self.provider.errors = [(status, body)]
            with self.assertRaises(LLMError) as cm:
                await self.collect("openai:gpt-test")
            self.assertIn(expected, str(cm.exception))
            self.assertNotIn(OPENAI_KEY, str(cm.exception))
        self.assertEqual(self.client.quirks, {})

    async def test_a_refused_optional_field_is_left_out_once_that_works(self):
        self.provider.reject = {"temperature": "Unsupported value: 'temperature' does not support 0.7 with this model."}
        self.assertEqual((await self.collect("openai:gpt-test")).strip(), REPLY)
        first, second = self.provider.bodies()
        self.assertIn("temperature", first)
        self.assertNotIn("temperature", second)
        self.assertNotIn("stop", second)
        self.assertEqual(self.client.quirks, {"openai:gpt-test": {"plain": True}})
        await self.collect("openai:gpt-test")                   # remembered: one request, plain
        self.assertEqual(len(self.provider.requests), 3)
        self.assertNotIn("temperature", self.provider.bodies()[-1])
        await self.collect("openai:gpt-other")                  # another model is asked with it first
        self.assertIn("temperature", self.provider.bodies()[3])
        self.assertEqual(len(self.provider.requests), 5)

    async def test_a_retry_that_fails_too_is_not_remembered(self):
        bad = {"error": {"message": "Bad thing", "type": "invalid_request_error"}}
        self.provider.errors = [(400, bad), (400, bad)]
        with self.assertRaises(LLMError) as cm:
            await self.collect("anthropic:claude-haiku-5-5")
        self.assertEqual(str(cm.exception), "Anthropic refused the request (HTTP 400): Bad thing")
        self.assertEqual(len(self.provider.requests), 2)
        self.assertIn("output_config", self.provider.bodies()[0])
        self.assertNotIn("output_config", self.provider.bodies()[1])
        self.assertEqual(self.client.quirks, {})

    async def test_the_token_field_follows_the_error(self):
        self.provider.reject = {"max_tokens": "Unsupported parameter: 'max_tokens' is not supported with this model. "
                                              "Use 'max_completion_tokens' instead."}
        self.assertEqual((await self.collect("custom:local-test")).strip(), REPLY)
        second = self.provider.bodies()[-1]
        self.assertEqual(second["max_completion_tokens"], 1024)
        self.assertNotIn("max_tokens", second)
        self.assertEqual(self.client.quirks["custom:local-test"], {"plain": True, "tokens": "max_completion_tokens"})

    async def test_an_error_inside_the_stream(self):
        self.provider.mid_error = True
        got = []
        with self.assertRaises(LLMError) as cm:
            async for delta in self.client.stream(MESSAGES, model="anthropic:claude-opus-5-5"):
                got.append(delta)
        self.assertEqual("".join(got), "Hello from ")
        self.assertIn("Anthropic is overloaded", str(cm.exception))

    async def test_endings_without_text(self):
        self.provider.stop = "refusal"
        with self.assertRaises(LLMError) as cm:
            await self.collect("anthropic:claude-opus-5-5")
        self.assertIn("declined to answer", str(cm.exception))
        self.provider.stop = "length"
        with self.assertRaises(LLMError) as cm:
            await self.client.complete(MESSAGES, model="openai:gpt-test")
        self.assertIn("PARLEY_HOSTED_MAX_TOKENS", str(cm.exception))

    async def test_unlisted_and_unreachable(self):
        with self.assertRaises(LLMError) as cm:
            await self.collect("openai:gpt-nope")
        self.assertIn("not in the OpenAI list", str(cm.exception))
        self.assertEqual(self.provider.requests, [])
        s = Settings.load(env={}, data_dir=self.tmp.name, hosted_models=True, openai_api_key=OPENAI_KEY, openai_models="gpt-test",
                          openai_url=f"http://127.0.0.1:{free_port()}/v1")
        client = HostedLLM(providers.Hosted(s), s)
        try:
            with self.assertRaises(LLMError) as cm:
                await client.complete(MESSAGES, model="openai:gpt-test")
            self.assertEqual(str(cm.exception), "OpenAI is not reachable (no connection to 127.0.0.1).")
        finally:
            await client.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Brain(HoldMixin, Base):
    """The brain with the fake local LLM plus hosted models at the fake provider."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.provider = FakeProvider()
        self.provider_url = await self.provider.start()

    async def asyncTearDown(self):
        await super().asyncTearDown()
        await self.provider.close()

    async def start_brain(self, **options):
        options.setdefault("hosted_models", True)       # the switch is tested in test_features.py
        await super().start_brain(**options)

    async def start(self, **options):
        await self.start_brain(**{"llm": "fake", "fake_load": 0.2, **hosted_options(self.provider_url), **options})
        await self.loaded()
        p = self.app[PARLEY]
        self.loads = []
        original = p.llm.load_model

        async def load_model(mid, on_progress):
            self.loads.append(mid)
            await original(mid, on_progress)
        p.llm.load_model = load_model
        return p

    async def select(self, ws, model):
        await ws.send_json({"type": "model.select", "model": model})
        return await self.models_until(ws, "loaded", model)

    async def get(self, path):
        async with self.http.get(self.base + path) as r:
            self.assertEqual(r.status, 200)
            return await r.text()

    async def test_hosted_models_join_the_list_additively(self):
        await self.start()
        ws, models = await self.connect()
        self.assertEqual(set(models) - {"_t"}, {"type", "current", "status", "progress", "error", "default", "selected", "items", "hold"})
        local = [i for i in models["items"] if not i.get("hosted")]
        self.assertEqual([i["id"] for i in local], ["fake-small", "fake-large", "fake-broken"])
        self.assertTrue(all(set(i) == {"id", "size_gb", "status"} for i in local))
        hosted = [i for i in models["items"] if i.get("hosted")]
        self.assertEqual(hosted[0], {"id": "openai:gpt-test", "size_gb": None, "status": "loaded", "hosted": True,
                                     "provider": "openai"})
        self.assertEqual([(i["id"], i["provider"]) for i in hosted],
                         [("openai:gpt-test", "openai"), ("openai:gpt-other", "openai"),
                          ("anthropic:claude-opus-5-5", "anthropic"), ("anthropic:claude-haiku-5-5", "anthropic"),
                          ("custom:local-test", "custom")])
        rest = json.loads(await self.get("/api/models"))
        self.assertEqual(rest["items"], models["items"])
        await ws.close()

    async def test_without_providers_nothing_changes(self):
        await self.start_brain(llm="fake", fake_load=0.2)
        await self.loaded()
        ws, models = await self.connect()
        self.assertTrue(all(set(i) == {"id", "size_gb", "status"} for i in models["items"]))
        info = json.loads(await self.get("/api/info"))
        self.assertEqual([h["models"] for h in info["hosted"]], [[]] * 7)
        self.assertEqual({h["provider"]: h["key"] for h in info["hosted"]},
                         {"openai": False, "anthropic": False, "gemini": False, "moonshot": False, "openrouter": False,
                          "ollama": None, "custom": None})
        await ws.send_json({"type": "model.select", "model": "openai:gpt-4.1-mini"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "not_found")
        self.assertIn("OpenAI has no API key: set OPENAI_API_KEY", err["text"])
        await ws.close()

    async def test_a_hosted_model_loads_nothing_and_answers_replies(self):
        p = await self.start()
        ws, _ = await self.connect()
        await self.session(ws)
        local_requests = len(p.llm.requests)
        done, seen = await self.select(ws, "openai:gpt-test")
        self.assertFalse([m for m in seen if m["type"] == "models" and m["status"] == "loading"])
        self.assertEqual((self.loads, p.llm.loaded, p.llm.unloads), ([], "fake-small", []))
        self.assertEqual({i["id"]: i["status"] for i in done["items"]}["fake-small"], "loaded")    # still in memory
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertEqual(" ".join(c["text"].strip() for c in r["chunks"]), REPLY)
        self.assertEqual(len(p.llm.requests), local_requests)
        body = self.provider.bodies("openai")[-1]
        self.assertEqual((body["model"], body["messages"][0]["role"]), ("gpt-test", "system"))   # native system role
        self.assertIn("\nSam:", body["stop"])
        for field in LLAMA_ONLY + ("max_tokens",):
            self.assertNotIn(field, body)
        # back to the local model, which is still loaded: nothing loads
        done, seen = await self.select(ws, "fake-small")
        self.assertEqual(self.loads, [])
        await ws.send_json({"type": "say", "text": "hi again"})
        await self.reply(ws)
        self.assertEqual(p.llm.requests[-1]["model"], "fake-small")
        await ws.close()

    async def test_anthropic_replies_and_the_decision_pass(self):
        await self.start()
        ws, _ = await self.connect()
        await self.select(ws, "anthropic:claude-opus-5-5")
        await self.session(ws)
        await ws.send_json({"type": "actions.declare", "actions": [{"name": "sit_down", "description": "Sit down."}]})
        await self.until(ws, lambda m: m["type"] == "actions")
        self.provider.decide = "sit_down"
        await ws.send_json({"type": "say", "text": "Please sit down."})
        action, frames = await self.until(ws, lambda m: m["type"] == "action")
        self.assertEqual(action["name"], "sit_down")
        reply, decision = self.provider.bodies("anthropic")
        self.assertEqual((reply["stream"], decision["stream"]), (True, False))
        self.assertTrue(reply["system"][0]["text"])              # a native system block
        self.assertEqual(reply["messages"][0]["role"], "user")
        for body in (reply, decision):
            for field in ("temperature", "top_p", "grammar", "dry_multiplier"):
                self.assertNotIn(field, body)
        text = "".join(m["text"] for m in frames if m["type"] == "reply.chunk")
        self.assertNotIn("SECRET", text)
        await ws.close()

    async def test_provider_errors_reach_the_turn(self):
        await self.start()
        ws, _ = await self.connect()
        await self.select(ws, "openai:gpt-test")
        await self.session(ws)
        self.provider.errors = [(401, {"error": {"message": f"Incorrect API key provided: {OPENAI_KEY}",
                                                 "type": "invalid_request_error", "code": "invalid_api_key"}})]
        await ws.send_json({"type": "say", "text": "hi"})
        err, frames = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "llm_error")
        self.assertIn("OpenAI refused the API key", err["text"])
        self.assertNotIn(OPENAI_KEY, json.dumps(frames))
        await ws.close()

    async def test_keys_never_leave_the_brain(self):
        await self.start()
        ws, models = await self.connect()
        info = await self.get("/api/info")
        listed = json.loads(info)["hosted"]
        self.assertEqual({h["provider"]: h["key"] for h in listed}["anthropic"], True)
        for text in (info, await self.get("/api/models"), await self.get("/api/gpu"), json.dumps(models),
                     json.dumps(self.lists), repr(self.app[PARLEY].settings)):
            for key in (OPENAI_KEY, ANTHROPIC_KEY):
                self.assertNotIn(key, text)
        await ws.close()

    async def test_unknown_hosted_ids(self):
        await self.start()
        ws, _ = await self.connect()
        for model, text in (("openai:gpt-nope", "not in the OpenAI list"),
                            ("gemini:gemini-2.5-flash", "Google Gemini has no API key")):
            await ws.send_json({"type": "model.select", "model": model})
            err, _ = await self.until(ws, lambda m: m["type"] == "error")
            self.assertEqual((err["code"], err["ref"]), ("not_found", "model.select"))
            self.assertIn(text, err["text"])
        await ws.send_json({"type": "model.select", "model": "no-such-model"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertIn("openai:gpt-test", err["text"])           # Known: lists the hosted ids too
        await ws.close()

    async def test_a_gpu_hold_leaves_a_hosted_model_answering(self):
        p = await self.start()
        ws, _ = await self.connect()
        await self.select(ws, "openai:gpt-test")
        await self.session(ws)
        body = await self.hold(by="trainer", reason=REASON)
        self.assertEqual(body["unloaded"], "fake-small")
        self.assertEqual((p.llm.loaded, p.llm.unloads), (None, ["fake-small"]))      # the GPU is free
        held = await self.held_frame(ws)
        self.assertEqual((held["current"], held["status"]), ("openai:gpt-test", "loaded"))
        status = {i["id"]: i["status"] for i in held["items"]}
        self.assertEqual((status["anthropic:claude-opus-5-5"], status["custom:local-test"]), ("loaded", "unloaded"))
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertEqual(" ".join(c["text"].strip() for c in r["chunks"]), REPLY)
        # local models and a custom endpoint on this machine wait; other hosted models can be picked
        for model, text in (("fake-large", "Local models can't be switched now"),
                            ("custom:local-test", "runs on this machine's GPU")):
            await ws.send_json({"type": "model.select", "model": model})
            err, _ = await self.until(ws, lambda m: m["type"] == "error")
            self.assertEqual(err["code"], "model_unavailable")
            self.assertIn(text, err["text"])
            self.assertIn(REASON, err["text"])
        await self.select(ws, "anthropic:claude-haiku-5-5")
        # After the hold the local model goes back into memory beside the hosted one, as before
        released = await self.release()
        self.assertEqual(released, {"held": False, "reloading": "fake-small"})
        await self.until(ws, lambda m: m["type"] == "models" and m["hold"] is None
                         and {i["id"]: i["status"] for i in m["items"]}["fake-small"] == "loaded")
        self.assertEqual((self.loads, p.llm.loaded), (["fake-small"], "fake-small"))
        self.assertEqual((p.models.current, p.models.status), ("anthropic:claude-haiku-5-5", "loaded"))
        await ws.close()

    async def test_a_hold_pauses_an_endpoint_on_this_machine(self):
        p = await self.start()
        ws, _ = await self.connect()
        await self.select(ws, "custom:local-test")
        await self.session(ws)
        body = await self.hold(by="trainer", reason=REASON)
        self.assertEqual(body["unloaded"], "custom:local-test")
        await ws.send_json({"type": "say", "text": "hi"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "model_unavailable")
        await self.release()
        self.assertEqual((p.models.current, p.models.status), ("custom:local-test", "loaded"))
        self.assertEqual(self.loads, [])
        await ws.close()

    async def test_a_hosted_default_needs_no_load(self):
        p = await self.start(llm_model="anthropic:claude-haiku-5-5")
        ws, models = await self.connect()
        self.assertEqual((models["current"], models["status"], models["default"]),
                         ("anthropic:claude-haiku-5-5", "loaded", "anthropic:claude-haiku-5-5"))
        await self.session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        await self.reply(ws)
        self.assertEqual(self.provider.bodies("anthropic")[-1]["model"], "claude-haiku-5-5")
        self.assertEqual(self.loads, [])
        await ws.close()

    async def test_a_character_with_a_hosted_model_loads_nothing(self):
        p = await self.start()
        ws, _ = await self.connect()
        wren = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "character.update", "id": wren, "fields": {"model": "openai:gpt-test"}})
        got, _ = await self.until(ws, lambda m: m["type"] == "character")
        self.assertEqual(got["character"]["model"], "openai:gpt-test")
        await self.session(ws)
        before = len(self.provider.requests)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertEqual(r["end"]["type"], "reply.end")
        sent = self.provider.requests[before:]
        self.assertTrue(sent and sent[0][2]["model"] == "gpt-test")
        self.assertEqual(self.loads, [])                     # the local model stays as it was
        self.assertEqual(p.models.current, p.models.chosen())
        self.assertFalse(p.models.is_hosted(p.models.current))
        await ws.close()

    async def test_per_request_models(self):
        """What per-character models build on: a request names its model, and ensure_loaded
        gets a local model ready beside a hosted `current` without changing it."""
        p = await self.start()
        ws, _ = await self.connect()
        await self.select(ws, "openai:gpt-test")
        backends = p.hub.llm
        self.assertIs(backends.backend("anthropic:claude-haiku-5-5"), p.hosted)
        self.assertIs(backends.backend("fake-large"), p.llm)
        text = await backends.complete(MESSAGES, model="anthropic:claude-haiku-5-5")
        self.assertEqual(text, REPLY)
        self.assertEqual(await p.models.ensure_loaded("anthropic:claude-opus-5-5"), "anthropic:claude-opus-5-5")
        self.assertEqual(await p.models.ensure_loaded("fake-large"), "fake-large")
        self.assertEqual(self.loads, ["fake-large"])
        self.assertEqual((p.models.current, p.models.status), ("openai:gpt-test", "loaded"))
        frame, _ = await self.until(ws, lambda m: m["type"] == "models"
                                    and {i["id"]: i["status"] for i in m["items"]}["fake-large"] == "loaded")
        self.assertEqual(frame["current"], "openai:gpt-test")
        self.assertEqual(await p.models.ensure_loaded("fake-large"), "fake-large")     # already there
        self.assertEqual(self.loads, ["fake-large"])
        with self.assertRaises(Exception) as cm:
            await p.models.ensure_loaded("fake-broken")
        self.assertIn("never can", str(cm.exception))
        with self.assertRaises(Exception) as cm:
            await p.models.ensure_loaded("openai:gpt-nope")
        self.assertEqual(getattr(cm.exception, "code", None), "not_found")
        self.assertEqual(p.models.current, "openai:gpt-test")
        await ws.close()


if __name__ == "__main__":
    unittest.main()
