"""LLM backends: an OpenAI-compatible streaming client (llama.cpp, Ollama, KoboldCpp, remote
endpoints) and the fake one. `make_llm(settings)` picks one from PARLEY_LLM.

Streaming is POST {base}/chat/completions with "stream": true, read as server-sent events.
Cancelling the task that iterates `stream()` closes the HTTP response, and llama.cpp stops
generating when its client goes away.

Model switching (docs/ARCHITECTURE.md, Models) works against a llama.cpp router: a llama-server
started without -m, with --models-dir. Its management endpoints sit at the server root, not
under /v1 (checked on build b13151, 2026-12-10):

    GET  /models          {"data": [{"id", "path", "status": {"value", "args", "failed"?, "exit_code"?}}]}
                          ids are the file names without ".gguf"; ?reload=1 rescans the folder
    POST /models/load     {"model": id}
    POST /models/unload   {"model": id}   (asynchronous: the model leaves a moment later)
    GET  /models/sse     {"model", "event": "model_status", "data": {"status", "progress"?: {"value"}}}
                          (sends nothing until something changes)

An endpoint whose /models entries carry no `status` object serves one fixed model.

Short background requests (the action decision pass, the rolling summary) use `complete`: one
non-streaming completion. Its optional `grammar` (GBNF) is a llama.cpp extra; an endpoint that
refuses it with HTTP 400 or 422 is asked again without it, and from then on never gets one.

Hosted models ("<provider>:<model>" ids, providers.py) go through `HostedLLM`, and `Backends`
sends each request to the backend its model id names: what turns and the summary call.
"""
from __future__ import annotations

import asyncio
import json
import time

import aiohttp

from . import log, providers
from .fakellm import FakeLLM
from .sse import LLMError, SSEParser, openai_delta

__all__ = ["LLMError", "OpenAIClient", "FakeLLM", "HostedLLM", "Backends", "make_llm"]

LOAD_POLL = 0.5             # seconds between status checks while a model loads
LOAD_START_GRACE = 15.0     # seconds a load may take to show up as "loading" once requested
UNLOAD_WAIT = 60.0          # seconds to wait for unloaded models to leave before loading anyway
ROUTER_STATES = {"loaded": "loaded", "sleeping": "loaded", "loading": "loading", "downloading": "loading"}


def _flag(args, name) -> int | None:
    """A whole number from llama-server's command line, as the router lists it."""
    try:
        value = int(args[args.index(name) + 1])
        return value if value > 0 else None
    except (AttributeError, TypeError, ValueError, IndexError):
        return None


class OpenAIClient:
    name = "openai"

    def __init__(self, base_url: str, model: str = "", api_key: str = "", max_tokens: int = 200,
                 sampling: dict | None = None, read_timeout: float = 120.0):
        """`sampling`: fields added to every request (temperature, top_p, min_p, dry_*, ...)."""
        self.base = base_url.rstrip("/")
        self.root = self.base[:-3] if self.base.endswith("/v1") else self.base     # router endpoints
        self.model = model or "default"
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.sampling = dict(sampling or {"temperature": 0.7})
        self.read_timeout = read_timeout
        self.grammar_ok: bool | None = None     # None: not tried yet; False: the endpoint refuses `grammar`
        self.session: aiohttp.ClientSession | None = None

    async def start(self):
        if self.session is None:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=self.read_timeout))

    async def close(self):
        if self.session is not None:
            await self.session.close()
            self.session = None

    def _headers(self):
        headers = {"Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def check(self) -> dict:
        """Whether the endpoint answers GET {base}/models (llama.cpp: 503 while loading)."""
        await self.start()
        try:
            async with self.session.get(f"{self.base}/models", headers=self._headers(),
                                        timeout=aiohttp.ClientTimeout(total=2)) as resp:
                if resp.status == 200:
                    try:
                        data = await resp.json(content_type=None)
                        models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
                    except (ValueError, AttributeError, aiohttp.ContentTypeError):
                        models = []
                    return {"reachable": True, "detail": "ok", "models": models}
                if resp.status == 503:
                    return {"reachable": False, "detail": "loading the model (503)"}
                return {"reachable": False, "detail": f"HTTP {resp.status}"}
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            return {"reachable": False, "detail": _describe(e)}

    # ---- models (a llama.cpp router) -------------------------------------------------------

    async def _get_json(self, path: str, timeout: float = 5.0):
        await self.start()
        try:
            async with self.session.get(f"{self.root}{path}", headers=self._headers(),
                                        timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
                if resp.status != 200:
                    return resp.status, None
                try:
                    return 200, await resp.json(content_type=None)
                except ValueError:
                    return 200, None
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise LLMError(f"LLM at {self.root}: {_describe(e)}") from None

    async def _post(self, path: str, body: dict, timeout: float | None = 30.0) -> dict:
        await self.start()
        try:
            async with self.session.post(f"{self.root}{path}", json=body, headers=self._headers(),
                                         timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=5,
                                                                       sock_read=timeout)) as resp:
                text = await resp.text()
                try:
                    data = json.loads(text) if text else {}
                except ValueError:
                    data = {}
                if resp.status != 200 or (isinstance(data, dict) and data.get("success") is False):
                    err = data.get("error") if isinstance(data, dict) else None
                    detail = err.get("message") if isinstance(err, dict) else (err or " ".join(text[:200].split()))
                    raise LLMError(f"The LLM answered HTTP {resp.status} to {path}: {detail}")
                return data if isinstance(data, dict) else {}
        except LLMError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise LLMError(f"LLM at {self.root}: {_describe(e)}") from None

    async def list_models(self, rescan: bool = False) -> list[dict] | None:
        """The router's models as [{id, status, path, exit_code}], or None for an endpoint that
        serves one fixed model. Raises LLMError when it does not answer."""
        status, data = await self._get_json("/models?reload=1" if rescan else "/models")
        if status == 503:                   # a single-model llama-server still loading its model
            raise LLMError("the LLM is still loading its model (HTTP 503)")
        if status != 200 or not isinstance(data, dict) or not isinstance(data.get("data"), list):
            return None
        entries = [m for m in data["data"] if isinstance(m, dict) and isinstance(m.get("id"), str)]
        if not entries or not all(isinstance(m.get("status"), dict) for m in entries):
            return None
        out = []
        for m in entries:
            st = m["status"]
            value = ROUTER_STATES.get(str(st.get("value")), "unloaded")
            if value == "unloaded" and st.get("failed"):
                value = "failed"
            out.append({"id": m["id"], "status": value, "path": m.get("path") if isinstance(m.get("path"), str) else None,
                        "exit_code": st.get("exit_code"), "context": _flag(st.get("args"), "--ctx-size")})
        return out

    async def unload_model(self, model_id: str):
        await self._post("/models/unload", {"model": model_id})

    async def _unload_others(self, listed: list[dict], keep: str | None = None) -> tuple[list[str], list[dict]]:
        """Unload every model in `listed` that is loaded or loading, except `keep`, and wait
        (up to UNLOAD_WAIT) until they have left. Returns their ids and the last list seen."""
        leaving = []
        for m in listed:
            if m["id"] != keep and m["status"] in ("loaded", "loading"):
                try:
                    await self.unload_model(m["id"])
                except LLMError:
                    pass                    # the router may still evict it on its own
                leaving.append(m["id"])
        # The unload is asynchronous: with --models-max 1 the router refuses a new load
        # ("model limit reached, try again later") until the old model's process has exited,
        # and the GPU memory is only free by then.
        deadline = time.monotonic() + UNLOAD_WAIT
        while leaving and time.monotonic() < deadline:
            listed = await self.list_models() or []
            if not any(m["id"] in leaving and m["status"] in ("loaded", "loading") for m in listed):
                break
            await asyncio.sleep(LOAD_POLL)
        return leaving, listed

    async def unload_models(self) -> list[str]:
        """Unload every model on the router and return once they have left (a GPU hold).
        Returns their ids. Raises LLMError if the router does not answer, or a model is still
        there after UNLOAD_WAIT. An endpoint with one fixed model has nothing to unload."""
        listed = await self.list_models()
        if listed is None:
            return []
        leaving, listed = await self._unload_others(listed)
        still = [m["id"] for m in listed if m["id"] in leaving and m["status"] in ("loaded", "loading")]
        if still:
            raise LLMError(f"'{still[0]}' was still loaded {UNLOAD_WAIT:g} s after the unload request.")
        return leaving

    async def load_model(self, model_id: str, on_progress):
        """Load `model_id` on the router: unload the others, ask for the load, then follow the
        status (polled) and the progress (from /models/sse, when it sends any) until it is
        loaded. Raises LLMError if it fails. The caller sets the time limit."""
        listed = await self.list_models() or []
        target = next((m for m in listed if m["id"] == model_id), None)
        _, listed = await self._unload_others(listed, keep=model_id)
        target = next((m for m in listed if m["id"] == model_id), target)
        if target is not None and target["status"] == "loaded":
            return
        loop = asyncio.get_running_loop()
        progress = loop.create_task(self._follow_progress(model_id, on_progress))
        seen_loading = target is not None and target["status"] == "loading"
        request = None if seen_loading else loop.create_task(self._request_load(model_id))
        answered = time.monotonic() if request is None else None    # when the load request returned
        try:
            while True:
                if request is not None and request.done() and answered is None:
                    request.result()        # raises LLMError if the router refused
                    answered = time.monotonic()
                listed = await self.list_models()
                m = next((x for x in listed or [] if x["id"] == model_id), None)
                if m is None:
                    raise LLMError(f"The LLM no longer lists '{model_id}'.")
                waited = time.monotonic() - answered if answered is not None else 0.0
                if m["status"] == "loaded":
                    return
                if m["status"] == "loading":
                    seen_loading = True
                elif m["status"] == "failed" and (seen_loading or waited > 1.0):
                    code = m.get("exit_code")
                    raise LLMError(f"llama.cpp could not load '{model_id}'"
                                   + (f" (exit code {code})" if code is not None else "")
                                   + ". See: docker compose logs llm")
                elif m["status"] == "unloaded" and (seen_loading or waited > LOAD_START_GRACE):
                    raise LLMError(f"llama.cpp stopped loading '{model_id}'. See: docker compose logs llm")
                await asyncio.sleep(LOAD_POLL)
        finally:
            tasks = {t for t in (progress, request) if t is not None}
            for task in tasks:
                task.cancel()
            await asyncio.wait(tasks)
            if request is not None and not request.cancelled():
                request.exception()         # retrieved: never logged as unhandled

    async def _request_load(self, model_id: str):
        """POST /models/load, retried while the router says its model limit is reached (an
        unload still finishing). The caller's time limit bounds the retries."""
        while True:
            try:
                return await self._post("/models/load", {"model": model_id}, timeout=None)
            except LLMError as e:
                if "limit" not in str(e).lower():
                    raise
                await asyncio.sleep(LOAD_POLL)

    async def _follow_progress(self, model_id: str, on_progress):
        """Progress events for `model_id` from GET /models/sse, until cancelled. Best effort."""
        try:
            async with self.session.get(f"{self.root}/models/sse", headers=self._headers(),
                                        timeout=aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=None)) as resp:
                if resp.status != 200:
                    return
                parser = SSEParser()
                async for piece in resp.content.iter_any():
                    for _event, data in parser.feed(piece):
                        value = _progress_value(data, model_id)
                        if value is not None:
                            on_progress(value)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError):
            return

    # ---- replies ---------------------------------------------------------------------------

    async def stream(self, messages, max_tokens=None, stop=None, model=None, **sampling):
        """Yield the reply's text deltas. `model` overrides the client's model for this request,
        and `sampling` its sampling fields. Reasoning deltas ("reasoning_content") are ignored:
        Parley runs its models without thinking. Raises LLMError for anything that is not a
        clean stream."""
        await self.start()
        body = {
            "model": model or self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens or self.max_tokens,
            **self.sampling,
            **sampling,
        }
        if stop:
            body["stop"] = stop
        url = f"{self.base}/chat/completions"
        try:
            async with self.session.post(url, json=body, headers=self._headers()) as resp:
                if resp.status != 200:
                    detail = (await resp.text())[:300]
                    try:
                        err = json.loads(detail).get("error")
                        detail = err.get("message", detail) if isinstance(err, dict) else (err or detail)
                    except (ValueError, AttributeError):
                        pass
                    raise LLMError(f"The LLM answered HTTP {resp.status}: {detail}")
                if "json" in resp.headers.get("Content-Type", ""):
                    # A server that ignored "stream": the whole answer at once
                    data = await resp.json(content_type=None)
                    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    if text:
                        yield text
                    return
                parser = SSEParser()
                async for piece in resp.content.iter_any():
                    for _event, data in parser.feed(piece):
                        text, done = openai_delta(data)
                        if text:
                            yield text
                        if done:
                            return
                for _event, data in parser.finish():
                    text, done = openai_delta(data)
                    if text:
                        yield text
        except LLMError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise LLMError(f"LLM at {self.base}: {_describe(e)}") from None


    async def complete(self, messages, max_tokens=None, model=None, grammar: str | None = None,
                       timeout: float | None = None, **sampling) -> str:
        """One non-streaming chat completion; returns its text. `grammar`: a GBNF grammar that
        constrains the answer (llama.cpp). An endpoint that refuses it (HTTP 400 or 422) is asked
        again without it, and when that works it never gets one again. `timeout` bounds the
        whole request. Raises LLMError."""
        await self.start()
        body = {"model": model or self.model, "messages": messages, "stream": False,
                "max_tokens": max_tokens or self.max_tokens, **self.sampling, **sampling}
        if grammar and self.grammar_ok is not False:
            try:
                text = await self._complete(dict(body, grammar=grammar), timeout)
                self.grammar_ok = True
                return text
            except _Refused as e:
                refused = e
            try:
                text = await self._complete(body, timeout)
            except _Refused as e:
                raise LLMError(str(e)) from None
            self.grammar_ok = False
            log(f"[llm] the endpoint refused a grammar ({refused}); short answers are checked as plain text from now on")
            return text
        try:
            return await self._complete(body, timeout)
        except _Refused as e:
            raise LLMError(str(e)) from None

    async def _complete(self, body: dict, timeout: float | None) -> str:
        url = f"{self.base}/chat/completions"
        to = aiohttp.ClientTimeout(total=timeout, sock_connect=5, sock_read=timeout or self.read_timeout)
        try:
            async with self.session.post(url, json=body, headers=self._headers(), timeout=to) as resp:
                if resp.status != 200:
                    detail = (await resp.text())[:300]
                    try:
                        err = json.loads(detail).get("error")
                        detail = err.get("message", detail) if isinstance(err, dict) else (err or detail)
                    except (ValueError, AttributeError):
                        pass
                    detail = " ".join(str(detail).split())
                    if resp.status in (400, 422):
                        raise _Refused(f"The LLM answered HTTP {resp.status}: {detail}")
                    raise LLMError(f"The LLM answered HTTP {resp.status}: {detail}")
                if "event-stream" in resp.headers.get("Content-Type", ""):
                    # A server that streams anyway: gather the deltas
                    parser, parts = SSEParser(), []
                    async for piece in resp.content.iter_any():
                        for _event, data in parser.feed(piece):
                            text, _done = openai_delta(data)
                            parts.append(text)
                    for _event, data in parser.finish():
                        parts.append(openai_delta(data)[0])
                    return "".join(parts)
                try:
                    data = await resp.json(content_type=None)
                except ValueError:
                    raise LLMError("The LLM sent something that is not JSON.") from None
        except (LLMError, _Refused):
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise LLMError(f"LLM at {self.base}: {_describe(e)}") from None
        if isinstance(data, dict) and data.get("error"):
            err = data["error"]
            raise LLMError(f"The LLM reported an error: {err.get('message') if isinstance(err, dict) else err}")
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message")
        text = message.get("content") if isinstance(message, dict) else choices[0].get("text")
        return text if isinstance(text, str) else ""


class _Refused(Exception):
    """HTTP 400 or 422 from a completion request: the endpoint refused something in the body."""


def _progress_value(data: str, model_id: str) -> float | None:
    """The 0..1 progress in one /models/sse event about `model_id`, or None."""
    try:
        obj = json.loads(data)
    except ValueError:
        return None
    if not isinstance(obj, dict) or obj.get("model") != model_id:
        return None
    inner = obj.get("data") if isinstance(obj.get("data"), dict) else obj
    progress = inner.get("progress")
    value = progress.get("value") if isinstance(progress, dict) else progress
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return value / 100 if value > 1 else value


def _describe(e: BaseException) -> str:
    if isinstance(e, aiohttp.ClientConnectorError):
        return "not reachable (connection refused or no route)"
    if isinstance(e, asyncio.TimeoutError):
        return "timed out"
    return str(e) or type(e).__name__


HOSTED_CONNECT = 10.0           # seconds to connect to a hosted provider


class HostedLLM:
    """The hosted providers (providers.py): OpenAI-compatible chat completions and Anthropic's
    Messages API. Nothing loads; every request names its model. Requests carry no llama.cpp
    extras, and `grammar` is never sent: the decision pass's answer then counts only if it is
    exactly an available name. Errors become LLMError texts that never hold the key or a raw body."""
    name = "hosted"

    def __init__(self, registry: "providers.Hosted", settings):
        self.registry = registry
        self.max_tokens = settings.hosted_max_tokens
        self.temperature = settings.llm_temperature
        self.top_p = settings.llm_top_p
        self.read_timeout = settings.llm_timeout
        self.quirks: dict[str, dict] = {}   # model id -> {"plain": True, "tokens": field} learnt from a 400
        self.session: aiohttp.ClientSession | None = None

    def serves(self, model) -> bool:
        return self.registry.prefixed(model)

    async def start(self):
        if self.session is None:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=HOSTED_CONNECT, sock_read=self.read_timeout))

    async def close(self):
        if self.session is not None:
            await self.session.close()
            self.session = None

    def _entry(self, model) -> "providers.Entry":
        entry = self.registry.find(model)
        if entry is None:
            raise LLMError(self.registry.why_not(model))
        return entry

    def _request(self, entry, messages, max_tokens, stop, sampling, stream: bool, retry: dict | None):
        learnt = dict(self.quirks.get(entry.id) or {}, **(retry or {}))
        temperature = sampling.get("temperature", self.temperature)
        return providers.build_request(
            entry, messages, max_tokens=max(int(max_tokens or 0), self.max_tokens), stop=stop,
            temperature=None if entry.provider.api == "anthropic" else temperature,
            top_p=None if entry.provider.api == "anthropic" else sampling.get("top_p", self.top_p),
            stream=stream, plain=bool(learnt.get("plain")), tokens_field=learnt.get("tokens"))

    async def _post(self, entry, messages, max_tokens, stop, sampling, stream: bool, timeout: float | None):
        """POST the request and return the 200 response (the caller closes it). A 400 or 422 to
        a request with optional fields is asked once more without them (providers.refusal_hint);
        when that works, the model gets plain requests from then on. Raises LLMError."""
        await self.start()
        to = aiohttp.ClientTimeout(total=timeout, sock_connect=HOSTED_CONNECT, sock_read=timeout or self.read_timeout)
        retry = None
        while True:
            req = self._request(entry, messages, max_tokens, stop, sampling, stream, retry)
            try:
                resp = await self.session.post(req.url, json=req.body, headers=req.headers, timeout=to)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
                raise LLMError(providers.transport_text(entry, isinstance(e, asyncio.TimeoutError))) from None
            if resp.status == 200:
                if retry is not None:
                    self.quirks[entry.id] = dict(self.quirks.get(entry.id) or {}, **retry)
                    log(f"[llm] {entry.id} refused an optional field (temperature, stop, effort, ...); "
                        "it gets plain requests from now on")
                return resp
            try:
                body = (await resp.text())[:20000]
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError, UnicodeDecodeError):
                body = ""
            finally:
                resp.release()
            if resp.status in (400, 422) and retry is None and req.optional:
                retry = providers.refusal_hint(entry, resp.status, body)
                continue
            kind = providers.error_kind(body)
            log(f"[llm] {entry.id}: HTTP {resp.status}{f' ({kind})' if kind else ''}")
            raise LLMError(providers.error_text(entry, resp.status, body))

    async def stream(self, messages, max_tokens=None, stop=None, model=None, **sampling):
        """Yield the reply's text deltas (only text: thinking and reasoning are dropped)."""
        entry = self._entry(model)
        cap = max(int(max_tokens or 0), self.max_tokens)
        resp = await self._post(entry, messages, max_tokens, stop, sampling, True, None)
        finished = False
        try:
            got, stopped = False, None
            if "json" in resp.headers.get("Content-Type", ""):
                # A server that ignored "stream": the whole answer at once
                try:
                    data = await resp.json(content_type=None)
                except ValueError:
                    raise LLMError(f"{entry.provider.label} sent something that is not JSON.") from None
                text, stopped = providers.answer_text(entry, data)
                if text:
                    yield text
                providers.check_ending(entry, bool(text), stopped, cap)
                finished = True
                return
            parser = SSEParser()
            done = False
            async for piece in resp.content.iter_any():
                for event, data in parser.feed(piece):
                    text, why, done = providers.stream_event(entry, event, data)
                    stopped = why or stopped
                    if text:
                        got = True
                        yield text
                    if done:
                        break
                if done:
                    break
            if not done:
                for event, data in parser.finish():
                    text, why, _ = providers.stream_event(entry, event, data)
                    stopped = why or stopped
                    if text:
                        got = True
                        yield text
            if got and stopped in ("refusal", "content_filter"):
                log(f"[llm] {entry.id} stopped mid-reply ({stopped})")
            providers.check_ending(entry, got, stopped, cap)
            finished = True
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise LLMError(providers.transport_text(entry, isinstance(e, asyncio.TimeoutError))) from None
        finally:
            if finished:
                resp.release()
            else:
                resp.close()                # cut off: the provider stops generating

    async def complete(self, messages, max_tokens=None, model=None, grammar=None, timeout=None, **sampling) -> str:
        """One non-streaming completion. `grammar` is ignored: hosted providers don't take GBNF."""
        entry = self._entry(model)
        resp = await self._post(entry, messages, max_tokens, None, sampling, False, timeout)
        try:
            if "event-stream" in resp.headers.get("Content-Type", ""):
                parser, parts, stopped = SSEParser(), [], None     # a server that streams anyway
                async for piece in resp.content.iter_any():
                    for event, data in parser.feed(piece):
                        text, why, _ = providers.stream_event(entry, event, data)
                        parts.append(text)
                        stopped = why or stopped
                text = "".join(parts)
            else:
                try:
                    data = await resp.json(content_type=None)
                except ValueError:
                    raise LLMError(f"{entry.provider.label} sent something that is not JSON.") from None
                text, stopped = providers.answer_text(entry, data)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise LLMError(providers.transport_text(entry, isinstance(e, asyncio.TimeoutError))) from None
        finally:
            resp.release()
        providers.check_ending(entry, bool(text.strip()), stopped, max(int(max_tokens or 0), self.max_tokens))
        return text


class Backends:
    """Sends each request to the backend its model id names: HostedLLM for "<provider>:<model>",
    the local LLM (OpenAIClient or FakeLLM) for everything else. Turns and the summary use this."""

    def __init__(self, local, hosted: HostedLLM | None = None):
        self.local = local
        self.hosted = hosted
        self.name = local.name

    def backend(self, model):
        return self.hosted if self.hosted is not None and self.hosted.serves(model) else self.local

    def stream(self, messages, max_tokens=None, stop=None, model=None, **sampling):
        return self.backend(model).stream(messages, max_tokens=max_tokens, stop=stop, model=model, **sampling)

    async def complete(self, messages, max_tokens=None, model=None, grammar=None, timeout=None, **sampling) -> str:
        return await self.backend(model).complete(messages, max_tokens=max_tokens, model=model, grammar=grammar,
                                                  timeout=timeout, **sampling)


def make_llm(settings):
    if settings.llm == "fake":
        return FakeLLM(settings.fake_delay, settings.fake_load)
    return OpenAIClient(settings.llm_url, settings.llm_model, settings.llm_key,
                        settings.llm_max_tokens, settings.llm_sampling, settings.llm_timeout)
