"""Parley brain: HTTP + WebSocket server (Parley protocol v2, docs/PROTOCOL.md).

    ws://127.0.0.1:8770/ws                  the protocol (JSON text frames, binary mic frames)
    GET  /                                  the studio page (chat test)
    GET  /api/info                          version, and whether the LLM and the voice service answer; the
                                            hosted providers (key yes / no, listed models; never a key)
    GET  /api/characters                    list
    POST /api/characters                    import a card: JSON body, PNG body, or multipart "file"
    GET  /api/characters/{id}               the full card
    GET  /api/characters/{id}/export        the card as a file (Character Card JSON) that POST /api/characters
                                            and other card tools import
    DELETE /api/characters/{id}             delete it, with its chats
    GET  /api/library                       the default characters to add from: [{id, name, voice, temperament,
                                            description, first_mes, added}]
    POST /api/library/{id}                  make a character from one of them
    GET  /api/scenarios                     list: [{id, name, created}]
    POST /api/scenarios                     create one: a JSON body of its fields (as scenario.create's)
    GET  /api/scenarios/{id}                the scenario (as the `scenario` frame carries it)
    PATCH /api/scenarios/{id}               a partial update of its fields (as scenario.update's)
    DELETE /api/scenarios/{id}              delete it; its chats go on without one
    GET  /api/chats?character={id}          list (newest first)
    GET  /api/chats/{id}/messages           a chat's messages
    GET  /api/chats/{id}/prompt             inspector: the prompt the next reply would get, the summary,
                                            flags, contexts and actions
    GET  /api/chats/{id}/summary            the chat's rolling summary (read only)
    PATCH /api/characters/{id}              {"parley": {voice, fx, rate, pitch, volume, ...}}: merged into
                                            the card's extensions.parley (null removes a key)
    GET  /api/voices                        the voice service's voices (its /voices) and effects, as JSON
    GET  /api/models                        the models and which one is current (as the `models` frame)
    POST /api/models/select                 {"model": id}: switch the server-wide model (as `model.select`)
    GET  /api/gpu                           whether the GPU is lent out (a GPU hold), to whom, until when
    POST /api/gpu/hold                      {"by", "reason", "ttl"}: unload the LLM and keep it unloaded
                                            (a lease; calling it again renews it)
    POST /api/gpu/release                   end the hold; the model it unloaded loads again
    GET  /api/settings                      every setting, its value (never a key's) and where it comes from
    POST /api/settings                      {"set": {NAME: value}, "unset": [NAME]}: change settings over
                                            .env; the services that use them start again (overrides.py)
    GET  /audio/{id}.wav                    a generated chunk WAV (audio/wav, Range supported), kept PARLEY_KEEP_HOURS
    *    /voice/<path>                      the voice service (PARLEY_VOICE_URL), passed on as it is: its
                                            Voice Studio page at /voice/ and its whole API (/voice/tts,
                                            /voice/api/studio/...)

Speech input (P2) arrives on the WebSocket: mic.start, binary PCM frames, mic.stop (listen.py).

Requests a hostile web page could make are refused, as in the voice service: the API only answers on
IP addresses, localhost and PARLEY_ALLOWED_HOSTS (no DNS rebinding), and a request that
carries an Origin from another site is refused for writes and for the WebSocket, unless
PARLEY_ALLOWED_ORIGINS names that site. Plain
clients such as native apps send no Origin and are not affected. PARLEY_TOKEN adds a
bearer token (Authorization header or ?token=) for /api, /ws, /audio and /voice.
"""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import posixpath
import re
import signal
import sqlite3
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import quote, urlsplit

import aiohttp
from aiohttp import web

from . import PROTOCOL, SERVER_NAME, VERSION, library, log, overrides
from .actions import ActionError, parse_actions
from .cards import CardError, blank_card, card_file_name, card_model, card_view, copy_card, edit_card, export_card, load_card
from .chatstate import Flags, StateError
from .chunker import display_text, strip_labels
from .config import PROFILES, Settings, features, read_app, retired_in
from .listen import MAX_FRAME, MAX_RATE, MIN_RATE, MODES, Ears, MicOptions, language_code, make_stt
from .llm import Backends, HostedLLM, make_llm
from .models import ModelError, ModelManager, hold_ttl
from .prompt import join_names, macros
from .scenarios import blank_scenario, brief, copy_scenario, edit_scenario, scenario_data, scenario_view
from .seed import seed_if_empty, seed_scenarios
from .speech import AudioStore, VoiceError, patch_parley_extension
from .store import Store
from .turns import AUDIO_CAPABILITY, EVENT_ROUTES, MAX_SPEAK, PLAYBACK_STATES, PRIORITIES, Hub, ProtocolError
from .voice import CoquiVoice

INDEX_HTML = Path(__file__).resolve().parent.parent / "web" / "index.html"
MAX_UPLOAD = 20 * 1024 * 1024           # a card PNG
MAX_WS_FRAME = 16 * 1024 * 1024         # transport limit; larger frames close the socket (1009)
MAX_JSON_FRAME = 256 * 1024             # larger JSON messages get an error reply
WS_RECEIVE_TIMEOUT = 30.0               # clients ping every 10 s (docs/PROTOCOL.md)
MAX_SAY = 4000
SWEEP_EVERY = 600.0                     # seconds between sweeps of old chats and WAVs (PARLEY_KEEP_HOURS)
HISTORY_DEFAULT, HISTORY_MAX = 50, 200  # messages in one `history` frame
MAX_TASKS = 8                           # tts / voices.list requests one connection may have running
STT_WAIT = 15.0                         # seconds mic.start waits for the VAD right after startup
MODEL_ERROR_STATUS = {"bad_request": 400, "not_found": 404, "models_unsupported": 409, "model_unavailable": 503}

PARLEY = web.AppKey("parley", object)


def is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _loopback(address: str | None) -> bool:
    if address == "localhost":
        return True
    try:
        return ipaddress.ip_address((address or "").strip("[]")).is_loopback
    except ValueError:
        return False


def json_error(status: int, text: str, code: str | None = None) -> web.Response:
    body = {"error": text} if code is None else {"error": text, "code": code}
    return web.json_response(body, status=status, headers={"Cache-Control": "no-store"})


def _int(value, what: str) -> int:
    if isinstance(value, bool):
        raise ProtocolError("bad_request", f"'{what}' must be a whole number.")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ProtocolError("bad_request", f"'{what}' must be a whole number.") from None


def _text(msg: dict, name: str, max_len: int, required: bool = False, default: str = "") -> str:
    value = msg.get(name, default)
    if value is None:
        value = default
    if not isinstance(value, str):
        raise ProtocolError("bad_request", f"'{name}' must be a string.")
    value = value.strip()
    if required and not value:
        raise ProtocolError("bad_request", f"'{name}' is required.")
    if len(value) > max_len:
        raise ProtocolError("bad_request", f"'{name}' is longer than {max_len} characters.")
    return value


class Parley:
    """Everything the handlers share."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store.open(settings.db_path)     # a damaged file is set aside, not used
        self.seeded = seed_if_empty(self.store, settings.default_voice)
        seed_scenarios(self.store)
        self.llm = make_llm(settings)                   # the local LLM (llama.cpp router, other endpoint, fake)
        self.models = ModelManager(self.llm, settings)
        self.models.listeners.append(self.broadcast_models)
        self.hosted = HostedLLM(self.models.hosted, settings)   # "<provider>:<model>" ids (providers.py)
        self.audio = AudioStore(settings.audio_dir)
        # The voice service (voice lists, the /voice/ pass-through). Replies are spoken only with
        # PARLEY_TTS on as well (Hub.speaks).
        self.voice = CoquiVoice(settings.voice_url, self.audio, settings.voice_timeout) if settings.voice_url else None
        self.hub = Hub(settings, self.store, Backends(self.llm, self.hosted), self.voice, self.models)
        self.stt, self.stt_off = make_stt(settings)     # the speech backend, or None and why
        self.janitor: asyncio.Task | None = None
        self.connections: set[Connection] = set()       # said hello: they get `lists` updates
        self.sockets: set[web.WebSocketResponse] = set()
        self.http: aiohttp.ClientSession | None = None
        self.allowed_hosts = {h.strip().lower() for h in settings.allowed_hosts.split(",") if h.strip()}
        self.allowed_origins = frozenset(settings.origin_list())
        self.settings_hosts = {h.strip().lower() for h in settings.settings_hosts.split(",") if h.strip()}
        self.restart = None         # serve() sets it: start the brain again, to read its settings afresh

    async def startup(self, _app):
        await self.llm.start()
        await self.hosted.start()
        await self.models.start()
        self.http = aiohttp.ClientSession()
        if self.voice is not None:
            await self.voice.start()
        if self.stt is not None:
            await self.stt.start()
        await self.sweep()
        self.janitor = asyncio.get_running_loop().create_task(self._sweep_often())

    def sweep_audio(self) -> int:
        """Delete generated WAVs older than PARLEY_KEEP_HOURS (0: none)."""
        hours = self.settings.keep_hours
        if hours <= 0:
            return 0
        try:
            removed = self.audio.cleanup(hours * 3600)
        except OSError as e:
            log(f"[audio] could not clean {self.audio.folder}: {e}")
            return 0
        if removed:
            log(f"[audio] removed {removed} WAV file(s) older than {hours:g} h")
        return removed

    async def sweep_chats(self) -> int:
        """Delete the chats nobody has touched for PARLEY_KEEP_HOURS (0: none), except open ones,
        and tell the clients (lists)."""
        hours = self.settings.keep_hours
        if hours <= 0:
            return 0
        stale = [i for i in self.store.stale_chats(time.time() - hours * 3600) if i not in self.hub.runtimes]
        if not stale:
            return 0
        removed = self.store.delete_chats(stale)
        log(f"[chats] deleted {removed} chat(s) not used for {hours:g} h")
        await self.broadcast_lists()
        return removed

    async def sweep(self):
        self.sweep_audio()
        try:
            await self.sweep_chats()
        except sqlite3.Error as e:
            log(f"[chats] could not delete old chats: {e}")

    async def _sweep_often(self):
        while True:
            await asyncio.sleep(SWEEP_EVERY)
            await self.sweep()

    async def shutdown(self, _app):
        for ws in list(self.sockets):
            await ws.close(code=aiohttp.WSCloseCode.GOING_AWAY, message=b"server shutting down")

    async def cleanup(self, _app):
        if self.janitor is not None:
            self.janitor.cancel()
        await self.hub.close()
        await self.models.close()
        await self.llm.close()
        await self.hosted.close()
        if self.voice is not None:
            await self.voice.close()
        if self.stt is not None:
            await self.stt.close()
        if self.http is not None:
            await self.http.close()
        self.store.close()

    def stt_status(self) -> dict:
        if self.stt is None:
            return {"backend": self.settings.stt, "model": None, "state": "off", "detail": self.stt_off}
        return self.stt.status()

    def lists(self) -> dict:
        return {
            "characters": [{"id": c["id"], "name": c["name"], "tags": c["tags"]}
                           for c in self.store.list_characters()],
            "scenarios": [{"id": s["id"], "name": s["name"]} for s in self.store.list_scenarios()],
            "chats": [{"id": c["id"], "character_id": c["character_id"], "title": c["title"],
                       "updated": c["updated"], "messages": c["messages"]}
                      for c in self.store.list_chats(limit=50)],
        }

    async def broadcast(self, msg: dict):
        """To every client that said hello (whatever chat it has open, if any)."""
        for conn in list(self.connections):
            await conn.send(msg)

    async def broadcast_lists(self):
        await self.broadcast({"type": "lists", **self.lists()})

    async def broadcast_models(self, snapshot: dict):
        await self.broadcast({"type": "models", **snapshot})

    async def select_model(self, wanted) -> bool:
        """`model.select`: True if a load started (replies everywhere were interrupted first),
        False if that model is already loaded or loading. Raises ModelError."""
        if not await self.models.check_select(wanted):
            await self.models.keep_choice(wanted)
            return False
        stopped = await self.hub.interrupt_all()
        if stopped:
            log(f"[models] interrupted {stopped} repl{'y' if stopped == 1 else 'ies'} to switch models")
        await self.models.begin(wanted)
        return True

    async def hold_gpu(self, by: str, reason: str | None, ttl: float) -> dict:
        """POST /api/gpu/hold: as ModelManager.hold. Replies in progress are interrupted before
        the model goes, as for a model switch; a stream cut off by the unload would only end
        in an llm_error."""
        async def interrupt():
            stopped = await self.hub.interrupt_all()
            if stopped:
                log(f"[models] interrupted {stopped} repl{'y' if stopped == 1 else 'ies'} for the GPU hold")
        return await self.models.hold(by, reason, ttl, before_unload=interrupt)

    def history(self, chat: dict, before_id: int | None = None, limit: int = HISTORY_DEFAULT) -> dict:
        """A `history` frame: up to `limit` messages before `before_id`, oldest first, as display
        text (emotion tags, markup and speaker labels removed from the character's lines)."""
        messages, more = self.store.page_messages(chat["id"], before_id, limit)
        character = self.store.get_character(chat["character_id"])
        char, out = (character or {}).get("name") or "", []
        for m in messages:
            text, heard = macros(m["text"], char, self.settings.user_name), None
            if m["role"] in ("char", "narration"):
                names = [n for n in (m["sender"], (character or {}).get("name") if m["role"] == "char" else None) if n]
                text = display_text(strip_labels(m["text"], names), names)
                if m["heard_text"] is not None and m["heard_text"].strip() != m["text"].strip():
                    heard = display_text(strip_labels(m["heard_text"], names), names)
            out.append({"id": m["id"], "role": m["role"], "sender": m["sender"], "text": text,
                        "heard_text": heard, "created": m["created"]})
        return {"type": "history", "chat_id": chat["id"], "messages": out, "more": more}

    async def voices_frame(self) -> dict:
        """A `voices` frame: the voice service's voices and effects; empty lists and `error` when it is unavailable."""
        msg = {"type": "voices", "voices": [], "effects": [], "default": self.settings.default_voice or None}
        if self.voice is None:
            return dict(msg, error="Speech is off (PARLEY_VOICE_URL is empty).")
        try:
            names, effects = await asyncio.gather(self.voice.voices(), self.voice.effects())
        except VoiceError as e:
            return dict(msg, error=str(e))
        return dict(msg, voices=names, effects=effects)

    async def character_edited(self, character: dict, lists: bool):
        """Every client gets the full `character` (and `lists`, if names or tags changed)."""
        self.hub.character_changed(character)
        await self.broadcast({"type": "character", "character": card_view(character)})
        if lists:
            await self.broadcast_lists()

    async def delete_character(self, character: dict):
        """Deletes a character with its chats (REST DELETE and `character.delete`). Its open chats
        end first (`session.ended`); then every client gets `character.deleted` and `lists`."""
        await self.hub.end_character(character["id"], f"{character['name']} was deleted")
        self.store.delete_character(character["id"])
        log(f"[characters] deleted '{character['name']}' (id {character['id']}) and its chats")
        await self.broadcast({"type": "character.deleted", "id": character["id"], "name": character["name"]})
        await self.broadcast_lists()

    # ---- scenarios (WebSocket scenario.* and REST /api/scenarios) -------------------------------

    def scenario(self, value, what="id") -> dict:
        """A scenario view by id; ProtocolError not_found or bad_request."""
        view = scenario_view(self.store.get_scenario(_int(value, what)))
        if view is None:
            raise ProtocolError("not_found", f"There is no scenario {value}.")
        return view

    async def create_scenario(self, fields, copy_from=None) -> dict:
        """A new scenario, blank or a copy, with `fields` on top. Every client gets `scenario` and
        `lists`. Raises ProtocolError."""
        if fields is None:
            fields = {}
        base = copy_scenario(self.scenario(copy_from, "copy_from")) if copy_from is not None else blank_scenario()
        try:
            view, _ = edit_scenario(base, fields)
        except ValueError as e:
            raise ProtocolError("bad_request", str(e)) from None
        row = self.store.add_scenario(view["name"], scenario_data(view))
        view = scenario_view(row)
        log(f"[scenarios] created '{view['name']}' (id {view['id']}{', a copy' if copy_from is not None else ''})")
        await self.scenario_edited(view)
        return view

    async def update_scenario(self, scenario_id, fields) -> dict:
        """A partial update. Every client gets `scenario` and `lists`; open chats with it use it
        from their next turn. Raises ProtocolError."""
        view = self.scenario(scenario_id)
        try:
            view, changed = edit_scenario(view, fields)
        except ValueError as e:
            raise ProtocolError("bad_request", str(e)) from None
        if changed:
            view = scenario_view(self.store.update_scenario(view["id"], view["name"], scenario_data(view)))
            log(f"[scenarios] '{view['name']}' (id {view['id']}) edited: {', '.join(sorted(changed))}")
        await self.scenario_edited(view)
        return view

    async def scenario_edited(self, view: dict):
        await self.broadcast({"type": "scenario", "scenario": view})
        await self.broadcast_lists()

    async def delete_scenario(self, view: dict):
        """Deletes a scenario. Its chats, open or not, go on without one; every client gets
        `scenario.deleted` and `lists`."""
        self.store.delete_scenario(view["id"])
        self.hub.scenario_deleted(view["id"])
        log(f"[scenarios] deleted '{view['name']}' (id {view['id']})")
        await self.broadcast({"type": "scenario.deleted", "id": view["id"], "name": view["name"]})
        await self.broadcast_lists()

    async def check_voice(self) -> dict:
        out = {"url": self.settings.voice_url, "reachable": False, "default_voice": self.settings.default_voice}
        if not self.settings.voice_url:
            out["detail"] = "speech is off (PARLEY_VOICE_URL is empty)"
            return out
        url = f"{self.settings.voice_url}/api/info"
        try:
            async with self.http.get(url, timeout=aiohttp.ClientTimeout(total=1.5)) as resp:
                if resp.status != 200:
                    out["detail"] = f"HTTP {resp.status}"
                    return out
                data = await resp.json(content_type=None)
                out.update(reachable=True, detail="ok")
                if isinstance(data, dict):
                    out["info"] = {k: data[k] for k in ("model", "device", "language", "loaded", "busy", "trainer") if k in data}
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
            out["detail"] = ("not reachable" if isinstance(e, aiohttp.ClientConnectorError)
                             else "timed out" if isinstance(e, asyncio.TimeoutError) else str(e) or type(e).__name__)
        return out


# ---- middleware ----------------------------------------------------------------------

# What a page on an allowed site may ask for (PARLEY_ALLOWED_ORIGINS), as its browser wants to hear it.
SITE_METHODS = "GET, HEAD, POST, PUT, PATCH, DELETE"
SITE_HEADERS = "Authorization, Content-Type, Range"


def allowed_site(request) -> str | None:
    """The Origin of a request that a page on an allowed site makes, else None."""
    origin = request.headers.get("Origin", "")
    return origin if origin.lower() in request.app[PARLEY].allowed_origins else None


def closed_to_sites(path: str) -> bool:
    """What stays shut to other sites, also allowed ones: the settings (keys, and where they are sent),
    lending out the GPU, and the Voice Studio's API, which holds recordings of people."""
    if path.startswith("/voice/"):      # read it as voice_proxy does, or /voice/x/../api would get by
        return posixpath.normpath("/" + path[len("/voice/"):]).strip("/").split("/")[0] == "api"
    return path.startswith(("/api/settings", "/api/gpu/"))


async def tell_browser(request, response):
    """Lets a page on an allowed site read the answer, errors too. A signal, because streamed answers have
    sent their headers before guard() sees them."""
    if not request.app[PARLEY].allowed_origins:
        return
    response.headers["Vary"] = "Origin"
    origin = allowed_site(request)
    if origin:
        response.headers["Access-Control-Allow-Origin"] = origin


@web.middleware
async def guard(request: web.Request, handler):
    p: Parley = request.app[PARLEY]
    path = request.path
    api = path.startswith("/api/")
    voice = path == "/voice" or path.startswith("/voice/")
    protected = api or voice or path == "/ws" or path.startswith("/audio/")
    host = (urlsplit("//" + request.host).hostname or "").lower()
    if not (is_ip(host) or host == "localhost" or host in p.allowed_hosts):
        return json_error(403, f"'{host}' is not an address this server knows itself by. Use its IP "
                               f"address, or start it with PARLEY_ALLOWED_HOSTS={host}")
    origin = request.headers.get("Origin")
    if origin and urlsplit(origin).netloc.lower() != request.host.lower():
        if allowed_site(request):
            if closed_to_sites(path):
                return json_error(403, "Pages on other sites can't use this part of Parley")
            # the browser asks first, and without the token
            if request.method == "OPTIONS" and "Access-Control-Request-Method" in request.headers:
                return web.Response(status=204, headers={"Access-Control-Allow-Methods": SITE_METHODS,
                                                         "Access-Control-Allow-Headers": SITE_HEADERS,
                                                         "Access-Control-Max-Age": "600"})
        elif request.method not in ("GET", "HEAD") or path == "/ws":
            return json_error(403, "Cross-site request refused")
    token = p.settings.token
    if token and protected:
        supplied = request.query.get("token", "")
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            return json_error(401, "This server needs a token (PARLEY_TOKEN): send 'Authorization: Bearer ...' "
                                   "or add ?token=... to the address")
    try:
        return await handler(request)
    except web.HTTPException as e:
        if api or voice or path.startswith("/audio/"):
            if e.status >= 400:
                return json_error(e.status, e.reason)
        raise
    except CardError as e:
        return json_error(400, str(e))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return json_error(500, f"{type(e).__name__}: {e}")


# ---- the voice service, passed on ------------------------------------------------------
# /voice/<path> goes to PARLEY_VOICE_URL/<path>, so the studio can show the voice service's own page
# (record, import, compile and train voices, try them) and its API from this one address, behind this
# server's checks (host, origin, token). Everything from here looks local to the voice service, which is
# why no route there may trust local callers.

VOICE_PROXY_MAX_BODY = 512 * 1024 * 1024        # the voice service takes recordings up to 400 MB
VOICE_PROXY_REQUEST_HEADERS = ("Content-Type", "Accept", "Range")
VOICE_PROXY_RESPONSE_HEADERS = ("Content-Type", "Content-Length", "Cache-Control", "Content-Disposition",
                                "Content-Range", "Accept-Ranges", "ETag", "Last-Modified",
                                "X-Source-Text", "X-Spoken-Text")
VOICE_PROXY_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=3, sock_read=600)


async def voice_proxy(request):
    p: Parley = request.app[PARLEY]
    base = p.settings.voice_url
    if not base:
        return json_error(404, "There is no voice service (PARLEY_VOICE_URL is empty)", code="no_voice")
    if request.path == "/voice":          # the page's relative addresses need the slash
        raise web.HTTPFound("/voice/" + (f"?{request.query_string}" if request.query_string else ""))
    tail = request.match_info.get("tail", "")
    path = posixpath.normpath("/" + tail)
    if tail.endswith("/") and path != "/":
        path += "/"
    headers = {k: request.headers[k] for k in VOICE_PROXY_REQUEST_HEADERS if k in request.headers}
    data = None
    if request.body_exists:
        length = request.content_length
        if length is None:
            return json_error(411, "Send the body with a Content-Length", code="bad_request")
        if length > VOICE_PROXY_MAX_BODY:
            return json_error(413, f"Uploads are limited to {VOICE_PROXY_MAX_BODY // (1024 * 1024)} MB",
                              code="too_large")
        headers["Content-Length"] = str(length)     # the voice service reads exactly that much
        data = request.content
    params = [(k, v) for k, v in request.query.items() if k != "token"]
    url = base + quote(path, safe="/-._~!$&'()*+,;=:@")
    out: web.StreamResponse | None = None
    try:
        async with p.http.request(request.method, url, params=params, headers=headers, data=data,
                                  allow_redirects=False, timeout=VOICE_PROXY_TIMEOUT) as r:
            out = web.StreamResponse(status=r.status, reason=r.reason)
            for name in VOICE_PROXY_RESPONSE_HEADERS:
                if name in r.headers:
                    out.headers[name] = r.headers[name]
            await out.prepare(request)
            if request.method != "HEAD":
                async for block in r.content.iter_chunked(64 * 1024):
                    await out.write(block)
            await out.write_eof()
            return out
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
        if out is not None and out.prepared:
            raise                               # mid-answer: all that can be done is to drop it
        if isinstance(e, asyncio.TimeoutError):
            return json_error(504, f"The voice service at {base} did not answer in time", code="voice_timeout")
        return json_error(502, f"The voice service at {base} is not reachable ({type(e).__name__})",
                          code="voice_unreachable")


# ---- REST ------------------------------------------------------------------------------

async def index(_request):
    if not INDEX_HTML.is_file():
        return json_error(404, "web/index.html is missing")
    return web.FileResponse(INDEX_HTML, headers={"Cache-Control": "no-cache"})


async def api_info(request):
    p: Parley = request.app[PARLEY]
    llm_state, voice_state = await asyncio.gather(p.llm.check(), p.check_voice())
    llm = {"backend": p.llm.name, **llm_state}
    if p.llm.name == "openai":
        llm.update(url=p.settings.llm_url, model=p.settings.llm_model or None)
    return web.json_response({
        "server": SERVER_NAME, "version": VERSION, "protocol": PROTOCOL, "user": p.settings.user_name,
        "llm": llm, "model": p.models.brief(), "voice": voice_state, "stt": p.stt_status(),
        "hosted": p.models.hosted.status(),     # per provider: key yes / no / not needed, its models; never a key
        "features": features(p.settings),       # the feature switches (example.env)
        "characters": p.store.count_characters(),
        "links": p.settings.link_list(),        # other pages of this installation (PARLEY_LINKS)
        "limits": {"max_sentences": p.settings.max_sentences, "max_tokens": p.settings.llm_max_tokens,
                   "context": p.settings.context_for(p.models.context_of(p.models.chosen()))},
    }, headers={"Cache-Control": "no-store"})


def _id(request, name="id") -> int:
    try:
        return int(request.match_info[name])
    except ValueError:
        raise web.HTTPNotFound(reason="not found") from None


async def characters_list(request):
    p: Parley = request.app[PARLEY]
    return web.json_response({"characters": p.store.list_characters()})


async def characters_create(request):
    p: Parley = request.app[PARLEY]
    if request.content_type.startswith("multipart/"):
        data = b""
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file" or getattr(part, "filename", None):
                data = await part.read(decode=False)
                break
        if not data:
            return json_error(400, "Send the card file in a form field named 'file'")
    else:
        data = await request.read()
    card, source = load_card(bytes(data))
    character = p.store.add_character(card, source)
    log(f"[characters] imported '{character['name']}' from {source} (id {character['id']})")
    await p.broadcast_lists()
    return web.json_response(character, status=201)


async def library_list(request):
    p: Parley = request.app[PARLEY]
    return web.json_response({"characters": library.entries(c["name"] for c in p.store.list_characters())})


async def library_add(request):
    """Makes a character from a card of the library (a second one if it is there already)."""
    p: Parley = request.app[PARLEY]
    card = library.card(request.match_info["id"])
    if card is None:
        return json_error(404, "The library has no such character")
    character = p.store.add_character(card, "library")
    log(f"[characters] added '{character['name']}' from the library (id {character['id']})")
    await p.broadcast_lists()
    return web.json_response(character, status=201)


async def characters_get(request):
    p: Parley = request.app[PARLEY]
    character = p.store.get_character(_id(request))
    if character is None:
        return json_error(404, "There is no such character")
    return web.json_response(character)


async def characters_export(request):
    p: Parley = request.app[PARLEY]
    character = p.store.get_character(_id(request))
    if character is None:
        return json_error(404, "There is no such character")
    name = card_file_name(character["name"])
    ascii_name = name.encode("ascii", "replace").decode("ascii").replace("?", "_")
    return web.Response(
        text=json.dumps(export_card(character["card"]), ensure_ascii=False, indent=2) + "\n",
        content_type="application/json",
        headers={"Cache-Control": "no-store",
                 "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"})


async def characters_patch(request):
    """{"parley": {...}} merges into the card's extensions.parley (the voice settings, max_sentences, and
    what moves the character's attitude, and the temperament)."""
    p: Parley = request.app[PARLEY]
    character_id = _id(request)
    character = p.store.get_character(character_id)
    if character is None:
        return json_error(404, "There is no such character")
    try:
        body = await request.json()
    except ValueError:
        return json_error(400, "Send a JSON object, e.g. {\"parley\": {\"voice\": \"clone: wren.wav\"}}")
    if not isinstance(body, dict) or set(body) - {"parley"} or "parley" not in body:
        return json_error(400, "Send {\"parley\": {voice, fx, rate, pitch, volume, language, max_sentences, wins_over, puts_off, attitude_start, temperament}}")
    try:
        card = patch_parley_extension(character["card"], body["parley"])
    except ValueError as e:
        return json_error(400, str(e))
    updated = p.store.update_character(character_id, card)
    await p.character_edited(updated, lists=False)
    ext = card["extensions"]["parley"]
    log(f"[characters] '{updated['name']}' (id {character_id}): voice settings now "
        f"{json.dumps({k: ext[k] for k in ext if k != 'max_sentences'}, ensure_ascii=False)}")
    return web.json_response(updated)


async def voices_list(request):
    p: Parley = request.app[PARLEY]
    if p.voice is None:
        return json_error(503, "Speech is off (PARLEY_VOICE_URL is empty)")
    try:
        names, effects = await asyncio.gather(p.voice.voices(), p.voice.effects())
    except VoiceError as e:
        return json_error(502, str(e))
    return web.json_response({"voices": names, "fx": effects, "default": p.settings.default_voice},
                             headers={"Cache-Control": "no-store"})


async def models_get(request):
    p: Parley = request.app[PARLEY]
    return web.json_response(p.models.snapshot(), headers={"Cache-Control": "no-store"})


async def models_select(request):
    """{"model": id}: as the `model.select` message. Answers the models state right after."""
    p: Parley = request.app[PARLEY]
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or "model" not in body:
        return json_error(400, "Send {\"model\": \"<id>\"}; GET /api/models lists the ids.", code="bad_request")
    try:
        await p.select_model(body["model"])
    except ModelError as e:
        return json_error(MODEL_ERROR_STATUS.get(e.code, 400), e.text, code=e.code)
    return web.json_response(p.models.snapshot(), headers={"Cache-Control": "no-store"})


async def gpu_get(request):
    p: Parley = request.app[PARLEY]
    return web.json_response(p.models.gpu(), headers={"Cache-Control": "no-store"})


async def gpu_hold(request):
    """{"by": short name, "reason"?: text for users, "ttl"?: seconds}: lend the GPU to another
    job (docs/ARCHITECTURE.md, Lending the GPU). Calling it again while held renews the lease."""
    p: Parley = request.app[PARLEY]
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return json_error(400, "Send {\"by\": \"<short name>\", \"reason\": \"<text for users>\", "
                               "\"ttl\": <seconds>}.", code="bad_request")
    try:
        by = _text(body, "by", 40, required=True)
        reason = _text(body, "reason", 300) if body.get("reason") is not None else None
        ttl = hold_ttl(body.get("ttl"))
    except ProtocolError as e:
        return json_error(400, e.text, code=e.code)
    except ValueError as e:
        return json_error(400, str(e), code="bad_request")
    try:
        state = await p.hold_gpu(by, reason, ttl)
    except ModelError as e:
        return json_error(MODEL_ERROR_STATUS.get(e.code, 400), e.text, code=e.code)
    return web.json_response(state, headers={"Cache-Control": "no-store"})


async def gpu_release(request):
    """Ends the hold, if any (the body is not needed); the model it unloaded loads again in the
    background. Answers at once."""
    p: Parley = request.app[PARLEY]
    return web.json_response(await p.models.release(), headers={"Cache-Control": "no-store"})


def settings_refusal(request) -> str | None:
    """Why this request may not see or change settings, or None. They hold keys and decide where those
    keys are sent, so the network page without a login (PARLEY_LAN) is not enough: it takes the token, or
    a browser on this machine. In the cluster nginx sets the Host name from the address that was opened,
    and PARLEY_SETTINGS_HOSTS names those only this machine reaches."""
    p: Parley = request.app[PARLEY]
    if p.settings.token:
        return None                         # guard() has checked it
    host = (urlsplit("//" + request.host).hostname or "").lower()
    if host in p.settings_hosts:
        return None
    passed_on = any(h in request.headers for h in ("X-Forwarded-For", "X-Real-IP", "Forwarded"))
    if _loopback(host) and _loopback(request.remote) and not passed_on:
        return None
    return "Settings can be changed only on the machine Parley runs on, or with an access token (PARLEY_TOKEN)."


async def settings_get(request):
    p: Parley = request.app[PARLEY]
    refusal = settings_refusal(request)
    if refusal:
        return json_error(403, refusal, code="local_only")
    return web.json_response({**overrides.describe(p.settings.data_dir), "problem": p.settings.app_problem or None},
                             headers={"Cache-Control": "no-store"})


async def settings_post(request):
    """{"set": {NAME: value}, "unset": [NAME]}. Nothing is stored unless all of it can be used. Answers
    {"applies": [who picks it up]}: "brain" and the services start again by themselves, "setup" needs the
    start script."""
    p: Parley = request.app[PARLEY]
    refusal = settings_refusal(request)
    if refusal:
        return json_error(403, refusal, code="local_only")
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return json_error(400, 'Send {"set": {"NAME": "value"}, "unset": ["NAME"]}.', code="bad_request")
    if p.models.held is not None:           # the hold lives in memory, and a training needs it
        return json_error(409, f"Settings can't be changed now: {p.models.held.reason or 'the GPU is lent out'}. "
                               "Try again when that has finished.", code="gpu_held")
    folder = p.settings.data_dir
    try:
        before = read_app(folder)
        app = overrides.merged(before, body.get("set", {}), body.get("unset", []))
        applies = overrides.save(folder, app)
    except overrides.SettingError as e:
        return json_error(400, str(e), code="bad_request")
    except OSError as e:
        return json_error(500, f"The settings could not be saved: {e.strerror or type(e).__name__}", code="not_saved")
    names = sorted(n for n in {*before, *app} if before.get(n) != app.get(n))
    if names:
        log(f"[settings] changed in the studio: {', '.join(names)}")      # never the values
    if "brain" in applies and p.restart is not None:
        asyncio.get_running_loop().call_later(0.3, p.restart)             # after the answer is out
    return web.json_response({"applies": applies}, headers={"Cache-Control": "no-store"})


async def characters_delete(request):
    p: Parley = request.app[PARLEY]
    character_id = _id(request)
    character = p.store.get_character(character_id)
    if character is None:
        return json_error(404, "There is no such character")
    await p.delete_character(character)
    return web.json_response({"deleted": character_id})


async def scenarios_list(request):
    p: Parley = request.app[PARLEY]
    return web.json_response({"scenarios": p.store.list_scenarios()}, headers={"Cache-Control": "no-store"})


async def scenarios_get(request):
    p: Parley = request.app[PARLEY]
    view = scenario_view(p.store.get_scenario(_id(request)))
    if view is None:
        return json_error(404, "There is no such scenario")
    return web.json_response(view, headers={"Cache-Control": "no-store"})


SCENARIO_BODY = "Send a JSON object of the scenario's fields: name, setting, flags, lore, profile."


async def _fields(request):
    try:
        body = await request.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _scenario_error(e: ProtocolError) -> web.Response:
    return json_error(404 if e.code == "not_found" else 400, e.text, code=e.code)


async def scenarios_create(request):
    """A JSON body of fields (as scenario.create's `fields`): every client gets `scenario` and `lists`."""
    p: Parley = request.app[PARLEY]
    fields = await _fields(request)
    if fields is None:
        return json_error(400, SCENARIO_BODY, code="bad_request")
    try:
        view = await p.create_scenario(fields)
    except ProtocolError as e:
        return _scenario_error(e)
    return web.json_response(view, status=201)


async def scenarios_patch(request):
    """A JSON body of fields to change (as scenario.update's `fields`)."""
    p: Parley = request.app[PARLEY]
    fields = await _fields(request)
    if fields is None:
        return json_error(400, SCENARIO_BODY, code="bad_request")
    try:
        view = await p.update_scenario(_id(request), fields)
    except ProtocolError as e:
        return _scenario_error(e)
    return web.json_response(view)


async def scenarios_delete(request):
    p: Parley = request.app[PARLEY]
    try:
        view = p.scenario(_id(request))
    except ProtocolError as e:
        return _scenario_error(e)
    await p.delete_scenario(view)
    return web.json_response({"deleted": view["id"]})


async def chats_list(request):
    p: Parley = request.app[PARLEY]
    character = request.query.get("character")
    if character not in (None, ""):
        try:
            character = int(character)
        except ValueError:
            return json_error(400, "character must be a number")
    else:
        character = None
    return web.json_response({"chats": p.store.list_chats(character_id=character)})


async def chat_messages(request):
    p: Parley = request.app[PARLEY]
    chat = p.store.get_chat(_id(request))
    if chat is None:
        return json_error(404, "There is no such chat")
    messages = p.store.list_messages(chat["id"])
    char = (p.store.get_character(chat["character_id"]) or {}).get("name") or ""
    for m in messages:
        text = macros(m["text"], char, p.settings.user_name)
        m["display"] = display_text(text) if m["role"] in ("char", "narration") else text
    return web.json_response({"chat": chat, "messages": messages})


async def chat_summary(request):
    """The chat's rolling summary: {"chat_id", "summary": text or null, "upto_id", "updated"}."""
    p: Parley = request.app[PARLEY]
    chat = p.store.get_chat(_id(request))
    if chat is None:
        return json_error(404, "There is no such chat")
    summary = p.store.get_summary(chat["id"]) or {}
    return web.json_response({"chat_id": chat["id"], "summary": summary.get("text"),
                              "upto_id": summary.get("upto_id"), "updated": summary.get("updated"),
                              "enabled": p.settings.summary}, headers={"Cache-Control": "no-store"})


async def chat_prompt(request):
    p: Parley = request.app[PARLEY]
    chat = p.store.get_chat(_id(request))
    if chat is None:
        return json_error(404, "There is no such chat")
    character = p.store.get_character(chat["character_id"])
    rt = p.hub.runtime_for(chat, character)
    return web.json_response(rt.inspect())


RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


async def audio(request):
    """A chunk's WAV. Honours single Range requests the way the voice service's _send_audio does (browsers,
    Safari above all, need them to play media)."""
    p: Parley = request.app[PARLEY]
    data = await asyncio.to_thread(p.audio.read, request.match_info["id"])
    if data is None:
        return json_error(404, "No such audio (it is deleted after a few hours: PARLEY_KEEP_HOURS)")
    size = len(data)
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
    match = RANGE_RE.fullmatch(request.headers.get("Range", "").strip())
    if not match or not (match.group(1) or match.group(2)):
        return web.Response(body=data, content_type="audio/wav", headers=headers)
    if match.group(1):
        start = int(match.group(1))
        end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
    else:  # "bytes=-N": the last N bytes
        start, end = max(0, size - int(match.group(2))), size - 1
    if start > end or start >= size:
        return web.Response(status=416, content_type="audio/wav", headers={**headers, "Content-Range": f"bytes */{size}"})
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return web.Response(status=206, body=data[start:end + 1], content_type="audio/wav", headers=headers)


# ---- WebSocket ------------------------------------------------------------------------------

NEEDS_SESSION = {"say", "command", "event", "context.set", "context.clear", "flags.set", "playback", "interrupt",
                 "mic.start", "actions.declare", "action.run", "profile.set", "attitude.set"}


class Connection:
    """One WebSocket client (an app, the studio page, a test)."""

    def __init__(self, parley: Parley, ws: web.WebSocketResponse, peer: str):
        self.p = parley
        self.ws = ws
        self.peer = peer
        self.hello: dict | None = None
        self.runtime = None
        self.ears: Ears | None = None             # the microphone, from the first mic.start
        self.ignored_bytes = 0                    # binary frames with no stream open
        self.tasks: set[asyncio.Task] = set()     # tts and voices.list run beside the receive loop
        self._send_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        client = (self.hello or {}).get("client") or "client"
        return f"{client}@{self.peer}"

    @property
    def audio(self) -> bool:
        """An audio client: it plays the chunks' WAVs and reports playback (hello capabilities)."""
        return ((self.hello or {}).get("capabilities") or {}).get("audio") == AUDIO_CAPABILITY

    async def send(self, msg: dict):
        if self.ws.closed:
            return
        async with self._send_lock:
            try:
                await self.ws.send_str(json.dumps(msg, ensure_ascii=False))
            except (ConnectionError, RuntimeError, aiohttp.ClientError):
                pass        # the socket went away; the receive loop notices and cleans up

    async def error(self, code: str, text: str, ref=None):
        msg = {"type": "error", "code": code, "text": text}
        if ref is not None and ref != "":
            msg["ref"] = ref
        await self.send(msg)

    def spawn(self, coro, kind: str):
        """Run a slow request (speech, the voice list) beside the receive loop, so playback
        reports and other frames are not held up behind it. Its errors become `error` frames."""
        if len(self.tasks) >= MAX_TASKS:
            coro.close()
            raise ProtocolError("busy", f"At most {MAX_TASKS} tts / voices.list requests may run at once.")
        task = asyncio.get_running_loop().create_task(self._guarded(coro, kind))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _guarded(self, coro, kind: str):
        try:
            await coro
        except ProtocolError as e:
            await self.error(e.code, e.text, ref=e.ref if e.ref is not None else kind)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            await self.error("internal", f"{kind} failed: {type(e).__name__}: {e}", ref=kind)

    # ---- dispatch ---------------------------------------------------------------------

    async def handle_text(self, data: str):
        if len(data) > MAX_JSON_FRAME:
            return await self.error("too_large", f"Messages are limited to {MAX_JSON_FRAME // 1024} KB.")
        try:
            msg = json.loads(data)
        except ValueError:
            return await self.error("bad_json", "That frame is not valid JSON.")
        if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
            return await self.error("bad_message", "Expected a JSON object with a string 'type'.")
        kind = msg["type"]
        handler = HANDLERS.get(kind)
        if handler is None:
            return await self.error("unknown_type", f"Unknown message type '{kind[:40]}'.", ref=kind[:40])
        try:
            if self.hello is None and kind not in ("hello", "ping"):
                raise ProtocolError("hello_required", "Send 'hello' first.")
            if kind in NEEDS_SESSION and self.runtime is None:
                raise ProtocolError("no_session", "Start a session first (session.start).")
            await handler(self, msg)
        except ProtocolError as e:
            await self.error(e.code, e.text, ref=e.ref if e.ref is not None else kind)
        except ModelError as e:
            await self.error(e.code, e.text, ref=kind)
        except StateError as e:
            await self.error("bad_request", str(e), ref=kind)
        except Exception as e:  # noqa: BLE001  (a bug must not take the connection down)
            traceback.print_exc()
            await self.error("internal", f"{kind} failed: {type(e).__name__}: {e}", ref=kind)

    async def handle_binary(self, data: bytes):
        """Microphone audio for the stream mic.start opened; ignored when none is open."""
        if self.ears is None or not self.ears.listening:
            self.ignored_bytes += len(data)
            return
        if len(data) > MAX_FRAME:
            return await self.error("too_large", f"Audio frames are limited to {MAX_FRAME // 1024} KB; "
                                                 "send about every 40-100 ms.", ref="mic.audio")
        try:
            await self.ears.feed(data)
        except Exception as e:  # noqa: BLE001  (a bug must not take the connection down)
            traceback.print_exc()
            await self.error("internal", f"mic audio failed: {type(e).__name__}: {e}", ref="mic.audio")

    async def close(self):
        self.p.connections.discard(self)
        if self.ears is not None:
            self.ears.close()
        for task in list(self.tasks):
            task.cancel()
        if self.runtime is not None:
            rt, self.runtime = self.runtime, None
            await self.p.hub.detach(rt, self)
        if self.hello is not None:
            log(f"[ws] {self.name} disconnected")

    def hearing(self) -> bool:
        """Whether this client's microphone hears the user talking (turns.ChatRuntime.hearing)."""
        return self.ears is not None and self.ears.hearing()

    async def session_closed(self, rt, reason: str):
        """The server ended this connection's session (its character was deleted)."""
        if self.runtime is rt:
            self.runtime = None
            await self.send({"type": "session.ended", "chat_id": rt.chat_id, "reason": reason})
            if self.ears is not None:
                await self.ears.end_session()

    # ---- handlers ----------------------------------------------------------------------

    async def on_hello(self, msg):
        protocol = msg.get("protocol", PROTOCOL)
        if protocol != PROTOCOL:
            raise ProtocolError("unsupported_protocol",
                                f"This server speaks Parley protocol {PROTOCOL}; the client asked for {protocol!r}.")
        caps = msg.get("capabilities")
        again = self.hello is not None
        self.hello = {"client": _text(msg, "client", 80), "version": _text(msg, "version", 40),
                      "capabilities": caps if isinstance(caps, dict) else {}}
        self.p.connections.add(self)
        if self.runtime is not None:
            self.runtime.listeners_changed()        # a second hello may switch audio on or off
        log(f"[ws] {'hello again' if again else 'hello'} from {self.name} {self.hello['version']}".rstrip()
            + (" (audio)" if self.audio else ""))
        await self.send({"type": "welcome", "server": SERVER_NAME, "version": VERSION, "protocol": PROTOCOL,
                         "user": self.p.settings.user_name, "features": features(self.p.settings)})
        await self.send({"type": "lists", **self.p.lists()})
        await self.send({"type": "models", **self.p.models.snapshot()})

    async def on_ping(self, msg):
        await self.send({"type": "pong", "t": msg.get("t")})

    @staticmethod
    def _bindings(raw) -> list[dict]:
        if raw is None:
            return []
        if not isinstance(raw, list) or len(raw) > 8:
            raise ProtocolError("bad_request", "'bindings' is a list of {role, character_id, target} (at most 8).")
        out = []
        for b in raw:
            if not isinstance(b, dict):
                raise ProtocolError("bad_request", "Each binding is an object {role, character_id, target}.")
            out.append({"role": _text(b, "role", 40) or "main",
                        "character_id": _int(b["character_id"], "character_id") if b.get("character_id") is not None
                        else None,
                        "target": _text(b, "target", 100)})
        return out

    async def _open(self, chat: dict, character: dict, new: bool):
        self.runtime = rt = self.p.hub.attach(chat, character, self)
        names = {c["id"]: c["name"] for c in rt.cast}
        bindings = [dict(b, name=names.get(b.get("character_id"))) for b in chat["bindings"]]
        scenario = rt.scenario()
        rt.prepare_model()                  # the character's own model, if it names one, starts loading now
        await self.send({"type": "session.started", "chat_id": chat["id"], "resumed": not new,
                         "character": {"id": character["id"], "name": character["name"]},
                         "bindings": bindings, "flags": rt.flag_names(), "actions": rt.action_states(),
                         "state": rt.state, "profile": rt.profile, "scenario": brief(scenario),
                         "attitude": rt.attitude().to_dict() if self.p.settings.attitude else None,
                         "attitudes": rt.attitudes() if self.p.settings.attitude else None})
        await self.send(self.p.history(chat))
        log(f"[session] {self.name} {'started' if new else 'resumed'} chat {chat['id']} with '{character['name']}'"
            + (f" in '{scenario['name']}'" if scenario else ""))
        if new:
            await self.p.broadcast_lists()      # the chat list changed
            await rt.greet()

    async def _new_chat(self, character: dict, bindings: list[dict], scenario: dict | None = None):
        """A new chat; with a scenario, it starts with the scenario's flags and reply profile."""
        if not bindings:
            bindings = [{"role": "main", "character_id": character["id"], "target": ""}]
        names = [character["name"]]
        for b in bindings:                  # a group chat's title names everyone in it
            other = self.p.store.get_character(b["character_id"]) if b.get("character_id") != character["id"] else None
            if other is not None and other["name"] not in names:
                names.append(other["name"])
        title = f"{join_names(names)}, {time.strftime('%Y-%m-%d %H:%M')}"
        store = self.p.store
        chat = store.create_chat(character["id"], bindings, title=title,
                                 scenario_id=scenario["id"] if scenario else None,
                                 profile=scenario["profile"] if scenario else "")
        if scenario and scenario["flags"]:
            flags = Flags()
            flags.apply(list(scenario["flags"]), [], time.time(), 0)       # plain flags, no ttl
            store.save_flags(chat["id"], flags.rows())
        await self._open(chat, character, new=True)

    async def _leave(self):
        rt, self.runtime = self.runtime, None
        if rt is not None:
            await self.p.hub.detach(rt, self)
            await self.send({"type": "session.ended", "chat_id": rt.chat_id})

    async def on_session_start(self, msg):
        store = self.p.store
        bindings = self._bindings(msg.get("bindings"))
        ref = msg.get("chat_id", "new")
        if ref in (None, "", "new"):
            scenario = self.p.scenario(msg["scenario_id"], "scenario_id") if msg.get("scenario_id") is not None else None
            wanted = next((b["character_id"] for b in bindings if b["character_id"] is not None), None)
            if wanted is not None:
                character = store.get_character(wanted)
                if character is None:
                    raise ProtocolError("not_found", f"There is no character {wanted}.")
            else:
                listed = store.list_characters()
                if not listed:
                    raise ProtocolError("no_characters", "There are no characters yet; import one first.")
                character = store.get_character(listed[0]["id"])
            for b in bindings:
                if b["character_id"] is None:
                    b["character_id"] = character["id"]
                elif store.get_character(b["character_id"]) is None:
                    raise ProtocolError("not_found", f"There is no character {b['character_id']}.")
            await self._leave()
            await self._new_chat(character, bindings, scenario)
            return
        chat = store.get_chat(_int(ref, "chat_id"))
        if chat is None:
            raise ProtocolError("not_found", f"There is no chat {ref}.")
        character = store.get_character(chat["character_id"])
        if character is None:
            raise ProtocolError("not_found", "That chat's character no longer exists.")
        await self._leave()
        await self._open(chat, character, new=False)

    async def on_session_stop(self, _msg):
        if self.runtime is None:
            raise ProtocolError("no_session", "There is no session to stop.")
        await self._leave()
        if self.ears is not None:
            await self.ears.end_session()        # a stream needs a session

    async def on_say(self, msg):
        text = _text(msg, "text", MAX_SAY, required=True)
        reply = msg.get("reply", True)
        if not isinstance(reply, bool):
            raise ProtocolError("bad_request", "'reply' must be true or false.")
        await self.runtime.say(text, reply=reply)

    async def on_command(self, msg):
        name = _text(msg, "name", 40, required=True)
        if name == "new_chat":
            rt = self.runtime
            chat = self.p.store.get_chat(rt.chat_id) or rt.chat
            character = rt.character
            scenario = rt.scenario()            # the new chat starts from the same scenario, if it still exists
            await self._leave()
            await self._new_chat(character, chat["bindings"], scenario)
            return
        await self.runtime.command(name)

    async def on_event(self, msg):
        route = _text(msg, "route", 20, required=True)
        if route not in EVENT_ROUTES:
            raise ProtocolError("bad_route", f"Unknown route '{route}'. Routes: {', '.join(EVENT_ROUTES)}.")
        priority = _text(msg, "priority", 10, default="normal") or "normal"
        if priority not in PRIORITIES:
            raise ProtocolError("bad_request", f"'priority' is one of {', '.join(PRIORITIES)}.")
        ttl = msg.get("ttl")
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0):
            raise ProtocolError("bad_request", "'ttl' is a number of seconds above 0.")
        exact = msg.get("exact", False)
        if exact is None:
            exact = False
        if not isinstance(exact, bool):
            raise ProtocolError("bad_request", "'exact' must be true or false.")
        await self.runtime.event(route, _text(msg, "text", 2000), key=_text(msg, "key", 100),
                                 priority=priority, source=_text(msg, "source", 80), ttl=ttl, exact=exact,
                                 role=_text(msg, "role", 40))

    async def on_context_set(self, msg):
        self.runtime.contexts.set(msg.get("key"), msg.get("text", ""), when=msg.get("when") or "",
                                  position=msg.get("position") or "tail", ttl=msg.get("ttl"))

    async def on_context_clear(self, msg):
        key, prefix = msg.get("key"), msg.get("prefix")
        if (key is not None and not isinstance(key, str)) or (prefix is not None and not isinstance(prefix, str)):
            raise ProtocolError("bad_request", "'key' and 'prefix' must be strings.")
        self.runtime.contexts.clear(key=key, prefix=prefix)

    async def on_flags_set(self, msg):
        await self.runtime.set_flags(msg.get("set") or [], msg.get("clear") or [])

    async def on_playback(self, msg):
        state = _text(msg, "state", 20, required=True)
        if state not in PLAYBACK_STATES:
            raise ProtocolError("bad_request", f"'state' is one of {', '.join(PLAYBACK_STATES)}.")
        chunk = _int(msg.get("chunk"), "chunk")
        t = msg.get("t")
        if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float))):
            raise ProtocolError("bad_request", "'t' is a number.")
        await self.runtime.playback(_int(msg.get("message_id"), "message_id"), chunk, state, t)

    async def on_interrupt(self, _msg):
        await self.runtime.interrupt()

    async def on_profile_set(self, msg):
        profile = msg.get("profile")
        if not isinstance(profile, str) or profile not in PROFILES:
            raise ProtocolError("bad_request", f"'profile' is one of {', '.join(PROFILES)}.")
        await self.runtime.set_profile(profile)

    async def on_attitude_set(self, msg):
        score = msg.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not -100 <= score <= 100:
            raise ProtocolError("bad_request", "'score' is a number from -100 to 100.")
        await self.runtime.set_attitude(score, role=_text(msg, "role", 40))

    async def on_mic(self, msg):
        """Superseded by mic.start's `mode`: checked, otherwise ignored."""
        mode = _text(msg, "mode", 10)
        if mode and mode not in ("open", "ptt", "muted"):
            raise ProtocolError("bad_request", "'mode' is open, ptt or muted.")
        ptt = _text(msg, "ptt", 10)
        if ptt and ptt not in ("down", "up"):
            raise ProtocolError("bad_request", "'ptt' is down or up.")

    async def on_mic_start(self, msg):
        """Open (or restart) the microphone stream (docs/PROTOCOL.md, Microphone)."""
        if msg.get("rate") is None:
            raise ProtocolError("bad_request", f"'rate' is required: the device's sample rate, {MIN_RATE}-{MAX_RATE}.")
        rate = _int(msg.get("rate"), "rate")
        channels = _int(msg.get("channels", 1), "channels")
        fmt = _text(msg, "format", 10, default="s16le") or "s16le"
        if not MIN_RATE <= rate <= MAX_RATE or channels != 1 or fmt != "s16le":
            raise ProtocolError("bad_request", f"mic.start takes rate {MIN_RATE}-{MAX_RATE}, channels 1 and "
                                               "format s16le (16-bit little-endian mono).")
        mode = _text(msg, "mode", 10, default="open") or "open"
        if mode not in MODES:
            raise ProtocolError("bad_request", "'mode' is open or ptt.")
        barge_in = msg.get("barge_in", False)
        if not isinstance(barge_in, bool):
            raise ProtocolError("bad_request", "'barge_in' must be true or false.")
        # A well-formed code the model does not know is not an error: the backend detects the
        # language instead (and an English-only model always hears English).
        language = language_code(_text(msg, "language", 16))
        if language is not None and not re.fullmatch(r"[a-z]{2,3}", language):
            raise ProtocolError("bad_request", f"'language' {msg.get('language')!r} is not a language code "
                                               "(such as en, de or zh-cn), or auto.")
        engine = self.p.stt
        if engine is None:
            raise ProtocolError("stt_unavailable", f"Speech input is unavailable: {self.p.stt_off}")
        if not await engine.wait_vad(STT_WAIT):
            raise ProtocolError("stt_unavailable", f"Speech input is unavailable: "
                                                   f"{engine.unavailable() or 'it is still loading'}")
        restart = self.ears is not None and self.ears.listening
        if self.ears is None:
            self.ears = Ears(engine, self.p.settings, self)
        await self.ears.start(MicOptions(rate=rate, mode=mode, barge_in=barge_in, language=language))
        log(f"[mic] {self.name}: {'restarted' if restart else 'started'}, {rate} Hz, {mode}"
            f"{', barge-in' if barge_in else ''}{', ' + language if language else ''}")

    async def on_mic_stop(self, _msg):
        if self.ears is None or not self.ears.listening:
            raise ProtocolError("no_mic_stream", "There is no mic stream to stop (send mic.start first).")
        await self.ears.stop()

    # ---- chat history ----------------------------------------------------------------------

    async def on_chat_history(self, msg):
        chat_id = msg.get("chat_id")
        if chat_id is None:
            if self.runtime is None:
                raise ProtocolError("no_session", "Give a chat_id, or start a session first.")
            chat_id = self.runtime.chat_id
        chat = self.p.store.get_chat(_int(chat_id, "chat_id"))
        if chat is None:
            raise ProtocolError("not_found", f"There is no chat {chat_id}.")
        before = msg.get("before_id")
        before = _int(before, "before_id") if before is not None else None
        limit = _int(msg.get("limit", HISTORY_DEFAULT), "limit")
        if limit < 1:
            raise ProtocolError("bad_request", f"'limit' is 1 to {HISTORY_MAX}.")
        await self.send(self.p.history(chat, before, min(limit, HISTORY_MAX)))

    # ---- models ------------------------------------------------------------------------------

    async def on_model_select(self, msg):
        if not await self.p.select_model(msg.get("model")):
            await self.send({"type": "models", **self.p.models.snapshot()})     # already loaded or loading

    # ---- characters and voices ---------------------------------------------------------------

    def _character(self, value, what="id") -> dict:
        character = self.p.store.get_character(_int(value, what))
        if character is None:
            raise ProtocolError("not_found", f"There is no character {value}.")
        return character

    async def on_character_get(self, msg):
        await self.send({"type": "character", "character": card_view(self._character(msg.get("id")))})

    async def on_character_update(self, msg):
        character = self._character(msg.get("id"))
        try:
            card, changed = edit_card(character["card"], msg.get("fields"))
        except ValueError as e:
            raise ProtocolError("bad_request", str(e)) from None
        if "model" in changed:
            self._check_card_model(card)
        if changed:
            character = self.p.store.update_character(character["id"], card)
            log(f"[characters] '{character['name']}' (id {character['id']}) edited: {', '.join(sorted(changed))}")
        await self.p.character_edited(character, lists=bool(changed & {"name", "tags"}))

    async def on_character_create(self, msg):
        fields = msg.get("fields")
        if fields is None:
            fields = {}
        if msg.get("copy_from") is not None:
            source = self._character(msg["copy_from"], "copy_from")
            card, how = copy_card(source["card"]), "copy"
        else:
            card, how = blank_card(), "new"
        try:
            card, changed = edit_card(card, fields)
        except ValueError as e:
            raise ProtocolError("bad_request", str(e)) from None
        if "model" in changed:
            self._check_card_model(card)
        character = self.p.store.add_character(card, how)
        log(f"[characters] created '{character['name']}' (id {character['id']}, {how})")
        await self.p.broadcast({"type": "character", "character": card_view(character)})
        await self.p.broadcast_lists()

    def _check_card_model(self, card):
        """A card's own chat model must be one the server can use (when the model list is known)."""
        mid = card_model(card)
        if mid and not self.p.settings.character_models:
            raise ProtocolError("feature_off", "A chat model per character is off on this server "
                                               "(PARLEY_CHARACTER_MODELS=on turns it on).")
        models = self.p.models
        if not mid or models is None or models.knows(mid) is not False:
            return
        if models.hosted.prefixed(mid):
            raise ProtocolError("bad_request", f"'{mid[:80]}' can't be a chat model: {models.hosted.why_not(mid)}")
        known = [i["id"] for i in models.items] + [e.id for e in models.hosted.models()]
        raise ProtocolError("bad_request", f"There is no model '{mid[:80]}'. Known: {', '.join(known) or 'none'}.")

    async def on_character_delete(self, msg):
        await self.p.delete_character(self._character(msg.get("id")))

    # ---- scenarios -------------------------------------------------------------------------------

    async def on_scenario_get(self, msg):
        await self.send({"type": "scenario", "scenario": self.p.scenario(msg.get("id"))})

    async def on_scenario_create(self, msg):
        await self.p.create_scenario(msg.get("fields"), msg.get("copy_from"))

    async def on_scenario_update(self, msg):
        await self.p.update_scenario(msg.get("id"), msg.get("fields"))

    async def on_scenario_delete(self, msg):
        await self.p.delete_scenario(self.p.scenario(msg.get("id")))

    async def on_voices_list(self, _msg):
        async def run():
            await self.send(await self.p.voices_frame())
        self.spawn(run(), "voices.list")

    # ---- one-off speech -----------------------------------------------------------------------

    async def on_tts(self, msg):
        ref = msg.get("ref")
        if ref is not None and (isinstance(ref, bool) or not isinstance(ref, (str, int, float))
                                or (isinstance(ref, str) and len(ref) > 100)):
            raise ProtocolError("bad_request", "'ref' is a string of at most 100 characters, or a number.")
        eref = ref if ref is not None else "tts"
        try:
            text = _text(msg, "text", MAX_SPEAK, required=True)
            if msg.get("character_id") is not None:
                character = self._character(msg["character_id"], "character_id")
            else:
                character = self.runtime.character if self.runtime is not None else None
        except ProtocolError as e:
            e.ref = eref
            raise

        async def run():
            try:
                clean, audio_id, duration = await self.p.hub.speak(text, character)
            except VoiceError as e:
                raise ProtocolError("voice_unavailable", f"No voice for this line: {e}", ref=eref) from None
            except ProtocolError as e:
                e.ref = eref
                raise
            await self.send({"type": "tts.audio", "ref": ref, "audio": f"/audio/{audio_id}.wav",
                             "duration": duration, "text": clean})
        try:
            self.spawn(run(), "tts")
        except ProtocolError as e:
            e.ref = eref
            raise

    # ---- actions --------------------------------------------------------------------------

    async def on_actions_declare(self, msg):
        try:
            actions = parse_actions(msg.get("actions"))
        except ActionError as e:
            raise ProtocolError("bad_request", str(e)) from None
        await self.runtime.declare_actions(self, actions)

    async def on_action_run(self, msg):
        await self.runtime.run_action(_text(msg, "name", 40, required=True))

    async def on_not_yet(self, msg):
        phase = {"suggest": "P5"}.get(msg["type"], "a later phase")
        raise ProtocolError("not_implemented", f"'{msg['type']}' arrives in {phase}.")


HANDLERS = {
    "hello": Connection.on_hello,
    "ping": Connection.on_ping,
    "session.start": Connection.on_session_start,
    "session.stop": Connection.on_session_stop,
    "say": Connection.on_say,
    "command": Connection.on_command,
    "event": Connection.on_event,
    "context.set": Connection.on_context_set,
    "context.clear": Connection.on_context_clear,
    "flags.set": Connection.on_flags_set,
    "playback": Connection.on_playback,
    "interrupt": Connection.on_interrupt,
    "mic": Connection.on_mic,
    "mic.start": Connection.on_mic_start,
    "mic.stop": Connection.on_mic_stop,
    "chat.history": Connection.on_chat_history,
    "model.select": Connection.on_model_select,
    "character.get": Connection.on_character_get,
    "character.update": Connection.on_character_update,
    "character.create": Connection.on_character_create,
    "character.delete": Connection.on_character_delete,
    "scenario.get": Connection.on_scenario_get,
    "scenario.create": Connection.on_scenario_create,
    "scenario.update": Connection.on_scenario_update,
    "scenario.delete": Connection.on_scenario_delete,
    "profile.set": Connection.on_profile_set,
    "attitude.set": Connection.on_attitude_set,
    "voices.list": Connection.on_voices_list,
    "tts": Connection.on_tts,
    "actions.declare": Connection.on_actions_declare,
    "action.run": Connection.on_action_run,
    "suggest": Connection.on_not_yet,
}


async def ws_endpoint(request):
    p: Parley = request.app[PARLEY]
    ws = web.WebSocketResponse(receive_timeout=WS_RECEIVE_TIMEOUT, max_msg_size=MAX_WS_FRAME)
    await ws.prepare(request)
    conn = Connection(p, ws, request.remote or "?")
    p.sockets.add(ws)
    try:
        while True:
            try:
                msg = await ws.receive()
            except asyncio.TimeoutError:
                log(f"[ws] {conn.name}: nothing received for {WS_RECEIVE_TIMEOUT:.0f} s, closing")
                await ws.close(code=aiohttp.WSCloseCode.GOING_AWAY, message=b"timeout")
                break
            if msg.type == aiohttp.WSMsgType.TEXT:
                await conn.handle_text(msg.data)
            elif msg.type == aiohttp.WSMsgType.BINARY:
                await conn.handle_binary(msg.data)
            else:           # CLOSE, CLOSING, CLOSED or ERROR (e.g. a frame over the size limit)
                break
    finally:
        p.sockets.discard(ws)
        await conn.close()
    return ws


# ---- app --------------------------------------------------------------------------------

def create_app(settings: Settings) -> web.Application:
    app = web.Application(middlewares=[guard], client_max_size=MAX_UPLOAD)
    p = Parley(settings)
    app[PARLEY] = p
    app.on_response_prepare.append(tell_browser)
    app.on_startup.append(p.startup)
    app.on_shutdown.append(p.shutdown)
    app.on_cleanup.append(p.cleanup)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_endpoint)
    app.router.add_get("/api/info", api_info)
    app.router.add_get("/api/characters", characters_list)
    app.router.add_post("/api/characters", characters_create)
    app.router.add_get("/api/characters/{id}", characters_get)
    app.router.add_get("/api/library", library_list)
    app.router.add_post("/api/library/{id}", library_add)
    app.router.add_get("/api/characters/{id}/export", characters_export)
    app.router.add_patch("/api/characters/{id}", characters_patch)
    app.router.add_get("/api/voices", voices_list)
    app.router.add_get("/api/models", models_get)
    app.router.add_post("/api/models/select", models_select)
    app.router.add_get("/api/gpu", gpu_get)
    app.router.add_post("/api/gpu/hold", gpu_hold)
    app.router.add_post("/api/gpu/release", gpu_release)
    app.router.add_get("/api/settings", settings_get)
    app.router.add_post("/api/settings", settings_post)
    app.router.add_delete("/api/characters/{id}", characters_delete)
    app.router.add_get("/api/scenarios", scenarios_list)
    app.router.add_post("/api/scenarios", scenarios_create)
    app.router.add_get("/api/scenarios/{id}", scenarios_get)
    app.router.add_patch("/api/scenarios/{id}", scenarios_patch)
    app.router.add_delete("/api/scenarios/{id}", scenarios_delete)
    app.router.add_get("/api/chats", chats_list)
    app.router.add_get("/api/chats/{id}/messages", chat_messages)
    app.router.add_get("/api/chats/{id}/prompt", chat_prompt)
    app.router.add_get("/api/chats/{id}/summary", chat_summary)
    app.router.add_get("/audio/{id}.wav", audio)
    app.router.add_get("/voice", voice_proxy)
    for method in ("GET", "HEAD", "POST", "PUT", "DELETE"):
        app.router.add_route(method, "/voice/{tail:.*}", voice_proxy)
    return app


async def _report_llm(p: Parley):
    if p.llm.name == "fake":
        log("LLM: fake backend, canned replies (PARLEY_LLM=fake)")
        return
    state = await p.llm.check()
    if state.get("reachable"):
        log(f"LLM: {p.settings.llm_url} is answering")
    else:
        log(f"LLM: {p.settings.llm_url} is not answering yet ({state.get('detail')}). A 12B model takes a "
            f"while to load; replies work once it is up. Check with: docker compose logs -f llm")


def _report_hosted(p: Parley):
    """One line about the hosted providers: which list models, which lack a key. Never a key."""
    if not p.models.hosted.enabled:
        keyed = [s["label"] for s in p.models.hosted.status() if s["key"]]
        log("Hosted models: off (PARLEY_HOSTED_MODELS)"
            + (f"; the keys set for {', '.join(keyed)} are not used" if keyed else ""))
        return
    listed, missing = [], []
    for s in p.models.hosted.status():
        if s["models"]:
            listed.append(f"{s['label']} ({len(s['models'])})")
        elif s["key"] is False and s["allowlist"]:
            missing.append(s["label"])
    if listed or missing:
        log("Hosted models: " + (", ".join(listed) or "none")
            + (f"; no API key for {', '.join(missing)}" if missing else ""))


async def serve(settings: Settings) -> bool:
    """Run until stopped. True: start again, with the settings read afresh."""
    app = create_app(settings)
    p: Parley = app[PARLEY]
    runner = web.AppRunner(app, access_log=None, handle_signals=False)
    await runner.setup()
    site = web.TCPSite(runner, settings.bind, settings.port)
    try:
        await site.start()
    except OSError as e:
        log(f"Cannot listen on {settings.bind}:{settings.port} ({e.strerror or e}). Is Parley already running? "
            f"PARLEY_PORT picks another port.")
        await runner.cleanup()
        sys.exit(1)
    host = "127.0.0.1" if settings.bind in ("0.0.0.0", "::") else settings.bind
    if p.store.set_aside:
        log(f"WARNING: {settings.db_path} could not be used ({p.store.damage}). It was moved to "
            f"{p.store.set_aside} (with its -wal and -shm files, if any) and a new database was started. "
            "Characters and chats start over; the old file is kept for recovery.")
    log(f"Parley brain {VERSION}. Data: {settings.db_path} ({p.store.count_characters()} character(s)"
        f"{', default character added' if p.seeded else ''}).")
    log(f"Ready. Studio: http://{host}:{settings.port}/   WebSocket: ws://{host}:{settings.port}/ws"
        f"{'   (token required)' if settings.token else ''}")
    log(f"Voice: the voice service at {settings.voice_url}, default voice {settings.default_voice or '(its own default)'}"
        if settings.voice_url and settings.tts else
        "Voice: off (PARLEY_TTS=off); replies are text only" if settings.voice_url else
        "Voice: off (PARLEY_VOICE_URL is empty); replies are text only")
    if p.stt is None:
        log(f"Speech input: off, {p.stt_off}")
    elif p.stt.name == "fake":
        log("Speech input: fake backend (PARLEY_STT=fake): energy VAD, transcripts 'test speech of N.N seconds'")
    else:
        log(f"Speech input: Whisper {settings.stt_model} from {Path(settings.stt_dir) / settings.stt_model}, "
            f"loading in the background")
    if p.allowed_origins:
        log(f"Pages on {', '.join(sorted(p.allowed_origins))} may use Parley (PARLEY_ALLOWED_ORIGINS)"
            + ("" if settings.token else ", without a token: anyone who can open such a page where this server can be reached"))
    _report_hosted(p)
    on = features(settings)
    log("Features: " + ", ".join(f"{name} {'on' if on[name] else 'off'}" for name in on))
    hours = settings.keep_hours
    log(f"Keeping chats and generated audio for {hours:g} h (PARLEY_KEEP_HOURS)" if hours else
        "Keeping chats and generated audio for ever (PARLEY_KEEP_HOURS=0)")
    for note in retired_in(data_dir=settings.data_dir):
        log(f"Note: {note}")
    changed = read_app(settings.data_dir)
    if settings.app_problem:
        log(f"WARNING: the settings changed in the studio are not used: {settings.app_problem}")
    elif changed:
        log(f"Changed in the studio, over .env: {', '.join(sorted(changed))}")
    try:
        overrides.write_services(settings.data_dir, changed)
    except OSError as e:
        log(f"WARNING: could not hand the other services their settings ({e})")
    asyncio.get_running_loop().create_task(_report_llm(p))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):     # `docker stop` should not have to wait
        loop.add_signal_handler(sig, stop.set)
    again = []

    def restart():
        again.append(True)
        stop.set()
    p.restart = restart
    await stop.wait()
    log("Starting again with the changed settings." if again else "Stopping.")
    await runner.cleanup()
    return bool(again)


def main():
    try:
        settings = Settings.load()
    except ValueError as e:
        print(f"Settings problem: {e}", file=sys.stderr)
        sys.exit(2)
    try:
        again = asyncio.run(serve(settings))
    except KeyboardInterrupt:
        return
    if again:       # the same process, so a container stays up; its environment was never changed
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-m", "parley", *sys.argv[1:]])
