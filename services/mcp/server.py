"""Parley for other tools, over MCP (Model Context Protocol): talk to the characters, speak a line,
look at what is there, switch the model.

It is a client of the brain like any other (docs/PROTOCOL.md) and keeps nothing itself. The endpoint
is http://<host>:8772/mcp (streamable HTTP, stateless). Settings, from the environment:

    PARLEY_MCP_BRAIN_URL   the brain (http://127.0.0.1:8770)
    PARLEY_MCP_BIND        address to listen on (127.0.0.1)
    PARLEY_MCP_PORT        port (8772)
    PARLEY_MCP_HOSTS       more host names it answers to, comma-separated, as clients send them
    PARLEY_TOKEN           the brain's token, if it has one; then clients need it here too
                           (Authorization: Bearer ...)

There is no tool that deletes anything, and none that starts or stops a service.
"""
import asyncio
import hmac
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver import Audio
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

import overrides

changed_settings = overrides.apply()       # what the studio's Settings page changed (the token)
BRAIN = os.environ.get("PARLEY_MCP_BRAIN_URL", "http://127.0.0.1:8770").rstrip("/")
TOKEN = os.environ.get("PARLEY_TOKEN", "")
WAIT = 330          # seconds for a reply: the brain itself waits up to 300 for a model to load
MAX_SPEECH = 500    # characters, as the protocol's one-off speech

LOOKS = ToolAnnotations(read_only_hint=True)
CHANGES = ToolAnnotations(read_only_hint=False, destructive_hint=False)

server = MCPServer(
    "parley",
    title="Parley",
    instructions="Talk to Parley's characters and use its voices. `chat` without a chat_id starts a new chat and "
                 "returns its id; pass that id to go on with it. Chats nobody uses are deleted after a few hours.")


# ---- the brain -------------------------------------------------------------------------

@asynccontextmanager
async def http():
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    try:
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=WAIT)) as session:
            yield session
    except aiohttp.ClientConnectionError:
        raise ToolError("Parley's brain is not answering. Is it running?") from None
    except asyncio.TimeoutError:
        raise ToolError("Parley took too long to answer.") from None


async def rest(session, method, path, **kw):
    async with session.request(method, BRAIN + path, **kw) as r:
        if r.status >= 400:
            try:
                reason = (await r.json())["error"]
            except (ValueError, KeyError, TypeError, aiohttp.ContentTypeError):
                reason = f"HTTP {r.status}"
            raise ToolError(str(reason))
        return await (r.json() if r.content_type == "application/json" else r.read())


class Link:
    """A connection to /ws, past the hello."""

    def __init__(self, ws):
        self.ws = ws

    async def send(self, kind, **fields):
        await self.ws.send_json({"type": kind, **fields})

    async def frames(self):
        """Frames as they come, for at most WAIT seconds."""
        end = time.monotonic() + WAIT
        while (left := end - time.monotonic()) > 0:
            msg = await self.ws.receive(timeout=left)
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise ToolError("Parley closed the connection.")
            yield msg.json()
        raise ToolError("Parley took too long to answer.")

    async def until(self, kind, **fields):
        """The next frame of this type (with these fields). An error frame fails the call."""
        async for m in self.frames():
            if m.get("type") == "error":
                raise ToolError(f"{m.get('text') or 'Parley refused it'} ({m.get('code')})")
            if m.get("type") == kind and all(m.get(k) == v for k, v in fields.items()):
                return m


@asynccontextmanager
async def link():
    async with http() as session, session.ws_connect(BRAIN.replace("http", "ws", 1) + "/ws", max_msg_size=0) as ws:
        conn = Link(ws)

        async def keep_alive():     # the brain drops a client after 30 s without a frame
            while True:
                await asyncio.sleep(10)
                await conn.send("ping")

        await conn.send("hello", client="parley-mcp", version="0.1.0", protocol=2, capabilities={})
        await conn.until("welcome")
        ping = asyncio.create_task(keep_alive())
        try:
            yield conn
        finally:
            ping.cancel()


async def find_character(session, wanted):
    """A character by id or name; the list's first one for None."""
    characters = (await rest(session, "GET", "/api/characters"))["characters"]
    if not characters:
        raise ToolError("Parley has no characters yet.")
    if wanted is None:
        return characters[0]
    for c in characters:
        if str(c["id"]) == str(wanted) or c["name"].casefold() == str(wanted).casefold():
            return c
    raise ToolError(f"No character '{wanted}'. There are: {', '.join(c['name'] for c in characters)}")


# ---- tools -----------------------------------------------------------------------------

@server.tool(annotations=LOOKS)
async def status() -> dict[str, Any]:
    """What is running: the chat model in use and the ones there are, the voice service, speech input."""
    async with http() as session:
        info, models = await asyncio.gather(rest(session, "GET", "/api/info"), rest(session, "GET", "/api/models"))
    return {
        "version": info["version"],
        "model": {k: models.get(k) for k in ("current", "status", "progress", "error")},
        "models": [m["id"] for m in models["items"]],
        "gpu_lent_out": models.get("hold"),
        "voice_service": info["voice"]["detail"],
        "speech_input": info["stt"].get("state"),
        "features": info["features"],
        "characters": info["characters"],
    }


@server.tool(annotations=LOOKS)
async def list_characters() -> list[dict[str, Any]]:
    """The characters one can chat with: id, name and tags."""
    async with http() as session:
        characters = (await rest(session, "GET", "/api/characters"))["characters"]
    return [{"id": c["id"], "name": c["name"], "tags": c.get("tags") or []} for c in characters]


@server.tool(annotations=LOOKS)
async def get_character(character: str) -> dict[str, Any]:
    """A character's whole card (description, personality, greeting, voice, ...), by id or name."""
    async with http() as session:
        found = await find_character(session, character)
    async with link() as conn:
        await conn.send("character.get", id=found["id"])
        return (await conn.until("character"))["character"]


@server.tool(annotations=CHANGES)
async def create_character(name: str, description: str, personality: str = "", greeting: str = "",
                           voice: str | None = None) -> dict[str, Any]:
    """Make a new character. `greeting` is its first line in a new chat, `voice` a name from list_voices.
    In the texts, {{char}} and {{user}} stand for the two names."""
    fields = {"name": name, "description": description, "personality": personality, "first_mes": greeting}
    if voice:
        fields["voice"] = {"voice": voice}
    async with link() as conn:
        await conn.send("character.create", fields=fields)
        made = (await conn.until("character"))["character"]
    return {"id": made["id"], "name": made["name"]}


@server.tool(annotations=CHANGES)
async def chat(message: str, character: str | None = None, chat_id: int | None = None) -> dict[str, Any]:
    """Say something to a character and get the reply. Without `chat_id` it starts a new chat with `character`
    (an id or a name; the first one if left out), whose greeting comes back too. With the `chat_id` of an
    earlier answer it goes on with that chat. The first reply can take minutes while a model loads."""
    greets, bindings = False, []
    if chat_id is None:
        async with http() as session:
            found = await find_character(session, character)
        bindings = [{"role": "main", "character_id": found["id"]}]
    async with link() as conn:
        if chat_id is None:
            await conn.send("character.get", id=found["id"])
            greets = bool(((await conn.until("character"))["character"].get("first_mes") or "").strip())
        await conn.send("session.start", chat_id=chat_id or "new", **({"bindings": bindings} if bindings else {}))
        started = await conn.until("session.started")
        answer = {"chat_id": started["chat_id"], "character": started["character"]["name"]}
        if greets:
            # Let it finish: saying something during the greeting would cut it off.
            answer["greeting"] = (await conn.until("reply.end"))["text"]
            await conn.until("state", state="idle")
        await conn.send("say", text=message)
        ours, emotions = None, []
        async for m in conn.frames():
            kind = m.get("type")
            if kind == "error":
                raise ToolError(f"{m.get('text')} ({m.get('code')})")
            if kind == "reply.start" and m.get("kind") == "reply":
                ours = m["message_id"]
            elif ours is None or m.get("message_id") != ours:
                continue
            elif kind == "reply.chunk" and m.get("emotion"):
                emotions.append(m["emotion"])
            elif kind == "reply.end":
                return {**answer, "reply": m["text"], "emotions": emotions}
            elif kind == "reply.cancel":
                return {**answer, "reply": m.get("heard_text") or "", "emotions": emotions, "interrupted": True}


@server.tool(annotations=LOOKS)
async def chat_history(chat_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """The latest messages of a chat, oldest first (at most 200)."""
    async with link() as conn:
        await conn.send("chat.history", chat_id=chat_id, limit=limit)
        messages = (await conn.until("history"))["messages"]
    return [{"role": m["role"], "sender": m["sender"], "text": m["text"]} for m in messages]


@server.tool(annotations=LOOKS)
async def list_voices() -> dict[str, Any]:
    """The voices `speak` and characters can use, and the default one (null: the speech model's own)."""
    async with http() as session:
        voices = await rest(session, "GET", "/api/voices")
    return {"voices": voices["voices"], "default": voices.get("default") or None}


@server.tool(annotations=LOOKS, structured_output=False)
async def speak(text: str, character: str | None = None, voice: str | None = None) -> Audio:
    """Speak a line (at most 500 characters) and get the audio as a WAV. Give a `character` (id or name) for its
    own voice and settings, or a `voice` from list_voices; neither means the default voice."""
    if character and voice:
        raise ToolError("Give a character or a voice, not both.")
    if not text.strip() or len(text) > MAX_SPEECH:
        raise ToolError(f"The text must be 1 to {MAX_SPEECH} characters.")
    async with http() as session:
        if voice:
            return Audio(data=await rest(session, "GET", "/voice/tts", params={"text": text, "voice": voice}), format="wav")
        found = await find_character(session, character) if character else None
        async with link() as conn:
            await conn.send("tts", text=text, **({"character_id": found["id"]} if found else {}))
            path = (await conn.until("tts.audio"))["audio"]
        return Audio(data=await rest(session, "GET", path), format="wav")


@server.tool(annotations=CHANGES)
async def select_model(model: str) -> dict[str, Any]:
    """Switch the chat model, for everyone using this server: it interrupts replies in progress. `model` is an id
    from `status`. Waits until it has loaded, which can take minutes."""
    async with http() as session:
        state = await rest(session, "POST", "/api/models/select", json={"model": model})
        end = time.monotonic() + WAIT
        while state["status"] == "loading" and time.monotonic() < end:
            await asyncio.sleep(1)
            state = await rest(session, "GET", "/api/models")
    return {k: state.get(k) for k in ("current", "status", "error")}


# ---- serving ---------------------------------------------------------------------------

def need_token(app):
    """With PARLEY_TOKEN set, this server holds the brain's token, so it asks its own clients for it."""
    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            given = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(given, f"Bearer {TOKEN}".encode()):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"www-authenticate", b"Bearer"), (b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"This server needs its token (PARLEY_TOKEN)\n"})
                return
        await app(scope, receive, send)
    return guarded if TOKEN else app


def make_app():
    hosts = [h.strip() for h in os.environ.get("PARLEY_MCP_HOSTS", "").split(",") if h.strip()]
    # Other Host names are refused, and so is every Origin: web pages have no business here.
    security = TransportSecuritySettings(allowed_hosts=["127.0.0.1:*", "localhost:*", *hosts])
    return need_token(server.streamable_http_app(stateless_http=True, json_response=True, transport_security=security))


if __name__ == "__main__":
    overrides.watch(changed_settings)
    uvicorn.run(make_app(), host=os.environ.get("PARLEY_MCP_BIND", "127.0.0.1"),
                port=int(os.environ.get("PARLEY_MCP_PORT", "8772")), access_log=False)
