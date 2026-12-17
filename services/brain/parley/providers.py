"""Hosted models (README.md, Hosted models): what the brain knows about each provider, which of
their models it lists, how a request to them looks, and what their errors mean. Stdlib only;
llm.HostedLLM does the HTTP.

A hosted model's id is "<provider>:<model as the provider names it>", for example
"anthropic:claude-sonnet-5-5" or "openrouter:some-org/some-model". Each provider lists only the
models in its allowlist setting (PARLEY_<PROVIDER>_MODELS), and only once it has an API key
(Ollama and a custom endpoint need none). Selecting one loads nothing.

Two wire formats:
  * OpenAI-compatible chat completions (OpenAI, Gemini's OpenAI endpoint, Moonshot, OpenRouter,
    Ollama, a custom URL): POST {url}/chat/completions, `Authorization: Bearer <key>`;
  * Anthropic's Messages API: POST {url}/messages, `x-api-key`, `anthropic-version: 2026-10-21`.
    On that version the API refuses `temperature`, `top_p` and `top_k`, so none are sent. The
    system text goes in the top-level `system` field; current models think before answering
    (adaptive thinking; the thinking text is omitted by default and never read here), and that
    thinking counts against `max_tokens`.

Hosted requests never carry llama.cpp's extras (min_p, dry_*, grammar, cache_prompt, n_probs,
PARLEY_LLM_EXTRA). What they may carry beyond the model, the messages and the token cap is
"optional": the sampling fields, stop sequences and the extras (built-in ones below, then
PARLEY_HOSTED_EXTRA). A model that answers HTTP 400 or 422 to a request with optional fields is
asked once more without them, and when that works it gets plain requests from then on.

API keys live in `Entry.key` and the request headers only. They never appear in reprs, logs,
errors, frames or the studio: `status()` says whether a provider has one, nothing more.
"""
from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .sse import LLMError

ANTHROPIC_VERSION = "2026-10-21"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_STOP = 4                    # stop sequences an OpenAI-style request may carry
DETAIL_CHARS = 160              # the most of a provider's own error message a user is shown


@dataclass(frozen=True)
class Provider:
    name: str                   # the id prefix, and the settings' prefix (openai_models, openai_url, ...)
    label: str                  # what people are shown
    api: str                    # "openai" (chat completions) or "anthropic" (Messages API)
    key_env: str = ""           # the usual variable for its key ("" = it takes none)
    needs_key: bool = True      # False: listed without a key (a key is still sent when set)
    tokens_field: str = "max_tokens"    # OpenAI and Moonshot take max_completion_tokens
    native_system: bool = True  # False: follow PARLEY_LLM_SYSTEM_ROLE (a custom endpoint may be a llama.cpp)

    @property
    def models_env(self) -> str:
        return f"PARLEY_{self.name.upper()}_MODELS"

    @property
    def key_names(self) -> str:
        own = f"PARLEY_{self.name.upper()}_API_KEY"
        return f"{self.key_env} (or {own})" if self.key_env else own


PROVIDERS = {p.name: p for p in (
    Provider("openai", "OpenAI", "openai", "OPENAI_API_KEY", tokens_field="max_completion_tokens"),
    Provider("anthropic", "Anthropic", "anthropic", "ANTHROPIC_API_KEY"),
    Provider("gemini", "Google Gemini", "openai", "GEMINI_API_KEY"),
    Provider("moonshot", "Moonshot (Kimi)", "openai", "MOONSHOT_API_KEY", tokens_field="max_completion_tokens"),
    Provider("openrouter", "OpenRouter", "openai", "OPENROUTER_API_KEY"),
    Provider("ollama", "Ollama", "openai", needs_key=False),
    Provider("custom", "Custom endpoint", "openai", needs_key=False, native_system=False),
)}

# Fields every request to a provider ("anthropic") or one model ("anthropic:claude-opus-5-5") gets,
# before PARLEY_HOSTED_EXTRA. All optional (see the module notes).
#   * Anthropic: low effort, because a spoken reply should start quickly; current models think
#     at medium effort by default. Server-side fallbacks re-run a request a safety classifier
#     declined on another model, inside the same call (models that support them only).
#   * Kimi K3 always thinks; low effort keeps a spoken reply quick.
BUILTIN_EXTRA = {
    "anthropic": {"output_config": {"effort": "low"}},
    **{f"anthropic:{m}": {"fallbacks": "default"}
       for m in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2")},
    "moonshot:kimi-k3": {"reasoning_effort": "low"},
}


def split(model_id) -> tuple[Provider, str] | None:
    """(provider, model name) for a hosted id, or None for anything else (a local model)."""
    if not isinstance(model_id, str):
        return None
    prefix, sep, name = model_id.strip().partition(":")
    provider = PROVIDERS.get(prefix.lower()) if sep else None
    return (provider, name.strip()) if provider is not None and name.strip() else None


def system_role_for(settings, model) -> str:
    """The prompt's system role for a model: native for hosted providers (their APIs all take a
    system message), PARLEY_LLM_SYSTEM_ROLE for local models and a custom endpoint."""
    hosted = split(model)
    return "native" if hosted is not None and hosted[0].native_system else settings.llm_system_role


def model_list(text: str) -> list[str]:
    """An allowlist setting: names separated by commas (or whitespace), in order, no repeats."""
    out = []
    for name in re.split(r"[,\s]+", text or ""):
        if name and name not in out:
            out.append(name)
    return out


def safe_url(url: str) -> str:
    """A URL as people may see it: no user name or password, no query."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if not parts.scheme or not parts.hostname:
        return ""
    host = parts.hostname if ":" not in parts.hostname else f"[{parts.hostname}]"
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        port = ""
    return f"{parts.scheme}://{host}{port}{parts.path}"


def is_loopback(url: str) -> bool:
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass
class Entry:
    """One listed hosted model."""
    id: str                     # "<provider>:<model>"
    provider: Provider
    model: str                  # the name the provider knows it by
    url: str                    # the provider's base URL, without a trailing "/"
    key: str = field(default="", repr=False)
    shares_gpu: bool = False    # an Ollama or custom endpoint on this machine: a GPU hold pauses it
    extra: dict = field(default_factory=dict)


@dataclass
class Request:
    url: str
    headers: dict = field(repr=False)   # carries the key
    body: dict = field(repr=False)
    optional: bool = False      # it carries optional fields that a retry may leave out


class Hosted:
    """The hosted models the settings make available (built once; settings don't change at runtime)."""

    def __init__(self, settings):
        self.entries: dict[str, Entry] = {}
        self._status = []
        self.enabled = bool(getattr(settings, "hosted_models", True))  # PARLEY_HOSTED_MODELS: off lists none
        user_extra = json.loads(settings.hosted_extra) if (settings.hosted_extra or "").strip() else {}
        for p in PROVIDERS.values():
            key = (getattr(settings, f"{p.name}_api_key", "") or "").strip()
            url = (getattr(settings, f"{p.name}_url", "") or "").strip().rstrip("/")
            allow = model_list(getattr(settings, f"{p.name}_models", ""))
            usable = self.enabled and bool(url) and (bool(key) or not p.needs_key)
            listed = []
            if usable:
                for name in allow:
                    mid = f"{p.name}:{name}"
                    extra = {}
                    for source in (BUILTIN_EXTRA, user_extra):
                        for scope in (p.name, mid):
                            for k, v in (source.get(scope) or {}).items():
                                if v is None:
                                    extra.pop(k, None)
                                else:
                                    extra[k] = v
                    self.entries[mid] = Entry(mid, p, name, url, key, p.name in ("ollama", "custom") and is_loopback(url),
                                              extra)
                    listed.append(mid)
            self._status.append({
                "provider": p.name, "label": p.label, "enabled": self.enabled,
                "key": bool(key) if p.needs_key else (True if key else None),  # None: none needed or set
                "key_env": p.key_names if (p.key_env or p.needs_key or p.name == "custom") else "",
                "url": safe_url(url), "allowlist": allow, "models": listed,
                "models_env": p.models_env,
            })

    def prefixed(self, model_id) -> bool:
        """Whether an id names a hosted provider (listed or not)."""
        return split(model_id) is not None

    def find(self, model_id) -> Entry | None:
        """The listed hosted model with this id, or None."""
        return self.entries.get(model_id.strip()) if isinstance(model_id, str) else None

    def models(self) -> list[Entry]:
        return list(self.entries.values())

    def status(self) -> list[dict]:
        """Every provider for /api/info: whether it has a key (yes / no / not needed), its
        allowlist and the models it lists. Never the key."""
        return [dict(s, allowlist=list(s["allowlist"]), models=list(s["models"])) for s in self._status]

    def why_not(self, model_id) -> str:
        """Why a hosted id can't be used (it isn't listed)."""
        parsed = split(model_id)
        if parsed is None:
            return f"'{str(model_id)[:80]}' is not a hosted model id (<provider>:<model>)."
        p, name = parsed
        if not self.enabled:
            return "Hosted models are off on this server (PARLEY_HOSTED_MODELS=on turns them on)."
        st = next(s for s in self._status if s["provider"] == p.name)
        if p.needs_key and not st["key"]:
            return f"{p.label} has no API key: set {p.key_names}."
        if not st["url"]:
            return f"The {p.label.lower()} has no URL: set PARLEY_{p.name.upper()}_URL."
        allow = ", ".join(st["allowlist"]) or "none"
        return f"'{name[:80]}' is not in the {p.label} list ({p.models_env}: {allow})."


# ---- requests ----------------------------------------------------------------------------------

def build_request(entry: Entry, messages: list[dict], *, max_tokens: int, stop=None, temperature=None,
                  top_p=None, stream: bool, plain: bool = False, tokens_field: str | None = None) -> Request:
    """The HTTP request for one completion. `plain`: no optional fields at all."""
    if entry.provider.api == "anthropic":
        return _anthropic_request(entry, messages, max_tokens, stop, stream, plain)
    body = {"model": entry.model, "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "stream": stream, (tokens_field or entry.provider.tokens_field): max_tokens}
    optional = {}
    if temperature is not None:
        optional["temperature"] = temperature
    if top_p is not None and top_p != 1.0:
        optional["top_p"] = top_p
    stops = [s for s in (stop or []) if isinstance(s, str) and s.strip()][:MAX_STOP]
    if stops:
        optional["stop"] = stops
    optional.update(entry.extra)
    if not plain:
        body.update(optional)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    if entry.key:
        headers["Authorization"] = f"Bearer {entry.key}"
    return Request(f"{entry.url}/chat/completions", headers, body, optional=bool(optional) and not plain)


def _anthropic_request(entry, messages, max_tokens, stop, stream, plain) -> Request:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and m["content"])
    turns: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            continue
        role = "assistant" if m["role"] == "assistant" else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n\n" + m["content"]
        else:
            turns.append({"role": role, "content": m["content"]})
    # Prompt caching: a breakpoint after the system text, which stays the same from turn to turn,
    # and one on the last message before the final user turn. The final turn carries the volatile
    # tail (prompt.py), which the next request no longer has; the history before it it does.
    if len(turns) >= 2:
        turns[-2] = {"role": turns[-2]["role"], "content": [
            {"type": "text", "text": turns[-2]["content"], "cache_control": {"type": "ephemeral"}}]}
    body = {"model": entry.model, "max_tokens": max_tokens, "messages": turns, "stream": stream}
    if system:
        body["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    optional = {}
    stops = [s for s in (stop or []) if isinstance(s, str) and s.strip()]
    if stops:
        optional["stop_sequences"] = stops
    optional.update(entry.extra)
    if not plain:
        body.update(optional)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json",
               "x-api-key": entry.key, "anthropic-version": ANTHROPIC_VERSION}
    if "fallbacks" in body:
        headers["anthropic-beta"] = FALLBACK_BETA
    return Request(f"{entry.url}/messages", headers, body, optional=bool(optional) and not plain)


# ---- answers --------------------------------------------------------------------------------------

def stream_event(entry: Entry, event: str, data: str) -> tuple[str, str | None, bool]:
    """(text to add, why it stopped or None, finished) for one streamed event. Thinking and
    reasoning deltas are never text. Raises LLMError for an error sent inside the stream."""
    if entry.provider.api != "anthropic":
        if data.strip() == "[DONE]":
            return "", None, True
        obj = _json(entry, data)
        if not isinstance(obj, dict):
            return "", None, False
        if obj.get("error"):
            raise LLMError(error_text(entry, _status_of(obj), data))
        choice = (obj.get("choices") or [None])[0]
        if not isinstance(choice, dict):
            return "", None, False
        delta = choice.get("delta")
        text = delta.get("content") if isinstance(delta, dict) else choice.get("text")
        return (text if isinstance(text, str) else ""), choice.get("finish_reason") or None, False
    obj = _json(entry, data)
    kind = obj.get("type") if isinstance(obj, dict) else None
    if kind == "content_block_delta":
        delta = obj.get("delta") or {}
        if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
            return delta["text"], None, False
    elif kind == "message_delta":
        return "", (obj.get("delta") or {}).get("stop_reason") or None, False
    elif kind == "message_stop":
        return "", None, True
    elif kind == "error":
        raise LLMError(error_text(entry, _status_of(obj), data))
    return "", None, False


def answer_text(entry: Entry, data) -> tuple[str, str | None]:
    """(text, why it stopped) of a whole (non-streamed) answer."""
    if not isinstance(data, dict):
        return "", None
    if data.get("error"):
        raise LLMError(error_text(entry, _status_of(data), json.dumps(data)))
    if entry.provider.api == "anthropic":
        blocks = data.get("content") if isinstance(data.get("content"), list) else []
        text = "".join(b.get("text") or "" for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        return text, data.get("stop_reason")
    choice = (data.get("choices") or [None])[0]
    if not isinstance(choice, dict):
        return "", None
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else choice.get("text")
    return (text if isinstance(text, str) else ""), choice.get("finish_reason")


def check_ending(entry: Entry, got_text: bool, stopped: str | None, max_tokens: int):
    """Raise LLMError for an answer that ended without any text for a reason people can act on."""
    if got_text:
        return
    if stopped in ("refusal", "content_filter"):
        raise LLMError(f"{entry.provider.label} declined to answer this ('{entry.model}' stopped: {stopped}).")
    if stopped in ("length", "max_tokens"):
        raise LLMError(f"{entry.provider.label} used the whole token budget ({max_tokens}) before answering: "
                       f"'{entry.model}' may spend it thinking. Raise PARLEY_HOSTED_MAX_TOKENS or pick another model.")


def _json(entry, data: str):
    try:
        return json.loads(data)
    except ValueError:
        raise LLMError(f"{entry.provider.label} sent something that is not JSON.") from None


# ---- errors ---------------------------------------------------------------------------------------

CREDIT_CODES = {"insufficient_quota", "billing_hard_limit_reached", "insufficient_credits", "billing_error",
                "enforced_spend_limit_reached", "payment_required"}
RATE_CODES = {"rate_limit_error", "rate_limit_exceeded", "resource_exhausted", "too_many_requests"}
OVERLOAD_CODES = {"overloaded_error", "unavailable", "server_overloaded"}
AUTH_CODES = {"authentication_error", "invalid_api_key", "unauthenticated", "invalid_authentication",
              "api_key_invalid"}
DENIED_CODES = {"permission_error", "permission_denied"}
MISSING_CODES = {"not_found_error", "model_not_found", "not_found"}
ERROR_STATUS = {"invalid_request_error": 400, "authentication_error": 401, "billing_error": 402,
                "permission_error": 403, "not_found_error": 404, "request_too_large": 413,
                "rate_limit_error": 429, "api_error": 500, "timeout_error": 504, "overloaded_error": 529}
CREDIT_TEXT = re.compile(r"out of credits|credit balance is too low|insufficient[\s_-]?(?:credits?|balance|quota)|"
                         r"billing[\s_-]?(?:hard[\s_-]?)?limit|spending (?:cap|limit)|exceeded your current quota", re.I)
AUTH_TEXT = re.compile(r"api[\s_-]?key (?:not valid|is invalid|invalid)|invalid api[\s_-]?key|incorrect api[\s_-]?key", re.I)
KEY_LIKE = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_*.\-]{6,}|\bAIza[0-9A-Za-z_\-]{10,}|\bBearer\s+\S+", re.I)


def _parse_error(body: str) -> tuple[list[str], str]:
    """(lower-case error codes and types, the provider's message) from an error body."""
    try:
        obj = json.loads(body)
    except (TypeError, ValueError):
        return [], ""
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if not isinstance(obj, dict):
        return [], ""
    err = obj.get("error", obj)
    if isinstance(err, str):
        return [], err
    if not isinstance(err, dict):
        return [], ""
    codes = [str(v).lower() for k in ("type", "code", "status") for v in [err.get(k)] if isinstance(v, str) and v]
    inner = err.get("error")
    if isinstance(inner, dict) and isinstance(inner.get("type"), str):
        codes.append(inner["type"].lower())
    details = err.get("details")
    # Gemini: [{"reason": "API_KEY_INVALID"}]; Anthropic: {"error_code": "enforced_spend_limit_reached"}
    for detail in [details] if isinstance(details, dict) else details if isinstance(details, list) else []:
        for k in ("reason", "error_code"):
            if isinstance(detail, dict) and isinstance(detail.get(k), str):
                codes.append(detail[k].lower())
    message = err.get("message") if isinstance(err.get("message"), str) else ""
    return codes, message


def _status_of(obj: dict) -> int:
    """The HTTP status an error inside a stream stands for (its type, or its numeric code)."""
    err = obj.get("error") if isinstance(obj.get("error"), dict) else {}
    if isinstance(err.get("code"), int) and 400 <= err["code"] < 600:
        return err["code"]
    return ERROR_STATUS.get(str(err.get("type") or ""), 500)


def clean_detail(message: str, key: str = "") -> str:
    """A provider's own error message, fit to show: one line, no key or anything like one, short."""
    text = " ".join(str(message or "").split())
    if key and len(key) >= 4:
        text = text.replace(key, "[key]")
    text = KEY_LIKE.sub("[key]", text)
    return text if len(text) <= DETAIL_CHARS else text[:DETAIL_CHARS - 1].rstrip() + "…"


def error_kind(body: str) -> str:
    """The error's codes and types only, for the log (never its message or the body)."""
    codes, _ = _parse_error(body)
    return ", ".join(sorted(set(c for c in codes if re.fullmatch(r"[a-z0-9_.\-]{1,60}", c)))[:3])


def error_text(entry: Entry, status: int, body: str) -> str:
    """What people are told about an HTTP error from a provider. The provider's own message is
    shown only for a refused request (400, 413, 422), cleaned (clean_detail)."""
    label, model = entry.provider.label, entry.model
    codes, message = _parse_error(body)
    has = lambda group: any(c in group for c in codes)      # noqa: E731
    if has(CREDIT_CODES) or CREDIT_TEXT.search(message or "") or status == 402:
        return (f"{label} says the account is out of credit or at its spending limit (HTTP {status}). "
                f"Add credit or raise the limit, or pick another model.")
    if status == 401 or has(AUTH_CODES) or AUTH_TEXT.search(message or ""):
        return f"{label} refused the API key (HTTP {status}). Check {entry.provider.key_names}."
    if status == 403 or has(DENIED_CODES):
        return f"{label} refused access to '{model}' with this API key (HTTP {status})."
    if status == 404 or has(MISSING_CODES):
        return (f"{label} does not know the model '{model}', or this API key can't use it (HTTP {status}). "
                f"Check {entry.provider.models_env}.")
    if status == 529 or has(OVERLOAD_CODES):
        return f"{label} is overloaded right now (HTTP {status}). Try again in a moment, or pick another model."
    if status == 429 or has(RATE_CODES):
        return f"{label} is rate-limiting requests (HTTP {status}). Wait a moment and try again."
    if status in (408, 504):
        return f"{label} did not answer in time (HTTP {status})."
    if status >= 500:
        return f"{label} had a problem answering (HTTP {status}). Try again in a moment."
    detail = clean_detail(message, entry.key)
    return f"{label} refused the request (HTTP {status})" + (f": {detail}" if detail else ".")


def transport_text(entry: Entry, timed_out: bool) -> str:
    """A request that got no answer at all."""
    if timed_out:
        return f"{entry.provider.label} did not answer in time."
    host = urlsplit(entry.url).hostname or "?"
    return f"{entry.provider.label} is not reachable (no connection to {host})."


def refusal_hint(entry: Entry, status: int, body: str) -> dict:
    """What a 400 or 422 suggests changing for the one retry: {"plain": True} and, when the
    error is about the token field, the other name for it."""
    _, message = _parse_error(body)
    out = {"plain": True}
    if entry.provider.api == "openai" and "max_completion_tokens" in (message or body or ""):
        out["tokens"] = "max_completion_tokens" if "max_tokens" in (message or "") else "max_tokens"
    return out
