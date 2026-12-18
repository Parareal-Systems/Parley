"""Settings changed in the studio (its Settings page, Overrides). Standard library only.

They win over .env and stay in <data_dir>/overrides/:

    overrides.json          {NAME: value}, what was changed here. "" = the built-in default, whatever
                            .env says.
    <service>/overrides.env the same for one other service (voice, llm, mcp), under that
                            service's own variable names and with nothing it doesn't use: the llm
                            service never sees an API key. Each service reads its file at startup and
                            starts itself again when it changes.
    setup.env               what decides how the containers are made (folders, which services run).
                            ParleyServer.sh and ParleyCluster.sh read it when they run.

SETTINGS is the list the page shows; tests/test_overrides.py checks that everything in example.env and
every setting of the brain is in it or in NOT_HERE. A secret's value never leaves this module: describe()
says only whether one is set.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import urlsplit

from .config import BOOL_WORDS, ENV_ALIASES, ENV_NAMES, PROFILES, VAR_FIELDS, Settings, app_file, read_app

GROUPS = (
    ("machine", "This machine", "How much of the computer Parley uses."),
    ("features", "Features", "What is switched on."),
    ("replies", "Replies", "The chat model and what it is asked."),
    ("speech", "Speech", "How replies are spoken."),
    ("mic", "Microphone", "Speech input."),
    ("hosted", "Hosted providers", "Used only while hosted models or voices are on. Their text leaves this machine."),
    ("access", "Access and data", "Who can connect, and how long things are kept."),
)
SERVICES = ("voice", "llm", "mcp")      # those with a file of their own
SETUP = "setup"                                     # read by the start scripts
MAX_LENGTH = 4000


class SettingError(ValueError):
    """A value that can't be used; the text is for the user and never holds a secret."""


@dataclass(frozen=True)
class Setting:
    name: str
    group: str
    label: str
    kind: str = "text"              # text | secret | switch | choice | int | float | url | path | address | size
    help: str = ""
    options: tuple = ()             # for choice
    low: float | None = None
    high: float | None = None
    default: str | None = None      # for settings the brain doesn't read itself
    to: dict = field(default_factory=dict)      # {service: its variable}, or {"setup": ...}

    @property
    def field(self) -> str | None:
        return VAR_FIELDS.get(self.name)

    @property
    def applies(self) -> list[str]:
        return (["brain"] if self.field else []) + list(self.to)

    def built_in(self) -> str:
        if self.default is not None:
            return self.default
        value = getattr(Settings, self.field)
        return ("on" if value else "off") if isinstance(value, bool) else f"{value:g}" if isinstance(value, float) else str(value)


def _s(name, group, label, kind="text", help="", **more):
    return Setting(name, group, label, kind, help, **more)


SETTINGS = [
    # ---- this machine
    _s("PARLEY_QUALITY", "machine", "Quality", "choice",
       "How much of this machine Parley uses. Auto picks one from its memory.",
       options=("auto", "low", "mid", "high"), default="auto", to={"voice": "QUALITY", "llm": "QUALITY"}),
    _s("PARLEY_DEVICE", "machine", "Runs on", "choice",
       "gpu: an NVIDIA graphics card. cpu: the processor alone, much slower.",
       options=("gpu", "cpu"), default="gpu", to={SETUP: "PARLEY_DEVICE"}),
    _s("PARLEY_GPU_RESERVE_GB", "machine", "Keep free on the GPU", "float",
       "GB of graphics memory left to other programs, such as a game.", low=0, high=512, default="0",
       to={"voice": "GPU_RESERVE_GB", "llm": "GPU_RESERVE_GB"}),
    _s("PARLEY_LLM_GPU_LAYERS", "machine", "Chat model layers on the GPU", "size",
       "auto fits as many as there is room for; all, or a number. Fewer is much slower.",
       options=("auto", "all"), low=0, high=999, default="auto", to={"llm": "LLM_GPU_LAYERS"}),
    _s("PARLEY_LLM_CTX", "machine", "Context window", "size",
       "Tokens the chat model holds at once. auto: what the quality level gives.",
       options=("auto",), low=1024, high=1048576, default="auto", to={"llm": "LLM_CTX"}),
    _s("PARLEY_VOICE_DIR", "machine", "Voice folder", "path",
       "Full path of the folder with the speech models and voices; it has to exist. Nothing is moved.",
       default="", to={SETUP: "PARLEY_VOICE_DIR"}),
    # ---- features
    _s("PARLEY_HOSTED_MODELS", "features", "Hosted chat models", "switch",
       "OpenAI, Anthropic and others. Chats sent to one leave this machine and cost money."),
    _s("PARLEY_HOSTED_VOICES", "features", "Hosted voices", "switch",
       "ElevenLabs, OpenAI, Gemini and speech servers. The text they speak leaves this machine.",
       default="off", to={"voice": "HOSTED_VOICES"}),
    _s("PARLEY_BREEZE", "features", "Breeze voices", "switch",
       "The most natural local voices: they copy a clip. A 5 GB download, 4.3 GB of graphics memory, "
       "English and Chinese, for non-commercial use only.", default="off", to={"voice": "BREEZE"}),
    _s("PARLEY_CHARACTER_MODELS", "features", "A chat model per character", "switch"),
    _s("PARLEY_TTS", "features", "Spoken replies", "switch"),
    _s("PARLEY_STT", "features", "Speech input", "choice", "", options=("whisper", "off")),
    _s("PARLEY_SUMMARY", "features", "Summary of older messages", "switch"),
    _s("PARLEY_AUTO_ACTIONS", "features", "Automatic actions", "switch", "The model may pick one of the app's actions."),
    _s("PARLEY_ATTITUDE", "features", "Attitude", "switch",
       "Characters grow to like or dislike who they talk to, by their personality. One short extra request per reply."),
    _s("PARLEY_VOICE_SERVICE", "features", "Voice service", "switch", default="on", to={SETUP: "PARLEY_VOICE_SERVICE"}),
    # ---- replies
    _s("PARLEY_USER", "replies", "Your name", "text", "What characters call you."),
    _s("PARLEY_LLM_MODEL", "replies", "Model at startup", "text", "A file in models/. A model that is loaded stays until you pick another."),
    _s("PARLEY_MAX_SENTENCES", "replies", "Sentences per reply", "int", "0: no limit.", low=0, high=100),
    _s("PARLEY_LLM_MAX_TOKENS", "replies", "Tokens per reply", "int", low=16, high=32768),
    _s("PARLEY_REPLY_PROFILE", "replies", "Talkativeness", "choice", "For chats without their own.", options=tuple(PROFILES)),
    _s("PARLEY_CONTEXT_TOKENS", "replies", "Prompt size", "int", "Tokens. 0: what the model in use holds.", low=0, high=1048576),
    _s("PARLEY_LLM_TEMPERATURE", "replies", "Temperature", "float", "Higher is more varied.", low=0, high=5),
    _s("PARLEY_LLM_TOP_P", "replies", "Top P", "float", low=0, high=1),
    _s("PARLEY_LLM_MIN_P", "replies", "Min P", "float", "0: not sent.", low=0, high=1),
    _s("PARLEY_LLM_DRY_MULTIPLIER", "replies", "Repetition penalty (DRY)", "float", "0: not sent.", low=0, high=10),
    _s("PARLEY_LLM_DRY_BASE", "replies", "DRY base", "float", low=1, high=10),
    _s("PARLEY_LLM_DRY_ALLOWED_LENGTH", "replies", "DRY allowed length", "int", low=0, high=100),
    _s("PARLEY_SUMMARY_MIN_MESSAGES", "replies", "Messages before a summary", "int", low=1, high=1000),
    _s("PARLEY_SUMMARY_IDLE", "replies", "Quiet seconds before a summary", "float", low=0, high=3600),
    _s("PARLEY_BUDGET_SYSTEM", "replies", "Prompt tokens for the character", "int", low=100, high=100000),
    _s("PARLEY_BUDGET_LORE", "replies", "Prompt tokens for lore", "int", low=0, high=100000),
    _s("PARLEY_BUDGET_SUMMARY", "replies", "Prompt tokens for the summary", "int", low=50, high=100000),
    _s("PARLEY_BUDGET_TAIL", "replies", "Prompt tokens for context and events", "int", low=0, high=100000),
    _s("PARLEY_REACT_WINDOW", "replies", "Seconds that events are gathered", "float", low=0, high=600),
    _s("PARLEY_REACT_GAP", "replies", "Seconds between replies to events", "float", "Below 0: from the talkativeness.", low=-1, high=3600),
    _s("PARLEY_LLM_URL", "replies", "Chat model server", "url", "An OpenAI-compatible address ending in /v1."),
    _s("PARLEY_LLM_KEY", "replies", "Chat model server's key", "secret"),
    _s("PARLEY_LLM_SYSTEM_ROLE", "replies", "System role", "choice", "", options=("merge", "native")),
    _s("PARLEY_LLM_EXTRA", "replies", "Extra request fields", "text", 'JSON, for example {"seed": 1}.'),
    _s("PARLEY_LLM_TIMEOUT", "replies", "Chat model timeout", "float", "Seconds without an answer.", low=1, high=3600),
    _s("PARLEY_MODEL_LOAD_TIMEOUT", "replies", "Model load timeout", "float", "Seconds.", low=10, high=7200),
    # ---- speech
    _s("PARLEY_DEFAULT_VOICE", "speech", "Voice for characters without one", "text", "For example clone: wren.wav."),
    _s("PARLEY_NARRATOR_VOICE", "speech", "Narrator's voice", "text"),
    _s("PARLEY_VOICE_TIMEOUT", "speech", "Voice timeout", "float", "Seconds for one sentence.", low=1, high=600),
    _s("PARLEY_TTS_IN_FLIGHT", "speech", "Sentences prepared at once", "int", low=1, high=16),
    _s("PARLEY_VOICE_SHARE_KEY", "speech", "Key for sharing trained voices", "secret",
       "Another Parley with the same key may copy the voices trained here. Empty: not shared.",
       default="", to={"voice": "SHARE_KEY"}),
    _s("PARLEY_VOICE_FOLLOW", "speech", "Copy trained voices from", "url",
       "Another Parley's voice service, such as http://192.168.1.20:8782. What is saved there arrives within a "
       "minute; it needs the same key. Nothing is deleted here.", default="", to={"voice": "FOLLOW_URL"}),
    _s("PARLEY_PLAYBACK_GRACE", "speech", "Playback grace", "float", "Seconds to wait for an app that doesn't report back.", low=0, high=60),
    # ---- microphone
    _s("PARLEY_STT_MODEL", "mic", "Speech model", "text", "A folder in stt/."),
    _s("PARLEY_STT_LANGUAGE", "mic", "Language", "text", "For example en. Empty: detected."),
    _s("PARLEY_STT_SILENCE_MS", "mic", "Silence that ends a sentence", "int", "Milliseconds, open mic.", low=100, high=10000),
    _s("PARLEY_STT_THREADS", "mic", "Processor threads", "int", low=1, high=256),
    _s("PARLEY_STT_BEAM_SIZE", "mic", "Beam size", "int", low=1, high=20),
    _s("PARLEY_STT_VAD_THRESHOLD", "mic", "Speech threshold", "float", low=0.05, high=0.99),
    _s("PARLEY_STT_PREROLL_MS", "mic", "Audio kept from before speech", "int", "Milliseconds.", low=0, high=5000),
    _s("PARLEY_STT_MAX_SECONDS", "mic", "Longest utterance", "float", "Seconds.", low=1, high=30),
    _s("PARLEY_STT_MIN_SPEECH", "mic", "Shortest utterance", "float", "Seconds.", low=0, high=10),
    _s("PARLEY_STT_NO_SPEECH", "mic", "No-speech limit", "float", low=0, high=1),
    _s("PARLEY_STT_LOGPROB", "mic", "Confidence limit", "float", low=-20, high=0),
    _s("PARLEY_STT_PARTIAL_EVERY", "mic", "Seconds between partial texts", "float", "0: none.", low=0, high=60),
    _s("PARLEY_STT_PTT_TIMEOUT", "mic", "Push-to-talk timeout", "float", "Seconds without sound.", low=0.1, high=60),
    # ---- hosted providers
    *(s for var, label, voice in (("OPENAI", "OpenAI", True), ("ANTHROPIC", "Anthropic", False), ("GEMINI", "Google Gemini", True),
                                  ("MOONSHOT", "Moonshot", False), ("OPENROUTER", "OpenRouter", False))
      for s in (_s(f"{var}_API_KEY", "hosted", f"{label} key", "secret", to={"voice": f"{var}_API_KEY"} if voice else {}),
                _s(f"PARLEY_{var}_MODELS", "hosted", f"{label} models", "text", "Separated by commas."),
                _s(f"PARLEY_{var}_URL", "hosted", f"{label} address", "url"))),
    _s("ELEVENLABS_API_KEY", "hosted", "ElevenLabs key", "secret", default="", to={"voice": "ELEVENLABS_API_KEY"}),
    _s("ELEVENLABS_TTS_MODEL", "hosted", "ElevenLabs speech model", "text", default="eleven_multilingual_v2", to={"voice": "ELEVENLABS_TTS_MODEL"}),
    _s("OPENAI_TTS_MODEL", "hosted", "OpenAI speech model", "text", default="gpt-4o-mini-tts", to={"voice": "OPENAI_TTS_MODEL"}),
    _s("GEMINI_TTS_MODEL", "hosted", "Gemini speech model", "text", default="gemini-2.5-flash-preview-tts", to={"voice": "GEMINI_TTS_MODEL"}),
    _s("PARLEY_OLLAMA_MODELS", "hosted", "Ollama models", "text", "Those you have pulled, separated by commas."),
    _s("PARLEY_OLLAMA_URL", "hosted", "Ollama address", "url"),
    _s("PARLEY_CUSTOM_URL", "hosted", "Your own endpoint", "url", "OpenAI-compatible, ending in /v1."),
    _s("PARLEY_CUSTOM_MODELS", "hosted", "Your own endpoint's models", "text", "Separated by commas."),
    _s("PARLEY_CUSTOM_API_KEY", "hosted", "Your own endpoint's key", "secret"),
    _s("PARLEY_VOICE_SPEECH_SERVERS", "hosted", "Speech servers", "text", "name=address up to /v1, separated by ;",
       default="", to={"voice": "SPEECH_SERVERS"}),
    _s("PARLEY_HOSTED_MAX_TOKENS", "hosted", "Tokens per hosted request", "int", low=16, high=200000),
    _s("PARLEY_HOSTED_EXTRA", "hosted", "Extra fields per provider", "text", 'JSON, for example {"openai": {"seed": 1}}.'),
    # ---- access and data
    _s("PARLEY_KEEP_HOURS", "access", "Hours content is kept", "float",
       "Older chats, generated audio and training material are deleted. 0 keeps everything.", low=0, high=1000000,
       to={"voice": "KEEP_HOURS"}),
    _s("PARLEY_TOKEN", "access", "Access token", "secret", "Apps and browsers have to send it. Empty: none needed.",
       to={"mcp": "PARLEY_TOKEN"}),
    _s("PARLEY_ALLOWED_ORIGINS", "access", "Websites that may use Parley", "text",
       "Addresses such as https://app.example.com, separated by commas. Their pages can talk to characters and "
       "change them, from any browser that reaches this server."),
    _s("PARLEY_LAN", "access", "Open to the local network", "switch",
       "Kubernetes only. Every device on the network can use Parley, without a login.", default="off", to={SETUP: "PARLEY_LAN"}),
    _s("PARLEY_VOICE_UI_BIND", "access", "Voice Studio for phones", "address",
       "0.0.0.0: open to the network. 127.0.0.1: this machine only.", default="0.0.0.0", to={SETUP: "PARLEY_VOICE_UI_BIND"}),
]
BY_NAME = {s.name: s for s in SETTINGS}

# Settings of the brain that are not on the page, and why
NOT_HERE = {
    "PARLEY_BIND": "a wrong address would lock you out of this page",
    "PARLEY_PORT": "a wrong port would lock you out of this page",
    "PARLEY_ALLOWED_HOSTS": "a wrong name would lock you out of this page",
    "PARLEY_SETTINGS_HOSTS": "it decides who may open this page",
    "PARLEY_DATA": "the overrides are kept in it",
    "PARLEY_MODELS_DIR": "the folder inside the container",
    "PARLEY_STT_DIR": "the folder inside the container",
    "PARLEY_VOICE_URL": "how the containers reach each other",
    "PARLEY_LINKS": "filled in by the Kubernetes setup",
    "PARLEY_LLM": "for tests (the fake chat model)",
    "PARLEY_FAKE_DELAY": "for tests (the fake chat model)",
    "PARLEY_FAKE_LOAD": "for tests (the fake chat model)",
}


# ---- checking -------------------------------------------------------------------------------

def _number(setting, text):
    try:
        value = float(text)
        if setting.kind != "float" and value != int(value):
            raise ValueError
    except (ValueError, OverflowError):
        raise SettingError(f"{setting.label}: {text[:40]!r} is not a {'whole ' if setting.kind != 'float' else ''}number") from None
    if not (setting.low is None or value >= setting.low) or not (setting.high is None or value <= setting.high):
        raise SettingError(f"{setting.label} must be from {setting.low:g} to {setting.high:g}")
    return f"{value:.10g}" if setting.kind == "float" else str(int(value))


def clean(setting: Setting, value) -> str:
    """The value as it is stored, or SettingError. "" is the built-in default."""
    if isinstance(value, bool):
        value = "on" if value else "off"
    if not isinstance(value, (str, int, float)):
        raise SettingError(f"{setting.label} must be text")
    text = str(value).strip()
    if len(text) > MAX_LENGTH:
        raise SettingError(f"{setting.label} is too long")
    if any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise SettingError(f"{setting.label} must be a single line")
    _quoted(text, setting.label)
    if text == "":
        return ""
    if setting.kind == "switch":
        if text.lower() not in BOOL_WORDS:
            raise SettingError(f"{setting.label} must be on or off")
        return "on" if BOOL_WORDS[text.lower()] else "off"
    if setting.kind == "choice" or (setting.kind == "size" and text.lower() in setting.options):
        if text.lower() not in setting.options:
            raise SettingError(f"{setting.label} must be one of {', '.join(setting.options)}")
        return text.lower()
    if setting.kind in ("int", "float", "size"):
        return _number(setting, text)
    if setting.kind == "url":
        parts = urlsplit(text)
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            raise SettingError(f"{setting.label} must be an http:// or https:// address")
    elif setting.kind == "path":
        if not text.startswith("/") or ".." in text.split("/") or text.rstrip("/") == "":
            raise SettingError(f"{setting.label} must be the full path of a folder")
        return text.rstrip("/")
    elif setting.kind == "address":
        try:
            ipaddress.ip_address(text)
        except ValueError:
            raise SettingError(f"{setting.label} must be an IP address") from None
    return text


def _quoted(value: str, label="") -> str:
    """The value as it stands after NAME= in an .env file: read the same by docker compose, the chart
    and bash, and never as a command."""
    if "'" not in value:
        return f"'{value}'"
    if not re.search(r'["$\\`]', value):
        return f'"{value}"'
    raise SettingError(f"{label} can't hold a ' together with any of \" $ \\ `")


# ---- files ----------------------------------------------------------------------------------

def _write(path: Path, text: str) -> bool:
    """Replace the file in one step, readable by the owner only. Whether that changed a setting: a file
    that is new but holds none, or whose comment changed, is nothing to start again for."""
    try:
        old = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        old = ""
    if old == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=".new-")       # mkstemp: 0600
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    lines = [[line for line in t.splitlines() if line and not line.startswith("#")] for t in (old, text)]
    return lines[0] != lines[1]


def service_text(service: str, app: dict) -> str:
    lines = [f"{s.to[service]}={_quoted(app[s.name])}\n" for s in SETTINGS if service in s.to and s.name in app]
    return "# Written by Parley's Settings page; change the settings there.\n" + "".join(lines)


def write_services(data_dir, app: dict) -> list[str]:
    """Hand each service its settings; returns those whose file changed. At startup too, so a lost file
    comes back."""
    folder = app_file(data_dir).parent
    changed = [s for s in SERVICES if _write(folder / s / "overrides.env", service_text(s, app))]
    if _write(folder / "setup.env", service_text(SETUP, app)):
        changed.append(SETUP)
    return changed


def merged(app: dict, changes: dict, remove) -> dict:
    """`app` with the changes made, all checked. SettingError for a name or value that can't be used."""
    if not isinstance(changes, dict) or not isinstance(remove, list):
        raise SettingError('Send {"set": {"NAME": "value"}, "unset": ["NAME"]}')
    out = dict(app)
    for name in [*changes, *remove]:
        if not isinstance(name, str) or name not in BY_NAME:
            raise SettingError(f"{str(name)[:60]!r} can't be changed here")
    for name in remove:
        out.pop(name, None)
    for name, value in changes.items():
        out[name] = clean(BY_NAME[name], value)
    return out


def save(data_dir, app: dict, env=None) -> list[str]:
    """Check the whole set as the brain would read it at startup, then store it. Returns who has to pick
    it up: "brain", services, "setup"."""
    env = os.environ if env is None else env
    before = read_app(data_dir)
    try:
        Settings.load(env, app=app, data_dir=str(data_dir))
    except ValueError as e:
        raise SettingError(str(e)) from None
    _write(app_file(data_dir), json.dumps(app, indent=1, sort_keys=True) + "\n")
    changed = {n for n in {*before, *app} if before.get(n) != app.get(n)}
    brain = ["brain"] if any(BY_NAME[n].field for n in changed if n in BY_NAME) else []
    return brain + write_services(data_dir, app)


# ---- what the page shows ----------------------------------------------------------------------

def _outside(setting, env, stored) -> tuple[str, str]:
    """(value, source) without the overrides: .env, then data/settings.json, then the built-in default."""
    for var in dict.fromkeys((ENV_NAMES.get(setting.field, setting.name), setting.name, ENV_ALIASES.get(setting.field, setting.name))):
        if env.get(var, "") != "":
            return env[var], "env"
    if setting.field and setting.field in stored:
        value = stored[setting.field]
        return (("on" if value else "off") if isinstance(value, bool) else
                json.dumps(value) if isinstance(value, (dict, list)) else str(value)), "file"
    return setting.built_in(), "default"


def _shown(setting, value) -> dict:
    """A value as the page gets it: a secret, or an address with a password in it, only as set or not."""
    if setting.kind == "secret" or re.search(r"//[^/\s]*@", value):
        return {"value": None, "set": value != "", "secret": True}
    if setting.kind == "switch" and value.lower() in BOOL_WORDS:
        value = "on" if BOOL_WORDS[value.lower()] else "off"
    return {"value": value, "set": value != ""}


def describe(data_dir, env=None) -> dict:
    env = os.environ if env is None else env
    app = read_app(data_dir)
    try:
        stored = json.loads((Path(data_dir) / "settings.json").read_text(encoding="utf-8"))
        stored = stored if isinstance(stored, dict) else {}
    except (OSError, ValueError):
        stored = {}
    items = []
    for s in SETTINGS:
        value, source = _outside(s, env, stored)
        item = {"name": s.name, "group": s.group, "label": s.label, "kind": s.kind, "help": s.help,
                "applies": s.applies, "default": s.built_in(), "overridden": s.name in app,
                "outside": {**_shown(s, value), "source": source}}
        if s.options:
            item["options"] = list(s.options)
        if s.low is not None:
            item.update(min=s.low, max=s.high)
        item.update(_shown(s, (app[s.name] or s.built_in()) if s.name in app else value))
        item["source"] = "app" if s.name in app else source
        items.append(item)
    return {"groups": [{"id": g, "label": label, "help": text} for g, label, text in GROUPS], "items": items}
