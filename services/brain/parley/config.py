"""Settings for the brain.

Four layers, later ones win:
  1. the defaults below;
  2. data/settings.json, if it exists (keys are the field names, e.g. {"llm_temperature": 0.7});
  3. PARLEY_* environment variables (names in ENV_NAMES, e.g. PARLEY_LLM_URL): .env;
  4. what was changed in the studio's Settings page (data/overrides/overrides.json, overrides.py).

Stdlib only, so the tests run on a host without aiohttp.
"""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

# What an on/off setting may say
BOOL_WORDS = {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False, "off": False}

# Minimum seconds between two event-driven replies, per reply profile (docs/ARCHITECTURE.md, Turns and events)
PROFILES = {"quiet": 20.0, "balanced": 8.0, "talkative": 3.0}

# The model a llama.cpp router loads at startup when PARLEY_LLM_MODEL is empty (README.md, The model).
# Router ids are the GGUF file names without ".gguf".
DEFAULT_LLM_MODEL = "gemma-4-12B-it-Q4_K_M"

# The prompt size for a model that doesn't say what it holds (hosted models, other endpoints)
CONTEXT = 8192


@dataclass
class Settings:
    # Feature switches (README.md, Features and .env; example.env lists them). Each is on or off.
    # Hosted models: listing and using any provider in providers.py, local servers (Ollama, a custom
    # endpoint) included. Off by default: their chats leave this machine and most cost money.
    hosted_models: bool = False
    # A chat model per character (a card's extensions.parley.model). Off: every reply uses the
    # server-wide selection, and setting one answers feature_off.
    character_models: bool = True
    # Speech output. Off: every reply is text only, whatever voice_url says.
    tts: bool = True
    # The action decision pass: after a reply, one short LLM request may pick a declared action.
    # Off: actions run only when a client sends action.run.
    auto_actions: bool = True
    attitude: bool = True
    # network
    bind: str = "127.0.0.1"
    port: int = 8770
    token: str = ""                 # optional bearer token; off by default (loopback)
    allowed_hosts: str = ""         # extra Host names the API answers on, comma-separated
    # Sites whose pages may use Parley from a browser, comma-separated (origin_list). Empty: only its own
    allowed_origins: str = ""
    # Host names under which the Settings page may be used without a token, besides this machine's own
    # (server.settings_refusal); only for names that other machines can't reach
    settings_hosts: str = ""
    # storage
    data_dir: str = "data"
    # who the user is in prompts and in `welcome`
    user_name: str = "User"
    # LLM (OpenAI-compatible; "fake" streams a canned reply for tests and demos)
    llm: str = "openai"
    llm_url: str = "http://127.0.0.1:8771/v1"
    # The model to start with. For a llama.cpp router: a file in models/, with or without ".gguf"
    # ("" = DEFAULT_LLM_MODEL); clients can switch to another one (`model.select`). For any other
    # endpoint: its model name, sent as "model" ("" = "default").
    llm_model: str = ""
    llm_key: str = field(default="", repr=False)
    llm_max_tokens: int = 200
    llm_timeout: float = 120.0      # seconds without a byte from the LLM before giving up
    model_load_timeout: float = 300.0   # seconds a model may take to load (and a reply may wait for it)
    models_dir: str = "models"      # the GGUF folder as the brain sees it, for model sizes; missing = no sizes
    # "merge": the system and card text open the first user turn, and no "system" message is
    # sent (chat templates without a system role, such as Mistral v3 Tekken).
    # "native": a real system message, for templates that have one.
    llm_system_role: str = "merge"
    # Samplers (README.md, The model). min_p and DRY are llama.cpp extras; 0 leaves them out of the
    # request, for endpoints that reject unknown fields.
    llm_temperature: float = 0.7
    llm_top_p: float = 1.0
    llm_min_p: float = 0.05
    llm_dry_multiplier: float = 0.8
    llm_dry_base: float = 1.75
    llm_dry_allowed_length: int = 2
    llm_extra: str = ""             # JSON object merged into every request body, e.g. {"seed": 1}
    # Hosted models (README.md, Hosted models; providers.py): "<provider>:<model>" ids listed beside
    # the local ones. A provider lists the models in its allowlist once it has an API key (Ollama
    # and a custom endpoint need none). Keys also come from OPENAI_API_KEY etc. (ENV_ALIASES).
    openai_api_key: str = field(default="", repr=False)
    openai_models: str = "gpt-4.1-mini,gpt-4.1"
    openai_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = field(default="", repr=False)
    anthropic_models: str = "claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5"
    anthropic_url: str = "https://api.anthropic.com/v1"
    gemini_api_key: str = field(default="", repr=False)
    gemini_models: str = "gemini-2.5-flash,gemini-2.5-pro"
    gemini_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    moonshot_api_key: str = field(default="", repr=False)
    moonshot_models: str = "kimi-k2.6,kimi-k3"
    moonshot_url: str = "https://api.moonshot.ai/v1"
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_models: str = ""     # its catalogue changes often: name your own
    openrouter_url: str = "https://openrouter.ai/api/v1"
    ollama_models: str = ""         # the models you have pulled, e.g. "llama3.2:3b"
    ollama_url: str = "http://127.0.0.1:11434/v1"
    custom_api_key: str = field(default="", repr=False)
    custom_models: str = ""
    custom_url: str = ""            # any other OpenAI-compatible endpoint, e.g. http://127.0.0.1:8000/v1
    # The token cap of every hosted request (a reply, the action decision pass, the summary), never
    # below what the request asks for. Reasoning models spend it on thinking first; a reply still
    # stops at max_sentences.
    hosted_max_tokens: int = 1024
    # JSON: {"<provider>" or "<provider>:<model>": {fields}} added to hosted requests after the
    # built-in ones (providers.BUILTIN_EXTRA); null removes a field, e.g. {"anthropic": {"output_config": null}}
    hosted_extra: str = ""
    fake_delay: float = 0.03        # seconds per token for the fake backend
    fake_load: float = 2.0          # seconds the fake backend takes to "load" another model
    # replies
    max_sentences: int = 3          # chunks per reply; 0 = no limit (a card can override)
    # prompt budgets in tokens (docs/ARCHITECTURE.md, Prompt layout); history gets whatever is left
    context_tokens: int = 0         # 0 = what the model in use holds (CONTEXT where it doesn't say)
    budget_system: int = 1500
    budget_lore: int = 800
    budget_summary: int = 500
    budget_tail: int = 600
    # rolling summary (docs/ARCHITECTURE.md, Rolling summary): when old messages no longer fit the
    # prompt, the LLM folds them into the chat's summary in the background, while nothing else runs
    summary: bool = True
    summary_min_messages: int = 16  # messages that must have fallen out of the prompt before a summary runs
    summary_idle: float = 8.0       # seconds without a turn, speech or event before it runs
    # event scheduler (docs/ARCHITECTURE.md, Turns and events)
    reply_profile: str = "balanced" # the default for chats that have none of their own (profile.set, scenarios)
    react_window: float = 1.5       # react events this close together become one turn
    react_gap: float = -1.0         # minimum seconds between event replies; < 0 = from the chat's profile
    # voice (the voice service; docs/ARCHITECTURE.md, Speech output): GET {voice_url}/tts for every chunk when an audio client listens.
    # "" turns speech off (every client gets text only).
    voice_url: str = "http://127.0.0.1:8765"
    default_voice: str = ""         # a voice name; "" = the voice service's own default speaker
    narrator_voice: str = ""        # the narrator's voice (event route `narrate`); "" = default_voice
    voice_timeout: float = 30.0     # seconds for one /tts request before the turn goes text-only
    tts_in_flight: int = 2          # /tts requests at once (the voice service synthesises one at a time anyway)
    playback_grace: float = 3.0     # no playback report: speaking ends this long after the expected end
    # How long content is kept (README.md, Keeping data): chats not touched for this long (and not
    # open) are deleted, and so are generated WAVs in <data>/audio. 0 keeps everything.
    keep_hours: float = 4.0
    # Other pages of this installation, for the studio's Status page: a JSON list of {"label", "url"
    # (a page) or "address" (shown as text), "note"}. The Kubernetes chart fills it in.
    links: str = ""
    # speech input (docs/ARCHITECTURE.md, Speech input): "whisper" (faster-whisper on the CPU), "fake"
    # (tests and client harnesses: an energy VAD and "test speech of N.N seconds") or "off"
    stt: str = "whisper"
    stt_dir: str = "stt"            # the speech-model folder (compose: /stt), one model per subfolder
    stt_model: str = "small.en"     # a folder in stt_dir; sttmodel.MODELS lists the ones that download
    stt_threads: int = 8            # CPU threads per decode
    stt_beam_size: int = 5          # beam search width for finals; partials always use 1
    stt_language: str = ""          # "" = mic.start's, else the character's voice language, else detected
    stt_vad_threshold: float = 0.5  # Silero speech probability that starts speech
    stt_silence_ms: int = 700       # open mic: this much silence ends an utterance
    stt_preroll_ms: int = 300       # audio kept from just before the speech started
    stt_max_seconds: float = 30.0   # an utterance is cut here and transcribed (Whisper's window)
    stt_min_speech: float = 0.3     # seconds of speech below which an utterance is dropped (too_short)
    stt_no_speech: float = 0.6      # Whisper's no-speech probability at or above which it is dropped
    stt_logprob: float = -1.0       # average log probability below which it is dropped (low_confidence)
    stt_partial_every: float = 1.0  # seconds of audio between partial decodes; 0 = no partials
    stt_ptt_timeout: float = 2.0    # push-to-talk: seconds without audio that end the utterance

    @property
    def react_gap_seconds(self) -> float:
        return self.gap_for("")

    def gap_for(self, profile: str) -> float:
        """Minimum seconds between event-driven replies in a chat with this reply profile ("" =
        the server's). An explicit react_gap (>= 0) wins over any profile."""
        if self.react_gap >= 0:
            return self.react_gap
        return PROFILES.get(profile) or PROFILES.get(self.reply_profile, PROFILES["balanced"])

    # Why the stored changes of the Settings page are not in use (load), or ""
    app_problem = ""

    def context_for(self, holds: int | None) -> int:
        """What a prompt and its reply must fit in, for a model that holds this many tokens (None: unknown)."""
        if self.context_tokens and holds:
            return min(self.context_tokens, holds)
        return self.context_tokens or holds or CONTEXT

    @property
    def llm_extra_fields(self) -> dict:
        return json.loads(self.llm_extra) if self.llm_extra.strip() else {}

    @property
    def llm_sampling(self) -> dict:
        """Sampling fields for every chat-completions request."""
        out = {"temperature": self.llm_temperature, "top_p": self.llm_top_p}
        if self.llm_min_p > 0:
            out["min_p"] = self.llm_min_p
        if self.llm_dry_multiplier > 0:
            out.update(dry_multiplier=self.llm_dry_multiplier, dry_base=self.llm_dry_base,
                       dry_allowed_length=self.llm_dry_allowed_length)
        out.update(self.llm_extra_fields)
        return out

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "parley.sqlite"

    @property
    def audio_dir(self) -> Path:
        return Path(self.data_dir) / "audio"

    @classmethod
    def load(cls, env=None, app=None, **overrides) -> "Settings":
        """Defaults, then <data_dir>/settings.json, then the environment (.env), then what was changed
        in the studio (overrides.py; `app` tries out a set instead), then `overrides`. Stored changes that
        can't be used are left out, with the reason in `app_problem`: the studio has to start to fix them."""
        env = os.environ if env is None else env
        settings = cls()
        data_dir = overrides.get("data_dir") or env.get(ENV_NAMES["data_dir"]) or settings.data_dir
        path = Path(data_dir) / "settings.json"
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as e:
                raise ValueError(f"{path} is not valid JSON: {e}") from None
            if not isinstance(stored, dict):
                raise ValueError(f"{path} must hold a JSON object")
            for name, value in stored.items():
                if name in RETIRED:         # an older settings file: ignored, not an error
                    continue
                settings._set(name, value, str(path))
        for name, var in ENV_NAMES.items():
            if env.get(var, "") != "":
                settings._set(name, env[var], var)
            elif env.get(ENV_ALIASES.get(name, ""), "") != "":     # OPENAI_API_KEY etc.: the PARLEY_ name wins
                settings._set(name, env[ENV_ALIASES[name]], ENV_ALIASES[name])
        stored = read_app(data_dir) if app is None else app
        try:
            changed = copy.copy(settings)
            for var, value in stored.items():
                if var in VAR_FIELDS:
                    name = VAR_FIELDS[var]
                    changed._set(name, getattr(cls, name) if value == "" else value, var)
            return changed._finish(overrides)
        except ValueError as e:
            if app is not None or not stored:
                raise
            settings._finish(overrides)
            settings.app_problem = str(e)
            return settings

    def _finish(self, arguments) -> "Settings":
        for name, value in arguments.items():
            self._set(name, value, "argument")
        self.validate()
        return self

    def _set(self, name, value, where):
        known = {f.name: f for f in fields(self)}
        if name not in known:
            raise ValueError(f"unknown setting '{name}' in {where}")
        kind = type(getattr(type(self), name, getattr(self, name)))
        try:
            if kind is bool:
                word = str(value).strip().lower()
                if word not in BOOL_WORDS:
                    raise ValueError
                value = BOOL_WORDS[word]
            elif kind is int:
                value = int(float(value))
            elif kind is float:
                value = float(value)
            else:
                value = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        except (TypeError, ValueError):
            what = "on or off" if kind is bool else f"a valid {kind.__name__}"
            raise ValueError(f"setting '{name}' from {where}: {value!r} is not {what}") from None
        setattr(self, name, value)

    def validate(self):
        if self.llm not in ("openai", "fake"):
            raise ValueError(f"PARLEY_LLM must be 'openai' or 'fake', not {self.llm!r}")
        if self.llm_system_role not in ("merge", "native"):
            raise ValueError("PARLEY_LLM_SYSTEM_ROLE must be 'merge' or 'native'")
        try:
            extra = json.loads(self.llm_extra) if self.llm_extra.strip() else {}
        except ValueError as e:
            raise ValueError(f"PARLEY_LLM_EXTRA is not valid JSON: {e}") from None
        if not isinstance(extra, dict):
            raise ValueError("PARLEY_LLM_EXTRA must be a JSON object")
        self._validate_hosted()
        self.link_list()
        self.origin_list()
        if self.reply_profile not in PROFILES:
            raise ValueError(f"reply_profile must be one of {', '.join(PROFILES)}")
        if not 0 < self.port < 65536:
            raise ValueError(f"port {self.port} is out of range")
        if self.context_tokens and self.context_tokens < 512:
            raise ValueError("context_tokens must be at least 512, or 0 for the model's own")
        if self.tts_in_flight < 1:
            raise ValueError("tts_in_flight must be at least 1")
        if self.voice_timeout <= 0 or self.playback_grace < 0:
            raise ValueError("voice_timeout must be above 0, playback_grace at least 0")
        if self.keep_hours < 0:
            raise ValueError("PARLEY_KEEP_HOURS must be 0 (keep everything) or more")
        if self.model_load_timeout <= 0 or self.fake_load < 0:
            raise ValueError("model_load_timeout must be above 0, fake_load at least 0")
        if self.summary_min_messages < 1 or self.summary_idle < 0:
            raise ValueError("summary_min_messages must be at least 1, summary_idle at least 0")
        if self.stt not in ("whisper", "fake", "off"):
            raise ValueError(f"PARLEY_STT must be 'whisper', 'fake' or 'off', not {self.stt!r}")
        self.stt_model = self.stt_model.strip().strip("/")
        if not self.stt_model or "/" in self.stt_model or self.stt_model.startswith("."):
            raise ValueError("PARLEY_STT_MODEL is a folder name in PARLEY_STT_DIR, such as small.en")
        if self.stt_threads < 1 or self.stt_beam_size < 1:
            raise ValueError("stt_threads and stt_beam_size must be at least 1")
        if not 0 < self.stt_vad_threshold < 1 or not 0 <= self.stt_no_speech <= 1:
            raise ValueError("stt_vad_threshold is between 0 and 1 (exclusive), stt_no_speech 0 to 1")
        if self.stt_silence_ms < 100 or self.stt_preroll_ms < 0:
            raise ValueError("stt_silence_ms must be at least 100, stt_preroll_ms at least 0")
        if not 1 <= self.stt_max_seconds <= 30:
            raise ValueError("stt_max_seconds is 1 to 30 (Whisper hears 30 s at a time)")
        if self.stt_min_speech < 0 or self.stt_partial_every < 0 or self.stt_ptt_timeout <= 0:
            raise ValueError("stt_min_speech and stt_partial_every must be at least 0, stt_ptt_timeout above 0")
        self.llm_model = self.llm_model.strip()
        self.llm_url = self.llm_url.rstrip("/")
        self.voice_url = self.voice_url.strip().rstrip("/")
        self.default_voice = self.default_voice.strip()
        self.narrator_voice = self.narrator_voice.strip()

    def origin_list(self) -> list[str]:
        """`allowed_origins` the way browsers write an Origin. Whole addresses only: a pattern, or the
        "null" of sandboxed pages, would let in sites nobody named."""
        out = []
        for item in filter(None, (i.strip().lower() for i in self.allowed_origins.split(","))):
            m = re.fullmatch(r"(https?)://([a-z0-9.-]+|\[[0-9a-f:.]+\])(?::(\d{1,5}))?/?", item)
            if not m:
                raise ValueError(f"PARLEY_ALLOWED_ORIGINS: {item[:80]!r} is not a site's address, such as "
                                 "https://app.example.com (no path, no *)")
            scheme, host, port = m.groups()
            usual = port is None or int(port) == {"http": 80, "https": 443}[scheme]
            out.append(f"{scheme}://{host}" + ("" if usual else f":{int(port)}"))
        return out

    def link_list(self) -> list[dict]:
        """`links` as /api/info sends it. Only http(s) pages: the studio makes links of them."""
        try:
            items = json.loads(self.links) if self.links.strip() else []
        except ValueError as e:
            raise ValueError(f"PARLEY_LINKS is not valid JSON: {e}") from None
        if not isinstance(items, list) or not all(
                isinstance(i, dict) and all(isinstance(v, str) for v in i.values()) and i.get("label")
                and (i.get("address") or i.get("url", "").startswith(("http://", "https://", "//"))) for i in items):
            raise ValueError('PARLEY_LINKS is a JSON list of {"label": "...", "url": "http://..."} '
                             '(or "address" instead of "url"; "note" is optional)')
        return [{k: i[k] for k in ("label", "url", "address", "note") if i.get(k)} for i in items]

    def _validate_hosted(self):
        for name in HOSTED_PROVIDERS:
            url = getattr(self, f"{name}_url").strip().rstrip("/")
            if url and not url.lower().startswith(("http://", "https://")):
                raise ValueError(f"PARLEY_{name.upper()}_URL must start with http:// or https://")
            setattr(self, f"{name}_url", url)
            for model in getattr(self, f"{name}_models").replace(",", " ").split():
                if len(model) > 150:
                    raise ValueError(f"PARLEY_{name.upper()}_MODELS: '{model[:40]}…' is too long for a model name")
            if hasattr(self, f"{name}_api_key"):
                setattr(self, f"{name}_api_key", getattr(self, f"{name}_api_key").strip())
        if self.hosted_max_tokens < 16:
            raise ValueError("hosted_max_tokens must be at least 16")
        try:
            extra = json.loads(self.hosted_extra) if self.hosted_extra.strip() else {}
        except ValueError as e:
            raise ValueError(f"PARLEY_HOSTED_EXTRA is not valid JSON: {e}") from None
        if not isinstance(extra, dict) or not all(isinstance(v, dict) for v in extra.values()):
            raise ValueError('PARLEY_HOSTED_EXTRA is a JSON object of objects: {"<provider>" or "<provider>:<model>": {...}}')
        for scope in extra:
            if scope.partition(":")[0] not in HOSTED_PROVIDERS:
                raise ValueError(f"PARLEY_HOSTED_EXTRA: '{scope[:40]}' does not start with a provider "
                                 f"({', '.join(HOSTED_PROVIDERS)})")


# The hosted providers (providers.PROVIDERS has what the brain knows about each); their settings are
# <name>_models, <name>_url and, except for ollama, <name>_api_key.
HOSTED_PROVIDERS = ("openai", "anthropic", "gemini", "moonshot", "openrouter", "ollama", "custom")

# Environment variable for each setting. Most are PARLEY_<NAME>; a few are shortened.
ENV_NAMES = {f.name: "PARLEY_" + f.name.upper() for f in fields(Settings)}

# The feature switches, as clients see them (welcome.features, /api/info)
FEATURES = ("hosted_models", "character_models", "tts", "stt", "summary", "auto_actions", "attitude")


def features(settings: Settings) -> dict:
    """Which features this server has switched on (stt: anything but "off")."""
    return {name: (settings.stt != "off") if name == "stt" else bool(getattr(settings, name)) for name in FEATURES}
ENV_NAMES.update(data_dir="PARLEY_DATA", user_name="PARLEY_USER")
# The usual names of the providers' keys, read when the PARLEY_ one is not set
# Settings that no longer exist, with what replaced them; ignored in settings.json (and the
# environment) so an older file still loads. retired_in() says which are set.
RETIRED = {"audio_max_age": "keep_hours (PARLEY_KEEP_HOURS)"}


def app_file(data_dir) -> Path:
    """What was changed in the studio's Settings page: {VARIABLE: value} (overrides.py)."""
    return Path(data_dir) / "overrides" / "overrides.json"


def read_app(data_dir) -> dict:
    try:
        stored = json.loads(app_file(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in stored.items() if isinstance(v, str)} if isinstance(stored, dict) else {}


def retired_in(env=None, data_dir=None) -> list[str]:
    """Notes on retired settings still set in the environment or <data_dir>/settings.json."""
    env = os.environ if env is None else env
    notes = []
    stored = {}
    if data_dir is not None:
        try:
            stored = json.loads((Path(data_dir) / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
    for name, now in RETIRED.items():
        var = "PARLEY_" + name.upper()
        where = [w for w, there in ((var, env.get(var, "") != ""),
                                    ("settings.json", isinstance(stored, dict) and name in stored)) if there]
        if where:
            notes.append(f"{' and '.join(where)}: {name} is no longer used; {now} replaces it")
    return notes


ENV_ALIASES = {"openai_api_key": "OPENAI_API_KEY", "anthropic_api_key": "ANTHROPIC_API_KEY",
               "gemini_api_key": "GEMINI_API_KEY", "moonshot_api_key": "MOONSHOT_API_KEY",
               "openrouter_api_key": "OPENROUTER_API_KEY"}
# The setting behind each variable, under either name
VAR_FIELDS = {**{var: name for name, var in ENV_NAMES.items()}, **{var: name for name, var in ENV_ALIASES.items()}}
