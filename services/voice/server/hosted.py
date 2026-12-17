"""Hosted voices: text-to-speech from ElevenLabs, OpenAI and Google Gemini, and from OpenAI-compatible
speech servers on your own machines (openedai-speech, Kokoro-FastAPI, a Qwen-TTS server, ...). Their
lines go through the same /tts pipeline as the local models (engines.Engines.synthesize): the
spoken-text rewrite, rate, pitch, volume, voice changers, the WAV metadata and the disk cache.

A provider is on only when it is configured; with none, nothing changes:
    ELEVENLABS_API_KEY   ELEVENLABS_TTS_MODEL picks the model (default eleven_multilingual_v2)
    OPENAI_API_KEY       OPENAI_TTS_MODEL (default gpt-4o-mini-tts)
    GEMINI_API_KEY       GEMINI_TTS_MODEL (default gemini-2.5-flash-preview-tts)
    SPEECH_SERVERS       speech servers that need no key, separated by ";":
                             <name>=<url> [model=<model>] [voices=<voice>,<voice>,...]
                         e.g. "local=http://127.0.0.1:8000/v1; qwen=http://127.0.0.1:8088/v1 model=qwen3-tts".
                         The URL goes up to /v1 (a bare host:port gets /v1 added). Without voices= the
                         server's own list is asked for (GET /v1/audio/voices, then /v1/voices); a
                         server with neither gets OpenAI's six standard names.

Voices are "<provider>: <voice>":
    elevenlabs: <name>    the account's voices, by name; "elevenlabs: <voice id>" works too and
                          survives a rename. Two voices with one name are listed as "<name> (<id>)".
    openai: <voice>       alloy, ash, coral, ... (the list depends on OPENAI_TTS_MODEL)
    gemini: <voice>       Kore, Puck, Zephyr, ...
    <server>: <voice>     a speech server's voices
Each provider is also a model that cannot clone (/voices?model=openai, /tts?model=openai&voice=alloy).

Safety: only the configured providers are contacted, always with a timeout, and redirects are refused,
so a key never follows one to another host. Keys come from the environment only, travel in headers
(never in a URL) and are never logged or returned. Errors are this module's own sentences
(ProviderError, carrying the HTTP status this service answers with), never a provider's response body.

Standard library only; numpy and the audio module are imported only to decode audio.
"""
import base64
import binascii
import hashlib
import http.client
import json
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SAMPLE_RATE = 24000          # every hosted line comes out at this rate, like XTTS's
SPEAK_TIMEOUT = 30.0         # seconds a provider may take to connect, and between reads, for one line
LIST_TIMEOUT = 8.0           # ... for a voice list
LIST_TTL = 600.0             # seconds a fetched voice list is used before it is refreshed (in the background)
LIST_RETRY = 60.0            # seconds before a failed voice-list fetch is tried again
REFETCH_AFTER = 30.0         # an unknown voice name fetches the list again, at most this often
MAX_CHARS = 4000             # longest text sent in one request (OpenAI's limit is 4096)
MAX_BYTES = 32 * 1024 * 1024  # most a provider may send back

ON_WORDS = {"1", "true", "yes", "on"}
OFF_WORDS = {"0", "false", "no", "off", ""}
LOCAL_PREFIXES = {"clone", "trained", "trial", "breeze"}   # the local voices' prefixes: no speech server may take them
SERVER_NAME = re.compile(r"[a-z][a-z0-9_-]{0,23}")


class ProviderError(Exception):
    """A provider failed. `status` is what this service answers: 400 the voice or text was refused,
    402 out of credits, 429 rate-limited, 502 the key was refused or the provider failed, 504 no answer."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


# ---- HTTP ------------------------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect comes back as its own 3xx status instead of being followed (with the key)."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _why(reason):
    """A short, safe reason for a failed connection."""
    if isinstance(reason, TimeoutError):
        return "timed out"
    if isinstance(reason, ConnectionRefusedError):
        return "connection refused"
    if isinstance(reason, socket.gaierror):
        return "its host name doesn't resolve"
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "its certificate isn't trusted"
    if isinstance(reason, ssl.SSLError):
        return "the secure connection failed"
    if isinstance(reason, OSError) and reason.strerror:
        return reason.strerror.lower()
    return "the address can't be used" if isinstance(reason, str) else type(reason).__name__


def _request(who, method, url, *, headers, body=None, timeout):
    """One request -> (status, body bytes). An HTTP error status is returned like any other answer;
    getting no answer at all raises ProviderError (504)."""
    headers = {"User-Agent": "parley-voice-service", **headers}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        try:
            response = _OPENER.open(request, timeout=timeout)
            status = response.status
        except urllib.error.HTTPError as e:
            response, status = e, e.code
        with response:
            payload = response.read(MAX_BYTES + 1)
    except urllib.error.URLError as e:
        raise ProviderError(504, f"{who} isn't reachable ({_why(e.reason)}).") from None
    except TimeoutError:
        raise ProviderError(504, f"{who} didn't answer within {timeout:g} s.") from None
    except (OSError, http.client.HTTPException):
        raise ProviderError(502, f"{who}'s answer was cut off.") from None
    if len(payload) > MAX_BYTES:
        raise ProviderError(502, f"{who} sent more than {MAX_BYTES >> 20} MB.")
    return status, payload


def _json(payload):
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


def _dict(value):
    return value if isinstance(value, dict) else {}


def _pcm16(payload, sr):
    """Raw signed 16-bit little-endian mono samples -> (float32 audio, sample rate)."""
    import numpy as np

    n = len(payload) // 2 * 2
    return np.frombuffer(payload[:n], dtype="<i2").astype(np.float32) / 32768.0, sr


def _decoded(who, payload):
    """Any audio file ffmpeg reads (mp3, wav, ...) -> (float32 audio at SAMPLE_RATE, SAMPLE_RATE)."""
    import audio

    try:
        return audio.decode(payload, sr=SAMPLE_RATE, highpass=False), SAMPLE_RATE
    except audio.AudioError:
        raise ProviderError(502, f"{who} sent audio this service can't read.") from None


def _with_v1(url):
    """The API base: the URL as given, or with /v1 added when it is only a host (and port)."""
    url = url.strip().rstrip("/")
    return url + "/v1" if urllib.parse.urlsplit(url).path in ("", "/") else url


# ---- voice lists -------------------------------------------------------------------------------------

class _VoiceList:
    """A provider's voice list: fetched the first time it is needed, then refreshed in the background
    every LIST_TTL seconds. A failed fetch keeps the last list, says why once, and is retried after
    LIST_RETRY seconds; `error` holds it until a fetch works."""

    def __init__(self, who, fetch):
        self.who, self.fetch = who, fetch
        self.lock = threading.Lock()         # the fields below
        self.fetching = threading.Lock()     # one fetch at a time
        self.items = None                    # None until the first fetch has been tried
        self.error = None
        self.until = 0.0                     # monotonic time the list goes stale
        self.tried = 0.0                     # ... when a fetch last finished
        self.running = False

    def get(self, fresh=False):
        """The list ([] when no fetch has worked yet). fresh: fetch it again now, unless that was done
        in the last REFETCH_AFTER seconds (for a voice just added at the provider)."""
        now = time.monotonic()
        with self.lock:
            wait = self.items is None or (fresh and now - self.tried > REFETCH_AFTER)
            if not wait:
                if now >= self.until and not self.running:
                    self.running = True
                    threading.Thread(target=self._refresh, args=(now,), daemon=True).start()
                return self.items
        self._refresh(now)
        with self.lock:
            return self.items or []

    def failure(self):
        """The reason the list is empty, if a fetch failed: a fresh ProviderError, or None."""
        with self.lock:
            if self.items or self.error is None:
                return None
            return ProviderError(self.error.status, str(self.error))

    def _refresh(self, asked):
        with self.fetching:
            with self.lock:
                if self.tried > asked:          # another thread fetched it while this one waited
                    self.running = False
                    return
            try:
                items, error = self.fetch(), None
            except ProviderError as e:
                items, error = None, e
            except Exception:  # noqa: BLE001 - an odd answer must not stop the refreshes for good
                items, error = None, ProviderError(502, f"{self.who}'s voice list couldn't be read.")
            with self.lock:
                self.tried = time.monotonic()
                self.running = False
                if error is None:
                    self.items, self.error, self.until = items, None, self.tried + LIST_TTL
                    return
                if self.error is None or str(self.error) != str(error):
                    print(f"[hosted] {self.who}: no voice list: {error}")
                self.error, self.until = error, self.tried + LIST_RETRY
                if self.items is None:
                    self.items = []


def _voice_names(data):
    """Voice names from a speech server's list: {"voices": [...]} or a bare list, of names or of
    objects with an id / voice_id / name."""
    items = data.get("voices") if isinstance(data, dict) else data
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            item = item.get("id") or item.get("voice_id") or item.get("name") or ""
        name = " ".join(str(item).split()) if isinstance(item, (str, int)) else ""
        if name and name not in out:
            out.append(name)
    return out


# ---- providers -------------------------------------------------------------------------------------

class Provider:
    """One hosted provider or speech server. Subclasses set id, label, who, model and base, and give
    voices() and _speak(voice, text) -> (float32 audio, sample rate)."""

    id = label = who = model = base = ""
    kind = "hosted"
    default = ""

    def __repr__(self):  # never the key
        return f"{type(self).__name__}({self.id!r}, model={self.model!r})"

    def describe(self):
        """Its entry in /api/info's models."""
        return {"id": self.id, "label": f"{self.label} - {self.kind} ({self.model})", "loaded": True,
                "clones": False, "hosted": True}

    def cache_tag(self):
        """Part of a cached line's key: another model or address makes the line again."""
        return hashlib.sha1(f"{self.base}|{self.model}".encode("utf-8")).hexdigest()[:16]

    def voices(self):
        raise NotImplementedError

    def default_voice(self):
        voice = self.default or next(iter(self.voices()), "")
        if not voice:
            raise ValueError(f"{self.who} has no voices to pick from.")
        return voice

    def say(self, voice, text, speed=1.0):
        """Speak `text` -> (float32 audio, sample rate). Rate changes are done here (ffmpeg's atempo),
        the same way for every provider, since not all of them take a speed."""
        if len(text) > MAX_CHARS:
            raise ValueError(f"That text is too long for a hosted voice ({len(text)} characters; the most is {MAX_CHARS}).")
        wav, sr = self._speak(voice, text)
        if not len(wav):
            raise self._fail(502, f"{self.who} sent no audio.")
        if abs(speed - 1.0) >= 0.01:
            import audio

            wav = audio.ffmpeg_filter(wav, sr, f"atempo={speed:.3f}")
        return wav, sr

    def _speak(self, voice, text):
        raise NotImplementedError

    def _fail(self, status, message):
        print(f"[hosted] {message}")
        return ProviderError(status, message)

    def _generic(self, status):
        if status == 429:
            return self._fail(429, f"{self.who} is rate-limiting requests. Wait a moment and try again.")
        if 300 <= status < 400:
            return self._fail(502, f"{self.who} answered with a redirect (HTTP {status}), which this service doesn't follow.")
        if status >= 500:
            return self._fail(502, f"{self.who} had an error (HTTP {status}). Try again later.")
        return self._fail(502, f"{self.who} answered HTTP {status}.")


class ElevenLabs(Provider):
    id, label, who = "elevenlabs", "ElevenLabs", "ElevenLabs"
    BASE = "https://api.elevenlabs.io/v1"
    VOICE_ID = re.compile(r"[A-Za-z0-9]{20}")

    def __init__(self, key, model="", base=BASE):
        self._key = key
        self.model = model or "eleven_multilingual_v2"
        self.base = base.rstrip("/")
        self._list = _VoiceList(self.who, self._fetch_voices)

    def _headers(self, accept="application/json"):
        return {"xi-api-key": self._key, "Accept": accept}

    def _fetch_voices(self):
        status, payload = _request(self.who, "GET", f"{self.base}/voices", headers=self._headers(), timeout=LIST_TIMEOUT)
        if status != 200:
            raise self._error(status, payload)
        entries = []
        for v in _dict(_json(payload)).get("voices") or []:
            vid = str(_dict(v).get("voice_id") or "").strip()
            if vid:
                entries.append((" ".join(str(v.get("name") or "").split()) or vid, vid))
        counts = {}
        for name, _ in entries:
            counts[name.lower()] = counts.get(name.lower(), 0) + 1
        shown = [(f"{name} ({vid})" if counts[name.lower()] > 1 else name, vid) for name, vid in entries]
        return sorted(shown, key=lambda e: e[0].lower())

    def voices(self):
        return [name for name, _ in self._list.get()]

    def _voice_id(self, voice):
        """A listed name (any case), "<name> (<id>)" or a voice id -> the voice id."""
        m = re.fullmatch(r".*\(([A-Za-z0-9]{16,40})\)", voice)
        if m:
            return m.group(1)
        for fresh in (False, True):
            items = self._list.get(fresh=fresh)
            found = next((vid for name, vid in items if name.lower() == voice.lower() or vid == voice), None)
            if found:
                return found
            if self.VOICE_ID.fullmatch(voice):
                return voice
        failure = self._list.failure()
        if failure:
            raise failure
        raise ValueError(f"ElevenLabs has no voice called '{voice}' on this account (/voices?model=elevenlabs lists them).")

    def _speak(self, voice, text):
        vid = self._voice_id(voice)
        url = f"{self.base}/text-to-speech/{urllib.parse.quote(vid, safe='')}?output_format=mp3_44100_128"
        status, payload = _request(self.who, "POST", url, headers=self._headers("audio/mpeg"),
                                   body={"text": text, "model_id": self.model}, timeout=SPEAK_TIMEOUT)
        if status != 200:
            raise self._error(status, payload, voice)
        return _decoded(self.who, payload)

    def _error(self, status, payload, voice=None):
        detail = _dict(_json(payload)).get("detail")
        code = str(detail.get("status") or "") if isinstance(detail, dict) else ""
        if code == "quota_exceeded" or status == 402:
            return self._fail(402, "ElevenLabs is out of credits (quota exceeded). Top up in the ElevenLabs dashboard, or pick another voice.")
        if code == "invalid_api_key":
            return self._fail(502, "ElevenLabs rejected the API key: ELEVENLABS_API_KEY is invalid or revoked.")
        if code in ("missing_permissions", "missing_permission"):
            return self._fail(502, "The ElevenLabs API key is missing a permission: it needs text to speech, and voices (read) for the voice list.")
        if code == "detected_unusual_activity":
            return self._fail(502, "ElevenLabs has blocked this key for unusual activity. Check the account in the ElevenLabs dashboard.")
        if code in ("too_many_requests", "system_busy", "concurrent_limit_exceeded"):
            return self._generic(429)
        if voice and (code == "voice_not_found" or status == 404):
            return self._fail(400, f"ElevenLabs has no voice '{voice}' on this account.")
        if status in (401, 403):
            return self._fail(502, f"ElevenLabs refused the request (HTTP {status}): the API key may be invalid, out of credits or missing a permission.")
        if status in (400, 422):
            return self._fail(400, f"ElevenLabs refused the request (HTTP {status}). Check the voice and the text.")
        return self._generic(status)


class OpenAI(Provider):
    id, label, who = "openai", "OpenAI", "OpenAI"
    BASE = "https://api.openai.com/v1"
    VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse", "marin", "cedar"]
    TTS1_VOICES = ["alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]   # tts-1 and tts-1-hd
    default = "alloy"

    def __init__(self, key, model="", base=BASE):
        self._key = key
        self.model = model or "gpt-4o-mini-tts"
        self.base = base.rstrip("/")

    def voices(self):
        return list(self.TTS1_VOICES if self.model.startswith("tts-1") else self.VOICES)

    def _speak(self, voice, text):
        voice = voice.lower() if voice.lower() in self.VOICES else voice
        status, payload = _request(self.who, "POST", f"{self.base}/audio/speech",
                                   headers={"Authorization": f"Bearer {self._key}", "Accept": "*/*"},
                                   body={"model": self.model, "voice": voice, "input": text, "response_format": "pcm"},
                                   timeout=SPEAK_TIMEOUT)
        if status != 200:
            raise self._error(status, payload, voice)
        return _pcm16(payload, SAMPLE_RATE)     # "pcm": 24 kHz, 16-bit, mono, no header

    def _error(self, status, payload, voice):
        err = _dict(_dict(_json(payload)).get("error"))
        code, param = str(err.get("code") or ""), str(err.get("param") or "")
        message = str(err.get("message") or "").lower()
        if code == "insufficient_quota" or status == 402:
            return self._fail(402, "The OpenAI account is out of quota or credits. Check its billing, or pick another voice.")
        if code == "invalid_api_key" or status == 401:
            return self._fail(502, "OpenAI rejected the API key: OPENAI_API_KEY is invalid or revoked.")
        if status == 403:
            return self._fail(502, f"OpenAI refused the request (HTTP 403): the key may lack access to {self.model}, or the region isn't supported.")
        if code == "model_not_found" or status == 404:
            return self._fail(502, f"OpenAI has no model '{self.model}' for this key. Set OPENAI_TTS_MODEL to a speech model (gpt-4o-mini-tts, tts-1, tts-1-hd).")
        if status in (400, 422) and (param == "voice" or "voice" in message):
            return self._fail(400, f"OpenAI has no voice '{voice}' for {self.model}.")
        if status in (400, 422):
            return self._fail(400, f"OpenAI refused the request (HTTP {status}). Check the voice and the text.")
        return self._generic(status)


class Gemini(Provider):
    id, label, who = "gemini", "Gemini", "Gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta"
    VOICES = ["Achernar", "Achird", "Algenib", "Algieba", "Alnilam", "Aoede", "Autonoe", "Callirrhoe", "Charon",
              "Despina", "Enceladus", "Erinome", "Fenrir", "Gacrux", "Iapetus", "Kore", "Laomedeia", "Leda",
              "Orus", "Puck", "Pulcherrima", "Rasalgethi", "Sadachbia", "Sadaltager", "Schedar", "Sulafat",
              "Umbriel", "Vindemiatrix", "Zephyr", "Zubenelgenubi"]
    default = "Kore"

    def __init__(self, key, model="", base=BASE):
        self._key = key
        self.model = model or "gemini-2.5-flash-preview-tts"
        self.base = base.rstrip("/")

    def voices(self):
        return list(self.VOICES)

    def _speak(self, voice, text):
        name = next((v for v in self.VOICES if v.lower() == voice.lower()), voice)
        body = {"contents": [{"parts": [{"text": text}]}],
                "generationConfig": {"responseModalities": ["AUDIO"],
                                     "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": name}}}}}
        url = f"{self.base}/models/{urllib.parse.quote(self.model, safe='')}:generateContent"
        status, payload = _request(self.who, "POST", url, headers={"x-goog-api-key": self._key, "Accept": "application/json"},
                                   body=body, timeout=SPEAK_TIMEOUT)
        if status != 200:
            raise self._error(status, payload, voice)
        data = _dict(_json(payload))
        candidates = data.get("candidates")
        first = _dict(candidates[0]) if isinstance(candidates, list) and candidates else {}
        for part in _dict(first.get("content")).get("parts") or []:
            inline = _dict(_dict(part).get("inlineData") or _dict(part).get("inline_data"))
            if not inline.get("data"):
                continue
            try:
                raw = base64.b64decode(inline["data"])
            except (binascii.Error, ValueError, TypeError):
                raise self._fail(502, "Gemini sent audio this service can't read.") from None
            mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
            if mime and "l16" not in mime.lower() and "pcm" not in mime.lower():
                return _decoded(self.who, raw)
            rate = re.search(r"rate=(\d+)", mime)          # "audio/L16;codec=pcm;rate=24000"
            return _pcm16(raw, int(rate.group(1)) if rate else SAMPLE_RATE)
        reason = _dict(data.get("promptFeedback")).get("blockReason") or first.get("finishReason") or ""
        reason = reason if isinstance(reason, str) and re.fullmatch(r"[A-Z_]{1,40}", reason) else ""
        raise self._fail(502, f"Gemini sent no audio{f' ({reason})' if reason else ''}. Check that {self.model} is a speech model.")

    def _error(self, status, payload, voice):
        err = _dict(_dict(_json(payload)).get("error"))
        message = str(err.get("message") or "").lower()
        reasons = {str(_dict(d).get("reason") or "") for d in err.get("details") or [] if isinstance(d, dict)}
        if "API_KEY_INVALID" in reasons or "api key not valid" in message or "api key expired" in message:
            return self._fail(502, "Gemini rejected the API key: GEMINI_API_KEY is invalid or expired.")
        if status in (401, 403):
            return self._fail(502, f"Gemini refused the request (HTTP {status}): the key may lack access to {self.model}.")
        if status == 402:
            return self._fail(402, "The Gemini account needs billing set up for this. Check it in Google AI Studio, or pick another voice.")
        if status == 429:
            return self._fail(429, "Gemini is rate-limiting requests, or the key's quota is used up. Wait a moment, or check the quota in Google AI Studio.")
        if status == 404:
            return self._fail(502, f"Gemini has no model '{self.model}'. Set GEMINI_TTS_MODEL to a speech model (for example gemini-2.5-flash-preview-tts).")
        if status == 400 and "voice" in message:
            return self._fail(400, f"Gemini has no voice '{voice}'.")
        if status == 400:
            return self._fail(400, "Gemini refused the request (HTTP 400). Check the voice and the text.")
        return self._generic(status)


class SpeechServer(Provider):
    """An OpenAI-compatible speech server that needs no key (POST <url>/audio/speech)."""

    kind = "speech server"
    STANDARD = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]   # what openedai-speech and most others map

    def __init__(self, name, url, model="", voices=None):
        self.id = self.label = name
        self.who = f"The speech server '{name}'"
        self.base = _with_v1(url)
        self.model = model or "tts-1"
        self._fixed = list(voices or [])
        self._list = None if self._fixed else _VoiceList(self.who, self._fetch_voices)

    def voices(self):
        return list(self._fixed) if self._fixed else self._list.get()

    def _fetch_voices(self):
        for path in ("/audio/voices", "/voices"):      # Kokoro-FastAPI style, then Qwen-TTS style
            status, payload = _request(self.who, "GET", self.base + path, headers={"Accept": "application/json"},
                                       timeout=LIST_TIMEOUT)
            names = _voice_names(_json(payload)) if status == 200 else []
            if names:
                return names
        return list(self.STANDARD)

    def _speak(self, voice, text):
        status, payload = _request(self.who, "POST", f"{self.base}/audio/speech", headers={"Accept": "*/*"},
                                   body={"model": self.model, "voice": voice, "input": text, "response_format": "mp3"},
                                   timeout=SPEAK_TIMEOUT)
        if status != 200:
            raise self._error(status, payload, voice)
        return _decoded(self.who, payload)

    def _error(self, status, payload, voice):
        if status in (400, 422):
            return self._fail(400, f"{self.who} refused the request (HTTP {status}). Check the voice ('{voice}') and the model ('{self.model}').")
        if status == 404:
            return self._fail(502, f"{self.who} has no /audio/speech under its URL. SPEECH_SERVERS wants the address up to /v1.")
        if status in (401, 403):
            return self._fail(502, f"{self.who} wants a key (HTTP {status}); speech servers are used without one.")
        return self._generic(status)


# ---- the set of providers ----------------------------------------------------------------------------

# model id -> (class, its key's variable, its model's variable)
VENDORS = {
    "elevenlabs": (ElevenLabs, "ELEVENLABS_API_KEY", "ELEVENLABS_TTS_MODEL"),
    "openai": (OpenAI, "OPENAI_API_KEY", "OPENAI_TTS_MODEL"),
    "gemini": (Gemini, "GEMINI_API_KEY", "GEMINI_TTS_MODEL"),
}


def parse_servers(text, taken=()):
    """SPEECH_SERVERS -> ([SpeechServer], [problem]). Problems name the entry, never its URL."""
    servers, problems, seen = [], [], set(taken)
    for number, entry in enumerate((e for e in re.split(r"[;\n]+", text or "") if e.strip()), 1):
        first, *options = entry.split()
        name, sep, url = first.partition("=")
        name = name.strip().lower()
        if not sep or not SERVER_NAME.fullmatch(name):
            problems.append(f"entry {number} is not <name>=<url> with a short name (letters, digits, - and _)")
            continue
        if name in seen:
            problems.append(f"'{name}' is already taken by another provider or model")
            continue
        parts = urllib.parse.urlsplit(url.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            problems.append(f"'{name}' needs an http:// or https:// URL")
            continue
        settings, bad = {}, []
        for option in options:
            key, sep, value = option.partition("=")
            if sep and key in ("model", "voices"):
                settings[key] = value
            else:
                bad.append(key[:20])
        if bad:
            problems.append(f"'{name}' has an unknown option ({', '.join(bad)}); the options are model= and voices=")
            continue
        voices = [v.strip() for v in settings.get("voices", "").split(",") if v.strip()]
        servers.append(SpeechServer(name, url, settings.get("model", "").strip(), voices))
        seen.add(name)
    return servers, problems


class Hosted:
    """The configured providers, by model id, in a fixed order: ElevenLabs, OpenAI, Gemini, then the
    speech servers as listed."""

    def __init__(self, providers=(), enabled=True):
        self.providers = {p.id: p for p in providers}
        self.enabled = enabled          # HOSTED_VOICES (PARLEY_HOSTED_VOICES): off offers none

    @classmethod
    def from_env(cls, env, reserved=()):
        """The providers the environment sets up. `reserved`: model names a speech server can't take.
        Nothing unless HOSTED_VOICES is on (off by default: the text of every line goes to the provider)."""
        switch = (env.get("HOSTED_VOICES") or "off").strip().lower()
        if switch not in ON_WORDS:
            if switch not in OFF_WORDS:
                print(f"[hosted] HOSTED_VOICES={switch[:20]!r} is neither on nor off; hosted voices stay off.")
            keyed = [kind.label for kind, key_name, _ in VENDORS.values() if (env.get(key_name) or "").strip()]
            if keyed or (env.get("SPEECH_SERVERS") or "").strip():
                print("Hosted voices: off (PARLEY_HOSTED_VOICES); "
                      + (f"the keys set for {', '.join(keyed)} are not used" if keyed else "the speech servers are not used"))
            return cls(enabled=False)
        providers = []
        for kind, key_name, model_name in VENDORS.values():
            key = (env.get(key_name) or "").strip()
            if key:
                providers.append(kind(key, (env.get(model_name) or "").strip()))
        taken = set(VENDORS) | LOCAL_PREFIXES | {str(r).lower() for r in reserved}
        servers, problems = parse_servers(env.get("SPEECH_SERVERS") or "", taken)
        for problem in problems:
            print(f"[hosted] SPEECH_SERVERS: {problem}; skipped.")
        hosted = cls(providers + servers)
        if hosted:
            print("Hosted voices: " + ", ".join(f"{p.id} ({p.model})" for p in hosted.providers.values())
                  + ". Their lines go to those providers.")
        return hosted

    def __bool__(self):
        return bool(self.providers)

    def models(self):
        return [p.describe() for p in self.providers.values()]

    def is_model(self, name):
        name = (name or "").strip().lower()
        return name in self.providers or name in VENDORS

    def provider(self, name):
        """The provider for a model name. Raises ValueError for one that isn't set up."""
        name = (name or "").strip().lower()
        if name in self.providers:
            return self.providers[name]
        if name in VENDORS:
            kind, key_name, _ = VENDORS[name]
            if not self.enabled:
                raise ValueError("Hosted voices are off on this server (PARLEY_HOSTED_VOICES=on turns them on).")
            raise ValueError(f"{kind.label} voices need {key_name} in the voice service's environment.")
        raise ValueError(f"Unknown model '{name}'.")

    def voices(self, model=None):
        """"<provider>: <voice>" names: one provider's, or all of them."""
        chosen = [self.provider(model)] if model else list(self.providers.values())
        return [f"{p.id}: {v}" for p in chosen for v in p.voices()]

    def route(self, voice, model=None):
        """(provider, its voice name) when a hosted voice speaks this line, else None (a local model).
        The voice's prefix decides; a hosted `model` with an unprefixed voice (or none) works too."""
        voice = (voice or "").strip()
        model = (model or "").strip().lower()
        prefix, sep, rest = voice.partition(":")
        prefix = prefix.strip().lower() if sep else ""
        if prefix and self.is_model(prefix):
            provider = self.provider(prefix)
            if model and model != prefix and self.is_model(model):
                raise ValueError(f"'{voice}' is not one of {self.provider(model).label}'s voices.")
            return provider, rest.strip() or provider.default_voice()
        if model and self.is_model(model):
            provider = self.provider(model)
            if prefix:
                raise ValueError(f"{provider.label} can't speak '{voice}'; pick one of its own voices (/voices?model={provider.id}).")
            return provider, voice or provider.default_voice()
        return None
