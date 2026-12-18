"""
The voice service: text-to-speech (Coqui TTS: XTTS-v2 and others) with a Voice Studio for
recording, importing and compiling voices. With a trainer running (ParleyTrainer, a
project of its own), it queues voices to be trained too.

Speech API (the first two are the plain interface most TTS clients call):
    GET  /voices                                          -> newline-separated voice names
    GET  /tts?text=..&voice=..&rate=..&volume=..&pitch=.. -> audio/wav
        rate   : -10..10 (speed 0.5x..1.5x)
        volume : 0..100
        pitch  : semitones, -12..12 (shifts pitch without changing speed)
      optional extras:
        model    : xtts | vits | fastspeech2 | any Coqui model name
                   (/voices takes model= too)
        vc       : openvoice | knnvc | freevc - which voice-conversion model gives a
                   "clone:" voice to a model that cannot clone by itself
        language : overrides --language for this request
        emotion  : a word for how to say it (happy, sad, whispering, ...), for "breeze:" voices;
                   the others ignore it
        spoken   : the text the voice should read, when the caller rewrote it itself
        rewrite  : 1 (default) reads a rewrite of `text` made for speaking (numbers, symbols
                   and abbreviations spelled out, markup and emoji dropped, dashes and
                   asides as pauses, acronyms as letters, a closing full stop); 0 reads
                   `text` as it is. Ignored when `spoken` is given.
      The WAV carries both texts as RIFF INFO metadata: INAM = the source text,
      ISBJ = the spoken text, IART = the voice, ICMT = JSON with every setting
      (source_text, spoken_text, voice, model, language, rate, volume, pitch, fx).
      The response headers X-Source-Text / X-Spoken-Text repeat them (URL-encoded).
    GET  /api/spoken?text=..[&language=..]               -> {"source_text", "spoken_text"}
    POST /vc?voice=..[&vc=..]   body: an audio file      -> audio/wav, re-voiced as `voice`

Voices = the model's built-in speakers, plus
    "clone: <file>.wav"  any .wav in the "voices" folder next to this script (or VOICES_DIR;
                         a 6-30 second clean sample is plenty), or in "samples"
    "trained: <name>"    an XTTS model fine-tuned in the Voice Studio (by the trainer)
and, with BREEZE=on (compose: PARLEY_BREEZE; breeze.py),
    "breeze: <name>"     Breeze 2 speaking like the clip <name>.wav. 503 while its model is
                         downloaded, or when the GPU has no room for it
and, only for the providers that are set up (hosted.py has the settings), hosted voices:
    "elevenlabs: <name>" "openai: <voice>" "gemini: <voice>" "<speech server>: <voice>"
    Each provider is also a model= of its own (no cloning). Their lines go through the
    same rewrite, rate/pitch/volume, fx, metadata and cache, need no GPU (they keep working
    while the trainer holds it), and their errors come back as 400 (voice or text refused),
    402 (out of credits), 429 (rate-limited), 502 (key refused, provider failed) or 504
    (no answer).

While the trainer has the GPU (studio.gpu_wanted) the speech models are unloaded and new local
speech is refused (503; cached lines and hosted voices still work):
    GET  /api/gpu          -> {"held", "by", "reason"}
    GET  /api/studio/gpu   -> what a training would find (anyone may ask): {"gpu": {"total_gb",
                           "free_gb", "speech_gb"} or null, "trainer", "hold"}

Trained voices for another Parley to copy (share.py; 404 unless SHARE_KEY is set, 403 without it in X-Share-Key).
A voice service with FOLLOW_URL and the same key copies them every minute:
    GET  /api/studio/shared                -> {"voices": [{"name", "saved", "files": {<file>: <bytes>},
                                              "recording"?: {"bytes", "changed"}}]}
    GET  /api/studio/shared/<name>/<file>  -> a file of voices/<name>/model/
    GET  /api/studio/shared/<name>.wav     -> the voice's recording, voices/<name>.wav

Voice Studio (web page: read a script line by line, compile, train, try it out):
    http://localhost:<port>/             on this machine
    https://<this machine>:<ui-port>/    from a phone or another computer - browsers
                                         only allow microphone access on https pages

Generated lines are cached on disk in the "cache" folder, so repeats are instant.
"""
import argparse
import ipaddress
import json
import os
import re
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

HERE = Path(__file__).resolve().parent
# The containers mount the voice folder's parts here. Outside a container (docs/MAC.md) the environment says where.
VOICES_DIR = Path(os.environ.get("VOICES_DIR") or HERE / "voices")
SAMPLES_DIR = HERE / "samples"      # recordings that come with the service; one of yours with the same name wins
CACHE_DIR = Path(os.environ.get("CACHE_DIR") or HERE / "cache")
CERT_DIR = Path(os.environ.get("CERTS_DIR") or HERE / "certs")
INDEX_HTML = HERE / "web" / "index.html"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", default="tts_models/multilingual/multi-dataset/xtts_v2",
                    help="default model: xtts, vits, fastspeech2 or a Coqui model name (see `tts --list_models`)")
parser.add_argument("--language", default="en", help="language code for multilingual models")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--ui-port", type=int, default=8766, help="https port for the Voice Studio (0 = off)")
parser.add_argument("--vc", default="openvoice", help="voice conversion model: openvoice, knnvc or freevc")
parser.add_argument("--preload", default="", help="comma-separated models to load at startup besides --model")
parser.add_argument("--max-loaded", type=int, help="how many models to keep in memory at once (default: what QUALITY gives, machine.py)")
parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default=os.environ.get("DEVICE") or "auto",
                    help="where the speech models run: auto (CUDA when there is a card, else the CPU), or mps for an "
                         "Apple silicon Mac's GPU (env DEVICE)")
args = parser.parse_args()

for folder in (VOICES_DIR, CACHE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

import overrides  # noqa: E402

changed_settings = overrides.apply()        # what the studio's Settings page changed, before anything reads it

import torch  # noqa: E402

import audio  # noqa: E402
import breeze  # noqa: E402
import engines as engines_module  # noqa: E402
import machine  # noqa: E402
import share  # noqa: E402
import spoken  # noqa: E402
from engines import Busy, Engines  # noqa: E402
from hosted import Hosted, ProviderError  # noqa: E402
from studio import Studio, StudioError  # noqa: E402

if args.cpu or args.device == "cpu":
    device = "cpu"
elif args.device == "mps":
    if not torch.backends.mps.is_available():
        sys.exit("--device mps: this machine has no Apple GPU that PyTorch can use")
    device = "mps"
else:
    device = "cuda" if torch.cuda.is_available() else "cpu"

# How many speech models this machine keeps, and where (QUALITY, compose: PARLEY_QUALITY)
try:
    reserve, setting = machine.reserve_gb(os.environ.get("GPU_RESERVE_GB")), os.environ.get("QUALITY") or "auto"
    gpu_gb, ram_gb = machine.gpu_total_gb(), machine.ram_total_gb()
    tier = machine.tier(setting, gpu_gb, ram_gb, reserve)
except ValueError as e:
    sys.exit(str(e))
keep = dict(machine.TIERS[tier])
if args.max_loaded:
    keep = {"loaded": args.max_loaded, "on_card": args.max_loaded}
if device == "cpu":
    keep["on_card"] = keep["loaded"]        # no card to park them off
quality = {"setting": setting.strip().lower(), "tier": tier, "gpu_gb": round(gpu_gb, 1), "ram_gb": round(ram_gb, 1),
           "reserve_gb": reserve, **keep}
print(f"Quality: {quality['setting']}{'' if tier == quality['setting'] else ' -> ' + tier} ({gpu_gb:.0f} GB GPU, {ram_gb:.0f} GB RAM): "
      f"up to {keep['loaded']} speech model(s), {'all on the processor' if device == 'cpu' else str(keep['on_card']) + ' on the GPU'}")
engines = Engines(
    model=args.model, language=args.language, device=device, voices_dir=VOICES_DIR, cache_dir=CACHE_DIR,
    vc=args.vc, max_loaded=keep["loaded"], on_card=keep["on_card"],
    # Hosted voices: only the providers whose keys (or SPEECH_SERVERS) are in the environment.
    hosted=Hosted.from_env(os.environ, reserved=[*engines_module.TTS_ALIASES, *engines_module.VC_ALIASES, breeze.KEY]),
    natural=breeze.Breeze(breeze.is_on(os.environ.get("BREEZE")), device, os.environ.get("TTS_HOME") or HERE / "models",
                          VOICES_DIR, CACHE_DIR / "voices" / "breeze", samples_dir=SAMPLES_DIR),
    samples_dir=SAMPLES_DIR,
)
studio = Studio(VOICES_DIR, engines, engines_module.LANGUAGES)

# Trained voices shared with another Parley (share.py): SHARE_KEY lets one with the same key copy ours
# (compose: PARLEY_VOICE_SHARE_KEY), FOLLOW_URL copies those of the voice service there (PARLEY_VOICE_FOLLOW).
SHARE_KEY = os.environ.get("SHARE_KEY", "").strip()
FOLLOW_URL = os.environ.get("FOLLOW_URL", "").strip()
follower = share.Follower(FOLLOW_URL, SHARE_KEY, VOICES_DIR, studio.install_model) if FOLLOW_URL and SHARE_KEY else None
if FOLLOW_URL and not SHARE_KEY:
    print("FOLLOW_URL is set without SHARE_KEY: no voices are copied (both machines need the same key).")


def follow_forever():
    while True:
        try:
            follower.step()
        except Exception as e:  # noqa: BLE001  (a look must never stop the service)
            print(f"[follow] {type(e).__name__}")
        time.sleep(share.EVERY)


# How long content is kept (KEEP_HOURS, compose: PARLEY_KEEP_HOURS; 0 = keep everything): cached
# lines, and the Voice Studio's training material (not its outputs).
try:
    KEEP_SECONDS = max(0.0, float(os.environ.get("KEEP_HOURS") or 4) * 3600)
except ValueError:
    print(f"KEEP_HOURS={os.environ.get('KEEP_HOURS')!r} is not a number of hours; keeping 4 h.")
    KEEP_SECONDS = 4 * 3600.0
SWEEP_EVERY = 600       # seconds


def sweep():
    try:
        removed = engines_module.sweep_cache(CACHE_DIR, KEEP_SECONDS)
        if removed:
            print(f"[cache] deleted {removed} cached line(s) older than {KEEP_SECONDS / 3600:g} h")
        studio.expire_training(KEEP_SECONDS)
        engines.breeze.prepare()        # clips that are new since the last time, and what deleted ones left
    except Exception as e:  # noqa: BLE001  (a sweep must never stop the service)
        print(f"[sweep] {type(e).__name__}: {e}")


def sweep_forever():
    while True:
        sweep()
        time.sleep(SWEEP_EVERY)

def own_lan_address():
    """This machine's address on the local network: the source address of the default route,
    asked of the kernel by connecting a UDP socket (which sends nothing)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))      # TEST-NET-1: routed like any outside address
            address = sock.getsockname()[0]
        return None if ipaddress.ip_address(address).is_loopback else address
    except OSError:
        return None


# Names this server may be reached by: TLS_HOSTS (ParleyServer.sh passes the LAN address and
# host name), else this machine's LAN address when the container shares the host's network.
# Used for the https certificate, the "open on your phone" link, and the Host check below.
LAN_HOSTS = [h.strip() for h in os.environ.get("TLS_HOSTS", "").split(",") if h.strip()] \
    or [a for a in [own_lan_address()] if a]
ALLOWED_HOSTS = {"localhost", *(h.lower() for h in LAN_HOSTS),
                 *(h.strip().lower() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip())}
MAX_UPLOAD = 40 * 1024 * 1024
MAX_IMPORT = 400 * 1024 * 1024  # a long recording to import; 45 minutes of CD-quality WAV fits
https_ready = False


def is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def lan_url():
    """The address a phone on the same network should open, if we know one."""
    if not https_ready:
        return None
    for host in LAN_HOSTS:
        if is_ip(host) and not ipaddress.ip_address(host).is_loopback and ":" not in host:
            return f"https://{host}:{args.ui_port}/"
    return None


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Handler(BaseHTTPRequestHandler):
    server_version = "ParleyVoice"
    timeout = 120  # seconds a connection may sit idle

    def log_message(self, fmt, *a):
        pass  # keep the console quiet

    # ---- plumbing ------------------------------------------------------------

    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError, TimeoutError):
            pass

    def _send_audio(self, data, headers=None):
        """WAV response that honours Range requests - Safari will not play media without them."""
        size, extra = len(data), {"Accept-Ranges": "bytes", "Cache-Control": "no-store",
                                  "Access-Control-Expose-Headers": "X-Source-Text, X-Spoken-Text", **(headers or {})}
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if not match or not (match.group(1) or match.group(2)):
            return self._send(200, data, "audio/wav", extra)
        if match.group(1):
            start = int(match.group(1))
            end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
        else:  # "bytes=-N": the last N bytes
            start, end = max(0, size - int(match.group(2))), size - 1
        if start > end or start >= size:
            return self._send(416, b"", "audio/wav", {"Content-Range": f"bytes */{size}"})
        extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        self._send(206, data[start:end + 1], "audio/wav", extra)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json", {"Cache-Control": "no-store"})

    def _body(self, limit=MAX_UPLOAD):
        try:
            length = int(self.headers.get("Content-Length") or 0)  # absent on a bodiless DELETE
        except ValueError:
            raise HttpError(400, "Bad Content-Length") from None
        if length > limit:
            raise HttpError(413, "That file is too large")
        return self.rfile.read(length) if length > 0 else b""

    def _json_body(self):
        data = self._body()
        try:
            obj = json.loads(data) if data else {}
        except ValueError:
            raise HttpError(400, "Invalid JSON") from None
        if not isinstance(obj, dict):
            raise HttpError(400, "Invalid JSON")
        return obj

    def _check_browser(self, api):
        """Refuse requests a hostile web page could trick a browser into sending.

        The studio holds recordings of someone's voice, so two cheap checks:
        writes must come from our own page (no cross-site form posts), and the
        studio API only answers on addresses we know to be ours, which stops
        DNS-rebinding pages from reading it. Plain clients (the brain, other
        programs, curl) send no Origin header and are not affected.
        """
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if self.command != "GET" and origin and urlsplit(origin).netloc != host:
            raise HttpError(403, "Cross-site request refused")
        if api:
            name = (urlsplit("//" + host).hostname or "").lower()
            if not (is_ip(name) or name in ALLOWED_HOSTS):
                raise HttpError(403, f"'{name}' is not an address this server knows itself by. Use its IP "
                                     f"address, or start it with ALLOWED_HOSTS={name}")

    def _handle(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        self.q = lambda name, default="": query.get(name, [default])[0]
        api = url.path.startswith("/api/")
        try:
            self._check_browser(api)
            for method, pattern, handler in ROUTES:
                if method == self.command:
                    match = re.fullmatch(pattern, url.path)
                    if match:
                        handler(self, *match.groups())
                        return
            raise HttpError(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            if isinstance(e, (HttpError, StudioError, ProviderError)):
                code = e.status
            elif isinstance(e, (Busy, breeze.NotReady)):
                code = 503
            elif isinstance(e, FileNotFoundError):
                code = 404
            elif isinstance(e, ValueError):
                code = 400
            else:
                code = 500
                print(f"[error] {self.command} {url.path}: {e!r}")
            if api:
                self._json({"error": str(e)}, code)
            else:
                self._send(code, str(e).encode("utf-8", "replace"), "text/plain; charset=utf-8")

    do_GET = do_POST = do_PUT = do_DELETE = _handle

    # ---- speech --------------------------------------------------------------

    def voices(self):
        names = engines.list_voices(self.q("model") or None)
        self._send(200, "\n".join(names).encode("utf-8"), "text/plain; charset=utf-8")

    def api_voices(self):
        self._json({"voices": engines.list_voices(self.q("model") or None)})

    def tts(self):
        source = self.q("text").strip()
        if not source:
            raise HttpError(400, "empty text")
        language = self.q("language") or engines.language
        # What the voice reads: the caller's own rewrite, the source as-is, or our rewrite.
        if self.q("spoken").strip():
            text = self.q("spoken").strip()
        elif self.q("rewrite", "1").lower() in ("0", "false", "no", "off"):
            text = source
        else:
            text = spoken.spoken_text(source, language)
            if not text:
                raise HttpError(400, "nothing to say: the text is only stage directions or markup")
        try:
            rate = int(float(self.q("rate", "0")))
            volume = int(float(self.q("volume", "100")))
            pitch = float(self.q("pitch", "0"))
        except ValueError:
            rate, volume, pitch = 0, 100, 0.0
        data = engines.synthesize(
            text, self.q("voice"), rate, volume, pitch,
            model=self.q("model") or None, vc=self.q("vc") or None, language=self.q("language") or None,
            fx=self.q("fx") or None, emotion=self.q("emotion") or None,
        )
        made = engines.made_by(self.q("voice"), self.q("model") or None)  # a hosted voice names its provider
        data = audio.with_metadata(data, {
            "source_text": source, "spoken_text": text, "voice": self.q("voice") or "(default)",
            "model": made["model"], "provider_model": made["provider_model"], "language": language,
            "rate": rate, "volume": volume, "pitch": pitch, "fx": self.q("fx") or None, "emotion": self.q("emotion") or None,
            "software": f"Parley voice service ({made['engine']})", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        if "Range" not in self.headers or self.headers["Range"].startswith("bytes=0-"):
            print(f"[tts] {self.q('voice') or '(default)'}: {text[:70]}")
        self._send_audio(data, {"X-Source-Text": quote(source), "X-Spoken-Text": quote(text)})

    def api_spoken(self):
        source = self.q("text")
        language = self.q("language") or engines.language
        self._json({"source_text": source, "spoken_text": spoken.spoken_text(source, language), "language": language})

    def vc(self):
        data = engines.convert(self._body(), self.q("voice"), self.q("vc") or None, self.q("fx") or None)
        print(f"[vc] {self.q('voice')}")
        self._send(200, data, "audio/wav")

    # ---- page ----------------------------------------------------------------

    def index(self):
        self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8", {"Cache-Control": "no-cache"})

    def api_info(self):
        info = engines.info()
        info.update(lan_url=lan_url(), https_port=args.ui_port if https_ready else None,
                    hosted_voices=engines.hosted.enabled,       # PARLEY_HOSTED_VOICES
                    keep_hours=KEEP_SECONDS / 3600,             # PARLEY_KEEP_HOURS (0 = always)
                    trainer=studio.trainer(), gpu_hold=gpu_hold.state(), quality=quality)
        if follower:
            info["follow"] = follower.state()      # FOLLOW_URL: where trained voices are copied from
        self._json(info)

    def _shared(self):
        allowed = share.allowed(SHARE_KEY, self.headers.get(share.HEADER))
        if allowed is None:
            raise HttpError(404, "not found")           # sharing is off: nothing to tell
        if not allowed:
            raise HttpError(403, f"Wrong or missing {share.HEADER}")

    def shared_list(self):
        self._shared()
        self._json(share.listing(VOICES_DIR))

    def shared_file(self, name, file):
        self._shared()
        self._send_shared(share.file_path(VOICES_DIR, name, file))

    def shared_recording(self, name):
        self._shared()
        self._send_shared(share.recording_path(VOICES_DIR, name))

    def _send_shared(self, path):
        if path is None:
            raise HttpError(404, "No such file")
        with open(path, "rb") as f:     # up to 2 GB: sent as it is read
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while chunk := f.read(1 << 20):
                    self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError, TimeoutError):
                pass

    def gpu_state(self):
        self._json(gpu_hold.state())

    def studio_gpu(self):
        """What a training would find on the GPU: the Voice Studio shows it before it starts one."""
        self._json({"gpu": engines.gpu_memory(), "trainer": studio.trainer(), "hold": gpu_hold.state()})

    def api_qr(self):
        url = lan_url()
        if not url:
            raise HttpError(404, "no LAN address known")
        try:
            import io

            import segno
        except ImportError:
            raise HttpError(404, "segno is not installed") from None
        buf = io.BytesIO()
        segno.make(url, error="m").save(buf, kind="svg", scale=6, border=2, dark="#000", light="#fff")
        self._send(200, buf.getvalue(), "image/svg+xml", {"Cache-Control": "no-store"})

    # ---- studio --------------------------------------------------------------

    def studio_list(self):
        self._json({"voices": studio.list()})

    def studio_create(self):
        body = self._json_body()
        self._json(studio.create(str(body.get("name", "")), str(body.get("language", "en")), str(body.get("script", ""))), 201)

    def studio_get(self, slug):
        self._json(studio.get(slug))

    def studio_delete(self, slug):
        self._body()
        studio.delete(slug)
        self._json({"ok": True})

    def take_put(self, slug, index):
        self._json(studio.save_take(slug, int(index), self._body()))

    def take_get(self, slug, index):
        self._send_audio(studio.take_path(slug, int(index)).read_bytes())

    def take_delete(self, slug, index):
        self._body()
        studio.delete_take(slug, int(index))
        self._json({"ok": True})

    def take_text(self, slug, index):
        self._json(studio.set_text(slug, int(index), self._json_body().get("text", "")))

    def takes_delete(self, slug):
        self._body()
        studio.delete_recordings(slug)
        self._json(studio.get(slug))

    def studio_import(self, slug):
        self._json(studio.import_audio(slug, self._body(MAX_IMPORT), self.q("name")), 202)

    def studio_import_cancel(self, slug):
        self._body()
        self._json(studio.cancel_import(slug))

    def trial_save(self, slug):
        self._body()
        self._json(studio.save_trial(slug))

    def trial_discard(self, slug):
        self._body()
        self._json(studio.discard_trial(slug))

    def studio_build(self, slug):
        self._body()
        self._json(studio.build(slug))
        threading.Thread(target=engines.breeze.prepare, daemon=True).start()     # its Breeze voice, with the new clip

    def train_start(self, slug):
        body = self._json_body()
        self._json(studio.train(slug, epochs=body.get("epochs", 10)))

    def train_status(self, slug):
        self._json({"training": studio.training_status(slug), "log": studio.training_log(slug)})

    def train_cancel(self, slug):
        self._body()
        studio.cancel_training(slug)
        self._json({"ok": True})


V = r"/api/studio/voices/([^/]+)"
ROUTES = [
    ("GET", r"/voices", Handler.voices),
    ("GET", r"/tts", Handler.tts),
    ("POST", r"/vc", Handler.vc),
    ("GET", r"/|/index\.html", Handler.index),
    ("GET", r"/api/info", Handler.api_info),
    ("GET", r"/api/gpu", Handler.gpu_state),
    ("GET", r"/api/spoken", Handler.api_spoken),
    ("GET", r"/api/voices", Handler.api_voices),
    ("GET", r"/api/qr\.svg", Handler.api_qr),
    ("GET", r"/api/studio/gpu", Handler.studio_gpu),
    ("GET", r"/api/studio/shared", Handler.shared_list),
    ("GET", r"/api/studio/shared/([^/]+)/([^/]+)", Handler.shared_file),
    ("GET", r"/api/studio/shared/([^/]+)\.wav", Handler.shared_recording),
    ("GET", r"/api/studio/voices", Handler.studio_list),
    ("POST", r"/api/studio/voices", Handler.studio_create),
    ("GET", V, Handler.studio_get),
    ("DELETE", V, Handler.studio_delete),
    ("PUT", V + r"/takes/(\d{1,4})", Handler.take_put),
    ("GET", V + r"/takes/(\d{1,4})\.wav", Handler.take_get),
    ("DELETE", V + r"/takes/(\d{1,4})", Handler.take_delete),
    ("POST", V + r"/takes/(\d{1,4})/text", Handler.take_text),
    ("DELETE", V + r"/takes", Handler.takes_delete),
    ("POST", V + r"/import", Handler.studio_import),
    ("DELETE", V + r"/import", Handler.studio_import_cancel),
    ("POST", V + r"/trial", Handler.trial_save),
    ("DELETE", V + r"/trial", Handler.trial_discard),
    ("POST", V + r"/build", Handler.studio_build),
    ("POST", V + r"/train", Handler.train_start),
    ("GET", V + r"/train", Handler.train_status),
    ("DELETE", V + r"/train", Handler.train_cancel),
]


class GpuHold:
    """Keeps the speech models off the GPU while the trainer wants it. It asks through its heartbeat
    (studio.gpu_wanted), so one that dies can't keep speech off: its heartbeat goes stale."""

    LOOK_EVERY = 2      # seconds; the trainer waits 5 before it measures the free memory

    def __init__(self):
        self.reason = None

    def state(self):
        return {"held": self.reason is not None, "by": "trainer" if self.reason else None, "reason": self.reason}

    def look(self):
        reason = studio.gpu_wanted()
        if reason == self.reason:
            return
        if reason:
            engines.reserve(f"{reason} - " + ("local voices are paused until it finishes; hosted voices still work"
                                              if engines.hosted else "new speech is paused until it finishes"))
            print(f"[gpu] lent to the trainer: {reason} (speech models unloaded)")
        else:
            engines.release()
            print("[gpu] the trainer is done with it; speech is back")
        self.reason = reason

    def watch(self):
        while True:
            try:
                self.look()
            except Exception as e:  # noqa: BLE001 - the next look may work
                print(f"[gpu] {type(e).__name__}: {e}")
            time.sleep(self.LOOK_EVERY)


gpu_hold = GpuHold()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # dropped connections are not worth a traceback


class TLSServer(Server):
    """HTTPS listener. The handshake runs in the per-connection thread, so a client
    that connects and then stalls cannot block everybody else."""

    def __init__(self, address, handler, context):
        self.context = context
        super().__init__(address, handler)

    def finish_request(self, request, client_address):
        request.settimeout(20)
        try:
            first = request.recv(1, socket.MSG_PEEK)
            if not first:
                return
            if first != b"\x16":  # not a TLS hello: someone typed http://
                self._redirect_to_https(request)
                return
            tls = self.context.wrap_socket(request, server_side=True)
        except OSError:  # includes ssl.SSLError, e.g. a browser rejecting our certificate
            return
        try:
            super().finish_request(tls, client_address)
        finally:
            tls.close()

    @staticmethod
    def _redirect_to_https(sock):
        data = b""
        while b"\r\n\r\n" not in data and len(data) < 8192:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        lines = data.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        host = next((ln.split(":", 1)[1].strip() for ln in lines[1:] if ln.lower().startswith("host:")), "")
        target = f"https://{host}{parts[1] if len(parts) > 1 else '/'}"
        if host and re.fullmatch(r"[\x21-\x7e]+", target):
            sock.sendall(f"HTTP/1.0 301 Moved Permanently\r\nLocation: {target}\r\nContent-Length: 0\r\n\r\n".encode("latin-1"))


def ensure_certificate():
    """Return (cert, key) paths, creating a self-signed pair on first run.

    Drop your own cert.pem / key.pem into the certs folder to use a real certificate.
    """
    cert, key = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
    if cert.is_file() and key.is_file():
        return cert, key
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    names = ["DNS:localhost", "IP:127.0.0.1"]
    for host in LAN_HOSTS:
        if is_ip(host):
            names.append(f"IP:{host}")
        elif re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?", host):
            names.append(f"DNS:{host}")
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
         "-keyout", str(key), "-out", str(cert), "-days", "825", "-subj", "/CN=Parley Voice Studio",
         "-addext", "subjectAltName=" + ",".join(dict.fromkeys(names)),
         "-addext", "extendedKeyUsage=serverAuth"],
        check=True, capture_output=True, timeout=60,
    )
    os.chmod(key, 0o600)
    return cert, key


def start_https():
    global https_ready
    if not args.ui_port:
        return
    try:
        cert, key = ensure_certificate()
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server = TLSServer((os.environ.get("UI_BIND_HOST", "127.0.0.1"), args.ui_port), Handler, context)
    except Exception as e:  # noqa: BLE001
        detail = e.stderr.decode("utf-8", "replace").strip() if isinstance(e, subprocess.CalledProcessError) else e
        print(f"https for the Voice Studio is off ({detail}). It still works at http://localhost:{args.port}/ on this machine.")
        return
    https_ready = True
    threading.Thread(target=server.serve_forever, daemon=True).start()


if __name__ == "__main__":
    gpu_hold.look()             # a voice may be training already: then nothing is loaded
    for name in filter(None, (n.strip() for n in [args.model, *args.preload.split(",")])):
        if not engines.busy:
            engines.load(name)
    threading.Thread(target=gpu_hold.watch, daemon=True).start()
    engines.breeze.start()      # downloads its model the first time; does nothing while it is off

    server = Server((os.environ.get("BIND_HOST", "127.0.0.1"), args.port), Handler)
    start_https()
    if KEEP_SECONDS:
        threading.Thread(target=sweep_forever, daemon=True).start()
    if follower:
        threading.Thread(target=follow_forever, daemon=True).start()
        print(f"Copying trained voices from {follower.source} every {share.EVERY} s (FOLLOW_URL)")
    print("Keeping cached lines and Voice Studio training material for "
          + (f"{KEEP_SECONDS / 3600:g} h" if KEEP_SECONDS else "ever (KEEP_HOURS=0)"))
    # An import's progress lives in memory, and a restart loads the speech models: a changed setting waits
    overrides.watch(changed_settings, lambda: not (studio.importing() or gpu_hold.state()["held"] or engines.lock.locked()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # `docker stop` should not have to wait
    print(f"Ready. {len(engines.list_voices())} voice(s). Serving on http://127.0.0.1:{args.port}/  (close this window to stop)")
    print(f"Voice Studio: http://localhost:{args.port}/" + (f"  |  from a phone: {lan_url()}" if lan_url() else ""))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
