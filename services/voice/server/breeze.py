"""Breeze 2: the most natural of the local voices. It copies the speaker of a clip, takes directions
("whispering very softly") and needs no training. Numpy and the standard library; the model itself runs in
breeze_worker.py, a process of its own around audio.cpp's library (the image has it in LIBRARY).

Off unless BREEZE is on (compose: PARLEY_BREEZE): its weights are for non-commercial use only, it is a 5 GB
download and it takes 4.3 GB of GPU memory. It speaks English and Chinese.

    breeze: <name>      speaks like the clip voices/<name>.wav, the one that clone: <name>.wav uses

What it needs besides the clip is made once and kept:
  * the model file, downloaded in the background when the service starts with BREEZE on (state());
  * a reference per clip: an excerpt of up to REFERENCE_SECONDS with its words, which Whisper writes down
    (on the CPU; about 10 s). prepare() does it ahead for every clip, or the clip's first line does.

Measured on an RTX 4070 Ti SUPER, 2026-12-13: 4 to 11 s to start (its file from the disk cache, or from an
SSD), then 0.2 to 1.2 s a sentence, faster than it plays.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import audio
import machine

PREFIX = "breeze: "
KEY = "breeze"
LABEL = "Breeze 2 - most natural, copies a clip, English and Chinese"
LANGUAGES = ("en", "zh")

LIBRARY = os.environ.get("AUDIOCPP_LIB", "/opt/audiocpp/libaudiocpp.so")
REVISION = "d10b30545a7488e023baf7e34833c26a431734d7"
URL = f"https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/{REVISION}/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf"
FILE, SIZE = "breeze-tts-2-q8_0.gguf", 5079670336
SHA256 = "b17b89b1c21107c44e8d556ab0a856d7acd06bdd0c914e68e0e57f6e33f555a3"
VERSION = "breeze-tts-2-q8_0|2"     # in the cache keys: change it when lines and references should be made again

TAKES_GB, GPU_GB = 4.3, 4.7         # what it takes, and what must be free to start it
START_SECONDS, LINE_SECONDS = 120, 90
REFERENCE_SECONDS = 14.0
SEED = 7                            # one seed, so a line sounds the same each time it is made

# How an emotion (a reply's [tag], the emotion= of /tts) is asked for. These wordings were listened to
# on 2026-12-13; the plain one is for lines without an emotion.
PLAIN = "Speak casually and naturally, like chatting with a close friend."
MOODS = {
    "happy": "Happy and warm, smiling while speaking.",
    "sad": "Sad and quiet, voice a little unsteady, holding back tears.",
    "angry": "Angry and hurt, raised voice, sharp and firm.",
    "surprised": "Surprised, catching the breath, voice a little higher.",
    "worried": "Worried and tense, speaking a little quieter.",
    "playful": "Playful and teasing, with a grin in the voice.",
    "tender": "Tender and gentle, soft and close.",
    "laughing": "Delighted and amused, laughing while speaking.",
    "whispering": "Whispering very softly, so as not to be heard.",
}
SAME = {"laugh": "laughing", "laughs": "laughing", "chuckles": "laughing", "chuckling": "laughing", "giggles": "laughing",
        "giggling": "laughing", "amused": "laughing", "whisper": "whispering", "whispers": "whispering", "whispered": "whispering",
        "excited": "happy", "cheerful": "happy", "crying": "sad", "furious": "angry", "nervous": "worried", "scared": "worried",
        "teasing": "playful", "gentle": "tender", "soft": "tender", "softly": "tender", "shocked": "surprised"}
SOUNDS = {"laughing": "(laugh) ", "sigh": "(sigh) ", "sighs": "(sigh) ", "sighing": "(sigh) "}


class NotReady(Exception):
    """Breeze can't speak right now; the message says why."""


def is_on(value):
    """BREEZE as a switch. Anything but on or off is off, and said in the log."""
    word = (value or "off").strip().lower()
    if word in ("on", "1", "true", "yes"):
        return True
    if word not in ("off", "0", "false", "no"):
        print(f"[breeze] BREEZE={word[:20]!r} is neither on nor off; Breeze stays off.")
    return False


def direction(emotion):
    """An emotion word -> (the instruction, how firmly it is followed, a sound in front of the text)."""
    word = "".join(c for c in (emotion or "").lower() if c.isalpha() or c == " ").strip()[:30]
    mood = SAME.get(word, word)
    if mood in ("", "neutral", "calm"):
        return PLAIN, 1.0, ""
    return MOODS.get(mood) or f"Sounding {mood}.", 1.4, SOUNDS.get(mood, "")


def excerpt(x, sr):
    """The part of a clip to copy the speaker from: the longest stretch of whole phrases (from one pause
    to another) that fits in REFERENCE_SECONDS. More of the voice makes a closer copy."""
    limit = int((REFERENCE_SECONDS + 0.5) * sr)         # split_speech leaves a little air around its cuts
    if len(x) <= limit:
        return x
    parts = audio.split_speech(x, sr, max_seconds=REFERENCE_SECONDS) or [(0, limit)]
    runs = [(a, b) for i, (a, _) in enumerate(parts) for _, b in parts[i:] if b - a <= limit] or [(0, limit)]
    start, end = max(runs, key=lambda run: run[1] - run[0])
    return x[int(start):int(end)]


def library_path():
    """Where the CUDA libraries are that PyTorch brings along: audio.cpp's uses the same."""
    found = [p for base in sys.path for p in glob.glob(os.path.join(base, "nvidia", "*", "lib"))]
    return ":".join(dict.fromkeys([*found, *filter(None, [os.environ.get("LD_LIBRARY_PATH")])]))


def _pipe_read(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError
    return data


class Process:
    """The running model (engines.py keeps it in its pool, like the others). One line at a time."""

    sample_rate = 24000
    autoregressive = True
    parks = False                   # it can't wait in RAM: it is ended, and started again

    def __init__(self, command, env=None):
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        try:
            self._answer(START_SECONDS)
        except Exception:
            self.close()
            raise

    def _answer(self, seconds):
        """The worker's next answer: its header, and the audio when there is some."""
        timer = threading.Timer(seconds, self.child.kill)       # a blocking read can't time out by itself
        timer.start()
        try:
            head = json.loads(self.child.stdout.readline() or b"null")
            if head is None:
                raise EOFError
            body = _pipe_read(self.child.stdout, head.get("bytes", 0))
        except (EOFError, OSError, ValueError):
            self.close()
            raise RuntimeError("Breeze stopped unexpectedly; the next line starts it again") from None
        finally:
            timer.cancel()
        if "error" in head:
            raise RuntimeError(f"Breeze: {head['error']}")
        return head, body

    @property
    def alive(self):
        return self.child.poll() is None

    def say(self, text, reference, words, instruction, guidance, seed):
        job = {"text": text, "wav": str(reference), "reference_text": words,
               "options": {"instruct": instruction, "guidance_scale": guidance, "seed": seed}}
        try:
            self.child.stdin.write(json.dumps(job).encode() + b"\n")
            self.child.stdin.flush()
        except OSError:
            self.close()
            raise RuntimeError("Breeze stopped unexpectedly; the next line starts it again") from None
        head, body = self._answer(LINE_SECONDS)
        self.sample_rate = int(head["rate"])
        return np.frombuffer(body, dtype=np.float32).copy()

    def close(self):
        """End it. When this returns, its GPU memory is free."""
        self.child.kill()
        self.child.wait()
        for pipe in (self.child.stdin, self.child.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class Breeze:
    """Whether Breeze can speak here, and what it needs on disk."""

    def __init__(self, on=False, device="cuda", models_dir="/models", voices_dir=".", keep_dir=".", library=None,
                 samples_dir=None):
        self.on = on
        self.voices_dir = Path(voices_dir)
        self.samples_dir = samples_dir              # recordings that come with the service (audio.clips)
        self.model = Path(models_dir) / "breeze" / FILE
        self.keep = Path(keep_dir)                  # the references
        self.library = library or LIBRARY
        self.lock = threading.Lock()                # one reference is made at a time
        self.preparing = threading.Lock()
        self.progress = None                        # 0..1 while the model is downloaded
        self.error = None
        # audio.cpp's backend: Metal on a Mac (Apple silicon; whatever device PyTorch uses), else CUDA
        self.backend = "metal" if sys.platform == "darwin" else "cuda"
        if on and self.backend == "cuda" and device != "cuda":
            self.error = "Breeze needs an NVIDIA GPU."
        elif on and not os.path.isfile(self.library):
            self.error = ("Breeze isn't in this image: it needs 64-bit Intel or AMD and a PyTorch for CUDA 12 or 13."
                          if self.backend == "cuda" else f"Breeze needs audio.cpp's Metal library, and {self.library} isn't there (AUDIOCPP_LIB).")

    # ---- state ---------------------------------------------------------------

    @property
    def ready(self):
        return self.on and not self.error and self.progress is None and self.model.is_file()

    def state(self):
        """For /api/info: {"on", "state": off | failed | downloading | ready, "progress", "error"}."""
        word = "off" if not self.on else "failed" if self.error else "ready" if self.ready else "downloading"
        return {"on": self.on, "state": word, "progress": self.progress if word == "downloading" else None, "error": self.error}

    def check(self):
        """Raise NotReady (or ValueError when it is off) unless a line can be spoken."""
        if not self.on:
            raise ValueError("Breeze voices are off on this server (PARLEY_BREEZE=on turns them on).")
        if self.error:
            raise NotReady(self.error)
        if not self.ready:
            raise NotReady(f"Breeze is still being downloaded ({round(100 * (self.progress or 0))} %).")

    # ---- the model file ------------------------------------------------------

    def start(self, background=True):
        """Download the model if it is missing, then prepare the clips there are."""
        if not self.on or self.error:
            if self.error:
                print(f"[breeze] {self.error}")
            return
        if not self.model.is_file():
            self.progress = 0.0
        if background:
            threading.Thread(target=self._setup, daemon=True, name="breeze").start()
        else:
            self._setup()

    def _setup(self):
        try:
            if not self.model.is_file():
                self._download()
            self.progress = None
        except Exception as e:  # noqa: BLE001
            self.progress, self.error = None, f"Breeze could not be downloaded: {e}. Restart the voice service to try again."
            print(f"[breeze] {self.error}")
            return
        self.prepare()

    def _download(self, url=URL, size=SIZE, sha256=SHA256):
        """Fetch the model, going on where an earlier try stopped. Only a file with the right checksum
        gets its name."""
        self.model.parent.mkdir(parents=True, exist_ok=True)
        part = self.model.with_suffix(".part")
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        if shutil.disk_usage(self.model.parent).free < size - have + 2**30:
            raise RuntimeError(f"it needs {size / 2**30:.0f} GB of free disk space")
        print(f"[breeze] downloading {FILE} ({size / 2**30:.1f} GB) to {self.model.parent}")
        for attempt in range(5):
            try:
                if have < size:
                    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                    with urllib.request.urlopen(request, timeout=60) as answer:
                        if have and answer.status != 206:       # it sends everything again
                            have = 0
                        with open(part, "r+b" if have else "wb") as f:
                            f.seek(have)
                            while block := answer.read(2**20):
                                f.write(block)
                                have += len(block)
                                self.progress = min(0.99, have / size)
                if have >= size:
                    break
            except (OSError, urllib.error.URLError) as e:       # HTTP errors are OSErrors too
                if attempt == 4:
                    raise RuntimeError(getattr(e, "reason", None) or type(e).__name__) from None
                time.sleep(2 ** attempt)
        with open(part, "rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != sha256:
            part.unlink()
            raise RuntimeError("the file arrived damaged")
        os.replace(part, self.model)
        print("[breeze] downloaded")

    # ---- voices --------------------------------------------------------------

    def clips(self):
        return {f.stem: f for f in audio.clips(self.voices_dir, self.samples_dir).values()}

    def voices(self):
        return [PREFIX + name for name in self.clips()] if self.ready else []

    def clip(self, voice):
        """The clip of "breeze: <name>" (also "<name>.wav", and "clone: <name>.wav" with model=breeze)."""
        name = voice.split(": ", 1)[-1].strip() if ": " in voice else voice.strip()
        clips = self.clips()
        if not name and clips:
            return next(iter(clips.values()))
        found = clips.get(name) or clips.get(Path(name).stem if name.lower().endswith(".wav") else name)
        if found is None:
            raise FileNotFoundError(f"No such voice: {voice or 'breeze'}")
        return found

    @staticmethod
    def fingerprint(clip):
        st = os.stat(clip)
        return hashlib.sha1(f"{VERSION}|{clip.name}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:16]

    def reference(self, clip, transcriber=None):
        """(WAV path, its words) for a clip, made when there is none for exactly this file."""
        wav = self.keep / f"{self.fingerprint(clip)}.wav"
        words = wav.with_suffix(".json")
        with self.lock:
            try:
                return wav, json.loads(words.read_text(encoding="utf-8"))["text"]
            except (OSError, ValueError, KeyError):
                pass
            started = time.time()
            x = excerpt(audio.decode(clip.read_bytes(), highpass=False), audio.STUDIO_SR)
            text = (transcriber or self._whisper())(x, audio.STUDIO_SR, None)
            if not any(c.isalnum() for c in text):
                raise ValueError(f"No words could be made out in {clip.name}, so Breeze can't copy it.")
            self.keep.mkdir(parents=True, exist_ok=True)
            audio.write_wav(wav, x, audio.STUDIO_SR)
            tmp = words.with_suffix(".tmp")
            tmp.write_text(json.dumps({"clip": clip.name, "text": text}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, words)
            print(f"[breeze] prepared {clip.name} ({len(x) / audio.STUDIO_SR:.0f} s of it) in {time.time() - started:.0f} s")
            return wav, text

    @staticmethod
    def _whisper():
        from studio import _Transcriber

        # On the CPU: the GPU is full with the models that speak. The words must be right, so the best
        # one where it fits (it takes 4 GB of RAM for a moment).
        return _Transcriber("cpu", _Transcriber.BEST if machine.ram_available_gb() > 8 else _Transcriber.SMALL)

    def prepare(self):
        """Make the references that are missing, and drop those whose clip was deleted or changed."""
        if not self.ready or not self.preparing.acquire(blocking=False):
            return
        try:
            self._prepare()
        finally:
            self.preparing.release()

    def _prepare(self):
        clips = {self.fingerprint(c): c for c in self.clips().values()}
        for left in self.keep.glob("*.*"):
            if left.stem not in clips:
                left.unlink(missing_ok=True)
        missing = [c for mark, c in clips.items() if not (self.keep / f"{mark}.json").is_file()]
        if not missing:
            return
        whisper = self._whisper()
        for clip in missing:
            try:
                self.reference(clip, whisper)
            except Exception as e:  # noqa: BLE001  (one bad clip; the line that wants it says so again)
                print(f"[breeze] {clip.name}: {e}")
        del whisper
        machine.give_back_ram()

    def launch(self):
        """Start the model. The caller has made room on the GPU."""
        self.check()
        free = free_gb()
        if free is not None and free < GPU_GB:
            raise NotReady(f"Breeze needs {GPU_GB:g} GB of free GPU memory, and only {free:.1f} GB is free.")
        worker = Path(__file__).with_name("breeze_worker.py")
        cuda = {"LD_LIBRARY_PATH": library_path()} if self.backend == "cuda" else {}
        return Process([sys.executable, str(worker), self.library, str(self.model), self.backend], env={**os.environ, **cuda})


def free_gb():
    """The GPU memory free for Breeze, None when nothing can tell."""
    if sys.platform == "darwin":            # one memory for the processor and the GPU: what macOS can still give
        return machine.ram_available_gb()
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None
