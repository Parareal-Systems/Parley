"""Models and voices for the Coqui server.

One place that knows how to turn (text, voice, model) into audio:

  * Text-to-speech models are loaded on first use and kept in a small pool
    (least recently used is dropped when it is full).
  * A voice is one of the model's built-in speakers, "clone: <file>.wav" (a
    reference clip in the voices folder) or "trained: <name>" (an XTTS model
    fine-tuned in the Voice Studio).
  * Models that cannot clone a voice themselves (VITS, FastSpeech2)
    speak with their own voice and are then passed through a voice-conversion
    model (OpenVoice, kNN-VC or FreeVC) to sound like the reference.
  * "breeze: <name>" is the clip <name>.wav spoken by Breeze 2 (breeze.py), a model that runs in a process
    of its own. It is off unless the service is told to offer it.
  * Hosted voices ("openai: alloy", "elevenlabs: <name>", ...; hosted.py) are
    spoken by a provider over the network. They need no GPU, so they skip the
    model lock and keep working while the GPU is held.
"""
import gc
import hashlib
import io
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

import audio
import breeze
import machine
import runaway
from hosted import Hosted

CLONE_PREFIX = "clone: "
TRAINED_PREFIX = "trained: "
TRIAL_PREFIX = "trial: "  # a training result the user has not saved yet; not listed, but it can speak
# voice prefix -> (pool key prefix, folder inside voices/<name>/ holding the XTTS model)
STUDIO_MODELS = {TRAINED_PREFIX: ("trained", "model"), TRIAL_PREFIX: ("trial", "trial")}

XTTS = "tts_models/multilingual/multi-dataset/xtts_v2"
# Model classes whose lines get the run-on guard (runaway.py), and the matching cache tag:
# changing the guard changes the tag, so lines cached before it are made again.
AUTOREGRESSIVE = ("Xtts", "Bark", "Tortoise")
RUNAWAY_TAG = "|runaway1"
FASTSPEECH2 = "fastspeech2"  # not a Coqui checkpoint: espnet's model via transformers

# Short names accepted wherever a model name is (full Coqui names work too).
TTS_ALIASES = {
    "xtts": XTTS,
    "xtts_v2": XTTS,
    "vits": "tts_models/en/vctk/vits",
    "vits-ljspeech": "tts_models/en/ljspeech/vits",
    "fastspeech2": FASTSPEECH2,
}
VC_ALIASES = {
    "openvoice": "voice_conversion_models/multilingual/multi-dataset/openvoice_v2",
    "knnvc": "voice_conversion_models/multilingual/multi-dataset/knnvc",
    "freevc": "voice_conversion_models/multilingual/vctk/freevc24",
}
MODEL_LABELS = {
    "xtts": "XTTS-v2 - best quality, clones voices",
    "vits": "VITS - fast, 109 English speakers",
    "vits-ljspeech": "VITS (LJSpeech) - fast, one English voice",
    "fastspeech2": "FastSpeech2 - fast and steady, one English voice",
}
VC_LABELS = {
    "openvoice": "OpenVoice v2 - works from a short sample",
    "knnvc": "kNN-VC - closest match when there are minutes of recordings",
    "freevc": "FreeVC",
}


def _formants(ratio):
    """Change the size of the voice (its resonances) and leave the pitch alone:
    shift everything, then move only the pitch back."""
    return f"rubberband=pitch={ratio}:formant=shifted:pitchq=quality,rubberband=pitch={1 / ratio:.4f}:formant=preserved:pitchq=quality"


# Voice changers: ffmpeg filter chains applied to the finished speech (fx=<id>, or
# several joined with "+"). They work with every model and voice, so one voice can
# be turned into many characters.
FX = {
    "deeper": ("Deeper", "rubberband=pitch=0.84:formant=preserved," + _formants(0.94)),
    "higher": ("Higher", "rubberband=pitch=1.19:formant=preserved," + _formants(1.06)),
    "bigger": ("Bigger build - same pitch, darker", _formants(0.86)),
    "smaller": ("Smaller build - same pitch, brighter", _formants(1.16)),
    "giant": ("Giant", "rubberband=pitch=0.7:formant=shifted:tempo=0.94,bass=g=4"),
    "tiny": ("Tiny creature", "rubberband=pitch=1.5:formant=shifted:tempo=1.05"),
    # vibrato goes first: ffmpeg's vibrato emits garbage when it follows rubberband
    "elder": ("Elderly - shaky", "vibrato=f=5.5:d=0.3,tremolo=f=7:d=0.25,rubberband=pitch=0.95:formant=preserved,highshelf=f=5000:g=-5"),
    "robot": ("Robot", "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75,volume=1.5"),
    "alien": ("Alien", "afreqshift=shift=140,flanger=delay=4:depth=3:speed=0.6,chorus=0.6:0.8:45:0.35:0.3:2"),
    "radio": ("Radio", "highpass=f=350,lowpass=f=3200,acompressor=threshold=-24dB:ratio=6:makeup=4,acrusher=bits=10:mix=0.3"),
    "phone": ("Telephone", "highpass=f=300,lowpass=f=3400,aresample=8000,acompressor=threshold=-20dB:ratio=4:makeup=3"),
    "muffled": ("Behind a wall", "lowpass=f=700,lowpass=f=900,volume=1.6"),
    "hall": ("Large hall", "aecho=0.8:0.6:45|90|140:0.3|0.22|0.15"),
    "cave": ("Cave echo", "aecho=0.8:0.75:320|640:0.35|0.2"),
    "chorus": ("Doubled", "chorus=0.6:0.9:50|60:0.4|0.32:0.25|0.4:2|1.3"),
}

# Languages XTTS-v2 speaks (and can be fine-tuned on).
LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "hu", "ko", "ja", "hi"]

VC_REFERENCE_SECONDS = 300  # how much studio audio to hand a voice-conversion model


class Busy(Exception):
    """The GPU is reserved (a voice is training); only cached audio can be served."""


def _slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-") or "voice"


def _fingerprint(paths):
    h = hashlib.sha1()
    for p in paths:
        st = os.stat(p)
        h.update(f"{p}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return h.hexdigest()


def _numpy(wav):
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    return np.asarray(wav, dtype=np.float32).squeeze()


def _has_voice(voice_dir, voice_id):
    return (Path(voice_dir) / f"{voice_id}.pth").is_file()


def _saved_voices_follow(model):
    """Make `model` hand out saved voices on the device it is on. Coqui (0.28) reads them into RAM, and
    OpenVoice and FreeVC use them as they come: on the GPU a voice then worked for its first line,
    which makes the file, and failed for every later one."""
    load = model.load_voice_file

    def load_voice_file(speaker_id, voice_dir):
        voice = load(speaker_id, voice_dir)
        return {k: v.to(model.device) if hasattr(v, "to") else v for k, v in voice.items()}

    model.load_voice_file = load_voice_file


class _CoquiTTS:
    """A Coqui TTS model: a catalogue name, or the folder of a fine-tuned XTTS."""

    def __init__(self, device, name=None, path=None):
        from TTS.api import TTS

        if path is not None:
            tts = TTS(model_path=str(path), config_path=str(Path(path) / "config.json"))
        else:
            tts = TTS(name)
        self.tts = tts.to(device)
        self.model = tts.synthesizer.tts_model
        self.sample_rate = int(tts.synthesizer.output_sample_rate)
        # Models that write speech a token at a time can run on past their text (runaway.py).
        self.autoregressive = type(self.model).__name__ in AUTOREGRESSIVE
        self.multilingual = bool(tts.is_multi_lingual)
        self.cloning = bool(getattr(self.model.config, "supports_cloning", False))
        try:
            names = [] if path is not None else list(tts.speakers or [])
        except Exception:
            names = []
        # Shown name -> the model's own name. VCTK has a speaker called "ED\n",
        # which would break the newline-separated /voices list.
        self.speakers = {s.strip(): s for s in names if s.strip()}
        # VITS-style models take their speed from this attribute, not an argument.
        scale = getattr(self.model, "length_scale", None)
        self._length_scale = float(scale) if isinstance(scale, (int, float)) else None

    def move(self, device):
        self.tts.to(device)

    def ensure_voice(self, refs, voice_id, voice_dir):
        """Work out the cloning data for `refs` once and keep it in voice_dir."""
        if _has_voice(voice_dir, voice_id):
            return
        cfg = self.model.config
        settings = {}
        if all(hasattr(cfg, k) for k in ("gpt_cond_len", "gpt_cond_chunk_len", "max_ref_len", "sound_norm_refs")):
            # the same values Xtts.synthesize() would use
            settings = {
                "gpt_cond_len": cfg.gpt_cond_len,
                "gpt_cond_chunk_len": cfg.gpt_cond_chunk_len,
                "max_ref_length": cfg.max_ref_len,
                "sound_norm_refs": cfg.sound_norm_refs,
            }
        self.model.clone_voice([str(p) for p in refs], voice_id, voice_dir, **settings)

    def synth(self, text, *, speaker="", cloned=None, language=None, speed=1.0):
        """speaker: a built-in speaker. cloned: (voice_id, voice_dir) from ensure_voice()."""
        kwargs = {"text": text}
        if cloned is not None:
            kwargs["speaker"], kwargs["voice_dir"] = cloned
        elif self.speakers:
            kwargs["speaker"] = self.speakers.get(speaker) or next(iter(self.speakers.values()))
        if self.multilingual:
            kwargs["language"] = language
        if self._length_scale is not None:
            self.model.length_scale = self._length_scale / speed
            try:
                wav = self.tts.tts(**kwargs)
            finally:
                self.model.length_scale = self._length_scale
        else:
            try:
                wav = self.tts.tts(speed=speed, **kwargs)
            except TypeError:  # model doesn't accept speed
                wav = self.tts.tts(**kwargs)
        return _numpy(wav)


class _FastSpeech2:
    """espnet's FastSpeech2 (Conformer) + HiFi-GAN, trained on LJSpeech, via transformers."""

    REPO = "espnet/fastspeech2_conformer"
    cloning = False
    multilingual = False
    speakers = {}

    def __init__(self, device):
        import pysbd
        from transformers import FastSpeech2ConformerTokenizer, FastSpeech2ConformerWithHifiGan
        from TTS.tts.utils.text.cleaners import english_cleaners

        # The model's own phonemizer misreads digits and abbreviations ("42" comes out
        # as one made-up word, "Dr." as "drive"), so spell those out first.
        self.clean = english_cleaners
        self.device = device
        self.tokenizer = FastSpeech2ConformerTokenizer.from_pretrained(self.REPO)
        self.model = FastSpeech2ConformerWithHifiGan.from_pretrained(self.REPO + "_with_hifigan").to(device).eval()
        self.sample_rate = int(self.model.config.vocoder_config.sampling_rate)
        self.segmenter = pysbd.Segmenter(language="en", clean=True)

    def move(self, device):
        self.model.to(device)
        self.device = device

    def synth(self, text, *, speed=1.0, **_):
        import torch

        # speaking_speed multiplies the predicted durations, so it is the inverse of speed
        self.model.model.config.speaking_speed = 1.0 / speed
        gap = np.zeros(int(0.25 * self.sample_rate), dtype=np.float32)
        parts = []
        with torch.inference_mode():
            for sentence in self.segmenter.segment(text):
                if not re.search(r"\w", sentence):
                    continue
                ids = self.tokenizer(self.clean(sentence), return_tensors="pt")["input_ids"].to(self.device)
                parts += [_numpy(self.model(ids, return_dict=True)["waveform"]), gap]
        if not parts:
            raise ValueError("nothing to say in that text")
        return np.concatenate(parts)


class _Converter:
    """A voice-conversion model: re-voices existing audio to match reference clips."""

    def __init__(self, device, name):
        from TTS.api import TTS

        self.tts = TTS(name).to(device)
        self.sample_rate = int(self.tts.voice_converter.output_sample_rate)
        _saved_voices_follow(self.tts.voice_converter.vc_model)

    def move(self, device):
        self.tts.to(device)

    def convert(self, source_path, refs, voice_id, voice_dir):
        target = None if _has_voice(voice_dir, voice_id) else [str(p) for p in refs]
        return _numpy(
            self.tts.voice_converter.voice_conversion(
                source_wav=source_path, target_wav=target, speaker_id=voice_id, voice_dir=voice_dir
            )
        )


class Engines:
    def __init__(self, *, model, language, device, voices_dir, cache_dir, vc="openvoice", max_loaded=3, on_card=None,
                 hosted=None, natural=None, samples_dir=None):
        self.device = device
        self.breeze = natural if natural is not None else breeze.Breeze()     # off unless configured
        self.hosted = hosted if hosted is not None else Hosted()  # hosted providers (none unless configured)
        self.language = language
        self.voices_dir = Path(voices_dir)
        self.samples_dir = samples_dir        # recordings that come with the service (audio.clips)
        self.cache_dir = Path(cache_dir)
        self.max_loaded = max(1, max_loaded)  # models kept at once, the parked ones included
        # How many of those on the GPU (machine.py); the others are parked in RAM until they are needed
        self.on_card = min(self.max_loaded, max(1, on_card or self.max_loaded)) if device == "cuda" else self.max_loaded
        self._parked = set()
        self.lock = threading.Lock()  # the models are not thread-safe
        self.busy = None  # why the GPU is unavailable, or None
        self._pool = OrderedDict()
        self._speakers = {}  # model key -> built-in speaker names, remembered across unloads
        self._catalogue = None
        self.default = self.tts_key(model)
        self.default_vc = self.vc_key(vc)

    # ---- names ---------------------------------------------------------------

    def _known(self, name):
        if self._catalogue is None:
            from TTS.utils.manage import ModelManager

            self._catalogue = set(ModelManager(progress_bar=False).list_models())
        return name in self._catalogue

    def tts_key(self, name):
        key = TTS_ALIASES.get(name, name)
        if key == breeze.KEY:
            self.breeze.check()
            return key
        if key == FASTSPEECH2 or (key.startswith("tts_models/") and self._known(key)):
            return key
        raise ValueError(f"Unknown model {name!r}. Try one of: {', '.join(TTS_ALIASES)}")

    def vc_key(self, name):
        key = VC_ALIASES.get(name, name)
        if key.startswith("voice_conversion_models/") and self._known(key):
            return key
        raise ValueError(f"Unknown voice conversion model {name!r}. Try one of: {', '.join(VC_ALIASES)}")

    @staticmethod
    def _alias(key, aliases):
        return next((a for a, k in aliases.items() if k == key), key)

    @staticmethod
    def _clones_natively(key):
        return key.startswith(("trained:", "trial:")) or "xtts" in key or "your_tts" in key

    # ---- loading -------------------------------------------------------------

    def _free(self):
        gc.collect()
        if self.device in ("cuda", "mps"):
            import torch

            (torch.cuda if self.device == "cuda" else torch.mps).empty_cache()
        machine.give_back_ram()

    def _drop(self, key):
        self._end(self._pool.pop(key))
        self._parked.discard(key)
        print(f"Unloading {key} to make room")

    @staticmethod
    def _end(engine):
        """A model in a process of its own gives its memory back when that ends."""
        if hasattr(engine, "close"):
            engine.close()

    def _clear_card(self):
        """Leave a place free on the GPU for one more model: park the oldest ones there in RAM, or drop
        them when RAM is short. Caller holds the lock."""
        there = [k for k in self._pool if k not in self._parked]
        out = there[: max(0, len(there) + 1 - self.on_card)]
        for old in out:
            if not getattr(self._pool[old], "parks", True) or machine.ram_available_gb() < machine.PARK_RAM_GB:
                self._drop(old)
                continue
            try:
                self._pool[old].move("cpu")
                self._parked.add(old)
            except Exception as e:  # noqa: BLE001  (RAM ran out after all: a dropped model only loads again)
                print(f"Could not park {old}: {type(e).__name__}")
                self._drop(old)
        if out:
            self._free()

    def _get(self, key):
        """Return the loaded model for `key`, loading it if needed. Caller holds the lock."""
        if not getattr(self._pool.get(key), "alive", True):
            self._drop(key)                 # its process died
        if key in self._pool:
            self._pool.move_to_end(key)
            if key in self._parked:
                self._clear_card()
                self._pool[key].move(self.device)
                self._parked.discard(key)
                machine.give_back_ram()
            return self._pool[key]
        # Make room, oldest first - but keep the default model (parked at most) where there is room for
        # more than one: it is what its clients use, and reloading it would stall the next line.
        spare = [k for k in self._pool if k != self.default or self.max_loaded == 1]
        for old in spare[: max(0, len(self._pool) + 1 - self.max_loaded)]:
            self._drop(old)
        self._clear_card()
        self._free()
        print(f"Loading {key} on {self.device} (the first use downloads it - this can take a while)...")
        if key.startswith(("trained:", "trial:")):
            kind, name = key.split(":", 1)
            engine = _CoquiTTS(self.device, path=self.voices_dir / name / {"trained": "model", "trial": "trial"}[kind])
        elif key == FASTSPEECH2:
            engine = _FastSpeech2(self.device)
        elif key == breeze.KEY:
            engine = self.breeze.launch()
        elif key.startswith("voice_conversion_models/"):
            engine = _Converter(self.device, key)
        else:
            engine = _CoquiTTS(self.device, name=key)
        self._pool[key] = engine
        if hasattr(engine, "speakers"):
            self._speakers[key] = list(engine.speakers)
        self._free()                        # what reading the files took
        return engine

    def load(self, name):
        """Load a TTS or voice-conversion model ahead of its first use."""
        key = VC_ALIASES.get(name, name)
        key = self.vc_key(key) if key.startswith("voice_conversion_models/") else self.tts_key(name)
        with self.lock:
            self._get(key)

    def forget(self, key):
        with self.lock:
            if key in self._pool:
                self._end(self._pool.pop(key))
                self._free()
            self._parked.discard(key)

    def reserve(self, reason):
        """Give the GPU to something else: unload every model and refuse new work."""
        with self.lock:
            self.busy = reason
            for engine in self._pool.values():
                self._end(engine)
            self._pool.clear()
            self._parked.clear()
            self._free()

    def release(self):
        self.busy = None

    def gpu_memory(self):
        """The first GPU's memory in GiB, or None when there is none to ask: {"total_gb", "free_gb",
        "speech_gb"}, the last being what the speech models give back when they are unloaded. Asked of
        nvidia-smi, as the trainer does: with --cpu this process must not open the GPU itself."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10)
            total, free = (int(n) / 1024 for n in out.stdout.splitlines()[0].split(","))
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None
        speech = 0.0
        if self.device == "cuda" and self._pool:
            import torch

            speech = torch.cuda.memory_reserved() / 2**30 + (breeze.TAKES_GB if breeze.KEY in self._pool else 0)
        return {"total_gb": round(total, 1), "free_gb": round(free, 1), "speech_gb": round(speech, 1)}

    # ---- voices --------------------------------------------------------------

    def clone_files(self):
        return sorted(audio.clips(self.voices_dir, self.samples_dir))

    def trained_names(self):
        return sorted(d.name for d in self.voices_dir.iterdir() if (d / "model" / "model.pth").is_file())

    def list_voices(self, model=None):
        """The voices of `model`; with no model, the default model's followed by every hosted voice."""
        if model and self.hosted.is_model(model):
            return self.hosted.voices(model)
        key = self.tts_key(model) if model else self.default
        if key == breeze.KEY:
            return self.breeze.voices()
        with self.lock:
            if key not in self._pool and key not in self._speakers and not self.busy:
                self._get(key)      # only to learn its speakers: a known list loads nothing
            speakers = self._speakers.get(key, [])
        return (
            speakers
            + [CLONE_PREFIX + f for f in self.clone_files()]
            + [TRAINED_PREFIX + n for n in self.trained_names()]
            + ([] if model else self.breeze.voices() + self.hosted.voices())
        )

    def _references(self, voice, for_vc):
        """Reference clips for a clone:/trained: voice -> (paths, short name)."""
        studio = next((p for p in STUDIO_MODELS if voice.startswith(p)), None)
        if studio:
            name = os.path.basename(voice[len(studio):])
            single = self.voices_dir / name / STUDIO_MODELS[studio][1] / "reference.wav"
        elif voice.startswith(CLONE_PREFIX):
            fname = os.path.basename(voice[len(CLONE_PREFIX):])
            name = os.path.splitext(fname)[0]
            single = audio.clips(self.voices_dir, self.samples_dir).get(fname, self.voices_dir / fname)
        else:
            raise ValueError("Pick a 'clone: ...' or 'trained: ...' voice for this")
        if not single.is_file():
            raise FileNotFoundError(f"No such voice: {voice}")
        if for_vc:
            # Voice conversion (kNN-VC above all) gets closer with more material, so use
            # the studio recordings behind the voice when there are any.
            takes, total = [], 0.0
            for wav in sorted((self.voices_dir / name / "segments").glob("*.wav")):
                takes.append(wav)
                total += wav.stat().st_size / (2 * audio.STUDIO_SR)
                if total >= VC_REFERENCE_SECONDS:
                    break
            if total >= 30:
                return takes, name
        return [single], name

    def _voice_dir(self, key):
        d = self.cache_dir / "voices" / _slug("-".join(key.split("/")[-2:]))
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _voice_id(self, voice_dir, name, refs):
        """Id of the cached cloning data for these exact files; drops outdated ones."""
        slug = _slug(name)
        voice_id = f"{slug}-{_fingerprint(refs)[:12]}"
        stale = re.compile(rf"^{re.escape(slug)}-[0-9a-f]{{12}}$")
        for f in voice_dir.glob("*.pth"):
            if f.stem != voice_id and stale.match(f.stem):
                f.unlink(missing_ok=True)
        return voice_id

    def _convert(self, wav, sr, vc_key, refs, name):
        """Run `wav` through a voice-conversion model. Caller holds the lock."""
        converter = self._get(vc_key)
        voice_dir = self._voice_dir(vc_key)
        voice_id = self._voice_id(voice_dir, name, refs)
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(audio.wav_bytes(wav, sr))
            f.flush()
            return converter.convert(f.name, refs, voice_id, voice_dir), converter.sample_rate

    # ---- synthesis -----------------------------------------------------------

    @staticmethod
    def fx_chain(fx):
        """ "deeper+hall" -> the ffmpeg filter chain for it (None when no effect is asked for)."""
        ids = [f for f in re.split(r"[+, ]+", fx or "") if f and f != "none"]
        unknown = [f for f in ids if f not in FX]
        if unknown:
            raise ValueError(f"Unknown voice effect '{unknown[0]}'. Known: {', '.join(FX)}")
        return ",".join(FX[f][1] for f in ids) or None

    def synthesize(self, text, voice="", rate=0, volume=100, pitch=0.0, model=None, vc=None, language=None, fx=None,
                   emotion=None):
        """Text -> WAV file contents. Results are cached on disk, so repeats are instant. `emotion` (a word
        such as "sad") is for the voices that take directions, Breeze's; the others ignore it."""
        speed = max(0.5, min(1.5, 1.0 + rate * 0.05))  # slider -10..10 -> speed 0.5..1.5
        volume = max(0, min(100, volume))
        pitch = max(-12.0, min(12.0, float(pitch)))
        language = language or self.language
        voice = voice or ""
        chain = self.fx_chain(fx)

        route = self.hosted.route(voice, model)  # (provider, its voice name) for a hosted voice, else None
        refs = name = vc_key = studio = None
        if route:
            provider, hosted_voice = route
            key, voice, tag = f"hosted:{provider.id}", f"{provider.id}: {hosted_voice}", provider.cache_tag()
        elif self.by_breeze(voice, model):
            if not self.breeze.on:
                self.breeze.check()
            if language.split("-")[0].lower() not in breeze.LANGUAGES:
                raise ValueError(f"Breeze speaks English and Chinese only, not '{language}'. Pick another voice for this language.")
            clip, how = self.breeze.clip(voice), breeze.direction(emotion)
            key, voice = breeze.KEY, breeze.PREFIX + clip.stem
            tag = f"{breeze.VERSION}|{self.breeze.fingerprint(clip)}|{how}"
        else:
            key = self.tts_key(model) if model else self.default
            studio = next((p for p in STUDIO_MODELS if voice.startswith(p)), None)
            if studio:
                refs, name = self._references(voice, for_vc=False)
                key = f"{STUDIO_MODELS[studio][0]}:{name}"
                tag = _fingerprint([refs[0].with_name("model.pth"), *refs])
            elif voice.startswith(CLONE_PREFIX):
                if not self._clones_natively(key):
                    vc_key = self.vc_key(vc) if vc else self.default_vc
                refs, name = self._references(voice, for_vc=vc_key is not None)
                tag = _fingerprint(refs)
            else:
                tag = ""

        # The run-on guard is for the local autoregressive models only.
        guarded = not route and (studio is not None or any(m in key.lower() for m in ("xtts", "bark", "tortoise")))
        digest = hashlib.sha1(
            f"{key}|{voice}|{tag}|{vc_key or ''}|{speed:.2f}|{volume}|{pitch:.1f}|{language}|{text}".encode("utf-8")
            + (RUNAWAY_TAG.encode("utf-8") if guarded else b"")
            + (f"|fx:{chain}".encode("utf-8") if chain else b"")
        ).hexdigest()
        cache_path = self.cache_dir / f"{digest}.wav"
        try:
            return cache_path.read_bytes()
        except FileNotFoundError:           # not cached, or the age sweep just removed it
            pass
        if chain:
            # The effect goes on top of the plain line (which is cached), so trying
            # several effects on one sentence changes only the effect, not the reading.
            plain = self.synthesize(text, voice, rate, volume, pitch, model=model, vc=vc, language=language, emotion=emotion)
            wav, sr = audio.read_wav(io.BytesIO(plain))
            data = audio.wav_bytes(self._apply_fx(wav, sr, chain), sr)
            self._store(cache_path, data)
            return data

        if route:
            # No GPU involved: no model lock, so it neither waits for local lines nor stops while the GPU is held.
            wav, sr = provider.say(hosted_voice, text, speed)
        elif key == breeze.KEY:
            wav, sr = self._speak_breeze(text, voice, clip, how, speed)
        else:
            wav, sr = self._speak_local(text, voice, key, refs, name, vc_key, language, speed)

        if abs(pitch) >= 0.05:
            import librosa  # installed as a coqui-tts dependency

            wav = librosa.effects.pitch_shift(wav, sr=sr, n_steps=pitch)
        data = audio.wav_bytes(wav * (volume / 100.0), sr)
        self._store(cache_path, data)
        return data

    def _speak_local(self, text, voice, key, refs, name, vc_key, language, speed):
        """One line from a local model -> (audio, sample rate), under the model lock."""
        with self.lock:
            if self.busy:
                raise Busy(self.busy)
            engine = self._get(key)
            if refs is not None and vc_key is None:
                if not engine.cloning:
                    raise RuntimeError(f"{key} cannot clone voices")
                voice_dir = self._voice_dir(key)
                voice_id = self._voice_id(voice_dir, name, refs)
                engine.ensure_voice(refs, voice_id, voice_dir)
                def make():
                    return engine.synth(text, cloned=(voice_id, str(voice_dir)), language=language, speed=speed)
            else:
                def make():
                    return engine.synth(text, speaker=voice, language=language, speed=speed)
            if getattr(engine, "autoregressive", False):
                wav, takes, cut = runaway.guard(make, text, engine.sample_rate, speed)
                if takes > 1 or cut:
                    print(f"[tts] {voice or '(default)'}: ran on past its text; {takes} take(s)"
                          f"{', cut at a pause' if cut else ''}: {text[:60]}")
            else:
                wav = make()
            sr = engine.sample_rate
            if vc_key is not None:
                wav, sr = self._convert(wav, sr, vc_key, refs, name)
        return wav, sr

    @staticmethod
    def by_breeze(voice, model=None):
        """Is this a line for Breeze? Its voices' prefix decides, as everywhere, or model=breeze."""
        other = re.match(r"(clone|trained|trial): ", voice or "")
        return (voice or "").startswith(breeze.PREFIX) or (model == breeze.KEY and (not other or other[1] == "clone"))

    def _speak_breeze(self, text, voice, clip, how, speed):
        """One line from Breeze -> (audio, sample rate)."""
        self.breeze.check()
        if self.busy:
            raise Busy(self.busy)
        instruction, guidance, sound = how
        reference, words = self.breeze.reference(clip)      # not under the lock: a new clip takes a while
        seeds = iter(range(breeze.SEED, breeze.SEED + 10))
        with self.lock:
            if self.busy:
                raise Busy(self.busy)
            engine = self._get(breeze.KEY)
            wav, takes, cut = runaway.guard(
                lambda: engine.say(sound + text, reference, words, instruction, guidance, next(seeds)),
                sound + text, engine.sample_rate)
            sr = engine.sample_rate
        if takes > 1 or cut:
            print(f"[tts] {voice}: ran on past its text; {takes} take(s){', cut at a pause' if cut else ''}: {text[:60]}")
        if abs(speed - 1.0) >= 0.01:
            wav = audio.ffmpeg_filter(wav, sr, f"atempo={speed:.3f}")
        return wav, sr

    def made_by(self, voice, model=None):
        """What speaks `voice` (with `model`), for a line's metadata: {"model", "provider_model", "engine"}."""
        route = self.hosted.route(voice, model)
        if route:
            return {"model": route[0].id, "provider_model": route[0].model, "engine": route[0].label}
        if self.by_breeze(voice, model):
            return {"model": breeze.KEY, "provider_model": None, "engine": "Breeze 2 with audio.cpp"}
        return {"model": model or self._alias(self.default, TTS_ALIASES), "provider_model": None, "engine": "Coqui TTS"}

    @staticmethod
    def _store(cache_path, data):
        tmp = cache_path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, cache_path)

    @staticmethod
    def _apply_fx(wav, sr, chain):
        """Run a voice-changer chain and bring the result back to the loudness it came in at."""
        out = np.nan_to_num(audio.ffmpeg_filter(wav, sr, chain))
        level_in, level_out = float(np.sqrt(np.mean(wav ** 2))), float(np.sqrt(np.mean(out ** 2)))
        if level_in > 0 and level_out > 0:
            out *= level_in / level_out
        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        return out * (0.97 / peak) if peak > 0.97 else out

    def convert(self, data, voice, vc=None, fx=None):
        """Re-voice an audio clip (any format ffmpeg reads) to sound like `voice`."""
        chain = self.fx_chain(fx)
        vc_key = self.vc_key(vc) if vc else self.default_vc
        refs, name = self._references(voice or "", for_vc=True)
        source = audio.decode(data, highpass=False)
        with self.lock:
            if self.busy:
                raise Busy(self.busy)
            wav, sr = self._convert(source, audio.STUDIO_SR, vc_key, refs, name)
        if chain:
            wav = self._apply_fx(wav, sr, chain)
        return audio.wav_bytes(wav, sr)

    def info(self):
        loaded = set(self._pool)
        return {
            "device": self.device,
            "language": self.language,
            "languages": LANGUAGES,
            "model": self._alias(self.default, TTS_ALIASES),
            "vc": self._alias(self.default_vc, VC_ALIASES),
            "models": [
                {"id": a, "label": MODEL_LABELS[a], "loaded": TTS_ALIASES[a] in loaded, "parked": TTS_ALIASES[a] in self._parked,
                 "clones": self._clones_natively(TTS_ALIASES[a]), "hosted": False}
                for a in MODEL_LABELS
            ] + ([{"id": breeze.KEY, "label": breeze.LABEL, "loaded": breeze.KEY in loaded, "parked": False, "clones": True,
                   "hosted": False}] if self.breeze.ready else []) + self.hosted.models(),
            "breeze": self.breeze.state(),
            "vcs": [{"id": a, "label": VC_LABELS[a], "loaded": VC_ALIASES[a] in loaded} for a in VC_LABELS],
            "fx": [{"id": f, "label": label} for f, (label, _) in FX.items()],
            "busy": self.busy,
        }


def sweep_cache(cache_dir, max_age, now=None):
    """Delete cached lines (<cache_dir>/*.wav) written more than `max_age` seconds ago; their text
    is in the cache key. The per-voice speaker data in <cache_dir>/voices/ is not content and stays.
    Returns how many were deleted."""
    if max_age <= 0:
        return 0
    cutoff = (time.time() if now is None else now) - max_age
    removed = 0
    for path in Path(cache_dir).glob("*.wav"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except FileNotFoundError:
            pass
    return removed
