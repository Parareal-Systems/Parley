"""Write a character that fits a voice: measure the voice's recording, put what it sounds like into words, and
let the local chat model write the card. Nothing leaves the machine.

  python3 tools/voice_character.py "breeze: wren"                      print the analysis and the card
  python3 tools/voice_character.py "breeze: wren" --out wren.json      and keep the card (the studio imports it)
  python3 tools/voice_character.py "breeze: wren" --create             and make the character on the server
  python3 tools/voice_character.py wren.wav --hint "a retired wizard" --name Wren --seed 7

It runs on the host with nothing but Python and Docker. The measuring needs numpy, librosa and ffmpeg, so it
happens in the voice service's image, without a network and without the GPU. What is said in the recording comes
from the voice service's notes (Breeze voices) or from Whisper on the CPU, and is used only for the language, the
mood and the pace: the character is never about it. Each run writes somebody else; --seed repeats one.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
try:
    sys.path.insert(0, str(REPO / "services" / "brain"))
    from parley.cards import blank_card, edit_card, export_card
    from parley.chunker import display_text
    from parley.prompt import DEFAULT_EMOTIONS, PromptBuilder
    from parley.temperament import TEMPERAMENTS
except ImportError:                 # in the voice service's image, which only measures
    pass
SAMPLES = REPO / "services" / "voice" / "server" / "samples"       # the recordings that come with the voice service
MAX_SECONDS = 60                    # of the recording that are measured

# ---- the recording, in numbers (runs inside the parley-voice image) ----------------------------------


def runs(active, gap):
    """[start, end) of the stretches of True, joined over gaps of at most `gap` frames; clicks are left out."""
    out = []
    for i, on in enumerate(active):
        if on and out and i - out[-1][1] <= gap:
            out[-1][1] = i + 1
        elif on:
            out.append([i, i + 1])
    return [r for r in out if r[1] - r[0] >= 5]


def measure(x, sr):
    """A recording (mono floats) in numbers. Frames are 10 ms. Everything is a median or a percentile, and
    melody is counted in semitones, so a deep and a high voice are measured alike."""
    import librosa
    import numpy as np
    from scipy.signal import lfilter

    rate, hop = 16000, 160
    original = x[:MAX_SECONDS * sr]
    x = librosa.resample(original, orig_sr=sr, target_sr=rate)
    x = x * (0.05 / (np.sqrt(np.mean(x ** 2)) + 1e-9))

    # Pitch. The tracker jumps an octave on hissy or creaky sounds: what is far from the middle is left out.
    f0, voiced, _ = librosa.pyin(x, fmin=55, fmax=600, sr=rate, frame_length=1024, hop_length=hop)
    power = np.abs(librosa.stft(x, n_fft=512, hop_length=hop)) ** 2
    db = 10 * np.log10(np.mean(librosa.util.frame(np.pad(x, 200), frame_length=400, hop_length=hop) ** 2, axis=0) + 1e-18)
    n = min(len(db), len(f0), power.shape[1])
    db, power, f0 = db[:n], power[:, :n], f0[:n]
    voiced = voiced[:n] & np.isfinite(f0)
    if voiced.sum() < 50:
        return {}
    tone = 12 * np.log2(np.where(voiced, f0, 100.0) / 100)
    for _ in range(2):
        sure = voiced & (np.abs(tone - np.median(tone[voiced])) < 9)
        voiced = sure
    usual = float(np.median(tone[sure]))

    # Speech and silence
    top, floor = np.percentile(db, 90), np.percentile(db, 8)
    phrases = runs(db > max(min(floor + 8, top - 15), top - 32), 30)
    gaps = [(b[0] - a[1]) / 100 for a, b in zip(phrases, phrases[1:])]
    speaking = sum(b - a for a, b in phrases) / 100

    # Melody inside each phrase, where each phrase ends, and how loud its half seconds are
    melody, ends, levels = [], [], []
    for a, b in phrases:
        k = a + np.flatnonzero(sure[a:b])
        if len(k) >= 40:
            melody.append(np.subtract(*np.percentile(tone[k], [90, 10])))
            ends.append(np.median(tone[k[-12:]]) - np.median(tone[k]))
        levels += [10 * np.log10(np.mean(10 ** (db[i:i + 50] / 10))) for i in range(a, b - 40, 50)]

    # Colour: the loud voiced sounds above 1 kHz against those below
    hz = librosa.fft_frequencies(sr=rate, n_fft=512)
    band = lambda lo, hi: power[(hz >= lo) & (hz < hi)].sum(axis=0)     # noqa: E731
    loud = db > top - 15
    bright = 10 * np.log10(band(1000, 5000)[sure & loud].mean() / band(50, 1000)[sure & loud].mean())
    # Creak: vowels (loud, and low in the spectrum) in which no steady pitch can be found
    vowels = loud & (band(60, 1000) > 3 * band(1000, 8000))
    # Breath: how much of a vowel is noise instead of tone
    long = librosa.util.frame(np.pad(x, 400), frame_length=800, hop_length=hop)
    window = np.hanning(800)
    ideal = np.fft.irfft(np.abs(np.fft.rfft(window, 2048)) ** 2)
    tonal = []
    at = np.flatnonzero(sure & loud)[::2]
    for i in at:
        auto = np.fft.irfft(np.abs(np.fft.rfft(long[:, i] * window, 2048)) ** 2)
        lag = rate / f0[i]
        lo, hi = int(lag * 0.93), int(lag * 1.07) + 2
        r = float(np.clip((auto[lo:hi] / auto[0] / (ideal[lo:hi] / ideal[0])).max(), 1e-3, 0.9999))
        tonal.append(10 * np.log10(r / (1 - r)))

    # The size of the throat and mouth, from the resonances: about 14 to 15.5 cm in women, 16.5 to 18.5 in men
    y = lfilter([1, -0.97], 1, librosa.resample(original, orig_sr=sr, target_sr=11000))
    y = librosa.util.frame(np.pad(y, 165), frame_length=330, hop_length=110)
    shapes = []
    for i in at[at < y.shape[1]]:
        piece = y[:, i] * np.hamming(330)
        if piece.std() < 1e-6:
            continue
        roots = np.roots(librosa.lpc(piece.astype(np.float64), order=12))
        roots = roots[np.imag(roots) > 0.01]
        freq, width = np.angle(roots) * 11000 / (2 * np.pi), -np.log(np.abs(roots)) * 11000 / np.pi
        found = np.sort(freq[(width < 400) & (freq > 200) & (freq < 5300)])
        if len(found) >= 4:
            shapes.append(found[:4])
    tract = float(np.mean([(2 * k + 1) * 34300 / 4 / f for k, f in enumerate(np.median(shapes, axis=0))][1:])) if shapes else None

    num = lambda v, digits=1: None if v is None else round(float(v), digits)     # noqa: E731
    return {"seconds": num(len(original) / sr), "pitch_hz": num(100 * 2 ** (usual / 12), 0),
            "pitch_range": num(np.subtract(*np.percentile(tone[sure], [90, 10]))),
            "melody": num(np.median(melody) if melody else None), "endings": num(np.median(ends) if ends else None),
            "speaking": num(speaking), "pauses": len(gaps), "pause_seconds": num(np.median(gaps) if gaps else None, 2),
            "pause_share": num(sum(gaps) / (speaking + sum(gaps) + 1e-9), 2),
            "cut": bool(floor < top - 110),         # digital silence: put together from pieces
            "loudness_swing": num(np.subtract(*np.percentile(levels, [90, 10])) if len(levels) > 3 else None),
            "brightness": num(bright), "steady_vowels": num((sure & vowels).sum() / max(1, vowels.sum()), 2),
            "tone_to_noise": num(np.median(tonal)), "tract_cm": num(tract)}


def measure_stdin(name, mtime, words=""):
    """The container's part: a recording on stdin, the numbers and the words as JSON on stdout. `words` is what
    the whole recording says, when that is known."""
    out, sys.stdout = sys.stdout, sys.stderr            # the libraries print
    sys.path.insert(0, "/app")                          # the voice service
    import tempfile

    import audio
    import breeze

    clip = Path(tempfile.mkdtemp()) / name              # with its own name and time, which the cached words go by
    clip.write_bytes(sys.stdin.buffer.read())
    os.utime(clip, ns=(mtime, mtime))
    sr = audio.STUDIO_SR
    x = audio.decode(clip.read_bytes(), highpass=False)
    numbers = measure(x, sr)
    part, where = x, "known" if words else "none"
    kept = Path("/breeze") / breeze.Breeze.fingerprint(clip)
    try:
        if not words:
            words, where = json.loads(kept.with_suffix(".json").read_text(encoding="utf-8"))["text"], "the voice service's"
            part, _ = audio.read_wav(kept.with_suffix(".wav"))
    except (OSError, ValueError, KeyError):
        part = breeze.excerpt(x, sr)
        import machine
        import studio
        hub = Path(os.environ["HF_HOME"]) / "hub"
        for model in (studio._Transcriber.BEST, studio._Transcriber.SMALL):
            if machine.ram_available_gb() > 5 and any(hub.glob(f"models--{model.replace('/', '--')}/snapshots/*/*.safetensors")):
                words, where = studio._Transcriber("cpu", model)(part, sr, None), "Whisper"
                break
    numbers["words"], numbers["words_from"] = words, where
    if words:
        numbers["words_seconds"] = measure(part, sr).get("speaking")
    json.dump(numbers, out, ensure_ascii=False)


# ---- the numbers, in words ---------------------------------------------------------------------------
# The limits were set on 2026-12-13 with 23 people reading aloud (British and Irish accents, 15 women)
# and the voices of one installation. Pitch is judged apart for men and women, melody in semitones.

def syllables(text):
    """About how many syllables: the groups of vowels, and one for each Chinese, Japanese or Korean sign."""
    count = 0
    for word in re.findall(r"[^\W_]+", text.lower()):
        signs = sum("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7a3" for c in word)
        word = re.sub(r"(?<=[^aeiouyl])e$", "", word)                           # the silent e of "gate"
        plain = "".join(unicodedata.normalize("NFD", c)[0] for c in word)       # é counts as e
        vowels = len(re.findall(r"[aeiouy]+", plain))
        count += signs or max(1, vowels or len(word) // 3)
    return count


def speaker(n):
    """Who speaks: "man", "woman", or "person" when the numbers don't say. Between a deep woman and a light man
    the size of the throat decides, which the resonances give away."""
    pitch, tract = n["pitch_hz"], n.get("tract_cm")
    if pitch < 140:
        return "man"
    if pitch > 185:
        return "woman"
    if tract is None or 15.7 < tract < 16.4:
        return "person"
    return "woman" if tract <= 15.7 else "man"


def pick(value, *steps):
    """The word of the first step (limit, word) the value is under; the last step is just a word."""
    for limit, word in steps[:-1]:
        if value < limit:
            return word
    return steps[-1]


def describe(n):
    """What the numbers sound like, as short plain phrases. The keys only order them."""
    out, who = {}, speaker(n)
    pitch = n["pitch_hz"]
    height = {"man": pick(pitch, (88, "a very deep"), (112, "a low"), (138, "a middling"), "a light, high"),
              "woman": pick(pitch, (172, "a low"), (212, "a middling"), (255, "a fairly high"), "a high, bright"),
              "person": "a middling"}[who]
    out["voice"] = f"{height} {who}'s voice" if who != "person" else f"{height} voice that could be a man's or a woman's"
    if n.get("melody") is not None:
        out["melody"] = pick(n["melody"], (4.2, "hardly any melody, close to a monotone"),
                             (5.8, "a level melody with small rises and falls"), (8, "a lively melody"), "a melody that leaps up and down")
        if (n.get("endings") or 0) < -2.5:
            out["endings"] = "sentences that drop firmly at the end"
        elif (n.get("endings") or 0) > 1.5:
            out["endings"] = "sentences that end on a rise, as if asking"
    if n.get("words") and n.get("words_seconds"):
        out["pace"] = pick(syllables(n["words"]) / n["words_seconds"], (3.3, "a slow pace"), (4.2, "an unhurried pace"),
                           (5.2, "an easy, normal pace"), "a fast pace")
    if not n.get("cut") and n.get("pauses"):        # silence put in by an editor says nothing about the speaker
        long, share = n["pause_seconds"], n["pause_share"]
        if long >= 0.8 or share > 0.2:
            out["pauses"] = "long pauses"
        elif share < 0.07:
            out["pauses"] = "hardly a pause for breath"
    if n.get("loudness_swing") is not None:
        out["loudness"] = pick(n["loudness_swing"], (6, "the same loudness from start to end"), (10, ""),
                               (13, "clear stress on some words"), "big swings between loud and nearly whispered")
    out["colour"] = pick(n["brightness"], (-11.5, "a dark, soft-edged sound"), (-6, ""), "a bright sound that carries")
    if n["steady_vowels"] < 0.6:
        out["texture"] = "a rough, creaky edge"
    elif n["tone_to_noise"] < 5 + 6 * math.log2(min(pitch, 200) / 100):     # 3 dB under what is usual at this pitch
        out["texture"] = "a breathy, slightly husky edge"
    return {k: v for k, v in out.items() if v}


def movement(n, mood=""):
    """How much the voice moves, from -3 (level) to 4 (all over the place)."""
    melody = pick(n.get("melody") or 6, (4.2, -2), (5.8, -1), (8, 0), 2)
    loudness = pick(n.get("loudness_swing") or 8, (6, -1), (13, 0), 1)
    return melody + loudness + (mood in LIVELY) - (mood in LEVEL)


def temperaments(moved):
    """The temperaments (temperament.py) that suit a voice. None leaves it to the character's personality."""
    return pick(moved, (-1, ("stoic",)), (0, ("stoic", "steady")), (1, ("steady", None)), (2, ("emotional", None)),
                ("emotional", "volatile"))


# ---- the character, by the chat model ----------------------------------------------------------------
# A small model asked for "a character for this voice" writes the same warm, kind coffee lover each time. What
# helps (tried on 2026-12-13 with Gemma 4 12B, on five voices):
#   * chance decides what the voice leaves open: the world, the trade, the twist, the first letter of the name.
#     Asked for eight jobs, the model gave much the same eight for every voice;
#   * a way of talking that shows in every line (STYLES). Nothing made the example lines differ more;
#   * four short requests, each built on the answer before, that ask for facts and not for impressions;
#   * saying what not to write. The names, things and tics it fell back on are in the prompts and in WORN,
#     WORN_THINGS and DULL;
#   * asking it whether a stranger would understand the first line. It is a better reader than writer.
# The owner compared these characters with ones built around an odd idea and took these: ordinary people,
# a bit dull at worst, rather than somebody who makes no sense. So nothing here asks for what is odd.

WORLDS = ["in a big city, today", "in a small town far from everything, today", "on a windy coast, today", "high in the mountains, today",
          "out of a van that never stays anywhere, today", "in a place tourists never see, today", "in the 1920s", "in the 1950s", "in the 1980s",
          "in the age of sailing ships", "in a medieval town", "in a city where magic is an ordinary trade",
          "at the court of a small, quarrelsome kingdom", "on a space station at the edge of the map",
          "fifty years from now, in a city half under water", "in a desert town with one road", "in a village where the old tales are true"]
TRADES = ["people who come in to complain", "animals", "paper, stamps and permits", "other people's celebrations", "other people's belongings",
          "shows or music, but behind the scenes", "travellers", "teaching grown-ups something", "selling something nobody needs",
          "mending one particular kind of thing", "food, but not the cooking", "water", "a machine that only this person understands",
          "games or sport", "plants and soil", "weighing, counting or measuring", "cleaning up after others", "keeping order",
          "news and rumours", "clothes and hair", "guarding something nobody wants to steal", "weddings and funerals"]
TONES = {"level": ["a deadpan comedy", "a quiet mystery", "a dry story about getting by"],
         "middle": ["a comedy of errors", "a small mystery", "a story about stubborn neighbours"],
         "lively": ["a fast comedy", "an adventure with too many plans in it", "a cheerful farce"]}
STYLES = {"level": ["uses few words, and slips in a dry joke without a change of voice",
                    "takes the time to finish one thing before starting on the next", "says the obvious and makes it sound like news",
                    "gives practical advice that nobody asked for", "agrees first and objects a sentence later"],
          "middle": ["tells everything as a story with too many people in it", "answers a question with a question",
                     "knows what everything costs, and says so", "thinks out loud and changes sides halfway",
                     "is very polite, and gets more polite when annoyed", "asks for advice and argues with it"],
          "lively": ["asks something and answers it before anybody else can", "exaggerates a little, and laughs about it",
                     "jumps to a new subject and comes back to the old one", "gets carried away by a story and has to be brought back",
                     "confides things that are no secret at all"]}
TWISTS = ["a quarrel that has gone on for years over something tiny", "a promise that gets harder to keep every month",
          "a rule of their own that nobody understands", "something borrowed long ago and never given back",
          "a small lie that has grown too big to take back", "something everybody believes about them that isn't true",
          "a mistake at work that nobody has noticed yet", "somebody in the neighbourhood whom they go out of their way to avoid",
          "a bet they are about to lose", "an animal that has more or less moved in with them", "a letter they can't bring themselves to answer",
          "a plan that everybody has advised against", "some news that they haven't told their family yet"]
CONTRASTS = ["patient with things, short with people", "brave in danger, a coward about paperwork", "honest about everything except money",
             "polite to strangers, rude to friends", "generous with time, stingy with praise", "full of advice, never takes any",
             "a stickler for rules who breaks one every day", "hates gossip and always knows the latest", "very tidy at work, chaos at home",
             "proud of the work, ashamed of the pay", "laughs at superstition and touches wood all the same",
             "says what they think and then worries about it all night", "bad at losing, worse at winning", "can't ask for help, can't refuse it either"]
MOMENTS = ["something small has just gone wrong", "something has to be finished before a certain person comes back", "something has gone missing",
           "it is going better than planned and another pair of hands is needed", "{{char}} has to decide between two things",
           "everybody else has gone home", "something has arrived that nobody ordered", "it is the quiet part of the day",
           "{{char}} is about to take a break", "it is the first or the last day of something"]
OPENINGS = ["asks {{user}} to lend a hand with one small thing", "asks {{user}} which of two things looks better",
            "asks whether {{user}} has seen what is missing or whom {{char}} is waiting for", "says what has just happened and asks what brings {{user}} here",
            "warns {{user}} about something harmless and asks how the day is going", "offers {{user}} a seat, a drink or a bite and asks something simple",
            "apologises for the state of the place and asks what {{user}} needs", "asks {{user}} for an opinion on the work at hand"]
# Asked for "habits", "likes" and "dislikes", the model gives everybody the same ones: chance says what kind
INTERESTS = ["cooking for too many people", "a team that mostly loses", "card games", "growing vegetables", "dancing", "singing with others", "fishing",
             "long walks with a dog", "swimming in cold water", "bargains at the market", "ghost stories", "baking for neighbours", "a board game",
             "making things out of wood", "knitting or sewing", "watching birds", "plays and shows", "learning a language", "hunting for old records or books",
             "taking part in competitions", "looking after a niece or nephew", "big family meals", "playing an instrument, not very well", "travel plans"]
PASTS = ["took the work over from a relative", "came for one summer and stayed", "gave up a better paid job for this one", "followed somebody here, and it didn't last",
         "grew up two streets away and never left", "took the first thing going after something else fell through", "was talked into it by a friend",
         "wanted a quieter life and didn't get one", "answered an advertisement that promised something else", "came back after years away"]
HABITS = ["being early or late", "food", "borrowing things", "money", "telling people too much", "making plans", "starting things and not finishing them",
          "giving advice", "saying yes to everything", "buying too much of something", "losing things", "other people's business"]
PEEVES = ["something people always say", "a kind of food", "a sort of customer or visitor", "being hurried", "a chore", "a habit of a neighbour or colleague",
          "a rule that makes no sense", "people who are late", "a sort of music or show", "waste", "loud places",
          "people who don't listen", "bad coffee or bad tea", "things put back in the wrong place", "an animal or insect"]
DULL = "observant, methodical, resilient, weary, grounded, secretive, patient, kind, warm, curious, stoic"
INITIALS = "AABBCCDDEEFFGGHHIJJKKLLMMNNOOPPRRSSTTVWY"                 # about as often as names begin with them
# The names the model gives everybody
WORN = set("""elara elias silas elena aria aris arthur kael kaelen kaelin lyra luna jax zara mira thorne vance blackwood finn marcus sarah
    chen maya leo eleanor evelyn clara beatrice barnaby jasper rowan orion seraphina isolde""".split())
# and the things it puts into every life. Past the first tries they may stay: some jobs can't do without
WORN_THINGS = re.compile(r"\b(boots?|grit|brooch|brass|polish\w*|raspy?|clipped|squeak\w*|oakhaven|bakery|satchel|clerical error|"
                         r"old clocks|heavy|oversized|catastrophe|smudge\w*|frayed|lint|lavender|tuesdays?|smooth stones?|perfect rows|talk about the weather|it(?: i|')s what it(?: i|')s)\b", re.I)
# "S. tells everybody", "T forgets": asked for names that begin with a letter, it may write no more than that
INITIAL_ONLY = re.compile(r"(?:^|[^\w\s'’-] |\b[a-z]+ )[B-HJ-Z](?=['’]s\b|\.? [a-z])")
FUSSY = 3                           # tries after which a matter of taste no longer counts
MANNERS = ["reading aloud", "acting", "talking"]
LIVELY, LEVEL = ("cheerful", "playful", "excited", "angry"), ("calm", "tired", "matter-of-fact")
MOODS = [*LIVELY, *LEVEL, "sad", "tender", "determined", "worried"]
LANGUAGES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese", "pl": "Polish",
             "tr": "Turkish", "ru": "Russian", "nl": "Dutch", "cs": "Czech", "ar": "Arabic", "zh-cn": "Chinese", "hu": "Hungarian",
             "ko": "Korean", "ja": "Japanese", "hi": "Hindi"}       # XTTS-v2's
STARTS = {"wary": -15, "neutral": 0, "friendly": 15}

HOW_SAID = """These words are from a recording:

{words}

Look at how they are said, never at what they are about: the language, whether somebody reads a text aloud, acts a part or just talks, and the mood."""

# Characters are named after their voice, so that one look tells which voice is whose
NAMED = """In a list of voices, one is called "{label}". What do its words say?
- words: what each word means by itself
- kind: "{name}" when it is, or begins with, a first name that parents give a child, whatever comes after it; "{other}" when ordinary words, a town or country, or letters say what the voice, the speaker or the recording is like"""
A_NAME, NO_NAME = "somebody's name", "a description"

WHO = """The sound of a voice, measured from a recording: {voice}.

Who could it belong to? List six people, as different from each other as you can: each a {who}{about}{place}.{trade}{wish}
- work: what this person does for a living, concrete enough to film it: the place, what exactly they do there, for whom, and one awkward thing about it. {job}
- twist: {twist}. Say exactly what, with the names and things in it. It is small and human: no hidden talent, no secret second job, no phobia, no famous past, no treasure, no crime.
Keep both under 25 words, in plain words. They are adults, and everything is safe for work."""

PERSON = """You write characters for an app in which people talk with a character out loud. This one is a {who}{about}{place}, and belongs in {tone}.{wish}

Work: {work}
Twist: {twist}
Contrast: {contrast}
Way of talking: {style}
Voice: {voice}.{feelings}

Fill in the character sheet. Call the character {{{{char}}}}, write in the third person and the present tense, in plain, dry words. Give facts that could only be true of this person: names of people and places, small events; one number in the whole sheet at most, and nothing that doesn't belong to the time and place. Other people go by first names that begin with {others}; nobody is called Miller, Henderson or Gable. No praise, no poetry, no summing up, and never the words "specific" and "heavy".
- name: one first name or nickname, {name}, fitting where and when the character lives
- looks: what you notice first, two or three everyday details; no scars, no calluses
- past: two short sentences: {{{{char}}}} {past}; say how. No fires, no accidents, no ruin
- wants: what {{{{char}}}} is trying to get done at the moment, and who or what is in the way
- habits: two habits that friends tease {{{{char}}}} about, one to do with {habit}; no humming, no tapping, no sighing, no staring, no repeating words, no correcting people's grammar
- likes: what {{{{char}}}} does outside work and can talk about for an hour: {interest}, as it fits the time and the place, with two details; then a person (somebody else) and why
- dislikes: two things, each with one detail: {peeves}
- subject: two full sentences: what {{{{char}}}} likes to talk about, and what {{{{char}}}} likes to ask other people; no sayings, no mottos
- personality: four more traits with commas between them, single words that the contrast doesn't say yet, one of them a real fault. Not these, which fit everybody: {dull}
- wins_over: what makes {{{{char}}}} take to somebody: one thing people do, in under 20 words
- puts_off: what {{{{char}}}} can't stand: one thing people do, in under 20 words
- toward_strangers: how {{{{char}}}} is at first{ask_age}
- tags: three single words for a list of characters: the kind of story, the work, the mood"""

ANY_JOB = ("It is a job that hardly any story is about, and not just carrying heavy things: no artists, writers, restorers, librarians, "
           "archivists, researchers, detectives, healers, divers, lighthouse keepers or makers of clocks.")
ASK_AGE = "\n- age: a whole number, at least 18, that fits what was asked for"

SCENE = """{sheet}

Now the moment in which the talk with {{{{user}}}} begins. It is an ordinary moment of {{{{char}}}}'s working day, at the place where {{{{char}}}} works, and {moment}. {{{{user}}}} is somebody {{{{char}}}} has never met, and could be anyone: write nothing about who {{{{user}}}} is, or what {{{{user}}}} says, does or feels.
- event: what exactly is going on, in one sentence with names and things in it
- scenario: two or three plain sentences in the present tense that tell a newcomer the same: where they are, what is going on, and how {{{{user}}}} comes to be there. Write {{{{user}}}}, never "you". No smells, no light, no weather, no comparisons
- first_mes: what {{{{char}}}} says first{language}: two or three short sentences, in which {{{{char}}}} {opening}. {{{{user}}}} has only just come in and knows nothing: the line calls things by their names, so that {{{{user}}}} understands at once what it is about. Only words said out loud, with contractions, the way a sensible person talks to a stranger. No introduction and no name for {{{{user}}}}, and it ends with one simple question that {{{{user}}}} can answer without knowing anything
- emotion: how that line is said; neutral when no feeling clearly shows"""

# Asked of its own lines, the model found the ones that nobody understood (2026-12-13, 30 characters)
CHECK = """{{{{user}}}} walks up to {name}, a stranger, and {name} says: "{line}"

{name}'s work: {work}
Where they are and what is going on: {scenario}

{{{{user}}}} knows nothing but what can be seen there and what {name} just said.
- about: what {name} is talking about, in under ten words
- clear: whether {{{{user}}}} would understand what {name} means, at once and without explanation
- sensible: whether an ordinary person could really say this to a stranger in that situation
- same_thing: whether the line is about what is going on there
- at_work: whether the place and what is going on belong to {name}'s work or everyday life"""
CHECKS = {"clear": "a stranger wouldn't understand the first line", "sensible": "nobody would say the first line to a stranger",
          "same_thing": "the first line has nothing to do with the scene", "at_work": "the scene has nothing to do with the work"}

TALK = """{sheet}

Show how {{{{char}}}} talks{language}. Write three separate exchanges, at other moments than the scene above. In each one {{{{user}}}} says one short, everyday line, and {{{{char}}}} answers with one to three short sentences.
1. {{{{user}}}} asks something ordinary about the day or the work.
2. {{{{user}}}} says something kind.
3. {{{{user}}}} says something of the kind that {{{{char}}}} can't stand.
{{{{char}}}} {style}. That must be heard in two of the three answers, each time in other words. They are everyday speech, the way people really talk: contractions, changing the subject, a joke that falls flat; whole sentences, no trailing off. No poetry, no comparisons, no wise sayings, no explaining of feelings, no capitals for shouting, no figures or measurements, no actions or descriptions. Each answer mentions something particular from {{{{char}}}}'s life (a person, a place, a thing) that isn't in the other two. emotion says how the answer is said; neutral when no feeling clearly shows, and angry only in the third."""


TEXT = {"type": "string"}


def schema_of(*texts, **others):
    """The JSON schema of an object: the text fields, then the others, asked for in this order."""
    fields = {**dict.fromkeys(texts, TEXT), **others}
    return {"type": "object", "properties": fields, "required": list(fields)}


def list_of(count, *texts, **others):
    return {"type": "array", "items": schema_of(*texts, **others), "minItems": count, "maxItems": count}


def one_of(values):
    return {"type": "string", "enum": list(values)}


class Unusable(Exception):
    """The model's answer can't be used; the message says why."""


class Model:
    """The chat model, over its OpenAI-compatible address."""

    def __init__(self, url, name="", log=print):
        self.url, self.name, self.log = url.rstrip("/"), name, log

    def call(self, path, body=None, timeout=300):
        request = urllib.request.Request(self.url + path, json.dumps(body).encode() if body else None,
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"The chat model answered HTTP {e.code}: {e.read(300).decode('utf-8', 'replace')}") from None
        except (OSError, ValueError) as e:
            raise SystemExit(f"The chat model at {self.url} doesn't answer ({e}). Is Parley running? "
                             "--llm-url names another address.") from None

    def choose(self):
        """The model that is loaded: naming another one would make the server change models."""
        models = self.call("/v1/models", timeout=10).get("data") or []
        loaded = [m["id"] for m in models if (m.get("status") or {"value": "loaded"}).get("value") == "loaded"]
        if self.name:
            if self.name not in loaded:
                self.log(f"{self.name} isn't loaded: the server changes to it now, which stops replies in other chats.")
            return
        if not loaded:
            raise SystemExit("No chat model is loaded. Open a chat in the studio, which loads one, or name one with --model.")
        self.name = loaded[0]

    def ask(self, what, prompt, schema, seed, check=lambda answer: answer, tries=4, temperature=1.0):
        """The answer to `prompt` as an object of `schema`, after `check`, which may correct it or raise
        Unusable; then it is asked again with another seed."""
        wrong = []
        for attempt in range(tries):
            reply = self.call("/v1/chat/completions", {
                "model": self.name, "messages": [{"role": "user", "content": prompt + "".join(
                    f"\n\nAn earlier answer was no use: {why}." for why in wrong)}], "max_tokens": 900,
                "temperature": temperature, "top_p": 0.95, "min_p": 0.05, "seed": seed + 1000 * attempt,
                "cache_prompt": False,              # with it, the same seed can give another answer
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}})
            try:
                return check(json.loads(reply["choices"][0]["message"]["content"]))
            except (ValueError, KeyError, IndexError, TypeError):
                why = "the answer was cut off or isn't JSON"
            except Unusable as e:
                why = str(e)
            self.log(f"  {what}: {why}; asking again")
            wrong = [w for w in wrong if w != why] + [why]          # all of them: told only the last, it goes back to the first
        raise SystemExit(f"The model gave no usable answer for the {what} in {tries} tries. Another --seed may do.")


def tidy(text, name=""):
    """One line of plain text, with the character's name, or its first name alone, as {{char}} and no word twice in a row."""
    text = re.sub(r"\b(\w+)(?: \1\b)+", r"\1", " ".join(str(text).replace("*", "").split()))
    if text[:1] == text[-1:] == '"' and text.count('"') == 2:
        text = text[1:-1]
    first = name.split()[0] if name else ""
    either = "|".join(re.escape(n) for n in dict.fromkeys([name, *([first] if len(first) > 2 and first.isalpha() else [])]))
    return re.sub(rf"\b(?:{either})\b", "{{char}}", text) if name else text


def spoken(text, name="", sheet="", by_name=False):
    """A line somebody says, checked: only words that can be said out loud, and nobody called by the name of
    somebody else from the character sheet (the model takes {{user}} for one of them). `by_name` leaves the
    character's own name as it is, for one whose card has another."""
    text = tidy(display_text(str(text)), "" if by_name else name)      # as the brain does: without tags and stage directions
    text = re.sub(rf"^(?:(?:\{{\{{(?:char|user)\}}\}}|{re.escape(name) or 'Name'})\s*:\s*)+", "", text)      # the card says whose line it is
    if not 4 <= len(text) <= 400:
        raise Unusable(f"a spoken line is too short or too long: {text[:60]!r}")
    for other in re.findall(r"(?:^|, )([A-Z]\w+)(?=[,.?!])", text):
        if other != name and re.search(rf"\b{other}\b", sheet):
            raise Unusable(f"{{{{user}}}} is a stranger and isn't {other}")
    return text


def tagged(emotion, text):
    return text if emotion == "neutral" else f"[{emotion}] {text}"


def names_in(text):
    """Every word of a text or a file name that could be somebody's name: no character gets one of these."""
    return {w.lower() for w in re.findall(r"[^\W\d_]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)) if len(w) > 2}


def full_stop(text):
    return text if text.rstrip("'\"’”").endswith((".", "!", "?", "…")) else text + "."


def voice_label(voice):
    """What a voice is called, as a name: "breeze: calm_deep" -> "Calm Deep"."""
    name = re.sub(r"\.wav$", "", voice.rpartition(": ")[2], flags=re.I)
    return " ".join(w[0].upper() + w[1:] for w in re.split(r"[\s_.]+", name) if w)


def cast(n, seed=0, mood="", hint=""):
    """What is settled before the model writes: from the voice who speaks, how emotional and in what kind of
    story; by chance, from the seed, whatever the voice leaves open."""
    chance = random.Random(f"{seed} {n['pitch_hz']} {n['brightness']}")      # two voices get two people with one seed
    sound, who, moved = describe(n), speaker(n), movement(n, mood)
    if mood:
        sound["mood"] = f"it sounds {mood}"
    pool = "level" if moved < 0 else "middle" if moved == 0 else "lively"
    ages = (44, 74) if "creaky" in sound.get("texture", "") else (23, 45) if "high" in sound["voice"] else (28, 68)
    temper = chance.choice(temperaments(moved))
    c = {"voice": ", ".join(sound.values()), "who": who if who != "person" else chance.choice(["man", "woman"]),
         "age": (age := chance.randint(*ages)), "about": f" of about {age}", "temperament": temper,
         "nature": TEMPERAMENTS[temper].nature if temper else "",
         "tone": chance.choice(TONES[pool]), "style": chance.choice(STYLES[pool]),
         "place": f", living {chance.choice(WORLDS)}", "trade": f" The work of all six has to do with {chance.choice(TRADES)}.",
         "twist": chance.choice(TWISTS), "contrast": chance.choice(CONTRASTS),
         "idea": chance.randrange(2, 6),            # of six people: the first ideas are the worn ones
         "moment": chance.choice(MOMENTS), "opening": chance.choice(OPENINGS),
         "interest": chance.choice(INTERESTS), "past": chance.choice(PASTS), "habit": chance.choice(HABITS), "peeves": " and ".join(chance.sample(PEEVES, 2)),
         "initial": chance.choice(INITIALS), "others": " or ".join(chance.sample(sorted(set(INITIALS)), 3)), "job": ANY_JOB, "wish": ""}
    if hint:                                        # what was asked for decides this instead
        c.update(about="", place="", trade="", job=f"All six are what was asked for ({hint}): they differ in where, how and for whom.",
                 wish=f"\nThe person who asked for this character wants: {hint}. That comes before everything else here.")
    return c


def write_card(model, n, *, seed=0, name="", label="", hint="", avoid=(), log=print):
    """The fields of a new character (as character.create takes them) for a voice with the numbers `n`. It is called
    `name`, or else what the voice is called (`label`). A label that nobody could be called stays the card's name, and
    the description says the name that people use."""
    if label and not name:
        found = model.ask("name", NAMED.format(label=label, name=A_NAME, other=NO_NAME), schema_of("words", kind=one_of([A_NAME, NO_NAME])), 0, temperature=0)
        name = label if found["kind"] == A_NAME else ""
    label = "" if name else label
    said = {"language": "English", "manner": "reading aloud", "mood": ""}
    if n.get("words"):
        # The words are used for this and nothing else: what they are about must not get into the character
        said = model.ask("way of talking", HOW_SAID.format(words=n["words"][:600]), schema_of(
            language=one_of(LANGUAGES.values()), manner=one_of(MANNERS), mood=one_of(MOODS)), seed, temperature=0)
    c = cast(n, seed, "" if said["manner"] == "reading aloud" else said["mood"], hint)
    language = "" if said["language"] == "English" else f", in {said['language']}"
    taken = WORN | names_in(" ".join(avoid)) | names_in(n.get("words") or "")

    # 1. Six people, and one of them is taken
    def six(answer):
        ideas = [{k: tidy(v) for k, v in i.items()} for i in answer]
        if len(ideas) < 6 or any(len(i["work"]) < 20 or len(i["twist"]) < 10 for i in ideas):
            raise Unusable("there have to be six people, each with work and a twist")
        return ideas[c["idea"]]
    idea = model.ask("list of people", WHO.format(**c), list_of(6, "work", "twist"), seed, six)
    log(f"  a {c['who']}{c['about']}{c['place']}: {idea['work']} {idea['twist']}")

    # 2. The character sheet
    worn = []

    def person(answer):
        own = name or " ".join(tidy(answer["name"]).split()[:2]).strip(".,")
        if not own or not name and names_in(own) & taken:
            raise Unusable(f"the name {own!r} is taken")
        if any(len(answer[key]) < 15 for key in ("looks", "past", "wants", "subject", "personality")):
            raise Unusable("a part of the sheet is empty")
        if re.search(rf"[a-z,] {re.escape(own)}\b", answer["likes"]):      # at the start of a sentence it is the character
            raise Unusable(f"{own} likes somebody called {own}")
        if any(INITIAL_ONLY.search(str(v)) for v in answer.values()):
            raise Unusable("people have whole names, not just a letter")
        if answer.get("age", 18) < 18:
            raise Unusable("the character has to be an adult")
        if sum(len(str(v)) for v in answer.values()) > 2600:
            raise Unusable("the sheet is too long")
        things = sorted({m[0].lower() for m in WORN_THINGS.finditer(" ".join(str(v) for v in answer.values()))})
        if things and len(worn) < FUSSY:
            worn.append(things)
            raise Unusable(f"too many characters have these already: {', '.join(things)}")
        return {**{k: tidy(v, own) if isinstance(v, str) else v for k, v in answer.items()}, "name": own}
    fields = ("looks", "past", "wants", "habits", "likes", "dislikes", "subject", "personality", "wins_over", "puts_off")
    p = model.ask("character sheet", PERSON.format(
        **{**c, **idea}, dull=DULL, feelings=f"\nFeelings: {c['nature']}" if c["nature"] else "",
        name=f'"{name}"' if name else f"beginning with {c['initial']}", ask_age=ASK_AGE if hint else ""),
        schema_of("name", *fields, toward_strangers=one_of(STARTS), tags={"type": "array", "items": TEXT},
                  **({"age": {"type": "integer"}} if hint else {})), seed, person, tries=7)
    own, age = p["name"], p.get("age", c["age"])
    an = "an" if str(age)[0] == "8" or age in (11, 18) else "a"
    log(f"  {own}")
    description = "\n".join(
        [f"{{{{char}}}} is {an} {age}-year-old {c['who']}{f' called {own}' if label else ''}{c['place'].removesuffix(', today')}."]
        + [f"{label}: {full_stop(text)}" for label, text in (
            ("Work", idea["work"]), ("Looks", p["looks"]), ("Past", p["past"]), ("What few people know", tidy(idea["twist"], own)),
            ("Now", p["wants"]), ("Habits", p["habits"]), ("Likes", p["likes"]), ("Dislikes", p["dislikes"]),
            ("Way of talking", f"{{{{char}}}} {c['style']}; now and then, not in every line. {p['subject']}"))])
    personality = f"{c['contrast']}; {p['personality'].rstrip('.').lower()}"

    # 3. The scene with the first line, and 4. how the character talks. Both get the sheet with the name in it:
    # without one, the model makes one up.
    emotions = ["neutral"] if c["temperament"] == "stoic" else [e for e in DEFAULT_EMOTIONS if e != "laughing"]
    calm = [e for e in emotions if e != "angry"]        # nobody has given a reason yet
    in_full = lambda text: text.replace("{{char}}", own)     # noqa: E731
    sheet = f"A character, {own}:\n{description}\nPersonality: {personality}.\nVoice: {c['voice']}." \
        + (f"\nFeelings: {c['nature']}" if c["nature"] else "")

    drafts = []

    def scene(answer):
        scenario = full_stop(tidy(answer["scenario"], own))
        if "{{char}}" not in scenario or "{{user}}" not in scenario or re.search(r"\byou\b", scenario, re.I):
            raise Unusable(f"the scenario has to be about {own} and {{{{user}}}}, by these names")
        line = spoken(answer["first_mes"], own, description, bool(label))
        fair = model.ask("check of the first line", in_full(CHECK.format(name=own, line=line, work=idea["work"], scenario=scenario)),
                         schema_of("about", **dict.fromkeys(CHECKS, {"type": "boolean"})), seed, temperature=0)
        wrong = [why for key, why in CHECKS.items() if not fair[key]]
        drafts.append((len(wrong), {"scenario": scenario, "first_mes": tagged(answer["emotion"], line)}))
        if wrong and len(drafts) <= FUSSY:
            raise Unusable(", and ".join(wrong))
        return min(drafts, key=lambda d: d[0])[1]       # the best there was
    start = model.ask("first scene", in_full(SCENE.format(**c, sheet=sheet, language=language)),
                      schema_of("event", "scenario", "first_mes", emotion=one_of(calm)), seed, scene, tries=7)

    def three(answer):
        for x in answer[:2]:                            # angry only at what {{char}} can't stand
            x["emotion"] = x["emotion"] if x["emotion"] in calm else "neutral"
        return "\n".join(f"<START>\n{{{{user}}}}: {spoken(x['user'], own, description, bool(label))}\n"
                         f"{{{{char}}}}: {tagged(x['emotion'], spoken(x['char'], own, description, bool(label)))}" for x in answer)
    sheet += f"\nScene: {start['scenario']}\nFirst line: {start['first_mes']}"
    examples = model.ask("example lines", in_full(TALK.format(**c, sheet=sheet, language=language)),
                         list_of(3, "user", "char", emotion=one_of(emotions)), seed, three)

    tags = [tidy(t).lower()[:30] for t in re.split(r"[,;/]", ",".join(p["tags"]))]
    card = {"name": label or own, "description": description, "personality": personality, **start, "mes_example": examples,
            "tags": [t for t in dict.fromkeys(tags) if t][:3] + ["sfw"], "temperament": c["temperament"],
            "attitude": {"wins_over": p["wins_over"][:300], "puts_off": p["puts_off"][:300],
                         "attitude_start": STARTS[p["toward_strangers"]]}}
    if language:
        card["voice"] = {"language": next(code for code, word in LANGUAGES.items() if word == said["language"])}
    return card


def make_card(fields):
    """The fields as a card, by the brain's own rules. Raises Unusable when they break one, or when the card is so
    long that the brain would leave a part of it out of its prompt."""
    try:
        card, _ = edit_card(blank_card(), fields)
    except ValueError as e:
        raise Unusable(str(e)) from None
    cut = PromptBuilder().build(card=card, user_name="Sam", history=[]).stats["truncated"]
    if cut:
        raise Unusable("the card is too long for the brain's prompt")
    return card


# ---- the voice, the containers and the server ---------------------------------------------------------

def voice_dir(environ=os.environ, env_file=REPO / ".env"):
    """The voice folder: PARLEY_VOICE_DIR from the shell or .env (only that line is read), or voice/."""
    value = environ.get("PARLEY_VOICE_DIR")
    if value is None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            found = re.match(r"\s*(?:export\s+)?PARLEY_VOICE_DIR=(.*)$", line)
            if found:
                value = found[1].strip()
                quoted = re.match(r"""(["'])(.*)\1\s*(?:#.*)?$""", value)
                value = quoted[2] if quoted else re.sub(r"(^|\s+)#.*$", "", value)
    return REPO / (value or "voice")


def find_voice(text, voices, samples=SAMPLES):
    """(the recording, the voice's name for the card) for a voice's name or a file. Of two with the same name,
    in capitals or not, the one in the voices folder counts, as in the voice service (audio.clips). A file from
    elsewhere is no voice of the server: its name is None."""
    path = Path(text).expanduser()
    if path.is_file():
        return path, f"clone: {path.name}" if path.resolve().parent in (voices.resolve(), samples.resolve()) else None
    kind, _, name = text.rpartition(": ")
    name = os.path.basename(name.strip())
    if kind in ("trained", "trial"):
        clip = voices / name / ("model" if kind == "trained" else "trial") / "reference.wav"
        if clip.is_file():
            return clip, text
    found = [f for folder in (samples, voices) if folder.is_dir() for f in sorted(folder.iterdir(), reverse=True)
             if f.is_file() and f.suffix.lower() == ".wav"]
    clips = sorted({f.name.lower(): f for f in found}.values())      # the last of a name stays
    for same in (str, str.lower):
        for clip in clips:
            if kind in ("", "clone", "breeze") and same(name) in (same(clip.name), same(clip.stem)):
                return clip, f"breeze: {clip.stem}" if kind == "breeze" else f"clone: {clip.name}"
    known = ", ".join(f.stem for f in clips) or "none"
    raise SystemExit(f"No recording for {text!r} in {voices}. There is one for: {known}. Built-in and hosted voices have none.")


def container(image, args, data, options=()):
    """Run this file in one of Parley's images, with `data` on its stdin; returns what it prints. It is the first
    thing to be stopped if the machine runs out of memory."""
    command = ["docker", "run", "--rm", "-i", "--pull", "never", "--oom-score-adj", "1000",
               "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{Path(__file__).resolve()}:/voice_character.py:ro",
               *options, "--entrypoint", "python", image, "/voice_character.py", *args]
    try:
        done = subprocess.run(command, input=data, capture_output=True)
    except FileNotFoundError:
        raise SystemExit("Docker isn't installed, and the measuring runs in a container.") from None
    if done.returncode == 137:
        raise SystemExit("The container ran out of memory.")
    if done.returncode:
        last = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no reason given"]
        raise SystemExit(f"The {image} container failed: {last[0]}")
    return done.stdout


def known_words(clip, samples=SAMPLES):
    """What a recording that comes with the voice service says: its credits have the text."""
    try:
        credits = json.loads((samples / "credits.json").read_text(encoding="utf-8"))
        return credits[clip.name]["text"] if clip.resolve().parent == samples.resolve() else ""
    except (OSError, ValueError, KeyError):
        return ""


def analyse(clip, folder):
    """The numbers of a recording (measure_stdin, in the voice service's image)."""
    options = ["--network", "none", "--memory", "6g", "--memory-swap", "6g", "-e", "HF_HUB_OFFLINE=1"]
    for path, at in ((folder / "cache" / "voices" / "breeze", "/breeze"),
                     (folder / "models" / "huggingface", "/models/huggingface")):
        if path.is_dir():
            options += ["-v", f"{path.resolve()}:{at}:ro"]
    n = json.loads(container("parley-voice", ["--measure", clip.name, str(clip.stat().st_mtime_ns), known_words(clip)],
                             clip.read_bytes(), options))
    if not n.get("pitch_hz"):
        raise SystemExit(f"No voice could be heard in {clip}.")
    return n


async def create_stdin(url):
    """The other container's part: the fields on stdin go to the server as character.create (docs/PROTOCOL.md)."""
    import aiohttp

    fields, token = json.load(sys.stdin), os.environ.get("PARLEY_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with aiohttp.ClientSession(headers=headers) as http, http.ws_connect(url) as ws:
        await ws.send_json({"type": "hello", "client": "voice-character", "version": "1", "protocol": 2, "capabilities": {}})
        while (await ws.receive_json(timeout=15))["type"] != "models":      # the last answer to hello
            pass
        await ws.send_json({"type": "character.create", "fields": fields})
        while True:
            m = await ws.receive_json(timeout=15)
            if m["type"] == "error":
                sys.exit(f"The server refused it: {m.get('text')}")
            if m["type"] == "character" and m["character"]["name"] == fields["name"]:
                print(m["character"]["id"])
                return


# ---- the command ----------------------------------------------------------------------------------------

def report(n, sound):
    """The analysis for people."""
    rows = [("pitch", f"{n['pitch_hz']:.0f} Hz, moving over {n['pitch_range']} semitones"),
            ("melody", f"{n['melody']} semitones within a sentence" if n["melody"] is not None else "too little speech"),
            ("pauses", "cut out of the recording" if n["cut"] else f"{n['pauses']}, {n['pause_share']:.0%} of the time"),
            ("loudness", f"swings by {n['loudness_swing']} dB" if n["loudness_swing"] is not None else "too little speech"),
            ("brightness", f"{n['brightness']} dB above 1 kHz"),
            ("steadiness", f"{n['steady_vowels']:.0%} of the vowels have a clear pitch, {n['tone_to_noise']} dB over the breath")]
    if n["words"]:
        words, beats = (count / n["words_seconds"] for count in (len(n["words"].split()), syllables(n["words"])))
        rows += [("pace", f"{words:.1f} words, {beats:.1f} syllables a second"), ("words", f"{n['words']} ({n['words_from']})")]
    return "\n".join(f"  {label + ':':12}{text}" for label, text in rows) + f"\n  It sounds like {', '.join(sound.values())}."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("voice", help="a voice of the server (\"breeze: wren\", \"clone: wren.wav\", \"trained: wren\") or an audio file")
    ap.add_argument("--create", action="store_true", help="make the character on the server")
    ap.add_argument("--out", metavar="FILE", help="write the card there, as a character card file")
    ap.add_argument("--name", default="", help="the character's name, instead of the voice's")
    ap.add_argument("--hint", default="", help="what you want: \"a retired wizard\", \"runs a night bus\"")
    ap.add_argument("--tag", action="append", default=[], help="an extra tag (may be repeated)")
    ap.add_argument("--seed", type=int, help="the number an earlier run printed, for the same character again")
    ap.add_argument("--url", default="ws://127.0.0.1:8770/ws", help="the server, for --create (PARLEY_TOKEN is sent when it is set)")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8771", help="the chat model's address")
    ap.add_argument("--model", default="", help="a chat model's id; the one that is loaded unless you name one")
    args = ap.parse_args()
    folder = voice_dir()
    clip, voice = find_voice(args.voice, folder / "voices")
    seed = args.seed if args.seed is not None else random.randrange(1, 10000)
    model = Model(args.llm_url, args.model, log=lambda text: print(text, file=sys.stderr, flush=True))
    model.choose()

    model.log(f"Measuring {clip.name} ...")
    n = analyse(clip, folder)
    sound = describe(n)
    print(report(n, sound), flush=True)
    model.log(f"\nWriting the character with {model.name} (seed {seed}) ...")
    for attempt in range(3):
        fields = write_card(model, n, seed=seed + 100000 * attempt, name=args.name, hint=args.hint, label=voice_label(voice or ""),
                            avoid=[clip.stem, args.voice], log=model.log)
        fields["tags"] += args.tag
        fields["creator_notes"] = ("Written from the sound of a voice (tools/voice_character.py, "
                                   f"seed {seed}): {', '.join(sound.values())}.")
        fields["voice"] = {"voice": voice, **fields.get("voice", {})}
        try:
            card = make_card(fields)
            break
        except Unusable as e:
            model.log(f"  {e}; writing another one")
    else:
        raise SystemExit("No usable character in 3 tries. Another --seed may do.")

    for key, value in fields.items():
        print(f"\n{key}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}")
    if args.out:
        numbers = {k: v for k, v in n.items() if k != "words"}       # what was said is nobody's business in a card
        text = json.dumps({**export_card(card), "analysis": numbers}, ensure_ascii=False, indent=2)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\nWritten to {args.out}")
    if args.create:
        url = re.sub(r"^http", "ws", args.url)
        number = container("parley-brain", ["--send", url], json.dumps(fields).encode(),
                           ["--network", "host", "--memory", "512m", "-e", "PARLEY_TOKEN"])
        print(f"\nCreated {fields['name']}, character {number.decode().strip()}"
              + ("" if voice else ". The file is no voice of the server: pick a voice for it in the studio."))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        measure_stdin(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1:2] == ["--send"]:
        import asyncio

        import aiohttp
        try:
            asyncio.run(create_stdin(sys.argv[2]))
        except aiohttp.ClientError as e:
            sys.exit("The server needs its token: set PARLEY_TOKEN" if getattr(e, "status", 0) == 401
                     else f"The server doesn't answer: {e}")
    else:
        main()
