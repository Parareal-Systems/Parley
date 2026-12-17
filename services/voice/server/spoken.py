"""Source text -> spoken text: what a TTS voice should actually read.

Text written for the page reads badly aloud: symbols and digits come out oddly, an
all-caps word is shouted or spelled, markdown asterisks are read or swallowed, a line
without closing punctuation ends on a flat or rising tone. `spoken_text()` rewrites it
for the voice. Stage directions are not read: a span in square brackets ("[waves]",
"[gestures to the window]") and a parenthesis that opens a line or a sentence ("(smiling)
Hello.", "Hi. (She waves.)"), and anywhere one that starts with she/he/they/her/his/their or is
one "-ing" word ("Try it (she smiles).", "(laughing)"), are dropped. Any other
parenthesis inside a sentence is an aside and is read ("It works (mostly).").

The source text stays untouched; both are returned so a client keeps the original next
to what was said (they go into the WAV's metadata, see audio.with_metadata).

The number, abbreviation and symbol expansions are Coqui's own (the ones XTTS applies
internally), so the spoken text is what the model really says. Outside the container,
without coqui-tts installed, those three steps are skipped and the rest still applies.
"""
import re
import unicodedata

try:  # coqui-tts' own text normalisation (numbers, abbreviations, symbols)
    from TTS.tts.layers.xtts.tokenizer import (expand_abbreviations_multilingual,
                                               expand_numbers_multilingual, expand_symbols_multilingual)
except Exception:  # noqa: BLE001 - not installed (tests outside the container)
    expand_abbreviations_multilingual = expand_numbers_multilingual = expand_symbols_multilingual = None

# Acronyms that are said as words, not letters.
SAID_AS_WORDS = {"NASA", "NATO", "UNESCO", "LASER", "RADAR", "SCUBA", "SONAR", "SWAT", "AIDS", "OPEC", "FIFA",
                 "IKEA", "GIF", "JPEG", "PIN", "ROM", "RAM", "SIM", "WIFI", "OK", "COVID", "UNICEF", "ASAP"}
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF️‍]+")
_END = ".!?…"


def _ascii_punctuation(t):
    t = unicodedata.normalize("NFKC", t)
    for a, b in (("“", '"'), ("”", '"'), ("„", '"'), ("‘", "'"), ("’", "'"), ("‚", "'"), ("…", "..."),
                 (" ", " ")):
        t = t.replace(a, b)
    return t


def _strip_markup(t):
    t = re.sub(r"`{1,3}([^`]*)`{1,3}", r"\1", t)                  # `code`
    t = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", t)               # images: keep the alt text
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)                # [link](url) -> link
    t = re.sub(r"https?://\S+", "a link", t)
    t = re.sub(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", t)  # **bold**, *em*, _em_, ~~strike~~
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)                  # headings
    t = re.sub(r"(?m)^\s*(?:[-*+•]|\d+[.)])\s+", "", t)           # list bullets
    t = re.sub(r"<[^>]+>", "", t)                                  # html tags
    return _EMOJI.sub("", t)


def _drop_directions(t):
    """Stage directions (module docstring): [anything], and (...) at the start of a line or
    right after a sentence end. Runs after links are resolved, so "[text](url)" is kept."""
    t = re.sub(r"[ \t]*\[[^\[\]\n]*\]", " ", t)
    t = re.sub(r"[ \t]*\((?:(?:she|he|they|her|his|their)\b[^()\n]*|[A-Za-z]+ing)\)", " ", t, flags=re.I)
    lead = re.compile(r"(?m)(^|(?<=[.!?…\"'])[ \t])[ \t]*\([^()\n]*\)[ \t]*")
    while True:                                                    # "(smiling) (softly) Hi."
        n = lead.sub(r"\1", t)
        if n == t:
            return t
        t = n


def _pauses(t):
    """Breaks the eye reads as pauses -> punctuation the voice pauses on."""
    t = _drop_directions(t)
    lines = [ln.strip() for ln in re.split(r"\n\s*\n|\n", t) if ln.strip()]
    t = " ".join(ln if ln[-1] in _END + ",;:" else ln + "." for ln in lines)
    t = re.sub(r"\s*(?:—|–|--)\s*", ", ", t)                      # dashes
    t = re.sub(r"\s*\(([^)]*)\)", r", \1,", t)                     # (asides)
    t = re.sub(r"\.{4,}", "...", t)
    t = re.sub(r"([!?])\1+", r"\1", t)                             # "!!!" -> "!"
    t = re.sub(r"\?!|!\?", "?", t)
    t = re.sub(r",\s*([,.!?;:])", r"\1", t)
    return t


def _acronyms(t):
    """Several capitalised words in a row are shouting: read them as words. A lone short one
    ("TTS", "FBI") is an acronym: read its letters, unless it is said as a word ("NASA")."""
    def run(m):
        words = m.group(0).split()
        return " ".join(w.lower() for w in words)

    t = re.sub(r"\b[A-Z]{2,}(?:[ \t]+[A-Z]{2,}\b)+", run, t)

    def one(m):
        w = m.group(0)
        if w in SAID_AS_WORDS:
            return w.capitalize() if len(w) > 3 else w
        if len(w) <= 3 or not re.search(r"[AEIOUY]", w):
            return " ".join(w)
        return w.capitalize()

    return re.sub(r"\b[A-Z]{2,}\b", one, t)


UNITS = {"km": "kilometres", "cm": "centimetres", "mm": "millimetres", "m": "metres", "kg": "kilograms",
         "g": "grams", "mg": "milligrams", "lb": "pounds", "lbs": "pounds", "oz": "ounces", "ft": "feet",
         "mi": "miles", "mph": "miles per hour", "kph": "kilometres per hour", "km/h": "kilometres per hour",
         "ml": "millilitres", "l": "litres", "s": "seconds", "ms": "milliseconds", "min": "minutes",
         "h": "hours", "hr": "hours", "hrs": "hours", "°c": "degrees Celsius", "°f": "degrees Fahrenheit",
         "gb": "gigabytes", "mb": "megabytes", "kb": "kilobytes", "tb": "terabytes", "hz": "hertz"}


def _english_forms(t):
    """English-only patterns Coqui's expanders read badly: times, percent, fractions, units."""
    def time(m):
        h, mm = int(m.group(1)), m.group(2)
        tail = (m.group(3) or "").replace(".", "").lower()
        tail = {"am": " a m", "pm": " p m"}.get(tail, "")
        if mm == "00":
            return f"{h} o'clock{tail}" if not tail else f"{h}{tail}"
        return f"{h} oh {int(mm)}{tail}" if mm.startswith("0") else f"{h} {int(mm)}{tail}"
    t = re.sub(r"\b(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?(?=\W|$)", time, t, flags=re.I)
    t = re.sub(r"(\d)\s*%", r"\1 percent", t)
    t = re.sub(r"\b(\d+)\s*/\s*(\d+)\b", r"\1 out of \2", t)
    units = "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True))
    t = re.sub(rf"(\d)\s*({units})(?![A-Za-z])", lambda m: f"{m.group(1)} {UNITS[m.group(2).lower()]}", t, flags=re.I)
    return t


def _numbers_and_symbols(t, language):
    if language == "en":
        t = _english_forms(t)
    if expand_symbols_multilingual is None:
        return t
    # Numbers first: Coqui reads "$12.50" as "twelve dollars, fifty cents" only before
    # the symbol pass has turned "$" into a word.
    for f in (expand_abbreviations_multilingual, expand_numbers_multilingual, expand_symbols_multilingual):
        try:
            t = f(t, lang=language)
        except Exception:  # noqa: BLE001 - a language Coqui has no rules for
            pass
    return t


def _sentence_case(t):
    """Expansions lower-case some words ('Dr.' -> 'doctor'); sentences still start capitalised."""
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)


def spoken_text(text, language="en"):
    """The text a voice should read for `text` (the source text is not changed)."""
    t = _ascii_punctuation(text or "")
    t = _strip_markup(t)
    t = _pauses(t)
    t = _acronyms(t)
    t = _numbers_and_symbols(t, language or "en")
    t = re.sub(r"\s+", " ", t).strip(" ,;:")
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = _sentence_case(t)
    if t and t[-1] not in _END:
        t += "."                                                    # a closing fall instead of a flat end
    return t
