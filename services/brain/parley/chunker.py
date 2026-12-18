"""Sentence chunker for streamed replies (docs/ARCHITECTURE.md, Speech output). Stdlib only.

Text arrives from the LLM a few characters at a time. The chunker cuts it into
chunks that can each be spoken on their own:

  * A sentence ends at . ! ? or … (followed by whitespace, so "3.5" and "e.g.x" do not
    end one) and at a line break. Common abbreviations ("Mr.", "Dr.") and initials do not
    end a sentence, nor do dotted ones ("p.m.", "U.S."), and neither does a full stop inside an
    *action span* or a [direction].
  * Every chunk has at least `min_words` words (4 by default), so a short opener like
    "Oh!" is merged with the next sentence. It is not merged into a sentence that starts
    with its own emotion tag, and anything left at the end of the reply goes out as is.
  * A chunk is at most about `max_chars` characters (200): a longer sentence is cut at a
    comma, semicolon, colon or dash, or else at a space.
  * A leading emotion tag, one to three words in square brackets ("[happy]",
    "[laughing softly]"), becomes the chunk's `emotion` (its first word) and is removed from
    its text.
  * Stage directions are removed, never spoken: every other span in square brackets
    ("[gestures to the wine]", "[She pours two glasses.]"), and a parenthesis that opens a
    sentence or is all of it ("(smiling) Here.", "(She sets the glass down.)"), also after
    another sentence of the same chunk ("Here! (Wren sits down.)"), and anywhere
    one that starts with she/he/they/her/his/their or is one "-ing" word ("Try it (she
    smiles).", "Oh (laughing) stop."). Any other parenthesis inside a sentence is an aside
    and stays ("I went there (twice) last year").
    A sentence never ends inside a bracket or parenthesis, so a direction that holds a full
    stop goes out whole, and is dropped whole.
  * Markup is removed: **bold** and `code` keep their words; a *single-asterisk span*
    (or _underscore span_) is an action ("*smiles*") and is dropped when it starts the
    sentence or has two or more words, otherwise it is emphasis ("I *really* do") and keeps
    its word. A chunk that is nothing but an action or a direction is skipped.

Each chunk carries `start`/`end`: its range in the raw text (tags and markup included),
which is how the turn engine cuts a message back to what the user actually heard.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TAG_WORD = r"[A-Za-z][A-Za-z_-]{0,23}"
TAG = rf"\[({TAG_WORD}(?: {TAG_WORD}){{0,2}})\]"     # "[happy]", "[laughing softly]": one to three words
TAG_RE = re.compile(rf"^\s*{TAG}\s*")
BRACKET_RE = re.compile(r"\s*\[[^\[\]\n]{0,400}\]")       # any [...] left once the leading tag is taken
OPENING_PAREN_RE = re.compile(r"^\s*\([^()\n]{1,400}\)\s*")  # "(smiling) Hello." or "(She waves.)"
OPENING_BRACKET_RE = re.compile(r"^\s*\[[^\[\]\n]{0,400}\]\s*")
# A parenthesis that reads as an action wherever it is: "(she smiles)", "(laughing)"
ACTION_PAREN_RE = re.compile(r"\s*\((?:(?:she|he|they|her|his|their)\b[^()\n]{0,400}|[A-Za-z]+ing)\)", re.IGNORECASE)
# One that opens a later sentence of the text: "Here it is! (Wren sits down.) Try it."
LATER_PAREN_RE = re.compile(r"([.!?…][\"'”’)\]*_]*|\n)[ \t]*\([^()\n]{1,400}\)(?=\s|$)")
# One that opens a stored reply or a line of it, or follows an emotion tag: "[happy] (smiling) Hi."
LINE_PAREN_RE = re.compile(rf"(?m)(^[ \t]*|{TAG}[ \t]*)\([^()\n]{{1,400}}\)[ \t]*")
# Directions in a stored reply, for the prompt's history: brackets that aren't emotion tags
NON_TAG_BRACKET_RE = re.compile(rf"[ \t]*\[(?!{TAG_WORD}(?: {TAG_WORD}){{0,2}}\])[^\[\]\n]{{0,400}}\]")
# A sentence end: terminators plus closing quotes/brackets/markup, or a line break
END_RE = re.compile(r"[.!?…]+[\"'”’)\]*_]*|\n")
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "e.g", "i.e", "approx", "dept"}
BREAK_RE = re.compile(r"[,;:]\s|\s[—–-]\s")
WORD_BEFORE_RE = re.compile(r"([A-Za-z][A-Za-z.]*)$")


@dataclass
class Chunk:
    index: int
    text: str             # clean text to show or speak
    emotion: str | None   # from a leading [tag], lower-case
    start: int            # range in the raw reply text
    end: int

    def to_dict(self):
        return {"index": self.index, "text": self.text, "emotion": self.emotion, "range": [self.start, self.end]}


def _asterisk_span(match):
    inner = match.group(1)
    if match.start() == 0 or len(inner.split()) >= 2:
        return " "          # an action: "*smiles*" at the start, "*leans closer*" anywhere
    return inner            # emphasis: "I *really* do"


def strip_markup(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", _asterisk_span, text)
    text = re.sub(r"(?<![\w_])_([^_\n]+)_(?![\w_])", _asterisk_span, text)    # "_leans closer_", not snake_case
    text = text.replace("*", "")
    text = text.replace("`", "")
    text = re.sub(r"^\s*#+\s+", "", text)
    return text


def _label_names(names) -> list[str]:
    """Each speaker name, plus its first word ("Wren Ashford" also matches "Wren")."""
    out = []
    for n in names or ():
        n = str(n or "").strip()
        for v in (n, n.split()[0] if n else ""):
            if v and v not in out:
                out.append(v)
    return sorted(out, key=len, reverse=True)


def _label_body(names) -> str | None:
    alts = "|".join(re.escape(n) for n in _label_names(names))
    if not alts:
        return None
    return rf"[ \t]*(?:\*\*|\*|__)?(?:{alts})(?:\*\*|\*|__)?[ \t]*:(?:\*\*|\*|__)?[ \t]*"


def label_re(names, multiline: bool = False):
    """A speaker label such as "Wren:", "**Wren:**" or "Wren :" at the start of the text (or of
    each line), or None when there are no names. Models trained on chat logs often open a
    reply with their own name; spoken aloud that would be read out as a word."""
    body = _label_body(names)
    if body is None:
        return None
    return re.compile(("^" if multiline else "") + body, re.IGNORECASE | (re.MULTILINE if multiline else 0))


def strip_labels(text: str, names) -> str:
    """`text` without speaker labels at its start or at the start of any line, also right after an
    emotion tag there ("[happy] Wren: Hi." -> "[happy] Hi.")."""
    body = _label_body(names)
    if body is None or not text:
        return text
    text = text.lstrip() if text[:1].isspace() else text
    text = re.sub("^" + body, "", text, flags=re.IGNORECASE | re.MULTILINE)
    return re.sub(rf"^([ \t]*\[{TAG_WORD}(?: {TAG_WORD}){{0,2}}\][ \t]*){body}", r"\1", text,
                  flags=re.IGNORECASE | re.MULTILINE)


def take_tag(text: str):
    """Split a leading emotion tag off `text`: (emotion or None, rest). The emotion is the tag's
    first word, lower-cased: "[Laughing softly]" -> "laughing"."""
    m = TAG_RE.match(text)
    if not m:
        return None, text
    return m.group(1).split()[0].lower(), text[m.end():]


def _drop_parens(text: str) -> str:
    """`text` without the parentheses that are directions wherever they are: action-like ones, and
    ones that open a sentence after another."""
    text = ACTION_PAREN_RE.sub(" ", text)
    while True:                         # "Hi! (smiling) (softly) You came." -> "Hi! You came."
        shorter = LATER_PAREN_RE.sub(r"\1", text)
        if shorter == text:
            return text
        text = shorter


def strip_directions(text: str) -> str:
    """`text` without stage directions: every [...] span, and parentheses that open a sentence or
    are all of it (module docstring). Take the leading emotion tag off first."""
    text = _drop_parens(BRACKET_RE.sub(" ", text))
    while True:                         # "(smiling) (softly) Hi." -> "Hi."
        m = OPENING_PAREN_RE.match(text)
        if not m:
            return text
        text = text[m.end():]


def _drop_opening_directions(text: str) -> str:
    """Directions in front of the text, up to an emotion tag or the words: "[gestures to the wine]
    (softly) [happy] Hi." -> "[happy] Hi."."""
    while True:
        if TAG_RE.match(text):
            return text
        m = OPENING_BRACKET_RE.match(text) or OPENING_PAREN_RE.match(text)
        if not m:
            return text
        text = text[m.end():]


def history_text(raw: str) -> str:
    """A stored reply for the prompt's history: stage directions in square brackets or parentheses
    removed, so the model doesn't learn from its own earlier replies to write them; emotion tags
    kept, so it goes on tagging."""
    out = _drop_parens(NON_TAG_BRACKET_RE.sub("", raw))
    while True:                         # "[happy] (smiling) (softly) Hi." -> "[happy] Hi."
        shorter = LINE_PAREN_RE.sub(r"\1", out)
        if shorter == out:
            break
        out = shorter
    if out == raw:
        return raw
    if not TAG_RE.sub("", out, count=1).strip():
        return ""                       # nothing but a direction
    out = re.sub(r"(?m)^[ \t]+|[ \t]+$", "", re.sub(r"[ \t]{2,}", " ", out))
    return re.sub(r"[ \t]+([,.!?…]|[;:](?![()]))", r"\1", out).strip()


def clean(segment: str):
    """(emotion, clean text) for one raw sentence or group of sentences."""
    emotion, text = take_tag(segment.strip())
    text = strip_markup(text)
    if emotion is None:                 # "*grins* [happy] Hi." or "[gestures to the wine] [happy] Hi."
        emotion, text = take_tag(_drop_opening_directions(text.strip()))
    text = strip_directions(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:…])", r"\1", text)      # "I love it [laughs] ." -> "I love it."
    return emotion, text


class SentenceChunker:
    def __init__(self, min_words: int = 4, max_chars: int = 200, speakers=()):
        self.min_words = max(1, min_words)
        self.label = label_re(speakers)                    # leading "Name:" to drop, or None
        self.label_lines = label_re(speakers, multiline=True)
        self.max_chars = max(40, max_chars)
        self.raw = ""            # everything fed so far
        self.pos = 0             # start of the text not yet cut into segments
        self.segments = []       # (start, end) sentences cut but not yet emitted
        self.chunks: list[Chunk] = []
        self.emitted_end = 0     # raw offset just past the last emitted chunk

    # ---- public ---------------------------------------------------------------

    def feed(self, text: str) -> list[Chunk]:
        if text:
            self.raw += text
        return self._drain(final=False)

    def flush(self) -> list[Chunk]:
        """The stream ended: emit everything that is left."""
        return self._drain(final=True)

    # ---- cutting --------------------------------------------------------------

    def _drain(self, final):
        while True:
            cut = self._find_end(self.pos, final)
            if cut is None:
                break
            self.segments.append((self.pos, cut))
            self.pos = cut
        if final and self.pos < len(self.raw):
            self.segments.append((self.pos, len(self.raw)))
            self.pos = len(self.raw)
        while len(self.raw) - self.pos > self.max_chars:   # a long run with no sentence end yet
            cut = self._soft_break(self.pos, self.pos + self.max_chars)
            self.segments.append((self.pos, cut))
            self.pos = cut

        out = []
        while self.segments:
            start, end = self.segments[0]
            used = 1
            while self._words(start, end) < self.min_words:
                if used < len(self.segments):
                    nstart, nend = self.segments[used]
                    if self._has_tag(nstart, nend) or nend - start > self.max_chars:
                        break
                    end, used = nend, used + 1
                elif final:
                    break
                else:
                    return out      # short so far: wait for the next sentence
            del self.segments[:used]
            out.extend(self._emit(start, end))
        return out

    def _find_end(self, pos, final):
        raw = self.raw
        for m in END_RE.finditer(raw, pos):
            end = m.end()
            if m.group() != "\n":
                if end >= len(raw):
                    return None     # cannot tell yet ("3." might become "3.5"); flush handles the end
                if not raw[end].isspace():
                    continue
                if self._abbreviation(pos, m.start(), m.group()):
                    continue
                if raw.count("*", pos, m.start()) % 2:
                    continue        # inside an *action span*
                opens = raw.count("(", pos, end) - raw.count(":(", pos, end) - raw.count(";(", pos, end)
                if raw.count("[", pos, end) > raw.count("]", pos, end) or opens > raw.count(")", pos, end):
                    continue        # inside a [direction] or (parenthesis): it ends with it (":(" is a face)
            while end < len(raw) and raw[end].isspace():
                end += 1
            return end
        return None

    def _abbreviation(self, pos, at, terminator):
        if terminator != ".":
            return False
        m = WORD_BEFORE_RE.search(self.raw, pos, at)
        if not m:
            return False
        word = m.group(1)
        return (word.lower() in ABBREVIATIONS or (len(word) == 1 and word.isupper())
                or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word) is not None)     # "p.m.", "U.S."

    def _soft_break(self, start, limit):
        """Where to cut raw[start:limit]: after a clause break, else at a space, else at `limit`."""
        floor = start + int((limit - start) * 0.4)
        best = None
        for m in BREAK_RE.finditer(self.raw, floor, limit):
            best = m.end()
        if best is None:
            space = self.raw.rfind(" ", floor, limit)
            best = space + 1 if space > start else limit
        return best

    # ---- emitting -------------------------------------------------------------

    def _words(self, start, end):
        return len(clean(self.raw[start:end])[1].split())

    def _has_tag(self, start, end):
        return TAG_RE.match(self.raw[start:end]) is not None   # "^" does not anchor at a pos argument

    def _emit(self, start, end):
        out, emotion = [], None
        while end - start > self.max_chars:
            cut = self._soft_break(start, start + self.max_chars)
            chunk = self._make(start, cut, emotion)
            if chunk:
                out.append(chunk)
                emotion = chunk.emotion     # the rest of the same sentence keeps its emotion
            start = cut
        chunk = self._make(start, end, emotion)
        if chunk:
            out.append(chunk)
        return out

    def _make(self, start, end, inherited=None):
        segment = self.raw[start:end]
        lead = len(segment) - len(segment.lstrip())
        trail = len(segment) - len(segment.rstrip())
        body = segment
        if self.label is not None:
            m = self.label.match(segment, lead)
            if m:                           # "Wren: [happy] Hi." -> "[happy] Hi."
                lead = m.end()
                body = segment[lead:]
            body = self.label_lines.sub("", body)
        emotion, text = clean(body)
        if self.label is not None and emotion is not None:
            m = self.label.match(text)      # "[happy] Wren: Hi." -> "Hi."
            if m:
                text = text[m.end():]
        if not text:
            return None     # whitespace, a lone tag or an action: consumed, not spoken
        chunk = Chunk(len(self.chunks), text, emotion or inherited, start + lead, end - trail)
        self.chunks.append(chunk)
        self.emitted_end = chunk.end
        return chunk


def split_text(text: str, min_words: int = 4, max_chars: int = 200, speakers=()) -> list[Chunk]:
    """Chunk a complete text in one go (greetings, stored messages)."""
    chunker = SentenceChunker(min_words, max_chars, speakers)
    return chunker.feed(text) + chunker.flush()


def display_text(raw: str, speakers=()) -> str:
    """A stored reply as the user sees it: emotion tags, markup and (given `speakers`) speaker
    labels removed."""
    return " ".join(c.text for c in split_text(raw or "", min_words=1, max_chars=10 ** 6, speakers=speakers))


def speakable(raw: str, speakers=()) -> str:
    """A whole line cleaned for speech the way reply chunks are (one-off `tts`): emotion tags,
    markup, actions and leading speaker labels removed."""
    return display_text(raw, speakers)
