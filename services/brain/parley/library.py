"""The character library: default characters that come with the server, to add from. Stdlib only.

An empty server starts with the sample character alone (seed.py); the others wait here until somebody
adds them. library.json is a list of cards, one for each voice that the voice service has built in or
brings along as a recording, in the form of `character.create`'s fields, with `voice` as the voice's name.
Each is named after its voice.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from .cards import blank_card, edit_card, normalize
from .seed import DEFAULT_CARD

FILE = Path(__file__).with_name("library.json")
TAGS = ["parley", "default", "sfw"]


def entry_id(name: str) -> str:
    """What a character is called in an address: "Wren's Aunt" -> "wren-s-aunt", without accents."""
    plain = unicodedata.normalize("NFKD", name.replace("ı", "i")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


@lru_cache(maxsize=1)
def cards() -> dict[str, dict]:
    """id -> card, the sample character first. Don't change what it returns: it is kept."""
    out = {}
    for card in [normalize(DEFAULT_CARD)] + [
            edit_card(blank_card(), dict(fields, tags=TAGS, voice={"voice": fields["voice"]}))[0]
            for fields in json.loads(FILE.read_text(encoding="utf-8"))]:
        out[entry_id(card["name"])] = card
    return out


def entries(names=()) -> list[dict]:
    """What a page needs to choose from. `names` are the characters the server has (for `added`)."""
    names = set(names)
    out = []
    for key, card in cards().items():
        own = card["extensions"]["parley"]
        out.append({"id": key, "name": card["name"], "voice": own.get("voice") or None,
                    "temperament": own.get("temperament"), "description": card["description"],
                    "first_mes": card["first_mes"], "added": card["name"] in names})
    return out


def card(key: str) -> dict | None:
    """A copy of one card, for a new character; None if the library has no such id."""
    found = cards().get(key)
    return json.loads(json.dumps(found)) if found else None
