"""Character Card V1/V2/V3 import from JSON or PNG, and export as JSON. Stdlib only.

PNG cards carry the card as base64 JSON in a text chunk: keyword "ccv3" (V3) or "chara"
(V2, and V3 cards written for older readers). tEXt, zTXt and iTXt chunks are all read;
"ccv3" wins when both are present.

The result of `load_card` is the card's `data` object, normalised: every V2 field is
present with the right type, unknown fields (V3 extras such as assets or nickname) are
kept as they were, plus `spec` / `spec_version` recording what was imported.
"""
from __future__ import annotations

import base64
import binascii
import json
import struct
import zlib

from . import temperament

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_CARD_BYTES = 8 * 1024 * 1024      # decoded JSON
MAX_TEXT_CHUNK = 16 * 1024 * 1024     # one decompressed PNG text chunk
TEXT_FIELDS = ("name", "description", "personality", "scenario", "first_mes", "mes_example",
               "system_prompt", "post_history_instructions", "creator_notes", "creator", "character_version")
LIST_FIELDS = ("alternate_greetings", "tags")
# TavernAI / Pygmalion V1 names, mapped to V2
LEGACY_FIELDS = {"char_name": "name", "char_persona": "personality", "world_scenario": "scenario",
                 "char_greeting": "first_mes", "example_dialogue": "mes_example"}


class CardError(ValueError):
    """The file is not a usable character card. The message is shown to the user."""


def _inflate(data: bytes) -> bytes:
    d = zlib.decompressobj()
    try:
        out = d.decompress(data, MAX_TEXT_CHUNK)
    except zlib.error:
        raise CardError("A compressed text chunk in the PNG is damaged") from None
    if d.unconsumed_tail:
        raise CardError("A text chunk in the PNG is too large")
    return out


def png_text_chunks(data: bytes) -> dict[str, str]:
    """keyword -> text for every tEXt / zTXt / iTXt chunk (the first one of each keyword wins)."""
    if not data.startswith(PNG_SIGNATURE):
        raise CardError("Not a PNG file")
    out, pos = {}, len(PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if len(body) < length:
            raise CardError("The PNG file is truncated")
        pos += 12 + length                      # length + type + body + CRC
        if kind == b"IEND":
            break
        if kind not in (b"tEXt", b"zTXt", b"iTXt"):
            continue
        key, sep, rest = body.partition(b"\0")
        if not sep:
            continue
        try:
            keyword = key.decode("latin-1")
            if kind == b"tEXt":
                text = rest.decode("latin-1")
            elif kind == b"zTXt":
                text = _inflate(rest[1:]).decode("latin-1")    # rest[0] = method, always 0 (zlib)
            else:
                compressed, rest = rest[0], rest[2:]           # flag, method
                _lang, _, rest = rest.partition(b"\0")
                _translated, _, text_bytes = rest.partition(b"\0")
                text = (_inflate(text_bytes) if compressed else text_bytes).decode("utf-8")
        except (IndexError, UnicodeDecodeError):
            continue
        out.setdefault(keyword, text)
    return out


def _decode_payload(text: str) -> dict:
    """A PNG text payload: base64 JSON as the format says, or plain JSON as some tools write it."""
    text = text.strip()
    if text.startswith("{"):
        raw = text.encode("utf-8")
    else:
        try:
            raw = base64.b64decode(text + "=" * (-len(text) % 4), validate=False)
        except (binascii.Error, ValueError):
            raise CardError("The card data in the PNG is not valid base64") from None
    return _parse_json_bytes(raw)


def _parse_json_bytes(raw: bytes) -> dict:
    if len(raw) > MAX_CARD_BYTES:
        raise CardError("The card is too large")
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise CardError("The card is not valid JSON") from None
    if not isinstance(obj, dict):
        raise CardError("The card must be a JSON object")
    return obj


def parse_png(data: bytes) -> dict:
    chunks = png_text_chunks(data)
    lower = {k.lower(): v for k, v in chunks.items()}
    for keyword in ("ccv3", "chara"):
        if keyword in lower:
            return _decode_payload(lower[keyword])
    raise CardError("This PNG has no character card in it (no 'chara' or 'ccv3' text chunk)")


def normalize(obj: dict) -> dict:
    """The card's data object with every V2 field present and well-typed."""
    if not isinstance(obj, dict):
        raise CardError("The card must be a JSON object")
    spec = obj.get("spec") if isinstance(obj.get("spec"), str) else ""
    spec_version = str(obj.get("spec_version") or "")
    if isinstance(obj.get("data"), dict):
        data = dict(obj["data"])
    else:
        data = dict(obj)
        for old, new in LEGACY_FIELDS.items():
            if old in data and new not in data:
                data[new] = data[old]
        spec = spec or "chara_card_v1"
    for name in TEXT_FIELDS:
        value = data.get(name)
        data[name] = "" if value is None or isinstance(value, (dict, list)) else str(value)
    for name in LIST_FIELDS:
        value = data.get(name)
        data[name] = [str(v) for v in value if isinstance(v, (str, int, float))] if isinstance(value, list) else []
    if not isinstance(data.get("character_book"), dict):
        data["character_book"] = None
    if not isinstance(data.get("extensions"), dict):
        data["extensions"] = {}
    data["name"] = " ".join(data["name"].split())[:100]
    if not data["name"]:
        raise CardError("This card has no character name")
    data["spec"] = spec or "chara_card_v2"
    data["spec_version"] = spec_version or {"chara_card_v3": "3.0", "chara_card_v1": "1.0"}.get(data["spec"], "2.0")
    return data


def load_card(data: bytes) -> tuple[dict, str]:
    """(normalised card, "png" or "json") from a file's bytes."""
    if not data:
        raise CardError("The file is empty")
    if data.startswith(PNG_SIGNATURE):
        return normalize(parse_png(data)), "png"
    return normalize(_parse_json_bytes(data)), "json"


def export_card(card: dict) -> dict:
    """The stored card as a card file: {"spec", "spec_version", "data"}, for any card reader and for `load_card`,
    which gives the same card back. V3 cards stay V3; everything else is written as V2."""
    data = json.loads(json.dumps(card or {}))       # a deep copy
    spec, version = data.pop("spec", ""), data.pop("spec_version", "")
    if data.get("character_book") is None:
        data.pop("character_book", None)            # optional in V2, and null trips some readers
    if spec == "chara_card_v3":
        return {"spec": spec, "spec_version": version or "3.0", "data": data}
    return {"spec": "chara_card_v2", "spec_version": "2.0", "data": data}


def card_file_name(name: str) -> str:
    """A safe file name for a character's exported card."""
    clean = "".join(c if c.isalnum() or c in " -_" else "_" for c in str(name or ""))
    return (" ".join(clean.split())[:60].strip() or "character") + ".json"


def png_chunk(kind: bytes, body: bytes) -> bytes:
    """One PNG chunk with its CRC (handy for writing cards and for tests)."""
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


# ---- editing (WebSocket character.get / character.update / character.create) ------------------

EDIT_TEXT_FIELDS = ("name", "description", "personality", "scenario", "first_mes", "mes_example",
                    "system_prompt", "post_history_instructions", "creator_notes")
VOICE_KEYS = ("voice", "fx", "rate", "pitch", "volume", "language")
ATTITUDE_KEYS = ("wins_over", "puts_off", "attitude_start")     # attitude.py
MAX_NAME = 100
MAX_FIELD = 32000           # characters in one text field
MAX_TAGS, MAX_TAG = 50, 60
MAX_MODEL = 200             # characters in a model id


def card_model(card: dict) -> str:
    """The chat model a card names for its replies (extensions.parley.model), or "" for the
    server's choice."""
    ext = ((card or {}).get("extensions") or {}).get("parley")
    value = ext.get("model") if isinstance(ext, dict) else None
    return value.strip() if isinstance(value, str) else ""


def card_view(character: dict) -> dict:
    """The editable part of a stored character, as `character` frames carry it."""
    card = character.get("card") or {}
    ext = (card.get("extensions") or {}).get("parley")
    ext = ext if isinstance(ext, dict) else {}
    out = {"id": character["id"], "name": str(card.get("name") or character.get("name") or "")}
    for name in EDIT_TEXT_FIELDS[1:]:
        value = card.get(name)
        out[name] = value if isinstance(value, str) else ""
    out["tags"] = [str(t) for t in card.get("tags") or [] if isinstance(t, (str, int, float))]
    out["voice"] = {k: None if ext.get(k) == "" else ext.get(k) for k in VOICE_KEYS}     # "" = not set
    out["attitude"] = {k: ext.get(k) for k in ATTITUDE_KEYS}
    out["temperament"] = temperament.name_of(card) or None
    out["model"] = card_model(card) or None
    return out


def edit_card(card: dict, fields) -> tuple[dict, set]:
    """A copy of `card` with `fields` applied (a partial update, names as in card_view).
    Returns (card, names of the fields that changed). Raises ValueError with a user-facing text."""
    from .speech import patch_parley_extension      # speech is stdlib too; imported here to keep cards standalone

    if not isinstance(fields, dict):
        raise ValueError("'fields' must be an object, e.g. {\"description\": \"...\"}.")
    unknown = set(fields) - set(EDIT_TEXT_FIELDS) - {"tags", "voice", "attitude", "temperament", "model"}
    if unknown:
        raise ValueError(f"Unknown field '{str(sorted(unknown)[0])[:40]}'. Fields: "
                         f"{', '.join(EDIT_TEXT_FIELDS)}, tags, voice, attitude, temperament, model.")
    out = json.loads(json.dumps(card or {}))        # a deep copy
    changed = set()
    for name in EDIT_TEXT_FIELDS:
        if name not in fields:
            continue
        value = fields[name]
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"'{name}' must be a string.")
        if name == "name":
            value = " ".join(value.split())
            if not value:
                raise ValueError("'name' must not be empty.")
            if len(value) > MAX_NAME:
                raise ValueError(f"'name' is longer than {MAX_NAME} characters.")
        elif len(value) > MAX_FIELD:
            raise ValueError(f"'{name}' is longer than {MAX_FIELD} characters.")
        if out.get(name) != value:
            out[name] = value
            changed.add(name)
    if "tags" in fields:
        tags = fields["tags"]
        if tags is None:
            tags = []
        if not isinstance(tags, list) or len(tags) > MAX_TAGS or not all(isinstance(t, str) for t in tags):
            raise ValueError(f"'tags' must be a list of at most {MAX_TAGS} strings.")
        clean = []
        for t in tags:
            t = " ".join(t.split())
            if len(t) > MAX_TAG:
                raise ValueError(f"A tag is longer than {MAX_TAG} characters.")
            if t and t not in clean:
                clean.append(t)
        if (out.get("tags") or []) != clean:
            out["tags"] = clean
            changed.add("tags")
    if "voice" in fields:
        voice = fields["voice"]
        if not isinstance(voice, dict):
            raise ValueError("'voice' must be an object, e.g. {\"voice\": \"clone: narrator.wav\", \"fx\": null}.")
        extra = set(voice) - set(VOICE_KEYS)
        if extra:
            raise ValueError(f"Unknown voice setting '{str(sorted(extra)[0])[:40]}'. Known: {', '.join(VOICE_KEYS)}.")
        before = card_view({"id": 0, "card": out})["voice"]
        out = patch_parley_extension(out, voice)
        if card_view({"id": 0, "card": out})["voice"] != before:
            changed.add("voice")
    if "attitude" in fields:
        value = fields["attitude"]
        if not isinstance(value, dict) or set(value) - set(ATTITUDE_KEYS):
            raise ValueError(f"'attitude' must be an object with {', '.join(ATTITUDE_KEYS)}.")
        before = card_view({"id": 0, "card": out})["attitude"]
        out = patch_parley_extension(out, value)
        if card_view({"id": 0, "card": out})["attitude"] != before:
            changed.add("attitude")
    if "temperament" in fields:
        before = temperament.name_of(out)
        out = patch_parley_extension(out, {"temperament": fields["temperament"]})
        if temperament.name_of(out) != before:
            changed.add("temperament")
    if "model" in fields:
        value = fields["model"]
        if value is None:
            value = ""
        if not isinstance(value, str) or len(value.strip()) > MAX_MODEL:
            raise ValueError("'model' is a model id from the model list (a string), or null for the server's model.")
        value = value.strip()
        if value != card_model(out):
            extensions = out.get("extensions") if isinstance(out.get("extensions"), dict) else {}
            ext = extensions.get("parley") if isinstance(extensions.get("parley"), dict) else {}
            if value:
                ext["model"] = value
            else:
                ext.pop("model", None)
            extensions["parley"] = ext
            out["extensions"] = extensions
            changed.add("model")
    return out, changed


def blank_card(name: str = "New character") -> dict:
    return normalize({"spec": "chara_card_v2", "spec_version": "2.0", "data": {"name": name}})


def copy_card(card: dict) -> dict:
    """A copy of a card for a new character: everything kept, " (copy)" added to the name."""
    out = json.loads(json.dumps(card or {}))
    name = str(out.get("name") or "Character")
    suffix = " (copy)"
    out["name"] = name[:MAX_NAME - len(suffix)].rstrip() + suffix
    return out
