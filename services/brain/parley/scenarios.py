"""Scenarios (docs/PROTOCOL.md, Scenarios): what a new chat can start from. Stdlib only.

A scenario is a setting (prompt text, next to the card's own scenario field), flags a new chat
starts with, keyword lore merged with the card's, and a reply profile:

    {"id", "name", "setting", "flags": [flag names], "lore": [{"keys": [str], "text"}],
     "profile": "" | "quiet" | "balanced" | "talkative"}

The store keeps `name` in its own column and the rest as JSON (`data`). `scenario_view` reads
any stored data defensively; `edit_scenario` validates a client's partial update.
"""
from __future__ import annotations

import json

from .chatstate import NAME_RE
from .config import PROFILES

FIELDS = ("name", "setting", "flags", "lore", "profile")
MAX_NAME = 100
MAX_SETTING = 8000
MAX_FLAGS = 64
MAX_LORE = 100
MAX_LORE_TEXT = 2000
MAX_KEYS = 20
MAX_KEY = 100


def scenario_view(row: dict | None) -> dict | None:
    """A stored scenario ({id, name, data}) as `scenario` frames carry it."""
    if row is None:
        return None
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    setting = data.get("setting")
    flags = data.get("flags") if isinstance(data.get("flags"), list) else []
    lore = []
    for entry in data.get("lore") if isinstance(data.get("lore"), list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("text"), str) and isinstance(entry.get("keys"), list):
            lore.append({"keys": [str(k) for k in entry["keys"] if isinstance(k, str)], "text": entry["text"]})
    profile = data.get("profile")
    return {"id": row["id"], "name": str(row.get("name") or ""),
            "setting": setting if isinstance(setting, str) else "",
            "flags": [f for f in flags if isinstance(f, str)],
            "lore": lore,
            "profile": profile if profile in PROFILES else ""}


def scenario_data(view: dict) -> dict:
    """What the store keeps as `data` for a scenario (everything but its id and name)."""
    return {k: view[k] for k in FIELDS if k != "name"}


def brief(view: dict | None) -> dict | None:
    """{id, name}, as `lists` and `session.started` carry a scenario."""
    return {"id": view["id"], "name": view["name"]} if view else None


def blank_scenario(name: str = "New scenario") -> dict:
    return {"name": name, "setting": "", "flags": [], "lore": [], "profile": ""}


def copy_scenario(view: dict) -> dict:
    """A copy of a scenario for a new one: everything kept, " (copy)" added to the name."""
    out = json.loads(json.dumps({k: view[k] for k in FIELDS}))
    suffix = " (copy)"
    out["name"] = str(out.get("name") or "Scenario")[:MAX_NAME - len(suffix)].rstrip() + suffix
    return out


def _flags(value) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_FLAGS:
        raise ValueError(f"'flags' must be a list of at most {MAX_FLAGS} flag names.")
    out = []
    for name in value:
        if not isinstance(name, str) or not NAME_RE.fullmatch(name.strip()):
            raise ValueError(f"Bad flag name {str(name)[:40]!r}: 1-64 characters, letters, digits and _ . : -")
        if name.strip() not in out:
            out.append(name.strip())
    return out


def _lore(value) -> list[dict]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_LORE:
        raise ValueError(f"'lore' must be a list of at most {MAX_LORE} entries {{keys, text}}.")
    out = []
    for i, entry in enumerate(value):
        what = f"Lore entry {i + 1}"
        if not isinstance(entry, dict) or set(entry) - {"keys", "text"}:
            raise ValueError(f"{what} must be an object {{keys: [words], text}}.")
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{what}: 'text' is required.")
        if len(text) > MAX_LORE_TEXT:
            raise ValueError(f"{what}: 'text' is longer than {MAX_LORE_TEXT} characters.")
        keys = entry.get("keys")
        if not isinstance(keys, list) or not 1 <= len(keys) <= MAX_KEYS or not all(isinstance(k, str) for k in keys):
            raise ValueError(f"{what}: 'keys' must be a list of 1-{MAX_KEYS} words or phrases.")
        clean = []
        for k in keys:
            k = " ".join(k.split())
            if not k or len(k) > MAX_KEY:
                raise ValueError(f"{what}: each key is 1-{MAX_KEY} characters.")
            if k not in clean:
                clean.append(k)
        out.append({"keys": clean, "text": text.strip()})
    return out


def edit_scenario(view: dict, fields) -> tuple[dict, set]:
    """A copy of a scenario view with `fields` applied (a partial update). Returns (view, names of
    the fields that changed). Raises ValueError with a user-facing text."""
    if not isinstance(fields, dict):
        raise ValueError("'fields' must be an object, e.g. {\"setting\": \"...\"}.")
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"Unknown field '{str(sorted(unknown)[0])[:40]}'. Fields: {', '.join(FIELDS)}.")
    out = json.loads(json.dumps(view))
    new = {}
    if "name" in fields:
        name = fields["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("'name' must be a string, and not empty.")
        name = " ".join(name.split())
        if len(name) > MAX_NAME:
            raise ValueError(f"'name' is longer than {MAX_NAME} characters.")
        new["name"] = name
    if "setting" in fields:
        setting = fields["setting"]
        if setting is None:
            setting = ""
        if not isinstance(setting, str):
            raise ValueError("'setting' must be a string.")
        if len(setting) > MAX_SETTING:
            raise ValueError(f"'setting' is longer than {MAX_SETTING} characters.")
        new["setting"] = setting.strip()
    if "flags" in fields:
        new["flags"] = _flags(fields["flags"])
    if "lore" in fields:
        new["lore"] = _lore(fields["lore"])
    if "profile" in fields:
        profile = fields["profile"]
        if profile is None:
            profile = ""
        if profile != "" and profile not in PROFILES:
            raise ValueError(f"'profile' is \"\" (the server's) or one of {', '.join(PROFILES)}.")
        new["profile"] = profile
    changed = {k for k, v in new.items() if out.get(k) != v}
    out.update(new)
    return out, changed


def lore_book(view: dict | None) -> dict | None:
    """A scenario's lore as a character_book, so prompt.select_lore picks it like the card's."""
    if not view or not view.get("lore"):
        return None
    return {"entries": [{"keys": e["keys"], "content": e["text"]} for e in view["lore"]]}
