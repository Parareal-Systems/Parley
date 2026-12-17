"""SQLite storage: characters, scenarios, chats, messages, flags, the actions fired in each chat
and each chat's rolling summary. Stdlib only.

One connection, used from the event loop thread. Every query is small and local, so
they run inline rather than in a thread pool.

Ids use AUTOINCREMENT so they are never reused: a regenerated reply must not get the id of
the one it replaced, or a late playback report would land on the wrong message.

Times are Unix seconds (float). JSON columns hold the card, bindings and message meta.

Schema changes are additive: new tables are created with IF NOT EXISTS, so an older database
gains them on the next start, and a new column (with a default) is added to an older table by
`_migrate` (`user_version` records the schema they belong to).

A database file that is damaged, or isn't SQLite at all, is set aside rather than used or
deleted (`Store.open`): renamed to <name>.broken-<time> with its -wal and -shm files, and a new
database is started in its place.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA_VERSION = 3
SCHEMA = """
CREATE TABLE IF NOT EXISTS characters (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT NOT NULL,
    card     TEXT NOT NULL,              -- normalised Character Card V2/V3 data (JSON)
    source   TEXT NOT NULL DEFAULT '',   -- seed | library | json | png
    created  REAL NOT NULL,
    updated  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS scenarios (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT NOT NULL,
    data     TEXT NOT NULL DEFAULT '{}', -- setting, flags, lore, profile (JSON; scenarios.py)
    created  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chats (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id INTEGER NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    scenario_id  INTEGER REFERENCES scenarios(id) ON DELETE SET NULL,
    bindings     TEXT NOT NULL DEFAULT '[]',
    title        TEXT NOT NULL DEFAULT '',
    created      REAL NOT NULL,
    updated      REAL NOT NULL,
    profile      TEXT NOT NULL DEFAULT ''   -- schema 3: the reply profile; '' = the server's (PARLEY_REPLY_PROFILE)
);
CREATE INDEX IF NOT EXISTS chats_by_character ON chats(character_id, updated);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,            -- user | char | narration | event | note | system
    sender     TEXT NOT NULL DEFAULT '',
    text       TEXT NOT NULL DEFAULT '', -- as written (emotion tags kept)
    heard_text TEXT,                     -- the part the user actually heard; NULL = all of it
    created    REAL NOT NULL,
    meta       TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS messages_by_chat ON messages(chat_id, id);
CREATE TABLE IF NOT EXISTS flags (
    chat_id      INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    set_at       REAL NOT NULL,
    expires_at   REAL,                   -- Unix time, or NULL
    expires_msgs INTEGER,                -- message count at which it expires, or NULL
    PRIMARY KEY (chat_id, name)
);
-- schema 2
CREATE TABLE IF NOT EXISTS actions_fired (
    chat_id  INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    name     TEXT NOT NULL,              -- a client-declared action (docs/PROTOCOL.md, Actions)
    count    INTEGER NOT NULL DEFAULT 0,
    last     REAL NOT NULL,              -- Unix time it last fired (cooldowns)
    PRIMARY KEY (chat_id, name)
);
CREATE TABLE IF NOT EXISTS summaries (
    chat_id  INTEGER PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE,
    text     TEXT NOT NULL,
    upto_id  INTEGER NOT NULL,           -- the last message it covers
    updated  REAL NOT NULL
);
"""
# Columns added to existing tables after the first schema: (table, column, definition). An older
# database gets them at startup (ALTER TABLE ... ADD COLUMN keeps its rows).
COLUMNS = [
    ("chats", "profile", "TEXT NOT NULL DEFAULT ''"),       # schema 3
]


def _loads(text, default):
    try:
        value = json.loads(text) if text else default
    except ValueError:
        return default
    return value if isinstance(value, type(default)) else default


def damaged(e: Exception) -> bool:
    """Whether an error opening a database means the file itself is bad ("file is not a database",
    "database disk image is malformed"), as opposed to locked, missing a folder or unreadable
    (OperationalError), which a new file wouldn't fix."""
    return isinstance(e, sqlite3.DatabaseError) and not isinstance(e, sqlite3.OperationalError)


class Store:
    set_aside: str | None = None    # Store.open: where a damaged file was moved, and why
    damage: str = ""

    def __init__(self, path):
        self._start(path)

    def _start(self, path, close_on_error=True):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        try:
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.execute("PRAGMA secure_delete = ON")     # deleted chats are overwritten, not just unlinked
            if self.path != ":memory:":
                self.db.execute("PRAGMA journal_mode = WAL")
            with self.db:
                self.db.executescript(SCHEMA)
                self._migrate()
                self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            check = self.db.execute("PRAGMA quick_check").fetchone()[0]
            if check != "ok":
                raise sqlite3.DatabaseError(f"quick_check: {check}")
        except BaseException:
            if close_on_error:
                self.db.close()
            raise

    @classmethod
    def open(cls, path) -> "Store":
        """The store at `path`. If the file is damaged or not a database, it is renamed to
        <name>.broken-<YYYYmmdd-HHMMSS> (with its -wal and -shm files) and a new database is made;
        `set_aside` and `damage` say so. Other errors (locked, no permission) are raised."""
        store = cls.__new__(cls)
        try:
            store._start(path, close_on_error=False)
            return store
        except BaseException as e:
            db = getattr(store, "db", None)
            if not damaged(e) or str(path) == ":memory:":
                if db is not None:
                    db.close()
                raise
            # Renamed while the failed connection is still open: closing it removes the -wal and
            # -shm files by name, so they must have their new names first.
            damage = str(e)
            moved = set_aside(Path(path))
            if db is not None:
                db.close()
        store = cls(path)
        store.set_aside, store.damage = str(moved), damage
        return store

    def _migrate(self):
        """Add the columns a database from an older schema lacks (COLUMNS)."""
        for table, column, definition in COLUMNS:
            have = {row["name"] for row in self.db.execute(f"PRAGMA table_info({table})")}
            if column not in have:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def close(self):
        self.db.close()

    # ---- characters -----------------------------------------------------------

    @staticmethod
    def _character(row, full=True):
        if row is None:
            return None
        card = _loads(row["card"], {})
        out = {"id": row["id"], "name": row["name"], "source": row["source"],
               "created": row["created"], "updated": row["updated"],
               "tags": card.get("tags") or [],
               "description": (card.get("description") or "")[:200]}
        if full:
            out["card"] = card
        return out

    def add_character(self, card: dict, source: str = "") -> dict:
        now = time.time()
        with self.db:
            cur = self.db.execute(
                "INSERT INTO characters (name, card, source, created, updated) VALUES (?, ?, ?, ?, ?)",
                (card["name"], json.dumps(card, ensure_ascii=False), source, now, now))
        return self.get_character(cur.lastrowid)

    def get_character(self, character_id) -> dict | None:
        row = self.db.execute("SELECT * FROM characters WHERE id = ?", (character_id,)).fetchone()
        return self._character(row)

    def list_characters(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM characters ORDER BY name COLLATE NOCASE, id").fetchall()
        return [self._character(r, full=False) for r in rows]

    def count_characters(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM characters").fetchone()[0]

    def update_character(self, character_id, card: dict) -> dict | None:
        """Replace a character's card (its name follows the card's). None if there is no such character."""
        with self.db:
            cur = self.db.execute(
                "UPDATE characters SET name = ?, card = ?, updated = ? WHERE id = ?",
                (card.get("name") or "Character", json.dumps(card, ensure_ascii=False), time.time(), character_id))
        return self.get_character(character_id) if cur.rowcount else None

    def delete_character(self, character_id) -> bool:
        """Deletes the character and, with it, its chats and their messages."""
        with self.db:
            cur = self.db.execute("DELETE FROM characters WHERE id = ?", (character_id,))
        return cur.rowcount > 0

    # ---- scenarios (scenarios.py validates and shapes the data) ----------------------

    def add_scenario(self, name: str, data: dict | None = None) -> dict:
        with self.db:
            cur = self.db.execute("INSERT INTO scenarios (name, data, created) VALUES (?, ?, ?)",
                                  (name, json.dumps(data or {}, ensure_ascii=False), time.time()))
        return self.get_scenario(cur.lastrowid)

    def had_scenarios(self) -> bool:
        """Whether there ever was one, deleted ones included (SQLite's own count for AUTOINCREMENT)."""
        return self.db.execute("SELECT 1 FROM sqlite_sequence WHERE name = 'scenarios'").fetchone() is not None

    def get_scenario(self, scenario_id) -> dict | None:
        row = self.db.execute("SELECT * FROM scenarios WHERE id = ?", (scenario_id,)).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "name": row["name"], "data": _loads(row["data"], {}), "created": row["created"]}

    def list_scenarios(self) -> list[dict]:
        rows = self.db.execute("SELECT id, name, created FROM scenarios ORDER BY name COLLATE NOCASE, id").fetchall()
        return [dict(r) for r in rows]

    def update_scenario(self, scenario_id, name: str, data: dict) -> dict | None:
        """Replace a scenario's name and data. None if there is no such scenario."""
        with self.db:
            cur = self.db.execute("UPDATE scenarios SET name = ?, data = ? WHERE id = ?",
                                  (name, json.dumps(data or {}, ensure_ascii=False), scenario_id))
        return self.get_scenario(scenario_id) if cur.rowcount else None

    def delete_scenario(self, scenario_id) -> bool:
        """Deletes a scenario. Its chats stay, with no scenario (scenario_id ON DELETE SET NULL)."""
        with self.db:
            cur = self.db.execute("DELETE FROM scenarios WHERE id = ?", (scenario_id,))
        return cur.rowcount > 0

    # ---- chats --------------------------------------------------------------------

    @staticmethod
    def _chat(row):
        if row is None:
            return None
        out = dict(row)
        out["bindings"] = _loads(out["bindings"], [])
        return out

    def create_chat(self, character_id: int, bindings: list | None = None, scenario_id=None, title="",
                    profile: str = "") -> dict:
        now = time.time()
        with self.db:
            cur = self.db.execute(
                "INSERT INTO chats (character_id, scenario_id, bindings, title, created, updated, profile) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (character_id, scenario_id, json.dumps(bindings or [], ensure_ascii=False), title, now, now,
                 profile or ""))
        return self.get_chat(cur.lastrowid)

    def set_chat_profile(self, chat_id, profile: str):
        """A chat's reply profile ("" = the server's)."""
        with self.db:
            self.db.execute("UPDATE chats SET profile = ? WHERE id = ?", (profile or "", chat_id))

    def get_chat(self, chat_id) -> dict | None:
        row = self.db.execute(
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS messages "
            "FROM chats c WHERE c.id = ?", (chat_id,)).fetchone()
        return self._chat(row)

    def list_chats(self, character_id=None, limit: int = 100) -> list[dict]:
        sql = ("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS messages "
               "FROM chats c")
        args = []
        if character_id is not None:
            sql += " WHERE c.character_id = ?"
            args.append(character_id)
        sql += " ORDER BY c.updated DESC, c.id DESC LIMIT ?"
        args.append(limit)
        return [self._chat(r) for r in self.db.execute(sql, args).fetchall()]

    def stale_chats(self, before: float) -> list[int]:
        """Ids of the chats last touched before `before` (Unix seconds), oldest first."""
        rows = self.db.execute("SELECT id FROM chats WHERE updated < ? ORDER BY updated", (before,)).fetchall()
        return [r["id"] for r in rows]

    def delete_chats(self, ids) -> int:
        """Delete chats with their messages, flags, fired actions and summaries (ON DELETE CASCADE).
        The WAL is then folded in and emptied, so their text doesn't linger there."""
        ids = list(ids)
        if not ids:
            return 0
        with self.db:
            n = self.db.executemany("DELETE FROM chats WHERE id = ?", [(i,) for i in ids]).rowcount
        if self.path != ":memory:":
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return n

    def touch_chat(self, chat_id):
        with self.db:
            self.db.execute("UPDATE chats SET updated = ? WHERE id = ?", (time.time(), chat_id))

    # ---- messages -----------------------------------------------------------------

    @staticmethod
    def _message(row):
        if row is None:
            return None
        out = dict(row)
        out["meta"] = _loads(out["meta"], {})
        return out

    def add_message(self, chat_id: int, role: str, sender: str, text: str,
                    heard_text: str | None = None, meta: dict | None = None) -> dict:
        now = time.time()
        with self.db:
            cur = self.db.execute(
                "INSERT INTO messages (chat_id, role, sender, text, heard_text, created, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (chat_id, role, sender, text, heard_text, now, json.dumps(meta or {}, ensure_ascii=False)))
            self.db.execute("UPDATE chats SET updated = ? WHERE id = ?", (now, chat_id))
        return self.get_message(cur.lastrowid)

    _UNSET = object()

    def update_message(self, message_id: int, text=_UNSET, heard_text=_UNSET, meta=_UNSET):
        sets, args = [], []
        if text is not Store._UNSET:
            sets.append("text = ?")
            args.append(text)
        if heard_text is not Store._UNSET:
            sets.append("heard_text = ?")
            args.append(heard_text)
        if meta is not Store._UNSET:
            sets.append("meta = ?")
            args.append(json.dumps(meta or {}, ensure_ascii=False))
        if not sets:
            return
        with self.db:
            self.db.execute(f"UPDATE messages SET {', '.join(sets)} WHERE id = ?", (*args, message_id))

    def get_message(self, message_id) -> dict | None:
        return self._message(self.db.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone())

    def list_messages(self, chat_id: int) -> list[dict]:
        rows = self.db.execute("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)).fetchall()
        return [self._message(r) for r in rows]

    def page_messages(self, chat_id: int, before_id: int | None = None, limit: int = 50) -> tuple[list[dict], bool]:
        """Up to `limit` messages before `before_id` (or the latest), oldest first, and whether
        there are older ones."""
        sql, args = "SELECT * FROM messages WHERE chat_id = ?", [chat_id]
        if before_id is not None:
            sql += " AND id < ?"
            args.append(before_id)
        rows = self.db.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit + 1)).fetchall()
        return [self._message(r) for r in reversed(rows[:limit])], len(rows) > limit

    def count_messages(self, chat_id: int) -> int:
        return self.db.execute("SELECT COUNT(*) FROM messages WHERE chat_id = ?", (chat_id,)).fetchone()[0]

    def delete_messages(self, ids) -> list[int]:
        """Delete messages. A chat's summary that covers one of them goes too (it would describe
        things that no longer happened); returns the ids of the chats that lost their summary."""
        ids = list(ids)
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        firsts = self.db.execute(f"SELECT chat_id, MIN(id) FROM messages WHERE id IN ({marks}) GROUP BY chat_id",
                                 ids).fetchall()
        dropped = []
        with self.db:
            for chat_id, first in firsts:
                cur = self.db.execute("DELETE FROM summaries WHERE chat_id = ? AND upto_id >= ?", (chat_id, first))
                if cur.rowcount:
                    dropped.append(chat_id)
            self.db.executemany("DELETE FROM messages WHERE id = ?", [(i,) for i in ids])
        return dropped

    # ---- flags --------------------------------------------------------------------

    def load_flags(self, chat_id: int) -> list[dict]:
        rows = self.db.execute("SELECT name, set_at, expires_at, expires_msgs FROM flags WHERE chat_id = ?",
                               (chat_id,)).fetchall()
        return [dict(r) for r in rows]

    def save_flags(self, chat_id: int, rows: list[dict]):
        with self.db:
            self.db.execute("DELETE FROM flags WHERE chat_id = ?", (chat_id,))
            self.db.executemany(
                "INSERT INTO flags (chat_id, name, set_at, expires_at, expires_msgs) VALUES (?, ?, ?, ?, ?)",
                [(chat_id, r["name"], r["set_at"], r.get("expires_at"), r.get("expires_msgs")) for r in rows])

    # ---- actions fired (once, cooldown) ------------------------------------------------

    def load_actions_fired(self, chat_id: int) -> dict[str, dict]:
        """{action name: {"count", "last"}} for the actions that have fired in a chat."""
        rows = self.db.execute("SELECT name, count, last FROM actions_fired WHERE chat_id = ?", (chat_id,)).fetchall()
        return {r["name"]: {"count": r["count"], "last": r["last"]} for r in rows}

    def action_fired(self, chat_id: int, name: str, at: float | None = None) -> dict:
        """Count one firing of an action in a chat; returns its new {"count", "last"}."""
        at = time.time() if at is None else at
        with self.db:
            self.db.execute(
                "INSERT INTO actions_fired (chat_id, name, count, last) VALUES (?, ?, 1, ?) "
                "ON CONFLICT (chat_id, name) DO UPDATE SET count = count + 1, last = excluded.last",
                (chat_id, name, at))
        return self.load_actions_fired(chat_id)[name]

    # ---- summaries ----------------------------------------------------------------------

    def get_summary(self, chat_id: int) -> dict | None:
        """A chat's rolling summary: {"text", "upto_id", "updated"}, or None."""
        row = self.db.execute("SELECT text, upto_id, updated FROM summaries WHERE chat_id = ?", (chat_id,)).fetchone()
        return dict(row) if row is not None else None

    def set_summary(self, chat_id: int, text: str, upto_id: int):
        with self.db:
            self.db.execute(
                "INSERT INTO summaries (chat_id, text, upto_id, updated) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (chat_id) DO UPDATE SET text = excluded.text, upto_id = excluded.upto_id, "
                "updated = excluded.updated", (chat_id, text, upto_id, time.time()))

    def clear_summary(self, chat_id: int) -> bool:
        with self.db:
            cur = self.db.execute("DELETE FROM summaries WHERE chat_id = ?", (chat_id,))
        return cur.rowcount > 0


def set_aside(path: Path) -> Path:
    """Rename a database file and its -wal and -shm companions to <name>.broken-<time>[-n]."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target, n = path.with_name(f"{path.name}.broken-{stamp}"), 1
    while target.exists():
        n += 1
        target = path.with_name(f"{path.name}.broken-{stamp}-{n}")
    for suffix in ("", "-wal", "-shm"):
        src = path.with_name(path.name + suffix)
        if src.exists():
            src.rename(target.with_name(target.name + suffix))
    return target
