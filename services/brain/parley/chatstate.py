"""Per-chat contexts and flags (docs/ARCHITECTURE.md, Data model). Stdlib only.

Contexts
    key -> {text, when, position, ttl}. Keys are namespaced by their source ("scene",
    "body.<char>", "client.<name>"), and a newer value replaces only the same key. `when`
    is a flag expression; a context whose expression is false is left out of the prompt.
    `position` is "tail" (default, the volatile end of the prompt) or "system" (the stable
    block; changing it costs a full prompt re-read, so use it for things that rarely change).

Flags
    Namespaced names such as "pose.sitting". Setting one with `exclusive` clears the others
    in its namespace. A flag can expire after `ttl` seconds or `ttl_msgs` further messages.

Flag expressions
    name            set (a trailing ".*" matches any flag in that namespace: "pose.*")
    !x              not
    a & b, a , b    and
    a | b           or
    ( ... )         grouping
    An empty expression is true.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,63}")
KEY_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,99}")
MAX_CONTEXTS = 64
MAX_CONTEXT_CHARS = 4000
MAX_FLAGS = 256


class StateError(ValueError):
    """Bad input from a client; the message goes back in an `error` frame."""


class FlagExprError(StateError):
    pass


# ---- flag expressions -------------------------------------------------------------

_TOKEN_RE = re.compile(r"\s*(?:([()!&|,])|([A-Za-z0-9_][A-Za-z0-9_.:-]*\*?))")


def _tokenize(expr: str):
    tokens, pos = [], 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m or m.end() == pos:
            raise FlagExprError(f"Cannot read the flag expression at '{expr[pos:pos + 12]}'")
        tokens.append(m.group(1) or ("name", m.group(2)))
        pos = m.end()
        while pos < len(expr) and expr[pos].isspace():
            pos += 1
    return tokens


def compile_flag_expr(expr: str):
    """A function flags(set of names) -> bool. Raises FlagExprError on bad syntax."""
    if not expr or not expr.strip():
        return lambda flags: True
    if len(expr) > 500:
        raise FlagExprError("The flag expression is too long")
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def parse_or():
        left = parse_and()
        while peek() == "|":
            take()
            right, prev = parse_and(), left
            left = lambda f, a=prev, b=right: a(f) or b(f)  # noqa: E731
        return left

    def parse_and():
        left = parse_not()
        while peek() in ("&", ","):
            take()
            right, prev = parse_not(), left
            left = lambda f, a=prev, b=right: a(f) and b(f)  # noqa: E731
        return left

    def parse_not():
        if peek() == "!":
            take()
            inner = parse_not()
            return lambda f: not inner(f)
        return parse_atom()

    def parse_atom():
        tok = peek()
        if tok == "(":
            take()
            inner = parse_or()
            if peek() != ")":
                raise FlagExprError("A '(' in the flag expression is not closed")
            take()
            return inner
        if isinstance(tok, tuple):
            take()
            name = tok[1]
            if name.endswith("*"):
                prefix = name[:-1]
                return lambda f: any(n.startswith(prefix) for n in f)
            return lambda f: name in f
        raise FlagExprError("The flag expression is incomplete" if tok is None
                            else f"Unexpected '{tok}' in the flag expression")

    fn = parse_or()
    if pos != len(tokens):
        raise FlagExprError(f"Unexpected '{tokens[pos] if isinstance(tokens[pos], str) else tokens[pos][1]}' "
                            "in the flag expression")
    return fn


def eval_flag_expr(expr: str, flags) -> bool:
    return compile_flag_expr(expr)(set(flags))


# ---- contexts -----------------------------------------------------------------------

@dataclass
class Context:
    key: str
    text: str
    when: str = ""
    position: str = "tail"
    expires_at: float | None = None
    updated: float = 0.0

    def to_dict(self):
        return {"key": self.key, "text": self.text, "when": self.when, "position": self.position,
                "expires_at": self.expires_at}


class Contexts:
    def __init__(self):
        self._items: dict[str, Context] = {}
        self._compiled: dict[str, object] = {}

    def set(self, key, text, when="", position="tail", ttl=None, now=None) -> Context:
        now = time.time() if now is None else now
        if not isinstance(key, str) or not KEY_RE.fullmatch(key):
            raise StateError("A context key is 1-100 characters: letters, digits and _ . : / -")
        if not isinstance(text, str):
            raise StateError("A context's text must be a string")
        if len(text) > MAX_CONTEXT_CHARS:
            raise StateError(f"A context's text is limited to {MAX_CONTEXT_CHARS} characters")
        position = position or "tail"
        if position not in ("tail", "system"):
            raise StateError("A context's position is 'tail' or 'system'")
        when = when or ""
        if not isinstance(when, str):
            raise StateError("A context's 'when' must be a flag expression string")
        compiled = compile_flag_expr(when)
        expires = None
        if ttl is not None:
            if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0:
                raise StateError("A context's ttl is a number of seconds above 0")
            expires = now + float(ttl)
        if key not in self._items and len(self._items) >= MAX_CONTEXTS:
            self.purge(now)
            if len(self._items) >= MAX_CONTEXTS:
                raise StateError(f"Too many contexts (at most {MAX_CONTEXTS}); clear some first")
        ctx = Context(key, text, when, position, expires, now)
        self._items[key] = ctx
        self._compiled[key] = compiled
        return ctx

    def clear(self, key=None, prefix=None) -> int:
        """Remove one key, or every key starting with `prefix`. Returns how many went."""
        if key:
            gone = [key] if key in self._items else []
        elif prefix:
            gone = [k for k in self._items if k.startswith(prefix)]
        else:
            raise StateError("context.clear needs a key or a prefix")
        for k in gone:
            del self._items[k]
            self._compiled.pop(k, None)
        return len(gone)

    def purge(self, now=None):
        now = time.time() if now is None else now
        for k in [k for k, c in self._items.items() if c.expires_at is not None and c.expires_at <= now]:
            del self._items[k]
            self._compiled.pop(k, None)

    def all(self, now=None) -> list[Context]:
        self.purge(now)
        return sorted(self._items.values(), key=lambda c: c.key)

    def active(self, flags, now=None) -> list[Context]:
        """The contexts that go into the prompt: unexpired, and `when` holds for `flags`."""
        flags = set(flags)
        return [c for c in self.all(now) if self._compiled[c.key](flags)]


# ---- flags ---------------------------------------------------------------------------

class Flags:
    def __init__(self, rows=()):
        self._flags: dict[str, dict] = {r["name"]: dict(r) for r in rows}

    @staticmethod
    def _check_name(name):
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise StateError(f"Bad flag name {str(name)[:40]!r}: 1-64 characters, letters, digits and _ . : -")
        return name

    def apply(self, set_items=(), clear_items=(), now=None, msg_count=0) -> bool:
        """Clear, then set. Items to set are names or {name, ttl?, ttl_msgs?, exclusive?}.
        Items to clear are names, or "ns.*" for a whole namespace. Returns whether anything changed."""
        now = time.time() if now is None else now
        if not isinstance(set_items, list) or not isinstance(clear_items, list):
            raise StateError("flags.set takes lists: {set: [...], clear: [...]}")
        parsed = []
        for item in set_items:
            if isinstance(item, str):
                item = {"name": item}
            if not isinstance(item, dict):
                raise StateError("Each flag to set is a name or an object with a name")
            name = self._check_name(item.get("name"))
            ttl, ttl_msgs = item.get("ttl"), item.get("ttl_msgs")
            for value, what in ((ttl, "ttl"), (ttl_msgs, "ttl_msgs")):
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
                    raise StateError(f"A flag's {what} must be a number above 0")
            parsed.append((name, ttl, ttl_msgs, bool(item.get("exclusive"))))
        for name in clear_items:
            if not isinstance(name, str) or not (NAME_RE.fullmatch(name) or
                                                 (name.endswith(".*") and NAME_RE.fullmatch(name[:-2]))):
                raise StateError(f"Bad flag name to clear: {str(name)[:40]!r}")

        before = dict(self._flags)
        for name in clear_items:
            if name.endswith(".*"):
                for k in [k for k in self._flags if k.startswith(name[:-1])]:
                    del self._flags[k]
            else:
                self._flags.pop(name, None)
        for name, ttl, ttl_msgs, exclusive in parsed:
            if exclusive and "." in name:
                namespace = name.rsplit(".", 1)[0] + "."
                for k in [k for k in self._flags if k.startswith(namespace) and k != name]:
                    del self._flags[k]
            self._flags[name] = {
                "name": name, "set_at": now,
                "expires_at": now + float(ttl) if ttl else None,
                "expires_msgs": msg_count + int(ttl_msgs) if ttl_msgs else None,
            }
        if len(self._flags) > MAX_FLAGS:
            self._flags = before
            raise StateError(f"Too many flags (at most {MAX_FLAGS})")
        return self._flags != before

    def expire(self, now=None, msg_count=0) -> bool:
        now = time.time() if now is None else now
        gone = [k for k, f in self._flags.items()
                if (f.get("expires_at") is not None and f["expires_at"] <= now)
                or (f.get("expires_msgs") is not None and msg_count >= f["expires_msgs"])]
        for k in gone:
            del self._flags[k]
        return bool(gone)

    def names(self, now=None, msg_count=0) -> list[str]:
        self.expire(now, msg_count)
        return sorted(self._flags)

    def rows(self) -> list[dict]:
        return [dict(f) for f in self._flags.values()]
