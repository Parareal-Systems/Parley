"""Server-sent events parsing for OpenAI-style streaming. Stdlib only.

`SSEParser.feed(bytes)` returns the complete events in what arrived so far; partial lines
wait for the next feed. `openai_delta(data)` turns one event's data into the text to add.
"""
from __future__ import annotations

import json


class LLMError(Exception):
    """The LLM could not be reached or answered with an error. The message is user-facing."""


class SSEParser:
    def __init__(self):
        self._buf = b""
        self._data: list[str] = []
        self._event = ""

    def feed(self, chunk: bytes) -> list[tuple[str, str]]:
        """(event name, data) for each event completed by `chunk`."""
        self._buf += chunk
        *lines, self._buf = self._buf.split(b"\n")
        out = []
        for raw in lines:
            # "\n" never occurs inside a UTF-8 multi-byte sequence, so per-line decoding is safe
            line = raw.rstrip(b"\r").decode("utf-8", "replace")
            if not line:
                self._dispatch(out)
            elif line.startswith(":"):
                continue                            # comment / keep-alive
            else:
                name, _, value = line.partition(":")
                if value.startswith(" "):
                    value = value[1:]
                if name == "data":
                    self._data.append(value)
                elif name == "event":
                    self._event = value
        return out

    def finish(self) -> list[tuple[str, str]]:
        """The stream closed: whatever is still buffered, as if a blank line had followed."""
        out = self.feed(b"\n") if self._buf else []
        self._dispatch(out)
        return out

    def _dispatch(self, out):
        if self._data:
            out.append((self._event or "message", "\n".join(self._data)))
        self._data, self._event = [], ""


def openai_delta(data: str) -> tuple[str, bool]:
    """(text to append, finished) for one chat-completions stream event."""
    if data.strip() == "[DONE]":
        return "", True
    try:
        obj = json.loads(data)
    except ValueError:
        raise LLMError(f"The LLM sent something that is not JSON: {data[:120]!r}") from None
    if not isinstance(obj, dict):
        return "", False
    if obj.get("error"):
        err = obj["error"]
        message = err.get("message") if isinstance(err, dict) else str(err)
        raise LLMError(f"The LLM reported an error: {message}")
    choices = obj.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", False
    choice = choices[0]
    delta = choice.get("delta")
    if isinstance(delta, dict):
        text = delta.get("content") or ""
    else:
        text = choice.get("text") or ""            # legacy completions stream
    return (text if isinstance(text, str) else ""), False
