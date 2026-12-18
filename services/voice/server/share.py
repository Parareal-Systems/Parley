"""Trained voices copied from another Parley (README, Voice training; docs/MAC.md). Standard library only.

The machine that trains lets others copy its saved voices: with SHARE_KEY set, its voice service answers
    GET /api/studio/shared                  -> {"voices": [{"name", "saved", "files": {<file>: <bytes>},
                                                "recording"?: {"bytes", "changed"}}]}
    GET /api/studio/shared/<name>/<file>    -> one file of voices/<name>/model/
    GET /api/studio/shared/<name>.wav       -> the voice's recording, voices/<name>.wav
to requests that carry the key in the X-Share-Key header (403 without it, 404 while SHARE_KEY is empty).
Another voice service with FOLLOW_URL (the first one's address) and the same key looks every minute
(Follower) and copies every voice saved there since, new or saved again, the way Studio.save_trial puts a
training result in place. Then the recording the voice was trained from (Studio.compile writes it), which
clone: and breeze: speak from, when it has changed there. It never deletes anything, so a voice deleted
at the source stays here, and it never replaces a recording of this machine's own.
"""
from __future__ import annotations

import errno
import hmac
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

HEADER = "X-Share-Key"
EVERY = 60                                              # seconds between looks
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")    # a Voice Studio voice, as Studio._dir takes it
FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")   # a model file; hidden ones (MARK) aren't shared
LARGEST = 16 * 2**30                                    # bytes; no model file comes near it
MARK = ".shared.json"                                   # in a copied model/: the source's entry for it
INCOMING = ".model.incoming"                            # a copy in progress, in voices/<name>/
RECORDING = ".recording.json"                           # in voices/<name>/ here: the source's entry for <name>.wav


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect comes back as its own status: the key must never follow one to another host."""

    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(_NoRedirect)


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# ---- the source ---------------------------------------------------------------------------------

def allowed(key, given):
    """None: sharing is off. False: a wrong or missing key. True: go on."""
    if not key:
        return None
    return hmac.compare_digest(key.encode("utf-8"), (given or "").encode("utf-8"))


def _entry(model):
    files = {f.name: f.stat().st_size for f in sorted(model.iterdir()) if f.is_file() and FILE.fullmatch(f.name)}
    return {"saved": str(_read_json(model / "voice.json").get("saved") or ""), "files": files}


def listing(voices_dir):
    """Every saved voice (voices/<name>/model/model.pth), with its files' sizes, and its recording's."""
    voices = []
    for d in sorted(Path(voices_dir).iterdir()):
        if NAME.fullmatch(d.name) and (d / "model" / "model.pth").is_file():
            try:
                entry = {"name": d.name, **_entry(d / "model")}
            except OSError:         # saved again this very moment: the next look gets it
                continue
            try:
                st = (d.parent / f"{d.name}.wav").stat()
                entry["recording"] = {"bytes": st.st_size, "changed": st.st_mtime_ns}
            except OSError:         # none (or compiled again this moment)
                pass
            voices.append(entry)
    return {"voices": voices}


def file_path(voices_dir, name, file):
    """The file asked for, or None. Names come from a URL: only what listing() can give."""
    if not (NAME.fullmatch(name or "") and FILE.fullmatch(file or "")):
        return None
    path = Path(voices_dir) / name / "model" / file
    return path if path.is_file() else None


def recording_path(voices_dir, name):
    """The recording of a voice listing() gives, or None."""
    if not NAME.fullmatch(name or "") or not (Path(voices_dir) / name / "model" / "model.pth").is_file():
        return None
    path = Path(voices_dir) / f"{name}.wav"
    return path if path.is_file() else None


# ---- the follower -------------------------------------------------------------------------------

class Follower:
    """Copies the voices saved at `url` into `voices_dir`. `install(name, folder)` puts a finished copy
    in place as voices/<name>/model/ (Studio.install_model)."""

    def __init__(self, url, key, voices_dir, install, log=print, opener=OPENER, timeout=60):
        self.url = url.rstrip("/")
        self.key = key
        self.voices_dir = Path(voices_dir)
        self.install = install
        self.log = log
        self.opener = opener
        self.timeout = timeout
        parts = urlsplit(self.url)
        self.source = parts.hostname + (f":{parts.port}" if parts.port else "") if parts.hostname else "?"
        self.checked = None
        self.copied = 0
        self.error = None
        self._said = {}                 # what was last said about each voice, so a lasting failure is said once
        for left in self.voices_dir.glob(f"*/{INCOMING}"):      # copies a restart broke off
            shutil.rmtree(left, ignore_errors=True)
        for left in self.voices_dir.glob(".*.wav.incoming"):
            left.unlink(missing_ok=True)

    def state(self):
        return {"from": self.source, "checked": self.checked, "copied": self.copied, "error": self.error}

    def _say(self, about, text):
        if text and self._said.get(about) != text:
            self.log(f"[follow] {text}")
        self._said[about] = text

    def _open(self, path):
        request = urllib.request.Request(self.url + path, headers={HEADER: self.key, "Accept": "*/*"})
        return self.opener.open(request, timeout=self.timeout)

    def step(self):
        """One look: copy whatever is new or saved again. Returns the names copied."""
        self.checked = time.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            with self._open("/api/studio/shared") as response:
                listed = json.loads(response.read(8 * 2**20)).get("voices")
            if not isinstance(listed, list):
                raise ValueError
        except Exception as e:  # noqa: BLE001  (the next look may work)
            if isinstance(e, urllib.error.HTTPError):
                e.close()           # it holds the connection
            self.error = _why(e)
            self._say("", f"can't list the voices at {self.source}: {self.error}")
            return []
        self.error = None
        self._say("", None)
        copied = []
        for entry in listed:
            name, files = (entry.get("name"), entry.get("files")) if isinstance(entry, dict) else (None, None)
            if not (isinstance(name, str) and NAME.fullmatch(name) and isinstance(files, dict) and "model.pth" in files
                    and all(isinstance(f, str) and FILE.fullmatch(f) and isinstance(n, int) and 0 <= n <= LARGEST
                            for f, n in files.items())):
                continue
            recording = entry.get("recording")
            entry = {"saved": str(entry.get("saved") or ""), "files": files}
            if not self._have(name, entry):
                started = time.monotonic()
                try:
                    self._copy(name, entry)
                except Exception as e:  # noqa: BLE001  (tried again at the next look)
                    if isinstance(e, urllib.error.HTTPError):
                        e.close()
                    self._say(name, f"'{name}' from {self.source} not copied: {_why(e)}")
                    continue
                self.copied += 1
                copied.append(name)
                self._said.pop(name, None)
                self.log(f"[follow] copied '{name}' from {self.source} ({sum(files.values()) / 2**30:.1f} GB, "
                         f"{time.monotonic() - started:.0f} s): trained: {name}")
            if self._recording(name, recording) and name not in copied:
                copied.append(name)
        return copied

    def _have(self, name, entry):
        model = self.voices_dir / name / "model"
        if _read_json(model / MARK) == entry:
            return True
        try:        # copied some other way (rsync, by hand): the same files make the same voice
            same = (model / "model.pth").is_file() and _entry(model) == entry
        except OSError:
            return False
        if same:
            (model / MARK).write_text(json.dumps(entry), encoding="utf-8")
        return same

    def _copy(self, name, entry):
        folder = self.voices_dir / name / INCOMING
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        try:
            for file in sorted(entry["files"], key=lambda f: f == "voice.json"):    # voice.json last
                self._fetch(f"/api/studio/shared/{quote(name)}/{quote(file)}", file, entry["files"][file], folder / file)
            if str(_read_json(folder / "voice.json").get("saved") or "") != entry["saved"]:
                raise ValueError("it was saved again while it came; the next look takes the new one")
            (folder / MARK).write_text(json.dumps(entry), encoding="utf-8")
            self.install(name, folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _recording(self, name, listed):
        """Copies voices/<name>.wav, the recording clone: and breeze: speak from, when the source's has
        changed since this follower copied it. One this machine made itself is left as it is. True if copied."""
        if not (isinstance(listed, dict) and isinstance(listed.get("bytes"), int) and 0 < listed["bytes"] <= LARGEST
                and isinstance(listed.get("changed"), int)):
            return False                # none there, or a source from before recordings were shared
        listed = {"bytes": listed["bytes"], "changed": listed["changed"]}
        here = self.voices_dir / f"{name}.wav"
        mark = self.voices_dir / name / RECORDING
        noted = _read_json(mark)
        try:
            size = here.stat().st_size
        except FileNotFoundError:
            size = None
        except OSError:
            return False
        if size is not None:
            if noted == listed:
                return False
            if not noted and size == listed["bytes"]:      # copied some other way (rsync, by hand)
                mark.write_text(json.dumps(listed), encoding="utf-8")
                return False
            if noted.get("bytes") != size:                 # not the copy this follower made
                self._say(f"{name}.wav", f"{name}.wav here isn't the one from {self.source}, so it stays as it is")
                return False
        incoming = self.voices_dir / f".{name}.wav.incoming"
        try:
            self._fetch(f"/api/studio/shared/{quote(name)}.wav", f"{name}.wav", listed["bytes"], incoming)
            os.replace(incoming, here)
        except Exception as e:  # noqa: BLE001  (tried again at the next look)
            if isinstance(e, urllib.error.HTTPError):
                e.close()
            self._say(f"{name}.wav", f"{name}.wav from {self.source} not copied: {_why(e)}")
            return False
        finally:
            incoming.unlink(missing_ok=True)
        mark.write_text(json.dumps(listed), encoding="utf-8")
        self._said.pop(f"{name}.wav", None)
        self.log(f"[follow] copied {name}.wav from {self.source} ({listed['bytes'] / 2**20:.1f} MB): "
                 f"clone: {name}.wav, breeze: {name}")
        return True

    def _fetch(self, path, file, size, target):
        with self._open(path) as response, open(target, "wb") as out:
            if response.headers.get("Content-Length") not in (None, str(size)):
                raise ValueError(f"{file} isn't the size the list said (saved again?)")
            got = 0
            while chunk := response.read(1 << 20):
                got += len(chunk)
                if got > size:
                    raise ValueError(f"{file} is larger than the list said")
                out.write(chunk)
        if got != size:
            raise ValueError(f"{file} came incomplete ({got} of {size} bytes)")


def _why(error):
    """What went wrong, without anything the other side sent back."""
    if isinstance(error, urllib.error.HTTPError):
        return {403: "HTTP 403: the sharing keys differ", 404: "HTTP 404: sharing is off there (no key set)"}.get(
            error.code, f"HTTP {error.code}")
    if isinstance(error, urllib.error.URLError):
        code = errno.errorcode.get(getattr(error.reason, "errno", None) or 0)    # EHOSTUNREACH tells more than OSError
        return f"can't connect ({code or type(error.reason).__name__})"
    if isinstance(error, ValueError) and str(error):
        return str(error)
    return type(error).__name__
