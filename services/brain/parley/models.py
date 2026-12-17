"""Model selection (docs/ARCHITECTURE.md, Models). Stdlib only: the backend is passed in.

One model is current for the whole server; the last `model.select` wins. The manager keeps
the state clients see in `models` frames and that turns wait on:

  * status "loaded":  replies go to `current`;
  * status "loading": `current` is loading; a reply waits for it (up to `model_load_timeout`);
  * status "failed":  loading `current` failed (`error` says why); replies fail with model_unavailable;
  * status "none":    no model (the default is not in the list, or a GPU hold); replies fail the same way.

A GPU hold (`hold`, `release`; POST /api/gpu/hold) lends the GPU to another job, such as voice
training on the same card. The models are unloaded and nothing loads while it lasts: selections
are refused, and the sync unloads anything that turns up. Status is "none", `error` carries the
hold's reason and `hold` says who has it. A hold is a lease: unless renewed within its ttl it
ends by itself, exactly like a release, so a holder that crashed can't keep the LLM away. When
it ends, the model it unloaded loads again.

The backend (llm.OpenAIClient against a llama.cpp router, or fakellm.FakeLLM) offers:

  * `list_models(rescan=False)`: [{id, status, path}] with status loaded / loading / unloaded /
    failed, or None when the endpoint serves one fixed model (it can't switch). `rescan` asks
    it to look for new files first. Raises LLMError when the endpoint does not answer.
  * `load_model(id, on_progress)`: returns once the model is loaded (unloading others first),
    calls on_progress(0..1) on the way, raises LLMError if it fails.
  * `unload_models()`: unloads every model and returns once they have left, with their ids.
    Raises LLMError if the endpoint does not answer or they don't leave.

Changes are pushed to listeners (async callables taking the snapshot). A status change is
sent to every client before anything waiting on it moves on (a waiting reply's reply.start
or error always follows the `models` frame that explains it). Progress-only changes go out
at most PROGRESS_EVERY seconds apart.

Hosted models ("<provider>:<model>", providers.py) are listed after the local ones, with
`hosted: true` and `provider`. Selecting one loads nothing and leaves the local model where it
is: status is "loaded" at once. They are listed even before the local LLM answers, and may be
the default (PARLEY_LLM_MODEL=anthropic:...). A GPU hold doesn't stop them: replies and
selections go on, and when the hold ends nothing loads; the local model loads when it is picked
again. The exception is an Ollama or custom endpoint on this machine (`shares_gpu`), which a
hold pauses like a local model, though the brain can't unload it. A hosted item's status is
"loaded" (usable now), or "unloaded" while a hold pauses it.
"""
from __future__ import annotations

import asyncio
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from . import log
from .config import DEFAULT_LLM_MODEL
from .fakellm import FAKE_MODELS
from .providers import Hosted
from .sse import LLMError

PROGRESS_EVERY = 0.25       # at most 4 progress updates a second
DISCOVER_RETRY = 2.0        # seconds between tries while the LLM is not answering yet
SYNC_EVERY = 30.0           # seconds between checks that the current model is still loaded
ITEM_STATES = ("loaded", "loading", "unloaded", "failed")
HOLD_TTL = 600.0            # seconds a GPU hold lasts unless renewed
HOLD_TTL_MIN, HOLD_TTL_MAX = 30.0, 3600.0
HOLD_UNLOAD_TIMEOUT = 90.0  # the most a hold waits for the unload (a holder may give up at 120 s)


class ModelError(Exception):
    """A model request that cannot be served: `code` and user-facing `text`."""

    def __init__(self, code: str, text: str):
        super().__init__(text)
        self.code = code
        self.text = text


class ModelUnavailable(ModelError):
    def __init__(self, text: str):
        super().__init__("model_unavailable", text)


def hold_ttl(value) -> float:
    """A hold's ttl from a request: seconds, HOLD_TTL when missing, clamped to
    HOLD_TTL_MIN..HOLD_TTL_MAX. Raises ValueError for anything that isn't a number."""
    if value is None:
        return HOLD_TTL
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ValueError("'ttl' is a number of seconds.")
    return max(HOLD_TTL_MIN, min(HOLD_TTL_MAX, float(value)))


@dataclass
class GpuHold:
    by: str                         # who holds it: a short name, such as "trainer"
    reason: str                     # what users are told
    deadline: float                 # time.monotonic() when it ends unless renewed
    until: float                    # the same moment in epoch seconds, for the holder
    restore: str | None = None      # the model to load again when it ends
    before: tuple | None = None     # (current, status, error) to go back to when no model was loaded;
                                    # None: the LLM had not answered yet, so startup decides then


def model_id(name: str) -> str:
    """A model id from a file name or id: "models/x.gguf", "x.gguf" and "x" are all "x"."""
    name = os.path.basename((name or "").strip().replace("\\", "/"))
    return name[:-5] if name.lower().endswith(".gguf") else name


def gguf_size(models_dir: str, path: str | None, mid: str) -> float | None:
    """The size in GB (10^9 bytes) of a model's GGUF file(s) in `models_dir`, or None.
    A folder (split or multi-file models) counts every .gguf in it."""
    if not models_dir:
        return None
    folder = Path(models_dir)
    names = [os.path.basename(path.rstrip("/"))] if path else []
    names += [mid + ".gguf", mid]
    for name in names:
        if not name:
            continue
        p = folder / name
        try:
            if p.is_file():
                return round(p.stat().st_size / 1e9, 2)
            if p.is_dir():
                total = sum(f.stat().st_size for f in p.glob("*.gguf") if f.is_file())
                return round(total / 1e9, 2) if total else None
        except OSError:
            return None
    return None


class ModelManager:
    def __init__(self, backend, settings, hosted: Hosted | None = None):
        self.backend = backend
        self.settings = settings
        self.timeout = settings.model_load_timeout
        self.models_dir = settings.models_dir
        self.hosted = hosted if hosted is not None else Hosted(settings)
        if self.hosted.prefixed(settings.llm_model):
            wanted = settings.llm_model.strip()       # "<provider>:<model>" keeps its slashes
        else:
            wanted = model_id(settings.llm_model)
            if getattr(backend, "name", "") == "fake":     # the fake has its own models; compose may name a real one
                wanted = wanted if wanted in FAKE_MODELS else backend.default_model
        self.default: str | None = wanted or DEFAULT_LLM_MODEL
        self.current: str | None = self.default
        # The server-wide choice (model.select, or the model in use at startup): characters without
        # a model of their own reply with it. None: the current model. A character's own local model
        # can become `current` for its turns; `selected` then remembers what to go back to.
        self.selected: str | None = None
        self.status = "loading"             # until the backend has answered once
        self.progress: float | None = None
        self.error: str | None = None
        self.items: list[dict] = []         # {id, path, status}
        self.switchable: bool | None = None  # None: the backend has not answered yet
        self.listeners: list = []           # async callables(snapshot)
        self._settled = asyncio.Event()     # set whenever status is not "loading"
        self._load: asyncio.Task | None = None
        self._loading: str | None = None   # the model self._load is loading
        self._loop_task: asyncio.Task | None = None
        self._last_emit = 0.0
        self._deferred = None               # a pending throttled progress update
        self._sending: set[asyncio.Task] = set()
        self._pub_lock = asyncio.Lock()
        self._last_sent: dict | None = None
        self.held: GpuHold | None = None    # the GPU is lent out: no model loads
        self._hold_lock = asyncio.Lock()    # hold, release and the sync's unload, one at a time
        self._hold_timer: asyncio.Task | None = None
        if self.hosted.find(self.default) is not None:
            self.status = "loaded"          # a hosted default needs no load and no local LLM
            self._settled.set()

    def chosen(self) -> str | None:
        """The model for replies of characters without their own: the server-wide choice."""
        return self.selected if self.selected is not None else self.current

    def knows(self, wanted: str) -> bool | None:
        """Whether `wanted` is a model that can be picked: None when the list isn't known yet."""
        if self.hosted.prefixed(wanted):
            return self.hosted.find(wanted) is not None
        if not self.items:
            return None
        return model_id(wanted) in [i["id"] for i in self.items]

    def switches_for(self, wanted: str) -> bool:
        """Whether getting `wanted` ready replaces the local model in use (the router holds one at a
        time), so replies streaming from it elsewhere would break: a local model, not the current
        one, while the current one is local too. A hosted one, or one loading beside a hosted
        current model, replaces nothing."""
        if not wanted or self.hosted.prefixed(wanted) or not self.switchable:
            return False
        return model_id(wanted) != self.current and not self.is_hosted(self.current)

    def ready_for(self, mid: str | None) -> str | None:
        """`mid` if it can answer right now with no load (for the decision pass and summaries of a
        reply that used it), else None."""
        if not mid:
            return None
        entry = self.hosted.find(mid)
        if entry is not None:
            return None if self.held is not None and entry.shares_gpu else entry.id
        if self.held is not None:
            return None
        if mid == self.current:
            return self.ready()
        item = next((i for i in self.items if i["id"] == mid), None)
        return mid if item is not None and item["status"] == "loaded" and self.is_hosted(self.current) else None

    def is_hosted(self, mid) -> bool:
        """Whether `mid` is a listed hosted model."""
        return self.hosted.find(mid) is not None

    def _paused(self, mid) -> bool:
        """Whether a GPU hold stops `mid`: local models, and hosted ones on this machine's GPU."""
        entry = self.hosted.find(mid)
        return entry is None or entry.shares_gpu

    # ---- what clients see ----------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "current": self.current,
            "status": self.status,
            "progress": self.progress,
            "error": self.error,
            "default": self.default,
            "selected": self.chosen(),
            "items": [{"id": i["id"], "size_gb": gguf_size(self.models_dir, i.get("path"), i["id"]),
                       "status": i["status"]} for i in self.items]
                     + [{"id": e.id, "size_gb": None, "status": "unloaded" if self.held and e.shares_gpu else "loaded",
                         "hosted": True, "provider": e.provider.name} for e in self.hosted.models()],
            "hold": {"by": self.held.by, "reason": self.held.reason} if self.held is not None else None,
        }

    def brief(self) -> dict:
        return {"current": self.current, "status": self.status}

    async def _send_state(self):
        """Send the state as it is now to every listener, one send at a time, and never the
        same state twice in a row (a queued progress update that lost the race to a status
        change has nothing left to say)."""
        async with self._pub_lock:
            snap = self.snapshot()
            if snap == self._last_sent:
                return
            self._last_sent = snap
            for listener in list(self.listeners):
                try:
                    await listener(snap)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()

    async def _publish(self):
        """Send the state now, and wait until it is sent."""
        if self._deferred is not None:
            self._deferred.cancel()
            self._deferred = None
        self._last_emit = time.monotonic()
        await self._send_state()

    def _publish_progress(self):
        """A throttled progress update (from a timer or a sync callback): sent in the background."""
        self._deferred = None
        self._last_emit = time.monotonic()
        task = asyncio.get_running_loop().create_task(self._send_state())
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    async def _set(self, status: str, current=..., error=None, progress=None):
        if current is not ...:
            self.current = current
        self.status = status
        self.error = error
        self.progress = progress
        if status == "loading":
            self._settled.clear()
        await self._publish()
        if status != "loading" and self.status == status:
            self._settled.set()             # only now: waiting replies act after clients know

    def _mark(self, mid: str, status: str):
        """Set one item's status; with one model at a time, a loading or loaded model unloads the rest."""
        for item in self.items:
            if item["id"] == mid:
                item["status"] = status
            elif status in ("loading", "loaded") and item["status"] in ("loading", "loaded"):
                item["status"] = "unloaded"

    def _on_progress(self, value):
        if self.status != "loading" or not isinstance(value, (int, float)) or isinstance(value, bool):
            return
        value = round(max(0.0, min(1.0, float(value))), 3)
        if value == self.progress:
            return
        self.progress = value
        if self._deferred is not None:
            return                          # an update is already scheduled; it sends the latest
        wait = self._last_emit + PROGRESS_EVERY - time.monotonic()
        if wait <= 0:
            self._publish_progress()
        else:
            self._deferred = asyncio.get_running_loop().call_later(wait, self._publish_progress)

    # ---- startup and keeping in step with the backend ------------------------------------

    async def start(self):
        self._loop_task = asyncio.get_running_loop().create_task(self._run())

    async def close(self):
        for task in (self._load, self._loop_task, self._hold_timer):
            if task is not None and not task.done():
                task.cancel()
        tasks = [t for t in (self._load, self._loop_task, self._hold_timer) if t is not None]
        if tasks:
            await asyncio.wait(tasks)
        if self._deferred is not None:
            self._deferred.cancel()

    def _adopt(self, listed: list[dict]):
        """Take the backend's list, keeping our own "failed" marks for models it shows as unloaded."""
        failed = {i["id"] for i in self.items if i["status"] == "failed"}
        items = []
        for m in listed:
            status = m.get("status") if m.get("status") in ITEM_STATES else "unloaded"
            if status == "unloaded" and m["id"] in failed:
                status = "failed"
            items.append({"id": m["id"], "path": m.get("path"), "status": status, "context": m.get("context")})
        self.items = items

    def context_of(self, mid) -> int | None:
        """How many tokens a local model holds, as its server was told; None when that isn't known."""
        return next((i.get("context") for i in self.items if i["id"] == mid), None) if mid else None

    async def _discover(self) -> list[dict] | None:
        """The backend's list, retried until it answers. While it does not, status stays loading
        (replies wait); past the load timeout it turns failed, and the retries go on."""
        started = time.monotonic()
        while True:
            try:
                return await self.backend.list_models()
            except LLMError as e:
                if self.status == "loading" and time.monotonic() - started > self.timeout:
                    await self._set("failed", error=f"The LLM is not answering: {e}")
                    log(f"[models] {self.error}")
                await asyncio.sleep(DISCOVER_RETRY)

    async def _run(self):
        try:
            listed = await self._discover()
            if listed is None:
                self.switchable = False
                single = "default" if self.hosted.prefixed(self.settings.llm_model) else (self.settings.llm_model or "default")
                self.items = [{"id": single, "path": None, "status": "loaded"}]
                if not self.is_hosted(self.default):
                    self.default = single
                if self.held is not None:
                    log(f"[models] the GPU hold by {self.held.by} ends: the LLM serves one fixed model, "
                        "which the brain cannot unload")
                    await self.release()
                if self.is_hosted(self.current):
                    await self._publish()       # a hosted model stays current
                    log(f"[models] the LLM serves one model, '{single}'; replies use the hosted '{self.current}'")
                else:
                    await self._set("loaded", current=single)
                    log(f"[models] the LLM serves one model; replies use '{self.current}'")
            else:
                self.switchable = True
                self._adopt(listed)
                log(f"[models] the LLM can switch models: {', '.join(i['id'] for i in self.items) or 'none found'}")
                if self.held is None:
                    await self._ensure_default()
                else:
                    await self._hold_sync()     # held before the LLM first answered
            while True:
                await asyncio.sleep(SYNC_EVERY)
                if self.switchable and self.status != "loading":
                    await self._sync()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001  (a bug here must not take replies down)
            traceback.print_exc()

    async def _ensure_default(self):
        if self.is_hosted(self.current) and self.status == "loaded":
            await self._publish()               # a hosted default (or pick) stays; the local list is news
            log(f"[models] replies use the hosted '{self.current}'")
            return
        ids = [i["id"] for i in self.items]
        # A model already in the LLM (the brain restarted, or someone picked one) is kept: loading
        # the default over it would cost a full model load and undo a client's choice.
        loaded = [i["id"] for i in self.items if i["status"] == "loaded"]
        if len(loaded) == 1 and loaded[0] != self.default:
            await self._set("loaded", current=loaded[0])
            log(f"[models] keeping '{loaded[0]}', which is already loaded (the default '{self.default}' loads only when none is)")
            return
        if self.default in ids:
            item = next(i for i in self.items if i["id"] == self.default)
            if item["status"] == "loaded":
                await self._set("loaded", current=self.default)
                log(f"[models] '{self.default}' is loaded")
            else:
                await self._begin(self.default)
            return
        loaded = [i["id"] for i in self.items if i["status"] == "loaded"]
        if len(loaded) == 1:
            await self._set("loaded", current=loaded[0])
            log(f"[models] the default '{self.default}' is not in the list; using '{loaded[0]}', which is loaded")
            return
        if self.hosted.prefixed(self.default):
            await self._set("none", current=None, error=f"The default model '{self.default}' is not available: "
                                                  f"{self.hosted.why_not(self.default)} Pick another one.")
        else:
            await self._set("none", current=None, error=f"The default model '{self.default}' is not in the LLM's list. "
                                                  "Pick one, or add the file to models/.")
        log(f"[models] {self.error}")

    async def _sync(self):
        """Pick up changes made behind our back (the LLM restarted, a model was unloaded)."""
        try:
            listed = await self.backend.list_models()
        except LLMError:
            return                          # replies will say so; nothing to change here
        if listed is None or self.status == "loading":
            return
        self._adopt(listed)
        if self.held is not None:
            await self._hold_sync()
            return
        item = next((i for i in self.items if i["id"] == self.current), None)
        if self.status == "loaded" and item is not None and item["status"] not in ("loaded", "loading"):
            log(f"[models] '{self.current}' is no longer loaded; loading it again")
            await self._begin(self.current)
        else:
            await self._publish()

    # ---- selecting -----------------------------------------------------------------------

    async def keep_choice(self, wanted: str):
        """model.select of the model already in use (one a character's reply loaded, say): nothing
        loads, but it becomes the server-wide choice."""
        entry = self.hosted.find(wanted)
        mid = entry.id if entry is not None else model_id(wanted)
        if self.chosen() != mid:
            self.selected = mid
            await self._publish()

    async def check_select(self, wanted) -> bool:
        """Validate a selection. True: a load must start; False: nothing to do (already
        loaded or loading). Raises ModelError (not_found, models_unsupported, model_unavailable)."""
        if not isinstance(wanted, str) or not wanted.strip() or len(wanted) > 200:
            raise ModelError("bad_request", "'model' is a model id (a string).")
        if self.hosted.prefixed(wanted):
            entry = self.hosted.find(wanted)
            if entry is None:
                raise ModelError("not_found", self.hosted.why_not(wanted))
            if self.held is not None and entry.shares_gpu:
                raise ModelUnavailable(f"'{entry.id}' runs on this machine's GPU. {self._hold_text()}")
            return not (entry.id == self.current and self.status == "loaded")
        if self.held is not None:
            raise ModelUnavailable(f"{'Local models' if self.hosted.models() else 'Models'} can't be switched now. "
                                   f"{self._hold_text()}")
        mid = model_id(wanted)
        if self.switchable is None:
            raise ModelUnavailable("The LLM has not answered yet; try again in a moment.")
        if not self.switchable:
            single = self.items[0]["id"] if self.items else self.current
            if mid == single or wanted.strip() == single:
                return single != self.current           # back from a hosted model, or nothing to do
            raise ModelError("models_unsupported",
                             f"The LLM serves one fixed model ('{single}') and cannot switch.")
        if mid not in [i["id"] for i in self.items]:
            try:
                listed = await self.backend.list_models(rescan=True)     # a file added since
                if listed is not None:
                    self._adopt(listed)
            except LLMError:
                pass
            if mid not in [i["id"] for i in self.items]:
                known = [i["id"] for i in self.items] + [e.id for e in self.hosted.models()]
                raise ModelError("not_found", f"There is no model '{mid[:80]}'. Known: {', '.join(known) or 'none'}.")
        if mid == self.current and self.status in ("loaded", "loading"):
            return False
        return True

    async def begin(self, wanted: str):
        """Start loading a model checked by `check_select` (the caller has interrupted replies).
        Returns once every client has been told it is loading (or, for a hosted model or the
        one fixed model, that it is loaded)."""
        entry = self.hosted.find(wanted)
        if entry is not None:
            if self.held is not None and entry.shares_gpu:
                raise ModelUnavailable(f"'{entry.id}' runs on this machine's GPU. {self._hold_text()}")
            self.selected = entry.id
            await self._use_hosted(entry.id)
            return
        if self.held is not None:           # a hold began while replies were being interrupted
            raise ModelUnavailable(f"Models can't be switched now. {self._hold_text()}")
        if self.switchable is False:        # back from a hosted model to the one fixed model
            self.selected = self.items[0]["id"] if self.items else model_id(wanted)
            await self._set("loaded", current=self.selected)
            return
        self.selected = model_id(wanted)
        await self._begin(model_id(wanted))

    async def _use_hosted(self, mid: str):
        """Make a hosted model current. Nothing loads or unloads: a local model stays loaded, and
        a local load on its way finishes beside it (_run_load)."""
        log(f"[models] replies now go to the hosted '{mid}'")
        await self._set("loaded", current=mid)

    async def ensure_loaded(self, wanted: str) -> str:
        """Make sure a model can answer now and return its id, waiting while a local one loads.
        For a request that names its own model beside the server-wide `current` (the request
        itself goes through llm.Backends with that id). Interrupts no reply.
          * a hosted model: at once; nothing loads (a hold stops only one on this machine's GPU);
          * the current model: as wait_ready (one whose load failed is loaded again);
          * another local model while a hosted model is current: it loads beside it, and
            `current` stays (clients see the item's status change);
          * another local model while a local model is current: the router keeps one model at a
            time, so this is a switch: it becomes `current` (every client gets `models`), as a
            selection does, but replies in progress are not interrupted.
        Raises ModelError (bad_request, not_found, models_unsupported) or ModelUnavailable (a
        GPU hold, a failed load, the load timeout, or another selection that overtook it)."""
        if not isinstance(wanted, str) or not wanted.strip() or len(wanted) > 200:
            raise ModelError("bad_request", "'model' is a model id (a string).")
        wanted = wanted.strip()
        if self.hosted.prefixed(wanted):
            entry = self.hosted.find(wanted)
            if entry is None:
                raise ModelError("not_found", self.hosted.why_not(wanted))
            if self.held is not None and entry.shares_gpu:
                raise ModelUnavailable(self._hold_text())
            return entry.id
        mid = model_id(wanted)
        if mid == self.current and not (self.switchable and self.held is None and self.status in ("failed", "none")):
            return await self.wait_ready()  # (a current model that failed to load is loaded again below)
        if self.held is not None:
            raise ModelUnavailable(self._hold_text())
        if self.switchable is None:
            raise ModelUnavailable("The LLM has not answered yet; try again in a moment.")
        if not self.switchable:
            single = self.items[0]["id"] if self.items else None
            if mid == single:
                return mid                  # the one fixed model is always there
            raise ModelError("models_unsupported", f"The LLM serves one fixed model ('{single}') and cannot switch.")
        if mid not in [i["id"] for i in self.items]:
            try:
                listed = await self.backend.list_models(rescan=True)
                if listed is not None:
                    self._adopt(listed)
            except LLMError:
                pass
            if mid not in [i["id"] for i in self.items]:
                raise ModelError("not_found", f"There is no model '{mid[:80]}'.")
        beside = self.is_hosted(self.current)
        if not beside and self.selected is None:
            self.selected = self.current        # the server-wide choice stays what it was
        loading = self._load is not None and not self._load.done()
        if beside and not loading and next(i for i in self.items if i["id"] == mid)["status"] == "loaded":
            return mid
        task = await self._begin(mid, make_current=not beside)
        if task is None:
            raise ModelUnavailable(self._hold_text())
        if not beside:
            got = await self.wait_ready()
            if got != mid:
                raise ModelUnavailable(f"'{mid}' did not load: '{got}' was selected meanwhile.")
            return mid
        try:
            error = await asyncio.shield(task)      # a caller that gives up leaves the load running
        except asyncio.CancelledError:
            if task.cancelled() and not asyncio.current_task().cancelling():
                raise ModelUnavailable(f"Loading '{mid}' was stopped by another selection or a GPU hold.") from None
            raise
        if error:
            raise ModelUnavailable(error)
        return mid

    async def _begin(self, mid: str, make_current: bool = True) -> asyncio.Future | None:
        """Start loading a local model: the only way a load starts. Does nothing while the GPU
        is held (returns None). `make_current` False (ensure_loaded beside a hosted model): the
        load leaves `current` and `status` alone. Returns the load task (its result: None, or
        why the load failed), or a finished one when the model is still loaded (back from a
        hosted model); a load of the same model already on its way is joined."""
        if self.held is not None:
            return None                     # nothing loads while the GPU is lent out
        task = self._load
        idle = task is None or task.done()
        if (make_current and idle and self.is_hosted(self.current)
                and any(i["id"] == mid and i["status"] == "loaded" for i in self.items)):
            # Back from a hosted model to the local model still in memory: nothing to load
            log(f"[models] '{mid}' is still loaded; replies go to it again")
            await self._set("loaded", current=mid)
            done = asyncio.get_running_loop().create_future()
            done.set_result(None)
            return done
        if idle or self._loading != mid:
            if task is not None and not task.done():
                task.cancel()               # the last selection wins
            self._mark(mid, "loading")
            log(f"[models] loading '{mid}'" + ("" if make_current else f" beside the hosted '{self.current}'"))
            # The task is created before anything awaits, so a selection right behind this one
            # always finds it and cancels it.
            self._loading = mid
            task = self._load = asyncio.get_running_loop().create_task(self._run_load(mid))
        if make_current:
            await self._set("loading", current=mid, progress=0.0)
        else:
            await self._publish()
        return task

    async def _run_load(self, mid: str) -> str | None:
        t0 = time.monotonic()
        error = None
        try:
            async with asyncio.timeout(self.timeout):
                await self.backend.load_model(mid, self._on_progress)
        except TimeoutError:
            error = f"Loading '{mid}' took longer than {self.timeout:g} s."
        except LLMError as e:
            error = str(e) or f"Loading '{mid}' failed."
        except asyncio.CancelledError:
            raise                           # a newer selection took over and set its own state
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            error = f"Loading '{mid}' failed: {type(e).__name__}: {e}"
        if self.current != mid:
            # A load beside a hosted model (ensure_loaded), or one a hosted selection left
            # running: `current` is not touched, only the item.
            if self.current is not None:
                if error is None:
                    try:
                        listed = await self.backend.list_models()
                        if listed is not None:
                            self._adopt(listed)
                    except LLMError:
                        pass
                self._mark(mid, "loaded" if error is None else "failed")
                await self._publish()
                log(f"[models] '{mid}' loaded in {time.monotonic() - t0:.1f} s" if error is None else f"[models] {error}")
            return error
        if error is None:
            try:
                listed = await self.backend.list_models()
                if listed is not None:
                    self._adopt(listed)
            except LLMError:
                pass
            self._mark(mid, "loaded")
            await self._set("loaded")
            log(f"[models] '{mid}' loaded in {time.monotonic() - t0:.1f} s")
        else:
            self._mark(mid, "failed")
            await self._set("failed", error=error)
            log(f"[models] {error}")
        return error

    # ---- replies ---------------------------------------------------------------------

    async def wait_ready(self) -> str:
        """The model to send replies to, once it is loaded. Waits while one loads (up to the
        load timeout); raises ModelUnavailable when there is none or it failed. Until the LLM
        has answered once, nothing is known: the reply just tries (and gets llm_error if the
        LLM is down) rather than wait out the load timeout."""
        if self.held is not None and self._paused(self.current):
            raise ModelUnavailable(self._hold_text())
        if self.switchable is None and not self.is_hosted(self.current):
            return self.current
        if not self._settled.is_set():      # loading, or a new state not yet sent to every client
            try:
                async with asyncio.timeout(self.timeout):
                    while not self._settled.is_set():
                        await self._settled.wait()
            except TimeoutError:
                raise ModelUnavailable(f"The model '{self.current}' is still loading after {self.timeout:g} s.") from None
        if self.status == "loaded" and self.current:
            return self.current
        raise ModelUnavailable(self.error or "No model is loaded; pick one.")

    def ready(self) -> str | None:
        """The model for background work (an action pass, a summary) right now, without waiting:
        the current one when it is loaded and the GPU is not held (or it is a hosted model a hold
        doesn't stop); else None."""
        if self.status != "loaded" or not self.current or (self.held is not None and self._paused(self.current)):
            return None
        return self.current

    # ---- lending the GPU -------------------------------------------------------------

    def _goes_on(self) -> bool:
        """Whether replies go on through a GPU hold: a hosted model off this machine's GPU is current."""
        return self.status == "loaded" and self.is_hosted(self.current) and not self._paused(self.current)

    def _hold_text(self) -> str:
        """What a reply or a selection is told while the GPU is held."""
        h = self.held
        text = f"The LLM is paused while the GPU is busy: {h.reason or h.by + ' is using it'}"
        return text if text[-1] in ".!?…" else text + "."

    def gpu(self) -> dict:
        """The hold as GET /api/gpu shows it."""
        h = self.held
        if h is None:
            return {"held": False, "by": None, "reason": None, "until": None, "unloaded": None}
        return {"held": True, "by": h.by, "reason": h.reason, "until": round(h.until, 3), "unloaded": h.restore}

    async def hold(self, by: str, reason: str | None, ttl: float, before_unload=None) -> dict:
        """Lend the GPU for `ttl` seconds: unload the models (waiting until they have left, up
        to HOLD_UNLOAD_TIMEOUT) and keep them unloaded. While a hold is on, this renews it
        (a holder's keep-alive) and changes nothing else; `reason` None keeps the old one.
        `before_unload`: an async callable run once replies can no longer start, before the
        unload (the server interrupts replies in progress with it). Returns gpu(), plus
        `warning` when the unload did not finish. Raises ModelError for an endpoint with one
        fixed model, which the brain cannot unload."""
        async with self._hold_lock:
            if self.switchable is False:
                single = self.items[0]["id"] if self.items else self.current
                raise ModelError("models_unsupported", f"The LLM serves one fixed model ('{single}'), "
                                                       "which the brain cannot unload.")
            deadline, until = time.monotonic() + ttl, time.time() + ttl
            h = self.held
            if h is not None:
                changed = by != h.by or (reason is not None and reason != h.reason)
                h.by, h.deadline, h.until = by, deadline, until
                if reason is not None:
                    h.reason = reason
                if changed and self._goes_on():
                    await self._publish()   # a hosted model answers on; clients see the new reason
                elif changed:
                    await self._set("none", error=self._hold_text())
                return self.gpu()
            goes_on = self._goes_on()       # a hosted model is current: replies go on through the hold
            h = self.held = GpuHold(by, reason or "", deadline, until)
            if self.switchable and not goes_on:     # else nothing is known yet; startup decides when the hold ends
                h.restore = self.current if self.status in ("loaded", "loading") else None
                h.before = (self.current, self.status, self.error)
            if self._load is not None and not self._load.done():
                self._load.cancel()         # it would only take the memory back
                await asyncio.wait({self._load})
            log(f"[models] the GPU is held by {by} for {ttl:g} s"
                + (f" ({h.reason})" if h.reason else "") + (f"; unloading '{h.restore}'" if h.restore else "")
                + (f"; replies go on with the hosted '{self.current}'" if goes_on else ""))
            if goes_on:
                await self._publish()
            else:
                # Replies waiting for a model end now, with the reason, and new ones are refused.
                await self._set("none", current=None, error=self._hold_text())
                if before_unload is not None:
                    await before_unload()
            warning = await self._unload_for_hold() if self.switchable else None
            self._hold_timer = asyncio.get_running_loop().create_task(self._hold_expiry())
            out = self.gpu()
            if warning:
                out["warning"] = warning
            return out

    async def release(self, expired: bool = False) -> dict:
        """End the hold (nothing to do when there is none) and load the model it unloaded, in
        the background. Returns {"held": False, "reloading": <the model now loading, or None>}."""
        async with self._hold_lock:
            h = self.held
            if h is None:
                return {"held": False, "reloading": None}
            self.held = None
            timer, self._hold_timer = self._hold_timer, None
            if timer is not None and timer is not asyncio.current_task():
                timer.cancel()
            goes_on = self._goes_on()       # a hosted model is current: it stays current
            log(f"[models] the GPU hold by {h.by} {'ran out without a renewal' if expired else 'was released'}"
                + (f"; loading '{h.restore}' again" if h.restore and not self.is_hosted(h.restore) else "")
                + (f" beside the hosted '{self.current}'" if goes_on and h.restore else ""))
            if goes_on:
                # The local model the hold unloaded goes back into memory, as before the hold
                if h.restore is not None and not self.is_hosted(h.restore):
                    await self._begin(h.restore, make_current=False)
                    return {"held": False, "reloading": h.restore}
                await self._publish()
            elif h.restore is not None and self.is_hosted(h.restore):
                await self._set("loaded", current=h.restore)    # an Ollama or custom endpoint on this machine
            elif h.restore is not None:
                await self._begin(h.restore)
            elif h.before is not None:
                current, status, error = h.before
                await self._set(status, current=current, error=error)
            elif self.switchable:
                await self._ensure_default()            # held since before the LLM first answered
            else:
                await self._set("loading", current=self.default)    # still waiting for the LLM to answer
            return {"held": False, "reloading": self.current if self.status == "loading" else None}

    async def _hold_expiry(self):
        """Ends the hold when its lease runs out, exactly like a release (renewals move the deadline)."""
        while self.held is not None:
            wait = self.held.deadline - time.monotonic()
            if wait <= 0:
                await self.release(expired=True)
                return
            await asyncio.sleep(wait)

    async def _hold_sync(self):
        """The sync while held: a model that turns up loaded anyway (another brain loaded it, or
        a load was already on its way) is unloaded again, so the memory stays free."""
        async with self._hold_lock:
            if self.held is None:
                return
            loaded = [i["id"] for i in self.items if i["status"] in ("loaded", "loading")]
            if loaded:
                log(f"[models] '{loaded[0]}' is in the LLM during the GPU hold by {self.held.by}; unloading it")
                await self._unload_for_hold()
            else:
                await self._publish()

    async def _unload_for_hold(self) -> str | None:
        """Unload every model for the hold, bounded. Returns None, or why it did not finish."""
        h = self.held
        t0 = time.monotonic()
        problem = None
        try:
            async with asyncio.timeout(HOLD_UNLOAD_TIMEOUT):
                gone = await self.backend.unload_models()
            if gone and h.restore is None:
                h.restore = gone[0]         # it was in the LLM before the hold, so it goes back after
            if gone:
                log(f"[models] unloaded {', '.join(repr(g) for g in gone)} in {time.monotonic() - t0:.1f} s")
        except TimeoutError:
            problem = f"The LLM did not unload within {HOLD_UNLOAD_TIMEOUT:g} s."
        except LLMError as e:
            problem = f"The LLM did not unload: {e}"
        if problem:
            log(f"[models] {problem}")
        try:
            listed = await self.backend.list_models()
            if listed is not None:
                self._adopt(listed)
        except LLMError:
            pass
        await self._publish()
        return problem
