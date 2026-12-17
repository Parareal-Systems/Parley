"""Voice Studio: record a voice line by line and compile it. With a trainer (a project of its own,
ParleyTrainer), fine-tune XTTS on it too.

Everything about a studio voice lives in voices/<name>/:

    project.json         name, language and what has been recorded so far
    script.txt           the lines to read (a copy, so later edits to the built-in
                         script cannot shift a project's numbering)
    segments/0000.wav    one cleaned-up take per line
    train.json, .log     state and console output of the last training run
    trial/               the result of the last training, until it is saved or discarded
    model/               the saved fine-tuned XTTS  ("trained: <name>"), or one copied from
                         another Parley (share.py), which needs nothing else in the folder

Lines come from the script, or from imported recordings: an uploaded file is cut
up at its pauses and each piece is transcribed and added as a line of its own, so
it can be reviewed, corrected and re-recorded exactly like a line that was read.

Compiling writes voices/<name>.wav, the reference clip that the server lists as
"clone: <name>.wav".

Training material is kept only for a while (KEEP_HOURS, `expire_training`): once a voice has
been left alone that long, its takes, imports and training transcripts are deleted, as "Delete
recordings" would. The outputs stay: <name>.wav, model/ and trial/.
"""
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

import audio

HERE = Path(__file__).resolve().parent
PROMPTS_DIR = HERE / "prompts"

REFERENCE_SECONDS = 30.0  # XTTS reads at most this much of a reference clip
MIN_REFERENCE_SECONDS = 6.0
MAX_SCRIPT_LINES = 400
MAX_LINES = 700  # script plus imported clips
MAX_LINE_CHARS = 300
MAX_IMPORT_SECONDS = 45 * 60
IMPORT_CLIP_SECONDS = 10.0
TRAINER_FRESH = 20  # seconds: a trainer heartbeat older than this means no trainer is running
RUNNING = ("queued", "starting", "waiting", "preparing", "training", "exporting")


class StudioError(Exception):
    """Something the user can fix; the message is shown in the UI."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _script_lines(text):
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def builtin_script(language):
    path = PROMPTS_DIR / f"{language}.txt"
    return _script_lines(path.read_text(encoding="utf-8")) if path.is_file() else []


class _Transcriber:
    """Whisper, for writing down what is said in imported recordings."""

    BEST, SMALL = "openai/whisper-large-v3-turbo", "openai/whisper-small"

    def __init__(self, device, name=None):
        import torch
        from transformers import pipeline

        name = os.environ.get("STUDIO_ASR_MODEL") or name or (self.BEST if device == "cuda" else self.SMALL)
        print(f"[studio] loading {name} for transcription")
        self.pipe = pipeline(
            "automatic-speech-recognition", model=name, device=0 if device == "cuda" else -1,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )

    def __call__(self, wav, sr, language):
        import librosa  # a coqui-tts dependency

        wav16 = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=16000)
        out = self.pipe(
            {"raw": wav16, "sampling_rate": 16000},
            # without a language, Whisper finds out which it is
            generate_kwargs={"task": "transcribe", **({"language": language.split("-")[0]} if language else {})},
        )
        return re.sub(r"\s+", " ", out["text"]).strip()


def slugify(name):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_-")[:40]
    if not slug:
        raise StudioError("Give the voice a name using letters or numbers")
    return slug


class Studio:
    def __init__(self, voices_dir, engines, languages):
        self.voices_dir = Path(voices_dir)
        self.engines = engines
        self.languages = languages
        self.lock = threading.RLock()  # guards project.json files and the training queue
        self._importing = None  # slug of the voice a recording is being imported into
        self._imports = {}  # slug -> progress of its last batch of imports (shown in the UI)
        self._queue = []  # uploads waiting to be imported, oldest first: {"slug", "path", "file"}
        self._cancel = None  # slug whose import should stop after the clip in hand
        self._worker = None  # the thread working through the queue
        self._upload_seq = 0
        # Uploads still waiting when the server stopped are dropped: their progress lived in memory.
        for left in self.voices_dir.glob("*/imports/*"):
            left.unlink(missing_ok=True)
            print(f"[studio] {left.parent.parent.name}: dropped an import left from before a restart ({left.name})")
        # Training runs in the trainer, which may outlive this server: a job still queued or claimed is
        # left alone. A "running" state with neither file is a job that never got that far.
        for state_file in self.voices_dir.glob("*/train.json"):
            state = _read_json(state_file, {})
            d = state_file.parent
            if state.get("state") in RUNNING and not self._queued(d) and not self._claimed(d):
                state.update(state="failed", error="Interrupted: the server was restarted", finished=_now())
                _write_json(state_file, state)
                shutil.rmtree(d / "run", ignore_errors=True)
                shutil.rmtree(d / "trial.new", ignore_errors=True)

    # ---- projects ------------------------------------------------------------

    def _dir(self, slug):
        # slug comes from a URL: accept only names slugify() could have produced
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", slug or ""):
            raise StudioError("No such voice", 404)
        d = self.voices_dir / slug
        if not (d / "project.json").is_file():
            raise StudioError("No such voice", 404)
        return d

    def _load(self, slug):
        d = self._dir(slug)
        project = _read_json(d / "project.json")
        if not isinstance(project, dict):
            raise StudioError("This voice's project file is damaged", 500)
        return d, project

    @staticmethod
    def _base_lines(project, script):
        """How many lines belong to the script; the ones after it were imported."""
        return min(project.get("base_lines", len(script)), len(script))

    @staticmethod
    def _write_script(d, lines):
        tmp = d / "script.txt.tmp"
        tmp.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
        os.replace(tmp, d / "script.txt")

    def _model_info(self, d, folder, project):
        """What we know about a trained model in d/<folder>, or None if there is none."""
        if not (d / folder / "model.pth").is_file():
            return None
        info = _read_json(d / folder / "voice.json", {})
        trained = info.get("started") or info.get("trained", "")  # takes made while it trained are not in it
        # recordings made or corrected after this model was trained: a reason to retrain
        info["changed"] = sum(
            1 for t in project.get("segments", {}).values() if max(t.get("recorded", ""), t.get("edited", "")) > trained
        )
        return info

    def _script(self, d):
        return _script_lines((d / "script.txt").read_text(encoding="utf-8"))

    def _take(self, take, trainer):
        """A take as the page shows it: with a trainer there, also whether it is too long to train on."""
        issues = [i for i in take["issues"] if i != "long"]       # older projects have it stored
        if trainer["running"] and take["duration"] > trainer["needs"]["clip_seconds"]:
            issues.append("long")
        return {**take, "issues": issues}

    def _summary(self, d, project, script=None):
        script = self._script(d) if script is None else script
        trainer = self.trainer()
        segments = project.get("segments", {})
        seconds = sum(s["duration"] for s in segments.values())
        base = self._base_lines(project, script)
        model = self._model_info(d, "model", project)
        return {
            "slug": d.name,
            "name": project.get("name", d.name),
            "language": project.get("language", "en"),
            # an imported clip whose recording was deleted is no longer a line
            "lines": base + sum(1 for i in segments if int(i) >= base),
            "recorded": len(segments),
            "seconds": round(seconds, 1),
            "flagged": sum(1 for s in segments.values() if self._take(s, trainer)["issues"]),
            "reference": (self.voices_dir / f"{d.name}.wav").is_file(),
            "trained": model is not None,
            "model": model,
            "trial": self._model_info(d, "trial", project),
            "training": self.training_status(d.name),
            "import": self._imports.get(d.name),
        }

    def list(self):
        out = []
        for pj in sorted(self.voices_dir.glob("*/project.json")):
            project = _read_json(pj)
            if isinstance(project, dict):
                out.append(self._summary(pj.parent, project))
        return out

    def get(self, slug):
        with self.lock:
            d, project = self._load(slug)
            script = self._script(d)
            segments = project.get("segments", {})
            # recordings removed from the folder by hand are simply gone
            lost = [i for i in segments if not (d / "segments" / f"{int(i):04d}.wav").is_file()]
            if lost:
                for i in lost:
                    del segments[i]
                _write_json(d / "project.json", project)
        info = self._summary(d, project, script)
        base, trainer = self._base_lines(project, script), self.trainer()
        takes = {i: self._take(t, trainer) for i, t in segments.items()}
        info["script"] = [
            {"text": text, "take": takes.get(str(i)), "imported": i >= base} for i, text in enumerate(script)
        ]
        info["limits"] = {
            "reference_seconds": MIN_REFERENCE_SECONDS,
            "train_seconds": trainer["needs"]["seconds"] if trainer["running"] else None,
        }
        return info

    def create(self, name, language="en", script_text=""):
        slug = slugify(name)
        if language not in self.languages:
            raise StudioError("Unsupported language")
        lines = _script_lines(script_text or "")[:MAX_SCRIPT_LINES] or builtin_script(language)
        if not lines:
            raise StudioError(
                f"There is no built-in script for '{language}' yet - paste the sentences you want to read "
                "(one per line) into the custom script box"
            )
        if any(len(ln) > MAX_LINE_CHARS for ln in lines):
            raise StudioError(f"Keep each script line under {MAX_LINE_CHARS} characters (roughly one sentence)")
        with self.lock:
            d = self.voices_dir / slug
            if d.exists() or (self.voices_dir / f"{slug}.wav").exists():
                raise StudioError(f"A voice called '{slug}' already exists - pick another name", 409)
            (d / "segments").mkdir(parents=True)
            (d / "script.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            _write_json(d / "project.json", {"name": name.strip()[:60], "language": language, "created": _now(), "base_lines": len(lines), "segments": {}})
        print(f"[studio] new voice '{slug}' ({language}, {len(lines)} lines)")
        return self.get(slug)

    def delete(self, slug):
        with self.lock:
            d = self._dir(slug)
            self._idle(slug)
            shutil.rmtree(d)
            (self.voices_dir / f"{slug}.wav").unlink(missing_ok=True)
            self._imports.pop(slug, None)
        self.engines.forget(f"trained:{slug}")
        self.engines.forget(f"trial:{slug}")
        print(f"[studio] deleted voice '{slug}'")

    def _idle(self, slug):
        """Refuse to pull the files out from under a training or an import. Caller holds the lock."""
        d = self.voices_dir / slug
        if self._queued(d) or self._claimed(d):
            raise StudioError("This voice is training (or waiting to) - cancel the training first", 409)
        if self._import_busy(slug):
            raise StudioError("Recordings are still being imported into this voice - wait for them, or stop the import", 409)

    def importing(self):
        """Whether any recording is waiting or being worked on."""
        with self.lock:
            return self._import_busy()

    def _import_busy(self, slug=None):
        """Whether an import is running or waiting (for this voice, or any). Caller holds the lock."""
        if slug is None:
            return bool(self._importing or self._queue)
        return self._importing == slug or any(j["slug"] == slug for j in self._queue)

    # ---- takes ---------------------------------------------------------------

    def save_take(self, slug, index, data):
        """Store the recording of script line `index` (any format ffmpeg can read)."""
        d = self._dir(slug)
        script = self._script(d)
        if not 0 <= index < len(script):
            raise StudioError("No such line", 404)
        if not data:
            raise StudioError("No audio arrived - try that line again", 422)
        try:
            wav, stats = audio.clean_take(audio.decode(data), audio.STUDIO_SR)
        except audio.AudioError as e:
            raise StudioError(str(e), 422) from None
        take = {"text": script[index], "recorded": _now(), **stats}
        with self.lock:
            d, project = self._load(slug)
            audio.write_wav(d / "segments" / f"{index:04d}.wav", wav, audio.STUDIO_SR)
            project.setdefault("segments", {})[str(index)] = take
            _write_json(d / "project.json", project)
        notes = f" [{', '.join(stats['issues'])}]" if stats["issues"] else ""
        print(f"[studio] {slug}: line {index + 1} saved ({stats['duration']:.1f}s){notes}")
        return self._take(take, self.trainer())

    def take_path(self, slug, index):
        path = self._dir(slug) / "segments" / f"{index:04d}.wav"
        if not path.is_file():
            raise StudioError("That line has not been recorded", 404)
        return path

    def _drop_empty_imports(self, d, project):
        """Forget imported lines at the end of the script that no longer have a recording."""
        script = self._script(d)
        base, n = self._base_lines(project, script), len(script)
        while n > base and str(n - 1) not in project.get("segments", {}):
            n -= 1
        if n < len(script):
            self._write_script(d, script[:n])

    def delete_take(self, slug, index):
        with self.lock:
            d, project = self._load(slug)
            (d / "segments" / f"{index:04d}.wav").unlink(missing_ok=True)
            if project.get("segments", {}).pop(str(index), None) is not None:
                _write_json(d / "project.json", project)
                if not self._import_busy(slug):
                    self._drop_empty_imports(d, project)

    def delete_recordings(self, slug):
        """Remove every recording but keep the compiled and trained voices."""
        with self.lock:
            d, project = self._load(slug)
            self._idle(slug)
            self._clear_material(d, project)
        print(f"[studio] {slug}: recordings deleted")

    def _clear_material(self, d, project):
        """Delete a voice's training material: takes, leftover imports, the imported lines' text and
        the training transcripts. Caller holds the lock and has checked the voice is idle."""
        shutil.rmtree(d / "segments", ignore_errors=True)
        (d / "segments").mkdir()
        shutil.rmtree(d / "imports", ignore_errors=True)
        project["segments"] = {}
        _write_json(d / "project.json", project)
        self._drop_empty_imports(d, project)
        for name in ("metadata_train.csv", "metadata_eval.csv"):
            (d / name).unlink(missing_ok=True)

    # Files whose changes count as working on a voice, for expire_training
    ACTIVITY = ("project.json", "script.txt", "segments", "imports", "train.json", "train.request", "train.claimed")

    def _last_activity(self, d):
        times = []
        for name in self.ACTIVITY:
            p = d / name
            try:
                times.append(p.stat().st_mtime)
                if p.is_dir():
                    times += [c.stat().st_mtime for c in p.iterdir()]
            except FileNotFoundError:
                continue
        return max(times, default=0.0)

    @staticmethod
    def _has_material(d, project):
        return bool(project.get("segments")) or any((d / "segments").glob("*.wav")) \
            or any((d / "imports").glob("*")) or (d / "metadata_train.csv").exists()

    def expire_training(self, max_age, now=None):
        """Delete the training material of every voice nobody has worked on for `max_age` seconds
        (0: never). A voice that is importing, waiting to train or training is left alone. The
        outputs stay: <name>.wav, model/ and trial/. Returns the voices cleared."""
        if max_age <= 0:
            return []
        cutoff = (time.time() if now is None else now) - max_age
        cleared = []
        with self.lock:
            for pj in sorted(self.voices_dir.glob("*/project.json")):
                d, slug = pj.parent, pj.parent.name
                if self._queued(d) or self._claimed(d) or self._import_busy(slug):
                    continue
                project = _read_json(pj, {})
                if not isinstance(project, dict) or not self._has_material(d, project):
                    continue
                if self._last_activity(d) >= cutoff:
                    continue
                self._clear_material(d, project)
                cleared.append(slug)
        for slug in cleared:
            print(f"[studio] {slug}: training material deleted after {max_age / 3600:g} h unused "
                  f"(kept: {slug}.wav, model/ and trial/ if there)")
        return cleared

    def set_text(self, slug, index, text):
        """Correct what a line says (an imported clip that was transcribed wrongly, a misread line)."""
        text = re.sub(r"\s+", " ", str(text)).strip()
        if not text:
            raise StudioError("The text cannot be empty - delete the recording instead")
        if len(text) > MAX_LINE_CHARS:
            raise StudioError(f"Keep each line under {MAX_LINE_CHARS} characters")
        with self.lock:
            d, project = self._load(slug)
            script = self._script(d)
            if not 0 <= index < len(script):
                raise StudioError("No such line", 404)
            script[index] = text
            self._write_script(d, script)
            take = project.get("segments", {}).get(str(index))
            if take and take["text"] != text:
                take.update(text=text, edited=_now())
                _write_json(d / "project.json", project)
        return {"text": text, "take": take}

    # ---- importing -----------------------------------------------------------

    def import_audio(self, slug, data, filename=""):
        """Queue an existing recording: it is cut up at its pauses and each piece transcribed, one
        upload after another (several can be sent at once; each up to MAX_IMPORT_SECONDS)."""
        name = os.path.basename(filename or "")[:80]
        with self.lock:
            d, project = self._load(slug)
            if self._training_slug():
                raise StudioError("A voice is training right now - import recordings when it has finished", 409)
            if len(self._script(d)) >= MAX_LINES:
                raise StudioError("This voice already has as many lines as it can hold")
            if not data:
                raise StudioError("No audio arrived - try again", 422)
            self._upload_seq += 1
            folder = d / "imports"
            folder.mkdir(exist_ok=True)
            ext = re.sub(r"[^a-z0-9]", "", Path(name).suffix.lower())[:8]
            path = folder / f"{int(time.time())}-{self._upload_seq:04d}{'.' + ext if ext else ''}"
            path.write_bytes(data)
            state = self._imports.get(slug)
            if state is None or not self._import_busy(slug):
                # a new batch: its progress starts over
                state = self._imports[slug] = {
                    "state": "queued", "file": name, "done": 0, "total": 0, "added": 0, "skipped": 0,
                    "queued": 0, "files": [], "message": "",
                }
            self._queue.append({"slug": slug, "path": path, "file": name})
            state["queued"] = sum(1 for j in self._queue if j["slug"] == slug)   # waiting, not the one in hand
            if self._worker is None:
                self._worker = threading.Thread(target=self._import_worker, daemon=True)
                self._worker.start()
        print(f"[studio] {slug}: queued {name or 'a recording'} ({len(data) / 1e6:.1f} MB)")
        return state

    def cancel_import(self, slug):
        """Drop this voice's waiting uploads and stop the one being imported after its current clip.
        Clips already added stay."""
        with self.lock:
            self._load(slug)
            dropped = [j for j in self._queue if j["slug"] == slug]
            self._queue = [j for j in self._queue if j["slug"] != slug]
            for j in dropped:
                j["path"].unlink(missing_ok=True)
            state = self._imports.get(slug)
            if self._importing == slug:
                self._cancel = slug
            elif state is not None and state["state"] in ("queued", "splitting", "transcribing"):
                self._finish_batch(slug, state, stopped=True)
            if state is not None:
                state["queued"] = 0
                if dropped:
                    state["files"].extend({"file": j["file"], "added": 0, "skipped": 0, "error": "Stopped before it started"} for j in dropped)
        print(f"[studio] {slug}: import stopped ({len(dropped)} waiting upload(s) dropped)")
        return self.get(slug)

    def _import_worker(self):
        asr = None
        try:
            while True:
                with self.lock:
                    if not self._queue:
                        return
                    job = self._queue.pop(0)
                    slug = job["slug"]
                    state = self._imports.get(slug)
                    try:
                        language = self._load(slug)[1].get("language", "en")
                    except StudioError:
                        state = None  # the voice was deleted meanwhile
                    if state is None:
                        job["path"].unlink(missing_ok=True)
                        continue
                    self._importing, self._cancel = slug, None
                    state.update(state="splitting", file=job["file"], done=0, total=0, message="",
                                 queued=sum(1 for j in self._queue if j["slug"] == slug))
                before = (state["added"], state["skipped"])
                at = len(state["files"])          # its place in the list, before any dropped behind it
                result = {"file": job["file"]}
                try:
                    x, clips = self._read_upload(job["path"])
                    state.update(state="transcribing", total=len(clips))
                    print(f"[studio] {slug}: importing {job['file'] or 'a recording'} ({len(x) / audio.STUDIO_SR:.0f}s, {len(clips)} clips)")
                    if asr is None:
                        state["message"] = "Loading the speech recogniser (the first time downloads it)"
                        try:
                            asr = _Transcriber(self.engines.device)
                        except Exception as e:  # noqa: BLE001
                            print(f"[studio] the speech recogniser could not be loaded: {e!r}")
                            self._drop_queue("Not imported: the speech recogniser could not be loaded")
                            raise StudioError(f"The speech recogniser could not be loaded: {e}"[:300]) from None
                        state["message"] = ""
                    self._transcribe(slug, language, x, clips, state, asr)
                except StudioError as e:
                    result["error"] = str(e)
                except Exception as e:  # noqa: BLE001
                    print(f"[studio] {slug}: import failed: {e!r}")
                    result["error"] = f"The import stopped: {e}"[:300]
                finally:
                    job["path"].unlink(missing_ok=True)
                result.update(added=state["added"] - before[0], skipped=state["skipped"] - before[1])
                print(f"[studio] {slug}: {job['file'] or 'a recording'}: "
                      + (result["error"] if "error" in result else f"{result['added']} clips added, {result['skipped']} skipped"))
                with self.lock:
                    state["files"].insert(at, result)
                    stopped = self._cancel == slug
                    if stopped or not any(j["slug"] == slug for j in self._queue):
                        self._finish_batch(slug, state, stopped=stopped)
                    self._importing, self._cancel = None, None
        finally:
            del asr
            self.engines._free()
            with self.lock:
                self._importing = None
                self._worker = None
                if self._queue:  # an upload slipped in as this thread was leaving
                    self._worker = threading.Thread(target=self._import_worker, daemon=True)
                    self._worker.start()

    def _drop_queue(self, reason):
        """Every waiting upload is left out (the recogniser can't load, so none would work)."""
        with self.lock:
            dropped, self._queue = self._queue, []
            for j in dropped:
                j["path"].unlink(missing_ok=True)
                state = self._imports.get(j["slug"])
                if state is not None:
                    state["files"].append({"file": j["file"], "added": 0, "skipped": 0, "error": reason})
            for slug in {j["slug"] for j in dropped}:
                state = self._imports.get(slug)
                if state is not None and slug != self._importing:
                    self._finish_batch(slug, state)

    def _finish_batch(self, slug, state, stopped=False):
        """The voice's last upload is done (or the import was stopped). Caller holds the lock."""
        files = state["files"]
        ok = [f for f in files if "error" not in f]
        state["state"] = "done" if ok or not files else "failed"
        state["queued"] = 0
        if stopped:
            state["message"] = "Stopped - the rest was left out"
        elif not ok and files:
            state["error"] = files[-1]["error"] if len(files) == 1 else "None of the recordings could be imported"
        try:
            self._drop_empty_imports(*self._load(slug))
        except StudioError:
            pass  # the voice was deleted meanwhile
        print(f"[studio] {slug}: import {state['state']} ({state['added']} clips added, {state['skipped']} skipped, {len(files)} file(s))")

    def _read_upload(self, path):
        try:
            data = path.read_bytes()
        except OSError:
            raise StudioError("The upload went missing - send it again", 422) from None
        try:
            x = audio.decode(data)
        except audio.AudioError as e:
            raise StudioError(str(e), 422) from None
        if len(x) > MAX_IMPORT_SECONDS * audio.STUDIO_SR:
            raise StudioError(f"That recording is over {MAX_IMPORT_SECONDS // 60} minutes - split it into shorter files")
        clips = audio.split_speech(x, audio.STUDIO_SR, IMPORT_CLIP_SECONDS)
        if not clips:
            raise StudioError("Could not find any speech in that recording", 422)
        return x, clips

    def _transcribe(self, slug, language, x, clips, state, asr):
        for a, b in clips:
            if self._cancel == slug:
                break
            state["done"] += 1
            try:
                wav, stats = audio.clean_take(x[a:b], audio.STUDIO_SR, taps=False)
            except audio.AudioError:
                state["skipped"] += 1
                continue
            text = asr(wav, audio.STUDIO_SR, language)[:MAX_LINE_CHARS]
            if not any(c.isalnum() for c in text):
                state["skipped"] += 1  # music, a cough, room noise
                continue
            with self.lock:
                d, project = self._load(slug)
                script = self._script(d)
                if len(script) >= MAX_LINES:
                    state["message"] = "The voice is full - the rest was left out"
                    for j in self._queue:
                        if j["slug"] == slug:
                            j["path"].unlink(missing_ok=True)
                    self._queue = [j for j in self._queue if j["slug"] != slug]
                    break
                project.setdefault("base_lines", len(script))
                index = len(script)
                self._write_script(d, script + [text])
                audio.write_wav(d / "segments" / f"{index:04d}.wav", wav, audio.STUDIO_SR)
                project.setdefault("segments", {})[str(index)] = {"text": text, "recorded": _now(), "source": "import", **stats}
                _write_json(d / "project.json", project)
            state["added"] += 1

    # ---- compiling -----------------------------------------------------------

    def build(self, slug):
        """Compile the best takes into voices/<slug>.wav, the clip used for cloning."""
        with self.lock:
            d, project = self._load(slug)
            takes = sorted(project.get("segments", {}).items(), key=lambda kv: int(kv[0]))
            # clean takes first, then in script order
            ranked = sorted(takes, key=lambda kv: (len(kv[1]["issues"]), int(kv[0])))
            chosen, total = [], 0.0
            for idx, take in ranked:
                if total + take["duration"] <= REFERENCE_SECONDS:
                    chosen.append(int(idx))
                    total += take["duration"]
            if total < MIN_REFERENCE_SECONDS:
                raise StudioError(f"Record a few more lines first - a voice needs at least {MIN_REFERENCE_SECONDS:.0f} seconds")
            gap = np.zeros(int(0.3 * audio.STUDIO_SR), dtype=np.float32)
            parts = []
            for idx in sorted(chosen):
                parts += [audio.read_wav(d / "segments" / f"{idx:04d}.wav")[0], gap]
            audio.write_wav(self.voices_dir / f"{slug}.wav", np.concatenate(parts[:-1]), audio.STUDIO_SR)
        print(f"[studio] {slug}: compiled {len(chosen)} takes ({total:.0f}s) into {slug}.wav")
        return {"voice": f"clone: {slug}.wav", "takes": len(chosen), "seconds": round(total, 1)}

    # ---- training ------------------------------------------------------------

    # The trainer (ParleyTrainer, its own project) does the training. It shares the voices folder, and
    # everything between the two is files in it: train.request (a job queued here), train.claimed (being
    # trained), train.cancel, train.json (progress), train.log and trial/ (the result) in the voice's
    # folder; and the trainer's heartbeat, .trainer.json, at the top: "updated", "job", "hold" (why it
    # wants the GPU, or null: voice_server.GpuHold) and "needs" (what a training takes). Without a fresh
    # heartbeat there is no training here, and the page shows none.

    @staticmethod
    def _queued(d):
        return (d / "train.request").exists()

    @staticmethod
    def _claimed(d):
        return (d / "train.claimed").exists()

    def _training_slug(self):
        """The voice that is queued or training, if any (one at a time)."""
        for name in ("train.claimed", "train.request"):
            for f in self.voices_dir.glob("*/" + name):
                return f.parent.name
        return None

    def _heartbeat(self):
        beat = _read_json(self.voices_dir / ".trainer.json")
        fresh = isinstance(beat, dict) and time.time() - float(beat.get("updated") or 0) < TRAINER_FRESH
        return beat if fresh and isinstance(beat.get("needs"), dict) else None

    def trainer(self):
        """{"running": bool, "job": slug or None, "needs": {"gpu_gb", "gpu_full_gb", "seconds", "clip_seconds"} or None}."""
        beat = self._heartbeat() or {}
        return {"running": bool(beat), "job": beat.get("job"), "needs": beat.get("needs")}

    def gpu_wanted(self):
        """Why the trainer wants the GPU to itself right now, or None."""
        return (self._heartbeat() or {}).get("hold")

    def training_status(self, slug):
        d = self.voices_dir / slug
        state = _read_json(d / "train.json")
        if not isinstance(state, dict):
            return None
        state["running"] = self._queued(d) or self._claimed(d)
        if self._queued(d):
            state["state"] = "queued"
            state["message"] = "Waiting for the trainer…" if self.trainer()["running"] else \
                "Waiting for the trainer, which isn't running. It starts with this voice when it is back"
        return state

    def training_log(self, slug, lines=60):
        try:
            with open(self._dir(slug) / "train.log", "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 16384))
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return ""
        # progress bars rewrite their line with \r; keep only what would be visible
        rows = [row.rsplit("\r", 1)[-1] for row in text.splitlines()]
        return "\n".join(rows[-lines:])

    def train(self, slug, epochs=10):
        """Queue a training for the trainer, which checks the disk and the GPU when it starts."""
        epochs = max(1, min(100, int(epochs)))
        trainer = self.trainer()
        if not trainer["running"]:
            raise StudioError("No trainer is running, so voices can't be trained here", 409)
        needs = trainer["needs"]
        with self.lock:
            d, project = self._load(slug)
            busy = self._training_slug()
            if busy:
                raise StudioError(f"'{busy}' is training (or waiting to) - one voice at a time", 409)
            if self._import_busy():
                raise StudioError("Recordings are still being imported - start the training when they have finished", 409)
            seconds = sum(t["duration"] for t in project.get("segments", {}).values() if t["duration"] <= needs["clip_seconds"])
            if seconds < needs["seconds"]:
                raise StudioError(
                    f"Training needs at least {needs['seconds']:.0f} seconds of recordings - "
                    f"you have {seconds:.0f}. Record or import a little more."
                )
            self.build(slug)  # the trained voice speaks from the freshest reference clip
            shutil.rmtree(d / "run", ignore_errors=True)
            (d / "train.cancel").unlink(missing_ok=True)
            _write_json(d / "train.json", {"state": "queued", "epochs": epochs, "epoch": 0, "progress": 0.0,
                                           "requested": _now()})
            _write_json(d / "train.request", {"epochs": epochs, "language": project.get("language", "en"),
                                              "requested": _now()})
        print(f"[studio] {slug}: training queued ({epochs} epochs, {seconds / 60:.1f} min of audio)")
        return self.training_status(slug)

    def cancel_training(self, slug):
        with self.lock:
            d = self._dir(slug)
            request = d / "train.request"
            if self._queued(d):
                try:
                    request.unlink()        # not claimed yet: it never starts
                except FileNotFoundError:
                    pass                    # the trainer claimed it this instant: cancel that below
                else:
                    state = _read_json(d / "train.json", {}) or {}
                    state.update(state="cancelled", finished=_now())
                    state.pop("message", None)
                    _write_json(d / "train.json", state)
                    return
            if not self._claimed(d):
                raise StudioError("This voice is not training", 409)
            (d / "train.cancel").write_text(_now(), encoding="utf-8")   # the trainer stops it

    # ---- keeping a training result --------------------------------------------

    def save_trial(self, slug):
        """Keep the last training result: it becomes "trained: <slug>", replacing any earlier one."""
        with self.lock:
            d = self._dir(slug)
            self._idle(slug)
            if not (d / "trial" / "model.pth").is_file():
                raise StudioError("There is no new training result to save", 409)
            meta = _read_json(d / "trial" / "voice.json", {})
            meta["saved"] = _now()
            _write_json(d / "trial" / "voice.json", meta)
            self._put_model(d, d / "trial")
        print(f"[studio] {slug}: training result saved as 'trained: {slug}'")
        return self.get(slug)

    def install_model(self, slug, folder):
        """Put a voice copied from another Parley in place (share.Follower): it becomes "trained: <slug>",
        replacing any earlier one. It needs no project here."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", slug or ""):
            raise StudioError("No such voice", 404)
        with self.lock:
            self._idle(slug)
            self._put_model(self.voices_dir / slug, Path(folder))

    def _put_model(self, d, folder):
        """`folder` becomes d/model/, at once for anything that loads it. Caller holds the lock."""
        for key in (f"trained:{d.name}", f"trial:{d.name}"):
            self.engines.forget(key)
        old = d / "model.old"
        shutil.rmtree(old, ignore_errors=True)
        if (d / "model").exists():
            (d / "model").rename(old)
        folder.rename(d / "model")
        shutil.rmtree(old, ignore_errors=True)

    def discard_trial(self, slug):
        with self.lock:
            d = self._dir(slug)
            self._idle(slug)
            self.engines.forget(f"trial:{slug}")
            shutil.rmtree(d / "trial", ignore_errors=True)
        print(f"[studio] {slug}: training result discarded")
        return self.get(slug)
