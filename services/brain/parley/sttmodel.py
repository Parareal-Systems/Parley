"""The speech-recognition models: where they come from, checking them, downloading them once.

A model is a CTranslate2 conversion of Whisper in <stt_dir>/<name>/ (compose mounts ./stt at /stt).
Not under models/: the llama.cpp router scans that folder. ParleyServer.sh runs

    python -m parley.sttmodel check --dir /stt --model small.en     exit 0: present
    python -m parley.sttmodel fetch --dir /stt --model small.en     download, verify, move into place

Every file is pinned to a repository revision, a size and a SHA-256, and goes into place only
after it matches. Any other folder with a model.bin works too (PARLEY_STT_MODEL=<folder>); it is
just not downloaded for you. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "small.en"

# name -> repo, revision, licence, files {name: (bytes, sha256)}. All MIT. Hashes checked 2026-12-10.
MODELS = {
    "small.en": {
        "repo": "Systran/faster-whisper-small.en",
        "revision": "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
        "license": "MIT",
        "about": "Whisper small, English only (244M parameters)",
        "files": {
            "config.json": (2657, "666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae"),
            "model.bin": (483545366, "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a"),
            "tokenizer.json": (2128466, "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
            "vocabulary.txt": (422309, "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
        },
    },
    # faster-whisper maps "large-v3-turbo" to mobiuslabsgmbh/faster-whisper-large-v3-turbo; Hugging
    # Face now redirects that name here.
    "large-v3-turbo": {
        "repo": "dropbox-dash/faster-whisper-large-v3-turbo",
        "revision": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        "license": "MIT",
        "about": "Whisper large-v3 turbo, multilingual (809M parameters)",
        "files": {
            "config.json": (2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
            "model.bin": (1617884929, "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
            "preprocessor_config.json": (340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
            "tokenizer.json": (2710337, "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
            "vocabulary.json": (1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
        },
    },
    "distil-large-v3": {
        "repo": "Systran/faster-distil-whisper-large-v3",
        "revision": "c3058b475261292e64a0412df1d2681c06260fab",
        "license": "MIT",
        "about": "Distil-Whisper large-v3, English (756M parameters)",
        "files": {
            "config.json": (2690, "90c55f775cc4e0bb17293d0bf12f96557a486f20dea886fabd8e6075a3588b21"),
            "model.bin": (1512927867, "b79368e19b6623813609431a6e5ee309a71506701ebc49fd7820e692dec7c5f5"),
            "preprocessor_config.json": (340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
            "tokenizer.json": (2480617, "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca"),
            "vocabulary.json": (1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
        },
    },
}
REQUIRED = ("model.bin", "config.json", "tokenizer.json")     # for a folder that is not in MODELS


def size_mb(name: str) -> int:
    return round(sum(size for size, _ in MODELS[name]["files"].values()) / 1e6)


def problem(folder, name: str) -> str | None:
    """Why <folder> cannot be loaded as model `name`, or None. Checks names and sizes only
    (`fetch` verified the hashes when it downloaded them)."""
    folder = Path(folder)
    if not folder.is_dir():
        return f"no speech model at {folder}"
    spec = MODELS.get(name)
    if spec is None:
        missing = [f for f in REQUIRED if not (folder / f).is_file()]
        return f"{folder} has no {', '.join(missing)}" if missing else None
    for fname, (size, _sha) in spec["files"].items():
        path = folder / fname
        if not path.is_file():
            return f"{path} is missing"
        if path.stat().st_size != size:
            return f"{path} is {path.stat().st_size} bytes, not {size} (an unfinished download?)"
    return None


def _download(url: str, dest: Path, size: int, sha256: str, say):
    digest = hashlib.sha256()
    got = 0
    step = max(size // 10, 1)
    shown = 0
    request = urllib.request.Request(url, headers={"User-Agent": "parley-brain"})
    with urllib.request.urlopen(request, timeout=60) as resp, open(dest, "wb") as out:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            out.write(block)
            digest.update(block)
            got += len(block)
            if size > 50_000_000 and got // step > shown:
                shown = got // step
                say(f"  {dest.name[:-5]}: {min(100, shown * 10)}% of {size / 1e6:.0f} MB")
    if got != size:
        raise ValueError(f"{dest.name[:-5]}: got {got} bytes, expected {size}")
    if digest.hexdigest() != sha256:
        raise ValueError(f"{dest.name[:-5]}: SHA-256 {digest.hexdigest()} does not match {sha256}")


def fetch(stt_dir, name: str, say=print) -> Path:
    """Download model `name` into <stt_dir>/<name>/, verifying every file. Files already there with
    the right size are kept. Raises on any failure (the folder is then left without them)."""
    spec = MODELS[name]
    folder = Path(stt_dir) / name
    staging = folder / ".download"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for fname, (size, sha) in spec["files"].items():
            target = folder / fname
            if target.is_file() and target.stat().st_size == size:
                continue
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{fname}"
            part = staging / (fname + ".part")
            _download(url, part, size, sha, say)
            os.replace(part, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return folder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m parley.sttmodel", description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=("check", "fetch", "list"))
    parser.add_argument("--dir", default=os.environ.get("PARLEY_STT_DIR") or "stt")
    parser.add_argument("--model", default=os.environ.get("PARLEY_STT_MODEL") or DEFAULT_MODEL)
    args = parser.parse_args(argv)
    if args.action == "list":
        for name, spec in MODELS.items():
            print(f"{name:16s} {size_mb(name):5d} MB  {spec['license']}  {spec['repo']}  {spec['about']}")
        return 0
    folder = Path(args.dir) / args.model
    if args.action == "check":
        why = problem(folder, args.model)
        print(why or f"{folder}: ok")
        return 1 if why else 0
    if args.model not in MODELS:
        print(f"'{args.model}' is not a model this script knows ({', '.join(MODELS)}). Put its CTranslate2 "
              f"files in {folder} yourself.", file=sys.stderr)
        return 2
    spec = MODELS[args.model]
    print(f"Downloading Whisper {args.model} ({size_mb(args.model)} MB, {spec['license']}) from "
          f"huggingface.co/{spec['repo']} into {folder} ...", flush=True)
    t0 = time.monotonic()
    try:
        fetch(args.dir, args.model, say=lambda line: print(line, flush=True))
    except (OSError, ValueError) as e:
        print(f"Download failed: {e}", file=sys.stderr)
        return 1
    print(f"Done in {time.monotonic() - t0:.0f} s; every file matches its SHA-256.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
