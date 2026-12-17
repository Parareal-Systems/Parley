"""What this machine can carry: the quality tier (QUALITY, compose: PARLEY_QUALITY). Stdlib only.

| tier | chosen by auto when                                         | speech models            |
|------|-------------------------------------------------------------|--------------------------|
| low  | under 10 GB of GPU memory to use, or under 12 GB of RAM     | 1, and nothing is parked |
| mid  | anything between                                            | 3, 1 of them on the card |
| high | 20 GB of GPU memory to use, or more                         | 3, all on the card       |

"To use" is the first GPU's memory without GPU_RESERVE_GB (PARLEY_GPU_RESERVE_GB), what this machine's
other programs should keep. charts/parley/files/llm.sh has the same rule for the chat model: change
both (tests/test_quality.py compares them).

A parked model waits in RAM, 1.1 GB each, and is back on the card in 0.3 s; loading one from disk
takes 8-20 s (measured on an RTX 4070 Ti SUPER, XTTS-v2).
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

TIERS = {                       # how many speech models are kept, and how many of those on the card
    "low": {"loaded": 1, "on_card": 1},
    "mid": {"loaded": 3, "on_card": 1},
    "high": {"loaded": 3, "on_card": 3},
}
LOW_GPU_GB, HIGH_GPU_GB, LOW_RAM_GB = 10, 20, 12
PARK_RAM_GB = 6                 # RAM that must be available to park a model (moving it takes 2 for a moment)


def reserve_gb(value) -> float:
    """GPU_RESERVE_GB as a number; ValueError for anything else."""
    text = str(value or "").strip() or "0"
    try:
        gb = float(text)
    except ValueError:
        gb = -1.0
    if not 0 <= gb < 1000:
        raise ValueError(f"PARLEY_GPU_RESERVE_GB must be a number of gigabytes, not {text!r}")
    return gb


def tier(setting, gpu_gb, ram_gb, reserve=0.0) -> str:
    """The tier for a setting (auto, low, mid or high; empty is auto) on a machine with this much
    memory. ValueError for another word."""
    word = str(setting or "").strip().lower() or "auto"
    if word in TIERS:
        return word
    if word != "auto":
        raise ValueError(f"PARLEY_QUALITY must be auto, low, mid or high, not {word!r}")
    usable = (gpu_gb or 0) - reserve
    if usable < LOW_GPU_GB or ram_gb < LOW_RAM_GB:
        return "low"
    return "high" if usable >= HIGH_GPU_GB else "mid"


def gpu_total_gb() -> float:
    """The first GPU's memory in GiB, 0 without one."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0.0


def _meminfo(field, path="/proc/meminfo") -> float:
    for line in Path(path).read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 2**20
    return 0.0


def give_back_ram():
    """Return freed memory to the system. glibc keeps it otherwise: 2-3 GB after each speech model that
    was loaded, dropped or parked (8 GB after a few voice changes, measured)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):       # not glibc
        pass


def _darwin_available_gb() -> float:
    """macOS has no MemAvailable: the pages that are free or can be taken back without swapping
    (inactive, speculative, purgeable), as vm_stat counts them."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        size = int(re.search(r"page size of (\d+) bytes", out)[1])
        pages = {k.strip(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^Pages ([^:]+):\s+(\d+)\.?$", out, re.M)}
        return sum(pages.get(k, 0) for k in ("free", "inactive", "speculative", "purgeable")) * size / 2**30
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired):
        return 0.0


def ram_total_gb() -> float:
    if sys.platform == "darwin":            # an Apple silicon Mac: this memory is the GPU's too
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return _meminfo("MemTotal")


def ram_available_gb(cgroup="/sys/fs/cgroup") -> float:
    """RAM that can still be taken: the machine's, or less when the container has a limit of its own."""
    free = _darwin_available_gb() if sys.platform == "darwin" else _meminfo("MemAvailable")
    try:
        limit = (Path(cgroup) / "memory.max").read_text().strip()
        if limit != "max":
            free = min(free, (int(limit) - int((Path(cgroup) / "memory.current").read_text())) / 2**30)
    except (OSError, ValueError):
        pass
    return max(0.0, free)
