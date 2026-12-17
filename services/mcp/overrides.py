"""Settings changed in the studio (its Settings page), for a service next to the brain. Stdlib only.

The brain writes this service's own settings to <folder>/overrides.env, one NAME='value' per line
(services/brain/parley/overrides.py). They win over the environment; an empty one takes the setting
back to its default. services/mcp/overrides.py is a copy: change both (tests/test_overrides.py compares them).
"""
import os
import re
import sys
import threading
import time

FOLDER = os.environ.get("OVERRIDES_DIR", "/overrides")
LINE = re.compile(r"""([A-Z][A-Z0-9_]*)=(?:'([^']*)'|"([^"]*)")""")


def read(folder=None):
    """{NAME: value}; empty without a file."""
    try:
        with open(os.path.join(folder or FOLDER, "overrides.env"), encoding="utf-8") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    found = (LINE.fullmatch(line.strip()) for line in lines)
    return {m[1]: m[2] if m[2] is not None else m[3] for m in found if m}


def apply(env=os.environ, folder=None):
    """Put the changes over the environment, before anything reads it. Returns what watch() needs."""
    changes, before = read(folder), dict(env)
    for name, value in changes.items():
        if value == "":
            env.pop(name, None)
        else:
            env[name] = value
    if changes:
        print(f"Settings changed in the studio: {', '.join(sorted(changes))}")      # never the values
    return changes, before


def start_again(before):
    """The same process with the environment it was started with, so a container stays up and a change
    that was taken back is gone. The GPU memory is freed."""
    print("Starting again with the changed settings.")
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable, *sys.argv], before)


def watch(applied, free=lambda: True, folder=None, every=2.0, again=start_again):
    """Start again when the changes differ from the ones in use, once free() says nothing would be lost."""
    changes, before = applied

    def look():
        while True:
            time.sleep(every)
            if read(folder) != changes and free():
                again(before)
                return
    threading.Thread(target=look, daemon=True, name="settings").start()
