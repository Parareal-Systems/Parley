"""Shared test setup: makes the brain package importable and keeps its console quiet.

    python3 -m unittest discover -s tests -v          (from the repo root; host Python is enough
                                                       for everything but the protocol test)
    docker run --rm --network none -v "$PWD/tests:/app/tests:ro" parley-brain \
        python -m unittest discover -s tests -v       (everything, inside the brain image)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# The repo's services/brain folder; inside the image (no repo around the tests) the code is in /app.
BRAIN = os.path.join(HERE, "..", "services", "brain")
sys.path.insert(0, BRAIN if os.path.isdir(os.path.join(BRAIN, "parley")) else "/app")

import parley  # noqa: E402

parley.QUIET = True

try:
    import aiohttp  # noqa: F401,E402
    HAVE_AIOHTTP = True
except ImportError:  # pragma: no cover  (host Python without aiohttp)
    HAVE_AIOHTTP = False
