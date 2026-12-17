"""Parley brain: a self-hosted server for talking characters (see README.md).

Modules that the tests also run on a plain host Python (no third-party packages):
config, chunker, prompt, store, cards, chatstate, sse, fakellm, models, seed, listen, sttmodel.
aiohttp is needed by llm (the OpenAI-compatible client) and server (HTTP + WebSocket); turns needs
neither. numpy is needed by resample, and numpy, onnxruntime and faster-whisper by whisper (speech input).
"""
import sys

VERSION = "0.1.0"
PROTOCOL = 2
SERVER_NAME = "parley-brain"

QUIET = False   # tests set this to keep the console quiet


def log(message: str):
    """One line on the console (the container log), like the voice service's "[tts] ..." lines."""
    if not QUIET:
        print(message, file=sys.stdout, flush=True)
