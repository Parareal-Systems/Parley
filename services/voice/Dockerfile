# The voice service: text-to-speech and the Voice Studio.
#   docker build -t parley-voice services/voice
# CPU-only, smaller:  add --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
# A specific CUDA:    add --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
# (ParleyServer.sh picks cu126 for drivers that only support CUDA 12.)
FROM python:3.11-slim AS base

ARG TORCH_INDEX_URL=

# ffmpeg: needed by torchcodec; libsndfile1: audio I/O; espeak-ng: phonemizer for some models
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# coqui-tts does not install PyTorch itself, so install it first
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --no-cache-dir torch torchaudio torchcodec --index-url "$TORCH_INDEX_URL"; \
    else \
        pip install --no-cache-dir torch torchaudio torchcodec; \
    fi

# Pinned to the version the trainer uses (the ParleyTrainer project): the voices it trains have to load
# here. Its Dockerfile has the same steps up to this one, so on one machine the images share them.
# 'six' is imported by coqui-tts without being declared as a dependency.
# transformers is capped below 5: coqui-tts 0.28 asks only for >=4.57, and transformers 5.x
# breaks XTTS generation ("'NoneType' object has no attribute 'get_seq_length'", seen with
# 5.27.0 on 2026-12-11, when a rebuild without the build cache pulled it in).
ARG COQUI_TTS_VERSION=0.28.0
# On 64-bit ARM (a Mac's Docker, for one) monotonic-alignment-search has no wheel and is compiled, so a
# compiler is there for this step only. On x86-64 nothing more is installed.
RUN set -e; arm=; [ "$(uname -m)" = x86_64 ] || arm=1; \
    if [ -n "$arm" ]; then apt-get update; apt-get install -y --no-install-recommends gcc g++ libc6-dev; fi; \
    pip install --no-cache-dir "coqui-tts==${COQUI_TTS_VERSION}" "transformers>=4.57,<5" six; \
    if [ -n "$arm" ]; then apt-get purge -y --auto-remove gcc g++ libc6-dev; rm -rf /var/lib/apt/lists/*; fi

# g2p-en: phonemizer for the FastSpeech2 model (it needs a little NLTK data, baked in
#         here so the container never has to fetch it at run time)
# segno:  renders the "open this on your phone" QR code
RUN pip install --no-cache-dir g2p-en segno \
    && python -m nltk.downloader -q -d /usr/local/share/nltk_data \
        averaged_perceptron_tagger averaged_perceptron_tagger_eng cmudict \
    && chmod -R a+rX /usr/local/share/nltk_data

# HF_HOME lives in the models volume: XTTS-v2, OpenVoice and FastSpeech2 are fetched
# through the Hugging Face hub, whose default cache (~/.cache) is lost with the container.
# HOME and the numba/matplotlib caches point at /tmp so the container also works when
# started as a non-root user (compose does that, so files in the mounted folders belong
# to you rather than to root).
# The containers share the host's network (docker-compose.yml): the plain-http port stays on
# this machine, and the https Voice Studio (for phones) is open to the network.
# COQUI_TOS_AGREED: XTTS-v2's weights come under the Coqui Public Model License, which allows
# non-commercial use only (README.md, Licenses).
ENV BIND_HOST=127.0.0.1 \
    UI_BIND_HOST=0.0.0.0 \
    TTS_HOME=/models \
    HF_HOME=/models/huggingface \
    COQUI_TOS_AGREED=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib

# ---- audio.cpp, which runs Breeze 2 (server/breeze.py) ------------------------------------
# Its C library (Apache-2.0), in the build for the CUDA that PyTorch brought along: they share those
# libraries. Nothing is fetched for a CPU-only PyTorch or another processor; Breeze is then not offered.
FROM base AS audiocpp
ARG AUDIOCPP_VERSION=0.9.8
RUN mkdir -p /opt/audiocpp && python - "$AUDIOCPP_VERSION" <<'EOF'
import hashlib, io, platform, sys, tarfile, urllib.request
import torch
BUILDS = {  # CUDA's major version: the build, its SHA-256
    "13": ("cuda13.3", "892a01528ba7bc6aedcc5e9ef9fc7fcd9135a0b41854cdc17a10fb8f87fd1b8f"),
    "12": ("cuda12.8", "ee210291844e34b871bc22cb0ee82f2230e7da1c00b3b1aa6dc7334cb5cc7833"),
}
version, major = sys.argv[1], (torch.version.cuda or "").split(".")[0]
if platform.machine() != "x86_64" or major not in BUILDS:
    sys.exit(print(f"No audio.cpp for {platform.machine()} with CUDA {torch.version.cuda}: without Breeze"))
build, sha256 = BUILDS[major]
url = f"https://github.com/0xShug0/audio.cpp/releases/download/v{version}/audio-v{version}-lib-ubuntu-x64-{build}.tar.gz"
data = urllib.request.urlopen(url, timeout=600).read()
if hashlib.sha256(data).hexdigest() != sha256:
    sys.exit(f"{url} is not the file this was written for")
with tarfile.open(fileobj=io.BytesIO(data)) as archive:
    for member in archive:
        name = member.name.rsplit("/", 1)[-1]
        if member.isfile() and (name.startswith("libaudiocpp.so") or name.endswith("LICENSE")):
            with open("/opt/audiocpp/" + ("libaudiocpp.so" if name.startswith("lib") else name), "wb") as f:
                f.write(archive.extractfile(member).read())
EOF

# ---- the voice service ------------------------------------------------------------------------
FROM base
COPY --from=audiocpp /opt/audiocpp /opt/audiocpp
COPY server/ /app/
# Persist downloaded models, voices (clone samples, recordings, trained models),
# the audio cache and the HTTPS certificate
VOLUME ["/models", "/app/voices", "/app/cache", "/app/certs"]
# 8765: the speech API and the Voice Studio over plain HTTP     8766: the same over HTTPS (for phones)
EXPOSE 8765 8766
# Extra flags go after the image name, e.g.:  docker run ... parley-voice --cpu --language en
ENTRYPOINT ["python", "voice_server.py"]
