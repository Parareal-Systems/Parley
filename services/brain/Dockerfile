# Parley brain: WebSocket protocol, REST, turn engine and the studio page.
# Build:  docker build -t parley-brain services/brain      (from the repo root)
# Tests:  docker run --rm --network none -v "$PWD/tests:/app/tests:ro" parley-brain \
#             python -m unittest discover -s tests -v
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY parley/ /app/parley/
COPY web/ /app/web/

# HOME points at /tmp so the container also works started as a non-root user
# (docker-compose.yml does that, so files in data/ belong to you rather than to root).
# The database and settings.json live in /app/data, bind-mounted from ./data.
# The speech model is a local folder (compose mounts ./stt at /stt), so the Hugging Face library
# faster-whisper brings along never goes online.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    PARLEY_DATA=/app/data \
    PARLEY_STT_DIR=/stt \
    HF_HUB_OFFLINE=1

# 8770: WebSocket /ws, REST /api, /audio and the studio page (binds 127.0.0.1 by default;
# compose uses the host network, so nothing is published)
EXPOSE 8770

CMD ["python", "-m", "parley"]
