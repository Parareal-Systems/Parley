#!/usr/bin/env bash
# Parley server launcher: brain (WebSocket, REST, studio page) + llm (llama.cpp)
# + voice (text-to-speech and the Voice Studio), on an NVIDIA card or on the processor alone.
# Usage: ./ParleyServer.sh [--cpu | --gpu] [--fake-llm | --no-llm] [--no-voice]
#
# Settings and feature switches live in .env (this machine's, git-ignored). The first run makes it
# from example.env, which explains each one. docker compose reads .env for the containers, and this
# script reads it for its own switches (PARLEY_VOICE_SERVICE). What was changed in the
# studio's Settings page wins over .env, a variable set in the shell over that, and a flag below over
# all. Change .env, then run this script again.
#
#   (no flag)    brain + llama.cpp with every .gguf in models/ (pick one in the studio's model
#                dropdown) + the voice service
#   --cpu        build and run everything without a graphics card (PARLEY_DEVICE=cpu in .env). Much slower:
#                README.md, Without a graphics card
#   --gpu        the NVIDIA builds, the default (when .env says cpu)
#   --fake-llm   no llama.cpp: a fake LLM that streams canned replies (no model needed)
#   --no-llm     no llama.cpp: the brain talks to an LLM you run yourself (PARLEY_LLM_URL; Ollama,
#                KoboldCpp, LM Studio or a remote OpenAI-compatible endpoint)
#   --no-voice   no voice service: replies are text only (PARLEY_VOICE_SERVICE=off in .env)
#
#   http://127.0.0.1:8770/     the studio page (chat test)
#   ws://127.0.0.1:8770/ws     Parley protocol v2, for clients (docs/PROTOCOL.md)
#   http://127.0.0.1:8771/     llama.cpp (its own web UI and /v1 API)
#   http://127.0.0.1:8765/     the voice service: speech API (/tts, /voices) and the Voice Studio
#   https://<this machine>:8766/  the Voice Studio from a phone (the only port open to the network;
#                              PARLEY_VOICE_UI_BIND=127.0.0.1 closes it)
#
# With no .gguf in models/, it asks whether to download the default chat model (Gemma 4 12B, 7.4 GB).
# While .env doesn't say, it also asks about Breeze voices (PARLEY_BREEZE, 5 GB; NVIDIA builds only).
#
# Speech input runs Whisper on the CPU, with the model in stt/. The first start downloads it
# (small.en, 486 MB, MIT) from Hugging Face; if that fails, the brain runs without speech input.
#
# Optional environment variables (or lines in .env):
#   PARLEY_LLM_MODEL=<file>.gguf     the model loaded at startup (default: gemma-4-12B-it-Q4_K_M.gguf,
#                                    or else the first .gguf in models/). Others: the model dropdown
#   PARLEY_QUALITY=auto              how much of this machine Parley uses: auto, low, mid or high
#   PARLEY_GPU_RESERVE_GB=0          GPU memory to leave to other programs
#   PARLEY_LLM_GPU_LAYERS=auto       layers on the GPU (auto: as many as fit). Fewer frees memory but is much slower
#   PARLEY_LLM_URL=http://...:port/v1  the LLM the brain talks to (default: the llm service)
#   PARLEY_LLM_KEY=...               bearer token for a remote endpoint
#   PARLEY_PORT=8770                 the brain's port
#   PARLEY_TOKEN=...                 require a token from clients (off by default)
#   PARLEY_STT=off                   no speech input (and no model download); "fake" for client tests
#   PARLEY_STT_MODEL=small.en        the speech model: small.en, large-v3-turbo, distil-large-v3 (downloaded),
#                                    or any CTranslate2 Whisper folder you put in stt/
#   PARLEY_TORCH_INDEX_URL=...       the PyTorch build in the voice image (default: picked from the NVIDIA
#                                    driver; --cpu always takes the CPU build)
#   PARLEY_VOICE_UI_BIND=127.0.0.1   keep the https Voice Studio to this machine
#   PARLEY_VOICE_DIR=/full/path      the voice folder, if it isn't ./voice (an SSD makes training much faster)
# More settings: example.env, README.md (Settings), or data/settings.json.

set -e
cd "$(dirname "$0")"

# .env: made from example.env on the first run. Only PARLEY_* lines are read here, as plain text
# (nothing in the file is run), and a variable already set in the shell is kept. They are not
# exported: docker compose reads .env itself.
if [ ! -f .env ] && [ -f example.env ]; then
    cp example.env .env
    echo "Made .env from example.env: this machine's settings and feature switches (git-ignored)."
fi
load_env() {        # load_env FILE [export]
    local line name value
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?(PARLEY_[A-Za-z0-9_]*)=(.*)$ ]] || continue
        name="${BASH_REMATCH[2]}"; value="${BASH_REMATCH[3]}"
        [ -n "${!name+x}" ] && continue                    # the shell wins
        if [[ "$value" =~ ^\"(.*)\"[[:space:]]*(#.*)?$ || "$value" =~ ^\'(.*)\'[[:space:]]*(#.*)?$ ]]; then
            value="${BASH_REMATCH[1]}"
        else
            value="${value%%[[:space:]]#*}"                 # an unquoted value ends at " #"
            value="${value%"${value##*[![:space:]]}"}"
        fi
        printf -v "$name" '%s' "$value"
        [ "${2:-}" != export ] || export "${name?}"
    done < "$1"
}
# The settings changed in the studio that decide how the containers are made. They come first and are
# exported, so docker compose takes them over .env. The services read their other changes themselves.
[ -f data/overrides/setup.env ] && load_env data/overrides/setup.env export
[ -f .env ] && load_env .env
# switch NAME DEFAULT: 1 for on, 0 for off
switch() {
    local word
    word=$(printf '%s' "${!1:-$2}" | tr '[:upper:]' '[:lower:]')
    case "$word" in
        on|1|true|yes) echo 1 ;;
        off|0|false|no) echo 0 ;;
        *) echo "$1='${!1}' is neither on nor off; using $2." >&2
           [ "$2" = on ] && echo 1 || echo 0 ;;
    esac
}

MODE=full
DEVICE="${PARLEY_DEVICE:-gpu}"
VOICE=$(switch PARLEY_VOICE_SERVICE on)
for arg in "$@"; do
    case "$arg" in
        --cpu) DEVICE=cpu ;;
        --gpu) DEVICE=gpu ;;
        --fake-llm) MODE=fake ;;
        --no-llm) MODE=nollm ;;
        --no-voice) VOICE=0 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)"; exit 1 ;;
    esac
done

# Which builds docker compose takes (docker-compose.devices.yml)
PARLEY_DEVICE=$(printf '%s' "$DEVICE" | tr '[:upper:]' '[:lower:]')
case "$PARLEY_DEVICE" in
    gpu|cpu) export PARLEY_DEVICE ;;
    *) echo "PARLEY_DEVICE='$DEVICE' is neither gpu nor cpu."; exit 1 ;;
esac
if ! command -v docker >/dev/null 2>&1; then
    echo "Docker not found. Install Docker and try again."
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Docker is installed but not running (or you lack permission to use it)."
    exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
    echo "The Docker Compose plugin is missing ('docker compose'). Install it and try again."
    exit 1
fi

# These folders are git-ignored and bind-mounted. Create them first: if one is missing,
# Docker creates it owned by root and the containers (which run as you) cannot write to it.
VOICE_DIR="${PARLEY_VOICE_DIR:-./voice}"
if [ -n "${PARLEY_VOICE_DIR:-}" ] && [ ! -d "$VOICE_DIR" ]; then     # don't start on an empty folder under an unmounted disk
    echo "PARLEY_VOICE_DIR is $VOICE_DIR, which doesn't exist. Mount its disk or create the folder, then try again."
    exit 1
fi
mkdir -p data models stt "$VOICE_DIR"/{models,voices,cache,certs}
mkdir -p -m 700 data/overrides/{voice,llm}

# The containers run as you, so everything they write into data/ stays yours.
export PARLEY_UID PARLEY_GID
PARLEY_UID=$(id -u)
PARLEY_GID=$(id -g)

DEFAULT_MODEL=gemma-4-12B-it-Q4_K_M.gguf     # README.md, The model
MODEL_URL=https://huggingface.co/lmstudio-community/gemma-4-12B-it-GGUF/resolve/40b870babe39398ce917bbf4b4ff9b5a1f12710e/$DEFAULT_MODEL
MODEL_BYTES=7381382944
MODEL_SHA256=95d83ba36642b1f385fb906b5962a71763361be3bac930a709945f72d97473f8

# Downloads the default model into models/. It is a .part file until its size and SHA-256 are right, so
# llama.cpp never lists half a model, and a download that was cut off goes on where it stopped.
fetch_model() {
    local part="models/$DEFAULT_MODEL.part" have=0 free
    [ -f "$part" ] && have=$(wc -c < "$part")
    free=$(df -Pk models | awk 'NR == 2 { print $4 }')
    if [ $((free * 1024)) -lt $((MODEL_BYTES - have)) ]; then
        echo "Not enough room in models/: $(((MODEL_BYTES - have) / 1000000)) MB needed, $((free * 1024 / 1000000)) MB free."
        return 1
    fi
    if [ "$have" -lt "$MODEL_BYTES" ]; then
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 -C - -o "$part" "$MODEL_URL" || have=failed
        elif command -v wget >/dev/null 2>&1; then
            wget -c -O "$part" "$MODEL_URL" || have=failed
        else
            echo "This needs curl or wget, and neither is installed."
            return 1
        fi
        if [ "$have" = failed ]; then
            echo "The download stopped. Run ./ParleyServer.sh again to go on where it left off."
            return 1
        fi
    fi
    echo "Checking the file (about a minute)..."
    if [ "$(sha256sum < "$part" | cut -d ' ' -f 1)" != "$MODEL_SHA256" ]; then
        rm -f "$part"
        echo "The file is not the one that was published (its SHA-256 differs), so it was deleted. Try again."
        return 1
    fi
    mv "$part" "models/$DEFAULT_MODEL"
    echo "The model is ready: models/$DEFAULT_MODEL"
}

# Breeze voices are asked about once: a yes or no goes into .env, and the Settings page can change it. The
# voice service downloads the model itself, in the background (services/voice/server/breeze.py).
BREEZE_ASKED=
ask_breeze() {
    local answer= word line='^[[:space:]]*(export[[:space:]]+)?PARLEY_BREEZE='
    [ -z "$BREEZE_ASKED" ] && [ -z "$PARLEY_BREEZE" ] && [ -t 0 ] && [ -f .env ] || return 0
    [ "$VOICE" = 1 ] && [ "$PARLEY_DEVICE" = gpu ] && [ "$(uname -m)" = x86_64 ] || return 0
    grep -qs '^BREEZE=' data/overrides/voice/overrides.env && return 0       # the Settings page has said
    BREEZE_ASKED=1
    echo "Breeze voices sound the most natural and need no training. English and Chinese, for non-commercial"
    echo "use only: 5 GB from huggingface.co, and 4.7 GB of graphics memory beside the chat model."
    read -r -p "Download them too? [y/n] " answer || true
    case "$answer" in
        [Yy]|[Yy][Ee][Ss]) word=on ;;
        [Nn]|[Nn][Oo]) word=off ;;
        *) return 0 ;;                                     # no answer: off for now, and asked next time
    esac
    if grep -qE "$line" .env; then
        sed -i --follow-symlinks -E "s/$line.*/PARLEY_BREEZE=$word/" .env
    else
        printf '\nPARLEY_BREEZE=%s\n' "$word" >> .env
    fi
    export PARLEY_BREEZE=$word
}

if [ "$MODE" = full ]; then
    shopt -s nullglob
    found=(models/*.gguf)
    shopt -u nullglob
    if [ "${#found[@]}" -eq 0 ]; then
        echo "No chat model yet: models/ has no .gguf file."
        answer=
        if [ -t 0 ]; then        # somebody is there to answer
            echo "The default is Gemma 4 12B (Google, Apache-2.0): 7.4 GB from huggingface.co, kept in models/."
            read -r -p "Download it now? [y/n] " answer || true
        fi
        case "$answer" in
            [Yy]|[Yy][Ee][Ss])
                ask_breeze        # before the long download, while somebody is still there
                fetch_model || exit 1 ;;
            *) cat <<EOF

To add one yourself (README.md, The model):
  1. Download $DEFAULT_MODEL (7.4 GB) from the Hugging Face repo
     lmstudio-community/gemma-4-12B-it-GGUF, or any other instruct GGUF.
  2. Put it in models/ and run ./ParleyServer.sh again.

Until then:
  ./ParleyServer.sh --fake-llm   try the studio with canned replies
  ./ParleyServer.sh --no-llm     use an LLM you already run (set PARLEY_LLM_URL)
EOF
               exit 1 ;;
        esac
        found=("models/$DEFAULT_MODEL")
    fi
    if [ -z "$PARLEY_LLM_MODEL" ]; then
        if [ -f "models/$DEFAULT_MODEL" ]; then
            PARLEY_LLM_MODEL=$DEFAULT_MODEL
        else
            PARLEY_LLM_MODEL=$(basename "${found[0]}")
            echo "models/$DEFAULT_MODEL is not there; starting with $PARLEY_LLM_MODEL instead."
        fi
    elif [ ! -f "models/${PARLEY_LLM_MODEL%.gguf}.gguf" ]; then
        echo "Note: models/$PARLEY_LLM_MODEL does not exist. The studio will show no model until you"
        echo "pick one of these in its model dropdown:"
        for f in "${found[@]}"; do echo "  $(basename "$f")"; done
    fi
    export PARLEY_LLM_MODEL
fi
ask_breeze
if [ "$PARLEY_DEVICE" = gpu ] && { [ "$MODE" = full ] || [ "$VOICE" = 1 ]; } && ! docker info 2>/dev/null | grep -qi nvidia; then
    echo "NVIDIA container runtime not detected: the GPU builds need it (NVIDIA Container Toolkit)."
    echo "Without an NVIDIA card, use the CPU builds: ./ParleyServer.sh --cpu"
fi

case "$MODE" in
    fake) export PARLEY_LLM=fake ;;
    *) export PARLEY_LLM=openai ;;
esac

# The voice image: PyTorch's default wheels are built for the newest CUDA and silently fall back
# to the CPU on an older driver, so CUDA 12 drivers get the cu126 wheels.
if [ "$PARLEY_DEVICE" = gpu ] && [ -z "$PARLEY_TORCH_INDEX_URL" ] && command -v nvidia-smi >/dev/null 2>&1; then
    DRIVER_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\).*/\1/p' | head -n1)
    if [ "$DRIVER_CUDA" = "12" ]; then
        export PARLEY_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
    fi
fi
# This machine's names for the Voice Studio's https certificate and phone link: its address on
# the network (the source address of the default route, read from the routing table) and host name.
if [ -z "$PARLEY_VOICE_HOSTS" ]; then
    LAN_IP=$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n1)
    export PARLEY_VOICE_HOSTS="$LAN_IP,$(hostname 2>/dev/null),$(hostname 2>/dev/null).local"
fi

SERVICES=(brain)
[ "$VOICE" = 1 ] && SERVICES+=(voice)
if [ "$PARLEY_DEVICE" = cpu ]; then SIZE="about 1 GB"; else SIZE="about 10 GB"; fi
echo "Building ${SERVICES[*]} for the ${PARLEY_DEVICE^^} (quick after the first time; the voice image's first build downloads $SIZE)..."
docker compose build "${SERVICES[@]}"

# Speech input: the Whisper model in stt/<model>/, downloaded once (every file checked against
# its SHA-256) by the brain image itself. Without it the brain still starts, with speech input
# off: clients get stt_unavailable for mic.start.
STT_MODEL="${PARLEY_STT_MODEL:-small.en}"
if [ "${PARLEY_STT:-whisper}" = whisper ]; then
    if ! docker run --rm --network none --user "$PARLEY_UID:$PARLEY_GID" -v "$PWD/stt:/stt:ro" parley-brain \
            python -m parley.sttmodel check --dir /stt --model "$STT_MODEL" >/dev/null 2>&1; then
        echo "Speech input needs the Whisper model '$STT_MODEL' in stt/$STT_MODEL/. Downloading it once:"
        if docker run --rm --user "$PARLEY_UID:$PARLEY_GID" -v "$PWD/stt:/stt" parley-brain \
                python -m parley.sttmodel fetch --dir /stt --model "$STT_MODEL"; then
            echo "Speech model ready in stt/$STT_MODEL/."
        else
            echo "No speech model, so the brain starts without speech input. Run ./ParleyServer.sh again to"
            echo "retry, or start with PARLEY_STT=off to skip this step."
        fi
    fi
fi

if [ "$MODE" = full ]; then
    if [ "$PARLEY_DEVICE" = cpu ]; then
        echo "Starting ${SERVICES[*]} llm (first model: $PARLEY_LLM_MODEL, on the processor)..."
        echo "The first start pulls the llama.cpp CPU image (about 0.3 GB)."
    else
        echo "Starting ${SERVICES[*]} llm (first model: $PARLEY_LLM_MODEL, GPU layers: ${PARLEY_LLM_GPU_LAYERS:-auto})..."
        echo "The first start pulls the llama.cpp CUDA image (several GB)."
    fi
    docker compose up -d --no-deps "${SERVICES[@]}" llm
else
    echo "Starting ${SERVICES[*]} ($([ "$MODE" = fake ] && echo "fake LLM" || echo "LLM at ${PARLEY_LLM_URL:-http://127.0.0.1:8771/v1}"))..."
    docker compose up -d --no-deps "${SERVICES[@]}"
    if [ -n "$(docker compose ps -q llm 2>/dev/null)" ]; then
        echo "Note: the llm container from an earlier start is still running. Stop it with: docker compose stop llm"
    fi
fi
if [ "$VOICE" = 0 ] && [ -n "$(docker compose ps -q voice 2>/dev/null)" ]; then
    echo "Note: the voice service from an earlier start is still running. Stop it with: docker compose stop voice"
fi

PORT="${PARLEY_PORT:-8770}"
# Wait briefly for the brain to answer (it starts in about a second)
ok=0
if command -v curl >/dev/null 2>&1; then
    for _ in $(seq 1 20); do
        if curl -fsS -o /dev/null --max-time 1 "http://127.0.0.1:${PORT}/api/info" ${PARLEY_TOKEN:+-H "Authorization: Bearer $PARLEY_TOKEN"} 2>/dev/null; then
            ok=1; break
        fi
        sleep 0.5
    done
fi

echo
if [ "$ok" = 1 ]; then echo "Parley brain is up."; else echo "The brain is not answering yet; check: docker compose logs -f brain"; fi
echo "  Studio:     http://127.0.0.1:${PORT}/${PARLEY_TOKEN:+?token=...}"
echo "  WebSocket:  ws://127.0.0.1:${PORT}/ws   (for clients; see docs/PROTOCOL.md)"
if [ "$MODE" = full ]; then
    echo "  llama.cpp:  http://127.0.0.1:8771/   (loading a 12B model takes a minute; watch: docker compose logs -f llm)"
    echo "  Models:     every .gguf in models/ is in the studio's model dropdown; picking one switches"
    echo "              the model for every client (one in memory at a time)."
fi
if [ "$VOICE" = 1 ]; then
    echo "  Voice:      http://127.0.0.1:8765/   the Voice Studio (record, import and compile voices; the"
    echo "              first start downloads XTTS-v2, about 1.8 GB: watch docker compose logs -f voice)"
    if [ "$BREEZE_ASKED" = 1 ] && [ "$PARLEY_BREEZE" = on ] && ! compgen -G "$VOICE_DIR/models/breeze/*.gguf" >/dev/null; then
        echo "  Breeze:     its 5 GB download goes on in the background; the studio's Status page shows how far it is"
    fi
    if [ "${PARLEY_VOICE_UI_BIND:-0.0.0.0}" != 127.0.0.1 ] && [ -n "$LAN_IP" ]; then
        URL="https://${LAN_IP}:8766/"
        echo "  Phone:      $URL   (the Voice Studio on your network; accept the certificate warning once)"
        docker compose exec -T voice segno --compact "$URL" 2>/dev/null || true
    fi
fi
echo "  Logs:       docker compose logs -f brain"
echo "  Stop:       docker compose down"
