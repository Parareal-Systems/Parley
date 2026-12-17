#!/usr/bin/env bash
# Parley on this machine's Kubernetes (k3s), instead of docker compose (README.md, On Kubernetes).
# Builds the images, hands them to k3s and runs Helm. Everything else is in the chart, charts/parley,
# and nothing outside the cluster is configured.
#
#   ./ParleyCluster.sh            after a change to the code (or .env); more arguments go to helm
#
# After a change to .env or the chart alone, Helm is enough:
#   helm upgrade parley charts/parley -n parley --reset-then-reuse-values --set-file env=.env \
#     --set-file overrides=data/overrides/setup.env
# Remove it (data/, models/, stt/ and voice/ stay):
#   helm -n parley uninstall parley

set -euo pipefail
cd "$(dirname "$0")"
# k3s's kubectl reads a root-only file unless it is told otherwise
[ -z "${KUBECONFIG:-}" ] && [ -f "$HOME/.kube/config" ] && export KUBECONFIG="$HOME/.kube/config"

# What the studio's Settings page changed: the services read their own, the chart what the pods are made of
mkdir -p -m 700 data/overrides/{voice,llm,mcp}
SETUP=data/overrides/setup.env
[ -f "$SETUP" ] || (umask 077; : > "$SETUP")
ENV_FILES=()
[ ! -f .env ] || ENV_FILES=(--env-file .env)
# A setting as the chart reads it (a variable in the shell doesn't reach it)
setting() { env -u "$1" docker compose "${ENV_FILES[@]}" --env-file "$SETUP" config --environment | sed -n "s/^$1=//p"; }
# The GPU or the CPU builds (docker-compose.devices.yml); compose itself refuses another word
PARLEY_DEVICE=$(setting PARLEY_DEVICE)
export PARLEY_DEVICE="${PARLEY_DEVICE:-gpu}"

if [ -n "$(docker compose ps -q --status running)" ]; then
    echo "Parley is running in docker compose, with the same GPU memory, ports and database. Stop it first:" >&2
    echo "  docker compose down" >&2
    exit 1
fi

# ---- build ---------------------------------------------------------------------------------------
echo "Building the images (quick after the first time)..."
export BUILDX_NO_DEFAULT_ATTESTATIONS=1      # they hold the build time, so every build would get a new id
if [ "$PARLEY_DEVICE" = gpu ] && ! grep -qs '^PARLEY_TORCH_INDEX_URL=.' .env && nvidia-smi 2>/dev/null | grep -q 'CUDA Version: 12'; then
    export PARLEY_TORCH_INDEX_URL="${PARLEY_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"      # as in ParleyServer.sh
fi
declare -A IMAGE=([brain]=parley-brain [mcp]=parley-mcp) TAG=()
if [ "$PARLEY_DEVICE" = cpu ]; then
    IMAGE+=([voice]=parley-voice:cpu [llm]=ghcr.io/ggml-org/llama.cpp:server)
else
    IMAGE+=([voice]=parley-voice [llm]=ghcr.io/ggml-org/llama.cpp:server-cuda)
fi
docker compose --progress quiet build brain voice
docker build -q -t parley-mcp services/mcp >/dev/null
docker image inspect "${IMAGE[llm]}" >/dev/null 2>&1 || docker pull "${IMAGE[llm]}"

VALUES=(--set-string "dataDir=$PWD" --set "uid=$(id -u),gid=$(id -g)")
[ ! -f .env ] || VALUES+=(--set-file env=.env)
VALUES+=(--set-file "overrides=$SETUP")
for name in "${!IMAGE[@]}"; do
    id=$(docker image inspect -f '{{.Id}}' "${IMAGE[$name]}"); id=${id#sha256:}
    TAG[$name]=${id:0:12}
    VALUES+=(--set-string "images.$name=${TAG[$name]}")
done

# ---- install -------------------------------------------------------------------------------------
install() { helm upgrade --install parley charts/parley -n parley --create-namespace "${VALUES[@]}" "$@"; }
VOICE_DIR=$(setting PARLEY_VOICE_DIR)
if [ -n "$VOICE_DIR" ] && [ ! -d "$VOICE_DIR" ]; then
    echo "PARLEY_VOICE_DIR is $VOICE_DIR, which doesn't exist. Mount its disk or create the folder, then try again." >&2
    exit 1
fi
mkdir -p data models stt "${VOICE_DIR:-voice}"/{models,voices,cache,certs}
if ! kubectl -n parley rollout status deployment/registry --timeout=1s >/dev/null 2>&1; then
    echo "First install: starting the image registry..."
    install "$@" --set brain.enabled=false,llm.enabled=false,voice.enabled=false,mcp.enabled=false >/dev/null
    kubectl -n parley rollout status deployment/registry --timeout=180s
fi
echo "Pushing the images to it (the first time takes a few minutes)..."
for name in "${!IMAGE[@]}"; do
    copy=127.0.0.1:5077/parley-$name:${TAG[$name]}
    docker tag "${IMAGE[$name]}" "$copy"
    docker push -q "$copy" >/dev/null
    docker rmi "$copy" >/dev/null            # only the extra name
done
install "$@" --wait --timeout 15m
