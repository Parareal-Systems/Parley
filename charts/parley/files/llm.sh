#!/bin/bash
# Runs llama.cpp with what this machine can carry. docker-compose.yml mounts this file and the chart
# puts it in a ConfigMap, so both setups run the same. The arguments are llama-server's own.
#
#   DEVICE          gpu (default), or cpu for llama.cpp's CPU build (PARLEY_DEVICE): no layers to place then
#   QUALITY         auto (default), low, mid or high (PARLEY_QUALITY)
#   GPU_RESERVE_GB  GPU memory to leave to this machine's other programs (PARLEY_GPU_RESERVE_GB)
#   LLM_CTX         context window; auto or empty: the tier's
#   LLM_GPU_LAYERS  layers on the GPU, or "all"; auto or empty: as many as fit, worked out at every load
#
# The same names (but DEVICE) in /overrides/overrides.env, which the studio's Settings page writes, win over these;
# llama-server starts again when that file changes.
#
# The tiers are services/voice/server/machine.py's: change both (tests/test_quality.py compares them).
set -euo pipefail
fail() { echo "$1" >&2; exit 1; }
server=${LLAMA_SERVER:-/app/llama-server}
changes=${OVERRIDES_DIR:-/overrides}/overrides.env
every=${OVERRIDES_EVERY:-2}

# start [llama-server's arguments]: in a subshell of its own, so nothing one start sets is left for the next
start() {
    local line
    while IFS= read -r line; do         # plain text: nothing in the file is run
        if [[ $line =~ ^(QUALITY|GPU_RESERVE_GB|LLM_CTX|LLM_GPU_LAYERS)=[\'\"]([A-Za-z0-9.]*)[\'\"]$ ]]; then
            printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
        fi
    done < <(printf '%s\n' "$in_use")

    local device=${DEVICE:-gpu} quality=${QUALITY:-auto} reserve=${GPU_RESERVE_GB:-0} layers=${LLM_GPU_LAYERS:-auto} ctx=${LLM_CTX:-auto}
    quality=${quality,,} layers=${layers,,} ctx=${ctx,,}
    [[ $device =~ ^(gpu|cpu)$ ]] || fail "PARLEY_DEVICE must be gpu or cpu, not '$device'"
    [[ $quality =~ ^(auto|low|mid|high)$ ]] || fail "PARLEY_QUALITY must be auto, low, mid or high, not '$quality'"
    [[ $reserve =~ ^[0-9]{1,3}(\.[0-9]+)?$ ]] || fail "PARLEY_GPU_RESERVE_GB must be a number of gigabytes, not '$reserve'"
    [[ $layers =~ ^(auto|all|[0-9]+)$ ]] || fail "PARLEY_LLM_GPU_LAYERS must be auto, all or a number, not '$layers'"
    [[ $ctx =~ ^(auto|[0-9]+)$ ]] || fail "PARLEY_LLM_CTX must be auto or a number, not '$ctx'"
    reserve=$(awk -v gb="$reserve" 'BEGIN { print int(gb * 1024) }')

    local gpu=0 ram usable tier=$quality tier_ctx speech where
    [ "$device" = cpu ] || gpu=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
    [[ $gpu =~ ^[0-9]+$ ]] || gpu=0
    ram=$(awk '/^MemTotal:/ { print int($2 / 1024) }' "${MEMINFO:-/proc/meminfo}")
    if [ "$tier" = auto ]; then
        usable=$((gpu - reserve))
        if [ "$usable" -lt $((10 * 1024)) ] || [ "$ram" -lt $((12 * 1024)) ]; then tier=low
        elif [ "$usable" -ge $((20 * 1024)) ]; then tier=high
        else tier=mid; fi
    fi
    # speech: what the voice service takes on the card, in MiB: 2.2 GB for one XTTS-v2 with its CUDA
    # context, 1.8 GB for each one more, 0.5 GB to work in (measured)
    case $tier in
        low)  tier_ctx=4096  speech=2800 ;;
        mid)  tier_ctx=8192  speech=2800 ;;
        high) tier_ctx=16384 speech=6400 ;;
    esac
    [ "$ctx" != auto ] || ctx=$tier_ctx
    set -- "$@" -c "$ctx"
    if [ "$device" = cpu ]; then
        where="all of it on the processor"
    elif [ "$layers" = auto ]; then
        # llama.cpp fits the layers to the memory that is free when a model loads, and leaves this much
        set -- "$@" --fit on --fit-target $((speech + reserve))
        where="as many layers on the GPU as fit, leaving $((speech + reserve)) MiB"
    else
        set -- "$@" -ngl "$layers"
        where="$layers layers on the GPU"
    fi
    # llama-server refuses to start when --models-preset names a missing file
    if [ -f "${MODELS:-/models}/presets.ini" ]; then set -- "$@" --models-preset "${MODELS:-/models}/presets.ini"; fi
    echo "Quality: $quality$([ "$tier" = "$quality" ] || echo " -> $tier") ($(((gpu + 512) / 1024)) GB GPU, $(((ram + 512) / 1024)) GB RAM): context $ctx, $where"
    exec "$server" "$@"
}

changed() { grep '^[A-Z]' "$changes" 2>/dev/null || true; }     # its settings, without the comment
child='' stopping=''
stop() { stopping=1; [ -z "$child" ] || kill -TERM "$child" 2>/dev/null || true; }
trap stop TERM INT
while :; do
    in_use=$(changed)
    start "$@" &
    child=$!
    while kill -0 "$child" 2>/dev/null; do
        sleep "$every" & wait $! || true                # a signal ends the wait at once
        if [ -z "$stopping" ] && [ "$(changed)" != "$in_use" ]; then
            echo "Starting llama.cpp again with the changed settings."
            kill -TERM "$child" 2>/dev/null || true
            wait "$child" || true
            continue 2
        fi
    done
    code=0; wait "$child" || code=$?
    [ -z "$stopping" ] || code=0
    exit "$code"                                        # it ended by itself: the container starts it again
done
