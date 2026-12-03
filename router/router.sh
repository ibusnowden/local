#!/usr/bin/env bash
# Start the local inference gateway (Rust infer-gw by default; --legacy-litellm
# falls back to LiteLLM). Listens on 127.0.0.1:4000 (OpenAI) and 127.0.0.1:8789
# (Anthropic passthrough + local models) with live SLURM .env auto-discovery.
#
# Usage:
#   ./router.sh                          # Rust infer-gw (OpenAI :4000 + Anthropic :8789)
#   ./router.sh --port 4100              # override OpenAI port
#   ./router.sh --unix-socket /tmp/gw.sock --no-anthropic
#   ./router.sh --legacy-litellm         # run the legacy Python LiteLLM proxy
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INFERENCE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUST_DIR="${INFERENCE_DIR}/router-rs"
RUST_BIN="${RUST_DIR}/target/release/infer-gw"
RUST_CONFIG="${INFER_GW_CONFIG:-${RUST_DIR}/gateway.toml}"
LEGACY_CONFIG="${SCRIPT_DIR}/litellm.config.yaml"

PORT="${PORT:-4000}"
HOST="${HOST:-127.0.0.1}"
ANTHROPIC_PORT="${CLAUDE_ROUTER_PORT:-8789}"
UNIX_SOCKET="${INFER_GW_OPENAI_UNIX_SOCKET:-}"
NO_ANTHROPIC=0
LEGACY=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --port) PORT="${2:-}"; shift 2 ;;
        --port=*) PORT="${1#--port=}"; shift ;;
        --host) HOST="${2:-}"; shift 2 ;;
        --host=*) HOST="${1#--host=}"; shift ;;
        --anthropic-port) ANTHROPIC_PORT="${2:-}"; shift 2 ;;
        --unix-socket) UNIX_SOCKET="${2:-}"; shift 2 ;;
        --no-anthropic) NO_ANTHROPIC=1; shift ;;
        --legacy-litellm) LEGACY=1; shift ;;
        -h|--help)
            printf 'Usage: %s [--host HOST] [--port PORT] [--anthropic-port PORT] [--unix-socket PATH] [--no-anthropic] [--legacy-litellm]\n' "$0"
            exit 0
            ;;
        *) printf 'Unknown flag: %s\n' "$1" >&2; exit 2 ;;
    esac
done

if [ "${LEGACY}" -eq 0 ]; then
    if [ ! -x "${RUST_BIN}" ]; then
        printf '[%s] Building Rust gateway (%s)...\n' "$(date -Iseconds)" "${RUST_BIN}"
        cargo build --release --manifest-path "${RUST_DIR}/Cargo.toml"
    fi
    ARGS=(
        --config "${RUST_CONFIG}"
        --openai-bind "${HOST}:${PORT}"
        --anthropic-bind "${HOST}:${ANTHROPIC_PORT}"
    )
    if [ -n "${UNIX_SOCKET}" ]; then
        ARGS+=(--openai-unix-socket "${UNIX_SOCKET}")
    fi
    if [ "${NO_ANTHROPIC}" -eq 1 ]; then
        ARGS+=(--no-anthropic)
    fi
    printf '[%s] Starting Rust infer-gw (OpenAI=%s:%s, config=%s)\n' \
        "$(date -Iseconds)" "${HOST}" "${PORT}" "${RUST_CONFIG}"
    exec "${RUST_BIN}" "${ARGS[@]}"
fi

# Legacy LiteLLM path
# shellcheck source=../local-api-key.sh
source "${INFERENCE_DIR}/local-api-key.sh"
load_local_api_key

export DO_NOT_TRACK=1
export SCARF_NO_ANALYTICS=true

if [ -f "/project/inniang/.venv/bin/activate" ]; then
    # shellcheck source=/dev/null
    source "/project/inniang/.venv/bin/activate"
fi

if ! command -v litellm >/dev/null 2>&1; then
    printf 'litellm proxy not installed. Run: pip install "litellm[proxy]>=1.50"\n' >&2
    exit 2
fi

printf '[%s] Starting legacy LiteLLM proxy on %s:%s (config=%s)\n' "$(date -Iseconds)" "${HOST}" "${PORT}" "${LEGACY_CONFIG}"
exec litellm --config "${LEGACY_CONFIG}" --host "${HOST}" --port "${PORT}"
