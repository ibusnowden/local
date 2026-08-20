#!/usr/bin/env bash
# Register every live local model as a provider in pi's /model picker.
#
# Usage: /project/inniang/inference/wire-pi-models.sh [--all] [--set-default ALIAS]
#
#   --all            register every endpoint file, even ones that fail the
#                    health probe (useful while a server is still loading)
#   --set-default A  also make alias A pi's default provider/model
#
# This script spans BOTH serving trees — it is the shared pi entry point, not a
# per-engine script — so it scans current-<alias>-<profile>.env in each:
#   /project/inniang/inference  serve-rpc2.sh      -> Qwen3.8-2.4T, two nodes
#   /project/inniang/vllm       serve-vllm.sh      -> Qwen3.8-27B, one node
#
# Host/port/served-name come from the endpoint file (what is actually running);
# the display metadata (PI_LABEL, PI_CONTEXT_WINDOW, ...) comes from the model
# config, so editing a config does not require restarting the server to re-wire.
#
# Each backend is a separate pi provider because a pi provider has exactly one
# baseUrl, and each server is its own process on its own port. llama.cpp and
# vLLM both host ONE model per process — that is why GLM-5.2 could not simply
# have these models "added" to it.
set -euo pipefail

LLAMACPP_DIR="/project/inniang/inference"
VLLM_DIR="/project/inniang/vllm"
LOG_DIRS=("${LLAMACPP_DIR}/logs" "${VLLM_DIR}/logs")
# Where to look up a model's PI_* display metadata, by alias.
CONFIG_DIRS=("${LLAMACPP_DIR}/models" "${VLLM_DIR}/models")
MODELS_JSON="${PI_MODELS_JSON:-${HOME}/.pi/agent/models.json}"
PYTHON="/project/inniang/.venv/bin/python"

# shellcheck source=local-api-key.sh
source "${LLAMACPP_DIR}/local-api-key.sh"
load_local_api_key

REGISTER_ALL=0
SET_DEFAULT=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --all) REGISTER_ALL=1; shift ;;
        --set-default) SET_DEFAULT="${2:?--set-default needs an alias}"; shift 2 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 1 ;;
    esac
done

shopt -s nullglob
ENV_FILES=()
for log_dir in "${LOG_DIRS[@]}"; do
    ENV_FILES+=("${log_dir}"/current-*-llamacpp.env "${log_dir}"/current-*-vllm.env)
done
shopt -u nullglob

if [ "${#ENV_FILES[@]}" -eq 0 ]; then
    printf 'No endpoint files in %s. Start a server first:\n' "${LOG_DIRS[*]}" >&2
    printf '  sbatch %s/serve-rpc2.sh qwen3.8\n' "${LLAMACPP_DIR}" >&2
    printf '  sbatch %s/serve-vllm.sh qwen3.8-27b\n' "${VLLM_DIR}" >&2
    exit 1
fi

# Build one TSV row per live endpoint, then hand the whole set to python.
ROWS=()
for env_file in "${ENV_FILES[@]}"; do
    base="$(basename "${env_file}")"
    stripped="${base#current-}"
    profile="${stripped##*-}"; profile="${profile%.env}"
    alias="${stripped%-"${profile}".env}"

    # Read each endpoint file in a subshell so its vars cannot leak across loops.
    read -r host port served served_ctx < <(
        # shellcheck source=/dev/null
        source "${env_file}"
        printf '%s %s %s %s\n' \
            "${LLAMACPP_HOST:-${VLLM_HOST:-}}" \
            "${LLAMACPP_PORT:-${VLLM_PORT:-}}" \
            "${LLAMACPP_SERVED_NAME:-${VLLM_SERVED_NAME:-${SERVED_NAME:-${alias}}}}" \
            "${LLAMACPP_CONTEXT_LENGTH:-${VLLM_CONTEXT_LENGTH:-}}"
    )
    if [ -z "${host}" ] || [ -z "${port}" ]; then
        printf 'skip %-18s (no host/port in %s)\n' "${alias}" "${base}" >&2
        continue
    fi
    base_url="http://${host}:${port}/v1"

    # A stale endpoint file outlives its job, so probe before registering:
    # a dead backend in the picker is worse than an absent one.
    if curl -sf --max-time 3 -H "Authorization: Bearer ${LOCAL_API_KEY}" \
        "${base_url}/models" >/dev/null 2>&1; then
        live="live"
    elif [ "${REGISTER_ALL}" -eq 1 ]; then
        live="unverified"
    else
        printf 'skip %-18s (not responding at %s — still loading? use --all)\n' \
            "${alias}" "${base_url}" >&2
        continue
    fi

    # Display metadata from whichever tree owns this alias's model config.
    for cand_dir in "${CONFIG_DIRS[@]}"; do
        [ -f "${cand_dir}/${alias}.sh" ] && config="${cand_dir}/${alias}.sh" && break
    done
    # TSV, not spaces: PI_LABEL contains spaces.
    # Hand the live context down so a config can derive PI_CONTEXT_WINDOW from
    # what is actually serving rather than from its own default. Without this a
    # model launched with CONTEXT_LENGTH overridden at submit time advertises the
    # default window to pi, and the overflow shows up as a mid-stream "length"
    # stop that looks like the model simply stopping talking.
    IFS=$'\t' read -r label ctx maxtok reasoning inputs skip < <(
        [ -n "${served_ctx}" ] && export CONTEXT_LENGTH="${served_ctx}"
        # shellcheck source=/dev/null
        [ -n "${config:-}" ] && source "${config}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${PI_LABEL:-${alias}}" \
            "${PI_CONTEXT_WINDOW:-32768}" \
            "${PI_MAX_TOKENS:-8192}" \
            "${PI_REASONING:-false}" \
            "${PI_INPUT_MODALITIES:-${INPUT_MODALITIES:-text}}" \
            "${WIRE_SKIP:-0}"
    )
    unset config

    # WIRE_SKIP keeps a running backend off the picker without stopping it:
    # the server stays reachable directly, it just is not offered as a model.
    if [ "${skip}" = "1" ]; then
        printf 'skip %-18s (WIRE_SKIP=1 in model config)\n' "${alias}" >&2
        continue
    fi

    printf '%-18s %-11s %s  [%s]\n' "${alias}" "${profile}" "${base_url}" "${live}"
    ROWS+=("${alias}"$'\t'"${profile}"$'\t'"${base_url}"$'\t'"${served}"$'\t'"${label}"$'\t'"${ctx}"$'\t'"${maxtok}"$'\t'"${reasoning}"$'\t'"${inputs}")
done

if [ "${#ROWS[@]}" -eq 0 ]; then
    printf '\nNo live endpoints found. Is a server still loading? Re-run with --all.\n' >&2
    exit 1
fi

mkdir -p "$(dirname "${MODELS_JSON}")"

# The rows go through a temp file, not a pipe: `python - <<'PY'` already uses
# stdin for the script itself, so a piped payload would be swallowed.
ROWS_TSV="$(mktemp)"
trap 'rm -f "${ROWS_TSV}"' EXIT
printf '%s\n' "${ROWS[@]}" > "${ROWS_TSV}"

"${PYTHON}" - "${MODELS_JSON}" "${ROWS_TSV}" <<'PY'
import json, os, sys

path, rows_path = sys.argv[1], sys.argv[2]
try:
    with open(path) as f:
        cfg = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    cfg = {}
providers = cfg.setdefault("providers", {})
api_key = os.environ["LOCAL_API_KEY"]

seen = []
with open(rows_path) as f:
    rows = f.read().splitlines()

for line in rows:
    if not line.strip():
        continue
    alias, profile, base_url, served, label, ctx, maxtok, reasoning, inputs_raw = line.split("\t")
    inputs = [item.strip() for item in inputs_raw.split(",") if item.strip()]
    invalid_inputs = set(inputs) - {"text", "image"}
    if invalid_inputs or "text" not in inputs:
        raise SystemExit(
            f"Invalid input modalities for {alias}: {inputs_raw!r}; expected text or text,image"
        )
    engine = "llama.cpp" if profile == "llamacpp" else "vLLM"
    providers[alias] = {
        "name": f"{label} [{engine}]",
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": api_key,
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
        },
        "models": [
            {
                "id": served,
                "name": label,
                "reasoning": reasoning.strip().lower() == "true",
                "input": inputs,
                "contextWindow": int(ctx),
                "maxTokens": int(maxtok),
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }
        ],
    }
    seen.append(alias)

# Drop endpoints this script used to manage but no longer registers, otherwise
# providers accumulate forever: a backend that was deleted from disk or is now
# WIRE_SKIP=1 would linger in /model and fail on selection. Only entries
# carrying this script's own signature are eligible, so hand-added providers
# and anything pi ships with are left alone.
def script_managed(entry):
    return (isinstance(entry, dict)
            and entry.get("apiKey") in {"local", api_key}
            and entry.get("api") == "openai-completions")

stale = [a for a, e in providers.items() if a not in seen and script_managed(e)]
for alias in stale:
    del providers[alias]

with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
os.chmod(path, 0o600)

print(f"\nWrote {len(seen)} provider(s) into {path}: {', '.join(seen)}")
if stale:
    print(f"Pruned {len(stale)} stale provider(s): {', '.join(sorted(stale))}")
print("In pi: /model  ->  pick any of the above.")
PY

if [ -n "${SET_DEFAULT}" ]; then
    SETTINGS="${PI_SETTINGS_JSON:-${HOME}/.pi/agent/settings.json}"
    "${PYTHON}" - "${SETTINGS}" "${MODELS_JSON}" "${SET_DEFAULT}" <<'PY'
import json, sys
settings_path, models_path, alias = sys.argv[1], sys.argv[2], sys.argv[3]
with open(models_path) as f:
    models = json.load(f)
provider = models.get("providers", {}).get(alias)
if not provider:
    sys.exit(f"Cannot set default: '{alias}' is not a registered provider.")
try:
    with open(settings_path) as f:
        s = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    s = {}
s["defaultProvider"] = alias
s["defaultModel"] = provider["models"][0]["id"]
with open(settings_path, "w") as f:
    json.dump(s, f, indent=2)
print(f"Default provider/model -> {alias}/{provider['models'][0]['id']}")
PY
fi

# The two patch steps below rewrite the SHARED pi-ai install under
# ~/.bun/install/global/node_modules, which every product built on pi runs on --
# pi itself, leanpi, strike, sun. A caller that only wants its own models.json
# written sets PI_WIRE_PATCHES=0 and leaves the shared tree alone.
if [ "${PI_WIRE_PATCHES:-1}" = "0" ]; then
    exit 0
fi

# Re-apply the local "Case 4" overflow patch to pi-ai: llama.cpp ends a
# generation that hits the context wall with stopReason "length" (output > 0),
# which stock pi does not detect as overflow, so it never auto-compacts and
# autonomous loops stall on truncated turns. pi upgrades overwrite the patched
# file, so this is re-applied idempotently on every wiring run.
OVERFLOW_JS="${HOME}/.bun/install/global/node_modules/@earendil-works/pi-ai/dist/utils/overflow.js"
if [ -f "${OVERFLOW_JS}" ]; then
    "${PYTHON}" - "$OVERFLOW_JS" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()
if "Case 4 (LOCAL PATCH" in src:
    print(f"Case-4 overflow patch already present in {path}")
    sys.exit(0)
anchor = "    return false;\n}\n/**\n * Check whether a length stop ended below the caller or model's intended output limit."
patch = """    // Case 4 (LOCAL PATCH, re-apply after pi upgrades — see
    // /project/inniang/inference/wire-pi-models.sh): Length-stop AT the context
    // wall (llama.cpp style). Generation ran until input+cacheRead+output filled
    // the context window, so the turn was truncated by the wall, not by the
    // max-output-tokens cap. A plain max-tokens stop leaves the total well under
    // the window; only treat it as overflow when the total reaches the window.
    if (contextWindow && message.stopReason === "length" && message.usage.output > 0) {
        const total = message.usage.input + message.usage.cacheRead + message.usage.output;
        if (total >= contextWindow * 0.99) {
            return true;
        }
    }
    return false;
}
/**
 * Check whether a length stop ended below the caller or model's intended output limit."""
if anchor not in src:
    print(f"WARNING: overflow.js layout changed; apply the Case-4 patch by hand: {path}")
    sys.exit(0)
open(path, "w").write(src.replace(anchor, patch))
print(f"Applied Case-4 overflow patch to {path}")
PY
else
    printf 'WARNING: %s not found; is pi installed under bun?\n' "${OVERFLOW_JS}" >&2
fi

# Re-apply the local "GLM tool calls inside <think>" patch to pi-ai. GLM-5.2 can
# emit its <tool_call> XML before closing </think>; llama.cpp scopes reasoning as
# until("</think>"), so the whole turn lands in reasoning_content, pi renders raw
# XML as thinking text and runs no tools. Idempotent; re-run after pi upgrades.
"${PYTHON}" /project/inniang/inference/patch-pi-glm-toolcalls.py
