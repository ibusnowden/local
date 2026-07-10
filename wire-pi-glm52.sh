#!/usr/bin/env bash
# Point the `pi` coding agent at the live GLM-5.2 llama.cpp endpoint.
#
# Usage: /project/inniang/inference/wire-pi-glm52.sh [--set-default]
set -euo pipefail

ALIAS="glm-5.2"
SERVED_MODEL="glm-5.2"
MODELS_JSON="${HOME}/.pi/agent/models.json"

ENV_FILE=""
for cand in \
    "/project/inniang/inference/logs/current-${ALIAS}-llamacpp.env" \
    "/project/inniang/inference/logs/current-${SERVED_MODEL}-llamacpp.env"; do
    if [ -f "${cand}" ]; then
        ENV_FILE="${cand}"
        break
    fi
done

if [ -z "${ENV_FILE}" ]; then
    printf 'No llama.cpp endpoint file found. Start it with:\n' >&2
    printf '  sbatch /project/inniang/inference/serve-llamacpp.sh glm-5.2\n' >&2
    exit 1
fi

# shellcheck source=/dev/null
source "${ENV_FILE}"
HOST="${LLAMACPP_HOST:-${VLLM_HOST:?}}"
PORT="${LLAMACPP_PORT:-${VLLM_PORT:?}}"
BASE_URL="http://${HOST}:${PORT}/v1"
SERVED_MODEL="${LLAMACPP_SERVED_NAME:-${SERVED_NAME:-${SERVED_MODEL}}}"

mkdir -p "$(dirname "${MODELS_JSON}")"

/project/inniang/.venv/bin/python - "$MODELS_JSON" "$BASE_URL" "$SERVED_MODEL" <<'PY'
import json, sys
path, base_url, served_model = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with open(path) as f:
        cfg = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    cfg = {}
cfg.setdefault("providers", {})
cfg["providers"]["glm-5.2"] = {
    "name": "GLM-5.2 (llama.cpp 3-bit GGUF)",
    "baseUrl": base_url,
    "api": "openai-completions",
    "apiKey": "local",
    "compat": {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
    },
    "models": [
        {
            "id": served_model,
            "name": "GLM-5.2 (Q3_K_XL)",
            "reasoning": True,
            "input": ["text"],
            # Server per-slot context is CONTEXT_LENGTH=524288 over N_PARALLEL=1.
            # The client window is set BELOW the server wall (524288 - 32768 =
            # 491520) so pi's auto-compaction fires before a request can ever
            # slam into the server's hard limit (which llama.cpp reports as a
            # mid-stream "length" stop, not an error).
            "contextWindow": 491520,
            "maxTokens": 32768,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }
    ],
}
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
print(f"Wrote provider 'glm-5.2' model {served_model} -> {base_url} into {path}")
PY

if [ "${1:-}" = "--set-default" ]; then
    SETTINGS="${HOME}/.pi/agent/settings.json"
    /project/inniang/.venv/bin/python - "$SETTINGS" "$SERVED_MODEL" <<'PY'
import json, sys
path, served_model = sys.argv[1], sys.argv[2]
try:
    with open(path) as f:
        s = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    s = {}
s["defaultProvider"] = "glm-5.2"
s["defaultModel"] = served_model
with open(path, "w") as f:
    json.dump(s, f, indent=2)
print(f"Set default provider/model to glm-5.2/{served_model} in {path}")
PY
fi

# Re-apply the local "Case 4" overflow patch to pi-ai: llama.cpp ends a
# generation that hits the context wall with stopReason "length" (output > 0),
# which stock pi does not detect as overflow, so it never auto-compacts and
# autonomous loops stall on truncated turns. pi upgrades overwrite the patched
# file, so this script re-applies it idempotently.
OVERFLOW_JS="${HOME}/.bun/install/global/node_modules/@earendil-works/pi-ai/dist/utils/overflow.js"
if [ -f "${OVERFLOW_JS}" ]; then
    /project/inniang/.venv/bin/python - "$OVERFLOW_JS" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()
if "Case 4 (LOCAL PATCH" in src:
    print(f"Case-4 overflow patch already present in {path}")
    sys.exit(0)
anchor = "    return false;\n}\n/**\n * Get the overflow patterns for testing purposes."
patch = """    // Case 4 (LOCAL PATCH, re-apply after pi upgrades — see
    // /project/inniang/inference/wire-pi-glm52.sh): Length-stop AT the context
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
 * Get the overflow patterns for testing purposes."""
if anchor not in src:
    print(f"WARNING: overflow.js layout changed; apply the Case-4 patch by hand: {path}")
    sys.exit(0)
open(path, "w").write(src.replace(anchor, patch))
print(f"Applied Case-4 overflow patch to {path}")
PY
else
    printf 'WARNING: %s not found; is pi installed under bun?\n' "${OVERFLOW_JS}" >&2
fi

printf '\nDone. In pi: /model -> GLM-5.2, or run:\n  bun %s --provider glm-5.2 --model %s\n' \
    "/home/inniang/.bun/install/global/node_modules/@earendil-works/pi-coding-agent/dist/cli.js" \
    "${SERVED_MODEL}"
