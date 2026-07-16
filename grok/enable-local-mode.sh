#!/usr/bin/env bash
# Make a bare `grok` talk to our self-hosted models through the LiteLLM router,
# so the in-TUI model picker (/models, alias /model, /mode) lists GLM-5.2 and
# Qwen3.6 and switching between them works within one session.
#
# Usage: /project/inniang/inference/grok/enable-local-mode.sh [--default glm-5.2|qwen3.6-35b-a3b]
#                                                             [--router URL] [--no-bashrc]
#
# grok-dev is single-endpoint: base URL comes only from GROK_BASE_URL, and the
# model picker only lists grok's hardcoded catalog. So local mode has 3 parts:
#   1. a unified base URL — the LiteLLM router on 127.0.0.1:4000 (regen-config.sh
#      + router.sh) that fans model-name -> the right compute node. This is the
#      ONLY way to switch models inside one grok session, because a grok process
#      has a single fixed base URL.
#   2. patch grok's MODELS catalog (dist/grok/models.js) to our two models so the
#      picker lists them. Re-apply after grok upgrades (bun reinstall wipes it) —
#      idempotent, skips if already patched.
#   3. export GROK_BASE_URL/GROK_API_KEY (default: append to ~/.bashrc) so a bare
#      `grok` uses the router.
#
# No overlap with pi/Kilo: those wire providers straight to the compute-node
# endpoints (:8006/:8008) and never use the router; this only sets GROK_* env and
# grok's own node_modules/config. The router on :4000 is shared, additive infra
# (Claude Code / fabric already use it); grok's glm-5.2 mapping is byte-identical.
set -euo pipefail

ROUTER_URL="${GROK_BASE_URL:-http://127.0.0.1:4000/v1}"
DEFAULT_MODEL="glm-5.2"
WRITE_BASHRC=1
PYTHON="${PYTHON:-/project/inniang/.venv/bin/python}"
[ -x "${PYTHON}" ] || PYTHON="$(command -v python3)"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --default) DEFAULT_MODEL="${2:?--default needs a model id}"; shift 2 ;;
        --router) ROUTER_URL="${2:?--router needs a URL}"; shift 2 ;;
        --no-bashrc) WRITE_BASHRC=0; shift ;;
        -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 1 ;;
    esac
done

command -v grok >/dev/null 2>&1 || { printf 'grok not installed (run grok/install-grok-cli.sh)\n' >&2; exit 2; }

# Resolve grok's real package dir from its bin symlink to find models.js.
GROK_BIN="$(command -v grok)"
GROK_REAL="$(readlink -f "${GROK_BIN}")"
PKG_DIR="${GROK_REAL%/dist/*}"
MODELS_JS="${PKG_DIR}/dist/grok/models.js"
if [ ! -f "${MODELS_JS}" ]; then
    printf 'Cannot locate grok models.js (looked at %s)\n' "${MODELS_JS}" >&2
    exit 2
fi

# --- 1. router reachable? (warn, do not hard-fail: it may still be loading) ---
if curl -sf --max-time 4 "${ROUTER_URL}/models" -H "Authorization: Bearer local" >/dev/null 2>&1; then
    printf 'Router OK: %s\n' "${ROUTER_URL}"
else
    printf 'WARNING: router not answering at %s — start it with:\n' "${ROUTER_URL}" >&2
    printf '  cd /project/inniang/inference/router && ./regen-config.sh && ./router.sh &\n' >&2
fi

# --- 2. patch the MODELS catalog to our two local models ---
"${PYTHON}" - "${MODELS_JS}" <<'PY'
import re, sys
path = sys.argv[1]
src = open(path, encoding="utf-8").read()
MARK = "LOCAL PATCH: grok local models"
if MARK in src:
    print(f"catalog already patched: {path}")
    raise SystemExit(0)

# Locate `export const MODELS = [` and bracket-match to its closing `]`.
m = re.search(r"export\s+const\s+MODELS\s*=\s*\[", src)
if not m:
    print(f"WARNING: MODELS array not found; patch grok models.js by hand: {path}")
    raise SystemExit(0)
i = m.end() - 1  # index of the opening [
depth, j = 0, i
while j < len(src):
    if src[j] == "[": depth += 1
    elif src[j] == "]":
        depth -= 1
        if depth == 0: break
    j += 1
# span [m.start(), j] covers `export const MODELS = [ ... ]`
replacement = (
    "// LOCAL PATCH: grok local models (grok/enable-local-mode.sh) — re-applied\n"
    "// after grok upgrades, which overwrite this file. Points the /models (/mode)\n"
    "// picker at our self-hosted backends served via the LiteLLM router.\n"
    "export const MODELS = [\n"
    "    {\n"
    '        id: "glm-5.2",\n'
    '        name: "GLM-5.2 (local, llama.cpp)",\n'
    "        contextWindow: 512_000,\n"
    "        inputPrice: 0,\n"
    "        outputPrice: 0,\n"
    "        reasoning: true,\n"
    '        description: "Self-hosted GLM-5.2 on itiger06 (8x RTX 6000 Ada)",\n'
    "        aliases: [],\n"
    "    },\n"
    "    {\n"
    '        id: "qwen3.6-35b-a3b",\n'
    '        name: "Qwen3.6-35B-A3B (local, vLLM)",\n'
    "        contextWindow: 262_144,\n"
    "        inputPrice: 0,\n"
    "        outputPrice: 0,\n"
    "        reasoning: true,\n"
    '        description: "Self-hosted Qwen3.6-35B-A3B NVFP4 on itiger02",\n'
    "        aliases: [],\n"
    "    },\n"
    "]"
)
open(path, "w", encoding="utf-8").write(src[:m.start()] + replacement + src[j+1:])
print(f"patched MODELS catalog -> glm-5.2, qwen3.6-35b-a3b in {path}")
PY

# --- 3. set default model + point bare grok at the router ---
"${PYTHON}" - "${HOME}/.grok/user-settings.json" "${DEFAULT_MODEL}" <<'PY'
import json, os, sys
path, model = sys.argv[1], sys.argv[2]
try:
    with open(path) as f: cfg = json.load(f)
except (FileNotFoundError, json.JSONDecodeError): cfg = {}
cfg["defaultModel"] = model
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f: json.dump(cfg, f, indent=2)
os.chmod(path, 0o600)
print(f"defaultModel -> {model} in {path}")
PY

if [ "${WRITE_BASHRC}" -eq 1 ]; then
    BASHRC="${HOME}/.bashrc"
    BEGIN="# >>> grok local mode (managed by grok/enable-local-mode.sh) >>>"
    END="# <<< grok local mode <<<"
    if grep -qF "${BEGIN}" "${BASHRC}" 2>/dev/null; then
        # Replace the existing block so a changed router URL is picked up.
        "${PYTHON}" - "${BASHRC}" "${BEGIN}" "${END}" "${ROUTER_URL}" <<'PY'
import sys
path, begin, end, url = sys.argv[1:]
lines = open(path).read().splitlines()
out, skip = [], False
for ln in lines:
    if ln.strip() == begin: skip = True; continue
    if ln.strip() == end: skip = False; continue
    if not skip: out.append(ln)
block = [begin,
         f'export GROK_BASE_URL="{url}"',
         'export GROK_API_KEY="${GROK_API_KEY:-local}"',
         end]
open(path, "w").write("\n".join(out + block) + "\n")
print(f"refreshed grok local-mode block in {path}")
PY
    else
        {
            printf '\n%s\n' "${BEGIN}"
            printf 'export GROK_BASE_URL="%s"\n' "${ROUTER_URL}"
            printf 'export GROK_API_KEY="${GROK_API_KEY:-local}"\n'
            printf '%s\n' "${END}"
        } >> "${BASHRC}"
        printf 'added grok local-mode block to %s\n' "${BASHRC}"
    fi
    printf '\nOpen a new shell (or: source ~/.bashrc), then run:  grok\n'
else
    printf '\nRun grok with the router like:\n'
    printf '  GROK_BASE_URL="%s" GROK_API_KEY=local grok\n' "${ROUTER_URL}"
fi

printf 'Inside grok: /model (or /mode) -> pick GLM-5.2 or Qwen3.6.\n'
printf 'Direct-to-backend (no router) still available via: grok-glm-5.2, grok-qwen3.6-35b-a3b\n'
