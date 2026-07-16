#!/usr/bin/env bash
# Regenerate litellm.config.yaml from logs/current-<alias>-<profile>.env files.
# Each env file records the live job's host + port for a model, so the router
# config tracks whichever compute node SLURM landed each model on. Removes the
# need for SSH tunnels when the login node has direct network access to the
# compute nodes (which is the normal case here).
#
# Supports the llama.cpp GLM-5.2 GGUF profile. Env files expose VLLM_HOST /
# VLLM_PORT aliases so older router consumers do not need special handling.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INFERENCE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Endpoint files live in two serving trees (llama.cpp here, vLLM under /vllm),
# so scan both — same as the pi/kilo/grok wiring scripts.
LOGS_DIRS=("${INFERENCE_DIR}/logs" "/project/inniang/vllm/logs")
OUT="${SCRIPT_DIR}/litellm.config.yaml"

# Models to route. Add an alias here and give it a models/<alias>.sh + a
# current-<alias>-<profile>.env in either serving tree to make it routable.
MODELS=(glm-5.2 qwen3.6-35b-a3b)
# Model name grok-dev uses internally for session titles / recaps
# (DEFAULT_TITLE_MODEL / DEFAULT_RECAP_MODEL in grok's client.js). Aliased to
# this backend so those helper calls resolve instead of 404-ing at the router.
TITLE_ALIAS_MODEL="grok-4.20-non-reasoning"
TITLE_ALIAS_TARGET="qwen3.6-35b-a3b"

tmp="$(mktemp)"
trap 'rm -f "${tmp}"' EXIT

# Read a variable from an endpoint env file.
envval() {
  local envf="$1" key="$2"
  awk -F= -v k="${key}" '$1==k{print $2; exit}' "${envf}" | tr -d "\"'"
}

{
  printf 'model_list:\n'
  for alias in "${MODELS[@]}"; do
    envf=""
    cands=()
    for ld in "${LOGS_DIRS[@]}"; do
      cands+=( \
        "${ld}/current-${alias}-llamacpp.env" \
        "${ld}/current-${alias}-vllm.env" \
        "${ld}/current-${alias}-ktransformers.env")
    done
    for cand in "${cands[@]}"; do
      [ -f "${cand}" ] || continue
      jobid="$(envval "${cand}" LLAMACPP_JOB_ID)"
      [ -n "${jobid}" ] || jobid="$(envval "${cand}" KTRANSFORMERS_JOB_ID)"
      [ -n "${jobid}" ] || jobid="$(envval "${cand}" VLLM_JOB_ID)"
      [ -n "${jobid}" ] || continue
      state="$(squeue -h -j "${jobid}" -o '%T' 2>/dev/null | head -n1 || true)"
      if [ "${state}" = "RUNNING" ]; then envf="${cand}"; break; fi
    done
    if [ -z "${envf}" ]; then
      printf '  # %s — no RUNNING job found, skipped\n' "${alias}" >&2
      continue
    fi
    host="$(envval "${envf}" VLLM_HOST)"
    [ -n "${host}" ] || host="$(envval "${envf}" KTRANSFORMERS_HOST)"
    port="$(envval "${envf}" VLLM_PORT)"
    [ -n "${port}" ] || port="$(envval "${envf}" KTRANSFORMERS_PORT)"
    served="$(envval "${envf}" LLAMACPP_SERVED_NAME)"
    [ -n "${served}" ] || served="$(envval "${envf}" KTRANSFORMERS_SERVED_NAME)"
    [ -n "${served}" ] || served="$(envval "${envf}" SERVED_NAME)"
    [ -n "${served}" ] || served="${alias}"
    printf '  - model_name: %s\n' "${alias}"
    printf '    litellm_params:\n'
    printf '      model: openai/%s\n' "${served}"
    printf '      api_base: http://%s:%s/v1\n' "${host}" "${port}"
    printf '      api_key: local\n'
    # Remember where the title-alias target resolved, to emit it below.
    if [ "${alias}" = "${TITLE_ALIAS_TARGET}" ]; then
      TA_SERVED="${served}"; TA_HOST="${host}"; TA_PORT="${port}"
    fi
  done
  # grok-dev's internal title/recap model, aliased onto a live backend so those
  # helper requests do not 404 at the router.
  if [ -n "${TA_HOST:-}" ]; then
    printf '  - model_name: %s\n' "${TITLE_ALIAS_MODEL}"
    printf '    litellm_params:\n'
    printf '      model: openai/%s\n' "${TA_SERVED}"
    printf '      api_base: http://%s:%s/v1\n' "${TA_HOST}" "${TA_PORT}"
    printf '      api_key: local\n'
  fi
  printf '\n'
  printf 'general_settings:\n'
  printf '  master_key: local\n\n'
  printf 'litellm_settings:\n'
  printf '  drop_params: true\n'
  printf '  request_timeout: 600\n'
} > "${tmp}"

mv "${tmp}" "${OUT}"
trap - EXIT
printf 'wrote %s\n' "${OUT}"
