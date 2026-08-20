#!/usr/bin/env bash
# Usage: sbatch /project/inniang/inference/serve-ds4.sh [deepseek-v4-flash]
#
# Serves DeepSeek V4 Flash 0731 as the Unsloth LOSSLESS GGUF (UD-Q8_K_XL) with
# llama.cpp on one whole 8x RTX 6000 Ada node, at the model's full 1M-token
# context. Exposes an OpenAI-compatible API on PORT and writes an endpoint env
# file that wire-pi-models.sh, wire-kilo-models.sh and the LiteLLM router all
# consume.
#
# Why the 48 GB RTX 6000 Ada and not the 32 GB RTX 5000 Ada: the DSA
# lightning-indexer compute buffer is n_ctx * n_ubatch * 128 bytes and lands
# ENTIRELY on device 0 (measured on job 181109). A 1M context therefore needs
# ~17 GB on one card at n_ubatch=128, which does not fit alongside the model
# share on a 32 GB card -- 256k was the practical ceiling there. The 48 GB
# cards also have 960 GB/s of bandwidth vs 576 GB/s, so decode is ~1.67x.
#
# Separate from serve-llamacpp.sh (which serves GLM-5.2) because the deepseek4
# arch landed upstream in 8c146a8 (2026-06-29), newer than the pinned tree that
# script uses -- so this one runs the llama.cpp-master build.
# GLM-5.2 on itiger06 is entirely untouched by this: itiger02-05 are the other
# RTX 6000 Ada nodes and SLURM picks whichever is free.

#SBATCH --job-name=serve-ds4-llamacpp
#SBATCH --partition=bigTiger
# Deliberately NOT pinned to a node. itiger02-06 are all equivalent 8x RTX 6000
# Ada nodes and --gres below already constrains the choice to them, so letting
# SLURM pick avoids queueing behind another user who happened to take one first
# (which is exactly what cost job 181108 its slot).
# Unlike serve-llamacpp.sh this runs the native build, not the apptainer
# container, so the "unknown userid" NSS problem that forced GLM-5.2 onto
# itiger06 does not apply here and no pin is needed.
# Pin at submit time if you need a specific node:
#   sbatch --nodelist=itiger02 serve-ds4.sh
# To fall back to a 32 GB RTX 5000 Ada node, override BOTH the gres and the
# context (1M does not fit on 32 GB -- see the header):
#   CONTEXT_LENGTH=262144 sbatch --gres=gpu:rtx_5000:8 serve-ds4.sh
#
# PARTIAL NODE. Fewer than 8 GPUs works and is often the difference between
# serving today and queueing behind someone else's 8-GPU job: 161.9 GB over 7
# cards is 21.5 GiB each, which still leaves a 48 GB card room for the indexer
# buffer at UBATCH_SIZE=128. Ask for what is actually free:
#   UBATCH_SIZE=128 sbatch --gres=gpu:rtx_6000:7 --nodelist=itiger03 serve-ds4.sh
# Nothing else needs overriding -- CUDA_VISIBLE_DEVICES comes from SLURM and
# DEVICE_DRAFT is clamped to the visible devices below. But DO check the node's
# free memory first (scontrol show node <n> | grep -E 'RealMemory|AllocMem'):
# --mem below assumes an empty node and a job asking for more than is free sits
# PENDING forever rather than failing.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx_6000:8
#SBATCH --cpus-per-task=48
# 480G (of 515G; ~20G is MemSpecLimit-reserved): the GGUF is ~162 GB and
# --no-mmap reads it fully into RAM before uploading to the GPUs.
# Override on a node another job already holds memory on:
#   sbatch --mem=360G --cpus-per-task=32 ...
#SBATCH --mem=480G
#SBATCH --signal=B:USR1@900
#SBATCH --output=/project/inniang/inference/logs/slurm-serve-ds4-%j.out
#SBATCH --error=/project/inniang/inference/logs/slurm-serve-ds4-%j.err
#SBATCH --export=ALL

set -euo pipefail

SCRIPT_DIR="/project/inniang/inference"
# PROFILE must stay "llamacpp": wire-pi-models.sh and wire-kilo-models.sh
# discover endpoints by globbing current-*-llamacpp.env / current-*-vllm.env.
PROFILE="llamacpp"
ALIAS="${1:-deepseek-v4-flash}"
MODEL_FILE="${SCRIPT_DIR}/models/${ALIAS}.sh"
# llama.cpp-master, NOT the pinned tree: only master has LLM_ARCH_DEEPSEEK4.
NATIVE_BIN="${NATIVE_BIN:-${SCRIPT_DIR}/llama.cpp-master/build-cuda/bin/llama-server}"

if [ ! -f "${MODEL_FILE}" ]; then
    printf 'Unknown model alias: %s (no %s)\n' "${ALIAS}" "${MODEL_FILE}" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "${MODEL_FILE}"

: "${MODEL_GGUF:?config must set MODEL_GGUF}"
: "${SERVED_NAME:?config must set SERVED_NAME}"
: "${PORT:?config must set PORT}"

# There is no container fallback for this model: the prebuilt ggml-org image
# predates deepseek4 and would fail to load the GGUF with an unknown-arch error.
if [ ! -x "${NATIVE_BIN}" ]; then
    printf 'llama.cpp native build not found: %s\n' "${NATIVE_BIN}" >&2
    printf 'Build it on the login node: /project/inniang/inference/build-ds4.sh\n' >&2
    exit 2
fi
if [ ! -f "${MODEL_GGUF}" ]; then
    printf 'GGUF not found: %s\n' "${MODEL_GGUF}" >&2
    printf 'Download it: /project/inniang/inference/download-ds4-gguf.sh\n' >&2
    exit 2
fi
# A draft model is optional, but a configured-and-missing one must be loud: silently
# serving without the draft would look like a successful launch that is simply slow.
if [ -n "${DRAFT_GGUF:-}" ] && [ ! -f "${DRAFT_GGUF}" ]; then
    printf 'Draft GGUF configured but not found: %s\n' "${DRAFT_GGUF}" >&2
    printf 'Download it: hf download %s --include "dspark-*.gguf" --local-dir <models dir>\n' \
        "unsloth/DeepSeek-V4-Flash-0731-GGUF" >&2
    exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf 'Refusing to start: nvidia-smi not available (no GPU on this node).\n' >&2
    exit 2
fi

# The native build's RPATH points into /project/inniang/entropy/.cudaenv, which
# was deleted with that project on 2026-08-14, so llama-server cannot find
# libcudart/libcublas on its own any more. See cuda-runtime-env.sh.
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/cuda-runtime-env.sh"
cuda_runtime_env || exit 2
cuda_runtime_check "${NATIVE_BIN}" || exit 2

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

mkdir -p "${SCRIPT_DIR}/logs"
NODE_NAME="${SLURMD_NODENAME:-$(hostname -s)}"
JOB_ID="${SLURM_JOB_ID:-manual}"
N_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"

# Clamp DEVICE_DRAFT to the devices this allocation actually has. The model
# config names CUDA1-7 because a full node has eight cards, but a partial
# allocation (--gres=gpu:rtx_6000:7) exposes CUDA0-6 and llama.cpp rejects the
# whole launch on the first unknown device -- an immediate, confusing failure
# after a load that may already have taken half an hour. Keeping device 0 out
# is the part that matters and is preserved: the DSA indexer buffer lands there.
if [ -n "${DEVICE_DRAFT:-}" ] && [ "${N_GPUS}" -lt 8 ]; then
    kept=""
    for dev in ${DEVICE_DRAFT//,/ }; do
        idx="${dev#CUDA}"
        if [ "${idx}" -lt "${N_GPUS}" ] 2>/dev/null; then
            kept="${kept:+${kept},}${dev}"
        fi
    done
    if [ "${kept}" != "${DEVICE_DRAFT}" ]; then
        printf '[%s] %d GPUs visible: DEVICE_DRAFT %s -> %s\n' \
            "$(date -Iseconds)" "${N_GPUS}" "${DEVICE_DRAFT}" "${kept:-<unset>}"
    fi
    if [ -z "${kept}" ]; then
        printf 'Refusing to start: DEVICE_DRAFT has no device left after clamping to %d GPUs.\n' \
            "${N_GPUS}" >&2
        printf 'A draft on device 0 competes with the DSA indexer buffer; use SPEC_TYPE=ngram-mod instead.\n' >&2
        exit 2
    fi
    DEVICE_DRAFT="${kept}"
fi
DIRECT_BASE_URL="http://${NODE_NAME}:${PORT}/v1"
LOCAL_BASE_URL="http://127.0.0.1:${PORT}/v1"

write_endpoint_file() {
    local alias="$1"
    local endpoint_file="${SCRIPT_DIR}/logs/current-${alias}-${PROFILE}.env"
    {
        printf 'LLAMACPP_ALIAS=%q\n' "${alias}"
        printf 'LLAMACPP_SERVED_NAME=%q\n' "${SERVED_NAME}"
        printf 'LLAMACPP_JOB_ID=%q\n' "${JOB_ID}"
        printf 'LLAMACPP_PROFILE=%q\n' "${PROFILE}"
        printf 'LLAMACPP_HOST=%q\n' "${NODE_NAME}"
        printf 'LLAMACPP_PORT=%q\n' "${PORT}"
        # The context the server ACTUALLY started with, which is not what the
        # model config defaults to whenever CONTEXT_LENGTH was overridden at
        # submit time (a 32 GB node caps it at 262144). wire-pi-models.sh feeds
        # this back in so a client window can never advertise more than the
        # server will accept.
        printf 'LLAMACPP_CONTEXT_LENGTH=%q\n' "${CONTEXT_LENGTH}"
        printf 'LLAMACPP_GPUS=%q\n' "${N_GPUS}"
        # Generic aliases the LiteLLM router + wire-pi already read.
        printf 'VLLM_HOST=%q\n' "${NODE_NAME}"
        printf 'VLLM_PORT=%q\n' "${PORT}"
        printf 'VLLM_JOB_ID=%q\n' "${JOB_ID}"
        printf 'SERVED_NAME=%q\n' "${SERVED_NAME}"
        printf 'OPENAI_BASE_URL=%q\n' "${DIRECT_BASE_URL}"
        printf 'LOCAL_OPENAI_BASE_URL=%q\n' "${LOCAL_BASE_URL}"
    } > "${endpoint_file}"
}

if declare -p ALIASES >/dev/null 2>&1; then
    for route_alias in "${ALIASES[@]}"; do
        write_endpoint_file "${route_alias}"
    done
else
    write_endpoint_file "${ALIAS}"
fi

printf '[%s] llama.cpp (native %s) serving %s from %s on %s:%s across %s GPUs\n' \
    "$(date -Iseconds)" "${NATIVE_BIN}" "${SERVED_NAME}" "${MODEL_GGUF}" "${NODE_NAME}" "${PORT}" "${N_GPUS}"
printf '[%s] Direct OpenAI base URL: %s\n' "$(date -Iseconds)" "${DIRECT_BASE_URL}"
printf '[%s] ngl=%s n-cpu-moe=%s ctx=%s parallel=%s kv=%s spec=%s\n' \
    "$(date -Iseconds)" "${N_GPU_LAYERS}" "${N_CPU_MOE}" "${CONTEXT_LENGTH}" "${N_PARALLEL}" "${KV_CACHE_TYPE}" "${SPEC_TYPE:-none}"
if [ -n "${DRAFT_GGUF:-}" ]; then
    printf '[%s] draft=%s ngld=%s devices=%s n-max=%s\n' "$(date -Iseconds)" \
        "$(basename "${DRAFT_GGUF}")" "${N_GPU_LAYERS_DRAFT:-all}" \
        "${DEVICE_DRAFT:-default}" "${SPEC_DRAFT_N_MAX:-auto}"
fi

SERVER_ARGS=(
    --model "${MODEL_GGUF}"
    --alias "${SERVED_NAME}"
    --host 0.0.0.0
    --port "${PORT}"
    --n-gpu-layers "${N_GPU_LAYERS}"
    --ctx-size "${CONTEXT_LENGTH}"
    --parallel "${N_PARALLEL}"
    --batch-size "${BATCH_SIZE}"
    --ubatch-size "${UBATCH_SIZE}"
    --flash-attn "${FLASH_ATTN}"
    --cache-type-k "${KV_CACHE_TYPE}"
    --cache-type-v "${KV_CACHE_TYPE}"
    # --jinja runs the GGUF's own chat template, which is what enables tool
    # calling and the thinking/reasoning_effort kwargs on this model.
    --jinja
    --metrics
    --no-mmap
    # -fit off disables the device-memory auto-fit probe, which otherwise hangs
    # the load for ~30 min on a model this size (see inference/README.md).
    --fit off
)
if [ "${N_CPU_MOE:-0}" != "0" ]; then
    SERVER_ARGS+=(--n-cpu-moe "${N_CPU_MOE}")
fi
if [ "${SPEC_TYPE:-none}" != "none" ]; then
    SERVER_ARGS+=(--spec-type "${SPEC_TYPE}")
    case ",${SPEC_TYPE}," in
        *,ngram-mod,*)
            SERVER_ARGS+=(
                --spec-ngram-mod-n-match "${SPEC_NGRAM_MOD_N_MATCH:-24}"
                --spec-ngram-mod-n-min "${SPEC_NGRAM_MOD_N_MIN:-48}"
                --spec-ngram-mod-n-max "${SPEC_NGRAM_MOD_N_MAX:-64}"
            )
            ;;
    esac
fi
# Draft-model speculative decoding (draft-dspark, draft-dflash, draft-simple, ...).
#
# DEVICE_DRAFT exists because of where this model's memory actually goes: the DSA
# lightning-indexer compute buffer lands ENTIRELY on device 0, which at 512k already
# leaves only ~8 GB there while the other seven cards have far more room. Letting the
# draft default onto device 0 is the OOM. Pinning it to CUDA1-7 keeps the big context.
if [ -n "${DRAFT_GGUF:-}" ]; then
    SERVER_ARGS+=(--model-draft "${DRAFT_GGUF}")
    SERVER_ARGS+=(--n-gpu-layers-draft "${N_GPU_LAYERS_DRAFT:-all}")
    if [ -n "${DEVICE_DRAFT:-}" ]; then
        SERVER_ARGS+=(--device-draft "${DEVICE_DRAFT}")
    fi
    if [ -n "${SPEC_DRAFT_N_MAX:-}" ]; then
        SERVER_ARGS+=(--spec-draft-n-max "${SPEC_DRAFT_N_MAX}")
    fi
    if [ -n "${SPEC_DRAFT_CONF_MIN:-}" ]; then
        SERVER_ARGS+=(--spec-draft-conf-min "${SPEC_DRAFT_CONF_MIN}")
    fi
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA=(${EXTRA_ARGS})
    SERVER_ARGS+=("${EXTRA[@]}")
fi

LAUNCH_CMD=("${NATIVE_BIN}" "${SERVER_ARGS[@]}")

# The devs association caps jobs at MaxWall=2-00:00:00, so a single job cannot
# serve indefinitely. SLURM sends USR1 to this shell 900s before the limit
# (--signal=B:USR1@900); we submit a successor job that pends on the same node
# and takes over when this one is killed. RESUBMIT=0 breaks the chain.
# Absolute path required: inside a job this script runs from the SLURM spool dir.
SCRIPT_PATH="/project/inniang/inference/serve-ds4.sh"
# ALIAS must be passed through: inside a job $1 is unset, and a bare resubmit
# would silently fall back to the default alias.
resubmit_successor() {
    printf '[%s] wall-time limit approaching — submitting successor job (%s)\n' "$(date -Iseconds)" "${ALIAS}"
    sbatch "${SCRIPT_PATH}" "${ALIAS}" || printf 'successor submission FAILED\n' >&2
}
if [ "${RESUBMIT:-1}" = "1" ]; then
    trap resubmit_successor USR1
fi

"${LAUNCH_CMD[@]}" &
SERVER_PID=$!
rc=0
while :; do
    if wait "${SERVER_PID}"; then rc=0; else rc=$?; fi
    # wait returns >128 when interrupted by the trapped USR1; loop back to
    # keep waiting on the still-running server. Exit only when it is gone.
    kill -0 "${SERVER_PID}" 2>/dev/null || break
done
exit "${rc}"
