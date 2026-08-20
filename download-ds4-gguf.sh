#!/usr/bin/env bash
# Download the DeepSeek-V4-Flash-0731 GGUF (Unsloth) for llama.cpp.
#
# UD-Q8_K_XL is the LOSSLESS quant: ~161.9 GB across 5 split parts. DeepSeek V4
# ships its MoE experts natively at FP4 (config.json "expert_dtype": "fp4") and
# everything else at FP8, so UD-Q8_K_XL is bit-identical to the official
# weights -- the experts stay FP4 in every quant, and Q8 is what preserves the
# attention/dense tensors. UD-Q4_K_XL (~155.1 GB) is NOT lossless: it keeps the
# same FP4 experts but rounds the non-expert tensors down to 4-bit, which is
# why it is only ~7 GB smaller.
#
# UD-Q8_K_XL fits fully on one 8x RTX 5000 Ada node (8 x 32760 MiB = 256 GB
# VRAM) with ~94 GB headroom for KV cache + buffers.
#
# There is NO bf16 build of the main model in this repo, and there could not
# usefully be one: the experts are already FP4 on disk upstream, so a bf16 GGUF
# would be a 3-4x larger upcast of the same values with zero accuracy gain.
# UD-Q8_K_XL IS the bf16-equivalent here. The only bf16 file in the repo is the
# DSpark *draft sidecar* (dspark/...-BF16.gguf, 11.31 GB), which this script
# fetches alongside the Q8_0 one so the two can be A/B'd -- see DRAFT below.
#
# DSPARK. The speculative-decoding sidecar is a separate ~10.9 GB file at the
# repo root, NOT part of the quant folder, so an --include of the quant alone
# silently leaves the 2.1x decode on the table. Both sidecars are pulled by
# default; set DRAFT=none to skip them, DRAFT=q8_0 or DRAFT=bf16 for just one.
#
# Usage: /project/inniang/inference/download-ds4-gguf.sh
#   QUANT=UD-Q4_K_XL ./download-ds4-gguf.sh   # lossy 4-bit alternative (~155 GB)
#   DRAFT=none ./download-ds4-gguf.sh         # main shards only
set -euo pipefail

REPO_ID="${REPO_ID:-unsloth/DeepSeek-V4-Flash-0731-GGUF}"
QUANT="${QUANT:-UD-Q8_K_XL}"
DRAFT="${DRAFT:-both}"      # both | q8_0 | bf16 | none
LOCAL_DIR="${LOCAL_DIR:-/project/inniang/inference/models/DeepSeek-V4-Flash-GGUF}"
HF_HOME="${HF_HOME:-/project/inniang/inference/.hf-cache}"
HF_CLI="${HF_CLI:-}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-8}"

if [ -z "${HF_CLI}" ]; then
    if [ -x /project/inniang/.venv/bin/hf ]; then
        HF_CLI="/project/inniang/.venv/bin/hf"
    elif command -v hf >/dev/null 2>&1; then
        HF_CLI="$(command -v hf)"
    else
        printf 'Hugging Face CLI not found. Install with: python -m pip install -U huggingface_hub\n' >&2
        exit 2
    fi
fi

mkdir -p "${LOCAL_DIR}" "${HF_HOME}"
export HF_HOME

printf '[%s] Downloading %s [%s] to %s\n' "$(date -Iseconds)" "${REPO_ID}" "${QUANT}" "${LOCAL_DIR}"

INCLUDES=(--include "${QUANT}/*")
case "${DRAFT}" in
    both) INCLUDES+=(--include "dspark-*.gguf" --include "dspark/*.gguf") ;;
    q8_0) INCLUDES+=(--include "dspark-*Q8_0.gguf") ;;
    bf16) INCLUDES+=(--include "dspark/*BF16.gguf") ;;
    none) ;;
    *) printf 'Unknown DRAFT=%s (both|q8_0|bf16|none)\n' "${DRAFT}" >&2; exit 2 ;;
esac

"${HF_CLI}" download "${REPO_ID}" \
    "${INCLUDES[@]}" \
    --max-workers "${HF_MAX_WORKERS}" \
    --local-dir "${LOCAL_DIR}"

FIRST_SHARD="$(ls "${LOCAL_DIR}/${QUANT}"/*-00001-of-*.gguf 2>/dev/null | head -n1 || true)"
printf '[%s] Download complete.\n' "$(date -Iseconds)"
if [ -n "${FIRST_SHARD}" ]; then
    printf '[%s] First shard (point serve config MODEL_GGUF here): %s\n' "$(date -Iseconds)" "${FIRST_SHARD}"
else
    printf '[%s] WARNING: no -00001-of- shard found under %s/%s\n' "$(date -Iseconds)" "${LOCAL_DIR}" "${QUANT}" >&2
fi
for d in "${LOCAL_DIR}/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf" \
         "${LOCAL_DIR}/dspark/dspark-DeepSeek-V4-Flash-0731-BF16.gguf"; do
    if [ -f "${d}" ]; then
        printf '[%s] DSpark draft (DRAFT_GGUF): %s\n' "$(date -Iseconds)" "${d}"
    fi
done
