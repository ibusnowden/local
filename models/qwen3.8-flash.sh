# Qwen3.8-Flash-Next served as Unsloth 8-bit GGUF (Q8_0) via llama.cpp,
# native build from PR ggml-org#27742 (qwen4exp architecture -- not yet in
# upstream/master, so NOT the prebuilt server-cuda container). Built by
# build-qwen-next.sh into llama.cpp-qwen-next/build.
#
# base_model Qwen/Qwen3.8-Flash-Next. 176.9B total params (125B base + 51B
# n-gram embedding + 4B MTP), 6B active (10 routed + 1 shared expert of 512).
# Native context 262144, extensible to 1,000,000 via RoPE.
#
# Single 8x RTX 6000 Ada node (384 GB VRAM) rather than the 2-node RPC path
# used by qwen3.8.sh: at 188 GB (Q8_0) the model is FULLY VRAM-resident with
# ~196 GB left for KV/compute, so RPC's cross-node round trip would only add
# latency for no capacity benefit -- see qwen3.8.sh's note on RPC leaving
# GPUs ~95% idle waiting on cross-node round trips. One node is both
# sufficient and faster here, and better for agentic (many-short-turn) use.
#
#   sbatch --nodelist=itiger03 /project/inniang/inference/serve-llamacpp.sh qwen3.8-flash
#
# itiger03 chosen because it's the only currently-idle RTX 6000 Ada node as of
# 2026-08-27 (itiger01/02/04/05/06 running other users' jobs; itiger07/08/10/11
# are RTX 5000 Ada, a different/smaller card, not this partition's usual GPU).

QUANT="${QUANT:-Q8_0}"
GGUF_DIR="${QWEN38_FLASH_GGUF_DIR:-/project/inniang/inference/models/Qwen3.8-Flash-Next-GGUF}"
# llama.cpp auto-loads the remaining split parts from the first shard.
MODEL_GGUF="${QWEN38_FLASH_MODEL_GGUF:-${GGUF_DIR}/${QUANT}/Qwen3.8-Flash-Next-${QUANT}-00001-of-00006.gguf}"

SERVED_NAME="qwen3.8-flash"
ALIASES=("qwen3.8-flash")
PORT=8012

# Native (non-container) build required: qwen4exp isn't in the ggml-org
# server-cuda image, only in PR #27742. Unconditional (not ${NATIVE_BIN:-...}):
# serve-llamacpp.sh already assigns NATIVE_BIN a non-empty default (GLM-5.2's
# binary) before sourcing this file, so a conditional-default here would never
# fire -- learned the hard way on job 205195, which loaded GLM's binary
# instead of ours and died on GLM's own dangling-RPATH bug.
NATIVE=1
NATIVE_BIN=/project/inniang/inference/llama.cpp-qwen-next/build/bin/llama-server

# Fully GPU-resident at 188 GB / 384 GB VRAM -- no expert offload to host RAM.
N_GPU_LAYERS="${N_GPU_LAYERS:-999}"
N_CPU_MOE="${N_CPU_MOE:-0}"

# 262144 total, split across slots the same way qwen3.8.sh does -- see that
# file for the derivation. 4 slots here (not 2): agentic workloads run many
# concurrent short tool-call turns rather than one long single-shot prompt,
# and with the model fully VRAM-resident (no RPC stall, no host-RAM expert
# reads) there's headroom to spare across more slots. This is a starting
# point, not a measurement -- revisit after a real load test.
CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
N_PARALLEL="${N_PARALLEL:-4}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
FLASH_ATTN="${FLASH_ATTN:-on}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"

# No speculative decoding configured yet. The arch ships a native 1-layer MTP
# head (4B params) that PR #27742 may expose as its own --spec-type value
# distinct from qwen3.8.sh's ngram-mod, but that can only be confirmed from
# `llama-server --help` on a GPU node -- the login node can't even run
# --help, since the binary dynamic-links libcuda.so.1, which only exists
# where the driver is installed. Check this once the job is up rather than
# assuming none is the right default long-term.
SPEC_TYPE="${SPEC_TYPE:-none}"

# Metadata consumed by ../wire-pi-models.sh and ../wire-kilo-models.sh.
# Tracks the per-slot wall (n_ctx / n_slots = 262144 / 4), not CONTEXT_LENGTH.
PI_LABEL="Qwen3.8-Flash-Next (Q8_0)"
PI_CONTEXT_WINDOW=65536
PI_MAX_TOKENS=16384
PI_REASONING=true
REASONING_PRESERVE=1
