#!/usr/bin/env bash
# Build llama.cpp PR ggml-org#27742 (danielhanchen/Unsloth's Qwen3-Next /
# "qwen4exp" support) with CUDA, for serving Qwen3.8-Flash-Next.
#
# The arch (qwen4exp: MoE + MTP + n-gram embedding) is not in upstream
# llama.cpp yet, hence a from-source build of the PR branch rather than the
# ghcr.io/ggml-org/llama.cpp:server-cuda container used for GLM-5.2/DeepSeek.
#
# Run this on the LOGIN node: it has git/g++ and internet, the compute nodes
# have neither. CUDA arch fixed at 89 (RTX 6000 Ada) rather than "native"
# because the login node has no GPU to query. nvcc/toolkit borrowed from
# /project/jspngler/cuda-12.6.3 (world-readable) since the cluster's own
# toolkit at /project/inniang/entropy/.cudaenv was deleted 2026-08-14 -- see
# cuda-runtime-env.sh. If this path also disappears, any complete CUDA 12.x
# toolkit works; set CUDA_ROOT to point at it.
set -euo pipefail

SCRIPT_DIR="/project/inniang/inference"
SRC_DIR="${SCRIPT_DIR}/llama.cpp-qwen-next"
BUILD_DIR="${SRC_DIR}/build"
CUDA_ROOT="${CUDA_ROOT:-/project/jspngler/cuda-12.6.3}"
CMAKE="${CMAKE:-/project/inniang/.venv/bin/cmake}"
JOBS="${JOBS:-$(nproc)}"
PR="${PR:-27742}"

if [ ! -d "${SRC_DIR}" ]; then
    printf '[%s] Cloning ggml-org/llama.cpp...\n' "$(date -Iseconds)"
    git clone https://github.com/ggml-org/llama.cpp.git "${SRC_DIR}"
fi

cd "${SRC_DIR}"
printf '[%s] Fetching PR #%s and checking out qwen-next...\n' "$(date -Iseconds)" "${PR}"
git fetch origin "pull/${PR}/head:qwen-next"
git checkout qwen-next

export CUDA_HOME="${CUDA_ROOT}"
export PATH="${CUDA_ROOT}/bin:${PATH}"

# GGML_CUDA_NCCL=OFF: same reason as build-laguna.sh -- cmake auto-finds the
# conda NCCL (gcc 13 libstdc++), which fails to link against the system gcc
# 11 here. Layer-split inference across GPUs needs no collectives anyway.
printf '[%s] Configuring (cmake)...\n' "$(date -Iseconds)"
"${CMAKE}" -B "${BUILD_DIR}" -S "${SRC_DIR}" \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_NCCL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DCUDAToolkit_ROOT="${CUDA_ROOT}" \
    -DCMAKE_CUDA_COMPILER="${CUDA_ROOT}/bin/nvcc"

printf '[%s] Building llama-server (-j %s)...\n' "$(date -Iseconds)" "${JOBS}"
"${CMAKE}" --build "${BUILD_DIR}" --target llama-server -j "${JOBS}"

printf '\n[%s] Built: %s\n' "$(date -Iseconds)" "${BUILD_DIR}/bin/llama-server"
printf 'Note: --version fails on the login node ("libcuda.so.1: cannot open shared\n'
printf 'object file") -- that comes from the GPU driver, only present on compute nodes.\n'
