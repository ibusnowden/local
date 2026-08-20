#!/usr/bin/env bash
# Build llama.cpp-master with CUDA for DeepSeek V4 Flash, for serve-ds4.sh.
#
# DeepSeek V4's arch (LLM_ARCH_DEEPSEEK4, "deepseek4") landed upstream in
# commit 8c146a8 "DeepSeek V4 (#24162)" on 2026-06-29. Our pinned llama.cpp
# tree (b9828, the one serving GLM-5.2) predates that and has no deepseek4, so
# DeepSeek V4 gets the llama.cpp-master tree instead. GLM-5.2 keeps its own
# tree and is untouched by this build.
#
# Run this on the LOGIN node: it has g++ and internet, the compute nodes have
# neither. nvcc comes from the conda toolchain. CUDA arch 89 covers both the
# RTX 6000 Ada and the RTX 5000 Ada (both compute capability 8.9).
set -euo pipefail

SCRIPT_DIR="/project/inniang/inference"
SRC_DIR="${SRC_DIR:-${SCRIPT_DIR}/llama.cpp-master}"
BUILD_DIR="${BUILD_DIR:-${SRC_DIR}/build-cuda}"
CUDA_ROOT="${CUDA_ROOT:-/project/inniang/entropy/.cudaenv}"
CMAKE="${CMAKE:-/project/inniang/.venv/bin/cmake}"
JOBS="${JOBS:-$(nproc)}"

if [ ! -d "${SRC_DIR}" ]; then
    printf 'Source tree not found: %s\n' "${SRC_DIR}" >&2
    exit 2
fi

if ! grep -q "LLM_ARCH_DEEPSEEK4" "${SRC_DIR}/src/llama-arch.h"; then
    printf 'Tree at %s has no LLM_ARCH_DEEPSEEK4 -- it predates upstream 8c146a8.\n' "${SRC_DIR}" >&2
    printf 'Update it (git pull) before building for DeepSeek V4.\n' >&2
    exit 3
fi

export CUDA_HOME="${CUDA_ROOT}"
export PATH="${CUDA_ROOT}/bin:${PATH}"

# LLAMA_CURL=OFF matches the existing cache for this tree: the compute nodes
# have no internet, so the server never fetches a model over HTTP anyway, and
# leaving curl out drops a link-time dependency.
#
# GGML_CUDA_NCCL=OFF for the same reason as build-laguna.sh: cmake auto-finds
# the conda NCCL, which is built against the conda gcc 13 libstdc++ and fails
# to link against the system gcc 11 (undefined __cxa_call_terminate@CXXABI_1.3.15
# and std::condition_variable::wait@GLIBCXX_3.4.30). This tree's stale cache had
# NCCL=ON, which is exactly why it had libs but no llama-server binary -- the
# compile succeeded and only the final link failed. llama.cpp splits this model
# across GPUs by layer, which needs no collectives, so NCCL buys nothing here.
"${CMAKE}" -B "${BUILD_DIR}" -S "${SRC_DIR}" \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_NCCL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DCUDAToolkit_ROOT="${CUDA_ROOT}" \
    -DCMAKE_CUDA_COMPILER="${CUDA_ROOT}/bin/nvcc"

"${CMAKE}" --build "${BUILD_DIR}" --target llama-server llama-cli -j "${JOBS}"

printf '\nBuilt: %s\n' "${BUILD_DIR}/bin/llama-server"
printf '(--version fails on the login node with "libcuda.so.1: cannot open shared\n'
printf 'object file" -- that library ships with the GPU driver, so it only exists\n'
printf 'on the compute nodes. Not a build problem.)\n'
