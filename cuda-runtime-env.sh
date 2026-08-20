#!/usr/bin/env bash
# Put the CUDA runtime libraries on LD_LIBRARY_PATH for the native llama.cpp
# builds. Source this from a serve script before launching llama-server.
#
# WHY THIS EXISTS. build-cuda/bin/llama-server was linked with
#
#   RPATH = /project/inniang/entropy/.cudaenv/targets/x86_64-linux/lib
#
# and that tree was DELETED on 2026-08-14 along with the entropy project. The
# binary itself is fine -- only its search path is dangling -- but the failure
# is a bare "libcudart.so.12: cannot open shared object file" the instant the
# job starts, which reads like a broken build rather than a missing directory.
# There is no CUDA toolkit on these nodes otherwise: no /usr/local/cuda, no
# `module` command. Rebuilding is not the cheap fix either, because build-cuda's
# cmake cache also points nvcc at the same deleted path, so it cannot be
# reconfigured in place.
#
# What we borrow instead are the pip CUDA wheels already installed in the
# project venv (CUDA 12.8). Only three libraries are actually missing --
# libcudart, libcublas, libcublasLt -- and libcuda.so.1 comes from the driver on
# the compute node, which is why this all still fails on the login node.
#
# CUDA minor-version compatibility covers a 12.x binary on a 12.8 runtime; if
# that ever stops holding, the real fix is a rebuild against a live toolkit,
# not another path here.
CUDA_WHEEL_ROOT="${CUDA_WHEEL_ROOT:-/project/inniang/.venv/lib/python3.13/site-packages/nvidia}"

cuda_runtime_env() {
    local missing=() d
    for d in cuda_runtime cublas; do
        if [ -d "${CUDA_WHEEL_ROOT}/${d}/lib" ]; then
            LD_LIBRARY_PATH="${CUDA_WHEEL_ROOT}/${d}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        else
            missing+=("${CUDA_WHEEL_ROOT}/${d}/lib")
        fi
    done
    if [ "${#missing[@]}" -gt 0 ]; then
        printf 'CUDA runtime libraries not found: %s\n' "${missing[*]}" >&2
        printf 'Set CUDA_WHEEL_ROOT to a directory holding the nvidia pip wheels.\n' >&2
        return 1
    fi
    export LD_LIBRARY_PATH
}

# Fail before a 30-minute model load rather than after it: check that every
# non-driver library the binary asks for can be found. libcuda.so.1 is left out
# on purpose -- it is the driver, absent on the login node and present on every
# compute node, so requiring it here would make this unusable for a dry run.
#
# This reads DT_NEEDED out of the ELF header and looks each soname up by hand,
# deliberately NOT using ldd. ldd resolves by *executing* the binary under the
# dynamic loader, which maps and relocates every dependency for real -- and
# libcublasLt alone is 751 MB on an NFS mount these nodes share with everything
# else. Measured on job 201254: ldd sat in nfs_wait_bit_killable for minutes
# before the model load had even started. Reading the header touches kilobytes.
cuda_runtime_check() {
    local bin="$1" bindir queue=() seen=" " missing=() cur soname found dir
    if ! command -v readelf >/dev/null 2>&1; then
        printf 'readelf not available; skipping the CUDA library preflight.\n' >&2
        return 0
    fi
    bindir="$(cd "$(dirname "${bin}")" && pwd)"
    queue=("${bin}")

    # Breadth-first over DT_NEEDED. It MUST be transitive: llama-server does not
    # link CUDA at all -- libggml-cuda.so.0 does, and that sits next to the
    # binary and always resolves. A top-level-only scan therefore passes even
    # with LD_LIBRARY_PATH pointing at nothing, which is exactly the bug this
    # check exists to catch.
    while [ "${#queue[@]}" -gt 0 ]; do
        cur="${queue[0]}"; queue=("${queue[@]:1}")
        while read -r soname; do
            [ -n "${soname}" ] || continue
            # The driver library, supplied by the node, not by us.
            [ "${soname}" = "libcuda.so.1" ] && continue
            case "${seen}" in *" ${soname} "*) continue ;; esac
            seen="${seen}${soname} "
            found=""
            for dir in ${LD_LIBRARY_PATH//:/ } "${bindir}" /lib64 /usr/lib64 /lib /usr/lib; do
                if [ -e "${dir}/${soname}" ]; then found="${dir}/${soname}"; break; fi
            done
            if [ -n "${found}" ]; then
                queue+=("${found}")
            else
                missing+=("${soname}")
            fi
        done < <(readelf -d "${cur}" 2>/dev/null \
            | sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p')
    done

    if [ "${#missing[@]}" -gt 0 ]; then
        printf 'Refusing to start: %s cannot resolve %s\n' "${bin}" "${missing[*]}" >&2
        printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH:-<unset>}" >&2
        return 1
    fi
}
