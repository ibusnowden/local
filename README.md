# inference — self-hosted LLM serving (llama.cpp + vLLM)

This folder serves the local `/project/inniang` coding stack. As of **2026-08-29
the fleet is two models, both Qwen3.8**:

| Alias | Backend | Port | Weights | Notes |
|-------|---------|------|---------|-------|
| **`qwen3.8-flash`** | llama.cpp, this repo | 8012 | Q8_0 GGUF, 176 GB | Qwen3.8-Flash-Next; the daily driver |
| `qwen3.8-27b` | vLLM, `/project/inniang/vllm` | 8012 | BF16, 52 GB | different host, so no port clash |

Both ports are 8012 — ports are not globally unique here, `host:port` is the key.

Clients (**pi** and **grok**) are wired **directly** to each backend's
`host:port` by `wire-pi-models.sh` / `wire-grok-models.sh`. The LiteLLM router on
`127.0.0.1:4000` exists for consumers that want a stable alias regardless of
which node SLURM picked. Backend served-model names match the aliases.

Everything else this repo can serve has had its weights deleted — see
[Retired models](#retired-models). Their scripts survive as re-download recipes.

## Context is a POOL, not a window

The single most misread number here. `--ctx-size` allocates one KV pool at
startup, then `--parallel` chops it into equal **slots**; a request can never
exceed its own slot, and it cannot borrow from an idle one.

```
--ctx-size 524288  --parallel 2
   ├── slot 0: 262144 tokens
   └── slot 1: 262144 tokens        a 3rd concurrent request queues
```

So the figure a client should advertise is `ctx-size / parallel`, minus an output
reserve — the slot holds prompt *and* completion, and advertising the whole slot
as usable prompt is what produces a mid-stream `"length"` stop that reads like
the model simply going quiet.

The plumbing that keeps this honest:

- `serve-llamacpp.sh` writes `LLAMACPP_CONTEXT_LENGTH` (pool),
  `LLAMACPP_N_PARALLEL` and `LLAMACPP_CTX_PER_SLOT` into the endpoint file.
- `wire-pi-models.sh` prefers `LLAMACPP_CTX_PER_SLOT` and exports it as
  `SERVED_CTX_PER_SLOT` before sourcing the model config.
- A profile derives, never hardcodes:
  `PI_CONTEXT_WINDOW=$(( ${SERVED_CTX_PER_SLOT:-$((CONTEXT_LENGTH / N_PARALLEL))} - PI_MAX_TOKENS ))`

**vLLM profiles must not do this** — vLLM pools KV with continuous batching, so
the full `MAX_MODEL_LEN` is available to a single request.

## Qwen3.8-Flash-Next — the llama.cpp backend, port 8012

176.9B total (125B base + 51B n-gram embedding + 4B MTP), 6B active, 512 experts
with 10 routed + 1 shared per token. Native context 262144. Served as Unsloth
**Q8_0** (176 GB) on one 8× RTX 6000 Ada node.

**It needs the PR ggml-org#27742 build, not the container and not the pinned
`llama.cpp/` tree.** The architecture is `qwen4exp` (confirmed in the GGUF's
`general.architecture`), which exists in no released llama.cpp. `build-qwen-next.sh`
builds it into `llama.cpp-qwen-next/`, and `models/qwen3.8-flash.sh` sets
`NATIVE=1` + `NATIVE_BIN` unconditionally — not `${NATIVE_BIN:-…}`, because
`serve-llamacpp.sh` assigns that variable a default before sourcing the profile,
so a conditional default would never fire. Job 205195 died exactly that way,
loading a different binary and hitting its dangling-RPATH bug.

**vLLM cannot serve this model.** `qwen4exp` is in no vLLM registry (0.19.0 stops
at Qwen2/Qwen3/Qwen3Next/Qwen3_5 — there is no Qwen4 entry of any kind). We hold
only the GGUF; the safetensors would be a ~354 GB BF16 download, which would not
fit one 384 GB node with usable KV anyway. `qwen3.8-27b` is the vLLM one.

### Sizing, measured

One node = 8 × 48 GB = **384 GB VRAM**. With the model resident and
`524288 / 2` slots, itiger03 measured **~20–23 GB used per 49 GB card** — roughly
165 GB of 384. KV is cheap on this architecture and VRAM is not the constraint;
the original `262144 / 4` split was a guess, and the profile said so. Load time
is **~75 s**.

Raise `N_PARALLEL` together with `CONTEXT_LENGTH`, never `CONTEXT_LENGTH` alone:
a slot must not exceed the native 262144 without an explicit RoPE override.

### Known instability

Job 205197 served for ~1.5 days and then died mid-decode:

```
ggml_cuda_kernel_launch: CUDA error: invalid configuration argument
```

That is a kernel bug in the PR#27742 build, not a config fault. Expect to
relaunch. **Check the job is alive before debugging clients** — a dead job and a
stale client host look identical from the client side.

### Launch

```bash
sbatch --nodelist=<node> --job-name=serve-qwen38-flash-llamacpp \
       /project/inniang/inference/serve-llamacpp.sh qwen3.8-flash
```

Both overrides matter: `serve-llamacpp.sh` still hardcodes
`#SBATCH --nodelist=itiger06` and the job name `serve-glm52-llamacpp`, which is
why older flash jobs appear in `squeue` under GLM's name.

Defaults from `models/qwen3.8-flash.sh`, all env-overridable:

```text
N_GPU_LAYERS=999        # fully VRAM-resident, no expert offload
N_CPU_MOE=0
CONTEXT_LENGTH=524288   # POOL
N_PARALLEL=2            # -> 262144 per request
KV_CACHE_TYPE=q8_0
FLASH_ATTN=on
UBATCH_SIZE=512
SPEC_TYPE=none          # the native MTP head is not wired up yet
```

### Picking a node

`sinfo -N -p bigTiger` first. itiger02–06 are the 8× RTX 6000 Ada (48 GB) nodes;
itiger01 is H100 (see [`build-cuda` is Ada-only](#gotchas)); itiger07–11 are
smaller RTX 5000 Ada.

**SLURM caps nodes-per-job on this association.** A multi-node `srun` sits
`PENDING` forever with `AssocMaxNodePerJobLimit` — probe one node at a time.
Read speed from `/project` is worth checking before committing to a node, since
a degraded NIC turns a 176 GB load into hours:

```bash
srun -p bigTiger --nodelist=itiger04 --nodes=1 --ntasks=1 --time=00:03:00 \
  dd if=<a model shard> of=/dev/null bs=1M count=2000 iflag=direct
```

## Layout

- `models/<alias>.sh` — one serving profile per model: GGUF path, `NATIVE`/`.sif`
  selection, port, `N_GPU_LAYERS`, `N_CPU_MOE`, `CONTEXT_LENGTH`, `N_PARALLEL`,
  `KV_CACHE_TYPE`, `SPEC_TYPE`, and the `PI_*` client metadata.
- `serve-llamacpp.sh` — the generic, alias-driven Slurm launcher. Sources the
  profile, runs the native binary or the container, writes the endpoint file,
  auto-resubmits before the wall-time cap.
- `serve-rpc2.sh` — two-node RPC split, only for models too big for one node.
- `logs/current-<alias>-<profile>.env` — **the single source of truth
  downstream.** Written fresh on every launch, including resubmits.
- `build-qwen-next.sh` — login-node CUDA build of the PR#27742 tree.
- `pull-llamacpp.sh` — pulls the prebuilt ggml-org CUDA container (`.sif`), which
  only carries upstream architectures.
- `cuda-runtime-env.sh` — see [Gotchas](#gotchas).
- `router-rs/` — Rust inference gateway (`infer-gw`): zero-copy SSE proxy for OpenAI (`:4000`) + Anthropic (`:8789`) with live `current-*.env` auto-discovery.
- `router/router.sh` — launches `infer-gw` by default (`--legacy-litellm` for the old LiteLLM path). `router/regen-config.sh` is only needed for `--legacy-litellm`.
- `wire-pi-models.sh`, `wire-grok-models.sh` — direct client wiring.
- `pi/`, `grok/` — agent setup and installers, each with its own README.
- `harness/` — the vendored dsh (DeepSeek Harness) web UI deployment.
- `patches/` — local llama.cpp diffs; see `patches/README.md`.
- `tests/` — GLM chat-parser regression tests, runnable on a login node.
- `llama.cpp/` (pinned), `llama.cpp-master/`, `llama.cpp-qwen-next/` (PR#27742).

## One-time setup

```bash
/project/inniang/inference/build-qwen-next.sh           # login node, needs g++ + internet
/project/inniang/inference/download-qwen38-flash-gguf.sh  # login node, ~176 GB
```

`--version` fails on the login node with `libcuda.so.1: cannot open shared object
file` — that library comes from the GPU driver and only exists on compute nodes.
It is not a broken build.

The HF cache defaults to `/project/inniang/inference/.hf-cache`. Compute nodes
have **no internet**, so serve configs need direct snapshot paths.

## Router

`router/router.sh` now runs the Rust **`infer-gw`** gateway (`router-rs/`), which
replaces both LiteLLM and `claude-router.py`:

```bash
/project/inniang/inference/router/router.sh          # OpenAI :4000 + Anthropic :8789
/project/inniang/inference/router/router.sh --legacy-litellm
```

- **Live auto-discovery:** polls `inference/logs/current-*.env` and `vllm/logs/current-*.env`
  every 5 s, respects `WIRE_SKIP=1` in `models/<alias>.sh`, and atomically swaps
  routes when SLURM moves a job to a new node — no `regen-config.sh` or restart required.
- **Per-alias defaults:** `router-rs/gateway.toml` injects `chat_template_kwargs`
  (`reasoning_effort`, `clear_thinking`) only when absent from the caller's request.
- **Zero-copy SSE streaming:** pipes upstream chunks straight through without Python
  JSON re-serialization; client disconnect immediately cancels upstream generation.

## Clients

```bash
/project/inniang/inference/wire-pi-models.sh      # pi   /model picker
/project/inniang/inference/wire-grok-models.sh    # grok /model picker
```

Both discover any backend that has written an endpoint file and answers, across
both serving trees. `WIRE_SKIP=1` in a profile keeps a running backend out of the
pickers without stopping it.

Note the `PI_` prefix on the metadata variables is historical, not pi-specific:
**`wire-grok-models.sh` reads `PI_CONTEXT_WINDOW` too**, so changing that one
value moves both clients together.

- `pi/` — the `/goal` evaluator loop and `web_search`/`web_fetch` extensions,
  installed by `pi/install-pi-setup.sh`. See [`pi/README.md`](pi/README.md).
- `grok/` — xAI's `grok` CLI wired to the local fleet and only the local fleet,
  enforced by `[models] allowed_models`, with xAI's browser/cloud auth replaced
  by a local no-op provider. See [`grok/README.md`](grok/README.md).

## Gotchas

**A direct call with no `chat_template_kwargs` can return empty content.** The
Qwen3.8 chat template resolves `reasoning_effort` to `xhigh` whenever a request
leaves it unset, spending the entire output budget on thinking. The
OpenAI-standard top-level `reasoning_effort` field is a **no-op** — only
`chat_template_kwargs` reaches the template. The router injects `low` via
`extra_body`, which is why router calls answer while direct ones look broken.

**`build-cuda` is Ada-only** (`CMAKE_CUDA_ARCHITECTURES=89`), so those binaries
cannot run on itiger01's H100s (SM90). That tree also cannot be cmake-reconfigured
in place: its cache points nvcc at a deleted path.

**The native builds need `cuda-runtime-env.sh`.** `build-cuda/bin/llama-server`
was linked with an RPATH into `/project/inniang/entropy/.cudaenv`, which was
deleted with that project. The binary is fine; only its library search path
dangles, and there is no other CUDA toolkit on these nodes. The script borrows
`libcudart`/`libcublas`/`libcublasLt` from the CUDA 12.8 pip wheels in the project
venv (`libcuda.so.1` comes from the node's driver). Symptom without it is a bare
`libcudart.so.12: cannot open shared object file` at job start, which reads like a
broken build rather than a missing directory.

**Verify tensor types before downloading a quant.** Unsloth's `UD-Q1_0` for the
2.4T cost a 397 GB download and cannot be loaded by any llama.cpp that exists —
its expert tensors carry ggml type 66 against a `GGML_TYPE_COUNT` of 43. The
symptom, `gguf_init_from_reader: failed to read tensor info` on shard 2, reads
like corruption but is not. Range-read the first few MB of a shard and parse the
tensor-info block; any type > 42 is unloadable.

**"Inference is down" is usually a stale client host** after a job moved nodes,
not a sick server. Regenerate the router config and re-run the wire scripts
before cancelling anything.

## Retired models

Weights deleted; kept here as the re-download recipe.

| Model | Status |
|-------|--------|
| `deepseek-v4-flash` | **Dropped entirely 2026-08-29** — weights *and* every ds4 script (`models/deepseek-v4-flash.sh`, `serve-`/`build-`/`download-`/`test-ds4*`, `eval/ds4-vision`). Recoverable only from git history; unlike the rows below, **no recipe survives in the tree**. |
| `qwen3.8` (2.4T-A95B) | GGUF deleted 2026-08-18. `models/qwen3.8.sh` (carrying `WIRE_SKIP=1`) + `download-qwen38-gguf.sh` + `serve-rpc2.sh` survive. |
| `glm-5.2` | Weights deleted in the 2026-08-14 fleet cut. `download-glm52-gguf.sh`, `test-glm52.sh`, `wire-pi-glm52.sh`, `tests/`, and the GLM patches survive. |
| `laguna-s-2.1` | Weights deleted 2026-07-31. `build-laguna.sh`, `download-laguna-gguf.sh`, `serve-laguna.sh`, `test-laguna.sh` survive. |
| `qwen3.6-35b-a3b`, `lfm2.5-2.6b` | Served from the vLLM tree; see `/project/inniang/vllm`. LFM2.5's weights are still on disk. |
| MiniMax-H3 video | Weights deleted. `minimax-h3/`, `download-minimax-h3.sh`, `serve-comfyui.sh` survive; `comfyui/models/` is empty. |

## Architecture diagram

[`inference.svg`](inference.svg) maps the whole path from Hugging Face to a live
API in a coding agent. It uses CSS custom properties for theming, so **render it
in a browser** — `rsvg-convert` does not support `var()` and produces an all-black
image.
