# Local llama.cpp patches

## glm-dsa-draft-mtp.patch

Local port of a `draft-mtp` speculative-decoding path for the GLM-5.2 `glm-dsa`
architecture (DECODER_MTP graph). Not upstream. Touches:

- `src/llama-model.cpp`
- `src/models/deepseek2.cpp`
- `src/models/glm-dsa.cpp`
- `src/models/models.h`

Base commit: `ebd048fc5e4b43ec4e0b4abe0b9bf66e1724dad0`
("opencl: flash attention improvement (#25069)")

To reproduce the working tree:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout ebd048fc5e4b43ec4e0b4abe0b9bf66e1724dad0
git apply ../patches/glm-dsa-draft-mtp.patch
# then build (native sm_89 CUDA -> build-cuda/bin/llama-server):
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda --target llama-server -j
```

Validated CPU+GPU on a tiny synthetic glm-dsa model (`tmp-mtp-test/`);
required for `NATIVE=1 SPEC_TYPE=draft-mtp,ngram-mod` serving.

## dflash-convert-skip-target-dup-tensors.patch

DFlash (block-diffusion draft speculative decoding, upstream since `d1b3425`,
2026-06-28) evaluation for GLM-5.2. A trained GLM-5.2 draft exists:
`UCloud-org/GLM-5.2-FP8-DFlash` (5 qwen3-style layers, hidden 6144, block 16,
reads target hidden states from layers [1,20,38,56,75]).

The patch applies to `conversion/qwen.py` at master (`c749cb0`, checked out in
`llama.cpp-master/`, a worktree of the `llama.cpp/` clone): the UCloud draft
ships bf16 COPIES of the target's `embed_tokens`/`lm_head`, but the `dflash`
GGUF arch has no TOKEN_EMBD/OUTPUT tensors — llama.cpp reuses the TARGET
model's embeddings and output head at runtime (`src/models/dflash.cpp`), so
the converter must drop the duplicates instead of failing.

Converted draft: `models/GLM-5.2-DFlash/GLM-5.2-DFlash-bf16.gguf` (3.65 GB).

```bash
cd llama.cpp-master
python convert_hf_to_gguf.py ../models/GLM-5.2-DFlash \
  --target-model-dir ../models/GLM-5.2-FP8-tokenizer \
  --outtype bf16 --outfile ../models/GLM-5.2-DFlash/GLM-5.2-DFlash-bf16.gguf
```

### Why DFlash is NOT enabled in production

The DFlash draft context inherits the target's `--ctx-size` and the draft is
full-MHA (64 KV heads x 64 dim x 5 layers = 80 KB/token f16):

- at 512k ctx: ~41 GB draft KV (f16) / ~21 GB (q8_0) — does not fit next to the
  512k target KV on 8x48 GB. **DFlash and 512k context are mutually exclusive
  on this node.**
- at 256k ctx: ~10.9 GB (q8_0) + 3.65 GB weights — fits on the two GPUs with
  headroom (GPU0 ~13.6 GB, GPU7 ~8.7 GB free at 256k).

To TEST DFlash at 256k with the master native build (`llama.cpp-master/build-cuda`):

```bash
NATIVE=1 NATIVE_BIN=/project/inniang/inference/llama.cpp-master/build-cuda/bin/llama-server \
CONTEXT_LENGTH=262144 SPEC_TYPE=draft-dflash \
EXTRA_ARGS='-md /project/inniang/inference/models/GLM-5.2-DFlash/GLM-5.2-DFlash-bf16.gguf --spec-draft-n-max 15 -ctkd q8_0 -ctvd q8_0 -devd CUDA0,CUDA7' \
sbatch serve-llamacpp.sh glm-5.2
```

Caveats: master build drops the local glm-dsa `draft-mtp` port (base `ebd048f`);
the draft was trained against the FP8 target, ours is UD-Q3_K_XL (acceptance may
be slightly lower); glm-dsa target hidden-state extraction is untested — verify
with a short prompt + `draft acceptance rate` line in the server log before
keeping it.
