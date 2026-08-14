# Local patches to the nested upstream clones

Everything below llama.cpp unless the section says otherwise; the clones
themselves are gitignored, so these diffs are the only record of the local
modifications.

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

## glm5v-mmproj-vision.patch

Adds `PROJECTOR_TYPE_GLM5V` so llama.cpp can serve GLM-5.2-Vision's mmproj
alongside the existing `glm-dsa` text GGUF. Not upstream. Touches:

- `conversion/__init__.py`     (`Glm5vForConditionalGeneration` -> kimivl)
- `conversion/kimivl.py`       (`Glm5vModel`, projector tensor rename)
- `gguf-py/gguf/constants.py`  (`VisionProjectorType.GLM5V`)
- `tools/mtmd/clip-impl.h`     (enum + name)
- `tools/mtmd/clip.cpp`        (6 fallthroughs onto the kimik25 graph)
- `tools/mtmd/mtmd.cpp`        (GLM's image delimiters)

The encoder is MoonViT-3d from Kimi-K2.6, already implemented as
`clip_graph_kimik25`, so the new type reuses that graph unchanged. The only
behavioural difference is in mtmd.cpp: GLM wraps image embeddings in
`<|begin_of_image|>` / `<|end_of_image|>` (154830/154831), whereas kimik25
emits `<|media_begin|>` / `<|media_end|>`, which are NOT in GLM's vocab.
Reusing kimik25 directly therefore degrades quality silently -- it does not
error.

Apply and rebuild:

    cd llama.cpp && git apply ../patches/glm5v-mmproj-vision.patch
    cmake --build build-cuda --target mtmd

Build `mtmd` ONLY. `llama-server` links libmtmd dynamically so it needs no
relink, and the `llama-server` target currently fails on an unrelated
UI-asset error.

Rebuild the mmproj itself only if the conversion side changes:

    python convert_hf_to_gguf.py --mmproj --outtype f16 \
      --outfile models/GLM-5.2-GGUF/mmproj-GLM-5.2-Vision-f16.gguf \
      models/GLM-5.2-Vision-parts

Note `models/GLM-5.2-Vision-parts/` symlinks the two vision safetensors to
`model-0000{1,2}-of-00002.safetensors`; the loader only discovers files
prefixed `model`.

### Known limitation: no video

`/props` advertises `video: true` because the kimik25 preprocessor supports
it, but this checkpoint ships only a 2D `v.position_embd.weight` and no
temporal embedding, so video input would be silently wrong. Images only.

## glm-reasoning-toolcall-scope.patch

Fixes tool calls being swallowed by the reasoning block. GLM-5.2 sometimes emits
its `<tool_call>` section straight out of the reasoning stream and stops without
ever closing `</think>`. `analyze_reasoning::build_parser` scoped reasoning as
`until("</think>")`, and `until` consumes to end of input when the delimiter never
arrives, so the entire generation -- tool calls included -- was returned as
`reasoning_content` with `finish_reason: stop` and no `tool_calls`. Clients see a
turn that "just stopped": pi rendered the raw XML as italic thinking text, ran no
tools, and the agentic loop silently died. Observed 2026-07-24 (14 dropped calls
in one pi session); see memory `pi_glm_thinking_toolcalls`.

The fix terminates the reasoning scope on the tool-call opener as well as on the
end tag (`until_one_of({"</think>", "<tool_call>"})`) and makes consuming the end
tag optional, since it may legitimately be absent. The marker is resolved from
`analyze_tools::trigger_marker()` and stashed on `parser_build_context` before the
reasoning parser is built. It is only set when tools are actually active, and
JSON-native templates (whose fallback opener is a bare `{`) return "" so prose is
never truncated. Touches:

- `common/chat-auto-parser.h`
- `common/chat-auto-parser-generator.cpp`

Base commit: `ebd048fc5e4b43ec4e0b4abe0b9bf66e1724dad0`

Only `libllama-common.so` needs rebuilding -- the header is internal to `common/`,
so the server's ABI is unchanged:

```bash
ninja -C build-cuda llama-common
```

Regression test (login node, no GPU needed):

```bash
/project/inniang/inference/tests/run-glm-toolcall-parse.sh
```

7 cases / 20 assertions against the live GLM-5.2 template. A/B verified: with the
patch reverted the same harness reports 12 passed / 4 failed (0 tool calls parsed
from the production failure shape); with it applied, 20/20. Cases 3-6 (closed
`</think>`, plain reasoning, unclosed reasoning with no tool call, tools disabled)
pass identically either way, i.e. normal parsing is unchanged.

NOTE: `ninja -C build-cuda llama-server` is broken in this tree for an unrelated
reason -- the embedded web UI step (`scripts/ui-assets.cmake` -> `llama-ui-embed`)
rejects the HF asset bundle as missing `loading.html`, which neither `latest` nor
the pinned version provides. `LLAMA_BUILD_UI=OFF` does not help; it only gates the
npm path, not the HF embed. This is why `bin/llama-server` dates from 2026-07-02
while the libraries are newer. The parser fix does not need it.

## deepseek4v-mmproj-vision.patch

Gives DeepSeek V4 Flash 0731 image input, using the MoonViT-3d bridge that
webbrain-one trained against this exact backbone
(`webbrain-one/DeepSeek-V4-Flash-0731-Vision-NVFP4`). Both the backbone and the
tower were frozen during that training, so the adapter drops onto the Unsloth
UD-Q8_K_XL quant we already serve with **no retraining** -- the same recipe as
GLM-5.2-Vision (`glm5v-mmproj-vision.patch`), which its model card credits.

Base commit: `15586e2` ("mtmd: add chunk save/load function (#26645)")

Two independent pieces:

**1. A `deepseek4v` projector type (routine).** The encoder is MoonViT-3d, which
this tree already implements as `clip_graph_kimik25`, so the clip side is six
fallthrough cases. It gets its own type rather than reusing `kimik25` only
because it must carry the routing palette below, and because DeepSeek wraps
images in *no* delimiters -- `<image>` expands to N copies of an out-of-vocab
placeholder, so `img_beg`/`img_end` stay empty rather than emitting Kimi's
`<|media_begin|>` (not in DeepSeek's vocab).

**2. The hash-routing bridge (the actual work).** DeepSeek V4 sets
`num_hash_layers = 3`, and on those layers `src/models/deepseek4.cpp` picks
experts by a table lookup on the **raw token ID**:

```cpp
selected_experts = ggml_get_rows(ctx0, layer.ffn_gate_tid2eid, res->t_inp_tokens);
```

mtmd submits images as embeddings, and `llm_graph_input_embd::set_input` writes
the `tokens` tensor only when `ubatch->token` is non-null -- so on an image batch
that tensor is allocated and never initialised, and the lookup indexes a
129280-row table with whatever was in the buffer. The placeholder ID (129280) is
itself `== vocab_size`, so it cannot be used either.

The fix mirrors the reference SGLang implementation: the adapter ships a 64-entry
palette of real in-vocab token IDs, cycled by position within the image, and the
batch now carries **both** `embd` and `token` -- embeddings feed the residual
stream, token IDs feed only that routing lookup. `llama_batch_allocr` already
copies the two independently, and `llm_graph_params::allow_reuse` already
distinguishes token-only / embd-only / both, so the only core change is one
selector in `build_inp_embd`, which now prefers embeddings when both are present:

```c
-ggml_build_forward_select(gf, inps.data(), inps.size(), ubatch.token ? 0 : 1);
+ggml_build_forward_select(gf, inps.data(), inps.size(), ubatch.embd  ? 1 : 0);
```

That is behaviour-preserving for every existing model, since none sets both.

Build (both libllama and libmtmd change, so this is not an mtmd-only rebuild):

```bash
./build-ds4.sh
```

Companion pieces outside llama.cpp: `download-ds4-vision.sh` (914 MB of the
176 GB upstream repo, SHA-256 verified), `stage-ds4-vision.py`,
`build-ds4-mmproj.sh`, and `MMPROJ_GGUF` in `models/deepseek-v4-flash.sh`.

NOT SUBMITTED UPSTREAM. `AGENTS.md` in llama.cpp forbids agent-submitted PRs and
AI-written PR descriptions, and asks for an issue first to gauge interest. This
patch is written to be submittable by a human who owns the design; the palette
plumbing in particular is the part a reviewer will want justified, and the
justification is the `deepseek4.cpp` line quoted above.

## dsh-dollar-amounts.patch

Applies to `harness/deepseek-harness/` (the DeepSeek Harness clone), NOT
llama.cpp. Upstream's markdown renderer enables single-dollar text math, so two
currency amounts in one paragraph open and close a KaTeX span over the prose
between them — "revenue was $9.4 billion, up from $7.1 billion" renders "9.4
billion, up from" as math, and "$100-$200" garbles the same way. A lone amount
was always safe, which is why it reads as intermittent. Touches:

- `packages/client/ui-primitives/src/markdown/dollarAmounts.ts` (new)
- `packages/client/ui-primitives/src/markdown/parse.ts`
- `packages/client/ui-primitives/tests/markdown.client.spec.tsx`

Base commit: `47f943859b` ("Merge pull request #2519 from
deepseek-harness/feat/npm-public", tag `0.1.0-rc.5`)

The new module wraps `micromark-extension-math` so a `$` directly followed by a
digit cannot OPEN a text-math span. `$E = mc^2$`, `$$...$$`, `\(...\)`, and
display blocks are untouched; only inline math that STARTS on a digit (`$5x$`)
loses its single-dollar form. `singleDollarTextMath: false` was the obvious
alternative and is worse — it kills inline math outright.

To reproduce the working tree:

```bash
cd harness/deepseek-harness
git checkout 47f943859b
git apply ../../patches/dsh-dollar-amounts.patch
source ../env.sh && pnpm run build   # the browser bundle is prebuilt
```

The live checkout keeps this on a local `itiger-local` branch off `master`, so
a pull is `git checkout master && git pull && git rebase master itiger-local`.
Verify with `./serve.sh node ../verify-fixes.mjs` (daemon stopped first).

NOT SUBMITTED UPSTREAM: it is a deployment preference, and upstream's
`AGENTS.md` requires an Agent Note plus keyless snapshot coverage for a
model-visible behavior change.
