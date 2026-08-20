# DeepSeek V4 Flash 0731 served as the Unsloth LOSSLESS GGUF (UD-Q8_K_XL)
# via llama.cpp. Consumed by serve-ds4.sh.
#
# Why UD-Q8_K_XL and not UD-Q4_K_XL: DeepSeek V4 ships its MoE experts natively
# at FP4 (config.json "expert_dtype": "fp4") and everything else at FP8. The
# experts therefore stay bit-exact FP4 in *every* Unsloth quant -- the only
# thing a quant level changes is the attention/dense tensors. UD-Q8_K_XL keeps
# those at 8-bit and is what Unsloth documents as "fully lossless" / bit-identical
# (zero KL-divergence, 100% top-token agreement). UD-Q4_K_XL rounds them down,
# which is why it is only ~7 GB smaller (155.1 vs 161.9 GB) and is NOT lossless.
#
# Fits one 8x RTX 5000 Ada node. Measured free VRAM is 31895 MiB/GPU (the
# nominal 32760 MiB less driver/ECC overhead) = 249.2 GiB usable, vs a
# 150.8 GiB model -- leaving ~98 GiB for KV cache + compute buffers.

QUANT="${QUANT:-UD-Q8_K_XL}"
GGUF_DIR="${DS4_GGUF_DIR:-/project/inniang/inference/models/DeepSeek-V4-Flash-GGUF}"
# llama.cpp auto-loads the remaining split parts from the first shard.
MODEL_GGUF="${DS4_MODEL_GGUF:-${GGUF_DIR}/${QUANT}/DeepSeek-V4-Flash-0731-${QUANT}-00001-of-00005.gguf}"

# VISION. Upstream DeepSeek V4 Flash is text-only, but webbrain-one trained a
# MoonViT-3d bridge against this exact 0731 backbone with both the backbone and
# the tower frozen -- so the adapter drops onto the quant above with no
# retraining, the same way GLM-5.2-Vision does (see models/glm-5.2.sh). Build
# with ./download-ds4-vision.sh && ./build-ds4-mmproj.sh; only ~914 MB of the
# 176 GB upstream repo is new.
#
# OFF BY DEFAULT, and it should stay off on this backbone.
#
# The adapter does not fit 0731. Its projector is byte-identical (sha256
# 7024d9d5...) to the one webbrain-one published for the PRE-0731 checkpoint, and
# the routing palette ships as `deepseek-v4-flash-60d8d707-palette64.json` --
# 60d8d707 being the sha of deepseek-ai/DeepSeek-V4-Flash (2026-06-22), not
# 0731's 7872f01b. A frozen-backbone projector lands in one model's embedding
# space and the palette is tied to one model's token->expert table, so neither
# transfers. webbrain-one's own manifest records
# "gpu_validated_for_this_0731_package": false.
#
# Measured on 0731: solid red/green/blue images each return an immediate EOS, and
# a red circle + blue square + "HELLO 42" is described as "a yellow sun, a blue
# sky, a green tree ... a red heart shape". The GGUF conversion itself is exact
# (eval/ds4-vision/verify_conversion.py: 335/335 tensors, worst relative error
# 3.05e-07), so this is provenance, not plumbing.
#
# Enabling it also costs the 2.13x DSpark decode, because the DFlash draft skips
# batches carrying embeddings and its KV cache desynchronises -- see SPEC_TYPE.
#
# To experiment anyway:
#   MMPROJ_GGUF=${GGUF_DIR}/mmproj-DeepSeek-V4-Flash-0731-Vision-f16.gguf \
#       sbatch serve-ds4.sh
MMPROJ_GGUF="${MMPROJ_GGUF-}"

# The deepseek4 arch landed upstream in 8c146a8 (2026-06-29), which is newer
# than both our pinned llama.cpp tree (b9828, serving GLM-5.2) and the prebuilt
# ggml-org container. So this model is native-build-only, off llama.cpp-master.
# Set here rather than in the environment so the USR1 resubmit chain cannot
# silently fall back to the container and fail to recognise the arch.
NATIVE="${NATIVE:-1}"

SERVED_NAME="deepseek-v4-flash"
ALIASES=("deepseek-v4-flash")
# 8006 GLM-5.2, 8007 Laguna S 2.1, 8008 Qwen3.6-NVFP4 -> 8009 here.
PORT=8009

# Everything on GPU: the model is 150.8 GiB of 255.9 GiB, so no expert layers
# need to spill to host RAM. Raise N_CPU_MOE above 0 only if a load OOMs.
N_GPU_LAYERS="${N_GPU_LAYERS:-999}"
N_CPU_MOE="${N_CPU_MOE:-0}"

# 512k context. The model's native maximum is 1M (GGUF
# deepseek4.context_length = 1048576, YaRN factor 16 over a 65536 base, read
# from GGUF metadata, so no manual RoPE override is needed either way) and 1M
# does run on this hardware -- it was live and measured on job 181121. 512k is
# the deliberate default because the memory it frees buys back prefill:
# see the UBATCH_SIZE note below. Set CONTEXT_LENGTH=1048576 UBATCH_SIZE=128
# to go back to the full window.
#
# Requires the 48 GB RTX 6000 Ada node that serve-ds4.sh requests; see below.
#
# The binding constraint is the compute buffer, NOT the KV cache. The KV is
# cheap: V4 compresses it per layer (deepseek4.attention.compress_ratios), so
# against a key+value length of 512+512 at head_count_kv=1 it averages a few
# KB/token.
#
# What limits context is the DSA lightning-indexer scratch, measured on job
# 181109 which OOMed asking for 69167 MiB on device 0 at n_ctx=1048576 /
# n_ubatch=512 -- exactly
#
#     compute buffer = n_ctx * n_ubatch * 128 bytes
#
# (128 = deepseek4.attention.indexer.key_length). Two things matter about it:
# it scales with the FULL context rather than the batch, so a big n_ctx costs
# that memory up front on an empty conversation; and it lands ENTIRELY on
# device 0, so device 0 is the card to budget, not the average.
#
# Device 0 budget at 512k on a 48 GB card (48482 MiB free, measured):
#     model share   161.87/8      = 20.2 GB  (a bit more here: output head)
#     compute       512k*256*128  = 17.2 GB
#     KV share                    ~  4   GB
#                                 = ~42 GB of 50.8 GB, ~8 GB margin.
#
# That compute figure is deliberately identical to the 1M/ubatch-128 config
# that ran as job 181121 and was measured at 39.9 GiB used on device 0 of 48 --
# so this footprint is already verified on real hardware, not just predicted.
#
# The 32 GB RTX 5000 Ada nodes cannot hold this: a 17.2 GB buffer plus a
# 20.2 GB model share already exceeds the card. 262144 at ubatch 128 (4.3 GB)
# is the practical ceiling there.
CONTEXT_LENGTH="${CONTEXT_LENGTH:-524288}"
# 1 slot so a single request gets the FULL 1M per-slot window (per-slot context
# = CONTEXT_LENGTH / N_PARALLEL). ctx-size is the *total* KV budget, so this is
# VRAM-neutral vs 2 slots; it just stops partitioning 1M into 2x 512k.
N_PARALLEL="${N_PARALLEL:-1}"
# f16 rather than GLM-5.2's q8_0: V4's compressed KV is small enough that full
# precision costs ~17 GB at 1M, which we have, and it keeps the quantized-KV
# Hadamard-rotation path out of the DSA lightning indexer entirely.
KV_CACHE_TYPE="${KV_CACHE_TYPE:-f16}"
FLASH_ATTN="${FLASH_ATTN:-on}"
# UBATCH_SIZE is the term that multiplies n_ctx in the indexer scratch formula
# above, so it is a VRAM knob here, not just a throughput knob -- the two trade
# off directly at a fixed budget. THIS IS THE REASON FOR 512k OVER 1M: halving
# the context halves the buffer, and spending the freed 8.6 GB on ubatch
# (128 -> 256) doubles the prefill batch for the same VRAM.
#
# Prefill is what you actually feel on long agentic turns; measured 432 tok/s
# at 1M/ubatch-128, and prefill scales with ubatch. Decode does NOT depend on
# either knob in any way we could detect -- measured floor was 20.6 tok/s on an
# empty context and 19.1 at 11k, i.e. only ~7% for 11k of real context.
#
# If you need the full window back, drop ubatch in step:
#   CONTEXT_LENGTH=1048576 UBATCH_SIZE=128 sbatch serve-ds4.sh
# BATCH_SIZE only needs to be a multiple of UBATCH_SIZE.
BATCH_SIZE="${BATCH_SIZE:-512}"
UBATCH_SIZE="${UBATCH_SIZE:-256}"

# Speculative decoding (draftless). ngram-mod self-speculates from a shared
# n-gram hash pool -- no draft model, no extra VRAM. Decode here is
# expert-read-bandwidth-bound (only ~10B of 284B params are active per token,
# and the experts are FP4), so batch-verifying a long draft is nearly free.
# MoEs want long drafts, hence n-min 48 / n-max 64. Set SPEC_TYPE=none to
# disable.
#
# NOTE: --spec-type draft-mtp is NOT an option here even though the upstream
# model sets num_nextn_predict_layers=1 and llama.cpp-master supports the flag.
# Checked the GGUF directly: it carries blk.0-42 (all 43 real layers) and zero
# nextn/eh_proj/shared_head tensors, i.e. Unsloth stripped the MTP head during
# conversion. That rules out MTP -- but NOT DSpark, see below.
#
# DSPARK (default since 2026-08-06). Unsloth publishes a separate ~10.9 GB draft
# sidecar in the same repo, `dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf`. Its GGUF
# metadata reads general.architecture=dflash with 81 tensors and no nextn
# tensors at all, so it rides llama.cpp's DFlash draft path rather than the MTP
# head Unsloth stripped -- which is exactly why "no MTP" above does not block
# it. Support landed upstream in 596a579 "DeepseekV4 MTP + DSpark" (#25784,
# 2026-08-02), newer than our old pin c749cb0; llama.cpp-master was moved to
# 15586e2 and rebuilt for this.
#
# The main 151 GiB UD-Q8_K_XL shards are UNCHANGED. DSpark is a speculative
# decoder bolted alongside them, not a re-quantisation -- there was never
# anything to re-download.
#
# Set SPEC_TYPE=ngram-mod to fall back to the draftless path, or SPEC_TYPE=none
# to disable speculation entirely.
# VISION FORCES ngram-mod. DSpark and multimodal input are mutually exclusive in
# llama.cpp, and the failure is a 500 on the first image request, not a warning:
#
#   init: the tokens of sequence 0 in the input batch have inconsistent sequence
#   positions: ... last position in the KV cache is X = 1 ... starting position
#   of Y = 282 ... required that Y = X + 1
#   process: llama_decode(ctx_dft) failed rc=-1
#   srv decode: failed to process speculative batch
#
# Why: common_speculative_impl_draft_dflash::process() bails on any batch with
# embeddings (`batch_in.token == nullptr || batch_in.embd != nullptr`), so the
# 280 image positions never enter the DRAFT context's KV cache while they do
# enter the target's. The next text batch then starts at a position the draft
# has never seen and llama_decode rejects it. common_speculative_impl_draft_mtp
# carries the same guard under a literal "TODO: how to make it work with vision
# tokens?", so this is a known upstream gap, not something our patch introduced.
#
# ngram-mod is draftless -- its process() is a no-op and it keeps no second KV
# cache -- so there is nothing to desynchronise. The cost is real: DSpark
# measured 2.13x decode (43.5 vs 20.5 tok/s, job 182661). Serve text-only with
# MMPROJ_GGUF= to get it back.
if [ -n "${MMPROJ_GGUF:-}" ]; then
    SPEC_TYPE="${SPEC_TYPE:-ngram-mod}"
else
    SPEC_TYPE="${SPEC_TYPE:-draft-dspark}"
fi
# Do not even load the 10.9 GB sidecar under vision -- ngram-mod cannot use it,
# and it would cost VRAM and ~30 s of load for nothing.
#
# Two sidecars exist in the repo and download-ds4-gguf.sh fetches both:
# the Q8_0 at the repo root (10.90 GB) and a BF16 under dspark/ (11.31 GB).
# Q8_0 is the default because it is the one the 2.13x figure was measured on.
# BF16 is only 0.4 GB larger and a more faithful draft, so it may raise the
# acceptance rate -- but the draft is spread over CUDA1-7, and on a 32 GB
# rtx_5000 node the extra ~60 MB/card is not free. Switch with DRAFT_QUANT=bf16
# and compare acceptance in the server log ("n_drafted"/"n_accept") rather than
# trusting either number; see the warm-pool warning in the ngram-mod notes.
DRAFT_QUANT="${DRAFT_QUANT:-q8_0}"
case "${DRAFT_QUANT}" in
    q8_0) DRAFT_DEFAULT="${GGUF_DIR}/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf" ;;
    bf16) DRAFT_DEFAULT="${GGUF_DIR}/dspark/dspark-DeepSeek-V4-Flash-0731-BF16.gguf" ;;
    *) printf 'Unknown DRAFT_QUANT=%s (q8_0|bf16)\n' "${DRAFT_QUANT}" >&2; exit 2 ;;
esac
if [ -n "${MMPROJ_GGUF:-}" ]; then
    DRAFT_GGUF="${DRAFT_GGUF-}"
else
    DRAFT_GGUF="${DRAFT_GGUF:-${DRAFT_DEFAULT}}"
fi
N_GPU_LAYERS_DRAFT="${N_GPU_LAYERS_DRAFT:-all}"
# Keep the draft OFF device 0. The DSA indexer compute buffer lands entirely on
# device 0 and at 512k already leaves only ~8 GB of headroom there, while the
# other seven cards carry just their ~20.2 GB model share. A 10.2 GiB draft
# defaulting onto device 0 is an OOM; spread over CUDA1-7 it is ~1.5 GB each and
# the full 512k context survives untouched.
DEVICE_DRAFT="${DEVICE_DRAFT:-CUDA1,CUDA2,CUDA3,CUDA4,CUDA5,CUDA6,CUDA7}"
# The sidecar's trained block_size is 5 (read off the load log:
# "requested draft size (n_max=16) exceeds the trained block size 5 -- clamping
# to 5"). llama.cpp clamps anything larger, so a high value is harmless, but
# setting the real number keeps that warning out of every launch.
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-5}"
# ngram-mod knobs, still used when SPEC_TYPE is set back to ngram-mod.
SPEC_NGRAM_MOD_N_MATCH="${SPEC_NGRAM_MOD_N_MATCH:-24}"
SPEC_NGRAM_MOD_N_MIN="${SPEC_NGRAM_MOD_N_MIN:-48}"
SPEC_NGRAM_MOD_N_MAX="${SPEC_NGRAM_MOD_N_MAX:-64}"

# Unsloth's documented sampling for V4 Flash: temp 1.0, top-p 1.0, min-p 0.0.
# top-p 0.95 is their agentic-scenario recommendation; these are server-side
# defaults and any client may override them per request.
#
# --reasoning on forces thinking mode (the template also honours
# reasoning_effort; "high" is the model default, "max" wants >=384k context,
# which the 1M window above covers). Clients can override per request with
# chat_template_kwargs.
EXTRA_ARGS="${EXTRA_ARGS:---temp 1.0 --top-p 1.0 --min-p 0.0 --reasoning on}"
if [ -n "${MMPROJ_GGUF:-}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --mmproj ${MMPROJ_GGUF}"
fi

# Metadata consumed by ../wire-pi-models.sh and ../wire-kilo-models.sh.
# PI_CONTEXT_WINDOW sits below the server's CONTEXT_LENGTH wall
# (524288 - 32768) so clients auto-compact before hitting the hard limit,
# which llama.cpp reports as a mid-stream "length" stop rather than an error.
# Keep this in step with CONTEXT_LENGTH above if you change it.
# V4 Flash ships no vision projector upstream; MMPROJ_GGUF above supplies one.
if [ -n "${MMPROJ_GGUF:-}" ]; then
    INPUT_MODALITIES="${INPUT_MODALITIES:-text,image}"
else
    INPUT_MODALITIES="${INPUT_MODALITIES:-text}"
fi

# Derived, never hardcoded: CONTEXT_LENGTH is routinely overridden at submit
# time (a 32 GB rtx_5000 node caps it at 262144) and wire-pi-models.sh re-exports
# the value the running server actually reported, so this tracks reality in both
# directions. 32768 is the output reserve, matching PI_MAX_TOKENS below.
PI_LABEL="DeepSeek V4 Flash (Q8_K_XL lossless, $(( CONTEXT_LENGTH / 1024 ))k)"
PI_CONTEXT_WINDOW=$(( CONTEXT_LENGTH - 32768 ))
PI_MAX_TOKENS=32768
PI_REASONING=true
