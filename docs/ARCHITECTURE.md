# amperegen — Architecture

A bare-metal C++20/CUDA inference engine (`sm_80+`) for Qwen3.8-27B (+ DFlash2),
Inkling-2-Mini (+ built-in DSpark MTP), and Qwen4-35B-A3B-NVFP4 (+ native 1-layer QSA+MoE MTP).
Tokenization, Jinja chat templates, inference, and the OpenAI HTTP/SSE server all live in one
native binary — no Python runtime.

This document describes how the pieces fit together. For measured numbers see
[BENCHMARK.md](BENCHMARK.md); for build/run instructions see the [README](../README.md).

---

## 1. Design philosophy

- **Single native binary, zero Python.** Every stage of the serving pipeline — BPE
  tokenization, Jinja chat-template rendering, HTTP/SSE, scheduler, model forward,
  speculative decoding — is C++20/CUDA with no FFI to a Python stack.
- **Curated, compile-time weight plugins.** Weight formats are not runtime-pluggable;
  each supported format is a self-contained plugin under `cpp/weights/<id>/` with its own
  checkpoint probe, loader, offline MMA packer, and `sm_80` Tensor Core kernels. Only the
  compiled-in plugins are usable.
- **Static everything.** No per-request allocations on the hot path: all GPU buffers are
  pre-allocated from bump-pointer `GpuArena`s at startup, metadata buffers are static, and
  the decode/verify path is captured into CUDA graphs per batch size.
- **Lossless speculative decoding.** The draft model's job is only to *propose* candidates;
  the target model verifies them exactly. Draft FP8 quantization is provably lossless for
  the target (`qwen_fp8` draft weights and draft `lm_head`), so speculative decoding never
  changes output distribution vs. greedy/sampling from the target.
- **Fail fast.** Unsupported checkpoints are rejected at startup (strict probes), oversized
  prompts are rejected at admission, and CUDA/cuBLAS errors throw immediately.

---

## 2. High-level component diagram

```
                 ┌──────────────────────────────────────────────────────────────────┐
                 │                           amperegen                              │
                 │                                                                  │
  HTTP client    │  ┌──────────────┐   ┌─────────────────────────────────────────┐ │
  ─────────────▶ │  │  HttpServer  │──▶│  Scheduler (worker thread)              │ │
  OpenAI API     │  │ (thread/conn)│   │  continuous batching · chunked prefill  │ │
                 │  │  SSE stream  │◀──│  paged KV cache · hybrid prefix cache   │ │
                 │  └──────────────┘   │  CUDA graphs (per batch / ctx bucket)   │ │
                 │         ▲           └───────┬───────────────┬──────────────┬──┘ │
                 │         │ tokens            │               │              │    │
                 │  ┌──────────────┐           ▼               ▼              ▼    │
                 │  │NativeTokenizer│   ┌─────────────┐ ┌─────────────┐ ┌─────────┐│
                 │  │PCRE2+utf8proc │   │ Qwen35Model │ │Inkling2Model│ │Qwen4Model│
                 │  │+ minja        │   │ + DFlash2   │ │ + DSparkMTP │ │+Qwen4MTP││
                 │  └──────────────┘   └──────┬──────┘ └──────┬──────┘ └────┬────┘│
                 │                            │               │             │     │
                 │                     ┌──────▼──────┐ ┌──────▼──────┐ ┌────▼────┐│
                 │                     │WeightPlugins│ │Inkling2 MoE │ │Qwen4 MoE││
                 │                     │qwen_fp8 /   │ │NVFP4/MXFP8  │ │NVFP4 +  ││
                 │                     │redhat_int4  │ │             │ │FP8 PLE  ││
                 │                     └─────────────┘ └─────────────┘ └─────────┘│
                 └──────────────────────────────────────────────────────────────────┘
```

One process. One `Scheduler` owns all GPU state. The `HttpServer` is a thin front end that
parses requests, renders chat templates, and streams tokens out of the scheduler.

---

## 3. Boot flow

`cpp/main.cpp` is the entry point:

1. Parse CLI flags into `EngineConfig` (model path, draft path, backend, context length,
   concurrency, KV pool, prefix-cache slots, CUDA-graph on/off, etc.).
2. Load the native tokenizer from `--model-path` (PCRE2 + utf8proc + minja).
3. `Scheduler::init()` — detects the model family, qualifies the checkpoint, loads weights,
   allocates workspaces/pools, auto-sizes KV pool & prefix cache against live free VRAM.
4. `Scheduler::start()` — spawns the scheduler worker thread.
5. `HttpServer::serve()` — blocking accept loop; `SIGINT`/`SIGTERM` trigger a clean shutdown.

The scheduler picks the model family by probing `config.json`:

- **Qwen4-35B-A3B-NVFP4** (`model_type == "qwen4_moe"` or `architectures` contains
  `Qwen4MoeForConditionalGeneration`) → `ModelFamily::QWEN4_MOE`. Verifies exact 40-layer
  hybrid GDN+QSA+HC+PLE dimensions and sharded safetensors index (`model.safetensors.index.json`).
  If `mtp.*` weights are present in the checkpoint, the native 1-layer BF16 QSA+MoE MTP drafter
  is enabled by default (`block_size=4`, configurable via `--block-size`, disable with `--no-spec`).
  PLE table placement is controlled via `--ple-offload auto|gpu|cpu`.
- **Inkling-2-Mini** (`model_type == "inkling2_loop"` or `architectures` contains
  `Inkling2LoopForConditionalGeneration`) → `ModelFamily::INKLING2_LOOP`. Requires
  `text_config` + `loop_config` with exact expected dimensions and
  `model-00001-of-00001.safetensors` (or `model.safetensors`).
  If `mtp.safetensors` + `mtp_config` are present, the built-in DSpark MTP drafter is enabled
  (disable with `--no-spec`).
- **Everything else** → `ModelFamily::QWEN35` (Qwen3.8-27B). The weight plugins
  (`qwen_fp8` / `redhat_int4`) strict-qualify the checkpoint; unsupported formats are
  rejected with per-plugin reasons.

---

## 4. Runtime infrastructure

### 4.1 CUDA context (`cpp/runtime/cuda_utils.cuh`)

`CudaContext` initializes:
- Device + two non-blocking streams (`stream` for all hot-path work and `aux_stream`),
  `cublasHandle_t` + `cublasLtHandle_t`,
- a 32 MB cuBLAS workspace,
- and caches `sm_count`, compute capability (major/minor), and total VRAM (used for
  auto-sizing and dynamic split-K scaling).

`gpu_sm_count()` is used by FlashDecoding to scale split-K CTAs across all SMs.

### 4.2 `GpuArena` — bump-pointer GPU memory

All model/pool memory is allocated as one large `cudaMalloc` per arena, then sub-allocated
with 256-byte alignment. No per-layer `cudaMalloc` on the hot path. Arenas are released at
shutdown. `GpuArena` throws `GpuArena OOM` if a request exceeds capacity.

### 4.3 Safetensors mmap loader (`cpp/loader/safetensors.*`)

A lightweight zero-dependency reader: parses the header JSON, keeps tensors as host pointers
in the mmap, and supports `bf16`, `fp16`, `fp32`, `f8_e4m3`, `int32/64`, `u8` dtypes.

### 4.4 Staging uploader (`cpp/weights/staging_uploader.hpp`)

Pinned-host → device upload helper (chunks through a caller-sized staging buffer: 200 MB in
target weight plugins, 400 MB in the DFlash2 draft loader) used for large tensors. Also does
fused multi-tensor concatenation (e.g. q/k/v fused into one buffer).

### 4.5 Weight plugins (`cpp/weights/`)

The `WeightBackend` abstract interface (`weight_backend.hpp`) defines:
- `id()` / `description()` — stable plugin ID + human-readable format.
- `probe(model_dir, reason)` — strict checkpoint qualification (config.json + safetensors header).
- `load_target(model_dir, dst, build_fp8_lm_head, stream)` — full 64-layer target load + MMA packing.
- `load_single_layer(...)` — for Stage-1 numerical verification.
- `launch_linear(cublas, X, W, Y, splitk_scratch, bf16_scratch, M, stream)` — executes
  `Y[M,N] = X[M,K] · W[N,K]^T` with the plugin's `sm_80` kernels.
- `quantize_from_bf16_device(...)` — optional device-side BF16→quantized path (used to
  compress DFlash2 draft weights and the draft `lm_head`).
- `self_test(...)` — synthetic GPU numerical parity test.

`WeightRegistry` resolves the right plugin by ID or auto-detection (probes all compiled-in
plugins, requires exact match).

#### `qwen_fp8` (FP8, block-128×128 W8A16)
- Weights are stored as FP8 `e4m3` with BF16 per-128×128 `weight_scale_inv` blocks, expanded
  at load into FP32 `scales_raw` (for prefill dequant) and `scales_fused = scale_inv * 2^120`
  (for K1's bitwise FP8→BF16 unpack).
- `gemm.cu`: `pack_fp8_mma` (offline packing), `quantize_bf16_to_fp8_mma`, `unpack_dequant`,
  and the K1 small-M Tensor Core kernel (`cp.async` 3-stage pipeline, 2× N-tile per warp,
  `M_TILES ∈ {1,2,4}` up to `M=64`). For `M > 64`, 256-byte coalesced shared-memory dequant
  feeds cuBLAS BF16 Tensor Cores.
- Also supports `quantize_from_bf16_device` for lossless DFlash2 draft FP8 compression.

#### `redhat_int4` (INT4, compressed-tensors sym g128 W4A16)
- Weights are stored as symmetric 4-bit signed integers (`[-8..+7]`, `compressed-tensors`
  `pack-quantized`, 8 nibbles per `int32`) with group-128 BF16 scales packed offline into
  BF16×2 pairs (`[N/16, K/128, 8] uint32`).
- `gemm.cu`: `lop3`-based INT4→BF16 unpacking, hoisted group-128 FP32 accumulator scaling,
  and the same `cp.async` 3-stage pipeline (`M_TILES ∈ {1,2,4}` up to `M=64`); for `M > 64`,
  unpacks to BF16 and dispatches to cuBLAS Tensor Cores.

#### Dense BF16 dispatch (`weight_backend.cpp`, `bf16_gemm.cu`)
- `launch_bf16_linear` uses hybrid dispatch: small-`M` (`1 ≤ M ≤ 16`, `K % 64 == 0`)
  projections on non-huge shapes route to the shared `sm_80` BF16 Tensor Core kernel
  (`bf16_tc_gemm_tn_launch`), while large-`M` and huge aligned projections (`K ≥ 4096`,
  `N ≥ 16384`, such as Qwen3.8 `lm_head`) dispatch to cuBLAS.

---

## 5. Qwen3.8 model (`cpp/model/qwen35_model.*`)

### 5.1 Architecture

64 layers of mixed linear/full attention, `HIDDEN_SIZE=5120`, `VOCAB_SIZE=248320`:

- **48 Gated DeltaNet (GDN) layers** (all indices except `idx % 4 == 3`): 16 K heads,
  48 V heads (GQA 3×), head_dim 128, conv k=4. GDN is a linear-attention variant with a
  recurrent SSM state (`ssm_states`) and a causal depthwise conv state (`conv_states`).
- **16 full-attention layers** (indices 3, 7, …, 63): GQA 24 Q / 4 KV heads, head_dim 256,
  output gate, partial NeoX RoPE (64 of 256 dims).

Special tokens: EOS 248044/248046, BOS 248044. `KV_BLOCK_SIZE=16`.

### 5.2 Memory layout (`TargetStatePools`)

- **KV pool**: paged FP8 `e4m3` cache for the 16 full-attention layers —
  `[num_kv_blocks, 16, 4, 256]` per layer (16 tokens/block × 4 KV heads × 256 dims;
  32 KiB/token across 16 layers K+V, so 1 GiB = 32,768 tokens).
- **GDN persistent state pool**: per-layer `ssm_states[l]: [max_slots, 48, 128, 128] BF16` and
  `conv_states[l]: [max_slots, 10240, 3] BF16`, zero-initialized at startup.
- **GDN verify replay buffers**: for speculative verify (`commit_gdn_inplace=false`), the
  conv/ba/conv-intermediate outputs are saved so the commit step can replay only the accepted
  prefix without reallocating 9.6 GB of intermediate states.
- **RoPE tables**: `[MAX_POSITION_EMBEDDINGS, 32]` cos/sin for the 64-dim partial NeoX rotation.

### 5.3 Weights (`TargetWeights`)

- `embed_tokens`, `final_norm` (GemmaRMSNorm +1), `lm_head` (exact BF16, used for target verify),
- optional `lm_head_fp8` (FP8 copy, used for lossless draft top-16 logits),
- per-layer: full-attn (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`,
  `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`) and GDN (`in_proj_qkvz`, `in_proj_ba`,
  `conv1d_w`, `A_log`, `dt_bias`, `gdn_norm`, `out_proj`, `gate_up_proj`, `down_proj`).

### 5.4 Forward paths

**Prefill** (`forward_prefill`):
1. `embed_lookup` → 64-layer forward → gather last-token rows → GemmaRMSNorm → exact BF16 lm_head → logits.
2. Full-attn layers: `rmsnorm` → QKV proj → `full_attn_qkv_prep_and_kv_write` (QK norm + partial RoPE +
   FP8 KV cache write) → paged FA-2 prefill (fused output gate) → O proj → fused residual+norm → MLP.
3. GDN layers: `rmsnorm` → QKVZ proj + BA (BF16) proj → causal depthwise conv1d+SiLU →
   **Chunk-64 WY prefill** (`launch_gdn_chunked_prefill`, Tensor Core `mma.m16n8k16`) → gated RMSNorm →
   out proj → fused residual+norm → MLP.
4. Optionally captures `aux_hidden` at layers 5, 19, 33, 47, 61 (post-residual output) for DFlash2.

**Decode / verify** (`forward_decode_verify`):
- `q_len=1` for normal decode (`commit_gdn_inplace=true`); `q_len=block_size` (6..8) for DFlash2 verify
  (`commit_gdn_inplace=false`).
- Pre-norm loop optimization: layer 0 does standalone `rmsnorm`; layers 1..63 fuse the previous
  layer's `down_proj` residual add directly with this layer's `input_layernorm` (saves 63 full passes).
- Full-attn: `rmsnorm`/`fused_add_rmsnorm` → QKV → QK-norm+RoPE+KV write → paged FlashDecoding FP8
  (GQA-6× Tensor Core, `ldmatrix`, XOR-swizzle, split-K across SMs) → O → fused residual+norm → MLP.
- GDN: `rmsnorm`/`fused_add_rmsnorm` → QKVZ → BA → `conv1d_decode_verify` → `gdn_recurrent_decode_verify`
  → gated RMSNorm → out proj → fused residual+norm → MLP.
- Final: fused residual+norm → BF16 lm_head.
- Optionally captures `aux_hidden` (needed by DFlash2 draft).

**GDN commit replay** (`commit_gdn_verify`): after verify, only the accepted `commit_lens[b]` steps
are replayed through the SSM/conv states in a single kernel launch — avoids allocating intermediate
SSM states.

### 5.5 Speculative verify path (`forward_decode_verify` + `commit_gdn_verify`)

The target forward writes logits for all `B × q_len` candidates. Then:
- greedy: `argmax` over logits → `dflash_accept_greedy` (exact accept),
- sampling: `dflash_accept_sampling` (rejection sampling, deterministic given seeds).
- Then `commit_gdn_verify` replays accepted steps into the persistent GDN states.

---

## 6. DFlash2 speculative decoding (`cpp/model/dflash_model.*`)

### 6.1 Architecture

5-layer BF16 (or FP8) draft model: `HIDDEN_SIZE=5120`, GQA 32 Q / 8 KV heads (ratio 4), head_dim 128,
sliding window 2048, `MASK_TOKEN_ID=248070`, CandidateSelector with rank 256 / top-16, dynamic
2-tap grouped conv on attn & MLP.

### 6.2 Draft KV ring buffer

`[max_slots, 2048, 8, 128] BF16` per layer, ring-indexed by `pos & 2047`. Populated by
`materialize_context_kv` — both after prompt prefill (from target `aux_hidden`) and after verify commit.

### 6.3 Candidate generation (`propose_candidates`)

1. Build draft block `[anchor, MASK, ..., MASK]` + positions `[prefix_len + 0..block_size-1]`.
2. Embed via shared target `embed_tokens`.
3. 5 DFlashDecoderLayers: plain RMSNorm → dynamic grouped conv → QKV proj (FP8 or BF16) →
   QK norm + full 128-dim RoPE → **bidirectional sliding-window attention** (Split-K=16) → O proj →
   grouped conv → post-attention residual+norm → MLP conv + SwiGLU + down proj.
4. Final norm → slice predicted slots `[:, 1:, :]` → unary logits via shared target `lm_head`
   (FP8 if enabled, ~2× faster, lossless for target).
5. Top-16 unary candidates + hidden projection (5120→256) + **CandidateSelector walk**
   (greedy: highest-score `argmax` at each step; sampling: draws from `softmax(score / temp)`
   and records `q_rows` for target-side rejection sampling in `dflash_accept_sampling`).

The whole draft path is CUDA-graph compatible (greedy and sampling alike).

### 6.4 Aux-hidden capture

The target captures post-residual outputs at layers 5, 19, 33, 47, 61 into `aux_hidden[T, 25600]`.
The draft's `fc` projection (25600→5120) maps these into the draft's hidden space; the draft then
projects to its own KV ring buffer. This is done for tokens within 2048 of the prompt end (or a
sys-prefix checkpoint boundary) — not for the entire prefill.

---

## 7. Inkling-2-Mini model (`cpp/model/inkling2_model.*`)

### 7.1 Architecture

24 physical layers, but a **looped** schedule: prelude `[0..5]`, core `[6..17]` × 3 passes,
coda `[18..23]` → **48 visits**. `HIDDEN_SIZE=2304`, `VOCAB_SIZE=201024` (unpadded 200058),
`MAX_POSITION_EMBEDDINGS=1048576`.

- **AttnRes (Attention Residuals)**: block size 6 — layers are grouped into 4-block + partial
  blocks. Each layer reads committed block states + partial via a per-layer query
  (`attn_res_attn_q`); MLP input is computed via `attn_res_mlp_q`.
- **Looped core**: core layers 6..17 (12 layers × 3 passes). Each pass uses a cross-pass
  controller: `loop_queries` (rank 64) + `ctrl_down` + `ctrl_gain`/`ctrl_forget` mix.
  AttnRes is computed for both dest and bank (cross-pass), fused into one launch
  (`attn_res_bank_ctrl_concat`), then `ctrl_mix_norm` normalizes.
- **Global layers** (5, 11, 17, 23 — `(l+1) % 6 == 0`): full attention, paged FP8 KV cache.
- **Local layers** (all others): SWA-1024 (sliding window 1024), per-slot ring buffer.
- **Sparse MoE** (128 routed experts, top-8, intermediate 1152): layers 0..19 NVFP4 (group 16),
  layers 20..23 MXFP8 (group 32).
- **Sconv** (static conv on K/V, attn, MLP): k=4, 3-token state, per visit.
- **RelLogitsProj**: relative position logits, `[T*24, 16] @ [16, 1024]`, per-Q-head.
- **Gate + Sink**: per-visit gate (3072) + sink (24) with QK L2-clip (16·√2) and Rel L2-clip (8.0).
- **Final logit softcap**: 30.0 (`softcap * tanhf(x/softcap)`).

### 7.2 Memory layout (`Inkling2StatePools`)

- **Global KV pool**: paged FP8 `e4m3` for 8 global visits — `[num_kv_blocks, 16, 8, 128]` per visit.
- **SWA ring buffers**: 40 local visits — `[max_slots, 1024, 8, 128]` FP8 `e4m3` per visit.
- **Sconv states**: 48 visits × 4 states (k/v/attn/mlp), `[max_slots, 3, 1024]` or `[max_slots, 3, 2304]` BF16.

### 7.3 Forward paths

**Prefill** (`forward_prefill`): embed → 48 visits → final norm → logits (unpadded).
Local prefill writes K/V into `k_ready/v_ready` first, commits to SWA ring *after* attention.

**Decode** (`forward_decode`): 48 visits, per-visit `sconv`, attention (local SWA or global paged),
AttnRes, MoE, finalize.

### 7.4 MoE

`run_moe` dispatches to NVFP4 (L0-19) or MXFP8 (L20-23) kernels. Routing via top-8 softmax over
128 experts with `ROUTE_SCALE=8.0`, MLP gate softcap 4.0, up softcap 25.0.

---

## 8. DSpark MTP drafter (`cpp/model/inkling2_mtp.*`)

The Inkling-2-Mini built-in speculative drafter (`mtp.safetensors`, ~0.74 GB):

- **3-layer BF16 MTP transformer**: L0 & L2 use local SWA-1024 BF16 ring buffers, L1 uses
  a global paged FP8 KV cache. Same hidden size (2304), head_dim 128, Q_DIM 3072, KV_DIM 1024,
  QKV_DIM 5120, intermediate 9216.
- **DFlare context**: each MTP layer has a `dflare_norm` that mixes target aux-hidden from
  4 target visits (5, 23, 41, 48) weighted by `fuse_alpha` (softmax of `fuse_weight`).
  `materialize_context_kv` writes target aux-hidden into the MTP's own SWA/global KV cache.
- **Markov RNN head**: 7-step autoregressive head (`MTP_GAMMA=7`). `markov_w1` (201024→256),
  `rnn_proj_w` ([768, 5120]), `rnn_proj_b` ([768]), `rnn_state` (256-dim BF16), `fold_weight`
  (unembed[:200058] @ hidden_out.w) + `fold_bias` (pre-folded unembed projection).
- **Candidate generation** (`propose_candidates`):
  1. Embed anchor (with target `embed_norm`) + `mask_embed` for slots 1..7, build positions.
  2. 3 BF16 MTP transformer layers (RMSNorm, QKV, QK-norm + RoPE, bidirectional SWA/global
     attention, SwiGLU — no grouped conv).
  3. Final norm → slice mask positions [1..7] → `base_logits` via shared unembed (200058-dim).
  4. 7-step RNN Markov head: each step computes `rnn_inputs` → `rnn_proj` → `rnn_gates` →
     `markov_step_logits` → (greedy: argmax + commit; sampling: top-16 softmax sample recording
     `topk_ids`/`q_rows` for target-side rejection sampling).

The DSpark MTP path shares the target's paged block tables for the global FP8 KV layer and
maintains its own BF16 SWA ring buffers for the two local layers. `copy_kv_block` copies a
global FP8 KV block; `copy_state_slot` copies the 2 local BF16 SWA ring buffers and `f_rnn_buf`.

---

## 9. Qwen4-35B-A3B-NVFP4 & Native MTP (`cpp/model/qwen4_model.*`, `cpp/model/qwen4_mtp.*`)

### 9.1 Architecture

40-layer hybrid GDN/QSA sparse MoE model with 4-stream Hyper-Connections (HC) and a Layer-1
Per-Layer Embeddings (PLE) N-gram module. `HIDDEN_SIZE=2048`, `HC_COUNT=4` (`HC_HIDDEN_SIZE=8192`),
`VOCAB_SIZE=248320`, `MAX_POSITION_EMBEDDINGS=1048576` (currently bucketed up to 256K in MTP):

- **4-stream Hyper-Connections (HC)**: embeddings are tiled 4× into `[T, 8192]`. Every attention
  and MoE sublayer runs a fused 1-row/CTA `260×256` kernel combining `GroupRMSNorm(+1)` → low-rank
  `8192→256` SiLU-scaled mixer (`w_down`, `w_up`) → 4-stream weighted mix (`mixed_in [T, 2048]`) +
  4-stream combine weights (`w_inject [T, 4]`), followed by `hc_inject_add`. The final mixer uses
  `use_combine=false` to collapse `[T, 8192]` → `[T, 2048]`.
- **PLE N-gram module (Layer 1)**: 128-shard FP8 `e4m3` N-gram table (20.48 GB; 16 heads × 128 dims =
  2048) hashed from `(tok[t], tok[t-1], tok[t-2])`, projected to key (`8192`) + value (`2048`),
  signed-sqrt gated against normalized `hc_hidden`, and passed through a dilated causal conv1d
  (`k=4, dilation=3`, 9-token state per slot) + SiLU residual add. Controlled via `--ple-offload auto|gpu|cpu`:
  - `gpu`: 20.48 GB table resident in VRAM (44.25 GB main weights).
  - `cpu`: 20.48 GB table in pinned zero-copy host RAM (`cudaHostAllocMapped`), leaving only 23.77 GB
    main + 0.56 GB MTP weights in VRAM with negligible decode latency overhead (~0.02 ms/step, since
    PLE reads only 2 KiB/token).
  - `auto`: keeps PLE in VRAM when GPU total VRAM ≥ 56 GiB, otherwise uses zero-copy pinned CPU RAM.
- **30 Gated DeltaNet (GDN) layers** (`idx % 4 != 3`): 16 K / 32 V heads, head_dim 128, conv `k=4`,
  FP32 persistent SSM states (`[max_slots, 32, 128, 128]`), plain RMSNorm × `sigmoid(z)` output gate.
  Uses chunk-64 WY Tensor Core prefill, recurrent decode/verify, and 2-launch batched commit replay.
- **10 Qwen Sparse Attention (QSA) layers** (`idx % 4 == 3`): GQA 16 Q / 2 KV heads, head_dim 256,
  output gate, 64-dim partial NeoX RoPE, paged FP8 `e4m3` KV cache + BF16 4-token-grouped indexer K
  cache (`INDEX_COMPRESS_RATIO=4`, `INDEX_Q_HEADS=4`, `INDEX_HEAD_DIM=128`, 3-token tail buffer).
  - Sequences with `seq_len ≤ 2051` take the **dense** path and skip the indexer completely.
  - Sequences `> 2051` score 4-token groups against `index_k_cache`, select the top 512 groups
    (= 2048 tokens) via a 4-pass radix top-512 kernel with deterministic `__ballot_sync` tie-breaking
    and ascending bitonic sort, and attend over those 512 groups + the ≤3-token tail.
- **256-expert NVFP4 MoE + BF16 Shared Expert**: fused `w_route_sh + topk8 + grouper` produces
  FP32 softmax top-8 routing, shared gate/up projections, and grouped expert worklists in a single
  pass; fused `sh_down + sum8` merges shared and routed expert outputs.
  - **Decode / verify**: 100% GPU, CUDA-graph-safe **Warp-MMA Packed Tensor Core NVFP4 MoE**
    (`qwen4_moe_nvfp4_decode_launch`) using load-time packed MMA-lane layouts (`W_packed uint4[N/16,K/64,32]`,
    `S_packed uint2[N/16,K/64,8]`), zero register spills, and a load-time-proven `ALL_NORMAL_SCALES`
    SIMD `PRMT+SHL+IADD3` FP8-scale fastpath (automatically falling back to exact LUT for the 2/40
    layers containing subnormal scales — zero quality compromise). GPU grouper packs duplicate expert
    hits up to 4/group via `s_ids[1024]`, covering up to `T = 128` tokens.
  - **Prefill (`T > 16`)**: groups active experts on host, 128B-coalesced SMEM-staged dequants active
    NVFP4 expert matrices to BF16 scratch, and dispatches cuBLAS BF16 Tensor Core GEMMs.

### 9.2 Native 1-layer QSA+MoE MTP drafter (`cpp/model/qwen4_mtp.*`)

Embedded directly in the Qwen4 checkpoint (`mtp.*` tensors), with routed experts packed to NVFP4 at
load time (~0.56 GB total VRAM vs ~1.72 GB BF16, provably lossless to target output distribution):

- **Input fusion**: normalizes target token embedding (`pre_fc_norm_embedding` + `fc_embedding`) and
  target 4-stream HC state (`pre_fc_norm_hidden` + `fc_hidden`), fusing them into `[B, 8192]`.
- **1-layer QSA + NVFP4 MoE block**: shares target `embed_tokens`, `lm_head`, and paged KV block tables,
  with its own 1-layer FP8 KV + BF16 indexer K cache (`--kv-pool-gb` split `10/11` target, `1/11` MTP)
  and per-slot `index_k_tail` + `last_hc_pool`.
- **Single-launch INT4 `draft_lm_head`**: quantizes a dedicated draft copy of `lm_head` to INT4
  group-128 for proposal-only drafting (target always verifies with exact BF16 `lm_head`), fusing
  `B=1` `draft_lm_head + argmax + commit` into a single launch.
- **Chained drafting (`propose_candidates`)**: chains `block_size - 1` autoregressive steps (default
  `block_size=4`, i.e., 1 anchor + 3 drafts, up to `MTP_MAX_BLOCK_SIZE=8`). Step 0 advances committed
  MTP state for the anchor; speculative steps `≥ 1` operate on a temporary `temp_index_k_tail` scratch
  buffer so rejected drafts never mutate committed state. Supports greedy and top-16 rejection sampling.
- **Verify commit (`commit_verify`)**: runs KV-only MTP layer-0 prefix masked to `commit_lens[b] - 1`
  accepted tokens and updates `last_hc_pool[slot]` from the target's verified `hc_hidden`.

---

## 10. Scheduler (`cpp/scheduler/scheduler.*`)

### 10.1 Threading model

One worker thread runs `loop()`:
1. `cleanup_cancelled()` — finish any requests whose `cancelled` flag is set.
2. `admit_waiting()` — admit as many queued requests as resources allow.
3. Remove finished requests from `running_`.
4. If no prefill is needed, run a decode batch. If a prefill is pending, run one chunk of
   prefill + 8 decode steps (to give active streaming requests progress between prefill chunks).
5. Idle wait (5 ms) when nothing is running.

### 10.2 Continuous batching

Requests are admitted when the queue is non-empty and resources are available
(`max_running_requests`). Each running request is either prefilling (not `prefill_done`) or
decoding (`prefill_done`). Prefill takes priority: at most one prefill request is advanced per
tick, interleaved with up to 8 decode steps for the rest.

### 10.3 Chunked prefill

Prompts longer than `chunked_prefill_size` (default 8192 on ≥48GB for Qwen3.8/Inkling-2-Mini,
4096 on ≥48GB for Qwen4, 2048 on <48GB, 1024 on <28GB) are split into chunks. Chunk size is
**adaptive** when other requests are streaming:
- `off >= 65536`: ≤1024 tokens,
- `off >= 16384`: ≤2048 tokens,
- else: ≤4096 tokens.

Prefill is per-request, not batched across requests. Each chunk ends with a sample of the next
token only on the last chunk; non-last chunks just write KV + state.

### 10.4 Paged KV cache

Paged blocks of 16 tokens. Refcounted `free_kv_blocks_` list; `alloc_kv_block()` evicts LRU
prefix checkpoints if needed. `trim_unused_kv_blocks` shrinks a request's block list to match
the actual token count.

### 10.5 Hybrid prefix cache

A `PrefixCheckpoint` stores:
- the exact committed token sequence,
- refcounted FP8 KV blocks (shared, immutable; for Qwen4, also includes the 4-group BF16 indexer K
  cache in the same block index),
- a private refcounted partial tail block if `L % 16 != 0` (and for Qwen4 with MTP enabled, a CoW
  copy of the last full block on block-aligned cache hits so MTP can safely write offset 15 for
  position `matched_len - 1`),
- a state slot snapshotting per-sequence recurrent/local state — for Qwen3.8: 48-layer GDN +
  5-layer DFlash2 KV ring buffers; for Inkling-2-Mini: 40 local FP8 SWA-1024 ring buffers +
  48×4 BF16 `sconv` states (+ MTP's 2 BF16 SWA ring buffers & `f_rnn_buf` when MTP is enabled);
  for Qwen4: 30-layer FP32 GDN SSM + BF16 conv states, 10 QSA `index_k_tail` buffers, PLE token
  history + 9-step dilated conv state (+ MTP `index_k_tail` & `last_hc_pool` when MTP is enabled),
- an optional logits slot in `d_cached_logits_` for exact 100% prompt hits.

**Match**: longest prefix match against all checkpoints (full comparison, memcmp). Exact
hit (`L == prompt_len && logits_slot >= 0`) → skip prefill entirely, sample from cached logits.
**Save**: on prefill completion (with exact-hit logits) and on finish (transfer_slot_on_finish
zero-copy for the state slot). System-prompt+tools boundary checkpointing: if
`sys_prefix_len >= 256` and < prompt_len, a checkpoint is saved at that boundary so shared
system prompts across requests are cached.

**Eviction**: LRU by `last_used_tick`; evicts on demand (KV block allocation, state slot allocation).

### 10.6 CUDA graphs

Per-batch-size graphs (keyed by `B`, or `B * 4 + ctx_bucket` on Qwen4 across dense `≤2051` and
sparse `≤16K` / `≤64K` / `≤256K` buckets) for:
- `greedy_spec_graphs_[key]` — greedy speculative decode (DFlash2 / DSpark MTP / Qwen4 MTP),
- `sampling_spec_graphs_[key]` — sampling speculative decode,
- `nospec_graphs_[key]` — standard (non-speculative) decode.

Graphs are lazily captured on first use (one warm-up enqueue, then capture, then instantiate,
then launch). Replay is `cudaGraphLaunch` on the active stream.

### 10.7 Auto-sizing (`init`)

Before allocating pools, the scheduler checks live free VRAM:
- **Compact (<48GB)**: caps chunk ≤2048, max_running ≤4, prefix_cache ≤4 (≤6 on Qwen4).
- **Ultra-compact (<28GB)**: caps chunk ≤1024, max_running ≤2, prefix_cache ≤2.
- **KV pool**: in auto-size mode (`--kv-pool-gb auto` or `<48GB` without explicit `--kv-pool-gb`),
  `prefix_cache_slots` is first capped to at most 25% of `avail_pools` (33% on Qwen4),
  and the remaining `avail_pools − prefix_cache_slots × bytes_per_slot` becomes the KV pool
  (rounded down to 64 MB, 256 MB floor). Explicit `--kv-pool-gb` is clamped if it doesn't fit.
  With MTP enabled, `--kv-pool-gb` is split `8/9` + `1/9` on Inkling-2-Mini and `10/11` + `1/11`
  on Qwen4.
- **Prefix cache**: in explicit-KV mode, clamped to `(avail_pools − kv_pool) / bytes_per_slot`.
- **Context length**: clamped to `physical_max_ctx = num_kv_blocks × 16 − block_size`.

### 10.8 Metrics & telemetry

`EngineMetrics` (atomics): running/waiting requests, KV blocks used/total, prefix-cache
checkpoints/hits, total prompt/cached/generated tokens, prefill/decode throughput, accept
length/rate, TTFT/E2E time. `decode_log_interval` (default 40) emits periodic decode telemetry.

---

## 11. Server (`cpp/server/`)

### 11.1 Endpoints

- `GET /health` — health check.
- `GET /v1/models` — OpenAI model list.
- `GET /metrics` — Prometheus + SGLang-compatible aliases.
- `GET /get_server_info` — model family, weight backend, spec algorithm, KV pool, etc.
- `POST /v1/completions` — OpenAI completions.
- `POST /v1/chat/completions` — OpenAI chat completions (streaming + non-streaming).

### 11.2 Native tokenizer (`tokenizer.*`, `bpe_detokenizer.hpp`)

- Normalization: libutf8proc (NFC/NFD/NFKC/NFKD/Sequence).
- Pre-tokenization: libpcre2-8 (UTF-8 + UCP + JIT) executing `tokenizer.json` (with automatic
  fallback to `tokenizer-compat/tokenizer.json` when absent from checkpoint root, e.g. Qwen4).
- Encoding: integer-ID ByteLevel BPE with exact (min_rank, leftmost_pos) merge order.
- Decoding: lock-free `BpeDetokenizer` with RFC 3629 streaming UTF-8 holdback and
  `kFlagStructuralTag` preservation (`<think>`, `</think>`, `<tool_call>`, `</tool_call>` kept
  intact for chat parsers even when marked `special: true`, while control tokens like `<|im_end|>`
  are stripped).
- Chat templates: Google minja executing `chat_template.jinja` (extended with Jinja2
  `| sort(reverse, case_sensitive, attribute)` filter for Qwen4 tool-response ordering); scans all
  consecutive leading `<|im_start|>system` blocks for `sys_prefix_len`.

### 11.3 Streaming / reasoning / tool calls

- **Qwen3 / Qwen4 reasoning**: `<think>...</think>` split → `reasoning_content` / `content`
  (supports `reasoning_effort` / `enable_thinking`).
- **Qwen3-Coder / Qwen4 tool calls**: `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
  XML parser with JSON Schema typed parameter conversion; streaming tool deltas.
- **Inkling2 parser**: dedicated parser for Inkling-2-Mini's chat format.
- Stop strings: `stop` param (string or array); `max_tokens` cap; EOS tokens.

### 11.4 HTTP handling

Blocking `accept` loop → per-connection thread → parse request → render chat (minja) →
submit to scheduler → stream tokens via SSE → finish on EOS/length/stop-string/cancel.

---

## 12. Kernels (`cpp/kernels/`)

| File | Purpose |
|---|---|
| `bf16_gemm.cu` | sm_80 BF16 Tensor Core small-M GEMM (1≤M≤16, K%64==0), fused 3-input QKV, rel-proj |
| `flash_attn.cu` | GQA-6× packed Tensor Core FP8 paged FlashDecoding & FlashAttention-2 |
| `gdn_kernels.cu` | Qwen3.8 Gated DeltaNet: chunk-64 WY prefill, recurrent decode, conv1d, commit replay |
| `dflash_kernels.cu` | DFlash2: grouped conv, QK norm + RoPE, bidirectional attn, top-16, selector walk, accept |
| `inkling2_attn.cu` | Inkling-2-Mini: SWA prefill/decode, global paged prefill/decode, rel proj |
| `inkling2_loop.cu` | AttnRes, cross-pass controller, ctrl mix norm, finalize |
| `inkling2_moe.cu` | NVFP4 & MXFP8 MoE dispatch (route + expert GEMM) |
| `inkling2_mtp.cu` | DSpark MTP: embed block, QK norm + RoPE, bidir attn, RNN inputs/gates/markov step |
| `qwen4_hc_ple.cu` | Qwen4: 4-stream HC mix/inject, FP8 PLE N-gram gather, dilated conv1d, state copy/reset, MTP helpers |
| `qwen4_gdn.cu` | Qwen4 GDN: chunk-64 WY prefill (FP32 state), recurrent decode/verify, sigmoid-gated RMSNorm, commit replay |
| `qwen4_qsa.cu` | Qwen4 QSA: QKV+FP8 write, 4-token grouped indexer K, radix top-512 + bitonic sort, dense/sparse FA-2 & FlashDecoding |
| `qwen4_moe.cu` | Qwen4 MoE: fused router+shared+top-8+grouper, Warp-MMA Packed Tensor Core NVFP4 decode (`ALL_NORMAL_SCALES` + LUT fallback), NVFP4 MTP MoE, fused `sh_down+sum8`, INT4 draft `lm_head`, SMEM-staged prefill dequant |
| `qwen4_kernels.cuh` | Qwen4 & Qwen4 MTP kernel launch declarations |
| `norms_rope.cu` | GemmaRMSNorm, fused add+rmsnorm, SiLU-mul, rope table init, embed lookup |
| `sampling.cu` | argmax (greedy), top-k/top-p sampling (splitmix64-seeded) |
| `kernels.cuh` | Core launch declarations |

---

## 13. Build system (`CMakeLists.txt`)

- `amperegen_tokenizer` — static lib (PCRE2 + utf8proc + minja + json_lite).
- `amperegen_core` — static lib (loaders, weight plugins, kernels, models).
- `amperegen` — main server binary (compiles `main.cpp`, `scheduler.cpp`, `http_server.cpp`;
  links `amperegen_core` + `amperegen_tokenizer`).
- `amperegen_test` — GPU self-tests & offline benchmarks (`--stage1/2/3`, `--suite`,
  `--test-weights`, `--probe-weights`, `--test-inkling2`, `--test-inkling2-mtp`,
  `--test-qwen4`, `--test-qwen4-mtp`; links `amperegen_core`).
- `amperegen_unit_tests`, `amperegen_bpe_detok_tests`, `amperegen_tokenizer_tests` — CPU unit tests.
- Weight plugins: `AMPEREGEN_WEIGHT_BACKENDS` (default `qwen_fp8;redhat_int4`); select subset at configure time.
- CUDA architectures: auto-detected `native` on CMake ≥3.24, or explicit `-DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"`.

---

## 14. Request lifecycle

```
HTTP POST /v1/chat/completions
  │
  ▼
render chat template (minja) → tokenize → sys_prefix_len (shared system boundary)
  │
  ▼
scheduler.submit(prompt_ids, sampling, sys_prefix_len)
  │
  ▼
admit_waiting():
  │  match_prefix() → longest checkpoint (full memcmp)
  │  if exact hit (L == prompt_len && logits cached):
  │    sample from cached logits → emit token 0 → skip prefill (enter decode)
  │  else: allocate state slot + KV blocks, copy state slot, push to running_
  ▼
step_prefill_one():
  │  chunked prefill (adaptive chunk size)
  │  last chunk: save checkpoint (with exact-hit logits), sample token 0, emit
  ▼
step_decode_batch():
  │  speculative: propose_candidates (DFlash2 / DSpark MTP / Qwen4 MTP) → target verify →
  │    accept/reject (greedy or sampling) → commit GDN/SWA/sconv/PLE/indexer states →
  │    emit accepted tokens → trim KV blocks
  │  non-spec: 1 token/request/step
  ▼
finish_request(): save end-of-decode checkpoint (zero-copy state transfer),
  │  push finish event → release KV blocks + state slot
  ▼
HTTP worker: SSE stream tokens → client
```

---

## 15. Test & verification infrastructure

`amperegen_test` supports:
- `--stage1` — per-layer numerics vs pure-PyTorch reference (L0 GDN, L3 attn).
- `--stage2` / `--stage3` — full 64-layer Qwen3.8 generation & CUDA-graph benchmark (without / with DFlash2).
- `--suite` — offline in-process CUDA-event latency breakdown & multi-prompt core benchmark suite.
- `--test-weights` — synthetic numerical parity self-test for each compiled weight plugin and `bf16_tc_gemm`.
- `--probe-weights` — checkpoint qualification probe.
- `--test-inkling2` / `--test-inkling2-mtp` — Inkling-2-Mini parity & DSpark MTP lossless parity + speedup.
- `--test-qwen4` / `--test-qwen4-mtp` — Qwen4-35B-A3B-NVFP4 40-layer + PLE + sparse QSA parity
  (with `--ple-offload auto|gpu|cpu`) and native MTP bit-exact parity + CUDA-graph speedup across
  short dense and long sparse contexts (configurable `--block-size`).

CPU-only unit test binaries:
- `amperegen_unit_tests` — `json_lite` + `qwen3_coder` streaming/non-streaming tool parser.
- `amperegen_bpe_detok_tests` — incremental ByteLevel BPE UTF-8 detokenizer.
- `amperegen_tokenizer_tests` — native PCRE2/utf8proc BPE tokenizer + minja chat-template parity.

---

## 16. Key invariants

- **Lossless speculative decoding**: the target model verifies every draft candidate exactly;
  draft FP8 quantization never affects target outputs.
- **Zero hot-path allocations**: all GPU buffers pre-allocated from arenas at startup; all
  CUDA graph launches replay pre-captured graphs.
- **Deterministic sampling**: `splitmix64` seeded per-request (from `seed` or request ID + time);
  exact same seed → bit-identical output across reruns.
- **Fail fast**: strict checkpoint probes at startup, prompt-size rejection at admission,
  `CUDA_CHECK` on every CUDA call.
- **Serialized hot-path stream**: `CudaContext` allocates `stream` (and `aux_stream`), with all
  hot-path kernels and CUDA graph captures serialized on `stream`.
