# `amperegen` Benchmark Report (CMP 170HX 64GB, `sm_80`)

Measured end-to-end over live OpenAI HTTP/SSE on an **NVIDIA CMP 170HX 64GB** (GA100 `sm_80`, 70 SMs, 32 MB L2, 1,493–1,651 GB/s HBM2e, **210 W power cap**), apples-to-apples against **SGLang** on the exact same machine and GPU.

---

## 1. Qwen4-35B-A3B-NVFP4 (DFlash2 `b=8` & Native MTP `b=4`) vs SGLang Day-0 (`sm_80`)

Measured with `tools/bench_standard.py --preset standard` (`temperature=0.0`, OpenAI `/v1/chat/completions` SSE) on the exact same **`RadixArk/Qwen4-35B-A3B-NVFP4`** (NVIDIA ModelOpt NVFP4) checkpoint and pinned CPU PLE N-gram offload (`--ple-offload cpu` / `--ple-offload-embedding`):

- **Speculative Drafter Comparison:** `amperegen` is shown in both its single-checkpoint **Native MTP (`b=4`)** mode (identical drafter to SGLang Day-0) and with external **`RadixArk/Qwen4-35B-A3B-Dflash2` (`b=8`)** + the optimized `sm_80` grouped NVFP4 / union-bitmask QSA prefill (`--chunked-prefill-size 8192`). Cold prefill speed is independent of the speculative drafter.
- **Note on SGLang `Qwen4-35B-A3B-FP8` on `sm_80`:** Unsupported on Ampere. Default Triton FP8 MoE fails with `ValueError: type fp8e4nv not supported in this architecture`, and `--moe-runner-backend marlin` crashes in `Fp8MoEMethod` (`AttributeError: 'NoneType' object has no attribute 'runner_backend'`).
- **Note on SGLang `Qwen4-35B-A3B-NVFP4` on `sm_80`:** Runs with `--moe-runner-backend marlin --fp4-gemm-backend marlin --cuda-graph-backend-prefill disabled`, plus a 1-line local switch in `qwen_sparse_attn_backend.py` to enable SGLang's native `sparse_gqa_packed_decode_triton` kernel (working around an `sm_80` MLIR crash in vendored CuTe `FlashAttentionForwardSm80` `pack_gqa.py` when FA2 wheels are unavailable). SGLang was pre-warmed across Triton prefill and prefix-cache paths prior to timing so zero JIT latency affected TTFT.

### 1a. Summary & Resource Efficiency

| Metric | SGLang Day-0 (NVFP4 Marlin, MTP `b=4`) | `amperegen` Native MTP (`b=4`) | **`amperegen` DFlash2 (`b=8`, `c8192`)** | Best vs SGLang |
|---|---:|---:|---:|---:|
| **Out-of-the-box `sm_80` support** | FP8 blocked; NVFP4 needs Marlin flags + 1-line QSA patch + ~9 min JIT | **Works out-of-the-box** (zero Python, zero JIT) | **Works out-of-the-box** (zero Python, zero JIT) | — |
| **Warm startup to `/health`** | `96–102 s` | **`15.85 s`** | **`~18 s`** | **~5.5–6.1× faster** |
| **Usable KV Cache Pool (~52–59 GB)** | `615,680` tokens (BF16) | `2,153,216` tokens | **`2,368,544` tokens** (FP8 + compressed idx K) | **3.85× larger** |
| **Cold Prefill (`pp512` / `pp4K` / `pp8K`)** | `3,083` / `10,142` / `10,485 tok/s` | — *(pre-opt: `1,682–5,453`)* | **`7,376`* / `11,350` / `11,186 tok/s`** | **2.39× / 1.12× / 1.07×** |
| **6-Domain Mean / Geomean Decode (`tg=256`)** | `177.9` / `177.1 tok/s` (`τ=2.41`) | `266.0` / `264.2 tok/s` (`τ=2.42`) | **`340.0` / `316.1 tok/s`** (`τ=3.65`) | **1.91× (1.49× MTP)** |
| **Peak Decode (`math` / `rag_qa_4k`)** | `198.0` / `178.7 tok/s` | `331.6` / `278.4 tok/s` | **`550.3`* / `494.6 tok/s`** | **2.78× / 2.77× faster** |
| **32K-Context Decode (`pp32K_tg128`)** | `197.2 tok/s` | `303.4 tok/s` | **`302.0–332.4 tok/s`** | **1.53–1.69× faster** |
| **8K Multi-Turn Warm Prefix TTFT** | `974.6 ms` (`0.97×`, 0 cached) | `337.4 ms` (`5.39×`) | **`101.7–102.0 ms`** (`88.2K` eff tok/s, **8.3×**) | **9.58× lower TTFT** |
| **Serving Concurrency (`C=4` / `C=8` agg)** | `450.9` / **`623.8 tok/s`** | `293.4` / `349.7 tok/s` | **`559.0`** / `554.2* tok/s` | **`C=4` 1.24× faster** |

*\*`c4096` run recorded `7,376 tok/s` (`64.1 ms`) on `pp512`, `550.3 tok/s` on `math`, `332.4 tok/s` on `pp32K`, `101.7 ms` warm TTFT, and `554.2 tok/s` at `C=8`; `c8192` recorded `7,165` (`66.5 ms`), `545.1`, `302.0`, `102.0 ms`, and `542.1 tok/s` respectively.*

### 1b. Context-Depth Sweep (Cold Prefill + Decode, `tg=128`, 2 runs/depth)

| Case | SGLang PP (TTFT) | **`amperegen` `c8192` PP (TTFT)** | PP Speedup | SGLang Decode | `amperegen` MTP `b=4` | **`amperegen` DFlash2 `b=8`** |
|---|---:|---:|---:|---:|---:|---:|
| `pp512_tg128` | `3,083` (`154 ms`) | **`7,165`** (`66.5 ms`; `7,376` @ `c4096`) | **2.32–2.39×** | `177.0 tok/s` | `277.8 tok/s` | **`367.6–376.0 tok/s`** |
| `pp4K_tg128` | `10,142` (`409 ms`) | **`11,350`** (`365.5 ms`) | **1.12×** | `168.2 tok/s` | `265.0 tok/s` | **`319.0–349.9 tok/s`** |
| `pp8K_tg128` | `10,485` (`779 ms`) | **`11,186`** (`729.9 ms`) | **1.07×** | `173.3 tok/s` | **`284.6 tok/s`** | `268.3–270.7 tok/s` |
| `pp16K_tg128` | `9,494` (`1,728 ms`) | **`10,189`** (`1,610 ms`) | **1.07×** | `181.3 tok/s` | `280.6 tok/s` | **`259.0–286.4 tok/s`** |
| `pp32K_tg128` | **`9,680`** (`3,401 ms`) | `9,463` (`3,479 ms`) | `0.98×` | `197.2 tok/s` | `303.4 tok/s` | **`302.0–332.4 tok/s`** |

### 1c. 6-Domain Speculative Decode Mix (`tg=256`, `temperature=0.0`)

| Domain | SGLang MTP `b=4` (`τ`) | `amperegen` MTP `b=4` (`τ`) | **`amperegen` DFlash2 `b=8` (`τ`)** | DFlash2 TTFT | Speedup vs SGLang |
|---|---:|---:|---:|---:|---:|
| `code` | `183.2 tok/s` (`2.25`) | `253.2 tok/s` (`2.27`) | **`275.6 tok/s`** (`2.88`) | `29.5 ms` | **1.50×** |
| `math` | `198.0 tok/s` (`2.38`) | `331.6 tok/s` (`2.93`) | **`545.1 tok/s`** (`5.69`) | `35.9 ms` | **2.75×** |
| `json` | `177.6 tok/s` (`2.45`) | `249.7 tok/s` (`2.25`) | **`264.7 tok/s`** (`2.77`) | `31.7 ms` | **1.49×** |
| `reasoning` | `186.6 tok/s` (`2.75`) | `237.0 tok/s` (`2.13`) | **`276.8 tok/s`** (`2.91`) | `30.4 ms` | **1.48×** |
| `prose` | `143.4 tok/s` (`1.82`) | **`245.8 tok/s`** (`2.20`) | `183.3 tok/s` (`1.92`) | `30.2 ms` | **1.28×** |
| `rag_qa_4k` | `178.7 tok/s` (`2.83`) | `278.4 tok/s` (`2.71`) | **`494.6 tok/s`** (`5.71`) | `369.3 ms` | **2.77×** |
| **Mean / Geomean** | `177.9` / `177.1 tok/s` (`2.41`) | `266.0` / `264.2 tok/s` (`2.42`) | **`340.0` / `316.1 tok/s`** (`3.65`) | **`87.8 ms`** | **1.91× (1.78× geo)** |

### 1d. Serving Concurrency (`ISL ~1K`, `OSL=256`, unique prompts) & 8K Prefix Cache

| Workload | SGLang (`user TG` / `agg TG`) | **`amperegen` DFlash2 `b=8` `c8192` (`user` / `agg`)** | Winner |
|---|---:|---:|---|
| `C=1` | `175.8` / `158.6 tok/s` | **`460.5` / `384.4 tok/s`** (`110 ms` TTFT) | `amperegen` **2.62× user / 2.42× agg** |
| `C=2` | `168.6` / `286.7 tok/s` | **`271.7` / `438.0 tok/s`** (`166 ms` TTFT p50) | `amperegen` **1.61× user / 1.53× agg** |
| `C=4` | `144.6` / `450.9 tok/s` | **`193.5` / `559.0 tok/s`** (`324 ms` TTFT p50) | `amperegen` **1.34× user / 1.24× agg** |
| `C=8` | `107.3` / **`623.8 tok/s`** | **`128.9`** / `542.1 tok/s` (`554.2` @ `c4096`) | `amperegen` **1.20× user** / SGLang 1.13× agg |
| **8K Cold Turn 1** | `943.9 ms` (`8,873` PP, `200.4` TG) | **`825.1 ms` (`10,148` PP, `399.6` TG)** | `amperegen` **1.14× PP / 1.99× TG** |
| **8K Warm Turn 2** | `974.6 ms` (`0.97×`, `152.5` TG) | **`102.0 ms` (`8.09×`, `88.0K` eff PP, `267.9` TG)** | `amperegen` **9.55× warm TTFT / 1.76× TG** |

- **Lossless target parity:** Both `--test-qwen4-mtp` (`8.82 ms/step` graphed `b=4`) and `--test-qwen4-dflash` (`10.06 ms/step` graphed `b=8`) match greedy `q=1` (`154–163 tok/s`, `5.96 ms/step` graphed) **bit-for-bit**: **128/128** short dense tokens and **48/48** long sparse tokens (`ctx > 2051`).
- **Prefill architecture (`--profile-qwen4-prefill` = `11,720 tok/s` @ 4K, `11,298 tok/s` @ 8K standalone):** Achieved via (1) 2D-tiled vectorized GDN conv1d (`12–13×` faster), (2) 100%-GPU grouped NVFP4 Tensor Core MoE prefill (`W13+SwiGLU` dual-N16/warp + `W2` `cp.async` 2-stage pipeline, eliminating 40 host syncs + ~51K expert launches and freeing ~372 MB workspace VRAM), (3) 6-op native FP16 `fp8x4_to_f16x2_raw` dequant + `BQ=16` union-bitmask sparse QSA attention, and (4) fused HC norm/inject + vectorized GDN chunk-state staging.

---

## 2. Qwen3.8-27B-FP8 + DFlash2 vs SGLang 0.5.20 (`sm_80`)

Measured end-to-end on the same **CMP 170HX 64GB** serving `Qwen3.8-27B-FP8` + `Qwen3.8-27B-DFlash2` against a live **SGLang 0.5.20** server.

| Workload (OpenAI HTTP/SSE) | SGLang 0.5.20 (`b=6`) | `amperegen` (`b=8`, HTTP/SSE) | `amperegen` (`b=6`, core suite) | Speedup vs SGLang |
|---|---:|---:|---:|---:|
| **Warm startup to `/health`** (page cache hot) | `33.65 s` (`13.0 s` load) | **`20.32 s`** (`16.1 s` load) | **`16.09 s`** load | **1.66× faster** |
| **Usable FP8 KV Cache Pool** | `200,211` tokens | **`589,824` tokens** (`59.3 GiB`) | — | **2.95× capacity** |
| **Max Concurrent Requests** | `7` (capped by SGLang) | **`16`** (verified, 0 OOM) | — | **2.3× concurrency** |
| `short_code` (26→256) TTFT | `0.310 s` | **`0.056 s`** | `0.167 s` | **5.5× faster TTFT** |
| `short_code` (26→256) Decode | `105.35 tok/s` | **`113.04 tok/s`** | **`128.86 tok/s`** | **+7.3% (`+22.3%` @ `b=6`)** |
| `short_math` (34→256) TTFT | `0.130 s` | **`0.083 s`** | `0.164 s` | **1.57× faster TTFT** |
| `short_math` (34→256) Decode | `135.87 tok/s` | **`166.57–192.08 tok/s`** | `162.84 tok/s` | **+22.6% to +41.4%** |
| `short_tech` (42→337) TTFT | `0.131 s` | **`0.087 s`** | `0.166 s` | **1.51× faster TTFT** |
| `short_tech` (42→337) Decode | `102.29 tok/s` | **`106.68–121.86 tok/s`** | `115.79 tok/s` | **+4.3% to +19.1%** |
| `chat_short` (54→512) Decode | `75.24 tok/s` | **`94.22 tok/s`** | `87.26 tok/s` | **+25.2% faster** |
| `chat_8k` (13.7K→512) TTFT | `8.080 s` | **`6.485 s`** | **`6.404 s`** | **1.25× faster TTFT** |
| `chat_8k` (13.7K→512) Decode | `75.68 tok/s` | **`89.65–92.21 tok/s`** | **`90.09 tok/s`** | **+18.5% to +21.8%** |
| `true_32k_ctx` (32.9K→512) TTFT | — | **`18.055 s`** | — | — |
| `true_32k_ctx` (32.9K→512) Decode | `~75.0 tok/s` | **`88.78 tok/s`** | — | **+18.4% faster** |
| `chat_32k` (55.0K→512) TTFT | `39.012 s` | `43.425 s` (`36.43 s` cool) | **`36.329 s`** | **1.07× faster cool** |
| `chat_32k` (55.0K→512) Decode | `74.96 tok/s` | `71.94–74.16 tok/s` | **`75.82 tok/s`** | **Parity at 55K ctx** |
| `batch4_1k` (4× 1K→256) Mean TTFT | `4.905 s` | **`1.532 s`** | — | **3.20× faster TTFT** |
| `batch4_1k` (4× 1K→256) Wall | `8.608 s` | **`7.032 s`** | — | **1.22× faster** |
| `batch4_1k` (4× 1K→256) Agg tok/s | `118.96 tok/s` | **`145.62 tok/s`** | — | **+22.4% faster** |
| `batch16_1k` (16× 1K→256) Agg tok/s | N/A (capped at 7) | **`178.81 tok/s`** (`255.9` peak) | — | **2.3× concurrency** |
| `200K_context` (199,998 tokens) | Supported | **PASS** (`59.8 GiB`, 0 OOM) | — | **Verified** |

---

## 2b. Qwen3.8 Weight Plugin Comparison: Official FP8 vs RedHatAI INT4 (`b=8`, HTTP/SSE)

Measured live on the same CMP 170HX 64GB serving `Qwen/Qwen3.8-27B-FP8` (`qwen_fp8`) vs `RedHatAI/Qwen3.8-27B-INT4` (`redhat_int4`) with `Qwen/Qwen3.8-27B-DFlash2`:

| Metric | `qwen_fp8` (W8A16 block-128) | `redhat_int4` (W4A16 group-128) | Delta |
|---|---:|---:|---:|
| **Target Weights VRAM** (incl. FP8 draft `lm_head`) | `30.75 GB` | **`18.95 GB`** | **-11.80 GB (-38%)** |
| **Step Latency** (`b=8`, CUDA Graph) | `~30.0 ms` | **`~23.7 ms`** | **1.27× faster** |
| `code_512` (no-think) Decode | `145.1 tok/s` | **`161.9 tok/s`** | **+11.6%** |
| `math_think` Decode | `166.6 tok/s` | **`216.2 tok/s`** | **+29.8%** |
| `tool_call` Decode | `224.6 tok/s` | **`254.1 tok/s`** | **+13.1%** |
| 8K Cold Prefill (PP) | `~2,260 tok/s` | **`2,394.1 tok/s`** | **+5.9%** |
| Exact Prefix-Cache Hit Restore | `~0.20 ms` | **`0.20 ms`** | Parity |

---

## 3. Qwen3.8-27B Per-Step Latency Breakdown (`amperegen_test --suite`)

Measured via `cudaEvent` on CMP 170HX (unthrottled, 0x0):

| Config | Draft (5L + FP8 `lm_head` + Selector) | Target (64L + BF16 `lm_head`) | Accept | GDN Commit | Draft KV | **Total Step** |
|---|---:|---:|---:|---:|---:|---:|
| `ctx=128, b=6` | `3.72 ms` | `25.56 ms` | `0.06 ms` | `0.26 ms` | `0.25 ms` | **`29.84 ms`** (`28.7 ms` graphed) |
| `ctx=32768, b=6` | `3.81 ms` | `28.40 ms` | `0.06 ms` | `0.54 ms` | `0.25 ms` | **`33.06 ms`** |
| `ctx=32768, b=8` | `3.84 ms` | `29.05 ms` | `0.06 ms` | `0.66 ms` | `0.25 ms` | **`33.87 ms`** |

- Notice `draft` attention overhead for 2,048 sliding-window tokens across 5 layers is only **`+0.09 ms`** (Tensor Core Split-K=16).
- Notice `target` attention overhead for 32,768 FP8 KV tokens across 16 full-attention layers is only **`+2.84 ms`** (GQA-6× Tensor Core `ldmatrix` + bitwise FP8 unpack + `exp2f`).

---

## 4. Numerical & Functional Verification

### Stage-1 Per-Layer Numerics (`T=150`, 3-chunk GDN + Full-Attn vs pure-PyTorch reference)
- `L0_GDN_prefill_out`: `rel_L2 = 0.00144`, `max_abs = 0.12500`, `nan = 0` (**PASS**)
- `L0_GDN_prefill_ssm`: `rel_L2 = 0.00436`, `max_abs = 0.25000`, `nan = 0` (**PASS**)
- `L0_GDN_prefill_conv`: `rel_L2 = 0.00018`, `max_abs = 0.06250`, `nan = 0` (**PASS**)
- `L0_GDN_decode_out`: `rel_L2 = 0.00166`, `max_abs = 0.12500`, `nan = 0` (**PASS**)
- `L3_Attn_prefill_out`: `rel_L2 = 0.00184`, `max_abs = 0.12500`, `nan = 0` (**PASS**)
- `L3_Attn_verify6_out`: `rel_L2 = 0.00134`, `max_abs = 0.00391`, `nan = 0` (**PASS**)

### Production OpenAI Server Checks
- `/health`, `/v1/models`, `/metrics` (Prometheus + SGLang-compatible aliases), `/get_server_info`: **PASS**
- Empty `messages` → HTTP 400; `max_tokens=1`; custom `stop` strings; `Transfer-Encoding: chunked` POST: **PASS**
- Deterministic fixed-seed speculative sampling (`temperature=1.0, top_k=20, top_p=0.95, seed=424242`): **72.64 tok/s**, bit-identical across reruns (**PASS**)
- Streaming Qwen3 `<think>...</think>` reasoning split (`delta.reasoning_content` / `delta.content`): **PASS**
- Streaming & non-streaming `qwen3_coder` XML tool-call parsing (JSON Schema typed args, multi-turn tool response loop, `tool_choice`): **PASS**
- Mid-stream client disconnect + KV/slot leak check (`running_requests=0`, `kv_cache_usage_ratio=0`): **PASS**
- 200K-token single-request context (`199,998` tokens) + 16 concurrent requests (`batch16_1k`): **PASS** (0 OOM)
- Clean `SIGTERM` shutdown: **PASS**

---

## 5. Key Architectural Wins Over SGLang on `sm_80`

1. **Warp-MMA Packed Tensor Core NVFP4 MoE & Fused Qwen4 Decode Pipeline** (`cpp/kernels/qwen4_moe.cu`, `cpp/kernels/qwen4_hc_ple.cu`): Pre-packs NVFP4 weights and FP8 group-16 scales into MMA-lane layouts at load time (`W_packed`/`S_packed`), exploits a load-time-proven `ALL_NORMAL_SCALES` SIMD `PRMT+SHL+IADD3` decode fastpath (with exact LUT fallback for layers containing subnormals), fuses `w_route_sh + topk8 + grouper`, `sh_down + sum8`, 1-row/CTA `260×256` HC, and single-launch `B=1` INT4 `draft_lm_head + argmax + commit` — cutting Qwen4 MTP `b=4` step time to `8.82 ms` (`264–332 tok/s`) with 100% lossless target verification.
2. **Curated `sm_80` Weight-Only Tensor Core GEMMs** (`cpp/weights/qwen_fp8/gemm.cu`, `cpp/weights/redhat_int4/gemm.cu`): Exploits bitwise FP8→BF16 unpacking (`fp8 * 2^-120` fused with pre-scaled `scale_inv * 2^120` in a single `__hmul2`) and `lop3` INT4→BF16 unpacking with hoisted group-128 FP32 scaling, 3-stage `cp.async` with hardware zero-fill, 2× N-tile/warp, and `M_TILES ∈ {1, 2, 4}` covering up to `M=64`. For `M > 64`, 256-byte coalesced shared-memory dequant feeds cuBLAS BF16 Tensor Cores (~188 TFLOPS).
3. **GQA-6× / QSA Packed Tensor Core FP8 Paged FlashDecoding & FlashAttention-2** (`cpp/kernels/flash_attn.cu`, `cpp/kernels/qwen4_qsa.cu`): Packs Q-heads × verify tokens per KV-head in one pass using `ldmatrix.x4` / `ldmatrix.x4.trans`, XOR-swizzled bank-conflict-free shared memory, register-resident online softmax with single-cycle `exp2f`, and fast bitwise FP8 KV unpack (zero `sm_80` software FP8 casts).
4. **Tensor Core Chunk-64 WY Gated DeltaNet Prefill & Replay-Commit Verify** (`cpp/kernels/gdn_kernels.cu`, `cpp/kernels/qwen4_gdn.cu`): All three WY prefill stages run on `mma.m16n8k16`; speculative verify avoids allocating multi-GB intermediate SSM states by replaying only `commit_lens[b]` accepted steps across all GDN layers in a minimal launch sequence (~0.3–0.6 ms).
5. **Full Single-CUDA-Graph Speculative Loop & Zero-Python Direct `mmap` Loader** (`cpp/scheduler/scheduler.cpp`, `cpp/loader/`, `cpp/server/`): Captures draft proposals, target verification, and state commits inside one CUDA Graph per batch size; boots Qwen4-35B-A3B-NVFP4 + MTP in **~16s** (vs **96–102s** warm for SGLang) with native `pcre2`+`utf8proc` tokenization and `minja` Jinja chat templates in-process.
