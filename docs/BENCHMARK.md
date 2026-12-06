# `amperegen` Benchmark Report (CMP 170HX 64GB, `sm_80`)

Measured end-to-end over live OpenAI HTTP/SSE on an **NVIDIA CMP 170HX 64GB** (GA100 `sm_80`, 70 SMs, 32 MB L2, 1,493–1,651 GB/s HBM2e, **210 W power cap**), apples-to-apples against **SGLang** on the exact same machine and GPU.

---

## 1. Qwen4-35B-A3B-NVFP4 + DFlash2 (`b=8`) vs SGLang v1 (`sm_80`)

Measured apples-to-apples with `tools/bench_standard.py --preset standard` (`temperature=0.0`, OpenAI `/v1/chat/completions` SSE) on the exact same **`RadixArk/Qwen4-35B-A3B-NVFP4`** target, exact same **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`b=8`) draft, same **CMP 170HX 64GB (210W)**, and same pinned CPU PLE N-gram offload (`--ple-offload cpu` / `--ple-offload-embedding`):

- **Note on SGLang v1.0 & `sm_80`:** Tagged `sglang v1.0.0` (and `main`) only register `qwen4_exp` and fail with `KeyError: 'qwen4_moe'`. SGLang's **`qwen4` branch** (`b69214f3`, built on the exact `v1.0.0` stack: `torch 2.14.1`, `flashinfer 0.7.4`, `sglang-kernel 0.4.11`) supports `qwen4_moe` + `dflash_worker_v2`. On `sm_80`, it runs with `--moe-runner-backend marlin --fp4-gemm-backend marlin --cuda-graph-backend-prefill disabled --mem-fraction-static 0.85 --disable-radix-cache` plus two minimal `sm_80` compatibility patches (uint8 FP8 pinned-PLE decode in `qwen4_exp.py` and the 1-line `sparse_gqa_packed_decode_triton` fallback in `qwen_sparse_attn_backend.py`). SGLang was pre-warmed prior to timing; for fairness, `pp4K` and `pp16K` below report SGLang's warm non-JIT trials (`400.6 ms` and `1,646.8 ms`).
- **Built-in MTP (`b=4`) reference:** Without an external draft checkpoint, `amperegen`'s built-in 1-layer QSA+MoE MTP (`b=4`) achieves **266.0 mean / 264.2 geomean / 331.6 peak tok/s** (**1.49× faster** than SGLang Day-0's **177.9 mean / 177.1 geomean / 198.0 peak tok/s** on the same MTP `b=4`).

### 1a. Apples-to-Apples Summary (`DFlash2 b=8` vs `DFlash2 b=8`)

| Metric | SGLang v1 (`qwen4`, DFlash2 `b=8`) | **`amperegen` (`DFlash2 b=8`, `c8192`)** | `amperegen` vs SGLang |
|---|---:|---:|---:|
| **Out-of-the-box `sm_80` support** | Needs `qwen4` branch + 2 `sm_80` patches + ~12 min cold JIT | **Works out-of-the-box** (zero Python, zero JIT) | — |
| **Warm startup to `/health`** | `120 s` | **`~18 s`** | **6.7× faster** |
| **Usable KV Cache Pool** | `803,456` tokens (BF16 @ 85% VRAM) | **`2,368,544` tokens** (FP8 + compressed idx K) | **2.95× larger** |
| **Speculative Step Latency (`b=8`)** | `15.7–17.1 ms/step` | **`10.1–11.1 ms/step`** | **1.55× faster/step** |
| **Cold Prefill (`pp512` / `pp4K` / `pp8K`)** | `3,417` / `10,369`* / `10,817 tok/s` | **`7,376`† / `11,350` / `11,186 tok/s`** | **2.16× / 1.09× / 1.03×** |
| **6-Domain Mean / Geomean Decode (`tg=256`)** | `251.0` / `238.6 tok/s` | **`340.0` / `316.1 tok/s`** (`τ=3.65`) | **1.35× mean / 1.32× geo** |
| **Peak Decode (`math` / `rag_qa_4k`)** | `381.3` / `343.6 tok/s` | **`550.3`† / `494.6 tok/s`** | **1.44× / 1.44× faster** |
| **32K-Context Decode (`pp32K_tg128`)** | `191.7 tok/s` | **`302.0–332.4 tok/s`** | **1.58–1.73× faster** |
| **8K Multi-Turn Warm Prefix TTFT** | `940.7 ms` (`--disable-radix-cache`) | **`101.7–102.0 ms`** (`88.2K` eff PP, **8.3×**) | **9.22× lower TTFT** |
| **Serving Concurrency (`C=4` / `C=8` agg)** | `525.7` / **`697.6 tok/s`** | **`559.0`** / `554.2`† `tok/s` | **`C=4` 1.06×** / SGLang `C=8` 1.26× |

*\*SGLang warm non-JIT trial on `pp4K` (`400.6 ms`) and `pp16K` (`1,646.8 ms`); raw 2-run averages including mid-run Triton specialization were `6,224 tok/s` (`1,196 ms`) and `9,047 tok/s` (`1,832 ms`).*
*†`c4096` run recorded `7,376 tok/s` (`64.1 ms`) on `pp512`, `550.3 tok/s` on `math`, `332.4 tok/s` on `pp32K`, `101.7 ms` warm TTFT, and `554.2 tok/s` at `C=8`; `c8192` recorded `7,165` (`66.5 ms`), `545.1`, `302.0`, `102.0 ms`, and `542.1 tok/s` respectively.*

### 1b. Context-Depth Sweep (Cold Prefill + Decode, `tg=128`, 2 runs/depth)

| Case | SGLang v1 PP (TTFT) | **`amperegen` `c8192` PP (TTFT)** | PP Speedup | SGLang v1 DFlash2 TG | **`amperegen` DFlash2 TG** | TG Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `pp512_tg128` | `3,417` (`138.5 ms`) | **`7,165`** (`66.5 ms`; `7,376` @ `c4096`) | **2.10–2.16×** | `308.8 tok/s` | **`367.6–376.0 tok/s`** | **1.19–1.22×** |
| `pp4K_tg128` | `10,369`* (`400.6 ms`) | **`11,350`** (`365.5 ms`) | **1.09×** | `245.5 tok/s` | **`319.0–349.9 tok/s`** | **1.30–1.43×** |
| `pp8K_tg128` | `10,817` (`754.9 ms`) | **`11,186`** (`729.9 ms`) | **1.03×** | `192.3 tok/s` | **`268.3–270.7 tok/s`** | **1.39–1.41×** |
| `pp16K_tg128` | `9,964`* (`1,647 ms`) | **`10,189`** (`1,610 ms`) | **1.02×** | `173.6 tok/s` | **`259.0–286.4 tok/s`** | **1.49–1.65×** |
| `pp32K_tg128` | **`9,969`** (`3,303 ms`) | `9,463` (`3,479 ms`) | `0.95×` | `191.7 tok/s` | **`302.0–332.4 tok/s`** | **1.58–1.73×** |

### 1c. 6-Domain Speculative Decode Mix (`tg=256`, `temperature=0.0`)

| Domain | SGLang v1 DFlash2 `b=8` | **`amperegen` DFlash2 `b=8` (`τ`)** | Speedup (DFlash2) | `amperegen` MTP `b=4` (`τ`) | `amperegen` TTFT |
|---|---:|---:|---:|---:|---:|
| `code` | `192.2 tok/s` | **`275.6 tok/s`** (`2.88`) | **1.43×** | `253.2` (`2.27`) | `29.5 ms` |
| `math` | `381.3 tok/s` | **`545.1 tok/s`** (`5.69`) | **1.43×** | `331.6` (`2.93`) | `35.9 ms` |
| `json` | `208.0 tok/s` | **`264.7 tok/s`** (`2.77`) | **1.27×** | `249.7` (`2.25`) | `31.7 ms` |
| `reasoning` | `222.3 tok/s` | **`276.8 tok/s`** (`2.91`) | **1.24×** | `237.0` (`2.13`) | `30.4 ms` |
| `prose` | `158.3 tok/s` | **`183.3 tok/s`** (`1.92`) | **1.16×** | `245.8` (`2.20`) | `30.2 ms` |
| `rag_qa_4k` | `343.6 tok/s` | **`494.6 tok/s`** (`5.71`, 280/280 ch parity) | **1.44×** | `278.4` (`2.71`) | `369.3 ms` |
| **Mean / Geomean** | `251.0` / `238.6 tok/s` | **`340.0` / `316.1 tok/s`** (`3.65`) | **1.35× / 1.32×** | `266.0` / `264.2` | **`87.8 ms`** |

### 1d. Serving Concurrency (`ISL ~1K`, `OSL=256`, unique prompts) & 8K Prefix Cache

| Workload | SGLang v1 DFlash2 (`user` / `agg`) | **`amperegen` DFlash2 `c8192` (`user` / `agg`)** | Winner |
|---|---:|---:|---|
| `C=1` | `340.4` / `284.5 tok/s` (`149 ms` TTFT) | **`460.5` / `384.4 tok/s`** (`110 ms` TTFT) | `amperegen` **1.35× user / 1.35× agg** |
| `C=2` | `228.9` / `322.0 tok/s` (`406 ms` TTFT p50) | **`271.7` / `438.0 tok/s`** (`166 ms` TTFT p50) | `amperegen` **1.19× user / 1.36× agg** |
| `C=4` | `201.3` / `525.7 tok/s` (`360 ms` TTFT p50) | `193.5` / **`559.0 tok/s`** (`324 ms` TTFT p50) | `amperegen` **1.06× agg / lower TTFT** |
| `C=8` | **`151.1` / `697.6 tok/s`** (`735 ms` TTFT p50) | `128.9` / `542.1 tok/s` (`554.2` @ `c4096`) | SGLang **1.26× agg** |
| **8K Cold Turn 1** | `900.2 ms` (`9,304` PP, `220.6` TG) | **`825.1 ms` (`10,148` PP, `399.6` TG)** | `amperegen` **1.09× PP / 1.81× TG** |
| **8K Warm Turn 2** | `940.7 ms` (`0.96×`, `178.4` TG) | **`102.0 ms` (`8.09×`, `88.0K` eff PP, `267.9` TG)** | `amperegen` **9.22× warm TTFT / 1.50× TG** |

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
