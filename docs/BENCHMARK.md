# `amperegen` Benchmark Report (CMP 170HX 64GB `sm_80` & RTX 4090 24GB `sm_89`)

Measured end-to-end over live OpenAI HTTP/SSE using `tools/bench_standard.py --preset standard` (`temperature=0.0`), apples-to-apples against **SGLang 1.0.0** on an **NVIDIA CMP 170HX 64GB** (GA100 `sm_80`, 70 SMs, 32 MB L2, 1,493–1,651 GB/s HBM2e, **210 W power cap**), plus a live **24 GB consumer GPU** run on an **NVIDIA GeForce RTX 4090 24GB** (`sm_89`).

---

## 1. Qwen4-35B-A3B-NVFP4 + DFlash2 (`b=8`): `amperegen v0.3.2` vs SGLang 1.0.0 (`sm_80`)

Measured apples-to-apples (`2026-12-11`) with `tools/bench_standard.py --preset standard` (`temperature=0.0`, OpenAI `/v1/chat/completions` SSE) on the exact same **`RadixArk/Qwen4-35B-A3B-NVFP4`** target, exact same **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`b=8`) draft, same **CMP 170HX 64GB (210W)**, and pinned CPU PLE N-gram offload (`--ple-offload cpu` / `--ple-offload-embedding`):

- **Note on SGLang 1.0.0 & `sm_80`:** Tagged PyPI `sglang 1.0.0` (Dec 4) still only registers `qwen4_exp` and fails with `KeyError: 'qwen4_moe'`. We therefore ran SGLang's latest official **`qwen4` branch** (`a790f5c`, Dec 10) on top of the `sglang 1.0.0` runtime stack (`torch 2.14.1+cu130`, `flashinfer 0.7.4`, `sglang-kernel 0.4.11`, `transformers 5.19.0`) with `--trust-remote-code --speculative-algorithm DFLASH --speculative-dflash-block-size 8 --ple-offload-embedding --ple-offload-backend pinned --moe-runner-backend marlin --fp4-gemm-backend marlin --cuda-graph-backend-prefill disabled --mem-fraction-static 0.85` (radix cache **enabled**) plus the two minimal `sm_80` compatibility patches (uint8 FP8 pinned-PLE decode in `qwen4_exp.py` and the 1-line `sparse_gqa_packed_decode_triton` fallback in `qwen_sparse_attn_backend.py`). SGLang was explicitly pre-warmed across 512–16K prompt lengths prior to timing so zero Triton/FlashInfer JIT compilation leaked into the benchmark.
- **`amperegen v0.3.2` config:** `--ple-offload cpu --dense-fp8 on --context-length 524288 --max-running-requests 16 --chunked-prefill-size 8192 --block-size 8 --kv-pool-gb 12 --prefix-cache-slots 16` (`40.9 GiB` VRAM, `1.18M` FP8 KV tokens; raising `--kv-pool-gb 24 --prefix-cache-slots 48` yields `2.37M` KV tokens).
- **Built-in MTP (`b=4`) reference:** Without an external draft checkpoint, `amperegen`'s built-in 1-layer QSA+MoE MTP (`b=4`) achieves **266.0 mean / 264.2 geomean / 331.6 peak tok/s** (**1.49× faster** than SGLang Day-0's **177.9 mean / 177.1 geomean / 198.0 peak tok/s** on the same MTP `b=4`).

### 1a. Apples-to-Apples Summary (`DFlash2 b=8` vs `DFlash2 b=8`)

| Metric | SGLang 1.0.0 (`qwen4 a790f5c`, radix ON) | **`amperegen v0.3.2` (`--dense-fp8 on`, 512K ctx)** | `amperegen` vs SGLang |
|---|---:|---:|---:|
| **Out-of-the-box `sm_80` support** | Needs `qwen4` branch + 2 `sm_80` patches + ~10 min cold JIT | **Works out-of-the-box** (single binary, zero JIT) | — |
| **Warm startup to `/health`** | `~55 s` weights + CUDA graph capture | **`~16 s`** | **~3.5×+ faster** |
| **Total VRAM / Usable KV Pool** | `59.1 GiB` / `633,024` tokens (BF16 KV) | **`40.9 GiB` / `1,184,272` tokens** (FP8 KV; `2.37M` @ 24 GB KV) | **-18.2 GiB / 1.87× KV** |
| **Speculative Step Latency (`b=8`)** | `~14–16 ms/step` | **`9.80 ms/step`** graphed (`8.61 ms` target verify) | **~1.5× faster/step** |
| **Cold Prefill (`pp512` / `pp4K` / `pp8K`)** | `2,020` / `10,378` / `10,838 tok/s` | **`7,328` / `12,034` / `11,948 tok/s`** | **3.63× / 1.16× / 1.10×** |
| **6-Domain Mean / Geomean Decode (`tg=256`)** | `235.6` / `228.8 tok/s` | **`348.9` / `334.0 tok/s`** (`τ=3.64`) | **1.48× mean / 1.46× geo** |
| **Peak Decode (`math` / `rag_qa_4k` / `C=1`)** | `313.3` / `317.1` / `334.7 tok/s` | **`518.6` / `470.5` / `527.1 tok/s`** | **1.66× / 1.48× / 1.57×** |
| **32K-Context Decode (`pp32K_tg128`)** | `203.8 tok/s` | **`318.4 tok/s`** (`τ=3.62`) | **1.56× faster** |
| **8K Multi-Turn Warm Prefix TTFT** | `931.4 ms` (`0.96×`, radix miss) | **`98.8 ms`** (`90.8K` eff PP, **7.85×**) | **9.43× lower TTFT** |
| **Serving Concurrency (`C=1` / `C=2` agg)** | `279.6` / `240.2 tok/s` | **`413.7` / `429.6 tok/s`** | **1.48× / 1.79× faster** |
| **Serving Concurrency (`C=4` / `C=8` agg)** | **`596.3` / `714.1 tok/s`** | `534.2` / `541.3 tok/s` | SGLang **1.12× / 1.32×** |

### 1b. Context-Depth Sweep (Cold Prefill + Decode, `tg=128`, 2 runs/depth)

| Case | SGLang 1.0.0 PP (TTFT) | **`amperegen v0.3.2` PP (TTFT)** | PP Speedup | SGLang 1.0.0 TG | **`amperegen v0.3.2` TG (`τ`)** | TG Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `pp512_tg128` | `2,020` (`315 ms`) | **`7,328`** (`65.0 ms`) | **3.63×** | `271.4 tok/s` | **`494.2 tok/s`** (`5.25`) | **1.82×** |
| `pp4K_tg128` | `10,378` (`400 ms`) | **`12,034`** (`344.7 ms`) | **1.16×** | `220.4 tok/s` | **`327.1 tok/s`** (`3.70`) | **1.48×** |
| `pp8K_tg128` | `10,838` (`753 ms`) | **`11,948`** (`683.3 ms`) | **1.10×** | `165.5 tok/s` | **`278.2 tok/s`** (`3.10`) | **1.68×** |
| `pp16K_tg128` | `9,403` (`1,751 ms`) | **`10,787`** (`1,520.7 ms`) | **1.15×** | `182.9 tok/s` | **`246.9 tok/s`** (`2.72`) | **1.35×** |
| `pp32K_tg128` | `9,758` (`3,381 ms`) | **`9,992`** (`3,294.3 ms`) | **1.02×** | `203.8 tok/s` | **`318.4 tok/s`** (`3.62`) | **1.56×** |

### 1c. 6-Domain Speculative Decode Mix (`tg=256`, `temperature=0.0`)

| Domain | SGLang 1.0.0 DFlash2 `b=8` | **`amperegen v0.3.2` DFlash2 `b=8` (`τ`)** | Speedup (DFlash2) | `amperegen` MTP `b=4` (`τ`) | `amperegen` TTFT |
|---|---:|---:|---:|---:|---:|
| `code` | `202.7 tok/s` | **`298.3 tok/s`** (`3.01`) | **1.47×** | `253.2` (`2.27`) | `148.3 ms` |
| `math` | `313.3 tok/s` | **`518.6 tok/s`** (`5.29`) | **1.66×** | `331.6` (`2.93`) | `36.8 ms` |
| `json` | `176.7 tok/s` | **`291.3 tok/s`** (`2.95`) | **1.65×** | `249.7` (`2.25`) | `35.5 ms` |
| `reasoning` | `225.2 tok/s` | **`284.1 tok/s`** (`2.93`) | **1.26×** | `237.0` (`2.13`) | `33.9 ms` |
| `prose` | `178.8 tok/s` | **`230.5 tok/s`** (`2.32`) | **1.29×** | `245.8` (`2.20`) | `33.2 ms` |
| `rag_qa_4k` | `317.1 tok/s` | **`470.5 tok/s`** (`5.35`) | **1.48×** | `278.4` (`2.71`) | `344.4 ms` |
| **Mean / Geomean** | `235.6` / `228.8 tok/s` | **`348.9` / `334.0 tok/s`** (`3.64`) | **1.48× / 1.46×** | `266.0` / `264.2` | **`105.3 ms`** |

### 1d. Serving Concurrency (`ISL ~1K`, `OSL=256`, unique prompts) & 8K Prefix Cache

| Workload | SGLang 1.0.0 DFlash2 (`user` / `agg`) | **`amperegen v0.3.2` DFlash2 (`user` / `agg`)** | Winner |
|---|---:|---:|---|
| `C=1` | `334.7` / `279.6 tok/s` (`152 ms` TTFT) | **`527.1` / `413.7 tok/s`** (`104 ms` TTFT) | `amperegen` **1.57× user / 1.48× agg** |
| `C=2` | `268.8` / `240.2 tok/s` (`1,119 ms` TTFT p50) | `257.8` / **`429.6 tok/s`** (`157 ms` TTFT p50) | `amperegen` **1.79× agg / 7.1× lower TTFT** |
| `C=4` | **`206.2` / `596.3 tok/s`** (`438 ms` TTFT p50) | `168.1` / `534.2 tok/s` (`306 ms` TTFT p50) | SGLang **1.12× agg** / `amperegen` **1.43× lower TTFT** |
| `C=8` | **`140.8` / `714.1 tok/s`** (`729 ms` TTFT p50) | `125.8` / `541.3 tok/s` (`789 ms` TTFT p50) | SGLang **1.32× agg** |
| **8K Cold Turn 1** | `890.3 ms` (`9,409` PP, `263.2` TG) | **`775.7 ms` (`10,794` PP, `413.9` TG)** | `amperegen` **1.15× PP / 1.57× TG** |
| **8K Warm Turn 2** | `931.4 ms` (`0.96×`, `185.2` TG) | **`98.8 ms` (`7.85×`, `90.8K` eff PP, `253.0` TG)** | `amperegen` **9.43× warm TTFT / 1.37× TG** |

- **Lossless target parity:** Both `--test-qwen4-mtp` (`8.82 ms/step` graphed `b=4`) and `--test-qwen4-dflash` (`9.80 ms/step` graphed `b=8` with `--dense-fp8 on`; `10.13 ms/step` BF16 dense) match greedy `q=1` (`170.6 tok/s` / `5.86 ms` FP8 dense; `159.6 tok/s` / `6.27 ms` BF16 dense) **bit-for-bit**: **256/256** short dense tokens and **48/48** long sparse tokens (`ctx > 2051`).
- **Prefill architecture (`--profile-qwen4-prefill` = `12,844 tok/s` BF16 / `12,107 tok/s` FP8 @ 4K standalone):** Achieved via (1) 2D-tiled vectorized GDN conv1d (`12–13×` faster), (2) 100%-GPU grouped NVFP4 Tensor Core MoE prefill (`W13+SwiGLU` dual-N16/warp + `W2` `cp.async` 2-stage pipeline, eliminating 40 host syncs + ~51K expert launches), (3) 6-op native FP16 `fp8x4_to_f16x2_raw` dequant + `BQ=16` union-bitmask sparse QSA attention, and (4) fused HC norm/inject + vectorized GDN chunk-state staging.

### 1e. Single 24 GB Consumer GPU: RTX 4090 (`sm_89`, `23.52 GiB` usable)

Official `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`b=8`) launched with **zero manual memory flags** (`--context-length 131072`, `temperature=0.0`, thinking off). `amperegen v0.3.2` automatically enables `--ple-offload cpu`, `--embed-offload cpu`, `--dense-fp8 on` (`20.97 GB` / `19.53 GiB` main weights), shared FP8 draft `lm_head` (`0.00 GB`), and auto-sizes the FP8 KV pool to **`135,696` tokens** (`1.38 GiB`; `--dense-fp8 full` expands auto-sized KV to **`185,040` tokens** / `1.88 GiB`):

| Benchmark (`RTX 4090 24 GB`, `DFlash2 b=8`) | Prompt Toks | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) | Mean `τ` |
|---|---:|---:|---:|---:|---:|
| `math` (domain, `tg=256`) | 143 | — | **756.6** | `1.32` | `6.89` |
| `rag_qa_4k` (domain, `tg=256`) | 4,155 | `13,439` (`309 ms`) | **528.1** | `1.89` | `5.29` |
| `code` (domain, `tg=256`) | 93 | — | **488.5** | `2.05` | `4.54` |
| `json` (domain, `tg=256`) | 125 | — | **449.5** | `2.23` | `4.16` |
| `reasoning` (domain, `tg=256`) | 108 | — | **371.7** | `2.69` | `3.40` |
| `prose` (domain, `tg=256`) | 101 | — | **227.4** | `4.40` | `2.06` |
| **6-Domain Mean / Geomean** | — | — | **470.3 / 441.6** | — | **`4.39`** |
| `pp8K_tg128` (cold depth) | 8,156 | **14,202** (`574 ms`) | **282.2** | `3.54` | `2.70` |
| `pp32K_tg128` (cold depth) | 32,914 | **13,723** (`2.40 s`) | **274.6** | `3.64` | `2.65` |
| **`pp125K` live needle (`91.9%` KV)** | **124,602** | **14,202** (`8.77 s`) | **345.6** | `2.89` | **`4.00`** |
| Concurrency `C=1` / `C=2` (`1K→128`) | 999 | `14,822` (`67 / 101 ms` TTFT) | **232.4 / 327.0 agg** (`265 / 195` user) | — | — |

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

1. **Warp-MMA Packed Tensor Core NVFP4 MoE & Fused Qwen4 Decode Pipeline** (`cpp/kernels/qwen4_moe.cu`, `cpp/kernels/qwen4_hc_ple.cu`): Pre-packs NVFP4 weights and FP8 group-16 scales into MMA-lane layouts at load time (`W_packed`/`S_packed`), exploits a load-time-proven `ALL_NORMAL_SCALES` SIMD `PRMT+SHL+IADD3` decode fastpath (with exact LUT fallback for layers containing subnormals), fuses `w_route_sh + topk8 + grouper`, `sh_down + sum8`, 1-row/CTA `260×256` HC, and single-launch `B=1` INT4/FP8 `draft_lm_head + argmax + commit` — cutting Qwen4 MTP `b=4` step time to `8.82 ms` (`264–332 tok/s`) and DFlash2 `b=8` (`--dense-fp8 on`) to `9.80 ms` (`349–527 tok/s` on CMP 170HX, `470–757 tok/s` on RTX 4090) with 100% lossless target verification.
2. **Curated `sm_80` Weight-Only Tensor Core GEMMs** (`cpp/weights/qwen_fp8/gemm.cu`, `cpp/weights/redhat_int4/gemm.cu`): Exploits bitwise FP8→BF16 unpacking (`fp8 * 2^-120` fused with pre-scaled `scale_inv * 2^120` in a single `__hmul2`) and `lop3` INT4→BF16 unpacking with hoisted group-128 FP32 scaling, 3-stage `cp.async` with hardware zero-fill, 2× N-tile/warp, and `M_TILES ∈ {1, 2, 4}` covering up to `M=64`. For `M > 64`, 256-byte coalesced shared-memory dequant feeds cuBLAS BF16 Tensor Cores (~188 TFLOPS).
3. **GQA-6× / QSA Packed Tensor Core FP8 Paged FlashDecoding & FlashAttention-2** (`cpp/kernels/flash_attn.cu`, `cpp/kernels/qwen4_qsa.cu`): Packs Q-heads × verify tokens per KV-head in one pass using `ldmatrix.x4` / `ldmatrix.x4.trans`, XOR-swizzled bank-conflict-free shared memory, register-resident online softmax with single-cycle `exp2f`, and fast bitwise FP8 KV unpack (zero `sm_80` software FP8 casts).
4. **Tensor Core Chunk-64 WY Gated DeltaNet Prefill & Replay-Commit Verify** (`cpp/kernels/gdn_kernels.cu`, `cpp/kernels/qwen4_gdn.cu`): All three WY prefill stages run on `mma.m16n8k16`; speculative verify avoids allocating multi-GB intermediate SSM states by replaying only `commit_lens[b]` accepted steps across all GDN layers in a minimal launch sequence (~0.3–0.6 ms).
5. **Full Single-CUDA-Graph Speculative Loop & Zero-Python Direct `mmap` Loader** (`cpp/scheduler/scheduler.cpp`, `cpp/loader/`, `cpp/server/`): Captures draft proposals, target verification, and state commits inside one CUDA Graph per batch size; boots Qwen4-35B-A3B-NVFP4 + DFlash2/MTP in **~16s** (vs **~55s+** warm / ~10 min cold JIT for SGLang 1.0.0) with native `pcre2`+`utf8proc` tokenization and `minja` Jinja chat templates in-process.
