# `amperegen` Benchmark Report (CMP 170HX 64GB `sm_80`, RTX 5090 32GB `sm_120`, & RTX 4090 24GB `sm_89`)

Measured end-to-end over live OpenAI HTTP/SSE using `tools/bench_standard.py --preset standard` (`temperature=0.0`), apples-to-apples against **SGLang 1.0.0**, **vLLM 0.35 nightly**, **Strata v0.2.30**, **llama.cpp**, **Tortoise v0.1.4**, and **TensorFold v1.4.2** across an **NVIDIA CMP 170HX 64GB** (GA100 `sm_80`, 210 W), an **NVIDIA GeForce RTX 5090 32GB** (`sm_120`, 600 W), and an **NVIDIA GeForce RTX 4090 24GB** (`sm_89`).

---

## 1. Qwen4-35B-A3B-NVFP4: `amperegen v0.3.2` vs SGLang 1.0.0 vs vLLM 0.35 Nightly (`sm_80`)

Measured apples-to-apples (`2026-12-11`) with `tools/bench_standard.py --preset standard` (`temperature=0.0`, OpenAI `/v1/chat/completions` SSE) on the exact same **`RadixArk/Qwen4-35B-A3B-NVFP4`** target, **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`b=8`) draft (where supported), same **CMP 170HX 64GB (210W)**, and pinned CPU PLE N-gram offload:

- **Note on vLLM 0.35 nightly & `sm_80`:** Tagged PyPI `vllm 0.35.0` (Dec 8) + `transformers 5.25.1` fails on `qwen4_moe` / `Qwen4MoeForConditionalGeneration`. Running official **vLLM nightly `0.35.0rc1.dev803+g68c4247a7`** (Dec 11) + `transformers 5.27.0` (`torch 2.14.0+cu132`, `flashinfer 0.7.6.post1`) works **out-of-the-box on `sm_80` with zero patches**, automatically enabling Marlin NVFP4 MoE, the Dec 10 SM80 CuTe-DSL skinny GEMMs (`PR #73057`), FP8 QSA KV cache (`1.87M` tokens), CPU-offloaded PLE (`EngramConfig`), and prefix caching (`--max-model-len 524288 --gpu-memory-utilization 0.85 --kv-cache-dtype fp8 --enable-prefix-caching`). However, vLLM does **not** yet support DFlash2 on Qwen4 (`NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`), so vLLM was benchmarked with its fastest supported Qwen4 speculative mode: native **MTP `b=4` + `"index_share_for_mtp_iteration": true`**.
- **Note on SGLang 1.0.0 & `sm_80`:** Tagged PyPI `sglang 1.0.0` (Dec 4) only registers `qwen4_exp` and fails with `KeyError: 'qwen4_moe'`. We therefore ran SGLang's latest official **`qwen4` branch** (`a790f5c`, Dec 10) on top of the `sglang 1.0.0` runtime stack (`torch 2.14.1+cu130`, `flashinfer 0.7.4`, `sglang-kernel 0.4.11`, `transformers 5.19.0`) with `--trust-remote-code --speculative-algorithm DFLASH --speculative-dflash-block-size 8 --ple-offload-embedding --ple-offload-backend pinned --moe-runner-backend marlin --fp4-gemm-backend marlin --cuda-graph-backend-prefill disabled --mem-fraction-static 0.85` (radix cache **enabled**) plus the two minimal `sm_80` compatibility patches (uint8 FP8 pinned-PLE decode in `qwen4_exp.py` and the 1-line `sparse_gqa_packed_decode_triton` fallback in `qwen_sparse_attn_backend.py`). Both SGLang and vLLM were explicitly pre-warmed across 512–8K+ prompt lengths prior to timing so zero JIT compilation leaked into the benchmark.
- **`amperegen v0.3.2` config:** `--ple-offload cpu --dense-fp8 on --context-length 524288 --max-running-requests 16 --chunked-prefill-size 8192 --kv-pool-gb 12 --prefix-cache-slots 16` (`40.9 GiB` VRAM with DFlash2 `--block-size 8`, `39.0 GiB` with built-in MTP `b=4`, `1.18M` FP8 KV tokens; raising `--kv-pool-gb 24 --prefix-cache-slots 48` yields `2.37M` KV tokens).

### 1a. 3-Way Summary (`amperegen v0.3.2` vs SGLang 1.0.0 vs vLLM 0.35 Nightly)

| Metric | vLLM 0.35 nightly (`MTP b=4 + idx_share`) | SGLang 1.0.0 (`qwen4 a790f5c`, `DFlash2 b=8`) | **`amperegen v0.3.2`** (`MTP b=4`) | **`amperegen v0.3.2`** (`DFlash2 b=8`) | `amperegen` (`DFlash2`) vs SGLang / vLLM |
|---|---:|---:|---:|---:|---:|
| **Out-of-the-box `sm_80` support** | Yes (nightly, 0 patches) | Needs branch + 2 patches | **Yes (single binary)** | **Yes (single binary)** | — |
| **Warm / Cold startup to `/health`** | `124 s` / `364 s` | `~55 s+` / `~10 min` | **`18 s`** (zero JIT) | **`16 s`** (zero JIT) | **3.5× / 7.8× faster** |
| **Total VRAM / Usable KV Pool** | `53.0 GiB` / **`1.87M` FP8** | `59.1 GiB` / `633K` BF16 | **`39.0 GiB`** / `1.18M` FP8 | **`40.9 GiB`** / `1.18M` FP8 | **-18.2 / -12.1 GiB** |
| **Speculative Step Latency** | `~12.6 ms` (`b=4`) | `~14–16 ms` (`b=8`) | **`~9.2 ms`** (`b=4`) | **`9.80 ms`** (`b=8` graphed) | **~1.5× / 1.3× faster** |
| **Cold Prefill (`pp512` / `pp4K` / `pp8K`)** | `7,081` / `9,333` / `8,885` | `2,020` / `10,378` / `10,838` | **`6,860` / `11,879` / `11,683`** | **`7,328` / `12,034` / `11,948`** | **1.10–3.63× / 1.03–1.34×** |
| **6-Domain Mean / Geo Decode (`tg=256`)** | `201.6` / `200.6` (`τ=2.53`) | `235.6` / `228.8 tok/s` | **`264.9` / `263.2`** (`τ=2.45`) | **`348.9` / `334.0`** (`τ=3.64`) | **1.48× / 1.73× mean** |
| **Peak Decode (`math` / `rag_qa_4k` / `C=1`)** | `232.9` / `214.7` / `208.5` | `313.3` / `317.1` / `334.7` | **`328.5` / `269.2` / `297.0`** | **`518.6` / `470.5` / `527.1`** | **1.48–1.66× / 2.19–2.53×** |
| **32K-Context Decode (`pp32K_tg128`)** | `243.7 tok/s` (`τ=3.15`) | `203.8 tok/s` | **`271.6 tok/s`** (`τ=2.74`) | **`318.4 tok/s`** (`τ=3.62`) | **1.56× / 1.31× faster** |
| **8K Multi-Turn Warm Prefix TTFT** | `318.5 ms` (`2.98×`, 6,528 hit) | `931.4 ms` (`0.96×`, miss) | **`101.2 ms`** (`7.91×`, 8,372 hit) | **`98.8 ms`** (`7.85×`, 8,372 hit) | **9.43× / 3.22× lower** |
| **Serving Concurrency (`C=1` / `C=2` agg)** | `189.4` / `309.5 tok/s` | `279.6` / `240.2 tok/s` | **`264.2` / `400.2 tok/s`** | **`413.7` / `429.6 tok/s`** | **1.48–1.79× / 1.39–2.18×** |
| **Serving Concurrency (`C=4` / `C=8` agg)** | `495.0` / `677.0 tok/s` | **`596.3` / `714.1 tok/s`** | `435.4` / `517.8 tok/s` | **`534.2`** / `541.3 tok/s` | SGLang/vLLM lead at `C=8` |

> **Strict MTP `b=4` vs MTP `b=4`:** With the exact same built-in MTP algorithm (`τ = 2.45` vs `2.53`), `amperegen v0.3.2` beats vLLM nightly's SM80 CuTe-DSL skinny GEMMs + Marlin NVFP4 by **1.31×** on 6-domain decode (`264.9` vs `201.6 tok/s`), **1.41×** on peak `math` (`328.5` vs `232.9 tok/s`), **1.14×–1.31×** on 4K–32K prefill, **3.15×** on 8K warm prefix TTFT (`101.2` vs `318.5 ms`), and **6.9×** on warm boot (`18s` vs `124s`).

### 1b. Context-Depth Sweep (Cold Prefill + Decode, `tg=128`, 2 runs/depth)

| Case | vLLM 0.35 PP (TG) | SGLang 1.0.0 PP (TG) | **`amperegen v0.3.2` MTP PP (TG)** | **`amperegen v0.3.2` DFlash2 PP (TG)** | `amperegen` (`DFlash2`) PP / TG vs Best Other |
|---|---:|---:|---:|---:|---:|
| `pp512_tg128` | `7,081` (`206.6`) | `2,020` (`271.4`) | `6,860` (`289.7`) | **`7,328`** (**`494.2`**) | **1.03× PP / 1.82× TG** |
| `pp4K_tg128` | `9,333` (`205.9`) | `10,378` (`220.4`) | `11,879` (`253.5`) | **`12,034`** (**`327.1`**) | **1.16× PP / 1.48× TG** |
| `pp8K_tg128` | `8,885` (`218.8`) | `10,838` (`165.5`) | `11,683` (`279.6`) | **`11,948`** (**`278.2`**) | **1.10× PP / 1.27× TG** |
| `pp16K_tg128` | `8,686` (`221.4`) | `9,403` (`182.9`) | `10,538` (`262.6`) | **`10,787`** (**`246.9`**) | **1.15× PP / 1.12× TG** |
| `pp32K_tg128` | `8,565` (`243.7`) | `9,758` (`203.8`) | `9,761` (`271.6`) | **`9,992`** (**`318.4`**) | **1.02× PP / 1.31× TG** |

### 1c. 6-Domain Speculative Decode Mix (`tg=256`, `temperature=0.0`)

| Domain | vLLM 0.35 MTP `b=4` (`τ`) | SGLang 1.0.0 DFlash2 `b=8` | **`amperegen v0.3.2` MTP `b=4` (`τ`)** | **`amperegen v0.3.2` DFlash2 `b=8` (`τ`)** | `amperegen` (`DFlash2`) vs SGLang / vLLM |
|---|---:|---:|---:|---:|---:|
| `code` | `193.7` (`2.42`) | `202.7 tok/s` | `259.6` (`2.37`) | **`298.3 tok/s`** (`3.01`) | **1.47× / 1.54×** |
| `math` | `232.9` (`2.89`) | `313.3 tok/s` | `328.5` (`2.96`) | **`518.6 tok/s`** (`5.29`) | **1.66× / 2.23×** |
| `json` | `192.0` (`2.39`) | `176.7 tok/s` | `249.3` (`2.29`) | **`291.3 tok/s`** (`2.95`) | **1.65× / 1.52×** |
| `reasoning` | `207.7` (`2.59`) | `225.2 tok/s` | `256.4` (`2.34`) | **`284.1 tok/s`** (`2.93`) | **1.26× / 1.37×** |
| `prose` | `168.7` (`2.10`) | `178.8 tok/s` | `226.6` (`2.06`) | **`230.5 tok/s`** (`2.32`) | **1.29× / 1.37×** |
| `rag_qa_4k` | `214.7` (`2.79`) | `317.1 tok/s` | `269.2` (`2.67`) | **`470.5 tok/s`** (`5.35`) | **1.48× / 2.19×** |
| **Mean / Geomean** | `201.6` / `200.6` (`2.53`) | `235.6` / `228.8 tok/s` | **`264.9` / `263.2`** (`2.45`) | **`348.9` / `334.0 tok/s`** (`3.64`) | **1.48× / 1.73× mean** |

### 1d. Serving Concurrency (`ISL ~1K`, `OSL=256`, unique prompts) & 8K Prefix Cache

| Workload | vLLM 0.35 MTP (`user` / `agg`) | SGLang 1.0.0 DFlash2 (`user` / `agg`) | **`amperegen v0.3.2` DFlash2 (`user` / `agg`)** | Leader |
|---|---:|---:|---:|---|
| `C=1` | `208.5` / `189.4` (`126 ms` TTFT) | `334.7` / `279.6` (`152 ms` TTFT) | **`527.1` / `413.7`** (`104 ms` TTFT) | `amperegen` (**1.48×** SGLang / **2.18×** vLLM) |
| `C=2` | `182.6` / `309.5` (`198 ms` TTFT) | `268.8` / `240.2` (`1,119 ms` TTFT) | `257.8` / **`429.6`** (`157 ms` TTFT) | `amperegen` (**1.79×** SGLang / **1.39×** vLLM) |
| `C=4` | `155.8` / `495.0` (`360 ms` TTFT) | **`206.2` / `596.3`** (`438 ms` TTFT) | `168.1` / `534.2` (**`306 ms` TTFT**) | SGLang agg (**1.12×**) / `amperegen` TTFT & **1.08×** vLLM |
| `C=8` | `114.2` / `677.0` (`654 ms` TTFT) | **`140.8` / `714.1`** (`729 ms` TTFT) | `125.8` / `541.3` (`789 ms` TTFT) | SGLang (**1.32×**) / vLLM (**1.25×**) |
| **8K Cold Turn 1** | `950.5 ms` (`8,812` PP, `227.2` TG) | `890.3 ms` (`9,409` PP, `263.2` TG) | **`775.7 ms` (`10,794` PP, `413.9` TG)** | `amperegen` (**1.15×–1.22× PP / 1.57×–1.82× TG**) |
| **8K Warm Turn 2** | `318.5 ms` (`2.98×`, 6,528 cached) | `931.4 ms` (`0.96×`, miss) | **`98.8 ms` (`7.85×`, 8,372 cached)** | `amperegen` (**3.22×** vLLM / **9.43×** SGLang TTFT) |

- **Lossless target parity:** Both `--test-qwen4-mtp` (`8.82 ms/step` graphed `b=4`) and `--test-qwen4-dflash` (`9.80 ms/step` graphed `b=8` with `--dense-fp8 on`; `10.13 ms/step` BF16 dense) match greedy `q=1` (`170.6 tok/s` / `5.86 ms` FP8 dense; `159.6 tok/s` / `6.27 ms` BF16 dense) **bit-for-bit**: **256/256** short dense tokens and **48/48** long sparse tokens (`ctx > 2051`).
- **Prefill architecture (`--profile-qwen4-prefill` = `12,844 tok/s` BF16 / `12,107 tok/s` FP8 @ 4K standalone):** Achieved via (1) 2D-tiled vectorized GDN conv1d (`12–13×` faster), (2) 100%-GPU grouped NVFP4 Tensor Core MoE prefill (`W13+SwiGLU` dual-N16/warp + `W2` `cp.async` 2-stage pipeline, eliminating 40 host syncs + ~51K expert launches), (3) 6-op native FP16 `fp8x4_to_f16x2_raw` dequant + `BQ=16` union-bitmask sparse QSA attention, and (4) fused HC norm/inject + vectorized GDN chunk-state staging.

### 1e. Single 32 GB Consumer Blackwell GPU: RTX 5090 7-Engine Battle Royale (`sm_120`, 600 W)

Measured apples-to-apples (`2026-12-13`) on a single **NVIDIA GeForce RTX 5090 32GB** (`sm_120`, 170 SMs, 600 W, CUDA 13.2, Driver 595.112.13) with `tools/bench_standard.py --preset standard` (`temperature=0.0`, OpenAI `/v1/chat/completions` SSE). Native FP4 engines ran [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2); GGUF engines ran [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL` two-shard + `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`). Greedy output coherence was verified across all 5 completing engines.

- **`amperegen` (`main`, compiled `-DCMAKE_CUDA_ARCHITECTURES=120`):** `--ple-offload cpu --dense-fp8 on --context-length 262144 --max-running-requests 16 --chunked-prefill-size 4096 --block-size 8 --kv-pool-gb 4 --prefix-cache-slots 8` (`30.9 GiB` VRAM, `394,752` FP8 KV tokens, `8` prefix cache slots). Note: `amperegen` still uses its `sm_80` W4A16 MMA kernels on `sm_120` (native Blackwell FP4 MMA not yet added).
- **`Strata v0.2.30` (`strata-q4-lite 0.1.79` CUDA 13):** `UD-Q4_K_XL` with built-in MTP (`--context 64k --vision off`, `28.5 GiB` VRAM, `15 s` warm load after one-time prep).
- **`llama.cpp` (`master` compiled `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`):** `UD-Q4_K_XL` with `-ngl 99 -fa on -c 294912 -np 8 --cache-type-k q8_0 --cache-type-v q8_0` (`36K/slot × 8 slots`), tested vanilla (Ollama/default baseline), built-in `MTP-3` (`--spec-type draft-mtp --spec-draft-n-max 3`), and `DFlash2 Q8_0` (`--spec-type draft-dflash2 --spec-draft-n-max 7`).
- **`Tortoise v0.1.4` (`tortoise-linux-x86_64` `sm_120`, Rust/CUDA):** `NVFP4` with zero-copy mmap PLE + FP8 dense/KV. At `--max-slots 8` with MTP, CUDA graph capture hit OOM on 32 GB; sizing to `--max-context 36864 --max-slots 4` (`27.8 GiB`) ran cleanly across all 4 suites.
- **`TensorFold v1.4.2` (`tensorfold-native` CUDA, Zig/CUDA):** `NVFP4` + `DFlash2` (`36K`, `--prompt-cache-gib 0`). Verified both with `TF_QWEN4_Q8_BACKBONE=1 --parallel 4` (`30.7 GiB`, `89.3 tok/s` mean) and pure default BF16 backbone `--parallel 1` (`24.8 GiB`, `88.8 tok/s` mean); in `v1.4.2`, wide prefill is Metal+EXL3 only (`native_host.zig:173`), leaving CUDA NVFP4 at 16-token prompt chunks (`322 tok/s`, `448 tok/s` with `TF_QWEN4_FAST_PROJ=1`).
- **Python datacenter engines (DNF on single 32 GB RTX 5090):** `SGLang 1.0` (`qwen4` branch) loaded weights (`24.6 GB` incl. DFlash2) leaving tight 32 GB headroom (requiring `--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 25 --mem-fraction-static 0.92` for 5 running requests), took >7 min on 1/50 prefill graphs, and with `--cuda-graph-backend-prefill disabled` hung indefinitely during DFlash2 draft CUDA graph capture on `sm_120` (with both FlashInfer and Triton draft attention). `vLLM 0.35.0rc1.dev892` (`cu132`) loaded weights (`23.96 GiB`) and cached 11 CuTe-DSL `sm_120a` GDN kernels, then timed out (>7 min) during first-time `fused_moe_120` FlashInfer JIT compilation.

| Rank | Engine | Quant / Spec | Warm Boot | VRAM | 8K / 32K Prefill | 6-Domain Decode Mean | Peak Decode | 8K Warm TTFT | `C=8` Agg |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`amperegen`** (`main`) | `NVFP4` + **`DFlash2 b=8`** | `21.2 s` | `30.9 GiB` | **`21.6K` / `20.7K`** | **`577.2 tok/s`** (`τ=3.76`) | **`910.2 tok/s`** (`math`) | **`41.2 ms`** (`10.2×`) | **`1,051.8 tok/s`** |
| *1b* | **`amperegen`** (`main`) | `NVFP4` + built-in `MTP b=8` | `28.4 s` | `30.7 GiB` | **`22.1K` / `21.2K`** | **`441.0 tok/s`** (`τ=3.94`) | `680.4 tok/s` (`rag_qa`) | — *(0 cache slots)* | `911.0 tok/s` |
| **2** | **`Strata v0.2.30`** | `UD-Q4_K_XL` + `MTP` | `15 s` | `28.5 GiB` | `11.2K` / `12.3K` | **`290.9 tok/s`** | `367.8 tok/s` (`pp512`) | `139.3 ms` (`5.5×`) | `355.9 tok/s` *(365 @ C=4)* |
| **3** | **`llama.cpp`** (`sm_120`) | `UD-Q4_K_XL` + `MTP-3` | `5.8 s` | `30.1 GiB` | `5.1K` / `5.2K` | `247.1 tok/s` | `298.8 tok/s` (`rag_qa`) | `307.0 ms` (`7.5×`) | `281.3 tok/s` |
| *3b* | **`llama.cpp`** (`sm_120`) | `UD-Q4_K_XL` + `DFlash2` | `6.5 s` | `29.6 GiB` | `5.8K` / `6.4K` | `237.2 tok/s` | `349.8 tok/s` (`math`) | `306.0 ms` (`6.8×`) | `253.9 tok/s` |
| *3c* | **`llama.cpp`** (`sm_120`) | `UD-Q4_K_XL` **Vanilla** | `5.4 s` | `28.4 GiB` | `6.3K` / `6.8K` | `176.0 tok/s` | `183.3 tok/s` (`pp512`) | `299.5 ms` (`6.3×`) | `323.1 tok/s` |
| **4** | **`Tortoise v0.1.4`** | `NVFP4` + `MTP-2` *(36K, 4 slots)* | **`5.3 s`** | **`27.8 GiB`** | `10.2K` / `9.8K` | `221.8 tok/s` | `258.5 tok/s` (`rag_qa`) | `291.5 ms` (`3.5×`) | `283.3 tok/s` |
| *4b* | **`Tortoise v0.1.4`** | `NVFP4` + `DFlash2 k=7` | `7.4 s` | `30.5 GiB` | `10.2K` / `10.0K` | `133.4 tok/s` | `177.6 tok/s` (`math`) | `295.0 ms` (`3.4×`) | `314.9 tok/s` |
| **5** | **`TensorFold v1.4.2`** | `NVFP4` + `DFlash2` | `22.6 s` | `24.8–30.7 GiB` | `0.32K` *(0.45K fastproj)* | `89.3 tok/s` | `121.4 tok/s` (`rag_qa`) | `27,961 ms` (`0.93×`) | `46.7 tok/s` |
| **DNF** | **`SGLang 1.0`** (`qwen4`) | `NVFP4` + `DFlash2 b=8` | *Hung* | `~29 GiB` | — | — | — | — | — |
| **DNF** | **`vLLM 0.35`** nightly | `NVFP4` + `MTP b=4` | *Timeout* | `~24+ GiB` | — | — | — | — | — |

#### RTX 5090 Per-Domain Decode & Concurrency Breakdown (Top 5 Completing Engines)

| Workload | **`amperegen`** (`DFlash2 b=8`) | `Strata v0.2.30` (`MTP`) | `llama.cpp` (`MTP-3`) | `llama.cpp` (Vanilla) | `Tortoise v0.1.4` (`MTP-2`) | `TensorFold v1.4.2` |
|---|---:|---:|---:|---:|---:|---:|
| `code` (`tg=256`) | **`495.4 tok/s`** (`τ=3.19`) | `304.4` | `238.4` | `177.1` | `207.6` | `90.0` |
| `math` (`tg=256`) | **`910.2 tok/s`** (`τ=5.71`) | `305.6` | `295.7` | `181.1` | `252.5` | `106.2` |
| `json` (`tg=256`) | **`456.4 tok/s`** (`τ=2.88`) | `278.5` | `229.6` | `175.8` | `199.7` | `77.9` |
| `reasoning` (`tg=256`) | **`474.8 tok/s`** (`τ=3.08`) | `282.3` | `222.1` | `175.5` | `215.9` | `76.4` |
| `prose` (`tg=256`) | **`330.0 tok/s`** (`τ=2.09`) | `276.2` | `198.2` | `175.5` | `196.9` | `63.7` |
| `rag_qa_4k` (`tg=256`) | **`796.4 tok/s`** (`τ=5.61`) | `298.3` | `298.8` | `171.2` | `258.5` | `121.4` |
| `pp512_tg128` PP / TG | **`15,582` / `832.6`** | `2,761` / `367.8` | `1,378` / `288.0` | `1,568` / `183.3` | `1,915` / `243.4` | `323` / `72.3` |
| `C=1` / `C=2` agg (`1K→256`) | **`550.5` / `768.7`** | `248.0` / `285.8` | `178.6` / `142.9` | `133.7` / `70.9` | `179.3` / `249.1` | `44.3` / `45.3` |
| `C=4` / `C=8` agg (`1K→256`) | **`908.4` / `1,051.8`** | `365.1` / `355.9` | `205.6` / `281.3` | `123.2` / `323.1` | `283.2` / `283.3` | `46.5` / `46.7` |

---

### 1f. Single 24 GB Consumer GPU: RTX 4090 (`sm_89`, `23.52 GiB` usable)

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

### 1g. Unlocked CMP 170HX 80 GB (126 SMs, 2.21 TB/s HBM2e, 250 W): Full-VRAM Qwen4 & Muse-Glimmer-1.5-30B

Measured (`2026-12-17` & `2026-12-20`) on an unlocked **CMP 170HX 80 GB** (`sm_80`, 126 SMs, 2.21 TB/s HBM2e, 250 W) with `tools/bench_standard.py --preset standard --fixed-prompts --temperature 0.0`.

- **Qwen4-35B-A3B-NVFP4 + DFlash2 (`b=8`, 100% in VRAM including 20.5 GB PLE):** `42.5 GiB` weights, `1.58M` FP8 KV pool, `22 s` cold boot:
  - **Cold prefill:** **`17.8K tok/s`**
  - **6-domain decode avg / peak:** **`410 tok/s`** avg / **`662 tok/s`** peak (`711 tok/s` standalone greedy `--test-qwen4-dflash`)
  - **8K warm prefix TTFT:** **`63 ms`** | **`C=8` aggregate:** **`697 tok/s`**

- **Muse-Glimmer-1.5-30B-NVFP4 + 50L Vision + DFlash2 (`b=16`, NVFP4 assistant):** `14.84 GiB` packed NVFP4 target + `1.87 GB` NVFP4 DFlash2 draft + `1.64 GiB` 50L MXFP8/NVFP4 ViT = **`18.35 GiB`** total weights, `8 GiB` BF16 global KV (`645K` tokens), `11 s` cold boot, running live alongside Qwen4 Vision on the same 80 GB GPU:

| Muse-Glimmer-1.5-30B-NVFP4 (`DFlash2 b=16` + Vision) | Prompt / Out | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) | Mean τ |
|---|---:|---:|---:|---:|---:|---:|
| `pp512_tg128` (cold depth) | 498 / 128 | 225.9 | 2,204.5 | **632.3** | 1.59 | **14.11** |
| `pp4K_tg128` (cold depth) | 4,131 / 128 | 1,385.0 | 2,983.0 | **142.9** | 7.00 | 3.84 |
| `pp8K_tg128` (cold depth) | 8,161 / 128 | 2,650.8 | **3,078.7** | **137.8** | 7.26 | 3.80 |
| `pp16K_tg128` (cold depth) | 16,398 / 128 | 5,509.8 | 2,976.2 | **142.8** | 7.01 | 4.21 |
| `pp32K_tg128` (cold depth) | 32,678 / 128 | 11,727.2 | 2,786.5 | **116.3** | 8.60 | 4.08 |
| 6-Domain (`code` / `math` / `json`) | ~245 / 256 | ~167 | — | **206.9 / 382.8 / 315.8** | 2.61 - 4.83 | 4.87 - 9.14 |
| 6-Domain (`reasoning` / `prose` / `rag_qa_4k`) | 235..4,088 / 256 | 158..1,350 | — | **173.6 / 160.7 / 274.2** | 3.65 - 6.22 | 3.75 - 7.11 |
| **6-Domain Mean / Geomean** | — | 361.9 | — | **252.3 / 240.1** | — | **6.04** |
| **8K Cold / Warm Prefix Cache (`8,320` hit)** | 8,320 / 8,737 | 2,913 -> **258.3** (**11.28x**) | **33,829 eff.** | **279.8** | — | — |
| **Concurrency `C=1 / C=2 / C=4 / C=8` agg** | 1K / 256 | 388..3,233 p50 | — | **314.8 / 338.2 / 328.2 / 321.7** (`602.3` C=1 user) | — | — |
| **1080p Image Vision (`1932x1092`, 2,691 vis tok)** | 2,866 / 512 | **1,610** (`548 ms` ViT) | 1,778 (incl. ViT) | **330.1** | 3.03 | **8.52** |

*Progression on Muse-Glimmer-1.5-30B base decode (`T=1`): `28.2 tok/s` (BF16, ~58 GiB) -> `42.8 tok/s` (unoptimized NVFP4, 17.1 GiB) -> `62.3 tok/s` (Split-K multi-tile NVFP4, `14.84 GiB`) -> `252.3` mean / `632.3` peak tok/s (`DFlash2 b=16`, `256/256` exact greedy parity in `--test-muse-glimmer-dflash`).*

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

## 5. Key Architectural Wins Over SGLang & vLLM on `sm_80`

1. **Warp-MMA Packed Tensor Core NVFP4 MoE & Fused Qwen4 Decode Pipeline** (`cpp/kernels/qwen4_moe.cu`, `cpp/kernels/qwen4_hc_ple.cu`): Pre-packs NVFP4 weights and FP8 group-16 scales into MMA-lane layouts at load time (`W_packed`/`S_packed`), exploits a load-time-proven `ALL_NORMAL_SCALES` SIMD `PRMT+SHL+IADD3` decode fastpath (with exact LUT fallback for layers containing subnormals), fuses `w_route_sh + topk8 + grouper`, `sh_down + sum8`, 1-row/CTA `260×256` HC, and single-launch `B=1` INT4/FP8 `draft_lm_head + argmax + commit` — cutting Qwen4 MTP `b=4` step time to `8.82 ms` (`264–332 tok/s`) and DFlash2 `b=8` (`--dense-fp8 on`) to `9.80 ms` (`349–527 tok/s` on CMP 170HX, `470–757 tok/s` on RTX 4090) with 100% lossless target verification.
2. **Curated `sm_80` Weight-Only Tensor Core GEMMs** (`cpp/weights/qwen_fp8/gemm.cu`, `cpp/weights/redhat_int4/gemm.cu`): Exploits bitwise FP8→BF16 unpacking (`fp8 * 2^-120` fused with pre-scaled `scale_inv * 2^120` in a single `__hmul2`) and `lop3` INT4→BF16 unpacking with hoisted group-128 FP32 scaling, 3-stage `cp.async` with hardware zero-fill, 2× N-tile/warp, and `M_TILES ∈ {1, 2, 4}` covering up to `M=64`. For `M > 64`, 256-byte coalesced shared-memory dequant feeds cuBLAS BF16 Tensor Cores (~188 TFLOPS).
3. **GQA-6× / QSA Packed Tensor Core FP8 Paged FlashDecoding & FlashAttention-2** (`cpp/kernels/flash_attn.cu`, `cpp/kernels/qwen4_qsa.cu`): Packs Q-heads × verify tokens per KV-head in one pass using `ldmatrix.x4` / `ldmatrix.x4.trans`, XOR-swizzled bank-conflict-free shared memory, register-resident online softmax with single-cycle `exp2f`, and fast bitwise FP8 KV unpack (zero `sm_80` software FP8 casts).
4. **Tensor Core Chunk-64 WY Gated DeltaNet Prefill & Replay-Commit Verify** (`cpp/kernels/gdn_kernels.cu`, `cpp/kernels/qwen4_gdn.cu`): All three WY prefill stages run on `mma.m16n8k16`; speculative verify avoids allocating multi-GB intermediate SSM states by replaying only `commit_lens[b]` accepted steps across all GDN layers in a minimal launch sequence (~0.3–0.6 ms).
5. **Full Single-CUDA-Graph Speculative Loop & Zero-Python Direct `mmap` Loader** (`cpp/scheduler/scheduler.cpp`, `cpp/loader/`, `cpp/server/`): Captures draft proposals, target verification, and state commits inside one CUDA Graph per batch size; boots Qwen4-35B-A3B-NVFP4 + DFlash2/MTP in **~16s** (vs **~55s+** warm / ~10 min cold JIT for SGLang 1.0.0 and **124s** warm / 364s cold for vLLM 0.35 nightly) with native `pcre2`+`utf8proc` tokenization and `minja` Jinja chat templates in-process.
