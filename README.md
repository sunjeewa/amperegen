# amperegen

[![CI](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml/badge.svg)](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

High-speed C++20/CUDA multimodal LLM inference engine with native **FITQ 2.0**, NVFP4, Vision (ViT), DFlash2/MTP speculative decoding, and hybrid prefix caching for NVIDIA GPUs (RTX 3060/3090/4090/5090, CMP 170HX, A100).

Single binary. Zero Python runtime. OpenAI-compatible HTTP/SSE server with vision (`image_url`) and streaming tool calls for local apps and coding agents.

## Performance Highlights

End-to-end OpenAI HTTP/SSE (`tools/bench_standard.py --preset standard`, `temp=0.0`):

| Model & GPU | VRAM | Avg Decode (6-domain) | Peak Decode | Prefill (8K) | 8K Warm Cache | `C=8` Agg | KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** + DFlash2 (`RTX 5090`, 600W) | 32 GB | **577 tok/s** | **910 tok/s** | **21.6K tok/s** | **41 ms** (10.2x) | **1,052 tok/s** | 394K |
| **Qwen4-35B-A3B** + DFlash2 (`RTX 4090`, 450W)\* | 24 GB | **470 tok/s** | **757 tok/s** | **14.2K tok/s** | 67 ms | 327 tok/s (`C=2`) | 135K-185K |
| **Qwen4-35B-A3B** + DFlash2 (`CMP 170HX 80GB`, 250W)\*\* | 80 GB | **410 tok/s** | **662 tok/s** | **17.8K tok/s** | **63 ms** | **697 tok/s** | 1.58M |
| **Qwen4-35B-A3B** + DFlash2 (`CMP 170HX 64GB`, 210W) | 64 GB | **349 tok/s** | **519 tok/s** | **12.0K tok/s** | **99 ms** (7.9x) | **541 tok/s** | 1.18M-2.37M |
| **Qwen4-35B-A3B-FITQ2-1.75bpw** + DFlash2 (`RTX 3060 12GB`, Win) | 12 GB | **163 tok/s** | **255 tok/s** | **1.8K tok/s** | — | — | 69K |
| **Muse-Glimmer-1.5-30B** (dense) + DFlash2 `b=16` (`CMP 170HX 80GB`) | 80 GB | **252 tok/s** | **632 tok/s** | **3.1K tok/s** | **258 ms** (11.3x) | **322 tok/s** | 645K |
| **Mistral 5 Nano (`NemoChonk-95B`)** + MTP `b=4` (`CMP 170HX 80GB`) | 80 GB | **95 tok/s** | **114 tok/s** | **5.3K tok/s** | **362 ms** (4.8x) | **194 tok/s** | 1.24M |

*\*RTX 4090 measured with `thinking=off` using the automatic 24 GB offload profile (same auto-profile used on RTX 3090 24 GB). \*\*Unlocked 80 GB / 126-SM CMP 170HX running full Qwen4 + PLE 100% in VRAM. Muse-Glimmer-1.5-30B-NVFP4 + Vision + DFlash2 (`18.4 GiB` weights) also runs 1080p image understanding at `330 tok/s`.*

### RTX 5090 Engine Comparison (`Qwen4-35B-A3B`, single 32 GB GPU)

| Engine | Weights / Spec | Avg Decode | Peak Decode | Prefill (8K) | `C=8` Agg | Boot |
|---|---|---:|---:|---:|---:|---:|
| **amperegen** | NVFP4 + DFlash2 | **577 tok/s** | **910 tok/s** | **21.6K tok/s** | **1,052 tok/s** | 21s |
| **amperegen** | NVFP4 + built-in MTP | **441 tok/s** | **680 tok/s** | **22.1K tok/s** | **911 tok/s** | 20s |
| Strata v0.2.30 | GGUF `UD-Q4_K_XL` + MTP | 291 tok/s | 368 tok/s | 11.2K tok/s | 356 tok/s | 15s |
| llama.cpp (`sm_120`) | GGUF `UD-Q4_K_XL` + MTP-3 | 247 tok/s | 299 tok/s | 5.1K tok/s | 281 tok/s | 6s |
| llama.cpp (`sm_120`) | GGUF `UD-Q4_K_XL` Vanilla | 176 tok/s | 183 tok/s | 6.3K tok/s | 323 tok/s | 5s |
| Tortoise v0.1.4 | NVFP4 + MTP-2 | 222 tok/s | 259 tok/s | 10.2K tok/s | 283 tok/s | 5s |
| TensorFold v1.4.2 | NVFP4 + DFlash2 | 89 tok/s | 121 tok/s | 0.3K tok/s | 47 tok/s | 23s |

*SGLang 1.0 and vLLM 0.35 nightly did not complete on 32 GB `sm_120`. Full results, per-domain numbers, and CMP 170HX vs SGLang/vLLM comparisons are in [docs/BENCHMARK.md](docs/BENCHMARK.md).*

## Quick Start

**1. Install** a prebuilt Linux package (`.deb`, `.rpm`, or `.tar.gz`) from [GitHub Releases](https://github.com/sunjeewa/amperegen/releases), or build from source:

```bash
sudo dpkg -i amperegen-full_*.deb   # bundles cuBLAS (no CUDA toolkit needed)
```

**2. Run** an OpenAI-compatible server (24 GB and 32 GB GPUs auto-configure offload and KV sizing):

```bash
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --host 0.0.0.0 --port 8000
```

**3. Query** via any OpenAI client or coding agent (`http://127.0.0.1:8000/v1`):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

**4. Watch** the built-in live dashboard at [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard). It is a single self-contained page embedded in the binary (no extra files, no internet access needed) that polls `/metrics` and `/get_server_info` once per second. It shows the model, quantization, speculative decoding setup and GPUs, live tiles for running/waiting requests, prefill and decode throughput, TTFT, KV cache usage, prefix cache hit ratio, speculative acceptance, memory and token totals, plus rolling 5-minute charts. Decode and prefill chart rates are computed from token counter deltas. If the server stops, the page shows *Disconnected* and keeps retrying. The dashboard has no authentication, the same as `/metrics`, so keep it on a trusted network or behind an authenticating reverse proxy.

See [INSTALL.md](INSTALL.md) for source builds (Linux, Fedora 44, Windows/RTX Spark), per-GPU recipes (3090, 4090, 5090, CMP 170HX, A100/PRO 6000), systemd units, and coding agent setup.

## Supported Models

Model family and quantization format are auto-detected from `--model-path`:

| Model | Format | Min VRAM | Vision | Speculative Draft |
|---|---|---:|---|---|
| [`Qwen4-35B-A3B-FITQ2`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw) (`1.75`/`2.75`/`3.75bpw`) | Native FITQ 2.0 (`fq0p5`–`fq6`) + INT8 TC + FP8 PLE | **8.4 GB** (`1.75bpw`, fits 12 GB GPUs) | Native 27L ViT (`--vision`) | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`b=8`) or built-in MTP |
| [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | NVFP4 MoE + FP8 PLE | 21.0 GB (`--dense-fp8` + CPU PLE) | Native 27L ViT (`--vision`) | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`b=8`) or built-in MTP |
| **Muse-Glimmer-1.5-30B** (NVFP4 / BF16) | Packed NVFP4 (or BF16) dense | 14.8 GB (+1.87 GB draft, +1.64 GB ViT) | Native 50L ViT (`--vision`) | DFlash2 assistant (`b=16`, NVFP4) |
| [`NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano) | Native MXFP4 512E Latent MoE + MXFP8/BF16 GDP/DSA | 54.6 GB (with built-in MTP) | - | Built-in MTP (`b=4`) |
| [`Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 (block-128) | 30.8 GB | - | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) | INT4 (W4A16 g128) | 19.0 GB | - | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 + MXFP8 | 17.6 GB | - | Built-in DSpark MTP |

## Documentation

- [INSTALL.md](INSTALL.md) - Packages, source builds, GPU recipes, systemd, API and coding agent setup
- [AGENTS.md](AGENTS.md) - Quick reference for AI agents installing, developing, testing, and benchmarking
- [docs/BENCHMARK.md](docs/BENCHMARK.md) - Full multi-GPU and multi-engine benchmark tables
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - Custom CUDA kernel and serving architecture

## License

[Apache-2.0](LICENSE) (see [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices).
