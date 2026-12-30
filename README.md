<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="amperegen" width="460">
  </picture>
</p>

<p align="center"><b>Single-binary C++20/CUDA multimodal LLM inference engine built from first principles for NVIDIA GPUs.</b></p>

<p align="center">
  <a href="https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml"><img src="https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/sunjeewa/amperegen/releases"><img src="https://img.shields.io/github/v/release/sunjeewa/amperegen?color=589100" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/CUDA-sm__80%E2%80%93sm__121-76b900" alt="CUDA sm_80-sm_121">
</p>

<p align="center">
  <sub>
    <a href="#use-it">Quick Start</a>&ensp;·&ensp;
    <a href="#supported-models">Supported Models</a>&ensp;·&ensp;
    <a href="docs/BENCHMARK.md">Benchmarks</a>&ensp;·&ensp;
    <a href="docs/ARCHITECTURE.md">Architecture</a>&ensp;·&ensp;
    <a href="INSTALL.md">Install &amp; GPU Recipes</a>
  </sub>
</p>

<br>

**Single NVIDIA GPU • 12 GB to 80 GB VRAM • OpenAI HTTP/SSE • `temperature=0.0`**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="amperegen decode and prefill throughput across RTX 5090, RTX 4090, RTX 3060 12 GB, and CMP 170HX" width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/compare-5090-dark.png">
    <img src=".github/assets/compare-5090.png" alt="RTX 5090 32 GB Qwen4-35B-A3B engine comparison: amperegen vs Strata, llama.cpp, Tortoise, and TensorFold" width="900">
  </picture>
</p>

<details>
<summary>Full benchmark tables (RTX 5090, RTX 4090, RTX 3060 12 GB, CMP 170HX 64 GB / 80 GB, SGLang &amp; vLLM)</summary>

| Model &amp; GPU | VRAM | Avg Decode (6-domain) | Peak Decode | Prefill (8K) | 8K Warm Cache | `C=8` Agg | KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** + DFlash2 (`RTX 5090`, 600W) | 32 GB | **577 tok/s** | **910 tok/s** | **21.6K tok/s** | **41 ms** (10.2x) | **1,052 tok/s** | 394K |
| **Qwen4-35B-A3B** + DFlash2 (`RTX 4090`, 450W)\* | 24 GB | **470 tok/s** | **757 tok/s** | **14.2K tok/s** | 67 ms | 327 tok/s (`C=2`) | 135K-185K |
| **Qwen4-35B-A3B** + DFlash2 (`CMP 170HX 80GB`, 250W)\*\* | 80 GB | **410 tok/s** | **662 tok/s** | **17.8K tok/s** | **63 ms** | **697 tok/s** | 1.58M |
| **Qwen4-35B-A3B** + DFlash2 (`CMP 170HX 64GB`, 210W) | 64 GB | **349 tok/s** | **519 tok/s** | **12.0K tok/s** | **99 ms** (7.9x) | **541 tok/s** | 1.18M-2.37M |
| **Qwen4-35B-A3B-FITQ2-1.75bpw** + DFlash2 (`RTX 3060 12GB`) | 12 GB | **153 tok/s** | **244 tok/s** | **2.2K tok/s** | — | — | 69K |
| **Muse-Glimmer-1.5-30B** (dense + Vision) + DFlash2 `b=16` (`RTX 5090`, 575W) | 32 GB | **412 tok/s** | **1,018 tok/s** | **4.1K tok/s** | **204 ms** (10.5x) | **399 tok/s** | 428K |
| **Muse-Glimmer-1.5-30B** (dense) + DFlash2 `b=16` (`CMP 170HX 80GB`) | 80 GB | **246 tok/s** | **589 tok/s** | **3.1K tok/s** | **253 ms** (11.5x) | **317 tok/s** | 645K |
| **Mistral 5 Nano (`NemoChonk-95B`)** + MTP `b=4` (`CMP 170HX 80GB`) | 80 GB | **95 tok/s** | **114 tok/s** | **5.3K tok/s** | **362 ms** (4.8x) | **194 tok/s** | 1.24M |

*\*RTX 4090 measured with `thinking=off` using the automatic 24 GB offload profile (same auto-profile used on RTX 3090 24 GB). \*\*Unlocked 80 GB / 126-SM CMP 170HX running full Qwen4 + PLE 100% in VRAM. Qwen4-35B-A3B-FITQ2 1.75bpw on RTX 3060 12 GB scores **93.3% pass@1 (153/164)** on OpenAI HumanEval (`242 tok/s` aggregate at `C=2`, thinking off). Full per-domain breakdowns and SGLang / vLLM comparisons are in [docs/BENCHMARK.md](docs/BENCHMARK.md).*

</details>

<p align="center">If you find amperegen useful, a star helps more people find it. ⭐️</p>

---

## Philosophy

**One binary, zero Python.** Everything lives inside a single C++20/CUDA executable: custom Tensor Core kernels, safetensors mmap loader, continuous batching scheduler, PCRE2 + utf8proc BPE tokenizer, Jinja chat templates, image preprocessor, OpenAI HTTP/SSE server, and a live telemetry dashboard. Cold start to `/health` takes seconds with zero JIT warm-up stalls.

**Lossless speculative decoding, verified bit-for-bit.** Speculative optimizations (DFlash2 `b=8`/`b=16` and built-in MTP) are tested for exact greedy parity against single-token decode across short dense prompts and long sparse-attention contexts. Faster tokens never come at the cost of silently drifting outputs.

**Built from first principles across `sm_80` through `sm_121`.** Native packed NVFP4, MXFP4, FP8, INT4, and FITQ 2.0 Tensor Core kernels, fused CUDA-graphed decode/verify loops, and hybrid prefix caching let consumer cards from a 5-year-old 12 GB RTX 3060 to an RTX 5090 or 80 GB CMP 170HX punch far above their weight class.

---

## Use It

### 1. Install

Prebuilt **Full** packages bundle all required CUDA/cuBLAS runtime libraries — you only need an NVIDIA driver (no CUDA Toolkit, no Python).

#### Windows 10/11 (RTX 30 / 40 / 50 &amp; ARM64 RTX Spark)

1. Download **`amperegen-*-win-x64-cu134-full.zip`** (or `win-arm64-cu134-full.zip` on RTX Spark) from [GitHub Releases](https://github.com/sunjeewa/amperegen/releases) and right-click → **Extract All**.
2. Open PowerShell inside the extracted folder and verify your GPU:

```powershell
.\bin\amperegen.exe --list-gpus
```

3. Run any model folder below — or open **http://127.0.0.1:8000/dashboard** once started to watch live tok/s, VRAM, and thermals.

#### Linux (x86_64 &amp; ARM64 / DGX Spark)

Install a prebuilt `.deb`, `.rpm`, or `.tar.gz` from [GitHub Releases](https://github.com/sunjeewa/amperegen/releases) (or build from source via [INSTALL.md](INSTALL.md)):

```bash
# Debian / Ubuntu
sudo dpkg -i amperegen-*-full.deb

# Fedora / RHEL
sudo rpm -i amperegen-*-full.rpm
```

### 2. Run a Model

Model family and quantization format are auto-detected from `--model-path`. 24 GB and 32 GB GPUs auto-configure CPU offload and KV pool sizing out of the box.

**[Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** + **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (`24 GB+` GPUs; add `--vision on` for image input)

```powershell
# Windows (PowerShell)
.\bin\amperegen.exe `
  --model-path C:\models\Qwen4-35B-A3B-NVFP4 `
  --draft-path C:\models\Qwen4-35B-A3B-Dflash2 `
  --host 0.0.0.0 --port 8000
```

```bash
# Linux
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --host 0.0.0.0 --port 8000
```

**[Qwen4-35B-A3B-FITQ2-1.75bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw)** + **DFlash2** (`12 GB` GPUs like RTX 3060, `8.4 GB` GPU weights)

```powershell
# Windows 10/11 (leaves ~1 GB headroom for Windows DWM, 69K KV pool)
.\bin\amperegen.exe `
  --model-path C:\models\Qwen4-35B-A3B-FITQ2-1.75bpw `
  --draft-path C:\models\Qwen4-35B-A3B-Dflash2 `
  --ple-offload cpu --ple-fp8 on --embed-offload cpu `
  --no-vision --kv-pool-gb 0.7 --max-running-requests 1 `
  --prefix-cache-slots 0 --chunked-prefill-size 1024 `
  --context-length 65536 --host 0.0.0.0 --port 8000
```

```bash
# Linux (79K KV pool + 4 prefix-cache slots + 2 concurrent slots)
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-FITQ2-1.75bpw \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu --ple-fp8 on --embed-offload cpu \
  --no-vision --kv-pool-gb 0.8 --max-running-requests 2 \
  --prefix-cache-slots 4 --chunked-prefill-size 1024 \
  --context-length 131072 --host 0.0.0.0 --port 8000
```

**Muse-Glimmer-1.5-30B-NVFP4** + **DFlash2 (`b=16`)** + **50L Vision** (`24 GB+` GPUs, zero CPU offload)

```bash
amperegen \
  --model-path /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-path /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --vision on --context-length 200000 --kv-pool-gb 8 --prefix-cache-slots 8 \
  --host 0.0.0.0 --port 8000
```

**[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`80 GB` GPUs, built-in MTP `b=4`)

```bash
amperegen \
  --model-path /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --context-length 262144 --chunked-prefill-size 4096 --kv-pool-gb 12 --prefix-cache-slots 8 \
  --host 0.0.0.0 --port 8000
```

<details>
<summary>Key CLI tuning flags (offload, KV sizing, prefix cache, speculative decoding)</summary>

| Flag | Default / Values | What it controls |
|---|---|---|
| `--draft-path DIR` | auto (MTP if omitted) | External DFlash2 draft model directory (omitting uses built-in MTP where supported) |
| `--ple-offload` | `auto` / `gpu` / `cpu` | Keeps Qwen4 20.5 GB PLE table in VRAM (`>= 56 GB` GPUs) or pinned host RAM |
| `--ple-fp8` | `off` / `on` | Compresses host PLE table to FP8 (~19.1 GB pinned RAM) for 12–16 GB FITQ2 setups |
| `--embed-offload` | `auto` / `gpu` / `cpu` | Offloads token embedding table to pinned host RAM (auto on 24 GB GPUs) |
| `--dense-fp8` | `auto` / `on` / `full` | Quantizes dense Qwen4 projections to FP8 (`full` saves an extra 0.47 GB VRAM) |
| `--kv-pool-gb N` | auto | Explicit VRAM budget for paged KV cache (controls max concurrent context tokens) |
| `--prefix-cache-slots N` | auto | Number of cached multi-turn prompt/SSM state snapshots for instant warm TTFT |
| `--chunked-prefill-size N` | `4096` / `8192` | Max tokens per prefill chunk (lower on 12 GB cards to minimize activation scratch) |
| `--vision` / `--no-vision` | auto | Enables or disables native ViT image encoder (`image_url` in `/v1/chat/completions`) |

See [INSTALL.md](INSTALL.md) for full per-GPU recipes (3060, 3090, 4090, 5070 Ti, 5090, CMP 170HX, A100), systemd units, and Fedora 44 / Windows source builds.

</details>

### 3. Query &amp; Live Dashboard

Point any OpenAI-compatible client, coding agent, or `curl` at `http://127.0.0.1:8000/v1`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

Open **[http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard)** for the embedded live telemetry HUD (zero external assets, 1 Hz polling of `/metrics` and `/get_server_info`: live decode/prefill throughput, speculative acceptance `τ`, VRAM allocation, power/thermals, KV cache usage, and rolling 5-minute charts). Keep `/dashboard` and `/metrics` on a trusted network or behind an authenticating reverse proxy.

---

## Supported Models

| Model | Format | Min VRAM | Vision | Speculative Draft |
|---|---|---:|---|---|
| [`Qwen4-35B-A3B-FITQ2`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw) (`1.75`/`2.75`/`3.75bpw`) | Native FITQ 2.0 (`fq0p5`–`fq6`) + INT8 TC + FP8 PLE | **8.4 GB** (`1.75bpw`, fits 12 GB GPUs) | Native 27L ViT (`--vision`) | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`b=8`) or built-in MTP |
| [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | NVFP4 MoE + FP8 PLE | 21.0 GB (`--dense-fp8` + CPU PLE) | Native 27L ViT (`--vision`) | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`b=8`) or built-in MTP |
| **Muse-Glimmer-1.5-30B** (NVFP4 / BF16) | Packed NVFP4 (or BF16) dense | 14.8 GB (+1.87 GB draft, +1.64 GB ViT) | Native 50L ViT (`--vision`) | DFlash2 assistant (`b=16`, NVFP4) |
| [`NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano) | Native MXFP4 512E Latent MoE + MXFP8/BF16 GDP/DSA | 54.6 GB (with built-in MTP) | — | Built-in MTP (`b=4`) |
| [`Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 (block-128) | 30.8 GB | — | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) | INT4 (W4A16 g128) | 19.0 GB | — | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 + MXFP8 | 17.6 GB | — | Built-in DSpark MTP |

---

## Documentation

- [INSTALL.md](INSTALL.md) — Source builds (Linux, Fedora 44, Windows/RTX Spark), per-GPU recipes (3060, 3090, 4090, 5090, CMP 170HX, A100), systemd units, and coding agent setup
- [docs/BENCHMARK.md](docs/BENCHMARK.md) — Full multi-GPU and multi-engine benchmark report (including SGLang &amp; vLLM comparisons)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Custom CUDA kernel and serving architecture
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to report issues, submit benchmarks, and contribute
- [AGENTS.md](AGENTS.md) — Operating manual for AI coding agents working on `amperegen`

## License

[Apache-2.0](LICENSE) (see [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices).
