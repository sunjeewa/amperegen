# amperegen

[![CI](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml/badge.svg)](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A bare-metal C++20/CUDA inference engine (`sm_80+`: Ampere, Ada, Hopper, Blackwell) for **[Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (+ **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** or built-in **1-layer QSA+MoE MTP**), **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** (+ **[DFlash2](https://huggingface.co/Qwen/Qwen3.8-27B-DFlash2)**), and **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (+ built-in **DSpark MTP**). Tokenization, Jinja chat templates, inference, and the OpenAI HTTP/SSE server all run in a single native binary with zero Python runtime and zero JIT compilation.

On a single **CMP 170HX 64GB (`sm_80`, 210W)** serving `Qwen4-35B-A3B-NVFP4` + `DFlash2 (b=8)` with pinned CPU PLE offload, `amperegen` hits **11,350 tok/s cold prefill** (`365 ms` TTFT @ 4K; **1.02–2.16× faster** than SGLang v1 Marlin across 512–16K), **340 tok/s mean / up to 550 tok/s peak decode** (**1.35× mean / 1.44× peak / 1.58× at 32K** vs SGLang v1 running the exact same DFlash2 `b=8` draft; and **1.49× faster** on built-in MTP `b=4`), fits **2.37M KV tokens** (**2.95× larger**), boots in **~18s** (**6.7× faster**), and cuts 8K warm multi-turn TTFT by **9.2×** (`102 ms` vs `941 ms`) — with zero target quality loss. See [docs/BENCHMARK.md](docs/BENCHMARK.md) for full apples-to-apples numbers.

## Supported Models

`amperegen` auto-detects the model family and weight format from `--model-path` and rejects unsupported checkpoints at startup.

| Model / Backend | HuggingFace Checkpoint | Format | Weights VRAM | Speculative Draft | Speed (CMP 170HX 210W) |
|---|---|---|---:|---|---|
| `qwen4_moe` | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | NVFP4 MoE + FP8 PLE (GPU or pinned CPU) | 23.8 GB (`--ple-offload cpu`) / 44.3 GB (GPU) | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (~0.80 GB FP8+INT4) or built-in MTP (~0.56 GB NVFP4) | **340 mean / 550 peak tok/s** (`b=8` DFlash2; 264–332 MTP `b=4`), **11.35K tok/s** PP |
| `qwen_fp8` | [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 (block-128) | 30.8 GB | External [`DFlash2`](https://huggingface.co/Qwen/Qwen3.8-27B-DFlash2) (~2.2 GB) | 145–225 tok/s (`b=8`) |
| `redhat_int4` | [`RedHatAI/Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) | INT4 (W4A16 g128) | 19.0 GB | External [`DFlash2`](https://huggingface.co/Qwen/Qwen3.8-27B-DFlash2) (~2.2 GB) | 162–254 tok/s (`b=8`) |
| `inkling2_nvfp4_mxfp8` | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 (L0–19) + MXFP8 (L20–23) | 17.6 GB | Built-in `mtp.safetensors` DSpark (~0.74 GB) | 85–200 tok/s (`b=8`; 84–90 no-spec) |

- **Qwen4-35B-A3B-NVFP4** (`qwen4_moe`, 40 layers: 30 GDN + 10 QSA sparse attention, 256-expert top-8 NVFP4 MoE, 4-stream Hyper-Connections, Layer-1 FP8 PLE N-gram table, 256K+ context) runs natively with custom `sm_80` Warp-MMA Packed Tensor Core NVFP4 decode & 100%-GPU grouped prefill kernels, union-bitmask FP16-dequant QSA sparse prefill, and supports both external **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (`--draft-path ... --block-size 8`) and its built-in 1-layer QSA+MoE MTP drafter (auto-enabled when `--draft-path` is omitted unless `--no-spec` is passed). Use `--ple-offload cpu` to keep the 20.48 GB PLE N-gram table in zero-copy pinned host RAM (~0.02 ms/step decode overhead), freeing >20 GB VRAM for KV cache.
- **Qwen3.8-27B** uses compile-time weight plugins under `cpp/weights/` (`--weight-backend auto | qwen_fp8 | redhat_int4`) with an external DFlash2 draft checkpoint (`--draft-path`).
- **Inkling-2-Mini** (`inkling2_loop`, 24 physical layers → 48 looped visits, 128-expert top-8 MoE, SWA-1024 + global attention, 1M max context) runs text-only natively with its built-in 3-layer BF16 + folded RNN Markov DSpark drafter (`mtp.safetensors`, auto-enabled unless `--no-spec` is passed).

## Recipes

Tested / sized configurations across 32 GB (RTX 5090) and 64 GB+ (CMP 170HX, A100, H100, RTX PRO 6000) GPUs:

| Recipe | Target GPU | Backend | `--kv-pool-gb` | `--prefix-cache-slots` | KV Capacity | Total VRAM | Use Case |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen4 2.37M KV + DFlash2** | 64GB+ | `qwen4_moe` (`--ple-offload cpu`, `b=8`, `c=8192`) | `24` | `48` | **2.37M tok** | ~59 GB | Fastest Qwen4 (340–550 tok/s TG, 11.35K PP) + 256K ctx + 48 prefix slots |
| **Qwen4 2.15M KV (Built-in MTP)** | 64GB+ | `qwen4_moe` (`--ple-offload cpu`, `b=4`, `c=8192`) | `24` | `48` | **2.15M tok** | ~57 GB | Single-checkpoint Qwen4 (264–332 tok/s TG, 11.35K PP), no external draft |
| **Qwen4 32GB Card** | 32GB (`sm_120`) | `qwen4_moe` (`--ple-offload cpu`, `b=4`) | `auto` (~3) | `4` | ~260k tok | ~30 GB | Qwen4-35B-A3B-NVFP4 + MTP on RTX 5090 (needs ≥32 GB host RAM) |
| **Qwen3.8 FP8 Default** | 64GB+ | `qwen_fp8` (`b=8`) | `18` | `24` | 589k tok | ~59 GB | Reference Qwen3.8 FP8 quality |
| **Qwen3.8 INT4 Max Cache** | 64GB+ | `redhat_int4` (`b=8`) | `18` | `48` | 589k tok | ~52 GB | Fastest Qwen3.8 decode + heavy prefix caching |
| **Qwen3.8 INT4 2× 200k** | 64GB+ | `redhat_int4` (`b=8`) | `13` | `48` | 426k tok | ~47 GB | Two parallel 200k-context Qwen3.8 agents |
| **Inkling-2-Mini 1M KV** | 64GB+ | `inkling2_nvfp4_mxfp8` (`b=8`) | `18` | `16` | 1.05M tok | ~44 GB | Looped MoE + built-in DSpark MTP + 1M KV pool |
| **RTX 5090 Qwen3.8 INT4** | 32GB (`sm_120`) | `redhat_int4` (`b=8`) | `auto` (~4.5) | `4` | ~147k tok | ~30 GB | Single/4-req 128K agent on RTX 5090 (`--chunked-prefill-size 2048`) |
| **RTX 5090 Inkling-2** | 32GB (`sm_120`) | `inkling2_nvfp4_mxfp8` (`b=8`) | `auto` (~8) | `4` | ~465k tok | ~29 GB | Inkling-2-Mini + DSpark MTP on RTX 5090 (`--chunked-prefill-size 2048`) |

Quick sizing guide:
- **Automatic `< 48 GB` sizing**: On 24–32 GB GPUs (e.g., RTX 5090), omitted flags automatically default to `--ple-offload cpu` (for Qwen4), `--chunked-prefill-size 2048`, `--max-running-requests 4`, `--prefix-cache-slots 4`, and `--kv-pool-gb auto`.
- **KV cache (`--kv-pool-gb`)**: Accepts integers, decimals (e.g., `4.5`), or `auto`. 1 GB holds ~89,700 tokens for Qwen4-35B-A3B with MTP (10 target + 1 MTP QSA layers, FP8 KV + compressed indexer K), ~32,768 tokens for Qwen3.8 (16 full-attn layers), or ~58,254 tokens for Inkling-2-Mini with DSpark MTP.
- **Prefix cache (`--prefix-cache-slots`)**: caches KV, recurrent/GDN/SWA, and draft states across turns (~100 MB/slot for Qwen4; ~121 MB/slot for Qwen3.8; ~95 MB/slot for Inkling-2-Mini + MTP) and auto-clamps if VRAM is tight.
- **Concurrency (`--max-running-requests`)**: max simultaneous active requests (up to 16); extra requests wait in the queue.

## Project Layout

- `cpp/weights/` — Weight plugins (`qwen_fp8`, `redhat_int4`) with checkpoint validation, loaders, and CUDA GEMM kernels.
- `cpp/kernels/` — Attention, Gated DeltaNet, DFlash2, Qwen4 (Warp-MMA Packed Tensor Core NVFP4 MoE, 4-stream HC/PLE, QSA sparse attention, GDN, INT4 draft `lm_head`), Inkling-2-Mini (loop/AttnRes/Sconv/NVFP4+MXFP8 MoE/DSpark MTP), norms/RoPE, and sampling CUDA kernels.
- `cpp/model/` — Qwen4-35B-A3B (+ native QSA+MoE MTP), Qwen3.8-27B (+ DFlash2), and Inkling-2-Mini (+ DSpark MTP) models.
- `cpp/scheduler/` — Continuous batching, chunked prefill, paged KV cache, hybrid prefix cache, and CUDA Graphs.
- `cpp/server/` — OpenAI-compatible HTTP/SSE server, native BPE tokenizer (`pcre2` + `utf8proc`), `minja` Jinja chat templates, and streaming reasoning / tool-call parsers (Qwen3/Qwen4 & Inkling2).

## Requirements

- NVIDIA GPU with Compute Capability ≥ `sm_80` (Ampere `sm_80`/`sm_86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_100`/`sm_120`; ≥ 32 GB VRAM for Qwen3.8 INT4 / Inkling-2-Mini, ≥ 64 GB for Qwen3.8 FP8)
- CUDA Toolkit 12.x (12.8+ required for Blackwell `sm_120` / RTX 5090), C++20 compiler, CMake ≥ 3.24 (for `native` arch detection; ≥ 3.22 with explicit `-DCMAKE_CUDA_ARCHITECTURES`), Ninja, `pkg-config`
- `libpcre2-8` and `libutf8proc` development headers (`dnf install pcre2-devel utf8proc-devel` on Fedora, `apt install libpcre2-dev libutf8proc-dev` on Ubuntu/Debian)

## Build

By default, CMake auto-detects the local GPU architecture (`CMAKE_CUDA_ARCHITECTURES=native`) and builds all server, test, and GoogleTest targets (using system GTest if installed, or fetching `googletest v1.17.0` automatically via `FetchContent`; pass `-DAMPEREGEN_BUILD_TESTS=OFF` to skip tests):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

For CPU-only unit tests (no CUDA toolkit required):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMPEREGEN_CPU_ONLY=ON
ninja -C build
ctest --test-dir build --output-on-failure
```

To target a specific GPU (for example RTX 5090 `sm_120`, or a multi-arch binary):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
# or multi-arch: -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
```

To build with only one weight plugin (for example INT4 only):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMPEREGEN_WEIGHT_BACKENDS="redhat_int4"
```

<details>
<summary>Note for Fedora 44 (GCC 15 + CUDA 12.8)</summary>

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=/usr/local/cuda/bin/nvcc
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler -ccbin /usr/bin/g++-15 -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS -D__cpp_structured_bindings=201606L"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

</details>

## Run

```bash
# Run Qwen4-35B-A3B-NVFP4 + DFlash2 b=8 (64GB GPU, 2.37M KV pool, zero-copy pinned CPU PLE)
# Omit --draft-path (and set --block-size 4) to use the built-in 1-layer QSA+MoE MTP drafter instead.
./build/amperegen \
  --model-path /path/to/models/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/models/Qwen4-35B-A3B-Dflash2 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --ple-offload cpu \
  --host 0.0.0.0 --port 8000 \
  --context-length 262144 \
  --max-running-requests 16 \
  --chunked-prefill-size 8192 \
  --block-size 8 \
  --kv-pool-gb 24 \
  --prefix-cache-slots 48

# List identified CUDA GPUs (also exposed via GET /get_server_info) and compiled weight plugins
./build/amperegen --list-gpus
./build/amperegen --list-weight-backends

# Run Qwen3.8-27B INT4 (2x 200k agents recipe)
./build/amperegen \
  --model-path /path/to/models/Qwen3.8-27B-INT4 \
  --draft-path /path/to/models/Qwen3.8-27B-DFlash2 \
  --served-model-name Qwen3.8-27B-INT4 \
  --host 0.0.0.0 --port 8000 \
  --context-length 200000 \
  --max-running-requests 16 \
  --block-size 8 \
  --kv-pool-gb 13 \
  --prefix-cache-slots 48

# Run Inkling-2-Mini (auto-detects architecture and built-in mtp.safetensors DSpark drafter)
./build/amperegen \
  --model-path /path/to/models/Inkling-2-Mini \
  --served-model-name Inkling-2-Mini \
  --host 0.0.0.0 --port 8000 \
  --context-length 200000 \
  --max-running-requests 16 \
  --kv-pool-gb 18 \
  --prefix-cache-slots 16
```

Template systemd service files are in [docs/amperegen-qwen4.service](docs/amperegen-qwen4.service) (Qwen4 NVFP4), [docs/amperegen.service](docs/amperegen.service) (Qwen3.8 FP8), and [docs/amperegen-int4.service](docs/amperegen-int4.service) (Qwen3.8 INT4). Update `User`, `WorkingDirectory`, and model paths before installing. On SELinux-enforcing Fedora/RHEL, label the binary `bin_t` if installed under `/home`:

```bash
sudo semanage fcontext -a -t bin_t '/path/to/amperegen/build/amperegen'
sudo restorecon -v /path/to/amperegen/build/amperegen
```

## Tests & Benchmarks

```bash
# Run all GoogleTest unit suites (CPU + synthetic GPU kernels & weight plugins) via CTest
ctest --test-dir build --output-on-failure

# Or filter strictly by label:
ctest --test-dir build --output-on-failure -L cpu   # tool parser, BPE detokenizer, tokenizer + minja, JSON, safetensors
ctest --test-dir build --output-on-failure -L gpu   # GPU discovery, GpuArena, FP8/INT4 plugin self-tests, BF16 TC GEMM

# Individual binaries also support GoogleTest flags (e.g. --gtest_filter=...) and CLI utilities:
./build/amperegen_bpe_detok_tests /path/to/tokenizer.json /path/to/tokenizer_config.json
./build/amperegen_tokenizer_tests --parity /path/to/model_dir

# Standalone GPU self-tests for all compiled weight plugins
./build/amperegen_test --test-weights

# Verify Qwen4-35B-A3B-NVFP4 forward, native MTP, DFlash2 exact greedy parity, and prefill profile
./build/amperegen_test --test-qwen4 --ple-offload cpu --model-dir /path/to/models/Qwen4-35B-A3B-NVFP4
./build/amperegen_test --test-qwen4-mtp --ple-offload cpu --model-dir /path/to/models/Qwen4-35B-A3B-NVFP4
./build/amperegen_test --test-qwen4-dflash --ple-offload cpu --block-size 8 \
  --model-dir /path/to/models/Qwen4-35B-A3B-NVFP4 --draft-dir /path/to/models/Qwen4-35B-A3B-Dflash2
./build/amperegen_test --profile-qwen4-prefill --ple-offload cpu --model-dir /path/to/models/Qwen4-35B-A3B-NVFP4

# Verify Inkling-2-Mini DSpark MTP lossless parity & speedup
./build/amperegen_test --test-inkling2-mtp --model-dir /path/to/models/Inkling-2-Mini

# Standard apples-to-apples OpenAI HTTP/SSE benchmark (zero deps, works against amperegen/SGLang/vLLM)
python3 tools/bench_standard.py --base-url http://127.0.0.1:8000 --preset standard
```

## License

Licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for third-party attributions (`minja`, `nlohmann/json`, `pcre2`, `utf8proc`).
