# amperegen

[![CI](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml/badge.svg)](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Single-binary C++20/CUDA (`sm_80+`) LLM inference engine and OpenAI HTTP/SSE server. Native BPE tokenization, Jinja chat templates, custom Tensor Core kernels, paged KV + hybrid prefix caching, and lossless speculative decoding.

**Highlights on a single 210W CMP 170HX 64GB (`sm_80`) running `Qwen4-35B-A3B-NVFP4` + `DFlash2`:**
- **Prefill:** up to **12,328 tok/s** standalone kernel
- **Decode:** **340 tok/s** 6-domain mean, up to **550 tok/s** peak
- **Serving:** **2.37M** KV token pool (`--ple-offload cpu`), **~18s** cold boot, **102 ms** warm 8K multi-turn TTFT

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for full benchmarks and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for kernel details.

## Supported Models

The model family and weight format are auto-detected from `--model-path`.

| Model | Format | Weights VRAM | Speculative Draft |
|---|---|---:|---|
| [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | NVFP4 MoE + FP8 PLE | 23.8 GB (`--ple-offload cpu`) / 44.3 GB | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) or built-in MTP |
| [`Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 (block-128) | 30.8 GB | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) | INT4 (W4A16 g128) | 19.0 GB | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 + MXFP8 | 17.6 GB | Built-in DSpark MTP |

## Build

Requires CUDA 12.x (12.8+ for `sm_120`), C++20, CMake ≥ 3.24, Ninja, `pkg-config`, `libpcre2-8`, and `libutf8proc`.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

Useful CMake flags: `-DCMAKE_CUDA_ARCHITECTURES="80;89;90;120"` (defaults to `native`), `-DAMPEREGEN_CPU_ONLY=ON` (CPU unit tests without CUDA), `-DAMPEREGEN_BUILD_TESTS=OFF`.

<details>
<summary>Fedora 44 (GCC 15 + CUDA 12.8)</summary>

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=/usr/local/cuda/bin/nvcc
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler -ccbin /usr/bin/g++-15 -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS -D__cpp_structured_bindings=201606L"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
```

</details>

## Run

```bash
# Qwen4-35B-A3B-NVFP4 + DFlash2 (64GB GPU, pinned CPU PLE, 2.37M KV pool)
# Omit --draft-path (and use --block-size 4) to run with the built-in MTP drafter.
./build/amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu \
  --host 0.0.0.0 --port 8000 \
  --context-length 262144 \
  --chunked-prefill-size 8192 \
  --block-size 8 \
  --kv-pool-gb 24 \
  --prefix-cache-slots 48
```

On 24–32 GB GPUs (e.g. RTX 5090), omit the sizing flags to use automatic `< 48 GB` defaults (`--ple-offload cpu`, `--kv-pool-gb auto`, `--chunked-prefill-size 2048`, 4 slots). Run `./build/amperegen --list-gpus` to inspect detected devices.

<details>
<summary>More launch commands & systemd templates</summary>

```bash
# Qwen3.8-27B INT4 + DFlash2
./build/amperegen \
  --model-path /path/to/Qwen3.8-27B-INT4 \
  --draft-path /path/to/Qwen3.8-27B-DFlash2 \
  --host 0.0.0.0 --port 8000 --context-length 200000 \
  --block-size 8 --kv-pool-gb 13 --prefix-cache-slots 48

# Inkling-2-Mini (auto-enables built-in DSpark MTP)
./build/amperegen \
  --model-path /path/to/Inkling-2-Mini \
  --host 0.0.0.0 --port 8000 --context-length 200000 \
  --kv-pool-gb 18 --prefix-cache-slots 16
```

Systemd service templates live in [docs/amperegen-qwen4.service](docs/amperegen-qwen4.service), [docs/amperegen.service](docs/amperegen.service), and [docs/amperegen-int4.service](docs/amperegen-int4.service). On SELinux-enforcing Fedora/RHEL, label binaries under `/home` with `bin_t`.

</details>

## API Usage

The server is OpenAI-compatible:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain paged KV caching in two sentences."}],
    "stream": true
  }
```

Responses stream as OpenAI-style SSE chunks; `--served-model-name` overrides the model name reported by `/v1/models`.

## Tests & Benchmarks

```bash
ctest --test-dir build --output-on-failure          # GoogleTest suite (CPU + GPU; -L cpu / -L gpu)
./build/amperegen_test --test-qwen4-dflash --ple-offload cpu --block-size 8 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --draft-dir /path/to/Qwen4-35B-A3B-Dflash2
python3 tools/bench_standard.py --base-url http://127.0.0.1:8000 --preset standard
```

## License

[Apache-2.0](LICENSE) — see [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices.
