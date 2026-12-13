# amperegen

[![CI](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml/badge.svg)](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Single-binary C++20/CUDA (`sm_80+`) LLM inference engine and OpenAI HTTP/SSE server. Native BPE tokenization, Jinja chat templates, custom Tensor Core kernels, paged KV + hybrid prefix caching, lossless speculative decoding, and OpenAI-compatible streaming tool/function calling.

**Highlights on a single 210W CMP 170HX 64GB (`sm_80`) running `Qwen4-35B-A3B-NVFP4` + `DFlash2`:**
- **Prefill:** up to **12,328 tok/s** standalone kernel
- **Decode:** **340 tok/s** 6-domain mean, up to **550 tok/s** peak
- **Serving:** **2.37M** KV token pool (`--ple-offload cpu`), **~18s** cold boot, **102 ms** warm 8K multi-turn TTFT
- **Agents:** drop-in OpenAI-compatible backend with streaming tool calls — power coding agents like pi or Claude Code (see [API Usage](#api-usage))

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for full benchmarks and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for kernel details.

## Supported Models

The model family and weight format are auto-detected from `--model-path`.

| Model | Format | Weights VRAM | Speculative Draft |
|---|---|---:|---|
| [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | NVFP4 MoE + FP8 PLE | 21.0 GB (`--dense-fp8`) / 23.8 GB (`--ple-offload cpu`) / 44.3 GB | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) or built-in MTP |
| [`Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 (block-128) | 30.8 GB | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) | INT4 (W4A16 g128) | 19.0 GB | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 + MXFP8 | 17.6 GB | Built-in DSpark MTP |

## Verified Hardware

| Hardware | Status |
|---|---|
| NVIDIA CMP 170HX 64GB (`sm_80`, 210W) | Fully benchmarked — see [docs/BENCHMARK.md](docs/BENCHMARK.md) (`512K` context, `12.3K` prefill, `360` avg / `689 tok/s` peak with `--dense-fp8 on`) |
| NVIDIA RTX 4090 24GB (`sm_89`) | Verified on `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`135K`–`185K` KV auto-sized, **470 tok/s** 6-domain mean, **757 tok/s** peak, **14.2K tok/s** prefill, 125K live context) |
| NVIDIA RTX 3090 24GB (`sm_86`) / A100 (`sm_80`) | Supported (`sm_86` uses the same 24 GB auto-profile; portable `sm_80` binaries built & checked in CI) |
| NVIDIA RTX 5090 32GB (`sm_120`, 600W) | Verified — **577 tok/s** 6-domain mean, **910 tok/s** peak (`math`), **21.6K tok/s** prefill, **1,052 tok/s** `C=8` agg, **41 ms** 8K warm TTFT (`394K` KV) — see [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| RTX PRO 6000 (`sm_120`) | Supported, requires CUDA 12.8+ (`-DCMAKE_CUDA_ARCHITECTURES="120"`) |
| Windows x64 (`RTX 30/40/50`) | **Experimental** — native MSVC + CUDA 13.4 binary (`amperegen.exe`) built & CPU-tested in CI; looking for hardware testers |
| NVIDIA RTX Spark (`win-arm64`) / DGX Spark (`linux-aarch64`, `sm_121`) | **Experimental** — CUDA 13.4 `sm_121` builds + unified-memory auto-defaults (`--ple-offload cpu`, `--dense-fp8 on`) verified in CI; awaiting physical `sm_121` hardware testing |

## Build

**Prebuilt packages:** every [GitHub Release](https://github.com/sunjeewa/amperegen/releases) ships Linux x86_64 (CUDA 12.8) assets as `.tar.gz`, `.deb`, and `.rpm` in two flavors — **Slim** (uses the host's cuBLAS) and **Full** (bundles cuBLAS + cuBLASLt, so no CUDA toolkit is needed on the target):

```bash
sudo dpkg -i amperegen-slim_*.deb   # or the -full package, .rpm, or .tar.gz
```

### Building from source

Requires CUDA 12.x (12.8+ for `sm_120`), C++20, CMake ≥ 3.24, Ninja, `pkg-config`, `libpcre2-8`, and `libutf8proc`.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

Useful CMake flags: `-DCMAKE_CUDA_ARCHITECTURES="80;89;90;120"` (defaults to `native`), `-DAMPEREGEN_CPU_ONLY=ON` (CPU unit tests without CUDA), `-DAMPEREGEN_BUILD_TESTS=OFF`.

<details>
<summary>Windows x64 / Windows ARM64 (RTX Spark, Experimental)</summary>

Requires Visual Studio (MSVC C++20), CMake ≥ 3.24, Ninja, and CUDA 13.4+ (for `win-arm64` / `sm_121`). `pcre2` and `utf8proc` are fetched and built statically automatically:

```powershell
# From an x64 or ARM64 Native Tools Command Prompt / PowerShell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMPEREGEN_STATIC_DEPS=ON -DCMAKE_CUDA_ARCHITECTURES="89;120"
ninja -C build
.\build\amperegen.exe --list-gpus
```

</details>

<details>
<summary>Fedora 44 (GCC 15 + CUDA 12.8)</summary>

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=/usr/local/cuda/bin/nvcc
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler -ccbin /usr/bin/g++-15 -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS -D__cpp_structured_bindings=201606L"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
```

</details>

## GPU Config Recipes (`Qwen4-35B-A3B-NVFP4` + `DFlash2`)

Omit `--draft-path` (and use `--block-size 4`) to run with the built-in MTP drafter. Run `./build/amperegen --list-gpus` to inspect detected devices. Modes with `--ple-offload cpu` keep the 20.5 GB PLE table in pinned host RAM (requires `>= 32 GB` system RAM).

### RTX 3090 / RTX 4090 (24 GB)
Auto-enables `--ple-offload cpu`, `--embed-offload cpu`, `--dense-fp8 on` (`21.0 GB` main weights, shared FP8 draft LM head), `chunk=1024`, and auto-sizes KV to **~135K tokens** with zero extra flags:

```bash
./build/amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --context-length 131072 \
  --host 0.0.0.0 --port 8000
```

*Tip: add `--dense-fp8 full` to trim another `0.47 GB` VRAM (**~185K** auto-sized KV tokens or extra desktop headroom).*

### RTX 5090 (32 GB)
Auto-enables `--ple-offload cpu` and `< 48 GB` sizing; adding `--dense-fp8 on` yields **~394K KV tokens + 8 prefix cache slots** (`577` mean / `910 tok/s` peak, `21.6K tok/s` prefill, `1,052 tok/s` `C=8` agg):

```bash
./build/amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu --dense-fp8 on \
  --context-length 262144 \
  --max-running-requests 16 \
  --chunked-prefill-size 4096 \
  --block-size 8 \
  --kv-pool-gb 4 --prefix-cache-slots 8 \
  --host 0.0.0.0 --port 8000
```

### CMP 170HX (64 GB)
`512K` context with native 512K CUDA graphs, `8K` prefill chunks, `1.18M` KV token pool (`~41 GB` total VRAM; raise to `--kv-pool-gb 24 --prefix-cache-slots 48` for `2.37M` KV tokens):

```bash
./build/amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu --dense-fp8 on \
  --context-length 524288 \
  --max-running-requests 16 \
  --chunked-prefill-size 8192 \
  --block-size 8 \
  --kv-pool-gb 12 --prefix-cache-slots 16 \
  --host 0.0.0.0 --port 8000
```

### A100 80 GB / RTX PRO 6000 (96 GB)
Keeps the entire 44.3 GB model (including PLE) resident in VRAM with `512K` context and `2.37M` KV tokens (`--ple-offload gpu` is automatic on `>= 56 GB` GPUs):

```bash
./build/amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload gpu \
  --context-length 524288 \
  --chunked-prefill-size 8192 \
  --block-size 8 \
  --kv-pool-gb 24 --prefix-cache-slots 48 \
  --host 0.0.0.0 --port 8000
```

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

The server is OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`), including **streaming tool/function calling** — tool definitions are parsed per model family and results stream back as `tool_calls` deltas:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
    "tools": [{"type": "function", "function": {
      "name": "get_weather", "description": "Get current weather",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }}],
    "stream": true
  }
```

Responses stream as OpenAI-style SSE chunks; `--served-model-name` overrides the model name reported by `/v1/models`.

### Use with coding agents

Any OpenAI-compatible agent can point straight at amperegen. **pi** connects directly via a custom provider (`~/.pi/agent/models.json`):

```json
{
  "providers": {
    "amperegen": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "sk-local",
      "models": [{ "id": "qwen4-35b-a3b", "name": "Qwen4-35B-A3B (local)" }]
    }
  }
}
```

**Claude Code** speaks the Anthropic Messages API, so route it through a local gateway such as [claude-code-router](https://github.com/musistudio/claude-code-router) or LiteLLM with `http://127.0.0.1:8000` as an OpenAI-compatible upstream. Tool definitions pass through end-to-end, so agent loops (file edits, shell commands) work unmodified.

## Tests & Benchmarks

```bash
ctest --test-dir build --output-on-failure          # GoogleTest suite (CPU + GPU; -L cpu / -L gpu)
./build/amperegen_test --test-qwen4-dflash --ple-offload cpu --block-size 8 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --draft-dir /path/to/Qwen4-35B-A3B-Dflash2
python3 tools/bench_standard.py --base-url http://127.0.0.1:8000 --preset standard
```

## License

[Apache-2.0](LICENSE) — see [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices.
