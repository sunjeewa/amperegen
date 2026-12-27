# Installation & Setup Guide

Complete installation, source build, GPU configuration recipes, systemd deployment, and API setup for `amperegen`.

## 1. Prebuilt Packages (Linux x86_64)

Every [GitHub Release](https://github.com/sunjeewa/amperegen/releases) provides Linux x86_64 (CUDA 12.8, `sm_80+`) binaries as `.deb`, `.rpm`, and `.tar.gz` in two flavors:

- **Full (`amperegen-full_*`)**: bundles `libcublas` + `libcublasLt` so no CUDA toolkit is required on the host (only an NVIDIA driver).
- **Slim (`amperegen-slim_*`)**: links against the host's installed CUDA/cuBLAS libraries.

```bash
# Debian / Ubuntu
sudo dpkg -i amperegen-full_*.deb

# Fedora / RHEL / Rocky
sudo rpm -Uvh amperegen-full_*.rpm

# Tarball
tar -xzf amperegen-full_*.tar.gz
./amperegen --list-gpus
```

## 2. Building from Source

### Linux (Ubuntu / Debian)

Requires CUDA 12.x (12.8+ for Blackwell `sm_120`), a C++20 compiler, CMake >= 3.24, Ninja, `pkg-config`, `libpcre2-8`, and `libutf8proc`.

```bash
sudo apt-get install -y cmake ninja-build pkg-config libpcre2-dev libutf8proc-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
./build/amperegen --list-gpus
```

Common CMake options:
- `-DCMAKE_CUDA_ARCHITECTURES="80;89;90;120"` (defaults to `native`)
- `-DAMPEREGEN_CPU_ONLY=ON` (build CPU unit tests without CUDA)
- `-DAMPEREGEN_BUILD_TESTS=OFF` (skip GoogleTest targets)
- `-DAMPEREGEN_STATIC_DEPS=ON` (fetch and statically link `pcre2` and `utf8proc`)

### Fedora 44 (GCC 15/16 + CUDA 12.8)

If GCC 15/16 is installed alongside CUDA 12.8, either use `clang++-18` with GCC 15's libstdc++ for `nvcc` host code:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-15 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/clang++-18 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_FLAGS="--compiler-options --gcc-install-dir=/usr/lib/gcc/x86_64-redhat-linux/15"
ninja -C build
```

Or compile with GCC 15 via `NVCC_PREPEND_FLAGS`:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=/usr/local/cuda/bin/nvcc
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler -ccbin /usr/bin/g++-15 -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS -D__cpp_structured_bindings=201606L"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
```

### Windows x64 / Windows ARM64 (RTX Spark, Experimental)

Requires Visual Studio (MSVC C++20), CMake >= 3.24, Ninja, and CUDA 13.4+ (for `win-arm64` / `sm_121`). Dependencies (`pcre2`, `utf8proc`) are fetched and built statically automatically:

```powershell
# From an x64 or ARM64 Native Tools Command Prompt / PowerShell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMPEREGEN_STATIC_DEPS=ON -DCMAKE_CUDA_ARCHITECTURES="89;120"
ninja -C build
.\build\amperegen.exe --list-gpus
```

## 3. Downloading Models

Supported Hugging Face repositories:

| Model | Target Repo | Optional Draft Repo |
|---|---|---|
| Qwen4-35B-A3B FITQ 2.0 (`1.75`/`2.75`/`3.75bpw`) | `Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw` (12 GB) / `2.75bpw` (16 GB) / `3.75bpw` (24 GB) | `RadixArk/Qwen4-35B-A3B-Dflash2` (or omit for built-in MTP) |
| Qwen4-35B-A3B NVFP4 | `RadixArk/Qwen4-35B-A3B-NVFP4` | `RadixArk/Qwen4-35B-A3B-Dflash2` (or omit for built-in MTP) |
| Muse-Glimmer-1.5-30B NVFP4 / BF16 | `Muse-Glimmer-1.5-30B-NVFP4` (or BF16) | `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`b=16`) |
| Qwen3.8-27B FP8 | `Qwen/Qwen3.8-27B-FP8` | `incoai/Qwen3.8-27B-DFlash2` |
| Qwen3.8-27B INT4 | `RedHatAI/Qwen3.8-27B-INT4` | `incoai/Qwen3.8-27B-DFlash2` |
| Inkling-2-Mini | `thinkingmachines/Inkling-2-Mini` | Built-in DSpark MTP |

Example using `huggingface-cli`:

```bash
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/Qwen4-35B-A3B-Dflash2
```

## 4. GPU Config Recipes (`Qwen4-35B-A3B`)

Omit `--draft-path` (and set `--block-size 4` or `8`) to use the built-in MTP drafter instead of DFlash2. Modes with `--ple-offload cpu` hold the 20.5 GB FP8 PLE embedding table in pinned host RAM (`--ple-fp8 auto` automatically compresses FITQ 2.0 exact BF16 PLE from 41.0 GB to 20.5 GB on `< 52 GiB` RAM hosts; `>= 32 GB` system RAM recommended).

### RTX 3060 / 4070 / 5070 (12 GB — FITQ 2.0 `1.75bpw`)

Fits `Qwen4-35B-A3B-FITQ2-1.75bpw` (`8.41 GB` main weights) + `DFlash2 (b=8)` inside 12 GB VRAM (`>= 32 GB` system RAM for `--ple-fp8`):

```bash
# Linux — 79K KV pool + 4 prefix-cache slots + 2 concurrent slots
# (raise to --kv-pool-gb 1.2 --prefix-cache-slots 0 for 118K KV pool)
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-FITQ2-1.75bpw \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu --ple-fp8 on --embed-offload cpu \
  --no-vision --kv-pool-gb 0.8 --max-running-requests 2 \
  --prefix-cache-slots 4 --chunked-prefill-size 1024 \
  --context-length 131072 --host 0.0.0.0 --port 8000
```

```powershell
# Windows 10/11 — 69K KV pool (leaves ~1 GB headroom for Windows DWM)
.\bin\amperegen.exe `
  --model-path C:\models\Qwen4-35B-A3B-FITQ2-1.75bpw `
  --draft-path C:\models\Qwen4-35B-A3B-Dflash2 `
  --ple-offload cpu --ple-fp8 on --embed-offload cpu `
  --no-vision --kv-pool-gb 0.7 --max-running-requests 1 `
  --prefix-cache-slots 0 --chunked-prefill-size 1024 `
  --context-length 65536 --host 0.0.0.0 --port 8000
```

*(For **16 GB** GPUs such as RTX 4060 Ti 16 GB / 5060 Ti 16 GB / 4080 / 5080, `Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw` (`11.8 GB` GPU weights) or `1.75bpw` + `--vision on` fits comfortably.)*

### RTX 3090 / RTX 4090 (24 GB)

**Option A — `NVFP4` (fastest when it fits):** Auto-enables `--ple-offload cpu`, `--embed-offload cpu`, `--dense-fp8 on` (21.0 GB main weights), `chunk=1024`, and ~135K KV tokens with no extra flags:

```bash
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --context-length 131072 \
  --host 0.0.0.0 --port 8000
```

Add `--dense-fp8 full` to free another 0.47 GB VRAM (~185K KV tokens or extra desktop headroom).

**Option B — FITQ 2.0 `3.75bpw` (20% less VRAM, ~148K KV + prefix caching, verified on Windows 11 & Linux):**

```bash
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-FITQ2-3.75bpw \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-fp8 on --kv-pool-gb 1.5 --prefix-cache-slots 4 \
  --context-length 131072 \
  --host 0.0.0.0 --port 8000
```

### RTX 5090 (32 GB)

Auto-enables `--ple-offload cpu`; adding `--dense-fp8 on` yields ~394K KV tokens and 8 prefix cache slots:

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

512K context with native 512K CUDA graphs, 8K prefill chunks, and 1.18M KV tokens (~41 GB VRAM; raise to `--kv-pool-gb 24 --prefix-cache-slots 48` for 2.37M KV tokens):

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

Keeps the entire 44.3 GB model (including PLE) in VRAM with 512K context and 2.37M KV tokens (`--ple-offload gpu` is automatic on >= 56 GB GPUs):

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

### Other Models

```bash
# Muse-Glimmer-1.5-30B NVFP4 + Vision + DFlash2 (b=16) (~18.4 GB total weights; fits 24 GB+ GPUs)
./build/amperegen \
  --model-path /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-path /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --vision on \
  --host 0.0.0.0 --port 8001 --context-length 131072 \
  --max-running-requests 8 --chunked-prefill-size 4096 \
  --block-size 16 --kv-pool-gb 8 --prefix-cache-slots 8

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

### Multimodal Vision (`--vision`)

Both **Qwen4-35B-A3B** (`~0.89 GiB` 27-layer ViT) and **Muse-Glimmer-1.5-30B** (`~1.64 GiB` 50-layer MXFP8+NVFP4 ViT) support native OpenAI `image_url` base64 data URIs (`data:image/png;base64,...`, JPEG, BMP, GIF) with `--vision auto|on|off` (`--no-vision` disables, `--vision-max-pixels N` caps resized pixels).

## 5. Systemd Service Setup

Ready-to-edit unit templates are in [docs/amperegen-qwen4.service](docs/amperegen-qwen4.service), [docs/amperegen.service](docs/amperegen.service), and [docs/amperegen-int4.service](docs/amperegen-int4.service).

```bash
sudo cp docs/amperegen-qwen4.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now amperegen-qwen4.service
curl http://127.0.0.1:8000/health
```

On SELinux-enforcing Fedora/RHEL, if the binary lives under `/home`, label it as `bin_t` so systemd can execute it:

```bash
sudo chcon -t bin_t /path/to/amperegen
```

## 6. OpenAI API & Coding Agents

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`. Use `--served-model-name` to override the model ID advertised by `/v1/models`.

### Streaming Tool Calling Example

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
    "tools": [{"type": "function", "function": {
      "name": "get_weather", "description": "Get current weather",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }}],
    "stream": true
  }'
```

### pi Coding Agent

Add a custom provider in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "amperegen": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "sk-local",
      "models": [{ "id": "Qwen4-35B-A3B-NVFP4", "name": "Qwen4-35B-A3B (local)" }]
    }
  }
}
```

### Claude Code

Claude Code speaks the Anthropic Messages API; point it through a local gateway such as [claude-code-router](https://github.com/musistudio/claude-code-router) or LiteLLM with `http://127.0.0.1:8000/v1` as an OpenAI-compatible upstream. Tool definitions and `tool_calls` deltas pass through end-to-end.

## 7. Running Tests & Benchmarks

```bash
# CPU + GPU GoogleTest suite (81 tests: 62 CPU + 19 GPU; filter with -L cpu or -L gpu)
ctest --test-dir build --output-on-failure

# Qwen4 DFlash2 greedy parity (256/256 short + 48/48 long sparse)
AMPEREGEN_QWEN4_DENSE_FP8=on ./build/amperegen_test --test-qwen4-dflash \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu

# Muse-Glimmer-1.5 DFlash2 greedy parity (256/256 exact) + vision test
./build/amperegen_test --test-muse-glimmer-dflash \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
./build/amperegen_test --test-muse-glimmer-vision \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --image /path/to/test.png --max-new 32

# Standard OpenAI HTTP/SSE benchmark suite
python3 tools/bench_standard.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --preset standard \
  --temperature 0.0
```
