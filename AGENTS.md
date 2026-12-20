# AGENTS.md

Concise operating manual for AI coding agents installing, running, modifying, testing, or benchmarking `amperegen`.

## Project Overview

`amperegen` is a single-binary, zero-Python C++20 + CUDA (`sm_80+`) multimodal LLM inference engine and OpenAI-compatible HTTP/SSE server supporting:
- **Qwen4-35B-A3B-NVFP4** (30 GDN + 10 QSA + 256E NVFP4 MoE + FP8 PLE + 27L ViT Vision; DFlash2 `b=8` or built-in MTP)
- **Muse-Glimmer-1.5-30B** (52L dense NVFP4 or BF16: 39 SWA-2048 + 13 Global NoPE + 50L MXFP8/NVFP4 ViT Vision; DFlash2 `b=16` NVFP4 assistant)
- **Qwen3.8-27B** (`qwen_fp8` and `redhat_int4`; DFlash2)
- **Inkling-2-Mini** (NVFP4 + MXFP8 looped MoE; built-in DSpark MTP)

## Repository Layout

- `cpp/main.cpp` - CLI argument parser and server entrypoint
- `cpp/kernels/` - Custom CUDA kernels (`qwen4_*.cu`, `muse_glimmer*.cu`, `dflash_kernels.cu`, `bf16_gemm.cu`, `flash_attn.cu`, `gdn_kernels.cu`, `norms_rope.cu`, `sampling.cu`)
- `cpp/model/` - Model execution graphs (`qwen4_*.*`, `muse_glimmer_*.*`, `dflash_model.*`, `qwen35_model.*`, `inkling2_*.*`)
- `cpp/vision/` - CPU-only image preprocessors, Lanczos-3/bicubic resize, base64/data-URI decoding, and grid/M-RoPE builders (`qwen4_image_processor.*`, `muse_glimmer_image_processor.*`)
- `cpp/loader/` - Safetensors reader and weight packers (`qwen4_loader.*`, `muse_glimmer_loader.*`, `model_loader.*`, `inkling2_loader.*`)
- `cpp/weights/` - Weight backend plugins (`qwen_fp8/`, `redhat_int4/`)
- `cpp/scheduler/` - Continuous batching, paged KV allocator, hybrid prefix cache, CUDA graph capture (`scheduler.*`)
- `cpp/server/` - HTTP/SSE server, native BPE tokenizer (PCRE2 + utf8proc + minja), streaming tool-call parsers
- `cpp/test_runner.cpp` - Standalone model parity & kernel micro-profiler (`amperegen_test`)
- `tests/` - GoogleTest CPU and GPU test suites
- `tools/bench_standard.py` - Standard apples-to-apples OpenAI HTTP/SSE benchmark harness (`--preset standard`, `--fixed-prompts`, `--compare`)
- `docs/` - `BENCHMARK.md`, `ARCHITECTURE.md`, systemd service templates

## Build Commands

```bash
# Standard Linux CUDA build (defaults to CMAKE_CUDA_ARCHITECTURES=native)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build

# CPU-only unit tests (no CUDA toolkit needed)
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMPEREGEN_CPU_ONLY=ON
ninja -C build-cpu && ctest --test-dir build-cpu --output-on-failure

# Multi-arch portable release build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120" -DAMPEREGEN_PORTABLE=ON
ninja -C build
```

See [INSTALL.md](INSTALL.md) for Fedora 44 (GCC 15/16 + CUDA 12.8) and Windows/RTX Spark builds.

## Running the Server (Key CLI & Hardware Rules)

- Check visible GPUs first: `./build/amperegen --list-gpus`
- **Important CLI flag:** DFlash2 external draft model uses `--draft-path` (NOT `--draft-model`; omitting `--draft-path` falls back to built-in MTP on Qwen4).
- **VRAM / RAM sizing rules for Qwen4-35B-A3B-NVFP4:**
  - Full model with PLE in VRAM: `44.3 GB` (`--ple-offload gpu`, auto on >= 56 GB GPUs).
  - CPU PLE offload (`--ple-offload cpu`): `23.8 GB` VRAM + `20.5 GB` pinned host RAM (requires `>= 32 GB` system RAM).
  - 24 GB GPUs (RTX 3090 / 4090): auto-enables `--ple-offload cpu --embed-offload cpu --dense-fp8 on` (`21.0 GB` main weights, ~135K KV tokens; add `--dense-fp8 full` for ~185K KV).
  - 32 GB GPUs (RTX 5090): use `--ple-offload cpu --dense-fp8 on --kv-pool-gb 4 --prefix-cache-slots 8 --chunked-prefill-size 4096 --context-length 262144`.
  - 64 GB GPUs (CMP 170HX): use `--ple-offload cpu --dense-fp8 on --kv-pool-gb 12 --prefix-cache-slots 16 --chunked-prefill-size 8192 --context-length 524288`.
- **VRAM sizing for Muse-Glimmer-1.5-30B-NVFP4:**
  - Target NVFP4 packed weights + tiled scratch: `14.84 GiB`; DFlash2 `b=16` NVFP4 assistant: `1.87 GB`; 50L MXFP8+NVFP4 Vision tower (`--vision on`): `1.64 GiB` (`~18.4 GiB` total weights; fits 24 GB+ GPUs with zero CPU offload).
- Health check: `GET http://127.0.0.1:8000/health` returns `{"status":"ok"}`.
- On SELinux-enforcing Linux hosts, binaries under `/home` executed by systemd must be labeled `bin_t` (`chcon -t bin_t`).

## Verification & Benchmarking Workflow

Always run these checks after modifying kernels, models, loaders, or scheduler code:

```bash
# 1. Full GoogleTest suite (62 CPU + 19 GPU tests)
ctest --test-dir build --output-on-failure

# 2. Qwen4 & Muse-Glimmer DFlash2 greedy parity
AMPEREGEN_QWEN4_DENSE_FP8=on ./build/amperegen_test --test-qwen4-dflash \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu
./build/amperegen_test --test-muse-glimmer-dflash \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 3. Prefill (512..8K) and graphed C=1/4/8 verify micro-profile
AMPEREGEN_QWEN4_DENSE_FP8=on ./build/amperegen_test --profile-qwen4-prefill \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --ple-offload cpu

# 4. End-to-end A/B HTTP/SSE benchmark (use --fixed-prompts for apples-to-apples A/B)
python3 tools/bench_standard.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --preset standard --fixed-prompts --temperature 0.0 \
  --out /tmp/bench_new.json
python3 tools/bench_standard.py --compare /tmp/bench_base.json /tmp/bench_new.json
```

## Engineering Invariants

1. **Zero runtime dependencies:** Do not introduce Python, PyTorch, or heavy runtime libraries into the `amperegen` server binary.
2. **CUDA-graph safety:** Decode and speculative verify paths (`forward_decode`, `propose_candidates`, `commit_verify`, `materialize_context_kv`) must perform zero host syncs, zero dynamic `cudaMalloc`, and zero pointer changes inside captured regions.
3. **Lossless speculative decoding:** Speculative changes must preserve bit-for-bit greedy parity (`--test-qwen4-dflash` `256/256` + `48/48` EXACT, and matching `text_sha256` in `bench_standard.py --fixed-prompts --temperature 0.0`).
4. **Cross-architecture compatibility:** All CUDA kernels must compile cleanly across `sm_80` (Ampere) through `sm_120`/`sm_121` (Blackwell); guard Hopper/Blackwell-only PTX behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900`.
5. **Repo hygiene:** Never commit private hostnames, IP addresses, local filesystem paths, credentials, or untracked benchmark logs (`local/` is gitignored).
