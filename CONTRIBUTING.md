# Contributing to amperegen

Thanks for your interest in contributing to **amperegen**!

Start from `main`, keep one focused change per pull request, and **open an issue first** before starting a new model family, quantization format, or scheduler architecture change so we can align on scope and verification gates.

If you are using a coding agent, point it at [AGENTS.md](AGENTS.md) as well.

---

## Build and Tests

### CPU-only unit tests (no CUDA toolkit required)

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMPEREGEN_CPU_ONLY=ON
ninja -C build-cpu
ctest --test-dir build-cpu --output-on-failure
```

### Full Linux CUDA build and test suite

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
ctest --test-dir build --output-on-failure
```

Portable multi-architecture check (`sm_80` through `sm_120`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120" -DAMPEREGEN_PORTABLE=ON
ninja -C build
```

See [INSTALL.md](INSTALL.md) for Fedora 44 (GCC 15/16 + CUDA 12.8), Windows, and RTX Spark build notes.

---

## Core Engineering Invariants

1. **Zero runtime dependencies:** Do not introduce Python, PyTorch, or heavy runtime libraries into the `amperegen` server binary. Python scripts under `tools/` are strictly offline benchmark/dev clients.
2. **CUDA-graph safety:** Decode and speculative verify paths (`forward_decode`, `propose_candidates`, `commit_verify`, `materialize_context_kv`) must perform zero host syncs, zero dynamic `cudaMalloc`, and zero pointer changes inside captured regions.
3. **Cross-architecture compatibility (`sm_80`–`sm_121`):** All CUDA kernels must compile cleanly from Ampere (`sm_80`) through Blackwell (`sm_120`/`sm_121`). Guard Hopper/Blackwell-only PTX behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (or `>= 1000` / `>= 1200` as appropriate).
4. **No silent precision drops:** Opt-in compression modes (such as `--dense-fp8`, `--ple-fp8`, or FITQ 2.0) are welcome when explicitly documented and selected, but default paths must not silently degrade precision or drift from reference outputs.

---

## Exactness Contract

Any PR touching kernels, models, loaders, tokenizer, or scheduler code must preserve:

- **Lossless speculative parity:** Drafted output (DFlash2 or built-in MTP) equals plain non-speculative output token-for-token at `temperature=0.0`.
- **Prefix-cache parity:** Warm cached multi-turn execution matches fresh cold prefill.
- **Concurrency parity:** Concurrent requests (`C=4`) match solo (`C=1`) greedy outputs.
- **Chunked-prefill seams:** Chunked prefill and decode produce identical recurrent/KV state across chunk boundaries.
- **Clean recovery:** Request cancellation, reset, or partial draft acceptance leaves subsequent requests unaffected.

Standalone parity commands:

```bash
# Qwen4 DFlash2 greedy parity (256/256 short + 48/48 long)
AMPEREGEN_QWEN4_DENSE_FP8=on ./build/amperegen_test --test-qwen4-dflash \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ple-offload cpu

# Muse-Glimmer-1.5 DFlash2 greedy parity
./build/amperegen_test --test-muse-glimmer-dflash \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

---

## Performance Receipts (Required for Speed PRs)

If your PR claims a throughput or latency improvement, post before-and-after numbers measured on the **same machine, same checkpoint, and same CLI flags** using `tools/bench_standard.py`:

```bash
# Baseline (main)
python3 tools/bench_standard.py \
  --base-url http://127.0.0.1:8000 \
  --model <served-model-name> \
  --preset standard --fixed-prompts --temperature 0.0 \
  --out /tmp/bench_base.json

# Candidate (your branch)
python3 tools/bench_standard.py \
  --base-url http://127.0.0.1:8000 \
  --model <served-model-name> \
  --preset standard --fixed-prompts --temperature 0.0 \
  --out /tmp/bench_new.json

# Side-by-side comparison + greedy text_sha256 check
python3 tools/bench_standard.py --compare /tmp/bench_base.json /tmp/bench_new.json
```

Include in your PR description:
- GPU model, VRAM, system RAM, OS, CUDA version, and exact `amperegen` launch flags.
- The `--compare` table showing speed deltas and matching `text_sha256` hashes (for small <3% gains, alternate base/head runs to rule out thermal drift).

**No matching GPU to test on?** Say so in the PR description — we review every PR either way and can help test on available hardware. **Have a GPU we don't** (for example RTX 3090, 4090, 5070, 5090, or RTX PRO 6000)? Your benchmark receipt is the primary evidence, so please include it!

---

## Privacy, Attribution, and License

- **Repo hygiene:** Never commit private hostnames, LAN IP addresses, personal filesystem paths, API keys, or scratch logs (`local/` is gitignored).
- **Third-party attribution:** When adapting or porting kernel ideas or code from another open-source project, keep compatible licensing (Apache-2.0 / MIT / BSD), credit the original author in the source header, and add an entry to [THIRD_PARTY.md](THIRD_PARTY.md).
- **License:** `amperegen` is licensed under [Apache-2.0](LICENSE). All contributions are submitted under the same license.

---

## Reporting Bugs & Sharing GPU Recipes

- **Bugs:** Include your `amperegen` version, GPU/VRAM/RAM, OS, exact CLI command, startup log or `/dashboard` screenshot, and a minimal request that reproduces the issue. For token-mismatch bugs, include both plain and drafted outputs at `temperature=0.0`.
- **Verified GPU Recipes / Benchmarks:** Open a **GPU Benchmark / Recipe Report** issue with your hardware, exact launch flags, `/dashboard` screenshot, and `bench_standard.py` summary so we can add verified configs to [INSTALL.md](INSTALL.md).
