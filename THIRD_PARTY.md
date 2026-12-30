# Third-Party Attribution

## SGLang (Apache-2.0) & Flash Linear Attention (MIT)
Model math reference, Gated DeltaNet recurrence ordering, DFlash2 speculative decoding architecture
(`DFlash2DraftModel`, `DFlashGroupedConv`, `CandidateSelector`), and the FP8 E4M3 exponent-bias
(`2^120`) BF16 dequantization technique were verified against and inspired by SGLang 0.5.20
(Copyright SGLang Team, Apache License 2.0) and Flash Linear Attention (FLA, MIT License).

## vLLM (Apache-2.0) & mistral-common (Apache-2.0)
Mistral 5 Nano (NemoChonk) architecture math — including Wide Residual 3-stream routing, rank-3
Householder Gated Delta Product (GDP) recurrence, Mamba2 gated RMSNorm, DeepSeek Sparse Attention
(DSA) NoPE MQA + FP8 indexer, Shortcut Latent MXFP4 MoE with Clamped Squared-ReLU, and built-in
MTP — was verified against the Apache-2.0 vLLM reference implementation
([github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)). Tekken v15 tokenization
rules and `[SYSTEM_PROMPT]`/`[MODEL_SETTINGS]`/`[INST]`/`[THINK]`/`[TOOL_CALLS]` chat framing were
verified against `mistral-common` ([github.com/mistralai/mistral-common](https://github.com/mistralai/mistral-common), Apache License 2.0).

## FlashAttention-2 & Marlin (Published Algorithms)
Online-softmax tiled attention in `cpp/kernels/flash_attn.cu` follows the published FlashAttention-2
algorithm (Tri Dao, 2023). The bitwise INT4-to-BF16 unpack helpers in `cpp/weights/redhat_int4/gemm.cu`
follow the published Marlin bitwise dequantization scheme
([github.com/IST-DASLab/marlin](https://github.com/IST-DASLab/marlin), Apache License 2.0).

## FITQ 2.0 (Apache-2.0 / CC-BY-4.0)
The FITQ 2.0 container v2 reader (`cpp/loader/fitq.*`), 15-code trellis codebook (`fq0p5`–`fq6`),
block-A8 quantization, and `sm_80+` INT8 Tensor Core kernels (`cpp/kernels/fitq_kernels.*`) are
implemented from and verified against the FITQ 2.0 specification and reference vectors by
Morrowmake ([github.com/Morrowmake/fitq](https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0).

## sparkinfer-glmrt (Apache-2.0)
The `Q2` SWAR nibble-fold IMAD shortcut (`A + hi * 0xFFFFFFF1u`), hoisted low-bit FITQ 2.0
(`fq0p5`–`fq1p5`) lane-constant decoder layout, and bank-conflict-free shared-memory padding
in `cpp/kernels/fitq_kernels.cu` are adapted from
[github.com/tpurtell/sparkinfer-glmrt](https://github.com/tpurtell/sparkinfer-glmrt) (Apache License 2.0).

## minja (MIT)
Vendored under `third_party/minja/` (Copyright 2024 Google LLC, MIT License,
[third_party/minja/LICENSE](third_party/minja/LICENSE)) for native C++ Jinja2 chat-template execution.

## nlohmann/json (MIT)
Vendored under `third_party/nlohmann/` (Copyright Niels Lohmann, MIT License,
[third_party/nlohmann/LICENSE.MIT](third_party/nlohmann/LICENSE.MIT)) for JSON parsing in `tokenizer.cpp` and `minja`.

## stb_image (Public Domain / MIT)
Vendored as `third_party/stb_image.h` (v2.34, Sean Barrett / nothings, Unlicense / MIT) for zero-dependency PNG/JPEG/BMP/GIF image decoding in the Qwen4 and Muse-Glimmer multimodal vision preprocessors.

## SQLite (Public Domain)
Vendored as the official SQLite 3.55.0 amalgamation under `third_party/sqlite3/` (`sqlite3.c`, `sqlite3.h`, Public Domain — [sqlite.org/copyright.html](https://www.sqlite.org/copyright.html)) for zero-dependency, async WAL persistent numeric telemetry (`--telemetry-db`).

## PCRE2 (BSD-3-Clause) & utf8proc (MIT)
Used for Unicode regex pre-tokenization (`libpcre2-8`) and Unicode normalization (`libutf8proc`); linked dynamically in local builds or statically in portable release packages (`AMPEREGEN_STATIC_DEPS=ON`).

## NVIDIA CUDA Redistributable Libraries (NVIDIA CUDA EULA)
Full prebuilt release packages (`AMPEREGEN_BUNDLE_CUDA=ON`) bundle NVIDIA CUDA redistributable runtime libraries (`libcudart_static`, `libcublas.so.12`, `libcublasLt.so.12`, `cublas64_13.dll`, `cublasLt64_13.dll`) under Attachment A of the NVIDIA CUDA Toolkit End User License Agreement. The `amperegen` source code remains licensed under Apache-2.0.

## Microsoft Visual C++ Redistributable Runtime Libraries
Prebuilt Windows release packages bundle unmodified Release Microsoft Visual C++ CRT runtime libraries (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, and related `Microsoft.VC*.CRT` DLLs) app-locally in `bin/` under the Microsoft Visual Studio License Terms (Distributable Code). The `amperegen` source code remains licensed under Apache-2.0.

## GoogleTest (BSD-3-Clause)
Used strictly for unit test binaries when `AMPEREGEN_BUILD_TESTS=ON` (not linked into the `amperegen` server or `amperegen_test` binaries); resolved via system `GTest` or fetched automatically from [google/googletest](https://github.com/google/googletest) via CMake `FetchContent`.
