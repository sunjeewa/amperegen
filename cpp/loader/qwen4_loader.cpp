#include "loader/qwen4_loader.hpp"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "loader/fitq.hpp"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace amperegen {

namespace {

uint64_t host_total_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullTotalPhys);
    return 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    return 0;
#endif
}

inline uint8_t f32_to_fp8_e4m3_host(float f) {
    if (!std::isfinite(f)) return 0;
    uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(f);
    if (a >= 448.0f) return sign | 0x7Eu; // max finite E4M3 = 448.0
    if (a < 0.0009765625f) return sign;   // < 2^-10 -> 0
    uint32_t u = 0;
    std::memcpy(&u, &a, 4);
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp < -6) {
        // subnormal E4M3: step = 2^-9
        int q = static_cast<int>(std::nearbyintf(a * 512.0f));
        if (q <= 0) return sign;
        if (q >= 8) return sign | 0x08u;
        return sign | static_cast<uint8_t>(q);
    }
    int e_bias = exp + 7;
    uint32_t round_bit = (mant >> 19) & 1u;
    uint32_t m3 = (mant >> 20) + round_bit;
    if (m3 >= 8u) {
        m3 = 0u;
        ++e_bias;
    }
    if (e_bias >= 15 && m3 >= 7u) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((e_bias << 3) | (m3 & 0x7u));
}

bool read_file_str(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize((size_t)sz);
    if (sz > 0 && !ifs.read(out.data(), sz)) return false;
    return true;
}

void copy_host_to_dev_chunked(
    const void* src,
    void* dst_dev,
    size_t bytes,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream
) {
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = std::min(stage_cap, bytes - off);
        std::memcpy(h_stage, static_cast<const uint8_t*>(src) + off, chunk);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst_dev) + off, h_stage, chunk, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        off += chunk;
    }
}

__nv_bfloat16* load_bf16_tensor(
    const SafetensorsShards& sf,
    const std::string& name,
    size_t expected_elems,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream
) {
    const auto& ti = sf.info(name);
    if (ti.dtype != DType::BF16) {
        throw std::runtime_error("Qwen4 expected BF16 tensor for " + name);
    }
    if (expected_elems > 0 && (size_t)ti.numel() != expected_elems) {
        throw std::runtime_error("Qwen4 shape mismatch for " + name + ": got " + std::to_string(ti.numel()) +
                                 ", expected " + std::to_string(expected_elems));
    }
    size_t nb = ti.nbytes();
    auto* dst = arena.alloc_typed<__nv_bfloat16>(nb / 2);
    copy_host_to_dev_chunked(sf.data_ptr(name), dst, nb, h_stage, stage_cap, stream);
    return dst;
}

__nv_bfloat16* load_fused_bf16_tensors(
    const SafetensorsShards& sf,
    const std::vector<std::string>& names,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream
) {
    size_t total_bytes = 0;
    for (const auto& n : names) {
        const auto& ti = sf.info(n);
        if (ti.dtype != DType::BF16) throw std::runtime_error("Qwen4 expected BF16 for " + n);
        total_bytes += ti.nbytes();
    }
    auto* dst = arena.alloc_typed<__nv_bfloat16>(total_bytes / 2);
    size_t off = 0;
    for (const auto& n : names) {
        size_t nb = sf.info(n).nbytes();
        copy_host_to_dev_chunked(sf.data_ptr(n), reinterpret_cast<uint8_t*>(dst) + off, nb, h_stage, stage_cap, stream);
        off += nb;
    }
    return dst;
}

float* load_f32_from_any(
    const SafetensorsShards& sf,
    const std::string& name,
    size_t expected_elems,
    GpuArena& arena,
    cudaStream_t stream
) {
    const auto& ti = sf.info(name);
    size_t n = (size_t)ti.numel();
    if (expected_elems > 0 && n != expected_elems) {
        throw std::runtime_error("Qwen4 f32 size mismatch for " + name);
    }
    std::vector<float> tmp(n);
    const uint8_t* raw = sf.data_ptr(name);
    if (ti.dtype == DType::FP32) {
        std::memcpy(tmp.data(), raw, n * 4);
    } else if (ti.dtype == DType::BF16) {
        const auto* b = reinterpret_cast<const __nv_bfloat16*>(raw);
        for (size_t i = 0; i < n; ++i) tmp[i] = __bfloat162float(b[i]);
    } else {
        throw std::runtime_error("Qwen4 unsupported dtype for f32 load: " + name);
    }
    float* dst = arena.alloc_typed<float>(n);
    CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return dst;
}

void load_fp8_from_bf16_tensor(
    const SafetensorsShards& sf,
    const std::string& name,
    int N, int K,
    const WeightBackend* fp8_qb,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    uint8_t* d_stage,
    size_t d_stage_bytes,
    QuantLinearWeight& out,
    cudaStream_t stream
) {
    const auto& ti = sf.info(name);
    if (ti.dtype != DType::BF16) {
        throw std::runtime_error("Qwen4 expected BF16 tensor for FP8 quantize: " + name);
    }
    if ((size_t)ti.numel() != (size_t)N * (size_t)K) {
        throw std::runtime_error("Qwen4 shape mismatch for " + name + ": got " + std::to_string(ti.numel()) +
                                 ", expected " + std::to_string((size_t)N * (size_t)K));
    }
    if (!fp8_qb->quantize_from_bf16_host_chunked(
            reinterpret_cast<const __nv_bfloat16*>(sf.data_ptr(name)),
            N, K, arena, h_stage, stage_cap,
            reinterpret_cast<__nv_bfloat16*>(d_stage), d_stage_bytes,
            out, stream)) {
        throw std::runtime_error("Qwen4 FP8 load-time quantization failed for " + name);
    }
}

void load_fused_fp8_from_bf16_tensors(
    const SafetensorsShards& sf,
    const std::vector<std::string>& names,
    int N, int K,
    const WeightBackend* fp8_qb,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    uint8_t* d_stage,
    size_t d_stage_bytes,
    QuantLinearWeight& out,
    cudaStream_t stream
) {
    size_t total_bytes = 0;
    for (const auto& n : names) {
        const auto& ti = sf.info(n);
        if (ti.dtype != DType::BF16) throw std::runtime_error("Qwen4 expected BF16 for " + n);
        total_bytes += ti.nbytes();
    }
    if (total_bytes != (size_t)N * (size_t)K * sizeof(__nv_bfloat16)) {
        throw std::runtime_error("Qwen4 fused FP8 shape mismatch (total_bytes=" + std::to_string(total_bytes) + ")");
    }
    if (total_bytes > stage_cap) {
        throw std::runtime_error("Qwen4 fused FP8 tensor exceeds host staging buffer");
    }
    size_t off = 0;
    for (const auto& n : names) {
        size_t nb = sf.info(n).nbytes();
        std::memcpy(h_stage + off, sf.data_ptr(n), nb);
        off += nb;
    }
    if (!fp8_qb->quantize_from_bf16_host_chunked(
            reinterpret_cast<const __nv_bfloat16*>(h_stage),
            N, K, arena, h_stage, stage_cap,
            reinterpret_cast<__nv_bfloat16*>(d_stage), d_stage_bytes,
            out, stream)) {
        throw std::runtime_error("Qwen4 fused FP8 load-time quantization failed");
    }
}

void load_hc_weights(
    const SafetensorsShards& sf,
    const std::string& prefix,
    bool has_inject,
    Qwen4HCWeights& out,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream,
    const WeightBackend* fp8_qb = nullptr,
    uint8_t* d_stage = nullptr,
    size_t d_stage_bytes = 0
) {
    constexpr size_t HCH = Qwen4Config::HC_HIDDEN_SIZE;
    constexpr size_t R = Qwen4Config::HC_LOWRANK;
    out.hc_norm = load_bf16_tensor(sf, prefix + ".hc_norm.weight", HCH, arena, h_stage, stage_cap, stream);
    if (fp8_qb != nullptr && d_stage != nullptr) {
        load_fp8_from_bf16_tensor(sf, prefix + ".input_mix_weight_down.weight",
                                  (int)R, (int)HCH, fp8_qb, arena, h_stage, stage_cap, d_stage, d_stage_bytes,
                                  out.w_down_fp8, stream);
        load_fp8_from_bf16_tensor(sf, prefix + ".input_mix_weight_up.weight",
                                  (int)HCH, (int)R, fp8_qb, arena, h_stage, stage_cap, d_stage, d_stage_bytes,
                                  out.w_up_fp8, stream);
        out.w_down     = nullptr;
        out.w_up       = nullptr;
        out.w_down_inj = nullptr;
        out.w_inject   = has_inject
            ? load_bf16_tensor(sf, prefix + ".block_inject_weight.weight", (size_t)Qwen4Config::HC_COUNT * HCH, arena, h_stage, stage_cap, stream)
            : nullptr;
    } else if (has_inject) {
        out.w_down_inj = load_fused_bf16_tensors(
            sf,
            {prefix + ".input_mix_weight_down.weight", prefix + ".block_inject_weight.weight"},
            arena, h_stage, stage_cap, stream);
        out.w_down   = out.w_down_inj;
        out.w_inject = out.w_down_inj + R * HCH;
        out.w_up     = load_bf16_tensor(sf, prefix + ".input_mix_weight_up.weight", HCH * R, arena, h_stage, stage_cap, stream);
    } else {
        out.w_down     = load_bf16_tensor(sf, prefix + ".input_mix_weight_down.weight", R * HCH, arena, h_stage, stage_cap, stream);
        out.w_down_inj = out.w_down;
        out.w_inject   = nullptr;
        out.w_up       = load_bf16_tensor(sf, prefix + ".input_mix_weight_up.weight", HCH * R, arena, h_stage, stage_cap, stream);
    }
}

void load_qsa_weights(
    const SafetensorsShards& sf,
    const std::string& prefix,
    Qwen4QsaLayerWeights& out,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream,
    const WeightBackend* fp8_qb = nullptr,
    uint8_t* d_stage = nullptr,
    size_t d_stage_bytes = 0
) {
    if (fp8_qb != nullptr && d_stage != nullptr) {
        load_fused_fp8_from_bf16_tensors(
            sf,
            {prefix + ".q_proj.weight", prefix + ".k_proj.weight", prefix + ".v_proj.weight"},
            Qwen4Config::ATTN_QKV_DIM, Qwen4Config::HIDDEN_SIZE,
            fp8_qb, arena, h_stage, stage_cap, d_stage, d_stage_bytes,
            out.w_qkv_fp8, stream);
        out.w_qkv_iqk  = nullptr;
        out.w_qkv      = nullptr;
        out.w_index_qk = load_bf16_tensor(
            sf, prefix + ".indexer.index_qk_proj.weight",
            (size_t)Qwen4Config::INDEX_QK_DIM * Qwen4Config::HIDDEN_SIZE, arena, h_stage, stage_cap, stream);
        load_fp8_from_bf16_tensor(
            sf, prefix + ".o_proj.weight",
            Qwen4Config::HIDDEN_SIZE, Qwen4Config::ATTN_Q_DIM,
            fp8_qb, arena, h_stage, stage_cap, d_stage, d_stage_bytes,
            out.w_o_fp8, stream);
        out.w_o = nullptr;
    } else {
        out.w_qkv_iqk = load_fused_bf16_tensors(
            sf,
            {prefix + ".q_proj.weight", prefix + ".k_proj.weight", prefix + ".v_proj.weight",
             prefix + ".indexer.index_qk_proj.weight"},
            arena, h_stage, stage_cap, stream);
        out.w_qkv      = out.w_qkv_iqk;
        out.w_index_qk = out.w_qkv_iqk + (size_t)Qwen4Config::ATTN_QKV_DIM * Qwen4Config::HIDDEN_SIZE;
        out.w_o        = load_bf16_tensor(sf, prefix + ".o_proj.weight", (size_t)Qwen4Config::HIDDEN_SIZE * Qwen4Config::ATTN_Q_DIM, arena, h_stage, stage_cap, stream);
    }
    out.q_norm = load_bf16_tensor(sf, prefix + ".q_norm.weight", Qwen4Config::ATTN_HEAD_DIM, arena, h_stage, stage_cap, stream);
    out.k_norm = load_bf16_tensor(sf, prefix + ".k_norm.weight", Qwen4Config::ATTN_HEAD_DIM, arena, h_stage, stage_cap, stream);
    out.index_q_norm = load_bf16_tensor(sf, prefix + ".indexer.q_layernorm.weight", Qwen4Config::INDEX_HEAD_DIM, arena, h_stage, stage_cap, stream);
    out.index_k_norm = load_bf16_tensor(sf, prefix + ".indexer.k_layernorm.weight", Qwen4Config::INDEX_HEAD_DIM, arena, h_stage, stage_cap, stream);
}

// ============================================================================
// FITQ Qwen4 Loader Helpers (FORMAT.md v1 — packed / plain8 / int8row / exact)
// ============================================================================
size_t fitq_numel_shape(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) n *= (size_t)d;
    return n;
}

bool fitq_is_quant_linear(const FitqFile& ff, const std::string& name) {
    const auto& rec = ff.require_known(name);
    return rec.kind == FitqKind::PACKED || rec.kind == FitqKind::PLAIN8;
}

__nv_bfloat16* fitq_load_exact_bf16(
    const FitqFile& ff,
    const std::string& name,
    size_t expected_elems,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream
) {
    const auto& rec = ff.require_known(name);
    if (rec.kind != FitqKind::EXACT || rec.dtype != FitqExactDType::BF16) {
        throw std::runtime_error("FITQ Qwen4 expected exact BF16 tensor for " + name);
    }
    size_t numel = fitq_numel_shape(rec.shape);
    if (expected_elems > 0 && numel != expected_elems) {
        throw std::runtime_error("FITQ Qwen4 shape mismatch for " + name + ": got " + std::to_string(numel) +
                                 ", expected " + std::to_string(expected_elems));
    }
    size_t nb = numel * 2;
    auto* dst = arena.alloc_typed<__nv_bfloat16>(numel);
    copy_host_to_dev_chunked(ff.part_ptr(rec, "data"), dst, nb, h_stage, stage_cap, stream);
    return dst;
}

__nv_bfloat16* fitq_load_fused_exact_bf16(
    const FitqFile& ff,
    const std::vector<std::string>& names,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream
) {
    size_t total_elems = 0;
    for (const auto& n : names) {
        const auto& rec = ff.require_known(n);
        if (rec.kind != FitqKind::EXACT || rec.dtype != FitqExactDType::BF16) {
            throw std::runtime_error("FITQ Qwen4 expected exact BF16 for " + n);
        }
        total_elems += fitq_numel_shape(rec.shape);
    }
    auto* dst = arena.alloc_typed<__nv_bfloat16>(total_elems);
    size_t off = 0;
    for (const auto& n : names) {
        const auto& rec = ff.require_known(n);
        size_t nb = fitq_numel_shape(rec.shape) * 2;
        copy_host_to_dev_chunked(ff.part_ptr(rec, "data"), reinterpret_cast<uint8_t*>(dst) + off, nb, h_stage, stage_cap, stream);
        off += nb;
    }
    return dst;
}

float* fitq_load_exact_f32(
    const FitqFile& ff,
    const std::string& name,
    size_t expected_elems,
    GpuArena& arena,
    cudaStream_t stream
) {
    const auto& rec = ff.require_known(name);
    if (rec.kind != FitqKind::EXACT) {
        throw std::runtime_error("FITQ Qwen4 expected exact tensor for f32 load: " + name);
    }
    size_t n = fitq_numel_shape(rec.shape);
    if (expected_elems > 0 && n != expected_elems) {
        throw std::runtime_error("FITQ Qwen4 f32 size mismatch for " + name);
    }
    const uint8_t* raw = ff.part_ptr(rec, "data");
    std::vector<float> tmp(n);
    if (rec.dtype == FitqExactDType::F32) {
        std::memcpy(tmp.data(), raw, n * 4);
    } else if (rec.dtype == FitqExactDType::BF16) {
        const auto* b = reinterpret_cast<const __nv_bfloat16*>(raw);
        for (size_t i = 0; i < n; ++i) tmp[i] = __bfloat162float(b[i]);
    } else if (rec.dtype == FitqExactDType::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) tmp[i] = fitq_f16_to_f32(h[i]);
    } else {
        throw std::runtime_error("FITQ Qwen4 unsupported exact dtype for f32 load: " + name);
    }
    float* dst = arena.alloc_typed<float>(n);
    CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return dst;
}

int64_t* fitq_load_exact_i64(
    const FitqFile& ff,
    const std::string& name,
    size_t expected_elems,
    GpuArena& arena,
    cudaStream_t stream
) {
    const auto& rec = ff.require_known(name);
    if (rec.kind != FitqKind::EXACT || rec.dtype != FitqExactDType::I64) {
        throw std::runtime_error("FITQ Qwen4 expected exact I64 tensor for " + name);
    }
    size_t n = fitq_numel_shape(rec.shape);
    if (expected_elems > 0 && n != expected_elems) {
        throw std::runtime_error("FITQ Qwen4 I64 size mismatch for " + name);
    }
    int64_t* dst = arena.alloc_typed<int64_t>(n);
    CUDA_CHECK(cudaMemcpyAsync(dst, ff.part_ptr(rec, "data"), n * 8, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return dst;
}

FitqLinearWeight fitq_load_linear(
    const FitqFile& ff,
    const std::string& name,
    int expected_N,
    int expected_K,
    const std::unordered_map<std::string, const uint32_t*>& sign_ptrs,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream
) {
    const auto& rec = ff.require_known(name);
    if (rec.kind != FitqKind::PACKED && rec.kind != FitqKind::PLAIN8) {
        throw std::runtime_error("FITQ Qwen4 expected packed/plain8 for " + name + ", got " + rec.kind_str);
    }
    if (rec.shape.size() != 2 || rec.shape[0] != expected_N || rec.shape[1] != expected_K) {
        throw std::runtime_error("FITQ Qwen4 shape mismatch for " + name);
    }
    if (rec.rot_in > 8192 || rec.rot_out > 128) {
        throw std::runtime_error("FITQ Qwen4 unsupported rot_in=" + std::to_string(rec.rot_in) +
                                 " rot_out=" + std::to_string(rec.rot_out) + " for " + name);
    }
    FitqLinearWeight w;
    w.N = expected_N;
    w.K = expected_K;
    w.rot_in = (uint16_t)rec.rot_in;
    w.rot_out = (uint16_t)rec.rot_out;
    w.a8_block_size = (uint16_t)ff.a8_block_size();
    if (rec.rot_in > 1) {
        auto it = sign_ptrs.find(rec.sign_in);
        if (it == sign_ptrs.end()) {
            throw std::runtime_error("FITQ Qwen4 missing in_signs '" + rec.sign_in + "' for " + name);
        }
        w.in_signs = it->second;
    }
    if (rec.rot_out > 1) {
        const auto& osp = rec.part("out_signs");
        auto* d_os = arena.alloc_typed<uint32_t>(osp.nbytes / 4);
        copy_host_to_dev_chunked(ff.part_ptr(rec, "out_signs"), d_os, osp.nbytes, h_stage, stage_cap, stream);
        w.out_signs = d_os;
    }

    const std::string data_part = (rec.kind == FitqKind::PACKED) ? "streams" : "u8";
    const auto& dp = rec.part(data_part);
    void* d_data = arena.alloc(dp.nbytes, 256);
    copy_host_to_dev_chunked(ff.part_ptr(rec, data_part), d_data, dp.nbytes, h_stage, stage_cap, stream);
    w.data = d_data;
    w.code_id = (rec.kind == FitqKind::PACKED) ? (uint8_t)rec.code : (uint8_t)FitqCode::PLAIN8;

    // FITQ 2.0 unconditional FP32 s_row (FORMAT.md §1.2.9)
    const float* sr32 = reinterpret_cast<const float*>(ff.part_ptr(rec, "s_row"));
    const float mult = (rec.kind == FitqKind::PACKED) ? rec.unit : 1.0f;
    std::vector<float> sr_eff((size_t)expected_N);
    for (int r = 0; r < expected_N; ++r) {
        sr_eff[(size_t)r] = mult * sr32[r];
    }
    float* d_sr = arena.alloc_typed<float>((size_t)expected_N);
    copy_host_to_dev_chunked(sr_eff.data(), d_sr, (size_t)expected_N * sizeof(float), h_stage, stage_cap, stream);
    w.s_row_eff = d_sr;
    return w;
}

void fitq_load_hc_weights(
    const FitqFile& ff,
    const std::string& prefix,
    bool has_inject,
    const std::unordered_map<std::string, const uint32_t*>& sign_ptrs,
    Qwen4HCWeights& out,
    GpuArena& arena,
    uint8_t* h_stage,
    size_t stage_cap,
    cudaStream_t stream,
    bool unrotate_hc_bf16 = false,
    GpuArena* tmp_arena = nullptr,
    float* d_tmp_f32 = nullptr
) {
    constexpr size_t HCH = Qwen4Config::HC_HIDDEN_SIZE;
    constexpr size_t R = Qwen4Config::HC_LOWRANK;
    out.hc_norm = fitq_load_exact_bf16(ff, prefix + ".hc_norm.weight", HCH, arena, h_stage, stage_cap, stream);
    const std::string n_down = prefix + ".input_mix_weight_down.weight";
    const std::string n_up   = prefix + ".input_mix_weight_up.weight";
    const std::string n_inj  = prefix + ".block_inject_weight.weight";
    const bool down_q = fitq_is_quant_linear(ff, n_down);
    const bool up_q   = fitq_is_quant_linear(ff, n_up);

    if ((down_q || up_q) && unrotate_hc_bf16 && tmp_arena != nullptr && d_tmp_f32 != nullptr) {
        auto unpack_into = [&](const std::string& name, int N, int K, __nv_bfloat16* dst) {
            if (fitq_is_quant_linear(ff, name)) {
                tmp_arena->reset();
                FitqLinearWeight w_tmp = fitq_load_linear(ff, name, N, K, sign_ptrs, *tmp_arena, h_stage, stage_cap, stream);
                fitq_dequant_unrotate_to_bf16_launch(w_tmp, dst, d_tmp_f32, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                const auto& rec = ff.require_known(name);
                if (rec.kind != FitqKind::EXACT || rec.dtype != FitqExactDType::BF16) {
                    throw std::runtime_error("FITQ HC expected exact bf16 for " + name);
                }
                copy_host_to_dev_chunked(ff.part_ptr(rec, "data"), dst, (size_t)N * K * 2, h_stage, stage_cap, stream);
            }
        };
        const size_t down_rows = R + (has_inject ? (size_t)Qwen4Config::HC_COUNT : 0ULL);
        out.w_down_inj = arena.alloc_typed<__nv_bfloat16>(down_rows * HCH);
        out.w_down = out.w_down_inj;
        unpack_into(n_down, (int)R, (int)HCH, out.w_down_inj);
        if (has_inject) {
            out.w_inject = out.w_down_inj + R * HCH;
            const auto& r_inj = ff.require_known(n_inj);
            if (r_inj.kind != FitqKind::EXACT || r_inj.dtype != FitqExactDType::BF16) {
                throw std::runtime_error("FITQ HC expected exact bf16 for " + n_inj);
            }
            copy_host_to_dev_chunked(
                ff.part_ptr(r_inj, "data"), out.w_inject,
                (size_t)Qwen4Config::HC_COUNT * HCH * 2, h_stage, stage_cap, stream);
        } else {
            out.w_inject = nullptr;
        }
        out.w_up = arena.alloc_typed<__nv_bfloat16>(HCH * R);
        unpack_into(n_up, (int)HCH, (int)R, out.w_up);
        out.w_down_fitq = {};
        out.w_up_fitq = {};
        return;
    }

    if (down_q || up_q) {
        if (down_q) {
            out.w_down_fitq = fitq_load_linear(ff, n_down, (int)R, (int)HCH, sign_ptrs, arena, h_stage, stage_cap, stream);
            out.w_down = nullptr;
        } else {
            out.w_down = fitq_load_exact_bf16(ff, n_down, R * HCH, arena, h_stage, stage_cap, stream);
        }
        if (up_q) {
            out.w_up_fitq = fitq_load_linear(ff, n_up, (int)HCH, (int)R, sign_ptrs, arena, h_stage, stage_cap, stream);
            out.w_up = nullptr;
        } else {
            out.w_up = fitq_load_exact_bf16(ff, n_up, HCH * R, arena, h_stage, stage_cap, stream);
        }
        out.w_down_inj = nullptr;
        out.w_inject = has_inject
            ? fitq_load_exact_bf16(ff, n_inj, (size_t)Qwen4Config::HC_COUNT * HCH, arena, h_stage, stage_cap, stream)
            : nullptr;
    } else if (has_inject) {
        out.w_down_inj = fitq_load_fused_exact_bf16(ff, {n_down, n_inj}, arena, h_stage, stage_cap, stream);
        out.w_down = out.w_down_inj;
        out.w_inject = out.w_down_inj + R * HCH;
        out.w_up = fitq_load_exact_bf16(ff, n_up, HCH * R, arena, h_stage, stage_cap, stream);
    } else {
        out.w_down = fitq_load_exact_bf16(ff, n_down, R * HCH, arena, h_stage, stage_cap, stream);
        out.w_down_inj = out.w_down;
        out.w_inject = nullptr;
        out.w_up = fitq_load_exact_bf16(ff, n_up, HCH * R, arena, h_stage, stage_cap, stream);
    }
}

void load_qwen4_fitq_weights(
    const std::string& model_dir,
    const std::string& fitq_path,
    Qwen4Weights& out,
    const std::string& ple_offload,
    cudaStream_t stream,
    const std::string& embed_offload_arg,
    const std::string& dense_fp8_arg = "auto",
    const std::string& ple_fp8_arg = "auto"
) {
    auto t0 = std::chrono::steady_clock::now();
    const char* verify_env = std::getenv("AMPEREGEN_FITQ_VERIFY_SHA256");
    bool verify_sha256 = (verify_env && std::string(verify_env) == "1");

    FitqFile ff;
    ff.open(fitq_path, verify_sha256);
    if (ff.is_partial()) {
        throw std::runtime_error("FITQ Qwen4 refuses partial artifact: " + fitq_path);
    }
    if (ff.source_files().count("config.json") > 0) {
        ff.verify_source_file("config.json");
    }
    if (!ff.activation_route().empty() && ff.activation_route() != "a8") {
        fprintf(stderr, "[qwen4_loader] Warning: FITQ activation_route='%s' (running A8 INT8 Tensor Core route)\n",
                ff.activation_route().c_str());
    }

    constexpr size_t H = Qwen4Config::HIDDEN_SIZE;
    constexpr size_t E = Qwen4Config::NUM_EXPERTS;
    constexpr size_t I = Qwen4Config::MOE_INTER;
    constexpr size_t W13_ROWS = Qwen4Config::MOE_W13_ROWS; // 1024
    const std::string ple_p = "model.language_model.layers." + std::to_string(Qwen4Config::PLE_LAYER_IDX) + ".ple";
    const std::string embed_name = ff.names().embedding.empty()
        ? std::string("model.language_model.embed_tokens.weight") : ff.names().embedding;
    const std::string head_name = ff.names().head.empty()
        ? std::string("lm_head.weight") : ff.names().head;

    // 1) Inspect 128 PLE n-gram shards (supports exact BF16, exact F8_E4M3, int8row, and packedrow!)
    const std::string ple_shard_prefix = ple_p + ".ple_embedding.ngram_embedding.shard_";
    const auto& ple_s0 = ff.require_known(ple_shard_prefix + "0.weight");
    const FitqKind ple_kind = ple_s0.kind;
    const FitqExactDType ple_exact_dt = ple_s0.dtype;
    int64_t ple_total_rows = 0;
    for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
        const auto& rec = ff.require_known(ple_shard_prefix + std::to_string(s) + ".weight");
        if (rec.kind != ple_kind || rec.shape.size() != 2 || rec.shape[1] != Qwen4Config::PLE_HEAD_DIM) {
            throw std::runtime_error("FITQ Qwen4 PLE shard kind/shape mismatch on shard " + std::to_string(s));
        }
        ple_total_rows += rec.shape[0];
    }

    // 2) Decide PLE & embed placement
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    int cur_dev = 0;
    cudaDeviceProp dev_prop{};
    bool is_integrated = false;
    if (cudaGetDevice(&cur_dev) == cudaSuccess &&
        cudaGetDeviceProperties(&dev_prop, cur_dev) == cudaSuccess) {
        is_integrated = (dev_prop.integrated != 0);
    }

    // For exact BF16 PLE (40.96 GB): optionally compress to scaled FP8 E4M3 (20.48 GB) via --ple-fp8,
    // AMPEREGEN_PLE_FP8=1, or automatically on <52 GiB RAM hosts (or <64 GiB VRAM when --ple-offload gpu)
    // so 32 GB RAM PCs (e.g. RTX 3060 12 GB + 32 GB RAM) can run exact-table FITQ 2.0 checkpoints cleanly!
    bool ple_bf16_to_fp8 = false;
    if (ple_kind == FitqKind::EXACT && ple_exact_dt == FitqExactDType::BF16) {
        std::string pmode = ple_fp8_arg;
        if (pmode.empty() || pmode == "auto") {
            const char* pfp8 = std::getenv("AMPEREGEN_PLE_FP8");
            if (pfp8 && pfp8[0]) pmode = pfp8;
        }
        if (pmode == "on" || pmode == "1" || pmode == "true" || pmode == "fp8") {
            ple_bf16_to_fp8 = true;
        } else if (pmode == "off" || pmode == "0" || pmode == "false" || pmode == "bf16") {
            ple_bf16_to_fp8 = false;
        } else {
            uint64_t ram_b = host_total_ram_bytes();
            bool want_gpu_tight = (ple_offload == "gpu" || ple_offload == "vram") &&
                                  (total_b < (64ULL * 1024 * 1024 * 1024));
            if ((ram_b > 0 && ram_b < (52ULL * 1024 * 1024 * 1024)) || want_gpu_tight) {
                ple_bf16_to_fp8 = true;
                fprintf(stderr,
                        "[qwen4_loader] Compressing exact BF16 PLE (41.0 GB) -> scaled FP8 E4M3 (20.5 GB) "
                        "(host RAM=%.1f GiB, GPU VRAM=%.1f GiB)\n",
                        ram_b / (1024.0 * 1024.0 * 1024.0),
                        total_b / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    size_t ple_total_bytes = 0;
    if (ple_kind == FitqKind::EXACT && ple_exact_dt == FitqExactDType::BF16) {
        ple_total_bytes = (size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM * (ple_bf16_to_fp8 ? 1ULL : 2ULL);
    } else if (ple_kind == FitqKind::EXACT && ple_exact_dt == FitqExactDType::F8_E4M3) {
        ple_total_bytes = (size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM;
    } else if (ple_kind == FitqKind::INT8ROW) {
        ple_total_bytes = (size_t)ple_total_rows * (Qwen4Config::PLE_HEAD_DIM + sizeof(uint16_t));
    } else if (ple_kind == FitqKind::PACKEDROW) {
        const FitqCodeSpec* pspec = fitq_code_spec(ple_s0.code);
        int rw = fitq_row_words(*pspec, Qwen4Config::PLE_HEAD_DIM);
        ple_total_bytes = (size_t)ple_total_rows * ((size_t)rw * 4ULL + sizeof(uint16_t));
    } else {
        throw std::runtime_error("FITQ Qwen4 unsupported PLE table kind: " + ple_s0.kind_str);
    }

    bool ple_on_gpu = true;
    if (ple_offload == "cpu" || ple_offload == "host") {
        ple_on_gpu = false;
    } else if (ple_offload == "gpu" || ple_offload == "vram") {
        ple_on_gpu = true;
    } else {
        uint64_t need_gpu = ple_total_bytes + 32ULL * 1024 * 1024 * 1024;
        ple_on_gpu = !is_integrated && (total_b >= need_gpu);
    }

    std::string embed_mode = embed_offload_arg;
    if (embed_mode.empty() || embed_mode == "auto") {
        const char* env_emb = std::getenv("AMPEREGEN_QWEN4_EMBED_OFFLOAD");
        if (env_emb && env_emb[0]) embed_mode = env_emb;
    }
    bool embed_on_gpu = true;
    if (embed_mode == "cpu" || embed_mode == "host") {
        embed_on_gpu = false;
    } else if (embed_mode == "gpu" || embed_mode == "vram") {
        embed_on_gpu = true;
    } else {
        embed_on_gpu = (total_b >= (20ULL * 1024 * 1024 * 1024));
    }

    // Unrotate tiny plain8/packed HC projections into fused BF16 for fast fused HC TC kernels.
    const char* hc_bf16_env = std::getenv("AMPEREGEN_FITQ_HC_BF16");
    const bool unrotate_hc_bf16 = !(hc_bf16_env && std::string(hc_bf16_env) == "0");

    // Optional load-time unpack of FITQ2's ~4% dense projections (GDN/QSA + lm_head) to FP8 or fused BF16.
    // Default ("auto" / "off") keeps 100% pure FITQ2 with zero extra VRAM for low-VRAM GPUs.
    std::string fitq_dense_arg = dense_fp8_arg;
    if (fitq_dense_arg.empty() || fitq_dense_arg == "auto") {
        const char* env_dfp8 = std::getenv("AMPEREGEN_QWEN4_DENSE_FP8");
        if (env_dfp8 && env_dfp8[0]) fitq_dense_arg = env_dfp8;
    }
    int fitq_dense_mode = 0; // 0=pure FITQ2, 1=FP8 E4M3 (+~0.5GB), 2=fused BF16 (+~2.2GB)
    if (fitq_dense_arg == "on" || fitq_dense_arg == "1" || fitq_dense_arg == "true" ||
        fitq_dense_arg == "fp8" || fitq_dense_arg == "full" || fitq_dense_arg == "all") {
        fitq_dense_mode = 1;
    } else if (fitq_dense_arg == "bf16") {
        fitq_dense_mode = 2;
    }
    const WeightBackend* fp8_qb = nullptr;
    if (fitq_dense_mode == 1) {
        fp8_qb = WeightRegistry::find("qwen_fp8");
        if (!fp8_qb) {
            throw std::runtime_error("FITQ2 --dense-fp8 mode requires the compiled 'qwen_fp8' weight plugin");
        }
    }

    auto is_fitq_dense_gdn_qsa = [&](const std::string& name) -> bool {
        return name.find(".linear_attn.in_proj_qkv.") != std::string::npos ||
               name.find(".linear_attn.in_proj_z.") != std::string::npos ||
               name.find(".linear_attn.out_proj.") != std::string::npos ||
               name.find(".self_attn.q_proj.") != std::string::npos ||
               name.find(".self_attn.k_proj.") != std::string::npos ||
               name.find(".self_attn.v_proj.") != std::string::npos ||
               name.find(".self_attn.o_proj.") != std::string::npos ||
               name.find(".self_attn.indexer.index_qk_proj.") != std::string::npos;
    };

    // 3) Compute exact main_arena size from FITQ 2.0 manifest records (excluding visual, mtp, PLE shards)
    size_t main_bytes = 0;
    for (const auto& kv : ff.records()) {
        const auto& name = kv.first;
        const auto& rec = kv.second;
        if (name.rfind("model.visual.", 0) == 0) continue;
        if (name.rfind("VISION.", 0) == 0) continue;
        if (name.rfind("mtp.", 0) == 0) continue;
        if (name.rfind("MTP.", 0) == 0) continue;
        if (name.rfind(ple_shard_prefix, 0) == 0) continue;
        if (name == embed_name && !embed_on_gpu) continue;
        if (unrotate_hc_bf16 && (rec.kind == FitqKind::PLAIN8 || rec.kind == FitqKind::PACKED) &&
            (name.find("input_mix_weight_") != std::string::npos ||
             name.find(".shared_expert.") != std::string::npos) &&
            rec.shape.size() == 2) {
            main_bytes += (size_t)rec.shape[0] * (size_t)rec.shape[1] * sizeof(__nv_bfloat16) + 512;
            continue;
        }
        if (fitq_dense_mode != 0 && (rec.kind == FitqKind::PLAIN8 || rec.kind == FitqKind::PACKED) &&
            rec.shape.size() == 2 && (is_fitq_dense_gdn_qsa(name) || name == head_name)) {
            const size_t nr = (size_t)rec.shape[0], nc = (size_t)rec.shape[1];
            const bool is_iqk = (name.find(".indexer.index_qk_proj.") != std::string::npos);
            if (fitq_dense_mode == 2 || is_iqk) {
                main_bytes += nr * nc * sizeof(__nv_bfloat16) + 65536;
            } else {
                // FP8 weight + block-128 scales (with generous headroom for fused qkvz/qkv)
                main_bytes += nr * nc + ((nr + 127) / 128) * ((nc + 127) / 128) * 16 + 65536;
            }
            continue;
        }
        if (rec.kind == FitqKind::SIGNS) {
            main_bytes += rec.part("bits").nbytes + 256;
        } else if (rec.kind == FitqKind::PACKED) {
            main_bytes += rec.part("streams").nbytes + (size_t)rec.shape[0] * sizeof(float)
                        + (rec.rot_out > 1 ? rec.part("out_signs").nbytes : 0) + 512;
        } else if (rec.kind == FitqKind::PLAIN8) {
            main_bytes += rec.part("u8").nbytes + (size_t)rec.shape[0] * sizeof(float)
                        + (rec.rot_out > 1 ? rec.part("out_signs").nbytes : 0) + 512;
        } else if (rec.kind == FitqKind::INT8ROW) {
            main_bytes += rec.part("u8").nbytes + rec.part("scale").nbytes + 512;
        } else if (rec.kind == FitqKind::EXACT) {
            size_t nb = rec.part("data").nbytes;
            main_bytes += nb * 2 + 256;
        }
    }
    main_bytes += (size_t)Qwen4Config::NUM_LAYERS * 2 * E * sizeof(FitqExpertDesc) + 64ULL * 1024 * 1024;
    out.main_arena.init(main_bytes);

    out.is_fitq = true;
    out.fitq_a8_block_size = ff.a8_block_size();
    out.embed_on_gpu = embed_on_gpu;
    out.dense_fp8 = (fitq_dense_mode == 1);
    out.fitq_model_type = ff.model_type();
    out.fitq_config_sha256 = ff.model_config_sha256();
    out.fitq_weights_sha256 = ff.weights_sha256();

    constexpr size_t STAGE_CAP = 320ULL * 1024 * 1024;
    uint8_t* h_stage = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_stage, STAGE_CAP));
    GpuArena hc_tmp_arena;
    float* d_hc_f32_tmp = nullptr;
    if (unrotate_hc_bf16) {
        hc_tmp_arena.init(8ULL * 1024 * 1024);
        CUDA_CHECK(cudaMalloc(&d_hc_f32_tmp, (size_t)Qwen4Config::HC_HIDDEN_SIZE * Qwen4Config::HC_LOWRANK * sizeof(float)));
    }
    GpuArena dense_tmp_arena;
    float* d_dense_f32_tmp = nullptr;
    __nv_bfloat16* d_dense_bf16_tmp = nullptr;
    if (fitq_dense_mode != 0) {
        dense_tmp_arena.init(24ULL * 1024 * 1024);
        CUDA_CHECK(cudaMalloc(&d_dense_f32_tmp, (size_t)Qwen4Config::GDN_CONV_DIM * H * sizeof(float)));
        if (fitq_dense_mode == 1) {
            CUDA_CHECK(cudaMalloc(&d_dense_bf16_tmp, (size_t)Qwen4Config::GDN_QKVZ_DIM * H * sizeof(__nv_bfloat16)));
        }
    }
    size_t expert_code_hist[FITQ_NUM_CODES] = {};
    std::string ple_fmt_label;
    bool lm_unpacked_dense = false;

    try {
        // A) Upload all unique target SIGNS vectors in a single coalesced batch!
        std::unordered_map<std::string, const uint32_t*> sign_ptrs;
        {
            std::vector<const FitqRecord*> sign_recs;
            size_t total_sign_bytes = 0;
            for (const auto& kv : ff.records()) {
                const auto& rec = kv.second;
                if (rec.kind != FitqKind::SIGNS) continue;
                if (rec.name.rfind("VISION.", 0) == 0 || rec.name.rfind("MTP.", 0) == 0) continue;
                sign_recs.push_back(&rec);
                total_sign_bytes += ((rec.part("bits").nbytes + 15ULL) & ~15ULL);
            }
            if (total_sign_bytes > 0) {
                uint8_t* d_signs_base = static_cast<uint8_t*>(out.main_arena.alloc(total_sign_bytes, 256));
                std::vector<uint8_t> h_signs(total_sign_bytes, 0);
                size_t off = 0;
                for (const auto* rec : sign_recs) {
                    size_t nb = rec->part("bits").nbytes;
                    std::memcpy(h_signs.data() + off, ff.part_ptr(*rec, "bits"), nb);
                    sign_ptrs[rec->name] = reinterpret_cast<const uint32_t*>(d_signs_base + off);
                    off += ((nb + 15ULL) & ~15ULL);
                }
                copy_host_to_dev_chunked(h_signs.data(), d_signs_base, total_sign_bytes, h_stage, STAGE_CAP, stream);
            }
        }

        // B) Embed tokens (int8row or exact BF16, GPU or zero-copy pinned mapped host RAM)
        {
            const auto& erec = ff.require_known(embed_name);
            if (erec.kind == FitqKind::INT8ROW) {
                if (erec.shape.size() != 2 || erec.shape[0] != Qwen4Config::VOCAB_SIZE || erec.shape[1] != (int64_t)H) {
                    throw std::runtime_error("FITQ Qwen4 embed_tokens int8row shape mismatch");
                }
                const size_t u8_nb = erec.part("u8").nbytes;
                const size_t sc_nb = erec.part("scale").nbytes;
                if (embed_on_gpu) {
                    uint8_t* d_u8 = out.main_arena.alloc_typed<uint8_t>(u8_nb);
                    uint16_t* d_sc = out.main_arena.alloc_typed<uint16_t>(sc_nb / 2);
                    copy_host_to_dev_chunked(ff.part_ptr(erec, "u8"), d_u8, u8_nb, h_stage, STAGE_CAP, stream);
                    copy_host_to_dev_chunked(ff.part_ptr(erec, "scale"), d_sc, sc_nb, h_stage, STAGE_CAP, stream);
                    out.embed_int8row = {d_u8, d_sc, Qwen4Config::VOCAB_SIZE, (int)H};
                } else {
                    CUDA_CHECK(cudaHostAlloc(&out.h_embed_u8_pinned, u8_nb, cudaHostAllocMapped));
                    CUDA_CHECK(cudaHostAlloc(&out.h_embed_scale_pinned, sc_nb, cudaHostAllocMapped));
                    std::memcpy(out.h_embed_u8_pinned, ff.part_ptr(erec, "u8"), u8_nb);
                    std::memcpy(out.h_embed_scale_pinned, ff.part_ptr(erec, "scale"), sc_nb);
                    void *dp_u8 = nullptr, *dp_sc = nullptr;
                    CUDA_CHECK(cudaHostGetDevicePointer(&dp_u8, out.h_embed_u8_pinned, 0));
                    CUDA_CHECK(cudaHostGetDevicePointer(&dp_sc, out.h_embed_scale_pinned, 0));
                    out.embed_int8row = {
                        static_cast<const uint8_t*>(dp_u8),
                        static_cast<const uint16_t*>(dp_sc),
                        Qwen4Config::VOCAB_SIZE, (int)H
                    };
                }
                out.embed_tokens = nullptr;
            } else if (erec.kind == FitqKind::EXACT && erec.dtype == FitqExactDType::BF16) {
                if (embed_on_gpu) {
                    out.embed_tokens = fitq_load_exact_bf16(ff, embed_name, (size_t)Qwen4Config::VOCAB_SIZE * H,
                                                            out.main_arena, h_stage, STAGE_CAP, stream);
                } else {
                    const size_t eb = (size_t)Qwen4Config::VOCAB_SIZE * H * 2;
                    CUDA_CHECK(cudaHostAlloc(&out.h_embed_tokens_pinned, eb, cudaHostAllocMapped));
                    std::memcpy(out.h_embed_tokens_pinned, ff.part_ptr(erec, "data"), eb);
                    void* dp = nullptr;
                    CUDA_CHECK(cudaHostGetDevicePointer(&dp, out.h_embed_tokens_pinned, 0));
                    out.embed_tokens = static_cast<__nv_bfloat16*>(dp);
                }
            } else {
                throw std::runtime_error("FITQ Qwen4 unsupported embed_tokens kind: " + erec.kind_str);
            }
        }

        // C) LM head (plain8/packed FITQ, optional FP8/BF16 unpack, or exact BF16) + final HC mixer
        if (fitq_is_quant_linear(ff, head_name)) {
            size_t cur_free = 0, cur_tot = 0;
            CUDA_CHECK(cudaMemGetInfo(&cur_free, &cur_tot));
            const size_t lm_need_tmp = (fitq_dense_mode == 1)
                ? (3700ULL * 1024 * 1024)
                : (2700ULL * 1024 * 1024);
            if (fitq_dense_mode != 0 && cur_free >= lm_need_tmp) {
                GpuArena lm_tmp_arena;
                float* d_lm_f32 = nullptr;
                __nv_bfloat16* d_lm_bf16 = nullptr;
                try {
                    const auto& lrec = ff.require_known(head_name);
                    size_t lbytes = ((lrec.kind == FitqKind::PACKED) ? lrec.part("streams").nbytes : lrec.part("u8").nbytes)
                                  + (size_t)Qwen4Config::VOCAB_SIZE * sizeof(float)
                                  + (lrec.rot_out > 1 ? lrec.part("out_signs").nbytes : 0) + 16ULL * 1024 * 1024;
                    lm_tmp_arena.init(lbytes);
                    CUDA_CHECK(cudaMalloc(&d_lm_f32, (size_t)Qwen4Config::VOCAB_SIZE * H * sizeof(float)));
                    FitqLinearWeight w_lm = fitq_load_linear(ff, head_name, Qwen4Config::VOCAB_SIZE, (int)H,
                                                             sign_ptrs, lm_tmp_arena, h_stage, STAGE_CAP, stream);
                    if (fitq_dense_mode == 2) {
                        __nv_bfloat16* dst = out.main_arena.alloc_typed<__nv_bfloat16>((size_t)Qwen4Config::VOCAB_SIZE * H);
                        fitq_dequant_unrotate_to_bf16_launch(w_lm, dst, d_lm_f32, stream);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        out.lm_head = dst;
                        out.lm_head_fitq = {};
                        out.lm_head_fp8 = {};
                    } else {
                        CUDA_CHECK(cudaMalloc(&d_lm_bf16, (size_t)Qwen4Config::VOCAB_SIZE * H * sizeof(__nv_bfloat16)));
                        fitq_dequant_unrotate_to_bf16_launch(w_lm, d_lm_bf16, d_lm_f32, stream);
                        if (!fp8_qb->quantize_from_bf16_device(
                                d_lm_bf16, Qwen4Config::VOCAB_SIZE, (int)H, out.main_arena, out.lm_head_fp8, stream)) {
                            throw std::runtime_error("FITQ2 FP8 quantize_from_bf16_device failed for lm_head");
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        out.lm_head = nullptr;
                        out.lm_head_fitq = {};
                    }
                    lm_unpacked_dense = true;
                    if (d_lm_bf16) cudaFree(d_lm_bf16);
                    if (d_lm_f32) cudaFree(d_lm_f32);
                    lm_tmp_arena.release();
                } catch (...) {
                    if (d_lm_bf16) cudaFree(d_lm_bf16);
                    if (d_lm_f32) cudaFree(d_lm_f32);
                    lm_tmp_arena.release();
                    throw;
                }
            } else {
                out.lm_head_fitq = fitq_load_linear(ff, head_name, Qwen4Config::VOCAB_SIZE, (int)H,
                                                    sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                out.lm_head = nullptr;
            }
        } else {
            out.lm_head = fitq_load_exact_bf16(ff, head_name, (size_t)Qwen4Config::VOCAB_SIZE * H,
                                               out.main_arena, h_stage, STAGE_CAP, stream);
        }
        fitq_load_hc_weights(ff, "model.language_model.hyper_connection_mixer", false, sign_ptrs,
                             out.final_mixer, out.main_arena, h_stage, STAGE_CAP, stream,
                             unrotate_hc_bf16, &hc_tmp_arena, d_hc_f32_tmp);

        // D) PLE dense weights + metadata
        {
            const std::string n_key = ple_p + ".key_proj.weight";
            const std::string n_val = ple_p + ".value_proj.weight";
            if (fitq_is_quant_linear(ff, n_key) || fitq_is_quant_linear(ff, n_val)) {
                out.ple.w_key_fitq = fitq_load_linear(ff, n_key, Qwen4Config::HC_HIDDEN_SIZE, Qwen4Config::PLE_EMBED_DIM,
                                                      sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                out.ple.w_val_fitq = fitq_load_linear(ff, n_val, Qwen4Config::HIDDEN_SIZE, Qwen4Config::PLE_EMBED_DIM,
                                                      sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                out.ple.w_kv = nullptr;
            } else {
                out.ple.w_kv = fitq_load_fused_exact_bf16(ff, {n_key, n_val}, out.main_arena, h_stage, STAGE_CAP, stream);
            }
            out.ple.norm_key   = fitq_load_exact_bf16(ff, ple_p + ".norm_key.weight", Qwen4Config::HC_HIDDEN_SIZE, out.main_arena, h_stage, STAGE_CAP, stream);
            out.ple.norm_query = fitq_load_exact_bf16(ff, ple_p + ".norm_query.weight", Qwen4Config::HC_HIDDEN_SIZE, out.main_arena, h_stage, STAGE_CAP, stream);
            out.ple.norm_conv  = fitq_load_exact_bf16(ff, ple_p + ".norm_conv.weight", Qwen4Config::HC_HIDDEN_SIZE, out.main_arena, h_stage, STAGE_CAP, stream);
            out.ple.conv1d_w   = fitq_load_exact_bf16(ff, ple_p + ".conv1d.weight", (size_t)Qwen4Config::HC_HIDDEN_SIZE * Qwen4Config::PLE_CONV_K, out.main_arena, h_stage, STAGE_CAP, stream);

            out.ple.d_multipliers      = fitq_load_exact_i64(ff, ple_p + ".ple_embedding.layer_multipliers", Qwen4Config::PLE_NGRAM_SIZE, out.main_arena, stream);
            out.ple.d_head_offsets     = fitq_load_exact_i64(ff, ple_p + ".ple_embedding.ngram_heads_offsets", Qwen4Config::PLE_NUM_HEADS, out.main_arena, stream);
            out.ple.d_head_vocab_sizes = fitq_load_exact_i64(ff, ple_p + ".ple_embedding.ngram_heads_vocab_sizes", Qwen4Config::PLE_NUM_HEADS, out.main_arena, stream);
        }

        // E) 40 layers (HC + GDN/QSA + MoE dense + 256 mixed-code FITQ experts)
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));

        auto unpack_dense_into_bf16 = [&](const std::string& tname, int N_dim, int K_dim, __nv_bfloat16* dst) {
            if (!fitq_is_quant_linear(ff, tname)) {
                const auto& rec = ff.require_known(tname);
                if (rec.kind != FitqKind::EXACT || rec.dtype != FitqExactDType::BF16) {
                    throw std::runtime_error("FITQ dense expected exact bf16 for " + tname);
                }
                copy_host_to_dev_chunked(ff.part_ptr(rec, "data"), dst, (size_t)N_dim * K_dim * sizeof(__nv_bfloat16),
                                         h_stage, STAGE_CAP, stream);
                return;
            }
            dense_tmp_arena.reset();
            FitqLinearWeight w_tmp = fitq_load_linear(ff, tname, N_dim, K_dim, sign_ptrs,
                                                      dense_tmp_arena, h_stage, STAGE_CAP, stream);
            fitq_dequant_unrotate_to_bf16_launch(w_tmp, dst, d_dense_f32_tmp, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };

        for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            auto& lw = out.layers[l];
            lw.is_qsa = Qwen4Config::is_qsa_layer(l);
            const std::string lp = "model.language_model.layers." + std::to_string(l);

            fitq_load_hc_weights(ff, lp + ".attn_hyper_connection", true, sign_ptrs, lw.attn_hc, out.main_arena, h_stage, STAGE_CAP, stream,
                                 unrotate_hc_bf16, &hc_tmp_arena, d_hc_f32_tmp);
            fitq_load_hc_weights(ff, lp + ".mlp_hyper_connection",  true, sign_ptrs, lw.mlp_hc,  out.main_arena, h_stage, STAGE_CAP, stream,
                                 unrotate_hc_bf16, &hc_tmp_arena, d_hc_f32_tmp);

            if (lw.is_qsa) {
                const std::string qp = lp + ".self_attn";
                const std::string n_q = qp + ".q_proj.weight";
                const std::string n_k = qp + ".k_proj.weight";
                const std::string n_v = qp + ".v_proj.weight";
                const std::string n_o = qp + ".o_proj.weight";
                const std::string n_iqk = qp + ".indexer.index_qk_proj.weight";

                const bool q_q = fitq_is_quant_linear(ff, n_q);
                const bool k_q = fitq_is_quant_linear(ff, n_k);
                const bool v_q = fitq_is_quant_linear(ff, n_v);
                const bool iqk_q = fitq_is_quant_linear(ff, n_iqk);
                if (fitq_dense_mode == 2) {
                    // Fused BF16 QSA: [q, k, v, index_qk] + o_proj
                    constexpr size_t Q2 = Qwen4Config::ATTN_Q_DIM * 2;
                    constexpr size_t KV = Qwen4Config::ATTN_KV_DIM;
                    constexpr size_t IQK = Qwen4Config::INDEX_QK_DIM;
                    __nv_bfloat16* d_qkv_iqk = out.main_arena.alloc_typed<__nv_bfloat16>((Q2 + 2 * KV + IQK) * H);
                    unpack_dense_into_bf16(n_q,   (int)Q2,  (int)H, d_qkv_iqk);
                    unpack_dense_into_bf16(n_k,   (int)KV,  (int)H, d_qkv_iqk + Q2 * H);
                    unpack_dense_into_bf16(n_v,   (int)KV,  (int)H, d_qkv_iqk + (Q2 + KV) * H);
                    unpack_dense_into_bf16(n_iqk, (int)IQK, (int)H, d_qkv_iqk + (Q2 + 2 * KV) * H);
                    lw.qsa.w_qkv_iqk  = d_qkv_iqk;
                    lw.qsa.w_qkv      = d_qkv_iqk;
                    lw.qsa.w_index_qk = d_qkv_iqk + (size_t)Qwen4Config::ATTN_QKV_DIM * H;
                    __nv_bfloat16* d_o = out.main_arena.alloc_typed<__nv_bfloat16>(H * Qwen4Config::ATTN_Q_DIM);
                    unpack_dense_into_bf16(n_o, (int)H, Qwen4Config::ATTN_Q_DIM, d_o);
                    lw.qsa.w_o = d_o;
                } else if (fitq_dense_mode == 1) {
                    // Fused FP8 QSA: [q, k, v] -> w_qkv_fp8, o_proj -> w_o_fp8, tiny index_qk -> BF16
                    constexpr size_t Q2 = Qwen4Config::ATTN_Q_DIM * 2;
                    constexpr size_t KV = Qwen4Config::ATTN_KV_DIM;
                    constexpr size_t IQK = Qwen4Config::INDEX_QK_DIM;
                    unpack_dense_into_bf16(n_q, (int)Q2, (int)H, d_dense_bf16_tmp);
                    unpack_dense_into_bf16(n_k, (int)KV, (int)H, d_dense_bf16_tmp + Q2 * H);
                    unpack_dense_into_bf16(n_v, (int)KV, (int)H, d_dense_bf16_tmp + (Q2 + KV) * H);
                    if (!fp8_qb->quantize_from_bf16_device(
                            d_dense_bf16_tmp, Qwen4Config::ATTN_QKV_DIM, (int)H, out.main_arena, lw.qsa.w_qkv_fp8, stream)) {
                        throw std::runtime_error("FITQ2 FP8 quantize failed for QSA qkv");
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    lw.qsa.w_qkv = nullptr;
                    lw.qsa.w_qkv_iqk = nullptr;
                    __nv_bfloat16* d_iqk = out.main_arena.alloc_typed<__nv_bfloat16>(IQK * H);
                    unpack_dense_into_bf16(n_iqk, (int)IQK, (int)H, d_iqk);
                    lw.qsa.w_index_qk = d_iqk;
                    unpack_dense_into_bf16(n_o, (int)H, Qwen4Config::ATTN_Q_DIM, d_dense_bf16_tmp);
                    if (!fp8_qb->quantize_from_bf16_device(
                            d_dense_bf16_tmp, (int)H, Qwen4Config::ATTN_Q_DIM, out.main_arena, lw.qsa.w_o_fp8, stream)) {
                        throw std::runtime_error("FITQ2 FP8 quantize failed for QSA o_proj");
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    lw.qsa.w_o = nullptr;
                } else {
                    if (q_q || k_q || v_q) {
                        if (q_q) lw.qsa.w_q_fitq = fitq_load_linear(ff, n_q, Qwen4Config::ATTN_Q_DIM * 2, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        else throw std::runtime_error("FITQ QSA: unexpected exact q_proj with quantized k/v");
                        if (k_q && v_q) {
                            lw.qsa.w_k_fitq = fitq_load_linear(ff, n_k, Qwen4Config::ATTN_KV_DIM, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                            lw.qsa.w_v_fitq = fitq_load_linear(ff, n_v, Qwen4Config::ATTN_KV_DIM, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        } else if (!k_q && !v_q) {
                            lw.qsa.w_kv_bf16 = fitq_load_fused_exact_bf16(ff, {n_k, n_v}, out.main_arena, h_stage, STAGE_CAP, stream);
                        } else {
                            throw std::runtime_error("FITQ QSA: mixed exact/quantized k_proj & v_proj not supported");
                        }
                        lw.qsa.w_qkv = nullptr;
                        lw.qsa.w_qkv_iqk = nullptr;
                        if (iqk_q) {
                            lw.qsa.w_index_qk_fitq = fitq_load_linear(ff, n_iqk, Qwen4Config::INDEX_QK_DIM, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                            lw.qsa.w_index_qk = nullptr;
                        } else {
                            lw.qsa.w_index_qk = fitq_load_exact_bf16(ff, n_iqk, (size_t)Qwen4Config::INDEX_QK_DIM * H, out.main_arena, h_stage, STAGE_CAP, stream);
                        }
                    } else if (iqk_q) {
                        lw.qsa.w_qkv = fitq_load_fused_exact_bf16(ff, {n_q, n_k, n_v}, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.qsa.w_qkv_iqk = nullptr;
                        lw.qsa.w_index_qk_fitq = fitq_load_linear(ff, n_iqk, Qwen4Config::INDEX_QK_DIM, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.qsa.w_index_qk = nullptr;
                    } else {
                        lw.qsa.w_qkv_iqk = fitq_load_fused_exact_bf16(ff, {n_q, n_k, n_v, n_iqk}, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.qsa.w_qkv = lw.qsa.w_qkv_iqk;
                        lw.qsa.w_index_qk = lw.qsa.w_qkv_iqk + (size_t)Qwen4Config::ATTN_QKV_DIM * H;
                    }
                    if (fitq_is_quant_linear(ff, n_o)) {
                        lw.qsa.w_o_fitq = fitq_load_linear(ff, n_o, (int)H, Qwen4Config::ATTN_Q_DIM, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.qsa.w_o = nullptr;
                    } else {
                        lw.qsa.w_o = fitq_load_exact_bf16(ff, n_o, (size_t)H * Qwen4Config::ATTN_Q_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
                    }
                }
                lw.qsa.q_norm       = fitq_load_exact_bf16(ff, qp + ".q_norm.weight", Qwen4Config::ATTN_HEAD_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.qsa.k_norm       = fitq_load_exact_bf16(ff, qp + ".k_norm.weight", Qwen4Config::ATTN_HEAD_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.qsa.index_q_norm = fitq_load_exact_bf16(ff, qp + ".indexer.q_layernorm.weight", Qwen4Config::INDEX_HEAD_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.qsa.index_k_norm = fitq_load_exact_bf16(ff, qp + ".indexer.k_layernorm.weight", Qwen4Config::INDEX_HEAD_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
            } else {
                const std::string gp = lp + ".linear_attn";
                const std::string n_qkv = gp + ".in_proj_qkv.weight";
                const std::string n_z   = gp + ".in_proj_z.weight";
                const std::string n_b   = gp + ".in_proj_b.weight";
                const std::string n_a   = gp + ".in_proj_a.weight";
                const std::string n_out = gp + ".out_proj.weight";

                const bool qkv_q = fitq_is_quant_linear(ff, n_qkv);
                const bool z_q   = fitq_is_quant_linear(ff, n_z);
                if (fitq_dense_mode == 2) {
                    // Fused BF16 GDN: [qkv, z, b, a] + out_proj
                    constexpr size_t CD = Qwen4Config::GDN_CONV_DIM;
                    constexpr size_t VD = Qwen4Config::GDN_V_DIM;
                    constexpr size_t VH = Qwen4Config::GDN_V_HEADS;
                    __nv_bfloat16* d_qkvz_ba = out.main_arena.alloc_typed<__nv_bfloat16>((CD + VD + 2 * VH) * H);
                    unpack_dense_into_bf16(n_qkv, (int)CD, (int)H, d_qkvz_ba);
                    unpack_dense_into_bf16(n_z,   (int)VD, (int)H, d_qkvz_ba + CD * H);
                    unpack_dense_into_bf16(n_b,   (int)VH, (int)H, d_qkvz_ba + (CD + VD) * H);
                    unpack_dense_into_bf16(n_a,   (int)VH, (int)H, d_qkvz_ba + (CD + VD + VH) * H);
                    lw.gdn.w_qkvz_ba = d_qkvz_ba;
                    lw.gdn.w_qkvz    = d_qkvz_ba;
                    lw.gdn.w_ba      = d_qkvz_ba + (size_t)Qwen4Config::GDN_QKVZ_DIM * H;
                    __nv_bfloat16* d_out = out.main_arena.alloc_typed<__nv_bfloat16>(H * VD);
                    unpack_dense_into_bf16(n_out, (int)H, (int)VD, d_out);
                    lw.gdn.w_out = d_out;
                } else if (fitq_dense_mode == 1) {
                    // Fused FP8 GDN: [qkv, z] -> w_qkvz_fp8, out_proj -> w_out_fp8, [b, a] -> BF16
                    constexpr size_t CD = Qwen4Config::GDN_CONV_DIM;
                    constexpr size_t VD = Qwen4Config::GDN_V_DIM;
                    unpack_dense_into_bf16(n_qkv, (int)CD, (int)H, d_dense_bf16_tmp);
                    unpack_dense_into_bf16(n_z,   (int)VD, (int)H, d_dense_bf16_tmp + CD * H);
                    if (!fp8_qb->quantize_from_bf16_device(
                            d_dense_bf16_tmp, Qwen4Config::GDN_QKVZ_DIM, (int)H, out.main_arena, lw.gdn.w_qkvz_fp8, stream)) {
                        throw std::runtime_error("FITQ2 FP8 quantize failed for GDN qkvz");
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    lw.gdn.w_qkvz    = nullptr;
                    lw.gdn.w_qkvz_ba = nullptr;
                    lw.gdn.w_ba      = fitq_load_fused_exact_bf16(ff, {n_b, n_a}, out.main_arena, h_stage, STAGE_CAP, stream);
                    unpack_dense_into_bf16(n_out, (int)H, (int)VD, d_dense_bf16_tmp);
                    if (!fp8_qb->quantize_from_bf16_device(
                            d_dense_bf16_tmp, (int)H, (int)VD, out.main_arena, lw.gdn.w_out_fp8, stream)) {
                        throw std::runtime_error("FITQ2 FP8 quantize failed for GDN out_proj");
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    lw.gdn.w_out = nullptr;
                } else {
                    if (qkv_q && z_q) {
                        lw.gdn.w_qkv_fitq = fitq_load_linear(ff, n_qkv, Qwen4Config::GDN_CONV_DIM, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.gdn.w_z_fitq   = fitq_load_linear(ff, n_z, Qwen4Config::GDN_V_DIM, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.gdn.w_qkvz = nullptr;
                        lw.gdn.w_qkvz_ba = nullptr;
                        lw.gdn.w_ba = fitq_load_fused_exact_bf16(ff, {n_b, n_a}, out.main_arena, h_stage, STAGE_CAP, stream);
                    } else if (!qkv_q && !z_q) {
                        lw.gdn.w_qkvz_ba = fitq_load_fused_exact_bf16(ff, {n_qkv, n_z, n_b, n_a}, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.gdn.w_qkvz = lw.gdn.w_qkvz_ba;
                        lw.gdn.w_ba   = lw.gdn.w_qkvz_ba + (size_t)Qwen4Config::GDN_QKVZ_DIM * H;
                    } else {
                        throw std::runtime_error("FITQ GDN: mixed exact/quantized in_proj_qkv & in_proj_z not supported");
                    }
                    if (fitq_is_quant_linear(ff, n_out)) {
                        lw.gdn.w_out_fitq = fitq_load_linear(ff, n_out, (int)H, Qwen4Config::GDN_V_DIM, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                        lw.gdn.w_out = nullptr;
                    } else {
                        lw.gdn.w_out = fitq_load_exact_bf16(ff, n_out, (size_t)H * Qwen4Config::GDN_V_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
                    }
                }
                lw.gdn.conv1d_w = fitq_load_exact_bf16(ff, gp + ".conv1d.weight", (size_t)Qwen4Config::GDN_CONV_DIM * Qwen4Config::GDN_CONV_K, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.gdn.A_log    = fitq_load_exact_f32(ff, gp + ".A_log", Qwen4Config::GDN_V_HEADS, out.main_arena, stream);
                lw.gdn.dt_bias  = fitq_load_exact_f32(ff, gp + ".dt_bias", Qwen4Config::GDN_V_HEADS, out.main_arena, stream);
                lw.gdn.norm_w   = fitq_load_exact_bf16(ff, gp + ".norm.weight", Qwen4Config::GDN_HEAD_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
            }

            // MoE dense (router + shared expert)
            // Unpack tiny shared_expert (3 x 1M params = 6 MB/layer, 240 MB total BF16) at load time when
            // unrotate_hc_bf16 is active: unlocks fused 4-launch route+shared decode/verify & fast cuBLAS prefill!
            const std::string mp = lp + ".mlp";
            const std::string n_rg  = mp + ".gate.weight";
            const std::string n_sg  = mp + ".shared_expert.gate_proj.weight";
            const std::string n_su  = mp + ".shared_expert.up_proj.weight";
            const std::string n_sd  = mp + ".shared_expert.down_proj.weight";
            const std::string n_sgt = mp + ".shared_expert_gate.weight";
            const bool sh_q = fitq_is_quant_linear(ff, n_sg) || fitq_is_quant_linear(ff, n_su) || fitq_is_quant_linear(ff, n_sd);
            if (sh_q && unrotate_hc_bf16) {
                constexpr size_t SH_I = Qwen4Config::SHARED_INTER;
                const size_t fused_elems = (E + 2 * SH_I + 1) * H;
                __nv_bfloat16* d_fused = out.main_arena.alloc_typed<__nv_bfloat16>(fused_elems);
                auto copy_exact_into = [&](const std::string& tname, __nv_bfloat16* dst, size_t ne) {
                    const auto& rec = ff.require_known(tname);
                    const uint8_t* src = ff.part_ptr(rec, "data");
                    size_t nb = ne * sizeof(__nv_bfloat16);
                    if (rec.dtype == FitqExactDType::BF16) {
                        copy_host_to_dev_chunked(src, reinterpret_cast<uint8_t*>(dst), nb, h_stage, STAGE_CAP, stream);
                    } else if (rec.dtype == FitqExactDType::F32) {
                        const float* fp = reinterpret_cast<const float*>(src);
                        __nv_bfloat16* hb = reinterpret_cast<__nv_bfloat16*>(h_stage);
                        for (size_t i = 0; i < ne; ++i) hb[i] = __float2bfloat16(fp[i]);
                        CUDA_CHECK(cudaMemcpyAsync(dst, h_stage, nb, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    } else {
                        throw std::runtime_error("FITQ shared_expert unexpected exact dtype: " + tname);
                    }
                };
                auto unpack_sh_into = [&](const std::string& tname, int N_dim, int K_dim, __nv_bfloat16* dst) {
                    if (!fitq_is_quant_linear(ff, tname)) {
                        copy_exact_into(tname, dst, (size_t)N_dim * K_dim);
                        return;
                    }
                    hc_tmp_arena.reset();
                    FitqLinearWeight w = fitq_load_linear(ff, tname, N_dim, K_dim, sign_ptrs, hc_tmp_arena, h_stage, STAGE_CAP, stream);
                    fitq_dequant_unrotate_to_bf16_launch(w, dst, d_hc_f32_tmp, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                };
                copy_exact_into(n_rg, d_fused, E * H);
                unpack_sh_into(n_sg, (int)SH_I, (int)H, d_fused + E * H);
                unpack_sh_into(n_su, (int)SH_I, (int)H, d_fused + (E + SH_I) * H);
                copy_exact_into(n_sgt, d_fused + (E + 2 * SH_I) * H, H);
                lw.moe.w_route_sh   = d_fused;
                lw.moe.w_router     = d_fused;
                lw.moe.w_sh_gate_up = d_fused + E * H;
                lw.moe.w_sh_gate    = d_fused + (E + 2 * SH_I) * H;
                __nv_bfloat16* d_sh_down = out.main_arena.alloc_typed<__nv_bfloat16>(H * SH_I);
                unpack_sh_into(n_sd, (int)H, (int)SH_I, d_sh_down);
                lw.moe.w_sh_down    = d_sh_down;
            } else if (sh_q) {
                lw.moe.w_route_sh = nullptr;
                lw.moe.w_router   = fitq_load_exact_bf16(ff, n_rg, E * H, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_sh_gate  = fitq_load_exact_bf16(ff, n_sgt, H, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_sh_gate_fitq = fitq_load_linear(ff, n_sg, Qwen4Config::SHARED_INTER, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_sh_up_fitq   = fitq_load_linear(ff, n_su, Qwen4Config::SHARED_INTER, (int)H, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_sh_down_fitq = fitq_load_linear(ff, n_sd, (int)H, Qwen4Config::SHARED_INTER, sign_ptrs, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_sh_gate_up = nullptr;
                lw.moe.w_sh_down    = nullptr;
            } else {
                lw.moe.w_route_sh = fitq_load_fused_exact_bf16(ff, {n_rg, n_sg, n_su, n_sgt}, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_router     = lw.moe.w_route_sh;
                lw.moe.w_sh_gate_up = lw.moe.w_route_sh + (size_t)E * H;
                lw.moe.w_sh_gate    = lw.moe.w_route_sh + (size_t)(E + 2 * Qwen4Config::SHARED_INTER) * H;
                lw.moe.w_sh_down    = fitq_load_exact_bf16(ff, n_sd, (size_t)H * Qwen4Config::SHARED_INTER, out.main_arena, h_stage, STAGE_CAP, stream);
            }

            // 256 mixed-code FITQ routed experts — bulk-assembled per layer in parallel!
            lw.moe.is_fitq_moe = true;
            std::vector<const FitqRecord*> w13_recs(E), w2_recs(E);
            std::vector<size_t> w13_data_off(E + 1, 0), w2_data_off(E + 1, 0);
            std::vector<size_t> w13_os_off(E + 1, 0),   w2_os_off(E + 1, 0);
            for (size_t e = 0; e < E; ++e) {
                std::string ep = mp + ".experts." + std::to_string(e);
                std::string k13 = ff.has(ep + ".gate_up") ? (ep + ".gate_up") : (ep + ".gate_up.weight");
                std::string k2  = ff.has(ep + ".down")    ? (ep + ".down")    : (ep + ".down.weight");
                const auto& r13 = ff.require_known(k13);
                const auto& r2  = ff.require_known(k2);
                if ((r13.kind != FitqKind::PACKED && r13.kind != FitqKind::PLAIN8) ||
                    (r2.kind  != FitqKind::PACKED && r2.kind  != FitqKind::PLAIN8)) {
                    throw std::runtime_error("FITQ Qwen4 expert must be packed or plain8: " + k13);
                }
                if (r13.shape.size() != 2 || r13.shape[0] != (int64_t)W13_ROWS || r13.shape[1] != (int64_t)H ||
                    r2.shape.size()  != 2 || r2.shape[0]  != (int64_t)H        || r2.shape[1]  != (int64_t)I) {
                    throw std::runtime_error("FITQ Qwen4 expert shape mismatch at " + ep);
                }
                if (r13.rot_in > 8192 || r13.rot_out > 128 || r2.rot_in > 512 || r2.rot_out > 128) {
                    throw std::runtime_error("FITQ Qwen4 expert rotation out of range at " + ep);
                }
                if (e == 0) {
                    lw.moe.fitq_w13_rot_in = (uint16_t)r13.rot_in;
                    lw.moe.fitq_w13_in_signs = (r13.rot_in > 1) ? sign_ptrs.at(r13.sign_in) : nullptr;
                } else {
                    if ((uint16_t)r13.rot_in != lw.moe.fitq_w13_rot_in ||
                        (r13.rot_in > 1 && sign_ptrs.at(r13.sign_in) != lw.moe.fitq_w13_in_signs)) {
                        throw std::runtime_error("FITQ Qwen4 experts in layer " + std::to_string(l) +
                                                 " do not share gate_up sign_in/rot_in");
                    }
                }
                w13_recs[e] = &r13;
                w2_recs[e]  = &r2;
                size_t d13 = (r13.kind == FitqKind::PACKED) ? r13.part("streams").nbytes : r13.part("u8").nbytes;
                size_t d2  = (r2.kind  == FitqKind::PACKED) ? r2.part("streams").nbytes  : r2.part("u8").nbytes;
                w13_data_off[e + 1] = w13_data_off[e] + ((d13 + 15ULL) & ~15ULL);
                w2_data_off[e + 1]  = w2_data_off[e]  + ((d2  + 15ULL) & ~15ULL);
                w13_os_off[e + 1]   = w13_os_off[e]   + (r13.rot_out > 1 ? ((r13.part("out_signs").nbytes + 15ULL) & ~15ULL) : 0ULL);
                w2_os_off[e + 1]    = w2_os_off[e]    + (r2.rot_out  > 1 ? ((r2.part("out_signs").nbytes  + 15ULL) & ~15ULL) : 0ULL);
                uint8_t c13 = (r13.kind == FitqKind::PACKED) ? (uint8_t)r13.code : (uint8_t)FitqCode::PLAIN8;
                uint8_t c2  = (r2.kind  == FitqKind::PACKED) ? (uint8_t)r2.code  : (uint8_t)FitqCode::PLAIN8;
                expert_code_hist[c13]++;
                expert_code_hist[c2]++;
            }

            const size_t w13_sr_bytes = E * W13_ROWS * sizeof(float);
            const size_t w13_sr_off   = (w13_data_off[E] + 15ULL) & ~15ULL;
            const size_t w13_os_base  = (w13_sr_off + w13_sr_bytes + 15ULL) & ~15ULL;
            const size_t w13_total    = w13_os_base + w13_os_off[E];

            const size_t w2_sr_bytes = E * H * sizeof(float);
            const size_t w2_sr_off   = (w2_data_off[E] + 15ULL) & ~15ULL;
            const size_t w2_os_base  = (w2_sr_off + w2_sr_bytes + 15ULL) & ~15ULL;
            const size_t w2_total    = w2_os_base + w2_os_off[E];

            uint8_t* d_w13_blk = static_cast<uint8_t*>(out.main_arena.alloc(w13_total, 256));
            uint8_t* d_w2_blk  = static_cast<uint8_t*>(out.main_arena.alloc(w2_total, 256));
            lw.moe.fitq_w13_descs = out.main_arena.alloc_typed<FitqExpertDesc>(E);
            lw.moe.fitq_w2_descs  = out.main_arena.alloc_typed<FitqExpertDesc>(E);

            std::vector<FitqExpertDesc> h_w13_descs(E), h_w2_descs(E);
            auto parallel_experts = [&](auto fn) {
                std::vector<std::thread> ts;
                ts.reserve(n_threads);
                for (int t = 0; t < n_threads; ++t) {
                    size_t e0 = (E * (size_t)t) / (size_t)n_threads;
                    size_t e1 = (E * (size_t)(t + 1)) / (size_t)n_threads;
                    ts.emplace_back([&, e0, e1]() {
                        for (size_t e = e0; e < e1; ++e) fn(e);
                    });
                }
                for (auto& th : ts) th.join();
            };

            // Assemble W13 into h_stage (or fallback heap buffer if >320MB, e.g. all-t6)
            std::vector<uint8_t> h_big;
            uint8_t* w13_buf = (w13_total <= STAGE_CAP) ? h_stage : (h_big.resize(w13_total), h_big.data());
            parallel_experts([&](size_t e) {
                const auto& r = *w13_recs[e];
                const char* dp = (r.kind == FitqKind::PACKED) ? "streams" : "u8";
                std::memcpy(w13_buf + w13_data_off[e], ff.part_ptr(r, dp), r.part(dp).nbytes);
                float* sr_dst = reinterpret_cast<float*>(w13_buf + w13_sr_off) + e * W13_ROWS;
                const float* sr32 = reinterpret_cast<const float*>(ff.part_ptr(r, "s_row"));
                float mult = (r.kind == FitqKind::PACKED) ? r.unit : 1.0f;
                for (size_t row = 0; row < W13_ROWS; ++row) sr_dst[row] = mult * sr32[row];
                const uint32_t* d_os = nullptr;
                if (r.rot_out > 1) {
                    std::memcpy(w13_buf + w13_os_base + w13_os_off[e], ff.part_ptr(r, "out_signs"), r.part("out_signs").nbytes);
                    d_os = reinterpret_cast<const uint32_t*>(d_w13_blk + w13_os_base + w13_os_off[e]);
                }
                h_w13_descs[e] = {
                    d_w13_blk + w13_data_off[e],
                    reinterpret_cast<const float*>(d_w13_blk + w13_sr_off) + e * W13_ROWS,
                    lw.moe.fitq_w13_in_signs,
                    d_os,
                    (uint16_t)r.rot_in,
                    (uint16_t)r.rot_out,
                    (r.kind == FitqKind::PACKED) ? (uint8_t)r.code : (uint8_t)FitqCode::PLAIN8,
                    {0, 0, 0}
                };
            });
            if (w13_total <= STAGE_CAP) {
                CUDA_CHECK(cudaMemcpyAsync(d_w13_blk, h_stage, w13_total, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                copy_host_to_dev_chunked(h_big.data(), d_w13_blk, w13_total, h_stage, STAGE_CAP, stream);
            }

            // Assemble W2
            uint8_t* w2_buf = (w2_total <= STAGE_CAP) ? h_stage : (h_big.resize(w2_total), h_big.data());
            parallel_experts([&](size_t e) {
                const auto& r = *w2_recs[e];
                const char* dp = (r.kind == FitqKind::PACKED) ? "streams" : "u8";
                std::memcpy(w2_buf + w2_data_off[e], ff.part_ptr(r, dp), r.part(dp).nbytes);
                float* sr_dst = reinterpret_cast<float*>(w2_buf + w2_sr_off) + e * H;
                const float* sr32 = reinterpret_cast<const float*>(ff.part_ptr(r, "s_row"));
                float mult = (r.kind == FitqKind::PACKED) ? r.unit : 1.0f;
                for (size_t row = 0; row < H; ++row) sr_dst[row] = mult * sr32[row];
                const uint32_t* d_os = nullptr;
                if (r.rot_out > 1) {
                    std::memcpy(w2_buf + w2_os_base + w2_os_off[e], ff.part_ptr(r, "out_signs"), r.part("out_signs").nbytes);
                    d_os = reinterpret_cast<const uint32_t*>(d_w2_blk + w2_os_base + w2_os_off[e]);
                }
                const uint32_t* d_is = (r.rot_in > 1) ? sign_ptrs.at(r.sign_in) : nullptr;
                h_w2_descs[e] = {
                    d_w2_blk + w2_data_off[e],
                    reinterpret_cast<const float*>(d_w2_blk + w2_sr_off) + e * H,
                    d_is,
                    d_os,
                    (uint16_t)r.rot_in,
                    (uint16_t)r.rot_out,
                    (r.kind == FitqKind::PACKED) ? (uint8_t)r.code : (uint8_t)FitqCode::PLAIN8,
                    {0, 0, 0}
                };
            });
            if (w2_total <= STAGE_CAP) {
                CUDA_CHECK(cudaMemcpyAsync(d_w2_blk, h_stage, w2_total, cudaMemcpyHostToDevice, stream));
            } else {
                copy_host_to_dev_chunked(h_big.data(), d_w2_blk, w2_total, h_stage, STAGE_CAP, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(lw.moe.fitq_w13_descs, h_w13_descs.data(), E * sizeof(FitqExpertDesc), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(lw.moe.fitq_w2_descs,  h_w2_descs.data(),  E * sizeof(FitqExpertDesc), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (((l + 1) % 10 == 0) || (l + 1 == Qwen4Config::NUM_LAYERS)) {
                fprintf(stderr, "[qwen4_loader] Loaded FITQ2 layers: %d/%d (%.2f GB VRAM)\n",
                        l + 1, Qwen4Config::NUM_LAYERS, out.main_arena.used() / 1e9);
                std::fflush(stderr);
            }
        }

        // Free temporary dense unpack buffers BEFORE PLE allocation!
        if (d_dense_bf16_tmp) { cudaFree(d_dense_bf16_tmp); d_dense_bf16_tmp = nullptr; }
        if (d_dense_f32_tmp)  { cudaFree(d_dense_f32_tmp);  d_dense_f32_tmp  = nullptr; }
        dense_tmp_arena.release();
        if (d_hc_f32_tmp)     { cudaFree(d_hc_f32_tmp);     d_hc_f32_tmp     = nullptr; }
        hc_tmp_arena.release();

        // F) Release all shard memory mappings BEFORE allocating pinned PLE host RAM!
        //    On Windows (32-48 GB RAM), keeping 38+ GiB of MapViewOfFile PLE shards mapped while locking
        //    20.5 GiB via cudaHostAlloc causes working-set thrashing. Streaming PLE sequentially in 32 MiB
        //    chunks keeps peak host RAM at ~21 GiB and halves disk/NFS I/O for single-pass BF16->FP8.
        struct SequentialShardReader {
            std::string cur_path;
            std::ifstream ifs;
            void read_at(const std::string& path, uint64_t offset, void* dst, size_t nbytes) {
                if (nbytes == 0) return;
                if (path != cur_path) {
                    ifs.close();
                    ifs.clear();
                    ifs.open(path, std::ios::binary);
                    if (!ifs) {
                        throw std::runtime_error("FITQ Qwen4 failed to open shard for PLE streaming: " + path);
                    }
                    cur_path = path;
                }
                ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                if (!ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(nbytes))) {
                    throw std::runtime_error("FITQ Qwen4 failed to read " + std::to_string(nbytes) +
                                             " bytes from " + path + " at offset " + std::to_string(offset));
                }
            }
        };

        std::vector<size_t> ple_row_offs(Qwen4Config::PLE_NUM_SHARDS + 1, 0);
        std::vector<FitqPartFileSlice> ple_data_slices(Qwen4Config::PLE_NUM_SHARDS);
        std::vector<FitqPartFileSlice> ple_scale_slices(Qwen4Config::PLE_NUM_SHARDS);
        const std::string ple_data_part =
            (ple_kind == FitqKind::EXACT) ? "data" :
            (ple_kind == FitqKind::INT8ROW ? "u8" : "streams");
        const bool ple_has_scale = (ple_kind == FitqKind::INT8ROW || ple_kind == FitqKind::PACKEDROW);
        uint64_t ple_raw_disk_bytes = 0;
        for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
            const auto& rec = ff.require_known(ple_shard_prefix + std::to_string(s) + ".weight");
            ple_row_offs[s + 1] = ple_row_offs[s] + (size_t)rec.shape[0];
            ple_data_slices[s] = ff.part_file_slice(rec, ple_data_part);
            ple_raw_disk_bytes += ple_data_slices[s].nbytes;
            if (ple_has_scale) {
                ple_scale_slices[s] = ff.part_file_slice(rec, "scale");
            }
        }
        if (d_hc_f32_tmp) { cudaFree(d_hc_f32_tmp); d_hc_f32_tmp = nullptr; }
        hc_tmp_arena.release();
        ff.unmap_shards();

        out.ple.ngram_total_rows = ple_total_rows;
        out.ple.on_gpu = ple_on_gpu;
        out.ple.d_ngram_table = nullptr;
        out.ple.d_ngram_table_bf16 = nullptr;
        out.ple.ngram_int8row = {};
        out.ple.ngram_packedrow = {};

        constexpr size_t PLE_STREAM_CHUNK = 32ULL * 1024 * 1024;
        SequentialShardReader ple_reader;
        auto ple_t0 = std::chrono::steady_clock::now();
        uint64_t ple_bytes_read = 0;
        auto log_ple_progress = [&](int s_done, const char* label) {
            if ((s_done % 16 == 0) || (s_done == Qwen4Config::PLE_NUM_SHARDS)) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ple_t0).count();
                double mbs = (el > 1e-3) ? ((ple_bytes_read / 1e6) / el) : 0.0;
                fprintf(stderr, "[qwen4_loader] Streaming PLE (%s): %d/%d (%.0f%%, %.1f/%.1f GB, %.0f MB/s)\n",
                        label, s_done, Qwen4Config::PLE_NUM_SHARDS,
                        100.0 * s_done / Qwen4Config::PLE_NUM_SHARDS,
                        ple_bytes_read / 1e9, ple_raw_disk_bytes / 1e9, mbs);
                std::fflush(stderr);
            }
        };

        auto alloc_ple_pinned = [](uint8_t** ptr, size_t bytes, const char* desc) {
            cudaError_t herr = cudaHostAlloc(ptr, bytes, cudaHostAllocMapped);
            if (herr != cudaSuccess) {
                throw std::runtime_error(
                    std::string("Failed to allocate ") + std::to_string(bytes / (1024ULL * 1024ULL)) +
                    " MiB pinned host RAM for " + desc + " (" + cudaGetErrorString(herr) +
                    "). Ensure sufficient free system RAM (32 GB+ recommended for --ple-fp8 on).");
            }
        };

        if (ple_kind == FitqKind::EXACT && ple_exact_dt == FitqExactDType::BF16 && !ple_bf16_to_fp8) {
            ple_fmt_label = "BF16";
            const size_t bf16_bytes = (size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM * sizeof(__nv_bfloat16);
            if (ple_on_gpu) {
                out.ple_arena.init(bf16_bytes + 16ULL * 1024 * 1024);
                __nv_bfloat16* d_bf16 = out.ple_arena.alloc_typed<__nv_bfloat16>((size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM);
                size_t byte_off = 0;
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& sl = ple_data_slices[s];
                    size_t off = 0;
                    while (off < sl.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(sl.nbytes - off));
                        ple_reader.read_at(sl.path, sl.file_offset + off, h_stage, chunk);
                        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_bf16) + byte_off + off, h_stage, chunk, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    byte_off += (size_t)sl.nbytes;
                    log_ple_progress(s + 1, "BF16->GPU");
                }
                out.ple.d_ngram_table_bf16 = d_bf16;
            } else {
                alloc_ple_pinned(&out.ple.h_ngram_table_pinned, bf16_bytes, "BF16 PLE table");
                size_t byte_off = 0;
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& sl = ple_data_slices[s];
                    size_t off = 0;
                    while (off < sl.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(sl.nbytes - off));
                        ple_reader.read_at(sl.path, sl.file_offset + off, out.ple.h_ngram_table_pinned + byte_off + off, chunk);
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    byte_off += (size_t)sl.nbytes;
                    log_ple_progress(s + 1, "BF16");
                }
                void* dp = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp, out.ple.h_ngram_table_pinned, 0));
                out.ple.d_ngram_table_bf16 = static_cast<const __nv_bfloat16*>(dp);
            }
        } else if (ple_kind == FitqKind::EXACT && (ple_exact_dt == FitqExactDType::F8_E4M3 || ple_bf16_to_fp8)) {
            const size_t fp8_bytes = (size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM;
            std::array<uint8_t, 65536> bf16_to_fp8_lut{};
            out.ple.ngram_weight_scale = 1.0f;
            if (ple_bf16_to_fp8) {
                // Fast single-pass scale estimation: sample 4 x 64 KiB windows across 16 evenly-spaced shards
                // (~4 MiB total read instead of scanning 41 GB twice!) with 1.75x tail-outlier headroom
                // (matches exact global PLE max_abs ~2.30 -> scale ~0.0051 without clipping).
                std::vector<uint16_t> sample_buf(32768);
                uint16_t sample_mag = 0;
                constexpr int SAMPLE_SHARDS = 16;
                constexpr int SAMPLE_WINDOWS = 4;
                for (int si = 0; si < SAMPLE_SHARDS; ++si) {
                    int s = (si * Qwen4Config::PLE_NUM_SHARDS) / SAMPLE_SHARDS;
                    const auto& sl = ple_data_slices[s];
                    size_t win_bytes = std::min<size_t>(sample_buf.size() * sizeof(uint16_t), (size_t)sl.nbytes);
                    win_bytes &= ~size_t(1);
                    if (win_bytes == 0) continue;
                    for (int w = 0; w < SAMPLE_WINDOWS; ++w) {
                        uint64_t rel = (sl.nbytes > win_bytes && SAMPLE_WINDOWS > 1)
                            ? ((sl.nbytes - win_bytes) * (uint64_t)w) / (uint64_t)(SAMPLE_WINDOWS - 1)
                            : 0ULL;
                        rel &= ~uint64_t(1);
                        ple_reader.read_at(sl.path, sl.file_offset + rel, sample_buf.data(), win_bytes);
                        size_t ne = win_bytes / 2;
                        for (size_t i = 0; i < ne; ++i) {
                            uint16_t mag = static_cast<uint16_t>(sample_buf[i] & 0x7FFFu);
                            if (mag < 0x7F80u && mag > sample_mag) sample_mag = mag;
                        }
                    }
                }
                uint32_t max_u32 = static_cast<uint32_t>(sample_mag) << 16;
                float max_abs = 0.0f;
                std::memcpy(&max_abs, &max_u32, 4);
                float scale = (max_abs > 0.0f) ? ((max_abs * 1.75f) / 448.0f) : 1.0f;
                out.ple.ngram_weight_scale = scale;
                float inv_scale = 1.0f / scale;
                for (uint32_t h = 0; h < 65536; ++h) {
                    uint32_t u = h << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &u, 4);
                    bf16_to_fp8_lut[h] = f32_to_fp8_e4m3_host(fv * inv_scale);
                }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "BF16->FP8(scale=%.5f)", scale);
                ple_fmt_label = buf;
            } else {
                ple_fmt_label = "FP8";
            }

            std::vector<uint8_t> io_buf;
            if (ple_bf16_to_fp8) io_buf.resize(PLE_STREAM_CHUNK);

            if (ple_on_gpu) {
                out.ple_arena.init(fp8_bytes + 16ULL * 1024 * 1024);
                uint8_t* d_tbl = out.ple_arena.alloc_typed<uint8_t>(fp8_bytes);
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& sl = ple_data_slices[s];
                    size_t dst_off = ple_row_offs[s] * Qwen4Config::PLE_HEAD_DIM;
                    size_t off = 0;
                    while (off < sl.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(sl.nbytes - off));
                        if (!ple_bf16_to_fp8) {
                            ple_reader.read_at(sl.path, sl.file_offset + off, h_stage, chunk);
                            CUDA_CHECK(cudaMemcpyAsync(d_tbl + dst_off + off, h_stage, chunk, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                        } else {
                            ple_reader.read_at(sl.path, sl.file_offset + off, io_buf.data(), chunk);
                            size_t ne = chunk / 2;
                            const uint16_t* src_c = reinterpret_cast<const uint16_t*>(io_buf.data());
                            std::vector<std::thread> ts;
                            ts.reserve(n_threads);
                            for (int t = 0; t < n_threads; ++t) {
                                size_t i0 = (ne * (size_t)t) / (size_t)n_threads;
                                size_t i1 = (ne * (size_t)(t + 1)) / (size_t)n_threads;
                                ts.emplace_back([&, i0, i1]() {
                                    for (size_t i = i0; i < i1; ++i) {
                                        h_stage[i] = bf16_to_fp8_lut[src_c[i]];
                                    }
                                });
                            }
                            for (auto& th : ts) th.join();
                            CUDA_CHECK(cudaMemcpyAsync(d_tbl + dst_off + (off / 2), h_stage, ne, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                        }
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    log_ple_progress(s + 1, ple_bf16_to_fp8 ? "BF16->FP8->GPU" : "FP8->GPU");
                }
                out.ple.d_ngram_table = d_tbl;
            } else {
                alloc_ple_pinned(&out.ple.h_ngram_table_pinned, fp8_bytes, "FP8 PLE table");
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& sl = ple_data_slices[s];
                    uint8_t* dst_base = out.ple.h_ngram_table_pinned + ple_row_offs[s] * Qwen4Config::PLE_HEAD_DIM;
                    size_t off = 0;
                    while (off < sl.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(sl.nbytes - off));
                        if (!ple_bf16_to_fp8) {
                            ple_reader.read_at(sl.path, sl.file_offset + off, dst_base + off, chunk);
                        } else {
                            ple_reader.read_at(sl.path, sl.file_offset + off, io_buf.data(), chunk);
                            size_t ne = chunk / 2;
                            const uint16_t* src_c = reinterpret_cast<const uint16_t*>(io_buf.data());
                            uint8_t* dst_c = dst_base + (off / 2);
                            std::vector<std::thread> ts;
                            ts.reserve(n_threads);
                            for (int t = 0; t < n_threads; ++t) {
                                size_t i0 = (ne * (size_t)t) / (size_t)n_threads;
                                size_t i1 = (ne * (size_t)(t + 1)) / (size_t)n_threads;
                                ts.emplace_back([&, i0, i1]() {
                                    for (size_t i = i0; i < i1; ++i) {
                                        dst_c[i] = bf16_to_fp8_lut[src_c[i]];
                                    }
                                });
                            }
                            for (auto& th : ts) th.join();
                        }
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    log_ple_progress(s + 1, ple_bf16_to_fp8 ? "BF16->FP8" : "FP8");
                }
                void* dp = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp, out.ple.h_ngram_table_pinned, 0));
                out.ple.d_ngram_table = static_cast<const uint8_t*>(dp);
            }
        } else if (ple_kind == FitqKind::INT8ROW) {
            ple_fmt_label = "int8row";
            const size_t ple_u8_bytes = (size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM;
            const size_t ple_sc_bytes = (size_t)ple_total_rows * sizeof(uint16_t);
            if (ple_on_gpu) {
                out.ple_arena.init(ple_total_bytes + 16ULL * 1024 * 1024);
                uint8_t* d_u8 = out.ple_arena.alloc_typed<uint8_t>(ple_u8_bytes);
                uint16_t* d_sc = out.ple_arena.alloc_typed<uint16_t>((size_t)ple_total_rows);
                size_t u8_off = 0, sc_off = 0;
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& su = ple_data_slices[s];
                    const auto& ss = ple_scale_slices[s];
                    size_t off = 0;
                    while (off < su.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(su.nbytes - off));
                        ple_reader.read_at(su.path, su.file_offset + off, h_stage, chunk);
                        CUDA_CHECK(cudaMemcpyAsync(d_u8 + u8_off + off, h_stage, chunk, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    ple_reader.read_at(ss.path, ss.file_offset, h_stage, (size_t)ss.nbytes);
                    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_sc) + sc_off, h_stage, (size_t)ss.nbytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    u8_off += (size_t)su.nbytes;
                    sc_off += (size_t)ss.nbytes;
                    log_ple_progress(s + 1, "int8row->GPU");
                }
                out.ple.ngram_int8row = {d_u8, d_sc, ple_total_rows, Qwen4Config::PLE_HEAD_DIM};
            } else {
                alloc_ple_pinned(&out.ple.h_ngram_table_pinned, ple_u8_bytes, "int8row PLE table");
                alloc_ple_pinned(reinterpret_cast<uint8_t**>(&out.ple.h_ngram_scale_pinned), ple_sc_bytes, "int8row PLE scales");
                size_t u8_off = 0, sc_off = 0;
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& su = ple_data_slices[s];
                    const auto& ss = ple_scale_slices[s];
                    size_t off = 0;
                    while (off < su.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(su.nbytes - off));
                        ple_reader.read_at(su.path, su.file_offset + off, out.ple.h_ngram_table_pinned + u8_off + off, chunk);
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    ple_reader.read_at(ss.path, ss.file_offset, reinterpret_cast<uint8_t*>(out.ple.h_ngram_scale_pinned) + sc_off, (size_t)ss.nbytes);
                    u8_off += (size_t)su.nbytes;
                    sc_off += (size_t)ss.nbytes;
                    log_ple_progress(s + 1, "int8row");
                }
                void *dp_u8 = nullptr, *dp_sc = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp_u8, out.ple.h_ngram_table_pinned, 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&dp_sc, out.ple.h_ngram_scale_pinned, 0));
                out.ple.ngram_int8row = {
                    static_cast<const uint8_t*>(dp_u8),
                    static_cast<const uint16_t*>(dp_sc),
                    ple_total_rows, Qwen4Config::PLE_HEAD_DIM
                };
            }
        } else {
            // PACKEDROW PLE table (e.g. --table fq6 / fq4)
            const FitqCodeSpec* pspec = fitq_code_spec(ple_s0.code);
            ple_fmt_label = std::string("packedrow(") + pspec->name + ")";
            const int rw = fitq_row_words(*pspec, Qwen4Config::PLE_HEAD_DIM);
            const size_t st_bytes = (size_t)ple_total_rows * (size_t)rw * 4ULL;
            const size_t sc_bytes = (size_t)ple_total_rows * sizeof(uint16_t);
            if (ple_on_gpu) {
                out.ple_arena.init(st_bytes + sc_bytes + 16ULL * 1024 * 1024);
                uint32_t* d_st = out.ple_arena.alloc_typed<uint32_t>((size_t)ple_total_rows * (size_t)rw);
                uint16_t* d_sc = out.ple_arena.alloc_typed<uint16_t>((size_t)ple_total_rows);
                size_t st_off = 0, sc_off = 0;
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& su = ple_data_slices[s];
                    const auto& ss = ple_scale_slices[s];
                    size_t off = 0;
                    while (off < su.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(su.nbytes - off));
                        ple_reader.read_at(su.path, su.file_offset + off, h_stage, chunk);
                        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_st) + st_off + off, h_stage, chunk, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    ple_reader.read_at(ss.path, ss.file_offset, h_stage, (size_t)ss.nbytes);
                    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_sc) + sc_off, h_stage, (size_t)ss.nbytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    st_off += (size_t)su.nbytes;
                    sc_off += (size_t)ss.nbytes;
                    log_ple_progress(s + 1, "packedrow->GPU");
                }
                out.ple.ngram_packedrow = {d_st, d_sc, ple_total_rows, Qwen4Config::PLE_HEAD_DIM, rw, ple_s0.unit, (uint8_t)ple_s0.code};
            } else {
                alloc_ple_pinned(&out.ple.h_ngram_table_pinned, st_bytes, "packedrow PLE table");
                alloc_ple_pinned(reinterpret_cast<uint8_t**>(&out.ple.h_ngram_scale_pinned), sc_bytes, "packedrow PLE scales");
                size_t st_off = 0, sc_off = 0;
                for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                    const auto& su = ple_data_slices[s];
                    const auto& ss = ple_scale_slices[s];
                    size_t off = 0;
                    while (off < su.nbytes) {
                        size_t chunk = std::min<size_t>(PLE_STREAM_CHUNK, (size_t)(su.nbytes - off));
                        ple_reader.read_at(su.path, su.file_offset + off, out.ple.h_ngram_table_pinned + st_off + off, chunk);
                        off += chunk;
                        ple_bytes_read += chunk;
                    }
                    ple_reader.read_at(ss.path, ss.file_offset, reinterpret_cast<uint8_t*>(out.ple.h_ngram_scale_pinned) + sc_off, (size_t)ss.nbytes);
                    st_off += (size_t)su.nbytes;
                    sc_off += (size_t)ss.nbytes;
                    log_ple_progress(s + 1, "packedrow");
                }
                void *dp_st = nullptr, *dp_sc = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp_st, out.ple.h_ngram_table_pinned, 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&dp_sc, out.ple.h_ngram_scale_pinned, 0));
                out.ple.ngram_packedrow = {
                    static_cast<const uint32_t*>(dp_st), static_cast<const uint16_t*>(dp_sc),
                    ple_total_rows, Qwen4Config::PLE_HEAD_DIM, rw, ple_s0.unit, (uint8_t)ple_s0.code
                };
            }
        }

        if (d_dense_bf16_tmp) cudaFree(d_dense_bf16_tmp);
        if (d_dense_f32_tmp) cudaFree(d_dense_f32_tmp);
        dense_tmp_arena.release();
        if (d_hc_f32_tmp) cudaFree(d_hc_f32_tmp);
        hc_tmp_arena.release();
        cudaFreeHost(h_stage);
    } catch (...) {
        if (d_dense_bf16_tmp) cudaFree(d_dense_bf16_tmp);
        if (d_dense_f32_tmp) cudaFree(d_dense_f32_tmp);
        dense_tmp_arena.release();
        if (d_hc_f32_tmp) cudaFree(d_hc_f32_tmp);
        hc_tmp_arena.release();
        cudaFreeHost(h_stage);
        out.destroy();
        throw;
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::string hist_s;
    for (int ci = 0; ci < FITQ_NUM_CODES; ++ci) {
        if (expert_code_hist[ci] == 0) continue;
        if (!hist_s.empty()) hist_s += " ";
        const char* cname = (ci < 15) ? fitq_code_spec(static_cast<FitqCode>(ci))->name : "plain8";
        hist_s += std::string(cname) + ":" + std::to_string(expert_code_hist[ci]);
    }
    const char* dense_lbl = (fitq_dense_mode == 2) ? (lm_unpacked_dense ? "BF16+lm" : "BF16")
                          : (fitq_dense_mode == 1) ? (lm_unpacked_dense ? "FP8+lm"  : "FP8")
                                                   : "FITQ2";
    fprintf(stderr,
            "[qwen4_loader] Loaded Qwen4-35B-A3B-FITQ2 (40L: 30 GDN + 10 QSA + 256E FITQ2 [%s], dense=%s, a8_blk=%d, "
            "embed=%s, PLE=%s/%s): VRAM=%.2f GB (main=%.2f GB, PLE=%.2f GB) in %.2fs\n",
            hist_s.c_str(),
            dense_lbl,
            out.fitq_a8_block_size,
            embed_on_gpu ? "GPU" : "pinned-host",
            ple_on_gpu ? "GPU" : "pinned-host",
            ple_fmt_label.c_str(),
            out.vram_bytes() / 1e9,
            out.main_arena.used() / 1e9,
            ple_total_bytes / 1e9,
            sec);
}

} // namespace

void Qwen4Weights::destroy() {
    if (h_embed_tokens_pinned) {
        cudaFreeHost(h_embed_tokens_pinned);
        h_embed_tokens_pinned = nullptr;
    }
    embed_tokens = nullptr;
    if (h_embed_u8_pinned) {
        cudaFreeHost(h_embed_u8_pinned);
        h_embed_u8_pinned = nullptr;
    }
    if (h_embed_scale_pinned) {
        cudaFreeHost(h_embed_scale_pinned);
        h_embed_scale_pinned = nullptr;
    }
    embed_int8row = {};
    if (ple.h_ngram_table_pinned) {
        cudaFreeHost(ple.h_ngram_table_pinned);
        ple.h_ngram_table_pinned = nullptr;
    }
    if (ple.h_ngram_scale_pinned) {
        cudaFreeHost(ple.h_ngram_scale_pinned);
        ple.h_ngram_scale_pinned = nullptr;
    }
    ple.d_ngram_table = nullptr;
    ple.d_ngram_table_bf16 = nullptr;
    ple.ngram_int8row = {};
    ple.ngram_packedrow = {};
    is_fitq = false;
    ple_arena.release();
    main_arena.release();
}

Qwen4ProbeResult probe_qwen4_checkpoint(const std::string& model_dir) {
    Qwen4ProbeResult res;
    std::string sep = (!model_dir.empty() && (model_dir.back() == '/' || model_dir.back() == '\\')) ? "" : "/";
    std::string raw;
    if (!read_file_str(model_dir + sep + "config.json", raw)) {
        res.reason = "config.json not found";
        return res;
    }
    Json cfg;
    try {
        cfg = Json::parse(raw);
    } catch (const std::exception& e) {
        res.reason = std::string("config.json parse error: ") + e.what();
        return res;
    }

    std::string mtype = cfg.contains("model_type") ? cfg.at("model_type").as_string_or("") : "";
    bool arch_match = false;
    if (cfg.contains("architectures") && cfg.at("architectures").is_array()) {
        for (const auto& a : cfg.at("architectures").as_array()) {
            std::string s = a.as_string_or("");
            if (s == "Qwen4MoeForConditionalGeneration" || s == "Qwen4MoeForCausalLM") {
                arch_match = true;
            }
        }
    }
    if (mtype != "qwen4_moe" && mtype != "qwen4_moe_text" && !arch_match) {
        return res; // Not a Qwen4 checkpoint
    }
    res.is_qwen4 = true;

    const Json& tc = (cfg.contains("text_config") && cfg.at("text_config").is_object())
        ? cfg.at("text_config") : cfg;

    auto check_int = [&](const char* key, int expected) -> bool {
        int got = tc.contains(key) ? (int)tc.at(key).as_int(-1) : -1;
        if (got != expected) {
            res.reason = std::string("text_config.") + key + "=" + std::to_string(got) +
                         " (expected " + std::to_string(expected) + ")";
            return false;
        }
        return true;
    };

    if (!check_int("hidden_size", Qwen4Config::HIDDEN_SIZE) ||
        !check_int("num_hidden_layers", Qwen4Config::NUM_LAYERS) ||
        !check_int("vocab_size", Qwen4Config::VOCAB_SIZE) ||
        !check_int("hc_count", Qwen4Config::HC_COUNT) ||
        !check_int("hc_lowrank", Qwen4Config::HC_LOWRANK) ||
        !check_int("num_experts", Qwen4Config::NUM_EXPERTS) ||
        !check_int("num_experts_per_tok", Qwen4Config::TOP_K) ||
        !check_int("moe_intermediate_size", Qwen4Config::MOE_INTER) ||
        !check_int("shared_expert_intermediate_size", Qwen4Config::SHARED_INTER) ||
        !check_int("num_attention_heads", Qwen4Config::ATTN_Q_HEADS) ||
        !check_int("num_key_value_heads", Qwen4Config::ATTN_KV_HEADS) ||
        !check_int("head_dim", Qwen4Config::ATTN_HEAD_DIM) ||
        !check_int("linear_num_key_heads", Qwen4Config::GDN_K_HEADS) ||
        !check_int("linear_num_value_heads", Qwen4Config::GDN_V_HEADS) ||
        !check_int("indexer_n_heads", Qwen4Config::INDEX_Q_HEADS) ||
        !check_int("indexer_kv_heads", Qwen4Config::INDEX_KV_HEADS) ||
        !check_int("indexer_head_dim", Qwen4Config::INDEX_HEAD_DIM) ||
        !check_int("indexer_budget", Qwen4Config::INDEX_BUDGET) ||
        !check_int("indexer_compress_ratio", Qwen4Config::INDEX_COMPRESS_RATIO)) {
        return res;
    }

    // Check for FITQ 2.0 sharded safetensors checkpoint first (FORMAT.md §1)
    std::string fitq_path;
    try {
        fitq_path = find_fitq_checkpoint(model_dir);
    } catch (const std::exception& e) {
        res.reason = e.what();
        return res;
    }
    if (!fitq_path.empty()) {
        try {
            FitqFile ff;
            ff.open(fitq_path, /*verify_sha256=*/false);
            if (ff.is_partial() || ff.is_trimmed()) {
                res.reason = "FITQ 2.0 artifact is marked partial/trimmed";
                return res;
            }
            res.is_fitq = true;
            res.has_mtp = ff.has("mtp.fc_embedding.weight");
            res.ok = true;
            return res;
        } catch (const std::exception& e) {
            res.reason = std::string("FITQ 2.0 validation failed: ") + e.what();
            return res;
        }
    }

    // Verify NVFP4 experts quantization in quantization_config or hf_quant_config.json
    bool nvfp4_ok = false;
    if (cfg.contains("quantization_config") && cfg.at("quantization_config").is_object()) {
        const auto& qc = cfg.at("quantization_config");
        if (qc.contains("quantized_layers") && qc.at("quantized_layers").is_object() &&
            qc.at("quantized_layers").contains("model.language_model.layers.0.mlp.experts")) {
            const auto& l0 = qc.at("quantized_layers").at("model.language_model.layers.0.mlp.experts");
            if (l0.contains("quant_algo") && l0.at("quant_algo").as_string_or("") == "NVFP4") {
                nvfp4_ok = true;
            }
        }
    }
    if (!nvfp4_ok) {
        res.reason = "only NVFP4 or FITQ Qwen4-35B-A3B checkpoints are supported";
        return res;
    }

    std::string idx_path = model_dir + sep + "model.safetensors.index.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(idx_path, ec)) {
        res.reason = "model.safetensors.index.json not found";
        return res;
    }

    res.has_mtp = tc.contains("mtp_num_hidden_layers") && tc.at("mtp_num_hidden_layers").as_int(0) >= 1;
    res.ok = true;
    return res;
}

void load_qwen4_weights(
    const std::string& model_dir,
    Qwen4Weights& out,
    const std::string& ple_offload,
    cudaStream_t stream,
    const std::string& embed_offload_arg,
    const std::string& dense_fp8_arg,
    const std::string& ple_fp8_arg
) {
    std::string fitq_path = find_fitq_checkpoint(model_dir);
    if (!fitq_path.empty()) {
        load_qwen4_fitq_weights(model_dir, fitq_path, out, ple_offload, stream, embed_offload_arg, dense_fp8_arg, ple_fp8_arg);
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    SafetensorsShards sf;
    sf.open_dir(model_dir);
    out.fitq_model_type = "qwen4_moe";
    {
        std::string sep = (!model_dir.empty() && (model_dir.back() == '/' || model_dir.back() == '\\')) ? "" : "/";
        std::error_code ec;
        std::string cfg_p = model_dir + sep + "config.json";
        if (std::filesystem::is_regular_file(cfg_p, ec)) {
            out.fitq_config_sha256 = Sha256::hash_file_hex(cfg_p);
        }
    }

    constexpr size_t H = Qwen4Config::HIDDEN_SIZE;
    constexpr size_t E = Qwen4Config::NUM_EXPERTS;
    constexpr size_t I = Qwen4Config::MOE_INTER;
    constexpr size_t W13_ROWS = Qwen4Config::MOE_W13_ROWS; // 1024

    // Calculate total PLE n-gram table size across all 128 FP8 shards
    const std::string ple_p = "model.language_model.layers." + std::to_string(Qwen4Config::PLE_LAYER_IDX) + ".ple";
    int64_t ple_total_rows = 0;
    for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
        const auto& ti = sf.info(ple_p + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight");
        if (ti.dtype != DType::F8_E4M3 || ti.shape.size() != 2 || ti.shape[1] != Qwen4Config::PLE_HEAD_DIM) {
            throw std::runtime_error("Qwen4 PLE shard dtype/shape mismatch on shard " + std::to_string(s));
        }
        ple_total_rows += ti.shape[0];
    }
    const size_t ple_table_bytes = (size_t)ple_total_rows * Qwen4Config::PLE_HEAD_DIM;

    // Decide PLE, embed_tokens, and dense linear FP8 placement
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    int cur_dev = 0;
    cudaDeviceProp dev_prop{};
    bool is_integrated = false;
    if (cudaGetDevice(&cur_dev) == cudaSuccess &&
        cudaGetDeviceProperties(&dev_prop, cur_dev) == cudaSuccess) {
        is_integrated = (dev_prop.integrated != 0);
    }

    bool ple_on_gpu = true;
    if (ple_offload == "cpu" || ple_offload == "host") {
        ple_on_gpu = false;
    } else if (ple_offload == "gpu" || ple_offload == "vram") {
        ple_on_gpu = true;
    } else {
        // auto: on unified-memory SoCs (RTX Spark N1X / DGX Spark GB10), keep the 20.5 GB PLE table in
        // zero-copy host-mapped unified RAM (avoids duplicating 20.5 GB with zero PCIe penalty).
        // On discrete GPUs, keep PLE in VRAM on >=56 GiB GPUs (170HX 64GB, A100/H100 80GB, PRO 6000)
        // and offload to zero-copy pinned mapped host memory on <56 GiB GPUs (RTX 5090 32GB, 48GB, 24GB).
        ple_on_gpu = !is_integrated && (total_b >= (56ULL * 1024 * 1024 * 1024));
    }

    std::string embed_mode = embed_offload_arg;
    if (embed_mode.empty() || embed_mode == "auto") {
        const char* env_emb = std::getenv("AMPEREGEN_QWEN4_EMBED_OFFLOAD");
        if (env_emb && env_emb[0]) embed_mode = env_emb;
    }
    bool embed_on_gpu = true;
    if (embed_mode == "cpu" || embed_mode == "host") {
        embed_on_gpu = false;
    } else if (embed_mode == "gpu" || embed_mode == "vram") {
        embed_on_gpu = true;
    } else {
        // auto: offload 1.02 GB BF16 embed_tokens to pinned mapped host RAM on <28 GiB GPUs (24 GB 3090/4090)
        embed_on_gpu = (total_b >= (28ULL * 1024 * 1024 * 1024));
    }

    std::string dense_mode = dense_fp8_arg;
    if (dense_mode.empty() || dense_mode == "auto") {
        const char* env_dfp8 = std::getenv("AMPEREGEN_QWEN4_DENSE_FP8");
        if (env_dfp8 && env_dfp8[0]) dense_mode = env_dfp8;
    }
    int fp8_mask = 0; // bit0=lm_head, bit1=gdn, bit2=qsa, bit3=shared, bit4=hc
    if (dense_mode == "full" || dense_mode == "all") {
        fp8_mask = 31; // All dense non-MoE linears (maximum VRAM savings: ~20.50 GB main)
    } else if (dense_mode == "on" || dense_mode == "1" || dense_mode == "true" || dense_mode == "fp8") {
        // Quantize big dense projections (lm_head + GDN + QSA -> ~20.97 GB main), keeping
        // Hyper-Connections & MoE shared expert in BF16 for fused kernels + peak decode speed!
        fp8_mask = 7;
    } else if (dense_mode == "off" || dense_mode == "0" || dense_mode == "false" || dense_mode == "bf16") {
        fp8_mask = 0;
    } else {
        // auto: enable fast FP8 dense (lm_head + GDN + QSA) on <28 GiB GPUs (24 GB 3090/4090)
        // and on unified-memory SoCs (RTX Spark / DGX Spark) to halve dense weight memory traffic.
        fp8_mask = (is_integrated || total_b < (28ULL * 1024 * 1024 * 1024)) ? 7 : 0;
    }

    const WeightBackend* fp8_qb = nullptr;
    if (fp8_mask != 0) {
        fp8_qb = WeightRegistry::find("qwen_fp8");
        if (!fp8_qb) {
            throw std::runtime_error("Qwen4 dense_fp8 mode requires the compiled 'qwen_fp8' weight plugin");
        }
        const char* env_mask = std::getenv("AMPEREGEN_QWEN4_DENSE_FP8_MASK");
        if (env_mask && env_mask[0]) fp8_mask = std::atoi(env_mask);
    }
    const bool fp8_lm     = (fp8_mask & 1) != 0;
    const bool fp8_gdn    = (fp8_mask & 2) != 0;
    const bool fp8_qsa    = (fp8_mask & 4) != 0;
    const bool fp8_shared = (fp8_mask & 8) != 0;
    const bool fp8_hc     = (fp8_mask & 16) != 0;
    const bool dense_fp8  = (fp8_mask != 0);

    out.embed_on_gpu = embed_on_gpu;
    out.dense_fp8 = dense_fp8;

    // Size main GPU weight arena tightly for the selected placement/precision:
    //   Fixed: 17,280 MiB NVFP4 experts + 121 MiB always-BF16/FP32 tensors + 127 MiB alignment/margin
    //   embed_tokens: +972 MiB if on GPU else 0 MiB (pinned zero-copy host)
    //   dense linears: lm=972/496, gdn=1920/972, qsa=520/268, shared=480/248, hc=648/336 MiB (BF16/FP8)
    size_t main_arena_mib = 17288ULL
        + (embed_on_gpu ? 972ULL : 0ULL)
        + (fp8_lm     ? 496ULL : 972ULL)
        + (fp8_gdn    ? 972ULL : 1920ULL)
        + (fp8_qsa    ? 268ULL : 520ULL)
        + (fp8_shared ? 248ULL : 480ULL)
        + (fp8_hc     ? 336ULL : 648ULL);
    out.main_arena.init(main_arena_mib * 1024ULL * 1024ULL);

    // Pinned staging buffer for dense tensors & per-layer NVFP4 expert packing (300 MB)
    constexpr size_t STAGE_CAP = 300ULL * 1024 * 1024;
    constexpr size_t D_STAGE_BYTES = 256ULL * 1024 * 1024;
    uint8_t* h_stage = nullptr;
    uint8_t* d_stage = nullptr; // Temporary 256 MiB GPU staging buffer for Warp-MMA / FP8 packing (freed before PLE!)
    CUDA_CHECK(cudaMallocHost(&h_stage, STAGE_CAP));
    CUDA_CHECK(cudaMalloc(&d_stage, D_STAGE_BYTES));

    try {
        // 1) Embed (VRAM or zero-copy pinned mapped host RAM), LM head (BF16 or FP8), final HC mixer
        if (embed_on_gpu) {
            out.embed_tokens = load_bf16_tensor(sf, "model.language_model.embed_tokens.weight", (size_t)Qwen4Config::VOCAB_SIZE * H, out.main_arena, h_stage, STAGE_CAP, stream);
        } else {
            const auto& eti = sf.info("model.language_model.embed_tokens.weight");
            if (eti.dtype != DType::BF16 || (size_t)eti.numel() != (size_t)Qwen4Config::VOCAB_SIZE * H) {
                throw std::runtime_error("Qwen4 embed_tokens dtype/shape mismatch");
            }
            const size_t eb = eti.nbytes();
            CUDA_CHECK(cudaHostAlloc(&out.h_embed_tokens_pinned, eb, cudaHostAllocMapped));
            std::memcpy(out.h_embed_tokens_pinned, sf.data_ptr("model.language_model.embed_tokens.weight"), eb);
            void* dev_ptr = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, out.h_embed_tokens_pinned, 0));
            out.embed_tokens = static_cast<__nv_bfloat16*>(dev_ptr);
        }
        if (fp8_lm) {
            load_fp8_from_bf16_tensor(
                sf, "lm_head.weight", Qwen4Config::VOCAB_SIZE, (int)H,
                fp8_qb, out.main_arena, h_stage, STAGE_CAP, d_stage, D_STAGE_BYTES,
                out.lm_head_fp8, stream);
            out.lm_head = nullptr;
        } else {
            out.lm_head = load_bf16_tensor(sf, "lm_head.weight", (size_t)Qwen4Config::VOCAB_SIZE * H, out.main_arena, h_stage, STAGE_CAP, stream);
        }
        load_hc_weights(sf, "model.language_model.hyper_connection_mixer", false, out.final_mixer,
                        out.main_arena, h_stage, STAGE_CAP, stream, fp8_hc ? fp8_qb : nullptr, d_stage, D_STAGE_BYTES);

        // 2) PLE dense weights + metadata
        out.ple.w_kv       = load_fused_bf16_tensors(sf, {ple_p + ".key_proj.weight", ple_p + ".value_proj.weight"}, out.main_arena, h_stage, STAGE_CAP, stream);
        out.ple.norm_key   = load_bf16_tensor(sf, ple_p + ".norm_key.weight", Qwen4Config::HC_HIDDEN_SIZE, out.main_arena, h_stage, STAGE_CAP, stream);
        out.ple.norm_query = load_bf16_tensor(sf, ple_p + ".norm_query.weight", Qwen4Config::HC_HIDDEN_SIZE, out.main_arena, h_stage, STAGE_CAP, stream);
        out.ple.norm_conv  = load_bf16_tensor(sf, ple_p + ".norm_conv.weight", Qwen4Config::HC_HIDDEN_SIZE, out.main_arena, h_stage, STAGE_CAP, stream);
        out.ple.conv1d_w   = load_bf16_tensor(sf, ple_p + ".conv1d.weight", (size_t)Qwen4Config::HC_HIDDEN_SIZE * Qwen4Config::PLE_CONV_K, out.main_arena, h_stage, STAGE_CAP, stream);

        out.ple.d_multipliers      = out.main_arena.alloc_typed<int64_t>(Qwen4Config::PLE_NGRAM_SIZE);
        out.ple.d_head_offsets     = out.main_arena.alloc_typed<int64_t>(Qwen4Config::PLE_NUM_HEADS);
        out.ple.d_head_vocab_sizes = out.main_arena.alloc_typed<int64_t>(Qwen4Config::PLE_NUM_HEADS);
        CUDA_CHECK(cudaMemcpyAsync(out.ple.d_multipliers, sf.data_ptr(ple_p + ".ple_embedding.layer_multipliers"), Qwen4Config::PLE_NGRAM_SIZE * 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(out.ple.d_head_offsets, sf.data_ptr(ple_p + ".ple_embedding.ngram_heads_offsets"), Qwen4Config::PLE_NUM_HEADS * 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(out.ple.d_head_vocab_sizes, sf.data_ptr(ple_p + ".ple_embedding.ngram_heads_vocab_sizes"), Qwen4Config::PLE_NUM_HEADS * 8, cudaMemcpyHostToDevice, stream));
        {
            const auto& si = sf.info(ple_p + ".ple_embedding.ngram_embedding.weight_scale");
            const uint8_t* sp = sf.data_ptr(ple_p + ".ple_embedding.ngram_embedding.weight_scale");
            if (si.dtype == DType::FP32) std::memcpy(&out.ple.ngram_weight_scale, sp, 4);
            else if (si.dtype == DType::BF16) out.ple.ngram_weight_scale = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(sp));
            else throw std::runtime_error("Unsupported PLE weight_scale dtype");
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 3) 40 layers (dense + NVFP4 MoE packed cleanly per layer with multi-threaded CPU assembly)
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        constexpr size_t W13_U8_LAYER_BYTES = E * W13_ROWS * (H / 2);     // 268,435,456 (256 MiB)
        constexpr size_t W13_SC_LAYER_BYTES = E * W13_ROWS * (H / 16);    //  33,554,432 ( 32 MiB)
        constexpr size_t W2_U8_LAYER_BYTES  = E * H * (I / 2);            // 134,217,728 (128 MiB)
        constexpr size_t W2_SC_LAYER_BYTES  = E * H * (I / 16);           //  16,777,216 ( 16 MiB)

        std::vector<float> h_w13_s2(E * 2);
        std::vector<float> h_w2_s2(E);

        for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            auto& lw = out.layers[l];
            lw.is_qsa = Qwen4Config::is_qsa_layer(l);
            const std::string lp = "model.language_model.layers." + std::to_string(l);

            load_hc_weights(sf, lp + ".attn_hyper_connection", true, lw.attn_hc,
                            out.main_arena, h_stage, STAGE_CAP, stream, fp8_hc ? fp8_qb : nullptr, d_stage, D_STAGE_BYTES);
            load_hc_weights(sf, lp + ".mlp_hyper_connection",  true, lw.mlp_hc,
                            out.main_arena, h_stage, STAGE_CAP, stream, fp8_hc ? fp8_qb : nullptr, d_stage, D_STAGE_BYTES);

            if (lw.is_qsa) {
                load_qsa_weights(sf, lp + ".self_attn", lw.qsa,
                                 out.main_arena, h_stage, STAGE_CAP, stream, fp8_qsa ? fp8_qb : nullptr, d_stage, D_STAGE_BYTES);
            } else {
                const std::string gp = lp + ".linear_attn";
                if (fp8_gdn) {
                    load_fused_fp8_from_bf16_tensors(
                        sf,
                        {gp + ".in_proj_qkv.weight", gp + ".in_proj_z.weight"},
                        Qwen4Config::GDN_QKVZ_DIM, (int)H,
                        fp8_qb, out.main_arena, h_stage, STAGE_CAP, d_stage, D_STAGE_BYTES,
                        lw.gdn.w_qkvz_fp8, stream);
                    lw.gdn.w_qkvz_ba = nullptr;
                    lw.gdn.w_qkvz    = nullptr;
                    lw.gdn.w_ba      = load_fused_bf16_tensors(
                        sf, {gp + ".in_proj_b.weight", gp + ".in_proj_a.weight"},
                        out.main_arena, h_stage, STAGE_CAP, stream);
                    load_fp8_from_bf16_tensor(
                        sf, gp + ".out_proj.weight",
                        (int)H, Qwen4Config::GDN_V_DIM,
                        fp8_qb, out.main_arena, h_stage, STAGE_CAP, d_stage, D_STAGE_BYTES,
                        lw.gdn.w_out_fp8, stream);
                    lw.gdn.w_out = nullptr;
                } else {
                    lw.gdn.w_qkvz_ba = load_fused_bf16_tensors(
                        sf,
                        {gp + ".in_proj_qkv.weight", gp + ".in_proj_z.weight",
                         gp + ".in_proj_b.weight", gp + ".in_proj_a.weight"},
                        out.main_arena, h_stage, STAGE_CAP, stream);
                    lw.gdn.w_qkvz   = lw.gdn.w_qkvz_ba;
                    lw.gdn.w_ba     = lw.gdn.w_qkvz_ba + (size_t)Qwen4Config::GDN_QKVZ_DIM * H;
                    lw.gdn.w_out    = load_bf16_tensor(sf, gp + ".out_proj.weight", (size_t)H * Qwen4Config::GDN_V_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
                }
                lw.gdn.conv1d_w = load_bf16_tensor(sf, gp + ".conv1d.weight", (size_t)Qwen4Config::GDN_CONV_DIM * Qwen4Config::GDN_CONV_K, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.gdn.A_log    = load_f32_from_any(sf, gp + ".A_log", Qwen4Config::GDN_V_HEADS, out.main_arena, stream);
                lw.gdn.dt_bias  = load_f32_from_any(sf, gp + ".dt_bias", Qwen4Config::GDN_V_HEADS, out.main_arena, stream);
                lw.gdn.norm_w   = load_bf16_tensor(sf, gp + ".norm.weight", Qwen4Config::GDN_HEAD_DIM, out.main_arena, h_stage, STAGE_CAP, stream);
            }

            // MoE dense (router + shared gate always BF16; shared expert gate/up/down BF16 or FP8)
            const std::string mp = lp + ".mlp";
            if (fp8_shared) {
                lw.moe.w_route_sh = nullptr;
                lw.moe.w_router   = load_bf16_tensor(sf, mp + ".gate.weight", E * H, out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_sh_gate  = load_bf16_tensor(sf, mp + ".shared_expert_gate.weight", H, out.main_arena, h_stage, STAGE_CAP, stream);
                load_fused_fp8_from_bf16_tensors(
                    sf,
                    {mp + ".shared_expert.gate_proj.weight", mp + ".shared_expert.up_proj.weight"},
                    2 * Qwen4Config::SHARED_INTER, (int)H,
                    fp8_qb, out.main_arena, h_stage, STAGE_CAP, d_stage, D_STAGE_BYTES,
                    lw.moe.w_sh_gate_up_fp8, stream);
                load_fp8_from_bf16_tensor(
                    sf, mp + ".shared_expert.down_proj.weight",
                    (int)H, Qwen4Config::SHARED_INTER,
                    fp8_qb, out.main_arena, h_stage, STAGE_CAP, d_stage, D_STAGE_BYTES,
                    lw.moe.w_sh_down_fp8, stream);
                lw.moe.w_sh_gate_up = nullptr;
                lw.moe.w_sh_down    = nullptr;
            } else {
                lw.moe.w_route_sh = load_fused_bf16_tensors(
                    sf,
                    {mp + ".gate.weight",
                     mp + ".shared_expert.gate_proj.weight",
                     mp + ".shared_expert.up_proj.weight",
                     mp + ".shared_expert_gate.weight"},
                    out.main_arena, h_stage, STAGE_CAP, stream);
                lw.moe.w_router     = lw.moe.w_route_sh;
                lw.moe.w_sh_gate_up = lw.moe.w_route_sh + (size_t)E * H;
                lw.moe.w_sh_gate    = lw.moe.w_route_sh + (size_t)(E + 2 * Qwen4Config::SHARED_INTER) * H;
                lw.moe.w_sh_down    = load_bf16_tensor(sf, mp + ".shared_expert.down_proj.weight", (size_t)H * Qwen4Config::SHARED_INTER, out.main_arena, h_stage, STAGE_CAP, stream);
            }

            // MoE NVFP4 experts: allocate contiguous GPU arrays
            lw.moe.w13_u8     = out.main_arena.alloc_typed<uint8_t>(W13_U8_LAYER_BYTES);
            lw.moe.w13_scale  = out.main_arena.alloc_typed<uint8_t>(W13_SC_LAYER_BYTES);
            lw.moe.w13_scale2 = out.main_arena.alloc_typed<float>(E * 2);
            lw.moe.w2_u8      = out.main_arena.alloc_typed<uint8_t>(W2_U8_LAYER_BYTES);
            lw.moe.w2_scale   = out.main_arena.alloc_typed<uint8_t>(W2_SC_LAYER_BYTES);
            lw.moe.w2_scale2  = out.main_arena.alloc_typed<float>(E);

            // Parallel assemble w13_u8 (256 MiB fits in 300 MB h_stage!)
            auto parallel_experts = [&](auto fn) {
                std::vector<std::thread> ts;
                ts.reserve(n_threads);
                for (int t = 0; t < n_threads; ++t) {
                    size_t e0 = (E * (size_t)t) / (size_t)n_threads;
                    size_t e1 = (E * (size_t)(t + 1)) / (size_t)n_threads;
                    ts.emplace_back([&, e0, e1]() {
                        for (size_t e = e0; e < e1; ++e) fn(e);
                    });
                }
                for (auto& th : ts) th.join();
            };

            constexpr size_t GATE_U8_SZ = I * (H / 2);     // 524,288
            constexpr size_t GATE_SC_SZ = I * (H / 16);    //  65,536
            constexpr size_t W2_U8_SZ   = H * (I / 2);     // 524,288
            constexpr size_t W2_SC_SZ   = H * (I / 16);    //  65,536

            // 1) w13_u8 [256, 1024, 1024] -> upload to d_stage & Warp-MMA pack directly into lw.moe.w13_u8!
            parallel_experts([&](size_t e) {
                std::string ep = mp + ".experts." + std::to_string(e);
                uint8_t* dst = h_stage + e * (2 * GATE_U8_SZ);
                std::memcpy(dst, sf.data_ptr(ep + ".gate_proj.weight"), GATE_U8_SZ);
                std::memcpy(dst + GATE_U8_SZ, sf.data_ptr(ep + ".up_proj.weight"), GATE_U8_SZ);
                std::memcpy(&h_w13_s2[e * 2 + 0], sf.data_ptr(ep + ".gate_proj.weight_scale_2"), 4);
                std::memcpy(&h_w13_s2[e * 2 + 1], sf.data_ptr(ep + ".up_proj.weight_scale_2"), 4);
                std::memcpy(&h_w2_s2[e], sf.data_ptr(ep + ".down_proj.weight_scale_2"), 4);
            });
            const bool use_m16n8k64 = blackwell_fp4_enabled();
            if (l == 0 && use_m16n8k64) {
                fprintf(stderr, "[qwen4] Packing 40L NVFP4 MoE experts in native Blackwell sm_120a/sm_121a m16n8k64 FP4 MMA layout (0 extra VRAM)\n");
            }
            CUDA_CHECK(cudaMemcpyAsync(d_stage, h_stage, W13_U8_LAYER_BYTES, cudaMemcpyHostToDevice, stream));
            if (use_m16n8k64) {
                muse_pack_nvfp4_u8_m16n8k64_launch(d_stage, lw.moe.w13_u8, (int)(E * W13_ROWS), (int)H, stream);
            } else {
                qwen4_pack_nvfp4_u8_mma_launch(d_stage, lw.moe.w13_u8, (int)(E * W13_ROWS), (int)H, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(lw.moe.w13_scale2, h_w13_s2.data(), E * 2 * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(lw.moe.w2_scale2, h_w2_s2.data(), E * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // 2) w13_scale (32 MiB) + w2_u8 (128 MiB) + w2_scale (16 MiB) = 176 MiB (all fit in one d_stage!)
            uint8_t* h_w13_sc = h_stage;
            uint8_t* h_w2_u8  = h_w13_sc + W13_SC_LAYER_BYTES;
            uint8_t* h_w2_sc  = h_w2_u8 + W2_U8_LAYER_BYTES;
            parallel_experts([&](size_t e) {
                std::string ep = mp + ".experts." + std::to_string(e);
                uint8_t* dst_sc = h_w13_sc + e * (2 * GATE_SC_SZ);
                std::memcpy(dst_sc, sf.data_ptr(ep + ".gate_proj.weight_scale"), GATE_SC_SZ);
                std::memcpy(dst_sc + GATE_SC_SZ, sf.data_ptr(ep + ".up_proj.weight_scale"), GATE_SC_SZ);
                std::memcpy(h_w2_u8 + e * W2_U8_SZ, sf.data_ptr(ep + ".down_proj.weight"), W2_U8_SZ);
                std::memcpy(h_w2_sc + e * W2_SC_SZ, sf.data_ptr(ep + ".down_proj.weight_scale"), W2_SC_SZ);
            });
            uint8_t* d_w13_sc = d_stage;
            uint8_t* d_w2_u8  = d_w13_sc + W13_SC_LAYER_BYTES;
            uint8_t* d_w2_sc  = d_w2_u8 + W2_U8_LAYER_BYTES;
            int32_t* d_non_normal = reinterpret_cast<int32_t*>(d_w2_sc + W2_SC_LAYER_BYTES); // fits in 256 MiB (176 MiB used)
            CUDA_CHECK(cudaMemsetAsync(d_non_normal, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemcpyAsync(d_stage, h_stage, W13_SC_LAYER_BYTES + W2_U8_LAYER_BYTES + W2_SC_LAYER_BYTES, cudaMemcpyHostToDevice, stream));
            qwen4_pack_nvfp4_scale_mma_launch(d_w13_sc, lw.moe.w13_scale, (int)(E * W13_ROWS), (int)H, stream, d_non_normal);
            if (use_m16n8k64) {
                muse_pack_nvfp4_u8_m16n8k64_launch(d_w2_u8, lw.moe.w2_u8, (int)(E * H), (int)I, stream);
            } else {
                qwen4_pack_nvfp4_u8_mma_launch(d_w2_u8, lw.moe.w2_u8, (int)(E * H), (int)I, stream);
            }
            qwen4_pack_nvfp4_scale_mma_launch(d_w2_sc, lw.moe.w2_scale, (int)(E * H), (int)I, stream, d_non_normal);
            int32_t h_non_normal = 1;
            CUDA_CHECK(cudaMemcpyAsync(&h_non_normal, d_non_normal, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            lw.moe.all_normal_scales = (h_non_normal == 0);
            lw.moe.m16n8k64_layout = use_m16n8k64;
        }

        // Release temporary GPU staging buffer before allocating PLE arena (0 persistent VRAM overhead!)
        cudaFree(d_stage);
        d_stage = nullptr;

        // 4) Load 128-shard FP8 PLE n-gram table (20.48 GB) into VRAM or pinned zero-copy mapped host RAM!
        out.ple.ngram_total_rows = ple_total_rows;
        out.ple.on_gpu = ple_on_gpu;
        if (ple_on_gpu) {
            out.ple_arena.init(ple_table_bytes + 16ULL * 1024 * 1024);
            uint8_t* d_tbl = out.ple_arena.alloc_typed<uint8_t>(ple_table_bytes);
            size_t byte_off = 0;
            for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                std::string k = ple_p + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                size_t nb = sf.info(k).nbytes();
                copy_host_to_dev_chunked(sf.data_ptr(k), d_tbl + byte_off, nb, h_stage, STAGE_CAP, stream);
                byte_off += nb;
            }
            out.ple.d_ngram_table = d_tbl;
        } else {
            CUDA_CHECK(cudaHostAlloc(&out.ple.h_ngram_table_pinned, ple_table_bytes, cudaHostAllocMapped));
            std::vector<size_t> shard_offs(Qwen4Config::PLE_NUM_SHARDS + 1, 0);
            for (int s = 0; s < Qwen4Config::PLE_NUM_SHARDS; ++s) {
                std::string k = ple_p + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                shard_offs[s + 1] = shard_offs[s] + sf.info(k).nbytes();
            }
            // Copy all 128 shards in parallel into pinned host RAM
            std::vector<std::thread> ts;
            ts.reserve(n_threads);
            for (int t = 0; t < n_threads; ++t) {
                int s0 = (Qwen4Config::PLE_NUM_SHARDS * t) / n_threads;
                int s1 = (Qwen4Config::PLE_NUM_SHARDS * (t + 1)) / n_threads;
                ts.emplace_back([&, s0, s1]() {
                    for (int s = s0; s < s1; ++s) {
                        std::string k = ple_p + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        size_t nb = shard_offs[s + 1] - shard_offs[s];
                        std::memcpy(out.ple.h_ngram_table_pinned + shard_offs[s], sf.data_ptr(k), nb);
                    }
                });
            }
            for (auto& th : ts) th.join();
            void* dev_ptr = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, out.ple.h_ngram_table_pinned, 0));
            out.ple.d_ngram_table = static_cast<const uint8_t*>(dev_ptr);
        }

        cudaFreeHost(h_stage);
    } catch (...) {
        if (d_stage) cudaFree(d_stage);
        cudaFreeHost(h_stage);
        out.destroy();
        throw;
    }

    int normal_layers = 0;
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        if (out.layers[l].moe.all_normal_scales) ++normal_layers;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[qwen4_loader] Loaded Qwen4-35B-A3B-NVFP4 (40L: 30 GDN + 10 QSA + 256E NVFP4, dense=%s, embed=%s, fast-scales=%d/40): "
            "VRAM=%.2f GB (main=%.2f GB, PLE=%s %.2f GB) in %.2fs\n",
            dense_fp8 ? "FP8" : "BF16",
            embed_on_gpu ? "GPU" : "pinned-host",
            normal_layers,
            out.vram_bytes() / 1e9,
            out.main_arena.used() / 1e9,
            ple_on_gpu ? "GPU" : "pinned-host",
            ple_table_bytes / 1e9,
            sec);
}

void load_qwen4_mtp_weights(
    const std::string& model_dir,
    Qwen4MTPWeights& out,
    cudaStream_t stream
) {
    auto t0 = std::chrono::steady_clock::now();
    constexpr size_t H = Qwen4Config::HIDDEN_SIZE;
    constexpr size_t HCH = Qwen4Config::HC_HIDDEN_SIZE;
    constexpr size_t E = Qwen4Config::NUM_EXPERTS;

    // FITQ 2.0 built-in MTP path: unpack fq6/plain8 MTP tensors on GPU into native BF16/NVFP4 MTP layout!
    std::string fitq_path = find_fitq_checkpoint(model_dir);
    if (!fitq_path.empty()) {
        FitqFile ff;
        ff.open(fitq_path, /*verify_sha256=*/false);
        if (!ff.has("mtp.fc_embedding.weight")) {
            throw std::runtime_error("FITQ 2.0 Qwen4 MTP tensors missing from checkpoint");
        }
        const char* exp_env = std::getenv("AMPEREGEN_QWEN4_MTP_EXPERTS");
        bool use_nvfp4_experts = !(exp_env && std::string(exp_env) == "bf16");
        const size_t MTP_ARENA_BYTES = use_nvfp4_experts
            ? (760ULL * 1024 * 1024)
            : (1900ULL * 1024 * 1024);
        out.arena.init(MTP_ARENA_BYTES);

        constexpr size_t STAGE_CAP = 64ULL * 1024 * 1024;
        uint8_t* h_stage = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_stage, STAGE_CAP));
        GpuArena tmp_raw;
        tmp_raw.init(32ULL * 1024 * 1024);
        float* d_tmp_f32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp_f32, (size_t)8192 * 2048 * sizeof(float)));

        try {
            // Upload MTP.* signs into a tiny temporary map (in tmp_signs arena)
            GpuArena sign_arena;
            std::unordered_map<std::string, const uint32_t*> sign_ptrs;
            {
                std::vector<const FitqRecord*> srecs;
                size_t tot = 0;
                for (const auto& kv : ff.records()) {
                    if (kv.second.kind == FitqKind::SIGNS && kv.first.rfind("MTP.", 0) == 0) {
                        srecs.push_back(&kv.second);
                        tot += ((kv.second.part("bits").nbytes + 15ULL) & ~15ULL);
                    }
                }
                if (tot > 0) {
                    sign_arena.init(tot + 65536ULL);
                    uint8_t* d_base = static_cast<uint8_t*>(sign_arena.alloc(tot, 256));
                    std::vector<uint8_t> h_s(tot, 0);
                    size_t off = 0;
                    for (const auto* r : srecs) {
                        size_t nb = r->part("bits").nbytes;
                        std::memcpy(h_s.data() + off, ff.part_ptr(*r, "bits"), nb);
                        sign_ptrs[r->name] = reinterpret_cast<const uint32_t*>(d_base + off);
                        off += ((nb + 15ULL) & ~15ULL);
                    }
                    copy_host_to_dev_chunked(h_s.data(), d_base, tot, h_stage, STAGE_CAP, stream);
                }
            }

            auto unpack_to_bf16 = [&](const std::string& name, __nv_bfloat16* dst) {
                const auto& rec = ff.require_known(name);
                if (rec.kind == FitqKind::EXACT) {
                    size_t nb = fitq_numel_shape(rec.shape) * 2;
                    copy_host_to_dev_chunked(ff.part_ptr(rec, "data"), dst, nb, h_stage, STAGE_CAP, stream);
                    return;
                }
                tmp_raw.reset();
                FitqLinearWeight w = fitq_load_linear(ff, name, (int)rec.shape[0], (int)rec.shape[1],
                                                      sign_ptrs, tmp_raw, h_stage, STAGE_CAP, stream);
                fitq_dequant_unrotate_to_bf16_launch(w, dst, d_tmp_f32, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            };
            auto load_mtp_bf16 = [&](const std::string& name, size_t expected_elems) -> __nv_bfloat16* {
                auto* dst = out.arena.alloc_typed<__nv_bfloat16>(expected_elems);
                unpack_to_bf16(name, dst);
                return dst;
            };
            auto load_mtp_fused_bf16 = [&](const std::vector<std::string>& names) -> __nv_bfloat16* {
                size_t total = 0;
                for (const auto& n : names) total += fitq_numel_shape(ff.require_known(n).shape);
                auto* dst = out.arena.alloc_typed<__nv_bfloat16>(total);
                size_t off = 0;
                for (const auto& n : names) {
                    size_t ne = fitq_numel_shape(ff.require_known(n).shape);
                    unpack_to_bf16(n, dst + off);
                    off += ne;
                }
                return dst;
            };

            out.pre_fc_norm_embedding = load_mtp_bf16("mtp.pre_fc_norm_embedding.weight", H);
            out.pre_fc_norm_hidden    = load_mtp_bf16("mtp.pre_fc_norm_hidden.weight", HCH);
            out.fc_embedding          = load_mtp_bf16("mtp.fc_embedding.weight", H * H);
            out.fc_hidden             = load_mtp_bf16("mtp.fc_hidden.weight", H * H);

            fitq_load_hc_weights(ff, "mtp.layers.0.attn_hyper_connection", true, sign_ptrs, out.attn_hc,
                                 out.arena, h_stage, STAGE_CAP, stream, true, &tmp_raw, d_tmp_f32);
            fitq_load_hc_weights(ff, "mtp.layers.0.mlp_hyper_connection", true, sign_ptrs, out.mlp_hc,
                                 out.arena, h_stage, STAGE_CAP, stream, true, &tmp_raw, d_tmp_f32);

            const std::string qp = "mtp.layers.0.self_attn";
            out.qsa.w_qkv_iqk = load_mtp_fused_bf16({
                qp + ".q_proj.weight", qp + ".k_proj.weight", qp + ".v_proj.weight",
                qp + ".indexer.index_qk_proj.weight"});
            out.qsa.w_qkv      = out.qsa.w_qkv_iqk;
            out.qsa.w_index_qk = out.qsa.w_qkv_iqk + (size_t)Qwen4Config::ATTN_QKV_DIM * H;
            out.qsa.w_o        = load_mtp_bf16(qp + ".o_proj.weight", H * Qwen4Config::ATTN_Q_DIM);
            out.qsa.q_norm     = load_mtp_bf16(qp + ".q_norm.weight", Qwen4Config::ATTN_HEAD_DIM);
            out.qsa.k_norm     = load_mtp_bf16(qp + ".k_norm.weight", Qwen4Config::ATTN_HEAD_DIM);
            out.qsa.index_q_norm = load_mtp_bf16(qp + ".indexer.q_layernorm.weight", Qwen4Config::INDEX_HEAD_DIM);
            out.qsa.index_k_norm = load_mtp_bf16(qp + ".indexer.k_layernorm.weight", Qwen4Config::INDEX_HEAD_DIM);

            const std::string mp = "mtp.layers.0.mlp";
            out.w_route_sh = load_mtp_fused_bf16({
                mp + ".gate.weight", mp + ".shared_expert.gate_proj.weight",
                mp + ".shared_expert.up_proj.weight", mp + ".shared_expert_gate.weight"});
            out.w_router     = out.w_route_sh;
            out.w_sh_gate_up = out.w_route_sh + E * H;
            out.w_sh_gate    = out.w_route_sh + (E + 2 * Qwen4Config::SHARED_INTER) * H;
            out.w_sh_down    = load_mtp_bf16(mp + ".shared_expert.down_proj.weight", H * Qwen4Config::SHARED_INTER);

            constexpr size_t W13_ELEMS = E * Qwen4Config::MOE_W13_ROWS * H;
            constexpr size_t W2_ELEMS  = E * H * Qwen4Config::MOE_INTER;
            if (use_nvfp4_experts) {
                out.w13_u8     = out.arena.alloc_typed<uint8_t>(W13_ELEMS / 2);
                out.w13_scale  = out.arena.alloc_typed<uint8_t>(W13_ELEMS / 16);
                out.w13_scale2 = out.arena.alloc_typed<float>(E * 2);
                out.w2_u8      = out.arena.alloc_typed<uint8_t>(W2_ELEMS / 2);
                out.w2_scale   = out.arena.alloc_typed<uint8_t>(W2_ELEMS / 16);
                out.w2_scale2  = out.arena.alloc_typed<float>(E);

                GpuArena tmp;
                tmp.init(W13_ELEMS * 2 + W13_ELEMS / 2 + W13_ELEMS / 16 + 16ULL * 1024 * 1024);
                __nv_bfloat16* tmp_gu = tmp.alloc_typed<__nv_bfloat16>(W13_ELEMS);
                for (size_t e = 0; e < E; ++e) {
                    std::string ep = mp + ".experts." + std::to_string(e);
                    std::string k13 = ff.has(ep + ".gate_up") ? (ep + ".gate_up") : (ep + ".gate_up.weight");
                    unpack_to_bf16(k13, tmp_gu + e * Qwen4Config::MOE_W13_ROWS * H);
                }
                uint8_t* raw_w13_u8 = tmp.alloc_typed<uint8_t>(W13_ELEMS / 2);
                uint8_t* raw_w13_sc = tmp.alloc_typed<uint8_t>(W13_ELEMS / 16);
                int32_t* d_nn = tmp.alloc_typed<int32_t>(1);
                CUDA_CHECK(cudaMemsetAsync(d_nn, 0, sizeof(int32_t), stream));
                qwen4_quantize_bf16_to_nvfp4_submats_launch(tmp_gu, raw_w13_u8, raw_w13_sc, out.w13_scale2, (int)(E * 2), stream);
                qwen4_pack_nvfp4_u8_mma_launch(raw_w13_u8, out.w13_u8, (int)(E * Qwen4Config::MOE_W13_ROWS), (int)H, stream);
                qwen4_pack_nvfp4_scale_mma_launch(raw_w13_sc, out.w13_scale, (int)(E * Qwen4Config::MOE_W13_ROWS), (int)H, stream, d_nn);
                int32_t h_nn1 = 1;
                CUDA_CHECK(cudaMemcpyAsync(&h_nn1, d_nn, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tmp.release();

                tmp.init(W2_ELEMS * 2 + W2_ELEMS / 2 + W2_ELEMS / 16 + 16ULL * 1024 * 1024);
                __nv_bfloat16* tmp_dn = tmp.alloc_typed<__nv_bfloat16>(W2_ELEMS);
                for (size_t e = 0; e < E; ++e) {
                    std::string ep = mp + ".experts." + std::to_string(e);
                    std::string k2 = ff.has(ep + ".down") ? (ep + ".down") : (ep + ".down.weight");
                    unpack_to_bf16(k2, tmp_dn + e * H * Qwen4Config::MOE_INTER);
                }
                uint8_t* raw_w2_u8 = tmp.alloc_typed<uint8_t>(W2_ELEMS / 2);
                uint8_t* raw_w2_sc = tmp.alloc_typed<uint8_t>(W2_ELEMS / 16);
                d_nn = tmp.alloc_typed<int32_t>(1);
                CUDA_CHECK(cudaMemsetAsync(d_nn, 0, sizeof(int32_t), stream));
                qwen4_quantize_bf16_to_nvfp4_submats_launch(tmp_dn, raw_w2_u8, raw_w2_sc, out.w2_scale2, (int)E, stream);
                qwen4_pack_nvfp4_u8_mma_launch(raw_w2_u8, out.w2_u8, (int)(E * H), (int)Qwen4Config::MOE_INTER, stream);
                qwen4_pack_nvfp4_scale_mma_launch(raw_w2_sc, out.w2_scale, (int)(E * H), (int)Qwen4Config::MOE_INTER, stream, d_nn);
                int32_t h_nn2 = 1;
                CUDA_CHECK(cudaMemcpyAsync(&h_nn2, d_nn, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tmp.release();
                out.all_normal_scales = (h_nn1 == 0 && h_nn2 == 0);
            } else {
                out.w_experts_gate_up = out.arena.alloc_typed<__nv_bfloat16>(W13_ELEMS);
                out.w_experts_down    = out.arena.alloc_typed<__nv_bfloat16>(W2_ELEMS);
                for (size_t e = 0; e < E; ++e) {
                    std::string ep = mp + ".experts." + std::to_string(e);
                    std::string k13 = ff.has(ep + ".gate_up") ? (ep + ".gate_up") : (ep + ".gate_up.weight");
                    std::string k2  = ff.has(ep + ".down")    ? (ep + ".down")    : (ep + ".down.weight");
                    unpack_to_bf16(k13, out.w_experts_gate_up + e * Qwen4Config::MOE_W13_ROWS * H);
                    unpack_to_bf16(k2,  out.w_experts_down    + e * H * Qwen4Config::MOE_INTER);
                }
            }

            fitq_load_hc_weights(ff, "mtp.hyper_connection_mixer", false, sign_ptrs, out.final_mixer,
                                 out.arena, h_stage, STAGE_CAP, stream, true, &tmp_raw, d_tmp_f32);
            sign_arena.release();
            cudaFree(d_tmp_f32);
            tmp_raw.release();
            cudaFreeHost(h_stage);
        } catch (...) {
            cudaFree(d_tmp_f32);
            tmp_raw.release();
            cudaFreeHost(h_stage);
            out.arena.release();
            throw;
        }
        out.loaded = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[qwen4_mtp] Loaded native 1-layer FITQ2->%s QSA+MoE MTP: %.2f GB VRAM in %.2fs\n",
                use_nvfp4_experts ? "NVFP4-experts" : "BF16", out.arena.used() / 1e9, sec);
        return;
    }

    SafetensorsShards sf;
    sf.open_dir(model_dir);

    if (!sf.has("mtp.fc_embedding.weight") || !sf.has("mtp.layers.0.mlp.experts.gate_up_proj")) {
        throw std::runtime_error("Qwen4 MTP tensors missing from checkpoint");
    }

    const char* exp_env = std::getenv("AMPEREGEN_QWEN4_MTP_EXPERTS");
    bool use_nvfp4_experts = !(exp_env && std::string(exp_env) == "bf16");
    const size_t MTP_ARENA_BYTES = use_nvfp4_experts
        ? (720ULL * 1024 * 1024)
        : (1850ULL * 1024 * 1024);
    out.arena.init(MTP_ARENA_BYTES);

    constexpr size_t STAGE_CAP = 256ULL * 1024 * 1024;
    uint8_t* h_stage = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_stage, STAGE_CAP));
    try {
        out.pre_fc_norm_embedding = load_bf16_tensor(sf, "mtp.pre_fc_norm_embedding.weight", H, out.arena, h_stage, STAGE_CAP, stream);
        out.pre_fc_norm_hidden    = load_bf16_tensor(sf, "mtp.pre_fc_norm_hidden.weight", HCH, out.arena, h_stage, STAGE_CAP, stream);
        out.fc_embedding          = load_bf16_tensor(sf, "mtp.fc_embedding.weight", H * H, out.arena, h_stage, STAGE_CAP, stream);
        out.fc_hidden             = load_bf16_tensor(sf, "mtp.fc_hidden.weight", H * H, out.arena, h_stage, STAGE_CAP, stream);

        load_hc_weights(sf, "mtp.layers.0.attn_hyper_connection", true, out.attn_hc, out.arena, h_stage, STAGE_CAP, stream);
        load_hc_weights(sf, "mtp.layers.0.mlp_hyper_connection",  true, out.mlp_hc,  out.arena, h_stage, STAGE_CAP, stream);
        load_qsa_weights(sf, "mtp.layers.0.self_attn", out.qsa, out.arena, h_stage, STAGE_CAP, stream);

        const std::string mp = "mtp.layers.0.mlp";
        out.w_route_sh = load_fused_bf16_tensors(
            sf,
            {mp + ".gate.weight",
             mp + ".shared_expert.gate_proj.weight",
             mp + ".shared_expert.up_proj.weight",
             mp + ".shared_expert_gate.weight"},
            out.arena, h_stage, STAGE_CAP, stream);
        out.w_router          = out.w_route_sh;
        out.w_sh_gate_up      = out.w_route_sh + E * H;
        out.w_sh_gate         = out.w_route_sh + (E + 2 * Qwen4Config::SHARED_INTER) * H;
        out.w_sh_down         = load_bf16_tensor(sf, mp + ".shared_expert.down_proj.weight", H * Qwen4Config::SHARED_INTER, out.arena, h_stage, STAGE_CAP, stream);

        if (use_nvfp4_experts) {
            constexpr size_t W13_ELEMS = E * Qwen4Config::MOE_W13_ROWS * H;
            constexpr size_t W2_ELEMS  = E * H * Qwen4Config::MOE_INTER;
            out.w13_u8     = out.arena.alloc_typed<uint8_t>(W13_ELEMS / 2);
            out.w13_scale  = out.arena.alloc_typed<uint8_t>(W13_ELEMS / 16);
            out.w13_scale2 = out.arena.alloc_typed<float>(E * 2);
            out.w2_u8      = out.arena.alloc_typed<uint8_t>(W2_ELEMS / 2);
            out.w2_scale   = out.arena.alloc_typed<uint8_t>(W2_ELEMS / 16);
            out.w2_scale2  = out.arena.alloc_typed<float>(E);

            GpuArena tmp;
            tmp.init(W13_ELEMS * 2 + W13_ELEMS / 2 + W13_ELEMS / 16 + 16ULL * 1024 * 1024);
            __nv_bfloat16* tmp_gu = load_bf16_tensor(sf, mp + ".experts.gate_up_proj", W13_ELEMS, tmp, h_stage, STAGE_CAP, stream);
            uint8_t* raw_w13_u8 = tmp.alloc_typed<uint8_t>(W13_ELEMS / 2);
            uint8_t* raw_w13_sc = tmp.alloc_typed<uint8_t>(W13_ELEMS / 16);
            int32_t* d_nn = tmp.alloc_typed<int32_t>(1);
            CUDA_CHECK(cudaMemsetAsync(d_nn, 0, sizeof(int32_t), stream));
            qwen4_quantize_bf16_to_nvfp4_submats_launch(tmp_gu, raw_w13_u8, raw_w13_sc, out.w13_scale2, (int)(E * 2), stream);
            qwen4_pack_nvfp4_u8_mma_launch(raw_w13_u8, out.w13_u8, (int)(E * Qwen4Config::MOE_W13_ROWS), (int)H, stream);
            qwen4_pack_nvfp4_scale_mma_launch(raw_w13_sc, out.w13_scale, (int)(E * Qwen4Config::MOE_W13_ROWS), (int)H, stream, d_nn);
            int32_t h_nn1 = 1;
            CUDA_CHECK(cudaMemcpyAsync(&h_nn1, d_nn, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tmp.release();

            tmp.init(W2_ELEMS * 2 + W2_ELEMS / 2 + W2_ELEMS / 16 + 16ULL * 1024 * 1024);
            __nv_bfloat16* tmp_dn = load_bf16_tensor(sf, mp + ".experts.down_proj", W2_ELEMS, tmp, h_stage, STAGE_CAP, stream);
            uint8_t* raw_w2_u8 = tmp.alloc_typed<uint8_t>(W2_ELEMS / 2);
            uint8_t* raw_w2_sc = tmp.alloc_typed<uint8_t>(W2_ELEMS / 16);
            d_nn = tmp.alloc_typed<int32_t>(1);
            CUDA_CHECK(cudaMemsetAsync(d_nn, 0, sizeof(int32_t), stream));
            qwen4_quantize_bf16_to_nvfp4_submats_launch(tmp_dn, raw_w2_u8, raw_w2_sc, out.w2_scale2, (int)E, stream);
            qwen4_pack_nvfp4_u8_mma_launch(raw_w2_u8, out.w2_u8, (int)(E * H), (int)Qwen4Config::MOE_INTER, stream);
            qwen4_pack_nvfp4_scale_mma_launch(raw_w2_sc, out.w2_scale, (int)(E * H), (int)Qwen4Config::MOE_INTER, stream, d_nn);
            int32_t h_nn2 = 1;
            CUDA_CHECK(cudaMemcpyAsync(&h_nn2, d_nn, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tmp.release();
            out.all_normal_scales = (h_nn1 == 0 && h_nn2 == 0);
        } else {
            out.w_experts_gate_up = load_bf16_tensor(sf, mp + ".experts.gate_up_proj", E * Qwen4Config::MOE_W13_ROWS * H, out.arena, h_stage, STAGE_CAP, stream);
            out.w_experts_down    = load_bf16_tensor(sf, mp + ".experts.down_proj", E * H * Qwen4Config::MOE_INTER, out.arena, h_stage, STAGE_CAP, stream);
        }

        load_hc_weights(sf, "mtp.hyper_connection_mixer", false, out.final_mixer, out.arena, h_stage, STAGE_CAP, stream);
        cudaFreeHost(h_stage);
    } catch (...) {
        cudaFreeHost(h_stage);
        out.arena.release();
        throw;
    }

    out.loaded = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[qwen4_mtp] Loaded native 1-layer %s QSA+MoE MTP: %.2f GB VRAM in %.2fs\n",
            use_nvfp4_experts ? "NVFP4-experts" : "BF16", out.arena.used() / 1e9, sec);
}

} // namespace amperegen
