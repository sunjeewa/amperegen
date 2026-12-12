#include "loader/qwen4_loader.hpp"
#include "kernels/qwen4_kernels.cuh"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <vector>

namespace amperegen {

namespace {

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

} // namespace

void Qwen4Weights::destroy() {
    if (h_embed_tokens_pinned) {
        cudaFreeHost(h_embed_tokens_pinned);
        h_embed_tokens_pinned = nullptr;
    }
    embed_tokens = nullptr;
    if (ple.h_ngram_table_pinned) {
        cudaFreeHost(ple.h_ngram_table_pinned);
        ple.h_ngram_table_pinned = nullptr;
    }
    ple.d_ngram_table = nullptr;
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
        res.reason = "only NVFP4 experts-quantized Qwen4-35B-A3B checkpoints are supported";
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
    const std::string& dense_fp8_arg
) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsShards sf;
    sf.open_dir(model_dir);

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
            CUDA_CHECK(cudaMemcpyAsync(d_stage, h_stage, W13_U8_LAYER_BYTES, cudaMemcpyHostToDevice, stream));
            qwen4_pack_nvfp4_u8_mma_launch(d_stage, lw.moe.w13_u8, (int)(E * W13_ROWS), (int)H, stream);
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
            qwen4_pack_nvfp4_u8_mma_launch(d_w2_u8, lw.moe.w2_u8, (int)(E * H), (int)I, stream);
            qwen4_pack_nvfp4_scale_mma_launch(d_w2_sc, lw.moe.w2_scale, (int)(E * H), (int)I, stream, d_non_normal);
            int32_t h_non_normal = 1;
            CUDA_CHECK(cudaMemcpyAsync(&h_non_normal, d_non_normal, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            lw.moe.all_normal_scales = (h_non_normal == 0);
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
    SafetensorsShards sf;
    sf.open_dir(model_dir);

    if (!sf.has("mtp.fc_embedding.weight") || !sf.has("mtp.layers.0.mlp.experts.gate_up_proj")) {
        throw std::runtime_error("Qwen4 MTP tensors missing from checkpoint");
    }

    constexpr size_t H = Qwen4Config::HIDDEN_SIZE;
    constexpr size_t HCH = Qwen4Config::HC_HIDDEN_SIZE;
    constexpr size_t E = Qwen4Config::NUM_EXPERTS;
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
