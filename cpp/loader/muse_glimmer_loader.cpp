#include "loader/muse_glimmer_loader.hpp"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "loader/muse_glimmer_quant.hpp"
#include "loader/nvfp4_dequant.hpp"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

void copy_host_to_dev_double_buf(
    const void* src,
    void* dst_dev,
    size_t bytes,
    uint8_t* h_stage[2],
    cudaEvent_t ev[2],
    size_t stage_cap,
    int& cur_buf,
    cudaStream_t stream
) {
    const uint8_t* sp = static_cast<const uint8_t*>(src);
    uint8_t* dp = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = std::min(stage_cap, bytes - off);
        CUDA_CHECK(cudaEventSynchronize(ev[cur_buf]));
        std::memcpy(h_stage[cur_buf], sp + off, chunk);
        CUDA_CHECK(cudaMemcpyAsync(dp + off, h_stage[cur_buf], chunk, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev[cur_buf], stream));
        cur_buf ^= 1;
        off += chunk;
    }
}

__nv_bfloat16* load_bf16_tensor(
    const SafetensorsShards& sf,
    const std::string& name,
    size_t expected_elems,
    GpuArena& arena,
    uint8_t* h_stage[2],
    cudaEvent_t ev[2],
    size_t stage_cap,
    int& cur_buf,
    cudaStream_t stream
) {
    const auto& ti = sf.info(name);
    if (ti.dtype != DType::BF16) {
        throw std::runtime_error("MuseGlimmer expected BF16 tensor for " + name);
    }
    if (expected_elems > 0 && (size_t)ti.numel() != expected_elems) {
        throw std::runtime_error(
            "MuseGlimmer shape mismatch for " + name + ": got " + std::to_string(ti.numel()) +
            ", expected " + std::to_string(expected_elems));
    }
    size_t nb = ti.nbytes();
    auto* dst = arena.alloc_typed<__nv_bfloat16>(nb / 2);
    copy_host_to_dev_double_buf(sf.data_ptr(name), dst, nb, h_stage, ev, stage_cap, cur_buf, stream);
    return dst;
}

__nv_bfloat16* load_fused_bf16_tensors(
    const SafetensorsShards& sf,
    const std::vector<std::string>& names,
    size_t expected_total_elems,
    GpuArena& arena,
    uint8_t* h_stage[2],
    cudaEvent_t ev[2],
    size_t stage_cap,
    int& cur_buf,
    cudaStream_t stream
) {
    size_t total_bytes = 0;
    for (const auto& n : names) {
        const auto& ti = sf.info(n);
        if (ti.dtype != DType::BF16) {
            throw std::runtime_error("MuseGlimmer expected BF16 tensor for " + n);
        }
        total_bytes += ti.nbytes();
    }
    if (expected_total_elems > 0 && (total_bytes / 2) != expected_total_elems) {
        throw std::runtime_error(
            "MuseGlimmer fused shape mismatch: got " + std::to_string(total_bytes / 2) +
            ", expected " + std::to_string(expected_total_elems));
    }
    auto* dst = arena.alloc_typed<__nv_bfloat16>(total_bytes / 2);
    size_t off = 0;
    for (const auto& n : names) {
        size_t nb = sf.info(n).nbytes();
        copy_host_to_dev_double_buf(
            sf.data_ptr(n), reinterpret_cast<uint8_t*>(dst) + off,
            nb, h_stage, ev, stage_cap, cur_buf, stream);
        off += nb;
    }
    return dst;
}

// One NVFP4 source tensor inside a fused destination group.
struct Nvfp4TensorSpec {
    std::string base;   // tensor base name without suffixes, e.g. "model.language_model.layers.0.self_attn.q_proj"
    size_t out_dim = 0;
    size_t in_dim = 0;
    size_t dst_row = 0; // row offset of this source inside the fused destination buffer
};

void validate_nvfp4_tensor(const SafetensorsShards& sf, const Nvfp4TensorSpec& s) {
    const std::string wn = s.base + ".weight";
    const std::string sn = wn + "_scale";
    const std::string gn = wn + "_scale_2";
    if (!sf.has(wn) || !sf.has(sn) || !sf.has(gn)) {
        throw std::runtime_error("MuseGlimmer NVFP4 missing tensors for " + s.base);
    }
    if (s.in_dim == 0 || (s.in_dim % 16) != 0) {
        throw std::runtime_error("MuseGlimmer NVFP4 bad in_dim " + std::to_string(s.in_dim) + " for " + s.base);
    }
    const auto& wi = sf.info(wn);
    if (wi.dtype != DType::U8 || wi.shape.size() != 2 ||
        (size_t)wi.shape[0] != s.out_dim || (size_t)wi.shape[1] != s.in_dim / 2) {
        throw std::runtime_error("MuseGlimmer NVFP4 shape mismatch for " + wn);
    }
    const auto& si = sf.info(sn);
    if (si.dtype != DType::F8_E4M3 || si.shape.size() != 2 ||
        (size_t)si.shape[0] != s.out_dim || (size_t)si.shape[1] != s.in_dim / 16) {
        throw std::runtime_error("MuseGlimmer NVFP4 scale shape mismatch for " + sn);
    }
    const auto& gi = sf.info(gn);
    if (gi.dtype != DType::FP32 || gi.numel() != 1) {
        throw std::runtime_error("MuseGlimmer NVFP4 global-scale mismatch for " + gn);
    }
}

// Host-dequantize one fused NVFP4 group (possibly several source tensors stacked
// row-wise) into a contiguous BF16 GPU buffer. Multi-threaded across rows.
__nv_bfloat16* load_nvfp4_group(
    const SafetensorsShards& sf,
    const std::vector<Nvfp4TensorSpec>& specs,
    size_t total_rows,
    size_t in_dim,
    GpuArena& arena,
    uint8_t* h_stage[2],
    cudaEvent_t ev[2],
    size_t stage_cap,
    int& cur_buf,
    cudaStream_t stream
) {
    for (const auto& s : specs) validate_nvfp4_tensor(sf, s);

    auto* dst = arena.alloc_typed<__nv_bfloat16>(total_rows * in_dim);
    std::vector<uint16_t> scratch(total_rows * in_dim);

    unsigned hc = std::thread::hardware_concurrency();
    const int nthreads = hc > 0 ? (int)std::min<unsigned>(hc, 16u) : 1;

    for (const auto& s : specs) {
        const uint8_t* packed = sf.data_ptr(s.base + ".weight");
        const uint8_t* scales = sf.data_ptr(s.base + ".weight_scale");
        float global_scale = 0.0f;
        {
            const uint8_t* gp = sf.data_ptr(s.base + ".weight_scale_2");
            std::memcpy(&global_scale, gp, sizeof(float));
        }
        uint16_t* dst_base = scratch.data() + s.dst_row * in_dim;
        if (nthreads <= 1 || s.out_dim <= 64) {
            nvfp4_dequant_rows(packed, scales, global_scale, in_dim, 0, s.out_dim, dst_base);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(nthreads);
            const size_t rows_per = (s.out_dim + nthreads - 1) / nthreads;
            for (int t = 0; t < nthreads; ++t) {
                const size_t r0 = (size_t)t * rows_per;
                if (r0 >= s.out_dim) break;
                const size_t rn = std::min(rows_per, s.out_dim - r0);
                threads.emplace_back([packed, scales, global_scale, in_dim, r0, rn, dst_base]() {
                    nvfp4_dequant_rows(packed, scales, global_scale, in_dim, r0, rn, dst_base + r0 * in_dim);
                });
            }
            for (auto& th : threads) th.join();
        }
    }

    copy_host_to_dev_double_buf(
        scratch.data(), dst, total_rows * in_dim * sizeof(uint16_t),
        h_stage, ev, stage_cap, cur_buf, stream);
    return dst;
}

} // namespace

MuseGlimmerProbeResult probe_muse_glimmer_checkpoint(const std::string& model_dir) {
    MuseGlimmerProbeResult res;
    std::string cfg_str;
    if (!read_file_str(model_dir + "/config.json", cfg_str)) {
        return res;
    }

    Json root;
    try {
        root = Json::parse(cfg_str);
    } catch (...) {
        return res;
    }
    if (!root.is_object()) return res;

    std::string mtype = root.contains("model_type") ? root.at("model_type").as_string_or("") : "";
    bool arch_match = false;
    if (root.contains("architectures") && root.at("architectures").is_array()) {
        for (const auto& a : root.at("architectures").as_array()) {
            std::string s = a.as_string_or("");
            if (s == "MuseGlimmerForConditionalGeneration" || s == "MuseGlimmerTextForCausalLM") {
                arch_match = true;
            }
        }
    }
    if (mtype != "muse_glimmer" && mtype != "muse_glimmer_text" && !arch_match) {
        return res;
    }

    res.is_muse_glimmer = true;
    res.has_vision = root.contains("vision_config") && root.at("vision_config").is_object();

    // Check quantization_config at root or text_config
    const Json& tc = (root.contains("text_config") && root.at("text_config").is_object())
        ? root.at("text_config")
        : root;

    auto extract_quant = [&](const Json& obj) {
        if (obj.contains("quantization_config") && obj.at("quantization_config").is_object()) {
            const Json& qc = obj.at("quantization_config");
            if (qc.contains("quant_method") && qc.at("quant_method").is_string()) {
                res.quant_method = qc.at("quant_method").as_string();
            } else if (qc.contains("quant_algo") && qc.at("quant_algo").is_string()) {
                res.quant_method = qc.at("quant_algo").as_string();
            } else {
                res.quant_method = "quantized";
            }
        }
    };
    extract_quant(root);
    if (res.quant_method.empty()) extract_quant(tc);
    if (res.quant_method.empty() && std::filesystem::exists(model_dir + "/qat_quantization_spec.json")) {
        res.quant_method = "qat_int4";
    }

    MuseGlimmerConfig cfg = MuseGlimmerConfig::default_30b();
    auto get_int = [&](const char* k, int def) -> int {
        return (tc.contains(k) && tc.at(k).is_number()) ? (int)tc.at(k).as_int() : def;
    };
    auto get_flt = [&](const char* k, float def) -> float {
        return (tc.contains(k) && tc.at(k).is_number()) ? (float)tc.at(k).as_double() : def;
    };

    cfg.hidden_size = get_int("hidden_size", cfg.hidden_size);
    cfg.intermediate_size = get_int("intermediate_size", cfg.intermediate_size);
    cfg.num_layers = get_int("num_hidden_layers", cfg.num_layers);
    cfg.num_q_heads = get_int("num_attention_heads", cfg.num_q_heads);
    cfg.num_kv_heads = get_int("num_key_value_heads", cfg.num_kv_heads);
    cfg.head_dim = get_int("head_dim", cfg.head_dim);
    cfg.sliding_window = get_int("sliding_window", cfg.sliding_window);
    cfg.vocab_size = get_int("vocab_size", cfg.vocab_size);
    cfg.max_position_embeddings = get_int("max_position_embeddings", cfg.max_position_embeddings);
    cfg.bos_token_id = get_int("bos_token_id", cfg.bos_token_id);
    cfg.eos_token_0 = get_int("eos_token_id", cfg.eos_token_0);
    cfg.rms_norm_eps = get_flt("rms_norm_eps", cfg.rms_norm_eps);
    cfg.post_norm_eps = get_flt("post_norm_eps", cfg.post_norm_eps);
    cfg.qk_scale_factor = get_flt("qk_scale_factor", cfg.qk_scale_factor);
    cfg.output_multiplier = get_flt("output_multiplier", cfg.output_multiplier);
    cfg.final_logit_softcapping = get_flt("final_logit_softcapping", cfg.final_logit_softcapping);
    if (tc.contains("tie_word_embeddings") && tc.at("tie_word_embeddings").is_bool()) {
        cfg.tie_word_embeddings = tc.at("tie_word_embeddings").as_bool();
    }
    if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
        const Json& rp = tc.at("rope_parameters");
        if (rp.contains("rope_theta") && rp.at("rope_theta").is_number()) {
            cfg.rope_theta = (float)rp.at("rope_theta").as_double();
        }
    } else {
        cfg.rope_theta = get_flt("rope_theta", cfg.rope_theta);
    }

    if (tc.contains("layer_types") && tc.at("layer_types").is_array()) {
        const auto& arr = tc.at("layer_types").as_array();
        if ((int)arr.size() == cfg.num_layers) {
            cfg.layer_is_swa.resize(cfg.num_layers);
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_is_swa[i] = (arr[i].as_string_or("") == "sliding_attention");
            }
        }
    }
    if (tc.contains("layer_rope_theta") && tc.at("layer_rope_theta").is_array()) {
        const auto& arr = tc.at("layer_rope_theta").as_array();
        if ((int)arr.size() == cfg.num_layers) {
            cfg.layer_rope_theta.resize(cfg.num_layers);
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_rope_theta[i] = arr[i].is_number() ? (float)arr[i].as_double() : 0.0f;
            }
        }
    }
    cfg.finalize_layer_maps();

    // Also inspect generation_config.json for multi-EOS IDs (e.g. [200001, 200008])
    std::string gen_str;
    if (read_file_str(model_dir + "/generation_config.json", gen_str)) {
        try {
            Json gc = Json::parse(gen_str);
            if (gc.is_object() && gc.contains("eos_token_id")) {
                const Json& e = gc.at("eos_token_id");
                if (e.is_array() && !e.as_array().empty()) {
                    cfg.eos_token_0 = (int)e.as_array()[0].as_int();
                    if (e.as_array().size() >= 2) cfg.eos_token_1 = (int)e.as_array()[1].as_int();
                } else if (e.is_number()) {
                    cfg.eos_token_0 = (int)e.as_int();
                }
            }
        } catch (...) {}
    }

    res.cfg = cfg;

    // Validate kernel constraints
    if (cfg.head_dim != 128) {
        res.reason = "Unsupported MuseGlimmer head_dim=" + std::to_string(cfg.head_dim) + " (expected 128)";
        return res;
    }
    if ((cfg.hidden_size % 64) != 0 || (cfg.intermediate_size % 64) != 0) {
        res.reason = "MuseGlimmer hidden_size and intermediate_size must be multiples of 64";
        return res;
    }
    if (cfg.num_kv_heads <= 0 || (cfg.num_q_heads % cfg.num_kv_heads) != 0 || cfg.gqa_ratio() > 16) {
        res.reason = "Unsupported MuseGlimmer GQA ratio " + std::to_string(cfg.num_q_heads) + ":" + std::to_string(cfg.num_kv_heads);
        return res;
    }
    if (!res.quant_method.empty()) {
        // modelopt NVFP4 (W4A16/NVFP4, group-16) checkpoints qualify via
        // hf_quant_config.json; weights are host-dequantized to BF16 at load.
        std::string hf_str;
        if (read_file_str(model_dir + "/hf_quant_config.json", hf_str)) {
            Json hf;
            bool parsed = true;
            try {
                hf = Json::parse(hf_str);
            } catch (...) {
                parsed = false;
            }
            std::string reason;
            if (parsed && muse_glimmer_hf_quant_qualifies_nvfp4(hf, reason)) {
                res.is_nvfp4 = true;
                res.nvfp4_group_size = 16;
                res.ok = true;
                return res;
            }
            res.reason = "Quantized MuseGlimmer checkpoint ('" + res.quant_method +
                         "') rejected: " + (parsed ? reason : "unparseable hf_quant_config.json") +
                         "; supported: BF16 and modelopt NVFP4 (group-16)";
            return res;
        }
        res.reason = "Quantized MuseGlimmer checkpoint ('" + res.quant_method +
                     "') is not yet supported; supported: BF16 and modelopt NVFP4 (group-16)";
        return res;
    }

    res.is_bf16 = true;
    res.ok = true;
    return res;
}

void load_muse_glimmer_nvfp4_impl(
    const std::string& model_dir,
    MuseGlimmerWeights& out,
    cudaStream_t stream
) {
    const auto& cfg = out.cfg;

    SafetensorsShards sf;
    sf.open_dir(model_dir);

    std::string pfx = sf.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    if (!sf.has(pfx + "embed_tokens.weight")) {
        throw std::runtime_error("MuseGlimmer missing " + pfx + "embed_tokens.weight");
    }
    const std::string probe_w = pfx + "layers.0.self_attn.q_proj.weight";
    if (!sf.has(probe_w)) {
        throw std::runtime_error("MuseGlimmer missing " + probe_w);
    }
    if (sf.info(probe_w).dtype != DType::U8) {
        throw std::runtime_error("MuseGlimmer NVFP4 checkpoint weight " + probe_w + " is not U8-packed");
    }

    const size_t H = (size_t)cfg.hidden_size;
    const size_t INTER = (size_t)cfg.intermediate_size;
    const size_t Q_DIM = (size_t)cfg.q_dim();
    const size_t KV_DIM = (size_t)cfg.kv_dim();
    const size_t QKVG_DIM = (size_t)cfg.qkvg_dim();
    const size_t V = (size_t)cfg.vocab_size;
    const bool has_lm_head = sf.has("lm_head.weight");

    // Weights land on GPU as BF16 (host-dequantized), so the VRAM budget
    // matches the BF16 path exactly.
    auto aligned256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
    size_t total_bytes = 0;
    total_bytes += aligned256(V * H * 2);                  // embed_tokens
    total_bytes += aligned256(H * 2);                      // final_norm
    if (has_lm_head) total_bytes += aligned256(V * H * 2); // lm_head
    size_t per_layer_bytes =
        4 * aligned256(H * 2) +                // 4 layer norms
        aligned256(QKVG_DIM * H * 2) +         // fused w_qkvg
        aligned256(H * Q_DIM * 2) +            // w_o
        aligned256(2 * INTER * H * 2) +        // fused w_gate_up
        aligned256(H * INTER * 2);             // w_down
    total_bytes += (size_t)cfg.num_layers * per_layer_bytes + (64ULL * 1024 * 1024);

    size_t free_b = 0, total_vram_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_vram_b));
    if (total_bytes > free_b) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "MuseGlimmer NVFP4->BF16 weights need %.2f GiB VRAM, but only %.2f GiB / %.2f GiB is free",
                 total_bytes / 1073741824.0, free_b / 1073741824.0, total_vram_b / 1073741824.0);
        throw std::runtime_error(msg);
    }

    fprintf(stderr,
            "[muse_glimmer] Loading NVFP4 (modelopt W4A16/NVFP4 g16) -> host-dequant BF16 "
            "(L=%d [%d SWA-%d + %d Global-NoPE], H=%d, inter=%d, Q/KV=%d/%d, vocab=%d): %.2f GiB...\n",
            cfg.num_layers, cfg.num_local_layers, cfg.sliding_window, cfg.num_global_layers,
            cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.num_kv_heads,
            cfg.vocab_size, total_bytes / 1073741824.0);

    out.arena.init(total_bytes);

    constexpr size_t STAGE_BYTES = 64ULL * 1024 * 1024;
    uint8_t* h_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMallocHost(&h_stage[i], STAGE_BYTES));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(ev[i], stream));
    }
    int cur_buf = 0;

    try {
        out.embed_tokens = load_nvfp4_group(
            sf, {Nvfp4TensorSpec{pfx + "embed_tokens", V, H, 0}},
            V, H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        out.final_norm = load_bf16_tensor(
            sf, pfx + "norm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        if (has_lm_head) {
            out.lm_head = load_nvfp4_group(
                sf, {Nvfp4TensorSpec{"lm_head", V, H, 0}},
                V, H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        } else {
            out.lm_head = out.embed_tokens;
        }

        out.layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            std::string lp = pfx + "layers." + std::to_string(l) + ".";
            auto& lw = out.layers[l];
            lw.input_layernorm = load_bf16_tensor(
                sf, lp + "input_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.post_attention_layernorm = load_bf16_tensor(
                sf, lp + "post_attention_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.pre_feedforward_layernorm = load_bf16_tensor(
                sf, lp + "pre_feedforward_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.post_feedforward_layernorm = load_bf16_tensor(
                sf, lp + "post_feedforward_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);

            lw.w_qkvg = load_nvfp4_group(
                sf,
                {
                    Nvfp4TensorSpec{lp + "self_attn.q_proj", Q_DIM, H, 0},
                    Nvfp4TensorSpec{lp + "self_attn.k_proj", KV_DIM, H, Q_DIM},
                    Nvfp4TensorSpec{lp + "self_attn.v_proj", KV_DIM, H, Q_DIM + KV_DIM},
                    Nvfp4TensorSpec{lp + "self_attn.gate_proj", Q_DIM, H, Q_DIM + 2 * KV_DIM},
                },
                QKVG_DIM, H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.w_o = load_nvfp4_group(
                sf, {Nvfp4TensorSpec{lp + "self_attn.o_proj", H, Q_DIM, 0}},
                H, Q_DIM, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.w_gate_up = load_nvfp4_group(
                sf,
                {
                    Nvfp4TensorSpec{lp + "mlp.gate_proj", INTER, H, 0},
                    Nvfp4TensorSpec{lp + "mlp.up_proj", INTER, H, INTER},
                },
                2 * INTER, H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.w_down = load_nvfp4_group(
                sf, {Nvfp4TensorSpec{lp + "mlp.down_proj", H, INTER, 0}},
                H, INTER, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            if (h_stage[i]) cudaFreeHost(h_stage[i]);
        }
        out.destroy();
        throw;
    }

    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(ev[i]);
        cudaFreeHost(h_stage[i]);
    }
}

// ============================================================================
// Phase 2: NVFP4 packed-weight path. Checkpoint U8+E4M3 tensors are repacked
// on the GPU at load time into the warp-MMA tile layout (Qwen4's shape-
// generic packers) and stay packed (~16 GB instead of ~56 GB BF16). Decode and
// verify run launch_muse_nvfp4_gemm directly on the packed tiles; prefill
// dequantizes each layer into a BF16 scratch (qwen4_dequant_nvfp4_matrix_
// launch) and reuses gemm_bf16_tn. The embedding stays row-major unpacked
// (launch_muse_nvfp4_embed_gather reads whole rows).
// ============================================================================
namespace {

struct Nvfp4PackCtx {
    uint8_t* raw_u8 = nullptr;      // device scratch: largest source U8 [V, H/2]
    uint8_t* raw_scale = nullptr;   // device scratch: largest source scales
    int32_t* d_flag = nullptr;      // 1 if ANY E4M3 scale byte is non-normal
    uint8_t* h_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    size_t stage_cap = 0;
    int cur_buf = 0;
    bool use_m16n8k64 = false;
    cudaStream_t stream = nullptr;
};

// Upload one source's raw tensors to device scratch, then repack into the
// fused tile buffers starting at `tile_begin` (tile units: 512B u8 / 64B scale).
void pack_nvfp4_source(
    const SafetensorsShards& sf,
    const Nvfp4TensorSpec& spec,
    uint8_t* fused_u8, uint8_t* fused_scale,
    size_t tile_begin,
    Nvfp4PackCtx& pc)
{
    validate_nvfp4_tensor(sf, spec);
    const std::string wn = spec.base + ".weight";
    const std::string sn = wn + "_scale";
    const size_t u8_bytes = spec.out_dim * (spec.in_dim / 2);
    const size_t sc_bytes = spec.out_dim * (spec.in_dim / 16);
    copy_host_to_dev_double_buf(sf.data_ptr(wn), pc.raw_u8, u8_bytes,
                                pc.h_stage, pc.ev, pc.stage_cap, pc.cur_buf, pc.stream);
    copy_host_to_dev_double_buf(sf.data_ptr(sn), pc.raw_scale, sc_bytes,
                                pc.h_stage, pc.ev, pc.stage_cap, pc.cur_buf, pc.stream);
    if (pc.use_m16n8k64) {
        muse_pack_nvfp4_u8_m16n8k64_launch(pc.raw_u8, fused_u8 + tile_begin * 512,
                                           (int)spec.out_dim, (int)spec.in_dim, pc.stream);
    } else {
        qwen4_pack_nvfp4_u8_mma_launch(pc.raw_u8, fused_u8 + tile_begin * 512,
                                       (int)spec.out_dim, (int)spec.in_dim, pc.stream);
    }
    qwen4_pack_nvfp4_scale_mma_launch(pc.raw_scale, fused_scale + tile_begin * 64,
                                      (int)spec.out_dim, (int)spec.in_dim, pc.stream, pc.d_flag);
}

// Pack a fused matrix: sources are packed independently (each [rows, K]) and
// concatenated along rows; every source keeps its own global scale2, exposed
// per-n16-tile through tile_s2 for the GEMM epilogue.
MuseGlimmerNvfp4Fused pack_nvfp4_fused(
    const SafetensorsShards& sf,
    const std::vector<Nvfp4TensorSpec>& specs,
    size_t N, size_t K,
    GpuArena& arena,
    Nvfp4PackCtx& pc)
{
    MuseGlimmerNvfp4Fused m;
    m.N = N;
    m.K = K;
    m.m16n8k64_layout = pc.use_m16n8k64;
    m.u8 = arena.alloc_typed<uint8_t>(N * K / 2);
    m.scale = arena.alloc_typed<uint8_t>(N * K / 16);
    m.tile_s2 = arena.alloc_typed<float>(N / 16);

    const size_t KT = K / 64;
    std::vector<float> h_ts2(N / 16, 0.0f);
    size_t tile_begin = 0;
    size_t row_begin = 0;
    for (const auto& spec : specs) {
        if (spec.in_dim != K || spec.dst_row != row_begin || (spec.out_dim % 16) != 0) {
            throw std::runtime_error("MuseGlimmer NVFP4 pack: invalid source spec for " + spec.base);
        }
        const std::string gn = spec.base + ".weight_scale_2";
        float s2 = 0.0f;
        std::memcpy(&s2, sf.data_ptr(gn), sizeof(float));
        m.sources.push_back(MuseGlimmerNvfp4Fused::Source{row_begin, spec.out_dim, s2});
        for (size_t t = 0; t < spec.out_dim / 16; ++t) h_ts2[row_begin / 16 + t] = s2;
        pack_nvfp4_source(sf, spec, m.u8, m.scale, tile_begin, pc);
        tile_begin += (spec.out_dim / 16) * KT;
        row_begin += spec.out_dim;
    }
    if (row_begin != N) {
        throw std::runtime_error("MuseGlimmer NVFP4 pack: source rows do not sum to fused N");
    }
    copy_host_to_dev_double_buf(h_ts2.data(), m.tile_s2, (N / 16) * sizeof(float),
                                pc.h_stage, pc.ev, pc.stage_cap, pc.cur_buf, pc.stream);
    return m;
}

} // namespace

void load_muse_glimmer_nvfp4_packed_impl(
    const std::string& model_dir,
    MuseGlimmerWeights& out,
    cudaStream_t stream
) {
    const auto& cfg = out.cfg;

    SafetensorsShards sf;
    sf.open_dir(model_dir);

    std::string pfx = sf.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    if (!sf.has(pfx + "embed_tokens.weight")) {
        throw std::runtime_error("MuseGlimmer missing " + pfx + "embed_tokens.weight");
    }
    const std::string probe_w = pfx + "layers.0.self_attn.q_proj.weight";
    if (!sf.has(probe_w)) {
        throw std::runtime_error("MuseGlimmer missing " + probe_w);
    }
    if (sf.info(probe_w).dtype != DType::U8) {
        throw std::runtime_error("MuseGlimmer NVFP4 checkpoint weight " + probe_w + " is not U8-packed");
    }
    if (!sf.has("lm_head.weight")) {
        throw std::runtime_error(
            "MuseGlimmer NVFP4 packed path requires a separate lm_head (tied embeddings unsupported)");
    }

    const size_t H = (size_t)cfg.hidden_size;
    const size_t INTER = (size_t)cfg.intermediate_size;
    const size_t Q_DIM = (size_t)cfg.q_dim();
    const size_t KV_DIM = (size_t)cfg.kv_dim();
    const size_t QKVG_DIM = (size_t)cfg.qkvg_dim();
    const size_t V = (size_t)cfg.vocab_size;

    auto aligned256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
    auto fused_bytes = [&](size_t N, size_t K) {
        return aligned256(N * K / 2) + aligned256(N * K / 16) + aligned256((N / 16) * sizeof(float));
    };
    // 256 MiB BF16 tile scratch (134,217,728 BF16 elems: holds qkvg/o/down in 1 tile,
    // gate_up in 2 tiles, reclaiming ~2.25 GiB VRAM compared to full V*H scratch!)
    const size_t min_tile_bytes = aligned256(std::max<size_t>({H, INTER, Q_DIM}) * 16ULL * 2ULL);
    const size_t scratch_bytes = std::max<size_t>(aligned256(256ULL * 1024 * 1024), min_tile_bytes);

    size_t total_bytes = 0;
    total_bytes += (size_t)cfg.num_layers * (fused_bytes(QKVG_DIM, H) + fused_bytes(H, Q_DIM)
                                            + fused_bytes(2 * INTER, H) + fused_bytes(H, INTER));
    total_bytes += (size_t)cfg.num_layers * 4 * aligned256(H * 2);   // layer norms
    total_bytes += aligned256(H * 2);                                // final norm
    total_bytes += fused_bytes(V, H);                                // lm_head packed
    total_bytes += aligned256(V * H / 2) + aligned256(V * H / 16);   // embed raw (unpacked)
    total_bytes += aligned256(sizeof(int32_t));                      // non-normal flag
    total_bytes += scratch_bytes + (64ULL * 1024 * 1024);            // scratch + margin

    const size_t temp_upload_bytes = (V * H / 2) + (V * H / 16);
    size_t free_b = 0, total_vram_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_vram_b));
    if (total_bytes + temp_upload_bytes > free_b) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "MuseGlimmer NVFP4 packed weights need %.2f GiB VRAM (+ %.2f GiB load staging), but only %.2f GiB / %.2f GiB is free",
                 total_bytes / 1073741824.0, temp_upload_bytes / 1073741824.0,
                 free_b / 1073741824.0, total_vram_b / 1073741824.0);
        throw std::runtime_error(msg);
    }

    const bool use_m16n8k64 = blackwell_fp4_enabled();
    fprintf(stderr,
            "[muse_glimmer] Loading NVFP4 (modelopt %s g16) PACKED "
            "(L=%d [%d SWA-%d + %d Global-NoPE], H=%d, inter=%d, Q/KV=%d/%d, vocab=%d): %.2f GiB weights + %.2f GiB dequant scratch...\n",
            use_m16n8k64 ? "Blackwell sm_120a m16n8k64 FP4 MMA" : "W4A16/NVFP4",
            cfg.num_layers, cfg.num_local_layers, cfg.sliding_window, cfg.num_global_layers,
            cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.num_kv_heads,
            cfg.vocab_size,
            (double)(total_bytes - scratch_bytes) / 1073741824.0,
            (double)scratch_bytes / 1073741824.0);

    out.arena.init(total_bytes);
    out.nvfp4_packed = true;
    out.nvfp4.scratch_bytes = scratch_bytes;

    constexpr size_t STAGE_BYTES = 64ULL * 1024 * 1024;
    uint8_t* h_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMallocHost(&h_stage[i], STAGE_BYTES));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(ev[i], stream));
    }
    Nvfp4PackCtx pc;
    pc.h_stage[0] = h_stage[0]; pc.h_stage[1] = h_stage[1];
    pc.ev[0] = ev[0]; pc.ev[1] = ev[1];
    pc.stage_cap = STAGE_BYTES;
    pc.cur_buf = 0;
    pc.stream = stream;
    pc.use_m16n8k64 = use_m16n8k64;

    try {
        // Temporary device scratch for raw uploads (largest source = lm_head/embed).
        CUDA_CHECK(cudaMalloc(&pc.raw_u8, V * H / 2));
        CUDA_CHECK(cudaMalloc(&pc.raw_scale, V * H / 16));
        CUDA_CHECK(cudaMalloc(&pc.d_flag, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(pc.d_flag, 0, sizeof(int32_t)));

        out.final_norm = load_bf16_tensor(
            sf, pfx + "norm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);

        // Embedding: row-major, uploaded as-is (gather kernel dequantizes rows).
        out.nvfp4.embed_u8 = out.arena.alloc_typed<uint8_t>(V * H / 2);
        out.nvfp4.embed_scale = out.arena.alloc_typed<uint8_t>(V * H / 16);
        copy_host_to_dev_double_buf(sf.data_ptr(pfx + "embed_tokens.weight"), out.nvfp4.embed_u8,
                                    V * H / 2, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);
        copy_host_to_dev_double_buf(sf.data_ptr(pfx + "embed_tokens.weight_scale"), out.nvfp4.embed_scale,
                                    V * H / 16, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);
        float e_s2 = 0.0f;
        std::memcpy(&e_s2, sf.data_ptr(pfx + "embed_tokens.weight_scale_2"), sizeof(float));
        out.nvfp4.embed_scale2 = e_s2;

        out.nvfp4.lm_head = pack_nvfp4_fused(
            sf, {Nvfp4TensorSpec{"lm_head", V, H, 0}}, V, H, out.arena, pc);

        out.nvfp4.scratch = out.arena.alloc_typed<__nv_bfloat16>(scratch_bytes / sizeof(__nv_bfloat16));

        out.layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            std::string lp = pfx + "layers." + std::to_string(l) + ".";
            auto& lw = out.layers[l];
            lw.input_layernorm = load_bf16_tensor(
                sf, lp + "input_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);
            lw.post_attention_layernorm = load_bf16_tensor(
                sf, lp + "post_attention_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);
            lw.pre_feedforward_layernorm = load_bf16_tensor(
                sf, lp + "pre_feedforward_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);
            lw.post_feedforward_layernorm = load_bf16_tensor(
                sf, lp + "post_feedforward_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, pc.cur_buf, stream);

            lw.p_qkvg = pack_nvfp4_fused(sf, {
                Nvfp4TensorSpec{lp + "self_attn.q_proj", Q_DIM, H, 0},
                Nvfp4TensorSpec{lp + "self_attn.k_proj", KV_DIM, H, Q_DIM},
                Nvfp4TensorSpec{lp + "self_attn.v_proj", KV_DIM, H, Q_DIM + KV_DIM},
                Nvfp4TensorSpec{lp + "self_attn.gate_proj", Q_DIM, H, Q_DIM + 2 * KV_DIM},
            }, QKVG_DIM, H, out.arena, pc);
            lw.p_o = pack_nvfp4_fused(sf, {
                Nvfp4TensorSpec{lp + "self_attn.o_proj", H, Q_DIM, 0},
            }, H, Q_DIM, out.arena, pc);
            lw.p_gate_up = pack_nvfp4_fused(sf, {
                Nvfp4TensorSpec{lp + "mlp.gate_proj", INTER, H, 0},
                Nvfp4TensorSpec{lp + "mlp.up_proj", INTER, H, INTER},
            }, 2 * INTER, H, out.arena, pc);
            lw.p_down = pack_nvfp4_fused(sf, {
                Nvfp4TensorSpec{lp + "mlp.down_proj", H, INTER, 0},
            }, H, INTER, out.arena, pc);
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t flag = 1;
        CUDA_CHECK(cudaMemcpy(&flag, pc.d_flag, sizeof(int32_t), cudaMemcpyDeviceToHost));
        out.nvfp4.all_normal_scales = (flag == 0);
        if (!out.nvfp4.all_normal_scales) {
            fprintf(stderr, "[muse_glimmer] Note: non-normal E4M3 group scales detected; using exact slow-scale decode path.\n");
        }

        CUDA_CHECK(cudaFree(pc.raw_u8)); pc.raw_u8 = nullptr;
        CUDA_CHECK(cudaFree(pc.raw_scale)); pc.raw_scale = nullptr;
        CUDA_CHECK(cudaFree(pc.d_flag)); pc.d_flag = nullptr;
    } catch (...) {
        if (pc.raw_u8) cudaFree(pc.raw_u8);
        if (pc.raw_scale) cudaFree(pc.raw_scale);
        if (pc.d_flag) cudaFree(pc.d_flag);
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            if (h_stage[i]) cudaFreeHost(h_stage[i]);
        }
        out.destroy();
        throw;
    }

    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(ev[i]);
        cudaFreeHost(h_stage[i]);
    }
}

void load_muse_glimmer_bf16_impl(
    const std::string& model_dir,
    MuseGlimmerWeights& out,
    cudaStream_t stream
) {
    const auto& cfg = out.cfg;

    SafetensorsShards sf;
    sf.open_dir(model_dir);

    // Detect tensor prefix ("model.language_model." for VLM checkpoints vs "model." for text-only)
    std::string pfx = sf.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    if (!sf.has(pfx + "embed_tokens.weight")) {
        throw std::runtime_error("MuseGlimmer missing " + pfx + "embed_tokens.weight");
    }
    // Verify text linear weights are BF16 (catches unlabeled quantized checkpoints cleanly)
    const std::string probe_w = pfx + "layers.0.self_attn.q_proj.weight";
    if (!sf.has(probe_w)) {
        throw std::runtime_error("MuseGlimmer missing " + probe_w);
    }
    if (sf.info(probe_w).dtype != DType::BF16) {
        throw std::runtime_error("MuseGlimmer checkpoint weight " + probe_w + " is not BF16");
    }

    const size_t H = (size_t)cfg.hidden_size;
    const size_t INTER = (size_t)cfg.intermediate_size;
    const size_t Q_DIM = (size_t)cfg.q_dim();
    const size_t QKVG_DIM = (size_t)cfg.qkvg_dim();
    const size_t V = (size_t)cfg.vocab_size;
    const bool has_lm_head = sf.has("lm_head.weight");

    // Exact total VRAM bytes for single contiguous GpuArena
    auto aligned256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
    size_t total_bytes = 0;
    total_bytes += aligned256(V * H * 2);                  // embed_tokens
    total_bytes += aligned256(H * 2);                      // final_norm
    if (has_lm_head) total_bytes += aligned256(V * H * 2); // lm_head
    size_t per_layer_bytes =
        4 * aligned256(H * 2) +                // 4 layer norms
        aligned256(QKVG_DIM * H * 2) +         // fused w_qkvg
        aligned256(H * Q_DIM * 2) +            // w_o
        aligned256(2 * INTER * H * 2) +        // fused w_gate_up
        aligned256(H * INTER * 2);             // w_down
    total_bytes += (size_t)cfg.num_layers * per_layer_bytes + (64ULL * 1024 * 1024);

    size_t free_b = 0, total_vram_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_vram_b));
    if (total_bytes > free_b) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "MuseGlimmer BF16 text weights need %.2f GiB VRAM, but only %.2f GiB / %.2f GiB is free",
                 total_bytes / 1073741824.0, free_b / 1073741824.0, total_vram_b / 1073741824.0);
        throw std::runtime_error(msg);
    }

    fprintf(stderr,
            "[muse_glimmer] Loading BF16 text weights (L=%d [%d SWA-%d + %d Global-NoPE], H=%d, inter=%d, Q/KV=%d/%d, vocab=%d): %.2f GiB...\n",
            cfg.num_layers, cfg.num_local_layers, cfg.sliding_window, cfg.num_global_layers,
            cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.num_kv_heads,
            cfg.vocab_size, total_bytes / 1073741824.0);

    out.arena.init(total_bytes);

    // Double-buffered 64 MiB pinned host staging for overlapped CPU memcpy + PCIe H2D DMA
    constexpr size_t STAGE_BYTES = 64ULL * 1024 * 1024;
    uint8_t* h_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMallocHost(&h_stage[i], STAGE_BYTES));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(ev[i], stream));
    }
    int cur_buf = 0;

    try {
        out.embed_tokens = load_bf16_tensor(
            sf, pfx + "embed_tokens.weight", V * H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        out.final_norm = load_bf16_tensor(
            sf, pfx + "norm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        if (has_lm_head) {
            out.lm_head = load_bf16_tensor(
                sf, "lm_head.weight", V * H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        } else {
            out.lm_head = out.embed_tokens;
        }

        out.layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            std::string lp = pfx + "layers." + std::to_string(l) + ".";
            auto& lw = out.layers[l];
            lw.input_layernorm = load_bf16_tensor(
                sf, lp + "input_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.post_attention_layernorm = load_bf16_tensor(
                sf, lp + "post_attention_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.pre_feedforward_layernorm = load_bf16_tensor(
                sf, lp + "pre_feedforward_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.post_feedforward_layernorm = load_bf16_tensor(
                sf, lp + "post_feedforward_layernorm.weight", H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);

            lw.w_qkvg = load_fused_bf16_tensors(
                sf,
                {
                    lp + "self_attn.q_proj.weight",
                    lp + "self_attn.k_proj.weight",
                    lp + "self_attn.v_proj.weight",
                    lp + "self_attn.gate_proj.weight",
                },
                QKVG_DIM * H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.w_o = load_bf16_tensor(
                sf, lp + "self_attn.o_proj.weight", H * Q_DIM, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);

            lw.w_gate_up = load_fused_bf16_tensors(
                sf,
                {
                    lp + "mlp.gate_proj.weight",
                    lp + "mlp.up_proj.weight",
                },
                2 * INTER * H, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
            lw.w_down = load_bf16_tensor(
                sf, lp + "mlp.down_proj.weight", H * INTER, out.arena, h_stage, ev, STAGE_BYTES, cur_buf, stream);
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            if (h_stage[i]) cudaFreeHost(h_stage[i]);
        }
        out.destroy();
        throw;
    }

    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(ev[i]);
        cudaFreeHost(h_stage[i]);
    }
}

void load_muse_glimmer_weights(
    const std::string& model_dir,
    MuseGlimmerWeights& out,
    cudaStream_t stream,
    bool force_nvfp4_bf16_dequant
) {
    auto t0 = std::chrono::steady_clock::now();
    auto probe = probe_muse_glimmer_checkpoint(model_dir);
    if (!probe.is_muse_glimmer || !probe.ok) {
        throw std::runtime_error("MuseGlimmer checkpoint check failed: " +
                                 (probe.reason.empty()
                                      ? "not a supported MuseGlimmer checkpoint (BF16 or modelopt NVFP4 g16)"
                                      : probe.reason));
    }

    out.destroy();
    out.cfg = probe.cfg;
    if (probe.is_nvfp4 && !force_nvfp4_bf16_dequant) {
        load_muse_glimmer_nvfp4_packed_impl(model_dir, out, stream);
    } else if (probe.is_nvfp4) {
        load_muse_glimmer_nvfp4_impl(model_dir, out, stream);
    } else {
        load_muse_glimmer_bf16_impl(model_dir, out, stream);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* mode_str = probe.is_nvfp4
        ? (out.nvfp4_packed ? "NVFP4(g16) packed" : "NVFP4(g16)->BF16")
        : "BF16";
    fprintf(stderr, "[muse_glimmer] Loaded %.2f GiB %s weights in %.2f s (%.1f GB/s)\n",
            out.arena.used() / 1073741824.0, mode_str, sec,
            (sec > 1e-6) ? ((double)out.arena.used() / 1e9 / sec) : 0.0);
}

} // namespace amperegen
