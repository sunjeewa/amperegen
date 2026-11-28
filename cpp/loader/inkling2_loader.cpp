#include "loader/inkling2_loader.hpp"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace amperegen {

namespace {

namespace fs = std::filesystem;

bool read_small_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

std::string resolve_inkling2_safetensors(const std::string& model_dir) {
    std::string p1 = model_dir + "/model-00001-of-00001.safetensors";
    if (fs::exists(p1)) return p1;
    std::string p2 = model_dir + "/model.safetensors";
    if (fs::exists(p2)) return p2;
    return "";
}

} // namespace

Inkling2ProbeResult probe_inkling2_checkpoint(const std::string& model_dir) {
    Inkling2ProbeResult res;
    std::string cfg_str;
    if (!read_small_file(model_dir + "/config.json", cfg_str)) {
        res.reason = "config.json not found";
        return res;
    }
    Json cfg;
    try {
        cfg = Json::parse(cfg_str);
    } catch (const std::exception& e) {
        res.reason = std::string("config.json parse error: ") + e.what();
        return res;
    }
    if (!cfg.is_object()) {
        res.reason = "config.json is not a JSON object";
        return res;
    }

    std::string model_type = cfg.contains("model_type") && cfg.at("model_type").is_string()
                                 ? cfg.at("model_type").as_string()
                                 : "";
    bool arch_match = false;
    if (cfg.contains("architectures") && cfg.at("architectures").is_array()) {
        for (const auto& a : cfg.at("architectures").as_array()) {
            if (a.is_string() && a.as_string() == "Inkling2LoopForConditionalGeneration") {
                arch_match = true;
            }
        }
    }
    if (model_type != "inkling2_loop" && !arch_match) {
        res.is_inkling2 = false;
        res.reason = "not an inkling2_loop checkpoint";
        return res;
    }

    res.is_inkling2 = true;
    if (!cfg.contains("text_config") || !cfg.at("text_config").is_object()) {
        res.reason = "missing text_config";
        return res;
    }
    const Json& tc = cfg.at("text_config");
    auto check_int = [&](const char* k, int expected) -> bool {
        if (!tc.contains(k) || !tc.at(k).is_number() || (int)tc.at(k).as_int() != expected) {
            res.reason = std::string("text_config.") + k + " mismatch (expected " + std::to_string(expected) + ")";
            return false;
        }
        return true;
    };
    if (!check_int("hidden_size", Inkling2Config::HIDDEN_SIZE)) return res;
    if (!check_int("num_hidden_layers", Inkling2Config::NUM_LAYERS)) return res;
    if (!check_int("num_attention_heads", Inkling2Config::NUM_Q_HEADS)) return res;
    if (!check_int("num_key_value_heads", Inkling2Config::NUM_KV_HEADS)) return res;
    if (!check_int("head_dim", Inkling2Config::HEAD_DIM)) return res;
    if (!check_int("n_routed_experts", Inkling2Config::NUM_EXPERTS)) return res;
    if (!check_int("num_experts_per_tok", Inkling2Config::TOP_K)) return res;
    if (!check_int("intermediate_size", Inkling2Config::MOE_INTER)) return res;
    if (!check_int("vocab_size", Inkling2Config::VOCAB_SIZE)) return res;
    if (!check_int("unpadded_vocab_size", Inkling2Config::UNPADDED_VOCAB_SIZE)) return res;

    if (!tc.contains("loop_config") || !tc.at("loop_config").is_object()) {
        res.reason = "missing text_config.loop_config";
        return res;
    }
    const Json& lc = tc.at("loop_config");
    if ((int)lc.at("core_start").as_int() != Inkling2Config::CORE_START ||
        (int)lc.at("core_end").as_int() != Inkling2Config::CORE_END ||
        (int)lc.at("num_passes").as_int() != Inkling2Config::NUM_PASSES ||
        (int)lc.at("gate_rank").as_int() != Inkling2Config::GATE_RANK) {
        res.reason = "unsupported loop_config dimensions";
        return res;
    }

    if (resolve_inkling2_safetensors(model_dir).empty()) {
        res.reason = "model-00001-of-00001.safetensors not found";
        return res;
    }

    res.has_mtp = fs::exists(model_dir + "/mtp.safetensors") && cfg.contains("mtp_config");
    res.ok = true;
    res.reason = "Inkling-2-Mini (24L->48V Looped MoE, NVFP4 L0-19 + MXFP8 L20-23)";
    return res;
}

void load_inkling2_weights(const std::string& model_dir, Inkling2Weights& out, cudaStream_t stream) {
    auto probe = probe_inkling2_checkpoint(model_dir);
    if (!probe.ok) {
        throw std::runtime_error("Inkling-2-Mini qualification failed: " + probe.reason);
    }
    std::string st_path = resolve_inkling2_safetensors(model_dir);
    SafetensorsFile st;
    st.open(st_path);

    // Pre-size GPU arena cleanly (~18.8 GB total for Inkling-2-Mini LLM weights).
    constexpr size_t ARENA_BYTES = 19500ULL * 1024 * 1024;
    out.arena.init(ARENA_BYTES);

    // Pinned host staging buffer (64 MB) for fast async H2D copies from mmap
    constexpr size_t STAGE_BYTES = 64ULL * 1024 * 1024;
    uint8_t* h_stage = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_stage, STAGE_BYTES, cudaHostAllocDefault));

    auto upload_raw = [&](void* dst_dev, const uint8_t* src_host, size_t nbytes) {
        size_t off = 0;
        while (off < nbytes) {
            size_t chunk = std::min(STAGE_BYTES, nbytes - off);
            std::memcpy(h_stage, src_host + off, chunk);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst_dev) + off, h_stage, chunk,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            off += chunk;
        }
    };

    auto upload_tensor = [&](const std::string& name, DType expected_dt, size_t expected_bytes) -> void* {
        const auto& info = st.info(name);
        if (info.dtype != expected_dt) {
            cudaFreeHost(h_stage);
            throw std::runtime_error("Inkling2 dtype mismatch for " + name);
        }
        if (expected_bytes != 0 && info.nbytes() != expected_bytes) {
            cudaFreeHost(h_stage);
            throw std::runtime_error("Inkling2 size mismatch for " + name + ": got " +
                                     std::to_string(info.nbytes()) + " expected " + std::to_string(expected_bytes));
        }
        void* dev = out.arena.alloc(info.nbytes(), 256);
        upload_raw(dev, st.data_ptr(name), info.nbytes());
        return dev;
    };

    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int E = Inkling2Config::NUM_EXPERTS;
    constexpr int I = Inkling2Config::MOE_INTER;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

    // 1) Embeddings & norms & unembed (crop unembed to UNPADDED_VOCAB_SIZE = 200058 rows)
    out.embed_weight = static_cast<__nv_bfloat16*>(
        upload_tensor("model.llm.embed.weight", DType::BF16, (size_t)Inkling2Config::VOCAB_SIZE * H * 2));
    out.embed_norm = static_cast<__nv_bfloat16*>(
        upload_tensor("model.llm.embed_norm.weight", DType::BF16, (size_t)H * 2));
    out.final_norm = static_cast<__nv_bfloat16*>(
        upload_tensor("model.llm.norm.weight", DType::BF16, (size_t)H * 2));

    {
        const std::string uname = "model.llm.unembed.weight";
        const auto& uinfo = st.info(uname);
        if (uinfo.dtype != DType::BF16) {
            cudaFreeHost(h_stage);
            throw std::runtime_error("Inkling2 unembed dtype must be BF16");
        }
        size_t unpadded_bytes = (size_t)Inkling2Config::UNPADDED_VOCAB_SIZE * H * 2;
        out.unembed_weight = out.arena.alloc_typed<__nv_bfloat16>((size_t)Inkling2Config::UNPADDED_VOCAB_SIZE * H);
        upload_raw(out.unembed_weight, st.data_ptr(uname), unpadded_bytes);
    }

    // 2) Pre-scaled AttnRes queries (FP32 * 2304^-0.5)
    auto upload_scaled_f32 = [&](const std::string& name, size_t expected_elems) -> float* {
        const auto& info = st.info(name);
        if (info.dtype != DType::FP32 || (size_t)info.numel() != expected_elems) {
            cudaFreeHost(h_stage);
            throw std::runtime_error("Inkling2 query mismatch for " + name);
        }
        std::vector<float> tmp(expected_elems);
        const float* src = reinterpret_cast<const float*>(st.data_ptr(name));
        for (size_t i = 0; i < expected_elems; ++i) tmp[i] = src[i] * inv_sqrt_h;
        float* dev = out.arena.alloc_typed<float>(expected_elems);
        upload_raw(dev, reinterpret_cast<const uint8_t*>(tmp.data()), expected_elems * sizeof(float));
        return dev;
    };

    for (int l = 1; l < Inkling2Config::NUM_LAYERS; ++l) {
        size_t elems = Inkling2Config::is_local_layer(l) ? (size_t)H : (size_t)(3 * H);
        out.attn_res_attn_q[l - 1] = upload_scaled_f32(
            "model.llm.attn_res.attn_queries." + std::to_string(l - 1), elems);
    }
    for (int l = 0; l < Inkling2Config::NUM_LAYERS; ++l) {
        out.attn_res_mlp_q[l] = upload_scaled_f32(
            "model.llm.attn_res.mlp_queries." + std::to_string(l), (size_t)H);
    }
    out.attn_res_output_q = upload_scaled_f32("model.llm.attn_res.output_query", (size_t)H);

    // 3) Cross-pass loop queries: [12, 4 ("attn", "k", "v", "mlp"), 2304] FP32 * 2304^-0.5
    {
        const float* cp_q = reinterpret_cast<const float*>(st.data_ptr("model.llm.middle_cycle_cross_pass_queries"));
        const float* cp_kv = reinterpret_cast<const float*>(st.data_ptr("model.llm.middle_cycle_cross_pass_kv_queries"));
        std::vector<float> stacked((size_t)Inkling2Config::CORE_LEN * 4 * H);
        for (int ci = 0; ci < Inkling2Config::CORE_LEN; ++ci) {
            const float* srcs[4] = {
                cp_q + (size_t)(2 * ci) * H,       // attn (Q)
                cp_kv + (size_t)(2 * ci) * H,      // k
                cp_kv + (size_t)(2 * ci + 1) * H,  // v
                cp_q + (size_t)(2 * ci + 1) * H,   // mlp
            };
            for (int m = 0; m < 4; ++m) {
                float* dst = stacked.data() + ((size_t)ci * 4 + m) * H;
                for (int d = 0; d < H; ++d) dst[d] = srcs[m][d] * inv_sqrt_h;
            }
        }
        out.loop_queries = out.arena.alloc_typed<float>(stacked.size());
        upload_raw(out.loop_queries, reinterpret_cast<const uint8_t*>(stacked.data()),
                   stacked.size() * sizeof(float));
    }

    // 4) Per-layer weights (0..23)
    const char* ctrl_names[4] = {"attn", "k", "v", "mlp"};
    for (int l = 0; l < Inkling2Config::NUM_LAYERS; ++l) {
        auto& lw = out.layers[l];
        lw.is_local = Inkling2Config::is_local_layer(l);
        lw.is_core = Inkling2Config::is_core_layer(l);
        lw.is_nvfp4 = Inkling2Config::is_nvfp4_layer(l);
        std::string p = "model.llm.layers." + std::to_string(l) + ".";

        // Norms
        if (lw.is_local) {
            lw.attn_norm = static_cast<__nv_bfloat16*>(upload_tensor(p + "attn_norm.weight", DType::BF16, (size_t)H * 2));
        } else {
            lw.q_input_norm = static_cast<__nv_bfloat16*>(upload_tensor(p + "q_input_norm.weight", DType::BF16, (size_t)H * 2));
            lw.k_input_norm = static_cast<__nv_bfloat16*>(upload_tensor(p + "k_input_norm.weight", DType::BF16, (size_t)H * 2));
            lw.v_input_norm = static_cast<__nv_bfloat16*>(upload_tensor(p + "v_input_norm.weight", DType::BF16, (size_t)H * 2));
        }
        lw.mlp_norm = static_cast<__nv_bfloat16*>(upload_tensor(p + "mlp_norm.weight", DType::BF16, (size_t)H * 2));

        // Pack Q(3072), R(384), Gate(3072), Sink(24), [8 pad], K(1024), V(1024) -> [8608, 2304] BF16
        lw.w_qkv_packed = out.arena.alloc_typed<__nv_bfloat16>((size_t)Inkling2Config::QKV_PACKED_DIM * H);
        CUDA_CHECK(cudaMemsetAsync(lw.w_qkv_packed + (size_t)(Inkling2Config::OFF_SINK + 24) * H,
                                   0, (size_t)8 * H * 2, stream));
        auto copy_slice = [&](const std::string& tname, int row_off, int rows) {
            const auto& info = st.info(tname);
            size_t nb = (size_t)rows * H * 2;
            if (info.dtype != DType::BF16 || info.nbytes() != nb) {
                cudaFreeHost(h_stage);
                throw std::runtime_error("Inkling2 projection mismatch for " + tname);
            }
            upload_raw(lw.w_qkv_packed + (size_t)row_off * H, st.data_ptr(tname), nb);
        };
        copy_slice(p + "attn.wq_du.weight", Inkling2Config::OFF_Q, Inkling2Config::Q_DIM);
        copy_slice(p + "attn.wr_du.weight", Inkling2Config::OFF_R, Inkling2Config::R_DIM);
        copy_slice(p + "attn.gate_attn.weight", Inkling2Config::OFF_GATE, Inkling2Config::Q_DIM);
        copy_slice(p + "attn.attn_sink_proj.weight", Inkling2Config::OFF_SINK, Inkling2Config::NUM_Q_HEADS);
        copy_slice(p + "attn.wk_dv.weight", Inkling2Config::OFF_K, Inkling2Config::KV_DIM);
        copy_slice(p + "attn.wv_dv.weight", Inkling2Config::OFF_V, Inkling2Config::KV_DIM);

        lw.w_o = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "attn.wo_ud.weight", DType::BF16, (size_t)H * Inkling2Config::Q_DIM * 2));

        // L2 clip scales + rel proj
        lw.q_l2_scale = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "attn.q_l2_clip.scale", DType::BF16, (size_t)Inkling2Config::Q_DIM * 2));
        lw.rel_l2_scale = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "attn.rel_l2_clip.scale", DType::BF16, (size_t)Inkling2Config::R_DIM * 2));
        lw.rel_proj = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "attn.rel_logits_proj.proj", DType::BF16,
                          (size_t)Inkling2Config::D_REL * Inkling2Config::REL_EXTENT * 2));

        // Sconv weights
        if (lw.is_local) {
            lw.k_sconv_w = static_cast<__nv_bfloat16*>(
                upload_tensor(p + "attn.k_sconv.weight", DType::BF16, (size_t)Inkling2Config::KV_DIM * 4 * 2));
            lw.v_sconv_w = static_cast<__nv_bfloat16*>(
                upload_tensor(p + "attn.v_sconv.weight", DType::BF16, (size_t)Inkling2Config::KV_DIM * 4 * 2));
        } else {
            lw.k_sconv_static_w = static_cast<__nv_bfloat16*>(
                upload_tensor(p + "attn.k_sconv.static_w", DType::BF16, (size_t)4 * Inkling2Config::KV_DIM * 2));
            lw.k_sconv_wproj = static_cast<__nv_bfloat16*>(
                upload_tensor(p + "attn.k_sconv.weight_proj", DType::BF16,
                              (size_t)Inkling2Config::NUM_KV_HEADS * 4 * H * 2));
            lw.v_sconv_static_w = static_cast<__nv_bfloat16*>(
                upload_tensor(p + "attn.v_sconv.static_w", DType::BF16, (size_t)4 * Inkling2Config::KV_DIM * 2));
            lw.v_sconv_wproj = static_cast<__nv_bfloat16*>(
                upload_tensor(p + "attn.v_sconv.weight_proj", DType::BF16,
                              (size_t)Inkling2Config::NUM_KV_HEADS * 4 * H * 2));
        }
        lw.attn_sconv_w = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "attn_sconv.weight", DType::BF16, (size_t)H * 4 * 2));
        lw.mlp_sconv_w = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "mlp_sconv.weight", DType::BF16, (size_t)H * 4 * 2));

        // Looped core controllers
        if (lw.is_core) {
            constexpr int R = Inkling2Config::GATE_RANK;
            lw.ctrl_down = out.arena.alloc_typed<__nv_bfloat16>((size_t)4 * R * (2 * H));
            lw.ctrl_gain = out.arena.alloc_typed<__nv_bfloat16>((size_t)4 * H * R);
            lw.ctrl_forget = out.arena.alloc_typed<__nv_bfloat16>((size_t)4 * H * R);
            for (int m = 0; m < 4; ++m) {
                std::string cp = p + "controllers." + ctrl_names[m] + ".";
                upload_raw(lw.ctrl_down + (size_t)m * R * (2 * H),
                           st.data_ptr(cp + "down_weight"), (size_t)R * (2 * H) * 2);
                upload_raw(lw.ctrl_gain + (size_t)m * H * R,
                           st.data_ptr(cp + "gain_weight"), (size_t)H * R * 2);
                upload_raw(lw.ctrl_forget + (size_t)m * H * R,
                           st.data_ptr(cp + "forget_weight"), (size_t)H * R * 2);
            }
        }

        // MoE router
        lw.gate_weight = static_cast<__nv_bfloat16*>(
            upload_tensor(p + "mlp.gate.weight", DType::BF16, (size_t)E * H * 2));
        lw.gate_bias = static_cast<float*>(
            upload_tensor(p + "mlp.gate.bias", DType::FP32, (size_t)E * sizeof(float)));

        // MoE experts
        std::string ep = p + "mlp.experts.";
        if (lw.is_nvfp4) {
            lw.w13_nvfp4 = static_cast<uint8_t*>(
                upload_tensor(ep + "w13_weight", DType::U8, (size_t)E * (2 * I) * (H / 2)));
            lw.w13_nvfp4_scale = static_cast<__nv_fp8_e4m3*>(
                upload_tensor(ep + "w13_weight_scale", DType::F8_E4M3, (size_t)E * (2 * I) * (H / 16)));
            lw.w2_nvfp4 = static_cast<uint8_t*>(
                upload_tensor(ep + "w2_weight", DType::U8, (size_t)E * H * (I / 2)));
            lw.w2_nvfp4_scale = static_cast<__nv_fp8_e4m3*>(
                upload_tensor(ep + "w2_weight_scale", DType::F8_E4M3, (size_t)E * H * (I / 16)));

            auto upload_outer = [&](const std::string& amax_name, const std::string& denom_name, float* host_dst) -> float* {
                const float* amax = reinterpret_cast<const float*>(st.data_ptr(amax_name));
                float denom = *reinterpret_cast<const float*>(st.data_ptr(denom_name));
                for (int e = 0; e < E; ++e) host_dst[e] = amax[e] / denom;
                float* dev = out.arena.alloc_typed<float>(E);
                upload_raw(dev, reinterpret_cast<const uint8_t*>(host_dst), (size_t)E * sizeof(float));
                return dev;
            };
            lw.w13_nvfp4_outer = upload_outer(ep + "w13_weight_amax", ep + "w13_weight_outer_scale_denominator", lw.h_w13_nvfp4_outer);
            lw.w2_nvfp4_outer = upload_outer(ep + "w2_weight_amax", ep + "w2_weight_outer_scale_denominator", lw.h_w2_nvfp4_outer);
        } else {
            lw.w13_mxfp8 = static_cast<__nv_fp8_e4m3*>(
                upload_tensor(ep + "w13_weight", DType::F8_E4M3, (size_t)E * (2 * I) * H));
            lw.w13_mxfp8_scale = static_cast<uint8_t*>(
                upload_tensor(ep + "w13_weight_scale", DType::U8, (size_t)E * (2 * I) * (H / 32)));
            lw.w2_mxfp8 = static_cast<__nv_fp8_e4m3*>(
                upload_tensor(ep + "w2_weight", DType::F8_E4M3, (size_t)E * H * I));
            lw.w2_mxfp8_scale = static_cast<uint8_t*>(
                upload_tensor(ep + "w2_weight_scale", DType::U8, (size_t)E * H * (I / 32)));
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFreeHost(h_stage));
    fprintf(stderr, "[inkling2_loader] Loaded Inkling-2-Mini (24L->48V NVFP4+MXFP8): %.2f GB VRAM\n",
            (double)out.arena.used() / (1024.0 * 1024.0 * 1024.0));
}

} // namespace amperegen
