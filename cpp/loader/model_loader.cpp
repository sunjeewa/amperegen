#include "loader/model_loader.hpp"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"
#include "weights/staging_uploader.hpp"
#include "weights/weight_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace amperegen {

namespace {

void load_fused_bf16_as_fp8(
    const WeightBackend* fp8_backend,
    StagingUploader& up,
    const SafetensorsFile& sf,
    const std::vector<std::string>& names,
    int total_N, int K,
    GpuArena& arena,
    QuantLinearWeight& out,
    cudaStream_t stream
) {
    size_t bf16_bytes = (size_t)total_N * K * 2;
    up.stage_concat_to_device(sf, names, bf16_bytes, "draft BF16->FP8", stream);
    if (!fp8_backend->quantize_from_bf16_device(
            reinterpret_cast<const __nv_bfloat16*>(up.d_stage),
            total_N, K, arena, out, stream)) {
        throw std::runtime_error("qwen_fp8 plugin failed to quantize draft BF16 tensor");
    }
}

} // namespace

void load_single_target_layer(
    const std::string& model_dir,
    int layer_idx,
    TargetWeights& dst,
    cudaStream_t stream,
    const std::string& weight_backend
) {
    const WeightBackend* backend = WeightRegistry::resolve(model_dir, weight_backend);
    fprintf(stderr, "[loader] Weight plugin: %s (%s)\n", backend->id(), backend->description());
    backend->load_single_layer(model_dir, layer_idx, dst, stream);
}

void load_target_weights(
    const std::string& model_dir,
    TargetWeights& dst,
    bool build_fp8_lm_head,
    cudaStream_t stream,
    const std::string& weight_backend
) {
    const WeightBackend* backend = WeightRegistry::resolve(model_dir, weight_backend);
    fprintf(stderr, "[loader] Weight plugin: %s (%s)\n", backend->id(), backend->description());
    backend->load_target(model_dir, dst, build_fp8_lm_head, stream);
}

DFlash2Spec parse_dflash2_spec(const std::string& draft_dir) {
    DFlash2Spec spec = DFlash2Spec::qwen35();
    std::ifstream f(draft_dir + "/config.json");
    if (!f.good()) {
        return spec;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    Json cfg = Json::parse(ss.str());
    if (!cfg.is_object()) {
        throw std::runtime_error("DFlash2 config.json is not a JSON object: " + draft_dir);
    }

    auto read_int = [&](const Json& obj, const char* key, int& dst) {
        if (obj.contains(key) && obj.at(key).is_number()) dst = (int)obj.at(key).as_int(dst);
    };
    auto read_float = [&](const Json& obj, const char* key, float& dst) {
        if (obj.contains(key) && obj.at(key).is_number()) dst = (float)obj.at(key).as_double(dst);
    };

    read_int(cfg, "num_hidden_layers", spec.num_layers);
    read_int(cfg, "hidden_size", spec.hidden_size);
    read_int(cfg, "intermediate_size", spec.intermediate_size);
    read_int(cfg, "num_attention_heads", spec.num_q_heads);
    read_int(cfg, "num_key_value_heads", spec.num_kv_heads);
    read_int(cfg, "head_dim", spec.head_dim);
    read_int(cfg, "sliding_window", spec.sliding_window);
    read_int(cfg, "vocab_size", spec.vocab_size);
    read_int(cfg, "block_size", spec.block_size);
    read_float(cfg, "rms_norm_eps", spec.rms_eps);
    read_float(cfg, "rope_theta", spec.rope_theta);
    if (cfg.contains("rope_parameters") && cfg.at("rope_parameters").is_object()) {
        read_float(cfg.at("rope_parameters"), "rope_theta", spec.rope_theta);
    }
    if (cfg.contains("is_causal") && cfg.at("is_causal").is_bool()) {
        spec.is_causal = cfg.at("is_causal").as_bool(false);
    }
    if (cfg.contains("use_gemma_norm") && cfg.at("use_gemma_norm").is_bool() &&
        cfg.at("use_gemma_norm").as_bool(false)) {
        throw std::runtime_error("Unsupported DFlash2 config: use_gemma_norm=true");
    }

    if (cfg.contains("dflash_config") && cfg.at("dflash_config").is_object()) {
        const Json& dc = cfg.at("dflash_config");
        read_int(dc, "block_size", spec.block_size);
        read_int(dc, "mask_token_id", spec.mask_token_id);
        read_int(dc, "selector_rank", spec.selector_rank);
        read_int(dc, "selector_top_k", spec.selector_top_k);
        read_int(dc, "conv_group_size", spec.conv_group_size);
        read_int(dc, "conv_kernel_size", spec.conv_taps);
        if (dc.contains("target_layer_ids") && dc.at("target_layer_ids").is_array()) {
            const auto& arr = dc.at("target_layer_ids").as_array();
            if (arr.empty() || (int)arr.size() > DFlash2Spec::MAX_CAPTURE_LAYERS) {
                throw std::runtime_error("Unsupported DFlash2 target_layer_ids count");
            }
            spec.num_capture_layers = (int)arr.size();
            for (int i = 0; i < spec.num_capture_layers; ++i) {
                spec.target_layer_ids[i] = (int)arr[i].as_int(0);
            }
        }
    }

    if (spec.num_layers <= 0 || spec.num_layers > DFlash2Spec::MAX_LAYERS) {
        throw std::runtime_error("Unsupported DFlash2 num_hidden_layers=" + std::to_string(spec.num_layers));
    }
    if (spec.head_dim != 128 || spec.sliding_window != DFlash2Config::SLIDING_WINDOW ||
        spec.selector_rank != DFlash2Config::SELECTOR_RANK ||
        spec.selector_top_k != DFlash2Config::SELECTOR_TOP_K ||
        spec.conv_group_size != DFlash2Config::CONV_GROUP_SIZE ||
        spec.conv_taps != DFlash2Config::CONV_TAPS ||
        (spec.hidden_size % spec.conv_group_size) != 0) {
        throw std::runtime_error("Unsupported DFlash2 kernel dimensions in " + draft_dir + "/config.json");
    }
    if (!((spec.num_q_heads == 32 && spec.num_kv_heads == 8) ||
          (spec.num_q_heads == 16 && spec.num_kv_heads == 2))) {
        throw std::runtime_error("Unsupported DFlash2 attention heads (" +
            std::to_string(spec.num_q_heads) + "Q/" + std::to_string(spec.num_kv_heads) + "KV)");
    }
    return spec;
}

void load_draft_weights(
    const std::string& draft_dir,
    DraftWeights& dst,
    bool quantize_to_fp8,
    cudaStream_t stream
) {
    auto t0 = std::chrono::steady_clock::now();

    dst.spec = parse_dflash2_spec(draft_dir);
    const auto& spec = dst.spec;

    const WeightBackend* fp8_backend = nullptr;
    if (quantize_to_fp8) {
        fp8_backend = WeightRegistry::find("qwen_fp8");
        if (!fp8_backend) {
            fprintf(stderr, "[loader] Note: qwen_fp8 plugin not compiled in; loading DFlash2 draft in BF16.\n");
            quantize_to_fp8 = false;
        }
    }

    dst.use_fp8 = quantize_to_fp8;

    const size_t H = (size_t)spec.hidden_size;
    const size_t I = (size_t)spec.intermediate_size;
    const size_t Q = (size_t)spec.q_dim();
    const size_t KV = (size_t)spec.kv_dim();
    const size_t QKV = (size_t)spec.qkv_dim();
    const size_t FC = (size_t)spec.fc_in_dim();
    const size_t CP = (size_t)spec.conv_proj_out();
    const size_t V = (size_t)spec.vocab_size;
    const size_t R = (size_t)spec.selector_rank;
    const size_t L = (size_t)spec.num_layers;

    size_t bf16_fixed = 0;
    bf16_fixed += (2 * H + 2 * V * R + R * H) * 2;
    bf16_fixed += L * ((2 * H + 2 * (size_t)spec.head_dim) + (2 * 4 * H) + (2 * CP * H)) * 2;

    size_t linear_elems = H * FC + L * (QKV * H + (quantize_to_fp8 ? (2 * KV * H) : 0) + H * Q + 2 * I * H + H * I);
    size_t linear_bytes = quantize_to_fp8 ? (linear_elems + linear_elems / 6) : (linear_elems * 2);
    size_t arena_bytes = bf16_fixed + linear_bytes + 128ULL * 1024 * 1024;
    dst.arena.init(arena_bytes);

    size_t max_linear_bf16 = std::max({H * FC * 2, 2 * I * H * 2, QKV * H * 2, V * R * 2});
    StagingUploader up;
    up.init(std::max<size_t>(max_linear_bf16 + 32ULL * 1024 * 1024, 96ULL * 1024 * 1024));

    try {
        SafetensorsFile sf;
        sf.open(draft_dir + "/model.safetensors");

        if (quantize_to_fp8) {
            load_fused_bf16_as_fp8(
                fp8_backend, up, sf, {"fc.weight"},
                spec.hidden_size, spec.fc_in_dim(),
                dst.arena, dst.fc_fp8, stream);
        } else {
            dst.fc_bf16 = up.load_bf16(sf, "fc.weight", dst.arena, stream);
        }

        dst.hidden_norm = up.load_bf16(sf, "hidden_norm.weight", dst.arena, stream);
        dst.final_norm = up.load_bf16(sf, "norm.weight", dst.arena, stream);
        dst.pred_codebook = up.load_bf16(sf, "candidate_selector.predecessor_codebook", dst.arena, stream);
        dst.succ_codebook = up.load_bf16(sf, "candidate_selector.successor_codebook", dst.arena, stream);
        dst.selector_hidden_proj = up.load_bf16(sf, "candidate_selector.hidden_projection.weight", dst.arena, stream);

        for (int l = 0; l < spec.num_layers; ++l) {
            auto& lw = dst.layers[l];
            std::string p = "layers." + std::to_string(l) + ".";
            lw.input_layernorm = up.load_bf16(sf, p + "input_layernorm.weight", dst.arena, stream);
            lw.post_attention_layernorm = up.load_bf16(sf, p + "post_attention_layernorm.weight", dst.arena, stream);
            lw.q_norm = up.load_bf16(sf, p + "self_attn.q_norm.weight", dst.arena, stream);
            lw.k_norm = up.load_bf16(sf, p + "self_attn.k_norm.weight", dst.arena, stream);
            lw.attn_conv_base = up.load_bf16(sf, p + "attention_conv.base_kernel", dst.arena, stream);
            lw.attn_conv_proj = up.load_bf16(sf, p + "attention_conv.kernel_projection.weight", dst.arena, stream);
            lw.mlp_conv_base = up.load_bf16(sf, p + "mlp_conv.base_kernel", dst.arena, stream);
            lw.mlp_conv_proj = up.load_bf16(sf, p + "mlp_conv.kernel_projection.weight", dst.arena, stream);

            if (quantize_to_fp8) {
                load_fused_bf16_as_fp8(
                    fp8_backend, up, sf,
                    {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                    spec.qkv_dim(), spec.hidden_size,
                    dst.arena, lw.qkv_fp8, stream);
                load_fused_bf16_as_fp8(
                    fp8_backend, up, sf,
                    {p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                    spec.kv_dim() * 2, spec.hidden_size,
                    dst.arena, lw.kv_only_fp8, stream);
                load_fused_bf16_as_fp8(
                    fp8_backend, up, sf, {p + "self_attn.o_proj.weight"},
                    spec.hidden_size, spec.q_dim(),
                    dst.arena, lw.o_fp8, stream);
                load_fused_bf16_as_fp8(
                    fp8_backend, up, sf,
                    {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
                    spec.intermediate_size * 2, spec.hidden_size,
                    dst.arena, lw.gate_up_fp8, stream);
                load_fused_bf16_as_fp8(
                    fp8_backend, up, sf, {p + "mlp.down_proj.weight"},
                    spec.hidden_size, spec.intermediate_size,
                    dst.arena, lw.down_fp8, stream);
            } else {
                lw.qkv_bf16 = up.load_fused_bf16(
                    sf, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                    dst.arena, stream);
                lw.kv_only_bf16 = lw.qkv_bf16 + (size_t)spec.q_dim() * spec.hidden_size;
                lw.o_bf16 = up.load_bf16(sf, p + "self_attn.o_proj.weight", dst.arena, stream);
                lw.gate_up_bf16 = up.load_fused_bf16(
                    sf, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
                    dst.arena, stream);
                lw.down_bf16 = up.load_bf16(sf, p + "mlp.down_proj.weight", dst.arena, stream);
            }
        }
    } catch (...) {
        up.destroy();
        throw;
    }

    up.destroy();
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[loader] DFlash2 draft loaded (%s, H=%d, %dL, %dQ/%dKV, causal=%d, mask=%d) in %.2f s (%.2f GB VRAM)\n",
            quantize_to_fp8 ? "FP8" : "BF16", spec.hidden_size, spec.num_layers,
            spec.num_q_heads, spec.num_kv_heads, spec.is_causal ? 1 : 0,
            spec.mask_token_id, elapsed, dst.arena.used() / 1e9);
}

} // namespace amperegen
