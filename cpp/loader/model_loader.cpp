#include "loader/model_loader.hpp"
#include "kernels/fitq_kernels.cuh"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "loader/fitq.hpp"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"
#include "weights/staging_uploader.hpp"
#include "weights/weight_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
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

struct DraftNvfp4SourceSpec {
    std::string base;
    size_t rows;
};

MuseGlimmerNvfp4Fused pack_draft_nvfp4_fused(
    const SafetensorsFile& sf,
    const std::vector<DraftNvfp4SourceSpec>& sources,
    size_t N, size_t K,
    GpuArena& arena,
    StagingUploader& up,
    uint8_t* raw_u8,
    uint8_t* raw_scale,
    int32_t* d_flag,
    cudaStream_t stream
) {
    MuseGlimmerNvfp4Fused m;
    m.N = N;
    m.K = K;
    m.u8 = arena.alloc_typed<uint8_t>(N * K / 2);
    m.scale = arena.alloc_typed<uint8_t>(N * K / 16);
    m.tile_s2 = arena.alloc_typed<float>(N / 16);

    const size_t KT = K / 64;
    const bool use_m16n8k64 = blackwell_fp4_enabled();
    m.m16n8k64_layout = use_m16n8k64;
    std::vector<float> h_ts2(N / 16, 0.0f);
    size_t tile_begin = 0;
    size_t row_begin = 0;

    for (const auto& s : sources) {
        const std::string wn = s.base + ".weight";
        const std::string sn = s.base + ".weight_scale";
        const std::string gn = s.base + ".weight_scale_2";
        const auto& wi = sf.info(wn);
        const auto& si = sf.info(sn);
        const auto& gi = sf.info(gn);
        if (wi.dtype != DType::U8 || wi.nbytes() != s.rows * (K / 2)) {
            throw std::runtime_error("Draft NVFP4 weight shape/dtype mismatch for " + wn);
        }
        if (si.dtype != DType::F8_E4M3 || si.nbytes() != s.rows * (K / 16)) {
            throw std::runtime_error("Draft NVFP4 scale shape/dtype mismatch for " + sn);
        }
        if (gi.dtype != DType::FP32 || gi.numel() != 1) {
            throw std::runtime_error("Draft NVFP4 scale2 mismatch for " + gn);
        }
        float s2 = 0.0f;
        std::memcpy(&s2, sf.data_ptr(gn), sizeof(float));
        m.sources.push_back(MuseGlimmerNvfp4Fused::Source{row_begin, s.rows, s2});
        for (size_t t = 0; t < s.rows / 16; ++t) h_ts2[row_begin / 16 + t] = s2;

        // Upload raw U8 & E4M3 via pinned staging -> GPU warp-MMA pack into fused arena
        const size_t u8_bytes = s.rows * (K / 2);
        const size_t sc_bytes = s.rows * (K / 16);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(up.h_stage, sf.data_ptr(wn), u8_bytes);
        CUDA_CHECK(cudaMemcpyAsync(raw_u8, up.h_stage, u8_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(up.h_stage, sf.data_ptr(sn), sc_bytes);
        CUDA_CHECK(cudaMemcpyAsync(raw_scale, up.h_stage, sc_bytes, cudaMemcpyHostToDevice, stream));

        if (use_m16n8k64) {
            muse_pack_nvfp4_u8_m16n8k64_launch(raw_u8, m.u8 + tile_begin * 512, (int)s.rows, (int)K, stream);
        } else {
            qwen4_pack_nvfp4_u8_mma_launch(raw_u8, m.u8 + tile_begin * 512, (int)s.rows, (int)K, stream);
        }
        qwen4_pack_nvfp4_scale_mma_launch(raw_scale, m.scale + tile_begin * 64, (int)s.rows, (int)K, stream, d_flag);

        tile_begin += (s.rows / 16) * KT;
        row_begin += s.rows;
    }
    if (row_begin != N) {
        throw std::runtime_error("Draft NVFP4 pack: source rows do not sum to fused N");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(up.h_stage, h_ts2.data(), (N / 16) * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(m.tile_s2, up.h_stage, (N / 16) * sizeof(float), cudaMemcpyHostToDevice, stream));
    return m;
}

MuseGlimmerNvfp4Fused slice_nvfp4_rows(
    const MuseGlimmerNvfp4Fused& src,
    size_t row_start,
    size_t row_count
) {
    MuseGlimmerNvfp4Fused out;
    out.N = row_count;
    out.K = src.K;
    out.m16n8k64_layout = src.m16n8k64_layout;
    const size_t KT = src.K / 64;
    const size_t tile_off = (row_start / 16) * KT;
    out.u8 = src.u8 + tile_off * 512;
    out.scale = src.scale + tile_off * 64;
    out.tile_s2 = src.tile_s2 + (row_start / 16);
    for (const auto& s : src.sources) {
        if (s.row_begin >= row_start && s.row_begin + s.rows <= row_start + row_count) {
            out.sources.push_back(MuseGlimmerNvfp4Fused::Source{s.row_begin - row_start, s.rows, s.scale2});
        }
    }
    return out;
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

    // FITQ 2.0 standalone drafter path (plain8 / fq4 / fq5 / fq6 -> unpack+unrotate to BF16/FP8 on GPU)
    std::string fitq_path = find_fitq_checkpoint(draft_dir);
    if (!fitq_path.empty()) {
        FitqFile ff;
        ff.open(fitq_path, /*verify_sha256=*/false);
        const WeightBackend* fp8_backend = nullptr;
        if (quantize_to_fp8) {
            fp8_backend = WeightRegistry::find("qwen_fp8");
            if (!fp8_backend) quantize_to_fp8 = false;
        }
        dst.use_fp8 = quantize_to_fp8;
        dst.use_nvfp4 = false;
        dst.nvfp4_all_normal_scales = false;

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

        size_t bf16_fixed = (2 * H + 2 * V * R + R * H) * 2 +
                            L * ((2 * H + 2 * (size_t)spec.head_dim) + (2 * 4 * H) + (2 * CP * H)) * 2;
        size_t linear_elems = H * FC + L * (QKV * H + (quantize_to_fp8 ? (2 * KV * H) : 0) + H * Q + 2 * I * H + H * I);
        size_t linear_bytes = quantize_to_fp8 ? (linear_elems + linear_elems / 6) : (linear_elems * 2);
        dst.arena.init(bf16_fixed + linear_bytes + 128ULL * 1024 * 1024);

        size_t max_mat = std::max({H * FC, 2 * I * H, QKV * H, V * R});
        GpuArena tmp_raw;
        tmp_raw.init(std::max<size_t>(max_mat * 2 + 16ULL * 1024 * 1024, 64ULL * 1024 * 1024));
        float* d_tmp_f32 = nullptr;
        __nv_bfloat16* d_tmp_bf16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp_f32, max_mat * sizeof(float)));
        if (quantize_to_fp8) CUDA_CHECK(cudaMalloc(&d_tmp_bf16, max_mat * sizeof(__nv_bfloat16)));

        auto unpack_into = [&](const std::string& name, __nv_bfloat16* d_dst) {
            const auto& rec = ff.require_known(name);
            size_t numel = 1;
            for (int64_t d : rec.shape) numel *= (size_t)d;
            if (rec.kind == FitqKind::EXACT) {
                CUDA_CHECK(cudaMemcpyAsync(d_dst, ff.part_ptr(rec, "data"), numel * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return;
            }
            const int N = (int)rec.shape[0];
            const int K = (int)rec.shape[1];
            tmp_raw.reset();
            const char* dp = (rec.kind == FitqKind::PACKED) ? "streams" : "u8";
            size_t dnb = rec.part(dp).nbytes;
            void* d_data = tmp_raw.alloc(dnb, 256);
            CUDA_CHECK(cudaMemcpyAsync(d_data, ff.part_ptr(rec, dp), dnb, cudaMemcpyHostToDevice, stream));
            const float* sr32 = reinterpret_cast<const float*>(ff.part_ptr(rec, "s_row"));
            float mult = (rec.kind == FitqKind::PACKED) ? rec.unit : 1.0f;
            std::vector<float> sr_eff((size_t)N);
            for (int r = 0; r < N; ++r) sr_eff[(size_t)r] = mult * sr32[r];
            float* d_sr = tmp_raw.alloc_typed<float>((size_t)N);
            CUDA_CHECK(cudaMemcpyAsync(d_sr, sr_eff.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice, stream));
            const uint32_t* d_in_signs = nullptr;
            if (rec.rot_in > 1) {
                const auto& srec = ff.require_known(rec.sign_in);
                size_t nb = srec.part("bits").nbytes;
                uint32_t* p = tmp_raw.alloc_typed<uint32_t>(nb / 4);
                CUDA_CHECK(cudaMemcpyAsync(p, ff.part_ptr(srec, "bits"), nb, cudaMemcpyHostToDevice, stream));
                d_in_signs = p;
            }
            const uint32_t* d_out_signs = nullptr;
            if (rec.rot_out > 1) {
                size_t nb = rec.part("out_signs").nbytes;
                uint32_t* p = tmp_raw.alloc_typed<uint32_t>(nb / 4);
                CUDA_CHECK(cudaMemcpyAsync(p, ff.part_ptr(rec, "out_signs"), nb, cudaMemcpyHostToDevice, stream));
                d_out_signs = p;
            }
            FitqLinearWeight w;
            w.data = d_data; w.s_row_eff = d_sr; w.in_signs = d_in_signs; w.out_signs = d_out_signs;
            w.N = N; w.K = K; w.rot_in = (uint16_t)rec.rot_in; w.rot_out = (uint16_t)rec.rot_out;
            w.a8_block_size = (uint16_t)ff.a8_block_size();
            w.code_id = (rec.kind == FitqKind::PACKED) ? (uint8_t)rec.code : (uint8_t)FitqCode::PLAIN8;
            fitq_dequant_unrotate_to_bf16_launch(w, d_dst, d_tmp_f32, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };
        auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
            size_t ne = 1;
            for (int64_t d : ff.require_known(name).shape) ne *= (size_t)d;
            auto* d = dst.arena.alloc_typed<__nv_bfloat16>(ne);
            unpack_into(name, d);
            return d;
        };
        auto load_fused_bf16 = [&](const std::vector<std::string>& names) -> __nv_bfloat16* {
            size_t tot = 0;
            for (const auto& n : names) {
                size_t ne = 1; for (int64_t d : ff.require_known(n).shape) ne *= (size_t)d;
                tot += ne;
            }
            auto* d = dst.arena.alloc_typed<__nv_bfloat16>(tot);
            size_t off = 0;
            for (const auto& n : names) {
                size_t ne = 1; for (int64_t d : ff.require_known(n).shape) ne *= (size_t)d;
                unpack_into(n, d + off);
                off += ne;
            }
            return d;
        };
        auto load_fused_fp8 = [&](const std::vector<std::string>& names, int rows, int cols, QuantLinearWeight& out_q) {
            size_t off = 0;
            for (const auto& n : names) {
                size_t ne = 1; for (int64_t d : ff.require_known(n).shape) ne *= (size_t)d;
                unpack_into(n, d_tmp_bf16 + off);
                off += ne;
            }
            fp8_backend->quantize_from_bf16_device(d_tmp_bf16, rows, cols, dst.arena, out_q, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };

        try {
            if (quantize_to_fp8) load_fused_fp8({"fc.weight"}, spec.hidden_size, spec.fc_in_dim(), dst.fc_fp8);
            else dst.fc_bf16 = load_bf16("fc.weight");
            dst.hidden_norm = load_bf16("hidden_norm.weight");
            dst.final_norm = load_bf16("norm.weight");
            dst.pred_codebook = load_bf16("candidate_selector.predecessor_codebook");
            dst.succ_codebook = load_bf16("candidate_selector.successor_codebook");
            dst.selector_hidden_proj = load_bf16("candidate_selector.hidden_projection.weight");
            for (int l = 0; l < spec.num_layers; ++l) {
                auto& lw = dst.layers[l];
                std::string p = "layers." + std::to_string(l) + ".";
                lw.input_layernorm = load_bf16(p + "input_layernorm.weight");
                lw.post_attention_layernorm = load_bf16(p + "post_attention_layernorm.weight");
                lw.q_norm = load_bf16(p + "self_attn.q_norm.weight");
                lw.k_norm = load_bf16(p + "self_attn.k_norm.weight");
                lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
                lw.attn_conv_proj = load_bf16(p + "attention_conv.kernel_projection.weight");
                lw.mlp_conv_base = load_bf16(p + "mlp_conv.base_kernel");
                lw.mlp_conv_proj = load_bf16(p + "mlp_conv.kernel_projection.weight");
                if (quantize_to_fp8) {
                    load_fused_fp8({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                                   spec.qkv_dim(), spec.hidden_size, lw.qkv_fp8);
                    load_fused_fp8({p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                                   spec.kv_dim() * 2, spec.hidden_size, lw.kv_only_fp8);
                    load_fused_fp8({p + "self_attn.o_proj.weight"}, spec.hidden_size, spec.q_dim(), lw.o_fp8);
                    load_fused_fp8({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
                                   spec.intermediate_size * 2, spec.hidden_size, lw.gate_up_fp8);
                    load_fused_fp8({p + "mlp.down_proj.weight"}, spec.hidden_size, spec.intermediate_size, lw.down_fp8);
                } else {
                    lw.qkv_bf16 = load_fused_bf16({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
                    lw.kv_only_bf16 = lw.qkv_bf16 + (size_t)spec.q_dim() * spec.hidden_size;
                    lw.o_bf16 = load_bf16(p + "self_attn.o_proj.weight");
                    lw.gate_up_bf16 = load_fused_bf16({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
                    lw.down_bf16 = load_bf16(p + "mlp.down_proj.weight");
                }
            }
        } catch (...) {
            if (d_tmp_bf16) cudaFree(d_tmp_bf16);
            cudaFree(d_tmp_f32);
            tmp_raw.release();
            throw;
        }
        if (d_tmp_bf16) cudaFree(d_tmp_bf16);
        cudaFree(d_tmp_f32);
        tmp_raw.release();
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[loader] DFlash2 FITQ2 draft loaded (%s, H=%d, %dL, %dQ/%dKV, b=%d) in %.2f s (%.2f GB VRAM)\n",
                quantize_to_fp8 ? "FITQ2->FP8" : "FITQ2->BF16", spec.hidden_size, spec.num_layers,
                spec.num_q_heads, spec.num_kv_heads, spec.block_size, elapsed, dst.arena.used() / 1e9);
        return;
    }

    SafetensorsFile sf;
    sf.open(draft_dir + "/model.safetensors");
    const bool is_nvfp4 = sf.has("fc.weight_scale") && sf.has("fc.weight_scale_2");

    const WeightBackend* fp8_backend = nullptr;
    if (is_nvfp4) {
        quantize_to_fp8 = false;
    } else if (quantize_to_fp8) {
        fp8_backend = WeightRegistry::find("qwen_fp8");
        if (!fp8_backend) {
            fprintf(stderr, "[loader] Note: qwen_fp8 plugin not compiled in; loading DFlash2 draft in BF16.\n");
            quantize_to_fp8 = false;
        }
    }

    dst.use_fp8 = quantize_to_fp8;
    dst.use_nvfp4 = is_nvfp4;
    dst.nvfp4_all_normal_scales = false;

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
    size_t linear_bytes = is_nvfp4
        ? (linear_elems / 2 + linear_elems / 16 + 16ULL * 1024 * 1024)
        : (quantize_to_fp8 ? (linear_elems + linear_elems / 6) : (linear_elems * 2));
    size_t arena_bytes = bf16_fixed + linear_bytes + 128ULL * 1024 * 1024;
    dst.arena.init(arena_bytes);

    size_t max_linear_stage = is_nvfp4
        ? std::max({H * FC / 2, I * H / 2, V * R * 2, Q * H / 2})
        : std::max({H * FC * 2, 2 * I * H * 2, QKV * H * 2, V * R * 2});
    StagingUploader up;
    up.init(std::max<size_t>(max_linear_stage + 32ULL * 1024 * 1024, 96ULL * 1024 * 1024));

    uint8_t* raw_u8 = nullptr;
    uint8_t* raw_scale = nullptr;
    int32_t* d_flag = nullptr;

    try {
        if (is_nvfp4) {
            size_t max_u8 = std::max({H * FC / 2, I * H / 2, H * I / 2, Q * H / 2});
            size_t max_sc = std::max({H * FC / 16, I * H / 16, H * I / 16, Q * H / 16});
            CUDA_CHECK(cudaMalloc(&raw_u8, max_u8));
            CUDA_CHECK(cudaMalloc(&raw_scale, max_sc));
            CUDA_CHECK(cudaMalloc(&d_flag, sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int32_t)));

            dst.fc_nvfp4 = pack_draft_nvfp4_fused(
                sf, {{"fc", H}}, H, FC, dst.arena, up, raw_u8, raw_scale, d_flag, stream);
        } else if (quantize_to_fp8) {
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

            if (is_nvfp4) {
                lw.qkv_nvfp4 = pack_draft_nvfp4_fused(
                    sf,
                    {{p + "self_attn.q_proj", Q}, {p + "self_attn.k_proj", KV}, {p + "self_attn.v_proj", KV}},
                    QKV, H, dst.arena, up, raw_u8, raw_scale, d_flag, stream);
                lw.kv_only_nvfp4 = slice_nvfp4_rows(lw.qkv_nvfp4, Q, 2 * KV);
                lw.o_nvfp4 = pack_draft_nvfp4_fused(
                    sf, {{p + "self_attn.o_proj", H}},
                    H, Q, dst.arena, up, raw_u8, raw_scale, d_flag, stream);
                lw.gate_up_nvfp4 = pack_draft_nvfp4_fused(
                    sf,
                    {{p + "mlp.gate_proj", I}, {p + "mlp.up_proj", I}},
                    2 * I, H, dst.arena, up, raw_u8, raw_scale, d_flag, stream);
                lw.down_nvfp4 = pack_draft_nvfp4_fused(
                    sf, {{p + "mlp.down_proj", H}},
                    H, I, dst.arena, up, raw_u8, raw_scale, d_flag, stream);
            } else if (quantize_to_fp8) {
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

        if (is_nvfp4) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t flag = 1;
            CUDA_CHECK(cudaMemcpy(&flag, d_flag, sizeof(int32_t), cudaMemcpyDeviceToHost));
            dst.nvfp4_all_normal_scales = (flag == 0);
        }
    } catch (...) {
        if (raw_u8) cudaFree(raw_u8);
        if (raw_scale) cudaFree(raw_scale);
        if (d_flag) cudaFree(d_flag);
        up.destroy();
        throw;
    }

    if (raw_u8) cudaFree(raw_u8);
    if (raw_scale) cudaFree(raw_scale);
    if (d_flag) cudaFree(d_flag);
    up.destroy();
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* fmt_str = is_nvfp4 ? "NVFP4" : (quantize_to_fp8 ? "FP8" : "BF16");
    fprintf(stderr, "[loader] DFlash2 draft loaded (%s, H=%d, %dL, %dQ/%dKV, b=%d, causal=%d, mask=%d) in %.2f s (%.2f GB VRAM)\n",
            fmt_str, spec.hidden_size, spec.num_layers,
            spec.num_q_heads, spec.num_kv_heads, spec.block_size, spec.is_causal ? 1 : 0,
            spec.mask_token_id, elapsed, dst.arena.used() / 1e9);
}

} // namespace amperegen
