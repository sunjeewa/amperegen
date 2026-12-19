#include "model/muse_glimmer_vision.hpp"
#include "kernels/muse_glimmer_vision.cuh"
#include "kernels/qwen4_vision.cuh"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace amperegen {

namespace {

inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

void muse_vis_gemm_bf16_tn(
    cublasHandle_t cublas,
    const __nv_bfloat16* A, // [M, K] row-major
    const __nv_bfloat16* B, // [N, K] row-major
    __nv_bfloat16* C,       // [M, N] row-major
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void run_muse_vis_linear(
    cublasHandle_t cublas,
    const MuseVisionLinear& lin,
    const __nv_bfloat16* A,
    __nv_bfloat16* C,
    int M,
    __nv_bfloat16* dequant_scratch,
    cudaStream_t stream
) {
    const __nv_bfloat16* W = lin.w_bf16;
    if (lin.kind == MuseVisionLinear::Kind::MXFP8) {
        launch_muse_vis_dequant_mxfp8_bf16(lin.w_u8, lin.w_scale, dequant_scratch, lin.N, lin.K, stream);
        W = dequant_scratch;
    } else if (lin.kind == MuseVisionLinear::Kind::NVFP4) {
        launch_muse_vis_dequant_nvfp4_bf16(lin.w_u8, lin.w_scale, lin.scale2, dequant_scratch, lin.N, lin.K, stream);
        W = dequant_scratch;
    }
    muse_vis_gemm_bf16_tn(cublas, A, W, C, M, lin.N, lin.K, stream);
}

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

const __nv_bfloat16* upload_bf16(
    const SafetensorsShards& shards,
    const std::string& name,
    GpuArena& arena,
    cudaStream_t stream
) {
    const TensorInfo& ti = shards.info(name);
    const uint8_t* src = shards.data_ptr(name);
    size_t numel = (size_t)ti.numel();
    __nv_bfloat16* dst = arena.alloc_typed<__nv_bfloat16>(numel);

    if (ti.dtype == DType::BF16) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, numel * 2, cudaMemcpyHostToDevice, stream));
    } else if (ti.dtype == DType::FP32) {
        std::vector<__nv_bfloat16> tmp(numel);
        const float* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(fp[i]);
        CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), numel * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (ti.dtype == DType::FP16) {
        std::vector<__nv_bfloat16> tmp(numel);
        const __half* hp = reinterpret_cast<const __half*>(src);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(__half2float(hp[i]));
        CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), numel * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Unsupported BF16 vision tensor dtype: " + name);
    }
    return dst;
}

const __nv_bfloat16* upload_fused3_bf16(
    const SafetensorsShards& shards,
    const std::string& n0,
    const std::string& n1,
    const std::string& n2,
    GpuArena& arena,
    cudaStream_t stream
) {
    size_t s0 = (size_t)shards.info(n0).numel();
    size_t s1 = (size_t)shards.info(n1).numel();
    size_t s2 = (size_t)shards.info(n2).numel();
    __nv_bfloat16* dst = arena.alloc_typed<__nv_bfloat16>(s0 + s1 + s2);
    const std::string names[3] = {n0, n1, n2};
    const size_t sizes[3] = {s0, s1, s2};
    size_t off = 0;
    for (int i = 0; i < 3; ++i) {
        const TensorInfo& ti = shards.info(names[i]);
        const uint8_t* src = shards.data_ptr(names[i]);
        if (ti.dtype == DType::BF16) {
            CUDA_CHECK(cudaMemcpyAsync(dst + off, src, sizes[i] * 2, cudaMemcpyHostToDevice, stream));
        } else if (ti.dtype == DType::FP32) {
            std::vector<__nv_bfloat16> tmp(sizes[i]);
            const float* fp = reinterpret_cast<const float*>(src);
            for (size_t k = 0; k < sizes[i]; ++k) tmp[k] = __float2bfloat16(fp[k]);
            CUDA_CHECK(cudaMemcpyAsync(dst + off, tmp.data(), sizes[i] * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            throw std::runtime_error("Unsupported dtype for fused vision bias/weight: " + names[i]);
        }
        off += sizes[i];
    }
    return dst;
}

MuseVisionLinear::Kind detect_linear_kind(const SafetensorsShards& shards, const std::string& prefix) {
    if (shards.has(prefix + ".weight_scale_inv")) return MuseVisionLinear::Kind::MXFP8;
    if (shards.has(prefix + ".weight_scale") && shards.has(prefix + ".weight_scale_2"))
        return MuseVisionLinear::Kind::NVFP4;
    return MuseVisionLinear::Kind::BF16;
}

size_t linear_arena_bytes(const SafetensorsShards& shards, const std::string& prefix, int N, int K) {
    auto kind = detect_linear_kind(shards, prefix);
    if (kind == MuseVisionLinear::Kind::MXFP8) {
        return align256((size_t)N * K) + align256((size_t)N * (K / 32));
    } else if (kind == MuseVisionLinear::Kind::NVFP4) {
        return align256((size_t)N * (K / 2)) + align256((size_t)N * (K / 16));
    }
    return align256((size_t)N * K * 2);
}

MuseVisionLinear upload_linear(
    const SafetensorsShards& shards,
    const std::string& prefix,
    int N, int K,
    GpuArena& arena,
    cudaStream_t stream
) {
    MuseVisionLinear lin;
    lin.N = N;
    lin.K = K;
    lin.kind = detect_linear_kind(shards, prefix);
    if (lin.kind == MuseVisionLinear::Kind::MXFP8) {
        uint8_t* dw = arena.alloc_typed<uint8_t>((size_t)N * K);
        uint8_t* ds = arena.alloc_typed<uint8_t>((size_t)N * (K / 32));
        CUDA_CHECK(cudaMemcpyAsync(dw, shards.data_ptr(prefix + ".weight"), (size_t)N * K, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ds, shards.data_ptr(prefix + ".weight_scale_inv"), (size_t)N * (K / 32), cudaMemcpyHostToDevice, stream));
        lin.w_u8 = dw;
        lin.w_scale = ds;
    } else if (lin.kind == MuseVisionLinear::Kind::NVFP4) {
        uint8_t* dw = arena.alloc_typed<uint8_t>((size_t)N * (K / 2));
        uint8_t* ds = arena.alloc_typed<uint8_t>((size_t)N * (K / 16));
        CUDA_CHECK(cudaMemcpyAsync(dw, shards.data_ptr(prefix + ".weight"), (size_t)N * (K / 2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ds, shards.data_ptr(prefix + ".weight_scale"), (size_t)N * (K / 16), cudaMemcpyHostToDevice, stream));
        const TensorInfo& s2_ti = shards.info(prefix + ".weight_scale_2");
        if (s2_ti.dtype == DType::FP32) {
            std::memcpy(&lin.scale2, shards.data_ptr(prefix + ".weight_scale_2"), sizeof(float));
        } else if (s2_ti.dtype == DType::BF16) {
            __nv_bfloat16 b2;
            std::memcpy(&b2, shards.data_ptr(prefix + ".weight_scale_2"), sizeof(__nv_bfloat16));
            lin.scale2 = __bfloat162float(b2);
        } else {
            throw std::runtime_error("Unsupported weight_scale_2 dtype: " + prefix);
        }
        lin.w_u8 = dw;
        lin.w_scale = ds;
    } else {
        lin.w_bf16 = upload_bf16(shards, prefix + ".weight", arena, stream);
    }
    return lin;
}

MuseVisionLinear upload_fused_qkv_linear(
    const SafetensorsShards& shards,
    const std::string& p_q,
    const std::string& p_k,
    const std::string& p_v,
    int H,
    GpuArena& arena,
    cudaStream_t stream
) {
    auto k0 = detect_linear_kind(shards, p_q);
    auto k1 = detect_linear_kind(shards, p_k);
    auto k2 = detect_linear_kind(shards, p_v);
    if (k0 != k1 || k0 != k2) {
        throw std::runtime_error("Mismatched quantization kinds across vision q/k/v projections: " + p_q);
    }
    MuseVisionLinear lin;
    lin.N = 3 * H;
    lin.K = H;
    lin.kind = k0;
    const std::string ps[3] = {p_q, p_k, p_v};
    if (k0 == MuseVisionLinear::Kind::MXFP8) {
        size_t w_each = (size_t)H * H;
        size_t s_each = (size_t)H * (H / 32);
        uint8_t* dw = arena.alloc_typed<uint8_t>(3 * w_each);
        uint8_t* ds = arena.alloc_typed<uint8_t>(3 * s_each);
        for (int i = 0; i < 3; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(dw + i * w_each, shards.data_ptr(ps[i] + ".weight"), w_each, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ds + i * s_each, shards.data_ptr(ps[i] + ".weight_scale_inv"), s_each, cudaMemcpyHostToDevice, stream));
        }
        lin.w_u8 = dw;
        lin.w_scale = ds;
    } else if (k0 == MuseVisionLinear::Kind::BF16) {
        lin.w_bf16 = upload_fused3_bf16(shards, p_q + ".weight", p_k + ".weight", p_v + ".weight", arena, stream);
    } else {
        throw std::runtime_error("Unsupported NVFP4 fused vision qkv projection (expected MXFP8 or BF16): " + p_q);
    }
    return lin;
}

} // namespace

bool MuseGlimmerVisionModel::load_weights(
    const std::string& model_dir,
    cudaStream_t stream,
    int max_pixels_override
) {
    destroy();
    auto t0 = std::chrono::steady_clock::now();

    namespace fs = std::filesystem;
    std::string cfg_raw = read_file_str((fs::path(model_dir) / "config.json").string());
    if (cfg_raw.empty()) return false;

    Json root = Json::parse(cfg_raw);
    if (!root.contains("vision_config") || !root.at("vision_config").is_object()) {
        return false;
    }
    const auto& vc = root.at("vision_config");
    if (vc.contains("num_hidden_layers")) cfg.num_layers = (int)vc.at("num_hidden_layers").as_int();
    if (vc.contains("hidden_size")) cfg.hidden_size = (int)vc.at("hidden_size").as_int();
    if (vc.contains("intermediate_size")) cfg.intermediate_size = (int)vc.at("intermediate_size").as_int();
    if (vc.contains("num_attention_heads")) cfg.num_heads = (int)vc.at("num_attention_heads").as_int();
    if (vc.contains("patch_size")) cfg.patch_size = (int)vc.at("patch_size").as_int();
    if (vc.contains("patch_temporal")) cfg.patch_temporal = (int)vc.at("patch_temporal").as_int();
    if (vc.contains("merge_size")) cfg.merge_size = (int)vc.at("merge_size").as_int();
    if (vc.contains("pos_emb_height")) cfg.pos_emb_height = (int)vc.at("pos_emb_height").as_int();
    if (vc.contains("pos_emb_width")) cfg.pos_emb_width = (int)vc.at("pos_emb_width").as_int();
    if (vc.contains("layer_norm_eps")) cfg.ln_eps = (float)vc.at("layer_norm_eps").as_double();
    if (vc.contains("rope_parameters") && vc.at("rope_parameters").is_object()) {
        const auto& rp = vc.at("rope_parameters");
        if (rp.contains("rope_theta")) cfg.rope_theta = (float)rp.at("rope_theta").as_double();
    }
    cfg.layer_is_full.assign(cfg.num_layers, false);
    if (vc.contains("layer_types") && vc.at("layer_types").is_array()) {
        const auto& lt = vc.at("layer_types").as_array();
        for (int i = 0; i < std::min<int>(cfg.num_layers, (int)lt.size()); ++i) {
            cfg.layer_is_full[i] = (lt[i].as_string() == "full_attention");
        }
    } else {
        for (int i = 0; i < cfg.num_layers; ++i) {
            cfg.layer_is_full[i] = (i == cfg.num_layers - 1) || (((i + 1) % 4) == 0);
        }
    }

    if (root.contains("out_hidden_size")) cfg.adapter_in_dim = (int)root.at("out_hidden_size").as_int();
    else cfg.adapter_in_dim = cfg.hidden_size * cfg.merge_size * cfg.merge_size;
    if (root.contains("projector_hidden_size")) cfg.projector_hidden_size = (int)root.at("projector_hidden_size").as_int();
    if (root.contains("text_config") && root.at("text_config").is_object()) {
        const auto& tc = root.at("text_config");
        if (tc.contains("hidden_size")) cfg.text_hidden_size = (int)tc.at("hidden_size").as_int();
        if (tc.contains("rms_norm_eps")) cfg.text_rms_eps = (float)tc.at("rms_norm_eps").as_double();
    }

    img_cfg = MuseGlimmerImageConfig::load_from_dir(model_dir, max_pixels_override);

    SafetensorsShards shards;
    try {
        shards.open_dir(model_dir);
    } catch (...) {
        return false;
    }
    if (!shards.has("model.vision_tower.patch_embedder.patch_embedding.weight") ||
        !shards.has("model.vision_projection.weight")) {
        return false;
    }

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int L = cfg.num_layers;
    const int pos_n = cfg.pos_emb_height * cfg.pos_emb_width;

    // Exact arena size calculation
    size_t total_bytes = 0;
    total_bytes += align256((size_t)H * cfg.patch_dim() * 2);
    total_bytes += align256((size_t)pos_n * H * 2);
    total_bytes += align256((size_t)H * 2) * 4; // ln_pre w/b, ln_post w/b
    total_bytes += align256((size_t)cfg.projector_hidden_size * cfg.adapter_in_dim * 2);
    total_bytes += align256((size_t)cfg.projector_hidden_size * cfg.projector_hidden_size * 2);
    total_bytes += align256((size_t)cfg.text_hidden_size * cfg.projector_hidden_size * 2);

    bool any_quant = false;
    for (int l = 0; l < L; ++l) {
        std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        total_bytes += align256((size_t)H * 2) * 4;     // norm1 w/b, norm2 w/b
        total_bytes += align256((size_t)3 * H * 2);     // qkv_b
        total_bytes += align256((size_t)H * 2);         // proj_b
        total_bytes += align256((size_t)I * 2);         // fc1_b
        total_bytes += align256((size_t)H * 2);         // fc2_b
        total_bytes += linear_arena_bytes(shards, p + "attn.q_proj", H, H) * 3;
        total_bytes += linear_arena_bytes(shards, p + "attn.proj", H, H);
        total_bytes += linear_arena_bytes(shards, p + "mlp.fc1", I, H);
        total_bytes += linear_arena_bytes(shards, p + "mlp.fc2", H, I);
        if (detect_linear_kind(shards, p + "attn.q_proj") != MuseVisionLinear::Kind::BF16 ||
            detect_linear_kind(shards, p + "mlp.fc1") != MuseVisionLinear::Kind::BF16) {
            any_quant = true;
        }
    }

    size_t dequant_elems = any_quant ? std::max<size_t>((size_t)I * H, (size_t)3 * H * H) : 0;
    if (dequant_elems > 0) {
        total_bytes += align256(dequant_elems * 2);
    }
    total_bytes += 8ULL * 1024 * 1024; // headroom

    weights.arena.init(total_bytes);

    weights.patch_embed_w = upload_bf16(shards, "model.vision_tower.patch_embedder.patch_embedding.weight", weights.arena, stream);
    weights.pos_embed_w   = upload_bf16(shards, "model.vision_tower.patch_embedder.position_embedding_table.weight", weights.arena, stream);
    weights.ln_pre_w      = upload_bf16(shards, "model.vision_tower.ln_pre.weight", weights.arena, stream);
    weights.ln_pre_b      = upload_bf16(shards, "model.vision_tower.ln_pre.bias", weights.arena, stream);
    weights.ln_post_w     = upload_bf16(shards, "model.vision_tower.ln_post.weight", weights.arena, stream);
    weights.ln_post_b     = upload_bf16(shards, "model.vision_tower.ln_post.bias", weights.arena, stream);
    weights.adapter_fc1_w = upload_bf16(shards, "model.vision_adapter.fc1.weight", weights.arena, stream);
    weights.adapter_fc2_w = upload_bf16(shards, "model.vision_adapter.fc2.weight", weights.arena, stream);
    weights.vision_proj_w = upload_bf16(shards, "model.vision_projection.weight", weights.arena, stream);

    weights.layers.resize(L);
    for (int l = 0; l < L; ++l) {
        std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        auto& blk = weights.layers[l];
        blk.norm1_w = upload_bf16(shards, p + "norm1.weight", weights.arena, stream);
        blk.norm1_b = upload_bf16(shards, p + "norm1.bias", weights.arena, stream);
        blk.qkv     = upload_fused_qkv_linear(shards, p + "attn.q_proj", p + "attn.k_proj", p + "attn.v_proj", H, weights.arena, stream);
        blk.qkv_b   = upload_fused3_bf16(shards, p + "attn.q_proj.bias", p + "attn.k_proj.bias", p + "attn.v_proj.bias", weights.arena, stream);
        blk.proj    = upload_linear(shards, p + "attn.proj", H, H, weights.arena, stream);
        blk.proj_b  = upload_bf16(shards, p + "attn.proj.bias", weights.arena, stream);
        blk.norm2_w = upload_bf16(shards, p + "norm2.weight", weights.arena, stream);
        blk.norm2_b = upload_bf16(shards, p + "norm2.bias", weights.arena, stream);
        blk.mlp_fc1 = upload_linear(shards, p + "mlp.fc1", I, H, weights.arena, stream);
        blk.mlp_fc1_b = upload_bf16(shards, p + "mlp.fc1.bias", weights.arena, stream);
        blk.mlp_fc2 = upload_linear(shards, p + "mlp.fc2", H, I, weights.arena, stream);
        blk.mlp_fc2_b = upload_bf16(shards, p + "mlp.fc2.bias", weights.arena, stream);
    }

    if (dequant_elems > 0) {
        weights.dequant_scratch = weights.arena.alloc_typed<__nv_bfloat16>(dequant_elems);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded_ = true;

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[muse_vision] Loaded 50-layer ViT + Adapter + Projection (%s, %dL, H=%d, I=%d, %dH x D=%d, patch=%d, max_tok=%d): %.2f GiB VRAM in %.2f s\n",
            any_quant ? "MXFP8+NVFP4" : "BF16",
            L, H, I, cfg.num_heads, cfg.head_dim(), cfg.patch_size, img_cfg.max_image_tokens,
            weights.arena.used() / 1073741824.0, sec);
    return true;
}

void MuseGlimmerVisionModel::ensure_scratch(int num_patches, int num_full_segs, int num_win_segs) {
    const int cap = std::max(num_patches, 256);
    if (scratch_arena_.capacity() > 0 && cap <= scratch_cap_patches_) {
        // Still verify segment buffers fit (each image has at most cap windows)
        return;
    }
    scratch_arena_.release();
    scratch_cap_patches_ = cap;

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int P_DIM = cfg.patch_dim();
    const int M2 = cfg.merge_size * cfg.merge_size;
    const int max_out = (cap + M2 - 1) / M2;
    const int max_segs = std::max({num_full_segs, num_win_segs, cap}) + 16;

    size_t bytes = 0;
    bytes += align256((size_t)cap * P_DIM * 2);           // d_pixels
    bytes += align256((size_t)cap * H * 2) * 3;           // d_x, d_norm, d_attn_out
    bytes += align256((size_t)cap * 3 * H * 2);           // d_qkv
    bytes += align256((size_t)cap * H * 2) * 3;           // d_q, d_k, d_v
    bytes += align256((size_t)cap * I * 2);               // d_mlp
    bytes += align256((size_t)max_out * cfg.adapter_in_dim * 2);        // d_merged
    bytes += align256((size_t)max_out * cfg.projector_hidden_size * 2) * 2; // d_adapt1, d_adapt2
    bytes += align256((size_t)cap * 4 * sizeof(int32_t)); // d_interp_idx
    bytes += align256((size_t)cap * 4 * sizeof(float));   // d_interp_w
    bytes += align256((size_t)cap * sizeof(int32_t)) * 3; // d_win_idx, d_rev_idx, d_shuf_idx
    bytes += align256((size_t)cap * 2 * sizeof(int32_t)); // d_rot_pos
    bytes += align256((size_t)max_segs * sizeof(int32_t)) * 2; // d_cu_full, d_cu_win
    bytes += 4ULL * 1024 * 1024;

    scratch_arena_.init(bytes);
}

void MuseGlimmerVisionModel::encode_images(
    cublasHandle_t cublas,
    const std::vector<ProcessedImage>& images,
    __nv_bfloat16* out_embeds_gpu,
    cudaStream_t stream
) {
    if (!loaded_) {
        throw std::runtime_error("MuseGlimmerVisionModel::encode_images called before load_weights()");
    }
    if (images.empty()) return;

    MuseGlimmerVisionGridMeta meta = compute_muse_glimmer_vision_grid_meta(
        images, cfg.pos_emb_height, cfg.merge_size);
    const int N = meta.total_patches;
    const int N_out = meta.total_merged_tokens;
    const int n_full = (int)meta.cu_full_seqlens.size() - 1;
    const int n_win = (int)meta.cu_window_seqlens.size() - 1;
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int P_DIM = cfg.patch_dim();

    ensure_scratch(N, n_full, n_win);
    scratch_arena_.reset();

    __nv_bfloat16* d_pixels   = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * P_DIM);
    __nv_bfloat16* d_x        = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_norm     = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_attn_out = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_qkv      = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * 3 * H);
    __nv_bfloat16* d_q        = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_k        = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_v        = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_mlp      = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * I);
    __nv_bfloat16* d_merged   = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N_out * cfg.adapter_in_dim);
    __nv_bfloat16* d_adapt1   = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N_out * cfg.projector_hidden_size);
    __nv_bfloat16* d_adapt2   = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N_out * cfg.projector_hidden_size);

    int32_t* d_interp_idx = scratch_arena_.alloc_typed<int32_t>((size_t)N * 4);
    float*   d_interp_w   = scratch_arena_.alloc_typed<float>((size_t)N * 4);
    int32_t* d_win_idx    = scratch_arena_.alloc_typed<int32_t>((size_t)N);
    int32_t* d_rev_idx    = scratch_arena_.alloc_typed<int32_t>((size_t)N);
    int32_t* d_shuf_idx   = scratch_arena_.alloc_typed<int32_t>((size_t)N);
    int32_t* d_rot_pos    = scratch_arena_.alloc_typed<int32_t>((size_t)N * 2);
    int32_t* d_cu_full    = scratch_arena_.alloc_typed<int32_t>(meta.cu_full_seqlens.size());
    int32_t* d_cu_win     = scratch_arena_.alloc_typed<int32_t>(meta.cu_window_seqlens.size());

    // Pack pixel_values from all images into contiguous H2D transfer
    std::vector<uint16_t> h_pixels;
    h_pixels.reserve((size_t)N * P_DIM);
    for (const auto& img : images) {
        h_pixels.insert(h_pixels.end(), img.pixel_values_bf16.begin(), img.pixel_values_bf16.end());
    }

    CUDA_CHECK(cudaMemcpyAsync(d_pixels, h_pixels.data(), h_pixels.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_interp_idx, meta.interp_indices.data(), meta.interp_indices.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_interp_w, meta.interp_weights.data(), meta.interp_weights.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_win_idx, meta.window_index.data(), meta.window_index.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_rev_idx, meta.reverse_index.data(), meta.reverse_index.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_shuf_idx, meta.pixel_shuffle_index.data(), meta.pixel_shuffle_index.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_rot_pos, meta.rot_pos_ids.data(), meta.rot_pos_ids.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cu_full, meta.cu_full_seqlens.data(), meta.cu_full_seqlens.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cu_win, meta.cu_window_seqlens.data(), meta.cu_window_seqlens.size() * 4, cudaMemcpyHostToDevice, stream));

    // 1) Patch Embedding + 4-tap bilinear interpolated Position Embedding
    muse_vis_gemm_bf16_tn(cublas, d_pixels, weights.patch_embed_w, d_x, N, H, P_DIM, stream);
    qwen4_vision_add_bias_pos_embed_launch(
        d_x, /*patch_bias=*/nullptr, weights.pos_embed_w, d_interp_idx, d_interp_w, N, H, stream);

    // 2) Pre-LayerNorm + permute into 32x32 window order
    qwen4_vision_layernorm_launch(d_x, weights.ln_pre_w, weights.ln_pre_b, d_norm, N, H, cfg.ln_eps, stream);
    launch_muse_vis_gather_rows(d_norm, d_win_idx, d_x, N, H, stream);

    // 3) 50 Vision Encoder Layers (39 window_attention + 11 full_attention)
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& blk = weights.layers[l];
        const bool is_full = cfg.layer_is_full[l];

        qwen4_vision_layernorm_launch(d_x, blk.norm1_w, blk.norm1_b, d_norm, N, H, cfg.ln_eps, stream);
        run_muse_vis_linear(cublas, blk.qkv, d_norm, d_qkv, N, weights.dequant_scratch, stream);
        qwen4_vision_qkv_bias_rope_launch(
            d_qkv, blk.qkv_b, d_rot_pos, d_q, d_k, d_v,
            N, cfg.num_heads, cfg.head_dim(), cfg.rope_theta, stream);
        qwen4_vision_flash_attn_launch(
            d_q, d_k, d_v,
            is_full ? d_cu_full : d_cu_win,
            is_full ? n_full : n_win,
            d_attn_out, N, cfg.num_heads, cfg.head_dim(), stream);
        run_muse_vis_linear(cublas, blk.proj, d_attn_out, d_norm, N, weights.dequant_scratch, stream);
        qwen4_vision_bias_residual_launch(d_x, d_norm, blk.proj_b, N, H, stream);

        qwen4_vision_layernorm_launch(d_x, blk.norm2_w, blk.norm2_b, d_norm, N, H, cfg.ln_eps, stream);
        run_muse_vis_linear(cublas, blk.mlp_fc1, d_norm, d_mlp, N, weights.dequant_scratch, stream);
        qwen4_vision_bias_gelu_launch(d_mlp, blk.mlp_fc1_b, N, I, /*tanh_approx=*/false, stream);
        run_muse_vis_linear(cublas, blk.mlp_fc2, d_mlp, d_norm, N, weights.dequant_scratch, stream);
        qwen4_vision_bias_residual_launch(d_x, d_norm, blk.mlp_fc2_b, N, H, stream);
    }

    // 4) Un-permute to raster order + ln_post + 2x2 pixel_shuffle ([N_out, 6144])
    launch_muse_vis_gather_rows(d_x, d_rev_idx, d_norm, N, H, stream);
    qwen4_vision_layernorm_launch(d_norm, weights.ln_post_w, weights.ln_post_b, d_x, N, H, cfg.ln_eps, stream);
    launch_muse_vis_pixel_shuffle(d_x, d_shuf_idx, d_merged, N_out, H, stream);

    // 5) Vision Adapter (fc1 -> GELU -> fc2 -> GELU) + Vision Projection + perception_emb_norm
    muse_vis_gemm_bf16_tn(cublas, d_merged, weights.adapter_fc1_w, d_adapt1, N_out, cfg.projector_hidden_size, cfg.adapter_in_dim, stream);
    qwen4_vision_bias_gelu_launch(d_adapt1, nullptr, N_out, cfg.projector_hidden_size, /*tanh_approx=*/false, stream);
    muse_vis_gemm_bf16_tn(cublas, d_adapt1, weights.adapter_fc2_w, d_adapt2, N_out, cfg.projector_hidden_size, cfg.projector_hidden_size, stream);
    qwen4_vision_bias_gelu_launch(d_adapt2, nullptr, N_out, cfg.projector_hidden_size, /*tanh_approx=*/false, stream);
    muse_vis_gemm_bf16_tn(cublas, d_adapt2, weights.vision_proj_w, out_embeds_gpu, N_out, cfg.text_hidden_size, cfg.projector_hidden_size, stream);
    launch_muse_vis_weightless_rmsnorm(out_embeds_gpu, N_out, cfg.text_hidden_size, cfg.text_rms_eps, stream);

    // Ensure host vectors (`h_pixels`, `meta.*`) remain alive until H2D copies complete
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void MuseGlimmerVisionModel::destroy() {
    loaded_ = false;
    scratch_arena_.release();
    scratch_cap_patches_ = 0;
    weights.arena.release();
    weights.layers.clear();
    weights.dequant_scratch = nullptr;
}

} // namespace amperegen
