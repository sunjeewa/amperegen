#include "model/qwen4_vision.hpp"
#include "kernels/qwen4_vision.cuh"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace amperegen {

namespace {

void vis_gemm_bf16_tn(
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

const __nv_bfloat16* upload_bf16_tensor(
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
        CUDA_CHECK(cudaMemcpyAsync(dst, src, numel * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    } else if (ti.dtype == DType::FP32) {
        std::vector<__nv_bfloat16> tmp(numel);
        const float* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(fp[i]);
        CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), numel * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (ti.dtype == DType::FP16) {
        std::vector<__nv_bfloat16> tmp(numel);
        const __half* hp = reinterpret_cast<const __half*>(src);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(__half2float(hp[i]));
        CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), numel * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Unsupported dtype for vision tensor: " + name);
    }
    return dst;
}

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

bool Qwen4VisionModel::load_weights(
    const std::string& model_dir,
    cudaStream_t stream,
    int max_pixels_override
) {
    loaded_ = false;
    weights.arena.release();
    scratch_arena_.release();
    scratch_cap_patches_ = 0;

    auto t0 = std::chrono::steady_clock::now();

    // Parse vision_config from config.json
    namespace fs = std::filesystem;
    std::string cfg_raw = read_file_str((fs::path(model_dir) / "config.json").string());
    if (cfg_raw.empty()) return false;

    Json root = Json::parse(cfg_raw);
    if (!root.contains("vision_config") || !root.at("vision_config").is_object()) {
        return false;
    }
    const auto& vc = root.at("vision_config");
    if (vc.contains("depth")) cfg.depth = (int)vc.at("depth").as_int();
    if (vc.contains("hidden_size")) cfg.hidden_size = (int)vc.at("hidden_size").as_int();
    if (vc.contains("intermediate_size")) cfg.intermediate_size = (int)vc.at("intermediate_size").as_int();
    if (vc.contains("num_heads")) cfg.num_heads = (int)vc.at("num_heads").as_int();
    if (vc.contains("in_channels")) cfg.in_channels = (int)vc.at("in_channels").as_int();
    if (vc.contains("patch_size")) cfg.patch_size = (int)vc.at("patch_size").as_int();
    if (vc.contains("temporal_patch_size")) cfg.temporal_patch_size = (int)vc.at("temporal_patch_size").as_int();
    if (vc.contains("spatial_merge_size")) cfg.spatial_merge_size = (int)vc.at("spatial_merge_size").as_int();
    if (vc.contains("out_hidden_size")) cfg.out_hidden_size = (int)vc.at("out_hidden_size").as_int();
    if (vc.contains("num_position_embeddings")) cfg.num_position_embeddings = (int)vc.at("num_position_embeddings").as_int();
    if (vc.contains("hidden_act") && vc.at("hidden_act").is_string()) {
        cfg.mlp_tanh_gelu = (vc.at("hidden_act").as_string().find("tanh") != std::string::npos);
    }
    if (vc.contains("rope_parameters") && vc.at("rope_parameters").is_object()) {
        const auto& rp = vc.at("rope_parameters");
        if (rp.contains("rope_theta")) cfg.rope_theta = (float)rp.at("rope_theta").as_double();
    }

    img_cfg = Qwen4ImageConfig::load_from_dir(model_dir, max_pixels_override);

    // Open safetensors shards and check whether model.visual.* weights are present
    SafetensorsShards shards;
    try {
        shards.open_dir(model_dir);
    } catch (...) {
        return false;
    }
    if (!shards.has("model.visual.patch_embed.proj.weight") ||
        !shards.has("model.visual.merger.linear_fc2.weight")) {
        return false;
    }

    // Compute exact arena size for all visual weights
    auto tensor_bf16_bytes = [&](const std::string& name) -> size_t {
        size_t nb = (size_t)shards.info(name).numel() * sizeof(__nv_bfloat16);
        return (nb + 255ULL) & ~255ULL;
    };

    size_t total_bytes = 0;
    total_bytes += tensor_bf16_bytes("model.visual.patch_embed.proj.weight");
    total_bytes += tensor_bf16_bytes("model.visual.patch_embed.proj.bias");
    total_bytes += tensor_bf16_bytes("model.visual.pos_embed.weight");
    for (int l = 0; l < cfg.depth; ++l) {
        std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        total_bytes += tensor_bf16_bytes(p + "norm1.weight");
        total_bytes += tensor_bf16_bytes(p + "norm1.bias");
        total_bytes += tensor_bf16_bytes(p + "attn.qkv.weight");
        total_bytes += tensor_bf16_bytes(p + "attn.qkv.bias");
        total_bytes += tensor_bf16_bytes(p + "attn.proj.weight");
        total_bytes += tensor_bf16_bytes(p + "attn.proj.bias");
        total_bytes += tensor_bf16_bytes(p + "norm2.weight");
        total_bytes += tensor_bf16_bytes(p + "norm2.bias");
        total_bytes += tensor_bf16_bytes(p + "mlp.linear_fc1.weight");
        total_bytes += tensor_bf16_bytes(p + "mlp.linear_fc1.bias");
        total_bytes += tensor_bf16_bytes(p + "mlp.linear_fc2.weight");
        total_bytes += tensor_bf16_bytes(p + "mlp.linear_fc2.bias");
    }
    total_bytes += tensor_bf16_bytes("model.visual.merger.norm.weight");
    total_bytes += tensor_bf16_bytes("model.visual.merger.norm.bias");
    total_bytes += tensor_bf16_bytes("model.visual.merger.linear_fc1.weight");
    total_bytes += tensor_bf16_bytes("model.visual.merger.linear_fc1.bias");
    total_bytes += tensor_bf16_bytes("model.visual.merger.linear_fc2.weight");
    total_bytes += tensor_bf16_bytes("model.visual.merger.linear_fc2.bias");
    total_bytes += 2ULL * 1024 * 1024;

    weights.arena.init(total_bytes);

    weights.patch_proj_w = upload_bf16_tensor(shards, "model.visual.patch_embed.proj.weight", weights.arena, stream);
    weights.patch_proj_b = upload_bf16_tensor(shards, "model.visual.patch_embed.proj.bias", weights.arena, stream);
    weights.pos_embed_w  = upload_bf16_tensor(shards, "model.visual.pos_embed.weight", weights.arena, stream);

    weights.blocks.resize(cfg.depth);
    for (int l = 0; l < cfg.depth; ++l) {
        std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        auto& b = weights.blocks[l];
        b.norm1_w   = upload_bf16_tensor(shards, p + "norm1.weight", weights.arena, stream);
        b.norm1_b   = upload_bf16_tensor(shards, p + "norm1.bias", weights.arena, stream);
        b.qkv_w     = upload_bf16_tensor(shards, p + "attn.qkv.weight", weights.arena, stream);
        b.qkv_b     = upload_bf16_tensor(shards, p + "attn.qkv.bias", weights.arena, stream);
        b.proj_w    = upload_bf16_tensor(shards, p + "attn.proj.weight", weights.arena, stream);
        b.proj_b    = upload_bf16_tensor(shards, p + "attn.proj.bias", weights.arena, stream);
        b.norm2_w   = upload_bf16_tensor(shards, p + "norm2.weight", weights.arena, stream);
        b.norm2_b   = upload_bf16_tensor(shards, p + "norm2.bias", weights.arena, stream);
        b.mlp_fc1_w = upload_bf16_tensor(shards, p + "mlp.linear_fc1.weight", weights.arena, stream);
        b.mlp_fc1_b = upload_bf16_tensor(shards, p + "mlp.linear_fc1.bias", weights.arena, stream);
        b.mlp_fc2_w = upload_bf16_tensor(shards, p + "mlp.linear_fc2.weight", weights.arena, stream);
        b.mlp_fc2_b = upload_bf16_tensor(shards, p + "mlp.linear_fc2.bias", weights.arena, stream);
    }

    weights.merger_norm_w = upload_bf16_tensor(shards, "model.visual.merger.norm.weight", weights.arena, stream);
    weights.merger_norm_b = upload_bf16_tensor(shards, "model.visual.merger.norm.bias", weights.arena, stream);
    weights.merger_fc1_w  = upload_bf16_tensor(shards, "model.visual.merger.linear_fc1.weight", weights.arena, stream);
    weights.merger_fc1_b  = upload_bf16_tensor(shards, "model.visual.merger.linear_fc1.bias", weights.arena, stream);
    weights.merger_fc2_w  = upload_bf16_tensor(shards, "model.visual.merger.linear_fc2.weight", weights.arena, stream);
    weights.merger_fc2_b  = upload_bf16_tensor(shards, "model.visual.merger.linear_fc2.bias", weights.arena, stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded_ = true;

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[qwen4_vision] Loaded ViT (%dL, H=%d, heads=%d, D=%d -> %d, patch=%d, merge=%d, max_px=%d): VRAM=%.2f GB in %.2fs\n",
            cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.head_dim(), cfg.out_hidden_size,
            cfg.patch_size, cfg.spatial_merge_size, img_cfg.max_pixels,
            (double)weights.arena.used() / 1e9, sec);
    return true;
}

void Qwen4VisionModel::ensure_scratch(int num_patches, int num_segs) {
    const int H = cfg.hidden_size;
    const int INTER = cfg.intermediate_size;
    const int PDIM = cfg.patch_dim();
    const int M = cfg.spatial_merge_size * cfg.spatial_merge_size;
    const int MERGER_D = cfg.merger_in_dim();

    int n_merged = (num_patches + M - 1) / M;
    size_t need = 0;
    need += (size_t)num_patches * PDIM * 2 + 1024;             // d_pixels
    need += (size_t)num_patches * 4 * sizeof(int32_t) + 1024;  // d_interp_idx
    need += (size_t)num_patches * 4 * sizeof(float) + 1024;    // d_interp_wt
    need += (size_t)num_patches * 2 * sizeof(int32_t) + 1024;  // d_rot_pos
    need += (size_t)(num_segs + 1) * sizeof(int32_t) + 1024;   // d_cu_seqlens
    need += (size_t)num_patches * H * 2 + 1024;                // d_x
    need += (size_t)num_patches * H * 2 + 1024;                // d_norm
    need += (size_t)num_patches * (3 * H) * 2 + 1024;          // d_qkv
    need += (size_t)num_patches * H * 2 * 3 + 3072;            // d_q, d_k, d_v
    need += (size_t)num_patches * H * 2 + 1024;                // d_attn_out
    need += (size_t)num_patches * H * 2 + 1024;                // d_proj_out
    need += (size_t)num_patches * INTER * 2 + 1024;            // d_mlp_mid
    need += (size_t)n_merged * MERGER_D * 2 + 1024;            // d_merger_mid
    need += 1ULL * 1024 * 1024;

    if (need > scratch_arena_.capacity()) {
        // Round up slightly to avoid repeated reallocs across images of similar resolution
        size_t alloc_b = std::max(need, (size_t)32ULL * 1024 * 1024);
        scratch_arena_.init(alloc_b);
        scratch_cap_patches_ = num_patches;
    }
    scratch_arena_.reset();
}

void Qwen4VisionModel::encode_images(
    cublasHandle_t cublas,
    const std::vector<ProcessedImage>& images,
    __nv_bfloat16* out_embeds_gpu,
    cudaStream_t stream
) {
    if (!loaded_) {
        throw std::runtime_error("Qwen4VisionModel::encode_images called before weights loaded");
    }
    if (images.empty()) return;

    const int H = cfg.hidden_size;
    const int INTER = cfg.intermediate_size;
    const int PDIM = cfg.patch_dim();
    const int MERGER_D = cfg.merger_in_dim();
    const int OUT_H = cfg.out_hidden_size;

    VisionGridMeta meta = compute_vision_grid_meta(images, cfg.num_grid_per_side(), cfg.spatial_merge_size);
    const int N = meta.total_patches;
    const int M_TOKS = meta.total_merged_tokens;
    const int num_segs = (int)meta.cu_seqlens.size() - 1;
    if (N <= 0 || M_TOKS <= 0) return;

    ensure_scratch(N, num_segs);

    // Concatenate pixel_values_bf16 on host and upload metadata + pixels
    std::vector<uint16_t> host_pixels;
    host_pixels.reserve((size_t)N * PDIM);
    for (const auto& img : images) {
        host_pixels.insert(host_pixels.end(), img.pixel_values_bf16.begin(), img.pixel_values_bf16.end());
    }

    __nv_bfloat16* d_pixels     = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * PDIM);
    int32_t*       d_interp_idx = scratch_arena_.alloc_typed<int32_t>((size_t)N * 4);
    float*         d_interp_wt  = scratch_arena_.alloc_typed<float>((size_t)N * 4);
    int32_t*       d_rot_pos    = scratch_arena_.alloc_typed<int32_t>((size_t)N * 2);
    int32_t*       d_cu_seqlens = scratch_arena_.alloc_typed<int32_t>((size_t)num_segs + 1);

    __nv_bfloat16* d_x          = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_norm       = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_qkv        = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * 3 * H);
    __nv_bfloat16* d_q          = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_k          = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_v          = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_attn_out   = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_proj_out   = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * H);
    __nv_bfloat16* d_mlp_mid    = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)N * INTER);
    __nv_bfloat16* d_merger_mid = scratch_arena_.alloc_typed<__nv_bfloat16>((size_t)M_TOKS * MERGER_D);

    CUDA_CHECK(cudaMemcpyAsync(d_pixels, host_pixels.data(), host_pixels.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_interp_idx, meta.interp_indices.data(), meta.interp_indices.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_interp_wt, meta.interp_weights.data(), meta.interp_weights.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_rot_pos, meta.rot_pos_ids.data(), meta.rot_pos_ids.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cu_seqlens, meta.cu_seqlens.data(), meta.cu_seqlens.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    // 1) Patch embed linear [N, 1536] x [1152, 1536]^T -> [N, 1152] + bias + interpolated pos_embed
    vis_gemm_bf16_tn(cublas, d_pixels, weights.patch_proj_w, d_x, N, H, PDIM, stream);
    qwen4_vision_add_bias_pos_embed_launch(
        d_x, weights.patch_proj_b, weights.pos_embed_w, d_interp_idx, d_interp_wt, N, H, stream);

    // 2) 27 Transformer vision blocks
    for (int l = 0; l < cfg.depth; ++l) {
        const auto& b = weights.blocks[l];

        // Attention sublayer
        qwen4_vision_layernorm_launch(d_x, b.norm1_w, b.norm1_b, d_norm, N, H, cfg.ln_eps, stream);
        vis_gemm_bf16_tn(cublas, d_norm, b.qkv_w, d_qkv, N, 3 * H, H, stream);
        qwen4_vision_qkv_bias_rope_launch(
            d_qkv, b.qkv_b, d_rot_pos, d_q, d_k, d_v,
            N, cfg.num_heads, cfg.head_dim(), cfg.rope_theta, stream);
        qwen4_vision_flash_attn_launch(
            d_q, d_k, d_v, d_cu_seqlens, num_segs, d_attn_out,
            N, cfg.num_heads, cfg.head_dim(), stream);
        vis_gemm_bf16_tn(cublas, d_attn_out, b.proj_w, d_proj_out, N, H, H, stream);
        qwen4_vision_bias_residual_launch(d_x, d_proj_out, b.proj_b, N, H, stream);

        // MLP sublayer (gelu_pytorch_tanh)
        qwen4_vision_layernorm_launch(d_x, b.norm2_w, b.norm2_b, d_norm, N, H, cfg.ln_eps, stream);
        vis_gemm_bf16_tn(cublas, d_norm, b.mlp_fc1_w, d_mlp_mid, N, INTER, H, stream);
        qwen4_vision_bias_gelu_launch(d_mlp_mid, b.mlp_fc1_b, N, INTER, cfg.mlp_tanh_gelu, stream);
        vis_gemm_bf16_tn(cublas, d_mlp_mid, b.mlp_fc2_w, d_proj_out, N, H, INTER, stream);
        qwen4_vision_bias_residual_launch(d_x, d_proj_out, b.mlp_fc2_b, N, H, stream);
    }

    // 3) PatchMerger (use_postshuffle_norm=False: LayerNorm(1152) -> view [M_TOKS, 4608] -> fc1 -> exact GELU -> fc2)
    qwen4_vision_layernorm_launch(d_x, weights.merger_norm_w, weights.merger_norm_b, d_norm, N, H, cfg.ln_eps, stream);
    vis_gemm_bf16_tn(cublas, d_norm, weights.merger_fc1_w, d_merger_mid, M_TOKS, MERGER_D, MERGER_D, stream);
    qwen4_vision_bias_gelu_launch(d_merger_mid, weights.merger_fc1_b, M_TOKS, MERGER_D, /*tanh_approx=*/false, stream);
    vis_gemm_bf16_tn(cublas, d_merger_mid, weights.merger_fc2_w, out_embeds_gpu, M_TOKS, OUT_H, MERGER_D, stream);
    qwen4_vision_add_bias_launch(out_embeds_gpu, weights.merger_fc2_b, M_TOKS, OUT_H, stream);

    // Sync before returning so stack-local host_pixels & meta buffers outlive async H2D copies safely.
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace amperegen
