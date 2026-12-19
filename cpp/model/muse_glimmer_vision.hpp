#pragma once

#include "runtime/cuda_utils.cuh"
#include "vision/muse_glimmer_image_processor.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <string>
#include <vector>

namespace amperegen {

struct MuseGlimmerVisionModelConfig {
    int num_layers = 50;
    int hidden_size = 1536;
    int intermediate_size = 8960;
    int num_heads = 16;
    int patch_size = 14;
    int patch_temporal = 2;
    int merge_size = 2;
    int pos_emb_height = 32;
    int pos_emb_width = 32;
    int adapter_in_dim = 6144;        // hidden_size * merge_size^2
    int projector_hidden_size = 4096;
    int text_hidden_size = 6656;
    float rope_theta = 10000.0f;
    float ln_eps = 1e-5f;
    float text_rms_eps = 1e-5f;       // perception_emb_norm eps (text_config.rms_norm_eps)
    std::vector<bool> layer_is_full;  // true for "full_attention", false for "window_attention"

    int head_dim() const { return hidden_size / num_heads; } // 96
    int patch_dim() const { return patch_temporal * 3 * patch_size * patch_size; } // 1176
};

struct MuseVisionLinear {
    enum class Kind { BF16, MXFP8, NVFP4 };
    Kind kind = Kind::BF16;
    int N = 0;
    int K = 0;
    const __nv_bfloat16* w_bf16 = nullptr;
    const uint8_t* w_u8 = nullptr;       // F8_E4M3 [N, K] for MXFP8, or packed U8 [N, K/2] for NVFP4
    const uint8_t* w_scale = nullptr;    // U8 E8M0 [N, K/32] for MXFP8, or F8_E4M3 [N, K/16] for NVFP4
    float scale2 = 1.0f;                 // scalar F32 for NVFP4
};

struct MuseGlimmerVisionBlockWeights {
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm1_b = nullptr;
    MuseVisionLinear qkv;                    // fused [3*H, H]
    const __nv_bfloat16* qkv_b = nullptr;    // fused [3*H]
    MuseVisionLinear proj;                   // [H, H]
    const __nv_bfloat16* proj_b = nullptr;   // [H]
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* norm2_b = nullptr;
    MuseVisionLinear mlp_fc1;                // [I, H]
    const __nv_bfloat16* mlp_fc1_b = nullptr;// [I]
    MuseVisionLinear mlp_fc2;                // [H, I]
    const __nv_bfloat16* mlp_fc2_b = nullptr;// [H]
};

struct MuseGlimmerVisionWeights {
    GpuArena arena;
    const __nv_bfloat16* patch_embed_w = nullptr; // [H, 1176]
    const __nv_bfloat16* pos_embed_w = nullptr;   // [1024, H]
    const __nv_bfloat16* ln_pre_w = nullptr;      // [H]
    const __nv_bfloat16* ln_pre_b = nullptr;      // [H]
    std::vector<MuseGlimmerVisionBlockWeights> layers;
    const __nv_bfloat16* ln_post_w = nullptr;     // [H]
    const __nv_bfloat16* ln_post_b = nullptr;     // [H]
    const __nv_bfloat16* adapter_fc1_w = nullptr; // [4096, 6144]
    const __nv_bfloat16* adapter_fc2_w = nullptr; // [4096, 4096]
    const __nv_bfloat16* vision_proj_w = nullptr; // [6656, 4096]
    __nv_bfloat16* dequant_scratch = nullptr;     // [max(I*H, 3*H*H)] BF16 (~27.5 MiB)
};

class MuseGlimmerVisionModel {
public:
    MuseGlimmerVisionModelConfig cfg;
    MuseGlimmerImageConfig img_cfg;
    MuseGlimmerVisionWeights weights;

    bool loaded() const { return loaded_; }
    size_t vram_bytes() const { return weights.arena.used() + scratch_arena_.capacity(); }

    // Load model.vision_tower.*, model.vision_adapter.*, and model.vision_projection.* weights
    // (supports both BF16 and ModelOpt MIXED_PRECISION MXFP8+NVFP4 checkpoints).
    // Returns true if loaded, false if checkpoint has no vision weights.
    bool load_weights(
        const std::string& model_dir,
        cudaStream_t stream,
        int max_pixels_override = 0);

    // Run full 50-layer ViT + pixel_shuffle + vision_adapter + vision_projection + perception_emb_norm.
    // Writes [total_merged_tokens, text_hidden_size] BF16 to out_embeds_gpu.
    void encode_images(
        cublasHandle_t cublas,
        const std::vector<ProcessedImage>& images,
        __nv_bfloat16* out_embeds_gpu,
        cudaStream_t stream);

    void destroy();

private:
    bool loaded_ = false;
    GpuArena scratch_arena_;
    int scratch_cap_patches_ = 0;

    void ensure_scratch(int num_patches, int num_full_segs, int num_win_segs);
};

} // namespace amperegen
