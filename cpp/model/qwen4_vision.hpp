#pragma once

#include "runtime/cuda_utils.cuh"
#include "vision/qwen4_image_processor.hpp"

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <string>
#include <vector>

namespace amperegen {

struct Qwen4VisionModelConfig {
    int depth = 27;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_heads = 16;
    int in_channels = 3;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int out_hidden_size = 2048;
    int num_position_embeddings = 2304;
    float rope_theta = 10000.0f;
    float ln_eps = 1e-6f;
    bool mlp_tanh_gelu = true;

    int head_dim() const { return hidden_size / num_heads; }
    int patch_dim() const { return in_channels * temporal_patch_size * patch_size * patch_size; }
    int merger_in_dim() const { return hidden_size * spatial_merge_size * spatial_merge_size; }
    int num_grid_per_side() const {
        int s = 1;
        while ((s + 1) * (s + 1) <= num_position_embeddings) ++s;
        return s;
    }
};

struct Qwen4VisionBlockWeights {
    const __nv_bfloat16* norm1_w = nullptr;   // [1152]
    const __nv_bfloat16* norm1_b = nullptr;   // [1152]
    const __nv_bfloat16* qkv_w = nullptr;     // [3456, 1152]
    const __nv_bfloat16* qkv_b = nullptr;     // [3456]
    const __nv_bfloat16* proj_w = nullptr;    // [1152, 1152]
    const __nv_bfloat16* proj_b = nullptr;    // [1152]
    const __nv_bfloat16* norm2_w = nullptr;   // [1152]
    const __nv_bfloat16* norm2_b = nullptr;   // [1152]
    const __nv_bfloat16* mlp_fc1_w = nullptr; // [4304, 1152]
    const __nv_bfloat16* mlp_fc1_b = nullptr; // [4304]
    const __nv_bfloat16* mlp_fc2_w = nullptr; // [1152, 4304]
    const __nv_bfloat16* mlp_fc2_b = nullptr; // [1152]
};

struct Qwen4VisionWeights {
    GpuArena arena;
    const __nv_bfloat16* patch_proj_w = nullptr; // [1152, 1536]
    const __nv_bfloat16* patch_proj_b = nullptr; // [1152]
    const __nv_bfloat16* pos_embed_w = nullptr;  // [2304, 1152]
    std::vector<Qwen4VisionBlockWeights> blocks;
    const __nv_bfloat16* merger_norm_w = nullptr; // [1152]
    const __nv_bfloat16* merger_norm_b = nullptr; // [1152]
    const __nv_bfloat16* merger_fc1_w = nullptr;  // [4608, 4608]
    const __nv_bfloat16* merger_fc1_b = nullptr;  // [4608]
    const __nv_bfloat16* merger_fc2_w = nullptr;  // [2048, 4608]
    const __nv_bfloat16* merger_fc2_b = nullptr;  // [2048]
};

class Qwen4VisionModel {
public:
    Qwen4VisionModelConfig cfg;
    Qwen4ImageConfig img_cfg;
    Qwen4VisionWeights weights;

    bool loaded() const { return loaded_; }
    size_t vram_bytes() const { return weights.arena.used() + scratch_arena_.capacity(); }

    // Load model.visual.* BF16 weights from model_dir if present.
    // Returns true if loaded, false if the checkpoint has no model.visual.* tensors.
    bool load_weights(
        const std::string& model_dir,
        cudaStream_t stream,
        int max_pixels_override = 0);

    // Run full 27-layer ViT + PatchMerger over all images in `images`.
    // Writes concatenated merged embeddings [total_merged_tokens, out_hidden_size] BF16 to out_embeds_gpu.
    // Caller must allocate out_embeds_gpu with at least total_merged_tokens * out_hidden_size BF16 elems.
    void encode_images(
        cublasHandle_t cublas,
        const std::vector<ProcessedImage>& images,
        __nv_bfloat16* out_embeds_gpu,
        cudaStream_t stream);

private:
    bool loaded_ = false;
    GpuArena scratch_arena_;
    int scratch_cap_patches_ = 0;

    void ensure_scratch(int num_patches, int num_segs);
};

} // namespace amperegen
