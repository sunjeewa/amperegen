#pragma once

#include "vision/qwen4_image_processor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace amperegen {

struct MuseGlimmerImageConfig {
    int patch_size = 14;
    int temporal_patch_size = 2;
    int merge_size = 2;
    int max_image_tokens = 4096;          // max merged visual tokens per image (4096 -> up to 128x128 patches)
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3]  = {0.5f, 0.5f, 0.5f};
    int32_t image_token_id = 200092;      // <|patch|>
    int32_t image_start_token_id = 200080;// <|image_start|>
    int32_t image_end_token_id = 200081;  // <|image_end|>
    int pos_emb_height = 32;              // 32 x 32 learned position embedding table (1024 entries)
    int pos_emb_width = 32;

    int factor() const { return patch_size * merge_size; }
    int patch_dim() const { return temporal_patch_size * 3 * patch_size * patch_size; } // 1176
    int window_patches() const { return pos_emb_height; }                               // 32 (448px / 14px)

    // Load overrides from <model_dir>/processor_config.json, config.json, and tokenizer.json if present.
    static MuseGlimmerImageConfig load_from_dir(const std::string& model_dir, int max_pixels_override = 0);
};

struct MuseGlimmerVisionGridMeta {
    int total_patches = 0;
    int total_merged_tokens = 0;
    int max_full_seqlen = 0;
    int max_window_seqlen = 0;
    std::vector<int32_t> interp_indices;      // [total_patches * 4]
    std::vector<float> interp_weights;        // [total_patches * 4]
    std::vector<int32_t> window_index;        // [total_patches] raster -> window-grouped
    std::vector<int32_t> reverse_index;       // [total_patches] window-grouped -> raster
    std::vector<int32_t> rot_pos_ids;         // [total_patches * 2] = (w+1, h+1) in window-grouped order
    std::vector<int32_t> cu_full_seqlens;     // [num_images + 1]
    std::vector<int32_t> cu_window_seqlens;   // [num_windows + 1]
    std::vector<int32_t> pixel_shuffle_index; // [total_patches] raster -> 2x2 merge-grouped
};

struct MuseGlimmerExpandedPrompt {
    std::vector<int32_t> token_ids;              // expanded prompt with <|image_start|> + N_k*<|patch|> + <|image_end|>
    std::vector<int32_t> vision_token_positions; // indices in token_ids matching projected image embeddings 1-to-1
};

// Exact MuseGlimmerImageProcessor smart_resize: picks integer (ph, pw) grid of `patch_unit` (28px)
// closest to input aspect ratio with ph * pw <= max_tokens. Returns (target_height, target_width).
std::pair<int, int> muse_glimmer_smart_resize(
    int height, int width, int patch_unit = 28, int max_tokens = 4096);

// Preprocess raw RGB uint8 pixels [height, width, 3] into a ProcessedImage:
// antialiased Lanczos-3 resize + normalize + raster (temporal, channel, ph, pw) patchify + BF16.
ProcessedImage preprocess_muse_glimmer_rgb_image(
    const uint8_t* rgb, int width, int height, const MuseGlimmerImageConfig& cfg);

// Decode encoded image bytes (PNG/JPEG/BMP/GIF via stb_image) and preprocess for Muse-Glimmer ViT.
ProcessedImage preprocess_muse_glimmer_image_bytes(
    const uint8_t* bytes, size_t len, const MuseGlimmerImageConfig& cfg);

// Load an image file from disk (CLI / test use only) and preprocess for Muse-Glimmer ViT.
ProcessedImage preprocess_muse_glimmer_image_file(
    const std::string& path, const MuseGlimmerImageConfig& cfg);

// Decode an OpenAI data URI ("data:image/...;base64,...") and preprocess for Muse-Glimmer ViT.
ProcessedImage preprocess_muse_glimmer_image_data_uri(
    const std::string& data_uri, const MuseGlimmerImageConfig& cfg);

// Precompute bilinear pos_embed indices/weights (grid_sample align_corners=False, padding=zeros,
// swapped (w, h)), window permutation & reverse indices, 1-indexed (w+1, h+1) 2D axial RoPE coords,
// full & window attention cu_seqlens, and 2x2 pixel-shuffle gather indices.
MuseGlimmerVisionGridMeta compute_muse_glimmer_vision_grid_meta(
    const std::vector<ProcessedImage>& images,
    int pos_emb_side = 32,
    int merge_size = 2);

// Expand each single <|patch|> placeholder emitted by Muse-Glimmer's chat_template into:
//   <|image_start|> + N_k copies of <|patch|> + <|image_end|>
// (or just N_k copies if already surrounded by <|image_start|> / <|image_end|>).
MuseGlimmerExpandedPrompt expand_muse_glimmer_image_tokens(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<ProcessedImage>& images,
    int32_t image_token_id = 200092,
    int32_t image_start_token_id = 200080,
    int32_t image_end_token_id = 200081);

} // namespace amperegen
