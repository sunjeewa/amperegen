#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace amperegen {

struct Qwen4ImageConfig {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int merge_size = 2;
    int min_pixels = 65536;          // 256 x 256
    int max_pixels = 4194304;        // 2048 x 2048 (configurable via --vision-max-pixels, up to 16777216)
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3]  = {0.5f, 0.5f, 0.5f};
    int32_t image_token_id = 248056; // <|image_pad|>
    int32_t vision_start_token_id = 248053;
    int32_t vision_end_token_id = 248054;
    int num_position_embeddings = 2304; // 48 x 48

    int factor() const { return patch_size * merge_size; }
    int patch_dim() const { return 3 * temporal_patch_size * patch_size * patch_size; }
    int num_grid_per_side() const {
        int s = 1;
        while ((s + 1) * (s + 1) <= num_position_embeddings) ++s;
        return s;
    }

    // Load overrides from <model_dir>/preprocessor_config.json and <model_dir>/config.json if present.
    static Qwen4ImageConfig load_from_dir(const std::string& model_dir, int max_pixels_override = 0);
};

struct ProcessedImage {
    int orig_height = 0;
    int orig_width = 0;
    int resized_height = 0;
    int resized_width = 0;
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int num_patches = 0;        // grid_t * grid_h * grid_w
    int num_merged_tokens = 0;  // num_patches / (merge_size * merge_size)
    // Flattened patch pixel values in BF16 (stored as raw uint16_t bits for CPU portability):
    // Shape: [num_patches, 3 * temporal_patch_size * patch_size * patch_size] (= [num_patches, 1536]).
    std::vector<uint16_t> pixel_values_bf16;
};

struct VisionGridMeta {
    int total_patches = 0;
    int total_merged_tokens = 0;
    int max_seqlen = 0;
    std::vector<int32_t> interp_indices; // [total_patches * 4]
    std::vector<float> interp_weights;   // [total_patches * 4]
    std::vector<int32_t> rot_pos_ids;    // [total_patches * 2] = (h, w)
    std::vector<int32_t> cu_seqlens;     // [num_segments + 1]
};

struct ExpandedMultimodalPrompt {
    std::vector<int32_t> token_ids;              // expanded prompt with N_k copies of <|image_pad|> per image
    std::vector<int32_t> mrope_pos;              // [token_ids.size() * 3] = (pos_t, pos_h, pos_w) per token
    std::vector<int32_t> vision_token_positions; // indices in token_ids matching image embeddings 1-to-1
    int32_t mrope_delta = 0;                     // added to logical decode position for scalar 1D RoPE
};

// Exact Qwen2VL/Qwen4 smart_resize: rounds (h, w) to multiples of factor within [min_pixels, max_pixels].
std::pair<int, int> qwen4_smart_resize(
    int height, int width, int factor = 32, int min_pixels = 65536, int max_pixels = 4194304);

// Decode standard Base64 string (ignores ASCII whitespace). Throws std::runtime_error on invalid data.
std::vector<uint8_t> decode_base64(const std::string& b64);

// Parse an OpenAI data URI ("data:image/...;base64,<payload>") and return raw encoded image bytes.
// Throws std::runtime_error if not a valid base64 image data URI.
std::vector<uint8_t> decode_image_data_uri(const std::string& url);

// Decode encoded image bytes (PNG/JPEG/BMP/GIF via stb_image) into interleaved RGB uint8 pixels.
void decode_image_bytes_to_rgb(
    const uint8_t* bytes, size_t len,
    std::vector<uint8_t>& out_rgb, int& out_width, int& out_height);

// Preprocess raw RGB uint8 pixels [height, width, 3] into a ProcessedImage (antialiased bicubic resize +
// normalize + spatial-merge-block patchify + BF16 conversion).
ProcessedImage preprocess_rgb_image(
    const uint8_t* rgb, int width, int height, const Qwen4ImageConfig& cfg);

// Decode encoded image bytes (PNG/JPEG/BMP/GIF via stb_image) and preprocess for Qwen4 ViT.
ProcessedImage preprocess_image_bytes(
    const uint8_t* bytes, size_t len, const Qwen4ImageConfig& cfg);

// Load an image file from disk (CLI / test use only) and preprocess for Qwen4 ViT.
ProcessedImage preprocess_image_file(
    const std::string& path, const Qwen4ImageConfig& cfg);

// Decode an OpenAI data URI ("data:image/...;base64,...") and preprocess for Qwen4 ViT.
ProcessedImage preprocess_image_data_uri(
    const std::string& data_uri, const Qwen4ImageConfig& cfg);

// Precompute bilinear pos_embed gather indices/weights, 2D RoPE (h, w) coords, and attention cu_seqlens
// for a batch of processed images.
VisionGridMeta compute_vision_grid_meta(
    const std::vector<ProcessedImage>& images,
    int num_grid_per_side = 48,
    int merge_size = 2);

// Expand single <|image_pad|> placeholders in prompt_ids into N_k copies per image and compute
// exact 3D M-RoPE positions + mrope_delta matching Qwen4MoeModel.get_rope_index().
ExpandedMultimodalPrompt expand_image_tokens_and_mrope(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<ProcessedImage>& images,
    int32_t image_token_id = 248056,
    int merge_size = 2);

} // namespace amperegen
