#include "vision/qwen4_image_processor.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace amperegen {
namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

TEST(Qwen4VisionCpu, SmartResizeBoundsAndFactor) {
    // Divisible by 32 and inside [65536, 4194304]
    auto [h1, w1] = qwen4_smart_resize(512, 512, 32, 65536, 4194304);
    EXPECT_EQ(h1, 512);
    EXPECT_EQ(w1, 512);

    // Small image upscaled to >= min_pixels (65536 = 256x256)
    auto [h2, w2] = qwen4_smart_resize(64, 64, 32, 65536, 4194304);
    EXPECT_EQ(h2 % 32, 0);
    EXPECT_EQ(w2 % 32, 0);
    EXPECT_GE(h2 * w2, 65536);
    EXPECT_EQ(h2, 256);
    EXPECT_EQ(w2, 256);

    // Huge image downscaled to <= max_pixels
    auto [h3, w3] = qwen4_smart_resize(3000, 4000, 32, 65536, 1048576);
    EXPECT_EQ(h3 % 32, 0);
    EXPECT_EQ(w3 % 32, 0);
    EXPECT_LE(h3 * w3, 1048576);
    EXPECT_GT(w3, h3);

    // Reject extreme aspect ratio > 200
    EXPECT_THROW(qwen4_smart_resize(10, 3000, 32, 65536, 4194304), std::runtime_error);
}

TEST(Qwen4VisionCpu, Base64AndDataUriDecodeAndPngLoad) {
    // Valid 1x1 red PNG (69 bytes), standard Base64
    const std::string png_b64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const std::string uri = "data:image/png;base64," + png_b64;

    Qwen4ImageConfig cfg;
    cfg.min_pixels = 32 * 32; // allow 32x32 tiny test
    cfg.max_pixels = 256 * 256;
    ProcessedImage img = preprocess_image_data_uri(uri, cfg);
    EXPECT_EQ(img.orig_height, 1);
    EXPECT_EQ(img.orig_width, 1);
    EXPECT_EQ(img.resized_height, 32);
    EXPECT_EQ(img.resized_width, 32);
    EXPECT_EQ(img.grid_t, 1);
    EXPECT_EQ(img.grid_h, 2);
    EXPECT_EQ(img.grid_w, 2);
    EXPECT_EQ(img.num_patches, 4);
    EXPECT_EQ(img.num_merged_tokens, 1);
    EXPECT_EQ((int)img.pixel_values_bf16.size(), 4 * 1536);

    // Red pixel (255, 0, 0) normalized with mean=0.5, std=0.5 -> (+1.0, -1.0, -1.0)
    // Channel 0 (R) is offset 0..511, Channel 1 (G) is 512..1023, Channel 2 (B) is 1024..1535
    EXPECT_NEAR(bf16_to_f32(img.pixel_values_bf16[0]), 1.0f, 1e-2f);
    EXPECT_NEAR(bf16_to_f32(img.pixel_values_bf16[256]), 1.0f, 1e-2f);   // t=1 duplicate
    EXPECT_NEAR(bf16_to_f32(img.pixel_values_bf16[512]), -1.0f, 1e-2f);  // G
    EXPECT_NEAR(bf16_to_f32(img.pixel_values_bf16[1024]), -1.0f, 1e-2f); // B

    // Reject remote HTTP URLs and local file paths over the data-URI parser
    EXPECT_THROW(decode_image_data_uri("https://example.com/a.png"), std::runtime_error);
    EXPECT_THROW(decode_image_data_uri("/etc/passwd"), std::runtime_error);
}

TEST(Qwen4VisionCpu, PatchifySpatialMergeBlockOrder) {
    // 64x64 image (grid_h=4, grid_w=4 -> 2x2 merge blocks = 4 merged tokens, 16 patches)
    // Paint each 16x16 patch (gh, gw) with constant R = gh*16, G = gw*16, B = 0
    std::vector<uint8_t> rgb(64 * 64 * 3, 0);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            int gh = y / 16;
            int gw = x / 16;
            rgb[(y * 64 + x) * 3 + 0] = (uint8_t)(gh * 60);
            rgb[(y * 64 + x) * 3 + 1] = (uint8_t)(gw * 60);
            rgb[(y * 64 + x) * 3 + 2] = 0;
        }
    }
    Qwen4ImageConfig cfg;
    cfg.min_pixels = 64 * 64;
    cfg.max_pixels = 64 * 64;
    ProcessedImage img = preprocess_rgb_image(rgb.data(), 64, 64, cfg);
    ASSERT_EQ(img.grid_h, 4);
    ASSERT_EQ(img.grid_w, 4);
    ASSERT_EQ(img.num_patches, 16);
    ASSERT_EQ(img.num_merged_tokens, 4);

    // Expected spatial-merge-block patch order:
    //   block(0,0): (0,0), (0,1), (1,0), (1,1)
    //   block(0,1): (0,2), (0,3), (1,2), (1,3)
    //   block(1,0): (2,0), (2,1), (3,0), (3,1)
    //   block(1,1): (2,2), (2,3), (3,2), (3,3)
    const int expected_gh[16] = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3};
    const int expected_gw[16] = {0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3};
    for (int p = 0; p < 16; ++p) {
        float exp_r = ((float)(expected_gh[p] * 60) / 255.0f - 0.5f) / 0.5f;
        float exp_g = ((float)(expected_gw[p] * 60) / 255.0f - 0.5f) / 0.5f;
        EXPECT_NEAR(bf16_to_f32(img.pixel_values_bf16[(size_t)p * 1536 + 0]), exp_r, 0.02f) << "patch " << p;
        EXPECT_NEAR(bf16_to_f32(img.pixel_values_bf16[(size_t)p * 1536 + 512]), exp_g, 0.02f) << "patch " << p;
    }

    // Verify VisionGridMeta matches exact spatial-merge-block order and corner bilinear weights
    VisionGridMeta meta = compute_vision_grid_meta({img}, 48, 2);
    ASSERT_EQ(meta.total_patches, 16);
    ASSERT_EQ(meta.total_merged_tokens, 4);
    ASSERT_EQ(meta.cu_seqlens.size(), 2u);
    EXPECT_EQ(meta.cu_seqlens[0], 0);
    EXPECT_EQ(meta.cu_seqlens[1], 16);
    for (int p = 0; p < 16; ++p) {
        EXPECT_EQ(meta.rot_pos_ids[p * 2 + 0], expected_gh[p]);
        EXPECT_EQ(meta.rot_pos_ids[p * 2 + 1], expected_gw[p]);
        // Sum of 4 bilinear weights must equal 1.0
        float wsum = meta.interp_weights[p * 4 + 0] + meta.interp_weights[p * 4 + 1] +
                     meta.interp_weights[p * 4 + 2] + meta.interp_weights[p * 4 + 3];
        EXPECT_NEAR(wsum, 1.0f, 1e-5f);
    }
    // Top-left corner (0,0) -> index 0 with weight 1.0; bottom-right corner (3,3) -> index 47*48+47 = 2303 with weight 1.0
    EXPECT_EQ(meta.interp_indices[0 * 4 + 0], 0);
    EXPECT_NEAR(meta.interp_weights[0 * 4 + 0], 1.0f, 1e-6f);
    EXPECT_EQ(meta.interp_indices[15 * 4 + 0], 2303);
    EXPECT_NEAR(meta.interp_weights[15 * 4 + 0], 1.0f, 1e-6f);
}

TEST(Qwen4VisionCpu, ExpandImageTokensAnd3DMRoPE) {
    // 2 images: img0 has grid (1, 4, 6) -> llm (1, 2, 3) = 6 tokens; img1 has grid (1, 4, 4) -> llm (1, 2, 2) = 4 tokens
    ProcessedImage img0, img1;
    img0.grid_t = 1; img0.grid_h = 4; img0.grid_w = 6; img0.num_patches = 24; img0.num_merged_tokens = 6;
    img1.grid_t = 1; img1.grid_h = 4; img1.grid_w = 4; img1.num_patches = 16; img1.num_merged_tokens = 4;

    // Prompt: [10, 248053 (<|vision_start|>), 248056 (<|image_pad|>), 248054 (<|vision_end|>), 20, 248053, 248056, 248054, 30]
    std::vector<int32_t> prompt = {10, 248053, 248056, 248054, 20, 248053, 248056, 248054, 30};
    auto exp = expand_image_tokens_and_mrope(prompt, {img0, img1}, 248056, 2);

    // Expanded len: 9 - 2 + 6 + 4 = 17
    ASSERT_EQ((int)exp.token_ids.size(), 17);
    ASSERT_EQ((int)exp.mrope_pos.size(), 17 * 3);
    ASSERT_EQ((int)exp.vision_token_positions.size(), 10);

    // Token 0 (10) -> (0,0,0); Token 1 (<|vision_start|>) -> (1,1,1)
    EXPECT_EQ(exp.mrope_pos[0], 0); EXPECT_EQ(exp.mrope_pos[1], 0); EXPECT_EQ(exp.mrope_pos[2], 0);
    EXPECT_EQ(exp.mrope_pos[3], 1); EXPECT_EQ(exp.mrope_pos[4], 1); EXPECT_EQ(exp.mrope_pos[5], 1);

    // Image 0 (indices 2..7, start=2, llm_h=2, llm_w=3):
    //   (2,2,2), (2,2,3), (2,2,4), (2,3,2), (2,3,3), (2,3,4) -> max=4 -> next cur_pos = 5
    const int exp_img0[6][3] = {
        {2, 2, 2}, {2, 2, 3}, {2, 2, 4},
        {2, 3, 2}, {2, 3, 3}, {2, 3, 4}
    };
    for (int k = 0; k < 6; ++k) {
        EXPECT_EQ(exp.vision_token_positions[k], 2 + k);
        EXPECT_EQ(exp.token_ids[2 + k], 248056);
        EXPECT_EQ(exp.mrope_pos[(2 + k) * 3 + 0], exp_img0[k][0]);
        EXPECT_EQ(exp.mrope_pos[(2 + k) * 3 + 1], exp_img0[k][1]);
        EXPECT_EQ(exp.mrope_pos[(2 + k) * 3 + 2], exp_img0[k][2]);
    }

    // Token 8 (<|vision_end|>) -> (5,5,5); Token 9 (20) -> (6,6,6); Token 10 (<|vision_start|>) -> (7,7,7)
    EXPECT_EQ(exp.mrope_pos[8 * 3 + 0], 5);
    EXPECT_EQ(exp.mrope_pos[9 * 3 + 0], 6);
    EXPECT_EQ(exp.mrope_pos[10 * 3 + 0], 7);

    // Image 1 (indices 11..14, start=8, llm_h=2, llm_w=2):
    //   (8,8,8), (8,8,9), (8,9,8), (8,9,9) -> max=9 -> next cur_pos = 10
    EXPECT_EQ(exp.vision_token_positions[6], 11);
    EXPECT_EQ(exp.mrope_pos[11 * 3 + 0], 8); EXPECT_EQ(exp.mrope_pos[11 * 3 + 1], 8); EXPECT_EQ(exp.mrope_pos[11 * 3 + 2], 8);
    EXPECT_EQ(exp.mrope_pos[14 * 3 + 0], 8); EXPECT_EQ(exp.mrope_pos[14 * 3 + 1], 9); EXPECT_EQ(exp.mrope_pos[14 * 3 + 2], 9);

    // Token 15 (<|vision_end|>) -> (10,10,10); Token 16 (30) -> (11,11,11)
    EXPECT_EQ(exp.mrope_pos[15 * 3 + 0], 10);
    EXPECT_EQ(exp.mrope_pos[16 * 3 + 0], 11);

    // mrope_delta = max_pos(11) + 1 - seq_len(17) = 12 - 17 = -5
    // So first generated decode token at logical pos 17 gets RoPE pos 17 + (-5) = 12!
    EXPECT_EQ(exp.mrope_delta, -5);
}

} // namespace
} // namespace amperegen
