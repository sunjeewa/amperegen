#include "vision/muse_glimmer_image_processor.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace amperegen {
namespace {

inline float bf16_to_f32_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

TEST(MuseGlimmerVisionCpuTest, SmartResizeExactAspectAndCap) {
    // 448 x 448 = 16 x 16 merged tokens (32 x 32 patches) -> exact match
    auto [h1, w1] = muse_glimmer_smart_resize(448, 448, 28, 4096);
    EXPECT_EQ(h1, 448);
    EXPECT_EQ(w1, 448);

    // 1920 x 1080 -> 39 x 69 * 28 = 1092 x 1932 (2691 merged tokens <= 4096)
    auto [h2, w2] = muse_glimmer_smart_resize(1080, 1920, 28, 4096);
    EXPECT_EQ(h2 % 28, 0);
    EXPECT_EQ(w2 % 28, 0);
    EXPECT_LE((h2 / 28) * (w2 / 28), 4096);
    EXPECT_NEAR((double)h2 / (double)w2, 1080.0 / 1920.0, 0.02);

    // Huge 8000 x 4000 capped to max_tokens = 256 -> (h/28)*(w/28) <= 256
    auto [h3, w3] = muse_glimmer_smart_resize(4000, 8000, 28, 256);
    EXPECT_EQ(h3 % 28, 0);
    EXPECT_EQ(w3 % 28, 0);
    EXPECT_LE((h3 / 28) * (w3 / 28), 256);
    EXPECT_NEAR((double)h3 / (double)w3, 0.5, 0.05);

    // Tiny 10 x 10 -> clamped up to at least 1 merged token (28 x 28)
    auto [h4, w4] = muse_glimmer_smart_resize(10, 10, 28, 4096);
    EXPECT_EQ(h4, 28);
    EXPECT_EQ(w4, 28);
}

TEST(MuseGlimmerVisionCpuTest, PatchifyTemporalChannelLayoutAndGridMeta) {
    // 56 x 84 image -> grid_h = 4, grid_w = 6 (24 patches -> 6 merged tokens)
    const int W = 84, H = 56;
    std::vector<uint8_t> rgb((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            rgb[((size_t)y * W + x) * 3 + 0] = (uint8_t)((x * 3) & 255);
            rgb[((size_t)y * W + x) * 3 + 1] = (uint8_t)((y * 4) & 255);
            rgb[((size_t)y * W + x) * 3 + 2] = 255;
        }
    }

    MuseGlimmerImageConfig cfg;
    ProcessedImage img = preprocess_muse_glimmer_rgb_image(rgb.data(), W, H, cfg);
    EXPECT_EQ(img.resized_height, 56);
    EXPECT_EQ(img.resized_width, 84);
    EXPECT_EQ(img.grid_h, 4);
    EXPECT_EQ(img.grid_w, 6);
    EXPECT_EQ(img.num_patches, 24);
    EXPECT_EQ(img.num_merged_tokens, 6);
    EXPECT_EQ(img.pixel_values_bf16.size(), (size_t)24 * 1176);

    // Verify temporal duplication: frame 0 [0..587] == frame 1 [588..1175]
    for (int p = 0; p < img.num_patches; ++p) {
        const uint16_t* row = img.pixel_values_bf16.data() + (size_t)p * 1176;
        for (int i = 0; i < 588; ++i) {
            EXPECT_EQ(row[i], row[588 + i]);
        }
        // Channel 2 was constant 255 -> normalized (1.0 - 0.5) / 0.5 = +1.0
        EXPECT_NEAR(bf16_to_f32_cpu(row[2 * 196]), 1.0f, 1e-2f);
    }

    // Verify grid metadata on non-multiple-of-32 multi-window grid: 36 x 40 patches (4 windows: 32x32, 32x8, 4x32, 4x8)
    ProcessedImage big;
    big.grid_t = 1; big.grid_h = 36; big.grid_w = 40;
    big.num_patches = 36 * 40;
    big.num_merged_tokens = 18 * 20;

    auto meta = compute_muse_glimmer_vision_grid_meta({big}, 32, 2);
    EXPECT_EQ(meta.total_patches, 1440);
    EXPECT_EQ(meta.total_merged_tokens, 360);
    ASSERT_EQ(meta.cu_full_seqlens.size(), 2u);
    EXPECT_EQ(meta.cu_full_seqlens[0], 0);
    EXPECT_EQ(meta.cu_full_seqlens[1], 1440);

    // 4 windows: 32*32=1024, 32*8=256, 4*32=128, 4*8=32
    ASSERT_EQ(meta.cu_window_seqlens.size(), 5u);
    EXPECT_EQ(meta.cu_window_seqlens[0], 0);
    EXPECT_EQ(meta.cu_window_seqlens[1], 1024);
    EXPECT_EQ(meta.cu_window_seqlens[2], 1280);
    EXPECT_EQ(meta.cu_window_seqlens[3], 1408);
    EXPECT_EQ(meta.cu_window_seqlens[4], 1440);

    // Verify window_index and reverse_index are exact inverses
    for (int i = 0; i < meta.total_patches; ++i) {
        EXPECT_EQ(meta.reverse_index[meta.window_index[i]], i);
        EXPECT_EQ(meta.window_index[meta.reverse_index[i]], i);
    }

    // Verify 1-indexed (w+1, h+1) RoPE coords in window-permuted order
    for (int i = 0; i < meta.total_patches; ++i) {
        int orig = meta.window_index[i];
        int r = orig / 40;
        int c = orig % 40;
        EXPECT_EQ(meta.rot_pos_ids[i * 2 + 0], c + 1);
        EXPECT_EQ(meta.rot_pos_ids[i * 2 + 1], r + 1);
    }

    // Verify pixel_shuffle_index groups 2x2 blocks cleanly
    EXPECT_EQ(meta.pixel_shuffle_index[0], 0);   // (0,0)
    EXPECT_EQ(meta.pixel_shuffle_index[1], 1);   // (0,1)
    EXPECT_EQ(meta.pixel_shuffle_index[2], 40);  // (1,0)
    EXPECT_EQ(meta.pixel_shuffle_index[3], 41);  // (1,1)
    EXPECT_EQ(meta.pixel_shuffle_index[4], 2);   // (0,2)
}

TEST(MuseGlimmerVisionCpuTest, TokenExpansionWrapsWithStartAndEnd) {
    ProcessedImage img0, img1;
    img0.num_merged_tokens = 3;
    img1.num_merged_tokens = 2;

    // Bare <|patch|> placeholders (as emitted by Muse-Glimmer chat_template.jinja)
    std::vector<int32_t> prompt = {200000, 10, 200092, 20, 200080, 200092, 200081, 30};
    auto exp = expand_muse_glimmer_image_tokens(prompt, {img0, img1}, 200092, 200080, 200081);

    std::vector<int32_t> expected = {
        200000, 10,
        200080, 200092, 200092, 200092, 200081, // wrapped!
        20,
        200080, 200092, 200092, 200081,         // already wrapped -> no duplicate start/end!
        30
    };
    EXPECT_EQ(exp.token_ids, expected);
    std::vector<int32_t> expected_pos = {3, 4, 5, 9, 10};
    EXPECT_EQ(exp.vision_token_positions, expected_pos);
}

} // namespace
} // namespace amperegen
