#include "vision/muse_glimmer_image_processor.hpp"
#include "server/json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace amperegen {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

inline double sinc_pi(double x) {
    if (x == 0.0) return 1.0;
    double px = kPi * x;
    return std::sin(px) / px;
}

// Lanczos-3 filter matching PIL.Image.Resampling.LANCZOS (a = 3).
inline float lanczos3_weight(double x) {
    x = std::fabs(x);
    if (x >= 3.0) return 0.0f;
    return (float)(sinc_pi(x) * sinc_pi(x / 3.0));
}

struct AxisCoeffs {
    int ksize = 0;
    std::vector<int> bounds;    // [dst_size * 2]: (xmin, count)
    std::vector<float> weights; // [dst_size * ksize]
};

AxisCoeffs build_lanczos3_coeffs(int src_size, int dst_size) {
    AxisCoeffs out;
    double scale = (double)src_size / (double)dst_size;
    double filterscale = std::max(1.0, scale);
    double support = 3.0 * filterscale;
    int ksize = (int)std::ceil(support) * 2 + 1;
    out.ksize = ksize;
    out.bounds.resize((size_t)dst_size * 2);
    out.weights.assign((size_t)dst_size * ksize, 0.0f);

    double inv_fscale = 1.0 / filterscale;
    for (int i = 0; i < dst_size; ++i) {
        double center = (i + 0.5) * scale;
        int xmin = (int)std::floor(center - support);
        if (xmin < 0) xmin = 0;
        int xmax = (int)std::ceil(center + support);
        if (xmax > src_size) xmax = src_size;
        int count = xmax - xmin;
        if (count > ksize) count = ksize;

        double wsum = 0.0;
        float* wp = out.weights.data() + (size_t)i * ksize;
        for (int j = 0; j < count; ++j) {
            double d = ((xmin + j + 0.5) - center) * inv_fscale;
            float w = lanczos3_weight(d);
            wp[j] = w;
            wsum += w;
        }
        if (wsum != 0.0) {
            float inv = (float)(1.0 / wsum);
            for (int j = 0; j < count; ++j) wp[j] *= inv;
        } else if (count > 0) {
            wp[0] = 1.0f;
        }
        out.bounds[i * 2 + 0] = xmin;
        out.bounds[i * 2 + 1] = count;
    }
    return out;
}

// Separable antialiased Lanczos-3 resize of RGB uint8 [src_h, src_w, 3] -> float [dst_h, dst_w, 3] in [0, 255].
std::vector<float> resize_rgb_lanczos3(
    const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h)
{
    std::vector<float> dst((size_t)dst_h * dst_w * 3);
    if (src_w == dst_w && src_h == dst_h) {
        size_t n = (size_t)src_w * src_h * 3;
        for (size_t i = 0; i < n; ++i) dst[i] = (float)src[i];
        return dst;
    }

    // Horizontal pass: [src_h, dst_w, 3]
    AxisCoeffs cx = build_lanczos3_coeffs(src_w, dst_w);
    std::vector<float> tmp((size_t)src_h * dst_w * 3);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + (size_t)y * src_w * 3;
        float* trow = tmp.data() + (size_t)y * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            int xmin = cx.bounds[x * 2 + 0];
            int cnt  = cx.bounds[x * 2 + 1];
            const float* wp = cx.weights.data() + (size_t)x * cx.ksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int j = 0; j < cnt; ++j) {
                float w = wp[j];
                const uint8_t* p = srow + (size_t)(xmin + j) * 3;
                r += w * (float)p[0];
                g += w * (float)p[1];
                b += w * (float)p[2];
            }
            trow[x * 3 + 0] = r;
            trow[x * 3 + 1] = g;
            trow[x * 3 + 2] = b;
        }
    }

    // Vertical pass: [dst_h, dst_w, 3], clamped to [0, 255] matching PIL/torchvision uint8 resize
    AxisCoeffs cy = build_lanczos3_coeffs(src_h, dst_h);
    for (int y = 0; y < dst_h; ++y) {
        int ymin = cy.bounds[y * 2 + 0];
        int cnt  = cy.bounds[y * 2 + 1];
        const float* wp = cy.weights.data() + (size_t)y * cy.ksize;
        float* drow = dst.data() + (size_t)y * dst_w * 3;
        std::memset(drow, 0, (size_t)dst_w * 3 * sizeof(float));
        for (int j = 0; j < cnt; ++j) {
            float w = wp[j];
            const float* trow = tmp.data() + (size_t)(ymin + j) * dst_w * 3;
            for (int k = 0; k < dst_w * 3; ++k) {
                drow[k] += w * trow[k];
            }
        }
        for (int k = 0; k < dst_w * 3; ++k) {
            drow[k] = std::min(255.0f, std::max(0.0f, drow[k]));
        }
    }
    return dst;
}

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

inline void bilinear_axis_taps_zeros(
    int idx, int size, int side, int taps[2], float weights[2])
{
    // Exact PyTorch F.grid_sample(align_corners=False, padding_mode="zeros") 1D axis taps
    const float src = ((float)idx + 0.5f) * (float)side / (float)size - 0.5f;
    const int fl = (int)std::floor(src);
    for (int k = 0; k < 2; ++k) {
        const int raw = fl + k;
        taps[k] = std::max(0, std::min(side - 1, raw));
        const float dist = std::fabs(src - (float)raw);
        float w = std::max(0.0f, 1.0f - dist);
        if (raw < 0 || raw >= side) w = 0.0f;
        weights[k] = w;
    }
}

} // namespace

MuseGlimmerImageConfig MuseGlimmerImageConfig::load_from_dir(
    const std::string& model_dir, int max_pixels_override)
{
    MuseGlimmerImageConfig cfg;
    namespace fs = std::filesystem;

    // 1) Read processor_config.json (preferred) or preprocessor_config.json
    for (const char* fname : {"processor_config.json", "preprocessor_config.json"}) {
        std::string raw = read_file_str((fs::path(model_dir) / fname).string());
        if (raw.empty()) continue;
        try {
            Json j = Json::parse(raw);
            const Json& ip = (j.contains("image_processor") && j.at("image_processor").is_object())
                ? j.at("image_processor") : j;
            if (ip.contains("patch_size") && ip.at("patch_size").is_number())
                cfg.patch_size = (int)ip.at("patch_size").as_int();
            if (ip.contains("temporal_patch_size") && ip.at("temporal_patch_size").is_number())
                cfg.temporal_patch_size = (int)ip.at("temporal_patch_size").as_int();
            if (ip.contains("merge_size") && ip.at("merge_size").is_number())
                cfg.merge_size = (int)ip.at("merge_size").as_int();
            if (ip.contains("max_image_tokens") && ip.at("max_image_tokens").is_number())
                cfg.max_image_tokens = (int)ip.at("max_image_tokens").as_int();
            if (ip.contains("image_mean") && ip.at("image_mean").is_array() && ip.at("image_mean").as_array().size() == 3) {
                for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)ip.at("image_mean").as_array()[c].as_double();
            }
            if (ip.contains("image_std") && ip.at("image_std").is_array() && ip.at("image_std").as_array().size() == 3) {
                for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)ip.at("image_std").as_array()[c].as_double();
            }
            break;
        } catch (...) {
        }
    }

    // 2) Read vision_config & image_token_id from config.json
    std::string cfg_raw = read_file_str((fs::path(model_dir) / "config.json").string());
    if (!cfg_raw.empty()) {
        try {
            Json j = Json::parse(cfg_raw);
            if (j.contains("image_token_id") && j.at("image_token_id").is_number())
                cfg.image_token_id = (int32_t)j.at("image_token_id").as_int();
            if (j.contains("vision_config") && j.at("vision_config").is_object()) {
                const auto& vc = j.at("vision_config");
                if (vc.contains("patch_size") && vc.at("patch_size").is_number())
                    cfg.patch_size = (int)vc.at("patch_size").as_int();
                if (vc.contains("patch_temporal") && vc.at("patch_temporal").is_number())
                    cfg.temporal_patch_size = (int)vc.at("patch_temporal").as_int();
                if (vc.contains("merge_size") && vc.at("merge_size").is_number())
                    cfg.merge_size = (int)vc.at("merge_size").as_int();
                if (vc.contains("pos_emb_height") && vc.at("pos_emb_height").is_number())
                    cfg.pos_emb_height = (int)vc.at("pos_emb_height").as_int();
                if (vc.contains("pos_emb_width") && vc.at("pos_emb_width").is_number())
                    cfg.pos_emb_width = (int)vc.at("pos_emb_width").as_int();
            }
        } catch (...) {
        }
    }

    // 3) Read <|image_start|> / <|image_end|> / <|patch|> IDs from tokenizer.json if present
    std::string tok_raw = read_file_str((fs::path(model_dir) / "tokenizer.json").string());
    if (!tok_raw.empty()) {
        try {
            // Fast substring scan for added_tokens entries without parsing the full 15MB BPE merges table
            auto find_added_id = [&](const char* content_str, int32_t& dst) {
                std::string needle = std::string("\"content\":\"") + content_str + "\"";
                size_t pos = tok_raw.find(needle);
                if (pos == std::string::npos) {
                    needle = std::string("\"content\": \"") + content_str + "\"";
                    pos = tok_raw.find(needle);
                }
                if (pos == std::string::npos) return;
                size_t start = (pos > 80) ? (pos - 80) : 0;
                size_t id_pos = tok_raw.rfind("\"id\"", pos);
                if (id_pos != std::string::npos && id_pos >= start) {
                    size_t colon = tok_raw.find(':', id_pos);
                    if (colon != std::string::npos && colon < pos) {
                        const char* p = tok_raw.c_str() + colon + 1;
                        while (*p == ' ' || *p == '\t') ++p;
                        if (*p >= '0' && *p <= '9') {
                            dst = (int32_t)std::strtol(p, nullptr, 10);
                        }
                    }
                }
            };
            find_added_id("<|image_start|>", cfg.image_start_token_id);
            find_added_id("<|image_end|>", cfg.image_end_token_id);
            find_added_id("<|patch|>", cfg.image_token_id);
        } catch (...) {
        }
    }

    if (max_pixels_override > 0) {
        int unit = cfg.factor();
        int cap = std::max(1, max_pixels_override / (unit * unit));
        cfg.max_image_tokens = std::min(cfg.max_image_tokens, cap);
    }
    return cfg;
}

std::pair<int, int> muse_glimmer_smart_resize(
    int height, int width, int patch_unit, int max_tokens)
{
    if (height <= 0 || width <= 0 || patch_unit <= 0 || max_tokens <= 0) {
        throw std::runtime_error("Invalid dimensions for muse_glimmer_smart_resize");
    }
    double ideal_h = (double)height / (double)patch_unit;
    double ideal_w = (double)width / (double)patch_unit;
    double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > (double)max_tokens) {
        ideal_h = std::sqrt((double)max_tokens / ratio);
        ideal_w = ideal_h * ratio;
    }

    int hs[2] = {(int)std::floor(ideal_h), (int)std::ceil(ideal_h)};
    int ws[2] = {(int)std::floor(ideal_w), (int)std::ceil(ideal_w)};

    int best_h = -1, best_w = -1;
    double best_err = std::numeric_limits<double>::infinity();
    const double target_aspect = (double)height / (double)width;

    for (int ph : hs) {
        for (int pw : ws) {
            if (ph < 1 || pw < 1) continue;
            if ((int64_t)ph * (int64_t)pw > (int64_t)max_tokens) continue;
            double err = std::fabs((double)ph / (double)pw - target_aspect);
            if (err < best_err) {
                best_err = err;
                best_h = ph;
                best_w = pw;
            }
        }
    }
    if (best_h < 0) {
        best_h = std::max(1, (int)std::llround(ideal_h));
        best_w = std::max(1, (int)std::llround(ideal_w));
    }
    return {best_h * patch_unit, best_w * patch_unit};
}

ProcessedImage preprocess_muse_glimmer_rgb_image(
    const uint8_t* rgb, int width, int height, const MuseGlimmerImageConfig& cfg)
{
    if (!rgb || width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid RGB image buffer");
    }
    auto [rh, rw] = muse_glimmer_smart_resize(height, width, cfg.factor(), cfg.max_image_tokens);
    std::vector<float> resized = resize_rgb_lanczos3(rgb, width, height, rw, rh);

    const int P = cfg.patch_size;
    const int T = cfg.temporal_patch_size;
    const int M = cfg.merge_size;
    const int grid_h = rh / P;
    const int grid_w = rw / P;
    const int num_patches = grid_h * grid_w;
    const int frame_elems = 3 * P * P;
    const int patch_dim = T * frame_elems; // 1176 for T=2, P=14

    ProcessedImage out;
    out.orig_height = height;
    out.orig_width = width;
    out.resized_height = rh;
    out.resized_width = rw;
    out.grid_t = 1;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.num_patches = num_patches;
    out.num_merged_tokens = (grid_h / M) * (grid_w / M);
    out.pixel_values_bf16.resize((size_t)num_patches * patch_dim);

    const float scale[3] = {
        1.0f / (255.0f * cfg.image_std[0]),
        1.0f / (255.0f * cfg.image_std[1]),
        1.0f / (255.0f * cfg.image_std[2]),
    };
    const float bias[3] = {
        -cfg.image_mean[0] / cfg.image_std[0],
        -cfg.image_mean[1] / cfg.image_std[1],
        -cfg.image_mean[2] / cfg.image_std[2],
    };

    // Exact MuseGlimmerImageProcessor.patchify order:
    //   raster patch order (gh, gw) -> [T=2, C=3, P=14, P=14]
    for (int gh = 0; gh < grid_h; ++gh) {
        for (int gw = 0; gw < grid_w; ++gw) {
            const int patch_idx = gh * grid_w + gw;
            const int py0 = gh * P;
            const int px0 = gw * P;
            uint16_t* dst = out.pixel_values_bf16.data() + (size_t)patch_idx * patch_dim;
            for (int c = 0; c < 3; ++c) {
                uint16_t* dst_c = dst + (size_t)c * P * P;
                for (int ph = 0; ph < P; ++ph) {
                    const float* srow = resized.data() + (size_t)(py0 + ph) * rw * 3;
                    uint16_t* drow = dst_c + (size_t)ph * P;
                    for (int pw = 0; pw < P; ++pw) {
                        float v = srow[(px0 + pw) * 3 + c] * scale[c] + bias[c];
                        drow[pw] = f32_to_bf16_rn(v);
                    }
                }
            }
            // Duplicate spatial patch along temporal_patch_size (t = 1..T-1)
            for (int t = 1; t < T; ++t) {
                std::memcpy(dst + (size_t)t * frame_elems, dst, (size_t)frame_elems * sizeof(uint16_t));
            }
        }
    }
    return out;
}

ProcessedImage preprocess_muse_glimmer_image_bytes(
    const uint8_t* bytes, size_t len, const MuseGlimmerImageConfig& cfg)
{
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    decode_image_bytes_to_rgb(bytes, len, rgb, w, h);
    return preprocess_muse_glimmer_rgb_image(rgb.data(), w, h, cfg);
}

ProcessedImage preprocess_muse_glimmer_image_file(
    const std::string& path, const MuseGlimmerImageConfig& cfg)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Cannot open image file: " + path);
    }
    std::streamsize sz = f.tellg();
    if (sz <= 0) {
        throw std::runtime_error("Empty image file: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t)sz);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed reading image file: " + path);
    }
    return preprocess_muse_glimmer_image_bytes(buf.data(), buf.size(), cfg);
}

ProcessedImage preprocess_muse_glimmer_image_data_uri(
    const std::string& data_uri, const MuseGlimmerImageConfig& cfg)
{
    std::vector<uint8_t> raw = decode_image_data_uri(data_uri);
    return preprocess_muse_glimmer_image_bytes(raw.data(), raw.size(), cfg);
}

MuseGlimmerVisionGridMeta compute_muse_glimmer_vision_grid_meta(
    const std::vector<ProcessedImage>& images,
    int pos_emb_side,
    int merge_size)
{
    MuseGlimmerVisionGridMeta meta;
    meta.cu_full_seqlens.push_back(0);
    meta.cu_window_seqlens.push_back(0);

    for (const auto& img : images) {
        meta.total_patches += img.num_patches;
        meta.total_merged_tokens += img.num_merged_tokens;
    }
    meta.interp_indices.reserve((size_t)meta.total_patches * 4);
    meta.interp_weights.reserve((size_t)meta.total_patches * 4);
    meta.window_index.reserve((size_t)meta.total_patches);
    meta.pixel_shuffle_index.reserve((size_t)meta.total_patches);

    std::vector<int32_t> unperm_w;
    std::vector<int32_t> unperm_h;
    unperm_w.reserve((size_t)meta.total_patches);
    unperm_h.reserve((size_t)meta.total_patches);

    const int win = pos_emb_side; // 32 patches = window_size (448) / patch_size (14)
    int patch_offset = 0;

    for (const auto& img : images) {
        const int T = img.grid_t;
        const int H = img.grid_h;
        const int W = img.grid_w;
        const int frame_hw = H * W;

        // 1) Bilinear position embedding interpolation: exact match to
        //    get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]],
        //        num_grid_per_side=32, mode="bilinear", align_corners=False,
        //        spatial_merge_size=1, padding="zeros").
        for (int t = 0; t < T; ++t) {
            for (int within = 0; within < frame_hw; ++within) {
                const int swapped_h = W;
                const int swapped_w = H;
                const int row = within / swapped_w;
                const int col = within % swapped_w;
                int ht[2], wt[2];
                float hw[2], ww[2];
                bilinear_axis_taps_zeros(row, swapped_h, pos_emb_side, ht, hw);
                bilinear_axis_taps_zeros(col, swapped_w, pos_emb_side, wt, ww);
                for (int a = 0; a < 2; ++a) {
                    for (int b = 0; b < 2; ++b) {
                        meta.interp_indices.push_back(ht[a] * pos_emb_side + wt[b]);
                        meta.interp_weights.push_back(hw[a] * ww[b]);
                    }
                }
            }
            // Full-image cu_seqlens (one segment per frame)
            meta.cu_full_seqlens.push_back(meta.cu_full_seqlens.back() + frame_hw);
            meta.max_full_seqlen = std::max(meta.max_full_seqlen, frame_hw);

            // Unpermuted 1-indexed RoPE coords: position_ids.flip(-1) + 1 -> (w+1, h+1)
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    unperm_w.push_back(c + 1);
                    unperm_h.push_back(r + 1);
                }
            }

            // 2) Window grouping permutation (32x32 patch windows, spatial_merge_size = 1)
            const int nw_h = (H + win - 1) / win;
            const int nw_w = (W + win - 1) / win;
            const int frame_off = patch_offset + t * frame_hw;
            for (int wh = 0; wh < nw_h; ++wh) {
                for (int ww = 0; ww < nw_w; ++ww) {
                    int cnt = 0;
                    const int r_end = std::min(H, (wh + 1) * win);
                    const int c_end = std::min(W, (ww + 1) * win);
                    for (int r = wh * win; r < r_end; ++r) {
                        for (int c = ww * win; c < c_end; ++c) {
                            meta.window_index.push_back(frame_off + r * W + c);
                            ++cnt;
                        }
                    }
                    if (cnt > 0) {
                        meta.cu_window_seqlens.push_back(meta.cu_window_seqlens.back() + cnt);
                        meta.max_window_seqlen = std::max(meta.max_window_seqlen, cnt);
                    }
                }
            }

            // 3) Pixel shuffle gather index (merge_size x merge_size spatial blocks in raster order)
            const int bh_cnt = H / merge_size;
            const int bw_cnt = W / merge_size;
            for (int bh = 0; bh < bh_cnt; ++bh) {
                for (int bw = 0; bw < bw_cnt; ++bw) {
                    for (int mh = 0; mh < merge_size; ++mh) {
                        for (int mw = 0; mw < merge_size; ++mw) {
                            int r = bh * merge_size + mh;
                            int c = bw * merge_size + mw;
                            meta.pixel_shuffle_index.push_back(frame_off + r * W + c);
                        }
                    }
                }
            }
        }
        patch_offset += T * frame_hw;
    }

    // 4) Inverse window permutation & window-permuted 2D RoPE coordinates
    meta.reverse_index.resize((size_t)meta.total_patches);
    meta.rot_pos_ids.resize((size_t)meta.total_patches * 2);
    for (int i = 0; i < meta.total_patches; ++i) {
        int orig = meta.window_index[i];
        meta.reverse_index[orig] = i;
        meta.rot_pos_ids[(size_t)i * 2 + 0] = unperm_w[orig];
        meta.rot_pos_ids[(size_t)i * 2 + 1] = unperm_h[orig];
    }

    return meta;
}

MuseGlimmerExpandedPrompt expand_muse_glimmer_image_tokens(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<ProcessedImage>& images,
    int32_t image_token_id,
    int32_t image_start_token_id,
    int32_t image_end_token_id)
{
    MuseGlimmerExpandedPrompt out;
    if (images.empty()) {
        out.token_ids = prompt_ids;
        return out;
    }

    size_t extra = 0;
    for (const auto& img : images) extra += (size_t)img.num_merged_tokens + 2;
    out.token_ids.reserve(prompt_ids.size() + extra);
    out.vision_token_positions.reserve(extra);

    size_t img_idx = 0;
    const size_t n = prompt_ids.size();
    for (size_t i = 0; i < n; ++i) {
        const int32_t tok = prompt_ids[i];
        if (tok == image_token_id) {
            if (img_idx >= images.size()) {
                throw std::runtime_error(
                    "More <|patch|> placeholders in prompt than provided images");
            }
            const bool already_wrapped =
                (i > 0 && prompt_ids[i - 1] == image_start_token_id) &&
                (i + 1 < n && prompt_ids[i + 1] == image_end_token_id);
            if (!already_wrapped) {
                out.token_ids.push_back(image_start_token_id);
            }
            const int n_vis = images[img_idx].num_merged_tokens;
            for (int k = 0; k < n_vis; ++k) {
                out.vision_token_positions.push_back((int32_t)out.token_ids.size());
                out.token_ids.push_back(image_token_id);
            }
            if (!already_wrapped) {
                out.token_ids.push_back(image_end_token_id);
            }
            ++img_idx;
        } else {
            out.token_ids.push_back(tok);
        }
    }

    if (img_idx != images.size()) {
        throw std::runtime_error(
            "Image count (" + std::to_string(images.size()) +
            ") does not match <|patch|> placeholder count (" + std::to_string(img_idx) + ") in prompt");
    }
    return out;
}

} // namespace amperegen
