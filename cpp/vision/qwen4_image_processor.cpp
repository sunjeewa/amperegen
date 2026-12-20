#include "vision/qwen4_image_processor.hpp"
#include "server/json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_FAILURE_USERMSG
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace amperegen {

namespace {

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

// Keys cubic filter (a = -0.5), matching PIL.Image.Resampling.BICUBIC and PyTorch bicubic.
inline float cubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) {
        return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    } else if (x < 2.0f) {
        return (((-0.5f * x + 2.5f) * x) - 4.0f) * x + 2.0f;
    }
    return 0.0f;
}

struct AxisCoeffs {
    int ksize = 0;
    std::vector<int> bounds;    // [dst_size * 2]: (xmin, count)
    std::vector<float> weights; // [dst_size * ksize]
};

AxisCoeffs build_bicubic_coeffs(int src_size, int dst_size) {
    AxisCoeffs out;
    double scale = (double)src_size / (double)dst_size;
    double filterscale = std::max(1.0, scale);
    double support = 2.0 * filterscale;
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
            float d = (float)(((xmin + j + 0.5) - center) * inv_fscale);
            float w = cubic_weight(d);
            wp[j] = w;
            wsum += w;
        }
        if (wsum > 0.0) {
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

// Separable antialiased bicubic resize of RGB uint8 [src_h, src_w, 3] -> float [dst_h, dst_w, 3] in [0, 255].
std::vector<float> resize_rgb_bicubic(
    const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h)
{
    std::vector<float> dst((size_t)dst_h * dst_w * 3);
    if (src_w == dst_w && src_h == dst_h) {
        size_t n = (size_t)src_w * src_h * 3;
        for (size_t i = 0; i < n; ++i) dst[i] = (float)src[i];
        return dst;
    }

    // Horizontal pass: [src_h, dst_w, 3]
    AxisCoeffs cx = build_bicubic_coeffs(src_w, dst_w);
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

    // Vertical pass: [dst_h, dst_w, 3]
    AxisCoeffs cy = build_bicubic_coeffs(src_h, dst_h);
    for (int y = 0; y < dst_h; ++y) {
        int ymin = cy.bounds[y * 2 + 0];
        int cnt  = cy.bounds[y * 2 + 1];
        const float* wp = cy.weights.data() + (size_t)y * cy.ksize;
        float* drow = dst.data() + (size_t)y * dst_w * 3;
        std::memset(drow, 0, (size_t)dst_w * 3 * sizeof(float));
        for (int j = 0; j < cnt; ++j) {
            float w = wp[j];
            const float* trow = tmp.data() + (size_t)(ymin + j) * dst_w * 3;
            for (int i = 0; i < dst_w * 3; ++i) {
                drow[i] += w * trow[i];
            }
        }
        for (int i = 0; i < dst_w * 3; ++i) {
            drow[i] = std::clamp(drow[i], 0.0f, 255.0f);
        }
    }
    return dst;
}

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

Qwen4ImageConfig Qwen4ImageConfig::load_from_dir(const std::string& model_dir, int max_pixels_override) {
    Qwen4ImageConfig cfg;
    namespace fs = std::filesystem;

    // 1) Read preprocessor_config.json if available
    std::string pp_path = (fs::path(model_dir) / "preprocessor_config.json").string();
    std::string pp_raw = read_file_str(pp_path);
    if (!pp_raw.empty()) {
        try {
            Json j = Json::parse(pp_raw);
            if (j.contains("patch_size") && j.at("patch_size").is_number())
                cfg.patch_size = (int)j.at("patch_size").as_int();
            if (j.contains("temporal_patch_size") && j.at("temporal_patch_size").is_number())
                cfg.temporal_patch_size = (int)j.at("temporal_patch_size").as_int();
            if (j.contains("merge_size") && j.at("merge_size").is_number())
                cfg.merge_size = (int)j.at("merge_size").as_int();
            if (j.contains("size") && j.at("size").is_object()) {
                const auto& sz = j.at("size");
                if (sz.contains("shortest_edge") && sz.at("shortest_edge").is_number())
                    cfg.min_pixels = (int)sz.at("shortest_edge").as_int();
                if (sz.contains("longest_edge") && sz.at("longest_edge").is_number()) {
                    // Cap default max_pixels at 2048x2048 (4096 visual tokens) unless overridden via CLI
                    int le = (int)sz.at("longest_edge").as_int();
                    cfg.max_pixels = std::min(le, 4194304);
                }
            }
            if (j.contains("min_pixels") && j.at("min_pixels").is_number())
                cfg.min_pixels = (int)j.at("min_pixels").as_int();
            if (j.contains("max_pixels") && j.at("max_pixels").is_number())
                cfg.max_pixels = std::min((int)j.at("max_pixels").as_int(), 4194304);
            if (j.contains("image_mean") && j.at("image_mean").is_array() && j.at("image_mean").as_array().size() == 3) {
                for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)j.at("image_mean").as_array()[c].as_double();
            }
            if (j.contains("image_std") && j.at("image_std").is_array() && j.at("image_std").as_array().size() == 3) {
                for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)j.at("image_std").as_array()[c].as_double();
            }
        } catch (...) {
            // Keep clean defaults if preprocessor_config.json is malformed
        }
    }

    // 2) Read token IDs & vision_config from config.json if available
    std::string cfg_path = (fs::path(model_dir) / "config.json").string();
    std::string cfg_raw = read_file_str(cfg_path);
    if (!cfg_raw.empty()) {
        try {
            Json j = Json::parse(cfg_raw);
            if (j.contains("image_token_id") && j.at("image_token_id").is_number())
                cfg.image_token_id = (int32_t)j.at("image_token_id").as_int();
            if (j.contains("vision_start_token_id") && j.at("vision_start_token_id").is_number())
                cfg.vision_start_token_id = (int32_t)j.at("vision_start_token_id").as_int();
            if (j.contains("vision_end_token_id") && j.at("vision_end_token_id").is_number())
                cfg.vision_end_token_id = (int32_t)j.at("vision_end_token_id").as_int();
            if (j.contains("vision_config") && j.at("vision_config").is_object()) {
                const auto& vc = j.at("vision_config");
                if (vc.contains("patch_size") && vc.at("patch_size").is_number())
                    cfg.patch_size = (int)vc.at("patch_size").as_int();
                if (vc.contains("temporal_patch_size") && vc.at("temporal_patch_size").is_number())
                    cfg.temporal_patch_size = (int)vc.at("temporal_patch_size").as_int();
                if (vc.contains("spatial_merge_size") && vc.at("spatial_merge_size").is_number())
                    cfg.merge_size = (int)vc.at("spatial_merge_size").as_int();
                if (vc.contains("num_position_embeddings") && vc.at("num_position_embeddings").is_number())
                    cfg.num_position_embeddings = (int)vc.at("num_position_embeddings").as_int();
            }
        } catch (...) {
        }
    }

    if (max_pixels_override > 0) {
        cfg.max_pixels = std::max(cfg.min_pixels, max_pixels_override);
    }
    return cfg;
}

std::pair<int, int> qwen4_smart_resize(
    int height, int width, int factor, int min_pixels, int max_pixels)
{
    if (height <= 0 || width <= 0 || factor <= 0) {
        throw std::runtime_error("Invalid image dimensions for smart_resize");
    }
    double aspect = (double)std::max(height, width) / (double)std::min(height, width);
    if (aspect > 200.0) {
        throw std::runtime_error("Image aspect ratio exceeds 200:1 limit");
    }
    int64_t h_bar = (int64_t)std::nearbyint((double)height / (double)factor) * factor;
    int64_t w_bar = (int64_t)std::nearbyint((double)width / (double)factor) * factor;
    if (h_bar * w_bar > (int64_t)max_pixels) {
        double beta = std::sqrt(((double)height * (double)width) / (double)max_pixels);
        h_bar = std::max<int64_t>(factor, (int64_t)std::floor((double)height / beta / (double)factor) * factor);
        w_bar = std::max<int64_t>(factor, (int64_t)std::floor((double)width / beta / (double)factor) * factor);
    } else if (h_bar * w_bar < (int64_t)min_pixels) {
        double beta = std::sqrt((double)min_pixels / ((double)height * (double)width));
        h_bar = (int64_t)std::ceil((double)height * beta / (double)factor) * factor;
        w_bar = (int64_t)std::ceil((double)width * beta / (double)factor) * factor;
    }
    if (h_bar < factor) h_bar = factor;
    if (w_bar < factor) w_bar = factor;
    return {(int)h_bar, (int)w_bar};
}

std::vector<uint8_t> decode_base64(const std::string& b64) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        int8_t d = T[c];
        if (d == -2) break; // '=' padding
        if (d < 0) {
            throw std::runtime_error("Invalid Base64 character in image payload");
        }
        val = (val << 6) | (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

std::vector<uint8_t> decode_image_data_uri(const std::string& url) {
    if (url.rfind("data:", 0) != 0) {
        throw std::runtime_error(
            "Only base64 data URIs (data:image/...;base64,...) are supported for image_url; "
            "remote HTTP URLs and local file paths are disabled over the API");
    }
    size_t comma = url.find(',');
    if (comma == std::string::npos) {
        throw std::runtime_error("Malformed image data URI (missing ',')");
    }
    std::string meta = url.substr(0, comma);
    if (meta.find(";base64") == std::string::npos) {
        throw std::runtime_error("Image data URI must be base64-encoded (;base64,)");
    }
    std::vector<uint8_t> raw = decode_base64(url.substr(comma + 1));
    if (raw.empty()) {
        throw std::runtime_error("Empty image payload in data URI");
    }
    return raw;
}

ProcessedImage preprocess_rgb_image(
    const uint8_t* rgb, int width, int height, const Qwen4ImageConfig& cfg)
{
    if (!rgb || width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid RGB image buffer");
    }
    auto [rh, rw] = qwen4_smart_resize(height, width, cfg.factor(), cfg.min_pixels, cfg.max_pixels);
    std::vector<float> resized = resize_rgb_bicubic(rgb, width, height, rw, rh);

    const int P = cfg.patch_size;
    const int T = cfg.temporal_patch_size;
    const int M = cfg.merge_size;
    const int grid_h = rh / P;
    const int grid_w = rw / P;
    const int num_patches = grid_h * grid_w;
    const int patch_dim = 3 * T * P * P;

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

    // Exact Qwen2VLImageProcessor.patchify order:
    //   [grid_h/M, grid_w/M, M, M, C=3, T=2, P=16, P=16]
    int patch_idx = 0;
    for (int bh = 0; bh < grid_h / M; ++bh) {
        for (int bw = 0; bw < grid_w / M; ++bw) {
            for (int mh = 0; mh < M; ++mh) {
                for (int mw = 0; mw < M; ++mw) {
                    const int py0 = (bh * M + mh) * P;
                    const int px0 = (bw * M + mw) * P;
                    uint16_t* dst = out.pixel_values_bf16.data() + (size_t)patch_idx * patch_dim;
                    for (int c = 0; c < 3; ++c) {
                        uint16_t* dst_c0 = dst + (size_t)c * T * P * P;
                        for (int ph = 0; ph < P; ++ph) {
                            const float* srow = resized.data() + (size_t)(py0 + ph) * rw * 3;
                            uint16_t* drow = dst_c0 + (size_t)ph * P;
                            for (int pw = 0; pw < P; ++pw) {
                                float v = srow[(px0 + pw) * 3 + c] * scale[c] + bias[c];
                                drow[pw] = f32_to_bf16_rn(v);
                            }
                        }
                        // Duplicate frame along temporal_patch_size (t = 1..T-1)
                        for (int t = 1; t < T; ++t) {
                            std::memcpy(dst_c0 + (size_t)t * P * P, dst_c0, (size_t)P * P * sizeof(uint16_t));
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return out;
}

void decode_image_bytes_to_rgb(
    const uint8_t* bytes, size_t len,
    std::vector<uint8_t>& out_rgb, int& out_width, int& out_height)
{
    if (!bytes || len == 0) {
        throw std::runtime_error("Empty encoded image buffer");
    }
    if (len > (size_t)INT32_MAX) {
        throw std::runtime_error("Encoded image exceeds 2 GiB limit");
    }
    int w = 0, h = 0, comp = 0;
    stbi_uc* rgb = stbi_load_from_memory(bytes, (int)len, &w, &h, &comp, 3);
    if (!rgb) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("Failed to decode image (PNG/JPEG/BMP/GIF supported): ") +
                                 (reason ? reason : "unknown error"));
    }
    if (w <= 0 || h <= 0 || (int64_t)w * (int64_t)h > 100000000LL) {
        stbi_image_free(rgb);
        throw std::runtime_error("Decoded image dimensions out of supported range");
    }
    out_width = w;
    out_height = h;
    out_rgb.assign(rgb, rgb + (size_t)w * (size_t)h * 3);
    stbi_image_free(rgb);
}

ProcessedImage preprocess_image_bytes(
    const uint8_t* bytes, size_t len, const Qwen4ImageConfig& cfg)
{
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    decode_image_bytes_to_rgb(bytes, len, rgb, w, h);
    return preprocess_rgb_image(rgb.data(), w, h, cfg);
}

ProcessedImage preprocess_image_file(const std::string& path, const Qwen4ImageConfig& cfg) {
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
        throw std::runtime_error("Failed to read image file: " + path);
    }
    return preprocess_image_bytes(buf.data(), buf.size(), cfg);
}

ProcessedImage preprocess_image_data_uri(const std::string& data_uri, const Qwen4ImageConfig& cfg) {
    std::vector<uint8_t> raw = decode_image_data_uri(data_uri);
    return preprocess_image_bytes(raw.data(), raw.size(), cfg);
}

VisionGridMeta compute_vision_grid_meta(
    const std::vector<ProcessedImage>& images,
    int num_grid_per_side,
    int merge_size)
{
    VisionGridMeta meta;
    meta.cu_seqlens.push_back(0);
    int total_p = 0;
    int total_m = 0;
    for (const auto& img : images) {
        total_p += img.num_patches;
        total_m += img.num_merged_tokens;
    }
    meta.total_patches = total_p;
    meta.total_merged_tokens = total_m;
    meta.interp_indices.resize((size_t)total_p * 4);
    meta.interp_weights.resize((size_t)total_p * 4);
    meta.rot_pos_ids.resize((size_t)total_p * 2);

    const int side = num_grid_per_side;
    const int M = merge_size;
    int p_cursor = 0;

    for (const auto& img : images) {
        const int T = img.grid_t;
        const int H = img.grid_h;
        const int W = img.grid_w;
        const int frame_len = H * W;
        meta.max_seqlen = std::max(meta.max_seqlen, frame_len);

        for (int t = 0; t < T; ++t) {
            meta.cu_seqlens.push_back(p_cursor + frame_len);
            for (int bh = 0; bh < H / M; ++bh) {
                for (int bw = 0; bw < W / M; ++bw) {
                    for (int mh = 0; mh < M; ++mh) {
                        for (int mw = 0; mw < M; ++mw) {
                            const int row = bh * M + mh;
                            const int col = bw * M + mw;

                            // 2D axial Vision RoPE coords (h, w)
                            meta.rot_pos_ids[(size_t)p_cursor * 2 + 0] = row;
                            meta.rot_pos_ids[(size_t)p_cursor * 2 + 1] = col;

                            // Bilinear align_corners=True taps into (side x side) pos_embed
                            float h_src = (H > 1) ? ((float)row * (float)(side - 1) / (float)(H - 1)) : 0.0f;
                            float w_src = (W > 1) ? ((float)col * (float)(side - 1) / (float)(W - 1)) : 0.0f;
                            int h0 = (int)std::floor(h_src);
                            int w0 = (int)std::floor(w_src);
                            int ht0 = std::clamp(h0, 0, side - 1);
                            int ht1 = std::clamp(h0 + 1, 0, side - 1);
                            int wt0 = std::clamp(w0, 0, side - 1);
                            int wt1 = std::clamp(w0 + 1, 0, side - 1);
                            float dh = std::clamp(h_src - (float)h0, 0.0f, 1.0f);
                            float dw = std::clamp(w_src - (float)w0, 0.0f, 1.0f);
                            float hw0 = 1.0f - dh;
                            float hw1 = dh;
                            float ww0 = 1.0f - dw;
                            float ww1 = dw;

                            int32_t* idx = meta.interp_indices.data() + (size_t)p_cursor * 4;
                            float* wt = meta.interp_weights.data() + (size_t)p_cursor * 4;
                            idx[0] = ht0 * side + wt0; wt[0] = hw0 * ww0;
                            idx[1] = ht0 * side + wt1; wt[1] = hw0 * ww1;
                            idx[2] = ht1 * side + wt0; wt[2] = hw1 * ww0;
                            idx[3] = ht1 * side + wt1; wt[3] = hw1 * ww1;
                            ++p_cursor;
                        }
                    }
                }
            }
        }
    }
    return meta;
}

ExpandedMultimodalPrompt expand_image_tokens_and_mrope(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<ProcessedImage>& images,
    int32_t image_token_id,
    int merge_size)
{
    // 1) Count image placeholders and expand each single <|image_pad|> into N_k copies
    size_t n_placeholders = 0;
    for (int32_t id : prompt_ids) {
        if (id == image_token_id) ++n_placeholders;
    }
    if (n_placeholders != images.size()) {
        throw std::runtime_error(
            "Image placeholder count (" + std::to_string(n_placeholders) +
            ") does not match number of provided images (" + std::to_string(images.size()) + ")");
    }

    size_t expanded_len = prompt_ids.size() - n_placeholders;
    size_t total_vis = 0;
    for (const auto& img : images) {
        expanded_len += (size_t)img.num_merged_tokens;
        total_vis += (size_t)img.num_merged_tokens;
    }

    ExpandedMultimodalPrompt out;
    out.token_ids.reserve(expanded_len);
    out.mrope_pos.reserve(expanded_len * 3);
    out.vision_token_positions.reserve(total_vis);

    size_t img_idx = 0;
    int32_t cur_pos = 0;
    int32_t max_pos = 0;

    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        int32_t tok = prompt_ids[i];
        if (tok != image_token_id) {
            out.token_ids.push_back(tok);
            out.mrope_pos.push_back(cur_pos);
            out.mrope_pos.push_back(cur_pos);
            out.mrope_pos.push_back(cur_pos);
            if (cur_pos > max_pos) max_pos = cur_pos;
            ++cur_pos;
        } else {
            const auto& img = images[img_idx++];
            const int llm_t = img.grid_t;
            const int llm_h = img.grid_h / merge_size;
            const int llm_w = img.grid_w / merge_size;
            int32_t block_max = cur_pos;
            for (int it = 0; it < llm_t; ++it) {
                for (int ih = 0; ih < llm_h; ++ih) {
                    for (int iw = 0; iw < llm_w; ++iw) {
                        int32_t pt = cur_pos + it;
                        int32_t ph = cur_pos + ih;
                        int32_t pw = cur_pos + iw;
                        out.vision_token_positions.push_back((int32_t)out.token_ids.size());
                        out.token_ids.push_back(image_token_id);
                        out.mrope_pos.push_back(pt);
                        out.mrope_pos.push_back(ph);
                        out.mrope_pos.push_back(pw);
                        block_max = std::max(block_max, std::max(pt, std::max(ph, pw)));
                    }
                }
            }
            if (block_max > max_pos) max_pos = block_max;
            cur_pos = block_max + 1;
        }
    }

    out.mrope_delta = out.token_ids.empty() ? 0 : (max_pos + 1 - (int32_t)out.token_ids.size());
    return out;
}

} // namespace amperegen
