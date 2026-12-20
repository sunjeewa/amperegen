#pragma once
// Host-side NVFP4 dequantization for modelopt W4A16/NVFP4 (group-16) checkpoints.
//
// Checkpoint tensor layout per quantized linear (e.g. Muse-Glimmer-1.5-30B-NVFP4):
//   <name>.weight        U8       [out_dim, in_dim/2]   two E2M1 (FP4) values per byte:
//                                                       low nibble = even column,
//                                                       high nibble = odd column
//   <name>.weight_scale  F8_E4M3  [out_dim, in_dim/16]  per-group scale
//   <name>.weight_scale_2 F32     [1]                   per-tensor global scale
//
// Dequantized weight = e2m1(nibble) * e4m3(group_scale) * global_scale
//
// Pure C++ (no CUDA headers) so it is unit-testable in CPU-only builds.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace amperegen {

// E2M1 (FP4) nibble decode: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign.
inline float e2m1_nibble_to_float(uint8_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

namespace detail {

// 256-entry FP8 E4M3 (OCP: no inf, NaN = 0x7F/0xFF, max finite = 448) decode table.
struct E4M3DecodeTable {
    float v[256];
    E4M3DecodeTable() {
        for (int b = 0; b < 256; ++b) {
            const int e = (b >> 3) & 0xF;
            const int m = b & 0x7;
            float x;
            if (e == 0) {
                x = static_cast<float>(m) * 0.001953125f; // subnormal: m/8 * 2^-6 = m * 2^-9
            } else if (e == 15 && m == 7) {
                const uint32_t nan_bits = 0x7FC00000u;
                std::memcpy(&x, &nan_bits, sizeof(x));
            } else {
                const uint32_t bits = (static_cast<uint32_t>(e - 7 + 127) << 23) |
                                      (static_cast<uint32_t>(m) << 20);
                std::memcpy(&x, &bits, sizeof(x));
            }
            if (b & 0x80) {
                uint32_t xb;
                std::memcpy(&xb, &x, sizeof(xb));
                xb |= 0x80000000u;
                std::memcpy(&x, &xb, sizeof(x));
            }
            v[b] = x;
        }
    }
};

} // namespace detail

inline const float* nvfp4_e4m3_lut() {
    static const detail::E4M3DecodeTable table;
    return table.v;
}

inline float e4m3_byte_to_float(uint8_t b) {
    return nvfp4_e4m3_lut()[b];
}

// float32 -> bfloat16 bit pattern (round-to-nearest-even). Preserves NaN/Inf.
inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) { // NaN -> quiet NaN in bf16
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = ((u >> 16) & 1u) + 0x7FFFu;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

// Dequantize rows [row_begin, row_begin + row_count) of one NVFP4 tensor.
//   packed:      [out_dim, in_dim/2]  U8 (low nibble = even column)
//   scales:      [out_dim, in_dim/16] FP8 E4M3
//   global_scale: FP32 scalar (weight_scale_2)
//   out_bf16:    [row_count, in_dim]  bfloat16 bit patterns, row-major
// in_dim must be a multiple of 16.
inline void nvfp4_dequant_rows(
    const uint8_t* packed,
    const uint8_t* scales,
    float global_scale,
    size_t in_dim,
    size_t row_begin,
    size_t row_count,
    uint16_t* out_bf16
) {
    const size_t groups = in_dim / 16;
    const size_t packed_row_bytes = in_dim / 2;
    const float* lut = nvfp4_e4m3_lut();
    for (size_t r = 0; r < row_count; ++r) {
        const uint8_t* pr = packed + (row_begin + r) * packed_row_bytes;
        const uint8_t* sr = scales + (row_begin + r) * groups;
        uint16_t* orow = out_bf16 + r * in_dim;
        for (size_t g = 0; g < groups; ++g) {
            const float s = lut[sr[g]] * global_scale;
            const uint8_t* b = pr + g * 8;
            uint16_t* o = orow + g * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = b[j];
                o[2 * j]     = float_to_bf16_bits(e2m1_nibble_to_float(static_cast<uint8_t>(byte & 0xFu)) * s);
                o[2 * j + 1] = float_to_bf16_bits(e2m1_nibble_to_float(static_cast<uint8_t>(byte >> 4)) * s);
            }
        }
    }
}

} // namespace amperegen