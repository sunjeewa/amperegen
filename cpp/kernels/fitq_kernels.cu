// Native sm_80+ CUDA kernels for FITQ 2.0 (Fewest-Instruction Trellis Quantization).
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
// Apache-2.0 / CC-BY-4.0.
// Low-bit FITQ 2.0 hoisted lane-decoder patterns (fq0p5..fq1p5), Q2 SWAR IMAD fold
// (A + hi * 0xFFFFFFF1u), and SMEM bank-conflict padding adapted from
// tpurtell/sparkinfer-glmrt (https://github.com/tpurtell/sparkinfer-glmrt), Apache-2.0.

#include "kernels/fitq_kernels.cuh"
#include "kernels/blackwell_pdl.cuh"
#include "model/qwen4_config.hpp"
#include "runtime/cuda_utils.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace amperegen {

namespace {

constexpr size_t MAX_FITQ_SPLITK_TILES = 4096; // 16 KiB self-resetting deterministic Split-K arrival counters
int32_t* g_fitq_splitk_counters = nullptr;
std::mutex g_fitq_counters_mu;

int32_t* get_fitq_splitk_counters(cudaStream_t stream) {
    if (g_fitq_splitk_counters != nullptr) return g_fitq_splitk_counters;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_fitq_counters_mu);
    if (g_fitq_splitk_counters == nullptr) {
        CUDA_CHECK(cudaMalloc(&g_fitq_splitk_counters, MAX_FITQ_SPLITK_TILES * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(g_fitq_splitk_counters, 0, MAX_FITQ_SPLITK_TILES * sizeof(int32_t), stream));
    }
    return g_fitq_splitk_counters;
}

__device__ __forceinline__ void fitq_st_cg_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float4 fitq_ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr) : "memory");
    return v;
}

// ============================================================================
// Normative FITQ 2.0 Device Constants & 15-Code Bit-Exact Decoders (FORMAT.md §2)
// ============================================================================
// Pure register immediates (zero __constant__ memory -> avoids 4-way constant-cache
// replay when lane&3 indexes K0/K1 across threads in the same warp!).
__device__ __forceinline__ uint32_t fitq_k0(int idx) {
    return (idx == 0) ? 0xA4B0A0D3u : ((idx == 1) ? 0x56A38BFBu : ((idx == 2) ? 0x67BC822Du : 0xED744423u));
}

__device__ __forceinline__ uint32_t fitq_k1(int idx) {
    return (idx == 0) ? 0xCA260199u : ((idx == 1) ? 0xE0A3BAE7u : ((idx == 2) ? 0x30541CA5u : 0x6764AA37u));
}

// Q2 SWAR nibble-sum fold: (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) = A - 15 * hi in 1 IMAD.
// Adapted from tpurtell/sparkinfer-glmrt (Apache-2.0).
__device__ __forceinline__ uint32_t fitq_q2_fold(uint32_t A) {
    uint32_t hi = (A >> 4) & 0x0F0F0F0Fu;
    return A + hi * 0xFFFFFFF1u;
}

// Words per 16x16 tile for each FITQ 2.0 code ID (0..14; 15=plain8)
template <int CODE_ID>
__device__ __forceinline__ constexpr int fitq_tile_words() {
    if constexpr (CODE_ID == 0)  return 4;  // fq0p5
    if constexpr (CODE_ID == 1)  return 6;  // fq0p75
    if constexpr (CODE_ID == 2)  return 8;  // fq1
    if constexpr (CODE_ID == 3)  return 10; // fq1p25
    if constexpr (CODE_ID == 4)  return 12; // fq1p5
    if constexpr (CODE_ID == 5)  return 14; // fq1p75
    if constexpr (CODE_ID == 6)  return 16; // fq2
    if constexpr (CODE_ID == 7)  return 20; // fq2p5
    if constexpr (CODE_ID == 8)  return 24; // fq3   (16 + 8)
    if constexpr (CODE_ID == 9)  return 28; // fq3p5 (12 + 16)
    if constexpr (CODE_ID == 10) return 32; // fq4   (16 + 16)
    if constexpr (CODE_ID == 11) return 36; // fq4p5 (20 + 16)
    if constexpr (CODE_ID == 12) return 40; // fq5   (16 + 24)
    if constexpr (CODE_ID == 13) return 44; // fq5p5 (12 + 32)
    if constexpr (CODE_ID == 14) return 48; // fq6   (16 + 32)
    return 0;                               // plain8
}

// Tile stride inside SMEM (rounded up to multiple of 4 words = 16 bytes for aligned cp.async)
template <int CODE_ID>
__device__ __forceinline__ constexpr int fitq_tile_words_aligned() {
    constexpr int W = fitq_tile_words<CODE_ID>();
    return (W + 3) & ~3;
}

// Words staged in SMEM per k32 step (2 tiles of 16x16, or 16x32 bytes = 128 u32 for plain8)
template <int CODE_ID>
__device__ __forceinline__ constexpr int fitq_stage_words() {
    if constexpr (CODE_ID == 15) return 128; // 16 rows * 32 bytes / 4
    else return 2 * fitq_tile_words_aligned<CODE_ID>();
}

// Signed-int8 centre c_s8 (FORMAT.md §2.2):
//   Codes 0..11 have q <= 57 <= 127 (no XOR, c_s8 = centre).
//   Codes 12..14 (fq5, fq5p5, fq6) and 15 (plain8) apply q ^ 0x80 (c_s8 = centre - 128).
template <int CODE_ID>
__device__ __forceinline__ constexpr float fitq_centre_s8() {
    if constexpr (CODE_ID == 0)  return   1.5f;  // fq0p5
    if constexpr (CODE_ID == 1)  return   1.0f;  // fq0p75
    if constexpr (CODE_ID == 2)  return   7.5f;  // fq1
    if constexpr (CODE_ID == 3)  return  15.0f;  // fq1p25
    if constexpr (CODE_ID == 4)  return  15.0f;  // fq1p5
    if constexpr (CODE_ID == 5)  return  15.0f;  // fq1p75
    if constexpr (CODE_ID == 6)  return  22.5f;  // fq2
    if constexpr (CODE_ID == 7)  return  22.5f;  // fq2p5
    if constexpr (CODE_ID == 8)  return  19.0f;  // fq3
    if constexpr (CODE_ID == 9)  return  21.0f;  // fq3p5
    if constexpr (CODE_ID == 10) return  28.5f;  // fq4
    if constexpr (CODE_ID == 11) return  28.5f;  // fq4p5
    if constexpr (CODE_ID == 12) return -13.5f;  // fq5   (114.5 - 128)
    if constexpr (CODE_ID == 13) return -30.5f;  // fq5p5 (97.5 - 128)
    if constexpr (CODE_ID == 14) return  -8.0f;  // fq6   (120.0 - 128)
    return 0.0f;                                 // plain8
}

__device__ __forceinline__ float fitq_centre_s8_runtime(uint8_t code_id) {
    static constexpr float kTab[16] = {
        1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
        19.0f, 21.0f, 28.5f, 28.5f, -13.5f, -30.5f, -8.0f, 0.0f
    };
    return kTab[code_id & 15u];
}

__device__ __forceinline__ float fitq_f16_bits_to_f32_dev(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_sigmoid_dev(float x) {
    float t;
    float hx = 0.5f * x;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hx));
    return fmaf(0.5f, t, 0.5f);
}

// Extract L-bit MSB-first circular window for step t from W_c words (B = 32 * W_c exact for all 15 codes on 256-tiles!).
template <int L, int KS_C, int W_C>
__device__ __forceinline__ uint32_t extract_fitq2_window(const uint32_t* __restrict__ w, int t) {
    constexpr int B = 32 * W_C;
    int sb = KS_C * (t + 1) - L;
    if (sb < 0) sb += B;
    int wi = sb >> 5;
    int bo = sb & 31;
    int wn = (wi + 1 == W_C) ? 0 : (wi + 1);
    uint32_t x = __funnelshift_l(w[wn], w[wi], bo);
    if constexpr (L == 24) x >>= 8;
    return x;
}

// Decode 4 packed signed-int8 weights at (dr in 0..15, dc_quad in 0..3) of a 16x16 FITQ 2.0 tile!
// All 15 codes use pure LUT-free 32-bit SWAR arithmetic (FORMAT.md §2.1 & §2.2).
// Codes 12..14 (fq5, fq5p5, fq6) return (q ^ 0x80808080u); codes 0..11 return q directly (<= 57).
template <int CODE_ID, bool WARP_LANE_T = false>
__device__ __forceinline__ uint32_t decode_fitq2_quad_s8(const uint32_t* __restrict__ w, int dr, int dc_quad) {
    if constexpr (CODE_ID == 0) {
        // fq0p5: V16_LIN, V=16, L=32, kS_c=8, W_c=4, step t = dr, q = dc_quad
        uint32_t st = extract_fitq2_window<32, 8, 4>(w, dr);
        uint32_t A = st * fitq_k0(dr & 3);
        return (A >> (2 * dc_quad)) & 0x03030303u;
    } else if constexpr (CODE_ID == 1) {
        // fq0p75: V16_TERN, V=16, L=32, kS_c=12, W_c=6, step t = dr, q = dc_quad
        uint32_t st = extract_fitq2_window<32, 12, 6>(w, dr);
        uint32_t A = st * fitq_k0(dr & 3);
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2 * dc_quad)) & 0x03030303u;
    } else if constexpr (CODE_ID == 2) {
        // fq1: U4_V8, V=8, L=32, kS_c=8, W_c=8, step t = dr*2 + (dc_quad>>1), q = dc_quad&1
        int t = (dr << 1) | (dc_quad >> 1);
        uint32_t st = extract_fitq2_window<32, 8, 8>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        return (dc_quad & 1) ? ((A >> 4) & 0x0F0F0F0Fu) : (A & 0x0F0F0F0Fu);
    } else if constexpr (CODE_ID == 3) {
        // fq1p25: Q2, V=8, L=32, kS_c=10, W_c=10
        int t = (dr << 1) | (dc_quad >> 1);
        uint32_t st = extract_fitq2_window<32, 10, 10>(w, t);
        uint32_t X = st * ((dc_quad & 1) ? fitq_k1(t & 3) : fitq_k0(t & 3));
        return fitq_q2_fold(X);
    } else if constexpr (CODE_ID == 4) {
        // fq1p5: Q2, V=8, L=32, kS_c=12, W_c=12
        int t = (dr << 1) | (dc_quad >> 1);
        uint32_t st = extract_fitq2_window<32, 12, 12>(w, t);
        uint32_t X = st * ((dc_quad & 1) ? fitq_k1(t & 3) : fitq_k0(t & 3));
        return fitq_q2_fold(X);
    } else if constexpr (CODE_ID == 5) {
        // fq1p75: Q2, V=4, L=32, kS_c=7, W_c=14
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 7, 14>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        return fitq_q2_fold(A);
    } else if constexpr (CODE_ID == 6) {
        // fq2: Q3, V=4, L=32, kS_c=8, W_c=16
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 8, 16>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        return fitq_q2_fold(A) + (B & 0x0F0F0F0Fu);
    } else if constexpr (CODE_ID == 7) {
        // fq2p5: Q3, V=4, L=32, kS_c=10, W_c=20
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 10, 20>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        return fitq_q2_fold(A) + (B & 0x0F0F0F0Fu);
    } else if constexpr (CODE_ID == 8) {
        // fq3: Q2+1f, V=4, L=32, kS_c=8, W_c=16, f=1 (W_f=8), sc=1, delta=8
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 8, 16>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t cv = fitq_q2_fold(A);
        uint32_t fv = (w[16 + (t >> 3)] >> (t & 7)) & 0x01010101u;
        return cv + (fv << 3);
    } else if constexpr (CODE_ID == 9) {
        // fq3p5: Q2+2f, V=4, L=24, kS_c=6, W_c=12, f=2 (W_f=16), sc=1, delta=4
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<24, 6, 12>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t cv = fitq_q2_fold(A);
        uint32_t fv = (w[12 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + (fv << 2);
    } else if constexpr (CODE_ID == 10) {
        // fq4: Q3+2f, V=4, L=32, kS_c=8, W_c=16, f=2 (W_f=16), sc=1, delta=4
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 8, 16>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        uint32_t cv = fitq_q2_fold(A) + (B & 0x0F0F0F0Fu);
        uint32_t fv = (w[16 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + (fv << 2);
    } else if constexpr (CODE_ID == 11) {
        // fq4p5: Q3+2f, V=4, L=32, kS_c=10, W_c=20, f=2 (W_f=16), sc=1, delta=4
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 10, 20>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        uint32_t cv = fitq_q2_fold(A) + (B & 0x0F0F0F0Fu);
        uint32_t fv = (w[20 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + (fv << 2);
    } else if constexpr (CODE_ID == 12) {
        // fq5: Q3+3f, V=4, L=32, kS_c=8, W_c=16, f=3 (W_f=24), sc=4, delta=7 -> XOR 0x80
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 8, 16>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        uint32_t cv = fitq_q2_fold(A) + (B & 0x0F0F0F0Fu);
        const uint32_t* wf = w + 16 + 3 * (t >> 3);
        const int s = t & 7;
        uint32_t fv;
        if constexpr (WARP_LANE_T) {
            // Warp-sync t = 8*g + s (s = lane & 7): 1 LDS + 1 shfl_up(3), 0 branches, 0 spills!
            // Lanes s=0..5 load wf[0],wf[0],wf[1],wf[1],wf[2],wf[2]; s=6 loads wf[0] and gets wf[1]
            // from lane s-3=3; s=7 loads wf[1] and gets wf[2] from lane s-3=4.
            const uint32_t u0 = wf[(s < 6) ? (s >> 1) : (s - 6)];
            const uint32_t u1 = __shfl_up_sync(0xFFFFFFFFu, u0, 3);
            const uint32_t sh0 = (s < 6) ? ((s & 1) * 3) : static_cast<uint32_t>(s);
            const uint32_t sh1 = 4u + static_cast<uint32_t>(s & 1);
            const uint32_t m0 = (s < 6) ? 0x07070707u : ((s == 6) ? 0x03030303u : 0x01010101u);
            const uint32_t a = u0 >> sh0;
            const uint32_t b = u1 >> sh1;
            fv = (((a ^ b) & m0) ^ b) & 0x07070707u;
        } else {
            if (s < 6) {
                fv = (wf[s >> 1] >> ((s & 1) * 3)) & 0x07070707u;
            } else {
                const int o = s - 6; // 0 for s=6, 1 for s=7
                uint32_t u0 = wf[o];
                uint32_t u1 = wf[o + 1];
                fv = ((u0 >> (6 + o)) & (o ? 0x01010101u : 0x03030303u)) |
                     ((u1 >> (4 + o)) & (o ? 0x06060606u : 0x04040404u));
            }
        }
        return ((cv << 2) + 7u * fv) ^ 0x80808080u;
    } else if constexpr (CODE_ID == 13) {
        // fq5p5: Q3+4f, V=4, L=24, kS_c=6, W_c=12, f=4 (W_f=32), sc=3, delta=4 -> XOR 0x80
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<24, 6, 12>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        uint32_t cv = fitq_q2_fold(A) + (B & 0x0F0F0F0Fu);
        uint32_t u = w[12 + (t >> 1)];
        uint32_t fv = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
        return (3u * cv + (fv << 2)) ^ 0x80808080u;
    } else {
        // fq6 (CODE_ID == 14): Q4+4f, V=4, L=32, kS_c=8, W_c=16, f=4 (W_f=32), sc=3, delta=4 -> XOR 0x80
        int t = (dr << 2) | dc_quad;
        uint32_t st = extract_fitq2_window<32, 8, 16>(w, t);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t B = st * fitq_k1(t & 3);
        uint32_t cv = fitq_q2_fold(A) + fitq_q2_fold(B);
        uint32_t u = w[16 + (t >> 1)];
        uint32_t fv = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
        return (3u * cv + (fv << 2)) ^ 0x80808080u;
    }
}

// ============================================================================
// Warp & Block Reduction + Sylvester FWHT Helpers
// ============================================================================
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float fwht_warp32(float v, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v;
}

// In-SMEM Sylvester FWHT on consecutive blocks of size rot_b (power of 2 <= len).
__device__ __forceinline__ void fwht_smem_blocks(float* s_buf, int len, int rot_b, int tid, int nthreads) {
    if (rot_b <= 1) return;
    int half_total = len >> 1;
    int mask_in_blk = (rot_b >> 1) - 1;
    int log_hb = __ffs(rot_b >> 1) - 1;
    for (int step = 1, log_s = 0; step < rot_b; step <<= 1, ++log_s) {
        int off_mask = step - 1;
        for (int p = tid; p < half_total; p += nthreads) {
            int blk = p >> log_hb;
            int lp  = p & mask_in_blk;
            int pair_grp = lp >> log_s;
            int off = lp & off_mask;
            int i0 = blk * rot_b + (pair_grp << (log_s + 1)) + off;
            int i1 = i0 + step;
            float a = s_buf[i0];
            float b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt = rsqrtf((float)rot_b);
    for (int i = tid; i < len; i += nthreads) {
        s_buf[i] *= inv_sqrt;
    }
    __syncthreads();
}

// Fast 128-lane inverse Hadamard + out_signs on 128 floats in s_y[0..127] -> BF16 or FP32 store.
// Safe to call from both 128-thread and 256-thread CTAs (all threads reach every __syncthreads()).
template <bool OUT_F32>
__device__ __forceinline__ void epilogue_rot_out_128_store(
    float* s_y, // [128]
    const uint32_t* __restrict__ out_signs,
    void* __restrict__ dst_row_void,
    int n_base,
    int N,
    int rot_out,
    int tid
) {
    const bool active = (tid < 128);
    int g_row = n_base + tid;
    float v = (active && g_row < N) ? s_y[tid] : 0.0f;
    if (rot_out > 1) {
        if (active) {
            #pragma unroll
            for (int step = 1; step < 32; step <<= 1) {
                if (step < rot_out) {
                    float o = __shfl_xor_sync(0xFFFFFFFFu, v, step);
                    v = (tid & step) ? (o - v) : (v + o);
                }
            }
        }
        if (rot_out >= 64) {
            __syncthreads();
            if (active) s_y[tid] = v;
            __syncthreads();
            if (active) {
                float o = s_y[tid ^ 32];
                v = (tid & 32) ? (o - v) : (v + o);
            }
            if (rot_out >= 128) {
                __syncthreads();
                if (active) s_y[tid] = v;
                __syncthreads();
                if (active) {
                    float o = s_y[tid ^ 64];
                    v = (tid & 64) ? (o - v) : (v + o);
                }
            }
        }
        if (active) {
            v *= rsqrtf((float)rot_out);
            if (g_row < N && out_signs && ((__ldg(out_signs + (g_row >> 5)) >> (g_row & 31)) & 1u)) {
                v = -v;
            }
        }
    }
    if (active && g_row < N) {
        if constexpr (OUT_F32) {
            static_cast<float*>(dst_row_void)[g_row] = v;
        } else {
            static_cast<__nv_bfloat16*>(dst_row_void)[g_row] = __float2bfloat16(v);
        }
    }
}

// Zero-barrier warp-per-row H_128 + out_signs epilogue (runs up to 8 rows in parallel across warps!).
// Supports rot_out == 128 and rot_out == 1 (covers 100% of Qwen4 / MTP / Vision / DFlash2 layers).
template <bool OUT_F32>
__device__ __forceinline__ void epilogue_warp_rot128_store(
    const float* s_y, // [128]
    const uint32_t* __restrict__ out_signs,
    void* __restrict__ dst_row_void,
    int n_base,
    int N,
    int rot_out,
    int lane
) {
    float v[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = s_y[(p << 5) + lane];
    if (rot_out == 128) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = fwht_warp32(v[p], lane);
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        constexpr float INV_SQRT_128 = 0.08838834764831844299f;
        v[0] = (a0 + a2) * INV_SQRT_128;
        v[1] = (a1 + a3) * INV_SQRT_128;
        v[2] = (a0 - a2) * INV_SQRT_128;
        v[3] = (a1 - a3) * INV_SQRT_128;
        const int blk4 = n_base >> 5;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (out_signs && ((__ldg(out_signs + blk4 + p) >> lane) & 1u)) v[p] = -v[p];
        }
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int g_row = n_base + (p << 5) + lane;
        if (g_row < N) {
            if constexpr (OUT_F32) {
                static_cast<float*>(dst_row_void)[g_row] = v[p];
            } else {
                static_cast<__nv_bfloat16*>(dst_row_void)[g_row] = __float2bfloat16(v[p]);
            }
        }
    }
}

__device__ __forceinline__ void epilogue_warp_rot128_store_bf16(
    const float* s_y, // [128]
    const uint32_t* __restrict__ out_signs,
    __nv_bfloat16* __restrict__ dst_row,
    int n_base,
    int N,
    int rot_out,
    int lane
) {
    epilogue_warp_rot128_store<false>(s_y, out_signs, static_cast<void*>(dst_row), n_base, N, rot_out, lane);
}

__device__ __forceinline__ void epilogue_warp_rot128_store_f32_weighted(
    const float* s_y, // [128]
    const uint32_t* __restrict__ out_signs,
    float* __restrict__ dst_row,
    float weight,
    int n_base,
    int N,
    int rot_out,
    int lane
) {
    float v[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = s_y[(p << 5) + lane];
    if (rot_out == 128) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = fwht_warp32(v[p], lane);
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        constexpr float INV_SQRT_128 = 0.08838834764831844299f;
        v[0] = (a0 + a2) * INV_SQRT_128;
        v[1] = (a1 + a3) * INV_SQRT_128;
        v[2] = (a0 - a2) * INV_SQRT_128;
        v[3] = (a1 - a3) * INV_SQRT_128;
        const int blk4 = n_base >> 5;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (out_signs && ((__ldg(out_signs + blk4 + p) >> lane) & 1u)) v[p] = -v[p];
        }
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int g_row = n_base + (p << 5) + lane;
        if (g_row < N) dst_row[g_row] = v[p] * weight;
    }
}

// ============================================================================
// 1. Fused R_in(x) + Normative Block-A8 Dynamic INT8 Quantization (FORMAT.md §4)
// ============================================================================

// Ultra-fast zero-SMEM, zero-barrier warp-per-128-block kernel for (rot_in == 128 || rot_in == 1) && b_a8 == 128!
// Handles 100% of Qwen4-35B-A3B, MTP, and rotated DFlash2 FITQ 2.0 layers!
template <typename InT, bool DO_ROT128>
__global__ void __launch_bounds__(256, 4)
fitq_rot128_quant_a8_b128_kernel(
    const InT* x_in,                      // [M, K] (PDL producer-written: no __restrict__)
    const uint32_t* __restrict__ in_signs,// [K / 32] or nullptr
    int8_t* __restrict__ a_i8_out,        // [M, K]
    float* __restrict__ act_scale_out,    // [M, K / 128]
    float* __restrict__ act_wsum_out,     // [M]
    int M,
    int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;  // 0..31
    const int n_blks = K >> 7;  // K / 128

    const InT* xrow = x_in + (size_t)m * K;
    int8_t* arow = a_i8_out + (size_t)m * K;
    float* srow = act_scale_out + (size_t)m * n_blks;

    __shared__ float s_wsum[8];
    float warp_wsum = 0.0f;

    pdl_wait();
    for (int blk = wid; blk < n_blks; blk += 8) {
        const int base = blk << 7; // blk * 128
        float v[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gi = base + (p << 5) + lane;
            float val;
            if constexpr (std::is_same<InT, float>::value) {
                val = xrow[gi];
            } else {
                val = __bfloat162float(xrow[gi]);
            }
            if constexpr (DO_ROT128) {
                if (in_signs && ((__ldg(in_signs + ((blk << 2) + p)) >> lane) & 1u)) {
                    val = -val;
                }
            }
            v[p] = val;
        }
        if constexpr (DO_ROT128) {
            // H_128 = H_4 (in registers) x H_32 (warp shuffle): 100% exact Sylvester H_128!
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                v[p] = fwht_warp32(v[p], lane);
            }
            float a0 = v[0] + v[1], a1 = v[0] - v[1];
            float a2 = v[2] + v[3], a3 = v[2] - v[3];
            constexpr float INV_SQRT_128 = 0.08838834764831844299f; // 1 / sqrt(128)
            v[0] = (a0 + a2) * INV_SQRT_128;
            v[1] = (a1 + a3) * INV_SQRT_128;
            v[2] = (a0 - a2) * INV_SQRT_128;
            v[3] = (a1 - a3) * INV_SQRT_128;
        }

        float lmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float amax = fmaxf(warp_reduce_max(lmax), 1e-8f);
        float s_inv = 127.0f / amax;
        float sc = amax / 127.0f;

        int32_t lsum = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int q = max(-127, min(127, __float2int_rn(v[p] * s_inv)));
            arow[base + (p << 5) + lane] = static_cast<int8_t>(q);
            lsum += q;
        }
        int32_t bsum = warp_reduce_sum_i32(lsum);
        if (lane == 0) {
            srow[blk] = sc;
            warp_wsum += sc * static_cast<float>(bsum);
        }
    }

    if (lane == 0) s_wsum[wid] = warp_wsum;
    __syncthreads();
    pdl_trigger_secondary();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        act_wsum_out[m] = tot;
    }
}

// General single-pass SMEM kernel for arbitrary power-of-2 rot_in and b_a8 with K <= 8192 (or chunked if K > 8192).
template <typename InT>
__global__ void __launch_bounds__(256)
fitq_rot_in_quant_a8_general_kernel(
    const InT* __restrict__ x_in,
    const uint32_t* __restrict__ in_signs,
    int8_t* __restrict__ a_i8_out,
    float* __restrict__ act_scale_out,
    float* __restrict__ act_wsum_out,
    int M,
    int K,
    int rot_in,
    int b_a8
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;

    extern __shared__ float s_x[]; // [chunk_len] floats
    __shared__ float s_rmax[8];
    __shared__ int32_t s_rsum[8];

    const int n_blks = K / b_a8;
    const InT* xrow = x_in + (size_t)m * K;
    int8_t* arow = a_i8_out + (size_t)m * K;
    float* srow = act_scale_out + (size_t)m * n_blks;

    // Whole-token A8 (b_a8 == K) with K > 8192 needs two passes over chunks;
    // otherwise chunk = max(rot_in, b_a8) <= 8192 handles each independent group in 1 pass!
    const int chunk = (K <= 8192) ? K : max(rot_in, b_a8);

    if (b_a8 == K && K > 8192) {
        // Rare two-pass whole-token fallback for huge K > 8192
        float gmax = 0.0f;
        for (int base = 0; base < K; base += chunk) {
            int len = min(chunk, K - base);
            for (int i = tid; i < len; i += 256) {
                int gi = base + i;
                float v;
                if constexpr (std::is_same<InT, float>::value) v = xrow[gi];
                else v = __bfloat162float(xrow[gi]);
                if (rot_in > 1 && in_signs && ((in_signs[gi >> 5] >> (gi & 31)) & 1u)) v = -v;
                s_x[i] = v;
            }
            __syncthreads();
            if (rot_in > 1) fwht_smem_blocks(s_x, len, rot_in, tid, 256);
            for (int i = tid; i < len; i += 256) gmax = fmaxf(gmax, fabsf(s_x[i]));
            __syncthreads();
        }
        float wmax = warp_reduce_max(gmax);
        if ((tid & 31) == 0) s_rmax[tid >> 5] = wmax;
        __syncthreads();
        if (tid < 8) wmax = s_rmax[tid];
        for (int o = 4; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, o));
        if (tid == 0) s_rmax[0] = fmaxf(wmax, 1e-8f);
        __syncthreads();
        float amax = s_rmax[0];
        float s_inv = 127.0f / amax;
        float sc = amax / 127.0f;

        int32_t lsum = 0;
        for (int base = 0; base < K; base += chunk) {
            int len = min(chunk, K - base);
            for (int i = tid; i < len; i += 256) {
                int gi = base + i;
                float v;
                if constexpr (std::is_same<InT, float>::value) v = xrow[gi];
                else v = __bfloat162float(xrow[gi]);
                if (rot_in > 1 && in_signs && ((in_signs[gi >> 5] >> (gi & 31)) & 1u)) v = -v;
                s_x[i] = v;
            }
            __syncthreads();
            if (rot_in > 1) fwht_smem_blocks(s_x, len, rot_in, tid, 256);
            for (int i = tid; i < len; i += 256) {
                int q = max(-127, min(127, __float2int_rn(s_x[i] * s_inv)));
                arow[base + i] = static_cast<int8_t>(q);
                lsum += q;
            }
            __syncthreads();
        }
        int32_t wsum_i = warp_reduce_sum_i32(lsum);
        if ((tid & 31) == 0) s_rsum[tid >> 5] = wsum_i;
        __syncthreads();
        if (tid == 0) {
            int32_t tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_rsum[w];
            srow[0] = sc;
            act_wsum_out[m] = sc * static_cast<float>(tot);
        }
        return;
    }

    float total_wsum = 0.0f;
    for (int base = 0; base < K; base += chunk) {
        int len = min(chunk, K - base);
        for (int i = tid; i < len; i += 256) {
            int gi = base + i;
            float v;
            if constexpr (std::is_same<InT, float>::value) v = xrow[gi];
            else v = __bfloat162float(xrow[gi]);
            if (rot_in > 1 && in_signs && ((in_signs[gi >> 5] >> (gi & 31)) & 1u)) v = -v;
            s_x[i] = v;
        }
        __syncthreads();
        if (rot_in > 1) fwht_smem_blocks(s_x, len, rot_in, tid, 256);

        int local_blks = len / b_a8;
        int blk0 = base / b_a8;
        for (int lb = 0; lb < local_blks; ++lb) {
            int off = lb * b_a8;
            float lmax = 0.0f;
            for (int i = tid; i < b_a8; i += 256) {
                lmax = fmaxf(lmax, fabsf(s_x[off + i]));
            }
            float wmax = warp_reduce_max(lmax);
            if ((tid & 31) == 0) s_rmax[tid >> 5] = wmax;
            __syncthreads();
            if (tid == 0) {
                float mx = 0.0f;
                for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_rmax[w]);
                s_rmax[0] = fmaxf(mx, 1e-8f);
            }
            __syncthreads();
            float amax = s_rmax[0];
            float s_inv = 127.0f / amax;
            float sc = amax / 127.0f;

            int32_t lsum = 0;
            for (int i = tid; i < b_a8; i += 256) {
                int q = max(-127, min(127, __float2int_rn(s_x[off + i] * s_inv)));
                arow[base + off + i] = static_cast<int8_t>(q);
                lsum += q;
            }
            int32_t wsum_i = warp_reduce_sum_i32(lsum);
            if ((tid & 31) == 0) s_rsum[tid >> 5] = wsum_i;
            __syncthreads();
            if (tid == 0) {
                int32_t tot = 0;
                for (int w = 0; w < 8; ++w) tot += s_rsum[w];
                srow[blk0 + lb] = sc;
                total_wsum += sc * static_cast<float>(tot);
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        act_wsum_out[m] = total_wsum;
    }
}

// ============================================================================
// 2. cp.async Tile Loader (input_major [K/16, N/16, W]) & INT8 Tensor Core MMA
// ============================================================================
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3
) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Issue cp.async loads for one 16x32 block (2 input-major 16x16 tiles: kt0 = kb/16 and kt1 = kt0+1).
// Uses 16-byte cp.async.cg when W % 4 == 0, and 8-byte cp.async.ca when W % 4 == 2 (fq0p75/fq1p25/fq1p75).
template <int CODE_ID>
__device__ __forceinline__ void issue_fitq2_tile_k32_nocommit(
    const void* __restrict__ w_data,
    uint32_t* __restrict__ s_w,
    int row_tile,
    int kb,
    int N,
    int K,
    int lane
) {
    const int n_tiles = N >> 4;
    if (row_tile >= n_tiles) return;

    if constexpr (CODE_ID == 15) {
        // plain8: [N, K] uint8 row-major, 16 rows x 32 bytes = 32 x 16B chunks (1 per lane!)
        const uint8_t* u8 = static_cast<const uint8_t*>(w_data);
        int dr = lane >> 1;      // 0..15
        int half = lane & 1;     // 0 or 1 (bytes 0..15 or 16..31)
        int k_off = kb + (half << 4);
        uint32_t* dst = s_w + (dr << 3) + (half << 2);
        if (k_off + 16 <= K) {
            const uint8_t* src = u8 + (size_t)(row_tile * 16 + dr) * K + k_off;
            cp_async_16(dst, src);
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0x80808080u;
        }
    } else {
        constexpr int W = fitq_tile_words<CODE_ID>();
        constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
        const uint32_t* streams = static_cast<const uint32_t*>(w_data);
        const int kt0 = kb >> 4;
        const int kt1 = kt0 + 1;
        const int k_tiles = K >> 4;
        const uint32_t* t0 = streams + ((size_t)kt0 * n_tiles + row_tile) * W;
        const uint32_t* t1 = (kt1 < k_tiles) ? (streams + ((size_t)kt1 * n_tiles + row_tile) * W) : nullptr;

        if constexpr ((W & 3) == 0) {
            constexpr int C16 = W >> 2; // 1..12 chunks of 16 bytes per tile
            if (lane < C16) {
                cp_async_16(s_w + (lane << 2), t0 + (lane << 2));
            } else if (t1 != nullptr && lane < 2 * C16) {
                int j = lane - C16;
                cp_async_16(s_w + WA + (j << 2), t1 + (j << 2));
            }
        } else {
            // W is even but not multiple of 4 (W = 6, 10, 14) -> 8-byte aligned cp.async.ca!
            constexpr int C8 = W >> 1; // 3, 5, or 7 chunks of 8 bytes per tile
            if (lane < C8) {
                cp_async_8(s_w + (lane << 1), t0 + (lane << 1));
            } else if (t1 != nullptr && lane < 2 * C8) {
                int j = lane - C8;
                cp_async_8(s_w + WA + (j << 1), t1 + (j << 1));
            }
        }
    }
}

template <int CODE_ID>
__device__ __forceinline__ void decode_fitq2_tile_k32_smem(
    const uint32_t* __restrict__ s_w,
    int row_tile,
    int kb,
    int N,
    int K,
    int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if (row_tile * 16 >= N) {
        a0 = a1 = a2 = a3 = 0u;
        return;
    }
    const int gid = lane >> 2;   // 0..7
    const int tgrp = lane & 3;   // 0..3
    const bool has_t1 = (kb + 16 < K);

    if constexpr (CODE_ID == 15) {
        // plain8: u8 ^ 0x80 -> signed int8
        a0 = s_w[(gid << 3) + tgrp] ^ 0x80808080u;
        a1 = s_w[((gid + 8) << 3) + tgrp] ^ 0x80808080u;
        a2 = has_t1 ? (s_w[(gid << 3) + 4 + tgrp] ^ 0x80808080u) : 0u;
        a3 = has_t1 ? (s_w[((gid + 8) << 3) + 4 + tgrp] ^ 0x80808080u) : 0u;
    } else {
        constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
        a0 = decode_fitq2_quad_s8<CODE_ID, true>(s_w, gid, tgrp);
        a1 = decode_fitq2_quad_s8<CODE_ID, true>(s_w, gid + 8, tgrp);
        a2 = has_t1 ? decode_fitq2_quad_s8<CODE_ID, true>(s_w + WA, gid, tgrp) : 0u;
        a3 = has_t1 ? decode_fitq2_quad_s8<CODE_ID, true>(s_w + WA, gid + 8, tgrp) : 0u;
    }
}

// Primary Multi-Buffered cp.async FITQ 2.0 GEMM kernel with exact block-A8 FP32 rescaling,
// 0-bank-conflict s_a (48B stride), zero-barrier warp-parallel H_128 epilogue, and fused
// deterministic 128B-coalesced float4 Split-K reduction!
//   WARPS=8, NI=1 -> BN=128 (256 threads/CTA, 1x 16-row tile per warp, 8 rows parallel H_128!)
//   - BM=8  (NM=1): decode & C=1 verify (3-stage cp.async weight pipeline for packed codes!)
//   - BM=32 (NM=4): C=4 verify / medium-M (<= 64 regs -> 4 CTAs/SM = 2x higher occupancy!)
//   - BM=64 (NM=8): C=8 verify / M=33..64 single-pass (halves weight reads across GDN/QSA/lm_head!)
template <int CODE_ID, int BM, int WARPS, int NI, bool OUT_F32 = false, bool SUB_K16 = false>
__global__ void __launch_bounds__(WARPS * 32, (BM == 8) ? ((CODE_ID < 12) ? 4 : 1) : ((BM == 32) ? 3 : 2))
fitq_gemm_m16n8k32_kernel(
    // PDL producer-written inputs: no __restrict__ (coherent loads after pdl_wait()).
    const int8_t* a_i8,                     // [M, K]
    const float* act_scale,                 // [M, n_a8_blks]
    const float* act_wsum,                  // [M]
    const void* __restrict__ w_data,
    const float* __restrict__ s_row_eff,    // [N]
    const uint32_t* __restrict__ out_signs, // [ceil(N/32)] or nullptr
    void* __restrict__ Y_void,              // [M, ld_y] BF16 or FP32
    float* __restrict__ d_splitk_buf,       // optional Split-K partial buffer
    int32_t* __restrict__ splitk_counters,  // optional persistent self-resetting arrival counters
    int M,
    int N,
    int K,
    int ld_y,
    int rot_out,
    int b_a8,
    int split_k
) {
    static_assert(WARPS == 8 && NI == 1, "fitq_gemm_m16n8k32_kernel expects WARPS=8, NI=1 (BN=128)");
    constexpr int NM = BM / 8; // 1 for BM=8, 4 for BM=32, 8 for BM=64
    constexpr int BN = WARPS * NI * 16; // 128
    constexpr int THREADS = WARPS * 32; // 256
    constexpr int STAGE_W = fitq_stage_words<CODE_ID>();
    // Full 4-stage cp.async on all packed codes (cid 0..13 fit 4 CTAs/SM <= 45 KB; fq6 fits 3 CTAs/SM <= 37 KB @ 80 regs)
    constexpr int W_STAGES = (BM == 8 && CODE_ID < 15) ? 4 : 2;

    const int n_base = blockIdx.x * BN;
    const int m_base = blockIdx.y * BM;
    if (n_base >= N || m_base >= M) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;

    const int n_a8_blks = K / b_a8;
    const int blk_unit = (b_a8 > 32) ? b_a8 : 32;

    int k_start = 0, k_end = K;
    if (split_k > 1) {
        int n_units = (K + blk_unit - 1) / blk_unit;
        int kz = blockIdx.z;
        int u0 = (n_units * kz) / split_k;
        int u1 = (n_units * (kz + 1)) / split_k;
        k_start = u0 * blk_unit;
        k_end = min(K, u1 * blk_unit);
    }

    union __align__(16) SharedBuf {
        struct {
            __align__(16) uint32_t s_w[WARPS][W_STAGES][STAGE_W];
            // 12 u32 (48B) stride -> 0-way SMEM bank conflicts across gid=0..7, tgrp=0..3!
            __align__(16) uint32_t s_a[(BM > 8) ? 3 : 1][(BM > 8) ? BM : 1][12];
        } kloop;
        float s_ep[8][128];
    };
    __shared__ SharedBuf sh;

    int32_t acc_blk[NM][4];
    float   acc_f32[NM][4];
    #pragma unroll
    for (int mi = 0; mi < NM; ++mi) {
        acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
        acc_f32[mi][0] = acc_f32[mi][1] = acc_f32[mi][2] = acc_f32[mi][3] = 0.0f;
    }

    auto flush_a8_block = [&](int blk_idx) {
        #pragma unroll
        for (int mi = 0; mi < NM; ++mi) {
            int gm0 = m_base + mi * 8 + tgrp * 2;
            int gm1 = gm0 + 1;
            float sc0 = (gm0 < M) ? act_scale[(size_t)gm0 * n_a8_blks + blk_idx] : 0.0f;
            float sc1 = (gm1 < M) ? act_scale[(size_t)gm1 * n_a8_blks + blk_idx] : 0.0f;
            acc_f32[mi][0] = fmaf(static_cast<float>(acc_blk[mi][0]), sc0, acc_f32[mi][0]);
            acc_f32[mi][1] = fmaf(static_cast<float>(acc_blk[mi][1]), sc1, acc_f32[mi][1]);
            acc_f32[mi][2] = fmaf(static_cast<float>(acc_blk[mi][2]), sc0, acc_f32[mi][2]);
            acc_f32[mi][3] = fmaf(static_cast<float>(acc_blk[mi][3]), sc1, acc_f32[mi][3]);
            acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
        }
    };

    const int row_tile = (n_base >> 4) + wid;
    const int n_tiles = N >> 4;
    const bool valid_n = (row_tile < n_tiles);
    const int k4 = K >> 2;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);

    // Precompute pre-stepped packed weight cp.async pointer once before the K-loop!
    constexpr int W_CODE = (CODE_ID < 15) ? fitq_tile_words<CODE_ID>() : 1;
    constexpr int WA_CODE = (CODE_ID < 15) ? fitq_tile_words_aligned<CODE_ID>() : 1;
    constexpr bool W_A4 = ((W_CODE & 3) == 0);
    constexpr int C_CODE = W_A4 ? (W_CODE >> 2) : (W_CODE >> 1);
    const bool ld_t1 = (lane >= C_CODE);
    const int ld_j = ld_t1 ? (lane - C_CODE) : lane;
    const int w_smem_off = (ld_t1 ? WA_CODE : 0) + (W_A4 ? (ld_j << 2) : (ld_j << 1));
    const bool ld_w_lane = (CODE_ID < 15) && valid_n && (lane < 2 * C_CODE);
    const size_t w_g_step = (size_t)2 * (size_t)n_tiles * (size_t)W_CODE;
    const uint32_t* w_g_ptr = (CODE_ID < 15)
        ? (static_cast<const uint32_t*>(w_data)
           + (((size_t)(k_start >> 4) + (ld_t1 ? 1 : 0)) * (size_t)n_tiles + (size_t)row_tile) * (size_t)W_CODE
           + (W_A4 ? (ld_j << 2) : (ld_j << 1)))
        : nullptr;
    const int k_tiles = K >> 4;

    auto issue_w_step = [&](uint32_t* s_w_dst, int kb) {
        if constexpr (CODE_ID == 15) {
            issue_fitq2_tile_k32_nocommit<15>(w_data, s_w_dst, row_tile, kb, N, K, lane);
        } else {
            if (ld_w_lane && (!ld_t1 || ((kb >> 4) + 1 < k_tiles))) {
                if constexpr (W_A4) cp_async_16(s_w_dst + w_smem_off, w_g_ptr);
                else                cp_async_8 (s_w_dst + w_smem_off, w_g_ptr);
            }
            w_g_ptr += w_g_step;
        }
    };

    pdl_wait();
    if (k_start < k_end) {
        if constexpr (BM == 8) {
            const int gm = m_base + gid;
            const bool valid_m = (gm < M);
            const uint32_t* a_row = valid_m ? (a_u32 + (size_t)gm * k4) : nullptr;
            const int n_steps = (k_end - k_start + 31) >> 5;

            #pragma unroll
            for (int s = 0; s < W_STAGES - 1; ++s) {
                if (s < n_steps) {
                    issue_w_step(sh.kloop.s_w[wid][s], k_start + (s << 5));
                    asm volatile("cp.async.commit_group;\n");
                }
            }
            int bi = k_start / b_a8;
            for (int step = 0; step < n_steps; ++step) {
                const int kb = k_start + (step << 5);
                const int st = step & (W_STAGES - 1);
                const int pf_step = step + (W_STAGES - 1);
                if (pf_step < n_steps) {
                    issue_w_step(sh.kloop.s_w[wid][pf_step & (W_STAGES - 1)], k_start + (pf_step << 5));
                    asm volatile("cp.async.commit_group;\n");
                    if constexpr (W_STAGES == 4) asm volatile("cp.async.wait_group 3;\n");
                    else asm volatile("cp.async.wait_group 1;\n");
                } else {
                    if constexpr (W_STAGES == 4) {
                        int rem_pf = n_steps - 1 - step;
                        if (rem_pf == 2)      asm volatile("cp.async.wait_group 2;\n");
                        else if (rem_pf == 1) asm volatile("cp.async.wait_group 1;\n");
                        else                  asm volatile("cp.async.wait_group 0;\n");
                    } else {
                        asm volatile("cp.async.wait_group 0;\n");
                    }
                }
                __syncwarp();

                const int kb4 = kb >> 2;
                const int rem4 = min(8, k4 - kb4);
                uint32_t b0 = (valid_m && tgrp < rem4) ? a_row[kb4 + tgrp] : 0u;
                uint32_t b1 = (valid_m && (4 + tgrp) < rem4) ? a_row[kb4 + 4 + tgrp] : 0u;
                uint32_t a0, a1, a2, a3;
                decode_fitq2_tile_k32_smem<CODE_ID>(sh.kloop.s_w[wid][st], row_tile, kb, N, K, lane, a0, a1, a2, a3);
                if constexpr (SUB_K16) {
                    mma_s8_m16n8k32(a0, a1, 0u, 0u, b0, 0u, acc_blk[0][0], acc_blk[0][1], acc_blk[0][2], acc_blk[0][3]);
                    flush_a8_block(kb >> 4);
                    if (kb + 16 < k_end) {
                        mma_s8_m16n8k32(0u, 0u, a2, a3, 0u, b1, acc_blk[0][0], acc_blk[0][1], acc_blk[0][2], acc_blk[0][3]);
                        flush_a8_block((kb >> 4) + 1);
                    }
                } else {
                    mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1, acc_blk[0][0], acc_blk[0][1], acc_blk[0][2], acc_blk[0][3]);
                    if (((kb + 32) & (b_a8 - 1)) == 0 || kb + 32 >= k_end) {
                        flush_a8_block(bi++);
                    }
                }
            }
        } else {
            // BM == 32 or BM == 64: triple-buffered 0-bank-conflict s_a + ping-pong warp-private s_w (1 barrier/step!)
            auto load_a_tile = [&](int stage, int kb) {
                const int kb4 = kb >> 2;
                const int rem4 = min(8, k4 - kb4);
                // BM*2 chunks of 16 bytes (64 for BM=32, 128 for BM=64) <= 256 threads: single branch, zero loop!
                if (tid < BM * 2) {
                    int lm = tid >> 1;
                    int half = tid & 1;
                    int gm = m_base + lm;
                    uint32_t* dst = &sh.kloop.s_a[stage][lm][half << 2];
                    const bool ok = (gm < M && (half << 2) + 4 <= rem4);
                    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                    const void* gmem = ok ? (a_u32 + (size_t)gm * k4 + kb4 + (half << 2)) : a_u32;
                    const int src_bytes = ok ? 16 : 0;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                 :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
                }
            };

            load_a_tile(0, k_start);
            issue_w_step(sh.kloop.s_w[wid][0], k_start);
            asm volatile("cp.async.commit_group;\n");

            int st_a = 0, st_w = 0;
            int bi = k_start / b_a8;
            for (int kb = k_start; kb < k_end; kb += 32) {
                int next_sa = (st_a == 2) ? 0 : (st_a + 1);
                if (kb + 32 < k_end) {
                    load_a_tile(next_sa, kb + 32);
                    issue_w_step(sh.kloop.s_w[wid][st_w ^ 1], kb + 32);
                    asm volatile("cp.async.commit_group;\n");
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();

                uint32_t a0, a1, a2, a3;
                decode_fitq2_tile_k32_smem<CODE_ID>(sh.kloop.s_w[wid][st_w], row_tile, kb, N, K, lane, a0, a1, a2, a3);
                #pragma unroll
                for (int mi = 0; mi < NM; ++mi) {
                    uint32_t b0 = sh.kloop.s_a[st_a][mi * 8 + gid][tgrp];
                    uint32_t b1 = sh.kloop.s_a[st_a][mi * 8 + gid][4 + tgrp];
                    if constexpr (SUB_K16) {
                        int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_s8_m16n8k32(a0, a1, 0u, 0u, b0, 0u, t0, t1, t2, t3);
                        int gm0 = m_base + mi * 8 + tgrp * 2, gm1 = gm0 + 1;
                        float sc0 = (gm0 < M) ? act_scale[(size_t)gm0 * n_a8_blks + (kb >> 4)] : 0.0f;
                        float sc1 = (gm1 < M) ? act_scale[(size_t)gm1 * n_a8_blks + (kb >> 4)] : 0.0f;
                        acc_f32[mi][0] = fmaf((float)t0, sc0, acc_f32[mi][0]);
                        acc_f32[mi][1] = fmaf((float)t1, sc1, acc_f32[mi][1]);
                        acc_f32[mi][2] = fmaf((float)t2, sc0, acc_f32[mi][2]);
                        acc_f32[mi][3] = fmaf((float)t3, sc1, acc_f32[mi][3]);
                        if (kb + 16 < k_end) {
                            t0 = t1 = t2 = t3 = 0;
                            mma_s8_m16n8k32(0u, 0u, a2, a3, 0u, b1, t0, t1, t2, t3);
                            sc0 = (gm0 < M) ? act_scale[(size_t)gm0 * n_a8_blks + (kb >> 4) + 1] : 0.0f;
                            sc1 = (gm1 < M) ? act_scale[(size_t)gm1 * n_a8_blks + (kb >> 4) + 1] : 0.0f;
                            acc_f32[mi][0] = fmaf((float)t0, sc0, acc_f32[mi][0]);
                            acc_f32[mi][1] = fmaf((float)t1, sc1, acc_f32[mi][1]);
                            acc_f32[mi][2] = fmaf((float)t2, sc0, acc_f32[mi][2]);
                            acc_f32[mi][3] = fmaf((float)t3, sc1, acc_f32[mi][3]);
                        }
                    } else {
                        mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1,
                                        acc_blk[mi][0], acc_blk[mi][1], acc_blk[mi][2], acc_blk[mi][3]);
                    }
                }
                if constexpr (!SUB_K16) {
                    if (((kb + 32) & (b_a8 - 1)) == 0 || kb + 32 >= k_end) {
                        flush_a8_block(bi++);
                    }
                }
                st_a = next_sa;
                st_w ^= 1;
            }
        }
    }

    if (split_k > 1) {
        if (splitk_counters != nullptr) {
            // Fused deterministic Split-K: 100% 128B-coalesced float4 partials + self-resetting barrier!
            const int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
            float4* tile_buf = reinterpret_cast<float4*>(d_splitk_buf)
                             + (size_t)tile_id * (size_t)split_k * (size_t)(NM * THREADS);
            #pragma unroll
            for (int mi = 0; mi < NM; ++mi) {
                const size_t off = ((size_t)blockIdx.z * NM + mi) * THREADS + tid;
                fitq_st_cg_f4(tile_buf + off, make_float4(acc_f32[mi][0], acc_f32[mi][1], acc_f32[mi][2], acc_f32[mi][3]));
            }
            __threadfence();
            __syncthreads();

            __shared__ int s_is_last;
            if (tid == 0) {
                const int prev = atomicAdd(&splitk_counters[tile_id], 1);
                const int is_last = (prev == split_k - 1) ? 1 : 0;
                if (is_last) atomicExch(&splitk_counters[tile_id], 0);
                s_is_last = is_last;
            }
            __syncthreads();
            if (!s_is_last) {
                pdl_trigger_secondary();
                return;
            }

            #pragma unroll
            for (int mi = 0; mi < NM; ++mi) {
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < split_k; ++s) {
                    const size_t off = ((size_t)s * NM + mi) * THREADS + tid;
                    const float4 v = fitq_ld_cg_f4(tile_buf + off);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                acc_f32[mi][0] = sum.x;
                acc_f32[mi][1] = sum.y;
                acc_f32[mi][2] = sum.z;
                acc_f32[mi][3] = sum.w;
            }
        } else {
            // Unfused fallback (only if first launch happens mid-CUDA-graph capture before warmup)
            const int kz = blockIdx.z;
            float* dst_base = d_splitk_buf + ((size_t)kz * M) * N;
            int r0 = n_base + wid * 16 + gid;
            int r1 = r0 + 8;
            #pragma unroll
            for (int mi = 0; mi < NM; ++mi) {
                int m0 = m_base + mi * 8 + tgrp * 2;
                int m1 = m0 + 1;
                if (r0 < N) {
                    if (m0 < M) dst_base[(size_t)m0 * N + r0] = acc_f32[mi][0];
                    if (m1 < M) dst_base[(size_t)m1 * N + r0] = acc_f32[mi][1];
                }
                if (r1 < N) {
                    if (m0 < M) dst_base[(size_t)m0 * N + r1] = acc_f32[mi][2];
                    if (m1 < M) dst_base[(size_t)m1 * N + r1] = acc_f32[mi][3];
                }
            }
            pdl_trigger_secondary();
            return;
        }
    }

    constexpr float C_S8 = fitq_centre_s8<CODE_ID>();
    if (rot_out <= 1) {
        pdl_trigger_secondary();
        int r0 = n_base + wid * 16 + gid;
        int r1 = r0 + 8;
        float sr0 = (r0 < N) ? __ldg(s_row_eff + r0) : 0.0f;
        float sr1 = (r1 < N) ? __ldg(s_row_eff + r1) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < NM; ++mi) {
            int m0 = m_base + mi * 8 + tgrp * 2;
            int m1 = m0 + 1;
            if (m0 < M) {
                float sub0 = (C_S8 != 0.0f) ? (C_S8 * act_wsum[m0]) : 0.0f;
                if (r0 < N) {
                    float v = (acc_f32[mi][0] - sub0) * sr0;
                    if constexpr (OUT_F32) static_cast<float*>(Y_void)[(size_t)m0 * ld_y + r0] = v;
                    else static_cast<__nv_bfloat16*>(Y_void)[(size_t)m0 * ld_y + r0] = __float2bfloat16(v);
                }
                if (r1 < N) {
                    float v = (acc_f32[mi][2] - sub0) * sr1;
                    if constexpr (OUT_F32) static_cast<float*>(Y_void)[(size_t)m0 * ld_y + r1] = v;
                    else static_cast<__nv_bfloat16*>(Y_void)[(size_t)m0 * ld_y + r1] = __float2bfloat16(v);
                }
            }
            if (m1 < M) {
                float sub1 = (C_S8 != 0.0f) ? (C_S8 * act_wsum[m1]) : 0.0f;
                if (r0 < N) {
                    float v = (acc_f32[mi][1] - sub1) * sr0;
                    if constexpr (OUT_F32) static_cast<float*>(Y_void)[(size_t)m1 * ld_y + r0] = v;
                    else static_cast<__nv_bfloat16*>(Y_void)[(size_t)m1 * ld_y + r0] = __float2bfloat16(v);
                }
                if (r1 < N) {
                    float v = (acc_f32[mi][3] - sub1) * sr1;
                    if constexpr (OUT_F32) static_cast<float*>(Y_void)[(size_t)m1 * ld_y + r1] = v;
                    else static_cast<__nv_bfloat16*>(Y_void)[(size_t)m1 * ld_y + r1] = __float2bfloat16(v);
                }
            }
        }
        return;
    }

    // Fused rot_out epilogue (BN==128, WARPS=8): zero-barrier 8-warp parallel H_128 for rot_out==128!
    int lr0 = wid * 16 + gid;
    int lr1 = lr0 + 8;
    int r0 = n_base + lr0;
    int r1 = n_base + lr1;
    float sr0 = (r0 < N) ? __ldg(s_row_eff + r0) : 0.0f;
    float sr1 = (r1 < N) ? __ldg(s_row_eff + r1) : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < NM; ++mi) {
        int m_tile_base = m_base + mi * 8;
        if (m_tile_base >= M) break;
        int m_cnt = min(8, M - m_tile_base);
        __syncthreads();
        int lm0 = tgrp * 2;
        int lm1 = lm0 + 1;
        if (lm0 < m_cnt) {
            int gm0 = m_tile_base + lm0;
            float sub0 = (C_S8 != 0.0f) ? (C_S8 * act_wsum[gm0]) : 0.0f;
            sh.s_ep[lm0][lr0] = (acc_f32[mi][0] - sub0) * sr0;
            sh.s_ep[lm0][lr1] = (acc_f32[mi][2] - sub0) * sr1;
        }
        if (lm1 < m_cnt) {
            int gm1 = m_tile_base + lm1;
            float sub1 = (C_S8 != 0.0f) ? (C_S8 * act_wsum[gm1]) : 0.0f;
            sh.s_ep[lm1][lr0] = (acc_f32[mi][1] - sub1) * sr0;
            sh.s_ep[lm1][lr1] = (acc_f32[mi][3] - sub1) * sr1;
        }
        __syncthreads();
        if (rot_out == 128) {
            if (mi + 1 == NM || m_tile_base + 8 >= M) pdl_trigger_secondary();
            if (wid < m_cnt) {
                void* dst_row = OUT_F32
                    ? static_cast<void*>(static_cast<float*>(Y_void) + (size_t)(m_tile_base + wid) * ld_y)
                    : static_cast<void*>(static_cast<__nv_bfloat16*>(Y_void) + (size_t)(m_tile_base + wid) * ld_y);
                epilogue_warp_rot128_store<OUT_F32>(sh.s_ep[wid], out_signs, dst_row, n_base, N, 128, lane);
            }
        } else {
            for (int lm = 0; lm < m_cnt; ++lm) {
                if ((mi + 1 == NM || m_tile_base + 8 >= M) && lm + 1 == m_cnt) pdl_trigger_secondary();
                void* dst_row = OUT_F32
                    ? static_cast<void*>(static_cast<float*>(Y_void) + (size_t)(m_tile_base + lm) * ld_y)
                    : static_cast<void*>(static_cast<__nv_bfloat16*>(Y_void) + (size_t)(m_tile_base + lm) * ld_y);
                epilogue_rot_out_128_store<OUT_F32>(sh.s_ep[lm], out_signs, dst_row, n_base, N, rot_out, tid);
                __syncthreads();
            }
        }
    }
}

// Split-K reduction fallback (used only if splitk_counters unavailable mid-graph capture)
__global__ void __launch_bounds__(128)
fitq_splitk_reduce_epilogue_kernel(
    // PDL producer-written inputs: no __restrict__ (coherent loads after pdl_wait()).
    const float* splitk_buf,                // [split_k, M, N]
    const float* act_wsum,                  // [M]
    const float* __restrict__ s_row_eff,    // [N]
    const uint32_t* __restrict__ out_signs, // [ceil(N/32)] or nullptr
    __nv_bfloat16* __restrict__ Y,          // [M, ld_y]
    float c_s8,
    int M,
    int N,
    int ld_y,
    int rot_out,
    int split_k
) {
    int n_base = blockIdx.x * 128;
    int m = blockIdx.y;
    if (m >= M || n_base >= N) return;
    int tid = threadIdx.x;
    int r = n_base + tid;

    pdl_wait();
    __shared__ float s_y[128];
    float sum = 0.0f;
    if (r < N) {
        size_t stride = (size_t)M * N;
        size_t off = (size_t)m * N + r;
        for (int kz = 0; kz < split_k; ++kz) {
            sum += splitk_buf[(size_t)kz * stride + off];
        }
        float sub = (c_s8 != 0.0f) ? (c_s8 * act_wsum[m]) : 0.0f;
        sum = (sum - sub) * __ldg(s_row_eff + r);
    }
    s_y[tid] = sum;
    __syncthreads();
    pdl_trigger_secondary();
    epilogue_rot_out_128_store<false>(s_y, out_signs, Y + (size_t)m * ld_y, n_base, N, rot_out, tid);
}

// Code-ID dispatch helper for fitq_gemm_m16n8k32_kernel
template <int CODE_ID>
void launch_fitq_gemm_typed(
    const int8_t* a_i8,
    const float* act_scale,
    const float* act_wsum,
    const FitqLinearWeight& W,
    void* Y_void,
    float* d_splitk_buf,
    int M,
    int ld_y,
    size_t splitk_floats,
    bool out_f32,
    cudaStream_t stream
) {
    const int N = W.N;
    const int K = W.K;
    const int b_a8 = fitq_kernel_effective_b_a8(K, W.a8_block_size);
    const bool sub_k16 = (b_a8 == 16);

    if (out_f32) {
        dim3 grid((N + 127) / 128, (M + 7) / 8, 1);
        if (sub_k16) {
            launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 8, 8, 1, true, true>, grid, dim3(256), 0, stream,
                a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
                Y_void, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), M, N, K, ld_y, W.rot_out, b_a8, 1);
        } else {
            launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 8, 8, 1, true, false>, grid, dim3(256), 0, stream,
                a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
                Y_void, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), M, N, K, ld_y, W.rot_out, b_a8, 1);
        }
        return;
    }

    const int bm = (M <= 8) ? 8 : ((M <= 32 || sub_k16) ? 32 : 64);
    const int n_ctas = (N + 127) / 128;
    const int m_ctas = (M + bm - 1) / bm;
    const int base_ctas = n_ctas * m_ctas;

    // Fused deterministic Split-K for M <= 64 to saturate 126+ SMs across low/medium-N layers
    // (w_k/w_v N=512, w_index_qk N=640, w_out/w_o N=2048, w_z N=4096, w_qkv/w_q N=8192).
    const int blk_unit = (b_a8 > 32) ? b_a8 : 32;
    const int n_units = (K + blk_unit - 1) / blk_unit;
    int split_k = 1;
    int32_t* sk_counters = nullptr;
    if (d_splitk_buf != nullptr && M <= 64 && !sub_k16 && n_units >= 4 && base_ctas <= 64 && K >= 512) {
        sk_counters = get_fitq_splitk_counters(stream);
        const bool can_fuse = (sk_counters != nullptr &&
                               static_cast<size_t>(base_ctas) <= MAX_FITQ_SPLITK_TILES &&
                               (reinterpret_cast<uintptr_t>(d_splitk_buf) & 15u) == 0u);
        const size_t cap = (splitk_floats > 0) ? splitk_floats : 524288ULL;
        const size_t per_split_floats = can_fuse
            ? ((size_t)base_ctas * (size_t)bm * 128ULL)
            : ((size_t)M * (size_t)N);
        const int max_sk = (per_split_floats > 0) ? static_cast<int>(cap / per_split_floats) : 1;
        // Target >= 256 CTAs (2+ waves on 126-SM GPUs) with power-of-2 split_k for perfectly balanced K-slices!
        const int target_ctas = 256;
        int want_sk = (target_ctas + base_ctas - 1) / base_ctas;
        int k_cap = (base_ctas <= 8) ? std::min(16, n_units) : std::min(16, n_units / 2);
        int raw_sk = std::min(want_sk, std::min(max_sk, k_cap));
        // Round down to clean power-of-2 so power-of-2 K (2048/4096/8192) divides with zero straggler splits
        split_k = 1;
        while ((split_k << 1) <= raw_sk) split_k <<= 1;
        if (split_k < 2) {
            split_k = 1;
            sk_counters = nullptr;
        } else if (!can_fuse) {
            sk_counters = nullptr;
        }
    }

    dim3 grid(n_ctas, m_ctas, split_k);
    if (bm == 8) {
        if (sub_k16) {
            launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 8, 8, 1, false, true>, grid, dim3(256), 0, stream,
                a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
                Y_void, d_splitk_buf, sk_counters, M, N, K, ld_y, W.rot_out, b_a8, split_k);
        } else {
            launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 8, 8, 1, false, false>, grid, dim3(256), 0, stream,
                a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
                Y_void, d_splitk_buf, sk_counters, M, N, K, ld_y, W.rot_out, b_a8, split_k);
        }
    } else if (bm == 32) {
        if (sub_k16) {
            launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 32, 8, 1, false, true>, grid, dim3(256), 0, stream,
                a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
                Y_void, d_splitk_buf, sk_counters, M, N, K, ld_y, W.rot_out, b_a8, split_k);
        } else {
            launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 32, 8, 1, false, false>, grid, dim3(256), 0, stream,
                a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
                Y_void, d_splitk_buf, sk_counters, M, N, K, ld_y, W.rot_out, b_a8, split_k);
        }
    } else {
        launch_kernel_pdl(fitq_gemm_m16n8k32_kernel<CODE_ID, 64, 8, 1, false, false>, grid, dim3(256), 0, stream,
            a_i8, act_scale, act_wsum, W.data, W.s_row_eff, W.out_signs,
            Y_void, d_splitk_buf, sk_counters, M, N, K, ld_y, W.rot_out, b_a8, split_k);
    }

    if (split_k > 1 && sk_counters == nullptr) {
        dim3 rgrid((N + 127) / 128, M, 1);
        launch_kernel_pdl(fitq_splitk_reduce_epilogue_kernel, rgrid, dim3(128), 0, stream,
            d_splitk_buf, act_wsum, W.s_row_eff, W.out_signs,
            static_cast<__nv_bfloat16*>(Y_void), fitq_centre_s8<CODE_ID>(),
            M, N, ld_y, W.rot_out, split_k);
    }
}

#define FITQ2_DISPATCH_CODE(CID, FN, ...) \
    switch (CID) { \
        case 0:  FN<0>(__VA_ARGS__);  break; \
        case 1:  FN<1>(__VA_ARGS__);  break; \
        case 2:  FN<2>(__VA_ARGS__);  break; \
        case 3:  FN<3>(__VA_ARGS__);  break; \
        case 4:  FN<4>(__VA_ARGS__);  break; \
        case 5:  FN<5>(__VA_ARGS__);  break; \
        case 6:  FN<6>(__VA_ARGS__);  break; \
        case 7:  FN<7>(__VA_ARGS__);  break; \
        case 8:  FN<8>(__VA_ARGS__);  break; \
        case 9:  FN<9>(__VA_ARGS__);  break; \
        case 10: FN<10>(__VA_ARGS__); break; \
        case 11: FN<11>(__VA_ARGS__); break; \
        case 12: FN<12>(__VA_ARGS__); break; \
        case 13: FN<13>(__VA_ARGS__); break; \
        case 14: FN<14>(__VA_ARGS__); break; \
        case 15: FN<15>(__VA_ARGS__); break; \
        default: break; \
    }

// ============================================================================
// 3. Mixed-Code 256-Expert Qwen4 FITQ 2.0 Routed MoE (Decode + Grouped Prefill)
// ============================================================================

// Unified runtime Q4 tile decoder state (covers ALL 10 Q4 codes: cid 5..14 = fq1p75..fq6!).
// Every index, shift, mask, and K0/K1 multiplier is precomputed ONCE before the K-loop!
struct FitqQ4LaneState {
    int W;          // words per 16x16 tile (14..48)
    int WA;         // aligned SMEM stride per tile
    int C_chunks;   // cp.async chunks per tile (C16 if w_aligned4 else C8)
    bool w_aligned4;
    bool l24;
    bool is_f3;
    uint32_t k0, k1;
    uint32_t m_b0, m_b1;
    uint32_t f_mask;
    uint32_t sc, delta, xor_mask;
    int wi0, wn0, bo0, wi1, wn1, bo1;
    int wf0_idx, wf0_sh, wf1_idx, wf1_sh;
    int t0, t1;
    int W_c;
};

__device__ __forceinline__ FitqQ4LaneState make_fitq_q4_lane_state(uint8_t cid, int gid, int tgrp) {
    // cid in 5..14: fq1p75(5), fq2(6), fq2p5(7), fq3(8), fq3p5(9), fq4(10), fq4p5(11), fq5(12), fq5p5(13), fq6(14)
    static constexpr uint8_t kW[10]    = {14, 16, 20, 24, 28, 32, 36, 40, 44, 48};
    static constexpr uint8_t kWc[10]   = {14, 16, 20, 16, 12, 16, 20, 16, 12, 16};
    static constexpr uint8_t kKsc[10]  = { 7,  8, 10,  8,  6,  8, 10,  8,  6,  8};
    static constexpr uint8_t kL[10]    = {32, 32, 32, 32, 24, 32, 32, 32, 24, 32};
    static constexpr uint8_t kFb[10]   = { 0,  0,  0,  1,  2,  2,  2,  3,  4,  4};
    static constexpr uint8_t kQm[10]   = { 0,  1,  1,  0,  0,  1,  1,  1,  1,  2}; // 0=Q2, 1=Q3, 2=Q4
    static constexpr uint8_t kSc[10]   = { 1,  1,  1,  1,  1,  1,  1,  4,  3,  3};
    static constexpr uint8_t kDel[10]  = { 0,  0,  0,  8,  4,  4,  4,  7,  4,  4};

    const int idx = cid - 5;
    FitqQ4LaneState s;
    s.W = kW[idx];
    s.WA = (s.W + 3) & ~3;
    s.w_aligned4 = ((s.W & 3) == 0);
    s.C_chunks = s.w_aligned4 ? (s.W >> 2) : (s.W >> 1);
    s.W_c = kWc[idx];
    const int kS_c = kKsc[idx];
    const int L = kL[idx];
    const int f_bits = kFb[idx];
    const int qm = kQm[idx];
    s.l24 = (L == 24);
    s.is_f3 = (f_bits == 3);
    s.k0 = fitq_k0(tgrp);
    s.k1 = fitq_k1(tgrp);
    s.m_b0 = (qm >= 1) ? 0x0F0F0F0Fu : 0u;
    s.m_b1 = (qm == 2) ? 0x0F0F0F0Fu : 0u;
    s.sc = kSc[idx];
    s.delta = kDel[idx];
    s.xor_mask = (cid >= 12) ? 0x80808080u : 0u;

    const int B = 32 * s.W_c;
    s.t0 = (gid << 2) | tgrp;
    s.t1 = ((gid + 8) << 2) | tgrp;
    auto init_win = [&](int t, int& wi, int& wn, int& bo) {
        int sb = kS_c * (t + 1) - L;
        if (sb < 0) sb += B;
        wi = sb >> 5;
        bo = sb & 31;
        wn = (wi + 1 == s.W_c) ? 0 : (wi + 1);
    };
    init_win(s.t0, s.wi0, s.wn0, s.bo0);
    init_win(s.t1, s.wi1, s.wn1, s.bo1);

    if (f_bits == 0) {
        s.f_mask = 0u;
        s.wf0_idx = s.wf0_sh = s.wf1_idx = s.wf1_sh = 0;
    } else if (f_bits == 1) {
        s.f_mask = 0x01010101u;
        s.wf0_idx = s.W_c + (s.t0 >> 3); s.wf0_sh = s.t0 & 7;
        s.wf1_idx = s.W_c + (s.t1 >> 3); s.wf1_sh = s.t1 & 7;
    } else if (f_bits == 2) {
        s.f_mask = 0x03030303u;
        s.wf0_idx = s.W_c + (s.t0 >> 2); s.wf0_sh = (s.t0 & 3) << 1;
        s.wf1_idx = s.W_c + (s.t1 >> 2); s.wf1_sh = (s.t1 & 3) << 1;
    } else if (f_bits == 4) {
        s.f_mask = 0x0F0F0F0Fu;
        s.wf0_idx = s.W_c + (s.t0 >> 1); s.wf0_sh = (s.t0 & 1) << 2;
        s.wf1_idx = s.W_c + (s.t1 >> 1); s.wf1_sh = (s.t1 & 1) << 2;
    } else {
        s.f_mask = 0x07070707u;
        s.wf0_idx = s.wf0_sh = s.wf1_idx = s.wf1_sh = 0;
    }
    return s;
}

__device__ __forceinline__ void issue_fitq_q4_k32_nocommit(
    const FitqQ4LaneState& s,
    const uint32_t* __restrict__ streams,
    uint32_t* __restrict__ s_w,
    int row_tile,
    int kb,
    int n_tiles,
    int lane
) {
    const int kt0 = kb >> 4;
    const uint32_t* t0 = streams + ((size_t)kt0 * n_tiles + row_tile) * s.W;
    const uint32_t* t1 = t0 + (size_t)n_tiles * s.W;
    if (s.w_aligned4) {
        if (lane < s.C_chunks) {
            cp_async_16(s_w + (lane << 2), t0 + (lane << 2));
        } else if (lane < 2 * s.C_chunks) {
            int j = lane - s.C_chunks;
            cp_async_16(s_w + s.WA + (j << 2), t1 + (j << 2));
        }
    } else {
        if (lane < s.C_chunks) {
            cp_async_8(s_w + (lane << 1), t0 + (lane << 1));
        } else if (lane < 2 * s.C_chunks) {
            int j = lane - s.C_chunks;
            cp_async_8(s_w + s.WA + (j << 1), t1 + (j << 1));
        }
    }
}

__device__ __forceinline__ uint32_t decode_fitq_q4_quad_fast(
    const FitqQ4LaneState& s,
    const uint32_t* __restrict__ w,
    int wi, int wn, int bo, int wf_idx, int wf_sh, int t
) {
    uint32_t st = __funnelshift_l(w[wn], w[wi], bo);
    if (s.l24) st >>= 8;
    uint32_t A = st * s.k0;
    uint32_t B = st * s.k1;
    uint32_t cv = fitq_q2_fold(A) + (B & s.m_b0) + ((B >> 4) & s.m_b1);
    uint32_t fv;
    if (!s.is_f3) {
        fv = (s.f_mask != 0u) ? ((w[wf_idx] >> wf_sh) & s.f_mask) : 0u;
    } else {
        const uint32_t* wf = w + s.W_c + 3 * (t >> 3);
        const int sub = t & 7;
        const int iA = (sub < 6) ? (sub >> 1) : (sub - 6);
        const int iB = (sub == 6) ? 1 : 2;
        const int shA = (sub < 6) ? ((sub & 1) * 3) : sub;
        const int shB = (sub == 6) ? 4 : 5;
        const uint32_t mA = (sub < 6) ? 0x07070707u : ((sub == 6) ? 0x03030303u : 0x01010101u);
        const uint32_t mB = (sub < 6) ? 0u          : ((sub == 6) ? 0x04040404u : 0x06060606u);
        fv = ((wf[iA] >> shA) & mA) | ((wf[iB] >> shB) & mB);
    }
    return (s.sc * cv + s.delta * fv) ^ s.xor_mask;
}

__device__ __forceinline__ void decode_fitq_q4_k32_smem(
    const FitqQ4LaneState& s,
    const uint32_t* __restrict__ s_w,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t* w1 = s_w + s.WA;
    a0 = decode_fitq_q4_quad_fast(s, s_w, s.wi0, s.wn0, s.bo0, s.wf0_idx, s.wf0_sh, s.t0);
    a1 = decode_fitq_q4_quad_fast(s, s_w, s.wi1, s.wn1, s.bo1, s.wf1_idx, s.wf1_sh, s.t1);
    a2 = decode_fitq_q4_quad_fast(s, w1,  s.wi0, s.wn0, s.bo0, s.wf0_idx, s.wf0_sh, s.t0);
    a3 = decode_fitq_q4_quad_fast(s, w1,  s.wi1, s.wn1, s.bo1, s.wf1_idx, s.wf1_sh, s.t1);
}

// Unified hoisted low-bit lane decoder (cid 0..4 = fq0p5, fq0p75, fq1, fq1p25, fq1p5).
// All ring positions, shifts, and K0/K1 multipliers are hoisted out of the K-loop
// (adapted from tpurtell/sparkinfer-glmrt fitq2_lowbit.py, Apache-2.0).
struct FitqLowLaneState {
    int W;          // words per 16x16 tile (4, 6, 8, 10, 12)
    int WA;         // 16B-aligned SMEM stride per tile (4, 8, 8, 12, 12)
    int C_chunks;   // cp.async chunks per tile
    bool w_aligned4;
    uint8_t fam;    // 0=V16_LIN (fq0p5), 1=V16_TERN (fq0p75), 2=U4_V8 (fq1), 3=Q2 (fq1p25/fq1p5)
    uint32_t k0;
    uint32_t qmask;
    int qsh;
    int wi0, wn0, bo0, wi1, wn1, bo1;
};

__device__ __forceinline__ FitqLowLaneState make_fitq_low_lane_state(uint8_t cid, int gid, int tgrp) {
    static constexpr uint8_t kW[5]   = {4,  6,  8, 10, 12};
    static constexpr uint8_t kKsc[5] = {8, 12,  8, 10, 12};
    static constexpr uint8_t kFam[5] = {0,  1,  2,  3,  3};

    FitqLowLaneState s;
    s.W = kW[cid];
    s.WA = (s.W + 3) & ~3;
    s.w_aligned4 = ((s.W & 3) == 0);
    s.C_chunks = s.w_aligned4 ? (s.W >> 2) : (s.W >> 1);
    s.fam = kFam[cid];

    const int kS_c = kKsc[cid];
    const int B = 32 * s.W;
    const int t0 = (cid <= 1) ? gid : ((gid << 1) | (tgrp >> 1));
    const int t1 = (cid <= 1) ? (gid + 8) : (t0 + 16);
    // Both t0 and t1 share identical phase (t0 & 3 == t1 & 3) and quad selector!
    if (s.fam == 3) {
        s.k0 = (tgrp & 1) ? fitq_k1(t0 & 3) : fitq_k0(t0 & 3);
        s.qsh = 0;
        s.qmask = 0u;
    } else if (s.fam == 2) {
        s.k0 = fitq_k0(t0 & 3);
        s.qsh = (tgrp & 1) << 2;
        s.qmask = 0x0F0F0F0Fu;
    } else {
        s.k0 = fitq_k0(t0 & 3);
        s.qsh = tgrp << 1;
        s.qmask = 0x03030303u;
    }

    auto init_win = [&](int t, int& wi, int& wn, int& bo) {
        int sb = kS_c * (t + 1) - 32;
        if (sb < 0) sb += B;
        wi = sb >> 5;
        bo = sb & 31;
        wn = (wi + 1 == s.W) ? 0 : (wi + 1);
    };
    init_win(t0, s.wi0, s.wn0, s.bo0);
    init_win(t1, s.wi1, s.wn1, s.bo1);
    return s;
}

__device__ __forceinline__ void issue_fitq_low_k32_nocommit(
    const FitqLowLaneState& s,
    const uint32_t* __restrict__ streams,
    uint32_t* __restrict__ s_w,
    int row_tile,
    int kb,
    int n_tiles,
    int lane
) {
    const int kt0 = kb >> 4;
    const uint32_t* t0 = streams + ((size_t)kt0 * n_tiles + row_tile) * s.W;
    const uint32_t* t1 = t0 + (size_t)n_tiles * s.W;
    if (s.w_aligned4) {
        if (lane < s.C_chunks) {
            cp_async_16(s_w + (lane << 2), t0 + (lane << 2));
        } else if (lane < 2 * s.C_chunks) {
            int j = lane - s.C_chunks;
            cp_async_16(s_w + s.WA + (j << 2), t1 + (j << 2));
        }
    } else {
        if (lane < s.C_chunks) {
            cp_async_8(s_w + (lane << 1), t0 + (lane << 1));
        } else if (lane < 2 * s.C_chunks) {
            int j = lane - s.C_chunks;
            cp_async_8(s_w + s.WA + (j << 1), t1 + (j << 1));
        }
    }
}

__device__ __forceinline__ uint32_t decode_fitq_low_quad_fast(
    const FitqLowLaneState& s,
    const uint32_t* __restrict__ w,
    int wi, int wn, int bo
) {
    uint32_t st = __funnelshift_l(w[wn], w[wi], bo);
    uint32_t A = st * s.k0;
    if (s.fam == 3) {
        return fitq_q2_fold(A);
    } else if (s.fam == 1) {
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> s.qsh) & 0x03030303u;
    } else {
        return (A >> s.qsh) & s.qmask;
    }
}

__device__ __forceinline__ void decode_fitq_low_k32_smem(
    const FitqLowLaneState& s,
    const uint32_t* __restrict__ s_w,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t* w1 = s_w + s.WA;
    a0 = decode_fitq_low_quad_fast(s, s_w, s.wi0, s.wn0, s.bo0);
    a1 = decode_fitq_low_quad_fast(s, s_w, s.wi1, s.wn1, s.bo1);
    a2 = decode_fitq_low_quad_fast(s, w1,  s.wi0, s.wn0, s.bo0);
    a3 = decode_fitq_low_quad_fast(s, w1,  s.wi1, s.wn1, s.bo1);
}

// Exact-bounds compile-time FITQ 2.0 quad decoder for MoE (row_tile < N/16 and kb+16 < K guaranteed).
template <int CODE_ID>
__device__ __forceinline__ void decode_fitq2_tile_k32_smem_exact(
    const uint32_t* __restrict__ s_w,
    int gid,
    int tgrp,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
    const uint32_t* w1 = s_w + WA;
    a0 = decode_fitq2_quad_s8<CODE_ID, true>(s_w, gid, tgrp);
    a1 = decode_fitq2_quad_s8<CODE_ID, true>(s_w, gid + 8, tgrp);
    a2 = decode_fitq2_quad_s8<CODE_ID, true>(w1,  gid, tgrp);
    a3 = decode_fitq2_quad_s8<CODE_ID, true>(w1,  gid + 8, tgrp);
}

// Single-tile (NI=1) 4-stage cp.async K-loop for compile-time constant MoE codes cid in 5..10 (fq1p75..fq4)!
// Uses the existing 256 u32 warp-private buffer as 4 x 64 u32 stages (3 full K-steps in flight, wait_group 3!),
// pre-stepped pointer cp.async (3 instructions/step, zero 64-bit multiplies), zero dynamic decode branches,
// zero FitqQ4LaneState register overhead, and returns float4 by value (zero stack frame!).
template <int CODE_ID, int N, int K>
__device__ __forceinline__ float4 fitq2_moe_kloop_ni1_const(
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_row,
    const float* __restrict__ sc_row0,
    const float* __restrict__ sc_row1,
    uint32_t* __restrict__ s_w_flat, // 256 u32 = 4 stages x 64 u32
    int row_tile,
    int k_start,
    int k_end,
    int b_a8,
    int lane
) {
    constexpr int W = fitq_tile_words<CODE_ID>();
    constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
    static_assert(2 * WA <= 64, "4-stage 64-u32 pipeline requires 2*WA <= 64 (cid <= 10)");
    constexpr int N_TILES = N >> 4;
    constexpr bool W_A4 = ((W & 3) == 0);
    constexpr int C = W_A4 ? (W >> 2) : (W >> 1);
    constexpr size_t G_STEP = (size_t)2 * N_TILES * W;

    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    const bool ld_active = (lane < 2 * C);
    const bool ld_t1 = (lane >= C);
    const int ld_j = ld_t1 ? (lane - C) : lane;
    const int smem_off = (ld_t1 ? WA : 0) + (W_A4 ? (ld_j << 2) : (ld_j << 1));
    const uint32_t* g_ptr = static_cast<const uint32_t*>(w_data)
        + (((size_t)(k_start >> 4) + (ld_t1 ? 1 : 0)) * N_TILES + row_tile) * W
        + (W_A4 ? (ld_j << 2) : (ld_j << 1));

    const int n_steps = (k_end - k_start) >> 5;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        if (s < n_steps) {
            if (ld_active) {
                if constexpr (W_A4) cp_async_16(s_w_flat + (s << 6) + smem_off, g_ptr);
                else                cp_async_8 (s_w_flat + (s << 6) + smem_off, g_ptr);
            }
            g_ptr += G_STEP;
            asm volatile("cp.async.commit_group;\n");
        }
    }

    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    const uint32_t* a_cur = a_row ? (a_row + (k_start >> 2) + tgrp) : nullptr;
    int bi = k_start / b_a8;

    for (int step = 0; step < n_steps; ++step) {
        const int st = step & 3;
        if (step + 3 < n_steps) {
            const int pf_st = (step + 3) & 3;
            if (ld_active) {
                if constexpr (W_A4) cp_async_16(s_w_flat + (pf_st << 6) + smem_off, g_ptr);
                else                cp_async_8 (s_w_flat + (pf_st << 6) + smem_off, g_ptr);
            }
            g_ptr += G_STEP;
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 3;\n");
        } else {
            const int rem = n_steps - 1 - step;
            if (rem == 2)      asm volatile("cp.async.wait_group 2;\n");
            else if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
            else               asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();

        uint32_t b0 = a_cur ? __ldg(a_cur) : 0u;
        uint32_t b1 = a_cur ? __ldg(a_cur + 4) : 0u;
        if (a_cur) a_cur += 8;

        uint32_t a0, a1, a2, a3;
        decode_fitq2_tile_k32_smem_exact<CODE_ID>(s_w_flat + (st << 6), gid, tgrp, a0, a1, a2, a3);
        mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);

        if ((((k_start + ((step + 1) << 5))) & (b_a8 - 1)) == 0) {
            float s0 = sc_row0 ? __ldg(sc_row0 + bi) : 0.0f;
            float s1 = sc_row1 ? __ldg(sc_row1 + bi) : 0.0f;
            ++bi;
            f0 = fmaf(static_cast<float>(c0), s0, f0);
            f1 = fmaf(static_cast<float>(c1), s1, f1);
            f2 = fmaf(static_cast<float>(c2), s0, f2);
            f3 = fmaf(static_cast<float>(c3), s1, f3);
            c0 = c1 = c2 = c3 = 0;
        }
    }
    return make_float4(f0, f1, f2, f3);
}

// Single-tile (NI=1) 4-stage cp.async K-loop for low-bit codes cid in 0..4 (fq0p5..fq1p5)!
template <int N, int K>
__device__ __forceinline__ float4 fitq2_moe_kloop_ni1_low(
    uint8_t code_id,
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_row,
    const float* __restrict__ sc_row0,
    const float* __restrict__ sc_row1,
    uint32_t* __restrict__ s_w_flat, // 256 u32 = 4 stages x 64 u32 (2*WA <= 24)
    int row_tile,
    int k_start,
    int k_end,
    int b_a8,
    int lane
) {
    constexpr int N_TILES = N >> 4;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    const FitqLowLaneState ls = make_fitq_low_lane_state(code_id, gid, tgrp);
    const uint32_t* streams = static_cast<const uint32_t*>(w_data);
    const int n_steps = (k_end - k_start) >> 5;

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        if (s < n_steps) {
            issue_fitq_low_k32_nocommit(ls, streams, s_w_flat + (s << 6), row_tile, k_start + (s << 5), N_TILES, lane);
            asm volatile("cp.async.commit_group;\n");
        }
    }

    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    const uint32_t* a_cur = a_row ? (a_row + (k_start >> 2) + tgrp) : nullptr;
    int bi = k_start / b_a8;

    for (int step = 0; step < n_steps; ++step) {
        const int st = step & 3;
        if (step + 3 < n_steps) {
            const int pf_st = (step + 3) & 3;
            issue_fitq_low_k32_nocommit(
                ls, streams, s_w_flat + (pf_st << 6), row_tile, k_start + ((step + 3) << 5), N_TILES, lane);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 3;\n");
        } else {
            const int rem = n_steps - 1 - step;
            if (rem == 2)      asm volatile("cp.async.wait_group 2;\n");
            else if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
            else               asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();

        uint32_t b0 = a_cur ? __ldg(a_cur) : 0u;
        uint32_t b1 = a_cur ? __ldg(a_cur + 4) : 0u;
        if (a_cur) a_cur += 8;

        uint32_t a0, a1, a2, a3;
        decode_fitq_low_k32_smem(ls, s_w_flat + (st << 6), a0, a1, a2, a3);
        mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);

        if ((((k_start + ((step + 1) << 5))) & (b_a8 - 1)) == 0) {
            float s0 = sc_row0 ? __ldg(sc_row0 + bi) : 0.0f;
            float s1 = sc_row1 ? __ldg(sc_row1 + bi) : 0.0f;
            ++bi;
            f0 = fmaf(static_cast<float>(c0), s0, f0);
            f1 = fmaf(static_cast<float>(c1), s1, f1);
            f2 = fmaf(static_cast<float>(c2), s0, f2);
            f3 = fmaf(static_cast<float>(c3), s1, f3);
            c0 = c1 = c2 = c3 = 0;
        }
    }
    return make_float4(f0, f1, f2, f3);
}

// Out-of-line fallback for rare MoE codes cid in 11..15 (fq4p5, fq5, fq5p5, fq6, plain8).
// Returns float4 by value so callers keep 0 bytes stack frame and zero FitqQ4LaneState register bloat!
template <int N, int K>
__device__ __noinline__ float4 fitq2_moe_kloop_ni1_rare(
    uint8_t code_id,
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_row,
    const float* __restrict__ sc_row0,
    const float* __restrict__ sc_row1,
    uint32_t* __restrict__ s_w_flat, // 256 u32 = 2 stages x 128 u32
    int row_tile,
    int k_start,
    int k_end,
    int b_a8,
    int lane
) {
    constexpr int N_TILES = N >> 4;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    const uint32_t* a_cur = a_row ? (a_row + (k_start >> 2) + tgrp) : nullptr;
    int bi = k_start / b_a8;

    if (code_id == 15) {
        issue_fitq2_tile_k32_nocommit<15>(w_data, s_w_flat, row_tile, k_start, N, K, lane);
        asm volatile("cp.async.commit_group;\n");
        int st = 0;
        for (int kb = k_start; kb < k_end; kb += 32) {
            if (kb + 32 < k_end) {
                issue_fitq2_tile_k32_nocommit<15>(w_data, s_w_flat + ((st ^ 1) << 7), row_tile, kb + 32, N, K, lane);
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();
            uint32_t b0 = a_cur ? __ldg(a_cur) : 0u;
            uint32_t b1 = a_cur ? __ldg(a_cur + 4) : 0u;
            if (a_cur) a_cur += 8;
            uint32_t a0, a1, a2, a3;
            decode_fitq2_tile_k32_smem<15>(s_w_flat + (st << 7), row_tile, kb, N, K, lane, a0, a1, a2, a3);
            mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            if (((kb + 32) & (b_a8 - 1)) == 0) {
                float s0 = sc_row0 ? __ldg(sc_row0 + bi) : 0.0f;
                float s1 = sc_row1 ? __ldg(sc_row1 + bi) : 0.0f;
                ++bi;
                f0 = fmaf(static_cast<float>(c0), s0, f0);
                f1 = fmaf(static_cast<float>(c1), s1, f1);
                f2 = fmaf(static_cast<float>(c2), s0, f2);
                f3 = fmaf(static_cast<float>(c3), s1, f3);
                c0 = c1 = c2 = c3 = 0;
            }
            st ^= 1;
        }
        return make_float4(f0, f1, f2, f3);
    }

    const FitqQ4LaneState qs = make_fitq_q4_lane_state(code_id, gid, tgrp);
    const uint32_t* streams = static_cast<const uint32_t*>(w_data);
    issue_fitq_q4_k32_nocommit(qs, streams, s_w_flat, row_tile, k_start, N_TILES, lane);
    asm volatile("cp.async.commit_group;\n");
    int st = 0;
    for (int kb = k_start; kb < k_end; kb += 32) {
        if (kb + 32 < k_end) {
            issue_fitq_q4_k32_nocommit(qs, streams, s_w_flat + ((st ^ 1) << 7), row_tile, kb + 32, N_TILES, lane);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();
        uint32_t b0 = a_cur ? __ldg(a_cur) : 0u;
        uint32_t b1 = a_cur ? __ldg(a_cur + 4) : 0u;
        if (a_cur) a_cur += 8;
        uint32_t a0, a1, a2, a3;
        decode_fitq_q4_k32_smem(qs, s_w_flat + (st << 7), a0, a1, a2, a3);
        mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        if (((kb + 32) & (b_a8 - 1)) == 0) {
            float s0 = sc_row0 ? __ldg(sc_row0 + bi) : 0.0f;
            float s1 = sc_row1 ? __ldg(sc_row1 + bi) : 0.0f;
            ++bi;
            f0 = fmaf(static_cast<float>(c0), s0, f0);
            f1 = fmaf(static_cast<float>(c1), s1, f1);
            f2 = fmaf(static_cast<float>(c2), s0, f2);
            f3 = fmaf(static_cast<float>(c3), s1, f3);
            c0 = c1 = c2 = c3 = 0;
        }
        st ^= 1;
    }
    return make_float4(f0, f1, f2, f3);
}

// Single-tile (NI=1) multi-stage cp.async K-loop for compile-time constant high-rate MoE codes
// cid in 11..14 (fq4p5, fq5, fq5p5, fq6)!
// Uses 288 u32 warp-private SMEM:
//   - cid == 11 (fq4p5, 2*WA=72): 4 x 72 u32 = 288 u32 (3 full K-steps in flight, wait_group 3!)
//   - cid 12..14 (fq5..fq6, 2*WA<=96): 3 x 96 u32 = 288 u32 (2 full K-steps in flight, wait_group 2!)
template <int CODE_ID, int N, int K>
__device__ __forceinline__ float4 fitq2_moe_kloop_ni1_const_hi(
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_row,
    const float* __restrict__ sc_row0,
    const float* __restrict__ sc_row1,
    uint32_t* __restrict__ s_w_flat, // 288 u32
    int row_tile,
    int k_start,
    int k_end,
    int b_a8,
    int lane
) {
    constexpr int W = fitq_tile_words<CODE_ID>();
    constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
    static_assert(CODE_ID >= 11 && CODE_ID <= 14, "const_hi covers cid 11..14");
    constexpr int STAGES = (CODE_ID == 11) ? 4 : 3;
    constexpr int STAGE_STRIDE = (CODE_ID == 11) ? 72 : 96;
    static_assert(STAGES * STAGE_STRIDE <= 288 && 2 * WA <= STAGE_STRIDE && (W & 3) == 0 && (W >> 1) <= 32,
                  "const_hi pipeline invariants");
    constexpr int N_TILES = N >> 4;
    constexpr int C = W >> 2; // 9, 10, 11, 12 -> 2*C <= 24 <= 32
    constexpr size_t G_STEP = (size_t)2 * N_TILES * W;

    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    const bool ld_active = (lane < 2 * C);
    const bool ld_t1 = (lane >= C);
    const int ld_j = ld_t1 ? (lane - C) : lane;
    const int smem_off = (ld_t1 ? WA : 0) + (ld_j << 2);
    const uint32_t* g_ptr = static_cast<const uint32_t*>(w_data)
        + (((size_t)(k_start >> 4) + (ld_t1 ? 1 : 0)) * N_TILES + row_tile) * W
        + (ld_j << 2);

    const int n_steps = (k_end - k_start) >> 5;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_steps) {
            if (ld_active) {
                cp_async_16(s_w_flat + s * STAGE_STRIDE + smem_off, g_ptr);
            }
            g_ptr += G_STEP;
            asm volatile("cp.async.commit_group;\n");
        }
    }

    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    const uint32_t* a_cur = a_row ? (a_row + (k_start >> 2) + tgrp) : nullptr;
    int bi = k_start / b_a8;

    int st = 0;
    int pf_st = STAGES - 1;
    for (int step = 0; step < n_steps; ++step) {
        if (step + (STAGES - 1) < n_steps) {
            if (ld_active) {
                cp_async_16(s_w_flat + pf_st * STAGE_STRIDE + smem_off, g_ptr);
            }
            g_ptr += G_STEP;
            asm volatile("cp.async.commit_group;\n");
            if constexpr (STAGES == 4) asm volatile("cp.async.wait_group 3;\n");
            else                       asm volatile("cp.async.wait_group 2;\n");
            if constexpr (STAGES == 4) pf_st = (pf_st + 1) & 3;
            else                       pf_st = (pf_st == 2) ? 0 : (pf_st + 1);
        } else {
            const int rem = n_steps - 1 - step;
            if constexpr (STAGES == 4) {
                if (rem == 2)      asm volatile("cp.async.wait_group 2;\n");
                else if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
                else               asm volatile("cp.async.wait_group 0;\n");
            } else {
                if (rem == 1)      asm volatile("cp.async.wait_group 1;\n");
                else               asm volatile("cp.async.wait_group 0;\n");
            }
        }
        __syncwarp();

        uint32_t b0 = a_cur ? __ldg(a_cur) : 0u;
        uint32_t b1 = a_cur ? __ldg(a_cur + 4) : 0u;
        if (a_cur) a_cur += 8;

        uint32_t a0, a1, a2, a3;
        decode_fitq2_tile_k32_smem_exact<CODE_ID>(s_w_flat + st * STAGE_STRIDE, gid, tgrp, a0, a1, a2, a3);
        mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);

        if ((((k_start + ((step + 1) << 5))) & (b_a8 - 1)) == 0) {
            float s0 = sc_row0 ? __ldg(sc_row0 + bi) : 0.0f;
            float s1 = sc_row1 ? __ldg(sc_row1 + bi) : 0.0f;
            ++bi;
            f0 = fmaf(static_cast<float>(c0), s0, f0);
            f1 = fmaf(static_cast<float>(c1), s1, f1);
            f2 = fmaf(static_cast<float>(c2), s0, f2);
            f3 = fmaf(static_cast<float>(c3), s1, f3);
            c0 = c1 = c2 = c3 = 0;
        }
        if constexpr (STAGES == 4) st = (st + 1) & 3;
        else                       st = (st == 2) ? 0 : (st + 1);
    }
    return make_float4(f0, f1, f2, f3);
}

template <int N, int K>
__device__ __forceinline__ float4 fitq2_moe_dispatch_kloop_ni1(
    uint8_t code_id,
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_row,
    const float* __restrict__ sc_row0,
    const float* __restrict__ sc_row1,
    uint32_t* __restrict__ s_w_flat, // 288 u32 (4x64 for cid<=10, 3x96 for cid 11..14, 2x128 for plain8)
    int row_tile,
    int k_start,
    int k_end,
    int b_a8,
    int lane
) {
    switch (code_id) {
        case 7:  return fitq2_moe_kloop_ni1_const<7,  N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 8:  return fitq2_moe_kloop_ni1_const<8,  N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 6:  return fitq2_moe_kloop_ni1_const<6,  N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 9:  return fitq2_moe_kloop_ni1_const<9,  N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 10: return fitq2_moe_kloop_ni1_const<10, N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 5:  return fitq2_moe_kloop_ni1_const<5,  N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 11: return fitq2_moe_kloop_ni1_const_hi<11, N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 12: return fitq2_moe_kloop_ni1_const_hi<12, N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 13: return fitq2_moe_kloop_ni1_const_hi<13, N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        case 14: return fitq2_moe_kloop_ni1_const_hi<14, N, K>(w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
        default: break;
    }
    if (code_id <= 4) {
        return fitq2_moe_kloop_ni1_low<N, K>(code_id, w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
    }
    return fitq2_moe_kloop_ni1_rare<N, K>(code_id, w_data, a_row, sc_row0, sc_row1, s_w_flat, row_tile, k_start, k_end, b_a8, lane);
}

// Parallel 256-thread expert grouper (1 thread per expert, up to 4 slots per group, T <= 16).
__global__ void __launch_bounds__(256)
fitq_moe_group_decode_kernel(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int32_t* __restrict__ grp_expert,     // [total_slots]
    int32_t* __restrict__ grp_count,      // [total_slots]
    int32_t* __restrict__ grp_slots,      // [total_slots * 4]
    int total_slots
) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_num_groups;
    if (tid == 0) s_num_groups = 0;
    if (tid < total_slots) {
        s_ids[tid] = topk_ids[tid];
        grp_count[tid] = 0;
    }
    __syncthreads();

    int e = tid; // 0..255
    int32_t local_slots[4];
    int n = 0;
    for (int i = 0; i < total_slots; ++i) {
        if (s_ids[i] == e) {
            local_slots[n++] = i;
            if (n == 4) {
                int g = atomicAdd(&s_num_groups, 1);
                grp_expert[g] = e;
                grp_count[g] = 4;
                grp_slots[g * 4 + 0] = local_slots[0];
                grp_slots[g * 4 + 1] = local_slots[1];
                grp_slots[g * 4 + 2] = local_slots[2];
                grp_slots[g * 4 + 3] = local_slots[3];
                n = 0;
            }
        }
    }
    if (n > 0) {
        int g = atomicAdd(&s_num_groups, 1);
        grp_expert[g] = e;
        grp_count[g] = n;
        for (int k = 0; k < n; ++k) grp_slots[g * 4 + k] = local_slots[k];
    }
}

// Decode W13 (N=1024, K=2048): Grid=(8, total_slots), Block=512 (WARPS_N=8 x WARPS_K=2, NI=1)!
// 4x more warps/CTA + 2x shorter K-loop + parallel zero-barrier warp epilogue!
template <bool IS_GROUPED>
__global__ void __launch_bounds__(512, 2)
qwen4_fitq_moe_w13_decode_kernel(
    const int8_t* __restrict__ x_i8,          // [T, 2048]
    const float* __restrict__ x_scale,        // [T, n_blks]
    const float* __restrict__ x_wsum,         // [T]
    const int32_t* __restrict__ topk_ids,     // [T * 8]
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const FitqExpertDesc* __restrict__ descs, // [256]
    __nv_bfloat16* __restrict__ w13_out,      // [T * 8, 1024]
    int b_a8,
    int total_slots
) {
    constexpr int N = Qwen4Config::MOE_W13_ROWS; // 1024
    constexpr int K = Qwen4Config::HIDDEN_SIZE;  // 2048
    constexpr int K_HALF = K >> 1;               // 1024 (exact multiple of b_a8)
    constexpr int K4 = K >> 2;
    const int n_blks = K / b_a8;

    const int grp = blockIdx.y;
    if (grp >= total_slots) return;
    const int cnt = IS_GROUPED ? grp_count[grp] : 1;
    if (IS_GROUPED && cnt == 0) return;

    const int e = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const void* w_data = descs[e].data;
    const uint8_t code_id = descs[e].code_id;
    const int n_base = blockIdx.x * 128;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..15
    const int wid_n = wid & 7;  // 0..7 -> 16-row tile
    const int wid_k = wid >> 3; // 0..1 -> K half [0..1024) or [1024..2048)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;

    __shared__ int s_slots[8];
    __shared__ int s_toks[8];
    union __align__(16) MoeW13Sh {
        __align__(16) uint32_t s_w[16][288];    // 18 KB (4x64 for cid<=10, 3x96 for cid 11..14, 2x128 for plain8)
        float s_ep[4][128];                     // 2 KB
    };
    __shared__ MoeW13Sh sh;

    if (tid < cnt) {
        int sl = IS_GROUPED ? grp_slots[grp * 4 + tid] : grp;
        s_slots[tid] = sl;
        s_toks[tid] = sl >> 3;
    }
    __syncthreads();

    const int row_tile = (n_base >> 4) + wid_n;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint32_t* a_row = (gid < cnt) ? (a_u32 + (size_t)s_toks[gid] * K4) : nullptr;
    int lm0 = tgrp * 2, lm1 = lm0 + 1;
    const float* sc0 = (lm0 < cnt) ? (x_scale + (size_t)s_toks[lm0] * n_blks) : nullptr;
    const float* sc1 = (lm1 < cnt) ? (x_scale + (size_t)s_toks[lm1] * n_blks) : nullptr;

    const int k_start = wid_k * K_HALF;
    float4 acc = fitq2_moe_dispatch_kloop_ni1<N, K>(
        code_id, w_data, a_row, sc0, sc1, sh.s_w[wid],
        row_tile, k_start, k_start + K_HALF, b_a8, lane);
    __syncthreads();

    // Reload expert id + epilogue descriptor fields after K-loop to save live registers (0 spills!).
    const int e_ep = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const FitqExpertDesc desc = descs[e_ep];

    // Reduce WARPS_K=2 via sh.s_ep: wid_k==1 stores partial, wid_k==0 adds + scales!
    int lr0 = wid_n * 16 + gid;
    int lr1 = lr0 + 8;
    if (wid_k == 1) {
        if (lm0 < cnt) { sh.s_ep[lm0][lr0] = acc.x; sh.s_ep[lm0][lr1] = acc.z; }
        if (lm1 < cnt) { sh.s_ep[lm1][lr0] = acc.y; sh.s_ep[lm1][lr1] = acc.w; }
    }
    __syncthreads();

    if (wid_k == 0) {
        const float c_s8 = fitq_centre_s8_runtime(desc.code_id);
        float sr0 = __ldg(desc.s_row_eff + n_base + lr0);
        float sr1 = __ldg(desc.s_row_eff + n_base + lr1);
        if (lm0 < cnt) {
            float sub0 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_toks[lm0]]) : 0.0f;
            sh.s_ep[lm0][lr0] = (acc.x + sh.s_ep[lm0][lr0] - sub0) * sr0;
            sh.s_ep[lm0][lr1] = (acc.z + sh.s_ep[lm0][lr1] - sub0) * sr1;
        }
        if (lm1 < cnt) {
            float sub1 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_toks[lm1]]) : 0.0f;
            sh.s_ep[lm1][lr0] = (acc.y + sh.s_ep[lm1][lr0] - sub1) * sr0;
            sh.s_ep[lm1][lr1] = (acc.w + sh.s_ep[lm1][lr1] - sub1) * sr1;
        }
    }
    __syncthreads();

    if (desc.rot_out == 128 || desc.rot_out <= 1) {
        if (wid < cnt) {
            epilogue_warp_rot128_store_bf16(
                sh.s_ep[wid], desc.out_signs, w13_out + (size_t)s_slots[wid] * N,
                n_base, N, desc.rot_out, lane);
        }
    } else {
        for (int lm = 0; lm < cnt; ++lm) {
            if (tid < 128) {
                float v = sh.s_ep[lm][tid];
                for (int step = 1; step < desc.rot_out; step <<= 1) {
                    if (step < 32) {
                        float o = __shfl_xor_sync(0xFFFFFFFFu, v, step);
                        v = (tid & step) ? (o - v) : (v + o);
                    }
                }
                v *= rsqrtf((float)desc.rot_out);
                int gr = n_base + tid;
                if (desc.out_signs && ((__ldg(desc.out_signs + (gr >> 5)) >> (gr & 31)) & 1u)) v = -v;
                w13_out[(size_t)s_slots[lm] * N + gr] = __float2bfloat16(v);
            }
            __syncthreads();
        }
    }
}

// Warp-local block-diagonal Sylvester FWHT for power-of-2 rot in {2, 4, 8, 16, 32, 64}
// across 128 elements held as v[p] = x[p*32 + lane] (p = 0..3).
__device__ __forceinline__ void fitq_warp_fwht_pow2_lt128(float v[4], int rot, int lane) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float x = v[p];
        #pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            if (step < rot) {
                float o = __shfl_xor_sync(0xFFFFFFFFu, x, step);
                x = (lane & step) ? (o - x) : (x + o);
            }
        }
        v[p] = x;
    }
    if (rot >= 64) {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
    }
    float inv = rsqrtf(static_cast<float>(rot));
    #pragma unroll
    for (int p = 0; p < 4; ++p) v[p] *= inv;
}

// Shared warp epilogue: W13 R_out^-1 on gate[128] & up[128] + SwiGLU + W2 R_in(down) + block-128 A8 quant!
// Writes mid_i8[sl, b*128..+127], mid_scale[sl*4 + b], and deterministic mid_wsum_blk[sl*4 + b].
__device__ __forceinline__ void fitq_moe_fused_w13_swiglu_a8_warp(
    const float* s_gate, // [128]
    const float* s_up,   // [128]
    const FitqExpertDesc& desc13,
    const FitqExpertDesc& desc2,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    float* __restrict__ mid_wsum_blk,
    int sl,
    int b,
    int lane
) {
    constexpr float INV_SQRT_128 = 0.08838834764831844299f;
    const int b_base = b << 7; // b * 128
    const int g_blk4 = b_base >> 5;
    const int u_blk4 = (Qwen4Config::MOE_INTER + b_base) >> 5;

    float gv[4], uv[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        gv[p] = s_gate[(p << 5) + lane];
        uv[p] = s_up[(p << 5) + lane];
    }

    if (desc13.rot_out == 128) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            gv[p] = fwht_warp32(gv[p], lane);
            uv[p] = fwht_warp32(uv[p], lane);
        }
        float ga0 = gv[0] + gv[1], ga1 = gv[0] - gv[1];
        float ga2 = gv[2] + gv[3], ga3 = gv[2] - gv[3];
        gv[0] = (ga0 + ga2) * INV_SQRT_128;
        gv[1] = (ga1 + ga3) * INV_SQRT_128;
        gv[2] = (ga0 - ga2) * INV_SQRT_128;
        gv[3] = (ga1 - ga3) * INV_SQRT_128;

        float ua0 = uv[0] + uv[1], ua1 = uv[0] - uv[1];
        float ua2 = uv[2] + uv[3], ua3 = uv[2] - uv[3];
        uv[0] = (ua0 + ua2) * INV_SQRT_128;
        uv[1] = (ua1 + ua3) * INV_SQRT_128;
        uv[2] = (ua0 - ua2) * INV_SQRT_128;
        uv[3] = (ua1 - ua3) * INV_SQRT_128;

        if (desc13.out_signs) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if ((__ldg(desc13.out_signs + g_blk4 + p) >> lane) & 1u) gv[p] = -gv[p];
                if ((__ldg(desc13.out_signs + u_blk4 + p) >> lane) & 1u) uv[p] = -uv[p];
            }
        }
    } else if (desc13.rot_out > 1) {
        fitq_warp_fwht_pow2_lt128(gv, desc13.rot_out, lane);
        fitq_warp_fwht_pow2_lt128(uv, desc13.rot_out, lane);
        if (desc13.out_signs) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if ((__ldg(desc13.out_signs + g_blk4 + p) >> lane) & 1u) gv[p] = -gv[p];
                if ((__ldg(desc13.out_signs + u_blk4 + p) >> lane) & 1u) uv[p] = -uv[p];
            }
        }
    }

    float v[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float g = __bfloat162float(__float2bfloat16(gv[p]));
        float u = __bfloat162float(__float2bfloat16(uv[p]));
        float val = silu_dev(g) * u;
        if (desc2.rot_in > 1 && desc2.in_signs &&
            ((__ldg(desc2.in_signs + g_blk4 + p) >> lane) & 1u)) {
            val = -val;
        }
        v[p] = val;
    }

    if (desc2.rot_in == 128) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = fwht_warp32(v[p], lane);
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = (a0 + a2) * INV_SQRT_128;
        v[1] = (a1 + a3) * INV_SQRT_128;
        v[2] = (a0 - a2) * INV_SQRT_128;
        v[3] = (a1 - a3) * INV_SQRT_128;
    } else if (desc2.rot_in > 1) {
        fitq_warp_fwht_pow2_lt128(v, desc2.rot_in, lane);
    }

    float lmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax = fmaxf(warp_reduce_max(lmax), 1e-8f);
    float s_inv = 127.0f / amax;
    float sc = amax / 127.0f;

    int8_t* dst = mid_i8 + (size_t)sl * Qwen4Config::MOE_INTER;
    int32_t lsum = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int q = max(-127, min(127, __float2int_rn(v[p] * s_inv)));
        dst[b_base + (p << 5) + lane] = static_cast<int8_t>(q);
        lsum += q;
    }
    int32_t bsum = warp_reduce_sum_i32(lsum);
    if (lane == 0) {
        mid_scale[(size_t)sl * 4 + b] = sc;
        mid_wsum_blk[(size_t)sl * 4 + b] = sc * static_cast<float>(bsum);
    }
}

// Fused SwiGLU(gate, up) + per-expert R_in(down) + block-b_a8 A8 quantization!
// Fast zero-SMEM 4-warp path for rot_in == 128 && b_a8 == 128 (standard FITQ 2.0)!
// Grid: (total_pairs), Block: 128 (4 warps = 4 blocks of 128 for I=512)
__global__ void __launch_bounds__(128, 6)
qwen4_fitq_moe_swiglu_rot128_a8_b128_kernel(
    const __nv_bfloat16* __restrict__ w13_out,  // [total_pairs, 1024]
    const int32_t* __restrict__ expert_ids,     // [total_pairs]
    const FitqExpertDesc* __restrict__ w2_descs,// [256]
    int8_t* __restrict__ mid_i8,                // [total_pairs, 512]
    float* __restrict__ mid_scale,              // [total_pairs, 4]
    float* __restrict__ mid_wsum,               // [total_pairs]
    int total_pairs
) {
    int idx = blockIdx.x;
    if (idx >= total_pairs) return;
    constexpr int I = Qwen4Config::MOE_INTER; // 512
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3 -> block 0..3 of 128
    const int lane = tid & 31;  // 0..31

    int e = expert_ids[idx];
    const FitqExpertDesc desc = w2_descs[e];
    const __nv_bfloat16* row = w13_out + (size_t)idx * (2 * I);
    int8_t* dst = mid_i8 + (size_t)idx * I;

    const int base = wid << 7;
    float v[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gi = base + (p << 5) + lane;
        float g = __bfloat162float(row[gi]);
        float u = __bfloat162float(row[I + gi]);
        float val = silu_dev(g) * u;
        if (desc.rot_in == 128 && desc.in_signs && ((__ldg(desc.in_signs + ((wid << 2) + p)) >> lane) & 1u)) {
            val = -val;
        }
        v[p] = val;
    }

    if (desc.rot_in == 128) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = fwht_warp32(v[p], lane);
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        constexpr float INV_SQRT_128 = 0.08838834764831844299f;
        v[0] = (a0 + a2) * INV_SQRT_128;
        v[1] = (a1 + a3) * INV_SQRT_128;
        v[2] = (a0 - a2) * INV_SQRT_128;
        v[3] = (a1 - a3) * INV_SQRT_128;
    }

    float lmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax = fmaxf(warp_reduce_max(lmax), 1e-8f);
    float s_inv = 127.0f / amax;
    float sc = amax / 127.0f;

    int32_t lsum = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int q = max(-127, min(127, __float2int_rn(v[p] * s_inv)));
        dst[base + (p << 5) + lane] = static_cast<int8_t>(q);
        lsum += q;
    }
    int32_t bsum = warp_reduce_sum_i32(lsum);

    __shared__ float s_ws[4];
    if (lane == 0) {
        mid_scale[(size_t)idx * 4 + wid] = sc;
        s_ws[wid] = sc * static_cast<float>(bsum);
    }
    __syncthreads();
    if (tid == 0) {
        mid_wsum[idx] = s_ws[0] + s_ws[1] + s_ws[2] + s_ws[3];
    }
}

// General SwiGLU + R_in(down) + block-b_a8 fallback for arbitrary rot_in / b_a8.
__global__ void __launch_bounds__(256)
qwen4_fitq_moe_swiglu_rot_a8_general_kernel(
    const __nv_bfloat16* __restrict__ w13_out,
    const int32_t* __restrict__ expert_ids,
    const FitqExpertDesc* __restrict__ w2_descs,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    float* __restrict__ mid_wsum,
    int b_a8,
    int total_pairs
) {
    int idx = blockIdx.x;
    if (idx >= total_pairs) return;
    constexpr int I = Qwen4Config::MOE_INTER; // 512
    const int tid = threadIdx.x;
    const int n_blks = I / b_a8;

    int e = expert_ids[idx];
    const FitqExpertDesc desc = w2_descs[e];
    const __nv_bfloat16* row = w13_out + (size_t)idx * (2 * I);
    int8_t* dst = mid_i8 + (size_t)idx * I;

    __shared__ float s_x[I];
    __shared__ float s_rmax[8];
    __shared__ int32_t s_rsum[8];

    for (int i = tid; i < I; i += 256) {
        float val = silu_dev(__bfloat162float(row[i])) * __bfloat162float(row[I + i]);
        if (desc.rot_in > 1 && desc.in_signs && ((__ldg(desc.in_signs + (i >> 5)) >> (i & 31)) & 1u)) {
            val = -val;
        }
        s_x[i] = val;
    }
    __syncthreads();
    if (desc.rot_in > 1) fwht_smem_blocks(s_x, I, desc.rot_in, tid, 256);

    float tot_ws = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
        int off = b * b_a8;
        float lmax = 0.0f;
        for (int i = tid; i < b_a8; i += 256) lmax = fmaxf(lmax, fabsf(s_x[off + i]));
        float wmax = warp_reduce_max(lmax);
        if ((tid & 31) == 0) s_rmax[tid >> 5] = wmax;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_rmax[w]);
            s_rmax[0] = fmaxf(mx, 1e-8f);
        }
        __syncthreads();
        float amax = s_rmax[0];
        float s_inv = 127.0f / amax;
        float sc = amax / 127.0f;

        int32_t lsum = 0;
        for (int i = tid; i < b_a8; i += 256) {
            int q = max(-127, min(127, __float2int_rn(s_x[off + i] * s_inv)));
            dst[off + i] = static_cast<int8_t>(q);
            lsum += q;
        }
        int32_t wsum_i = warp_reduce_sum_i32(lsum);
        if ((tid & 31) == 0) s_rsum[tid >> 5] = wsum_i;
        __syncthreads();
        if (tid == 0) {
            int32_t tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_rsum[w];
            mid_scale[(size_t)idx * n_blks + b] = sc;
            tot_ws += sc * static_cast<float>(tot);
        }
        __syncthreads();
    }
    if (tid == 0) mid_wsum[idx] = tot_ws;
}

// Decode W2 (N=2048, K=512): Grid=(16, total_slots), Block=256 (WARPS_N=8, NI=1, 4 CTAs/SM)!
template <bool IS_GROUPED>
__global__ void __launch_bounds__(256, 4)
qwen4_fitq_moe_w2_decode_kernel(
    const int8_t* __restrict__ mid_i8,        // [T * 8, 512]
    const float* __restrict__ mid_scale,      // [T * 8, n_blks]
    const float* __restrict__ mid_wsum,       // [T * 8]
    const int32_t* __restrict__ topk_ids,     // [T * 8]
    const float* __restrict__ topk_weights,   // [T * 8]
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const FitqExpertDesc* __restrict__ descs, // [256]
    float* __restrict__ partial_out,          // [T * 8, 2048]
    int b_a8,
    int total_slots
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int K = Qwen4Config::MOE_INTER;   // 512
    constexpr int K4 = K >> 2;
    const int n_blks = K / b_a8;

    const int grp = blockIdx.y;
    if (grp >= total_slots) return;
    const int cnt = IS_GROUPED ? grp_count[grp] : 1;
    if (IS_GROUPED && cnt == 0) return;

    const int e = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const void* w_data = descs[e].data;
    const uint8_t code_id = descs[e].code_id;
    const int n_base = blockIdx.x * 128;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;

    __shared__ int s_slots[8];
    union __align__(16) MoeW2Sh {
        __align__(16) uint32_t s_w[8][288];    // 9 KB (4x64 for cid<=10, 4x72 for fq4p5, 3x96 for fq5..fq6, 2x128 for plain8)
        float s_ep[4][128];                    // 2 KB
    };
    __shared__ MoeW2Sh sh;

    if (tid < cnt) {
        s_slots[tid] = IS_GROUPED ? grp_slots[grp * 4 + tid] : grp;
    }
    __syncthreads();

    const int row_tile = (n_base >> 4) + wid;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(mid_i8);
    const uint32_t* a_row = (gid < cnt) ? (a_u32 + (size_t)s_slots[gid] * K4) : nullptr;
    int lm0 = tgrp * 2, lm1 = lm0 + 1;
    const float* sc0 = (lm0 < cnt) ? (mid_scale + (size_t)s_slots[lm0] * n_blks) : nullptr;
    const float* sc1 = (lm1 < cnt) ? (mid_scale + (size_t)s_slots[lm1] * n_blks) : nullptr;

    float4 acc = fitq2_moe_dispatch_kloop_ni1<N, K>(
        code_id, w_data, a_row, sc0, sc1, sh.s_w[wid], row_tile, 0, K, b_a8, lane);
    __syncthreads();

    const FitqExpertDesc desc = descs[e];

    const float c_s8 = fitq_centre_s8_runtime(desc.code_id);
    int lr0 = wid * 16 + gid;
    int lr1 = lr0 + 8;
    float sr0 = __ldg(desc.s_row_eff + n_base + lr0);
    float sr1 = __ldg(desc.s_row_eff + n_base + lr1);
    if (lm0 < cnt) {
        int sl0 = s_slots[lm0];
        float sub0 = (c_s8 != 0.0f) ? (c_s8 * mid_wsum[sl0]) : 0.0f;
        sh.s_ep[lm0][lr0] = (acc.x - sub0) * sr0;
        sh.s_ep[lm0][lr1] = (acc.z - sub0) * sr1;
    }
    if (lm1 < cnt) {
        int sl1 = s_slots[lm1];
        float sub1 = (c_s8 != 0.0f) ? (c_s8 * mid_wsum[sl1]) : 0.0f;
        sh.s_ep[lm1][lr0] = (acc.y - sub1) * sr0;
        sh.s_ep[lm1][lr1] = (acc.w - sub1) * sr1;
    }
    __syncthreads();

    if (desc.rot_out == 128 || desc.rot_out <= 1) {
        if (wid < cnt) {
            int sl = s_slots[wid];
            epilogue_warp_rot128_store_f32_weighted(
                sh.s_ep[wid], desc.out_signs, partial_out + (size_t)sl * N,
                topk_weights[sl], n_base, N, desc.rot_out, lane);
        }
    } else {
        for (int lm = 0; lm < cnt; ++lm) {
            int sl = s_slots[lm];
            if (tid < 128) {
                float v = sh.s_ep[lm][tid];
                for (int step = 1; step < desc.rot_out; step <<= 1) {
                    if (step < 32) {
                        float o = __shfl_xor_sync(0xFFFFFFFFu, v, step);
                        v = (tid & step) ? (o - v) : (v + o);
                    }
                }
                v *= rsqrtf((float)desc.rot_out);
                int gr = n_base + tid;
                if (desc.out_signs && ((__ldg(desc.out_signs + (gr >> 5)) >> (gr & 31)) & 1u)) v = -v;
                partial_out[(size_t)sl * N + gr] = v * topk_weights[sl];
            }
            __syncthreads();
        }
    }
}

__global__ void fitq_moe_sum8_f32_to_bf16_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= Qwen4Config::HIDDEN_SIZE || t >= T) return;
    const float* base = partial + (size_t)t * Qwen4Config::TOP_K * Qwen4Config::HIDDEN_SIZE + col;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < Qwen4Config::TOP_K; ++k) s += base[(size_t)k * Qwen4Config::HIDDEN_SIZE];
    out[(size_t)t * Qwen4Config::HIDDEN_SIZE + col] = __float2bfloat16(s);
}

// ============================================================================
// 3b. Grouped Prefill & Batched Verify (T > 16): 100%-GPU, Zero-Sync, CUDA-Graph Safe
// ============================================================================
template <int TILE_M>
__global__ void fitq_moe_pf_hist_tiles_kernel(
    const int32_t* __restrict__ topk_ids, // [T * 8]
    int32_t* __restrict__ cur_out,        // [256]
    int4* __restrict__ tile_meta,         // [max_tiles] (x=expert, y=start, z=count, w=0)
    int32_t* __restrict__ num_tiles_out,  // [1]
    int total_pairs
) {
    constexpr int E = Qwen4Config::NUM_EXPERTS; // 256
    __shared__ int32_t s_cnt[E];
    __shared__ int32_t s_wsum_c[8];
    __shared__ int32_t s_wsum_t[8];
    __shared__ int32_t s_wbase_c[8];
    __shared__ int32_t s_wbase_t[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += E) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // Warp-parallel 2-level exclusive scan across all 256 experts (zero serial loops!)
    int c = s_cnt[tid];
    int nt = (c + TILE_M - 1) / TILE_M;
    int inc_c = c;
    int inc_t = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
        int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
        if (lane >= off) { inc_c += vc; inc_t += vt; }
    }
    if (lane == 31) {
        s_wsum_c[wid] = inc_c;
        s_wsum_t[wid] = inc_t;
    }
    __syncthreads();

    if (wid == 0) {
        int wc = (lane < 8) ? s_wsum_c[lane] : 0;
        int wt = (lane < 8) ? s_wsum_t[lane] : 0;
        int scan_c = wc;
        int scan_t = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int vc = __shfl_up_sync(0xFFFFFFFFu, scan_c, off);
            int vt = __shfl_up_sync(0xFFFFFFFFu, scan_t, off);
            if (lane >= off) { scan_c += vc; scan_t += vt; }
        }
        if (lane < 8) {
            s_wbase_c[lane] = scan_c - wc;
            s_wbase_t[lane] = scan_t - wt;
        }
        if (lane == 7) {
            *num_tiles_out = scan_t;
        }
    }
    __syncthreads();

    int start = s_wbase_c[wid] + (inc_c - c);
    int tbase = s_wbase_t[wid] + (inc_t - nt);
    cur_out[tid] = start;
    for (int k = 0; k < nt; ++k) {
        int s = start + k * TILE_M;
        int n = min(TILE_M, c - k * TILE_M);
        tile_meta[tbase + k] = make_int4(tid, s, n, 0);
    }
}

__global__ void fitq_moe_pf_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ cur,
    int32_t* __restrict__ tok_idx_sorted,
    int32_t* __restrict__ src2dst,
    float* __restrict__ w_sorted,
    int32_t* __restrict__ expert_sorted,
    int total_pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    int e = topk_ids[i];
    int dst = atomicAdd(&cur[e], 1);
    tok_idx_sorted[dst] = i >> 3;
    src2dst[i] = dst;
    w_sorted[dst] = topk_weights[i];
    if (expert_sorted) expert_sorted[dst] = e;
}

// Grouped Prefill & Batched Verify W13 / W2 tile kernel (BM=8, Block=256, WARPS_N=8, NI=1, 4 CTAs/SM)!
template <int N, int K, bool IS_W13, bool WSUM_BLK4 = false>
__global__ void __launch_bounds__(256, 4)
qwen4_fitq_moe_pf_gemm_kernel(
    const int4* __restrict__ tile_meta,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tok_idx_sorted, // used when IS_W13
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_wsum,
    const FitqExpertDesc* __restrict__ descs,
    __nv_bfloat16* __restrict__ y_sorted,
    int b_a8
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tiles_ptr) return;
    const int4 tm = tile_meta[t_idx];
    const int e = tm.x;
    const int cnt = tm.z;
    const int n_base = blockIdx.x * 128;

    const void* w_data = descs[e].data;
    const uint8_t code_id = descs[e].code_id;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    constexpr int K4 = K >> 2;
    const int n_blks = K / b_a8;

    __shared__ int s_idx[8];
    union __align__(16) PfSh {
        __align__(16) uint32_t s_w[8][288];    // 9 KB (4x64 for cid<=10, 3x96 for cid 11..14, 2x128 for plain8)
        float s_ep[8][128];                    // 4 KB
    };
    __shared__ PfSh sh;

    if (tid < cnt) {
        s_idx[tid] = IS_W13 ? tok_idx_sorted[tm.y + tid] : (tm.y + tid);
    }
    __syncthreads();

    const int row_tile = (n_base >> 4) + wid;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint32_t* a_row = (gid < cnt) ? (a_u32 + (size_t)s_idx[gid] * K4) : nullptr;
    int lm0 = tgrp * 2, lm1 = lm0 + 1;
    const float* sc0 = (lm0 < cnt) ? (x_scale + (size_t)s_idx[lm0] * n_blks) : nullptr;
    const float* sc1 = (lm1 < cnt) ? (x_scale + (size_t)s_idx[lm1] * n_blks) : nullptr;

    float4 acc = fitq2_moe_dispatch_kloop_ni1<N, K>(
        code_id, w_data, a_row, sc0, sc1, sh.s_w[wid], row_tile, 0, K, b_a8, lane);
    __syncthreads();

    const int start = tile_meta[t_idx].y;
    const FitqExpertDesc desc = descs[e];

    const float c_s8 = fitq_centre_s8_runtime(desc.code_id);
    int lr0 = wid * 16 + gid;
    int lr1 = lr0 + 8;
    float sr0 = __ldg(desc.s_row_eff + n_base + lr0);
    float sr1 = __ldg(desc.s_row_eff + n_base + lr1);
    auto load_wsum = [&](int idx) -> float {
        if constexpr (WSUM_BLK4) {
            float4 w4 = __ldg(reinterpret_cast<const float4*>(x_wsum) + idx);
            return ((w4.x + w4.y) + w4.z) + w4.w;
        } else {
            return x_wsum[idx];
        }
    };
    if (lm0 < cnt) {
        float sub0 = (c_s8 != 0.0f) ? (c_s8 * load_wsum(s_idx[lm0])) : 0.0f;
        sh.s_ep[lm0][lr0] = (acc.x - sub0) * sr0;
        sh.s_ep[lm0][lr1] = (acc.z - sub0) * sr1;
    }
    if (lm1 < cnt) {
        float sub1 = (c_s8 != 0.0f) ? (c_s8 * load_wsum(s_idx[lm1])) : 0.0f;
        sh.s_ep[lm1][lr0] = (acc.y - sub1) * sr0;
        sh.s_ep[lm1][lr1] = (acc.w - sub1) * sr1;
    }
    __syncthreads();

    if (desc.rot_out == 128 || desc.rot_out <= 1) {
        if (wid < cnt) {
            epilogue_warp_rot128_store_bf16(
                sh.s_ep[wid], desc.out_signs, y_sorted + (size_t)(start + wid) * N,
                n_base, N, desc.rot_out, lane);
        }
    } else {
        for (int lm = 0; lm < cnt; ++lm) {
            epilogue_rot_out_128_store<false>(
                sh.s_ep[lm], desc.out_signs, static_cast<void*>(y_sorted + (size_t)(start + lm) * N),
                n_base, N, desc.rot_out, tid);
            __syncthreads();
        }
    }
}

// Fused Batched-Verify / BM=8 W13 + R_out^-1 + SwiGLU + W2.R_in + block-128 A8 quantization!
// Eliminates global d_w13_sorted BF16 traffic AND the separate SwiGLU+A8 launch at C=2..8 (T=17..127)!
// Grid=(4, max_tiles), Block=512 (WARPS_N=16: warps 0..7=gate, warps 8..15=up; cnt <= 8).
__global__ void __launch_bounds__(512, 2)
qwen4_fitq_moe_pf_w13_swiglu_kernel(
    const int4* __restrict__ tile_meta,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tok_idx_sorted,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_wsum,
    const FitqExpertDesc* __restrict__ w13_descs,
    const FitqExpertDesc* __restrict__ w2_descs,
    int8_t* __restrict__ mid_i8_sorted,
    float* __restrict__ mid_scale_sorted,
    float* __restrict__ mid_wsum_blk_sorted,
    int b_a8_w13
) {
    constexpr int N = Qwen4Config::MOE_W13_ROWS; // 1024
    constexpr int K = Qwen4Config::HIDDEN_SIZE;  // 2048
    constexpr int K4 = K >> 2;
    const int n_blks = K / b_a8_w13;

    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tiles_ptr) return;
    const int4 tm = tile_meta[t_idx];
    const int e = tm.x;
    const int cnt = tm.z; // 1..8
    const int b = blockIdx.x; // 0..3

    const void* w_data = w13_descs[e].data;
    const uint8_t code_id = w13_descs[e].code_id;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..15
    const int half = wid >> 3;  // 0=gate, 1=up
    const int wid_n = wid & 7;  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    const int n_base = (half ? Qwen4Config::MOE_INTER : 0) + (b << 7);

    __shared__ int s_idx[8];
    union __align__(16) PfW13FusedSh {
        __align__(16) uint32_t s_w[16][288]; // 18 KB
        float s_ep[2][8][128];               // 8 KB ([0]=gate, [1]=up)
    };
    __shared__ PfW13FusedSh sh;

    if (tid < cnt) {
        s_idx[tid] = tok_idx_sorted[tm.y + tid];
    }
    __syncthreads();

    const int row_tile = (n_base >> 4) + wid_n;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint32_t* a_row = (gid < cnt) ? (a_u32 + (size_t)s_idx[gid] * K4) : nullptr;
    int lm0 = tgrp * 2, lm1 = lm0 + 1;
    const float* sc0 = (lm0 < cnt) ? (x_scale + (size_t)s_idx[lm0] * n_blks) : nullptr;
    const float* sc1 = (lm1 < cnt) ? (x_scale + (size_t)s_idx[lm1] * n_blks) : nullptr;

    float4 acc = fitq2_moe_dispatch_kloop_ni1<N, K>(
        code_id, w_data, a_row, sc0, sc1, sh.s_w[wid], row_tile, 0, K, b_a8_w13, lane);
    __syncthreads();

    const int start = tile_meta[t_idx].y;
    const FitqExpertDesc desc13 = w13_descs[e];
    const float c_s8 = fitq_centre_s8_runtime(desc13.code_id);
    int lr0 = wid_n * 16 + gid;
    int lr1 = lr0 + 8;
    float sr0 = __ldg(desc13.s_row_eff + n_base + lr0);
    float sr1 = __ldg(desc13.s_row_eff + n_base + lr1);
    if (lm0 < cnt) {
        float sub0 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_idx[lm0]]) : 0.0f;
        sh.s_ep[half][lm0][lr0] = (acc.x - sub0) * sr0;
        sh.s_ep[half][lm0][lr1] = (acc.z - sub0) * sr1;
    }
    if (lm1 < cnt) {
        float sub1 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_idx[lm1]]) : 0.0f;
        sh.s_ep[half][lm1][lr0] = (acc.y - sub1) * sr0;
        sh.s_ep[half][lm1][lr1] = (acc.w - sub1) * sr1;
    }
    __syncthreads();

    if (wid < cnt) {
        const FitqExpertDesc desc2 = w2_descs[e];
        fitq_moe_fused_w13_swiglu_a8_warp(
            sh.s_ep[0][wid], sh.s_ep[1][wid], desc13, desc2,
            mid_i8_sorted, mid_scale_sorted, mid_wsum_blk_sorted, start + wid, b, lane);
    }
}

__device__ __noinline__ void fitq_moe_epilogue_rot_other(
    float* s_ep_row,
    const uint32_t* __restrict__ out_signs,
    __nv_bfloat16* __restrict__ dst_row,
    int n_base,
    int N,
    int rot_out,
    int tid
) {
    epilogue_rot_out_128_store<false>(s_ep_row, out_signs, static_cast<void*>(dst_row), n_base, N, rot_out, tid);
}

// 4-stage cp.async K-loop helper for compile-time constant MoE codes cid in 5..10 inside bm32_kernel!
// 2 full K-steps in flight (wait_group 2), 1 __syncthreads()/step, 0 dynamic decode branches, 0 stack frame!
template <int CODE_ID, int N, int K, int NG>
__device__ __forceinline__ void fitq2_moe_bm32_kloop_const(
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_u32,
    const float* __restrict__ x_scale,
    const int* s_idx,
    uint32_t* s_w_flat,             // 256 u32 = 4 stages x 64 u32
    uint32_t s_a[4][NG * 8][12],
    float acc_f32[NG][4],
    int row_tile,
    int cnt,
    int b_a8,
    int n_blks,
    int tid,
    int lane
) {
    constexpr int W = fitq_tile_words<CODE_ID>();
    constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
    static_assert(2 * WA <= 64, "bm32 4-stage pipeline requires 2*WA <= 64 (cid <= 10)");
    constexpr int N_TILES = N >> 4;
    constexpr int K4 = K >> 2;
    constexpr int N_STEPS = K >> 5;
    constexpr bool W_A4 = ((W & 3) == 0);
    constexpr int C = W_A4 ? (W >> 2) : (W >> 1);
    constexpr size_t G_STEP = (size_t)2 * N_TILES * W;

    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    const bool ld_active = (lane < 2 * C);
    const bool ld_t1 = (lane >= C);
    const int ld_j = ld_t1 ? (lane - C) : lane;
    const int smem_off = (ld_t1 ? WA : 0) + (W_A4 ? (ld_j << 2) : (ld_j << 1));
    const uint32_t* g_ptr = static_cast<const uint32_t*>(w_data)
        + ((size_t)(ld_t1 ? 1 : 0) * N_TILES + row_tile) * W
        + (W_A4 ? (ld_j << 2) : (ld_j << 1));

    // Precompute per-thread load_a target row/half once before the K-loop!
    const bool la_active = (tid < NG * 16);
    const int la_lm = tid >> 1;
    const int la_half = tid & 1;
    const bool la_valid = la_active && (la_lm < cnt);
    const uint32_t* la_base = la_valid ? (a_u32 + (size_t)s_idx[la_lm] * K4 + (la_half << 2)) : a_u32;

    auto issue_stage = [&](int st, int step) {
        if (la_active) {
            uint32_t* dst = &s_a[st][la_lm][la_half << 2];
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            const void* src = la_valid ? (la_base + (step << 3)) : la_base;
            int src_bytes = la_valid ? 16 : 0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(smem_addr), "l"(src), "r"(src_bytes));
        }
        if (ld_active) {
            if constexpr (W_A4) cp_async_16(s_w_flat + (st << 6) + smem_off, g_ptr);
            else                cp_async_8 (s_w_flat + (st << 6) + smem_off, g_ptr);
        }
        g_ptr += G_STEP;
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    int32_t acc_blk[NG][4];
    #pragma unroll
    for (int mi = 0; mi < NG; ++mi) {
        acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
    }

    int bi = 0;
    for (int step = 0; step < N_STEPS; ++step) {
        const int st = step & 3;
        if (step + 2 < N_STEPS) {
            issue_stage((step + 2) & 3, step + 2);
            asm volatile("cp.async.wait_group 2;\n");
        } else if (step + 1 < N_STEPS) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        uint32_t a0, a1, a2, a3;
        decode_fitq2_tile_k32_smem_exact<CODE_ID>(s_w_flat + (st << 6), gid, tgrp, a0, a1, a2, a3);
        #pragma unroll
        for (int mi = 0; mi < NG; ++mi) {
            uint32_t b0 = s_a[st][mi * 8 + gid][tgrp];
            uint32_t b1 = s_a[st][mi * 8 + gid][4 + tgrp];
            mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1,
                            acc_blk[mi][0], acc_blk[mi][1], acc_blk[mi][2], acc_blk[mi][3]);
        }

        if ((((step + 1) << 5) & (b_a8 - 1)) == 0) {
            #pragma unroll
            for (int mi = 0; mi < NG; ++mi) {
                int lm0 = mi * 8 + tgrp * 2;
                int lm1 = lm0 + 1;
                float sc0 = (lm0 < cnt) ? __ldg(x_scale + (size_t)s_idx[lm0] * n_blks + bi) : 0.0f;
                float sc1 = (lm1 < cnt) ? __ldg(x_scale + (size_t)s_idx[lm1] * n_blks + bi) : 0.0f;
                acc_f32[mi][0] = fmaf(static_cast<float>(acc_blk[mi][0]), sc0, acc_f32[mi][0]);
                acc_f32[mi][1] = fmaf(static_cast<float>(acc_blk[mi][1]), sc1, acc_f32[mi][1]);
                acc_f32[mi][2] = fmaf(static_cast<float>(acc_blk[mi][2]), sc0, acc_f32[mi][2]);
                acc_f32[mi][3] = fmaf(static_cast<float>(acc_blk[mi][3]), sc1, acc_f32[mi][3]);
                acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
            }
            ++bi;
        }
    }
}

// 3-stage s_w / 4-stage s_a cp.async K-loop helper for high-rate MoE codes cid in 11..14 inside bm32_kernel!
template <int CODE_ID, int N, int K, int NG>
__device__ __forceinline__ void fitq2_moe_bm32_kloop_const_hi(
    const void* __restrict__ w_data,
    const uint32_t* __restrict__ a_u32,
    const float* __restrict__ x_scale,
    const int* s_idx,
    uint32_t* s_w_flat,             // 288 u32 = 3 stages x 96 u32
    uint32_t s_a[4][NG * 8][12],
    float acc_f32[NG][4],
    int row_tile,
    int cnt,
    int b_a8,
    int n_blks,
    int tid,
    int lane
) {
    constexpr int W = fitq_tile_words<CODE_ID>();
    constexpr int WA = fitq_tile_words_aligned<CODE_ID>();
    static_assert(CODE_ID >= 11 && CODE_ID <= 14, "bm32 const_hi covers cid 11..14");
    static_assert(2 * WA <= 96 && (W & 3) == 0 && (W >> 1) <= 32, "bm32 3-stage 96-u32 invariants");
    constexpr int N_TILES = N >> 4;
    constexpr int K4 = K >> 2;
    constexpr int N_STEPS = K >> 5;
    constexpr int C = W >> 2;
    constexpr size_t G_STEP = (size_t)2 * N_TILES * W;

    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    const bool ld_active = (lane < 2 * C);
    const bool ld_t1 = (lane >= C);
    const int ld_j = ld_t1 ? (lane - C) : lane;
    const int smem_off = (ld_t1 ? WA : 0) + (ld_j << 2);
    const uint32_t* g_ptr = static_cast<const uint32_t*>(w_data)
        + ((size_t)(ld_t1 ? 1 : 0) * N_TILES + row_tile) * W
        + (ld_j << 2);

    const bool la_active = (tid < NG * 16);
    const int la_lm = tid >> 1;
    const int la_half = tid & 1;
    const bool la_valid = la_active && (la_lm < cnt);
    const uint32_t* la_base = la_valid ? (a_u32 + (size_t)s_idx[la_lm] * K4 + (la_half << 2)) : a_u32;

    auto issue_stage = [&](int st_a, int st_w, int step) {
        if (la_active) {
            uint32_t* dst = &s_a[st_a][la_lm][la_half << 2];
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            const void* src = la_valid ? (la_base + (step << 3)) : la_base;
            int src_bytes = la_valid ? 16 : 0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(smem_addr), "l"(src), "r"(src_bytes));
        }
        if (ld_active) {
            cp_async_16(s_w_flat + st_w * 96 + smem_off, g_ptr);
        }
        g_ptr += G_STEP;
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0, 0);
    issue_stage(1, 1, 1);

    int32_t acc_blk[NG][4];
    #pragma unroll
    for (int mi = 0; mi < NG; ++mi) {
        acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
    }

    int bi = 0;
    int st_w = 0;
    int pf_w = 2;
    for (int step = 0; step < N_STEPS; ++step) {
        const int st_a = step & 3;
        if (step + 2 < N_STEPS) {
            issue_stage((step + 2) & 3, pf_w, step + 2);
            asm volatile("cp.async.wait_group 2;\n");
            pf_w = (pf_w == 2) ? 0 : (pf_w + 1);
        } else if (step + 1 < N_STEPS) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        uint32_t a0, a1, a2, a3;
        decode_fitq2_tile_k32_smem_exact<CODE_ID>(s_w_flat + st_w * 96, gid, tgrp, a0, a1, a2, a3);
        #pragma unroll
        for (int mi = 0; mi < NG; ++mi) {
            uint32_t b0 = s_a[st_a][mi * 8 + gid][tgrp];
            uint32_t b1 = s_a[st_a][mi * 8 + gid][4 + tgrp];
            mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1,
                            acc_blk[mi][0], acc_blk[mi][1], acc_blk[mi][2], acc_blk[mi][3]);
        }

        if ((((step + 1) << 5) & (b_a8 - 1)) == 0) {
            #pragma unroll
            for (int mi = 0; mi < NG; ++mi) {
                int lm0 = mi * 8 + tgrp * 2;
                int lm1 = lm0 + 1;
                float sc0 = (lm0 < cnt) ? __ldg(x_scale + (size_t)s_idx[lm0] * n_blks + bi) : 0.0f;
                float sc1 = (lm1 < cnt) ? __ldg(x_scale + (size_t)s_idx[lm1] * n_blks + bi) : 0.0f;
                acc_f32[mi][0] = fmaf(static_cast<float>(acc_blk[mi][0]), sc0, acc_f32[mi][0]);
                acc_f32[mi][1] = fmaf(static_cast<float>(acc_blk[mi][1]), sc1, acc_f32[mi][1]);
                acc_f32[mi][2] = fmaf(static_cast<float>(acc_blk[mi][2]), sc0, acc_f32[mi][2]);
                acc_f32[mi][3] = fmaf(static_cast<float>(acc_blk[mi][3]), sc1, acc_f32[mi][3]);
                acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
            }
            ++bi;
        }
        st_w = (st_w == 2) ? 0 : (st_w + 1);
    }
}

// High-throughput Grouped Prefill W13 / W2 tile kernel (Block=256, WARPS_N=8, NI=1).
// NG is the number of 8-token MMA groups reused per decoded K-step:
//   NG=2 -> BM=16 (MIN_BLOCKS=4, T=128..768)
//   NG=4 -> BM=32 (MIN_BLOCKS=3, T=1024..1999)
//   NG=8 -> BM=64 (MIN_BLOCKS=2, T>=2048, 2x weight reuse, 0 bytes stack frame!)
template <int N, int K, bool IS_W13, int NG, int MIN_BLOCKS>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
qwen4_fitq_moe_pf_gemm_bm32_kernel(
    const int4* __restrict__ tile_meta,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tok_idx_sorted,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_wsum,
    const FitqExpertDesc* __restrict__ descs,
    __nv_bfloat16* __restrict__ y_sorted,
    int b_a8
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tiles_ptr) return;
    const int4 tm = tile_meta[t_idx];
    const int e = tm.x;
    const int start = tm.y;
    const int cnt = tm.z; // 1..NG*8
    const int n_base = blockIdx.x * 128;

    const void* w_data = descs[e].data;
    const uint8_t code_id = descs[e].code_id;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tgrp = lane & 3;
    constexpr int K4 = K >> 2;
    constexpr int N_TILES = N >> 4;
    const int n_blks = K / b_a8;

    __shared__ int s_idx[NG * 8];
    union __align__(16) Pf32Sh {
        struct {
            __align__(16) uint32_t s_w[8][288];        // 9 KB (4x64 for cid<=10, 3x96 for cid 11..14, 2x128 for plain8)
            __align__(16) uint32_t s_a[4][NG * 8][12]; // 4-stage, 48B stride = 0-way bank conflicts!
        } kloop;
        float s_ep[8][128];                            // 4 KB
    };
    __shared__ Pf32Sh sh;

    if (tid < cnt) {
        s_idx[tid] = IS_W13 ? tok_idx_sorted[start + tid] : (start + tid);
    }
    __syncthreads();

    const int row_tile = (n_base >> 4) + wid;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const int lr0 = wid * 16 + gid;
    const int lr1 = lr0 + 8;
    const int lm0 = tgrp * 2;
    const int lm1 = lm0 + 1;

    // Rare plain8 (cid == 15): handle out-of-line and return early
    // so acc_f32[NG][4] stays 100% register-resident (0 bytes stack frame, 0 LDL/STL) on all hot paths!
    if (code_id == 15) {
        const FitqExpertDesc desc = descs[e];
        const float c_s8 = fitq_centre_s8_runtime(code_id);
        const float sr0 = __ldg(desc.s_row_eff + n_base + lr0);
        const float sr1 = __ldg(desc.s_row_eff + n_base + lr1);
        for (int mi = 0; mi < NG; ++mi) {
            const int sub_base = mi * 8;
            if (sub_base >= cnt) break;
            const int sub_cnt = min(8, cnt - sub_base);
            const uint32_t* a_row = (gid < sub_cnt) ? (a_u32 + (size_t)s_idx[sub_base + gid] * K4) : nullptr;
            const float* sc0 = (lm0 < sub_cnt) ? (x_scale + (size_t)s_idx[sub_base + lm0] * n_blks) : nullptr;
            const float* sc1 = (lm1 < sub_cnt) ? (x_scale + (size_t)s_idx[sub_base + lm1] * n_blks) : nullptr;
            float4 sub = fitq2_moe_kloop_ni1_rare<N, K>(
                code_id, w_data, a_row, sc0, sc1, sh.kloop.s_w[wid], row_tile, 0, K, b_a8, lane);
            __syncthreads();
            if (lm0 < sub_cnt) {
                float sub0 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_idx[sub_base + lm0]]) : 0.0f;
                sh.s_ep[lm0][lr0] = (sub.x - sub0) * sr0;
                sh.s_ep[lm0][lr1] = (sub.z - sub0) * sr1;
            }
            if (lm1 < sub_cnt) {
                float sub1 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_idx[sub_base + lm1]]) : 0.0f;
                sh.s_ep[lm1][lr0] = (sub.y - sub1) * sr0;
                sh.s_ep[lm1][lr1] = (sub.w - sub1) * sr1;
            }
            __syncthreads();
            if (desc.rot_out == 128 || desc.rot_out <= 1) {
                if (wid < sub_cnt) {
                    epilogue_warp_rot128_store_bf16(
                        sh.s_ep[wid], desc.out_signs, y_sorted + (size_t)(start + sub_base + wid) * N,
                        n_base, N, desc.rot_out, lane);
                }
            } else {
                for (int lm = 0; lm < sub_cnt; ++lm) {
                    fitq_moe_epilogue_rot_other(
                        sh.s_ep[lm], desc.out_signs, y_sorted + (size_t)(start + sub_base + lm) * N,
                        n_base, N, desc.rot_out, tid);
                    __syncthreads();
                }
            }
            __syncthreads();
        }
        return;
    }

    float acc_f32[NG][4];
    #pragma unroll
    for (int mi = 0; mi < NG; ++mi) {
        acc_f32[mi][0] = acc_f32[mi][1] = acc_f32[mi][2] = acc_f32[mi][3] = 0.0f;
    }

    switch (code_id) {
        case 7:
            fitq2_moe_bm32_kloop_const<7,  N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 8:
            fitq2_moe_bm32_kloop_const<8,  N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 6:
            fitq2_moe_bm32_kloop_const<6,  N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 9:
            fitq2_moe_bm32_kloop_const<9,  N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 10:
            fitq2_moe_bm32_kloop_const<10, N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 5:
            fitq2_moe_bm32_kloop_const<5,  N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 11:
            fitq2_moe_bm32_kloop_const_hi<11, N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 12:
            fitq2_moe_bm32_kloop_const_hi<12, N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 13:
            fitq2_moe_bm32_kloop_const_hi<13, N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        case 14:
            fitq2_moe_bm32_kloop_const_hi<14, N, K, NG>(w_data, a_u32, x_scale, s_idx, sh.kloop.s_w[wid], sh.kloop.s_a, acc_f32, row_tile, cnt, b_a8, n_blks, tid, lane);
            break;
        default: {
            // cid in 0..4 (fq0p5..fq1p5): 4-stage low-bit K-loop
            const FitqLowLaneState ls = make_fitq_low_lane_state(code_id, gid, tgrp);
            const uint32_t* streams = static_cast<const uint32_t*>(w_data);
            constexpr int N_STEPS = K >> 5;
            const bool la_active = (tid < NG * 16);
            const int la_lm = tid >> 1;
            const int la_half = tid & 1;
            const bool la_valid = la_active && (la_lm < cnt);
            const uint32_t* la_base = la_valid ? (a_u32 + (size_t)s_idx[la_lm] * K4 + (la_half << 2)) : a_u32;

            auto issue_low = [&](int st, int step) {
                if (la_active) {
                    uint32_t* dst = &sh.kloop.s_a[st][la_lm][la_half << 2];
                    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                    const void* src = la_valid ? (la_base + (step << 3)) : la_base;
                    int src_bytes = la_valid ? 16 : 0;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
                }
                issue_fitq_low_k32_nocommit(ls, streams, sh.kloop.s_w[wid] + (st << 6), row_tile, step << 5, N_TILES, lane);
                asm volatile("cp.async.commit_group;\n");
            };

            issue_low(0, 0);
            issue_low(1, 1);

            int32_t acc_blk[NG][4];
            #pragma unroll
            for (int mi = 0; mi < NG; ++mi) {
                acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
            }
            int bi = 0;
            for (int step = 0; step < N_STEPS; ++step) {
                const int st = step & 3;
                if (step + 2 < N_STEPS) {
                    issue_low((step + 2) & 3, step + 2);
                    asm volatile("cp.async.wait_group 2;\n");
                } else if (step + 1 < N_STEPS) {
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();

                uint32_t a0, a1, a2, a3;
                decode_fitq_low_k32_smem(ls, sh.kloop.s_w[wid] + (st << 6), a0, a1, a2, a3);
                #pragma unroll
                for (int mi = 0; mi < NG; ++mi) {
                    uint32_t b0 = sh.kloop.s_a[st][mi * 8 + gid][tgrp];
                    uint32_t b1 = sh.kloop.s_a[st][mi * 8 + gid][4 + tgrp];
                    mma_s8_m16n8k32(a0, a1, a2, a3, b0, b1,
                                    acc_blk[mi][0], acc_blk[mi][1], acc_blk[mi][2], acc_blk[mi][3]);
                }
                if ((((step + 1) << 5) & (b_a8 - 1)) == 0) {
                    #pragma unroll
                    for (int mi = 0; mi < NG; ++mi) {
                        int m0 = mi * 8 + tgrp * 2;
                        int m1 = m0 + 1;
                        float sc0 = (m0 < cnt) ? __ldg(x_scale + (size_t)s_idx[m0] * n_blks + bi) : 0.0f;
                        float sc1 = (m1 < cnt) ? __ldg(x_scale + (size_t)s_idx[m1] * n_blks + bi) : 0.0f;
                        acc_f32[mi][0] = fmaf(static_cast<float>(acc_blk[mi][0]), sc0, acc_f32[mi][0]);
                        acc_f32[mi][1] = fmaf(static_cast<float>(acc_blk[mi][1]), sc1, acc_f32[mi][1]);
                        acc_f32[mi][2] = fmaf(static_cast<float>(acc_blk[mi][2]), sc0, acc_f32[mi][2]);
                        acc_f32[mi][3] = fmaf(static_cast<float>(acc_blk[mi][3]), sc1, acc_f32[mi][3]);
                        acc_blk[mi][0] = acc_blk[mi][1] = acc_blk[mi][2] = acc_blk[mi][3] = 0;
                    }
                    ++bi;
                }
            }
            break;
        }
    }

    // Load epilogue descriptor fields after K-loop to save 6+ live registers across MMA!
    const FitqExpertDesc desc = descs[e];
    const float c_s8 = fitq_centre_s8_runtime(code_id);
    const float sr0 = __ldg(desc.s_row_eff + n_base + lr0);
    const float sr1 = __ldg(desc.s_row_eff + n_base + lr1);

    // Fully unrolled epilogue keeps acc_f32[NG][4] 100% in registers (0 bytes stack frame, 0 LDL/STL!).
    #pragma unroll
    for (int mi = 0; mi < NG; ++mi) {
        const int m_tile_base = mi * 8;
        if (m_tile_base < cnt) {
            const int m_cnt = min(8, cnt - m_tile_base);
            __syncthreads();
            if (lm0 < m_cnt) {
                float sub0 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_idx[m_tile_base + lm0]]) : 0.0f;
                sh.s_ep[lm0][lr0] = (acc_f32[mi][0] - sub0) * sr0;
                sh.s_ep[lm0][lr1] = (acc_f32[mi][2] - sub0) * sr1;
            }
            if (lm1 < m_cnt) {
                float sub1 = (c_s8 != 0.0f) ? (c_s8 * x_wsum[s_idx[m_tile_base + lm1]]) : 0.0f;
                sh.s_ep[lm1][lr0] = (acc_f32[mi][1] - sub1) * sr0;
                sh.s_ep[lm1][lr1] = (acc_f32[mi][3] - sub1) * sr1;
            }
            __syncthreads();
            if (desc.rot_out == 128 || desc.rot_out <= 1) {
                if (wid < m_cnt) {
                    epilogue_warp_rot128_store_bf16(
                        sh.s_ep[wid], desc.out_signs, y_sorted + (size_t)(start + m_tile_base + wid) * N,
                        n_base, N, desc.rot_out, lane);
                }
            } else {
                for (int lm = 0; lm < m_cnt; ++lm) {
                    fitq_moe_epilogue_rot_other(
                        sh.s_ep[lm], desc.out_signs, y_sorted + (size_t)(start + m_tile_base + lm) * N,
                        n_base, N, desc.rot_out, tid);
                    __syncthreads();
                }
            }
        }
    }
}

// Gather-reduce sorted W2 outputs back to [T, 2048] (128B-coalesced uint4, 8 BF16/thread, optionally fusing gated shared expert!).
__global__ void __launch_bounds__(256)
fitq_moe_pf_gather_reduce_kernel(
    const __nv_bfloat16* __restrict__ out_sorted, // [T * 8, 2048]
    const int32_t* __restrict__ src2dst,          // [T * 8]
    const float* __restrict__ w_sorted,           // [T * 8]
    const __nv_bfloat16* __restrict__ x_in,       // [T, 2048] (only when sh_down != nullptr)
    const __nv_bfloat16* __restrict__ sh_down,    // [T, 2048] or nullptr
    const __nv_bfloat16* __restrict__ w_sh_gate,  // [2048] or nullptr
    __nv_bfloat16* __restrict__ out,              // [T, 2048]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    constexpr int H = Qwen4Config::HIDDEN_SIZE; // 2048 == 256 * 8 BF16s exact!

    __shared__ float s_gate;
    __shared__ float s_red[8];
    if (sh_down != nullptr && w_sh_gate != nullptr) {
        uint4 xv = reinterpret_cast<const uint4*>(x_in + (size_t)t * H)[tid];
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_sh_gate) + tid);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float ldot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fx = __bfloat1622float2(xp[p]);
            float2 fw = __bfloat1622float2(wp[p]);
            ldot = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, ldot));
        }
        float wdot = warp_reduce_sum_f32(ldot);
        if ((tid & 31) == 0) s_red[tid >> 5] = wdot;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                        s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_gate = fast_sigmoid_dev(tot);
        }
        __syncthreads();
    }
    float sh_g = (sh_down != nullptr && w_sh_gate != nullptr) ? s_gate : 0.0f;

    int dst[8];
    float wt[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = src2dst[t * 8 + k];
        dst[k] = d;
        wt[k] = w_sorted[d];
    }

    float acc[8];
    if (sh_down != nullptr) {
        uint4 sv = reinterpret_cast<const uint4*>(sh_down + (size_t)t * H)[tid];
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = __bfloat1622float2(sp[p]);
            acc[2 * p + 0] = sh_g * fs.x;
            acc[2 * p + 1] = sh_g * fs.y;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint4 ev = reinterpret_cast<const uint4*>(out_sorted + (size_t)dst[k] * H)[tid];
        const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&ev);
        float wk = wt[k];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fe = __bfloat1622float2(ep[p]);
            acc[2 * p + 0] = fmaf(wk, fe.x, acc[2 * p + 0]);
            acc[2 * p + 1] = fmaf(wk, fe.y, acc[2 * p + 1]);
        }
    }

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        op[p] = __floats2bfloat162_rn(acc[2 * p + 0], acc[2 * p + 1]);
    }
    reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = ov;
}

// ============================================================================
// 4. Lookup Tables: int8row, exact BF16, and packedrow (Embed & PLE)
// ============================================================================
__global__ void qwen4_fitq_embed_int8row_repeat_hc_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ u8_table,
    const uint16_t* __restrict__ scale_table,
    __nv_bfloat16* __restrict__ hc_out,
    int vocab_size,
    int dim,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    float sc = fitq_f16_bits_to_f32_dev(__ldg(scale_table + tok));
    int n8 = dim >> 3;
    const uint2* src = reinterpret_cast<const uint2*>(u8_table + (size_t)tok * dim);
    __nv_bfloat16* dst_tok = hc_out + (size_t)t * (dim * 4);
    for (int i = tid; i < n8; i += blockDim.x) {
        uint2 raw = __ldg(src + i);
        uint4 v;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
        p[0] = __floats2bfloat162_rn(((int)((raw.x >>  0) & 0xFFu) - 128) * sc, ((int)((raw.x >>  8) & 0xFFu) - 128) * sc);
        p[1] = __floats2bfloat162_rn(((int)((raw.x >> 16) & 0xFFu) - 128) * sc, ((int)((raw.x >> 24) & 0xFFu) - 128) * sc);
        p[2] = __floats2bfloat162_rn(((int)((raw.y >>  0) & 0xFFu) - 128) * sc, ((int)((raw.y >>  8) & 0xFFu) - 128) * sc);
        p[3] = __floats2bfloat162_rn(((int)((raw.y >> 16) & 0xFFu) - 128) * sc, ((int)((raw.y >> 24) & 0xFFu) - 128) * sc);
        #pragma unroll
        for (int hc = 0; hc < 4; ++hc) {
            reinterpret_cast<uint4*>(dst_tok + hc * dim)[i] = v;
        }
    }
}

__global__ void fitq_embed_int8row_lookup_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ u8_table,
    const uint16_t* __restrict__ scale_table,
    __nv_bfloat16* __restrict__ out,
    int vocab_size,
    int dim,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    float sc = fitq_f16_bits_to_f32_dev(__ldg(scale_table + tok));
    int n8 = dim >> 3;
    const uint2* src = reinterpret_cast<const uint2*>(u8_table + (size_t)tok * dim);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * dim);
    for (int i = tid; i < n8; i += blockDim.x) {
        uint2 raw = __ldg(src + i);
        uint4 v;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
        p[0] = __floats2bfloat162_rn(((int)((raw.x >>  0) & 0xFFu) - 128) * sc, ((int)((raw.x >>  8) & 0xFFu) - 128) * sc);
        p[1] = __floats2bfloat162_rn(((int)((raw.x >> 16) & 0xFFu) - 128) * sc, ((int)((raw.x >> 24) & 0xFFu) - 128) * sc);
        p[2] = __floats2bfloat162_rn(((int)((raw.y >>  0) & 0xFFu) - 128) * sc, ((int)((raw.y >>  8) & 0xFFu) - 128) * sc);
        p[3] = __floats2bfloat162_rn(((int)((raw.y >> 16) & 0xFFu) - 128) * sc, ((int)((raw.y >> 24) & 0xFFu) - 128) * sc);
        dst[i] = v;
    }
}

__device__ __forceinline__ int64_t fitq_py_mod_i64(int64_t a, int64_t m) {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

__device__ __forceinline__ int64_t fitq_ple_head_gid(
    int32_t s0, int32_t s1, int32_t s2,
    int h,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes
) {
    int64_t m2 = ((int64_t)s0 * multipliers[0]) ^ ((int64_t)s1 * multipliers[1]);
    int64_t m = (h < 8) ? m2 : (m2 ^ ((int64_t)s2 * multipliers[2]));
    return fitq_py_mod_i64(m, head_vocab_sizes[h]) + head_offsets[h];
}

__device__ __forceinline__ void fitq_ple_gather_one_token_int8row(
    int32_t s0, int32_t s1, int32_t s2,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_u8,
    const uint16_t* __restrict__ ngram_scale,
    __nv_bfloat16* __restrict__ dst_row,
    int tid
) {
    int h = tid >> 4;     // 0..15
    int hlane = tid & 15; // 0..15 -> 8 values/lane = 128 values
    int64_t gid = fitq_ple_head_gid(s0, s1, s2, h, multipliers, head_offsets, head_vocab_sizes);
    float sc = fitq_f16_bits_to_f32_dev(__ldg(ngram_scale + gid));
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(ngram_u8 + (size_t)gid * 128) + hlane);

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    op[0] = __floats2bfloat162_rn(((int)((raw.x >>  0) & 0xFFu) - 128) * sc, ((int)((raw.x >>  8) & 0xFFu) - 128) * sc);
    op[1] = __floats2bfloat162_rn(((int)((raw.x >> 16) & 0xFFu) - 128) * sc, ((int)((raw.x >> 24) & 0xFFu) - 128) * sc);
    op[2] = __floats2bfloat162_rn(((int)((raw.y >>  0) & 0xFFu) - 128) * sc, ((int)((raw.y >>  8) & 0xFFu) - 128) * sc);
    op[3] = __floats2bfloat162_rn(((int)((raw.y >> 16) & 0xFFu) - 128) * sc, ((int)((raw.y >> 24) & 0xFFu) - 128) * sc);
    reinterpret_cast<uint4*>(dst_row + h * 128)[hlane] = out_u4;
}

__device__ __forceinline__ void fitq_ple_gather_one_token_bf16(
    int32_t s0, int32_t s1, int32_t s2,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const __nv_bfloat16* __restrict__ ngram_bf16,
    __nv_bfloat16* __restrict__ dst_row,
    int tid
) {
    int h = tid >> 4;     // 0..15
    int hlane = tid & 15; // 0..15 -> 8 BF16s (16B) per lane = 128 BF16s
    int64_t gid = fitq_ple_head_gid(s0, s1, s2, h, multipliers, head_offsets, head_vocab_sizes);
    uint4 v = __ldg(reinterpret_cast<const uint4*>(ngram_bf16 + (size_t)gid * 128) + hlane);
    reinterpret_cast<uint4*>(dst_row + h * 128)[hlane] = v;
}

// Decode a single 128-value short packedrow ring for PLE head `h` (16 threads per head -> 8 values/thread).
__device__ __forceinline__ uint32_t extract_short128_window(
    const uint32_t* __restrict__ w, int t, int L, int kS_c, int B
) {
    int sb = kS_c * (t + 1) - L;
    if (sb < 0) sb += B;
    uint32_t st = 0;
    for (int i = 0; i < L; ++i) {
        int pos = sb + i;
        if (pos >= B) pos -= B;
        uint32_t bit = (w[pos >> 5] >> (31 - (pos & 31))) & 1u;
        st = (st << 1) | bit;
    }
    return st;
}

__device__ __forceinline__ void fitq_ple_gather_one_token_packedrow(
    int32_t s0, int32_t s1, int32_t s2,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint32_t* __restrict__ ngram_streams,
    const uint16_t* __restrict__ ngram_scale,
    int row_words,
    float unit,
    uint8_t code_id,
    __nv_bfloat16* __restrict__ dst_row,
    int tid
) {
    // 16 heads * 16 lanes = 256 threads; each lane decodes 2 quads = 8 consecutive values of the 128-val row!
    static constexpr int kV[15]      = {16, 16,  8,  8,  8,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4};
    static constexpr int kL[15]      = {32, 32, 32, 32, 32, 32, 32, 32, 32, 24, 32, 32, 32, 24, 32};
    static constexpr int kKSc[15]    = { 8, 12,  8, 10, 12,  7,  8, 10,  8,  6,  8, 10,  8,  6,  8};
    static constexpr int kFbits[15]  = { 0,  0,  0,  0,  0,  0,  0,  0,  1,  2,  2,  2,  3,  4,  4};
    static constexpr int kSc[15]     = { 1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  4,  3,  3};
    static constexpr int kDelta[15]  = { 0,  0,  0,  0,  0,  0,  0,  0,  8,  4,  4,  4,  7,  4,  4};
    static constexpr int kFam[15]    = {19, 17, 16,  1,  1,  1,  2,  2,  1,  1,  2,  2,  2,  2,  3};
    static constexpr float kCen[15]  = {1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
                                        19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f};

    int cid = min((int)code_id, 14);
    int h = tid >> 4;
    int hlane = tid & 15;
    int64_t gid = fitq_ple_head_gid(s0, s1, s2, h, multipliers, head_offsets, head_vocab_sizes);
    const uint32_t* w = ngram_streams + (size_t)gid * row_words;
    float sc = fitq_f16_bits_to_f32_dev(__ldg(ngram_scale + gid));
    float u_eff = unit * sc;
    float cen = kCen[cid];

    int V = kV[cid], L = kL[cid], kS_c = kKSc[cid], fb = kFbits[cid], fam = kFam[cid];
    int n_steps = 128 / V;
    int B = n_steps * kS_c;
    int wc = (B + 31) / 32;

    uint32_t qwords[2];
    #pragma unroll
    for (int qi_pair = 0; qi_pair < 2; ++qi_pair) {
        int elem_quad = hlane * 2 + qi_pair; // 0..31 (each quad = 4 elements)
        int t = (elem_quad * 4) / V;
        int q = ((elem_quad * 4) % V) >> 2;
        uint32_t st = extract_short128_window(w, t, L, kS_c, B);
        uint32_t A = st * fitq_k0(t & 3);
        uint32_t Bw = st * fitq_k1(t & 3);
        uint32_t cw = 0;
        if (fam == 19) cw = (A >> (2 * q)) & 0x03030303u;
        else if (fam == 17) { uint32_t S = A - ((A >> 1) & 0x55555555u); cw = (S >> (2 * q)) & 0x03030303u; }
        else if (fam == 16) cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
        else if (fam == 1) { uint32_t X = (q == 0) ? A : Bw; cw = (X & 0x0F0F0F0Fu) + ((X >> 4) & 0x0F0F0F0Fu); }
        else if (fam == 2) cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (Bw & 0x0F0F0F0Fu);
        else cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu);

        uint32_t fv = 0;
        if (fb > 0) {
            const uint32_t* wf = w + wc;
            if (fb == 1) fv = (wf[t >> 3] >> (t & 7)) & 0x01010101u;
            else if (fb == 2) fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
            else if (fb == 4) { uint32_t u = wf[t >> 1]; fv = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu); }
            else {
                int g = t >> 3, s = t & 7;
                if (s < 6) { uint32_t u = wf[3 * g + (s >> 1)]; fv = ((s & 1) ? (u >> 3) : u) & 0x07070707u; }
                else if (s == 6) fv = ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
                else fv = ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
            }
        }
        qwords[qi_pair] = (uint32_t)kSc[cid] * cw + (uint32_t)kDelta[cid] * fv;
    }

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    op[0] = __floats2bfloat162_rn(((float)((qwords[0] >>  0) & 0xFFu) - cen) * u_eff,
                                  ((float)((qwords[0] >>  8) & 0xFFu) - cen) * u_eff);
    op[1] = __floats2bfloat162_rn(((float)((qwords[0] >> 16) & 0xFFu) - cen) * u_eff,
                                  ((float)((qwords[0] >> 24) & 0xFFu) - cen) * u_eff);
    op[2] = __floats2bfloat162_rn(((float)((qwords[1] >>  0) & 0xFFu) - cen) * u_eff,
                                  ((float)((qwords[1] >>  8) & 0xFFu) - cen) * u_eff);
    op[3] = __floats2bfloat162_rn(((float)((qwords[1] >> 16) & 0xFFu) - cen) * u_eff,
                                  ((float)((qwords[1] >> 24) & 0xFFu) - cen) * u_eff);
    reinterpret_cast<uint4*>(dst_row + h * 128)[hlane] = out_u4;
}

template <int MODE> // 0=int8row, 1=bf16, 2=packedrow
__global__ void qwen4_fitq_ple_ngram_gather_prefill_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ ple_tok_hist,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const void* __restrict__ table_data,
    const uint16_t* __restrict__ table_scale,
    int row_words,
    float unit,
    uint8_t code_id,
    __nv_bfloat16* __restrict__ emb_out,
    int B,
    int total_T
) {
    int gtok = blockIdx.x;
    if (gtok >= total_T) return;
    int b = 0;
    while (b + 1 < B && cu_seqlens[b + 1] <= gtok) ++b;
    int bos = cu_seqlens[b];
    int ti = gtok - bos;
    int slot = state_slots[b];

    int32_t prev0 = ple_tok_hist[slot * 2 + 0];
    int32_t prev1 = ple_tok_hist[slot * 2 + 1];
    int32_t s0 = token_ids[gtok];
    int32_t p1 = (ti >= 1) ? token_ids[gtok - 1] : prev1;
    int32_t p2 = (ti >= 2) ? token_ids[gtok - 2] : ((ti == 1) ? prev1 : prev0);
    constexpr int32_t EOS = Qwen4Config::EOS_TOKEN_0;
    int32_t s1 = p1;
    int32_t s2 = (p1 == EOS) ? EOS : p2;

    __nv_bfloat16* dst = emb_out + (size_t)gtok * Qwen4Config::PLE_EMBED_DIM;
    if constexpr (MODE == 0) {
        fitq_ple_gather_one_token_int8row(
            s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
            static_cast<const uint8_t*>(table_data), table_scale, dst, threadIdx.x);
    } else if constexpr (MODE == 1) {
        fitq_ple_gather_one_token_bf16(
            s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
            static_cast<const __nv_bfloat16*>(table_data), dst, threadIdx.x);
    } else {
        fitq_ple_gather_one_token_packedrow(
            s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
            static_cast<const uint32_t*>(table_data), table_scale,
            row_words, unit, code_id, dst, threadIdx.x);
    }
}

__global__ void qwen4_fitq_ple_update_tok_hist_prefill_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ ple_tok_hist,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int len = eos - bos;
    if (len <= 0) return;
    int slot = state_slots[b];
    if (len == 1) {
        ple_tok_hist[slot * 2 + 0] = ple_tok_hist[slot * 2 + 1];
        ple_tok_hist[slot * 2 + 1] = token_ids[bos];
    } else {
        ple_tok_hist[slot * 2 + 0] = token_ids[eos - 2];
        ple_tok_hist[slot * 2 + 1] = token_ids[eos - 1];
    }
}

template <int MODE>
__global__ void qwen4_fitq_ple_ngram_gather_decode_verify_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ ple_tok_hist,
    int32_t* __restrict__ ple_tok_hist_inter,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const void* __restrict__ table_data,
    const uint16_t* __restrict__ table_scale,
    int row_words,
    float unit,
    uint8_t code_id,
    __nv_bfloat16* __restrict__ emb_out,
    int B,
    int q_len,
    bool commit_inplace
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int slot = state_slots[b];

    int32_t prev0 = ple_tok_hist[slot * 2 + 0];
    int32_t prev1 = ple_tok_hist[slot * 2 + 1];
    constexpr int32_t EOS = Qwen4Config::EOS_TOKEN_0;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok_idx = b * q_len + qi;
        int32_t s0 = token_ids[tok_idx];
        int32_t s1 = prev1;
        int32_t s2 = (prev1 == EOS) ? EOS : prev0;

        __nv_bfloat16* dst = emb_out + (size_t)tok_idx * Qwen4Config::PLE_EMBED_DIM;
        if constexpr (MODE == 0) {
            fitq_ple_gather_one_token_int8row(
                s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
                static_cast<const uint8_t*>(table_data), table_scale, dst, tid);
        } else if constexpr (MODE == 1) {
            fitq_ple_gather_one_token_bf16(
                s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
                static_cast<const __nv_bfloat16*>(table_data), dst, tid);
        } else {
            fitq_ple_gather_one_token_packedrow(
                s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
                static_cast<const uint32_t*>(table_data), table_scale,
                row_words, unit, code_id, dst, tid);
        }

        prev0 = prev1;
        prev1 = s0;
        if (!commit_inplace && ple_tok_hist_inter != nullptr && tid == 0) {
            ple_tok_hist_inter[((size_t)b * q_len + qi) * 2 + 0] = prev0;
            ple_tok_hist_inter[((size_t)b * q_len + qi) * 2 + 1] = prev1;
        }
    }
    if (commit_inplace && tid == 0) {
        ple_tok_hist[slot * 2 + 0] = prev0;
        ple_tok_hist[slot * 2 + 1] = prev1;
    }
}

// ============================================================================
// 5. Load-Time GPU Unpack & Unrotate to BF16 (Vision tower, HC, DFlash2 small layers)
// ============================================================================
template <int CODE_ID>
__global__ void fitq_unpack_to_f32_kernel(
    const void* __restrict__ data,
    const float* __restrict__ s_row_eff,
    float* __restrict__ out_f32, // [N, K]
    int N,
    int K
) {
    if constexpr (CODE_ID == 15) {
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t tot = (size_t)N * K;
        if (idx >= tot) return;
        int r = static_cast<int>(idx / K);
        int q = static_cast<int>(static_cast<const uint8_t*>(data)[idx]) - 128;
        out_f32[idx] = static_cast<float>(q) * s_row_eff[r];
    } else {
        // Grid: (N/16, K/16), Block: 64 (each thread decodes 1 quad = 4 elements)
        int nt = blockIdx.x;
        int kt = blockIdx.y;
        int n_tiles = N >> 4;
        if (nt >= n_tiles || kt >= (K >> 4)) return;
        constexpr int W = fitq_tile_words<CODE_ID>();
        constexpr float C_S8 = fitq_centre_s8<CODE_ID>();
        const uint32_t* tw = static_cast<const uint32_t*>(data) + ((size_t)kt * n_tiles + nt) * W;

        __shared__ uint32_t s_w[48];
        if (threadIdx.x < W) s_w[threadIdx.x] = tw[threadIdx.x];
        __syncthreads();

        int dr = threadIdx.x >> 2;      // 0..15
        int dc_quad = threadIdx.x & 3;  // 0..3
        uint32_t q4 = decode_fitq2_quad_s8<CODE_ID>(s_w, dr, dc_quad);
        int r = nt * 16 + dr;
        float sr = s_row_eff[r];
        float* dst = out_f32 + (size_t)r * K + kt * 16 + dc_quad * 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int8_t qs = static_cast<int8_t>((q4 >> (8 * e)) & 0xFFu);
            dst[e] = (static_cast<float>(qs) - C_S8) * sr;
        }
    }
}

__global__ void fitq_unrotate_rows_kernel(
    float* __restrict__ mat, // [N, K]
    const uint32_t* __restrict__ in_signs,
    int N,
    int K,
    int rot_in
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x;
    extern __shared__ float s_x[]; // [rot_in] floats
    float* row = mat + (size_t)r * K;
    for (int base = 0; base < K; base += rot_in) {
        for (int i = tid; i < rot_in; i += blockDim.x) s_x[i] = row[base + i];
        __syncthreads();
        fwht_smem_blocks(s_x, rot_in, rot_in, tid, blockDim.x);
        for (int i = tid; i < rot_in; i += blockDim.x) {
            int gi = base + i;
            float v = s_x[i];
            if (in_signs && ((in_signs[gi >> 5] >> (gi & 31)) & 1u)) v = -v;
            row[gi] = v;
        }
        __syncthreads();
    }
}

__global__ void fitq_unrotate_cols_to_bf16_kernel(
    const float* __restrict__ mat, // [N, K]
    const uint32_t* __restrict__ out_signs,
    __nv_bfloat16* __restrict__ out_bf16, // [N, K]
    int N,
    int K,
    int rot_out
) {
    int c = blockIdx.x;
    if (c >= K) return;
    int tid = threadIdx.x;
    extern __shared__ float s_y[]; // [rot_out] floats
    for (int base = 0; base < N; base += rot_out) {
        for (int i = tid; i < rot_out; i += blockDim.x) s_y[i] = mat[(size_t)(base + i) * K + c];
        __syncthreads();
        fwht_smem_blocks(s_y, rot_out, rot_out, tid, blockDim.x);
        for (int i = tid; i < rot_out; i += blockDim.x) {
            int gr = base + i;
            float v = s_y[i];
            if (out_signs && ((out_signs[gr >> 5] >> (gr & 31)) & 1u)) v = -v;
            out_bf16[(size_t)gr * K + c] = __float2bfloat16(v);
        }
        __syncthreads();
    }
}

__global__ void fitq_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

template <int CODE_ID>
void launch_unpack_to_f32_typed(const FitqLinearWeight& W, float* d_f32_tmp, cudaStream_t stream) {
    if constexpr (CODE_ID == 15) {
        size_t tot = (size_t)W.N * W.K;
        fitq_unpack_to_f32_kernel<15><<<(int)((tot + 255) / 256), 256, 0, stream>>>(
            W.data, W.s_row_eff, d_f32_tmp, W.N, W.K);
    } else {
        dim3 grid(W.N >> 4, W.K >> 4);
        fitq_unpack_to_f32_kernel<CODE_ID><<<grid, 64, 0, stream>>>(
            W.data, W.s_row_eff, d_f32_tmp, W.N, W.K);
    }
}

template <typename InT>
void launch_rot_in_quant_a8_impl(
    const InT* x_in,
    const uint32_t* in_signs,
    int8_t* a_i8_out,
    float* act_scale_out,
    float* act_wsum_out,
    int M,
    int K,
    int rot_in,
    int a8_block_size,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    int b_a8 = fitq_kernel_effective_b_a8(K, a8_block_size);
    if (b_a8 == 128 && (K & 127) == 0 && (rot_in == 128 || rot_in == 1)) {
        if (rot_in == 128) {
            launch_kernel_pdl(fitq_rot128_quant_a8_b128_kernel<InT, true>, dim3(M), dim3(256), 0, stream,
                x_in, in_signs, a_i8_out, act_scale_out, act_wsum_out, M, K);
        } else {
            launch_kernel_pdl(fitq_rot128_quant_a8_b128_kernel<InT, false>, dim3(M), dim3(256), 0, stream,
                x_in, static_cast<const uint32_t*>(nullptr), a_i8_out, act_scale_out, act_wsum_out, M, K);
        }
        return;
    }
    int chunk = (K <= 8192) ? K : std::max(rot_in, b_a8);
    size_t smem = static_cast<size_t>(chunk) * sizeof(float);
    fitq_rot_in_quant_a8_general_kernel<InT><<<M, 256, smem, stream>>>(
        x_in, in_signs, a_i8_out, act_scale_out, act_wsum_out, M, K, rot_in, b_a8);
}

// ============================================================================
// 5b. Rotated-Basis BF16 Prefill Kernels (M >= 128 -> cuBLAS BF16 Tensor Core!)
//     Zero-CTA-barrier warp-per-tile uint4 unpack for packed codes; uint2->uint4 for plain8!
// ============================================================================
template <int CODE_ID>
__global__ void __launch_bounds__(128)
fitq_unpack_to_bf16_kernel(
    const void* __restrict__ data,
    const float* __restrict__ s_row_eff,
    __nv_bfloat16* __restrict__ out_bf16, // [N, K] rotated basis (NO weight unrotate!)
    int N,
    int K
) {
    if constexpr (CODE_ID == 15) {
        size_t idx8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t k8 = static_cast<size_t>(K >> 3);
        size_t tot8 = static_cast<size_t>(N) * k8;
        if (idx8 >= tot8) return;
        int r = static_cast<int>(idx8 / k8);
        float sr = __ldg(s_row_eff + r);
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(data) + idx8);
        uint4 v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&v);
        op[0] = __floats2bfloat162_rn(((int)((raw.x >>  0) & 0xFFu) - 128) * sr, ((int)((raw.x >>  8) & 0xFFu) - 128) * sr);
        op[1] = __floats2bfloat162_rn(((int)((raw.x >> 16) & 0xFFu) - 128) * sr, ((int)((raw.x >> 24) & 0xFFu) - 128) * sr);
        op[2] = __floats2bfloat162_rn(((int)((raw.y >>  0) & 0xFFu) - 128) * sr, ((int)((raw.y >>  8) & 0xFFu) - 128) * sr);
        op[3] = __floats2bfloat162_rn(((int)((raw.y >> 16) & 0xFFu) - 128) * sr, ((int)((raw.y >> 24) & 0xFFu) - 128) * sr);
        reinterpret_cast<uint4*>(out_bf16)[idx8] = v;
    } else {
        const int wid = threadIdx.x >> 5;   // 0..3 (4 tiles per CTA)
        const int lane = threadIdx.x & 31;  // 0..31
        const int n_tiles = N >> 4;
        const int k_tiles = K >> 4;
        const int tile_idx = blockIdx.x * 4 + wid;
        if (tile_idx >= n_tiles * k_tiles) return;
        const int kt = tile_idx / n_tiles;
        const int nt = tile_idx - kt * n_tiles;

        constexpr int W = fitq_tile_words<CODE_ID>();
        constexpr float C_S8 = fitq_centre_s8<CODE_ID>();
        const uint32_t* tw = static_cast<const uint32_t*>(data) + (size_t)tile_idx * W;

        __shared__ __align__(16) uint32_t s_w[4][48];
        if constexpr ((W & 3) == 0) {
            constexpr int C16 = W >> 2;
            if (lane < C16) {
                *reinterpret_cast<uint4*>(s_w[wid] + (lane << 2)) = __ldg(reinterpret_cast<const uint4*>(tw) + lane);
            }
        } else {
            constexpr int C8 = W >> 1;
            if (lane < C8) {
                *reinterpret_cast<uint2*>(s_w[wid] + (lane << 1)) = __ldg(reinterpret_cast<const uint2*>(tw) + lane);
            }
        }
        __syncwarp();

        const int dr = lane >> 1;  // 0..15
        const int h = lane & 1;    // 0 -> cols 0..7, 1 -> cols 8..15
        uint32_t q4_0 = decode_fitq2_quad_s8<CODE_ID>(s_w[wid], dr, h * 2);
        uint32_t q4_1 = decode_fitq2_quad_s8<CODE_ID>(s_w[wid], dr, h * 2 + 1);
        const int r = nt * 16 + dr;
        const float sr = __ldg(s_row_eff + r);
        uint4 out_u4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        op[0] = __floats2bfloat162_rn((static_cast<float>(static_cast<int8_t>((q4_0 >>  0) & 0xFFu)) - C_S8) * sr,
                                      (static_cast<float>(static_cast<int8_t>((q4_0 >>  8) & 0xFFu)) - C_S8) * sr);
        op[1] = __floats2bfloat162_rn((static_cast<float>(static_cast<int8_t>((q4_0 >> 16) & 0xFFu)) - C_S8) * sr,
                                      (static_cast<float>(static_cast<int8_t>((q4_0 >> 24) & 0xFFu)) - C_S8) * sr);
        op[2] = __floats2bfloat162_rn((static_cast<float>(static_cast<int8_t>((q4_1 >>  0) & 0xFFu)) - C_S8) * sr,
                                      (static_cast<float>(static_cast<int8_t>((q4_1 >>  8) & 0xFFu)) - C_S8) * sr);
        op[3] = __floats2bfloat162_rn((static_cast<float>(static_cast<int8_t>((q4_1 >> 16) & 0xFFu)) - C_S8) * sr,
                                      (static_cast<float>(static_cast<int8_t>((q4_1 >> 24) & 0xFFu)) - C_S8) * sr);
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)r * K + kt * 16 + h * 8) = out_u4;
    }
}

template <int CODE_ID>
void launch_unpack_to_bf16_typed(const FitqLinearWeight& W, __nv_bfloat16* d_bf16, cudaStream_t stream) {
    if constexpr (CODE_ID == 15) {
        size_t tot8 = (size_t)W.N * (size_t)(W.K >> 3);
        fitq_unpack_to_bf16_kernel<15><<<(int)((tot8 + 127) / 128), 128, 0, stream>>>(W.data, W.s_row_eff, d_bf16, W.N, W.K);
    } else {
        int total_tiles = (W.N >> 4) * (W.K >> 4);
        fitq_unpack_to_bf16_kernel<CODE_ID><<<(total_tiles + 3) / 4, 128, 0, stream>>>(W.data, W.s_row_eff, d_bf16, W.N, W.K);
    }
}

// Fast zero-SMEM warp-per-128-block BF16 Hadamard transform:
//   IN_SIGNS_BEFORE == true:  sign_in -> H_128 (input rotation R_in)
//   IN_SIGNS_BEFORE == false: H_128 -> sign_out (output inverse rotation R_out^-1, in-place with ld stride)
template <bool SIGNS_BEFORE>
__global__ void __launch_bounds__(256)
fitq_hadamard128_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ signs,
    __nv_bfloat16* __restrict__ dst,
    int M,
    int D,
    int ld_src,
    int ld_dst
) {
    const int n_blks = D >> 7;
    const int gblk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int total_blks = M * n_blks;
    if (gblk >= total_blks) return;
    const int m = gblk / n_blks;
    const int blk = gblk - m * n_blks;
    const int lane = threadIdx.x & 31;
    const int base = blk << 7;
    const __nv_bfloat16* srow = src + (size_t)m * ld_src + base;
    __nv_bfloat16* drow = dst + (size_t)m * ld_dst + base;

    float v[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float x = __bfloat162float(srow[(p << 5) + lane]);
        if constexpr (SIGNS_BEFORE) {
            if (signs && ((__ldg(signs + ((blk << 2) + p)) >> lane) & 1u)) x = -x;
        }
        v[p] = x;
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = fwht_warp32(v[p], lane);
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    constexpr float INV_SQRT_128 = 0.08838834764831844299f;
    v[0] = (a0 + a2) * INV_SQRT_128;
    v[1] = (a1 + a3) * INV_SQRT_128;
    v[2] = (a0 - a2) * INV_SQRT_128;
    v[3] = (a1 - a3) * INV_SQRT_128;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float x = v[p];
        if constexpr (!SIGNS_BEFORE) {
            if (signs && ((__ldg(signs + ((blk << 2) + p)) >> lane) & 1u)) x = -x;
        }
        drow[(p << 5) + lane] = __float2bfloat16(x);
    }
}

template <bool SIGNS_BEFORE>
__global__ void fitq_hadamard_general_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ signs,
    __nv_bfloat16* __restrict__ dst,
    int M,
    int D,
    int ld_src,
    int ld_dst,
    int rot_b
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    extern __shared__ float s_x[]; // [rot_b]
    const __nv_bfloat16* srow = src + (size_t)m * ld_src;
    __nv_bfloat16* drow = dst + (size_t)m * ld_dst;
    for (int base = 0; base < D; base += rot_b) {
        for (int i = tid; i < rot_b; i += blockDim.x) {
            int gi = base + i;
            float v = __bfloat162float(srow[gi]);
            if constexpr (SIGNS_BEFORE) {
                if (rot_b > 1 && signs && ((signs[gi >> 5] >> (gi & 31)) & 1u)) v = -v;
            }
            s_x[i] = v;
        }
        __syncthreads();
        if (rot_b > 1) fwht_smem_blocks(s_x, rot_b, rot_b, tid, blockDim.x);
        for (int i = tid; i < rot_b; i += blockDim.x) {
            int gi = base + i;
            float v = s_x[i];
            if constexpr (!SIGNS_BEFORE) {
                if (rot_b > 1 && signs && ((signs[gi >> 5] >> (gi & 31)) & 1u)) v = -v;
            }
            drow[gi] = __float2bfloat16(v);
        }
        __syncthreads();
    }
}

} // namespace

// ============================================================================
// Public Launch Entrypoints
// ============================================================================
void fitq_rot_in_bf16_launch(
    const __nv_bfloat16* x_bf16,
    const uint32_t* in_signs,
    __nv_bfloat16* x_rot_out,
    int M,
    int K,
    int rot_in,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    if (rot_in <= 1) {
        if (x_rot_out != x_bf16) {
            CUDA_CHECK(cudaMemcpyAsync(x_rot_out, x_bf16, (size_t)M * K * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (rot_in == 128 && (K & 127) == 0) {
        int total_blks = M * (K >> 7);
        int grid = (total_blks + 7) >> 3;
        fitq_hadamard128_bf16_kernel<true><<<grid, 256, 0, stream>>>(
            x_bf16, in_signs, x_rot_out, M, K, K, K);
        return;
    }
    size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
    fitq_hadamard_general_bf16_kernel<true><<<M, 256, smem, stream>>>(
        x_bf16, in_signs, x_rot_out, M, K, K, K, rot_in);
}

void fitq_gemm_prefill_bf16_prerot_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* x_rot_bf16,
    const FitqLinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* d_bf16_w_scratch,
    int M,
    cudaStream_t stream,
    int ld_y
) {
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    if (ld_y <= 0) ld_y = W.N;
    // 1) Unpack W_tilde [N, K] directly to rotated-basis BF16 (no weight unrotate!)
    FITQ2_DISPATCH_CODE(W.code_id, launch_unpack_to_bf16_typed, W, d_bf16_w_scratch, stream);
    // 2) cuBLAS BF16 Tensor Core GEMM: Y_rot [M, ld_y] = X_rot [M, K] @ W_tilde [N, K]^T
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        d_bf16_w_scratch, CUDA_R_16BF, W.K,
        x_rot_bf16, CUDA_R_16BF, W.K,
        &beta,
        Y, CUDA_R_16BF, ld_y,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    // 3) Apply R_out^-1 in-place on Y [M, N]
    if (W.rot_out > 1) {
        if (W.rot_out == 128 && (W.N & 127) == 0) {
            int total_blks = M * (W.N >> 7);
            int grid = (total_blks + 7) >> 3;
            fitq_hadamard128_bf16_kernel<false><<<grid, 256, 0, stream>>>(
                Y, W.out_signs, Y, M, W.N, ld_y, ld_y);
        } else {
            size_t smem = static_cast<size_t>(W.rot_out) * sizeof(float);
            fitq_hadamard_general_bf16_kernel<false><<<M, 256, smem, stream>>>(
                Y, W.out_signs, Y, M, W.N, ld_y, ld_y, W.rot_out);
        }
    }
}

void fitq_rot_in_quant_a8_launch(
    const __nv_bfloat16* x_bf16,
    const uint32_t* in_signs,
    int8_t* a_i8_out,
    float* act_scale_out,
    float* act_wsum_out,
    int M,
    int K,
    int rot_in,
    int a8_block_size,
    cudaStream_t stream
) {
    launch_rot_in_quant_a8_impl<__nv_bfloat16>(
        x_bf16, in_signs, a_i8_out, act_scale_out, act_wsum_out, M, K, rot_in, a8_block_size, stream);
}

void fitq_rot_in_quant_a8_f32_launch(
    const float* x_f32,
    const uint32_t* in_signs,
    int8_t* a_i8_out,
    float* act_scale_out,
    float* act_wsum_out,
    int M,
    int K,
    int rot_in,
    int a8_block_size,
    cudaStream_t stream
) {
    launch_rot_in_quant_a8_impl<float>(
        x_f32, in_signs, a_i8_out, act_scale_out, act_wsum_out, M, K, rot_in, a8_block_size, stream);
}

void fitq_gemm_prequant_launch(
    const int8_t* a_i8,
    const float* act_scale,
    const float* act_wsum,
    const FitqLinearWeight& W,
    __nv_bfloat16* Y,
    float* d_splitk_buf,
    int M,
    cudaStream_t stream,
    int ld_y,
    size_t splitk_floats
) {
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    if (ld_y <= 0) ld_y = W.N;
    FITQ2_DISPATCH_CODE(W.code_id, launch_fitq_gemm_typed,
                        a_i8, act_scale, act_wsum, W, static_cast<void*>(Y),
                        d_splitk_buf, M, ld_y, splitk_floats, false, stream);
}

void fitq_gemm_prequant_f32_launch(
    const int8_t* a_i8,
    const float* act_scale,
    const float* act_wsum,
    const FitqLinearWeight& W,
    float* Y_f32,
    int M,
    cudaStream_t stream
) {
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    FITQ2_DISPATCH_CODE(W.code_id, launch_fitq_gemm_typed,
                        a_i8, act_scale, act_wsum, W, static_cast<void*>(Y_f32),
                        nullptr, M, W.N, 0, true, stream);
}

void fitq_linear_launch(
    const __nv_bfloat16* X,
    const FitqLinearWeight& W,
    __nv_bfloat16* Y,
    FitqActScratch& scratch,
    int M,
    cudaStream_t stream,
    int ld_y,
    cublasHandle_t cublas
) {
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    if (M >= 128 && cublas != nullptr && scratch.bf16_w_scratch != nullptr &&
        scratch.x_rot_bf16 != nullptr && (size_t)W.N * (size_t)W.K <= scratch.bf16_w_scratch_elems) {
        const __nv_bfloat16* x_in = (W.rot_in > 1) ? scratch.x_rot_bf16 : X;
        if (W.rot_in > 1) {
            fitq_rot_in_bf16_launch(X, W.in_signs, scratch.x_rot_bf16, M, W.K, W.rot_in, stream);
        }
        fitq_gemm_prefill_bf16_prerot_launch(cublas, x_in, W, Y, scratch.bf16_w_scratch, M, stream, ld_y);
        return;
    }
    fitq_rot_in_quant_a8_launch(
        X, W.in_signs, scratch.a_i8, scratch.act_scale, scratch.act_wsum,
        M, W.K, W.rot_in, W.a8_block_size, stream);
    fitq_gemm_prequant_launch(
        scratch.a_i8, scratch.act_scale, scratch.act_wsum, W, Y,
        scratch.splitk_buf, M, stream, ld_y, scratch.splitk_floats);
}

void qwen4_moe_fitq_decode_launch(
    const __nv_bfloat16* x_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* w13_in_signs,
    uint16_t w13_rot_in,
    int a8_block_size,
    const FitqExpertDesc* d_w13_descs,
    const FitqExpertDesc* d_w2_descs,
    int8_t* d_x_i8,
    float* d_x_scale,
    float* d_x_wsum,
    __nv_bfloat16* d_w13_out,
    int8_t* d_mid_i8,
    float* d_mid_scale,
    float* d_mid_wsum,
    float* d_partial_f32,
    int32_t* d_grp_buf,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    bool already_grouped
) {
    if (T <= 0) return;
    const int total_slots = T * Qwen4Config::TOP_K;
    const int b_a8_w13 = fitq_kernel_effective_b_a8(Qwen4Config::HIDDEN_SIZE, a8_block_size);
    const int b_a8_w2  = fitq_kernel_effective_b_a8(Qwen4Config::MOE_INTER, a8_block_size);

    fitq_rot_in_quant_a8_launch(
        x_in, w13_in_signs, d_x_i8, d_x_scale, d_x_wsum,
        T, Qwen4Config::HIDDEN_SIZE, w13_rot_in, a8_block_size, stream);

    const bool use_group = (T > 1);
    int32_t* grp_expert = d_grp_buf;
    int32_t* grp_count  = d_grp_buf + total_slots;
    int32_t* grp_slots  = d_grp_buf + total_slots * 2;
    if (use_group && !already_grouped) {
        fitq_moe_group_decode_kernel<<<1, Qwen4Config::NUM_EXPERTS, 0, stream>>>(
            topk_ids, grp_expert, grp_count, grp_slots, total_slots);
    }

    // Keep WARPS_K=2 Grid=(8, total_slots) for decode (T <= 16): preserves 2x CTA parallelism & 2x shorter
    // K-loop on high-SM GPUs (critical at T=1..8) AND exact FP32 accumulation order (bit-exact greedy parity),
    // while benefiting from 3-stage cp.async specialization for cid 11..14 (fq4p5..fq6) and L2-resident d_w13_out!
    dim3 g_w13(Qwen4Config::MOE_W13_ROWS / 128, total_slots);
    if (use_group) {
        qwen4_fitq_moe_w13_decode_kernel<true><<<g_w13, 512, 0, stream>>>(
            d_x_i8, d_x_scale, d_x_wsum, topk_ids, grp_expert, grp_count, grp_slots,
            d_w13_descs, d_w13_out, b_a8_w13, total_slots);
    } else {
        qwen4_fitq_moe_w13_decode_kernel<false><<<g_w13, 512, 0, stream>>>(
            d_x_i8, d_x_scale, d_x_wsum, topk_ids, nullptr, nullptr, nullptr,
            d_w13_descs, d_w13_out, b_a8_w13, total_slots);
    }

    if (b_a8_w2 == 128 && (w13_rot_in == 128 || w13_rot_in == 1)) {
        qwen4_fitq_moe_swiglu_rot128_a8_b128_kernel<<<total_slots, 128, 0, stream>>>(
            d_w13_out, topk_ids, d_w2_descs, d_mid_i8, d_mid_scale, d_mid_wsum, total_slots);
    } else {
        qwen4_fitq_moe_swiglu_rot_a8_general_kernel<<<total_slots, 256, 0, stream>>>(
            d_w13_out, topk_ids, d_w2_descs, d_mid_i8, d_mid_scale, d_mid_wsum, b_a8_w2, total_slots);
    }

    dim3 g_w2(Qwen4Config::HIDDEN_SIZE / 128, total_slots);
    if (use_group) {
        qwen4_fitq_moe_w2_decode_kernel<true><<<g_w2, 256, 0, stream>>>(
            d_mid_i8, d_mid_scale, d_mid_wsum, topk_ids, topk_weights,
            grp_expert, grp_count, grp_slots, d_w2_descs, d_partial_f32, b_a8_w2, total_slots);
    } else {
        qwen4_fitq_moe_w2_decode_kernel<false><<<g_w2, 256, 0, stream>>>(
            d_mid_i8, d_mid_scale, d_mid_wsum, topk_ids, topk_weights,
            nullptr, nullptr, nullptr, d_w2_descs, d_partial_f32, b_a8_w2, total_slots);
    }

    if (out != nullptr) {
        dim3 g_red((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
        fitq_moe_sum8_f32_to_bf16_kernel<<<g_red, 256, 0, stream>>>(d_partial_f32, out, T);
    }
}

void qwen4_moe_fitq_prefill_launch(
    const __nv_bfloat16* x_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* w13_in_signs,
    uint16_t w13_rot_in,
    int a8_block_size,
    const FitqExpertDesc* d_w13_descs,
    const FitqExpertDesc* d_w2_descs,
    int32_t* d_cur,
    int4* d_tile_meta,
    int32_t* d_num_tiles,
    int32_t* d_tok_idx,
    int32_t* d_src2dst,
    float* d_w_sorted,
    int8_t* d_x_i8,
    float* d_x_scale,
    float* d_x_wsum,
    __nv_bfloat16* d_w13_sorted,
    int8_t* d_mid_i8_sorted,
    float* d_mid_scale_sorted,
    float* d_mid_wsum_sorted,
    __nv_bfloat16* d_out_sorted,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    const __nv_bfloat16* sh_down,
    const __nv_bfloat16* w_sh_gate,
    int32_t* d_expert_sorted,
    int force_tile_m
) {
    if (T <= 0) return;
    const int total_pairs = T * Qwen4Config::TOP_K;
    int tile_m = (T >= 2048) ? 64 : (T >= 1024) ? 32 : (T >= 128) ? 16 : 8;
    if (force_tile_m == 8 || force_tile_m == 16 || force_tile_m == 32 || force_tile_m == 64) tile_m = force_tile_m;
    const int max_tiles = (total_pairs + tile_m - 1) / tile_m + Qwen4Config::NUM_EXPERTS;
    const int b_a8_w13 = fitq_kernel_effective_b_a8(Qwen4Config::HIDDEN_SIZE, a8_block_size);
    const int b_a8_w2  = fitq_kernel_effective_b_a8(Qwen4Config::MOE_INTER, a8_block_size);

    fitq_rot_in_quant_a8_launch(
        x_in, w13_in_signs, d_x_i8, d_x_scale, d_x_wsum,
        T, Qwen4Config::HIDDEN_SIZE, w13_rot_in, a8_block_size, stream);

    if (tile_m == 64) {
        fitq_moe_pf_hist_tiles_kernel<64><<<1, Qwen4Config::NUM_EXPERTS, 0, stream>>>(
            topk_ids, d_cur, d_tile_meta, d_num_tiles, total_pairs);
    } else if (tile_m == 32) {
        fitq_moe_pf_hist_tiles_kernel<32><<<1, Qwen4Config::NUM_EXPERTS, 0, stream>>>(
            topk_ids, d_cur, d_tile_meta, d_num_tiles, total_pairs);
    } else if (tile_m == 16) {
        fitq_moe_pf_hist_tiles_kernel<16><<<1, Qwen4Config::NUM_EXPERTS, 0, stream>>>(
            topk_ids, d_cur, d_tile_meta, d_num_tiles, total_pairs);
    } else {
        fitq_moe_pf_hist_tiles_kernel<8><<<1, Qwen4Config::NUM_EXPERTS, 0, stream>>>(
            topk_ids, d_cur, d_tile_meta, d_num_tiles, total_pairs);
    }

    fitq_moe_pf_scatter_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, d_cur, d_tok_idx, d_src2dst, d_w_sorted, d_expert_sorted, total_pairs);

    const bool use_fused_pf8 = (tile_m == 8 && b_a8_w2 == 128 && w13_rot_in <= 128 && d_w13_sorted != nullptr);
    if (use_fused_pf8) {
        float* d_mid_wsum_blk = reinterpret_cast<float*>(d_w13_sorted);
        dim3 g_w13_fused(Qwen4Config::MOE_INTER / 128, max_tiles);
        qwen4_fitq_moe_pf_w13_swiglu_kernel<<<g_w13_fused, 512, 0, stream>>>(
            d_tile_meta, d_num_tiles, d_tok_idx, d_x_i8, d_x_scale, d_x_wsum,
            d_w13_descs, d_w2_descs, d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_blk, b_a8_w13);

        dim3 g_w2(Qwen4Config::HIDDEN_SIZE / 128, max_tiles);
        qwen4_fitq_moe_pf_gemm_kernel<Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER, false, true><<<g_w2, 256, 0, stream>>>(
            d_tile_meta, d_num_tiles, nullptr, d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_blk,
            d_w2_descs, d_out_sorted, b_a8_w2);
    } else {
        dim3 g_w13(Qwen4Config::MOE_W13_ROWS / 128, max_tiles);
        if (tile_m == 64) {
            qwen4_fitq_moe_pf_gemm_bm32_kernel<Qwen4Config::MOE_W13_ROWS, Qwen4Config::HIDDEN_SIZE, true, 8, 2><<<g_w13, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, d_tok_idx, d_x_i8, d_x_scale, d_x_wsum,
                d_w13_descs, d_w13_sorted, b_a8_w13);
        } else if (tile_m == 32) {
            qwen4_fitq_moe_pf_gemm_bm32_kernel<Qwen4Config::MOE_W13_ROWS, Qwen4Config::HIDDEN_SIZE, true, 4, 3><<<g_w13, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, d_tok_idx, d_x_i8, d_x_scale, d_x_wsum,
                d_w13_descs, d_w13_sorted, b_a8_w13);
        } else if (tile_m == 16) {
            qwen4_fitq_moe_pf_gemm_bm32_kernel<Qwen4Config::MOE_W13_ROWS, Qwen4Config::HIDDEN_SIZE, true, 2, 3><<<g_w13, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, d_tok_idx, d_x_i8, d_x_scale, d_x_wsum,
                d_w13_descs, d_w13_sorted, b_a8_w13);
        } else {
            qwen4_fitq_moe_pf_gemm_kernel<Qwen4Config::MOE_W13_ROWS, Qwen4Config::HIDDEN_SIZE, true, false><<<g_w13, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, d_tok_idx, d_x_i8, d_x_scale, d_x_wsum,
                d_w13_descs, d_w13_sorted, b_a8_w13);
        }

        if (b_a8_w2 == 128 && (w13_rot_in == 128 || w13_rot_in == 1)) {
            qwen4_fitq_moe_swiglu_rot128_a8_b128_kernel<<<total_pairs, 128, 0, stream>>>(
                d_w13_sorted, d_expert_sorted, d_w2_descs,
                d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_sorted, total_pairs);
        } else {
            qwen4_fitq_moe_swiglu_rot_a8_general_kernel<<<total_pairs, 256, 0, stream>>>(
                d_w13_sorted, d_expert_sorted, d_w2_descs,
                d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_sorted, b_a8_w2, total_pairs);
        }

        dim3 g_w2(Qwen4Config::HIDDEN_SIZE / 128, max_tiles);
        if (tile_m == 64) {
            qwen4_fitq_moe_pf_gemm_bm32_kernel<Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER, false, 8, 2><<<g_w2, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, nullptr, d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_sorted,
                d_w2_descs, d_out_sorted, b_a8_w2);
        } else if (tile_m == 32) {
            qwen4_fitq_moe_pf_gemm_bm32_kernel<Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER, false, 4, 3><<<g_w2, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, nullptr, d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_sorted,
                d_w2_descs, d_out_sorted, b_a8_w2);
        } else if (tile_m == 16) {
            qwen4_fitq_moe_pf_gemm_bm32_kernel<Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER, false, 2, 3><<<g_w2, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, nullptr, d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_sorted,
                d_w2_descs, d_out_sorted, b_a8_w2);
        } else {
            qwen4_fitq_moe_pf_gemm_kernel<Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER, false, false><<<g_w2, 256, 0, stream>>>(
                d_tile_meta, d_num_tiles, nullptr, d_mid_i8_sorted, d_mid_scale_sorted, d_mid_wsum_sorted,
                d_w2_descs, d_out_sorted, b_a8_w2);
        }
    }

    fitq_moe_pf_gather_reduce_kernel<<<T, 256, 0, stream>>>(
        d_out_sorted, d_src2dst, d_w_sorted, x_in, sh_down, w_sh_gate, out, T);
}

void qwen4_fitq_embed_int8row_repeat_hc_launch(
    const int32_t* token_ids,
    const FitqInt8RowTable& embed,
    __nv_bfloat16* hc_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_fitq_embed_int8row_repeat_hc_kernel<<<T, 256, 0, stream>>>(
        token_ids, embed.u8, embed.scale, hc_out, static_cast<int>(embed.num_rows), embed.dim, T);
}

void fitq_embed_int8row_lookup_launch(
    const int32_t* token_ids,
    const FitqInt8RowTable& embed,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    fitq_embed_int8row_lookup_kernel<<<T, 256, 0, stream>>>(
        token_ids, embed.u8, embed.scale, out, static_cast<int>(embed.num_rows), embed.dim, T);
}

void qwen4_fitq_ple_ngram_gather_prefill_launch(
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const FitqInt8RowTable& ngram_table,
    __nv_bfloat16* emb_out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (total_T <= 0 || B <= 0) return;
    qwen4_fitq_ple_ngram_gather_prefill_kernel<0><<<total_T, 256, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist,
        multipliers, head_offsets, head_vocab_sizes,
        ngram_table.u8, ngram_table.scale, 0, 1.0f, 0, emb_out, B, total_T);
    qwen4_fitq_ple_update_tok_hist_prefill_kernel<<<(B + 63) / 64, 64, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist, B);
}

void qwen4_fitq_ple_ngram_gather_decode_verify_launch(
    const int32_t* token_ids,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    int32_t* ple_tok_hist_inter,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const FitqInt8RowTable& ngram_table,
    __nv_bfloat16* emb_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    qwen4_fitq_ple_ngram_gather_decode_verify_kernel<0><<<B, 256, 0, stream>>>(
        token_ids, state_slots, ple_tok_hist, ple_tok_hist_inter,
        multipliers, head_offsets, head_vocab_sizes,
        ngram_table.u8, ngram_table.scale, 0, 1.0f, 0, emb_out, B, q_len, commit_inplace);
}

void qwen4_fitq_ple_ngram_gather_bf16_prefill_launch(
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const __nv_bfloat16* ngram_table_bf16,
    __nv_bfloat16* emb_out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (total_T <= 0 || B <= 0) return;
    qwen4_fitq_ple_ngram_gather_prefill_kernel<1><<<total_T, 256, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist,
        multipliers, head_offsets, head_vocab_sizes,
        ngram_table_bf16, nullptr, 0, 1.0f, 0, emb_out, B, total_T);
    qwen4_fitq_ple_update_tok_hist_prefill_kernel<<<(B + 63) / 64, 64, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist, B);
}

void qwen4_fitq_ple_ngram_gather_bf16_decode_verify_launch(
    const int32_t* token_ids,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    int32_t* ple_tok_hist_inter,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const __nv_bfloat16* ngram_table_bf16,
    __nv_bfloat16* emb_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    qwen4_fitq_ple_ngram_gather_decode_verify_kernel<1><<<B, 256, 0, stream>>>(
        token_ids, state_slots, ple_tok_hist, ple_tok_hist_inter,
        multipliers, head_offsets, head_vocab_sizes,
        ngram_table_bf16, nullptr, 0, 1.0f, 0, emb_out, B, q_len, commit_inplace);
}

void qwen4_fitq_ple_ngram_gather_packedrow_prefill_launch(
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const FitqPackedRowTable& ngram_table,
    __nv_bfloat16* emb_out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (total_T <= 0 || B <= 0) return;
    qwen4_fitq_ple_ngram_gather_prefill_kernel<2><<<total_T, 256, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist,
        multipliers, head_offsets, head_vocab_sizes,
        ngram_table.streams, ngram_table.scale, ngram_table.row_words, ngram_table.unit, ngram_table.code_id,
        emb_out, B, total_T);
    qwen4_fitq_ple_update_tok_hist_prefill_kernel<<<(B + 63) / 64, 64, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist, B);
}

void qwen4_fitq_ple_ngram_gather_packedrow_decode_verify_launch(
    const int32_t* token_ids,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    int32_t* ple_tok_hist_inter,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const FitqPackedRowTable& ngram_table,
    __nv_bfloat16* emb_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    qwen4_fitq_ple_ngram_gather_decode_verify_kernel<2><<<B, 256, 0, stream>>>(
        token_ids, state_slots, ple_tok_hist, ple_tok_hist_inter,
        multipliers, head_offsets, head_vocab_sizes,
        ngram_table.streams, ngram_table.scale, ngram_table.row_words, ngram_table.unit, ngram_table.code_id,
        emb_out, B, q_len, commit_inplace);
}

void fitq_dequant_unrotate_to_bf16_launch(
    const FitqLinearWeight& W,
    __nv_bfloat16* d_bf16_out,
    float* d_f32_tmp,
    cudaStream_t stream
) {
    if (!W.valid()) return;
    FITQ2_DISPATCH_CODE(W.code_id, launch_unpack_to_f32_typed, W, d_f32_tmp, stream);
    if (W.rot_in > 1) {
        size_t smem = static_cast<size_t>(W.rot_in) * sizeof(float);
        fitq_unrotate_rows_kernel<<<W.N, 256, smem, stream>>>(
            d_f32_tmp, W.in_signs, W.N, W.K, W.rot_in);
    }
    if (W.rot_out > 1) {
        size_t smem = static_cast<size_t>(W.rot_out) * sizeof(float);
        fitq_unrotate_cols_to_bf16_kernel<<<W.K, 256, smem, stream>>>(
            d_f32_tmp, W.out_signs, d_bf16_out, W.N, W.K, W.rot_out);
    } else {
        size_t tot = (size_t)W.N * W.K;
        fitq_f32_to_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(
            d_f32_tmp, d_bf16_out, tot);
    }
}

} // namespace amperegen
