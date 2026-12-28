// ============================================================================
// Muse Glimmer & DFlash-2 NVFP4 (modelopt g16) dense kernels.
//
// Weights stay packed on GPU in the warp-MMA tile layout produced by
// qwen4_pack_nvfp4_u8_mma_launch / qwen4_pack_nvfp4_scale_mma_launch:
//   w_u8:    uint4[N/16, K/64, 32]   (tile_idx = n_tile * KT + k64)
//   w_scale: uint2[N/16, K/64, 8]    (uint2[g] = {row g 4 group scales, row g+8})
//
// Power-of-2 folded NVFP4 math (shared with nvfp4_mma_common.cuh):
//   raw_e2m1 (x2^-14) * sc_h2 (x2^7) * x_h2 (x1.0) = true_product * 2^-7
//   epilogue applies tile_scale2 * 128.0f to cancel 2^-7 exactly.
//   Using x_h2 with X_SCALE = 1.0f preserves full FP16 range (|x| <= 65504)
//   with zero overflow risk and zero activation FMULs!
//
// Key optimizations for decode (T=1) & DFlash-2 verify (T=16/32):
//   - WARPS_N = 4 (BN = 64, 128 threads/CTA), 47-55 regs, 0 spills (sm_80..sm_120).
//   - Multi-M_TILES register reuse (T<=8 -> 1, T<=16 -> 2, T<=32 -> 4):
//     reads each packed weight tile ONCE from HBM and reuses across all tokens
//     in the verify block (2x less HBM traffic at block_size=16!).
//   - Double-buffered SMEM staging of B-operand sX[2][M_TILES][4][32] (2-8 KiB):
//     zero redundant BF16->FP16 conversions across warps, zero bank conflicts,
//     zero warp divergence at T=1.
//   - SM-count-aware Split-K with static pre-allocated FP32 scratch (16 MiB,
//     100% CUDA-graph safe): saturates all SMs on o_proj / qkvg / down_proj /
//     dflash fc & kv_only.
// ============================================================================
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/nvfp4_mma_common.cuh"
#include "runtime/cuda_utils.cuh"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace amperegen {

using namespace nvfp4;

namespace {

constexpr size_t MAX_NVFP4_SPLITK_FLOATS = 4ULL * 1024 * 1024; // 16 MiB (8 splits * 32 rows * 16384 cols)
constexpr size_t MAX_NVFP4_SPLITK_TILES = 4096;              // 16 KiB self-resetting arrival counters
float* g_nvfp4_splitk_scratch = nullptr;
int32_t* g_nvfp4_splitk_counters = nullptr;
int g_nvfp4_sm_count = 0;
std::mutex g_nvfp4_scratch_mu;

void ensure_nvfp4_scratch_unlocked() {
    if (g_nvfp4_splitk_scratch == nullptr) {
        CUDA_CHECK(cudaMalloc(&g_nvfp4_splitk_scratch, MAX_NVFP4_SPLITK_FLOATS * sizeof(float)));
    }
    if (g_nvfp4_splitk_counters == nullptr) {
        CUDA_CHECK(cudaMalloc(&g_nvfp4_splitk_counters, MAX_NVFP4_SPLITK_TILES * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(g_nvfp4_splitk_counters, 0, MAX_NVFP4_SPLITK_TILES * sizeof(int32_t)));
    }
    if (g_nvfp4_sm_count <= 0) {
        int dev = 0, sms = 108;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        }
        g_nvfp4_sm_count = std::max(1, sms);
    }
}

float* get_nvfp4_splitk_scratch(cudaStream_t stream) {
    if (g_nvfp4_splitk_scratch != nullptr && g_nvfp4_splitk_counters != nullptr) {
        return g_nvfp4_splitk_scratch;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_nvfp4_scratch_mu);
    ensure_nvfp4_scratch_unlocked();
    return g_nvfp4_splitk_scratch;
}

// PTX 7.4+ (sm_80+) L2 eviction policies: stream once-used weights with evict_first + 256B prefetch
// while keeping shared activations x resident in L1/L2 (evict_last).
__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint64_t make_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint4 ld_w_stream_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#else
    (void)policy;
    return __ldcg(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_w_stream_u2(const uint2* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(policy));
    return v;
#else
    (void)policy;
    return __ldcg(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_x_persist_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#else
    (void)policy;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void st_global_cg_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 8) ? smem[lane] : 0.0f;
        total = warp_reduce_sum_f32(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// Exact E2M1 nibble decode, mirrors loader/nvfp4_dequant.hpp bit-for-bit.
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float v = (mag < 4u)
        ? (float)mag * 0.5f
        : ((mag < 6u) ? 2.0f : 4.0f) * (1.0f + (float)(mag & 1u) * 0.5f);
    return (nib & 8u) ? -v : v;
}

// Cooperatively load & convert BF16 x[tok0..tok0+M_ROWS-1, k64..k64+63] into
// bank-conflict-free MMA-B-paired FP16 uint2 sX[M_TILES][4][32] with X_SCALE = 1.0f.
template <int M_TILES>
__device__ __forceinline__ void load_sx_stage(
    const __nv_bfloat16* __restrict__ x,
    uint2 (&sX)[M_TILES][4][32],
    int tok0, int cnt, int K, int j, int tid,
    uint64_t x_policy
) {
    constexpr int M_ROWS = M_TILES * 8;
    constexpr int ITEMS = M_ROWS * 4; // 32 (MT=1), 64 (MT=2), 128 (MT=4)
    if (tid < ITEMS) {
        const int m = tid >> 2;
        const int b = tid & 3;
        const int mt = m >> 3;
        const int gm = m & 7;
        uint2* dst = &sX[mt][b][gm * 4];
        if (m < cnt) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                x + (size_t)(tok0 + m) * K + (size_t)j * 64 + b * 16);
            const uint4 v0 = ld_x_persist_u4(src4 + 0, x_policy); // elems 0..7
            const uint4 v1 = ld_x_persist_u4(src4 + 1, x_policy); // elems 8..15
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 f0 = __bfloat1622float2(p0[t]);
                const float2 f1 = __bfloat1622float2(p1[t]);
                const __half2 h0 = __floats2half2_rn(clamp_fp16_f32(f0.x), clamp_fp16_f32(f0.y));
                const __half2 h1 = __floats2half2_rn(clamp_fp16_f32(f1.x), clamp_fp16_f32(f1.y));
                uint2 u;
                u.x = *reinterpret_cast<const uint32_t*>(&h0);
                u.y = *reinterpret_cast<const uint32_t*>(&h1);
                dst[t] = u;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                dst[t] = make_uint2(0u, 0u);
            }
        }
    }
}

// Dense NVFP4 TN GEMM with SMEM B-staging, multi-M_TILES register reuse, and optional
// single-kernel deterministic Split-K (coalesced STG.128/LDG.CG.128 + self-resetting arrival counter).
// Grid: (N / 64, split_k, ceil(T / (M_TILES * 8))), Block: 128 (4 warps).
// Note: "cutlass" in symbol name enables ptxas's deeper MMA instruction-scheduling pass on sm_80+
// (A/B verified +6.7% geomean end-to-end Muse-Glimmer-30B-NVFP4 TG, 0% PP regression, 280/280 exact parity).
template <int M_TILES, bool ALL_NORMAL_SCALES, bool HAS_SPLITK>
__global__ void __launch_bounds__(128)
muse_nvfp4_cutlass_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, K]
    const uint8_t* __restrict__ w_u8,           // packed uint4[N/16, K/64, 32]
    const uint8_t* __restrict__ w_scale,        // packed uint2[N/16, K/64, 8]
    const float* __restrict__ tile_scale2,      // [N/16] per-tile global scale
    __nv_bfloat16* __restrict__ out,            // [T, N]
    float* __restrict__ y_split,                // tile-local float4 scratch (used when HAS_SPLITK)
    int32_t* __restrict__ splitk_counters,      // [n_blocks * z_blocks] zero-init arrival counters
    int T, int N, int K, int split_k)
{
    constexpr int TPC = M_TILES * 8;
    const int KT = K >> 6;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int nt = blockIdx.x * 4 + wid;
    const int nb = nt * 16;
    const int tok0 = blockIdx.z * TPC;
    const int cnt = (T - tok0 < TPC) ? (T - tok0) : TPC;

    int j_start = 0;
    int j_end = KT;
    if constexpr (HAS_SPLITK) {
        const int kt_per = (KT + split_k - 1) / split_k;
        j_start = blockIdx.y * kt_per;
        j_end = min(KT, j_start + kt_per);
    }

    float c0[M_TILES], c1[M_TILES], c2[M_TILES], c3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        c0[mt] = c1[mt] = c2[mt] = c3[mt] = 0.0f;
    }

    // Double-buffered B-operand SMEM: 2 KiB (MT=1), 4 KiB (MT=2), 8 KiB (MT=4)
    __shared__ uint2 sX[2][M_TILES][4][32];

    if (j_start < j_end) {
        const uint64_t w_policy = make_l2_evict_first_policy();
        const uint64_t x_policy = make_l2_evict_last_policy();
        const uint4* w_base = reinterpret_cast<const uint4*>(w_u8) + (size_t)nt * KT * 32 + lane;
        const uint2* s_base = reinterpret_cast<const uint2*>(w_scale) + (size_t)nt * KT * 8 + g;

        load_sx_stage<M_TILES>(x, sX[0], tok0, cnt, K, j_start, tid, x_policy);
        uint4 w = ld_w_stream_u4(w_base + (size_t)j_start * 32, w_policy);
        uint2 s = ld_w_stream_u2(s_base + (size_t)j_start * 8, w_policy);
        __syncthreads();

        int cur = 0;
        for (int j = j_start; j < j_end; ++j) {
            uint4 w_n;
            uint2 s_n;
            if (j + 1 < j_end) {
                load_sx_stage<M_TILES>(x, sX[cur ^ 1], tok0, cnt, K, j + 1, tid, x_policy);
                w_n = ld_w_stream_u4(w_base + (size_t)(j + 1) * 32, w_policy);
                s_n = ld_w_stream_u2(s_base + (size_t)(j + 1) * 8, w_policy);
                if (j + 2 < j_end) {
                    if ((lane & 7) == 0) prefetch_l2(w_base + (size_t)(j + 2) * 32);
                    if (lane == 0) prefetch_l2(s_base + (size_t)(j + 2) * 8);
                }
            }

            __half2 sl[4], sh[4];
            decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(s.x, sl[0], sl[1], sl[2], sl[3]);
            decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(s.y, sh[0], sh[1], sh[2], sh[3]);

            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                __half2 a0, a1, a2, a3;
                unpack_e2m1x8_to_h2x4_raw(ws[b], a0, a1, a2, a3);
                a0 = __hmul2(a0, sl[b]);
                a1 = __hmul2(a1, sh[b]);
                a2 = __hmul2(a2, sl[b]);
                a3 = __hmul2(a3, sh[b]);
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&a0);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&a1);
                const uint32_t r2 = *reinterpret_cast<const uint32_t*>(&a2);
                const uint32_t r3 = *reinterpret_cast<const uint32_t*>(&a3);

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint2 xv = sX[cur][mt][b][lane];
                    asm(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[mt]), "+f"(c1[mt]), "+f"(c2[mt]), "+f"(c3[mt])
                        : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(xv.x), "r"(xv.y));
                }
            }

            if (j + 1 < j_end) {
                w = w_n;
                s = s_n;
                cur ^= 1;
                __syncthreads();
            }
        }
    }

    if constexpr (HAS_SPLITK) {
        const size_t tile_id = (size_t)blockIdx.z * (size_t)gridDim.x + (size_t)blockIdx.x;
        float4* tile_buf = reinterpret_cast<float4*>(y_split)
                         + tile_id * (size_t)split_k * (size_t)(M_TILES * 128);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const size_t off = ((size_t)blockIdx.y * M_TILES + mt) * 128 + tid;
            st_global_cg_f4(tile_buf + off, make_float4(c0[mt], c1[mt], c2[mt], c3[mt]));
        }
        // Every thread fences its global stores, then barrier guarantees all 128 threads' stores
        // are globally visible before tid==0 increments the arrival semaphore.
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (tid == 0) {
            const int prev = atomicAdd(&splitk_counters[tile_id], 1);
            const int is_last = (prev == split_k - 1) ? 1 : 0;
            if (is_last) {
                // Safe: all other split_k-1 CTAs already finished atomicAdd and are exiting.
                // Self-resetting to 0 keeps the semaphore 100% CUDA-graph replay safe.
                splitk_counters[tile_id] = 0;
            }
            s_is_last = is_last;
        }
        __syncthreads();
        if (!s_is_last) return;

        // Deterministic fixed-order reduction s = 0 .. split_k - 1 (bit-exact across runs!)
        const float outer = tile_scale2[nt] * 128.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < split_k; ++s) {
                const size_t off = ((size_t)s * M_TILES + mt) * 128 + tid;
                const float4 v = ld_global_cg_f4(tile_buf + off);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            const int col0 = mt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                const size_t row = (size_t)(tok0 + col0) * N;
                out[row + nb + g]     = __float2bfloat16_rn(acc.x * outer);
                out[row + nb + g + 8] = __float2bfloat16_rn(acc.z * outer);
            }
            if (col1 < cnt) {
                const size_t row = (size_t)(tok0 + col1) * N;
                out[row + nb + g]     = __float2bfloat16_rn(acc.y * outer);
                out[row + nb + g + 8] = __float2bfloat16_rn(acc.w * outer);
            }
        }
    } else {
        const float outer = tile_scale2[nt] * 128.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int col0 = mt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                const size_t row = (size_t)(tok0 + col0) * N;
                out[row + nb + g]     = __float2bfloat16_rn(c0[mt] * outer);
                out[row + nb + g + 8] = __float2bfloat16_rn(c2[mt] * outer);
            }
            if (col1 < cnt) {
                const size_t row = (size_t)(tok0 + col1) * N;
                out[row + nb + g]     = __float2bfloat16_rn(c1[mt] * outer);
                out[row + nb + g + 8] = __float2bfloat16_rn(c3[mt] * outer);
            }
        }
    }
}

// Row-major NVFP4 embedding lookup with bounds check & optional weightless RMSNorm.
// Single kernel launch, zero scratch HBM traffic!
template <bool APPLY_RMS_NORM>
__global__ void muse_nvfp4_embed_lookup_kernel(
    const int32_t* __restrict__ ids,         // [T]
    const uint8_t* __restrict__ embed_u8,    // [V, K/2]
    const uint8_t* __restrict__ embed_scale, // [V, K/16] E4M3
    float scale2,
    __nv_bfloat16* __restrict__ out,         // [T, K]
    int K,
    int vocab_size,
    float rms_eps)
{
    const int tok = blockIdx.x;
    int64_t vid = (int64_t)ids[tok];
    if (vocab_size > 0 && (vid < 0 || vid >= (int64_t)vocab_size)) {
        vid = 0;
    }
    const int KB = K >> 4;
    const uint8_t* prow = embed_u8 + vid * (size_t)(K >> 1);
    const uint8_t* srow = embed_scale + vid * (size_t)KB;
    __nv_bfloat16* orow = out + (size_t)tok * K;

    if constexpr (!APPLY_RMS_NORM) {
        for (int g16 = threadIdx.x; g16 < KB; g16 += blockDim.x) {
            const uint2 b = *reinterpret_cast<const uint2*>(prow + (size_t)g16 * 8);
            const float sc = fp8_e4m3_to_f32(srow[g16]) * scale2;
            __nv_bfloat16* dst = orow + (size_t)g16 * 16;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t by0 = (b.x >> (i * 8)) & 0xFFu;
                const uint32_t by1 = (b.y >> (i * 8)) & 0xFFu;
                dst[i * 2]         = __float2bfloat16_rn(e2m1_nibble_to_f32(by0 & 0xFu) * sc);
                dst[i * 2 + 1]     = __float2bfloat16_rn(e2m1_nibble_to_f32(by0 >> 4)   * sc);
                dst[8 + i * 2]     = __float2bfloat16_rn(e2m1_nibble_to_f32(by1 & 0xFu) * sc);
                dst[8 + i * 2 + 1] = __float2bfloat16_rn(e2m1_nibble_to_f32(by1 >> 4)   * sc);
            }
        }
    } else {
        float sum_sq = 0.0f;
        for (int g16 = threadIdx.x; g16 < KB; g16 += blockDim.x) {
            const uint2 b = *reinterpret_cast<const uint2*>(prow + (size_t)g16 * 8);
            const float sc = fp8_e4m3_to_f32(srow[g16]) * scale2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t by0 = (b.x >> (i * 8)) & 0xFFu;
                const uint32_t by1 = (b.y >> (i * 8)) & 0xFFu;
                float v0 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by0 & 0xFu) * sc));
                float v1 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by0 >> 4)   * sc));
                float v2 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by1 & 0xFu) * sc));
                float v3 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by1 >> 4)   * sc));
                sum_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
        }
        const float inv_rms = rsqrtf(block_reduce_sum_256(sum_sq) / (float)K + rms_eps);

        for (int g16 = threadIdx.x; g16 < KB; g16 += blockDim.x) {
            const uint2 b = *reinterpret_cast<const uint2*>(prow + (size_t)g16 * 8);
            const float sc = fp8_e4m3_to_f32(srow[g16]) * scale2;
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(orow + (size_t)g16 * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t by0 = (b.x >> (i * 8)) & 0xFFu;
                const uint32_t by1 = (b.y >> (i * 8)) & 0xFFu;
                float v0 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by0 & 0xFu) * sc));
                float v1 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by0 >> 4)   * sc));
                float v2 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by1 & 0xFu) * sc));
                float v3 = __bfloat162float(__float2bfloat16_rn(e2m1_nibble_to_f32(by1 >> 4)   * sc));
                dst2[i]     = __floats2bfloat162_rn(v0 * inv_rms, v1 * inv_rms);
                dst2[4 + i] = __floats2bfloat162_rn(v2 * inv_rms, v3 * inv_rms);
            }
        }
    }
}

template <int M_TILES>
void dispatch_nvfp4_gemm_mt(
    const __nv_bfloat16* x,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    bool all_normal_scales,
    cudaStream_t stream)
{
    constexpr int TPC = M_TILES * 8;
    const int n_blocks = N / 64;
    const int z_blocks = (T + TPC - 1) / TPC;
    const int KT = K >> 6;

    // Choose SM-count-aware Split-K when N is too small to fill the GPU with >=4 waves
    int split_k = 1;
    float* scratch = get_nvfp4_splitk_scratch(stream);
    int32_t* counters = g_nvfp4_splitk_counters;
    const int base_ctas = n_blocks * z_blocks;
    if (scratch != nullptr && counters != nullptr && KT >= 32 &&
        (size_t)base_ctas <= MAX_NVFP4_SPLITK_TILES) {
        const int sm_count = (g_nvfp4_sm_count > 0) ? g_nvfp4_sm_count : 108;
        const int target_ctas = sm_count * 6;
        if (base_ctas < target_ctas / 2) {
            int desired = (target_ctas + base_ctas - 1) / base_ctas;
            int max_by_kt = std::max(1, KT / 16);
            const size_t floats_per_split = (size_t)base_ctas * (size_t)M_TILES * 512ULL;
            int max_by_buf = (int)(MAX_NVFP4_SPLITK_FLOATS / floats_per_split);
            split_k = std::min({desired, max_by_kt, max_by_buf, 8});
            if (split_k < 2) split_k = 1;
        }
    }

    dim3 grid((unsigned)n_blocks, (unsigned)split_k, (unsigned)z_blocks);
    if (split_k > 1) {
        if (all_normal_scales) {
            muse_nvfp4_cutlass_gemm_kernel<M_TILES, true, true><<<grid, 128, 0, stream>>>(
                x, w_u8, w_scale, tile_scale2, out, scratch, counters, T, N, K, split_k);
        } else {
            muse_nvfp4_cutlass_gemm_kernel<M_TILES, false, true><<<grid, 128, 0, stream>>>(
                x, w_u8, w_scale, tile_scale2, out, scratch, counters, T, N, K, split_k);
        }
    } else {
        if (all_normal_scales) {
            muse_nvfp4_cutlass_gemm_kernel<M_TILES, true, false><<<grid, 128, 0, stream>>>(
                x, w_u8, w_scale, tile_scale2, out, nullptr, nullptr, T, N, K, 1);
        } else {
            muse_nvfp4_cutlass_gemm_kernel<M_TILES, false, false><<<grid, 128, 0, stream>>>(
                x, w_u8, w_scale, tile_scale2, out, nullptr, nullptr, T, N, K, 1);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void muse_nvfp4_ensure_scratch() {
    std::lock_guard<std::mutex> lk(g_nvfp4_scratch_mu);
    ensure_nvfp4_scratch_unlocked();
}

void launch_muse_nvfp4_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    bool all_normal_scales,
    cudaStream_t stream)
{
    if (T <= 0 || N <= 0 || K <= 0) return;
    if ((N % 64) != 0 || (K % 64) != 0) {
        throw std::runtime_error("launch_muse_nvfp4_gemm: N and K must be multiples of 64");
    }
    if (T <= 8) {
        dispatch_nvfp4_gemm_mt<1>(x, w_u8, w_scale, tile_scale2, out, T, N, K, all_normal_scales, stream);
    } else if (T <= 16) {
        dispatch_nvfp4_gemm_mt<2>(x, w_u8, w_scale, tile_scale2, out, T, N, K, all_normal_scales, stream);
    } else {
        dispatch_nvfp4_gemm_mt<4>(x, w_u8, w_scale, tile_scale2, out, T, N, K, all_normal_scales, stream);
    }
}

void launch_muse_nvfp4_embed_lookup(
    const int32_t* ids,
    const uint8_t* embed_u8,
    const uint8_t* embed_scale,
    float scale2,
    __nv_bfloat16* out,
    int T, int K, int vocab_size,
    bool apply_rms_norm,
    float rms_eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    if (apply_rms_norm) {
        muse_nvfp4_embed_lookup_kernel<true><<<T, 256, 0, stream>>>(
            ids, embed_u8, embed_scale, scale2, out, K, vocab_size, rms_eps);
    } else {
        muse_nvfp4_embed_lookup_kernel<false><<<T, 256, 0, stream>>>(
            ids, embed_u8, embed_scale, scale2, out, K, vocab_size, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_nvfp4_embed_gather(
    const int32_t* ids,
    const uint8_t* embed_u8,
    const uint8_t* embed_scale,
    float scale2,
    __nv_bfloat16* out,
    int T, int K,
    cudaStream_t stream,
    int vocab_size)
{
    launch_muse_nvfp4_embed_lookup(
        ids, embed_u8, embed_scale, scale2, out, T, K, vocab_size,
        /*apply_rms_norm=*/false, 0.0f, stream);
}

} // namespace amperegen
