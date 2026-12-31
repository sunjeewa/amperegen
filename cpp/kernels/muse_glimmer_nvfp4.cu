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
#include "kernels/blackwell_pdl.cuh"
#include "kernels/nvfp4_mma_common.cuh"
#include "loader/nvfp4_dequant.hpp"
#include "runtime/cuda_utils.cuh"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#ifndef AMPEREGEN_COMPILED_SM120A
#  define AMPEREGEN_COMPILED_SM120A 0
#endif
#ifndef AMPEREGEN_COMPILED_SM121A
#  define AMPEREGEN_COMPILED_SM121A 0
#endif

namespace amperegen {

using namespace nvfp4;

namespace {

constexpr size_t MAX_NVFP4_SPLITK_FLOATS = 4ULL * 1024 * 1024; // 16 MiB (8 splits * 32 rows * 16384 cols)
constexpr size_t MAX_NVFP4_SPLITK_TILES = 4096;              // 16 KiB self-resetting arrival counters
constexpr size_t MAX_NVFP4_ACT_U8_BYTES = 16ULL * 1024 * 1024;    // 16 MiB static Blackwell quantized activation scratch
constexpr size_t MAX_NVFP4_ACT_SCALE_BYTES = 2ULL * 1024 * 1024;  // 2 MiB UE4M3 block-16 scales (exact 1/8 ratio)
constexpr size_t MAX_NVFP4_ACT_SCALE2_ELEMS = 32768ULL;           // 128 KiB per-row FP32 global scales

float* g_nvfp4_splitk_scratch = nullptr;
int32_t* g_nvfp4_splitk_counters = nullptr;
uint8_t* g_nvfp4_act_u8 = nullptr;
uint8_t* g_nvfp4_act_scale = nullptr;
float* g_nvfp4_act_scale2 = nullptr;
int g_nvfp4_sm_count = 0;
std::mutex g_nvfp4_scratch_mu;

std::atomic<int> g_blackwell_fp4_mode{-1}; // -1 = uninitialized (read AMPEREGEN_BLACKWELL_FP4 env var)
std::atomic<bool> g_blackwell_fp4_warned{false};

BlackwellFp4Mode resolve_blackwell_fp4_mode() {
    int m = g_blackwell_fp4_mode.load(std::memory_order_acquire);
    if (m >= 0) return static_cast<BlackwellFp4Mode>(m);
    BlackwellFp4Mode parsed = BlackwellFp4Mode::Auto;
    if (const char* env = std::getenv("AMPEREGEN_BLACKWELL_FP4")) {
        if (*env != '\0' && !parse_blackwell_fp4_mode(env, parsed)) {
            fprintf(stderr,
                    "[blackwell-fp4] Warning: unrecognized AMPEREGEN_BLACKWELL_FP4='%s' (expected auto|on|off); using auto\n",
                    env);
            parsed = BlackwellFp4Mode::Auto;
        }
    }
    int expected = -1;
    g_blackwell_fp4_mode.compare_exchange_strong(expected, static_cast<int>(parsed), std::memory_order_acq_rel);
    return static_cast<BlackwellFp4Mode>(g_blackwell_fp4_mode.load(std::memory_order_acquire));
}

bool query_blackwell_fp4_compiled_for_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return false;
    }
    if (major == 12 && minor == 0) return AMPEREGEN_COMPILED_SM120A != 0;
    if (major == 12 && minor == 1) return AMPEREGEN_COMPILED_SM121A != 0;
    return false;
}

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
    if (query_blackwell_fp4_compiled_for_device()) {
        if (g_nvfp4_act_u8 == nullptr) {
            CUDA_CHECK(cudaMalloc(&g_nvfp4_act_u8, MAX_NVFP4_ACT_U8_BYTES));
        }
        if (g_nvfp4_act_scale == nullptr) {
            CUDA_CHECK(cudaMalloc(&g_nvfp4_act_scale, MAX_NVFP4_ACT_SCALE_BYTES));
        }
        if (g_nvfp4_act_scale2 == nullptr) {
            CUDA_CHECK(cudaMalloc(&g_nvfp4_act_scale2, MAX_NVFP4_ACT_SCALE2_ELEMS * sizeof(float)));
        }
    }
}

bool ensure_nvfp4_act_scratch(cudaStream_t stream) {
    if (g_nvfp4_act_u8 != nullptr && g_nvfp4_act_scale != nullptr && g_nvfp4_act_scale2 != nullptr) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_nvfp4_scratch_mu);
    ensure_nvfp4_scratch_unlocked();
    return (g_nvfp4_act_u8 != nullptr && g_nvfp4_act_scale != nullptr && g_nvfp4_act_scale2 != nullptr);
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

#if AMPEREGEN_HAS_BLACKWELL_FP4
__device__ __forceinline__ uint32_t ld_w_stream_u32(const uint32_t* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return v;
#else
    (void)policy;
    return __ldcg(ptr);
#endif
}
#endif

// Coherent + volatile activation loads: no .nc so ptxas cannot hoist them above pdl_wait()
// or serve stale non-coherent cache lines written by the preceding PDL producer kernel.
__device__ __forceinline__ uint4 ld_x_persist_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#else
    (void)policy;
    return *ptr;
#endif
}

#if AMPEREGEN_HAS_BLACKWELL_FP4
__device__ __forceinline__ uint32_t ld_x_persist_u32(const uint32_t* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.L1::evict_last.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return v;
#else
    (void)policy;
    return *ptr;
#endif
}
#endif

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

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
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

__device__ __forceinline__ float block_reduce_max_256(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_max_f32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float best = 0.0f;
    if (wid == 0) {
        best = (lane < 8) ? smem[lane] : 0.0f;
        best = warp_reduce_max_f32(best);
        if (lane == 0) smem[0] = best;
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
    const __nv_bfloat16* x,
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
    const __nv_bfloat16* x,                     // [T, K] (PDL producer-written: coherent loads)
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

        uint4 w = ld_w_stream_u4(w_base + (size_t)j_start * 32, w_policy);
        uint2 s = ld_w_stream_u2(s_base + (size_t)j_start * 8, w_policy);
        pdl_wait();
        load_sx_stage<M_TILES>(x, sX[0], tok0, cnt, K, j_start, tid, x_policy);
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
    } else {
        pdl_wait();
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
        pdl_trigger_secondary();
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
        pdl_trigger_secondary();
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
            launch_kernel_pdl(muse_nvfp4_cutlass_gemm_kernel<M_TILES, true, true>, grid, dim3(128), 0, stream,
                x, w_u8, w_scale, tile_scale2, out, scratch, counters, T, N, K, split_k);
        } else {
            launch_kernel_pdl(muse_nvfp4_cutlass_gemm_kernel<M_TILES, false, true>, grid, dim3(128), 0, stream,
                x, w_u8, w_scale, tile_scale2, out, scratch, counters, T, N, K, split_k);
        }
    } else {
        if (all_normal_scales) {
            launch_kernel_pdl(muse_nvfp4_cutlass_gemm_kernel<M_TILES, true, false>, grid, dim3(128), 0, stream,
                x, w_u8, w_scale, tile_scale2, out, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), T, N, K, 1);
        } else {
            launch_kernel_pdl(muse_nvfp4_cutlass_gemm_kernel<M_TILES, false, false>, grid, dim3(128), 0, stream,
                x, w_u8, w_scale, tile_scale2, out, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), T, N, K, 1);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Blackwell (sm_120a / sm_121a) Native m16n8k64 NVFP4 Kernels
// ============================================================================

// Pack row-major [N, K/2] E2M1 weights into native m16n8k64 A-fragment tile layout:
//   dst: uint4[N/16, K/64, 32], where lane = 4*g + t holds:
//     .x (a0) = row g,     k =  0 + 8*t + (0..7)
//     .y (a1) = row g + 8, k =  0 + 8*t + (0..7)
//     .z (a2) = row g,     k = 32 + 8*t + (0..7)
//     .w (a3) = row g + 8, k = 32 + 8*t + (0..7)
// Exact same VRAM footprint as row-major / sm_80 packed layout (N * K / 2 bytes).
__global__ void __launch_bounds__(128)
muse_pack_nvfp4_u8_m16n8k64_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K)
{
    const int KT = K >> 6;
    const size_t total_tiles = (size_t)(N >> 4) * (size_t)KT;
    const size_t tile_idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (tile_idx >= total_tiles) return;

    const int k64 = (int)(tile_idx % (size_t)KT);
    const size_t n_tile = tile_idx / (size_t)KT;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const size_t K_HALF = (size_t)(K >> 1);

    const uint32_t* row_lo = reinterpret_cast<const uint32_t*>(src + (n_tile * 16 + g) * K_HALF + (size_t)k64 * 32);
    const uint32_t* row_hi = reinterpret_cast<const uint32_t*>(src + (n_tile * 16 + g + 8) * K_HALF + (size_t)k64 * 32);
    reinterpret_cast<uint4*>(dst)[tile_idx * 32 + lane] =
        make_uint4(row_lo[t], row_hi[t], row_lo[4 + t], row_hi[4 + t]);
}

// Dequantize m16n8k64-packed weights + packed scales into row-major BF16 [N, K] with coalesced uint4 stores.
__device__ __forceinline__ uint4 dequant_e2m1x8_to_bf16x8(uint32_t w, float sc) {
    __nv_bfloat162 out[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t by = (w >> (i * 8)) & 0xFFu;
        const float v0 = e2m1_nibble_to_f32(by & 0xFu) * sc;
        const float v1 = e2m1_nibble_to_f32(by >> 4)   * sc;
        out[i] = __floats2bfloat162_rn(v0, v1);
    }
    return *reinterpret_cast<const uint4*>(out);
}

__global__ void __launch_bounds__(128)
muse_dequant_nvfp4_m16n8k64_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_scale,
    float scale2,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K)
{
    const int KT = K >> 6;
    const size_t total_tiles = (size_t)(N >> 4) * (size_t)KT;
    const size_t tile_idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (tile_idx >= total_tiles) return;

    const int k64 = (int)(tile_idx % (size_t)KT);
    const size_t n_tile = tile_idx / (size_t)KT;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b0 = t >> 1;      // 0 or 1
    const int b1 = 2 + b0;      // 2 or 3

    const uint4 w = __ldg(reinterpret_cast<const uint4*>(w_u8) + tile_idx * 32 + lane);
    const uint2 s = __ldg(reinterpret_cast<const uint2*>(w_scale) + tile_idx * 8 + g);

    const float sc_lo0 = fp8_e4m3_to_f32((s.x >> (b0 * 8)) & 0xFFu) * scale2;
    const float sc_hi0 = fp8_e4m3_to_f32((s.y >> (b0 * 8)) & 0xFFu) * scale2;
    const float sc_lo1 = fp8_e4m3_to_f32((s.x >> (b1 * 8)) & 0xFFu) * scale2;
    const float sc_hi1 = fp8_e4m3_to_f32((s.y >> (b1 * 8)) & 0xFFu) * scale2;

    uint4* dst_lo = reinterpret_cast<uint4*>(out_bf16 + (n_tile * 16 + g) * (size_t)K + (size_t)k64 * 64);
    uint4* dst_hi = reinterpret_cast<uint4*>(out_bf16 + (n_tile * 16 + g + 8) * (size_t)K + (size_t)k64 * 64);
    dst_lo[t]     = dequant_e2m1x8_to_bf16x8(w.x, sc_lo0);
    dst_hi[t]     = dequant_e2m1x8_to_bf16x8(w.y, sc_hi0);
    dst_lo[4 + t] = dequant_e2m1x8_to_bf16x8(w.z, sc_lo1);
    dst_hi[4 + t] = dequant_e2m1x8_to_bf16x8(w.w, sc_hi1);
}

// Fused per-token dynamic activation quantizer: BF16 [T, K] -> E2M1 [T, K/2] + UE4M3 [T, K/16] + float act_scale2[T].
// Each token row is quantized 100% independently so T=1 decode and T=16 verify produce identical FP4 bits.
// Per-row global scale: row_s2 = row_amax / (6.0 * 448.0), keeping normal UE4M3 precision from 1e-12 to >1e4.
__global__ void __launch_bounds__(256)
muse_nvfp4_quantize_act_kernel(
    const __nv_bfloat16* x,  // PDL producer-written: coherent loads after pdl_wait()
    uint8_t* __restrict__ act_u8,
    uint8_t* __restrict__ act_scale,
    float* __restrict__ act_scale2,
    int K)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)tok * (size_t)K);
    const int n8 = K >> 3;

    pdl_wait();
    // Pass 1: row-wise amax (vectorized 16B loads)
    float local_amax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 v = x4[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            local_amax = fmaxf(local_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float row_amax = block_reduce_max_256(local_amax);
    const bool nonzero = (row_amax > 1e-30f);
    const float row_s2 = nonzero ? (row_amax * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float inv_row_s2 = nonzero ? ((6.0f * 448.0f) / row_amax) : 0.0f;
    if (tid == 0) {
        act_scale2[tok] = row_s2;
    }

    // Pass 2: block-16 UE4M3 scale + E2M1 RNE quantization (data is hot in L1 from Pass 1)
    const int n16 = K >> 4;
    uint2* dst_u8_2 = reinterpret_cast<uint2*>(act_u8 + (size_t)tok * (size_t)(K >> 1));
    uint8_t* dst_sc = act_scale + (size_t)tok * (size_t)n16;

    pdl_trigger_secondary();
    for (int blk = tid; blk < n16; blk += 256) {
        const uint4 v0 = x4[blk * 2 + 0];
        const uint4 v1 = x4[blk * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const float2 a0 = __bfloat1622float2(p0[0]);
        const float2 a1 = __bfloat1622float2(p0[1]);
        const float2 a2 = __bfloat1622float2(p0[2]);
        const float2 a3 = __bfloat1622float2(p0[3]);
        const float2 b0 = __bfloat1622float2(p1[0]);
        const float2 b1 = __bfloat1622float2(p1[1]);
        const float2 b2 = __bfloat1622float2(p1[2]);
        const float2 b3 = __bfloat1622float2(p1[3]);

        float blk_amax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        blk_amax = fmaxf(blk_amax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        blk_amax = fmaxf(blk_amax, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
        blk_amax = fmaxf(blk_amax, fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b3.x), fabsf(b3.y))));

        const uint8_t sc_u8 = f32_to_ue4m3_rn(blk_amax * (1.0f / 6.0f) * inv_row_s2);
        const float q_sc = fp8_e4m3_to_f32(sc_u8) * row_s2;
        const float inv_q_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;

        const uint32_t lo = pack_f32x8_to_e2m1x8_rne(
            a0.x * inv_q_sc, a0.y * inv_q_sc, a1.x * inv_q_sc, a1.y * inv_q_sc,
            a2.x * inv_q_sc, a2.y * inv_q_sc, a3.x * inv_q_sc, a3.y * inv_q_sc);
        const uint32_t hi = pack_f32x8_to_e2m1x8_rne(
            b0.x * inv_q_sc, b0.y * inv_q_sc, b1.x * inv_q_sc, b1.y * inv_q_sc,
            b2.x * inv_q_sc, b2.y * inv_q_sc, b3.x * inv_q_sc, b3.y * inv_q_sc);

        dst_u8_2[blk] = make_uint2(lo, hi);
        dst_sc[blk] = sc_u8;
    }
}

#if AMPEREGEN_HAS_BLACKWELL_FP4
// Cooperatively stage quantized activations act_u8 / act_scale for K-tile `j` into SMEM
// matching exact PTX mma.m16n8k64 B-fragment (`sB[mt][lane]`) and SFB (`sSB[mt][g]`).
template <int M_TILES>
__device__ __forceinline__ void load_sb_sm120_stage(
    const uint8_t* act_u8,
    const uint8_t* act_scale,
    uint2 (&sB)[M_TILES][32],
    uint32_t (&sSB)[M_TILES][8],
    int tok0, int cnt, int K, int j, int tid,
    uint64_t x_policy)
{
    constexpr int ITEMS = M_TILES * 32; // 32 (MT=1), 64 (MT=2), 128 (MT=4), 256 (MT=8)
    const size_t K_HALF = (size_t)(K >> 1);
    const size_t K_BLKS = (size_t)(K >> 4);
    #pragma unroll
    for (int idx = tid; idx < ITEMS; idx += 128) {
        const int mt = idx >> 5;
        const int ln = idx & 31;
        const int gm = ln >> 2;
        const int tl = ln & 3;
        const int m = mt * 8 + gm;
        if (m < cnt) {
            const uint32_t* xrow = reinterpret_cast<const uint32_t*>(
                act_u8 + (size_t)(tok0 + m) * K_HALF + (size_t)j * 32);
            const uint32_t b0 = ld_x_persist_u32(xrow + tl, x_policy);
            const uint32_t b1 = ld_x_persist_u32(xrow + 4 + tl, x_policy);
            sB[mt][ln] = make_uint2(b0, b1);
            if (tl == 0) {
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(
                    act_scale + (size_t)(tok0 + m) * K_BLKS + (size_t)j * 4);
                sSB[mt][gm] = ld_x_persist_u32(srow, x_policy);
            }
        } else {
            sB[mt][ln] = make_uint2(0u, 0u);
            if (tl == 0) sSB[mt][gm] = 0u;
        }
    }
}
#endif

// Native Blackwell (sm_120a / sm_121a) Block-Scaled NVFP4 TN GEMM:
//   - Single hardware `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` per 64 K
//   - Zero software weight dequant ALU, zero warp shuffles on weights/scales
//   - Double-buffered SMEM B + SFB staging (0.5-4.5 KiB) with multi-M_TILES (1, 2, 4, 8 -> up to 64 tokens/CTA)
//   - Deterministic single-kernel Split-K (same arrival semaphore as W4A16, 100% CUDA-graph safe)
template <int M_TILES, bool HAS_SPLITK>
__global__ void __launch_bounds__(128)
muse_nvfp4_sm120_cutlass_gemm_kernel(
    // PDL producer-written activation inputs: no __restrict__ (coherent loads after pdl_wait()).
    const uint8_t* act_u8,                      // [T, K/2]
    const uint8_t* act_scale,                   // [T, K/16] UE4M3
    const float* act_scale2,                    // [T] per-row global scale
    const uint8_t* __restrict__ w_u8,           // m16n8k64 packed uint4[N/16, K/64, 32]
    const uint8_t* __restrict__ w_scale,        // packed uint2[N/16, K/64, 8] (viewed as uint32[N/16, K/64, 16])
    const float* __restrict__ tile_scale2,      // [N/16]
    __nv_bfloat16* __restrict__ out,            // [T, N]
    float* __restrict__ y_split,
    int32_t* __restrict__ splitk_counters,
    int T, int N, int K, int split_k)
{
#if AMPEREGEN_HAS_BLACKWELL_FP4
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

    __shared__ uint2 sB[2][M_TILES][32];
    __shared__ uint32_t sSB[2][M_TILES][8];

    if (j_start < j_end) {
        const uint64_t w_policy = make_l2_evict_first_policy();
        const uint64_t x_policy = make_l2_evict_last_policy();
        const uint4* w_base = reinterpret_cast<const uint4*>(w_u8) + (size_t)nt * KT * 32 + lane;
        // w_scale uint2[tile, g] = {row g 4B, row g+8 4B} -> uint32[tile, 2*g + (t&1)] directly feeds SFA!
        const uint32_t* s_base = reinterpret_cast<const uint32_t*>(w_scale) + (size_t)nt * KT * 16 + g * 2 + (t & 1);

        // Static weight load is independent of producer's activation writes -> hide cold latency before pdl_wait()!
        uint4 w = ld_w_stream_u4(w_base + (size_t)j_start * 32, w_policy);
        uint32_t sfa = ld_w_stream_u32(s_base + (size_t)j_start * 16, w_policy);
        pdl_wait();
        load_sb_sm120_stage<M_TILES>(act_u8, act_scale, sB[0], sSB[0], tok0, cnt, K, j_start, tid, x_policy);
        __syncthreads();

        int cur = 0;
        for (int j = j_start; j < j_end; ++j) {
            uint4 w_n = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sfa_n = 0u;
            if (j + 1 < j_end) {
                load_sb_sm120_stage<M_TILES>(act_u8, act_scale, sB[cur ^ 1], sSB[cur ^ 1], tok0, cnt, K, j + 1, tid, x_policy);
                w_n = ld_w_stream_u4(w_base + (size_t)(j + 1) * 32, w_policy);
                sfa_n = ld_w_stream_u32(s_base + (size_t)(j + 1) * 16, w_policy);
                if (j + 2 < j_end) {
                    if ((lane & 7) == 0) prefetch_l2(w_base + (size_t)(j + 2) * 32);
                    if (lane == 0) prefetch_l2(s_base + (size_t)(j + 2) * 16);
                }
            }

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint2 bv = sB[cur][mt][lane];
                const uint32_t sfb = sSB[cur][mt][g];
                mma_nvfp4_m16n8k64_ue4m3(
                    c0[mt], c1[mt], c2[mt], c3[mt],
                    w.x, w.y, w.z, w.w,
                    bv.x, bv.y,
                    sfa, sfb);
            }

            if (j + 1 < j_end) {
                w = w_n;
                sfa = sfa_n;
                cur ^= 1;
                __syncthreads();
            }
        }
    } else {
        pdl_wait();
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
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (tid == 0) {
            const int prev = atomicAdd(&splitk_counters[tile_id], 1);
            const int is_last = (prev == split_k - 1) ? 1 : 0;
            if (is_last) {
                splitk_counters[tile_id] = 0;
            }
            s_is_last = is_last;
        }
        __syncthreads();
        if (!s_is_last) return;

        const float w_s2 = tile_scale2[nt];
        pdl_trigger_secondary();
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
                const float outer0 = w_s2 * act_scale2[tok0 + col0];
                const size_t row = (size_t)(tok0 + col0) * N;
                out[row + nb + g]     = __float2bfloat16_rn(acc.x * outer0);
                out[row + nb + g + 8] = __float2bfloat16_rn(acc.z * outer0);
            }
            if (col1 < cnt) {
                const float outer1 = w_s2 * act_scale2[tok0 + col1];
                const size_t row = (size_t)(tok0 + col1) * N;
                out[row + nb + g]     = __float2bfloat16_rn(acc.y * outer1);
                out[row + nb + g + 8] = __float2bfloat16_rn(acc.w * outer1);
            }
        }
    } else {
        const float w_s2 = tile_scale2[nt];
        pdl_trigger_secondary();
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int col0 = mt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                const float outer0 = w_s2 * act_scale2[tok0 + col0];
                const size_t row = (size_t)(tok0 + col0) * N;
                out[row + nb + g]     = __float2bfloat16_rn(c0[mt] * outer0);
                out[row + nb + g + 8] = __float2bfloat16_rn(c2[mt] * outer0);
            }
            if (col1 < cnt) {
                const float outer1 = w_s2 * act_scale2[tok0 + col1];
                const size_t row = (size_t)(tok0 + col1) * N;
                out[row + nb + g]     = __float2bfloat16_rn(c1[mt] * outer1);
                out[row + nb + g + 8] = __float2bfloat16_rn(c3[mt] * outer1);
            }
        }
    }
#else
    (void)act_u8; (void)act_scale; (void)act_scale2;
    (void)w_u8; (void)w_scale; (void)tile_scale2;
    (void)out; (void)y_split; (void)splitk_counters;
    (void)T; (void)N; (void)K; (void)split_k;
#endif
}

// Helper for Layout-2 W4A16 GEMV/GEMM: unpack 8 contiguous E2M1 nibbles (scaled by 2^-14),
// multiply by FP16 scale (scaled by 2^7) and dot-product with paired FP16 x in FP32.
__device__ __forceinline__ float dot_e2m1x8_h2x4_f32(uint32_t w32, __half2 sc_h2, uint4 x_u4) {
    __half2 a0, a1, a2, a3;
    unpack_e2m1x8_to_h2x4_raw(w32, a0, a1, a2, a3);
    const float2 f0 = __half22float2(__hmul2(a0, sc_h2));
    const float2 f1 = __half22float2(__hmul2(a1, sc_h2));
    const float2 f2 = __half22float2(__hmul2(a2, sc_h2));
    const float2 f3 = __half22float2(__hmul2(a3, sc_h2));
    const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&x_u4.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&x_u4.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&x_u4.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&x_u4.w));
    return (f0.x * x0.x + f0.y * x0.y) + (f1.x * x1.x + f1.y * x1.y) +
           (f2.x * x2.x + f2.y * x2.y) + (f3.x * x3.x + f3.y * x3.y);
}

// Stage 64 BF16 elements of one token row into 8 uint4s with (0,4),(1,5),(2,6),(3,7) half2 pairing.
__device__ __forceinline__ void load_sx_m16n8k64_stage(
    const __nv_bfloat16* x_row,
    uint4 (&sX)[8],
    int j, int tid,
    uint64_t x_policy)
{
    if (tid < 8) {
        const uint4* src4 = reinterpret_cast<const uint4*>(x_row + (size_t)j * 64 + tid * 8);
        const uint4 v = ld_x_persist_u4(src4, x_policy);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 p0 = __bfloat1622float2(p[0]); // 0, 1
        const float2 p1 = __bfloat1622float2(p[1]); // 2, 3
        const float2 p2 = __bfloat1622float2(p[2]); // 4, 5
        const float2 p3 = __bfloat1622float2(p[3]); // 6, 7
        const __half2 h04 = __floats2half2_rn(clamp_fp16_f32(p0.x), clamp_fp16_f32(p2.x));
        const __half2 h15 = __floats2half2_rn(clamp_fp16_f32(p0.y), clamp_fp16_f32(p2.y));
        const __half2 h26 = __floats2half2_rn(clamp_fp16_f32(p1.x), clamp_fp16_f32(p3.x));
        const __half2 h37 = __floats2half2_rn(clamp_fp16_f32(p1.y), clamp_fp16_f32(p3.y));
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h04);
        u.y = *reinterpret_cast<const uint32_t*>(&h15);
        u.z = *reinterpret_cast<const uint32_t*>(&h26);
        u.w = *reinterpret_cast<const uint32_t*>(&h37);
        sX[tid] = u;
    }
}

// W4A16 dense NVFP4 GEMV/GEMM reading Layout-2 (m16n8k64) packed weights directly (0 extra VRAM).
// Grid: (N / 64, split_k, T), Block: 128 (4 warps -> 64 output rows/CTA).
template <bool HAS_SPLITK>
__global__ void __launch_bounds__(128)
muse_nvfp4_m16n8k64_w4a16_kernel(
    const __nv_bfloat16* x,  // PDL producer-written: coherent loads after pdl_wait()
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ tile_scale2,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ y_split,
    int32_t* __restrict__ splitk_counters,
    int N, int K, int split_k)
{
    const int KT = K >> 6;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_lo = t >> 1;
    const int b_hi = 2 + b_lo;

    const int nt = blockIdx.x * 4 + wid;
    const int nb = nt * 16;
    const int tok = blockIdx.z;

    int j_start = 0;
    int j_end = KT;
    if constexpr (HAS_SPLITK) {
        const int kt_per = (KT + split_k - 1) / split_k;
        j_start = blockIdx.y * kt_per;
        j_end = min(KT, j_start + kt_per);
    }

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    __shared__ uint4 sX[2][8];

    if (j_start < j_end) {
        const uint64_t w_policy = make_l2_evict_first_policy();
        const uint64_t x_policy = make_l2_evict_last_policy();
        const __nv_bfloat16* x_row = x + (size_t)tok * (size_t)K;
        const uint4* w_base = reinterpret_cast<const uint4*>(w_u8) + (size_t)nt * KT * 32 + lane;
        const uint2* s_base = reinterpret_cast<const uint2*>(w_scale) + (size_t)nt * KT * 8 + g;

        uint4 w = ld_w_stream_u4(w_base + (size_t)j_start * 32, w_policy);
        uint2 s = ld_w_stream_u2(s_base + (size_t)j_start * 8, w_policy);
        pdl_wait();
        load_sx_m16n8k64_stage(x_row, sX[0], j_start, tid, x_policy);
        __syncthreads();

        int cur = 0;
        for (int j = j_start; j < j_end; ++j) {
            uint4 w_n = make_uint4(0u, 0u, 0u, 0u);
            uint2 s_n = make_uint2(0u, 0u);
            if (j + 1 < j_end) {
                load_sx_m16n8k64_stage(x_row, sX[cur ^ 1], j + 1, tid, x_policy);
                w_n = ld_w_stream_u4(w_base + (size_t)(j + 1) * 32, w_policy);
                s_n = ld_w_stream_u2(s_base + (size_t)(j + 1) * 8, w_policy);
            }

            const __half2 sc_lo0 = fp8_e4m3_to_h2_x128((s.x >> (b_lo * 8)) & 0xFFu);
            const __half2 sc_hi0 = fp8_e4m3_to_h2_x128((s.y >> (b_lo * 8)) & 0xFFu);
            const __half2 sc_lo1 = fp8_e4m3_to_h2_x128((s.x >> (b_hi * 8)) & 0xFFu);
            const __half2 sc_hi1 = fp8_e4m3_to_h2_x128((s.y >> (b_hi * 8)) & 0xFFu);
            const uint4 x0 = sX[cur][t];
            const uint4 x1 = sX[cur][4 + t];

            acc_lo += dot_e2m1x8_h2x4_f32(w.x, sc_lo0, x0) + dot_e2m1x8_h2x4_f32(w.z, sc_lo1, x1);
            acc_hi += dot_e2m1x8_h2x4_f32(w.y, sc_hi0, x0) + dot_e2m1x8_h2x4_f32(w.w, sc_hi1, x1);

            if (j + 1 < j_end) {
                w = w_n;
                s = s_n;
                cur ^= 1;
                __syncthreads();
            }
        }
    } else {
        pdl_wait();
    }

    // Reduce across the 4 K-lanes t = 0..3 within each quad
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

    if constexpr (HAS_SPLITK) {
        const size_t tile_id = (size_t)blockIdx.z * (size_t)gridDim.x + (size_t)blockIdx.x;
        float4* tile_buf = reinterpret_cast<float4*>(y_split) + tile_id * (size_t)split_k * 32ULL;
        if (t == 0) {
            st_global_cg_f4(tile_buf + (size_t)blockIdx.y * 32 + wid * 8 + g,
                            make_float4(acc_lo, acc_hi, 0.0f, 0.0f));
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (tid == 0) {
            const int prev = atomicAdd(&splitk_counters[tile_id], 1);
            const int is_last = (prev == split_k - 1) ? 1 : 0;
            if (is_last) splitk_counters[tile_id] = 0;
            s_is_last = is_last;
        }
        __syncthreads();
        if (!s_is_last) return;

        pdl_trigger_secondary();
        if (t == 0) {
            float sum_lo = 0.0f, sum_hi = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                const float4 v = ld_global_cg_f4(tile_buf + (size_t)s * 32 + wid * 8 + g);
                sum_lo += v.x;
                sum_hi += v.y;
            }
            const float outer = tile_scale2[nt] * 128.0f;
            const size_t row = (size_t)tok * (size_t)N;
            out[row + nb + g]     = __float2bfloat16_rn(sum_lo * outer);
            out[row + nb + g + 8] = __float2bfloat16_rn(sum_hi * outer);
        }
    } else {
        pdl_trigger_secondary();
        if (t == 0) {
            const float outer = tile_scale2[nt] * 128.0f;
            const size_t row = (size_t)tok * (size_t)N;
            out[row + nb + g]     = __float2bfloat16_rn(acc_lo * outer);
            out[row + nb + g + 8] = __float2bfloat16_rn(acc_hi * outer);
        }
    }
}

template <int M_TILES>
void dispatch_nvfp4_sm120_mt(
    const uint8_t* act_u8,
    const uint8_t* act_scale,
    const float* act_scale2,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    cudaStream_t stream)
{
    constexpr int TPC = M_TILES * 8;
    const int n_blocks = N / 64;
    const int z_blocks = (T + TPC - 1) / TPC;
    const int KT = K >> 6;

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
        launch_kernel_pdl(muse_nvfp4_sm120_cutlass_gemm_kernel<M_TILES, true>, grid, dim3(128), 0, stream,
            act_u8, act_scale, act_scale2, w_u8, w_scale, tile_scale2,
            out, scratch, counters, T, N, K, split_k);
    } else {
        launch_kernel_pdl(muse_nvfp4_sm120_cutlass_gemm_kernel<M_TILES, false>, grid, dim3(128), 0, stream,
            act_u8, act_scale, act_scale2, w_u8, w_scale, tile_scale2,
            out, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), T, N, K, 1);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void set_blackwell_fp4_mode(BlackwellFp4Mode mode) {
    g_blackwell_fp4_mode.store(static_cast<int>(mode), std::memory_order_release);
}

BlackwellFp4Mode get_blackwell_fp4_mode() {
    return resolve_blackwell_fp4_mode();
}

bool blackwell_fp4_compiled_for_device() {
    return query_blackwell_fp4_compiled_for_device();
}

bool blackwell_fp4_enabled() {
    const BlackwellFp4Mode mode = resolve_blackwell_fp4_mode();
    if (mode == BlackwellFp4Mode::Off) return false;
    const bool supported = query_blackwell_fp4_compiled_for_device();
    if (mode == BlackwellFp4Mode::On && !supported) {
        if (!g_blackwell_fp4_warned.exchange(true, std::memory_order_acq_rel)) {
            fprintf(stderr,
                    "[blackwell-fp4] Requested --blackwell-fp4=on, but this GPU/build lacks sm_120a/sm_121a FP4 support; "
                    "falling back to W4A16\n");
        }
    }
    return supported;
}

int get_blackwell_fp4_min_t() {
    static int cached = []() {
        int v = 1;
        if (const char* env = std::getenv("AMPEREGEN_BLACKWELL_FP4_MIN_T")) {
            int parsed = std::atoi(env);
            if (parsed >= 1) v = parsed;
        }
        return v;
    }();
    return cached;
}

void muse_nvfp4_ensure_scratch() {
    std::lock_guard<std::mutex> lk(g_nvfp4_scratch_mu);
    ensure_nvfp4_scratch_unlocked();
}

void muse_pack_nvfp4_u8_m16n8k64_launch(
    const uint8_t* src_u8,
    uint8_t* dst_u8,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((N % 16) != 0 || (K % 64) != 0) {
        throw std::runtime_error("muse_pack_nvfp4_u8_m16n8k64_launch: N%16==0 and K%64==0 required");
    }
    const size_t total_tiles = (size_t)(N >> 4) * (size_t)(K >> 6);
    const size_t warps_per_block = 4;
    const unsigned blocks = (unsigned)((total_tiles + warps_per_block - 1) / warps_per_block);
    muse_pack_nvfp4_u8_m16n8k64_kernel<<<blocks, 128, 0, stream>>>(src_u8, dst_u8, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void muse_dequant_nvfp4_m16n8k64_launch(
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    float scale2,
    __nv_bfloat16* out_bf16,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((N % 16) != 0 || (K % 64) != 0) {
        throw std::runtime_error("muse_dequant_nvfp4_m16n8k64_launch: N%16==0 and K%64==0 required");
    }
    const size_t total_tiles = (size_t)(N >> 4) * (size_t)(K >> 6);
    const unsigned blocks = (unsigned)((total_tiles + 3) / 4);
    muse_dequant_nvfp4_m16n8k64_kernel<<<blocks, 128, 0, stream>>>(w_u8, w_scale, scale2, out_bf16, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_nvfp4_quantize_act(
    const __nv_bfloat16* x,
    uint8_t* act_u8,
    uint8_t* act_scale,
    float* act_scale2,
    int T, int K,
    cudaStream_t stream)
{
    if (T <= 0 || K <= 0) return;
    if ((K % 64) != 0) {
        throw std::runtime_error("launch_muse_nvfp4_quantize_act: K must be a multiple of 64");
    }
    launch_kernel_pdl(muse_nvfp4_quantize_act_kernel, dim3((unsigned)T), dim3(256), 0, stream,
        x, act_u8, act_scale, act_scale2, K);
    CUDA_CHECK(cudaGetLastError());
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

void launch_muse_nvfp4_gemm_m16n8k64_w4a16(
    const __nv_bfloat16* x,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    cudaStream_t stream)
{
    if (T <= 0 || N <= 0 || K <= 0) return;
    if ((N % 64) != 0 || (K % 64) != 0) {
        throw std::runtime_error("launch_muse_nvfp4_gemm_m16n8k64_w4a16: N and K must be multiples of 64");
    }
    const int n_blocks = N / 64;
    const int KT = K >> 6;
    const int base_ctas = n_blocks * T;

    int split_k = 1;
    float* scratch = get_nvfp4_splitk_scratch(stream);
    int32_t* counters = g_nvfp4_splitk_counters;
    if (scratch != nullptr && counters != nullptr && KT >= 32 &&
        (size_t)base_ctas <= MAX_NVFP4_SPLITK_TILES) {
        const int sm_count = (g_nvfp4_sm_count > 0) ? g_nvfp4_sm_count : 108;
        const int target_ctas = sm_count * 6;
        if (base_ctas < target_ctas / 2) {
            int desired = (target_ctas + base_ctas - 1) / base_ctas;
            int max_by_kt = std::max(1, KT / 16);
            const size_t floats_per_split = (size_t)base_ctas * 128ULL;
            int max_by_buf = (int)(MAX_NVFP4_SPLITK_FLOATS / floats_per_split);
            split_k = std::min({desired, max_by_kt, max_by_buf, 8});
            if (split_k < 2) split_k = 1;
        }
    }

    dim3 grid((unsigned)n_blocks, (unsigned)split_k, (unsigned)T);
    if (split_k > 1) {
        launch_kernel_pdl(muse_nvfp4_m16n8k64_w4a16_kernel<true>, grid, dim3(128), 0, stream,
            x, w_u8, w_scale, tile_scale2, out, scratch, counters, N, K, split_k);
    } else {
        launch_kernel_pdl(muse_nvfp4_m16n8k64_w4a16_kernel<false>, grid, dim3(128), 0, stream,
            x, w_u8, w_scale, tile_scale2, out, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), N, K, 1);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_nvfp4_gemm_sm120_quantized(
    const uint8_t* act_u8,
    const uint8_t* act_scale,
    const float* act_scale2,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    cudaStream_t stream)
{
    if (T <= 0 || N <= 0 || K <= 0) return;
    if ((N % 64) != 0 || (K % 64) != 0) {
        throw std::runtime_error("launch_muse_nvfp4_gemm_sm120_quantized: N and K must be multiples of 64");
    }
    if (!query_blackwell_fp4_compiled_for_device()) {
        throw std::runtime_error("launch_muse_nvfp4_gemm_sm120_quantized: active GPU/build does not support sm_120a/sm_121a FP4 MMA");
    }
    if (T <= 8) {
        dispatch_nvfp4_sm120_mt<1>(act_u8, act_scale, act_scale2, w_u8, w_scale, tile_scale2, out, T, N, K, stream);
    } else if (T <= 16) {
        dispatch_nvfp4_sm120_mt<2>(act_u8, act_scale, act_scale2, w_u8, w_scale, tile_scale2, out, T, N, K, stream);
    } else if (T <= 32) {
        dispatch_nvfp4_sm120_mt<4>(act_u8, act_scale, act_scale2, w_u8, w_scale, tile_scale2, out, T, N, K, stream);
    } else {
        dispatch_nvfp4_sm120_mt<8>(act_u8, act_scale, act_scale2, w_u8, w_scale, tile_scale2, out, T, N, K, stream);
    }
}

void launch_muse_nvfp4_gemm_sm120(
    const __nv_bfloat16* x,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    cudaStream_t stream)
{
    if (T <= 0 || N <= 0 || K <= 0) return;
    if ((N % 64) != 0 || (K % 64) != 0) {
        throw std::runtime_error("launch_muse_nvfp4_gemm_sm120: N and K must be multiples of 64");
    }
    if (T < get_blackwell_fp4_min_t() || !query_blackwell_fp4_compiled_for_device() || !ensure_nvfp4_act_scratch(stream)) {
        launch_muse_nvfp4_gemm_m16n8k64_w4a16(x, w_u8, w_scale, tile_scale2, out, T, N, K, stream);
        return;
    }

    const size_t u8_per_tok = (size_t)(K >> 1);
    const size_t sc_per_tok = (size_t)(K >> 4);
    const int max_t_chunk = (int)std::min({
        MAX_NVFP4_ACT_U8_BYTES / u8_per_tok,
        MAX_NVFP4_ACT_SCALE_BYTES / sc_per_tok,
        MAX_NVFP4_ACT_SCALE2_ELEMS
    });
    if (max_t_chunk <= 0) {
        launch_muse_nvfp4_gemm_m16n8k64_w4a16(x, w_u8, w_scale, tile_scale2, out, T, N, K, stream);
        return;
    }

    for (int t0 = 0; t0 < T; t0 += max_t_chunk) {
        const int tc = std::min(max_t_chunk, T - t0);
        const __nv_bfloat16* x_slice = x + (size_t)t0 * (size_t)K;
        __nv_bfloat16* out_slice = out + (size_t)t0 * (size_t)N;
        launch_muse_nvfp4_quantize_act(x_slice, g_nvfp4_act_u8, g_nvfp4_act_scale, g_nvfp4_act_scale2, tc, K, stream);
        launch_muse_nvfp4_gemm_sm120_quantized(
            g_nvfp4_act_u8, g_nvfp4_act_scale, g_nvfp4_act_scale2,
            w_u8, w_scale, tile_scale2, out_slice, tc, N, K, stream);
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
