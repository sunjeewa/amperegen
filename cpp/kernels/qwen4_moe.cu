#include "kernels/qwen4_kernels.cuh"
#include "kernels/blackwell_pdl.cuh"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/nvfp4_mma_common.cuh"
#include "runtime/cuda_utils.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <cfloat>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace amperegen {

using namespace nvfp4;

namespace {

// Tiny static pre-allocated activation scratch for Blackwell small-T MoE decode (T <= 16 -> 56 KiB total).
// Pre-allocated by qwen4_moe_ensure_scratch() before CUDA graph capture (zero dynamic cudaMalloc).
constexpr int Q4_BW_MAX_DECODE_T = 16;
constexpr int Q4_BW_MAX_DECODE_SLOTS = Q4_BW_MAX_DECODE_T * Qwen4Config::TOP_K; // 128

std::mutex g_q4_bw_scratch_mu;
uint8_t* g_q4_bw_act_u8 = nullptr;   // [16, 1024]
uint8_t* g_q4_bw_act_sc = nullptr;   // [16, 128]
float*   g_q4_bw_act_s2 = nullptr;   // [16]
uint8_t* g_q4_bw_mid_u8 = nullptr;   // [128, 256]
uint8_t* g_q4_bw_mid_sc = nullptr;   // [128, 32]
float*   g_q4_bw_mid_s2 = nullptr;   // [128]

void ensure_q4_bw_scratch_unlocked() {
    if (!blackwell_fp4_compiled_for_device()) return;
    if (!g_q4_bw_act_u8) CUDA_CHECK(cudaMalloc(&g_q4_bw_act_u8, (size_t)Q4_BW_MAX_DECODE_T * (Qwen4Config::HIDDEN_SIZE / 2)));
    if (!g_q4_bw_act_sc) CUDA_CHECK(cudaMalloc(&g_q4_bw_act_sc, (size_t)Q4_BW_MAX_DECODE_T * (Qwen4Config::HIDDEN_SIZE / 16)));
    if (!g_q4_bw_act_s2) CUDA_CHECK(cudaMalloc(&g_q4_bw_act_s2, (size_t)Q4_BW_MAX_DECODE_T * sizeof(float)));
    if (!g_q4_bw_mid_u8) CUDA_CHECK(cudaMalloc(&g_q4_bw_mid_u8, (size_t)Q4_BW_MAX_DECODE_SLOTS * (Qwen4Config::MOE_INTER / 2)));
    if (!g_q4_bw_mid_sc) CUDA_CHECK(cudaMalloc(&g_q4_bw_mid_sc, (size_t)Q4_BW_MAX_DECODE_SLOTS * (Qwen4Config::MOE_INTER / 16)));
    if (!g_q4_bw_mid_s2) CUDA_CHECK(cudaMalloc(&g_q4_bw_mid_s2, (size_t)Q4_BW_MAX_DECODE_SLOTS * sizeof(float)));
}

bool ensure_q4_bw_decode_scratch(cudaStream_t stream) {
    if (g_q4_bw_act_u8 && g_q4_bw_act_sc && g_q4_bw_act_s2 &&
        g_q4_bw_mid_u8 && g_q4_bw_mid_sc && g_q4_bw_mid_s2) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_q4_bw_scratch_mu);
    ensure_q4_bw_scratch_unlocked();
    return (g_q4_bw_act_u8 && g_q4_bw_act_sc && g_q4_bw_act_s2 &&
            g_q4_bw_mid_u8 && g_q4_bw_mid_sc && g_q4_bw_mid_s2);
}

#if AMPEREGEN_HAS_BLACKWELL_FP4
__device__ __forceinline__ uint64_t q4_l2_evict_first_policy() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t q4_l2_evict_last_policy() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint4 q4_ld_w_stream_u4(const uint4* ptr, uint64_t policy) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ uint32_t q4_ld_w_stream_u32(const uint32_t* ptr, uint64_t policy) {
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ uint32_t q4_ld_x_persist_u32(const uint32_t* ptr, uint64_t policy) {
    uint32_t v;
    asm("ld.global.nc.L1::evict_last.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return v;
}
#endif

// ============================================================================
// 1. MoE Router Top-8 over 256 Experts (BF16 Logits -> FP32 Softmax -> Top-8 -> Renorm)
//    Grid: (T), Block: 32 (1 warp per token, 8 experts/lane)
// ============================================================================
__global__ void qwen4_moe_route_topk8_kernel(
    const __nv_bfloat16* __restrict__ logits, // [T, 256]
    int32_t* __restrict__ topk_ids,           // [T, 8]
    float* __restrict__ topk_weights,         // [T, 8]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;

    __shared__ float s_probs[256];
    const __nv_bfloat16* lrow = logits + (size_t)t * Qwen4Config::NUM_EXPERTS;

    float v[8];
    float mx = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = __bfloat162float(lrow[lane + i * 32]);
        v[i] = isfinite(x) ? x : -FLT_MAX;
        if (v[i] > mx) mx = v[i];
    }
    mx = warp_max(mx);
    if (!isfinite(mx)) mx = 0.0f;

    float sum_e = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (v[i] > -FLT_MAX * 0.5f) ? expf(v[i] - mx) : 0.0f;
        sum_e += v[i];
    }
    float total_e = warp_sum(sum_e);
    float inv_s = (total_e > 0.0f && isfinite(total_e)) ? (1.0f / total_e) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_probs[lane + i * 32] = v[i] * inv_s;
    }
    __syncwarp();

    int chosen_id[8];
    float chosen_p[8];
    for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
        float best_v = -1.0f;
        int best_e = Qwen4Config::NUM_EXPERTS;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = lane + i * 32;
            float p = s_probs[e];
            if (p > best_v || (p == best_v && e < best_e)) {
                best_v = p;
                best_e = e;
            }
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, s);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, s);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (best_e >= Qwen4Config::NUM_EXPERTS) {
            best_e = k;
            best_v = 0.0f;
        }
        if (lane == 0) {
            chosen_id[k] = best_e;
            chosen_p[k] = best_v;
            s_probs[best_e] = -1.0f;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < Qwen4Config::TOP_K; ++k) wsum += chosen_p[k];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        int32_t* id_out = topk_ids + (size_t)t * Qwen4Config::TOP_K;
        float* w_out = topk_weights + (size_t)t * Qwen4Config::TOP_K;
        #pragma unroll
        for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
            id_out[k] = chosen_id[k];
            w_out[k] = chosen_p[k] * inv_w;
        }
    }
}

// ============================================================================
// 1b. Fused Router Top-8 + Expert Grouper in 1 Launch (T <= 8, CUDA-graph safe!)
//     Grid: (1), Block: 256 (warps 0..T-1 route in parallel; all 256 threads group!)
// ============================================================================
__global__ void __launch_bounds__(256)
qwen4_moe_route_topk8_and_group_kernel(
    const __nv_bfloat16* __restrict__ logits, // [T, 256]
    int32_t* __restrict__ topk_ids,           // [T, 8]
    float* __restrict__ topk_weights,         // [T, 8]
    int32_t* __restrict__ grp_expert,         // [T * 8] (nullable if T == 1)
    int32_t* __restrict__ grp_count,          // [T * 8]
    int32_t* __restrict__ grp_slots,          // [T * 8 * 4]
    int T
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7
    const int lane = tid & 31; // 0..31
    const int total_slots = T * Qwen4Config::TOP_K;

    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_num_groups;

    if (tid == 0) s_num_groups = 0;
    if (T >= 2 && grp_count != nullptr && tid < total_slots) {
        grp_count[tid] = 0;
    }

    if (wid < T) {
        const __nv_bfloat16* lrow = logits + (size_t)wid * Qwen4Config::NUM_EXPERTS;
        float v[8];
        float mx = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = __bfloat162float(__ldg(&lrow[lane + i * 32]));
            v[i] = isfinite(x) ? x : -FLT_MAX;
            if (v[i] > mx) mx = v[i];
        }
        mx = warp_max(mx);
        if (!isfinite(mx)) mx = 0.0f;

        float sum_e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] > -FLT_MAX * 0.5f) ? expf(v[i] - mx) : 0.0f;
            sum_e += v[i];
        }
        float total_e = warp_sum(sum_e);
        float inv_s = (total_e > 0.0f && isfinite(total_e)) ? (1.0f / total_e) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] *= inv_s;
        }

        // 100% in-register top-8 selection (ZERO s_probs SMEM, ZERO __syncwarp!)
        int chosen_id[8];
        float chosen_p[8];
        #pragma unroll
        for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
            float best_v = -1.0f;
            int best_e = Qwen4Config::NUM_EXPERTS;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int e = lane + i * 32;
                float p = v[i];
                if (p > best_v || (p == best_v && e < best_e)) {
                    best_v = p;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, s);
                int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, s);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (best_e >= Qwen4Config::NUM_EXPERTS) {
                best_e = k;
                best_v = 0.0f;
            }
            chosen_id[k] = best_e;
            chosen_p[k] = best_v;
            if ((best_e & 31) == lane) {
                int bi = best_e >> 5;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == bi) v[i] = -1.0f;
                }
            }
        }

        if (lane == 0) {
            float wsum = 0.0f;
            #pragma unroll
            for (int k = 0; k < Qwen4Config::TOP_K; ++k) wsum += chosen_p[k];
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            int32_t* id_out = topk_ids + (size_t)wid * Qwen4Config::TOP_K;
            float* w_out = topk_weights + (size_t)wid * Qwen4Config::TOP_K;
            #pragma unroll
            for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
                id_out[k] = chosen_id[k];
                w_out[k] = chosen_p[k] * inv_w;
                s_ids[wid * 8 + k] = chosen_id[k];
            }
        }
    }

    if (T < 2 || grp_expert == nullptr) return;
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

// ============================================================================
// 1b-tc-fused. Single-Launch 81-CTA Tensor Core w_route_sh [1281, 2048] + TopK8 + Group (T = 2..8!)
//              - 81 CTAs x 256 threads (WARPS_K = 8, BN = 16 -> 100% mma.m16n8k16, 0 extra launches!)
//              - Last of CTAs 0..15 (256 router rows) runs in-register TopK8 + Group (0 spin-wait!)
// ============================================================================
template <int M_CONST>
__global__ void __launch_bounds__(256)
qwen4_moe_route_sh_tc_fused_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, 2048]
    const __nv_bfloat16* __restrict__ w_route_sh, // [1281, 2048]
    __nv_bfloat16* __restrict__ router_logits,    // [M, 256]
    __nv_bfloat16* __restrict__ sh_gate_up,       // [M, 1024]
    __nv_bfloat16* __restrict__ sh_gate_logit,    // [M]
    int32_t* __restrict__ topk_ids,               // [M, 8]
    float* __restrict__ topk_weights,             // [M, 8]
    int32_t* __restrict__ grp_expert,             // [M * 8]
    int32_t* __restrict__ grp_count,              // [M * 8]
    int32_t* __restrict__ grp_slots,              // [M * 8 * 4]
    int32_t* __restrict__ router_cnt              // [1] zero-init once
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE;      // 2048
    constexpr int E = Qwen4Config::NUM_EXPERTS;      // 256
    constexpr int SH2 = 2 * Qwen4Config::SHARED_INTER; // 1024
    constexpr int N_TOTAL = E + SH2 + 1;             // 1281
    constexpr int SX_STRIDE = K + 32;                // 2080 BF16 -> 0 bank conflicts for lds.128!

    const int bid = blockIdx.x;
    const int n_cta = bid * 16;
    if (n_cta >= N_TOTAL) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __nv_bfloat16 sX[M_CONST][SX_STRIDE];
    union TmpSh {
        float sRed[8][16][M_CONST];
        int32_t s_ids[64];
    };
    __shared__ TmpSh u;
    __shared__ int32_t s_num_groups;
    __shared__ int s_am_last;

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        reinterpret_cast<uint4*>(sX[m])[tid] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + tid);
    }
    __syncthreads();

    const int r_lo = min(N_TOTAL - 1, n_cta + g);
    const int r_hi = min(N_TOTAL - 1, n_cta + g + 8);
    const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(w_route_sh + (size_t)r_lo * K) + t;
    const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(w_route_sh + (size_t)r_hi * K) + t;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const bool active_m = (g < M_CONST);

    #pragma unroll
    for (int kt = wid; kt < (K / 64); kt += 8) {
        const size_t off0 = (size_t)kt * 8;
        uint4 w0_lo = __ldcg(w_lo_ptr + off0);
        uint4 w0_hi = __ldcg(w_hi_ptr + off0);
        uint4 w1_lo = __ldcg(w_lo_ptr + off0 + 4);
        uint4 w1_hi = __ldcg(w_hi_ptr + off0 + 4);

        uint4 xv0 = active_m ? *reinterpret_cast<const uint4*>(&sX[g][kt * 64 + 8 * t]) : make_uint4(0, 0, 0, 0);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(w0_lo.x), "r"(w0_hi.x), "r"(w0_lo.y), "r"(w0_hi.y), "r"(xv0.x), "r"(xv0.y));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(w0_lo.z), "r"(w0_hi.z), "r"(w0_lo.w), "r"(w0_hi.w), "r"(xv0.z), "r"(xv0.w));

        uint4 xv1 = active_m ? *reinterpret_cast<const uint4*>(&sX[g][kt * 64 + 32 + 8 * t]) : make_uint4(0, 0, 0, 0);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(w1_lo.x), "r"(w1_hi.x), "r"(w1_lo.y), "r"(w1_hi.y), "r"(xv1.x), "r"(xv1.y));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(w1_lo.z), "r"(w1_hi.z), "r"(w1_lo.w), "r"(w1_hi.w), "r"(xv1.z), "r"(xv1.w));
    }

    if (2 * t < M_CONST) {
        u.sRed[wid][g][2 * t]     = c0;
        u.sRed[wid][g + 8][2 * t] = c2;
    }
    if (2 * t + 1 < M_CONST) {
        u.sRed[wid][g][2 * t + 1]     = c1;
        u.sRed[wid][g + 8][2 * t + 1] = c3;
    }
    __syncthreads();

    if (tid < M_CONST * 16) {
        int m = tid >> 4;
        int nr = tid & 15;
        int n = n_cta + nr;
        if (n < N_TOTAL) {
            float sum = u.sRed[0][nr][m] + u.sRed[1][nr][m] + u.sRed[2][nr][m] + u.sRed[3][nr][m] +
                        u.sRed[4][nr][m] + u.sRed[5][nr][m] + u.sRed[6][nr][m] + u.sRed[7][nr][m];
            if (n < E) {
                router_logits[(size_t)m * E + n] = __float2bfloat16(sum);
            } else if (n < E + SH2) {
                sh_gate_up[(size_t)m * SH2 + (n - E)] = __float2bfloat16(sum);
            } else {
                sh_gate_logit[m] = __float2bfloat16(sum);
            }
        }
    }

    // Last of router CTAs 0..15 runs in-register TopK8 + Expert Grouper immediately (0 spin-wait!)
    if (bid < 16) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            int prev = atomicAdd(router_cnt, 1);
            if (prev == 15) {
                *router_cnt = 0;
                s_am_last = 1;
            } else {
                s_am_last = 0;
            }
        }
        __syncthreads();

        if (s_am_last) {
            constexpr int total_slots = M_CONST * Qwen4Config::TOP_K;
            if (tid == 0) s_num_groups = 0;
            if (grp_count != nullptr && tid < total_slots) grp_count[tid] = 0;
            if (wid < M_CONST) {
                const __nv_bfloat16* lrow = router_logits + (size_t)wid * E;
                float v[8];
                float mx = -FLT_MAX;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float x = __bfloat162float(__ldcg(&lrow[lane + i * 32]));
                    v[i] = isfinite(x) ? x : -FLT_MAX;
                    if (v[i] > mx) mx = v[i];
                }
                mx = warp_max(mx);
                if (!isfinite(mx)) mx = 0.0f;
                float sum_e = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = (v[i] > -FLT_MAX * 0.5f) ? expf(v[i] - mx) : 0.0f;
                    sum_e += v[i];
                }
                float total_e = warp_sum(sum_e);
                float inv_s = (total_e > 0.0f && isfinite(total_e)) ? (1.0f / total_e) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] *= inv_s;

                int chosen_id[8];
                float chosen_p[8];
                #pragma unroll
                for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
                    float best_v = -1.0f;
                    int best_e = E;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int e = lane + i * 32;
                        float p = v[i];
                        if (p > best_v || (p == best_v && e < best_e)) {
                            best_v = p; best_e = e;
                        }
                    }
                    #pragma unroll
                    for (int s = 16; s >= 1; s >>= 1) {
                        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, s);
                        int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, s);
                        if (ov > best_v || (ov == best_v && oe < best_e)) {
                            best_v = ov; best_e = oe;
                        }
                    }
                    if (best_e >= E) {
                        best_e = k;
                        best_v = 0.0f;
                    }
                    chosen_id[k] = best_e;
                    chosen_p[k] = best_v;
                    if ((best_e & 31) == lane) {
                        int bi = best_e >> 5;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (i == bi) v[i] = -1.0f;
                        }
                    }
                }
                if (lane == 0) {
                    float wsum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < Qwen4Config::TOP_K; ++k) wsum += chosen_p[k];
                    float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
                    int32_t* id_out = topk_ids + (size_t)wid * Qwen4Config::TOP_K;
                    float* w_out = topk_weights + (size_t)wid * Qwen4Config::TOP_K;
                    #pragma unroll
                    for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
                        id_out[k] = chosen_id[k];
                        w_out[k] = chosen_p[k] * inv_w;
                        u.s_ids[wid * 8 + k] = chosen_id[k];
                    }
                }
            }
            if (grp_expert != nullptr) {
                __syncthreads();
                int e = tid;
                int32_t local_slots[4];
                int n = 0;
                for (int i = 0; i < total_slots; ++i) {
                    if (u.s_ids[i] == e) {
                        local_slots[n++] = i;
                        if (n == 4) {
                            int gr = atomicAdd(&s_num_groups, 1);
                            grp_expert[gr] = e;
                            grp_count[gr] = 4;
                            grp_slots[gr * 4 + 0] = local_slots[0];
                            grp_slots[gr * 4 + 1] = local_slots[1];
                            grp_slots[gr * 4 + 2] = local_slots[2];
                            grp_slots[gr * 4 + 3] = local_slots[3];
                            n = 0;
                        }
                    }
                }
                if (n > 0) {
                    int gr = atomicAdd(&s_num_groups, 1);
                    grp_expert[gr] = e;
                    grp_count[gr] = n;
                    for (int k = 0; k < n; ++k) grp_slots[gr * 4 + k] = local_slots[k];
                }
            }
        }
    }
}

// ============================================================================
// 1c. Fused Shared SiLU*Up + w_sh_down [2048, 512] TC GEMM + Routed MoE sum8 + Add!
//     Grid: 128 CTAs (BN=16 -> 2048 exact), Block: 128 threads (WARPS_K=4, 2 K-tiles/warp)
//     Replaces 4 sequential launches (silu_mul + w_sh_down + moe_sum8 + add_shared_gated)!
// ============================================================================
__global__ void __launch_bounds__(128)
qwen4_moe_sh_down_sum8_tc_kernel(
    const __nv_bfloat16* __restrict__ sh_gate_up,    // [M, 1024]
    const __nv_bfloat16* __restrict__ w_sh_down,     // [2048, 512]
    const __nv_bfloat16* __restrict__ sh_gate_logit, // [M]
    const float* __restrict__ moe_partial_f32,       // [M * 8, 2048]
    __nv_bfloat16* __restrict__ out,                 // [M, 2048]
    int M
) {
    constexpr int K = Qwen4Config::SHARED_INTER; // 512
    constexpr int N = Qwen4Config::HIDDEN_SIZE;  // 2048
    constexpr int SMID_STRIDE = 544; // 512 + 32 pad -> 272 banks (16 mod 32) -> 0 bank conflicts!

    const int n_cta = blockIdx.x * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    union SharedBuf {
        __nv_bfloat16 sMid[8][SMID_STRIDE];
        float sRed[4][16][8];
    };
    __shared__ SharedBuf sh;

    // 1) Compute silu(gate) * up directly into sh.sMid[0..M-1, 0..511] (and zero M..7)
    pdl_wait();
    const int total_vec_m = M * (K / 8); // M * 64 uint4s
    for (int idx = tid; idx < total_vec_m; idx += 128) {
        int m = idx >> 6;
        int c8 = (idx & 63) << 3;
        const __nv_bfloat16* row = sh_gate_up + (size_t)m * (2 * K);
        uint4 gv = __ldg(reinterpret_cast<const uint4*>(row + c8));
        uint4 uv = __ldg(reinterpret_cast<const uint4*>(row + K + c8));
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        uint4 mv;
        __nv_bfloat162* mp = reinterpret_cast<__nv_bfloat162*>(&mv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fg = __bfloat1622float2(gp[k]);
            float2 fu = __bfloat1622float2(up[k]);
            mp[k] = __floats2bfloat162_rn(silu_f(fg.x) * fu.x, silu_f(fg.y) * fu.y);
        }
        *reinterpret_cast<uint4*>(&sh.sMid[m][c8]) = mv;
    }
    const int zero_vec = (8 - M) * (K / 8);
    for (int idx = tid; idx < zero_vec; idx += 128) {
        int m = M + (idx >> 6);
        int c8 = (idx & 63) << 3;
        *reinterpret_cast<uint4*>(&sh.sMid[m][c8]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // 2) WARPS_K=4, 2 K-tiles of 64 per warp (K=512 = 8 K-tiles total)
    const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(w_sh_down + (size_t)(n_cta + g) * K) + t;
    const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(w_sh_down + (size_t)(n_cta + g + 8) * K) + t;

    const size_t off_a = (size_t)wid * 8;
    const size_t off_b = (size_t)(wid + 4) * 8;
    uint4 a0_lo = __ldcg(w_lo_ptr + off_a);
    uint4 a0_hi = __ldcg(w_hi_ptr + off_a);
    uint4 a1_lo = __ldcg(w_lo_ptr + off_a + 4);
    uint4 a1_hi = __ldcg(w_hi_ptr + off_a + 4);
    uint4 b0_lo = __ldcg(w_lo_ptr + off_b);
    uint4 b0_hi = __ldcg(w_hi_ptr + off_b);
    uint4 b1_lo = __ldcg(w_lo_ptr + off_b + 4);
    uint4 b1_hi = __ldcg(w_hi_ptr + off_b + 4);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int ka = wid * 64;
    const int kb = (wid + 4) * 64;

    uint4 xv0 = *reinterpret_cast<const uint4*>(&sh.sMid[g][ka + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0_lo.x), "r"(a0_hi.x), "r"(a0_lo.y), "r"(a0_hi.y), "r"(xv0.x), "r"(xv0.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0_lo.z), "r"(a0_hi.z), "r"(a0_lo.w), "r"(a0_hi.w), "r"(xv0.z), "r"(xv0.w));

    uint4 xv1 = *reinterpret_cast<const uint4*>(&sh.sMid[g][ka + 32 + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a1_lo.x), "r"(a1_hi.x), "r"(a1_lo.y), "r"(a1_hi.y), "r"(xv1.x), "r"(xv1.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a1_lo.z), "r"(a1_hi.z), "r"(a1_lo.w), "r"(a1_hi.w), "r"(xv1.z), "r"(xv1.w));

    uint4 xv2 = *reinterpret_cast<const uint4*>(&sh.sMid[g][kb + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b0_lo.x), "r"(b0_hi.x), "r"(b0_lo.y), "r"(b0_hi.y), "r"(xv2.x), "r"(xv2.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b0_lo.z), "r"(b0_hi.z), "r"(b0_lo.w), "r"(b0_hi.w), "r"(xv2.z), "r"(xv2.w));

    uint4 xv3 = *reinterpret_cast<const uint4*>(&sh.sMid[g][kb + 32 + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b1_lo.x), "r"(b1_hi.x), "r"(b1_lo.y), "r"(b1_hi.y), "r"(xv3.x), "r"(xv3.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b1_lo.z), "r"(b1_hi.z), "r"(b1_lo.w), "r"(b1_hi.w), "r"(xv3.z), "r"(xv3.w));

    __syncthreads();
    sh.sRed[wid][g][2 * t]         = c0;
    sh.sRed[wid][g][2 * t + 1]     = c1;
    sh.sRed[wid][g + 8][2 * t]     = c2;
    sh.sRed[wid][g + 8][2 * t + 1] = c3;
    __syncthreads();

    pdl_trigger_secondary();
    if (tid < M * 16) {
        int m = tid >> 4;
        int nr = tid & 15;
        int n = n_cta + nr;
        float sh_v = __bfloat162float(__float2bfloat16(
            sh.sRed[0][nr][m] + sh.sRed[1][nr][m] + sh.sRed[2][nr][m] + sh.sRed[3][nr][m]));
        float gate_s = sigmoid_f(__bfloat162float(__ldg(&sh_gate_logit[m])));
        const float* base = moe_partial_f32 + (size_t)m * 8 * N + n;
        float r_sum = base[0 * N] + base[1 * N] + base[2 * N] + base[3 * N] +
                      base[4 * N] + base[5 * N] + base[6 * N] + base[7 * N];
        float r_bf = __bfloat162float(__float2bfloat16(r_sum));
        out[(size_t)m * N + n] = __float2bfloat16(fmaf(sh_v, gate_s, r_bf));
    }
}

// ============================================================================
// 2. Shared Expert Gated Add: out[t, d] += sh_down[t, d] * sigmoid(sh_gate[t])
//    Grid: (T), Block: 256 (1 uint4 = 8 BF16s per thread!)
// ============================================================================
__global__ void qwen4_moe_add_shared_gated_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ sh_down,
    const __nv_bfloat16* __restrict__ sh_gate_logit,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    float g = sigmoid_f(__bfloat162float(sh_gate_logit[t]));

    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)t * Qwen4Config::HIDDEN_SIZE);
    const uint4* s4 = reinterpret_cast<const uint4*>(sh_down + (size_t)t * Qwen4Config::HIDDEN_SIZE);
    uint4 ov = o4[tid];
    uint4 sv = s4[tid];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fo = __bfloat1622float2(op[k]);
        float2 fs = __bfloat1622float2(sp[k]);
        op[k] = __floats2bfloat162_rn(fmaf(fs.x, g, fo.x), fmaf(fs.y, g, fo.y));
    }
    o4[tid] = ov;
}

// ============================================================================
// 3. CUDA-Graph-Safe GPU 256-Expert Grouper (packs duplicates into groups <= 4)
//    Grid: (1), Block: 256 (1 thread per expert e in 0..255!)
// ============================================================================
__global__ void qwen4_moe_group_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ grp_expert,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ grp_slots,
    int total_slots
) {
    int e = threadIdx.x; // 0..255
    __shared__ int32_t s_ids[1024];
    __shared__ int32_t s_num_groups;
    if (e == 0) s_num_groups = 0;
    for (int i = e; i < total_slots; i += 256) {
        s_ids[i] = topk_ids[i];
        grp_count[i] = 0;
    }
    __syncthreads();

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

// ============================================================================
// 4. Warp-MMA Packed Tensor Core sm_80 NVFP4 MoE Decode & Grouped
//    - Offline packed W_packed: uint4[N/16, K/64, 32] (512B coalesced LDG.128 per warp!)
//    - Offline packed S_packed: uint2[N/16, K/64, 8]  (64B coalesced LDG.64, exact 2x32B sectors!)
//    - SIMD SWAR FP8x4->half2x4 scale decode when proven normal at load time (0 branches, 0 spills!)
//    - Direct mma.m16n8k16 accumulation via 4x HMUL2 (2x sm_80 FP16 throughput, 0 HMMA stall!)
//    - Bit-for-bit identical accumulation order for T=1 and T=4 (0 ULP mismatch!)
// ============================================================================
template <bool IS_GROUPED, int WARPS_N, bool ALL_NORMAL_SCALES>
__global__ void __launch_bounds__(WARPS_N * 4 * 32, IS_GROUPED ? 4 : 8)
qwen4_nvfp4_w13_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_scale2,
    __nv_bfloat16* __restrict__ mid_out,
    int total_slots
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE;      // 2048
    constexpr int KT = K / 64;                       // 32 k64 tiles
    constexpr int INTER = Qwen4Config::MOE_INTER;    // 512
    constexpr int NT_INTER = INTER / 16;             // 32 n16 tiles
    constexpr int MAX_CNT = IS_GROUPED ? 4 : 1;
    constexpr int THREADS = WARPS_N * 4 * 32;        // 128 or 256
    constexpr int BN = WARPS_N * 16;                 // 16 or 32
    constexpr int SX_STRIDE = (K / 4) + 4;           // 516 uint2 -> 0 LDS.64 bank conflicts!

    const int grp = blockIdx.y;
    if (grp >= total_slots) return;
    const int cnt = IS_GROUPED ? grp_count[grp] : 1;
    if (IS_GROUPED && cnt == 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid >> 2;    // 0 .. WARPS_N-1
    const int wk = wid & 3;     // 0 .. 3 (WARPS_K = 4)
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3

    union SharedBuf {
        uint2 sX[MAX_CNT][SX_STRIDE];
        float sRed[WARPS_N][4][2][16][MAX_CNT];
    };
    __shared__ SharedBuf sh;
    __shared__ int s_slots[MAX_CNT];

    if constexpr (IS_GROUPED) {
        if (tid < cnt) s_slots[tid] = grp_slots[grp * 4 + tid];
        for (int c = 0; c < cnt; ++c) {
            int sl = grp_slots[grp * 4 + c];
            load_bf16_to_mma_u2_smem_x16<K, THREADS>(x + (size_t)(sl >> 3) * K, sh.sX[c], tid);
        }
    } else {
        if (tid == 0) s_slots[0] = grp;
        load_bf16_to_mma_u2_smem_x16<K, THREADS>(x + (size_t)(grp >> 3) * K, sh.sX[0], tid);
    }
    __syncthreads();

    const int e = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const int nb_cta = blockIdx.x * BN;
    const int nb = nb_cta + wn * 16;
    const size_t nt_g = (size_t)e * (2 * NT_INTER) + (size_t)(nb >> 4);
    const size_t nt_u = nt_g + NT_INTER;
    const size_t k_start = (size_t)wk * 8;

    const uint4* wg_base = reinterpret_cast<const uint4*>(w13_u8) + (nt_g * KT + k_start) * 32 + lane;
    const uint4* wu_base = reinterpret_cast<const uint4*>(w13_u8) + (nt_u * KT + k_start) * 32 + lane;
    const uint2* sg_base = reinterpret_cast<const uint2*>(w13_scale) + (nt_g * KT + k_start) * 8 + g;
    const uint2* su_base = reinterpret_cast<const uint2*>(w13_scale) + (nt_u * KT + k_start) * 8 + g;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    const bool active_m = (g < cnt);

    uint4 wg = __ldcg(wg_base);
    uint4 wu = __ldcg(wu_base);
    uint2 sg = __ldcg(sg_base);
    uint2 su = __ldcg(su_base);

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint4 wg_n, wu_n;
        uint2 sg_n, su_n;
        if (step < 7) {
            wg_n = __ldcg(wg_base + (step + 1) * 32);
            wu_n = __ldcg(wu_base + (step + 1) * 32);
            sg_n = __ldcg(sg_base + (step + 1) * 8);
            su_n = __ldcg(su_base + (step + 1) * 8);
            if (step < 6) {
                if ((lane & 7) == 0) {
                    prefetch_l2(wg_base + (step + 2) * 32);
                    prefetch_l2(wu_base + (step + 2) * 32);
                }
                if (lane == 0) {
                    prefetch_l2(sg_base + (step + 2) * 8);
                    prefetch_l2(su_base + (step + 2) * 8);
                }
            }
        }

        const uint2* sx_ptr = active_m ? &sh.sX[g][(wk * 8 + step) * 16 + t] : nullptr;
        uint2 xv0 = active_m ? sx_ptr[ 0] : make_uint2(0, 0);
        uint2 xv1 = active_m ? sx_ptr[ 4] : make_uint2(0, 0);
        uint2 xv2 = active_m ? sx_ptr[ 8] : make_uint2(0, 0);
        uint2 xv3 = active_m ? sx_ptr[12] : make_uint2(0, 0);

        __half2 sl0, sl1, sl2, sl3, sh0, sh1, sh2, sh3;
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(sg.x, sl0, sl1, sl2, sl3);
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(sg.y, sh0, sh1, sh2, sh3);
        mma_nvfp4_block16_hmul2(wg.x, xv0, sl0, sh0, cg0, cg1, cg2, cg3);
        mma_nvfp4_block16_hmul2(wg.y, xv1, sl1, sh1, cg0, cg1, cg2, cg3);
        mma_nvfp4_block16_hmul2(wg.z, xv2, sl2, sh2, cg0, cg1, cg2, cg3);
        mma_nvfp4_block16_hmul2(wg.w, xv3, sl3, sh3, cg0, cg1, cg2, cg3);

        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(su.x, sl0, sl1, sl2, sl3);
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(su.y, sh0, sh1, sh2, sh3);
        mma_nvfp4_block16_hmul2(wu.x, xv0, sl0, sh0, cu0, cu1, cu2, cu3);
        mma_nvfp4_block16_hmul2(wu.y, xv1, sl1, sh1, cu0, cu1, cu2, cu3);
        mma_nvfp4_block16_hmul2(wu.z, xv2, sl2, sh2, cu0, cu1, cu2, cu3);
        mma_nvfp4_block16_hmul2(wu.w, xv3, sl3, sh3, cu0, cu1, cu2, cu3);

        if (step < 7) {
            wg = wg_n; wu = wu_n; sg = sg_n; su = su_n;
        }
    }

    __syncthreads();
    if constexpr (IS_GROUPED) {
        if (t < 2) {
            sh.sRed[wn][wk][0][g][2 * t]         = cg0;
            sh.sRed[wn][wk][0][g][2 * t + 1]     = cg1;
            sh.sRed[wn][wk][0][g + 8][2 * t]     = cg2;
            sh.sRed[wn][wk][0][g + 8][2 * t + 1] = cg3;
            sh.sRed[wn][wk][1][g][2 * t]         = cu0;
            sh.sRed[wn][wk][1][g][2 * t + 1]     = cu1;
            sh.sRed[wn][wk][1][g + 8][2 * t]     = cu2;
            sh.sRed[wn][wk][1][g + 8][2 * t + 1] = cu3;
        }
    } else {
        if (t == 0) {
            sh.sRed[wn][wk][0][g][0]     = cg0;
            sh.sRed[wn][wk][0][g + 8][0] = cg2;
            sh.sRed[wn][wk][1][g][0]     = cu0;
            sh.sRed[wn][wk][1][g + 8][0] = cu2;
        }
    }
    __syncthreads();

    if (tid < cnt * BN) {
        int c = tid / BN;
        int nr = tid - c * BN;
        int w_n = nr >> 4;
        int jr = nr & 15;
        int j = nb_cta + nr;
        float outer_g128 = w13_scale2[e * 2 + 0] * 128.0f;
        float outer_u128 = w13_scale2[e * 2 + 1] * 128.0f;
        float sv_g = (sh.sRed[w_n][0][0][jr][c] + sh.sRed[w_n][1][0][jr][c] +
                      sh.sRed[w_n][2][0][jr][c] + sh.sRed[w_n][3][0][jr][c]) * outer_g128;
        float sv_u = (sh.sRed[w_n][0][1][jr][c] + sh.sRed[w_n][1][1][jr][c] +
                      sh.sRed[w_n][2][1][jr][c] + sh.sRed[w_n][3][1][jr][c]) * outer_u128;
        int sl = s_slots[c];
        mid_out[(size_t)sl * INTER + j] = __float2bfloat16(silu_f(sv_g) * sv_u * topk_weights[sl]);
    }
}

template <bool IS_GROUPED, bool ALL_NORMAL_SCALES>
__global__ void __launch_bounds__(128, 8)
qwen4_nvfp4_w2_tc_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    float* __restrict__ partial_out,
    int total_slots
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int NT_N = N / 16;                // 128 n16 tiles
    constexpr int K = Qwen4Config::MOE_INTER;   // 512
    constexpr int KT = K / 64;                  // 8 k64 tiles
    constexpr int MAX_CNT = IS_GROUPED ? 4 : 1;
    constexpr int SM_STRIDE = (K / 4) + 4;      // 132 uint2 -> 0 LDS.64 bank conflicts!

    const int grp = blockIdx.y;
    if (grp >= total_slots) return;
    const int cnt = IS_GROUPED ? grp_count[grp] : 1;
    if (IS_GROUPED && cnt == 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3 (WARPS_N = 4, BN = 64 rows/CTA, 0 reduction sync!)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ uint2 sM[MAX_CNT][SM_STRIDE];
    __shared__ int s_slots[MAX_CNT];

    if constexpr (IS_GROUPED) {
        if (tid < cnt) s_slots[tid] = grp_slots[grp * 4 + tid];
        for (int c = 0; c < cnt; ++c) {
            int sl = grp_slots[grp * 4 + c];
            load_bf16_to_mma_u2_smem_x16<K, 128>(mid + (size_t)sl * K, sM[c], tid);
        }
    } else {
        if (tid == 0) s_slots[0] = grp;
        load_bf16_to_mma_u2_smem_x16<K, 128>(mid + (size_t)grp * K, sM[0], tid);
    }
    __syncthreads();

    const int e = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const int nb = blockIdx.x * 64 + wid * 16;
    const size_t nt = (size_t)e * NT_N + (size_t)(nb >> 4);

    const uint4* w_base = reinterpret_cast<const uint4*>(w2_u8) + nt * KT * 32 + lane;
    const uint2* s_base = reinterpret_cast<const uint2*>(w2_scale) + nt * KT * 8 + g;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const bool active_m = (g < cnt);

    uint4 w = __ldcg(w_base);
    uint2 s = __ldcg(s_base);

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint4 w_n;
        uint2 s_n;
        if (step < 7) {
            w_n = __ldcg(w_base + (step + 1) * 32);
            s_n = __ldcg(s_base + (step + 1) * 8);
            if (step < 6) {
                if ((lane & 7) == 0) prefetch_l2(w_base + (step + 2) * 32);
                if (lane == 0) prefetch_l2(s_base + (step + 2) * 8);
            }
        }

        const uint2* sm_ptr = active_m ? &sM[g][step * 16 + t] : nullptr;
        uint2 xv0 = active_m ? sm_ptr[ 0] : make_uint2(0, 0);
        uint2 xv1 = active_m ? sm_ptr[ 4] : make_uint2(0, 0);
        uint2 xv2 = active_m ? sm_ptr[ 8] : make_uint2(0, 0);
        uint2 xv3 = active_m ? sm_ptr[12] : make_uint2(0, 0);

        __half2 sl0, sl1, sl2, sl3, sh0, sh1, sh2, sh3;
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(s.x, sl0, sl1, sl2, sl3);
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(s.y, sh0, sh1, sh2, sh3);
        mma_nvfp4_block16_hmul2(w.x, xv0, sl0, sh0, c0, c1, c2, c3);
        mma_nvfp4_block16_hmul2(w.y, xv1, sl1, sh1, c0, c1, c2, c3);
        mma_nvfp4_block16_hmul2(w.z, xv2, sl2, sh2, c0, c1, c2, c3);
        mma_nvfp4_block16_hmul2(w.w, xv3, sl3, sh3, c0, c1, c2, c3);

        if (step < 7) {
            w = w_n; s = s_n;
        }
    }

    const float outer128 = w2_scale2[e] * 128.0f;
    const int m0 = 2 * t;
    const int m1 = m0 + 1;
    if (m0 < cnt) {
        int sl0 = s_slots[m0];
        partial_out[(size_t)sl0 * N + nb + g]     = c0 * outer128;
        partial_out[(size_t)sl0 * N + nb + g + 8] = c2 * outer128;
    }
    if constexpr (IS_GROUPED) {
        if (m1 < cnt) {
            int sl1 = s_slots[m1];
            partial_out[(size_t)sl1 * N + nb + g]     = c1 * outer128;
            partial_out[(size_t)sl1 * N + nb + g + 8] = c3 * outer128;
        }
    }
}

__global__ void qwen4_moe_sum8_kernel(
    const float* __restrict__ partial_out,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    constexpr int D = Qwen4Config::HIDDEN_SIZE;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= D || t >= T) return;
    pdl_wait();
    const float* base = partial_out + (size_t)t * 8 * D + col;
    float s = base[0 * D] + base[1 * D] + base[2 * D] + base[3 * D] +
              base[4 * D] + base[5 * D] + base[6 * D] + base[7 * D];
    pdl_trigger_secondary();
    out[(size_t)t * D + col] = __float2bfloat16(s);
}

// ============================================================================
// 4b. Offline Warp-MMA NVFP4 Packers (Load-Time Only: 0 extra VRAM, ~0.02s!)
// ============================================================================
__global__ void qwen4_pack_nvfp4_u8_mma_kernel(
    const uint8_t* __restrict__ src, // [N, K/2] row-major
    uint8_t* __restrict__ dst,       // uint4[N/16, K/64, 32]
    int N,
    int K
) {
    int KT = K >> 6;
    size_t total_tiles = (size_t)(N >> 4) * KT;
    size_t tile_idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (tile_idx >= total_tiles) return;

    int k64 = (int)(tile_idx % KT);
    size_t n_tile = tile_idx / KT;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int K_HALF = K >> 1;

    const uint8_t* row_lo = src + (n_tile * 16 + g) * K_HALF + k64 * 32;
    const uint8_t* row_hi = src + (n_tile * 16 + g + 8) * K_HALF + k64 * 32;

    uint32_t out_w[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint8_t b_lo0 = row_lo[b * 8 + t];
        uint8_t b_lo1 = row_lo[b * 8 + 4 + t];
        uint8_t b_hi0 = row_hi[b * 8 + t];
        uint8_t b_hi1 = row_hi[b * 8 + 4 + t];
        out_w[b] = ((uint32_t)(b_lo0 & 0xFu) <<  0) |
                   ((uint32_t)(b_hi0 & 0xFu) <<  4) |
                   ((uint32_t)(b_lo1 & 0xFu) <<  8) |
                   ((uint32_t)(b_hi1 & 0xFu) << 12) |
                   ((uint32_t)(b_lo0 >> 4)   << 16) |
                   ((uint32_t)(b_hi0 >> 4)   << 20) |
                   ((uint32_t)(b_lo1 >> 4)   << 24) |
                   ((uint32_t)(b_hi1 >> 4)   << 28);
    }
    reinterpret_cast<uint4*>(dst)[tile_idx * 32 + lane] =
        make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

__global__ void qwen4_pack_nvfp4_scale_mma_kernel(
    const uint8_t* __restrict__ src, // [N, K/16] row-major FP8 E4M3
    uint8_t* __restrict__ dst,       // uint2[N/16, K/64, 8]
    int N,
    int K,
    int32_t* __restrict__ d_has_non_normal
) {
    int KT = K >> 6;
    size_t total = (size_t)(N >> 4) * KT * 8;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int g = (int)(idx & 7);
    size_t tile_idx = idx >> 3;
    int k64 = (int)(tile_idx % KT);
    size_t n_tile = tile_idx / KT;
    int K_BLKS = K >> 4;

    const uint8_t* s_lo = src + (n_tile * 16 + g) * K_BLKS + k64 * 4;
    const uint8_t* s_hi = src + (n_tile * 16 + g + 8) * K_BLKS + k64 * 4;
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(s_lo);
    out.y = *reinterpret_cast<const uint32_t*>(s_hi);
    reinterpret_cast<uint2*>(dst)[idx] = out;

    if (d_has_non_normal != nullptr) {
        auto any_non_normal = [](uint32_t w) -> bool {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t b = (w >> (i * 8)) & 0xFFu;
                if (b < 8u || b > 126u) return true;
            }
            return false;
        };
        if (any_non_normal(out.x) || any_non_normal(out.y)) {
            *d_has_non_normal = 1;
        }
    }
}

// ============================================================================
// 5. Prefill Helpers (Warp-MMA Packed NVFP4 -> Row-Major BF16 Dequant, Gather, SwiGLU, Scatter)
// ============================================================================
__global__ void __launch_bounds__(128)
qwen4_dequant_nvfp4_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_scale,
    float scale2,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K
) {
    int KT = K >> 6;
    size_t total_tiles = (size_t)(N >> 4) * KT;
    size_t tile_idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (tile_idx >= total_tiles) return;

    int k64 = (int)(tile_idx % KT);
    size_t n_tile = tile_idx / KT;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    // 4 warps x 16 rows x 36 bf162 (144B/row, 16B-aligned, 4-bank stride -> 0 bank conflicts!)
    __shared__ __align__(16) __nv_bfloat162 sTile[4][16][36];

    uint4 w = __ldg(reinterpret_cast<const uint4*>(w_u8) + tile_idx * 32 + lane);
    uint2 s = __ldg(reinterpret_cast<const uint2*>(w_scale) + tile_idx * 8 + g);
    uint32_t ws[4] = {w.x, w.y, w.z, w.w};

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float sc_lo = fp8_e4m3_to_f32((s.x >> (b * 8)) & 0xFFu) * scale2;
        float sc_hi = fp8_e4m3_to_f32((s.y >> (b * 8)) & 0xFFu) * scale2;
        __half2 a0, a1, a2, a3;
        unpack_e2m1x8_to_h2x4_raw(ws[b], a0, a1, a2, a3);
        float2 f0 = __half22float2(a0);
        float2 f1 = __half22float2(a1);
        float2 f2 = __half22float2(a2);
        float2 f3 = __half22float2(a3);
        sTile[wid][g][b * 8 + t]         = __floats2bfloat162_rn((f0.x * 16384.0f) * sc_lo, (f0.y * 16384.0f) * sc_lo);
        sTile[wid][g + 8][b * 8 + t]     = __floats2bfloat162_rn((f1.x * 16384.0f) * sc_hi, (f1.y * 16384.0f) * sc_hi);
        sTile[wid][g][b * 8 + 4 + t]     = __floats2bfloat162_rn((f2.x * 16384.0f) * sc_lo, (f2.y * 16384.0f) * sc_lo);
        sTile[wid][g + 8][b * 8 + 4 + t] = __floats2bfloat162_rn((f3.x * 16384.0f) * sc_hi, (f3.y * 16384.0f) * sc_hi);
    }
    __syncwarp();

    // 100% 128B-coalesced uint4 stores (8 threads = 128B full row, 4 rows/iter x 4 iters = 16 rows!)
    int wr_r = lane >> 3; // 0..3
    int wr_c = lane & 7;  // 0..7
    #pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int r = rb + wr_r;
        uint4 v = *reinterpret_cast<const uint4*>(&sTile[wid][r][wr_c * 4]);
        reinterpret_cast<uint4*>(out_bf16 + (n_tile * 16 + r) * K + k64 * 64)[wr_c] = v;
    }
}

__global__ void qwen4_moe_gather_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ token_idx,
    __nv_bfloat16* __restrict__ dst,
    int total_rows,
    int D
) {
    int r = blockIdx.y;
    if (r >= total_rows) return;
    int t = token_idx[r];
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)t * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)r * D);
    int n4 = D >> 3;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        d4[i] = s4[i];
    }
}

__global__ void qwen4_moe_swiglu_weighted_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [rows, 1024] = [gate(512) | up(512)]
    const float* __restrict__ weights,         // [rows]
    __nv_bfloat16* __restrict__ out,           // [rows, 512]
    int rows
) {
    constexpr int INTER = Qwen4Config::MOE_INTER;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (col >= INTER || r >= rows) return;
    const __nv_bfloat16* row = gate_up + (size_t)r * (2 * INTER);
    float g = __bfloat162float(row[col]);
    float u = __bfloat162float(row[INTER + col]);
    out[(size_t)r * INTER + col] = __float2bfloat16(silu_f(g) * u * weights[r]);
}

template <bool FUSE_SHARED>
__global__ void __launch_bounds__(256)
qwen4_moe_scatter_reduce_kernel(
    const __nv_bfloat16* __restrict__ expert_out,
    const int32_t* __restrict__ src2dst,
    const __nv_bfloat16* __restrict__ x_in,       // [T, 2048] (when FUSE_SHARED)
    const __nv_bfloat16* __restrict__ sh_down,    // [T, 2048] (when FUSE_SHARED)
    const __nv_bfloat16* __restrict__ w_sh_gate,  // [1, 2048] (when FUSE_SHARED)
    __nv_bfloat16* __restrict__ out,
    int T
) {
    constexpr int D = Qwen4Config::HIDDEN_SIZE; // 2048 = 256 * 8 exact!
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ int32_t s_dst[Qwen4Config::TOP_K];
    __shared__ float s_gate_red[8];
    __shared__ float s_gate_s;
    pdl_wait();
    if (tid < Qwen4Config::TOP_K) {
        s_dst[tid] = src2dst[t * Qwen4Config::TOP_K + tid];
    }

    float g_partial = 0.0f;
    if constexpr (FUSE_SHARED) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_in + (size_t)t * D) + tid);
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_sh_gate) + tid);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            g_partial = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, g_partial));
        }
        g_partial = warp_sum(g_partial);
        if ((tid & 31) == 0) s_gate_red[tid >> 5] = g_partial;
    }
    __syncthreads();

    if constexpr (FUSE_SHARED) {
        if (tid == 0) {
            float g_dot = s_gate_red[0] + s_gate_red[1] + s_gate_red[2] + s_gate_red[3] +
                          s_gate_red[4] + s_gate_red[5] + s_gate_red[6] + s_gate_red[7];
            s_gate_s = sigmoid_f(__bfloat162float(__float2bfloat16(g_dot)));
        }
        __syncthreads();
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
        int dst_row = s_dst[k];
        uint4 v = __ldg(reinterpret_cast<const uint4*>(expert_out + (size_t)dst_row * D) + tid);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            acc[j * 2 + 0] += f.x;
            acc[j * 2 + 1] += f.y;
        }
    }

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    if constexpr (FUSE_SHARED) {
        float gs = s_gate_s;
        uint4 sv = __ldg(reinterpret_cast<const uint4*>(sh_down + (size_t)t * D) + tid);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(sp[j]);
            float r0 = __bfloat162float(__float2bfloat16(acc[j * 2 + 0]));
            float r1 = __bfloat162float(__float2bfloat16(acc[j * 2 + 1]));
            op[j] = __floats2bfloat162_rn(fmaf(sf.x, gs, r0), fmaf(sf.y, gs, r1));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[j] = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
        }
    }
    pdl_trigger_secondary();
    reinterpret_cast<uint4*>(out + (size_t)t * D)[tid] = ov;
}

// ============================================================================
// 5a. Graph-Capturable L2 Expert Weight Prefetch Kernel
//     Grid: 64 CTAs (4 experts/CTA = 256 experts), Block: 256 threads.
//     Zero global stores, zero host sync, 100% CUDA-graph safe on aux_stream!
// ============================================================================
__global__ void __launch_bounds__(256)
qwen4_moe_l2_prefetch_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_u8,
    size_t expert_bytes,
    size_t prefetch_bytes_per_expert,
    int total_pairs
) {
    const int e_base = blockIdx.x * 4;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_active;
    if (tid == 0) s_active = 0u;
    __syncthreads();

    uint32_t local_mask = 0u;
    for (int i = tid; i < total_pairs; i += 256) {
        int e = topk_ids[i];
        int rel = e - e_base;
        if ((unsigned)rel < 4u) {
            local_mask |= (1u << rel);
        }
    }
    if (local_mask) atomicOr(&s_active, local_mask);
    __syncthreads();

    uint32_t mask = s_active;
    if (!mask) return;

    const size_t n_lines = prefetch_bytes_per_expert >> 7; // 128B L2 cache lines
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (mask & (1u << r)) {
            const uint8_t* base = w_u8 + (size_t)(e_base + r) * expert_bytes;
            for (size_t ln = (size_t)tid; ln < n_lines; ln += 256) {
                prefetch_l2(base + (ln << 7));
            }
        }
    }
}

// ============================================================================
// 5b. Fused 100%-GPU Grouped-MoE NVFP4 Tensor Core Prefill
//     - Zero cudaStreamSynchronize, zero D2H/H2D, zero BF16 weight dequant!
//     - Reads offline Warp-MMA packed NVFP4 weights directly, unpacking each
//       E2M1 block16 ONCE and reusing across BM/8 M8-subtiles of mma.m16n8k16!
//     - Fuses gather(x) + W13(gate+up) + SwiGLU * routing_weight in 1 kernel!
// ============================================================================
__device__ __forceinline__ int block_exclusive_scan_256(int val, int* s_warp_sums, int& total_out) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int x = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp_sums[wid] = x;
    __syncthreads();
    if (wid == 0) {
        int w = (lane < 8) ? s_warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int y = __shfl_up_sync(0xFFFFFFFFu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp_sums[lane] = w;
    }
    __syncthreads();
    int w_excl = (wid > 0) ? s_warp_sums[wid - 1] : 0;
    total_out = s_warp_sums[7];
    __syncthreads();
    return w_excl + x - val;
}

__global__ void __launch_bounds__(256)
qwen4_moe_prefill_hist_and_tiles_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ d_cur,
    int4* __restrict__ d_tile_meta,
    int32_t* __restrict__ d_num_tiles,
    int total_pairs,
    int BM
) {
    int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    __shared__ int32_t s_cnt[Qwen4Config::NUM_EXPERTS];
    __shared__ int32_t s_wsum[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        int e = min(max(topk_ids[i], 0), Qwen4Config::NUM_EXPERTS - 1);
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    int cnt = s_cnt[tid];
    int total_rows = 0;
    int row_off = block_exclusive_scan_256(cnt, s_wsum, total_rows);
    d_cur[tid] = row_off;

    int nt = (cnt + BM - 1) / BM;
    int total_tiles = 0;
    int tile_off = block_exclusive_scan_256(nt, s_wsum, total_tiles);
    if (tid == 0) d_num_tiles[0] = total_tiles;

    for (int k = 0; k < nt; ++k) {
        int rs = row_off + k * BM;
        int rc = min(BM, cnt - k * BM);
        d_tile_meta[tile_off + k] = make_int4(tid, rs, rc, 0);
    }
}

__global__ void __launch_bounds__(256)
qwen4_moe_prefill_scatter_idx_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ d_cur,
    int32_t* __restrict__ moe_tok_idx,
    int32_t* __restrict__ moe_src2dst,
    float* __restrict__ moe_w_sorted,
    int total_pairs
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total_pairs) return;
    int e = min(max(topk_ids[i], 0), Qwen4Config::NUM_EXPERTS - 1);
    int dst = atomicAdd(&d_cur[e], 1);
    moe_tok_idx[dst] = i >> 3; // TOP_K == 8
    moe_src2dst[i] = dst;
    moe_w_sorted[dst] = topk_weights[i];
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        : : "r"(dst), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Convert BF16 x [T, 2048] -> MMA-B FP16 uint2 [T, 512] ONCE per layer!
// Grid: (T), Block: 128 (1 thread per block16 -> 2x LDG.128 + 2x STG.128, 100% coalesced!)
// Uses X_SCALE = 1.0f + finite FP16 clamping [-65504, 65504] to prevent outlier Inf*0 = NaN in HMMA!
__global__ void __launch_bounds__(128)
qwen4_moe_bf16_to_mma_u2_kernel(
    const __nv_bfloat16* __restrict__ x, // [T, 2048]
    uint2* __restrict__ x_mma,           // [T, 512]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int blk = threadIdx.x; // 0..127 (128 * 16 = 2048 exact!)

    const uint4* src4 = reinterpret_cast<const uint4*>(x + (size_t)t * Qwen4Config::HIDDEN_SIZE);
    uint4 v0 = __ldg(src4 + blk * 2 + 0);
    uint4 v1 = __ldg(src4 + blk * 2 + 1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    uint2 u[4];
    #pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        float2 f0 = __bfloat1622float2(p0[tt]);
        float2 f1 = __bfloat1622float2(p1[tt]);
        __half2 h0 = __floats2half2_rn(clamp_fp16_f32(f0.x), clamp_fp16_f32(f0.y));
        __half2 h1 = __floats2half2_rn(clamp_fp16_f32(f1.x), clamp_fp16_f32(f1.y));
        u[tt].x = *reinterpret_cast<const uint32_t*>(&h0);
        u[tt].y = *reinterpret_cast<const uint32_t*>(&h1);
    }

    uint4* dst4 = reinterpret_cast<uint4*>(x_mma + (size_t)t * 512 + blk * 4);
    dst4[0] = make_uint4(u[0].x, u[0].y, u[1].x, u[1].y);
    dst4[1] = make_uint4(u[2].x, u[2].y, u[3].x, u[3].y);
}

template <bool ALL_NORMAL_SCALES, int BYTE_IDX>
__device__ __forceinline__ __half2 decode_fp8_byte_to_h2_x128(uint32_t w) {
    if constexpr (ALL_NORMAL_SCALES) {
        constexpr uint32_t SEL = 0x4040u + 0x0101u * (uint32_t)BYTE_IDX;
        uint32_t u = ((__byte_perm(w, 0, SEL)) << 7) + 0x3C003C00u;
        return *reinterpret_cast<const __half2*>(&u);
    } else {
        return fp8_e4m3_to_h2_x128((w >> (BYTE_IDX * 8)) & 0xFFu);
    }
}

// Dual-N16 helper: unpacks BOTH w_a (gate / n0) and w_b (up / n1) block16s, then reuses
// EVERY LDS.64 (xv) across 2 back-to-back HMMAs -> cuts SMEM bandwidth & x/mid traffic 2x!
template <int M_SUBS, bool ALL_NORMAL_SCALES, int BLK>
__device__ __forceinline__ void mma_nvfp4_block16_prefill_dual_n16(
    uint32_t wa32, uint2 sa,
    uint32_t wb32, uint2 sb,
    const uint2 (*sX)[16],
    int g, int t,
    float ca[M_SUBS][4],
    float cb[M_SUBS][4]
) {
    __half2 sla = decode_fp8_byte_to_h2_x128<ALL_NORMAL_SCALES, BLK>(sa.x);
    __half2 sha = decode_fp8_byte_to_h2_x128<ALL_NORMAL_SCALES, BLK>(sa.y);
    __half2 slb = decode_fp8_byte_to_h2_x128<ALL_NORMAL_SCALES, BLK>(sb.x);
    __half2 shb = decode_fp8_byte_to_h2_x128<ALL_NORMAL_SCALES, BLK>(sb.y);

    __half2 a0, a1, a2, a3, b0, b1, b2, b3;
    unpack_e2m1x8_to_h2x4_raw(wa32, a0, a1, a2, a3);
    a0 = __hmul2(a0, sla); a1 = __hmul2(a1, sha);
    a2 = __hmul2(a2, sla); a3 = __hmul2(a3, sha);
    unpack_e2m1x8_to_h2x4_raw(wb32, b0, b1, b2, b3);
    b0 = __hmul2(b0, slb); b1 = __hmul2(b1, shb);
    b2 = __hmul2(b2, slb); b3 = __hmul2(b3, shb);

    uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&a0);
    uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&a1);
    uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&a2);
    uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&a3);
    uint32_t ub0 = *reinterpret_cast<const uint32_t*>(&b0);
    uint32_t ub1 = *reinterpret_cast<const uint32_t*>(&b1);
    uint32_t ub2 = *reinterpret_cast<const uint32_t*>(&b2);
    uint32_t ub3 = *reinterpret_cast<const uint32_t*>(&b3);

    int col = ((BLK ^ (g & 3)) << 2) + t;
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        uint2 xv = sX[ms * 8 + g][col];
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(ca[ms][0]), "+f"(ca[ms][1]), "+f"(ca[ms][2]), "+f"(ca[ms][3])
            : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(xv.x), "r"(xv.y));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(cb[ms][0]), "+f"(cb[ms][1]), "+f"(cb[ms][2]), "+f"(cb[ms][3])
            : "r"(ub0), "r"(ub1), "r"(ub2), "r"(ub3), "r"(xv.x), "r"(xv.y));
    }
}

// Fused W13(gate+up) + In-Register SwiGLU * w_sorted -> MMA-B uint2 mid_mma_out [T*8, 128]
// Block: 256 threads (8 warps, each warp computes BOTH gate AND up for 16 rows -> BN_half=128, ONLY 4 N-blocks!)
// 1 LDS.64 feeds 2 HMMAs, ZERO FP32 sGU SMEM (only 16 KB SMEM total!), 2-stage cp.async pipeline!
template <int BM, bool ALL_NORMAL_SCALES>
__global__ void __launch_bounds__(256, BM <= 16 ? 3 : 2)
qwen4_moe_w13_swiglu_nvfp4_prefill_kernel(
    const uint2* __restrict__ x_mma,              // [T, 512] uint2 (FP16*8 MMA-B layout)
    const int4* __restrict__ d_tile_meta,         // [num_tiles] (e, row_start, row_cnt, 0)
    const int32_t* __restrict__ d_num_tiles,      // [1]
    const int32_t* __restrict__ moe_tok_idx,      // [T * 8]
    const float* __restrict__ moe_w_sorted,       // [T * 8]
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_scale2,
    uint2* __restrict__ mid_mma_out               // [T * 8, 128] uint2 (FP16*8 MMA-B layout)
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE;   // 2048
    constexpr int KT = K / 64;                    // 32
    constexpr int INTER = Qwen4Config::MOE_INTER; // 512
    constexpr int NT_INTER = INTER / 16;          // 32
    constexpr int M_SUBS = BM / 8;

    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int4 meta = d_tile_meta[tile_id];
    const int e = meta.x;
    const int row_start = meta.y;
    const int row_cnt = meta.z;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 (each warp owns 16 rows of BOTH gate AND up!)
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3

    union SharedBuf {
        uint2 sX[2][BM][16];
        __half sMidH[BM][128];  // 16 KB for BM=64 (exact match with sX[2]!)
    };
    __shared__ SharedBuf sh;
    __shared__ int32_t s_tok[BM];
    __shared__ float s_w[BM];

    if (tid < BM) {
        s_tok[tid] = (tid < row_cnt) ? moe_tok_idx[row_start + tid] : 0;
        s_w[tid]   = (tid < row_cnt) ? moe_w_sorted[row_start + tid] : 0.0f;
    }
    __syncthreads();

    const int nb_cta = blockIdx.x * 128;
    const int nb = nb_cta + wid * 16;
    const size_t nt_g = (size_t)e * (2 * NT_INTER) + (size_t)(nb >> 4);
    const size_t nt_u = nt_g + NT_INTER;
    const uint4* wg_base = reinterpret_cast<const uint4*>(w13_u8) + nt_g * KT * 32 + lane;
    const uint4* wu_base = reinterpret_cast<const uint4*>(w13_u8) + nt_u * KT * 32 + lane;
    const uint2* sg_base = reinterpret_cast<const uint2*>(w13_scale) + nt_g * KT * 8 + g;
    const uint2* su_base = reinterpret_cast<const uint2*>(w13_scale) + nt_u * KT * 8 + g;

    float cg[M_SUBS][4], cu[M_SUBS][4];
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        cg[ms][0] = 0.0f; cg[ms][1] = 0.0f; cg[ms][2] = 0.0f; cg[ms][3] = 0.0f;
        cu[ms][0] = 0.0f; cu[ms][1] = 0.0f; cu[ms][2] = 0.0f; cu[ms][3] = 0.0f;
    }

    auto issue_load_x = [&](int buf, int k64) {
        #pragma unroll
        for (int idx = tid; idx < BM * 8; idx += 256) {
            int m = idx >> 3;
            int u4 = idx & 7;
            int blk = u4 >> 1;
            int half = u4 & 1;
            int sblk = blk ^ (m & 3);
            const uint2* src = x_mma + (size_t)s_tok[m] * 512 + k64 * 16 + u4 * 2;
            uint2* dst = &sh.sX[buf][m][sblk * 4 + half * 2];
            cp_async_ca_16(dst, src, m < row_cnt);
        }
        cp_async_commit();
    };

    issue_load_x(0, 0);
    uint4 wg = __ldcg(wg_base);
    uint4 wu = __ldcg(wu_base);
    uint2 sg = __ldcg(sg_base);
    uint2 su = __ldcg(su_base);
    cp_async_wait_all();
    __syncthreads();

    if constexpr (M_SUBS >= 2) {
        if (row_cnt <= BM / 2) {
            constexpr int HALF_SUBS = M_SUBS / 2;
            #pragma unroll 1
            for (int k64 = 0; k64 < KT; ++k64) {
                int cur = k64 & 1;
                uint4 wg_n, wu_n;
                uint2 sg_n, su_n;
                if (k64 + 1 < KT) {
                    issue_load_x(cur ^ 1, k64 + 1);
                    wg_n = __ldcg(wg_base + (k64 + 1) * 32);
                    wu_n = __ldcg(wu_base + (k64 + 1) * 32);
                    sg_n = __ldcg(sg_base + (k64 + 1) * 8);
                    su_n = __ldcg(su_base + (k64 + 1) * 8);
                    if constexpr (BM <= 32) {
                        if (k64 + 2 < KT) {
                            if ((lane & 7) == 0) {
                                prefetch_l2(wg_base + (k64 + 2) * 32);
                                prefetch_l2(wu_base + (k64 + 2) * 32);
                            }
                            if (lane == 0) {
                                prefetch_l2(sg_base + (k64 + 2) * 8);
                                prefetch_l2(su_base + (k64 + 2) * 8);
                            }
                        }
                    }
                }

                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 0>(wg.x, sg, wu.x, su, sh.sX[cur], g, t, cg, cu);
                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 1>(wg.y, sg, wu.y, su, sh.sX[cur], g, t, cg, cu);
                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 2>(wg.z, sg, wu.z, su, sh.sX[cur], g, t, cg, cu);
                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 3>(wg.w, sg, wu.w, su, sh.sX[cur], g, t, cg, cu);

                if (k64 + 1 < KT) {
                    wg = wg_n; wu = wu_n; sg = sg_n; su = su_n;
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        } else {
            #pragma unroll 1
            for (int k64 = 0; k64 < KT; ++k64) {
                int cur = k64 & 1;
                uint4 wg_n, wu_n;
                uint2 sg_n, su_n;
                if (k64 + 1 < KT) {
                    issue_load_x(cur ^ 1, k64 + 1);
                    wg_n = __ldcg(wg_base + (k64 + 1) * 32);
                    wu_n = __ldcg(wu_base + (k64 + 1) * 32);
                    sg_n = __ldcg(sg_base + (k64 + 1) * 8);
                    su_n = __ldcg(su_base + (k64 + 1) * 8);
                    if constexpr (BM <= 32) {
                        if (k64 + 2 < KT) {
                            if ((lane & 7) == 0) {
                                prefetch_l2(wg_base + (k64 + 2) * 32);
                                prefetch_l2(wu_base + (k64 + 2) * 32);
                            }
                            if (lane == 0) {
                                prefetch_l2(sg_base + (k64 + 2) * 8);
                                prefetch_l2(su_base + (k64 + 2) * 8);
                            }
                        }
                    }
                }

                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 0>(wg.x, sg, wu.x, su, sh.sX[cur], g, t, cg, cu);
                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 1>(wg.y, sg, wu.y, su, sh.sX[cur], g, t, cg, cu);
                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 2>(wg.z, sg, wu.z, su, sh.sX[cur], g, t, cg, cu);
                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 3>(wg.w, sg, wu.w, su, sh.sX[cur], g, t, cg, cu);

                if (k64 + 1 < KT) {
                    wg = wg_n; wu = wu_n; sg = sg_n; su = su_n;
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int k64 = 0; k64 < KT; ++k64) {
            int cur = k64 & 1;
            uint4 wg_n, wu_n;
            uint2 sg_n, su_n;
            if (k64 + 1 < KT) {
                issue_load_x(cur ^ 1, k64 + 1);
                wg_n = __ldcg(wg_base + (k64 + 1) * 32);
                wu_n = __ldcg(wu_base + (k64 + 1) * 32);
                sg_n = __ldcg(sg_base + (k64 + 1) * 8);
                su_n = __ldcg(su_base + (k64 + 1) * 8);
                if (k64 + 2 < KT) {
                    if ((lane & 7) == 0) {
                        prefetch_l2(wg_base + (k64 + 2) * 32);
                        prefetch_l2(wu_base + (k64 + 2) * 32);
                    }
                    if (lane == 0) {
                        prefetch_l2(sg_base + (k64 + 2) * 8);
                        prefetch_l2(su_base + (k64 + 2) * 8);
                    }
                }
            }

            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 0>(wg.x, sg, wu.x, su, sh.sX[cur], g, t, cg, cu);
            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 1>(wg.y, sg, wu.y, su, sh.sX[cur], g, t, cg, cu);
            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 2>(wg.z, sg, wu.z, su, sh.sX[cur], g, t, cg, cu);
            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 3>(wg.w, sg, wu.w, su, sh.sX[cur], g, t, cg, cu);

            if (k64 + 1 < KT) {
                wg = wg_n; wu = wu_n; sg = sg_n; su = su_n;
                cp_async_wait_all();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    // Epilogue: 100% in-register SwiGLU * w_sorted -> clamped FP16 sh.sMidH[BM][128] -> coalesced MMA-B uint2!
    const float outer_g128 = w13_scale2[e * 2 + 0] * 128.0f;
    const float outer_u128 = w13_scale2[e * 2 + 1] * 128.0f;
    const int col_lo = wid * 16 + g;
    const int col_hi = col_lo + 8;
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        int m0 = ms * 8 + 2 * t;
        int m1 = m0 + 1;
        float rw0 = s_w[m0];
        float rw1 = s_w[m1];
        sh.sMidH[m0][col_lo] = __float2half_rn(clamp_fp16_f32(silu_f(cg[ms][0] * outer_g128) * (cu[ms][0] * outer_u128) * rw0));
        sh.sMidH[m1][col_lo] = __float2half_rn(clamp_fp16_f32(silu_f(cg[ms][1] * outer_g128) * (cu[ms][1] * outer_u128) * rw1));
        sh.sMidH[m0][col_hi] = __float2half_rn(clamp_fp16_f32(silu_f(cg[ms][2] * outer_g128) * (cu[ms][2] * outer_u128) * rw0));
        sh.sMidH[m1][col_hi] = __float2half_rn(clamp_fp16_f32(silu_f(cg[ms][3] * outer_g128) * (cu[ms][3] * outer_u128) * rw1));
    }
    __syncthreads();

    const int total_u2 = row_cnt * 32; // 128 cols = 8 block16s x 4 uint2 = 32 uint2 per row
    const int mid_col_base = blockIdx.x * 32;
    for (int idx = tid; idx < total_u2; idx += 256) {
        int m = idx >> 5;
        int sub = idx & 31;
        int blk = sub >> 2;
        int tt = sub & 3;
        int c0 = blk * 16 + 2 * tt;
        int c1 = blk * 16 + 8 + 2 * tt;
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&sh.sMidH[m][c0]);
        u.y = *reinterpret_cast<const uint32_t*>(&sh.sMidH[m][c1]);
        mid_mma_out[(size_t)(row_start + m) * 128 + mid_col_base + sub] = u;
    }
}

// Fused W2 NVFP4 Tensor Core Prefill reading MMA-B uint2 mid_mma_in directly!
// Block: 256 threads (8 warps x 2 N16-tiles/warp -> BN=256, ONLY 8 N-blocks across H=2048!)
template <int BM, bool ALL_NORMAL_SCALES>
__global__ void __launch_bounds__(256, BM <= 16 ? 3 : 2)
qwen4_moe_w2_nvfp4_prefill_kernel(
    const uint2* __restrict__ mid_mma_in,         // [T * 8, 128] uint2 (already sorted & MMA-B!)
    const int4* __restrict__ d_tile_meta,         // [num_tiles] (e, row_start, row_cnt, 0)
    const int32_t* __restrict__ d_num_tiles,      // [1]
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    __nv_bfloat16* __restrict__ out_sorted        // [T * 8, 2048]
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE;   // 2048
    constexpr int NT_N = N / 16;                  // 128
    constexpr int K = Qwen4Config::MOE_INTER;     // 512
    constexpr int KT = K / 64;                    // 8
    constexpr int M_SUBS = BM / 8;

    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int4 meta = d_tile_meta[tile_id];
    const int e = meta.x;
    const int row_start = meta.y;
    const int row_cnt = meta.z;

    const int tid = threadIdx.x;
    const int wid = tid >> 5; // 0..7 (2 N16 tiles/warp -> BN=256, 8 N-blocks across 2048!)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    union SharedBuf {
        uint2 sM[2][BM][16];
        __nv_bfloat16 sOut[BM][256]; // 32 KB for BM=64
    };
    __shared__ SharedBuf sh;

    const int nb_cta = blockIdx.x * 256;
    const int nb0 = nb_cta + wid * 32;
    const size_t nt0 = (size_t)e * NT_N + (size_t)(nb0 >> 4);
    const size_t nt1 = nt0 + 1;
    const uint4* w0_base = reinterpret_cast<const uint4*>(w2_u8) + nt0 * KT * 32 + lane;
    const uint4* w1_base = reinterpret_cast<const uint4*>(w2_u8) + nt1 * KT * 32 + lane;
    const uint2* s0_base = reinterpret_cast<const uint2*>(w2_scale) + nt0 * KT * 8 + g;
    const uint2* s1_base = reinterpret_cast<const uint2*>(w2_scale) + nt1 * KT * 8 + g;

    float c0[M_SUBS][4], c1[M_SUBS][4];
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        c0[ms][0] = 0.0f; c0[ms][1] = 0.0f; c0[ms][2] = 0.0f; c0[ms][3] = 0.0f;
        c1[ms][0] = 0.0f; c1[ms][1] = 0.0f; c1[ms][2] = 0.0f; c1[ms][3] = 0.0f;
    }

    auto issue_load_m = [&](int buf, int k64) {
        #pragma unroll
        for (int idx = tid; idx < BM * 8; idx += 256) {
            int m = idx >> 3;
            int u4 = idx & 7;
            int blk = u4 >> 1;
            int half = u4 & 1;
            int sblk = blk ^ (m & 3);
            int safe_row = (m < row_cnt) ? (row_start + m) : row_start;
            const uint2* src = mid_mma_in + (size_t)safe_row * 128 + k64 * 16 + u4 * 2;
            uint2* dst = &sh.sM[buf][m][sblk * 4 + half * 2];
            cp_async_ca_16(dst, src, m < row_cnt);
        }
        cp_async_commit();
    };

    issue_load_m(0, 0);
    uint4 w0 = __ldcg(w0_base);
    uint4 w1 = __ldcg(w1_base);
    uint2 s0 = __ldcg(s0_base);
    uint2 s1 = __ldcg(s1_base);
    cp_async_wait_all();
    __syncthreads();

    if constexpr (M_SUBS >= 2) {
        if (row_cnt <= BM / 2) {
            constexpr int HALF_SUBS = M_SUBS / 2;
            #pragma unroll 1
            for (int k64 = 0; k64 < KT; ++k64) {
                int cur = k64 & 1;
                uint4 w0_n, w1_n;
                uint2 s0_n, s1_n;
                if (k64 + 1 < KT) {
                    issue_load_m(cur ^ 1, k64 + 1);
                    w0_n = __ldcg(w0_base + (k64 + 1) * 32);
                    w1_n = __ldcg(w1_base + (k64 + 1) * 32);
                    s0_n = __ldcg(s0_base + (k64 + 1) * 8);
                    s1_n = __ldcg(s1_base + (k64 + 1) * 8);
                    if constexpr (BM <= 32) {
                        if (k64 + 2 < KT) {
                            if ((lane & 7) == 0) {
                                prefetch_l2(w0_base + (k64 + 2) * 32);
                                prefetch_l2(w1_base + (k64 + 2) * 32);
                            }
                            if (lane == 0) {
                                prefetch_l2(s0_base + (k64 + 2) * 8);
                                prefetch_l2(s1_base + (k64 + 2) * 8);
                            }
                        }
                    }
                }

                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 0>(w0.x, s0, w1.x, s1, sh.sM[cur], g, t, c0, c1);
                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 1>(w0.y, s0, w1.y, s1, sh.sM[cur], g, t, c0, c1);
                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 2>(w0.z, s0, w1.z, s1, sh.sM[cur], g, t, c0, c1);
                mma_nvfp4_block16_prefill_dual_n16<HALF_SUBS, ALL_NORMAL_SCALES, 3>(w0.w, s0, w1.w, s1, sh.sM[cur], g, t, c0, c1);

                if (k64 + 1 < KT) {
                    w0 = w0_n; w1 = w1_n; s0 = s0_n; s1 = s1_n;
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        } else {
            #pragma unroll 1
            for (int k64 = 0; k64 < KT; ++k64) {
                int cur = k64 & 1;
                uint4 w0_n, w1_n;
                uint2 s0_n, s1_n;
                if (k64 + 1 < KT) {
                    issue_load_m(cur ^ 1, k64 + 1);
                    w0_n = __ldcg(w0_base + (k64 + 1) * 32);
                    w1_n = __ldcg(w1_base + (k64 + 1) * 32);
                    s0_n = __ldcg(s0_base + (k64 + 1) * 8);
                    s1_n = __ldcg(s1_base + (k64 + 1) * 8);
                    if constexpr (BM <= 32) {
                        if (k64 + 2 < KT) {
                            if ((lane & 7) == 0) {
                                prefetch_l2(w0_base + (k64 + 2) * 32);
                                prefetch_l2(w1_base + (k64 + 2) * 32);
                            }
                            if (lane == 0) {
                                prefetch_l2(s0_base + (k64 + 2) * 8);
                                prefetch_l2(s1_base + (k64 + 2) * 8);
                            }
                        }
                    }
                }

                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 0>(w0.x, s0, w1.x, s1, sh.sM[cur], g, t, c0, c1);
                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 1>(w0.y, s0, w1.y, s1, sh.sM[cur], g, t, c0, c1);
                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 2>(w0.z, s0, w1.z, s1, sh.sM[cur], g, t, c0, c1);
                mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 3>(w0.w, s0, w1.w, s1, sh.sM[cur], g, t, c0, c1);

                if (k64 + 1 < KT) {
                    w0 = w0_n; w1 = w1_n; s0 = s0_n; s1 = s1_n;
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int k64 = 0; k64 < KT; ++k64) {
            int cur = k64 & 1;
            uint4 w0_n, w1_n;
            uint2 s0_n, s1_n;
            if (k64 + 1 < KT) {
                issue_load_m(cur ^ 1, k64 + 1);
                w0_n = __ldcg(w0_base + (k64 + 1) * 32);
                w1_n = __ldcg(w1_base + (k64 + 1) * 32);
                s0_n = __ldcg(s0_base + (k64 + 1) * 8);
                s1_n = __ldcg(s1_base + (k64 + 1) * 8);
                if (k64 + 2 < KT) {
                    if ((lane & 7) == 0) {
                        prefetch_l2(w0_base + (k64 + 2) * 32);
                        prefetch_l2(w1_base + (k64 + 2) * 32);
                    }
                    if (lane == 0) {
                        prefetch_l2(s0_base + (k64 + 2) * 8);
                        prefetch_l2(s1_base + (k64 + 2) * 8);
                    }
                }
            }

            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 0>(w0.x, s0, w1.x, s1, sh.sM[cur], g, t, c0, c1);
            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 1>(w0.y, s0, w1.y, s1, sh.sM[cur], g, t, c0, c1);
            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 2>(w0.z, s0, w1.z, s1, sh.sM[cur], g, t, c0, c1);
            mma_nvfp4_block16_prefill_dual_n16<M_SUBS, ALL_NORMAL_SCALES, 3>(w0.w, s0, w1.w, s1, sh.sM[cur], g, t, c0, c1);

            if (k64 + 1 < KT) {
                w0 = w0_n; w1 = w1_n; s0 = s0_n; s1 = s1_n;
                cp_async_wait_all();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    // Epilogue: stage BF16 through sh.sOut[BM][256] -> 100% coalesced uint4 global stores!
    const float outer128 = w2_scale2[e] * 128.0f;
    const int col0_lo = wid * 32 + g;
    const int col0_hi = col0_lo + 8;
    const int col1_lo = col0_lo + 16;
    const int col1_hi = col1_lo + 8;
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        int m0 = ms * 8 + 2 * t;
        int m1 = m0 + 1;
        sh.sOut[m0][col0_lo] = __float2bfloat16(c0[ms][0] * outer128);
        sh.sOut[m1][col0_lo] = __float2bfloat16(c0[ms][1] * outer128);
        sh.sOut[m0][col0_hi] = __float2bfloat16(c0[ms][2] * outer128);
        sh.sOut[m1][col0_hi] = __float2bfloat16(c0[ms][3] * outer128);
        sh.sOut[m0][col1_lo] = __float2bfloat16(c1[ms][0] * outer128);
        sh.sOut[m1][col1_lo] = __float2bfloat16(c1[ms][1] * outer128);
        sh.sOut[m0][col1_hi] = __float2bfloat16(c1[ms][2] * outer128);
        sh.sOut[m1][col1_hi] = __float2bfloat16(c1[ms][3] * outer128);
    }
    __syncthreads();

    const int total_u4 = row_cnt * 32; // 256 BF16s = 32 uint4s per row
    for (int idx = tid; idx < total_u4; idx += 256) {
        int m = idx >> 5;
        int c8 = (idx & 31) << 3;
        *reinterpret_cast<uint4*>(out_sorted + (size_t)(row_start + m) * N + nb_cta + c8) =
            *reinterpret_cast<const uint4*>(&sh.sOut[m][c8]);
    }
}

// ============================================================================
// 6. Fused BF16 Stacked MoE Decode for MTP Layer 0 (T <= 16, CUDA-graph safe)
// ============================================================================
__device__ __forceinline__ float dot_bf16x8(uint4 w, const float* __restrict__ sx) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&w);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    float s = fmaf(f0.x, sx[0], f0.y * sx[1]);
    s = fmaf(f1.x, sx[2], fmaf(f1.y, sx[3], s));
    s = fmaf(f2.x, sx[4], fmaf(f2.y, sx[5], s));
    s = fmaf(f3.x, sx[6], fmaf(f3.y, sx[7], s));
    return s;
}

__global__ void qwen4_bf16_w13_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ w_gu, // [256, 1024, 2048]
    __nv_bfloat16* __restrict__ mid_out,    // [total_slots, 512]
    int total_slots
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int INTER = Qwen4Config::MOE_INTER; // 512

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tok = slot >> 3;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int hlane = tid & 15;

    __shared__ float sX[K];
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
    uint4 xv = __ldg(x4 + tid); // 256 threads * 8 = 2048 exact!
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(xp[k]);
        sX[tid * 8 + k * 2 + 0] = f.x;
        sX[tid * 8 + k * 2 + 1] = f.y;
    }
    __syncthreads();

    int j = blockIdx.x * 16 + hw;
    if (j >= INTER) return;

    int e = topk_ids[slot];
    float rw = topk_weights[slot];
    size_t row_g = (size_t)e * (2 * INTER) + (size_t)j;
    size_t row_u = row_g + INTER;
    const uint4* wg = reinterpret_cast<const uint4*>(w_gu + row_g * K);
    const uint4* wu = reinterpret_cast<const uint4*>(w_gu + row_u * K);

    float sum_g = 0.0f, sum_u = 0.0f;
    #pragma unroll 4
    for (int it = 0; it < 16; ++it) {
        int c = hlane + it * 16;
        const float* sx = sX + c * 8;
        sum_g += dot_bf16x8(__ldg(wg + c), sx);
        sum_u += dot_bf16x8(__ldg(wu + c), sx);
    }
    sum_g = subwarp_sum16(sum_g);
    sum_u = subwarp_sum16(sum_u);
    if (hlane == 0) {
        mid_out[(size_t)slot * INTER + j] = __float2bfloat16(silu_f(sum_g) * sum_u * rw);
    }
}

__global__ void qwen4_bf16_w2_decode_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ w_down, // [256, 2048, 512]
    float* __restrict__ partial_out,          // [total_slots, 2048]
    int total_slots
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int K = Qwen4Config::MOE_INTER;   // 512

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tid = threadIdx.x;
    int qw = tid >> 3;
    int qlane = tid & 7;

    __shared__ float sM[K];
    if (tid < 64) {
        uint4 mv = __ldg(reinterpret_cast<const uint4*>(mid + (size_t)slot * K) + tid);
        const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(mp[k]);
            sM[tid * 8 + k * 2 + 0] = f.x;
            sM[tid * 8 + k * 2 + 1] = f.y;
        }
    }
    __syncthreads();

    int row_local = blockIdx.x * 32 + qw;
    if (row_local >= N) return;

    int e = topk_ids[slot];
    const uint4* wp = reinterpret_cast<const uint4*>(w_down + ((size_t)e * N + row_local) * K);

    float sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int c = qlane + it * 8;
        sum += dot_bf16x8(__ldg(wp + c), sM + c * 8);
    }
    sum = subwarp_sum8(sum);
    if (qlane == 0) {
        partial_out[(size_t)slot * N + row_local] = sum;
    }
}

// ============================================================================
// 8. GPU BF16 -> NVFP4 (block16 E2M1 + FP8 E4M3 scale + FP32 scale2) Quantizer
//    For lossless draft-only MTP expert compression (1,048,576 BF16s per submatrix).
// ============================================================================
__global__ void qwen4_nvfp4_submat_scale2_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    float* __restrict__ dst_scale2,
    int num_submats
) {
    constexpr size_t SUB_ELEMS = 1048576ULL;
    constexpr size_t SUB_U4 = SUB_ELEMS / 8ULL; // 131072 uint4s
    int sm = blockIdx.x;
    if (sm >= num_submats) return;
    int tid = threadIdx.x;

    const uint4* ptr = reinterpret_cast<const uint4*>(src_bf16 + (size_t)sm * SUB_ELEMS);
    float mx = 0.0f;
    for (size_t i = tid; i < SUB_U4; i += 256) {
        uint4 v = __ldcg(ptr + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p[k]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    mx = warp_max(mx);
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_mx[tid] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
        if (tid == 0) {
            float s2 = v / (6.0f * 448.0f);
            dst_scale2[sm] = (s2 > 1e-12f) ? s2 : 1e-12f;
        }
    }
}

__device__ __forceinline__ uint8_t quantize_f32_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag = (uint8_t)((a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) +
                            (a >= 1.75f) + (a >= 2.50f) + (a >= 3.50f) + (a >= 5.00f));
    return sign | mag;
}

__global__ void qwen4_nvfp4_quantize_blocks16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const float* __restrict__ scale2,
    uint8_t* __restrict__ dst_u8,
    uint8_t* __restrict__ dst_scale,
    size_t total_blocks16
) {
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blocks16) return;

    const uint4* src4 = reinterpret_cast<const uint4*>(src_bf16 + blk * 16ULL);
    uint4 v0 = __ldcg(src4 + 0);
    uint4 v1 = __ldcg(src4 + 1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f0 = __bfloat1622float2(p0[k]);
        float2 f1 = __bfloat1622float2(p1[k]);
        vals[k * 2 + 0] = f0.x; vals[k * 2 + 1] = f0.y;
        vals[8 + k * 2 + 0] = f1.x; vals[8 + k * 2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }

    int sm = (int)(blk >> 16); // 65536 block16s per 1,048,576-elem submatrix!
    float s2 = scale2[sm];
    float s_raw = bmax / (6.0f * s2);
    __nv_fp8_e4m3 s_fp8 = __nv_fp8_e4m3(s_raw);
    uint8_t s_byte = s_fp8.__x;
    dst_scale[blk] = s_byte;

    float eff_scale = fp8_e4m3_to_f32(s_byte) * s2;
    float inv = (eff_scale > 1e-20f) ? (1.0f / eff_scale) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = quantize_f32_to_e2m1(vals[i * 2 + 0] * inv);
        uint8_t hi = quantize_f32_to_e2m1(vals[i * 2 + 1] * inv);
        packed[i] = (uint8_t)(lo | (hi << 4));
    }
    *reinterpret_cast<uint2*>(dst_u8 + blk * 8ULL) = *reinterpret_cast<const uint2*>(packed);
}

// ============================================================================
// 9. Native Blackwell (sm_120a / sm_121a) NVFP4 MoE Kernels (Phase 2 + PDL)
//    - Single-pass register-resident dynamic activation quantizers (K=2048 & K=512)
//    - Native m16n8k64 block-scaled FP4 MMA decode (T < 16) with bit-exact T=1 vs T=8 parity
//    - Native m16n8k64 grouped MoE prefill & batched verify (T >= 16, BM=8/16/32/64)
//    - Zero extra VRAM (reuses x_mma_buf / mid_mma_buf / out_sorted), 100% CUDA-graph safe
// ============================================================================

// Single-pass K=2048 BF16 -> NVFP4 E2M1 + UE4M3 (block-16) + per-row FP32 scale2.
// Grid: (T), Block: 128 (1 thread = 1 block-16 -> 128 * 16 = 2048 exact, 1 global read pass!).
__global__ void __launch_bounds__(128)
qwen4_moe_quantize_k2048_kernel(
    const __nv_bfloat16* __restrict__ x, // [T, 2048]
    uint8_t* __restrict__ act_u8,        // [T, 1024]
    uint8_t* __restrict__ act_sc,        // [T, 128] UE4M3
    float* __restrict__ act_s2,          // [T] FP32
    int T
) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x; // 0..127 (block-16 index)
    const int lane = tid & 31;
    const int wid = tid >> 5;

    pdl_wait();

    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)tok * Qwen4Config::HIDDEN_SIZE);
    const uint4 v0 = __ldg(x4 + tid * 2 + 0);
    const uint4 v1 = __ldg(x4 + tid * 2 + 1);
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

    float wm = warp_max(blk_amax);
    __shared__ float s_max[4];
    if (lane == 0) s_max[wid] = wm;
    __syncthreads();
    float row_amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));

    const bool nonzero = (row_amax > 1e-30f);
    const float row_s2 = nonzero ? (row_amax * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float inv_row_s2 = nonzero ? ((6.0f * 448.0f) / row_amax) : 0.0f;
    if (tid == 0) act_s2[tok] = row_s2;

    const uint8_t sc_u8 = f32_to_ue4m3_rn(blk_amax * (1.0f / 6.0f) * inv_row_s2);
    const float q_sc = fp8_e4m3_to_f32(sc_u8) * row_s2;
    const float inv_q_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;

    const uint32_t lo = pack_f32x8_to_e2m1x8_rne(
        a0.x * inv_q_sc, a0.y * inv_q_sc, a1.x * inv_q_sc, a1.y * inv_q_sc,
        a2.x * inv_q_sc, a2.y * inv_q_sc, a3.x * inv_q_sc, a3.y * inv_q_sc);
    const uint32_t hi = pack_f32x8_to_e2m1x8_rne(
        b0.x * inv_q_sc, b0.y * inv_q_sc, b1.x * inv_q_sc, b1.y * inv_q_sc,
        b2.x * inv_q_sc, b2.y * inv_q_sc, b3.x * inv_q_sc, b3.y * inv_q_sc);

    reinterpret_cast<uint2*>(act_u8 + (size_t)tok * (Qwen4Config::HIDDEN_SIZE / 2))[tid] = make_uint2(lo, hi);
    act_sc[(size_t)tok * (Qwen4Config::HIDDEN_SIZE / 16) + tid] = sc_u8;

    pdl_trigger_secondary();
}

// Single-pass 1-warp-per-row K=512 BF16 -> NVFP4 E2M1 + UE4M3 + per-row FP32 scale2.
// Grid: ((rows + 3) / 4), Block: 128 (4 warps/CTA, 0 SMEM, 0 __syncthreads, 1 global read pass!).
__global__ void __launch_bounds__(128)
qwen4_moe_quantize_k512_kernel(
    const __nv_bfloat16* __restrict__ src, // [rows, 512]
    uint8_t* __restrict__ dst_u8,          // [rows, 256]
    uint8_t* __restrict__ dst_sc,          // [rows, 32] UE4M3
    float* __restrict__ dst_s2,            // [rows] FP32
    int rows
) {
    const int row = (int)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31; // 0..31 -> 32 * 16 = 512 exact!

    pdl_wait();

    const uint4* x4 = reinterpret_cast<const uint4*>(src + (size_t)row * Qwen4Config::MOE_INTER);
    const uint4 v0 = __ldg(x4 + lane * 2 + 0);
    const uint4 v1 = __ldg(x4 + lane * 2 + 1);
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

    const float row_amax = warp_max(blk_amax);
    const bool nonzero = (row_amax > 1e-30f);
    const float row_s2 = nonzero ? (row_amax * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float inv_row_s2 = nonzero ? ((6.0f * 448.0f) / row_amax) : 0.0f;
    if (lane == 0) dst_s2[row] = row_s2;

    const uint8_t sc_u8 = f32_to_ue4m3_rn(blk_amax * (1.0f / 6.0f) * inv_row_s2);
    const float q_sc = fp8_e4m3_to_f32(sc_u8) * row_s2;
    const float inv_q_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;

    const uint32_t lo = pack_f32x8_to_e2m1x8_rne(
        a0.x * inv_q_sc, a0.y * inv_q_sc, a1.x * inv_q_sc, a1.y * inv_q_sc,
        a2.x * inv_q_sc, a2.y * inv_q_sc, a3.x * inv_q_sc, a3.y * inv_q_sc);
    const uint32_t hi = pack_f32x8_to_e2m1x8_rne(
        b0.x * inv_q_sc, b0.y * inv_q_sc, b1.x * inv_q_sc, b1.y * inv_q_sc,
        b2.x * inv_q_sc, b2.y * inv_q_sc, b3.x * inv_q_sc, b3.y * inv_q_sc);

    reinterpret_cast<uint2*>(dst_u8 + (size_t)row * (Qwen4Config::MOE_INTER / 2))[lane] = make_uint2(lo, hi);
    dst_sc[(size_t)row * (Qwen4Config::MOE_INTER / 16) + lane] = sc_u8;

    pdl_trigger_secondary();
}

// Native Blackwell sm_120a/sm_121a NVFP4 W13+SwiGLU Decode/Small-Verify Kernel (T < 16).
// Bit-for-bit identical K-reduction order for T=1 (IS_GROUPED=false) and T=8 (IS_GROUPED=true)!
template <bool IS_GROUPED, int WARPS_N>
__global__ void __launch_bounds__(WARPS_N * 4 * 32, IS_GROUPED ? 4 : 8)
qwen4_nvfp4_w13_sm120_decode_kernel(
    const uint8_t* __restrict__ act_u8,
    const uint8_t* __restrict__ act_sc,
    const float* __restrict__ act_s2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_scale2,
    __nv_bfloat16* __restrict__ mid_out,
    int total_slots
) {
#if AMPEREGEN_HAS_BLACKWELL_FP4
    constexpr int K = Qwen4Config::HIDDEN_SIZE;      // 2048
    constexpr int KT = K / 64;                       // 32
    constexpr int INTER = Qwen4Config::MOE_INTER;    // 512
    constexpr int NT_INTER = INTER / 16;             // 32
    constexpr int MAX_CNT = IS_GROUPED ? 4 : 1;
    constexpr int THREADS = WARPS_N * 4 * 32;        // 128 or 256
    constexpr int BN = WARPS_N * 16;                 // 16 or 32

    const int grp = blockIdx.y;
    if (grp >= total_slots) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid >> 2;
    const int wk = wid & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t w_policy = q4_l2_evict_first_policy();
    const uint64_t x_policy = q4_l2_evict_last_policy();

    pdl_wait();

    const int cnt = IS_GROUPED ? grp_count[grp] : 1;
    if (IS_GROUPED && cnt == 0) return;

    union SharedBuf {
        struct {
            uint32_t sX_u8[MAX_CNT][260]; // 256 uint32 + 4 pad -> 0 bank conflicts
            uint32_t sX_sc[MAX_CNT][36];  // 32 uint32 + 4 pad -> 0 bank conflicts
        } x;
        float sRed[WARPS_N][4][2][16][MAX_CNT];
    };
    __shared__ SharedBuf sh;
    __shared__ int s_slots[MAX_CNT];
    __shared__ float s_x_s2[MAX_CNT];

    if constexpr (IS_GROUPED) {
        if (tid < cnt) {
            const int sl = grp_slots[grp * 4 + tid];
            s_slots[tid] = sl;
            s_x_s2[tid] = act_s2[sl >> 3];
        }
        for (int c = 0; c < cnt; ++c) {
            const int tok = grp_slots[grp * 4 + c] >> 3;
            const uint32_t* xrow = reinterpret_cast<const uint32_t*>(act_u8 + (size_t)tok * (K >> 1));
            for (int i = tid; i < 256; i += THREADS) {
                sh.x.sX_u8[c][i] = q4_ld_x_persist_u32(xrow + i, x_policy);
            }
            if (tid < 32) {
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(act_sc + (size_t)tok * (K >> 4));
                sh.x.sX_sc[c][tid] = q4_ld_x_persist_u32(srow + tid, x_policy);
            }
        }
    } else {
        const int tok = grp >> 3;
        if (tid == 0) {
            s_slots[0] = grp;
            s_x_s2[0] = act_s2[tok];
        }
        const uint32_t* xrow = reinterpret_cast<const uint32_t*>(act_u8 + (size_t)tok * (K >> 1));
        for (int i = tid; i < 256; i += THREADS) {
            sh.x.sX_u8[0][i] = q4_ld_x_persist_u32(xrow + i, x_policy);
        }
        if (tid < 32) {
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(act_sc + (size_t)tok * (K >> 4));
            sh.x.sX_sc[0][tid] = q4_ld_x_persist_u32(srow + tid, x_policy);
        }
    }
    __syncthreads();

    const int e = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const int nb_cta = blockIdx.x * BN;
    const int nb = nb_cta + wn * 16;
    const size_t nt_g = (size_t)e * (2 * NT_INTER) + (size_t)(nb >> 4);
    const size_t nt_u = nt_g + NT_INTER;
    const size_t k_start = (size_t)wk * 8;

    const uint4* wg_base = reinterpret_cast<const uint4*>(w13_u8) + (nt_g * KT + k_start) * 32 + lane;
    const uint4* wu_base = reinterpret_cast<const uint4*>(w13_u8) + (nt_u * KT + k_start) * 32 + lane;
    const uint32_t* sg_base = reinterpret_cast<const uint32_t*>(w13_scale) + (nt_g * KT + k_start) * 16 + g * 2 + (t & 1);
    const uint32_t* su_base = reinterpret_cast<const uint32_t*>(w13_scale) + (nt_u * KT + k_start) * 16 + g * 2 + (t & 1);

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    const bool active_m = (g < cnt);

    uint4 wg = q4_ld_w_stream_u4(wg_base, w_policy);
    uint4 wu = q4_ld_w_stream_u4(wu_base, w_policy);
    uint32_t sfa_g = q4_ld_w_stream_u32(sg_base, w_policy);
    uint32_t sfa_u = q4_ld_w_stream_u32(su_base, w_policy);

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint4 wg_n, wu_n;
        uint32_t sfa_gn, sfa_un;
        if (step < 7) {
            wg_n = q4_ld_w_stream_u4(wg_base + (step + 1) * 32, w_policy);
            wu_n = q4_ld_w_stream_u4(wu_base + (step + 1) * 32, w_policy);
            sfa_gn = q4_ld_w_stream_u32(sg_base + (step + 1) * 16, w_policy);
            sfa_un = q4_ld_w_stream_u32(su_base + (step + 1) * 16, w_policy);
            if (step < 6) {
                if ((lane & 7) == 0) {
                    prefetch_l2(wg_base + (step + 2) * 32);
                    prefetch_l2(wu_base + (step + 2) * 32);
                }
                if (lane == 0) {
                    prefetch_l2(sg_base + (step + 2) * 16);
                    prefetch_l2(su_base + (step + 2) * 16);
                }
            }
        }

        const int k64 = wk * 8 + step;
        const uint32_t b0 = active_m ? sh.x.sX_u8[g][k64 * 8 + t] : 0u;
        const uint32_t b1 = active_m ? sh.x.sX_u8[g][k64 * 8 + 4 + t] : 0u;
        const uint32_t sfb = active_m ? sh.x.sX_sc[g][k64] : 0u;

        mma_nvfp4_m16n8k64_ue4m3(cg0, cg1, cg2, cg3, wg.x, wg.y, wg.z, wg.w, b0, b1, sfa_g, sfb);
        mma_nvfp4_m16n8k64_ue4m3(cu0, cu1, cu2, cu3, wu.x, wu.y, wu.z, wu.w, b0, b1, sfa_u, sfb);

        if (step < 7) {
            wg = wg_n; wu = wu_n; sfa_g = sfa_gn; sfa_u = sfa_un;
        }
    }

    __syncthreads();
    if constexpr (IS_GROUPED) {
        if (t < 2) {
            sh.sRed[wn][wk][0][g][2 * t]         = cg0;
            sh.sRed[wn][wk][0][g][2 * t + 1]     = cg1;
            sh.sRed[wn][wk][0][g + 8][2 * t]     = cg2;
            sh.sRed[wn][wk][0][g + 8][2 * t + 1] = cg3;
            sh.sRed[wn][wk][1][g][2 * t]         = cu0;
            sh.sRed[wn][wk][1][g][2 * t + 1]     = cu1;
            sh.sRed[wn][wk][1][g + 8][2 * t]     = cu2;
            sh.sRed[wn][wk][1][g + 8][2 * t + 1] = cu3;
        }
    } else {
        if (t == 0) {
            sh.sRed[wn][wk][0][g][0]     = cg0;
            sh.sRed[wn][wk][0][g + 8][0] = cg2;
            sh.sRed[wn][wk][1][g][0]     = cu0;
            sh.sRed[wn][wk][1][g + 8][0] = cu2;
        }
    }
    __syncthreads();

    if (tid < cnt * BN) {
        const int c = tid / BN;
        const int nr = tid - c * BN;
        const int w_n = nr >> 4;
        const int jr = nr & 15;
        const int j = nb_cta + nr;
        const float xs2 = s_x_s2[c];
        const float outer_g = w13_scale2[e * 2 + 0] * xs2;
        const float outer_u = w13_scale2[e * 2 + 1] * xs2;
        const float sv_g = (sh.sRed[w_n][0][0][jr][c] + sh.sRed[w_n][1][0][jr][c] +
                            sh.sRed[w_n][2][0][jr][c] + sh.sRed[w_n][3][0][jr][c]) * outer_g;
        const float sv_u = (sh.sRed[w_n][0][1][jr][c] + sh.sRed[w_n][1][1][jr][c] +
                            sh.sRed[w_n][2][1][jr][c] + sh.sRed[w_n][3][1][jr][c]) * outer_u;
        const int sl = s_slots[c];
        mid_out[(size_t)sl * INTER + j] = __float2bfloat16_rn(silu_f(sv_g) * sv_u * topk_weights[sl]);
    }
    pdl_trigger_secondary();
#else
    (void)act_u8; (void)act_sc; (void)act_s2; (void)topk_ids; (void)topk_weights;
    (void)grp_expert; (void)grp_count; (void)grp_slots;
    (void)w13_u8; (void)w13_scale; (void)w13_scale2; (void)mid_out; (void)total_slots;
#endif
}

// Native Blackwell sm_120a/sm_121a NVFP4 W2 Decode/Small-Verify Kernel (T < 16).
template <bool IS_GROUPED>
__global__ void __launch_bounds__(128, 8)
qwen4_nvfp4_w2_sm120_decode_kernel(
    const uint8_t* __restrict__ mid_u8,
    const uint8_t* __restrict__ mid_sc,
    const float* __restrict__ mid_s2,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    float* __restrict__ partial_out,
    int total_slots
) {
#if AMPEREGEN_HAS_BLACKWELL_FP4
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int NT_N = N / 16;                // 128
    constexpr int K = Qwen4Config::MOE_INTER;   // 512
    constexpr int KT = K / 64;                  // 8
    constexpr int MAX_CNT = IS_GROUPED ? 4 : 1;

    const int grp = blockIdx.y;
    if (grp >= total_slots) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t w_policy = q4_l2_evict_first_policy();
    const uint64_t x_policy = q4_l2_evict_last_policy();

    pdl_wait();

    const int cnt = IS_GROUPED ? grp_count[grp] : 1;
    if (IS_GROUPED && cnt == 0) return;

    __shared__ uint32_t sM_u8[MAX_CNT][68]; // 64 uint32 + 4 pad -> 0 bank conflicts
    __shared__ uint32_t sM_sc[MAX_CNT][12]; // 8 uint32 + 4 pad -> 0 bank conflicts
    __shared__ int s_slots[MAX_CNT];
    __shared__ float s_mid_s2[MAX_CNT];

    if constexpr (IS_GROUPED) {
        if (tid < cnt) {
            const int sl = grp_slots[grp * 4 + tid];
            s_slots[tid] = sl;
            s_mid_s2[tid] = mid_s2[sl];
        }
        for (int c = 0; c < cnt; ++c) {
            const int sl = grp_slots[grp * 4 + c];
            if (tid < 64) {
                const uint32_t* mrow = reinterpret_cast<const uint32_t*>(mid_u8 + (size_t)sl * (K >> 1));
                sM_u8[c][tid] = q4_ld_x_persist_u32(mrow + tid, x_policy);
            } else if (tid < 72) {
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(mid_sc + (size_t)sl * (K >> 4));
                sM_sc[c][tid - 64] = q4_ld_x_persist_u32(srow + (tid - 64), x_policy);
            }
        }
    } else {
        if (tid == 0) {
            s_slots[0] = grp;
            s_mid_s2[0] = mid_s2[grp];
        }
        if (tid < 64) {
            const uint32_t* mrow = reinterpret_cast<const uint32_t*>(mid_u8 + (size_t)grp * (K >> 1));
            sM_u8[0][tid] = q4_ld_x_persist_u32(mrow + tid, x_policy);
        } else if (tid < 72) {
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(mid_sc + (size_t)grp * (K >> 4));
            sM_sc[0][tid - 64] = q4_ld_x_persist_u32(srow + (tid - 64), x_policy);
        }
    }
    __syncthreads();

    const int e = IS_GROUPED ? grp_expert[grp] : topk_ids[grp];
    const int nb = blockIdx.x * 64 + wid * 16;
    const size_t nt = (size_t)e * NT_N + (size_t)(nb >> 4);

    const uint4* w_base = reinterpret_cast<const uint4*>(w2_u8) + nt * KT * 32 + lane;
    const uint32_t* s_base = reinterpret_cast<const uint32_t*>(w2_scale) + nt * KT * 16 + g * 2 + (t & 1);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const bool active_m = (g < cnt);

    uint4 w = q4_ld_w_stream_u4(w_base, w_policy);
    uint32_t sfa = q4_ld_w_stream_u32(s_base, w_policy);

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint4 w_n;
        uint32_t sfa_n;
        if (step < 7) {
            w_n = q4_ld_w_stream_u4(w_base + (step + 1) * 32, w_policy);
            sfa_n = q4_ld_w_stream_u32(s_base + (step + 1) * 16, w_policy);
            if (step < 6) {
                if ((lane & 7) == 0) prefetch_l2(w_base + (step + 2) * 32);
                if (lane == 0) prefetch_l2(s_base + (step + 2) * 16);
            }
        }

        const uint32_t b0 = active_m ? sM_u8[g][step * 8 + t] : 0u;
        const uint32_t b1 = active_m ? sM_u8[g][step * 8 + 4 + t] : 0u;
        const uint32_t sfb = active_m ? sM_sc[g][step] : 0u;
        mma_nvfp4_m16n8k64_ue4m3(c0, c1, c2, c3, w.x, w.y, w.z, w.w, b0, b1, sfa, sfb);

        if (step < 7) {
            w = w_n; sfa = sfa_n;
        }
    }

    const float w_s2 = w2_scale2[e];
    const int m0 = 2 * t;
    const int m1 = m0 + 1;
    if (m0 < cnt) {
        const int sl0 = s_slots[m0];
        const float outer0 = w_s2 * s_mid_s2[m0];
        partial_out[(size_t)sl0 * N + nb + g]     = c0 * outer0;
        partial_out[(size_t)sl0 * N + nb + g + 8] = c2 * outer0;
    }
    if constexpr (IS_GROUPED) {
        if (m1 < cnt) {
            const int sl1 = s_slots[m1];
            const float outer1 = w_s2 * s_mid_s2[m1];
            partial_out[(size_t)sl1 * N + nb + g]     = c1 * outer1;
            partial_out[(size_t)sl1 * N + nb + g + 8] = c3 * outer1;
        }
    }
    pdl_trigger_secondary();
#else
    (void)mid_u8; (void)mid_sc; (void)mid_s2; (void)topk_ids;
    (void)grp_expert; (void)grp_count; (void)grp_slots;
    (void)w2_u8; (void)w2_scale; (void)w2_scale2; (void)partial_out; (void)total_slots;
#endif
}

// Native Blackwell sm_120a/sm_121a Grouped MoE Prefill & Batched Verify: W13 + SwiGLU!
// Grid: (MOE_INTER / 128 = 4, max_tiles), Block: 256 (8 warps, 1 gate + 1 up N16 tile per warp).
// Outputs mid_bf16_out [T * 8, 512] BF16 (temporarily reusing out_sorted before W2!).
template <int BM>
__global__ void __launch_bounds__(256, BM <= 32 ? 2 : 1)
qwen4_moe_w13_swiglu_nvfp4_sm120_prefill_kernel(
    const uint8_t* __restrict__ x_u8,        // [T, 1024]
    const uint8_t* __restrict__ x_scale,     // [T, 128] UE4M3
    const float* __restrict__ x_scale2,      // [T] FP32
    const int4* __restrict__ d_tile_meta,    // [num_tiles] (e, row_start, row_cnt, 0)
    const int32_t* __restrict__ d_num_tiles, // [1]
    const int32_t* __restrict__ moe_tok_idx, // [T * 8]
    const float* __restrict__ moe_w_sorted,  // [T * 8]
    const uint8_t* __restrict__ w13_u8,      // m16n8k64 packed [256, 1024, 1024]
    const uint8_t* __restrict__ w13_scale,   // packed [256, 1024, 128]
    const float* __restrict__ w13_scale2,    // [256, 2]
    __nv_bfloat16* __restrict__ mid_bf16_out // [T * 8, 512] BF16
) {
#if AMPEREGEN_HAS_BLACKWELL_FP4
    constexpr int K = Qwen4Config::HIDDEN_SIZE;   // 2048
    constexpr int KT = K / 64;                    // 32
    constexpr int INTER = Qwen4Config::MOE_INTER; // 512
    constexpr int NT_INTER = INTER / 16;          // 32
    constexpr int M_SUBS = BM / 8;

    const int tile_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t w_policy = q4_l2_evict_first_policy();
    const uint64_t x_policy = q4_l2_evict_last_policy();

    pdl_wait();
    if (tile_id >= d_num_tiles[0]) return;

    const int4 meta = d_tile_meta[tile_id];
    const int e = meta.x;
    const int row_start = meta.y;
    const int row_cnt = meta.z;

    union SharedBuf {
        struct {
            uint32_t sX_u8[2][BM][9]; // stride 9 -> 0 bank conflicts!
            uint32_t sX_sc[2][BM];
        } stg;
        __nv_bfloat16 sMid[BM][128];  // 16 KB at BM=64
    };
    __shared__ SharedBuf sh;
    __shared__ int32_t s_tok[BM];
    __shared__ float s_w[BM];
    __shared__ float s_x_s2[BM];

    if (tid < BM) {
        const bool valid = (tid < row_cnt);
        const int tok = valid ? moe_tok_idx[row_start + tid] : 0;
        s_tok[tid] = tok;
        s_w[tid] = valid ? moe_w_sorted[row_start + tid] : 0.0f;
        s_x_s2[tid] = valid ? x_scale2[tok] : 0.0f;
    }
    __syncthreads();

    const int nb_cta = blockIdx.x * 128;
    const int nb = nb_cta + wid * 16;
    const size_t nt_g = (size_t)e * (2 * NT_INTER) + (size_t)(nb >> 4);
    const size_t nt_u = nt_g + NT_INTER;
    const uint4* wg_base = reinterpret_cast<const uint4*>(w13_u8) + nt_g * KT * 32 + lane;
    const uint4* wu_base = reinterpret_cast<const uint4*>(w13_u8) + nt_u * KT * 32 + lane;
    const uint32_t* sg_base = reinterpret_cast<const uint32_t*>(w13_scale) + nt_g * KT * 16 + g * 2 + (t & 1);
    const uint32_t* su_base = reinterpret_cast<const uint32_t*>(w13_scale) + nt_u * KT * 16 + g * 2 + (t & 1);

    float cg[M_SUBS][4], cu[M_SUBS][4];
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        cg[ms][0] = cg[ms][1] = cg[ms][2] = cg[ms][3] = 0.0f;
        cu[ms][0] = cu[ms][1] = cu[ms][2] = cu[ms][3] = 0.0f;
    }

    auto stage_x_sm120 = [&](int buf, int k64) {
        constexpr int TOTAL_U32 = BM * 8;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U32; idx += 256) {
            const int m = idx >> 3;
            const int w = idx & 7;
            if (m < row_cnt) {
                const int tok = s_tok[m];
                const uint32_t* xrow = reinterpret_cast<const uint32_t*>(
                    x_u8 + (size_t)tok * (K >> 1) + (size_t)k64 * 32);
                sh.stg.sX_u8[buf][m][w] = q4_ld_x_persist_u32(xrow + w, x_policy);
                if (w == 0) {
                    const uint32_t* srow = reinterpret_cast<const uint32_t*>(
                        x_scale + (size_t)tok * (K >> 4) + (size_t)k64 * 4);
                    sh.stg.sX_sc[buf][m] = q4_ld_x_persist_u32(srow, x_policy);
                }
            } else {
                sh.stg.sX_u8[buf][m][w] = 0u;
                if (w == 0) sh.stg.sX_sc[buf][m] = 0u;
            }
        }
    };

    stage_x_sm120(0, 0);
    uint4 wg = q4_ld_w_stream_u4(wg_base, w_policy);
    uint4 wu = q4_ld_w_stream_u4(wu_base, w_policy);
    uint32_t sfa_g = q4_ld_w_stream_u32(sg_base, w_policy);
    uint32_t sfa_u = q4_ld_w_stream_u32(su_base, w_policy);
    __syncthreads();

    auto run_loop = [&](auto active_subs_tag) {
        constexpr int ACT_SUBS = decltype(active_subs_tag)::value;
        #pragma unroll 1
        for (int k64 = 0; k64 < KT; ++k64) {
            const int cur = k64 & 1;
            uint4 wg_n, wu_n;
            uint32_t sfa_gn, sfa_un;
            if (k64 + 1 < KT) {
                stage_x_sm120(cur ^ 1, k64 + 1);
                wg_n = q4_ld_w_stream_u4(wg_base + (k64 + 1) * 32, w_policy);
                wu_n = q4_ld_w_stream_u4(wu_base + (k64 + 1) * 32, w_policy);
                sfa_gn = q4_ld_w_stream_u32(sg_base + (k64 + 1) * 16, w_policy);
                sfa_un = q4_ld_w_stream_u32(su_base + (k64 + 1) * 16, w_policy);
                if (k64 + 2 < KT) {
                    if ((lane & 7) == 0) {
                        prefetch_l2(wg_base + (k64 + 2) * 32);
                        prefetch_l2(wu_base + (k64 + 2) * 32);
                    }
                    if (lane == 0) {
                        prefetch_l2(sg_base + (k64 + 2) * 16);
                        prefetch_l2(su_base + (k64 + 2) * 16);
                    }
                }
            }

            #pragma unroll
            for (int ms = 0; ms < ACT_SUBS; ++ms) {
                const int m = ms * 8 + g;
                const uint32_t b0 = sh.stg.sX_u8[cur][m][t];
                const uint32_t b1 = sh.stg.sX_u8[cur][m][4 + t];
                const uint32_t sfb = sh.stg.sX_sc[cur][m];
                mma_nvfp4_m16n8k64_ue4m3(cg[ms][0], cg[ms][1], cg[ms][2], cg[ms][3],
                                         wg.x, wg.y, wg.z, wg.w, b0, b1, sfa_g, sfb);
                mma_nvfp4_m16n8k64_ue4m3(cu[ms][0], cu[ms][1], cu[ms][2], cu[ms][3],
                                         wu.x, wu.y, wu.z, wu.w, b0, b1, sfa_u, sfb);
            }

            if (k64 + 1 < KT) {
                wg = wg_n; wu = wu_n; sfa_g = sfa_gn; sfa_u = sfa_un;
                __syncthreads();
            }
        }
    };

    if constexpr (M_SUBS >= 2) {
        if (row_cnt <= BM / 2) {
            run_loop(std::integral_constant<int, M_SUBS / 2>{});
        } else {
            run_loop(std::integral_constant<int, M_SUBS>{});
        }
    } else {
        run_loop(std::integral_constant<int, M_SUBS>{});
    }
    __syncthreads();

    // Epilogue: in-register SwiGLU * w_sorted -> sh.sMid[BM][128] -> coalesced uint4 BF16 global stores!
    const float w_g_s2 = w13_scale2[e * 2 + 0];
    const float w_u_s2 = w13_scale2[e * 2 + 1];
    const int col_lo = wid * 16 + g;
    const int col_hi = col_lo + 8;
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        const int m0 = ms * 8 + 2 * t;
        const int m1 = m0 + 1;
        const float og0 = w_g_s2 * s_x_s2[m0];
        const float ou0 = w_u_s2 * s_x_s2[m0];
        const float og1 = w_g_s2 * s_x_s2[m1];
        const float ou1 = w_u_s2 * s_x_s2[m1];
        const float rw0 = s_w[m0];
        const float rw1 = s_w[m1];
        sh.sMid[m0][col_lo] = __float2bfloat16_rn(silu_f(cg[ms][0] * og0) * (cu[ms][0] * ou0) * rw0);
        sh.sMid[m1][col_lo] = __float2bfloat16_rn(silu_f(cg[ms][1] * og1) * (cu[ms][1] * ou1) * rw1);
        sh.sMid[m0][col_hi] = __float2bfloat16_rn(silu_f(cg[ms][2] * og0) * (cu[ms][2] * ou0) * rw0);
        sh.sMid[m1][col_hi] = __float2bfloat16_rn(silu_f(cg[ms][3] * og1) * (cu[ms][3] * ou1) * rw1);
    }
    __syncthreads();

    const int total_u4 = row_cnt * 16; // 128 BF16s = 16 uint4s per row
    for (int idx = tid; idx < total_u4; idx += 256) {
        const int m = idx >> 4;
        const int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(mid_bf16_out + (size_t)(row_start + m) * INTER + nb_cta + c8) =
            *reinterpret_cast<const uint4*>(&sh.sMid[m][c8]);
    }
    pdl_trigger_secondary();
#else
    (void)x_u8; (void)x_scale; (void)x_scale2; (void)d_tile_meta; (void)d_num_tiles;
    (void)moe_tok_idx; (void)moe_w_sorted; (void)w13_u8; (void)w13_scale; (void)w13_scale2;
    (void)mid_bf16_out;
#endif
}

// Native Blackwell sm_120a/sm_121a Grouped MoE Prefill & Batched Verify: W2!
// Grid: (HIDDEN_SIZE / 256 = 8, max_tiles), Block: 256 (8 warps x 2 N16 tiles/warp -> BN=256).
template <int BM>
__global__ void __launch_bounds__(256, BM <= 32 ? 2 : 1)
qwen4_moe_w2_nvfp4_sm120_prefill_kernel(
    const uint8_t* __restrict__ mid_u8,      // [T * 8, 256]
    const uint8_t* __restrict__ mid_scale,   // [T * 8, 32] UE4M3
    const float* __restrict__ mid_scale2,    // [T * 8] FP32
    const int4* __restrict__ d_tile_meta,    // [num_tiles] (e, row_start, row_cnt, 0)
    const int32_t* __restrict__ d_num_tiles, // [1]
    const uint8_t* __restrict__ w2_u8,       // m16n8k64 packed [256, 2048, 256]
    const uint8_t* __restrict__ w2_scale,    // packed [256, 2048, 32]
    const float* __restrict__ w2_scale2,     // [256]
    __nv_bfloat16* __restrict__ out_sorted   // [T * 8, 2048]
) {
#if AMPEREGEN_HAS_BLACKWELL_FP4
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int NT_N = N / 16;                // 128
    constexpr int K = Qwen4Config::MOE_INTER;   // 512
    constexpr int KT = K / 64;                  // 8
    constexpr int M_SUBS = BM / 8;

    const int tile_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t w_policy = q4_l2_evict_first_policy();
    const uint64_t x_policy = q4_l2_evict_last_policy();

    pdl_wait();
    if (tile_id >= d_num_tiles[0]) return;

    const int4 meta = d_tile_meta[tile_id];
    const int e = meta.x;
    const int row_start = meta.y;
    const int row_cnt = meta.z;

    union SharedBuf {
        struct {
            uint32_t sM_u8[2][BM][9]; // stride 9 -> 0 bank conflicts!
            uint32_t sM_sc[2][BM];
        } stg;
        __nv_bfloat16 sOut[BM][256];  // 32 KB at BM=64
    };
    __shared__ SharedBuf sh;
    __shared__ float s_mid_s2[BM];

    if (tid < BM) {
        s_mid_s2[tid] = (tid < row_cnt) ? mid_scale2[row_start + tid] : 0.0f;
    }

    const int nb_cta = blockIdx.x * 256;
    const int nb0 = nb_cta + wid * 32;
    const size_t nt0 = (size_t)e * NT_N + (size_t)(nb0 >> 4);
    const size_t nt1 = nt0 + 1;
    const uint4* w0_base = reinterpret_cast<const uint4*>(w2_u8) + nt0 * KT * 32 + lane;
    const uint4* w1_base = reinterpret_cast<const uint4*>(w2_u8) + nt1 * KT * 32 + lane;
    const uint32_t* s0_base = reinterpret_cast<const uint32_t*>(w2_scale) + nt0 * KT * 16 + g * 2 + (t & 1);
    const uint32_t* s1_base = reinterpret_cast<const uint32_t*>(w2_scale) + nt1 * KT * 16 + g * 2 + (t & 1);

    float c0[M_SUBS][4], c1[M_SUBS][4];
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        c0[ms][0] = c0[ms][1] = c0[ms][2] = c0[ms][3] = 0.0f;
        c1[ms][0] = c1[ms][1] = c1[ms][2] = c1[ms][3] = 0.0f;
    }

    auto stage_m_sm120 = [&](int buf, int k64) {
        constexpr int TOTAL_U32 = BM * 8;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U32; idx += 256) {
            const int m = idx >> 3;
            const int w = idx & 7;
            if (m < row_cnt) {
                const size_t row = (size_t)(row_start + m);
                const uint32_t* mrow = reinterpret_cast<const uint32_t*>(
                    mid_u8 + row * (K >> 1) + (size_t)k64 * 32);
                sh.stg.sM_u8[buf][m][w] = q4_ld_x_persist_u32(mrow + w, x_policy);
                if (w == 0) {
                    const uint32_t* srow = reinterpret_cast<const uint32_t*>(
                        mid_scale + row * (K >> 4) + (size_t)k64 * 4);
                    sh.stg.sM_sc[buf][m] = q4_ld_x_persist_u32(srow, x_policy);
                }
            } else {
                sh.stg.sM_u8[buf][m][w] = 0u;
                if (w == 0) sh.stg.sM_sc[buf][m] = 0u;
            }
        }
    };

    stage_m_sm120(0, 0);
    uint4 w0 = q4_ld_w_stream_u4(w0_base, w_policy);
    uint4 w1 = q4_ld_w_stream_u4(w1_base, w_policy);
    uint32_t sfa0 = q4_ld_w_stream_u32(s0_base, w_policy);
    uint32_t sfa1 = q4_ld_w_stream_u32(s1_base, w_policy);
    __syncthreads();

    auto run_loop = [&](auto active_subs_tag) {
        constexpr int ACT_SUBS = decltype(active_subs_tag)::value;
        #pragma unroll 1
        for (int k64 = 0; k64 < KT; ++k64) {
            const int cur = k64 & 1;
            uint4 w0_n, w1_n;
            uint32_t sfa0_n, sfa1_n;
            if (k64 + 1 < KT) {
                stage_m_sm120(cur ^ 1, k64 + 1);
                w0_n = q4_ld_w_stream_u4(w0_base + (k64 + 1) * 32, w_policy);
                w1_n = q4_ld_w_stream_u4(w1_base + (k64 + 1) * 32, w_policy);
                sfa0_n = q4_ld_w_stream_u32(s0_base + (k64 + 1) * 16, w_policy);
                sfa1_n = q4_ld_w_stream_u32(s1_base + (k64 + 1) * 16, w_policy);
                if constexpr (BM <= 32) {
                    if (k64 + 2 < KT) {
                        if ((lane & 7) == 0) {
                            prefetch_l2(w0_base + (k64 + 2) * 32);
                            prefetch_l2(w1_base + (k64 + 2) * 32);
                        }
                        if (lane == 0) {
                            prefetch_l2(s0_base + (k64 + 2) * 16);
                            prefetch_l2(s1_base + (k64 + 2) * 16);
                        }
                    }
                }
            }

            #pragma unroll
            for (int ms = 0; ms < ACT_SUBS; ++ms) {
                const int m = ms * 8 + g;
                const uint32_t b0 = sh.stg.sM_u8[cur][m][t];
                const uint32_t b1 = sh.stg.sM_u8[cur][m][4 + t];
                const uint32_t sfb = sh.stg.sM_sc[cur][m];
                mma_nvfp4_m16n8k64_ue4m3(c0[ms][0], c0[ms][1], c0[ms][2], c0[ms][3],
                                         w0.x, w0.y, w0.z, w0.w, b0, b1, sfa0, sfb);
                mma_nvfp4_m16n8k64_ue4m3(c1[ms][0], c1[ms][1], c1[ms][2], c1[ms][3],
                                         w1.x, w1.y, w1.z, w1.w, b0, b1, sfa1, sfb);
            }

            if (k64 + 1 < KT) {
                w0 = w0_n; w1 = w1_n; sfa0 = sfa0_n; sfa1 = sfa1_n;
                __syncthreads();
            }
        }
    };

    if constexpr (M_SUBS >= 2) {
        if (row_cnt <= BM / 2) {
            run_loop(std::integral_constant<int, M_SUBS / 2>{});
        } else {
            run_loop(std::integral_constant<int, M_SUBS>{});
        }
    } else {
        run_loop(std::integral_constant<int, M_SUBS>{});
    }
    __syncthreads();

    // Epilogue: stage BF16 through sh.sOut[BM][256] -> coalesced uint4 global stores!
    const float w_s2 = w2_scale2[e];
    const int col0_lo = wid * 32 + g;
    const int col0_hi = col0_lo + 8;
    const int col1_lo = col0_lo + 16;
    const int col1_hi = col1_lo + 8;
    #pragma unroll
    for (int ms = 0; ms < M_SUBS; ++ms) {
        const int m0 = ms * 8 + 2 * t;
        const int m1 = m0 + 1;
        const float outer0 = w_s2 * s_mid_s2[m0];
        const float outer1 = w_s2 * s_mid_s2[m1];
        sh.sOut[m0][col0_lo] = __float2bfloat16_rn(c0[ms][0] * outer0);
        sh.sOut[m1][col0_lo] = __float2bfloat16_rn(c0[ms][1] * outer1);
        sh.sOut[m0][col0_hi] = __float2bfloat16_rn(c0[ms][2] * outer0);
        sh.sOut[m1][col0_hi] = __float2bfloat16_rn(c0[ms][3] * outer1);
        sh.sOut[m0][col1_lo] = __float2bfloat16_rn(c1[ms][0] * outer0);
        sh.sOut[m1][col1_lo] = __float2bfloat16_rn(c1[ms][1] * outer1);
        sh.sOut[m0][col1_hi] = __float2bfloat16_rn(c1[ms][2] * outer0);
        sh.sOut[m1][col1_hi] = __float2bfloat16_rn(c1[ms][3] * outer1);
    }
    __syncthreads();

    const int total_u4 = row_cnt * 32; // 256 BF16s = 32 uint4s per row
    for (int idx = tid; idx < total_u4; idx += 256) {
        const int m = idx >> 5;
        const int c8 = (idx & 31) << 3;
        *reinterpret_cast<uint4*>(out_sorted + (size_t)(row_start + m) * N + nb_cta + c8) =
            *reinterpret_cast<const uint4*>(&sh.sOut[m][c8]);
    }
    pdl_trigger_secondary();
#else
    (void)mid_u8; (void)mid_scale; (void)mid_scale2; (void)d_tile_meta; (void)d_num_tiles;
    (void)w2_u8; (void)w2_scale; (void)w2_scale2; (void)out_sorted;
#endif
}

} // namespace

void qwen4_moe_route_topk8_launch(
    const __nv_bfloat16* logits,
    int32_t* topk_ids,
    float* topk_weights,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_moe_route_topk8_kernel<<<T, 32, 0, stream>>>(logits, topk_ids, topk_weights, T);
}

void qwen4_moe_route_topk8_and_group_launch(
    const __nv_bfloat16* logits,
    int32_t* topk_ids,
    float* topk_weights,
    int32_t* grp_scratch,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if (T <= 8) {
        int total_slots = T * Qwen4Config::TOP_K;
        int32_t* grp_expert = (T >= 2 && grp_scratch) ? grp_scratch : nullptr;
        int32_t* grp_count  = (T >= 2 && grp_scratch) ? (grp_scratch + total_slots) : nullptr;
        int32_t* grp_slots  = (T >= 2 && grp_scratch) ? (grp_scratch + 2 * total_slots) : nullptr;
        qwen4_moe_route_topk8_and_group_kernel<<<1, 256, 0, stream>>>(
            logits, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, T);
    } else {
        qwen4_moe_route_topk8_kernel<<<T, 32, 0, stream>>>(logits, topk_ids, topk_weights, T);
        int total_slots = T * Qwen4Config::TOP_K;
        if (T >= 2 && total_slots <= 1024 && grp_scratch != nullptr) {
            int32_t* grp_expert = grp_scratch;
            int32_t* grp_count  = grp_scratch + total_slots;
            int32_t* grp_slots  = grp_scratch + 2 * total_slots;
            qwen4_moe_group_experts_kernel<<<1, 256, 0, stream>>>(
                topk_ids, grp_expert, grp_count, grp_slots, total_slots);
        }
    }
}

void qwen4_moe_route_sh_fused_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_route_sh,
    __nv_bfloat16* router_logits,
    __nv_bfloat16* sh_gate_up,
    __nv_bfloat16* sh_gate_logit,
    int32_t* topk_ids,
    float* topk_weights,
    int32_t* grp_scratch,
    int32_t* router_cnt,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || T > 8) return;
    constexpr int N_TOTAL = Qwen4Config::NUM_EXPERTS + 2 * Qwen4Config::SHARED_INTER + 1; // 1281
    constexpr int GRID_TC = (N_TOTAL + 15) / 16; // 81 CTAs x 256 threads (WARPS_K=8 TC + zero-spin TopK8+Group!)
    int total_slots = T * Qwen4Config::TOP_K;
    int32_t* grp_expert = (T >= 2 && grp_scratch) ? grp_scratch : nullptr;
    int32_t* grp_count  = (T >= 2 && grp_scratch) ? (grp_scratch + total_slots) : nullptr;
    int32_t* grp_slots  = (T >= 2 && grp_scratch) ? (grp_scratch + 2 * total_slots) : nullptr;
    switch (T) {
        case 1: qwen4_moe_route_sh_tc_fused_kernel<1><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 2: qwen4_moe_route_sh_tc_fused_kernel<2><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 3: qwen4_moe_route_sh_tc_fused_kernel<3><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 4: qwen4_moe_route_sh_tc_fused_kernel<4><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 5: qwen4_moe_route_sh_tc_fused_kernel<5><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 6: qwen4_moe_route_sh_tc_fused_kernel<6><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 7: qwen4_moe_route_sh_tc_fused_kernel<7><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
        case 8: qwen4_moe_route_sh_tc_fused_kernel<8><<<GRID_TC, 256, 0, stream>>>(x, w_route_sh, router_logits, sh_gate_up, sh_gate_logit, topk_ids, topk_weights, grp_expert, grp_count, grp_slots, router_cnt); break;
    }
}

void qwen4_moe_sh_down_sum8_tc_launch(
    const __nv_bfloat16* sh_gate_up,
    const __nv_bfloat16* w_sh_down,
    const __nv_bfloat16* sh_gate_logit,
    const float* moe_partial_f32,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || T > 8) return;
    constexpr int N_BLOCKS = Qwen4Config::HIDDEN_SIZE / 16; // 128 CTAs x 128 threads
    launch_kernel_pdl(qwen4_moe_sh_down_sum8_tc_kernel, dim3(N_BLOCKS), dim3(128), 0, stream,
        sh_gate_up, w_sh_down, sh_gate_logit, moe_partial_f32, out, T);
}

void qwen4_moe_add_shared_gated_launch(
    __nv_bfloat16* out,
    const __nv_bfloat16* sh_down_out,
    const __nv_bfloat16* sh_gate_logit,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_moe_add_shared_gated_kernel<<<T, 256, 0, stream>>>(out, sh_down_out, sh_gate_logit, T);
}

void qwen4_moe_ensure_scratch() {
    std::lock_guard<std::mutex> lk(g_q4_bw_scratch_mu);
    ensure_q4_bw_scratch_unlocked();
}

void qwen4_moe_nvfp4_decode_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale,
    const float* w13_scale2,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale,
    const float* w2_scale2,
    __nv_bfloat16* mid_buf,
    float* partial_out_buf,
    int32_t* grp_scratch,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    bool already_grouped,
    bool all_normal_scales,
    bool m16n8k64_layout
) {
    if (T <= 0) return;
    int total_slots = T * Qwen4Config::TOP_K;
    dim3 g2(Qwen4Config::HIDDEN_SIZE / 64, total_slots);   // 32 x total_slots (BN=64, WARPS_N=4, 128 threads)

    if (m16n8k64_layout) {
        if (!blackwell_fp4_compiled_for_device()) {
            throw std::runtime_error(
                "qwen4_moe_nvfp4_decode_launch(m16n8k64_layout=true): binary was not compiled with sm_120a/sm_121a for active GPU");
        }
        if (T > Q4_BW_MAX_DECODE_T || !ensure_q4_bw_decode_scratch(stream)) {
            throw std::runtime_error(
                "qwen4_moe_nvfp4_decode_launch(m16n8k64_layout=true): T > 16 or Blackwell scratch not pre-allocated before graph capture");
        }
        launch_kernel_pdl(qwen4_moe_quantize_k2048_kernel, dim3(T), dim3(128), 0, stream,
                          x, g_q4_bw_act_u8, g_q4_bw_act_sc, g_q4_bw_act_s2, T);
        if (T >= 2 && total_slots <= 1024 && grp_scratch != nullptr) {
            int32_t* grp_expert = grp_scratch;
            int32_t* grp_count  = grp_scratch + total_slots;
            int32_t* grp_slots  = grp_scratch + 2 * total_slots;
            if (!already_grouped) {
                qwen4_moe_group_experts_kernel<<<1, 256, 0, stream>>>(
                    topk_ids, grp_expert, grp_count, grp_slots, total_slots);
            }
            dim3 g13(Qwen4Config::MOE_INTER / 32, total_slots);
            launch_kernel_pdl(qwen4_nvfp4_w13_sm120_decode_kernel<true, 2>, g13, dim3(256), 0, stream,
                              g_q4_bw_act_u8, g_q4_bw_act_sc, g_q4_bw_act_s2,
                              topk_ids, topk_weights,
                              static_cast<const int32_t*>(grp_expert),
                              static_cast<const int32_t*>(grp_count),
                              static_cast<const int32_t*>(grp_slots),
                              w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
            launch_kernel_pdl(qwen4_moe_quantize_k512_kernel, dim3((total_slots + 3) / 4), dim3(128), 0, stream,
                              static_cast<const __nv_bfloat16*>(mid_buf),
                              g_q4_bw_mid_u8, g_q4_bw_mid_sc, g_q4_bw_mid_s2, total_slots);
            launch_kernel_pdl(qwen4_nvfp4_w2_sm120_decode_kernel<true>, g2, dim3(128), 0, stream,
                              g_q4_bw_mid_u8, g_q4_bw_mid_sc, g_q4_bw_mid_s2,
                              topk_ids,
                              static_cast<const int32_t*>(grp_expert),
                              static_cast<const int32_t*>(grp_count),
                              static_cast<const int32_t*>(grp_slots),
                              w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
        } else {
            dim3 g13(Qwen4Config::MOE_INTER / 16, total_slots);
            launch_kernel_pdl(qwen4_nvfp4_w13_sm120_decode_kernel<false, 1>, g13, dim3(128), 0, stream,
                              g_q4_bw_act_u8, g_q4_bw_act_sc, g_q4_bw_act_s2,
                              topk_ids, topk_weights,
                              static_cast<const int32_t*>(nullptr),
                              static_cast<const int32_t*>(nullptr),
                              static_cast<const int32_t*>(nullptr),
                              w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
            launch_kernel_pdl(qwen4_moe_quantize_k512_kernel, dim3((total_slots + 3) / 4), dim3(128), 0, stream,
                              static_cast<const __nv_bfloat16*>(mid_buf),
                              g_q4_bw_mid_u8, g_q4_bw_mid_sc, g_q4_bw_mid_s2, total_slots);
            launch_kernel_pdl(qwen4_nvfp4_w2_sm120_decode_kernel<false>, g2, dim3(128), 0, stream,
                              g_q4_bw_mid_u8, g_q4_bw_mid_sc, g_q4_bw_mid_s2,
                              topk_ids,
                              static_cast<const int32_t*>(nullptr),
                              static_cast<const int32_t*>(nullptr),
                              static_cast<const int32_t*>(nullptr),
                              w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
        }
        if (out != nullptr) {
            dim3 gs((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
            launch_kernel_pdl(qwen4_moe_sum8_kernel, gs, dim3(256), 0, stream,
                              static_cast<const float*>(partial_out_buf), out, T);
        }
        return;
    }

    if (T >= 2 && total_slots <= 1024 && grp_scratch != nullptr) {
        int32_t* grp_expert = grp_scratch;
        int32_t* grp_count  = grp_scratch + total_slots;
        int32_t* grp_slots  = grp_scratch + 2 * total_slots;
        if (!already_grouped) {
            qwen4_moe_group_experts_kernel<<<1, 256, 0, stream>>>(
                topk_ids, grp_expert, grp_count, grp_slots, total_slots);
        }
        dim3 g13(Qwen4Config::MOE_INTER / 32, total_slots); // 16 x total_slots (BN=32, WARPS_N=2 x WARPS_K=4, 256 threads)
        if (all_normal_scales) {
            qwen4_nvfp4_w13_tc_kernel<true, 2, true><<<g13, 256, 0, stream>>>(
                x, topk_ids, topk_weights, grp_expert, grp_count, grp_slots,
                w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
            qwen4_nvfp4_w2_tc_kernel<true, true><<<g2, 128, 0, stream>>>(
                mid_buf, topk_ids, grp_expert, grp_count, grp_slots,
                w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
        } else {
            qwen4_nvfp4_w13_tc_kernel<true, 2, false><<<g13, 256, 0, stream>>>(
                x, topk_ids, topk_weights, grp_expert, grp_count, grp_slots,
                w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
            qwen4_nvfp4_w2_tc_kernel<true, false><<<g2, 128, 0, stream>>>(
                mid_buf, topk_ids, grp_expert, grp_count, grp_slots,
                w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
        }
    } else {
        dim3 g13(Qwen4Config::MOE_INTER / 16, total_slots); // 32 x total_slots (BN=16, WARPS_N=1 x WARPS_K=4, 128 threads)
        if (all_normal_scales) {
            qwen4_nvfp4_w13_tc_kernel<false, 1, true><<<g13, 128, 0, stream>>>(
                x, topk_ids, topk_weights, nullptr, nullptr, nullptr,
                w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
            qwen4_nvfp4_w2_tc_kernel<false, true><<<g2, 128, 0, stream>>>(
                mid_buf, topk_ids, nullptr, nullptr, nullptr,
                w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
        } else {
            qwen4_nvfp4_w13_tc_kernel<false, 1, false><<<g13, 128, 0, stream>>>(
                x, topk_ids, topk_weights, nullptr, nullptr, nullptr,
                w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
            qwen4_nvfp4_w2_tc_kernel<false, false><<<g2, 128, 0, stream>>>(
                mid_buf, topk_ids, nullptr, nullptr, nullptr,
                w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
        }
    }
    if (out != nullptr) {
        dim3 gs((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
        launch_kernel_pdl(qwen4_moe_sum8_kernel, gs, dim3(256), 0, stream,
                          static_cast<const float*>(partial_out_buf), out, T);
    }
}

void qwen4_pack_nvfp4_u8_mma_launch(
    const uint8_t* src_u8,
    uint8_t* dst_u8,
    int N,
    int K,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return;
    size_t total_tiles = (size_t)(N >> 4) * (K >> 6);
    int blocks = (int)((total_tiles + 3) / 4);
    qwen4_pack_nvfp4_u8_mma_kernel<<<blocks, 128, 0, stream>>>(src_u8, dst_u8, N, K);
}

void qwen4_pack_nvfp4_scale_mma_launch(
    const uint8_t* src_scale,
    uint8_t* dst_scale,
    int N,
    int K,
    cudaStream_t stream,
    int32_t* d_has_non_normal
) {
    if (N <= 0 || K <= 0) return;
    size_t total = (size_t)(N >> 4) * (K >> 6) * 8;
    int blocks = (int)((total + 255) / 256);
    qwen4_pack_nvfp4_scale_mma_kernel<<<blocks, 256, 0, stream>>>(src_scale, dst_scale, N, K, d_has_non_normal);
}

void qwen4_dequant_nvfp4_matrix_launch(
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    float scale2,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t total_tiles = (size_t)(N >> 4) * (K >> 6);
    int blocks = (int)((total_tiles + 3) / 4);
    qwen4_dequant_nvfp4_matrix_kernel<<<blocks, 128, 0, stream>>>(w_u8, w_scale, scale2, out_bf16, N, K);
}

void qwen4_moe_gather_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* token_idx,
    __nv_bfloat16* dst,
    int total_rows,
    int D,
    cudaStream_t stream
) {
    if (total_rows <= 0) return;
    dim3 grid(1, total_rows);
    qwen4_moe_gather_rows_kernel<<<grid, 256, 0, stream>>>(src, token_idx, dst, total_rows, D);
}

void qwen4_moe_swiglu_weighted_launch(
    const __nv_bfloat16* gate_up,
    const float* weights,
    __nv_bfloat16* out,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    dim3 grid((Qwen4Config::MOE_INTER + 255) / 256, rows);
    qwen4_moe_swiglu_weighted_kernel<<<grid, 256, 0, stream>>>(gate_up, weights, out, rows);
}

template <int BM_T>
static void dispatch_moe_nvfp4_prefill_bm(
    const uint2* x_mma,
    const int4* d_tile_meta,
    const int32_t* d_num_tiles,
    const int32_t* moe_tok_idx,
    const float* moe_w_sorted,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale,
    const float* w13_scale2,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale,
    const float* w2_scale2,
    uint2* mid_mma_buf,
    __nv_bfloat16* out_sorted,
    int max_tiles,
    bool all_normal_scales,
    cudaStream_t stream
) {
    dim3 g13(Qwen4Config::MOE_INTER / 128, max_tiles);   // 4 x max_tiles (BN_half=128, 256 threads)
    dim3 g2(Qwen4Config::HIDDEN_SIZE / 256, max_tiles);  // 8 x max_tiles (BN=256, 256 threads)
    if (all_normal_scales) {
        qwen4_moe_w13_swiglu_nvfp4_prefill_kernel<BM_T, true><<<g13, 256, 0, stream>>>(
            x_mma, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
            w13_u8, w13_scale, w13_scale2, mid_mma_buf);
        qwen4_moe_w2_nvfp4_prefill_kernel<BM_T, true><<<g2, 256, 0, stream>>>(
            mid_mma_buf, d_tile_meta, d_num_tiles,
            w2_u8, w2_scale, w2_scale2, out_sorted);
    } else {
        qwen4_moe_w13_swiglu_nvfp4_prefill_kernel<BM_T, false><<<g13, 256, 0, stream>>>(
            x_mma, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
            w13_u8, w13_scale, w13_scale2, mid_mma_buf);
        qwen4_moe_w2_nvfp4_prefill_kernel<BM_T, false><<<g2, 256, 0, stream>>>(
            mid_mma_buf, d_tile_meta, d_num_tiles,
            w2_u8, w2_scale, w2_scale2, out_sorted);
    }
}

template <int BM_T>
static void dispatch_moe_nvfp4_sm120_prefill_bm(
    const uint8_t* x_u8,
    const uint8_t* x_scale,
    const float* x_scale2,
    const int4* d_tile_meta,
    const int32_t* d_num_tiles,
    const int32_t* moe_tok_idx,
    const float* moe_w_sorted,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale,
    const float* w13_scale2,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale,
    const float* w2_scale2,
    uint8_t* mid_u8,
    uint8_t* mid_scale,
    float* mid_scale2,
    __nv_bfloat16* out_sorted,
    int total_pairs,
    int max_tiles,
    cudaStream_t stream
) {
    dim3 g13(Qwen4Config::MOE_INTER / 128, max_tiles);   // 4 x max_tiles (BN_half=128, 256 threads)
    dim3 g2(Qwen4Config::HIDDEN_SIZE / 256, max_tiles);  // 8 x max_tiles (BN=256, 256 threads)
    // W13+SwiGLU stages [total_pairs, 512] BF16 into out_sorted (4x smaller than out_sorted's [total_pairs, 2048])
    launch_kernel_pdl(qwen4_moe_w13_swiglu_nvfp4_sm120_prefill_kernel<BM_T>, g13, dim3(256), 0, stream,
                      x_u8, x_scale, x_scale2, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
                      w13_u8, w13_scale, w13_scale2, out_sorted);
    // Single-pass 1-warp-per-row K=512 quantizer writes (mid_u8, mid_scale, mid_scale2) into mid_mma_buf
    launch_kernel_pdl(qwen4_moe_quantize_k512_kernel, dim3((total_pairs + 3) / 4), dim3(128), 0, stream,
                      static_cast<const __nv_bfloat16*>(out_sorted), mid_u8, mid_scale, mid_scale2, total_pairs);
    // W2 reads (mid_u8, mid_scale, mid_scale2) and writes final [total_pairs, 2048] BF16 into out_sorted
    launch_kernel_pdl(qwen4_moe_w2_nvfp4_sm120_prefill_kernel<BM_T>, g2, dim3(256), 0, stream,
                      static_cast<const uint8_t*>(mid_u8),
                      static_cast<const uint8_t*>(mid_scale),
                      static_cast<const float*>(mid_scale2),
                      d_tile_meta, d_num_tiles,
                      w2_u8, w2_scale, w2_scale2, out_sorted);
}

void qwen4_moe_nvfp4_prefill_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale,
    const float* w13_scale2,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale,
    const float* w2_scale2,
    int32_t* d_cur,
    int4* d_tile_meta,
    int32_t* d_num_tiles,
    int32_t* moe_tok_idx,
    int32_t* moe_src2dst,
    float* moe_w_sorted,
    uint2* x_mma_buf,
    uint2* mid_mma_buf,
    __nv_bfloat16* out_sorted,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    bool all_normal_scales,
    const __nv_bfloat16* sh_down,
    const __nv_bfloat16* w_sh_gate,
    bool m16n8k64_layout
) {
    if (T <= 0) return;
    const int total_pairs = T * Qwen4Config::TOP_K;
    const int BM = (T <= 128) ? 8 : ((T <= 256) ? 16 : ((T <= 1024) ? 32 : 64));
    const int max_tiles = min(total_pairs, total_pairs / BM + Qwen4Config::NUM_EXPERTS);

    if (m16n8k64_layout) {
        if (!blackwell_fp4_compiled_for_device()) {
            throw std::runtime_error(
                "qwen4_moe_nvfp4_prefill_launch(m16n8k64_layout=true): binary was not compiled with sm_120a/sm_121a for active GPU");
        }
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        // Sub-partition x_mma_buf (T * 4096 B) into (x_u8, x_scale, x_scale2) = ~1156 * T B (zero extra VRAM!)
        uint8_t* x_base = reinterpret_cast<uint8_t*>(x_mma_buf);
        const size_t x_u8_bytes = align256((size_t)T * (Qwen4Config::HIDDEN_SIZE / 2));
        const size_t x_sc_bytes = align256((size_t)T * (Qwen4Config::HIDDEN_SIZE / 16));
        uint8_t* x_u8    = x_base;
        uint8_t* x_scale = x_base + x_u8_bytes;
        float*   x_s2    = reinterpret_cast<float*>(x_base + x_u8_bytes + x_sc_bytes);

        // Sub-partition mid_mma_buf (total_pairs * 1024 B) into (mid_u8, mid_scale, mid_scale2) = ~292 * total_pairs B
        uint8_t* mid_base = reinterpret_cast<uint8_t*>(mid_mma_buf);
        const size_t m_u8_bytes = align256((size_t)total_pairs * (Qwen4Config::MOE_INTER / 2));
        const size_t m_sc_bytes = align256((size_t)total_pairs * (Qwen4Config::MOE_INTER / 16));
        uint8_t* mid_u8    = mid_base;
        uint8_t* mid_scale = mid_base + m_u8_bytes;
        float*   mid_s2    = reinterpret_cast<float*>(mid_base + m_u8_bytes + m_sc_bytes);

        launch_kernel_pdl(qwen4_moe_quantize_k2048_kernel, dim3(T), dim3(128), 0, stream,
                          x, x_u8, x_scale, x_s2, T);
        qwen4_moe_prefill_hist_and_tiles_kernel<<<1, 256, 0, stream>>>(
            topk_ids, d_cur, d_tile_meta, d_num_tiles, total_pairs, BM);
        qwen4_moe_prefill_scatter_idx_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
            topk_ids, topk_weights, d_cur, moe_tok_idx, moe_src2dst, moe_w_sorted, total_pairs);

        if (BM == 8) {
            dispatch_moe_nvfp4_sm120_prefill_bm<8>(
                x_u8, x_scale, x_s2, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
                w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
                mid_u8, mid_scale, mid_s2, out_sorted, total_pairs, max_tiles, stream);
        } else if (BM == 16) {
            dispatch_moe_nvfp4_sm120_prefill_bm<16>(
                x_u8, x_scale, x_s2, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
                w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
                mid_u8, mid_scale, mid_s2, out_sorted, total_pairs, max_tiles, stream);
        } else if (BM == 32) {
            dispatch_moe_nvfp4_sm120_prefill_bm<32>(
                x_u8, x_scale, x_s2, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
                w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
                mid_u8, mid_scale, mid_s2, out_sorted, total_pairs, max_tiles, stream);
        } else {
            dispatch_moe_nvfp4_sm120_prefill_bm<64>(
                x_u8, x_scale, x_s2, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
                w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
                mid_u8, mid_scale, mid_s2, out_sorted, total_pairs, max_tiles, stream);
        }

        if (sh_down != nullptr && w_sh_gate != nullptr) {
            launch_kernel_pdl(qwen4_moe_scatter_reduce_kernel<true>, dim3(T), dim3(256), 0, stream,
                static_cast<const __nv_bfloat16*>(out_sorted), static_cast<const int32_t*>(moe_src2dst),
                x, sh_down, w_sh_gate, out, T);
        } else {
            launch_kernel_pdl(qwen4_moe_scatter_reduce_kernel<false>, dim3(T), dim3(256), 0, stream,
                static_cast<const __nv_bfloat16*>(out_sorted), static_cast<const int32_t*>(moe_src2dst),
                static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
                static_cast<const __nv_bfloat16*>(nullptr), out, T);
        }
        return;
    }

    qwen4_moe_bf16_to_mma_u2_kernel<<<T, 128, 0, stream>>>(x, x_mma_buf, T);
    qwen4_moe_prefill_hist_and_tiles_kernel<<<1, 256, 0, stream>>>(
        topk_ids, d_cur, d_tile_meta, d_num_tiles, total_pairs, BM);
    qwen4_moe_prefill_scatter_idx_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, d_cur, moe_tok_idx, moe_src2dst, moe_w_sorted, total_pairs);

    if (BM == 8) {
        dispatch_moe_nvfp4_prefill_bm<8>(
            x_mma_buf, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
            w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
            mid_mma_buf, out_sorted, max_tiles, all_normal_scales, stream);
    } else if (BM == 16) {
        dispatch_moe_nvfp4_prefill_bm<16>(
            x_mma_buf, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
            w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
            mid_mma_buf, out_sorted, max_tiles, all_normal_scales, stream);
    } else if (BM == 32) {
        dispatch_moe_nvfp4_prefill_bm<32>(
            x_mma_buf, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
            w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
            mid_mma_buf, out_sorted, max_tiles, all_normal_scales, stream);
    } else {
        dispatch_moe_nvfp4_prefill_bm<64>(
            x_mma_buf, d_tile_meta, d_num_tiles, moe_tok_idx, moe_w_sorted,
            w13_u8, w13_scale, w13_scale2, w2_u8, w2_scale, w2_scale2,
            mid_mma_buf, out_sorted, max_tiles, all_normal_scales, stream);
    }

    if (sh_down != nullptr && w_sh_gate != nullptr) {
        launch_kernel_pdl(qwen4_moe_scatter_reduce_kernel<true>, dim3(T), dim3(256), 0, stream,
            static_cast<const __nv_bfloat16*>(out_sorted), static_cast<const int32_t*>(moe_src2dst),
            x, sh_down, w_sh_gate, out, T);
    } else {
        launch_kernel_pdl(qwen4_moe_scatter_reduce_kernel<false>, dim3(T), dim3(256), 0, stream,
            static_cast<const __nv_bfloat16*>(out_sorted), static_cast<const int32_t*>(moe_src2dst),
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
            static_cast<const __nv_bfloat16*>(nullptr), out, T);
    }
}

void qwen4_moe_l2_prefetch_experts_launch(
    const int32_t* topk_ids,
    const uint8_t* w_u8,
    size_t expert_bytes,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || expert_bytes == 0) return;
    int total_pairs = T * Qwen4Config::TOP_K;
    // Cap per-expert prefetch so active experts fit within sm_80's 40 MB L2 without thrashing.
    size_t cap = (T <= 16) ? (256ULL * 1024) : (64ULL * 1024);
    size_t prefetch_bytes = std::min(expert_bytes, cap);
    qwen4_moe_l2_prefetch_experts_kernel<<<Qwen4Config::NUM_EXPERTS / 4, 256, 0, stream>>>(
        topk_ids, w_u8, expert_bytes, prefetch_bytes, total_pairs);
}

void qwen4_moe_scatter_reduce_launch(
    const __nv_bfloat16* expert_out,
    const int32_t* src2dst,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_moe_scatter_reduce_kernel<false><<<T, 256, 0, stream>>>(
        expert_out, src2dst, nullptr, nullptr, nullptr, out, T);
}

void qwen4_moe_bf16_decode_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* w_experts_gu,
    const __nv_bfloat16* w_experts_down,
    __nv_bfloat16* mid_buf,
    float* partial_out_buf,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int total_slots = T * Qwen4Config::TOP_K;
    dim3 g13((Qwen4Config::MOE_INTER + 15) / 16, total_slots);
    qwen4_bf16_w13_swiglu_decode_kernel<<<g13, 256, 0, stream>>>(
        x, topk_ids, topk_weights, w_experts_gu, mid_buf, total_slots);
    dim3 g2((Qwen4Config::HIDDEN_SIZE + 31) / 32, total_slots);
    qwen4_bf16_w2_decode_kernel<<<g2, 256, 0, stream>>>(
        mid_buf, topk_ids, w_experts_down, partial_out_buf, total_slots);
    if (out != nullptr) {
        dim3 gs((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
        qwen4_moe_sum8_kernel<<<gs, 256, 0, stream>>>(partial_out_buf, out, T);
    }
}

void qwen4_quantize_bf16_to_nvfp4_submats_launch(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_u8,
    uint8_t* dst_scale,
    float* dst_scale2,
    int num_submats,
    cudaStream_t stream
) {
    if (num_submats <= 0) return;
    qwen4_nvfp4_submat_scale2_kernel<<<num_submats, 256, 0, stream>>>(src_bf16, dst_scale2, num_submats);
    size_t total_blks = (size_t)num_submats * 65536ULL;
    int blocks = (int)((total_blks + 255) / 256);
    qwen4_nvfp4_quantize_blocks16_kernel<<<blocks, 256, 0, stream>>>(src_bf16, dst_scale2, dst_u8, dst_scale, total_blks);
}

} // namespace amperegen
