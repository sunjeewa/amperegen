#include "kernels/bf16_gemm.cuh"
#include "kernels/blackwell_pdl.cuh"
#include "runtime/cuda_utils.cuh"
#include <algorithm>
#include <cmath>
#include <mutex>

namespace amperegen {

namespace {

constexpr size_t MAX_BF16_SPLITK_FLOATS = 2ULL * 1024 * 1024; // 8 MiB
float* g_bf16_splitk_scratch = nullptr;
std::mutex g_bf16_scratch_mu;

float* get_bf16_splitk_scratch(cudaStream_t stream) {
    if (g_bf16_splitk_scratch != nullptr) return g_bf16_splitk_scratch;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_bf16_scratch_mu);
    if (g_bf16_splitk_scratch == nullptr) {
        CUDA_CHECK(cudaMalloc(&g_bf16_splitk_scratch, MAX_BF16_SPLITK_FLOATS * sizeof(float)));
    }
    return g_bf16_splitk_scratch;
}

__device__ __forceinline__ float apply_softcap(float v, float softcap, float inv_softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(v * inv_softcap)) : v;
}

// ============================================================================
// 1. K_TILE=64 Multi-Warp-N BF16 TC GEMM (3-stage cp.async sX, back-to-back 128B loads!)
//    Computes C[b, M, N] = A[b, M, K] @ B[b, N, K]^T on raw row-major BF16 weights (K % 64 == 0).
//    - Issuing w0 (cols 0..31) & w1 (cols 32..63) back-to-back hits full 128B HBM cache lines!
//    - Only 4.5 KiB SMEM (M<=8), 0 bank conflicts (stride 96 BF16 = 48 banks), 0 register spills!
// ============================================================================
template <int WARPS_N, int NT, int M_TILES, bool HAS_SPLITK>
__global__ void __launch_bounds__(WARPS_N * 32)
bf16_tc_gemm_tn_kernel(
    const __nv_bfloat16* A,  // PDL producer-written: no __restrict__ (coherent loads after pdl_wait())
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_f32,
    float* __restrict__ Y_split,
    int M,
    int N,
    int K,
    int ld_c,
    int split_k,
    int batch_count,
    bool accumulate,
    float softcap,
    float inv_softcap
) {
    constexpr int BN = WARPS_N * NT * 16;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int SX_STRIDE = 96; // 64 BF16 + 32 pad -> 192B = 48 banks (0 bank conflicts for lds.128)

    const int cta_n = blockIdx.x * BN;
    if (cta_n >= N) return;
    const int b = blockIdx.z;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const __nv_bfloat16* X_b = A + (size_t)b * M * K;
    const __nv_bfloat16* B_b = B + (size_t)b * N * K;

    const int total_kt = K >> 6; // K / 64
    int kt_start = 0;
    int kt_end = total_kt;
    if constexpr (HAS_SPLITK) {
        int kt_per = (total_kt + split_k - 1) / split_k;
        kt_start = blockIdx.y * kt_per;
        kt_end = min(total_kt, kt_start + kt_per);
    }

    float c0[NT][M_TILES], c1[NT][M_TILES], c2[NT][M_TILES], c3[NT][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            c0[nt][mt] = c1[nt][mt] = c2[nt][mt] = c3[nt][mt] = 0.0f;
        }
    }

    __shared__ __nv_bfloat16 sX[3][M_TILES * 8][SX_STRIDE];

    int n_bases[NT];
    const uint4* w_lo_ptr[NT];
    const uint4* w_hi_ptr[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nb = cta_n + (wid * NT + nt) * 16;
        n_bases[nt] = nb;
        int r_lo = min(N - 1, nb + g);
        int r_hi = min(N - 1, nb + g + 8);
        w_lo_ptr[nt] = reinterpret_cast<const uint4*>(B_b + (size_t)r_lo * K) + t;
        w_hi_ptr[nt] = reinterpret_cast<const uint4*>(B_b + (size_t)r_hi * K) + t;
    }

    pdl_wait();
    if (kt_start < kt_end) {
        auto load_sX_stage = [&](int kt, int st) {
            int k_base = kt << 6;
            constexpr int TOTAL_VEC = (M_TILES * 8) * 8;
            #pragma unroll
            for (int idx = tid; idx < TOTAL_VEC; idx += THREADS) {
                int m = idx >> 3;
                int kv = (idx & 7) << 3;
                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sX[st][m][kv]));
                int src_bytes = (m < M) ? 16 : 0;
                const void* gmem = (m < M) ? (X_b + (size_t)m * K + k_base + kv) : X_b;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
            }
            asm volatile("cp.async.commit_group;\n");
        };

        load_sX_stage(kt_start, 0);
        if (kt_start + 1 < kt_end) {
            load_sX_stage(kt_start + 1, 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        int s_cur = 0;
        for (int kt = kt_start; kt < kt_end; ++kt) {
            if (kt + 2 < kt_end) {
                int s_ld = (s_cur == 0) ? 2 : (s_cur - 1);
                load_sX_stage(kt + 2, s_ld);
            }

            const size_t off0 = (size_t)kt * 8;
            uint4 w0_lo[NT], w0_hi[NT], w1_lo[NT], w1_hi[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w0_lo[nt] = __ldcg(w_lo_ptr[nt] + off0);
                w0_hi[nt] = __ldcg(w_hi_ptr[nt] + off0);
                w1_lo[nt] = __ldcg(w_lo_ptr[nt] + off0 + 4);
                w1_hi[nt] = __ldcg(w_hi_ptr[nt] + off0 + 4);
            }

            uint4 xv0[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv0[mt] = *reinterpret_cast<const uint4*>(&sX[s_cur][mt * 8 + g][8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w0_lo[nt].x), "r"(w0_hi[nt].x), "r"(w0_lo[nt].y), "r"(w0_hi[nt].y),
                          "r"(xv0[mt].x), "r"(xv0[mt].y));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w0_lo[nt].z), "r"(w0_hi[nt].z), "r"(w0_lo[nt].w), "r"(w0_hi[nt].w),
                          "r"(xv0[mt].z), "r"(xv0[mt].w));
                }
            }

            uint4 xv1[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv1[mt] = *reinterpret_cast<const uint4*>(&sX[s_cur][mt * 8 + g][32 + 8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w1_lo[nt].x), "r"(w1_hi[nt].x), "r"(w1_lo[nt].y), "r"(w1_hi[nt].y),
                          "r"(xv1[mt].x), "r"(xv1[mt].y));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w1_lo[nt].z), "r"(w1_hi[nt].z), "r"(w1_lo[nt].w), "r"(w1_hi[nt].w),
                          "r"(xv1[mt].z), "r"(xv1[mt].w));
                }
            }

            if (kt + 1 < kt_end) {
                if (kt + 2 < kt_end) {
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();
                s_cur = (s_cur == 2) ? 0 : (s_cur + 1);
            }
        }
    }

    pdl_trigger_secondary();
    if constexpr (HAS_SPLITK) {
        float* ys = Y_split + ((size_t)blockIdx.y * batch_count + b) * M * N;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int nb = n_bases[nt];
            int n0 = nb + g;
            int n1 = nb + g + 8;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 8 + 2 * t;
                int m1 = m0 + 1;
                if (m0 < M) {
                    if (n0 < N) ys[(size_t)m0 * N + n0] = c0[nt][mt];
                    if (n1 < N) ys[(size_t)m0 * N + n1] = c2[nt][mt];
                }
                if (m1 < M) {
                    if (n0 < N) ys[(size_t)m1 * N + n0] = c1[nt][mt];
                    if (n1 < N) ys[(size_t)m1 * N + n1] = c3[nt][mt];
                }
            }
        }
    } else {
        __nv_bfloat16* c_bf16_b = C_bf16 ? (C_bf16 + (size_t)b * M * ld_c) : nullptr;
        float* c_f32_b = C_f32 ? (C_f32 + (size_t)b * M * ld_c) : nullptr;
        auto store_val = [&](size_t idx, float v) {
            if (accumulate) {
                if (c_f32_b) v += c_f32_b[idx];
                else if (c_bf16_b) v += __bfloat162float(c_bf16_b[idx]);
            }
            v = apply_softcap(v, softcap, inv_softcap);
            if (c_bf16_b) c_bf16_b[idx] = __float2bfloat16(v);
            if (c_f32_b) c_f32_b[idx] = v;
        };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int nb = n_bases[nt];
            int n0 = nb + g;
            int n1 = nb + g + 8;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 8 + 2 * t;
                int m1 = m0 + 1;
                if (m0 < M) {
                    if (n0 < N) store_val((size_t)m0 * ld_c + n0, c0[nt][mt]);
                    if (n1 < N) store_val((size_t)m0 * ld_c + n1, c2[nt][mt]);
                }
                if (m1 < M) {
                    if (n0 < N) store_val((size_t)m1 * ld_c + n0, c1[nt][mt]);
                    if (n1 < N) store_val((size_t)m1 * ld_c + n1, c3[nt][mt]);
                }
            }
        }
    }
}

// ============================================================================
// 2. Single-Launch Warp-K BF16 TC GEMM (small/medium N: W_o, router, ctrl_down, in_proj_ba!)
//    ZERO __syncthreads() in K-loop, ZERO global split-K scratch, ZERO 2nd kernel!
// ============================================================================
template <int WARPS_K, int NT, int M_TILES>
__global__ void __launch_bounds__(WARPS_K * 32)
bf16_tc_gemm_warpk_kernel(
    const __nv_bfloat16* A,  // PDL producer-written: no __restrict__ (coherent loads after pdl_wait())
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_f32,
    int M,
    int N,
    int K,
    int ld_c,
    bool accumulate,
    float softcap,
    float inv_softcap
) {
    constexpr int BN = NT * 16;
    constexpr int THREADS = WARPS_K * 32;
    constexpr int SX_STRIDE = 96;

    const int cta_n = blockIdx.x * BN;
    if (cta_n >= N) return;
    const int b = blockIdx.z;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const __nv_bfloat16* X_b = A + (size_t)b * M * K;
    const __nv_bfloat16* B_b = B + (size_t)b * N * K;

    const int total_kt = K >> 6;

    float c0[NT][M_TILES], c1[NT][M_TILES], c2[NT][M_TILES], c3[NT][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            c0[nt][mt] = c1[nt][mt] = c2[nt][mt] = c3[nt][mt] = 0.0f;
        }
    }

    union SharedBuf {
        __nv_bfloat16 sX[WARPS_K][2][M_TILES * 8][SX_STRIDE];
        float sRed[WARPS_K][BN][M_TILES * 8];
    };
    __shared__ SharedBuf sh;

    const uint4* w_lo_ptr[NT];
    const uint4* w_hi_ptr[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nb = cta_n + nt * 16;
        int r_lo = min(N - 1, nb + g);
        int r_hi = min(N - 1, nb + g + 8);
        w_lo_ptr[nt] = reinterpret_cast<const uint4*>(B_b + (size_t)r_lo * K) + t;
        w_hi_ptr[nt] = reinterpret_cast<const uint4*>(B_b + (size_t)r_hi * K) + t;
    }

    pdl_wait();
    auto load_warp_sX = [&](int kt, int st) {
        int k_base = kt << 6;
        constexpr int TOTAL_VEC = (M_TILES * 8) * 8;
        #pragma unroll
        for (int idx = lane; idx < TOTAL_VEC; idx += 32) {
            int m = idx >> 3;
            int kv = (idx & 7) << 3;
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sX[wid][st][m][kv]));
            int src_bytes = (m < M) ? 16 : 0;
            const void* gmem = (m < M) ? (X_b + (size_t)m * K + k_base + kv) : X_b;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (wid < total_kt) {
        load_warp_sX(wid, 0);
        int st = 0;
        for (int kt = wid; kt < total_kt; kt += WARPS_K) {
            int next_kt = kt + WARPS_K;
            if (next_kt < total_kt) {
                load_warp_sX(next_kt, st ^ 1);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();

            const size_t off0 = (size_t)kt * 8;
            uint4 w0_lo[NT], w0_hi[NT], w1_lo[NT], w1_hi[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w0_lo[nt] = __ldcg(w_lo_ptr[nt] + off0);
                w0_hi[nt] = __ldcg(w_hi_ptr[nt] + off0);
                w1_lo[nt] = __ldcg(w_lo_ptr[nt] + off0 + 4);
                w1_hi[nt] = __ldcg(w_hi_ptr[nt] + off0 + 4);
            }

            uint4 xv0[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv0[mt] = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w0_lo[nt].x), "r"(w0_hi[nt].x), "r"(w0_lo[nt].y), "r"(w0_hi[nt].y),
                          "r"(xv0[mt].x), "r"(xv0[mt].y));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w0_lo[nt].z), "r"(w0_hi[nt].z), "r"(w0_lo[nt].w), "r"(w0_hi[nt].w),
                          "r"(xv0[mt].z), "r"(xv0[mt].w));
                }
            }

            uint4 xv1[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv1[mt] = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][32 + 8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w1_lo[nt].x), "r"(w1_hi[nt].x), "r"(w1_lo[nt].y), "r"(w1_hi[nt].y),
                          "r"(xv1[mt].x), "r"(xv1[mt].y));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w1_lo[nt].z), "r"(w1_hi[nt].z), "r"(w1_lo[nt].w), "r"(w1_hi[nt].w),
                          "r"(xv1[mt].z), "r"(xv1[mt].w));
                }
            }
            st ^= 1;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nr0 = nt * 16 + g;
        int nr1 = nr0 + 8;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 8 + 2 * t;
            int m1 = m0 + 1;
            sh.sRed[wid][nr0][m0] = c0[nt][mt];
            sh.sRed[wid][nr0][m1] = c1[nt][mt];
            sh.sRed[wid][nr1][m0] = c2[nt][mt];
            sh.sRed[wid][nr1][m1] = c3[nt][mt];
        }
    }
    __syncthreads();

    pdl_trigger_secondary();
    __nv_bfloat16* c_bf16_b = C_bf16 ? (C_bf16 + (size_t)b * M * ld_c) : nullptr;
    float* c_f32_b = C_f32 ? (C_f32 + (size_t)b * M * ld_c) : nullptr;
    const int total_out = M * BN;
    for (int idx = tid; idx < total_out; idx += THREADS) {
        int m = idx / BN;
        int nr = idx - m * BN;
        int n = cta_n + nr;
        if (n < N) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) v += sh.sRed[w][nr][m];
            size_t out_idx = (size_t)m * ld_c + n;
            if (accumulate) {
                if (c_f32_b) v += c_f32_b[out_idx];
                else if (c_bf16_b) v += __bfloat162float(c_bf16_b[out_idx]);
            }
            v = apply_softcap(v, softcap, inv_softcap);
            if (c_bf16_b) c_bf16_b[out_idx] = __float2bfloat16(v);
            if (c_f32_b) c_f32_b[out_idx] = v;
        }
    }
}

__global__ void bf16_splitk_reduce_kernel(
    const float* Y_split,  // PDL producer-written: no __restrict__ (coherent loads after pdl_wait())
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_f32,
    size_t total_elems,
    int N,
    int ld_c,
    int split_k,
    bool accumulate,
    float softcap,
    float inv_softcap
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    pdl_wait();
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += Y_split[(size_t)s * total_elems + idx];
    }
    size_t dst_idx = (ld_c == N) ? idx : ((idx / (size_t)N) * (size_t)ld_c + (idx % (size_t)N));
    if (accumulate) {
        if (C_f32) sum += C_f32[dst_idx];
        else if (C_bf16) sum += __bfloat162float(C_bf16[dst_idx]);
    }
    sum = apply_softcap(sum, softcap, inv_softcap);
    pdl_trigger_secondary();
    if (C_bf16) C_bf16[dst_idx] = __float2bfloat16(sum);
    if (C_f32) C_f32[dst_idx] = sum;
}

template <int M_TILES>
void dispatch_bf16_tc_mt(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    bool accumulate,
    float softcap,
    int batch_count,
    int ld_c
) {
    const int stride_c = (ld_c > 0) ? ld_c : N;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const int sm = gpu_sm_count();
    const int total_kt = K >> 6;

    // 1) Large N (lm_head, gate_up): BN=128 with WARPS_N=4, NT=2 (8 uint4/warp -> 1460+ GB/s!)
    if (N >= 16384) {
        int n_blocks = (N + 127) / 128;
        dim3 grid(n_blocks, 1, batch_count);
        launch_kernel_pdl(bf16_tc_gemm_tn_kernel<4, 2, M_TILES, false>, grid, dim3(128), 0, stream,
            A, B, C_bf16, C_f32, static_cast<float*>(nullptr), M, N, K, stride_c, 1, batch_count, accumulate, softcap, inv_softcap);
        return;
    }

    // 2) Medium-large N (QKV=8608, MTP QKV=5120, Gemma down=5376):
    //    For K <= 8192, single-launch Warp-K=4 x NT=2 (BN=32, 0 sync in K loop, 0 2nd kernel!)
    //    For very long K > 8192 (e.g. Gemma down K=21504), split-K BN=64 <2, 2>.
    if (N >= 4096) {
        if (K <= 8192 && total_kt >= 4) {
            int n_blocks = (N + 31) / 32;
            dim3 grid(n_blocks, 1, batch_count);
            launch_kernel_pdl(bf16_tc_gemm_warpk_kernel<4, 2, M_TILES>, grid, dim3(128), 0, stream,
                A, B, C_bf16, C_f32, M, N, K, stride_c, accumulate, softcap, inv_softcap);
            return;
        }
        int n_blocks = (N + 63) / 64;
        int base_ctas = batch_count * n_blocks;
        int split_k = 1;
        float* scratch = nullptr;
        size_t total_out = (size_t)batch_count * M * N;
        if (base_ctas < sm * 3 && total_kt >= 32 && total_out <= MAX_BF16_SPLITK_FLOATS / 4) {
            scratch = get_bf16_splitk_scratch(stream);
            if (scratch != nullptr) {
                int want = (sm * 4 + base_ctas - 1) / base_ctas;
                int max_by_k = total_kt / 16;
                int max_by_buf = (int)(MAX_BF16_SPLITK_FLOATS / std::max<size_t>(1, total_out));
                split_k = std::max(1, std::min({8, want, max_by_k, max_by_buf}));
            }
        }
        dim3 grid(n_blocks, split_k, batch_count);
        if (split_k == 1) {
            launch_kernel_pdl(bf16_tc_gemm_tn_kernel<2, 2, M_TILES, false>, grid, dim3(64), 0, stream,
                A, B, C_bf16, C_f32, static_cast<float*>(nullptr), M, N, K, stride_c, 1, batch_count, accumulate, softcap, inv_softcap);
        } else {
            launch_kernel_pdl(bf16_tc_gemm_tn_kernel<2, 2, M_TILES, true>, grid, dim3(64), 0, stream,
                A, B, static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr), scratch, M, N, K, stride_c, split_k, batch_count, false, 0.0f, 0.0f);
            int r_blocks = (int)((total_out + 255) / 256);
            launch_kernel_pdl(bf16_splitk_reduce_kernel, dim3(r_blocks), dim3(256), 0, stream,
                scratch, C_bf16, C_f32, total_out, N, stride_c, split_k, accumulate, softcap, inv_softcap);
        }
        return;
    }

    // 3) Medium & small N (W_o=2048/2304, router=128/256, ctrl_down=64, in_proj_ba=64/96):
    //    Single-launch Warp-K (zero 2nd reduce kernel, 1.5-2.0x faster than cuBLAS!)
    int n_blocks_16 = (N + 15) / 16;
    dim3 grid(n_blocks_16, 1, batch_count);
    if constexpr (M_TILES == 1) {
        if (total_kt >= 8) {
            launch_kernel_pdl(bf16_tc_gemm_warpk_kernel<8, 1, 1>, grid, dim3(256), 0, stream,
                A, B, C_bf16, C_f32, M, N, K, stride_c, accumulate, softcap, inv_softcap);
            return;
        }
    }
    launch_kernel_pdl(bf16_tc_gemm_warpk_kernel<4, 1, M_TILES>, grid, dim3(128), 0, stream,
        A, B, C_bf16, C_f32, M, N, K, stride_c, accumulate, softcap, inv_softcap);
}

// ============================================================================
// 3. Fused 3-input QKV projection: Warp-K=4 x NT=2 (BN=32 -> 269 CTAs x 4 warps!)
//    Back-to-back 128B weight loads, ZERO __syncthreads() in K loop!
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(128)
bf16_tc_gemm_qkv3_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ w_packed,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int M,
    int N_q,
    int N_k,
    int N_v,
    int K
) {
    constexpr int WARPS_K = 4;
    constexpr int NT = 2;
    constexpr int BN = 32;
    constexpr int THREADS = 128;
    constexpr int SX_STRIDE = 96;

    const int cta_n = blockIdx.x * BN;
    const int total_N = N_q + N_k + N_v;
    if (cta_n >= total_N) return;

    const __nv_bfloat16* X_sel;
    __nv_bfloat16* Y_sel;
    int local_n;
    int out_N;
    if (cta_n < N_q) {
        X_sel = q_in; Y_sel = q_out; local_n = cta_n; out_N = N_q;
    } else if (cta_n < N_q + N_k) {
        X_sel = k_in; Y_sel = k_out; local_n = cta_n - N_q; out_N = N_k;
    } else {
        X_sel = v_in; Y_sel = v_out; local_n = cta_n - (N_q + N_k); out_N = N_v;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const uint4* w_lo_ptr[NT];
    const uint4* w_hi_ptr[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nb = cta_n + nt * 16;
        w_lo_ptr[nt] = reinterpret_cast<const uint4*>(w_packed + (size_t)(nb + g) * K) + t;
        w_hi_ptr[nt] = reinterpret_cast<const uint4*>(w_packed + (size_t)(nb + g + 8) * K) + t;
    }

    float c0[NT][M_TILES], c1[NT][M_TILES], c2[NT][M_TILES], c3[NT][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            c0[nt][mt] = c1[nt][mt] = c2[nt][mt] = c3[nt][mt] = 0.0f;
        }
    }

    union SharedBuf {
        __nv_bfloat16 sX[WARPS_K][2][M_TILES * 8][SX_STRIDE];
        float sRed[WARPS_K][BN][M_TILES * 8];
    };
    __shared__ SharedBuf sh;

    const int total_kt = K >> 6;
    auto load_warp_sX = [&](int kt, int st) {
        int k_base = kt << 6;
        constexpr int TOTAL_VEC = (M_TILES * 8) * 8;
        #pragma unroll
        for (int idx = lane; idx < TOTAL_VEC; idx += 32) {
            int m = idx >> 3;
            int kv = (idx & 7) << 3;
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sX[wid][st][m][kv]));
            int src_bytes = (m < M) ? 16 : 0;
            const void* gmem = (m < M) ? (X_sel + (size_t)m * K + k_base + kv) : X_sel;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (wid < total_kt) {
        load_warp_sX(wid, 0);
        int st = 0;
        for (int kt = wid; kt < total_kt; kt += WARPS_K) {
            int next_kt = kt + WARPS_K;
            if (next_kt < total_kt) {
                load_warp_sX(next_kt, st ^ 1);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();

            const size_t off0 = (size_t)kt * 8;
            uint4 w0_lo[NT], w0_hi[NT], w1_lo[NT], w1_hi[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w0_lo[nt] = __ldcg(w_lo_ptr[nt] + off0);
                w0_hi[nt] = __ldcg(w_hi_ptr[nt] + off0);
                w1_lo[nt] = __ldcg(w_lo_ptr[nt] + off0 + 4);
                w1_hi[nt] = __ldcg(w_hi_ptr[nt] + off0 + 4);
            }

            uint4 xv0[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv0[mt] = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w0_lo[nt].x), "r"(w0_hi[nt].x), "r"(w0_lo[nt].y), "r"(w0_hi[nt].y),
                          "r"(xv0[mt].x), "r"(xv0[mt].y));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w0_lo[nt].z), "r"(w0_hi[nt].z), "r"(w0_lo[nt].w), "r"(w0_hi[nt].w),
                          "r"(xv0[mt].z), "r"(xv0[mt].w));
                }
            }

            uint4 xv1[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv1[mt] = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][32 + 8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w1_lo[nt].x), "r"(w1_hi[nt].x), "r"(w1_lo[nt].y), "r"(w1_hi[nt].y),
                          "r"(xv1[mt].x), "r"(xv1[mt].y));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                        : "r"(w1_lo[nt].z), "r"(w1_hi[nt].z), "r"(w1_lo[nt].w), "r"(w1_hi[nt].w),
                          "r"(xv1[mt].z), "r"(xv1[mt].w));
                }
            }
            st ^= 1;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nr0 = nt * 16 + g;
        int nr1 = nr0 + 8;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 8 + 2 * t;
            int m1 = m0 + 1;
            sh.sRed[wid][nr0][m0] = c0[nt][mt];
            sh.sRed[wid][nr0][m1] = c1[nt][mt];
            sh.sRed[wid][nr1][m0] = c2[nt][mt];
            sh.sRed[wid][nr1][m1] = c3[nt][mt];
        }
    }
    __syncthreads();

    const int total_out = M * BN;
    for (int idx = tid; idx < total_out; idx += THREADS) {
        int m = idx >> 5;
        int nr = idx & 31;
        float v = sh.sRed[0][nr][m] + sh.sRed[1][nr][m] + sh.sRed[2][nr][m] + sh.sRed[3][nr][m];
        Y_sel[(size_t)m * out_N + (local_n + nr)] = __float2bfloat16(v);
    }
}

// ============================================================================
// 4. 1-step sm_80 BF16 Tensor Core GEMM for RelLogitsProj:
//    Out[M_rows, 1024] = R_in[M_rows, 16] @ W_rel[16, 1024]
// ============================================================================
__global__ void __launch_bounds__(128)
bf16_tc_rel_proj_kernel(
    const __nv_bfloat16* __restrict__ R_in,
    const __nv_bfloat16* __restrict__ W_rel,
    __nv_bfloat16* __restrict__ Out,
    int M_rows
) {
    constexpr int N = 1024;
    constexpr int BN = 64;
    const int n_cta = blockIdx.x * BN;
    const int m_cta = blockIdx.y * 16;
    if (m_cta >= M_rows) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __nv_bfloat16 sW[16][72];
    {
        int r = tid >> 3;
        int c8 = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(&sW[r][c8]) =
            *reinterpret_cast<const uint4*>(&W_rel[(size_t)r * N + n_cta + c8]);
    }
    __syncthreads();

    int r_lo = min(M_rows - 1, m_cta + g);
    int r_hi = min(M_rows - 1, m_cta + g + 8);
    const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(R_in + (size_t)r_lo * 16);
    const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(R_in + (size_t)r_hi * 16);
    uint32_t a0 = p_lo[t];
    uint32_t a2 = p_lo[t + 4];
    uint32_t a1 = p_hi[t];
    uint32_t a3 = p_hi[t + 4];

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int n_off = wid * 16 + sub * 8;
        uint32_t b0, b1;
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[lane & 15][n_off]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(smem_addr));

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

        int n_col = n_cta + n_off + 2 * t;
        int row0 = m_cta + g;
        int row1 = row0 + 8;
        if (row0 < M_rows) {
            __nv_bfloat162 h01 = __floats2bfloat162_rn(d0, d1);
            *reinterpret_cast<__nv_bfloat162*>(&Out[(size_t)row0 * N + n_col]) = h01;
        }
        if (row1 < M_rows) {
            __nv_bfloat162 h23 = __floats2bfloat162_rn(d2, d3);
            *reinterpret_cast<__nv_bfloat162*>(&Out[(size_t)row1 * N + n_col]) = h23;
        }
    }
}

// ============================================================================
// 5. Fused 2-output Warp-K=4 x NT=2 BF16 TC GEMM (BN=32, 128 threads, 0 sync in K loop!)
//    Each CTA writes cleanly to C1 (cta_n < N1) or C2 (cta_n >= N1), N1 % 32 == 0.
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(128)
bf16_tc_gemm_split2_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C1,
    __nv_bfloat16* __restrict__ C2,
    int M, int N1, int N2, int K
) {
    constexpr int WARPS_K = 4;
    constexpr int NT = 2;
    constexpr int BN = NT * 16; // 32
    constexpr int THREADS = WARPS_K * 32; // 128
    constexpr int SX_STRIDE = 96;

    const int N_tot = N1 + N2;
    const int cta_n = blockIdx.x * BN;
    if (cta_n >= N_tot) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int total_kt = K >> 6;

    float c0[NT][M_TILES], c1[NT][M_TILES], c2[NT][M_TILES], c3[NT][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            c0[nt][mt] = c1[nt][mt] = c2[nt][mt] = c3[nt][mt] = 0.0f;
        }
    }

    union SharedBuf {
        __nv_bfloat16 sX[WARPS_K][2][M_TILES * 8][SX_STRIDE];
        float sRed[WARPS_K][BN][M_TILES * 8];
    };
    __shared__ SharedBuf sh;

    const uint4* w_lo_ptr[NT];
    const uint4* w_hi_ptr[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nb = cta_n + nt * 16;
        int r_lo = min(N_tot - 1, nb + g);
        int r_hi = min(N_tot - 1, nb + g + 8);
        w_lo_ptr[nt] = reinterpret_cast<const uint4*>(B + (size_t)r_lo * K) + t;
        w_hi_ptr[nt] = reinterpret_cast<const uint4*>(B + (size_t)r_hi * K) + t;
    }

    auto load_warp_sX = [&](int kt, int st) {
        int k_base = kt << 6;
        constexpr int TOTAL_VEC = (M_TILES * 8) * 8;
        #pragma unroll
        for (int idx = lane; idx < TOTAL_VEC; idx += 32) {
            int m = idx >> 3;
            int kv = (idx & 7) << 3;
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sX[wid][st][m][kv]));
            int src_bytes = (m < M) ? 16 : 0;
            const void* gmem = (m < M) ? (A + (size_t)m * K + k_base + kv) : A;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (wid < total_kt) {
        load_warp_sX(wid, 0);
        int st = 0;
        for (int kt = wid; kt < total_kt; kt += WARPS_K) {
            int next_kt = kt + WARPS_K;
            if (next_kt < total_kt) {
                load_warp_sX(next_kt, st ^ 1);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();

            const size_t off0 = (size_t)kt * 8;
            uint4 w0_lo[NT], w0_hi[NT], w1_lo[NT], w1_hi[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w0_lo[nt] = __ldcg(w_lo_ptr[nt] + off0);
                w0_hi[nt] = __ldcg(w_hi_ptr[nt] + off0);
                w1_lo[nt] = __ldcg(w_lo_ptr[nt] + off0 + 4);
                w1_hi[nt] = __ldcg(w_hi_ptr[nt] + off0 + 4);
            }
            uint4 xv0[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv0[mt] = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                                 : "r"(w0_lo[nt].x), "r"(w0_hi[nt].x), "r"(w0_lo[nt].y), "r"(w0_hi[nt].y), "r"(xv0[mt].x), "r"(xv0[mt].y));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                                 : "r"(w0_lo[nt].z), "r"(w0_hi[nt].z), "r"(w0_lo[nt].w), "r"(w0_hi[nt].w), "r"(xv0[mt].z), "r"(xv0[mt].w));
                }
            }
            uint4 xv1[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                xv1[mt] = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][32 + 8 * t]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                                 : "r"(w1_lo[nt].x), "r"(w1_hi[nt].x), "r"(w1_lo[nt].y), "r"(w1_hi[nt].y), "r"(xv1[mt].x), "r"(xv1[mt].y));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(c0[nt][mt]), "+f"(c1[nt][mt]), "+f"(c2[nt][mt]), "+f"(c3[nt][mt])
                                 : "r"(w1_lo[nt].z), "r"(w1_hi[nt].z), "r"(w1_lo[nt].w), "r"(w1_hi[nt].w), "r"(xv1[mt].z), "r"(xv1[mt].w));
                }
            }
            st ^= 1;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int nr0 = nt * 16 + g;
        int nr1 = nr0 + 8;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 8 + 2 * t;
            int m1 = m0 + 1;
            sh.sRed[wid][nr0][m0] = c0[nt][mt];
            sh.sRed[wid][nr0][m1] = c1[nt][mt];
            sh.sRed[wid][nr1][m0] = c2[nt][mt];
            sh.sRed[wid][nr1][m1] = c3[nt][mt];
        }
    }
    __syncthreads();

    __nv_bfloat16* dst = (cta_n < N1) ? C1 : C2;
    const int dst_N = (cta_n < N1) ? N1 : N2;
    const int base_off = (cta_n < N1) ? cta_n : (cta_n - N1);
    const int total_out = M * BN;
    for (int idx = tid; idx < total_out; idx += THREADS) {
        int m = idx >> 5;
        int nr = idx & 31;
        int n = base_off + nr;
        if (n < dst_N) {
            float v = sh.sRed[0][nr][m] + sh.sRed[1][nr][m] + sh.sRed[2][nr][m] + sh.sRed[3][nr][m];
            dst[(size_t)m * dst_N + n] = __float2bfloat16(v);
        }
    }
}

// ============================================================================
// 6. Fused 3-output Warp-K BF16 TC GEMM (BN=16, WARPS_K=8 for M<=8, WARPS_K=4 for M<=16)
//    Ideal for MoE router[256] | sh_gate_up[1024] | sh_gate[1] = 1281 rows (81 CTAs!)
// ============================================================================
template <int WARPS_K, int M_TILES>
__global__ void __launch_bounds__(WARPS_K * 32)
bf16_tc_gemm_split3_warpk_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C1,
    __nv_bfloat16* __restrict__ C2,
    __nv_bfloat16* __restrict__ C3,
    int M, int N1, int N2, int N3, int K
) {
    constexpr int BN = 16;
    constexpr int THREADS = WARPS_K * 32;
    constexpr int SX_STRIDE = 96;

    const int N_tot = N1 + N2 + N3;
    const int cta_n = blockIdx.x * BN;
    if (cta_n >= N_tot) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int total_kt = K >> 6;

    float c0[M_TILES], c1[M_TILES], c2[M_TILES], c3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) c0[mt] = c1[mt] = c2[mt] = c3[mt] = 0.0f;

    union SharedBuf {
        __nv_bfloat16 sX[WARPS_K][2][M_TILES * 8][SX_STRIDE];
        float sRed[WARPS_K][BN][M_TILES * 8];
    };
    __shared__ SharedBuf sh;

    int r_lo = min(N_tot - 1, cta_n + g);
    int r_hi = min(N_tot - 1, cta_n + g + 8);
    const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(B + (size_t)r_lo * K) + t;
    const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(B + (size_t)r_hi * K) + t;

    auto load_warp_sX = [&](int kt, int st) {
        int k_base = kt << 6;
        constexpr int TOTAL_VEC = (M_TILES * 8) * 8;
        #pragma unroll
        for (int idx = lane; idx < TOTAL_VEC; idx += 32) {
            int m = idx >> 3;
            int kv = (idx & 7) << 3;
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sX[wid][st][m][kv]));
            int src_bytes = (m < M) ? 16 : 0;
            const void* gmem = (m < M) ? (A + (size_t)m * K + k_base + kv) : A;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (wid < total_kt) {
        load_warp_sX(wid, 0);
        int st = 0;
        for (int kt = wid; kt < total_kt; kt += WARPS_K) {
            int next_kt = kt + WARPS_K;
            if (next_kt < total_kt) {
                load_warp_sX(next_kt, st ^ 1);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();

            const size_t off0 = (size_t)kt * 8;
            uint4 w0_lo = __ldcg(w_lo_ptr + off0);
            uint4 w0_hi = __ldcg(w_hi_ptr + off0);
            uint4 w1_lo = __ldcg(w_lo_ptr + off0 + 4);
            uint4 w1_hi = __ldcg(w_hi_ptr + off0 + 4);

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xv0 = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][8 * t]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(c0[mt]), "+f"(c1[mt]), "+f"(c2[mt]), "+f"(c3[mt])
                             : "r"(w0_lo.x), "r"(w0_hi.x), "r"(w0_lo.y), "r"(w0_hi.y), "r"(xv0.x), "r"(xv0.y));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(c0[mt]), "+f"(c1[mt]), "+f"(c2[mt]), "+f"(c3[mt])
                             : "r"(w0_lo.z), "r"(w0_hi.z), "r"(w0_lo.w), "r"(w0_hi.w), "r"(xv0.z), "r"(xv0.w));
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xv1 = *reinterpret_cast<const uint4*>(&sh.sX[wid][st][mt * 8 + g][32 + 8 * t]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(c0[mt]), "+f"(c1[mt]), "+f"(c2[mt]), "+f"(c3[mt])
                             : "r"(w1_lo.x), "r"(w1_hi.x), "r"(w1_lo.y), "r"(w1_hi.y), "r"(xv1.x), "r"(xv1.y));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(c0[mt]), "+f"(c1[mt]), "+f"(c2[mt]), "+f"(c3[mt])
                             : "r"(w1_lo.z), "r"(w1_hi.z), "r"(w1_lo.w), "r"(w1_hi.w), "r"(xv1.z), "r"(xv1.w));
            }
            st ^= 1;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 8 + 2 * t;
        int m1 = m0 + 1;
        sh.sRed[wid][g][m0]     = c0[mt];
        sh.sRed[wid][g][m1]     = c1[mt];
        sh.sRed[wid][g + 8][m0] = c2[mt];
        sh.sRed[wid][g + 8][m1] = c3[mt];
    }
    __syncthreads();

    __nv_bfloat16* dst;
    int dst_N;
    int base_off;
    if (cta_n < N1) {
        dst = C1; dst_N = N1; base_off = cta_n;
    } else if (cta_n < N1 + N2) {
        dst = C2; dst_N = N2; base_off = cta_n - N1;
    } else {
        dst = C3; dst_N = N3; base_off = cta_n - (N1 + N2);
    }

    const int total_out = M * BN;
    for (int idx = tid; idx < total_out; idx += THREADS) {
        int m = idx >> 4;
        int nr = idx & 15;
        int n = base_off + nr;
        if (n < dst_N) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) v += sh.sRed[w][nr][m];
            dst[(size_t)m * dst_N + n] = __float2bfloat16(v);
        }
    }
}

} // namespace

void bf16_gemm_ensure_scratch() {
    std::lock_guard<std::mutex> lk(g_bf16_scratch_mu);
    if (g_bf16_splitk_scratch == nullptr) {
        CUDA_CHECK(cudaMalloc(&g_bf16_splitk_scratch, MAX_BF16_SPLITK_FLOATS * sizeof(float)));
    }
}

void bf16_tc_gemm_tn_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    bool accumulate,
    float softcap,
    int batch_count,
    int ld_c
) {
    if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return;
    if (M <= 8) {
        dispatch_bf16_tc_mt<1>(A, B, C_bf16, C_f32, M, N, K, stream, accumulate, softcap, batch_count, ld_c);
    } else {
        dispatch_bf16_tc_mt<2>(A, B, C_bf16, C_f32, M, N, K, stream, accumulate, softcap, batch_count, ld_c);
    }
}

void bf16_tc_gemm_qkv3_launch(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* w_packed,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int M,
    int N_q,
    int N_k,
    int N_v,
    int K,
    cudaStream_t stream
) {
    if (M <= 0) return;
    int total_N = N_q + N_k + N_v;
    int blocks = (total_N + 31) / 32;
    if (M <= 8) {
        bf16_tc_gemm_qkv3_kernel<1><<<blocks, 128, 0, stream>>>(
            q_in, k_in, v_in, w_packed, q_out, k_out, v_out, M, N_q, N_k, N_v, K);
    } else {
        bf16_tc_gemm_qkv3_kernel<2><<<blocks, 128, 0, stream>>>(
            q_in, k_in, v_in, w_packed, q_out, k_out, v_out, M, N_q, N_k, N_v, K);
    }
}

void bf16_tc_rel_proj_launch(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* W_rel,
    __nv_bfloat16* Out,
    int M_rows,
    cudaStream_t stream
) {
    if (M_rows <= 0) return;
    dim3 grid(1024 / 64, (M_rows + 15) / 16);
    bf16_tc_rel_proj_kernel<<<grid, 128, 0, stream>>>(R_in, W_rel, Out, M_rows);
}

void bf16_tc_gemm_split2_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C1,
    __nv_bfloat16* C2,
    int M,
    int N1,
    int N2,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || (N1 + N2) <= 0 || K <= 0) return;
    int blocks = (N1 + N2 + 31) / 32;
    if (M <= 8) {
        bf16_tc_gemm_split2_kernel<1><<<blocks, 128, 0, stream>>>(A, B, C1, C2, M, N1, N2, K);
    } else {
        bf16_tc_gemm_split2_kernel<2><<<blocks, 128, 0, stream>>>(A, B, C1, C2, M, N1, N2, K);
    }
}

void bf16_tc_gemm_split3_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C1,
    __nv_bfloat16* C2,
    __nv_bfloat16* C3,
    int M,
    int N1,
    int N2,
    int N3,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || (N1 + N2 + N3) <= 0 || K <= 0) return;
    int blocks = (N1 + N2 + N3 + 15) / 16;
    if (M <= 8) {
        bf16_tc_gemm_split3_warpk_kernel<8, 1><<<blocks, 256, 0, stream>>>(A, B, C1, C2, C3, M, N1, N2, N3, K);
    } else {
        bf16_tc_gemm_split3_warpk_kernel<4, 2><<<blocks, 128, 0, stream>>>(A, B, C1, C2, C3, M, N1, N2, N3, K);
    }
}

} // namespace amperegen
