#include "kernels/qwen4_kernels.cuh"
#include "runtime/cuda_utils.cuh"
#include <cmath>

namespace amperegen {

namespace {

constexpr int Q4_GDN_CHUNK = 64;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ int gdn_swz128(int row, int ch8) {
    return (ch8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int gdn_swz64(int row, int ch8) {
    return (ch8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ void gdn_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void gdn_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void gdn_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// ============================================================================
// 1. Causal Depthwise Conv1d (k=4, SiLU) — CONV_DIM=8192, QKVZ_DIM=12288
//    2D-tiled over (channel_blocks=8 [4 ch/thread uint2], time_tiles BT=32, B)
//    + tiny race-free state-update epilogue -> ~20x faster than serial loop!
// ============================================================================
constexpr int Q4_CONV_BT = 32;

__device__ __forceinline__ void conv_load_bf16x4(const __nv_bfloat16* p, float out[4]) {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(p2[0]);
    float2 f1 = __bfloat1622float2(p2[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__global__ void __launch_bounds__(256)
qwen4_gdn_conv1d_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_states,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ conv_out,
    int B
) {
    int b = blockIdx.z;
    if (b >= B) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    int t0 = blockIdx.y * Q4_CONV_BT;
    if (t0 >= T) return;
    int t_end = min(T, t0 + Q4_CONV_BT);

    int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c0 >= Qwen4Config::GDN_CONV_DIM) return;

    // Load conv_w[c0..c0+3, 0..3] (16 contiguous BF16s = 2 x uint4)
    uint4 wa = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)c0 * 4));
    uint4 wb = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)c0 * 4 + 8));
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&wb);

    float w0[4], w1[4], w2[4], w3[4];
    {
        float2 a0 = __bfloat1622float2(pa[0]), a1 = __bfloat1622float2(pa[1]);
        float2 a2 = __bfloat1622float2(pa[2]), a3 = __bfloat1622float2(pa[3]);
        float2 b0 = __bfloat1622float2(pb[0]), b1 = __bfloat1622float2(pb[1]);
        float2 b2 = __bfloat1622float2(pb[2]), b3 = __bfloat1622float2(pb[3]);
        w0[0] = a0.x; w1[0] = a0.y; w2[0] = a1.x; w3[0] = a1.y;
        w0[1] = a2.x; w1[1] = a2.y; w2[1] = a3.x; w3[1] = a3.y;
        w0[2] = b0.x; w1[2] = b0.y; w2[2] = b1.x; w3[2] = b1.y;
        w0[3] = b2.x; w1[3] = b2.y; w2[3] = b3.x; w3[3] = b3.y;
    }

    float s0[4], s1[4], s2[4];
    if (t0 == 0) {
        int slot = state_slots[b];
        const __nv_bfloat16* st_base = conv_states + (size_t)slot * (Qwen4Config::GDN_CONV_DIM * 3ULL) + c0;
        conv_load_bf16x4(st_base, s0);
        conv_load_bf16x4(st_base + Qwen4Config::GDN_CONV_DIM, s1);
        conv_load_bf16x4(st_base + 2ULL * Qwen4Config::GDN_CONV_DIM, s2);
    } else {
        // Since Q4_CONV_BT == 32 >= 3, t0 >= 3 always!
        conv_load_bf16x4(qkvz + (size_t)(bos + t0 - 3) * Qwen4Config::GDN_QKVZ_DIM + c0, s0);
        conv_load_bf16x4(qkvz + (size_t)(bos + t0 - 2) * Qwen4Config::GDN_QKVZ_DIM + c0, s1);
        conv_load_bf16x4(qkvz + (size_t)(bos + t0 - 1) * Qwen4Config::GDN_QKVZ_DIM + c0, s2);
    }

    for (int t = t0; t < t_end; ++t) {
        float x[4];
        conv_load_bf16x4(qkvz + (size_t)(bos + t) * Qwen4Config::GDN_QKVZ_DIM + c0, x);
        float y[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            y[k] = silu_f(fmaf(w0[k], s0[k], fmaf(w1[k], s1[k], fmaf(w2[k], s2[k], w3[k] * x[k]))));
            s0[k] = s1[k];
            s1[k] = s2[k];
            s2[k] = x[k];
        }
        uint2 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        op[0] = __floats2bfloat162_rn(y[0], y[1]);
        op[1] = __floats2bfloat162_rn(y[2], y[3]);
        *reinterpret_cast<uint2*>(conv_out + (size_t)(bos + t) * Qwen4Config::GDN_CONV_DIM + c0) = out_u;
    }
}

__global__ void __launch_bounds__(256)
qwen4_gdn_conv1d_update_state_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    __nv_bfloat16* __restrict__ conv_states,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    int B
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    if (T <= 0) return;

    int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c0 >= Qwen4Config::GDN_CONV_DIM) return;

    int slot = state_slots[b];
    __nv_bfloat16* st_base = conv_states + (size_t)slot * (Qwen4Config::GDN_CONV_DIM * 3ULL) + c0;
    uint2* st0 = reinterpret_cast<uint2*>(st_base);
    uint2* st1 = reinterpret_cast<uint2*>(st_base + Qwen4Config::GDN_CONV_DIM);
    uint2* st2 = reinterpret_cast<uint2*>(st_base + 2ULL * Qwen4Config::GDN_CONV_DIM);

    uint2 n2 = *reinterpret_cast<const uint2*>(qkvz + (size_t)(eos - 1) * Qwen4Config::GDN_QKVZ_DIM + c0);
    uint2 n1, n0;
    if (T >= 3) {
        n1 = *reinterpret_cast<const uint2*>(qkvz + (size_t)(eos - 2) * Qwen4Config::GDN_QKVZ_DIM + c0);
        n0 = *reinterpret_cast<const uint2*>(qkvz + (size_t)(eos - 3) * Qwen4Config::GDN_QKVZ_DIM + c0);
    } else if (T == 2) {
        n1 = *reinterpret_cast<const uint2*>(qkvz + (size_t)(eos - 2) * Qwen4Config::GDN_QKVZ_DIM + c0);
        n0 = *st2;
    } else {
        n1 = *st2;
        n0 = *st1;
    }
    *st0 = n0;
    *st1 = n1;
    *st2 = n2;
}

// Vectorized (4 ch/thread uint2) decode/verify conv1d:
// When !commit_inplace, stores ONLY the q_len raw input slices x[0..q_len-1] into conv_inter
// ([B, q_len, 8192] — 3x less HBM write traffic than saving full 3-tap states per step!),
// and qwen4_gdn_commit_conv_states_kernel reconstructs the exact 3-tap state from (conv_states, conv_inter).
__global__ void __launch_bounds__(32)
qwen4_gdn_conv1d_decode_verify_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_states,
    __nv_bfloat16* __restrict__ conv_inter,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ conv_out,
    int B,
    int q_len,
    bool commit_inplace
) {
    int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int b = blockIdx.y;
    if (b >= B || c0 >= Qwen4Config::GDN_CONV_DIM) return;

    int slot = state_slots[b];
    __nv_bfloat16* st_base = conv_states + (size_t)slot * (Qwen4Config::GDN_CONV_DIM * 3ULL) + c0;
    uint2* st0_p = reinterpret_cast<uint2*>(st_base);
    uint2* st1_p = reinterpret_cast<uint2*>(st_base + Qwen4Config::GDN_CONV_DIM);
    uint2* st2_p = reinterpret_cast<uint2*>(st_base + 2ULL * Qwen4Config::GDN_CONV_DIM);

    uint4 wa = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)c0 * 4));
    uint4 wb = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)c0 * 4 + 8));
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&wb);

    float w0[4], w1[4], w2[4], w3[4];
    {
        float2 a0 = __bfloat1622float2(pa[0]), a1 = __bfloat1622float2(pa[1]);
        float2 a2 = __bfloat1622float2(pa[2]), a3 = __bfloat1622float2(pa[3]);
        float2 b0 = __bfloat1622float2(pb[0]), b1 = __bfloat1622float2(pb[1]);
        float2 b2 = __bfloat1622float2(pb[2]), b3 = __bfloat1622float2(pb[3]);
        w0[0] = a0.x; w1[0] = a0.y; w2[0] = a1.x; w3[0] = a1.y;
        w0[1] = a2.x; w1[1] = a2.y; w2[1] = a3.x; w3[1] = a3.y;
        w0[2] = b0.x; w1[2] = b0.y; w2[2] = b1.x; w3[2] = b1.y;
        w0[3] = b2.x; w1[3] = b2.y; w2[3] = b3.x; w3[3] = b3.y;
    }

    uint2 u_s0 = *st0_p;
    uint2 u_s1 = *st1_p;
    uint2 u_s2 = *st2_p;
    auto u2_to_f4 = [](uint2 u, float f[4]) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
    };
    float s0[4], s1[4], s2[4];
    u2_to_f4(u_s0, s0);
    u2_to_f4(u_s1, s1);
    u2_to_f4(u_s2, s2);

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        uint2 u_x = __ldg(reinterpret_cast<const uint2*>(qkvz + (size_t)tok * Qwen4Config::GDN_QKVZ_DIM + c0));
        float x[4];
        u2_to_f4(u_x, x);
        float y[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            y[k] = silu_f(fmaf(w0[k], s0[k], fmaf(w1[k], s1[k], fmaf(w2[k], s2[k], w3[k] * x[k]))));
            s0[k] = s1[k];
            s1[k] = s2[k];
            s2[k] = x[k];
        }
        uint2 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        op[0] = __floats2bfloat162_rn(y[0], y[1]);
        op[1] = __floats2bfloat162_rn(y[2], y[3]);
        *reinterpret_cast<uint2*>(conv_out + (size_t)tok * Qwen4Config::GDN_CONV_DIM + c0) = out_u;

        u_s0 = u_s1;
        u_s1 = u_s2;
        u_s2 = u_x;
        if (!commit_inplace && conv_inter != nullptr) {
            *reinterpret_cast<uint2*>(conv_inter + ((size_t)b * q_len + qi) * Qwen4Config::GDN_CONV_DIM + c0) = u_x;
        }
    }

    if (commit_inplace) {
        *st0_p = u_s0;
        *st1_p = u_s1;
        *st2_p = u_s2;
    }
}

// ============================================================================
// 2. Recurrent Decode / Spec-Verify Kernel (FP32 ssm_states [num_slots, 32, 128, 128])
//    Grid: (128, B) -> 32 V-heads x 4 quarters of V (32 V-rows/CTA)
//    Block: 128 threads = 32 V-rows x 4 K-lanes (32 FP32 state elems/thread = 8 float4!)
//    1-sync parallel-warp prep for q_len <= 8 (all 4 warps prep q,k,g,beta simultaneously!)
// ============================================================================
__global__ void qwen4_gdn_recurrent_decode_verify_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [B * q_len, 8192]
    const __nv_bfloat16* __restrict__ ba,       // [B * q_len, 64]
    const float* __restrict__ A_log,            // [32]
    const float* __restrict__ dt_bias,          // [32]
    float* __restrict__ ssm_states,             // [num_slots, 32, 128, 128] FP32
    const int32_t* __restrict__ state_slots,    // [B]
    __nv_bfloat16* __restrict__ out,            // [B * q_len, 32, 128]
    int B,
    int q_len,
    bool commit_inplace
) {
    int hv = blockIdx.x >> 2;      // 0..31
    int v_qtr = blockIdx.x & 3;    // 0..3
    int b = blockIdx.y;
    if (b >= B) return;

    int hk = hv >> 1;              // 0..15 (GQA 2:1)
    int tid = threadIdx.x;
    int wid = tid >> 5;            // 0..3
    int lane = tid & 31;           // 0..31
    int v_local = tid >> 2;        // 0..31
    int v_row = v_qtr * 32 + v_local;
    int lane_k = tid & 3;          // 0..3 -> k = lane_k*32 .. lane_k*32+31

    int slot = state_slots[b];
    float* st_row = ssm_states + (((size_t)slot * 32 + hv) * 128 + v_row) * 128 + lane_k * 32;

    float h[32];
    const float4* st4 = reinterpret_cast<const float4*>(st_row);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 fv = st4[i];
        h[i * 4 + 0] = fv.x;
        h[i * 4 + 1] = fv.y;
        h[i * 4 + 2] = fv.z;
        h[i * 4 + 3] = fv.w;
    }

    __shared__ __align__(16) float s_q[8][128];
    __shared__ __align__(16) float s_k[8][128];
    __shared__ float s_exp_g[8];
    __shared__ float s_beta[8];

    float neg_exp_a = -expf(A_log[hv]);
    float dt_bias_val = dt_bias[hv];
    constexpr float Q_SCALE = 0.08838834764831845f; // 128^-0.5

    for (int q0 = 0; q0 < q_len; q0 += 8) {
        int qn = min(8, q_len - q0);

        // All 4 warps prepare up to 8 steps' normalized q, k, exp_g, beta IN PARALLEL!
        for (int s = wid; s < qn; s += 4) {
            int tok = b * q_len + q0 + s;
            const __nv_bfloat16* row_qkv = conv_out + (size_t)tok * Qwen4Config::GDN_CONV_DIM;
            uint2 qu = __ldg(reinterpret_cast<const uint2*>(row_qkv + hk * 128 + lane * 4));
            uint2 ku = __ldg(reinterpret_cast<const uint2*>(row_qkv + 2048 + hk * 128 + lane * 4));
            const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(&qu);
            const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 q0f = __bfloat1622float2(qp2[0]), q1f = __bfloat1622float2(qp2[1]);
            float2 k0f = __bfloat1622float2(kp2[0]), k1f = __bfloat1622float2(kp2[1]);
            float qss = q0f.x * q0f.x + q0f.y * q0f.y + q1f.x * q1f.x + q1f.y * q1f.y;
            float kss = k0f.x * k0f.x + k0f.y * k0f.y + k1f.x * k1f.x + k1f.y * k1f.y;
            float q_inv = rsqrtf(warp_sum(qss) + 1e-6f) * Q_SCALE;
            float k_inv = rsqrtf(warp_sum(kss) + 1e-6f);
            *reinterpret_cast<float4*>(&s_q[s][lane * 4]) = make_float4(q0f.x * q_inv, q0f.y * q_inv, q1f.x * q_inv, q1f.y * q_inv);
            *reinterpret_cast<float4*>(&s_k[s][lane * 4]) = make_float4(k0f.x * k_inv, k0f.y * k_inv, k1f.x * k_inv, k1f.y * k_inv);
            if (lane == 0) {
                float bv = __bfloat162float(ba[(size_t)tok * 64 + hv]);
                float av = __bfloat162float(ba[(size_t)tok * 64 + 32 + hv]);
                float g = neg_exp_a * softplus_f(av + dt_bias_val);
                s_exp_g[s] = expf(g);
                s_beta[s] = sigmoid_f(bv);
            }
        }
        __syncthreads();

        // ZERO __syncthreads() across all steps in this 8-step wave!
        for (int s = 0; s < qn; ++s) {
            int tok = b * q_len + q0 + s;
            float exp_g = s_exp_g[s];
            float beta = s_beta[s];
            float v_val = __bfloat162float(__ldg(&conv_out[(size_t)tok * Qwen4Config::GDN_CONV_DIM + 4096 + hv * 128 + v_row]));

            float dot_k = 0.0f;
            const float4* sk4 = reinterpret_cast<const float4*>(s_k[s] + lane_k * 32);
            const float4* sq4 = reinterpret_cast<const float4*>(s_q[s] + lane_k * 32);
            float4 k_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 kv = sk4[i];
                k_reg[i] = kv;
                h[i * 4 + 0] *= exp_g; h[i * 4 + 1] *= exp_g;
                h[i * 4 + 2] *= exp_g; h[i * 4 + 3] *= exp_g;
                dot_k += h[i * 4 + 0] * kv.x + h[i * 4 + 1] * kv.y +
                         h[i * 4 + 2] * kv.z + h[i * 4 + 3] * kv.w;
            }
            dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 1);
            dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 2);

            float delta = (v_val - dot_k) * beta;
            float dot_q = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 kv = k_reg[i];
                float4 qv = sq4[i];
                h[i * 4 + 0] = fmaf(delta, kv.x, h[i * 4 + 0]);
                h[i * 4 + 1] = fmaf(delta, kv.y, h[i * 4 + 1]);
                h[i * 4 + 2] = fmaf(delta, kv.z, h[i * 4 + 2]);
                h[i * 4 + 3] = fmaf(delta, kv.w, h[i * 4 + 3]);
                dot_q += h[i * 4 + 0] * qv.x + h[i * 4 + 1] * qv.y +
                         h[i * 4 + 2] * qv.z + h[i * 4 + 3] * qv.w;
            }
            dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 1);
            dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 2);

            if (lane_k == 0) {
                out[((size_t)tok * 32 + hv) * 128 + v_row] = __float2bfloat16(dot_q);
            }
        }
        if (q0 + 8 < q_len) __syncthreads();
    }

    if (commit_inplace) {
        float4* dst4 = reinterpret_cast<float4*>(st_row);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst4[i] = make_float4(h[i * 4 + 0], h[i * 4 + 1], h[i * 4 + 2], h[i * 4 + 3]);
        }
    }
}

// ============================================================================
// 3. Single-Launch Replay-Commit Across All 30 GDN Layers (FP32 SSM + BF16 Conv)
// ============================================================================
__global__ void qwen4_gdn_commit_replay_ssm_kernel(
    float* const* __restrict__ ssm_states_ptrs,
    const __nv_bfloat16* const* __restrict__ conv_out_ptrs,
    const __nv_bfloat16* const* __restrict__ ba_ptrs,
    const float* const* __restrict__ A_log_ptrs,
    const float* const* __restrict__ dt_bias_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int hv = blockIdx.x >> 1;      // 0..31
    int v_half = blockIdx.x & 1;   // 0..1
    int layer_gdn = blockIdx.y;    // 0..29
    int b = blockIdx.z;
    if (b >= B) return;

    int steps = commit_lens[b];
    if (steps <= 0) return;
    if (steps > q_len) steps = q_len;

    int hk = hv >> 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;            // 0..7
    int lane = tid & 31;           // 0..31
    int v_local = tid >> 2;        // 0..63
    int v_row = v_half * 64 + v_local;
    int lane_k = tid & 3;
    int k_off = lane_k * 32;

    int slot = state_slots[b];
    float* st_row = ssm_states_ptrs[layer_gdn] + (((size_t)slot * 32 + hv) * 128 + v_row) * 128 + k_off;
    const __nv_bfloat16* conv_out = conv_out_ptrs[layer_gdn];
    const __nv_bfloat16* ba = ba_ptrs[layer_gdn];
    float neg_exp_a = -expf(A_log_ptrs[layer_gdn][hv]);
    float dt_bias_val = dt_bias_ptrs[layer_gdn][hv];

    float h[32];
    const float4* st4 = reinterpret_cast<const float4*>(st_row);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 fv = st4[i];
        h[i * 4 + 0] = fv.x; h[i * 4 + 1] = fv.y; h[i * 4 + 2] = fv.z; h[i * 4 + 3] = fv.w;
    }

    __shared__ __align__(16) float s_k[8][128];
    __shared__ float s_exp_g[8];
    __shared__ float s_beta[8];

    for (int q0 = 0; q0 < steps; q0 += 8) {
        int qn = min(8, steps - q0);

        if (wid < qn) {
            int tok = b * q_len + q0 + wid;
            const __nv_bfloat16* row_qkv = conv_out + (size_t)tok * Qwen4Config::GDN_CONV_DIM;
            uint2 ku = __ldg(reinterpret_cast<const uint2*>(row_qkv + 2048 + hk * 128 + lane * 4));
            const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 k0 = __bfloat1622float2(kp2[0]), k1 = __bfloat1622float2(kp2[1]);
            float kss = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
            float k_inv = rsqrtf(warp_sum(kss) + 1e-6f);
            *reinterpret_cast<float4*>(&s_k[wid][lane * 4]) = make_float4(k0.x * k_inv, k0.y * k_inv, k1.x * k_inv, k1.y * k_inv);
            if (lane == 0) {
                float bv = __bfloat162float(ba[(size_t)tok * 64 + hv]);
                float av = __bfloat162float(ba[(size_t)tok * 64 + 32 + hv]);
                float g = neg_exp_a * softplus_f(av + dt_bias_val);
                s_exp_g[wid] = expf(g);
                s_beta[wid] = sigmoid_f(bv);
            }
        }
        __syncthreads();

        for (int s = 0; s < qn; ++s) {
            int tok = b * q_len + q0 + s;
            float exp_g = s_exp_g[s];
            float beta = s_beta[s];
            float v_val = __bfloat162float(__ldg(&conv_out[(size_t)tok * Qwen4Config::GDN_CONV_DIM + 4096 + hv * 128 + v_row]));

            float dot_k = 0.0f;
            const float4* sk4 = reinterpret_cast<const float4*>(s_k[s] + k_off);
            float4 k_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 kv = sk4[i];
                k_reg[i] = kv;
                h[i * 4 + 0] *= exp_g; h[i * 4 + 1] *= exp_g;
                h[i * 4 + 2] *= exp_g; h[i * 4 + 3] *= exp_g;
                dot_k += h[i * 4 + 0] * kv.x + h[i * 4 + 1] * kv.y +
                         h[i * 4 + 2] * kv.z + h[i * 4 + 3] * kv.w;
            }
            dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 1);
            dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 2);

            float delta = (v_val - dot_k) * beta;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 kv = k_reg[i];
                h[i * 4 + 0] = fmaf(delta, kv.x, h[i * 4 + 0]);
                h[i * 4 + 1] = fmaf(delta, kv.y, h[i * 4 + 1]);
                h[i * 4 + 2] = fmaf(delta, kv.z, h[i * 4 + 2]);
                h[i * 4 + 3] = fmaf(delta, kv.w, h[i * 4 + 3]);
            }
        }
        if (q0 + 8 < steps) __syncthreads();
    }

    float4* dst4 = reinterpret_cast<float4*>(st_row);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst4[i] = make_float4(h[i * 4 + 0], h[i * 4 + 1], h[i * 4 + 2], h[i * 4 + 3]);
    }
}

__global__ void qwen4_gdn_commit_conv_states_kernel(
    __nv_bfloat16* const* __restrict__ conv_states_ptrs,
    __nv_bfloat16* const* __restrict__ conv_inter_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int layer_gdn = blockIdx.x;
    int b = blockIdx.y;
    if (b >= B) return;
    int slot = state_slots[b];
    int steps = commit_lens[b];
    if (steps <= 0) steps = 1;
    if (steps > q_len) steps = q_len;

    constexpr size_t ROW_VEC = Qwen4Config::GDN_CONV_DIM / 8; // 1024 uint4s per 8192-BF16 row
    const __nv_bfloat16* inter_b = conv_inter_ptrs[layer_gdn] + ((size_t)b * q_len) * Qwen4Config::GDN_CONV_DIM;
    __nv_bfloat16* st_base = conv_states_ptrs[layer_gdn] + (size_t)slot * (Qwen4Config::GDN_CONV_DIM * 3ULL);
    uint4* st0 = reinterpret_cast<uint4*>(st_base);
    uint4* st1 = reinterpret_cast<uint4*>(st_base + Qwen4Config::GDN_CONV_DIM);
    uint4* st2 = reinterpret_cast<uint4*>(st_base + 2ULL * Qwen4Config::GDN_CONV_DIM);

    const uint4* x_m1 = reinterpret_cast<const uint4*>(inter_b + (size_t)(steps - 1) * Qwen4Config::GDN_CONV_DIM);
    const uint4* x_m2 = (steps >= 2) ? reinterpret_cast<const uint4*>(inter_b + (size_t)(steps - 2) * Qwen4Config::GDN_CONV_DIM) : nullptr;
    const uint4* x_m3 = (steps >= 3) ? reinterpret_cast<const uint4*>(inter_b + (size_t)(steps - 3) * Qwen4Config::GDN_CONV_DIM) : nullptr;

    for (size_t i = threadIdx.x; i < ROW_VEC; i += blockDim.x) {
        uint4 n2 = x_m1[i];
        uint4 n1, n0;
        if (steps >= 3) {
            n1 = x_m2[i];
            n0 = x_m3[i];
        } else if (steps == 2) {
            n1 = x_m2[i];
            n0 = st2[i];
        } else {
            n1 = st2[i];
            n0 = st1[i];
        }
        st0[i] = n0;
        st1[i] = n1;
        st2[i] = n2;
    }
}

// ============================================================================
// 4. Tensor Core Chunk-64 WY Prefill / Extend (sm_80 mma.m16n8k16 + ldmatrix!)
// ============================================================================
__device__ __forceinline__ void tc_gemm_16x64x128_nt(
    const __nv_bfloat16 (*sA)[128], int a_row_base,
    const __nv_bfloat16 (*sB)[128],
    float acc[8][4], int lane
) {
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int ld_a_row = a_row_base + (lane & 15);
    int ld_a_half = (lane >> 4) & 1;
    int ld_b_row = lane & 7;
    int ld_b_half = (lane >> 3) & 1;
    int ld_b_nt = lane >> 4;

    #pragma unroll 4
    for (int kk = 0; kk < 128; kk += 16) {
        int ch_base = kk >> 3;
        uint32_t a0, a1, a2, a3;
        uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][gdn_swz128(ld_a_row, ch_base + ld_a_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));

        #pragma unroll
        for (int bgrp = 0; bgrp < 4; ++bgrp) {
            int br = bgrp * 16 + ld_b_nt * 8 + ld_b_row;
            uint32_t b0, b1, b2, b3;
            uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br][gdn_swz128(br, ch_base + ld_b_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b_addr));
            int n0 = bgrp * 2;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(acc[n0][0]), "+f"(acc[n0][1]), "+f"(acc[n0][2]), "+f"(acc[n0][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(acc[n0 + 1][0]), "+f"(acc[n0 + 1][1]), "+f"(acc[n0 + 1][2]), "+f"(acc[n0 + 1][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
    }
}

__device__ __forceinline__ void tc_gemm_16x128x64_nn_acc(
    const __nv_bfloat16 (*sA)[64], int a_row_base,
    const __nv_bfloat16 (*sB)[128],
    float acc[16][4], int lane
) {
    int ld_a_row = a_row_base + (lane & 15);
    int ld_a_half = (lane >> 4) & 1;

    #pragma unroll
    for (int kk = 0; kk < 64; kk += 32) {
        int ch0 = kk >> 3;
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        uint32_t a0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][gdn_swz64(ld_a_row, ch0 + ld_a_half)]));
        uint32_t a1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][gdn_swz64(ld_a_row, ch0 + 2 + ld_a_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a4), "=r"(a5), "=r"(a6), "=r"(a7) : "r"(a1_addr));

        int br = kk + lane;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            uint32_t b0, b1, b2, b3;
            uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br][gdn_swz128(br, nt)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                         : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b2), "r"(b3));
        }
    }
}

__global__ void qwen4_compute_cu_chunks_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ cu_chunks,
    int B
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int acc = 0;
    cu_chunks[0] = 0;
    for (int i = 0; i < B; ++i) {
        int len = cu_seqlens[i + 1] - cu_seqlens[i];
        int nc = (len + Q4_GDN_CHUNK - 1) / Q4_GDN_CHUNK;
        acc += nc;
        cu_chunks[i + 1] = acc;
    }
}

__global__ void qwen4_gdn_chunk_intra_prep_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ ba,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ g_cum_out,
    __nv_bfloat16* __restrict__ q_norm_out,
    __nv_bfloat16* __restrict__ k_norm_out,
    __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ u_out,
    int B
) {
    int c_idx = blockIdx.x;
    int hv = blockIdx.y; // 0..31
    int b = blockIdx.z;
    if (b >= B) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int seq_len = eos - bos;
    int t0 = c_idx * Q4_GDN_CHUNK;
    if (t0 >= seq_len) return;
    int C = min(Q4_GDN_CHUNK, seq_len - t0);
    int hk = hv >> 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    __shared__ float s_g[Q4_GDN_CHUNK];
    __shared__ float s_beta[Q4_GDN_CHUNK];
    __shared__ __align__(16) __nv_bfloat16 s_kv[Q4_GDN_CHUNK][128];
    __shared__ __align__(16) float s_A[Q4_GDN_CHUNK][Q4_GDN_CHUNK];
    __shared__ __align__(16) __nv_bfloat16 s_T[Q4_GDN_CHUNK][64];

    if (tid < C) {
        int tok = bos + t0 + tid;
        float bv = __bfloat162float(ba[(size_t)tok * 64 + hv]);
        float av = __bfloat162float(ba[(size_t)tok * 64 + 32 + hv]);
        s_g[tid] = -expf(A_log[hv]) * softplus_f(av + dt_bias[hv]);
        s_beta[tid] = sigmoid_f(bv);
    } else if (tid < Q4_GDN_CHUNK) {
        s_g[tid] = 0.0f;
        s_beta[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            g_cum_out[(size_t)(bos + t0 + i) * 32 + hv] = acc;
        }
    }
    __syncthreads();

    constexpr float Q_SCALE = 0.08838834764831845f;
    bool write_qk = ((hv & 1) == 0);
    for (int i = wid; i < Q4_GDN_CHUNK; i += 4) {
        int ch = lane >> 1;
        int sub = (lane & 1) * 4;
        int sw_col = gdn_swz128(i, ch) + sub;
        if (i < C) {
            int tok = bos + t0 + i;
            const __nv_bfloat16* row = conv_out + (size_t)tok * Qwen4Config::GDN_CONV_DIM;
            const __nv_bfloat16* kp = row + 2048 + hk * 128;
            float kv[4];
            float kss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                kv[j] = __bfloat162float(kp[lane * 4 + j]);
                kss += kv[j] * kv[j];
            }
            float k_inv = rsqrtf(warp_sum(kss) + 1e-6f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat16 kn = __float2bfloat16(kv[j] * k_inv);
                s_kv[i][sw_col + j] = kn;
                if (write_qk) k_norm_out[((size_t)tok * 16 + hk) * 128 + lane * 4 + j] = kn;
            }
            if (write_qk) {
                const __nv_bfloat16* qp = row + hk * 128;
                float qv[4];
                float qss = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    qv[j] = __bfloat162float(qp[lane * 4 + j]);
                    qss += qv[j] * qv[j];
                }
                float q_inv = rsqrtf(warp_sum(qss) + 1e-6f) * Q_SCALE;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q_norm_out[((size_t)tok * 16 + hk) * 128 + lane * 4 + j] = __float2bfloat16(qv[j] * q_inv);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_kv[i][sw_col + j] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    float kk_acc[8][4];
    tc_gemm_16x64x128_nt(s_kv, wid * 16, s_kv, kk_acc, lane);
    int r0 = wid * 16 + g, r1 = r0 + 8;
    float b0 = s_beta[r0], g0 = s_g[r0];
    float b1 = s_beta[r1], g1 = s_g[r1];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
        auto setA = [&](int r, int c, float br, float gr, float dot) {
            if (r < C && c < r) s_A[r][c] = br * expf(fminf(gr - s_g[c], 0.0f)) * dot;
            else s_A[r][c] = (r == c) ? 1.0f : 0.0f;
        };
        setA(r0, c0, b0, g0, kk_acc[nt][0]);
        setA(r0, c1, b0, g0, kk_acc[nt][1]);
        setA(r1, c0, b1, g1, kk_acc[nt][2]);
        setA(r1, c1, b1, g1, kk_acc[nt][3]);
    }
    __syncthreads();

    // Exact Block-16 parallel unit lower-triangular inversion (16x16 -> 32x32 -> 64x64):
    // Replaces 126 __syncthreads() scalar loop with 4 warp-parallel diagonal solves + 4 CTA syncs!
    {
        // Step 1: All 4 warps invert their diagonal 16x16 unit-lower-triangular blocks in parallel (0 CTA syncs)
        int b_off = wid * 16;
        if (lane < 16) {
            int j = b_off + lane;
            for (int ii = 1; ii < 16; ++ii) {
                int i = b_off + ii;
                float val = 0.0f;
                if (i < C && lane < ii) {
                    float acc = -s_A[i][j];
                    for (int mm = lane + 1; mm < ii; ++mm) {
                        acc -= s_A[i][b_off + mm] * s_A[b_off + mm][j];
                    }
                    val = acc;
                }
                __syncwarp(0x0000FFFFu);
                if (i < C && lane < ii) {
                    s_A[i][j] = val;
                }
                __syncwarp(0x0000FFFFu);
            }
        }
        __syncthreads();

        // Step 2: Merge 16x16 -> 32x32 in parallel:
        //   pair 0 (warps 0..1): T_10 = -T_11 * A_10 * T_00 (scratch in upper s_A[0..15][16..31])
        //   pair 1 (warps 2..3): T_32 = -T_33 * A_32 * T_22 (scratch in upper s_A[32..47][48..63])
        int pair = wid >> 1;
        int p_tid = tid & 63;
        int c_base = pair * 32;
        int r_base = c_base + 16;
        #pragma unroll
        for (int idx = p_tid; idx < 256; idx += 64) {
            int lr = idx >> 4;
            int lc = idx & 15;
            float sum = 0.0f;
            for (int m = 0; m <= lr; ++m) {
                sum = fmaf(s_A[r_base + lr][r_base + m], s_A[r_base + m][c_base + lc], sum);
            }
            s_A[c_base + lr][r_base + lc] = -sum;
        }
        __syncthreads();

        #pragma unroll
        for (int idx = p_tid; idx < 256; idx += 64) {
            int lr = idx >> 4;
            int lc = idx & 15;
            float sum = 0.0f;
            for (int m = lc; m < 16; ++m) {
                sum = fmaf(s_A[c_base + lr][r_base + m], s_A[c_base + m][c_base + lc], sum);
            }
            s_A[r_base + lr][c_base + lc] = sum;
        }
        __syncthreads();

        // Step 3: Merge 32x32 -> 64x64 across all 128 threads:
        //   T_bl = -T_bot * A_bl * T_top (scratch in upper-right quadrant s_A[0..31][32..63])
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += 128) {
            int lr = idx >> 5;
            int lc = idx & 31;
            float sum = 0.0f;
            for (int m = 0; m <= lr; ++m) {
                sum = fmaf(s_A[32 + lr][32 + m], s_A[32 + m][lc], sum);
            }
            s_A[lr][32 + lc] = -sum;
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 1024; idx += 128) {
            int lr = idx >> 5;
            int lc = idx & 31;
            float sum = 0.0f;
            for (int m = lc; m < 32; ++m) {
                sum = fmaf(s_A[lr][32 + m], s_A[m][lc], sum);
            }
            s_A[32 + lr][lc] = sum;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 64 * 8; idx += 128) {
        int r = idx >> 3;
        int ch = idx & 7;
        int c8 = ch << 3;
        uint4 tv;
        __nv_bfloat162* tp = reinterpret_cast<__nv_bfloat162*>(&tv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col0 = c8 + 2 * j;
            int col1 = col0 + 1;
            float a0 = (col0 <= r) ? s_A[r][col0] : 0.0f;
            float a1 = (col1 <= r) ? s_A[r][col1] : 0.0f;
            tp[j] = __floats2bfloat162_rn(a0, a1);
        }
        *reinterpret_cast<uint4*>(&s_T[r][gdn_swz64(r, ch)]) = tv;
    }
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        float sc = (r < C) ? (s_beta[r] * expf(s_g[r])) : 0.0f;
        uint4 kv = *reinterpret_cast<const uint4*>(&s_kv[r][gdn_swz128(r, ch)]);
        __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(&kv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(kp[j]);
            kp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        }
        *reinterpret_cast<uint4*>(&s_kv[r][gdn_swz128(r, ch)]) = kv;
    }
    __syncthreads();

    float acc128[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) acc128[nt][0] = acc128[nt][1] = acc128[nt][2] = acc128[nt][3] = 0.0f;
    tc_gemm_16x128x64_nn_acc(s_T, wid * 16, s_kv, acc128, lane);
    __syncthreads();

    // Stage w_out in s_kv for 100% coalesced uint4 global stores
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = nt * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&s_kv[r0][c0]) = __floats2bfloat162_rn(acc128[nt][0], acc128[nt][1]);
        *reinterpret_cast<__nv_bfloat162*>(&s_kv[r1][c0]) = __floats2bfloat162_rn(acc128[nt][2], acc128[nt][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < C * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        *reinterpret_cast<uint4*>(w_out + ((size_t)(bos + t0 + r) * 32 + hv) * 128 + (ch << 3)) =
            *reinterpret_cast<const uint4*>(&s_kv[r][ch << 3]);
    }
    __syncthreads();

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        int c8 = ch << 3;
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (r < C) {
            int tok = bos + t0 + r;
            float sc = s_beta[r];
            vv = *reinterpret_cast<const uint4*>(conv_out + (size_t)tok * Qwen4Config::GDN_CONV_DIM + 4096 + hv * 128 + c8);
            __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(vp[j]);
                vp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            }
        }
        *reinterpret_cast<uint4*>(&s_kv[r][gdn_swz128(r, ch)]) = vv;
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) acc128[nt][0] = acc128[nt][1] = acc128[nt][2] = acc128[nt][3] = 0.0f;
    tc_gemm_16x128x64_nn_acc(s_T, wid * 16, s_kv, acc128, lane);
    __syncthreads();

    // Stage u_out in s_kv for 100% coalesced uint4 global stores
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = nt * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&s_kv[r0][c0]) = __floats2bfloat162_rn(acc128[nt][0], acc128[nt][1]);
        *reinterpret_cast<__nv_bfloat162*>(&s_kv[r1][c0]) = __floats2bfloat162_rn(acc128[nt][2], acc128[nt][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < C * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        *reinterpret_cast<uint4*>(u_out + ((size_t)(bos + t0 + r) * 32 + hv) * 128 + (ch << 3)) =
            *reinterpret_cast<const uint4*>(&s_kv[r][ch << 3]);
    }
}

// ============================================================================
// 4b. Warp-Specialized 8-Warp (256-thread) cp.async Pipelined GDN Inter-State
//     - Warps 0..3 (Compute): hold FP32 H[64, 128] in regs, run ONLY TC MMAs + sU-hw
//     - Warps 4..7 (DMA/Prep): overlap h_chunks_out flush, v_new_out flush, k_norm expf
//       scaling, and cp.async prefetch of chunk c+1's w_in & u_in!
//     - Reduces 6 barriers/chunk -> 2 barriers/chunk, zero serialized HBM stalls!
// ============================================================================
struct GdnInterSmem {
    __nv_bfloat16 sH[64][128];     // 16 KB
    __nv_bfloat16 sW[2][64][128];  // 32 KB
    __nv_bfloat16 sK[64][128];     // 16 KB
    __nv_bfloat16 sU[2][64][72];   // 18.432 KB (16B aligned rows)
    __nv_bfloat16 sVN[64][64];     // 8 KB
    float sG[2][64];               // 0.5 KB
};

__global__ void __launch_bounds__(256)
qwen4_gdn_chunk_inter_state_kernel(
    const __nv_bfloat16* __restrict__ k_norm,    // [total_T, 16, 128]
    const __nv_bfloat16* __restrict__ w_in,      // [total_T, 32, 128]
    const __nv_bfloat16* __restrict__ u_in,      // [total_T, 32, 128]
    const float* __restrict__ g_cum,             // [total_T, 32]
    float* __restrict__ ssm_states,              // [num_slots, 32, 128, 128] FP32
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cu_chunks,
    __nv_bfloat16* __restrict__ h_chunks_out,    // [total_chunks, 32, 128, 128]
    __nv_bfloat16* __restrict__ v_new_out,       // [total_T, 32, 128]
    int B
) {
    int hv = blockIdx.x >> 1;      // 0..31
    int v_half = blockIdx.x & 1;   // 0..1
    int v_base = v_half * 64;
    int b = blockIdx.y;
    if (b >= B) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int seq_len = eos - bos;
    if (seq_len <= 0) return;

    int chunk_base = cu_chunks[b];
    int num_chunks = cu_chunks[b + 1] - chunk_base;
    int hk = hv >> 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;            // 0..3 = compute, 4..7 = DMA/prep
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int slot = state_slots[b];
    float* st_base = ssm_states + (((size_t)slot * 32 + hv) * 128 + v_base) * 128;

    extern __shared__ __align__(16) uint8_t smem_bytes[];
    GdnInterSmem& sh = *reinterpret_cast<GdnInterSmem*>(smem_bytes);

    auto issue_wu_prefetch = [&](int stage, int c_idx, int mtid) {
        int ct0 = c_idx * Q4_GDN_CHUNK;
        int cC = min(Q4_GDN_CHUNK, seq_len - ct0);
        if (mtid < Q4_GDN_CHUNK) {
            sh.sG[stage][mtid] = (mtid < cC) ? g_cum[(size_t)(bos + ct0 + mtid) * 32 + hv] : 0.0f;
        }
        #pragma unroll
        for (int idx = mtid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4, ch = idx & 15;
            int safe_r = (r < cC) ? r : 0;
            const void* src = w_in + ((size_t)(bos + ct0 + safe_r) * 32 + hv) * 128 + (ch << 3);
            gdn_cp_async_ca_16(&sh.sW[stage][r][gdn_swz128(r, ch)], src, r < cC);
        }
        #pragma unroll
        for (int idx = mtid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3, ch = idx & 7;
            int safe_r = (r < cC) ? r : 0;
            const void* src = u_in + ((size_t)(bos + ct0 + safe_r) * 32 + hv) * 128 + v_base + (ch << 3);
            gdn_cp_async_ca_16(&sh.sU[stage][r][ch << 3], src, r < cC);
        }
        gdn_cp_async_commit();
    };

    float h_acc[16][4];
    const int r0 = wid * 16 + g;
    const int r1 = r0 + 8;

    // Prologue: Compute warps load FP32 H -> regs & stage sH; Memory warps prefetch chunk 0 (W, U, G)
    if (wid < 4) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + 2 * t;
            float2 f0 = *reinterpret_cast<const float2*>(st_base + (size_t)r0 * 128 + col);
            float2 f1 = *reinterpret_cast<const float2*>(st_base + (size_t)r1 * 128 + col);
            h_acc[nt][0] = f0.x; h_acc[nt][1] = f0.y;
            h_acc[nt][2] = f1.x; h_acc[nt][3] = f1.y;
            *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r0][gdn_swz128(r0, nt) + 2 * t]) = __floats2bfloat162_rn(f0.x, f0.y);
            *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r1][gdn_swz128(r1, nt) + 2 * t]) = __floats2bfloat162_rn(f1.x, f1.y);
        }
    } else {
        issue_wu_prefetch(0, 0, tid - 128);
        gdn_cp_async_wait_all();
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        const int t0 = c * Q4_GDN_CHUNK;
        const int C = min(Q4_GDN_CHUNK, seq_len - t0);

        // --- PHASE 1 ---
        if (wid < 4) {
            float hw[8][4];
            tc_gemm_16x64x128_nt(sh.sH, wid * 16, sh.sW[cur], hw, lane);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                float vn00 = (c0 < C) ? (__bfloat162float(sh.sU[cur][c0][r0]) - hw[nt][0]) : 0.0f;
                float vn10 = (c0 < C) ? (__bfloat162float(sh.sU[cur][c0][r1]) - hw[nt][2]) : 0.0f;
                float vn01 = (c1 < C) ? (__bfloat162float(sh.sU[cur][c1][r0]) - hw[nt][1]) : 0.0f;
                float vn11 = (c1 < C) ? (__bfloat162float(sh.sU[cur][c1][r1]) - hw[nt][3]) : 0.0f;
                sh.sU[cur][c0][r0] = __float2bfloat16(vn00);
                sh.sU[cur][c0][r1] = __float2bfloat16(vn10);
                sh.sU[cur][c1][r0] = __float2bfloat16(vn01);
                sh.sU[cur][c1][r1] = __float2bfloat16(vn11);
                *reinterpret_cast<__nv_bfloat162*>(&sh.sVN[r0][gdn_swz64(r0, nt) + 2 * t]) = __floats2bfloat162_rn(vn00, vn01);
                *reinterpret_cast<__nv_bfloat162*>(&sh.sVN[r1][gdn_swz64(r1, nt) + 2 * t]) = __floats2bfloat162_rn(vn10, vn11);
            }
        } else {
            int mtid = tid - 128;
            // 1) Flush sH -> h_chunks_out[c] concurrently with GEMM 1
            __nv_bfloat16* hc_base = h_chunks_out + ((((size_t)(chunk_base + c) * 32 + hv) * 128 + v_base) * 128);
            #pragma unroll
            for (int idx = mtid; idx < 64 * 16; idx += 128) {
                int r = idx >> 4, ch = idx & 15;
                *reinterpret_cast<uint4*>(hc_base + (size_t)r * 128 + (ch << 3)) =
                    *reinterpret_cast<const uint4*>(&sh.sH[r][gdn_swz128(r, ch)]);
            }
            // 2) Load & expf-scale k_norm[c] -> sh.sK concurrently with GEMM 1
            float g_last = sh.sG[cur][C - 1];
            #pragma unroll
            for (int idx = mtid; idx < 64 * 16; idx += 128) {
                int r = idx >> 4, ch = idx & 15;
                uint4 kv = make_uint4(0, 0, 0, 0);
                if (r < C) {
                    float sc = expf(fminf(g_last - sh.sG[cur][r], 0.0f));
                    kv = __ldg(reinterpret_cast<const uint4*>(k_norm + ((size_t)(bos + t0 + r) * 16 + hk) * 128 + (ch << 3)));
                    __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(&kv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(kp[j]);
                        kp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
                    }
                }
                *reinterpret_cast<uint4*>(&sh.sK[r][gdn_swz128(r, ch)]) = kv;
            }
            // 3) Launch async prefetch of chunk c+1's W & U into nxt stage (completes during Phase 2!)
            if (c + 1 < num_chunks) {
                issue_wu_prefetch(nxt, c + 1, mtid);
            }
        }
        __syncthreads();

        // --- PHASE 2 ---
        if (wid < 4) {
            float decay_last = expf(sh.sG[cur][C - 1]);
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                h_acc[nt][0] *= decay_last; h_acc[nt][1] *= decay_last;
                h_acc[nt][2] *= decay_last; h_acc[nt][3] *= decay_last;
            }
            tc_gemm_16x128x64_nn_acc(sh.sVN, wid * 16, sh.sK, h_acc, lane);
            if (c + 1 < num_chunks) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r0][gdn_swz128(r0, nt) + 2 * t]) =
                        __floats2bfloat162_rn(h_acc[nt][0], h_acc[nt][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r1][gdn_swz128(r1, nt) + 2 * t]) =
                        __floats2bfloat162_rn(h_acc[nt][2], h_acc[nt][3]);
                }
            }
        } else {
            int mtid = tid - 128;
            // 1) Flush sU[cur] (v_new) -> v_new_out[c] concurrently with GEMM 2
            for (int idx = mtid; idx < C * 8; idx += 128) {
                int r = idx >> 3, ch = idx & 7;
                *reinterpret_cast<uint4*>(v_new_out + ((size_t)(bos + t0 + r) * 32 + hv) * 128 + v_base + (ch << 3)) =
                    *reinterpret_cast<const uint4*>(&sh.sU[cur][r][ch << 3]);
            }
            // 2) Ensure chunk c+1's cp.async W & U landed before next iteration
            if (c + 1 < num_chunks) {
                gdn_cp_async_wait_all();
            }
        }
        __syncthreads();
    }

    // Store final FP32 H directly back to FP32 ssm_states!
    if (wid < 4) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + 2 * t;
            *reinterpret_cast<float2*>(st_base + (size_t)r0 * 128 + col) = make_float2(h_acc[nt][0], h_acc[nt][1]);
            *reinterpret_cast<float2*>(st_base + (size_t)r1 * 128 + col) = make_float2(h_acc[nt][2], h_acc[nt][3]);
        }
    }
}

template <bool FUSE_NORM>
__global__ void __launch_bounds__(128)
qwen4_gdn_chunk_output_kernel(
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_new,
    const __nv_bfloat16* __restrict__ h_chunks,
    const float* __restrict__ g_cum,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cu_chunks,
    const __nv_bfloat16* __restrict__ qkvz,   // [total_T, 12288] (nullable unless FUSE_NORM)
    const __nv_bfloat16* __restrict__ norm_w, // [128] (nullable unless FUSE_NORM)
    float norm_eps,
    __nv_bfloat16* __restrict__ out,
    int B
) {
    int c_idx = blockIdx.x;
    int hv = blockIdx.y; // 0..31
    int b = blockIdx.z;
    if (b >= B) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int seq_len = eos - bos;
    int t0 = c_idx * Q4_GDN_CHUNK;
    if (t0 >= seq_len) return;
    int C = min(Q4_GDN_CHUNK, seq_len - t0);
    int chunk_id = cu_chunks[b] + c_idx;
    int hk = hv >> 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = wid * 16 + g, r1 = r0 + 8;

    __shared__ __align__(16) __nv_bfloat16 sQ[64][128];
    __shared__ __align__(16) __nv_bfloat16 sKV[64][128];
    __shared__ __align__(16) __nv_bfloat16 sS[64][64];
    __shared__ float sG[Q4_GDN_CHUNK];
    __shared__ __align__(16) __nv_bfloat16 sWnorm[128];

    if constexpr (FUSE_NORM) {
        if (tid < 16) {
            *reinterpret_cast<uint4*>(&sWnorm[tid * 8]) =
                __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
        }
    }

    if (tid < C) sG[tid] = g_cum[(size_t)(bos + t0 + tid) * 32 + hv];
    else if (tid < Q4_GDN_CHUNK) sG[tid] = 0.0f;

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        uint4 qv = make_uint4(0, 0, 0, 0), kv = make_uint4(0, 0, 0, 0);
        if (r < C) {
            size_t off = ((size_t)(bos + t0 + r) * 16 + hk) * 128 + (ch << 3);
            qv = *reinterpret_cast<const uint4*>(q_norm + off);
            kv = *reinterpret_cast<const uint4*>(k_norm + off);
        }
        *reinterpret_cast<uint4*>(&sQ[r][gdn_swz128(r, ch)]) = qv;
        *reinterpret_cast<uint4*>(&sKV[r][gdn_swz128(r, ch)]) = kv;
    }
    __syncthreads();

    float qk[8][4];
    tc_gemm_16x64x128_nt(sQ, wid * 16, sKV, qk, lane);
    float g0 = sG[r0], g1 = sG[r1];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
        float v00 = (r0 < C && c0 <= r0) ? (qk[nt][0] * expf(fminf(g0 - sG[c0], 0.0f))) : 0.0f;
        float v01 = (r0 < C && c1 <= r0) ? (qk[nt][1] * expf(fminf(g0 - sG[c1], 0.0f))) : 0.0f;
        float v10 = (r1 < C && c0 <= r1) ? (qk[nt][2] * expf(fminf(g1 - sG[c0], 0.0f))) : 0.0f;
        float v11 = (r1 < C && c1 <= r1) ? (qk[nt][3] * expf(fminf(g1 - sG[c1], 0.0f))) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(&sS[r0][gdn_swz64(r0, nt) + 2 * t]) = __floats2bfloat162_rn(v00, v01);
        *reinterpret_cast<__nv_bfloat162*>(&sS[r1][gdn_swz64(r1, nt) + 2 * t]) = __floats2bfloat162_rn(v10, v11);
    }
    __syncthreads();

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        uint4 vv = (r < C)
            ? *reinterpret_cast<const uint4*>(v_new + ((size_t)(bos + t0 + r) * 32 + hv) * 128 + (ch << 3))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sKV[r][gdn_swz128(r, ch)]) = vv;
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    tc_gemm_16x128x64_nn_acc(sS, wid * 16, sKV, o_acc, lane);
    __syncthreads();

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        float sc = (r < C) ? expf(sG[r]) : 0.0f;
        uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r][gdn_swz128(r, ch)]);
        __nv_bfloat162* qp = reinterpret_cast<__nv_bfloat162*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(qp[j]);
            qp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        }
        *reinterpret_cast<uint4*>(&sQ[r][gdn_swz128(r, ch)]) = qv;
    }

    const __nv_bfloat16* h_base = h_chunks + ((size_t)chunk_id * 32 + hv) * 128 * 128;
    for (int v_half = 0; v_half < 2; ++v_half) {
        const __nv_bfloat16* hp = h_base + (size_t)(v_half * 64) * 128;
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4, ch = idx & 15;
            *reinterpret_cast<uint4*>(&sKV[r][gdn_swz128(r, ch)]) =
                *reinterpret_cast<const uint4*>(hp + (size_t)r * 128 + (ch << 3));
        }
        __syncthreads();

        float inter[8][4];
        tc_gemm_16x64x128_nt(sQ, wid * 16, sKV, inter, lane);
        int nt_off = v_half * 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt_off + nt][0] += inter[nt][0];
            o_acc[nt_off + nt][1] += inter[nt][1];
            o_acc[nt_off + nt][2] += inter[nt][2];
            o_acc[nt_off + nt][3] += inter[nt][3];
        }
        __syncthreads();
    }

    if constexpr (FUSE_NORM) {
        // Stage z [C, 128] coalesced into sKV[r][c8]
        for (int idx = tid; idx < C * 16; idx += 128) {
            int r = idx >> 4, ch = idx & 15;
            const __nv_bfloat16* z_src = qkvz + (size_t)(bos + t0 + r) * Qwen4Config::GDN_QKVZ_DIM
                                       + Qwen4Config::GDN_CONV_DIM + hv * 128 + (ch << 3);
            *reinterpret_cast<uint4*>(&sKV[r][ch << 3]) = __ldg(reinterpret_cast<const uint4*>(z_src));
        }

        // Compute exact per-head RMSNorm inverse in registers (4 lanes t=0..3 own all 128 dims!)
        float ss0 = 0.0f, ss1 = 0.0f;
        float ob0[16][2], ob1[16][2];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            ob0[nt][0] = __bfloat162float(__float2bfloat16(o_acc[nt][0]));
            ob0[nt][1] = __bfloat162float(__float2bfloat16(o_acc[nt][1]));
            ob1[nt][0] = __bfloat162float(__float2bfloat16(o_acc[nt][2]));
            ob1[nt][1] = __bfloat162float(__float2bfloat16(o_acc[nt][3]));
            ss0 = fmaf(ob0[nt][0], ob0[nt][0], fmaf(ob0[nt][1], ob0[nt][1], ss0));
            ss1 = fmaf(ob1[nt][0], ob1[nt][0], fmaf(ob1[nt][1], ob1[nt][1], ss1));
        }
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 1);
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 2);
        ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 1);
        ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 2);
        float inv0 = rsqrtf(ss0 * (1.0f / 128.0f) + norm_eps);
        float inv1 = rsqrtf(ss1 * (1.0f / 128.0f) + norm_eps);
        __syncthreads();

        // Apply (o * inv_rms * norm_w) * sigmoid(z) and stage into sQ for coalesced uint4 stores!
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c0 = nt * 8 + 2 * t;
            float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sWnorm[c0]));
            if (r0 < C) {
                float2 zf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sKV[r0][c0]));
                *reinterpret_cast<__nv_bfloat162*>(&sQ[r0][c0]) = __floats2bfloat162_rn(
                    (ob0[nt][0] * inv0 * wf.x) * sigmoid_f(zf.x),
                    (ob0[nt][1] * inv0 * wf.y) * sigmoid_f(zf.y));
            }
            if (r1 < C) {
                float2 zf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sKV[r1][c0]));
                *reinterpret_cast<__nv_bfloat162*>(&sQ[r1][c0]) = __floats2bfloat162_rn(
                    (ob1[nt][0] * inv1 * wf.x) * sigmoid_f(zf.x),
                    (ob1[nt][1] * inv1 * wf.y) * sigmoid_f(zf.y));
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c0 = nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&sQ[r0][c0]) = __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&sQ[r1][c0]) = __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < C * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        *reinterpret_cast<uint4*>(out + ((size_t)(bos + t0 + r) * 32 + hv) * 128 + (ch << 3)) =
            *reinterpret_cast<const uint4*>(&sQ[r][ch << 3]);
    }
}

// ============================================================================
// 5. Plain RMSNorm (NO +1) per 128-dim head, multiplied by SIGMOID(z)!
//    Grid: (32, T), Block: 32 (1 warp per head, 4 dims/lane)
// ============================================================================
__global__ void qwen4_gdn_rmsnorm_sigmoid_gated_kernel(
    const __nv_bfloat16* __restrict__ o,       // [T, 4096]
    const __nv_bfloat16* __restrict__ qkvz,    // [T, 12288] (z starts at 8192)
    const __nv_bfloat16* __restrict__ weight,  // [128]
    __nv_bfloat16* __restrict__ out,           // [T, 4096]
    int T,
    float eps
) {
    int h = blockIdx.x; // 0..31
    int t = blockIdx.y;
    if (t >= T) return;
    int lane = threadIdx.x; // 0..31 -> 4 elements each = 128

    const __nv_bfloat16* o_ptr = o + ((size_t)t * 32 + h) * 128 + lane * 4;
    const __nv_bfloat16* z_ptr = qkvz + (size_t)t * Qwen4Config::GDN_QKVZ_DIM + Qwen4Config::GDN_CONV_DIM + h * 128 + lane * 4;
    const __nv_bfloat16* w_ptr = weight + lane * 4;
    __nv_bfloat16* dst_ptr = out + ((size_t)t * 32 + h) * 128 + lane * 4;

    uint2 ou = *reinterpret_cast<const uint2*>(o_ptr);
    uint2 zu = *reinterpret_cast<const uint2*>(z_ptr);
    uint2 wu = *reinterpret_cast<const uint2*>(w_ptr);
    const __nv_bfloat162* op2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
    const __nv_bfloat162* zp2 = reinterpret_cast<const __nv_bfloat162*>(&zu);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wu);

    float2 o0 = __bfloat1622float2(op2[0]), o1 = __bfloat1622float2(op2[1]);
    float2 z0 = __bfloat1622float2(zp2[0]), z1 = __bfloat1622float2(zp2[1]);
    float2 w0 = __bfloat1622float2(wp2[0]), w1 = __bfloat1622float2(wp2[1]);

    float ss = o0.x * o0.x + o0.y * o0.y + o1.x * o1.x + o1.y * o1.y;
    float inv_rms = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + eps);

    uint2 out_u;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
    dst2[0] = __floats2bfloat162_rn(
        (o0.x * inv_rms * w0.x) * sigmoid_f(z0.x),
        (o0.y * inv_rms * w0.y) * sigmoid_f(z0.y));
    dst2[1] = __floats2bfloat162_rn(
        (o1.x * inv_rms * w1.x) * sigmoid_f(z1.x),
        (o1.y * inv_rms * w1.y) * sigmoid_f(z1.y));
    *reinterpret_cast<uint2*>(dst_ptr) = out_u;
}

} // namespace

void qwen4_gdn_conv1d_prefill_launch(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_states,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    __nv_bfloat16* conv_out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (B <= 0 || total_T <= 0) return;
    constexpr int CH_BLOCKS = Qwen4Config::GDN_CONV_DIM / (256 * 4); // 8
    int max_time_tiles = (total_T + Q4_CONV_BT - 1) / Q4_CONV_BT;
    dim3 grid(CH_BLOCKS, max_time_tiles, B);
    qwen4_gdn_conv1d_prefill_tiled_kernel<<<grid, 256, 0, stream>>>(
        qkvz, conv_w, conv_states, state_slots, cu_seqlens, conv_out, B);
    dim3 g_upd(CH_BLOCKS, B);
    qwen4_gdn_conv1d_update_state_kernel<<<g_upd, 256, 0, stream>>>(
        qkvz, conv_states, state_slots, cu_seqlens, B);
}

void qwen4_gdn_conv1d_decode_verify_launch(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_states,
    __nv_bfloat16* conv_inter,
    const int32_t* state_slots,
    __nv_bfloat16* conv_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    constexpr int THREADS = 32;
    dim3 grid((Qwen4Config::GDN_CONV_DIM / 4 + THREADS - 1) / THREADS, B); // 64 x B CTAs (4 ch/thread uint2!)
    qwen4_gdn_conv1d_decode_verify_kernel<<<grid, THREADS, 0, stream>>>(
        qkvz, conv_w, conv_states, conv_inter, state_slots, conv_out, B, q_len, commit_inplace);
}

void qwen4_gdn_recurrent_decode_verify_launch(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* ba,
    const float* A_log,
    const float* dt_bias,
    float* ssm_states,
    const int32_t* state_slots,
    __nv_bfloat16* out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid(Qwen4Config::GDN_V_HEADS * 4, B); // 128 x B
    qwen4_gdn_recurrent_decode_verify_kernel<<<grid, 128, 0, stream>>>(
        conv_out, ba, A_log, dt_bias, ssm_states, state_slots, out, B, q_len, commit_inplace);
}

void qwen4_gdn_commit_replay_states_launch(
    float* const* ssm_states_ptrs,
    __nv_bfloat16* const* conv_states_ptrs,
    __nv_bfloat16* const* conv_inter_ptrs,
    const __nv_bfloat16* const* conv_out_ptrs,
    const __nv_bfloat16* const* ba_ptrs,
    const float* const* A_log_ptrs,
    const float* const* dt_bias_ptrs,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 g_ssm(Qwen4Config::GDN_V_HEADS * 2, Qwen4Config::NUM_GDN_LAYERS, B); // 64 x 30 x B
    qwen4_gdn_commit_replay_ssm_kernel<<<g_ssm, 256, 0, stream>>>(
        ssm_states_ptrs, conv_out_ptrs, ba_ptrs, A_log_ptrs, dt_bias_ptrs,
        state_slots, commit_lens, B, q_len);
    dim3 g_conv(Qwen4Config::NUM_GDN_LAYERS, B);
    qwen4_gdn_commit_conv_states_kernel<<<g_conv, 256, 0, stream>>>(
        conv_states_ptrs, conv_inter_ptrs, state_slots, commit_lens, B, q_len);
}

void qwen4_gdn_chunked_prefill_launch(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* ba,
    const float* A_log,
    const float* dt_bias,
    float* ssm_states,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    __nv_bfloat16* out,
    Qwen4GdnPrefillWorkspace& ws,
    int B,
    int total_T,
    cudaStream_t stream,
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* norm_w,
    float norm_eps
) {
    if (B <= 0 || total_T <= 0) return;
    static bool inter_attr_set = false;
    constexpr size_t INTER_SMEM = sizeof(GdnInterSmem);
    if (!inter_attr_set) {
        cudaFuncSetAttribute(qwen4_gdn_chunk_inter_state_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)INTER_SMEM);
        inter_attr_set = true;
    }

    qwen4_compute_cu_chunks_kernel<<<1, 1, 0, stream>>>(cu_seqlens, ws.cu_chunks, B);
    int max_chunks = (total_T + Q4_GDN_CHUNK - 1) / Q4_GDN_CHUNK;

    dim3 g6a(max_chunks, Qwen4Config::GDN_V_HEADS, B);
    qwen4_gdn_chunk_intra_prep_kernel<<<g6a, 128, 0, stream>>>(
        conv_out, ba, A_log, dt_bias, cu_seqlens,
        ws.g_cum, ws.q_norm, ws.k_norm, ws.w, ws.u, B);

    dim3 g6b(Qwen4Config::GDN_V_HEADS * 2, B);
    qwen4_gdn_chunk_inter_state_kernel<<<g6b, 256, INTER_SMEM, stream>>>(
        ws.k_norm, ws.w, ws.u, ws.g_cum,
        ssm_states, state_slots, cu_seqlens, ws.cu_chunks,
        ws.h_chunks, ws.v_new, B);

    dim3 g6c(max_chunks, Qwen4Config::GDN_V_HEADS, B);
    if (qkvz != nullptr && norm_w != nullptr) {
        qwen4_gdn_chunk_output_kernel<true><<<g6c, 128, 0, stream>>>(
            ws.q_norm, ws.k_norm, ws.v_new, ws.h_chunks, ws.g_cum,
            cu_seqlens, ws.cu_chunks, qkvz, norm_w, norm_eps, out, B);
    } else {
        qwen4_gdn_chunk_output_kernel<false><<<g6c, 128, 0, stream>>>(
            ws.q_norm, ws.k_norm, ws.v_new, ws.h_chunks, ws.g_cum,
            cu_seqlens, ws.cu_chunks, nullptr, nullptr, norm_eps, out, B);
    }
}

void qwen4_gdn_rmsnorm_sigmoid_gated_launch(
    const __nv_bfloat16* o,
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(Qwen4Config::GDN_V_HEADS, T);
    qwen4_gdn_rmsnorm_sigmoid_gated_kernel<<<grid, 32, 0, stream>>>(o, qkvz, weight, out, T, eps);
}

} // namespace amperegen
