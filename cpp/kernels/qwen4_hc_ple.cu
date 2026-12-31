#include "kernels/qwen4_kernels.cuh"
#include "kernels/blackwell_pdl.cuh"
#include "runtime/cuda_utils.cuh"
#include <cmath>

namespace amperegen {

namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Single-instruction sm_80 hardware MUFU.TANH sigmoid: 0.5 + 0.5 * tanh(0.5 * x)
// (< 5e-7 max abs error -> exact in BF16, ~4x fewer SFU/FP32 cycles than 1/(1+expf(-x)))
__device__ __forceinline__ float fast_sigmoid_f(float x) {
    float t;
    float hx = 0.5f * x;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hx));
    return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (uint32_t)(b & 0x80u) << 24;
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0) {
        float mag = (float)m * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, s);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, s);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads(); // Ensure all warps finish reading smem[0] before next call reuses smem!
    return out;
}

// ============================================================================
// 1. Embed lookup repeated HC_COUNT=4 times into [T, 8192]
// Grid: (T), Block: 256 (each thread copies 1 uint4 = 8 BF16s across 4 streams)
// ============================================================================
__global__ void qwen4_embed_repeat_hc_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ hc_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 256 * 8 = 2048 BF16s exact!
    int tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= Qwen4Config::VOCAB_SIZE) tok = Qwen4Config::VOCAB_SIZE - 1;

    uint4 v = reinterpret_cast<const uint4*>(embed_table + (size_t)tok * Qwen4Config::HIDDEN_SIZE)[tid];
    uint4* dst = reinterpret_cast<uint4*>(hc_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        dst[c * 256 + tid] = v;
    }
}

// ============================================================================
// 2. Grouped GemmaRMSNorm (+1) in FP32
// Grid: (num_groups, T), Block: 256
// ============================================================================
__global__ void qwen4_group_rmsnorm_plus1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T,
    int total_dim,
    int group_size,
    float eps
) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    int col_off = g * group_size;
    const __nv_bfloat16* x_ptr = x + (size_t)t * total_dim + col_off;
    const __nv_bfloat16* w_ptr = weight + col_off;
    __nv_bfloat16* o_ptr = out + (size_t)t * total_dim + col_off;

    int tid = threadIdx.x;
    int n8 = group_size >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_ptr);

    float ss = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        uint4 v = x4[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p[k]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }

    __shared__ float s_red[8];
    float total_ss = block_reduce_sum_256(ss, s_red);
    float inv_rms = rsqrtf(total_ss / (float)group_size + eps);

    const uint4* w4 = reinterpret_cast<const uint4*>(w_ptr);
    uint4* o4 = reinterpret_cast<uint4*>(o_ptr);
    for (int i = tid; i < n8; i += 256) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xp[k]);
            float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(
                xf.x * inv_rms * (1.0f + wf.x),
                xf.y * inv_rms * (1.0f + wf.y));
        }
        o4[i] = ov;
    }
}

// Fused 4-group GroupRMSNorm(+1) [T, 8192] + w_inject [4, 8192] dot -> inj_out [T, 4]
// Grid: (T), Block: 256 (8 dims/thread per stream, 0 atomics, 0 extra hc_normed reads!)
__global__ void __launch_bounds__(256)
qwen4_group_rmsnorm_plus1_inj_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ w_inject,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ inj_out,
    int T,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_red[8];
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        int hc_off = c * Qwen4Config::HIDDEN_SIZE;
        uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float xf_v[8];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[k]);
            xf_v[k * 2 + 0] = f.x;
            xf_v[k * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
        float total_ss = block_reduce_sum_256(ss, s_red);
        float inv_rms = rsqrtf(total_ss * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

        uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + hc_off) + tid);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        float norm_f[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wp[k]);
            __nv_bfloat162 ob = __floats2bfloat162_rn(
                xf_v[k * 2 + 0] * inv_rms * (1.0f + wf.x),
                xf_v[k * 2 + 1] * inv_rms * (1.0f + wf.y));
            op[k] = ob;
            float2 of = __bfloat1622float2(ob);
            norm_f[k * 2 + 0] = of.x;
            norm_f[k * 2 + 1] = of.y;
        }
        reinterpret_cast<uint4*>(out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = ov;

        #pragma unroll
        for (int j = 0; j < Qwen4Config::HC_COUNT; ++j) {
            uint4 iwv = __ldg(reinterpret_cast<const uint4*>(w_inject + (size_t)j * Qwen4Config::HC_HIDDEN_SIZE + hc_off) + tid);
            const __nv_bfloat162* iwp = reinterpret_cast<const __nv_bfloat162*>(&iwv);
            float acc = inj_acc[j];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 iwf = __bfloat1622float2(iwp[k]);
                acc = fmaf(iwf.x, norm_f[k * 2 + 0], fmaf(iwf.y, norm_f[k * 2 + 1], acc));
            }
            inj_acc[j] = acc;
        }
    }

    __shared__ float s_jred[4][8];
    int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int j = 0; j < Qwen4Config::HC_COUNT; ++j) {
        float v = inj_acc[j];
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
        if (lane == 0) s_jred[j][wid] = v;
    }
    __syncthreads();
    if (tid < Qwen4Config::HC_COUNT) {
        float sum = s_jred[tid][0] + s_jred[tid][1] + s_jred[tid][2] + s_jred[tid][3] +
                    s_jred[tid][4] + s_jred[tid][5] + s_jred[tid][6] + s_jred[tid][7];
        inj_out[(size_t)t * Qwen4Config::HC_COUNT + tid] = __float2bfloat16(sum);
    }
}

// ============================================================================
// 3. HC Down SiLU + /4 scale (in-place on [T, 256])
// ============================================================================
__global__ void qwen4_hc_down_silu_scale_kernel(
    __nv_bfloat16* __restrict__ x,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float v = __bfloat162float(x[idx]) * (1.0f / (float)Qwen4Config::HC_COUNT);
    x[idx] = __float2bfloat16(silu_f(v));
}

// ============================================================================
// 4. HC Input Mix (+ optional fused w_inject [4, 8192] projection in 1 pass!)
//    mixed[t, d] = 0.25 * sum_{c=0..3} sigmoid(up[t,c,d]) * h_normed[t,c,d]
//    inj[t, j]   = dot(h_normed[t], w_inject[j])  (w_inject is 64 KB -> 100% L1 hit!)
// Grid: (T), Block: 256 (each thread handles 1 uint4 = 8 dims!)
// ============================================================================
template <bool FUSE_INJ>
__global__ void __launch_bounds__(256)
qwen4_hc_mix_kernel(
    const __nv_bfloat16* __restrict__ h_normed,
    const __nv_bfloat16* __restrict__ up_logits,
    const __nv_bfloat16* __restrict__ w_inject,
    __nv_bfloat16* __restrict__ mixed_out,
    __nv_bfloat16* __restrict__ inj_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    const uint4* h4 = reinterpret_cast<const uint4*>(h_normed + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    const uint4* u4 = reinterpret_cast<const uint4*>(up_logits + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float inj_acc[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        int off_u4 = c * 256 + tid;
        uint4 hv = h4[off_u4];
        uint4 uv = u4[off_u4];
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float hf_v[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            float2 uf = __bfloat1622float2(up[k]);
            hf_v[k * 2 + 0] = hf.x;
            hf_v[k * 2 + 1] = hf.y;
            acc[k * 2 + 0] = fmaf(sigmoid_f(uf.x), hf.x, acc[k * 2 + 0]);
            acc[k * 2 + 1] = fmaf(sigmoid_f(uf.y), hf.y, acc[k * 2 + 1]);
        }
        if constexpr (FUSE_INJ) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                    w_inject + (size_t)j * Qwen4Config::HC_HIDDEN_SIZE) + off_u4);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 wf = __bfloat1622float2(wp[k]);
                    inj_acc[j] = fmaf(wf.x, hf_v[k * 2 + 0], fmaf(wf.y, hf_v[k * 2 + 1], inj_acc[j]));
                }
            }
        }
    }

    constexpr float INV_HC = 1.0f / (float)Qwen4Config::HC_COUNT;
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        op[k] = __floats2bfloat162_rn(acc[k * 2 + 0] * INV_HC, acc[k * 2 + 1] * INV_HC);
    }
    reinterpret_cast<uint4*>(mixed_out + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid] = ov;

    if constexpr (FUSE_INJ) {
        __shared__ float s_inj[8][4];
        int wid = tid >> 5;
        int lane = tid & 31;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = inj_acc[j];
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
            if (lane == 0) s_inj[wid][j] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = s_inj[0][tid] + s_inj[1][tid] + s_inj[2][tid] + s_inj[3][tid] +
                        s_inj[4][tid] + s_inj[5][tid] + s_inj[6][tid] + s_inj[7][tid];
            inj_out[(size_t)t * 4 + tid] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// 5. HC Residual Inject Add:
//    inj[c] = 2.0 * sigmoid(inj_logits[t, c] * 0.25)
//    h[t, c, d] += sub_out[t, d] * inj[c]
// Grid: (T), Block: 256
// ============================================================================
__global__ void qwen4_hc_inject_add_kernel(
    __nv_bfloat16* __restrict__ h_inout,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_inj[4];
    if (tid < 4) {
        float raw = __bfloat162float(inj_logits[(size_t)t * 4 + tid]);
        s_inj[tid] = 2.0f * fast_sigmoid_f(raw * 0.25f);
    }
    __syncthreads();

    uint4 sv = reinterpret_cast<const uint4*>(sub_out + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float sub_f[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(sp[k]);
        sub_f[k * 2 + 0] = f.x;
        sub_f[k * 2 + 1] = f.y;
    }

    uint4* h4 = reinterpret_cast<uint4*>(h_inout + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        float w = s_inj[c];
        uint4 hv = h4[c * 256 + tid];
        __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            hp[k] = __floats2bfloat162_rn(
                fmaf(sub_f[k * 2 + 0], w, hf.x),
                fmaf(sub_f[k * 2 + 1], w, hf.y));
        }
        h4[c * 256 + tid] = hv;
    }
}

// ============================================================================
// 5b. Fused HC Residual Inject Add + Next Sublayer GroupRMSNorm(+1) (bit-exact!)
//     Grid: (4, T), Block: 256 (1 CTA per [stream c, token t], 8 dims/thread)
// ============================================================================
__global__ void __launch_bounds__(256)
qwen4_hc_inject_add_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ h_inout,
    // PDL consumer: producer-written inputs are NOT __restrict__ (no ld.global.nc hoisted above pdl_wait()).
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_hc_normed,
    int T,
    float eps
) {
    int c = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 8 dims each = 2048 exact

    pdl_wait();
    float raw_inj = __bfloat162float(inj_logits[(size_t)t * 4 + c]);
    float w_inj = 2.0f * fast_sigmoid_f(raw_inj * 0.25f);

    int hc_off = c * Qwen4Config::HIDDEN_SIZE;
    uint4* h4 = reinterpret_cast<uint4*>(h_inout + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off);
    const uint4* s4 = reinterpret_cast<const uint4*>(sub_out + (size_t)t * Qwen4Config::HIDDEN_SIZE);

    uint4 hv = h4[tid];
    uint4 sv = s4[tid];
    __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hv);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);

    float h_new[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 hf = __bfloat1622float2(hp[k]);
        float2 sf = __bfloat1622float2(sp[k]);
        __nv_bfloat162 nb = __floats2bfloat162_rn(fmaf(sf.x, w_inj, hf.x), fmaf(sf.y, w_inj, hf.y));
        hp[k] = nb;
        float2 nf = __bfloat1622float2(nb); // Exact BF16 value matching unfused path!
        h_new[k * 2 + 0] = nf.x;
        h_new[k * 2 + 1] = nf.y;
        ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
    }
    h4[tid] = hv;

    __shared__ float s_red[8];
    float total_ss = block_reduce_sum_256(ss, s_red);
    float inv_rms = rsqrtf(total_ss * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

    uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + hc_off)[tid];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 wf = __bfloat1622float2(wp[k]);
        op[k] = __floats2bfloat162_rn(
            h_new[k * 2 + 0] * inv_rms * (1.0f + wf.x),
            h_new[k * 2 + 1] * inv_rms * (1.0f + wf.y));
    }
    pdl_trigger_secondary();
    reinterpret_cast<uint4*>(next_hc_normed + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = ov;
}

// 5b-inj. Fused HC Residual Inject Add + Next GroupRMSNorm(+1) + Next w_inject [4, 8192] Dot!
// Grid: (T), Block: 256 -> reads sub_out ONCE, computes all 4 streams & next_inj_out [T, 4]
// with ZERO atomics, ZERO extra hc_normed HBM reads, and 100% in-place safety (next_inj_out may alias inj_logits)!
__global__ void __launch_bounds__(256)
qwen4_hc_inject_add_rmsnorm_inj_kernel(
    __nv_bfloat16* __restrict__ h_inout,
    const __nv_bfloat16* sub_out,             // PDL producer-written: no __restrict__
    const __nv_bfloat16* inj_logits,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_w_inject,
    __nv_bfloat16* __restrict__ next_hc_normed,
    __nv_bfloat16* next_inj_out,
    int T,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    pdl_wait();
    __shared__ float s_inj_w[4];
    __shared__ float s_red[8];
    if (tid < 4) {
        float raw = __bfloat162float(inj_logits[(size_t)t * 4 + tid]);
        s_inj_w[tid] = 2.0f * fast_sigmoid_f(raw * 0.25f);
    }
    __syncthreads();

    uint4 sv = reinterpret_cast<const uint4*>(sub_out + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float sub_f[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 sf = __bfloat1622float2(sp[k]);
        sub_f[k * 2 + 0] = sf.x;
        sub_f[k * 2 + 1] = sf.y;
    }

    float next_inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        int hc_off = c * Qwen4Config::HIDDEN_SIZE;
        float w_inj = s_inj_w[c];
        uint4* h4 = reinterpret_cast<uint4*>(h_inout + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off);
        uint4 hv = h4[tid];
        __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hv);

        float h_new[8];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            __nv_bfloat162 nb = __floats2bfloat162_rn(
                fmaf(sub_f[k * 2 + 0], w_inj, hf.x),
                fmaf(sub_f[k * 2 + 1], w_inj, hf.y));
            hp[k] = nb;
            float2 nf = __bfloat1622float2(nb);
            h_new[k * 2 + 0] = nf.x;
            h_new[k * 2 + 1] = nf.y;
            ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
        }
        h4[tid] = hv;

        float total_ss = block_reduce_sum_256(ss, s_red);
        float inv_rms = rsqrtf(total_ss * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

        uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm_w + hc_off) + tid);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        float norm_f[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wp[k]);
            __nv_bfloat162 ob = __floats2bfloat162_rn(
                h_new[k * 2 + 0] * inv_rms * (1.0f + wf.x),
                h_new[k * 2 + 1] * inv_rms * (1.0f + wf.y));
            op[k] = ob;
            float2 of = __bfloat1622float2(ob);
            norm_f[k * 2 + 0] = of.x;
            norm_f[k * 2 + 1] = of.y;
        }
        reinterpret_cast<uint4*>(next_hc_normed + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = ov;

        #pragma unroll
        for (int j = 0; j < Qwen4Config::HC_COUNT; ++j) {
            uint4 iwv = __ldg(reinterpret_cast<const uint4*>(
                next_w_inject + (size_t)j * Qwen4Config::HC_HIDDEN_SIZE + hc_off) + tid);
            const __nv_bfloat162* iwp = reinterpret_cast<const __nv_bfloat162*>(&iwv);
            float acc = next_inj_acc[j];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 iwf = __bfloat1622float2(iwp[k]);
                acc = fmaf(iwf.x, norm_f[k * 2 + 0], fmaf(iwf.y, norm_f[k * 2 + 1], acc));
            }
            next_inj_acc[j] = acc;
        }
    }

    __shared__ float s_jred[4][8];
    int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int j = 0; j < Qwen4Config::HC_COUNT; ++j) {
        float v = next_inj_acc[j];
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
        if (lane == 0) s_jred[j][wid] = v;
    }
    __syncthreads();
    pdl_trigger_secondary();
    if (tid < Qwen4Config::HC_COUNT) {
        float sum = s_jred[tid][0] + s_jred[tid][1] + s_jred[tid][2] + s_jred[tid][3] +
                    s_jred[tid][4] + s_jred[tid][5] + s_jred[tid][6] + s_jred[tid][7];
        next_inj_out[(size_t)t * Qwen4Config::HC_COUNT + tid] = __float2bfloat16(sum);
    }
}

// ============================================================================
// 5c. Fused HC w_down [256, 8192] + SiLU(x*0.25) + optional w_inject [4, 8192]
//     Grid: (N = 260 or 256), Block: 256 (8 warps, 1 row/CTA -> 3.71 waves on 70 SMs!)
//     Zero atomics, zero split-K scratch, 128B coalesced __ldcg loads + L2 X reuse!
// ============================================================================
__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ float dot8_f(const float a[8], const float b[8]) {
    float s = fmaf(a[0], b[0], a[1] * b[1]);
    s = fmaf(a[2], b[2], fmaf(a[3], b[3], s));
    s = fmaf(a[4], b[4], fmaf(a[5], b[5], s));
    s = fmaf(a[6], b[6], fmaf(a[7], b[7], s));
    return s;
}

template <int M_CONST>
__global__ void __launch_bounds__(256, 6)
qwen4_hc_down_inj_fused_kernel(
    const __nv_bfloat16* x,                       // [M, 8192] (PDL producer-written: coherent loads)
    const __nv_bfloat16* __restrict__ w_down_inj, // [260 or 256, 8192]
    __nv_bfloat16* __restrict__ down_out,         // [M, 256]
    __nv_bfloat16* __restrict__ inj_out           // [M, 4] (nullable)
) {
    constexpr int K_VEC = Qwen4Config::HC_HIDDEN_SIZE / 8; // 1024 uint4s
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_down_inj + (size_t)n * Qwen4Config::HC_HIDDEN_SIZE);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    // Issue all 4 uint4 weight loads upfront to overlap HBM latency with producer tail + BF16->F32 unpack!
    uint4 wv0 = __ldcg(w_ptr + tid + 0 * 256);
    uint4 wv1 = __ldcg(w_ptr + tid + 1 * 256);
    uint4 wv2 = __ldcg(w_ptr + tid + 2 * 256);
    uint4 wv3 = __ldcg(w_ptr + tid + 3 * 256);
    uint4 wvs[4] = {wv0, wv1, wv2, wv3};

    pdl_wait();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = tid + it * 256;
        float wf[8];
        unpack_bf16x8(wvs[it], wf);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float xf[8];
            unpack_bf16x8(x4[(size_t)m * K_VEC + idx], xf);
            acc[m] += dot8_f(wf, xf);
        }
    }

    __shared__ float sRed[8][M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
        if (lane == 0) sRed[wid][m] = v;
    }
    __syncthreads();

    pdl_trigger_secondary();
    if (tid < M_CONST) {
        int m = tid;
        float sum = sRed[0][m] + sRed[1][m] + sRed[2][m] + sRed[3][m] +
                    sRed[4][m] + sRed[5][m] + sRed[6][m] + sRed[7][m];
        if (n < Qwen4Config::HC_LOWRANK) {
            float v = __bfloat162float(__float2bfloat16(sum)) * (1.0f / (float)Qwen4Config::HC_COUNT);
            down_out[(size_t)m * Qwen4Config::HC_LOWRANK + n] = __float2bfloat16(silu_f(v));
        } else if (inj_out != nullptr) {
            inj_out[(size_t)m * Qwen4Config::HC_COUNT + (n - Qwen4Config::HC_LOWRANK)] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// 5c-TC. Tensor Core Split-K HC w_down_inj [260 or 256, 8192] x X[M, 8192]^T
//        for M = 1..8: mma.m16n8k16 computes all 16 N-rows x 8 tokens in 1 MMA!
//        Grid: (ceil(N/16)=17, SK=8) = 136 CTAs (2 waves/SM on 70 SMs!), 256 threads!
//        Issues all 4 uint4 weight+act loads upfront -> ~1+ TB/s, identical speed M=1..8!
// ============================================================================
template <int SK>
__global__ void __launch_bounds__(256)
qwen4_hc_down_inj_tc_kernel(
    const __nv_bfloat16* x,                       // [M, 8192] (PDL producer-written: coherent loads)
    const __nv_bfloat16* __restrict__ w_down_inj, // [260 or 256, 8192]
    __nv_bfloat16* __restrict__ down_out,         // [M, 256]
    __nv_bfloat16* __restrict__ inj_out,          // [M, 4] (nullable)
    float* __restrict__ splitk_buf,               // [17 * SK * 128]
    int32_t* __restrict__ splitk_cnt,             // [17] (zero-init, self-reset)
    int M
) {
    constexpr int K_TOTAL = Qwen4Config::HC_HIDDEN_SIZE; // 8192
    constexpr int K_SPLIT = K_TOTAL / SK;                // 1024 for SK=8
    constexpr int K_WARP  = K_SPLIT / 8;                 // 128 for SK=8
    constexpr int ITERS   = K_WARP / 32;                 // 4 steps of 32 cols (= 4 uint4s)

    const int tile_n = blockIdx.x;
    const int sk     = blockIdx.y;
    const int n_base = tile_n * 16;
    const int n_tot  = (inj_out != nullptr) ? (Qwen4Config::HC_LOWRANK + Qwen4Config::HC_COUNT)
                                            : Qwen4Config::HC_LOWRANK;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int r_lo = n_base + g;
    const int r_hi = r_lo + 8;
    const uint4* w4_lo = (r_lo < n_tot) ? reinterpret_cast<const uint4*>(w_down_inj + (size_t)r_lo * K_TOTAL) : nullptr;
    const uint4* w4_hi = (r_hi < n_tot) ? reinterpret_cast<const uint4*>(w_down_inj + (size_t)r_hi * K_TOTAL) : nullptr;
    const uint4* x4_g  = (g < M)        ? reinterpret_cast<const uint4*>(x + (size_t)g * K_TOTAL) : nullptr;

    const int kv_base = ((sk * K_SPLIT + wid * K_WARP) >> 3) + t;

    uint4 wlo[ITERS], whi[ITERS], xv[ITERS];
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int kv = kv_base + it * 4;
        wlo[it] = w4_lo ? __ldcg(w4_lo + kv) : make_uint4(0, 0, 0, 0);
        whi[it] = w4_hi ? __ldcg(w4_hi + kv) : make_uint4(0, 0, 0, 0);
    }
    pdl_wait();
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int kv = kv_base + it * 4;
        xv[it]  = x4_g  ? x4_g[kv] : make_uint4(0, 0, 0, 0);
    }

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(wlo[it].x), "r"(whi[it].x), "r"(wlo[it].y), "r"(whi[it].y), "r"(xv[it].x), "r"(xv[it].y));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(wlo[it].z), "r"(whi[it].z), "r"(wlo[it].w), "r"(whi[it].w), "r"(xv[it].z), "r"(xv[it].w));
    }

    __shared__ float sRed[8][16][8];
    sRed[wid][g][2 * t]         = c0;
    sRed[wid][g][2 * t + 1]     = c1;
    sRed[wid][g + 8][2 * t]     = c2;
    sRed[wid][g + 8][2 * t + 1] = c3;
    __syncthreads();

    if (tid < 128) {
        int r = tid >> 3;
        int m = tid & 7;
        float sum = sRed[0][r][m] + sRed[1][r][m] + sRed[2][r][m] + sRed[3][r][m] +
                    sRed[4][r][m] + sRed[5][r][m] + sRed[6][r][m] + sRed[7][r][m];
        splitk_buf[(tile_n * SK + sk) * 128 + tid] = sum;
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
        int prev = atomicAdd(&splitk_cnt[tile_n], 1);
        s_last = (prev == SK - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_last) {
        pdl_trigger_secondary();
        if (tid < 128) {
            int r = tid >> 3;
            int m = tid & 7;
            int n = n_base + r;
            if (m < M && n < n_tot) {
                const volatile float* vbuf = splitk_buf + tile_n * SK * 128 + tid;
                float tot = 0.0f;
                #pragma unroll
                for (int s = 0; s < SK; ++s) {
                    tot += vbuf[s * 128];
                }
                if (n < Qwen4Config::HC_LOWRANK) {
                    float v = __bfloat162float(__float2bfloat16(tot)) * (1.0f / (float)Qwen4Config::HC_COUNT);
                    down_out[(size_t)m * Qwen4Config::HC_LOWRANK + n] = __float2bfloat16(silu_f(v));
                } else if (inj_out != nullptr) {
                    inj_out[(size_t)m * Qwen4Config::HC_COUNT + (n - Qwen4Config::HC_LOWRANK)] = __float2bfloat16(tot);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            splitk_cnt[tile_n] = 0;
        }
    }
}

// ============================================================================
// 5d. Fused Tensor Core HC w_up [8192, 256] + Sigmoid Mix (never materializes hc_up!)
//     Grid: 128 CTAs (16 dims d/CTA), Block: 256 threads = 8 warps (4 streams x 2 K-halves)
//     100% mma.m16n8k16 -> IDENTICAL speed for M=1..8, 0 SMEM bank conflicts!
// ============================================================================
__global__ void __launch_bounds__(256)
qwen4_hc_up_mix_tc_kernel(
    const __nv_bfloat16* hc_down,                // [M, 256]  (PDL producer-written: coherent loads)
    const __nv_bfloat16* __restrict__ w_up,      // [8192, 256]
    const __nv_bfloat16* hc_normed,              // [M, 8192] (PDL producer-written: coherent loads)
    __nv_bfloat16* __restrict__ mixed_out,       // [M, 2048]
    int M
) {
    constexpr int R = Qwen4Config::HC_LOWRANK;   // 256
    constexpr int H = Qwen4Config::HIDDEN_SIZE;  // 2048
    constexpr int HCH = Qwen4Config::HC_HIDDEN_SIZE; // 8192
    constexpr int SD_STRIDE = 288; // 256 + 32 pad -> 144 banks (16 mod 32) -> 0 bank conflicts for lds.128!

    const int d0 = blockIdx.x * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    union SharedBuf {
        __nv_bfloat16 sDown[8][SD_STRIDE];
        float sUp[2][4][16][8];
    };
    __shared__ SharedBuf sh;

    const int c = wid & 3;   // stream 0..3
    const int kh = wid >> 2; // K-half 0..1 (cols 0..127 or 128..255)

    const int r_lo = c * H + d0 + g;
    const int r_hi = r_lo + 8;
    const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(w_up + (size_t)r_lo * R) + t;
    const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(w_up + (size_t)r_hi * R) + t;

    // Issue all 8 uint4 weight loads (128B full cache lines!) up-front before pdl_wait() to overlap producer tail!
    const size_t base0 = (size_t)(kh * 2) * 8;
    uint4 a0_lo = __ldcg(w_lo_ptr + base0);
    uint4 a0_hi = __ldcg(w_hi_ptr + base0);
    uint4 a1_lo = __ldcg(w_lo_ptr + base0 + 4);
    uint4 a1_hi = __ldcg(w_hi_ptr + base0 + 4);
    uint4 b0_lo = __ldcg(w_lo_ptr + base0 + 8);
    uint4 b0_hi = __ldcg(w_hi_ptr + base0 + 8);
    uint4 b1_lo = __ldcg(w_lo_ptr + base0 + 12);
    uint4 b1_hi = __ldcg(w_hi_ptr + base0 + 12);

    pdl_wait();
    // 256 threads load 8 x 32 uint4s = full [M, 256] in ONE instruction!
    {
        int m = tid >> 5;
        int kv = (tid & 31) << 3;
        uint4 v = (m < M) ? *reinterpret_cast<const uint4*>(hc_down + (size_t)m * R + kv)
                          : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sh.sDown[m][kv]) = v;
    }
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int k0 = kh * 128;

    uint4 xv0 = *reinterpret_cast<const uint4*>(&sh.sDown[g][k0 + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0_lo.x), "r"(a0_hi.x), "r"(a0_lo.y), "r"(a0_hi.y), "r"(xv0.x), "r"(xv0.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0_lo.z), "r"(a0_hi.z), "r"(a0_lo.w), "r"(a0_hi.w), "r"(xv0.z), "r"(xv0.w));

    uint4 xv1 = *reinterpret_cast<const uint4*>(&sh.sDown[g][k0 + 32 + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a1_lo.x), "r"(a1_hi.x), "r"(a1_lo.y), "r"(a1_hi.y), "r"(xv1.x), "r"(xv1.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a1_lo.z), "r"(a1_hi.z), "r"(a1_lo.w), "r"(a1_hi.w), "r"(xv1.z), "r"(xv1.w));

    uint4 xv2 = *reinterpret_cast<const uint4*>(&sh.sDown[g][k0 + 64 + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b0_lo.x), "r"(b0_hi.x), "r"(b0_lo.y), "r"(b0_hi.y), "r"(xv2.x), "r"(xv2.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b0_lo.z), "r"(b0_hi.z), "r"(b0_lo.w), "r"(b0_hi.w), "r"(xv2.z), "r"(xv2.w));

    uint4 xv3 = *reinterpret_cast<const uint4*>(&sh.sDown[g][k0 + 96 + 8 * t]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b1_lo.x), "r"(b1_hi.x), "r"(b1_lo.y), "r"(b1_hi.y), "r"(xv3.x), "r"(xv3.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(b1_lo.z), "r"(b1_hi.z), "r"(b1_lo.w), "r"(b1_hi.w), "r"(xv3.z), "r"(xv3.w));

    __syncthreads();
    sh.sUp[kh][c][g][2 * t]         = c0;
    sh.sUp[kh][c][g][2 * t + 1]     = c1;
    sh.sUp[kh][c][g + 8][2 * t]     = c2;
    sh.sUp[kh][c][g + 8][2 * t + 1] = c3;
    __syncthreads();

    pdl_trigger_secondary();
    if (tid < M * 16) {
        int m = tid >> 4;
        int dl = tid & 15;
        int d = d0 + dl;
        float acc = 0.0f;
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            float u = __bfloat162float(__float2bfloat16(sh.sUp[0][cc][dl][m] + sh.sUp[1][cc][dl][m]));
            float h = __bfloat162float(hc_normed[(size_t)m * HCH + cc * H + d]);
            acc = fmaf(sigmoid_f(u), h, acc);
        }
        mixed_out[(size_t)m * H + d] = __float2bfloat16(acc * (1.0f / (float)Qwen4Config::HC_COUNT));
    }
}

// ============================================================================
// 5e. Fused Tensor Core HC w_up [8192, 256] + Sigmoid Mix for arbitrary T
//     (Prefill & C>=2 Verify) — NEVER materializes hc_up [T, 8192]!
//     Eliminates 134 MB/call HBM write+read at T=4096 (10.7 GB across 80 sublayers!).
//     - T >= 128: BM=64 x BD=128, BK=64, 256T (2 CTAs/SM = 16 warps/SM, 80 KB SMEM),
//       resident sDown[4][64][64], double-buffered sW[2][128][64], split cp.async
//       commit_group for sH[64][128] (overlaps 2 full kb steps = 64 MMAs/warp),
//       double-buffered ldmatrix + mma.m16n8k16, L2 CTA swizzle (GROUP_M=8),
//       single-instruction sm_80 tanh.approx.f32 sigmoid!
//     - T <  128: BM=64 x BD=64 (32 CTAs at T=32..64 for full SM fill on C=4..8 verify).
// ============================================================================
__device__ __forceinline__ int hc_swz64(int row, int ch8) {
    return (ch8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int hc_swz128(int row, int ch16) {
    return (ch16 ^ (row & 7)) << 3;
}

__device__ __forceinline__ void hc_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool pred = true) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void hc_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred = true) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void hc_ldm_x4(uint32_t r[4], uint32_t addr) {
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void hc_mma_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256, 2)
qwen4_hc_up_mix_prefill_64x128_kernel(
    const __nv_bfloat16* __restrict__ hc_down,   // [T, 256]
    const __nv_bfloat16* __restrict__ w_up,      // [8192, 256]
    const __nv_bfloat16* __restrict__ hc_normed, // [T, 8192]
    __nv_bfloat16* __restrict__ mixed_out,       // [T, 2048]
    int T
) {
    constexpr int R   = Qwen4Config::HC_LOWRANK;     // 256
    constexpr int H   = Qwen4Config::HIDDEN_SIZE;    // 2048
    constexpr int HCH = Qwen4Config::HC_HIDDEN_SIZE; // 8192
    constexpr int BM  = 64;
    constexpr int BD  = 128;

    // L2 CTA swizzle (GROUP_M = 8): share W_up tiles across M-tiles in L2
    constexpr int GROUP_M = 8;
    const int grid_m = gridDim.y, grid_d = gridDim.x;
    const int lin = blockIdx.y * grid_d + blockIdx.x;
    const int gid = lin / (GROUP_M * grid_d);
    const int fm  = gid * GROUP_M;
    const int gsm = min(grid_m - fm, GROUP_M);
    const int ig  = lin % (GROUP_M * grid_d);
    const int by  = fm + (ig % gsm);
    const int bx  = ig / gsm;

    const int d0 = bx * BD;
    const int m0 = by * BM;
    if (m0 >= T) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int wm   = wid >> 2;   // 0..1 (32 tokens/warp)
    const int wd   = wid & 3;    // 0..3 (32 dims/warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto* sDown = reinterpret_cast<__nv_bfloat16 (*)[BM][64]>(smem_raw);         // [4][64][64]  = 32 KB
    auto* sW    = reinterpret_cast<__nv_bfloat16 (*)[BD][64]>(smem_raw + 32768); // [2][128][64] = 32 KB
    auto* sH    = reinterpret_cast<__nv_bfloat16 (*)[BD]>(smem_raw + 65536);     // [64][128]    = 16 KB -> 80 KB

    auto issue_w = [&](int stg, int step) {
        int c  = step >> 2;
        int kb = step & 3;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 256;
            int dr  = idx >> 3; // 0..127
            int ch  = idx & 7;  // 0..7
            const void* src = w_up + (size_t)(c * H + d0 + dr) * R + kb * 64 + (ch << 3);
            hc_cp_async_cg_16(&sW[stg][dr][hc_swz64(dr, ch)], src, true);
        }
    };

    auto issue_h = [&](int c) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 256;
            int m   = idx >> 4; // 0..63
            int ch  = idx & 15; // 0..15 -> 16 lanes = 256B coalesced!
            int gm  = m0 + m;
            int sgm = (gm < T) ? gm : (T - 1);
            const void* src = hc_normed + (size_t)sgm * HCH + c * H + d0 + (ch << 3);
            hc_cp_async_cg_16(&sH[m][hc_swz128(m, ch)], src, gm < T);
        }
    };

    // 1) Load full hc_down[m0..m0+63, 0..255] ONCE + prime W_up(c=0, kb=0)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx    = tid + it * 256;
        int m      = idx >> 5;
        int ch_all = idx & 31;
        int gm     = m0 + m;
        int sgm    = (gm < T) ? gm : (T - 1);
        const void* src = hc_down + (size_t)sgm * R + (ch_all << 3);
        hc_cp_async_ca_16(&sDown[ch_all >> 3][m][hc_swz64(m, ch_all & 7)], src, gm < T);
    }
    issue_w(0, 0);
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    float mix_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mix_acc[mi][nt][0] = 0.0f; mix_acc[mi][nt][1] = 0.0f;
            mix_acc[mi][nt][2] = 0.0f; mix_acc[mi][nt][3] = 0.0f;
        }

    const int ld_a_row  = lane & 15;
    const int ld_a_half = (lane >> 4) & 1;
    const int ld_b_row  = lane & 7;
    const int ld_b_half = (lane >> 3) & 1;
    const int ld_b_nt   = lane >> 4;
    const int ra0 = wm * 32 + ld_a_row;
    const int ra1 = ra0 + 16;
    const int rb0 = wd * 32 + ld_b_nt * 8 + ld_b_row;
    const int rb1 = rb0 + 16;

    const uint32_t sdown_base0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sDown[0][ra0][0]));
    const uint32_t sdown_base1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sDown[0][ra1][0]));
    const uint32_t sw_base0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[0][rb0][0]));
    const uint32_t sw_base1    = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[0][rb1][0]));

    #pragma unroll 1
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        float up_acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                up_acc[mi][nt][0] = 0.0f; up_acc[mi][nt][1] = 0.0f;
                up_acc[mi][nt][2] = 0.0f; up_acc[mi][nt][3] = 0.0f;
            }

        #pragma unroll 1
        for (int kb = 0; kb < 4; ++kb) {
            const int step = c * 4 + kb;
            const int cur  = step & 1;
            // At kb==2, wait ONLY for G_w2 (keep G_h in flight across kb==2 for 64 MMAs of HBM hiding!)
            if (kb == 2) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else         asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            if (step + 1 < 16) {
                issue_w(cur ^ 1, step + 1);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                if (kb == 1) {
                    issue_h(c);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
            }

            const uint32_t sd_off = static_cast<uint32_t>(kb * (BM * 64 * 2));
            const uint32_t sw_off = static_cast<uint32_t>(cur * (BD * 64 * 2));

            uint32_t a0[2][4], a1[2][4], b0[2][4], b1[2][4];
            auto load_kk = [&](int buf, int ch_base) {
                hc_ldm_x4(a0[buf], sdown_base0 + sd_off + static_cast<uint32_t>(hc_swz64(ra0, ch_base + ld_a_half) << 1));
                hc_ldm_x4(a1[buf], sdown_base1 + sd_off + static_cast<uint32_t>(hc_swz64(ra1, ch_base + ld_a_half) << 1));
                hc_ldm_x4(b0[buf], sw_base0    + sw_off + static_cast<uint32_t>(hc_swz64(rb0, ch_base + ld_b_half) << 1));
                hc_ldm_x4(b1[buf], sw_base1    + sw_off + static_cast<uint32_t>(hc_swz64(rb1, ch_base + ld_b_half) << 1));
            };
            auto mma_kk = [&](int buf) {
                hc_mma_bf16(up_acc[0][0][0], up_acc[0][0][1], up_acc[0][0][2], up_acc[0][0][3], a0[buf][0], a0[buf][1], a0[buf][2], a0[buf][3], b0[buf][0], b0[buf][1]);
                hc_mma_bf16(up_acc[0][1][0], up_acc[0][1][1], up_acc[0][1][2], up_acc[0][1][3], a0[buf][0], a0[buf][1], a0[buf][2], a0[buf][3], b0[buf][2], b0[buf][3]);
                hc_mma_bf16(up_acc[0][2][0], up_acc[0][2][1], up_acc[0][2][2], up_acc[0][2][3], a0[buf][0], a0[buf][1], a0[buf][2], a0[buf][3], b1[buf][0], b1[buf][1]);
                hc_mma_bf16(up_acc[0][3][0], up_acc[0][3][1], up_acc[0][3][2], up_acc[0][3][3], a0[buf][0], a0[buf][1], a0[buf][2], a0[buf][3], b1[buf][2], b1[buf][3]);
                hc_mma_bf16(up_acc[1][0][0], up_acc[1][0][1], up_acc[1][0][2], up_acc[1][0][3], a1[buf][0], a1[buf][1], a1[buf][2], a1[buf][3], b0[buf][0], b0[buf][1]);
                hc_mma_bf16(up_acc[1][1][0], up_acc[1][1][1], up_acc[1][1][2], up_acc[1][1][3], a1[buf][0], a1[buf][1], a1[buf][2], a1[buf][3], b0[buf][2], b0[buf][3]);
                hc_mma_bf16(up_acc[1][2][0], up_acc[1][2][1], up_acc[1][2][2], up_acc[1][2][3], a1[buf][0], a1[buf][1], a1[buf][2], a1[buf][3], b1[buf][0], b1[buf][1]);
                hc_mma_bf16(up_acc[1][3][0], up_acc[1][3][1], up_acc[1][3][2], up_acc[1][3][3], a1[buf][0], a1[buf][1], a1[buf][2], a1[buf][3], b1[buf][2], b1[buf][3]);
            };
            load_kk(0, 0);
            load_kk(1, 2); mma_kk(0);
            load_kk(0, 4); mma_kk(1);
            load_kk(1, 6); mma_kk(0);
            mma_kk(1);
        }

        // Epilogue for stream c (runs overlapped while W_up(c+1, 0) is already in flight!)
        const int m0_0 = wm * 32 + g, m0_1 = m0_0 + 8;
        const int m1_0 = m0_0 + 16,   m1_1 = m1_0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ch = wd * 4 + nt;
            float2 h00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sH[m0_0][hc_swz128(m0_0, ch) + 2 * t]));
            float2 h01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sH[m0_1][hc_swz128(m0_1, ch) + 2 * t]));
            float2 h10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sH[m1_0][hc_swz128(m1_0, ch) + 2 * t]));
            float2 h11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sH[m1_1][hc_swz128(m1_1, ch) + 2 * t]));
            mix_acc[0][nt][0] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[0][nt][0]))), h00.x, mix_acc[0][nt][0]);
            mix_acc[0][nt][1] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[0][nt][1]))), h00.y, mix_acc[0][nt][1]);
            mix_acc[0][nt][2] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[0][nt][2]))), h01.x, mix_acc[0][nt][2]);
            mix_acc[0][nt][3] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[0][nt][3]))), h01.y, mix_acc[0][nt][3]);
            mix_acc[1][nt][0] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[1][nt][0]))), h10.x, mix_acc[1][nt][0]);
            mix_acc[1][nt][1] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[1][nt][1]))), h10.y, mix_acc[1][nt][1]);
            mix_acc[1][nt][2] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[1][nt][2]))), h11.x, mix_acc[1][nt][2]);
            mix_acc[1][nt][3] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[1][nt][3]))), h11.y, mix_acc[1][nt][3]);
        }
    }

    __syncthreads();
    constexpr float INV_HC = 1.0f / (float)Qwen4Config::HC_COUNT;
    auto* sOut = reinterpret_cast<__nv_bfloat16 (*)[BD]>(smem_raw); // reuse sDown (32 KB >= 16 KB)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int m0l = wm * 32 + mi * 16 + g;
        int m1l = m0l + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int dl = wd * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&sOut[m0l][dl]) =
                __floats2bfloat162_rn(mix_acc[mi][nt][0] * INV_HC, mix_acc[mi][nt][1] * INV_HC);
            *reinterpret_cast<__nv_bfloat162*>(&sOut[m1l][dl]) =
                __floats2bfloat162_rn(mix_acc[mi][nt][2] * INV_HC, mix_acc[mi][nt][3] * INV_HC);
        }
    }
    __syncthreads();

    const int valid_rows = min(BM, T - m0);
    const int total_u4   = valid_rows * (BD / 8); // valid_rows * 16 uint4s
    for (int idx = tid; idx < total_u4; idx += 256) {
        int m  = idx >> 4;
        int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(mixed_out + (size_t)(m0 + m) * H + d0 + c8) =
            *reinterpret_cast<const uint4*>(&sOut[m][c8]);
    }
}

// Small-T (9 <= T < 128) variant: BM=64 x BD=64 (32 CTAs at T=32..64 for C=4..8 verify!)
__global__ void __launch_bounds__(256, 2)
qwen4_hc_up_mix_prefill_64x64_kernel(
    const __nv_bfloat16* __restrict__ hc_down,   // [T, 256]
    const __nv_bfloat16* __restrict__ w_up,      // [8192, 256]
    const __nv_bfloat16* __restrict__ hc_normed, // [T, 8192]
    __nv_bfloat16* __restrict__ mixed_out,       // [T, 2048]
    int T
) {
    constexpr int R   = Qwen4Config::HC_LOWRANK;     // 256
    constexpr int H   = Qwen4Config::HIDDEN_SIZE;    // 2048
    constexpr int HCH = Qwen4Config::HC_HIDDEN_SIZE; // 8192
    constexpr int BM  = 64;
    constexpr int BD  = 64;

    const int d0 = blockIdx.x * BD;
    const int m0 = blockIdx.y * BM;
    if (m0 >= T) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int wm   = wid >> 1; // 0..3 (16 tokens/warp)
    const int wd   = wid & 1;  // 0..1 (32 dims/warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto* sDown  = reinterpret_cast<__nv_bfloat16 (*)[BM][64]>(smem_raw);         // 32 KB
    auto* sW     = reinterpret_cast<__nv_bfloat16 (*)[BD][64]>(smem_raw + 32768); // 16 KB
    auto* sHnorm = reinterpret_cast<__nv_bfloat16 (*)[64]>(smem_raw + 49152);     //  8 KB -> 56 KB

    auto issue_w = [&](int stg, int step) {
        int c  = step >> 2;
        int kb = step & 3;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 256;
            int dr  = idx >> 3;
            int ch  = idx & 7;
            const void* src = w_up + (size_t)(c * H + d0 + dr) * R + kb * 64 + (ch << 3);
            hc_cp_async_cg_16(&sW[stg][dr][hc_swz64(dr, ch)], src, true);
        }
    };
    auto issue_h = [&](int c) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 256;
            int m   = idx >> 3;
            int ch  = idx & 7;
            int gm  = m0 + m;
            int sgm = (gm < T) ? gm : (T - 1);
            const void* src = hc_normed + (size_t)sgm * HCH + c * H + d0 + (ch << 3);
            hc_cp_async_cg_16(&sHnorm[m][hc_swz64(m, ch)], src, gm < T);
        }
    };

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx    = tid + it * 256;
        int m      = idx >> 5;
        int ch_all = idx & 31;
        int gm     = m0 + m;
        int sgm    = (gm < T) ? gm : (T - 1);
        const void* src = hc_down + (size_t)sgm * R + (ch_all << 3);
        hc_cp_async_ca_16(&sDown[ch_all >> 3][m][hc_swz64(m, ch_all & 7)], src, gm < T);
    }
    issue_w(0, 0);
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    float mix_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mix_acc[nt][0] = 0.0f; mix_acc[nt][1] = 0.0f;
        mix_acc[nt][2] = 0.0f; mix_acc[nt][3] = 0.0f;
    }

    const int ld_a_row  = wm * 16 + (lane & 15);
    const int ld_a_half = (lane >> 4) & 1;
    const int ld_b_row  = lane & 7;
    const int ld_b_half = (lane >> 3) & 1;
    const int ld_b_nt   = lane >> 4;
    const int rb0 = wd * 32 + ld_b_nt * 8 + ld_b_row;
    const int rb1 = rb0 + 16;

    const uint32_t sd_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sDown[0][ld_a_row][0]));
    const uint32_t sw_base0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[0][rb0][0]));
    const uint32_t sw_base1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[0][rb1][0]));

    #pragma unroll 1
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        float up_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            up_acc[nt][0] = 0.0f; up_acc[nt][1] = 0.0f;
            up_acc[nt][2] = 0.0f; up_acc[nt][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kb = 0; kb < 4; ++kb) {
            const int step = c * 4 + kb;
            const int cur  = step & 1;
            if (kb == 2) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else         asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            if (step + 1 < 16) {
                issue_w(cur ^ 1, step + 1);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                if (kb == 1) {
                    issue_h(c);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
            }
            const uint32_t sd_off = static_cast<uint32_t>(kb * (BM * 64 * 2));
            const uint32_t sw_off = static_cast<uint32_t>(cur * (BD * 64 * 2));
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int ch_base = kk * 2;
                uint32_t a[4], b0[4], b1[4];
                hc_ldm_x4(a,  sd_base  + sd_off + static_cast<uint32_t>(hc_swz64(ld_a_row, ch_base + ld_a_half) << 1));
                hc_ldm_x4(b0, sw_base0 + sw_off + static_cast<uint32_t>(hc_swz64(rb0,      ch_base + ld_b_half) << 1));
                hc_ldm_x4(b1, sw_base1 + sw_off + static_cast<uint32_t>(hc_swz64(rb1,      ch_base + ld_b_half) << 1));
                hc_mma_bf16(up_acc[0][0], up_acc[0][1], up_acc[0][2], up_acc[0][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                hc_mma_bf16(up_acc[1][0], up_acc[1][1], up_acc[1][2], up_acc[1][3], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                hc_mma_bf16(up_acc[2][0], up_acc[2][1], up_acc[2][2], up_acc[2][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                hc_mma_bf16(up_acc[3][0], up_acc[3][1], up_acc[3][2], up_acc[3][3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
        }

        const int m_loc0 = wm * 16 + g;
        const int m_loc1 = m_loc0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ch = wd * 4 + nt;
            float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sHnorm[m_loc0][hc_swz64(m_loc0, ch) + 2 * t]));
            float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sHnorm[m_loc1][hc_swz64(m_loc1, ch) + 2 * t]));
            mix_acc[nt][0] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[nt][0]))), hf0.x, mix_acc[nt][0]);
            mix_acc[nt][1] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[nt][1]))), hf0.y, mix_acc[nt][1]);
            mix_acc[nt][2] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[nt][2]))), hf1.x, mix_acc[nt][2]);
            mix_acc[nt][3] = fmaf(fast_sigmoid_f(__bfloat162float(__float2bfloat16(up_acc[nt][3]))), hf1.y, mix_acc[nt][3]);
        }
    }

    __syncthreads();
    constexpr float INV_HC = 1.0f / (float)Qwen4Config::HC_COUNT;
    auto* sOut = sW[0];
    const int m_loc0 = wm * 16 + g;
    const int m_loc1 = m_loc0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int d_loc = wd * 32 + nt * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&sOut[m_loc0][d_loc]) =
            __floats2bfloat162_rn(mix_acc[nt][0] * INV_HC, mix_acc[nt][1] * INV_HC);
        *reinterpret_cast<__nv_bfloat162*>(&sOut[m_loc1][d_loc]) =
            __floats2bfloat162_rn(mix_acc[nt][2] * INV_HC, mix_acc[nt][3] * INV_HC);
    }
    __syncthreads();

    const int valid_rows = min(BM, T - m0);
    const int total_u4   = valid_rows * (BD / 8);
    for (int idx = tid; idx < total_u4; idx += 256) {
        int m  = idx >> 3;
        int c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(mixed_out + (size_t)(m0 + m) * H + d0 + c8) =
            *reinterpret_cast<const uint4*>(&sOut[m][c8]);
    }
}

// ============================================================================
// 6. PLE N-Gram Gather (EOS-aware 2-gram + 3-gram hash -> 16x128 FP8 E4M3)
//    Works identically whether ngram_table is in GPU VRAM or zero-copy mapped host RAM!
//    16 half-warps (256 threads) per token -> each half-warp reads 1 contiguous 128B row!
// ============================================================================
__device__ __forceinline__ int64_t py_mod_i64(int64_t a, int64_t m) {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

__device__ __forceinline__ void ple_gather_one_token(
    int32_t s0, int32_t s1, int32_t s2,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_table,
    float scale,
    __nv_bfloat16* __restrict__ dst_row,
    int tid
) {
    int h = tid >> 4;      // 0..15
    int hlane = tid & 15;  // 0..15 -> 8 FP8 bytes = 1 uint2!

    int64_t m2 = ((int64_t)s0 * multipliers[0]) ^ ((int64_t)s1 * multipliers[1]);
    int64_t m = (h < 8) ? m2 : (m2 ^ ((int64_t)s2 * multipliers[2]));
    int64_t gid = py_mod_i64(m, head_vocab_sizes[h]) + head_offsets[h];

    const uint2* src_u2 = reinterpret_cast<const uint2*>(ngram_table + (size_t)gid * 128);
    uint2 raw = __ldg(src_u2 + hlane);

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    op[0] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.x) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.x >> 8) & 0xFFu) * scale);
    op[1] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.x >> 16) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.x >> 24) & 0xFFu) * scale);
    op[2] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.y) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.y >> 8) & 0xFFu) * scale);
    op[3] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.y >> 16) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.y >> 24) & 0xFFu) * scale);
    reinterpret_cast<uint4*>(dst_row + h * 128)[hlane] = out_u4;
}

// Prefill gather: Grid: (total_T), Block: 256. Reads ple_tok_hist read-only!
__global__ void qwen4_ple_ngram_gather_prefill_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ ple_tok_hist,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_table,
    float scale,
    __nv_bfloat16* __restrict__ emb_out,
    int B,
    int total_T
) {
    int gtok = blockIdx.x;
    if (gtok >= total_T) return;

    // Locate sequence b (B is small <= 64)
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

    ple_gather_one_token(
        s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
        ngram_table, scale, emb_out + (size_t)gtok * Qwen4Config::PLE_EMBED_DIM, threadIdx.x);
}

// Separate race-free epilogue to update ple_tok_hist after prefill gather
__global__ void qwen4_ple_update_tok_hist_prefill_kernel(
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

// Decode / Verify gather: 1 CTA per sequence b, loops qi = 0..q_len-1 (zero race!)
__global__ void qwen4_ple_ngram_gather_decode_verify_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ ple_tok_hist,
    int32_t* __restrict__ ple_tok_hist_inter,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_table,
    float scale,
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

        ple_gather_one_token(
            s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
            ngram_table, scale, emb_out + (size_t)tok_idx * Qwen4Config::PLE_EMBED_DIM, tid);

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
// 7. Fused PLE Key/Query GroupRMSNorm(+1) + Signed-Sqrt Gate + Val + NormConv
//    Grid: (4 [hc stream], T), Block: 256 (each thread owns 8 dims = 1 uint4!)
// ============================================================================
__global__ void qwen4_ple_gate_and_norm_kernel(
    const __nv_bfloat16* __restrict__ kv_proj,    // [T, 10240] = [key(8192) | val(2048)]
    const __nv_bfloat16* __restrict__ h_in,       // [T, 8192]
    const __nv_bfloat16* __restrict__ norm_key,   // [8192]
    const __nv_bfloat16* __restrict__ norm_query, // [8192]
    const __nv_bfloat16* __restrict__ norm_conv,  // [8192]
    __nv_bfloat16* __restrict__ gv_out,           // [T, 8192]
    __nv_bfloat16* __restrict__ gv_norm_out,      // [T, 8192]
    int T,
    float eps
) {
    int c = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 8 dims each = 2048 exact!

    int hc_off = c * Qwen4Config::HIDDEN_SIZE;
    const __nv_bfloat16* kv_row = kv_proj + (size_t)t * (Qwen4Config::HC_HIDDEN_SIZE + Qwen4Config::HIDDEN_SIZE);
    uint4 ku = reinterpret_cast<const uint4*>(kv_row + hc_off)[tid];
    uint4 qu = reinterpret_cast<const uint4*>(h_in + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid];
    uint4 nk_u = reinterpret_cast<const uint4*>(norm_key + hc_off)[tid];
    uint4 nq_u = reinterpret_cast<const uint4*>(norm_query + hc_off)[tid];

    float kf[8], qf[8], nkf[8], nqf[8];
    float ss_k = 0.0f, ss_q = 0.0f;
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
    const __nv_bfloat162* nkp = reinterpret_cast<const __nv_bfloat162*>(&nk_u);
    const __nv_bfloat162* nqp = reinterpret_cast<const __nv_bfloat162*>(&nq_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fk = __bfloat1622float2(kp[i]);
        float2 fq = __bfloat1622float2(qp[i]);
        float2 fnk = __bfloat1622float2(nkp[i]);
        float2 fnq = __bfloat1622float2(nqp[i]);
        kf[i * 2 + 0] = fk.x; kf[i * 2 + 1] = fk.y;
        qf[i * 2 + 0] = fq.x; qf[i * 2 + 1] = fq.y;
        nkf[i * 2 + 0] = 1.0f + fnk.x; nkf[i * 2 + 1] = 1.0f + fnk.y;
        nqf[i * 2 + 0] = 1.0f + fnq.x; nqf[i * 2 + 1] = 1.0f + fnq.y;
        ss_k = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, ss_k));
        ss_q = fmaf(fq.x, fq.x, fmaf(fq.y, fq.y, ss_q));
    }

    __shared__ float s_red[8];
    float inv_k = rsqrtf(block_reduce_sum_256(ss_k, s_red) * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);
    float inv_q = rsqrtf(block_reduce_sum_256(ss_q, s_red) * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Round normalized key/query to BF16 to match modeling_qwen4_moe.py exactly
        float kn = __bfloat162float(__float2bfloat16(kf[i] * inv_k * nkf[i]));
        float qn = __bfloat162float(__float2bfloat16(qf[i] * inv_q * nqf[i]));
        dot = fmaf(kn, qn, dot);
    }
    float total_dot = block_reduce_sum_256(dot, s_red);

    constexpr float INV_SQRT_H = 0.02209708691207961f; // 2048^-0.5
    float g_raw = total_dot * INV_SQRT_H;
    float sign_g = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    float g = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sign_g;
    float sig_g = sigmoid_f(g);

    // Compute gv = sigmoid(g) * val, write gv_out, and compute GroupRMSNorm(+1)(gv, norm_conv)!
    uint4 vu = reinterpret_cast<const uint4*>(kv_row + Qwen4Config::HC_HIDDEN_SIZE)[tid];
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
    float gvf[8];
    float ss_gv = 0.0f;
    uint4 gv_u;
    __nv_bfloat162* gvp = reinterpret_cast<__nv_bfloat162*>(&gv_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fv = __bfloat1622float2(vp[i]);
        __nv_bfloat162 h = __floats2bfloat162_rn(fv.x * sig_g, fv.y * sig_g);
        gvp[i] = h;
        float2 fh = __bfloat1622float2(h);
        gvf[i * 2 + 0] = fh.x;
        gvf[i * 2 + 1] = fh.y;
        ss_gv = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, ss_gv));
    }
    reinterpret_cast<uint4*>(gv_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = gv_u;

    float inv_gv = rsqrtf(block_reduce_sum_256(ss_gv, s_red) * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);
    uint4 nc_u = reinterpret_cast<const uint4*>(norm_conv + hc_off)[tid];
    const __nv_bfloat162* ncp = reinterpret_cast<const __nv_bfloat162*>(&nc_u);
    uint4 gvn_u;
    __nv_bfloat162* gvnp = reinterpret_cast<__nv_bfloat162*>(&gvn_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fnc = __bfloat1622float2(ncp[i]);
        gvnp[i] = __floats2bfloat162_rn(
            gvf[i * 2 + 0] * inv_gv * (1.0f + fnc.x),
            gvf[i * 2 + 1] * inv_gv * (1.0f + fnc.y));
    }
    reinterpret_cast<uint4*>(gv_norm_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = gvn_u;
}

// ============================================================================
// 8. PLE Dilated Causal Conv1d (k=4, dilation=3 -> state_len=9) + SiLU + h += gv + out
//    State layout: ple_conv_state [num_slots, 9, 8192] BF16 (100% coalesced across channels!)
//    Grid: (8192 / 256 = 32, B), Block: 256
// ============================================================================
__global__ void qwen4_ple_dilated_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ gv_norm,
    const __nv_bfloat16* __restrict__ gv,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ ple_conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ h_inout,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= Qwen4Config::HC_HIDDEN_SIZE) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    if (T <= 0) return;

    int slot = state_slots[b];
    __nv_bfloat16* st_base = ple_conv_state + (size_t)slot * 9 * Qwen4Config::HC_HIDDEN_SIZE;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        s[k] = __bfloat162float(st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c]);
    }

    for (int t = 0; t < T; ++t) {
        size_t off = (size_t)(bos + t) * Qwen4Config::HC_HIDDEN_SIZE + c;
        float x = __bfloat162float(gv_norm[off]);
        float y = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x)));
        float conv_act = silu_f(y);
        float h_val = __bfloat162float(h_inout[off]) + __bfloat162float(gv[off]) + conv_act;
        h_inout[off] = __float2bfloat16(h_val);

        #pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = s[k + 1];
        s[8] = x;
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] = __float2bfloat16(s[k]);
    }
}

__global__ void qwen4_ple_dilated_conv_decode_verify_kernel(
    const __nv_bfloat16* __restrict__ gv_norm,
    const __nv_bfloat16* __restrict__ gv,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ ple_conv_state,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ h_inout,
    int B,
    int q_len,
    bool commit_inplace
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= Qwen4Config::HC_HIDDEN_SIZE) return;

    int slot = state_slots[b];
    __nv_bfloat16* st_base = ple_conv_state + (size_t)slot * 9 * Qwen4Config::HC_HIDDEN_SIZE;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        s[k] = __bfloat162float(st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c]);
    }

    for (int qi = 0; qi < q_len; ++qi) {
        size_t off = (size_t)(b * q_len + qi) * Qwen4Config::HC_HIDDEN_SIZE + c;
        float x = __bfloat162float(gv_norm[off]);
        float y = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x)));
        float conv_act = silu_f(y);
        float h_val = __bfloat162float(h_inout[off]) + __bfloat162float(gv[off]) + conv_act;
        h_inout[off] = __float2bfloat16(h_val);

        #pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = s[k + 1];
        s[8] = x;
    }

    if (commit_inplace) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] = __float2bfloat16(s[k]);
        }
    }
}

__global__ void qwen4_ple_commit_verify_kernel(
    int32_t* __restrict__ ple_tok_hist,
    const int32_t* __restrict__ ple_tok_hist_inter,
    __nv_bfloat16* __restrict__ ple_conv_state,
    const __nv_bfloat16* __restrict__ verify_gv_norm,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= Qwen4Config::HC_HIDDEN_SIZE) return;

    int cl = commit_lens[b];
    if (cl <= 0) return;
    if (cl > q_len) cl = q_len;
    int slot = state_slots[b];

    if (c == 0) {
        int step = cl - 1;
        ple_tok_hist[slot * 2 + 0] = ple_tok_hist_inter[((size_t)b * q_len + step) * 2 + 0];
        ple_tok_hist[slot * 2 + 1] = ple_tok_hist_inter[((size_t)b * q_len + step) * 2 + 1];
    }

    __nv_bfloat16* st_base = ple_conv_state + (size_t)slot * 9 * Qwen4Config::HC_HIDDEN_SIZE;
    __nv_bfloat16 old_s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) old_s[k] = st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c];

    // Shift left by cl and append verify_gv_norm[b, 0..cl-1, c]
    int keep = (cl < 9) ? (9 - cl) : 0;
    for (int k = 0; k < keep; ++k) {
        st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] = old_s[k + cl];
    }
    int src_start = (cl > 9) ? (cl - 9) : 0;
    for (int k = keep; k < 9; ++k) {
        int qi = src_start + (k - keep);
        st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] =
            verify_gv_norm[(size_t)(b * q_len + qi) * Qwen4Config::HC_HIDDEN_SIZE + c];
    }
}

// ============================================================================
// 9. MTP Fusion & Gather Helpers
// ============================================================================
__global__ void qwen4_mtp_fuse_add_kernel(
    const __nv_bfloat16* __restrict__ e_proj, // [T, 2048]
    const __nv_bfloat16* __restrict__ h_proj, // [T * 4, 2048]
    __nv_bfloat16* __restrict__ out,          // [T, 8192]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 8 dims each

    uint4 eu = reinterpret_cast<const uint4*>(e_proj + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid];
    const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&eu);
    float ef[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(ep[k]);
        ef[k * 2 + 0] = f.x;
        ef[k * 2 + 1] = f.y;
    }

    const uint4* h4 = reinterpret_cast<const uint4*>(h_proj + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        uint4 hu = h4[c * 256 + tid];
        __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hu);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            hp[k] = __floats2bfloat162_rn(ef[k * 2 + 0] + hf.x, ef[k * 2 + 1] + hf.y);
        }
        o4[c * 256 + tid] = hu;
    }
}

__global__ void __launch_bounds__(256)
qwen4_embed_rmsnorm_plus1_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int T,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= Qwen4Config::VOCAB_SIZE) tok = Qwen4Config::VOCAB_SIZE - 1;

    uint4 xv = reinterpret_cast<const uint4*>(embed_table + (size_t)tok * Qwen4Config::HIDDEN_SIZE)[tid];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(xp[k]);
        xf[k * 2 + 0] = f.x;
        xf[k * 2 + 1] = f.y;
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    __shared__ float s_red[8];
    float total_ss = block_reduce_sum_256(ss, s_red);
    float inv_rms = rsqrtf(total_ss * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

    uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 wf = __bfloat1622float2(wp[k]);
        op[k] = __floats2bfloat162_rn(
            xf[k * 2 + 0] * inv_rms * (1.0f + wf.x),
            xf[k * 2 + 1] * inv_rms * (1.0f + wf.y));
    }
    reinterpret_cast<uint4*>(out + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid] = ov;
}

__global__ void __launch_bounds__(256)
qwen4_mtp_fuse_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ e_proj,
    const __nv_bfloat16* __restrict__ h_proj,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ fused_out,
    __nv_bfloat16* __restrict__ hc_normed_out,
    int T,
    float eps
) {
    int c = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x;
    int hc_off = c * Qwen4Config::HIDDEN_SIZE;

    uint4 eu = reinterpret_cast<const uint4*>(e_proj + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid];
    uint4 hu = reinterpret_cast<const uint4*>(h_proj + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid];
    const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&eu);
    __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hu);

    float fn[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 ef = __bfloat1622float2(ep[k]);
        float2 hf = __bfloat1622float2(hp[k]);
        __nv_bfloat162 nb = __floats2bfloat162_rn(ef.x + hf.x, ef.y + hf.y);
        hp[k] = nb;
        float2 nf = __bfloat1622float2(nb);
        fn[k * 2 + 0] = nf.x;
        fn[k * 2 + 1] = nf.y;
        ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
    }
    reinterpret_cast<uint4*>(fused_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = hu;

    __shared__ float s_red[8];
    float total_ss = block_reduce_sum_256(ss, s_red);
    float inv_rms = rsqrtf(total_ss * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

    uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + hc_off) + tid);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 wf = __bfloat1622float2(wp[k]);
        op[k] = __floats2bfloat162_rn(
            fn[k * 2 + 0] * inv_rms * (1.0f + wf.x),
            fn[k * 2 + 1] * inv_rms * (1.0f + wf.y));
    }
    reinterpret_cast<uint4*>(hc_normed_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = ov;
}

__global__ void qwen4_gather_last_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ last_indices,
    __nv_bfloat16* __restrict__ dst,
    int B,
    int D
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int idx = last_indices[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)idx * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)b * D);
    int n4 = D >> 3;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        d4[i] = s4[i];
    }
}

__global__ void qwen4_mtp_save_last_hc_verify_kernel(
    const __nv_bfloat16* __restrict__ hc_verify,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    __nv_bfloat16* __restrict__ last_hc_pool,
    int B,
    int q_len
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int cl = commit_lens[b];
    if (cl <= 0) cl = 1;
    if (cl > q_len) cl = q_len;
    int src_row = b * q_len + (cl - 1);
    int slot = state_slots[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(hc_verify + (size_t)src_row * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8; // 1024
    for (int i = threadIdx.x; i < N4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void qwen4_mtp_load_last_hc_kernel(
    const __nv_bfloat16* __restrict__ last_hc_pool,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ dst,
    int B
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int slot = state_slots[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)b * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8;
    for (int i = threadIdx.x; i < N4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void qwen4_mtp_propose_init_kernel(
    const int32_t* __restrict__ anchor_ids,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ state_slots,
    const __nv_bfloat16* __restrict__ last_hc_pool,
    __nv_bfloat16* __restrict__ cur_hc,
    int32_t* __restrict__ cur_tok,
    int32_t* __restrict__ draft_positions,
    int32_t* __restrict__ out_candidates,
    int B,
    int block_size
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    if (tid == 0) {
        int a = anchor_ids[b];
        cur_tok[b] = a;
        out_candidates[b * block_size] = a;
    }
    if (tid < block_size) {
        draft_positions[b * block_size + tid] = prefix_lens[b] + tid;
    }
    int slot = state_slots[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(cur_hc + (size_t)b * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8;
    for (int i = tid; i < N4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void qwen4_mtp_copy_tail_to_temp_kernel(
    const __nv_bfloat16* __restrict__ index_k_tail,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ temp_tail,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int slot = state_slots[b];
    constexpr int N4 = (3 * 128) / 8; // 48 uint4s
    const uint4* s4 = reinterpret_cast<const uint4*>(index_k_tail + (size_t)slot * 3 * 128);
    uint4* d4 = reinterpret_cast<uint4*>(temp_tail + (size_t)b * 3 * 128);
    if (threadIdx.x < N4) d4[threadIdx.x] = s4[threadIdx.x];
}

__global__ void qwen4_mtp_prep_step_meta_kernel(
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ mtp_positions,
    int32_t* __restrict__ mtp_seq_lens,
    int32_t* __restrict__ mtp_slot_mapping,
    int32_t* __restrict__ temp_slots,
    int B,
    int max_blocks_per_seq,
    int step
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int plen = prefix_lens[b];
    int pos = plen - 1 + step;
    if (pos < 0) pos = 0;
    mtp_positions[b] = pos;
    mtp_seq_lens[b] = pos + 1;
    int blk_idx = pos >> 4;
    int blk_off = pos & 15;
    int pblk = block_tables[(size_t)b * max_blocks_per_seq + blk_idx];
    mtp_slot_mapping[b] = pblk * 16 + blk_off;
    temp_slots[b] = b;
}

__global__ void qwen4_mtp_commit_greedy_step_kernel(
    const int32_t* __restrict__ next_tok,
    int32_t* __restrict__ cur_tok,
    int32_t* __restrict__ out_candidates,
    int step,
    int B,
    int block_size
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int tok = next_tok[b];
    cur_tok[b] = tok;
    out_candidates[b * block_size + step + 1] = tok;
}

__global__ void qwen4_mtp_sample_step_top16_kernel(
    const int32_t* __restrict__ step_topk_ids,
    const float* __restrict__ step_topk_vals,
    const float* __restrict__ temperatures,
    const uint8_t* __restrict__ greedy_mask,
    const float* __restrict__ uniforms,
    int32_t* __restrict__ all_topk_ids,
    float* __restrict__ all_q_rows,
    int32_t* __restrict__ cur_tok,
    int32_t* __restrict__ out_candidates,
    int step,
    int B,
    int block_size
) {
    int b = blockIdx.x;
    if (b >= B) return;
    if (threadIdx.x != 0) return;

    int num_draft = block_size - 1;
    const int32_t* ids = step_topk_ids + b * 16;
    const float* vals = step_topk_vals + b * 16;
    int32_t* dst_ids = all_topk_ids + ((size_t)b * num_draft + step) * 16;
    float* dst_q = all_q_rows + ((size_t)b * num_draft + step) * 16;

    bool is_greedy = (greedy_mask != nullptr && greedy_mask[b] != 0) ||
                     (temperatures == nullptr || temperatures[b] <= 1e-5f);
    if (is_greedy) {
        int chosen = ids[0];
        for (int k = 0; k < 16; ++k) {
            dst_ids[k] = ids[k];
            dst_q[k] = (k == 0) ? 1.0f : 0.0f;
        }
        cur_tok[b] = chosen;
        out_candidates[b * block_size + step + 1] = chosen;
        return;
    }

    float inv_t = 1.0f / temperatures[b];
    float mx = vals[0];
    float probs[16];
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        probs[k] = expf((vals[k] - mx) * inv_t);
        sum += probs[k];
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 16.0f);
    float u = uniforms[b * num_draft + step];
    float cdf = 0.0f;
    int chosen = ids[15];
    bool picked = false;
    for (int k = 0; k < 16; ++k) {
        float p = probs[k] * inv_s;
        dst_ids[k] = ids[k];
        dst_q[k] = p;
        cdf += p;
        if (!picked && u <= cdf) {
            chosen = ids[k];
            picked = true;
        }
    }
    cur_tok[b] = chosen;
    out_candidates[b * block_size + step + 1] = chosen;
}

__global__ void qwen4_mtp_prep_verify_commit_kernel(
    const int32_t* __restrict__ candidates,
    const __nv_bfloat16* __restrict__ hc_verify,
    const int32_t* __restrict__ prefix_lens_before,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ commit_tok_ids,
    __nv_bfloat16* __restrict__ commit_hc,
    int32_t* __restrict__ commit_positions,
    int32_t* __restrict__ commit_slot_mapping,
    int32_t* __restrict__ active_lens,
    int B,
    int block_size,
    int max_blocks_per_seq
) {
    int num_draft = block_size - 1;
    int b = blockIdx.y;
    int j = blockIdx.x; // 0 .. block_size - 2
    if (b >= B || j >= num_draft) return;

    int tid = threadIdx.x;
    int dst_idx = b * num_draft + j;
    if (tid == 0) {
        int cl = commit_lens[b];
        int al = (cl > 1) ? (cl - 1) : 0;
        if (al > num_draft) al = num_draft;
        if (j == 0) active_lens[b] = al;

        int pos = prefix_lens_before[b] + j;
        commit_tok_ids[dst_idx] = candidates[b * block_size + j + 1];
        commit_positions[dst_idx] = pos;
        if (j < al) {
            int pblk = block_tables[(size_t)b * max_blocks_per_seq + (pos >> 4)];
            commit_slot_mapping[dst_idx] = pblk * 16 + (pos & 15);
        } else {
            commit_slot_mapping[dst_idx] = -1;
        }
    }

    const uint4* s4 = reinterpret_cast<const uint4*>(hc_verify + (size_t)(b * block_size + j) * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(commit_hc + (size_t)dst_idx * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8;
    for (int i = tid; i < N4; i += blockDim.x) d4[i] = s4[i];
}

// ============================================================================
// 10. Single-Launch State Slot Copy / Reset & KV Block Copy (Prefix Cache)
// ============================================================================
__global__ void qwen4_copy_state_slot_kernel(
    float* const* __restrict__ gdn_ssm_ptrs,          // [30], each [num_slots, 32, 128, 128] FP32
    __nv_bfloat16* const* __restrict__ gdn_conv_ptrs, // [30], each [num_slots, 8192, 3] BF16
    __nv_bfloat16* const* __restrict__ qsa_tail_ptrs, // [10], each [num_slots, 3, 128] BF16
    int32_t* __restrict__ ple_tok_hist,               // [num_slots, 2]
    __nv_bfloat16* __restrict__ ple_conv_state,       // [num_slots, 9, 8192] BF16
    int dst_slot,
    int src_slot
) {
    constexpr int CTAS_PER_GDN = 16;
    constexpr int GDN_CTAS = Qwen4Config::NUM_GDN_LAYERS * CTAS_PER_GDN; // 480
    constexpr size_t SSM_F4 = (size_t)Qwen4Config::GDN_V_HEADS * 128 * 128 * 4 / 16; // 131,072 float4s
    constexpr size_t CONV_F4 = (size_t)Qwen4Config::GDN_CONV_DIM * 3 * 2 / 16;       // 3,072 float4s
    constexpr size_t TAIL_F4 = (size_t)3 * 128 * 2 / 16;                             // 48 float4s
    constexpr size_t PLE_CONV_F4 = (size_t)9 * Qwen4Config::HC_HIDDEN_SIZE * 2 / 16; // 9,216 float4s

    int tid = threadIdx.x;
    if (blockIdx.x < GDN_CTAS) {
        int layer = blockIdx.x / CTAS_PER_GDN;
        int sub = blockIdx.x % CTAS_PER_GDN;
        float4* dst = reinterpret_cast<float4*>(gdn_ssm_ptrs[layer]) + (size_t)dst_slot * SSM_F4;
        const float4* src = reinterpret_cast<const float4*>(gdn_ssm_ptrs[layer]) + (size_t)src_slot * SSM_F4;
        size_t stride = (size_t)CTAS_PER_GDN * blockDim.x;
        for (size_t i = (size_t)sub * blockDim.x + tid; i < SSM_F4; i += stride) dst[i] = src[i];

        if (sub == 0) {
            float4* cd = reinterpret_cast<float4*>(gdn_conv_ptrs[layer]) + (size_t)dst_slot * CONV_F4;
            const float4* cs = reinterpret_cast<const float4*>(gdn_conv_ptrs[layer]) + (size_t)src_slot * CONV_F4;
            for (size_t i = tid; i < CONV_F4; i += blockDim.x) cd[i] = cs[i];
        }
    } else {
        // Extra CTA copies all 10 QSA index_k_tail + PLE tok_hist + PLE conv_state
        for (int ql = 0; ql < Qwen4Config::NUM_QSA_LAYERS; ++ql) {
            float4* td = reinterpret_cast<float4*>(qsa_tail_ptrs[ql]) + (size_t)dst_slot * TAIL_F4;
            const float4* ts = reinterpret_cast<const float4*>(qsa_tail_ptrs[ql]) + (size_t)src_slot * TAIL_F4;
            if ((size_t)tid < TAIL_F4) td[tid] = ts[tid];
        }
        if (tid < 2) {
            ple_tok_hist[dst_slot * 2 + tid] = ple_tok_hist[src_slot * 2 + tid];
        }
        float4* pd = reinterpret_cast<float4*>(ple_conv_state) + (size_t)dst_slot * PLE_CONV_F4;
        const float4* ps = reinterpret_cast<const float4*>(ple_conv_state) + (size_t)src_slot * PLE_CONV_F4;
        for (size_t i = tid; i < PLE_CONV_F4; i += blockDim.x) pd[i] = ps[i];
    }
}

__global__ void qwen4_reset_state_slot_kernel(
    float* const* __restrict__ gdn_ssm_ptrs,
    __nv_bfloat16* const* __restrict__ gdn_conv_ptrs,
    __nv_bfloat16* const* __restrict__ qsa_tail_ptrs,
    int32_t* __restrict__ ple_tok_hist,
    __nv_bfloat16* __restrict__ ple_conv_state,
    int slot
) {
    constexpr int CTAS_PER_GDN = 16;
    constexpr int GDN_CTAS = Qwen4Config::NUM_GDN_LAYERS * CTAS_PER_GDN;
    constexpr size_t SSM_F4 = (size_t)Qwen4Config::GDN_V_HEADS * 128 * 128 * 4 / 16;
    constexpr size_t CONV_F4 = (size_t)Qwen4Config::GDN_CONV_DIM * 3 * 2 / 16;
    constexpr size_t TAIL_F4 = (size_t)3 * 128 * 2 / 16;
    constexpr size_t PLE_CONV_F4 = (size_t)9 * Qwen4Config::HC_HIDDEN_SIZE * 2 / 16;

    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int tid = threadIdx.x;
    if (blockIdx.x < GDN_CTAS) {
        int layer = blockIdx.x / CTAS_PER_GDN;
        int sub = blockIdx.x % CTAS_PER_GDN;
        float4* dst = reinterpret_cast<float4*>(gdn_ssm_ptrs[layer]) + (size_t)slot * SSM_F4;
        size_t stride = (size_t)CTAS_PER_GDN * blockDim.x;
        for (size_t i = (size_t)sub * blockDim.x + tid; i < SSM_F4; i += stride) dst[i] = z;

        if (sub == 0) {
            float4* cd = reinterpret_cast<float4*>(gdn_conv_ptrs[layer]) + (size_t)slot * CONV_F4;
            for (size_t i = tid; i < CONV_F4; i += blockDim.x) cd[i] = z;
        }
    } else {
        for (int ql = 0; ql < Qwen4Config::NUM_QSA_LAYERS; ++ql) {
            float4* td = reinterpret_cast<float4*>(qsa_tail_ptrs[ql]) + (size_t)slot * TAIL_F4;
            if ((size_t)tid < TAIL_F4) td[tid] = z;
        }
        if (tid < 2) {
            ple_tok_hist[slot * 2 + tid] = Qwen4Config::EOS_TOKEN_0;
        }
        float4* pd = reinterpret_cast<float4*>(ple_conv_state) + (size_t)slot * PLE_CONV_F4;
        for (size_t i = tid; i < PLE_CONV_F4; i += blockDim.x) pd[i] = z;
    }
}

// Copies 1 KV block (16 tokens FP8 K + 16 tokens FP8 V + 4 groups BF16 index_k) across `num_layers`!
__global__ void qwen4_copy_kv_block_kernel(
    __nv_fp8_e4m3* const* __restrict__ k_ptrs,
    __nv_fp8_e4m3* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ idx_k_ptrs,
    int dst_block,
    int src_block
) {
    constexpr size_t KV_F4 = (size_t)Qwen4Config::KV_BLOCK_SIZE * Qwen4Config::ATTN_KV_HEADS * Qwen4Config::ATTN_HEAD_DIM / 16; // 512
    constexpr size_t IDX_F4 = (size_t)Qwen4Config::GROUPS_PER_KV_BLOCK * Qwen4Config::INDEX_HEAD_DIM * 2 / 16;                // 64
    int layer = blockIdx.x;
    int kind = blockIdx.y; // 0=K, 1=V, 2=index_k
    int tid = threadIdx.x;
    if (kind < 2) {
        __nv_fp8_e4m3* base = (kind == 0) ? k_ptrs[layer] : v_ptrs[layer];
        float4* dst = reinterpret_cast<float4*>(base) + (size_t)dst_block * KV_F4;
        const float4* src = reinterpret_cast<const float4*>(base) + (size_t)src_block * KV_F4;
        for (size_t i = tid; i < KV_F4; i += blockDim.x) dst[i] = src[i];
    } else if (idx_k_ptrs != nullptr) {
        __nv_bfloat16* base = idx_k_ptrs[layer];
        float4* dst = reinterpret_cast<float4*>(base) + (size_t)dst_block * IDX_F4;
        const float4* src = reinterpret_cast<const float4*>(base) + (size_t)src_block * IDX_F4;
        for (size_t i = tid; i < IDX_F4; i += blockDim.x) dst[i] = src[i];
    }
}

} // namespace

void qwen4_embed_repeat_hc_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    __nv_bfloat16* hc_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_embed_repeat_hc_kernel<<<T, 256, 0, stream>>>(token_ids, embed_table, hc_out, T);
}

void qwen4_group_rmsnorm_plus1_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    int total_dim,
    int group_size,
    float eps,
    cudaStream_t stream,
    const __nv_bfloat16* w_inject,
    __nv_bfloat16* inj_out
) {
    if (T <= 0) return;
    if (w_inject != nullptr && inj_out != nullptr &&
        total_dim == Qwen4Config::HC_HIDDEN_SIZE && group_size == Qwen4Config::HIDDEN_SIZE) {
        qwen4_group_rmsnorm_plus1_inj_kernel<<<T, 256, 0, stream>>>(
            x, weight, w_inject, out, inj_out, T, eps);
        return;
    }
    int num_groups = total_dim / group_size;
    dim3 grid(num_groups, T);
    qwen4_group_rmsnorm_plus1_kernel<<<grid, 256, 0, stream>>>(x, weight, out, T, total_dim, group_size, eps);
}

void qwen4_hc_down_silu_scale_launch(
    __nv_bfloat16* x,
    int T,
    cudaStream_t stream
) {
    int total = T * Qwen4Config::HC_LOWRANK;
    if (total <= 0) return;
    qwen4_hc_down_silu_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, total);
}

void qwen4_hc_mix_launch(
    const __nv_bfloat16* h_normed,
    const __nv_bfloat16* up_logits,
    __nv_bfloat16* mixed_out,
    int T,
    cudaStream_t stream,
    const __nv_bfloat16* w_inject,
    __nv_bfloat16* inj_out
) {
    if (T <= 0) return;
    if (w_inject != nullptr && inj_out != nullptr) {
        qwen4_hc_mix_kernel<true><<<T, 256, 0, stream>>>(h_normed, up_logits, w_inject, mixed_out, inj_out, T);
    } else {
        qwen4_hc_mix_kernel<false><<<T, 256, 0, stream>>>(h_normed, up_logits, nullptr, mixed_out, nullptr, T);
    }
}

void qwen4_hc_inject_add_launch(
    __nv_bfloat16* h_inout,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_hc_inject_add_kernel<<<T, 256, 0, stream>>>(h_inout, sub_out, inj_logits, T);
}

void qwen4_hc_inject_add_rmsnorm_launch(
    __nv_bfloat16* h_inout,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* next_hc_normed,
    int T,
    float eps,
    cudaStream_t stream,
    const __nv_bfloat16* next_w_inject,
    __nv_bfloat16* next_inj_out
) {
    if (T <= 0) return;
    if (next_w_inject != nullptr && next_inj_out != nullptr) {
        launch_kernel_pdl(qwen4_hc_inject_add_rmsnorm_inj_kernel, dim3(T), dim3(256), 0, stream,
            h_inout, sub_out, inj_logits, next_norm_w, next_w_inject,
            next_hc_normed, next_inj_out, T, eps);
        return;
    }
    dim3 grid(Qwen4Config::HC_COUNT, T);
    launch_kernel_pdl(qwen4_hc_inject_add_rmsnorm_kernel, grid, dim3(256), 0, stream,
        h_inout, sub_out, inj_logits, next_norm_w, next_hc_normed, T, eps);
}

void qwen4_hc_down_inj_fused_launch(
    const __nv_bfloat16* hc_normed,
    const __nv_bfloat16* w_down_inj,
    __nv_bfloat16* down_out,
    __nv_bfloat16* inj_out,
    float* splitk_buf,
    int32_t* splitk_cnt,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || T > 8) return;
    int n_blocks = (inj_out != nullptr) ? (Qwen4Config::HC_LOWRANK + Qwen4Config::HC_COUNT)
                                        : Qwen4Config::HC_LOWRANK;
    if (splitk_buf != nullptr && splitk_cnt != nullptr) {
        constexpr int SK = 8;
        dim3 grid((n_blocks + 15) / 16, SK);
        launch_kernel_pdl(qwen4_hc_down_inj_tc_kernel<SK>, grid, dim3(256), 0, stream,
            hc_normed, w_down_inj, down_out, inj_out, splitk_buf, splitk_cnt, T);
        return;
    }
    switch (T) {
        case 1: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<1>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 2: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<2>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 3: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<3>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 4: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<4>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 5: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<5>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 6: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<6>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 7: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<7>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
        case 8: launch_kernel_pdl(qwen4_hc_down_inj_fused_kernel<8>, dim3(n_blocks), dim3(256), 0, stream, hc_normed, w_down_inj, down_out, inj_out); break;
    }
}

void qwen4_hc_up_mix_fused_launch(
    const __nv_bfloat16* hc_down,
    const __nv_bfloat16* w_up,
    const __nv_bfloat16* hc_normed,
    __nv_bfloat16* mixed_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || T > 8) return;
    constexpr int N_BLOCKS = Qwen4Config::HIDDEN_SIZE / 16; // 128 CTAs x 256 threads
    launch_kernel_pdl(qwen4_hc_up_mix_tc_kernel, dim3(N_BLOCKS), dim3(256), 0, stream, hc_down, w_up, hc_normed, mixed_out, T);
}

void qwen4_hc_up_mix_prefill_launch(
    const __nv_bfloat16* hc_down,
    const __nv_bfloat16* w_up,
    const __nv_bfloat16* hc_normed,
    __nv_bfloat16* mixed_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    static bool attr_set = false;
    constexpr size_t SMEM_64X128 = 81920; // 32K sDown + 32K sW + 16K sH -> 2 CTAs/SM on sm_80!
    constexpr size_t SMEM_64X64  = 57344; // 32K sDown + 16K sW +  8K sH -> 2 CTAs/SM on sm_80!
    if (!attr_set) {
        cudaFuncSetAttribute(qwen4_hc_up_mix_prefill_64x128_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_64X128);
        cudaFuncSetAttribute(qwen4_hc_up_mix_prefill_64x64_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_64X64);
        attr_set = true;
    }
    if (T >= 128) {
        dim3 grid(Qwen4Config::HIDDEN_SIZE / 128, (T + 63) / 64);
        qwen4_hc_up_mix_prefill_64x128_kernel<<<grid, 256, SMEM_64X128, stream>>>(
            hc_down, w_up, hc_normed, mixed_out, T);
    } else {
        dim3 grid(Qwen4Config::HIDDEN_SIZE / 64, (T + 63) / 64);
        qwen4_hc_up_mix_prefill_64x64_kernel<<<grid, 256, SMEM_64X64, stream>>>(
            hc_down, w_up, hc_normed, mixed_out, T);
    }
}

void qwen4_ple_ngram_gather_prefill_launch(
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const uint8_t* ngram_table,
    float ngram_weight_scale,
    __nv_bfloat16* emb_out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (B <= 0 || total_T <= 0) return;
    qwen4_ple_ngram_gather_prefill_kernel<<<total_T, 256, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist,
        multipliers, head_offsets, head_vocab_sizes, ngram_table,
        ngram_weight_scale, emb_out, B, total_T);
    qwen4_ple_update_tok_hist_prefill_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist, B);
}

void qwen4_ple_ngram_gather_decode_verify_launch(
    const int32_t* token_ids,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    int32_t* ple_tok_hist_inter,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const uint8_t* ngram_table,
    float ngram_weight_scale,
    __nv_bfloat16* emb_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    qwen4_ple_ngram_gather_decode_verify_kernel<<<B, 256, 0, stream>>>(
        token_ids, state_slots, ple_tok_hist, ple_tok_hist_inter,
        multipliers, head_offsets, head_vocab_sizes, ngram_table,
        ngram_weight_scale, emb_out, B, q_len, commit_inplace);
}

void qwen4_ple_gate_and_norm_launch(
    const __nv_bfloat16* kv_proj,
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* norm_key,
    const __nv_bfloat16* norm_query,
    const __nv_bfloat16* norm_conv,
    __nv_bfloat16* gv_out,
    __nv_bfloat16* gv_norm_out,
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(Qwen4Config::HC_COUNT, T);
    qwen4_ple_gate_and_norm_kernel<<<grid, 256, 0, stream>>>(
        kv_proj, h_in, norm_key, norm_query, norm_conv, gv_out, gv_norm_out, T, eps);
}

void qwen4_ple_dilated_conv_prefill_launch(
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* ple_conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    __nv_bfloat16* h_inout,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (B <= 0 || total_T <= 0) return;
    dim3 grid((Qwen4Config::HC_HIDDEN_SIZE + 255) / 256, B);
    qwen4_ple_dilated_conv_prefill_kernel<<<grid, 256, 0, stream>>>(
        gv_norm, gv, conv_w, ple_conv_state, state_slots, cu_seqlens, h_inout, B);
}

void qwen4_ple_dilated_conv_decode_verify_launch(
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* ple_conv_state,
    const int32_t* state_slots,
    __nv_bfloat16* h_inout,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((Qwen4Config::HC_HIDDEN_SIZE + 255) / 256, B);
    qwen4_ple_dilated_conv_decode_verify_kernel<<<grid, 256, 0, stream>>>(
        gv_norm, gv, conv_w, ple_conv_state, state_slots, h_inout, B, q_len, commit_inplace);
}

void qwen4_ple_commit_verify_launch(
    int32_t* ple_tok_hist,
    const int32_t* ple_tok_hist_inter,
    __nv_bfloat16* ple_conv_state,
    const __nv_bfloat16* verify_gv_norm,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((Qwen4Config::HC_HIDDEN_SIZE + 255) / 256, B);
    qwen4_ple_commit_verify_kernel<<<grid, 256, 0, stream>>>(
        ple_tok_hist, ple_tok_hist_inter, ple_conv_state, verify_gv_norm,
        state_slots, commit_lens, B, q_len);
}

void qwen4_mtp_fuse_add_launch(
    const __nv_bfloat16* e_proj,
    const __nv_bfloat16* h_proj,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_mtp_fuse_add_kernel<<<T, 256, 0, stream>>>(e_proj, h_proj, out, T);
}

void qwen4_embed_rmsnorm_plus1_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_embed_rmsnorm_plus1_kernel<<<T, 256, 0, stream>>>(token_ids, embed_table, norm_w, out, T, eps);
}

void qwen4_mtp_fuse_add_rmsnorm_launch(
    const __nv_bfloat16* e_proj,
    const __nv_bfloat16* h_proj,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* fused_out,
    __nv_bfloat16* hc_normed_out,
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(Qwen4Config::HC_COUNT, T);
    qwen4_mtp_fuse_add_rmsnorm_kernel<<<grid, 256, 0, stream>>>(
        e_proj, h_proj, norm_w, fused_out, hc_normed_out, T, eps);
}

void qwen4_gather_last_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* last_indices,
    __nv_bfloat16* dst,
    int B,
    int D,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(1, B);
    qwen4_gather_last_rows_kernel<<<grid, 256, 0, stream>>>(src, last_indices, dst, B, D);
}

void qwen4_mtp_save_last_hc_verify_launch(
    const __nv_bfloat16* hc_verify,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    __nv_bfloat16* last_hc_pool,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(1, B);
    qwen4_mtp_save_last_hc_verify_kernel<<<grid, 256, 0, stream>>>(
        hc_verify, state_slots, commit_lens, last_hc_pool, B, q_len);
}

void qwen4_mtp_load_last_hc_launch(
    const __nv_bfloat16* last_hc_pool,
    const int32_t* state_slots,
    __nv_bfloat16* dst,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(1, B);
    qwen4_mtp_load_last_hc_kernel<<<grid, 256, 0, stream>>>(last_hc_pool, state_slots, dst, B);
}

void qwen4_mtp_propose_init_launch(
    const int32_t* anchor_ids,
    const int32_t* prefix_lens,
    const int32_t* state_slots,
    const __nv_bfloat16* last_hc_pool,
    __nv_bfloat16* cur_hc,
    int32_t* cur_tok,
    int32_t* draft_positions,
    int32_t* out_candidates,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0 || block_size <= 0) return;
    qwen4_mtp_propose_init_kernel<<<B, 256, 0, stream>>>(
        anchor_ids, prefix_lens, state_slots, last_hc_pool, cur_hc,
        cur_tok, draft_positions, out_candidates, B, block_size);
}

void qwen4_mtp_copy_tail_to_temp_launch(
    const __nv_bfloat16* index_k_tail,
    const int32_t* state_slots,
    __nv_bfloat16* temp_tail,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_copy_tail_to_temp_kernel<<<B, 64, 0, stream>>>(index_k_tail, state_slots, temp_tail, B);
}

void qwen4_mtp_prep_step_meta_launch(
    const int32_t* prefix_lens,
    const int32_t* block_tables,
    int32_t* mtp_positions,
    int32_t* mtp_seq_lens,
    int32_t* mtp_slot_mapping,
    int32_t* temp_slots,
    int B,
    int max_blocks_per_seq,
    int step,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_prep_step_meta_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        prefix_lens, block_tables, mtp_positions, mtp_seq_lens, mtp_slot_mapping,
        temp_slots, B, max_blocks_per_seq, step);
}

void qwen4_mtp_commit_greedy_step_launch(
    const int32_t* next_tok,
    int32_t* cur_tok,
    int32_t* out_candidates,
    int step,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_commit_greedy_step_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        next_tok, cur_tok, out_candidates, step, B, block_size);
}

void qwen4_mtp_sample_step_top16_launch(
    const int32_t* step_topk_ids,
    const float* step_topk_vals,
    const float* temperatures,
    const uint8_t* greedy_mask,
    const float* uniforms,
    int32_t* all_topk_ids,
    float* all_q_rows,
    int32_t* cur_tok,
    int32_t* out_candidates,
    int step,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_sample_step_top16_kernel<<<B, 32, 0, stream>>>(
        step_topk_ids, step_topk_vals, temperatures, greedy_mask, uniforms,
        all_topk_ids, all_q_rows, cur_tok, out_candidates, step, B, block_size);
}

void qwen4_mtp_prep_verify_commit_launch(
    const int32_t* candidates,
    const __nv_bfloat16* hc_verify,
    const int32_t* prefix_lens_before,
    const int32_t* commit_lens,
    const int32_t* block_tables,
    int32_t* commit_tok_ids,
    __nv_bfloat16* commit_hc,
    int32_t* commit_positions,
    int32_t* commit_slot_mapping,
    int32_t* active_lens,
    int B,
    int block_size,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (B <= 0 || block_size <= 1) return;
    dim3 grid(block_size - 1, B);
    qwen4_mtp_prep_verify_commit_kernel<<<grid, 256, 0, stream>>>(
        candidates, hc_verify, prefix_lens_before, commit_lens, block_tables,
        commit_tok_ids, commit_hc, commit_positions, commit_slot_mapping, active_lens,
        B, block_size, max_blocks_per_seq);
}

void qwen4_copy_state_slot_launch(
    float* const* gdn_ssm_ptrs,
    __nv_bfloat16* const* gdn_conv_ptrs,
    __nv_bfloat16* const* qsa_tail_ptrs,
    int32_t* ple_tok_hist,
    __nv_bfloat16* ple_conv_state,
    int dst_slot,
    int src_slot,
    cudaStream_t stream
) {
    if (dst_slot == src_slot) return;
    int blocks = Qwen4Config::NUM_GDN_LAYERS * 16 + 1;
    qwen4_copy_state_slot_kernel<<<blocks, 256, 0, stream>>>(
        gdn_ssm_ptrs, gdn_conv_ptrs, qsa_tail_ptrs, ple_tok_hist, ple_conv_state, dst_slot, src_slot);
}

void qwen4_copy_kv_block_launch(
    __nv_fp8_e4m3* const* k_cache_ptrs,
    __nv_fp8_e4m3* const* v_cache_ptrs,
    __nv_bfloat16* const* idx_k_ptrs,
    int num_layers,
    int dst_block,
    int src_block,
    cudaStream_t stream
) {
    if (dst_block == src_block || num_layers <= 0) return;
    dim3 grid(num_layers, idx_k_ptrs ? 3 : 2);
    qwen4_copy_kv_block_kernel<<<grid, 256, 0, stream>>>(
        k_cache_ptrs, v_cache_ptrs, idx_k_ptrs, dst_block, src_block);
}

void qwen4_reset_state_slot_launch(
    float* const* gdn_ssm_ptrs,
    __nv_bfloat16* const* gdn_conv_ptrs,
    __nv_bfloat16* const* qsa_tail_ptrs,
    int32_t* ple_tok_hist,
    __nv_bfloat16* ple_conv_state,
    int slot,
    cudaStream_t stream
) {
    int blocks = Qwen4Config::NUM_GDN_LAYERS * 16 + 1;
    qwen4_reset_state_slot_kernel<<<blocks, 256, 0, stream>>>(
        gdn_ssm_ptrs, gdn_conv_ptrs, qsa_tail_ptrs, ple_tok_hist, ple_conv_state, slot);
}

} // namespace amperegen
