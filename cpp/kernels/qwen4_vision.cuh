#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace amperegen {

// Add patch_embed bias + 4-tap bilinear interpolated pos_embed to [N, hidden_size] BF16 in-place.
void qwen4_vision_add_bias_pos_embed_launch(
    __nv_bfloat16* x,
    const __nv_bfloat16* patch_bias,
    const __nv_bfloat16* pos_embed,
    const int32_t* interp_indices,
    const float* interp_weights,
    int N,
    int hidden_size,
    cudaStream_t stream);

// Exact nn.LayerNorm(D, eps=1e-6) with weight and bias: x [N, D] -> out [N, D] BF16.
void qwen4_vision_layernorm_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int N,
    int D,
    float eps,
    cudaStream_t stream);

// Add qkv_bias [3*H*D], split [N, 3, H, D] -> q, k, v [N, H, D], and apply 2D axial Vision RoPE
// (rot_pos_ids [N, 2] = (h, w), rope_theta=10000.0) to q and k.
void qwen4_vision_qkv_bias_rope_launch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* qkv_bias,
    const int32_t* rot_pos_ids,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int N,
    int num_heads,
    int head_dim,
    float rope_theta,
    cudaStream_t stream);

// O(N)-memory bidirectional variable-length FlashAttention across image segments cu_seqlens[0..num_segs].
// q, k, v, out: [N, num_heads, head_dim] BF16 (optimized for head_dim == 72, supports <= 128).
void qwen4_vision_flash_attn_launch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const int32_t* cu_seqlens,
    int num_segs,
    __nv_bfloat16* out,
    int N,
    int num_heads,
    int head_dim,
    cudaStream_t stream);

// Fused bias + residual add: residual[n, d] = bf16(residual[n, d] + x[n, d] + bias[d]).
void qwen4_vision_bias_residual_launch(
    __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N,
    int D,
    cudaStream_t stream);

// Fused bias + GELU in-place on [N, D] BF16 (tanh_approx=true for gelu_pytorch_tanh, false for exact erf GELU).
void qwen4_vision_bias_gelu_launch(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N,
    int D,
    bool tanh_approx,
    cudaStream_t stream);

// Add bias [D] in-place to [N, D] BF16.
void qwen4_vision_add_bias_launch(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N,
    int D,
    cudaStream_t stream);

// Scatter visual embeddings vis_embeds [K, hidden_size] (repeated 4x across HC streams)
// into hc_hidden [total_T, 4 * hidden_size] at token indices tok_indices[0..K-1].
void qwen4_scatter_vision_embeds_hc_launch(
    const __nv_bfloat16* vis_embeds,
    const int32_t* tok_indices,
    __nv_bfloat16* hc_hidden,
    int K,
    int hidden_size,
    cudaStream_t stream);

} // namespace amperegen
