#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace amperegen {

// Dequantize MXFP8 (group_size=32, F8_E4M3 weights + U8 E8M0 scale_inv) row-major [N, K] -> BF16 [N, K].
// K must be a multiple of 32.
void launch_muse_vis_dequant_mxfp8_bf16(
    const uint8_t* w_fp8,
    const uint8_t* scale_e8m0,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Dequantize row-major ModelOpt NVFP4 (group_size=16, U8 packed [N, K/2], F8_E4M3 scale [N, K/16], scalar scale2)
// -> BF16 [N, K]. K must be a multiple of 16.
void launch_muse_vis_dequant_nvfp4_bf16(
    const uint8_t* w_u8,
    const uint8_t* w_scale_fp8,
    float scale2,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Permute rows via index map: dst[i, :] = src[indices[i], :] for i in [0, N).
// D must be a multiple of 8.
void launch_muse_vis_gather_rows(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int N,
    int D,
    cudaStream_t stream);

// Fused Muse-Glimmer pixel_shuffle downsample (merge_size=2 -> 4 sub-patches):
//   gathered = src[shuffle_index]                  // [N_out * 4, D]
//   dst[o, c * 4 + s] = gathered[o * 4 + s, c]     // [N_out, D * 4]
void launch_muse_vis_pixel_shuffle(
    const __nv_bfloat16* src,
    const int32_t* shuffle_index,
    __nv_bfloat16* dst,
    int num_out_tokens,
    int D,
    cudaStream_t stream);

// In-place weightless RMSNorm (MuseGlimmerModel.perception_emb_norm): x [N, D] BF16, eps = 1e-5.
void launch_muse_vis_weightless_rmsnorm(
    __nv_bfloat16* x,
    int N,
    int D,
    float eps,
    cudaStream_t stream);

// Scatter visual embeddings vis_embeds [K, H] into text residual [total_T, H] at tok_indices[0..K-1].
// H must be a multiple of 8.
void launch_muse_vis_scatter_embeds(
    const __nv_bfloat16* vis_embeds,
    const int32_t* tok_indices,
    __nv_bfloat16* residual,
    int K,
    int H,
    cudaStream_t stream);

} // namespace amperegen
