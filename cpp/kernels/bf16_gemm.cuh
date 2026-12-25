#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace amperegen {

// Pre-allocate static split-K scratch buffer (8 MiB, CUDA-graph safe).
// Call once during model/context init before any CUDA graph capture.
void bf16_gemm_ensure_scratch();

// High-occupancy sm_80 BF16 Tensor Core small-M GEMM (1 <= M <= 16, K % 64 == 0).
// Computes C[b, M, N] = A[b, M, K] @ B[b, N, K]^T for b in [0..batch_count-1] on
// unmodified row-major BF16 weights (zero weight repacking, zero weight SMEM).
// Supports BF16 and/or FP32 output, optional accumulate (+= C), optional logit softcap
// (softcap * tanhf(val / softcap)), and SM-count-aware Split-K for small N.
void bf16_tc_gemm_tn_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    bool accumulate = false,
    float softcap = 0.0f,
    int batch_count = 1,
    int ld_c = 0);

// Fused 3-input QKV projection for Inkling-2-Mini non-shared visits (1 <= M <= 16, K % 64 == 0,
// N_q/N_k/N_v multiples of 32): single kernel launch computing
//   q_out[M, N_q] = q_in[M, K] @ w_packed[0..N_q-1]^T
//   k_out[M, N_k] = k_in[M, K] @ w_packed[N_q..N_q+N_k-1]^T
//   v_out[M, N_v] = v_in[M, K] @ w_packed[N_q+N_k..N_q+N_k+N_v-1]^T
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
    cudaStream_t stream);

// 1-step sm_80 BF16 Tensor Core GEMM for Inkling-2-Mini relative position logits:
//   Out[M_rows, 1024] = R_in[M_rows, 16] @ W_rel[16, 1024]  (row-major, zero cuBLAS!)
void bf16_tc_rel_proj_launch(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* W_rel,
    __nv_bfloat16* Out,
    int M_rows,
    cudaStream_t stream);

// Fused 2-output small-M BF16 TC GEMM (1 <= M <= 16, K % 64 == 0, N1 % 64 == 0):
//   C1[M, N1] = A[M, K] @ B[0..N1-1]^T
//   C2[M, N2] = A[M, K] @ B[N1..N1+N2-1]^T
// Ideal for fused GDN (w_qkvz 12288 | w_ba 64) and QSA (w_qkv 9216 | w_iqk 640)!
void bf16_tc_gemm_split2_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C1,
    __nv_bfloat16* C2,
    int M,
    int N1,
    int N2,
    int K,
    cudaStream_t stream);

// Fused 3-output small-M BF16 TC GEMM (1 <= M <= 16, K % 64 == 0, N1 % 16 == 0, N2 % 16 == 0):
//   C1[M, N1], C2[M, N2], C3[M, N3] from contiguous B[N1+N2+N3, K]
// Ideal for fused MoE router[256] | sh_gate_up[1024] | sh_gate[1]!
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
    cudaStream_t stream);

} // namespace amperegen
