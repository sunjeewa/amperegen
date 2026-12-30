#pragma once
// Native sm_80+ CUDA kernels for FITQ 2.0 (Fewest-Instruction Trellis Quantization):
//   - Direct INT8 Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
//     across all 15 unified FITQ 2.0 trellis codes (fq0p5..fq6) + plain8 in canonical
//     input-major [K/16, N/16, W] tile order
//   - Fused Sylvester Hadamard input rotation + normative block-128 dynamic INT8
//     activation quantization (meta.a8_block_size = 128, ties-to-even, 1e-8 floor)
//   - Fused output inverse Hadamard + out_signs epilogue (rot_out 1..128)
//   - Mixed-code 256-expert Qwen4 routed MoE decode & grouped prefill (per-expert fq0p5..fq6/plain8)
//   - Lookup tables: int8row, packedrow, and exact BF16 (embed_tokens, Qwen4 PLE n-gram table)
//   - Load-time GPU unpack & unrotate to BF16 (e.g., Vision tower, DFlash2 small layers)
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
// Apache-2.0 / CC-BY-4.0.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace amperegen {

// Code IDs matching FitqCode enum in loader/fitq.hpp:
//   0=fq0p5, 1=fq0p75, 2=fq1, 3=fq1p25, 4=fq1p5, 5=fq1p75, 6=fq2, 7=fq2p5,
//   8=fq3, 9=fq3p5, 10=fq4, 11=fq4p5, 12=fq5, 13=fq5p5, 14=fq6, 15=plain8
struct FitqLinearWeight {
    const void* data = nullptr;          // packed: uint32_t* streams [K/16, N/16, W]; plain8: uint8_t* [N, K]
    const float* s_row_eff = nullptr;    // [N] FP32 = unit * s_row[r] (unit=1 for plain8)
    const uint32_t* in_signs = nullptr;  // [ceil(K/32)] bits (nullptr iff rot_in == 1)
    const uint32_t* out_signs = nullptr; // [ceil(N/32)] bits (nullptr iff rot_out == 1)
    int N = 0;
    int K = 0;
    uint16_t rot_in = 1;
    uint16_t rot_out = 1;
    uint16_t a8_block_size = 128;        // 0 = whole-token A8, else power-of-2 >= 16 (default 128)
    uint8_t code_id = 0;

    bool valid() const { return data != nullptr && s_row_eff != nullptr && N > 0 && K > 0; }
};

struct FitqExpertDesc {
    const void* data = nullptr;
    const float* s_row_eff = nullptr;
    const uint32_t* in_signs = nullptr;
    const uint32_t* out_signs = nullptr;
    uint16_t rot_in = 1;
    uint16_t rot_out = 1;
    uint8_t code_id = 0;
    uint8_t pad[3] = {0, 0, 0};
};

// int8row lookup table (u8[R, d] + fp16 scale[R]); may reside in GPU VRAM or zero-copy pinned mapped host RAM.
struct FitqInt8RowTable {
    const uint8_t* u8 = nullptr;      // [R, d] device-accessible pointer
    const uint16_t* scale = nullptr;  // [R] fp16 bits, device-accessible pointer
    int64_t num_rows = 0;
    int dim = 0;
    bool valid() const { return u8 != nullptr && scale != nullptr && num_rows > 0 && dim > 0; }
};

// packedrow lookup table (streams[R, row_words] + fp16 scale[R]).
struct FitqPackedRowTable {
    const uint32_t* streams = nullptr; // [R, row_words] device-accessible pointer
    const uint16_t* scale = nullptr;   // [R] fp16 bits, device-accessible pointer
    int64_t num_rows = 0;
    int dim = 0;
    int row_words = 0;
    float unit = 1.0f;
    uint8_t code_id = 0;
    bool valid() const { return streams != nullptr && scale != nullptr && num_rows > 0 && dim > 0; }
};

// Reusable block-A8 activation, split-K, and prefill cuBLAS scratch for FITQ 2.0 linear layers.
struct FitqActScratch {
    int8_t* a_i8 = nullptr;              // [max_tokens, max_K] (e.g. max_tokens * 8192)
    float* act_scale = nullptr;          // [max_tokens, max_a8_blocks] (e.g. max_tokens * 512 for K<=8192, b_a8>=16)
    float* act_wsum = nullptr;           // [max_tokens] = sum_b (act_scale[m, b] * sum_{k in b} a_i8[m, k])
    float* splitk_buf = nullptr;         // [split_k * M * N] FP32 (e.g. 8 MiB = 2,097,152 floats)
    size_t splitk_floats = 0;            // capacity of splitk_buf in floats (0 defaults to 524,288)
    __nv_bfloat16* bf16_w_scratch = nullptr; // optional [max_N * max_K] rotated-basis BF16 unpack buffer for prefill cuBLAS
    size_t bf16_w_scratch_elems = 0;     // capacity of bf16_w_scratch in BF16 elements (e.g. 8192 * 2048 = 16M)
    __nv_bfloat16* x_rot_bf16 = nullptr; // optional [max_tokens, max_K] rotated BF16 input for prefill cuBLAS
};

// Compute effective block size b_a8 = min(a8_block_size, largest_pow2_divisor(K)) (or K if a8_block_size == 0).
inline int fitq_kernel_effective_b_a8(int K, int a8_block_size) {
    if (K <= 0) return 0;
    if (a8_block_size <= 0) return K;
    int p2 = K & -K;
    return (a8_block_size < p2) ? a8_block_size : p2;
}

// 1) Fused input rotation R_in(x) + normative block-A8 symmetric INT8 quantization (FORMAT.md §4).
//    Supports any power-of-two rot_in dividing K and any b_a8 in {16, 32, 64, 128, ..., K}.
//    Writes:
//      a_i8_out[M, K]
//      act_scale_out[M, K / b_a8]
//      act_wsum_out[M] = sum_{b=0}^{K/b_a8 - 1} act_scale[m, b] * (float)(sum_{k in b} a_i8[m, k])
void fitq_rot_in_quant_a8_launch(
    const __nv_bfloat16* x_bf16,    // [M, K]
    const uint32_t* in_signs,       // [ceil(K/32)] or nullptr when rot_in == 1
    int8_t* a_i8_out,               // [M, K]
    float* act_scale_out,           // [M, n_blocks]
    float* act_wsum_out,            // [M]
    int M,
    int K,
    int rot_in,
    int a8_block_size,
    cudaStream_t stream);

// Same as above but taking FP32 input (used for exact e2e_256x512 conformance testing!).
void fitq_rot_in_quant_a8_f32_launch(
    const float* x_f32,             // [M, K]
    const uint32_t* in_signs,       // [ceil(K/32)] or nullptr when rot_in == 1
    int8_t* a_i8_out,               // [M, K]
    float* act_scale_out,           // [M, n_blocks]
    float* act_wsum_out,            // [M]
    int M,
    int K,
    int rot_in,
    int a8_block_size,
    cudaStream_t stream);

// 2) Core FITQ 2.0 INT8 Tensor Core GEMM on pre-rotated block-A8 activations:
//    Y[M, N] (with output row stride ld_y, default N) = R_out^-1( W_tilde * (a_i8 * act_scale) ) -> BF16.
//    Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 across all 15 fq codes + plain8!
void fitq_gemm_prequant_launch(
    const int8_t* a_i8,             // [M, K]
    const float* act_scale,         // [M, K / b_a8]
    const float* act_wsum,          // [M]
    const FitqLinearWeight& W,
    __nv_bfloat16* Y,               // [M, ld_y]
    float* d_splitk_buf,            // optional FP32 scratch for small-M split-K
    int M,
    cudaStream_t stream,
    int ld_y = 0,
    size_t splitk_floats = 0);

// FP32 output variant (for exact conformance verification against vectors_v2/e2e_256x512).
void fitq_gemm_prequant_f32_launch(
    const int8_t* a_i8,             // [M, K]
    const float* act_scale,         // [M, K / b_a8]
    const float* act_wsum,          // [M]
    const FitqLinearWeight& W,
    float* Y_f32,                   // [M, N]
    int M,
    cudaStream_t stream);

// Fast rotated-basis BF16 prefill helpers (M >= 128):
//   1) Rotate X [M, K] by R_in -> X_rot [M, K] BF16 (zero-SMEM warp-H128 when rot_in==128).
//   2) Unpack W_tilde [N, K] to BF16 (no weight unrotate!), run cuBLAS BF16 Tensor Core GEMM,
//      then apply R_out^-1 in-place on Y [M, N].
void fitq_rot_in_bf16_launch(
    const __nv_bfloat16* x_bf16,
    const uint32_t* in_signs,
    __nv_bfloat16* x_rot_out,
    int M,
    int K,
    int rot_in,
    cudaStream_t stream);

void fitq_gemm_prefill_bf16_prerot_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* x_rot_bf16,
    const FitqLinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* d_bf16_w_scratch,
    int M,
    cudaStream_t stream,
    int ld_y = 0);

// Convenience: rotate + block-A8 quantize X (or rotated-basis cuBLAS BF16 when M >= 128 & scratch available).
void fitq_linear_launch(
    const __nv_bfloat16* X,
    const FitqLinearWeight& W,
    __nv_bfloat16* Y,
    FitqActScratch& scratch,
    int M,
    cudaStream_t stream,
    int ld_y = 0,
    cublasHandle_t cublas = nullptr);

// 3) Mixed-code Qwen4 FITQ 2.0 Routed MoE (256 experts, each with independent code_id in fq0p5..fq6 / plain8):
//    - Decode / Verify (T <= 16): groups active experts, runs W13 -> fused SwiGLU+R_in(down)+block128-A8 -> W2!
void qwen4_moe_fitq_decode_launch(
    const __nv_bfloat16* x_in,          // [T, 2048]
    const int32_t* topk_ids,            // [T, 8]
    const float* topk_weights,          // [T, 8]
    const uint32_t* w13_in_signs,       // [64] shared layer-wide sign_in for gate_up (rot_in=128)
    uint16_t w13_rot_in,                // 128 (or any pow2 <= 2048)
    int a8_block_size,                  // 128 (or 0 for whole-token)
    const FitqExpertDesc* d_w13_descs,  // [256]
    const FitqExpertDesc* d_w2_descs,   // [256]
    int8_t* d_x_i8,                     // [T, 2048]
    float* d_x_scale,                   // [T, 16] (or [T, 2048/b_a8])
    float* d_x_wsum,                    // [T]
    __nv_bfloat16* d_w13_out,           // [T * 8, 1024]
    int8_t* d_mid_i8,                   // [T * 8, 512]
    float* d_mid_scale,                 // [T * 8, 4] (or [T * 8, 512/b_a8])
    float* d_mid_wsum,                  // [T * 8]
    float* d_partial_f32,               // [T * 8, 2048]
    int32_t* d_grp_buf,                 // [T * 8 * 6]
    __nv_bfloat16* out,                 // [T, 2048] (nullptr if caller reduces d_partial_f32 later)
    int T,
    cudaStream_t stream,
    bool already_grouped = false);

//    - Grouped Prefill & Batched Verify (T > 16): 100%-GPU, zero-sync, CUDA-graph safe!
void qwen4_moe_fitq_prefill_launch(
    const __nv_bfloat16* x_in,          // [T, 2048]
    const int32_t* topk_ids,            // [T, 8]
    const float* topk_weights,          // [T, 8]
    const uint32_t* w13_in_signs,       // [64]
    uint16_t w13_rot_in,                // 128
    int a8_block_size,                  // 128
    const FitqExpertDesc* d_w13_descs,  // [256]
    const FitqExpertDesc* d_w2_descs,   // [256]
    int32_t* d_cur,                     // [256]
    int4* d_tile_meta,                  // [max_pf_tiles]
    int32_t* d_num_tiles,               // [1]
    int32_t* d_tok_idx,                 // [T * 8]
    int32_t* d_src2dst,                 // [T * 8]
    float* d_w_sorted,                  // [T * 8]
    int8_t* d_x_i8,                     // [T, 2048]
    float* d_x_scale,                   // [T, 16]
    float* d_x_wsum,                    // [T]
    __nv_bfloat16* d_w13_sorted,        // [T * 8, 1024]
    int8_t* d_mid_i8_sorted,            // [T * 8, 512]
    float* d_mid_scale_sorted,          // [T * 8, 4]
    float* d_mid_wsum_sorted,           // [T * 8]
    __nv_bfloat16* d_out_sorted,        // [T * 8, 2048]
    __nv_bfloat16* out,                 // [T, 2048]
    int T,
    cudaStream_t stream,
    const __nv_bfloat16* sh_down = nullptr,
    const __nv_bfloat16* w_sh_gate = nullptr,
    int32_t* d_expert_sorted = nullptr,
    int force_tile_m = 0);

// 4) FITQ 2.0 Lookup Tables (int8row, exact BF16, packedrow):
//    - Qwen4 embed_tokens int8row -> repeat 4x into hc_hidden [T, 8192]
void qwen4_fitq_embed_int8row_repeat_hc_launch(
    const int32_t* token_ids,
    const FitqInt8RowTable& embed,
    __nv_bfloat16* hc_out,
    int T,
    cudaStream_t stream);

//    - Single-copy int8row embedding lookup [T, H] (used by Qwen4 MTP & DFlash2 draft model!)
void fitq_embed_int8row_lookup_launch(
    const int32_t* token_ids,
    const FitqInt8RowTable& embed,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream);

//    - Qwen4 PLE n-gram gather from int8row table [total_rows, 128] (VRAM or pinned mapped host)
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
    cudaStream_t stream);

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
    cudaStream_t stream);

//    - Qwen4 PLE n-gram gather from exact BF16 table [total_rows, 128] (VRAM or pinned mapped host)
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
    cudaStream_t stream);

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
    cudaStream_t stream);

//    - Qwen4 PLE n-gram gather from packedrow table [total_rows, 128] (VRAM or pinned mapped host)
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
    cudaStream_t stream);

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
    cudaStream_t stream);

// 5) Load-time GPU unpack & unrotate helper (for Vision tower, HC BF16 unpack, or DFlash2 small layers):
//    Unpacks a FITQ 2.0 packed/plain8 matrix [N, K] on GPU into original-basis row-major BF16 [N, K].
void fitq_dequant_unrotate_to_bf16_launch(
    const FitqLinearWeight& W,
    __nv_bfloat16* d_bf16_out,      // [N, K]
    float* d_f32_tmp,               // [N, K] scratch
    cudaStream_t stream);

} // namespace amperegen
