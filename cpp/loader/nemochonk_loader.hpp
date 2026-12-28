#pragma once
#include "model/nemochonk_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <string>
#include <vector>

namespace amperegen {

struct NemoChonkProbeResult {
    bool is_nemochonk = false;
    bool ok = false;
    bool has_mtp = false;
    bool has_vision = false;
    std::string reason;
};

// Inspect <model_dir>/params.json and safetensors index to detect a qualified
// Mistral 5 NemoChonk-Nano-95B checkpoint.
NemoChonkProbeResult probe_nemochonk_checkpoint(const std::string& model_dir);

// Block-32 MXFP8 linear weight [N, K]: FP8 E4M3 data + UE8M0 uint8 scales [N, K/32].
// Also supports BF16 fallback if a checkpoint tensor has no qscale_weight.
struct NemoChonkLinearWeight {
    int rows = 0;
    int cols = 0;
    bool is_mxfp8 = false;
    __nv_fp8_e4m3* fp8 = nullptr; // [rows, cols] when is_mxfp8
    uint8_t* scale = nullptr;     // [rows, cols/32] UE8M0 when is_mxfp8
    __nv_bfloat16* bf16 = nullptr;// [rows, cols] when !is_mxfp8
};

struct NemoChonkWideConn {
    float* read_logit = nullptr;      // [3] FP32
    float* write_logit = nullptr;     // [3] FP32
    float* retention_logit = nullptr; // [3] FP32
};

struct NemoChonkBlockWeights {
    NemoChonkBlockSpec spec;

    // Pre-mixer norm + wide residual connection
    __nv_bfloat16* attn_norm = nullptr; // [3072] BF16
    NemoChonkWideConn attn_conn;

    // GDP weights (when spec.mixer == GDP)
    __nv_bfloat16* gdp_wqkv_gate = nullptr;   // [18432, 3072] BF16 (Q=3072, K=9216, V=4608, Gate=1536)
    __nv_bfloat16* gdp_w_decay_beta = nullptr;// [96, 3072] BF16 (decay=24, beta=72)
    __nv_bfloat16* gdp_conv_w = nullptr;      // [16896, 4] BF16 (Q, K, V conv1d taps)
    float* gdp_A_log = nullptr;               // [24] FP32
    float* gdp_dt_bias = nullptr;             // [24] FP32
    __nv_bfloat16* gdp_o_norm = nullptr;      // [1536] BF16
    __nv_bfloat16* gdp_wo = nullptr;          // [3072, 1536] BF16

    // DSA Sparse MQA weights (when spec.mixer == DSA)
    NemoChonkLinearWeight dsa_wqkv;           // [4608, 3072] (Q=4096, K=256, V=256)
    NemoChonkLinearWeight dsa_wo;             // [3072, 4096]
    __nv_bfloat16* idx_q_norm_w = nullptr;    // [3072] BF16 LayerNorm weight
    __nv_bfloat16* idx_q_norm_b = nullptr;    // [3072] BF16 LayerNorm bias
    NemoChonkLinearWeight idx_wq_b;           // [512, 3072]
    __nv_bfloat16* idx_wk_wproj = nullptr;    // [132, 3072] BF16 (wk=128, weights_proj=4)
    __nv_bfloat16* idx_k_norm_w = nullptr;    // [128] BF16 LayerNorm weight
    __nv_bfloat16* idx_k_norm_b = nullptr;    // [128] BF16 LayerNorm bias

    // FFN / MoE pre-norm + wide residual connection (when spec.ffn != None)
    __nv_bfloat16* ffn_norm = nullptr;        // [3072] BF16
    NemoChonkWideConn ffn_conn;

    // Dense FFN weights (when spec.ffn == Dense)
    NemoChonkLinearWeight dense_w1;           // [12288, 3072]
    NemoChonkLinearWeight dense_w2;           // [3072, 12288]

    // Latent MXFP4 MoE weights (when spec.ffn == MoE)
    float* shortcut_read_logit = nullptr;     // [3] FP32
    __nv_bfloat16* shortcut_pre_norm = nullptr;// [3072] BF16
    __nv_bfloat16* gate_weight = nullptr;     // [512, 3072] BF16
    float* router_biases = nullptr;           // [512] FP32
    __nv_bfloat16* latent_down_proj = nullptr;// [768, 3072] BF16
    __nv_bfloat16* latent_norm = nullptr;     // [768] BF16
    __nv_bfloat16* latent_up_proj = nullptr;  // [3072, 768] BF16
    NemoChonkLinearWeight shared_w1;          // [4096, 3072]
    NemoChonkLinearWeight shared_w2;          // [3072, 4096]
    uint8_t* moe_w1_mxfp4 = nullptr;          // [512, 4096, 384] U8
    uint8_t* moe_w1_scale = nullptr;          // [512, 4096, 24]  U8 UE8M0
    uint8_t* moe_w2_mxfp4 = nullptr;          // [512, 768, 2048] U8
    uint8_t* moe_w2_scale = nullptr;          // [512, 768, 128]  U8 UE8M0
};

struct NemoChonkMtpWeights {
    GpuArena arena;
    bool loaded = false;

    __nv_bfloat16* norm_e = nullptr;          // [3072] BF16
    __nv_bfloat16* norm_h = nullptr;          // [3072] BF16
    NemoChonkLinearWeight mtp_linear;         // [3072, 6144] (cat(norm_e(emb), norm_h(h)))
    __nv_bfloat16* final_norm = nullptr;      // [3072] BF16

    // Single-stream DSA + Shortcut Latent MoE block (`mtp_layers.0.*`)
    NemoChonkBlockWeights block;

    void destroy() {
        arena.release();
        loaded = false;
    }
};

struct NemoChonkWeights {
    GpuArena arena;

    std::vector<NemoChonkBlockSpec> block_specs;
    __nv_bfloat16* embed_weight = nullptr;    // [262144, 3072] BF16
    __nv_bfloat16* lm_head = nullptr;         // [262144, 3072] BF16
    __nv_bfloat16* final_norm = nullptr;      // [3072] BF16
    float* readout_logit = nullptr;           // [3] FP32

    std::vector<NemoChonkBlockWeights> blocks; // 40 blocks

    size_t main_weight_bytes = 0;
    size_t mtp_weight_bytes = 0;

    void destroy() {
        arena.release();
        blocks.clear();
        block_specs.clear();
    }
};

// Load NemoChonk-Nano-95B weights (and optional built-in MTP head) from sharded safetensors into VRAM.
void load_nemochonk_weights(
    const std::string& model_dir,
    NemoChonkWeights& out,
    NemoChonkMtpWeights* mtp_out,
    cudaStream_t stream);

} // namespace amperegen
