#pragma once
#include "model/qwen4_config.hpp"
#include "runtime/cuda_utils.cuh"
#include "weights/weight_backend.hpp"
#include <cstdint>
#include <string>

namespace amperegen {

struct Qwen4ProbeResult {
    bool is_qwen4 = false;
    bool ok = false;
    bool has_mtp = false;
    std::string reason;
};

struct Qwen4HCWeights {
    __nv_bfloat16* hc_norm = nullptr;       // [8192]
    __nv_bfloat16* w_down = nullptr;        // [256, 8192] (first 256 rows of w_down_inj when has_inject; null in dense_fp8)
    __nv_bfloat16* w_up = nullptr;          // [8192, 256] (null in dense_fp8)
    __nv_bfloat16* w_inject = nullptr;      // [4, 8192] (rows 256..259 of w_down_inj or standalone in dense_fp8; nullptr for final mixer)
    __nv_bfloat16* w_down_inj = nullptr;    // [260, 8192] contiguous concat(w_down, w_inject) if has_inject else w_down (null in dense_fp8)
    QuantLinearWeight w_down_fp8;           // optional [256, 8192] FP8 E4M3 (dense_fp8 mode)
    QuantLinearWeight w_up_fp8;             // optional [8192, 256] FP8 E4M3 (dense_fp8 mode)
};

struct Qwen4GdnLayerWeights {
    __nv_bfloat16* w_qkvz_ba = nullptr;     // [12352, 2048] = concat(w_qkvz[12288], w_ba[64]) (null in dense_fp8)
    __nv_bfloat16* w_qkvz = nullptr;        // [12288, 2048] (rows 0..12287 of w_qkvz_ba; null in dense_fp8)
    __nv_bfloat16* w_ba = nullptr;          // [64, 2048]    (always BF16)
    __nv_bfloat16* conv1d_w = nullptr;      // [8192, 4]
    float* A_log = nullptr;                 // [32] FP32
    float* dt_bias = nullptr;               // [32] FP32
    __nv_bfloat16* norm_w = nullptr;        // [128] (plain RMSNormGated with sigmoid)
    __nv_bfloat16* w_out = nullptr;         // [2048, 4096] (null in dense_fp8)
    QuantLinearWeight w_qkvz_fp8;           // optional [12288, 2048] FP8 E4M3 (dense_fp8 mode)
    QuantLinearWeight w_out_fp8;            // optional [2048, 4096] FP8 E4M3 (dense_fp8 mode)
};

struct Qwen4QsaLayerWeights {
    __nv_bfloat16* w_qkv_iqk = nullptr;     // [9856, 2048] = concat(w_qkv[9216], w_index_qk[640]) (null in dense_fp8)
    __nv_bfloat16* w_qkv = nullptr;         // [9216, 2048] (null in dense_fp8)
    __nv_bfloat16* q_norm = nullptr;        // [256] (+1 GemmaRMSNorm)
    __nv_bfloat16* k_norm = nullptr;        // [256] (+1 GemmaRMSNorm)
    __nv_bfloat16* w_o = nullptr;           // [2048, 4096] (null in dense_fp8)
    __nv_bfloat16* w_index_qk = nullptr;    // [640, 2048]  (always BF16 for exact top-512 indexing)
    __nv_bfloat16* index_q_norm = nullptr;  // [128] (+1 GemmaRMSNorm)
    __nv_bfloat16* index_k_norm = nullptr;  // [128] (+1 GemmaRMSNorm)
    QuantLinearWeight w_qkv_fp8;            // optional [9216, 2048] FP8 E4M3 (dense_fp8 mode)
    QuantLinearWeight w_o_fp8;              // optional [2048, 4096] FP8 E4M3 (dense_fp8 mode)
};

struct Qwen4MoeLayerWeights {
    __nv_bfloat16* w_route_sh = nullptr;    // [1281, 2048] = concat(w_router[256], w_sh_gate_up[1024], w_sh_gate[1]) (null in dense_fp8)
    __nv_bfloat16* w_router = nullptr;      // [256, 2048] (always BF16 for exact top-8 routing)
    __nv_bfloat16* w_sh_gate_up = nullptr;  // [1024, 2048] = concat(shared gate[512], shared up[512]) (null in dense_fp8)
    __nv_bfloat16* w_sh_down = nullptr;     // [2048, 512] (null in dense_fp8)
    __nv_bfloat16* w_sh_gate = nullptr;     // [1, 2048] (always BF16)
    QuantLinearWeight w_sh_gate_up_fp8;     // optional [1024, 2048] FP8 E4M3 (dense_fp8 mode)
    QuantLinearWeight w_sh_down_fp8;        // optional [2048, 512] FP8 E4M3 (dense_fp8 mode)

    // NVFP4 group-16 routed experts (256 experts, inter=512, hidden=2048):
    //   w13_u8:     [256, 1024, 1024] uint8  (rows 0..511 gate, 512..1023 up; 2 E2M1 nibbles/byte)
    //   w13_scale:  [256, 1024, 128]  uint8  (FP8 E4M3 group-16 scales)
    //   w13_scale2: [256, 2]          float  ([e*2+0]=gate scale2, [e*2+1]=up scale2)
    //   w2_u8:      [256, 2048, 256]  uint8
    //   w2_scale:   [256, 2048, 32]   uint8  (FP8 E4M3 group-16 scales)
    //   w2_scale2:  [256]             float
    uint8_t* w13_u8 = nullptr;
    uint8_t* w13_scale = nullptr;
    float* w13_scale2 = nullptr;
    uint8_t* w2_u8 = nullptr;
    uint8_t* w2_scale = nullptr;
    float* w2_scale2 = nullptr;
    bool all_normal_scales = false; // Proven at load time: every FP8 E4M3 scale byte is in [0x08..0x7E]
};

struct Qwen4PleWeights {
    __nv_bfloat16* w_kv = nullptr;          // [10240, 2048] = concat(key_proj[8192], value_proj[2048])
    __nv_bfloat16* norm_key = nullptr;      // [8192]
    __nv_bfloat16* norm_query = nullptr;    // [8192]
    __nv_bfloat16* norm_conv = nullptr;     // [8192]
    __nv_bfloat16* conv1d_w = nullptr;      // [8192, 4]
    int64_t* d_multipliers = nullptr;       // [3]
    int64_t* d_head_offsets = nullptr;      // [16]
    int64_t* d_head_vocab_sizes = nullptr;  // [16]
    float ngram_weight_scale = 1.0f;

    // 128-shard FP8 E4M3 table concatenated into [ple_total_rows, 128]:
    // Either resident in GPU VRAM (ple_arena) or zero-copy pinned mapped host RAM (ple_host_buf).
    const uint8_t* d_ngram_table = nullptr; // device-accessible pointer (VRAM or mapped host)
    uint8_t* h_ngram_table_pinned = nullptr;// non-null if offloaded to pinned mapped host memory
    int64_t ngram_total_rows = 0;
    bool on_gpu = true;
};

struct Qwen4LayerWeights {
    bool is_qsa = false;
    Qwen4HCWeights attn_hc;
    Qwen4HCWeights mlp_hc;
    Qwen4GdnLayerWeights gdn;
    Qwen4QsaLayerWeights qsa;
    Qwen4MoeLayerWeights moe;
};

struct Qwen4MTPWeights {
    GpuArena arena;
    bool loaded = false;

    __nv_bfloat16* pre_fc_norm_embedding = nullptr; // [2048] (+1 GemmaRMSNorm)
    __nv_bfloat16* pre_fc_norm_hidden = nullptr;    // [8192] (+1 full GemmaRMSNorm)
    __nv_bfloat16* fc_embedding = nullptr;          // [2048, 2048]
    __nv_bfloat16* fc_hidden = nullptr;             // [2048, 2048]

    Qwen4HCWeights attn_hc;
    Qwen4HCWeights mlp_hc;
    Qwen4QsaLayerWeights qsa;

    // MTP MoE: NVFP4 quantized experts (0.45 GB, default) or BF16 stacked experts (1.61 GB)
    __nv_bfloat16* w_route_sh = nullptr;     // [1281, 2048] = concat(w_router[256], w_sh_gate_up[1024], w_sh_gate[1])
    __nv_bfloat16* w_router = nullptr;       // [256, 2048]
    __nv_bfloat16* w_sh_gate_up = nullptr;   // [1024, 2048]
    __nv_bfloat16* w_sh_down = nullptr;      // [2048, 512]
    __nv_bfloat16* w_sh_gate = nullptr;      // [1, 2048]
    __nv_bfloat16* w_experts_gate_up = nullptr; // [256, 1024, 2048] BF16 (only if bf16 mode)
    __nv_bfloat16* w_experts_down = nullptr;    // [256, 2048, 512] BF16 (only if bf16 mode)
    uint8_t* w13_u8 = nullptr;               // [256, 1024, 1024] NVFP4 E2M1 packed
    uint8_t* w13_scale = nullptr;            // [256, 1024, 128] FP8 E4M3 block16 scale
    float* w13_scale2 = nullptr;             // [256, 2] FP32
    uint8_t* w2_u8 = nullptr;                // [256, 2048, 256] NVFP4 E2M1 packed
    uint8_t* w2_scale = nullptr;             // [256, 2048, 32] FP8 E4M3 block16 scale
    float* w2_scale2 = nullptr;              // [256] FP32
    bool all_normal_scales = false;          // Proven at load time: every FP8 scale byte in [0x08..0x7E]

    Qwen4HCWeights final_mixer;
};

struct Qwen4Weights {
    GpuArena main_arena; // dense + NVFP4 experts (~20.5 GB dense_fp8+cpu_embed, ~23.8 GB BF16)
    GpuArena ple_arena;  // optional ~20.5 GB FP8 PLE table on GPU (empty if CPU-offloaded)

    __nv_bfloat16* embed_tokens = nullptr;         // [248320, 2048] device-accessible (VRAM or mapped pinned host)
    __nv_bfloat16* h_embed_tokens_pinned = nullptr;// non-null if offloaded to pinned mapped host memory
    bool embed_on_gpu = true;
    bool dense_fp8 = false;
    __nv_bfloat16* lm_head = nullptr;              // [248320, 2048] (null if lm_head_fp8 is used)
    QuantLinearWeight lm_head_fp8;                 // optional [248320, 2048] FP8 E4M3 (dense_fp8 mode)
    Qwen4HCWeights final_mixer;                    // hyper_connection_mixer (use_combine=false)
    Qwen4PleWeights ple;
    Qwen4LayerWeights layers[Qwen4Config::NUM_LAYERS];

    size_t vram_bytes() const { return main_arena.used() + ple_arena.used(); }
    void destroy();
};

Qwen4ProbeResult probe_qwen4_checkpoint(const std::string& model_dir);

// ple_offload:    "auto" (VRAM if >=56 GiB else pinned mapped host), "gpu", or "cpu".
// embed_offload:  "auto" (VRAM if >=28 GiB else pinned mapped host), "gpu", or "cpu".
// dense_fp8_mode: "auto" (FP8 dense if <28 GiB else BF16), "on"/"fp8", or "off"/"bf16".
void load_qwen4_weights(
    const std::string& model_dir,
    Qwen4Weights& out,
    const std::string& ple_offload,
    cudaStream_t stream,
    const std::string& embed_offload = "auto",
    const std::string& dense_fp8_mode = "auto");

void load_qwen4_mtp_weights(
    const std::string& model_dir,
    Qwen4MTPWeights& out,
    cudaStream_t stream);

} // namespace amperegen
