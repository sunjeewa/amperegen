#pragma once
#include "model/inkling2_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <string>

namespace amperegen {

struct Inkling2ProbeResult {
    bool is_inkling2 = false;
    bool ok = false;
    bool has_mtp = false;
    std::string reason;
};

// Inspect <model_dir>/config.json and safetensors presence to determine if this
// checkpoint is a qualified thinkingmachines/Inkling-2-Mini checkpoint.
Inkling2ProbeResult probe_inkling2_checkpoint(const std::string& model_dir);

struct Inkling2LayerWeights {
    bool is_local = true;
    bool is_core = false;
    bool is_nvfp4 = true;

    // Pre-attention norms
    __nv_bfloat16* attn_norm = nullptr;     // local layers: [2304]
    __nv_bfloat16* q_input_norm = nullptr;  // global layers: [2304]
    __nv_bfloat16* k_input_norm = nullptr;  // global layers: [2304]
    __nv_bfloat16* v_input_norm = nullptr;  // global layers: [2304]

    // Packed Q, R, Gate, Sink (+8 pad), K, V projections: [8608, 2304] BF16
    // Offsets: OFF_Q=0, OFF_R=3072, OFF_GATE=3456, OFF_SINK=6528, OFF_K=6560, OFF_V=7584
    __nv_bfloat16* w_qkv_packed = nullptr;
    __nv_bfloat16* w_o = nullptr;           // [2304, 3072] BF16

    // L2 clip scales + relative bias projection
    __nv_bfloat16* q_l2_scale = nullptr;    // [24, 128] BF16
    __nv_bfloat16* rel_l2_scale = nullptr;  // [24, 16] BF16
    __nv_bfloat16* rel_proj = nullptr;      // [16, 1024] BF16

    // K/V sconv weights
    __nv_bfloat16* k_sconv_w = nullptr;          // local: [1024, 4] BF16 (tap=0..3)
    __nv_bfloat16* v_sconv_w = nullptr;          // local: [1024, 4] BF16
    __nv_bfloat16* k_sconv_static_w = nullptr;   // global: [4, 1024] BF16 (lag=0..3)
    __nv_bfloat16* k_sconv_wproj = nullptr;      // global: [32, 2304] BF16
    __nv_bfloat16* v_sconv_static_w = nullptr;   // global: [4, 1024] BF16
    __nv_bfloat16* v_sconv_wproj = nullptr;      // global: [32, 2304] BF16

    // Post-attention and post-MLP static sconv weights + MLP norm
    __nv_bfloat16* attn_sconv_w = nullptr;  // [2304, 4] BF16
    __nv_bfloat16* mlp_norm = nullptr;      // [2304] BF16
    __nv_bfloat16* mlp_sconv_w = nullptr;   // [2304, 4] BF16

    // Looped core controllers (layers 6..17 only), stacked in order ("attn", "k", "v", "mlp")
    __nv_bfloat16* ctrl_down = nullptr;     // [4, 64, 4608] BF16
    __nv_bfloat16* ctrl_gain = nullptr;     // [4, 2304, 64] BF16
    __nv_bfloat16* ctrl_forget = nullptr;   // [4, 2304, 64] BF16

    // MoE router
    __nv_bfloat16* gate_weight = nullptr;   // [128, 2304] BF16
    float* gate_bias = nullptr;             // [128] FP32

    // MoE experts:
    // NVFP4 (layers 0..19):
    //   w13_u8: [128, 2304, 1152] uint8, w13_s_fp8: [128, 2304, 144] fp8_e4m3, w13_outer: [128] float (amax/denom)
    //   w2_u8:  [128, 2304, 576]  uint8, w2_s_fp8:  [128, 2304, 72]  fp8_e4m3, w2_outer:  [128] float (amax/denom)
    // MXFP8 (layers 20..23):
    //   w13_fp8: [128, 2304, 2304] fp8_e4m3, w13_s_u8: [128, 2304, 72] uint8 (UE8M0)
    //   w2_fp8:  [128, 2304, 1152] fp8_e4m3, w2_s_u8:  [128, 2304, 36] uint8 (UE8M0)
    uint8_t* w13_nvfp4 = nullptr;
    __nv_fp8_e4m3* w13_nvfp4_scale = nullptr;
    float* w13_nvfp4_outer = nullptr;
    float h_w13_nvfp4_outer[Inkling2Config::NUM_EXPERTS] = {};

    uint8_t* w2_nvfp4 = nullptr;
    __nv_fp8_e4m3* w2_nvfp4_scale = nullptr;
    float* w2_nvfp4_outer = nullptr;
    float h_w2_nvfp4_outer[Inkling2Config::NUM_EXPERTS] = {};

    __nv_fp8_e4m3* w13_mxfp8 = nullptr;
    uint8_t* w13_mxfp8_scale = nullptr;

    __nv_fp8_e4m3* w2_mxfp8 = nullptr;
    uint8_t* w2_mxfp8_scale = nullptr;
};

struct Inkling2Weights {
    GpuArena arena;

    __nv_bfloat16* embed_weight = nullptr;   // [201024, 2304] BF16
    __nv_bfloat16* embed_norm = nullptr;     // [2304] BF16
    __nv_bfloat16* final_norm = nullptr;     // [2304] BF16
    __nv_bfloat16* unembed_weight = nullptr; // [200058, 2304] BF16 (unpadded!)

    // Pre-scaled by 2304^-0.5 FP32 AttnRes queries:
    // attn_queries[l - 1]: [2304] for local l, [3, 2304] for global l (l = 1..23)
    float* attn_res_attn_q[Inkling2Config::NUM_LAYERS - 1] = {};
    float* attn_res_mlp_q[Inkling2Config::NUM_LAYERS] = {};
    float* attn_res_output_q = nullptr; // [2304]

    // Pre-scaled by 2304^-0.5 FP32 cross-pass loop queries:
    // [CORE_LEN=12, 4 ("attn","k","v","mlp"), 2304]
    float* loop_queries = nullptr;

    Inkling2LayerWeights layers[Inkling2Config::NUM_LAYERS];

    void destroy() { arena.release(); }
};

// Load Inkling-2-Mini LLM weights from <model_dir>/model-00001-of-00001.safetensors into GPU VRAM.
void load_inkling2_weights(const std::string& model_dir, Inkling2Weights& out, cudaStream_t stream);

} // namespace amperegen
