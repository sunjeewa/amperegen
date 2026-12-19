#pragma once
#include "model/muse_glimmer_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace amperegen {

struct MuseGlimmerProbeResult {
    bool is_muse_glimmer = false;
    bool ok = false;
    bool is_bf16 = false;
    bool is_nvfp4 = false;      // modelopt W4A16/NVFP4 group-16 checkpoint (host-dequant to BF16)
    int nvfp4_group_size = 0;
    bool has_vision = false;
    std::string quant_method;
    std::string reason;
    MuseGlimmerConfig cfg;
};

struct MuseGlimmerLayerWeights {
    __nv_bfloat16* input_layernorm = nullptr;            // [H] Centered (1+w), eps = rms_norm_eps
    __nv_bfloat16* post_attention_layernorm = nullptr;   // [H] Centered (1+w), eps = post_norm_eps
    __nv_bfloat16* pre_feedforward_layernorm = nullptr;  // [H] Centered (1+w), eps = rms_norm_eps
    __nv_bfloat16* post_feedforward_layernorm = nullptr; // [H] Centered (1+w), eps = post_norm_eps

    // Fused [q_proj(q_dim) | k_proj(kv_dim) | v_proj(kv_dim) | gate_proj(q_dim)], shape [qkvg_dim, H]
    __nv_bfloat16* w_qkvg = nullptr;
    __nv_bfloat16* w_o = nullptr;                        // [H, q_dim]

    // Fused [gate_proj(inter) | up_proj(inter)], shape [2 * inter, H]
    __nv_bfloat16* w_gate_up = nullptr;
    __nv_bfloat16* w_down = nullptr;                     // [H, inter]
};

struct MuseGlimmerWeights {
    MuseGlimmerConfig cfg;
    GpuArena arena;

    __nv_bfloat16* embed_tokens = nullptr; // [vocab_size, H] raw (un-normed; norm applied on lookup)
    __nv_bfloat16* final_norm = nullptr;   // [H] Plain RMSNorm (w, NOT 1+w!)
    __nv_bfloat16* lm_head = nullptr;      // [vocab_size, H]
    std::vector<MuseGlimmerLayerWeights> layers;

    size_t vram_bytes() const { return arena.used(); }

    void destroy() {
        arena.release();
        embed_tokens = nullptr;
        final_norm = nullptr;
        lm_head = nullptr;
        layers.clear();
    }
};

MuseGlimmerProbeResult probe_muse_glimmer_checkpoint(const std::string& model_dir);

void load_muse_glimmer_weights(
    const std::string& model_dir,
    MuseGlimmerWeights& out,
    cudaStream_t stream);

} // namespace amperegen
