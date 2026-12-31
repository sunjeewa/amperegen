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

// One fused NVFP4 matrix packed into warp-MMA tiles: checkpoint matrices are
// GPU-repacked at load time (uint4[N/16, K/64, 32] weights + uint2[N/16, K/64,
// 8] scales, see qwen4_pack_nvfp4_*_mma_launch). Fused matrices (qkvg,
// gate_up) concatenate independently-packed sources along rows; each source
// keeps its own global scale2 (exposed per-n16-tile via tile_s2).
struct MuseGlimmerNvfp4Fused {
    struct Source {
        size_t row_begin = 0; // row offset of this source inside the fused matrix
        size_t rows = 0;
        float scale2 = 0.0f;
    };
    uint8_t* u8 = nullptr;     // packed tiles [N/16, K/64, 32]
    uint8_t* scale = nullptr;  // packed tiles [N/16, K/64, 8]
    float* tile_s2 = nullptr;  // [N/16] per-tile global scale
    size_t N = 0;
    size_t K = 0;
    bool m16n8k64_layout = false; // true when u8 is packed in native Blackwell m16n8k64 layout
    std::vector<Source> sources;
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

    // Packed NVFP4 equivalents (populated when MuseGlimmerWeights::nvfp4_packed;
    // the w_* BF16 pointers above stay null in that mode).
    MuseGlimmerNvfp4Fused p_qkvg, p_o, p_gate_up, p_down;
};

// Packed NVFP4 (modelopt g16) weights: checkpoint matrices are GPU-repacked at
// load time into the warp-MMA tile layout (uint4[N/16, K/64, 32] weights +
// uint2[N/16, K/64, 8] scales, see qwen4_pack_nvfp4_*_mma_launch) and kept
// packed on GPU (~4.5x smaller than BF16). Fused matrices (qkvg, gate_up)
// concatenate independently-packed sources along rows; each source keeps its
// own global scale2 (per-n16-tile via tile_s2). The embedding stays UNPACKED
// row-major (only ever read as whole rows by the gather kernel).
struct MuseGlimmerNvfp4Packed {
    // Per-layer fused matrices live in MuseGlimmerLayerWeights (p_qkvg,
    // p_o, p_gate_up, p_down); only the vocab-sized matrices and shared
    // resources are top-level.
    MuseGlimmerNvfp4Fused lm_head;

    uint8_t* embed_u8 = nullptr;     // [V, H/2] row-major (unpacked)
    uint8_t* embed_scale = nullptr;  // [V, H/16] row-major E4M3 (unpacked)
    float embed_scale2 = 0.0f;

    // Tile-sliced BF16 scratch (in weights arena) for prefill dequant + cuBLAS.
    // Sized to 256 MiB (134M BF16 elems: fits qkvg/o/down in 1 shot, tiles gate_up in 2 shots).
    __nv_bfloat16* scratch = nullptr;
    size_t scratch_bytes = 0;

    // True when every E4M3 group-scale byte in the checkpoint is normal
    // (proven at load time) -> fast branchless scale decode template.
    bool all_normal_scales = false;
};

struct MuseGlimmerWeights {
    MuseGlimmerConfig cfg;
    GpuArena arena;

    __nv_bfloat16* embed_tokens = nullptr; // [vocab_size, H] raw (un-normed; norm applied on lookup)
    __nv_bfloat16* final_norm = nullptr;   // [H] Plain RMSNorm (w, NOT 1+w!)
    __nv_bfloat16* lm_head = nullptr;      // [vocab_size, H]
    std::vector<MuseGlimmerLayerWeights> layers;

    // Phase-2 packed NVFP4 path (null/empty for BF16 checkpoints and for the
    // phase-1 host-dequant fallback which populates the BF16 buffers above).
    bool nvfp4_packed = false;
    MuseGlimmerNvfp4Packed nvfp4;

    size_t vram_bytes() const { return arena.used(); }

    void destroy() {
        arena.release();
        embed_tokens = nullptr;
        final_norm = nullptr;
        lm_head = nullptr;
        layers.clear();
        nvfp4_packed = false;
        nvfp4 = MuseGlimmerNvfp4Packed{};
    }
};

MuseGlimmerProbeResult probe_muse_glimmer_checkpoint(const std::string& model_dir);

void load_muse_glimmer_weights(
    const std::string& model_dir,
    MuseGlimmerWeights& out,
    cudaStream_t stream,
    bool force_nvfp4_bf16_dequant = false);

} // namespace amperegen
