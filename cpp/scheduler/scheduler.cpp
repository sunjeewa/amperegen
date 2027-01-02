#include "scheduler/scheduler.hpp"
#include "kernels/kernels.cuh"
#include "kernels/muse_glimmer_kernels.cuh"
#include "loader/nvfp4_dequant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>

namespace amperegen {

namespace {

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float next_uniform(uint64_t& state) {
    return (float)(splitmix64(state) >> 40) * (1.0f / 16777216.0f);
}

inline void atomic_add_double(std::atomic<double>& target, double delta) {
    double cur = target.load(std::memory_order_relaxed);
    while (!target.compare_exchange_weak(cur, cur + delta, std::memory_order_relaxed)) {}
}

inline void atomic_max_double(std::atomic<double>& target, double val) {
    double cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

inline std::string local_timestamp() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf {};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm_buf);
    return buf;
}

} // namespace

void Scheduler::init(const EngineConfig& config) {
    cfg = config;
    if (cfg.explicit_blackwell_fp4 || cfg.blackwell_fp4 != "auto") {
        BlackwellFp4Mode mode = BlackwellFp4Mode::Auto;
        if (!parse_blackwell_fp4_mode(cfg.blackwell_fp4, mode)) {
            throw std::runtime_error("Invalid --blackwell-fp4 value '" + cfg.blackwell_fp4 +
                                     "' (expected: auto | on | off)");
        }
        set_blackwell_fp4_mode(mode);
    }
    detected_gpus_ = enumerate_gpus(/*query_free_vram=*/false);
    if (!detected_gpus_.empty()) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 ||
            static_cast<size_t>(cur_dev) >= detected_gpus_.size()) {
            cur_dev = 0;
        }
        nvml_.init(detected_gpus_[static_cast<size_t>(cur_dev)].pci_bus_id);
    }

    auto muse_probe = probe_muse_glimmer_checkpoint(cfg.model_dir);
    auto nemo_probe = muse_probe.is_muse_glimmer ? NemoChonkProbeResult{} : probe_nemochonk_checkpoint(cfg.model_dir);
    auto q4_probe = (muse_probe.is_muse_glimmer || nemo_probe.is_nemochonk)
        ? Qwen4ProbeResult{} : probe_qwen4_checkpoint(cfg.model_dir);
    auto ink_probe = (muse_probe.is_muse_glimmer || nemo_probe.is_nemochonk || q4_probe.is_qwen4)
        ? Inkling2ProbeResult{} : probe_inkling2_checkpoint(cfg.model_dir);
    if (nemo_probe.is_nemochonk) {
        if (!nemo_probe.ok) {
            throw std::runtime_error("NemoChonk checkpoint qualification failed: " + nemo_probe.reason);
        }
        model_family_ = ModelFamily::NEMOCHONK;
        nemochonk_has_mtp_ = nemo_probe.has_mtp;
        enable_nemochonk_mtp_ = nemo_probe.has_mtp && config.enable_dflash;
        cfg.enable_dflash = false;
        if (enable_nemochonk_mtp_) {
            if (!cfg.explicit_block_size) {
                cfg.block_size = NemoChonkConfig::MTP_DEFAULT_BLOCK_SIZE; // 4 (1 anchor + 3 drafts)
            } else {
                cfg.block_size = std::max(2, std::min(NemoChonkConfig::MTP_MAX_BLOCK_SIZE, cfg.block_size));
            }
        } else {
            cfg.block_size = 1;
        }

        nemochonk.init_context();
        nemochonk.load_weights(cfg.model_dir, enable_nemochonk_mtp_);
        if (cfg.prefix_cache_slots < 0) cfg.prefix_cache_slots = 0;

        {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 4096) {
                cfg.chunked_prefill_size = (free_b >= (18ULL * 1024 * 1024 * 1024)) ? 4096 : 2048;
            }
            if (!cfg.explicit_max_running && cfg.max_running_requests > 8) {
                cfg.max_running_requests = (free_b >= (14ULL * 1024 * 1024 * 1024)) ? 8 : 4;
            }
            if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 8) {
                cfg.prefix_cache_slots = (free_b >= (14ULL * 1024 * 1024 * 1024)) ? 8 : 4;
            }

            int active_slots = cfg.max_running_requests + 2;
            // Per-slot: 32 GDP FP32 SSM [24,64,128] (24 MiB) + 32 GDP BF16 conv [16896,3] (3.1 MiB) + cached logits (0.5 MiB)
            size_t gdp_per_slot = (size_t)NemoChonkConfig::NUM_GDP_LAYERS *
                                  ((size_t)NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_V_DIM_PER_HEAD *
                                   NemoChonkConfig::GDP_K_DIM_PER_HEAD * sizeof(float) +
                                   (size_t)NemoChonkConfig::GDP_CONV_DIM * 3 * sizeof(__nv_bfloat16));
            size_t logits_per_slot = (size_t)NemoChonkConfig::VOCAB_SIZE * sizeof(__nv_bfloat16);
            size_t bytes_per_slot = gdp_per_slot + logits_per_slot + 65536ULL;
            size_t ws_est = (size_t)cfg.chunked_prefill_size * 420000ULL +
                            (size_t)cfg.max_running_requests * (size_t)std::max(1, cfg.block_size) * 28000000ULL +
                            (320ULL * 1024 * 1024);
            size_t headroom_b = 1536ULL * 1024 * 1024;
            size_t base_fixed = ws_est + (size_t)active_slots * bytes_per_slot + headroom_b;
            size_t avail_pools = (free_b > base_fixed) ? (free_b - base_fixed) : 0;

            if (!cfg.explicit_kv_pool || cfg.kv_pool_bytes == 0 || cfg.kv_pool_bytes > avail_pools) {
                size_t max_cache_b = avail_pools / 4;
                int fit_cache = (bytes_per_slot > 0) ? (int)(max_cache_b / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > fit_cache) cfg.prefix_cache_slots = fit_cache;
                size_t kv_avail = (avail_pools > (size_t)cfg.prefix_cache_slots * bytes_per_slot)
                    ? (avail_pools - (size_t)cfg.prefix_cache_slots * bytes_per_slot) : 0;
                size_t kv_target = cfg.explicit_kv_pool ? std::min(cfg.kv_pool_bytes, kv_avail) : kv_avail;
                kv_target = (kv_target / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                cfg.kv_pool_bytes = std::max<size_t>(kv_target, 256ULL * 1024 * 1024);
                fprintf(stderr,
                        "[scheduler] Auto-sized NemoChonk for %.1f GiB GPU: kv_pool=%.2f GiB, prefix_cache=%d, max_running=%d, chunk=%d (free=%.2f GiB)\n",
                        total_b / 1073741824.0, cfg.kv_pool_bytes / 1073741824.0,
                        cfg.prefix_cache_slots, cfg.max_running_requests, cfg.chunked_prefill_size, free_b / 1073741824.0);
            } else {
                int max_safe_cache = (avail_pools > cfg.kv_pool_bytes && bytes_per_slot > 0)
                    ? (int)((avail_pools - cfg.kv_pool_bytes) / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > max_safe_cache) {
                    fprintf(stderr, "[scheduler] Clamping NemoChonk prefix_cache_slots %d -> %d (free=%.2f GiB)\n",
                            cfg.prefix_cache_slots, max_safe_cache, free_b / 1073741824.0);
                    cfg.prefix_cache_slots = max_safe_cache;
                }
            }
        }

        int active_slots = cfg.max_running_requests + 2;
        int max_slots = active_slots + cfg.prefix_cache_slots;
        nemochonk.init_workspace_and_pools(
            cfg.chunked_prefill_size,
            max_slots,
            cfg.max_running_requests,
            std::max(1, cfg.block_size),
            cfg.kv_pool_bytes);
    } else if (muse_probe.is_muse_glimmer) {
        if (!muse_probe.ok) {
            throw std::runtime_error("MuseGlimmer checkpoint qualification failed: " + muse_probe.reason);
        }
        model_family_ = ModelFamily::MUSE_GLIMMER;
        enable_muse_dflash_ = config.enable_dflash && cfg.explicit_draft_dir && !cfg.draft_dir.empty();
        cfg.enable_dflash = false;
        DFlash2Spec dflash_spec = DFlash2Spec::muse_glimmer();
        if (enable_muse_dflash_) {
            dflash_spec = parse_dflash2_spec(cfg.draft_dir);
            if (!cfg.explicit_block_size) {
                cfg.block_size = std::max(2, std::min(DFlash2Config::MAX_BLOCK_SIZE, dflash_spec.block_size));
            } else {
                cfg.block_size = std::max(2, std::min(DFlash2Config::MAX_BLOCK_SIZE, cfg.block_size));
            }
        } else {
            cfg.block_size = 1;
        }

        muse_glimmer.init_context();
        muse_glimmer.load_weights(cfg.model_dir, cfg.muse_nvfp4_bf16_dequant);

        // Optional Muse-Glimmer 50-layer ViT vision encoder (~1.75 GiB MXFP8+NVFP4 / ~3.75 GiB BF16)
        {
            size_t vf = 0, vt = 0;
            CUDA_CHECK(cudaMemGetInfo(&vf, &vt));
            bool want_vision = false;
            if (cfg.vision_mode == "on" || cfg.vision_mode == "1" || cfg.vision_mode == "true") {
                want_vision = true;
            } else if (cfg.vision_mode == "off" || cfg.vision_mode == "0" || cfg.vision_mode == "false") {
                want_vision = false;
            } else {
                want_vision = (vt >= (26ULL * 1024 * 1024 * 1024)) && (vf >= (6ULL * 1024 * 1024 * 1024));
            }
            if (want_vision) {
                bool ok = muse_vision.load_weights(cfg.model_dir, muse_glimmer.ctx.stream, cfg.vision_max_pixels);
                if (!ok && (cfg.vision_mode == "on" || cfg.vision_mode == "1" || cfg.vision_mode == "true")) {
                    throw std::runtime_error("--vision on requested, but checkpoint has no model.vision_tower.* weights");
                }
            }
        }

        if (cfg.prefix_cache_slots < 0) cfg.prefix_cache_slots = 0;

        {
            const auto& mc = muse_glimmer.weights.cfg;
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            bool compact_vram = (free_b < (14ULL * 1024 * 1024 * 1024));
            if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 4096) {
                cfg.chunked_prefill_size = (free_b >= (18ULL * 1024 * 1024 * 1024)) ? 4096 : 2048;
            }
            if (compact_vram && !cfg.explicit_chunk_size && cfg.chunked_prefill_size > 2048) {
                cfg.chunked_prefill_size = 2048;
            }
            if (!cfg.explicit_max_running && cfg.max_running_requests > 8) {
                cfg.max_running_requests = (free_b >= (16ULL * 1024 * 1024 * 1024)) ? 8 : 4;
            }
            if (compact_vram && !cfg.explicit_max_running && cfg.max_running_requests > 4) {
                cfg.max_running_requests = 4;
            }
            if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 8) {
                cfg.prefix_cache_slots = compact_vram ? 2 : 8;
            }

            int active_slots = cfg.max_running_requests + 2;
            size_t swa_per_slot = (size_t)mc.num_local_layers * 2 * (size_t)mc.sliding_window * (size_t)mc.kv_dim() * 2;
            size_t draft_kv_per_slot = enable_muse_dflash_
                ? ((size_t)dflash_spec.num_layers * 2 * (size_t)dflash_spec.sliding_window *
                   (size_t)dflash_spec.num_kv_heads * (size_t)dflash_spec.head_dim * 2)
                : 0;
            size_t logits_per_slot = (size_t)mc.vocab_size * 2;
            size_t bytes_per_slot = swa_per_slot + draft_kv_per_slot + logits_per_slot;
            int rope_max_pos_est = std::max(65536, cfg.context_length + 1024);
            size_t ws_est = (size_t)cfg.chunked_prefill_size * (enable_muse_dflash_ ? 290000ULL : 220000ULL) +
                            (size_t)cfg.max_running_requests * (size_t)std::max(1, cfg.block_size) * 2000000ULL +
                            (size_t)rope_max_pos_est * 512ULL +
                            (256ULL * 1024 * 1024);
            size_t draft_fixed = enable_muse_dflash_ ? (2600ULL * 1024 * 1024) : 0;
            size_t headroom_b = compact_vram ? (768ULL * 1024 * 1024) : (1536ULL * 1024 * 1024);
            size_t base_fixed = ws_est + draft_fixed + (size_t)active_slots * bytes_per_slot + headroom_b;
            size_t avail_pools = (free_b > base_fixed) ? (free_b - base_fixed) : 0;

            if (!cfg.explicit_kv_pool || cfg.kv_pool_bytes == 0 || cfg.kv_pool_bytes > avail_pools) {
                size_t max_cache_b = avail_pools / 4;
                int fit_cache = (bytes_per_slot > 0) ? (int)(max_cache_b / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > fit_cache) cfg.prefix_cache_slots = fit_cache;
                size_t kv_avail = (avail_pools > (size_t)cfg.prefix_cache_slots * bytes_per_slot)
                    ? (avail_pools - (size_t)cfg.prefix_cache_slots * bytes_per_slot) : 0;
                size_t kv_target = cfg.explicit_kv_pool ? std::min(cfg.kv_pool_bytes, kv_avail) : kv_avail;
                kv_target = (kv_target / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                cfg.kv_pool_bytes = std::max<size_t>(kv_target, 256ULL * 1024 * 1024);
                fprintf(stderr,
                        "[scheduler] Auto-sized MuseGlimmer for %.1f GiB GPU: kv_pool=%.2f GiB, prefix_cache=%d, max_running=%d, chunk=%d (free=%.2f GiB)\n",
                        total_b / 1073741824.0, cfg.kv_pool_bytes / 1073741824.0,
                        cfg.prefix_cache_slots, cfg.max_running_requests, cfg.chunked_prefill_size, free_b / 1073741824.0);
            } else {
                int max_safe_cache = (avail_pools > cfg.kv_pool_bytes && bytes_per_slot > 0)
                    ? (int)((avail_pools - cfg.kv_pool_bytes) / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > max_safe_cache) {
                    fprintf(stderr, "[scheduler] Clamping MuseGlimmer prefix_cache_slots %d -> %d (free=%.2f GiB)\n",
                            cfg.prefix_cache_slots, max_safe_cache, free_b / 1073741824.0);
                    cfg.prefix_cache_slots = max_safe_cache;
                }
            }
        }

        int active_slots = cfg.max_running_requests + 2;
        int max_slots = active_slots + cfg.prefix_cache_slots;
        int rope_max_pos = std::max(65536, cfg.context_length + 1024);

        if (enable_muse_dflash_) {
            muse_glimmer.set_dflash_capture_layers(
                dflash_spec.target_layer_ids,
                dflash_spec.num_capture_layers);
        }

        muse_glimmer.init_workspace_and_pools(
            cfg.chunked_prefill_size,
            max_slots,
            cfg.max_running_requests,
            std::max(1, cfg.block_size),
            cfg.kv_pool_bytes,
            rope_max_pos,
            /*alloc_aux_hidden=*/enable_muse_dflash_);

        if (enable_muse_dflash_) {
            draft.init_for_muse_glimmer(
                cfg.draft_dir, muse_glimmer, cfg.draft_fp8,
                max_slots, cfg.max_running_requests, cfg.block_size,
                rope_max_pos, muse_glimmer.ctx.stream);
        }
    } else if (q4_probe.is_qwen4) {
        if (!q4_probe.ok) {
            throw std::runtime_error("Qwen4 checkpoint qualification failed: " + q4_probe.reason);
        }
        model_family_ = ModelFamily::QWEN4_MOE;
        qwen4_has_mtp_ = q4_probe.has_mtp;
        enable_qwen4_dflash_ = config.enable_dflash && cfg.explicit_draft_dir && !cfg.draft_dir.empty();
        enable_qwen4_mtp_ = !enable_qwen4_dflash_ && q4_probe.has_mtp && config.enable_dflash;
        cfg.enable_dflash = false; // Qwen4 uses enable_qwen4_dflash_ or enable_qwen4_mtp_
        DFlash2Spec dflash_spec = DFlash2Spec::qwen4();
        if (enable_qwen4_dflash_) {
            dflash_spec = parse_dflash2_spec(cfg.draft_dir);
            if (!cfg.explicit_block_size) {
                cfg.block_size = std::max(2, std::min(DFlash2Config::MAX_BLOCK_SIZE, dflash_spec.block_size));
            } else {
                cfg.block_size = std::max(2, std::min(DFlash2Config::MAX_BLOCK_SIZE, cfg.block_size));
            }
        } else if (enable_qwen4_mtp_) {
            if (!cfg.explicit_block_size) {
                cfg.block_size = Qwen4Config::MTP_DEFAULT_BLOCK_SIZE; // 4 (1 anchor + 3 drafts)
            } else {
                cfg.block_size = std::max(2, std::min(Qwen4Config::MTP_MAX_BLOCK_SIZE, cfg.block_size));
            }
        } else {
            cfg.block_size = 1;
        }
        qwen4.init_context();
        qwen4.load_weights(cfg.model_dir, cfg.ple_offload, cfg.embed_offload, cfg.dense_fp8, cfg.ple_fp8);

        // Optional Qwen4 ViT vision encoder (~0.89 GB BF16): auto-enabled on >= 26 GiB GPUs if model.visual.* exists.
        {
            size_t vf = 0, vt = 0;
            CUDA_CHECK(cudaMemGetInfo(&vf, &vt));
            bool want_vision = false;
            if (cfg.vision_mode == "on" || cfg.vision_mode == "1" || cfg.vision_mode == "true") {
                want_vision = true;
            } else if (cfg.vision_mode == "off" || cfg.vision_mode == "0" || cfg.vision_mode == "false") {
                want_vision = false;
            } else {
                want_vision = (vt >= (26ULL * 1024 * 1024 * 1024));
            }
            if (want_vision) {
                bool ok = qwen4_vision.load_weights(cfg.model_dir, qwen4.ctx.stream, cfg.vision_max_pixels);
                if (!ok && (cfg.vision_mode == "on" || cfg.vision_mode == "1" || cfg.vision_mode == "true")) {
                    throw std::runtime_error("--vision on requested, but checkpoint has no model.visual.* weights");
                }
            }
        }

        if (cfg.prefix_cache_slots < 0) cfg.prefix_cache_slots = 0;

        {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            bool compact_vram = (total_b < (48ULL * 1024 * 1024 * 1024));
            bool ultra_compact = (total_b < (28ULL * 1024 * 1024 * 1024));
            if (ultra_compact) {
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 1024) cfg.chunked_prefill_size = 1024;
                if (!cfg.explicit_max_running && cfg.max_running_requests > 2) cfg.max_running_requests = 2;
                if (!cfg.explicit_prefix_cache) cfg.prefix_cache_slots = 0;
            } else if (compact_vram) {
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 2048) cfg.chunked_prefill_size = 2048;
                if (!cfg.explicit_max_running && cfg.max_running_requests > 4) cfg.max_running_requests = 4;
                if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 6) cfg.prefix_cache_slots = 6;
            } else {
                // On 56GB+ with ample free VRAM, default 8192 chunk eliminates extra MoE weight scans on 4K-32K prompts;
                // otherwise use 4096 to keep workspace compact.
                int def_chunk = (total_b >= (56ULL * 1024 * 1024 * 1024) && free_b >= (20ULL * 1024 * 1024 * 1024)) ? 8192 : 4096;
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > def_chunk) cfg.chunked_prefill_size = def_chunk;
            }

            int active_slots = cfg.max_running_requests + 2;
            size_t gdn_per_slot = (size_t)Qwen4Config::NUM_GDN_LAYERS *
                                  ((size_t)Qwen4Config::GDN_V_HEADS * 128 * 128 * sizeof(float) +
                                   (size_t)Qwen4Config::GDN_CONV_DIM * 3 * 2);
            size_t ple_qsa_per_slot = (size_t)Qwen4Config::NUM_QSA_LAYERS * 3 * 128 * 2 +
                                      (size_t)Qwen4Config::PLE_CONV_STATE_LEN * Qwen4Config::HC_HIDDEN_SIZE * 2;
            size_t spec_per_slot = 0;
            if (enable_qwen4_dflash_) {
                spec_per_slot = (size_t)dflash_spec.num_layers * 2 *
                                dflash_spec.sliding_window * dflash_spec.num_kv_heads * dflash_spec.head_dim * 2;
            } else if (enable_qwen4_mtp_) {
                spec_per_slot = (size_t)3 * 128 * 2 + (size_t)Qwen4Config::HC_HIDDEN_SIZE * 2;
            }
            size_t logits_per_slot = (size_t)Qwen4Config::VOCAB_SIZE * 2;
            size_t bytes_per_slot = gdn_per_slot + ple_qsa_per_slot + spec_per_slot + logits_per_slot;

            size_t ws_est = (size_t)cfg.chunked_prefill_size * 360000ULL +
                            (size_t)cfg.max_running_requests * std::max(1, cfg.block_size) * 3200000ULL +
                            (ultra_compact ? (192ULL * 1024 * 1024) : (256ULL * 1024 * 1024)) +
                            (qwen4.weights.dense_fp8 ? (64ULL * 1024 * 1024) : 0ULL) +
                            (qwen4.weights.is_fitq ? ((size_t)cfg.chunked_prefill_size * 30000ULL + 54ULL * 1024 * 1024) : 0ULL);
            size_t spec_fixed = 0;
            if (enable_qwen4_dflash_) {
                if (qwen4.weights.lm_head == nullptr &&
                    (qwen4.weights.lm_head_fp8.valid() || qwen4.weights.lm_head_fitq.valid())) {
                    // Shares target's FP8/FITQ lm_head -> 0 extra VRAM for draft_lm_head!
                    spec_fixed = (cfg.draft_fp8 ? (ultra_compact ? 768ULL : 920ULL) : 1220ULL) * 1024 * 1024;
                } else {
                    spec_fixed = (cfg.draft_fp8 ? 1400ULL : 1700ULL) * 1024 * 1024;
                }
            } else if (enable_qwen4_mtp_) {
                spec_fixed = (qwen4.weights.lm_head == nullptr &&
                              (qwen4.weights.lm_head_fp8.valid() || qwen4.weights.lm_head_fitq.valid()))
                    ? (1050ULL * 1024 * 1024)
                    : (1400ULL * 1024 * 1024);
            }
            size_t headroom_b = ultra_compact ? (320ULL * 1024 * 1024)
                              : (compact_vram ? (1024ULL * 1024 * 1024) : (1280ULL * 1024 * 1024));
#ifdef _WIN32
            // Windows WDDM needs extra breathing room on 16-24 GB cards to avoid silent CUDA Sysmem Fallback.
            if (ultra_compact && total_b >= (16ULL * 1024 * 1024 * 1024)) {
                headroom_b = 1536ULL * 1024 * 1024;
            }
#endif
            size_t base_fixed = ws_est + spec_fixed + (size_t)active_slots * bytes_per_slot + headroom_b;
            size_t avail_pools = (free_b > base_fixed) ? (free_b - base_fixed) : 0;

            if ((!cfg.explicit_kv_pool && (compact_vram || cfg.kv_pool_bytes > avail_pools)) || cfg.kv_pool_bytes == 0) {
                size_t max_cache_b = avail_pools / 3;
                int fit_cache = (int)(max_cache_b / bytes_per_slot);
                if (cfg.prefix_cache_slots > fit_cache) cfg.prefix_cache_slots = fit_cache;
                size_t kv_auto = (avail_pools > (size_t)cfg.prefix_cache_slots * bytes_per_slot)
                    ? (avail_pools - (size_t)cfg.prefix_cache_slots * bytes_per_slot) : 0;
                kv_auto = (kv_auto / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                cfg.kv_pool_bytes = std::max<size_t>(kv_auto, 256ULL * 1024 * 1024);
                fprintf(stderr, "[scheduler] Auto-sized Qwen4 for %.1f GiB GPU: kv_pool=%.2f GiB, prefix_cache=%d, max_running=%d, chunk=%d (free=%.2f GiB)\n",
                        total_b / 1073741824.0, cfg.kv_pool_bytes / 1073741824.0,
                        cfg.prefix_cache_slots, cfg.max_running_requests, cfg.chunked_prefill_size, free_b / 1073741824.0);
            } else {
                if (cfg.kv_pool_bytes > avail_pools) {
                    size_t clamped_kv = (avail_pools / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                    clamped_kv = std::max<size_t>(clamped_kv, 256ULL * 1024 * 1024);
                    fprintf(stderr, "[scheduler] Clamping Qwen4 kv_pool %.2f -> %.2f GiB to fit free VRAM (free=%.2f GiB)\n",
                            cfg.kv_pool_bytes / 1073741824.0, clamped_kv / 1073741824.0, free_b / 1073741824.0);
                    cfg.kv_pool_bytes = clamped_kv;
                }
                int max_safe_cache = (avail_pools > cfg.kv_pool_bytes)
                    ? (int)((avail_pools - cfg.kv_pool_bytes) / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > max_safe_cache) {
                    fprintf(stderr, "[scheduler] Clamping Qwen4 prefix_cache_slots %d -> %d to preserve VRAM headroom (free=%.2f GiB)\n",
                            cfg.prefix_cache_slots, max_safe_cache, free_b / 1073741824.0);
                    cfg.prefix_cache_slots = max_safe_cache;
                }
            }
        }

        int active_slots = cfg.max_running_requests + 2;
        int max_slots = active_slots + cfg.prefix_cache_slots;
        int rope_max_pos = std::max(65536, cfg.context_length + 1024);

        // Share --kv-pool-gb across 10 target QSA layers + 1 MTP QSA layer (11 total) when using MTP;
        // DFlash2 uses its own sliding-window ring buffer so target gets 100% of kv_pool_bytes!
        size_t target_kv_bytes = enable_qwen4_mtp_ ? (cfg.kv_pool_bytes * 10 / 11) : cfg.kv_pool_bytes;
        qwen4.init_workspace_and_pools(
            cfg.chunked_prefill_size,
            max_slots,
            cfg.max_running_requests,
            std::max(1, cfg.block_size),
            target_kv_bytes,
            rope_max_pos,
            /*alloc_aux_hidden=*/enable_qwen4_dflash_);

        if (enable_qwen4_dflash_) {
            draft.init_for_qwen4(
                cfg.draft_dir, qwen4, cfg.draft_fp8, cfg.fp8_lm_draft,
                max_slots, cfg.max_running_requests, cfg.block_size,
                rope_max_pos, qwen4.ctx.stream);
            qwen4.set_dflash_capture_layers(
                draft.weights.spec.target_layer_ids,
                draft.weights.spec.num_capture_layers);
        } else if (enable_qwen4_mtp_) {
            qwen4_mtp.init(
                cfg.model_dir, qwen4, max_slots, cfg.max_running_requests,
                cfg.block_size, cfg.chunked_prefill_size, qwen4.ctx.stream);
        }
    } else if (ink_probe.is_inkling2) {
        if (!ink_probe.ok) {
            throw std::runtime_error("Inkling-2-Mini checkpoint qualification failed: " + ink_probe.reason);
        }
        model_family_ = ModelFamily::INKLING2_LOOP;
        inkling2_has_mtp_ = ink_probe.has_mtp;
        enable_inkling2_mtp_ = ink_probe.has_mtp && config.enable_dflash;
        cfg.enable_dflash = false; // Qwen DFlash2 disabled; Inkling2 uses built-in DSpark MTP
        if (enable_inkling2_mtp_) {
            cfg.block_size = Inkling2Config::MTP_BLOCK_SIZE; // 8 (fixed by checkpoint)
        }
        inkling2.init_context();
        load_inkling2_weights(cfg.model_dir, inkling2.weights, inkling2.ctx.stream);

        if (cfg.prefix_cache_slots < 0) cfg.prefix_cache_slots = 0;

        {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            bool compact_vram = (total_b < (48ULL * 1024 * 1024 * 1024));
            bool ultra_compact = (total_b < (28ULL * 1024 * 1024 * 1024));
            if (ultra_compact) {
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 1024) cfg.chunked_prefill_size = 1024;
                if (!cfg.explicit_max_running && cfg.max_running_requests > 2) cfg.max_running_requests = 2;
                if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 2) cfg.prefix_cache_slots = 2;
            } else if (compact_vram) {
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 2048) cfg.chunked_prefill_size = 2048;
                if (!cfg.explicit_max_running && cfg.max_running_requests > 4) cfg.max_running_requests = 4;
                if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 4) cfg.prefix_cache_slots = 4;
            }
            int active_slots = cfg.max_running_requests + 2;
            size_t swa_per_slot = (size_t)Inkling2Config::NUM_LOCAL_VISITS * 2 *
                                  Inkling2Config::SWA_WINDOW * Inkling2Config::KV_DIM;
            size_t sconv_per_slot = (size_t)Inkling2Config::NUM_VISITS * 3 *
                                    (2 * Inkling2Config::KV_DIM + 2 * Inkling2Config::HIDDEN_SIZE) * 2;
            size_t mtp_per_slot = enable_inkling2_mtp_
                ? ((size_t)2 * 2 * Inkling2Config::MTP_SWA_WINDOW * Inkling2Config::KV_DIM * 2 +
                   (size_t)Inkling2Config::HIDDEN_SIZE * 2)
                : 0;
            size_t logits_per_slot = (size_t)Inkling2Config::UNPADDED_VOCAB_SIZE * 2;
            size_t bytes_per_slot = swa_per_slot + sconv_per_slot + mtp_per_slot + logits_per_slot;
            size_t ws_est = (size_t)cfg.chunked_prefill_size * 262144ULL + (384ULL * 1024 * 1024);
            size_t mtp_fixed = enable_inkling2_mtp_ ? (960ULL * 1024 * 1024) : 0;
            size_t headroom_b = ultra_compact ? (1024ULL * 1024 * 1024) : (compact_vram ? (1536ULL * 1024 * 1024) : (2048ULL * 1024 * 1024));
            size_t base_fixed = ws_est + mtp_fixed + (size_t)active_slots * bytes_per_slot + headroom_b;
            size_t avail_pools = (free_b > base_fixed) ? (free_b - base_fixed) : 0;

            if ((!cfg.explicit_kv_pool && compact_vram) || cfg.kv_pool_bytes == 0) {
                size_t max_cache_b = avail_pools / 4;
                int fit_cache = (int)(max_cache_b / bytes_per_slot);
                if (cfg.prefix_cache_slots > fit_cache) cfg.prefix_cache_slots = fit_cache;
                size_t kv_auto = (avail_pools > (size_t)cfg.prefix_cache_slots * bytes_per_slot)
                    ? (avail_pools - (size_t)cfg.prefix_cache_slots * bytes_per_slot) : 0;
                kv_auto = (kv_auto / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                cfg.kv_pool_bytes = std::max<size_t>(kv_auto, 256ULL * 1024 * 1024);
                fprintf(stderr, "[scheduler] Auto-sized for %.1f GiB GPU: kv_pool=%.2f GiB, prefix_cache=%d, max_running=%d, chunk=%d (free=%.2f GiB)\n",
                        total_b / 1073741824.0, cfg.kv_pool_bytes / 1073741824.0,
                        cfg.prefix_cache_slots, cfg.max_running_requests, cfg.chunked_prefill_size, free_b / 1073741824.0);
            } else {
                if (cfg.kv_pool_bytes > avail_pools) {
                    size_t clamped_kv = (avail_pools / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                    clamped_kv = std::max<size_t>(clamped_kv, 256ULL * 1024 * 1024);
                    fprintf(stderr, "[scheduler] Clamping kv_pool %.2f -> %.2f GiB to fit free VRAM (free=%.2f GiB)\n",
                            cfg.kv_pool_bytes / 1073741824.0, clamped_kv / 1073741824.0, free_b / 1073741824.0);
                    cfg.kv_pool_bytes = clamped_kv;
                }
                int max_safe_cache = (avail_pools > cfg.kv_pool_bytes)
                    ? (int)((avail_pools - cfg.kv_pool_bytes) / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > max_safe_cache) {
                    fprintf(stderr, "[scheduler] Clamping prefix_cache_slots %d -> %d to preserve VRAM headroom (free=%.2f GiB)\n",
                            cfg.prefix_cache_slots, max_safe_cache, free_b / 1073741824.0);
                    cfg.prefix_cache_slots = max_safe_cache;
                }
            }
        }

        int active_slots = cfg.max_running_requests + 2;
        int max_slots = active_slots + cfg.prefix_cache_slots;

        // Share --kv-pool-gb across 8 target global KV layers + 1 MTP global KV layer (9 total)
        size_t target_kv_bytes = enable_inkling2_mtp_ ? (cfg.kv_pool_bytes * 8 / 9) : cfg.kv_pool_bytes;
        inkling2.init_workspace_and_pools(
            cfg.chunked_prefill_size,
            max_slots,
            cfg.max_running_requests,
            cfg.block_size,
            target_kv_bytes);

        if (enable_inkling2_mtp_) {
            inkling2_mtp.init(
                cfg.model_dir, inkling2, max_slots, cfg.max_running_requests,
                cfg.chunked_prefill_size, inkling2.ctx.stream);
        }
    } else {
        model_family_ = ModelFamily::QWEN35;
        target.init_context();

        load_target_weights(
            cfg.model_dir, target.weights, cfg.enable_dflash && cfg.fp8_lm_draft,
            target.ctx.stream, cfg.weight_backend);

        if (cfg.prefix_cache_slots < 0) cfg.prefix_cache_slots = 0;

        // Auto-size / auto-cap KV pool & prefix_cache_slots against live free VRAM (32 GB RTX 5090 -> 96 GB PRO 6000)
        {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            bool compact_vram = (total_b < (48ULL * 1024 * 1024 * 1024));
            bool ultra_compact = (total_b < (28ULL * 1024 * 1024 * 1024));
            if (ultra_compact) {
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 1024) cfg.chunked_prefill_size = 1024;
                if (!cfg.explicit_max_running && cfg.max_running_requests > 2) cfg.max_running_requests = 2;
                if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 2) cfg.prefix_cache_slots = 2;
            } else if (compact_vram) {
                if (!cfg.explicit_chunk_size && cfg.chunked_prefill_size > 2048) cfg.chunked_prefill_size = 2048;
                if (!cfg.explicit_max_running && cfg.max_running_requests > 4) cfg.max_running_requests = 4;
                if (!cfg.explicit_prefix_cache && cfg.prefix_cache_slots > 4) cfg.prefix_cache_slots = 4;
            }
            int active_slots = cfg.max_running_requests + 2;
            size_t bytes_per_slot = (size_t)Qwen35Config::NUM_GDN_LAYERS *
                ((size_t)48 * 128 * 128 + (size_t)10240 * 3) * 2;
            if (cfg.enable_dflash) {
                bytes_per_slot += (size_t)DFlash2Config::NUM_LAYERS * 2 *
                    DFlash2Config::SLIDING_WINDOW * DFlash2Config::NUM_KV_HEADS * DFlash2Config::HEAD_DIM * 2;
            }
            bytes_per_slot += (size_t)Qwen35Config::VOCAB_SIZE * 2; // cached exact-hit logits
            size_t ws_est = (size_t)cfg.chunked_prefill_size * 355000ULL +
                            (size_t)cfg.max_running_requests * cfg.block_size * 1650000ULL +
                            (600ULL * 1024 * 1024);
            size_t ver_est = (size_t)cfg.max_running_requests * cfg.block_size * Qwen35Config::NUM_GDN_LAYERS * 82112ULL +
                             (32ULL * 1024 * 1024);
            size_t draft_fixed = cfg.enable_dflash ? (2600ULL * 1024 * 1024) : 0;
            size_t headroom_b = ultra_compact ? (1024ULL * 1024 * 1024) : (compact_vram ? (1536ULL * 1024 * 1024) : (2048ULL * 1024 * 1024));
            size_t base_fixed = ws_est + ver_est + draft_fixed + (size_t)active_slots * bytes_per_slot + headroom_b;
            size_t avail_pools = (free_b > base_fixed) ? (free_b - base_fixed) : 0;

            if ((!cfg.explicit_kv_pool && compact_vram) || cfg.kv_pool_bytes == 0) {
                size_t max_cache_b = avail_pools / 4;
                int fit_cache = (int)(max_cache_b / bytes_per_slot);
                if (cfg.prefix_cache_slots > fit_cache) cfg.prefix_cache_slots = fit_cache;
                size_t kv_auto = (avail_pools > (size_t)cfg.prefix_cache_slots * bytes_per_slot)
                    ? (avail_pools - (size_t)cfg.prefix_cache_slots * bytes_per_slot) : 0;
                kv_auto = (kv_auto / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                cfg.kv_pool_bytes = std::max<size_t>(kv_auto, 256ULL * 1024 * 1024);
                fprintf(stderr, "[scheduler] Auto-sized for %.1f GiB GPU: kv_pool=%.2f GiB, prefix_cache=%d, max_running=%d, chunk=%d (free=%.2f GiB)\n",
                        total_b / 1073741824.0, cfg.kv_pool_bytes / 1073741824.0,
                        cfg.prefix_cache_slots, cfg.max_running_requests, cfg.chunked_prefill_size, free_b / 1073741824.0);
            } else {
                if (cfg.kv_pool_bytes > avail_pools) {
                    size_t clamped_kv = (avail_pools / (64ULL * 1024 * 1024)) * (64ULL * 1024 * 1024);
                    clamped_kv = std::max<size_t>(clamped_kv, 256ULL * 1024 * 1024);
                    fprintf(stderr, "[scheduler] Clamping kv_pool %.2f -> %.2f GiB to fit free VRAM (free=%.2f GiB)\n",
                            cfg.kv_pool_bytes / 1073741824.0, clamped_kv / 1073741824.0, free_b / 1073741824.0);
                    cfg.kv_pool_bytes = clamped_kv;
                }
                int max_safe_cache = (avail_pools > cfg.kv_pool_bytes)
                    ? (int)((avail_pools - cfg.kv_pool_bytes) / bytes_per_slot) : 0;
                if (cfg.prefix_cache_slots > max_safe_cache) {
                    fprintf(stderr, "[scheduler] Clamping prefix_cache_slots %d -> %d to preserve VRAM headroom (free=%.2f GiB)\n",
                            cfg.prefix_cache_slots, max_safe_cache, free_b / 1073741824.0);
                    cfg.prefix_cache_slots = max_safe_cache;
                }
            }
        }

        int active_slots = cfg.max_running_requests + 2;
        int max_slots = active_slots + cfg.prefix_cache_slots;

        target.init_workspace_and_pools(
            cfg.chunked_prefill_size,
            max_slots,
            cfg.max_running_requests,
            cfg.block_size,
            cfg.kv_pool_bytes);

        if (cfg.enable_dflash) {
            draft.init(cfg.draft_dir, cfg.draft_fp8, max_slots, cfg.max_running_requests, cfg.block_size, target.ctx.stream);
        }
    }

    const int num_kv_blocks = active_num_kv_blocks();
    const int max_slots = cfg.max_running_requests + 2 + cfg.prefix_cache_slots;
    const int vocab_sz = active_vocab_size();
    const int physical_max_ctx = std::max(64, num_kv_blocks * active_kv_block_size() - cfg.block_size);
    if (cfg.context_length > physical_max_ctx) {
        fprintf(stderr, "[scheduler] Clamping context_length %d -> %d to match KV pool capacity (%d blocks)\n",
                cfg.context_length, physical_max_ctx, num_kv_blocks);
        cfg.context_length = physical_max_ctx;
    }
    max_blocks_per_seq_ = (cfg.context_length + active_kv_block_size() - 1) / active_kv_block_size() + 8;

    // Initialize refcounted KV blocks & state slots free lists
    free_kv_blocks_.resize(num_kv_blocks);
    kv_block_refcnt_.assign(num_kv_blocks, 0);
    for (int i = 0; i < num_kv_blocks; ++i) {
        free_kv_blocks_[i] = num_kv_blocks - 1 - i;
    }
    free_state_slots_.resize(max_slots);
    for (int i = 0; i < max_slots; ++i) {
        free_state_slots_[i] = max_slots - 1 - i;
    }
    if (cfg.prefix_cache_slots > 0) {
        CUDA_CHECK(cudaMalloc(&d_cached_logits_,
            (size_t)cfg.prefix_cache_slots * vocab_sz * sizeof(__nv_bfloat16)));
        free_logits_slots_.resize(cfg.prefix_cache_slots);
        for (int i = 0; i < cfg.prefix_cache_slots; ++i) {
            free_logits_slots_[i] = cfg.prefix_cache_slots - 1 - i;
        }
    }
    metrics.kv_blocks_total.store(num_kv_blocks);
    metrics.kv_blocks_used.store(0);
    metrics.prefix_cache_checkpoints.store(0);
    metrics.prefix_cache_capacity.store(cfg.prefix_cache_slots);

    // Allocate static device & pinned host metadata buffers
    int max_tok = std::max(cfg.chunked_prefill_size, MAX_BS * cfg.block_size);
    CUDA_CHECK(cudaMalloc(&d_tok_, (size_t)max_tok * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos_, (size_t)max_tok * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mrope_pos_, (size_t)max_tok * 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_vis_idx_, (size_t)max_tok * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots_, (size_t)max_tok * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt_, (size_t)MAX_BS * max_blocks_per_seq_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cu_, (size_t)(MAX_BS + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_kvlen_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sslots_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_last_idx_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anchor_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prefix_len_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft_ids_, (size_t)MAX_BS * cfg.block_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft_pos_, (size_t)MAX_BS * cfg.block_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_candidates_, (size_t)MAX_BS * cfg.block_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top1_, (size_t)MAX_BS * cfg.block_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_accept_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_commit_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bonus_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_toks_, (size_t)MAX_BS * cfg.block_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_eff_vlen_, (size_t)MAX_BS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctx_slots_, (size_t)max_tok * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_temps_, (size_t)MAX_BS * cfg.block_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topks_, (size_t)MAX_BS * cfg.block_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topps_, (size_t)MAX_BS * cfg.block_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_seeds_, (size_t)MAX_BS * cfg.block_size * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_greedy_mask_, (size_t)MAX_BS * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_uniforms_, (size_t)MAX_BS * cfg.block_size * sizeof(float)));

    CUDA_CHECK(cudaMallocHost(&h_bt_, (size_t)MAX_BS * max_blocks_per_seq_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_slots_, (size_t)max_tok * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_meta_, (size_t)max_tok * 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_out_, (size_t)MAX_BS * (cfg.block_size + 4) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_eff_vlen_, (size_t)MAX_BS * sizeof(int32_t)));

    if (!cfg.explicit_draft_conf) {
        if (const char* dc_env = std::getenv("AMPEREGEN_DRAFT_CONF")) {
            float v = static_cast<float>(atof(dc_env));
            if (v >= 0.0f && v < 1.0f) cfg.draft_conf = v;
        }
    }

    if (cfg.enable_telemetry_db) {
        std::string db_path = cfg.telemetry_db_path.empty() ? default_telemetry_db_path() : cfg.telemetry_db_path;
        std::string db_err;
        if (telemetry_db_.open(db_path, &db_err)) {
            fprintf(stderr, "[telemetry_db] Async SQLite WAL enabled: %s (numeric-only, zero prompts stored)\n",
                    db_path.c_str());
        } else {
            fprintf(stderr, "[telemetry_db] Warning: failed to open %s (%s); continuing without persistent telemetry\n",
                    db_path.c_str(), db_err.c_str());
        }
    }

    fprintf(stderr, "[scheduler] Ready (%s): max_running=%d ctx=%d spec=%s block_size=%d draft_conf=%.2f kv_blocks=%d (%d tokens) prefix_cache=%d slots\n",
            model_family_name(),
            cfg.max_running_requests, cfg.context_length, spec_algorithm_name().c_str(), cfg.block_size, cfg.draft_conf,
            num_kv_blocks, num_kv_blocks * active_kv_block_size(),
            cfg.prefix_cache_slots);
}

void Scheduler::start() {
    stop_flag_.store(false);
    worker_ = std::thread([this] { loop(); });
}

void Scheduler::stop() {
    stop_flag_.store(true);
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    telemetry_db_.close();

    for (auto& [k, g] : greedy_spec_graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    greedy_spec_graphs_.clear();
    for (auto& [k, g] : sampling_spec_graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    sampling_spec_graphs_.clear();
    for (auto& [k, g] : propose_spec_graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    propose_spec_graphs_.clear();
    for (auto& [k, g] : verify_spec_graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    verify_spec_graphs_.clear();
    for (auto& [k, g] : nospec_graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    nospec_graphs_.clear();

    if (h_eff_vlen_) { cudaFreeHost(h_eff_vlen_); h_eff_vlen_ = nullptr; }
    if (h_out_) { cudaFreeHost(h_out_); h_out_ = nullptr; }
    if (h_meta_) { cudaFreeHost(h_meta_); h_meta_ = nullptr; }
    if (h_slots_) { cudaFreeHost(h_slots_); h_slots_ = nullptr; }
    if (h_bt_) { cudaFreeHost(h_bt_); h_bt_ = nullptr; }

    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    dfree(d_tok_); dfree(d_pos_); dfree(d_mrope_pos_); dfree(d_vis_idx_); dfree(d_slots_); dfree(d_bt_); dfree(d_cu_);
    dfree(d_kvlen_); dfree(d_sslots_); dfree(d_last_idx_); dfree(d_anchor_);
    dfree(d_prefix_len_); dfree(d_draft_ids_); dfree(d_draft_pos_); dfree(d_candidates_);
    dfree(d_top1_); dfree(d_accept_); dfree(d_commit_); dfree(d_bonus_);
    dfree(d_out_toks_); dfree(d_eff_vlen_); dfree(d_ctx_slots_); dfree(d_temps_); dfree(d_topks_);
    dfree(d_topps_); dfree(d_seeds_); dfree(d_greedy_mask_); dfree(d_uniforms_);
    dfree(d_cached_logits_);
    checkpoints_.clear();

    if (is_nemochonk()) {
        nemochonk.destroy();
    } else if (is_muse_glimmer()) {
        muse_vision.destroy();
        if (enable_muse_dflash_) draft.destroy();
        muse_glimmer.destroy();
    } else if (is_qwen4()) {
        if (enable_qwen4_dflash_) draft.destroy();
        if (enable_qwen4_mtp_) qwen4_mtp.destroy();
        qwen4.destroy();
    } else if (is_inkling2()) {
        if (enable_inkling2_mtp_) inkling2_mtp.destroy();
        inkling2.destroy();
    } else {
        if (cfg.enable_dflash) draft.destroy();
        target.destroy();
    }
}

std::shared_ptr<Request> Scheduler::submit(
    std::vector<int32_t> prompt_ids,
    const SamplingParams& sp,
    int sys_prefix_len,
    std::vector<ProcessedImage> images,
    std::vector<int32_t> mrope_pos,
    std::vector<int32_t> vision_token_positions,
    int32_t mrope_delta
) {
    auto req = std::make_shared<Request>();
    req->id = next_req_id_.fetch_add(1);
    req->prompt_ids = std::move(prompt_ids);
    req->sys_prefix_len = sys_prefix_len;
    req->sampling = sp;
    req->images = std::move(images);
    req->mrope_pos = std::move(mrope_pos);
    req->vision_token_positions = std::move(vision_token_positions);
    req->mrope_delta = mrope_delta;
    req->num_vis_embeds = (int)req->vision_token_positions.size();
    req->t_submit = std::chrono::steady_clock::now();
    req->rng_state = sp.has_seed ? sp.seed : (req->id * 0x9e3779b97f4a7c15ULL ^ (uint64_t)req->t_submit.time_since_epoch().count());
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        waiting_.push_back(req);
        metrics.waiting_requests.store((int)waiting_.size());
    }
    q_cv_.notify_one();
    return req;
}

int32_t Scheduler::alloc_kv_block(uint64_t exclude_ckpt_id) {
    while (free_kv_blocks_.empty()) {
        if (!evict_one_checkpoint(exclude_ckpt_id)) return -1;
    }
    int32_t blk = free_kv_blocks_.back();
    free_kv_blocks_.pop_back();
    kv_block_refcnt_[blk] = 1;
    metrics.kv_blocks_used.store(active_num_kv_blocks() - (int)free_kv_blocks_.size());
    return blk;
}

void Scheduler::incref_kv_block(int32_t blk) {
    ++kv_block_refcnt_[blk];
}

void Scheduler::decref_kv_block(int32_t blk) {
    if (--kv_block_refcnt_[blk] == 0) {
        free_kv_blocks_.push_back(blk);
        metrics.kv_blocks_used.store(active_num_kv_blocks() - (int)free_kv_blocks_.size());
    }
}

bool Scheduler::ensure_kv_blocks(const std::shared_ptr<Request>& req, int needed_tokens, uint64_t exclude_ckpt_id) {
    int needed_blocks = (needed_tokens + Qwen35Config::KV_BLOCK_SIZE - 1) / Qwen35Config::KV_BLOCK_SIZE;
    int have = (int)req->kv_blocks.size();
    if (needed_blocks <= have) return true;
    int delta = needed_blocks - have;
    while ((int)free_kv_blocks_.size() < delta) {
        if (!evict_one_checkpoint(exclude_ckpt_id)) return false;
    }
    for (int i = 0; i < delta; ++i) {
        int32_t blk = alloc_kv_block(exclude_ckpt_id);
        if (blk < 0) return false;
        req->kv_blocks.push_back(blk);
    }
    return true;
}

void Scheduler::trim_unused_kv_blocks(const std::shared_ptr<Request>& req, int actual_tokens) {
    int keep = (actual_tokens + Qwen35Config::KV_BLOCK_SIZE - 1) / Qwen35Config::KV_BLOCK_SIZE;
    while ((int)req->kv_blocks.size() > keep) {
        decref_kv_block(req->kv_blocks.back());
        req->kv_blocks.pop_back();
    }
}

bool Scheduler::evict_one_checkpoint(uint64_t exclude_id) {
    int victim = -1;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 0; i < (int)checkpoints_.size(); ++i) {
        if (exclude_id != 0 && checkpoints_[i].id == exclude_id) continue;
        if (checkpoints_[i].last_used_tick < best_tick) {
            best_tick = checkpoints_[i].last_used_tick;
            victim = i;
        }
    }
    if (victim < 0) return false;

    auto& cp = checkpoints_[victim];
    for (int32_t blk : cp.full_kv_blocks) decref_kv_block(blk);
    if (cp.tail_kv_block >= 0) decref_kv_block(cp.tail_kv_block);
    if (cp.state_slot >= 0) free_state_slots_.push_back(cp.state_slot);
    if (cp.logits_slot >= 0) free_logits_slots_.push_back(cp.logits_slot);

    checkpoints_.erase(checkpoints_.begin() + victim);
    metrics.prefix_cache_checkpoints.store((int)checkpoints_.size());
    return true;
}

PrefixCheckpoint* Scheduler::match_prefix(const std::vector<int32_t>& prompt_ids) {
    if (checkpoints_.empty() || prompt_ids.empty()) return nullptr;
    int P = (int)prompt_ids.size();
    PrefixCheckpoint* best = nullptr;
    int best_len = 0;
    for (auto& cp : checkpoints_) {
        int L = (int)cp.tokens.size();
        if (L <= best_len || L > P) continue;
        if (L == P && cp.logits_slot < 0) continue; // exact hit requires cached logits
        if (cp.tokens[0] != prompt_ids[0] || cp.tokens[L - 1] != prompt_ids[L - 1]) continue;
        if (std::memcmp(cp.tokens.data(), prompt_ids.data(), (size_t)L * sizeof(int32_t)) == 0) {
            best = &cp;
            best_len = L;
        }
    }
    if (best) best->last_used_tick = ++cache_clock_;
    return best;
}

bool Scheduler::has_exact_checkpoint(const int32_t* toks, int L) {
    if (L <= 0) return false;
    for (auto& cp : checkpoints_) {
        if ((int)cp.tokens.size() == L &&
            cp.tokens[0] == toks[0] && cp.tokens[L - 1] == toks[L - 1] &&
            std::memcmp(cp.tokens.data(), toks, (size_t)L * sizeof(int32_t)) == 0) {
            cp.last_used_tick = ++cache_clock_;
            return true;
        }
    }
    return false;
}

void Scheduler::save_prefix_checkpoint(
    const std::shared_ptr<Request>& req,
    int L,
    bool save_logits,
    bool transfer_slot_on_finish
) {
    if (cfg.prefix_cache_slots <= 0 || L < 64) return;
    if ((int)req->committed_tokens.size() < L) return;

    cudaStream_t st = active_stream();
    const int vocab_sz = active_vocab_size();
    const int32_t* tok_data = req->committed_tokens.data();

    // Deduplicate against existing checkpoint of identical token sequence
    for (auto& cp : checkpoints_) {
        if ((int)cp.tokens.size() == L &&
            cp.tokens[0] == tok_data[0] && cp.tokens[L - 1] == tok_data[L - 1] &&
            std::memcmp(cp.tokens.data(), tok_data, (size_t)L * sizeof(int32_t)) == 0) {
            cp.last_used_tick = ++cache_clock_;
            if (save_logits && cp.logits_slot < 0 && !free_logits_slots_.empty()) {
                cp.logits_slot = free_logits_slots_.back();
                free_logits_slots_.pop_back();
                CUDA_CHECK(cudaMemcpyAsync(
                    d_cached_logits_ + (size_t)cp.logits_slot * vocab_sz,
                    active_logits_buf(),
                    (size_t)vocab_sz * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, st));
            }
            return;
        }
    }

    // Ensure slot capacity (keep >= 2 active slots free when not transferring req's own slot)
    while (((int)checkpoints_.size() >= cfg.prefix_cache_slots ||
            (!transfer_slot_on_finish && (int)free_state_slots_.size() <= 2)) &&
           !checkpoints_.empty()) {
        if (!evict_one_checkpoint()) break;
    }
    if ((int)checkpoints_.size() >= cfg.prefix_cache_slots) return;
    if (!transfer_slot_on_finish && (int)free_state_slots_.size() <= 2) return;

    int n_full = L / active_kv_block_size();
    bool has_tail = (L % active_kv_block_size()) != 0;
    if ((int)req->kv_blocks.size() < n_full + (has_tail ? 1 : 0)) return;

    int32_t tail_blk = -1;
    int32_t cow_last_full = -1;
    if (has_tail) {
        if (transfer_slot_on_finish) {
            // Request is done writing; safe to share its tail block directly (refcount will become 1 after release_request)
            tail_blk = req->kv_blocks[n_full];
            incref_kv_block(tail_blk);
        } else {
            tail_blk = alloc_kv_block();
            if (tail_blk < 0) return;
            active_copy_kv_block(tail_blk, req->kv_blocks[n_full], st);
        }
    } else if (!transfer_slot_on_finish && n_full > 0 &&
               ((is_qwen4() && enable_qwen4_mtp_) || (is_nemochonk() && enable_nemochonk_mtp_))) {
        // For Qwen4 / NemoChonk MTP, pos L-1 (offset 15 of block n_full-1) is written on the next step/extend!
        // Make a private CoW copy of block n_full-1 so req cannot mutate the checkpoint's MTP KV!
        cow_last_full = alloc_kv_block();
        if (cow_last_full < 0) return;
        active_copy_kv_block(cow_last_full, req->kv_blocks[n_full - 1], st);
    }

    int cp_slot = -1;
    if (transfer_slot_on_finish) {
        cp_slot = req->state_slot;
        req->state_slot = -1; // ownership transferred zero-copy!
    } else {
        cp_slot = free_state_slots_.back();
        free_state_slots_.pop_back();
        active_copy_state_slot(cp_slot, req->state_slot, st);
    }

    PrefixCheckpoint cp;
    cp.id = next_ckpt_id_++;
    cp.last_used_tick = ++cache_clock_;
    cp.tokens.assign(tok_data, tok_data + L);
    cp.full_kv_blocks.assign(req->kv_blocks.begin(), req->kv_blocks.begin() + n_full);
    if (cow_last_full >= 0) {
        for (int i = 0; i < n_full - 1; ++i) incref_kv_block(cp.full_kv_blocks[i]);
        cp.full_kv_blocks[n_full - 1] = cow_last_full; // already refcnt=1 from alloc_kv_block
    } else {
        for (int32_t blk : cp.full_kv_blocks) incref_kv_block(blk);
    }
    cp.tail_kv_block = tail_blk;
    cp.state_slot = cp_slot;

    if (save_logits && !free_logits_slots_.empty()) {
        cp.logits_slot = free_logits_slots_.back();
        free_logits_slots_.pop_back();
        CUDA_CHECK(cudaMemcpyAsync(
            d_cached_logits_ + (size_t)cp.logits_slot * vocab_sz,
            active_logits_buf(),
            (size_t)vocab_sz * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, st));
    }

    checkpoints_.push_back(std::move(cp));
    metrics.prefix_cache_checkpoints.store((int)checkpoints_.size());
}

void Scheduler::complete_exact_cache_hit(const std::shared_ptr<Request>& req, int logits_slot) {
    auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = active_stream();
    const int vocab_sz = active_vocab_size();
    const __nv_bfloat16* logits_ptr = d_cached_logits_ + (size_t)logits_slot * vocab_sz;

    if (req->sampling.is_greedy()) {
        launch_argmax(logits_ptr, d_top1_, 1, vocab_sz, st);
    } else {
        float t = req->sampling.temperature;
        int32_t tk = req->sampling.top_k;
        float tp = req->sampling.top_p;
        uint64_t sd = splitmix64(req->rng_state);
        CUDA_CHECK(cudaMemcpyAsync(d_temps_, &t, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_topks_, &tk, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_topps_, &tp, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_seeds_, &sd, 8, cudaMemcpyHostToDevice, st));
        launch_sample_topkp(logits_ptr, d_temps_, d_topks_, d_topps_, d_seeds_, d_top1_, 1, vocab_sz, st);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_out_, d_top1_, 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    req->prefill_sec += dt;
    req->t_first_token = t1;
    req->has_first_token = true;

    double ttft = std::chrono::duration<double>(t1 - req->t_submit).count();
    metrics.last_ttft_sec.store(ttft);
    atomic_add_double(metrics.total_ttft_sec, ttft);
    metrics.total_ttft_count.fetch_add(1);

    double kv_usage = (double)metrics.kv_blocks_used.load() / std::max(1, metrics.kv_blocks_total.load());
    std::string ts = local_timestamp();
    fprintf(stderr,
            "[%s] Prefill batch, req=#%llu, #new-token: 0 (%d/%d), #cached-token: %d (100.0%% exact hit), token usage: %.2f, #running-req: %d, #queue-req: %d, restore: %.2fms\n",
            ts.c_str(), (unsigned long long)req->id, (int)req->prompt_ids.size(), (int)req->prompt_ids.size(),
            req->cached_tokens, kv_usage, metrics.running_requests.load(), metrics.waiting_requests.load(),
            dt * 1000.0);
    fflush(stderr);

    int32_t tok = h_out_[0];
    req->prefill_done = true;
    req->anchor_token = tok;
    req->generated_tokens = 1;
    metrics.total_gen_tokens.fetch_add(1);
    req->push_token(tok);

    if (is_eos_token(tok)) {
        finish_request(req, "stop");
    } else if (req->generated_tokens >= req->sampling.max_tokens || req->seq_len + 1 >= cfg.context_length) {
        finish_request(req, "length");
    }
}

void Scheduler::finish_request(const std::shared_ptr<Request>& req, const std::string& reason) {
    // Save end-of-decode hybrid checkpoint (zero-copy state transfer!) if committed tokens are clean
    if ((reason == "stop" || reason == "length") &&
        !req->has_vision() &&
        req->prefill_done && req->clean_commit_for_cache &&
        req->state_slot >= 0 &&
        req->seq_len > (int)req->prompt_ids.size() &&
        (int)req->committed_tokens.size() == req->seq_len) {
        save_prefix_checkpoint(req, req->seq_len, /*save_logits=*/false, /*transfer_slot_on_finish=*/true);
    }

    auto now = std::chrono::steady_clock::now();
    int prompt_toks = (int)req->prompt_ids.size();
    int new_pp_toks = std::max(0, prompt_toks - req->cached_tokens);
    double cache_pct = prompt_toks > 0 ? (100.0 * (double)req->cached_tokens / (double)prompt_toks) : 0.0;
    int gen_toks = req->generated_tokens;
    double pp_sec = req->prefill_sec;
    double pp_tps = (pp_sec > 1e-6) ? ((double)new_pp_toks / pp_sec) : 0.0;
    double ttft = req->has_first_token
        ? std::chrono::duration<double>(req->t_first_token - req->t_submit).count()
        : std::chrono::duration<double>(now - req->t_submit).count();
    double tg_sec = req->has_first_token
        ? std::chrono::duration<double>(now - req->t_first_token).count()
        : 0.0;
    // First token is produced at the end of prefill; remaining (gen_toks - 1) tokens are pure decode (TG)
    double tg_tps = (gen_toks > 1 && tg_sec > 1e-6)
        ? ((double)(gen_toks - 1) / tg_sec)
        : 0.0;
    double e2e_sec = std::chrono::duration<double>(now - req->t_submit).count();

    double acc_len = req->spec_steps > 0
        ? ((double)req->spec_committed / (double)req->spec_steps)
        : 1.0;
    double acc_rate = req->spec_proposed_drafts > 0
        ? ((double)req->spec_correct_drafts / (double)req->spec_proposed_drafts)
        : 0.0;

    int kv_used = metrics.kv_blocks_used.load();
    int kv_tot = std::max(1, metrics.kv_blocks_total.load());
    double kv_pct = 100.0 * (double)kv_used / (double)kv_tot;

    metrics.total_requests_completed.fetch_add(1);
    atomic_add_double(metrics.total_e2e_sec, e2e_sec);
    if (tg_tps > 0.0) {
        metrics.recent_decode_tps.store(tg_tps);
        if (gen_toks >= 8) {
            atomic_max_double(metrics.peak_decode_tps, tg_tps);
        }
    }
    if (req->spec_steps > 0) {
        metrics.recent_accept_len.store(acc_len);
        metrics.recent_accept_rate.store(acc_rate);
    }
    {
        CompletedRequestTelemetry rec;
        rec.id = req->id;
        rec.prompt_tokens = prompt_toks;
        rec.cached_tokens = req->cached_tokens;
        rec.gen_tokens = gen_toks;
        rec.pp_tps = pp_tps;
        rec.tg_tps = tg_tps;
        rec.ttft_ms = ttft * 1000.0;
        rec.accept_len = acc_len;
        rec.finish_reason = reason;
        std::lock_guard<std::mutex> lk(recent_req_mu_);
        recent_requests_.push_front(std::move(rec));
        while (recent_requests_.size() > 8) recent_requests_.pop_back();
    }
    if (telemetry_db_.is_open()) {
        GpuTelemetrySample gtel = nvml_.sample();
        TelemetryRecord tr;
        tr.model         = cfg.served_model_name;
        tr.model_family  = model_family_name();
        tr.quant         = weight_backend_id();
        tr.spec_algo     = spec_algorithm_name();
        tr.gpu_name      = detected_gpus_.empty() ? "" : detected_gpus_[0].name;
        tr.prompt_tokens = prompt_toks;
        tr.cached_tokens = req->cached_tokens;
        tr.gen_tokens    = gen_toks;
        tr.ttft_ms       = ttft * 1000.0;
        tr.decode_s      = tg_sec;
        tr.pp_tps        = pp_tps;
        tr.tg_tps        = tg_tps;
        tr.accept_len    = acc_len;
        tr.power_w       = gtel.available ? gtel.power_w : -1.0;
        tr.temp_c        = gtel.available ? gtel.temp_c : -1;
        tr.finish_reason = reason;
        telemetry_db_.record(std::move(tr));
    }

    std::string ts = local_timestamp();
    fprintf(stderr,
            "[%s] Done req=#%llu finish=%s | PP: %d tok (%d cached, %.1f%%) in %.2fs (%.1f tok/s) | TG: %d tok in %.2fs (%.1f tok/s) | accept: %.2f tok/step (%.1f%%) | TTFT: %.2fs | KV: %.1f%%\n",
            ts.c_str(),
            (unsigned long long)req->id,
            reason.c_str(),
            prompt_toks, req->cached_tokens, cache_pct, pp_sec, pp_tps,
            gen_toks, tg_sec, tg_tps,
            acc_len, acc_rate * 100.0,
            ttft, kv_pct);
    fflush(stderr);

    req->push_finish(reason);
    release_request(req);
}

void Scheduler::release_request(const std::shared_ptr<Request>& req) {
    if (req->d_vis_embeds) {
        cudaFree(req->d_vis_embeds);
        req->d_vis_embeds = nullptr;
    }
    req->images.clear();
    req->mrope_pos.clear();
    req->vision_token_positions.clear();
    for (int32_t blk : req->kv_blocks) decref_kv_block(blk);
    req->kv_blocks.clear();
    if (req->state_slot >= 0) {
        free_state_slots_.push_back(req->state_slot);
        req->state_slot = -1;
    }
    req->active = false;
}

void Scheduler::cleanup_cancelled() {
    auto it = running_.begin();
    while (it != running_.end()) {
        if ((*it)->cancelled.load()) {
            finish_request(*it, "cancelled");
            it = running_.erase(it);
        } else {
            ++it;
        }
    }
    metrics.running_requests.store((int)running_.size());
}

void Scheduler::admit_waiting() {
    while ((int)running_.size() < cfg.max_running_requests) {
        std::shared_ptr<Request> req;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            while (!waiting_.empty() && waiting_.front()->cancelled.load()) {
                auto c = waiting_.front();
                waiting_.pop_front();
                c->push_finish("cancelled");
            }
            if (waiting_.empty()) {
                metrics.waiting_requests.store(0);
                break;
            }
            req = waiting_.front();
        }

        // Lookup longest matching hybrid prefix checkpoint BEFORE reserving resources
        // (Multimodal prompts share identical <|image_pad|> IDs for different images, so skip prefix cache.)
        PrefixCheckpoint* cp = req->has_vision() ? nullptr : match_prefix(req->prompt_ids);
        uint64_t cp_id = cp ? cp->id : 0;
        int matched_len = cp ? (int)cp->tokens.size() : 0;
        const int kv_blk_sz = active_kv_block_size();
        int shared_full = matched_len / kv_blk_sz;
        int total_needed_blocks = ((int)req->prompt_ids.size() + cfg.block_size + kv_blk_sz - 1) / kv_blk_sz;
        if (total_needed_blocks > active_num_kv_blocks()) {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (!waiting_.empty() && waiting_.front() == req) {
                waiting_.pop_front();
                metrics.waiting_requests.store((int)waiting_.size());
            }
            fprintf(stderr, "[scheduler] Rejecting req=#%llu: prompt needs %d KV blocks > pool total %d\n",
                    (unsigned long long)req->id, total_needed_blocks, active_num_kv_blocks());
            req->push_finish("length");
            continue;
        }
        int new_blocks_needed = std::max(0, total_needed_blocks - shared_full);
        if (is_qwen4() && enable_qwen4_mtp_ && matched_len > 0 && (matched_len % kv_blk_sz == 0)) {
            new_blocks_needed += 1; // CoW copy of last shared full block for MTP pos matched_len-1
        }

        // Evict LRU checkpoints (excluding our matched cp!) if needed for state slot or KV blocks
        while (free_state_slots_.empty()) {
            if (!evict_one_checkpoint(cp_id)) break;
        }
        while ((int)free_kv_blocks_.size() < new_blocks_needed) {
            if (!evict_one_checkpoint(cp_id)) break;
        }
        if (free_state_slots_.empty() || (int)free_kv_blocks_.size() < new_blocks_needed) {
            break; // Wait for running requests to free resources
        }

        // Re-fetch cp pointer in case evict_one_checkpoint shifted vector indices
        cp = nullptr;
        if (cp_id != 0) {
            for (auto& c : checkpoints_) {
                if (c.id == cp_id) { cp = &c; break; }
            }
        }

        // Pop req from waiting_
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (waiting_.empty() || waiting_.front() != req) continue;
            waiting_.pop_front();
            metrics.waiting_requests.store((int)waiting_.size());
        }

        req->state_slot = free_state_slots_.back();
        free_state_slots_.pop_back();
        req->active = true;
        req->generated_tokens = 0;
        req->prefill_done = false;
        req->clean_commit_for_cache = true;
        req->kv_blocks.clear();

        cudaStream_t st = active_stream();
        if (cp != nullptr && matched_len > 0) {
            // Snapshot scalar fields BEFORE any alloc_kv_block() that could mutate checkpoints_
            const int cp_state_slot = cp->state_slot;
            const int32_t cp_tail_blk = cp->tail_kv_block;
            const int cp_logits_slot = cp->logits_slot;
            // Share immutable full KV blocks zero-copy
            req->kv_blocks = cp->full_kv_blocks;
            for (int32_t blk : req->kv_blocks) incref_kv_block(blk);
            // Copy partial tail block if matched_len is not block-aligned
            if (cp_tail_blk >= 0) {
                int32_t new_tail = alloc_kv_block(cp_id);
                active_copy_kv_block(new_tail, cp_tail_blk, st);
                req->kv_blocks.push_back(new_tail);
            } else if (is_qwen4() && enable_qwen4_mtp_ && !req->kv_blocks.empty()) {
                // Qwen4 MTP will write offset 15 (MTP pos matched_len-1) into the last block!
                int32_t old_last = req->kv_blocks.back();
                int32_t new_last = alloc_kv_block(cp_id);
                if (new_last >= 0) {
                    active_copy_kv_block(new_last, old_last, st);
                    decref_kv_block(old_last);
                    req->kv_blocks.back() = new_last;
                }
            }
            // Restore recurrent/SWA/DFlash state (~0.15 ms GPU-to-GPU!)
            active_copy_state_slot(req->state_slot, cp_state_slot, st);
            req->cached_tokens = matched_len;
            req->prefill_offset = matched_len;
            req->seq_len = matched_len;
            req->committed_tokens.assign(req->prompt_ids.begin(), req->prompt_ids.begin() + matched_len);
            metrics.total_prompt_tokens.fetch_add(matched_len);
            metrics.total_cached_tokens.fetch_add(matched_len);
            metrics.total_prefix_cache_hits.fetch_add(1);

            running_.push_back(req);
            metrics.running_requests.store((int)running_.size());

            // 100% exact prompt match: sample token 0 straight from cached logits!
            if (matched_len == (int)req->prompt_ids.size() && cp_logits_slot >= 0) {
                complete_exact_cache_hit(req, cp_logits_slot);
            }
        } else {
            req->cached_tokens = 0;
            req->prefill_offset = 0;
            req->seq_len = 0;
            req->committed_tokens.clear();
            active_reset_state_slot(req->state_slot, st);
            running_.push_back(req);
            metrics.running_requests.store((int)running_.size());
        }
    }
}

void Scheduler::step_prefill_one(const std::shared_ptr<Request>& req, bool has_active_decode) {
    auto t0 = std::chrono::steady_clock::now();
    int prompt_len = (int)req->prompt_ids.size();
    int off = req->prefill_offset;

    // Adaptive chunk sizing when other requests are actively streaming decode tokens
    int max_chunk = cfg.chunked_prefill_size;
    if (has_active_decode) {
        if (off >= 65536) max_chunk = std::min(max_chunk, 1024);
        else if (off >= 16384) max_chunk = std::min(max_chunk, 2048);
        else max_chunk = std::min(max_chunk, 4096);
    }

    // Check if we should snapshot the shared system-prompt (+ tools) boundary along the way
    bool want_sys_ckpt = (!req->has_vision() &&
                          cfg.prefix_cache_slots > 0 &&
                          req->sys_prefix_len >= 256 &&
                          req->sys_prefix_len < prompt_len &&
                          off < req->sys_prefix_len &&
                          !has_exact_checkpoint(req->prompt_ids.data(), req->sys_prefix_len));

    int chunk = std::min(max_chunk, prompt_len - off);
    if (want_sys_ckpt && off + chunk > req->sys_prefix_len) {
        chunk = req->sys_prefix_len - off;
    }
    bool saving_sys_ckpt = want_sys_ckpt && (off + chunk == req->sys_prefix_len);
    bool is_last = (off + chunk == prompt_len);

    if (!ensure_kv_blocks(req, off + chunk)) {
        finish_request(req, "error");
        return;
    }

    for (int i = 0; i < chunk; ++i) {
        int pos = off + i;
        h_meta_[i] = pos;
        int blk_idx = pos / Qwen35Config::KV_BLOCK_SIZE;
        int blk_off = pos % Qwen35Config::KV_BLOCK_SIZE;
        h_slots_[i] = req->kv_blocks[blk_idx] * Qwen35Config::KV_BLOCK_SIZE + blk_off;
    }
    int n_blks = (int)req->kv_blocks.size();
    std::memcpy(h_bt_, req->kv_blocks.data(), (size_t)n_blks * sizeof(int32_t));

    int32_t h_cu[2] = {0, chunk};
    int32_t h_kv = off + chunk;
    int32_t last_i = chunk - 1;
    int32_t sslot = req->state_slot;

    cudaStream_t st = active_stream();
    CUDA_CHECK(cudaMemcpyAsync(d_tok_, req->prompt_ids.data() + off, chunk * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_meta_, chunk * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slots_, h_slots_, chunk * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_bt_, h_bt_, n_blks * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cu_, h_cu, 8, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_kvlen_, &h_kv, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sslots_, &sslot, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_last_idx_, &last_i, 4, cudaMemcpyHostToDevice, st));

    if (is_nemochonk()) {
        nemochonk.forward_prefill(
            d_tok_, d_pos_, d_slots_, d_bt_, d_cu_, d_kvlen_, d_sslots_,
            1, chunk, chunk, max_blocks_per_seq_, h_kv,
            is_last ? d_last_idx_ : nullptr,
            is_last ? nemochonk.ws.logits : nullptr,
            st);
        if (enable_nemochonk_mtp_) {
            int kv_T = is_last ? (chunk - 1) : chunk;
            if (kv_T > 0) {
                // Next tokens for positions [off .. off + kv_T - 1] are req->prompt_ids[off + 1 .. off + kv_T]
                CUDA_CHECK(cudaMemcpyAsync(
                    d_ctx_slots_, req->prompt_ids.data() + off + 1,
                    (size_t)kv_T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            }
            nemochonk.mtp_materialize_prefill(
                d_ctx_slots_, nemochonk.ws.final_h, d_pos_, d_slots_,
                sslot, chunk, kv_T, st);
        }
    } else if (is_muse_glimmer()) {
        const __nv_bfloat16* chunk_vis_embeds = nullptr;
        const int32_t* chunk_vis_indices = nullptr;
        int chunk_vis_count = 0;

        if (req->has_vision()) {
            const int MH = muse_glimmer.weights.cfg.hidden_size;
            if (off == 0 && !req->images.empty()) {
                size_t emb_bytes = (size_t)req->num_vis_embeds * MH * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMalloc(&req->d_vis_embeds, emb_bytes));
                muse_vision.encode_images(muse_glimmer.ctx.cublas, req->images, req->d_vis_embeds, st);
                req->images.clear();
                req->images.shrink_to_fit();
            }
            auto it_lo = std::lower_bound(
                req->vision_token_positions.begin(), req->vision_token_positions.end(), off);
            auto it_hi = std::lower_bound(
                it_lo, req->vision_token_positions.end(), off + chunk);
            int v_lo = (int)(it_lo - req->vision_token_positions.begin());
            int v_cnt = (int)(it_hi - it_lo);
            if (v_cnt > 0 && req->d_vis_embeds != nullptr) {
                int32_t* h_vidx = h_meta_ + (size_t)chunk * 2;
                for (int i = 0; i < v_cnt; ++i) {
                    h_vidx[i] = req->vision_token_positions[v_lo + i] - off;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_vis_idx_, h_vidx, (size_t)v_cnt * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st));
                chunk_vis_embeds = req->d_vis_embeds + (size_t)v_lo * MH;
                chunk_vis_indices = d_vis_idx_;
                chunk_vis_count = v_cnt;
            }
        }

        int aux_lo = chunk;
        if (enable_muse_dflash_) {
            int win = draft.weights.spec.sliding_window;
            if (off + chunk > prompt_len - win) {
                aux_lo = std::min(aux_lo, std::max(0, (prompt_len - win) - off));
            }
            if (want_sys_ckpt && off + chunk > req->sys_prefix_len - win) {
                aux_lo = std::min(aux_lo, std::max(0, (req->sys_prefix_len - win) - off));
            }
        }
        bool need_aux = enable_muse_dflash_ && (aux_lo < chunk);
        muse_glimmer.forward_prefill(
            d_tok_, d_pos_, d_slots_, d_bt_, d_cu_, d_kvlen_, d_sslots_,
            1, chunk, chunk, max_blocks_per_seq_,
            is_last ? d_last_idx_ : nullptr,
            is_last ? muse_glimmer.ws.logits : nullptr,
            st, /*capture_aux_hidden=*/need_aux,
            chunk_vis_embeds, chunk_vis_indices, chunk_vis_count);
        if (need_aux) {
            int n_mat = chunk - aux_lo;
            int32_t* h_cs = h_meta_ + chunk;
            for (int i = 0; i < n_mat; ++i) h_cs[i] = sslot;
            CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots_, h_cs, (size_t)n_mat * 4, cudaMemcpyHostToDevice, st));
            draft.materialize_context_kv(
                muse_glimmer,
                muse_glimmer.ws.aux_hidden + (size_t)aux_lo * draft.weights.spec.fc_in_dim(),
                d_pos_ + aux_lo, d_ctx_slots_, n_mat, st);
        }
    } else if (is_qwen4()) {
        // Encode images once on the first prefill chunk and configure per-slot M-RoPE delta
        const __nv_bfloat16* chunk_vis_embeds = nullptr;
        const int32_t* chunk_vis_indices = nullptr;
        int chunk_vis_count = 0;
        const int32_t* chunk_mrope_pos = nullptr;

        if (req->has_vision()) {
            if (off == 0) {
                if (!req->images.empty()) {
                    size_t emb_bytes = (size_t)req->num_vis_embeds * Qwen4Config::HIDDEN_SIZE * sizeof(__nv_bfloat16);
                    CUDA_CHECK(cudaMalloc(&req->d_vis_embeds, emb_bytes));
                    qwen4_vision.encode_images(qwen4.ctx.cublas, req->images, req->d_vis_embeds, st);
                    req->images.clear();
                    req->images.shrink_to_fit();
                }
                qwen4.set_slot_mrope_delta(req->state_slot, req->mrope_delta, st);
            }
            if ((int)req->mrope_pos.size() == prompt_len * 3) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_mrope_pos_,
                    req->mrope_pos.data() + (size_t)off * 3,
                    (size_t)chunk * 3 * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st));
                chunk_mrope_pos = d_mrope_pos_;
            }
            auto it_lo = std::lower_bound(
                req->vision_token_positions.begin(), req->vision_token_positions.end(), off);
            auto it_hi = std::lower_bound(
                it_lo, req->vision_token_positions.end(), off + chunk);
            int v_lo = (int)(it_lo - req->vision_token_positions.begin());
            int v_cnt = (int)(it_hi - it_lo);
            if (v_cnt > 0 && req->d_vis_embeds != nullptr) {
                int32_t* h_vidx = h_meta_ + (size_t)chunk * 2;
                for (int i = 0; i < v_cnt; ++i) {
                    h_vidx[i] = req->vision_token_positions[v_lo + i] - off;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_vis_idx_, h_vidx, (size_t)v_cnt * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st));
                chunk_vis_embeds = req->d_vis_embeds + (size_t)v_lo * Qwen4Config::HIDDEN_SIZE;
                chunk_vis_indices = d_vis_idx_;
                chunk_vis_count = v_cnt;
            }
        }
        int aux_lo = chunk;
        if (enable_qwen4_dflash_) {
            int win = draft.weights.spec.sliding_window;
            if (off + chunk > prompt_len - win) {
                aux_lo = std::min(aux_lo, std::max(0, (prompt_len - win) - off));
            }
            if (want_sys_ckpt && off + chunk > req->sys_prefix_len - win) {
                aux_lo = std::min(aux_lo, std::max(0, (req->sys_prefix_len - win) - off));
            }
        }
        bool need_aux = enable_qwen4_dflash_ && (aux_lo < chunk);
        qwen4.forward_prefill(
            d_tok_, d_pos_, d_slots_, d_bt_, d_sslots_, d_cu_, d_kvlen_,
            d_last_idx_, nullptr,
            1, chunk, chunk, off + chunk, max_blocks_per_seq_, st,
            /*compute_logits=*/is_last, nullptr, /*capture_aux_hidden=*/need_aux, nullptr,
            chunk_vis_embeds, chunk_vis_indices, chunk_vis_count, chunk_mrope_pos);
        if (need_aux) {
            int n_mat = chunk - aux_lo;
            int32_t* h_cs = h_meta_ + chunk;
            for (int i = 0; i < n_mat; ++i) h_cs[i] = sslot;
            CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots_, h_cs, (size_t)n_mat * 4, cudaMemcpyHostToDevice, st));
            draft.materialize_context_kv(
                qwen4,
                qwen4.ws.aux_hidden + (size_t)aux_lo * draft.weights.spec.fc_in_dim(),
                d_pos_ + aux_lo, d_ctx_slots_, n_mat, st);
        } else if (enable_qwen4_mtp_) {
            qwen4_mtp.materialize_prefill(
                qwen4, d_tok_, qwen4.ws.hc_hidden,
                req->kv_blocks.data(), d_bt_, d_sslots_,
                sslot, off, chunk, max_blocks_per_seq_, st);
        }
    } else if (is_inkling2()) {
        inkling2.forward_prefill(
            d_tok_, d_pos_, d_slots_, d_bt_, d_cu_, d_kvlen_, d_sslots_,
            1, chunk, chunk, max_blocks_per_seq_,
            is_last ? d_last_idx_ : nullptr,
            is_last ? inkling2.ws.logits : nullptr,
            nullptr, st, nullptr, enable_inkling2_mtp_);
        if (enable_inkling2_mtp_) {
            int32_t* h_cs = h_meta_ + chunk;
            for (int i = 0; i < chunk; ++i) h_cs[i] = sslot;
            CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots_, h_cs, (size_t)chunk * 4, cudaMemcpyHostToDevice, st));
            inkling2_mtp.materialize_context_kv(
                inkling2, inkling2.ws.aux_hidden, d_pos_, d_ctx_slots_, d_slots_,
                chunk, 1, st, nullptr, (is_last || saving_sys_ckpt) ? d_last_idx_ : nullptr, 0);
        }
    } else {
        // Materialize aux_hidden for DFlash2 whenever within 2048 tokens of prompt_len OR sys_prefix_len checkpoint!
        int aux_lo = chunk;
        if (off + chunk > prompt_len - DFlash2Config::SLIDING_WINDOW) {
            aux_lo = std::min(aux_lo, std::max(0, (prompt_len - DFlash2Config::SLIDING_WINDOW) - off));
        }
        if (want_sys_ckpt && off + chunk > req->sys_prefix_len - DFlash2Config::SLIDING_WINDOW) {
            aux_lo = std::min(aux_lo, std::max(0, (req->sys_prefix_len - DFlash2Config::SLIDING_WINDOW) - off));
        }
        bool need_aux = cfg.enable_dflash && (aux_lo < chunk);
        target.forward_prefill(
            d_tok_, d_pos_, d_slots_, d_bt_, d_cu_, d_kvlen_, d_sslots_,
            1, chunk, chunk, max_blocks_per_seq_, need_aux,
            is_last ? d_last_idx_ : nullptr,
            is_last ? target.ws.logits : nullptr,
            st);

        if (need_aux) {
            int n_mat = chunk - aux_lo;
            std::vector<int32_t> cs(n_mat, sslot);
            CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots_, cs.data(), n_mat * 4, cudaMemcpyHostToDevice, st));
            draft.materialize_context_kv(
                target,
                target.ws.aux_hidden + (size_t)aux_lo * DFlash2Config::FC_IN_DIM,
                d_pos_ + aux_lo, d_ctx_slots_, n_mat, st);
        }
    }

    req->committed_tokens.insert(
        req->committed_tokens.end(),
        req->prompt_ids.begin() + off,
        req->prompt_ids.begin() + off + chunk);
    req->prefill_offset = off + chunk;
    req->seq_len = off + chunk;
    metrics.total_prompt_tokens.fetch_add(chunk);

    if (saving_sys_ckpt) {
        save_prefix_checkpoint(req, req->sys_prefix_len, /*save_logits=*/false, /*transfer_slot_on_finish=*/false);
    }

    if (is_last) {
        // Save end-of-prefill checkpoint WITH exact last-token logits before decode starts (~0.15 ms!)
        if (!req->has_vision()) {
            save_prefix_checkpoint(req, prompt_len, /*save_logits=*/true, /*transfer_slot_on_finish=*/false);
        }

        const int vocab_sz = active_vocab_size();
        const __nv_bfloat16* logits_ptr = active_logits_buf();
        if (req->sampling.is_greedy()) {
            launch_argmax(logits_ptr, d_top1_, 1, vocab_sz, st);
        } else {
            float t = req->sampling.temperature;
            int32_t tk = req->sampling.top_k;
            float tp = req->sampling.top_p;
            uint64_t sd = splitmix64(req->rng_state);
            CUDA_CHECK(cudaMemcpyAsync(d_temps_, &t, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_topks_, &tk, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_topps_, &tp, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_seeds_, &sd, 8, cudaMemcpyHostToDevice, st));
            launch_sample_topkp(logits_ptr, d_temps_, d_topks_, d_topps_, d_seeds_, d_top1_, 1, vocab_sz, st);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_out_, d_top1_, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (req->d_vis_embeds) {
            cudaFree(req->d_vis_embeds);
            req->d_vis_embeds = nullptr;
        }
        if (!req->mrope_pos.empty()) {
            req->mrope_pos.clear();
            req->mrope_pos.shrink_to_fit();
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        req->prefill_sec += dt;
        req->t_first_token = t1;
        req->has_first_token = true;

        double ttft = std::chrono::duration<double>(t1 - req->t_submit).count();
        metrics.last_ttft_sec.store(ttft);
        atomic_add_double(metrics.total_ttft_sec, ttft);
        metrics.total_ttft_count.fetch_add(1);

        int new_total = std::max(1, prompt_len - req->cached_tokens);
        double chunk_pp_tps = (dt > 1e-6) ? ((double)chunk / dt) : 0.0;
        double full_pp_tps = (req->prefill_sec > 1e-6) ? ((double)new_total / req->prefill_sec) : chunk_pp_tps;
        metrics.recent_prefill_tps.store(full_pp_tps);
        if (new_total >= 64) {
            atomic_max_double(metrics.peak_prefill_tps, full_pp_tps);
        }
        if (chunk >= 256) {
            atomic_max_double(metrics.peak_prefill_tps, chunk_pp_tps);
        }

        double kv_usage = (double)metrics.kv_blocks_used.load() / std::max(1, metrics.kv_blocks_total.load());
        std::string ts = local_timestamp();
        fprintf(stderr,
                "[%s] Prefill batch, req=#%llu, #new-token: %d (%d/%d), #cached-token: %d, token usage: %.2f, #running-req: %d, #queue-req: %d, PP (input throughput): %.2f tok/s (%.2fs)\n",
                ts.c_str(), (unsigned long long)req->id, chunk, off + chunk, prompt_len,
                req->cached_tokens, kv_usage, metrics.running_requests.load(), metrics.waiting_requests.load(),
                chunk_pp_tps, dt);
        fflush(stderr);

        int32_t tok = h_out_[0];
        req->prefill_done = true;
        req->anchor_token = tok;
        req->generated_tokens = 1;
        metrics.total_gen_tokens.fetch_add(1);
        req->push_token(tok);

        if (is_eos_token(tok)) {
            finish_request(req, "stop");
        } else if (req->generated_tokens >= req->sampling.max_tokens || req->seq_len + 1 >= cfg.context_length) {
            finish_request(req, "length");
        }
    } else {
        CUDA_CHECK(cudaStreamSynchronize(st));
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        req->prefill_sec += dt;
        double chunk_pp_tps = (dt > 1e-6) ? ((double)chunk / dt) : 0.0;
        metrics.recent_prefill_tps.store(chunk_pp_tps);
        if (chunk >= 256) {
            atomic_max_double(metrics.peak_prefill_tps, chunk_pp_tps);
        }

        double kv_usage = (double)metrics.kv_blocks_used.load() / std::max(1, metrics.kv_blocks_total.load());
        std::string ts = local_timestamp();
        fprintf(stderr,
                "[%s] Prefill batch, req=#%llu, #new-token: %d (%d/%d), #cached-token: %d, token usage: %.2f, #running-req: %d, #queue-req: %d, PP (input throughput): %.2f tok/s (%.2fs)\n",
                ts.c_str(), (unsigned long long)req->id, chunk, off + chunk, prompt_len,
                req->cached_tokens, kv_usage, metrics.running_requests.load(), metrics.waiting_requests.load(),
                chunk_pp_tps, dt);
        fflush(stderr);
    }
}

void Scheduler::step_decode_batch(const std::vector<std::shared_ptr<Request>>& batch) {
    int B = (int)batch.size();
    if (B == 0) return;
    cudaStream_t st = active_stream();
    auto t0 = std::chrono::steady_clock::now();

    bool all_greedy = true;
    for (const auto& r : batch) {
        if (!r->sampling.is_greedy()) { all_greedy = false; break; }
    }

    // Use NemoChonk MTP (greedy), Muse Glimmer DFlash2, Qwen4 DFlash2/MTP, DSpark MTP (Inkling-2-Mini), or DFlash2 (Qwen3.8)
    bool run_spec = is_nemochonk()
        ? (enable_nemochonk_mtp_ && all_greedy)
        : (is_muse_glimmer()
            ? enable_muse_dflash_
            : (is_qwen4()
                ? (enable_qwen4_dflash_ || enable_qwen4_mtp_)
                : (is_inkling2() ? enable_inkling2_mtp_ : cfg.enable_dflash)));
    int q_len = run_spec ? cfg.block_size : 1;

    // Ensure KV blocks for q_len tokens for every request in batch
    for (int b = 0; b < B; ++b) {
        auto& req = batch[b];
        if (!ensure_kv_blocks(req, req->seq_len + q_len)) {
            finish_request(req, "error");
            return;
        }
    }

    // Pack host metadata
    int max_seq_hint = 0;
    std::vector<int32_t> h_anchor(B), h_prefix(B), h_kv(B), h_ss(B), h_tok(B);
    std::vector<int32_t> h_ctx_sl(B * q_len);
    for (int b = 0; b < B; ++b) {
        const auto& req = batch[b];
        h_anchor[b] = req->anchor_token;
        h_tok[b] = req->anchor_token;
        h_prefix[b] = req->seq_len;
        h_kv[b] = req->seq_len + q_len;
        h_ss[b] = req->state_slot;
        max_seq_hint = std::max(max_seq_hint, h_kv[b]);

        int nb = (int)req->kv_blocks.size();
        std::memcpy(h_bt_ + (size_t)b * max_blocks_per_seq_, req->kv_blocks.data(), (size_t)nb * sizeof(int32_t));

        for (int k = 0; k < q_len; ++k) {
            int pos = req->seq_len + k;
            h_meta_[b * q_len + k] = pos;
            h_slots_[b * q_len + k] = req->kv_blocks[pos / Qwen35Config::KV_BLOCK_SIZE] * Qwen35Config::KV_BLOCK_SIZE
                                    + (pos % Qwen35Config::KV_BLOCK_SIZE);
            h_ctx_sl[b * q_len + k] = req->state_slot;
        }
    }

    // Copy metadata H2D
    CUDA_CHECK(cudaMemcpyAsync(d_bt_, h_bt_, (size_t)B * max_blocks_per_seq_ * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slots_, h_slots_, (size_t)B * q_len * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_kvlen_, h_kv.data(), B * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sslots_, h_ss.data(), B * 4, cudaMemcpyHostToDevice, st));

    // Bucketed sparse-attention hint & graph key for Qwen4 and NemoChonk (dense <= 2048/2051 skips indexer completely;
    // dedicated buckets through 256K / 512K / 1M prevent stale-stride graph truncation!).
    int q4_bucket = 0;
    int q4_seq_hint = 2051;
    if (is_qwen4() || is_nemochonk()) {
        const int dense_cap = is_nemochonk()
            ? NemoChonkConfig::DSA_INDEX_TOPK
            : (Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX);
        if (max_seq_hint <= dense_cap) {
            q4_bucket = 0; q4_seq_hint = dense_cap;
        } else if (max_seq_hint <= 16384) {
            q4_bucket = 1; q4_seq_hint = 16384;
        } else if (max_seq_hint <= 65536) {
            q4_bucket = 2; q4_seq_hint = 65536;
        } else if (max_seq_hint <= 262144) {
            q4_bucket = 3; q4_seq_hint = 262144;
        } else if (max_seq_hint <= 524288) {
            q4_bucket = 4; q4_seq_hint = 524288;
        } else {
            q4_bucket = 5; q4_seq_hint = std::max(Qwen4Config::MAX_POSITION_EMBEDDINGS, max_seq_hint);
        }
    }
    const int graph_key = (is_qwen4() || is_nemochonk()) ? (B * 6 + q4_bucket) : B;

    if (run_spec) {
        CUDA_CHECK(cudaMemcpyAsync(d_anchor_, h_anchor.data(), B * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_prefix_len_, h_prefix.data(), B * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots_, h_ctx_sl.data(), (size_t)B * q_len * 4, cudaMemcpyHostToDevice, st));
        if (is_nemochonk()) {
            CUDA_CHECK(cudaMemcpyAsync(d_draft_pos_, h_meta_, (size_t)B * q_len * 4, cudaMemcpyHostToDevice, st));
        }

        if (!all_greedy) {
            std::vector<float> ts(B), tps(B), unifs((size_t)B * (q_len - 1));
            std::vector<int32_t> tks(B);
            std::vector<uint64_t> sds(B);
            std::vector<uint8_t> gm(B);
            for (int b = 0; b < B; ++b) {
                ts[b] = batch[b]->sampling.temperature;
                tks[b] = batch[b]->sampling.top_k;
                tps[b] = batch[b]->sampling.top_p;
                gm[b] = batch[b]->sampling.is_greedy() ? 1 : 0;
                sds[b] = splitmix64(batch[b]->rng_state);
                for (int e = 0; e < q_len - 1; ++e) {
                    unifs[(size_t)b * (q_len - 1) + e] = next_uniform(batch[b]->rng_state);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_temps_, ts.data(), B * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_topks_, tks.data(), B * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_topps_, tps.data(), B * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_seeds_, sds.data(), B * 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_greedy_mask_, gm.data(), B, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_uniforms_, unifs.data(), unifs.size() * 4, cudaMemcpyHostToDevice, st));
        }

        auto enqueue_spec = [&]() {
            if (is_nemochonk()) {
                nemochonk.mtp_propose_candidates(
                    d_anchor_, d_prefix_len_, d_sslots_, d_bt_, d_candidates_,
                    B, q_len, max_blocks_per_seq_, q4_seq_hint, st);
                nemochonk.forward_decode(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, q_len, max_blocks_per_seq_, q4_seq_hint,
                    /*commit_inplace=*/false, nemochonk.ws.logits, st);
                launch_argmax(nemochonk.ws.logits, d_top1_, B * q_len, NemoChonkConfig::VOCAB_SIZE, st);
                launch_dflash_accept_greedy(
                    d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                    B, q_len, st);
                nemochonk.commit_verify(d_sslots_, d_commit_, B, q_len, st);
                nemochonk.mtp_commit_verify(
                    d_candidates_, nemochonk.ws.final_h, d_prefix_len_, d_commit_,
                    d_sslots_, d_bt_, B, q_len, max_blocks_per_seq_, st);
            } else if (is_muse_glimmer() && enable_muse_dflash_) {
                draft.propose_candidates(
                    muse_glimmer, d_anchor_, d_prefix_len_, d_sslots_,
                    all_greedy ? nullptr : d_temps_,
                    all_greedy ? nullptr : d_greedy_mask_,
                    all_greedy ? nullptr : d_uniforms_,
                    d_draft_ids_, d_draft_pos_, d_candidates_,
                    B, q_len, st);
                muse_glimmer.forward_decode(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, q_len, max_blocks_per_seq_, 65536,
                    /*commit_inplace=*/false, muse_glimmer.ws.logits, st,
                    /*capture_aux_hidden=*/true);
                const int mv = muse_glimmer.weights.cfg.vocab_size;
                if (all_greedy) {
                    launch_argmax(muse_glimmer.ws.logits, d_top1_, B * q_len, mv, st);
                    launch_dflash_accept_greedy(
                        d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                        B, q_len, st);
                } else {
                    launch_dflash_accept_sampling(
                        muse_glimmer.ws.logits, d_candidates_, draft.ws.topk_ids, draft.ws.q_rows,
                        d_temps_, d_topks_, d_topps_, d_seeds_,
                        d_accept_, d_commit_, d_bonus_, d_out_toks_,
                        B, q_len, mv, st);
                }
                muse_glimmer.commit_verify(d_sslots_, d_draft_pos_, d_commit_, B, q_len, st);
                draft.materialize_context_kv(
                    muse_glimmer, muse_glimmer.ws.aux_hidden, d_draft_pos_, d_ctx_slots_,
                    B * q_len, st, d_commit_, q_len);
            } else if (is_qwen4() && enable_qwen4_dflash_) {
                draft.propose_candidates(
                    qwen4, d_anchor_, d_prefix_len_, d_sslots_,
                    all_greedy ? nullptr : d_temps_,
                    all_greedy ? nullptr : d_greedy_mask_,
                    all_greedy ? nullptr : d_uniforms_,
                    d_draft_ids_, d_draft_pos_, d_candidates_,
                    B, q_len, st);
                qwen4.forward_decode(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_sslots_, d_kvlen_,
                    B, q_len, max_blocks_per_seq_, q4_seq_hint,
                    /*commit_inplace=*/false, st, nullptr, /*capture_aux_hidden=*/true);
                if (all_greedy) {
                    launch_argmax(qwen4.ws.logits, d_top1_, B * q_len, Qwen4Config::VOCAB_SIZE, st);
                    launch_dflash_accept_greedy(
                        d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                        B, q_len, st);
                } else {
                    launch_dflash_accept_sampling(
                        qwen4.ws.logits, d_candidates_, draft.ws.topk_ids, draft.ws.q_rows,
                        d_temps_, d_topks_, d_topps_, d_seeds_,
                        d_accept_, d_commit_, d_bonus_, d_out_toks_,
                        B, q_len, Qwen4Config::VOCAB_SIZE, st);
                }
                qwen4.commit_verify(d_sslots_, d_prefix_len_, d_commit_, B, q_len, st);
                draft.materialize_context_kv(
                    qwen4, qwen4.ws.aux_hidden, d_draft_pos_, d_ctx_slots_, B * q_len, st, d_commit_, q_len);
            } else if (is_qwen4()) {
                qwen4_mtp.propose_candidates(
                    qwen4, d_anchor_, d_prefix_len_, d_sslots_,
                    d_bt_, max_blocks_per_seq_, q4_seq_hint,
                    all_greedy ? nullptr : d_temps_,
                    all_greedy ? nullptr : d_greedy_mask_,
                    all_greedy ? nullptr : d_uniforms_,
                    d_draft_pos_, d_candidates_,
                    B, q_len, st);
                qwen4.forward_decode(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_sslots_, d_kvlen_,
                    B, q_len, max_blocks_per_seq_, q4_seq_hint,
                    /*commit_inplace=*/false, st);
                if (all_greedy) {
                    launch_argmax(qwen4.ws.logits, d_top1_, B * q_len, Qwen4Config::VOCAB_SIZE, st);
                    launch_dflash_accept_greedy(
                        d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                        B, q_len, st);
                } else {
                    launch_dflash_accept_sampling(
                        qwen4.ws.logits, d_candidates_, qwen4_mtp.ws.topk_ids, qwen4_mtp.ws.q_rows,
                        d_temps_, d_topks_, d_topps_, d_seeds_,
                        d_accept_, d_commit_, d_bonus_, d_out_toks_,
                        B, q_len, Qwen4Config::VOCAB_SIZE, st);
                }
                qwen4.commit_verify(d_sslots_, d_prefix_len_, d_commit_, B, q_len, st);
                qwen4_mtp.commit_verify(
                    qwen4, d_candidates_, qwen4.ws.hc_hidden, d_prefix_len_, d_commit_,
                    d_sslots_, d_bt_, B, q_len, max_blocks_per_seq_, st);
            } else if (is_inkling2()) {
                inkling2_mtp.propose_candidates(
                    inkling2, d_anchor_, d_prefix_len_, d_sslots_,
                    d_bt_, max_blocks_per_seq_, 65536,
                    all_greedy ? nullptr : d_temps_,
                    all_greedy ? nullptr : d_greedy_mask_,
                    all_greedy ? nullptr : d_uniforms_,
                    d_draft_pos_, d_candidates_,
                    B, st);
                inkling2.forward_decode(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, q_len, max_blocks_per_seq_, 65536,
                    /*commit_inplace=*/false, inkling2.ws.logits, st,
                    nullptr, /*capture_aux_hidden=*/true);
                if (all_greedy) {
                    launch_argmax(inkling2.ws.logits, d_top1_, B * q_len, Inkling2Config::UNPADDED_VOCAB_SIZE, st);
                    launch_dflash_accept_greedy(
                        d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                        B, q_len, st);
                } else {
                    launch_dflash_accept_sampling(
                        inkling2.ws.logits, d_candidates_, inkling2_mtp.ws.topk_ids, inkling2_mtp.ws.q_rows,
                        d_temps_, d_topks_, d_topps_, d_seeds_,
                        d_accept_, d_commit_, d_bonus_, d_out_toks_,
                        B, q_len, Inkling2Config::UNPADDED_VOCAB_SIZE, st);
                }
                inkling2.commit_verify(d_sslots_, d_draft_pos_, d_commit_, B, q_len, st);
                inkling2_mtp.materialize_context_kv(
                    inkling2, inkling2.ws.aux_hidden, d_draft_pos_, d_sslots_, d_slots_,
                    B * q_len, B, st, d_commit_, nullptr, q_len);
            } else {
                draft.propose_candidates(
                    target, d_anchor_, d_prefix_len_, d_sslots_,
                    all_greedy ? nullptr : d_temps_,
                    all_greedy ? nullptr : d_greedy_mask_,
                    all_greedy ? nullptr : d_uniforms_,
                    d_draft_ids_, d_draft_pos_, d_candidates_,
                    B, q_len, st);
                target.forward_decode_verify(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, q_len, max_blocks_per_seq_, 65536,
                    /*commit_gdn_inplace=*/false, /*capture_aux_hidden=*/true,
                    target.ws.logits, st);
                if (all_greedy) {
                    launch_argmax(target.ws.logits, d_top1_, B * q_len, Qwen35Config::VOCAB_SIZE, st);
                    launch_dflash_accept_greedy(
                        d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                        B, q_len, st);
                } else {
                    launch_dflash_accept_sampling(
                        target.ws.logits, d_candidates_, draft.ws.topk_ids, draft.ws.q_rows,
                        d_temps_, d_topks_, d_topps_, d_seeds_,
                        d_accept_, d_commit_, d_bonus_, d_out_toks_,
                        B, q_len, Qwen35Config::VOCAB_SIZE, st);
                }
                target.commit_gdn_verify(d_sslots_, d_commit_, B, q_len, st);
                draft.materialize_context_kv(
                    target, target.ws.aux_hidden, d_draft_pos_, d_ctx_slots_, B * q_len, st, d_commit_, q_len);
            }
        };

        int eff_q_len = q_len;
        const bool use_adaptive_qwen4 =
            is_qwen4() && enable_qwen4_dflash_ && (B == 1) && (cfg.draft_conf > 0.0f) && (q_len >= 2);

        if (use_adaptive_qwen4) {
            // Two-stage graphed adaptive speculative verify (100% lossless!):
            //   1) Propose graph runs DFlash2 block_size=q_len and computes cumulative confidence verify length.
            //   2) Verify+commit graph runs Qwen4 for only v_len in {1,2,3,4,6,8}, skipping rejected MoE experts!
            auto enqueue_propose = [&]() {
                draft.propose_candidates(
                    qwen4, d_anchor_, d_prefix_len_, d_sslots_,
                    all_greedy ? nullptr : d_temps_,
                    all_greedy ? nullptr : d_greedy_mask_,
                    all_greedy ? nullptr : d_uniforms_,
                    d_draft_ids_, d_draft_pos_, d_candidates_,
                    1, q_len, st, cfg.draft_conf, d_eff_vlen_);
            };
            const int prop_key = all_greedy ? 1 : 2;
            if (cfg.enable_cuda_graph) {
                auto it = propose_spec_graphs_.find(prop_key);
                if (it == propose_spec_graphs_.end()) {
                    enqueue_propose();
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    propose_spec_graphs_[prop_key] = GraphEntry{nullptr, nullptr};
                } else if (it->second.exec == nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    enqueue_propose();
                    CUDA_CHECK(cudaStreamEndCapture(st, &it->second.graph));
                    CUDA_CHECK(cudaGraphInstantiate(&it->second.exec, it->second.graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
                } else {
                    CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
                }
            } else {
                enqueue_propose();
            }

            CUDA_CHECK(cudaMemcpyAsync(h_eff_vlen_, d_eff_vlen_, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            static int min_vlen = []() {
                if (const char* mv = std::getenv("AMPEREGEN_DRAFT_MIN_VLEN")) {
                    int v = atoi(mv);
                    if (v >= 1 && v <= 8) return v;
                }
                return 2;
            }();
            int v_len = std::max(std::min(min_vlen, q_len), std::min(q_len, h_eff_vlen_[0]));
            if (v_len == 5 && q_len >= 6) v_len = 6;
            else if (v_len == 7 && q_len >= 8) v_len = 8;
            eff_q_len = v_len;

            auto enqueue_verify = [&]() {
                launch_dflash_set_kvlen(d_prefix_len_, d_kvlen_, 1, v_len, st);
                qwen4.forward_decode(
                    d_candidates_, d_draft_pos_, d_slots_, d_bt_, d_sslots_, d_kvlen_,
                    1, v_len, max_blocks_per_seq_, q4_seq_hint,
                    /*commit_inplace=*/false, st, nullptr, /*capture_aux_hidden=*/true);
                if (all_greedy) {
                    launch_argmax(qwen4.ws.logits, d_top1_, v_len, Qwen4Config::VOCAB_SIZE, st);
                    launch_dflash_accept_greedy(
                        d_candidates_, d_top1_, d_accept_, d_commit_, d_bonus_, d_out_toks_, nullptr,
                        1, v_len, st);
                } else {
                    launch_dflash_accept_sampling(
                        qwen4.ws.logits, d_candidates_, draft.ws.topk_ids, draft.ws.q_rows,
                        d_temps_, d_topks_, d_topps_, d_seeds_,
                        d_accept_, d_commit_, d_bonus_, d_out_toks_,
                        1, v_len, Qwen4Config::VOCAB_SIZE, st);
                }
                qwen4.commit_verify(d_sslots_, d_prefix_len_, d_commit_, 1, v_len, st);
                draft.materialize_context_kv(
                    qwen4, qwen4.ws.aux_hidden, d_draft_pos_, d_ctx_slots_, v_len, st, d_commit_, v_len);
            };

            const int ver_key = (q4_bucket * 32 + v_len) * 2 + (all_greedy ? 0 : 1);
            if (cfg.enable_cuda_graph) {
                auto it = verify_spec_graphs_.find(ver_key);
                if (it == verify_spec_graphs_.end()) {
                    enqueue_verify();
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    verify_spec_graphs_[ver_key] = GraphEntry{nullptr, nullptr};
                } else if (it->second.exec == nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    enqueue_verify();
                    CUDA_CHECK(cudaStreamEndCapture(st, &it->second.graph));
                    CUDA_CHECK(cudaGraphInstantiate(&it->second.exec, it->second.graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
                } else {
                    CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
                }
            } else {
                enqueue_verify();
            }
        } else {
            auto& gmap = all_greedy ? greedy_spec_graphs_ : sampling_spec_graphs_;
            if (cfg.enable_cuda_graph) {
                auto it = gmap.find(graph_key);
                if (it == gmap.end()) {
                    enqueue_spec();
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    gmap[graph_key] = GraphEntry{nullptr, nullptr};
                } else if (it->second.exec == nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    enqueue_spec();
                    CUDA_CHECK(cudaStreamEndCapture(st, &it->second.graph));
                    CUDA_CHECK(cudaGraphInstantiate(&it->second.exec, it->second.graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
                } else {
                    CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
                }
            } else {
                enqueue_spec();
            }
        }

        // Copy commit_lens[B], bonus_ids[B], out_tokens[B * eff_q_len] D2H
        CUDA_CHECK(cudaMemcpyAsync(h_out_, d_commit_, B * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_out_ + B, d_bonus_, B * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_out_ + 2 * B, d_out_toks_, (size_t)B * eff_q_len * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        int total_emitted = 0;
        int total_pushed = 0;
        int total_correct = 0;
        int total_proposed = B * std::max(0, eff_q_len - 1);
        int active_ctx_tokens = 0;
        std::vector<std::pair<std::shared_ptr<Request>, std::string>> to_finish;
        for (int b = 0; b < B; ++b) {
            auto& req = batch[b];
            int c_len = h_out_[b];
            int32_t bonus = h_out_[B + b];
            const int32_t* toks = h_out_ + 2 * B + b * eff_q_len;
            int32_t old_anchor = req->anchor_token;

            // Exact tokens committed into KV/GDN/DFlash2 on GPU are [old_anchor, toks[0..c_len-2]]
            req->committed_tokens.push_back(old_anchor);
            for (int k = 0; k < c_len - 1; ++k) {
                req->committed_tokens.push_back(toks[k]);
            }

            req->seq_len += c_len;
            active_ctx_tokens += req->seq_len;
            trim_unused_kv_blocks(req, req->seq_len);
            req->anchor_token = bonus;
            total_emitted += c_len;
            int correct_drafts = std::max(0, c_len - 1);
            total_correct += correct_drafts;

            req->spec_steps += 1;
            req->spec_committed += (uint64_t)c_len;
            req->spec_correct_drafts += (uint64_t)correct_drafts;
            req->spec_proposed_drafts += (uint64_t)std::max(0, eff_q_len - 1);

            bool finished = false;
            int stop_k = -1;
            std::string reason;
            for (int k = 0; k < c_len; ++k) {
                int32_t tok = toks[k];
                req->generated_tokens += 1;
                total_pushed += 1;
                req->push_token(tok);
                if (is_eos_token(tok)) {
                    finished = true; stop_k = k; reason = "stop"; break;
                }
                if (req->generated_tokens >= req->sampling.max_tokens || req->seq_len + 1 >= cfg.context_length) {
                    finished = true; stop_k = k; reason = "length"; break;
                }
            }
            if (finished) {
                if (stop_k < c_len - 1) req->clean_commit_for_cache = false;
                to_finish.emplace_back(req, std::move(reason));
            }
        }
        metrics.total_gen_tokens.fetch_add(total_pushed);
        metrics.total_spec_steps.fetch_add(B);
        metrics.total_spec_committed.fetch_add(total_emitted);
        metrics.total_spec_correct_drafts.fetch_add(total_correct);
        metrics.total_spec_proposed_drafts.fetch_add(total_proposed);

        decode_log_steps_ += 1;
        win_decode_tokens_ += total_emitted;
        win_spec_steps_ += B;
        win_spec_committed_ += total_emitted;
        win_spec_correct_ += total_correct;
        win_spec_proposed_ += total_proposed;
        win_decode_sec_ += dt;

        if (win_decode_sec_ > 1e-6) {
            double cur_tps = (double)win_decode_tokens_ / win_decode_sec_;
            metrics.recent_decode_tps.store(cur_tps);
            if (decode_log_steps_ >= 4 && win_decode_tokens_ >= 8) {
                atomic_max_double(metrics.peak_decode_tps, cur_tps);
            }
        }
        if (win_spec_steps_ > 0) {
            metrics.recent_accept_len.store((double)win_spec_committed_ / (double)win_spec_steps_);
        }
        if (win_spec_proposed_ > 0) {
            metrics.recent_accept_rate.store((double)win_spec_correct_ / (double)win_spec_proposed_);
        }

        if (cfg.decode_log_interval > 0 && decode_log_steps_ >= cfg.decode_log_interval) {
            double win_tps = (win_decode_sec_ > 1e-6) ? ((double)win_decode_tokens_ / win_decode_sec_) : 0.0;
            double win_acc_len = (win_spec_steps_ > 0) ? ((double)win_spec_committed_ / (double)win_spec_steps_) : 1.0;
            double win_acc_rate = (win_spec_proposed_ > 0) ? ((double)win_spec_correct_ / (double)win_spec_proposed_) : 0.0;
            double kv_usage = (double)metrics.kv_blocks_used.load() / std::max(1, metrics.kv_blocks_total.load());
            std::string ts = local_timestamp();
            fprintf(stderr,
                    "[%s] Decode batch, #running-req: %d, #token: %d, token usage: %.2f, accept len: %.2f, accept rate: %.2f, cuda graph: %s, TG (gen throughput): %.2f tok/s, #queue-req: %d\n",
                    ts.c_str(), B, active_ctx_tokens, kv_usage,
                    win_acc_len, win_acc_rate,
                    cfg.enable_cuda_graph ? "True" : "False",
                    win_tps, metrics.waiting_requests.load());
            fflush(stderr);
            decode_log_steps_ = 0;
            win_decode_tokens_ = 0;
            win_spec_steps_ = 0;
            win_spec_committed_ = 0;
            win_spec_correct_ = 0;
            win_spec_proposed_ = 0;
            win_decode_sec_ = 0.0;
        }

        for (auto& [req, reason] : to_finish) {
            finish_request(req, reason);
        }
        if ((int)to_finish.size() == B) {
            // Reset partial decode window once batch drains so next request starts clean
            decode_log_steps_ = 0;
            win_decode_tokens_ = 0;
            win_spec_steps_ = 0;
            win_spec_committed_ = 0;
            win_spec_correct_ = 0;
            win_spec_proposed_ = 0;
            win_decode_sec_ = 0.0;
        }
    } else {
        // Standard 1-token-per-request decode (handles temperature > 0, top_k, top_p, or --no-spec)
        CUDA_CHECK(cudaMemcpyAsync(d_tok_, h_tok.data(), B * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_meta_, B * 4, cudaMemcpyHostToDevice, st));

        auto enqueue_dec = [&]() {
            if (is_nemochonk()) {
                nemochonk.forward_decode(
                    d_tok_, d_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, 1, max_blocks_per_seq_, q4_seq_hint,
                    /*commit_inplace=*/true, nemochonk.ws.logits, st);
            } else if (is_muse_glimmer()) {
                muse_glimmer.forward_decode(
                    d_tok_, d_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, 1, max_blocks_per_seq_, 65536,
                    /*commit_inplace=*/true, muse_glimmer.ws.logits, st,
                    /*capture_aux_hidden=*/false);
            } else if (is_qwen4()) {
                qwen4.forward_decode(
                    d_tok_, d_pos_, d_slots_, d_bt_, d_sslots_, d_kvlen_,
                    B, 1, max_blocks_per_seq_, q4_seq_hint,
                    /*commit_inplace=*/true, st);
            } else if (is_inkling2()) {
                inkling2.forward_decode(
                    d_tok_, d_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, 1, max_blocks_per_seq_, 65536,
                    /*commit_inplace=*/true, inkling2.ws.logits, st);
            } else {
                target.forward_decode_verify(
                    d_tok_, d_pos_, d_slots_, d_bt_, d_kvlen_, d_sslots_,
                    B, 1, max_blocks_per_seq_, 65536,
                    /*commit_gdn_inplace=*/true, /*capture_aux_hidden=*/cfg.enable_dflash,
                    target.ws.logits, st);
                if (cfg.enable_dflash) {
                    draft.materialize_context_kv(target, target.ws.aux_hidden, d_pos_, d_sslots_, B, st);
                }
            }
        };

        if (cfg.enable_cuda_graph) {
            auto it = nospec_graphs_.find(graph_key);
            if (it == nospec_graphs_.end()) {
                enqueue_dec();
                CUDA_CHECK(cudaStreamSynchronize(st));
                nospec_graphs_[graph_key] = GraphEntry{nullptr, nullptr};
            } else if (it->second.exec == nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                enqueue_dec();
                CUDA_CHECK(cudaStreamEndCapture(st, &it->second.graph));
                CUDA_CHECK(cudaGraphInstantiate(&it->second.exec, it->second.graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
            } else {
                CUDA_CHECK(cudaGraphLaunch(it->second.exec, st));
            }
        } else {
            enqueue_dec();
        }

        const int vocab_sz = active_vocab_size();
        const __nv_bfloat16* logits_ptr = active_logits_buf();
        if (all_greedy) {
            launch_argmax(logits_ptr, d_top1_, B, vocab_sz, st);
        } else {
            std::vector<float> ts(B), tps(B);
            std::vector<int32_t> tks(B);
            std::vector<uint64_t> sds(B);
            for (int b = 0; b < B; ++b) {
                ts[b] = batch[b]->sampling.temperature;
                tks[b] = batch[b]->sampling.top_k;
                tps[b] = batch[b]->sampling.top_p;
                sds[b] = splitmix64(batch[b]->rng_state);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_temps_, ts.data(), B * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_topks_, tks.data(), B * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_topps_, tps.data(), B * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_seeds_, sds.data(), B * 8, cudaMemcpyHostToDevice, st));
            launch_sample_topkp(logits_ptr, d_temps_, d_topks_, d_topps_, d_seeds_, d_top1_, B, vocab_sz, st);
        }

        CUDA_CHECK(cudaMemcpyAsync(h_out_, d_top1_, B * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        int active_ctx_tokens = 0;
        std::vector<std::pair<std::shared_ptr<Request>, std::string>> to_finish;
        for (int b = 0; b < B; ++b) {
            auto& req = batch[b];
            int32_t tok = h_out_[b];
            req->committed_tokens.push_back(req->anchor_token);
            req->seq_len += 1;
            active_ctx_tokens += req->seq_len;
            req->anchor_token = tok;
            req->generated_tokens += 1;
            req->push_token(tok);
            if (is_eos_token(tok)) {
                to_finish.emplace_back(req, "stop");
            } else if (req->generated_tokens >= req->sampling.max_tokens || req->seq_len + 1 >= cfg.context_length) {
                to_finish.emplace_back(req, "length");
            }
        }
        metrics.total_gen_tokens.fetch_add(B);
        decode_log_steps_ += 1;
        win_decode_tokens_ += B;
        win_decode_sec_ += dt;
        if (win_decode_sec_ > 1e-6) {
            double cur_tps = (double)win_decode_tokens_ / win_decode_sec_;
            metrics.recent_decode_tps.store(cur_tps);
            if (decode_log_steps_ >= 4 && win_decode_tokens_ >= 8) {
                atomic_max_double(metrics.peak_decode_tps, cur_tps);
            }
        }
        if (cfg.decode_log_interval > 0 && decode_log_steps_ >= cfg.decode_log_interval) {
            double win_tps = (win_decode_sec_ > 1e-6) ? ((double)win_decode_tokens_ / win_decode_sec_) : 0.0;
            double kv_usage = (double)metrics.kv_blocks_used.load() / std::max(1, metrics.kv_blocks_total.load());
            std::string ts = local_timestamp();
            fprintf(stderr,
                    "[%s] Decode batch, #running-req: %d, #token: %d, token usage: %.2f, cuda graph: %s, TG (gen throughput): %.2f tok/s, #queue-req: %d\n",
                    ts.c_str(), B, active_ctx_tokens, kv_usage,
                    cfg.enable_cuda_graph ? "True" : "False",
                    win_tps, metrics.waiting_requests.load());
            fflush(stderr);
            decode_log_steps_ = 0;
            win_decode_tokens_ = 0;
            win_decode_sec_ = 0.0;
        }
        for (auto& [req, reason] : to_finish) {
            finish_request(req, reason);
        }
        if ((int)to_finish.size() == B) {
            decode_log_steps_ = 0;
            win_decode_tokens_ = 0;
            win_decode_sec_ = 0.0;
        }
    }
}

void Scheduler::loop() {
    while (!stop_flag_.load()) {
        cleanup_cancelled();
        admit_waiting();

        // Remove any finished requests from running_
        running_.erase(
            std::remove_if(running_.begin(), running_.end(), [](const auto& r) { return !r->active; }),
            running_.end());
        metrics.running_requests.store((int)running_.size());

        if (running_.empty()) {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait_for(lk, std::chrono::milliseconds(5), [&] {
                return stop_flag_.load() || !waiting_.empty();
            });
            continue;
        }

        // Prioritize chunked prefill for any newly admitted request (1 chunk per tick)
        std::shared_ptr<Request> prefill_req;
        std::vector<std::shared_ptr<Request>> decode_batch;
        for (const auto& r : running_) {
            if (!r->prefill_done) {
                if (!prefill_req) prefill_req = r;
            } else {
                decode_batch.push_back(r);
            }
        }

        if (prefill_req) {
            bool has_dec = !decode_batch.empty();
            step_prefill_one(prefill_req, has_dec);
            if (has_dec) {
                // Give active streaming decode requests multiple steps between concurrent prefill chunks
                for (int d = 0; d < 8 && !decode_batch.empty(); ++d) {
                    step_decode_batch(decode_batch);
                    decode_batch.erase(
                        std::remove_if(decode_batch.begin(), decode_batch.end(),
                                       [](const auto& r) { return !r->active || r->cancelled.load(); }),
                        decode_batch.end());
                }
            }
        } else if (!decode_batch.empty()) {
            step_decode_batch(decode_batch);
        }
    }
}

} // namespace amperegen
