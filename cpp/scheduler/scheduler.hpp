#pragma once
#include "model/dflash_model.hpp"
#include "model/inkling2_model.hpp"
#include "model/inkling2_mtp.hpp"
#include "model/muse_glimmer_model.hpp"
#include "model/muse_glimmer_vision.hpp"
#include "model/nemochonk_model.hpp"
#include "model/qwen35_model.hpp"
#include "model/qwen4_model.hpp"
#include "model/qwen4_mtp.hpp"
#include "model/qwen4_vision.hpp"
#include "vision/muse_glimmer_image_processor.hpp"
#include "vision/qwen4_image_processor.hpp"
#include "scheduler/nvml_monitor.hpp"
#include "server/telemetry_db.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace amperegen {

struct SamplingParams {
    float temperature = 1.0f;
    int top_k = 20;
    float top_p = 0.95f;
    int max_tokens = 2048;
    uint64_t seed = 0;
    bool has_seed = false;
    std::vector<std::string> stop_strings;

    bool is_greedy() const { return temperature <= 1e-5f || top_k == 1; }
};

struct TokenEvent {
    int32_t token_id = -1;
    bool finished = false;
    std::string finish_reason; // "stop", "length", "cancelled", "error"
};

struct Request {
    uint64_t id = 0;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> committed_tokens; // exact tokens [0..seq_len-1] committed into KV/GDN/DFlash2
    int sys_prefix_len = 0;                // optional system-prompt+tools boundary for shared-system caching
    SamplingParams sampling;

    // Optional Qwen4 multimodal vision inputs (empty for text-only requests)
    std::vector<ProcessedImage> images;
    std::vector<int32_t> mrope_pos;              // [prompt_ids.size() * 3] = (t, h, w) per prompt token
    std::vector<int32_t> vision_token_positions; // sorted prompt indices matching ViT embeddings 1-to-1
    int32_t mrope_delta = 0;
    __nv_bfloat16* d_vis_embeds = nullptr;       // GPU [num_vis_embeds, 2048], freed once prefill finishes
    int num_vis_embeds = 0;
    bool has_vision() const { return !vision_token_positions.empty(); }

    // Runtime state (owned by scheduler thread once admitted)
    int state_slot = -1;
    std::vector<int32_t> kv_blocks;
    int prefill_offset = 0;
    int cached_tokens = 0;    // tokens restored from hybrid prefix cache
    int seq_len = 0;          // total tokens currently committed in KV cache
    int32_t anchor_token = 0; // last emitted token (next step's anchor)
    int generated_tokens = 0;
    uint64_t rng_state = 123456789ULL;
    bool prefill_done = false;
    bool active = false;
    bool clean_commit_for_cache = true; // false if post-EOS/post-limit tokens were committed during spec verify

    // Per-request telemetry timers & counters (PP, TG, TTFT, spec accept)
    std::chrono::steady_clock::time_point t_submit{};
    std::chrono::steady_clock::time_point t_first_token{};
    bool has_first_token = false;
    double prefill_sec = 0.0;
    uint64_t spec_steps = 0;
    uint64_t spec_committed = 0;
    uint64_t spec_correct_drafts = 0;
    uint64_t spec_proposed_drafts = 0;

    // Thread-safe streaming output queue to HTTP worker thread
    std::mutex out_mu;
    std::condition_variable out_cv;
    std::deque<TokenEvent> out_queue;
    std::atomic<bool> cancelled{false};

    void push_token(int32_t tok) {
        std::lock_guard<std::mutex> lk(out_mu);
        out_queue.push_back(TokenEvent{tok, false, ""});
        out_cv.notify_one();
    }
    void push_finish(const std::string& reason) {
        std::lock_guard<std::mutex> lk(out_mu);
        out_queue.push_back(TokenEvent{-1, true, reason});
        out_cv.notify_one();
    }
    bool pop_event(TokenEvent& ev) {
        std::unique_lock<std::mutex> lk(out_mu);
        out_cv.wait(lk, [&] { return !out_queue.empty(); });
        ev = out_queue.front();
        out_queue.pop_front();
        return true;
    }
    void pop_events_batch(std::vector<TokenEvent>& out) {
        out.clear();
        std::unique_lock<std::mutex> lk(out_mu);
        out_cv.wait(lk, [&] { return !out_queue.empty(); });
        while (!out_queue.empty()) {
            out.push_back(std::move(out_queue.front()));
            out_queue.pop_front();
        }
    }
};

struct EngineConfig {
    std::string model_dir = "./models/Qwen3.8-27B-FP8";
    std::string draft_dir = "./models/Qwen3.8-27B-DFlash2";
    std::string served_model_name = "Qwen3.8-27B-FP8";
    std::string weight_backend = "auto"; // "auto" or explicit compiled plugin ID (e.g. "qwen_fp8", "redhat_int4")
    std::string ple_offload = "auto";    // Qwen4 PLE table placement: "auto", "gpu", "cpu"
    std::string ple_fp8 = "auto";        // Qwen4 FITQ2 exact BF16 PLE -> scaled FP8 E4M3 (20.5 GB): "auto", "on", "off"
    std::string embed_offload = "auto";  // Qwen4 embed_tokens placement: "auto" (cpu on <28GB), "gpu", "cpu"
    std::string dense_fp8 = "auto";      // Qwen4 load-time FP8 dense linears: "auto" (on on <28GB), "on", "off"
    std::string blackwell_fp4 = "auto";  // Native Blackwell sm_120a/sm_121a FP4 MMA: "auto", "on", "off"
    bool muse_nvfp4_bf16_dequant = false; // MuseGlimmer NVFP4: host-dequant to BF16 at load (fallback; packed is default)
    std::string vision_mode = "auto";    // ViT vision encoder (Qwen4 / MuseGlimmer): "auto" (on if >=26 GiB GPU), "on", "off"
    int vision_max_pixels = 4194304;     // Max pixels per image (default 2048x2048)
    int context_length = 200000;
    bool allow_auto_truncate = true;
    int max_running_requests = 16;
    int chunked_prefill_size = 8192;
    bool enable_dflash = true;
    int block_size = 8;        // Qwen4 MTP: default 4 (2..8); Qwen3.8/Inkling2: 8
    float draft_conf = 0.12f;  // Adaptive Qwen4 DFlash2 cumulative confidence cutoff (0 = fixed block_size; 100% lossless)
    bool draft_fp8 = true;     // 100% lossless for target!
    bool fp8_lm_draft = true;  // 100% lossless for target!
    bool enable_cuda_graph = true;
    size_t kv_pool_bytes = 18ULL * 1024 * 1024 * 1024; // ~589K FP8 KV tokens on 64GB (auto-sized on <48GB)
    int prefix_cache_slots = 24; // Hybrid KV + GDN/SWA + draft cached prefix checkpoints in VRAM (0 = disabled)
    int decode_log_interval = 40; // SGLang-style periodic decode telemetry log interval (steps)
    std::string telemetry_db_path = ""; // SQLite WAL path (empty = platform default)
    bool enable_telemetry_db = true;    // Persistent numeric-only telemetry DB (--no-telemetry-db to disable)
    bool explicit_max_running = false;
    bool explicit_chunk_size = false;
    bool explicit_block_size = false;
    bool explicit_draft_conf = false;
    bool explicit_kv_pool = false;
    bool explicit_prefix_cache = false;
    bool explicit_draft_dir = false;
    bool explicit_blackwell_fp4 = false;
};

struct EngineMetrics {
    std::atomic<int> running_requests{0};
    std::atomic<int> waiting_requests{0};
    std::atomic<int> kv_blocks_used{0};
    std::atomic<int> kv_blocks_total{0};
    std::atomic<int> prefix_cache_checkpoints{0};
    std::atomic<int> prefix_cache_capacity{0};
    std::atomic<uint64_t> total_prefix_cache_hits{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_cached_tokens{0};
    std::atomic<uint64_t> total_gen_tokens{0};
    std::atomic<uint64_t> total_requests_completed{0};
    std::atomic<uint64_t> total_spec_steps{0};
    std::atomic<uint64_t> total_spec_committed{0};
    std::atomic<uint64_t> total_spec_correct_drafts{0};
    std::atomic<uint64_t> total_spec_proposed_drafts{0};
    std::atomic<double> recent_prefill_tps{0.0};
    std::atomic<double> peak_prefill_tps{0.0};
    std::atomic<double> recent_decode_tps{0.0};
    std::atomic<double> peak_decode_tps{0.0};
    std::atomic<double> recent_accept_len{0.0};
    std::atomic<double> recent_accept_rate{0.0};
    std::atomic<double> last_ttft_sec{0.0};
    std::atomic<double> total_ttft_sec{0.0};
    std::atomic<uint64_t> total_ttft_count{0};
    std::atomic<double> total_e2e_sec{0.0};
};

struct CompletedRequestTelemetry {
    uint64_t id = 0;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int gen_tokens = 0;
    double pp_tps = 0.0;
    double tg_tps = 0.0;
    double ttft_ms = 0.0;
    double accept_len = 1.0;
    std::string finish_reason;
};

struct PrefixCheckpoint {
    uint64_t id = 0;
    uint64_t last_used_tick = 0;
    std::vector<int32_t> tokens;         // exact committed token sequence [0..L-1]
    std::vector<int32_t> full_kv_blocks; // L / 16 immutable shared refcounted FP8 KV blocks
    int32_t tail_kv_block = -1;          // private refcounted partial tail block if L % 16 != 0
    int state_slot = -1;                 // owns 1 hybrid slot (48-layer GDN + 5-layer DFlash2)
    int logits_slot = -1;                // optional slot in d_cached_logits_ for exact 100% prompt hits
};

enum class ModelFamily {
    QWEN35,
    INKLING2_LOOP,
    QWEN4_MOE,
    MUSE_GLIMMER,
    NEMOCHONK,
};

class Scheduler {
public:
    EngineConfig cfg;
    EngineMetrics metrics;
    Qwen35Model target;
    DFlash2Model draft;
    Inkling2Model inkling2;
    Inkling2MTPModel inkling2_mtp;
    Qwen4Model qwen4;
    Qwen4MTPModel qwen4_mtp;
    MuseGlimmerModel muse_glimmer;
    MuseGlimmerVisionModel muse_vision;
    NemoChonkModel nemochonk;
    Qwen4VisionModel qwen4_vision;

    void init(const EngineConfig& config);
    void start();
    void stop();

    ModelFamily model_family() const { return model_family_; }
    bool is_inkling2() const { return model_family_ == ModelFamily::INKLING2_LOOP; }
    bool is_qwen4() const { return model_family_ == ModelFamily::QWEN4_MOE; }
    bool is_muse_glimmer() const { return model_family_ == ModelFamily::MUSE_GLIMMER; }
    bool is_nemochonk() const { return model_family_ == ModelFamily::NEMOCHONK; }
    bool vision_enabled() const {
        return (is_qwen4() && qwen4_vision.loaded()) ||
               (is_muse_glimmer() && muse_vision.loaded());
    }
    const char* model_family_name() const {
        if (is_nemochonk()) return "nemochonk";
        if (is_muse_glimmer()) return "muse_glimmer";
        if (is_qwen4()) return "qwen4_moe";
        if (is_inkling2()) return "inkling2_loop";
        return "qwen3_5";
    }
    int active_vocab_size() const {
        if (is_nemochonk()) return NemoChonkConfig::VOCAB_SIZE;
        if (is_muse_glimmer()) return muse_glimmer.weights.cfg.vocab_size;
        if (is_qwen4()) return Qwen4Config::VOCAB_SIZE;
        if (is_inkling2()) return Inkling2Config::UNPADDED_VOCAB_SIZE;
        return Qwen35Config::VOCAB_SIZE;
    }
    int active_num_kv_blocks() const {
        if (is_nemochonk()) return nemochonk.pools.num_kv_blocks;
        if (is_muse_glimmer()) return muse_glimmer.pools.num_kv_blocks;
        if (is_qwen4()) return qwen4.pools.num_kv_blocks;
        if (is_inkling2()) return inkling2.pools.num_kv_blocks;
        return target.pools.num_kv_blocks;
    }
    int active_kv_block_size() const { return 16; }
    size_t active_target_weight_bytes() const {
        if (is_nemochonk()) return nemochonk.weights.arena.used();
        if (is_muse_glimmer()) return muse_glimmer.weights.vram_bytes();
        if (is_qwen4()) return qwen4.weights.vram_bytes();
        if (is_inkling2()) return inkling2.weights.arena.used();
        return target.weights.arena.used();
    }
    size_t active_draft_weight_bytes() const {
        if (is_nemochonk()) return enable_nemochonk_mtp_ ? nemochonk.mtp_weights.arena.used() : 0;
        if (is_muse_glimmer()) return enable_muse_dflash_ ? draft.total_weight_bytes() : 0;
        if (is_qwen4()) {
            return enable_qwen4_dflash_
                ? draft.total_weight_bytes()
                : (enable_qwen4_mtp_ ? (qwen4_mtp.weights.arena.used() + qwen4_mtp.draft_lm_arena.used()) : 0);
        }
        if (is_inkling2()) return enable_inkling2_mtp_ ? inkling2_mtp.weights.arena.used() : 0;
        return cfg.enable_dflash ? draft.weights.arena.used() : 0;
    }
    size_t active_vision_weight_bytes() const {
        if (is_muse_glimmer()) return muse_vision.vram_bytes();
        if (is_qwen4()) return qwen4_vision.vram_bytes();
        return 0;
    }
    size_t active_host_ple_bytes() const {
        if (!is_qwen4() || qwen4.weights.ple.on_gpu || qwen4.weights.ple.ngram_total_rows <= 0) return 0;
        const size_t rows = static_cast<size_t>(qwen4.weights.ple.ngram_total_rows);
        if (qwen4.weights.ple.d_ngram_table_bf16 != nullptr) {
            return rows * Qwen4Config::PLE_HEAD_DIM * sizeof(uint16_t);
        }
        if (qwen4.weights.ple.ngram_int8row.valid()) {
            return rows * (Qwen4Config::PLE_HEAD_DIM + sizeof(uint16_t));
        }
        if (qwen4.weights.ple.ngram_packedrow.valid()) {
            return rows * (static_cast<size_t>(qwen4.weights.ple.ngram_packedrow.row_words) * 4ULL + sizeof(uint16_t));
        }
        if (qwen4.weights.ple.d_ngram_table != nullptr) {
            return rows * Qwen4Config::PLE_HEAD_DIM;
        }
        return 0;
    }
    size_t active_weight_bytes() const {
        return active_target_weight_bytes() + active_draft_weight_bytes() + active_vision_weight_bytes();
    }
    size_t active_kv_cache_bytes() const {
        if (is_nemochonk()) {
            return nemochonk.pools.kv_arena.used() + nemochonk.pools.state_arena.used();
        }
        if (is_muse_glimmer()) {
            return muse_glimmer.pools.kv_arena.used() + muse_glimmer.pools.state_arena.used() +
                   (enable_muse_dflash_ ? draft.total_kv_bytes() : 0);
        }
        if (is_qwen4()) {
            size_t spec_kv = enable_qwen4_dflash_
                ? draft.total_kv_bytes()
                : (enable_qwen4_mtp_ ? (qwen4_mtp.pools.kv_arena.used() + qwen4_mtp.pools.state_arena.used()) : 0);
            return qwen4.pools.kv_arena.used() + qwen4.pools.state_arena.used() + spec_kv;
        }
        if (is_inkling2()) {
            return inkling2.pools.kv_arena.used() + inkling2.pools.state_arena.used() +
                   (enable_inkling2_mtp_ ? inkling2_mtp.pools.arena.used() : 0);
        }
        return target.pools.kv_arena.used();
    }
    std::string weight_backend_id() const {
        if (is_nemochonk()) return "nemochonk_mxfp4_mxfp8";
        if (is_muse_glimmer()) return muse_glimmer.weights.nvfp4_packed ? "muse_glimmer_nvfp4" : "muse_glimmer_bf16";
        if (is_qwen4()) {
            if (qwen4.weights.is_fitq) {
                return qwen4.weights.ple.on_gpu ? "qwen4_fitq2_ple_gpu" : "qwen4_fitq2_ple_cpu";
            }
            return qwen4.weights.ple.on_gpu ? "qwen4_nvfp4_ple_gpu" : "qwen4_nvfp4_ple_cpu";
        }
        if (is_inkling2()) return "inkling2_nvfp4_mxfp8";
        return target.weights.backend ? target.weights.backend->id() : "unknown";
    }
    std::string weight_quant_desc() const {
        if (is_nemochonk()) {
            return "Mistral 5 Nano (NemoChonk-95B) MXFP4 512E Latent MoE + MXFP8/BF16 GDP/DSA";
        }
        if (is_muse_glimmer()) {
            return muse_glimmer.weights.nvfp4_packed
                ? "Muse-Glimmer-1.5-30B NVFP4 Packed (39 SWA-2048 + 13 Global NoPE, BF16 KV)"
                : "Muse-Glimmer-1.5-30B BF16 Dense (39 SWA-2048 + 13 Global NoPE, BF16 KV)";
        }
        if (is_qwen4()) {
            if (qwen4.weights.is_fitq) {
                return qwen4.weights.ple.on_gpu
                    ? "Qwen4-35B-A3B FITQ 2.0 (Mixed-Code INT8 TC + Block-128 A8 + PLE GPU VRAM)"
                    : "Qwen4-35B-A3B FITQ 2.0 (Mixed-Code INT8 TC + Block-128 A8 + PLE Pinned Host)";
            }
            return qwen4.weights.ple.on_gpu
                ? "Qwen4-35B-A3B NVFP4 MoE + BF16 GDN/QSA/HC + FP8 PLE (GPU VRAM)"
                : "Qwen4-35B-A3B NVFP4 MoE + BF16 GDN/QSA/HC + FP8 PLE (Pinned Host Zero-Copy)";
        }
        if (is_inkling2()) return "Inkling-2-Mini NVFP4 (L0-19) + MXFP8 (L20-23) + BF16 Attn/Loop";
        return target.weights.backend ? target.weights.backend->description() : "unknown";
    }
    std::string spec_algorithm_name() const {
        if (is_nemochonk()) return enable_nemochonk_mtp_ ? "NEMOCHONK_MTP" : "NONE";
        if (is_muse_glimmer()) return enable_muse_dflash_ ? "DFLASH" : "NONE";
        if (is_qwen4()) {
            if (enable_qwen4_dflash_) return "DFLASH";
            return enable_qwen4_mtp_ ? "QWEN4_MTP" : "NONE";
        }
        if (is_inkling2()) return enable_inkling2_mtp_ ? "DSPARK" : "NONE";
        return cfg.enable_dflash ? "DFLASH" : "NONE";
    }
    const std::vector<GpuDeviceInfo>& detected_gpus() const { return detected_gpus_; }
    GpuTelemetrySample gpu_telemetry() const { return nvml_.sample(); }
    std::vector<CompletedRequestTelemetry> recent_requests_snapshot() const {
        std::lock_guard<std::mutex> lk(recent_req_mu_);
        return std::vector<CompletedRequestTelemetry>(recent_requests_.begin(), recent_requests_.end());
    }
    bool telemetry_db_enabled() const { return telemetry_db_.is_open(); }
    std::string telemetry_usage_json() const { return telemetry_db_.snapshot_json(); }

    // Submit a new request (optional multimodal vision fields for Qwen4)
    std::shared_ptr<Request> submit(
        std::vector<int32_t> prompt_ids,
        const SamplingParams& sp,
        int sys_prefix_len = 0,
        std::vector<ProcessedImage> images = {},
        std::vector<int32_t> mrope_pos = {},
        std::vector<int32_t> vision_token_positions = {},
        int32_t mrope_delta = 0);

private:
    ModelFamily model_family_ = ModelFamily::QWEN35;
    std::vector<GpuDeviceInfo> detected_gpus_;
    NvmlMonitor nvml_;
    mutable std::mutex recent_req_mu_;
    std::deque<CompletedRequestTelemetry> recent_requests_;
    bool inkling2_has_mtp_ = false;
    bool enable_inkling2_mtp_ = false;
    bool qwen4_has_mtp_ = false;
    bool enable_qwen4_mtp_ = false;
    bool enable_qwen4_dflash_ = false;
    bool enable_muse_dflash_ = false;
    bool nemochonk_has_mtp_ = false;
    bool enable_nemochonk_mtp_ = false;

    cudaStream_t active_stream() const {
        if (is_nemochonk()) return nemochonk.ctx.stream;
        if (is_muse_glimmer()) return muse_glimmer.ctx.stream;
        if (is_qwen4()) return qwen4.ctx.stream;
        if (is_inkling2()) return inkling2.ctx.stream;
        return target.ctx.stream;
    }
    __nv_bfloat16* active_logits_buf() const {
        if (is_nemochonk()) return nemochonk.ws.logits;
        if (is_muse_glimmer()) return muse_glimmer.ws.logits;
        if (is_qwen4()) return qwen4.ws.logits;
        if (is_inkling2()) return inkling2.ws.logits;
        return target.ws.logits;
    }
    bool is_eos_token(int32_t tok) const {
        if (is_nemochonk()) return tok == NemoChonkConfig::EOS_TOKEN;
        if (is_muse_glimmer()) {
            return tok == muse_glimmer.weights.cfg.eos_token_0 ||
                   tok == muse_glimmer.weights.cfg.eos_token_1;
        }
        if (is_qwen4()) return tok == Qwen4Config::EOS_TOKEN_0 || tok == Qwen4Config::EOS_TOKEN_1;
        if (is_inkling2()) return tok == Inkling2Config::EOS_TOKEN_ID || tok == 200000;
        return tok == Qwen35Config::EOS_TOKEN_0 || tok == Qwen35Config::EOS_TOKEN_1;
    }
    void active_reset_state_slot(int slot, cudaStream_t st) {
        if (is_nemochonk()) {
            nemochonk.reset_state_slot(slot, st);
        } else if (is_muse_glimmer()) {
            muse_glimmer.reset_state_slot(slot, st);
        } else if (is_qwen4()) {
            qwen4.reset_state_slot(slot, st);
            if (enable_qwen4_mtp_) qwen4_mtp.reset_state_slot(slot, st);
        } else if (is_inkling2()) {
            inkling2.reset_state_slot(slot, st);
        } else {
            target.reset_state_slot(slot, st);
        }
    }
    void active_copy_state_slot(int dst, int src, cudaStream_t st) {
        if (is_nemochonk()) {
            nemochonk.copy_state_slot(dst, src, st);
        } else if (is_muse_glimmer()) {
            muse_glimmer.copy_state_slot(dst, src, st);
            if (enable_muse_dflash_) draft.copy_kv_slot(dst, src, st);
        } else if (is_qwen4()) {
            qwen4.copy_state_slot(dst, src, st);
            if (enable_qwen4_dflash_) draft.copy_kv_slot(dst, src, st);
            else if (enable_qwen4_mtp_) qwen4_mtp.copy_state_slot(dst, src, st);
        } else if (is_inkling2()) {
            inkling2.copy_state_slot(dst, src, st);
            if (enable_inkling2_mtp_) inkling2_mtp.copy_state_slot(dst, src, st);
        } else {
            target.copy_gdn_state_slot(dst, src, st);
            if (cfg.enable_dflash) draft.copy_kv_slot(dst, src, st);
        }
    }
    void active_copy_kv_block(int dst, int src, cudaStream_t st) {
        if (is_nemochonk()) {
            nemochonk.copy_kv_block(dst, src, st);
        } else if (is_muse_glimmer()) {
            muse_glimmer.copy_kv_block(dst, src, st);
        } else if (is_qwen4()) {
            qwen4.copy_kv_block(dst, src, st);
            if (enable_qwen4_mtp_) qwen4_mtp.copy_kv_block(dst, src, st);
        } else if (is_inkling2()) {
            inkling2.copy_kv_block(dst, src, st);
            if (enable_inkling2_mtp_) inkling2_mtp.copy_kv_block(dst, src, st);
        } else {
            target.copy_kv_block(dst, src, st);
        }
    }
    std::thread worker_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> next_req_id_{1};
    TelemetryDb telemetry_db_;

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<Request>> waiting_;

    std::vector<std::shared_ptr<Request>> running_;
    std::vector<int32_t> free_kv_blocks_;
    std::vector<int32_t> kv_block_refcnt_;
    std::vector<int32_t> free_state_slots_;

    // Hybrid Radix Prefix Cache (shared refcounted FP8 KV blocks + GDN/DFlash2 state slots + exact-hit logits)
    std::vector<PrefixCheckpoint> checkpoints_;
    std::vector<int32_t> free_logits_slots_;
    __nv_bfloat16* d_cached_logits_ = nullptr; // [prefix_cache_slots, VOCAB_SIZE] BF16
    uint64_t cache_clock_ = 0;
    uint64_t next_ckpt_id_ = 1;

    // Static device metadata buffers for prefill & CUDA-graphed batched decode/verify
    static constexpr int MAX_BS = 16;
    int max_blocks_per_seq_ = 0;

    int32_t* d_tok_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* d_mrope_pos_ = nullptr;
    int32_t* d_vis_idx_ = nullptr;
    int32_t* d_slots_ = nullptr;
    int32_t* d_bt_ = nullptr;
    int32_t* d_cu_ = nullptr;
    int32_t* d_kvlen_ = nullptr;
    int32_t* d_sslots_ = nullptr;
    int32_t* d_last_idx_ = nullptr;
    int32_t* d_anchor_ = nullptr;
    int32_t* d_prefix_len_ = nullptr;
    int32_t* d_draft_ids_ = nullptr;
    int32_t* d_draft_pos_ = nullptr;
    int32_t* d_candidates_ = nullptr;
    int32_t* d_top1_ = nullptr;
    int32_t* d_accept_ = nullptr;
    int32_t* d_commit_ = nullptr;
    int32_t* d_bonus_ = nullptr;
    int32_t* d_out_toks_ = nullptr;
    int32_t* d_eff_vlen_ = nullptr;
    int32_t* d_ctx_slots_ = nullptr;
    float* d_temps_ = nullptr;
    int32_t* d_topks_ = nullptr;
    float* d_topps_ = nullptr;
    uint64_t* d_seeds_ = nullptr;
    uint8_t* d_greedy_mask_ = nullptr;
    float* d_uniforms_ = nullptr;

    // Pinned host staging buffers for zero-overhead step I/O
    int32_t* h_bt_ = nullptr;
    int32_t* h_slots_ = nullptr;
    int32_t* h_meta_ = nullptr;
    int32_t* h_out_ = nullptr;
    int32_t* h_eff_vlen_ = nullptr;

    // Per-batch-size CUDA graphs (key = B for greedy spec or non-spec decode)
    struct GraphEntry {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };
    std::unordered_map<int, GraphEntry> greedy_spec_graphs_;
    std::unordered_map<int, GraphEntry> sampling_spec_graphs_;
    std::unordered_map<int, GraphEntry> propose_spec_graphs_;
    std::unordered_map<int, GraphEntry> verify_spec_graphs_;
    std::unordered_map<int, GraphEntry> nospec_graphs_;

    // Windowed decode telemetry accumulators (reset every decode_log_interval steps)
    int decode_log_steps_ = 0;
    int64_t win_decode_tokens_ = 0;
    int64_t win_spec_steps_ = 0;
    int64_t win_spec_committed_ = 0;
    int64_t win_spec_correct_ = 0;
    int64_t win_spec_proposed_ = 0;
    double win_decode_sec_ = 0.0;

    void loop();
    void admit_waiting();
    void cleanup_cancelled();
    void finish_request(const std::shared_ptr<Request>& req, const std::string& reason);
    void release_request(const std::shared_ptr<Request>& req);

    // Ref-counted KV block & hybrid prefix cache management
    int32_t alloc_kv_block(uint64_t exclude_ckpt_id = 0);
    void incref_kv_block(int32_t blk);
    void decref_kv_block(int32_t blk);
    bool ensure_kv_blocks(const std::shared_ptr<Request>& req, int needed_tokens, uint64_t exclude_ckpt_id = 0);
    void trim_unused_kv_blocks(const std::shared_ptr<Request>& req, int actual_tokens);

    bool evict_one_checkpoint(uint64_t exclude_id = 0);
    PrefixCheckpoint* match_prefix(const std::vector<int32_t>& prompt_ids);
    bool has_exact_checkpoint(const int32_t* toks, int L);
    void save_prefix_checkpoint(const std::shared_ptr<Request>& req, int L, bool save_logits, bool transfer_slot_on_finish);
    void complete_exact_cache_hit(const std::shared_ptr<Request>& req, int logits_slot);

    void step_prefill_one(const std::shared_ptr<Request>& req, bool has_active_decode);
    void step_decode_batch(const std::vector<std::shared_ptr<Request>>& batch);
};

} // namespace amperegen
