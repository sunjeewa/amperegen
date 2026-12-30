#pragma once
// Async, non-blocking SQLite WAL numeric telemetry store for amperegen.
// Stores strictly numeric request metrics + model/quant/GPU identifiers (zero prompt/response text).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct sqlite3;

namespace amperegen {

struct TelemetryRecord {
    int64_t ts_unix = 0;           // UTC epoch seconds (0 = auto-filled at record() time)
    std::string model;             // served model name
    std::string model_family;      // qwen4_moe / muse_glimmer / nemochonk / etc.
    std::string quant;             // weight quant label
    std::string spec_algo;         // DFLASH / MTP / NONE
    std::string gpu_name;          // NVIDIA GPU display name
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t gen_tokens = 0;
    double ttft_ms = 0.0;
    double decode_s = 0.0;
    double pp_tps = 0.0;
    double tg_tps = 0.0;
    double accept_len = 1.0;
    double power_w = -1.0;         // NVML instantaneous watts (<0 if unavailable)
    int temp_c = -1;               // NVML GPU temp C (<0 if unavailable)
    double energy_wh = 0.0;        // Estimated request energy in Watt-hours
    std::string finish_reason;     // stop / length / cancelled / error
};

struct TelemetryWindowStats {
    int64_t requests = 0;
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t gen_tokens = 0;
    int64_t total_tokens = 0;
    double cache_hit_ratio = 0.0;
    double avg_tg_tps = 0.0;
    double peak_tg_tps = 0.0;
    double avg_pp_tps = 0.0;
    double peak_pp_tps = 0.0;
    double avg_ttft_ms = 0.0;
    double avg_accept_len = 0.0;
    double energy_wh = 0.0;
    double tok_per_wh = 0.0;
};

struct TelemetryDailyBucket {
    std::string date;              // YYYY-MM-DD (local time)
    int64_t requests = 0;
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t gen_tokens = 0;
    double avg_tg_tps = 0.0;
    double energy_wh = 0.0;
};

struct TelemetryModelStats {
    std::string model;
    int64_t requests = 0;
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t gen_tokens = 0;
    double avg_tg_tps = 0.0;
    double peak_tg_tps = 0.0;
    double avg_accept_len = 0.0;
};

struct TelemetryUsageSnapshot {
    bool enabled = false;
    std::string db_path;
    int64_t db_size_bytes = 0;
    int64_t dropped_events = 0;
    int64_t first_ts_unix = 0;
    int64_t last_ts_unix = 0;
    TelemetryWindowStats today;
    TelemetryWindowStats d7;
    TelemetryWindowStats d30;
    TelemetryWindowStats all;
    std::vector<TelemetryDailyBucket> daily_30d;
    std::vector<TelemetryModelStats> by_model;
};

// Returns platform default telemetry DB path:
//   Windows: %LOCALAPPDATA%\amperegen\telemetry.db
//   POSIX:   $XDG_DATA_HOME/amperegen/telemetry.db or ~/.local/share/amperegen/telemetry.db
std::string default_telemetry_db_path();

class TelemetryDb {
public:
    TelemetryDb() = default;
    ~TelemetryDb();

    TelemetryDb(const TelemetryDb&) = delete;
    TelemetryDb& operator=(const TelemetryDb&) = delete;

    // Opens (or creates) SQLite WAL database and starts the async writer thread.
    // Returns false and populates err_out on failure without throwing.
    bool open(const std::string& db_path, std::string* err_out = nullptr);

    // Non-blocking enqueue from scheduler/worker threads (~200ns, bounded ring buffer).
    // Never performs disk I/O on the caller thread.
    void record(TelemetryRecord rec);

    // Blocks until all currently queued records are committed and the cached snapshot is refreshed.
    void flush();

    // Flushes pending records, stops the background writer thread, and closes SQLite cleanly.
    void close();

    bool is_open() const { return enabled_.load(std::memory_order_acquire); }
    int64_t dropped_events() const { return dropped_.load(std::memory_order_relaxed); }

    // Lock-light read of the precomputed in-memory usage snapshot (never contends on SQLite writes).
    TelemetryUsageSnapshot snapshot() const;

    // Serializes the current cached snapshot to JSON for GET /api/usage.
    std::string snapshot_json() const;

private:
    static constexpr size_t kMaxQueueSize = 4096;
    static constexpr size_t kBatchWakeThreshold = 32;
    static constexpr int kFlushIntervalMs = 1500;

    sqlite3* db_ = nullptr;
    std::string db_path_;
    std::atomic<bool> enabled_{false};
    std::atomic<bool> stop_flag_{false};
    std::atomic<int64_t> dropped_{0};

    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable flush_cv_;
    std::deque<TelemetryRecord> queue_;
    uint64_t enqueued_seq_ = 0;
    uint64_t flushed_seq_ = 0;
    bool flush_requested_ = false;

    mutable std::mutex snap_mu_;
    TelemetryUsageSnapshot cached_snap_;

    std::thread writer_thread_;

    void writer_loop();
    bool init_schema(std::string* err_out);
    void commit_batch(const std::vector<TelemetryRecord>& batch);
    void refresh_snapshot_locked_db();
};

} // namespace amperegen
