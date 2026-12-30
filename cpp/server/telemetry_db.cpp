#include "server/telemetry_db.hpp"
#include "server/json_lite.hpp"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>

namespace amperegen {

namespace {

inline void to_local_tm(std::time_t t, std::tm& out) {
#ifdef _WIN32
    localtime_s(&out, &t);
#else
    localtime_r(&t, &out);
#endif
}

int64_t now_unix_sec() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

int64_t local_midnight_unix(int64_t ref_unix, int day_offset = 0) {
    std::time_t t = static_cast<std::time_t>(ref_unix);
    std::tm tm_val {};
    to_local_tm(t, tm_val);
    tm_val.tm_hour = 0;
    tm_val.tm_min = 0;
    tm_val.tm_sec = 0;
    tm_val.tm_mday += day_offset;
    tm_val.tm_isdst = -1;
    std::time_t m = std::mktime(&tm_val);
    return static_cast<int64_t>(m);
}

std::string format_local_date(int64_t unix_ts) {
    std::time_t t = static_cast<std::time_t>(unix_ts);
    std::tm tm_val {};
    to_local_tm(t, tm_val);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday);
    return std::string(buf);
}

void finalize_window_derived(TelemetryWindowStats& w) {
    w.total_tokens = w.prompt_tokens + w.gen_tokens;
    w.cache_hit_ratio = (w.prompt_tokens > 0)
                            ? static_cast<double>(w.cached_tokens) / static_cast<double>(w.prompt_tokens)
                            : 0.0;
    w.tok_per_wh = (w.energy_wh > 1e-6) ? static_cast<double>(w.gen_tokens) / w.energy_wh : 0.0;
}

TelemetryWindowStats query_window(sqlite3* db, int64_t since_unix) {
    TelemetryWindowStats w;
    static const char* kSql =
        "SELECT "
        "  COUNT(*), "
        "  COALESCE(SUM(prompt_tokens), 0), "
        "  COALESCE(SUM(cached_tokens), 0), "
        "  COALESCE(SUM(gen_tokens), 0), "
        "  CASE WHEN COALESCE(SUM(CASE WHEN tg_tps > 0 THEN gen_tokens ELSE 0 END), 0) > 0 "
        "       THEN SUM(CASE WHEN tg_tps > 0 THEN tg_tps * gen_tokens ELSE 0.0 END) "
        "            / SUM(CASE WHEN tg_tps > 0 THEN gen_tokens ELSE 0 END) "
        "       ELSE 0.0 END, "
        "  COALESCE(MAX(tg_tps), 0.0), "
        "  CASE WHEN COALESCE(SUM(CASE WHEN pp_tps > 0 THEN (prompt_tokens - cached_tokens) ELSE 0 END), 0) > 0 "
        "       THEN SUM(CASE WHEN pp_tps > 0 THEN pp_tps * (prompt_tokens - cached_tokens) ELSE 0.0 END) "
        "            / SUM(CASE WHEN pp_tps > 0 THEN (prompt_tokens - cached_tokens) ELSE 0 END) "
        "       ELSE 0.0 END, "
        "  COALESCE(MAX(pp_tps), 0.0), "
        "  COALESCE(AVG(CASE WHEN ttft_ms > 0 THEN ttft_ms END), 0.0), "
        "  COALESCE(AVG(CASE WHEN accept_len > 0 THEN accept_len END), 0.0), "
        "  COALESCE(SUM(energy_wh), 0.0) "
        "FROM requests WHERE ts_unix >= ?1;";

    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, kSql, -1, &stmt, nullptr) != SQLITE_OK) return w;
    sqlite3_bind_int64(stmt, 1, since_unix);
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        w.requests       = sqlite3_column_int64(stmt, 0);
        w.prompt_tokens  = sqlite3_column_int64(stmt, 1);
        w.cached_tokens  = sqlite3_column_int64(stmt, 2);
        w.gen_tokens     = sqlite3_column_int64(stmt, 3);
        w.avg_tg_tps     = sqlite3_column_double(stmt, 4);
        w.peak_tg_tps    = sqlite3_column_double(stmt, 5);
        w.avg_pp_tps     = sqlite3_column_double(stmt, 6);
        w.peak_pp_tps    = sqlite3_column_double(stmt, 7);
        w.avg_ttft_ms    = sqlite3_column_double(stmt, 8);
        w.avg_accept_len = sqlite3_column_double(stmt, 9);
        w.energy_wh      = sqlite3_column_double(stmt, 10);
    }
    sqlite3_finalize(stmt);
    finalize_window_derived(w);
    return w;
}

Json window_to_json(const TelemetryWindowStats& w) {
    Json o;
    o["requests"]            = w.requests;
    o["prompt_tokens"]       = w.prompt_tokens;
    o["cached_tokens"]       = w.cached_tokens;
    o["gen_tokens"]          = w.gen_tokens;
    o["total_tokens"]        = w.total_tokens;
    o["cache_hit_ratio"]     = w.cache_hit_ratio;
    o["avg_tg_tps"]          = w.avg_tg_tps;
    o["peak_tg_tps"]         = w.peak_tg_tps;
    o["avg_pp_tps"]          = w.avg_pp_tps;
    o["peak_pp_tps"]         = w.peak_pp_tps;
    o["avg_ttft_ms"]         = w.avg_ttft_ms;
    o["avg_accept_len"]      = w.avg_accept_len;
    o["energy_wh"]           = w.energy_wh;
    o["tok_per_wh"]          = w.tok_per_wh;
    return o;
}

} // namespace

std::string default_telemetry_db_path() {
#ifdef _WIN32
    const char* local_app = std::getenv("LOCALAPPDATA");
    if (local_app && local_app[0] != '\0') {
        return (std::filesystem::path(local_app) / "amperegen" / "telemetry.db").string();
    }
    const char* home = std::getenv("USERPROFILE");
    if (home && home[0] != '\0') {
        return (std::filesystem::path(home) / ".amperegen" / "telemetry.db").string();
    }
    return "amperegen_telemetry.db";
#else
    const char* xdg = std::getenv("XDG_DATA_HOME");
    if (xdg && xdg[0] != '\0') {
        return (std::filesystem::path(xdg) / "amperegen" / "telemetry.db").string();
    }
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return (std::filesystem::path(home) / ".local" / "share" / "amperegen" / "telemetry.db").string();
    }
    return "/tmp/amperegen_telemetry.db";
#endif
}

TelemetryDb::~TelemetryDb() {
    close();
}

bool TelemetryDb::open(const std::string& db_path, std::string* err_out) {
    close();
    if (db_path.empty()) {
        if (err_out) *err_out = "Empty telemetry DB path";
        return false;
    }

    // Create parent directories unless using :memory:
    if (db_path != ":memory:") {
        std::error_code ec;
        std::filesystem::path p(db_path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path(), ec);
            if (ec) {
                if (err_out) *err_out = "Failed to create directory " + p.parent_path().string() + ": " + ec.message();
                return false;
            }
        }
    }

    sqlite3* raw = nullptr;
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
    int rc = sqlite3_open_v2(db_path.c_str(), &raw, flags, nullptr);
    if (rc != SQLITE_OK) {
        if (err_out) *err_out = raw ? sqlite3_errmsg(raw) : "sqlite3_open_v2 failed";
        if (raw) sqlite3_close(raw);
        return false;
    }
    db_ = raw;
    db_path_ = db_path;

    if (!init_schema(err_out)) {
        sqlite3_close(db_);
        db_ = nullptr;
        db_path_.clear();
        return false;
    }

    stop_flag_.store(false, std::memory_order_release);
    dropped_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.clear();
        enqueued_seq_ = 0;
        flushed_seq_ = 0;
    }

    // Initial snapshot load before accepting traffic
    refresh_snapshot_locked_db();
    enabled_.store(true, std::memory_order_release);
    writer_thread_ = std::thread(&TelemetryDb::writer_loop, this);
    return true;
}

bool TelemetryDb::init_schema(std::string* err_out) {
    static const char* kInitSql =
        "PRAGMA journal_mode=WAL;"
        "PRAGMA synchronous=NORMAL;"
        "PRAGMA temp_store=MEMORY;"
        "PRAGMA busy_timeout=2000;"
        "CREATE TABLE IF NOT EXISTS requests ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  ts_unix INTEGER NOT NULL,"
        "  model TEXT NOT NULL,"
        "  model_family TEXT NOT NULL,"
        "  quant TEXT NOT NULL,"
        "  spec_algo TEXT NOT NULL,"
        "  gpu_name TEXT NOT NULL,"
        "  prompt_tokens INTEGER NOT NULL,"
        "  cached_tokens INTEGER NOT NULL,"
        "  gen_tokens INTEGER NOT NULL,"
        "  ttft_ms REAL NOT NULL,"
        "  decode_s REAL NOT NULL,"
        "  pp_tps REAL NOT NULL,"
        "  tg_tps REAL NOT NULL,"
        "  accept_len REAL NOT NULL,"
        "  power_w REAL NOT NULL,"
        "  temp_c INTEGER NOT NULL,"
        "  energy_wh REAL NOT NULL,"
        "  finish_reason TEXT NOT NULL"
        ");"
        "CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts_unix);"
        "CREATE INDEX IF NOT EXISTS idx_requests_model ON requests(model);";

    char* errmsg = nullptr;
    int rc = sqlite3_exec(db_, kInitSql, nullptr, nullptr, &errmsg);
    if (rc != SQLITE_OK) {
        if (err_out) *err_out = errmsg ? errmsg : "sqlite3_exec schema init failed";
        if (errmsg) sqlite3_free(errmsg);
        return false;
    }
    return true;
}

void TelemetryDb::record(TelemetryRecord rec) {
    if (!enabled_.load(std::memory_order_acquire)) return;
    if (rec.ts_unix <= 0) rec.ts_unix = now_unix_sec();
    if (rec.energy_wh <= 0.0 && rec.power_w > 0.0) {
        double dur_s = std::max(0.0, rec.ttft_ms / 1000.0) + std::max(0.0, rec.decode_s);
        rec.energy_wh = rec.power_w * dur_s / 3600.0;
    }

    bool should_notify = false;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (queue_.size() >= kMaxQueueSize) {
            queue_.pop_front();
            dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        queue_.push_back(std::move(rec));
        ++enqueued_seq_;
        should_notify = (queue_.size() >= kBatchWakeThreshold);
    }
    if (should_notify) {
        q_cv_.notify_one();
    }
}

void TelemetryDb::flush() {
    if (!enabled_.load(std::memory_order_acquire)) return;
    uint64_t target_seq = 0;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        target_seq = enqueued_seq_;
        if (flushed_seq_ >= target_seq) return;
        flush_requested_ = true;
    }
    q_cv_.notify_one();
    std::unique_lock<std::mutex> lk(q_mu_);
    flush_cv_.wait(lk, [&] { return flushed_seq_ >= target_seq || stop_flag_.load(); });
}

void TelemetryDb::close() {
    if (writer_thread_.joinable()) {
        stop_flag_.store(true, std::memory_order_release);
        q_cv_.notify_all();
        writer_thread_.join();
    }
    enabled_.store(false, std::memory_order_release);
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(snap_mu_);
        cached_snap_.enabled = false;
    }
}

void TelemetryDb::writer_loop() {
    std::vector<TelemetryRecord> batch;
    batch.reserve(64);

    while (true) {
        uint64_t batch_end_seq = 0;
        bool stopping = false;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait_for(lk, std::chrono::milliseconds(kFlushIntervalMs), [&] {
                return stop_flag_.load(std::memory_order_acquire) ||
                       flush_requested_ ||
                       queue_.size() >= kBatchWakeThreshold;
            });
            stopping = stop_flag_.load(std::memory_order_acquire);
            flush_requested_ = false;
            if (!queue_.empty()) {
                while (!queue_.empty()) {
                    batch.push_back(std::move(queue_.front()));
                    queue_.pop_front();
                }
            }
            batch_end_seq = enqueued_seq_;
        }

        if (!batch.empty()) {
            commit_batch(batch);
            batch.clear();
            refresh_snapshot_locked_db();
        }

        {
            std::lock_guard<std::mutex> lk(q_mu_);
            flushed_seq_ = batch_end_seq;
        }
        flush_cv_.notify_all();

        if (stopping) {
            // Drain any stragglers that raced with stop_flag_
            std::lock_guard<std::mutex> lk(q_mu_);
            if (queue_.empty()) break;
        }
    }
}

void TelemetryDb::commit_batch(const std::vector<TelemetryRecord>& batch) {
    if (!db_ || batch.empty()) return;
    static const char* kInsertSql =
        "INSERT INTO requests ("
        "  ts_unix, model, model_family, quant, spec_algo, gpu_name,"
        "  prompt_tokens, cached_tokens, gen_tokens,"
        "  ttft_ms, decode_s, pp_tps, tg_tps, accept_len,"
        "  power_w, temp_c, energy_wh, finish_reason"
        ") VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18);";

    if (sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return;
    }

    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, kInsertSql, -1, &stmt, nullptr) != SQLITE_OK) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return;
    }

    for (const auto& r : batch) {
        sqlite3_reset(stmt);
        sqlite3_clear_bindings(stmt);
        sqlite3_bind_int64(stmt, 1, r.ts_unix);
        sqlite3_bind_text(stmt, 2, r.model.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, r.model_family.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 4, r.quant.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 5, r.spec_algo.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 6, r.gpu_name.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(stmt, 7, r.prompt_tokens);
        sqlite3_bind_int64(stmt, 8, r.cached_tokens);
        sqlite3_bind_int64(stmt, 9, r.gen_tokens);
        sqlite3_bind_double(stmt, 10, r.ttft_ms);
        sqlite3_bind_double(stmt, 11, r.decode_s);
        sqlite3_bind_double(stmt, 12, r.pp_tps);
        sqlite3_bind_double(stmt, 13, r.tg_tps);
        sqlite3_bind_double(stmt, 14, r.accept_len);
        sqlite3_bind_double(stmt, 15, r.power_w);
        sqlite3_bind_int(stmt, 16, r.temp_c);
        sqlite3_bind_double(stmt, 17, r.energy_wh);
        sqlite3_bind_text(stmt, 18, r.finish_reason.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(stmt);
    }

    sqlite3_finalize(stmt);
    sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr);
}

void TelemetryDb::refresh_snapshot_locked_db() {
    if (!db_) return;
    TelemetryUsageSnapshot snap;
    snap.enabled = true;
    snap.db_path = db_path_;
    snap.dropped_events = dropped_.load(std::memory_order_relaxed);

    if (db_path_ != ":memory:") {
        std::error_code ec;
        auto sz = std::filesystem::file_size(db_path_, ec);
        if (!ec) snap.db_size_bytes = static_cast<int64_t>(sz);
    }

    const int64_t now = now_unix_sec();
    const int64_t start_today = local_midnight_unix(now, 0);
    const int64_t start_7d    = local_midnight_unix(now, -6);
    const int64_t start_30d   = local_midnight_unix(now, -29);

    // First / last timestamps
    {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, "SELECT COALESCE(MIN(ts_unix),0), COALESCE(MAX(ts_unix),0) FROM requests;",
                               -1, &stmt, nullptr) == SQLITE_OK) {
            if (sqlite3_step(stmt) == SQLITE_ROW) {
                snap.first_ts_unix = sqlite3_column_int64(stmt, 0);
                snap.last_ts_unix  = sqlite3_column_int64(stmt, 1);
            }
            sqlite3_finalize(stmt);
        }
    }

    snap.today = query_window(db_, start_today);
    snap.d7    = query_window(db_, start_7d);
    snap.d30   = query_window(db_, start_30d);
    snap.all   = query_window(db_, 0);

    // 30-day daily buckets (indexed by local YYYY-MM-DD so gaps render as 0 bars)
    std::vector<TelemetryDailyBucket> daily;
    daily.reserve(30);
    std::map<std::string, size_t> date_idx;
    for (int d = -29; d <= 0; ++d) {
        int64_t day_ts = local_midnight_unix(now, d);
        TelemetryDailyBucket b;
        b.date = format_local_date(day_ts);
        date_idx[b.date] = daily.size();
        daily.push_back(std::move(b));
    }
    {
        static const char* kDailySql =
            "SELECT ts_unix, prompt_tokens, cached_tokens, gen_tokens, tg_tps, energy_wh "
            "FROM requests WHERE ts_unix >= ?1;";
        sqlite3_stmt* stmt = nullptr;
        std::vector<double> tg_num(daily.size(), 0.0);
        std::vector<int64_t> tg_den(daily.size(), 0);
        if (sqlite3_prepare_v2(db_, kDailySql, -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(stmt, 1, start_30d);
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                int64_t ts = sqlite3_column_int64(stmt, 0);
                std::string dstr = format_local_date(ts);
                auto it = date_idx.find(dstr);
                if (it == date_idx.end()) continue;
                size_t idx = it->second;
                auto& b = daily[idx];
                int64_t pt = sqlite3_column_int64(stmt, 1);
                int64_t ct = sqlite3_column_int64(stmt, 2);
                int64_t gt = sqlite3_column_int64(stmt, 3);
                double tg  = sqlite3_column_double(stmt, 4);
                double wh  = sqlite3_column_double(stmt, 5);
                b.requests += 1;
                b.prompt_tokens += pt;
                b.cached_tokens += ct;
                b.gen_tokens += gt;
                b.energy_wh += wh;
                if (tg > 0.0 && gt > 0) {
                    tg_num[idx] += tg * static_cast<double>(gt);
                    tg_den[idx] += gt;
                }
            }
            sqlite3_finalize(stmt);
        }
        for (size_t i = 0; i < daily.size(); ++i) {
            if (tg_den[i] > 0) daily[i].avg_tg_tps = tg_num[i] / static_cast<double>(tg_den[i]);
        }
    }
    snap.daily_30d = std::move(daily);

    // Top models breakdown (all-time, top 8 by total tokens)
    {
        static const char* kModelSql =
            "SELECT "
            "  model, COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(cached_tokens), 0), "
            "  COALESCE(SUM(gen_tokens), 0), "
            "  CASE WHEN COALESCE(SUM(CASE WHEN tg_tps > 0 THEN gen_tokens ELSE 0 END), 0) > 0 "
            "       THEN SUM(CASE WHEN tg_tps > 0 THEN tg_tps * gen_tokens ELSE 0.0 END) "
            "            / SUM(CASE WHEN tg_tps > 0 THEN gen_tokens ELSE 0 END) "
            "       ELSE 0.0 END, "
            "  COALESCE(MAX(tg_tps), 0.0), "
            "  COALESCE(AVG(CASE WHEN accept_len > 0 THEN accept_len END), 0.0) "
            "FROM requests "
            "GROUP BY model "
            "ORDER BY (COALESCE(SUM(prompt_tokens),0) + COALESCE(SUM(gen_tokens),0)) DESC "
            "LIMIT 8;";
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, kModelSql, -1, &stmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                TelemetryModelStats ms;
                const unsigned char* txt = sqlite3_column_text(stmt, 0);
                ms.model          = txt ? reinterpret_cast<const char*>(txt) : "unknown";
                ms.requests       = sqlite3_column_int64(stmt, 1);
                ms.prompt_tokens  = sqlite3_column_int64(stmt, 2);
                ms.cached_tokens  = sqlite3_column_int64(stmt, 3);
                ms.gen_tokens     = sqlite3_column_int64(stmt, 4);
                ms.avg_tg_tps     = sqlite3_column_double(stmt, 5);
                ms.peak_tg_tps    = sqlite3_column_double(stmt, 6);
                ms.avg_accept_len = sqlite3_column_double(stmt, 7);
                snap.by_model.push_back(std::move(ms));
            }
            sqlite3_finalize(stmt);
        }
    }

    std::lock_guard<std::mutex> lk(snap_mu_);
    cached_snap_ = std::move(snap);
}

TelemetryUsageSnapshot TelemetryDb::snapshot() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    TelemetryUsageSnapshot copy = cached_snap_;
    copy.dropped_events = dropped_.load(std::memory_order_relaxed);
    return copy;
}

std::string TelemetryDb::snapshot_json() const {
    TelemetryUsageSnapshot s = snapshot();
    Json root;
    root["enabled"]        = s.enabled;
    root["db_path"]        = s.db_path;
    root["db_size_bytes"]  = s.db_size_bytes;
    root["dropped_events"] = s.dropped_events;
    root["first_ts_unix"]  = s.first_ts_unix;
    root["last_ts_unix"]   = s.last_ts_unix;

    Json wins;
    wins["today"] = window_to_json(s.today);
    wins["7d"]    = window_to_json(s.d7);
    wins["30d"]   = window_to_json(s.d30);
    wins["all"]   = window_to_json(s.all);
    root["windows"] = std::move(wins);

    Json daily_arr = Json::Array{};
    daily_arr.as_array().reserve(s.daily_30d.size());
    for (const auto& d : s.daily_30d) {
        Json o;
        o["date"]          = d.date;
        o["requests"]      = d.requests;
        o["prompt_tokens"] = d.prompt_tokens;
        o["cached_tokens"] = d.cached_tokens;
        o["gen_tokens"]    = d.gen_tokens;
        o["total_tokens"]  = d.prompt_tokens + d.gen_tokens;
        o["avg_tg_tps"]    = d.avg_tg_tps;
        o["energy_wh"]     = d.energy_wh;
        daily_arr.as_array().push_back(std::move(o));
    }
    root["daily_30d"] = std::move(daily_arr);

    Json mod_arr = Json::Array{};
    mod_arr.as_array().reserve(s.by_model.size());
    for (const auto& m : s.by_model) {
        Json o;
        o["model"]          = m.model;
        o["requests"]       = m.requests;
        o["prompt_tokens"]  = m.prompt_tokens;
        o["cached_tokens"]  = m.cached_tokens;
        o["gen_tokens"]     = m.gen_tokens;
        o["total_tokens"]   = m.prompt_tokens + m.gen_tokens;
        o["avg_tg_tps"]     = m.avg_tg_tps;
        o["peak_tg_tps"]    = m.peak_tg_tps;
        o["avg_accept_len"] = m.avg_accept_len;
        mod_arr.as_array().push_back(std::move(o));
    }
    root["by_model"] = std::move(mod_arr);
    return root.dump();
}

} // namespace amperegen
