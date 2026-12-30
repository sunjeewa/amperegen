// CPU-only checks for the embedded /dashboard & / web chat UIs and async SQLite telemetry DB.
#include <gtest/gtest.h>

#include "server/dashboard_html.hpp"
#include "server/json_lite.hpp"
#include "server/telemetry_db.hpp"
#include "server/webchat_html.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>

#ifndef AMPEREGEN_SOURCE_DIR
#error "AMPEREGEN_SOURCE_DIR must be defined"
#endif

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.good()) << "cannot open " << path;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string src(const char* rel) { return read_file(std::string(AMPEREGEN_SOURCE_DIR) + "/" + rel); }

}  // namespace

TEST(Dashboard, EmbeddedHeaderMatchesSourceExactBytes) {
    const std::string html = src("cpp/server/dashboard.html");
    ASSERT_FALSE(html.empty());
    // Embedded byte array must be null-terminated and match source byte-for-byte (no extra leading newline).
    ASSERT_EQ(sizeof(amperegen::kDashboardHtml), html.size() + 1);
    EXPECT_EQ(amperegen::kDashboardHtml[html.size()], '\0');
    EXPECT_EQ(std::memcmp(amperegen::kDashboardHtml, html.data(), html.size()), 0);
}

TEST(Dashboard, PageIsSelfContainedHtml) {
    const std::string html(amperegen::kDashboardHtml);
    ASSERT_FALSE(html.empty());
    EXPECT_EQ(html.find("<!DOCTYPE html>"), 0u);
    EXPECT_NE(html.find("<title>amperegen dashboard</title>"), std::string::npos);
    EXPECT_NE(html.find("</html>"), std::string::npos);

    // No external resources: everything must be inline so the page works offline from the binary.
    std::regex external(R"((src|href)\s*=\s*["']\s*(https?:)?//)", std::regex::icase);
    EXPECT_FALSE(std::regex_search(html, external));
    EXPECT_EQ(html.find("<script src"), std::string::npos);
    EXPECT_EQ(html.find("<link "), std::string::npos);
    EXPECT_EQ(html.find("@import"), std::string::npos);
    EXPECT_EQ(html.find("url(http"), std::string::npos);
}

TEST(Dashboard, PagePollsMetricsEndpoints) {
    const std::string html(amperegen::kDashboardHtml);
    EXPECT_NE(html.find("\"/metrics\""), std::string::npos);
    EXPECT_NE(html.find("\"/get_server_info\""), std::string::npos);
    for (const char* metric : {"amperegen_running_requests", "amperegen_waiting_requests",
                               "amperegen_prefill_throughput_toks_per_sec", "amperegen_gen_throughput_toks_per_sec",
                               "amperegen_ttft_seconds_last", "amperegen_kv_cache_usage_ratio",
                               "amperegen_prefix_cache_hit_ratio", "amperegen_spec_accept_rate",
                               "amperegen_spec_accept_length", "amperegen_generation_tokens_total",
                               "amperegen_prompt_tokens_total", "amperegen_peak_gen_throughput_toks_per_sec",
                               "amperegen_peak_prefill_throughput_toks_per_sec", "amperegen_gpu_power_watts",
                               "amperegen_gpu_temperature_celsius"}) {
        EXPECT_NE(html.find(metric), std::string::npos) << metric;
    }
    // Server-provided strings must go through textContent, never innerHTML.
    EXPECT_EQ(html.find("innerHTML"), std::string::npos);
    EXPECT_EQ(html.find("insertAdjacentHTML"), std::string::npos);
    EXPECT_EQ(html.find("document.write"), std::string::npos);
}

TEST(Dashboard, ServerRegistersDashboardRoute) {
    const std::string cpp = src("cpp/server/http_server.cpp");
    EXPECT_NE(cpp.find("path == \"/dashboard\""), std::string::npos);
    EXPECT_NE(cpp.find("path == \"/\""), std::string::npos);
    EXPECT_NE(cpp.find("path == \"/chat\""), std::string::npos);
    EXPECT_NE(cpp.find("path == \"/api/usage\""), std::string::npos);
    EXPECT_NE(cpp.find("\"text/html; charset=utf-8\""), std::string::npos);
    EXPECT_NE(cpp.find("#include \"server/dashboard_html.hpp\""), std::string::npos);
    EXPECT_NE(cpp.find("#include \"server/webchat_html.hpp\""), std::string::npos);
    const std::string cmake = src("CMakeLists.txt");
    EXPECT_NE(cmake.find("cpp/server/dashboard.html"), std::string::npos);
    EXPECT_NE(cmake.find("cpp/server/webchat.html"), std::string::npos);
    EXPECT_NE(cmake.find("cmake/embed_file.cmake"), std::string::npos);
}

TEST(WebChat, EmbeddedHeaderMatchesSourceExactBytes) {
    const std::string html = src("cpp/server/webchat.html");
    ASSERT_FALSE(html.empty());
    ASSERT_EQ(sizeof(amperegen::kWebChatHtml), html.size() + 1);
    EXPECT_EQ(amperegen::kWebChatHtml[html.size()], '\0');
    EXPECT_EQ(std::memcmp(amperegen::kWebChatHtml, html.data(), html.size()), 0);
}

TEST(WebChat, PageIsSelfContainedAndSafeDom) {
    const std::string html(amperegen::kWebChatHtml);
    ASSERT_FALSE(html.empty());
    EXPECT_EQ(html.find("<!DOCTYPE html>"), 0u);
    EXPECT_NE(html.find("<title>amperegen chat</title>"), std::string::npos);
    EXPECT_NE(html.find("</html>"), std::string::npos);

    // Zero external resources (100% air-gapped single binary).
    std::regex external(R"((src|href)\s*=\s*["']\s*(https?:)?//)", std::regex::icase);
    EXPECT_FALSE(std::regex_search(html, external));
    EXPECT_EQ(html.find("<script src"), std::string::npos);
    EXPECT_EQ(html.find("<link "), std::string::npos);
    EXPECT_EQ(html.find("@import"), std::string::npos);
    EXPECT_EQ(html.find("url(http"), std::string::npos);

    // Zero unsafe DOM sinks: all markdown/server content must use createElement + textContent.
    EXPECT_EQ(html.find("innerHTML"), std::string::npos);
    EXPECT_EQ(html.find("insertAdjacentHTML"), std::string::npos);
    EXPECT_EQ(html.find("document.write"), std::string::npos);

    // Core features present: IndexedDB, SSE completions, model-aware controls, HUD link.
    EXPECT_NE(html.find("indexedDB"), std::string::npos);
    EXPECT_NE(html.find("/v1/chat/completions"), std::string::npos);
    EXPECT_NE(html.find("/get_server_info"), std::string::npos);
    EXPECT_NE(html.find("/dashboard"), std::string::npos);
    EXPECT_NE(html.find("reasoning_effort"), std::string::npos);
    EXPECT_NE(html.find("enable_thinking"), std::string::npos);
    EXPECT_NE(html.find("image_url"), std::string::npos);
}

TEST(TelemetryDb, AsyncWalRollupsAndPersistenceAcrossRestart) {
    namespace fs = std::filesystem;
    const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    const fs::path tmp_dir = fs::temp_directory_path() / ("amperegen_tel_test_" + std::to_string(now_s));
    const fs::path db_path = tmp_dir / "telemetry.db";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    {
        amperegen::TelemetryDb db;
        std::string err;
        ASSERT_TRUE(db.open(db_path.string(), &err)) << err;
        ASSERT_TRUE(db.is_open());

        auto make_rec = [&](int64_t age_days, const char* model, int64_t pt, int64_t ct, int64_t gt,
                            double tg, double pp, double acc, double pwr) {
            amperegen::TelemetryRecord r;
            r.ts_unix       = now_s - age_days * 86400;
            r.model         = model;
            r.model_family  = "muse_glimmer";
            r.quant         = "muse_glimmer_nvfp4";
            r.spec_algo     = "DFLASH";
            r.gpu_name      = "NVIDIA GeForce RTX 5090";
            r.prompt_tokens = pt;
            r.cached_tokens = ct;
            r.gen_tokens    = gt;
            r.ttft_ms       = 120.0;
            r.decode_s      = (tg > 0.0) ? (static_cast<double>(gt) / tg) : 0.0;
            r.pp_tps        = pp;
            r.tg_tps        = tg;
            r.accept_len    = acc;
            r.power_w       = pwr;
            r.temp_c        = 52;
            r.finish_reason = "stop";
            return r;
        };

        // Today (2 reqs), 4 days ago (1 req), 20 days ago (1 req), 60 days ago (1 req)
        db.record(make_rec(0, "Muse-Glimmer-30B", 1000, 800, 200, 400.0, 4000.0, 8.0, 450.0));
        db.record(make_rec(0, "Qwen4-35B-FITQ2",  2000, 1000, 400, 200.0, 2000.0, 4.0, 150.0));
        db.record(make_rec(4, "Muse-Glimmer-30B", 4000, 2000, 500, 500.0, 4100.0, 9.0, 500.0));
        db.record(make_rec(20, "NemoChonk-95B",   8000, 4000, 1000, 100.0, 5300.0, 2.5, 250.0));
        db.record(make_rec(60, "Muse-Glimmer-30B", 10000, 0, 2000, 600.0, 4200.0, 10.0, 500.0));
        db.flush();

        auto snap = db.snapshot();
        EXPECT_TRUE(snap.enabled);
        EXPECT_EQ(snap.dropped_events, 0);
        EXPECT_EQ(snap.today.requests, 2);
        EXPECT_EQ(snap.today.prompt_tokens, 3000);
        EXPECT_EQ(snap.today.cached_tokens, 1800);
        EXPECT_EQ(snap.today.gen_tokens, 600);
        EXPECT_EQ(snap.today.total_tokens, 3600);
        EXPECT_NEAR(snap.today.cache_hit_ratio, 0.6, 1e-6);
        EXPECT_NEAR(snap.today.peak_tg_tps, 400.0, 1e-6);
        // Weighted avg tg today = (400*200 + 200*400) / 600 = 266.6667
        EXPECT_NEAR(snap.today.avg_tg_tps, 800.0 / 3.0, 1e-3);
        EXPECT_GT(snap.today.energy_wh, 0.0);
        EXPECT_GT(snap.today.tok_per_wh, 0.0);

        EXPECT_EQ(snap.d7.requests, 3);
        EXPECT_EQ(snap.d30.requests, 4);
        EXPECT_EQ(snap.all.requests, 5);
        EXPECT_EQ(snap.all.total_tokens, 25000 + 4100);
        EXPECT_EQ(snap.daily_30d.size(), 30u);
        ASSERT_EQ(snap.by_model.size(), 3u);
        EXPECT_EQ(snap.by_model[0].model, "Muse-Glimmer-30B");

        // Verify JSON serialization parses cleanly
        std::string jstr = db.snapshot_json();
        auto parsed = amperegen::Json::parse(jstr);
        EXPECT_TRUE(parsed["enabled"].as_bool());
        EXPECT_EQ(parsed["windows"]["all"]["requests"].as_int(), 5);
        EXPECT_EQ(parsed["daily_30d"].as_array().size(), 30u);
        db.close();
    }

    // Reopen from disk to prove WAL persistence across restarts
    {
        amperegen::TelemetryDb db2;
        std::string err;
        ASSERT_TRUE(db2.open(db_path.string(), &err)) << err;
        auto snap2 = db2.snapshot();
        EXPECT_EQ(snap2.all.requests, 5);
        EXPECT_EQ(snap2.all.total_tokens, 29100);
        EXPECT_GT(snap2.db_size_bytes, 0);
        db2.close();
    }

    fs::remove_all(tmp_dir, ec);
}
