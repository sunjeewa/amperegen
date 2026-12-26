// CPU-only checks for the embedded web dashboard (cpp/server/dashboard.html) and its /dashboard route.
#include <gtest/gtest.h>

#include "server/dashboard_html.hpp"

#include <cstring>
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
    EXPECT_NE(cpp.find("\"text/html; charset=utf-8\""), std::string::npos);
    EXPECT_NE(cpp.find("#include \"server/dashboard_html.hpp\""), std::string::npos);
    const std::string cmake = src("CMakeLists.txt");
    EXPECT_NE(cmake.find("cpp/server/dashboard.html"), std::string::npos);
    EXPECT_NE(cmake.find("cmake/embed_file.cmake"), std::string::npos);
}
