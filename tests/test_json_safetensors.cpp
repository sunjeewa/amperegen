// CPU unit tests for Json (cpp/server/json_lite.hpp) and SafetensorsFile / SafetensorsShards
// (cpp/loader/safetensors.cpp).

#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace amperegen {
namespace {

// ============================================================================
// Json (json_lite.hpp) tests
// ============================================================================

TEST(JsonLiteTest, PrimitivesAndTypePredicates) {
    Json j = Json::parse(R"({
        "n": null,
        "t": true,
        "f": false,
        "neg": -922337203685477580,
        "flt": 3.14159,
        "sci": -2.5e-3,
        "str": "amperegen"
    })");

    ASSERT_TRUE(j.is_object());
    EXPECT_TRUE(j.at("n").is_null());
    EXPECT_TRUE(j.at("t").is_bool());
    EXPECT_TRUE(j.at("t").as_bool());
    EXPECT_FALSE(j.at("f").as_bool(true));
    EXPECT_TRUE(j.at("neg").is_int());
    EXPECT_TRUE(j.at("neg").is_number());
    EXPECT_EQ(j.at("neg").as_int(), -922337203685477580LL);
    EXPECT_FALSE(j.at("flt").is_int());
    EXPECT_TRUE(j.at("flt").is_number());
    EXPECT_NEAR(j.at("flt").as_double(), 3.14159, 1e-6);
    EXPECT_NEAR(j.at("sci").as_double(), -0.0025, 1e-9);
    EXPECT_TRUE(j.at("str").is_string());
    EXPECT_EQ(j.at("str").as_string(), "amperegen");
    EXPECT_EQ(j.at("n").as_string_or("fallback"), "fallback");
    EXPECT_EQ(j.at("str").as_int(42), 42);
    EXPECT_DOUBLE_EQ(j.at("str").as_double(1.25), 1.25);
}

TEST(JsonLiteTest, EscapeAndUnicodeSurrogatePairsRoundTrip) {
    // BMP CJK (\u4e2d = 中) + UTF-16 surrogate pair (\uD83D\uDE80 = 🚀) + control chars
    Json j = Json::parse(R"({"text": "line1\n\t\"\\\/\b\f\r\u4e2d\uD83D\uDE80\u0007"})");
    const std::string& s = j.at("text").as_string();
    std::string expected = "line1\n\t\"\\/\b\f\r\xE4\xB8\xAD\xF0\x9F\x9A\x80";
    expected.push_back('\x07');
    EXPECT_EQ(s, expected);

    // Dump and re-parse must be lossless
    Json rt = Json::parse(j.dump());
    EXPECT_EQ(rt.at("text").as_string(), expected);
}

TEST(JsonLiteTest, NestedObjectsArraysAndMutation) {
    Json root;
    root["model"] = "Qwen4-35B-A3B-NVFP4";
    root["layers"] = 48;
    root["nested"]["ok"] = true;
    root["arr"] = Json::Array{Json(1), Json("two"), Json(nullptr)};

    EXPECT_TRUE(root.contains("model"));
    EXPECT_FALSE(root.contains("missing"));
    EXPECT_EQ(root.at("layers").as_int(), 48);
    EXPECT_TRUE(root.at("nested").at("ok").as_bool());
    ASSERT_TRUE(root.at("arr").is_array());
    ASSERT_EQ(root.at("arr").as_array().size(), 3u);

    Json parsed = Json::parse(root.dump());
    EXPECT_EQ(parsed.at("model").as_string(), "Qwen4-35B-A3B-NVFP4");
    EXPECT_EQ(parsed.at("arr").as_array()[1].as_string(), "two");
    EXPECT_TRUE(parsed.at("arr").as_array()[2].is_null());
}

TEST(JsonLiteTest, NonFiniteDoublesSerializeAsNull) {
    EXPECT_EQ(Json(std::numeric_limits<double>::quiet_NaN()).dump(), "null");
    EXPECT_EQ(Json(std::numeric_limits<double>::infinity()).dump(), "null");
    EXPECT_EQ(Json(-std::numeric_limits<double>::infinity()).dump(), "null");
}

TEST(JsonLiteTest, MalformedInputsThrow) {
    EXPECT_THROW(Json::parse(""), std::runtime_error);
    EXPECT_THROW(Json::parse("\"unterminated"), std::runtime_error);
    EXPECT_THROW(Json::parse("\"bad\\u12\""), std::runtime_error);
    EXPECT_THROW(Json::parse("{\"a\" 1}"), std::runtime_error);
    EXPECT_THROW(Json::parse("[1, 2,]"), std::runtime_error);
    EXPECT_THROW(Json::parse("undefined"), std::runtime_error);
}

// ============================================================================
// SafetensorsFile & SafetensorsShards tests
// ============================================================================

struct SyntheticTensorSpec {
    std::string name;
    std::string dtype_str;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_synthetic_safetensors(const std::filesystem::path& path,
                                 const std::vector<SyntheticTensorSpec>& tensors,
                                 bool include_metadata = true) {
    Json header = Json::Object{};
    if (include_metadata) {
        header["__metadata__"]["format"] = "pt";
        header["__metadata__"]["producer"] = "amperegen-gtest";
    }

    std::vector<uint8_t> payload;
    for (const auto& t : tensors) {
        uint64_t begin = payload.size();
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        uint64_t end = payload.size();

        Json entry;
        entry["dtype"] = t.dtype_str;
        Json::Array shape_arr;
        for (int64_t d : t.shape) shape_arr.emplace_back(d);
        entry["shape"] = std::move(shape_arr);
        entry["data_offsets"] = Json::Array{static_cast<int64_t>(begin), static_cast<int64_t>(end)};
        header[t.name] = std::move(entry);
    }

    std::string hdr_str = header.dump();
    uint64_t hdr_len = hdr_str.size();

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Failed to create " << path;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    ASSERT_TRUE(ofs.good());
}

class SafetensorsTest : public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<uint64_t> counter{0};
        auto ts = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        std::string dir_name = "amperegen_gtest_st_" + std::to_string(ts) + "_" +
                               std::to_string(counter.fetch_add(1));
        tmp_dir_ = std::filesystem::temp_directory_path() / dir_name;
        std::filesystem::create_directories(tmp_dir_);
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir_, ec);
    }

    std::filesystem::path tmp_dir_;
};

TEST_F(SafetensorsTest, SingleFileParsesAllDtypesAndMoveSemantics) {
    std::vector<uint8_t> bf16_bytes = {0x80, 0x3F, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40}; // 4 x BF16
    std::vector<uint8_t> fp32_bytes(8);
    float fvals[2] = {1.5f, -2.25f};
    std::memcpy(fp32_bytes.data(), fvals, sizeof(fvals));
    std::vector<uint8_t> fp8_bytes = {0x38, 0x40, 0x44};
    std::vector<uint8_t> i64_bytes(8);
    int64_t iv = 0x0102030405060708LL;
    std::memcpy(i64_bytes.data(), &iv, sizeof(iv));
    std::vector<uint8_t> u8_bytes = {0xAA, 0xBB};

    auto file_path = tmp_dir_ / "weights.safetensors";
    write_synthetic_safetensors(file_path, {
        {"layer.0.bf16", "BF16", {2, 2}, bf16_bytes},
        {"layer.0.f32", "F32", {2}, fp32_bytes},
        {"layer.0.fp8", "F8_E4M3", {3}, fp8_bytes},
        {"layer.0.i64", "I64", {1}, i64_bytes},
        {"layer.0.u8", "U8", {2}, u8_bytes},
    });

    SafetensorsFile st;
    st.open(file_path.string());

    EXPECT_EQ(st.tensors().size(), 5u);
    EXPECT_TRUE(st.has("layer.0.bf16"));
    EXPECT_FALSE(st.has("__metadata__"));
    EXPECT_FALSE(st.has("does.not.exist"));

    const auto& bf_info = st.info("layer.0.bf16");
    EXPECT_EQ(bf_info.dtype, DType::BF16);
    EXPECT_EQ(dtype_size(bf_info.dtype), 2u);
    EXPECT_EQ(bf_info.shape, (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(bf_info.numel(), 4);
    EXPECT_EQ(bf_info.nbytes(), 8u);
    EXPECT_EQ(std::memcmp(st.data_ptr("layer.0.bf16"), bf16_bytes.data(), bf16_bytes.size()), 0);

    const auto& f32_info = st.info("layer.0.f32");
    EXPECT_EQ(f32_info.dtype, DType::FP32);
    float got_f[2] = {};
    std::memcpy(got_f, st.data_ptr("layer.0.f32"), sizeof(got_f));
    EXPECT_FLOAT_EQ(got_f[0], 1.5f);
    EXPECT_FLOAT_EQ(got_f[1], -2.25f);

    EXPECT_EQ(st.info("layer.0.fp8").dtype, DType::F8_E4M3);
    EXPECT_EQ(std::memcmp(st.data_ptr("layer.0.fp8"), fp8_bytes.data(), fp8_bytes.size()), 0);

    EXPECT_EQ(st.info("layer.0.i64").dtype, DType::INT64);
    int64_t got_i64 = 0;
    std::memcpy(&got_i64, st.data_ptr("layer.0.i64"), sizeof(got_i64));
    EXPECT_EQ(got_i64, iv);

    EXPECT_EQ(st.info("layer.0.u8").dtype, DType::U8);
    EXPECT_EQ(std::memcmp(st.data_ptr("layer.0.u8"), u8_bytes.data(), u8_bytes.size()), 0);

    // Move constructor and move assignment preserve mmap and tensor index safely
    SafetensorsFile moved_ctor(std::move(st));
    EXPECT_TRUE(moved_ctor.has("layer.0.bf16"));
    EXPECT_EQ(std::memcmp(moved_ctor.data_ptr("layer.0.bf16"), bf16_bytes.data(), bf16_bytes.size()), 0);

    SafetensorsFile moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_TRUE(moved_assign.has("layer.0.u8"));
    EXPECT_EQ(std::memcmp(moved_assign.data_ptr("layer.0.u8"), u8_bytes.data(), u8_bytes.size()), 0);
}

TEST_F(SafetensorsTest, MultiShardIndexAndSingleFileFallback) {
    // 1. Multi-shard model with model.safetensors.index.json
    auto multi_dir = tmp_dir_ / "sharded";
    std::filesystem::create_directories(multi_dir);

    std::vector<uint8_t> d0 = {1, 2, 3, 4};
    std::vector<uint8_t> d1 = {5, 6, 7, 8, 9, 10};
    write_synthetic_safetensors(multi_dir / "model-00001-of-00002.safetensors", {
        {"embed.weight", "U8", {4}, d0},
    });
    write_synthetic_safetensors(multi_dir / "model-00002-of-00002.safetensors", {
        {"lm_head.weight", "U8", {6}, d1},
    });

    Json idx;
    idx["metadata"]["total_size"] = 10;
    idx["weight_map"]["embed.weight"] = "model-00001-of-00002.safetensors";
    idx["weight_map"]["lm_head.weight"] = "model-00002-of-00002.safetensors";
    {
        std::ofstream ofs(multi_dir / "model.safetensors.index.json");
        ofs << idx.dump();
    }

    SafetensorsShards shards;
    shards.open_dir(multi_dir.string());
    EXPECT_EQ(shards.num_shards(), 2u);
    EXPECT_EQ(shards.num_tensors(), 2u);
    EXPECT_TRUE(shards.has("embed.weight"));
    EXPECT_TRUE(shards.has("lm_head.weight"));
    EXPECT_EQ(std::memcmp(shards.data_ptr("embed.weight"), d0.data(), d0.size()), 0);
    EXPECT_EQ(std::memcmp(shards.data_ptr("lm_head.weight"), d1.data(), d1.size()), 0);
    EXPECT_THROW(shards.info("missing.tensor"), std::runtime_error);
    EXPECT_THROW(shards.data_ptr("missing.tensor"), std::runtime_error);

    // 2. Single-file model.safetensors fallback (no index json)
    auto single_dir = tmp_dir_ / "single";
    std::filesystem::create_directories(single_dir);
    write_synthetic_safetensors(single_dir / "model.safetensors", {
        {"only.weight", "U8", {4}, d0},
    });

    SafetensorsShards single_shards;
    single_shards.open_dir(single_dir.string());
    EXPECT_EQ(single_shards.num_shards(), 1u);
    EXPECT_EQ(single_shards.num_tensors(), 1u);
    EXPECT_EQ(std::memcmp(single_shards.data_ptr("only.weight"), d0.data(), d0.size()), 0);
}

TEST_F(SafetensorsTest, ErrorHandlingOnMissingOrCorruptFiles) {
    SafetensorsFile st;
    EXPECT_THROW(st.open((tmp_dir_ / "nonexistent.safetensors").string()), std::runtime_error);

    // File smaller than 8 bytes
    auto tiny = tmp_dir_ / "tiny.safetensors";
    {
        std::ofstream ofs(tiny, std::ios::binary);
        ofs.write("1234", 4);
    }
    EXPECT_THROW(st.open(tiny.string()), std::runtime_error);

    // Corrupt header length exceeding file size
    auto corrupt = tmp_dir_ / "corrupt.safetensors";
    {
        std::ofstream ofs(corrupt, std::ios::binary);
        uint64_t huge_hdr = 1ULL << 30;
        ofs.write(reinterpret_cast<const char*>(&huge_hdr), sizeof(huge_hdr));
        ofs.write("{}", 2);
    }
    EXPECT_THROW(st.open(corrupt.string()), std::runtime_error);

    // Empty directory without index or model.safetensors
    auto empty_dir = tmp_dir_ / "empty";
    std::filesystem::create_directories(empty_dir);
    SafetensorsShards shards;
    EXPECT_THROW(shards.open_dir(empty_dir.string()), std::runtime_error);
}

} // namespace
} // namespace amperegen
