#include "server/bpe_detokenizer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace amperegen {
namespace {

// Build a synthetic ByteLevel tokenizer.json covering ASCII, space (Ġ), newline (Ċ),
// split 4-byte emoji (🚀 = F0 9F 9A 80 -> ðŁ / ļ / Ģ), split 3-byte CJK (中 = E4 B8 AD),
// invalid UTF-8 raw bytes, JSON \u escapes, NUL byte (Ā), added special & non-special tokens,
// and an unrelated multi-element merges array to exercise skip_value().
std::string make_synthetic_tokenizer_json() {
    return R"JSON({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 100, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 101, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 102, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
    {"id": 103, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
    {"id": 104, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
  ],
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "ByteLevel", "add_prefix_space": false}]},
  "post_processor": {"type": "ByteLevel", "add_prefix_space": false},
  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "byte_fallback": false,
    "vocab": {
      "Hello": 0,
      ",": 1,
      "\u0120world": 2,
      "!": 3,
      "\u010a": 4,
      "\u00f0\u0141": 5,
      "\u013c": 6,
      "\u0122": 7,
      "\u00e4\u00b8": 8,
      "\u0143": 9,
      "A": 10,
      "\u00e0": 11,
      "\u00ed": 12,
      "\u0142": 13,
      "\u00f4": 14,
      "\u0132": 15,
      "\u00c2": 16,
      "\u0100": 17,
      "\"quoted\"\\slash": 18,
      "should_be_overridden_by_added": 102
    },
    "merges": [
      ["H", "e"],
      ["He", "llo"],
      ["\u0120", "world"]
    ]
  }
})JSON";
}

std::string make_synthetic_tokenizer_config() {
    return R"JSON({
  "clean_up_tokenization_spaces": false,
  "added_tokens_decoder": {
    "105": {"content": "<|audio_start|>", "special": true, "lstrip": false, "rstrip": false},
    "106": {"content": "<custom_tag>", "special": false, "lstrip": false, "rstrip": false}
  }
})JSON";
}

class BpeDetokenizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::string err;
        ASSERT_TRUE(detok_.load_from_json_strings(
            make_synthetic_tokenizer_json(),
            make_synthetic_tokenizer_config(),
            &err))
            << "Load failed: " << err;
        ASSERT_TRUE(detok_.loaded());
    }

    // Verify one-shot decode() == incremental StreamDecoder across batch sizes 1, 2, 3, 5.
    void ExpectStreamParity(const std::vector<int32_t>& ids,
                            bool skip_special,
                            const std::string& expected) const {
        EXPECT_EQ(detok_.decode(ids, skip_special), expected) << "oneshot mismatch";

        for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(5)}) {
            SCOPED_TRACE("batch_step=" + std::to_string(step));
            BpeDetokenizer::StreamDecoder sd(detok_, skip_special);
            std::string streamed;
            for (size_t i = 0; i < ids.size(); i += step) {
                size_t cnt = std::min(step, ids.size() - i);
                sd.push_batch(ids.data() + i, cnt, streamed);
            }
            sd.finish(streamed);
            EXPECT_EQ(streamed, expected);
        }
    }

    BpeDetokenizer detok_;
};

TEST_F(BpeDetokenizerTest, LoadsAddedTokensFromTokenizerAndConfig) {
    EXPECT_EQ(detok_.added_token_count(), 7u);
}

TEST_F(BpeDetokenizerTest, AsciiAndJsonEscapes) {
    ExpectStreamParity({0, 1, 2, 3, 4, 18}, true, "Hello, world!\n\"quoted\"\\slash");
}

TEST_F(BpeDetokenizerTest, SplitEmojiAndCjkUtf8) {
    // Split 4-byte emoji 🚀 (5 = F0 9F, 6 = 9A, 7 = 80) + split 3-byte CJK 中 (8 = E4 B8, 9 = AD)
    ExpectStreamParity({0, 2, 5, 6, 7, 8, 9}, true, "Hello world\xF0\x9F\x9A\x80\xE4\xB8\xAD");
}

TEST_F(BpeDetokenizerTest, StreamingMultibyteHoldbackDoesNotEmitPrematureReplacement) {
    BpeDetokenizer::StreamDecoder sd(detok_, true);
    std::string out;
    sd.push(5, out); // 0xF0 0x9F
    EXPECT_TRUE(out.empty());
    EXPECT_TRUE(sd.has_pending_bytes());
    sd.push(6, out); // 0x9A
    EXPECT_TRUE(out.empty());
    EXPECT_TRUE(sd.has_pending_bytes());
    sd.push(7, out); // 0x80 -> completes 🚀
    EXPECT_EQ(out, "\xF0\x9F\x9A\x80");
    EXPECT_FALSE(sd.has_pending_bytes());
    sd.finish(out);
    EXPECT_EQ(out, "\xF0\x9F\x9A\x80");
}

TEST_F(BpeDetokenizerTest, SpecialTokensSkippedVsPreserved) {
    ExpectStreamParity({100, 102, 0, 103, 104, 105, 106, 101}, true,
                       "<think>Hello</think><tool_call><custom_tag>");
    ExpectStreamParity({100, 102, 0, 103, 105, 101}, false,
                       "<|im_start|><think>Hello</think><|audio_start|><|im_end|>");
}

TEST_F(BpeDetokenizerTest, SplitUtf8AcrossAddedTokensMatchesHf) {
    // Matches HuggingFace tokenizers 0.22.2:
    //  [5(F0 9F), 100(special=True), 6(9A)] with skip=True  -> single U+FFFD
    //  [5(F0 9F), 100(special=True), 6(9A)] with skip=False -> U+FFFD + "<|im_start|>" + U+FFFD
    //  [5(F0 9F), 102(<think>, special=False), 6(9A)] skip=True -> U+FFFD + "<think>" + U+FFFD
    ExpectStreamParity({5, 100, 6}, true, "\xEF\xBF\xBD");
    ExpectStreamParity({5, 100, 6}, false, "\xEF\xBF\xBD<|im_start|>\xEF\xBF\xBD");
    ExpectStreamParity({5, 102, 6}, true, "\xEF\xBF\xBD<think>\xEF\xBF\xBD");
}

TEST_F(BpeDetokenizerTest, IllFormedUtf8MaximalSubpartRules) {
    ExpectStreamParity({5}, true, "\xEF\xBF\xBD");
    ExpectStreamParity({5, 10}, true, "\xEF\xBF\xBD" "A");
    ExpectStreamParity({11, 7, 7}, true, "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    ExpectStreamParity({12, 13, 7}, true, "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    ExpectStreamParity({14, 15, 7, 7}, true, "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    ExpectStreamParity({16, 10}, true, "\xEF\xBF\xBD" "A");
}

TEST_F(BpeDetokenizerTest, EmbeddedNulAndOutOfRangeIds) {
    std::string expected_nul("A");
    expected_nul.push_back('\0');
    expected_nul.push_back('A');
    ExpectStreamParity({10, 17, 10, -1, 999999}, true, expected_nul);
}

TEST(BpeDetokenizerValidationTest, RefusesNonByteLevelDecoder) {
    BpeDetokenizer detok;
    std::string err;
    const std::string metaspace_json = R"JSON({
        "decoder": {"type": "Metaspace", "replacement": "\u2581"},
        "model": {"type": "BPE", "vocab": {"a": 0}}
    })JSON";
    EXPECT_FALSE(detok.load_from_json_strings(metaspace_json, {}, &err));
    EXPECT_FALSE(detok.loaded());
    EXPECT_FALSE(err.empty());
}

TEST(BpeDetokenizerValidationTest, RefusesCleanUpTokenizationSpacesTrue) {
    BpeDetokenizer detok;
    std::string err;
    const std::string cleanup_cfg = R"JSON({"clean_up_tokenization_spaces": true})JSON";
    EXPECT_FALSE(detok.load_from_json_strings(make_synthetic_tokenizer_json(), cleanup_cfg, &err));
    EXPECT_FALSE(detok.loaded());
    EXPECT_FALSE(err.empty());
}

int run_real_checkpoint_bench(const std::string& tok_path, const std::string& cfg_path) {
    BpeDetokenizer detok;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = detok.load_from_files(tok_path, cfg_path, &err);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        fprintf(stderr, "[FAIL] Real tokenizer load failed: %s\n", err.c_str());
        return 1;
    }
    printf("[PASS] Loaded real tokenizer.json: vocab=%zu, added=%zu, mem=%.2f MB, load=%.1f ms\n",
           detok.vocab_size(), detok.added_token_count(),
           static_cast<double>(detok.memory_bytes()) / (1024.0 * 1024.0), ms);

    std::vector<int32_t> sample_ids = {9419, 11, 1814, 0, 10838, 248, 222, 9008, 242, 98};
    auto b0 = std::chrono::steady_clock::now();
    std::string out;
    out.reserve(512 * 1024);
    BpeDetokenizer::StreamDecoder sd(detok, true);
    constexpr int kLoops = 10000;
    for (int i = 0; i < kLoops; ++i) {
        sd.push_batch(sample_ids.data(), sample_ids.size(), out);
    }
    sd.finish(out);
    double detok_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - b0).count();
    size_t total_toks = sample_ids.size() * kLoops;
    printf("[PERF] Incremental detokenize: %zu tokens in %.2f ms (%.1f ns/tok, %.2f M tok/s, %zu bytes)\n",
           total_toks, detok_us / 1000.0, (detok_us * 1000.0) / static_cast<double>(total_toks),
           static_cast<double>(total_toks) / detok_us, out.size());
    return 0;
}

} // namespace
} // namespace amperegen

// Optional real checkpoint benchmark mode:
//   ./amperegen_bpe_detok_tests /path/to/tokenizer.json [/path/to/tokenizer_config.json]
int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    int rc = RUN_ALL_TESTS();
    if (rc != 0) return rc;
    if (argc >= 2) {
        std::string cfg_path = (argc >= 3) ? std::string(argv[2]) : std::string();
        return amperegen::run_real_checkpoint_bench(argv[1], cfg_path);
    }
    return 0;
}
