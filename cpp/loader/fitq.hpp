#pragma once
// Zero-dependency FITQ 2.0 (Fewest-Instruction Trellis Quantization) container reader,
// integrity verifier, and normative CPU reference decoder (FORMAT.md container version 2).
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
// Apache-2.0 / CC-BY-4.0.

#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amperegen {

// ============================================================================
// Self-contained SHA-256 (FIPS 180-4, zero external dependencies)
// ============================================================================
class Sha256 {
public:
    Sha256() { reset(); }
    void reset();
    void update(const void* data, size_t len);
    std::array<uint8_t, 32> final_bytes();
    std::string final_hex();

    static std::string hash_hex(const void* data, size_t len);
    static std::string hash_file_hex(const std::string& path, uint64_t* out_bytes = nullptr);

private:
    void transform(const uint8_t block[64]);
    uint32_t state_[8] = {};
    uint64_t bit_len_ = 0;
    uint8_t buf_[64] = {};
    size_t buf_len_ = 0;
};

// ============================================================================
// FITQ 2.0 Unified 15-Code Ladder (FORMAT.md §2) + plain8
// ============================================================================
enum class FitqCode : uint8_t {
    FQ0P5   = 0,  // 0.50 bpw, V16_LIN,  V=16, L=32, kS_c=8,  f=0, W=4,  centre=1.5
    FQ0P75  = 1,  // 0.75 bpw, V16_TERN, V=16, L=32, kS_c=12, f=0, W=6,  centre=1.0
    FQ1     = 2,  // 1.00 bpw, U4_V8,    V=8,  L=32, kS_c=8,  f=0, W=8,  centre=7.5
    FQ1P25  = 3,  // 1.25 bpw, Q2,       V=8,  L=32, kS_c=10, f=0, W=10, centre=15.0
    FQ1P5   = 4,  // 1.50 bpw, Q2,       V=8,  L=32, kS_c=12, f=0, W=12, centre=15.0
    FQ1P75  = 5,  // 1.75 bpw, Q2,       V=4,  L=32, kS_c=7,  f=0, W=14, centre=15.0
    FQ2     = 6,  // 2.00 bpw, Q3,       V=4,  L=32, kS_c=8,  f=0, W=16, centre=22.5
    FQ2P5   = 7,  // 2.50 bpw, Q3,       V=4,  L=32, kS_c=10, f=0, W=20, centre=22.5
    FQ3     = 8,  // 3.00 bpw, Q2+1f,    V=4,  L=32, kS_c=8,  f=1, W=24, centre=19.0
    FQ3P5   = 9,  // 3.50 bpw, Q2+2f,    V=4,  L=24, kS_c=6,  f=2, W=28, centre=21.0
    FQ4     = 10, // 4.00 bpw, Q3+2f,    V=4,  L=32, kS_c=8,  f=2, W=32, centre=28.5
    FQ4P5   = 11, // 4.50 bpw, Q3+2f,    V=4,  L=32, kS_c=10, f=2, W=36, centre=28.5
    FQ5     = 12, // 5.00 bpw, Q3+3f,    V=4,  L=32, kS_c=8,  f=3, W=40, centre=114.5 (xor_s8)
    FQ5P5   = 13, // 5.50 bpw, Q3+4f,    V=4,  L=24, kS_c=6,  f=4, W=44, centre=97.5  (xor_s8)
    FQ6     = 14, // 6.00 bpw, Q4+4f,    V=4,  L=32, kS_c=8,  f=4, W=48, centre=120.0 (xor_s8)
    PLAIN8  = 15, // Unpacked u8 (q = u - 128) — used in GPU kernel dispatch
    UNKNOWN = 255
};

static constexpr int FITQ_NUM_CODES = 16; // 15 trellis codes (0..14) + PLAIN8 (15)

enum class FitqFamily : uint8_t {
    Q2       = 1,
    Q3       = 2,
    Q4       = 3,
    U4_V8    = 16,
    V16_TERN = 17,
    V16_LIN  = 19,
};

enum class FitqKind : uint8_t {
    PACKED    = 0,
    PLAIN8    = 1,
    INT8ROW   = 2,
    PACKEDROW = 3,
    EXACT     = 4,
    SIGNS     = 5,
    UNKNOWN   = 255
};

enum class FitqExactDType : uint8_t {
    BOOL = 0,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    F8_E4M3,
    F8_E5M2,
    UNKNOWN = 255
};

struct FitqCodeSpec {
    const char* name;
    FitqCode code;
    FitqFamily family;
    int V;           // values per trellis step (16, 8, or 4)
    int L;           // circular window state width in bits (32 or 24)
    int kS_c;        // coarse bits per step
    int f_bits;      // planar fine bits per lane (0..4)
    int kS;          // total bits per step = kS_c + V * f_bits
    uint32_t sc;     // coarse multiplier (1, 3, or 4)
    uint32_t delta;  // fine multiplier (0, 4, 7, or 8)
    int W;           // uint32 words per 256-value tile
    float centre;    // exact mathematical centre (e.g. 1.5f .. 120.0f)
    uint32_t default_unit_u32; // informative default FP32 bits
    bool xor_s8;     // true iff max q > 127 (fq5, fq5p5, fq6 -> q ^ 0x80)
    float centre_s8; // centre - (xor_s8 ? 128.0f : 0.0f)
};

const FitqCodeSpec* fitq_code_spec(FitqCode code);
const FitqCodeSpec* fitq_code_spec_by_name(const std::string& name);
bool fitq_is_legacy_v1_code(const std::string& name);
bool fitq_is_retired_kind(const std::string& name);
FitqKind fitq_kind_from_name(const std::string& name);
FitqExactDType fitq_exact_dtype_from_name(const std::string& name);
const char* fitq_exact_dtype_to_name(FitqExactDType dt);
size_t fitq_exact_dtype_size(FitqExactDType dt);

// Normative FP16 bits -> FP32 (exact including subnormals).
float fitq_f16_to_f32(uint16_t h);
bool fitq_f16_is_finite_nonzero(uint16_t h);
bool fitq_f32_is_finite_normal(float f);

// Ring/row word counts and pad-bit validation (FORMAT.md §3).
void fitq_ring_word_counts(const FitqCodeSpec& spec, int n_steps, int& w_c, int& w_f);
int fitq_row_words(const FitqCodeSpec& spec, int d);
int fitq_check_pad_bits(const FitqCodeSpec& spec, const uint32_t* w, int nvals);

// Normative CPU decoders (FORMAT.md §2 & §3).
void fitq_decode_ring(const FitqCodeSpec& spec, const uint32_t* w, int nvals, uint8_t* q_out);
void fitq_decode_tile(const FitqCodeSpec& spec, const uint32_t* w, uint8_t q_out[256]);
float fitq_packed_weight_f32(const FitqCodeSpec& spec, uint8_t q, float unit, float s_row);

// Normative block-A8 FP32 ties-to-even quantization (FORMAT.md §4).
// Partitions x_rot[0..K-1] into blocks of size b_a8 = min(a8_block_size, largest_pow2_divisor(K)).
// If a8_block_size <= 0, uses whole-token A8 (1 block of size K).
int fitq_effective_a8_block_size(int K, int a8_block_size);
void fitq_quantize_a8_block(
    const float* x_rot, int K, int b_a8,
    int8_t* a_out, float* scale_out, int32_t* block_sum_out = nullptr);

// Normative Sylvester Hadamard transform (in-place on blocks of size b in fp64).
void fitq_hadamard_blocks_f64(double* vec, size_t len, size_t block_size);
void fitq_apply_signs_f64(double* vec, size_t len, const uint32_t* sign_bits);

// Canonical JSON encoder (ASCII, sorted keys, no whitespace) & normative float-free v2 weights_sha256.
std::string fitq_canonical_json(const Json& v);
std::string fitq_logical_weights_sha256_v2(
    const Json& tensor_sha256_obj,
    const Json& tensors_obj);

// ============================================================================
// FITQ 2.0 Container Metadata & Tensor Records (FORMAT.md §1)
// ============================================================================
struct FitqPartFileSlice {
    std::string path;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

struct FitqShardMeta {
    std::string file;
    uint64_t bytes = 0;
    uint64_t data_offset = 0;
    std::string sha256;
    std::string group;
};

struct FitqPart {
    std::string st_name; // safetensors tensor name inside shard
    uint64_t offset = 0; // byte offset relative to shard data_base_offset
    uint64_t nbytes = 0;
};

struct FitqRecord {
    std::string name;
    std::string kind_str;
    FitqKind kind = FitqKind::UNKNOWN;
    int64_t layer = -1;
    std::string role;
    std::vector<int64_t> shape;
    int shard = 0;
    std::unordered_map<std::string, FitqPart> parts;

    // Kind-specific metadata
    std::string code_str;
    FitqCode code = FitqCode::UNKNOWN;
    std::string effort;
    std::string tile_order;
    int64_t rot_in = 1;
    int64_t rot_out = 1;
    std::string sign_in;
    float unit = 0.0f;            // stored FP32 unit (packed, packedrow)
    FitqExactDType dtype = FitqExactDType::UNKNOWN; // exact
    int64_t n = 0;                // signs
    int64_t block = 0;            // signs

    bool has_part(const std::string& part_name) const { return parts.count(part_name) > 0; }
    const FitqPart& part(const std::string& part_name) const;
};

struct FitqSourceFileMeta {
    uint64_t bytes = 0;
    std::string sha256;
};

struct FitqNamesMeta {
    std::string embedding;
    std::string experts;
    std::string head;
    std::string layers;
};

struct FitqDrafterMeta {
    bool present = false;
    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256; // optional (pinned)
    bool has_hot_vocab = false;
    int64_t hot_vocab_size = 0;
};

// ============================================================================
// Zero-copy FITQ 2.0 Sharded Safetensors Reader
// ============================================================================
class FitqFile {
public:
    FitqFile() = default;
    ~FitqFile() { close(); }

    FitqFile(const FitqFile&) = delete;
    FitqFile& operator=(const FitqFile&) = delete;
    FitqFile(FitqFile&&) = delete;
    FitqFile& operator=(FitqFile&&) = delete;

    // Open a FITQ 2.0 checkpoint directory or fitq_manifest.json path.
    // Validates manifest JSON, version == 2, tile_order == "input_major", meta.signature,
    // meta.weights_sha256, meta.required_features, shard alignment, and every tensor record.
    // When verify_sha256 == true, also verifies every shard sha256 and every meta.tensor_sha256.
    // When allow_partial == false (default), refuses non-null meta.partial or meta.trim.
    void open(const std::string& path_or_dir, bool verify_sha256 = false, bool allow_partial = false);
    void close();

    const std::string& dir() const { return dir_; }
    const std::string& manifest_path() const { return manifest_path_; }
    int version() const { return version_; }
    const std::string& snapshot() const { return snapshot_; }
    const std::string& tile_order() const { return tile_order_; }
    int a8_block_size() const { return a8_block_size_; } // 0 means whole-token (meta.a8_block_size == null)
    const std::string& activation_route() const { return activation_route_; }
    const std::string& weights_sha256() const { return weights_sha256_; }
    const std::string& signature_sha256() const { return signature_sha256_; }
    const std::string& model_type() const { return model_type_; }
    const std::string& model_config_sha256() const { return model_config_sha256_; }
    bool is_partial() const { return is_partial_; }
    bool is_trimmed() const { return is_trimmed_; }
    const FitqNamesMeta& names() const { return names_; }
    const FitqDrafterMeta& drafter() const { return drafter_; }
    const std::vector<FitqShardMeta>& shards_meta() const { return shards_meta_; }
    const std::unordered_map<std::string, FitqSourceFileMeta>& source_files() const { return source_files_; }
    const std::unordered_map<std::string, FitqRecord>& records() const { return records_; }
    const std::unordered_map<std::string, std::string>& tensor_sha256() const { return tensor_sha256_; }

    bool has(const std::string& name) const { return records_.count(name) > 0; }
    const FitqRecord& require_known(const std::string& name) const;
    const uint8_t* part_ptr(const FitqRecord& rec, const std::string& part_name) const;
    const uint8_t* part_ptr(const std::string& tensor_name, const std::string& part_name) const;
    // File path + byte offset of a tensor part (remains valid after unmap_shards() for low-RAM streaming).
    FitqPartFileSlice part_file_slice(const FitqRecord& rec, const std::string& part_name) const;
    // Release all shard memory mappings while keeping parsed manifest metadata intact.
    void unmap_shards();

    // Verify a single tensor's sha256 against meta.tensor_sha256.
    void verify_tensor_sha256(const std::string& name) const;
    // Verify a single entry from meta.source_files against the file beside fitq_manifest.json.
    void verify_source_file(const std::string& filename) const;
    // Verify all meta.source_files entries.
    void verify_all_source_files() const;
    // Verify drafter pairing against target metadata (FORMAT.md §5).
    void verify_drafter_compatibility(
        const std::string& target_model_type,
        const std::string& target_config_sha256,
        const std::string& target_weights_sha256) const;

    // Normative CPU decode to original-basis FP32 (for conformance tests & small tensors).
    // Handles input-major [K/16, N/16, W] untiling, pad-bit checks, FP32 s_row / FP16 scale,
    // and FP64 Sylvester Hadamard unrotation.
    std::vector<float> decode_tensor_f32(const std::string& name) const;

private:
    std::string dir_;
    std::string manifest_path_;
    int version_ = 0;
    std::string snapshot_;
    std::string tile_order_;
    int a8_block_size_ = 128;
    std::string activation_route_;
    std::string weights_sha256_;
    std::string signature_sha256_;
    std::string model_type_;
    std::string model_config_sha256_;
    bool is_partial_ = false;
    bool is_trimmed_ = false;
    FitqNamesMeta names_;
    FitqDrafterMeta drafter_;
    std::vector<FitqShardMeta> shards_meta_;
    std::vector<SafetensorsFile> shards_;
    std::unordered_map<std::string, FitqSourceFileMeta> source_files_;
    std::unordered_map<std::string, FitqRecord> records_;
    std::unordered_map<std::string, std::string> tensor_sha256_;
};

// Returns path to fitq_manifest.json if `path_or_dir` is a FITQ 2.0 checkpoint directory
// (or directly points to a fitq_manifest.json file), else empty string.
std::string find_fitq_checkpoint(const std::string& path_or_dir);

} // namespace amperegen
