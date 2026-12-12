#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amperegen {

enum class DType {
    BF16,
    FP16,
    FP32,
    F8_E4M3,
    INT32,
    INT64,
    U8,
    UNKNOWN
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F8_E4M3:
        case DType::U8: return 1;
        case DType::BF16:
        case DType::FP16: return 2;
        case DType::FP32:
        case DType::INT32: return 4;
        case DType::INT64: return 8;
        default: return 0;
    }
}

struct TensorInfo {
    std::string name;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t data_offset_begin = 0; // relative to data section start
    uint64_t data_offset_end = 0;

    uint64_t nbytes() const { return data_offset_end - data_offset_begin; }
    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

// Lightweight zero-dependency mmap safetensors reader.
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& o) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& o) noexcept;

    void open(const std::string& path);
    void close();

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const TensorInfo& info(const std::string& name) const;
    const uint8_t* data_ptr(const std::string& name) const;
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    void* mapped_ = nullptr;
    size_t file_size_ = 0;
    uint64_t data_base_offset_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

// Multi-shard mmap reader supporting model.safetensors.index.json (or single model.safetensors).
class SafetensorsShards {
public:
    SafetensorsShards() = default;
    ~SafetensorsShards() { close(); }

    SafetensorsShards(const SafetensorsShards&) = delete;
    SafetensorsShards& operator=(const SafetensorsShards&) = delete;

    void open_dir(const std::string& model_dir, const std::string& index_filename = "model.safetensors.index.json");
    void close();

    bool has(const std::string& name) const { return tensor_to_shard_.count(name) > 0; }
    const TensorInfo& info(const std::string& name) const;
    const uint8_t* data_ptr(const std::string& name) const;
    size_t num_shards() const { return shards_.size(); }
    size_t num_tensors() const { return tensor_to_shard_.size(); }

private:
    std::vector<SafetensorsFile> shards_;
    std::unordered_map<std::string, size_t> tensor_to_shard_;
};

} // namespace amperegen
