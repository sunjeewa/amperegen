#include "loader/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace amperegen {

namespace {

// Minimal strict JSON parser specifically for safetensors headers.
struct JsonCursor {
    const char* s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r'))
            ++pos;
    }

    char peek() {
        skip_ws();
        if (pos >= len) throw std::runtime_error("Unexpected EOF in safetensors JSON");
        return s[pos];
    }

    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' in safetensors JSON");
        }
        ++pos;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= len) throw std::runtime_error("Truncated escape in JSON");
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string in safetensors JSON");
    }

    uint64_t parse_uint() {
        skip_ws();
        if (pos >= len || !std::isdigit((unsigned char)s[pos]))
            throw std::runtime_error("Expected uint in safetensors JSON");
        uint64_t val = 0;
        while (pos < len && std::isdigit((unsigned char)s[pos])) {
            val = val * 10 + (uint64_t)(s[pos++] - '0');
        }
        return val;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos;
            if (peek() == '}') { ++pos; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { ++pos; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            ++pos;
            if (peek() == ']') { ++pos; return; }
            while (true) {
                skip_value();
                if (peek() == ',') { ++pos; continue; }
                expect(']');
                break;
            }
        } else {
            while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   !std::isspace((unsigned char)s[pos])) {
                ++pos;
            }
        }
    }
};

DType parse_dtype(const std::string& d) {
    if (d == "BOOL") return DType::BOOL;
    if (d == "BF16") return DType::BF16;
    if (d == "F16") return DType::FP16;
    if (d == "F32") return DType::FP32;
    if (d == "F64") return DType::FP64;
    if (d == "F8_E4M3") return DType::F8_E4M3;
    if (d == "F8_E5M2") return DType::F8_E5M2;
    if (d == "I8") return DType::INT8;
    if (d == "U8") return DType::U8;
    if (d == "I16") return DType::INT16;
    if (d == "U16") return DType::U16;
    if (d == "I32") return DType::INT32;
    if (d == "U32") return DType::U32;
    if (d == "I64") return DType::INT64;
    if (d == "U64") return DType::U64;
    return DType::UNKNOWN;
}

} // namespace

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& o) noexcept
    : path_(std::move(o.path_)),
#ifdef _WIN32
      file_handle_(o.file_handle_),
      map_handle_(o.map_handle_),
#else
      fd_(o.fd_),
#endif
      mapped_(o.mapped_),
      file_size_(o.file_size_),
      data_base_offset_(o.data_base_offset_),
      tensors_(std::move(o.tensors_)) {
#ifdef _WIN32
    o.file_handle_ = nullptr;
    o.map_handle_ = nullptr;
#else
    o.fd_ = -1;
#endif
    o.mapped_ = nullptr;
    o.file_size_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& o) noexcept {
    if (this != &o) {
        close();
        path_ = std::move(o.path_);
#ifdef _WIN32
        file_handle_ = o.file_handle_;
        map_handle_ = o.map_handle_;
        o.file_handle_ = nullptr;
        o.map_handle_ = nullptr;
#else
        fd_ = o.fd_;
        o.fd_ = -1;
#endif
        mapped_ = o.mapped_;
        file_size_ = o.file_size_;
        data_base_offset_ = o.data_base_offset_;
        tensors_ = std::move(o.tensors_);
        o.mapped_ = nullptr;
        o.file_size_ = 0;
    }
    return *this;
}

void SafetensorsFile::open(const std::string& path) {
    close();
    path_ = path;
#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open safetensors file: " + path);
    }
    file_handle_ = fh;
    LARGE_INTEGER li {};
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 0) {
        close();
        throw std::runtime_error("GetFileSizeEx failed on: " + path);
    }
    file_size_ = static_cast<size_t>(li.QuadPart);
    if (file_size_ < 8) {
        close();
        throw std::runtime_error("Safetensors file too small: " + path);
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        close();
        throw std::runtime_error("CreateFileMappingA failed on: " + path);
    }
    map_handle_ = mh;
    mapped_ = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!mapped_) {
        close();
        throw std::runtime_error("MapViewOfFile failed on: " + path);
    }
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open safetensors file: " + path);
    }
    struct stat st {};
    if (fstat(fd_, &st) != 0) {
        close();
        throw std::runtime_error("fstat failed on: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    if (file_size_ < 8) {
        close();
        throw std::runtime_error("Safetensors file too small: " + path);
    }
    mapped_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        mapped_ = nullptr;
        close();
        throw std::runtime_error("mmap failed on: " + path);
    }
    madvise(mapped_, file_size_, MADV_SEQUENTIAL);
#endif

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped_, sizeof(uint64_t));
    if (8 + hdr_len > file_size_) {
        close();
        throw std::runtime_error("Corrupt safetensors header length in: " + path);
    }
    data_base_offset_ = 8 + hdr_len;

    JsonCursor cur{static_cast<const char*>(mapped_) + 8, static_cast<size_t>(hdr_len), 0};
    cur.expect('{');
    if (cur.peek() != '}') {
        while (true) {
            std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "__metadata__") {
                cur.skip_value();
            } else {
                TensorInfo ti;
                ti.name = key;
                cur.expect('{');
                if (cur.peek() != '}') {
                    while (true) {
                        std::string field = cur.parse_string();
                        cur.expect(':');
                        if (field == "dtype") {
                            ti.dtype_str = cur.parse_string();
                            ti.dtype = parse_dtype(ti.dtype_str);
                        } else if (field == "shape") {
                            cur.expect('[');
                            if (cur.peek() != ']') {
                                while (true) {
                                    ti.shape.push_back((int64_t)cur.parse_uint());
                                    if (cur.peek() == ',') { ++cur.pos; continue; }
                                    break;
                                }
                            }
                            cur.expect(']');
                        } else if (field == "data_offsets") {
                            cur.expect('[');
                            ti.data_offset_begin = cur.parse_uint();
                            cur.expect(',');
                            ti.data_offset_end = cur.parse_uint();
                            cur.expect(']');
                        } else {
                            cur.skip_value();
                        }
                        if (cur.peek() == ',') { ++cur.pos; continue; }
                        break;
                    }
                }
                cur.expect('}');
                tensors_.emplace(std::move(key), std::move(ti));
            }
            if (cur.peek() == ',') { ++cur.pos; continue; }
            break;
        }
    }
    cur.expect('}');
}

void SafetensorsFile::close() {
#ifdef _WIN32
    if (mapped_) {
        UnmapViewOfFile(mapped_);
        mapped_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_) {
        munmap(mapped_, file_size_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    file_size_ = 0;
    data_base_offset_ = 0;
    tensors_.clear();
}

const TensorInfo& SafetensorsFile::info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Tensor not found in " + path_ + ": " + name);
    }
    return it->second;
}

const uint8_t* SafetensorsFile::data_ptr(const std::string& name) const {
    const auto& ti = info(name);
    return static_cast<const uint8_t*>(mapped_) + data_base_offset_ + ti.data_offset_begin;
}

void SafetensorsShards::open_dir(const std::string& model_dir, const std::string& index_filename) {
    close();
    std::string sep = (!model_dir.empty() && (model_dir.back() == '/' || model_dir.back() == '\\')) ? "" : "/";
    std::string idx_path = model_dir + sep + index_filename;
    std::vector<std::string> shard_paths;

    std::ifstream ifs(idx_path, std::ios::binary | std::ios::ate);
    if (ifs) {
        std::streamsize sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::string raw(static_cast<size_t>(sz), '\0');
        if (sz > 0) ifs.read(raw.data(), sz);

        // Parse top-level JSON and collect unique shard filenames from "weight_map"
        JsonCursor cur{raw.data(), raw.size(), 0};
        std::set<std::string> unique_files;
        cur.expect('{');
        if (cur.peek() != '}') {
            while (true) {
                std::string k = cur.parse_string();
                cur.expect(':');
                if (k == "weight_map") {
                    cur.expect('{');
                    if (cur.peek() != '}') {
                        while (true) {
                            (void)cur.parse_string();
                            cur.expect(':');
                            unique_files.insert(cur.parse_string());
                            if (cur.peek() == ',') { ++cur.pos; continue; }
                            break;
                        }
                    }
                    cur.expect('}');
                } else {
                    cur.skip_value();
                }
                if (cur.peek() == ',') { ++cur.pos; continue; }
                break;
            }
        }
        for (const auto& fn : unique_files) {
            shard_paths.push_back(model_dir + sep + fn);
        }
    } else {
        std::string single = model_dir + sep + "model.safetensors";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(single, ec)) {
            throw std::runtime_error("Missing " + idx_path + " and " + single);
        }
        shard_paths.push_back(single);
    }

    if (shard_paths.empty()) {
        throw std::runtime_error("No safetensors shards found in " + model_dir);
    }

    shards_.resize(shard_paths.size());
    std::vector<std::exception_ptr> errs(shard_paths.size(), nullptr);
    std::vector<std::thread> workers;
    workers.reserve(shard_paths.size());
    for (size_t i = 0; i < shard_paths.size(); ++i) {
        workers.emplace_back([&, i]() {
            try {
                shards_[i].open(shard_paths[i]);
            } catch (...) {
                errs[i] = std::current_exception();
            }
        });
    }
    for (auto& w : workers) w.join();
    for (auto& ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }

    size_t total_t = 0;
    for (const auto& sh : shards_) total_t += sh.tensors().size();
    tensor_to_shard_.reserve(total_t * 2);
    for (size_t i = 0; i < shards_.size(); ++i) {
        for (const auto& kv : shards_[i].tensors()) {
            tensor_to_shard_[kv.first] = i;
        }
    }
}

void SafetensorsShards::close() {
    tensor_to_shard_.clear();
    shards_.clear();
}

const TensorInfo& SafetensorsShards::info(const std::string& name) const {
    auto it = tensor_to_shard_.find(name);
    if (it == tensor_to_shard_.end()) {
        throw std::runtime_error("Tensor not found across shards: " + name);
    }
    return shards_[it->second].info(name);
}

const uint8_t* SafetensorsShards::data_ptr(const std::string& name) const {
    auto it = tensor_to_shard_.find(name);
    if (it == tensor_to_shard_.end()) {
        throw std::runtime_error("Tensor not found across shards: " + name);
    }
    return shards_[it->second].data_ptr(name);
}

} // namespace amperegen
