#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_err)); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _st = (call); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[cuBLAS ERROR] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_st); \
        throw std::runtime_error("cuBLAS error " + std::to_string((int)_st)); \
    } \
} while (0)

namespace amperegen {

// Simple static bump-pointer GPU memory arena (128-byte aligned allocations)
class GpuArena {
public:
    GpuArena() = default;
    ~GpuArena() { release(); }

    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    void init(size_t capacity_bytes) {
        release();
        CUDA_CHECK(cudaMalloc(&base_, capacity_bytes));
        capacity_ = capacity_bytes;
        offset_ = 0;
    }

    void release() {
        if (base_) {
            cudaFree(base_);
            base_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
    }

    void reset() { offset_ = 0; }

    void* alloc(size_t bytes, size_t align = 256) {
        size_t aligned = (offset_ + align - 1) & ~(align - 1);
        if (aligned + bytes > capacity_) {
            fprintf(stderr, "[GpuArena OOM] requested %zu bytes (used %zu / %zu)\n",
                    bytes, aligned, capacity_);
            throw std::runtime_error("GpuArena OOM");
        }
        void* ptr = static_cast<uint8_t*>(base_) + aligned;
        offset_ = aligned + bytes;
        return ptr;
    }

    template <typename T>
    T* alloc_typed(size_t count, size_t align = 256) {
        return static_cast<T*>(alloc(count * sizeof(T), align));
    }

    size_t used() const { return offset_; }
    size_t capacity() const { return capacity_; }
    void* base() const { return base_; }

private:
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

inline int gpu_sm_count() {
    static int cached = 0;
    if (cached <= 0) {
        int dev = 0;
        int count = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            count > 0) {
            cached = count;
        } else {
            cached = 70;
        }
    }
    return cached;
}

struct GpuDeviceInfo {
    int index = 0;
    std::string name;
    std::string pci_bus_id;
    std::string uuid;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int mem_bus_width_bits = 0;
    double mem_bandwidth_gbs = 0.0;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    bool has_free_vram = false;
    bool integrated = false; // unified-memory SoC (e.g. RTX Spark N1X / DGX Spark GB10)
    bool supported = false; // sm_80+ required by amperegen kernels
};

inline std::string format_cuda_uuid(const cudaUUID_t& u) {
    const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
    char buf[64];
    snprintf(buf, sizeof(buf),
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
             b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return buf;
}

inline std::vector<GpuDeviceInfo> enumerate_gpus(bool query_free_vram = true, std::string* err_out = nullptr) {
    std::vector<GpuDeviceInfo> gpus;
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        if (err != cudaErrorNoDevice && err_out) {
            *err_out = cudaGetErrorString(err);
        }
        return gpus;
    }
    if (count <= 0) return gpus;

    int prev_dev = -1;
    if (query_free_vram) {
        if (cudaGetDevice(&prev_dev) != cudaSuccess) {
            cudaGetLastError();
            prev_dev = -1;
        }
    }

    gpus.reserve((size_t)count);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        GpuDeviceInfo info;
        info.index = i;
        info.name = prop.name;
        info.cc_major = prop.major;
        info.cc_minor = prop.minor;
        info.sm_count = prop.multiProcessorCount;
        info.mem_bus_width_bits = prop.memoryBusWidth;
        info.total_vram_bytes = prop.totalGlobalMem;
        info.integrated = (prop.integrated != 0);
        info.supported = (prop.major >= 8);
        info.uuid = format_cuda_uuid(prop.uuid);

        char pci_buf[32] = {};
        if (cudaDeviceGetPCIBusId(pci_buf, (int)sizeof(pci_buf), i) == cudaSuccess) {
            info.pci_bus_id = pci_buf;
        } else {
            cudaGetLastError();
        }

        int mem_clk_khz = 0;
        if (cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, i) == cudaSuccess &&
            mem_clk_khz > 0 && prop.memoryBusWidth > 0) {
            info.mem_bandwidth_gbs = 2.0 * (double)mem_clk_khz * 1e3 * ((double)prop.memoryBusWidth / 8.0) / 1e9;
        } else {
            cudaGetLastError();
        }

        if (query_free_vram) {
            size_t free_b = 0, total_b = 0;
            if (cudaSetDevice(i) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                info.free_vram_bytes = free_b;
                if (total_b > 0) info.total_vram_bytes = total_b;
                info.has_free_vram = true;
            } else {
                cudaGetLastError();
            }
        }
        gpus.push_back(std::move(info));
    }

    if (query_free_vram && prev_dev >= 0) {
        if (cudaSetDevice(prev_dev) != cudaSuccess) cudaGetLastError();
    }
    return gpus;
}

inline int print_identified_gpus(FILE* out = stdout) {
    int drv_ver = 0, rt_ver = 0;
    if (cudaDriverGetVersion(&drv_ver) != cudaSuccess) { cudaGetLastError(); drv_ver = 0; }
    if (cudaRuntimeGetVersion(&rt_ver) != cudaSuccess) { cudaGetLastError(); rt_ver = 0; }

    if (drv_ver > 0 && rt_ver > 0 && drv_ver < rt_ver) {
        fprintf(stderr,
                "CUDA error querying GPUs: installed NVIDIA driver supports CUDA %d.%d, "
                "but this amperegen build requires CUDA %d.%d. Please update your NVIDIA GPU driver.\n",
                drv_ver / 1000, (drv_ver % 1000) / 10,
                rt_ver / 1000, (rt_ver % 1000) / 10);
        fflush(stderr);
        return 1;
    }

    const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
    std::string err;
    auto gpus = enumerate_gpus(/*query_free_vram=*/true, &err);

    if (!err.empty()) {
        fprintf(stderr, "CUDA error querying GPUs [driver %d.%d / runtime %d.%d]: %s\n",
                drv_ver / 1000, (drv_ver % 1000) / 10,
                rt_ver / 1000, (rt_ver % 1000) / 10,
                err.c_str());
        fflush(stderr);
        return 1;
    }

    fprintf(out, "Identified CUDA GPUs (%zu) [driver %d.%d / runtime %d.%d]",
            gpus.size(), drv_ver / 1000, (drv_ver % 1000) / 10,
            rt_ver / 1000, (rt_ver % 1000) / 10);
    if (vis && vis[0]) {
        fprintf(out, " (CUDA_VISIBLE_DEVICES=%s)", vis);
    }
    fprintf(out, ":\n");

    if (gpus.empty()) {
        fprintf(out, "  (none detected)\n");
        fflush(out);
        return 0;
    }

    for (const auto& g : gpus) {
        double tot_gib = (double)g.total_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(out, "  [%d] %s | sm_%d%d (%s) | %d SMs | ",
                g.index, g.name.c_str(), g.cc_major, g.cc_minor,
                g.supported ? "supported" : "unsupported, requires sm_80+",
                g.sm_count);
        if (g.has_free_vram) {
            double free_gib = (double)g.free_vram_bytes / (1024.0 * 1024.0 * 1024.0);
            fprintf(out, "%.2f / %.2f GiB %sfree", free_gib, tot_gib, g.integrated ? "unified " : "");
        } else {
            fprintf(out, "%.2f GiB %s", tot_gib, g.integrated ? "unified RAM" : "VRAM");
        }
        if (g.mem_bandwidth_gbs > 0.0) {
            fprintf(out, " | %.0f GB/s (%d-bit)", g.mem_bandwidth_gbs, g.mem_bus_width_bits);
        }
        if (!g.pci_bus_id.empty()) {
            fprintf(out, " | PCI %s", g.pci_bus_id.c_str());
        }
        fprintf(out, "\n      UUID: %s\n", g.uuid.c_str());
    }
    fflush(out);
    return 0;
}

struct CudaContext {
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    void* cublas_workspace = nullptr;
    size_t cublas_workspace_bytes = 32 * 1024 * 1024; // 32 MB
    int sm_count = 70;
    int cc_major = 8;
    int cc_minor = 0;
    size_t total_vram_bytes = 0;

    void init() {
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        sm_count = prop.multiProcessorCount;
        cc_major = prop.major;
        cc_minor = prop.minor;
        total_vram_bytes = prop.totalGlobalMem;
        fprintf(stderr, "[cuda] GPU: %s (sm_%d%d, %d SMs, %.2f GiB %s)\n",
                prop.name, cc_major, cc_minor, sm_count,
                (double)total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                prop.integrated ? "unified RAM" : "VRAM");
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
        CUDA_CHECK(cudaMalloc(&cublas_workspace, cublas_workspace_bytes));
        CUBLAS_CHECK(cublasSetWorkspace(cublas, cublas_workspace, cublas_workspace_bytes));
    }

    void destroy() {
        if (cublas_workspace) { cudaFree(cublas_workspace); cublas_workspace = nullptr; }
        if (cublas_lt) { cublasLtDestroy(cublas_lt); cublas_lt = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (aux_stream) { cudaStreamDestroy(aux_stream); aux_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

} // namespace amperegen
