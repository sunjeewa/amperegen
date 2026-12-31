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

struct L2PinState {
    size_t l2_bytes = 0;
    size_t max_persist_bytes = 0;
    size_t max_window_bytes = 0;
    size_t reserved_persist_bytes = 0;
    bool supported = false; // true when opted in, L2 >= 48 MiB, and persisting L2 > 0
};

// Persistent L2 cache pinning is OPT-IN (AMPEREGEN_L2_PIN=1/on/true). Reserving a large L2 set-aside
// by default starves weights/activations of untouched kernels (measured on RTX 5090: HC +17%,
// MoE route +26%, GDN out +23% with a 50% set-aside), so the out-of-the-box default is off.
inline bool l2_pin_env_enabled() {
    if (const char* env = std::getenv("AMPEREGEN_L2_PIN")) {
        const std::string v(env);
        return v == "1" || v == "on" || v == "ON" || v == "true" || v == "TRUE";
    }
    return false;
}

inline L2PinState& l2_pin_cached_state() {
    static L2PinState state{};
    return state;
}

inline bool& l2_pin_initialized_flag() {
    static bool initialized = false;
    return initialized;
}

// Query & reserve persistent L2 cache capacity on GPUs with >= 48 MiB L2 (e.g. RTX 4090 72 MiB,
// RTX 5090 96 MiB, H100 50 MiB, B200 126 MiB). Safe no-op on smaller L2 GPUs (e.g. 40 MiB A100/CMP 170HX)
// and unless opted in via AMPEREGEN_L2_PIN=on (or force_enable=true for tests/tools).
// Default set-aside is 25% of L2 (capped by the device max). Must be called outside CUDA graph capture.
inline L2PinState configure_l2_persisting_cache(
    size_t requested_bytes = 0,
    bool log_once = true,
    bool force_enable = false
) {
    static bool logged = false;
    if (!force_enable && !l2_pin_env_enabled()) {
        return L2PinState{};
    }

    L2PinState& cached = l2_pin_cached_state();
    bool& initialized = l2_pin_initialized_flag();
    if (!initialized) {
        cached = L2PinState{};
        int dev = 0;
        int l2_sz = 0, max_persist = 0, max_win = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2_sz, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) == cudaSuccess) {
            cached.l2_bytes = (l2_sz > 0) ? (size_t)l2_sz : 0;
            cached.max_persist_bytes = (max_persist > 0) ? (size_t)max_persist : 0;
            cached.max_window_bytes = (max_win > 0) ? (size_t)max_win : 0;
            constexpr size_t MIN_L2_BYTES = 48ULL * 1024 * 1024;
            if (cached.l2_bytes >= MIN_L2_BYTES &&
                cached.max_persist_bytes > 0 &&
                cached.max_window_bytes > 0) {
                size_t target = (requested_bytes > 0) ? requested_bytes : (cached.l2_bytes / 4);
                if (target > cached.max_persist_bytes) target = cached.max_persist_bytes;
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target) == cudaSuccess) {
                    cached.reserved_persist_bytes = target;
                    cached.supported = true;
                } else {
                    cudaGetLastError();
                }
            }
        } else {
            cudaGetLastError();
        }
        initialized = true;
    }

    if (cached.supported && log_once && !logged) {
        logged = true;
        fprintf(stderr, "[cuda] Persistent L2 cache pinning enabled: %.1f MiB reserved / %.1f MiB L2 (max window %.1f MiB)\n",
                (double)cached.reserved_persist_bytes / (1024.0 * 1024.0),
                (double)cached.l2_bytes / (1024.0 * 1024.0),
                (double)cached.max_window_bytes / (1024.0 * 1024.0));
    }
    return cached;
}

// Pin a contiguous device memory window in persistent L2 cache for all subsequent launches on `stream`.
// Must be called outside CUDA graph capture (graph launches automatically inherit the stream's L2 policy
// or persist set-aside lines across decode steps). Gracefully no-ops when not opted in, on <48 MiB L2 GPUs,
// or during capture.
inline bool pin_l2_window(
    cudaStream_t stream,
    const void* base_ptr,
    size_t num_bytes,
    float hit_ratio = 1.0f,
    const char* label = nullptr,
    bool force_enable = false
) {
    if (!stream || !base_ptr || num_bytes == 0) return false;
    L2PinState st = configure_l2_persisting_cache(0, true, force_enable);
    if (!st.supported || st.reserved_persist_bytes == 0) return false;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }

    size_t win_bytes = num_bytes;
    if (win_bytes > st.max_window_bytes) win_bytes = st.max_window_bytes;
    float hr = hit_ratio;
    if (hr < 0.0f) hr = 0.0f;
    if (hr > 1.0f) hr = 1.0f;
    // Cap hitRatio so win_bytes * hr <= reserved_persist_bytes (prevents L2 set-aside thrashing).
    if ((double)win_bytes * (double)hr > (double)st.reserved_persist_bytes) {
        hr = (float)((double)st.reserved_persist_bytes / (double)win_bytes);
        if (hr < 0.05f) hr = 0.05f;
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio = hr;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (label) {
        fprintf(stderr, "[cuda] L2 pinned %s: %.1f MiB window (hitRatio=%.2f)\n",
                label, (double)win_bytes / (1024.0 * 1024.0), hr);
    }
    return true;
}

inline void reset_l2_window(cudaStream_t stream) {
    if (!stream) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        cudaGetLastError();
    }
}

// Release the persisting L2 set-aside (limit -> 0, flush persisting lines) and forget the cached state,
// so a later configure_l2_persisting_cache() re-queries from scratch. Must be called outside capture.
inline void release_l2_persisting_cache() {
    L2PinState& cached = l2_pin_cached_state();
    if (cached.supported) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess) cudaGetLastError();
        if (cudaCtxResetPersistingL2Cache() != cudaSuccess) cudaGetLastError();
    }
    cached = L2PinState{};
    l2_pin_initialized_flag() = false;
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
    size_t l2_cache_bytes = 0;

    void init() {
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        sm_count = prop.multiProcessorCount;
        cc_major = prop.major;
        cc_minor = prop.minor;
        total_vram_bytes = prop.totalGlobalMem;
        l2_cache_bytes = (prop.l2CacheSize > 0) ? (size_t)prop.l2CacheSize : 0;
        fprintf(stderr, "[cuda] GPU: %s (sm_%d%d, %d SMs, %.0f MiB L2, %.2f GiB %s)\n",
                prop.name, cc_major, cc_minor, sm_count,
                (double)l2_cache_bytes / (1024.0 * 1024.0),
                (double)total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                prop.integrated ? "unified RAM" : "VRAM");
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
        CUDA_CHECK(cudaMalloc(&cublas_workspace, cublas_workspace_bytes));
        CUBLAS_CHECK(cublasSetWorkspace(cublas, cublas_workspace, cublas_workspace_bytes));
        configure_l2_persisting_cache();
    }

    void destroy() {
        // Only touch the stream access-policy window when pinning was actually configured.
        if (stream && l2_pin_cached_state().supported) reset_l2_window(stream);
        if (cublas_workspace) { cudaFree(cublas_workspace); cublas_workspace = nullptr; }
        if (cublas_lt) { cublasLtDestroy(cublas_lt); cublas_lt = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (aux_stream) { cudaStreamDestroy(aux_stream); aux_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

} // namespace amperegen
