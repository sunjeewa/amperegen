#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace amperegen {

struct GpuTelemetrySample {
    bool available = false;
    double power_w = -1.0;
    double power_limit_w = -1.0;
    int temp_c = -1;
    int fan_pct = -1;       // -1 on passively cooled cards (e.g. CMP 170HX)
    int gpu_util_pct = -1;
    int mem_util_pct = -1;
    int sm_clock_mhz = -1;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
};

// Zero-dependency runtime NVML telemetry monitor (loads driver-bundled libnvidia-ml / nvml.dll).
// Gracefully degrades to available=false if NVML is absent or a specific sensor is unsupported.
class NvmlMonitor {
public:
    NvmlMonitor() = default;
    ~NvmlMonitor() { shutdown(); }

    NvmlMonitor(const NvmlMonitor&) = delete;
    NvmlMonitor& operator=(const NvmlMonitor&) = delete;

    bool init(const std::string& pci_bus_id) {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();

#ifdef _WIN32
        lib_ = static_cast<void*>(LoadLibraryA("nvml.dll"));
        if (!lib_) {
            lib_ = static_cast<void*>(LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"));
        }
#else
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) lib_ = dlopen("libnvidia-ml.so", RTLD_LAZY);
#endif
        if (!lib_) return false;

        fn_init_ = load_sym<FnInit>("nvmlInit_v2");
        if (!fn_init_) fn_init_ = load_sym<FnInit>("nvmlInit");
        fn_shutdown_ = load_sym<FnShutdown>("nvmlShutdown");
        fn_get_by_pci_ = load_sym<FnGetByPci>("nvmlDeviceGetHandleByPciBusId_v2");
        if (!fn_get_by_pci_) fn_get_by_pci_ = load_sym<FnGetByPci>("nvmlDeviceGetHandleByPciBusId");
        fn_get_by_idx_ = load_sym<FnGetByIdx>("nvmlDeviceGetHandleByIndex_v2");
        if (!fn_get_by_idx_) fn_get_by_idx_ = load_sym<FnGetByIdx>("nvmlDeviceGetHandleByIndex");
        fn_power_ = load_sym<FnUint>("nvmlDeviceGetPowerUsage");
        fn_power_limit_ = load_sym<FnUint>("nvmlDeviceGetPowerManagementLimit");
        fn_temp_ = load_sym<FnSensorUint>("nvmlDeviceGetTemperature");
        fn_fan_ = load_sym<FnUint>("nvmlDeviceGetFanSpeed");
        fn_util_ = load_sym<FnUtil>("nvmlDeviceGetUtilizationRates");
        fn_clock_ = load_sym<FnSensorUint>("nvmlDeviceGetClockInfo");
        fn_mem_ = load_sym<FnMem>("nvmlDeviceGetMemoryInfo");

        if (!fn_init_ || !fn_shutdown_) {
            shutdown_locked();
            return false;
        }
        if (fn_init_() != 0) {
            shutdown_locked();
            return false;
        }
        inited_ = true;

        void* dev = nullptr;
        if (!pci_bus_id.empty() && fn_get_by_pci_ && fn_get_by_pci_(pci_bus_id.c_str(), &dev) == 0 && dev) {
            dev_ = dev;
        } else if (fn_get_by_idx_ && fn_get_by_idx_(0, &dev) == 0 && dev) {
            dev_ = dev;
        }
        if (!dev_) {
            shutdown_locked();
            return false;
        }
        has_cache_ = false;
        return true;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    GpuTelemetrySample sample() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!dev_) return {};

        auto now = std::chrono::steady_clock::now();
        if (has_cache_ &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sample_time_).count() < 400) {
            return cached_;
        }

        GpuTelemetrySample s;
        s.available = true;

        unsigned int val = 0;
        if (fn_power_ && fn_power_(dev_, &val) == 0) {
            s.power_w = static_cast<double>(val) / 1000.0;
        }
        if (fn_power_limit_ && fn_power_limit_(dev_, &val) == 0) {
            s.power_limit_w = static_cast<double>(val) / 1000.0;
        }
        if (fn_temp_ && fn_temp_(dev_, /*NVML_TEMPERATURE_GPU=*/0u, &val) == 0) {
            s.temp_c = static_cast<int>(val);
        }
        if (fn_fan_ && fn_fan_(dev_, &val) == 0) {
            s.fan_pct = static_cast<int>(val);
        }
        NvmlUtilization u{};
        if (fn_util_ && fn_util_(dev_, &u) == 0) {
            s.gpu_util_pct = static_cast<int>(u.gpu);
            s.mem_util_pct = static_cast<int>(u.memory);
        }
        if (fn_clock_ && fn_clock_(dev_, /*NVML_CLOCK_SM=*/1u, &val) == 0) {
            s.sm_clock_mhz = static_cast<int>(val);
        }
        NvmlMemory m{};
        if (fn_mem_ && fn_mem_(dev_, &m) == 0) {
            s.vram_used_bytes = static_cast<uint64_t>(m.used);
            s.vram_total_bytes = static_cast<uint64_t>(m.total);
        }

        cached_ = s;
        last_sample_time_ = now;
        has_cache_ = true;
        return s;
    }

private:
    struct NvmlUtilization {
        unsigned int gpu;
        unsigned int memory;
    };
    struct NvmlMemory {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };

    using FnInit = int (*)();
    using FnShutdown = int (*)();
    using FnGetByPci = int (*)(const char*, void**);
    using FnGetByIdx = int (*)(unsigned int, void**);
    using FnUint = int (*)(void*, unsigned int*);
    using FnSensorUint = int (*)(void*, unsigned int, unsigned int*);
    using FnUtil = int (*)(void*, NvmlUtilization*);
    using FnMem = int (*)(void*, NvmlMemory*);

    template <typename T>
    T load_sym(const char* name) const {
#ifdef _WIN32
        return reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(lib_), name));
#else
        return reinterpret_cast<T>(dlsym(lib_, name));
#endif
    }

    void shutdown_locked() {
        if (inited_ && fn_shutdown_) {
            fn_shutdown_();
        }
        inited_ = false;
        dev_ = nullptr;
        has_cache_ = false;
        if (lib_) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(lib_));
#else
            dlclose(lib_);
#endif
            lib_ = nullptr;
        }
        fn_init_ = nullptr;
        fn_shutdown_ = nullptr;
        fn_get_by_pci_ = nullptr;
        fn_get_by_idx_ = nullptr;
        fn_power_ = nullptr;
        fn_power_limit_ = nullptr;
        fn_temp_ = nullptr;
        fn_fan_ = nullptr;
        fn_util_ = nullptr;
        fn_clock_ = nullptr;
        fn_mem_ = nullptr;
    }

    mutable std::mutex mu_;
    void* lib_ = nullptr;
    void* dev_ = nullptr;
    bool inited_ = false;

    FnInit fn_init_ = nullptr;
    FnShutdown fn_shutdown_ = nullptr;
    FnGetByPci fn_get_by_pci_ = nullptr;
    FnGetByIdx fn_get_by_idx_ = nullptr;
    FnUint fn_power_ = nullptr;
    FnUint fn_power_limit_ = nullptr;
    FnSensorUint fn_temp_ = nullptr;
    FnUint fn_fan_ = nullptr;
    FnUtil fn_util_ = nullptr;
    FnSensorUint fn_clock_ = nullptr;
    FnMem fn_mem_ = nullptr;

    mutable GpuTelemetrySample cached_{};
    mutable std::chrono::steady_clock::time_point last_sample_time_{};
    mutable bool has_cache_ = false;
};

} // namespace amperegen
