#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__APPLE__)
#  include <mach/mach.h>
#  include <sys/sysctl.h>
#else
#  include <dlfcn.h>
#  include <dirent.h>
#endif

struct server_gpu_telemetry {
    int32_t     index          = 0;
    std::string name;
    size_t      vram_total_b   = 0;
    size_t      vram_free_b    = 0;
    size_t      vram_used_b    = 0;
    int32_t     gpu_util_pct   = -1;   // -1 = unavailable
    int32_t     mem_util_pct   = -1;   // -1 = unavailable
    int32_t     temp_c         = -1;   // -1 = unavailable
    double      power_w        = -1.0; // <0 = unavailable
    double      power_limit_w  = -1.0; // <0 = unavailable
    int32_t     sm_clock_mhz   = -1;   // -1 = unavailable
    int32_t     mem_clock_mhz  = -1;   // -1 = unavailable
    int32_t     pcie_gen       = -1;   // -1 = unavailable
    int32_t     pcie_gen_max   = -1;
    int32_t     pcie_width     = -1;
    int32_t     pcie_width_max = -1;
    double      pcie_rx_mb_s   = -1.0; // <0 = unavailable
    double      pcie_tx_mb_s   = -1.0; // <0 = unavailable
    uint64_t    throttle_mask  = 0;
    std::vector<std::string> throttle_reasons;
    std::string driver_version;
    std::string cuda_version;
};

struct server_sys_telemetry {
    uint64_t ram_total_b       = 0;
    uint64_t ram_available_b   = 0;
    uint64_t ram_used_b        = 0;
    uint64_t ram_free_b        = 0;
    uint64_t ram_cached_b      = 0; // OS page cache (Buffers + Cached + SReclaimable)
    uint64_t ram_process_rss_b = 0; // llama-server VmRSS (offloaded experts + prompt cache + runtime)
    uint64_t ram_other_b       = 0; // other processes / kernel
    uint64_t swap_total_b      = 0;
    uint64_t swap_used_b       = 0;
    double   disk_read_mb_s    = -1.0;
    double   disk_write_mb_s   = -1.0;
    double   cpu_util_pct      = -1.0;
    int32_t  cpu_threads       = 0;
    std::vector<double> cpu_core_pct;
    std::vector<server_gpu_telemetry> gpus;
};

namespace server_monitor {

struct nvml_util_t {
    unsigned int gpu;
    unsigned int memory;
};

struct nvml_memory_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct nvml_probe {
    std::mutex init_mtx;
    bool tried = false;
    bool ok    = false;
    int (*init)() = nullptr;
    int (*dev_count)(unsigned int *) = nullptr;
    int (*dev_by_idx)(unsigned int, void **) = nullptr;
    int (*mem_info)(void *, nvml_memory_t *) = nullptr;
    int (*util_rates)(void *, nvml_util_t *) = nullptr;
    int (*temp_get)(void *, int, unsigned int *) = nullptr;
    int (*power_get)(void *, unsigned int *) = nullptr;
    int (*power_limit_get)(void *, unsigned int *) = nullptr;
    int (*pcie_curr_gen)(void *, unsigned int *) = nullptr;
    int (*pcie_max_gen)(void *, unsigned int *) = nullptr;
    int (*pcie_curr_width)(void *, unsigned int *) = nullptr;
    int (*pcie_max_width)(void *, unsigned int *) = nullptr;
    int (*pcie_throughput)(void *, int, unsigned int *) = nullptr;
    int (*clock_info)(void *, int, unsigned int *) = nullptr;
    int (*throttle_get)(void *, unsigned long long *) = nullptr;
    int (*driver_ver_get)(char *, unsigned int) = nullptr;
    int (*cuda_ver_get)(int *) = nullptr;
    std::string cached_driver_ver;
    std::string cached_cuda_ver;

    void ensure_init() {
        std::lock_guard<std::mutex> lock(init_mtx);
        if (tried) {
            return;
        }
        tried = true;
#if defined(_WIN32)
        HMODULE lib = LoadLibraryA("nvml.dll");
        if (!lib) {
            return;
        }
        auto sym = [&](const char * name) -> void * { return (void *) GetProcAddress(lib, name); };
#elif !defined(__APPLE__)
        void * lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib) {
            lib = dlopen("libnvidia-ml.so", RTLD_LAZY);
        }
        if (!lib) {
            return;
        }
        auto sym = [&](const char * name) -> void * { return dlsym(lib, name); };
#else
        return;
#endif
        init       = (int (*)()) sym("nvmlInit_v2");
        if (!init) {
            init = (int (*)()) sym("nvmlInit");
        }
        dev_count       = (int (*)(unsigned int *)) sym("nvmlDeviceGetCount_v2");
        dev_by_idx      = (int (*)(unsigned int, void **)) sym("nvmlDeviceGetHandleByIndex_v2");
        mem_info        = (int (*)(void *, nvml_memory_t *)) sym("nvmlDeviceGetMemoryInfo");
        util_rates      = (int (*)(void *, nvml_util_t *)) sym("nvmlDeviceGetUtilizationRates");
        temp_get        = (int (*)(void *, int, unsigned int *)) sym("nvmlDeviceGetTemperature");
        power_get       = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetPowerUsage");
        power_limit_get = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetPowerManagementLimit");
        pcie_curr_gen   = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetCurrPcieLinkGeneration");
        pcie_max_gen    = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetMaxPcieLinkGeneration");
        pcie_curr_width = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetCurrPcieLinkWidth");
        pcie_max_width  = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetMaxPcieLinkWidth");
        pcie_throughput = (int (*)(void *, int, unsigned int *)) sym("nvmlDeviceGetPcieThroughput");
        clock_info      = (int (*)(void *, int, unsigned int *)) sym("nvmlDeviceGetClockInfo");
        throttle_get    = (int (*)(void *, unsigned long long *)) sym("nvmlDeviceGetCurrentClocksEventReasons");
        if (!throttle_get) {
            throttle_get = (int (*)(void *, unsigned long long *)) sym("nvmlDeviceGetCurrentClocksThrottleReasons");
        }
        driver_ver_get  = (int (*)(char *, unsigned int)) sym("nvmlSystemGetDriverVersion");
        cuda_ver_get    = (int (*)(int *)) sym("nvmlSystemGetCudaDriverVersion_v2");
        if (init && dev_count && dev_by_idx && util_rates && init() == 0) {
            ok = true;
            if (driver_ver_get) {
                char buf[96] = {};
                if (driver_ver_get(buf, sizeof(buf)) == 0) {
                    cached_driver_ver = buf;
                }
            }
            if (cuda_ver_get) {
                int cv = 0;
                if (cuda_ver_get(&cv) == 0 && cv > 0) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%d.%d", cv / 1000, (cv % 1000) / 10);
                    cached_cuda_ver = buf;
                }
            }
        }
    }

    bool query(unsigned int idx, server_gpu_telemetry & g) {
        ensure_init();
        if (!ok) {
            return false;
        }
        void * dev = nullptr;
        if (dev_by_idx(idx, &dev) != 0 || !dev) {
            return false;
        }
        g.driver_version = cached_driver_ver;
        g.cuda_version   = cached_cuda_ver;
        if (mem_info) {
            nvml_memory_t m = {};
            if (mem_info(dev, &m) == 0 && m.total > 0) {
                g.vram_total_b = (uint64_t) m.total;
                g.vram_free_b  = (uint64_t) m.free;
                g.vram_used_b  = (uint64_t) m.used;
            }
        }
        nvml_util_t u = {};
        if (util_rates(dev, &u) == 0) {
            g.gpu_util_pct = (int32_t) u.gpu;
            g.mem_util_pct = (int32_t) u.memory;
        }
        if (temp_get) {
            unsigned int t = 0;
            if (temp_get(dev, 0 /* NVML_TEMPERATURE_GPU */, &t) == 0) {
                g.temp_c = (int32_t) t;
            }
        }
        if (power_get) {
            unsigned int mw = 0;
            if (power_get(dev, &mw) == 0) {
                g.power_w = (double) mw / 1000.0;
            }
        }
        if (power_limit_get) {
            unsigned int mw = 0;
            if (power_limit_get(dev, &mw) == 0) {
                g.power_limit_w = (double) mw / 1000.0;
            }
        }
        if (clock_info) {
            unsigned int mhz = 0;
            if (clock_info(dev, 1 /* NVML_CLOCK_SM */, &mhz) == 0) {
                g.sm_clock_mhz = (int32_t) mhz;
            }
            if (clock_info(dev, 2 /* NVML_CLOCK_MEM */, &mhz) == 0) {
                g.mem_clock_mhz = (int32_t) mhz;
            }
        }
        if (pcie_curr_gen) {
            unsigned int v = 0;
            if (pcie_curr_gen(dev, &v) == 0) {
                g.pcie_gen = (int32_t) v;
            }
        }
        if (pcie_max_gen) {
            unsigned int v = 0;
            if (pcie_max_gen(dev, &v) == 0) {
                g.pcie_gen_max = (int32_t) v;
            }
        }
        if (pcie_curr_width) {
            unsigned int v = 0;
            if (pcie_curr_width(dev, &v) == 0) {
                g.pcie_width = (int32_t) v;
            }
        }
        if (pcie_max_width) {
            unsigned int v = 0;
            if (pcie_max_width(dev, &v) == 0) {
                g.pcie_width_max = (int32_t) v;
            }
        }
        if (pcie_throughput) {
            unsigned int kbps = 0;
            if (pcie_throughput(dev, 1 /* NVML_PCIE_UTIL_RX_BYTES */, &kbps) == 0) {
                g.pcie_rx_mb_s = (double) kbps / 1024.0;
            }
            if (pcie_throughput(dev, 0 /* NVML_PCIE_UTIL_TX_BYTES */, &kbps) == 0) {
                g.pcie_tx_mb_s = (double) kbps / 1024.0;
            }
        }
        if (throttle_get) {
            unsigned long long mask = 0;
            if (throttle_get(dev, &mask) == 0) {
                g.throttle_mask = (uint64_t) mask;
                // Ignore idle (0x1) and applications clock setting (0x2); report active limiting reasons
                if (mask & 0x0004ULL) g.throttle_reasons.push_back("power_cap");
                if (mask & 0x0008ULL) g.throttle_reasons.push_back("hw_slowdown");
                if (mask & 0x0010ULL) g.throttle_reasons.push_back("sync_boost");
                if (mask & 0x0020ULL) g.throttle_reasons.push_back("sw_thermal");
                if (mask & 0x0040ULL) g.throttle_reasons.push_back("hw_thermal");
                if (mask & 0x0080ULL) g.throttle_reasons.push_back("hw_power_brake");
            }
        }
        return true;
    }
};

inline double sample_cpu_util_pct(std::vector<double> * out_cores = nullptr) {
#if !defined(_WIN32) && !defined(__APPLE__)
    static std::mutex mtx;
    static bool     has_prev   = false;
    static uint64_t prev_total = 0;
    static uint64_t prev_idle  = 0;
    static double   last_pct   = -1.0;
    static std::vector<uint64_t> prev_c_total;
    static std::vector<uint64_t> prev_c_idle;
    static std::vector<double>   last_c_pct;

    std::ifstream f("/proc/stat");
    std::string line;
    if (!std::getline(f, line) || line.rfind("cpu ", 0) != 0) {
        if (out_cores) *out_cores = last_c_pct;
        return last_pct;
    }
    auto parse_cpu = [](const std::string & ln, uint64_t & tot, uint64_t & idl) -> bool {
        const char * p = std::strchr(ln.c_str(), ' ');
        if (!p) return false;
        unsigned long long user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (std::sscanf(p, " %llu %llu %llu %llu %llu %llu %llu %llu",
                        &user, &nice, &sys, &idle, &iowait, &irq, &softirq, &steal) < 4) {
            return false;
        }
        idl = (uint64_t) idle + (uint64_t) iowait;
        tot = (uint64_t) user + nice + sys + idle + iowait + irq + softirq + steal;
        return true;
    };

    uint64_t total = 0, idle_all = 0;
    parse_cpu(line, total, idle_all);

    std::vector<uint64_t> cur_c_total;
    std::vector<uint64_t> cur_c_idle;
    while (std::getline(f, line)) {
        if (line.size() >= 4 && line.rfind("cpu", 0) == 0 && line[3] >= '0' && line[3] <= '9') {
            uint64_t ct = 0, ci = 0;
            if (parse_cpu(line, ct, ci)) {
                cur_c_total.push_back(ct);
                cur_c_idle.push_back(ci);
            }
        } else {
            break;
        }
    }

    std::lock_guard<std::mutex> lock(mtx);
    if (has_prev && total > prev_total) {
        const uint64_t dt = total - prev_total;
        const uint64_t di = idle_all >= prev_idle ? (idle_all - prev_idle) : 0;
        last_pct = std::clamp(100.0 * (double) (dt > di ? (dt - di) : 0) / (double) dt, 0.0, 100.0);
    }
    if (prev_c_total.size() == cur_c_total.size() && !cur_c_total.empty()) {
        last_c_pct.resize(cur_c_total.size(), 0.0);
        for (size_t i = 0; i < cur_c_total.size(); ++i) {
            if (cur_c_total[i] > prev_c_total[i]) {
                const uint64_t dt = cur_c_total[i] - prev_c_total[i];
                const uint64_t di = cur_c_idle[i] >= prev_c_idle[i] ? (cur_c_idle[i] - prev_c_idle[i]) : 0;
                last_c_pct[i] = std::clamp(100.0 * (double) (dt > di ? (dt - di) : 0) / (double) dt, 0.0, 100.0);
            }
        }
    } else if (last_c_pct.empty() && !cur_c_total.empty()) {
        last_c_pct.assign(cur_c_total.size(), 0.0);
    }
    has_prev     = true;
    prev_total   = total;
    prev_idle    = idle_all;
    prev_c_total = std::move(cur_c_total);
    prev_c_idle  = std::move(cur_c_idle);
    if (out_cores) *out_cores = last_c_pct;
    return last_pct;
#else
    (void) out_cores;
    return -1.0;
#endif
}

inline void sample_disk_io_mb_s(double & read_mb_s, double & write_mb_s) {
#if !defined(_WIN32) && !defined(__APPLE__)
    static std::mutex mtx;
    static bool     has_prev     = false;
    static uint64_t prev_r_sec   = 0;
    static uint64_t prev_w_sec   = 0;
    static int64_t  prev_us      = 0;
    static double   last_r_mb_s  = 0.0;
    static double   last_w_mb_s  = 0.0;

    std::ifstream f("/proc/diskstats");
    std::string line;
    uint64_t r_sec = 0, w_sec = 0;
    auto is_whole_disk = [](const std::string & dev) -> bool {
        if (dev.rfind("nvme", 0) == 0) {
            // nvme0n1 is whole disk; nvme0n1p1 is partition
            return dev.find('p') == std::string::npos;
        }
        if (dev.rfind("sd", 0) == 0 || dev.rfind("vd", 0) == 0 || dev.rfind("hd", 0) == 0) {
            return !dev.empty() && !(dev.back() >= '0' && dev.back() <= '9');
        }
        return false;
    };
    while (std::getline(f, line)) {
        unsigned int major = 0, minor = 0;
        char dev[64] = {};
        unsigned long long r_ios = 0, r_merges = 0, r_sectors = 0, r_ticks = 0;
        unsigned long long w_ios = 0, w_merges = 0, w_sectors = 0;
        if (std::sscanf(line.c_str(), " %u %u %63s %llu %llu %llu %llu %llu %llu %llu",
                        &major, &minor, dev, &r_ios, &r_merges, &r_sectors, &r_ticks, &w_ios, &w_merges, &w_sectors) >= 10) {
            if (is_whole_disk(dev)) {
                r_sec += (uint64_t) r_sectors;
                w_sec += (uint64_t) w_sectors;
            }
        }
    }
    const int64_t now_us = ggml_time_us();
    std::lock_guard<std::mutex> lock(mtx);
    if (has_prev && now_us > prev_us) {
        const double dt_s = (double) (now_us - prev_us) / 1e6;
        if (dt_s >= 0.05) {
            const uint64_t dr = r_sec >= prev_r_sec ? (r_sec - prev_r_sec) : 0;
            const uint64_t dw = w_sec >= prev_w_sec ? (w_sec - prev_w_sec) : 0;
            last_r_mb_s = ((double) dr * 512.0) / (1024.0 * 1024.0 * dt_s);
            last_w_mb_s = ((double) dw * 512.0) / (1024.0 * 1024.0 * dt_s);
            prev_r_sec  = r_sec;
            prev_w_sec  = w_sec;
            prev_us     = now_us;
        }
    } else {
        has_prev   = true;
        prev_r_sec = r_sec;
        prev_w_sec = w_sec;
        prev_us    = now_us;
    }
    read_mb_s  = last_r_mb_s;
    write_mb_s = last_w_mb_s;
#else
    read_mb_s  = -1.0;
    write_mb_s = -1.0;
#endif
}

inline server_sys_telemetry collect_sys_telemetry() {
    server_sys_telemetry out;
    out.cpu_threads  = (int32_t) std::thread::hardware_concurrency();
    out.cpu_util_pct = sample_cpu_util_pct(&out.cpu_core_pct);
    sample_disk_io_mb_s(out.disk_read_mb_s, out.disk_write_mb_s);

    // 1. System RAM
#if defined(_WIN32)
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out.ram_total_b     = (uint64_t) ms.ullTotalPhys;
        out.ram_available_b = (uint64_t) ms.ullAvailPhys;
        out.ram_used_b      = out.ram_total_b > out.ram_available_b ? (out.ram_total_b - out.ram_available_b) : 0;
    }
#elif defined(__APPLE__)
    uint64_t mem_total = 0;
    size_t len = sizeof(mem_total);
    if (sysctlbyname("hw.memsize", &mem_total, &len, nullptr, 0) == 0) {
        out.ram_total_b = mem_total;
    }
    vm_size_t page_size = 0;
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t vm_stat = {};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vm_stat, &count) == KERN_SUCCESS) {
        out.ram_available_b = (uint64_t) (vm_stat.free_count + vm_stat.inactive_count) * (uint64_t) page_size;
        out.ram_used_b      = out.ram_total_b > out.ram_available_b ? (out.ram_total_b - out.ram_available_b) : 0;
    }
#else
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    uint64_t mem_total_kb = 0, mem_avail_kb = 0, mem_free_kb = 0;
    uint64_t buffers_kb = 0, cached_kb = 0, sreclaim_kb = 0;
    uint64_t swap_total_kb = 0, swap_free_kb = 0;
    while (std::getline(meminfo, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::sscanf(line.c_str(), "MemTotal: %llu", (unsigned long long *) &mem_total_kb);
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            std::sscanf(line.c_str(), "MemAvailable: %llu", (unsigned long long *) &mem_avail_kb);
        } else if (line.rfind("MemFree:", 0) == 0) {
            std::sscanf(line.c_str(), "MemFree: %llu", (unsigned long long *) &mem_free_kb);
        } else if (line.rfind("Buffers:", 0) == 0) {
            std::sscanf(line.c_str(), "Buffers: %llu", (unsigned long long *) &buffers_kb);
        } else if (line.rfind("Cached:", 0) == 0) {
            std::sscanf(line.c_str(), "Cached: %llu", (unsigned long long *) &cached_kb);
        } else if (line.rfind("SReclaimable:", 0) == 0) {
            std::sscanf(line.c_str(), "SReclaimable: %llu", (unsigned long long *) &sreclaim_kb);
        } else if (line.rfind("SwapTotal:", 0) == 0) {
            std::sscanf(line.c_str(), "SwapTotal: %llu", (unsigned long long *) &swap_total_kb);
        } else if (line.rfind("SwapFree:", 0) == 0) {
            std::sscanf(line.c_str(), "SwapFree: %llu", (unsigned long long *) &swap_free_kb);
        }
    }
    if (mem_avail_kb == 0) {
        mem_avail_kb = mem_free_kb;
    }
    uint64_t rss_kb = 0;
    {
        std::ifstream self_st("/proc/self/status");
        std::string sl;
        while (std::getline(self_st, sl)) {
            if (sl.rfind("VmRSS:", 0) == 0) {
                std::sscanf(sl.c_str(), "VmRSS: %llu", (unsigned long long *) &rss_kb);
                break;
            }
        }
    }
    out.ram_total_b       = mem_total_kb * 1024ULL;
    out.ram_available_b   = mem_avail_kb * 1024ULL;
    out.ram_used_b        = out.ram_total_b > out.ram_available_b ? (out.ram_total_b - out.ram_available_b) : 0;
    out.ram_free_b        = mem_free_kb * 1024ULL;
    out.ram_cached_b      = (buffers_kb + cached_kb + sreclaim_kb) * 1024ULL;
    out.ram_process_rss_b = rss_kb * 1024ULL;
    out.ram_other_b       = out.ram_used_b > out.ram_process_rss_b ? (out.ram_used_b - out.ram_process_rss_b) : 0;
    out.swap_total_b      = swap_total_kb * 1024ULL;
    out.swap_used_b       = swap_total_kb > swap_free_kb ? (swap_total_kb - swap_free_kb) * 1024ULL : 0;
#endif

    // 2. GPU VRAM & best-effort utilization/temperature/power/PCIe
    // Deduplicate identical GPUs exposed via both CUDA and Vulkan (keep primary discrete backend first).
    static nvml_probe nvml;
    std::unordered_set<std::string> seen_names;
    bool has_cuda = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const char * nm = ggml_backend_dev_name(ggml_backend_dev_get(i));
        if (nm && std::strncmp(nm, "CUDA", 4) == 0) {
            has_cuda = true;
            break;
        }
    }

    int32_t gpu_idx  = 0;
    unsigned int nvml_idx = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        const char * desc = ggml_backend_dev_description(dev);
        const char * name = ggml_backend_dev_name(dev);
        const std::string label = (desc && *desc) ? desc : (name ? name : "GPU");
        const bool is_cuda   = name && std::strncmp(name, "CUDA", 4) == 0;
        const bool is_vulkan = name && std::strncmp(name, "Vulkan", 6) == 0;

        // If CUDA already covers this NVIDIA GPU (or an iGPU sits alongside discrete CUDA),
        // skip the duplicate Vulkan handle for the same physical card.
        if (is_vulkan && seen_names.count(label) > 0) {
            continue;
        }
        if (has_cuda && is_vulkan && dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        seen_names.insert(label);

        server_gpu_telemetry g;
        g.index = gpu_idx;
        g.name  = label;

        const bool is_nvidia = is_cuda ||
            label.find("NVIDIA") != std::string::npos ||
            label.find("GeForce") != std::string::npos ||
            label.find("RTX") != std::string::npos ||
            label.find("Quadro") != std::string::npos ||
            label.find("Tesla") != std::string::npos;
        bool have_vram = false;
        if (is_nvidia) {
            have_vram = nvml.query(nvml_idx++, g) && g.vram_total_b > 0;
        }
        // Avoid calling ggml_backend_dev_memory() on CUDA when NVML already provided VRAM:
        // cudaMemGetInfo() creates a ~390 MiB primary CUDA context in the router parent process.
        if (!have_vram) {
            ggml_backend_dev_memory(dev, &g.vram_free_b, &g.vram_total_b);
            g.vram_used_b = g.vram_total_b > g.vram_free_b ? (g.vram_total_b - g.vram_free_b) : 0;
        }
#if !defined(_WIN32) && !defined(__APPLE__)
        if (g.gpu_util_pct < 0) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/gpu_busy_percent", gpu_idx);
            std::ifstream f(path);
            int val = -1;
            if (f >> val) {
                g.gpu_util_pct = val;
            }
        }
#endif
        out.gpus.push_back(std::move(g));
        gpu_idx++;
    }

    return out;
}

// Coalesce concurrent / multi-tab telemetry polls within ttl_ms so nvmlDeviceGetPcieThroughput()
// (~42 ms synchronous PCIe sampling window) is never multiplied across N tabs or router streams.
inline server_sys_telemetry collect_sys_telemetry_cached(int64_t ttl_ms = 400) {
    static std::mutex           mtx;
    static int64_t              last_us = 0;
    static server_sys_telemetry cached;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t now_us = ggml_time_us();
    if (last_us > 0 && (now_us - last_us) < ttl_ms * 1000LL) {
        return cached;
    }
    cached  = collect_sys_telemetry();
    last_us = ggml_time_us();
    return cached;
}

static constexpr const char * SERVER_MONITOR_HTML = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<link id="fav-svg" rel="icon" type="image/svg+xml" sizes="any" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 600'%3E%3Cstyle%3Epath%7Bfill:%23111111%7D@media(prefers-color-scheme:dark)%7Bpath%7Bfill:%23fafafa%7D%7D%3C/style%3E%3Cpath d='M600 392L504.249 558L504.137 557.929C487.252 584.069 458.193 600 426.864 600H120L240 392H600Z'/%3E%3Cpath d='M240 392H0L199.602 46.0254C216.032 17.5463 246.411 0 279.29 0H466.154L240 392Z'/%3E%3C/svg%3E">
<title>Monitor · llama.cpp</title>
<style>
/* Native llama.cpp neutral palette + Basalt-inspired open telemetry layout */
:root {
  --lm-font: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --lm-mono: ui-monospace, "SF Mono", "Cascadia Code", Menlo, Consolas, monospace;

  /* Light (Mountain Fuji derived light neutral) */
  --bg: #f4f4f4;
  --surface: #ffffff;
  --surface-2: #ececec;
  --raised: #dcdcdc;
  --line: #d4d4d4;
  --line-soft: #e6e6e6;
  --fg: #191919;
  --fg-2: #4c4c4c;
  --fg-3: #767676;
  --accent: #4d6b6a;
  --accent-line: rgba(77, 107, 106, .45);
  --accent-tint: rgba(77, 107, 106, .12);
  --info: #4d5f74;
  --info-tint: rgba(77, 95, 116, .12);
  --ok: #4b6e4c;
  --ok-tint: rgba(75, 110, 76, .12);
  --warn: #8a6c3e;
  --warn-tint: rgba(138, 108, 62, .14);
  --err: #825254;
  --err-tint: rgba(130, 82, 84, .13);
  --t-vram: #4d6b6a;
  --t-ram: #9a9a9a;
  --t-disk: #e2e2e2;
  --t-disk-stroke: #c8c8c8;
  --t-engram: #7c5cdb;
  --t-engram-stroke: #6244b8;
  --t-miss: #b8733e;
  --gut: 32px;
  --head: 54px;
  --foot: 32px;
  color-scheme: light;
}

[data-theme="dark"] {
  /* Dark (Mountain Fuji: yoru #0f0f0f / kesseki #191919 / iwa #262626 / tetsu #393939,
     mizu #8aacab, take #8aac8b, shinkai #8a98ac, aki #c6a679, kaen #ac8a8c) */
  --bg: #0f0f0f;
  --surface: #191919;
  --surface-2: #262626;
  --raised: #393939;
  --line: #393939;
  --line-soft: #262626;
  --fg: #e7e7e7;
  --fg-2: #bfbfbf;
  --fg-3: #8c8c8c;
  --accent: #8aacab;
  --accent-line: rgba(138, 172, 171, .48);
  --accent-tint: rgba(138, 172, 171, .14);
  --info: #8a98ac;
  --info-tint: rgba(138, 152, 172, .15);
  --ok: #8aac8b;
  --ok-tint: rgba(138, 172, 139, .15);
  --warn: #c6a679;
  --warn-tint: rgba(198, 166, 121, .16);
  --err: #ac8a8c;
  --err-tint: rgba(172, 138, 140, .18);
  --t-vram: #8aacab;
  --t-ram: #666666;
  --t-disk: #1f1f1f;
  --t-disk-stroke: #343434;
  --t-engram: #8b6ce8;
  --t-engram-stroke: #4a3b7a;
  --t-miss: #c6a679;
  color-scheme: dark;
}

*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 400 14px/1.5 var(--lm-font);
  min-height: 100vh; display: flex; flex-direction: column;
  padding-bottom: var(--foot);
  -webkit-font-smoothing: antialiased;
}
a { color: var(--fg); text-decoration: none; }
button, input, select { font: inherit; color: inherit; }
button { background: none; border: 0; padding: 0; cursor: pointer; }
:focus-visible { outline: 1px solid var(--accent); outline-offset: 2px; }
[hidden] { display: none !important; }
h2, h3, h4, p, dl, dd { margin: 0; }
td, th, .num, .mono { font-family: var(--lm-mono); font-variant-numeric: tabular-nums; }
.dim { color: var(--fg-3); }
.muted { color: var(--fg-3); }
.small { font-size: 12px; }
.grow { flex: 1; }
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-thumb { background: var(--raised); border: 2px solid transparent; background-clip: content-box; border-radius: 6px; }
::-webkit-scrollbar-track { background: transparent; }

/* ---------- Header (Basalt + llama.cpp native) ---------- */
.top {
  position: sticky; top: 0; z-index: 25; flex: none;
  display: flex; align-items: center; gap: 14px;
  height: var(--head); padding: 0 var(--gut);
  background: color-mix(in srgb, var(--bg) 92%, transparent);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line-soft);
}
.brand {
  display: inline-flex; align-items: center; gap: 9px; flex: none;
  color: var(--fg); font: 600 16px/1 var(--lm-font); letter-spacing: -.02em;
}
.brand:hover { opacity: .78; }
.brand svg { width: 20px; height: 20px; display: block; flex: none; }
.crumb { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 0 1 auto; }
.model-name {
  font: 500 13.5px/1.1 var(--lm-mono); color: var(--fg);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 34vw;
}
.model-spec {
  font: 400 12px/1 var(--lm-mono); color: var(--fg-3); white-space: nowrap;
}
.hdr-chip {
  display: inline-flex; align-items: center; gap: 6px; height: 26px; padding: 0 10px;
  border-radius: 6px; border: 1px solid var(--line); background: var(--surface);
  font: 400 12px/1 var(--lm-mono); color: var(--fg-2); white-space: nowrap;
}
.hdr-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  height: 28px; padding: 0 12px; border-radius: 7px;
  border: 1px solid var(--line); background: var(--surface);
  font: 500 12.5px/1 var(--lm-font); color: var(--fg-2); white-space: nowrap;
  transition: border-color .15s, color .15s, background .15s;
}
.hdr-btn:hover:not(:disabled) { border-color: var(--fg-3); color: var(--fg); background: var(--surface-2); }
.hdr-btn:disabled { opacity: .45; cursor: not-allowed; }
.hdr-btn .btn-ico { display: none; }
.hdr-btn.accent { border-color: var(--accent-line); color: var(--accent); background: transparent; }
.hdr-btn.accent:hover:not(:disabled) { background: var(--accent-tint); }
.hdr-state {
  display: inline-flex; align-items: center; gap: 8px; flex: none;
  font: 500 12.5px/1 var(--lm-mono); color: var(--fg-2); white-space: nowrap;
}
.hdr-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--fg-3); flex: none; }
.hdr-state[data-s="generating"] { color: var(--accent); }
.hdr-state[data-s="generating"] .hdr-dot { background: var(--accent); box-shadow: 0 0 0 3px var(--accent-tint); }
.hdr-state[data-s="reading"] { color: var(--info); }
.hdr-state[data-s="reading"] .hdr-dot { background: var(--info); box-shadow: 0 0 0 3px var(--info-tint); }
.hdr-state[data-s="queued"] { color: var(--warn); }
.hdr-state[data-s="queued"] .hdr-dot { background: var(--warn); box-shadow: 0 0 0 3px var(--warn-tint); }
.hdr-state[data-s="sleeping"] { color: var(--warn); }
.hdr-state[data-s="sleeping"] .hdr-dot { background: var(--warn); }
.hdr-state[data-s="loading"] { color: var(--info); }
.hdr-state[data-s="loading"] .hdr-dot { background: var(--info); animation: hdr-pulse 1s ease-in-out infinite; }
@keyframes hdr-pulse {
  0%, 100% { box-shadow: 0 0 0 0 var(--info-tint); }
  50%      { box-shadow: 0 0 0 4px var(--info-tint); }
}
.hdr-state[data-s="error"], .hdr-state[data-s="offline"] { color: var(--err); }
.hdr-state[data-s="error"] .hdr-dot, .hdr-state[data-s="offline"] .hdr-dot { background: var(--err); }
/* coarse state letter, shown instead of the text on phones */
.hdr-short { display: none; }
.hdr-state[data-s="idle"]       .hdr-short::after { content: "I"; }
.hdr-state[data-s="generating"] .hdr-short::after { content: "R"; }
.hdr-state[data-s="reading"]    .hdr-short::after { content: "R"; }
.hdr-state[data-s="queued"]     .hdr-short::after { content: "Q"; }
.hdr-state[data-s="loading"]    .hdr-short::after { content: "L"; }
.hdr-state[data-s="sleeping"]   .hdr-short::after { content: "S"; }
.hdr-state[data-s="unloaded"]   .hdr-short::after { content: "U"; }
.hdr-state[data-s="error"]      .hdr-short::after { content: "E"; }
.hdr-state[data-s="offline"]    .hdr-short::after { content: "O"; }
.hdr-state[data-s="idle"] .hdr-dot { background: var(--ok); }
.sse-tag {
  font: 500 10.5px/1 var(--lm-mono); padding: 2px 6px; border-radius: 4px;
  background: var(--surface-2); color: var(--fg-3); border: 1px solid var(--line-soft);
}
.sse-tag.on { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 35%, transparent); background: var(--ok-tint); }

/* ---------- Main container ---------- */
main {
  flex: 1; min-height: 0; display: flex; flex-direction: column;
  width: 100%; max-width: 1640px; margin: 0 auto; padding: 0 var(--gut) 20px;
}

/* ---------- Basalt 3-Column Hero: Decode | Prefill | Experts ---------- */
.hero {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr) minmax(350px, 460px);
  column-gap: 52px; row-gap: 16px;
  padding: 26px 0 22px;
  border-bottom: 1px solid var(--line-soft);
}
.hcol { display: flex; flex-direction: column; min-width: 0; }
.hk {
  display: flex; align-items: baseline; justify-content: space-between; gap: 10px;
  font: 500 11.5px/1 var(--lm-mono); color: var(--fg-2);
  text-transform: uppercase; letter-spacing: .1em; white-space: nowrap;
}
.hk span { text-transform: none; letter-spacing: 0; font-weight: 400; color: var(--fg-3); }
.hv {
  font-family: var(--lm-mono); font-weight: 500; font-variant-numeric: tabular-nums;
  white-space: nowrap; margin-top: 12px; line-height: .9;
}
.hv.big { font-size: clamp(46px, 5vw, 76px); letter-spacing: -.05em; }
.hv.big.hot { color: var(--accent); }
.hv.mid { font-size: clamp(32px, 3vw, 44px); letter-spacing: -.04em; }
.hv.mid.hot { color: var(--info); }
.hv small { font: 400 13px/1 var(--lm-mono); color: var(--fg-3); letter-spacing: 0; margin-left: 8px; }
.hsub {
  margin-top: 10px; font: 400 12px/1.45 var(--lm-mono); color: var(--fg-3);
  overflow-wrap: anywhere;
}
.hsub b { color: var(--fg-2); font-weight: 500; }
.hchart { position: relative; flex: 1; min-height: 92px; margin-top: 16px; }
.hchart svg { position: absolute; left: 0; top: 0; width: calc(100% - 38px); height: 100%; overflow: visible; }
.hchart .tk { position: absolute; right: 0; top: 0; font: 11px/1 var(--lm-mono); color: var(--fg-3); }
.hchart .tk.bot { top: auto; bottom: 0; }

/* Inline Elastic VRAM toolbar tucked neatly below prefill hero */
.vram-inline {
  margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--line-soft);
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  font: 400 12px/1 var(--lm-mono); color: var(--fg-3);
}
/* the status tag owns a row; the controls then wrap as one group.
   the parenthesised split moves to a second line as one unit, never breaking mid-value */
#elastic-tag { flex: 1 1 100%; }
.tag-split { white-space: nowrap; }
.vram-inline input, .vram-inline select {
  height: 26px; padding: 0 7px; border-radius: 5px;
  border: 1px solid var(--line); background: var(--surface); color: var(--fg);
  font: 400 12px var(--lm-mono);
}
.vram-inline button {
  height: 26px; padding: 0 9px; border-radius: 5px;
  border: 1px solid var(--line); background: var(--surface); color: var(--fg-2);
  font: 500 11.5px var(--lm-font);
}
.vram-inline button:hover:not(:disabled) { border-color: var(--fg-3); color: var(--fg); }
.vram-inline button.primary { border-color: var(--accent-line); color: var(--accent); }
.vram-inline button.primary:hover:not(:disabled) { background: var(--accent-tint); }
.vram-inline button:disabled { opacity: .4; cursor: not-allowed; }
.vram-msg { font: 400 11px/1.3 var(--lm-mono); color: var(--fg-3); width: 100%; min-height: 14px; }

/* Expert Honeycomb */
.exp-leg { display: flex; gap: 20px; flex-wrap: wrap; margin-top: 12px; }
.exp-leg > div { display: flex; flex-direction: column; gap: 4px; }
.exp-leg span { display: inline-flex; align-items: center; gap: 6px; font: 400 12px/1 var(--lm-font); color: var(--fg-2); }
.exp-leg span i {
  width: 9px; height: 10px; display: inline-block; background: var(--c);
  clip-path: polygon(50% 0, 100% 25%, 100% 75%, 50% 100%, 0 75%, 0 25%);
}
.exp-leg b { font: 500 16px/1 var(--lm-mono); color: var(--fg); }
.exp-map { position: relative; flex: 1; min-height: 162px; margin-top: 12px; }
.exp-map svg { position: absolute; inset: 0; display: block; }
.exp-map polygon { fill-opacity: .32; stroke: transparent; stroke-width: 1.25; }
.exp-map.eased polygon { transition: fill .55s ease, fill-opacity .85s ease, stroke .35s ease; }
.exp-map polygon.flat { fill-opacity: .84; }
.exp-map polygon.t0 { fill: var(--t-vram); }
.exp-map polygon.t1 { fill: var(--t-ram); }
.exp-map polygon.t2 { fill: var(--warn); }
.exp-map polygon.t3 { fill: var(--t-disk); stroke: var(--t-disk-stroke); stroke-width: .75; }
.exp-map polygon.t4 { fill: var(--t-engram); stroke: var(--t-engram-stroke); stroke-width: .75; }
.exp-map polygon.miss { stroke: var(--t-miss); stroke-width: 1.3; }
.exp-map polygon.off { fill: none; stroke: var(--raised); stroke-width: .85; fill-opacity: 1; }
.exp-foot {
  display: flex; justify-content: space-between; gap: 10px; margin-top: 10px; flex-wrap: wrap;
  font: 400 10px/1.3 var(--lm-mono); color: var(--fg-3); white-space: nowrap;
}
.exp-foot i { font-style: normal; color: var(--accent); }
.res-view {
  display: flex; flex-direction: column; justify-content: center; gap: 12px;
  min-height: 112px; height: 100%; padding: 6px 0; background: transparent;
}
.res-gpu { display: flex; flex-direction: column; gap: 7px; }
.res-gpu-hd {
  display: flex; align-items: baseline; justify-content: space-between; gap: 10px;
  font: 400 11.5px/1.2 var(--lm-mono); color: var(--fg-2);
}
.res-gpu-hd b { color: var(--fg); font-weight: 500; }
.res-bar {
  display: flex; height: 7px; border-radius: 4px; overflow: hidden;
  background: var(--surface-2);
}
.res-bar i { display: block; height: 100%; transition: width .35s ease; }
.hw-section {
  display: flex; flex-direction: column; gap: 20px;
  padding: 18px 0 18px; border-bottom: 1px solid var(--line-soft);
}

/* ---------- Basalt Underline Tab Bar ---------- */
.tabs-bar {
  display: flex; align-items: center; gap: 12px;
  border-bottom: 1px solid var(--line); margin-top: 0;
}
.tabs-list { display: flex; gap: 2px; }
.tab-btn {
  position: relative; display: inline-flex; align-items: baseline; gap: 7px;
  padding: 13px 14px 12px; font: 500 13.5px/1 var(--lm-font); color: var(--fg-2);
  white-space: nowrap; transition: color .15s;
}
.tab-btn:first-child { margin-left: -14px; }
.tab-btn:hover { color: var(--fg); }
.tab-btn.is-active { color: var(--fg); }
.tab-btn::after {
  content: ""; position: absolute; left: 14px; right: 14px; bottom: -1px; height: 2px;
  background: var(--accent); transform: scaleX(0); transition: transform .18s;
}
.tab-btn.is-active::after { transform: scaleX(1); }
.tab-cnt { font: 400 11.5px/1 var(--lm-mono); color: var(--fg-3); }
.tab-cnt.live { color: var(--accent); }
.tab-cnt.warn { color: var(--warn); }
.tab-cnt.err  { color: var(--err); }

.tab-panel { display: none; padding-top: 18px; }
.tab-panel.is-active { display: flex; flex-direction: column; gap: 24px; }

/* ---------- Per-Slot Cards (Basalt .scards style) ---------- */
.scards { display: grid; gap: 24px 32px; grid-template-columns: minmax(0, 1fr); }
.scards.n2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.scards.n3, .scards.n4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.scard {
  display: flex; flex-direction: column; min-width: 0;
  padding-left: 12px; border-left: 2px solid var(--line-soft);
  transition: border-color .2s ease;
}
.scard.is-gen { border-left-color: var(--accent); }
.scard.is-pre { border-left-color: var(--info); }
.scard-hd {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding-bottom: 10px; border-bottom: 1px solid var(--line-soft);
  font: 400 12px/1.2 var(--lm-mono); color: var(--fg-3);
}
.scard.is-gen .scard-hd { border-bottom-color: color-mix(in srgb, var(--accent) 32%, var(--line-soft)); }
.scard.is-pre .scard-hd { border-bottom-color: color-mix(in srgb, var(--info) 38%, var(--line-soft)); }
.scard-hd b { font: 600 13.5px/1.2 var(--lm-font); color: var(--fg); }
.phase-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 8px; border-radius: 999px; font: 500 11px/1.2 var(--lm-mono);
  background: var(--surface-2); color: var(--fg-2);
}
.phase-pill .pdot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; animation: pulse-dot 1.4s ease-in-out infinite; }
.phase-pill.thinking  { background: var(--warn-tint); color: var(--warn); }
.phase-pill.answering { background: var(--accent-tint); color: var(--accent); }
.phase-pill.tool      { background: var(--info-tint); color: var(--info); }
.phase-pill.reading   { background: var(--info-tint); color: var(--info); }
.phase-pill.idle      { color: var(--fg-3); }
.sess-pill {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 7px; border-radius: 4px; background: var(--surface-2);
  border: 1px solid var(--line-soft); font: 400 11px/1.2 var(--lm-mono); color: var(--fg-2);
  max-width: 190px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.sess-pill.pinned {
  background: var(--accent-tint);
  border-color: color-mix(in srgb, var(--accent) 42%, var(--line-soft));
  color: var(--fg);
}
.scard-secs {
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr) minmax(0, 1.1fr);
  gap: 24px; padding-top: 12px; flex: 1;
}
.scard-sec { display: flex; flex-direction: column; gap: 7px; min-width: 0; }
.scard-sec h4 {
  display: flex; justify-content: space-between; gap: 6px;
  font: 500 11px/1.2 var(--lm-mono); color: var(--fg-3);
  text-transform: uppercase; letter-spacing: .09em;
}
.scard-sec h4 span { text-transform: none; letter-spacing: 0; font-weight: 400; }
.scard-xl { font: 500 28px/1 var(--lm-mono); letter-spacing: -.03em; color: var(--fg); white-space: nowrap; }
.scard-xl.hot { color: var(--accent); }
.scard-xl.hot-pre { color: var(--info); }
.scard-xl small { font: 400 12px/1 var(--lm-mono); color: var(--fg-3); margin-left: 5px; letter-spacing: 0; }
.scard.idle .scard-xl { color: var(--fg-2); }

.sbar { position: relative; display: flex; height: 7px; border-radius: 3px; overflow: hidden; background: var(--surface-2); }
.sbar i { display: block; height: 100%; transition: width .4s ease; }
.sbar .sbar-mark {
  position: absolute; top: 0; bottom: 0; width: 2px;
  background: var(--fg); opacity: .75; pointer-events: none;
}

.pos-hist { display: flex; align-items: flex-end; gap: 5px; height: 34px; padding-top: 4px; }
.pos-col { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 3px; height: 100%; justify-content: flex-end; }
.pos-bar { width: 100%; min-height: 2px; border-radius: 2px 2px 0 0; background: var(--info); transition: height .4s ease; }
.pos-lbl { font: 400 10px/1 var(--lm-mono); color: var(--fg-3); }

.kv-sm { display: grid; gap: 2px; font: 400 12px/1.4 var(--lm-mono); }
.kv-sm > div { display: flex; justify-content: space-between; gap: 10px; }
.kv-sm dt { color: var(--fg-3); }
.kv-sm dd { color: var(--fg-2); text-align: right; }
.kv-sm dd b { color: var(--fg); font-weight: 500; }

.slot-strip {
  margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--line-soft);
  display: flex; flex-direction: column; gap: 4px;
}
.slot-strip-hd { display: flex; justify-content: space-between; font: 400 11px/1 var(--lm-mono); color: var(--fg-3); }
.slot-strip-ch { position: relative; height: 34px; }
.slot-strip-ch svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }

/* KV & RAM Prompt Cache Strip */
.kv-panel {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 32px;
  padding: 16px 0; border-top: 1px solid var(--line-soft); border-bottom: 1px solid var(--line-soft);
}
.kv-blk { display: flex; flex-direction: column; gap: 7px; min-width: 0; }
.kv-states { display: flex; flex-direction: column; gap: 5px; margin-top: 4px; }
.kv-state-row {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding: 5px 8px; border-radius: 5px; background: var(--surface);
  border: 1px solid var(--line-soft); font: 400 11px/1.3 var(--lm-mono); color: var(--fg-2);
}
.kv-state-row b { color: var(--fg); font-weight: 500; }
.kv-state-row .kv-st-id { color: var(--fg-3); min-width: 18px; }
.kv-state-row .kv-st-aff {
  padding: 1px 6px; border-radius: 3px; background: var(--accent-tint); color: var(--accent);
  border: 1px solid color-mix(in srgb, var(--accent) 30%, transparent);
  max-width: 160px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.kv-state-row .kv-st-slot {
  padding: 1px 5px; border-radius: 3px; background: var(--surface-2); color: var(--fg-3);
}
.kv-state-row .kv-st-age { margin-left: auto; color: var(--fg-3); }
.kv-tier-badge {
  display: inline-flex; align-items: center; margin-left: 6px; padding: 1px 6px;
  border-radius: 4px; background: var(--surface-2); border: 1px solid var(--line-soft);
  font: 500 10px/1.2 var(--lm-mono); color: var(--fg-2); letter-spacing: 0; text-transform: none;
}
.kv-tier-badge.expanded {
  background: var(--info-tint, color-mix(in srgb, var(--info) 16%, transparent));
  border-color: color-mix(in srgb, var(--info) 38%, transparent);
  color: var(--info);
}
.kv-slot-leg { display: flex; flex-wrap: wrap; gap: 6px 12px; margin-top: 2px; font: 400 11px/1.3 var(--lm-mono); color: var(--fg-3); }
.kv-slot-leg span { display: inline-flex; align-items: center; gap: 5px; }
.kv-slot-leg i { width: 7px; height: 7px; border-radius: 2px; display: inline-block; }
.kv-slot-leg b { color: var(--fg-2); font-weight: 500; }
.kv-chip {
  padding: 2px 7px; border-radius: 5px; background: var(--surface);
  border: 1px solid var(--line-soft); font: 400 11px/1.3 var(--lm-mono); color: var(--fg-2);
}
.kv-chip b { color: var(--fg); font-weight: 500; }
@media (max-width: 960px) { .kv-panel { grid-template-columns: minmax(0, 1fr); gap: 16px; } }

/* ---------- Clean Borderless Table (Basalt style) ---------- */
.sec-hd {
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  margin-bottom: 8px; flex-wrap: wrap;
}
.sec-hd h3 {
  font: 500 11.5px/1 var(--lm-mono); color: var(--fg-2);
  text-transform: uppercase; letter-spacing: .1em; white-space: nowrap;
}
.sec-hd span { font: 400 12px/1 var(--lm-mono); color: var(--fg-3); }
.table-wrap { overflow-x: auto; }
.table-wrap.all { max-height: 420px; overflow-y: auto; }
.btbl { width: 100%; border-collapse: collapse; font-size: 13px; }
.btbl th {
  padding: 6px 10px 8px 0; text-align: left;
  font: 400 11.5px/1 var(--lm-mono); color: var(--fg-3); white-space: nowrap;
  border-bottom: 1px solid var(--line);
}
.btbl td {
  padding: 8px 10px 8px 0; border-bottom: 1px solid var(--line-soft);
  color: var(--fg-2); white-space: nowrap;
}
.btbl th.r, .btbl td.r { text-align: right; padding-right: 0; padding-left: 10px; }
.btbl tbody tr.clickable { cursor: pointer; }
.btbl tbody tr.clickable:hover td { background: var(--surface); color: var(--fg); }

.st-badge {
  display: inline-flex; align-items: center; gap: 5px; height: 21px; padding: 0 8px;
  border-radius: 999px; font: 500 11px/1 var(--lm-mono);
  background: var(--surface-2); color: var(--fg-2);
}
.st-badge.ok   { background: var(--ok-tint); color: var(--ok); }
.st-badge.live { background: var(--accent-tint); color: var(--accent); }
.st-badge.warn { background: var(--warn-tint); color: var(--warn); }
.st-badge.err  { background: var(--err-tint); color: var(--err); }

/* ---------- Hardware Tab (NVML GPUs + RAM Breakdown + CPU Cores + Disk I/O) ---------- */
.hw-gpus { display: grid; gap: 36px; grid-template-columns: minmax(0, 1fr); }
.hw-gpus.multi { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.hw-gpu { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
.hw-gpu-hd {
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  padding-bottom: 10px; border-bottom: 1px solid var(--line-soft);
}
.hw-gpu-name { font: 600 15px/1.2 var(--lm-font); color: var(--fg); }
.hw-gpu-meta { font: 400 12px/1.2 var(--lm-mono); color: var(--fg-3); display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
.hw-gpu-meta b { color: var(--fg); font-weight: 500; }
.hw-specs {
  display: flex; gap: 22px; flex-wrap: wrap;
  font: 400 12px/1.3 var(--lm-mono); color: var(--fg-3);
}
.hw-specs b { color: var(--fg); font-weight: 500; }
.hw-charts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 32px; }
.hw-met { display: flex; flex-direction: column; gap: 7px; min-width: 0; }
.hw-met-row { display: flex; align-items: baseline; gap: 8px; font: 400 12px/1 var(--lm-mono); color: var(--fg-2); }
.hw-met-row .sub { color: var(--fg-3); font-size: 11px; }
.hw-met-row .val { margin-left: auto; font: 500 15px/1 var(--lm-mono); color: var(--fg); }
.hw-ch { position: relative; height: 54px; }
.hw-ch svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }

.hw-sys {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 32px; padding-top: 20px; border-top: 1px solid var(--line-soft);
}
.hw-col { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.hw-col .sec-hd { margin-bottom: 0; }
.ram-leg {
  display: flex; gap: 8px 14px; flex-wrap: wrap; font: 400 11.5px/1.3 var(--lm-mono); color: var(--fg-3);
}
.ram-leg span { display: inline-flex; align-items: center; gap: 5px; }
.ram-leg i { width: 8px; height: 8px; border-radius: 2px; background: var(--c); display: inline-block; }
.ram-leg b { color: var(--fg); font-weight: 500; }
.cpu-cores {
  display: flex; align-items: flex-end; gap: 2px; height: 54px;
}
.cpu-core {
  flex: 1; min-width: 3px; height: 100%; background: var(--surface-2); border-radius: 2px;
  display: flex; align-items: flex-end; overflow: hidden;
}
.cpu-core i { width: 100%; background: var(--info); border-radius: 2px 2px 0 0; transition: height .35s ease; }
.cpu-core i.hot { background: var(--accent); }

/* ---------- Request Transcript Inspector ---------- */
.insp-layout {
  display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 20px;
  height: calc(100vh - 200px); min-height: 460px;
}
.insp-side {
  display: flex; flex-direction: column; gap: 8px; min-height: 0;
  border: 1px solid var(--line); border-radius: 10px; background: var(--surface); padding: 12px;
}
.lm-input {
  height: 32px; padding: 0 10px; border-radius: 6px;
  border: 1px solid var(--line); background: var(--bg); color: var(--fg);
  font: 400 13px var(--lm-font);
}
.lm-input:focus { outline: 0; border-color: var(--accent); }
.insp-filters { display: flex; gap: 5px; flex-wrap: wrap; }
.pill-btn {
  padding: 4px 9px; border-radius: 6px; border: 1px solid var(--line);
  background: transparent; color: var(--fg-3); font: 500 12px/1 var(--lm-font);
  transition: color .12s, border-color .12s, background .12s;
}
.pill-btn:hover { color: var(--fg); border-color: var(--fg-3); }
.pill-btn.is-active { background: var(--accent-tint); border-color: var(--accent-line); color: var(--fg); }
.insp-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-right: 2px; }
.req-item {
  display: flex; flex-direction: column; gap: 4px; padding: 9px 10px; border-radius: 7px;
  border: 1px solid var(--line-soft); background: var(--bg); text-align: left;
  transition: border-color .12s, background .12s;
}
.req-item:hover { border-color: var(--line); background: var(--surface-2); }
.req-item.is-selected { border-color: var(--accent-line); background: var(--accent-tint); }
.req-item__top { display: flex; align-items: center; gap: 6px; font-size: 12px; }
.req-dot { width: 7px; height: 7px; border-radius: 50%; flex: none; background: var(--fg-3); }
.req-dot.done { background: var(--ok); }
.req-dot.active { background: var(--accent); box-shadow: 0 0 0 3px var(--accent-tint); animation: pulse-dot 1.2s infinite; }
.req-dot.error { background: var(--err); }
.req-dot.cancelled { background: var(--warn); }
@keyframes pulse-dot { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
.api-tag {
  font: 600 10px/1 var(--lm-mono); padding: 2px 5px; border-radius: 4px;
  background: var(--surface-2); color: var(--fg-2); text-transform: uppercase;
}
.req-item__prev { font-size: 12px; color: var(--fg); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.req-item__meta { display: flex; justify-content: space-between; gap: 6px; font: 400 11px/1 var(--lm-mono); color: var(--fg-3); }

.insp-main {
  display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  border: 1px solid var(--line); border-radius: 10px; background: var(--surface);
}
.insp-head { display: flex; flex-direction: column; gap: 6px; padding: 12px 16px; border-bottom: 1px solid var(--line-soft); }
.insp-head__top { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.insp-metrics { display: flex; gap: 14px; flex-wrap: wrap; font: 400 12px/1.3 var(--lm-mono); color: var(--fg-3); }
.insp-metrics b { color: var(--fg); font-weight: 500; }
.insp-subbar {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 7px 16px; border-bottom: 1px solid var(--line-soft); background: var(--surface-2);
}
.insp-subtabs { display: flex; gap: 5px; }
.insp-body { flex: 1; overflow-y: auto; padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
.insp-body > * { flex-shrink: 0; }
.turn { border: 1px solid var(--line-soft); border-radius: 8px; overflow: hidden; background: var(--bg); }
.turn__head {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 6px 12px; font: 600 11px/1 var(--lm-mono); text-transform: uppercase; letter-spacing: .05em;
  border-bottom: 1px solid var(--line-soft); background: var(--surface-2); color: var(--fg-2);
}
.turn--system .turn__head    { border-left: 3px solid var(--fg-3); }
.turn--user .turn__head      { border-left: 3px solid var(--info); color: var(--fg); }
.turn--assistant .turn__head { border-left: 3px solid var(--accent); color: var(--fg); }
.turn--tool .turn__head      { border-left: 3px solid var(--warn); }
.turn__body { padding: 10px 12px; font-size: 13.5px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; color: var(--fg); }
.turn__body.mono { font-family: var(--lm-mono); font-size: 12px; }
.turn__think { margin: 8px 12px 0; border: 1px dashed var(--line); border-radius: 6px; background: var(--surface); }
.turn__think summary { cursor: pointer; padding: 6px 10px; font-size: 12px; color: var(--fg-3); font-weight: 500; user-select: none; }
.turn__think pre {
  margin: 0; padding: 8px 10px 10px; border-top: 1px dashed var(--line-soft);
  font: 400 12px/1.5 var(--lm-mono); white-space: pre-wrap; word-break: break-word; color: var(--fg-2);
}
.tool-call-box { margin: 8px 12px 10px; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; background: var(--surface); }
.tool-call-box__head {
  padding: 5px 10px; font: 600 12px/1.2 var(--lm-mono); background: var(--surface-2); color: var(--warn);
  display: flex; justify-content: space-between;
}
.tool-call-box pre { margin: 0; padding: 8px 10px; font: 400 12px/1.45 var(--lm-mono); white-space: pre-wrap; word-break: break-word; color: var(--fg-2); }
.caret { display: inline-block; width: 7px; height: 14px; background: var(--accent); vertical-align: -2px; margin-left: 2px; animation: pulse-dot .85s infinite; }
.fold-btn { margin-top: 6px; padding: 3px 8px; font-size: 11px; border-radius: 5px; border: 1px solid var(--line); background: var(--surface); color: var(--fg-2); }
.json-pre { margin: 0; padding: 12px; border-radius: 7px; border: 1px solid var(--line-soft); background: var(--bg); font: 400 12px/1.5 var(--lm-mono); white-space: pre-wrap; word-break: break-word; color: var(--fg-2); }
.tool-schema { border: 1px solid var(--line-soft); border-radius: 8px; overflow: hidden; background: var(--bg); }
.tool-schema__head { padding: 8px 12px; background: var(--surface-2); border-bottom: 1px solid var(--line-soft); display: flex; flex-direction: column; gap: 3px; }
.tool-schema__name { font: 600 13px/1.2 var(--lm-mono); color: var(--fg); }
.tool-schema__desc { font-size: 12px; color: var(--fg-3); }
.req-badge { font: 600 10px/1 var(--lm-mono); padding: 2px 5px; border-radius: 4px; background: var(--err-tint); color: var(--err); }

/* ---------- Live Server Logs Tab ---------- */
.logs-wrap {
  display: flex; flex-direction: column; gap: 10px;
  height: calc(100vh - 200px); min-height: 440px;
}
.logs-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.logs-stream {
  flex: 1; overflow-y: auto; border: 1px solid var(--line); border-radius: 8px;
  background: var(--surface); padding: 6px 0; font: 400 12px/1.48 var(--lm-mono);
}
.log-row {
  display: grid; grid-template-columns: 74px 40px minmax(0, 1fr); gap: 8px;
  padding: 2px 10px; border-bottom: 1px solid color-mix(in srgb, var(--line-soft) 55%, transparent);
}
.log-row:hover { background: var(--surface-2); }
.log-row.lvl-WRN { background: color-mix(in srgb, var(--warn) 7%, transparent); }
.log-row.lvl-ERR { background: color-mix(in srgb, var(--err) 10%, transparent); }
.log-ts  { color: var(--fg-3); }
.log-lvl { font-weight: 700; text-align: center; border-radius: 4px; font-size: 10px; line-height: 18px; height: 18px; }
.log-lvl.INF { color: var(--ok); }
.log-lvl.DBG { color: var(--fg-3); }
.log-lvl.OUT { color: var(--info); }
.log-lvl.WRN { color: var(--warn); background: var(--warn-tint); }
.log-lvl.ERR { color: var(--err); background: var(--err-tint); }
.log-msg { white-space: pre-wrap; word-break: break-word; color: var(--fg-2); }

/* ---------- Persistent Basalt Footer Bar ---------- */
.tail {
  position: fixed; left: 0; right: 0; bottom: 0; height: var(--foot); z-index: 40;
  display: flex; align-items: center; gap: 16px; padding: 0 var(--gut);
  background: color-mix(in srgb, var(--bg) 95%, transparent);
  backdrop-filter: blur(8px);
  border-top: 1px solid var(--line-soft);
  font: 400 11.5px/1 var(--lm-mono); color: var(--fg-3);
}
.ticker {
  flex: 1; min-width: 0; display: flex; align-items: center; gap: 8px;
  text-align: left; color: var(--fg-3); overflow: hidden;
}
.ticker:hover { color: var(--fg); }
.ticker-msg { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--fg-2); }
.tail-tot { flex: none; white-space: nowrap; color: var(--fg-3); }
.tail-tot b { color: var(--fg-2); font-weight: 500; }

@media (max-width: 1120px) {
  .hero { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); column-gap: 32px; }
  .hcol.exp { grid-column: 1 / -1; }
  .hw-charts, .hw-sys { grid-template-columns: minmax(0, 1fr); gap: 20px; }
  .scards.n2, .scards.n3, .scards.n4 { grid-template-columns: minmax(0, 1fr); }
  .insp-layout { grid-template-columns: minmax(0, 1fr); height: auto; }
  .insp-list { max-height: 240px; }
}
@media (max-width: 680px) {
  :root { --gut: 16px; }
  /* phone header stays one stable row: the state collapses to dot + one letter and the
     dev-facing transport badge gives way; row 1 then fits in every state */
  .top { gap: 10px; }
  #hdr-state-txt { display: none; }
  .hdr-short { display: inline; font: 500 12.5px/1 var(--lm-mono); color: inherit; }
  .hdr-btn .btn-txt { display: none; }
  .hdr-btn .btn-ico { display: inline; }
  #sse-tag { display: none; }
  .hero { grid-template-columns: minmax(0, 1fr); }
  .scard-secs { grid-template-columns: minmax(0, 1fr); gap: 14px; }
  .model-spec { display: none; }
  .model-name { max-width: 34vw; } /* icon buttons + dot/letter state eat row width; keeps a stable single row */
  .exp-foot { white-space: normal; } /* spans may break mid-text on narrow phones; base rule already wraps between them */
  .hk { flex-wrap: wrap; }
  #exp-sub { white-space: normal; }
  .kv-blk .sec-hd > span { white-space: nowrap; }
  /* Tabs: let the list scroll instead of pushing the mmproj chip off-screen */
  .tabs-bar { flex-wrap: wrap; gap: 2px 12px; }
  .tabs-list { overflow-x: auto; min-width: 0; scrollbar-width: none; -webkit-overflow-scrolling: touch; }
  .tabs-list::-webkit-scrollbar { display: none; }
  .tab-btn { padding: 13px 10px 12px; }
  /* the -14px optical margin clips unreachable-left inside the mobile scroll container */
  .tab-btn:first-child { margin-left: 0; }
  #mm-chip { white-space: nowrap; flex: 1 1 100%; overflow: hidden; text-overflow: ellipsis; font-size: 11px; }
}
</style>
<script>
(() => {
  const KEY = 'LlamaUi.config';
  const mq  = matchMedia('(prefers-color-scheme: light)');
  const mqDark = matchMedia('(prefers-color-scheme: dark)');
  const applyFavicon = () => {
    const link = document.getElementById('fav-svg');
    if (!link) return;
    const fill = mqDark.matches ? '%23fafafa' : '%23111111';
    link.href = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 600'%3E%3Cpath fill='" + fill + "' d='M600 392L504.249 558L504.137 557.929C487.252 584.069 458.193 600 426.864 600H120L240 392H600Z'/%3E%3Cpath fill='" + fill + "' d='M240 392H0L199.602 46.0254C216.032 17.5463 246.411 0 279.29 0H466.154L240 392Z'/%3E%3C/svg%3E";
  };
  const apply = () => {
    let mode = '';
    try { mode = (JSON.parse(localStorage.getItem(KEY) || '{}') || {}).theme || ''; } catch (e) {}
    if (mode !== 'light' && mode !== 'dark') mode = mq.matches ? 'light' : 'dark';
    document.documentElement.dataset.theme = mode;
  };
  apply();
  applyFavicon();
  addEventListener('storage', e => { if (!e.key || e.key === KEY) apply(); });
  mq.addEventListener('change', apply);
  mqDark.addEventListener('change', applyFavicon);
})();
</script>
</head>
<body>

<header class="top">
  <a class="brand" href="/" title="Back to Chat">
    <svg viewBox="0 0 600 600" aria-hidden="true">
      <path d="M600 392L504.249 558L504.137 557.929C487.252 584.069 458.193 600 426.864 600H120L240 392H600Z" fill="currentColor"/>
      <path d="M240 392H0L199.602 46.0254C216.032 17.5463 246.411 3.25756e-05 279.29 0H466.154L240 392Z" fill="currentColor"/>
    </svg>
  </a>
  <div class="crumb">
    <span class="model-name" id="hdr-model">Connecting&hellip;</span>
    <span class="model-spec" id="hdr-spec"></span>
  </div>
  <span class="grow"></span>
  <button type="button" class="hdr-btn accent" id="btn-sleep" hidden title="Discard model from VRAM while keeping KV in RAM"><span class="btn-txt">Sleep</span><span class="btn-ico" aria-hidden="true">&#x263E;</span></button>
  <button type="button" class="hdr-btn" id="btn-theme" title="Toggle light/dark theme">&#x25D0;</button>
  <span class="hdr-state" id="hdr-state" data-s="idle">
    <span class="hdr-dot"></span>
    <span id="hdr-state-txt">Connecting</span>
    <span class="hdr-short" aria-hidden="true"></span>
  </span>
  <span class="sse-tag" id="sse-tag" title="State telemetry transport">POLL</span>
</header>

<main>
  <!-- 3-Column Hero: Decode | Prefill & Memory | Expert Placement -->
  <section class="hero" aria-label="Live throughput and expert residency">
    <div class="hcol dec">
      <div class="hk">Decode <span id="dec-phase"></span></div>
      <div class="hv big" id="dec-val">&ndash;</div>
      <div class="hsub" id="dec-sub">Waiting for first request</div>
      <div class="hchart" id="dec-chart">
        <svg viewBox="0 0 240 84" preserveAspectRatio="none">
          <g id="dec-ticks"></g>
          <path id="dec-area" fill="var(--accent)" opacity=".14"/>
          <path id="dec-line" fill="none" stroke="var(--accent)" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
        </svg>
        <span class="tk" id="dec-tk-top"></span>
        <span class="tk bot">60s</span>
      </div>
    </div>

    <div class="hcol pre">
      <div class="hk">Prefill <span id="pre-meta"></span></div>
      <div class="hv mid" id="pre-val">&ndash;</div>
      <div class="hsub" id="pre-sub">&nbsp;</div>
      <div class="hchart" id="pre-chart">
        <svg viewBox="0 0 240 84" preserveAspectRatio="none">
          <path id="pre-area" fill="var(--info)" opacity=".14"/>
          <path id="pre-line" fill="none" stroke="var(--info)" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
        </svg>
        <span class="tk" id="pre-tk-top"></span>
        <span class="tk bot">60s</span>
      </div>
      <div class="vram-inline" id="vram-inline" hidden>
        <span id="elastic-tag">Elastic VRAM</span>
        <select id="devSelect"><option value="">All GPUs</option></select>
        <input id="reserveInput" type="number" min="0" step="128" value="4096" style="width:76px" title="Free VRAM reserve (MiB)">
        <button type="button" class="primary" id="btnShrink">Reserve MiB</button>
        <button type="button" id="btnRestore">Full cache</button>
        <span class="vram-msg" id="vramMsg"></span>
      </div>
    </div>

    <div class="hcol exp">
      <div class="hk"><span style="color:var(--fg-2);text-transform:uppercase;letter-spacing:.1em;font-weight:500" id="exp-title">Experts</span><span id="exp-sub"></span></div>
      <div class="exp-leg" id="exp-leg"></div>
      <div class="exp-map" id="exp-map"></div>
      <div class="exp-foot" id="exp-foot"><span>Waiting for telemetry&hellip;</span></div>
    </div>
  </section>

  <!-- Permanent Hardware Diagnostics (NVML GPUs + RAM Breakdown + CPU Cores + Disk I/O) -->
  <section class="hw-section" id="panel-hardware" aria-label="Hardware telemetry">
    <div class="hw-gpus" id="hw-gpus"></div>
    <div class="hw-sys">
      <div class="hw-col">
        <div class="sec-hd"><h3>System RAM</h3><span id="hw-ram-sub">&ndash;</span></div>
        <div class="sbar" id="hw-ram-bar" style="height:10px"></div>
        <div class="ram-leg" id="hw-ram-leg"></div>
      </div>
      <div class="hw-col">
        <div class="sec-hd"><h3>CPU</h3><span id="hw-cpu-sub">&ndash;</span></div>
        <div class="cpu-cores" id="hw-cpu-cores"></div>
      </div>
      <div class="hw-col">
        <div class="sec-hd"><h3>Disk I/O</h3><span id="hw-disk-sub">&ndash;</span></div>
        <div class="hw-ch" id="hw-disk-ch">
          <svg viewBox="0 0 200 50" preserveAspectRatio="none">
            <path id="disk-r-area" fill="var(--warn)" opacity=".15"/>
            <path id="disk-r-line" fill="none" stroke="var(--warn)" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
            <path id="disk-w-line" fill="none" stroke="var(--info)" stroke-width="1.2" stroke-dasharray="3 3" vector-effect="non-scaling-stroke"/>
          </svg>
        </div>
      </div>
    </div>
  </section>

  <!-- Underline Tab Bar -->
  <nav class="tabs-bar" role="tablist" aria-label="Details">
    <div class="tabs-list">
      <button type="button" class="tab-btn is-active" data-tab="slots">Slots <span class="tab-cnt" id="tab-slot-cnt">0</span></button>
      <button type="button" class="tab-btn" data-tab="requests">Requests <span class="tab-cnt" id="tab-req-cnt">0</span></button>
      <button type="button" class="tab-btn" data-tab="logs">Logs <span class="tab-cnt" id="tab-log-cnt">0</span></button>
    </div>
    <span class="grow"></span>
    <span class="small mono muted" id="mm-chip" title="KV-pruned vision embedding cache"></span>
  </nav>

  <!-- Tab 1: Per-Slot Cards + KV & Prompt Cache + Recent Requests -->
  <section class="tab-panel is-active" id="panel-slots">
    <div class="scards" id="slot-cards"></div>
    <div class="kv-panel" id="kv-panel"></div>

    <div>
      <div class="sec-hd">
        <h3>Recent requests</h3>
        <div style="display:flex;align-items:center;gap:12px">
          <span id="req-totals"></span>
          <button type="button" class="pill-btn" id="req-all" hidden>Show all</button>
        </div>
      </div>
      <div class="table-wrap" id="req-wrap">
        <table class="btbl">
          <thead>
            <tr>
              <th>Time</th>
              <th>Slot</th>
              <th>Status</th>
              <th class="r">Prompt</th>
              <th class="r">Reused</th>
              <th class="r">Output</th>
              <th class="r">Prefill t/s</th>
              <th class="r">Decode t/s</th>
              <th class="r" id="req-hit">VRAM hit</th>
              <th class="r" id="req-spec">Spec</th>
              <th class="r">Duration</th>
            </tr>
          </thead>
          <tbody id="req-body"><tr><td colspan="11" class="muted">No requests yet</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Tab 3: API Request Transcript Inspector -->
  <section class="tab-panel" id="panel-requests">
    <div class="insp-layout">
      <aside class="insp-side">
        <div class="sec-hd" style="margin:0">
          <h3>API Transcripts</h3>
          <span id="insp-count">0 calls</span>
        </div>
        <input class="lm-input" id="insp-search" type="search" placeholder="Search prompts, models, APIs (/)">
        <div class="insp-filters" id="insp-filters">
          <button class="pill-btn is-active" data-f="all" type="button">All</button>
          <button class="pill-btn" data-f="active" type="button">Active</button>
          <button class="pill-btn" data-f="error" type="button">Errors</button>
          <button class="pill-btn" data-f="tools" type="button">Tools</button>
        </div>
        <div class="insp-list" id="insp-list">
          <div class="muted small" style="padding:12px">Waiting for API requests&hellip;</div>
        </div>
      </aside>

      <section class="insp-main">
        <div class="insp-head">
          <div class="insp-head__top">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <strong id="insp-title">Select a request</strong>
              <span class="api-tag" id="insp-api" hidden></span>
              <span class="st-badge" id="insp-status" hidden></span>
            </div>
            <span class="muted small mono" id="insp-time"></span>
          </div>
          <div class="insp-metrics" id="insp-metrics"></div>
        </div>
        <div class="insp-subbar">
          <div class="insp-subtabs" id="insp-subtabs">
            <button class="pill-btn is-active" data-sub="transcript" type="button">Transcript <span class="muted">1</span></button>
            <button class="pill-btn" data-sub="tools" type="button">Tools <span class="muted" id="insp-tools-cnt">2</span></button>
            <button class="pill-btn" data-sub="req" type="button">Request JSON <span class="muted">3</span></button>
            <button class="pill-btn" data-sub="resp" type="button">Response JSON <span class="muted">4</span></button>
          </div>
          <button class="pill-btn" id="insp-copy" type="button" title="Copy current pane (c)">Copy</button>
        </div>
        <div class="insp-body" id="insp-body">
          <div class="muted">Send a chat or agent request to inspect live transcripts, tool schemas, and raw JSON.</div>
        </div>
      </section>
    </div>
  </section>

  <!-- Tab 4: Live Server Logs -->
  <section class="tab-panel" id="panel-logs">
    <div class="logs-wrap">
      <div class="logs-toolbar">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <h3 style="font:500 11.5px/1 var(--lm-mono);color:var(--fg-2);text-transform:uppercase;letter-spacing:.1em">Server logs</h3>
          <div class="insp-filters" id="log-filters">
            <button class="pill-btn is-active" data-lvl="ALL" type="button">All</button>
            <button class="pill-btn" data-lvl="INF" type="button">INFO</button>
            <button class="pill-btn" data-lvl="WRN" type="button">WARN</button>
            <button class="pill-btn" data-lvl="ERR" type="button">ERR</button>
            <button class="pill-btn" data-lvl="DBG" type="button">DBG</button>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
          <input class="lm-input" id="log-search" type="search" placeholder="Filter logs…" style="width:200px">
          <button class="pill-btn is-active" id="log-follow" type="button">Auto-scroll</button>
          <button class="pill-btn" id="log-copy" type="button">Copy</button>
          <button class="pill-btn" id="log-clear" type="button">Clear view</button>
        </div>
      </div>
      <div class="logs-stream" id="log-stream">
        <div class="muted small" style="padding:10px">Connecting to server log ring&hellip;</div>
      </div>
    </div>
  </section>
</main>

<footer class="tail">
  <button type="button" class="ticker" id="log-ticker" title="Open Server Logs (L)">
    <span class="log-lvl INF" id="ticker-lvl">INF</span>
    <span class="log-ts" id="ticker-ts">--:--:--</span>
    <span class="ticker-msg" id="ticker-msg">Waiting for server logs&hellip;</span>
  </button>
  <span class="tail-tot" id="tail-totals"></span>
</footer>

<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n, d = 0) => (n == null || !Number.isFinite(n)) ? '–' : Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const gb  = (b, d = 1) => (b == null || !Number.isFinite(b)) ? '–' : (b / (1024 ** 3)).toFixed(d);
const mb  = (b, d = 1) => (b == null || !Number.isFinite(b)) ? '–' : (b / (1024 ** 2)).toFixed(d);
const ctxfmt = (n) => !n ? '' : (n >= 1024 ? `${Math.round(n / 1024)}K` : String(n));

$('btn-theme').onclick = () => {
  const cur = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = cur;
  try {
    const cfg = JSON.parse(localStorage.getItem('LlamaUi.config') || '{}') || {};
    cfg.theme = cur;
    localStorage.setItem('LlamaUi.config', JSON.stringify(cfg));
  } catch (e) {}
};

const MAX_PTS = 120; // ~60s at 500ms SSE ticks
const hist = { dec: [], pre: [], diskR: [], diskW: [] };
const gpuHist = new Map(); // idx -> { util:[], pwr:[], temp:[] }
const slotHist = new Map(); // id -> { dec:[], win:[] }
let reqShowAll = false;
let lastStatus = null;
let hexMapKey = '';
let sleepBusy = false;
let activeModelName = null;
let wasModelTransition = false;

function pushArr(arr, v, cap = MAX_PTS) {
  arr.push(v == null || !Number.isFinite(v) ? 0 : v);
  if (arr.length > cap) arr.shift();
}

function buildPath(values, W, H, maxVal) {
  const v = values || [];
  if (v.length < 2) return { line: '', area: '', top: maxVal || 1 };
  const top = Math.max(maxVal || 0, ...v, 1);
  const pad = 4;
  const pts = v.map((x, i) => [
    (i / (v.length - 1)) * W,
    (H - pad) - (Math.min(x, top) / top) * (H - pad * 2)
  ]);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
  return { line, area: `${line}L${W},${H}L0,${H}Z`, top };
}

// ---------- Expert Honeycomb (preserving user's exact 0.38 + 0.48 RAM opacity) ----------
function hexLayout(N, W, H, g = 2.2) {
  let best = null;
  for (let c = 8; c <= 64; c++) {
    const w = W / (c + 0.5) - g;
    const r = Math.ceil(N / c);
    const h = w * 1.1547;
    const need = r * (h * 0.75 + g * 0.87) + h * 0.25;
    if (w > 4 && need <= H && (!best || w > best.w)) best = { c, r, w, h };
  }
  return best || { c: 30, r: Math.ceil(N / 30), w: 9, h: 10.4 };
}

function buildHexMap(N) {
  const el = $('exp-map');
  if (!el) return false;
  const W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return false;
  const key = `${N}|${W}x${H}`;
  if (key === hexMapKey) return true;
  hexMapKey = key;
  const { c, r, w, h } = hexLayout(N, W, H), g = 2.2;
  const sx = w + g, sy = h * 0.75 + g * 0.87;
  const usedW = c * sx + sx * 0.5 - g, usedH = r * sy + h * 0.25;
  const ox = (W - usedW) * 0.5, oy = (H - usedH) * 0.5;
  const pts = (cx, cy) => [0, 1, 2, 3, 4, 5].map((k) => {
    const a = (Math.PI / 3) * k - Math.PI / 2;
    return `${(cx + Math.cos(a) * h * 0.5).toFixed(1)},${(cy + Math.sin(a) * h * 0.5).toFixed(1)}`;
  }).join(' ');
  let polys = '';
  for (let i = 0; i < N; i++) {
    const row = Math.floor(i / c), col = i % c;
    polys += `<polygon points="${pts(ox + w * 0.5 + col * sx + (row % 2 ? sx * 0.5 : 0), oy + h * 0.5 + row * sy)}"/>`;
  }
  el.classList.remove('eased');
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${polys}</svg>`;
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add('eased')));
  return true;
}

function paintHexMap(cls, op) {
  if (!buildHexMap(cls.length)) return;
  const polys = $('exp-map').querySelectorAll('polygon');
  for (let i = 0; i < polys.length; i++) {
    const p = polys[i];
    if (p.getAttribute('class') !== cls[i]) p.setAttribute('class', cls[i]);
    if (p.style.fillOpacity !== op[i]) p.style.fillOpacity = op[i];
  }
}

function renderExperts(d) {
  const em   = d && d.experts_map;
  const vram = (d && d.vram) || {};
  const leg  = $('exp-leg');
  const foot = $('exp-foot');
  const mapEl = $('exp-map');

  if (d && (d.status === 'unloaded' || d.status === 'sleeping')) {
    $('exp-title').textContent = 'Experts';
    $('exp-sub').textContent = d.status === 'sleeping' ? 'model sleeping · KV in RAM' : '';
    $('exp-sub').title = '';
    leg.innerHTML = '';
    foot.innerHTML = d.status === 'sleeping'
      ? `<span>Model evicted from VRAM · ${fmt((d.sleep && d.sleep.kv_states_saved) || 0)} KV states saved (${fmt((d.sleep && d.sleep.kv_cache_mib) || 0, 1)} MiB)</span>`
      : '<span>No model loaded</span>';
    const cls = Array(240).fill('off');
    paintHexMap(cls, cls.map(() => ''));
    return;
  }

  // loading: show live loading progress + GPU VRAM fill instead of empty hex placeholders
  if (d && (d.status === 'loading' || (d.live && d.live.state === 'loading'))) {
    const ld = d.loading || {};
    const stageLbl = ld.stage === 'text_model' ? 'weights' : ld.stage === 'spec_model' ? 'draft model' : ld.stage === 'mmproj_model' ? 'vision proj' : (ld.stage || 'model');
    const pct = ld.progress != null ? Math.min(100, Math.max(0, Math.round(ld.progress * 100))) : null;
    const gpus = (d && d.gpus) || [];
    const totV = gpus.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
    const useV = gpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
    const vPct = totV > 0 ? Math.min(100, (100 * useV) / totV) : 0;
    const loadFmt = (sec) => sec < 60 ? `${Math.round(sec)}s` : `${Math.floor(sec / 60)}m${Math.round(sec % 60)}s`;

    $('exp-title').textContent = 'Residency';
    $('exp-sub').textContent = pct != null ? (pct >= 100 ? 'Preparing context…' : `Loading ${stageLbl} · ${pct}%`) : `Loading ${stageLbl}…`;
    $('exp-sub').title = '';
    leg.innerHTML =
      `<div><span><i style="--c:var(--info)"></i>Stage</span><b>${esc(pct != null && pct >= 100 ? 'Context init' : stageLbl)}</b></div>` +
      (pct != null ? `<div><span>Progress</span><b>${pct}%</b></div>` : '') +
      (totV > 0 ? `<div><span><i style="--c:var(--t-vram)"></i>VRAM</span><b>${gb(useV)} / ${gb(totV, 0)} GB</b></div>` : '');
    hexMapKey = '';
    mapEl.classList.remove('eased');
    mapEl.title = '';
    mapEl.innerHTML = `<div class="res-view">
      <div class="res-gpu">
        <div class="res-gpu-hd"><span>Loading <b>${esc((d.model && (modelAliases[d.model.name] || d.model.name)) || 'model')}</b></span><span>${pct != null ? pct + '%' : '…'}${ld.elapsed_s != null ? ' · ' + loadFmt(ld.elapsed_s) : ''}</span></div>
        <div class="res-bar"><i style="width:${pct != null ? pct : 15}%;background:var(--info)"></i></div>
      </div>
      ${totV > 0 ? `<div class="res-gpu">
        <div class="res-gpu-hd"><span>GPU VRAM</span><span><b>${gb(useV)}</b> / ${gb(totV, 0)} GB (${vPct.toFixed(0)}%)</span></div>
        <div class="res-bar"><i style="width:${vPct.toFixed(1)}%;background:var(--t-vram)"></i></div>
      </div>` : ''}
    </div>`;
    foot.innerHTML = `<span>${pct != null && pct >= 100 ? 'Initializing KV cache & compute buffers…' : `Loading ${esc(stageLbl)} into memory…`}</span><span>Live telemetry</span>`;
    return;
  }

  const eng = d && d.engram_map && Array.isArray(d.engram_map.heat) && d.engram_map.heat.length > 0 ? d.engram_map : null;
  const engLegHtml = eng
    ? `<div><span><i style="--c:var(--t-engram);opacity:.78;box-shadow:inset 0 0 0 1px var(--t-engram-stroke)"></i>Engram</span><b>${(eng.resident_pct || 0).toFixed(0)}% ${eng.on_gpu ? 'VRAM' : 'RAM'}</b></div>`
    : '';
  const engSub = eng
    ? ` · Engram ${(eng.resident_mib / 1024).toFixed(1)}/${(eng.total_mib / 1024).toFixed(1)} GiB`
    : '';

  if (em && Array.isArray(em.tier) && em.tier.length > 0) {
    $('exp-title').textContent = 'Experts';
    const pinSub = (em.total_blob_mib > 0 && em.disk > 0)
      ? ` · pinned ${(em.pinned_mib / 1024).toFixed(1)} / ${(em.total_blob_mib / 1024).toFixed(1)} GiB`
      : '';
    const capSub = vram.expert_slots_full > 0 ? ` · Max ${fmt(vram.expert_slots_full)}` : '';
    const subEl = $('exp-sub');
    subEl.textContent = `${fmt(em.vram)} / ${fmt(em.total)} in VRAM${capSub}${pinSub}${engSub}`;
    subEl.title = capSub ? `Max ${fmt(vram.expert_slots_full)} = expert cache slots reachable at zero reserve.` : '';
    const tot = em.total || em.tier.length;
    const vramPct = tot > 0 ? (100 * (em.vram || 0)) / tot : 0;
    const ramPct  = tot > 0 ? (100 * (em.ram  || 0)) / tot : 0;
    const diskPct = tot > 0 ? (100 * (em.disk || 0)) / tot : 0;
    const hitPct  = vram.hit_rate != null ? (100 * vram.hit_rate) : null;
    leg.innerHTML =
      `<div><span><i style="--c:var(--t-vram);opacity:.78"></i>VRAM</span><b>${vramPct.toFixed(1)}%</b></div>` +
      `<div><span><i style="--c:var(--t-ram);opacity:.58"></i>RAM</span><b>${ramPct.toFixed(1)}%</b></div>` +
      (em.disk > 0 ? `<div><span><i style="--c:var(--t-disk);opacity:.72;box-shadow:inset 0 0 0 1px var(--t-disk-stroke)"></i>mmap</span><b>${diskPct.toFixed(1)}%</b></div>` : '') +
      engLegHtml +
      (hitPct != null ? `<div><span>Decode hit</span><b>${hitPct.toFixed(1)}%</b></div>` : '');
    const cls = em.tier.map((t, i) => `t${t <= 3 ? t : 1}${em.miss && em.miss[i] ? ' miss' : ''}`);
    const op  = em.tier.map((t, i) => {
      const h = (em.heat && em.heat[i]) || 0;
      if (t === 0) return (0.28 + 0.70 * (h / 15)).toFixed(2);
      if (t === 3) return (0.45 + 0.35 * (h / 15)).toFixed(2);
      return (0.38 + 0.48 * (h / 15)).toFixed(2);
    });
    if (eng) {
      for (let i = 0; i < eng.heat.length; i++) {
        cls.push('t4');
        op.push((0.18 + 0.76 * ((eng.heat[i] || 0) / 15)).toFixed(2));
      }
    }
    paintHexMap(cls, op);
    const missCount = em.miss ? em.miss.reduce((a, b) => a + (b ? 1 : 0), 0) : 0;
    foot.innerHTML =
      `<span>${fmt(em.sampled)} experts${eng ? ` + ${fmt(eng.sampled)} engram` : ''}</span>` +
      `<span>Brighter = hotter/warmer &middot; <i>outline</i> = recent miss${missCount ? ` (${missCount})` : ''}</span>`;
    mapEl.title = `${fmt(em.sampled)} of ${fmt(tot)} experts sampled. Teal: VRAM. Gray: pinned RAM. Recessed dark: unpinned MoE mmap.${eng ? ' Violet: Engram table (brighter = warm in RAM page cache, dim = cold on NVMe).' : ''} Ochre outline: recently fetched.`;
    return;
  }

  $('exp-title').textContent = vram.active ? 'Experts' : 'Residency';
  $('exp-sub').textContent = eng ? `Engram ${(eng.resident_mib / 1024).toFixed(1)} / ${(eng.total_mib / 1024).toFixed(1)} GiB in ${eng.on_gpu ? 'VRAM' : 'RAM'}` : '';
  $('exp-sub').title = '';
  const N = 240;
  const gpus = (d && d.gpus) || [];
  const gpuUsed = gpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
  if (gpuUsed > 0) {
    if (eng) {
      const gpuMib = gpuUsed / (1024 * 1024);
      const totMib = gpuMib + (eng.total_mib || 0);
      const vramPct = totMib > 0 ? (100 * gpuMib) / totMib : 100;
      leg.innerHTML =
        `<div><span><i style="--c:var(--t-vram)"></i>GPU VRAM</span><b>${vramPct.toFixed(1)}%</b></div>` +
        engLegHtml;
      const nGpu = Math.max(48, N - eng.heat.length);
      const cls = Array(nGpu).fill('t0 flat');
      const op  = Array(nGpu).fill('');
      for (let i = 0; i < eng.heat.length; i++) {
        cls.push('t4');
        op.push((0.18 + 0.76 * ((eng.heat[i] || 0) / 15)).toFixed(2));
      }
      paintHexMap(cls, op);
      foot.innerHTML = `<span>All MoE in VRAM (${gb(gpuUsed)} GB)</span><span>Violet: Engram (brighter = RAM page cache, dim = NVMe)</span>`;
      mapEl.title = `Teal: GPU VRAM (${gb(gpuUsed)} GB). Violet: Engram table (${(eng.resident_mib / 1024).toFixed(1)} / ${(eng.total_mib / 1024).toFixed(1)} GiB warm in ${eng.on_gpu ? 'VRAM' : 'RAM page cache'}).`;
    } else {
      const mmSwapped = !!(d && d.mmproj && d.mmproj.dense_swapped);
      const gpuTotal = gpus.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
      const gpuFree  = Math.max(0, gpuTotal - gpuUsed);
      const usedPct  = gpuTotal > 0 ? Math.min(100, (100 * gpuUsed) / gpuTotal) : 100;
      const barCol   = mmSwapped ? 'var(--warn)' : 'var(--t-vram)';
      const ram      = (d && d.ram) || {};

      $('exp-title').textContent = 'VRAM Residency';
      $('exp-sub').textContent = mmSwapped ? 'Swapped for mmproj' : 'Dense · 100% GPU';

      leg.innerHTML =
        `<div><span><i style="--c:${barCol}"></i>${mmSwapped ? 'Swapped' : 'Used'}</span><b>${usedPct.toFixed(0)}%</b></div>` +
        (gpuTotal > 0 ? `<div><span><i style="--c:var(--raised)"></i>Free</span><b>${gb(gpuFree)} GB</b></div>` : '') +
        (ram.process_rss_bytes > 0 ? `<div><span>Host RSS</span><b>${gb(ram.process_rss_bytes)} GB</b></div>` : '');

      const gpuBars = gpus.map((g) => {
        const gTot = g.vram_total_bytes || 0;
        const gUse = g.vram_used_bytes || 0;
        const gPct = gTot > 0 ? Math.min(100, (100 * gUse) / gTot) : 0;
        const gLbl = gpus.length > 1 ? `GPU ${g.index}` : (g.name ? g.name.replace(/^NVIDIA\s+GeForce\s+/i, '') : 'GPU 0');
        return `<div class="res-gpu">
          <div class="res-gpu-hd"><span>${esc(gLbl)}</span><span><b>${gb(gUse)}</b> / ${gb(gTot, 0)} GB${gpus.length > 1 ? ` (${gPct.toFixed(0)}%)` : ''}</span></div>
          <div class="res-bar"><i style="width:${gPct.toFixed(1)}%;background:${barCol}"></i></div>
        </div>`;
      }).join('');

      hexMapKey = '';
      mapEl.classList.remove('eased');
      mapEl.innerHTML = `<div class="res-view">${gpuBars}</div>`;
      mapEl.title = mmSwapped
        ? 'Dense weights temporarily swapped out of VRAM while mmproj encodes.'
        : `All model weights resident in GPU VRAM (${gb(gpuUsed)} / ${gb(gpuTotal, 0)} GB used, ${gb(gpuFree)} GB free).`;
      foot.innerHTML = mmSwapped
        ? `<span>Weights temporarily swapped for mmproj</span><span>Restores after encode</span>`
        : `<span>All weights resident on GPU</span><span>No host spill</span>`;
    }
  } else {
    leg.innerHTML = '';
    const cls = Array(N).fill('off');
    paintHexMap(cls, cls.map(() => ''));
    foot.innerHTML = '<span>Waiting for GPU telemetry</span>';
  }
}

if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(() => {
    if ($('exp-map').querySelector('svg') && lastStatus) {
      hexMapKey = '';
      renderExperts(lastStatus);
    }
  }).observe($('exp-map'));
}

// ---------- Per-Slot Cards (MTP / Speculative + Context + Phase + Session Affinity) ----------
function phaseInfo(phase) {
  if (!phase || phase === 'idle') return ['idle', 'Idle'];
  if (phase === 'reading') return ['reading', 'Prefill'];
  if (phase === 'generating') return ['answering', 'Decode'];
  if (phase === 'queued') return ['thinking', 'Queued'];
  if (phase === 'thinking') return ['thinking', 'Thinking'];
  if (phase === 'answering') return ['answering', 'Decode'];
  if (phase.startsWith('tool:')) return ['tool', 'Tool: ' + phase.slice(5)];
  if (phase === 'tool_call') return ['tool', 'Tool call'];
  return ['answering', phase];
}

function shortSess(id) {
  if (!id) return '';
  return id.length > 16 ? id.slice(0, 14) + '\u2026' : id;
}

function ageFmt(epochS) {
  if (!epochS) return '';
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - epochS));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  return `${Math.floor(diff / 3600)}h ago`;
}

function renderSlots(d) {
  const details = Array.isArray(d.slot_details) ? d.slot_details : [];
  const wrap = $('slot-cards');
  const n = details.length;
  wrap.className = 'scards' + (n === 2 ? ' n2' : n === 3 ? ' n3' : n >= 4 ? ' n4' : '');
  const activeCnt = details.filter((s) => s.state !== 'idle').length;
  const scEl = $('tab-slot-cnt');
  scEl.textContent = activeCnt > 0 ? `${activeCnt}/${n}` : String(n);
  scEl.className = 'tab-cnt' + (activeCnt > 0 ? ' live' : '');

  if (!n) {
    const emptyMsg = d.status === 'sleeping'
      ? 'Server is sleeping — KV cache preserved in RAM. Click Wake or POST /wake to resume.'
      : d.status === 'loading'
      ? 'Loading model — slots will appear when ready.'
      : d.status === 'unloaded'
      ? 'No model loaded.'
      : 'No active slots.';
    wrap.innerHTML = `<div class="muted small mono">${emptyMsg}</div>`;
  } else {
    for (const s of details) {
      if (!slotHist.has(s.id)) slotHist.set(s.id, { dec: [], pre: [], win: [] });
      const sh = slotHist.get(s.id);
      pushArr(sh.dec, s.state === 'generating' ? (s.decode_tps || 0) : 0, 80);
      pushArr(sh.pre, s.state === 'reading' ? (s.prefill_tps || 0) : 0, 80);
      const ah = Array.isArray(s.accept_hist) && s.accept_hist.length ? s.accept_hist[s.accept_hist.length - 1] : 0;
      pushArr(sh.win, s.state === 'generating' ? ah : 0, 80);
    }

    wrap.innerHTML = details.map((s) => {
    const isBusy = s.state !== 'idle';
    const isGen  = s.state === 'generating';
    const isPre  = s.state === 'reading';
    const [pCls, pLabel] = phaseInfo(s.phase || s.state);
    const maxCtx = s.n_ctx || (d.model && d.model.n_ctx) || 0;
    const cached = s.prompt_cached || 0;
    const read   = s.prompt_read || 0;
    const gen    = s.generated || 0;
    const kvTok  = s.kv_tokens || 0;
    const used   = isBusy ? Math.min(maxCtx || (cached + read + gen), cached + read + gen) : Math.min(maxCtx || kvTok, kvTok);
    const pctC   = maxCtx > 0 ? Math.min(100, (100 * (isBusy ? cached : kvTok)) / maxCtx) : 0;
    const pctR   = isBusy && maxCtx > 0 ? Math.min(100 - pctC, (100 * read) / maxCtx) : 0;
    const pctG   = isBusy && maxCtx > 0 ? Math.min(100 - pctC - pctR, (100 * gen) / maxCtx) : 0;
    const pctTot = maxCtx > 0 ? Math.min(100, (100 * used) / maxCtx) : 0;

    const dTok = s.draft_tokens || 0;
    const dAcc = s.draft_accepted || 0;
    const dRej = Math.max(0, dTok - dAcc);
    const dSteps = s.draft_verif_steps || 0;
    const accPct = dTok > 0 ? (100 * dAcc) / dTok : null;
    const tokPerStep = dSteps > 0 ? (1.0 + dAcc / dSteps) : null;
    const perPos = Array.isArray(s.accept_per_pos) ? s.accept_per_pos : [];

    const posHtml = perPos.length && dSteps > 0
      ? `<div class="pos-hist">${perPos.slice(0, 8).map((c, idx) => {
          const r = Math.min(100, (100 * c) / dSteps);
          return `<div class="pos-col" title="Draft pos ${idx}: ${r.toFixed(1)}% (${fmt(c)}/${fmt(dSteps)})">
            <div class="pos-bar" style="height:${Math.max(4, r).toFixed(0)}%;opacity:${(0.35 + 0.65 * (r / 100)).toFixed(2)}"></div>
            <span class="pos-lbl">p${idx}</span>
          </div>`;
        }).join('')}</div>`
      : `<div class="muted small mono" style="padding:6px 0">${dTok > 0 ? 'Collecting steps…' : 'No speculative drafts yet'}</div>`;

    const sh = slotHist.get(s.id) || { dec: [], pre: [], win: [] };
    const sp = buildPath(sh.dec, 240, 34, 0);
    const spPre = buildPath(sh.pre || [], 240, 34, 0);
    const maxW = Math.max(4, ...(sh.win || [0]));
    const ticks = (sh.win || []).map((w, i) => {
      if (!w) return '';
      const x = sh.win.length > 1 ? (i / (sh.win.length - 1)) * 240 : 0;
      const h = Math.min(14, (w / maxW) * 14);
      return `<line x1="${x.toFixed(1)}" y1="34" x2="${x.toFixed(1)}" y2="${(34 - h).toFixed(1)}" stroke="var(--fg-3)" stroke-width="1.2" opacity=".45"/>`;
    }).join('');

    const ckCnt = s.checkpoints_count || 0;
    const ckBytes = s.checkpoints_bytes || 0;
    const ckPos = Array.isArray(s.checkpoints_pos) ? s.checkpoints_pos : [];
    const ckTitle = ckPos.length ? `Checkpoint positions: ${ckPos.map((p) => fmt(p)).join(', ')}` : 'No checkpoints yet';

    const cardCls = isGen ? ' is-gen' : (isPre ? ' is-pre' : ' idle');
    const prePct = isPre && (s.prompt_total || 0) > 0
      ? Math.min(100, (100 * (cached + read)) / s.prompt_total)
      : null;

    const speedHdr = isPre ? 'Prefill <span>live</span>' : (isGen ? 'Decode <span>live</span>' : 'Speed <span>last</span>');
    const speedXl  = isPre
      ? `<div class="scard-xl hot-pre">${s.prefill_tps > 0 ? fmt(s.prefill_tps) : '&ndash;'}<small>t/s</small></div>`
      : `<div class="scard-xl${isGen ? ' hot' : ''}">${s.decode_tps > 0 ? fmt(s.decode_tps, 1) : '&ndash;'}<small>t/s</small></div>`;
    const speedRows = isPre
      ? `<div><dt>Progress</dt><dd><b>${fmt(cached + read)}</b> / ${fmt(s.prompt_total || 0)}${prePct != null ? ` (${prePct.toFixed(0)}%)` : ''}</dd></div>
         <div><dt>Decode</dt><dd>&ndash;</dd></div>`
      : `<div><dt>Prefill</dt><dd>${s.prefill_tps > 0 ? fmt(s.prefill_tps) + ' t/s' : '&ndash;'}</dd></div>
         <div><dt>Output</dt><dd>${fmt(gen)}${s.max_tokens > 0 ? ' / ' + fmt(s.max_tokens) : ''}</dd></div>`;

    return `<article class="scard${cardCls}">
      <div class="scard-hd">
        <b>Slot ${s.id}</b>
        <span class="phase-pill ${pCls}">${isBusy ? '<i class="pdot"></i>' : ''}${esc(pLabel)}</span>
        ${s.session_id ? `<span class="sess-pill pinned" title="Session KV affinity pinned to Slot ${s.id}: ${esc(s.session_id)}">affinity: ${esc(shortSess(s.session_id))}</span>` : ''}
        ${!isBusy && kvTok > 0 ? '<span class="phase-pill answering" title="Idle slot keeps its KV in VRAM — next request for this session resumes instantly">kv held</span>' : ''}
        ${!isBusy && kvTok === 0 && ckCnt === 0 && (s.prompt_total || 0) > 0 ? '<span class="phase-pill idle" title="KV evicted to the RAM prompt cache; restored on the next request">kv → ram</span>' : ''}
      </div>
      <div class="scard-secs">
        <div class="scard-sec">
          <h4>${speedHdr}</h4>
          ${speedXl}
          <dl class="kv-sm">
            ${speedRows}
          </dl>
        </div>
        <div class="scard-sec">
          <h4>Context <span>${fmt(pctTot, pctTot > 0 && pctTot < 1 ? 1 : 0)}%</span></h4>
          <div class="sbar" title="${isBusy ? `Cached ${fmt(cached)} · New ${fmt(read)} · Gen ${fmt(gen)}` : `Held KV ${fmt(kvTok)}`} / ${fmt(maxCtx)}">
            <i style="width:${pctC.toFixed(2)}%;background:${isBusy ? 'var(--ok)' : 'color-mix(in srgb, var(--ok) 55%, transparent)'}"></i>
            <i style="width:${pctR.toFixed(2)}%;background:var(--info)"></i>
            <i style="width:${pctG.toFixed(2)}%;background:var(--accent)"></i>
          </div>
          <dl class="kv-sm">
            ${isBusy
              ? `<div><dt>Cached</dt><dd><b>${fmt(cached)}</b></dd></div>
                 <div><dt>New / Gen</dt><dd>${fmt(read)} / ${fmt(gen)}</dd></div>`
              : `<div><dt>Held KV</dt><dd><b>${fmt(kvTok)}</b> tok</dd></div>`}
            <div title="${esc(ckTitle)}"><dt>Checkpoints</dt><dd><b>${ckCnt}</b>${ckBytes > 0 ? ` (${mb(ckBytes, 0)} MiB)` : ''}</dd></div>
          </dl>
        </div>
        <div class="scard-sec">
          <h4>Spec / MTP <span>${tokPerStep != null ? fmt(tokPerStep, 2) + ' tok/step' : ''}</span></h4>
          ${posHtml}
          <dl class="kv-sm">
            <div><dt>Accept</dt><dd><b>${accPct != null ? accPct.toFixed(1) + '%' : '&ndash;'}</b></dd></div>
            <div><dt>Acc / Rej</dt><dd>${fmt(dAcc)} / ${fmt(dRej)}</dd></div>
          </dl>
        </div>
      </div>
      <div class="slot-strip">
        <div class="slot-strip-hd"><span>60s decode (teal) + prefill (blue)</span><span>${sp.top > 1 ? fmt(sp.top, 0) + ' t/s' : (spPre.top > 1 ? fmt(spPre.top, 0) + ' pre' : '')}</span></div>
        <div class="slot-strip-ch">
          <svg viewBox="0 0 240 34" preserveAspectRatio="none">
            ${ticks}
            ${spPre.top > 0 ? `<path d="${spPre.area}" fill="var(--info)" opacity=".10"/><path d="${spPre.line}" fill="none" stroke="var(--info)" stroke-width="1.2" opacity=".75" vector-effect="non-scaling-stroke"/>` : ''}
            <path d="${sp.area}" fill="var(--accent)" opacity=".11"/>
            <path d="${sp.line}" fill="none" stroke="var(--accent)" stroke-width="1.4" vector-effect="non-scaling-stroke"/>
          </svg>
        </div>
      </div>
    </article>`;
    }).join('');
  }

  // Render KV & RAM Prompt Cache summary panel
  const kv = d.kv_cache || null;
  const kvEl = $('kv-panel');
  if (!kv) {
    kvEl.hidden = true;
    return;
  }
  kvEl.hidden = false;
  const poolUsed = kv.pool_cells_used || 0;
  const poolTot  = kv.pool_cells_total || 0;
  const poolPct  = poolTot > 0 ? Math.min(100, (100 * poolUsed) / poolTot) : 0;

  const ramLim   = kv.ram_limit_mib != null ? kv.ram_limit_mib : 0;
  const ramBytes = kv.ram_bytes || 0;
  const ramMib   = ramBytes / (1024 * 1024);
  const ramPct   = ramLim > 0 ? Math.min(100, (100 * ramMib) / ramLim) : (ramBytes > 0 ? 100 : 0);
  const ramCapTxt = ramLim < 0 ? 'unlimited' : (ramLim === 0 ? 'off' : `${fmt(ramLim)} MiB cap`);

  const liveCk = kv.live_ckpt_count || 0;
  const liveCkMib = (kv.live_ckpt_bytes || 0) / (1024 * 1024);
  const totKvRamMib = (kv.total_kv_ram_bytes || 0) / (1024 * 1024);
  const states = Array.isArray(kv.states) ? kv.states : [];

  const slotPalette = ['var(--accent)', 'var(--info)', 'var(--warn)', 'var(--ok)'];
  const slotSegsHtml = poolTot > 0
    ? details.map((s, idx) => {
        const w = Math.min(100, (100 * (s.kv_tokens || 0)) / poolTot);
        if (w <= 0) return '';
        const col = slotPalette[idx % slotPalette.length];
        return `<i style="width:${w.toFixed(2)}%;background:${col}" title="Slot ${s.id}: ${fmt(s.kv_tokens || 0)} tok${s.session_id ? ' (' + esc(s.session_id) + ')' : ''}"></i>`;
      }).join('')
    : `<i style="width:${poolPct.toFixed(2)}%;background:var(--accent)"></i>`;

  const slotLegHtml = details.map((s, idx) => {
    const col = slotPalette[idx % slotPalette.length];
    const tokStr = (s.kv_tokens || 0) > 0 ? (ctxfmt(s.kv_tokens) || fmt(s.kv_tokens)) : '0';
    const tagStr = s.session_id ? ` · ${esc(shortSess(s.session_id))}` : '';
    const tipParts = [`Slot ${s.id}: ${fmt(s.kv_tokens || 0)} tok`];
    if (s.session_id) tipParts.push(`affinity ${s.session_id}`);
    return `<span title="${esc(tipParts.join(' · '))}"><i style="background:${col}"></i>S${s.id} <b>${tokStr}</b>${tagStr}</span>`;
  }).join('');

  const tierInit = kv.tier_init_cells || 0;
  const tierCur  = kv.tier_cur_cells || 0;
  const tierMax  = kv.tier_max_cells || 0;
  const hasTier  = tierCur > 0 && tierMax > tierInit;
  const tierBadge = hasTier
    ? `<span class="kv-tier-badge${tierCur > tierInit ? ' expanded' : ''}" title="Physical KV tier: ${fmt(tierCur)} / ${fmt(tierMax)} cells (init ${ctxfmt(tierInit) || fmt(tierInit)})">tier ${ctxfmt(tierCur) || fmt(tierCur)} / ${ctxfmt(tierMax) || fmt(tierMax)}</span>`
    : '';
  const tierMark = hasTier && poolTot > 0 && tierCur < poolTot
    ? `<span class="sbar-mark" style="left:${Math.min(100, (100 * tierCur) / poolTot).toFixed(2)}%" title="Physical KV tier cap: ${fmt(tierCur)} cells"></span>`
    : '';

  const statesHtml = states.length
    ? `<div class="kv-states">${states.slice(0, 8).map((st, idx) => {
        const aff = st.session_id
          ? `<span class="kv-st-aff" title="Session affinity: ${esc(st.session_id)}">affinity: ${esc(shortSess(st.session_id))}</span>`
          : '';
        const slotTag = st.slot_id >= 0
          ? `<span class="kv-st-slot" title="Saved from Slot ${st.slot_id}">S${st.slot_id}</span>`
          : '';
        const age = st.t_saved_s ? `<span class="kv-st-age">${ageFmt(st.t_saved_s)}</span>` : '';
        const tip = [
          `KV ${mb(st.data_bytes || 0, 1)} MiB + Checkpoints ${mb(st.ckpt_bytes || 0, 1)} MiB`,
          st.session_id ? `affinity: ${st.session_id}` : '',
          st.preview || ''
        ].filter(Boolean).join('\n');
        return `<div class="kv-state-row" title="${esc(tip)}">
          <span class="kv-st-id">#${idx + 1}</span>
          <b>${ctxfmt(st.tokens) || fmt(st.tokens)}</b>
          <span>${mb(st.bytes || 0, 0)} MiB</span>
          <span>${st.checkpoints} ckpt</span>
          ${aff}${slotTag}
          ${age}
        </div>`;
      }).join('')}${states.length > 8 ? `<div class="muted small mono">+${states.length - 8} more in RAM</div>` : ''}</div>`
    : `<div class="muted small mono">No evicted KV states in RAM</div>`;

  kvEl.innerHTML = `
    <div class="kv-blk">
      <div class="sec-hd" style="margin:0">
        <h3>KV Pool ${kv.unified ? '(-kvu)' : ''}${tierBadge}</h3>
        <span>${fmt(poolUsed)} / ${poolTot ? ctxfmt(poolTot) : '–'} (${poolPct.toFixed(1)}%)</span>
      </div>
      <div class="sbar" style="height:7px">${slotSegsHtml}${tierMark}</div>
      ${slotLegHtml ? `<div class="kv-slot-leg">${slotLegHtml}</div>` : ''}
      <dl class="kv-sm">
        <div><dt>Mode</dt><dd>${kv.unified ? 'Unified' : 'Per-slot'}${kv.cache_idle_slots_seconds > 0 ? ` · idle→RAM ${kv.cache_idle_slots_seconds}s` : (kv.cache_idle_slots ? ' · cache-idle-slots' : '')}</dd></div>
        ${hasTier ? `<div><dt>Physical KV tier</dt><dd><b>${ctxfmt(tierCur) || fmt(tierCur)}</b> / ${ctxfmt(tierMax) || fmt(tierMax)} (init ${ctxfmt(tierInit) || fmt(tierInit)})</dd></div>` : ''}
        <div><dt>Total KV+Ckpt RAM</dt><dd><b>${totKvRamMib >= 1024 ? (totKvRamMib / 1024).toFixed(2) + ' GiB' : fmt(totKvRamMib, 1) + ' MiB'}</b></dd></div>
      </dl>
    </div>
    <div class="kv-blk">
      <div class="sec-hd" style="margin:0">
        <h3>RAM Prompt Cache</h3>
        <span>${fmt(ramMib, 1)} MiB · ${ramCapTxt}</span>
      </div>
      <div class="sbar" style="height:7px"><i style="width:${ramPct.toFixed(2)}%;background:var(--ok)"></i></div>
      <dl class="kv-sm">
        <div><dt>Saved states</dt><dd><b>${fmt(kv.ram_states || 0)}</b> (${fmt(kv.ram_tokens || 0)} tok)</dd></div>
      </dl>
      ${statesHtml}
    </div>
    <div class="kv-blk">
      <div class="sec-hd" style="margin:0">
        <h3>Context Checkpoints</h3>
        <span>max ${fmt(kv.ckpt_max || 0)} · step ${ctxfmt(kv.ckpt_min_step || 0) || fmt(kv.ckpt_min_step || 0)}</span>
      </div>
      <dl class="kv-sm">
        <div><dt>Live slot checkpoints</dt><dd><b>${fmt(liveCk)}</b> (${fmt(liveCkMib, 1)} MiB RAM)</dd></div>
        <div><dt>Prompt-cache checkpoints</dt><dd><b>${fmt(kv.ram_ckpt_count || 0)}</b> unique in RAM</dd></div>
        <div><dt>Coverage</dt><dd>${kv.ckpt_max && kv.ckpt_min_step ? ctxfmt(kv.ckpt_max * kv.ckpt_min_step) : '–'}</dd></div>
      </dl>
    </div>`;
}

// ---------- Hardware Diagnostics Tab (NVML GPUs + RAM Breakdown + CPU + Disk) ----------
function renderHardware(d) {
  const gpus = d.gpus || [];
  const ram  = d.ram  || {};
  const cpu  = d.cpu  || {};
  const disk = d.disk || {};

  // Update history regardless of active tab so sparklines are warm when opened
  for (const g of gpus) {
    if (!gpuHist.has(g.index)) gpuHist.set(g.index, { util: [], pwr: [], temp: [] });
    const gh = gpuHist.get(g.index);
    pushArr(gh.util, g.gpu_util_pct >= 0 ? g.gpu_util_pct : 0);
    pushArr(gh.pwr,  g.power_w >= 0 ? g.power_w : 0);
    pushArr(gh.temp, g.temp_c >= 0 ? g.temp_c : 0);
  }
  pushArr(hist.diskR, disk.read_mb_s >= 0 ? disk.read_mb_s : 0);
  pushArr(hist.diskW, disk.write_mb_s >= 0 ? disk.write_mb_s : 0);

  const hasExpertMap = !!(d.experts_map && Array.isArray(d.experts_map.tier) && d.experts_map.tier.length > 0);
  const hasEngram = !!(d.engram_map && Array.isArray(d.engram_map.heat) && d.engram_map.heat.length > 0);
  const showHwVramBar = hasExpertMap || hasEngram || d.status === 'unloaded' || d.status === 'sleeping' || gpus.length > 1;

  const gWrap = $('hw-gpus');
  gWrap.className = 'hw-gpus' + (gpus.length > 1 ? ' multi' : '');
  if (!gpus.length) {
    gWrap.innerHTML = '<div class="muted small mono">No GPU telemetry available.</div>';
  } else {
    gWrap.innerHTML = gpus.map((g) => {
      const gh = gpuHist.get(g.index) || { util: [], pwr: [], temp: [] };
      const pUtil = buildPath(gh.util, 200, 52, 100);
      const pwrCap = g.power_limit_w > 0 ? g.power_limit_w : 450;
      const pwrTop = Math.max(pwrCap * 1.05, ...gh.pwr, 50);
      const pPwr  = buildPath(gh.pwr, 200, 52, pwrTop);
      const capY  = (52 - 4) - (Math.min(pwrCap, pwrTop) / pwrTop) * (52 - 8);
      const pTemp = buildPath(gh.temp, 200, 52, 95);

      const vPct = g.vram_total_bytes > 0 ? (100 * g.vram_used_bytes) / g.vram_total_bytes : 0;
      const thr = Array.isArray(g.throttle_reasons) ? g.throttle_reasons : [];
      const thrHtml = thr.length
        ? thr.map((r) => `<span class="st-badge warn">${esc(r.replace(/_/g, ' '))}</span>`).join(' ')
        : `<span class="st-badge ok">no throttle</span>`;
      const pcieStr = g.pcie_gen > 0 ? `Gen${g.pcie_gen}${g.pcie_width > 0 ? ' x' + g.pcie_width : ''}` : '–';
      const rxStr = g.pcie_rx_mb_s >= 0 ? `${fmt(g.pcie_rx_mb_s, g.pcie_rx_mb_s < 10 ? 1 : 0)} MB/s` : '–';
      const txStr = g.pcie_tx_mb_s >= 0 ? `${fmt(g.pcie_tx_mb_s, g.pcie_tx_mb_s < 10 ? 1 : 0)} MB/s` : '–';

      return `<div class="hw-gpu">
        <div class="hw-gpu-hd">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
            <span class="hw-gpu-name">GPU ${g.index} · ${esc(g.name)}</span>
            ${thrHtml}
          </div>
          <div class="hw-gpu-meta">
            ${showHwVramBar ? `<span>VRAM <b>${gb(g.vram_used_bytes)}</b> / ${gb(g.vram_total_bytes)} GB (${vPct.toFixed(0)}%)</span>` : ''}
            ${g.driver_version ? `<span>Driver <b>${esc(g.driver_version)}</b></span>` : ''}
            ${g.cuda_version ? `<span>CUDA <b>${esc(g.cuda_version)}</b></span>` : ''}
          </div>
        </div>
        ${showHwVramBar ? `<div class="sbar" style="height:6px"><i style="width:${vPct.toFixed(1)}%;background:var(--accent)"></i></div>` : ''}
        <div class="hw-specs">
          <span>SM <b>${g.sm_clock_mhz > 0 ? g.sm_clock_mhz + ' MHz' : '–'}</b></span>
          <span>Mem <b>${g.mem_clock_mhz > 0 ? g.mem_clock_mhz + ' MHz' : '–'}</b></span>
          <span>Mem Util <b>${g.mem_util_pct >= 0 ? g.mem_util_pct + '%' : '–'}</b></span>
          <span>PCIe <b>${esc(pcieStr)}</b></span>
          <span>RX <b>${rxStr}</b></span>
          <span>TX <b>${txStr}</b></span>
        </div>
        <div class="hw-charts">
          <div class="hw-met">
            <div class="hw-met-row"><span>GPU Util</span><span class="val">${g.gpu_util_pct >= 0 ? g.gpu_util_pct + '%' : '–'}</span></div>
            <div class="hw-ch"><svg viewBox="0 0 200 52" preserveAspectRatio="none">
              <path d="${pUtil.area}" fill="var(--accent)" opacity=".14"/>
              <path d="${pUtil.line}" fill="none" stroke="var(--accent)" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
            </svg></div>
          </div>
          <div class="hw-met">
            <div class="hw-met-row"><span>Power</span><span class="sub">${g.power_limit_w > 0 ? 'cap ' + fmt(g.power_limit_w) + 'W' : ''}</span><span class="val">${g.power_w >= 0 ? fmt(g.power_w) + ' W' : '–'}</span></div>
            <div class="hw-ch"><svg viewBox="0 0 200 52" preserveAspectRatio="none">
              ${g.power_limit_w > 0 ? `<line x1="0" y1="${capY.toFixed(1)}" x2="200" y2="${capY.toFixed(1)}" stroke="var(--warn)" stroke-width="1" stroke-dasharray="4 3" opacity=".7"/>` : ''}
              <path d="${pPwr.area}" fill="var(--info)" opacity=".14"/>
              <path d="${pPwr.line}" fill="none" stroke="var(--info)" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
            </svg></div>
          </div>
          <div class="hw-met">
            <div class="hw-met-row"><span>Temperature</span><span class="val">${g.temp_c >= 0 ? g.temp_c + ' °C' : '–'}</span></div>
            <div class="hw-ch"><svg viewBox="0 0 200 52" preserveAspectRatio="none">
              <path d="${pTemp.area}" fill="var(--warn)" opacity=".14"/>
              <path d="${pTemp.line}" fill="none" stroke="var(--warn)" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
            </svg></div>
          </div>
        </div>
      </div>`;
    }).join('');
  }

  // RAM Breakdown
  const rt = ram.total_bytes || 0;
  const rProc = ram.process_rss_bytes || 0;
  const rOther = ram.other_bytes || 0;
  const rCache = ram.cached_bytes || 0;
  const rFree = ram.free_bytes || 0;
  const swapU = ram.swap_used_bytes || 0;
  const swapT = ram.swap_total_bytes || 0;
  $('hw-ram-sub').textContent = rt ? `${gb(ram.used_bytes || 0)} / ${gb(rt, 0)} GB used` : '–';
  if (rt > 0) {
    const pP = (100 * rProc) / rt;
    const pO = (100 * rOther) / rt;
    const pC = Math.min(100 - pP - pO, (100 * rCache) / rt);
    $('hw-ram-bar').innerHTML =
      `<i style="width:${pP.toFixed(2)}%;background:var(--accent)" title="llama-server RSS: ${gb(rProc)} GB"></i>` +
      `<i style="width:${pO.toFixed(2)}%;background:var(--info)" title="Other processes: ${gb(rOther)} GB"></i>` +
      `<i style="width:${pC.toFixed(2)}%;background:var(--ok)" title="OS Page Cache: ${gb(rCache)} GB"></i>`;
    const kvRamB = (d.kv_cache && d.kv_cache.total_kv_ram_bytes) || 0;
    $('hw-ram-leg').innerHTML =
      `<span><i style="--c:var(--accent)"></i>Server RSS <b>${gb(rProc)} GB</b>${kvRamB > 0 ? ` (KV+ckpt ${mb(kvRamB, 0)} MiB)` : ''}</span>` +
      `<span><i style="--c:var(--info)"></i>Other <b>${gb(rOther)} GB</b></span>` +
      `<span><i style="--c:var(--ok)"></i>Page cache <b>${gb(rCache)} GB</b></span>` +
      `<span><i style="--c:var(--surface-2)"></i>Free <b>${gb(rFree)} GB</b></span>` +
      (swapT > 0 ? `<span style="color:${swapU > 64 * 1048576 ? 'var(--warn)' : 'var(--fg-3)'}">Swap <b>${gb(swapU)} / ${gb(swapT, 0)} GB</b></span>` : '');
  }

  // CPU cores
  const cPct = cpu.util_pct != null && cpu.util_pct >= 0 ? cpu.util_pct : null;
  $('hw-cpu-sub').textContent = `${cPct != null ? fmt(cPct, 0) + '%' : '–'} · ${cpu.threads || 0} threads`;
  const cores = Array.isArray(cpu.cores_pct) ? cpu.cores_pct : [];
  $('hw-cpu-cores').innerHTML = cores.length
    ? cores.map((p, idx) => `<div class="cpu-core" title="Thread ${idx}: ${p.toFixed(0)}%"><i class="${p > 75 ? 'hot' : ''}" style="height:${Math.max(4, p).toFixed(0)}%"></i></div>`).join('')
    : '<div class="muted small mono">Per-core load unavailable</div>';

  // Disk I/O sparkline
  const dr = disk.read_mb_s >= 0 ? disk.read_mb_s : null;
  const dw = disk.write_mb_s >= 0 ? disk.write_mb_s : null;
  $('hw-disk-sub').textContent = dr != null ? `R ${fmt(dr, dr < 10 ? 1 : 0)} · W ${fmt(dw || 0, (dw || 0) < 10 ? 1 : 0)} MB/s` : '–';
  const diskTop = Math.max(10, ...hist.diskR, ...hist.diskW);
  const pDR = buildPath(hist.diskR, 200, 50, diskTop);
  const pDW = buildPath(hist.diskW, 200, 50, diskTop);
  $('disk-r-area').setAttribute('d', pDR.area);
  $('disk-r-line').setAttribute('d', pDR.line);
  $('disk-w-line').setAttribute('d', pDW.line);
}

// ---------- Apply Status Snapshot (from SSE /api/state/stream or fallback /v1/status) ----------
function resetModelScopedState(clearLogs = true) {
  hist.dec.length = 0;
  hist.pre.length = 0;
  slotHist.clear();
  reqShowAll = false;
  reqList = [];
  selectedReqId = null;
  selectedDetail = null;
  expandedTurns.clear();
  hexMapKey = '';
  $('vramMsg').textContent = '';
  if (clearLogs) {
    logSince = 0;
    logEntries = [];
    renderLogs();
  }
  renderReqList();
  renderDetail();
  refreshModelAliases();
  pollRequests(true);
  pollLogs();
}

function applyStatus(d) {
  const prevStatus = lastStatus;
  lastStatus = d;
  const live   = d.live   || {};
  const model  = d.model  || {};
  const totals = d.totals || {};
  const vram   = d.vram   || {};
  const mm     = d.mmproj || {};
  const gpus   = d.gpus   || [];
  const reqs   = d.requests || [];
  const sleep  = d.sleep  || {};
  const vc     = d.vision_cache || {};
  const last   = reqs.length ? reqs[0] : null;

  const isSleeping = d.status === 'sleeping' || !!sleep.sleeping;
  const isLoading  = d.status === 'loading' || live.state === 'loading';
  const isUnloaded = d.status === 'unloaded';

  // Detect model switch / unload / reload so stale charts, logs, and transcripts reset promptly
  if (isUnloaded || isLoading) {
    if (!wasModelTransition && activeModelName !== null) {
      wasModelTransition = true;
      resetModelScopedState(true);
    } else {
      wasModelTransition = true;
      if (isLoading && prevStatus && prevStatus.status !== 'loading') {
        refreshModelAliases();
        pollLogs();
      }
    }
  } else if (model.name) {
    if (activeModelName !== model.name || wasModelTransition) {
      const switched = activeModelName !== null || wasModelTransition;
      activeModelName = model.name;
      wasModelTransition = false;
      if (switched) resetModelScopedState(true);
    }
  }
  const ld         = d.loading || {};
  const rawState = isLoading ? 'loading' : (isSleeping ? 'sleeping' : (d.status === 'unloaded' ? 'unloaded' : (live.state || 'idle')));
  const state = live.queued > 0 && rawState === 'idle' ? 'queued' : rawState;

  // Header
  const mLabel = model.name ? (modelAliases[model.name] || model.name) : '';
  $('hdr-model').textContent = mLabel || (d.status === 'unloaded' ? 'Unloaded' : 'llama.cpp');
  const mSpecs = [];
  if (model.n_ctx) mSpecs.push(`${ctxfmt(model.n_ctx)} ctx`);
  if (model.n_ubatch) mSpecs.push(`ub ${model.n_ubatch}`);
  if (model.mtp_window > 0) mSpecs.push(`MTP ${ctxfmt(model.mtp_window)}`);
  $('hdr-spec').textContent = mSpecs.join(' · ');

  const slotDetails = Array.isArray(d.slot_details) ? d.slot_details : [];
  const nGen = live.n_generating != null ? live.n_generating : slotDetails.filter((s) => s.state === 'generating').length;
  const nPre = live.n_reading    != null ? live.n_reading    : slotDetails.filter((s) => s.state === 'reading').length;

  const hdrSt = $('hdr-state');
  hdrSt.dataset.s = state;
  const [, phTxt] = phaseInfo(live.phase || state);
  const loadStageLabel = (s) => s === 'text_model' ? 'weights' : s === 'spec_model' ? 'draft model' : s === 'mmproj_model' ? 'vision proj' : (s || 'model');
  const loadFmt = (sec) => sec < 60 ? `${Math.round(sec)}s` : `${Math.floor(sec / 60)}m${Math.round(sec % 60)}s`;
  const stText = (nGen > 0 && nPre > 0)
    ? `${nGen} decode \u00b7 ${nPre} prefill`
    : nGen > 1 ? `${nGen} decoding`
    : nPre > 1 ? `${nPre} prefilling`
    : state === 'generating' ? phTxt
    : state === 'reading' ? 'Prefilling'
    : state === 'queued' ? `Queued (${live.queued})`
    : state === 'loading' ? (ld.progress != null && ld.progress >= 1
        ? `Preparing context${ld.elapsed_s != null ? ` \u00b7 ${loadFmt(ld.elapsed_s)}` : ''}`
        : `Loading ${loadStageLabel(ld.stage)}`
          + (ld.progress != null ? ` \u00b7 ${Math.round(ld.progress * 100)}%` : '')
          + (ld.elapsed_s != null ? ` \u00b7 ${loadFmt(ld.elapsed_s)}` : ''))
    : state === 'sleeping' ? 'Sleeping (KV in RAM)'
    : state === 'unloaded' ? 'Unloaded'
    : 'Idle';
  $('hdr-state-txt').textContent = stText;

  // Sleep / Wake button
  const sBtn = $('btn-sleep');
  if (d.status === 'unloaded') {
    sBtn.hidden = true;
  } else {
    sBtn.hidden = false;
    if (!sleepBusy) {
      sBtn.disabled = isLoading || nGen > 0 || nPre > 0 || state === 'generating' || state === 'reading';
      sBtn.querySelector('.btn-txt').textContent = isSleeping ? 'Wake' : 'Sleep';
      sBtn.querySelector('.btn-ico').textContent = isSleeping ? '\u2600' : '\u263E';
      sBtn.className = 'hdr-btn' + (isSleeping ? ' accent' : '');
      sBtn.title = isSleeping
        ? `Reload model and keep ${fmt(sleep.kv_states_saved || 0)} RAM KV state(s)`
        : 'Discard model from VRAM while keeping KV cache in RAM';
    }
  }

  // Hero Col 1: Decode (consolidated across all decoding slots)
  const isDecoding = nGen > 0 || state === 'generating';
  const decVal = isDecoding && live.decode_tps > 0 ? live.decode_tps
               : (totals.decode_avg_tps > 0 ? totals.decode_avg_tps : (last && last.decode_tps > 0 ? last.decode_tps : null));
  const decEl = $('dec-val');
  decEl.className = 'hv big' + (isDecoding ? ' hot' : '');
  decEl.innerHTML = decVal == null ? '&ndash;' : `${fmt(decVal, 1)}<small>tok/s</small>`;
  $('dec-phase').textContent = nGen > 1 ? `${nGen} slots \u00b7 total`
    : (isDecoding ? 'live' : (totals.decode_avg_tps > 0 ? 'run avg' : ''));

  const activeSlot = slotDetails.find((s) => s.state === 'generating') || slotDetails[0];

  const decSubs = [];
  if (totals.decode_avg_tps > 0) decSubs.push(`avg <b>${fmt(totals.decode_avg_tps, 1)}</b>`);
  const mtpTok = totals.draft_tokens > 0 ? totals.draft_tokens : ((activeSlot && activeSlot.draft_tokens) || 0);
  const mtpAcc = totals.draft_tokens > 0 ? totals.draft_accepted : ((activeSlot && activeSlot.draft_accepted) || 0);
  const mtpSteps = totals.draft_tokens > 0 ? (totals.draft_verif_steps || 0) : ((activeSlot && activeSlot.draft_verif_steps) || 0);
  if (mtpTok > 0) {
    const acc = (100 * mtpAcc) / mtpTok;
    const tps = mtpSteps > 0 ? (1.0 + mtpAcc / mtpSteps) : null;
    decSubs.push(`MTP <b>${acc.toFixed(1)}%</b>${tps ? ` (${tps.toFixed(2)} tok/step)` : ''}`);
  }
  if (sleep.kv_states_saved > 0) decSubs.push(`RAM KV <b>${fmt(sleep.kv_cache_mib, 0)} MiB</b>`);
  $('dec-sub').innerHTML = decSubs.length ? decSubs.join(' · ') : (isDecoding ? 'Active decode' : (nPre > 0 || state === 'reading' ? 'Prefilling prompt' : 'Waiting for first request'));

  pushArr(hist.dec, isDecoding ? (live.decode_tps || 0) : 0);
  const pDec = buildPath(hist.dec, 240, 84, 0);
  $('dec-area').setAttribute('d', pDec.area);
  $('dec-line').setAttribute('d', pDec.line);
  $('dec-tk-top').textContent = pDec.top > 1 ? `${fmt(pDec.top, 0)}` : '';

  // Overlay active slot's recent accept-window ticks on hero decode chart
  const ah = (activeSlot && Array.isArray(activeSlot.accept_hist)) ? activeSlot.accept_hist : [];
  if (ah.length) {
    const maxW = Math.max(4, ...ah);
    $('dec-ticks').innerHTML = ah.map((w, i) => {
      const x = ah.length > 1 ? (i / (ah.length - 1)) * 240 : 0;
      const h = Math.min(20, (w / maxW) * 20);
      return `<line x1="${x.toFixed(1)}" y1="84" x2="${x.toFixed(1)}" y2="${(84 - h).toFixed(1)}" stroke="var(--fg-3)" stroke-width="1.3" opacity=".32"/>`;
    }).join('');
  } else {
    $('dec-ticks').innerHTML = '';
  }

  // Hero Col 2: Prefill & Memory (consolidated across all prefilling slots, independent of decode)
  const isPrefilling = nPre > 0 || state === 'reading';
  const prfVal = (isPrefilling || isDecoding) && live.prefill_tps > 0 ? live.prefill_tps
               : (totals.prefill_avg_tps > 0 ? totals.prefill_avg_tps : (last && last.prefill_tps > 0 ? last.prefill_tps : null));
  const preEl = $('pre-val');
  preEl.className = 'hv mid' + (isPrefilling ? ' hot' : '');
  preEl.innerHTML = prfVal == null ? '&ndash;' : `${fmt(prfVal)}<small>tok/s</small>`;
  const preTag = nPre > 1 ? `${nPre} slots \u00b7 total` : (isPrefilling ? 'live' : '');
  $('pre-meta').textContent = preTag;

  const preSubs = [];
  if (totals.prompt_tokens > 0) {
    const reusedPct = (100 * (totals.reused_tokens || 0)) / totals.prompt_tokens;
    preSubs.push(`KV reuse <b>${reusedPct.toFixed(0)}%</b>`);
  }
  if (vram.active && vram.hit_rate != null) preSubs.push(`MoE hit <b>${(100 * vram.hit_rate).toFixed(1)}%</b>`);
  if (vram.active) preSubs.push(`cache <b>${vram.expert_cache_mib >= 1024 ? (vram.expert_cache_mib / 1024).toFixed(1) + ' GiB' : fmt(vram.expert_cache_mib) + ' MiB'}</b>`);
  $('pre-sub').innerHTML = preSubs.length ? preSubs.join(' · ') : '&nbsp;';

  pushArr(hist.pre, isPrefilling ? (live.prefill_tps || 0) : 0);
  const pPre = buildPath(hist.pre, 240, 84, 0);
  $('pre-area').setAttribute('d', pPre.area);
  $('pre-line').setAttribute('d', pPre.line);
  $('pre-tk-top').textContent = pPre.top > 1 ? `${fmt(pPre.top, 0)}` : '';

  // Elastic VRAM inline bar
  const vInline = $('vram-inline');
  vInline.hidden = !vram.elastic;
  if (vram.elastic) {
    const resTotal = vram.reserve_mib  || 0;
    const resUser  = vram.user_reserve_mib || 0;
    const resHold  = vram.mmproj_hold_mib  || 0;
    const resBorr  = vram.borrow_mib        || 0;
    const resParts = [`user ${fmt(resUser)}`];
    if (resHold) resParts.push(`mmproj ${fmt(resHold)}`);
    if (resBorr) resParts.push(`borrow ${fmt(resBorr)}`);
    $('elastic-tag').innerHTML = (resUser || resHold || resBorr)
      ? `Reserve ${fmt(resTotal)} MiB <span class="tag-split">(${resParts.join(' + ')})</span>`
      : `Reserve ${fmt(resTotal)} MiB`;
    $('elastic-tag').title = `Effective reserve ${fmt(resTotal)} MiB = ${resParts.join(' + ')}.`
      + (resHold ? ' Full cache cannot clear an active mmproj hold; it is released when mmproj unloads.' : '');
    const devSel = $('devSelect');
    if (gpus.length && devSel.options.length === 1) {
      gpus.forEach((g) => {
        const opt = document.createElement('option');
        opt.value = String(g.index);
        opt.textContent = `GPU ${g.index}`;
        devSel.appendChild(opt);
      });
    }
  }

  // mmproj chip on tab bar; vision cache stats fold into its parens
  let mmTxt = mm.configured
    ? 'mmproj: ' + (mm.loaded ? (mm.on_gpu ? (mm.vram_swap ? 'GPU (swap)' : 'GPU') : 'CPU') : (mm.vram_swap ? 'swap' : 'on-demand'))
    : '';
  const vHits  = (vc.hits_layout || 0) + (vc.hits_embd || 0);
  const mmBits = [];
  if (mmTxt && (vc.embd_entries > 0 || vHits > 0)) mmBits.push(`vision cache ${vc.embd_entries || 0} embd / ${mb(vc.bytes || 0)} MiB`);
  if (mmTxt && vHits > 0) mmBits.push(`${fmt(vHits)} hits`);
  if (mmBits.length) mmTxt += ` (${mmBits.join(' · ')})`;
  $('mm-chip').textContent = mmTxt;

  // Hero Col 3: Experts Honeycomb
  renderExperts(d);

  // Tab 1: Per-Slot Cards + Recent Requests
  renderSlots(d);

  const anyHit  = reqs.some((x) => x.hit_rate != null);
  const anySpec = reqs.some((x) => x.draft_tokens > 0);
  $('req-hit').hidden  = !anyHit;
  $('req-spec').hidden = !anySpec;
  const colSpan = 9 + (anyHit ? 1 : 0) + (anySpec ? 1 : 0);
  if (!reqs.length) {
    $('req-body').innerHTML = `<tr><td colspan="${colSpan}" class="muted">No requests yet</td></tr>`;
  } else {
    const bMap = { stop: ['ok', 'Done'], length: ['', 'Max tok'], cancel: ['warn', 'Stopped'], error: ['err', 'Error'] };
    const rows = reqShowAll ? reqs : reqs.slice(0, 10);
    $('req-body').innerHTML = rows.map((x) => {
      const [cls, txt] = bMap[x.finish] || ['', x.finish || '–'];
      const t = x.time_s ? new Date(x.time_s * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '–';
      const slotTxt = x.slot_id != null && x.slot_id >= 0 ? `S${x.slot_id}` : '–';
      const slotTip = x.session_id ? `Slot ${x.slot_id} · affinity: ${esc(x.session_id)}` : (x.slot_id >= 0 ? `Slot ${x.slot_id}` : '');
      const hitStr  = x.hit_rate == null ? '–' : `${(x.hit_rate * 100).toFixed(1)}%`;
      const specStr = x.draft_tokens > 0 ? `${((100 * x.draft_accepted) / x.draft_tokens).toFixed(0)}%` : '–';
      return `<tr class="clickable" data-tid="${x.id || -1}" title="Inspect full transcript">
        <td>${esc(t)}</td>
        <td title="${slotTip}"><span class="kv-chip">${esc(slotTxt)}</span></td>
        <td><span class="st-badge ${cls}">${esc(txt)}</span></td>
        <td class="r">${fmt(x.prompt_tokens)}</td>
        <td class="r">${fmt(x.reused)}</td>
        <td class="r">${fmt(x.output_tokens)}</td>
        <td class="r">${x.prefill_tps > 0 ? fmt(x.prefill_tps) : '–'}</td>
        <td class="r">${x.decode_tps > 0 ? fmt(x.decode_tps, 1) : '–'}</td>
        ${anyHit  ? `<td class="r">${hitStr}</td>` : ''}
        ${anySpec ? `<td class="r">${specStr}</td>` : ''}
        <td class="r">${fmt(x.duration_s, 1)}s</td>
      </tr>`;
    }).join('');
    for (const tr of $('req-body').querySelectorAll('tr.clickable')) {
      tr.onclick = () => openRequestByTaskId(parseInt(tr.dataset.tid || '-1', 10));
    }
  }
  const allBtn = $('req-all');
  allBtn.hidden = reqs.length <= 10;
  allBtn.textContent = reqShowAll ? 'Show fewer' : `Show all (${reqs.length})`;
  $('req-wrap').classList.toggle('all', reqShowAll);
  $('req-totals').textContent = totals.requests > 0
    ? `${fmt(totals.requests)} req · ${fmt(totals.prompt_tokens)} in (${fmt(totals.reused_tokens)} reused) · ${fmt(totals.output_tokens)} out`
    : '';

  // Footer totals
  $('tail-totals').innerHTML = totals.requests > 0
    ? `<b>${fmt(totals.requests)}</b> req · <b>${fmt(totals.output_tokens)}</b> out · <b>${fmt(totals.decode_avg_tps, 1)}</b> t/s`
    : 'Ready';

  // Tab 2: Hardware
  renderHardware(d);
}

// ---------- Model display aliases (router /v1/models: id -> first ini alias) ----------
const modelAliases = {};
async function refreshModelAliases() {
  try {
    const r = await fetch('/v1/models', { cache: 'no-store' });
    if (!r.ok) return;
    const j = await r.json();
    for (const m of (j.data || [])) {
      if (m.id && Array.isArray(m.aliases) && m.aliases.length > 0) modelAliases[m.id] = m.aliases[0];
    }
  } catch (e) { /* header falls back to the full model name */ }
}
refreshModelAliases();

// ---------- Single-Publisher SSE State Stream (/api/state/stream) with /v1/status fallback ----------
let sseConnected = false;
let sseAbort = null;
let sseReconnectTimer = null;
let pollTimer = null;
let reqTimer = null;
let logTimer = null;

async function pollOnce() {
  if (document.hidden) return;
  try {
    const r = await fetch('/v1/status', { cache: 'no-store' });
    if (r.status === 503) { // server still loading the model (e.g. via router proxy)
      $('hdr-state').dataset.s = 'loading';
      $('hdr-state-txt').textContent = 'Loading model\u2026';
      return;
    }
    if (!r.ok) throw new Error('HTTP ' + r.status);
    applyStatus(await r.json());
  } catch (e) {
    $('hdr-state').dataset.s = 'offline';
    $('hdr-state-txt').textContent = 'Offline';
  }
}

function setSseBadge(on) {
  sseConnected = on;
  const el = $('sse-tag');
  el.textContent = on ? 'SSE' : (document.hidden ? 'PAUSED' : 'POLL');
  el.className = 'sse-tag' + (on ? ' on' : '');
  if ((on || document.hidden) && pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  if (!on && !document.hidden && !pollTimer) { pollTimer = setInterval(pollOnce, 1000); }
}

function stopStateStream() {
  if (sseReconnectTimer) { clearTimeout(sseReconnectTimer); sseReconnectTimer = null; }
  if (sseAbort) { try { sseAbort.abort(); } catch (e) {} sseAbort = null; }
  setSseBadge(false);
}

async function connectStateStream() {
  if (document.hidden) return;
  if (sseReconnectTimer) { clearTimeout(sseReconnectTimer); sseReconnectTimer = null; }
  if (sseAbort) { try { sseAbort.abort(); } catch (e) {} }
  const ac = new AbortController();
  sseAbort = ac;
  let cleanEnd = false;
  try {
    const resp = await fetch('/api/state/stream', {
      headers: { 'Accept': 'text/event-stream' },
      cache: 'no-store',
      signal: ac.signal
    });
    if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);
    setSseBadge(true);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) { cleanEnd = true; break; }
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        for (const line of block.split('\n')) {
          if (line.startsWith('data:')) {
            try { applyStatus(JSON.parse(line.slice(5).trim())); } catch (e) {}
          }
        }
      }
    }
  } catch (e) {
    if (ac.signal.aborted) return;
    // fallback handled below
  }
  if (sseAbort === ac) sseAbort = null;
  setSseBadge(false);
  if (document.hidden) return;
  if (cleanEnd) {
    // Server ended stream cleanly (e.g. model switch router <-> child): refresh and reattach quickly
    pollOnce();
    sseReconnectTimer = setTimeout(connectStateStream, 300);
  } else {
    sseReconnectTimer = setTimeout(connectStateStream, 2000);
  }
}

// ---------- Sleep / Wake & Elastic VRAM Actions ----------
$('btn-sleep').onclick = async () => {
  const isSleeping = lastStatus && (lastStatus.status === 'sleeping' || (lastStatus.sleep && lastStatus.sleep.sleeping));
  sleepBusy = true;
  const btn = $('btn-sleep');
  btn.disabled = true;
  btn.textContent = isSleeping ? 'Waking…' : 'Sleeping…';
  try {
    const r = await fetch(isSleeping ? '/wake' : '/sleep', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ auto_wake: false })
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      alert(j.error || ('Request failed: HTTP ' + r.status));
    }
  } catch (e) {
    alert('Request failed: ' + e);
  } finally {
    sleepBusy = false;
    btn.disabled = false;
    pollOnce();
  }
};

async function sendVram(reserve) {
  const msg = $('vramMsg');
  msg.textContent = 'Applying…';
  try {
    const devVal = $('devSelect').value;
    const payload = { reserve_mib: reserve };
    if (reserve !== null && devVal !== '') payload.device = parseInt(devVal, 10);
    const r = await fetch('/v1/vram', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const j = await r.json();
    msg.textContent = r.ok
      ? `OK: cache ${j.expert_cache_mib} / ${j.expert_cache_full_mib} MiB · free ${j.vram_free_mib} MiB`
      : `Error (${r.status}): ${j.error ? j.error.message : JSON.stringify(j)}`;
    pollOnce();
  } catch (e) {
    msg.textContent = 'Request failed: ' + e;
  }
}
$('btnShrink').onclick  = () => sendVram(parseInt($('reserveInput').value || '0', 10));
$('btnRestore').onclick = () => sendVram(null);
$('req-all').onclick = () => { reqShowAll = !reqShowAll; if (lastStatus) applyStatus(lastStatus); };

// ---------- Tabs ----------
let activeTab = 'slots';
function switchTab(tab) {
  activeTab = tab;
  for (const b of document.querySelectorAll('.tab-btn')) b.classList.toggle('is-active', b.dataset.tab === tab);
  for (const p of document.querySelectorAll('.tab-panel')) p.classList.toggle('is-active', p.id === 'panel-' + tab);
  if (tab === 'slots' && lastStatus) renderHardware(lastStatus);
  if (tab === 'requests') pollRequests(true);
  if (tab === 'logs') { pollLogs(); renderLogs(); if (logFollow) { const s = $('log-stream'); s.scrollTop = s.scrollHeight; } }
  scheduleAuxPolls();
}
for (const b of document.querySelectorAll('.tab-btn')) b.onclick = () => switchTab(b.dataset.tab);
$('log-ticker').onclick = () => switchTab('logs');

// ---------- API Request Transcript Inspector (/v1/monitor/requests) ----------
let reqList = [];
let selectedReqId = null;
let selectedDetail = null;
let inspFilter = 'all';
let inspSub = 'transcript';
const expandedTurns = new Set();

function apiShort(api) {
  return ({ 'openai-chat': 'OAI', 'anthropic': 'ANTH', 'openai-resp': 'RESP', 'openai-cmpl': 'CMPL', 'infill': 'INF' }[api]) || (api || 'API').toUpperCase();
}
function fmtClock(ms) {
  if (!ms) return '–';
  return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function filteredRequests() {
  const q = ($('insp-search').value || '').trim().toLowerCase();
  return reqList.filter((r) => {
    if (inspFilter === 'active' && r.status !== 'active') return false;
    if (inspFilter === 'error'  && r.status !== 'error')  return false;
    if (inspFilter === 'tools'  && !(r.n_tools > 0 || r.n_tool_calls > 0)) return false;
    if (!q) return true;
    return ((r.preview || '') + ' ' + (r.model || '') + ' ' + (r.path || '') + ' ' + (r.api || '') + ' #' + r.id).toLowerCase().includes(q);
  });
}

function renderReqList() {
  const items = filteredRequests();
  $('insp-count').textContent = `${items.length} / ${reqList.length} calls`;
  if (!items.length) {
    $('insp-list').innerHTML = `<div class="muted small" style="padding:12px">${reqList.length ? 'No matching requests' : 'No API requests captured yet'}</div>`;
    return;
  }
  $('insp-list').innerHTML = items.map((r) => `
    <button class="req-item${r.id === selectedReqId ? ' is-selected' : ''}" data-id="${r.id}" type="button">
      <div class="req-item__top">
        <span class="req-dot ${esc(r.status)}"></span>
        <span class="api-tag">${esc(apiShort(r.api))}</span>
        <span style="font-weight:600;color:var(--fg)">#${r.id}</span>
        <span class="muted" style="margin-left:auto">${esc(fmtClock(r.t_start_ms))}</span>
      </div>
      <div class="req-item__prev">${esc(r.preview || r.path || '(empty prompt)')}</div>
      <div class="req-item__meta">
        <span>${r.prompt_tokens ? fmt(r.prompt_tokens) + '→' + fmt(r.output_tokens) + ' tok' : (r.status === 'active' ? 'streaming…' : '–')}</span>
        <span>${r.decode_tps > 0 ? fmt(r.decode_tps, 1) + ' t/s' : (r.duration_s > 0 ? fmt(r.duration_s, 1) + 's' : '')}${r.n_tools ? ' · ' + r.n_tools + 'T' : ''}</span>
      </div>
    </button>
  `).join('');
  for (const el of $('insp-list').querySelectorAll('.req-item')) {
    el.onclick = () => selectRequest(parseInt(el.dataset.id, 10));
  }
}

function extractTurns(detail) {
  const turns = [];
  const req = detail.request || {};
  if (req.system) {
    const sysTxt = typeof req.system === 'string' ? req.system : (Array.isArray(req.system) ? req.system.map((x) => x.text || JSON.stringify(x)).join('\n') : JSON.stringify(req.system));
    if (sysTxt) turns.push({ role: 'system', text: sysTxt });
  }
  if (Array.isArray(req.messages)) {
    for (const m of req.messages) {
      if (!m || typeof m !== 'object') continue;
      const role = m.role || 'user';
      let text = '', think = '';
      const tcalls = [];
      if (typeof m.content === 'string') {
        text = m.content;
      } else if (Array.isArray(m.content)) {
        for (const p of m.content) {
          if (!p || typeof p !== 'object') continue;
          if (p.type === 'text' && p.text) text += (text ? '\n' : '') + p.text;
          else if (p.type === 'thinking' && p.thinking) think += (think ? '\n' : '') + p.thinking;
          else if (p.type === 'tool_use') tcalls.push({ id: p.id || '', function: { name: p.name || '', arguments: JSON.stringify(p.input || {}, null, 2) } });
          else if (p.type === 'tool_result') text += (text ? '\n' : '') + `[tool_result ${p.tool_use_id || ''}]\n` + (typeof p.content === 'string' ? p.content : JSON.stringify(p.content, null, 2));
          else if (p.type === 'image_url' || p.type === 'image') text += (text ? '\n' : '') + '[image attachment]';
        }
      }
      if (Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls) tcalls.push(tc);
      }
      turns.push({ role, text, think, tool_calls: tcalls, tool_name: m.name || m.tool_call_id || '' });
    }
  } else if (typeof req.prompt === 'string') {
    turns.push({ role: 'user', text: req.prompt });
  } else if (req.input != null) {
    turns.push({ role: 'user', text: typeof req.input === 'string' ? req.input : JSON.stringify(req.input, null, 2) });
  }
  turns.push({
    role: 'assistant',
    live: detail.status === 'active',
    text: detail.content || '',
    think: detail.thinking || '',
    tool_calls: Array.isArray(detail.tool_calls) ? detail.tool_calls : [],
    error: detail.error || '',
  });
  return turns;
}

function prettyMaybeJson(str) {
  if (typeof str !== 'string') return JSON.stringify(str, null, 2);
  try { return JSON.stringify(JSON.parse(str), null, 2); } catch (e) { return str; }
}

function renderToolsPane(req) {
  const tools = Array.isArray(req && req.tools) ? req.tools : [];
  if (!tools.length) return '<div class="muted">No tools were supplied in this request.</div>';
  return tools.map((t) => {
    const fn = t.function || t;
    const name = fn.name || '(unnamed)';
    const desc = fn.description || '';
    const schema = fn.parameters || t.input_schema || {};
    const props = schema.properties || {};
    const reqSet = new Set(Array.isArray(schema.required) ? schema.required : []);
    const keys = Object.keys(props);
    return `<div class="tool-schema">
      <div class="tool-schema__head">
        <span class="tool-schema__name">${esc(name)}</span>
        ${desc ? `<span class="tool-schema__desc">${esc(desc)}</span>` : ''}
      </div>
      ${keys.length ? `<div class="table-wrap"><table class="btbl">
        <thead><tr><th style="padding-left:12px">Parameter</th><th>Type</th><th>Req</th><th>Description</th></tr></thead>
        <tbody>${keys.map((k) => {
          const p = props[k] || {};
          const typ = Array.isArray(p.type) ? p.type.join('|') : (p.type || (p.enum ? 'enum' : 'any'));
          return `<tr>
            <td style="padding-left:12px;color:var(--fg)">${esc(k)}</td>
            <td class="muted">${esc(typ)}</td>
            <td>${reqSet.has(k) ? '<span class="req-badge">REQ</span>' : ''}</td>
            <td style="white-space:normal">${esc(p.description || (p.enum ? 'enum: ' + p.enum.join(', ') : ''))}</td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>` : '<div class="muted small" style="padding:10px 12px">No parameters</div>'}
    </div>`;
  }).join('');

  // Render KV & RAM Prompt Cache summary panel
  const kv = d.kv_cache || null;
  const kvEl = $('kv-panel');
  if (!kv) {
    kvEl.hidden = true;
    return;
  }
  kvEl.hidden = false;
  const poolUsed = kv.pool_cells_used || 0;
  const poolTot  = kv.pool_cells_total || 0;
  const poolPct  = poolTot > 0 ? Math.min(100, (100 * poolUsed) / poolTot) : 0;

  const ramLim   = kv.ram_limit_mib != null ? kv.ram_limit_mib : 0;
  const ramBytes = kv.ram_bytes || 0;
  const ramMib   = ramBytes / (1024 * 1024);
  const ramPct   = ramLim > 0 ? Math.min(100, (100 * ramMib) / ramLim) : (ramBytes > 0 ? 100 : 0);
  const ramCapTxt = ramLim < 0 ? 'unlimited' : (ramLim === 0 ? 'off' : `${fmt(ramLim)} MiB cap`);

  const liveCk = kv.live_ckpt_count || 0;
  const liveCkMib = (kv.live_ckpt_bytes || 0) / (1024 * 1024);
  const totKvRamMib = (kv.total_kv_ram_bytes || 0) / (1024 * 1024);
  const states = Array.isArray(kv.states) ? kv.states : [];

  const tierInit = kv.tier_init_cells || 0;
  const tierCur  = kv.tier_cur_cells || 0;
  const tierMax  = kv.tier_max_cells || 0;
  const hasTier  = tierCur > 0 && tierMax > tierInit;
  const tierBadge = hasTier
    ? `<span class="kv-tier-badge${tierCur > tierInit ? ' expanded' : ''}">tier ${ctxfmt(tierCur) || fmt(tierCur)} / ${ctxfmt(tierMax) || fmt(tierMax)}</span>`
    : '';
  const tierMark = hasTier && poolTot > 0 && tierCur < poolTot
    ? `<span class="sbar-mark" style="left:${Math.min(100, (100 * tierCur) / poolTot).toFixed(2)}%"></span>`
    : '';

  kvEl.innerHTML = `
    <div class="kv-blk">
      <div class="sec-hd" style="margin:0">
        <h3>KV Pool ${kv.unified ? '(-kvu)' : ''}${tierBadge}</h3>
        <span>${fmt(poolUsed)} / ${poolTot ? ctxfmt(poolTot) : '–'} (${poolPct.toFixed(1)}%)</span>
      </div>
      <div class="sbar" style="height:7px"><i style="width:${poolPct.toFixed(2)}%;background:var(--accent)"></i>${tierMark}</div>
      <dl class="kv-sm">
        <div><dt>Mode</dt><dd>${kv.unified ? 'Unified' : 'Per-slot'}${kv.cache_idle_slots_seconds > 0 ? ` · idle→RAM ${kv.cache_idle_slots_seconds}s` : (kv.cache_idle_slots ? ' · cache-idle-slots' : '')}</dd></div>
        ${hasTier ? `<div><dt>Physical KV tier</dt><dd><b>${ctxfmt(tierCur) || fmt(tierCur)}</b> / ${ctxfmt(tierMax) || fmt(tierMax)} (init ${ctxfmt(tierInit) || fmt(tierInit)})</dd></div>` : ''}
        <div><dt>Total KV+Ckpt RAM</dt><dd><b>${totKvRamMib >= 1024 ? (totKvRamMib / 1024).toFixed(2) + ' GiB' : fmt(totKvRamMib, 1) + ' MiB'}</b></dd></div>
      </dl>
    </div>
    <div class="kv-blk">
      <div class="sec-hd" style="margin:0">
        <h3>RAM Prompt Cache</h3>
        <span>${fmt(ramMib, 1)} MiB · ${ramCapTxt}</span>
      </div>
      <div class="sbar" style="height:7px"><i style="width:${ramPct.toFixed(2)}%;background:var(--ok)"></i></div>
      <dl class="kv-sm">
        <div><dt>Saved states</dt><dd><b>${fmt(kv.ram_states || 0)}</b> (${fmt(kv.ram_tokens || 0)} tok)</dd></div>
      </dl>
      ${states.length ? `<div class="kv-states">${states.slice(0, 8).map((st, idx) => {
        const aff = st.session_id ? `<span class="kv-st-aff">affinity: ${esc(shortSess(st.session_id))}</span>` : '';
        const slotTag = st.slot_id >= 0 ? `<span class="kv-st-slot">S${st.slot_id}</span>` : '';
        const tip = [`KV ${mb(st.data_bytes || 0, 1)} MiB + Ckpts ${mb(st.ckpt_bytes || 0, 1)} MiB`, st.session_id ? `affinity: ${st.session_id}` : '', st.preview || ''].filter(Boolean).join('\n');
        return `<div class="kv-state-row" title="${esc(tip)}"><span class="kv-st-id">#${idx + 1}</span><b>${ctxfmt(st.tokens) || fmt(st.tokens)}</b><span>${mb(st.bytes || 0, 0)} MiB</span><span>${st.checkpoints} ckpt</span>${aff}${slotTag}</div>`;
      }).join('')}</div>` : ''}
    </div>
    <div class="kv-blk">
      <div class="sec-hd" style="margin:0">
        <h3>Context Checkpoints</h3>
        <span>max ${fmt(kv.ckpt_max || 0)} · step ${ctxfmt(kv.ckpt_min_step || 0) || fmt(kv.ckpt_min_step || 0)}</span>
      </div>
      <dl class="kv-sm">
        <div><dt>Live slot checkpoints</dt><dd><b>${fmt(liveCk)}</b> (${fmt(liveCkMib, 1)} MiB RAM)</dd></div>
        <div><dt>Prompt-cache checkpoints</dt><dd><b>${fmt(kv.ram_ckpt_count || 0)}</b> unique in RAM</dd></div>
        <div><dt>Coverage</dt><dd>${kv.ckpt_max && kv.ckpt_min_step ? ctxfmt(kv.ckpt_max * kv.ckpt_min_step) : '–'}</dd></div>
      </dl>
    </div>`;
}

function renderDetail() {
  const d = selectedDetail;
  if (!d || d.error === 'request not found') {
    $('insp-title').textContent = 'Select a request';
    $('insp-api').hidden = true;
    $('insp-status').hidden = true;
    $('insp-time').textContent = '';
    $('insp-metrics').innerHTML = '';
    $('insp-body').innerHTML = '<div class="muted">Select a request on the left to inspect its transcript, tools, and raw JSON.</div>';
    return;
  }
  $('insp-title').textContent = `#${d.id} · ${d.model || 'model'}`;
  $('insp-api').hidden = false;
  $('insp-api').textContent = `${apiShort(d.api)} · ${d.path || ''}${d.stream ? ' · SSE' : ''}`;
  const stEl = $('insp-status');
  stEl.hidden = false;
  stEl.textContent = d.status;
  stEl.className = 'st-badge ' + (d.status === 'active' ? 'live' : d.status === 'error' ? 'err' : d.status === 'cancelled' ? 'warn' : 'ok');
  $('insp-time').textContent = fmtClock(d.t_start_ms);

  const m = [];
  if (d.ttft_ms >= 0)     m.push(`<span>TTFT <b>${fmt(d.ttft_ms, 0)} ms</b></span>`);
  if (d.prefill_tps > 0)  m.push(`<span>Prefill <b>${fmt(d.prefill_tps, 0)} t/s</b></span>`);
  if (d.decode_tps > 0)   m.push(`<span>Decode <b>${fmt(d.decode_tps, 1)} t/s</b></span>`);
  if (d.prompt_tokens)    m.push(`<span>Tokens <b>${fmt(d.prompt_tokens)}</b> in (${fmt(d.reused_tokens)} cached) → <b>${fmt(d.output_tokens)}</b> out</span>`);
  if (d.hit_rate != null) m.push(`<span>VRAM hit <b>${(d.hit_rate * 100).toFixed(1)}%</b></span>`);
  if (d.spec_acc != null) m.push(`<span>Spec <b>${(d.spec_acc * 100).toFixed(0)}%</b></span>`);
  if (d.duration_s > 0)   m.push(`<span>Dur <b>${fmt(d.duration_s, 2)}s</b></span>`);
  $('insp-metrics').innerHTML = m.join('');
  $('insp-tools-cnt').textContent = d.n_tools ? `(${d.n_tools})` : '2';

  const body = $('insp-body');
  if (inspSub === 'req') {
    body.innerHTML = `<pre class="json-pre">${esc(JSON.stringify(d.request || {}, null, 2))}</pre>`;
  } else if (inspSub === 'resp') {
    body.innerHTML = `<pre class="json-pre">${esc(JSON.stringify(d.response || {}, null, 2))}</pre>`;
  } else if (inspSub === 'tools') {
    body.innerHTML = renderToolsPane(d.request || {});
  } else {
    const turns = extractTurns(d);
    body.innerHTML = turns.map((t, idx) => {
      const key = `${d.id}:${idx}`;
      const isLong = (t.text || '').length > 900 && !t.live;
      const isExpanded = expandedTurns.has(key);
      const longTxt = isLong && !isExpanded;
      const shownTxt = longTxt ? t.text.slice(0, 900) + '…' : (t.text || '');
      const roleCls = ['system', 'user', 'assistant', 'tool'].includes(t.role) ? t.role : 'user';
      const thinkHtml = t.think ? `<details class="turn__think"${t.live ? ' open' : ''}>
        <summary>Thinking (${fmt(t.think.length)} chars)</summary>
        <pre>${esc(t.think)}${t.live && !t.text ? '<span class="caret"></span>' : ''}</pre>
      </details>` : '';
      const tcHtml = (t.tool_calls || []).map((tc) => {
        const fn = tc.function || tc;
        return `<div class="tool-call-box">
          <div class="tool-call-box__head"><span>&#x2699; ${esc(fn.name || 'tool_call')}</span><span class="muted">${esc(tc.id || '')}</span></div>
          <pre>${esc(prettyMaybeJson(fn.arguments || fn.input || '{}'))}</pre>
        </div>`;
      }).join('');
      const errHtml = t.error ? `<div class="turn__body" style="color:var(--err)">Error: ${esc(t.error)}</div>` : '';
      return `<article class="turn turn--${roleCls}">
        <div class="turn__head">
          <span>${esc(t.role)}${t.tool_name ? ' · ' + esc(t.tool_name) : ''}${t.live ? ' · LIVE' : ''}</span>
          <span class="muted">${t.text ? fmt(t.text.length) + ' chars' : ''}</span>
        </div>
        ${thinkHtml}
        ${(shownTxt || t.live) ? `<div class="turn__body${roleCls === 'tool' ? ' mono' : ''}">${esc(shownTxt)}${t.live ? '<span class="caret"></span>' : ''}${isLong ? `<div><button class="fold-btn" data-fold="${key}" type="button">${isExpanded ? 'Collapse' : `Show full (${fmt(t.text.length)} chars)`}</button></div>` : ''}</div>` : ''}
        ${tcHtml}${errHtml}
      </article>`;
    }).join('');
    for (const btn of body.querySelectorAll('.fold-btn')) {
      btn.onclick = () => {
        if (expandedTurns.has(btn.dataset.fold)) expandedTurns.delete(btn.dataset.fold);
        else expandedTurns.add(btn.dataset.fold);
        renderDetail();
      };
    }
  }
}

async function selectRequest(id) {
  selectedReqId = id;
  renderReqList();
  try {
    const r = await fetch(`/v1/monitor/requests?id=${id}`, { cache: 'no-store' });
    if (r.ok) { selectedDetail = await r.json(); renderDetail(); }
  } catch (e) {}
}

async function openRequestByTaskId(tid) {
  switchTab('requests');
  await pollRequests(true);
  const found = reqList.find((x) => x.task_id === tid);
  if (found) {
    selectRequest(found.id);
  } else if (tid >= 0) {
    try {
      const r = await fetch(`/v1/monitor/requests?task_id=${tid}`, { cache: 'no-store' });
      if (r.ok) {
        const d = await r.json();
        if (d && d.id) { selectedReqId = d.id; selectedDetail = d; renderReqList(); renderDetail(); }
      }
    } catch (e) {}
  }
}

async function pollRequests(forceDetail = false) {
  try {
    const r = await fetch('/v1/monitor/requests', { cache: 'no-store' });
    if (!r.ok) return;
    const j = await r.json();
    reqList = j.requests || [];
    const cntEl = $('tab-req-cnt');
    cntEl.textContent = j.active > 0 ? `${j.active} live` : String(j.total || 0);
    cntEl.className = 'tab-cnt' + (j.active > 0 ? ' live' : j.errors > 0 ? ' err' : '');
    if (activeTab !== 'requests') return;
    if (selectedReqId == null && reqList.length) { selectedReqId = reqList[0].id; forceDetail = true; }
    renderReqList();
    const cur = reqList.find((x) => x.id === selectedReqId);
    if (selectedReqId != null && (forceDetail || (cur && cur.status === 'active') || !selectedDetail || selectedDetail.id !== selectedReqId || (cur && selectedDetail.status === 'active' && cur.status !== 'active'))) {
      const dr = await fetch(`/v1/monitor/requests?id=${selectedReqId}`, { cache: 'no-store' });
      if (dr.ok) { selectedDetail = await dr.json(); renderDetail(); }
    }
  } catch (e) {}
}

$('insp-search').oninput = () => renderReqList();
for (const b of $('insp-filters').querySelectorAll('.pill-btn')) {
  b.onclick = () => {
    inspFilter = b.dataset.f;
    for (const x of $('insp-filters').querySelectorAll('.pill-btn')) x.classList.toggle('is-active', x === b);
    renderReqList();
  };
}
for (const b of $('insp-subtabs').querySelectorAll('.pill-btn')) {
  b.onclick = () => {
    inspSub = b.dataset.sub;
    for (const x of $('insp-subtabs').querySelectorAll('.pill-btn')) x.classList.toggle('is-active', x === b);
    renderDetail();
  };
}
$('insp-copy').onclick = () => {
  if (!selectedDetail) return;
  const txt = inspSub === 'req' ? JSON.stringify(selectedDetail.request || {}, null, 2)
            : inspSub === 'resp' ? JSON.stringify(selectedDetail.response || {}, null, 2)
            : (selectedDetail.thinking ? `<think>\n${selectedDetail.thinking}\n</think>\n` : '') + (selectedDetail.content || '');
  navigator.clipboard?.writeText(txt);
  $('insp-copy').textContent = 'Copied!';
  setTimeout(() => { $('insp-copy').textContent = 'Copy'; }, 1000);
};

// Keyboard shortcuts: L = Logs, / j k 1-4 c in Requests
addEventListener('keydown', (e) => {
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }
  if (e.key === 'l' || e.key === 'L') { switchTab(activeTab === 'logs' ? 'slots' : 'logs'); return; }
  if (activeTab !== 'requests') return;
  if (e.key === '/') { e.preventDefault(); $('insp-search').focus(); }
  else if (e.key === 'j' || e.key === 'k') {
    const items = filteredRequests();
    if (!items.length) return;
    const idx = items.findIndex((x) => x.id === selectedReqId);
    const next = e.key === 'j' ? Math.min(items.length - 1, idx + 1) : Math.max(0, idx - 1);
    selectRequest(items[next].id);
  } else if (e.key >= '1' && e.key <= '4') {
    const map = ['transcript', 'tools', 'req', 'resp'];
    inspSub = map[parseInt(e.key, 10) - 1];
    for (const x of $('insp-subtabs').querySelectorAll('.pill-btn')) x.classList.toggle('is-active', x.dataset.sub === inspSub);
    renderDetail();
  } else if (e.key === 'c') {
    $('insp-copy').click();
  }
});

// ---------- Live Server Logs Tab & Persistent Footer Ticker (/v1/monitor/logs) ----------
let logEntries = [];
let logSince = 0;
let logLvlFilter = 'ALL';
let logFollow = true;

function renderLogs() {
  if (activeTab !== 'logs') return;
  const q = ($('log-search').value || '').trim().toLowerCase();
  const rows = logEntries.filter((e) => {
    if (logLvlFilter !== 'ALL' && e.lvl !== logLvlFilter) return false;
    if (q && !e.msg.toLowerCase().includes(q)) return false;
    return true;
  });
  const el = $('log-stream');
  if (!rows.length) {
    el.innerHTML = '<div class="muted small" style="padding:10px">No matching log entries.</div>';
    return;
  }
  el.innerHTML = rows.map((e) => `
    <div class="log-row lvl-${esc(e.lvl)}">
      <span class="log-ts">${esc(fmtClock(e.ts))}</span>
      <span class="log-lvl ${esc(e.lvl)}">${esc(e.lvl)}</span>
      <span class="log-msg">${esc(e.msg)}</span>
    </div>`).join('');
  if (logFollow) el.scrollTop = el.scrollHeight;
}

async function pollLogs(retried = false) {
  try {
    const r = await fetch(`/v1/monitor/logs?since=${logSince}`, { cache: 'no-store' });
    if (!r.ok) return;
    const j = await r.json();
    // Sequence moved backwards (router <-> child switch or new child process): reset cursor and pull fresh logs
    if (!retried && logSince > 0 && j.next_seq != null && j.next_seq < logSince) {
      logSince = 0;
      logEntries = [];
      return pollLogs(true);
    }
    const added = j.entries || [];
    if (added.length) {
      for (const e of added) logEntries.push(e);
      if (logEntries.length > 1000) logEntries = logEntries.slice(-1000);
      logSince = j.next_seq || logEntries[logEntries.length - 1].seq;
      const last = logEntries[logEntries.length - 1];
      const tl = $('ticker-lvl');
      tl.textContent = last.lvl;
      tl.className = 'log-lvl ' + last.lvl;
      $('ticker-ts').textContent = fmtClock(last.ts);
      $('ticker-msg').textContent = last.msg;
      renderLogs();
    }
    const lc = $('tab-log-cnt');
    if (j.err_total > 0)       { lc.textContent = `${j.err_total} err`;  lc.className = 'tab-cnt err'; }
    else if (j.warn_total > 0) { lc.textContent = `${j.warn_total} wrn`; lc.className = 'tab-cnt warn'; }
    else                       { lc.textContent = String(j.total || 0);  lc.className = 'tab-cnt'; }
  } catch (e) {}
}

for (const b of $('log-filters').querySelectorAll('.pill-btn')) {
  b.onclick = () => {
    logLvlFilter = b.dataset.lvl;
    for (const x of $('log-filters').querySelectorAll('.pill-btn')) x.classList.toggle('is-active', x === b);
    renderLogs();
  };
}
$('log-search').oninput = () => renderLogs();
$('log-follow').onclick = () => {
  logFollow = !logFollow;
  $('log-follow').classList.toggle('is-active', logFollow);
  if (logFollow) { const s = $('log-stream'); s.scrollTop = s.scrollHeight; }
};
$('log-clear').onclick = () => { logEntries = []; renderLogs(); };
$('log-copy').onclick = () => {
  navigator.clipboard?.writeText(logEntries.map((e) => `${fmtClock(e.ts)} [${e.lvl}] ${e.msg}`).join('\n'));
  $('log-copy').textContent = 'Copied!';
  setTimeout(() => { $('log-copy').textContent = 'Copy'; }, 1000);
};

function scheduleAuxPolls() {
  if (reqTimer) { clearInterval(reqTimer); reqTimer = null; }
  if (logTimer) { clearInterval(logTimer); logTimer = null; }
  if (document.hidden) return;
  if (activeTab === 'requests') {
    reqTimer = setInterval(pollRequests, 2000);
  }
  logTimer = setInterval(pollLogs, activeTab === 'logs' ? 1000 : 2500);
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopStateStream();
    scheduleAuxPolls();
  } else {
    pollOnce();
    connectStateStream();
    pollLogs();
    if (activeTab === 'requests') pollRequests(true);
    scheduleAuxPolls();
  }
});

if (!document.hidden) {
  pollOnce();
  connectStateStream();
  pollLogs();
  scheduleAuxPolls();
}
</script>
</body>
</html>
)HTML";

} // namespace server_monitor
