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
    int32_t     temp_c         = -1;   // -1 = unavailable
    double      power_w        = -1.0; // <0 = unavailable
    double      power_limit_w  = -1.0; // <0 = unavailable
    int32_t     pcie_gen       = -1;   // -1 = unavailable
    int32_t     pcie_gen_max   = -1;
    int32_t     pcie_width     = -1;
    int32_t     pcie_width_max = -1;
    double      pcie_rx_mb_s   = -1.0; // <0 = unavailable
};

struct server_sys_telemetry {
    uint64_t ram_total_b     = 0;
    uint64_t ram_available_b = 0;
    uint64_t ram_used_b      = 0;
    double   cpu_util_pct    = -1.0;
    int32_t  cpu_threads     = 0;
    std::vector<server_gpu_telemetry> gpus;
};

namespace server_monitor {

struct nvml_util_t {
    unsigned int gpu;
    unsigned int memory;
};

struct nvml_probe {
    bool tried = false;
    bool ok    = false;
    int (*init)() = nullptr;
    int (*dev_count)(unsigned int *) = nullptr;
    int (*dev_by_idx)(unsigned int, void **) = nullptr;
    int (*util_rates)(void *, nvml_util_t *) = nullptr;
    int (*temp_get)(void *, int, unsigned int *) = nullptr;
    int (*power_get)(void *, unsigned int *) = nullptr;
    int (*power_limit_get)(void *, unsigned int *) = nullptr;
    int (*pcie_curr_gen)(void *, unsigned int *) = nullptr;
    int (*pcie_max_gen)(void *, unsigned int *) = nullptr;
    int (*pcie_curr_width)(void *, unsigned int *) = nullptr;
    int (*pcie_max_width)(void *, unsigned int *) = nullptr;
    int (*pcie_throughput)(void *, int, unsigned int *) = nullptr;

    void ensure_init() {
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
        util_rates      = (int (*)(void *, nvml_util_t *)) sym("nvmlDeviceGetUtilizationRates");
        temp_get        = (int (*)(void *, int, unsigned int *)) sym("nvmlDeviceGetTemperature");
        power_get       = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetPowerUsage");
        power_limit_get = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetPowerManagementLimit");
        pcie_curr_gen   = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetCurrPcieLinkGeneration");
        pcie_max_gen    = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetMaxPcieLinkGeneration");
        pcie_curr_width = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetCurrPcieLinkWidth");
        pcie_max_width  = (int (*)(void *, unsigned int *)) sym("nvmlDeviceGetMaxPcieLinkWidth");
        pcie_throughput = (int (*)(void *, int, unsigned int *)) sym("nvmlDeviceGetPcieThroughput");
        if (init && dev_count && dev_by_idx && util_rates && init() == 0) {
            ok = true;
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
        nvml_util_t u = {};
        if (util_rates(dev, &u) == 0) {
            g.gpu_util_pct = (int32_t) u.gpu;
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
        }
        return true;
    }
};

inline double sample_cpu_util_pct() {
#if !defined(_WIN32) && !defined(__APPLE__)
    static std::mutex mtx;
    static bool     has_prev   = false;
    static uint64_t prev_total = 0;
    static uint64_t prev_idle  = 0;
    static double   last_pct   = -1.0;

    std::ifstream f("/proc/stat");
    std::string line;
    if (!std::getline(f, line) || line.rfind("cpu ", 0) != 0) {
        return last_pct;
    }
    unsigned long long user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
    std::sscanf(line.c_str(), "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
                &user, &nice, &sys, &idle, &iowait, &irq, &softirq, &steal);
    const uint64_t idle_all = (uint64_t) idle + (uint64_t) iowait;
    const uint64_t total    = (uint64_t) user + nice + sys + idle + iowait + irq + softirq + steal;

    std::lock_guard<std::mutex> lock(mtx);
    if (has_prev && total > prev_total) {
        const uint64_t dt = total - prev_total;
        const uint64_t di = idle_all >= prev_idle ? (idle_all - prev_idle) : 0;
        last_pct = std::clamp(100.0 * (double) (dt > di ? (dt - di) : 0) / (double) dt, 0.0, 100.0);
    }
    has_prev   = true;
    prev_total = total;
    prev_idle  = idle_all;
    return last_pct;
#else
    return -1.0;
#endif
}

inline server_sys_telemetry collect_sys_telemetry() {
    server_sys_telemetry out;
    out.cpu_threads  = (int32_t) std::thread::hardware_concurrency();
    out.cpu_util_pct = sample_cpu_util_pct();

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
    while (std::getline(meminfo, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::sscanf(line.c_str(), "MemTotal: %llu", (unsigned long long *) &mem_total_kb);
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            std::sscanf(line.c_str(), "MemAvailable: %llu", (unsigned long long *) &mem_avail_kb);
        } else if (line.rfind("MemFree:", 0) == 0) {
            std::sscanf(line.c_str(), "MemFree: %llu", (unsigned long long *) &mem_free_kb);
        }
    }
    if (mem_avail_kb == 0) {
        mem_avail_kb = mem_free_kb;
    }
    out.ram_total_b     = mem_total_kb * 1024ULL;
    out.ram_available_b = mem_avail_kb * 1024ULL;
    out.ram_used_b      = out.ram_total_b > out.ram_available_b ? (out.ram_total_b - out.ram_available_b) : 0;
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
        ggml_backend_dev_memory(dev, &g.vram_free_b, &g.vram_total_b);
        g.vram_used_b = g.vram_total_b > g.vram_free_b ? (g.vram_total_b - g.vram_free_b) : 0;

        const bool is_nvidia = is_cuda ||
            label.find("NVIDIA") != std::string::npos ||
            label.find("GeForce") != std::string::npos ||
            label.find("RTX") != std::string::npos ||
            label.find("Quadro") != std::string::npos ||
            label.find("Tesla") != std::string::npos;
        if (is_nvidia) {
            nvml.query(nvml_idx++, g);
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

static constexpr const char * SERVER_MONITOR_HTML = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Monitor · llama.cpp</title>
<style>
/* Mountain Fuji palette & components (fork-local theme) */
:root {
  --st-font: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --st-font-mono: ui-monospace, "SF Mono", "Cascadia Code", Consolas, "Liberation Mono", monospace;
  --st-fs-xs: 12px; --st-fs-sm: 13px; --st-fs-md: 14px; --st-fs-base: 15px;
  --st-fs-lg: 18px; --st-fs-xl: 24px; --st-fs-stat: 32px;
  --st-fw-regular: 400; --st-fw-medium: 500; --st-fw-bold: 600; --st-fw-black: 700;
  --st-s-1: 4px; --st-s-2: 8px; --st-s-3: 12px; --st-s-4: 16px; --st-s-5: 20px; --st-s-6: 24px;
  --st-r-sm: 6px; --st-r-md: 10px; --st-r-lg: 14px; --st-r-pill: 9999px;
  --st-ease: cubic-bezier(.2,.7,.2,1); --st-dur: 160ms;

  /* light (Mountain Fuji derived) */
  --st-bg: #f4f4f4;
  --st-surface: #ffffff;
  --st-surface-2: #ececec;
  --st-line: #dcdcdc;
  --st-line-soft: #ececec;
  --st-ink: #191919;
  --st-ink-soft: #393939;
  --st-ink-muted: #4c4c4c;
  --st-accent: #4d6866;
  --st-accent-hover: #3f5756;
  --st-accent-ink: #ffffff;
  --st-accent-tint: #e9efee;
  --st-accent-text: #405957;
  --st-focus: #4d6866;
  --st-info: #4d5f74;    --st-info-tint: #ebeef2;   --st-info-text: #42536a;
  --st-warn: #6f5a37;    --st-warn-tint: #f2efe8;   --st-warn-text: #5d4b2d;
  --st-danger: #7d5456;  --st-danger-tint: #f2ecec; --st-danger-text: #6b4749;
  --st-ember: #c45a23;
  --st-hex-ram: #b8bfc8;
  --st-sh-card: 0 1px 2px rgba(0,0,0,.05), 0 1px 1px rgba(0,0,0,.04);
  color-scheme: light;
}
[data-theme="dark"] {
  /* dark (Mountain Fuji: yoru / kesseki / iwa / tetsu, mizu steel-teal, steel-blue, ochre, clay) */
  --st-bg: #0f0f0f;
  --st-surface: #191919;
  --st-surface-2: #262626;
  --st-line: #393939;
  --st-line-soft: #2b2b2b;
  --st-ink: #e7e7e7;
  --st-ink-soft: #bfbfbf;
  --st-ink-muted: #a0a0a0;
  --st-accent: #8aacab;
  --st-accent-hover: #9ec3c4;
  --st-accent-ink: #0f0f0f;
  --st-accent-tint: rgba(138,172,171,.14);
  --st-accent-text: #9ec3c4;
  --st-focus: #8aacab;
  --st-info: #a5b4cb;    --st-info-tint: rgba(165,180,203,.14);   --st-info-text: #b5c2d4;
  --st-warn: #c6a679;    --st-warn-tint: rgba(198,166,121,.14);   --st-warn-text: #ceb188;
  --st-danger: #ac8a8c;  --st-danger-tint: rgba(172,138,140,.14); --st-danger-text: #c49ea0;
  --st-ember: #f07b3f;
  --st-hex-ram: #49525c;
  --st-sh-card: 0 1px 2px rgba(0,0,0,.4);
  color-scheme: dark;
}

*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0; background: var(--st-bg); color: var(--st-ink);
  font-family: var(--st-font); font-size: var(--st-fs-base); line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--st-accent-text); text-decoration: none; }
a:hover { text-decoration: underline; }
:focus-visible { outline: 2px solid var(--st-focus); outline-offset: 2px; }
[hidden] { display: none !important; }
.muted { color: var(--st-ink-muted); }
.small { font-size: var(--st-fs-xs); }

/* Header */
.st-header {
  display: flex; align-items: center; gap: var(--st-s-3);
  height: 48px; padding: 0 var(--st-s-6);
  background: var(--st-surface); border-bottom: 1px solid var(--st-line);
  position: sticky; top: 0; z-index: 20;
}
.st-header__brand {
  display: inline-flex; align-items: center; gap: 10px;
  color: var(--st-ink); text-decoration: none;
}
.st-header__brand:hover { text-decoration: none; opacity: .75; }
.st-header__mark { width: 20px; height: 20px; flex: none; display: block; }
.st-header__spacer { flex: 1; }

.st-pill {
  display: inline-flex; align-items: center; gap: 8px; height: 30px; padding: 0 12px;
  border-radius: var(--st-r-pill); border: 1px solid var(--st-line);
  background: var(--st-surface-2); font-size: var(--st-fs-sm); font-weight: var(--st-fw-medium);
  color: var(--st-ink-soft); font-variant-numeric: tabular-nums;
}
.st-pill__dot { width: 8px; height: 8px; border-radius: 50%; background: var(--st-ink-muted); }
.st-pill[data-state="generating"] .st-pill__dot { background: var(--st-accent); box-shadow: 0 0 0 4px var(--st-accent-tint); }
.st-pill[data-state="reading"] .st-pill__dot    { background: var(--st-info);   box-shadow: 0 0 0 4px var(--st-info-tint); }
.st-pill[data-state="queued"] .st-pill__dot     { background: var(--st-warn);   box-shadow: 0 0 0 4px var(--st-warn-tint); }
.st-pill[data-state="error"] .st-pill__dot      { background: var(--st-danger); box-shadow: 0 0 0 4px var(--st-danger-tint); }
.st-pill[data-state="idle"] .st-pill__dot       { background: var(--st-accent); opacity: .7; }

.st-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  height: 34px; padding: 0 13px; border-radius: var(--st-r-sm); border: 0;
  font: var(--st-fw-bold) var(--st-fs-sm)/1 var(--st-font); cursor: pointer;
  transition: background var(--st-dur), border-color var(--st-dur), transform 120ms;
}
.st-btn:active { transform: translateY(1px); }
.st-btn--primary {
  background: var(--st-accent); color: var(--st-accent-ink);
  box-shadow: 0 1px 2px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.10);
}
.st-btn--primary:hover { background: var(--st-accent-hover); }
.st-btn--secondary {
  background: transparent; color: var(--st-ink); border: 1px solid var(--st-line);
}
.st-btn--secondary:hover { background: var(--st-surface-2); }
.st-btn:disabled { opacity: .45; cursor: not-allowed; }
.st-icon { width: 16px; height: 16px; flex: none; display: block; }

.st-input {
  height: 34px; padding: 0 10px; border-radius: var(--st-r-sm);
  border: 1px solid var(--st-line); background: var(--st-surface-2); color: var(--st-ink);
  font: var(--st-fw-regular) var(--st-fs-sm) var(--st-font); font-variant-numeric: tabular-nums;
}
.st-input:focus { outline: 0; border-color: var(--st-ink-muted); }

/* Layout */
.monitor {
  max-width: min(100%, 1920px); width: 100%; margin: 0 auto;
  padding: var(--st-s-6); display: flex; flex-direction: column; gap: var(--st-s-5);
}
.st-card {
  background: var(--st-surface); border: 1px solid var(--st-line);
  border-radius: var(--st-r-lg); box-shadow: var(--st-sh-card); padding: var(--st-s-5);
  min-width: 0;
}
.card-title { font-size: var(--st-fs-sm); font-weight: var(--st-fw-bold); color: var(--st-ink); }

/* State card */
.state-card { display: flex; flex-direction: column; gap: var(--st-s-3); }
.state-card__head { display: flex; align-items: center; gap: var(--st-s-4); flex-wrap: wrap; }
.badges { display: flex; gap: var(--st-s-2); flex-wrap: wrap; }
.st-badge {
  display: inline-flex; align-items: center; gap: 6px; height: 24px; padding: 0 10px;
  border-radius: var(--st-r-pill); font-size: var(--st-fs-xs); font-weight: var(--st-fw-medium);
  background: var(--st-surface-2); color: var(--st-ink-muted); border: 1px solid var(--st-line);
}
.st-badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.st-badge--reading    { background: var(--st-info-tint);   color: var(--st-info-text);   border-color: transparent; }
.st-badge--generating { background: var(--st-accent-tint); color: var(--st-accent-text); border-color: transparent; }
.st-badge--queued     { background: var(--st-warn-tint);   color: var(--st-warn-text);   border-color: transparent; }
.st-badge--error      { background: var(--st-danger-tint); color: var(--st-danger-text); border-color: transparent; }
.badges .st-badge { opacity: .36; transition: opacity var(--st-dur); }
.badges .st-badge.on { opacity: 1; }
.state-card__row {
  display: flex; justify-content: space-between; gap: var(--st-s-4); flex-wrap: wrap;
  font-size: var(--st-fs-sm); font-weight: var(--st-fw-medium); font-variant-numeric: tabular-nums;
}

/* Progress bars */
.st-progress {
  height: 8px; border-radius: var(--st-r-pill); background: var(--st-surface-2);
  border: 1px solid var(--st-line-soft); overflow: hidden;
}
.st-progress__bar {
  height: 100%; border-radius: inherit; background: var(--st-accent);
  transition: width 260ms var(--st-ease);
}
.st-progress[data-tone="info"]   .st-progress__bar { background: var(--st-info); }
.st-progress[data-tone="warn"]   .st-progress__bar { background: var(--st-warn); }
.st-progress[data-tone="danger"] .st-progress__bar { background: var(--st-danger); }

/* 8-card Metrics Grid */
.metrics {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
  gap: var(--st-s-4);
}
.metric-card { padding: var(--st-s-4) var(--st-s-5); display: flex; flex-direction: column; }
.st-metric { display: flex; flex-direction: column; gap: 10px; height: 100%; }
.st-metric__label {
  display: flex; align-items: center; gap: 8px;
  font-size: var(--st-fs-sm); font-weight: var(--st-fw-medium); color: var(--st-ink-muted);
}
.st-metric__value {
  font-weight: var(--st-fw-bold); font-size: var(--st-fs-stat); line-height: 1;
  letter-spacing: -.01em; font-variant-numeric: tabular-nums;
}
.st-metric__value small {
  font-size: var(--st-fs-md); font-weight: var(--st-fw-medium);
  color: var(--st-ink-muted); margin-left: 4px;
}
.st-metric__sub {
  font-size: var(--st-fs-xs); color: var(--st-ink-muted);
  font-variant-numeric: tabular-nums; min-height: 1em;
}
.st-metric__spark {
  display: block; width: 100%; height: 34px; margin-top: auto;
  color: var(--st-accent); overflow: visible;
}
.st-metric__spark[data-tone="warn"] { color: var(--st-warn); }
.st-metric__spark[data-tone="info"] { color: var(--st-info); }
.st-metric__spark .speed-prefill { color: var(--st-info); }

.speed-values { display: flex; justify-content: space-between; gap: var(--st-s-3); }
.speed-values > div { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.speed-values > div:last-child { text-align: right; }
.speed-values .st-metric__value { font-size: clamp(21px, 2vw, var(--st-fs-stat)); }
.speed-values .speed-prefill .st-metric__value { color: var(--st-info-text); }
.speed-range { margin-top: -4px; }

.model-card__name {
  font-size: var(--st-fs-md); font-weight: var(--st-fw-bold);
  line-height: 1.3; overflow-wrap: anywhere;
}
.model-card__facts {
  display: grid; grid-template-columns: auto 1fr; gap: 3px var(--st-s-3);
  font-size: var(--st-fs-xs); align-items: baseline; margin-top: auto;
}
.model-card__facts .mf-k { color: var(--st-ink-muted); }
.model-card__facts .mf-v { text-align: right; font-variant-numeric: tabular-nums; color: var(--st-ink-soft); }
.model-card__facts .mf-k--wide { grid-column: 1 / -1; }

/* Monitor row: Context gauge + Expert honeycomb */
.monitor-row {
  display: grid; grid-template-columns: minmax(min(280px, 100%), 1fr) minmax(0, 1.9fr);
  gap: var(--st-s-4);
}
.exp-card { display: flex; flex-direction: column; gap: var(--st-s-3); min-width: 0; }
.exp-head { display: flex; align-items: baseline; justify-content: space-between; gap: var(--st-s-3); flex-wrap: wrap; }
.exp-leg { display: flex; align-items: center; gap: var(--st-s-4); flex-wrap: wrap; font-size: var(--st-fs-sm); font-variant-numeric: tabular-nums; }
.exp-leg > span { display: inline-flex; align-items: center; gap: 7px; color: var(--st-ink-muted); }
.exp-leg b { color: var(--st-ink); font-weight: var(--st-fw-bold); }
.exp-swatch { width: 10px; height: 10px; border-radius: 2px; background: var(--sw); display: inline-block; flex: none; }
.exp-map { position: relative; flex: 1; min-height: 220px; width: 100%; }
.exp-map svg { position: absolute; inset: 0; display: block; }
.exp-map polygon { fill-opacity: .32; stroke: transparent; stroke-width: 1.3; }
.exp-map.eased polygon { transition: fill .55s ease, fill-opacity .85s ease, stroke .35s ease; }
.exp-map polygon.flat { fill-opacity: .84; }
.exp-map polygon.t0 { fill: var(--st-accent); }
.exp-map polygon.t1 { fill: var(--st-hex-ram); }
.exp-map polygon.t2 { fill: var(--st-warn); }
.exp-map polygon.miss { stroke: var(--st-ember); }
.exp-map polygon.off { fill: none; stroke: var(--st-line); stroke-width: .9; fill-opacity: 1; }
.exp-foot {
  display: flex; justify-content: space-between; gap: var(--st-s-3); flex-wrap: wrap;
  font-size: var(--st-fs-xs); color: var(--st-ink-muted); font-variant-numeric: tabular-nums;
}
.exp-foot i { font-style: normal; color: var(--st-ember); font-weight: var(--st-fw-medium); }
.ctx-card { display: flex; flex-direction: column; gap: var(--st-s-2); }
.ctx-gauge {
  position: relative; width: 150px; max-width: 100%; aspect-ratio: 1;
  margin: var(--st-s-2) auto var(--st-s-3);
}
.ctx-gauge .st-gauge { width: 100%; height: 100%; display: block; }
.st-gauge__track { stroke: var(--st-surface-2); }
.st-gauge__fill  { stroke: var(--st-accent); transition: stroke-dasharray 360ms var(--st-ease), stroke-dashoffset 360ms var(--st-ease); }
.ctx-seg--read,   .ctx-key--read   { stroke: color-mix(in srgb, var(--st-accent) 62%, var(--st-bg)); background: color-mix(in srgb, var(--st-accent) 62%, var(--st-bg)); }
.ctx-seg--answer, .ctx-key--answer { stroke: var(--st-info); background: var(--st-info); }
.ctx-key--cached { background: var(--st-accent); }
.ctx-key--free   { background: var(--st-surface-2); box-shadow: inset 0 0 0 1px var(--st-line); }
.ctx-gauge__label {
  position: absolute; inset: 0; display: flex; flex-direction: column;
  align-items: center; justify-content: center; font-size: var(--st-fs-xs);
}
.ctx-gauge__pct { font-weight: var(--st-fw-bold); font-size: var(--st-fs-xl); line-height: 1.1; font-variant-numeric: tabular-nums; }
.ctx-gauge__pct[data-tone="warn"]   { color: var(--st-warn-text); }
.ctx-gauge__pct[data-tone="danger"] { color: var(--st-danger-text); }
.ctx-legend { list-style: none; margin: 0 0 var(--st-s-2); padding: 0; display: grid; gap: 3px; font-size: var(--st-fs-sm); }
.ctx-legend li { display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: var(--st-s-2); font-variant-numeric: tabular-nums; }
.ctx-legend li.is-now { font-weight: var(--st-fw-bold); color: var(--st-ink); }
.ctx-key { width: 10px; height: 10px; border-radius: 2px; }

.bar-row {
  display: flex; justify-content: space-between; gap: var(--st-s-2);
  font-size: var(--st-fs-sm); font-weight: var(--st-fw-medium);
  margin-top: var(--st-s-2); font-variant-numeric: tabular-nums;
}

/* Recent requests table */
.req-card { display: flex; flex-direction: column; gap: var(--st-s-3); min-width: 0; }
.req-head { display: flex; align-items: center; justify-content: space-between; gap: var(--st-s-2); flex-wrap: wrap; }
.table-wrap { overflow-x: auto; }
.table-wrap.all { max-height: 420px; overflow-y: auto; }
.st-table { width: 100%; border-collapse: collapse; font-size: var(--st-fs-sm); font-variant-numeric: tabular-nums; }
.st-table th {
  text-align: left; font-weight: var(--st-fw-medium); font-size: var(--st-fs-xs);
  letter-spacing: .04em; text-transform: uppercase; color: var(--st-ink-muted);
  padding: 9px 8px; border-bottom: 1px solid var(--st-line); white-space: nowrap;
}
.st-table td {
  padding: 9px 8px; border-bottom: 1px solid var(--st-line-soft);
  color: var(--st-ink-soft); white-space: nowrap;
}
.st-table tr:hover td { background: var(--st-surface-2); }
.st-table .num { text-align: right; }
.req-totals { margin: 0; font-size: var(--st-fs-xs); }
.req-totals:empty { display: none; }

/* Bottom row: Elastic VRAM & GPUs */
.bottom-row { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: var(--st-s-4); }
.controls-row { display: flex; align-items: center; gap: var(--st-s-2); flex-wrap: wrap; margin-top: var(--st-s-3); }
.vram-msg { font-size: var(--st-fs-xs); color: var(--st-ink-muted); margin-top: var(--st-s-2); min-height: 18px; font-variant-numeric: tabular-nums; }

@media (max-width: 1000px) {
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .monitor-row, .bottom-row { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 640px) {
  .st-header { padding: 0 var(--st-s-3); gap: var(--st-s-2); }
  .monitor { padding: var(--st-s-3); gap: var(--st-s-4); }
  .metrics { grid-template-columns: minmax(0, 1fr); }
}
</style>
<script>
// Follow the chat UI theme setting (localStorage "LlamaUi.config".theme) so /monitor matches
// llama.cpp web, falling back to the OS preference when it is unset or 'system'.
(() => {
  const KEY = 'LlamaUi.config';
  const mq  = matchMedia('(prefers-color-scheme: light)');
  const apply = () => {
    let mode = '';
    try { mode = (JSON.parse(localStorage.getItem(KEY) || '{}') || {}).theme || ''; } catch (e) {}
    if (mode !== 'light' && mode !== 'dark') mode = mq.matches ? 'light' : 'dark';
    document.documentElement.dataset.theme = mode;
  };
  apply();
  addEventListener('storage', e => { if (!e.key || e.key === KEY) apply(); });
  mq.addEventListener('change', apply);
})();
</script>
</head>
<body>
<header class="st-header">
  <a class="st-header__brand" href="/" title="Back to Chat" aria-label="llama.cpp — back to chat">
    <svg class="st-header__mark" viewBox="0 0 600 600" aria-hidden="true">
      <path d="M600 392L504.249 558L504.137 557.929C487.252 584.069 458.193 600 426.864 600H120L240 392H600Z" fill="currentColor"/>
      <path d="M240 392H0L199.602 46.0254C216.032 17.5463 246.411 3.25756e-05 279.29 0H466.154L240 392Z" fill="currentColor"/>
    </svg>
  </a>
  <span class="st-header__spacer"></span>
  <span class="st-pill" id="pill" data-state="idle">
    <span class="st-pill__dot"></span>
    <span id="pill-text">Connecting&hellip;</span>
  </span>
</header>

<main class="monitor">
  <!-- Model state -->
  <section class="st-card state-card">
    <div class="state-card__head">
      <span class="card-title">Model state</span>
      <span class="badges" id="state-badges">
        <span class="st-badge" data-s="idle">Idle</span>
        <span class="st-badge" data-s="unloaded">Unloaded</span>
        <span class="st-badge st-badge--reading" data-s="reading">Reading</span>
        <span class="st-badge st-badge--generating" data-s="generating">Generating</span>
        <span class="st-badge st-badge--queued" data-s="queued">Queued</span>
        <span class="st-badge st-badge--error" data-s="error">Error</span>
      </span>
    </div>
    <div class="state-card__row">
      <span id="state-label">Connecting&hellip;</span>
      <span class="muted" id="state-detail"></span>
    </div>
    <div class="st-progress" id="state-progress"><div class="st-progress__bar" id="state-bar" style="width:0%"></div></div>
  </section>

  <!-- 8-card Metrics Grid -->
  <section class="metrics" id="metrics"></section>

  <!-- Context Fill + Expert Honeycomb -->
  <section class="monitor-row">
    <div class="st-card ctx-card">
      <span class="card-title">Context fill</span>
      <div class="ctx-gauge">
        <svg class="st-gauge" viewBox="0 0 120 120" aria-hidden="true">
          <circle class="st-gauge__track" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round"
                  stroke-dasharray="235.6 314.2" transform="rotate(135 60 60)"/>
          <circle class="st-gauge__fill ctx-seg--cached" id="ctx-seg-cached" cx="60" cy="60" r="50" fill="none" stroke-width="10"
                  stroke-dasharray="0 314.2" transform="rotate(135 60 60)"/>
          <circle class="st-gauge__fill ctx-seg--read" id="ctx-seg-read" cx="60" cy="60" r="50" fill="none" stroke-width="10"
                  stroke-dasharray="0 314.2" transform="rotate(135 60 60)"/>
          <circle class="st-gauge__fill ctx-seg--answer" id="ctx-seg-answer" cx="60" cy="60" r="50" fill="none" stroke-width="10"
                  stroke-dasharray="0 314.2" transform="rotate(135 60 60)"/>
        </svg>
        <div class="ctx-gauge__label">
          <span class="ctx-gauge__pct" id="ctx-pct">0%</span>
          <span class="muted" id="ctx-sub">&ndash;</span>
        </div>
      </div>
      <ul class="ctx-legend">
        <li id="ctx-row-cached"><span class="ctx-key ctx-key--cached"></span><span>Cached</span><span class="muted" id="ctx-leg-cached">&ndash;</span></li>
        <li id="ctx-row-read"><span class="ctx-key ctx-key--read"></span><span>Reading</span><span class="muted" id="ctx-leg-read">&ndash;</span></li>
        <li id="ctx-row-answer"><span class="ctx-key ctx-key--answer"></span><span>Answer</span><span class="muted" id="ctx-leg-answer">&ndash;</span></li>
        <li id="ctx-row-free"><span class="ctx-key ctx-key--free"></span><span>Free</span><span class="muted" id="ctx-leg-free">&ndash;</span></li>
      </ul>

      <div class="bar-row"><span>Experts in VRAM</span><span class="muted" id="slots-text">&ndash;</span></div>
      <div class="st-progress"><div class="st-progress__bar" id="slots-bar" style="width:0%"></div></div>

      <div class="bar-row"><span>System RAM</span><span class="muted" id="ram-text">&ndash;</span></div>
      <div class="st-progress" id="ram-progress"><div class="st-progress__bar" id="ram-bar" style="width:0%"></div></div>

      <div class="bar-row"><span>GPU temperature</span><span class="muted" id="temp-text">&ndash;</span></div>
      <div class="st-progress" data-tone="warn"><div class="st-progress__bar" id="temp-bar" style="width:0%"></div></div>

      <div class="bar-row"><span>Multimodal (mmproj)</span><span class="muted" id="mm-text">&ndash;</span></div>
    </div>

    <div class="st-card exp-card">
      <div class="exp-head">
        <span class="card-title" id="exp-title">Experts</span>
        <div class="exp-leg" id="exp-leg"></div>
      </div>
      <div class="exp-map" id="exp-map"></div>
      <div class="exp-foot" id="exp-foot"><span>Waiting for telemetry&hellip;</span></div>
    </div>
  </section>

  <!-- Recent Requests -->
  <section class="st-card req-card">
    <div class="req-head">
      <span class="card-title">Recent requests</span>
      <button class="st-btn st-btn--secondary" id="req-all" type="button" hidden>Show all</button>
    </div>
    <div class="table-wrap" id="req-wrap">
      <table class="st-table">
        <thead>
          <tr>
            <th>Time</th>
            <th>Status</th>
            <th class="num">Prompt</th>
            <th class="num">Reused</th>
            <th class="num">Output</th>
            <th class="num" title="New prompt tokens per second, excluding reused KV cache tokens">Prefill t/s</th>
            <th class="num">Decode t/s</th>
            <th class="num" id="req-hit" title="Share of routed decode experts already resident in VRAM">VRAM hit</th>
            <th class="num" id="req-spec" title="Speculative decoding draft acceptance rate">Spec</th>
            <th class="num">Duration</th>
          </tr>
        </thead>
        <tbody id="req-body"><tr><td colspan="10" class="muted">No requests yet</td></tr></tbody>
      </table>
    </div>
    <p class="muted req-totals" id="req-totals"></p>
  </section>

  <!-- Elastic VRAM + GPUs -->
  <section class="bottom-row">
    <div class="st-card">
      <div class="req-head">
        <span class="card-title">Elastic VRAM control</span>
        <span class="muted small" id="elastic-tag">POST /v1/vram</span>
      </div>
      <div class="controls-row">
        <label class="muted small" for="devSelect">Device</label>
        <select class="st-input" id="devSelect"><option value="">All GPUs</option></select>
        <label class="muted small" for="reserveInput">Reserve free MiB</label>
        <input class="st-input" id="reserveInput" type="number" min="0" step="128" value="4096" style="width:104px">
        <button class="st-btn st-btn--primary" id="btnShrink" type="button">Apply reserve</button>
        <button class="st-btn st-btn--secondary" id="btnRestore" type="button">Restore full cache</button>
      </div>
      <div class="vram-msg" id="vramMsg"></div>
    </div>

    <div class="st-card">
      <div class="req-head"><span class="card-title">GPUs</span><span class="muted small" id="gpu-count"></span></div>
      <div class="table-wrap" style="margin-top:8px">
        <table class="st-table">
          <thead><tr><th>#</th><th>Device</th><th class="num">VRAM</th><th class="num">Util</th><th class="num">Temp</th><th class="num">Power</th></tr></thead>
          <tbody id="gpuRows"><tr><td colspan="6" class="muted">No GPU devices reported</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n, d = 0) => (n == null || !Number.isFinite(n)) ? '–' : Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const gb  = (b, d = 1) => (b == null || !Number.isFinite(b)) ? '–' : (b / (1024 ** 3)).toFixed(d);
const ctxfmt = (n) => !n ? '' : (n >= 1024 ? `${Math.round(n / 1024)}K` : String(n));

const ICONS = {
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4m0-4h.01"/>',
  gauge: '<path d="M12 14l4-4M3.34 19a10 10 0 1 1 17.32 0"/>',
  gpu: '<rect x="4" y="6" width="16" height="12" rx="2"/><path d="M8 10h2v4H8zm6 0h2v4h-2zM2 10h2m-2 4h2m16-4h2m-2 4h2"/>',
  layers: '<path d="M12 2 2 7l10 5 10-5-10-5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  thermometer: '<path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0Z"/>',
  bolt: '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8Z"/>',
  link: '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 1v3m6-3v3M9 20v3m6-3v3M1 9h3m-3 6h3m16-6h3m-3 6h3"/>',
};
const iconSvg = (k) => `<svg class="st-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[k] || ''}</svg>`;

const METRICS = [
  { key: 'model', label: 'Model',    icon: 'info' },
  { key: 'speed', label: 'Speed',    icon: 'gauge' },
  { key: 'gpu',   label: 'GPU load', icon: 'gpu',         max: 100 },
  { key: 'vram',  label: 'VRAM',     icon: 'layers' },
  { key: 'temp',  label: 'GPU temp', icon: 'thermometer', max: 90, tone: 'warn' },
  { key: 'power', label: 'Power',    icon: 'bolt' },
  { key: 'pcie',  label: 'PCIe',     icon: 'link',        tone: 'info' },
  { key: 'cpu',   label: 'CPU',      icon: 'cpu',         max: 100 },
];

$('metrics').innerHTML = METRICS.map((m) => `
  <div class="st-card metric-card${m.key === 'model' ? ' model-card' : ''}">
    <div class="st-metric">
      <span class="st-metric__label">${iconSvg(m.icon)}${esc(m.label)}</span>
      ${m.key === 'speed' ? `
        <div class="speed-values">
          <div>
            <span class="st-metric__value" id="mv-speed">&ndash;</span>
            <span class="st-metric__sub" id="ms-speed">Decode</span>
            <span class="st-metric__sub speed-range" id="sr-speed"></span>
          </div>
          <div class="speed-prefill">
            <span class="st-metric__value" id="mv-prefill">&ndash;</span>
            <span class="st-metric__sub" id="ms-prefill">Prefill</span>
            <span class="st-metric__sub speed-range" id="sr-prefill"></span>
          </div>
        </div>
      ` : m.key === 'model' ? `
        <span class="st-metric__value model-card__name" id="mv-model">&ndash;</span>
        <span class="st-metric__sub" id="ms-model"></span>
      ` : `
        <span class="st-metric__value" id="mv-${m.key}">&ndash;</span>
        <span class="st-metric__sub" id="ms-${m.key}"></span>
        ${(m.key === 'temp' || m.key === 'power') ? `<span class="st-metric__sub speed-range" id="sr-${m.key}"></span>` : ''}
      `}
      ${m.key === 'model' ? `<div class="model-card__facts" id="model-facts"></div>` : `
        <svg class="st-metric__spark" id="sp-${m.key}" viewBox="0 0 100 32" preserveAspectRatio="none"${m.tone ? ` data-tone="${m.tone}"` : ''}>
          <path class="area" fill="currentColor" opacity=".12"/>
          <path class="line" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
          ${m.key === 'speed' ? `
            <g id="sp-prefill" class="speed-prefill">
              <path class="area" fill="currentColor" opacity=".12"/>
              <path class="line" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
            </g>` : ''}
        </svg>
      `}
    </div>
  </div>
`).join('');

const MAX_PTS = 90;
const hist = { speed: [], prefill: [], gpu: [], vram: [], temp: [], power: [], pcie: [], cpu: [] };
let hwStats = { key: '', tempSum: 0, tempN: 0, tempMax: 0, pwrSum: 0, pwrN: 0, pwrMax: 0 };
let reqShowAll = false;
let lastStatus = null;
let hexMapKey = '';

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

  if (d && d.status === 'unloaded') {
    $('exp-title').textContent = 'Experts';
    leg.innerHTML = '';
    foot.innerHTML = '<span>No model loaded</span>';
    const cls = Array(240).fill('off');
    paintHexMap(cls, cls.map(() => ''));
    mapEl.title = 'Load a model to inspect live expert cache residency.';
    return;
  }

  if (em && Array.isArray(em.tier) && em.tier.length > 0) {
    $('exp-title').textContent = 'Experts';
    const tot = em.total || em.tier.length;
    const vramPct = tot > 0 ? (100 * (em.vram || 0)) / tot : 0;
    const ramPct  = tot > 0 ? (100 * (em.ram  || 0)) / tot : 0;
    const hitPct  = vram.hit_rate != null ? (100 * vram.hit_rate) : null;
    leg.innerHTML =
      `<span><i class="exp-swatch" style="--sw:var(--st-accent)"></i>VRAM <b>${vramPct.toFixed(1)}%</b></span>` +
      `<span><i class="exp-swatch" style="--sw:var(--st-hex-ram)"></i>RAM <b>${ramPct.toFixed(1)}%</b></span>` +
      (hitPct != null ? `<span>Decode hit <b>${hitPct.toFixed(1)}%</b></span>` : '');
    const cls = em.tier.map((t, i) => `t${t <= 2 ? t : 1}${em.miss && em.miss[i] ? ' miss' : ''}`);
    const op  = em.tier.map((t, i) => {
      const h = (em.heat && em.heat[i]) || 0;
      if (t === 0) return (0.28 + 0.70 * (h / 15)).toFixed(2);
      return (0.24 + 0.56 * (h / 15)).toFixed(2);
    });
    paintHexMap(cls, op);
    const missCount = em.miss ? em.miss.reduce((a, b) => a + (b ? 1 : 0), 0) : 0;
    foot.innerHTML =
      `<span>${fmt(em.sampled)} of ${fmt(tot)} experts sampled (${fmt(em.vram)} in VRAM)</span>` +
      `<span>Bright: hot (LRFU) &middot; <i>Outline</i>: recent PCIe upload${missCount ? ` (${missCount})` : ''}</span>`;
    mapEl.title = `Each hexagon is one sampled expert (${fmt(em.sampled)} of ${fmt(tot)}). Teal: resident in VRAM. Slate: in host RAM. Brightness: LRFU heat. Ember outline: recently fetched from RAM over PCIe.`;
    return;
  }

  // Dense model or MoE model fully resident on GPU (no MoE cache active)
  $('exp-title').textContent = vram.active ? 'Experts' : 'Model residency';
  const N = 240;
  const gpus = (d && d.gpus) || [];
  const gpuUsed = gpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
  if (gpuUsed > 0) {
    leg.innerHTML = `<span><i class="exp-swatch" style="--sw:var(--st-accent)"></i>GPU VRAM <b>100%</b></span>`;
    const cls = Array(N).fill('t0 flat');
    paintHexMap(cls, cls.map(() => ''));
    foot.innerHTML = `<span>All active layers resident on GPU (${gb(gpuUsed)} GB VRAM)</span><span>No host expert cache needed</span>`;
    mapEl.title = 'All weights resident in GPU VRAM.';
  } else {
    leg.innerHTML = '';
    const cls = Array(N).fill('off');
    paintHexMap(cls, cls.map(() => ''));
    foot.innerHTML = '<span>No MoE cache active</span>';
    mapEl.title = '';
  }
}

if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(() => { hexMapKey = ''; if (lastStatus) renderExperts(lastStatus); }).observe($('exp-map'));
}

function pushHist(k, v) {
  const a = hist[k];
  a.push(v == null || !Number.isFinite(v) ? 0 : v);
  if (a.length > MAX_PTS) a.shift();
}

function drawSpark(id, values, max) {
  const el = $(id);
  if (!el) return;
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (v.length < 2) {
    el.querySelector('.line').setAttribute('d', '');
    el.querySelector('.area').setAttribute('d', '');
    return;
  }
  const top = Math.max(max || 0, ...v, 1);
  const pts = v.map((x, i) => [(i / (v.length - 1)) * 100, 30 - (Math.min(x, top) / top) * 26]);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join('');
  el.querySelector('.line').setAttribute('d', line);
  el.querySelector('.area').setAttribute('d', `${line}L100,32L0,32Z`);
}

function setMetric(key, val, unit, sub) {
  const mv = $('mv-' + key);
  if (mv) mv.innerHTML = val == null ? '&ndash;' : `${esc(val)}${unit ? `<small>${esc(unit)}</small>` : ''}`;
  const ms = $('ms-' + key);
  if (ms) ms.textContent = sub || '';
}

function renderContext(live, model) {
  const maxCtx = (live && live.n_ctx) || (model && model.n_ctx) || 0;
  const cached = (live && live.prompt_cached) || 0;
  const read   = (live && live.prompt_read) || 0;
  const answer = (live && live.generated) || 0;
  const used   = Math.min(maxCtx || (cached + read + answer), cached + read + answer);
  const free   = maxCtx ? Math.max(0, maxCtx - used) : 0;
  const pct    = maxCtx ? Math.min(100, (100 * used) / maxCtx) : 0;

  const arc = 235.6; // 270 deg of r=50 circle (circumference 314.16)
  const setSeg = (id, len, off) => {
    const el = $(id);
    el.setAttribute('stroke-dasharray', `${Math.max(0, len).toFixed(2)} 314.2`);
    el.setAttribute('stroke-dashoffset', `${(-off).toFixed(2)}`);
  };
  if (maxCtx > 0) {
    const lC = (Math.min(cached, maxCtx) / maxCtx) * arc;
    const lR = (Math.min(read, Math.max(0, maxCtx - cached)) / maxCtx) * arc;
    const lA = (Math.min(answer, Math.max(0, maxCtx - cached - read)) / maxCtx) * arc;
    setSeg('ctx-seg-cached', lC, 0);
    setSeg('ctx-seg-read',   lR, lC);
    setSeg('ctx-seg-answer', lA, lC + lR);
  } else {
    setSeg('ctx-seg-cached', 0, 0);
    setSeg('ctx-seg-read',   0, 0);
    setSeg('ctx-seg-answer', 0, 0);
  }

  const pctEl = $('ctx-pct');
  pctEl.textContent = `${fmt(pct, pct > 0 && pct < 1 ? 1 : 0)}%`;
  if (pct >= 90) pctEl.dataset.tone = 'danger';
  else if (pct >= 75) pctEl.dataset.tone = 'warn';
  else delete pctEl.dataset.tone;

  $('ctx-sub').textContent = maxCtx ? `${fmt(used)} / ${ctxfmt(maxCtx)}` : '–';
  $('ctx-leg-cached').textContent = maxCtx ? fmt(cached) : '–';
  $('ctx-leg-read').textContent   = maxCtx ? fmt(read)   : '–';
  $('ctx-leg-answer').textContent = maxCtx ? fmt(answer) : '–';
  $('ctx-leg-free').textContent   = maxCtx ? fmt(free)   : '–';

  const st = (live && live.state) || 'idle';
  $('ctx-row-cached').classList.toggle('is-now', false);
  $('ctx-row-read').classList.toggle('is-now', st === 'reading');
  $('ctx-row-answer').classList.toggle('is-now', st === 'generating');
  $('ctx-row-free').classList.toggle('is-now', false);
}

async function poll() {
  try {
    const r = await fetch('/v1/status', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();

    const live   = d.live   || {};
    const model  = d.model  || {};
    const totals = d.totals || {};
    const vram   = d.vram   || {};
    const mm     = d.mmproj || {};
    const cpu    = d.cpu    || {};
    const ram    = d.ram    || {};
    const gpus   = d.gpus   || [];
    const reqs   = d.requests || [];
    const last   = reqs.length ? reqs[0] : null;

    const rawState = d.status === 'unloaded' ? 'unloaded' : (live.state || 'idle');
    const state = live.queued > 0 && rawState === 'idle' ? 'queued' : rawState;

    // Header pill
    const pill = $('pill');
    pill.dataset.state = state;
    const pillNames = {
      idle: 'Idle', unloaded: 'Unloaded', reading: 'Reading prompt',
      generating: `Generating · ${fmt(live.decode_tps, 1)} t/s`, queued: `Queued (${live.queued})`, error: 'Error'
    };
    $('pill-text').textContent = pillNames[state] || state;

    // State card badges & progress
    for (const b of document.querySelectorAll('#state-badges .st-badge')) {
      b.classList.toggle('on', b.dataset.s === state || (live.queued > 0 && b.dataset.s === 'queued'));
    }
    const prog = $('state-progress');
    let label = 'Waiting for a request', detail = '', pct = 0;
    if (state === 'unloaded') {
      label = 'No model loaded';
      delete prog.dataset.tone;
      detail = d.router ? 'Select a model in Chat or POST /models/load.' : '';
    } else if (state === 'reading') {
      label = 'Reading prompt';
      prog.dataset.tone = 'info';
      const freshTot = Math.max(0, (live.prompt_total || 0) - (live.prompt_cached || 0));
      if (freshTot > 0) {
        pct = Math.min(100, (100 * (live.prompt_read || 0)) / freshTot);
        detail = `${fmt(live.prompt_read)} / ${fmt(freshTot)} new tokens · ${fmt(pct)}%` +
                 (live.prefill_tps > 0 ? ` · ${fmt(live.prefill_tps)} t/s` : '');
      } else {
        detail = `${fmt(live.prompt_total)} tokens`;
      }
    } else if (state === 'generating') {
      label = 'Generating';
      delete prog.dataset.tone;
      pct = live.max_tokens > 0 ? Math.min(100, (100 * (live.generated || 0)) / live.max_tokens) : 100;
      detail = `${fmt(live.generated)} tokens` + (live.decode_tps > 0 ? ` · ${fmt(live.decode_tps, 1)} tok/s` : '');
    } else if (last) {
      delete prog.dataset.tone;
      detail = `last: ${fmt(last.output_tokens)} tokens` +
               (last.decode_tps > 0 ? ` at ${fmt(last.decode_tps, 1)} tok/s` : '') +
               (last.prefill_tps > 0 ? ` · prefill ${fmt(last.prefill_tps)} t/s` : '');
    } else {
      delete prog.dataset.tone;
    }
    $('state-label').textContent = label;
    $('state-detail').textContent = detail;
    $('state-bar').style.width = `${pct.toFixed(1)}%`;

    // 1. Model card
    $('mv-model').textContent = model.name || (d.status === 'unloaded' ? 'Unloaded' : '–');
    const mSubs = [];
    if (model.n_ctx) mSubs.push(`${ctxfmt(model.n_ctx)} ctx`);
    if (model.n_ubatch) mSubs.push(`ub ${model.n_ubatch}`);
    if (model.mtp_window > 0) mSubs.push(`MTP ${ctxfmt(model.mtp_window)}`);
    $('ms-model').textContent = mSubs.join(' · ');

    const facts = [];
    if (totals.requests > 0) {
      facts.push(['Decode avg', totals.decode_avg_tps > 0 ? `${fmt(totals.decode_avg_tps, 1)} t/s` : '–']);
      facts.push(['Prefill avg', totals.prefill_avg_tps > 0 ? `${fmt(totals.prefill_avg_tps)} t/s` : '–']);
      facts.push(['Per request', `${fmt(totals.prompt_tokens / totals.requests)} in · ${fmt(totals.output_tokens / totals.requests, 1)} out`]);
      const reusedPct = totals.prompt_tokens > 0 ? (100 * (totals.reused_tokens || 0)) / totals.prompt_tokens : 0;
      facts.push(['Prompt reused', `${fmt(reusedPct)}%`]);
      if (totals.draft_tokens > 0) {
        facts.push(['Spec accept', `${fmt((100 * totals.draft_accepted) / totals.draft_tokens, 1)}%`]);
      }
      const t0 = totals.since_s ? new Date(totals.since_s * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
      facts.push(['Since', `${t0 ? t0 + ' · ' : ''}${fmt(totals.requests)} req`]);
    }
    $('model-facts').innerHTML = facts.length
      ? facts.map(([k, v]) => `<span class="mf-k">${esc(k)}</span><span class="mf-v">${esc(v)}</span>`).join('')
      : `<span class="mf-k mf-k--wide">Averages start with the first request.</span>`;

    // 2. Speed card (Decode + Prefill split + dual sparkline)
    const decVal = state === 'generating' && live.decode_tps > 0 ? live.decode_tps
                 : (totals.decode_avg_tps > 0 ? totals.decode_avg_tps : (last && last.decode_tps > 0 ? last.decode_tps : null));
    const decSub = state === 'generating' ? 'Decode now'
                 : (totals.decode_avg_tps > 0 ? 'Decode · run avg' : last ? 'Decode last' : 'Decode');
    setMetric('speed', decVal == null ? null : fmt(decVal, 1), 't/s', decSub);

    const prfVal = (state === 'reading' || state === 'generating') && live.prefill_tps > 0 ? live.prefill_tps
                 : (totals.prefill_avg_tps > 0 ? totals.prefill_avg_tps : (last && last.prefill_tps > 0 ? last.prefill_tps : null));
    const prfSub = state === 'reading' ? 'Prefill now'
                 : state === 'generating' ? 'Prefill this req'
                 : (totals.prefill_avg_tps > 0 ? 'Prefill · run avg' : last ? 'Prefill last' : 'Prefill');
    setMetric('prefill', prfVal == null ? null : fmt(prfVal), 't/s', prfSub);

    const decVals = reqs.map((x) => x.decode_tps).filter((x) => x > 0);
    const prfVals = reqs.map((x) => x.prefill_tps).filter((x) => x > 0);
    $('sr-speed').textContent   = decVals.length >= 2 ? `${fmt(Math.min(...decVals), 1)}–${fmt(Math.max(...decVals), 1)}` : '';
    $('sr-prefill').textContent = prfVals.length >= 2 ? `${fmt(Math.min(...prfVals))}–${fmt(Math.max(...prfVals))}` : '';

    pushHist('speed',   state === 'generating' ? (live.decode_tps || 0) : 0);
    pushHist('prefill', state === 'reading'    ? (live.prefill_tps || 0) : 0);
    drawSpark('sp-speed',   hist.speed);
    drawSpark('sp-prefill', hist.prefill);

    // 3..7. GPU metrics
    const g0 = gpus.length ? gpus[0] : null;
    const multi = gpus.length > 1;
    const totVram = gpus.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
    const usedVram = gpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
    const utilVals = gpus.map((g) => g.gpu_util_pct).filter((x) => x >= 0);
    const gpuUtil = utilVals.length ? utilVals.reduce((a, b) => a + b, 0) / utilVals.length : null;
    const tempVals = gpus.map((g) => g.temp_c).filter((x) => x >= 0);
    const gpuTemp = tempVals.length ? Math.max(...tempVals) : null;
    const pwrVals = gpus.map((g) => g.power_w).filter((x) => x >= 0);
    const gpuPwr = pwrVals.length ? pwrVals.reduce((a, b) => a + b, 0) : null;
    const pwrLimVals = gpus.map((g) => g.power_limit_w).filter((x) => x > 0);
    const gpuPwrLim = pwrLimVals.length ? pwrLimVals.reduce((a, b) => a + b, 0) : null;

    setMetric('gpu', gpuUtil == null ? null : fmt(gpuUtil), '%',
              multi ? gpus.map((g) => `GPU ${g.index} ${g.gpu_util_pct >= 0 ? g.gpu_util_pct + '%' : '–'}`).join(' · ')
                    : (g0 ? g0.name : 'no GPU'));
    pushHist('gpu', gpuUtil);
    drawSpark('sp-gpu', hist.gpu, 100);

    const hitText = vram.hit_rate != null ? ` · ${(vram.hit_rate * 100).toFixed(1)}% hit` : '';
    const vramSub = vram.active
      ? `${fmt(vram.expert_slots)} experts cached${hitText}`
      : (g0 ? `${gb(g0.vram_free_bytes)} GB free` : '');
    setMetric('vram', totVram ? gb(usedVram) : null, totVram ? `/ ${gb(totVram, 0)} GB` : 'GB', vramSub);
    pushHist('vram', usedVram);
    drawSpark('sp-vram', hist.vram, totVram || 1);

    const runKey = `${totals.since_s || ''}|${model.name || ''}`;
    if (hwStats.key !== runKey) hwStats = { key: runKey, tempSum: 0, tempN: 0, tempMax: 0, pwrSum: 0, pwrN: 0, pwrMax: 0 };
    if (state === 'reading' || state === 'generating') {
      if (gpuTemp != null) { hwStats.tempSum += gpuTemp; hwStats.tempN++; hwStats.tempMax = Math.max(hwStats.tempMax, gpuTemp); }
      if (gpuPwr  != null) { hwStats.pwrSum  += gpuPwr;  hwStats.pwrN++;  hwStats.pwrMax  = Math.max(hwStats.pwrMax, gpuPwr); }
    }

    setMetric('temp', gpuTemp == null ? null : fmt(gpuTemp), '°C',
              multi ? gpus.map((g) => `GPU ${g.index} ${g.temp_c >= 0 ? g.temp_c + '°' : '–'}`).join(' · ') : '');
    $('sr-temp').textContent = hwStats.tempN > 0 ? `avg ${fmt(hwStats.tempSum / hwStats.tempN)}° · peak ${fmt(hwStats.tempMax)}°` : '';
    pushHist('temp', gpuTemp);
    drawSpark('sp-temp', hist.temp, 90);

    setMetric('power', gpuPwr == null ? null : fmt(gpuPwr), 'W',
              gpuPwrLim ? `of ${fmt(gpuPwrLim)} W limit` : '');
    $('sr-power').textContent = hwStats.pwrN > 0 ? `avg ${fmt(hwStats.pwrSum / hwStats.pwrN)} W · peak ${fmt(hwStats.pwrMax)} W` : '';
    pushHist('power', gpuPwr);
    drawSpark('sp-power', hist.power, gpuPwrLim || 450);

    const gen = g0 && (g0.pcie_gen_max > 0 ? g0.pcie_gen_max : g0.pcie_gen);
    const width = g0 && g0.pcie_width > 0 ? `x${g0.pcie_width}` + (g0.pcie_width_max > g0.pcie_width ? ` of x${g0.pcie_width_max}` : '') : '';
    const rx = g0 && g0.pcie_rx_mb_s >= 0 ? g0.pcie_rx_mb_s : null;
    const pcieSub = rx != null
      ? `to GPU ${fmt(rx, rx < 10 ? 1 : 0)} MB/s` + (g0.pcie_gen > 0 && gen && g0.pcie_gen < gen ? ` · idle Gen${g0.pcie_gen}` : '')
      : (g0 && g0.pcie_gen > 0 ? `active Gen${g0.pcie_gen}` : '');
    setMetric('pcie', gen > 0 ? `Gen${gen}` : null, width, pcieSub);
    pushHist('pcie', rx);
    drawSpark('sp-pcie', hist.pcie);

    // 8. CPU card
    const cpuPct = cpu.util_pct != null && cpu.util_pct >= 0 ? cpu.util_pct : null;
    setMetric('cpu', cpuPct == null ? null : fmt(cpuPct), '%', cpu.threads ? `${cpu.threads} threads` : '');
    pushHist('cpu', cpuPct);
    drawSpark('sp-cpu', hist.cpu, 100);

    // Context fill + Expert honeycomb + bars
    lastStatus = d;
    renderContext(live, model);
    renderExperts(d);

    const cacheBytes = (vram.expert_cache_mib || 0) * 1048576;
    $('slots-text').textContent = vram.active
      ? `${fmt(vram.expert_slots)} / ${fmt(vram.expert_slots_full)} · ${gb(cacheBytes)} GB`
      : 'Off';
    $('slots-bar').style.width = totVram && vram.active ? `${Math.min(100, (100 * cacheBytes) / totVram).toFixed(1)}%` : '0%';

    const ramT = ram.total_bytes || 0, ramU = ram.used_bytes || 0;
    const ramPct = ramT ? (100 * ramU) / ramT : 0;
    $('ram-text').textContent = ramT ? `${gb(ramU)} / ${gb(ramT, 0)} GB (${fmt(ramPct)}%)` : '–';
    $('ram-bar').style.width = `${ramPct.toFixed(1)}%`;
    if (ramPct > 92) $('ram-progress').dataset.tone = 'danger'; else delete $('ram-progress').dataset.tone;

    $('temp-text').textContent = gpuTemp == null ? '–' : `${fmt(gpuTemp)} °C`;
    $('temp-bar').style.width  = gpuTemp == null ? '0%' : `${Math.min(100, gpuTemp)}%`;

    $('mm-text').textContent = mm.loaded
      ? (mm.on_gpu ? 'GPU' : 'CPU') + (mm.on_demand ? ` (on-demand · ${mm.idle_timeout_s}s)` : ' (resident)')
      : (mm.configured ? 'Unloaded (on-demand)' : 'None');

    // Recent requests table
    const anyHit  = reqs.some((x) => x.hit_rate != null);
    const anySpec = reqs.some((x) => x.draft_tokens > 0);
    $('req-hit').hidden  = !anyHit;
    $('req-spec').hidden = !anySpec;
    const colSpan = 8 + (anyHit ? 1 : 0) + (anySpec ? 1 : 0);

    if (!reqs.length) {
      $('req-body').innerHTML = `<tr><td colspan="${colSpan}" class="muted">No requests yet</td></tr>`;
    } else {
      const badgeMap = {
        stop: ['', 'Done'], length: ['', 'Max tokens'],
        cancel: ['st-badge--queued', 'Stopped'], error: ['st-badge--error', 'Error']
      };
      const rows = reqShowAll ? reqs : reqs.slice(0, 12);
      $('req-body').innerHTML = rows.map((x) => {
        const [cls, txt] = badgeMap[x.finish] || ['', x.finish || '–'];
        const t = x.time_s ? new Date(x.time_s * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '–';
        const hitStr  = x.hit_rate == null ? '–' : `${(x.hit_rate * 100).toFixed(1)}%`;
        const specStr = x.draft_tokens > 0 ? `${((100 * x.draft_accepted) / x.draft_tokens).toFixed(0)}%` : '–';
        return `<tr>
          <td>${esc(t)}</td>
          <td><span class="st-badge ${cls}">${esc(txt)}</span></td>
          <td class="num">${fmt(x.prompt_tokens)}</td>
          <td class="num">${fmt(x.reused)}</td>
          <td class="num">${fmt(x.output_tokens)}</td>
          <td class="num">${x.prefill_tps > 0 ? fmt(x.prefill_tps) : '–'}</td>
          <td class="num">${x.decode_tps > 0 ? fmt(x.decode_tps, 1) : '–'}</td>
          ${anyHit  ? `<td class="num">${hitStr}</td>` : ''}
          ${anySpec ? `<td class="num">${specStr}</td>` : ''}
          <td class="num">${fmt(x.duration_s, 1)} s</td>
        </tr>`;
      }).join('');
    }
    const allBtn = $('req-all');
    allBtn.hidden = reqs.length <= 12;
    allBtn.textContent = reqShowAll ? 'Show fewer' : `Show all (${reqs.length})`;
    $('req-wrap').classList.toggle('all', reqShowAll);
    $('req-totals').textContent = totals.requests > 0
      ? `Total: ${fmt(totals.requests)} requests · ${fmt(totals.prompt_tokens)} prompt (${fmt(totals.reused_tokens)} reused) · ${fmt(totals.output_tokens)} output`
      : '';

    // Elastic controls & GPU table
    $('elastic-tag').textContent = vram.elastic
      ? `Elastic ON · reserve ${vram.reserve_mib || 0} MiB`
      : (vram.active ? 'Static MoE cache' : 'No elastic cache active');
    $('btnShrink').disabled  = !vram.elastic;
    $('btnRestore').disabled = !vram.elastic;

    const devSel = $('devSelect');
    if (gpus.length && devSel.options.length === 1) {
      gpus.forEach((g) => {
        const opt = document.createElement('option');
        opt.value = String(g.index);
        opt.textContent = `GPU ${g.index}`;
        devSel.appendChild(opt);
      });
    }
    $('gpu-count').textContent = gpus.length ? `${gpus.length} device${gpus.length > 1 ? 's' : ''}` : '';
    $('gpuRows').innerHTML = gpus.length
      ? gpus.map((g) => `<tr>
          <td>${g.index}</td>
          <td>${esc(g.name)}</td>
          <td class="num">${gb(g.vram_used_bytes)} / ${gb(g.vram_total_bytes)} GB</td>
          <td class="num">${g.gpu_util_pct >= 0 ? g.gpu_util_pct + '%' : '–'}</td>
          <td class="num">${g.temp_c >= 0 ? g.temp_c + '°C' : '–'}</td>
          <td class="num">${g.power_w >= 0 ? fmt(g.power_w) + ' W' : '–'}</td>
        </tr>`).join('')
      : '<tr><td colspan="6" class="muted">No GPU devices reported</td></tr>';
  } catch (e) {
    const pill = $('pill');
    pill.dataset.state = 'error';
    $('pill-text').textContent = 'Offline';
    for (const b of document.querySelectorAll('#state-badges .st-badge')) b.classList.toggle('on', b.dataset.s === 'error');
    $('state-label').textContent = 'Cannot reach server';
    $('state-detail').textContent = String(e.message || e);
  }
}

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
      ? `OK: cache ${j.expert_cache_mib} / ${j.expert_cache_full_mib} MiB · free VRAM ${j.vram_free_mib} MiB`
      : `Error (${r.status}): ${j.error ? j.error.message : JSON.stringify(j)}`;
    poll();
  } catch (e) {
    msg.textContent = 'Request failed: ' + e;
  }
}

$('btnShrink').onclick  = () => sendVram(parseInt($('reserveInput').value || '0', 10));
$('btnRestore').onclick = () => sendVram(null);
$('req-all').onclick = () => { reqShowAll = !reqShowAll; poll(); };

poll();
setInterval(poll, 1000);
</script>
</body>
</html>
)HTML";

} // namespace server_monitor
