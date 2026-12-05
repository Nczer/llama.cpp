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
  .insp-layout { grid-template-columns: minmax(0, 1fr); height: auto; }
  .insp-list { max-height: 260px; }
}
@media (max-width: 640px) {
  .st-header { padding: 0 var(--st-s-3); gap: var(--st-s-2); }
  .monitor { padding: var(--st-s-3); gap: var(--st-s-4); }
  .metrics { grid-template-columns: minmax(0, 1fr); }
}

/* Pro-grade header tabs, footer log ticker, Request Inspector & Logs viewer */
body { padding-bottom: 34px; }
.nav-tabs {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 3px; border-radius: 9px; background: var(--st-surface-2); border: 1px solid var(--st-line-soft);
}
.nav-tab {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 12px; border: 0; border-radius: 7px; background: transparent;
  color: var(--st-ink-muted); font: inherit; font-size: var(--st-fs-sm); font-weight: var(--st-fw-medium);
  cursor: pointer; transition: background .15s, color .15s;
}
.nav-tab:hover { color: var(--st-ink); }
.nav-tab.is-active { background: var(--st-surface); color: var(--st-ink); box-shadow: 0 1px 2px rgba(0,0,0,.18); }
.nav-cnt {
  font-size: 11px; padding: 1px 6px; border-radius: 999px;
  background: var(--st-surface-2); color: var(--st-ink-muted); font-variant-numeric: tabular-nums;
}
.nav-cnt.live { background: color-mix(in srgb, var(--st-accent) 22%, transparent); color: var(--st-accent); }
.nav-cnt.warn { background: color-mix(in srgb, var(--st-warn) 22%, transparent); color: var(--st-warn-text); }
.nav-cnt.err  { background: color-mix(in srgb, var(--st-ember) 22%, transparent); color: var(--st-danger-text); }

.tab-panel { display: none; }
.tab-panel.is-active { display: flex; flex-direction: column; gap: var(--st-s-4); }

.st-table tbody tr.clickable { cursor: pointer; }
.st-table tbody tr.clickable:hover td { background: color-mix(in srgb, var(--st-accent) 9%, var(--st-surface-2)); }

/* Request Transcript Inspector */
.insp-layout {
  display: grid; grid-template-columns: 330px minmax(0, 1fr); gap: var(--st-s-4);
  height: calc(100vh - 132px); min-height: 520px;
}
.insp-side { display: flex; flex-direction: column; gap: var(--st-s-2); min-height: 0; padding: var(--st-s-3); }
.insp-filters { display: flex; gap: 4px; flex-wrap: wrap; }
.pill-btn {
  padding: 4px 9px; border-radius: 6px; border: 1px solid var(--st-line-soft);
  background: transparent; color: var(--st-ink-muted); font: inherit; font-size: var(--st-fs-xs);
  font-weight: var(--st-fw-medium); cursor: pointer;
}
.pill-btn:hover { color: var(--st-ink); border-color: var(--st-line); }
.pill-btn.is-active { background: color-mix(in srgb, var(--st-accent) 16%, transparent); border-color: var(--st-accent); color: var(--st-ink); }
.insp-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-right: 2px; }
.req-item {
  display: flex; flex-direction: column; gap: 4px; padding: 9px 10px; border-radius: 8px;
  border: 1px solid var(--st-line-soft); background: var(--st-bg); cursor: pointer; text-align: left;
  transition: border-color .12s, background .12s;
}
.req-item:hover { border-color: var(--st-line); background: var(--st-surface-2); }
.req-item.is-selected { border-color: var(--st-accent); background: color-mix(in srgb, var(--st-accent) 10%, var(--st-surface)); }
.req-item__top { display: flex; align-items: center; gap: 6px; font-size: var(--st-fs-xs); }
.req-dot { width: 7px; height: 7px; border-radius: 50%; flex: none; background: var(--st-ink-muted); }
.req-dot.done { background: var(--st-accent); }
.req-dot.active { background: var(--st-info); box-shadow: 0 0 0 3px color-mix(in srgb, var(--st-info) 25%, transparent); animation: pulse-dot 1.2s infinite; }
.req-dot.error { background: var(--st-ember); }
.req-dot.cancelled { background: var(--st-warn); }
@keyframes pulse-dot { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
.api-tag {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; font-weight: 600;
  padding: 1px 5px; border-radius: 4px; background: var(--st-surface-2); color: var(--st-ink-soft);
  text-transform: uppercase; letter-spacing: .03em;
}
.req-item__prev {
  font-size: var(--st-fs-xs); color: var(--st-ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.req-item__meta {
  display: flex; justify-content: space-between; gap: 6px; font-size: 11px; color: var(--st-ink-muted);
  font-variant-numeric: tabular-nums;
}

.insp-main { display: flex; flex-direction: column; min-height: 0; padding: 0; overflow: hidden; }
.insp-head {
  display: flex; flex-direction: column; gap: var(--st-s-2); padding: var(--st-s-3) var(--st-s-4);
  border-bottom: 1px solid var(--st-line-soft); background: var(--st-surface);
}
.insp-head__top { display: flex; align-items: center; justify-content: space-between; gap: var(--st-s-2); flex-wrap: wrap; }
.insp-metrics {
  display: flex; gap: 14px; flex-wrap: wrap; font-size: var(--st-fs-xs); color: var(--st-ink-muted);
  font-variant-numeric: tabular-nums;
}
.insp-metrics b { color: var(--st-ink); font-weight: var(--st-fw-medium); }
.insp-subbar {
  display: flex; align-items: center; justify-content: space-between; gap: var(--st-s-2);
  padding: 6px var(--st-s-4); border-bottom: 1px solid var(--st-line-soft); background: var(--st-surface-2);
}
.insp-subtabs { display: flex; gap: 4px; }
.insp-body { flex: 1; overflow-y: auto; padding: var(--st-s-4); display: flex; flex-direction: column; gap: var(--st-s-3); }
.turn {
  border: 1px solid var(--st-line-soft); border-radius: 9px; overflow: hidden; background: var(--st-bg);
}
.turn__head {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 6px 12px; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .05em;
  border-bottom: 1px solid var(--st-line-soft); background: var(--st-surface-2); color: var(--st-ink-soft);
}
.turn--system .turn__head    { border-left: 3px solid var(--st-ink-muted); }
.turn--user .turn__head      { border-left: 3px solid var(--st-info); color: var(--st-ink); }
.turn--assistant .turn__head { border-left: 3px solid var(--st-accent); color: var(--st-ink); }
.turn--tool .turn__head      { border-left: 3px solid var(--st-warn); }
.turn__body {
  padding: 10px 12px; font-size: var(--st-fs-sm); line-height: 1.55; white-space: pre-wrap;
  word-break: break-word; color: var(--st-ink);
}
.turn__body.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
.turn__think {
  margin: 8px 12px 0; border: 1px dashed var(--st-line); border-radius: 7px;
  background: color-mix(in srgb, var(--st-surface-2) 60%, transparent);
}
.turn__think summary {
  cursor: pointer; padding: 6px 10px; font-size: var(--st-fs-xs); color: var(--st-ink-muted);
  font-weight: var(--st-fw-medium); user-select: none;
}
.turn__think pre {
  margin: 0; padding: 8px 10px 10px; border-top: 1px dashed var(--st-line-soft);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.5;
  white-space: pre-wrap; word-break: break-word; color: var(--st-ink-soft);
}
.tool-call-box {
  margin: 8px 12px 10px; border: 1px solid var(--st-line); border-radius: 7px; overflow: hidden;
  background: var(--st-surface);
}
.tool-call-box__head {
  padding: 5px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  font-weight: 600; background: var(--st-surface-2); color: var(--st-warn-text);
  display: flex; justify-content: space-between;
}
.tool-call-box pre {
  margin: 0; padding: 8px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; color: var(--st-ink-soft);
}
.caret { display: inline-block; width: 7px; height: 14px; background: var(--st-accent); vertical-align: -2px; margin-left: 2px; animation: pulse-dot .85s infinite; }
.fold-btn {
  margin-top: 6px; padding: 3px 8px; font-size: 11px; border-radius: 5px;
  border: 1px solid var(--st-line); background: var(--st-surface); color: var(--st-ink-soft); cursor: pointer;
}
.json-pre {
  margin: 0; padding: 12px; border-radius: 8px; border: 1px solid var(--st-line-soft);
  background: var(--st-bg); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; color: var(--st-ink-soft);
}
.tool-schema { border: 1px solid var(--st-line-soft); border-radius: 9px; overflow: hidden; background: var(--st-bg); }
.tool-schema__head {
  padding: 8px 12px; background: var(--st-surface-2); border-bottom: 1px solid var(--st-line-soft);
  display: flex; flex-direction: column; gap: 3px;
}
.tool-schema__name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; font-weight: 600; color: var(--st-ink); }
.tool-schema__desc { font-size: var(--st-fs-xs); color: var(--st-ink-muted); }
.req-badge { font-size: 10px; padding: 1px 5px; border-radius: 4px; background: color-mix(in srgb, var(--st-ember) 18%, transparent); color: var(--st-danger-text); font-weight: 600; }

/* Live Logs Tab */
.logs-card { display: flex; flex-direction: column; gap: var(--st-s-2); height: calc(100vh - 132px); min-height: 500px; }
.logs-toolbar { display: flex; align-items: center; justify-content: space-between; gap: var(--st-s-2); flex-wrap: wrap; }
.logs-stream {
  flex: 1; overflow-y: auto; border: 1px solid var(--st-line-soft); border-radius: 8px;
  background: var(--st-bg); padding: 6px 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px; line-height: 1.48;
}
.log-row {
  display: grid; grid-template-columns: 74px 40px minmax(0, 1fr); gap: 8px;
  padding: 2px 10px; border-bottom: 1px solid color-mix(in srgb, var(--st-line-soft) 45%, transparent);
}
.log-row:hover { background: var(--st-surface-2); }
.log-row.lvl-WRN { background: color-mix(in srgb, var(--st-warn) 7%, transparent); }
.log-row.lvl-ERR { background: color-mix(in srgb, var(--st-ember) 10%, transparent); }
.log-ts  { color: var(--st-ink-muted); font-variant-numeric: tabular-nums; }
.log-lvl { font-weight: 700; text-align: center; border-radius: 4px; font-size: 10px; line-height: 18px; height: 18px; }
.log-lvl.INF { color: var(--st-accent); }
.log-lvl.DBG { color: var(--st-ink-muted); }
.log-lvl.OUT { color: var(--st-info); }
.log-lvl.WRN { color: var(--st-warn-text); background: color-mix(in srgb, var(--st-warn) 18%, transparent); }
.log-lvl.ERR { color: var(--st-danger-text); background: color-mix(in srgb, var(--st-ember) 18%, transparent); }
.log-msg { white-space: pre-wrap; word-break: break-word; color: var(--st-ink-soft); }

/* Persistent Live Log Footer Ticker */
.log-ticker {
  position: fixed; left: 0; right: 0; bottom: 0; height: 30px; z-index: 40;
  display: flex; align-items: center; gap: 10px; padding: 0 var(--st-s-4);
  background: var(--st-surface); border-top: 1px solid var(--st-line);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
  color: var(--st-ink-muted); cursor: pointer; user-select: none;
}
.log-ticker:hover { background: var(--st-surface-2); color: var(--st-ink); }
.log-ticker__msg { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--st-ink-soft); }
.log-ticker__cue { flex: none; font-size: 11px; color: var(--st-ink-muted); }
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
  <nav class="nav-tabs" role="tablist" aria-label="Monitor views">
    <button class="nav-tab is-active" data-tab="overview" type="button">Overview</button>
    <button class="nav-tab" data-tab="requests" type="button">Requests <span class="nav-cnt" id="tab-req-cnt">0</span></button>
    <button class="nav-tab" data-tab="logs" type="button">Logs <span class="nav-cnt" id="tab-log-cnt">0</span></button>
  </nav>
  <span class="st-header__spacer"></span>
  <span class="st-pill" id="pill" data-state="idle">
    <span class="st-pill__dot"></span>
    <span id="pill-text">Connecting&hellip;</span>
  </span>
</header>

<main class="monitor">
  <div class="tab-panel is-active" id="panel-overview">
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
  </div><!-- /panel-overview -->

  <!-- API Request Transcript Inspector -->
  <div class="tab-panel" id="panel-requests">
    <div class="insp-layout">
      <aside class="st-card insp-side">
        <div class="req-head">
          <span class="card-title">API Transcripts</span>
          <span class="muted small" id="insp-count">0 calls</span>
        </div>
        <input class="st-input" id="insp-search" type="search" placeholder="Search prompts, models, APIs (/)">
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

      <section class="st-card insp-main">
        <div class="insp-head">
          <div class="insp-head__top">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <strong id="insp-title">Select a request</strong>
              <span class="api-tag" id="insp-api" hidden></span>
              <span class="st-badge" id="insp-status" hidden></span>
            </div>
            <span class="muted small" id="insp-time"></span>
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
  </div>

  <!-- Live Server Logs -->
  <div class="tab-panel" id="panel-logs">
    <section class="st-card logs-card">
      <div class="logs-toolbar">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span class="card-title">Server logs</span>
          <div class="insp-filters" id="log-filters">
            <button class="pill-btn is-active" data-lvl="ALL" type="button">All</button>
            <button class="pill-btn" data-lvl="INF" type="button">INFO</button>
            <button class="pill-btn" data-lvl="WRN" type="button">WARN</button>
            <button class="pill-btn" data-lvl="ERR" type="button">ERR</button>
            <button class="pill-btn" data-lvl="DBG" type="button">DBG</button>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
          <input class="st-input" id="log-search" type="search" placeholder="Filter logs…" style="width:200px">
          <button class="pill-btn is-active" id="log-follow" type="button">Auto-scroll</button>
          <button class="pill-btn" id="log-copy" type="button">Copy</button>
          <button class="pill-btn" id="log-clear" type="button">Clear view</button>
        </div>
      </div>
      <div class="logs-stream" id="log-stream">
        <div class="muted small" style="padding:10px">Connecting to server log ring&hellip;</div>
      </div>
    </section>
  </div>
</main>

<div class="log-ticker" id="log-ticker" title="Click to open Server Logs">
  <span class="log-lvl INF" id="ticker-lvl">INF</span>
  <span class="log-ts" id="ticker-ts">--:--:--</span>
  <span class="log-ticker__msg" id="ticker-msg">Waiting for server logs&hellip;</span>
  <span class="log-ticker__cue" id="ticker-cue">Logs &#x2197;</span>
</div>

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
      return (0.38 + 0.48 * (h / 15)).toFixed(2);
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
        return `<tr class="clickable" data-tid="${x.id || -1}" title="Click to inspect full transcript">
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
      for (const tr of $('req-body').querySelectorAll('tr.clickable')) {
        tr.onclick = () => openRequestByTaskId(parseInt(tr.dataset.tid || '-1', 10));
      }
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

// ---------------------------------------------------------------------------
// Top-level Navigation Tabs (Overview | Requests | Logs)
// ---------------------------------------------------------------------------
let activeTab = 'overview';
function switchTab(tab) {
  activeTab = tab;
  for (const b of document.querySelectorAll('.nav-tab')) b.classList.toggle('is-active', b.dataset.tab === tab);
  for (const p of document.querySelectorAll('.tab-panel')) p.classList.toggle('is-active', p.id === 'panel-' + tab);
  if (tab === 'requests') { pollRequests(true); }
  if (tab === 'logs')     { renderLogs(); if (logFollow) { const s = $('log-stream'); s.scrollTop = s.scrollHeight; } }
}
for (const b of document.querySelectorAll('.nav-tab')) b.onclick = () => switchTab(b.dataset.tab);
$('log-ticker').onclick = () => switchTab('logs');

// ---------------------------------------------------------------------------
// API Request Transcript Inspector (/v1/monitor/requests)
// ---------------------------------------------------------------------------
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
        <span style="font-weight:600;color:var(--st-ink)">#${r.id}</span>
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
  // Anthropic top-level system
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

  // Live or completed assistant reply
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
    return `
      <div class="tool-schema">
        <div class="tool-schema__head">
          <span class="tool-schema__name">${esc(name)}</span>
          ${desc ? `<span class="tool-schema__desc">${esc(desc)}</span>` : ''}
        </div>
        ${keys.length ? `
          <div class="table-wrap">
            <table class="st-table">
              <thead><tr><th>Parameter</th><th>Type</th><th>Req</th><th>Description</th></tr></thead>
              <tbody>
                ${keys.map((k) => {
                  const p = props[k] || {};
                  const typ = Array.isArray(p.type) ? p.type.join('|') : (p.type || (p.enum ? 'enum' : 'any'));
                  return `<tr>
                    <td style="font-family:ui-monospace,monospace;color:var(--st-ink)">${esc(k)}</td>
                    <td class="muted">${esc(typ)}</td>
                    <td>${reqSet.has(k) ? '<span class="req-badge">REQ</span>' : ''}</td>
                    <td style="white-space:normal">${esc(p.description || (p.enum ? 'enum: ' + p.enum.join(', ') : ''))}</td>
                  </tr>`;
                }).join('')}
              </tbody>
            </table>
          </div>` : '<div class="muted small" style="padding:10px 12px">No parameters</div>'}
      </div>`;
  }).join('');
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
  stEl.className = 'st-badge ' + (d.status === 'active' ? 'st-badge--generating' : d.status === 'error' ? 'st-badge--error' : d.status === 'cancelled' ? 'st-badge--queued' : '');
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
      const longTxt = (t.text || '').length > 900 && !t.live && !expandedTurns.has(key);
      const shownTxt = longTxt ? t.text.slice(0, 900) + '…' : (t.text || '');
      const roleCls = ['system', 'user', 'assistant', 'tool'].includes(t.role) ? t.role : 'user';
      const thinkHtml = t.think ? `
        <details class="turn__think"${t.live ? ' open' : ''}>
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
      const errHtml = t.error ? `<div class="turn__body" style="color:var(--st-danger-text)">Error: ${esc(t.error)}</div>` : '';
      return `
        <article class="turn turn--${roleCls}">
          <div class="turn__head">
            <span>${esc(t.role)}${t.tool_name ? ' · ' + esc(t.tool_name) : ''}${t.live ? ' · LIVE' : ''}</span>
            <span class="muted">${t.text ? fmt(t.text.length) + ' chars' : ''}</span>
          </div>
          ${thinkHtml}
          ${(shownTxt || t.live) ? `<div class="turn__body${roleCls === 'tool' ? ' mono' : ''}">${esc(shownTxt)}${t.live ? '<span class="caret"></span>' : ''}${longTxt ? `<div><button class="fold-btn" data-fold="${key}" type="button">Show full (${fmt(t.text.length)} chars)</button></div>` : ''}</div>` : ''}
          ${tcHtml}
          ${errHtml}
        </article>`;
    }).join('');
    for (const btn of body.querySelectorAll('.fold-btn')) {
      btn.onclick = () => { expandedTurns.add(btn.dataset.fold); renderDetail(); };
    }
  }
}

async function selectRequest(id) {
  selectedReqId = id;
  renderReqList();
  try {
    const r = await fetch(`/v1/monitor/requests?id=${id}`, { cache: 'no-store' });
    if (r.ok) {
      selectedDetail = await r.json();
      renderDetail();
    }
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
    cntEl.className = 'nav-cnt' + (j.active > 0 ? ' live' : j.errors > 0 ? ' err' : '');
    if (activeTab !== 'requests') return;
    if (selectedReqId == null && reqList.length) {
      selectedReqId = reqList[0].id;
      forceDetail = true;
    }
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

// Vim-like keyboard shortcuts inside Requests inspector
addEventListener('keydown', (e) => {
  if (activeTab !== 'requests') return;
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (tag === 'INPUT' || tag === 'TEXTAREA') {
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }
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

// ---------------------------------------------------------------------------
// Live Server Logs Tab & Persistent Footer Ticker (/v1/monitor/logs)
// ---------------------------------------------------------------------------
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

async function pollLogs() {
  try {
    const r = await fetch(`/v1/monitor/logs?since=${logSince}`, { cache: 'no-store' });
    if (!r.ok) return;
    const j = await r.json();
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
    if (j.err_total > 0)       { lc.textContent = `${j.err_total} err`;  lc.className = 'nav-cnt err'; }
    else if (j.warn_total > 0) { lc.textContent = `${j.warn_total} wrn`; lc.className = 'nav-cnt warn'; }
    else                       { lc.textContent = String(j.total || 0);  lc.className = 'nav-cnt'; }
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

poll();
pollRequests();
pollLogs();
setInterval(poll, 1000);
setInterval(pollRequests, 900);
setInterval(pollLogs, 750);
</script>
</body>
</html>
)HTML";

} // namespace server_monitor
