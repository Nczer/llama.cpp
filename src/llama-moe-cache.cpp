#include "llama-moe-cache.h"
#include "llama-moe-cpu-offload.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;             // [n_layer*n_expert]
    std::vector<int64_t> last_use;        // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> last_miss_clock; // [n_layer*n_expert] layer clock at the last RAM miss/upload, -1 if never missed
    std::vector<int64_t> clock;           // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        last_miss_clock.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        seen_gen = 0;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    float decayed_crf(int il, int32_t key) const {
        return last_use[key] < 0 ? 0.0f : crf[key] * decay(clock[il] - last_use[key]);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                last_miss_clock[make_key(il, e)] = clock[il];
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            last_miss_clock[key] = clock[il];
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size      = 0;
        size_t full_buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t  host_bytes   = 0;
        int32_t n_slots      = 0;
        int32_t full_n_slots = 0;
        // Ashlar 1-DMA contiguous [gate|up|down] blob bank (when host experts are strided views in model.experts.blobs)
        bool                is_blob      = false;
        size_t              blob_bytes   = 0;
        std::vector<size_t> blob_sub_offs;
        ggml_tensor       * blob_bank    = nullptr;
        ggml_backend_t      last_backend = nullptr;
        moe_cache_lru lru;

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    eligible   = false; // group supported in-graph cache at init (re-enable if elastic resize grows from 0 slots)
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<llama_moe_cache_scales> orig_scales;
        struct pin_chunk {
            void * ptr     = nullptr;
            size_t len     = 0;
            size_t end_off = 0; // contiguous offset from experts[0]->data at end of this chunk
            bool   pinned  = false;
        };
        std::vector<pin_chunk> pin_chunks;
        size_t total_blob_bytes = 0;
        size_t pinned_bytes = 0; // bytes registered via cudaHostRegister from experts[0]->data (0 if unpinned)
        bool   fully_pinned = false;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    int64_t max_batch = 32;
    size_t  segment_size = 512ULL * 1024 * 1024;
    bool    no_alloc_flag = false;
    bool    auto_sized_flag = false;
    int64_t current_reserve_mib = 0;
    bool    borrow_active = false;
    int32_t borrow_sync_warm_cap = 0;
    size_t  borrow_sync_warm_remaining = SIZE_MAX;
    std::string profile_load_path;
    std::string profile_save_path;

    struct hot_entry {
        int32_t il;
        int32_t expert;
        float   crf;
    };

    std::vector<std::vector<hot_entry>> borrow_saved_hot;
    std::vector<std::vector<hot_entry>> borrow_trickle_hot;
    std::vector<size_t>                 borrow_trickle_pos;
    std::vector<std::vector<float>>     prompt_heat; // [n_layer][n_expert] accumulated routing frequency during large prefills
    uint64_t                            generation = 0;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;
    std::unique_ptr<llama_moe_cpu_offload> cpu_offload;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // Ashlar auto-pinned host blob ranges & CUDA runtime hooks (unregistered cleanly in ~impl)
    using host_reg_fn           = bool (*)(void *, size_t);
    using host_unreg_fn         = void (*)(void *);
    using spin_sync_fn          = void (*)(ggml_backend_t, int);
    using ashlar_copy_async_fn     = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t, bool);
    using ashlar_copy_commit_fn    = void (*)(ggml_backend_t);
    using ashlar_copy_2d_fn        = void (*)(ggml_backend_t, ggml_tensor *, size_t, size_t, const ggml_tensor *, size_t, size_t, size_t, size_t, bool);
    using ashlar_stream_handoff_fn = void (*)(ggml_backend_t, ggml_backend_t);
    struct pinned_range {
        void        * ptr;
        host_unreg_fn unreg;
    };
    std::vector<pinned_range> ashlar_pinned;
    host_reg_fn   ashlar_reg_fn       = nullptr;
    host_unreg_fn ashlar_unreg_fn     = nullptr;
    bool          ashlar_pin_disabled = false;
    size_t        ashlar_pin_hard_cap = 0; // non-zero when LLAMA_ASHLAR_PIN_MIB explicitly caps total pinned bytes
    const llama_model * model_ref     = nullptr;
    bool          direct_io_disabled  = false;

    int32_t *             ids_pinned              = nullptr;
    size_t                ids_pinned_cap          = 0;
    host_unreg_fn         ids_pinned_unreg        = nullptr;
    spin_sync_fn          cuda_spin_sync          = nullptr;
    ashlar_copy_async_fn     cuda_ashlar_copy_async       = nullptr;
    ashlar_copy_async_fn     cuda_ashlar_stage_copy_async = nullptr;
    ashlar_copy_commit_fn    cuda_ashlar_copy_commit      = nullptr;
    ashlar_copy_2d_fn        cuda_ashlar_copy_2d        = nullptr;
    ashlar_stream_handoff_fn cuda_ashlar_stream_handoff = nullptr;
    bool                     slot_maps_pinned           = false;
    int                   ashlar_spin_us          = 250;
    bool                  ashlar_use_copy_stream  = true;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t max_batch_in, size_t segment_size_in, const std::string & prof_load, const std::string & prof_save, bool auto_sized_in) :
            max_batch(max_batch_in > 0 ? max_batch_in : 32),
            segment_size(segment_size_in >= 64ULL*1024*1024 ? segment_size_in : 512ULL*1024*1024),
            no_alloc_flag(no_alloc),
            auto_sized_flag(auto_sized_in),
            profile_load_path(prof_load),
            profile_save_path(prof_save),
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // Detect Ashlar strided [gate|up|down] blob layout per group for 1-DMA uploads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.ref.size() < 2 || g.layers.empty()) {
                continue;
            }
            const size_t stride = g.ref[0]->nb[2];
            const size_t tight0 = (size_t) g.ref[0]->ne[1] * g.ref[0]->nb[1];
            if (stride <= tight0 || g.ref[0]->data == nullptr) {
                continue;
            }
            bool ok = true;
            std::vector<size_t> sub_offs(g.ref.size(), 0);
            const uint8_t * base0 = (const uint8_t *) g.ref[0]->data;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                const size_t ts = ggml_type_size(t->type);
                const size_t tight = (size_t) t->ne[1] * t->nb[1];
                if (t->data == nullptr || t->nb[2] != stride || (ts > 0 && stride % ts != 0)) {
                    ok = false;
                    break;
                }
                const ptrdiff_t diff = (const uint8_t *) t->data - base0;
                if (diff < 0 || (size_t) diff + tight > stride) {
                    ok = false;
                    break;
                }
                sub_offs[ip] = (size_t) diff;
            }
            if (ok) {
                for (int32_t il : g.layers) {
                    auto exps = llama_moe_cache_layer_experts(model.layers[il]);
                    if (exps.size() != g.ref.size() || exps[0]->data == nullptr) {
                        ok = false;
                        break;
                    }
                    const uint8_t * lbase = (const uint8_t *) exps[0]->data;
                    for (size_t ip = 0; ip < exps.size(); ++ip) {
                        if (exps[ip]->data == nullptr || exps[ip]->nb[2] != stride ||
                            (const uint8_t *) exps[ip]->data - lbase != (ptrdiff_t) sub_offs[ip]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        break;
                    }
                }
            }
            if (ok) {
                g.is_blob       = true;
                g.blob_bytes    = stride;
                g.blob_sub_offs = std::move(sub_offs);
                LLAMA_LOG_INFO("llama_moe_cache: group %zu using Ashlar 1-DMA blob banks (blob_bytes = %zu, %zu projections)\n",
                    ig, g.blob_bytes, g.ref.size());
            }
        }

        // Compute true per-group and per-device host expert bytes (avoiding N-way overcount on strided Ashlar views)
        for (group & g : groups) {
            const size_t n_exp = (size_t) g.ref[0]->ne[2];
            size_t per_layer = 0;
            if (g.is_blob) {
                per_layer = g.blob_bytes * n_exp;
            }
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (!g.is_blob) {
                    per_layer += (size_t) g.ref[ip]->ne[1] * g.ref[ip]->nb[1] * n_exp;
                }
                per_layer += (size_t) (g.scale_rows[ip][0] + g.scale_rows[ip][1]) * n_exp * sizeof(float);
            }
            g.host_bytes = per_layer * g.layers.size();
            devices[g.id].host_bytes += g.host_bytes;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            if (g.is_blob) {
                res += GGML_PAD(g.blob_bytes*(n_slots + n_zero + 1), alignment);
            }
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (!g.is_blob) {
                    res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                }
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const bool in_graph = n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.full_n_slots = g.n_slots;
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + (g.is_blob ? 1 : 0);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            if (g.is_blob) {
                g.blob_bank = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (g.n_slots + n_zero + 1) * (int64_t) g.blob_bytes);
                ggml_format_name(g.blob_bank, "moe_cache.%zu.ashlar_blob", ig);
            }
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = nullptr;
                if (g.is_blob) {
                    bank = ggml_view_3d(ctx, g.blob_bank, (int64_t) t->nb[1], t->ne[1], g.n_slots + n_zero + 1, t->nb[1], g.blob_bytes, g.blob_sub_offs[ip]);
                    bank->type  = t->type;
                    bank->ne[0] = t->ne[0];
                    bank->nb[0] = t->nb[0];
                    bank->nb[1] = t->nb[1];
                    bank->nb[2] = g.blob_bytes;
                    bank->nb[3] = g.blob_bytes * bank->ne[2];
                } else {
                    bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                }
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.orig_scales = scales;
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
            d.full_buf_size = d.buf_size;
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }

            // Pin Ashlar blobs BEFORE supports_in_graph() so cudaPointerGetAttributes and fully_pinned
            // succeed for in-graph CUDA Graph lookup/fill and mapped-host CPU miss offload.
            pin_ashlar_blobs();
            init_ashlar_runtime();
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (!in_graph || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            g.dev.eligible = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // In-graph mapped-host CPU miss offload: computes single-hit cold MoE misses on CPU
        // concurrently with GPU shared/cached experts inside the single CUDA Graph.
        // Controlled via LLAMA_MOE_CPU_OFFLOAD (default 1), LLAMA_MOE_CPU_THREADS (default 8),
        // LLAMA_MOE_CPU_MAX_HITS (default 1), LLAMA_MOE_CPU_MAX_EXP (default 6).
        const char * env_cpu_offload = getenv("LLAMA_MOE_CPU_OFFLOAD");
        const bool want_cpu_offload = !no_alloc && (env_cpu_offload == nullptr || atoi(env_cpu_offload) != 0);
        if (want_cpu_offload) {
            ggml_backend_buffer_type_t uva_buft = nullptr;
            for (const group & g : groups) {
                if (!g.dev.ok) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[g.id].backend);
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                using uva_buft_fn = ggml_backend_buffer_type_t (*)();
                uva_buft_fn get_uva = reg
                    ? (uva_buft_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_uva_host_buffer_type")
                    : nullptr;
                if (get_uva != nullptr) {
                    uva_buft = get_uva();
                    break;
                }
            }
            if (uva_buft != nullptr) {
                std::vector<llama_moe_cpu_layer_desc> descs(model.layers.size());
                int32_t max_embd = 0;
                int32_t max_ff   = 0;
                for (size_t il = 0; il < model.layers.size(); ++il) {
                    const int32_t ig = layers[il].ig;
                    if (ig < 0 || !groups[ig].dev.ok) {
                        continue;
                    }
                    const auto & ml = model.layers[il];
                    auto & d = descs[il];
                    if (ml.ffn_down_exps == nullptr || ml.ffn_down_exps->data == nullptr) {
                        continue;
                    }
                    if (ml.ffn_gate_up_exps != nullptr && ml.ffn_gate_up_exps->data != nullptr && (ml.ffn_gate_up_exps->ne[1] % 2 == 0)) {
                        const int32_t n_embd = (int32_t) ml.ffn_gate_up_exps->ne[0];
                        const int32_t n_ff   = (int32_t) (ml.ffn_gate_up_exps->ne[1] / 2);
                        if (ml.ffn_down_exps->ne[0] == n_ff && ml.ffn_down_exps->ne[1] == n_embd) {
                            d.gate_data = (const uint8_t *) ml.ffn_gate_up_exps->data;
                            d.gate_nb1  = ml.ffn_gate_up_exps->nb[1];
                            d.gate_nb2  = ml.ffn_gate_up_exps->nb[2];
                            d.gate_type = ml.ffn_gate_up_exps->type;
                            d.up_data   = d.gate_data + (size_t) n_ff * d.gate_nb1;
                            d.up_nb1    = d.gate_nb1;
                            d.up_nb2    = d.gate_nb2;
                            d.up_type   = d.gate_type;
                            d.down_data = (const uint8_t *) ml.ffn_down_exps->data;
                            d.down_nb1  = ml.ffn_down_exps->nb[1];
                            d.down_nb2  = ml.ffn_down_exps->nb[2];
                            d.down_type = ml.ffn_down_exps->type;
                            d.n_embd    = n_embd;
                            d.n_ff      = n_ff;
                            d.n_expert  = (int32_t) ml.ffn_down_exps->ne[2];
                            max_embd = std::max(max_embd, n_embd);
                            max_ff   = std::max(max_ff, n_ff);
                        }
                    } else if (ml.ffn_gate_exps != nullptr && ml.ffn_gate_exps->data != nullptr &&
                               ml.ffn_up_exps   != nullptr && ml.ffn_up_exps->data   != nullptr) {
                        const int32_t n_embd = (int32_t) ml.ffn_gate_exps->ne[0];
                        const int32_t n_ff   = (int32_t) ml.ffn_gate_exps->ne[1];
                        if (ml.ffn_up_exps->ne[0] == n_embd && ml.ffn_up_exps->ne[1] == n_ff &&
                            ml.ffn_down_exps->ne[0] == n_ff && ml.ffn_down_exps->ne[1] == n_embd) {
                            d.gate_data = (const uint8_t *) ml.ffn_gate_exps->data;
                            d.gate_nb1  = ml.ffn_gate_exps->nb[1];
                            d.gate_nb2  = ml.ffn_gate_exps->nb[2];
                            d.gate_type = ml.ffn_gate_exps->type;
                            d.up_data   = (const uint8_t *) ml.ffn_up_exps->data;
                            d.up_nb1    = ml.ffn_up_exps->nb[1];
                            d.up_nb2    = ml.ffn_up_exps->nb[2];
                            d.up_type   = ml.ffn_up_exps->type;
                            d.down_data = (const uint8_t *) ml.ffn_down_exps->data;
                            d.down_nb1  = ml.ffn_down_exps->nb[1];
                            d.down_nb2  = ml.ffn_down_exps->nb[2];
                            d.down_type = ml.ffn_down_exps->type;
                            d.n_embd    = n_embd;
                            d.n_ff      = n_ff;
                            d.n_expert  = (int32_t) ml.ffn_down_exps->ne[2];
                            max_embd = std::max(max_embd, n_embd);
                            max_ff   = std::max(max_ff, n_ff);
                        }
                    }
                }
                if (max_embd > 0 && max_ff > 0) {
                    const int32_t hw_t = std::max(1, (int32_t) std::thread::hardware_concurrency());
                    int32_t n_th     = std::clamp(hw_t / 3, 4, 12);
                    int32_t max_hits = 1;
                    int32_t max_exp  = 4;
                    if (const char * e = getenv("LLAMA_MOE_CPU_THREADS");  e != nullptr && *e != '\0') { n_th     = atoi(e); }
                    if (const char * e = getenv("LLAMA_MOE_CPU_MAX_HITS"); e != nullptr && *e != '\0') { max_hits = atoi(e); }
                    if (const char * e = getenv("LLAMA_MOE_CPU_MAX_EXP");  e != nullptr && *e != '\0') { max_exp  = atoi(e); }
                    auto off = std::make_unique<llama_moe_cpu_offload>(uva_buft, std::move(descs), max_embd, max_ff, n_th, max_hits, max_exp);
                    if (off->ok()) {
                        cpu_offload = std::move(off);
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        if (!no_alloc && !profile_load_path.empty()) {
            load_profile(profile_load_path);
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0 || g.is_blob) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped          = 0;
            size_t unpinned_mapped = 0;
            for (const layer & l : layers) {
                if (l.ig >= 0 && groups[l.ig].is_blob && !l.experts.empty() && l.experts[0]->data != nullptr && l.total_blob_bytes > 0) {
                    // Count each Ashlar strided blob layer once (not 3x across gate/up/down) and subtract pinned RAM bytes.
                    const uint8_t * data = (const uint8_t *) l.experts[0]->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + l.total_blob_bytes <= (const uint8_t *) m.addr + m.size) {
                            mapped          += l.total_blob_bytes;
                            unpinned_mapped += l.total_blob_bytes > l.pinned_bytes ? (l.total_blob_bytes - l.pinned_bytes) : 0;
                            break;
                        }
                    }
                    continue;
                }
                for (const ggml_tensor * t : l.experts) {
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            if (!pins.has(t)) {
                                unpinned_mapped += ggml_nbytes(t);
                            }
                            break;
                        }
                    }
                }
            }
            model_ref = &model;
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && unpinned_mapped > 0 && (double) unpinned_mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                    direct_io_disabled = !direct_io;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of mmap'd host experts (%.2f GiB unpinned), %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, unpinned_mapped/1024.0/1024.0/1024.0, mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    static size_t query_mem_available_bytes() {
#ifdef __linux__
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kb = 0;
        std::string unit;
        while (f >> key >> kb >> unit) {
            if (key == "MemAvailable:") {
                return kb * 1024ull;
            }
        }
#endif
        return 0;
    }

    void pin_ashlar_blobs() {
        size_t n_blob_layers = 0;
        size_t total_blob_bytes = 0;
        for (const group & g : groups) {
            if (!g.is_blob || g.n_slots <= 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (!layers[il].experts.empty() && layers[il].experts[0]->data != nullptr) {
                    n_blob_layers++;
                    total_blob_bytes += (size_t) layers[il].experts[0]->ne[2] * g.blob_bytes;
                }
            }
        }
        if (n_blob_layers == 0) {
            return;
        }

        // Prevent Linux transparent hugepage compaction stalls on mmap'd Ashlar blob ranges
#ifdef __linux__
        const size_t page_sz = (size_t) sysconf(_SC_PAGESIZE);
        for (const group & g : groups) {
            if (!g.is_blob || g.n_slots <= 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (layers[il].experts.empty() || layers[il].experts[0]->data == nullptr) {
                    continue;
                }
                void * base = layers[il].experts[0]->data;
                const size_t len = (size_t) layers[il].experts[0]->ne[2] * g.blob_bytes;
                if (((uintptr_t) base % page_sz) == 0 && len >= page_sz) {
                    (void) madvise(base, len, MADV_NOHUGEPAGE);
                }
            }
        }
#else
        const size_t page_sz = 4096;
#endif

        // Resolve backend host registration hooks (ggml-cuda cudaHostRegister) without CUDA headers
#ifdef __linux__
        // Ensure ggml-cuda's host registration gate is enabled unless explicitly disabled by user
        setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
#endif
        host_reg_fn   reg_fn   = nullptr;
        host_unreg_fn unreg_fn = nullptr;
        for (const device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (!reg) {
                continue;
            }
            reg_fn   = (host_reg_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
            unreg_fn = (host_unreg_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
            if (reg_fn && unreg_fn) {
                break;
            }
        }
        if (!reg_fn || !unreg_fn) {
            return;
        }
        ashlar_reg_fn   = reg_fn;
        ashlar_unreg_fn = unreg_fn;

        size_t pin_budget = 0;
        if (const char * env = getenv("LLAMA_ASHLAR_PIN_MIB"); env != nullptr && *env != '\0') {
            const long long mib = std::atoll(env);
            if (mib <= 0) {
                ashlar_pin_disabled = true;
                LLAMA_LOG_INFO("llama_moe_cache: Ashlar auto-pin disabled via LLAMA_ASHLAR_PIN_MIB=%lld\n", mib);
                return;
            }
            pin_budget = (size_t) mib * 1024ull * 1024ull;
            ashlar_pin_hard_cap = pin_budget;
        } else {
            const size_t avail   = query_mem_available_bytes();
            const size_t reserve = 6ull << 30; // keep 6 GiB headroom for OS, KV checkpoints & PLE page cache
            pin_budget = avail > reserve ? (avail - reserve) : 0;
        }

        // Partition each blob layer into up to 8 page-aligned chunks so pinned RAM can shrink/grow dynamically
        // as KV cache / checkpoints / OS memory pressure changes (without re-pinning whole layers).
        constexpr size_t k_chunks_per_layer = 8;
        for (const group & g : groups) {
            if (!g.is_blob || g.n_slots <= 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (layers[il].experts.empty() || layers[il].experts[0]->data == nullptr) {
                    continue;
                }
                uint8_t * base = (uint8_t *) layers[il].experts[0]->data;
                if (((uintptr_t) base % page_sz) != 0) {
                    LLAMA_LOG_WARN("llama_moe_cache: Ashlar layer %d base %p is not page-aligned (repack with --align 4096); skipping host pin\n", il, (void *) base);
                    continue;
                }
                const int64_t n_exp = layers[il].experts[0]->ne[2];
                const size_t total_len = (size_t) n_exp * g.blob_bytes;
                layers[il].total_blob_bytes = total_len;
                layers[il].pin_chunks.clear();

                const size_t n_ch = std::min<size_t>(k_chunks_per_layer, std::max<size_t>(1, total_len / std::max<size_t>(page_sz, 16ULL << 20)));
                // Align every chunk boundary to BOTH page_sz AND whole experts (g.blob_bytes) so no
                // single expert ever straddles two distinct cudaHostRegister allocations.
                size_t ga = g.blob_bytes, gb = page_sz;
                while (gb != 0) { const size_t t = ga % gb; ga = gb; gb = t; }
                const size_t exp_align = std::max<size_t>(1, page_sz / std::max<size_t>(1, ga));
                size_t off = 0;
                for (size_t c = 0; c < n_ch && off < total_len; ++c) {
                    size_t end_off = total_len;
                    if (c + 1 < n_ch) {
                        size_t e_end = ((c + 1) * (size_t) n_exp) / n_ch;
                        e_end = (e_end / exp_align) * exp_align;
                        end_off = e_end * g.blob_bytes;
                    }
                    if (end_off <= off || end_off > total_len) {
                        continue;
                    }
                    layers[il].pin_chunks.push_back({ base + off, end_off - off, end_off, false });
                    off = end_off;
                }
                if (off < total_len) {
                    layers[il].pin_chunks.push_back({ base + off, total_len - off, total_len, false });
                }
            }
        }

        if (pin_budget == 0) {
            LLAMA_LOG_INFO("llama_moe_cache: Ashlar auto-pin skipped (insufficient MemAvailable headroom)\n");
            return;
        }

        // Pin chunks round-robin from chunk 0 upward across all layers so partial RAM covers every layer evenly
        size_t pinned_bytes  = 0;
        size_t pinned_chunks = 0;
        bool hit_limit = false;

        for (size_t c = 0; c < k_chunks_per_layer && !hit_limit; ++c) {
            for (const group & g : groups) {
                if (!g.is_blob || g.n_slots <= 0 || hit_limit) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    auto & l = layers[il];
                    if (c >= l.pin_chunks.size()) {
                        continue;
                    }
                    auto & ch = l.pin_chunks[c];
                    if (pinned_bytes + ch.len > pin_budget) {
                        hit_limit = true;
                        break;
                    }
                    if (!reg_fn(ch.ptr, ch.len)) {
                        LLAMA_LOG_WARN("llama_moe_cache: Ashlar host pin stopped at layer %d chunk %zu (%.2f GiB pinned; check RLIMIT_MEMLOCK or set LLAMA_ASHLAR_PIN_MIB)\n",
                            il, c, pinned_bytes / 1073741824.0);
                        hit_limit = true;
                        break;
                    }
                    ch.pinned      = true;
                    l.pinned_bytes = ch.end_off;
                    l.fully_pinned = (l.pinned_bytes >= l.total_blob_bytes);
                    pinned_bytes  += ch.len;
                    pinned_chunks++;
                }
            }
        }

        if (pinned_chunks > 0) {
            size_t pinned_layers = 0;
            int64_t min_k = -1;
            int64_t total_exp_ref = 0;
            for (const group & g : groups) {
                if (!g.is_blob || g.n_slots <= 0) continue;
                for (int32_t il : g.layers) {
                    if (layers[il].pinned_bytes > 0) {
                        pinned_layers++;
                        const int64_t k = (int64_t) (layers[il].pinned_bytes / g.blob_bytes);
                        total_exp_ref = layers[il].experts[0]->ne[2];
                        min_k = (min_k < 0) ? k : std::min(min_k, k);
                    }
                }
            }
            LLAMA_LOG_INFO("llama_moe_cache: Ashlar auto-pinned %.2f / %.2f GiB (%zu/%zu layers, %zu chunks, %lld/%lld hot experts/layer) for zero-copy 1-DMA\n",
                pinned_bytes / 1073741824.0, total_blob_bytes / 1073741824.0,
                pinned_layers, n_blob_layers, pinned_chunks, (long long) min_k, (long long) total_exp_ref);
        }
    }

    int64_t rebalance_host_pins(int64_t min_free_mib) {
        if (ashlar_pin_disabled || !ashlar_reg_fn || !ashlar_unreg_fn) {
            return 0;
        }
        const size_t avail = query_mem_available_bytes();
        if (avail == 0) {
            return 0;
        }
        const size_t target_free = (size_t) (min_free_mib > 0 ? min_free_mib : 6144LL) * 1024ULL * 1024ULL;

        size_t max_chunks = 0;
        size_t cur_pinned = 0;
        size_t tot_blobs  = 0;
        for (const auto & l : layers) {
            max_chunks = std::max(max_chunks, l.pin_chunks.size());
            cur_pinned += l.pinned_bytes;
            tot_blobs  += l.total_blob_bytes;
        }
        if (max_chunks == 0 || tot_blobs == 0) {
            return 0;
        }

        // 1. SHRINK: if MemAvailable dipped below target_free (e.g. KV / prompt_cache / checkpoints grew),
        //    unregister tail chunks round-robin across layers and return pages to OS via MADV_DONTNEED.
        if (avail < target_free && cur_pinned > 0) {
            const size_t need = (target_free + (512ULL << 20)) - avail; // 512 MiB hysteresis
            for (const device & d : devices) {
                if (d.backend) {
                    ggml_backend_synchronize(d.backend);
                }
            }
            size_t released = 0;
            size_t n_unpinned = 0;
            for (size_t c = max_chunks; c-- > 0 && released < need; ) {
                for (auto & l : layers) {
                    if (released >= need) break;
                    if (c >= l.pin_chunks.size() || !l.pin_chunks[c].pinned) continue;
                    // Only unpin topmost pinned chunk to keep [0, pinned_bytes) contiguous
                    if (c + 1 < l.pin_chunks.size() && l.pin_chunks[c + 1].pinned) continue;
                    auto & ch = l.pin_chunks[c];
                    ashlar_unreg_fn(ch.ptr);
#ifdef __linux__
                    (void) madvise(ch.ptr, ch.len, MADV_DONTNEED);
#endif
                    ch.pinned      = false;
                    l.pinned_bytes = (c > 0) ? l.pin_chunks[c - 1].end_off : 0;
                    l.fully_pinned = false;
                    released      += ch.len;
                    cur_pinned     = cur_pinned >= ch.len ? (cur_pinned - ch.len) : 0;
                    n_unpinned++;
                }
            }
            if (released > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: dynamically unpinned %.1f MiB (%zu chunks) for KV/OS RAM headroom (MemAvailable=%.1f MiB -> pinned %.2f/%.2f GiB)\n",
                    released / (1024.0 * 1024.0), n_unpinned, avail / (1024.0 * 1024.0),
                    cur_pinned / 1073741824.0, tot_blobs / 1073741824.0);
                // Lazily enable pipelined O_DIRECT if unpinned overflow now exceeds available page-cache RAM
                const size_t unpinned_now = tot_blobs > cur_pinned ? (tot_blobs - cur_pinned) : 0;
                const size_t avail_now    = query_mem_available_bytes();
                if (!reader && !direct_io_disabled && model_ref != nullptr && !no_alloc_flag &&
                    avail_now > 0 && (double) unpinned_now > 1.2 * (double) avail_now) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(*model_ref, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    } else {
                        LLAMA_LOG_INFO("llama_moe_cache: enabled pipelined direct I/O after dynamic host-pin shrink (%.2f GiB unpinned vs %.2f GiB available)\n",
                            unpinned_now / 1073741824.0, avail_now / 1073741824.0);
                    }
                }
            }
            return -(int64_t) released;
        }

        // 2. GROW: if plenty of RAM freed up (target_free + 2 GiB hysteresis), re-pin tail chunks round-robin.
        const size_t grow_thold = target_free + (size_t(2048) << 20);
        const size_t cap = ashlar_pin_hard_cap > 0 ? std::min(tot_blobs, ashlar_pin_hard_cap) : tot_blobs;
        if (avail > grow_thold && cur_pinned < cap) {
            size_t budget = std::min<size_t>(cap - cur_pinned, avail - (target_free + (size_t(1024) << 20)));
            size_t added = 0;
            size_t n_repinned = 0;
            bool failed = false;
            for (size_t c = 0; c < max_chunks && added < budget && !failed; ++c) {
                for (auto & l : layers) {
                    if (added >= budget) break;
                    if (c >= l.pin_chunks.size() || l.pin_chunks[c].pinned) continue;
                    // Only re-pin immediately after the current contiguous pinned prefix
                    if (c > 0 && !l.pin_chunks[c - 1].pinned) continue;
                    auto & ch = l.pin_chunks[c];
                    if (added + ch.len > budget) continue;
                    if (!ashlar_reg_fn(ch.ptr, ch.len)) {
                        failed = true;
                        break;
                    }
                    ch.pinned      = true;
                    l.pinned_bytes = ch.end_off;
                    l.fully_pinned = (l.pinned_bytes >= l.total_blob_bytes);
                    added         += ch.len;
                    cur_pinned    += ch.len;
                    n_repinned++;
                }
            }
            if (added > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: dynamically re-pinned %.1f MiB (%zu chunks) as RAM freed up (pinned %.2f/%.2f GiB)\n",
                    added / (1024.0 * 1024.0), n_repinned,
                    cur_pinned / 1073741824.0, tot_blobs / 1073741824.0);
            }
            return (int64_t) added;
        }

        return 0;
    }

    void init_ashlar_runtime() {
        if (const char * env = getenv("LLAMA_ASHLAR_SPIN_US"); env != nullptr && *env != '\0') {
            ashlar_spin_us = std::max(0, std::atoi(env));
        }
        if (const char * env = getenv("LLAMA_ASHLAR_COPY_STREAM"); env != nullptr && *env != '\0') {
            ashlar_use_copy_stream = (std::atoi(env) != 0);
        }

#ifdef __linux__
        setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
#endif
        host_reg_fn   reg_fn   = nullptr;
        host_unreg_fn unreg_fn = nullptr;
        for (const device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (!reg) {
                continue;
            }
            if (!cuda_spin_sync) {
                cuda_spin_sync = (spin_sync_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_spin_sync");
            }
            if (!cuda_ashlar_copy_async) {
                cuda_ashlar_copy_async = (ashlar_copy_async_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_copy_async");
            }
            if (!cuda_ashlar_stage_copy_async) {
                cuda_ashlar_stage_copy_async = (ashlar_copy_async_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_stage_copy_async");
            }
            if (!cuda_ashlar_copy_commit) {
                cuda_ashlar_copy_commit = (ashlar_copy_commit_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_copy_commit");
            }
            if (!cuda_ashlar_copy_2d) {
                cuda_ashlar_copy_2d = (ashlar_copy_2d_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_copy_2d_async");
            }
            if (!cuda_ashlar_stream_handoff) {
                cuda_ashlar_stream_handoff = (ashlar_stream_handoff_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_stream_handoff");
            }
            if (!reg_fn || !unreg_fn) {
                reg_fn   = (host_reg_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
                unreg_fn = (host_unreg_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
            }
        }

        // Allocate a 4 KiB page-aligned pinned host buffer for router IDs D2H (eliminates CUDA staging bounce)
        if (reg_fn && unreg_fn) {
            const size_t ids_bytes = 4096;
            void * ptr = nullptr;
#ifdef __linux__
            if (posix_memalign(&ptr, 4096, ids_bytes) != 0) {
                ptr = nullptr;
            }
#else
            ptr = std::aligned_alloc(4096, ids_bytes);
#endif
            if (ptr != nullptr) {
                if (reg_fn(ptr, ids_bytes)) {
                    ids_pinned       = (int32_t *) ptr;
                    ids_pinned_cap   = ids_bytes / sizeof(int32_t);
                    ids_pinned_unreg = unreg_fn;
                } else {
                    std::free(ptr);
                }
            }
        }

        // Pin the small host slot_map buffer (~80 KiB total) so per-layer slot_map H2D is zero-staging async
        if (reg_fn && unreg_fn && buf_host != nullptr && !no_alloc_flag) {
            void * host_base = ggml_backend_buffer_get_base(buf_host.get());
            const size_t host_sz = ggml_backend_buffer_get_size(buf_host.get());
            if (host_base != nullptr && host_sz > 0 && reg_fn(host_base, host_sz)) {
                ashlar_pinned.push_back({ host_base, unreg_fn });
                slot_maps_pinned = true;
            }
        }

        if (cuda_spin_sync || cuda_ashlar_copy_async || ids_pinned || slot_maps_pinned) {
            LLAMA_LOG_INFO("llama_moe_cache: Ashlar runtime active (copy_stream=%s, spin_us=%d, pinned_ids=%s, pinned_maps=%s, stream_handoff=%s, copy_2d=%s)\n",
                (ashlar_use_copy_stream && cuda_ashlar_copy_async && cuda_ashlar_copy_commit) ? "on" : "off",
                cuda_spin_sync ? ashlar_spin_us : 0,
                ids_pinned ? "on" : "off",
                slot_maps_pinned ? "on" : "off",
                cuda_ashlar_stream_handoff ? "on" : "off",
                cuda_ashlar_copy_2d ? "on" : "off");
        }
    }

    ~impl() {
        for (group & g : groups) {
            download(g);
        }
        if (!no_alloc_flag && !profile_save_path.empty()) {
            save_profile(profile_save_path);
        }
        log_stats();
        if (ids_pinned != nullptr) {
            if (ids_pinned_unreg != nullptr) {
                ids_pinned_unreg(ids_pinned);
            }
            std::free(ids_pinned);
            ids_pinned = nullptr;
        }
        for (auto & l : layers) {
            if (ashlar_unreg_fn) {
                for (auto & ch : l.pin_chunks) {
                    if (ch.pinned && ch.ptr) {
                        ashlar_unreg_fn(ch.ptr);
                        ch.pinned = false;
                    }
                }
            }
            l.pin_chunks.clear();
            l.pinned_bytes = 0;
        }
        for (const auto & pr : ashlar_pinned) {
            pr.unreg(pr.ptr);
        }
        ashlar_pinned.clear();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool use_cpu_miss = false) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        const int64_t n_planes = use_cpu_miss ? 5 : 4;
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), n_planes, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (use_cpu_miss && cpu_offload) ? cpu_offload->max_hits() : 0;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = (use_cpu_miss && cpu_offload) ? cpu_offload->max_exp()  : 0;
        return res;
    }

    ggml_tensor * build_cpu_kick(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * assign, int32_t il, int32_t n_used) const {
        ggml_tensor * args[] = { assign, cur };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, nullptr, 1, const_cast<char *>("ggml_internal_cache_cpu_kick"));
        const int64_t addr = (intptr_t) cpu_offload->doorbell();
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 0], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = n_used;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = cpu_offload->max_embd();
        return res;
    }

    ggml_tensor * build_cpu_collect(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * cpu_kick) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, &cpu_kick, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_cpu_collect"));
        const int64_t addr = (intptr_t) cpu_offload->doorbell();
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 0], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = cpu_offload->max_embd();
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // Ashlar 1-DMA variant: copies one contiguous [gate|up|down] expert blob per miss from pinned mmap host memory
    // into a 2D [blob_bytes, n_slots_total] view of g.blob_bank (dim = 1 -> row_size = blob_bytes).
    ggml_tensor * build_fill_blob(ggml_context * ctx, const group & g, const ggml_tensor * w0, ggml_tensor * assign) const {
        const int64_t n_total = g.blob_bank->ne[0] / (int64_t) g.blob_bytes;
        ggml_tensor * bank_2d = ggml_view_2d(ctx, g.blob_bank, (int64_t) g.blob_bytes, n_total, g.blob_bytes, 0);
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &bank_2d, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w0->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1; // dim 1 = expert slot index, nb[1] = blob_bytes
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += g.is_blob ? 2 : layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            if (g.is_blob) {
                // Ashlar mmap blob files are registered in-place via cudaHostRegisterPortable;
                // require full pinning so every expert index is device-accessible without page faults.
                if (!layers[il].fully_pinned || layers[il].experts.empty() || layers[il].experts[0] == nullptr ||
                        g.blob_bank == nullptr || (g.blob_bytes % 16) != 0 ||
                        !ggml_backend_supports_op(backend, build_fill_blob(ctx.get(), g, layers[il].experts[0], assign))) {
                    return false;
                }
            } else {
                for (ggml_tensor * w : layers[il].experts) {
                    if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                            !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        if (g.is_blob) {
            expert_bytes = g.blob_bytes;
        } else {
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        if (grp.is_blob) {
            for (int32_t il : grp.layers) {
                if (!layers[il].fully_pinned) {
                    return false;
                }
            }
        }
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        group & g = groups[layers[b.il].ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend)) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }
        sync_group_backend(g, backend);

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        ggml_tensor * bank = g.banks[b.ip];
        const bool strided = bank->nb[2] != dst->nb[2];
        const bool use_2d  = strided && cuda_ashlar_copy_2d != nullptr;
        int64_t n = 1;
        if (!strided || use_2d) {
            while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
                n++;
            }
        }

        if (use_2d) {
            const size_t width = (size_t) bank->ne[1] * bank->nb[1];
            cuda_ashlar_copy_2d(
                backend,
                dst, (size_t) e * dst->nb[2], dst->nb[2],
                bank, (size_t) slots[e] * bank->nb[2], bank->nb[2],
                width,
                (size_t) n,
                true);
            stats_copy.hits  += n;
            stats_copy.bytes += width * (size_t) n;
            return n;
        }

        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], strided ? dst->nb[2] : bank->nb[2], (size_t) slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],                          (size_t) e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    void sync_group_backend(group & g, ggml_backend_t backend) const {
        if (g.last_backend != nullptr && g.last_backend != backend) {
            if (cuda_ashlar_stream_handoff != nullptr) {
                cuda_ashlar_stream_handoff(g.last_backend, backend);
            } else {
                ggml_backend_synchronize(g.last_backend);
            }
        }
        g.last_backend = backend;
    }

    // Issue an Ashlar host->device blob copy while never straddling any cudaHostRegister chunk boundary
    // (CUDA returns cudaErrorInvalidValue when one cudaMemcpyAsync spans two distinct registrations
    // or crosses between registered and unregistered pages).
    void copy_blob_host_to_dev(
            ggml_backend_t backend, ggml_tensor * bank,
            const layer & l, const uint8_t * host_base,
            size_t src_off, size_t dst_off, size_t total_sz,
            bool use_copy_stream, bool & did_copy_stream,
            std::vector<moe_cache_reader::range> * dio_uploads = nullptr) const {
        auto emit = [&](size_t s_off, size_t d_off, size_t sz, bool is_pinned) {
            if (sz == 0) {
                return;
            }
            if (!is_pinned && dio_uploads != nullptr && reader != nullptr) {
                dio_uploads->push_back({ bank, d_off, host_base + s_off, sz });
                return;
            }
            if (use_copy_stream) {
                if (!is_pinned && cuda_ashlar_stage_copy_async != nullptr) {
                    cuda_ashlar_stage_copy_async(backend, bank, host_base + s_off, d_off, sz, !did_copy_stream);
                } else {
                    cuda_ashlar_copy_async(backend, bank, host_base + s_off, d_off, sz, !did_copy_stream);
                }
                did_copy_stream = true;
            } else {
                ggml_backend_tensor_set_async(backend, bank, host_base + s_off, d_off, sz);
            }
        };
        if (l.pinned_bytes == 0 || l.pin_chunks.empty()) {
            emit(src_off, dst_off, total_sz, false);
            return;
        }
        size_t cur_s = src_off;
        size_t cur_d = dst_off;
        size_t rem   = total_sz;
        while (rem > 0) {
            size_t step = rem;
            bool   seg_pinned = false;
            for (const auto & ch : l.pin_chunks) {
                if (!ch.pinned) {
                    break;
                }
                if (ch.end_off > cur_s) {
                    seg_pinned = true;
                    if (ch.end_off < cur_s + step) {
                        step = ch.end_off - cur_s;
                    }
                    break;
                }
            }
            emit(cur_s, cur_d, step, seg_pinned);
            cur_s += step;
            cur_d += step;
            rem   -= step;
        }
    }

    size_t get_pin_boundaries(const ggml_tensor * w, size_t * out_bounds, size_t max_bounds) const {
        if (!out_bounds || max_bounds == 0) {
            return 0;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const layer & l = layers[it->second.il];
        if (l.pinned_bytes == 0 || l.pin_chunks.empty() || l.experts.empty() || l.experts[0]->data == nullptr || w->data == nullptr) {
            return 0;
        }
        const uint8_t * base = (const uint8_t *) l.experts[0]->data;
        const uint8_t * cur  = (const uint8_t *) w->data;
        if (cur < base) {
            return 0;
        }
        const size_t sub_off = (size_t) (cur - base);
        size_t n = 0;
        for (const auto & ch : l.pin_chunks) {
            if (!ch.pinned) {
                break;
            }
            if (ch.end_off > sub_off && n < max_bounds) {
                out_bounds[n++] = ch.end_off - sub_off;
            }
        }
        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_get_device(devices[g.id].backend));
        sync_group_backend(g, backend);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        const size_t n_ids = ggml_nelements(sel);
        if (ids_pinned != nullptr && n_ids <= ids_pinned_cap) {
            ggml_backend_tensor_get_async(backend, sel, ids_pinned, 0, ggml_nbytes(sel));
            if (cuda_spin_sync != nullptr) {
                cuda_spin_sync(backend, ashlar_spin_us);
            } else {
                ggml_backend_synchronize(backend);
            }
            ids.assign(ids_pinned, ids_pinned + n_ids);
        } else {
            ids.resize(n_ids);
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
            if (cuda_spin_sync != nullptr) {
                cuda_spin_sync(backend, ashlar_spin_us);
            } else {
                ggml_backend_synchronize(backend);
            }
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        if (g.is_blob) {
            const bool use_copy_stream = ashlar_use_copy_stream && cuda_ashlar_copy_async != nullptr && cuda_ashlar_copy_commit != nullptr;
            bool did_copy_stream = false;
            const uint8_t * host_base = (const uint8_t *) l.experts[0]->data;
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                copy_blob_host_to_dev(backend, g.blob_bank, l, host_base,
                    (size_t) fills[i].expert * g.blob_bytes,
                    (size_t) fills[i].slot * g.blob_bytes,
                    n * g.blob_bytes,
                    use_copy_stream, did_copy_stream, &uploads);
                bytes += n * g.blob_bytes;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows * sizeof(float);
                            if (use_copy_stream) {
                                cuda_ashlar_copy_async(backend, scale_bank,
                                    l.scales[ip][k].data() + fills[i].expert*rows,
                                    fills[i].slot*scale_size,
                                    n*scale_size,
                                    !did_copy_stream);
                                did_copy_stream = true;
                            } else {
                                ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                            }
                            bytes += n * scale_size;
                        }
                    }
                }
                i += n;
            }
            if (did_copy_stream) {
                cuda_ashlar_copy_commit(backend);
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const bool use_reader    = reader && !pins.has(w);
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                    bytes += n*expert_size;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                            bytes += n*scale_size;
                        }
                    }
                    i += n;
                }
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    size_t alloc_size_for_group(const group & g, int32_t slots) const {
        const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
        size_t res = 0;
        if (g.is_blob) {
            res += GGML_PAD(g.blob_bytes*(slots + n_zero + 1), alignment);
        }
        for (size_t ip = 0; ip < g.ref.size(); ++ip) {
            if (!g.is_blob) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(slots + n_zero + 1), alignment);
            }
            for (int64_t rows : g.scale_rows[ip]) {
                if (rows > 0) {
                    res += GGML_PAD(rows*sizeof(float)*(slots + n_zero + 1), alignment);
                }
            }
        }
        res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
        return res;
    }

    // Upload up to max_load entries from a sorted list of hot (il, expert, crf) entries into free slots of group g.
    // When sync_dev is false (used by decode trickle-fill), async H2D copies can use ashlar_copy_stream to overlap with compute.
    size_t warm_group_experts(size_t ig, const std::vector<hot_entry> & entries, size_t start_idx = 0, size_t max_load = SIZE_MAX, size_t * out_consumed = nullptr, bool sync_dev = true, bool async_copy_stream = false) {
        group & g = groups[ig];
        if (g.n_slots <= 0 || no_alloc_flag) {
            if (out_consumed) { *out_consumed = entries.size(); }
            return 0;
        }
        ggml_backend_t dev_backend = devices[g.id].backend;
        const bool use_cs = async_copy_stream && !sync_dev && g.is_blob && ashlar_use_copy_stream &&
                            cuda_ashlar_copy_async != nullptr && cuda_ashlar_copy_commit != nullptr;
        bool did_copy_stream = false;
        bool synced_backend  = false;
        size_t loaded = 0;
        size_t idx = start_idx;
        for (; idx < entries.size(); ++idx) {
            if (loaded >= max_load || g.lru.n_filled >= g.n_slots) {
                break;
            }
            const auto & e = entries[idx];
            if (e.il < 0 || (size_t) e.il >= layers.size() || layers[e.il].ig != (int32_t) ig) {
                continue;
            }
            layer & l = layers[e.il];
            if (l.slot_map == nullptr || e.expert < 0 || e.expert >= l.slot_map->ne[1]) {
                continue;
            }
            int32_t * sm = (int32_t *) l.slot_map->data;
            if (sm[e.expert] < g.n_slots) {
                continue; // already placed
            }
            // Empty slots stay at the head of list 0 (occupied slots move to the tail of their class).
            const int32_t slot = g.lru.head[0];
            if (slot < 0 || g.lru.key_of[slot] >= 0) {
                break;
            }
            if (!synced_backend) {
                sync_group_backend(g, dev_backend);
                synced_backend = true;
            }
            if (g.is_blob) {
                const uint8_t * host_base = (const uint8_t *) l.experts[0]->data;
                copy_blob_host_to_dev(dev_backend, g.blob_bank, l, host_base,
                    (size_t) e.expert * g.blob_bytes,
                    (size_t) slot * g.blob_bytes,
                    g.blob_bytes,
                    use_cs, did_copy_stream);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * sbank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t  ssz  = rows * sizeof(float);
                            if (use_cs) {
                                cuda_ashlar_copy_async(dev_backend, sbank, l.scales[ip][k].data() + e.expert * rows, slot * ssz, ssz, !did_copy_stream);
                                did_copy_stream = true;
                            } else {
                                ggml_backend_tensor_set_async(dev_backend, sbank, l.scales[ip][k].data() + e.expert * rows, slot * ssz, ssz);
                            }
                        }
                    }
                }
            } else {
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank    = g.banks[ip];
                    const size_t exp_sz   = w->nb[2];
                    ggml_backend_tensor_set_async(dev_backend, bank, (const uint8_t *) w->data + e.expert * exp_sz, slot * exp_sz, exp_sz);
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * sbank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t  ssz  = rows * sizeof(float);
                            ggml_backend_tensor_set_async(dev_backend, sbank, l.scales[ip][k].data() + e.expert * rows, slot * ssz, ssz);
                        }
                    }
                }
            }
            const int32_t key = g.lru.make_key(e.il, e.expert);
            sm[e.expert]       = slot;
            g.lru.key_of[slot] = key;
            g.lru.crf[key]     = std::max(e.crf, 1.0f);
            g.lru.last_use[key] = g.lru.clock[e.il];
            g.lru.n_filled++;
            g.lru.move(slot, g.lru.class_of(key));
            loaded++;
        }
        if (did_copy_stream) {
            cuda_ashlar_copy_commit(dev_backend);
        }
        if (loaded > 0 && g.dev.ok) {
            g.dev.host_newer = true;
        }
        if (out_consumed) {
            *out_consumed = idx;
        }
        if (loaded > 0 && sync_dev) {
            ggml_backend_synchronize(dev_backend);
        }
        return loaded;
    }

    // Compact binary profile ("MCWP1" = MoE Cache Warm Profile): writes ONLY once on shutdown (~100-250 KB total, zero per-request disk I/O)
    void save_profile(const std::string & path) const {
        std::vector<hot_entry> all_hot;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key >= 0) {
                    all_hot.push_back({ g.lru.key_layer(key), g.lru.key_expert(key), g.lru.crf[key] });
                }
            }
        }
        if (all_hot.empty()) {
            return;
        }
        std::sort(all_hot.begin(), all_hot.end(), [](const hot_entry & a, const hot_entry & b) {
            return a.crf > b.crf;
        });
        FILE * fp = fopen(path.c_str(), "wb");
        if (!fp) {
            LLAMA_LOG_WARN("llama_moe_cache: failed to write expert profile '%s'\n", path.c_str());
            return;
        }
        const uint32_t n_layers_u = (uint32_t) layers.size();
        const uint32_t n_expert_u = groups.empty() ? 0u : (uint32_t) groups[0].ref[0]->ne[2];
        const uint32_t n_used_u   = (uint32_t) n_expert_used;
        const uint32_t count_u    = (uint32_t) all_hot.size();
        fwrite("MCWP1", 1, 5, fp);
        fwrite(&n_layers_u, sizeof(uint32_t), 1, fp);
        fwrite(&n_expert_u, sizeof(uint32_t), 1, fp);
        fwrite(&n_used_u,   sizeof(uint32_t), 1, fp);
        fwrite(&count_u,    sizeof(uint32_t), 1, fp);
        fwrite(all_hot.data(), sizeof(hot_entry), all_hot.size(), fp);
        fclose(fp);
        LLAMA_LOG_INFO("llama_moe_cache: saved %u hot experts (%.1f KiB) to '%s'\n",
            count_u, (21 + all_hot.size() * sizeof(hot_entry)) / 1024.0, path.c_str());
    }

    void load_profile(const std::string & path) {
        FILE * fp = fopen(path.c_str(), "rb");
        if (!fp) {
            LLAMA_LOG_WARN("llama_moe_cache: expert profile '%s' not found (starting cold)\n", path.c_str());
            return;
        }
        char magic[6] = {};
        uint32_t n_layers_u = 0, n_expert_u = 0, n_used_u = 0, count_u = 0;
        const uint32_t expected_experts = groups.empty() ? 0u : (uint32_t) groups[0].ref[0]->ne[2];
        if (fread(magic, 1, 5, fp) != 5 || std::memcmp(magic, "MCWP1", 5) != 0 ||
            fread(&n_layers_u, sizeof(uint32_t), 1, fp) != 1 ||
            fread(&n_expert_u, sizeof(uint32_t), 1, fp) != 1 ||
            fread(&n_used_u,   sizeof(uint32_t), 1, fp) != 1 ||
            fread(&count_u,    sizeof(uint32_t), 1, fp) != 1 ||
            n_layers_u != (uint32_t) layers.size() ||
            n_expert_u != expected_experts ||
            n_used_u   != (uint32_t) n_expert_used ||
            count_u == 0 || count_u > 1000000) {
            LLAMA_LOG_WARN("llama_moe_cache: ignoring incompatible expert profile '%s' (model geometry mismatch)\n", path.c_str());
            fclose(fp);
            return;
        }
        std::vector<hot_entry> entries(count_u);
        if (fread(entries.data(), sizeof(hot_entry), count_u, fp) != count_u) {
            fclose(fp);
            return;
        }
        fclose(fp);
        size_t total_warmed = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            total_warmed += warm_group_experts(ig, entries);
        }
        LLAMA_LOG_INFO("llama_moe_cache: pre-warmed %zu hot experts from '%s'\n", total_warmed, path.c_str());
    }

    bool rebuild_device(size_t dev_id, size_t target_bytes) {
        device & d = devices[dev_id];
        if (d.host_bytes == 0 || d.full_buf_size == 0) {
            return true;
        }

        std::vector<int32_t> new_slots(groups.size(), 0);
        size_t n_tensors_dev = 0;
        bool changed = false;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id != (int32_t) dev_id || g.full_n_slots == 0) {
                continue;
            }
            const int32_t cap_slots = auto_sized_flag ? (int32_t) (g.layers.size() * g.ref[0]->ne[2]) : g.full_n_slots;
            const int32_t min_slots = std::min(cap_slots, std::max<int32_t>(n_expert_used * 2, 128));
            const size_t  g_budget  = (size_t) ((double) target_bytes * (double) g.host_bytes / (double) d.host_bytes);
            int32_t slots = min_slots;
            while (slots < cap_slots && alloc_size_for_group(g, slots + 1) <= g_budget) {
                slots++;
            }
            new_slots[ig] = slots;
            if (slots != g.n_slots) {
                changed = true;
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors_dev += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + (g.is_blob ? 1 : 0);
        }

        if (!changed) {
            return true;
        }

        // Snapshot hottest cached experts (sorted by CRF) before freeing so resize preserves hot hit rate
        std::vector<std::vector<hot_entry>> prev_hot(groups.size());
        if (!no_alloc_flag) {
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (g.id != (int32_t) dev_id || g.n_slots <= 0) {
                    continue;
                }
                if (g.dev.ok) {
                    download(g);
                }
                prev_hot[ig].reserve(g.lru.n_filled);
                for (int32_t s = 0; s < g.n_slots; ++s) {
                    const int32_t key = g.lru.key_of[s];
                    if (key >= 0) {
                        prev_hot[ig].push_back({ g.lru.key_layer(key), g.lru.key_expert(key), g.lru.crf[key] });
                    }
                }
                std::sort(prev_hot[ig].begin(), prev_hot[ig].end(), [](const hot_entry & a, const hot_entry & b) {
                    return a.crf > b.crf;
                });
            }
        }

        ggml_backend_synchronize(d.backend);
        d.buf.reset();
        d.ctx.reset();
        d.buf_size = 0;

        ggml_init_params ctx_params = {
            /*.mem_size   =*/ n_tensors_dev * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        d.ctx.reset(ggml_init(ctx_params));
        if (!d.ctx) {
            return false;
        }

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales;
        ggml_context * ctx = d.ctx.get();

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.id != (int32_t) dev_id || g.full_n_slots == 0) {
                continue;
            }
            g.n_slots = new_slots[ig];
            g.banks.clear();
            g.scale_banks.clear();
            g.blob_bank = nullptr;
            g.last_backend = nullptr;
            g.lru.init(layers.size(), g.ref[0]->ne[2], g.n_slots);

            if (g.is_blob) {
                g.blob_bank = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (g.n_slots + n_zero + 1) * (int64_t) g.blob_bytes);
                ggml_format_name(g.blob_bank, "moe_cache.%zu.ashlar_blob", ig);
            }

            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = nullptr;
                if (g.is_blob) {
                    bank = ggml_view_3d(ctx, g.blob_bank, (int64_t) t->nb[1], t->ne[1], g.n_slots + n_zero + 1, t->nb[1], g.blob_bytes, g.blob_sub_offs[ip]);
                    bank->type  = t->type;
                    bank->ne[0] = t->ne[0];
                    bank->nb[0] = t->nb[0];
                    bank->nb[1] = t->nb[1];
                    bank->nb[2] = g.blob_bytes;
                    bank->nb[3] = g.blob_bytes * bank->ne[2];
                } else {
                    bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                }
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }

            for (int32_t il : g.layers) {
                layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = l.orig_scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = l.orig_scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
            }
            d.buf_size += alloc_size_for_group(g, g.n_slots);
        }

        d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc_flag, "MoE cache");
        if (!d.buf) {
            d.buf_size = 0;
            if (target_bytes > 0) {
                LLAMA_LOG_WARN("llama_moe_cache: elastic alloc failed at %.2f MiB, falling back to minimum slot floor\n",
                    target_bytes / 1048576.0);
                return rebuild_device(dev_id, 0);
            }
            return false;
        }
        if (!no_alloc_flag) {
            d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            if (auto_sized_flag && d.buf_size > d.full_buf_size) {
                d.full_buf_size = d.buf_size;
            }
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            // Regular expert slots are initialized empty in slot_map and overwritten before use;
            // zero only the tail (n_zero + 1) sentinel slots and scale banks instead of memsetting 10-16 GiB.
            for (group & g : groups) {
                if (g.id != (int32_t) dev_id) {
                    continue;
                }
                if (auto_sized_flag && g.n_slots > g.full_n_slots) {
                    g.full_n_slots = g.n_slots;
                }
                if (g.is_blob && g.blob_bank != nullptr) {
                    const size_t off  = (size_t) g.n_slots * g.blob_bytes;
                    const size_t tail = (size_t) (n_zero + 1) * g.blob_bytes;
                    ggml_backend_tensor_memset(g.blob_bank, 0, off, tail);
                } else {
                    for (ggml_tensor * bank : g.banks) {
                        if (bank != nullptr) {
                            const size_t off  = (size_t) g.n_slots * bank->nb[2];
                            const size_t tail = (size_t) (n_zero + 1) * bank->nb[2];
                            ggml_backend_tensor_memset(bank, 0, off, tail);
                        }
                    }
                }
                for (const auto & banks : g.scale_banks) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * bank = banks[k]) {
                            ggml_backend_tensor_memset(bank, 0, 0, ggml_nbytes(bank));
                        }
                    }
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }
            size_t total_rewarmed = 0;
            size_t total_trickle  = 0;
            bool used_borrow_snapshot = false;
            // Re-allocate in-graph device state tensors whenever elastic resize changes g.n_slots
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (g.id != (int32_t) dev_id || (!g.dev.ok && !g.dev.eligible)) {
                    continue;
                }
                g.dev.buf.reset();
                g.dev.ctx.reset();
                g.dev.map = g.dev.lru = g.dev.crf = g.dev.last_use = g.dev.clock = g.dev.decay = nullptr;
                g.dev.ok = false;
                g.dev.host_newer = true;
                g.dev.dev_newer  = false;
                g.dev.counts[0]  = 0;
                g.dev.counts[1]  = 0;
                if (g.n_slots <= 0) {
                    continue;
                }
                const int64_t n_expert = g.ref[0]->ne[2];
                const int64_t n_layer  = layers.size();
                const int64_t n_log    = max_in_graph * n_expert_used;
                g.dev.ctx.reset(ggml_init({ 6 * ggml_tensor_overhead(), nullptr, true }));
                ggml_context * dctx = g.dev.ctx.get();
                if (!dctx) { continue; }
                g.dev.map      = ggml_new_tensor_2d(dctx, GGML_TYPE_I32, n_expert, n_layer);
                g.dev.lru      = ggml_new_tensor_1d(dctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
                g.dev.crf      = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, n_expert, n_layer);
                g.dev.last_use = ggml_new_tensor_2d(dctx, GGML_TYPE_I64, n_expert, n_layer);
                g.dev.clock    = ggml_new_tensor_1d(dctx, GGML_TYPE_I64, n_layer + 2);
                g.dev.decay    = ggml_new_tensor_1d(dctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
                for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                        { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                    ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
                }
                if (supports_in_graph(g)) {
                    g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, false, "MoE cache state");
                    if (g.dev.buf) {
                        ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                        d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                        const std::vector<float> tables = moe_cache_lru::device_tables();
                        ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
                        ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        g.dev.ok = true;
                    }
                }
                if (!g.dev.ok) {
                    g.dev.buf.reset();
                    g.dev.ctx.reset();
                    g.dev.map = g.dev.lru = g.dev.crf = g.dev.last_use = g.dev.clock = g.dev.decay = nullptr;
                }
            }

            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id != (int32_t) dev_id) {
                    continue;
                }
                bool has_prompt = false;
                if (!borrow_active && !prompt_heat.empty()) {
                    for (int32_t il : groups[ig].layers) {
                        if ((size_t) il < prompt_heat.size() && !prompt_heat[il].empty()) {
                            for (float v : prompt_heat[il]) {
                                if (v > 0.0f) {
                                    has_prompt = true;
                                    break;
                                }
                            }
                            if (has_prompt) {
                                break;
                            }
                        }
                    }
                }
                const bool has_saved = !borrow_active && ig < borrow_saved_hot.size() && !borrow_saved_hot[ig].empty();
                if (has_saved || has_prompt) {
                    // Merge prompt-observed expert routing heat (dominates for the newly prefilled topic)
                    // with decayed pre-borrow hot experts so decode immediately hits the new prompt's experts.
                    std::vector<hot_entry> merged;
                    if (has_prompt) {
                        std::unordered_map<int64_t, float> scores;
                        if (has_saved) {
                            for (const auto & e : borrow_saved_hot[ig]) {
                                const int64_t k = ((int64_t) e.il << 32) | (uint32_t) e.expert;
                                scores[k] = std::max(scores[k], e.crf * 0.25f);
                            }
                        }
                        for (int32_t il : groups[ig].layers) {
                            if ((size_t) il >= prompt_heat.size() || prompt_heat[il].empty()) {
                                continue;
                            }
                            float max_h = 0.0f;
                            for (float v : prompt_heat[il]) {
                                max_h = std::max(max_h, v);
                            }
                            if (max_h > 0.0f) {
                                const int32_t n_exp = (int32_t) prompt_heat[il].size();
                                for (int32_t e = 0; e < n_exp; ++e) {
                                    if (prompt_heat[il][e] > 0.0f) {
                                        const float boost = 1.0f + 16.0f * (prompt_heat[il][e] / max_h);
                                        const int64_t k = ((int64_t) il << 32) | (uint32_t) e;
                                        scores[k] += boost;
                                    }
                                }
                            }
                            std::fill(prompt_heat[il].begin(), prompt_heat[il].end(), 0.0f);
                        }
                        merged.reserve(scores.size());
                        for (const auto & [k, sc] : scores) {
                            merged.push_back({ (int32_t) (k >> 32), (int32_t) (k & 0xffffffffu), sc });
                        }
                        std::sort(merged.begin(), merged.end(), [](const hot_entry & a, const hot_entry & b) {
                            return a.crf > b.crf;
                        });
                    }
                    const std::vector<hot_entry> & hot_list = has_prompt ? merged : borrow_saved_hot[ig];
                    // Two-tier restore: synchronously warm up to borrow_sync_warm_remaining (global total across groups),
                    // then queue the remaining saved tail for non-blocking trickle-fill across decode steps.
                    size_t consumed = 0;
                    const size_t cap = borrow_sync_warm_remaining;
                    const size_t warmed = cap > 0 ? warm_group_experts(ig, hot_list, 0, cap, &consumed, true) : 0;
                    total_rewarmed += warmed;
                    if (borrow_sync_warm_remaining != SIZE_MAX) {
                        borrow_sync_warm_remaining = warmed >= borrow_sync_warm_remaining ? 0 : (borrow_sync_warm_remaining - warmed);
                    }
                    if (consumed < hot_list.size() && groups[ig].lru.n_filled < groups[ig].n_slots) {
                        if (borrow_trickle_hot.size() != groups.size()) {
                            borrow_trickle_hot.assign(groups.size(), {});
                            borrow_trickle_pos.assign(groups.size(), 0);
                        }
                        borrow_trickle_hot[ig].assign(hot_list.begin() + (ptrdiff_t) consumed, hot_list.end());
                        borrow_trickle_pos[ig] = 0;
                        total_trickle += borrow_trickle_hot[ig].size();
                    }
                    if (ig < borrow_saved_hot.size()) {
                        borrow_saved_hot[ig].clear();
                    }
                    used_borrow_snapshot = true;
                } else if (!borrow_active && !prev_hot[ig].empty()) {
                    total_rewarmed += warm_group_experts(ig, prev_hot[ig]);
                }
            }
            if (total_rewarmed > 0 || total_trickle > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s %zu hottest experts across elastic resize on %s (%zu queued for trickle-fill)\n",
                    used_borrow_snapshot ? "restored" : "preserved",
                    total_rewarmed, ggml_backend_buft_name(d.buft), total_trickle);
            }
        }

        generation++;
        LLAMA_LOG_INFO("llama_moe_cache: elastic resize on %s -> %.2f / %.2f MiB\n",
            ggml_backend_buft_name(d.buft), d.buf_size / 1048576.0, d.full_buf_size / 1048576.0);
        return true;
    }

    bool get_vram_status(llama_moe_cache_vram_status * out) const {
        if (!out) {
            return false;
        }
        *out = {};
        out->active = !groups.empty();
        out->reserve_mib = current_reserve_mib;
        size_t min_free = SIZE_MAX;
        int32_t n_dev = 0;

        for (size_t id = 0; id < devices.size() && n_dev < 16; ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free_b, &total_b);

            int32_t dev_slots = 0, dev_slots_full = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    dev_slots      += g.n_slots;
                    dev_slots_full += g.full_n_slots;
                }
            }

            auto & di = out->devices[n_dev++];
            di.device_index = (int32_t) id;
            di.mapped_bytes = d.buf_size;
            di.full_bytes   = d.full_buf_size;
            di.free_bytes   = free_b;
            di.total_bytes  = total_b;
            di.slots        = dev_slots;
            di.slots_full   = dev_slots_full;

            out->expert_slots            += dev_slots;
            out->expert_slots_full       += dev_slots_full;
            out->expert_cache_bytes      += d.buf_size;
            out->expert_cache_full_bytes += d.full_buf_size;
            if (free_b < min_free) {
                min_free = free_b;
            }
        }
        out->n_devices = n_dev;
        out->vram_free_bytes = (min_free == SIZE_MAX) ? 0 : min_free;
        out->cache_hits      = (uint64_t) stats_small.hits;
        out->cache_misses    = (uint64_t) stats_small.misses;
        out->cache_cpu       = (uint64_t) stats_small.cpu;
        return out->active;
    }

    bool sample_expert_map(uint32_t max_cells, llama_moe_cache_expert_map * out) const {
        if (!out || groups.empty() || max_cells == 0) {
            return false;
        }
        *out = {};

        struct cached_layer_span {
            int32_t  il;
            int32_t  ig;
            uint32_t offset;
            uint32_t n_exp;
        };
        std::vector<cached_layer_span> spans;
        spans.reserve(layers.size());

        uint32_t total = 0;
        uint32_t vram  = 0;
        uint32_t ram   = 0;
        uint32_t disk  = 0;
        uint64_t pinned_host_bytes     = 0;
        uint64_t total_host_blob_bytes = 0;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || l.slot_map == nullptr) {
                continue;
            }
            const group & g = groups[l.ig];
            const uint32_t n_exp = (uint32_t) l.slot_map->ne[1];
            const int32_t * sm = (const int32_t *) l.slot_map->data;
            pinned_host_bytes     += l.pinned_bytes;
            total_host_blob_bytes += l.total_blob_bytes;
            for (uint32_t e = 0; e < n_exp; ++e) {
                if (sm[e] < g.n_slots) {
                    vram++;
                } else if (g.is_blob && l.total_blob_bytes > 0 && (size_t) (e + 1) * g.blob_bytes > l.pinned_bytes) {
                    disk++;
                } else {
                    ram++;
                }
            }
            spans.push_back({ il, l.ig, total, n_exp });
            total += n_exp;
        }
        if (total == 0) {
            return false;
        }

        const uint32_t n_cells = std::min<uint32_t>(total, std::min<uint32_t>(max_cells, LLAMA_MOE_CACHE_MAP_MAX_CELLS));
        out->n_total               = total;
        out->n_vram                = vram;
        out->n_ram                 = ram;
        out->n_disk                = disk;
        out->n_sampled             = n_cells;
        out->pinned_host_bytes     = pinned_host_bytes;
        out->total_host_blob_bytes = total_host_blob_bytes;

        size_t si = 0;
        for (uint32_t i = 0; i < n_cells; ++i) {
            const uint32_t flat = (uint32_t) (((uint64_t) i * (uint64_t) total) / (uint64_t) n_cells);
            while (si + 1 < spans.size() && flat >= spans[si].offset + spans[si].n_exp) {
                si++;
            }
            const auto & sp = spans[si];
            const int32_t il = sp.il;
            const int32_t e  = (int32_t) (flat - sp.offset);
            const group & g  = groups[sp.ig];
            const layer & l  = layers[il];
            const int32_t * sm = (const int32_t *) l.slot_map->data;
            const int32_t slot = sm[e];

            uint8_t tier = 1; // RAM (pinned)
            if (slot < g.n_slots) {
                tier = 0; // VRAM
            } else if (g.is_blob && l.total_blob_bytes > 0 && (size_t) (e + 1) * g.blob_bytes > l.pinned_bytes) {
                tier = 3; // Disk / mmap (unpinned)
            } else if (slot < g.n_slots + n_zero) {
                tier = 2; // CPU miss
            }

            uint8_t heat = 0;
            uint8_t miss = 0;
            const int32_t key = g.lru.make_key(il, e);
            if (key >= 0 && (size_t) key < g.lru.last_use.size()) {
                if (g.lru.last_use[key] >= 0) {
                    const float score = g.lru.decayed_crf(il, key);
                    const float norm  = 1.0f - std::exp(-std::max(0.0f, score) / 2.2f);
                    heat = (uint8_t) std::clamp<int>((int) std::lround(norm * 14.0f) + 1, 1, 15);
                }
                if ((size_t) key < g.lru.last_miss_clock.size() && g.lru.last_miss_clock[key] >= 0) {
                    const int64_t age = g.lru.clock[il] - g.lru.last_miss_clock[key];
                    if (age >= 0 && age <= 32) {
                        miss = 1;
                    }
                }
            }

            out->tier[i] = tier;
            out->heat[i] = heat;
            out->miss[i] = miss;
        }

        return true;
    }

    int32_t resize_vram_impl(int64_t reserve_mib, int32_t device_idx, int64_t floor_mib, llama_moe_cache_vram_status * out_status, bool update_reserve = true) {
        if (groups.empty()) {
            return -1;
        }
        if (device_idx >= 0 && (size_t) device_idx >= devices.size()) {
            return -1;
        }
        const int64_t effective_reserve = reserve_mib < 0 ? 0 : reserve_mib;
        // Keep a 320 MiB floor for CUDA's dynamic VMM scratch pool (ggml_cuda_pool_vmm) so
        // --vram-reserve-mib 0 and elastic restore (reserve_mib: null) never starve runtime scratch.
        const size_t  runtime_floor_b   = 320ULL * 1024ULL * 1024ULL;
        const size_t  reserve_bytes     = std::max<size_t>(runtime_floor_b, (size_t) effective_reserve * 1024ULL * 1024ULL);
        if (update_reserve) {
            current_reserve_mib = effective_reserve;
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (device_idx >= 0 && (int32_t) id != device_idx) {
                continue;
            }
            device & d = devices[id];
            if (d.host_bytes == 0 || d.full_buf_size == 0) {
                continue;
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free_b, &total_b);

            size_t max_dev_bytes = d.full_buf_size;
            if (auto_sized_flag) {
                size_t host_cap = 0;
                for (const group & g : groups) {
                    if (g.id == (int32_t) id && g.full_n_slots > 0) {
                        host_cap += alloc_size_for_group(g, (int32_t) (g.layers.size() * g.ref[0]->ne[2]));
                    }
                }
                if (host_cap > max_dev_bytes) {
                    max_dev_bytes = host_cap;
                }
            }
            size_t target_bytes = d.buf_size;
            if (free_b < reserve_bytes) {
                const size_t deficit = reserve_bytes - free_b;
                const size_t release = ((deficit + segment_size - 1) / segment_size) * segment_size;
                target_bytes = release >= d.buf_size ? 0 : (d.buf_size - release);
                if (borrow_active) {
                    // rebuild_device() drops existing slots and skips re-warming while borrowed, so
                    // allocating a multi-GiB empty arena wastes cudaMalloc time and VRAM; shrink to floor.
                    target_bytes = 0;
                }
                if (floor_mib > 0) {
                    // Align floor down to segment_size to preserve the elastic segment grid.
                    const size_t raw_floor   = std::min<size_t>(d.buf_size, (size_t) floor_mib * 1024ULL * 1024ULL);
                    const size_t floor_bytes = (raw_floor / segment_size) * segment_size;
                    if (target_bytes < floor_bytes) {
                        target_bytes = floor_bytes;
                    }
                }
            } else if (free_b > reserve_bytes && d.buf_size < max_dev_bytes) {
                const size_t surplus = free_b - reserve_bytes;
                const size_t grow    = (surplus / segment_size) * segment_size;
                target_bytes = std::min(max_dev_bytes, d.buf_size + grow);
            }

            if (!rebuild_device(id, target_bytes)) {
                return -2;
            }
        }

        if (out_status) {
            get_vram_status(out_status);
        }
        return 0;
    }

    int32_t resize_vram(int64_t reserve_mib, int32_t device_idx, llama_moe_cache_vram_status * out_status, bool update_reserve = true) {
        return resize_vram_impl(reserve_mib, device_idx, 0, out_status, update_reserve);
    }

    int32_t borrow_begin(int64_t total_reserve_mib, int64_t floor_mib, llama_moe_cache_vram_status * out_status) {
        if (groups.empty()) {
            return -1;
        }
        if (!borrow_active) {
            // Decay previous prompt heat so the newly borrowed prompt dominates restore ranking
            for (auto & lh : prompt_heat) {
                for (float & v : lh) {
                    v *= 0.25f;
                }
            }
            borrow_saved_hot.assign(groups.size(), {});
            borrow_trickle_hot.clear();
            borrow_trickle_pos.clear();
            if (!no_alloc_flag) {
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    group & g = groups[ig];
                    if (g.n_slots <= 0) {
                        continue;
                    }
                    if (g.dev.ok) {
                        download(g);
                    }
                    borrow_saved_hot[ig].reserve(g.lru.n_filled);
                    for (int32_t s = 0; s < g.n_slots; ++s) {
                        const int32_t key = g.lru.key_of[s];
                        if (key >= 0) {
                            borrow_saved_hot[ig].push_back({ g.lru.key_layer(key), g.lru.key_expert(key), g.lru.crf[key] });
                        }
                    }
                    std::sort(borrow_saved_hot[ig].begin(), borrow_saved_hot[ig].end(), [](const hot_entry & a, const hot_entry & b) {
                        return a.crf > b.crf;
                    });
                }
            }
            borrow_active = true;
        }
        return resize_vram_impl(total_reserve_mib, -1, floor_mib, out_status);
    }

    int32_t borrow_end(int64_t restore_reserve_mib, int32_t sync_warm_slots, llama_moe_cache_vram_status * out_status) {
        if (groups.empty() || !borrow_active) {
            return 0;
        }
        borrow_active = false;
        size_t eff_sync_warm = SIZE_MAX;
        if (sync_warm_slots < 0) {
            // Auto sync-warm budget: target ~512 MiB of pinned hot experts (~25-35 ms on PCIe 4.0)
            // or ~256 MiB if some blobs are unpinned/mmap to avoid stalling token 1 on page faults;
            // remainder async trickle-fills during decode.
            size_t tot_full_bytes = 0;
            size_t tot_full_slots = 0;
            for (const auto & d : devices) {
                tot_full_bytes += d.full_buf_size;
            }
            for (const auto & g : groups) {
                if (g.full_n_slots > 0) {
                    tot_full_slots += (size_t) g.full_n_slots;
                }
            }
            const size_t avg_slot_bytes = (tot_full_slots > 0 && tot_full_bytes > 0)
                ? std::max<size_t>(tot_full_bytes / tot_full_slots, 256ULL * 1024ULL)
                : (2ULL * 1024ULL * 1024ULL);
            bool has_unpinned = false;
            for (const auto & l : layers) {
                if (l.total_blob_bytes > 0 && l.pinned_bytes < l.total_blob_bytes) {
                    has_unpinned = true;
                    break;
                }
            }
            const bool has_disk_dio = reader != nullptr && reader->ok;
            bool any_dev_ok = false;
            for (const auto & g : groups) {
                if (g.dev.ok || g.dev.eligible) {
                    any_dev_ok = true;
                    break;
                }
            }
            if (!has_disk_dio && any_dev_ok) {
                // With in-graph GPU MoE cache (#33963) + RAM-resident blobs (no direct I/O disk spill),
                // decode-time trickle_warm forces host<->device LRU syncs inside the decode CUDA graph loop;
                // restoring all saved hot experts once at borrow_end (~0.4s on PCIe 4.0) keeps total wall
                // time equal on short replies while lifting sustained post-borrow decode by ~20-38%.
                eff_sync_warm = SIZE_MAX;
            } else {
                const size_t target_bytes = (has_unpinned ? 512ULL : 1536ULL) * 1024ULL * 1024ULL;
                eff_sync_warm = std::clamp<size_t>(target_bytes / avg_slot_bytes, 128, 1024);
            }
        } else if (sync_warm_slots > 0) {
            eff_sync_warm = (size_t) sync_warm_slots;
        }
        borrow_sync_warm_cap = (eff_sync_warm == SIZE_MAX) ? 0 : (int32_t) eff_sync_warm;
        borrow_sync_warm_remaining = eff_sync_warm;
        const int32_t rc = resize_vram_impl(restore_reserve_mib, -1, 0, out_status);
        borrow_sync_warm_cap = 0;
        borrow_sync_warm_remaining = SIZE_MAX;
        for (auto & v : borrow_saved_hot) {
            v.clear();
        }
        return rc;
    }

    size_t trickle_warm(size_t max_experts) {
        if (borrow_active || max_experts == 0 || borrow_trickle_hot.empty() || no_alloc_flag) {
            return 0;
        }
        size_t total = 0;
        for (size_t ig = 0; ig < groups.size() && total < max_experts; ++ig) {
            if (ig >= borrow_trickle_hot.size() || borrow_trickle_pos[ig] >= borrow_trickle_hot[ig].size()) {
                continue;
            }
            group & g = groups[ig];
            if (g.dev.ok && g.dev.dev_newer) {
                download(g);
            }
            if (g.lru.n_filled >= g.n_slots) {
                borrow_trickle_hot[ig].clear();
                borrow_trickle_pos[ig] = 0;
                continue;
            }
            size_t consumed = borrow_trickle_pos[ig];
            // sync_dev = false, async_copy_stream = true: overlap trickle-fill PCIe traffic with decode compute.
            total += warm_group_experts(ig, borrow_trickle_hot[ig], borrow_trickle_pos[ig], max_experts - total, &consumed, false, true);
            borrow_trickle_pos[ig] = consumed;
            if (borrow_trickle_pos[ig] >= borrow_trickle_hot[ig].size() || g.lru.n_filled >= g.n_slots) {
                borrow_trickle_hot[ig].clear();
                borrow_trickle_pos[ig] = 0;
            }
        }
        return total;
    }

    void record_prompt_usage(const ggml_tensor * w, const int32_t * counts, int32_t n_expert, int64_t n_tokens) {
        if (!borrow_active || w == nullptr || counts == nullptr || n_expert <= 0 || n_tokens <= 0) {
            return;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const int32_t il = it->second.il;
        if (il < 0 || (size_t) il >= layers.size() || layers[il].ig < 0) {
            return;
        }
        if (prompt_heat.size() != layers.size()) {
            prompt_heat.resize(layers.size());
        }
        auto & lh = prompt_heat[il];
        if ((int32_t) lh.size() < n_expert) {
            lh.assign(n_expert, 0.0f);
        }
        const float inv_tok = 1.0f / (float) n_tokens;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (counts[e] > 0) {
                lh[e] += (float) counts[e] * inv_tok;
            }
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        stats sm = stats_small;
        if (cpu_offload && cpu_offload->ok()) {
            const uint32_t cpu_exp = cpu_offload->total_cpu_experts();
            sm.misses += cpu_exp;
            sm.cpu    += cpu_exp;
        }
        log("ubatch <= 8", sm);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t max_batch, size_t segment_size, const std::string & profile_load, const std::string & profile_save, bool auto_sized) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, max_batch, segment_size, profile_load, profile_save, auto_sized)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

static ggml_backend_t resolve_sched_backend(ggml_backend_sched_t sched, ggml_backend_t target) {
    if (sched == nullptr || target == nullptr) {
        return target;
    }
    const int n = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n; ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (b == target) {
            return b;
        }
    }
    const ggml_backend_dev_t target_dev = ggml_backend_get_device(target);
    for (int i = 0; i < n; ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(b) == target_dev) {
            return b;
        }
    }
    return nullptr;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    ggml_backend_t sched_backend = resolve_sched_backend(g.sched, pimpl->backend(il));
    if (sched_backend == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(sched_backend, ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        const auto & grp = pimpl->groups[ig];
        const bool two_pass = !layer.biases && g.loras->empty();
        const bool use_cpu_miss = two_pass && !layer.weight_before_ffn && layer.silu_unclamped &&
            layer.cur != nullptr && layer.cur->type == GGML_TYPE_F32 &&
            pimpl->cpu_offload && pimpl->cpu_offload->layer_supported(il) &&
            selected_experts->ne[1] <= GGML_MOE_CPU_MAX_TOKENS &&
            ggml_nelements(selected_experts) <= GGML_MOE_CPU_MAX_PAIRS;

        ggml_tensor * assign = pimpl->build_assign(ctx0, grp, il, ids, use_cpu_miss);
        if (!ggml_backend_supports_op(sched_backend, assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, sched_backend);
        g.cb(assign, "ffn_moe_slots", il);

        // Kick CPU worker pool immediately after assign so CPU cold misses run in parallel
        // with cache_fill, dense shared expert (build_overlap), experts_hit, and experts_miss.
        ggml_tensor * cpu_kick = nullptr;
        if (use_cpu_miss) {
            cpu_kick = pimpl->build_cpu_kick(ctx0, layer.cur, assign, il, (int32_t) selected_experts->ne[0]);
            if (ggml_backend_supports_op(sched_backend, cpu_kick)) {
                ggml_backend_sched_set_tensor_backend(g.sched, cpu_kick, sched_backend);
                ggml_build_forward_expand(g.gf, cpu_kick);
            } else {
                // Fallback safely without CPU offload if backend rejected kick
                cpu_kick = nullptr;
                assign = pimpl->build_assign(ctx0, grp, il, ids, false);
                ggml_backend_sched_set_tensor_backend(g.sched, assign, sched_backend);
                g.cb(assign, "ffn_moe_slots", il);
            }
        }

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        if (grp.is_blob && grp.blob_bank != nullptr && !pimpl->layers[il].experts.empty() && pimpl->layers[il].experts[0] != nullptr) {
            // Ashlar 1-DMA in-graph fill: one contiguous [gate|up|down] fill into blob_bank instead of 3 projection fills
            filled = pimpl->build_fill_blob(ctx0, grp, pimpl->layers[il].experts[0], filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, sched_backend);
        } else {
            for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
                if (w == nullptr) {
                    continue;
                }
                filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
                ggml_backend_sched_set_tensor_backend(g.sched, filled, sched_backend);
            }
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, grp, il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, sched_backend);
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }
        res.cpu_kick = cpu_kick;

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(sched_backend, slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, sched_backend);
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_kick != nullptr && pimpl->cpu_offload && pimpl->cpu_offload->ok()) {
        experts = pimpl->build_cpu_collect(g.ctx0, experts, lookup.cpu_kick);
        ggml_backend_t sched_backend = resolve_sched_backend(g.sched, pimpl->backend(lookup.il));
        if (sched_backend != nullptr) {
            ggml_backend_sched_set_tensor_backend(g.sched, experts, sched_backend);
        }
        g.cb(experts, "ffn_moe_down_cpu_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

bool llama_moe_cache::upload_experts_strided(const ggml_tensor * w, ggml_tensor * dst, size_t src_offset, size_t dst_offset, size_t size) {
    if (!pimpl->reader || !w || !w->data || size == 0) {
        return false;
    }
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        const auto & l = pimpl->layers[it->second.il];
        if (l.pinned_bytes > 0 && !l.experts.empty() && l.experts[0]->data != nullptr) {
            const uint8_t * base = (const uint8_t *) l.experts[0]->data;
            const uint8_t * cur  = (const uint8_t *) w->data;
            if (cur >= base) {
                const size_t blob_off = (size_t) (cur - base) + src_offset;
                if (blob_off + size <= l.pinned_bytes) {
                    return false; // fully pinned in host RAM: keep zero-copy pinned DMA
                }
            }
        }
    }
    pimpl->uploads.push_back({ dst, dst_offset, (const uint8_t *) w->data + src_offset, size });
    return true;
}

bool llama_moe_cache::has_direct_io() const {
    return pimpl->reader != nullptr;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

int32_t llama_moe_cache::resize_vram(int64_t reserve_mib, int32_t device_idx, llama_moe_cache_vram_status * out_status, bool update_reserve) {
    return pimpl->resize_vram(reserve_mib, device_idx, out_status, update_reserve);
}

int32_t llama_moe_cache::borrow_begin(int64_t total_reserve_mib, int64_t floor_mib, llama_moe_cache_vram_status * out_status) {
    return pimpl->borrow_begin(total_reserve_mib, floor_mib, out_status);
}

int32_t llama_moe_cache::borrow_end(int64_t restore_reserve_mib, int32_t sync_warm_slots, llama_moe_cache_vram_status * out_status) {
    return pimpl->borrow_end(restore_reserve_mib, sync_warm_slots, out_status);
}

size_t llama_moe_cache::trickle_warm(size_t max_experts) {
    return pimpl->trickle_warm(max_experts);
}

bool llama_moe_cache::is_borrowed() const {
    return pimpl->borrow_active;
}

bool llama_moe_cache::get_vram_status(llama_moe_cache_vram_status * out_status) const {
    return pimpl->get_vram_status(out_status);
}

size_t llama_moe_cache::total_host_bytes() const {
    size_t total = 0;
    for (const auto & d : pimpl->devices) {
        total += d.host_bytes;
    }
    return total;
}

bool llama_moe_cache::sample_expert_map(uint32_t max_cells, llama_moe_cache_expert_map * out_map) const {
    return pimpl->sample_expert_map(max_cells, out_map);
}

int64_t llama_moe_cache::rebalance_host_pins(int64_t min_free_mib) {
    return pimpl->rebalance_host_pins(min_free_mib);
}

uint64_t llama_moe_cache::get_generation() const {
    return pimpl->generation;
}

void llama_moe_cache::record_prompt_usage(const ggml_tensor * w, const int32_t * counts, int32_t n_expert, int64_t n_tokens) {
    pimpl->record_prompt_usage(w, counts, n_expert, n_tokens);
}

size_t llama_moe_cache::get_pin_boundaries(const ggml_tensor * w, size_t * out_bounds, size_t max_bounds) const {
    return pimpl->get_pin_boundaries(w, out_bounds, max_bounds);
}
