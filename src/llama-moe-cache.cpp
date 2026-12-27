#include "llama-moe-cache.h"
#include "llama-moe-cpu-mxfp4.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cinttypes>
#include <numeric>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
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

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        slot_map.assign(n_layer, nullptr);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        reset_slots(n_slots);
    }

    // empty all slots, keep the use statistics of the experts
    // high_first: order empty slots from n_slots-1 down to 0 so hot experts fill from high addresses downward
    // the caller sets the slot maps to the new empty value
    void reset_slots(int32_t n_slots, bool high_first = false) {
        this->n_slots = n_slots;
        this->empty   = n_slots;
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        if (high_first) {
            for (int32_t s = 0; s < n_slots; ++s) {
                prev[s] = s + 1 < n_slots ? s + 1 : -1;
                next[s] = s > 0 ? s - 1 : -1;
            }
        } else {
            for (int32_t s = 0; s < n_slots; ++s) {
                prev[s] = s - 1;
                next[s] = s + 1 < n_slots ? s + 1 : -1;
            }
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = n_slots > 0 ? (high_first ? n_slots - 1 : 0) : -1;
        tail[0] = n_slots > 0 ? (high_first ? 0 : n_slots - 1) : -1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
    }

    // evict only slots [0 .. limit) while keeping slots [limit .. n_slots) intact in VRAM;
    // evicted slots are pushed to head[0] in ascending order so limit-1 (highest address) is refilled first
    int32_t evict_slots_below(int32_t limit) {
        limit = std::clamp<int32_t>(limit, 0, n_slots);
        int32_t evicted = 0;
        for (int32_t s = 0; s < limit; ++s) {
            const int32_t key = key_of[s];
            if (key < 0) {
                continue;
            }
            const int32_t il = key_layer(key);
            const int32_t e  = key_expert(key);
            if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr && e >= 0 && e < n_expert) {
                slot_map[il][e] = empty;
            }
            key_of[s] = -1;
            n_filled--;
            evicted++;

            const int from = list_of[s];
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
            list_of[s] = 0;
            prev[s] = -1;
            next[s] = head[0];
            if (head[0] >= 0) {
                prev[head[0]] = s;
            } else {
                tail[0] = s;
            }
            head[0] = s;
        }
        return evicted;
    }

    // restore top-K hot experts (ordered hottest/MRU first) into slots 0..K-1 after reset_slots(new_n_slots),
    // keeping crf, last_use, and clock intact and placing remaining empty slots at the LRU end of class 0
    void restore_hot(const std::vector<std::pair<int32_t, int8_t>> & hot) {
        if (n_slots <= 0 || hot.empty()) {
            return;
        }
        const int32_t k = std::min<int32_t>((int32_t) hot.size(), n_slots);
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        std::fill(prev.begin(), prev.end(), -1);
        std::fill(next.begin(), next.end(), -1);
        std::fill(key_of.begin(), key_of.end(), -1);
        std::fill(list_of.begin(), list_of.end(), 0);
        n_filled = 0;

        auto append_tail = [&](int32_t s, int c) {
            list_of[s] = (int8_t) c;
            prev[s] = tail[c];
            next[s] = -1;
            if (tail[c] >= 0) {
                next[tail[c]] = s;
            } else {
                head[c] = s;
            }
            tail[c] = s;
        };

        // First put empty slots k..n_slots-1 at the LRU head of class 0 so they are picked first as victims
        for (int32_t s = k; s < n_slots; ++s) {
            append_tail(s, 0);
        }

        // Insert hot experts in reverse order (least-hot of the kept set -> hottest) so tail[c] is MRU
        for (int32_t i = k - 1; i >= 0; --i) {
            const int32_t key = hot[i].first;
            const int     c   = std::clamp<int>(hot[i].second, 0, n_class - 1);
            const int32_t s   = i;
            key_of[s] = key;
            const int32_t il = key_layer(key);
            const int32_t e  = key_expert(key);
            if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr && e >= 0 && e < n_expert) {
                slot_map[il][e] = s;
            }
            append_tail(s, c);
            n_filled++;
        }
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
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, float min_admit_crf = 0.0f) {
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
        const bool gate_cold = n_zero > 0 && n_filled == n_slots && min_admit_crf > 0.0f && !misses.empty();
        if (n_c > 0 || gate_cold) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            if (gate_cold) {
                size_t n_cold = 0;
                while (n_cold < misses.size() && crf[make_key(il, misses[n_cold])] < min_admit_crf) {
                    n_cold++;
                }
                n_keep = std::max(n_keep, n_cold);
            }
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

// the CPU extra buffer types hold a repacked layout that cannot be read back
static bool llama_moe_cache_is_cpu_extra_buft(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(cpu_dev) : nullptr; it && *it; ++it) {
        if (*it == buft) {
            return true;
        }
    }
    return false;
}

// weights in CPU memory: host weights are uploaded from their data, the others are read with ggml_backend_tensor_get
static bool llama_moe_cache_is_cpu_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !llama_moe_cache_is_cpu_extra_buft(buft);
}

// the scheduler only reads host weights, so the experts of other CPU buffers can only be read from the cache
static bool llama_moe_cache_needs_cache(const ggml_tensor * t) {
    return t != nullptr && llama_moe_cache_is_cpu_weight(t) && !ggml_backend_buffer_is_host(t->buffer);
}

// copy of the graph of t in ctx: the tensors in map are replaced, the host weights are kept, nullptr if the graph has any other leaf
static ggml_tensor * llama_moe_cache_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map) {
    const auto it = map.find(t);
    if (it != map.end()) {
        return it->second;
    }
    if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
        return llama_moe_cache_is_cpu_weight(t) && ggml_backend_buffer_is_host(t->buffer) ? t : nullptr;
    }

    // the sources first: the nodes of the copy are allocated in the order of the context
    ggml_tensor * src[GGML_MAX_SRC] = {};
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (t->src[j] != nullptr && (src[j] = llama_moe_cache_copy_graph(ctx, t->src[j], map)) == nullptr) {
            return nullptr;
        }
    }
    ggml_tensor * view_src = nullptr;
    if (t->view_src != nullptr && (view_src = llama_moe_cache_copy_graph(ctx, t->view_src, map)) == nullptr) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
    memcpy(res->nb, t->nb, sizeof(t->nb));
    memcpy(res->op_params, t->op_params, sizeof(t->op_params));
    res->op        = t->op;
    res->flags     = t->flags;
    res->view_src  = view_src;
    res->view_offs = t->view_offs;
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        res->src[j] = src[j];
    }
    ggml_set_name(res, t->name);
    map[t] = res;
    return res;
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
    // on XNU, both vm.free_count and vm.external_page_count include vm.speculative_count;
    // subtract it from vm.free_count so speculative pages are only counted once
    const size_t free_pages = vm.free_count > vm.speculative_count ? (size_t) (vm.free_count - vm.speculative_count) : 0;
    const size_t pages = free_pages + vm.external_page_count + vm.purgeable_count;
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
    size_t total_bytes = 0;
    int64_t total_us   = 0;
    size_t total_calls = 0;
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

// stages unpinned host-to-device uploads (both contiguous and strided Ashlar blobs) through a small ring of
// device-pinned host slots with a lightweight multi-threaded copy pool so PCIe DMA runs at full pinned bandwidth
// without pinning the whole model in RAM
struct moe_cache_stager {
    struct range {
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          src_stride;
        size_t          dst_stride;
        size_t          width;
        size_t          count;
    };

    static constexpr size_t  slot_size = 16ull*1024*1024;
    static constexpr int32_t n_slots   = 4; // 64 MiB per device; 16 MiB packs ~9 experts so all 8 workers stay active
    static int32_t max_workers() {
        const unsigned hw = std::thread::hardware_concurrency();
        return std::clamp<int32_t>(hw > 0 ? (int32_t) (hw / 2) : 4, 4, 8);
    }
    int32_t n_workers = max_workers();

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event;
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next      = 0;
        bool   attempted = false;
    };

    struct copy_job {
        uint8_t       * dst        = nullptr;
        const uint8_t * src        = nullptr;
        size_t          src_stride = 0;
        size_t          width      = 0;
        size_t          count      = 0; // 1 for contiguous, >1 for strided batch pack
    };

    std::unordered_map<ggml_backend_t, stage> stages;
    size_t total_bytes = 0;
    int64_t total_us   = 0;
    size_t total_calls = 0;

    // lightweight persistent thread pool for parallel memcpy into pinned staging slots
    std::vector<std::thread> pool;
    std::mutex               pool_mtx;
    std::condition_variable  pool_cv;
    std::condition_variable  pool_done_cv;
    copy_job                 cur_job;
    uint64_t                 job_epoch = 0;
    int32_t                  job_done  = 0;
    bool                     pool_stop = false;

    void ensure_pool() {
        if (!pool.empty()) {
            return;
        }
        pool.reserve(n_workers - 1);
        for (int32_t tid = 1; tid < n_workers; ++tid) {
            pool.emplace_back([this, tid]() {
                uint64_t seen = 0;
                for (;;) {
                    copy_job job;
                    {
                        std::unique_lock<std::mutex> lock(pool_mtx);
                        pool_cv.wait(lock, [&]() { return pool_stop || job_epoch != seen; });
                        if (pool_stop) {
                            return;
                        }
                        seen = job_epoch;
                        job  = cur_job;
                    }
                    run_slice(job, tid);
                    {
                        std::lock_guard<std::mutex> lock(pool_mtx);
                        if (++job_done == n_workers - 1) {
                            pool_done_cv.notify_one();
                        }
                    }
                }
            });
        }
    }

    void run_slice(const copy_job & job, int32_t tid) const {
        if (job.count == 1) {
            const size_t chunk = (job.width + n_workers - 1) / n_workers;
            const size_t beg   = (size_t) tid * chunk;
            if (beg < job.width) {
                const size_t len = std::min(chunk, job.width - beg);
                std::memcpy(job.dst + beg, job.src + beg, len);
            }
        } else {
            for (size_t k = (size_t) tid; k < job.count; k += (size_t) n_workers) {
                std::memcpy(job.dst + k*job.width, job.src + k*job.src_stride, job.width);
            }
        }
    }

    void parallel_copy(uint8_t * dst, const uint8_t * src, size_t src_stride, size_t width, size_t count) {
        const size_t total = width * count;
        if (total < 256ull*1024) {
            if (count == 1) {
                std::memcpy(dst, src, width);
            } else {
                for (size_t k = 0; k < count; ++k) {
                    std::memcpy(dst + k*width, src + k*src_stride, width);
                }
            }
            return;
        }
        ensure_pool();
        {
            std::lock_guard<std::mutex> lock(pool_mtx);
            cur_job  = { dst, src, src_stride, width, count };
            job_done = 0;
            ++job_epoch;
        }
        pool_cv.notify_all();
        run_slice(cur_job, 0);
        {
            std::unique_lock<std::mutex> lock(pool_mtx);
            pool_done_cv.wait(lock, [&]() { return job_done == n_workers - 1; });
        }
    }

    ~moe_cache_stager() {
        if (!pool.empty()) {
            {
                std::lock_guard<std::mutex> lock(pool_mtx);
                pool_stop = true;
            }
            pool_cv.notify_all();
            for (auto & t : pool) {
                t.join();
            }
        }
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
    }

    stage * get_stage(ggml_backend_t backend) {
        stage & st = stages[backend];
        if (!st.attempted) {
            st.attempted = true;
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            if (buft != nullptr) {
                ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size));
                uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
                if (base != nullptr) {
                    st.buf = std::move(buf);
                    st.slots.reserve(n_slots);
                    for (int32_t i = 0; i < n_slots; ++i) {
                        st.slots.push_back({ base + (size_t) i*slot_size, ggml_backend_event_new(dev), false });
                    }
                }
            }
        }
        return st.slots.empty() ? nullptr : &st;
    }

    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const int64_t t0 = ggml_time_us();
        size_t call_bytes = 0;
        stage * st = get_stage(backend);
        if (st == nullptr) {
            for (const range & r : ranges) {
                if (r.count == 1 || (r.src_stride == r.width && r.dst_stride == r.width)) {
                    ggml_backend_tensor_set_async(backend, r.dst, r.src, r.dst_offs, r.width*r.count);
                } else {
                    for (size_t k = 0; k < r.count; ++k) {
                        ggml_backend_tensor_set_async(backend, r.dst, r.src + k*r.src_stride, r.dst_offs + k*r.dst_stride, r.width);
                    }
                }
            }
            return;
        }

        auto acquire_slot = [&]() -> slot & {
            slot & s = st->slots[st->next];
            st->next = (st->next + 1) % st->slots.size();
            if (s.busy) {
                if (s.event) {
                    ggml_backend_event_synchronize(s.event);
                } else {
                    ggml_backend_synchronize(backend);
                }
                s.busy = false;
            }
            return s;
        };

        auto flush_slot = [&](slot & s, ggml_tensor * dst, size_t dst_offs, size_t nbytes) {
            if (nbytes == 0) {
                return;
            }
            call_bytes += nbytes;
            ggml_backend_tensor_set_async(backend, dst, s.data, dst_offs, nbytes);
            if (s.event) {
                ggml_backend_event_record(s.event, backend);
            }
            s.busy = true;
        };

        for (const range & r : ranges) {
            if (r.width == 0 || r.count == 0) {
                continue;
            }
            if (r.count == 1 || (r.src_stride == r.width && r.dst_stride == r.width)) {
                const size_t total = r.width * r.count;
                for (size_t done = 0; done < total; ) {
                    const size_t n = std::min(total - done, slot_size);
                    slot & s = acquire_slot();
                    parallel_copy(s.data, r.src + done, n, n, 1);
                    flush_slot(s, r.dst, r.dst_offs + done, n);
                    done += n;
                }
                continue;
            }
            if (r.dst_stride == r.width && r.width <= slot_size) {
                const size_t per_slot = slot_size / r.width;
                size_t k = 0;
                while (k < r.count) {
                    slot & s = acquire_slot();
                    const size_t batch = std::min(r.count - k, per_slot);
                    parallel_copy(s.data, r.src + k*r.src_stride, r.src_stride, r.width, batch);
                    flush_slot(s, r.dst, r.dst_offs + k*r.dst_stride, batch * r.width);
                    k += batch;
                }
            } else {
                for (size_t k = 0; k < r.count; ++k) {
                    const uint8_t * sptr = r.src + k*r.src_stride;
                    const size_t    doff = r.dst_offs + k*r.dst_stride;
                    for (size_t done = 0; done < r.width; ) {
                        const size_t n = std::min(r.width - done, slot_size);
                        slot & s = acquire_slot();
                        parallel_copy(s.data, sptr + done, n, n, 1);
                        flush_slot(s, r.dst, doff + done, n);
                        done += n;
                    }
                }
            }
        }
        total_bytes += call_bytes;
        total_us    += ggml_time_us() - t0;
        total_calls += 1;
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
    std::vector<std::pair<uintptr_t, uintptr_t>> pinned_ranges; // [base, end) for strided Ashlar views inside a pinned slab
    size_t pinned_bytes = 0;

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

    bool has_range(const void * ptr, size_t size) const {
        if (pinned_ranges.empty() || ptr == nullptr || size == 0) {
            return false;
        }
        const uintptr_t p = (uintptr_t) ptr;
        const uintptr_t e = p + size;
        if (e < p) {
            return false;
        }
        for (const auto & [beg, end] : pinned_ranges) {
            if (p >= beg && e <= end) {
                return true;
            }
        }
        return false;
    }

    bool has(const ggml_tensor * t) const {
        if (ptrs.empty() || t == nullptr || t->data == nullptr) {
            return false;
        }
        if (ptrs.count(t->data) > 0) {
            return true;
        }
        const uintptr_t p = (uintptr_t) t->data;
        for (const auto & [beg, end] : pinned_ranges) {
            if (p >= beg && p < end) {
                return true;
            }
        }
        return false;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // Per-expert prefix pinning for Ashlar 1-DMA blob groups when full slabs exceed the pin budget:
    // pins the first n_pinned_out experts [0 .. n_pinned_out - 1] of every layer in weights so all
    // layers stay in-graph (unpinned misses >= n_pinned_out route to CPU serve()).
    // Returns bytes newly pinned, or 0 if full slabs fit (caller should use pin()) or prefix pinning is inapplicable.
    size_t pin_prefix(
            const llama_model & model,
            ggml_backend_reg_t reg,
            const std::vector<const ggml_tensor *> & weights,
            const std::vector<llama_model::mapping> & mappings,
            size_t pin_mib,
            size_t blob_bytes,
            int32_t n_expert,
            int32_t min_experts,
            int32_t & n_pinned_out) {
        n_pinned_out = 0;
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty() ||
                weights.empty() || blob_bytes == 0 || (blob_bytes % 4096) != 0 || n_expert <= 0) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

#ifdef __linux__
        setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
#endif

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        const size_t full_layer_bytes = (size_t) n_expert * blob_bytes;
        struct item_t {
            void * ptr;
            size_t map_idx;
            size_t file_off;
        };
        std::vector<item_t> items;
        items.reserve(weights.size());
        size_t reused_size = 0;
        for (const ggml_tensor * t : weights) {
            if (!t || !t->data) {
                return 0;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                if (reused_size == 0) {
                    reused_size = it->second.size;
                } else if (reused_size != it->second.size) {
                    return 0;
                }
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            bool found = false;
            for (size_t mi = 0; mi < mappings.size(); ++mi) {
                const auto & m = mappings[mi];
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + full_layer_bytes <= base + m.size) {
                    items.push_back({ t->data, mi, (size_t) (ptr - base) });
                    found = true;
                    break;
                }
            }
            if (!found) {
                return 0;
            }
        }
        // If all layers were already prefix-pinned by another context, reuse them
        if (items.empty() && reused_size > 0 && reused_size < full_layer_bytes && (reused_size % blob_bytes) == 0) {
            for (const ggml_tensor * t : weights) {
                if (ptrs.count(t->data)) {
                    continue;
                }
                const auto key = std::make_pair(reg, t->data);
                auto it = tab.entries.find(key);
                if (it != tab.entries.end()) {
                    it->second.refs++;
                    handles.push_back(key);
                    ptrs.insert(t->data);
                    pinned_ranges.emplace_back((uintptr_t) t->data, (uintptr_t) t->data + it->second.size);
                    pinned_bytes += it->second.size;
                }
            }
            n_pinned_out = (int32_t) (reused_size / blob_bytes);
            return 0;
        }
        if (items.size() != weights.size()) {
            return 0;
        }

        size_t ram_free  = 0;
        size_t ram_total = 0;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget = pin_mib > 0 ? (pin_mib > SIZE_MAX/(1024*1024) ? SIZE_MAX : pin_mib*1024*1024)
                                    : (ram_total/2 > margin ? ram_total/2 - margin : 0);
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
        const size_t total_need = items.size() * full_layer_bytes;
        if (rem >= total_need) {
            // Everything fits cleanly — let full pin() handle it
            return 0;
        }
        const int32_t k_pin = (int32_t) std::min<size_t>((size_t) n_expert, (rem / items.size()) / blob_bytes);
        if (k_pin < min_experts || k_pin >= n_expert) {
            return 0;
        }

        const size_t prefix_bytes = (size_t) k_pin * blob_bytes;
        LLAMA_LOG_INFO("%s: prefix-pinning %d/%d experts per layer (%.2f of %.2f MiB across %zu layers)...\n",
            __func__, k_pin, n_expert, (items.size() * prefix_bytes)/1024.0/1024.0, total_need/1024.0/1024.0, items.size());

#ifdef __linux__
        std::vector<int> map_fds(mappings.size(), -1);
        auto close_fds = [&]() {
            for (int fd : map_fds) {
                if (fd >= 0) {
                    close(fd);
                }
            }
        };
#endif
        std::vector<std::pair<ggml_backend_reg_t, void *>> local_keys;
        local_keys.reserve(items.size());
        size_t n_pinned = 0;
        bool ok = true;
        for (const auto & it : items) {
            if (!pin_fn(it.ptr, prefix_bytes)) {
                ok = false;
                break;
            }
#ifdef __linux__
            if (map_fds[it.map_idx] < 0 && !mappings[it.map_idx].path.empty()) {
                map_fds[it.map_idx] = open(mappings[it.map_idx].path.c_str(), O_RDONLY);
            }
            if (map_fds[it.map_idx] >= 0) {
                (void) posix_fadvise(map_fds[it.map_idx], (off_t) it.file_off, (off_t) prefix_bytes, POSIX_FADV_DONTNEED);
            }
#endif
            const auto key = std::make_pair(reg, it.ptr);
            tab.entries.emplace(key, entry{ prefix_bytes, 1, unpin_fn });
            local_keys.push_back(key);
            n_pinned += prefix_bytes;
        }
#ifdef __linux__
        close_fds();
#endif
        if (!ok) {
            // Roll back partial prefix pin so caller can fall back to standard per-layer pin()
            for (const auto & key : local_keys) {
                auto it = tab.entries.find(key);
                if (it != tab.entries.end()) {
                    it->second.unpin(key.second);
                    tab.entries.erase(it);
                }
            }
            return 0;
        }

        for (const auto & key : local_keys) {
            handles.push_back(key);
            ptrs.insert(key.second);
            pinned_ranges.emplace_back((uintptr_t) key.second, (uintptr_t) key.second + prefix_bytes);
        }
        tab.total_bytes += n_pinned;
        pinned_bytes    += n_pinned;
        n_pinned_out     = k_pin;
        LLAMA_LOG_INFO("%s: prefix-pinned %d/%d experts per layer (%.2f of %.2f MiB); unpinned tail runs on CPU pool\n",
            __func__, k_pin, n_expert, n_pinned/1024.0/1024.0, total_need/1024.0/1024.0);
        return n_pinned;
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings, size_t pin_mib) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

#ifdef __linux__
        // v2 parity: ggml-cuda's host registration gate defaults to off on Linux; the Ashlar
        // blob path needs cudaHostRegisterMapped for 1-DMA in-graph fills. Unless the user
        // explicitly disabled it, enable the gate before the first registration call.
        setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
#endif

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        struct pin_range {
            size_t size;
            size_t map_idx;
            size_t file_off;
        };
        std::map<void *, pin_range> ranges;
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
                pinned_ranges.emplace_back((uintptr_t) t->data, (uintptr_t) t->data + it->second.size);
                pinned_bytes += it->second.size;
                continue;
            }
            // Strided 3D Ashlar blob views share one contiguous [gate|up|down] or [up|down] slab per layer:
            // pin the full ne[2] * nb[2] range so the last expert's trailing projections are included.
            const size_t raw_bytes = ggml_nbytes(t);
            const size_t strided_bytes = (t->ne[2] > 0 && t->nb[2] > (size_t) t->ne[1] * t->nb[1])
                ? (size_t) t->ne[2] * t->nb[2]
                : raw_bytes;
            const size_t size = std::max(raw_bytes, strided_bytes);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (size_t mi = 0; mi < mappings.size(); ++mi) {
                const auto & m = mappings[mi];
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, pin_range{ size, mi, (size_t) (ptr - base) }).second) {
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
        // pin_mib > 0 caps the budget absolutely (MiB); 0 keeps the mainline half of the RAM minus 4 GiB
        size_t budget       = pin_mib > 0 ? (pin_mib > SIZE_MAX/(1024*1024) ? SIZE_MAX : pin_mib*1024*1024)
                           : (ram_total/2 > margin ? ram_total/2 - margin : 0);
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

#ifdef __linux__
        std::vector<int> map_fds(mappings.size(), -1);
        auto close_fds = [&]() {
            for (int fd : map_fds) {
                if (fd >= 0) {
                    close(fd);
                }
            }
        };
#endif

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, r] : ranges) {
            const size_t size = r.size;
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
#ifdef __linux__
            // Ashlar 1-DMA blobs are mapped PROT_READ | PROT_WRITE | MAP_PRIVATE so NVIDIA Linux
            // cudaHostRegister succeeds, which CoW-copies each page into pinned anonymous RAM and
            // leaves a duplicate clean copy in the OS page cache. Drop the clean page-cache pages
            // per layer right after pinning so RAM stays ~1x instead of peaking at ~2x.
            // For MAP_SHARED mappings, POSIX_FADV_DONTNEED safely skips mapped/pinned pages.
            if (map_fds[r.map_idx] < 0 && !mappings[r.map_idx].path.empty()) {
                map_fds[r.map_idx] = open(mappings[r.map_idx].path.c_str(), O_RDONLY);
            }
            if (map_fds[r.map_idx] >= 0) {
                (void) posix_fadvise(map_fds[r.map_idx], (off_t) r.file_off, (off_t) size, POSIX_FADV_DONTNEED);
            }
#endif
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            pinned_ranges.emplace_back((uintptr_t) ptr, (uintptr_t) ptr + size);
            n_pinned += size;
        }
#ifdef __linux__
        close_fds();
#endif
        tab.total_bytes += n_pinned;
        pinned_bytes    += n_pinned;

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
    // the group that a device caches in its compute buffer
    struct borrowed {
        struct bank_slice {
            size_t  offset;  // byte offset from chunk 0 base
            size_t  stride;  // bytes per slot
            int32_t n_slots; // active slots (tail n_zero+1 slots follow)
        };

        int32_t ig = -1; // -1 if none

        // where the banks were when last filled, no buffer if they must be filled again
        ggml_backend_buffer_t buf      = nullptr;
        const void *          data     = nullptr;
        size_t                buf_size = 0;

        // high-water-mark partial preservation state for top-of-buffer borrowed banks
        size_t                  bank_offset     = 0;
        std::vector<bank_slice> slices;
        int32_t                 clobbered_slots = 0;     // slots [0 .. clobbered_slots) overwritten by prefill
        bool                    clobbered_zero  = false; // tail zero/padding slots overwritten
        ggml_context_ptr        ctx_views;               // persistent tensor headers pointing into buf for prefill D2D hits
        std::vector<ggml_tensor *> view_banks;

        // telemetry
        int64_t n_preserve_full    = 0; // prefill graphs that preserved 100% of borrowed slots
        int64_t n_preserve_partial = 0; // prefill graphs that preserved a subset of borrowed slots
        int64_t n_clobber_full     = 0; // prefill graphs that clobbered all borrowed slots
        int64_t slots_preserved    = 0; // total surviving slots carried across prefills
        int64_t slots_evicted      = 0; // total slots evicted by partial/full prefills

        // size of the experts that the banks hold, without allocations: of those that a load would hold (see borrow)
        size_t n_bytes = 0;
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // strided (Ashlar blob bank view) -> compact device copy, from the backend (nullptr if it cannot)
        using copy_2d_fn = void (*)(ggml_backend_t backend, ggml_tensor * dst, size_t dst_off, size_t dst_pitch,
            const ggml_tensor * src, size_t src_off, size_t src_pitch, size_t width, size_t count, bool is_d2d);
        copy_2d_fn copy_2d = nullptr;

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t  buf_size      = 0;
        size_t  buf_size_full = 0;
        int64_t reserve_mib   = 0;

        borrowed borrow;
        int64_t  n_fill = 0; // times the borrowed banks were filled
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        // Ashlar 1-DMA contiguous expert blob bank (when host experts are strided views in model.experts.blobs)
        bool                is_blob    = false;
        size_t              blob_bytes = 0;
        std::vector<size_t> blob_sub_offs;
        ggml_tensor       * blob_bank  = nullptr;
        int32_t             n_pinned   = 0; // 0 = all experts pinned (or unpinned group); >0 = prefix [0..n_pinned) pinned per layer
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t  host_bytes   = 0;
        int32_t n_slots      = 0;
        int32_t n_slots_full = 0;
        bool    had_in_graph = false;
        moe_cache_lru lru;
        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get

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
            ggml_tensor * carry    = nullptr; // I32 [n_layer] layer::cpu_acc, if the device leaves misses to the host part
            ggml_tensor * fill_buf = nullptr; // I32 [2*n_log, n_layer] persistent per-layer fill list for delayed async promotions
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    delayed    = false; // 1-step-delayed async promotions active on this group
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses (or promotions when delayed) of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // canonical physical layer index (deduplicates looped virtual layers)
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<std::array<bool,  LLAMA_MOE_CACHE_SCALE_COUNT>> has_scalar_scale;
        std::vector<std::array<float, LLAMA_MOE_CACHE_SCALE_COUNT>> scalar_scale_val;
    };

    struct binding {
        int32_t id;           // device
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

    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group
    float    admit_crf = 1.25f; // minimum CRF after use() to promote a miss to VRAM when full (0 = disabled)
    bool     borrow_preserve = true; // place borrowed banks at top of compute buffer & preserve slots above prefill HWM
    bool     delayed_promote = false; // opt-in: compute decode misses on CPU now, promote hot misses asynchronously on copy stream
    int32_t  delayed_max_promote = 4; // max async promotions per layer per step (0 = unlimited)
    int      skip_misses_mode = 0;    // 0 = disabled, 1 = skip misses + async delayed promote, 2 = static skip misses (MTP drafters)

    // the CPU share of the lookups within the graph: the device copies the misses that it leaves to the host, the selected experts and
    // the input of the layer to host memory and calls serve() (see ggml_internal_host_call), which computes these misses from the host experts
    // while the device computes the other experts. The device adds the result after both (see ggml_internal_host_add)
    struct host_part {
        // the CPU part of a layer for a number of tokens: the expert chain of the split path, from and to the host memory
        struct part {
            impl * cache = nullptr;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf; // memory of its nodes, if they do not fit in the scratch memory
            ggml_cgraph * graph = nullptr;
            int64_t n_ids    = 0;
            int64_t n_result = 0;
            llama_moe_mxfp4_spec mxfp4;
            bool use_mxfp4_fast = false;
        };

        bool    ok = false;
        int32_t id = -1; // device

        ggml_backend_buffer_ptr buf;     // host memory of the device: the count, the arguments of the call, the result
        ggml_backend_buffer_ptr buf_cpu; // the same memory, for the tensors of the parts
        uint8_t * base       = nullptr;  // nullptr if the graphs are only measured
        size_t    size       = 0;
        size_t    off_result = 0;

        // serve() runs on the thread that computes the graph or waits for it, with a CPU backend of its own
        // (if that thread does not come in time, on a thread of the device backend)
        ggml_backend_ptr  backend;
        ggml_threadpool_t threadpool   = nullptr;
        int32_t           n_threads    = 0; // of the CPU backend
        int32_t           n_threads_tp = 0; // of the threadpool
        std::atomic<int32_t> n_threads_next{1}; // of the context, for the next graph
        decltype(ggml_threadpool_new)             * threadpool_new  = nullptr;
        decltype(ggml_threadpool_free)            * threadpool_free = nullptr;
        decltype(ggml_backend_cpu_set_threadpool) * set_threadpool  = nullptr;
        ggml_backend_set_n_threads_t                set_n_threads   = nullptr;

        std::vector<std::unique_ptr<part>>   parts;   // [n_layer*max_in_graph]
        std::vector<ggml_backend_buffer_ptr> scratch; // [max_in_graph] memory of the nodes of the parts, one part is computed at a time

        std::atomic<size_t> n_cpu{0}; // misses computed since the last download
        std::atomic<bool>   failed{false};
        llama_moe_mxfp4_pool mxfp4_pool;
        bool                 mxfp4_logged = false;
    } hp;

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_stager stager;
    std::vector<moe_cache_stager::range> staged_uploads;
    moe_cache_pins pins;
    std::vector<uint8_t> staging; // see read_upload

    bool is_host_pinned_range(ggml_backend_t backend, const ggml_tensor * w, size_t offset, size_t size) const {
        if (w == nullptr || w->data == nullptr || size == 0) {
            return false;
        }
        if (pins.has_range((const uint8_t *) w->data + offset, size)) {
            return true;
        }
        if (w->buffer != nullptr) {
            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (buft_host != nullptr && ggml_backend_buffer_get_type(w->buffer) == buft_host) {
                return true;
            }
        }
        return false;
    }

    bool is_host_pinned(ggml_backend_t backend, const ggml_tensor * w) const {
        if (w == nullptr) {
            return false;
        }
        if (pins.has(w)) {
            return true;
        }
        if (w->buffer != nullptr) {
            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (buft_host != nullptr && ggml_backend_buffer_get_type(w->buffer) == buft_host) {
                return true;
            }
        }
        return false;
    }

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // reusable scratch buffers for sample_map() (avoids per-poll heap allocations)
    struct sample_map_item {
        uint8_t tier;
        uint8_t heat;
        uint8_t miss;
    };
    mutable std::vector<sample_map_item> sample_scratch_all;
    mutable std::vector<int32_t>         sample_scratch_map;
    mutable std::vector<float>           sample_scratch_crf;
    mutable std::vector<int64_t>         sample_scratch_last_use;
    mutable std::vector<int64_t>         sample_scratch_clock;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // the banks of the borrowed groups in a graph, see build_borrow
    struct borrow_input : public llm_graph_input_i {
        struct device_banks {
            ggml_tensor * blob_bank = nullptr;
            std::vector<ggml_tensor *> banks; // empty if the graph does not keep them
            std::vector<llama_moe_cache_scales> scale_banks;
        };

        borrow_input(impl * cache, ggml_backend_sched_t sched) : cache(cache), sched(sched), devs(cache->devices.size()) {}

        // before the inputs of the lookups (see input), so that they upload the state of the banks filled again
        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->borrow_prepare(*this);
        }

        // the borrowed groups do not change after the first llama_context::sched_reserve
        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        ggml_backend_sched_t sched = nullptr;
        std::vector<device_banks> devs;
    };

    bool warmup_done = false; // set once, so re-reserves do not refill the cache

    uint32_t borrow_n_tokens = 0; // the graphs of ubatches up to this size keep the banks
    // the banks of the graph being built: build_borrow sets it at the start of each graph, read it only until that graph is reset
    const borrow_input * borrow_build = nullptr;
    bool borrow_warned = false; // the banks moved between small ubatches

    int32_t n_layer_main = 0; // without the nextn layers
    size_t pin_mib = 0; // absolute pin budget in MiB, 0 = mainline half of the RAM minus 4 GiB
    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t pin_mib) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            n_layer_main((int32_t) model.hparams.n_layer()), pin_mib(pin_mib) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[i]))) {
                    d.copy_2d = (device::copy_2d_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ashlar_copy_2d_async");
                }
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

        // the largest ubatch that no device offloads from the host experts
        borrow_n_tokens = (uint32_t) max_batch;
        while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
            borrow_n_tokens--;
        }

        // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop)
        struct physical_owner {
            int32_t il;
            int32_t id;
            std::vector<ggml_tensor *> experts;
            std::vector<llama_moe_cache_scales> scales;
        };
        std::unordered_map<const ggml_tensor *, std::vector<physical_owner>> phys_owners;

        // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                continue;
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * scale = scales[ip][k];
                    if (scale != nullptr) {
                        GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                        if (ggml_nelements(scale) > 1) {
                            GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                        (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(scale) / experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }

            auto & owners = phys_owners[experts[0]];
            const auto it_owner = std::find_if(owners.begin(), owners.end(), [&](const physical_owner & owner) {
                return owner.id == id && owner.experts == experts && owner.scales == scales;
            });
            if (it_owner != owners.end()) {
                layers[il].phys_il = it_owner->il;
                continue;
            }

            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }

            layers[il].phys_il = (int32_t) il;
            owners.push_back({ (int32_t) il, id, experts, scales });
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) +
                    (scale_rows[ip][0] + scale_rows[ip][1]) * experts[ip]->ne[2] * sizeof(float);
                it->host_bytes += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
            return;
        }

        // Detect Ashlar strided expert blob layout per group for 1-DMA uploads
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

        // Recompute true per-group and per-device host_bytes (avoiding N-way overcount on strided Ashlar views)
        if (std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.is_blob; })) {
            for (device & d : devices) {
                d.host_bytes = 0;
            }
            for (group & g : groups) {
                const size_t n_exp = (size_t) g.ref[0]->ne[2];
                size_t per_layer = 0;
                if (g.is_blob) {
                    per_layer = g.blob_bytes * n_exp;
                } else {
                    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                        per_layer += ggml_nbytes(g.ref[ip]);
                    }
                }
                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                    per_layer += (g.scale_rows[ip][0] + g.scale_rows[ip][1]) * n_exp * sizeof(float);
                }
                g.host_bytes = per_layer * g.layers.size();
                devices[g.id].host_bytes += g.host_bytes;
            }
        }

        // the CPU share reads the data of the host experts, n_zero is the same for all groups
        if (!std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            if (this->cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: some experts are not in host memory, the CPU share of the misses is disabled\n", __func__);
            }
            this->cpu_share = 0.0f;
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
        if (const char * env_admit = getenv("LLAMA_MOE_CACHE_ADMIT_CRF"); env_admit != nullptr && *env_admit != '\0') {
            admit_crf = std::max(0.0f, std::strtof(env_admit, nullptr));
        }
        if (const char * env_bp = getenv("LLAMA_MOE_CACHE_BORROW_PRESERVE"); env_bp != nullptr && *env_bp != '\0') {
            borrow_preserve = atoi(env_bp) != 0;
        }
        if (const char * env_dp = getenv("LLAMA_MOE_CACHE_DELAYED_PROMOTE"); env_dp != nullptr && *env_dp != '\0') {
            delayed_promote = atoi(env_dp) != 0;
        }
        if (const char * env_dmp = getenv("LLAMA_MOE_CACHE_DELAYED_MAX_PROMOTE"); env_dmp != nullptr && *env_dmp != '\0') {
            delayed_max_promote = std::clamp(atoi(env_dmp), 0, 255);
        }
        if (cpu_share > 0.0f && admit_crf > 0.0f) {
            LLAMA_LOG_INFO("%s: CRF admission gate active (min_admit_crf = %.2f)\n", __func__, admit_crf);
        }
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with Hadamard-folded experts,
        // and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        bool in_graph = trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        // Pin mmap'd host experts BEFORE VRAM slot allocation so partial pinning can either:
        //  (1) prefix-pin [0..n_pinned) of every layer in Ashlar blob groups (when permuted or LLAMA_MOE_CACHE_PREFIX_PIN=1),
        //      keeping ALL layers in-graph with unpinned misses routed to the CPU pool, OR
        //  (2) split mixed pinned/unpinned layers into two groups so every pinned layer stays in-graph + AVX-512 CPU pool.
        std::vector<llama_model::mapping> mappings;
        size_t mem_before   = 0;
        size_t newly_pinned = 0;
        if (!no_alloc) {
            mappings   = model.get_mappings();
            mem_before = llama_moe_cache_mem_available();

            const char * env_prefix = getenv("LLAMA_MOE_CACHE_PREFIX_PIN");
            const bool want_prefix = (env_prefix != nullptr && *env_prefix != '\0')
                ? (atoi(env_prefix) != 0)
                : model.ashlar_experts_permuted;

            std::vector<bool> group_prefix_pinned(groups.size(), false);
            if (want_prefix && in_graph && cpu_share > 0.0f) {
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    group & g = groups[ig];
                    if (!g.host || !g.is_blob || (g.blob_bytes % 4096) != 0 || g.layers.empty()) {
                        continue;
                    }
                    if (std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                        continue;
                    }
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                    std::vector<const ggml_tensor *> w0s;
                    w0s.reserve(g.layers.size());
                    for (int32_t il : g.layers) {
                        auto exps = llama_moe_cache_layer_experts(model.layers[il]);
                        if (!exps.empty()) {
                            w0s.push_back(exps[0]);
                        }
                    }
                    if (w0s.size() != g.layers.size()) {
                        continue;
                    }
                    int32_t k_pin = 0;
                    const size_t np = pins.pin_prefix(model, reg, w0s, mappings, pin_mib, g.blob_bytes, (int32_t) g.ref[0]->ne[2], n_expert_used, k_pin);
                    if (k_pin > 0) {
                        newly_pinned += np;
                        g.n_pinned = k_pin;
                        group_prefix_pinned[ig] = true;
                    }
                }
            }

            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (!g.host || group_prefix_pinned[ig]) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    auto exps = llama_moe_cache_layer_experts(model.layers[il]);
                    if (g.is_blob && !exps.empty()) {
                        experts.push_back(exps[0]);
                    } else {
                        experts.insert(experts.end(), exps.begin(), exps.end());
                    }
                }
            }
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings, pin_mib);
            }

            // Split any full-layer group that is partially pinned into pinned + unpinned groups
            // so the pinned layers keep in-graph lookup/fill, CUDA graphs, and the AVX-512 CPU pool.
            const size_t n_orig_groups = groups.size();
            for (size_t ig = 0; ig < n_orig_groups; ++ig) {
                if (groups[ig].n_pinned > 0 || !groups[ig].host || groups[ig].layers.size() < 2) {
                    continue;
                }
                std::vector<int32_t> pin_layers;
                std::vector<int32_t> unpin_layers;
                for (int32_t il : groups[ig].layers) {
                    auto exps = llama_moe_cache_layer_experts(model.layers[il]);
                    const bool all_pinned = !exps.empty() && std::all_of(exps.begin(), exps.end(), [&](const ggml_tensor * t) {
                        return pins.has(t);
                    });
                    if (all_pinned) {
                        pin_layers.push_back(il);
                    } else {
                        unpin_layers.push_back(il);
                    }
                }
                if (pin_layers.empty() || unpin_layers.empty()) {
                    continue;
                }
                const size_t total_l = groups[ig].layers.size();
                const size_t total_hb = groups[ig].host_bytes;
                const size_t per_l_hb = total_hb / total_l;

                group gu;
                gu.id            = groups[ig].id;
                gu.ref           = groups[ig].ref;
                gu.layers        = std::move(unpin_layers);
                gu.is_blob       = groups[ig].is_blob;
                gu.blob_bytes    = groups[ig].blob_bytes;
                gu.blob_sub_offs = groups[ig].blob_sub_offs;
                gu.scale_rows    = groups[ig].scale_rows;
                gu.host          = groups[ig].host;
                gu.host_bytes    = per_l_hb * gu.layers.size();
                gu.n_scalar      = groups[ig].n_scalar * gu.layers.size() / total_l;

                groups[ig].layers     = std::move(pin_layers);
                groups[ig].host_bytes = total_hb - gu.host_bytes;
                groups[ig].n_scalar  -= gu.n_scalar;

                LLAMA_LOG_INFO("%s: split partially pinned group %zu -> %zu pinned layers (in-graph) + %zu unpinned layers\n",
                    __func__, ig, groups[ig].layers.size(), gu.layers.size());
                groups.push_back(std::move(gu));
            }
        }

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
                if (!g.host) {
                    throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
                }
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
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
                l.scales.resize(l.experts.size());
                l.has_scalar_scale.assign(l.experts.size(), {false, false});
                l.scalar_scale_val.assign(l.experts.size(), {1.0f, 1.0f});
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
                                l.has_scalar_scale[ip][k] = true;
                                if (!no_alloc) {
                                    ggml_backend_tensor_get(scale, &l.scalar_scale_val[ip][k], 0, sizeof(float));
                                }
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
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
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
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (const group & g : groups) {
                set_unit_input_scales(g);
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
        }

        // with a CPU share, the device leaves misses to the host part
        if (in_graph && n_zero > 0) {
            in_graph = init_host_part(no_alloc);
        }

        // Alias virtual loop layers to their canonical physical layer's slot maps
        // (also with no_alloc, so --fit measures looped layers as cached)
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig >= 0) {
                layers[il].ig            = layers[pil].ig;
                layers[il].slot_map      = layers[pil].slot_map;
                layers[il].slot_map_cpu  = layers[pil].slot_map_cpu;
                layers[il].cpu_map       = layers[pil].cpu_map;
            }
        }

        if (!no_alloc) {
            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                if (l.ig >= 0 && groups[l.ig].is_blob && !l.experts.empty()) {
                    const group & g = groups[l.ig];
                    const ggml_tensor * t = l.experts[0];
                    if (!ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const size_t full_span = (size_t) t->ne[2] * g.blob_bytes;
                    if (pins.has_range(t->data, full_span)) {
                        continue;
                    }
                    const size_t pin_span = (g.n_pinned > 0 && g.n_pinned < t->ne[2]) ? (size_t) g.n_pinned * g.blob_bytes : 0;
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + full_span <= (const uint8_t *) m.addr + m.size) {
                            mapped += (full_span - pin_span);
                            break;
                        }
                    }
                    continue;
                }
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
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
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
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

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            // the fill within the graph reads the data of the host experts
            if (!in_graph || !g.host || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            init_dev((int32_t) ig, no_alloc);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
            d.buf_size_full = d.buf_size;
            d.reserve_mib   = 0;
        }
        for (group & g : groups) {
            g.n_slots_full = g.n_slots;
            g.had_in_graph = g.dev.ok;
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)%s\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used), g.is_blob ? " [Ashlar 1-DMA]" : "");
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

    ~impl() {
        // the device is done after the downloads, also with the calls of serve()
        for (group & g : groups) {
            download(g);
        }
        hp.backend.reset();
        if (hp.threadpool != nullptr) {
            hp.threadpool_free(hp.threadpool);
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    // share: once the cache is full, the device leaves the CPU share of the misses to the host as moe_cache_lru::plan does: they get zero slots,
    //        are in neither of the two planes of slots, and one more plane has these experts, -1 for the others
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share = false,
            ggml_tensor * fill_out = nullptr, int32_t flags = 0) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay,
            share ? g.dev.carry : nullptr, fill_out };
        const int n_args = fill_out != nullptr ? 9 : (share ? 8 : 7);
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), share ? 5 : 4, 1, 1, args, n_args, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        if (share || flags != 0) {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) cpu_share_q;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = g.n_pinned;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) std::lround(admit_crf * 1000.0f);
            res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = flags;
        }
        return res;
    }

    // the device copies the misses left to the host, the selected experts and the input of the experts to the host memory, then calls serve() for p
    // the result is the number of experts of host_ids, a node that takes it follows the return of serve()
    ggml_tensor * build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, const host_part::part * p) const {
        ggml_tensor * args[] = { host_ids, selected, input };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        const int64_t addr[3] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) &serve_fn : 0, (intptr_t) p };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        return res;
    }

    // experts plus the rows of the experts of host_ids that serve() left in the host memory, in place
    // the other arguments of the call are passed along, so that they are not overwritten before serve() has them
    ggml_tensor * build_host_add(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { ticket, host_ids, selected, input };
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        const int64_t addr = hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }

    // the host memory and the CPU backend of the host part, if the cached layers are on one device that calls serve(): one call at a time
    bool init_host_part(bool no_alloc) {
        int32_t id = -1;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            if (id >= 0 && g.id != id) {
                return false;
            }
            id = g.id;
        }
        if (id < 0) {
            return false;
        }
        ggml_backend_t backend = devices[id].backend;
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        if (buft_host == nullptr || cpu_reg == nullptr) {
            return false;
        }
        hp.threadpool_new  = (decltype(ggml_threadpool_new) *)             ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
        hp.threadpool_free = (decltype(ggml_threadpool_free) *)            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
        hp.set_threadpool  = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
        hp.set_n_threads   = (ggml_backend_set_n_threads_t)                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
        if (hp.threadpool_new == nullptr || hp.threadpool_free == nullptr || hp.set_threadpool == nullptr || hp.set_n_threads == nullptr) {
            return false;
        }

        int64_t n_in  = 0;
        int64_t n_out = 0;
        for (const layer & l : layers) {
            if (l.ig >= 0) {
                n_in  = std::max(n_in,  l.experts.front()->ne[0]);
                n_out = std::max(n_out, l.experts.back()->ne[1]);
            }
        }

        // the count, then from byte 64 on the misses left to the host, the selected experts and the input of a layer, then the result
        const size_t size_ids = GGML_PAD(n_expert_used*max_in_graph*sizeof(int32_t), 64);
        hp.off_result = 64 + 2*size_ids + GGML_PAD(n_in*max_in_graph*sizeof(float), 64);
        hp.size       = hp.off_result + GGML_PAD(n_out*n_expert_used*max_in_graph*sizeof(float), 64);

        if (!no_alloc) {
            hp.buf.reset(ggml_backend_buft_alloc_buffer(buft_host, hp.size));
            hp.backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
            if (!hp.buf || !hp.backend) {
                hp.buf.reset();
                hp.backend.reset();
                return false;
            }
            hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
            memset(hp.base, 0, hp.size);
            hp.buf_cpu.reset(ggml_backend_cpu_buffer_from_ptr(hp.base, hp.size));
        }

        // the device must run the two ops with this host memory
        ggml_init_params params = {
            /*.mem_size   =*/ 8*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * ids     = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
        ggml_tensor * input   = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, 1) : nullptr;
        ggml_tensor * experts = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_out, n_expert_used, 1) : nullptr;
        ggml_tensor * call    = ctx ? build_host_call(ctx.get(), ids, ids, input, nullptr) : nullptr;
        if (!ctx || !ggml_backend_supports_op(backend, call) || !ggml_backend_supports_op(backend, build_host_add(ctx.get(), experts, call, ids, ids, input))) {
            hp.buf_cpu.reset();
            hp.buf.reset();
            hp.backend.reset();
            hp.base = nullptr;
            return false;
        }

        hp.parts.resize(layers.size()*max_in_graph);
        hp.scratch.resize(max_in_graph);
        hp.id = id;
        hp.ok = true;
        return true;
    }

    // the threads of the context for a graph of n_tokens tokens, as llama_context::graph_compute picks them
    static int32_t host_threads(const llama_cparams & cparams, int64_t n_tokens) {
        return std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads);
    }

    // true if these threads leave CPUs to the device backend, which spins on one of its threads while it waits for serve():
    // with all the CPUs in use by the threads of the context, that thread would slow them down a lot
    static bool host_threads_spare(const llama_cparams & cparams, int64_t n_tokens) {
        return host_threads(cparams, n_tokens) + 2 <= (int32_t) std::thread::hardware_concurrency();
    }

    // the CPU part of layer il for the tokens of selected: the chain that build gives for the experts of the host, copied once
    // its inputs are the arguments of the call in the host memory, and its result is where the device reads it
    // nullptr if the chain reads a tensor that is not in host memory
    const host_part::part * get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
            llama_moe_cache_build_experts_t build, void * user_data) {
        const int64_t n_tokens = selected->ne[1];
        GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_in_graph);
        auto & res = hp.parts[il*max_in_graph + n_tokens - 1];
        if (res) {
            return res->graph != nullptr ? res.get() : nullptr;
        }
        res = std::make_unique<host_part::part>();

        // placeholders for the arguments, in the order of build_host_call
        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_sel   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_input = ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, input->ne);
        ggml_tensor * t_res   = build(t_input, t_sel, t_ids, false, user_data);

        // the nodes of the chain
        std::unordered_set<const ggml_tensor *> seen;
        std::vector<const ggml_tensor *> stack = { t_res };
        while (!stack.empty()) {
            const ggml_tensor * t = stack.back();
            stack.pop_back();
            if (t == nullptr || !seen.insert(t).second) {
                continue;
            }
            stack.push_back(t->view_src);
            stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
        }
        const size_t n_nodes = seen.size() + 4;

        ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx = ctx_ptr.get();
        if (ctx == nullptr) {
            return nullptr;
        }

        std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
        size_t offset = 64;
        for (ggml_tensor * t : { t_ids, t_sel, t_input }) {
            ggml_tensor * arg = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
            if (offset + ggml_nbytes(arg) > hp.off_result || ggml_backend_tensor_alloc(hp.buf_cpu.get(), arg, hp.base + offset) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            offset += GGML_PAD(ggml_nbytes(arg), 64);
            map[t] = arg;
        }

        ggml_tensor * out = llama_moe_cache_copy_graph(ctx, t_res, map);
        if (out == nullptr || out->type != GGML_TYPE_F32 || out->view_src != nullptr || !ggml_is_contiguous(out) || ggml_nrows(out) != ggml_nelements(selected) ||
                hp.off_result + ggml_nbytes(out) > hp.size || ggml_backend_tensor_alloc(hp.buf_cpu.get(), out, hp.base + hp.off_result) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(graph, out);

        // the other nodes share the scratch memory of the parts for this number of tokens
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data == nullptr && t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }
        ggml_backend_buffer_t buf = hp.scratch[n_tokens - 1].get();
        if (size > 0 && (buf == nullptr || ggml_backend_buffer_get_size(buf) < size)) {
            ggml_backend_buffer_ptr & own = buf == nullptr ? hp.scratch[n_tokens - 1] : res->buf;
            own.reset(ggml_backend_buft_alloc_buffer(buft, size));
            buf = own.get();
            if (buf == nullptr) {
                return nullptr;
            }
        }
        size_t used = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data != nullptr) {
                continue;
            }
            if (t->view_src != nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
            } else {
                if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) ggml_backend_buffer_get_base(buf) + used) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
                used += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }

        res->cache    = this;
        res->ctx      = std::move(ctx_ptr);
        res->n_ids    = ggml_nelements(selected);
        res->n_result = ggml_nelements(out);
        res->graph    = graph;

        // Detect 2-matrix MXFP4 MoE (up -> [relu_clamp] -> relu -> sqr -> down) for the AVX-512 VNNI fast pool
        if (llama_moe_mxfp4_pool::supported() && n_tokens >= 1 && n_tokens <= 8 &&
                t_input->ne[1] == 1 && out->op == GGML_OP_MUL_MAT_ID &&
                out->src[0] != nullptr && out->src[0]->type == GGML_TYPE_MXFP4 &&
                out->src[1] != nullptr && out->src[2] == map[t_ids]) {
            const ggml_tensor * w_down = out->src[0];
            const ggml_tensor * act    = out->src[1];
            const ggml_tensor * up_node = nullptr;
            float relu_clamp = 0.0f;

            if (act->op == GGML_OP_SQR && act->src[0] != nullptr) {
                const ggml_tensor * relu_node = act->src[0];
                if (relu_node->op == GGML_OP_UNARY && ggml_get_unary_op(relu_node) == GGML_UNARY_OP_RELU && relu_node->src[0] != nullptr) {
                    const ggml_tensor * pre = relu_node->src[0];
                    if (pre->op == GGML_OP_SCALE && pre->src[0] != nullptr &&
                            pre->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(pre->src[0]) == GGML_UNARY_OP_TANH &&
                            pre->src[0]->src[0] != nullptr && pre->src[0]->src[0]->op == GGML_OP_SCALE &&
                            pre->src[0]->src[0]->src[0] != nullptr) {
                        std::memcpy(&relu_clamp, pre->op_params, sizeof(float));
                        up_node = pre->src[0]->src[0]->src[0];
                    } else {
                        up_node = pre;
                    }
                }
            }

            if (up_node != nullptr && up_node->op == GGML_OP_MUL_MAT_ID &&
                    up_node->src[0] != nullptr && up_node->src[0]->type == GGML_TYPE_MXFP4 &&
                    up_node->src[1] == map[t_input] && up_node->src[2] == map[t_ids]) {
                const ggml_tensor * w_up = up_node->src[0];
                const int64_t n_in  = w_up->ne[0];
                const int64_t n_ff  = w_up->ne[1];
                const int64_t n_out = w_down->ne[1];
                if (w_down->ne[0] == n_ff && n_in <= 16384 && n_ff <= 16384 &&
                        n_in % 64 == 0 && n_ff % 64 == 0 && n_out % 32 == 0) {
                    res->mxfp4.w_up       = w_up;
                    res->mxfp4.w_down     = w_down;
                    res->mxfp4.input      = (const float *) map[t_input]->data;
                    res->mxfp4.ids        = (const int32_t *) map[t_ids]->data;
                    res->mxfp4.output     = (float *) out->data;
                    res->mxfp4.n_in       = (int32_t) n_in;
                    res->mxfp4.n_ff       = (int32_t) n_ff;
                    res->mxfp4.n_out      = (int32_t) n_out;
                    res->mxfp4.n_used     = (int32_t) selected->ne[0];
                    res->mxfp4.n_tokens   = (int32_t) n_tokens;
                    res->mxfp4.relu_clamp = relu_clamp;
                    res->use_mxfp4_fast   = true;
                    if (!hp.mxfp4_logged) {
                        hp.mxfp4_logged = true;
                        LLAMA_LOG_INFO("llama_moe_cache: AVX-512 MXFP4 fast CPU pool active (n_in=%d, n_ff=%d, n_out=%d, relu_clamp=%.1f)\n",
                            (int) n_in, (int) n_ff, (int) n_out, relu_clamp);
                    }
                }
            }
        }
        return res.get();
    }

    // called by the device backend for a build_host_call
    static void serve_fn(void * user) {
        const host_part::part * p = (const host_part::part *) user;
        p->cache->serve(*p);
    }

    void serve(const host_part::part & p) {
        int32_t count;
        memcpy(&count, hp.base, sizeof(count));
        if (count == 0) {
            return;
        }

        // the misses, each counts once
        const int32_t * host_ids = (const int32_t *) (hp.base + 64);
        size_t n_miss = 0;
        for (int64_t i = 0; i < p.n_ids; ++i) {
            n_miss += host_ids[i] >= 0 && std::find(host_ids, host_ids + i, host_ids[i]) == host_ids + i;
        }
        hp.n_cpu.fetch_add(n_miss);

        const int32_t n_threads = hp.n_threads_next.load();
        if (p.use_mxfp4_fast) {
            hp.mxfp4_pool.run(p.mxfp4, n_threads);
            return;
        }
        if (n_threads != hp.n_threads) {
            if (n_threads > hp.n_threads_tp) {
                ggml_threadpool_t old = hp.threadpool;
                ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
                hp.threadpool   = hp.threadpool_new(&tpp);
                hp.n_threads_tp = n_threads;
                hp.set_threadpool(hp.backend.get(), hp.threadpool);
                if (old != nullptr) {
                    hp.threadpool_free(old);
                }
            }
            hp.set_n_threads(hp.backend.get(), n_threads);
            hp.n_threads = n_threads;
        }

        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
            // the device adds the result in any case
            if (!hp.failed.exchange(true)) {
                LLAMA_LOG_ERROR("%s: failed to compute the CPU share of the MoE cache, the results are invalid\n", __func__);
            }
            float * result = (float *) (hp.base + hp.off_result);
            std::fill(result, result + p.n_result, NAN);
        }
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
    // the result is fills, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * fills,
            ggml_tensor * dep_assign = nullptr, int32_t stream_idx = 0) const {
        ggml_tensor * args[] = { cached, dep_assign };
        ggml_tensor * res = ggml_custom_inplace(ctx, fills, args, dep_assign != nullptr ? 2 : 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = stream_idx;
        return res;
    }

    // Ashlar 1-DMA variant: copies one contiguous expert blob per miss from pinned host memory
    // into a 2D [blob_bytes, n_slots_total] view of blob_bank (dim = 1 -> row_size = blob_bytes).
    ggml_tensor * build_fill_blob(ggml_context * ctx, const group & g, const ggml_tensor * w0, ggml_tensor * blob_bank, ggml_tensor * fills,
            ggml_tensor * dep_assign = nullptr, int32_t stream_idx = 0) const {
        const int64_t n_total = blob_bank->ne[0] / (int64_t) g.blob_bytes;
        ggml_tensor * bank_2d = ggml_view_2d(ctx, blob_bank, (int64_t) g.blob_bytes, n_total, g.blob_bytes, 0);
        ggml_tensor * args[] = { bank_2d, dep_assign };
        ggml_tensor * res = ggml_custom_inplace(ctx, fills, args, dep_assign != nullptr ? 2 : 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w0->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1; // dim 1 = expert slot index, nb[1] = blob_bytes
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = stream_idx;
        return res;
    }

    static ggml_context_ptr init_ctx(size_t n_tensors) {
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
    }

    // the state of group ig on the device, if the device can look up and fill the group within the graph
    void init_dev(int32_t ig, bool no_alloc) {
        group & g = groups[ig];
        const int64_t n_expert = g.ref[0]->ne[2];
        const int64_t n_layer  = layers.size();
        const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
        ggml_context * ctx = (g.dev.ctx = init_ctx(8)).get();
        g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
        g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
        g.dev.fill_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2*n_log, n_layer);
        for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" }, { g.dev.fill_buf, "fill_buf" } }) {
            ggml_format_name(t, "moe_cache.%d.%s", ig, name);
        }
        if (hp.ok) {
            g.dev.carry = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer);
            ggml_format_name(g.dev.carry, "moe_cache.%d.carry", ig);
        }
        if (!supports_in_graph(g)) {
            g.dev = {};
            return;
        }
        bool has_looped = false;
        for (int32_t il : g.layers) {
            if (layers[il].phys_il >= 0 && layers[il].phys_il != il) {
                has_looped = true;
                break;
            }
        }
        device & d = devices[g.id];
        g.dev.buf     = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
        g.dev.ok      = true;
        g.dev.delayed = delayed_promote && g.dev.carry != nullptr && n_zero >= n_expert_used && !has_looped;
        if (no_alloc) {
            d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
        } else {
            ggml_backend_buffer_clear(g.dev.buf.get(), 0);
            d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
            const std::vector<float> tables = moe_cache_lru::device_tables();
            ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
        }
        ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // the largest ubatch that lookup_in_graph accepts: a borrowed group needs its banks, and each selected expert needs a slot
        int64_t n_max = is_borrowed(ig) ? std::min<int64_t>(max_in_graph, borrow_n_tokens) : max_in_graph;
        if (g.n_slots < n_expert) {
            n_max = std::min<int64_t>(n_max, g.n_slots/n_expert_used);
        }
        LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph%s%s\n", __func__, g.layers.size(), (int) n_max,
            g.dev.carry != nullptr ? ", the CPU computes its share of the misses while the graph runs if the threads leave 2 CPUs free" : "",
            g.dev.delayed ? " (delayed async promotions)" : "");
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 6;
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
        if (g.dev.carry != nullptr && !ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids, true))) {
            return false;
        }
        ggml_tensor * probe_blob_bank = g.blob_bank;
        if (g.is_blob && probe_blob_bank == nullptr) {
            probe_blob_bank = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) (g.n_slots + n_zero + 1) * (int64_t) g.blob_bytes);
        }
        const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
        const bool is_prefix_pinned = g.n_pinned > 0 && g.n_pinned < n_expert;
        if (is_prefix_pinned && (!g.is_blob || g.dev.carry == nullptr)) {
            return false;
        }
        for (int32_t il : g.layers) {
            if (g.is_blob) {
                const ggml_tensor * w0 = layers[il].experts[0];
                const size_t need_bytes = (size_t) (is_prefix_pinned ? g.n_pinned : n_expert) * g.blob_bytes;
                const bool host_accessible = ggml_backend_buffer_get_type(w0->buffer) == buft_host ||
                    (w0->data == nullptr && !is_prefix_pinned) ||
                    pins.has_range(w0->data, need_bytes);
                if (!host_accessible || (g.blob_bytes % 16) != 0 ||
                        !ggml_backend_supports_op(backend, build_fill_blob(ctx.get(), g, w0, probe_blob_bank, assign))) {
                    return false;
                }
                continue;
            }
            for (ggml_tensor * w : layers[il].experts) {
                // experts either sit in a pinned host buffer, or in mmap'd memory pinned here at load
                if ((ggml_backend_buffer_get_type(w->buffer) != buft_host && !pins.has(w)) ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                    return false;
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
            if (g.dev.carry != nullptr) {
                std::vector<int32_t> carry(layers.size(), 0);
                for (int32_t il : g.layers) {
                    carry[il] = (int32_t) layers[il].cpu_acc;
                }
                ggml_backend_tensor_set(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            }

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

        if (g.dev.carry != nullptr) {
            std::vector<int32_t> carry(layers.size());
            ggml_backend_tensor_get(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            for (int32_t il : g.layers) {
                layers[il].cpu_acc = (uint32_t) carry[il];
            }
        }

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = g.is_blob ? g.blob_bytes : 0;
        if (!g.is_blob) {
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
        }
        const size_t n_prom = (size_t) (counts[1] - g.dev.counts[1]);
        stats_small.hits   += counts[0] - g.dev.counts[0];
        if (!g.dev.delayed) {
            stats_small.misses += n_prom;
        }
        stats_small.bytes  += n_prom*expert_bytes;

        // the device counts the misses that it copied (or promoted in delayed mode), the host part the CPU-evaluated misses
        const size_t n_cpu = hp.n_cpu.exchange(0);
        stats_small.misses += n_cpu;
        stats_small.cpu    += n_cpu;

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
            // the side of a group with a host part depends on the threads of the context (see lookup_in_graph)
            if (cache->groups[ig].dev.carry != nullptr) {
                cache->hp.n_threads_next.store(host_threads(params.cparams, params.ubatch.n_tokens));
                return host_threads_spare(params.cparams, params.ubatch.n_tokens) == spare;
            }
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
        bool spare = false; // host_threads_spare when the graph was built
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    // a borrowed group only in the graphs that keep its banks
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots && (!is_borrowed(ig) || build_has_banks(grp.id)) &&
            (grp.dev.carry == nullptr || host_threads_spare(g.cparams, n_tokens));
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const bool host = groups[l.ig].host;
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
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
        if (offloads(n_tokens)) {
            return nullptr;
        }
        return layers[il].cpu_map;
    }

    // device dev offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    static bool offloads(ggml_backend_dev_t dev, int64_t n_expert_used, int64_t n_tokens) {
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        return ggml_backend_dev_offload_op(dev, &probe);
    }

    // a device offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    bool offloads(int64_t n_tokens) const {
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) {
            return offloads(ggml_backend_get_device(d.backend), n_expert_used, n_tokens);
        });
    }

    // group ig is cached in the compute buffer of its device
    bool is_borrowed(int32_t ig) const {
        return ig >= 0 && devices[groups[ig].id].borrow.ig == ig;
    }

    // the graph being built keeps the banks of the group borrowed by device id
    bool build_has_banks(int32_t id) const {
        return borrow_build != nullptr && !borrow_build->devs[id].banks.empty();
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? get_experts(*pb) : nullptr;
    }

    ggml_tensor * get_experts(const binding & b) const {
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig)) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].banks[b.ip] : nullptr;
        }
        return b.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig) && groups[ig].scale_rows[b.ip][kind] > 0) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].scale_banks[b.ip][kind] : nullptr;
        }
        return b.scales[kind];
    }

    bool is_expert_cached(ggml_backend_t backend, const ggml_tensor * w, int64_t e) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
            return d.backend == backend || (dev != nullptr && ggml_backend_get_device(d.backend) == dev);
        });
        if (it_dev == devices.end()) {
            return false;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return false;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        group & g = groups[ig];
        const bool borrowed = is_borrowed(ig);
        if (borrowed) {
            const auto & br = it_dev->borrow;
            if (!borrow_preserve || br.buf == nullptr || br.clobbered_slots >= g.n_slots) {
                return false;
            }
        }
        if (g.dev.dev_newer) {
            download(g);
        }
        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = g.lru.slot_map[pil];
        const int32_t min_slot = borrowed ? it_dev->borrow.clobbered_slots : 0;
        return slots != nullptr && e >= 0 && e < g.lru.n_expert && slots[e] >= min_slot && slots[e] < g.n_slots;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
            return d.backend == backend || (dev != nullptr && ggml_backend_get_device(d.backend) == dev);
        });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        group & g = groups[ig];
        const bool borrowed = is_borrowed(ig);
        if (borrowed) {
            const auto & br = it_dev->borrow;
            if (!borrow_preserve || br.buf == nullptr || br.clobbered_slots >= g.n_slots || (size_t) b.ip >= br.view_banks.size()) {
                return 0;
            }
        }
        // sync the device slot map back to host once after decode so large-ubatch prefill gets VRAM cache hits
        if (g.dev.dev_newer) {
            download(g);
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = g.lru.slot_map[pil];
        const int32_t min_slot = borrowed ? it_dev->borrow.clobbered_slots : 0;
        if (slots == nullptr || slots[e] < min_slot || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] >= min_slot && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = borrowed ? it_dev->borrow.view_banks[b.ip] : g.banks[b.ip];
        if (bank->nb[2] != dst->nb[2]) {
            // Ashlar strided bank view -> compact device copy: one 2D device-to-device copy (the
            // scheduler's copy of a strided host weight is compact, see ggml_backend_sched_split_graph)
            const size_t tight = (size_t) dst->ne[1] * dst->nb[1];
            if (it_dev->copy_2d == nullptr || bank->nb[0] != dst->nb[0] || bank->nb[1] != dst->nb[1]) {
                return 0; // the caller uploads the experts from the host instead
            }
            it_dev->copy_2d(backend, dst, (size_t) e * dst->nb[2], dst->nb[2],
                bank, (size_t) slots[e] * bank->nb[2], bank->nb[2], tight, (size_t) n, /*is_d2d=*/ true);
            stats_copy.hits  += n;
            stats_copy.bytes += (size_t) n * tight;
            return n;
        }

        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const int32_t pil     = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);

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

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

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
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit, has_cpu ? admit_crf : 0.0f)) {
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
        if (g.is_blob && g.blob_bank != nullptr) {
            const ggml_tensor * w0   = l.experts[0];
            ggml_tensor       * bank = g.blob_bank;
            const size_t expert_size = g.blob_bytes;
            for (size_t i = 0; i < fills.size();) {
                const bool first_pinned = g.n_pinned > 0 && fills[i].expert < g.n_pinned;
                size_t n = 1;
                while (i + n < fills.size()
                        && fills[i + n].expert == fills[i].expert + (int32_t) n
                        && fills[i + n].slot == fills[i].slot + (int32_t) n
                        && (g.n_pinned <= 0 || (fills[i + n].expert < g.n_pinned) == first_pinned)) {
                    n++;
                }
                if (!g.host) {
                    read_upload(w0, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w0->data + fills[i].expert*expert_size;
                    if (reader && !pins.has_range(src, n*expert_size)) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                            bytes += n*scale_size;
                        }
                    }
                }
                i += n;
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const bool use_reader    = reader && !pins.has(w);
                for (size_t i = 0; i < fills.size();) {
                    const bool first_pinned = g.n_pinned > 0 && fills[i].expert < g.n_pinned;
                    size_t n = 1;
                    while (i + n < fills.size()
                            && fills[i + n].expert == fills[i].expert + (int32_t) n
                            && fills[i + n].slot == fills[i].slot + (int32_t) n
                            && (g.n_pinned <= 0 || (fills[i + n].expert < g.n_pinned) == first_pinned)) {
                        n++;
                    }
                    if (!g.host) {
                        read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                    } else {
                        const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                        if (use_reader) {
                            uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                        } else {
                            ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                        }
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

    // experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
    // in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
        static constexpr size_t chunk = 4ull*1024*1024;
        staging.resize(std::min(size, chunk));
        for (size_t done = 0; done < size; done += chunk) {
            const size_t n = std::min(size - done, chunk);
            ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
            ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
        }
    }

    // the devices that cache host experts, if their compute buffer has no size limit
    // with a limit, all chunks are reallocated when one grows, and some backends give all buffers the same address, so borrow_prepare would not see that the banks are lost
    std::vector<ggml_backend_t> borrow_backends() const {
        std::vector<ggml_backend_t> res;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (std::none_of(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.host && g.n_slots > 0; })) {
                continue;
            }
            if (ggml_backend_buft_get_max_size(devices[id].buft) != SIZE_MAX) {
                LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: it has a size limit\n", __func__, ggml_backend_buft_name(devices[id].buft));
                continue;
            }
            res.push_back(devices[id].backend);
        }
        return res;
    }

    // zero and unfilled slots keep a unit input scale: activations are divided by it
    static void set_unit_input_scales(const group & g) {
        for (const auto & banks : g.scale_banks) {
            if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
            }
        }
    }

    // point the slot maps of layers ils to the empty slot of group g, and clear their CPU maps
    void reset_layers(group & g, const std::vector<int32_t> & ils) {
        for (int32_t il : ils) {
            layer & l = layers[il];
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
            g.lru.slot_map[il] = slots;
            if (l.cpu_map != nullptr) {
                int32_t * cpu_map = (int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    cpu_map[e] = -1;
                }
            }
            l.cpu_experts.clear();
            l.cpu_acc = 0;
        }
    }

    // empty the slots of group g
    void reset_group(group & g, bool high_first = false) {
        g.lru.reset_slots(g.n_slots, high_first);
        reset_layers(g, g.layers);
    }

    // move the last layers of the largest group of device id to a new group in size bytes of its compute buffer
    // as many layers move as keep the share of cached experts of both groups about the same
    // plan_only: only the size of the experts that would move is set
    void borrow_create(int32_t id, size_t size, bool plan_only) {
        const char * name = ggml_backend_buft_name(devices[id].buft);
        // layers that share their experts (inkling2_loop, metis16) cannot be split
        auto shared = [&](const group & g) {
            return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
                return std::any_of(layers[il].experts.begin(), layers[il].experts.end(), [&](const ggml_tensor * w) { return find_binding(w, il)->il != il; });
            });
        };
        // experts outside host memory need the regular cache for every ubatch
        int32_t igs = -1;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }
        if (igs < 0) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no group of the cache can be split\n", __func__, name);
            return;
        }
        group & gs = groups[igs];

        // the main graph does not use the nextn layers
        const int32_t n_layers = (int32_t) std::count_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) { return il < n_layer_main; });
        const int32_t n_expert = (int32_t) gs.ref[0]->ne[2];

        // slot_bytes leaves out the alignment and padding of the banks, the sizing margin covers them
        size_t slot_bytes = gs.is_blob ? gs.blob_bytes : 0;
        for (size_t ip = 0; ip < gs.ref.size(); ++ip) {
            if (!gs.is_blob) {
                slot_bytes += gs.ref[ip]->nb[2];
            }
            slot_bytes += (gs.scale_rows[ip][0] + gs.scale_rows[ip][1])*sizeof(float);
        }
        const int32_t n_keep = (gs.n_slots + n_expert - 1)/n_expert; // enough layers for the slots of the source
        if (n_layers - n_keep < 1) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no layer to move (%d slots for %d layers)\n", __func__, name, gs.n_slots, n_layers);
            return;
        }
        const int32_t n_fit  = (int32_t) std::clamp<int64_t>((int64_t) (size/slot_bytes) - n_zero - 1, 0, (int64_t) n_layers*n_expert);
        const int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));
        // with fewer slots, the small ubatches that the source serves would run the moved layers from the host experts
        const int32_t n_min  = (int32_t) std::max<int64_t>(n_expert_used, std::min<int64_t>({ (int64_t) borrow_n_tokens*n_expert_used, n_expert, gs.n_slots }));
        if (n_fit < n_min || n_move < 1) {
            // n_move >= 1 needs n_fit >= n_slots/(2*n_layers - 1)
            const int64_t n_need = std::max<int64_t>(n_min, ((int64_t) gs.n_slots + 2*n_layers - 2)/(2*n_layers - 1));
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: %.2f MiB are free during generation and one layer needs %.2f MiB\n", __func__, name,
                    size/1024.0/1024.0, (n_need + n_zero + 1)*slot_bytes/1024.0/1024.0);
            return;
        }
        const int32_t n_slots = std::min(n_fit, n_move*n_expert);
        devices[id].borrow.n_bytes = n_slots*slot_bytes;
        if (plan_only) {
            return;
        }

        group gb;
        gb.id            = id;
        gb.ref           = gs.ref;
        gb.is_blob       = gs.is_blob;
        gb.blob_bytes    = gs.blob_bytes;
        gb.blob_sub_offs = gs.blob_sub_offs;
        gb.n_pinned      = gs.n_pinned;
        gb.scale_rows    = gs.scale_rows;
        gb.n_slots       = n_slots;
        // the large ubatches run the final layer only for their outputs, so the last layers cost them the least
        for (auto it = gs.layers.rbegin(); it != gs.layers.rend() && (int32_t) gb.layers.size() < n_move; ++it) {
            if (*it < n_layer_main) {
                gb.layers.insert(gb.layers.begin(), *it);
            }
        }
        gs.layers.erase(std::remove_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) {
            return std::find(gb.layers.begin(), gb.layers.end(), il) != gb.layers.end();
        }), gs.layers.end());
        // nothing is cached yet, else an eviction in the source could write the slot map of a moved layer (see plan)
        GGML_ASSERT(gs.lru.n_filled == 0 && !gs.dev.dev_newer);
        gb.lru.init(layers.size(), n_expert, gb.n_slots);

        const int32_t ib = (int32_t) groups.size();
        groups.push_back(std::move(gb));
        // the moved layers keep their bindings, get_experts gives them the banks of each graph
        for (int32_t il : groups[ib].layers) {
            layers[il].ig = ib;
        }
        // looped layers follow the layer that owns their experts
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig == ib) {
                layers[il].ig = ib;
            }
        }
        reset_layers(groups[ib], groups[ib].layers);
        devices[id].borrow.ig = ib;
        LLAMA_LOG_INFO("%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n", __func__,
            name, groups[ib].layers.size(), ggml_type_name(groups[ib].ref.back()->type), groups[ib].n_slots, borrow_n_tokens);
        // like the source, the moved layers are looked up within the graph, with their own state on the device
        // the device memory estimate (-fit) does not borrow, so without room for that state they are looked up on the host
        if (groups[igs].dev.ok) {
            try {
                init_dev(ib, false);
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: %s: %s, the moved layers are looked up on the host\n", __func__, name, e.what());
                groups[ib].dev = {};
            }
        }
    }

    // once per context, before any graph is computed: the context does not create its scheduler again (see llama_context::sched_new)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only) {
        const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it == devices.end()) {
            return;
        }
        const int32_t id = (int32_t) (it - devices.begin());
        GGML_ASSERT(devices[id].borrow.ig < 0);
        borrow_create(id, size, plan_only);
    }

    size_t borrow_size(ggml_backend_dev_t dev) const {
        size_t res = 0;
        for (const device & d : devices) {
            if (dev == nullptr || ggml_backend_get_device(d.backend) == dev) {
                res += d.borrow.n_bytes;
            }
        }
        return res;
    }

    bool borrow_active() const {
        return std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.borrow.ig >= 0; });
    }

    // the banks are the first leafs of the graphs of small ubatches, so the graph allocator puts them at the start of the compute buffer
    // as outputs they are not overwritten within a graph, so they keep the experts from one small graph to the next
    void build_borrow(const llm_graph_context & g, bool decoder) {
        borrow_build = nullptr;
        if (!borrow_active()) {
            return;
        }
        auto inp = std::make_unique<borrow_input>(this, g.sched);
        const bool small = decoder && !g.cparams.training && g.ubatch.n_tokens > 0 && g.ubatch.n_tokens <= borrow_n_tokens;
        int n_tail_leafs = 0;
        for (size_t id = 0; id < devices.size() && small; ++id) {
            const int32_t ig = devices[id].borrow.ig;
            if (ig < 0) {
                continue;
            }
            const group & gb = groups[ig];
            ggml_backend_t backend = devices[id].backend;
            auto add = [&](ggml_tensor * t) {
                ggml_set_output(t);
                ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
                ggml_build_forward_expand(g.gf, t);
                n_tail_leafs++;
                return t;
            };
            const int64_t n_total = gb.n_slots + n_zero + 1;
            ggml_tensor * blob_bank = nullptr;
            if (gb.is_blob) {
                blob_bank = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I8, n_total * (int64_t) gb.blob_bytes);
                ggml_format_name(blob_bank, "moe_cache.%d.ashlar_blob", ig);
                inp->devs[id].blob_bank = add(blob_bank);
            }
            for (size_t ip = 0; ip < gb.ref.size(); ++ip) {
                const ggml_tensor * t = gb.ref[ip];
                ggml_tensor * bank = nullptr;
                if (gb.is_blob) {
                    bank = ggml_view_3d(g.ctx0, blob_bank, (int64_t) t->nb[1], t->ne[1], n_total, t->nb[1], gb.blob_bytes, gb.blob_sub_offs[ip]);
                    bank->type  = t->type;
                    bank->ne[0] = t->ne[0];
                    bank->nb[0] = t->nb[0];
                    bank->nb[1] = t->nb[1];
                    bank->nb[2] = gb.blob_bytes;
                    bank->nb[3] = gb.blob_bytes * bank->ne[2];
                    ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
                    ggml_backend_sched_set_tensor_backend(g.sched, bank, backend);
                    ggml_build_forward_expand(g.gf, bank);
                    inp->devs[id].banks.push_back(bank);
                } else {
                    bank = ggml_new_tensor_3d(g.ctx0, t->type, t->ne[0], t->ne[1], n_total);
                    GGML_ASSERT(bank->nb[2] == t->nb[2]);
                    ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
                    inp->devs[id].banks.push_back(add(bank));
                }
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const int64_t rows = gb.scale_rows[ip][k];
                    if (rows > 0) {
                        scale_banks[k] = rows == 1 ? ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n_total) : ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, rows, n_total);
                        ggml_format_name(scale_banks[k], "moe_cache.%d.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        add(scale_banks[k]);
                    }
                }
                inp->devs[id].scale_banks.push_back(scale_banks);
            }
        }
        if (borrow_preserve && small && n_tail_leafs > 0) {
            ggml_backend_sched_set_tail_leafs(g.sched, n_tail_leafs);
        }
        borrow_build = static_cast<const borrow_input *>(g.res->add_input(std::move(inp)));
    }

    // before each compute: a graph without the banks of a device may overwrite part or all of them,
    // a graph with them preserves any surviving slots above the prefill high-water mark
    void borrow_prepare(const borrow_input & inp) {
        borrow_build = nullptr;
        for (size_t id = 0; id < devices.size(); ++id) {
            borrowed & b = devices[id].borrow;
            if (b.ig < 0) {
                continue;
            }
            group & g = groups[b.ig];
            const auto & db = inp.devs[id];
            if (db.banks.empty()) {
                if (!borrow_preserve || b.buf == nullptr || inp.sched == nullptr || b.slices.empty()) {
                    b.buf = nullptr;
                    b.clobbered_slots = 0;
                    b.clobbered_zero  = false;
                    continue;
                }
                ggml_backend_buffer_t cur_buf  = ggml_backend_sched_get_buffer(inp.sched, devices[id].backend);
                const size_t          cur_size = ggml_backend_sched_get_buffer_size(inp.sched, devices[id].backend);
                if (cur_buf != b.buf || cur_size != b.buf_size) {
                    b.buf = nullptr;
                    b.clobbered_slots = 0;
                    b.clobbered_zero  = false;
                    continue;
                }
                const size_t hwm = ggml_backend_sched_get_used_size(inp.sched, devices[id].backend);
                int32_t clob_slots = 0;
                bool    clob_zero  = false;
                for (const auto & sl : b.slices) {
                    if (hwm > sl.offset) {
                        const size_t  ov = hwm - sl.offset;
                        const int64_t ns = (int64_t) ((ov + sl.stride - 1) / sl.stride);
                        clob_slots = std::max<int32_t>(clob_slots, (int32_t) std::min<int64_t>(ns, (int64_t) sl.n_slots));
                        if (ov > (size_t) sl.n_slots * sl.stride) {
                            clob_zero = true;
                        }
                    }
                }
                // bring device slot_map/lru to host before prefill so copy_experts() sees live hits and we can evict clobbered slots
                if (g.dev.dev_newer) {
                    download(g);
                }
                const int32_t prev_filled = g.lru.n_filled;
                if (clob_slots > 0) {
                    const int32_t evicted = g.lru.evict_slots_below(clob_slots);
                    b.slots_evicted += evicted;
                }
                const int32_t surviving = g.lru.n_filled;
                b.slots_preserved += surviving;
                if (clob_slots == 0 && !clob_zero) {
                    b.n_preserve_full++;
                } else if (clob_slots < g.n_slots && !clob_zero) {
                    b.n_preserve_partial++;
                } else {
                    b.n_clobber_full++;
                }
                b.clobbered_slots = std::max(b.clobbered_slots, clob_slots);
                b.clobbered_zero  = b.clobbered_zero || clob_zero;
                LLAMA_LOG_DEBUG("%s: %s: prefill HWM = %.2f MiB, bank_offset = %.2f MiB -> clobbered %d/%d slots (kept %d/%d filled)\n",
                    __func__, ggml_backend_buft_name(devices[id].buft),
                    hwm/1024.0/1024.0, b.bank_offset/1024.0/1024.0,
                    b.clobbered_slots, g.n_slots, surviving, prev_filled);
                continue;
            }
            const ggml_tensor * first = db.banks[0];
            GGML_ASSERT(first->buffer != nullptr && first->data != nullptr && first->ne[2] == g.n_slots + n_zero + 1);

            // copy() uploads the misses to the banks of this graph
            g.blob_bank   = db.blob_bank;
            g.banks       = db.banks;
            g.scale_banks = db.scale_banks;
            const ggml_tensor * anchor = g.is_blob && g.blob_bank != nullptr ? g.blob_bank : first;
            const size_t cur_buf_size  = ggml_backend_buffer_get_size(anchor->buffer);
            if (anchor->buffer == b.buf && anchor->data == b.data && cur_buf_size == b.buf_size) {
                if (b.clobbered_slots == 0 && !b.clobbered_zero) {
                    continue;
                }
                // partial or full clobber in-place (banks stayed at the same top-of-buffer address)
                ggml_backend_synchronize(devices[id].backend);
                // zero clobbered prefix [0 .. clobbered_slots) so CUDA MMQ never reads stale prefill bytes past an expert
                if (b.clobbered_slots > 0) {
                    const size_t n_clob = (size_t) b.clobbered_slots;
                    if (g.is_blob && g.blob_bank != nullptr) {
                        ggml_backend_tensor_memset(g.blob_bank, 0, 0, n_clob * g.blob_bytes);
                    }
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        if (!g.is_blob) {
                            ggml_backend_tensor_memset(g.banks[ip], 0, 0, n_clob * g.banks[ip]->nb[2]);
                        }
                        for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                            if (scale_bank != nullptr) {
                                const size_t stride = (size_t) (scale_bank->ne[1] > 1 ? scale_bank->nb[1] : scale_bank->nb[0]);
                                ggml_backend_tensor_memset(scale_bank, 0, 0, n_clob * stride);
                            }
                        }
                    }
                }
                if (b.clobbered_zero) {
                    const size_t tail_slots = (size_t) (n_zero + 1);
                    if (g.is_blob && g.blob_bank != nullptr) {
                        const size_t off = (size_t) g.n_slots * g.blob_bytes;
                        ggml_backend_tensor_memset(g.blob_bank, 0, off, tail_slots * g.blob_bytes);
                    }
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        if (!g.is_blob) {
                            const size_t off = (size_t) g.n_slots * g.banks[ip]->nb[2];
                            ggml_backend_tensor_memset(g.banks[ip], 0, off, tail_slots * g.banks[ip]->nb[2]);
                        }
                        for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                            if (scale_bank != nullptr) {
                                const size_t stride = (size_t) (scale_bank->ne[1] > 1 ? scale_bank->nb[1] : scale_bank->nb[0]);
                                const size_t off = (size_t) g.n_slots * stride;
                                ggml_backend_tensor_memset(scale_bank, 0, off, tail_slots * stride);
                            }
                        }
                    }
                    set_unit_input_scales(g);
                }
                g.dev.host_newer = true;
                devices[id].n_fill++;
                LLAMA_LOG_DEBUG("%s: %s: resumed borrowed banks (%d/%d slots preserved, %d clobbered, zero_reset=%d)\n",
                    __func__, ggml_backend_buft_name(devices[id].buft),
                    g.lru.n_filled, g.n_slots, b.clobbered_slots, (int) b.clobbered_zero);
                b.clobbered_slots = 0;
                b.clobbered_zero  = false;
                continue;
            }
            // no large graph ran since the last small one, yet the banks moved or the buffer was reallocated
            const bool moved = b.buf != nullptr;

            // the previous graph may still be writing there
            ggml_backend_synchronize(devices[id].backend);

            // the zero slots must read zero, and CUDA MMQ reads past the end of an expert
            if (g.is_blob && g.blob_bank != nullptr) {
                ggml_backend_tensor_memset(g.blob_bank, 0, 0, ggml_nbytes(g.blob_bank));
            }
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                if (!g.is_blob) {
                    ggml_backend_tensor_memset(g.banks[ip], 0, 0, ggml_nbytes(g.banks[ip]));
                }
                for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                    if (scale_bank != nullptr) {
                        ggml_backend_tensor_memset(scale_bank, 0, 0, ggml_nbytes(scale_bank));
                    }
                }
            }
            set_unit_input_scales(g);
            // the use statistics of the experts stay (see reset_slots), so get those of the device first
            download(g);
            reset_group(g, /*high_first=*/ borrow_preserve);
            // the next lookup within the graph uploads the empty slots (see upload)
            g.dev.host_newer = true;

            b.buf             = anchor->buffer;
            b.data            = anchor->data;
            b.buf_size        = cur_buf_size;
            b.clobbered_slots = 0;
            b.clobbered_zero  = false;
            devices[id].n_fill++;

            // record top-of-buffer byte slices and persistent view_banks for prefill HWM checks & D2D hits
            const char * base = (const char *) ggml_backend_buffer_get_base(b.buf);
            b.bank_offset = (size_t) ((const char *) anchor->data - base);
            b.slices.clear();
            if (g.is_blob && g.blob_bank != nullptr) {
                b.slices.push_back({ (size_t) ((const char *) g.blob_bank->data - base), g.blob_bytes, g.n_slots });
            } else {
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    b.slices.push_back({ (size_t) ((const char *) g.banks[ip]->data - base), g.banks[ip]->nb[2], g.n_slots });
                }
            }
            for (size_t ip = 0; ip < g.scale_banks.size(); ++ip) {
                for (ggml_tensor * sb : g.scale_banks[ip]) {
                    if (sb != nullptr) {
                        const size_t stride = (size_t) (sb->ne[1] > 1 ? sb->nb[1] : sb->nb[0]);
                        b.slices.push_back({ (size_t) ((const char *) sb->data - base), stride, g.n_slots });
                    }
                }
            }
            if (!b.ctx_views) {
                b.ctx_views = init_ctx(g.banks.size());
                b.view_banks.resize(g.banks.size(), nullptr);
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    const ggml_tensor * t = g.banks[ip];
                    b.view_banks[ip] = ggml_new_tensor_3d(b.ctx_views.get(), t->type, t->ne[0], t->ne[1], t->ne[2]);
                }
            }
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const ggml_tensor * src_b = g.banks[ip];
                ggml_tensor * vb = b.view_banks[ip];
                vb->type   = src_b->type;
                vb->buffer = b.buf;
                vb->data   = src_b->data;
                memcpy(vb->ne, src_b->ne, sizeof(vb->ne));
                memcpy(vb->nb, src_b->nb, sizeof(vb->nb));
            }

            const size_t offset = (const char *) first->data - (const char *) ggml_backend_buffer_get_base(first->buffer);
            LLAMA_LOG_DEBUG("%s: %s: filling the banks of %zu layers at offset %zu\n", __func__, ggml_backend_buft_name(devices[id].buft), g.layers.size(), offset);
            if (moved && !borrow_warned) {
                LLAMA_LOG_WARN("%s: %s: the MoE cache banks moved in the compute buffer between small ubatches (now at offset %zu), they may be filled again at every step\n",
                    __func__, ggml_backend_buft_name(devices[id].buft), offset);
                borrow_warned = true;
            }
        }
    }

    // host-side only, with the upload paths of copy(), recording the LRU directly
    size_t warmup_group(int32_t ig) {
        group & g = groups[ig];
        const int32_t id = g.id;
        ggml_backend_t backend = devices[id].backend;
        const int32_t n_expert = g.ref[0]->ne[2];
        const int32_t max_e    = (g.n_pinned > 0 && g.n_pinned < n_expert) ? g.n_pinned : n_expert;
        const int32_t n_layers = (int32_t) g.layers.size();
        const int32_t base_per = n_layers > 0 ? g.n_slots / n_layers : 0;
        const int32_t rem_per  = n_layers > 0 ? g.n_slots % n_layers : 0;
        size_t group_bytes = 0;
        int32_t slot = 0;
        for (int32_t li = 0; li < n_layers; ++li) {
            if (slot >= g.n_slots) {
                break;
            }
            const int32_t il = g.layers[li];
            layer & l = layers[il];
            const int32_t target = base_per + (li < rem_per ? 1 : 0);
            const int32_t count  = std::min<int32_t>({ max_e, target, g.n_slots - slot });
            if (count <= 0) {
                continue;
            }
            if (g.is_blob && g.blob_bank != nullptr) {
                const ggml_tensor * w0   = l.experts[0];
                ggml_tensor       * bank = g.blob_bank;
                const size_t expert_size = g.blob_bytes;
                const bool use_reader = reader && !pins.has_range(w0->data, (size_t) count*expert_size);
                if (!g.host) {
                    read_upload(w0, 0, bank, (size_t) slot*expert_size, (size_t) count*expert_size);
                } else if (use_reader) {
                    uploads.push_back({ bank, (size_t) slot*expert_size, (const uint8_t *) w0->data, (size_t) count*expert_size });
                    reader->upload(backend, uploads);
                    uploads.clear();
                } else {
                    ggml_backend_tensor_set_async(backend, bank, w0->data, (size_t) slot*expert_size, (size_t) count*expert_size);
                }
                group_bytes += (size_t) count*expert_size;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data(), (size_t) slot*scale_size, (size_t) count*scale_size);
                            group_bytes += (size_t) count*scale_size;
                        }
                    }
                }
            } else {
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    const size_t expert_size = w->nb[2];
                    const bool use_reader = reader && !pins.has(w);
                    if (!g.host) {
                        read_upload(w, 0, bank, (size_t) slot*expert_size, (size_t) count*expert_size);
                    } else if (use_reader) {
                        uploads.push_back({ bank, (size_t) slot*expert_size, (const uint8_t *) w->data, (size_t) count*expert_size });
                        reader->upload(backend, uploads);
                        uploads.clear();
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, w->data, (size_t) slot*expert_size, (size_t) count*expert_size);
                    }
                    group_bytes += (size_t) count*expert_size;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data(), (size_t) slot*scale_size, (size_t) count*scale_size);
                            group_bytes += (size_t) count*scale_size;
                        }
                    }
                }
            }
            // one use per expert: crf = 1, class 0, without advancing the clocks
            for (int32_t e = 0; e < count; ++e) {
                const int32_t s = slot + e;
                const int32_t key = g.lru.make_key(il, e);
                g.lru.use(il, key);
                g.lru.key_of[s] = key;
                g.lru.slot_map[il][e] = s;
                g.lru.move(s, g.lru.class_of(key));
                g.lru.n_filled++;
            }
            slot += count;
        }
        ggml_backend_synchronize(backend);
        g.dev.host_newer = true;
        return group_bytes;
    }

    void warmup() {
        if (warmup_done) {
            return;
        }
        warmup_done = true;
        const char * env_warmup = getenv("LLAMA_MOE_CACHE_WARMUP");
        if (env_warmup != nullptr && *env_warmup != '\0' && atoi(env_warmup) == 0) {
            LLAMA_LOG_INFO("%s: disabled by LLAMA_MOE_CACHE_WARMUP=0\n", __func__);
            return;
        }
        if (groups.empty()) {
            return;
        }
        const int64_t t_all = ggml_time_us();
        size_t total_bytes = 0;
        int32_t n_slots_total = 0;
        int32_t n_slots_populated = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: no slots\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            n_slots_total += g.n_slots;
            if (is_borrowed((int32_t) ig)) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: borrowed, its banks exist only in small-ubatch graphs\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            if (g.lru.n_filled > 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: already filled (%d/%d slots)\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft), g.lru.n_filled, g.n_slots);
                continue;
            }
            total_bytes += warmup_group((int32_t) ig);
            n_slots_populated += g.lru.n_filled;
        }
        if (n_slots_total > 0) {
            LLAMA_LOG_INFO("%s: populated %d/%d MoE cache slots, %.2f GiB in %.2f s\n",
                __func__, n_slots_populated, n_slots_total, total_bytes/1024.0/1024.0/1024.0, (ggml_time_us() - t_all)/1000000.0);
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
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
        if (stager.total_calls > 0) {
            const double mib = stager.total_bytes / 1024.0 / 1024.0;
            const double ms  = stager.total_us / 1000.0;
            const double gbs = stager.total_us > 0 ? (stager.total_bytes / 1e9) / (stager.total_us / 1e6) : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: staged uploads: %.2f MiB in %.1f ms (%.2f GB/s, %zu calls)\n", mib, ms, gbs, stager.total_calls);
        }
        for (const device & d : devices) {
            if (d.borrow.ig >= 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s compute buffer: %zu layers, %d slots, filled %lld times (preserve full=%lld partial=%lld clobber=%lld, slots kept=%lld evicted=%lld)\n",
                    ggml_backend_buft_name(d.buft),
                    groups[d.borrow.ig].layers.size(), groups[d.borrow.ig].n_slots, (long long) d.n_fill,
                    (long long) d.borrow.n_preserve_full, (long long) d.borrow.n_preserve_partial, (long long) d.borrow.n_clobber_full,
                    (long long) d.borrow.slots_preserved, (long long) d.borrow.slots_evicted);
            }
        }
    }

    // Upload a single cached expert (il, e) from host memory into slot s of group g
    void upload_hot_expert(const group & g, int32_t il, int32_t e, int32_t s) {
        const device & d = devices[g.id];
        const layer  & l = layers[il];
        if (l.experts.empty()) {
            return;
        }
        if (g.is_blob && g.blob_bank != nullptr) {
            const ggml_tensor * w0 = l.experts[0];
            if (!g.host) {
                read_upload(w0, (size_t) e * g.blob_bytes, g.blob_bank, (size_t) s * g.blob_bytes, g.blob_bytes);
            } else {
                const uint8_t * src = (const uint8_t *) w0->data + (size_t) e * g.blob_bytes;
                ggml_backend_tensor_set_async(d.backend, g.blob_bank, src, (size_t) s * g.blob_bytes, g.blob_bytes);
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                if (!g.host) {
                    read_upload(w, (size_t) e * expert_size, bank, (size_t) s * bank->nb[2], expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + (size_t) e * expert_size;
                    ggml_backend_tensor_set_async(d.backend, bank, src, (size_t) s * bank->nb[2], expert_size);
                }
            }
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                ggml_tensor * scale_bank = g.scale_banks[ip][k];
                if (scale_bank != nullptr && ip < l.scales.size() && !l.scales[ip][k].empty()) {
                    const int64_t rows = g.scale_rows[ip][k];
                    const float * src = l.scales[ip][k].data() + (size_t) e * (size_t) rows;
                    ggml_backend_tensor_set_async(d.backend, scale_bank, src, (size_t) s * (size_t) rows * sizeof(float), (size_t) rows * sizeof(float));
                }
            }
        }
    }

    // Apply a target slot layout to all permanent groups on device id, preserving surviving hot experts.
    // Returns false if GPU buffer allocation fails (caller can immediately roll back to old_slots).
    bool apply_device_layout(
            size_t id,
            const std::vector<int32_t> & target_slots,
            const std::vector<std::vector<std::pair<int32_t, int8_t>>> & saved_hot) {
        device & d = devices[id];
        ggml_backend_synchronize(d.backend);

        // Free old permanent buffers and device-state buffers FIRST so VRAM is returned before realloc
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig)) {
                continue;
            }
            group & g = groups[ig];
            g.dev.buf.reset();
            g.dev.ctx.reset();
            g.dev.map      = nullptr;
            g.dev.lru      = nullptr;
            g.dev.crf      = nullptr;
            g.dev.last_use = nullptr;
            g.dev.clock    = nullptr;
            g.dev.decay    = nullptr;
            g.dev.carry    = nullptr;
            g.dev.fill_buf = nullptr;
            g.dev.ok         = false;
            g.dev.delayed    = false;
            g.dev.host_newer = true;
            g.dev.dev_newer  = false;
            g.dev.counts[0]  = 0;
            g.dev.counts[1]  = 0;
            g.blob_bank = nullptr;
            g.banks.clear();
            g.scale_banks.clear();
        }
        d.buf.reset();
        d.ctx.reset();
        d.buf_size = 0;

        // Erase old bindings for permanent groups on this device
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig)) {
                continue;
            }
            for (int32_t il : groups[ig].layers) {
                for (ggml_tensor * w : layers[il].experts) {
                    auto it = bindings.find(w);
                    if (it != bindings.end()) {
                        auto & vec = it->second;
                        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const binding & b) {
                            return b.id == (int32_t) id && b.il == il;
                        }), vec.end());
                        if (vec.empty()) {
                            bindings.erase(it);
                        }
                    }
                }
            }
        }

        // Count tensors needed for groups with target_slots > 0
        size_t n_tensors = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig) || target_slots[ig] <= 0) {
                continue;
            }
            const group & g = groups[ig];
            const size_t n_scale_banks = std::accumulate(g.scale_rows.begin(), g.scale_rows.end(), size_t(0),
                [](size_t s, const auto & rows) { return s + (rows[0] > 0) + (rows[1] > 0); });
            n_tensors += (g.is_blob ? 1 : 0) + (g.ref.size() + n_scale_banks) * (1 + g.layers.size()) + g.n_scalar;
        }

        std::vector<std::pair<ggml_tensor *, float>> scalar_reuploads;

        if (n_tensors > 0) {
            d.ctx = init_ctx(n_tensors);
            ggml_context * ctx = d.ctx.get();

            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig) || target_slots[ig] <= 0) {
                    continue;
                }
                group & g = groups[ig];
                g.n_slots = target_slots[ig];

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
                    llama_moe_cache_scales sb = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            sb[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                            ggml_format_name(sb[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        }
                    }
                    g.scale_banks.push_back(sb);
                }

                for (int32_t il : g.layers) {
                    layer & l = layers[il];
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank   = g.banks[ip];
                        ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                        ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                        llama_moe_cache_scales bound = {};
                        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                            ggml_tensor * scale_bank = g.scale_banks[ip][k];
                            if (scale_bank == nullptr) {
                                if (ip < l.has_scalar_scale.size() && l.has_scalar_scale[ip][k]) {
                                    bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                    ggml_format_name(bound[k], "moe_cache.%s.s%d", l.experts[ip]->name, k);
                                    scalar_reuploads.emplace_back(bound[k], l.scalar_scale_val[ip][k]);
                                }
                                continue;
                            }
                            const int64_t rows = g.scale_rows[ip][k];
                            bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                                ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        }
                        bindings[l.experts[ip]].push_back({ (int32_t) id, il, (int32_t) ip, cached, bound });
                    }
                }
            }

            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, false, "MoE cache");
            if (!d.buf) {
                d.ctx.reset();
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig)) {
                        continue;
                    }
                    groups[ig].blob_bank = nullptr;
                    groups[ig].banks.clear();
                    groups[ig].scale_banks.clear();
                }
                return false;
            }
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_clear(d.buf.get(), 0);
            d.buf_size = ggml_backend_buffer_get_size(d.buf.get());

            for (const auto & [dst, val] : scalar_reuploads) {
                ggml_backend_tensor_set(dst, &val, 0, sizeof(val));
            }
        }

        // Rebuild LRU (preserving hot experts + CRF/last_use/clock), clear cpu_map, upload hot weights, and re-init dev state
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig)) {
                continue;
            }
            group & g = groups[ig];
            g.n_slots = target_slots[ig];

            // Clear CPU share maps for all layers in this group
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                if (l.cpu_map != nullptr) {
                    int32_t * cm = (int32_t *) l.cpu_map->data;
                    for (int32_t e : l.cpu_experts) {
                        cm[e] = -1;
                    }
                }
                l.cpu_experts.clear();
            }

            g.lru.reset_slots(g.n_slots);
            for (int32_t il : g.layers) {
                if (layers[il].slot_map != nullptr) {
                    int32_t * slots = (int32_t *) layers[il].slot_map->data;
                    std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                    g.lru.slot_map[il] = slots;
                }
            }

            if (g.n_slots <= 0) {
                continue;
            }

            set_unit_input_scales(g);

            // Restore top-K hot experts into LRU and upload their weights from host RAM
            const auto & hot = saved_hot[ig];
            const int32_t k = std::min<int32_t>((int32_t) hot.size(), g.n_slots);
            if (k > 0) {
                g.lru.restore_hot(hot);
                for (int32_t s = 0; s < k; ++s) {
                    const int32_t key = hot[s].first;
                    upload_hot_expert(g, g.lru.key_layer(key), g.lru.key_expert(key), s);
                }
            }

            if (g.had_in_graph && g.host &&
                !std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                init_dev((int32_t) ig, false);
                g.dev.host_newer = true;
                g.dev.dev_newer  = false;
            }
        }

        ggml_backend_synchronize(d.backend);
        return true;
    }

    int32_t vram_resize(int32_t device_idx, int64_t reserve_mib) {
        if (devices.empty()) {
            return -1;
        }
        if (reserve_mib < 0) {
            reserve_mib = 0;
        }
        if (device_idx >= (int32_t) devices.size()) {
            return -1;
        }

        const size_t id_begin = device_idx < 0 ? 0 : (size_t) device_idx;
        const size_t id_end   = device_idx < 0 ? devices.size() : (size_t) device_idx + 1;

        for (size_t id = id_begin; id < id_end; ++id) {
            device & d = devices[id];
            if (d.buf_size_full == 0) {
                d.reserve_mib = reserve_mib;
                continue;
            }

            // 1. Sync live device LRU/CRF/counts back to host before snapshotting
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id == (int32_t) id && !is_borrowed((int32_t) ig)) {
                    download(groups[ig]);
                }
            }

            // 2. Snapshot old slot counts and hottest occupied experts (hottest class MRU -> coldest LRU)
            std::vector<int32_t> old_slots(groups.size(), 0);
            std::vector<std::vector<std::pair<int32_t, int8_t>>> saved_hot(groups.size());
            size_t est_dev_state_bytes = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                old_slots[ig] = g.n_slots;
                if (g.id != (int32_t) id || is_borrowed((int32_t) ig)) {
                    continue;
                }
                if (g.dev.buf) {
                    est_dev_state_bytes += ggml_backend_buffer_get_size(g.dev.buf.get());
                } else if (g.had_in_graph) {
                    est_dev_state_bytes += 16ULL * 1024ULL * 1024ULL;
                }
                for (int c = moe_cache_lru::n_class - 1; c >= 0; --c) {
                    for (int32_t s = g.lru.tail[c]; s >= 0; s = g.lru.prev[s]) {
                        if (g.lru.key_of[s] >= 0) {
                            saved_hot[ig].emplace_back(g.lru.key_of[s], (int8_t) c);
                        }
                    }
                }
            }

            // 3. Compute new slot counts accounting for device-state buffers; target_bytes == 0 -> 0 slots (no overshoot)
            const size_t reserve_bytes = (size_t) reserve_mib * 1024ULL * 1024ULL;
            const size_t target_bytes  = reserve_bytes >= d.buf_size_full ? 0 : (d.buf_size_full - reserve_bytes);

            const size_t alignment = ggml_backend_buft_get_alignment(d.buft);
            auto alloc_size = [&](const group & g, int32_t n_slots) -> size_t {
                if (n_slots <= 0) {
                    return 0;
                }
                size_t res = 0;
                if (g.is_blob) {
                    res += GGML_PAD(g.blob_bytes * (size_t) (n_slots + n_zero + 1), alignment);
                } else {
                    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                        res += GGML_PAD(g.ref[ip]->nb[2] * (size_t) (n_slots + n_zero + 1), alignment);
                    }
                }
                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                    for (int64_t rows : g.scale_rows[ip]) {
                        if (rows > 0) {
                            res += GGML_PAD((size_t) rows * sizeof(float) * (size_t) (n_slots + n_zero + 1), alignment);
                        }
                    }
                }
                res += g.n_scalar * GGML_PAD(sizeof(float), alignment);
                return res;
            };

            size_t total_perm_host = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id == (int32_t) id && !is_borrowed((int32_t) ig) && groups[ig].n_slots_full > 0) {
                    total_perm_host += groups[ig].host_bytes;
                }
            }

            std::vector<int32_t> new_slots = old_slots;
            bool any_change = false;
            const size_t banks_budget = target_bytes > est_dev_state_bytes ? (target_bytes - est_dev_state_bytes) : 0;

            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id != (int32_t) id || is_borrowed((int32_t) ig) || groups[ig].n_slots_full <= 0) {
                    continue;
                }
                const group & g = groups[ig];
                int32_t ns = 0;
                if (reserve_mib == 0) {
                    ns = g.n_slots_full;
                } else if (banks_budget > 0 && total_perm_host > 0) {
                    const size_t g_budget = (size_t) ((double) banks_budget * (double) g.host_bytes / (double) total_perm_host);
                    while (ns < g.n_slots_full && alloc_size(g, ns + 1) <= g_budget) {
                        ns++;
                    }
                    if (ns < n_expert_used) {
                        ns = 0;
                    }
                }
                new_slots[ig] = ns;
                if (ns != old_slots[ig]) {
                    any_change = true;
                }
            }

            if (!any_change) {
                d.reserve_mib = reserve_mib;
                continue;
            }

            // 4. Apply new layout with atomic rollback on allocation failure
            if (!apply_device_layout(id, new_slots, saved_hot)) {
                LLAMA_LOG_WARN("%s: device %zu allocation failed for reserve %" PRId64 " MiB, rolling back to previous layout\n",
                        __func__, id, reserve_mib);
                if (!apply_device_layout(id, old_slots, saved_hot)) {
                    LLAMA_LOG_ERROR("%s: device %zu rollback also failed!\n", __func__, id);
                }
                return -2;
            }

            d.reserve_mib = reserve_mib;

            int32_t total_slots = 0, total_full = 0, total_kept = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id == (int32_t) id && !is_borrowed((int32_t) ig)) {
                    total_slots += groups[ig].n_slots;
                    total_full  += groups[ig].n_slots_full;
                    total_kept  += std::min<int32_t>((int32_t) saved_hot[ig].size(), groups[ig].n_slots);
                }
            }
            LLAMA_LOG_INFO("%s: device %zu resized permanent MoE cache -> %.1f / %.1f MiB (%d / %d slots, %d hot preserved, reserve %" PRId64 " MiB)\n",
                    __func__, id, d.buf_size / (1024.0 * 1024.0), d.buf_size_full / (1024.0 * 1024.0),
                    total_slots, total_full, total_kept, reserve_mib);
        }
        return 0;
    }

    bool vram_get_status(llama_moe_cache_vram_status & st) const {
        memset(&st, 0, sizeof(st));
        if (devices.empty()) {
            return false;
        }
        st.active    = true;
        st.n_devices = (int32_t) std::min<size_t>(devices.size(), 16);

        for (int32_t id = 0; id < st.n_devices; ++id) {
            const device & d = devices[id];
            auto & di = st.devices[id];
            di.device_idx = id;
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            const char * name = dev ? ggml_backend_dev_name(dev) : "unknown";
            snprintf(di.device_name, sizeof(di.device_name), "%s", name);

            size_t vfree = 0, vtotal = 0;
            if (dev) {
                ggml_backend_dev_memory(dev, &vfree, &vtotal);
            }
            di.vram_free_bytes  = vfree;
            di.vram_total_bytes = vtotal;
            di.reserve_mib      = d.reserve_mib;
            // Permanent cache ONLY (excludes compute-buffer borrow)
            di.expert_cache_bytes      = d.buf_size;
            di.expert_cache_full_bytes = d.buf_size_full;

            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.id != id) {
                    continue;
                }
                if (is_borrowed((int32_t) ig)) {
                    di.borrow_active = d.borrow.buf != nullptr;
                    di.borrow_bytes  = d.borrow.n_bytes;
                    di.borrow_slots  = g.n_slots;
                } else {
                    di.expert_slots      += g.n_slots;
                    di.expert_slots_full += g.n_slots_full;
                }
            }

            st.expert_cache_bytes      += di.expert_cache_bytes;
            st.expert_cache_full_bytes += di.expert_cache_full_bytes;
            st.expert_slots            += di.expert_slots;
            st.expert_slots_full       += di.expert_slots_full;
            st.vram_free_bytes         += di.vram_free_bytes;
            st.vram_total_bytes        += di.vram_total_bytes;
            st.borrow_active            = st.borrow_active || di.borrow_active;
            st.borrow_bytes            += di.borrow_bytes;
            st.borrow_slots            += di.borrow_slots;
            if (id == 0) {
                st.reserve_mib = di.reserve_mib;
            }
        }

        // Combine host stats + live device-side in-graph hit/miss deltas
        uint64_t dev_hits = 0, dev_misses = 0;
        for (const group & g : groups) {
            if (g.dev.ok && g.dev.dev_newer && g.dev.clock != nullptr) {
                int64_t tail_counts[2] = {0, 0};
                const size_t off = g.lru.clock.size() * sizeof(int64_t);
                if (off + sizeof(tail_counts) <= ggml_nbytes(g.dev.clock)) {
                    ggml_backend_tensor_get(g.dev.clock, tail_counts, off, sizeof(tail_counts));
                    if (tail_counts[0] >= g.dev.counts[0]) {
                        dev_hits += (uint64_t) (tail_counts[0] - g.dev.counts[0]);
                    }
                    if (tail_counts[1] >= g.dev.counts[1]) {
                        dev_misses += (uint64_t) (tail_counts[1] - g.dev.counts[1]);
                    }
                }
            }
        }

        st.cache_hits   = (uint64_t) (stats_small.hits   + stats_large.hits)   + dev_hits;
        st.cache_misses = (uint64_t) (stats_small.misses + stats_large.misses) + dev_misses;
        st.cache_cpu    = (uint64_t) (stats_small.cpu    + stats_large.cpu);
        return true;
    }

    bool sample_map(llama_moe_cache_expert_map & out, int32_t max_cells) const {
        memset(&out, 0, sizeof(out));
        if (groups.empty() || max_cells <= 0) {
            return false;
        }
        if (max_cells > LLAMA_MOE_CACHE_MAP_MAX_CELLS) {
            max_cells = LLAMA_MOE_CACHE_MAP_MAX_CELLS;
        }

        auto & all          = sample_scratch_all;
        auto & dev_map      = sample_scratch_map;
        auto & dev_crf      = sample_scratch_crf;
        auto & dev_last_use = sample_scratch_last_use;
        auto & dev_clock    = sample_scratch_clock;
        all.clear();
        uint64_t total_blob_b = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            total_blob_b += g.host_bytes;
            const int32_t n_exp = g.lru.n_expert;
            const bool borrow_dead = is_borrowed((int32_t) ig) && devices[g.id].borrow.buf == nullptr;
            const bool use_dev = !borrow_dead && g.dev.ok && g.dev.dev_newer && g.dev.map != nullptr;
            bool use_dev_heat = false;
            if (use_dev) {
                dev_map.resize((size_t) ggml_nelements(g.dev.map));
                ggml_backend_tensor_get(g.dev.map, dev_map.data(), 0, ggml_nbytes(g.dev.map));
                if (g.dev.crf != nullptr && g.dev.last_use != nullptr && g.dev.clock != nullptr &&
                    g.lru.clock.size() * sizeof(int64_t) <= ggml_nbytes(g.dev.clock)) {
                    dev_crf.resize((size_t) ggml_nelements(g.dev.crf));
                    dev_last_use.resize((size_t) ggml_nelements(g.dev.last_use));
                    dev_clock.resize(g.lru.clock.size());
                    ggml_backend_tensor_get(g.dev.crf,      dev_crf.data(),      0, ggml_nbytes(g.dev.crf));
                    ggml_backend_tensor_get(g.dev.last_use, dev_last_use.data(), 0, ggml_nbytes(g.dev.last_use));
                    ggml_backend_tensor_get(g.dev.clock,    dev_clock.data(),    0, g.lru.clock.size() * sizeof(int64_t));
                    use_dev_heat = true;
                }
            }
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                const bool layer_pinned = !l.experts.empty() && pins.has(l.experts[0]);
                const int32_t pin_lim   = (g.n_pinned > 0 && g.n_pinned < n_exp) ? g.n_pinned : (layer_pinned ? n_exp : 0);
                const int32_t * sm = (il >= 0 && il < (int32_t) g.lru.slot_map.size()) ? g.lru.slot_map[il] : nullptr;
                const int64_t clk = use_dev_heat
                    ? ((il >= 0 && il < (int32_t) dev_clock.size()) ? dev_clock[il] : 0)
                    : ((il >= 0 && il < (int32_t) g.lru.clock.size()) ? g.lru.clock[il] : 0);
                for (int32_t e = 0; e < n_exp; ++e) {
                    const int32_t key  = g.lru.make_key(il, e);
                    const int32_t slot = use_dev
                        ? ((key >= 0 && (size_t) key < dev_map.size()) ? dev_map[key] : -1)
                        : (sm != nullptr ? sm[e] : -1);
                    const bool in_vram = !borrow_dead && slot >= 0 && slot < g.n_slots;
                    const uint8_t tier = in_vram ? 0 : (e < pin_lim ? 1 : 2);
                    uint8_t heat = 0;
                    uint8_t miss = 0;
                    const size_t stat_sz = use_dev_heat ? std::min(dev_crf.size(), dev_last_use.size()) : g.lru.crf.size();
                    if (key >= 0 && (size_t) key < stat_sz) {
                        const int64_t last = use_dev_heat ? dev_last_use[key] : g.lru.last_use[key];
                        if (last >= 0) {
                            const int64_t age = std::max<int64_t>(0, clk - last);
                            const float crf_val = use_dev_heat ? dev_crf[key] : g.lru.crf[key];
                            const float decayed = age < moe_cache_lru::n_decay
                                ? crf_val * moe_cache_lru::decay(age)
                                : 0.0f;
                            if (decayed > 0.0f) {
                                const int h = 1 + (int) std::round(std::log2(1.0f + decayed) * 2.0f);
                                heat = (uint8_t) std::clamp(h, 1, 15);
                            }
                            if (!in_vram && age <= 2) {
                                miss = 1;
                            }
                        }
                    }
                    all.push_back({ tier, heat, miss });
                    if (tier == 0) out.n_vram++;
                    else if (tier == 1) out.n_ram++;
                    else out.n_disk++;
                }
            }
        }
        if (all.empty()) {
            return false;
        }

        out.n_total          = (int32_t) all.size();
        out.pinned_bytes     = pins.pinned_bytes;
        out.total_blob_bytes = total_blob_b;

        const int32_t n_cells = std::min<int32_t>((int32_t) all.size(), max_cells);
        out.n_cells = n_cells;
        for (int32_t i = 0; i < n_cells; ++i) {
            const size_t idx = (size_t) i * all.size() / (size_t) n_cells;
            out.tier[i] = all[idx].tier;
            out.heat[i] = all[idx].heat;
            out.miss[i] = all[idx].miss;
        }
        return true;
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t pin_mib) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, pin_mib)) {
}

llama_moe_cache::~llama_moe_cache() = default;

bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = llama_moe_cache_layer_experts(layer);
        if (std::any_of(experts.begin(), experts.end(), llama_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (ggml_tensor * cached = pimpl->get_experts(b)) {
                res.push_back(cached);
            }
        }
    }
    return res;
}

void llama_moe_cache::set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const {
    const auto * b = pimpl->find_binding(w, il);
    if (b == nullptr || !pimpl->is_borrowed(pimpl->layers[b->il].ig)) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(b->il);
    GGML_ASSERT(ggml_backend_supports_op(backend, mm));
    ggml_backend_sched_set_tensor_backend(g.sched, mm, backend);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || llama_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> llama_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        return {};
    };

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool two_pass_ok = !layer.biases && g.loras->empty();
    const bool prefix_ok = ig < 0 || pimpl->groups[ig].n_pinned == 0 ||
        (two_pass_ok && cpu_part && pimpl->groups[ig].dev.carry != nullptr);
    const bool in_graph = ig >= 0 && prefix_ok && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        auto input = std::make_unique<impl::input>(pimpl.get(), ig, in_graph);
        input->spare = impl::host_threads_spare(g.cparams, g.ubatch.n_tokens);
        g.res->add_input(std::move(input));
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps || layer.weight_before_ffn ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        ggml_tensor * mm  = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        g.set_prec_mm_id(mm, w);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the layers that can have a CPU part leave the CPU share of their misses to the host, as with a slot map
        const bool share = cpu_map != nullptr && pimpl->groups[ig].dev.carry != nullptr;
        if (share) {
            pimpl->hp.n_threads_next.store(impl::host_threads(g.cparams, g.ubatch.n_tokens));
        }

        // looped layers share the cache entries of the layer that owns their experts
        const int32_t key_il = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
        const auto & grp = pimpl->groups[ig];

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();
        const bool use_skip = pimpl->skip_misses_mode > 0 && grp.dev.ok && two_pass && grp.dev.fill_buf != nullptr && il == key_il;
        const bool use_delayed = !use_skip && grp.dev.delayed && share && two_pass && grp.dev.fill_buf != nullptr && il == key_il;
        const bool async_fill = use_delayed || (use_skip && pimpl->skip_misses_mode == 1);

        ggml_tensor * fill_slice = nullptr;
        int32_t assign_flags = 0;
        if (use_skip || use_delayed) {
            const int64_t n_ids = ggml_nelements(ids);
            const int64_t n_log = impl::max_in_graph * pimpl->n_expert_used;
            fill_slice = ggml_view_2d(ctx0, grp.dev.fill_buf, n_ids, 2, (size_t) n_ids * sizeof(int32_t),
                (size_t) il * (size_t) (2 * n_log) * sizeof(int32_t));
            assign_flags = (use_skip ? 2 : 0) | (async_fill ? (1 | ((pimpl->delayed_max_promote & 0xff) << 8)) : 0);
        }

        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, grp, key_il, ids, share, fill_slice, assign_flags);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        // in delayed/skip_promote mode, copies read fill_slice (persistent per-layer slice in g.dev.buf) on a fixed per-bank stream
        // with assign as an explicit DAG dependency, so ctx.stream() never waits on fills until end-of-graph
        const bool do_fill = !use_skip || async_fill;
        ggml_tensor * filled = (use_skip || use_delayed) ? fill_slice : assign;
        ggml_tensor * dep_assign = async_fill ? assign : nullptr;
        ggml_tensor * blob_bank = nullptr;
        if (grp.is_blob) {
            blob_bank = pimpl->is_borrowed(ig)
                ? (pimpl->build_has_banks(grp.id) ? pimpl->borrow_build->devs[grp.id].blob_bank : nullptr)
                : grp.blob_bank;
        }
        if (do_fill) {
            if (grp.is_blob && blob_bank != nullptr && !pimpl->layers[il].experts.empty() && pimpl->layers[il].experts[0] != nullptr) {
                // Ashlar 1-DMA in-graph fill: one contiguous expert blob fill into blob_bank instead of N projection fills
                filled = pimpl->build_fill_blob(ctx0, grp, pimpl->layers[il].experts[0], blob_bank, filled, dep_assign, async_fill ? 1 : 0);
                ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
            } else {
                int32_t bank_idx = 0;
                for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
                    if (w == nullptr) {
                        continue;
                    }
                    const int32_t sidx = async_fill ? (bank_idx % 3) + 1 : 0;
                    filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il), filled, dep_assign, sidx);
                    ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
                    bank_idx++;
                }
            }

            // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
            ggml_build_forward_expand(g.gf, filled);
        }

        // Keep gate and up matmuls adjacent for fusion when 1-DMA blob fill didn't visit each view separately
        if ((grp.is_blob || !do_fill) && layer.gate_exps && layer.up_exps) {
            ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il));
            ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il));
        }

        ggml_tensor * book = pimpl->build_book(ctx0, grp, key_il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass && !use_delayed && !use_skip) {
            res.slots_miss = plane(filled, 3);
        }
        if (share && !use_skip) {
            res.host_ids = plane(assign, 4);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return skip();
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // Keep the gate and up matmuls adjacent for fusion. The in-graph fill already visits both weight views.
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
        void (*between)(void *), void * between_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // the misses that a lookup within the graph leaves to the host: the call comes before the experts of the device,
    // so that the host computes its experts while the device computes the others
    ggml_tensor * ticket = nullptr;
    ggml_tensor * input  = nullptr;
    ggml_tensor * sel    = nullptr;
    if (lookup.host_ids != nullptr) {
        input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
        sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);

        // no part for a graph that is only measured
        const auto * part = pimpl->hp.base != nullptr ? pimpl->get_host_part(g.ctx0, lookup.il, input, sel, build, user_data) : nullptr;
        if (part != nullptr || pimpl->hp.base == nullptr) {
            ticket = pimpl->build_host_call(g.ctx0, lookup.host_ids, sel, input, part);
            ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(lookup.il));
            g.cb(ticket, "ffn_moe_host_call", lookup.il);
            ggml_build_forward_expand(g.gf, ticket);
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    // Optional independent work (e.g. parallel-residual mixer + shared expert) runs here so it overlaps
    // with in-flight cache_fill (PCIe H2D DMA) and host_call (CPU serve()) before joining either.
    auto run_between = [&]() {
        if (between != nullptr) {
            ggml_build_forward_expand(g.gf, experts);
            between(between_data);
            between = nullptr;
        }
    };
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        run_between();
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (ticket != nullptr) {
        run_between();
        experts = pimpl->build_host_add(g.ctx0, experts, ticket, lookup.host_ids, sel, input);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    } else if (lookup.host_ids != nullptr) {
        // the experts of the host read a tensor that is not in host memory: they are computed in the graph, as with a slot map
        ggml_build_forward_expand(g.gf, experts);
        run_between();
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.host_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        run_between();
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    run_between();

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

int64_t llama_moe_cache::pinned_expert_limit(const ggml_tensor * w) const {
    if (w == nullptr) {
        return 0;
    }
    const auto it = pimpl->bindings.find(w);
    if (it == pimpl->bindings.end() || it->second.empty()) {
        return 0;
    }
    const int32_t il = it->second[0].il;
    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return 0;
    }
    const int32_t ig = pimpl->layers[il].ig;
    if (ig < 0 || ig >= (int32_t) pimpl->groups.size()) {
        return 0;
    }
    return pimpl->groups[ig].n_pinned;
}

bool llama_moe_cache::is_expert_cached(ggml_backend_t backend, const ggml_tensor * w, int64_t e) {
    return pimpl->is_expert_cached(backend, w, e);
}

bool llama_moe_cache::upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (w == nullptr || w->data == nullptr || size == 0) {
        return false;
    }
    if (pimpl->is_host_pinned_range(backend, w, offset, size)) {
        return false;
    }
    if (pimpl->reader) {
        pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
        return true;
    }
    if (ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) == nullptr) {
        return false;
    }
    pimpl->staged_uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size, size, size, 1 });
    return true;
}

bool llama_moe_cache::upload_experts_strided(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst,
        size_t src_offs, size_t src_stride, size_t dst_offs, size_t dst_stride, size_t width, size_t count) {
    if (w == nullptr || w->data == nullptr || width == 0 || count == 0) {
        return false;
    }
    static const bool stage_all = []() {
        const char * e = std::getenv("LLAMA_MOE_CACHE_STAGE_ALL");
        return e != nullptr && *e != '\0' && std::atoi(e) != 0;
    }();
    const size_t src_span = (count - 1) * src_stride + width;
    const bool range_pinned = pimpl->is_host_pinned_range(backend, w, src_offs, src_span);
    if (!stage_all && range_pinned) {
        return false;
    }
    if (pimpl->reader && !range_pinned) {
        for (size_t k = 0; k < count; ++k) {
            pimpl->uploads.push_back({ dst, dst_offs + k*dst_stride, (const uint8_t *) w->data + src_offs + k*src_stride, width });
        }
        return true;
    }
    if (ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) == nullptr) {
        return false;
    }
    pimpl->staged_uploads.push_back({ dst, dst_offs, (const uint8_t *) w->data + src_offs, src_stride, dst_stride, width, count });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
    if (!pimpl->staged_uploads.empty()) {
        pimpl->stager.upload(backend, pimpl->staged_uploads);
        pimpl->staged_uploads.clear();
    }
}

void llama_moe_cache::warmup() {
    pimpl->warmup();
}

uint32_t llama_moe_cache::borrow_n_tokens() const {
    return pimpl->borrow_n_tokens;
}

uint32_t llama_moe_cache::borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev) {
    if (model.hparams.n_expert == 0 || ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) != SIZE_MAX) {
        return 0;
    }
    uint32_t n_tokens = (uint32_t) impl::max_batch;
    while (n_tokens > 0 && impl::offloads(dev, model.hparams.n_expert_used_max(), n_tokens)) {
        n_tokens--;
    }
    return n_tokens;
}

std::vector<ggml_backend_t> llama_moe_cache::borrow_backends() const {
    return pimpl->borrow_backends();
}

void llama_moe_cache::borrow(ggml_backend_t backend, size_t size, bool plan_only) {
    pimpl->borrow(backend, size, plan_only);
}

size_t llama_moe_cache::borrow_size(ggml_backend_dev_t dev) const {
    return pimpl->borrow_size(dev);
}

bool llama_moe_cache::borrow_active() const {
    return pimpl->borrow_active();
}

void llama_moe_cache::borrow_invalidate() {
    for (auto & d : pimpl->devices) {
        d.borrow.buf             = nullptr;
        d.borrow.clobbered_slots = 0;
        d.borrow.clobbered_zero  = false;
    }
}

void llama_moe_cache::build_borrow(const llm_graph_context & g, bool decoder) const {
    pimpl->build_borrow(g, decoder);
}

llama_test_moe_cache_borrow_info llama_moe_cache::borrow_info(ggml_backend_dev_t dev) const {
    llama_test_moe_cache_borrow_info res = {};
    res.n_tokens = pimpl->borrow_n_tokens;
    for (const auto & d : pimpl->devices) {
        if (ggml_backend_get_device(d.backend) != dev) {
            continue;
        }
        if (d.borrow.ig >= 0) {
            res.n_layers = (int32_t) pimpl->groups[d.borrow.ig].layers.size();
        }
        res.n_fill = d.n_fill;
    }
    return res;
}

int32_t llama_moe_cache::vram_resize(int32_t device_idx, int64_t reserve_mib) {
    return pimpl->vram_resize(device_idx, reserve_mib);
}

bool llama_moe_cache::vram_get_status(llama_moe_cache_vram_status & status) const {
    return pimpl->vram_get_status(status);
}

bool llama_moe_cache::sample_map(llama_moe_cache_expert_map & out_map, int32_t max_cells) const {
    return pimpl->sample_map(out_map, max_cells);
}

void llama_moe_cache::set_skip_misses(int mode) {
    pimpl->skip_misses_mode = std::clamp(mode, 0, 2);
    if (pimpl->skip_misses_mode > 0) {
        LLAMA_LOG_INFO("llama_moe_cache: GPU-only skip-miss mode enabled (mode=%d: %s)\n",
            pimpl->skip_misses_mode,
            pimpl->skip_misses_mode == 1 ? "skip misses + async delayed promotions" : "static skip misses");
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
    if (pimpl->hp.buf) {
        res[ggml_backend_buffer_get_type(pimpl->hp.buf.get())] += pimpl->hp.size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    for (const auto & [backend, st] : pimpl->stager.stages) {
        if (st.buf) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model * model, ggml_backend_dev_t dev) {
    return llama_moe_cache::borrow_n_tokens(*model, dev);
}
