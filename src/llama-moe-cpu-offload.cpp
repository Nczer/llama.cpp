#include "llama-moe-cpu-offload.h"
#include "llama-impl.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void moe_cpu_pause() { _mm_pause(); }
#elif defined(__aarch64__)
static inline void moe_cpu_pause() { __asm__ __volatile__("yield"); }
#else
static inline void moe_cpu_pause() {}
#endif

namespace {

constexpr int64_t kSpinHotUs = 5000; // stay hot-spinning 5 ms between layers (~full 40-layer step), then sleep

// 32-element activation quantization for Q6_K (matches CUDA Q8_1 block granularity instead of
// ggml-cpu's 256-element Q8_K super-block, preventing SwiGLU outlier precision loss).
struct moe_block_q6_K {
    uint8_t     ql[128];
    uint8_t     qh[64];
    int8_t      scales[16];
    ggml_fp16_t d;
};
static_assert(sizeof(moe_block_q6_K) == 210, "moe_block_q6_K layout mismatch");

struct alignas(32) moe_block_q8_32x8 {
    float   d[8];
    int16_t bsums[16];
    int8_t  qs[256];
};

static void quantize_row_q8_32x8(const float * src, void * dst_raw, int32_t n) {
    const int nb = n / 256;
    auto * dst = (moe_block_q8_32x8 *) dst_raw;
    for (int i = 0; i < nb; ++i) {
        const float * x = src + (size_t) i * 256;
        auto & y = dst[i];
        for (int b = 0; b < 8; ++b) {
            const float * xb = x + b * 32;
            float amax = 0.0f;
            for (int m = 0; m < 32; ++m) {
                const float av = std::fabs(xb[m]);
                if (av > amax) {
                    amax = av;
                }
            }
            const float d  = amax * (1.0f / 127.0f);
            const float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
            y.d[b] = d;
            int32_t s0 = 0;
            int32_t s1 = 0;
            int8_t * qb = y.qs + b * 32;
            for (int m = 0; m < 16; ++m) {
                const int32_t v = (int32_t) std::lrintf(xb[m] * id);
                qb[m] = (int8_t) v;
                s0 += v;
            }
            for (int m = 16; m < 32; ++m) {
                const int32_t v = (int32_t) std::lrintf(xb[m] * id);
                qb[m] = (int8_t) v;
                s1 += v;
            }
            y.bsums[2 * b + 0] = (int16_t) s0;
            y.bsums[2 * b + 1] = (int16_t) s1;
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma,f16c")))
static void vec_dot_q6_K_q8_32_avx2(int n, float * __restrict s, size_t, const void * __restrict vx, size_t, const void * __restrict vy, size_t, int) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
    };

    const auto * __restrict x = (const moe_block_q6_K *) vx;
    const auto * __restrict y = (const moe_block_q8_32x8 *) vy;
    const int nb = n / 256;

    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i mc0 = _mm256_set1_epi8(-64);

    __m256 acc0  = _mm256_setzero_ps();
    __m256 acc1  = _mm256_setzero_ps();
    __m256 sub_v = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const __m256 x_dv = _mm256_set1_ps(_cvtsh_ss(x[i].d));
        const __m256 yd   = _mm256_mul_ps(x_dv, _mm256_loadu_ps(y[i].d));
        const __m128i scales = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m256i q8sub  = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales)), 5);
        sub_v = _mm256_fmadd_ps(yd, _mm256_cvtepi32_ps(q8sub), sub_v);

        const uint8_t * __restrict q4 = x[i].ql;
        const uint8_t * __restrict qh = x[i].qh;
        const int8_t  * __restrict q8 = y[i].qs;
        alignas(32) float df[8];
        _mm256_store_ps(df, yd);

        int is = 0;
        for (int j = 0; j < 2; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i *) qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3),  4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, mc0), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;

            __m256i p_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) k_shuffle + is + 0))), _mm256_maddubs_epi16(q4_0, q8_0));
            __m256i p_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) k_shuffle + is + 1))), _mm256_maddubs_epi16(q4_1, q8_1));
            __m256i p_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) k_shuffle + is + 2))), _mm256_maddubs_epi16(q4_2, q8_2));
            __m256i p_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) k_shuffle + is + 3))), _mm256_maddubs_epi16(q4_3, q8_3));

            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(df + is + 0), _mm256_cvtepi32_ps(p_0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(df + is + 1), _mm256_cvtepi32_ps(p_1), acc1);
            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(df + is + 2), _mm256_cvtepi32_ps(p_2), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(df + is + 3), _mm256_cvtepi32_ps(p_3), acc1);

            is += 4;
        }
    }

    const __m256 acc = _mm256_sub_ps(_mm256_add_ps(acc0, acc1), sub_v);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    const __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    sum4 = _mm_add_ss(sum4, _mm_shuffle_ps(sum4, sum4, 1));
    *s = _mm_cvtss_f32(sum4);
}
#endif

static void vec_dot_q6_K_q8_32_scalar(int n, float * __restrict s, size_t, const void * __restrict vx, size_t, const void * __restrict vy, size_t, int) {
    const auto * __restrict x = (const moe_block_q6_K *) vx;
    const auto * __restrict y = (const moe_block_q8_32x8 *) vy;
    const int nb = n / 256;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float x_d = ggml_fp16_to_fp32(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        const int8_t  * q8 = y[i].qs;
        for (int j = 0; j < 2; ++j) {
            const int b_base = j * 4;
            int32_t sums[8] = {};
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                sums[0 + is] += (int32_t) q1 * (int32_t) q8[l +  0];
                sums[2 + is] += (int32_t) q2 * (int32_t) q8[l + 32];
                sums[4 + is] += (int32_t) q3 * (int32_t) q8[l + 64];
                sums[6 + is] += (int32_t) q4 * (int32_t) q8[l + 96];
            }
            for (int k = 0; k < 4; ++k) {
                const int b = b_base + k;
                const int32_t block_sum = sums[2 * k + 0] * sc[2 * k + 0] + sums[2 * k + 1] * sc[2 * k + 1];
                sumf += x_d * y[i].d[b] * (float) block_sum;
            }
            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
        }
    }
    *s = sumf;
}

static ggml_vec_dot_t get_q6_K_q8_32_dot() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        return vec_dot_q6_K_q8_32_avx2;
    }
#endif
    return vec_dot_q6_K_q8_32_scalar;
}

static size_t act_row_size_for_weight(ggml_type wt, int32_t n) {
    if (wt == GGML_TYPE_Q6_K && (n % 256) == 0) {
        return (size_t) (n / 256) * sizeof(moe_block_q8_32x8);
    }
    const ggml_type vt = ggml_get_type_traits_cpu(wt)->vec_dot_type;
    return ggml_row_size(vt, n);
}

static ggml_vec_dot_t vec_dot_for_weight(ggml_type wt, int32_t n) {
    if (wt == GGML_TYPE_Q6_K && (n % 256) == 0) {
        return get_q6_K_q8_32_dot();
    }
    return ggml_get_type_traits_cpu(wt)->vec_dot;
}

static void quantize_input_for_weight(
        const float * src,
        int32_t n,
        ggml_type wt,
        uint8_t * dst_buf,
        const void *& out_ptr) {
    if (wt == GGML_TYPE_Q6_K && (n % 256) == 0) {
        quantize_row_q8_32x8(src, dst_buf, n);
        out_ptr = dst_buf;
        return;
    }
    const ggml_type vt = ggml_get_type_traits_cpu(wt)->vec_dot_type;
    if (vt == GGML_TYPE_F32) {
        out_ptr = src;
        return;
    }
    const auto * qtr = ggml_get_type_traits_cpu(vt);
    qtr->from_float(src, dst_buf, n);
    out_ptr = dst_buf;
}

inline bool type_supported_cpu(ggml_type t) {
    if (t == GGML_TYPE_COUNT) {
        return false;
    }
    const auto * tr = ggml_get_type_traits_cpu(t);
    if (tr == nullptr || tr->vec_dot == nullptr) {
        return false;
    }
    if (tr->vec_dot_type == GGML_TYPE_F32) {
        return true;
    }
    const auto * qtr = ggml_get_type_traits_cpu(tr->vec_dot_type);
    return qtr != nullptr && qtr->from_float != nullptr;
}

} // namespace

struct llama_moe_cpu_offload::impl {
    ggml_backend_buffer_t buf = nullptr;
    ggml_moe_cpu_doorbell * db = nullptr;
    float * h_x = nullptr;
    float * h_y = nullptr;

    std::vector<llama_moe_cpu_layer_desc> layers;
    int32_t max_embd = 0;
    int32_t max_ff   = 0;
    int32_t n_threads = 1;
    int32_t max_hits  = 1;
    int32_t max_exp   = 6;

    // Pre-allocated scratch buffers (never reallocated on hot path)
    std::vector<uint8_t> x_q_gate;
    std::vector<uint8_t> x_q_up;
    size_t x_q_stride = 0;

    std::vector<float>   mid_f32;
    std::vector<uint8_t> mid_q;
    size_t mid_q_stride = 0;

    // Current job snapshot (written by lead thread before waking siblings)
    const llama_moe_cpu_layer_desc * cur_layer = nullptr;
    int32_t cur_n_pairs = 0;
    int32_t cur_pair_exp[GGML_MOE_CPU_MAX_PAIRS] = {};
    int32_t cur_pair_tok[GGML_MOE_CPU_MAX_PAIRS] = {};
    const void * cur_x_gate[GGML_MOE_CPU_MAX_TOKENS] = {};
    const void * cur_x_up[GGML_MOE_CPU_MAX_TOKENS]   = {};
    const void * cur_mid_q[GGML_MOE_CPU_MAX_PAIRS]   = {};
    ggml_vec_dot_t cur_dot_gate = nullptr;
    ggml_vec_dot_t cur_dot_up   = nullptr;
    ggml_vec_dot_t cur_dot_down = nullptr;

    // Thread pool synchronization
    std::thread lead_thread;
    std::vector<std::thread> sibling_threads;
    std::atomic<bool> stop{false};

    // Sibling barrier (two-phase per layer: phase 1 = gate+up+SiLU, phase 2 = down)
    std::atomic<uint64_t> phase1_gen{0};
    std::atomic<uint64_t> phase2_gen{0};
    std::atomic<int32_t>  phase1_done{0};
    std::atomic<int32_t>  phase2_done{0};

    std::mutex park_mtx;
    std::condition_variable park_cv;
    std::atomic<bool> siblings_parked{false};

    impl(ggml_backend_buffer_type_t uva_buft,
         std::vector<llama_moe_cpu_layer_desc> layers_in,
         int32_t max_embd_in,
         int32_t max_ff_in,
         int32_t n_threads_in,
         int32_t max_hits_in,
         int32_t max_exp_in)
        : layers(std::move(layers_in))
        , max_embd(max_embd_in)
        , max_ff(max_ff_in)
        , n_threads(std::clamp(n_threads_in, 1, 32))
        , max_hits(std::clamp(max_hits_in, 0, GGML_MOE_CPU_MAX_TOKENS))
        , max_exp(std::clamp(max_exp_in, 0, GGML_MOE_CPU_MAX_PAIRS)) {
        if (uva_buft == nullptr || max_embd <= 0 || max_ff <= 0 || max_hits <= 0 || max_exp <= 0) {
            return;
        }
        ggml_cpu_init();

        bool any_layer = false;
        size_t max_x_stride = (size_t) max_embd * sizeof(float);
        size_t max_m_stride = (size_t) max_ff * sizeof(float);
        for (auto & l : layers) {
            if (l.gate_data != nullptr && l.up_data != nullptr && l.down_data != nullptr &&
                l.n_embd > 0 && l.n_embd <= max_embd && l.n_ff > 0 && l.n_ff <= max_ff &&
                type_supported_cpu(l.gate_type) && type_supported_cpu(l.up_type) && type_supported_cpu(l.down_type)) {
                l.supported = true;
                any_layer = true;
                for (ggml_type wt : { l.gate_type, l.up_type }) {
                    max_x_stride = std::max(max_x_stride, act_row_size_for_weight(wt, l.n_embd));
                }
                max_m_stride = std::max(max_m_stride, act_row_size_for_weight(l.down_type, l.n_ff));
            } else {
                l.supported = false;
            }
        }
        if (!any_layer) {
            return;
        }

        const size_t total_bytes = ggml_moe_cpu_doorbell_total_bytes(max_embd);
        buf = ggml_backend_buft_alloc_buffer(uva_buft, total_bytes);
        if (buf == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cpu_offload: failed to allocate %.2f KiB UVA doorbell\n", total_bytes / 1024.0);
            return;
        }
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
        std::memset(base, 0, total_bytes);
        db  = (ggml_moe_cpu_doorbell *) base;
        h_x = (float *) (base + ggml_moe_cpu_doorbell_x_offset());
        h_y = (float *) (base + ggml_moe_cpu_doorbell_y_offset(max_embd));

        x_q_stride   = (max_x_stride + 63u) & ~((size_t) 63u);
        mid_q_stride = (max_m_stride + 63u) & ~((size_t) 63u);
        x_q_gate.resize((size_t) GGML_MOE_CPU_MAX_TOKENS * x_q_stride);
        x_q_up.resize((size_t) GGML_MOE_CPU_MAX_TOKENS * x_q_stride);
        mid_f32.resize((size_t) GGML_MOE_CPU_MAX_PAIRS * (size_t) max_ff);
        mid_q.resize((size_t) GGML_MOE_CPU_MAX_PAIRS * mid_q_stride);

        sibling_threads.reserve((size_t) (n_threads - 1));
        for (int32_t t = 1; t < n_threads; ++t) {
            sibling_threads.emplace_back([this, t]() { sibling_loop(t); });
        }
        lead_thread = std::thread([this]() { lead_loop(); });

        LLAMA_LOG_INFO("llama_moe_cpu_offload: active (threads=%d, max_hits=%d, max_exp=%d, doorbell=%.1f KiB)\n",
                n_threads, max_hits, max_exp, total_bytes / 1024.0);
    }

    ~impl() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(park_mtx);
            siblings_parked.store(false, std::memory_order_release);
        }
        park_cv.notify_all();
        if (lead_thread.joinable()) {
            lead_thread.join();
        }
        for (auto & th : sibling_threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
    }

    void work_phase1(int32_t tid) {
        const auto & l = *cur_layer;
        const int32_t n_ff   = l.n_ff;
        const int32_t n_embd = l.n_embd;
        const int32_t total  = cur_n_pairs * n_ff;
        const int32_t c0     = (total * tid) / n_threads;
        const int32_t c1     = (total * (tid + 1)) / n_threads;

        for (int32_t idx = c0; idx < c1; ++idx) {
            const int32_t p = idx / n_ff;
            const int32_t r = idx - p * n_ff;
            const int32_t e = cur_pair_exp[p];
            const int32_t t = cur_pair_tok[p];

            float g = 0.0f;
            float u = 0.0f;
            cur_dot_gate(n_embd, &g, 0, l.gate_data + (size_t) e * l.gate_nb2 + (size_t) r * l.gate_nb1, 0, cur_x_gate[t], 0, 1);
            cur_dot_up  (n_embd, &u, 0, l.up_data   + (size_t) e * l.up_nb2   + (size_t) r * l.up_nb1,   0, cur_x_up[t],   0, 1);
            mid_f32[idx] = (g / (1.0f + std::exp(-g))) * u;
        }
    }

    void work_phase2(int32_t tid) {
        const auto & l = *cur_layer;
        const int32_t n_ff   = l.n_ff;
        const int32_t n_embd = l.n_embd;
        const int32_t total  = cur_n_pairs * n_embd;
        const int32_t c0     = (total * tid) / n_threads;
        const int32_t c1     = (total * (tid + 1)) / n_threads;

        for (int32_t idx = c0; idx < c1; ++idx) {
            const int32_t p = idx / n_embd;
            const int32_t r = idx - p * n_embd;
            const int32_t e = cur_pair_exp[p];

            cur_dot_down(n_ff, &h_y[(size_t) p * (size_t) max_embd + (size_t) r], 0,
                    l.down_data + (size_t) e * l.down_nb2 + (size_t) r * l.down_nb1, 0,
                    cur_mid_q[p], 0, 1);
        }
    }

    void sibling_loop(int32_t tid) {
        uint64_t g1 = 0;
        uint64_t g2 = 0;
        auto last_active = std::chrono::steady_clock::now();

        while (true) {
            while (phase1_gen.load(std::memory_order_acquire) == g1) {
                if (stop.load(std::memory_order_relaxed)) {
                    return;
                }
                if (siblings_parked.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(park_mtx);
                    park_cv.wait(lk, [&]() {
                        return !siblings_parked.load(std::memory_order_acquire) ||
                               phase1_gen.load(std::memory_order_acquire) != g1 ||
                               stop.load(std::memory_order_relaxed);
                    });
                    if (stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    last_active = std::chrono::steady_clock::now();
                } else {
                    moe_cpu_pause();
                    (void) last_active;
                }
            }
            g1 = phase1_gen.load(std::memory_order_acquire);
            work_phase1(tid);
            phase1_done.fetch_add(1, std::memory_order_release);

            while (phase2_gen.load(std::memory_order_acquire) == g2) {
                if (stop.load(std::memory_order_relaxed)) {
                    return;
                }
                moe_cpu_pause();
            }
            g2 = phase2_gen.load(std::memory_order_acquire);
            work_phase2(tid);
            phase2_done.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_job() {
        const int32_t il       = db->layer_idx;
        const int32_t n_tokens = std::clamp((int32_t) db->n_tokens, 0, GGML_MOE_CPU_MAX_TOKENS);
        const int32_t n_pairs  = std::clamp((int32_t) db->n_pairs,  0, GGML_MOE_CPU_MAX_PAIRS);
        if (il < 0 || il >= (int32_t) layers.size() || !layers[il].supported || n_pairs <= 0 || n_tokens <= 0) {
            return;
        }

        const auto & l = layers[il];
        cur_layer   = &l;
        cur_n_pairs = n_pairs;

        cur_dot_gate = vec_dot_for_weight(l.gate_type, l.n_embd);
        cur_dot_up   = vec_dot_for_weight(l.up_type,   l.n_embd);
        cur_dot_down = vec_dot_for_weight(l.down_type, l.n_ff);

        for (int32_t p = 0; p < n_pairs; ++p) {
            cur_pair_exp[p] = db->expert_id[p];
            cur_pair_tok[p] = db->tok_idx[p];
        }

        // Quantize only the active token inputs
        const bool same_gu_act = (l.gate_type == l.up_type) ||
            (l.gate_type != GGML_TYPE_Q6_K && l.up_type != GGML_TYPE_Q6_K &&
             ggml_get_type_traits_cpu(l.gate_type)->vec_dot_type == ggml_get_type_traits_cpu(l.up_type)->vec_dot_type);
        for (int32_t t = 0; t < n_tokens; ++t) {
            if (db->tok_mask[t] == 0) {
                continue;
            }
            const float * xt = h_x + (size_t) t * (size_t) max_embd;
            quantize_input_for_weight(xt, l.n_embd, l.gate_type, x_q_gate.data() + (size_t) t * x_q_stride, cur_x_gate[t]);
            if (same_gu_act) {
                cur_x_up[t] = cur_x_gate[t];
            } else {
                quantize_input_for_weight(xt, l.n_embd, l.up_type, x_q_up.data() + (size_t) t * x_q_stride, cur_x_up[t]);
            }
        }

        if (n_threads > 1) {
            if (siblings_parked.load(std::memory_order_relaxed)) {
                {
                    std::lock_guard<std::mutex> lk(park_mtx);
                    siblings_parked.store(false, std::memory_order_release);
                }
                park_cv.notify_all();
            }
            phase1_done.store(0, std::memory_order_relaxed);
            phase1_gen.fetch_add(1, std::memory_order_release);
            work_phase1(0);
            while (phase1_done.load(std::memory_order_acquire) < n_threads - 1) {
                moe_cpu_pause();
            }

            for (int32_t p = 0; p < n_pairs; ++p) {
                quantize_input_for_weight(
                        mid_f32.data() + (size_t) p * (size_t) l.n_ff, l.n_ff,
                        l.down_type, mid_q.data() + (size_t) p * mid_q_stride, cur_mid_q[p]);
            }

            phase2_done.store(0, std::memory_order_relaxed);
            phase2_gen.fetch_add(1, std::memory_order_release);
            work_phase2(0);
            while (phase2_done.load(std::memory_order_acquire) < n_threads - 1) {
                moe_cpu_pause();
            }
        } else {
            work_phase1(0);
            for (int32_t p = 0; p < n_pairs; ++p) {
                quantize_input_for_weight(
                        mid_f32.data() + (size_t) p * (size_t) l.n_ff, l.n_ff,
                        l.down_type, mid_q.data() + (size_t) p * mid_q_stride, cur_mid_q[p]);
            }
            work_phase2(0);
        }
    }

    void lead_loop() {
        uint32_t seen_seq = 0;
        auto last_active = std::chrono::steady_clock::now();
        bool parked = false;

        while (!stop.load(std::memory_order_relaxed)) {
            const uint32_t cur_seq = __atomic_load_n(&db->kick_seq, __ATOMIC_ACQUIRE);
            if (cur_seq != seen_seq) {
                execute_job();
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&db->done_seq, cur_seq, __ATOMIC_RELEASE);
                seen_seq = cur_seq;
                last_active = std::chrono::steady_clock::now();
                parked = false;
                continue;
            }

            if (!parked) {
                moe_cpu_pause();
                const auto now = std::chrono::steady_clock::now();
                const auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(now - last_active).count();
                if (idle_us >= kSpinHotUs) {
                    parked = true;
                    if (n_threads > 1) {
                        std::lock_guard<std::mutex> lk(park_mtx);
                        siblings_parked.store(true, std::memory_order_release);
                    }
                }
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
    }
};

llama_moe_cpu_offload::llama_moe_cpu_offload(
        ggml_backend_buffer_type_t uva_buft,
        std::vector<llama_moe_cpu_layer_desc> layers,
        int32_t max_embd,
        int32_t max_ff,
        int32_t n_threads,
        int32_t max_hits,
        int32_t max_exp)
    : pimpl(new impl(uva_buft, std::move(layers), max_embd, max_ff, n_threads, max_hits, max_exp)) {}

llama_moe_cpu_offload::~llama_moe_cpu_offload() = default;

bool llama_moe_cpu_offload::ok() const { return pimpl && pimpl->db != nullptr; }

bool llama_moe_cpu_offload::layer_supported(int32_t il) const {
    return ok() && il >= 0 && il < (int32_t) pimpl->layers.size() && pimpl->layers[il].supported;
}

ggml_moe_cpu_doorbell * llama_moe_cpu_offload::doorbell() const { return pimpl ? pimpl->db : nullptr; }
int32_t llama_moe_cpu_offload::max_hits() const { return pimpl ? pimpl->max_hits : 0; }
int32_t llama_moe_cpu_offload::max_exp()  const { return pimpl ? pimpl->max_exp  : 0; }
int32_t llama_moe_cpu_offload::max_embd() const { return pimpl ? pimpl->max_embd : 0; }
uint32_t llama_moe_cpu_offload::total_cpu_experts() const { return ok() ? __atomic_load_n(&pimpl->db->total_cpu_experts, __ATOMIC_RELAXED) : 0; }
uint32_t llama_moe_cpu_offload::total_cpu_pairs()   const { return ok() ? __atomic_load_n(&pimpl->db->total_cpu_pairs,   __ATOMIC_RELAXED) : 0; }
