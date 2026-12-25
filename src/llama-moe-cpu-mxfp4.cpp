#include "llama-moe-cpu-mxfp4.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__F16C__)
#include <immintrin.h>
#define LLAMA_MOE_MXFP4_AVX512 1
#else
#define LLAMA_MOE_MXFP4_AVX512 0
#endif

namespace {

constexpr int kMaxTokens   = 8;
constexpr int kMaxN        = 16384;
constexpr int kUpRowTile   = 64; // 2 block_q8_0 blocks per tile
constexpr int kDownRowTile = 32;

struct block_mxfp4_local {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(block_mxfp4_local) == 17, "block_mxfp4 size mismatch");

struct block_q8_0_local {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0_local) == 34, "block_q8_0 size mismatch");

alignas(16) constexpr int8_t kValuesMxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct E8M0HalfLut {
    float v[256];
    E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            std::memcpy(&v[x], &bits, sizeof(float));
        }
    }
};
static const E8M0HalfLut & e8m0_lut() {
    static const E8M0HalfLut lut;
    return lut;
}

#if LLAMA_MOE_MXFP4_AVX512

struct alignas(64) TokPair512 {
    __m512i a;
    __m512  d;
};

inline float h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

inline uint16_t f2h(float f) {
    return (uint16_t) _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline void quantize_block_q8_0(const float * x, block_q8_0_local * dst) {
    const __m512 v0 = _mm512_loadu_ps(x);
    const __m512 v1 = _mm512_loadu_ps(x + 16);
    const __m512 m = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
    const float amax = _mm512_reduce_max_ps(m);

    const float d  = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    dst->d = f2h(d);

    const __m512 vid = _mm512_set1_ps(id);
    const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid));
    const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
    const __m128i b0 = _mm512_cvtsepi32_epi8(i0);
    const __m128i b1 = _mm512_cvtsepi32_epi8(i1);
    _mm_storeu_si128((__m128i *) (dst->qs + 0),  b0);
    _mm_storeu_si128((__m128i *) (dst->qs + 16), b1);
}

inline void quantize_row_q8_0(const float * x, block_q8_0_local * y, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        quantize_block_q8_0(x + i * 32, y + i);
    }
}

inline void decode_pair(const block_mxfp4_local * x, const __m512i values, const __m256i m4b,
                        __m512i & sw, __m512i & aw, __m512 & ws) {
    const __m128i q0 = _mm_loadu_si128((const __m128i *) x[0].qs);
    const __m128i q1 = _mm_loadu_si128((const __m128i *) x[1].qs);
    const __m256i q  = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i codes = _mm512_shuffle_i64x2(lh, lh, _MM_SHUFFLE(3, 1, 2, 0));
    sw = _mm512_shuffle_epi8(values, codes);
    aw = _mm512_abs_epi8(sw);
    const float * lut = e8m0_lut().v;
    const __m256 s0 = _mm256_set1_ps(lut[x[0].e]);
    const __m256 s1 = _mm256_set1_ps(lut[x[1].e]);
    ws = _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
}

template <int NT>
inline void prep_tokens(const block_q8_0_local * const * y, int npairs, TokPair512 * tb) {
    for (int ip = 0; ip < npairs; ++ip) {
        for (int t = 0; t < NT; ++t) {
            TokPair512 & dst = tb[(size_t) ip * NT + t];
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[t][2 * ip + 0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[t][2 * ip + 1].qs);
            dst.a = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ip + 0].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ip + 1].d));
            dst.d = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
        }
    }
}

template <int R, int NT>
inline void rows_dot(const block_mxfp4_local * const * w, int npairs, const TokPair512 * tb, float (*res)[kMaxTokens]) {
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kValuesMxfp4));
    const __m256i m4b    = _mm256_set1_epi8(0x0f);
    const __m512i zero   = _mm512_setzero_si512();
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k) {
        for (int t = 0; t < NT; ++t) {
            acc[k][t] = _mm512_setzero_ps();
        }
    }

    for (int ip = 0; ip < npairs; ++ip) {
        __m512i sw[R], aw[R];
        __m512  ws[R];
        for (int k = 0; k < R; ++k) {
            decode_pair(w[k] + 2 * ip, values, m4b, sw[k], aw[k], ws[k]);
        }
        const TokPair512 * tk = tb + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = tk[t].a;
            const __m512  d = tk[t].d;
            for (int k = 0; k < R; ++k) {
                const __m512i sa = _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(sw[k]), zero, a);
                const __m512i p  = _mm512_dpbusd_epi32(zero, aw[k], sa);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }

    for (int k = 0; k < R; ++k) {
        for (int t = 0; t < NT; ++t) {
            const __m256 lo = _mm512_castps512_ps256(acc[k][t]);
            const __m256 hi = _mm512_extractf32x8_ps(acc[k][t], 1);
            res[k][t] = hsum8(_mm256_add_ps(lo, hi));
        }
    }
}

inline float relu_clamp_sqr(float x, float limit, float inv_limit) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    if (limit > 0.0f) {
        x = limit * std::tanh(x * inv_limit);
        if (x <= 0.0f) {
            return 0.0f;
        }
    }
    return x * x;
}

template <int NT>
void run_up_tile_t(const uint8_t * exp_base, size_t row_stride, int row0, int n_rows, int npairs,
                   const block_q8_0_local * const * in_q8, float limit,
                   block_q8_0_local * const * hid_q8_out) {
    alignas(64) static thread_local TokPair512 tb[kMaxTokens * kMaxN / 64];
    prep_tokens<NT>(in_q8, npairs, tb);

    const float inv_limit = limit > 0.0f ? 1.0f / limit : 0.0f;
    alignas(64) float act[NT][kUpRowTile];

    int r = 0;
    for (; r + 1 < n_rows; r += 2) {
        const block_mxfp4_local * wp[2] = {
            (const block_mxfp4_local *) (exp_base + (size_t) (row0 + r + 0) * row_stride),
            (const block_mxfp4_local *) (exp_base + (size_t) (row0 + r + 1) * row_stride),
        };
        float res[2][kMaxTokens];
        rows_dot<2, NT>(wp, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            act[t][r + 0] = relu_clamp_sqr(res[0][t], limit, inv_limit);
            act[t][r + 1] = relu_clamp_sqr(res[1][t], limit, inv_limit);
        }
    }
    if (r < n_rows) {
        const block_mxfp4_local * wp[1] = {
            (const block_mxfp4_local *) (exp_base + (size_t) (row0 + r) * row_stride),
        };
        float res[1][kMaxTokens];
        rows_dot<1, NT>(wp, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            act[t][r] = relu_clamp_sqr(res[0][t], limit, inv_limit);
        }
    }

    const int blk0 = row0 / 32;
    const int nblk = n_rows / 32;
    for (int t = 0; t < NT; ++t) {
        for (int b = 0; b < nblk; ++b) {
            quantize_block_q8_0(act[t] + b * 32, hid_q8_out[t] + blk0 + b);
        }
    }
}

template <int NT>
void run_down_tile_t(const uint8_t * exp_base, size_t row_stride, int row0, int n_rows, int npairs,
                     const block_q8_0_local * const * hid_q8,
                     float * const * out_ptrs) {
    alignas(64) static thread_local TokPair512 tb[kMaxTokens * kMaxN / 64];
    prep_tokens<NT>(hid_q8, npairs, tb);

    int r = 0;
    for (; r + 1 < n_rows; r += 2) {
        const block_mxfp4_local * wp[2] = {
            (const block_mxfp4_local *) (exp_base + (size_t) (row0 + r + 0) * row_stride),
            (const block_mxfp4_local *) (exp_base + (size_t) (row0 + r + 1) * row_stride),
        };
        float res[2][kMaxTokens];
        rows_dot<2, NT>(wp, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out_ptrs[t][row0 + r + 0] = res[0][t];
            out_ptrs[t][row0 + r + 1] = res[1][t];
        }
    }
    if (r < n_rows) {
        const block_mxfp4_local * wp[1] = {
            (const block_mxfp4_local *) (exp_base + (size_t) (row0 + r) * row_stride),
        };
        float res[1][kMaxTokens];
        rows_dot<1, NT>(wp, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out_ptrs[t][row0 + r] = res[0][t];
        }
    }
}

void dispatch_up_tile(int nt, const uint8_t * exp_base, size_t row_stride, int row0, int n_rows, int npairs,
                      const block_q8_0_local * const * in_q8, float limit,
                      block_q8_0_local * const * hid_q8_out) {
    switch (nt) {
        case 1: run_up_tile_t<1>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 2: run_up_tile_t<2>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 3: run_up_tile_t<3>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 4: run_up_tile_t<4>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 5: run_up_tile_t<5>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 6: run_up_tile_t<6>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 7: run_up_tile_t<7>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        case 8: run_up_tile_t<8>(exp_base, row_stride, row0, n_rows, npairs, in_q8, limit, hid_q8_out); break;
        default: break;
    }
}

void dispatch_down_tile(int nt, const uint8_t * exp_base, size_t row_stride, int row0, int n_rows, int npairs,
                        const block_q8_0_local * const * hid_q8,
                        float * const * out_ptrs) {
    switch (nt) {
        case 1: run_down_tile_t<1>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 2: run_down_tile_t<2>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 3: run_down_tile_t<3>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 4: run_down_tile_t<4>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 5: run_down_tile_t<5>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 6: run_down_tile_t<6>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 7: run_down_tile_t<7>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        case 8: run_down_tile_t<8>(exp_base, row_stride, row0, n_rows, npairs, hid_q8, out_ptrs); break;
        default: break;
    }
}

#endif // LLAMA_MOE_MXFP4_AVX512

struct ExpertGroup {
    int32_t expert_id = 0;
    int32_t nt        = 0;
    int32_t tok[kMaxTokens];
    int32_t slot[kMaxTokens];
    float   weight[kMaxTokens];
};

constexpr int32_t kGenRowTile = 32;

static inline float apply_tail_act(int32_t ffn_op, bool has_gate, float g, float u, float relu_clamp) {
    switch (ffn_op) {
        case LLAMA_MOE_TAIL_OP_RELU_SQR: {
            float x = u;
            if (relu_clamp > 0.0f) {
                x = relu_clamp * std::tanh(x / relu_clamp);
            }
            return x > 0.0f ? x * x : 0.0f;
        }
        case LLAMA_MOE_TAIL_OP_SILU: {
            const float x = has_gate ? g : u;
            const float a = x / (1.0f + std::exp(-x));
            return has_gate ? a * u : a;
        }
        case LLAMA_MOE_TAIL_OP_GELU: {
            const float x = has_gate ? g : u;
            const float a = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
            return has_gate ? a * u : a;
        }
        case LLAMA_MOE_TAIL_OP_GELU_ERF: {
            const float x = has_gate ? g : u;
            const float a = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
            return has_gate ? a * u : a;
        }
        case LLAMA_MOE_TAIL_OP_RELU: {
            const float x = has_gate ? g : u;
            const float a = x > 0.0f ? x : 0.0f;
            return has_gate ? a * u : a;
        }
        default:
            return 0.0f;
    }
}

static bool check_vec_dot_support(ggml_type w_type, int64_t row_len, llama_moe_get_type_traits_cpu_fn get_traits_cpu) {
    if (!get_traits_cpu) {
        return false;
    }
    const auto * tc = get_traits_cpu(w_type);
    if (!tc || !tc->vec_dot) {
        return false;
    }
    const int64_t w_blck = ggml_blck_size(w_type);
    const int64_t q_blck = ggml_blck_size(tc->vec_dot_type);
    if (w_blck <= 0 || q_blck <= 0 || (row_len % w_blck) != 0 || (row_len % q_blck) != 0) {
        return false;
    }
    if (tc->vec_dot_type != GGML_TYPE_F32) {
        const auto * qtc = get_traits_cpu(tc->vec_dot_type);
        if (!qtc || !qtc->from_float) {
            return false;
        }
    }
    return true;
}

static inline void scatter_add_weighted(float * dst, const float * src, float w, int32_t n) {
    int32_t r = 0;
#if LLAMA_MOE_MXFP4_AVX512
    const __m512 vw = _mm512_set1_ps(w);
    for (; r + 15 < n; r += 16) {
        const __m512 a = _mm512_loadu_ps(dst + r);
        const __m512 b = _mm512_loadu_ps(src + r);
        _mm512_storeu_ps(dst + r, _mm512_fmadd_ps(vw, b, a));
    }
#endif
    for (; r < n; ++r) {
        dst[r] += w * src[r];
    }
}

} // namespace

struct llama_moe_mxfp4_pool::impl {
    std::vector<std::thread> workers;
    int32_t n_workers = 0;

    std::atomic<uint64_t> epoch{0};
    std::atomic<int32_t>  phase{0}; // 1 = up, 2 = down
    std::atomic<int32_t>  next_task{0};
    std::atomic<int32_t>  workers_done{0};
    std::atomic<int32_t>  total_tasks{0};
    std::atomic<bool>     stop{false};

    std::mutex              cv_mtx;
    std::condition_variable cv;
    std::atomic<int32_t>    sleeping{0};

    // Per-call shared state (written by caller before publishing epoch)
    llama_moe_mxfp4_spec          spec;
    std::vector<ExpertGroup>      groups;
    std::vector<ExpertGroup>      all_groups;
    std::vector<block_q8_0_local> in_q8;  // [n_tokens * (n_in / 32)]
    std::vector<block_q8_0_local> hid_q8; // [groups.size() * kMaxTokens * (n_ff / 32)]
    std::vector<float>            tmp_out;
    const float                 * quant_src = nullptr;
    int32_t                       quant_n_tok = 0;
    int32_t up_tiles_per_exp   = 0;
    int32_t down_tiles_per_exp = 0;
    int32_t in_blocks          = 0;
    int32_t ff_blocks          = 0;

    // Generic vec_dot prefill-tail state (3-matrix / K-quants / non-MXFP4)
    llama_moe_mxfp4_weighted_spec gen_ws;
    const ggml_type_traits_cpu *  gen_up_tc       = nullptr;
    const ggml_type_traits_cpu *  gen_gate_tc     = nullptr;
    const ggml_type_traits_cpu *  gen_down_tc     = nullptr;
    ggml_from_float_t             gen_in_up_qfn   = nullptr;
    ggml_from_float_t             gen_in_gate_qfn = nullptr;
    ggml_from_float_t             gen_hid_qfn     = nullptr;
    size_t                        gen_in_up_rb    = 0;
    size_t                        gen_in_gate_rb  = 0;
    size_t                        gen_hid_rb      = 0;
    bool                          gen_share_in_q  = true;
    std::vector<uint8_t>          gen_in_up_q;
    std::vector<uint8_t>          gen_in_gate_q;
    std::vector<float>            gen_hid_f32;
    std::vector<uint8_t>          gen_hid_q;
    int32_t                       gen_up_tiles    = 0;
    int32_t                       gen_down_tiles  = 0;
    int32_t                       gen_ng          = 0;

    ~impl() {
        shutdown();
    }

    void shutdown() {
        if (workers.empty()) {
            return;
        }
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mtx);
            cv.notify_all();
        }
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
        n_workers = 0;
    }

    void ensure_workers(int32_t want_workers) {
        want_workers = std::max(0, want_workers);
        if (want_workers == n_workers) {
            return;
        }
        shutdown();
        stop.store(false, std::memory_order_release);
        n_workers = want_workers;
        workers.reserve(n_workers);
        const uint64_t cur_epoch = epoch.load(std::memory_order_acquire);
        for (int32_t i = 0; i < n_workers; ++i) {
            workers.emplace_back([this, cur_epoch]() { worker_loop(cur_epoch); });
        }
    }

    void do_task(int32_t ph, int32_t idx) {
        if (ph == 10) {
            if (idx < quant_n_tok) {
                const float * x = gen_ws.input + (size_t) idx * (size_t) gen_ws.n_in;
                if (gen_in_up_qfn) {
                    gen_in_up_qfn(x, gen_in_up_q.data() + (size_t) idx * gen_in_up_rb, gen_ws.n_in);
                }
                if (!gen_share_in_q && gen_in_gate_qfn) {
                    gen_in_gate_qfn(x, gen_in_gate_q.data() + (size_t) idx * gen_in_gate_rb, gen_ws.n_in);
                }
            }
            return;
        }
        if (ph == 11) {
            const int32_t g_idx  = idx / gen_up_tiles;
            const int32_t tile   = idx % gen_up_tiles;
            const ExpertGroup & g = groups[g_idx];
            const int32_t row0   = tile * kGenRowTile;
            const int32_t n_rows = std::min(kGenRowTile, gen_ws.n_ff - row0);
            const bool fused_gu  = gen_ws.w_gate_up != nullptr;
            const bool has_gate  = fused_gu || gen_ws.w_gate != nullptr;

            const ggml_tensor * t_up   = fused_gu ? gen_ws.w_gate_up : gen_ws.w_up;
            const ggml_tensor * t_gate = fused_gu ? gen_ws.w_gate_up : gen_ws.w_gate;
            const uint8_t * up_base   = (const uint8_t *) t_up->data + (size_t) g.expert_id * t_up->nb[2]
                                      + (fused_gu ? (size_t) gen_ws.n_ff * t_up->nb[1] : 0u);
            const uint8_t * gate_base = has_gate
                ? (const uint8_t *) t_gate->data + (size_t) g.expert_id * t_gate->nb[2]
                : nullptr;

            const void * in_up_ptrs[kMaxTokens];
            const void * in_gate_ptrs[kMaxTokens];
            float      * hid_ptrs[kMaxTokens];
            for (int t = 0; t < g.nt; ++t) {
                const size_t ti = (size_t) g.tok[t];
                in_up_ptrs[t] = gen_in_up_qfn
                    ? (const void *) (gen_in_up_q.data() + ti * gen_in_up_rb)
                    : (const void *) (gen_ws.input + ti * (size_t) gen_ws.n_in);
                if (has_gate) {
                    in_gate_ptrs[t] = gen_share_in_q
                        ? in_up_ptrs[t]
                        : (gen_in_gate_qfn
                            ? (const void *) (gen_in_gate_q.data() + ti * gen_in_gate_rb)
                            : (const void *) (gen_ws.input + ti * (size_t) gen_ws.n_in));
                }
                hid_ptrs[t] = gen_hid_f32.data() + (size_t) g.slot[t] * (size_t) gen_ws.n_ff;
            }

            const ggml_vec_dot_t up_vd   = gen_up_tc->vec_dot;
            const ggml_vec_dot_t gate_vd = has_gate ? gen_gate_tc->vec_dot : nullptr;
            const size_t up_nb1          = t_up->nb[1];
            const size_t gate_nb1        = has_gate ? t_gate->nb[1] : 0;

            for (int32_t r = row0; r < row0 + n_rows; ++r) {
                const uint8_t * u_row = up_base + (size_t) r * up_nb1;
                const uint8_t * g_row = has_gate ? (gate_base + (size_t) r * gate_nb1) : nullptr;
                for (int t = 0; t < g.nt; ++t) {
                    float uv = 0.0f;
                    up_vd(gen_ws.n_in, &uv, 0, u_row, 0, in_up_ptrs[t], 0, 1);
                    float gv = 0.0f;
                    if (has_gate) {
                        gate_vd(gen_ws.n_in, &gv, 0, g_row, 0, in_gate_ptrs[t], 0, 1);
                    }
                    hid_ptrs[t][r] = apply_tail_act(gen_ws.ffn_op, has_gate, gv, uv, gen_ws.relu_clamp);
                }
            }
            return;
        }
        if (ph == 12) {
            const int32_t g_idx = idx / kMaxTokens;
            const int32_t t     = idx % kMaxTokens;
            if (g_idx < gen_ng && t < groups[g_idx].nt) {
                const size_t sl = (size_t) groups[g_idx].slot[t];
                gen_hid_qfn(gen_hid_f32.data() + sl * (size_t) gen_ws.n_ff,
                            gen_hid_q.data() + sl * gen_hid_rb,
                            gen_ws.n_ff);
            }
            return;
        }
        if (ph == 13) {
            const int32_t g_idx  = idx / gen_down_tiles;
            const int32_t tile   = idx % gen_down_tiles;
            const ExpertGroup & g = groups[g_idx];
            const int32_t row0   = tile * kGenRowTile;
            const int32_t n_rows = std::min(kGenRowTile, gen_ws.n_out - row0);
            const uint8_t * down_base = (const uint8_t *) gen_ws.w_down->data + (size_t) g.expert_id * gen_ws.w_down->nb[2];
            const size_t down_nb1     = gen_ws.w_down->nb[1];
            const ggml_vec_dot_t down_vd = gen_down_tc->vec_dot;

            const void * hid_q_ptrs[kMaxTokens];
            float      * out_ptrs[kMaxTokens];
            for (int t = 0; t < g.nt; ++t) {
                const size_t sl = (size_t) g.slot[t];
                hid_q_ptrs[t] = gen_hid_qfn
                    ? (const void *) (gen_hid_q.data() + sl * gen_hid_rb)
                    : (const void *) (gen_hid_f32.data() + sl * (size_t) gen_ws.n_ff);
                out_ptrs[t] = tmp_out.data() + sl * (size_t) gen_ws.n_out;
            }
            for (int32_t r = row0; r < row0 + n_rows; ++r) {
                const uint8_t * d_row = down_base + (size_t) r * down_nb1;
                for (int t = 0; t < g.nt; ++t) {
                    float dv = 0.0f;
                    down_vd(gen_ws.n_ff, &dv, 0, d_row, 0, hid_q_ptrs[t], 0, 1);
                    out_ptrs[t][r] = dv;
                }
            }
            return;
        }
#if LLAMA_MOE_MXFP4_AVX512
        if (ph == 3) {
            if (idx < quant_n_tok) {
                quantize_row_q8_0(quant_src + (size_t) idx * spec.n_in, in_q8.data() + (size_t) idx * in_blocks, spec.n_in);
            }
            return;
        }
        if (ph == 1) {
            const int32_t g_idx = idx / up_tiles_per_exp;
            const int32_t tile  = idx % up_tiles_per_exp;
            const ExpertGroup & g = groups[g_idx];
            const int32_t row0   = tile * kUpRowTile;
            const int32_t n_rows = std::min(kUpRowTile, spec.n_ff - row0);
            const uint8_t * exp_base = (const uint8_t *) spec.w_up->data + (size_t) g.expert_id * spec.w_up->nb[2];

            const block_q8_0_local * in_ptrs[kMaxTokens];
            block_q8_0_local * hid_ptrs[kMaxTokens];
            for (int t = 0; t < g.nt; ++t) {
                in_ptrs[t]  = in_q8.data() + (size_t) g.tok[t] * in_blocks;
                hid_ptrs[t] = hid_q8.data() + ((size_t) g_idx * kMaxTokens + t) * ff_blocks;
            }
            dispatch_up_tile(g.nt, exp_base, spec.w_up->nb[1], row0, n_rows, spec.n_in / 64,
                             in_ptrs, spec.relu_clamp, hid_ptrs);
        } else if (ph == 2) {
            const int32_t g_idx = idx / down_tiles_per_exp;
            const int32_t tile  = idx % down_tiles_per_exp;
            const ExpertGroup & g = groups[g_idx];
            const int32_t row0   = tile * kDownRowTile;
            const int32_t n_rows = std::min(kDownRowTile, spec.n_out - row0);
            const uint8_t * exp_base = (const uint8_t *) spec.w_down->data + (size_t) g.expert_id * spec.w_down->nb[2];

            const block_q8_0_local * hid_ptrs[kMaxTokens];
            float * out_ptrs[kMaxTokens];
            for (int t = 0; t < g.nt; ++t) {
                hid_ptrs[t] = hid_q8.data() + ((size_t) g_idx * kMaxTokens + t) * ff_blocks;
                out_ptrs[t] = spec.output + (size_t) g.slot[t] * spec.n_out;
            }
            dispatch_down_tile(g.nt, exp_base, spec.w_down->nb[1], row0, n_rows, spec.n_ff / 64,
                               hid_ptrs, out_ptrs);
        }
#else
        (void) ph;
        (void) idx;
#endif
    }

    void drain_phase(int32_t ph, int32_t n_tot) {
        for (;;) {
            const int32_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tot) {
                break;
            }
            do_task(ph, idx);
        }
    }

    void worker_loop(uint64_t seen) {
        for (;;) {
            // Spin briefly (~2 ms) to avoid futex wakeup latency during active decode
            constexpr int kSpinIters = 80000;
            int spins = 0;
            while (epoch.load(std::memory_order_acquire) == seen) {
#if defined(__x86_64__)
                _mm_pause();
#endif
                if (++spins >= kSpinIters) {
                    std::unique_lock<std::mutex> lk(cv_mtx);
                    sleeping.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lk, [&]() { return epoch.load(std::memory_order_acquire) != seen || stop.load(std::memory_order_acquire); });
                    sleeping.fetch_sub(1, std::memory_order_relaxed);
                    spins = 0;
                    break;
                }
            }
            if (stop.load(std::memory_order_acquire)) {
                return;
            }
            seen = epoch.load(std::memory_order_acquire);
            const int32_t ph    = phase.load(std::memory_order_acquire);
            const int32_t n_tot = total_tasks.load(std::memory_order_acquire);
            drain_phase(ph, n_tot);
            workers_done.fetch_add(1, std::memory_order_release);
        }
    }

    void dispatch_phase(int32_t ph, int32_t n_tot) {
        if (n_tot <= 0) {
            return;
        }
        phase.store(ph, std::memory_order_relaxed);
        total_tasks.store(n_tot, std::memory_order_relaxed);
        next_task.store(0, std::memory_order_relaxed);
        workers_done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(cv_mtx);
            cv.notify_all();
        }
        drain_phase(ph, n_tot);
        while (workers_done.load(std::memory_order_acquire) < n_workers) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    void run(const llama_moe_mxfp4_spec & s, int32_t n_threads) {
#if LLAMA_MOE_MXFP4_AVX512
        spec = s;
        groups.clear();

        // Group active CPU misses by unique expert id
        const int32_t n_ids = s.n_used * s.n_tokens;
        for (int32_t k = 0; k < n_ids; ++k) {
            const int32_t e = s.ids[k];
            if (e < 0) {
                continue;
            }
            const int32_t t = k / s.n_used;
            int32_t gi = -1;
            for (int32_t i = 0; i < (int32_t) groups.size(); ++i) {
                if (groups[i].expert_id == e && groups[i].nt < kMaxTokens) {
                    gi = i;
                    break;
                }
            }
            if (gi < 0) {
                gi = (int32_t) groups.size();
                ExpertGroup g;
                g.expert_id = e;
                g.nt = 0;
                groups.push_back(g);
            }
            ExpertGroup & g = groups[gi];
            g.tok[g.nt]  = t;
            g.slot[g.nt] = k;
            g.nt++;
        }

        if (groups.empty()) {
            return;
        }

        // Quantize input tokens once
        in_blocks = s.n_in / 32;
        ff_blocks = s.n_ff / 32;
        if ((int32_t) in_q8.size() < s.n_tokens * in_blocks) {
            in_q8.resize((size_t) s.n_tokens * in_blocks);
        }
        for (int32_t t = 0; t < s.n_tokens; ++t) {
            quantize_row_q8_0(s.input + (size_t) t * s.n_in, in_q8.data() + (size_t) t * in_blocks, s.n_in);
        }

        const size_t need_hid = groups.size() * kMaxTokens * (size_t) ff_blocks;
        if (hid_q8.size() < need_hid) {
            hid_q8.resize(need_hid);
        }

        // Caller participates as 1 thread, so spawn n_threads - 1 background workers
        ensure_workers(std::max(0, n_threads - 1));

        up_tiles_per_exp   = (s.n_ff  + kUpRowTile   - 1) / kUpRowTile;
        down_tiles_per_exp = (s.n_out + kDownRowTile - 1) / kDownRowTile;

        const int32_t n_up   = (int32_t) groups.size() * up_tiles_per_exp;
        const int32_t n_down = (int32_t) groups.size() * down_tiles_per_exp;

        dispatch_phase(1, n_up);
        dispatch_phase(2, n_down);
#else
        (void) s;
        (void) n_threads;
#endif
    }

    void run_weighted_generic(const llama_moe_mxfp4_weighted_spec & ws, int32_t n_threads) {
        const bool fused_gu = ws.w_gate_up != nullptr;
        const bool has_gate = fused_gu || ws.w_gate != nullptr;
        const ggml_tensor * t_up   = fused_gu ? ws.w_gate_up : ws.w_up;
        const ggml_tensor * t_gate = fused_gu ? ws.w_gate_up : ws.w_gate;
        if (!t_up || !ws.w_down || !ws.get_traits_cpu) {
            return;
        }

        gen_ws      = ws;
        gen_up_tc   = ws.get_traits_cpu(t_up->type);
        gen_gate_tc = has_gate ? ws.get_traits_cpu(t_gate->type) : nullptr;
        gen_down_tc = ws.get_traits_cpu(ws.w_down->type);
        if (!gen_up_tc || !gen_up_tc->vec_dot || !gen_down_tc || !gen_down_tc->vec_dot ||
                (has_gate && (!gen_gate_tc || !gen_gate_tc->vec_dot))) {
            return;
        }

        const ggml_type up_vdt   = gen_up_tc->vec_dot_type;
        const ggml_type gate_vdt = has_gate ? gen_gate_tc->vec_dot_type : up_vdt;
        const ggml_type down_vdt = gen_down_tc->vec_dot_type;

        gen_in_up_qfn   = up_vdt != GGML_TYPE_F32 ? ws.get_traits_cpu(up_vdt)->from_float : nullptr;
        gen_share_in_q  = !has_gate || (gate_vdt == up_vdt);
        gen_in_gate_qfn = (!gen_share_in_q && gate_vdt != GGML_TYPE_F32) ? ws.get_traits_cpu(gate_vdt)->from_float : nullptr;
        gen_hid_qfn     = down_vdt != GGML_TYPE_F32 ? ws.get_traits_cpu(down_vdt)->from_float : nullptr;

        gen_in_up_rb   = gen_in_up_qfn   ? ggml_row_size(up_vdt,   ws.n_in) : 0;
        gen_in_gate_rb = gen_in_gate_qfn ? ggml_row_size(gate_vdt, ws.n_in) : 0;
        gen_hid_rb     = gen_hid_qfn     ? ggml_row_size(down_vdt, ws.n_ff) : 0;

        if (gen_in_up_rb > 0) {
            const size_t need = (size_t) ws.n_tok * gen_in_up_rb;
            if (gen_in_up_q.size() < need) {
                gen_in_up_q.resize(need);
            }
        }
        if (gen_in_gate_rb > 0) {
            const size_t need = (size_t) ws.n_tok * gen_in_gate_rb;
            if (gen_in_gate_q.size() < need) {
                gen_in_gate_q.resize(need);
            }
        }

        ensure_workers(std::max(0, n_threads - 1));

        // Quantize gathered input tokens once
        if (gen_in_up_qfn || (!gen_share_in_q && gen_in_gate_qfn)) {
            if (ws.n_tok >= 8 && n_workers > 0) {
                quant_n_tok = ws.n_tok;
                dispatch_phase(10, ws.n_tok);
            } else {
                for (int32_t t = 0; t < ws.n_tok; ++t) {
                    const float * x = ws.input + (size_t) t * (size_t) ws.n_in;
                    if (gen_in_up_qfn) {
                        gen_in_up_qfn(x, gen_in_up_q.data() + (size_t) t * gen_in_up_rb, ws.n_in);
                    }
                    if (!gen_share_in_q && gen_in_gate_qfn) {
                        gen_in_gate_qfn(x, gen_in_gate_q.data() + (size_t) t * gen_in_gate_rb, ws.n_in);
                    }
                }
            }
        }

        all_groups.clear();
        for (int32_t p = 0; p < ws.n_pairs; ++p) {
            const auto & pr = ws.pairs[p];
            if (all_groups.empty() || all_groups.back().expert_id != pr.expert_id || all_groups.back().nt >= kMaxTokens) {
                ExpertGroup g;
                g.expert_id = pr.expert_id;
                g.nt = 0;
                all_groups.push_back(g);
            }
            ExpertGroup & g = all_groups.back();
            g.tok[g.nt]    = pr.local_tok;
            g.weight[g.nt] = pr.weight;
            g.nt++;
        }

        gen_up_tiles   = (ws.n_ff  + kGenRowTile - 1) / kGenRowTile;
        gen_down_tiles = (ws.n_out + kGenRowTile - 1) / kGenRowTile;

        constexpr size_t kBatchGroups = 64;
        const size_t max_b = std::min(kBatchGroups, all_groups.size());
        const size_t max_slots = max_b * kMaxTokens;
        if (gen_hid_f32.size() < max_slots * (size_t) ws.n_ff) {
            gen_hid_f32.resize(max_slots * (size_t) ws.n_ff);
        }
        if (gen_hid_rb > 0 && gen_hid_q.size() < max_slots * gen_hid_rb) {
            gen_hid_q.resize(max_slots * gen_hid_rb);
        }
        if (tmp_out.size() < max_slots * (size_t) ws.n_out) {
            tmp_out.resize(max_slots * (size_t) ws.n_out);
        }

        for (size_t g0 = 0; g0 < all_groups.size(); g0 += kBatchGroups) {
            const size_t ng = std::min(kBatchGroups, all_groups.size() - g0);
            gen_ng = (int32_t) ng;
            groups.assign(all_groups.begin() + g0, all_groups.begin() + g0 + ng);
            for (size_t gi = 0; gi < ng; ++gi) {
                for (int t = 0; t < groups[gi].nt; ++t) {
                    groups[gi].slot[t] = (int32_t) (gi * kMaxTokens + (size_t) t);
                }
            }
            dispatch_phase(11, (int32_t) ng * gen_up_tiles);
            if (gen_hid_qfn) {
                dispatch_phase(12, (int32_t) (ng * kMaxTokens));
            }
            dispatch_phase(13, (int32_t) ng * gen_down_tiles);

            for (size_t gi = 0; gi < ng; ++gi) {
                const ExpertGroup & g = groups[gi];
                for (int t = 0; t < g.nt; ++t) {
                    const float   w   = g.weight[t];
                    const float * src = tmp_out.data() + (size_t) g.slot[t] * (size_t) ws.n_out;
                    float       * dst = ws.output + (size_t) g.tok[t] * (size_t) ws.n_out;
                    scatter_add_weighted(dst, src, w, ws.n_out);
                }
            }
        }
    }

    void run_weighted(const llama_moe_mxfp4_weighted_spec & ws, int32_t n_threads) {
        if (ws.n_pairs <= 0 || ws.n_tok <= 0) {
            return;
        }
        std::memset(ws.output, 0, (size_t) ws.n_tok * (size_t) ws.n_out * sizeof(float));

        const bool use_mxfp4_fast =
                ws.w_gate == nullptr && ws.w_gate_up == nullptr &&
                ws.w_up != nullptr && ws.w_down != nullptr &&
                ws.w_up->type == GGML_TYPE_MXFP4 && ws.w_down->type == GGML_TYPE_MXFP4 &&
                ws.ffn_op == LLAMA_MOE_TAIL_OP_RELU_SQR &&
                (ws.n_in % 64) == 0 && (ws.n_ff % 64) == 0 &&
                llama_moe_mxfp4_pool::supported();

        if (!use_mxfp4_fast) {
            run_weighted_generic(ws, n_threads);
            return;
        }
#if LLAMA_MOE_MXFP4_AVX512

        spec.w_up       = ws.w_up;
        spec.w_down     = ws.w_down;
        spec.input      = ws.input;
        spec.ids        = nullptr;
        spec.output     = nullptr;
        spec.n_in       = ws.n_in;
        spec.n_ff       = ws.n_ff;
        spec.n_out      = ws.n_out;
        spec.n_used     = 0;
        spec.n_tokens   = ws.n_tok;
        spec.relu_clamp = ws.relu_clamp;

        in_blocks = ws.n_in / 32;
        ff_blocks = ws.n_ff / 32;
        if ((int32_t) in_q8.size() < ws.n_tok * in_blocks) {
            in_q8.resize((size_t) ws.n_tok * in_blocks);
        }

        ensure_workers(std::max(0, n_threads - 1));

        // Quantize gathered input tokens in parallel
        if (ws.n_tok >= 16 && n_workers > 0) {
            quant_src   = ws.input;
            quant_n_tok = ws.n_tok;
            dispatch_phase(3, ws.n_tok);
        } else {
            for (int32_t t = 0; t < ws.n_tok; ++t) {
                quantize_row_q8_0(ws.input + (size_t) t * ws.n_in, in_q8.data() + (size_t) t * in_blocks, ws.n_in);
            }
        }

        // Pack sorted pairs into <= kMaxTokens expert groups
        all_groups.clear();
        for (int32_t p = 0; p < ws.n_pairs; ++p) {
            const auto & pr = ws.pairs[p];
            if (all_groups.empty() || all_groups.back().expert_id != pr.expert_id || all_groups.back().nt >= kMaxTokens) {
                ExpertGroup g;
                g.expert_id = pr.expert_id;
                g.nt = 0;
                all_groups.push_back(g);
            }
            ExpertGroup & g = all_groups.back();
            g.tok[g.nt]    = pr.local_tok;
            g.weight[g.nt] = pr.weight;
            g.nt++;
        }

        up_tiles_per_exp   = (ws.n_ff  + kUpRowTile   - 1) / kUpRowTile;
        down_tiles_per_exp = (ws.n_out + kDownRowTile - 1) / kDownRowTile;

        constexpr size_t kBatchGroups = 64;
        const size_t max_b = std::min(kBatchGroups, all_groups.size());
        const size_t need_hid = max_b * kMaxTokens * (size_t) ff_blocks;
        if (hid_q8.size() < need_hid) {
            hid_q8.resize(need_hid);
        }
        const size_t need_tmp = max_b * kMaxTokens * (size_t) ws.n_out;
        if (tmp_out.size() < need_tmp) {
            tmp_out.resize(need_tmp);
        }
        spec.output = tmp_out.data();

        for (size_t g0 = 0; g0 < all_groups.size(); g0 += kBatchGroups) {
            const size_t ng = std::min(kBatchGroups, all_groups.size() - g0);
            groups.assign(all_groups.begin() + g0, all_groups.begin() + g0 + ng);
            for (size_t gi = 0; gi < ng; ++gi) {
                for (int t = 0; t < groups[gi].nt; ++t) {
                    groups[gi].slot[t] = (int32_t) (gi * kMaxTokens + (size_t) t);
                }
            }
            dispatch_phase(1, (int32_t) ng * up_tiles_per_exp);
            dispatch_phase(2, (int32_t) ng * down_tiles_per_exp);

            for (size_t gi = 0; gi < ng; ++gi) {
                const ExpertGroup & g = groups[gi];
                for (int t = 0; t < g.nt; ++t) {
                    const float   w   = g.weight[t];
                    const float * src = tmp_out.data() + (size_t) g.slot[t] * (size_t) ws.n_out;
                    float       * dst = ws.output + (size_t) g.tok[t] * (size_t) ws.n_out;
                    const __m512 vw = _mm512_set1_ps(w);
                    int r = 0;
                    for (; r + 15 < ws.n_out; r += 16) {
                        const __m512 a = _mm512_loadu_ps(dst + r);
                        const __m512 b = _mm512_loadu_ps(src + r);
                        _mm512_storeu_ps(dst + r, _mm512_fmadd_ps(vw, b, a));
                    }
                    for (; r < ws.n_out; ++r) {
                        dst[r] += w * src[r];
                    }
                }
            }
        }
#else
        (void) ws;
        (void) n_threads;
#endif
    }
};

llama_moe_mxfp4_pool::llama_moe_mxfp4_pool() : pimpl(std::make_unique<impl>()) {}
llama_moe_mxfp4_pool::~llama_moe_mxfp4_pool() = default;

bool llama_moe_mxfp4_pool::supported() {
#if LLAMA_MOE_MXFP4_AVX512
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

bool llama_moe_mxfp4_pool::supports_weighted(
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * w_gate_up,
        const ggml_tensor * w_down,
        int32_t ffn_op,
        llama_moe_get_type_traits_cpu_fn get_traits_cpu) {
    if (w_down == nullptr) {
        return false;
    }
    if (ffn_op < LLAMA_MOE_TAIL_OP_RELU_SQR || ffn_op > LLAMA_MOE_TAIL_OP_RELU) {
        return false;
    }
    const bool fused_gu = w_gate_up != nullptr;
    const ggml_tensor * t_up = fused_gu ? w_gate_up : w_up;
    if (t_up == nullptr) {
        return false;
    }
    const int64_t n_in = t_up->ne[0];
    const int64_t n_ff = w_down->ne[0];
    if (fused_gu && t_up->ne[1] != 2 * n_ff) {
        return false;
    }
    if (!fused_gu && t_up->ne[1] != n_ff) {
        return false;
    }
    if (!fused_gu && w_gate != nullptr && (w_gate->ne[0] != n_in || w_gate->ne[1] != n_ff)) {
        return false;
    }
    if (w_gate == nullptr && w_gate_up == nullptr &&
            t_up->type == GGML_TYPE_MXFP4 && w_down->type == GGML_TYPE_MXFP4 &&
            ffn_op == LLAMA_MOE_TAIL_OP_RELU_SQR &&
            (n_in % 64) == 0 && (n_ff % 64) == 0 &&
            supported()) {
        return true;
    }
    if (!check_vec_dot_support(t_up->type, n_in, get_traits_cpu)) {
        return false;
    }
    if (!fused_gu && w_gate != nullptr && !check_vec_dot_support(w_gate->type, n_in, get_traits_cpu)) {
        return false;
    }
    if (!check_vec_dot_support(w_down->type, n_ff, get_traits_cpu)) {
        return false;
    }
    return true;
}

void llama_moe_mxfp4_pool::run(const llama_moe_mxfp4_spec & spec, int32_t n_threads) {
    pimpl->run(spec, n_threads);
}

void llama_moe_mxfp4_pool::run_weighted(const llama_moe_mxfp4_weighted_spec & spec, int32_t n_threads) {
    pimpl->run_weighted(spec, n_threads);
}
