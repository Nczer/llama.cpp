#include "q80-screen.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int   kTopPer    = 4;
constexpr int   kTopCols   = 16;
constexpr int   kTopGroups = kTopCols / 8;
constexpr int   kTopCand   = 128;
constexpr float kTopWide   = 12.0f;

__host__ __device__ inline int64_t q80s_tiles(int64_t n_rows) {
    return (n_rows + 31) / 32;
}

__host__ __device__ constexpr int q80s_nw4(int n_in) {
    return n_in / 64;
}

inline size_t q80s_bytes(int64_t n_rows, int n_in) {
    return (size_t) q80s_tiles(n_rows) * q80s_nw4(n_in) * 32 * (16 + 4);
}

inline uint16_t * q80s_scales(void * screen, int64_t n_rows, int n_in) {
    return (uint16_t *) ((char *) screen + (size_t) q80s_tiles(n_rows) * q80s_nw4(n_in) * 32 * 16);
}

inline size_t q80s_scratch_bytes(int64_t n_rows, int ncols) {
    return (size_t) q80s_tiles(n_rows) * kTopPer * (size_t) ncols * sizeof(float2);
}

struct Q80B {
    __half d;
    int8_t qs[32];
};
struct Q81B {
    half2  ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == sizeof(block_q8_0) && sizeof(Q80B) == 34);
static_assert(sizeof(Q81B) == sizeof(block_q8_1) && sizeof(Q81B) == 36);

__device__ __forceinline__ int q80s_level(float w, float sh) {
    return min(3, max(0, (int) floorf(w / sh + 2.0f)));
}

__device__ __forceinline__ __half q80s_fit_group(const float * w, float & sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) {
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s  = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) q80s_level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) q80s_level(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) {
        hs = __float2half(sh * sqrtf(ww / wr));
    }
    return hs;
}

template <int N_IN>
__global__ void q80s_pack_kernel(
        const Q80B * __restrict__ head,
        int64_t n_rows,
        uint4 * __restrict__ wq,
        uint16_t * __restrict__ sc) {
    constexpr int NB   = N_IN / 32;
    constexpr int kNw4 = q80s_nw4(N_IN);
    const int64_t i    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) {
        return;
    }
    const int64_t row = i / NB;
    const int     g   = (int) (i % NB);
    const Q80B *  b   = head + (size_t) row * NB + g;
    const float   d   = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) {
        w[l] = d * (float) b->qs[l];
    }
    float sh;
    const __half hs = q80s_fit_group(w, sh);
    const int tile = (int) (row >> 5);
    const int lane = (int) (row & 31);
    const int w4   = g / 2;
    const int h    = g & 1;
    uint32_t words[2] = { 0u, 0u };
    for (int c = 0; c < 2; ++c) {
        for (int ii = 0; ii < 4; ++ii) {
            for (int bb = 0; bb < 4; ++bb) {
                words[c] |= (uint32_t) q80s_level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
            }
        }
    }
    uint32_t * wd = reinterpret_cast<uint32_t *>(wq) + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = __half_as_ushort(hs);
}

__device__ __forceinline__ unsigned long long q80s_cand_key(float2 c) {
    const uint32_t fb  = __float_as_uint(c.x);
    const uint32_t ord = (fb & 0x80000000u) ? ~fb : (fb | 0x80000000u);
    return ((unsigned long long) ord << 32) | (uint32_t) (~__float_as_uint(c.y));
}

template <int N_IN>
__global__ void __launch_bounds__(128) q80s_score_cols_kernel(
        const uint4 * __restrict__ wq,
        const uint32_t * __restrict__ sc,
        const Q81B * __restrict__ x,
        int nc,
        int n_rows,
        int64_t n_tiles,
        float2 * __restrict__ cand) {
#if __CUDA_ARCH__ >= 750
    constexpr int kNw4 = q80s_nw4(N_IN);
    constexpr int NW   = kNw4 / 4;
    constexpr int NB   = N_IN / 32;
    __shared__ __align__(16) float xdd[NB][kTopCols];
    __shared__ __align__(16) float xs[NB][kTopCols];
    __shared__ __align__(16) float red[4][kTopCols][32];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int tile = (int) blockIdx.x;
    if (tile >= n_tiles) {
        return;
    }
    uint4    w[NW];
    uint32_t s[NW];
    {
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    for (int i = tid; i < nc * NB; i += 128) {
        const int c = i / NB;
        const int b = i % NB;
        const int * q = reinterpret_cast<const int *>(x[c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum = __dp4a(0x01010101, q[k], sum);
        }
        const float d8 = __low2float(x[c * NB + b].ds);
        xdd[b][c] = d8;
        xs[b][c]  = d8 * (float) sum;
    }
    for (int i = tid + nc * NB; i < kTopCols * NB; i += 128) {
        const int c = i / NB;
        const int b = i % NB;
        xdd[b][c] = 0.0f;
        xs[b][c]  = 0.0f;
    }
    __syncthreads();
    const int r = lane >> 2;
    const int t = lane & 3;
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        uint4    wn[NW];
        uint32_t sn[NW];
        const bool more = tile + (int) gridDim.x < n_tiles;
        if (more) {
            const size_t base = ((size_t) (tile + (int) gridDim.x) * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wn[j] = __ldcs(wq + base + (size_t) j * 32);
                sn[j] = __ldcs(sc + base + (size_t) j * 32);
            }
        }
        float acc[kTopGroups][4][2][2];
#pragma unroll
        for (int cg = 0; cg < kTopGroups; ++cg) {
#pragma unroll
            for (int a4 = 0; a4 < 4; ++a4) {
                for (int i = 0; i < 2; ++i) {
                    acc[cg][a4][i][0] = 0.0f;
                    acc[cg][a4][i][1] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x;
                const uint32_t wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float    sg[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src);
                        const uint32_t v1 = __shfl_sync(0xffffffffu, wb, src);
                        a[mi][i]     = (v0 >> (2 * t)) & 0x03030303u;
                        a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                        const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                        sg[mi][i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffff))));
                    }
                }
#pragma unroll
                for (int cg = 0; cg < kTopGroups; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int * q = reinterpret_cast<const int *>(x[col * NB + g].qs);
                        bw0 = __ldg(q + t);
                        bw1 = __ldg(q + 4 + t);
                    }
                    const float2 dd = *reinterpret_cast<const float2 *>(&xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2 *>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(bw0), "r"(bw1));
                        acc[cg][mi * 2][0][0] += sg[mi][0] * (dd.x * (float) d0 - 1.5f * xx.x);
                        acc[cg][mi * 2][0][1] += sg[mi][0] * (dd.y * (float) d1 - 1.5f * xx.y);
                        acc[cg][mi * 2][1][0] += sg[mi][1] * (dd.x * (float) d2 - 1.5f * xx.x);
                        acc[cg][mi * 2][1][1] += sg[mi][1] * (dd.y * (float) d3 - 1.5f * xx.y);
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
#pragma unroll
                    for (int cg = 0; cg < kTopGroups; ++cg) {
                        red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi * 2][i][cc];
                    }
                }
            }
        }
        __syncthreads();
        const int row = tile * 32 + lane;
        for (int c = warp; c < nc; c += 4) {
            float v = red[0][c][lane] + red[1][c][lane] + red[2][c][lane] + red[3][c][lane];
            if (row >= n_rows) {
                v = __int_as_float(0xff800000);
            }
            float2 * out = cand + ((size_t) c * n_tiles + tile) * kTopPer;
            const float ninf = __int_as_float(0xff800000);
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float vj = __shfl_sync(0xffffffffu, v, j);
                rank += (vj > v) || (vj == v && j < lane);
            }
            const int nf = __popc(__ballot_sync(0xffffffffu, v > ninf));
            if (v > ninf && rank < kTopPer) {
                out[rank] = make_float2(v, __int_as_float(tile * 32 + lane));
            }
            if (lane < kTopPer && lane >= nf) {
                out[lane] = make_float2(ninf, __int_as_float(tile * 32));
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = more ? wn[j] : w[j];
            s[j] = more ? sn[j] : s[j];
        }
    }
#endif
}

__device__ __forceinline__ int q80s_word(const int8_t * qs, int i32) {
    const auto * x = reinterpret_cast<const uint16_t *>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

__device__ __forceinline__ float q80s_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    }
    return x;
}

template <int NB>
struct Q80Row {
    static constexpr int NP = (NB + 31) / 32;
    int   v0[4][NP], v1[4][NP];
    float d[4][NP];
};

template <int NB>
__device__ __forceinline__ void q80s_row_load(const Q80B * __restrict__ w, int lane, Q80Row<NB> & r) {
    const int kqs = 2 * (lane % 4);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                r.v0[v][p] = q80s_word(w[kbx].qs, kqs);
                r.v1[v][p] = q80s_word(w[kbx].qs, kqs + 1);
                r.d[v][p]  = __half2float(w[kbx].d);
            }
        }
    }
}

template <int NB>
__device__ __forceinline__ float q80s_row_dot(const Q80Row<NB> & r, const int4 * __restrict__ xe, int lane) {
    float s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        s[v] = 0.0f;
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                const int4 e = xe[kbx * 4 + lane % 4];
                int sumi = 0;
                sumi = __dp4a(r.v0[v][p], e.x, sumi);
                sumi = __dp4a(r.v1[v][p], e.y, sumi);
                s[v] += r.d[v][p] * __int_as_float(e.z) * (float) sumi;
            }
        }
    }
    return q80s_warp_sum(s[0] + s[1] + s[2] + s[3]);
}

struct TopShared {
    float              wmax[16];
    int                list[kTopCand];
    float              ex[kTopCand];
    int                cnt;
    int                hist[256];
    unsigned long long want;
    int                need;
};

// Mode 0 (SCATTER_DENSE = false): writes sorted top-k token IDs to out_ids[col * k + r] and exact logits * scale to out_vals[col * k + r].
// Mode 1 (SCATTER_DENSE = true):  scatters top-k exact logits * scale directly into out_vals[col * n_out + row] (caller pre-fills -inf).
template <int N_IN, bool SCATTER_DENSE>
__global__ void __launch_bounds__(512) q80s_topk_rescore_kernel(
        const Q80B * __restrict__ head,
        const Q81B * __restrict__ x,
        int64_t n_tiles,
        int64_t n_out,
        const float2 * __restrict__ cand_all,
        int k,
        float scale,
        int32_t * __restrict__ out_ids,
        float * __restrict__ out_vals) {
    constexpr int NB = N_IN / 32;
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ TopShared f;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col  = (int) blockIdx.x;
    const float2 * cand = cand_all + (size_t) col * n_tiles * kTopPer;
    const Q81B *   xc   = x + (size_t) col * NB;
    const float    ninf = __int_as_float(0xff800000);
    if (tid == 0) {
        f.cnt = 0;
    }
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B * blk = xc + i / 4;
        const int *  q8  = reinterpret_cast<const int *>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned *>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2 *>(&dsb))), 0);
    }
    const int nc = (int) (n_tiles * kTopPer);
    float m = ninf;
    for (int i = tid; i < nc; i += 512) {
        m = fmaxf(m, __ldcg(&cand[i].x));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    if (lane == 0) {
        f.wmax[warp] = m;
    }
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) {
        m = fmaxf(m, f.wmax[i]);
    }
    const float lo = m - fmaxf(kTopWide, 0.25f * fabsf(m));
    int total = 0;
    if (m > ninf) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) {
                    f.list[p] = __float_as_int(c.y);
                }
            }
        }
        __syncthreads();
        total = f.cnt;
    }
    if (total > kTopCand) {
        if (tid == 0) {
            f.want = 0ull;
            f.need = kTopCand;
        }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) {
                f.hist[tid] = 0;
            }
            __syncthreads();
            const unsigned long long want = f.want;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = __ldcg(&cand[i]);
                if (!(c.x > ninf && c.x >= lo)) {
                    continue;
                }
                const unsigned long long key = q80s_cand_key(c);
                if ((key & mask) == want) {
                    atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
                }
            }
            __syncthreads();
            if (warp == 0) {
                int b[8], sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    b[j] = f.hist[255 - 8 * lane - j];
                    sum += b[j];
                }
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) {
                        incl += v;
                    }
                }
                const int need = f.need;
                const int excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl, j = 0;
                    while (a + b[j] < need) {
                        a += b[j++];
                    }
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) {
            f.cnt = 0;
        }
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo && q80s_cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) {
                    f.list[p] = __float_as_int(c.y);
                }
            }
        }
        __syncthreads();
    }
    const int n = total < kTopCand ? total : kTopCand;
    if (n > 0) {
        Q80Row<NB> cur, nxt;
        if (warp < n) {
            q80s_row_load<NB>(head + (size_t) f.list[warp] * NB, lane, cur);
        }
        for (int c = warp; c < n; c += 16) {
            if (c + 16 < n) {
                q80s_row_load<NB>(head + (size_t) f.list[c + 16] * NB, lane, nxt);
            }
            const float y = q80s_row_dot<NB>(cur, xe, lane) * scale;
            if (lane == 0) {
                f.ex[c] = y;
            }
            cur = nxt;
        }
    }
    __syncthreads();
    if constexpr (SCATTER_DENSE) {
        if (tid < n) {
            const int r = f.list[tid];
            if (r >= 0 && r < n_out) {
                out_vals[(size_t) col * n_out + r] = f.ex[tid];
            }
        }
    } else {
        int32_t * ids_col  = out_ids  + (size_t) col * k;
        float *   vals_col = out_vals + (size_t) col * k;
        if (tid < n) {
            const float v = f.ex[tid];
            const int   r = f.list[tid];
            int rank = 0;
            for (int j = 0; j < n; ++j) {
                rank += f.ex[j] > v || (f.ex[j] == v && f.list[j] < r);
            }
            if (rank < k) {
                ids_col[rank]  = r;
                vals_col[rank] = v;
            }
        }
        for (int j = n + tid; j < k; j += 512) {
            ids_col[j]  = 0;
            vals_col[j] = ninf;
        }
    }
}

__global__ void q80s_fill_ninf_kernel(float * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n4  = n >> 2;
    const float ninf  = __int_as_float(0xff800000);
    if (idx < n4) {
        reinterpret_cast<float4 *>(dst)[idx] = make_float4(ninf, ninf, ninf, ninf);
    }
    if (idx == 0) {
        for (int64_t j = n4 * 4; j < n; ++j) {
            dst[j] = ninf;
        }
    }
}

struct q80s_cache_entry {
    int          device       = -1;
    const void * weight_ptr   = nullptr;
    int          n_in         = 0;
    int64_t      n_rows       = 0;
    void *       screen_dev   = nullptr;
    size_t       screen_bytes = 0;
    bool         failed       = false;
};

std::mutex                     g_q80s_mutex;
std::vector<q80s_cache_entry>  g_q80s_cache;

static bool q80s_width_supported(int64_t n_in) {
    return n_in == 2048 || n_in == 2560 || n_in == 3072 || n_in == 3584 || n_in == 4096;
}

static bool q80s_tensor_eligible(const ggml_tensor * mm) {
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm)) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(src0)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[1] < 65536 || !q80s_width_supported(src0->ne[0])) {
        return false;
    }
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > kTopCols || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    return true;
}

static bool tensor_used_outside(const ggml_cgraph * cgraph, const ggml_tensor * t, int skip_lo, int skip_hi) {
    for (int k = skip_lo; k < cgraph->n_nodes; ++k) {
        if (k >= skip_lo && k <= skip_hi) {
            continue;
        }
        const ggml_tensor * n = cgraph->nodes[k];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == t) {
                return true;
            }
        }
    }
    return false;
}

struct q80s_match {
    enum kind_t { NONE = 0, FUSED_TOPK = 1, TARGET_SAMPLER = 2 };
    kind_t        kind      = NONE;
    int           skip      = 0;
    int           top_k     = 64;
    float         scale     = 1.0f;
    ggml_tensor * cand_dst  = nullptr;
    ggml_tensor * vals_dst  = nullptr;
};

static bool q80s_match_node(const ggml_cgraph * cgraph, int i, q80s_match & out) {
    out = {};
    ggml_tensor * mm = cgraph->nodes[i];
    if (!q80s_tensor_eligible(mm)) {
        return false;
    }

    // Pattern 1 (Contiguous Fused DFlash2): MUL_MAT [-> SCALE(s > 0)] -> (TOP_K, RESHAPE) -> GET_ROWS
    {
        int cur_idx = i;
        ggml_tensor * logits = mm;
        float scale = 1.0f;
        if (cur_idx + 1 < cgraph->n_nodes && cgraph->nodes[cur_idx + 1]->op == GGML_OP_SCALE &&
                cgraph->nodes[cur_idx + 1]->src[0] == mm) {
            float s = 0.0f, b = 0.0f;
            std::memcpy(&s, (const int32_t *) cgraph->nodes[cur_idx + 1]->op_params + 0, sizeof(float));
            std::memcpy(&b, (const int32_t *) cgraph->nodes[cur_idx + 1]->op_params + 1, sizeof(float));
            if (s > 0.0f && b == 0.0f) {
                logits = cgraph->nodes[cur_idx + 1];
                scale  = s;
                cur_idx++;
            }
        }
        if (cur_idx + 3 < cgraph->n_nodes) {
            ggml_tensor * n1 = cgraph->nodes[cur_idx + 1];
            ggml_tensor * n2 = cgraph->nodes[cur_idx + 2];
            ggml_tensor * n3 = cgraph->nodes[cur_idx + 3];
            ggml_tensor * tk = nullptr;
            ggml_tensor * rs = nullptr;
            if (n1->op == GGML_OP_TOP_K && n1->src[0] == logits && n2->op == GGML_OP_RESHAPE && n2->src[0] == logits) {
                tk = n1;
                rs = n2;
            } else if (n1->op == GGML_OP_RESHAPE && n1->src[0] == logits && n2->op == GGML_OP_TOP_K && n2->src[0] == logits) {
                rs = n1;
                tk = n2;
            }
            if (tk != nullptr && rs != nullptr && n3->op == GGML_OP_GET_ROWS &&
                    n3->src[0] == rs && n3->src[1] == tk &&
                    tk->type == GGML_TYPE_I32 && n3->type == GGML_TYPE_F32 &&
                    tk->ne[0] >= 1 && tk->ne[0] <= 64 &&
                    rs->ne[0] == 1 && rs->ne[1] == logits->ne[0] && rs->ne[2] == logits->ne[1]) {
                const int end_idx = cur_idx + 3;
                bool ok = !tensor_used_outside(cgraph, mm, i, end_idx);
                if (ok && logits != mm) {
                    ok = !tensor_used_outside(cgraph, logits, i, end_idx);
                }
                if (ok) {
                    ok = !tensor_used_outside(cgraph, rs, i, end_idx);
                }
                if (ok) {
                    out.kind     = q80s_match::FUSED_TOPK;
                    out.skip     = end_idx - i;
                    out.top_k    = (int) tk->ne[0];
                    out.scale    = scale;
                    out.cand_dst = tk;
                    out.vals_dst = n3;
                    return true;
                }
            }
        }
    }

    // Pattern 2 (General Top-K / Argmax consumer DAG — covers both Target --backend-sampling and non-adjacent DFlash2):
    // Every consumer of mm (transitively through positive SCALE, row-preserving PAD, VIEW, RESHAPE)
    // must be strictly TOP_K(<=64), ARGMAX, or GET_ROWS indexed by TOP_K(<=64)/ARGMAX.
    {
        std::vector<const ggml_tensor *> aliases;
        aliases.reserve(32);
        aliases.push_back(mm);
        int  max_k        = 1;
        bool has_selector = false;

        for (size_t a = 0; a < aliases.size(); ++a) {
            const ggml_tensor * cur = aliases[a];
            for (int k = i + 1; k < cgraph->n_nodes; ++k) {
                const ggml_tensor * n = cgraph->nodes[k];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (n->src[s] != cur) {
                        continue;
                    }
                    if (s != 0) {
                        return false;
                    }
                    if (n->op == GGML_OP_SCALE) {
                        float sc = 0.0f, bi = 0.0f;
                        std::memcpy(&sc, (const int32_t *) n->op_params + 0, sizeof(float));
                        std::memcpy(&bi, (const int32_t *) n->op_params + 1, sizeof(float));
                        if (!(sc > 0.0f && bi == 0.0f)) {
                            return false;
                        }
                        aliases.push_back(n);
                    } else if (n->op == GGML_OP_PAD && n->ne[0] == mm->ne[0]) {
                        aliases.push_back(n);
                    } else if (n->op == GGML_OP_VIEW && n->ne[0] == mm->ne[0]) {
                        aliases.push_back(n);
                    } else if (n->op == GGML_OP_RESHAPE) {
                        aliases.push_back(n);
                    } else if (n->op == GGML_OP_TOP_K && n->ne[0] >= 1 && n->ne[0] <= 64) {
                        max_k        = std::max(max_k, (int) n->ne[0]);
                        has_selector = true;
                    } else if (n->op == GGML_OP_ARGMAX) {
                        has_selector = true;
                    } else if (n->op == GGML_OP_GET_ROWS && n->src[1] != nullptr &&
                               (n->src[1]->op == GGML_OP_TOP_K || n->src[1]->op == GGML_OP_ARGMAX) &&
                               n->src[1]->ne[0] <= 64) {
                        // Gathering top-k / argmax logits from the row
                    } else {
                        // Penalties (SET_ROWS), logit bias (ADD), full-vocab SOFT_MAX, etc. -> decline screening
                        return false;
                    }
                }
            }
        }
        if (!has_selector) {
            return false;
        }
        out.kind     = q80s_match::TARGET_SAMPLER;
        out.skip     = 0;
        out.top_k    = std::max(max_k, 64);
        out.scale    = 1.0f;
        out.vals_dst = mm;
        return true;
    }
}

static const q80s_cache_entry * q80s_find_locked(int device, const void * weight_ptr, int n_in, int64_t n_rows) {
    for (const auto & e : g_q80s_cache) {
        if (e.device == device && e.weight_ptr == weight_ptr && e.n_in == n_in && e.n_rows == n_rows) {
            return &e;
        }
    }
    return nullptr;
}

template <int N_IN>
void q80s_launch_pack(const void * head, int64_t n_rows, void * screen, cudaStream_t stream) {
    const size_t bytes = q80s_bytes(n_rows, N_IN);
    CUDA_CHECK(cudaMemsetAsync(screen, 0, bytes, stream));
    const int64_t total  = n_rows * (N_IN / 32);
    const dim3    blocks((unsigned) ((total + 127) / 128));
    q80s_pack_kernel<N_IN><<<blocks, 128, 0, stream>>>(
        (const Q80B *) head, n_rows, (uint4 *) screen, q80s_scales(screen, n_rows, N_IN));
}

template <int N_IN, bool SCATTER_DENSE>
void q80s_launch_run(
        int device,
        const void * screen,
        const void * head,
        const void * x_q8_1,
        int64_t n_rows,
        int ncols,
        int k,
        float scale,
        void * scratch,
        int32_t * out_ids,
        float * out_vals,
        cudaStream_t stream) {
    const int64_t tiles = q80s_tiles(n_rows);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, q80s_score_cols_kernel<N_IN>, 128, 0);
    const int sms = ggml_cuda_info().devices[device].nsm;
    const int64_t fit = (int64_t) std::max(1, sms) * std::max(1, occ);
    const dim3 sgrid((unsigned) std::min<int64_t>(tiles, fit));

    q80s_score_cols_kernel<N_IN><<<sgrid, 128, 0, stream>>>(
        (const uint4 *) screen,
        (const uint32_t *) q80s_scales(const_cast<void *>(screen), n_rows, N_IN),
        (const Q81B *) x_q8_1,
        ncols,
        (int) n_rows,
        tiles,
        (float2 *) scratch);

    if constexpr (SCATTER_DENSE) {
        const int64_t total = n_rows * (int64_t) ncols;
        const int64_t n4    = (total + 3) / 4;
        const dim3    fgrid((unsigned) ((n4 + 255) / 256));
        q80s_fill_ninf_kernel<<<fgrid, 256, 0, stream>>>(out_vals, total);
    }

    q80s_topk_rescore_kernel<N_IN, SCATTER_DENSE><<<dim3((unsigned) ncols), 512, 0, stream>>>(
        (const Q80B *) head,
        (const Q81B *) x_q8_1,
        tiles,
        n_rows,
        (const float2 *) scratch,
        k,
        scale,
        out_ids,
        out_vals);
}

static void q80s_dispatch_pack(int n_in, const void * head, int64_t n_rows, void * screen, cudaStream_t stream) {
    switch (n_in) {
        case 2048: q80s_launch_pack<2048>(head, n_rows, screen, stream); break;
        case 2560: q80s_launch_pack<2560>(head, n_rows, screen, stream); break;
        case 3072: q80s_launch_pack<3072>(head, n_rows, screen, stream); break;
        case 3584: q80s_launch_pack<3584>(head, n_rows, screen, stream); break;
        case 4096: q80s_launch_pack<4096>(head, n_rows, screen, stream); break;
        default:   GGML_ABORT("unsupported q80_screen width");
    }
}

template <bool SCATTER_DENSE>
void q80s_dispatch_run(
        int device,
        int n_in,
        const void * screen,
        const void * head,
        const void * x_q8_1,
        int64_t n_rows,
        int ncols,
        int k,
        float scale,
        void * scratch,
        int32_t * out_ids,
        float * out_vals,
        cudaStream_t stream) {
    switch (n_in) {
        case 2048: q80s_launch_run<2048, SCATTER_DENSE>(device, screen, head, x_q8_1, n_rows, ncols, k, scale, scratch, out_ids, out_vals, stream); break;
        case 2560: q80s_launch_run<2560, SCATTER_DENSE>(device, screen, head, x_q8_1, n_rows, ncols, k, scale, scratch, out_ids, out_vals, stream); break;
        case 3072: q80s_launch_run<3072, SCATTER_DENSE>(device, screen, head, x_q8_1, n_rows, ncols, k, scale, scratch, out_ids, out_vals, stream); break;
        case 3584: q80s_launch_run<3584, SCATTER_DENSE>(device, screen, head, x_q8_1, n_rows, ncols, k, scale, scratch, out_ids, out_vals, stream); break;
        case 4096: q80s_launch_run<4096, SCATTER_DENSE>(device, screen, head, x_q8_1, n_rows, ncols, k, scale, scratch, out_ids, out_vals, stream); break;
        default:   GGML_ABORT("unsupported q80_screen width");
    }
}

} // namespace

bool ggml_cuda_q80_screen_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_Q80_SCREEN");
        if (env != nullptr && env[0] != '\0') {
            return env[0] != '0';
        }
        return true;
    }();
    return enabled;
}

void ggml_cuda_q80_screen_prepare(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_q80_screen_enabled() || cuda_ctx == nullptr || cgraph == nullptr) {
        return;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (cc < GGML_CUDA_CC_TURING) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        q80s_match m;
        if (!q80s_match_node(cgraph, i, m)) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const int     n_in   = (int) src0->ne[0];
        const int64_t n_rows = src0->ne[1];
        const void *  wptr   = src0->data;

        std::lock_guard<std::mutex> lock(g_q80s_mutex);
        if (q80s_find_locked(cuda_ctx->device, wptr, n_in, n_rows) != nullptr) {
            continue;
        }

        q80s_cache_entry entry;
        entry.device       = cuda_ctx->device;
        entry.weight_ptr   = wptr;
        entry.n_in         = n_in;
        entry.n_rows       = n_rows;
        entry.screen_bytes = q80s_bytes(n_rows, n_in);

        ggml_cuda_set_device(cuda_ctx->device);
        size_t free_bytes = 0, total_bytes = 0;
        const size_t reserve_margin = 128ULL * 1024ULL * 1024ULL;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
                free_bytes < entry.screen_bytes + reserve_margin) {
            entry.failed = true;
            g_q80s_cache.push_back(entry);
            GGML_LOG_INFO("%s: skipping 2-bit LM-head screen (need %.1f MiB + 128 MiB margin, free %.1f MiB)\n",
                    __func__, entry.screen_bytes / 1048576.0, free_bytes / 1048576.0);
            continue;
        }

        if (cudaMalloc(&entry.screen_dev, entry.screen_bytes) != cudaSuccess) {
            entry.screen_dev = nullptr;
            entry.failed     = true;
            g_q80s_cache.push_back(entry);
            continue;
        }

        q80s_dispatch_pack(n_in, wptr, n_rows, entry.screen_dev, cuda_ctx->stream());
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        g_q80s_cache.push_back(entry);
        GGML_LOG_INFO("%s: packed 2-bit Q8_0 LM-head screen (%lld x %d, %.1f MiB VRAM)\n",
                __func__, (long long) n_rows, n_in, entry.screen_bytes / 1048576.0);
    }
}

int ggml_cuda_q80_screen_fusion_span(const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_q80_screen_enabled() || cgraph == nullptr) {
        return 0;
    }
    q80s_match m;
    if (q80s_match_node(cgraph, i, m) && m.kind == q80s_match::FUSED_TOPK) {
        return m.skip;
    }
    return 0;
}

int ggml_cuda_try_q80_screen(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_q80_screen_enabled() || cuda_ctx == nullptr || cgraph == nullptr) {
        return -1;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (cc < GGML_CUDA_CC_TURING) {
        return -1;
    }
    q80s_match m;
    if (!q80s_match_node(cgraph, i, m)) {
        return -1;
    }
    const ggml_tensor * mm   = cgraph->nodes[i];
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int     n_in   = (int) src0->ne[0];
    const int64_t n_rows = src0->ne[1];
    const int     ncols  = (int) src1->ne[1];

    void * screen_dev = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_q80s_mutex);
        const q80s_cache_entry * e = q80s_find_locked(cuda_ctx->device, src0->data, n_in, n_rows);
        if (e == nullptr || e->failed || e->screen_dev == nullptr) {
            return -1;
        }
        screen_dev = e->screen_dev;
    }

    cudaStream_t stream = cuda_ctx->stream();
    const size_t x_q8_1_bytes = (size_t) ncols * (size_t) (n_in / QK8_1) * sizeof(block_q8_1);
    ggml_cuda_pool_alloc<uint8_t> x_q8_1_alloc(cuda_ctx->pool(), x_q8_1_bytes);
    ggml_cuda_pool_alloc<uint8_t> scratch_alloc(cuda_ctx->pool(), q80s_scratch_bytes(n_rows, ncols));

    const int64_t s11 = src1->nb[1] / ggml_type_size(src1->type);
    const int64_t s12 = src1->nb[2] / ggml_type_size(src1->type);
    const int64_t s13 = src1->nb[3] / ggml_type_size(src1->type);
    quantize_row_q8_1_cuda(
        src1->data, src1->type, x_q8_1_alloc.get(),
        n_in, s11, s12, s13,
        n_in, ncols, 1, 1, stream);

    if (m.kind == q80s_match::FUSED_TOPK) {
        q80s_dispatch_run<false>(
            cuda_ctx->device, n_in, screen_dev, src0->data, x_q8_1_alloc.get(),
            n_rows, ncols, m.top_k, m.scale, scratch_alloc.get(),
            (int32_t *) m.cand_dst->data, (float *) m.vals_dst->data, stream);
        return m.skip;
    } else {
        q80s_dispatch_run<true>(
            cuda_ctx->device, n_in, screen_dev, src0->data, x_q8_1_alloc.get(),
            n_rows, ncols, m.top_k, m.scale, scratch_alloc.get(),
            nullptr, (float *) m.vals_dst->data, stream);
        return 0;
    }
}

void ggml_cuda_q80_screen_evict_range(int device, const void * base, size_t size) {
    if (base == nullptr || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_q80s_mutex);
    for (auto it = g_q80s_cache.begin(); it != g_q80s_cache.end(); ) {
        const uintptr_t p = (uintptr_t) it->weight_ptr;
        if (it->device == device && p >= lo && p < hi) {
            if (it->screen_dev != nullptr) {
                ggml_cuda_set_device(device);
                cudaFree(it->screen_dev);
            }
            it = g_q80s_cache.erase(it);
        } else {
            ++it;
        }
    }
}

#else

bool ggml_cuda_q80_screen_enabled() { return false; }
void ggml_cuda_q80_screen_prepare(ggml_backend_cuda_context *, const ggml_cgraph *) {}
int  ggml_cuda_try_q80_screen(ggml_backend_cuda_context *, const ggml_cgraph *, int) { return -1; }
int  ggml_cuda_q80_screen_fusion_span(const ggml_cgraph *, int) { return 0; }
void ggml_cuda_q80_screen_evict_range(int, const void *, size_t) {}

#endif
