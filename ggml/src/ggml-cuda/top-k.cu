#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Single-launch 3-pass (11+11+10-bit) radix top-k ported from jesdga95/basalt (MIT, sdsa_topk.cuh).
// Uses Volta+ __match_any_sync warp-aggregated histograms; zero Blackwell-only PTX, 100% Ada (sm_89) native.
// Bit-exact with top_k_float_to_ordered (lower-index tie-break, ascending index output, zero pool allocations).
namespace {

constexpr int TOP_K_RADIX3_THREADS   = 1024;
constexpr int TOP_K_RADIX3_HIST_BINS = 2048; // 11 bits for passes 0 & 1; 1024 bins (10 bits) for pass 2

struct top_k_radix3_shared {
    uint32_t hist[TOP_K_RADIX3_HIST_BINS];
    int32_t  wsum[32];
    int32_t  wt[32];
    uint32_t thr_bin;
    uint32_t need;
    uint32_t eq_total;
};

#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
static __device__ __forceinline__ void top_k_radix3_hist_add_warp(
        uint32_t * hist, bool valid, uint32_t bin, int lane) {
    const uint32_t k = valid ? bin : 0xffffffffu;
    const uint32_t m = __match_any_sync(0xffffffffu, k);
    if (valid && lane == (__ffs(m) - 1)) {
        atomicAdd(&hist[bin], (uint32_t) __popc(m));
    }
}

static __device__ __forceinline__ void top_k_radix3_find_thr_2048(top_k_radix3_shared & sm, uint32_t want) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b0   = tid * 2;
    const int b1   = b0 + 1;
    const uint32_t c0 = sm.hist[b0];
    const uint32_t c1 = sm.hist[b1];
    uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32) {
            pair_above += y;
        }
    }
    if (lane == 0) {
        sm.wsum[warp] = (int32_t) pair_above;
    }
    __syncthreads();
    uint32_t wv = (uint32_t) sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) {
            wv += y;
        }
    }
    const uint32_t hi_val    = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps  = warp < 31 ? hi_val : 0u;
    const uint32_t above_b0  = pair_above + hi_warps;
    const uint32_t above_b1  = above_b0 - c0;
    const uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin  = (uint32_t) b1;
        sm.need     = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin  = (uint32_t) b0;
        sm.need     = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

static __device__ __forceinline__ void top_k_radix3_find_thr_1024(top_k_radix3_shared & sm, uint32_t want) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t c0 = sm.hist[tid];
    uint32_t above = c0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) {
            above += y;
        }
    }
    if (lane == 0) {
        sm.wsum[warp] = (int32_t) above;
    }
    __syncthreads();
    uint32_t wv = (uint32_t) sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) {
            wv += y;
        }
    }
    const uint32_t hi_val       = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps     = warp < 31 ? hi_val : 0u;
    const uint32_t at_or_above  = above + hi_warps;
    const uint32_t strict_above = at_or_above - c0;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin  = (uint32_t) tid;
        sm.need     = want - strict_above;
        sm.eq_total = c0;
    }
    __syncthreads();
}

static __device__ __forceinline__ int top_k_radix3_block_excl_scan(int32_t * scratch, int cnt, int & total) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) {
            inc += y;
        }
    }
    if (lane == 31) {
        scratch[warp] = inc;
    }
    __syncthreads();
    int wv = scratch[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) {
            wv += y;
        }
    }
    total = __shfl_sync(0xffffffffu, wv, 31);
    const int prev   = __shfl_sync(0xffffffffu, wv, warp > 0 ? warp - 1 : 0);
    const int before = warp > 0 ? prev : 0;
    return before + (inc - cnt);
}

static __device__ __forceinline__ void top_k_radix3_emit_4x(
        top_k_radix3_shared & sm, const uint32_t (&ks)[4], uint8_t vmask, int64_t base_idx,
        uint32_t thr, uint32_t mask, uint32_t want_ties, int & ties_taken, int & out_base,
        int * __restrict__ row_dst) {
    uint8_t above_m = 0;
    uint8_t tie_m   = 0;
    int n_tie       = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vmask >> q) & 1u) {
            const uint32_t km = ks[q] & mask;
            if (km > thr) {
                above_m |= (uint8_t) (1u << q);
            } else if (km == thr) {
                tie_m |= (uint8_t) (1u << q);
                ++n_tie;
            }
        }
    }
    int all_t = 0;
    const int tie_off = top_k_radix3_block_excl_scan(sm.wt, n_tie, all_t);
    uint8_t keep_m = above_m;
    int t_cur = ties_taken + tie_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((tie_m >> q) & 1u) {
            if (t_cur < (int) want_ties) {
                keep_m |= (uint8_t) (1u << q);
            }
            ++t_cur;
        }
    }
    const int n_keep = __popc((unsigned) keep_m);
    int total_keep = 0;
    const int out_off = top_k_radix3_block_excl_scan(sm.wsum, n_keep, total_keep);
    int r_cur = out_base + out_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((keep_m >> q) & 1u) {
            row_dst[r_cur++] = (int) (base_idx + q);
        }
    }
    ties_taken += all_t;
    out_base   += total_keep;
    __syncthreads();
}
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA

// Single-read register-cached 11+11+10-bit radix top-k for ncols <= 8192 (8 floats/thread).
static __global__ void __launch_bounds__(TOP_K_RADIX3_THREADS) top_k_radix3_reg8k_kernel(
        const float * __restrict__ src, int * __restrict__ dst, int ncols, uint32_t k) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    if (k == 0u) {
        return;
    }
    __shared__ top_k_radix3_shared sm;
    const int row  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const float * __restrict__ s = src + (size_t) row * ncols;
    int * __restrict__ row_dst   = dst + (size_t) row * k;

    uint32_t rk0[4] = {0u, 0u, 0u, 0u};
    uint32_t rk1[4] = {0u, 0u, 0u, 0u};
    uint8_t vm0 = 0u;
    uint8_t vm1 = 0u;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const int base0 = tid << 2;
    const int base1 = (tid + TOP_K_RADIX3_THREADS) << 2;

    if (aligned16) {
        const float4 * __restrict__ s4 = reinterpret_cast<const float4 *>(s);
        const int n4 = ncols >> 2;
        if (tid < n4) {
            const float4 fv = s4[tid];
            rk0[0] = top_k_float_to_ordered(fv.x);
            rk0[1] = top_k_float_to_ordered(fv.y);
            rk0[2] = top_k_float_to_ordered(fv.z);
            rk0[3] = top_k_float_to_ordered(fv.w);
            vm0 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (base0 + q < ncols) {
                    rk0[q] = top_k_float_to_ordered(s[base0 + q]);
                    vm0 |= (uint8_t) (1u << q);
                }
            }
        }
        if (tid + TOP_K_RADIX3_THREADS < n4) {
            const float4 fv = s4[tid + TOP_K_RADIX3_THREADS];
            rk1[0] = top_k_float_to_ordered(fv.x);
            rk1[1] = top_k_float_to_ordered(fv.y);
            rk1[2] = top_k_float_to_ordered(fv.z);
            rk1[3] = top_k_float_to_ordered(fv.w);
            vm1 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (base1 + q < ncols) {
                    rk1[q] = top_k_float_to_ordered(s[base1 + q]);
                    vm1 |= (uint8_t) (1u << q);
                }
            }
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (base0 + q < ncols) {
                rk0[q] = top_k_float_to_ordered(s[base0 + q]);
                vm0 |= (uint8_t) (1u << q);
            }
            if (base1 + q < ncols) {
                rk1[q] = top_k_float_to_ordered(s[base1 + q]);
                vm1 |= (uint8_t) (1u << q);
            }
        }
    }

    sm.hist[tid] = 0u;
    sm.hist[tid + TOP_K_RADIX3_THREADS] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok0 = ((vm0 >> q) & 1u) != 0u;
        top_k_radix3_hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] >> 21) : 0u, lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok1 = ((vm1 >> q) & 1u) != 0u;
        top_k_radix3_hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] >> 21) : 0u, lane);
    }
    __syncthreads();
    top_k_radix3_find_thr_2048(sm, k);
    uint32_t pre  = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + TOP_K_RADIX3_THREADS] = 0u;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            top_k_radix3_hist_add_warp(sm.hist, ok0, ok0 ? ((rk0[q] >> 10) & 0x7FFu) : 0u, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            top_k_radix3_hist_add_warp(sm.hist, ok1, ok1 ? ((rk1[q] >> 10) & 0x7FFu) : 0u, lane);
        }
        __syncthreads();
        top_k_radix3_find_thr_2048(sm, want);
        pre  |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want  = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            top_k_radix3_hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] & 0x3FFu) : 0u, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            top_k_radix3_hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] & 0x3FFu) : 0u, lane);
        }
        __syncthreads();
        top_k_radix3_find_thr_1024(sm, want);
        pre  |= sm.thr_bin;
        mask  = 0xFFFFFFFFu;
        want  = sm.need;
    }

    int ties_taken = 0;
    int out_base   = 0;
    top_k_radix3_emit_4x(sm, rk0, vm0, base0, pre, mask, want, ties_taken, out_base, row_dst);
    if (ncols > 4096) {
        top_k_radix3_emit_4x(sm, rk1, vm1, base1, pre, mask, want, ties_taken, out_base, row_dst);
    }
#else
    GGML_UNUSED_VARS(src, dst, ncols, k);
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
}

// General single-block 3-pass (11+11+10-bit) coalesced float4 radix top-k for multi-row prefill (8192 < ncols <= 32768).
static __global__ void __launch_bounds__(TOP_K_RADIX3_THREADS) top_k_radix3_stage_kernel(
        const float * __restrict__ src, int * __restrict__ dst, int64_t ncols, uint32_t k) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    if (k == 0u) {
        return;
    }
    __shared__ top_k_radix3_shared sm;
    const int row  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const float * __restrict__ s = src + (size_t) row * ncols;
    int * __restrict__ row_dst   = dst + (size_t) row * k;
    const bool aligned16         = (((uintptr_t) s) & 15u) == 0u;
    const float4 * __restrict__ s4 = reinterpret_cast<const float4 *>(s);
    const int64_t n4 = ncols >> 2;

    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < ncols; c0 += 4 * TOP_K_RADIX3_THREADS) {
            const int64_t i4   = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4]     = {0u, 0u, 0u, 0u};
            uint8_t vm         = 0u;
            if (aligned16 && i4 < n4) {
                const float4 fv = s4[i4];
                ks[0] = top_k_float_to_ordered(fv.x);
                ks[1] = top_k_float_to_ordered(fv.y);
                ks[2] = top_k_float_to_ordered(fv.z);
                ks[3] = top_k_float_to_ordered(fv.w);
                vm = 0xFu;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (bidx + q < ncols) {
                        ks[q] = top_k_float_to_ordered(s[bidx + q]);
                        vm |= (uint8_t) (1u << q);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                top_k_radix3_hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + TOP_K_RADIX3_THREADS] = 0u;
    __syncthreads();
    scan_hist(0u, 0u, 21, 0x7FFu);
    top_k_radix3_find_thr_2048(sm, k);
    uint32_t pre  = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + TOP_K_RADIX3_THREADS] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        top_k_radix3_find_thr_2048(sm, want);
        pre  |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want  = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        top_k_radix3_find_thr_1024(sm, want);
        pre  |= sm.thr_bin;
        mask  = 0xFFFFFFFFu;
        want  = sm.need;
    }

    int ties_taken = 0;
    int out_base   = 0;
    for (int64_t c0 = 0; c0 < ncols; c0 += 4 * TOP_K_RADIX3_THREADS) {
        const int64_t i4   = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4]     = {0u, 0u, 0u, 0u};
        uint8_t vm         = 0u;
        if (aligned16 && i4 < n4) {
            const float4 fv = s4[i4];
            ks[0] = top_k_float_to_ordered(fv.x);
            ks[1] = top_k_float_to_ordered(fv.y);
            ks[2] = top_k_float_to_ordered(fv.z);
            ks[3] = top_k_float_to_ordered(fv.w);
            vm = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (bidx + q < ncols) {
                    ks[q] = top_k_float_to_ordered(s[bidx + q]);
                    vm |= (uint8_t) (1u << q);
                }
            }
        }
        top_k_radix3_emit_4x(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, row_dst);
    }
#else
    GGML_UNUSED_VARS(src, dst, ncols, k);
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
}

} // namespace
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && k <= ncols) {
        if (ncols <= 8192) {
            top_k_radix3_reg8k_kernel<<<(unsigned) nrows, TOP_K_RADIX3_THREADS, 0, stream>>>(
                src0_d, dst_d, (int) ncols, (uint32_t) k);
            return;
        }
        if (ncols <= 32768 && nrows >= 16) {
            top_k_radix3_stage_kernel<<<(unsigned) nrows, TOP_K_RADIX3_THREADS, 0, stream>>>(
                src0_d, dst_d, ncols, (uint32_t) k);
            return;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
