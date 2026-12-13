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

#ifdef GGML_CUDA_USE_CUB
// Fast 1-pass partitioned exponent-interval top-k (adapted from NInfer / Basalt-Ada).
// Reads each input score from global memory ONCE into registers, selects each 4096-col partition's
// exact top-k using a single 256-bin histogram over the top 4 exponent intervals (falling back to
// exact in-register radix select if the boundary bin has >128 ties), then merges partitions in 1 pass.
namespace {

constexpr int TOPK_PART_PT    = 256;
constexpr int TOPK_PART_COLS  = 4096;
constexpr int TOPK_PART_MAX_K = 512;
constexpr int TOPK_PART_FAN   = 16;

struct TopKPartStorage {
    union {
        int histogram[4][256];
        unsigned scratch[16];
        cub::BlockScan<int, TOPK_PART_PT>::TempStorage scan;
        uint64_t ties[128];
    } temp;
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
};

static __device__ __forceinline__ uint32_t topk_warp_max_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ uint32_t topk_warp_or_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v |= __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint64_t topk_make_key(float s, int col) {
    // Normalize -0.0f to +0.0f and map NaN to lowest order (0).
    // Low 32 bits are ~col (>= 0x80000000 for col < 2^31), so valid keys are strictly > 0 and unique.
    const float v = s + 0.0f;
    const uint32_t ord = (v == v) ? top_k_float_to_ordered(v) : 0u;
    return ((uint64_t) ord << 32) | (uint32_t) (0xffffffffu - (uint32_t) col);
}

static __device__ __forceinline__ int topk_key_col(uint64_t k) {
    return (int) (0xffffffffu - (uint32_t) k);
}

template <int ITEMS, class Store>
static __device__ void topk_part_select_exact(uint64_t (&keys)[ITEMS], int count, int K, TopKPartStorage & s, Store store) {
    using Scan = cub::BlockScan<int, TOPK_PART_PT>;
    constexpr int BITS = 8, BINS = 256, COPIES = 4;
    const int tid = threadIdx.x;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) kept += (keys[j] != 0);
        int rank;
        Scan(s.temp.scan).ExclusiveSum(kept, rank);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (keys[j]) store(rank++, keys[j]);
        }
        return;
    }
    if (tid == 0) {
        uint64_t a = 0;
        for (int j = 0; j < ITEMS && !a; ++j) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0) {
        __syncthreads();
        uint64_t mine = 0;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (!mine && keys[j]) mine = keys[j];
        }
        if (mine) atomicMax((unsigned long long *) &s.anchor, (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t diff = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (keys[j]) diff |= keys[j] ^ anchor;
    }
    const uint32_t low  = topk_warp_or_u32((uint32_t) diff);
    const uint32_t high = topk_warp_or_u32((uint32_t) (diff >> 32));
    __syncthreads();
    if ((tid & 31) == 0) {
        s.temp.scratch[tid >> 5]       = low;
        s.temp.scratch[8 + (tid >> 5)] = high;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t lo = topk_warp_or_u32(tid < 8 ? s.temp.scratch[tid]     : 0u);
        const uint32_t hi = topk_warp_or_u32(tid < 8 ? s.temp.scratch[8 + tid] : 0u);
        if (tid == 0) {
            const int msb = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            s.shift = (msb / BITS) * BITS;
            s.mask  = s.shift >= 64 - BITS ? 0ULL : (~0ULL << (s.shift + BITS));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= BITS) {
        for (int i = tid; i < COPIES * BINS; i += TOPK_PART_PT) (&s.temp.histogram[0][0])[i] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint64_t key = keys[j];
            if (key && (key & mask) == prefix) {
                atomicAdd(&s.temp.histogram[(tid >> 5) % COPIES][(key >> shift) & (BINS - 1)], 1);
            }
        }
        __syncthreads();
        int hist = 0;
#pragma unroll
        for (int c = 0; c < COPIES; ++c) hist += s.temp.histogram[c][tid];
        __syncthreads();
        int below, total;
        Scan(s.temp.scan).ExclusiveSum(hist, below, total);
        const int above = total - below - hist;
        const int rem   = s.remaining;
        __syncthreads();
        if (above < rem && above + hist >= rem) {
            s.prefix |= (uint64_t) tid << shift;
            s.mask   |= (uint64_t) (BINS - 1) << shift;
            s.remaining = rem - above;
            s.selected_count = hist;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t thresh = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) kept += (keys[j] && keys[j] >= thresh);
    int rank;
    Scan(s.temp.scan).ExclusiveSum(kept, rank);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (keys[j] && keys[j] >= thresh) store(rank++, keys[j]);
    }
}

template <int ITEMS, class Store>
static __device__ void topk_part_select_fast(uint64_t (&keys)[ITEMS], int count, int K, TopKPartStorage & s, Store store) {
    static_assert(ITEMS <= 32, "ITEMS must fit in 32-bit mask");
    using Scan = cub::BlockScan<int, TOPK_PART_PT>;
    if (count <= K) {
        topk_part_select_exact<ITEMS>(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x;
    uint32_t highest = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) highest = max(highest, (uint32_t) (keys[j] >> 32));
    highest = topk_warp_max_u32(highest);
    if ((tid & 31) == 0) s.temp.scratch[tid >> 5] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = topk_warp_max_u32(tid < 8 ? s.temp.scratch[tid] : 0u);
        if (tid == 0) s.anchor = highest > (4u << 23) ? (highest - (4u << 23)) : 0u;
    }
    __syncthreads();
    const uint32_t base = (uint32_t) s.anchor;
    auto bin_for = [&](uint64_t key) -> uint32_t {
        const uint32_t sc = (uint32_t) (key >> 32);
        return min(255u, (max(base, sc) - base) >> 17);
    };
    for (int i = tid; i < 4 * 256; i += TOPK_PART_PT) (&s.temp.histogram[0][0])[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid >> 5) & 3][bin_for(keys[j])], 1);
    }
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) n += s.temp.histogram[c][tid];
    __syncthreads();
    int below;
    Scan(s.temp.scan).ExclusiveSum(n, below);
    const int above = count - below - n;
    __syncthreads();
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t) s.shift;
    const int boundary = s.selected_count;
    const int keep     = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        topk_part_select_exact<ITEMS>(keys, count, K, s, store);
        return;
    }
    uint32_t in_mask = 0, eq_mask = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (keys[j]) {
            const uint32_t b = bin_for(keys[j]);
            if (b > cutoff || (keep == boundary && b == cutoff)) in_mask |= (1u << j);
            else if (b == cutoff)                                eq_mask |= (1u << j);
        }
    }
    int rank;
    Scan(s.temp.scan).ExclusiveSum((__popc(in_mask) << 16) + __popc(eq_mask), rank);
    __syncthreads();
    uint64_t * ties = s.temp.ties;
    int oi = rank >> 16;
    int ti = rank & 65535;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (in_mask & (1u << j)) store(oi++, keys[j]);
        if (eq_mask & (1u << j)) ties[ti++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

static __global__ void __launch_bounds__(TOPK_PART_PT) top_k_part_stage1_kernel(
        const float * __restrict__ src,
        uint64_t * __restrict__ part_keys,
        int * __restrict__ dst_direct,
        int ncols, int k, int n_parts) {
    __shared__ TopKPartStorage smem;
    constexpr int ITEMS = TOPK_PART_COLS / TOPK_PART_PT; // 16
    const int part = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int col0 = part * TOPK_PART_COLS;
    const int cnt  = min(TOPK_PART_COLS, ncols - col0);
    const float * row_src = src + (size_t) row * ncols + col0;

    uint64_t keys[ITEMS];
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int off = tid + j * TOPK_PART_PT;
        keys[j] = (off < cnt) ? topk_make_key(row_src[off], col0 + off) : 0ULL;
    }

    if (n_parts == 1) {
        int * row_dst = dst_direct + (size_t) row * k;
        topk_part_select_fast<ITEMS>(keys, cnt, k, smem, [&](int r, uint64_t key) {
            row_dst[r] = topk_key_col(key);
        });
    } else {
        uint64_t * out = part_keys + ((size_t) row * n_parts + part) * k;
        const int out_k = min(cnt, k);
        topk_part_select_fast<ITEMS>(keys, cnt, out_k, smem, [&](int r, uint64_t key) {
            out[r] = key;
        });
        for (int r = out_k + tid; r < k; r += TOPK_PART_PT) {
            out[r] = 0ULL;
        }
    }
}

template <int ITEMS>
static __global__ void __launch_bounds__(TOPK_PART_PT) top_k_part_merge_kernel(
        const uint64_t * __restrict__ part_keys,
        int * __restrict__ dst,
        int k, int n_parts) {
    __shared__ TopKPartStorage smem;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int total = n_parts * k;
    const uint64_t * in = part_keys + (size_t) row * total;

    uint64_t keys[ITEMS];
    int valid = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int idx = tid + j * TOPK_PART_PT;
        const uint64_t key = (idx < total) ? in[idx] : 0ULL;
        keys[j] = key;
        valid += (key != 0ULL);
    }
    int below, cnt;
    cub::BlockScan<int, TOPK_PART_PT>(smem.temp.scan).ExclusiveSum(valid, below, cnt);
    __syncthreads();
    if (tid == 0) smem.selected_count = cnt;
    __syncthreads();
    cnt = smem.selected_count;
    __syncthreads();

    int * row_dst = dst + (size_t) row * k;
    topk_part_select_fast<ITEMS>(keys, cnt, k, smem, [&](int r, uint64_t key) {
        row_dst[r] = topk_key_col(key);
    });
}

static void top_k_part_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    const int n_parts = (ncols + TOPK_PART_COLS - 1) / TOPK_PART_COLS;
    if (n_parts == 1) {
        const dim3 grid(1, (unsigned) nrows, 1);
        top_k_part_stage1_kernel<<<grid, TOPK_PART_PT, 0, stream>>>(src, nullptr, dst, ncols, k, 1);
        return;
    }
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) n_parts * k * sizeof(uint64_t), nrows);
    ggml_cuda_pool_alloc<uint64_t> part_keys(pool, (size_t) chunk_nrows * n_parts * k);
    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = (int) std::min(chunk_nrows, nrows - i);
        const dim3 grid1(n_parts, iter_nrows, 1);
        top_k_part_stage1_kernel<<<grid1, TOPK_PART_PT, 0, stream>>>(
                src + (size_t) i * ncols, part_keys.get(), nullptr, ncols, k, n_parts);
        const int total = n_parts * k;
        if (total <= TOPK_PART_PT * 8) {
            top_k_part_merge_kernel<8><<<iter_nrows, TOPK_PART_PT, 0, stream>>>(
                    part_keys.get(), dst + (size_t) i * k, k, n_parts);
        } else if (total <= TOPK_PART_PT * 16) {
            top_k_part_merge_kernel<16><<<iter_nrows, TOPK_PART_PT, 0, stream>>>(
                    part_keys.get(), dst + (size_t) i * k, k, n_parts);
        } else {
            top_k_part_merge_kernel<32><<<iter_nrows, TOPK_PART_PT, 0, stream>>>(
                    part_keys.get(), dst + (size_t) i * k, k, n_parts);
        }
    }
}

} // namespace
#endif // GGML_CUDA_USE_CUB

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

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
#ifdef GGML_CUDA_USE_CUB
        const int n_parts = (int) ((ncols + TOPK_PART_COLS - 1) / TOPK_PART_COLS);
        if (k <= TOPK_PART_MAX_K && ncols > k && n_parts <= TOPK_PART_FAN && n_parts * k <= TOPK_PART_PT * 32) {
            top_k_part_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
            return;
        }
#endif // GGML_CUDA_USE_CUB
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
