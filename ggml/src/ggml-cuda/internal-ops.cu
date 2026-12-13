#include "internal-ops.cuh"
#include "top-k-mask.cuh"
#include "ggml-moe-cpu.h"

#include <algorithm>

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops
#define CUDA_CACHE_MAX_SMEM (32*1024)

static_assert(CUDA_CACHE_FILL_STREAMS + 1 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, const cache_state st,
        const int il, const int n_ids, const int n_tokens,
        const bool has_cpu_plane, const int cpu_max_hits, const int cpu_max_exp) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if miss, -3 if CPU-routed
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_cnt   = s_first + st.n_expert; // [n_expert] token hit count of each expert in this ubatch
    int32_t * s_uniq  = s_cnt   + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] GPU misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int n_hit_shr;

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
        s_cnt[e]   = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            s_cnt[e]++;
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses (including CPU-routed ones so frequent cold experts warm up), the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const bool allow_cpu = has_cpu_plane && cpu_max_hits > 0 && cpu_max_exp > 0 && (*st.n_filled >= st.n_slots);
        int n     = 0;
        int n_hit = 0;
        int n_cpu = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t e = s_uniq[k];
            const int32_t s = s_slot[e];
            if (s < 0) {
                if (allow_cpu && s_cnt[e] <= cpu_max_hits && n_cpu < cpu_max_exp && cache_class_of(st, il*st.n_expert + e) == 0) {
                    s_slot[e] = -3;
                    n_cpu++;
                } else {
                    s_miss[n++] = k;
                }
            } else {
                st.log[3 + 2*n_hit + 0] = e;
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }
        // the misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > 0 && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss    = n;
        n_hit_shr = n_hit;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = 0; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_hit_shr + i) + 0] = e;
                st.log[3 + 2*(n_hit_shr + i) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = s_ids[i];
        const int32_t s = s_slot[e];
        if (s == -3) {
            dst[i]           = -1;
            dst[2*n_ids + i] = -1;
            dst[3*n_ids + i] = -1;
            if (has_cpu_plane) {
                dst[4*n_ids + i] = e;
            }
        } else {
            const bool copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
            dst[i]           = s;
            dst[2*n_ids + i] = copied ? -1 : s;
            dst[3*n_ids + i] = copied ? s : -1;
            if (has_cpu_plane) {
                dst[4*n_ids + i] = -1;
            }
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_hit_shr;
        st.log[1] = n_miss;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay
// params: layer, n_slots, n_class
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (3*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && (op->ne[1] == 4 || op->ne[1] == 5) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];
    const int32_t       il  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const bool has_cpu_plane = dst->ne[1] == 5;
    const int32_t cpu_max_hits = has_cpu_plane ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] : 0;
    const int32_t cpu_max_exp  = has_cpu_plane ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] : 0;

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, st, il, (int) ggml_nelements(ids), (int) ggml_nrows(ids),
        has_cpu_plane, cpu_max_hits, cpu_max_exp);
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    if (host == nullptr) {
        return true;
    }
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, host) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == host;
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);

    // the result is the list, in place; scale blocks for >= 1 MiB combined blob rows (1-DMA Ashlar layout)
    const int n_fill_blocks = rows->nb[dim] >= 1024 * 1024 ? 2 * CUDA_CACHE_FILL_BLOCKS : CUDA_CACHE_FILL_BLOCKS;
    const ggml_cuda_kernel_launch_params launch_params(dim3(n_fill_blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

// ggml_internal_cache_cpu_kick: pack CPU-routed miss descriptors + needed cur rows into UVA doorbell and wake CPU pool
static __global__ void cache_cpu_kick(
        const int32_t * assign_ptr, const char * cur_ptr, size_t cur_nb1,
        ggml_moe_cpu_doorbell * db, int il, int n_ids, int n_used, int n_tokens, int n_embd, int max_embd) {
    __shared__ int32_t s_pair_idx[GGML_MOE_CPU_MAX_PAIRS];
    __shared__ int32_t s_exp_id[GGML_MOE_CPU_MAX_PAIRS];
    __shared__ int32_t s_tok_idx[GGML_MOE_CPU_MAX_PAIRS];
    __shared__ int32_t s_tok_mask[GGML_MOE_CPU_MAX_TOKENS];
    __shared__ int32_t s_n_pairs;
    __shared__ int32_t s_n_exp;

    if (threadIdx.x == 0) {
        for (int t = 0; t < GGML_MOE_CPU_MAX_TOKENS; ++t) {
            s_tok_mask[t] = 0;
        }
        const int32_t * cpu_plane = assign_ptr + 4 * n_ids;
        int np = 0;
        int ne = 0;
        for (int i = 0; i < n_ids && np < GGML_MOE_CPU_MAX_PAIRS; ++i) {
            const int32_t e = cpu_plane[i];
            if (e >= 0) {
                const int32_t t = i / n_used;
                bool dup = false;
                for (int q = 0; q < np; ++q) {
                    if (s_exp_id[q] == e) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    ne++;
                }
                s_pair_idx[np] = i;
                s_exp_id[np]   = e;
                s_tok_idx[np]  = t;
                if (t < GGML_MOE_CPU_MAX_TOKENS) {
                    s_tok_mask[t] = 1;
                }
                np++;
            }
        }
        s_n_pairs = np;
        s_n_exp   = ne;
    }
    __syncthreads();

    const int np = s_n_pairs;
    if (np == 0) {
        if (threadIdx.x == 0) {
            db->active_n_pairs = 0;
        }
        return;
    }

    // Copy only the active token input rows into UVA h_x
    float * h_x = (float *) ((char *) db + ggml_moe_cpu_doorbell_x_offset());
    for (int t = 0; t < n_tokens && t < GGML_MOE_CPU_MAX_TOKENS; ++t) {
        if (s_tok_mask[t] == 0) {
            continue;
        }
        const float * src_row = (const float *) (cur_ptr + (size_t) t * cur_nb1);
        float * dst_row = h_x + (size_t) t * (size_t) max_embd;
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            dst_row[d] = src_row[d];
        }
    }

    for (int p = threadIdx.x; p < np; p += blockDim.x) {
        db->pair_idx[p]  = s_pair_idx[p];
        db->expert_id[p] = s_exp_id[p];
        db->tok_idx[p]   = s_tok_idx[p];
    }
    if (threadIdx.x < GGML_MOE_CPU_MAX_TOKENS) {
        db->tok_mask[threadIdx.x] = s_tok_mask[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        db->layer_idx      = il;
        db->n_tokens       = n_tokens;
        db->n_pairs        = np;
        db->n_used         = n_used;
        db->n_embd         = n_embd;
        db->active_n_pairs = np;
        db->total_cpu_experts += (uint32_t) s_n_exp;
        db->total_cpu_pairs   += (uint32_t) np;
        const uint32_t next_seq = db->gpu_seq + 1u;
        db->gpu_seq = next_seq;
        __threadfence_system();
#if __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&db->kick_seq), "r"(next_seq) : "memory");
#else
        db->kick_seq = next_seq;
        __threadfence_system();
#endif
    }
}

static bool ggml_cuda_internal_cache_cpu_kick_supported(const ggml_tensor * op) {
    const ggml_tensor * assign = op->src[0];
    const ggml_tensor * cur    = op->src[1];
    return assign != nullptr && cur != nullptr &&
        assign->type == GGML_TYPE_I32 && assign->ne[1] == 5 && ggml_is_contiguous(assign) &&
        cur->type == GGML_TYPE_F32 && cur->ne[1] <= GGML_MOE_CPU_MAX_TOKENS &&
        assign->ne[0] <= GGML_MOE_CPU_MAX_PAIRS;
}

static void ggml_cuda_internal_cache_cpu_kick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * assign = dst->src[0];
    const ggml_tensor * cur    = dst->src[1];
    int64_t db_addr = 0;
    memcpy(&db_addr, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 0], sizeof(db_addr));
    const int32_t il       = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int32_t n_used   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int32_t max_embd = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    auto * db = (ggml_moe_cpu_doorbell *) (intptr_t) db_addr;

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(cache_cpu_kick, launch_params,
        (const int32_t *) assign->data, (const char *) cur->data, (size_t) cur->nb[1],
        db, (int) il, (int) assign->ne[0], (int) n_used, (int) cur->ne[1], (int) cur->ne[0], (int) max_embd);
}

// ggml_internal_cache_cpu_collect: wait for CPU pool completion and scatter-add h_y into experts [n_embd, n_used, n_tokens]
static __global__ void cache_cpu_collect(
        char * experts_ptr, size_t nb1, size_t nb2,
        ggml_moe_cpu_doorbell * db, int n_embd, int n_used, int max_embd) {
    __shared__ int32_t s_n_pairs;
    if (threadIdx.x == 0) {
        const int np = db->active_n_pairs;
        s_n_pairs = np;
        if (np > 0) {
            const uint32_t expected = db->gpu_seq;
            while (true) {
                uint32_t done = 0;
#if __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(done) : "l"(&db->done_seq) : "memory");
#else
                done = db->done_seq;
                __threadfence_system();
#endif
                if (done == expected) {
                    break;
                }
#if __CUDA_ARCH__ >= 700
                __nanosleep(200);
#endif
            }
        }
    }
    __syncthreads();

    const int np = s_n_pairs;
    if (np > 0) {
        const float * h_y = (const float *) ((const char *) db + ggml_moe_cpu_doorbell_y_offset(max_embd));
        for (int p = 0; p < np; ++p) {
            const int flat = db->pair_idx[p];
            const int tok  = flat / n_used;
            const int k    = flat - tok * n_used;
            float * dst_row = (float *) (experts_ptr + (size_t) tok * nb2 + (size_t) k * nb1);
            const float * src_row = h_y + (size_t) p * (size_t) max_embd;
            for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
                // Bypass GPU L1 cache when reading CPU-written UVA host memory (same h_y address reused each layer!)
                dst_row[d] += __ldcv(&src_row[d]);
            }
        }
    }
}

static bool ggml_cuda_internal_cache_cpu_collect_supported(const ggml_tensor * op) {
    return op->type == GGML_TYPE_F32 && op->src[0] != nullptr && op->src[1] != nullptr &&
        op->src[0]->type == GGML_TYPE_F32;
}

static void ggml_cuda_internal_cache_cpu_collect(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    int64_t db_addr = 0;
    memcpy(&db_addr, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 0], sizeof(db_addr));
    const int32_t max_embd = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    auto * db = (ggml_moe_cpu_doorbell *) (intptr_t) db_addr;

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(cache_cpu_collect, launch_params,
        (char *) dst->data, (size_t) dst->nb[1], (size_t) dst->nb[2],
        db, (int) dst->ne[0], (int) dst->ne[1], (int) max_embd);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_top_k_rows",   ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign",      ggml_cuda_internal_cache_assign_supported,      ggml_cuda_internal_cache_assign      },
    { "ggml_internal_cache_book",        ggml_cuda_internal_cache_book_supported,        ggml_cuda_internal_cache_book        },
    { "ggml_internal_cache_fill",        ggml_cuda_internal_cache_fill_supported,        ggml_cuda_internal_cache_fill        },
    { "ggml_internal_cache_cpu_kick",    ggml_cuda_internal_cache_cpu_kick_supported,    ggml_cuda_internal_cache_cpu_kick    },
    { "ggml_internal_cache_cpu_collect", ggml_cuda_internal_cache_cpu_collect_supported, ggml_cuda_internal_cache_cpu_collect },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
