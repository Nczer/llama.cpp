#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Shared mapped-host (UVA) doorbell between in-graph CUDA MoE cache kernels
// and the persistent host CPU worker pool.
//
// Protocol per layer inside a CUDA Graph:
//   1. cache_assign: routes up to cpu_max_exp cold misses (with token hit-count <= cpu_max_hits)
//      to CPU by writing expert_id into plane 4 of dst and -1 into planes 0..3.
//   2. cache_cpu_kick: packs active pairs & needed token rows cur[t] into h_x,
//      stores active_n_pairs, bumps gpu_seq, __threadfence_system(), and writes
//      kick_seq with st.release.sys. If n_pairs == 0, sets active_n_pairs = 0
//      and returns without waking CPU.
//   3. CPU pool runs gate + up + SiLU + down concurrently while GPU runs
//      shared_expert + cache_fill + experts_hit + experts_miss, writes h_y,
//      issues release fence, and stores done_seq = kick_seq.
//   4. cache_cpu_collect: if active_n_pairs == 0 returns immediately; otherwise
//      polls done_seq with ld.acquire.sys + __nanosleep(200) and scatter-adds
//      h_y into experts[pair_idx].

#define GGML_MOE_CPU_MAX_TOKENS 8
#define GGML_MOE_CPU_MAX_PAIRS  64

struct ggml_moe_cpu_doorbell {
    // Cache-line 0: GPU writes -> CPU polls
    volatile uint32_t kick_seq;
    volatile int32_t  layer_idx;
    volatile int32_t  n_tokens;
    volatile int32_t  n_pairs;
    volatile int32_t  n_used;
    volatile int32_t  n_embd;
    volatile uint32_t total_cpu_experts;
    volatile uint32_t total_cpu_pairs;
    uint32_t          _pad0[8];

    // Cache-line 1: CPU writes -> GPU polls
    volatile uint32_t done_seq;
    uint32_t          _pad1[15];

    // Cache-line 2: GPU-only persistent state across CUDA Graph replays
    uint32_t          gpu_seq;
    int32_t           active_n_pairs;
    uint32_t          _pad2[14];

    // Pair descriptors written by cache_cpu_kick, read by CPU & cache_cpu_collect
    int32_t           pair_idx[GGML_MOE_CPU_MAX_PAIRS];
    int32_t           expert_id[GGML_MOE_CPU_MAX_PAIRS];
    int32_t           tok_idx[GGML_MOE_CPU_MAX_PAIRS];
    int32_t           tok_mask[GGML_MOE_CPU_MAX_TOKENS];
    int32_t           _pad3[8];
};

#ifdef __CUDACC__
#define GGML_MOE_CPU_HD __host__ __device__
#else
#define GGML_MOE_CPU_HD
#endif

static inline GGML_MOE_CPU_HD size_t ggml_moe_cpu_doorbell_header_bytes(void) {
    return (sizeof(struct ggml_moe_cpu_doorbell) + 63u) & ~((size_t) 63u);
}

static inline GGML_MOE_CPU_HD size_t ggml_moe_cpu_doorbell_x_offset(void) {
    return ggml_moe_cpu_doorbell_header_bytes();
}

static inline GGML_MOE_CPU_HD size_t ggml_moe_cpu_doorbell_y_offset(int32_t max_embd) {
    const size_t x_bytes = (size_t) GGML_MOE_CPU_MAX_TOKENS * (size_t) max_embd * sizeof(float);
    return ggml_moe_cpu_doorbell_x_offset() + ((x_bytes + 63u) & ~((size_t) 63u));
}

static inline GGML_MOE_CPU_HD size_t ggml_moe_cpu_doorbell_total_bytes(int32_t max_embd) {
    const size_t y_bytes = (size_t) GGML_MOE_CPU_MAX_PAIRS * (size_t) max_embd * sizeof(float);
    return ggml_moe_cpu_doorbell_y_offset(max_embd) + ((y_bytes + 63u) & ~((size_t) 63u));
}

#ifdef __cplusplus
}
#endif
