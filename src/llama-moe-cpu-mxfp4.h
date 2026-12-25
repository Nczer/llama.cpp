#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>

// Fast AVX-512 VNNI multi-token MXFP4 CPU MoE executor with a persistent spin-wait pool,
// used by llama_moe_cache::impl::serve() for 2-matrix MXFP4 MoE layers (e.g. NemoChonk / Mistral 5 Nano).

struct llama_moe_mxfp4_spec {
    const ggml_tensor * w_up   = nullptr; // MXFP4 [n_in, n_ff, n_expert]
    const ggml_tensor * w_down = nullptr; // MXFP4 [n_ff, n_out, n_expert]
    const float       * input  = nullptr; // F32 [n_in, 1, n_tokens]
    const int32_t     * ids    = nullptr; // I32 [n_used, n_tokens] (-1 = GPU, >=0 = CPU expert id)
    float             * output = nullptr; // F32 [n_out, n_used, n_tokens]
    int32_t             n_in     = 0;
    int32_t             n_ff     = 0;
    int32_t             n_out    = 0;
    int32_t             n_used   = 0;
    int32_t             n_tokens = 0;
    float               relu_clamp = 0.0f; // > 0: limit * tanh(x / limit) before relu + sqr
};

struct llama_moe_mxfp4_pair {
    int32_t expert_id = 0;
    int32_t local_tok = 0; // index in [0 .. n_tok - 1]
    float   weight    = 0.0f;
};

struct llama_moe_mxfp4_weighted_spec {
    const ggml_tensor          * w_up       = nullptr; // MXFP4 [n_in, n_ff, n_expert]
    const ggml_tensor          * w_down     = nullptr; // MXFP4 [n_ff, n_out, n_expert]
    const float                * input      = nullptr; // F32 [n_in, n_tok]
    const llama_moe_mxfp4_pair * pairs      = nullptr; // sorted/grouped by expert_id
    int32_t                      n_pairs    = 0;
    float                      * output     = nullptr; // F32 [n_out, n_tok] (zeroed and accumulated)
    int32_t                      n_in       = 0;
    int32_t                      n_ff       = 0;
    int32_t                      n_out      = 0;
    int32_t                      n_tok      = 0;
    float                        relu_clamp = 0.0f;
};

class llama_moe_mxfp4_pool {
public:
    llama_moe_mxfp4_pool();
    ~llama_moe_mxfp4_pool();

    llama_moe_mxfp4_pool(const llama_moe_mxfp4_pool &) = delete;
    llama_moe_mxfp4_pool & operator=(const llama_moe_mxfp4_pool &) = delete;

    // Returns true if this CPU supports the AVX-512 VNNI MXFP4 fast path.
    static bool supported();

    // Execute the 2-matrix MXFP4 MoE (up -> relu_clamp -> sqr -> down) across n_threads workers.
    void run(const llama_moe_mxfp4_spec & spec, int32_t n_threads);

    // Execute batched weighted 2-matrix MXFP4 MoE for arbitrary token counts, accumulating
    // output[local_tok * n_out + r] += weight * down(act(up(input[local_tok]))) across n_threads workers.
    void run_weighted(const llama_moe_mxfp4_weighted_spec & spec, int32_t n_threads);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
