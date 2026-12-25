#pragma once

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstddef>
#include <cstdint>
#include <memory>

// Fast AVX-512 VNNI multi-token MXFP4 CPU MoE executor + generalized SIMD vec_dot
// prefill-tail executor (2-matrix & 3-matrix SwiGLU/GeGLU/ReGLU, K-quants & MXFP4)
// with a persistent spin-wait thread pool.

enum llama_moe_tail_ffn_op : int32_t {
    LLAMA_MOE_TAIL_OP_RELU_SQR = 0, // 2-matrix: relu_clamp(up)^2
    LLAMA_MOE_TAIL_OP_SILU     = 1, // 3-matrix: silu(gate) * up (or ungated silu(up))
    LLAMA_MOE_TAIL_OP_GELU     = 2, // 3-matrix: gelu(gate) * up (tanh approx)
    LLAMA_MOE_TAIL_OP_GELU_ERF = 3, // 3-matrix: gelu_erf(gate) * up
    LLAMA_MOE_TAIL_OP_RELU     = 4, // 3-matrix: relu(gate) * up
};

using llama_moe_get_type_traits_cpu_fn = const struct ggml_type_traits_cpu * (*)(enum ggml_type);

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
    const ggml_tensor              * w_up           = nullptr; // [n_in, n_ff, n_expert] (null if w_gate_up set)
    const ggml_tensor              * w_gate         = nullptr; // optional [n_in, n_ff, n_expert]
    const ggml_tensor              * w_gate_up      = nullptr; // optional fused [n_in, 2*n_ff, n_expert] (gate then up)
    const ggml_tensor              * w_down         = nullptr; // [n_ff, n_out, n_expert]
    const float                    * input          = nullptr; // F32 [n_in, n_tok]
    const llama_moe_mxfp4_pair     * pairs          = nullptr; // sorted/grouped by expert_id
    int32_t                          n_pairs        = 0;
    float                          * output         = nullptr; // F32 [n_out, n_tok] (zeroed and accumulated)
    int32_t                          n_in           = 0;
    int32_t                          n_ff           = 0;
    int32_t                          n_out          = 0;
    int32_t                          n_tok          = 0;
    float                            relu_clamp     = 0.0f;
    int32_t                          ffn_op         = LLAMA_MOE_TAIL_OP_RELU_SQR;
    llama_moe_get_type_traits_cpu_fn get_traits_cpu = nullptr;
};

class llama_moe_mxfp4_pool {
public:
    llama_moe_mxfp4_pool();
    ~llama_moe_mxfp4_pool();

    llama_moe_mxfp4_pool(const llama_moe_mxfp4_pool &) = delete;
    llama_moe_mxfp4_pool & operator=(const llama_moe_mxfp4_pool &) = delete;

    // Returns true if this CPU supports the AVX-512 VNNI MXFP4 fast path.
    static bool supported();

    // Returns true if run_weighted() can execute the given weight types + op.
    static bool supports_weighted(
            const ggml_tensor * w_up,
            const ggml_tensor * w_gate,
            const ggml_tensor * w_gate_up,
            const ggml_tensor * w_down,
            int32_t ffn_op,
            llama_moe_get_type_traits_cpu_fn get_traits_cpu);

    // Execute the 2-matrix MXFP4 MoE (up -> relu_clamp -> sqr -> down) across n_threads workers.
    void run(const llama_moe_mxfp4_spec & spec, int32_t n_threads);

    // Execute batched weighted 2-matrix or 3-matrix MoE (MXFP4 AVX-512 fast path or generic ggml-cpu vec_dot),
    // accumulating output[local_tok * n_out + r] += weight * down(act(gate, up)) across n_threads workers.
    void run_weighted(const llama_moe_mxfp4_weighted_spec & spec, int32_t n_threads);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
