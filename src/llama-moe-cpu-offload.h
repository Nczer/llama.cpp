#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-moe-cpu.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_moe_cpu_layer_desc {
    const uint8_t * gate_data = nullptr;
    size_t          gate_nb1  = 0;
    size_t          gate_nb2  = 0;
    ggml_type       gate_type = GGML_TYPE_COUNT;

    const uint8_t * up_data   = nullptr;
    size_t          up_nb1    = 0;
    size_t          up_nb2    = 0;
    ggml_type       up_type   = GGML_TYPE_COUNT;

    const uint8_t * down_data = nullptr;
    size_t          down_nb1  = 0;
    size_t          down_nb2  = 0;
    ggml_type       down_type = GGML_TYPE_COUNT;

    int32_t         n_embd    = 0;
    int32_t         n_ff      = 0;
    int32_t         n_expert  = 0;
    bool            supported = false;
};

// Persistent hybrid spin/park CPU worker pool servicing in-graph CUDA MoE misses
// through a single UVA mapped-host doorbell.
class llama_moe_cpu_offload {
public:
    llama_moe_cpu_offload(
        ggml_backend_buffer_type_t uva_buft,
        std::vector<llama_moe_cpu_layer_desc> layers,
        int32_t max_embd,
        int32_t max_ff,
        int32_t n_threads,
        int32_t max_hits,
        int32_t max_exp);
    ~llama_moe_cpu_offload();

    llama_moe_cpu_offload(const llama_moe_cpu_offload &) = delete;
    llama_moe_cpu_offload & operator=(const llama_moe_cpu_offload &) = delete;

    bool ok() const;
    bool layer_supported(int32_t il) const;
    ggml_moe_cpu_doorbell * doorbell() const;
    int32_t max_hits() const;
    int32_t max_exp() const;
    int32_t max_embd() const;

    uint32_t total_cpu_experts() const;
    uint32_t total_cpu_pairs() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
