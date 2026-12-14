#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
    ggml_tensor * cur            = nullptr; // [n_embd, n_tokens] expert input (for in-graph CPU miss offload)
    bool          silu_unclamped = false;   // true iff activation is standard gated SiLU(gate)*up without clamping
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // in-graph mapped-host CPU miss offload kick token (non-null iff CPU collect must follow build_experts)
    ggml_tensor * cpu_kick   = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t max_batch = 32, size_t segment_size = 512ULL * 1024 * 1024, const std::string & profile_load = "", const std::string & profile_save = "", bool auto_sized = false);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);
    // Strided variant for Ashlar blobs: queues unpinned slices via direct I/O; returns false for pinned slices or when direct I/O is off
    bool upload_experts_strided(const ggml_tensor * w, ggml_tensor * dst, size_t src_offset, size_t dst_offset, size_t size);
    bool has_direct_io() const;

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // Elastic VRAM resize, prefill arena borrow/restore, and status reporting
    int32_t resize_vram(int64_t reserve_mib, int32_t device_idx, llama_moe_cache_vram_status * out_status, bool update_reserve = true);
    int32_t borrow_begin(int64_t total_reserve_mib, int64_t floor_mib, llama_moe_cache_vram_status * out_status = nullptr);
    int32_t borrow_end(int64_t restore_reserve_mib, int32_t sync_warm_slots, llama_moe_cache_vram_status * out_status = nullptr);
    size_t  trickle_warm(size_t max_experts);
    bool    is_borrowed() const;
    bool    get_vram_status(llama_moe_cache_vram_status * out_status) const;
    size_t  total_host_bytes() const;
    bool    sample_expert_map(uint32_t max_cells, llama_moe_cache_expert_map * out_map) const;
    int64_t rebalance_host_pins(int64_t min_free_mib);
    uint64_t get_generation() const;
    void    record_prompt_usage(const ggml_tensor * w, const int32_t * counts, int32_t n_expert, int64_t n_tokens);
    // Populates sorted host-pin chunk end offsets relative to w->data (at most max_bounds) so callers
    // never issue a single cudaMemcpyAsync / cudaMemcpy2DAsync across distinct cudaHostRegister chunks.
    size_t  get_pin_boundaries(const ggml_tensor * w, size_t * out_bounds, size_t max_bounds) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::shared_ptr<llama_moe_cache>;
