#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, nf.trunk);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, nf.trunk);
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    static const bool compact_mask_en = []() -> bool {
        const char * e = std::getenv("LLAMA_NEMOCHONK_COMPACT_MASK");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    static const bool sparse_fa_rows_en = []() -> bool {
        const char * e = std::getenv("LLAMA_NEMOCHONK_SPARSE_FA_ROWS");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();

    auto * inp = build_inp_mem_hybrid();
    auto * ids = n_outputs > 0 ? build_inp_out_ids() : nullptr;

    const auto * mctx_attn = inp->get_attn()->mctx;
    use_sparse_fa_rows = sparse_fa_rows_en && cparams.flash_attn && cparams.fused_kv_rows &&
                         !cparams.training && mctx_attn->get_n_stream() == 1;
    use_compact_mask   = compact_mask_en && cparams.causal_attn && cparams.n_seq_max <= 64 &&
                         !cparams.training && ubatch.attn_scope == nullptr &&
                         mctx_attn->get_n_stream() == 1 &&
                         hparams.swa_type == LLAMA_SWA_TYPE_NONE &&
                         hparams.f_max_alibi_bias == 0.0f &&
                         hparams.n_pos_per_embd() == 1;

    bool cropped_to_ids = false;
    auto * x = draft ? build_mtp(inp, ids, cropped_to_ids) : build_trunk(inp);
    if (x == nullptr) {
        return;
    }
    if (!cropped_to_ids && crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (n_outputs == 0 && !cparams.embeddings) {
        ggml_build_forward_expand(gf, x);
        return;
    }
    if (!cropped_to_ids && crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    ggml_tensor * out_w = draft ? get_mtp_output(model.output) : model.output;
    res->t_logits = build_lora_mm(out_w, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    if (use_compact_mask) {
        inp_causal = build_inp_causal_meta(inp->get_attn()->mctx, /*is_hybrid=*/true, /*only_outputs=*/false);
    }

    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    const char * hc_buf_name = (model.layers[0].hc_attn_mix != nullptr && model.layers[0].hc_attn_mix->buffer != nullptr)
        ? ggml_backend_buffer_name(model.layers[0].hc_attn_mix->buffer) : nullptr;
    const bool use_hc_fused = (n_stream == 3 && !cparams.training && (loras == nullptr || loras->empty()) &&
            model.layers[0].hc_attn_mix != nullptr &&
            model.layers[0].hc_attn_mix->type == GGML_TYPE_F32 &&
            hc_buf_name != nullptr &&
            (std::strncmp(hc_buf_name, "CUDA", 4) == 0 || std::strncmp(hc_buf_name, "ROCm", 4) == 0));
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        if (use_hc_fused && weights->type == GGML_TYPE_F32) {
            ggml_tensor * st = ggml_is_contiguous(streams) ? streams : ggml_cont(ctx0, streams);
            ggml_tensor * args[] = { weights, st };
            auto * sum = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1, args, 2,
                    nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_hc_read"));
            return build_norm(sum, norm, nullptr, LLM_NORM_RMS, il);
        }
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        if (use_hc_fused && mix->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32) {
            ggml_tensor * st = ggml_is_contiguous(streams) ? streams : ggml_cont(ctx0, streams);
            ggml_tensor * up = ggml_is_contiguous(update)  ? update  : ggml_cont(ctx0, update);
            ggml_tensor * args[] = { mix, weights, up };
            streams = ggml_custom_inplace(ctx0, st, args, 3,
                    nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_hc_write"));
            ggml_build_forward_expand(gf, streams);
            return;
        }
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        if (n_tokens <= 8192) {
            auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
            streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
            return;
        }
        // Chunked residual stream update: updates streams in-place via ggml_set_inplace when the
        // max chunk byte offset fits ggml_set's 1 GiB limit (eliminates both the 1.15 GiB second
        // streams buffer and the concat tree), falling back to a concat tree for larger batches.
        constexpr int64_t stream_chunk = 8192;
        ggml_tensor * st_base = ggml_is_contiguous(streams) ? streams : ggml_cont(ctx0, streams);
        ggml_tensor * up_base = ggml_is_contiguous(update)  ? update  : ggml_cont(ctx0, update);
        const int64_t last_t0 = ((n_tokens - 1) / stream_chunk) * stream_chunk;
        const size_t  max_off = (size_t) last_t0 * (size_t) n_embd * st_base->nb[1];
        if (max_off < (size_t) (1ULL << 30)) {
            ggml_tensor * cur_st = st_base;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += stream_chunk) {
                const int64_t nt = std::min(stream_chunk, n_tokens - t0);
                const size_t st_off = (size_t) t0 * (size_t) n_embd * cur_st->nb[1];
                auto * st_c = ggml_view_2d(ctx0, cur_st, n_stream, n_embd * nt, cur_st->nb[1], st_off);
                auto * u_c  = ggml_view_2d(ctx0, up_base, 1, n_embd * nt, up_base->nb[0],
                        (size_t) t0 * (size_t) n_embd * up_base->nb[0]);
                auto * out_c = ggml_add(ctx0, build_lora_mm(mix, st_c), build_lora_mm(w, u_c));
                cur_st = ggml_set_inplace(ctx0, cur_st, out_c, cur_st->nb[1], cur_st->nb[2], cur_st->nb[3], st_off);
                ggml_build_forward_expand(gf, cur_st);
            }
            streams = cur_st;
            return;
        }
        std::vector<ggml_tensor *> chunks;
        chunks.reserve((size_t) ((n_tokens + stream_chunk - 1) / stream_chunk));
        for (int64_t t0 = 0; t0 < n_tokens; t0 += stream_chunk) {
            const int64_t nt = std::min(stream_chunk, n_tokens - t0);
            auto * st_c = ggml_view_2d(ctx0, st_base, n_stream, n_embd * nt, st_base->nb[1],
                    (size_t) t0 * (size_t) n_embd * st_base->nb[1]);
            auto * u_c  = ggml_view_2d(ctx0, up_base, 1, n_embd * nt, up_base->nb[0],
                    (size_t) t0 * (size_t) n_embd * up_base->nb[0]);
            auto * out_c = ggml_add(ctx0, build_lora_mm(mix, st_c), build_lora_mm(w, u_c));
            ggml_build_forward_expand(gf, out_c);
            chunks.push_back(out_c);
        }
        while (chunks.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((chunks.size() + 1) / 2);
            for (size_t i = 0; i < chunks.size(); i += 2) {
                next.push_back(i + 1 < chunks.size() ? ggml_concat(ctx0, chunks[i], chunks[i + 1], 1) : chunks[i]);
            }
            chunks = std::move(next);
        }
        streams = chunks[0];
    };

    static const bool moe_overlap_en = []() -> bool {
        const char * e = std::getenv("LLAMA_NEMOCHONK_MOE_OVERLAP");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        const bool overlap_prefill = n_tokens > 32 &&
            l.ffn_down_exps != nullptr && l.ffn_down_exps->buffer != nullptr &&
            ggml_backend_buffer_is_host(l.ffn_down_exps->buffer);
        if (moe_overlap_en && moe_cache != nullptr && (n_tokens <= 32 || overlap_prefill) && l.ffn_norm && shortcut != nullptr) {
            cur = build_moe_overlap(shortcut, il, [&]() -> ggml_tensor * {
                cb(cur, "attn_norm", il);
                ggml_build_forward_expand(gf, cur);
                auto * mixed = hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur, il) : build_mqa(inp, cur, il);
                write(l.hc_attn_mix, l.hc_attn_write, mixed);
                auto * ffn_in = read(l.hc_ffn_read, l.ffn_norm, il);
                ggml_tensor * shared = nullptr;
                if (ffn_in->ne[1] > 8192) {
                    constexpr int64_t ffn_chunk = 8192;
                    ggml_tensor * x_base = ggml_is_contiguous(ffn_in) ? ffn_in : ggml_cont(ctx0, ffn_in);
                    std::vector<ggml_tensor *> chunks;
                    chunks.reserve((size_t) ((ffn_in->ne[1] + ffn_chunk - 1) / ffn_chunk));
                    for (int64_t t0 = 0; t0 < ffn_in->ne[1]; t0 += ffn_chunk) {
                        const int64_t nt = std::min(ffn_chunk, ffn_in->ne[1] - t0);
                        auto * x_c = ggml_view_2d(ctx0, x_base, x_base->ne[0], nt, x_base->nb[1], (size_t) t0 * x_base->nb[1]);
                        auto * o_c = build_ffn(x_c,
                                l.ffn_up_shexp,   nullptr,
                                nullptr,          nullptr,
                                l.ffn_down_shexp, nullptr,
                                nullptr,
                                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                        ggml_build_forward_expand(gf, o_c);
                        chunks.push_back(o_c);
                    }
                    while (chunks.size() > 1) {
                        std::vector<ggml_tensor *> next;
                        next.reserve((chunks.size() + 1) / 2);
                        for (size_t i = 0; i < chunks.size(); i += 2) {
                            next.push_back(i + 1 < chunks.size() ? ggml_concat(ctx0, chunks[i], chunks[i + 1], 1) : chunks[i]);
                        }
                        chunks = std::move(next);
                    }
                    shared = chunks[0];
                } else {
                    shared = build_ffn(ffn_in,
                            l.ffn_up_shexp,   nullptr,
                            nullptr,          nullptr,
                            l.ffn_down_shexp, nullptr,
                            nullptr,
                            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                }
                ggml_build_forward_expand(gf, shared);
                return shared;
            });
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        } else {
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);
            if (shortcut != nullptr) {
                // Materialize pre-attention MoE shortcut before write() updates streams in-place.
                ggml_build_forward_expand(gf, shortcut);
            }
            if (hparams.is_recr(il)) {
                cur = build_gdp(inp->get_recr(), cur, il);
            } else {
                cur = build_mqa(inp, cur, il);
            }
            write(l.hc_attn_mix, l.hc_attn_write, cur);
            if (l.ffn_norm) {
                cur = read(l.hc_ffn_read, l.ffn_norm, il);
                if (shortcut) {
                    cur = build_moe(cur, shortcut, il);
                } else if (cur->ne[1] > 8192) {
                    constexpr int64_t ffn_chunk = 8192;
                    ggml_tensor * cur_base = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
                    std::vector<ggml_tensor *> chunks;
                    chunks.reserve((size_t) ((cur->ne[1] + ffn_chunk - 1) / ffn_chunk));
                    for (int64_t t0 = 0; t0 < cur->ne[1]; t0 += ffn_chunk) {
                        const int64_t nt = std::min(ffn_chunk, cur->ne[1] - t0);
                        auto * x_c = ggml_view_2d(ctx0, cur_base, cur_base->ne[0], nt, cur_base->nb[1], (size_t) t0 * cur_base->nb[1]);
                        auto * o_c = build_ffn(x_c,
                                l.ffn_up,   nullptr,
                                nullptr,    nullptr,
                                l.ffn_down, nullptr,
                                nullptr,
                                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                        ggml_build_forward_expand(gf, o_c);
                        chunks.push_back(o_c);
                    }
                    while (chunks.size() > 1) {
                        std::vector<ggml_tensor *> next;
                        next.reserve((chunks.size() + 1) / 2);
                        for (size_t i = 0; i < chunks.size(); i += 2) {
                            next.push_back(i + 1 < chunks.size() ? ggml_concat(ctx0, chunks[i], chunks[i + 1], 1) : chunks[i]);
                        }
                        chunks = std::move(next);
                    }
                    cur = chunks[0];
                } else {
                    cur = build_ffn(cur,
                            l.ffn_up,   nullptr,
                            nullptr,    nullptr,
                            l.ffn_down, nullptr,
                            nullptr,
                            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                }
                write(l.hc_ffn_mix, l.hc_ffn_write, cur);
            }
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor * ids,
        bool & cropped_to_ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, get_mtp_tok_embd(model.tok_embd), input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);

    static const bool mtp_kv_only_en = []() -> bool {
        const char * e = std::getenv("LLAMA_NEMOCHONK_MTP_KV_ONLY");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    // MTP is a single layer: non-output tokens only need their K/V and indexer K written to cache.
    // For n_outputs == 0 we skip Q/attention/MoE/lm_head completely; for 0 < n_outputs < n_tokens
    // we store K/V/indexer K for all n_tokens, then crop x and cur to `ids` so Q/indexer/attention/MoE
    // only run on the n_outputs output tokens (also shrinking MTP's reserved compute buffer from ~2 GiB to ~200 MiB).
    const bool can_early_crop = mtp_kv_only_en && !cparams.embeddings && !cparams.training &&
            (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) &&
            (n_outputs == 0 || (n_outputs < n_tokens && ids != nullptr));
    bool store_kv_in_mqa = true;
    ggml_tensor * out_ids = nullptr;

    if (can_early_crop) {
        const auto * attn = inp->get_attn();
        auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
        build_attn_kv_only(inp->get_attn(), k, v, il);

        const auto * idx_cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
        auto * k_idx = build_lora_mm(l.indexer_attn_k, cur);
        k_idx = build_norm(k_idx, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
        k_idx = ggml_reshape_3d(ctx0, k_idx, hparams.indexer_head_size, 1, n_tokens);
        ggml_build_forward_expand(gf, idx_cache->cpy_k(ctx0, k_idx, attn->get_k_idxs(), il));

        if (n_outputs == 0) {
            return nullptr;
        }
        x   = ggml_get_rows(ctx0, x,   ids);
        cur = ggml_get_rows(ctx0, cur, ids);
        cropped_to_ids  = true;
        store_kv_in_mqa = false;
        out_ids         = ids;
    }

    if (use_compact_mask) {
        inp_causal = build_inp_causal_meta(inp->get_attn()->mctx, /*is_hybrid=*/true, /*only_outputs=*/cropped_to_ids);
    }

    const int64_t n_q_tokens = x->ne[1];
    static const bool moe_overlap_en = []() -> bool {
        const char * e = std::getenv("LLAMA_NEMOCHONK_MOE_OVERLAP");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    if (moe_overlap_en && moe_cache != nullptr && n_q_tokens <= 32 && l.ffn_pre_exp_norm != nullptr) {
        auto * routed = build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * residual = nullptr;
        auto * moe_out = build_moe_overlap(routed, il, [&]() -> ggml_tensor * {
            residual = ggml_add(ctx0, x, build_mqa(inp, cur, il, store_kv_in_mqa, out_ids));
            auto * ffn_in = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
            auto * shared = build_ffn(ffn_in,
                    l.ffn_up_shexp,   nullptr,
                    nullptr,          nullptr,
                    l.ffn_down_shexp, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            ggml_build_forward_expand(gf, shared);
            return shared;
        });
        cur = ggml_add(ctx0, residual, moe_out);
        return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
    }

    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il, store_kv_in_mqa, out_ids));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor * x,
        int il,
        bool store_kv,
        ggml_tensor * out_ids) {
    const auto & l = model.layers[il];
    const int64_t n_q = x->ne[1];

    // Layer-major / wide-sparse chunked MQA prefill: store K, V, and indexer K once for all n_tokens,
    // then run Q + lightning indexer + Flash Attention + Wo in bounded-VRAM chunks.
    // For prefill (n_q > 32), using a chunked sparse F16 mask (<= 256 MiB) unlocks the wide-sparse
    // ncols1=8, ncols2=8 MMA FA kernel (sharing K/V loads across 8 queries instead of 1 -> ~4x faster).
    if (use_sparse_fa_rows && store_kv && use_compact_mask && inp_causal != nullptr && n_q > 32) {
        auto * attn_inp = inp->get_attn();
        const auto * mctx_cur = attn_inp->mctx;
        const auto * idx_cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
        if (idx_cache->get_n_kv() > hparams.indexer_top_k) {
            auto * k_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
            auto * v_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
            build_attn_kv_only(attn_inp, k_cur, v_cur, il);

            auto * k_idx = build_lora_mm(l.indexer_attn_k, x);
            k_idx = build_norm(k_idx, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
            k_idx = ggml_reshape_3d(ctx0, k_idx, hparams.indexer_head_size, 1, n_tokens);
            ggml_build_forward_expand(gf, idx_cache->cpy_k(ctx0, k_idx, attn_inp->get_k_idxs(), il));

            ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
            ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);
            ggml_tensor * x_base  = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
            const int64_t n_kv    = k_cache->ne[2];
            const bool use_wide_sparse = n_kv <= 262144;
            int64_t mqa_chunk = 4096;
            if (use_wide_sparse) {
                const int64_t max_mask_bytes = 256LL * 1024 * 1024;
                const int64_t row_bytes = n_kv * (int64_t) ggml_type_size(GGML_TYPE_F16);
                mqa_chunk = row_bytes > 0 ? ((max_mask_bytes / row_bytes) & ~7LL) : 4096;
                mqa_chunk = std::clamp<int64_t>(mqa_chunk, 512, 4096);
            }

            std::vector<ggml_tensor *> chunks;
            chunks.reserve((size_t) ((n_q + mqa_chunk - 1) / mqa_chunk));
            for (int64_t t0 = 0; t0 < n_q; t0 += mqa_chunk) {
                const int64_t nt = std::min(mqa_chunk, n_q - t0);
                auto * x_c  = ggml_view_2d(ctx0, x_base, n_embd, nt, x_base->nb[1], (size_t) t0 * x_base->nb[1]);
                auto * qp_c = ggml_view_1d(ctx0, inp_causal->q_pos, nt, (size_t) t0 * inp_causal->q_pos->nb[0]);
                auto * qs_c = ggml_view_1d(ctx0, inp_causal->q_seq, nt, (size_t) t0 * inp_causal->q_seq->nb[0]);

                auto * q_c = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x_c), n_embd_head_k, n_head, nt);
                auto * top_k_c = build_indexer_top_k(inp, x_c, il, /*store_k=*/false, nullptr, qp_c, qs_c);
                GGML_ASSERT(top_k_c != nullptr);

                if (attn_inp->self_k_rot[il]) {
                    q_c = llama_mul_mat_hadamard(ctx0, q_c, attn_inp->self_k_rot[il]);
                }
                ggml_build_forward_expand(gf, q_c);

                ggml_tensor * tk_c = ggml_is_contiguous(top_k_c) ? top_k_c : ggml_cont(ctx0, top_k_c);
                const int64_t n_top = tk_c->ne[0];
                ggml_tensor * cur_c = nullptr;
                if (use_wide_sparse) {
                    ggml_tensor * mask_c = build_causal_topk_mask(tk_c, inp_causal->kv_pos, inp_causal->kv_seq, qp_c, qs_c);
                    cur_c = build_attn_mha(q_c, k_cache, v_cache, mask_c, nullptr, nullptr, nullptr, nullptr, nullptr,
                            n_top, 1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
                } else {
                    ggml_tensor * kv_rows_c  = ggml_reshape_2d(ctx0, tk_c, n_top, nt);
                    ggml_tensor * sel_mask_c = build_causal_sel_mask(tk_c, inp_causal->kv_pos, inp_causal->kv_seq, qp_c, qs_c);
                    cur_c = build_attn_mha(q_c, k_cache, v_cache, sel_mask_c, kv_rows_c, nullptr, nullptr, nullptr, nullptr,
                            0, 1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
                }
                if (attn_inp->self_v_rot[il]) {
                    cur_c = llama_mul_mat_hadamard(ctx0, cur_c, attn_inp->self_v_rot[il]);
                }
                ggml_tensor * out_c = build_lora_mm(l.wo, cur_c);
                ggml_build_forward_expand(gf, out_c);
                chunks.push_back(out_c);
            }
            while (chunks.size() > 1) {
                std::vector<ggml_tensor *> next;
                next.reserve((chunks.size() + 1) / 2);
                for (size_t i = 0; i < chunks.size(); i += 2) {
                    next.push_back(i + 1 < chunks.size() ? ggml_concat(ctx0, chunks[i], chunks[i + 1], 1) : chunks[i]);
                }
                chunks = std::move(next);
            }
            return chunks[0];
        }
    }

    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_q);
    auto * top_k = build_indexer_top_k(inp, x, il, store_kv, out_ids);

    if (use_sparse_fa_rows && top_k != nullptr) {
        auto * attn_inp = inp->get_attn();
        const auto * mctx_cur = attn_inp->mctx;

        if (attn_inp->self_k_rot[il]) {
            q = llama_mul_mat_hadamard(ctx0, q, attn_inp->self_k_rot[il]);
        }
        ggml_build_forward_expand(gf, q);
        if (store_kv) {
            auto * k_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
            auto * v_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
            build_attn_kv_only(attn_inp, k_cur, v_cur, il);
        }

        ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);

        ggml_tensor * tk = ggml_is_contiguous(top_k) ? top_k : ggml_cont(ctx0, top_k);
        const int64_t n_top = tk->ne[0];
        ggml_tensor * kv_rows = ggml_reshape_2d(ctx0, tk, n_top, n_q);

        ggml_tensor * sel_mask = nullptr;
        if (use_compact_mask && inp_causal != nullptr) {
            sel_mask = build_causal_sel_mask(tk, inp_causal);
        } else {
            ggml_tensor * dense_mask = attn_inp->self_attn_mask.raw;
            if (out_ids != nullptr && dense_mask->ne[1] != n_q) {
                dense_mask = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, dense_mask, dense_mask->ne[0], dense_mask->ne[1]), out_ids);
            }
            ggml_tensor * gathered = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, dense_mask, 1, dense_mask->ne[0], n_q), kv_rows);
            sel_mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, gathered, n_top, 1, 1, n_q), GGML_TYPE_F16);
        }

        ggml_tensor * cur = build_attn_mha(q, k_cache, v_cache, sel_mask, kv_rows, nullptr, nullptr, nullptr, nullptr,
                0, 1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
        cb(cur, "kqv_out", il);
        if (attn_inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, attn_inp->self_v_rot[il]);
        }
        return build_lora_mm(l.wo, cur);
    }

    if (!store_kv) {
        // K/V were already stored for all n_tokens in build_mtp; attend only for the n_q cropped output tokens
        auto * attn_inp = inp->get_attn();
        const auto * mctx_cur = attn_inp->mctx;
        if (attn_inp->self_k_rot[il]) {
            q = llama_mul_mat_hadamard(ctx0, q, attn_inp->self_k_rot[il]);
        }
        ggml_build_forward_expand(gf, q);
        ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);

        ggml_tensor * mask = attn_inp->self_attn_mask.raw;
        if (out_ids != nullptr && mask->ne[1] != n_q) {
            mask = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, mask, mask->ne[0], mask->ne[1]), out_ids);
            mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], n_q, 1, 1);
            if (cparams.flash_attn && mask->type != GGML_TYPE_F16) {
                mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
            }
        }
        if (top_k != nullptr) {
            mask = build_top_k_mask(mask, top_k, il);
        }
        ggml_tensor * cur = build_attn_mha(q, k_cache, v_cache, mask, nullptr, nullptr, nullptr, nullptr, nullptr,
                top_k ? top_k->ne[0] : 0, 1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
        cb(cur, "kqv_out", il);
        if (attn_inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, attn_inp->self_v_rot[il]);
        }
        return build_lora_mm(l.wo, cur);
    }

    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, nullptr, top_k);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * shared = nullptr;
    if (x->ne[1] > 8192) {
        constexpr int64_t ffn_chunk = 8192;
        ggml_tensor * x_base = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        std::vector<ggml_tensor *> chunks;
        chunks.reserve((size_t) ((x->ne[1] + ffn_chunk - 1) / ffn_chunk));
        for (int64_t t0 = 0; t0 < x->ne[1]; t0 += ffn_chunk) {
            const int64_t nt = std::min(ffn_chunk, x->ne[1] - t0);
            auto * x_c = ggml_view_2d(ctx0, x_base, x_base->ne[0], nt, x_base->nb[1], (size_t) t0 * x_base->nb[1]);
            auto * o_c = build_ffn(x_c,
                    l.ffn_up_shexp,   nullptr,
                    nullptr,          nullptr,
                    l.ffn_down_shexp, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            ggml_build_forward_expand(gf, o_c);
            chunks.push_back(o_c);
        }
        while (chunks.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((chunks.size() + 1) / 2);
            for (size_t i = 0; i < chunks.size(); i += 2) {
                next.push_back(i + 1 < chunks.size() ? ggml_concat(ctx0, chunks[i], chunks[i + 1], 1) : chunks[i]);
            }
            chunks = std::move(next);
        }
        shared = chunks[0];
    } else {
        shared = build_ffn(x,
                l.ffn_up_shexp,   nullptr,
                nullptr,          nullptr,
                l.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    }
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_moe_overlap(
        ggml_tensor * routed, int il, const std::function<ggml_tensor *()> & build_shared) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    ggml_tensor * shared = nullptr;
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits, nullptr, nullptr, nullptr, 1e-5f,
            [&]() { shared = build_shared(); });
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor * x,
        int il,
        bool store_k,
        ggml_tensor * out_ids,
        ggml_tensor * q_pos_override,
        ggml_tensor * q_seq_override) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    if (store_k) {
        auto * k = build_lora_mm(l.indexer_attn_k, x);
        k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
        k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
        ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));
    }

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t n_q_tokens = x->ne[1];
    const int64_t tokens = n_q_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    static const size_t chunk_bytes = []() -> size_t {
        const char * e = std::getenv("LLAMA_INDEXER_CHUNK_MIB");
        const int64_t mib = (e == nullptr || *e == '\0') ? 64 : std::max<int64_t>(0, std::atoll(e));
        return (size_t) mib * 1024 * 1024;
    }();
    const int64_t n_kv = keys->ne[2];
    const size_t  row_bytes = (size_t) n_kv * (size_t) streams * sizeof(float);
    const int64_t chunk_tokens = (chunk_bytes > 0 && row_bytes > 0 && (size_t) tokens * row_bytes > chunk_bytes)
        ? std::max<int64_t>(8, (int64_t) (chunk_bytes / row_bytes) & ~7LL)
        : tokens;

    const bool use_causal = use_compact_mask && inp_causal != nullptr && streams == 1;
    ggml_tensor * q_pos_t = q_pos_override != nullptr ? q_pos_override : (use_causal ? inp_causal->q_pos : nullptr);
    ggml_tensor * q_seq_t = q_seq_override != nullptr ? q_seq_override : (use_causal ? inp_causal->q_seq : nullptr);
    ggml_tensor * mask = nullptr;
    if (!use_causal) {
        mask = attn->self_attn_mask.raw;
        if (out_ids != nullptr && mask->ne[1] != tokens) {
            mask = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, mask, mask->ne[0], mask->ne[1]), out_ids);
            mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], tokens, 1, 1);
        }
    }

    if (chunk_tokens >= tokens) {
        ggml_tensor * scores = use_causal
            ? ggml_lightning_indexer_causal(ctx0, q, keys, weights,
                    inp_causal->kv_pos, inp_causal->kv_seq, q_pos_t, q_seq_t)
            : ggml_lightning_indexer(ctx0, q, keys, weights,
                    mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
        cb(scores, "indexer_score", il);
        auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
        cb(indices, "indexer_top_k", il);
        return indices;
    }

    std::vector<ggml_tensor *> chunks;
    chunks.reserve((size_t) ((tokens + chunk_tokens - 1) / chunk_tokens));
    for (int64_t t0 = 0; t0 < tokens; t0 += chunk_tokens) {
        const int64_t nt = std::min<int64_t>(chunk_tokens, tokens - t0);
        auto * q_c = ggml_view_4d(ctx0, q, dim, heads, nt, streams,
                q->nb[1], q->nb[2], q->nb[3], (size_t) t0 * q->nb[2]);
        auto * w_c = ggml_view_4d(ctx0, weights, heads, nt, 1, streams,
                weights->nb[1], weights->nb[2], weights->nb[3], (size_t) t0 * weights->nb[1]);
        ggml_tensor * scores_c = nullptr;
        if (use_causal) {
            auto * qp_c = ggml_view_1d(ctx0, q_pos_t, nt, (size_t) t0 * q_pos_t->nb[0]);
            auto * qs_c = ggml_view_1d(ctx0, q_seq_t, nt, (size_t) t0 * q_seq_t->nb[0]);
            scores_c = ggml_lightning_indexer_causal(ctx0, q_c, keys, w_c,
                    inp_causal->kv_pos, inp_causal->kv_seq, qp_c, qs_c);
        } else {
            auto * m_c = ggml_view_4d(ctx0, mask, mask->ne[0], nt, 1, mask->ne[3],
                    mask->nb[1], mask->nb[2], mask->nb[3], (size_t) t0 * mask->nb[1]);
            if (m_c->type != GGML_TYPE_F16) {
                m_c = ggml_cast(ctx0, m_c, GGML_TYPE_F16);
            }
            scores_c = ggml_lightning_indexer(ctx0, q_c, keys, w_c, m_c);
        }
        auto * idx_c = ggml_top_k(ctx0, scores_c, hparams.indexer_top_k);
        // expand each chunk immediately so gallocr frees scores_c before the next chunk
        ggml_build_forward_expand(gf, idx_c);
        chunks.push_back(idx_c);
    }
    while (chunks.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((chunks.size() + 1) / 2);
        for (size_t i = 0; i < chunks.size(); i += 2) {
            next.push_back(i + 1 < chunks.size() ? ggml_concat(ctx0, chunks[i], chunks[i + 1], 1) : chunks[i]);
        }
        chunks = std::move(next);
    }
    ggml_tensor * indices = chunks[0];
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // Layer-major split-QKV GDP prefill: run depthwise ssm_conv directly on Q, K, V without
    // concatenating Q+K+V or transposing the full sequence, and chunk to <= 4096 tokens so peak
    // GDP VRAM stays ~560 MiB on long prefills.
    const int64_t gdp_chunk_tok = 4096;
    const int64_t chunk_t = std::max<int64_t>(1, gdp_chunk_tok / s);
    if (t >= 32 &&
            (cparams.rs_replay ? (t > (int64_t) cparams.n_rs_seq + 1) : (cparams.n_rs_seq == 0))) {
        const int64_t n_conv = hparams.ssm_d_conv - 1;
        const auto * mctx_cur = inp->mctx;
        const auto kv_head = mctx_cur->get_head();

        ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
        ggml_tensor * conv_win = nullptr; // [n_conv, channels, s]
        int64_t n_hist = 0;
        if (cparams.rs_replay) {
            n_hist = n_conv + cparams.n_rs_seq + 1;
            ggml_tensor * hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], s);
            ggml_tensor * hist      = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, s);
            ggml_tensor * win_cols  = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
            conv_win = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_get_rows(ctx0, hist, win_cols))); // [n_conv, channels, s]
        } else {
            conv_win = ggml_reshape_3d(ctx0, build_rs(inp, conv_states_all, hparams.n_embd_r(), s), n_conv, channels, s);
        }

        // Split conv state and weights across Q, K, V so depthwise ssm_conv runs directly on each
        // projection without concatenating Q+K+V or transposing the full chunk buffer.
        const int64_t q_w = h * d;
        const int64_t k_w = h * d * r;
        const int64_t v_w = h * v * r;
        auto slice_win = [&](int64_t off, int64_t cw) {
            auto * vw = ggml_view_3d(ctx0, conv_win, n_conv, cw, s,
                    conv_win->nb[1], conv_win->nb[2], (size_t) off * conv_win->nb[1]);
            return ggml_is_contiguous(vw) ? vw : ggml_cont(ctx0, vw);
        };
        ggml_tensor * win_q = slice_win(0,         q_w);
        ggml_tensor * win_k = slice_win(q_w,       k_w);
        ggml_tensor * win_v = slice_win(q_w + k_w, v_w);

        const int64_t d_conv = hparams.ssm_d_conv;
        ggml_tensor * w_q = ggml_view_2d(ctx0, l.ssm_conv1d, d_conv, q_w, l.ssm_conv1d->nb[1], 0);
        ggml_tensor * w_k = ggml_view_2d(ctx0, l.ssm_conv1d, d_conv, k_w, l.ssm_conv1d->nb[1], (size_t) q_w * l.ssm_conv1d->nb[1]);
        ggml_tensor * w_v = ggml_view_2d(ctx0, l.ssm_conv1d, d_conv, v_w, l.ssm_conv1d->nb[1], (size_t) (q_w + k_w) * l.ssm_conv1d->nb[1]);

        ggml_tensor * states = mctx_cur->get_s_l(il);
        ggml_tensor * state  = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);

        ggml_tensor * pk = nullptr;
        ggml_tensor * pv = nullptr;
        ggml_tensor * pgb = nullptr;
        if (cparams.rs_replay) {
            const int64_t n_pend = (cparams.n_rs_seq + 1) * r;
            ggml_tensor * spk  = mctx_cur->get_spk_l(il);
            ggml_tensor * spv  = mctx_cur->get_spv_l(il);
            ggml_tensor * spgb = mctx_cur->get_spgb_l(il);
            auto gather = [&](ggml_tensor * rows, int64_t c0, int64_t c1, int64_t c2) {
                return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], s, nullptr, true), c0, c1, c2, s);
            };
            pk  = gather(spk,  d, h,     n_pend);
            pv  = gather(spv,  d, h,     n_pend);
            pgb = gather(spgb, 1, h, 2 * n_pend);
        }

        ggml_tensor * x_base = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        ggml_tensor * x_3d   = ggml_reshape_3d(ctx0, x_base, n_embd, t, s);

        std::vector<ggml_tensor *> out_chunks;
        out_chunks.reserve((size_t) ((t + chunk_t - 1) / chunk_t));

        for (int64_t t0 = 0; t0 < t; t0 += chunk_t) {
            const int64_t nt   = std::min(chunk_t, t - t0);
            const int64_t nt_s = nt * s;

            ggml_tensor * x_c = nullptr;
            if (t0 == 0 && nt == t) {
                x_c = x_base;
            } else {
                x_c = ggml_view_3d(ctx0, x_3d, n_embd, nt, s, x_3d->nb[1], x_3d->nb[2], (size_t) t0 * x_3d->nb[1]);
                x_c = (s == 1) ? ggml_reshape_2d(ctx0, x_c, n_embd, nt) : ggml_cont_2d(ctx0, x_c, n_embd, nt_s);
            }

            auto conv_part = [&](ggml_tensor * & win_p, ggml_tensor * proj_2d, ggml_tensor * w_p, int64_t cw) {
                auto * x_3  = ggml_reshape_3d(ctx0, proj_2d, cw, nt, s);
                auto * cat  = ggml_concat(ctx0, win_p, ggml_transpose(ctx0, x_3), 0); // [n_conv + nt, cw, s]
                auto * tail = ggml_view_3d(ctx0, cat, n_conv, cw, s, cat->nb[1], cat->nb[2], (size_t) nt * cat->nb[0]);
                win_p       = ggml_cont(ctx0, tail);
                auto * out  = ggml_silu(ctx0, ggml_ssm_conv(ctx0, cat, w_p));
                ggml_build_forward_expand(gf, win_p);
                ggml_build_forward_expand(gf, out);
                return out;
            };
            auto * mq = conv_part(win_q, build_lora_mm(l.wq, x_c), w_q, q_w);
            auto * mk = conv_part(win_k, build_lora_mm(l.wk, x_c), w_k, k_w);
            auto * mv = conv_part(win_v, build_lora_mm(l.wv, x_c), w_v, v_w);

            auto * q_c   = build_gdn_l2_norm(ctx0, ggml_reshape_4d(ctx0, mq, d, h, 1, nt_s), 1e-6f);
            auto * k_c   = build_gdn_l2_norm(ctx0, ggml_reshape_4d(ctx0, mk, d, h, r, nt_s), 1e-6f);
            auto * val_c = ggml_reshape_4d(ctx0, mv, v, h, r, nt_s);
            auto * beta_c = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x_c));
            auto * g_c    = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x_c), l.ssm_dt_b));
            g_c = ggml_mul(ctx0, g_c, l.ssm_a);
            if (hparams.ssm_decay_min < 0.0f) {
                g_c = ggml_clamp(ctx0, g_c, hparams.ssm_decay_min, 0.0f);
            }
            q_c   = ggml_pad_ext(ctx0, q_c, 0, 0, 0, 0, r - 1, 0, 0, 0);
            g_c   = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g_c, h, 1, nt_s), 0, r - 1, 0, 0);
            val_c = ggml_pad(ctx0, val_c, d - v, 0, 0, 0);

            auto * q4 = ggml_reshape_4d(ctx0, q_c,    d, h, nt * r, s);
            auto * k4 = ggml_reshape_4d(ctx0, k_c,    d, h, nt * r, s);
            auto * v4 = ggml_reshape_4d(ctx0, val_c,  d, h, nt * r, s);
            auto * g4 = ggml_reshape_4d(ctx0, g_c,    1, h, nt * r, s);
            auto * b4 = ggml_reshape_4d(ctx0, beta_c, 1, h, nt * r, s);

            ggml_tensor * gdn_out = nullptr;
            if (t0 == 0 && cparams.rs_replay) {
                ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q4, k4, v4, g4, b4, state, pk, pv, pgb, inp->rep_n, /*keep=*/false);
                gdn_out = ggml_view_4d(ctx0, result, d, h, nt * r, s,
                        ggml_row_size(result->type, d),
                        ggml_row_size(result->type, d * h),
                        ggml_row_size(result->type, d * h * nt * r), 0);
                state = ggml_cont(ctx0, ggml_view_4d(ctx0, result, d, d, h, s,
                        ggml_row_size(result->type, d),
                        ggml_row_size(result->type, d * d),
                        ggml_row_size(result->type, d * d * h),
                        ggml_row_size(result->type, d * h * nt * r * s)));
            } else {
                auto attn_c = build_delta_net(q4, k4, v4, g4, b4, state);
                gdn_out = attn_c.first;
                state   = ggml_cont(ctx0, attn_c.second);
            }

            auto * out_c = ggml_view_3d(ctx0, gdn_out, v, h, nt_s, gdn_out->nb[1], r * gdn_out->nb[2], (r - 1) * gdn_out->nb[2]);
            out_c = ggml_cont_2d(ctx0, out_c, v * h, nt_s);
            out_c = ggml_mul(ctx0, out_c, ggml_silu(ctx0, build_lora_mm(l.wg, x_c)));
            out_c = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out_c, v, h, nt_s), hparams.f_norm_rms_eps);
            out_c = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out_c, v * h, nt_s), l.ssm_norm);
            out_c = ggml_reshape_3d(ctx0, build_lora_mm(l.wo, out_c), n_embd, nt, s);

            ggml_build_forward_expand(gf, state);
            ggml_build_forward_expand(gf, out_c);
            out_chunks.push_back(out_c);
        }

        // Commit final conv window and recurrent state to cache
        conv_win = ggml_concat(ctx0, ggml_concat(ctx0, win_q, win_k, 1), win_v, 1); // [n_conv, channels, s]
        if (cparams.rs_replay) {
            ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_hist, conv_states_all->ne[1]);
            ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, n_conv, s,
                    hist_all->nb[1], hist_all->nb[2], kv_head * hist_all->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, conv_win), hist_dst));
        } else {
            ggml_tensor * cell   = ggml_view_2d(ctx0, conv_states_all, n_conv * channels, s,
                    conv_states_all->nb[1], kv_head * conv_states_all->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_win, cell));
        }
        ggml_tensor * state_dst = ggml_view_2d(ctx0, states, hparams.n_embd_s(), s,
                states->nb[1], kv_head * ggml_row_size(states->type, hparams.n_embd_s()));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, state, hparams.n_embd_s(), s), state_dst));

        while (out_chunks.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((out_chunks.size() + 1) / 2);
            for (size_t i = 0; i < out_chunks.size(); i += 2) {
                next.push_back(i + 1 < out_chunks.size() ? ggml_concat(ctx0, out_chunks[i], out_chunks[i + 1], 1) : out_chunks[i]);
            }
            out_chunks = std::move(next);
        }
        return ggml_reshape_2d(ctx0, out_chunks[0], n_embd, n_tokens);
    }

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
