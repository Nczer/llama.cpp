#include "common-context.cuh"
#include "common-launch.cuh"
#include "dflash2.cuh"
#include "fusion.cuh"

#include <algorithm>
#include <cstdint>

static constexpr int GGML_CUDA_DFLASH2_CONV_MAX_K = 8;

// Bit-exact fused kernel for build_dflash2_conv (src/models/dflash2.cpp):
//   hidden:  [H, n_tokens] contiguous F32 (reshaped as [H, block_size, n_blocks])
//   dynamic: [n_groups, K, 2, n_tokens] contiguous F32 (coeffs_side views side s at offset s*K*n_groups*4)
//   base:    [H, K] contiguous F32 (base_side already offset by side * base->nb[2])
//   dst:     [H, n_tokens] contiguous F32
//
// Uses __fadd_rn / __fmul_rn so the result is bitwise identical to the unfused graph.
static __global__ void dflash2_conv_f32(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float * __restrict__ dst,
        const int64_t H,
        const int64_t n_groups,
        const int64_t group_size,
        const int64_t K,
        const int64_t n_taps,
        const int64_t block_size,
        const int64_t n_tokens,
        const int64_t side_offs_elems,
        const int64_t dyn_tok_stride_elems) {
    ggml_cuda_pdl_lc();

    const int64_t total = H * n_tokens;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t col = idx / H;
    const int64_t h   = idx - col * H;
    const int64_t pos = col % block_size;
    const int64_t g   = h / group_size;

    const float * dyn_col = dynamic + col * dyn_tok_stride_elems + side_offs_elems;

    float sum = 0.0f;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        const float c    = dyn_col[tap * n_groups + g];
        const float b    = base_side[tap * H + h];
        const float w    = __fadd_rn(c, b);
        const float x    = (pos >= tap) ? hidden[(col - tap) * H + h] : 0.0f;
        const float term = __fmul_rn(x, w);
        sum = (tap == 0) ? term : __fadd_rn(sum, term);
    }

    dst[idx] = sum;
}

static void ggml_cuda_op_dflash2_conv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * dynamic,
        const ggml_tensor * base_view,
        ggml_tensor * dst,
        const int64_t H,
        const int64_t n_groups,
        const int64_t group_size,
        const int64_t K,
        const int64_t n_taps,
        const int64_t block_size,
        const int64_t n_tokens,
        const int64_t side_offs_elems,
        const int64_t dyn_tok_stride_elems) {
    const int64_t total = H * n_tokens;
    constexpr int threads = 256;
    const int blocks = (int) ((total + threads - 1) / threads);

    const float * hidden_d  = (const float *) hidden->data;
    const float * dynamic_d = (const float *) dynamic->data;
    const float * base_d    = (const float *) base_view->data;
    float *       dst_d     = (float *) dst->data;

    const ggml_cuda_kernel_launch_params params(dim3(blocks, 1, 1), dim3(threads, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(
        dflash2_conv_f32, params,
        hidden_d, dynamic_d, base_d, dst_d,
        H, n_groups, group_size, K, n_taps, block_size, n_tokens,
        side_offs_elems, dyn_tok_stride_elems);
}

int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // Subgraph starts at:
    //   i + 0: CONT(coeffs_side)           [G, K, T]
    //   i + 1: RESHAPE                     [1, G, K, T]
    //   i + 2: REPEAT                      [gs, G, K, T]
    //   i + 3: VIEW(base)                  [H*K]
    //   i + 4: RESHAPE                     [gs, G, K, 1]
    //   i + 5: ADD(weight_all)             [gs, G, K, T]
    //   i + 6: VIEW(weight_all, tap=0)     [gs, G, 1, T]
    //   i + 7: CONT                        [gs, G, 1, T]
    //   i + 8: RESHAPE                     [H, T]
    //   i + 9: MUL(values0, wt0)           [H, T]  (values0 = RESHAPE(blocks) where blocks = RESHAPE(hidden))
    // For each tap = 1 .. n_taps - 1 (8 nodes per tap):
    //   k + 0: VIEW(blocks, B_sz - tap)    [H, block_size - tap, n_blocks]
    //   k + 1: PAD(lp1 = tap)              [H, block_size, n_blocks]
    //   k + 2: RESHAPE                     [H, T]
    //   k + 3: VIEW(weight_all, tap)       [gs, G, 1, T]
    //   k + 4: CONT                        [gs, G, 1, T]
    //   k + 5: RESHAPE                     [H, T]
    //   k + 6: MUL(val_t, wt_t)            [H, T]
    //   k + 7: ADD(acc)                    [H, T]
    if (i + 10 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * c0 = cgraph->nodes[i + 0];
    if (c0->op != GGML_OP_CONT || c0->type != GGML_TYPE_F32 || c0->ne[3] != 1) {
        return 0;
    }

    const ggml_tensor * coeffs_side = c0->src[0];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW || coeffs_side->type != GGML_TYPE_F32 ||
        !coeffs_side->src[0] || coeffs_side->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * coeffs  = coeffs_side->src[0];
    const ggml_tensor * dynamic = coeffs->src[0];
    if (!dynamic || dynamic->type != GGML_TYPE_F32 || !ggml_is_contiguous(dynamic)) {
        return 0;
    }

    const int64_t n_groups = c0->ne[0];
    const int64_t K        = c0->ne[1];
    const int64_t n_tokens = c0->ne[2];
    if (K < 1 || K > GGML_CUDA_DFLASH2_CONV_MAX_K || n_groups < 1 || n_tokens < 1) {
        return 0;
    }

    // coeffs must be [n_groups, K, 2, n_tokens] contiguous over dynamic
    if (coeffs->ne[0] != n_groups || coeffs->ne[1] != K || coeffs->ne[2] != 2 || coeffs->ne[3] != n_tokens ||
        coeffs_side->nb[0] != sizeof(float) || coeffs_side->nb[1] != coeffs->nb[1] ||
        coeffs_side->nb[2] != coeffs->nb[3]) {
        return 0;
    }
    const size_t base_offs = coeffs->view_offs;
    if (coeffs_side->view_offs != base_offs && coeffs_side->view_offs != base_offs + coeffs->nb[2]) {
        return 0;
    }
    const int64_t side_offs_elems      = (int64_t) ((coeffs_side->view_offs - base_offs) / sizeof(float));
    const int64_t dyn_tok_stride_elems = (int64_t) (coeffs->nb[3] / sizeof(float));

    const ggml_tensor * r1         = cgraph->nodes[i + 1];
    const ggml_tensor * rep2       = cgraph->nodes[i + 2];
    const ggml_tensor * base_view  = cgraph->nodes[i + 3];
    const ggml_tensor * base_side  = cgraph->nodes[i + 4];
    const ggml_tensor * weight_all = cgraph->nodes[i + 5];
    const ggml_tensor * wt0_v      = cgraph->nodes[i + 6];
    const ggml_tensor * wt0_c      = cgraph->nodes[i + 7];
    const ggml_tensor * wt0        = cgraph->nodes[i + 8];
    const ggml_tensor * term0      = cgraph->nodes[i + 9];

    if (r1->op != GGML_OP_RESHAPE || r1->src[0] != c0 ||
        rep2->op != GGML_OP_REPEAT || rep2->src[0] != r1 ||
        base_view->op != GGML_OP_VIEW || !base_view->view_src || base_view->type != GGML_TYPE_F32 ||
        base_side->op != GGML_OP_RESHAPE || base_side->src[0] != base_view ||
        weight_all->op != GGML_OP_ADD || weight_all->src[0] != rep2 || weight_all->src[1] != base_side ||
        wt0_v->op != GGML_OP_VIEW || wt0_v->view_src != weight_all || wt0_v->view_offs != 0 ||
        wt0_c->op != GGML_OP_CONT || wt0_c->src[0] != wt0_v ||
        wt0->op != GGML_OP_RESHAPE || wt0->src[0] != wt0_c ||
        term0->op != GGML_OP_MUL || term0->src[1] != wt0) {
        return 0;
    }

    const ggml_tensor * val0 = term0->src[0];
    if (!val0 || val0->op != GGML_OP_RESHAPE || !val0->src[0] ||
        val0->src[0]->op != GGML_OP_RESHAPE || !val0->src[0]->src[0]) {
        return 0;
    }
    const ggml_tensor * blocks = val0->src[0];
    const ggml_tensor * hidden = blocks->src[0];
    const ggml_tensor * base   = base_view->view_src;

    const int64_t group_size = rep2->ne[0];
    const int64_t H          = group_size * n_groups;
    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks   = blocks->ne[2];

    if (group_size < 1 || block_size < 1 || n_blocks < 1 || block_size * n_blocks != n_tokens ||
        blocks->ne[0] != H || blocks->ne[3] != 1 ||
        r1->ne[0] != 1 || r1->ne[1] != n_groups || r1->ne[2] != K || r1->ne[3] != n_tokens ||
        rep2->ne[1] != n_groups || rep2->ne[2] != K || rep2->ne[3] != n_tokens ||
        base_side->ne[0] != group_size || base_side->ne[1] != n_groups || base_side->ne[2] != K || base_side->ne[3] != 1 ||
        !ggml_is_contiguous(base_view) || base_view->ne[0] != H * K ||
        hidden->type != GGML_TYPE_F32 || !ggml_is_contiguous(hidden) ||
        hidden->ne[0] != H || hidden->ne[1] != n_tokens ||
        wt0_v->ne[0] != group_size || wt0_v->ne[1] != n_groups || wt0_v->ne[2] != 1 || wt0_v->ne[3] != n_tokens ||
        wt0->ne[0] != H || wt0->ne[1] != n_tokens ||
        val0->ne[0] != H || val0->ne[1] != n_tokens ||
        term0->type != GGML_TYPE_F32 || !ggml_is_contiguous(term0)) {
        return 0;
    }

    const int64_t n_taps  = std::min(K, block_size);
    const int     n_nodes = 10 + (int) (n_taps - 1) * 8;
    if (i + n_nodes > cgraph->n_nodes) {
        return 0;
    }

    constexpr int MAX_NODES = 10 + (GGML_CUDA_DFLASH2_CONV_MAX_K - 1) * 8;
    ggml_op ops[MAX_NODES];
    ops[0] = GGML_OP_CONT;
    ops[1] = GGML_OP_RESHAPE;
    ops[2] = GGML_OP_REPEAT;
    ops[3] = GGML_OP_VIEW;
    ops[4] = GGML_OP_RESHAPE;
    ops[5] = GGML_OP_ADD;
    ops[6] = GGML_OP_VIEW;
    ops[7] = GGML_OP_CONT;
    ops[8] = GGML_OP_RESHAPE;
    ops[9] = GGML_OP_MUL;

    ggml_tensor * dst = cgraph->nodes[i + 9];
    for (int64_t tap = 1; tap < n_taps; ++tap) {
        const int base_idx = 10 + (int) (tap - 1) * 8;
        const int k        = i + base_idx;

        const ggml_tensor * prev_v = cgraph->nodes[k + 0];
        const ggml_tensor * pad_t  = cgraph->nodes[k + 1];
        const ggml_tensor * val_t  = cgraph->nodes[k + 2];
        const ggml_tensor * wt_v   = cgraph->nodes[k + 3];
        const ggml_tensor * wt_c   = cgraph->nodes[k + 4];
        const ggml_tensor * wt     = cgraph->nodes[k + 5];
        const ggml_tensor * mul_t  = cgraph->nodes[k + 6];
        ggml_tensor *       add_t  = cgraph->nodes[k + 7];

        if (prev_v->op != GGML_OP_VIEW || prev_v->src[0] != blocks || prev_v->view_offs != blocks->view_offs ||
            prev_v->ne[0] != H || prev_v->ne[1] != block_size - tap || prev_v->ne[2] != n_blocks ||
            prev_v->nb[1] != blocks->nb[1] || prev_v->nb[2] != blocks->nb[2] ||
            pad_t->op != GGML_OP_PAD || pad_t->src[0] != prev_v ||
            val_t->op != GGML_OP_RESHAPE || val_t->src[0] != pad_t || val_t->ne[0] != H || val_t->ne[1] != n_tokens ||
            wt_v->op != GGML_OP_VIEW || wt_v->view_src != weight_all ||
            wt_v->view_offs != (size_t) tap * weight_all->nb[2] ||
            wt_v->ne[0] != group_size || wt_v->ne[1] != n_groups || wt_v->ne[2] != 1 || wt_v->ne[3] != n_tokens ||
            wt_c->op != GGML_OP_CONT || wt_c->src[0] != wt_v ||
            wt->op != GGML_OP_RESHAPE || wt->src[0] != wt_c || wt->ne[0] != H || wt->ne[1] != n_tokens ||
            mul_t->op != GGML_OP_MUL || mul_t->src[0] != val_t || mul_t->src[1] != wt ||
            add_t->op != GGML_OP_ADD || add_t->src[0] != dst || add_t->src[1] != mul_t ||
            add_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_t)) {
            return 0;
        }

        // PAD params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular — only lp1 == tap must be non-zero
        for (int p = 0; p < 9; ++p) {
            const int32_t v = ggml_get_op_params_i32(pad_t, p);
            if (p == 2 ? v != (int32_t) tap : v != 0) {
                return 0;
            }
        }

        ops[base_idx + 0] = GGML_OP_VIEW;
        ops[base_idx + 1] = GGML_OP_PAD;
        ops[base_idx + 2] = GGML_OP_RESHAPE;
        ops[base_idx + 3] = GGML_OP_VIEW;
        ops[base_idx + 4] = GGML_OP_CONT;
        ops[base_idx + 5] = GGML_OP_RESHAPE;
        ops[base_idx + 6] = GGML_OP_MUL;
        ops[base_idx + 7] = GGML_OP_ADD;

        dst = add_t;
    }

    const int out = i + n_nodes - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops, &out, 1)) {
        return 0;
    }
    // The fused kernel never writes any intermediate tensor; only dst is written, so it suffices
    // that dst does not overlap any of the three input tensors.
    if (ggml_cuda_tensors_overlap(hidden, dst) ||
        ggml_cuda_tensors_overlap(dynamic, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dflash2_conv(
        *cuda_ctx, hidden, dynamic, base_view, dst,
        H, n_groups, group_size, K, n_taps, block_size, n_tokens,
        side_offs_elems, dyn_tok_stride_elems);

    return n_nodes - 1;
}
