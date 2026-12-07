#include "common.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

template <bool gated, int HC_STATIC>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float4 * __restrict__ x,
        const float *  __restrict__ weights,
              float4 * __restrict__ dst,
        int64_t n_embd_v,
        int64_t hc_dyn,
        int64_t n_tokens,
        int64_t sx1_v,
        int64_t sx2_v,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2_v,
        int64_t sd1_v,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd_v) {
        return;
    }

    const int64_t hc = HC_STATIC > 0 ? HC_STATIC : hc_dyn;
    const float4 * weights_v = reinterpret_cast<const float4 *>(weights);

    ggml_cuda_pdl_sync();

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float4 * x_tok = x + it * sx2_v + i0;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if constexpr (gated) {
            const float4 * w_tok = weights_v + it * sw2_v + i0;
#pragma unroll
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float4 xv = x_tok[ih * sx1_v];
                const float4 wv = w_tok[ih * sw1];
                acc.x += xv.x * (1.0f / (1.0f + expf(-wv.x)));
                acc.y += xv.y * (1.0f / (1.0f + expf(-wv.y)));
                acc.z += xv.z * (1.0f / (1.0f + expf(-wv.z)));
                acc.w += xv.w * (1.0f / (1.0f + expf(-wv.w)));
            }
        } else {
            const float * w_tok = weights + it * sw1;
#pragma unroll
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float4 xv = x_tok[ih * sx1_v];
                const float  wv = w_tok[ih * sw0];
                acc.x += xv.x * wv;
                acc.y += xv.y * wv;
                acc.z += xv.z * wv;
                acc.w += xv.w * wv;
            }
        }

        acc.x *= scale;
        acc.y *= scale;
        acc.z *= scale;
        acc.w *= scale;
        dst[it * sd1_v + i0] = acc;
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

template <bool has_comb, bool gated, int HC_STATIC>
static __global__ void dsv4_hc_post_f32_vec4(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float *  __restrict__ post,
        const float *  __restrict__ comb,
              float4 * __restrict__ dst,
        int64_t n_embd_v,
        int64_t hc_dyn,
        int64_t n_tokens,
        int64_t sx1_v,
        int64_t sr1_v,
        int64_t sr2_v,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_v,
        int64_t sd2_v,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd_v) {
        return;
    }

    const int64_t hc = HC_STATIC > 0 ? HC_STATIC : hc_dyn;

    ggml_cuda_pdl_sync();

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float4 xv = x[it * sx1_v + i0];
        const float4 * r_tok = residual + it * sr2_v + i0;
              float4 * d_tok = dst      + it * sd2_v + i0;
        const float *  p_tok = post     + it * sp1;

        if constexpr (has_comb) {
            static_assert(HC_STATIC == DSV4_HC, "comb vec4 requires static HC");
            float4 r[DSV4_HC];
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                r[isrc] = r_tok[isrc * sr1_v];
            }
            const float * c_tok = comb + it * sc2;
#pragma unroll
            for (int idst = 0; idst < DSV4_HC; ++idst) {
                float p = p_tok[idst * sp0];
                if constexpr (gated) {
                    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
                }
                float4 sum = make_float4(xv.x * p, xv.y * p, xv.z * p, xv.w * p);
#pragma unroll
                for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                    const float c = c_tok[idst * sc0 + isrc * sc1];
                    sum.x += r[isrc].x * c;
                    sum.y += r[isrc].y * c;
                    sum.z += r[isrc].z * c;
                    sum.w += r[isrc].w * c;
                }
                d_tok[idst * sd1_v] = sum;
            }
        } else {
#pragma unroll
            for (int64_t idst = 0; idst < hc; ++idst) {
                float p = p_tok[idst * sp0];
                if constexpr (gated) {
                    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
                }
                const float4 rv = r_tok[idst * sr1_v];
                d_tok[idst * sd1_v] = make_float4(
                    xv.x * p + rv.x,
                    xv.y * p + rv.y,
                    xv.z * p + rv.z,
                    xv.w * p + rv.w);
            }
        }
    }
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const bool aligned_vec4 =
        (n_embd % 4 == 0) &&
        (nbx0 == sizeof(float)) && (nbx1 % sizeof(float4) == 0) && (nbx2 % sizeof(float4) == 0) &&
        (nbd0 == sizeof(float)) && (nbd1 % sizeof(float4) == 0) &&
        (((uintptr_t) x->data   & 15) == 0) &&
        (((uintptr_t) dst->data & 15) == 0) &&
        (!gated || ((nbw0 == sizeof(float)) && (nbw1 % sizeof(float4) == 0) && (nbw2 % sizeof(float4) == 0) &&
                    (((uintptr_t) weights->data & 15) == 0)));

    if (aligned_vec4) {
        const int64_t n_embd_v = n_embd / 4;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd_v + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        const int64_t sw1_arg = gated ? (int64_t) (nbw1 / sizeof(float4)) : (int64_t) (nbw1 / sizeof(float));
        auto kernel = hc == DSV4_HC
            ? (gated ? dsv4_hc_pre_f32_vec4<true, DSV4_HC> : dsv4_hc_pre_f32_vec4<false, DSV4_HC>)
            : (gated ? dsv4_hc_pre_f32_vec4<true, 0>       : dsv4_hc_pre_f32_vec4<false, 0>);
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float4 *) x->data, (const float *) weights->data, (float4 *) dst->data,
                n_embd_v, hc, n_tokens,
                nbx1 / sizeof(float4), nbx2 / sizeof(float4),
                nbw0 / sizeof(float), sw1_arg, nbw2 / sizeof(float4),
                nbd1 / sizeof(float4),
                scale);
        return;
    }

    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre<true, T> : dsv4_hc_pre<false, T>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const bool aligned_vec4 =
        (n_embd % 4 == 0) &&
        (nbx0 == sizeof(float)) && (nbx1 % sizeof(float4) == 0) &&
        (nbr0 == sizeof(float)) && (nbr1 % sizeof(float4) == 0) && (nbr2 % sizeof(float4) == 0) &&
        (nbd0 == sizeof(float)) && (nbd1 % sizeof(float4) == 0) && (nbd2 % sizeof(float4) == 0) &&
        (((uintptr_t) x->data        & 15) == 0) &&
        (((uintptr_t) residual->data & 15) == 0) &&
        (((uintptr_t) dst->data      & 15) == 0) &&
        (comb == nullptr || hc == DSV4_HC);

    if (aligned_vec4) {
        const int64_t n_embd_v = n_embd / 4;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd_v + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        auto kernel = comb
            ? (gated ? dsv4_hc_post_f32_vec4<true,  true,  DSV4_HC> : dsv4_hc_post_f32_vec4<true,  false, DSV4_HC>)
            : (hc == DSV4_HC
                ? (gated ? dsv4_hc_post_f32_vec4<false, true,  DSV4_HC> : dsv4_hc_post_f32_vec4<false, false, DSV4_HC>)
                : (gated ? dsv4_hc_post_f32_vec4<false, true,  0>       : dsv4_hc_post_f32_vec4<false, false, 0>));
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float4 *) x->data, (const float4 *) residual->data,
                (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float4 *) dst->data,
                n_embd_v, hc, n_tokens,
                nbx1 / sizeof(float4),
                nbr1 / sizeof(float4), nbr2 / sizeof(float4),
                nbp0 / sizeof(float),  nbp1 / sizeof(float),
                nbc0 / sizeof(float),  nbc1 / sizeof(float), nbc2 / sizeof(float),
                nbd1 / sizeof(float4), nbd2 / sizeof(float4),
                gate_in, gate_out);
        return;
    }

    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static __device__ __forceinline__ float dsv4_to_f32(T v);
template <> __device__ __forceinline__ float dsv4_to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float dsv4_to_f32<half>(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float dsv4_to_f32<nv_bfloat16>(nv_bfloat16 v) { return __bfloat162float(v); }

static constexpr int DSV4_HC_UP_PRE_MAX_LR = 1024;
static constexpr int DSV4_HC_UP_PRE_WARPS  = 4;

template <typename W_T>
static __global__ void dsv4_hc_up_pre_typed(
        const W_T * __restrict__ w_up,
        const float * __restrict__ lo,
        const float * __restrict__ x,
        float * __restrict__ dst,
        int64_t n_embd,
        int64_t hc_lr,
        int64_t sx1,
        int64_t sx2,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();

    __shared__ float s_lo[DSV4_HC_UP_PRE_MAX_LR];

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int64_t it = blockIdx.y;
    const int64_t i0 = (int64_t) blockIdx.x * DSV4_HC_UP_PRE_WARPS + warp;

    ggml_cuda_pdl_sync();

    const float * lo_tok = lo + it * hc_lr;
    for (int k = tid; k < hc_lr; k += blockDim.x) {
        s_lo[k] = lo_tok[k];
    }
    __syncthreads();

    if (i0 >= n_embd) {
        return;
    }

    float acc[DSV4_HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = lane; k < hc_lr; k += WARP_SIZE) {
        const float lv = s_lo[k];
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            const int64_t row = i0 + ih * n_embd;
            acc[ih] += dsv4_to_f32<W_T>(w_up[row * hc_lr + k]) * lv;
        }
    }

#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        acc[ih] = warp_reduce_sum<WARP_SIZE, true>(acc[ih]);
    }

    if (lane == 0) {
        const float * x_tok = x + it * sx2 + i0;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            const float xv  = x_tok[ih * sx1];
            const float sig = 1.0f / (1.0f + expf(-acc[ih]));
            sum += xv * sig;
        }
        dst[it * sd1 + i0] = scale * sum;
    }
}

static __global__ void dsv4_hc_up_pre_q8_0(
        const block_q8_0 * __restrict__ w_up,
        const float * __restrict__ lo,
        const float * __restrict__ x,
        float * __restrict__ dst,
        int64_t n_embd,
        int64_t hc_lr,
        int64_t sx1,
        int64_t sx2,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();

    __shared__ float s_lo[DSV4_HC_UP_PRE_MAX_LR];

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int64_t it = blockIdx.y;
    const int64_t i0 = (int64_t) blockIdx.x * DSV4_HC_UP_PRE_WARPS + warp;

    ggml_cuda_pdl_sync();

    const float * lo_tok = lo + it * hc_lr;
    for (int k = tid; k < hc_lr; k += blockDim.x) {
        s_lo[k] = lo_tok[k];
    }
    __syncthreads();

    if (i0 >= n_embd) {
        return;
    }

    const int64_t nb_row = hc_lr / QK8_0;
    float acc[DSV4_HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = lane; k < hc_lr; k += WARP_SIZE) {
        const int ib = k / QK8_0;
        const int iq = k % QK8_0;
        const float lv = s_lo[k];
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            const int64_t row = i0 + ih * n_embd;
            const block_q8_0 & blk = w_up[row * nb_row + ib];
            acc[ih] += (__half2float(blk.d) * float(blk.qs[iq])) * lv;
        }
    }

#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        acc[ih] = warp_reduce_sum<WARP_SIZE, true>(acc[ih]);
    }

    if (lane == 0) {
        const float * x_tok = x + it * sx2 + i0;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            const float xv  = x_tok[ih * sx1];
            const float sig = 1.0f / (1.0f + expf(-acc[ih]));
            sum += xv * sig;
        }
        dst[it * sd1 + i0] = scale * sum;
    }
}

void ggml_cuda_op_dsv4_hc_up_pre(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, ggml_tensor * dst) {
    const ggml_tensor * w_up = mm->src[0];
    const ggml_tensor * lo   = mm->src[1];
    const ggml_tensor * x    = dst->src[0];

    const int64_t n_embd   = x->ne[0];
    const int64_t hc_lr    = lo->ne[0];
    const int64_t n_tokens = x->ne[2];
    const float   scale    = ggml_get_op_params_f32(dst, 0);

    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sx2 = x->nb[2] / sizeof(float);
    const int64_t sd1 = dst->nb[1] / sizeof(float);

    const dim3 block_dims(DSV4_HC_UP_PRE_WARPS * WARP_SIZE, 1, 1);
    const dim3 grid_dims((n_embd + DSV4_HC_UP_PRE_WARPS - 1) / DSV4_HC_UP_PRE_WARPS, (unsigned int) n_tokens, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    switch (w_up->type) {
        case GGML_TYPE_F32:
            ggml_cuda_kernel_launch(dsv4_hc_up_pre_typed<float>, launch_params,
                    (const float *) w_up->data, (const float *) lo->data, (const float *) x->data, (float *) dst->data,
                    n_embd, hc_lr, sx1, sx2, sd1, scale);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_kernel_launch(dsv4_hc_up_pre_typed<half>, launch_params,
                    (const half *) w_up->data, (const float *) lo->data, (const float *) x->data, (float *) dst->data,
                    n_embd, hc_lr, sx1, sx2, sd1, scale);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_kernel_launch(dsv4_hc_up_pre_typed<nv_bfloat16>, launch_params,
                    (const nv_bfloat16 *) w_up->data, (const float *) lo->data, (const float *) x->data, (float *) dst->data,
                    n_embd, hc_lr, sx1, sx2, sd1, scale);
            break;
        case GGML_TYPE_Q8_0:
            ggml_cuda_kernel_launch(dsv4_hc_up_pre_q8_0, launch_params,
                    (const block_q8_0 *) w_up->data, (const float *) lo->data, (const float *) x->data, (float *) dst->data,
                    n_embd, hc_lr, sx1, sx2, sd1, scale);
            break;
        default:
            GGML_ABORT("unsupported w_up type in ggml_cuda_op_dsv4_hc_up_pre");
    }
}

static __global__ void scale_silu_f32_2d(
        const float * __restrict__ src,
        float * __restrict__ dst,
        int64_t ne0,
        int64_t ne1,
        int64_t s1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = ne0 * ne1;
    if (idx >= total) {
        return;
    }
    ggml_cuda_pdl_sync();

    const int64_t i0 = idx % ne0;
    const int64_t i1 = idx / ne0;
    const float v = src[i1 * s1 + i0] * scale;
    dst[idx] = v / (1.0f + expf(-v));
}

void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx,
        const ggml_tensor * scale_node, ggml_tensor * dst) {
    const ggml_tensor * src = scale_node->src[0];
    const float scale = ggml_get_op_params_f32(scale_node, 0);
    const int64_t ne0 = src->ne[0];
    const int64_t ne1 = src->ne[1];
    const int64_t s1  = src->nb[1] / sizeof(float);
    const int64_t total = ne0 * ne1;

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((total + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
    ggml_cuda_kernel_launch(scale_silu_f32_2d, launch_params,
            (const float *) src->data, (float *) dst->data, ne0, ne1, s1, scale);
}

template <typename W_T>
static __global__ void dot_sigmoid_mul_typed(
        const W_T * __restrict__ w,
        const float * __restrict__ v,
        const float * __restrict__ x,
        float * __restrict__ dst,
        int64_t n_embd,
        int64_t n_out,
        int64_t sx1,
        int64_t sd1) {
    ggml_cuda_pdl_lc();

    constexpr int BLOCK_SIZE = 256;
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_reduce[NWARPS];
    __shared__ float s_gate;

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int64_t it = blockIdx.x;

    ggml_cuda_pdl_sync();

    const float * v_tok = v + it * n_embd;
    float sum = 0.0f;
    for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
        sum += dsv4_to_f32<W_T>(w[i]) * v_tok[i];
    }
    sum = warp_reduce_sum<WARP_SIZE, true>(sum);
    if (lane == 0) {
        s_reduce[warp] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int iw = 0; iw < NWARPS; ++iw) {
            total += s_reduce[iw];
        }
        s_gate = 1.0f / (1.0f + expf(-total));
    }
    __syncthreads();

    const float g = s_gate;
    const float * x_tok = x + it * sx1;
    float * dst_tok = dst + it * sd1;
    for (int64_t i = tid; i < n_out; i += BLOCK_SIZE) {
        dst_tok[i] = x_tok[i] * g;
    }
}

static __global__ void dot_sigmoid_mul_q8_0(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ v,
        const float * __restrict__ x,
        float * __restrict__ dst,
        int64_t n_embd,
        int64_t n_out,
        int64_t sx1,
        int64_t sd1) {
    ggml_cuda_pdl_lc();

    constexpr int BLOCK_SIZE = 256;
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_reduce[NWARPS];
    __shared__ float s_gate;

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int64_t it = blockIdx.x;

    ggml_cuda_pdl_sync();

    const float * v_tok = v + it * n_embd;
    float sum = 0.0f;
    for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
        const block_q8_0 & blk = w[i / QK8_0];
        sum += (__half2float(blk.d) * float(blk.qs[i % QK8_0])) * v_tok[i];
    }
    sum = warp_reduce_sum<WARP_SIZE, true>(sum);
    if (lane == 0) {
        s_reduce[warp] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int iw = 0; iw < NWARPS; ++iw) {
            total += s_reduce[iw];
        }
        s_gate = 1.0f / (1.0f + expf(-total));
    }
    __syncthreads();

    const float g = s_gate;
    const float * x_tok = x + it * sx1;
    float * dst_tok = dst + it * sd1;
    for (int64_t i = tid; i < n_out; i += BLOCK_SIZE) {
        dst_tok[i] = x_tok[i] * g;
    }
}

void ggml_cuda_op_dot_sigmoid_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * x, ggml_tensor * dst) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * v = mm->src[1];
    const int64_t n_embd   = w->ne[0];
    const int64_t n_out    = x->ne[0];
    const int64_t n_tokens = v->ne[1];
    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1] / sizeof(float);

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned int) n_tokens, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    switch (w->type) {
        case GGML_TYPE_F32:
            ggml_cuda_kernel_launch(dot_sigmoid_mul_typed<float>, launch_params,
                    (const float *) w->data, (const float *) v->data, (const float *) x->data, (float *) dst->data,
                    n_embd, n_out, sx1, sd1);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_kernel_launch(dot_sigmoid_mul_typed<half>, launch_params,
                    (const half *) w->data, (const float *) v->data, (const float *) x->data, (float *) dst->data,
                    n_embd, n_out, sx1, sd1);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_kernel_launch(dot_sigmoid_mul_typed<nv_bfloat16>, launch_params,
                    (const nv_bfloat16 *) w->data, (const float *) v->data, (const float *) x->data, (float *) dst->data,
                    n_embd, n_out, sx1, sd1);
            break;
        case GGML_TYPE_Q8_0:
            ggml_cuda_kernel_launch(dot_sigmoid_mul_q8_0, launch_params,
                    (const block_q8_0 *) w->data, (const float *) v->data, (const float *) x->data, (float *) dst->data,
                    n_embd, n_out, sx1, sd1);
            break;
        default:
            GGML_ABORT("unsupported weight type in ggml_cuda_op_dot_sigmoid_mul");
    }
}
