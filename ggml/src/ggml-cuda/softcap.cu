#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

template <bool pos_scales>
static __device__ __forceinline__ float softcap_relu_sqr_eval(float v, float scale1, float scale2) {
    if constexpr (pos_scales) {
        if (v <= 0.0f) {
            return 0.0f;
        }
        const float y = tanhf(scale1 * v) * scale2;
        return y * y;
    } else {
        const float y = fmaxf(tanhf(scale1 * v) * scale2, 0.0f);
        return y * y;
    }
}

template <bool pos_scales>
static __global__ void softcap_relu_sqr_f32(const float * __restrict__ x, float * __restrict__ dst,
        const float scale1, const float scale2, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst[i] = softcap_relu_sqr_eval<pos_scales>(x[i], scale1, scale2);
}

template <bool pos_scales>
static __global__ void softcap_relu_sqr_f32_vec4(const float4 * __restrict__ x, float4 * __restrict__ dst,
        const float scale1, const float scale2, const int64_t k4) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 v = x[i];
    float4 o;
    o.x = softcap_relu_sqr_eval<pos_scales>(v.x, scale1, scale2);
    o.y = softcap_relu_sqr_eval<pos_scales>(v.y, scale1, scale2);
    o.z = softcap_relu_sqr_eval<pos_scales>(v.z, scale1, scale2);
    o.w = softcap_relu_sqr_eval<pos_scales>(v.w, scale1, scale2);
    dst[i] = o;
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE + GGML_UNARY_OP_RELU + GGML_OP_SQR
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src_scale1, ggml_tensor * src_scale2) {
    const ggml_tensor * src0 = src_scale1->src[0];
    const float * src0_d = (const float *) src0->data;
    float       * dst_d  = (float *)       dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale1;
    float scale2;
    memcpy(&scale1, (const float *) src_scale1->op_params + 0, sizeof(float));
    memcpy(&scale2, (const float *) src_scale2->op_params + 0, sizeof(float));

    const int64_t k = ggml_nelements(src0);
    const bool pos  = scale1 > 0.0f && scale2 > 0.0f;
    const bool vec4 = (k % 4 == 0) && ((((uintptr_t) src0_d | (uintptr_t) dst_d) & 15) == 0);

    if (vec4) {
        const int64_t k4 = k / 4;
        const int64_t num_blocks = (k4 + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params lp((unsigned int) num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        if (pos) {
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32_vec4<true>, lp, (const float4 *) src0_d, (float4 *) dst_d, scale1, scale2, k4);
        } else {
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32_vec4<false>, lp, (const float4 *) src0_d, (float4 *) dst_d, scale1, scale2, k4);
        }
    } else {
        const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params lp((unsigned int) num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        if (pos) {
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32<true>, lp, src0_d, dst_d, scale1, scale2, k);
        } else {
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32<false>, lp, src0_d, dst_d, scale1, scale2, k);
        }
    }
}
