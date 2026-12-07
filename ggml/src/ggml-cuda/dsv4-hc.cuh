#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
// fused MUL_MAT(w_up, lo) -> RESHAPE -> DSV4_HC_PRE (gated)
void ggml_cuda_op_dsv4_hc_up_pre(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, ggml_tensor * dst);
// fused SCALE -> UNARY(SILU) on 2D F32 tensors
void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx,
        const ggml_tensor * scale_node, ggml_tensor * dst);
// fused 1-row MUL_MAT(w, v) -> UNARY(SIGMOID) -> MUL(x, gate)
void ggml_cuda_op_dot_sigmoid_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * x, ggml_tensor * dst);
