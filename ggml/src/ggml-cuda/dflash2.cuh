#pragma once

#include "common-context.cuh"

// Fused DFlash2 dynamic grouped convolution (build_dflash2_conv in src/models/dflash2.cpp).
// Matches CONT(coeffs_side) -> ... -> MUL/ADD and runs a single bit-exact CUDA kernel.
int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
