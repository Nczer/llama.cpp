#pragma once

#include "common.cuh"

// 2-bit Tensor-Core LM-head screening + exact Q8_0 DP4A rescore for large Q8_0 vocab heads
// (ne00 in {2048, 2560, 3072, 3584, 4096}, ne01 >= 65536, ncols in [1..16]).
//
// Automatically accelerates:
//   1. Fused DFlash2 / top-k LM heads: MUL_MAT(Q8_0) [-> SCALE] -> TOP_K(<=64) + GET_ROWS
//   2. Backend-sampled target LM heads: MUL_MAT(Q8_0) -> PAD -> VIEW_1D -> TOP_K(<=64) / ARGMAX
// Falls back to exact full Q8_0 whenever raw logits, penalties, logit-bias, or full-vocab softmax are needed.

bool ggml_cuda_q80_screen_enabled();

// Pre-pack 2-bit screen buffers for eligible Q8_0 heads in cgraph BEFORE CUDA Graph capture begins.
void ggml_cuda_q80_screen_prepare(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph);

// Try to execute node i (and any fused DFlash2 top-k/get_rows nodes) using the 2-bit Q8_0 screen.
// Returns:
//   < 0 : not handled (run normal MUL_MAT)
//  >= 0 : handled; caller should advance node loop by return value (0 for target scatter, >0 for fused DFlash2).
int ggml_cuda_try_q80_screen(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// Register allocator dependencies for fused DFlash2 Q8_0 screen pattern (keep src0/src1 alive until GET_ROWS).
int ggml_cuda_q80_screen_fusion_span(const ggml_cgraph * cgraph, int i);

// Evict and free any cached 2-bit screen whose source Q8_0 weight pointer falls in [base, base + size).
void ggml_cuda_q80_screen_evict_range(int device, const void * base, size_t size);
