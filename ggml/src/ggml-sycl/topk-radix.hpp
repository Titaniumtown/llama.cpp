#pragma once

#include "common.hpp"

// The legacy scan-merge path uses SLM to sort and select top-k.
// SLM per group is (block + 1) * k pairs of (value, index). Beyond k=8, radix selection
// is faster for typical shapes, so ggml_sycl_op_top_k dispatches k <=
// SYCL_TOP_K_SCAN_MERGE_MAX_K to top_k_f32_sycl and larger k to radix select.
constexpr int SYCL_TOP_K_SCAN_MERGE_MAX_K = 8;

// Top-k of every row of src, k indices per row into dst_indices, in no particular order.
// Picks between the one-group-per-row and the split-row kernel from the shape and the device.
void ggml_sycl_top_k_radix(
    ggml_backend_sycl_context & ctx,
    const float *   src,
    int32_t *       dst_indices,
    const int64_t   ncols,
    const int64_t   nrows,
    const int       k,
    dpct::queue_ptr main_stream);
