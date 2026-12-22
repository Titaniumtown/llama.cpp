#ifndef GGML_SYCL_FATTN_ONEDNN_HPP
#define GGML_SYCL_FATTN_ONEDNN_HPP

#include "common.hpp"

// Static-only check: fused-XMX oneDNN Graph SDPA path==flash-attn op
// (f16 KV, no softcap/ALiBi, single stream, tuned head_dim, prefill-sized q.)
bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit = true, int device = -1);

// True once a oneDNN SDPA execute has failed on this device. Not part of _supported(): that also sizes the
// FA scratch buffer, and a size that depends on runtime state can come out smaller than a later call needs.
bool ggml_sycl_flash_attn_ext_onednn_failed(int device);

// True when the oneDNN path binds an F16 KV cache in place instead of staging a dense copy of
// it. Depends only on the types and strides of K and V, so the answer holds for every call.
bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V);

// Number of slices staged per oneDNN chunk (Q->ne[3] without kv_rows, or bounded for kv_rows).
int64_t ggml_sycl_fattn_onednn_chunk_slices(const ggml_tensor * dst);

// Run flash attention through oneDNN's fused xmx SDPA
// execute the cached SDPA partition, write the f32 dst. Where oneDNN compiled the partition without its fused kernel,
// runs the MKL kernel instead if it supports the node. Falls back to the TILE kernel on any failure.
void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_FATTN_ONEDNN_HPP
