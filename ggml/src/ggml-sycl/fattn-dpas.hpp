#ifndef GGML_SYCL_FATTN_DPAS_HPP
#define GGML_SYCL_FATTN_DPAS_HPP

#include "common.hpp"

// q4_0 / q8_0 decode and small-batch, and f16 multi-query (2..31) flash attention on Xe2 XMX (DPAS)
bool ggml_sycl_flash_attn_ext_dpas_supported(int device, const ggml_tensor * dst, bool check_reorder_registered = true);
void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// decode FA over the row-split ("reordered") q5_1 / q4_0 / q8_0 KV caches, D 256, f16 DPAS; mask or
// implicit-causal sentinel
bool ggml_sycl_flash_attn_ext_dpas_r_supported(int device, const ggml_tensor * dst, bool require_registered = true);
void ggml_sycl_flash_attn_ext_dpas_r(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
#endif // GGML_SYCL_FATTN_DPAS_HPP
