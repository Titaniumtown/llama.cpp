//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_CONVERT_HPP
#define GGML_SYCL_CONVERT_HPP

#include "common.hpp"

template <typename T>
using to_t_sycl_t = void (*)(const void * __restrict__ x, T * __restrict__ y, int64_t k, dpct::queue_ptr stream);
typedef to_t_sycl_t<float>      to_fp32_sycl_t;
typedef to_t_sycl_t<sycl::half> to_fp16_sycl_t;

to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst);
to_fp16_sycl_t ggml_get_src1_to_fp16_sycl(ggml_type type, ggml_tensor * dst);
to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor * dst);

#ifdef GGML_SYCL_HAS_BF16
typedef to_t_sycl_t<sycl::ext::oneapi::bfloat16> to_bf16_sycl_t;
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * dst);
#endif

// Nc = Non-contiguous
template <typename T>
using to_t_nc_sycl_t = void (*)(const void * x, T * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
                                   int64_t s01, int64_t s02, int64_t s03, dpct::queue_ptr queue);

typedef to_t_nc_sycl_t<sycl::half> to_fp16_nc_sycl_t;
to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type);
to_fp16_nc_sycl_t ggml_get_src1_to_fp16_nc_sycl(ggml_type type);

// ggml_fp32_to_f8_e4m3 for device code: the same steps, with the frexpf of a normal value read from its bits.
// AOT device images have no frexpf, and the kernels that call it share an image with every ADD and REPEAT kernel
// (binbcast.cpp), so none of those could load.
static inline uint8_t ggml_sycl_fp32_to_f8_e4m3(float x) {
    const uint32_t u     = sycl::bit_cast<uint32_t>(x);
    const uint8_t  sign  = (uint8_t) ((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return 0x7F;
    }
    if (abs_u == 0u) {
        return sign;
    }
    if (abs_u >= 0x43E00000u) {
        return sign | 0x7E;
    }
    x = sycl::bit_cast<float>(abs_u);
    if (x < 0.015625f) {
        return sign | (uint8_t) ggml_round_to_nearest_even(x * 512.0f);
    }
    // x >= 2^-6 is normal: frexpf gives exponent (biased - 126) and twice its mantissa is x with exponent 0
    const float mantissa    = sycl::bit_cast<float>((abs_u & 0x7FFFFFu) | 0x3F800000u);
    int         encoded_exp = (int) ((abs_u >> 23) & 0xFF) - 126 + 6;
    int         encoded_man = ggml_round_to_nearest_even((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
}

// Row-split ("KV reorder") q8_0 -> f16. `seg` is the segment length in elements; a
// segment is `seg` int8 qs followed by seg/QK8_0 half scales (same bytes as seg/QK8_0
// AoS block_q8_0). Flat form walks k contiguous elements; the strided form walks rows
// of ne00 elements at byte strides nb01/nb02/nb03 into a dense f16 destination.
void ggml_sycl_q4_0_reordered_to_fp16(const void * vx, sycl::half * y, int64_t k, int seg,
                                      dpct::queue_ptr stream);
void ggml_sycl_q4_0_reordered_to_fp32(const void * vx, float * y, int64_t k, int seg,
                                      dpct::queue_ptr stream);
void ggml_sycl_q5_1_reordered_to_fp16(const void * vx, sycl::half * y, int64_t k, int seg,
                                      dpct::queue_ptr stream);
void ggml_sycl_q5_1_reordered_to_fp32(const void * vx, float * y, int64_t k, int seg,
                                      dpct::queue_ptr stream);
void ggml_sycl_q8_0_reordered_to_fp16(const void * vx, sycl::half * y, int64_t k, int seg,
                                      dpct::queue_ptr stream);
void ggml_sycl_q8_0_reordered_to_fp16_nc(const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03,
                                         int seg, dpct::queue_ptr stream);
void ggml_sycl_q4_0_reordered_to_fp16_nc(const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03,
                                         int seg, dpct::queue_ptr stream);
void ggml_sycl_q5_1_reordered_to_fp16_nc(const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03,
                                         int seg, dpct::queue_ptr stream);
void ggml_sycl_q8_0_reordered_to_fp32(const void * vx, float * y, int64_t k, int seg,
                                      dpct::queue_ptr stream);
void ggml_sycl_q8_0_reordered_to_fp32_nc(const void * vx, float * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                         dpct::queue_ptr stream);

// Same, dispatched on the tensor's type: the row-split layout covers q4_0 and q5_1
// (registration is gated on GGML_SYCL_KV_REORDER_Q5_1), so a consumer that stages
// K/V to f16 must not hardcode the q8_0 readers -- they walk a q4_0/q5_1 plane as
// if it were AoS. Any other type is a caller bug: GGML_ABORT.
void ggml_sycl_reordered_to_fp16(ggml_type type, const void * vx, sycl::half * y, int64_t k, int seg,
                                 dpct::queue_ptr stream);
void ggml_sycl_reordered_to_fp16_nc(ggml_type type, const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                    int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                    dpct::queue_ptr stream);

bool ggml_sycl_kv_rows_to_fp16_supported(ggml_type type);
// Convert kv_rows[s0..s0+mb-1] from src [d, n_kv_src, Hkv, 1] directly into contiguous f16 [d, n_kv_rows, Hkv, mb].
void ggml_sycl_kv_rows_to_fp16(const ggml_tensor * src, const int32_t * rows, sycl::half * dst,
                                int64_t n_kv_rows, int64_t n_slices, int64_t s0, int64_t mb,
                                int seg, dpct::queue_ptr stream);

template<typename dst_t, typename src_t>
 inline dst_t ggml_sycl_cast(src_t x) {
    if constexpr (std::is_same_v<dst_t, src_t>) {
        return x;
    } else if constexpr (std::is_same_v<dst_t, ggml_fp8_e4m3_t>) {
        // ggml_fp8_e4m3_t is a struct, so this branch comes before the float(x) paths
        return { ggml_sycl_fp32_to_f8_e4m3(float(x)) };
    } else if constexpr (std::is_same_v<src_t, ggml_fp8_e4m3_t>) {
        return dst_t(ggml_f8_e4m3_to_fp32(x.bits));
#ifdef GGML_SYCL_HAS_BF16
    } else if constexpr (std::is_same_v<dst_t, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::bfloat16(float(x));
    } else if constexpr (std::is_same_v<src_t, sycl::ext::oneapi::bfloat16>) {
        return static_cast<float>(x);
#endif
    } else if constexpr (std::is_same_v<src_t, sycl::float2> && std::is_same_v<dst_t, sycl::half2>) {
        return x.template convert<sycl::half, sycl::rounding_mode::rte>();
#ifdef GGML_SYCL_HAS_BF16
    } else if constexpr (std::is_same_v<src_t, sycl::float2> &&
                         std::is_same_v<dst_t, sycl::vec<sycl::ext::oneapi::bfloat16, 2>>) {
        return {x.x, x.y};
#endif
    } else if constexpr(std::is_same_v<dst_t, int32_t>) {
        return int32_t(x);
    } else {
        return float(x);
    }
}


#endif  // GGML_SYCL_CONVERT_HPP
