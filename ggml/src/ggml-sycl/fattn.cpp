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


#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-tile.hpp"
#include "fattn-vec.hpp"
#include "fattn.hpp"
#include "fattn-onednn.hpp"
#include "fattn-sparse.hpp"
#include "fattn-dpas.hpp"

#define FATTN_VEC_CASE(D, type_K, type_V)                                                                \
    if constexpr (GGML_SYCL_FA_##type_K##_##type_V) {                                                    \
        if (head_size == (D) && K_type == GGML_TYPE_##type_K && V_type == GGML_TYPE_##type_V) {          \
            return ggml_sycl_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K, GGML_TYPE_##type_V>;          \
        }                                                                                                \
    }                                                                                                    \

#define FATTN_VEC_CASES_ALL_D(type_K, type_V) \
    FATTN_VEC_CASE( 64, type_K, type_V)       \
    FATTN_VEC_CASE(128, type_K, type_V)       \
    FATTN_VEC_CASE(256, type_K, type_V)       \
    FATTN_VEC_CASE(512, type_K, type_V)       \

typedef void (* fattn_vec_case_t)(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled (GGML_SYCL_FA_QUANTS):
static fattn_vec_case_t ggml_sycl_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K, const ggml_type type_V) {
    const ggml_type K_type = type_K == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K;
    const ggml_type V_type = type_V == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V;

    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)

    return nullptr;
}

static void ggml_sycl_flash_attn_ext_vec(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const fattn_vec_case_t vec_case = ggml_sycl_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// TILE implements a fixed set of head sizes: 40, 64, 72, 80, 96, 112, 128,
// 256, 512 and 576. Anything else must not reach TILE, which aborts.
static inline bool ggml_sycl_fattn_tile_handles_head_size(const int64_t head_size) {
    return head_size == 40 || head_size == 64 || head_size == 72 ||
           head_size == 80 || head_size == 96 || head_size == 112 ||
           head_size == 128 || head_size == 256 || head_size == 512 ||
           head_size == 576;
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE     =   0,
    BEST_FATTN_KERNEL_VEC      = 100,
    BEST_FATTN_KERNEL_DPAS     = 120, // q4_0 / q8_0 decode & small batches, f16 multi-query batches on Xe2 XMX
    BEST_FATTN_KERNEL_DPAS_R   = 130, // row-split q5_1 / q4_0 / q8_0 K/V decode on Xe2 XMX
    BEST_FATTN_KERNEL_ONEDNN   = 150, // oneDNN SDPA: native F16 (PR #25222)
    BEST_FATTN_KERNEL_TILE     = 200,
    BEST_FATTN_KERNEL_MKL      = 300,
};


static bool ggml_sycl_fattn_kv_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

// MKL dequantizes K/V with the standard block walk, which reads a row-split
// buffer as if it were AoS. Its staging now dispatches on the tensor's type
// (ggml_sycl_reordered_to_fp16), so q8_0, q4_0 and q5_1 are all readable there; any
// other registered type must be declined here rather than misread. The registration
// switch is binary-wide, so this is where the invariant "a registered cache is only
// read by a consumer that can read it" is actually enforced.
static bool ggml_sycl_fattn_kv_reorder_foreign(const ggml_tensor * K, const ggml_tensor * V) {
    const bool k_ok = K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0 || K->type == GGML_TYPE_Q5_1;
    const bool v_ok = V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_Q4_0 || V->type == GGML_TYPE_Q5_1;
    return (ggml_sycl_kv_reorder_seg(K) > 0 && !k_ok) ||
           (ggml_sycl_kv_reorder_seg(V) > 0 && !v_ok);
}

// MKL path: XMX-accelerated GEMM for prompt processing (all KV cache types).
// The MKL kernel converts non-F16 K/V to F16 via to_fp16_sycl before GEMM,
// so quantized, F16, BF16, and F32 caches all benefit from XMX acceleration.
// Activates automatically when flash-attn is enabled (--flash-attn on or -fa)
// and n_kv >= 1024. Falls through to TILE/VEC for ALiBi, logit softcap,
// and mismatched batch dimensions (unsupported by the MKL kernel).
// Set GGML_SYCL_ENABLE_MKL_FA=0 to force TILE/VEC path for A/B testing.
// Example: GGML_SYCL_ENABLE_MKL_FA=0 llama-cli -m model.gguf -fa -ngl 99 ...
// Note: MKL GEMM calls are incompatible with SYCL graph capture replay.
bool ggml_sycl_flash_attn_ext_mkl_supported(const ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int gqa_ratio = Q->ne[2] / K->ne[2];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const bool standard_shape = Q->ne[0] >= 64 && Q->ne[0] <= 512 &&
        Q->ne[0] % 64 == 0 && Q->ne[0] == V->ne[0];
    // GLM-4.7 Flash's MLA shape is already expressible by the MKL pipeline:
    // KQ GEMM uses DKQ=576 while VKQ and output use DV=512. Keep this narrow
    // until other mismatched K/V shapes have independent correctness data.
    const bool glm_mla_shape = Q->ne[0] == 576 && K->ne[0] == 576 &&
        V->ne[0] == 512 && gqa_ratio == 20 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16;

    if (!(g_ggml_sycl_enable_mkl_fa == 1 && !ggml_flash_attn_ext_bias_is_indexed(dst) && mask && !sinks && gqa_ratio >= 2 &&
          !ggml_sycl_fattn_kv_reorder_foreign(K, V) &&
          (standard_shape || glm_mla_shape) &&
          Q->ne[1] >= 32 && K->ne[1] >= 1024 &&
          max_bias == 0.0f && logit_softcap == 0.0f &&
          (Q->ne[3] == K->ne[3] || K->ne[3] == 1))) {
        return false;
    }
    // F16 K/V strides must be a multiple of ne[0]*2 (the natural row size
    // in bytes). This passes both dense (nb1 == ne0*2) and interleaved
    // (nb1 == H * ne0*2). Only pathological test strides like nb1=32 or
    // nb1=75 for ne0=40 fall through to TILE.
    for (const ggml_tensor * t : {K, V}) {
        const bool glm_v_stride = glm_mla_shape && t == V &&
            V->view_src && V->nb[1] == K->nb[1];
        if (!glm_v_stride && t->type == GGML_TYPE_F16 &&
                t->nb[1] % (t->ne[0] * 2) != 0) {
            return false;
        }
    }
    return true;
}

static best_fattn_kernel ggml_sycl_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef SYCL_FLASH_ATTN
    GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// SYCL_FLASH_ATTN

    if(!g_ggml_sycl_enable_flash_attention) return BEST_FATTN_KERNEL_NONE;

    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];
    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);

    if (kv_rows) {
        // no kernel implements kv_rows together with the indexed bias
        if (bias_indexed || kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            !mask || mask->ne[0] != kv_rows->ne[0] ||
            kv_rows->ne[1] != Q->ne[3] || K->ne[3] != 1 || V->ne[3] != 1) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    const bool kv_rows_gather_ok = !kv_rows || ggml_sycl_fattn_can_gather_kv(K, V);

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    // The GQA-optimized TILE variant handles a trailing partial chunk (out-of-bounds
    // checked iteration), so n_kv no longer needs to be a multiple of FATTN_KQ_STRIDE.
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && max_bias == 0.0f;

    // XMX-accelerated path: oneDNN SDPA (native F16 and dequant+non-F16).
    // The query-width floor is the predicate's own (GGML_SYCL_FA_ONEDNN_MIN_Q, resolved
    // and clamped once in fattn-onednn.cpp and applied by its single width gate, which
    // covers both KV branches). It used to be re-typed here as a bare 32 in front of the
    // call. That copy is dropped, not re-typed, because it was a second copy of a
    // decision the predicate already makes: the predicate has exactly one `return true`
    // and the min_q gate precedes it, so supported() == true implies Q->ne[1] >= min_q
    // by construction. Re-typing it here would also force this file to track a value
    // that can now be set from the environment at runtime -- which is exactly how the
    // two copies came to disagree. The only cost is one extra pure-host predicate
    // evaluation for shapes that return NONE before the second call below (unsupported
    // head_dim, mixed K/V type, mask->ne[2] != 1, and the implicit-causal abort).
    if (kv_rows_gather_ok && !ggml_sycl_flash_attn_ext_onednn_failed(device)
        && ggml_sycl_flash_attn_ext_onednn_supported(dst)) {
        return BEST_FATTN_KERNEL_ONEDNN;
    }

    if (!ggml_sycl_fattn_kv_type_supported(K->type) || !ggml_sycl_fattn_kv_type_supported(V->type)) {
        if (mask && mask->ne[0] == 1) {
            GGML_ABORT("implicit-causal mask sentinel reached an FA K/V type no SYCL kernel takes "
                       "(the CPU fallback would read it as a full mask)");
        }
        return BEST_FATTN_KERNEL_NONE;
    }

    if (ggml_sycl_flash_attn_ext_mkl_supported(dst)) {
        return BEST_FATTN_KERNEL_MKL;
    }

    // Decode over a row-split cache: both products on XMX. Ahead of the implicit-causal TILE
    // pin below, because it reads the sentinel too.
    if (ggml_sycl_flash_attn_ext_dpas_r_supported(device, dst)) {
        return BEST_FATTN_KERNEL_DPAS_R;
    }

    // An implicit-causal sentinel (mask->ne[0] == 1) is understood by the MKL,
    // ONE-DNN and TILE kernels. TILE computes the causal boundary
    // in-kernel, so it needs no mask at all; it cannot do that when the model
    // uses ALiBi, because there the mask carries the bias and the sentinel
    // carries none. A sentinel reaching this point with ALiBi means
    // MKL/ONE-DNN both declined, and the CPU fallback would read the
    // [1, n_past+1] tensor as a full [n_kv, n_tokens] mask -- abort.
    const bool implicit_causal = mask && mask->ne[0] == 1;
    if (implicit_causal && max_bias != 0.0f) {
        GGML_ABORT("implicit-causal mask sentinel with an ALiBi bias reached a non-MKL/ONE-DNN FA kernel "
                   "(check GGML_SYCL_ENABLE_MKL_FA, the oneDNN gate, sinks, and KV strides)");
    }
    // A shape no SYCL kernel takes falls back to the CPU, which cannot read the
    // sentinel: fail loudly instead of reading past the end of the tensor.
    const auto none_or_abort = [&]() -> best_fattn_kernel {
        if (implicit_causal) {
            GGML_ABORT("implicit-causal mask sentinel reached an FA shape no SYCL kernel takes "
                       "(the CPU fallback would read it as a full mask)");
        }
        return BEST_FATTN_KERNEL_NONE;
    };
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return none_or_abort();
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return none_or_abort();
            }
            // TILE only supports DKQ=576, DV=512 when gqa_ratio is a multiple of 4
            if (!gqa_opt_applies || gqa_ratio % 4 != 0) {
                return none_or_abort();
            }
            break;
        default:
            return none_or_abort();
    }

    // TILE and VEC implement softcap only for head sizes 128 and 256; for other sizes the kernel returns early.
    if (logit_softcap != 0.0f && V->ne[0] != 128 && V->ne[0] != 256) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // The indexed bias is supported for head size 128, and 64 without softcap, as in CUDA's kernel selection.
    if (bias_indexed && (K->ne[0] != V->ne[0] || !(K->ne[0] == 128 || (K->ne[0] == 64 && logit_softcap == 0.0f)))) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && mask->ne[2] != 1) {
        return none_or_abort();
    }

    // The sentinel pins the choice to TILE: it is the one kernel left that can
    // read it (VEC reads the mask as a full [n_kv, n_tokens] matrix, so it
    // would read the [1, n_past+1] tensor as one). The shape is validated by
    // the switch above, so TILE is instantiated for it.
    if (implicit_causal) {
        // TILE implements a fixed set of head sizes; anything else aborts in
        // the TILE dispatch. Reject the choice here with a clear message.
        if (!ggml_sycl_fattn_tile_handles_head_size(Q->ne[0])) {
            GGML_ABORT("implicit-causal FA requested a head size TILE does not implement "
                       "(supported: 40, 64, 72, 80, 96, 112, 128, 256, 512, 576)");
        }
        // TILE's softcap path only writes output for DV 128 and 256; for other
        // DV it returns without storing, so the result would be garbage.
        if (logit_softcap != 0.0f && V->ne[0] != 128 && V->ne[0] != 256) {
            GGML_ABORT("implicit-causal FA with logit softcap requested a DV TILE's softcap path does not write "
                       "(supported DV: 128, 256)");
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    // q4_0 / q8_0 decode and small batches, f16 multi-query batches (2..31) and long f16 decode at head size 128 on Xe2: read cache directly via DPAS
    if (ggml_sycl_flash_attn_ext_dpas_supported(device, dst)) {
        return BEST_FATTN_KERNEL_DPAS;
    }

    // only the tile kernel implements the indexed bias
    if (bias_indexed) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes.
    // kv_rows: the vector kernel has a kv_rows variant only for one query per sequence without softcap (as CUDA),
    // the other cases take TILE.
    const bool can_use_vector_kernel = n_kv % FATTN_KQ_STRIDE == 0 &&
        ggml_sycl_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr &&
        (!kv_rows || (Q->ne[1] == 1 && logit_softcap == 0.0f));

    // Fused-XMX path: oneDNN Graph SDPA (flash attention). Strictly
    // additive -- taken only when statically supported, otherwise falls through to VEC/TILE below.
    if (kv_rows_gather_ok && !ggml_sycl_flash_attn_ext_onednn_failed(device) && ggml_sycl_flash_attn_ext_onednn_supported(dst)) {
        return BEST_FATTN_KERNEL_ONEDNN;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                // BMG, D=256: single-query decode runs materially faster on the vector
                // kernel than on the GQA-optimized tile config (832 vs 1150 us at
                // kv=65536, GQA4, B70-measured; +4..+18% end-to-end tg at 8k..64k
                // context on spark2_5/qwen35 D=256 models). Other archs and head sizes
                // keep the tile dispatcher's original preference.
                const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
                const bool vec_decode = (arch == gpu_arch::intel_gpu_bmg_g21 ||
                                         arch == gpu_arch::intel_gpu_bmg_g31) && Q->ne[0] == 256;
                if (vec_decode || !gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                // Row-split ("KV reorder") q8_0 caches used to read ~10x faster through
                // the VEC kernel's streaming loads than through TILE, because TILE
                // re-converted the ENTIRE cache to f16 on every call. That prepass was
                // the whole reason to prefer VEC here, and it is gone: TILE now reads the
                // reordered cache directly (flash_attn_tile_load_tile_q8r). So the trade
                // is no longer "streaming loads vs a dequant prepass" but simply VEC's
                // streaming loads against TILE's tiling, which TILE wins as soon as
                // there is enough history to tile.
                //
                // Re-measured after that change, interleaved, 3 reps, same binary
                // (GGML_SYCL_KV_REORDER_VEC_NKV_MAX=0 forces TILE):
                //
                //     d= 4096   VEC 27.28 / 27.22   TILE 27.11 / 27.09   VEC  +0.5%
                //     d= 8192   VEC 26.37 / 26.37   TILE 26.33 / 26.32   tie
                //     d=16384   VEC 24.67 / 24.73   TILE 26.18 / 26.19   TILE +6.1%
                //     d=24576   VEC 22.81 / 22.77   TILE 25.62 / 25.61   TILE +12.4%
                //
                // The crossover moved from ~24.8k down to ~8k, so the old bound was
                // handing 6-12% to VEC across exactly the depths it had stopped winning.
                // The bound is measured rather than derived, and it kept moving: after
                // the integer QK^T tile path landed (a TILE-side change), the
                // same interleaved same-binary sweep no longer has a VEC win region at
                // any depth (b337, 4 reps, GGML_SYCL_KV_REORDER_VEC_NKV_MAX=0 = TILE):
                //
                //     d=    0   VEC 27.84   TILE 27.87   tie
                //     d=  256   VEC 27.86   TILE 27.90   tie
                //     d=  512   VEC 27.66   TILE 27.90   TILE +0.9%
                //     d= 1024   VEC 27.64   TILE 27.70   tie
                //     d= 2048   VEC 27.38   TILE 27.48   TILE +0.4%
                //     d= 4096   VEC 26.91   TILE 27.55   TILE +2.4%
                //     d= 6144   VEC 26.50   TILE 27.15   TILE +2.5%
                //     d= 8192   VEC 25.98   TILE 26.97   TILE +3.8%
                //
                // VEC is dominated on the reordered-q8_0 path, so the default retires
                // it (0 = TILE always); the env stays as the escape hatch and as the
                // re-measurement instrument for the next kernel-side change.
                static const int vec_nkv_max = ggml_sycl_get_env("GGML_SYCL_KV_REORDER_VEC_NKV_MAX", 0);
                if (K->ne[1] <= vec_nkv_max &&
                    K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
                    ggml_sycl_kv_reorder_seg(K) == K->ne[0] && ggml_sycl_kv_reorder_seg(V) == V->ne[0]) {
                    return BEST_FATTN_KERNEL_VEC;
                }
                // TILE is faster for quantized KV decode on Xe2 (BMG); keep VEC on untested archs
                const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
                if (arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31) {
                    return BEST_FATTN_KERNEL_TILE;
                }
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_set_device(ctx.device);

    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];
    if (K && Q && K->ne[0] != Q->ne[0] && Q->ne[0] > 0 && K->ne[0] % Q->ne[0] == 0) {
        const int64_t d = Q->ne[0];
        const int64_t n_heads = (K->ne[0] * K->ne[2]) / d;
        K->ne[0] = d;
        K->ne[2] = n_heads;
    }
    if (V && Q && V->ne[0] != Q->ne[0] && Q->ne[0] > 0 && V->ne[0] % Q->ne[0] == 0) {
        const int64_t d = Q->ne[0];
        const int64_t n_heads = (V->ne[0] * V->ne[2]) / d;
        V->ne[0] = d;
        V->ne[2] = n_heads;
    }

    // sparse nodes are gathered down to n_kv_max rows and re-dispatched here
    if (ggml_sycl_flash_attn_ext_sparse(ctx, dst)) {
        return;
    }

    // n_kv watchdog: log when n_kv differs from the last FA call with
    // the same D — helps detect cache-truncation issues.
    static int nkv_debug = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DEBUG", 0);
    if (nkv_debug == 1) {
        const ggml_tensor * K_dbg = dst->src[1];
        const ggml_tensor * V_dbg = dst->src[2];
        static int64_t last_nkv_d256 = 0, last_nkv_d512 = 0;
        static int fa_call_seq = 0;
        fa_call_seq++;
        int64_t cur_nkv = dst->src[5] ? dst->src[5]->ne[0] : K_dbg->ne[1];
        int Dk = (int)K_dbg->ne[0];
        // Every enum value must be named here. NONE fell through to the "TILE"
        // initialiser, so a declined dispatch was reported as a TILE one and this
        // diagnostic could not answer the question it exists for: which path ran.
        // A switch with no default also makes -Wswitch catch the next enum value
        // added upstream, which an if-chain silently mislabels.
        best_fattn_kernel k = ggml_sycl_get_best_fattn_kernel(ctx.device, dst);
        const char * kname = "?";
        switch (k) {
            case BEST_FATTN_KERNEL_NONE:   kname = "NONE";   break;
            case BEST_FATTN_KERNEL_VEC:    kname = "VEC";    break;
            case BEST_FATTN_KERNEL_ONEDNN: kname = "ONEDNN"; break;
            case BEST_FATTN_KERNEL_TILE:   kname = "TILE";   break;
            case BEST_FATTN_KERNEL_MKL:    kname = "MKL";    break;
            case BEST_FATTN_KERNEL_DPAS:   kname = "DPAS";   break;
            case BEST_FATTN_KERNEL_DPAS_R: kname = "DPAS-R"; break;
        }
        int64_t delta = 0;
        if (Dk == 256) {
            delta = cur_nkv - last_nkv_d256;
            last_nkv_d256 = cur_nkv;
        } else if (Dk == 512) {
            delta = cur_nkv - last_nkv_d512;
            last_nkv_d512 = cur_nkv;
        }
        // n_q is Q->ne[1]: the quantity BEST_FATTN_KERNEL_ONEDNN is gated on, so the line
        // has to carry it for the log to explain its own verdict.
        GGML_LOG_INFO("[FA-DISP] #%d %s D=%d n_q=%lld n_kv=%lld delta=%lld "
                "V_ne1=%lld\n",
                fa_call_seq, kname, Dk,
                (long long)dst->src[0]->ne[1],
                (long long)cur_nkv, (long long)delta,
                (long long)V_dbg->ne[1]);
    }

    const best_fattn_kernel fk = ggml_sycl_get_best_fattn_kernel(ggml_sycl_get_device(), dst);
    // oneDNN and MKL cannot read K/V through kv_rows: copy the listed rows to contiguous K/V one slice at a time so the pool holds a single copy
    if (dst->src[5] != nullptr && (fk == BEST_FATTN_KERNEL_ONEDNN || fk == BEST_FATTN_KERNEL_MKL)) {
        const ggml_tensor * mask     = dst->src[3];
        const ggml_tensor * kv_rows  = dst->src[5];
        const int64_t       n_kv     = kv_rows->ne[0];
        const int64_t       n_slices = kv_rows->ne[1];

        dpct::queue_ptr stream = ctx.stream();
        ggml_sycl_pool_alloc<uint8_t> k_alloc(ctx.pool(), (size_t) K->ne[2] * n_kv * ggml_row_size(K->type, K->ne[0]));
        ggml_sycl_pool_alloc<uint8_t> v_alloc(ctx.pool(), (size_t) V->ne[2] * n_kv * ggml_row_size(V->type, V->ne[0]));

        ggml_tensor K_g = ggml_sycl_fattn_gathered_view(K, k_alloc.get(), n_kv, 1);
        ggml_tensor V_g = ggml_sycl_fattn_gathered_view(V, v_alloc.get(), n_kv, 1);
        // the copied rows keep the source's row-split segments: register the copies for every reader of the call,
        // the TILE fallback inside oneDNN's included
        ggml_sycl_kv_reorder_set(k_alloc.get(), ggml_sycl_kv_reorder_seg(K));
        ggml_sycl_kv_reorder_set(v_alloc.get(), ggml_sycl_kv_reorder_seg(V));

        ggml_tensor Q_s    = *Q;
        ggml_tensor mask_s = *mask;
        ggml_tensor dst_s  = *dst;
        Q_s.ne[3]    = 1;
        mask_s.ne[3] = 1;
        dst_s.ne[3]  = 1;
        dst_s.src[0] = &Q_s;
        dst_s.src[1] = &K_g;
        dst_s.src[2] = &V_g;
        dst_s.src[3] = &mask_s;
        dst_s.src[5] = nullptr;

        for (int64_t s = 0; s < n_slices; ++s) {
            const int32_t * rows = (const int32_t *) kv_rows->data + s * n_kv;
            ggml_sycl_fattn_gather_rows(stream, K, k_alloc.get(), rows, nullptr, n_kv, 1);
            ggml_sycl_fattn_gather_rows(stream, V, v_alloc.get(), rows, nullptr, n_kv, 1);

            Q_s.data    = (char *) Q->data + s * Q->nb[3];
            mask_s.data = (char *) mask->data + (s % mask->ne[3]) * mask->nb[3];
            dst_s.data  = (char *) dst->data + s * dst->nb[3];

            if (fk == BEST_FATTN_KERNEL_ONEDNN) {
#if GGML_SYCL_DNNL
                ggml_sycl_flash_attn_ext_onednn(ctx, &dst_s);
#endif
            } else {
                ggml_sycl_flash_attn_ext_mkl(ctx, &dst_s);
            }
        }
        ggml_sycl_kv_reorder_set(k_alloc.get(), 0);
        ggml_sycl_kv_reorder_set(v_alloc.get(), 0);
    } else {
        switch (fk) {
            case BEST_FATTN_KERNEL_NONE:
                GGML_ABORT("Not support Flash-Attention");
            case BEST_FATTN_KERNEL_ONEDNN:
                // guarded: ggml_sycl_flash_attn_ext_onednn() is only defined under GGML_SYCL_DNNL;
                // the reference must be compiled out here or the GGML_SYCL_DNNL=0 build fails to link.
#if GGML_SYCL_DNNL
                ggml_sycl_flash_attn_ext_onednn(ctx, dst);
#endif
                break;
            case BEST_FATTN_KERNEL_TILE: {
                // TILE converts all of a non-F16 K/V to F16: when few rows are listed, copy only those first.
                // The copies are placed behind their own F16 staging, inside the memory reserved for dst.
                const ggml_tensor * kv_rows = dst->src[5];
                if (kv_rows != nullptr && K->type != GGML_TYPE_F16 && V->type == K->type && V->data != K->data &&
                    3 * ggml_nelements(kv_rows) <= std::min(K->ne[1], V->ne[1]) && ggml_sycl_fattn_can_gather_kv(K, V)) {
                    const int32_t * rows     = (const int32_t *) kv_rows->data;
                    const int64_t   n_kv     = kv_rows->ne[0];
                    const int64_t   n_slices = kv_rows->ne[1];

                    ggml_tensor K_g = ggml_sycl_fattn_gathered_view(K, nullptr, n_kv, n_slices);
                    ggml_tensor V_g = ggml_sycl_fattn_gathered_view(V, nullptr, n_kv, n_slices);

                    ggml_tensor dst_g = *dst;
                    dst_g.src[1] = &K_g;
                    dst_g.src[2] = &V_g;
                    dst_g.src[5] = nullptr;

                    const uintptr_t k_ptr = GGML_PAD(ggml_sycl_fattn_get_extra(&dst_g).end, SYCL_BUFFER_ALIGNMENT);
                    const uintptr_t v_ptr = GGML_PAD(k_ptr + ggml_nbytes(&K_g), SYCL_BUFFER_ALIGNMENT);
                    if (v_ptr + ggml_nbytes(&V_g) <= ggml_sycl_fattn_get_extra(dst).end) {
                        K_g.data = (void *) k_ptr;
                        V_g.data = (void *) v_ptr;

                        dpct::queue_ptr stream = ctx.stream();
                        ggml_sycl_fattn_gather_rows(stream, K, (uint8_t *) k_ptr, rows, nullptr, n_kv, n_slices);
                        ggml_sycl_fattn_gather_rows(stream, V, (uint8_t *) v_ptr, rows, nullptr, n_kv, n_slices);
                        ggml_sycl_kv_reorder_set((void *) k_ptr, ggml_sycl_kv_reorder_seg(K));
                        ggml_sycl_kv_reorder_set((void *) v_ptr, ggml_sycl_kv_reorder_seg(V));
                        ggml_sycl_flash_attn_ext_tile(ctx, &dst_g);
                        ggml_sycl_kv_reorder_set((void *) k_ptr, 0);
                        ggml_sycl_kv_reorder_set((void *) v_ptr, 0);
                        break;
                    }
                }
                ggml_sycl_flash_attn_ext_tile(ctx, dst);
                break;
            }
            case BEST_FATTN_KERNEL_VEC:
                ggml_sycl_flash_attn_ext_vec(ctx, dst);
                break;
            case BEST_FATTN_KERNEL_DPAS:
                ggml_sycl_flash_attn_ext_dpas(ctx, dst);
                break;
            case BEST_FATTN_KERNEL_DPAS_R:
                ggml_sycl_flash_attn_ext_dpas_r(ctx, dst);
                break;
            case BEST_FATTN_KERNEL_MKL:
                ggml_sycl_flash_attn_ext_mkl(ctx, dst);
                break;
        }
    }

    // --- Output fingerprint (GGML_SYCL_MKL_FA_DIAG=1) ---
    // Copy first 64 float output values to host for fingerprinting.
    // Compare MKL vs TILE (GGML_SYCL_ENABLE_MKL_FA=0) to detect divergence.
    // Only fingerprints the first 6 FA calls with n_kv >= 1024.
    static int fa_diag = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DIAG", 0);
    static int fa_diag_count = 0;
    if (fa_diag == 1 && fa_diag_count < 6) {
        const ggml_tensor * K_diag = dst->src[1];
        const ggml_tensor * V_diag = dst->src[2];
        const ggml_tensor * Q_diag = dst->src[0];
        const int64_t n_kv_diag = dst->src[5] ? dst->src[5]->ne[0] : K_diag->ne[1];
        dpct::queue_ptr q = ctx.stream();
        if (n_kv_diag >= 1024 && q->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
            fa_diag_count++;
            float diag_buf[64];
            q->memcpy(diag_buf, dst->data, 64 * sizeof(float));
            q->wait();
            const char * kname = "???";
            best_fattn_kernel kb = ggml_sycl_get_best_fattn_kernel(ctx.device, dst);
            if (kb == BEST_FATTN_KERNEL_ONEDNN) kname = "ONEDNN";
            if (kb == BEST_FATTN_KERNEL_MKL) kname = "MKL";
            if (kb == BEST_FATTN_KERNEL_TILE) kname = "TILE";
            if (kb == BEST_FATTN_KERNEL_VEC) kname = "VEC";
            if (kb == BEST_FATTN_KERNEL_DPAS) kname = "DPAS";
            if (kb == BEST_FATTN_KERNEL_DPAS_R) kname = "DPAS-R";
            GGML_LOG_INFO("[FA-DIAG] #%d %s D=%d n_kv=%lld n_q=%lld "
                    "n_qh=%lld n_kvh=%lld K=%s V=%s "
                    "nb1=%zu nb2=%zu first 64 floats:\n",
                    fa_diag_count, kname,
                    (int)K_diag->ne[0], (long long)n_kv_diag,
                    (long long)Q_diag->ne[1],
                    (long long)Q_diag->ne[2], (long long)K_diag->ne[2],
                    ggml_type_name(K_diag->type),
                    ggml_type_name(V_diag->type),
                    K_diag->nb[1], K_diag->nb[2]);
            for (int i = 0; i < 64; i += 8) {
                GGML_LOG_INFO("  [%2d] %08x %08x %08x %08x %08x %08x %08x %08x\n",
                        i,
                        *(unsigned *)&diag_buf[i+0], *(unsigned *)&diag_buf[i+1],
                        *(unsigned *)&diag_buf[i+2], *(unsigned *)&diag_buf[i+3],
                        *(unsigned *)&diag_buf[i+4], *(unsigned *)&diag_buf[i+5],
                        *(unsigned *)&diag_buf[i+6], *(unsigned *)&diag_buf[i+7]);
            }
        }
    }

}

bool ggml_sycl_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_sycl_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

bool ggml_sycl_flash_attn_ext_uses_onednn(int device, const ggml_tensor * dst) {
    return ggml_sycl_get_best_fattn_kernel(device, dst) == BEST_FATTN_KERNEL_ONEDNN;
}

static uintptr_t ggml_sycl_fattn_reserve_halves(ggml_sycl_fattn_extra & extra, size_t n_halves) {
    if (n_halves == 0) {
        return 0;
    }
    extra.end = GGML_PAD(extra.end, SYCL_BUFFER_ALIGNMENT);
    const uintptr_t block = extra.end;
    extra.end += n_halves * sizeof(sycl::half);
    return block;
}

ggml_sycl_fattn_extra ggml_sycl_fattn_get_extra(const ggml_tensor * dst) {
    ggml_sycl_fattn_extra extra;

    extra.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return extra;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!Q || !K || !V) {
        return extra;
    }

    const int64_t d = K->ne[0];
    const int64_t H = Q->ne[2];
    const int64_t q = Q->ne[1] * Q->ne[3];

    // calculate the worst-case memory consumption across all kernels
    const bool onednn_supported = (!dst->src[5] || ggml_sycl_fattn_can_gather_kv(K, V)) &&
        ggml_sycl_flash_attn_ext_onednn_supported(dst, /* use_shape_limit */ false);

    const bool tile_needs_K = K->type != GGML_TYPE_F16;
    const bool tile_needs_V = V->type != GGML_TYPE_F16;

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    // gathered K/V is staged by oneDNN (Q->ne[3] == 1) and by TILE when small enough to fit in this buffer
    const ggml_tensor * kv_rows = dst->src[5];
    const size_t k_nelem = std::max((size_t) ggml_nelements(K),
        kv_rows ? (size_t) K->ne[0] * kv_rows->ne[0] * K->ne[2] : 0);
    const size_t v_nelem = std::max((size_t) ggml_nelements(V),
        kv_rows ? (size_t) V->ne[0] * kv_rows->ne[0] * V->ne[2] : 0);

    size_t need_K = 0, need_V = 0, need_Q = 0, need_out = 0, need_scale = 0;
    if (onednn_supported) {
        need_Q     = (size_t) H * q * d;
        need_out   = (size_t) H * q * d;
        need_scale = 1;
        // an f16 cache is bound in place, so it needs no staging copy
        if (!ggml_sycl_fattn_onednn_binds_kv(K, V)) {
            need_K = k_nelem;
            need_V = v_nelem;
        }
    }
    if (tile_needs_K) {
        need_K = std::max(need_K, k_nelem);
    }
    if (tile_needs_V) {
        need_V = std::max(need_V, v_nelem);
    }

    extra.Q_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_Q);
    extra.K_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_K);
    extra.V_buffer_ptr = (V_is_K_view && !onednn_supported && need_V)
                       ? extra.K_buffer_ptr
                       : ggml_sycl_fattn_reserve_halves(extra, need_V);
    extra.scale_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_scale);
    extra.out_buffer_ptr   = ggml_sycl_fattn_reserve_halves(extra, need_out);

    return extra;
}

size_t ggml_sycl_flash_attn_ext_get_alloc_size(const ggml_tensor * dst) {
    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);
    return (size_t) (extra.end - (uintptr_t) dst->data);
}
