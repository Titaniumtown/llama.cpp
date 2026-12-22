#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "fattn.hpp"          // ggml_sycl_flash_attn_ext_mkl (the causal build-failure fallback)
#include "fattn-onednn.hpp"
#include "fattn-tile.hpp"
#include "convert.hpp"

// TILE implements a FIXED set of head sizes -- the dispatch in fattn-tile.cpp has
// cases for 112, 128, 256, 512 and 576 and GGML_ABORTs on anything else. So "fall
// back to TILE" is only a fallback for those five; for every other head size it
// converts a recoverable oneDNN build failure into a process abort.
//
// This is not hypothetical. test-backend-ops reaches hsk=192, which the oneDNN
// predicate accepts and TILE does not implement, and aborts on the FIRST case it
// executes -- so FLASH_ATTN_EXT had no coverage at all, and neither had any head
// size oneDNN could not build a partition for.
//
// MKL is the right destination: its arm is gated on ne[0] % 64 == 0 with ne[0] in
// [64, 512], which covers 192 (and 64, 128, 256, 320, 384, 448). The sizes TILE lacks
// and MKL also lacks -- 40, 72, 80, 96 -- were already unreachable before this change
// and are not made worse by it; that is a separate gap in the chooser, not this one.
static inline bool ggml_sycl_fattn_tile_handles_head_size(const int64_t h) {
    return h == 40 || h == 64 || h == 72 || h == 80 || h == 96 ||
           h == 112 || h == 128 || h == 256 || h == 512 || h == 576;
}

// Minimum query length treated as prefill. 32 is the historical default and is kept, and
// it stays an INHERITANCE, not a result: the gate that admits oneDNN IS this floor, so
// at decode width (n_q = 1, or 1 + draft = 5 with --spec-draft-n-max 4) the predicate
// is false before anything else is consulted and no oneDNN-at-decode number exists or
// can. What 32 WAS is a value the shipped knob could not move at all: both width gates
// of ggml_sycl_flash_attn_ext_onednn_supported() carried their own copy of it, and the
// dequant branch's `Q->ne[1] < 32` returned before this read was ever reached, so a
// GGML_SYCL_FA_ONEDNN_MIN_Q sweep could not touch quantised KV. Resolved once below.
#define GGML_SYCL_FA_ONEDNN_MIN_Q_DEFAULT 32

// [[maybe_unused]] because this file-static sits ABOVE the `#if !GGML_SYCL_DNNL` split,
// so a GGML_SYCL_DNNL=0 build compiles it with no caller at all. The build-wide
// -Wno-unused-function is not a substitute: it lives inside `if (GGML_ALL_WARNINGS)`
// (ggml/src/CMakeLists.txt:37-39) and the campaign sets no warning options, so the
// suppression is not in effect under the campaign's own build. The attribute is what
// makes this clean under any warning configuration, not just the one that sets the flag.
[[maybe_unused]] static int ggml_sycl_fa_onednn_min_q(bool is_kv_rows) {
    struct min_q_cfg {
        int  val;
        bool explicit_env;
    };
    static const min_q_cfg cfg = [] () {
        const bool has_env = std::getenv("GGML_SYCL_FA_ONEDNN_MIN_Q") != nullptr;
        const int v = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_MIN_Q",
                                        GGML_SYCL_FA_ONEDNN_MIN_Q_DEFAULT);
        // ggml_sycl_get_env parses " %u" into an unsigned and returns (int) n, so
        // strtoul semantics apply at both ends: a leading sign is accepted (MIN_Q=-1)
        // and anything >= 2^31 wraps (MIN_Q=4294967295 -> -1). Either way min_q comes
        // back negative, `Q->ne[1] < min_q` becomes vacuously false at BOTH width gates,
        // and the floor this knob exists to expose is silently deleted -- oneDNN is then
        // selected at every query width on quantised KV, with nothing logged. The
        // parser's bounds do not protect its callers, so the clamp is done here: a
        // minimum has domain [0, +inf), and a value outside it is a typo, not a setting.
        const int resolved = v >= 0 ? v : GGML_SYCL_FA_ONEDNN_MIN_Q_DEFAULT;
        // Reported once per process, on the first FA dispatch, in the two-space
        // "  GGML_SYCL_<NAME>: <n>" form every knob echo in this backend already uses
        // (the adjacent FA_ONEDNN_MAX_KV one, in ggml_check_sycl() at ggml-sycl.cpp:495).
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN_MIN_Q: %d%s\n", resolved,
                      resolved != v ? " (rejected: outside [0, INT_MAX), using the default)" : "");
        return min_q_cfg{ resolved, has_env && v >= 0 };
    } ();
    // Qwen4 QSA prefill groups 8 queries per row-list slice (Q->ne[1] == 8): allow chunked oneDNN SDPA
    // at width >= 8 when kv_rows is present unless GGML_SYCL_FA_ONEDNN_MIN_Q is explicitly overridden.
    return (is_kv_rows && !cfg.explicit_env) ? std::min(cfg.val, 8) : cfg.val;
}

bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V) {
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    auto bindable = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(sycl::half) && t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 && t->nb[3] % sizeof(sycl::half) == 0;
    };
    return bindable(K) && bindable(V);
}

int64_t ggml_sycl_fattn_onednn_chunk_slices(const ggml_tensor * dst) {
    const ggml_tensor * kv_rows = dst->src[5];
    if (!kv_rows) {
        return std::max<int64_t>(1, dst->src[0]->ne[3]);
    }
    const int64_t n_slices = kv_rows->ne[1];
    const int64_t n_kv     = kv_rows->ne[0];
    const ggml_tensor * K  = dst->src[1];
    const ggml_tensor * V  = dst->src[2];
    const int64_t Hkv      = std::max(K->ne[2], V->ne[2]);
    const int64_t d        = K->ne[0];
    const size_t  per_slice = (size_t) std::max<int64_t>(1, d * n_kv * Hkv);
    constexpr size_t max_halves_per_kv = (80ULL * 1024ULL * 1024ULL) / sizeof(sycl::half);
    return std::max<int64_t>(1, std::min<int64_t>(n_slices, (int64_t) (max_halves_per_kv / per_slice)));
}

#if GGML_SYCL_DNNL
// per device: set once a oneDNN SDPA execute throws, so dispatch stops picking oneDNN there
static std::atomic<bool> g_ggml_sycl_fa_onednn_failed[GGML_SYCL_MAX_DEVICES] = {};
#endif

bool ggml_sycl_flash_attn_ext_onednn_failed(int device) {
#if GGML_SYCL_DNNL
    return g_ggml_sycl_fa_onednn_failed[device].load(std::memory_order_relaxed);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit, int device) {
#if !GGML_SYCL_DNNL
    GGML_UNUSED(dst);
    GGML_UNUSED(use_shape_limit);
    GGML_UNUSED(device);
    return false;
#else
    if (!g_ggml_sycl_fa_onednn) {
        return false;
    }
    const int dev = device < 0 ? ggml_sycl_get_device() : device;
    // without a fused SDPA kernel oneDNN falls back to the same matmul, so reuse the check
    if (!ggml_sycl_dnnl_has_optimized_gemm(dev)) {
        return false;
    }
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    // One resolution of the query-width floor, read once, ahead of every width gate.
    const int min_q = ggml_sycl_fa_onednn_min_q(kv_rows != nullptr);

    // F16 KV: native SDPA at any KV length.
    // Non-F16 (or mixed F16 + non-F16): dequant/convert each tensor independently
    // to dense F16 at prefill lengths. Only the standard quantized KV cache types
    // (Q4_0-Q8_0), F16, and F32 are accepted because their fp16 staging is verified.
    // BF16 and IQ* are excluded: BF16 needs a strided conversion kernel that does not
    // exist yet; IQ types are model-weight-only quants with no dequant registration
    // and are never used as KV caches.
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        auto kv_type_ok = [](ggml_type t) {
            return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 ||
                   t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
                   t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0;
        };
        if (!kv_type_ok(K->type) || !kv_type_ok(V->type)) {
            return false;
        }
        // The KV-depth floor of 1024 is a separate, un-knobbed threshold and is
        // deliberately left alone here. Query width is NOT re-tested here either: this
        // branch's shape limit is depth only, and the single `Q->ne[1] < min_q` gate in
        // the common tail below covers BOTH branches. Testing the same floor at two
        // sites is the drift this patch exists to remove, not a second safety net.
        if (use_shape_limit && n_kv < 1024) {
            return false;
        }
        for (const ggml_tensor * t : {K, V}) {
            if (t->type == GGML_TYPE_F16 &&
                (t->nb[0] != sizeof(sycl::half) || t->nb[1] % (t->ne[0] * 2) != 0 ||
                 t->nb[2] % sizeof(sycl::half) != 0 || t->nb[3] % sizeof(sycl::half) != 0)) {
                return false;
            }
            if (t->type == GGML_TYPE_F32 &&
                (t->nb[0] != sizeof(float) || t->nb[1] % sizeof(float) != 0 ||
                 t->nb[2] % sizeof(float) != 0 || t->nb[3] % sizeof(float) != 0)) {
                return false;
            }
            if (ggml_is_quantized(t->type)) {
                // dequantize_block_nc indexes in whole blocks, so a byte stride that
                // is not a whole number of them cannot be represented: s0x = nb/ts
                // would truncate and the kernel would read the tensor with strides it
                // does not have. Decline rather than divide it away.
                const size_t ts = ggml_type_size(t->type);
                if (t->nb[0] != ts || t->nb[1] % ts || t->nb[2] % ts || t->nb[3] % ts) {
                    return false;
                }
            }
        }
    }
    if (kv_rows) {
        if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[1] != Q->ne[3] || K->ne[3] != 1 || V->ne[3] != 1 || n_kv < 1 ||
            !ggml_sycl_kv_rows_to_fp16_supported(K->type) || !ggml_sycl_kv_rows_to_fp16_supported(V->type)) {
            return false;
        }
    } else if (Q->ne[3] < 1 || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    // Optional KV-length ceiling (GGML_SYCL_FA_ONEDNN_MAX_KV, 0 = unlimited). Escape hatch:
    // very long sequences make the fused SDPA slow enough to risk the xe driver watchdog on
    // some stacks; past the cap we fall back to the native FA kernel instead.
    if (g_ggml_sycl_fa_onednn_max_kv > 0 && n_kv > g_ggml_sycl_fa_onednn_max_kv) {
        return false;
    }
    // gate for the following cases
    // 1. the mask is optional: without one the SDPA graph has no Add node (e.g. vision encoders)
    // 2. types other than f16 need different logical_tensor declaration
    // 3. the mask must be an explicit [n_kv, q, 1, 1|mb] f16 matrix, or the implicit-causal
    //    sentinel ([1, n_past+1], ne[0] == 1) when kv_rows is absent.
    // 4. sinks: excludes attention sink (Xiao et al., 2024) that can't be modeled by oneDNN graph
    const bool causal = mask && mask->ne[0] == 1;
    static int implicit_enable = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_IMPLICIT_CAUSAL", 1);
    if (causal && (!implicit_enable || kv_rows != nullptr)) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 ||
                 (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
                 mask->nb[0] != sizeof(sycl::half) || mask->nb[1] % sizeof(sycl::half) != 0 ||
                 mask->nb[3] % sizeof(sycl::half) != 0)) {
        return false;
    }
    if (mask && !causal && (mask->ne[0] < n_kv || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    if (sinks) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // K and V must share head_dim and Hkv: the SDPA graph uses a single `d` and `Hkv` for both.
    const int64_t d = K->ne[0];
    if (V->ne[0] != d || K->ne[2] == 0 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Prefill only -- the ONE place the query-width floor is applied, for the dequant
    // branch above as well as the native-F16 one. The two branches used to answer one
    // env knob with two literals (this one and the dequant branch's own `Q->ne[1] < 32`),
    // so only the F16 half of any sweep could move. Since this gate precedes the
    // predicate's only `return true`, `_supported() == true` implies Q->ne[1] >= min_q
    // by construction -- which is what lets fattn.cpp drop its copy of the floor.
    if (use_shape_limit && Q->ne[1] < min_q) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_DNNL

#include "dnnl-ctx.hpp"
#include "dnnl_version.h"
#include "oneapi/dnnl/dnnl_graph.hpp"   // graph API lives only under oneapi/dnnl/, not at the include root

using namespace dnnl;
using namespace dnnl::graph;

struct sdpa_partition {
    dnnl::graph::compiled_partition          cp;
    std::vector<dnnl::graph::logical_tensor> ins;
    dnnl::graph::logical_tensor              out;
    size_t id_q = 0, id_k = 0, id_v = 0, id_scale = 0, id_mask = 0, id_kvlen = 0, id_qlen = 0, id_ninf = 0;
    // implicit-causal offset scalars, owned here so the host pointers handed to
    // tensor::make_scalar_tensor outlive the in-flight execute.
    int32_t kvlen_val = 0, qlen_val = 0;
    float   ninf_val  = -INFINITY;
    dnnl::graph::logical_tensor lt_kvlen, lt_qlen, lt_ninf;   // original lts: partition ports drop the host_scalar property
    bool   has_mask = false;
    bool   unfused  = false;   // compiled without oneDNN's fused SDPA kernel
    bool   ok = false;
};

struct ggml_sycl_sdpa_cache {
    std::unordered_map<std::string, sdpa_partition> partitions;
    // head sizes whose SDPA graph oneDNN compiled without its fused kernel
    std::unordered_set<int64_t> unfused;
};

void ggml_sycl_sdpa_cache_deleter::operator()(ggml_sycl_sdpa_cache * p) const {
    delete p;
}

void ggml_sycl_dnnl_ctx_deleter::operator()(ggml_sycl_dnnl_ctx * p) const {
    delete p;
}

ggml_sycl_dnnl_ctx & ggml_backend_sycl_context::dnnl() {
    if (!dnnl_ctx) {
        dnnl_ctx.reset(new ggml_sycl_dnnl_ctx);
    }
    return *dnnl_ctx;
}

// strided src (f16 or f32) -> contiguous f16 [ne0,ne1,ne2,ne3] (ne0 innermost). nb* are BYTE strides.
template <typename src_t>
static void cont_to_f16_sycl(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, dpct::queue_ptr stream) {
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t i0 = i % ne0; i /= ne0;
        const int64_t i1 = i % ne1; i /= ne1;
        const int64_t i2 = i % ne2; const int64_t i3 = i / ne2;
        const src_t * p = (const src_t *) (src + i1 * nb1 + i2 * nb2 + i3 * nb3) + i0;
        dst[gid] = (sycl::half) (*p);
    });
}

// oneDNN SDPA out (f16 contiguous [mb,H,q,d]) -> ggml dst (f32 [head_dim,H,n_tok,mb], contiguous).
static void permute_sdpa_out_sycl(const sycl::half * out, float * dst,
        int64_t mb, int64_t H, int64_t q, int64_t d, dpct::queue_ptr stream) {
    const int64_t n = mb * H * q * d;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t e = i % d; i /= d;
        const int64_t t = i % q; i /= q;
        const int64_t h = i % H; const int64_t b = i / H;
        dst[e + h * d + t * d * H + b * d * H * q] = (float) out[gid];
    });
}

#if DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR < 14
// oneDNN < 3.14 keys its SDPA kernel cache on uninitialised stack bytes, so an equal problem can recompile (~1 s).
// Fixed by https://github.com/uxlfoundation/oneDNN/pull/5656; remove once the minimum oneDNN is 3.14.
__attribute__((noinline)) static void ggml_sycl_dnnl_clear_stack() {
    volatile unsigned char buf[64 * 1024];   // 2x the smallest size measured to work
    for (size_t i = sizeof(buf); i > 0; --i) {
        buf[i - 1] = 0;
    }
}
#endif

// Build + compile the contiguous-input GQA SDPA graph (MatMul->Divide->[Add]->SoftMax->MatMul), f32 out.
// The Add node is only present with an explicit mask; the implicit-causal form replaces it with a Select chain.
// Mirrors the hardware-verified scratch/onednn_sdpa_probe.cpp build_gqa (partitions=1, sdp_primitive_kernel_t).
// WHAT THIS PARTITION CAN POSSIBLY REACH. Prefill FA has been carried in this
// ledger as "~45% of the 138 TFLOP/s real-data ceiling" -- 197.9 TFLOP in 3.34 s = 59
// TFLOP/s at d32768, the single largest item in the backlog. That denominator is wrong.
// 138 was measured on k=5120/17408 GEMMs; flash attention tiles over keys, so the GEMMs
// INSIDE this partition are small-k: bmm1 is m=ubatch, k=d(=256), n=key_tile and bmm2 is
// m=ubatch, k=key_tile, n=d. A standalone oneDNN f16 matmul sweep at exactly those
// shapes (B=24, m=2048, entropy-filled, two rounds agreeing to <1%):
//
//   key tile   bmm1 TFLOP/s   bmm2 TFLOP/s        control          TFLOP/s
//      128         44.5           43.5            k=5120            136.5
//      256         55.4           55.5            k=17408           143.8
//      512         70.0           77.5
//     1024         87.5           94.4
//     2048         87.5          104.6
//
// The controls reproduce the 138 figure, so the sweep is calibrated. At a 256-key tile
// oneDNN's own bare GEMM pair does 55.4 TFLOP/s -- and this fused partition measures 59
// in production, i.e. it is already FASTER than the sum of its parts while additionally
// doing the softmax. There is nothing to win by reimplementing it: a hand-written XMX
// kernel would be competing with 55, not with 138.
//
// The ONLY remaining lever is the internal key tile, and the curve above prices it
// exactly: 256 -> 512 is worth ~1.3x, 256 -> 1024 ~1.6x, 256 -> 2048 ~1.8x. oneDNN
// chooses that blocking itself and the public graph API does not expose it, so this is
// not actionable from here today. If a future oneDNN exposes SDPA blocking, the number
// to beat is 59 TFLOP/s and the target is ~105.
static sdpa_partition build_sdpa(const engine & eng, int mb, int H, int Hkv, int q, int seq, int d, bool has_mask,
                                 bool mask_has_batch, const std::array<int64_t, 5> & k_str,
                                 const std::array<int64_t, 5> & v_str, const std::array<int64_t, 5> & m_str,
                                 bool implicit_causal) try {
    using ltype = logical_tensor::layout_type;
    using ptype = logical_tensor::property_type;
    using dt    = logical_tensor::data_type;
    using ldims = logical_tensor::dims;
    const dt    fi = dt::f32, t = dt::f16;
    const int   rep = H / Hkv;
    const int   m_mb = mask_has_batch ? mb : 1;
    const ldims q_sz = {mb, Hkv, rep, q, d}, kv_sz = {mb, Hkv, 1, seq, d}, s_sz = {mb, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, msk = {m_mb, 1, 1, q, seq}, o_sz = {mb, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end()), m_st(m_str.begin(), m_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query  = logical_tensor(id++, t,  q_sz, ltype::strided);
    auto key    = logical_tensor(id++, t,  kv_sz, k_st);
    auto score  = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1   = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    auto scale  = logical_tensor(id++, t,  sc,   ltype::strided);
    auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto sdiv   = op(id++, op::kind::Divide, "scale_div");     // score / (1/kq_scale) == score * kq_scale
    sdiv.add_inputs({score, scale}); sdiv.add_outputs({scaled});

    // The mask stage. Two forms, both keep the graph in exactly one supported partition.
    //
    // Explicit additive mask (production default): the [q, seq] f16 mask tensor is uploaded
    // and added to the scaled scores. What it costs. Ablated in-tree by dropping this Add
    // node from the graph (wrong numerics, pure cost probe), production flags, two rounds:
    //
    //             with mask            without           delta
    //   pp4096   1514.92 / 1504.12   1520.66 / 1513.32   +0.5%
    //   pp16384  1430.04 / 1424.94   1445.25 / 1442.13   +1.1%
    //   pp32768  1316.68 / 1313.72   1346.47 / 1344.81   +2.3%
    //
    // Monotone in depth, as it must be: FA is the only O(N^2) row here, so its share -- and
    // the mask's with it -- keeps growing. At the 87k prompts production actually serves,
    // FA's share is roughly 2.1x its d32768 value, putting the mask near 4.8% of prefill,
    // and prefill is ~80% of wall time on a long-prompt request.
    //
    // Implicit bottom-right aligned causal mask (mask->ne[0] == 1 sentinel form,
    // GGML_SYCL_FA_IMPLICIT_CAUSAL=1): the mask is generated in-kernel from the canonical fusible
    // GenIndex -> Add(kv_len) -> Subtract(q_len) -> GreaterEqual -> Select chain oneDNN
    // documents for bottom-right aligned causal SDPA (dev_guide_graph_sdpa). The condition
    // is col <= row + kv_len - q_len with two s32 host scalars, and the Select folds the
    // -inf application into the mask construction, so the explicit Add node and the
    // materialized [q, seq] mask both disappear. Checked directly against this toolkit's
    // oneDNN at the production shape (H24 Hkv4 q2048 seq32768 d256), counting partitions
    // from get_partitions(), exec-verified against a host softmax reference (max dev
    // 1.2e-2 = f16 rounding):
    //
    //   explicit mask (this code)          1 partition, supported
    //   implicit causal, WITH offset       1 partition, supported
    //
    // (An earlier note here claimed the offset form yields 8 partitions; that was measured
    // with an f32-index formulation and is overtaken by the documented s32 + double-scalar
    // form above.)
    // without a mask the scaled scores feed the softmax directly
    logical_tensor smax_in = scaled;
    // The mask ops are declared here (not in the branches) because the graph is assembled
    // below, after both MatMuls; branch-scoped op objects would be out of scope by then.
    std::optional<op> gen_row, add_off, sub_off, gen_col, ge, sel, madd;
    if (implicit_causal) {
        smax_in = logical_tensor(id++, fi, s_sz, ltype::strided);

        auto index_row = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        gen_row.emplace(id++, op::kind::GenIndex, "gen_row");
        gen_row->set_attr<int64_t>(op::attr::axis, -2);          // row (q) index from the score shape
        gen_row->add_inputs({scaled}); gen_row->add_outputs({index_row});

        auto kv_len   = logical_tensor(id++, dt::s32, 0, ltype::strided, ptype::host_scalar);
        auto row_add  = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        add_off.emplace(id++, op::kind::Add, "add_off");
        add_off->add_inputs({index_row, kv_len}); add_off->add_outputs({row_add});

        auto q_len    = logical_tensor(id++, dt::s32, 0, ltype::strided, ptype::host_scalar);
        auto row_sub  = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        sub_off.emplace(id++, op::kind::Subtract, "sub_off");
        sub_off->add_inputs({row_add, q_len}); sub_off->add_outputs({row_sub});

        auto index_col = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        gen_col.emplace(id++, op::kind::GenIndex, "gen_col");
        gen_col->set_attr<int64_t>(op::attr::axis, -1);          // col (seq) index from the score shape
        gen_col->add_inputs({scaled}); gen_col->add_outputs({index_col});

        auto ge_out = logical_tensor(id++, dt::boolean, s_sz, ltype::strided);
        ge.emplace(id++, op::kind::GreaterEqual, "ge");
        ge->add_inputs({row_sub, index_col}); ge->add_outputs({ge_out});

        auto ninf   = logical_tensor(id++, fi, 0, ltype::strided, ptype::host_scalar);
        sel.emplace(id++, op::kind::Select, "mask_select");
        sel->add_inputs({ge_out, scaled, ninf}); sel->add_outputs({smax_in});

        E.id_kvlen = kv_len.get_id(); E.id_qlen = q_len.get_id(); E.id_ninf = ninf.get_id();
        E.lt_kvlen = kv_len; E.lt_qlen = q_len; E.lt_ninf = ninf;
        E.kvlen_val = (int32_t) seq; E.qlen_val = (int32_t) q; E.ninf_val = -INFINITY;
    } else if (has_mask) {
        auto mask = logical_tensor(id++, t,  msk,  m_st);
        smax_in   = logical_tensor(id++, fi, s_sz, ltype::strided);
        madd.emplace(id++, op::kind::Add, "mask_add");
        madd->add_inputs({scaled, mask}); madd->add_outputs({smax_in});
        E.id_mask = mask.get_id();
    }

    auto probs  = logical_tensor(id++, t,  s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({smax_in}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t,  kv_sz, v_st);
    // f16 output is REQUIRED to hit sdp_primitive_kernel_t (the systolic micro-kernel); an f32 output
    // falls to larger_partition_kernel_t which materializes N^2 (confirmed: scratch/onednn_sdpa_kernel_probe.cpp).
    // converted to the f32 ggml dst in the permute below.
    auto output = logical_tensor(id++, t,  o_sz, ltype::strided);   // f16 contiguous [mb,Hkv,rep,q,d]
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    dnnl::graph::graph g(eng.get_kind());
    g.add_op(bmm1); g.add_op(sdiv);
    if (implicit_causal) {
        g.add_op(*gen_row); g.add_op(*add_off); g.add_op(*sub_off);
        g.add_op(*gen_col); g.add_op(*ge); g.add_op(*sel);
    } else if (madd) {
        g.add_op(*madd);
    }
    g.add_op(smax); g.add_op(bmm2);
    g.finalize();

    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        GGML_LOG_WARN("%s: oneDNN did not fuse the SDPA graph; falling back to TILE kernel\n", __func__);
        return E;   // ok stays false -> caller falls back to TILE
    }
    E.ins      = parts[0].get_input_ports();
    E.out      = parts[0].get_output_ports()[0];
#if DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR < 14
    ggml_sycl_dnnl_clear_stack();
#endif
    E.cp       = parts[0].compile(E.ins, {E.out}, eng);
#if DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR >= 13)
    // the fused kernel needs no scratchpad; without it (e.g. the OpenCL driver cannot build oneDNN's microkernels)
    // oneDNN runs the graph as separate primitives that keep the f32 scores [H, q, seq] in the scratchpad
    const size_t scratch = E.cp.get_scratchpad_logical_tensor().get_mem_size();
    E.unfused = scratch >= (size_t) H * q * seq * sizeof(float);
    static std::atomic<bool> warned{ false };
    if (E.unfused && !warned.exchange(true)) {
        GGML_LOG_WARN("%s: oneDNN compiled the SDPA graph without its fused kernel (%zu KiB of scratchpad at q=%d seq=%d)%s\n",
                      __func__, scratch >> 10, q, seq, g_ggml_sycl_enable_mkl_fa ? "; the MKL kernel runs the shapes it supports" : "");
    }
#endif
    E.out      = E.cp.query_logical_tensor(E.out.get_id());
    // E.id_mask and the causal scalar ids were captured when the mask stage was built.
    E.id_q     = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale = scale.get_id();
    E.has_mask = has_mask && !implicit_causal;
    E.ok       = true;
    return E;
}
catch (const std::exception & e) {
    // compile() can reject a stride set the partitioner never inspects; memoise the failure so the
    // fallback costs one build rather than one per call.
    GGML_LOG_WARN("%s: oneDNN SDPA partition build failed (%s); falling back to TILE kernel\n", __func__, e.what());
    return {};
}

struct onednn_kv_rows_chunk {
    ggml_tensor K_g;
    ggml_tensor V_g;
    ggml_tensor Q_g;
    ggml_tensor mask_g;
    ggml_tensor dst_g;

    onednn_kv_rows_chunk(const ggml_tensor * dst, sycl::half * K_ptr, sycl::half * V_ptr,
                         int64_t s0, int64_t mb_chunk, int64_t seq, int64_t Hkv, int64_t d) {
        const ggml_tensor * Q    = dst->src[0];
        const ggml_tensor * mask = dst->src[3];
        const size_t        row_bytes = (size_t) d * sizeof(sycl::half);

        K_g = *dst->src[1];
        K_g.type      = GGML_TYPE_F16;
        K_g.data      = K_ptr;
        K_g.ne[1]     = seq;
        K_g.ne[3]     = mb_chunk;
        K_g.nb[0]     = sizeof(sycl::half);
        K_g.nb[1]     = row_bytes;
        K_g.nb[2]     = (size_t) seq * row_bytes;
        K_g.nb[3]     = (size_t) Hkv * seq * row_bytes;
        K_g.view_src  = nullptr;
        K_g.view_offs = 0;

        V_g = *dst->src[2];
        V_g.type      = GGML_TYPE_F16;
        V_g.data      = V_ptr;
        V_g.ne[1]     = seq;
        V_g.ne[3]     = mb_chunk;
        V_g.nb[0]     = sizeof(sycl::half);
        V_g.nb[1]     = row_bytes;
        V_g.nb[2]     = (size_t) seq * row_bytes;
        V_g.nb[3]     = (size_t) Hkv * seq * row_bytes;
        V_g.view_src  = nullptr;
        V_g.view_offs = 0;

        Q_g = *Q;
        Q_g.data      = (char *) Q->data + (size_t) s0 * Q->nb[3];
        Q_g.ne[3]     = mb_chunk;
        Q_g.view_src  = nullptr;
        Q_g.view_offs = 0;

        if (mask) {
            mask_g = *mask;
            if (mask->ne[3] > 1) {
                mask_g.data  = (char *) mask->data + (size_t) s0 * mask->nb[3];
                mask_g.ne[3] = mb_chunk;
            }
            mask_g.view_src  = nullptr;
            mask_g.view_offs = 0;
        }

        dst_g = *dst;
        dst_g.data      = (char *) dst->data + (size_t) s0 * dst->nb[3];
        dst_g.ne[3]     = mb_chunk;
        dst_g.view_src  = nullptr;
        dst_g.view_offs = 0;
        dst_g.src[0]    = &Q_g;
        dst_g.src[1]    = &K_g;
        dst_g.src[2]    = &V_g;
        dst_g.src[3]    = mask ? &mask_g : nullptr;
        dst_g.src[5]    = nullptr;
    }
};

static void onednn_kv_rows_dispatch_fallback(ggml_backend_sycl_context & ctx, onednn_kv_rows_chunk & chunk, bool use_mkl) {
    if (use_mkl) {
        ggml_sycl_flash_attn_ext_mkl(ctx, &chunk.dst_g);
    } else {
        ggml_sycl_flash_attn_ext_tile(ctx, &chunk.dst_g);
    }
}

// false: the node belongs to MKL without kv_rows, which runs outside the try
static bool ggml_sycl_flash_attn_ext_onednn_run(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const int64_t d            = K->ne[0];   // head_dim
    const int64_t seq          = kv_rows ? kv_rows->ne[0] : K->ne[1];   // n_kv
    const int64_t Hkv          = K->ne[2];   // n_head_kv
    const int64_t H            = Q->ne[2];   // n_head
    const int64_t q            = Q->ne[1];   // n_tok
    const int64_t total_slices = Q->ne[3];
    const int64_t chunk_slices = ggml_sycl_fattn_onednn_chunk_slices(dst);

    // implicit causal: the [1, n_past+1] sentinel mask (ne[0] == 1) selects the bottom-right
    // aligned causal graph; n_past rides in ne[1]-1 because K->ne[1] is FATTN_KQ_STRIDE-padded.
    const bool causal = mask && mask->ne[0] == 1;
    const int64_t n_past = causal ? (int64_t) (mask->ne[1] - 1) : 0;

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    auto & dnnl_ctx = ctx.dnnl();
    if (!dnnl_ctx.sdpa_cache) {
        dnnl_ctx.sdpa_cache.reset(new ggml_sycl_sdpa_cache);
    }
    auto & sdpa_cache = *dnnl_ctx.sdpa_cache;
    dnnl::engine    eng    = dnnl_ctx.engine_dnnl(stream);
    dnnl::stream    strm   = dnnl_ctx.stream_dnnl(stream);

    auto mkl_instead = [&](const ggml_tensor * chk) {
        return ggml_sycl_flash_attn_ext_mkl_supported(chk) &&
               stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording;
    };
    if (!kv_rows && sdpa_cache.unfused.count(d) && mkl_instead(dst)) {
        return false;
    }

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const bool same_kv_view = V_is_K_view && V->type == K->type &&
        V->ne[0] == K->ne[0] && V->ne[1] == K->ne[1] && V->ne[2] == K->ne[2] &&
        V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && V->nb[3] == K->nb[3];

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(ctx.device, dst);

    std::optional<ggml_sycl_pool_alloc<sycl::half>> Qf_pool;
    sycl::half * Qf_ptr = (sycl::half *) extra.Q_buffer_ptr;
    if (!Qf_ptr) {
        Qf_pool.emplace(ctx.pool(), (size_t) chunk_slices * H * q * d);
        Qf_ptr = Qf_pool->get();
    }

    std::optional<ggml_sycl_pool_alloc<sycl::half>> Kf_pool;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Vf_pool;
    auto stage_k = [&](size_t n) {
        if (extra.K_buffer_ptr && extra.K_buffer_halves >= n) { return (sycl::half *) extra.K_buffer_ptr; }
        if (!Kf_pool) { Kf_pool.emplace(ctx.pool(), n); }
        return Kf_pool->get();
    };
    auto stage_v = [&](size_t n) {
        if (extra.V_buffer_ptr && extra.V_buffer_halves >= n) { return (sycl::half *) extra.V_buffer_ptr; }
        if (!Vf_pool) { Vf_pool.emplace(ctx.pool(), n); }
        return Vf_pool->get();
    };

    const sycl::half scale_h = (sycl::half) (1.0f / kq_scale);
    std::optional<ggml_sycl_pool_alloc<sycl::half>> scbuf;
    sycl::half * scale_dev = (sycl::half *) extra.scale_buffer_ptr;
    if (!scale_dev) {
        scbuf.emplace(ctx.pool(), 1);
        scale_dev = scbuf->get();
    }
    stream->single_task([=]() { *scale_dev = scale_h; });

    std::optional<ggml_sycl_pool_alloc<sycl::half>> outf_pool;
    sycl::half * outf_ptr = (sycl::half *) extra.out_buffer_ptr;
    if (!outf_ptr) {
        outf_pool.emplace(ctx.pool(), (size_t) chunk_slices * H * q * d);
        outf_ptr = outf_pool->get();
    }

    auto elem_strides = [](const ggml_tensor * t) {
        const int64_t s1 = (int64_t) (t->nb[1] / t->nb[0]);
        const int64_t s2 = (int64_t) (t->nb[2] / t->nb[0]);
        const int64_t s3 = (int64_t) (t->nb[3] / t->nb[0]);
        return std::array<int64_t, 5>{ s3, s2, s2, s1, 1 };
    };

    const int kseg = kv_rows && (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0 || K->type == GGML_TYPE_Q5_1)
                   ? ggml_sycl_kv_reorder_seg(K) : 0;
    const int vseg = kv_rows && (V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_Q4_0 || V->type == GGML_TYPE_Q5_1)
                   ? ggml_sycl_kv_reorder_seg(V) : 0;
    const bool binds_kv = !kv_rows && ggml_sycl_fattn_onednn_binds_kv(K, V);
    const bool has_mask = mask != nullptr;
    const bool mask_has_batch = has_mask && !causal && mask->ne[3] > 1;
    const int64_t m_s1 = (has_mask && !causal) ? (int64_t) (mask->nb[1] / sizeof(sycl::half)) : seq;
    const int64_t m_s3 = mask_has_batch ? (int64_t) (mask->nb[3] / sizeof(sycl::half)) : (q * m_s1);
    const std::array<int64_t, 5> m_str{ m_s3, m_s3, m_s3, m_s1, 1 };

    const size_t max_kv_chunk = (size_t) chunk_slices * Hkv * seq * d;

    for (int64_t s0 = 0; s0 < total_slices; s0 += chunk_slices) {
        const int64_t mb = std::min<int64_t>(chunk_slices, total_slices - s0);

        sycl::half * K_ptr = nullptr;
        sycl::half * V_ptr = nullptr;
        std::array<int64_t, 5> k_str{ Hkv * seq * d, seq * d, seq * d, d, 1 };
        std::array<int64_t, 5> v_str = k_str;

        if (kv_rows) {
            K_ptr = stage_k(max_kv_chunk);
            ggml_sycl_kv_rows_to_fp16(K, (const int32_t *) kv_rows->data, K_ptr, seq, total_slices, s0, mb, kseg, stream);
            if (same_kv_view) {
                V_ptr = K_ptr;
            } else {
                V_ptr = stage_v(max_kv_chunk);
                ggml_sycl_kv_rows_to_fp16(V, (const int32_t *) kv_rows->data, V_ptr, seq, total_slices, s0, mb, vseg, stream);
            }
        } else if (binds_kv) {
            K_ptr = (sycl::half *) ((const char *) K->data + (size_t) s0 * K->nb[3]);
            V_ptr = (sycl::half *) ((const char *) V->data + (size_t) s0 * V->nb[3]);
            k_str = elem_strides(K);
            v_str = elem_strides(V);
        } else {
            auto stage_kv_to_f16 = [&](const ggml_tensor * T, auto && stage_fn) -> sycl::half * {
                if (T->type == GGML_TYPE_F16) {
                    sycl::half * ptr = stage_fn((size_t) mb * Hkv * seq * d);
                    cont_to_f16_sycl<sycl::half>((const char *) T->data + (size_t) s0 * T->nb[3], ptr, d, seq, Hkv, mb,
                                                 T->nb[1], T->nb[2], T->nb[3], stream);
                    return ptr;
                }
                sycl::half * ptr = stage_fn((size_t) ggml_nelements(T));
                if (ggml_is_quantized(T->type)) {
                    const char * data      = (const char *) T->data;
                    const bool   non_dense = ((int64_t) T->ne[1] * T->nb[1] != T->nb[2]) && T->ne[2] > 1;
                    const int    seg = (T->type == GGML_TYPE_Q8_0 || T->type == GGML_TYPE_Q4_0 ||
                                        T->type == GGML_TYPE_Q5_1) ? ggml_sycl_kv_reorder_seg(T) : 0;
                    if (seg > 0 && ggml_is_contiguously_allocated(T) && !non_dense) {
                        ggml_sycl_reordered_to_fp16(T->type, data, ptr, ggml_nelements(T), seg, stream);
                    } else if (seg > 0) {
                        ggml_sycl_reordered_to_fp16_nc(T->type, data, ptr, T->ne[0], T->ne[1], T->ne[2],
                                                       T->ne[3], T->nb[1], T->nb[2], T->nb[3], seg, stream);
                    } else if (ggml_is_contiguously_allocated(T) && !non_dense) {
                        to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(T->type, dst);
                        to_fp16(data, ptr, ggml_nelements(T), stream);
                    } else {
                        const size_t      ts      = ggml_type_size(T->type);
                        to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(T->type);
                        to_fp16(data, ptr,
                                T->ne[0], T->ne[1], T->ne[2], T->ne[3],
                                (int64_t) T->nb[1] / ts, (int64_t) T->nb[2] / ts, (int64_t) T->nb[3] / ts, stream);
                    }
                } else {
                    cont_to_f16_sycl<float>((const char *) T->data + (size_t) s0 * T->nb[3], ptr,
                                            T->ne[0], T->ne[1], T->ne[2], mb,
                                            T->nb[1], T->nb[2], T->nb[3], stream);
                }
                return ptr;
            };
            K_ptr = stage_kv_to_f16(K, stage_k);
            V_ptr = same_kv_view ? K_ptr : stage_kv_to_f16(V, stage_v);
        }

        const bool recording = stream->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
        const bool mkl_shape_ok = (d >= 64 && d <= 512 && d % 64 == 0 && V->ne[0] == d) ||
                                  (d == 576 && V->ne[0] == 512);
        auto pick_fallback_mkl = [&](const ggml_tensor * chk) {
            return !recording && ((causal && mkl_shape_ok) || !ggml_sycl_fattn_tile_handles_head_size(d) || mkl_instead(chk));
        };

        if (kv_rows && ggml_sycl_flash_attn_ext_onednn_failed(ctx.device)) {
            onednn_kv_rows_chunk chunk(dst, K_ptr, V_ptr, s0, mb, seq, Hkv, d);
            onednn_kv_rows_dispatch_fallback(ctx, chunk, pick_fallback_mkl(&chunk.dst_g));
            continue;
        }

        if (kv_rows && sdpa_cache.unfused.count(d)) {
            onednn_kv_rows_chunk chunk(dst, K_ptr, V_ptr, s0, mb, seq, Hkv, d);
            if (mkl_instead(&chunk.dst_g)) {
                onednn_kv_rows_dispatch_fallback(ctx, chunk, true);
                continue;
            }
        }

        cont_to_f16_sycl<float>((const char *) Q->data + (size_t) s0 * Q->nb[3], Qf_ptr, d, q, H, mb,
                                Q->nb[1], Q->nb[2], Q->nb[3], stream);

        char keyb[320];
        snprintf(keyb, sizeof(keyb), "%lld:%lld:%lld:%lld:%lld:%lld:%d:%d:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%d:%lld",
                 (long long) mb, (long long) H, (long long) Hkv, (long long) q, (long long) seq, (long long) d,
                 (int) has_mask, (int) mask_has_batch, (long long) m_str[0], (long long) m_str[3],
                 (long long) k_str[0], (long long) k_str[1], (long long) k_str[3],
                 (long long) v_str[0], (long long) v_str[1], (long long) v_str[3],
                 (int) causal, (long long) n_past);
        auto it = sdpa_cache.partitions.find(keyb);
        if (it == sdpa_cache.partitions.end()) {
            it = sdpa_cache.partitions.emplace(keyb, build_sdpa(eng, (int) mb, (int) H, (int) Hkv, (int) q, (int) seq, (int) d,
                                                                 has_mask && !causal, mask_has_batch, k_str, v_str, m_str, causal)).first;
        }
        sdpa_partition & E = it->second;
        if (!E.ok) {
            if (kv_rows) {
                onednn_kv_rows_chunk chunk(dst, K_ptr, V_ptr, s0, mb, seq, Hkv, d);
                onednn_kv_rows_dispatch_fallback(ctx, chunk, pick_fallback_mkl(&chunk.dst_g));
                continue;
            }
            if (pick_fallback_mkl(dst)) {
                ggml_sycl_flash_attn_ext_mkl(ctx, dst);
            } else {
                ggml_sycl_flash_attn_ext_tile(ctx, dst);
            }
            return true;
        }
        if (E.unfused) {
            if (q > 16) {
                sdpa_cache.unfused.insert(d);
            }
            if (kv_rows) {
                onednn_kv_rows_chunk chunk(dst, K_ptr, V_ptr, s0, mb, seq, Hkv, d);
                if (mkl_instead(&chunk.dst_g)) {
                    onednn_kv_rows_dispatch_fallback(ctx, chunk, true);
                    continue;
                }
            } else if (mkl_instead(dst)) {
                return false;
            }
        }

        try {
            if (causal) {
                E.kvlen_val = (int32_t) (n_past + q);
                E.qlen_val  = (int32_t) q;
                E.ninf_val  = -INFINITY;
            }

            const void * mask_ptr = (E.has_mask && mask)
                ? (const void *) ((const char *) mask->data + (mask->ne[3] > 1 ? (size_t) s0 * mask->nb[3] : 0))
                : nullptr;
            auto id2ptr = [&](size_t r) -> void * {
                if (r == E.id_q)     return Qf_ptr;
                if (r == E.id_k)     return K_ptr;
                if (r == E.id_v)     return V_ptr;
                if (r == E.id_scale) return scale_dev;
                if (E.has_mask && r == E.id_mask) return const_cast<void *>(mask_ptr);
                return nullptr;
            };
            std::vector<tensor> ti;
            ti.reserve(E.ins.size());
            for (auto & lt : E.ins) {
                const size_t lrid = lt.get_id();
                if (causal && lrid == E.id_kvlen) { ti.emplace_back(tensor::make_scalar_tensor(E.lt_kvlen, &E.kvlen_val)); continue; }
                if (causal && lrid == E.id_qlen)  { ti.emplace_back(tensor::make_scalar_tensor(E.lt_qlen, &E.qlen_val));   continue; }
                if (causal && lrid == E.id_ninf)  { ti.emplace_back(tensor::make_scalar_tensor(E.lt_ninf, &E.ninf_val));   continue; }
                ti.emplace_back(lt, eng, id2ptr(lrid));
            }
            tensor to(E.out, eng, outf_ptr);
            E.cp.execute(strm, ti, {to});
        } catch (const std::exception & e) {
            if (kv_rows) {
                onednn_kv_rows_chunk chunk(dst, K_ptr, V_ptr, s0, mb, seq, Hkv, d);
                const bool use_mkl = pick_fallback_mkl(&chunk.dst_g);
                if (!g_ggml_sycl_fa_onednn_failed[ctx.device].exchange(true)) {
                    GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to %s kernel\n", __func__, e.what(),
                                  use_mkl ? "MKL" : "TILE");
                }
                onednn_kv_rows_dispatch_fallback(ctx, chunk, use_mkl);
                continue;
            }
            const bool use_mkl = pick_fallback_mkl(dst);
            if (!g_ggml_sycl_fa_onednn_failed[ctx.device].exchange(true)) {
                GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to %s kernel\n", __func__, e.what(),
                              use_mkl ? "MKL" : "TILE");
            }
            if (use_mkl) {
                ggml_sycl_flash_attn_ext_mkl(ctx, dst);
            } else {
                ggml_sycl_flash_attn_ext_tile(ctx, dst);
            }
            return true;
        }

        permute_sdpa_out_sycl(outf_ptr, (float *) ((char *) dst->data + (size_t) s0 * dst->nb[3]), mb, H, q, d, stream);
    }

    if (ggml_sycl_info().device_count > 1) {
        stream->wait_and_throw();
    }
    return true;
}

void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (!ggml_sycl_flash_attn_ext_onednn_run(ctx, dst)) {
        ggml_sycl_flash_attn_ext_mkl(ctx, dst);
    }
}

#endif // GGML_SYCL_DNNL
