#ifndef GGML_SYCL_FUSION_HPP
#define GGML_SYCL_FUSION_HPP

#include <initializer_list>

#include "common.hpp"

// per-graph matcher fires so a matcher whose anchor shape the graph builders stopped producing reads
// as a missing name instead of a silent unfused fallback: GGML_SYCL_FUSION_CENSUS=1 prints one line
// per graph, a fire costs one increment
enum ggml_sycl_fusion_site {
    GGML_SYCL_FUSE_TOPK_MOE,
    GGML_SYCL_FUSE_RMS_NORM_MUL,
    GGML_SYCL_FUSE_RMS_NORM_SCALE,
    GGML_SYCL_FUSE_RMS_NORM_MUL_ADD,
    GGML_SYCL_FUSE_ADD_RMS_NORM_MUL,
    GGML_SYCL_FUSE_ADD_ADD,
    GGML_SYCL_FUSE_UNARY_MUL,
    GGML_SYCL_FUSE_ADD_UNARY_MUL,
    GGML_SYCL_FUSE_ROPE_SET_ROWS,
    GGML_SYCL_FUSE_SSM_CONV_SILU,
    GGML_SYCL_FUSE_CONV_WRITEBACK,
    GGML_SYCL_FUSE_CONV_WINDOW,
    GGML_SYCL_FUSE_CONV_GATHER,
    GGML_SYCL_FUSE_CONV_COLLAPSE,
    GGML_SYCL_FUSE_CONV_PREFILL_FOLD,
    GGML_SYCL_FUSE_CONV_REPLAY_FOLD,
    GGML_SYCL_FUSE_GDN_CACHE,
    GGML_SYCL_FUSE_CPY_BATCH,
    GGML_SYCL_FUSE_GLU,
    GGML_SYCL_FUSE_GLU_EPI,
    GGML_SYCL_FUSE_MMID_GLU,
    GGML_SYCL_FUSE_MUL_MAT_PAIR,
    GGML_SYCL_FUSE_MUL_MAT_DSA,
    GGML_SYCL_FUSE_NE2_FOLD,
    GGML_SYCL_FUSE_F16_MIRROR,
    GGML_SYCL_FUSE_ELIDE_F32,
    GGML_SYCL_FUSE_Q8_EMIT,
    GGML_SYCL_FUSE_SRC1_F16_HIT,
    GGML_SYCL_FUSE_SRC1_Q8_HIT,
    GGML_SYCL_FUSE_DSV4_HC_POST_VEC4,
    GGML_SYCL_FUSE_COUNT
};

void ggml_sycl_record_fusion_fire(ggml_sycl_fusion_site site);

// Backend-side fusability test. `ops` names a candidate op sequence starting at cgraph node
// `node_idx`, and `unary_ops` the GGML_UNARY_OP each GGML_OP_UNARY in `ops` must carry, in
// order; the result is true only if ggml considers that subgraph fusable *and* the SYCL
// kernel which would service it accepts the tensors involved (types, shapes, contiguity).
//
// Lives in its own translation unit because it grows a branch per supported op sequence.
bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops);

// Two independent mat-vecs sharing one activation, folded into a single two-destination
// dispatch. Unlike ggml_sycl_can_fuse this takes the nodes directly: the pair is not a
// contiguous op sequence, so the caller locates the second itself.
bool ggml_sycl_should_fuse_mul_mat_pair(const ggml_tensor * a, const ggml_tensor * b);

// The unequal-shape (grouped/segmented dispatch) form: same quant type + ncols +
// reorder layout required, row counts free. Covers the attention Q/K and GDN
// qkv/gate projection pairs.
bool ggml_sycl_should_fuse_mul_mat_pair_grouped(const ggml_tensor * a, const ggml_tensor * b);

#endif  // GGML_SYCL_FUSION_HPP
