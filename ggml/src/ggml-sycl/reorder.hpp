#ifndef GGML_SYCL_REORDER_HPP
#define GGML_SYCL_REORDER_HPP

#include <mutex>

#include "common.hpp"

inline const ggml_tensor * ggml_sycl_reorder_root(const ggml_tensor * t) {
    while (t && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

inline ggml_tensor * ggml_sycl_reorder_root(ggml_tensor * t) {
    while (t && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

inline bool ggml_sycl_tensor_is_reordered(const ggml_tensor * t, bool follow_views = false) {
    const ggml_tensor * base = follow_views ? ggml_sycl_reorder_root(t) : t;
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(base ? base->extra : nullptr);
    if (!extra) {
        return false;
    }
    std::lock_guard<std::mutex> lock(extra->reorder_mutex);
    return extra->optimized_feature.reorder.load(std::memory_order_acquire);
}

inline void ggml_sycl_set_reorder_state(ggml_tensor_extra_gpu * extra, bool value) {
    if (!extra) {
        return;
    }
    const bool prev = extra->optimized_feature.reorder.exchange(value, std::memory_order_acq_rel);
    if (prev != value) {
        g_ggml_sycl_reorder_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

bool ggml_sycl_unreorder_device_raw(ggml_type type, uint8_t * data_device, int64_t ne2, size_t nb2,
                                    size_t nbytes, dpct::queue_ptr stream);

void ggml_sycl_unreorder_host_range(const ggml_tensor * base, size_t base_offset, void * dst_host,
                                    size_t size, dpct::queue_ptr stream);

#endif // GGML_SYCL_REORDER_HPP
