#pragma once

// Policy and state machine for dynamic slot resizing ("ducking" and restoring slots).
// Pure functions and containers: no locks, no clocks, no I/O, so they are unit tested alone.

#include <algorithm>
#include <cstdint>
#include <vector>

struct server_slot_resize_config {
    int32_t n_slots_max         = 1;
    int32_t n_ctx_base          = 0; // initial total context (llama_n_ctx)
    int32_t n_ctx_slot_base     = 0; // initial per-slot context (llama_n_ctx_seq)
    int32_t kv_unified_per_slot = 0; // --kv-unified-per-slot cap, 0 if unset
    int32_t n_ctx_train         = 0; // model training context cap, 0 if unknown
    bool    kv_unified          = false;
    bool    is_enc_dec          = false;
    bool    backend_sampling    = false;
};

struct server_slot_resize_ctx {
    int32_t n_ctx      = 0; // total context to request from llama_init_from_model
    int32_t n_ctx_slot = 0; // expected per-slot context after resize
};

inline int32_t server_slot_resize_pad256(int32_t n) {
    if (n <= 0) {
        return 256;
    }
    return ((n + 255) / 256) * 256;
}

inline bool server_slot_resize_valid_target(const server_slot_resize_config & cfg, int32_t target_slots) {
    if (cfg.n_slots_max < 1) {
        return false;
    }
    if (cfg.is_enc_dec) {
        return target_slots == 1;
    }
    return target_slots >= 1 && target_slots <= cfg.n_slots_max;
}

// Compute the target total context and expected per-slot context for `target_slots`.
// Non-unified mode preserves the per-slot context (n_ctx = target_slots * n_ctx_slot_base).
// Unified mode scales the shared KV pool proportionally (or by kv_unified_per_slot) up to n_ctx_base.
inline server_slot_resize_ctx server_slot_resize_target_ctx(const server_slot_resize_config & cfg, int32_t target_slots) {
    server_slot_resize_ctx out;
    if (!server_slot_resize_valid_target(cfg, target_slots) || cfg.n_ctx_base <= 0) {
        return out;
    }

    if (target_slots == cfg.n_slots_max) {
        out.n_ctx = cfg.n_ctx_base;
    } else if (!cfg.kv_unified) {
        const int32_t per_slot = cfg.n_ctx_slot_base > 0
            ? cfg.n_ctx_slot_base
            : std::max<int32_t>(256, cfg.n_ctx_base / cfg.n_slots_max);
        const int64_t scaled = (int64_t) per_slot * target_slots;
        const int32_t clamped = (int32_t) std::min<int64_t>(cfg.n_ctx_base, std::max<int64_t>(256, scaled));
        out.n_ctx = server_slot_resize_pad256(clamped);
    } else if (cfg.kv_unified_per_slot > 0) {
        const int64_t scaled = (int64_t) cfg.kv_unified_per_slot * target_slots;
        const int32_t clamped = (int32_t) std::min<int64_t>(cfg.n_ctx_base, std::max<int64_t>(256, scaled));
        out.n_ctx = server_slot_resize_pad256(clamped);
    } else {
        const int64_t scaled = ((int64_t) cfg.n_ctx_base * target_slots) / cfg.n_slots_max;
        const int32_t clamped = (int32_t) std::min<int64_t>(cfg.n_ctx_base, std::max<int64_t>(256, scaled));
        out.n_ctx = server_slot_resize_pad256(clamped);
    }

    if (out.n_ctx > cfg.n_ctx_base) {
        out.n_ctx = cfg.n_ctx_base;
    }

    int32_t slot_ctx = cfg.kv_unified ? out.n_ctx : (out.n_ctx / target_slots);
    if (cfg.kv_unified_per_slot > 0) {
        slot_ctx = std::min(slot_ctx, cfg.kv_unified_per_slot);
    }
    if (cfg.n_ctx_train > 0) {
        slot_ctx = std::min(slot_ctx, cfg.n_ctx_train);
    }
    out.n_ctx_slot = slot_ctx;
    return out;
}

struct server_slot_resize_slot_state {
    int     id              = -1;
    bool    is_processing   = false;
    bool    can_migrate     = false; // true iff state can be serialized and restored across ctx recreate
    int32_t n_prompt_tokens = 0;     // tokens currently in KV cache
    int32_t n_task_tokens   = 0;     // total prompt tokens of current task
};

inline bool server_slot_resize_is_draining(bool resize_active, int32_t target_slots, int slot_id) {
    return resize_active && slot_id >= target_slots;
}

// Whether new tasks should be deferred across ALL slots while a resize is pending so a
// stream of new requests cannot starve a resize that waits for non-migratable state.
inline bool server_slot_resize_blocks_admission(
        const server_slot_resize_config & cfg,
        bool    resize_active,
        int32_t target_slots,
        int32_t cur_slots,
        bool    task_migratable) {
    if (!resize_active) {
        return false;
    }
    if (!task_migratable) {
        return true;
    }
    if (cfg.backend_sampling) {
        return true;
    }
    // Shrinking a unified pool reduces shared KV capacity: pause new admissions until resized
    if (cfg.kv_unified && target_slots < cur_slots) {
        return true;
    }
    return false;
}

// True once all ducked slots are idle and every processing surviving slot can migrate safely
// into the target context size.
inline bool server_slot_resize_can_execute(
        const server_slot_resize_config & cfg,
        int32_t target_slots,
        const server_slot_resize_ctx & target_ctx,
        const std::vector<server_slot_resize_slot_state> & slots) {
    if (!server_slot_resize_valid_target(cfg, target_slots) || target_ctx.n_ctx <= 0) {
        return false;
    }

    int64_t unified_tokens = 0;
    for (const auto & s : slots) {
        if (s.id >= target_slots) {
            if (s.is_processing) {
                return false;
            }
            continue;
        }
        if (!s.is_processing) {
            continue;
        }
        if (cfg.backend_sampling || !s.can_migrate) {
            return false;
        }
        const int32_t need_tokens = std::max<int32_t>(s.n_prompt_tokens, s.n_task_tokens);
        // Reserve 1 cell for the next generated token (matches pre_decode's +1 >= n_ctx guard)
        if (need_tokens + 1 >= target_ctx.n_ctx_slot) {
            return false;
        }
        if (cfg.kv_unified) {
            unified_tokens += (int64_t) need_tokens + 1;
        }
    }

    if (cfg.kv_unified && unified_tokens > target_ctx.n_ctx) {
        return false;
    }
    return true;
}

enum server_slot_resize_submit_kind {
    SERVER_SLOT_RESIZE_NOOP,            // already at target_slots with no pending resize
    SERVER_SLOT_RESIZE_WAIT,            // resize pending, caller waits on completion
    SERVER_SLOT_RESIZE_ASYNC_STARTED,   // wait=false, resize pending in background
    SERVER_SLOT_RESIZE_CANCELLED_DRAIN, // pending resize cancelled because target == cur_slots
};

struct server_slot_resize_submit_result {
    server_slot_resize_submit_kind kind = SERVER_SLOT_RESIZE_NOOP;
    std::vector<int>               superseded_waiters; // prior waiters whose target was replaced
};

struct server_slot_resize_state {
    struct waiter {
        int     task_id     = -1;
        int64_t deadline_ms = 0; // 0 = no server-side timeout
    };

    bool    active       = false;
    bool    detached     = false; // true if a wait=false request asked for this target
    int32_t target_slots = 0;
    std::vector<waiter> waiters;

    void clear() {
        active       = false;
        detached     = false;
        target_slots = 0;
        waiters.clear();
    }

    server_slot_resize_submit_result submit(
            int32_t cur_slots,
            int32_t requested_slots,
            int     task_id,
            bool    wait,
            int64_t deadline_ms) {
        server_slot_resize_submit_result out;

        if (!active) {
            if (requested_slots == cur_slots) {
                out.kind = SERVER_SLOT_RESIZE_NOOP;
                return out;
            }
            active       = true;
            target_slots = requested_slots;
            detached     = !wait;
            if (wait) {
                waiters.push_back({ task_id, deadline_ms });
                out.kind = SERVER_SLOT_RESIZE_WAIT;
            } else {
                out.kind = SERVER_SLOT_RESIZE_ASYNC_STARTED;
            }
            return out;
        }

        if (requested_slots == target_slots) {
            if (wait) {
                waiters.push_back({ task_id, deadline_ms });
                out.kind = SERVER_SLOT_RESIZE_WAIT;
            } else {
                detached = true;
                out.kind = SERVER_SLOT_RESIZE_ASYNC_STARTED;
            }
            return out;
        }

        // Different target while a resize is already pending: supersede prior waiters
        for (const auto & w : waiters) {
            out.superseded_waiters.push_back(w.task_id);
        }
        waiters.clear();

        if (requested_slots == cur_slots) {
            active       = false;
            detached     = false;
            target_slots = 0;
            out.kind     = SERVER_SLOT_RESIZE_CANCELLED_DRAIN;
            return out;
        }

        target_slots = requested_slots;
        detached     = !wait;
        if (wait) {
            waiters.push_back({ task_id, deadline_ms });
            out.kind = SERVER_SLOT_RESIZE_WAIT;
        } else {
            out.kind = SERVER_SLOT_RESIZE_ASYNC_STARTED;
        }
        return out;
    }

    // Remove a cancelled waiter. Returns true if the pending resize itself was aborted.
    bool cancel_waiter(int task_id) {
        bool removed = false;
        for (auto it = waiters.begin(); it != waiters.end(); ) {
            if (it->task_id == task_id) {
                it = waiters.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        if (removed && active && !detached && waiters.empty()) {
            clear();
            return true;
        }
        return false;
    }

    // Remove expired waiters. Sets `aborted_resize` if the resize itself was cancelled.
    std::vector<int> expire_waiters(int64_t now_ms, bool & aborted_resize) {
        aborted_resize = false;
        std::vector<int> expired;
        if (!active) {
            return expired;
        }
        for (auto it = waiters.begin(); it != waiters.end(); ) {
            if (it->deadline_ms > 0 && now_ms >= it->deadline_ms) {
                expired.push_back(it->task_id);
                it = waiters.erase(it);
            } else {
                ++it;
            }
        }
        if (!expired.empty() && !detached && waiters.empty()) {
            clear();
            aborted_resize = true;
        }
        return expired;
    }
};

struct server_router_slots_plan {
    bool shrink_before_rpc = false; // lower router's advertised slots before child RPC so it stops dispatching extra work
    bool grow_after_rpc    = false; // raise router's advertised slots only after child RPC succeeds
};

inline server_router_slots_plan server_router_plan_slots_resize(int cur_slots, int target_slots) {
    server_router_slots_plan p;
    p.shrink_before_rpc = target_slots < cur_slots;
    p.grow_after_rpc    = target_slots > cur_slots;
    return p;
}
