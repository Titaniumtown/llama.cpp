// Policy and state machine of dynamic slot resizing (ducking / restoring slots).
//
// Build and run without a model:
//   g++ -std=c++17 -Itools/server -o /tmp/t tests/test-server-slot-resize.cpp && /tmp/t
#include "server-slot-resize.h"

#include <cstdio>
#include <cstdlib>

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
    printf("ok: %s\n", what);
}

static server_slot_resize_slot_state mk_slot(
        int id, bool busy, bool can_migrate = true, int32_t prompt = 0, int32_t task = 0) {
    server_slot_resize_slot_state s;
    s.id              = id;
    s.is_processing   = busy;
    s.can_migrate     = can_migrate;
    s.n_prompt_tokens = prompt;
    s.n_task_tokens   = task;
    return s;
}

int main() {
    // 1. Target bounds validation
    {
        server_slot_resize_config cfg;
        cfg.n_slots_max = 4;
        check(!server_slot_resize_valid_target(cfg, 0), "0 slots rejected");
        check(!server_slot_resize_valid_target(cfg, -1), "negative slots rejected");
        check(server_slot_resize_valid_target(cfg, 1), "1 slot valid");
        check(server_slot_resize_valid_target(cfg, 4), "max slots valid");
        check(!server_slot_resize_valid_target(cfg, 5), "above max slots rejected");

        cfg.is_enc_dec = true;
        check(server_slot_resize_valid_target(cfg, 1), "enc-dec allows 1 slot");
        check(!server_slot_resize_valid_target(cfg, 2), "enc-dec rejects >1 slot");
    }

    // 2. Non-unified context sizing (production Qwen4 shape: 2 x 393216 = 786432)
    {
        server_slot_resize_config cfg;
        cfg.n_slots_max     = 2;
        cfg.n_ctx_base      = 786432;
        cfg.n_ctx_slot_base = 393216;
        cfg.n_ctx_train     = 1048576;
        cfg.kv_unified      = false;

        const auto duck = server_slot_resize_target_ctx(cfg, 1);
        check(duck.n_ctx == 393216, "non-unified 2->1 halves total n_ctx");
        check(duck.n_ctx_slot == 393216, "non-unified 2->1 preserves per-slot n_ctx");

        const auto full = server_slot_resize_target_ctx(cfg, 2);
        check(full.n_ctx == 786432, "non-unified 1->2 restores full n_ctx");
        check(full.n_ctx_slot == 393216, "non-unified 1->2 preserves per-slot n_ctx");
    }

    // 3. Unified context sizing with --kv-unified-per-slot and proportional fallback
    {
        server_slot_resize_config cfg;
        cfg.n_slots_max         = 4;
        cfg.n_ctx_base          = 4096;
        cfg.n_ctx_slot_base     = 4096;
        cfg.kv_unified_per_slot = 1024;
        cfg.n_ctx_train         = 8192;
        cfg.kv_unified          = true;

        const auto c2 = server_slot_resize_target_ctx(cfg, 2);
        check(c2.n_ctx == 2048, "unified-per-slot scales pool to 2*1024");
        check(c2.n_ctx_slot == 1024, "unified-per-slot keeps per-slot cap");

        const auto c1 = server_slot_resize_target_ctx(cfg, 1);
        check(c1.n_ctx == 1024, "unified-per-slot scales pool to 1*1024");
        check(c1.n_ctx_slot == 1024, "unified-per-slot keeps cap at 1 slot");

        cfg.kv_unified_per_slot = 0;
        const auto p3 = server_slot_resize_target_ctx(cfg, 3);
        check(p3.n_ctx == 3072, "unified proportional scales 3/4 of 4096");
        check(p3.n_ctx_slot == 3072, "unified proportional updates slot ctx");
    }

    // 4. Draining predicate and admission blocking
    {
        check(!server_slot_resize_is_draining(false, 1, 1), "not draining when inactive");
        check(!server_slot_resize_is_draining(true, 1, 0), "surviving slot 0 is not draining");
        check(server_slot_resize_is_draining(true, 1, 1), "ducked slot 1 is draining");
        check(server_slot_resize_is_draining(true, 1, 2), "ducked slot 2 is draining");

        server_slot_resize_config cfg;
        cfg.n_slots_max = 2;
        cfg.kv_unified = false;
        cfg.backend_sampling = false;
        check(!server_slot_resize_blocks_admission(cfg, false, 1, 2, false), "inactive never blocks");
        check(!server_slot_resize_blocks_admission(cfg, true, 1, 2, true), "non-unified allows migratable tasks on surviving slots");
        check(server_slot_resize_blocks_admission(cfg, true, 1, 2, false), "non-migratable task deferred during pending resize");

        cfg.backend_sampling = true;
        check(server_slot_resize_blocks_admission(cfg, true, 1, 2, true), "backend_sampling blocks all admission during pending resize");

        cfg.backend_sampling = false;
        cfg.kv_unified = true;
        check(server_slot_resize_blocks_admission(cfg, true, 1, 2, true), "unified shrink blocks admission until resized");
        check(!server_slot_resize_blocks_admission(cfg, true, 2, 1, true), "unified grow allows migratable tasks");
    }

    // 5. Execution eligibility (can_execute)
    {
        server_slot_resize_config cfg;
        cfg.n_slots_max     = 2;
        cfg.n_ctx_base      = 4096;
        cfg.n_ctx_slot_base = 2048;
        cfg.kv_unified      = false;
        const auto tctx = server_slot_resize_target_ctx(cfg, 1);

        check(server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, false), mk_slot(1, false) }),
              "all idle allows execute");
        check(!server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, false), mk_slot(1, true) }),
              "busy ducked slot blocks execute");
        check(server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, true, true, 512, 512), mk_slot(1, false) }),
              "busy migratable surviving slot allows live execute");
        check(!server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, true, false, 512, 512), mk_slot(1, false) }),
              "busy non-migratable surviving slot blocks execute");
        check(!server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, true, true, 2047, 2047), mk_slot(1, false) }),
              "surviving slot with prompt + 1 >= target n_ctx_slot blocks execute");
        check(server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, true, true, 2046, 2046), mk_slot(1, false) }),
              "surviving slot with prompt + 1 < target n_ctx_slot allows execute");

        cfg.backend_sampling = true;
        check(!server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, true, true, 100, 100), mk_slot(1, false) }),
              "backend_sampling blocks live migration of busy surviving slot");
        check(server_slot_resize_can_execute(cfg, 1, tctx, { mk_slot(0, false), mk_slot(1, false) }),
              "backend_sampling executes once all slots idle");

        cfg.backend_sampling = false;
        cfg.kv_unified = true;
        const auto uctx = server_slot_resize_target_ctx(cfg, 1); // n_ctx = 2048
        check(server_slot_resize_can_execute(cfg, 1, uctx, { mk_slot(0, true, true, 1000, 1500), mk_slot(1, false) }),
              "unified shrink executes when surviving task fits in shrunk n_ctx");
        check(!server_slot_resize_can_execute(cfg, 1, uctx, { mk_slot(0, true, true, 1000, 2047), mk_slot(1, false) }),
              "unified shrink waits when surviving task + 1 hits shrunk n_ctx");
        const auto uctx2 = server_slot_resize_target_ctx(cfg, 2); // n_ctx = 4096 (n_slots_max = 2)
        check(!server_slot_resize_can_execute(cfg, 2, uctx2, { mk_slot(0, true, true, 2048, 2048), mk_slot(1, true, true, 2048, 2048) }),
              "unified check reserves +1 token per active slot");
    }

    // 6. Waiter state machine: noop, coalesce, supersede, cancel, timeout
    {
        server_slot_resize_state st;

        auto r = st.submit(2, 2, 10, true, 0);
        check(r.kind == SERVER_SLOT_RESIZE_NOOP && !st.active, "noop when already at target");

        r = st.submit(2, 1, 11, true, 5000);
        check(r.kind == SERVER_SLOT_RESIZE_WAIT && st.active && st.target_slots == 1 && st.waiters.size() == 1,
              "submit shrink enters wait state");

        r = st.submit(2, 1, 12, true, 9000);
        check(r.kind == SERVER_SLOT_RESIZE_WAIT && st.waiters.size() == 2 && r.superseded_waiters.empty(),
              "same target coalesces waiters");

        bool aborted = false;
        auto exp = st.expire_waiters(5000, aborted);
        check(exp.size() == 1 && exp[0] == 11 && !aborted && st.active && st.waiters.size() == 1,
              "expiring first waiter keeps resize alive for second waiter");

        check(st.cancel_waiter(12) && !st.active,
              "cancelling last non-detached waiter aborts pending resize");

        // Detached (wait=false) stays active even if a later wait=true caller cancels
        r = st.submit(2, 1, 20, false, 0);
        check(r.kind == SERVER_SLOT_RESIZE_ASYNC_STARTED && st.active && st.detached,
              "wait=false marks resize detached");
        r = st.submit(2, 1, 21, true, 1000);
        check(r.kind == SERVER_SLOT_RESIZE_WAIT && st.detached && st.waiters.size() == 1,
              "wait=true coalesces onto detached resize");
        check(!st.cancel_waiter(21) && st.active,
              "cancelling waiter on detached resize does not abort resize");

        // Superseding with cur_slots cancels pending drain
        r = st.submit(2, 1, 22, true, 0);
        r = st.submit(2, 2, 23, true, 0);
        check(r.kind == SERVER_SLOT_RESIZE_CANCELLED_DRAIN && !st.active &&
              r.superseded_waiters.size() == 1 && r.superseded_waiters[0] == 22,
              "requesting cur_slots cancels drain and reports superseded waiters");

        // Superseding with a different target replaces target and supersedes prior waiters
        r = st.submit(4, 2, 30, true, 0);
        r = st.submit(4, 1, 31, true, 0);
        check(r.kind == SERVER_SLOT_RESIZE_WAIT && st.active && st.target_slots == 1 &&
              r.superseded_waiters.size() == 1 && r.superseded_waiters[0] == 30 &&
              st.waiters.size() == 1 && st.waiters[0].task_id == 31,
              "different target supersedes prior waiters");
    }

    // 7. Router transition plan
    {
        const auto s = server_router_plan_slots_resize(2, 1);
        check(s.shrink_before_rpc && !s.grow_after_rpc, "router lowers slots before RPC on shrink");
        const auto g = server_router_plan_slots_resize(1, 2);
        check(!g.shrink_before_rpc && g.grow_after_rpc, "router raises slots only after RPC on grow");
        const auto e = server_router_plan_slots_resize(2, 2);
        check(!e.shrink_before_rpc && !e.grow_after_rpc, "router plan is no-op when equal");
    }

    printf("all server-slot-resize tests passed\n");
    return 0;
}
