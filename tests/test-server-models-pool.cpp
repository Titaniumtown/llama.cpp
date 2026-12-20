// Dispatch policy of a router replica pool and the metrics merge.
//
// Build and run without a model:
//   g++ -std=c++17 -Itools/server -o /tmp/t tests/test-server-models-pool.cpp && /tmp/t
#include "server-models-pool.h"

#include <cstdio>
#include <cstdlib>

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
    printf("ok: %s\n", what);
}

static server_pool_replica rep(const char * name, int slots, int in_flight, bool ready = true, bool draining = false) {
    server_pool_replica r;
    r.name      = name;
    r.slots     = slots;
    r.in_flight = in_flight;
    r.ready     = ready;
    r.draining  = draining;
    return r;
}

static server_pool_waiter wait_for(const char * affine, int64_t waited_ms, int64_t affinity_wait_ms = 30000) {
    server_pool_waiter w;
    w.affine           = affine;
    w.waited_ms        = waited_ms;
    w.affinity_wait_ms = affinity_wait_ms;
    return w;
}

int main() {
    const int64_t wait_ms = 30000;

    {
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 1) };
        auto c = server_pool_choose(r, wait_for("b", 0));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "b" && c.reason == SERVER_POOL_REASON_AFFINITY,
              "an affine replica with a free slot wins over one with more free slots");
    }
    {
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 2) };
        auto c = server_pool_choose(r, wait_for("b", 29999));
        check(c.kind == server_pool_choice::WAIT_AFFINE, "a busy affine replica is waited for inside the affinity wait");
        c = server_pool_choose(r, wait_for("b", 30000));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "a" && c.reason == SERVER_POOL_REASON_SPILL,
              "after the affinity wait the request spills to the other replica");
    }
    {
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 2), rep("c", 4, 2) };
        auto c = server_pool_choose(r, wait_for("b", 40000));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "c", "a spill takes the replica with the most free slots");
    }
    {
        std::vector<server_pool_replica> r = { rep("b", 4, 2), rep("a", 3, 1), rep("c", 4, 2) };
        auto c = server_pool_choose(r, wait_for("", 0));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "a" && c.reason == SERVER_POOL_REASON_FREE,
              "equal free slots: the replica with fewer in flight wins");
        r = { rep("b", 2, 0), rep("a", 2, 0) };
        c = server_pool_choose(r, wait_for("", 0));
        check(r[c.index].name == "a", "full tie: the lower name wins");
        r[1].priority = 1;
        c = server_pool_choose(r, wait_for("", 0));
        check(r[c.index].name == "b", "full tie: the lower priority wins over the name");
        r[0].priority = r[1].priority = 1;
        c = server_pool_choose(r, wait_for("", 0));
        check(r[c.index].name == "a", "equal priority: the name decides again");
        r = { rep("b", 2, 1), rep("a", 3, 2) };
        r[0].priority = 0;
        r[1].priority = -5;
        c = server_pool_choose(r, wait_for("", 0));
        check(r[c.index].name == "b", "priority does not outrank free slots or requests in flight");
    }
    {
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 0) };
        auto c = server_pool_choose(r, wait_for("b", 0, 0));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "b", "affinity wait 0 still prefers a free affine replica");
        r[1].in_flight = 2;
        c = server_pool_choose(r, wait_for("b", 0, 0));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "a", "affinity wait 0 takes any free slot at once");
    }
    {
        std::vector<server_pool_replica> r = { rep("a", 2, 0, true, true), rep("b", 2, 0, false), rep("c", 2, 2) };
        auto c = server_pool_choose(r, wait_for("a", 0));
        check(c.kind == server_pool_choice::WAIT, "draining and not-ready replicas are never chosen, even as the affine one");
        r[2].in_flight = 1;
        c = server_pool_choose(r, wait_for("a", 0));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "c", "the one replica that takes requests gets it");
        c = server_pool_choose(r, wait_for("b", 0));
        check(c.kind == server_pool_choice::PLACE && r[c.index].name == "c", "a not-ready affine replica is not waited for");
    }
    {
        std::vector<server_pool_replica> r;
        check(server_pool_choose(r, wait_for("", 0)).kind == server_pool_choice::WAIT, "an empty pool waits");
    }
    {
        // the slots cap: a replica takes exactly `slots` requests
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 1, 0) };
        std::vector<server_pool_waiter> q(5, wait_for("", 0));
        int placed = 0;
        while (auto p = server_pool_next(r, q)) {
            r[p->replica].in_flight++;
            q.erase(q.begin() + p->waiter);
            placed++;
        }
        check(placed == 3 && q.size() == 2 && r[0].in_flight == 2 && r[1].in_flight == 1, "no replica gets more requests than slots");
        r[0].in_flight--;
        auto p = server_pool_next(r, q);
        check(p && p->waiter == 0 && p->replica == 0, "a released slot goes to the first request in line");
    }
    {
        // FIFO, with the rule-2 exception
        std::vector<server_pool_replica> r = { rep("a", 1, 1), rep("b", 1, 0) };
        std::vector<server_pool_waiter> q = { wait_for("a", 100), wait_for("", 50) };
        auto p = server_pool_next(r, q);
        check(p && p->waiter == 1 && r[p->replica].name == "b",
              "a request goes ahead of one that waits for its busy affine replica");
        q[0].waited_ms = wait_ms;
        p = server_pool_next(r, q);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL,
              "once the affinity wait is over the earlier request goes first");
        r[1].in_flight = 1;
        q = { wait_for("", 100), wait_for("a", 0) };
        r[0].in_flight = 0;
        p = server_pool_next(r, q);
        check(p && p->waiter == 0, "the first request in line goes first when it can be placed");
        r[0].in_flight = 1;
        check(!server_pool_next(r, q), "no free slot: nothing is placed");
        q = { wait_for("", 0), wait_for("b", 0) };
        r = { rep("a", 1, 1), rep("b", 1, 1) };
        check(!server_pool_next(r, q), "a request behind one that waits for any slot never goes ahead");
    }
    {
        std::vector<server_pool_replica> r = { rep("a", 1, 1), rep("b", 1, 1) };
        std::vector<server_pool_waiter> q = { wait_for("a", 1000), wait_for("b", 5000), wait_for("", 0) };
        check(server_pool_next_deadline_ms(r, q) == 25000, "the next deadline is the nearest affinity wait end");
        check(server_pool_next_deadline_ms(r, {}) == -1, "no deadline without a waiting request");
    }
    {
        // 350 KB is ~100k tokens: 100 s at 1000 tok/s; 3.5 MB hits the cap; 3.5 KB is ~1 s
        check(server_pool_affinity_wait_ms(350000, 240000, 1000) == 100000, "a long prompt waits as long as its re-processing takes");
        check(server_pool_affinity_wait_ms(3500000, 240000, 1000) == 240000, "the wait never exceeds the cap");
        check(server_pool_affinity_wait_ms(3500, 240000, 1000) == 1000, "a short prompt spills almost at once");
        check(server_pool_affinity_wait_ms(3500, 240000, 0) == 240000, "without a prefill rate every request waits the cap");
    }
    {
        // two sessions behind the same busy replica: the short one spills, the long one keeps waiting
        std::vector<server_pool_replica> r = { rep("a", 1, 1), rep("b", 2, 0) };
        std::vector<server_pool_waiter> q = { wait_for("a", 5000, 100000), wait_for("a", 5000, 1000) };
        auto p = server_pool_next(r, q);
        check(p && p->waiter == 1 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL,
              "a short prompt spills while a long one waits for its replica");
        check(server_pool_next_deadline_ms(r, { q[0] }) == 95000, "the long prompt's deadline is its own wait");
    }
    {
        server_pool_affinity lru(2);
        lru.put("k1", "a");
        lru.put("k2", "b");
        check(lru.get("k1") == "a", "affinity returns the replica of a key");
        lru.put("k3", "a");
        check(lru.get("k2").empty() && lru.get("k1") == "a" && lru.get("k3") == "a", "the least recently used key is dropped at capacity");
        lru.put("k1", "b");
        check(lru.get("k1") == "b" && lru.size() == 2, "a key moves to the replica that served it last");
        lru.put("", "a");
        check(lru.size() == 2, "an empty key is not remembered");
    }
    {
        check(server_pool_label_sample("llamacpp:x 3", "r1") == "llamacpp:x{replica=\"r1\"} 3", "label into a bare sample");
        check(server_pool_label_sample("llamacpp:x{a=\"b\"} 3", "r1") == "llamacpp:x{a=\"b\",replica=\"r1\"} 3", "label after existing labels");
        check(server_pool_label_sample("llamacpp:x{} 3", "r1") == "llamacpp:x{replica=\"r1\"} 3", "label into empty braces");
        check(server_pool_label_sample("x{a=\"}\\\"\"} 1.5", "r\"1") == "x{a=\"}\\\"\",replica=\"r\\\"1\"} 1.5", "braces and quotes inside values and escaped replica");
        const std::string a =
            "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n"
            "# TYPE llamacpp:prompt_tokens_total counter\n"
            "llamacpp:prompt_tokens_total 10\n"
            "# HELP llamacpp:requests_processing Number of requests processing.\n"
            "# TYPE llamacpp:requests_processing gauge\n"
            "llamacpp:requests_processing 1\n";
        const std::string b =
            "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n"
            "# TYPE llamacpp:prompt_tokens_total counter\n"
            "llamacpp:prompt_tokens_total 20\n"
            "# HELP llamacpp:requests_processing Number of requests processing.\n"
            "# TYPE llamacpp:requests_processing gauge\n"
            "llamacpp:requests_processing{slot=\"0\"} 2\n";
        const std::string merged = server_pool_merge_metrics({ { "r1", a }, { "r2", b } });
        const std::string expect =
            "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n"
            "# TYPE llamacpp:prompt_tokens_total counter\n"
            "llamacpp:prompt_tokens_total{replica=\"r1\"} 10\n"
            "llamacpp:prompt_tokens_total{replica=\"r2\"} 20\n"
            "# HELP llamacpp:requests_processing Number of requests processing.\n"
            "# TYPE llamacpp:requests_processing gauge\n"
            "llamacpp:requests_processing{replica=\"r1\"} 1\n"
            "llamacpp:requests_processing{slot=\"0\",replica=\"r2\"} 2\n";
        check(merged == expect, "merged metrics: one HELP and TYPE per name, samples grouped, replica label added");
        check(server_pool_merge_metrics({}).empty(), "merging nothing gives nothing");
        const std::string h =
            "# TYPE h histogram\nh_bucket{le=\"1\"} 1\nh_sum 2\nh_count 1\n";
        check(server_pool_merge_metrics({ { "r", h } }) ==
              "# TYPE h histogram\nh_bucket{le=\"1\",replica=\"r\"} 1\nh_sum{replica=\"r\"} 2\nh_count{replica=\"r\"} 1\n",
              "histogram suffixes stay in their family");
    }

    //
    // server_pool_assign: joint cost-aware placement tests
    //
    auto base_cost = []() {
        server_pool_cost c;
        c.prefill_tps        = 900.0;
        c.kv_bytes_per_token = 8560.0;
        c.hysteresis_ms      = 1000;
        c.wait_cap_ms        = 240000;
        return c;
    };
    auto make_waiter = [](const char * affine, int64_t cached, int64_t delta, int64_t expect_gen,
                          bool on_disk, int64_t waited_ms, int64_t affinity_wait_ms) {
        server_pool_waiter w;
        w.affine           = affine;
        w.cached_tokens    = cached;
        w.delta_tokens     = delta;
        w.expect_gen       = expect_gen;
        w.on_disk          = on_disk;
        w.waited_ms        = waited_ms;
        w.affinity_wait_ms = affinity_wait_ms;
        return w;
    };

    // Case 1: two follow-ups affine to a with open copy channel and decode contention split across GPUs
    {
        auto c = base_cost();
        c.copy_bps      = 1.5e9;
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 0) };
        auto w0 = make_waiter("a", 32000, 200, 2000, true, 0, 240000);
        w0.affinity_wait_ms = server_pool_wait_ms_for(w0, c);
        auto w1 = w0;
        std::vector<server_pool_waiter> q = { w0, w1 };
        auto p0 = server_pool_assign(r, q, c);
        check(p0 && p0->waiter == 0 && r[p0->replica].name == "a" && p0->reason == SERVER_POOL_REASON_AFFINITY && !p0->balance_held,
              "case 1a: first follow-up lands on affine a");
        r[0].in_flight = 1;
        q.erase(q.begin());
        auto p1 = server_pool_assign(r, q, c);
        check(p1 && p1->waiter == 0 && r[p1->replica].name == "b" && p1->reason == SERVER_POOL_REASON_BALANCE && p1->saved_ms > 0 && p1->copy_ms > 0,
              "case 1b: second follow-up balance-breaks to idle b with positive savings");
    }

    // Case 2: same follow-ups with no copy channel and decode_tps=0 stay on affine a
    {
        auto c = base_cost();
        c.copy_bps   = 0.0;
        c.decode_tps = 0.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 0) };
        auto w0 = make_waiter("a", 32000, 200, 2000, false, 0, 240000);
        w0.affinity_wait_ms = server_pool_wait_ms_for(w0, c);
        auto w1 = w0;
        auto p0 = server_pool_assign(r, { w0, w1 }, c);
        check(p0 && p0->waiter == 0 && r[p0->replica].name == "a" && p0->reason == SERVER_POOL_REASON_AFFINITY,
              "case 2a: first follow-up lands on a");
        r[0].in_flight = 1;
        auto p1 = server_pool_assign(r, { w1 }, c);
        check(p1 && p1->waiter == 0 && r[p1->replica].name == "a" && p1->reason == SERVER_POOL_REASON_AFFINITY && p1->saved_ms == 0,
              "case 2b: without copy channel or decode contention, second follow-up stays on a");
    }

    // Case 3: tiny decode stays on a because savings < hysteresis; balance_held is true
    {
        auto c = base_cost();
        c.copy_bps      = 1.5e9;
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 0) };
        auto w = make_waiter("a", 32000, 20, 8, true, 0, 240000);
        w.affinity_wait_ms = server_pool_wait_ms_for(w, c);
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY && p->balance_held,
              "case 3: tiny generation stays on affine a under hysteresis with balance_held");
    }

    // Case 4: follow-ups affine to different GPUs stay on their own GPUs with zero copy
    {
        auto c = base_cost();
        c.copy_bps      = 1.5e9;
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 0) };
        auto wa = make_waiter("a", 32000, 200, 2000, true, 0, 240000);
        auto wb = make_waiter("b", 32000, 200, 2000, true, 0, 240000);
        auto p0 = server_pool_assign(r, { wa, wb }, c);
        check(p0 && p0->waiter == 0 && r[p0->replica].name == "a" && p0->reason == SERVER_POOL_REASON_AFFINITY && p0->copy_ms == 0,
              "case 4a: waiter affine a stays on a");
        r[0].in_flight = 1;
        auto p1 = server_pool_assign(r, { wb }, c);
        check(p1 && p1->waiter == 0 && r[p1->replica].name == "b" && p1->reason == SERVER_POOL_REASON_AFFINITY && p1->copy_ms == 0,
              "case 4b: waiter affine b stays on b");
    }

    // Case 5: two empty-affine waiters spread across different GPUs
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 2, 0) };
        auto w0 = make_waiter("", 0, 1000, 0, false, 0, 240000);
        auto w1 = make_waiter("", 0, 1000, 0, false, 0, 240000);
        auto p0 = server_pool_assign(r, { w0, w1 }, c);
        check(p0 && p0->waiter == 0 && r[p0->replica].name == "a" && p0->reason == SERVER_POOL_REASON_FREE && p0->saved_ms == 0,
              "case 5a: first cache-less waiter takes a");
        r[0].in_flight = 1;
        auto p1 = server_pool_assign(r, { w1 }, c);
        check(p1 && p1->waiter == 0 && r[p1->replica].name == "b" && p1->reason == SERVER_POOL_REASON_FREE && p1->saved_ms == 0,
              "case 5b: second cache-less waiter takes b");
    }

    // Case 6: busy affine with fast copy channel waits only copy_ms (< 1000 ms), then spills
    {
        auto c = base_cost();
        c.copy_bps = 1.5e9;
        std::vector<server_pool_replica> r = { rep("a", 2, 2), rep("b", 2, 0) };
        auto w = make_waiter("a", 32000, 200, 0, true, 0, 240000);
        const int64_t copy_wait = server_pool_wait_ms_for(w, c);
        check(copy_wait > 0 && copy_wait < 1000, "case 6a: fast copy wait is under 1000 ms");
        w.affinity_wait_ms = copy_wait;
        check(!server_pool_assign(r, { w }, c), "case 6b: waits while waited_ms < copy_ms");
        w.waited_ms = copy_wait;
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL && p->copy_ms == copy_wait,
              "case 6c: spills to b once waited_ms reaches copy_ms");
    }

    // Case 7: busy affine with no copy channel waits exact re-prefill time (35556 ms)
    {
        auto c = base_cost();
        c.copy_bps = 0.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 2), rep("b", 2, 0) };
        auto w = make_waiter("a", 32000, 200, 0, false, 35555, 240000);
        w.affinity_wait_ms = server_pool_wait_ms_for(w, c);
        check(w.affinity_wait_ms == 35556, "case 7a: re-prefill wait is 35556 ms");
        check(!server_pool_assign(r, { w }, c), "case 7b: 35555 ms still waits");
        w.waited_ms = 35556;
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL,
              "case 7c: 35556 ms spills to b");
    }

    // Case 8: draining affine replica spills immediately even at waited_ms == 0
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 2, 0, true, true), rep("b", 2, 0) };
        auto w = make_waiter("a", 32000, 200, 0, false, 0, 240000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL,
              "case 8: draining affine replica spills immediately");
    }

    // Case 9: all replicas full returns nullopt
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 2, 2), rep("b", 2, 2) };
        auto w0 = make_waiter("a", 32000, 200, 0, false, 0, 240000);
        auto w1 = make_waiter("", 0, 200, 0, false, 0, 240000);
        check(!server_pool_assign(r, { w0 }, c) && !server_pool_assign(r, { w0, w1 }, c),
              "case 9: full pool places neither waiter");
    }

    // Case 10: waiter 1 skips waiter 0 waiting for busy affine a; after expiry waiter 0 spills first
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 1, 1), rep("b", 1, 0) };
        auto w0 = make_waiter("a", 32000, 200, 0, false, 1000, 35556);
        auto w1 = make_waiter("", 0, 10000, 0, false, 0, 240000);
        auto p = server_pool_assign(r, { w0, w1 }, c);
        check(p && p->waiter == 1 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_FREE,
              "case 10a: empty-affine waiter skips busy-affine waiter even with large delta");
        w0.waited_ms = 35556;
        p = server_pool_assign(r, { w0, w1 }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL,
              "case 10b: after affinity wait expires, earlier waiter spills first");
    }

    // Case 11: joint lookahead reserves a for waiter 1 by placing cache-less waiter 0 on b
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 1) };
        auto w0 = make_waiter("", 0, 8000, 0, false, 0, 240000);
        auto w1 = make_waiter("a", 32000, 0, 0, false, 0, 35556);
        auto p = server_pool_assign(r, { w0, w1 }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_FREE,
              "case 11: joint assignment sends waiter 0 to b to preserve a for waiter 1");
    }

    // Case 12: a has 1 free, b has 2 free; expensive contention triggers balance break to b
    {
        auto c = base_cost();
        c.copy_bps      = 1.5e9;
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 0) };
        auto w = make_waiter("a", 32000, 0, 2000, true, 0, 240000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_BALANCE && p->saved_ms > 0,
              "case 12: contended affine with fast copy balance-breaks to b");
    }

    // Case 13: case 12 without decode contention stays on a with balance_held
    {
        auto c = base_cost();
        c.copy_bps   = 1.5e9;
        c.decode_tps = 0.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 0) };
        auto w = make_waiter("a", 32000, 10, 0, true, 0, 240000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY && p->balance_held,
              "case 13: no decode contention keeps follow-up on a with balance_held");
    }

    // Case 14: cached_tokens == 0 never balance-breaks off a free affine replica
    {
        auto c = base_cost();
        c.copy_bps      = 1.5e9;
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 0) };
        auto w = make_waiter("a", 0, 0, 2000, true, 0, 240000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY && !p->balance_held,
              "case 14: zero cached_tokens stays on free affine a without balance break");
    }

    // Case 15: prompt shrink uses smaller current cached_tokens (4000) rather than stored 32000
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 2, 2), rep("b", 2, 0) };
        auto w = make_waiter("a", 4000, 0, 0, false, 4443, 240000);
        const int64_t wait4k = server_pool_wait_ms_for(w, c);
        check(wait4k == 4444, "case 15a: wait tracks 4000 cached tokens (4444 ms)");
        w.affinity_wait_ms = wait4k;
        check(!server_pool_assign(r, { w }, c), "case 15b: waits at 4443 ms");
        w.waited_ms = 4444;
        auto p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL && p->copy_ms == 4444,
              "case 15c: spills at 4444 ms with 4000-token copy cost");
    }

    // Case 16: single replica never produces reason balance
    {
        auto c = base_cost();
        c.copy_bps      = 1.5e9;
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        std::vector<server_pool_replica> r = { rep("a", 2, 1) };
        auto w = make_waiter("a", 32000, 200, 2000, true, 0, 240000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && p->replica == 0 && p->reason == SERVER_POOL_REASON_AFFINITY && !p->balance_held,
              "case 16: single replica places with affinity and never balances");
    }

    // Case 17: zero rates and huge cached_tokens avoid division by zero and overflow
    {
        server_pool_cost c;
        c.prefill_tps   = 0.0;
        c.copy_bps      = 0.0;
        c.decode_tps    = 0.0;
        c.hysteresis_ms = 1000;
        c.wait_cap_ms   = 240000;
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 0) };
        auto w = make_waiter("a", 1000000000LL, 1000000000LL, 1000000LL, false, 0, 30000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY,
              "case 17a: zero rates with huge prompt stay on free affine a");
        r[0].in_flight = 2;
        w.waited_ms = 29999;
        check(!server_pool_assign(r, { w }, c), "case 17b: busy affine waits out affinity_wait_ms with zero rates");
        w.waited_ms = 30000;
        p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_SPILL,
              "case 17c: busy affine spills at affinity_wait_ms with zero rates");
    }

    // Case 18: slots cap across repeated assign calls
    {
        auto c = base_cost();
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 1, 0) };
        std::vector<server_pool_waiter> q(5, make_waiter("", 0, 100, 0, false, 0, 240000));
        int placed = 0;
        while (auto p = server_pool_assign(r, q, c)) {
            r[p->replica].in_flight++;
            q.erase(q.begin() + p->waiter);
            placed++;
        }
        check(placed == 3 && q.size() == 2 && r[0].in_flight == 2 && r[1].in_flight == 1,
              "case 18: slots cap places exactly 3 of 5 waiters");
    }

    // Case 19: savings strictly equal to hysteresis (1000 ms) stays on affine a
    {
        server_pool_cost c;
        c.prefill_tps        = 1000.0;
        c.decode_tps         = 100.0;
        c.contend_scale      = 1.0;
        c.kv_bytes_per_token = 1000.0;
        c.copy_bps           = 1000000.0; // 1 ms per cached token
        c.hysteresis_ms      = 1000;
        c.wait_cap_ms        = 240000;
        // a: in_flight=1 -> decode 200 tok at 50 tok/s (4000 ms) + in-flight externality 100 tok (1000 ms) = 5000 ms
        // b: in_flight=0 -> copy 2000 ms + decode 200 tok at 100 tok/s (2000 ms) = 4000 ms -> net savings = 1000 ms == hysteresis
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 0) };
        auto w = make_waiter("a", 2000, 0, 200, true, 0, 240000);
        auto p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY && p->balance_held,
              "case 19a: savings == hysteresis stays on affine a");
        w.cached_tokens = 1999; // copy 1999 ms -> net savings = 1001 ms > hysteresis
        p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_BALANCE && p->saved_ms == 1001,
              "case 19b: savings == hysteresis + 1 balance-breaks to b");
    }

    // Case 20: three replicas tie-breaking matches server_pool_choose (free_slots, in_flight, priority, name)
    {
        auto c = base_cost();
        auto w = make_waiter("", 0, 100, 0, false, 0, 240000);
        std::vector<server_pool_replica> r = { rep("a", 2, 0), rep("b", 4, 1), rep("c", 2, 0) };
        auto p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "b", "case 20a: most free slots wins");
        r = { rep("b", 4, 2), rep("a", 3, 1), rep("c", 4, 2) };
        p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "a", "case 20b: equal free slots breaks by fewer in_flight");
        r = { rep("b", 2, 0), rep("a", 2, 0), rep("c", 2, 0) };
        r[0].priority = 1;
        r[1].priority = 2;
        r[2].priority = 1;
        p = server_pool_assign(r, { w }, c);
        check(p && r[p->replica].name == "b", "case 20c: equal free slots and in_flight breaks by priority then name");
    }

    // Formal verification edge cases: starvation prevention, work conservation, session LRU tokens
    {
        auto c = base_cost();
        // No slot-stealing / starvation: older waiter on a gets a's free slot ahead of fresher waiter on a
        std::vector<server_pool_replica> r = { rep("a", 2, 1), rep("b", 2, 2) };
        auto older  = make_waiter("a", 32000, 1000, 0, false, 30000, 35556);
        auto newer  = make_waiter("a", 32000, 100,  0, false, 0,     35556);
        auto p = server_pool_assign(r, { older, newer }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY,
              "formal: newer waiter on same affine replica cannot steal free slot from older waiter");

        // Work conservation under contended decode: joint assignment fills both GPUs instead of manufacturing a wait
        c.decode_tps    = 40.0;
        c.contend_scale = 1.0;
        r = { rep("a", 2, 1), rep("b", 2, 1) };
        auto w0 = make_waiter("", 0, 0, 2000, false, 0, 240000);
        auto w1 = make_waiter("a", 32000, 0, 2000, false, 0, 35556);
        p = server_pool_assign(r, { w0, w1 }, c);
        check(p && p->waiter == 0 && r[p->replica].name == "b",
              "formal: joint lookahead under decode contention uses idle slot on b instead of stalling w1");

        // Session LRU remembers prompt_tokens
        server_pool_affinity lru(2);
        lru.put("s1", "a", 12345);
        auto sess = lru.get_session("s1");
        check(sess.replica == "a" && sess.prompt_tokens == 12345, "formal: affinity LRU stores prompt_tokens");

        // Asymmetric simultaneous follow-ups (0-1 small cache, 2-1 huge cache, both affine a):
        // joint leaf contention moves the cheap-to-copy 0-1 to idle b regardless of arrival order
        server_pool_cost prod = base_cost();
        prod.copy_bps      = 0.0;
        prod.decode_tps    = 44.0;
        prod.contend_scale = 0.8;
        auto small = make_waiter("a", 3000,   100, 320, false, 0, 240000);
        auto huge  = make_waiter("a", 100000, 100, 320, false, 0, 240000);
        small.affinity_wait_ms = server_pool_wait_ms_for(small, prod);
        huge.affinity_wait_ms  = server_pool_wait_ms_for(huge,  prod);
        r = { rep("a", 2, 0), rep("b", 2, 0) };
        p = server_pool_assign(r, { small, huge }, prod);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_BALANCE && p->saved_ms > prod.hysteresis_ms,
              "formal: small-before-huge simultaneous arrival moves cheap 0-1 to idle b");
        r[1].in_flight = 1;
        auto p_next = server_pool_assign(r, { huge }, prod);
        check(p_next && p_next->waiter == 0 && r[p_next->replica].name == "a" && p_next->reason == SERVER_POOL_REASON_AFFINITY,
              "formal: huge 2-1 keeps affine a on the next wakeup");

        // Reversed order (huge before small) reaches the identical final placement
        r = { rep("a", 2, 0), rep("b", 2, 0) };
        p = server_pool_assign(r, { huge, small }, prod);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY,
              "formal: huge-before-small keeps huge 2-1 on affine a first");
        r[0].in_flight = 1;
        p_next = server_pool_assign(r, { small }, prod);
        check(p_next && p_next->waiter == 0 && r[p_next->replica].name == "b" && p_next->reason == SERVER_POOL_REASON_BALANCE && p_next->saved_ms > prod.hysteresis_ms,
              "formal: small 0-1 balance-breaks to idle b second");

        // Equal simultaneous follow-ups affine to b keep the earlier FIFO waiter on b (even though "a" < "b")
        auto small_b = make_waiter("b", 3000, 100, 320, false, 0, 240000);
        small_b.affinity_wait_ms = server_pool_wait_ms_for(small_b, prod);
        r = { rep("a", 2, 0), rep("b", 2, 0) };
        p = server_pool_assign(r, { small_b, small_b }, prod);
        check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_AFFINITY,
              "formal: symmetric equal arrivals keep the first waiter on its affine replica");

        // Both huge follow-ups stay on a with zero copy; only the stacking one sets balance_held
        r = { rep("a", 2, 0), rep("b", 2, 0) };
        p = server_pool_assign(r, { huge, huge }, prod);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY && !p->balance_held,
              "formal: two huge follow-ups keep first on a without balance_held");
        r[0].in_flight = 1;
        p_next = server_pool_assign(r, { huge }, prod);
        check(p_next && p_next->waiter == 0 && r[p_next->replica].name == "a" && p_next->reason == SERVER_POOL_REASON_AFFINITY && p_next->balance_held,
              "formal: second huge follow-up stays on a with balance_held");

        // Three-waiter anti-thrashing: two small affine-a + one huge affine-b do not break into b's contention
        auto huge_b = make_waiter("b", 100000, 100, 320, false, 0, 240000);
        huge_b.affinity_wait_ms = server_pool_wait_ms_for(huge_b, prod);
        r = { rep("a", 2, 0), rep("b", 2, 0) };
        p = server_pool_assign(r, { small, small, huge_b }, prod);
        check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY,
              "formal: 3-waiter batch places first small on a");
        r[0].in_flight = 1;
        p_next = server_pool_assign(r, { small, huge_b }, prod);
        check(p_next && p_next->waiter == 0 && r[p_next->replica].name == "a" && p_next->reason == SERVER_POOL_REASON_AFFINITY,
              "formal: second small stays on a rather than paying a copy to contend with huge_b on b");

        // Finding #1 regression: >8 legally-waiting affine entries never starve waiter 8 on an idle replica
        {
            r = { rep("a", 2, 2), rep("b", 2, 0) };
            std::vector<server_pool_waiter> q(8, huge);
            q.push_back(make_waiter("", 0, 500, 320, false, 0, 240000));
            p = server_pool_assign(r, q, prod);
            check(p && p->waiter == 8 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_FREE,
                  "formal: >8 waiting affine entries do not starve waiter 8 on idle b");
        }

        // Finding #2 regression: monotonic break off a FULL affine replica when moving beats post-release stay
        {
            r = { rep("a", 2, 2), rep("b", 2, 0) };
            p = server_pool_assign(r, { small }, prod);
            check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_BALANCE && p->saved_ms > prod.hysteresis_ms,
                  "formal: full affine replica breaks immediately to idle b when post-release stay loses by > hysteresis");
            // Huge cached prefix still waits when affine replica is full
            check(!server_pool_assign(r, { huge }, prod),
                  "formal: huge cached prefix still waits on full affine replica");
        }

        // Finding #3 regression: joint externality moves 6k waiter off a to spare 100k waiter, while 1-slot 50k does not thrash
        {
            auto med = make_waiter("a", 6000, 0, 320, false, 0, 240000);
            med.affinity_wait_ms = server_pool_wait_ms_for(med, prod);
            r = { rep("a", 2, 0), rep("b", 2, 0) };
            p = server_pool_assign(r, { med, huge }, prod);
            check(p && p->waiter == 0 && r[p->replica].name == "b" && p->reason == SERVER_POOL_REASON_BALANCE && p->saved_ms > prod.hysteresis_ms,
                  "formal: joint externality moves 6k waiter to idle b to spare 100k waiter from 5.8s contention");

            // 1-slot GPUs with 50k and 100k must NOT force a 55s copy when waiting 7.3s for a is faster
            auto large = make_waiter("a", 50000, 0, 320, false, 0, 240000);
            large.affinity_wait_ms = server_pool_wait_ms_for(large, prod);
            r = { rep("a", 1, 0), rep("b", 1, 0) };
            p = server_pool_assign(r, { large, huge }, prod);
            check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal: 1-slot pool keeps 50k on a instead of forcing 55s copy for 100k waiter");
        }

        // Finding #5 regression: committed prefill backlog preserves Bellman consistency across assign steps
        {
            auto heavy_pf = make_waiter("a", 20000, 18000, 320, false, 0, 240000);
            auto short_pf = make_waiter("a", 8000,  100,   320, false, 0, 240000);
            heavy_pf.affinity_wait_ms = server_pool_wait_ms_for(heavy_pf, prod);
            short_pf.affinity_wait_ms = server_pool_wait_ms_for(short_pf, prod);
            r = { rep("a", 2, 0), rep("b", 2, 0) };
            p = server_pool_assign(r, { heavy_pf, short_pf }, prod);
            check(p && p->waiter == 0 && r[p->replica].name == "a" && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal: Bellman step 1 puts heavy_pf on a");
            r[0].in_flight = 1;
            r[0].prefill_backlog_ms = 20000; // 18000 / 900 * 1000
            p_next = server_pool_assign(r, { short_pf }, prod);
            check(p_next && p_next->waiter == 0 && r[p_next->replica].name == "b" && p_next->reason == SERVER_POOL_REASON_BALANCE,
                  "formal: Bellman step 2 honors committed prefill_backlog_ms and moves short_pf to b");
        }

        // Heterogeneous GPUs (muffin x16 vs x1): slow-card contention escapes to fast idle card, not vice versa
        {
            server_pool_cost het = prod;
            het.expect_gen = 320;
            auto rx16 = rep("local@x16", 2, 0);
            rx16.decode_tps = 48.0; rx16.prefill_tps = 850.0;
            auto rx1  = rep("local@x1", 2, 1);
            rx1.decode_tps = 27.0; rx1.prefill_tps = 650.0;
            rx1.priority = 1;
            auto w_x1 = make_waiter("local@x1", 10000, 100, 320, false, 0, 240000);
            p = server_pool_assign({ rx16, rx1 }, { w_x1 }, het);
            check(p && p->replica == 0 && p->reason == SERVER_POOL_REASON_BALANCE && p->saved_ms > het.hysteresis_ms,
                  "formal: 10k follow-up stacked on slow x1 escapes to fast idle x16");

            // Opposite: 4k follow-up stacked on fast x16 stays on x16 rather than moving to slow x1
            rx16.in_flight = 1;
            rx1.in_flight  = 0;
            auto w_x16 = make_waiter("local@x16", 4000, 100, 320, false, 0, 240000);
            p = server_pool_assign({ rx16, rx1 }, { w_x16 }, het);
            check(p && p->replica == 0 && p->reason == SERVER_POOL_REASON_AFFINITY && p->balance_held,
                  "formal: 4k follow-up stacked on fast x16 stays on x16 instead of migrating to slow x1");
        }

        // Finding #7 & #8 regressions: non-finite rates safe, cost-aware deadline matches eff_wait
        {
            server_pool_cost bad = prod;
            bad.contend_scale = std::numeric_limits<double>::infinity();
            r = { rep("a", 2, 0), rep("b", 2, 0) };
            p = server_pool_assign(r, { small }, bad);
            check(p && p->replica == 0 && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal: non-finite contend_scale never produces NaN or breaks idle affinity");

            server_pool_cost fast = base_cost();
            fast.copy_bps = 1.5e9;
            r = { rep("a", 2, 2), rep("b", 2, 0) };
            auto wd = make_waiter("a", 32000, 0, 0, true, 0, 240000);
            check(server_pool_next_deadline_ms(r, { wd }, fast) == 183,
                  "formal: cost-aware deadline uses eff_wait (183 ms) instead of raw affinity_wait_ms (240000 ms)");
        }

        // Round 2 formal regressions:
        // R2-1: unplaced non-legal-wait waiter charged comparable future latency (no phantom discount to break between equal busy GPUs)
        {
            server_pool_cost r2 = base_cost();
            r2.prefill_tps   = 850.0;
            r2.decode_tps    = 44.0;
            r2.contend_scale = 0.8;
            r2.expect_gen    = 320;
            auto ra = rep("a", 2, 1); ra.decode_tps = 44.0; ra.prefill_tps = 850.0;
            auto rb = rep("b", 2, 1); rb.decode_tps = 44.0; rb.prefill_tps = 850.0;
            auto w0 = make_waiter("a", 15000,  0, 320, false, 0, 240000);
            auto w1 = make_waiter("a", 100000, 0, 320, false, 0, 240000);
            auto w2 = make_waiter("",  0,      0, 320, false, 0, 240000);
            w0.affinity_wait_ms = server_pool_wait_ms_for(w0, r2);
            w1.affinity_wait_ms = server_pool_wait_ms_for(w1, r2);
            p = server_pool_assign({ ra, rb }, { w0, w1, w2 }, r2);
            check(p && p->waiter == 0 && p->replica == 0 && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal R2-1: equal busy GPUs keep w0 on affine a instead of paying 17.6s copy to displace cache-less w2");
        }

        // R2-2: wait_latency accounts for batch-queued prefill and fresh occupancy (r.in_flight == 0)
        {
            server_pool_cost r2 = base_cost();
            r2.prefill_tps   = 850.0;
            r2.decode_tps    = 44.0;
            r2.contend_scale = 0.8;
            r2.expect_gen    = 320;
            auto ra = rep("a", 2, 0); ra.decode_tps = 44.0; ra.prefill_tps = 850.0;
            auto rb = rep("b", 2, 0); rb.decode_tps = 44.0; rb.prefill_tps = 850.0;
            auto w0 = make_waiter("a", 31000,  20000, 320, false, 0, 240000);
            auto w1 = make_waiter("a", 100000, 0,     320, false, 0, 240000);
            auto w2 = make_waiter("a", 100000, 0,     320, false, 0, 240000);
            w0.affinity_wait_ms = server_pool_wait_ms_for(w0, r2);
            w1.affinity_wait_ms = server_pool_wait_ms_for(w1, r2);
            w2.affinity_wait_ms = server_pool_wait_ms_for(w2, r2);
            p = server_pool_assign({ ra, rb }, { w0, w1, w2 }, r2);
            check(p && p->waiter == 0 && p->replica == 1 && p->reason == SERVER_POOL_REASON_BALANCE,
                  "formal R2-2: 20k-delta w0 moves to idle b so w1+w2 keep a without stalling w2 behind 23.5s prefill");
        }

        // R2-4 & R2-5: inflight_ext in can_break_full prevents window starvation; ties obey strict hysteresis
        {
            server_pool_cost r2 = base_cost();
            r2.prefill_tps   = 1000.0;
            r2.decode_tps    = 100.0;
            r2.contend_scale = 1.0;
            r2.expect_gen    = 320;
            auto ra = rep("a", 2, 2); ra.decode_tps = 20.0;  ra.prefill_tps = 1000.0;
            auto rb = rep("b", 3, 2); rb.decode_tps = 100.0; rb.prefill_tps = 1000.0;
            auto wa = make_waiter("a", 20000, 0, 320, false, 19999, 20000);
            std::vector<server_pool_waiter> q(8, wa);
            q.push_back(make_waiter("", 0, 0, 320, false, 0, 240000));
            p = server_pool_assign({ ra, rb }, q, r2);
            check(p && p->waiter == 8 && p->replica == 1 && p->reason == SERVER_POOL_REASON_FREE,
                  "formal R2-4: can_break_full includes inflight_ext so 8 waiting affine entries never starve waiter 8");

            // Exact eff_total tie between wait and break must keep waiting (strict hysteresis > 1000 ms)
            auto rb2 = rep("b", 2, 1); rb2.decode_tps = 100.0; rb2.prefill_tps = 1000.0;
            auto wt  = make_waiter("a", 23001, 0, 320, false, 23000, 23001);
            check(!server_pool_assign({ ra, rb2 }, { wt }, r2),
                  "formal R2-5: exact eff_total tie on break vs wait stays waiting to enforce strict hysteresis");
        }

        // R2 anti-ping-pong: heterogeneous x1 (1/2) never breaks onto equally loaded x16 (1/2)
        {
            server_pool_cost het = prod;
            het.expect_gen = 320;
            auto rx16 = rep("local@x16", 2, 1); rx16.decode_tps = 48.0; rx16.prefill_tps = 850.0;
            auto rx1  = rep("local@x1",  2, 1); rx1.decode_tps  = 27.0; rx1.prefill_tps  = 650.0;
            auto w_x1 = make_waiter("local@x1", 3000, 100, 320, false, 0, 240000);
            p = server_pool_assign({ rx16, rx1 }, { w_x1 }, het);
            check(p && p->replica == 1 && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal R2-het: busy x1 (1/2) never breaks onto equally busy x16 (1/2), preventing ping-pong");
            // Idle x1 (0/2) also never breaks onto idle x16 (0/2)
            rx16.in_flight = 0; rx1.in_flight = 0;
            p = server_pool_assign({ rx16, rx1 }, { w_x1 }, het);
            check(p && p->replica == 1 && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal R2-het: idle x1 (0/2) never breaks onto idle x16 (0/2)");
        }

        // Round 3 formal regressions:
        // R3-1: vacating a free affine replica for a heavier batch waiter is allowed on 1/2 busy and 1-slot GPUs
        {
            server_pool_cost het = prod;
            het.expect_gen = 320;
            auto rx16 = rep("local@x16", 2, 1); rx16.decode_tps = 48.0; rx16.prefill_tps = 850.0;
            auto rx1  = rep("local@x1",  2, 1); rx1.decode_tps  = 27.0; rx1.prefill_tps  = 650.0;
            auto w0 = make_waiter("local@x1", 1000,   0, 320, false, 0, 240000);
            auto w1 = make_waiter("local@x1", 100000, 0, 320, false, 0, 240000);
            w0.affinity_wait_ms = server_pool_wait_ms_for(w0, het);
            w1.affinity_wait_ms = server_pool_wait_ms_for(w1, het);
            p = server_pool_assign({ rx16, rx1 }, { w0, w1 }, het);
            check(p && p->waiter == 0 && p->replica == 0 && p->reason == SERVER_POOL_REASON_BALANCE,
                  "formal R3-1a: 1k follow-up vacates 1/2 busy x1 to x16 so 100k follow-up keeps x1");

            auto s1a = rep("a", 1, 0); s1a.decode_tps = 44.0; s1a.prefill_tps = 850.0;
            auto s1b = rep("b", 1, 0); s1b.decode_tps = 44.0; s1b.prefill_tps = 850.0;
            auto sw0 = make_waiter("a", 1000,   0, 320, false, 0, 240000);
            auto sw1 = make_waiter("a", 100000, 0, 320, false, 0, 240000);
            p = server_pool_assign({ s1a, s1b }, { sw0, sw1 }, het);
            check(p && p->waiter == 0 && p->replica == 1 && p->reason == SERVER_POOL_REASON_BALANCE,
                  "formal R3-1b: 1-slot pool vacates a for 100k waiter by moving 1k waiter to idle b");
        }

        // R3-2: with decode balancing off (decode_tps == 0), legal waits clamp to est_slot_release_ms (no phantom 116s break)
        {
            server_pool_cost nod = base_cost();
            nod.prefill_tps = 850.0;
            nod.decode_tps  = 0.0;
            nod.expect_gen  = 0;
            auto ra = rep("a", 2, 1);
            auto rb = rep("b", 2, 0);
            auto w0 = make_waiter("a", 99000,  0, 0, false, 0, 240000);
            auto w1 = make_waiter("a", 100000, 0, 0, false, 0, 240000);
            w0.affinity_wait_ms = server_pool_wait_ms_for(w0, nod);
            w1.affinity_wait_ms = server_pool_wait_ms_for(w1, nod);
            p = server_pool_assign({ ra, rb }, { w0, w1 }, nod);
            check(p && p->waiter == 0 && p->replica == 0 && p->reason == SERVER_POOL_REASON_AFFINITY,
                  "formal R3-2: decode_tps=0 never pays 116s re-prefill copy on 99k waiter");
        }

        // Exhaustive bounded model check across all 2-GPU x 2-slot occupancy states and queue profiles
        {
            int states_checked = 0;
            const int64_t caches[3] = { 0, 3000, 100000 };
            const char * affs[3] = { "", "a", "b" };
            for (int ia = 0; ia <= 2; ia++) {
                for (int ib = 0; ib <= 2; ib++) {
                    std::vector<server_pool_replica> rs = { rep("a", 2, ia), rep("b", 2, ib) };
                    const int tot_free = (2 - ia) + (2 - ib);
                    for (int a0 = 0; a0 < 3; a0++) {
                        for (int c0 = 0; c0 < 3; c0++) {
                            if (a0 == 0 && c0 > 0) continue;
                            auto q0 = make_waiter(affs[a0], caches[c0], 100, 320, false, 0, 240000);
                            q0.affinity_wait_ms = server_pool_wait_ms_for(q0, prod);
                            for (int a1 = 0; a1 < 3; a1++) {
                                for (int c1 = 0; c1 < 3; c1++) {
                                    if (a1 == 0 && c1 > 0) continue;
                                    auto q1 = make_waiter(affs[a1], caches[c1], 100, 320, false, 0, 240000);
                                    q1.affinity_wait_ms = server_pool_wait_ms_for(q1, prod);
                                    auto pick = server_pool_assign(rs, { q0, q1 }, prod);
                                    states_checked++;
                                    if (tot_free == 0) {
                                        check(!pick, "exhaustive: full pool returns nullopt");
                                    } else if (pick) {
                                        check(rs[pick->replica].free_slots() > 0, "exhaustive: capacity safety");
                                        if (pick->reason == SERVER_POOL_REASON_BALANCE) {
                                            check(pick->saved_ms > prod.hysteresis_ms, "exhaustive: strict hysteresis");
                                        }
                                    } else {
                                        // nullopt with free slots only when BOTH waiters legally wait on a full affine replica
                                        for (const auto & ww : std::vector<server_pool_waiter>{ q0, q1 }) {
                                            const int ai = server_pool_find(rs, ww.affine);
                                            check(ai >= 0 && rs[ai].free_slots() == 0 && ww.waited_ms < server_pool_eff_wait_ms(ww, prod),
                                                  "exhaustive: nullopt implies all waiters legally waiting");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            printf("ok: exhaustive 2-GPU model check verified %d states\n", states_checked);
        }
    }

    // Exhaustive randomized property verification across 500 states
    {
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        auto next_u64 = [&]() {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return rng * 2685821657736338717ULL;
        };
        const char * names[3] = { "a", "b", "c" };
        for (int trial = 0; trial < 500; trial++) {
            const size_t nrep = 1 + (size_t) (next_u64() % 3);
            std::vector<server_pool_replica> r;
            int total_free = 0;
            for (size_t ri = 0; ri < nrep; ri++) {
                const int sl = 1 + (int) (next_u64() % 3);
                const int inf = (int) (next_u64() % (sl + 1));
                const bool ready = (next_u64() % 6) != 0;
                const bool drain = (next_u64() % 8) == 0;
                auto rr = rep(names[ri], sl, inf, ready, drain);
                rr.priority = (int) (next_u64() % 3);
                if (rr.takes_requests()) {
                    total_free += rr.free_slots();
                }
                r.push_back(rr);
            }
            server_pool_cost c;
            c.prefill_tps        = (next_u64() % 5 == 0) ? 0.0 : 900.0;
            c.decode_tps         = (next_u64() % 2 == 0) ? 0.0 : 40.0;
            c.contend_scale      = (next_u64() % 3 == 0) ? 0.0 : 1.0;
            c.kv_bytes_per_token = 8560.0;
            c.copy_bps           = (next_u64() % 2 == 0) ? 0.0 : 1.5e9;
            c.hysteresis_ms      = 1000;
            c.wait_cap_ms        = 240000;

            const size_t nq = 1 + (size_t) (next_u64() % 6);
            std::vector<server_pool_waiter> q;
            for (size_t qi = 0; qi < nq; qi++) {
                const int aff_sel = (int) (next_u64() % (nrep + 1));
                const char * aff = aff_sel == 0 ? "" : names[aff_sel - 1];
                const int64_t cached = (aff_sel == 0 || (next_u64() % 4 == 0)) ? 0 : (int64_t) (1 + (next_u64() % 64000));
                const int64_t delta  = (int64_t) (next_u64() % 8000);
                const int64_t gen    = (int64_t) (next_u64() % 3000);
                const bool disk      = (next_u64() % 2) == 0;
                const int64_t waited = (int64_t) (next_u64() % 60000);
                auto w = make_waiter(aff, cached, delta, gen, disk, waited, 240000);
                w.affinity_wait_ms = server_pool_wait_ms_for(w, c);
                q.push_back(w);
            }

            auto p = server_pool_assign(r, q, c);
            if (total_free == 0) {
                check(!p, "prop: no free slots implies nullopt");
                continue;
            }
            if (!p) {
                // every waiter in the queue must be legally waiting on a full live affine replica
                for (size_t qi = 0; qi < q.size(); qi++) {
                    const int ai = server_pool_find(r, q[qi].affine);
                    const bool lw = ai >= 0 && r[ai].takes_requests() && r[ai].free_slots() == 0 &&
                                    q[qi].waited_ms < server_pool_eff_wait_ms(q[qi], c);
                    check(lw, "prop: nullopt with free slots only when every waiter legally waits");
                }
                continue;
            }
            // P1: capacity & readiness safety
            check(p->waiter < q.size() && p->replica < r.size(), "prop: pick indices in bounds");
            check(r[p->replica].takes_requests() && r[p->replica].free_slots() > 0, "prop: picked replica takes requests and has free slot");
            // P2: every skipped earlier waiter must be legally waiting
            for (size_t qi = 0; qi < p->waiter; qi++) {
                const int ai = server_pool_find(r, q[qi].affine);
                const bool lw = ai >= 0 && r[ai].takes_requests() && r[ai].free_slots() == 0 &&
                                q[qi].waited_ms < server_pool_eff_wait_ms(q[qi], c);
                check(lw, "prop: skipped earlier waiter is legally waiting");
            }
            // P3: strict hysteresis on balance breaks and reason consistency
            const auto & pw = q[p->waiter];
            const int ai = server_pool_find(r, pw.affine);
            if (p->reason == SERVER_POOL_REASON_BALANCE) {
                check(ai >= 0 && p->replica != (size_t) ai && r[ai].takes_requests() &&
                      (r[ai].free_slots() > 0 || pw.waited_ms < server_pool_eff_wait_ms(pw, c)),
                      "prop: balance break only off live affine with free slot or unexpired wait");
                check(pw.cached_tokens > 0, "prop: balance break requires cached_tokens > 0");
                check(p->saved_ms > c.hysteresis_ms, "prop: balance break obeys strict hysteresis");
                check(!p->balance_held, "prop: balance break does not set balance_held");
            } else if (p->reason == SERVER_POOL_REASON_AFFINITY) {
                check(ai >= 0 && p->replica == (size_t) ai, "prop: affinity matches affine replica");
                check(p->copy_ms == 0 && p->saved_ms == 0, "prop: affinity pays no copy or balance savings");
            } else if (p->reason == SERVER_POOL_REASON_SPILL) {
                check(ai >= 0 && p->replica != (size_t) ai, "prop: spill leaves affine replica");
                check(!r[ai].takes_requests() || (r[ai].free_slots() == 0 && pw.waited_ms >= server_pool_eff_wait_ms(pw, c)),
                      "prop: spill only when affine unavailable or wait expired");
            } else {
                check(ai < 0, "prop: free only when no affine replica in pool");
            }
        }
        printf("ok: 500 randomized property trials passed all invariants\n");
    }

    printf("all ok\n");
    return 0;
}
