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
    printf("all ok\n");
    return 0;
}
