#pragma once

// Dispatch policy of a router replica pool and the text helpers of its metrics.
// Pure functions and containers: no locks, no clocks, no I/O, so they are unit tested alone.

#include <algorithm>
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// one replica of a pool as the policy sees it
struct server_pool_replica {
    std::string name;
    bool ready     = false; // child up, slot count known, not stopping
    bool draining  = false;
    int  slots     = 1;
    int  in_flight = 0;
    int  priority  = 0; // tie-break: lower first

    bool takes_requests() const { return ready && !draining; }
    int  free_slots()     const { return std::max(0, slots - in_flight); }
};

// a request waiting for a slot, in arrival order
struct server_pool_waiter {
    std::string affine;                // replica that served its session last, empty when unknown
    int64_t     waited_ms         = 0;
    int64_t     affinity_wait_ms  = 0; // how long it waits for `affine` before it spills
};

// bytes of a request body per prompt token, for the estimate below (median of agent traffic)
static constexpr double SERVER_POOL_BYTES_PER_TOKEN = 3.5;

// how long a request waits for its affine replica: as long as re-processing its prompt on another
// replica would take, up to cap_ms. Waiting longer than a spill costs never pays, and a spill
// that costs more than the wait can be avoided. prefill_tps <= 0 waits cap_ms for every request.
inline int64_t server_pool_affinity_wait_ms(size_t prompt_bytes, int64_t cap_ms, double prefill_tps) {
    if (prefill_tps <= 0) {
        return cap_ms;
    }
    const double ms = (double) prompt_bytes / SERVER_POOL_BYTES_PER_TOKEN / prefill_tps * 1000.0;
    return std::min<int64_t>(cap_ms, (int64_t) ms);
}

enum server_pool_reason {
    SERVER_POOL_REASON_AFFINITY, // the replica that served the session last
    SERVER_POOL_REASON_FREE,     // a free slot, the request had no replica to prefer
    SERVER_POOL_REASON_SPILL,    // a free slot on another replica than the affine one
};

inline const char * server_pool_reason_to_string(server_pool_reason reason) {
    switch (reason) {
        case SERVER_POOL_REASON_AFFINITY: return "affinity";
        case SERVER_POOL_REASON_FREE:     return "free";
        case SERVER_POOL_REASON_SPILL:    return "spill";
    }
    return "free";
}

struct server_pool_choice {
    enum kind_t {
        PLACE,         // send it to replicas[index]
        WAIT_AFFINE,   // keep waiting for the affine replica, later requests may go ahead
        WAIT,          // no replica has a free slot
    } kind = WAIT;
    size_t             index  = 0;
    server_pool_reason reason = SERVER_POOL_REASON_FREE;
};

inline int server_pool_find(const std::vector<server_pool_replica> & replicas, const std::string & name) {
    if (name.empty()) {
        return -1;
    }
    for (size_t i = 0; i < replicas.size(); i++) {
        if (replicas[i].name == name) {
            return (int) i;
        }
    }
    return -1;
}

// the rules for one request:
//  1. the affine replica takes requests and has a free slot: it
//  2. the affine replica takes requests, but waited_ms < affinity_wait_ms: keep waiting for it
//  3. the replica that takes requests with the most free slots (ties: fewest in flight, lowest priority, then name)
//  4. wait
inline server_pool_choice server_pool_choose(
        const std::vector<server_pool_replica> & replicas,
        const server_pool_waiter & waiter) {
    server_pool_choice out;
    const int affine = server_pool_find(replicas, waiter.affine);

    if (affine >= 0 && replicas[affine].takes_requests()) {
        if (replicas[affine].free_slots() > 0) {
            out.kind   = server_pool_choice::PLACE;
            out.index  = (size_t) affine;
            out.reason = SERVER_POOL_REASON_AFFINITY;
            return out;
        }
        if (waiter.waited_ms < waiter.affinity_wait_ms) {
            out.kind = server_pool_choice::WAIT_AFFINE;
            return out;
        }
    }

    int best = -1;
    for (size_t i = 0; i < replicas.size(); i++) {
        const auto & r = replicas[i];
        if (!r.takes_requests() || r.free_slots() == 0) {
            continue;
        }
        if (best < 0) {
            best = (int) i;
            continue;
        }
        const auto & b = replicas[best];
        if (r.free_slots() != b.free_slots() ? r.free_slots() > b.free_slots()
          : r.in_flight    != b.in_flight    ? r.in_flight    < b.in_flight
          : r.priority     != b.priority     ? r.priority     < b.priority
                                             : r.name         < b.name) {
            best = (int) i;
        }
    }
    if (best < 0) {
        return out; // WAIT
    }
    out.kind   = server_pool_choice::PLACE;
    out.index  = (size_t) best;
    out.reason = affine >= 0 ? SERVER_POOL_REASON_SPILL : SERVER_POOL_REASON_FREE;
    return out;
}

struct server_pool_pick {
    size_t             waiter  = 0; // index in the FIFO queue
    size_t             replica = 0;
    server_pool_reason reason  = SERVER_POOL_REASON_FREE;
};

// the request to place next, nullopt when none can be placed now.
// The first request in line goes first. A later one goes ahead of it only while the earlier one
// waits for its affine replica (rule 2): the earlier one is not blocked by a lack of free slots.
inline std::optional<server_pool_pick> server_pool_next(
        const std::vector<server_pool_replica> & replicas,
        const std::vector<server_pool_waiter> & queue) {
    for (size_t i = 0; i < queue.size(); i++) {
        const server_pool_choice c = server_pool_choose(replicas, queue[i]);
        if (c.kind == server_pool_choice::PLACE) {
            return server_pool_pick{ i, c.index, c.reason };
        }
        if (c.kind == server_pool_choice::WAIT) {
            return std::nullopt; // no free slot anywhere, nobody behind it can be placed either
        }
    }
    return std::nullopt;
}

// milliseconds until the first request that waits for its affine replica gives up on it,
// -1 when no request is in that state
inline int64_t server_pool_next_deadline_ms(
        const std::vector<server_pool_replica> & replicas,
        const std::vector<server_pool_waiter> & queue) {
    int64_t out = -1;
    for (const auto & w : queue) {
        if (server_pool_choose(replicas, w).kind != server_pool_choice::WAIT_AFFINE) {
            continue;
        }
        const int64_t left = std::max<int64_t>(0, w.affinity_wait_ms - w.waited_ms);
        out = out < 0 ? left : std::min(out, left);
    }
    return out;
}

// session key -> replica that served it last, the least recently used key goes first
struct server_pool_affinity {
    explicit server_pool_affinity(size_t capacity = 8192) : capacity(capacity) {}

    std::string get(const std::string & key) {
        auto it = index.find(key);
        if (it == index.end()) {
            return {};
        }
        order.splice(order.begin(), order, it->second);
        return it->second->second;
    }

    void put(const std::string & key, const std::string & replica) {
        if (key.empty()) {
            return;
        }
        auto it = index.find(key);
        if (it != index.end()) {
            it->second->second = replica;
            order.splice(order.begin(), order, it->second);
            return;
        }
        order.emplace_front(key, replica);
        index[key] = order.begin();
        if (order.size() > capacity) {
            index.erase(order.back().first);
            order.pop_back();
        }
    }

    size_t size() const { return order.size(); }

private:
    using entry_t = std::pair<std::string, std::string>;
    size_t                                                      capacity;
    std::list<entry_t>                                          order;
    std::unordered_map<std::string, std::list<entry_t>::iterator> index;
};

//
// metrics text
//

inline std::string server_pool_label_escape(const std::string & value) {
    std::string out;
    for (char c : value) {
        if (c == '\\' || c == '"') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out += c;
        }
    }
    return out;
}

// add replica="<replica>" to a sample line: `name value`, `name{a="b"} value`, `name{} value`
inline std::string server_pool_label_sample(const std::string & line, const std::string & replica) {
    const std::string label = "replica=\"" + server_pool_label_escape(replica) + "\"";
    size_t i = 0;
    while (i < line.size() && line[i] != '{' && line[i] != ' ' && line[i] != '\t') {
        i++;
    }
    if (i >= line.size() || line[i] != '{') {
        return line.substr(0, i) + "{" + label + "}" + line.substr(i);
    }
    // find the closing brace outside quoted label values
    size_t j = i + 1;
    bool in_quote = false;
    for (; j < line.size(); j++) {
        const char c = line[j];
        if (in_quote) {
            if (c == '\\') {
                j++;
            } else if (c == '"') {
                in_quote = false;
            }
        } else if (c == '"') {
            in_quote = true;
        } else if (c == '}') {
            break;
        }
    }
    if (j >= line.size()) {
        return line; // malformed, keep it as it is
    }
    const bool empty = line.find_first_not_of(" \t", i + 1) == j;
    return line.substr(0, j) + (empty ? "" : ",") + label + line.substr(j);
}

// merge the /metrics texts of several replicas: every sample gets a replica label, HELP and TYPE
// appear once per metric name, and the samples of one name stay together
inline std::string server_pool_merge_metrics(const std::vector<std::pair<std::string, std::string>> & texts) {
    struct family_t {
        std::string              name;
        std::string              help;
        std::string              type;
        std::vector<std::string> samples;
    };
    std::vector<family_t>              families;
    std::map<std::string, size_t>      by_name;

    auto family_of = [&](const std::string & name) -> family_t & {
        auto it = by_name.find(name);
        if (it == by_name.end()) {
            it = by_name.emplace(name, families.size()).first;
            families.push_back({ name, "", "", {} });
        }
        return families[it->second];
    };

    for (const auto & [replica, text] : texts) {
        std::string current; // the metric name of the last HELP or TYPE line
        size_t pos = 0;
        while (pos < text.size()) {
            size_t end = text.find('\n', pos);
            if (end == std::string::npos) {
                end = text.size();
            }
            std::string line = text.substr(pos, end - pos);
            pos = end + 1;
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            if (line[0] == '#') {
                const bool help = line.compare(0, 7, "# HELP ") == 0;
                const bool type = line.compare(0, 7, "# TYPE ") == 0;
                if (!help && !type) {
                    continue;
                }
                const size_t b = 7;
                const size_t e = line.find(' ', b);
                const std::string name = line.substr(b, e == std::string::npos ? std::string::npos : e - b);
                family_t & f = family_of(name);
                std::string & slot = help ? f.help : f.type;
                if (slot.empty()) {
                    slot = line;
                }
                current = name;
                continue;
            }
            size_t n = 0;
            while (n < line.size() && line[n] != '{' && line[n] != ' ' && line[n] != '\t') {
                n++;
            }
            const std::string sample_name = line.substr(0, n);
            // a histogram or summary sample carries a suffix after its family name
            const bool in_current = !current.empty() &&
                (sample_name == current || sample_name.compare(0, current.size() + 1, current + "_") == 0);
            family_t & f = family_of(in_current ? current : sample_name);
            f.samples.push_back(server_pool_label_sample(line, replica));
        }
    }

    std::string out;
    for (const auto & f : families) {
        if (f.samples.empty()) {
            continue;
        }
        if (!f.help.empty()) {
            out += f.help + "\n";
        }
        if (!f.type.empty()) {
            out += f.type + "\n";
        }
        for (const auto & s : f.samples) {
            out += s + "\n";
        }
    }
    return out;
}
