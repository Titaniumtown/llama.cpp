#pragma once

// rules for several llama-server processes sharing one --cache-disk-dir. nothing here
// depends on the server's types, so tests/test-disk-shared-dir.cpp runs it without a model

#include "server-prompt-cache-disk.h"

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

static inline long server_prompt_cache_self_pid() {
#ifdef _WIN32
    return (long) _getpid();
#else
    return (long) getpid();
#endif
}

// without a way to tell, a writer counts as alive and its files are left alone
static inline bool server_prompt_cache_pid_alive(long pid) {
#ifdef _WIN32
    (void) pid;

    return true;
#else
    if (pid <= 0) {
        return false;
    }

    return kill((pid_t) pid, 0) == 0 || errno == EPERM;
#endif
}

static inline bool server_prompt_cache_is_sidecar_path(const std::string & path) {
    static const char k_suffix[] = ".agent";
    const std::size_t n = sizeof(k_suffix) - 1;

    return path.size() > n + 1 && path[path.size() - n - 1] != '/' && path.compare(path.size() - n, n, k_suffix) == 0;
}

// "<entry>.bin.tmp.<pid>" is a write in flight, "<entry>.bin.claim.<pid>" is an entry one
// process took out of the index to read it. "<entry>.bin.agent.tmp.<pid>" is a sidecar write.
static inline std::string server_prompt_cache_tmp_path(const std::string & path, long pid) {
    return path + ".tmp." + std::to_string(pid);
}

static inline std::string server_prompt_cache_claim_path(const std::string & path, long pid) {
    return path + ".claim." + std::to_string(pid);
}

enum class server_prompt_cache_transient_kind { none, tmp, claim };

struct server_prompt_cache_transient {
    server_prompt_cache_transient_kind kind = server_prompt_cache_transient_kind::none;
    long        pid = 0;
    std::string base; // the entry or sidecar path the transient file belongs to
};

static inline server_prompt_cache_transient server_prompt_cache_parse_transient(const std::string & path) {
    server_prompt_cache_transient out;

    const std::size_t dot = path.rfind('.');
    if (dot == std::string::npos || dot + 1 >= path.size() || path.size() - dot - 1 > 9) {
        return out;
    }

    long pid = 0;
    for (std::size_t i = dot + 1; i < path.size(); i++) {
        if (path[i] < '0' || path[i] > '9') {
            return out;
        }
        pid = pid * 10 + (path[i] - '0');
    }

    const std::string head = path.substr(0, dot);
    const auto ends = [&](const char * suffix) {
        const std::string s(suffix);

        return head.size() > s.size() && head.compare(head.size() - s.size(), s.size(), s) == 0;
    };

    if (ends(".tmp")) {
        out.base = head.substr(0, head.size() - 4);
        out.kind = server_prompt_cache_transient_kind::tmp;
        if (!server_prompt_cache_is_entry_path(out.base) && !server_prompt_cache_is_sidecar_path(out.base)) {
            return {};
        }
    } else if (ends(".claim")) {
        out.base = head.substr(0, head.size() - 6);
        out.kind = server_prompt_cache_transient_kind::claim;
        if (!server_prompt_cache_is_entry_path(out.base)) {
            return {};
        }
    } else {
        return out;
    }

    out.pid = pid;

    return out;
}

enum class server_prompt_cache_sweep_act { keep, remove, restore };

// what disk_init does with a file that is neither an entry nor a sidecar. a transient file
// is spared while its writer lives; a pid equal to self_pid is a previous process that had
// this pid, as nothing of this process runs yet. a claim whose process died holds an intact
// entry, so it goes back to the entry name instead of being deleted.
template <typename Alive>
static inline server_prompt_cache_sweep_act server_prompt_cache_sweep_action(const std::string & path, long self_pid,
        const Alive & alive) {
    const auto tr = server_prompt_cache_parse_transient(path);

    if (tr.kind == server_prompt_cache_transient_kind::none) {
        return server_prompt_cache_sweep_act::remove;
    }
    if (tr.pid != self_pid && alive(tr.pid)) {
        return server_prompt_cache_sweep_act::keep;
    }

    return tr.kind == server_prompt_cache_transient_kind::claim ? server_prompt_cache_sweep_act::restore
                                                                : server_prompt_cache_sweep_act::remove;
}

struct server_prompt_cache_sweep_result {
    std::size_t removed  = 0;
    std::size_t spared   = 0;
    std::size_t restored = 0;
};

template <typename Alive>
static inline server_prompt_cache_sweep_result server_prompt_cache_sweep_dir(const std::string & dir, long self_pid,
        const Alive & alive) {
    server_prompt_cache_sweep_result res;
    std::vector<std::string> paths;
    std::error_code ec;

    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string path = it->path().string();
        if (!server_prompt_cache_is_entry_path(path) && !server_prompt_cache_is_sidecar_path(path)) {
            paths.push_back(path);
        }
    }

    for (const auto & path : paths) {
        switch (server_prompt_cache_sweep_action(path, self_pid, alive)) {
            case server_prompt_cache_sweep_act::keep:
                res.spared++;
                break;
            case server_prompt_cache_sweep_act::remove:
                std::filesystem::remove(path, ec);
                res.removed++;
                break;
            case server_prompt_cache_sweep_act::restore: {
                const auto base = server_prompt_cache_parse_transient(path).base;
                if (!std::filesystem::exists(base, ec)) {
                    std::filesystem::rename(path, base, ec);
                    if (!ec) {
                        res.restored++;
                        break;
                    }
                }
                std::filesystem::remove(path, ec);
                res.removed++;
                break;
            }
        }
    }

    return res;
}

// take an entry out of the directory's namespace before reading it. rename is atomic, so of
// several claimants exactly one succeeds and the rest see the entry as missing
static inline bool server_prompt_cache_claim(const std::string & path, long pid) {
    std::error_code ec;
    std::filesystem::rename(path, server_prompt_cache_claim_path(path, pid), ec);

    return !ec;
}

// put a claimed entry back under its name; false if there was no claim
static inline bool server_prompt_cache_release(const std::string & path, long pid) {
    std::error_code ec;
    std::filesystem::rename(server_prompt_cache_claim_path(path, pid), path, ec);

    return !ec;
}

static inline std::string server_prompt_cache_sidecar_path(const std::string & path) {
    return path + ".agent";
}

// the sidecar follows the entry only when this call removed the entry: a false return
// means another process took the name (a claim, or an unlink), and the sidecar is theirs
static inline bool server_prompt_cache_remove_entry(const std::string & path) {
    std::error_code ec;
    if (!std::filesystem::remove(path, ec) || ec) {
        return false;
    }
    std::filesystem::remove(server_prompt_cache_sidecar_path(path), ec);

    return true;
}

// consume this process's own claim of an entry, sidecar included
static inline bool server_prompt_cache_remove_claimed(const std::string & path, long pid) {
    std::error_code ec;
    if (!std::filesystem::remove(server_prompt_cache_claim_path(path, pid), ec) || ec) {
        return false;
    }
    std::filesystem::remove(server_prompt_cache_sidecar_path(path), ec);

    return true;
}

struct server_prompt_cache_listed {
    std::string path;
    std::size_t size = 0;
};

struct server_prompt_cache_listing {
    std::vector<server_prompt_cache_listed> entries;
    std::set<std::string> own_claims; // claim files of this process
    bool complete = true;             // false: the directory could not be read to its end
};

static inline server_prompt_cache_listing server_prompt_cache_list_dir(const std::string & dir, long self_pid) {
    server_prompt_cache_listing out;
    std::error_code ec;

    std::filesystem::directory_iterator it(dir, ec);
    const std::filesystem::directory_iterator end;

    for (; !ec && it != end; it.increment(ec)) {
        const std::string path = it->path().string();

        if (server_prompt_cache_is_entry_path(path)) {
            std::error_code sec;
            const auto size = it->file_size(sec);
            if (!sec) {
                out.entries.push_back({ path, (std::size_t) size });
            }
            continue;
        }

        const auto tr = server_prompt_cache_parse_transient(path);
        if (tr.kind == server_prompt_cache_transient_kind::claim && tr.pid == self_pid) {
            out.own_claims.insert(path);
        }
    }

    out.complete = !ec;

    return out;
}

struct server_prompt_cache_known {
    std::string path;
    std::size_t size = 0;
};

struct server_prompt_cache_change {
    std::vector<std::string>                added;    // on disk, not indexed: header to read
    std::vector<server_prompt_cache_listed> resized;  // indexed, size on disk differs
    std::vector<std::string>                vanished; // indexed, gone from disk
};

// an entry this process holds a claim on is not gone: it is being read and will be
// released or consumed
static inline server_prompt_cache_change server_prompt_cache_index_diff(const std::vector<server_prompt_cache_known> & known,
        const server_prompt_cache_listing & listing, long self_pid) {
    server_prompt_cache_change out;

    std::unordered_map<std::string, std::size_t> on_disk;
    on_disk.reserve(listing.entries.size());
    for (const auto & e : listing.entries) {
        on_disk[e.path] = e.size;
    }

    std::set<std::string> indexed;
    for (const auto & k : known) {
        indexed.insert(k.path);

        const auto it = on_disk.find(k.path);
        if (it == on_disk.end()) {
            if (listing.own_claims.count(server_prompt_cache_claim_path(k.path, self_pid)) == 0) {
                out.vanished.push_back(k.path);
            }
        } else if (it->second != k.size) {
            out.resized.push_back({ k.path, it->second });
        }
    }

    for (const auto & e : listing.entries) {
        if (indexed.count(e.path) == 0) {
            out.added.push_back(e.path);
        }
    }

    return out;
}

// the directory's mtime says whether anything was created, renamed or unlinked in it. the
// kernel stamps it from a clock that ticks every few ms, so a change right after a scan can
// carry the mtime the scan already recorded: a scan counts as final only when it started
// this much later than the mtime it saw
static constexpr int64_t SERVER_PROMPT_CACHE_DIR_SETTLE_NS = 1000000000;

struct server_prompt_cache_dir_scan {
    int64_t mtime_ns = -1;
    bool    settled  = false;
};

static inline bool server_prompt_cache_dir_scan_due(const server_prompt_cache_dir_scan & last, int64_t mtime_ns) {
    return !last.settled || last.mtime_ns != mtime_ns;
}

static inline server_prompt_cache_dir_scan server_prompt_cache_dir_scanned(int64_t mtime_ns, int64_t scan_start_ns, bool complete) {
    server_prompt_cache_dir_scan out;
    out.mtime_ns = mtime_ns;
    out.settled  = complete && scan_start_ns - mtime_ns >= SERVER_PROMPT_CACHE_DIR_SETTLE_NS;

    return out;
}

static inline int64_t server_prompt_cache_file_time_ns(std::filesystem::file_time_type t) {
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

static inline int64_t server_prompt_cache_file_now_ns() {
    return server_prompt_cache_file_time_ns(std::filesystem::file_time_type::clock::now());
}
