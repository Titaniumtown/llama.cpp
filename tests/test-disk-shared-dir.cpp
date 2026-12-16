// Rules for several llama-server processes sharing one --cache-disk-dir: the tmp-file
// sweep, the claim of an entry, and the index refresh against the directory.
//
// Build and run without a model:
//   g++ -std=c++17 -Itools/server -o /tmp/t tests/test-disk-shared-dir.cpp && /tmp/t
#include "server-prompt-cache-shared.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace fs = std::filesystem;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
    printf("ok: %s\n", what);
}

static void touch(const fs::path & p, const std::string & body = "x") {
    std::ofstream(p, std::ios::binary) << body;
}

static bool has(const std::vector<std::string> & v, const std::string & s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

int main() {
    const long self = 1000;
    const long live = 4242;
    const auto alive = [&](long pid) { return pid == live; };

    const fs::path dir = fs::temp_directory_path() / ("test-disk-shared-dir-" + std::to_string(server_prompt_cache_self_pid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string d = dir.string();

    // names
    {
        const auto t = server_prompt_cache_parse_transient("/c/12-ab.bin.tmp.4242");
        check(t.kind == server_prompt_cache_transient_kind::tmp && t.pid == 4242 && t.base == "/c/12-ab.bin",
              "an entry tmp name carries its writer's pid");
        const auto s = server_prompt_cache_parse_transient("/c/12-ab.bin.agent.tmp.7");
        check(s.kind == server_prompt_cache_transient_kind::tmp && s.pid == 7 && s.base == "/c/12-ab.bin.agent",
              "a sidecar tmp name carries its writer's pid");
        const auto c = server_prompt_cache_parse_transient("/c/12-ab.bin.claim.9");
        check(c.kind == server_prompt_cache_transient_kind::claim && c.pid == 9 && c.base == "/c/12-ab.bin",
              "a claim name carries its owner's pid");
        check(server_prompt_cache_parse_transient("/c/12-ab.bin.tmp").kind == server_prompt_cache_transient_kind::none,
              "a tmp name without a pid is not transient");
        check(server_prompt_cache_parse_transient("/c/12-ab.bin.tmp.x1").kind == server_prompt_cache_transient_kind::none,
              "a non-numeric pid is not transient");
        check(server_prompt_cache_parse_transient("/c/12-ab.txt.tmp.5").kind == server_prompt_cache_transient_kind::none,
              "a tmp of something that is not an entry is not transient");
        check(server_prompt_cache_parse_transient("/c/12-ab.bin").kind == server_prompt_cache_transient_kind::none,
              "an entry is not transient");
        check(!server_prompt_cache_is_entry_path(server_prompt_cache_tmp_path("/c/12-ab.bin", 5)) &&
              !server_prompt_cache_is_entry_path(server_prompt_cache_claim_path("/c/12-ab.bin", 5)),
              "tmp and claim files are never entries");
        check(server_prompt_cache_pid_alive(server_prompt_cache_self_pid()), "this process is alive");
    }

    // sweep
    {
        touch(dir / "1-aa.bin");
        touch(dir / "1-aa.bin.agent");
        touch(dir / "2-bb.bin.tmp.4242");   // writer alive
        touch(dir / "3-cc.bin.tmp.4243");   // writer dead
        touch(dir / "4-dd.bin.agent.tmp.4243");
        touch(dir / "5-ee.bin.tmp");        // old naming, no pid
        touch(dir / "6-ff.bin.claim.4242"); // claimed by a live process
        touch(dir / "7-gg.bin.claim.4243", "entry"); // claimer died: entry returns
        touch(dir / "8-hh.bin");
        touch(dir / "8-hh.bin.claim.4243"); // the name is taken again: claim dropped
        touch(dir / "9-ii.bin.tmp.1000");   // this process's pid from an earlier life

        const auto res = server_prompt_cache_sweep_dir(d, self, alive);

        check(fs::exists(dir / "2-bb.bin.tmp.4242"), "a live writer's tmp file is spared");
        check(fs::exists(dir / "6-ff.bin.claim.4242"), "a live process's claim is spared");
        check(!fs::exists(dir / "3-cc.bin.tmp.4243"), "a dead writer's tmp file is removed");
        check(!fs::exists(dir / "4-dd.bin.agent.tmp.4243"), "a dead writer's sidecar tmp file is removed");
        check(!fs::exists(dir / "5-ee.bin.tmp"), "a tmp file without a pid is removed");
        check(!fs::exists(dir / "9-ii.bin.tmp.1000"), "a tmp file with this process's own pid is removed at startup");
        check(fs::exists(dir / "7-gg.bin") && !fs::exists(dir / "7-gg.bin.claim.4243"),
              "a dead process's claim goes back to the entry name");
        check(!fs::exists(dir / "8-hh.bin.claim.4243") && fs::exists(dir / "8-hh.bin"),
              "a dead claim is dropped when the entry name is taken");
        check(fs::exists(dir / "1-aa.bin") && fs::exists(dir / "1-aa.bin.agent"), "entries and sidecars are not swept");
        check(res.spared == 2 && res.restored == 1 && res.removed == 5, "the sweep counts what it did");
    }

    // claim
    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        const std::string e = (dir / "10-xx.bin").string();
        touch(e, "payload");

        check(server_prompt_cache_claim(e, 11), "the first claimant gets the entry");
        check(!server_prompt_cache_claim(e, 12), "the second claimant sees a miss");
        check(!fs::exists(e) && fs::exists(server_prompt_cache_claim_path(e, 11)), "the claim moved the entry to the claimant's name");
        check(!server_prompt_cache_release(e, 12), "only the claimant can release");
        check(server_prompt_cache_release(e, 11) && fs::exists(e), "a release puts the entry back");
        check(server_prompt_cache_claim(e, 12), "after a release the next claimant wins");
    }

    // sidecars
    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        const std::string e = (dir / "20-yy.bin").string();
        const std::string side = server_prompt_cache_sidecar_path(e);
        touch(e, "payload");
        touch(side, "agent\tsession\n");

        check(server_prompt_cache_claim(e, live), "another process claims the entry");
        check(!server_prompt_cache_remove_entry(e) && fs::exists(side),
              "a prune of an entry another process claimed leaves its sidecar");
        check(!server_prompt_cache_remove_claimed(e, self) && fs::exists(side),
              "dropping a claim this process does not hold leaves the sidecar");
        check(server_prompt_cache_remove_claimed(e, live) && !fs::exists(side),
              "consuming a claim removes the claim and its sidecar");

        touch(e, "payload");
        touch(side, "agent\tsession\n");
        check(server_prompt_cache_remove_entry(e) && !fs::exists(e) && !fs::exists(side),
              "removing an entry in place removes its sidecar");
    }

    // index refresh
    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        touch(dir / "1-aa.bin", "aaaa");
        touch(dir / "2-bb.bin", "bb");
        touch(dir / "2-bb.bin.agent");
        touch(dir / "3-cc.bin.tmp.4242");

        auto list = server_prompt_cache_list_dir(d, self);
        check(list.entries.size() == 2 && list.complete, "a listing holds the entries and neither sidecars nor tmp files");

        std::vector<server_prompt_cache_known> known;
        for (const auto & e : list.entries) {
            known.push_back({ e.path, e.size });
        }
        auto none = server_prompt_cache_index_diff(known, list, self);
        check(none.added.empty() && none.vanished.empty() && none.resized.empty(), "an unchanged directory changes nothing");

        // another process finishes a write and another consumes an entry
        fs::rename(dir / "3-cc.bin.tmp.4242", dir / "3-cc.bin");
        fs::remove(dir / "1-aa.bin");
        list = server_prompt_cache_list_dir(d, self);
        auto ch = server_prompt_cache_index_diff(known, list, self);
        check(ch.added.size() == 1 && has(ch.added, (dir / "3-cc.bin").string()), "an entry written by another process is picked up");
        check(ch.vanished.size() == 1 && has(ch.vanished, (dir / "1-aa.bin").string()), "an entry that vanished is dropped");

        // an entry this process claimed is being read, not gone
        fs::rename(dir / "2-bb.bin", server_prompt_cache_claim_path((dir / "2-bb.bin").string(), self));
        list = server_prompt_cache_list_dir(d, self);
        ch = server_prompt_cache_index_diff(known, list, self);
        check(!has(ch.vanished, (dir / "2-bb.bin").string()), "an entry claimed by this process is kept");

        // another process's claim hides the entry from this one
        fs::rename(server_prompt_cache_claim_path((dir / "2-bb.bin").string(), self), server_prompt_cache_claim_path((dir / "2-bb.bin").string(), live));
        list = server_prompt_cache_list_dir(d, self);
        ch = server_prompt_cache_index_diff(known, list, self);
        check(has(ch.vanished, (dir / "2-bb.bin").string()), "an entry claimed by another process is dropped");

        // a file rewritten under the same name with another size
        fs::rename(server_prompt_cache_claim_path((dir / "2-bb.bin").string(), live), dir / "2-bb.bin");
        touch(dir / "2-bb.bin", "bbbbbb");
        list = server_prompt_cache_list_dir(d, self);
        ch = server_prompt_cache_index_diff(known, list, self);
        check(ch.resized.size() == 1 && ch.resized[0].size == 6, "a rewritten entry reports its new size");
    }

    // when to rescan
    {
        const int64_t s = 1000000000;
        server_prompt_cache_dir_scan last;
        check(server_prompt_cache_dir_scan_due(last, 5 * s), "a directory never scanned is scanned");

        last = server_prompt_cache_dir_scanned(5 * s, 100 * s, true);
        check(!server_prompt_cache_dir_scan_due(last, 5 * s), "an unchanged mtime needs no scan");
        check(server_prompt_cache_dir_scan_due(last, 6 * s), "a changed mtime needs a scan");

        last = server_prompt_cache_dir_scanned(100 * s, 100 * s + s / 10, true);
        check(server_prompt_cache_dir_scan_due(last, 100 * s), "a scan right after the last change is not final");

        last = server_prompt_cache_dir_scanned(5 * s, 100 * s, false);
        check(server_prompt_cache_dir_scan_due(last, 5 * s), "an incomplete listing is repeated");
    }

    fs::remove_all(dir);
    printf("PASS\n");
    return 0;
}
