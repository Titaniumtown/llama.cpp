#!/usr/bin/env python3
"""Check which SYCL graph-pattern matchers fire on a model's prefill and decode graphs.

Starts llama-server with GGML_SYCL_FUSION_CENSUS=1 (one census line per graph), runs a fixed
workload (a two-ubatch prompt, a solo decode, a two-slot decode), sorts the census lines into the
graph classes of the table and compares each class's per-graph fire counts (the most frequent
value over the class's graphs) with the table. A site that stops firing, fires a different number
of times, or starts firing where the table has none fails the check. --write records the run as
the table's expected counts instead, keeping its class definitions.

  sycl-fusion-census.py --server build/bin/llama-server --table scripts/sycl-fusion-census.json \\
      --log census.log -- --model m.gguf --n-gpu-layers all --parallel 2 ...
"""

import argparse
import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

LINE = re.compile(r"^fusion-census: nodes=(\d+) cols=(\d+)(.*)$")


def post(port, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tokens(n, seed):
    return [1000 + (seed * 104729 + i * 7919) % 20000 for i in range(n)]


def run_workload(port, prompt_tokens, decode_tokens):
    sampling = {"temperature": 0.0, "top_k": 1, "seed": 42, "ignore_eos": True, "cache_prompt": False}
    post(port, dict(sampling, prompt=tokens(prompt_tokens, 1), n_predict=1, id_slot=0))
    post(port, dict(sampling, prompt=tokens(64, 2), n_predict=decode_tokens, id_slot=0))
    errors = []

    def slot(i):
        try:
            post(port, dict(sampling, prompt=tokens(64, 3 + i), n_predict=decode_tokens, id_slot=i))
        except Exception as e:  # reported below, the census of the other slot still counts
            errors.append(e)

    threads = [threading.Thread(target=slot, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def run_server(args, log_path):
    env = dict(os.environ, GGML_SYCL_FUSION_CENSUS="1")
    cmd = [args.server, "--host", "127.0.0.1", "--port", str(args.port)] + args.server_args
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + args.load_timeout
            while True:
                if proc.poll() is not None:
                    sys.exit(f"llama-server exited with {proc.returncode} while loading, see {log_path}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                if time.time() > deadline:
                    sys.exit(f"llama-server not ready after {args.load_timeout} s, see {log_path}")
                time.sleep(1)
            run_workload(args.port, args.prompt_tokens, args.decode_tokens)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=120)


def classify(log_path, classes):
    seen = collections.defaultdict(list)
    unclassified = 0
    with open(log_path, errors="replace") as f:
        for line in f:
            m = LINE.match(line.strip())
            if not m:
                continue
            nodes, cols = int(m.group(1)), int(m.group(2))
            fires = {k: int(v) for k, v in (kv.split("=") for kv in m.group(3).split())}
            cls = next((c["name"] for c in classes
                        if c["nodes"][0] <= nodes <= c["nodes"][1] and cols == c["cols"]), None)
            if cls is None:
                unclassified += 1
            else:
                seen[cls].append(fires)
    return seen, unclassified


def modes(graphs):
    sites = sorted({s for g in graphs for s in g})
    out = {}
    for s in sites:
        counts = collections.Counter(g.get(s, 0) for g in graphs)
        value = counts.most_common(1)[0][0]
        if value != 0:
            out[s] = value
    return out


def dump_table(table):
    # one line per class and per class's expected counts, so an update reads as a short diff
    head = [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in table.items() if k not in ("classes", "expected")]
    classes = ",\n".join(f"    {json.dumps(c)}" for c in table["classes"])
    expected = ",\n".join(f"    {json.dumps(k)}: {json.dumps(v, sort_keys=True)}" for k, v in table["expected"].items())
    return "\n".join(["{"] + head + ['  "classes": [', classes, "  ],", '  "expected": {', expected, "  }", "}"]) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="llama-server binary (omit with --log-only)")
    ap.add_argument("--table", required=True)
    ap.add_argument("--log", default="sycl-fusion-census.log", help="server log written by the run")
    ap.add_argument("--log-only", action="store_true", help="classify an existing --log, start nothing")
    ap.add_argument("--write", action="store_true", help="store this run's counts as the table's expected counts")
    ap.add_argument("--port", type=int, default=6798)
    ap.add_argument("--prompt-tokens", type=int, default=1024)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--load-timeout", type=int, default=600)
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.server_args[:1] == ["--"]:
        args.server_args = args.server_args[1:]

    with open(args.table) as f:
        table = json.load(f)
    if not args.log_only:
        run_server(args, args.log)
    seen, unclassified = classify(args.log, table["classes"])

    observed = {c["name"]: modes(seen[c["name"]]) for c in table["classes"] if seen[c["name"]]}
    print("graphs: " + ", ".join(f"{c['name']} {len(seen[c['name']])}" for c in table["classes"]) +
          f", unclassified {unclassified}")
    if args.write:
        table["expected"] = observed
        with open(args.table, "w") as f:
            f.write(dump_table(table))
        print(f"wrote {args.table}")
        return 0

    failures = []
    for c in table["classes"]:
        name = c["name"]
        if not seen[name]:
            failures.append(f"{name}: no graph of this class ran")
            continue
        want, got = table["expected"].get(name, {}), observed[name]
        for site in sorted(set(want) | set(got)):
            if want.get(site, 0) != got.get(site, 0):
                values = [g.get(site, 0) for g in seen[name]]
                failures.append(f"{name} {site}: expected {want.get(site, 0)} per graph, "
                                f"got {got.get(site, 0)} (range {min(values)}-{max(values)})")
    for f in failures:
        print("FAIL " + f)
    print("census matches the table" if not failures else f"{len(failures)} mismatch(es)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
