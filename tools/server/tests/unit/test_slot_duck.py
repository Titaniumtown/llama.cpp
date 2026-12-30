import os
import threading
import time

import pytest
import requests
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.server_slots = True


def _req(method: str, path: str, data: dict | None = None, timeout: float = 60) -> ServerResponse:
    return server.make_request(method, path, data=data, timeout=timeout)


def _complete(prompt: str = "Once upon a time", n_predict: int = 16, **extra) -> ServerResponse:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
    }
    payload.update(extra)
    return _req("POST", "/completion", data=payload, timeout=120)


def test_slot_duck_validation_and_noop():
    server.n_slots = 2
    server.n_ctx = 1024
    server.kv_unified = False
    server.start()

    # Invalid inputs rejected cleanly without mutating state
    for bad in [
        {},
        {"n_slots": 0},
        {"n_slots": -1},
        {"n_slots": 3},
        {"n_slots": "1"},
        {"n_slots": True},
        {"n_slots": 1, "wait": "yes"},
        {"n_slots": 1, "drain_timeout": -1},
    ]:
        res = _req("POST", "/slots/resize", data=bad)
        assert res.status_code == 400, f"expected 400 for {bad}, got {res.status_code}: {res.body}"

    # No-op resize returns 200 with resized=false
    res = _req("POST", "/slots/resize", data={"n_slots": 2})
    assert res.status_code == 200
    assert res.body["success"] is True
    assert res.body["status"] == "ready"
    assert res.body["slots"] == 2
    assert res.body["max_slots"] == 2
    assert res.body["resized"] is False

    # Disabled --no-slots rejects resize with 501
    server.stop()
    server.server_slots = False
    server.start()
    res = _req("POST", "/slots/resize", data={"n_slots": 1})
    assert res.status_code == 501


def test_slot_duck_and_restore_preserves_slot_ctx_and_output():
    server.n_slots = 2
    server.n_ctx = 1024
    server.kv_unified = False
    server.start()

    props0 = _req("GET", "/props").body
    assert props0["total_slots"] == 2
    assert props0["max_slots"] == 2
    assert props0["default_generation_settings"]["n_ctx"] == 512

    # Baseline deterministic output at 2 slots
    base = _complete("Once upon a time there was a little", n_predict=16)
    assert base.status_code == 200
    expected_text = base.body["content"]
    assert len(expected_text) > 0

    # Duck 2 -> 1
    res = _req("POST", "/slots/resize", data={"n_slots": 1})
    assert res.status_code == 200, res.body
    assert res.body["status"] == "ready"
    assert res.body["slots"] == 1
    assert res.body["max_slots"] == 2
    assert res.body["n_ctx"] == 512
    assert res.body["n_ctx_slot"] == 512
    assert res.body["resized"] is True

    props1 = _req("GET", "/props").body
    assert props1["total_slots"] == 1
    assert props1["max_slots"] == 2
    assert props1["default_generation_settings"]["n_ctx"] == 512

    slots1 = _req("GET", "/slots").body
    assert len(slots1) == 1
    assert slots1[0]["n_ctx"] == 512

    # Exact deterministic output and warm KV cache preserved across 2 -> 1 (different n_stream)
    ducked = _complete("Once upon a time there was a little", n_predict=16)
    assert ducked.status_code == 200
    assert ducked.body["content"] == expected_text
    assert ducked.body["timings"]["cache_n"] > 0, f"expected warm KV hit after 2->1 resize: {ducked.body['timings']}"

    # Restore 1 -> 2
    res = _req("POST", "/slots/resize", data={"n_slots": 2})
    assert res.status_code == 200, res.body
    assert res.body["status"] == "ready"
    assert res.body["slots"] == 2
    assert res.body["n_ctx"] == 1024
    assert res.body["n_ctx_slot"] == 512
    assert res.body["resized"] is True

    slots2 = _req("GET", "/slots").body
    assert len(slots2) == 2

    restored = _complete("Once upon a time there was a little", n_predict=16)
    assert restored.status_code == 200
    assert restored.body["content"] == expected_text
    assert restored.body["timings"]["cache_n"] > 0, f"expected warm KV hit after 1->2 resize: {restored.body['timings']}"

    # Both slots work concurrently after restore
    c0 = _complete("A sunny day in the park", n_predict=8, id_slot=0)
    c1 = _complete("A quiet night in the woods", n_predict=8, id_slot=1)
    assert c0.status_code == 200 and c1.status_code == 200


def test_slot_duck_live_migrates_slot0_and_drains_slot1():
    server.n_slots = 2
    server.n_ctx = 1024
    server.kv_unified = False
    server.start()

    # Baseline deterministic output for slot 0's prompt
    prompt0 = "Once upon a time a small cat walked into the garden"
    baseline = _complete(prompt0, n_predict=64, id_slot=0, cache_prompt=False)
    assert baseline.status_code == 200
    expected0 = baseline.body["content"]

    results: dict[str, ServerResponse | Exception] = {}

    def run_slot(name: str, prompt: str, n_predict: int, id_slot: int):
        try:
            results[name] = _complete(prompt, n_predict=n_predict, id_slot=id_slot, cache_prompt=False)
        except requests.RequestException as e:
            results[name] = e

    # Launch slot 0 (longer generation) and slot 1 (shorter generation that must drain first)
    t0 = threading.Thread(target=run_slot, args=("s0", prompt0, 64, 0))
    t1 = threading.Thread(target=run_slot, args=("s1", "The sun rose over the quiet hills", 24, 1))
    t0.start()
    t1.start()

    # Give requests a moment to land on slots, then duck 2 -> 1 while both are in flight
    time.sleep(0.05)
    resize_res = _req("POST", "/slots/resize", data={"n_slots": 1, "wait": True}, timeout=120)
    assert resize_res.status_code == 200, resize_res.body
    assert resize_res.body["slots"] == 1
    assert resize_res.body["resized"] is True

    t0.join(timeout=60)
    t1.join(timeout=60)
    assert isinstance(results.get("s0"), ServerResponse) and results["s0"].status_code == 200, results.get("s0")
    assert isinstance(results.get("s1"), ServerResponse) and results["s1"].status_code == 200, results.get("s1")
    # Slot 0's output must match baseline bit-for-bit across live KV migration
    assert results["s0"].body["content"] == expected0

    # Restore back to 2 slots
    res2 = _req("POST", "/slots/resize", data={"n_slots": 2})
    assert res2.status_code == 200
    assert res2.body["slots"] == 2


def test_slot_duck_unified_kv_and_router_coordination():
    # Part 1: direct server with --kv-unified
    server.n_slots = 2
    server.n_ctx = 1024
    server.kv_unified = True
    server.start()

    res = _req("POST", "/slots/resize", data={"n_slots": 1})
    assert res.status_code == 200, res.body
    assert res.body["slots"] == 1
    assert res.body["n_ctx"] == 512
    c = _complete("Hello world", n_predict=8)
    assert c.status_code == 200

    res = _req("POST", "/slots/resize", data={"n_slots": 2})
    assert res.status_code == 200, res.body
    assert res.body["slots"] == 2
    assert res.body["n_ctx"] == 1024
    server.stop()

    # Part 2: router replica pool (POST /models/slots updates router slot accounting)
    preset_path = os.path.join(TMP_DIR, "test_slot_duck_router.ini")
    preset_text = (
        "[*]\n"
        "hf-repo = ggml-org-dev/test-model-stories260K\n"
        "parallel = 2\n"
        "ctx-size = 1024\n"
        "no-kv-unified = true\n"
        "\n[tiny-a]\n"
        "pool = tiny\n"
        "alias = tiny\n"
        "load-on-startup = true\n"
        "pool-priority = 0\n"
        "\n[tiny-b]\n"
        "pool = tiny\n"
        "alias = tiny\n"
        "load-on-startup = true\n"
        "pool-priority = 1\n"
    )
    with open(preset_path, "w") as f:
        f.write(preset_text)

    try:
        router = ServerPreset.router()
        router.models_preset = preset_path
        router.n_slots = 2
        router.server_slots = True
        router.server_metrics = True
        router.start()
        try:
            def get_models():
                r = requests.get(router.make_url("/models"), timeout=30)
                assert r.status_code == 200
                return {item["id"]: item for item in r.json()["data"]}

            deadline = time.time() + 60
            while time.time() < deadline:
                m = get_models()
                if m.get("tiny-a", {}).get("slots") == 2 and m.get("tiny-b", {}).get("slots") == 2:
                    break
                time.sleep(0.2)
            m = get_models()
            assert m["tiny-a"]["slots"] == 2 and m["tiny-a"]["max_slots"] == 2
            assert m["tiny"]["pool"]["slots_total"] == 4

            # Pool name is rejected (must target a concrete replica)
            bad = router.make_request("POST", "/models/slots", data={"model": "tiny", "n_slots": 1})
            assert bad.status_code == 400

            # Duck tiny-b from 2 -> 1 via router
            duck = router.make_request("POST", "/models/slots", data={"model": "tiny-b", "n_slots": 1})
            assert duck.status_code == 200, duck.body
            assert duck.body["slots"] == 1
            assert duck.body["max_slots"] == 2
            assert duck.body["resized"] is True

            m = get_models()
            assert m["tiny-b"]["slots"] == 1
            assert m["tiny-b"]["max_slots"] == 2
            assert m["tiny-a"]["slots"] == 2
            assert m["tiny"]["pool"]["slots_total"] == 3

            # Pool still serves requests cleanly
            comp = router.make_request("POST", "/completion", data={"model": "tiny", "prompt": "hello", "n_predict": 8})
            assert comp.status_code == 200

            # Restore tiny-b 1 -> 2 via router
            restore = router.make_request("POST", "/models/slots", data={"model": "tiny-b", "n_slots": 2})
            assert restore.status_code == 200, restore.body
            assert restore.body["slots"] == 2
            m = get_models()
            assert m["tiny-b"]["slots"] == 2
            assert m["tiny"]["pool"]["slots_total"] == 4
        finally:
            router.stop()
    finally:
        if os.path.exists(preset_path):
            os.remove(preset_path)


def test_slot_duck_sleep_wake_and_async_wait_false():
    server.n_slots = 2
    server.n_ctx = 1024
    server.kv_unified = False
    server.sleep_idle_seconds = 2
    server.start()

    # Duck 2 -> 1, let server sleep, wake with a completion, then restore 1 -> 2
    res = _req("POST", "/slots/resize", data={"n_slots": 1})
    assert res.status_code == 200, res.body
    assert res.body["slots"] == 1

    deadline = time.time() + 15
    while time.time() < deadline:
        props = _req("GET", "/props").body
        if props.get("is_sleeping"):
            assert props["total_slots"] == 1
            assert props["max_slots"] == 2
            break
        time.sleep(0.25)
    assert _req("GET", "/props").body.get("is_sleeping") is True

    # Wake up via completion while ducked at 1 slot
    c = _complete("Hello after sleep", n_predict=8)
    assert c.status_code == 200

    # Restore 1 -> 2 after sleep-wake (verifies n_outputs_max recomputation)
    res2 = _req("POST", "/slots/resize", data={"n_slots": 2})
    assert res2.status_code == 200, res2.body
    assert res2.body["slots"] == 2
    assert _req("GET", "/props").body["slots_resizing"] is False

    # Concurrent completions on both restored slots (exercises n_outputs_max == 2)
    r_out: dict[str, ServerResponse] = {}
    def run_req(key: str, slot_id: int):
        r_out[key] = _complete(f"Prompt for slot {slot_id}", n_predict=16, id_slot=slot_id, cache_prompt=False)
    t0 = threading.Thread(target=run_req, args=("0", 0))
    t1 = threading.Thread(target=run_req, args=("1", 1))
    t0.start()
    t1.start()
    t0.join(timeout=60)
    t1.join(timeout=60)
    assert r_out["0"].status_code == 200 and r_out["1"].status_code == 200

    # Async wait=false shrink and restore
    res3 = _req("POST", "/slots/resize", data={"n_slots": 1, "wait": False})
    assert res3.status_code == 200, res3.body
    assert res3.body["status"] in ("ready", "draining")
    deadline = time.time() + 30
    while time.time() < deadline:
        props = _req("GET", "/props").body
        if props["total_slots"] == 1 and not props["slots_resizing"]:
            break
        time.sleep(0.1)
    assert _req("GET", "/props").body["total_slots"] == 1
