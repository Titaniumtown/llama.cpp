import shutil
import signal
import threading
import pytest
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def test_router_props():
    global server
    server.models_max = 2
    server.no_models_autoload = True
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["role"] == "router"
    assert res.body["max_instances"] == 2
    assert res.body["models_autoload"] is False
    assert res.body["build_info"].startswith("b")


@pytest.mark.parametrize(
    "model,success",
    [
        ("ggml-org-dev/tinygemma3-GGUF:Q8_0", True),
        ("non-existent/model", False),
    ]
)
def test_router_chat_completion_stream(model: str, success: bool):
    global server
    server.start()
    content = ""
    ex: ServerError | None = None
    try:
        res = server.make_stream_request("POST", "/chat/completions", data={
            "model": model,
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "hello"},
            ],
            "stream": True,
        })
        for data in res:
            if data["choices"]:
                choice = data["choices"][0]
                if choice["finish_reason"] in ["stop", "length"]:
                    assert "content" not in choice["delta"]
                else:
                    assert choice["finish_reason"] is None
                    content += choice["delta"]["content"] or ''
    except ServerError as e:
        ex = e

    if success:
        assert ex is None
        assert len(content) > 0
    else:
        assert ex is not None
        assert content == ""


def _get_model_ids(is_reload: bool, headers: dict | None = None) -> set[str]:
    res = server.make_request(
        "GET", "/models" + ("?reload=1" if is_reload else ""), headers=headers
    )
    assert res.status_code == 200
    return {item["id"] for item in res.body.get("data", [])}


def _get_model_status(model_id: str, headers: dict | None = None) -> str:
    res = server.make_request("GET", "/models", headers=headers)
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id or item.get("model") == model_id:
            return item["status"]["value"]
    raise AssertionError(f"Model {model_id} not found in /models response")


def _wait_for_model_status(model_id: str, desired: set[str], timeout: int = 60, headers: dict | None = None) -> str:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        last_status = _get_model_status(model_id, headers=headers)
        if last_status in desired:
            return last_status
        time.sleep(0.01)
    raise AssertionError(
        f"Timed out waiting for {model_id} to reach {desired}, last status: {last_status}"
    )


def _load_model_and_wait(
    model_id: str, timeout: int = 60, headers: dict | None = None
) -> None:
    load_res = server.make_request(
        "POST", "/models/load", data={"model": model_id}, headers=headers
    )
    assert load_res.status_code == 200
    assert isinstance(load_res.body, dict)
    assert load_res.body.get("success") is True
    _wait_for_model_status(model_id, {"loaded"}, timeout=timeout, headers=headers)


def test_router_unload_model():
    global server
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"

    _load_model_and_wait(model_id)

    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})


def test_router_unload_model_wait():
    global server
    server.models_max = 1
    server.start()
    model_a = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    model_b = "ggml-org-dev/test-model-stories260K:F32"

    _load_model_and_wait(model_a)

    # the process has exited when the answer comes, so its slot is free right away
    unload_res = server.make_request("POST", "/models/unload?wait=1", data={"model": model_a})
    assert unload_res.status_code == 200
    assert _get_model_status(model_a) == "unloaded"
    _load_model_and_wait(model_b)


def _get_model_entry(model_id: str) -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    return next(item for item in res.body["data"] if item["id"] == model_id)


def test_router_models_context_length():
    """context_length is the per-request usable window: with --ctx-size and --parallel on the router CLI it is the per-slot value while unloaded, the slot n_ctx once loaded, and the same value again after unload - never the total ctx size or the trained maximum."""
    global server
    server.n_slots = 2
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    n_ctx_slot = server.n_ctx // server.n_slots

    # not loaded yet: the per-slot value the model will run with, not the total or n_ctx_train
    entry = _get_model_entry(model_id)
    assert entry["status"]["value"] == "unloaded"
    assert entry["context_length"] == n_ctx_slot

    _load_model_and_wait(model_id)

    entry = _get_model_entry(model_id)
    # precondition: this model trains on more context than the router allocates
    assert entry["meta"]["n_ctx_train"] > server.n_ctx
    assert entry["meta"]["n_ctx"] == n_ctx_slot
    assert entry["context_length"] == entry["meta"]["n_ctx"]

    # after unload the value must not flip back to the total ctx size or the trained maximum
    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})
    entry = _get_model_entry(model_id)
    assert entry["context_length"] == n_ctx_slot


def test_router_models_context_length_preset():
    """Per-model preset values resolve context_length: a preset parallel gives the same per-slot value before load, while loaded and after unload, an explicit 0 resolves to the trained maximum, --kv-unified-per-slot caps the slot, and an invalid value leaves the field out instead of wrapping or partially parsing."""
    global server
    # no --ctx-size or --parallel on the router CLI: the router applies its explicit CLI args on top of every model preset, so the per-model preset values only reach the resolver when the router does not set them
    server.n_ctx = 0
    server.n_slots = None

    preset_path = os.path.join(TMP_DIR, "test_ctx_preset.ini")
    with open(preset_path, "w") as f:
        f.write(
            "[model-ctx-preset]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 512\n"
            "\n"
            "[model-ctx-zero]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 0\n"
            "\n"
            "[model-ctx-negative]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = -1\n"
            "\n"
            "[model-ctx-junk]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 512junk\n"
            "\n"
            "[model-ctx-per-slot]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 1024\n"
            "kv-unified-per-slot = 256\n"
            "\n"
            "[model-ctx-parallel]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 1024\n"
            "parallel = 2\n"
        )

    server.models_preset = preset_path
    server.start()

    try:
        entry = _get_model_entry("model-ctx-preset")
        assert entry["context_length"] == 512

        entry = _get_model_entry("model-ctx-per-slot")
        assert entry["context_length"] == 256

        # preset parallel = 2 (the router passes no -np here): the per-slot value before load, while loaded and after unload
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["status"]["value"] == "unloaded"
        assert entry["context_length"] == 512

        _load_model_and_wait("model-ctx-parallel")
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["meta"]["n_ctx"] == 512
        assert entry["context_length"] == entry["meta"]["n_ctx"]
        n_ctx_train = entry["meta"]["n_ctx_train"]

        unload_res = server.make_request("POST", "/models/unload", data={"model": "model-ctx-parallel"})
        assert unload_res.status_code == 200
        _wait_for_model_status("model-ctx-parallel", {"unloaded"})
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["context_length"] == 512

        # an explicit 0 allocates the trained maximum, it does not fall back to another value
        entry = _get_model_entry("model-ctx-zero")
        assert entry["context_length"] == n_ctx_train

        # invalid values are not guessed: no wraparound to 4294967295, no silent partial parse
        assert "context_length" not in _get_model_entry("model-ctx-negative")
        assert "context_length" not in _get_model_entry("model-ctx-junk")
    finally:
        os.remove(preset_path)


@pytest.mark.parametrize("source", ["env", "global-section"])
def test_router_models_context_length_preset_precedence(source: str):
    """An explicit preset ctx-size = 0 resolves to the trained maximum even when the router has a non-zero ctx size from an env var or from the global [*] preset section; a model without a preset ctx-size takes that value, which shows the source is in effect."""
    global server
    # no --ctx-size on the router CLI: an explicit router --ctx-size is applied on top of every preset and would hide the preset 0 from the resolver
    server.n_ctx = 0

    preset_path = os.path.join(TMP_DIR, f"test_ctx_precedence_{source}.ini")
    preset = (
        "[model-ctx-control]\n"
        "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
        "\n"
        "[model-ctx-zero]\n"
        "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
        "ctx-size = 0\n"
    )
    if source == "global-section":
        preset = "[*]\nctx-size = 2048\n\n" + preset
    with open(preset_path, "w") as f:
        f.write(preset)

    env_key = "LLAMA_ARG_CTX_SIZE"
    env_saved = os.environ.get(env_key)
    try:
        if source == "env":
            # must be set before the router process starts
            os.environ[env_key] = "2048"
        else:
            # keep a ctx size inherited from the outer environment from masking the global section
            os.environ.pop(env_key, None)
        server.models_preset = preset_path
        server.start()

        # control: no preset ctx-size, so it takes the non-zero value from the source under test
        control = _get_model_entry("model-ctx-control")
        assert control["status"]["value"] == "unloaded"
        assert control["context_length"] == 2048

        # the trained maximum must exceed the source value, otherwise the next assertion cannot tell the two outcomes apart
        # (an unloaded preset entry carries no meta, so calibrate it from a loaded instance of the control model)
        _load_model_and_wait("model-ctx-control")
        n_ctx_train = _get_model_entry("model-ctx-control")["meta"]["n_ctx_train"]
        assert n_ctx_train > 2048
        unload_res = server.make_request("POST", "/models/unload", data={"model": "model-ctx-control"})
        assert unload_res.status_code == 200
        _wait_for_model_status("model-ctx-control", {"unloaded"})

        # an explicit 0 resolves to the trained maximum and does not fall back to the non-zero router value
        zero = _get_model_entry("model-ctx-zero")
        assert zero["status"]["value"] == "unloaded"
        assert zero["context_length"] == n_ctx_train
    finally:
        if env_saved is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = env_saved
        os.remove(preset_path)


def test_router_models_max_evicts_lru():
    global server
    server.models_max = 2
    server.start()

    candidate_models = [
        "ggml-org-dev/tinygemma3-GGUF:Q8_0",
        "ggml-org-dev/test-model-stories260K:F32",
        "ggml-org-dev/test-model-stories260K-infill:F32",
    ]

    # Load only the first 2 models to fill the cache
    first, second, third = candidate_models[:3]

    _load_model_and_wait(first, timeout=120)
    _load_model_and_wait(second, timeout=120)

    # Verify both models are loaded
    assert _get_model_status(first) == "loaded"
    assert _get_model_status(second) == "loaded"

    # Load the third model - this should trigger LRU eviction of the first model
    _load_model_and_wait(third, timeout=120)

    # Verify eviction: third is loaded, first was evicted
    assert _get_model_status(third) == "loaded"
    assert _get_model_status(first) == "unloaded"


# server_lru_sched tests (relying on LLAMA_SERVER_DEBUG_FAKE_TIMING)

MODEL_A = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
MODEL_B = "ggml-org-dev/test-model-stories260K:F32"
MODEL_C = "ggml-org-dev/test-model-stories260K-infill:F32"


def _tokenize(model_id: str, timeout: float | None = DEFAULT_REQUEST_TIMEOUT) -> ServerResponse:
    return server.make_request(
        "POST", "/tokenize", data={"model": model_id, "content": "hello world"}, timeout=timeout
    )


class _Bg:
    """runs one request in a thread, keeps its result, error and finish time"""

    def __init__(self, fn):
        self.result = None
        self.error: Exception | None = None
        self.done_at: float = 0.0
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:
            self.error = e
        self.done_at = time.time()

    def start(self):
        self._thread.start()
        return self

    def join(self, timeout: int = 180):
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "background request did not finish in time"
        return self

    def assert_ok(self, what: str):
        assert self.error is None, f"{what} raised {self.error!r}"
        assert self.result is not None and self.result.status_code == 200, \
            f"{what} failed: {self.result.status_code if self.result else None} {self.result.body if self.result else None}"


def test_router_queue_does_not_evict_busy_model():
    """a request that finds no free slot waits, and the model serving a request survives it"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)  # let the request reach the child and take the only slot

    # no slot free and MODEL_A is busy, so this queues instead of evicting mid-request
    queued = _Bg(lambda: _tokenize(MODEL_B)).start()

    busy.join()
    queued.join()

    # had MODEL_A been evicted while serving, its own request would have died
    busy.assert_ok("request against the busy model")
    queued.assert_ok("queued request")

    _wait_for_model_status(MODEL_B, {"loaded"}, timeout=120)
    assert _get_model_status(MODEL_A) == "unloaded"


def test_router_queue_coalesces_requests_for_same_model():
    """many requests for one missing model share a slot, so only one model is given up"""
    global server
    server.models_max = 2
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)
    _load_model_and_wait(MODEL_B, timeout=120)

    # keep MODEL_A busy so MODEL_B is the only model that can be given up
    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)

    waiters = [_Bg(lambda: _tokenize(MODEL_C)).start() for _ in range(3)]

    busy.join()
    for w in waiters:
        w.join()

    busy.assert_ok("request against the busy model")
    for i, w in enumerate(waiters):
        w.assert_ok(f"queued request {i}")

    _wait_for_model_status(MODEL_C, {"loaded"}, timeout=120)
    # one entry for 3 requests means one eviction: MODEL_B goes, MODEL_A is left alone.
    # without coalescing the leftover entries still ask for a slot,
    # and MODEL_A is taken too as soon as it goes idle
    assert _get_model_status(MODEL_A) == "loaded"
    assert _get_model_status(MODEL_B) == "unloaded"


def test_router_queue_client_disconnect_keeps_model():
    """a client that leaves while queued must not cost a running model its slot"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)

    # queues behind MODEL_A, then gives up long before MODEL_A goes idle
    with pytest.raises(requests.exceptions.RequestException):
        _tokenize(MODEL_B, timeout=1)

    busy.join()
    busy.assert_ok("request against the busy model")

    # nobody is waiting anymore, so MODEL_A keeps its slot
    time.sleep(3)
    assert _get_model_status(MODEL_A) == "loaded"
    assert _get_model_status(MODEL_B) == "unloaded"


def test_router_queue_is_fifo():
    """the queue is served in arrival order"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)

    first = _Bg(lambda: _tokenize(MODEL_B)).start()
    time.sleep(1)  # keep the arrival order unambiguous
    second = _Bg(lambda: _tokenize(MODEL_C)).start()

    busy.join()
    first.join()
    second.join()

    busy.assert_ok("request against the busy model")
    first.assert_ok("first queued request")
    second.assert_ok("second queued request")

    assert first.done_at < second.done_at, "queue was not served in arrival order"


def test_router_queue_two_waiters_share_one_eviction():
    """two requests that both find the same idle model must both be served in the end"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    # both arrive while MODEL_A is idle, so both want its slot; only one eviction can happen
    first = _Bg(lambda: _tokenize(MODEL_B)).start()
    second = _Bg(lambda: _tokenize(MODEL_C)).start()

    first.join(90)
    second.join(90)

    first.assert_ok("first queued request")
    second.assert_ok("second queued request")
    assert _get_model_status(MODEL_A) == "unloaded"


# --models-memory-margin tests

def _get_model_memory(model_id: str) -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id:
            return item["memory"]
    raise AssertionError(f"Model {model_id} not found in /models response")


def _wait_for_memory_status(model_id: str, desired: set[str], timeout: int = 120) -> dict:
    deadline = time.time() + timeout
    mem = None
    while time.time() < deadline:
        mem = _get_model_memory(model_id)
        if mem["status"] in desired:
            return mem
        time.sleep(0.5)
    raise AssertionError(f"memory status of {model_id} is {mem and mem['status']}, expected one of {desired}")


def test_router_memory_margin_measures_models():
    """every model is measured in the background on startup, a loaded instance reports what it allocated"""
    global server
    server.models_memory_margin = 1
    server.start()

    mem = _wait_for_memory_status(MODEL_B, {"measured", "failed"})
    assert mem["status"] == "measured"
    assert mem["effective"] is None
    assert mem["min"]["n_ctx"] > 0
    assert mem["max"]["n_ctx"] >= mem["min"]["n_ctx"]
    kinds = {d["kind"] for d in mem["min"]["devices"]}
    assert "host" in kinds
    for d in mem["min"]["devices"]:
        assert d["model"] + d["context"] + d["compute"] > 0 or d["kind"] != "host"

    _load_model_and_wait(MODEL_B, timeout=120)
    eff = _get_model_memory(MODEL_B)["effective"]
    assert eff is not None
    assert eff["n_ctx"] == mem["min"]["n_ctx"]  # the test preset pins -c, so min == max == effective

    server.make_request("POST", "/models/unload", data={"model": MODEL_B})
    _wait_for_model_status(MODEL_B, {"unloaded"})
    assert _get_model_memory(MODEL_B)["effective"] is None


def test_router_memory_margin_evicts_lru():
    """with a margin larger than any device, two models never fit together: the idle one is unloaded"""
    global server
    server.models_max = 4
    server.models_memory_margin = 1 << 30  # MiB
    server.start()

    # nothing else is loaded, so the model is loaded although it does not fit the margin
    _load_model_and_wait(MODEL_B, timeout=120)
    eff = _get_model_memory(MODEL_B)["effective"]
    if not any(d["kind"] == "device" for d in eff["devices"]):
        pytest.skip("no GPU device, the memory limit does not apply")  # ty: ignore[too-many-positional-arguments]

    _load_model_and_wait(MODEL_C, timeout=120)
    assert _get_model_status(MODEL_C) == "loaded"
    assert _get_model_status(MODEL_B) == "unloaded"


def test_router_no_models_autoload():
    global server
    server.no_models_autoload = True
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 400
    assert "error" in res.body

    _load_model_and_wait(model_id)

    success_res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert success_res.status_code == 200
    assert "error" not in success_res.body


def test_router_api_key_required():
    global server
    server.api_key = "sk-router-secret"
    server.start()

    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    auth_headers = {"Authorization": f"Bearer {server.api_key}"}

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 401
    assert res.body.get("error", {}).get("type") == "authentication_error"

    _load_model_and_wait(model_id, headers=auth_headers)

    authed = server.make_request(
        "POST",
        "/v1/chat/completions",
        headers=auth_headers,
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert authed.status_code == 200
    assert "error" not in authed.body


def test_router_reload_models():
    """POST /models/reload re-reads the INI preset and updates the model list."""
    global server

    preset_path = os.path.join(TMP_DIR, "test_reload.ini")

    # Initial preset: two models
    with open(preset_path, "w") as f:
        f.write(
            "[model-reload-a]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K\n"
            "\n"
            "[model-reload-b]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K-infill\n"
        )

    server.models_preset = preset_path
    server.start()

    ids = _get_model_ids(is_reload=False)
    assert "model-reload-a" in ids
    assert "model-reload-b" in ids

    # Updated preset: remove a, keep b unchanged, add c
    with open(preset_path, "w") as f:
        f.write(
            "[model-reload-b]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K-infill\n"
            "\n"
            "[model-reload-c]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K\n"
        )

    try:
        ids = _get_model_ids(is_reload=True)
        assert "model-reload-a" not in ids, "removed model should no longer appear"
        assert "model-reload-b" in ids, "unchanged model should still appear"
        assert "model-reload-c" in ids, "newly added model should appear"
    finally:
        os.remove(preset_path)


def test_router_dedup_cache_models():
    """dedup-cache-models hides the cache entry backing a preset from GET /models"""
    global server

    preset_path = os.path.join(TMP_DIR, "test_dedup.ini")
    main_cache_id = "ggml-org-dev/test-model-stories260K:F32"
    draft_cache_id = "ggml-org-dev/test-model-stories260K-infill:F32"

    with open(preset_path, "w") as f:
        f.write(
            "[model-dedup]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K\n"
            "spec-draft-hf = ggml-org-dev/test-model-stories260K-infill\n"
            "dedup-cache-models = 1\n"
        )

    server.models_preset = preset_path
    server.start()

    try:
        ids = _get_model_ids(is_reload=False)
        assert "model-dedup" in ids
        assert main_cache_id not in ids, "main cache model should be hidden by dedup"
        assert draft_cache_id not in ids, "draft cache model should be hidden by dedup"
        # other cache models are unaffected
        assert "ggml-org-dev/tinygemma3-GGUF:Q8_0" in ids

        # the hidden model is only hidden from the listing, it can still be used
        res = server.make_request("POST", "/tokenize", data={"model": main_cache_id, "content": "hello"})
        assert res.status_code == 200

        # disabling the flag brings the cache entry back on reload
        with open(preset_path, "w") as f:
            f.write(
                "[model-dedup]\n"
                "hf-repo = ggml-org-dev/test-model-stories260K\n"
                "spec-draft-hf = ggml-org-dev/test-model-stories260K-infill\n"
            )
        ids = _get_model_ids(is_reload=True)
        assert main_cache_id in ids
        assert draft_cache_id in ids

        # the flag also works from the global section
        with open(preset_path, "w") as f:
            f.write(
                "[*]\n"
                "dedup-cache-models = 1\n"
                "\n"
                "[model-dedup]\n"
                "hf-repo = ggml-org-dev/test-model-stories260K\n"
                "spec-draft-hf = ggml-org-dev/test-model-stories260K-infill\n"
            )
        ids = _get_model_ids(is_reload=True)
        assert "model-dedup" in ids
        assert main_cache_id not in ids, "main cache model should be hidden by global dedup"
        assert draft_cache_id not in ids, "draft cache model should be hidden by global dedup"
    finally:
        os.remove(preset_path)


def test_router_remote_preset():
    global server
    server.model_hf_repo = "ggml-org-dev/test-preset-ci"
    server.model_hf_file = None
    server.offline = False
    server.start()

    # Should see preset models in GET /models
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    ids = {item["id"] for item in res.body.get("data", [])}
    assert "tinygemma3-preset" in ids
    assert "stories260K-test" in ids

    # Should be able to load a preset model
    model_id = "tinygemma3-preset"
    _load_model_and_wait(model_id)


MODEL_DOWNLOAD_ID = "ggml-org-dev/test-model-router-download:F16"
MODEL_DOWNLOAD_TIMEOUT = 30


def _listen_sse(
    server: ServerProcess, collected: list, stop: threading.Event, ready: threading.Event | None = None
):
    """Collect /models/sse events into `collected` until `stop` is set.

    When `ready` is provided, it is set once the streaming response is open,
    i.e. the server has accepted the connection and registered us as a
    subscriber. Callers that trigger one-shot events (e.g. download_finished)
    must wait on `ready` before acting, otherwise the event can be broadcast
    before this client is subscribed and be lost.
    """
    url = f"http://{server.server_host}:{server.server_port}/models/sse"
    try:
        with requests.get(url, stream=True, timeout=MODEL_DOWNLOAD_TIMEOUT) as resp:
            if ready is not None:
                ready.set()
            for line_bytes in resp.iter_lines():
                if stop.is_set():
                    break
                line = line_bytes.decode("utf-8")
                if line.startswith("data: "):
                    collected.append(json.loads(line[6:]))
    except Exception:
        pass


def _wait_for_sse_event(collected: list, event_type: str, model: str, timeout: int) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(e.get("event") == event_type and e.get("model") == model for e in collected):
            return True
        time.sleep(0.01)
    return False


def _own_cache(name: str) -> str:
    """An empty model cache for one test: the workers run in parallel, and a download
    test must not see the files or the record another test writes in the shared cache."""
    path = os.path.join(TMP_DIR, name)
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def test_router_download_model():
    """Case 1: download a model at the model limit, verify SSE events and GET /models."""
    global server
    server.models_max = 1
    server.start()

    # Ensure the model is not present before we start
    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    # A download worker must not consume or evict a model slot
    _load_model_and_wait(MODEL_B, timeout=120)

    sse_events: list = []
    stop = threading.Event()
    sse_ready = threading.Event()
    sse_thread = threading.Thread(
        target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
    )
    sse_thread.start()

    # wait for the SSE client to be subscribed before triggering the download,
    # otherwise the one-shot download_finished event can be broadcast before
    # this client is registered and be lost
    assert sse_ready.wait(10), "SSE client failed to connect"

    # Trigger the download
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 200
    assert res.body.get("success") is True

    # Wait for download_finished SSE event
    finished = _wait_for_sse_event(
        sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
    )
    stop.set()

    assert finished, "Never received download_finished SSE event"
    assert any(
        e.get("event") == "download_progress" and e.get("model") == MODEL_DOWNLOAD_ID
        for e in sse_events
    ), "No download_progress events received"

    # Model should now appear in GET /models
    ids = _get_model_ids(is_reload=False)
    assert MODEL_DOWNLOAD_ID in ids, f"{MODEL_DOWNLOAD_ID} not found in /models after download"
    assert _get_model_status(MODEL_B) == "loaded"


def test_router_delete_model():
    """Case 2: delete the downloaded model, verify it disappears from GET /models."""
    global server
    server.start()

    # Ensure the model exists (download it if needed)
    if MODEL_DOWNLOAD_ID not in _get_model_ids(is_reload=False):
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        # subscribe before triggering the download so the one-shot
        # download_finished event is not lost (see test_router_download_model)
        assert sse_ready.wait(10), "SSE client failed to connect"
        res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
        assert res.status_code == 200
        finished = _wait_for_sse_event(
            sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
        )
        stop.set()
        assert finished, "Model did not finish downloading before delete test"

    # Delete the model
    del_res = server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")
    assert del_res.status_code == 200
    assert del_res.body.get("success") is True

    # Model should no longer appear in GET /models
    ids = _get_model_ids(is_reload=False)
    assert MODEL_DOWNLOAD_ID not in ids, f"{MODEL_DOWNLOAD_ID} still present after deletion"


def test_router_download_sidecars():
    """Case 3: sidecars are a parameter of the download, never models of their own."""
    global server
    server.llama_cache = _own_cache("cache_download_sidecars")
    server.start()

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    # an unknown sidecar kind is rejected before anything starts
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": ["lora"]})
    assert res.status_code == 400
    assert MODEL_DOWNLOAD_ID not in _get_model_ids(is_reload=False)

    sse_events: list = []
    stop = threading.Event()
    sse_ready = threading.Event()
    threading.Thread(
        target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
    ).start()
    assert sse_ready.wait(10), "SSE client failed to connect"

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    finished = _wait_for_sse_event(
        sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
    )
    stop.set()
    assert finished, "Never received download_finished SSE event"

    # the model lists the sidecars it has on disk, and no sidecar is listed as a model
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    entries = {item["id"]: item for item in res.body.get("data", [])}
    assert entries[MODEL_DOWNLOAD_ID]["sidecars"] == []
    for kind in ("mmproj", "mtp", "dflash", "eagle3", "dspark"):
        assert not any(i.endswith("-" + kind) for i in entries), f"a {kind} sidecar is listed as a model"

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_instance_download():
    """An instance that downloads its files while loading relays the progress to the router."""
    global server
    server.llama_cache = _own_cache("cache_instance_download")
    server.offline = False # the instance child must be allowed to fetch the files

    preset_path = os.path.join(TMP_DIR, "test_instance_download.ini")
    with open(preset_path, "w") as f:
        f.write("[instance-dl]\nhf-repo = " + MODEL_DOWNLOAD_ID + "\n")

    server.models_preset = preset_path
    server.start()

    try:
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        assert sse_ready.wait(10), "SSE client failed to connect"

        # the preset files are not in the cache yet, so the instance downloads them while loading
        _load_model_and_wait("instance-dl", timeout=120)
        stop.set()

        assert _wait_for_sse_event(
            sse_events, "download_finished", "instance-dl", MODEL_DOWNLOAD_TIMEOUT
        ), "Never received download_finished SSE event"
        assert any(
            e.get("event") == "download_progress" and e.get("model") == "instance-dl"
            for e in sse_events
        ), "No download_progress events received"
    finally:
        os.remove(preset_path)


def test_router_instance_download_failed():
    """A failed instance download is reported even when no file was downloaded yet."""
    global server
    server.llama_cache = _own_cache("cache_instance_download_failed")
    server.offline = False # offline mode skips the download tasks, so the failure would not go through the download path

    preset_path = os.path.join(TMP_DIR, "test_instance_download_failed.ini")
    with open(preset_path, "w") as f:
        f.write("[instance-dl-fail]\nmodel-url = http://127.0.0.1:1/nonexistent.gguf\n")

    server.models_preset = preset_path
    server.start()

    try:
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        assert sse_ready.wait(10), "SSE client failed to connect"

        res = server.make_request("POST", "/models/load", data={"model": "instance-dl-fail"})
        assert res.status_code == 200

        # the download fails before any progress, the router client must still get the result
        assert _wait_for_sse_event(
            sse_events, "download_failed", "instance-dl-fail", MODEL_DOWNLOAD_TIMEOUT
        ), "Never received download_failed SSE event"
        stop.set()

        _wait_for_model_status("instance-dl-fail", {"unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        entry = {item["id"]: item for item in res.body.get("data", [])}["instance-dl-fail"]
        assert entry["status"].get("failed") is True
        assert entry["status"].get("exit_code") == 1
    finally:
        os.remove(preset_path)


def test_router_download_conflicts():
    """A download is refused over one on its way, and over a model that is running."""
    global server
    server.models_max = 2
    server.llama_cache = _own_cache("cache_download_conflicts")
    server.start()

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    # a download on its way is not started again; the entry reports the state before
    # the child fetches anything, so the probe lands inside the download
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 200
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloading"}, timeout=30)

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 400
    assert "is already downloading" in res.body["error"]["message"]

    # a loaded model holds its files, so it goes only once it is unloaded; the
    # reload that follows the download parks the entry as unloaded
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
    _load_model_and_wait(MODEL_DOWNLOAD_ID, timeout=120)

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 400
    assert "is running, unload it first" in res.body["error"]["message"]


def test_router_delete_unknown_name():
    """A name that is neither a model nor a recorded download is not found, and the
    cached tags of its repo keep their files."""
    global server
    server.llama_cache = _own_cache("cache_delete_unknown_name")
    server.start()

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)

    repo = MODEL_DOWNLOAD_ID.split(":")[0]
    res = server.make_request("DELETE", f"/models?model={repo}")
    assert res.status_code != 200
    assert "is not found" in res.body["error"]["message"]
    assert MODEL_DOWNLOAD_ID in _get_model_ids(is_reload=True)

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_incomplete_sidecars():
    """A cached model lists the sidecars its unfinished download has not written yet, until
    they are dropped."""
    global server
    cache_dir = _own_cache("cache_incomplete_sidecars")
    server.llama_cache = cache_dir
    server.start()

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
    server.stop()

    # a paused mtp of the cached model, as the record of an earlier run holds it
    partial_path = os.path.abspath(os.path.join(cache_dir, "test-mtp.gguf.downloadInProgress"))
    with open(partial_path, "w") as f:
        f.write("partial")
    with open(os.path.join(cache_dir, "unfinished-downloads.json"), "w") as f:
        json.dump({"downloads": [{
            "model":    MODEL_DOWNLOAD_ID,
            "sidecars": ["mtp"],
            "partials": [{"kind": "mtp", "path": partial_path}],
        }]}, f)

    server.start()

    def entry() -> dict:
        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        return {item["id"]: item for item in res.body.get("data", [])}[MODEL_DOWNLOAD_ID]

    assert entry()["sidecars"] == []
    assert entry()["incomplete_sidecars"] == ["mtp"]

    res = server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}&sidecar=mtp")
    assert res.status_code == 200
    assert res.body.get("success") is True
    assert not os.path.exists(partial_path)
    assert "incomplete_sidecars" not in entry()

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_preset_model_sidecars():
    """A preset model reports the sidecars its files have on disk, like a cached one."""
    global server

    preset_path = os.path.join(TMP_DIR, "test_preset_sidecars.ini")

    with open(preset_path, "w") as f:
        f.write("[preset-sidecars]\nhf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n")

    server.models_preset = preset_path
    server.start()

    try:
        # the mmproj of that repo lands next to the model, as -hf would pull it
        res = server.make_request("POST", "/models", data={"model": MODEL_A, "sidecars": ["mmproj"]})
        assert res.status_code == 200
        _wait_for_model_status(MODEL_A, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)

        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        entries = {item["id"]: item for item in res.body.get("data", [])}

        assert entries["preset-sidecars"]["source"] == "preset"
        assert entries["preset-sidecars"]["sidecars"] == ["mmproj"]
    finally:
        os.remove(preset_path)


def test_router_local_preset_listing():
    """A preset on a local file resolves from no HF repo: it lists without sidecars."""
    global server

    model_path = os.path.join(TMP_DIR, "test_local_preset.gguf")
    preset_path = os.path.join(TMP_DIR, "test_local_preset.ini")

    with open(model_path, "w") as f:
        f.write("GGUF")
    with open(preset_path, "w") as f:
        f.write(f"[local]\nmodel = {model_path}\n")

    server.models_preset = preset_path
    server.start()

    try:
        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        entries = {item["id"]: item for item in res.body.get("data", [])}

        assert entries["local"]["source"] == "preset"
        assert "sidecars" not in entries["local"]
    finally:
        os.remove(preset_path)
        os.remove(model_path)


def test_router_download_unresolved_tag():
    """A tag that resolves no file of the repo is refused before anything starts."""
    global server
    server.start()

    model = MODEL_DOWNLOAD_ID.split(":")[0] + ":Q9_Z"
    res = server.make_request("POST", "/models", data={"model": model})
    assert res.status_code == 400
    assert "resolves no file to download" in res.body["error"]["message"]
    assert model not in _get_model_ids(is_reload=False)


def test_router_download_drops_stale_partials():
    """Posting a recorded download again deletes the partials its new plan no longer writes."""
    global server

    cache_dir = _own_cache("cache_download_drops_stale_partials")
    stale_path = os.path.abspath(os.path.join(cache_dir, "test-stale.gguf.downloadInProgress"))
    record_path = os.path.join(cache_dir, "unfinished-downloads.json")

    with open(stale_path, "w") as f:
        f.write("stale")
    with open(record_path, "w") as f:
        json.dump({"downloads": [{
            "model":    MODEL_DOWNLOAD_ID,
            "sidecars": ["mtp"],
            "partials": [{"kind": "mtp", "path": stale_path}],
        }]}, f)

    server.llama_cache = cache_dir
    server.start()

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    assert not os.path.exists(stale_path), "the stale partial survived the new record"

    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_restricted_cors_same_origin_reaches_child():
    # same-origin request via LAN address must not be refused by the child
    global server
    server.cors_origins = "localhost"
    server.server_host = "0.0.0.0"
    server.start()
    lan_ip = get_lan_ip(server)
    if lan_ip is None:
        pytest.skip("no LAN address reachable from this host")  # ty: ignore[too-many-positional-arguments]
    body = {
        "model": "ggml-org-dev/tinygemma3-GGUF:Q8_0",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "hello"}],
    }
    res = server.make_request("POST", "/chat/completions", data=body, host=lan_ip, headers={
        "Origin": f"http://{lan_ip}:{server.server_port}",
        "Sec-Fetch-Site": "same-origin",
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/chat/completions", data=body, host="127.0.0.1", headers={"Origin": "http://evil.com"})
    assert res.status_code == 403


def test_router_child_refuses_browser_requests(tmp_path):
    import re
    global server
    log_path = tmp_path / "router.log"
    server.log_path = str(log_path)
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    _load_model_and_wait(model_id)

    pattern = rf"spawning server instance with name={re.escape(model_id)} on port (\d+)"
    match = None
    for _ in range(50):
        match = re.search(pattern, log_path.read_text())
        if match:
            break
        time.sleep(0.1)
    assert match, "child port not found in router log"
    child_url = f"http://127.0.0.1:{match.group(1)}"

    # non-browser clients can reach the child directly
    assert requests.get(f"{child_url}/health").status_code == 200

    for headers in [
        {"Origin": "http://evil.com"},
        {"Origin": child_url},
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
        {"Sec-Fetch-Site": "same-origin"},
    ]:
        assert requests.get(f"{child_url}/health", headers=headers).status_code == 403, headers

    # browser requests through the router still reach the child
    res = requests.post(server.make_url("/chat/completions"), json={
        "model": model_id,
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "hello"}],
    }, headers={"Origin": f"http://127.0.0.1:{server.server_port}", "Sec-Fetch-Site": "same-origin"})
    assert res.status_code == 200, res.text


# replica pools, preset-only options and hotplug (LLAMA_SERVER_DEBUG_FAKE_TIMING keeps a proxied request in flight for 2 s)

POOL_MODEL = "ggml-org-dev/test-model-stories260K"
POOL_REPLICAS = ["tiny-a", "tiny-b"]


def _write_pool_preset(file_name: str, replicas: dict[str, str] | None = None, shared: str = "") -> str:
    """a preset of one pool `tiny` with the given replicas, each with its own extra options"""
    path = os.path.join(TMP_DIR, file_name)
    text = f"[*]\nhf-repo = {POOL_MODEL}\n{shared}\n"
    for name, extra in (replicas if replicas is not None else {r: "" for r in POOL_REPLICAS}).items():
        text += f"\n[{name}]\npool = tiny\nalias = tiny\nload-on-startup = true\n{extra}\n"
    with open(path, "w") as f:
        f.write(text)
    return path


def _start_pool_router(preset_path: str, wait_loaded: int = 2) -> None:
    server.models_preset = preset_path
    server.n_slots = 2
    server.n_ctx = 2048
    server.server_metrics = True
    server.start()
    if wait_loaded:
        _wait_pool(lambda m: sum(1 for r in POOL_REPLICAS if m.get(r, {}).get("slots") == 2) >= wait_loaded, timeout=180)


def _models() -> dict:
    # not make_request: the tests poll this and its output would flood the log
    res = requests.get(server.make_url("/models"), timeout=30)
    assert res.status_code == 200
    return {item["id"]: item for item in res.json()["data"]}


def _wait_pool(pred, timeout: float = 60):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = _models()
        if pred(last):
            return last
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for the pool state, last: {json.dumps({k: v.get('status') for k, v in (last or {}).items()})[:2000]}")


def _completion(model: str = "tiny", headers: dict | None = None) -> ServerResponse:
    return server.make_request("POST", "/completion", data={"model": model, "prompt": "hello", "n_predict": 4}, headers=headers, timeout=120)


def _replica_pids(port: int) -> list[int]:
    needle = b"--port\0" + str(port).encode() + b"\0"
    pids = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as f:
                    if needle in f.read() + b"\0":
                        pids.append(int(entry))
            except OSError:
                pass
    return pids


def _replica_port(entry: dict) -> int:
    args = entry["status"]["args"]
    return int(args[args.index("--port") + 1])


def _metric_value(text: str, series: str) -> float:
    for line in text.splitlines():
        if line.startswith(series + " "):
            return float(line.split()[-1])
    raise AssertionError(f"series {series} not found")


def _child_metric(replica: str, name: str) -> float:
    res = server.make_request("GET", f"/metrics?model={replica}")
    assert res.status_code == 200
    return _metric_value(res.body, name)


def test_router_pool_capacity_and_listing():
    """two replicas with two slots each run four requests at once, a fifth waits"""
    preset = _write_pool_preset("test_pool_capacity.ini", shared="parallel = 2")
    try:
        _start_pool_router(preset)
        models = _models()
        pool = models["tiny"]
        assert pool["status"]["value"] == "loaded"
        assert sorted(pool["pool"]["replicas"]) == POOL_REPLICAS
        assert pool["pool"]["slots_total"] == 4
        for r in POOL_REPLICAS:
            assert models[r]["pool"] == "tiny"
            assert models[r]["slots"] == 2
            assert models[r]["draining"] is False and models[r]["held"] is False

        # /v1/models lists the pool, not its replicas
        res = server.make_request("GET", "/v1/models")
        ids = {item["id"] for item in res.body["data"]}
        assert "tiny" in ids and not (set(POOL_REPLICAS) & ids)

        bgs = [_Bg(_completion).start() for _ in range(4)]
        time.sleep(0.3)
        bgs.append(_Bg(_completion).start())
        time.sleep(0.7)
        models = _models()
        assert models["tiny"]["pool"]["slots_busy"] == 4
        assert models["tiny"]["pool"]["queued"] == 1
        assert models["tiny-a"]["in_flight"] == 2 and models["tiny-b"]["in_flight"] == 2
        for i, bg in enumerate(bgs):
            bg.join()
            bg.assert_ok(f"request {i}")
        models = _models()
        assert models["tiny"]["pool"]["slots_busy"] == 0 and models["tiny"]["pool"]["queued"] == 0
    finally:
        os.remove(preset)


def test_router_pool_session_affinity():
    """a session keeps its replica when it is free, the conversation id outranks the session id"""
    preset = _write_pool_preset("test_pool_affinity.ini", shared="parallel = 2")
    try:
        _start_pool_router(preset)
        # a session first sees the replica with more free slots: tiny-a is busy with another session
        busy = _Bg(lambda: _completion(headers={"X-Session-Id": "s0"})).start()
        time.sleep(0.5)
        first = _completion(headers={"X-Session-Id": "s1"})
        assert first.status_code == 200
        busy.join()
        busy.assert_ok("the other session")
        assert _models()["tiny-b"]["in_flight"] == 0

        before_a = _child_metric("tiny-a", "llamacpp:prompt_tokens_total")
        before_b = _child_metric("tiny-b", "llamacpp:prompt_tokens_total")
        # both idle: without affinity the name order would pick tiny-a
        assert _completion(headers={"x-session-id": "s1"}).status_code == 200
        assert _child_metric("tiny-b", "llamacpp:prompt_tokens_total") > before_b
        assert _child_metric("tiny-a", "llamacpp:prompt_tokens_total") == before_a

        metrics = server.make_request("GET", "/metrics").body
        assert _metric_value(metrics, 'llamacpp:pool_dispatch_total{pool="tiny",replica="tiny-b",reason="affinity"}') == 1

        # an unknown conversation id has no affinity even with a known session id
        before_b = _child_metric("tiny-b", "llamacpp:prompt_tokens_total")
        assert _completion(headers={"X-Conversation-Id": "conv-1", "X-Session-Id": "s1"}).status_code == 200
        assert _child_metric("tiny-a", "llamacpp:prompt_tokens_total") > before_a
        assert _child_metric("tiny-b", "llamacpp:prompt_tokens_total") == before_b
    finally:
        os.remove(preset)


def test_router_pool_drain_and_reload():
    """an unloaded replica finishes its request, takes no new ones, and comes back on load"""
    preset = _write_pool_preset("test_pool_drain.ini", shared="parallel = 2\ndrain-timeout = 60")
    try:
        _start_pool_router(preset)
        inflight = _Bg(_completion).start()  # lands on tiny-a
        time.sleep(0.5)
        assert _models()["tiny-a"]["in_flight"] == 1

        res = server.make_request("POST", "/models/unload", data={"model": "tiny-a"})
        assert res.status_code == 200
        models = _models()
        assert models["tiny-a"]["draining"] is True and models["tiny-a"]["held"] is True
        assert models["tiny-a"]["status"]["value"] == "loaded"
        assert models["tiny"]["status"]["value"] == "loaded"

        # new requests go to the other replica while the drain runs
        later = _Bg(_completion).start()
        time.sleep(0.5)
        models = _models()
        assert models["tiny-b"]["in_flight"] == 1 and models["tiny-a"]["in_flight"] == 1

        inflight.join()
        inflight.assert_ok("the request that was in flight during the unload")
        later.join()
        later.assert_ok("the request sent during the drain")

        models = _wait_pool(lambda m: m["tiny-a"]["status"]["value"] == "unloaded")
        assert models["tiny-a"]["draining"] is False and models["tiny-a"]["held"] is True
        assert models["tiny"]["status"]["value"] == "loaded"

        # loading it again puts it back into dispatch
        res = server.make_request("POST", "/models/load", data={"model": "tiny-a"})
        assert res.status_code == 200
        models = _wait_pool(lambda m: m["tiny-a"]["slots"] == 2)
        assert models["tiny-a"]["held"] is False and models["tiny-a"]["draining"] is False
        bgs = [_Bg(_completion).start() for _ in range(2)]
        time.sleep(0.7)
        models = _models()
        assert models["tiny-a"]["in_flight"] >= 1
        for bg in bgs:
            bg.join()
            bg.assert_ok("request after the reload")
    finally:
        os.remove(preset)


def test_router_pool_waits_without_replicas():
    """with every replica unloaded a request waits, and runs once one is loaded"""
    preset = _write_pool_preset("test_pool_wait.ini", shared="parallel = 2")
    try:
        _start_pool_router(preset)
        res = server.make_request("POST", "/models/unload?wait=1", data={"model": "tiny"})
        assert res.status_code == 200
        models = _models()
        assert all(models[r]["status"]["value"] == "unloaded" and models[r]["held"] for r in POOL_REPLICAS)
        assert models["tiny"]["status"]["value"] == "unloaded"

        waiting = _Bg(_completion).start()
        time.sleep(1.5)
        assert waiting.result is None and waiting.error is None
        assert _models()["tiny"]["pool"]["queued"] == 1

        # requests that take no slot never start a replica: they are refused while none is loaded
        for method, path, data in [
            ("GET", "/props?model=tiny", None),
            ("GET", "/metrics?model=tiny", None),
            ("POST", "/tokenize", {"model": "tiny", "content": "hello"}),
        ]:
            res = server.make_request(method, path, data=data)
            assert res.status_code == 503, (path, res.body)
        assert all(_models()[r]["status"]["value"] == "unloaded" for r in POOL_REPLICAS)

        res = server.make_request("POST", "/models/load", data={"model": "tiny-b"})
        assert res.status_code == 200
        waiting.join(timeout=120)
        waiting.assert_ok("the request that waited for a replica")
        assert _models()["tiny-a"]["status"]["value"] == "unloaded"

        # a pool name loads what is not running
        res = server.make_request("POST", "/models/load", data={"model": "tiny"})
        assert res.status_code == 200
        _wait_pool(lambda m: all(m[r]["slots"] == 2 for r in POOL_REPLICAS))
        res = server.make_request("POST", "/models/load", data={"model": "tiny"})
        assert res.status_code == 400
    finally:
        os.remove(preset)


def test_router_pool_crash_restart():
    """a replica that dies is started again, unless it was being unloaded"""
    preset = _write_pool_preset("test_pool_crash.ini", shared="parallel = 2\ndrain-timeout = 60")
    try:
        _start_pool_router(preset)
        entry = _models()["tiny-a"]
        port = _replica_port(entry)
        pids = _replica_pids(port)
        assert pids
        for pid in pids:
            os.kill(pid, signal.SIGKILL)
        _wait_pool(lambda m: m["tiny-a"]["status"]["value"] == "unloaded", timeout=30)
        models = _wait_pool(lambda m: m["tiny-a"]["slots"] == 2, timeout=120)
        new_pids = _replica_pids(_replica_port(models["tiny-a"]))
        assert new_pids and not set(new_pids) & set(pids)
        assert _completion().status_code == 200

        # killed while draining: the unload stands, no restart
        inflight = _Bg(_completion).start()
        time.sleep(0.5)
        assert _models()["tiny-a"]["in_flight"] == 1
        assert server.make_request("POST", "/models/unload", data={"model": "tiny-a"}).status_code == 200
        for pid in _replica_pids(_replica_port(_models()["tiny-a"])):
            os.kill(pid, signal.SIGKILL)
        _wait_pool(lambda m: m["tiny-a"]["status"]["value"] == "unloaded", timeout=30)
        time.sleep(5)  # the first backoff is 1 s, a load takes 2 s more
        models = _models()
        assert models["tiny-a"]["status"]["value"] == "unloaded" and models["tiny-a"]["held"] is True
        inflight.join()
    finally:
        os.remove(preset)


def test_router_pool_metrics():
    """GET /metrics serves the pool series and the replicas' own, relabeled; ?model= proxies one child"""
    preset = _write_pool_preset("test_pool_metrics.ini", shared="parallel = 2")
    try:
        _start_pool_router(preset)
        assert _completion().status_code == 200
        res = server.make_request("GET", "/metrics")
        assert res.status_code == 200
        text = res.body
        for r in POOL_REPLICAS:
            assert _metric_value(text, f'llamacpp:pool_replica_slots{{pool="tiny",replica="{r}"}}') == 2
            assert _metric_value(text, f'llamacpp:pool_replica_ready{{pool="tiny",replica="{r}"}}') == 1
            assert _metric_value(text, f'llamacpp:pool_replica_draining{{pool="tiny",replica="{r}"}}') == 0
            assert _metric_value(text, f'llamacpp:pool_replica_in_flight{{pool="tiny",replica="{r}"}}') == 0
            assert _metric_value(text, f'llamacpp:pool_replica_scrape_errors_total{{replica="{r}"}}') == 0
            assert f'llamacpp:prompt_tokens_total{{replica="{r}"}} ' in text
        assert _metric_value(text, 'llamacpp:pool_requests_queued{pool="tiny"}') == 0
        assert _metric_value(text, 'llamacpp:pool_dispatched_total{pool="tiny"}') == 1
        assert _metric_value(text, 'llamacpp:pool_dispatch_total{pool="tiny",replica="tiny-a",reason="free"}') == 1
        assert _metric_value(text, 'llamacpp:pool_queue_wait_seconds_total{pool="tiny"}') >= 0
        assert text.count("# TYPE llamacpp:prompt_tokens_total ") == 1
        assert text.count("# HELP llamacpp:prompt_tokens_total ") == 1

        child = server.make_request("GET", "/metrics?model=tiny-a").body
        assert "llamacpp:prompt_tokens_total " in child and "replica=" not in child

        # a replica that is down is not scraped
        server.make_request("POST", "/models/unload?wait=1", data={"model": "tiny-b"})
        text = server.make_request("GET", "/metrics").body
        assert 'llamacpp:prompt_tokens_total{replica="tiny-b"}' not in text
        assert _metric_value(text, 'llamacpp:pool_replica_ready{pool="tiny",replica="tiny-b"}') == 0
    finally:
        os.remove(preset)


def test_router_child_env_and_drain_timeout_on_plain_model():
    """child-env reaches the child, router-owned keys do not, and drain-timeout holds a plain model's unload"""
    preset = os.path.join(TMP_DIR, "test_child_env.ini")
    with open(preset, "w") as f:
        f.write(
            f"[env-child]\nhf-repo = {POOL_MODEL}\n"
            "child-env = LLAMA_ARG_ENDPOINT_PROPS=1;LLAMA_API_KEY=secret;BROKEN\n"
            "drain-timeout = 60\n"
            f"\n[plain-child]\nhf-repo = {POOL_MODEL}\n"
        )
    try:
        server.models_preset = preset
        server.start()
        _load_model_and_wait("env-child", timeout=120)
        _load_model_and_wait("plain-child", timeout=120)
        res = server.make_request("GET", "/props?model=env-child")
        assert res.status_code == 200 and res.body["endpoint_props"] is True  # LLAMA_API_KEY did not make it: no 401
        res = server.make_request("GET", "/props?model=plain-child")
        assert res.status_code == 200 and res.body["endpoint_props"] is False

        inflight = _Bg(lambda: _completion("env-child")).start()
        time.sleep(0.5)
        assert server.make_request("POST", "/models/unload", data={"model": "env-child"}).status_code == 200
        inflight.join()
        inflight.assert_ok("the request in flight during the drain")
        _wait_for_model_status("env-child", {"unloaded"})
    finally:
        os.remove(preset)


def test_router_child_launcher():
    """the child starts through the launcher with the child environment; a launcher that is not executable is ignored"""
    marker = os.path.join(TMP_DIR, "launcher_marker.txt")
    launcher = os.path.join(TMP_DIR, "launcher.sh")
    preset = os.path.join(TMP_DIR, "test_launcher.ini")
    with open(launcher, "w") as f:
        f.write(f'#!/bin/sh\necho "$LAUNCH_MARK" > "{marker}"\nexec "$@"\n')
    os.chmod(launcher, 0o755)
    if os.path.exists(marker):
        os.remove(marker)
    with open(preset, "w") as f:
        f.write(
            f"[launched]\nhf-repo = {POOL_MODEL}\nchild-launcher = {launcher}\nchild-env = LAUNCH_MARK=through-launcher\n"
            f"\n[not-launched]\nhf-repo = {POOL_MODEL}\nchild-launcher = /nonexistent/launcher\n"
        )
    try:
        server.models_preset = preset
        server.start()
        _load_model_and_wait("launched", timeout=120)
        with open(marker) as f:
            assert f.read().strip() == "through-launcher"
        assert _models()["launched"]["status"]["args"][0] == launcher
        assert _completion("launched").status_code == 200

        _load_model_and_wait("not-launched", timeout=120)
        assert _models()["not-launched"]["status"]["args"][0] != "/nonexistent/launcher"
        assert _completion("not-launched").status_code == 200
    finally:
        for path in (marker, launcher, preset):
            if os.path.exists(path):
                os.remove(path)


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_router_preset_port():
    """a port in a preset is the port of its child; the router's port and a running instance's port are refused"""
    port = _free_port()
    preset = os.path.join(TMP_DIR, "test_preset_port.ini")
    with open(preset, "w") as f:
        f.write(
            f"[fixed]\nhf-repo = {POOL_MODEL}\nport = {port}\n"
            f"\n[same-port]\nhf-repo = {POOL_MODEL}\nport = {port}\n"
            f"\n[router-port]\nhf-repo = {POOL_MODEL}\nport = {server.server_port}\n"
        )
    try:
        server.models_preset = preset
        server.start()
        _load_model_and_wait("fixed", timeout=120)
        args = _models()["fixed"]["status"]["args"]
        assert args[args.index("--port") + 1] == str(port)
        assert requests.get(f"http://127.0.0.1:{port}/health").status_code == 200
        assert _completion("fixed").status_code == 200

        res = server.make_request("POST", "/models/load", data={"model": "same-port"})
        assert res.status_code == 400 and "in use" in json.dumps(res.body) and "fixed" in json.dumps(res.body)
        assert _get_model_status("same-port") == "unloaded"
        res = server.make_request("POST", "/models/load", data={"model": "router-port"})
        assert res.status_code == 400 and "router" in json.dumps(res.body)
        assert _get_model_status("router-port") == "unloaded"

        # once the first one is gone the port is free again
        server.make_request("POST", "/models/unload?wait=1", data={"model": "fixed"})
        _load_model_and_wait("same-port", timeout=120)
        assert _completion("same-port").status_code == 200
    finally:
        os.remove(preset)


def test_router_pool_held_replica_not_reloaded_by_requests():
    """a request that waits for a draining replica does not start it again once the drain ended"""
    preset = _write_pool_preset("test_pool_held.ini", shared="parallel = 2\ndrain-timeout = 60")
    try:
        _start_pool_router(preset)
        inflight = _Bg(_completion).start()  # lands on tiny-a
        time.sleep(0.5)
        assert server.make_request("POST", "/models/unload", data={"model": "tiny-a"}).status_code == 200
        # addressed by its own name the request waits for the drain, then must find the replica held
        getter = _Bg(lambda: server.make_request("GET", "/props?model=tiny-a")).start()
        inflight.join()
        inflight.assert_ok("the request in flight during the unload")
        getter.join()
        assert getter.result is not None and getter.result.status_code == 400, getter.result and getter.result.body
        assert "held" in json.dumps(getter.result.body)
        _wait_pool(lambda m: m["tiny-a"]["status"]["value"] == "unloaded")
        time.sleep(3)
        models = _models()
        assert models["tiny-a"]["status"]["value"] == "unloaded" and models["tiny-a"]["held"] is True

        # an explicit load is what releases the hold
        assert server.make_request("POST", "/models/load", data={"model": "tiny-a"}).status_code == 200
        models = _wait_pool(lambda m: m["tiny-a"]["slots"] == 2)
        assert models["tiny-a"]["held"] is False
    finally:
        os.remove(preset)


def test_router_pool_slotless_routes_take_no_lease():
    """tokenize, control and agent-plan do not queue behind generations of a saturated pool"""
    preset = _write_pool_preset("test_pool_slotless.ini", shared="parallel = 2")
    try:
        _start_pool_router(preset)
        bgs = [_Bg(_completion).start() for _ in range(4)]
        time.sleep(0.5)
        assert _models()["tiny"]["pool"]["slots_busy"] == 4

        agent_plan = _Bg(lambda: server.make_request("POST", "/agent-plan", data={"model": "tiny", "session": "s1", "agents": [{"agent": "a", "rank": 1}]})).start()
        tokenize = _Bg(lambda: server.make_request("POST", "/tokenize", data={"model": "tiny", "content": "hello"})).start()
        control = _Bg(lambda: server.make_request("POST", "/v1/chat/completions/control", data={"model": "tiny", "id": "none", "action": "reasoning_end"})).start()
        time.sleep(0.2)  # the generations stay in flight for 2 s of fake timing
        pool = _models()["tiny"]["pool"]
        assert pool["queued"] == 0 and pool["slots_busy"] == 4
        agent_plan.join()
        agent_plan.assert_ok("agent plan")
        tokenize.join()
        tokenize.assert_ok("tokenize")
        control.join()
        assert control.result is not None and control.result.status_code != 503
        for i, bg in enumerate(bgs):
            bg.join()
            bg.assert_ok(f"request {i}")
    finally:
        os.remove(preset)


def test_router_pool_api_prefix_keeps_leases():
    """with --api-prefix a generation still takes a slot, a tokenize still takes none"""
    preset = _write_pool_preset("test_pool_prefix.ini", shared="parallel = 2")
    try:
        server.api_prefix = "/pfx"
        _start_pool_router(preset)
        bgs = [_Bg(_completion).start() for _ in range(4)]
        time.sleep(0.3)
        bgs.append(_Bg(_completion).start())
        time.sleep(0.7)
        pool = _models()["tiny"]["pool"]
        assert pool["slots_busy"] == 4 and pool["queued"] == 1
        # no lease: it neither queues nor counts against the slots
        tokenize = _Bg(lambda: server.make_request("POST", "/tokenize", data={"model": "tiny", "content": "hello"})).start()
        time.sleep(0.5)
        pool = _models()["tiny"]["pool"]
        assert pool["slots_busy"] == 4 and pool["queued"] == 1
        tokenize.join()
        tokenize.assert_ok("tokenize")
        for i, bg in enumerate(bgs):
            bg.join()
            bg.assert_ok(f"request {i}")
        # /v1/models lists the pool and hides the replicas under the prefix too
        res = server.make_request("GET", "/v1/models")
        ids = {item["id"] for item in res.body["data"]}
        assert "tiny" in ids and not (set(POOL_REPLICAS) & ids)
    finally:
        os.remove(preset)


def test_router_pool_priority():
    """among equally free replicas the one with the lower pool-priority goes first"""
    preset = _write_pool_preset("test_pool_priority.ini", replicas={"tiny-a": "pool-priority = 5", "tiny-b": "pool-priority = 1"}, shared="parallel = 2")
    try:
        _start_pool_router(preset)
        assert _models()["tiny-b"]["priority"] == 1 and _models()["tiny-a"]["priority"] == 5
        assert _completion().status_code == 200
        text = server.make_request("GET", "/metrics").body
        assert _metric_value(text, 'llamacpp:pool_dispatch_total{pool="tiny",replica="tiny-b",reason="free"}') == 1
        assert _metric_value(text, 'llamacpp:pool_dispatch_total{pool="tiny",replica="tiny-a",reason="free"}') == 0
    finally:
        os.remove(preset)
