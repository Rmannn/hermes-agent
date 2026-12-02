"""A stored Kimi Code / Z.AI key keeps the endpoint its key works on (#5908, #91846)."""

from __future__ import annotations

import json

import pytest

_KEY_ENV = ("KIMI_API_KEY", "KIMI_CODING_API_KEY", "KIMI_CN_API_KEY", "KIMI_BASE_URL",
            "GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY", "GLM_BASE_URL")


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in _KEY_ENV:
        monkeypatch.delenv(name, raising=False)
    return home


class _Resp:
    def __init__(self, status_code):
        self.status_code = status_code


@pytest.mark.parametrize(("provider", "api_key", "model_base_url", "expected"), [
    ("kimi-coding", "sk-kimi-test", "", "https://api.kimi.com/coding"),
    ("kimi-coding-cn", "sk-kimi-test", "", "https://api.kimi.com/coding"),
    ("kimi-coding", "legacy-moonshot-key", "", "https://api.moonshot.ai/v1"),
    ("zai", "id.codingplan", "", "https://api.z.ai/api/coding/paas/v4"),
    # model.base_url proxies rows left at the registry default, so the default is kept.
    ("kimi-coding", "sk-kimi-test", "https://kimi-proxy.example/v1", "https://api.moonshot.ai/v1"),
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "https://api.kimi.com/coding"),
])
def test_auth_add_stores_the_endpoint_the_key_works_on(hermes_home, monkeypatch, provider, api_key, model_base_url, expected):
    if model_base_url:
        model = {"provider": provider, "default": "kimi-for-coding", "base_url": model_base_url}
        (hermes_home / "config.yaml").write_text(json.dumps({"model": model}), encoding="utf-8")
    # A Coding Plan key: 429/1113 on the metered endpoints, 200 on the Coding Plan one.
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi.httpx, "post",
                        lambda url, **_kw: _Resp(200 if url.startswith("https://api.z.ai/api/coding/") else 429))
    from hermes_cli.auth_commands import auth_add_command

    args = type("Args", (), {"provider": provider, "auth_type": "api-key", "api_key": api_key, "label": "manual"})()
    auth_add_command(args)

    rows = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"][provider]
    assert [row["base_url"] for row in rows] == [expected]


_PROXY = "https://kimi-proxy.example/v1"


@pytest.mark.parametrize(("provider", "api_key", "stored", "model_base_url", "expected"), [
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "", "https://api.kimi.com/coding"),
    ("kimi-coding-cn", "sk-kimi-test", "https://api.moonshot.cn/v1", "", "https://api.kimi.com/coding"),
    ("kimi-coding", "sk-kimi-test", _PROXY, "", _PROXY),
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", _PROXY, _PROXY),
    # The model picker saves the registry default; that is no proxy.
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "https://api.moonshot.ai/v1", "https://api.kimi.com/coding"),
    ("kimi-coding", "legacy-moonshot-key", "https://api.moonshot.ai/v1", "", "https://api.moonshot.ai/v1"),
    # A Z.AI row stored at a generic endpoint (e.g. added during a Coding Plan outage) is no verdict.
    ("zai", "id.codingplan", "https://api.z.ai/api/paas/v4", "", "https://api.z.ai/api/coding/paas/v4"),
    ("zai", "id.codingplan", "https://open.bigmodel.cn/api/paas/v4", "", "https://api.z.ai/api/coding/paas/v4"),
    ("zai", "id.codingplan", _PROXY, "", _PROXY),
])
def test_runtime_routes_pool_rows_stamped_with_the_registry_default(
        hermes_home, monkeypatch, provider, api_key, stored, model_base_url, expected):
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(zai_kimi.httpx, "post",
                        lambda url, **_kw: _Resp(200 if url.startswith("https://api.z.ai/api/coding/") else 429))
    row = {"id": "row1", "label": "old", "auth_type": "api_key", "priority": 0, "source": "manual",
           "access_token": api_key, "base_url": stored}
    store = json.dumps({"version": 1, "credential_pool": {provider: [row]}})
    (hermes_home / "auth.json").write_text(store, encoding="utf-8")
    model = {"provider": provider, "default": "kimi-for-coding", "base_url": model_base_url}
    (hermes_home / "config.yaml").write_text(json.dumps({"model": model}), encoding="utf-8")
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested=provider)
    assert (runtime["api_key"], runtime["base_url"].rstrip("/")) == (api_key, expected)


@pytest.mark.parametrize(("provider", "env_var", "model_base_url", "expected"), [
    ("kimi-coding-cn", "KIMI_CN_API_KEY", _PROXY, _PROXY),
    ("kimi-coding-cn", "KIMI_CN_API_KEY", "", "https://api.kimi.com/coding"),
    ("kimi-coding", "KIMI_API_KEY", _PROXY, _PROXY),
    ("kimi-coding", "KIMI_API_KEY", "", "https://api.kimi.com/coding"),
])
def test_env_seeded_kimi_key_keeps_the_configured_model_proxy(
        hermes_home, monkeypatch, provider, env_var, model_base_url, expected):
    """A Kimi env key under an explicit model.base_url stays proxied, as before key routing;
    without one the key goes to the endpoint it works on."""
    monkeypatch.setenv(env_var, "sk-kimi-test")
    model = {"provider": provider, "default": "kimi-for-coding", "base_url": model_base_url}
    (hermes_home / "config.yaml").write_text(json.dumps({"model": model}), encoding="utf-8")
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested=provider)
    assert (runtime["api_key"], runtime["base_url"].rstrip("/")) == ("sk-kimi-test", expected)


def test_zai_multi_key_pool_load_never_probes(hermes_home, monkeypatch):
    """Pool load runs several times per turn: it must not send billed probe POSTs. A request
    detects its row's endpoint once and saves it; each key keeps its own cached detection."""
    import hermes_cli.auth_zai_kimi as zai_kimi
    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider
    monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})
    posts = []
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **_kw: posts.append(url) or _Resp(
        200 if url.startswith("https://api.z.ai/api/coding/") else 429))
    detections = []
    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint",
                        lambda key, **kw: detections.append(key) or zai_kimi.detect_zai_endpoint(key, **kw))
    generic, coding = "https://api.z.ai/api/paas/v4", "https://api.z.ai/api/coding/paas/v4"
    rows = [{"id": f"row{i}", "label": f"k{i}", "auth_type": "api_key", "priority": i, "source": "manual",
             "access_token": key, "base_url": generic} for i, key in enumerate(("id.keyA", "id.keyB"))]
    # A hand-edited legacy slot whose key hash is no string is read as absent, not a crash.
    corrupt = {"zai": {"detected_endpoint": {"key_hash": ["x"], "base_url": coding}}}
    store = {"version": 1, "credential_pool": {"zai": rows}, "providers": corrupt}
    (hermes_home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    config = {"model": {"provider": "zai"}, "auxiliary": {"compression": {"provider": "zai", "model": "glm-5"}}}
    (hermes_home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

    for _ in range(3):
        assert [e.base_url for e in load_pool("zai").entries()] == [generic, generic]
    # Surfaces that only report on a runtime (gateway readiness, doctor's aux check) read the cache too.
    from hermes_cli.doctor_config import _validate_auxiliary_config
    from hermes_cli.runtime_readiness import check_runtime_readiness
    assert check_runtime_readiness("zai")["ok"] is True
    _validate_auxiliary_config(str(hermes_home / "config.yaml"), [])
    assert posts == []

    assert resolve_runtime_provider(requested="zai")["base_url"].rstrip("/") == coding
    assert detections == ["id.keyA"]
    stored = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["zai"]
    assert [row["base_url"] for row in stored] == [coding, generic]
    for key in ("id.keyB", "id.keyA", "id.keyB", "id.keyA"):
        assert zai_kimi._resolve_zai_base_url(key, generic, "") == coding
    assert [e.base_url for e in load_pool("zai").entries()] == [coding, coding]
    assert resolve_runtime_provider(requested="zai")["base_url"].rstrip("/") == coding
    assert detections == ["id.keyA", "id.keyB"]  # each key detected once, then served from its own cache


def test_zai_detection_on_the_request_path_is_bounded_and_single_flight(hermes_home, monkeypatch):
    """A pay-as-you-go key while the China Coding Plan endpoint accepts but never answers: concurrent
    requests do not each wait out every model's probe timeout or each send the full probe set, and
    the unanswered detection is cached so the next process does not stall on it again."""
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import httpx
    import hermes_cli.auth_zai_kimi as zai_kimi
    from hermes_cli.runtime_provider import resolve_runtime_provider
    hits, release = [], threading.Event()

    class _ZaiStub(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # quiet: the test asserts on hits
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            hits.append(self.path)
            if self.path.startswith("/open.bigmodel.cn/api/coding/"):
                release.wait(60)  # blackholed: connects, never answers
                return
            body = b'{"error": {"code": "1113"}}' if "/coding/" in self.path else b'{"choices": []}'
            self.send_response(429 if "/coding/" in self.path else 200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ZaiStub)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stub = f"http://127.0.0.1:{server.server_address[1]}/"
    real_post = httpx.post
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **kw: real_post(stub + url.split("://", 1)[1], **kw))
    monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})
    generic = "https://api.z.ai/api/paas/v4"
    row = {"id": "row0", "label": "paygo", "auth_type": "api_key", "priority": 0, "source": "manual",
           "access_token": "id.paygo", "base_url": generic}
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"zai": [row]}}), encoding="utf-8")
    (hermes_home / "config.yaml").write_text(json.dumps({"model": {"provider": "zai"}}), encoding="utf-8")
    urls = []
    try:
        requests = [threading.Thread(target=lambda: urls.append(resolve_runtime_provider(requested="zai")["base_url"]),
                                     daemon=True) for _ in range(4)]
        started = time.monotonic()
        for request in requests:
            request.start()
        for request in requests:
            request.join(timeout=max(0.0, started + 10 - time.monotonic()))
        assert time.monotonic() - started < 10 and [u.rstrip("/") for u in urls] == [generic] * 4
        assert len(hits) <= sum(len(ep[2]) for ep in zai_kimi.ZAI_ENDPOINTS)  # one detection's probes at most
        sent = len(hits)
        monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})  # a new process
        assert resolve_runtime_provider(requested="zai")["base_url"].rstrip("/") == generic
        assert len(hits) == sent
    finally:
        release.set()
        server.shutdown()


def test_zai_budget_cut_keeps_the_coding_plan_endpoint_that_answered(hermes_home, monkeypatch):
    """A China Coding Plan key while api.z.ai's Coding Plan endpoint accepts but never answers: the
    detection budget runs out on that probe, but bigmodel.cn's Coding Plan endpoint already answered,
    so the request goes there (not the wallet-billed generic default), as a provisional pick a later
    detection moves to Global once Global answers."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import httpx
    import hermes_cli.auth_zai_kimi as zai_kimi
    from hermes_cli.runtime_provider import resolve_runtime_provider
    release, global_up = threading.Event(), threading.Event()

    class _ZaiStub(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # quiet: the test asserts on routing
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            on_global = self.path.startswith("/api.z.ai/api/coding/")
            if on_global and not global_up.is_set():
                release.wait(60)  # blackholed: connects, never answers
                return
            ok = on_global or self.path.startswith("/open.bigmodel.cn/api/coding/")
            body = b'{"choices": []}' if ok else b'{"error": {"code": "1113"}}'
            self.send_response(200 if ok else 429)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ZaiStub)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stub = f"http://127.0.0.1:{server.server_address[1]}/"
    real_post = httpx.post
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **kw: real_post(stub + url.split("://", 1)[1], **kw))
    monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})
    coding_cn, coding_global = "https://open.bigmodel.cn/api/coding/paas/v4", "https://api.z.ai/api/coding/paas/v4"
    (hermes_home / "config.yaml").write_text(json.dumps({"model": {"provider": "zai"}}), encoding="utf-8")
    monkeypatch.setenv("GLM_API_KEY", "id.chinaplan")
    try:
        assert resolve_runtime_provider(requested="zai")["base_url"].rstrip("/") == coding_cn
        assert resolve_runtime_provider(requested="zai")["base_url"].rstrip("/") == coding_cn  # held: no re-probe

        global_up.set()
        later = zai_kimi.time.time() + zai_kimi._ZAI_PROBE_FAILURE_TTL_SECONDS + 1
        monkeypatch.setattr(zai_kimi.time, "time", lambda: later)
        assert resolve_runtime_provider(requested="zai")["base_url"].rstrip("/") == coding_global
    finally:
        release.set()
        server.shutdown()


def test_zai_row_a_request_uses_is_detected_once_and_saved(hermes_home, monkeypatch):
    """Whichever row serves a request is detected: the pick, a rotation target, the auxiliary client's
    pick, an env-seeded key. Pool load, env seeding included, sends no request."""
    import hermes_cli.auth_zai_kimi as zai_kimi
    from agent.auxiliary_client import _pool_runtime_base_url, _select_pool_entry
    from agent.credential_pool import load_pool
    monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})
    posts = []
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **_kw: posts.append(url) or _Resp(
        200 if url.startswith("https://api.z.ai/api/coding/") else 429))
    detections = []
    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint",
                        lambda key, **kw: detections.append(key) or zai_kimi.detect_zai_endpoint(key, **kw))
    generic, coding = "https://api.z.ai/api/paas/v4", "https://api.z.ai/api/coding/paas/v4"
    rows = [{"id": f"row{i}", "label": f"k{i}", "auth_type": "api_key", "priority": i, "source": "manual",
             "access_token": key, "base_url": generic} for i, key in enumerate(("id.keyA", "id.keyB"))]
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"zai": rows}}), encoding="utf-8")
    (hermes_home / "config.yaml").write_text(json.dumps({"model": {"provider": "zai"}}), encoding="utf-8")
    monkeypatch.setenv("GLM_API_KEY", "id.envC")

    for _ in range(2):
        assert {e.base_url for e in load_pool("zai").entries()} == {generic}
    assert posts == []

    _present, aux_entry = _select_pool_entry("zai", "glm-5")
    assert (_pool_runtime_base_url(aux_entry).rstrip("/"), detections) == (coding, [aux_entry.access_token])

    pool = load_pool("zai")
    used = [pool.select()]
    while (rotated := pool.mark_exhausted_and_rotate(status_code=429, api_key_hint=used[-1].access_token)) is not None:
        used.append(rotated)
    assert [e.access_token for e in used] == detections  # each key detected once, by its first use
    assert sorted(detections) == ["id.envC", "id.keyA", "id.keyB"]
    assert {e.base_url for e in used} == {coding}
    assert {e.base_url for e in load_pool("zai").entries()} == {coding}
