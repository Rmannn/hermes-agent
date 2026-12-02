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
    (hermes_home / "config.yaml").write_text(json.dumps({"model": {"provider": "zai"}}), encoding="utf-8")

    for _ in range(3):
        assert [e.base_url for e in load_pool("zai").entries()] == [generic, generic]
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
