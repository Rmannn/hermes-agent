"""Kimi Code and Z.AI endpoint auto-detection, LM Studio base-URL normalization.

Re-exported from ``hermes_cli/auth.py`` (patch targets unchanged); origin helpers are imported
lazily per function so ``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import hashlib
import threading
import time
from typing import Callable, Dict, Iterator, Optional
from hermes_cli.auth_constants import httpx

logger = logging.getLogger("hermes_cli.auth")

# Negative cache for Z.AI endpoint detection, keyed by key hash: a failed probe is not retried for
# this long. It is kept in memory and in the key's auth.json detection entry (``failed_until``), so
# a new process (cron run, CLI session, gateway restart) does not re-send the failing probes.
_ZAI_PROBE_FAILURE_TTL_SECONDS = 300
_zai_probe_failed_until: dict[str, float] = {}
# Detection runs on the request path, so it gets one total budget across all endpoints and models; an
# endpoint that has not answered by then is no verdict and the request keeps its stored URL.
_ZAI_DETECTION_BUDGET_SECONDS = 4.0
# One detection per key at a time, process-wide: concurrent requests with the same key use its
# stored URL instead of each sending the full set of billed probes.
_zai_detection_locks: dict[str, threading.Lock] = {}
_zai_detection_locks_guard = threading.Lock()
# False inside ``cached_endpoints_only()``: surfaces that only report on a runtime (readiness,
# doctor) take cached detections and send no probe.
_zai_detection_allowed: contextvars.ContextVar[bool] = contextvars.ContextVar("zai_detection_allowed", default=True)


@contextlib.contextmanager
def cached_endpoints_only() -> Iterator[None]:
    """Resolve Z.AI keys from cached detections only, sending no probe, within this block."""
    token = _zai_detection_allowed.set(False)
    try:
        yield
    finally:
        _zai_detection_allowed.reset(token)

# "sk-kimi-" keys only work on api.kimi.com/coding; legacy moonshot keys use the old default.
# NO /v1 suffix: the anthropic SDK appends "/v1/messages" itself ("/coding/v1" would 404).
KIMI_CODE_BASE_URL = "https://api.kimi.com/coding"


def _resolve_kimi_base_url(api_key: str, default_url: str, env_override: str) -> str:
    """Kimi base URL from the key prefix; an explicit KIMI_BASE_URL always wins."""
    if env_override:
        return env_override
    if api_key and api_key.startswith("sk-kimi-"):
        return KIMI_CODE_BASE_URL
    return default_url


# Z.AI bills general/coding plans and global/China endpoints separately ("Insufficient balance" on
# the wrong one), so probe once and cache. Candidate models are tried in order: newer coding-plan
# accounts may only have recent GLM slugs, older ones still glm-4.7.
_ZAI_CODING_PROBE_MODELS = ["glm-5.3", "glm-5.3-flash", "glm-5.2", "glm-5.1", "glm-5v-turbo", "glm-4.7"]
ZAI_ENDPOINTS = [
    # (id, base_url, probe_models, label)
    # Coding Plan endpoints first: one key authenticates on both, and the generic endpoint bills
    # the wallet even while plan quota remains (docs.z.ai/devpack/notice/api-key-management); an
    # account with no plan is billed the same on either (#42536). Global stays ahead of China.
    ("coding-global", "https://api.z.ai/api/coding/paas/v4",  _ZAI_CODING_PROBE_MODELS, "Global (Coding Plan)"),
    ("coding-cn",     "https://open.bigmodel.cn/api/coding/paas/v4", _ZAI_CODING_PROBE_MODELS, "China (Coding Plan)"),
    ("global",        "https://api.z.ai/api/paas/v4",        ["glm-5"],   "Global"),
    ("cn",            "https://open.bigmodel.cn/api/paas/v4", ["glm-5"],   "China"),
]
# Stamped on each detection; a generic endpoint cached without it was picked by the old
# generic-first order and is probed once more.
_ZAI_PROBE_ORDER = "coding-first"


def _zai_error_code(resp) -> str:
    """The ``error.code`` of a Z.AI error body, or "". Only that field: request ids and messages
    can contain any digit run."""
    try:
        body = resp.json()
    except ValueError:  # not JSON
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    return str(error.get("code") or "") if isinstance(error, dict) else ""


def _zai_probe_is_transient(resp) -> bool:
    """A throttle or server error says nothing about the key's entitlement on that endpoint; Z.AI's
    1113 "insufficient balance" 429 does (that plan is not on the key)."""
    if resp.status_code >= 500 or resp.status_code == 408:
        return True
    return resp.status_code == 429 and _zai_error_code(resp) != "1113"


def _probe_single_zai_endpoint(api_key: str, endpoint: tuple, timeout: float,
                               deadline: float = float("inf")) -> tuple[Optional[dict[str, str]], bool]:
    """Probe one Z.AI endpoint, trying its candidate models in order until *deadline* (monotonic):
    ``(winner or None, transient)``, where ``transient`` means some attempt failed without a verdict
    on the key (throttle, 5xx, timeout, deadline)."""
    ep_id, base_url, probe_models, label = endpoint
    transient = False
    for model in probe_models:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, True
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "stream": False, "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}]},
                timeout=min(timeout, remaining),
            )
            if resp.status_code == 200:
                logger.debug("Z.AI endpoint probe: %s (%s) model=%s OK", ep_id, base_url, model)
                return {"id": ep_id, "base_url": base_url, "model": model, "label": label}, False
            transient = transient or _zai_probe_is_transient(resp)
            logger.debug("Z.AI endpoint probe: %s model=%s returned %s", ep_id, model, resp.status_code)
        except Exception as exc:
            transient = True
            logger.debug("Z.AI endpoint probe: %s model=%s failed: %s", ep_id, model, exc)
    return None, transient


def detect_zai_endpoint(api_key: str, timeout: float = 8.0,
                        budget: float = _ZAI_DETECTION_BUDGET_SECONDS) -> Optional[dict[str, str]]:
    """Probe z.ai endpoints in parallel; first working one in ZAI_ENDPOINTS priority order, or None.
    The winner carries ``provisional`` when a higher-priority probe ended without a verdict. None
    too when *budget* seconds pass before a higher-priority probe answers: a blackholed endpoint
    otherwise held the request for every candidate model's *timeout* in turn."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    deadline = time.monotonic() + budget
    # No `with`: it would join ALL probes on exit, defeating the early return below.
    pool = ThreadPoolExecutor(max_workers=len(ZAI_ENDPOINTS))
    try:
        futures = {pool.submit(_probe_single_zai_endpoint, api_key, ep, timeout, deadline): ep[0] for ep in ZAI_ENDPOINTS}
        by_id = {ep_id: f for f, ep_id in futures.items()}

        def _first_ready() -> Optional[dict[str, str]]:
            # Walk endpoints in PRIORITY order and read each finished probe's own result: a probe
            # can be done before as_completed hands it back, and skipping it let a lower-priority
            # success win the race.
            provisional = False
            for ep in ZAI_ENDPOINTS:
                future = by_id[ep[0]]
                if not future.done():
                    return None  # a higher-priority probe is still in flight
                winner, transient = future.result() if future.exception() is None else (None, True)
                if winner is not None:
                    return {**winner, "provisional": "1"} if provisional else winner
                provisional = provisional or transient
            return None

        try:
            for _ in as_completed(futures, timeout=budget):
                winner = _first_ready()
                if winner is not None:
                    return winner
        except TimeoutError:
            logger.debug("Z.AI endpoint probe: no answer within %.1fs", budget)
        return None
    finally:
        pool.shutdown(wait=False)


def _zai_key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def _zai_detections(state: dict) -> dict:
    """Z.AI detection results by key hash. Each key has its own slot: a single shared slot made a
    multi-key pool's keys evict each other and re-probe on every resolve. ``detected_endpoint`` is
    the single slot older installs wrote; it is read as its key's entry. The file is user-editable,
    so a malformed entry is read as absent."""
    per_key = state.get("detected_endpoints")
    detections = {h: e for h, e in per_key.items() if isinstance(h, str) and isinstance(e, dict)} if isinstance(per_key, dict) else {}
    legacy = state.get("detected_endpoint")
    if isinstance(legacy, dict) and isinstance(legacy.get("key_hash"), str) and legacy["key_hash"]:
        detections.setdefault(legacy["key_hash"], legacy)
    return detections


def _cached_zai_detection(state: dict, key_hash: str) -> Optional[dict]:
    cached = _zai_detections(state).get(key_hash)
    return cached if cached and isinstance(cached.get("base_url"), str) and cached["base_url"] else None


def _zai_probe_failed_recently(state: dict, key_hash: str) -> bool:
    """A probe of this key failed on every endpoint within ``_ZAI_PROBE_FAILURE_TTL_SECONDS``, in this
    process or (per auth.json) in another one."""
    persisted = _zai_timestamp((_zai_detections(state).get(key_hash) or {}).get("failed_until"))
    return max(_zai_probe_failed_until.get(key_hash, 0.0), persisted) > time.time()


def _zai_timestamp(value) -> float:
    """A cached ``recheck_after`` / ``failed_until``; a malformed one is read as unset."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _save_zai_detection(key_hash: str, update: Callable[[dict], dict]) -> None:
    """Replace this key's detection entry with ``update(current_entry)`` under the auth-store lock.
    A failed write must not break resolution; worst case the next process probes again."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _load_provider_state, _save_auth_store, _store_provider_state
    try:
        with _auth_store_lock():
            auth_store = _load_auth_store()  # reload under lock to avoid overwriting concurrent changes
            state = _load_provider_state(auth_store, "zai") or {}
            detections = _zai_detections(state)
            state["detected_endpoints"] = {**detections, key_hash: update(detections.get(key_hash) or {})}
            state.pop("detected_endpoint", None)  # migrated into detected_endpoints above
            # set_active=False: runs on the request path; must not flip the active provider.
            _store_provider_state(auth_store, "zai", state, set_active=False)
            _save_auth_store(auth_store)
    except Exception as exc:  # health: allow BLE001 -- the cache is an optimisation; resolution goes on
        logger.warning("Z.AI: could not persist endpoint detection (%s); will re-probe next start", exc)


def _cached_zai_base_url(api_key: str, default_url: str, env_override: str) -> str:
    """``_resolve_zai_base_url`` without the probe: this key's cached detection, else *default_url*."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state
    if env_override:
        return env_override
    if not api_key:
        return default_url
    cached = _cached_zai_detection(_load_provider_state(_load_auth_store(), "zai") or {}, _zai_key_hash(api_key))
    return cached["base_url"] if cached else default_url


def _resolve_zai_base_url(api_key: str, default_url: str, env_override: str) -> str:
    """Z.AI base URL by probing endpoints; an explicit GLM_BASE_URL always wins.

    The detected endpoint is cached in provider state (auth.json) under a hash of the API key so
    subsequent starts skip the probe. Runs on the request path, so it never waits on another
    thread's detection of the same key (that request uses the cached or stored URL instead) and
    detection itself is time-boxed. Inside ``cached_endpoints_only()`` it never probes.
    """
    if env_override:
        return env_override
    # No key -> don't probe (N×M 401s); auxiliary-client auto-detection hits this for everyone.
    if not api_key:
        return default_url

    key_hash = _zai_key_hash(api_key)
    url, settled = _zai_cached_resolution(key_hash, default_url)
    if settled or not _zai_detection_allowed.get():
        return url
    with _zai_detection_locks_guard:
        lock = _zai_detection_locks.setdefault(key_hash, threading.Lock())
    if not lock.acquire(blocking=False):
        logger.debug("Z.AI: endpoint detection for this key is in flight; using %s", url)
        return url
    try:
        url, settled = _zai_cached_resolution(key_hash, default_url)  # one may have finished since the read above
        return url if settled else _detect_and_save_zai_base_url(api_key, key_hash, url)
    finally:
        lock.release()


def _zai_cached_resolution(key_hash: str, default_url: str) -> tuple[str, bool]:
    """``(url, settled)`` from this key's cached detection: *settled* means no probe is due."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state
    state = _load_provider_state(_load_auth_store(), "zai") or {}
    cached = _cached_zai_detection(state, key_hash)
    known = cached["base_url"] if cached else ""
    if known and (cached.get("probe_order") == _ZAI_PROBE_ORDER or str(cached.get("endpoint_id", "")).startswith("coding-")
                  or _zai_timestamp(cached.get("recheck_after")) > time.time()):
        logger.debug("Z.AI: using cached endpoint %s", known)
        return known, True
    # A stale generic pick still beats the registry default while its re-probe fails. Only a success
    # is persisted, so a failing key (429/401 on every endpoint) would re-run the chat-completion
    # probes on every credential-pool load — dozens of times per picker open.
    return known or default_url, _zai_probe_failed_recently(state, key_hash)


def _detect_and_save_zai_base_url(api_key: str, key_hash: str, fallback: str) -> str:
    """Probe this key's endpoints (bounded by ``_ZAI_DETECTION_BUDGET_SECONDS``) and cache the verdict;
    no verdict in time is cached as a failure, so the next process does not wait on it again."""
    from hermes_cli.auth import detect_zai_endpoint
    detected = detect_zai_endpoint(api_key)
    if not (detected and detected.get("base_url")):
        logger.debug("Z.AI: probe failed, falling back to %s", fallback)
        failed_until = time.time() + _ZAI_PROBE_FAILURE_TTL_SECONDS
        _zai_probe_failed_until[key_hash] = failed_until
        _save_zai_detection(key_hash, lambda entry: {**entry, "key_hash": key_hash, "failed_until": failed_until})
        return fallback

    detected_endpoint = {
        "base_url": detected["base_url"], "endpoint_id": detected.get("id", ""),
        "model": detected.get("model", ""), "label": detected.get("label", ""),
        "key_hash": key_hash, "probe_order": _ZAI_PROBE_ORDER,
    }
    if detected.get("provisional"):
        # A Coding Plan probe was throttled or down: a generic winner is wallet-billed, so it is
        # held only until the next re-probe instead of for good.
        del detected_endpoint["probe_order"]
        detected_endpoint["recheck_after"] = time.time() + _ZAI_PROBE_FAILURE_TTL_SECONDS
    _save_zai_detection(key_hash, lambda _entry: detected_endpoint)
    logger.info("Z.AI: auto-detected endpoint %s (%s)", detected["label"], detected["base_url"])
    return detected["base_url"]


# Providers whose endpoint follows from the key: ``(api_key, registry_default, env_override) -> base_url``.
# ``hermes auth add`` and the request path (``detect_key_routed_base_url``) route a key through this table.
KEY_ROUTED_BASE_URL_RESOLVERS = {
    "kimi-coding": _resolve_kimi_base_url,
    "kimi-coding-cn": _resolve_kimi_base_url,
    "zai": _resolve_zai_base_url,
}
# The same answers without a network request: what pool load (env seeding, row repair) may apply.
_CACHED_KEY_ROUTED_BASE_URL_RESOLVERS = {**KEY_ROUTED_BASE_URL_RESOLVERS, "zai": _cached_zai_base_url}


def configured_model_base_url(provider: str, load_config: Callable[[], Optional[dict]]) -> str:
    """``model.base_url`` when ``model.provider`` is *provider* and it is not the registry default,
    else "". Runtime sends a row still at the registry default to that URL (a proxy), so key routing
    must leave such rows at the default; a saved registry default is no proxy (the model picker
    writes Moonshot's URL) and must not pin an ``sk-kimi-`` key there."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider import _config_base_url_for_provider
    model_cfg = (load_config() or {}).get("model")
    configured = _config_base_url_for_provider(model_cfg, provider) if isinstance(model_cfg, dict) else ""
    pconfig = PROVIDER_REGISTRY.get(provider)
    return "" if pconfig and configured == pconfig.inference_base_url.rstrip("/") else configured


def env_key_base_url_resolver(provider: str, load_config: Callable[[], Optional[dict]]) -> Optional[Callable]:
    """The resolver env seeding routes *provider*'s keys through, or None to keep the registry default.
    It never probes: env seeding runs inside every pool load, so a Z.AI env key takes only its cached
    detection and is detected by ``detect_key_routed_base_url`` when a request uses its row.

    A Kimi env row (either region) left at the default is what an explicit ``model.base_url`` proxies,
    so routing it by key while one is configured would bypass the proxy.
    """
    resolve = _CACHED_KEY_ROUTED_BASE_URL_RESOLVERS.get(provider)
    if resolve is _resolve_kimi_base_url and configured_model_base_url(provider, load_config):
        return None
    return resolve


def _key_routed_rows(provider: str, entries: list, load_config: Callable[[], Optional[dict]]) -> list:
    """Rows of *entries* whose stored URL is only a snapshot of key routing.

    Kimi rows written before key routing existed, or by ``hermes auth add``, keep Moonshot's URL
    forever, and ``sk-kimi-`` keys 401 there (#5908). A Z.AI row stored at the registry default or a
    generic endpoint may be a fallback picked while the Coding Plan endpoint was down. A Coding Plan
    pick is a verdict and is kept. Any other stored URL is the user's choice and stays, and so does
    the default while ``model.base_url`` routes it.
    """
    from hermes_cli.auth import PROVIDER_REGISTRY
    pconfig = PROVIDER_REGISTRY.get(provider)
    if pconfig is None or provider not in KEY_ROUTED_BASE_URL_RESOLVERS:
        return []
    routed = {"", pconfig.inference_base_url.rstrip("/")}
    if provider == "zai":
        routed |= {ep[1].rstrip("/") for ep in ZAI_ENDPOINTS if not ep[0].startswith("coding-")}
    stale = [e for e in entries if e.access_token and str(e.base_url or "").rstrip("/") in routed]
    return [] if not stale or configured_model_base_url(provider, load_config) else stale


def repair_key_routed_pool_base_urls(provider: str, entries: list, load_config: Callable[[], Optional[dict]]) -> None:
    """Re-route key-routed pool rows by their key on load, without a network request.

    Pool load runs several times per turn and from the picker, so a Z.AI row only takes its key's
    cached detection here; ``detect_key_routed_base_url`` probes when a request is made with it.
    """
    from hermes_cli.auth import PROVIDER_REGISTRY, provider_env_base_url
    rows = _key_routed_rows(provider, entries, load_config)
    if not rows:
        return
    pconfig = PROVIDER_REGISTRY[provider]
    resolve, env_url = _CACHED_KEY_ROUTED_BASE_URL_RESOLVERS[provider], provider_env_base_url(pconfig)
    for entry in rows:
        entry.base_url = resolve(entry.access_token, entry.base_url or pconfig.inference_base_url, env_url)


def detect_key_routed_base_url(provider: str, entry, load_config: Callable[[], Optional[dict]]) -> Optional[str]:
    """The URL a request with pool row *entry* should go to, probing Z.AI's endpoints when its key
    has no cached detection; None when the row's stored URL stands."""
    from hermes_cli.auth import PROVIDER_REGISTRY, provider_env_base_url
    if not _key_routed_rows(provider, [entry], load_config):
        return None
    pconfig = PROVIDER_REGISTRY[provider]
    stored = entry.base_url or pconfig.inference_base_url
    url = KEY_ROUTED_BASE_URL_RESOLVERS[provider](entry.access_token, stored, provider_env_base_url(pconfig))
    return url if url.rstrip("/") != stored.rstrip("/") else None


def _normalize_lmstudio_runtime_base_url(base_url: str) -> str:
    """Return the OpenAI-compatible LM Studio runtime base URL.

    LM Studio's native management API lives under ``/api/v1`` while its OpenAI-compatible chat
    endpoint lives under ``/v1``; users paste either form, so normalize before the SDK appends
    ``/chat/completions``.
    """
    root = str(base_url or "").strip().rstrip("/")
    for suffix in ("/api/v1", "/api", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)].rstrip("/")
            break
    return (root or "http://127.0.0.1:1234") + "/v1"
