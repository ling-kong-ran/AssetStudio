"""Short-lived signed preview links for cloud assets (core_daemon/cloud_assets.py, core_daemon/preset_store.py):
anonymous ticket issuance, HMAC-SHA256 verification with domain-separated key, TTL env + clamps, expiry,
draft/delisted/withdrawn and version-rotation invalidation, and daemon-side open_preview retry + export gate."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import struct
import time
import urllib.parse
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from cloud_fixture import _serve, make_cloud, preset_account, seed_vfx_preset
from core_daemon import (
    api,
    cloud_assets,
    paid_export,
    preset_crypto,
    preset_store,
    vfx_delivery,
    vfx_library,
)
from core_daemon.store import Problem, Store
from vfx_designs import synthetic


def _marked_glb(marker: str) -> bytes:
    """Minimal valid glTF 2.0 GLB containing an unmistakable ASCII marker in both JSON and BIN chunks."""
    doc = json.dumps({"asset": {"version": "2.0", "extras": {"marker": marker}}}).encode("utf-8")
    doc += b" " * ((4 - len(doc) % 4) % 4)
    raw_bin = f"PREVIEW_MARKER::{marker}::END".encode("utf-8")
    raw_bin += b"\x00" * ((4 - len(raw_bin) % 4) % 4)
    body = struct.pack("<I4s", len(doc), b"JSON") + doc + struct.pack("<I4s", len(raw_bin), b"BIN\0") + raw_bin
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _package(manifest: dict[str, Any], files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for name, body in files.items():
            z.writestr(name, body)
    return out.getvalue()


def _upload_model(cloud, slug: str, payload: bytes, *, tier: str = "free", price: int = 0,
                  plan_free: bool = False, publish: bool = True) -> dict[str, Any]:
    manifest = {
        "family": "model",
        "slug": slug,
        "files": [f"{slug}.glb"],
        "entry": f"{slug}.glb",
        "tier": tier,
        "price": price,
        "planFree": plan_free,
        "publish": publish,
        "i18n": {"zh-CN": {"name": f"模型 {slug}"}, "en": {"name": f"Model {slug}"}},
        "meta": {"group": "场景类"},
    }
    resp = cloud.client.post(
        "/ops/assets/upload",
        params={"filename": f"{slug}.zip"},
        content=_package(manifest, {f"{slug}.glb": payload}),
        headers={**cloud.ops, "Content-Type": "application/zip"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _marked_vfx_graph(marker: str) -> dict[str, Any]:
    item = deepcopy(synthetic("shield"))
    item["graph"]["layers"][0]["name"] = f"marker_{marker}"
    return item


TIER_ASSETS = (
    ("tier_free", "free", 0, False, "MARKER_FREE_ALPHA_9101"),
    ("tier_plan", "plan", 0, False, "MARKER_PLAN_BETA_9102"),
    ("tier_credits", "credits", 20, False, "MARKER_CREDITS_GAMMA_9103"),
    ("tier_plan_free", "credits", 15, True, "MARKER_PLANFREE_DELTA_9104"),
)


@pytest.fixture(scope="module")
def preview_cloud(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    made = make_cloud(tmp_path_factory.mktemp("preview_cloud"), patch)
    stop = _serve(made)
    payloads: dict[str, bytes] = {}
    markers: dict[str, bytes] = {}
    for slug, tier, price, plan_free, marker in TIER_ASSETS:
        data = _marked_glb(marker)
        _upload_model(made, slug, data, tier=tier, price=price, plan_free=plan_free, publish=True)
        ident = f"model.{slug}"
        payloads[ident] = data
        markers[ident] = marker.encode("utf-8")

    # Seed a paid VFX preset and a free VFX preset for daemon-side preview_design + export gate tests.
    paid_vfx = _marked_vfx_graph("MARKER_VFX_PAID_9201")
    seed_vfx_preset(
        made,
        "paid_shield",
        paid_vfx["graph"],
        tier="credits",
        price=15,
        kind=paid_vfx["kind"],
        color=paid_vfx["color"],
        category=paid_vfx["category"],
        tags=tuple(paid_vfx["tags"]),
    )
    free_vfx = _marked_vfx_graph("MARKER_VFX_FREE_9202")
    seed_vfx_preset(
        made,
        "free_shield",
        free_vfx["graph"],
        tier="free",
        price=0,
        kind=free_vfx["kind"],
        color=free_vfx["color"],
        category=free_vfx["category"],
        tags=tuple(free_vfx["tags"]),
    )
    made.payloads = payloads  # type: ignore[attr-defined]
    made.markers = markers  # type: ignore[attr-defined]
    try:
        yield made
    finally:
        stop()
        patch.undo()


def _http(cloud) -> httpx.Client:
    return httpx.Client(base_url=cloud.url, timeout=10.0)


def _issue(http: httpx.Client, ident: str) -> dict[str, Any]:
    resp = http.post(f"/public/assets/{ident}/preview-link")
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("cache-control") == "no-store"
    doc = resp.json()
    assert isinstance(doc.get("url"), str) and isinstance(doc.get("expiresAt"), int)
    return doc


def _parse_url(url: str) -> tuple[str, dict[str, str]]:
    parsed = urllib.parse.urlsplit(url)
    params = {k: v for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)}
    return parsed.path, params


# ---------------------------------------------------------------------------
# Cloud-side signed preview link behaviour (real HTTP cloud)
# ---------------------------------------------------------------------------
def test_parameterless_preview_refused_for_every_tier(preview_cloud, monkeypatch):
    decrypt_calls: list[str] = []
    real_decrypt = preset_crypto.decrypt_payload

    def spy_decrypt(blob: bytes, key: bytes, version_id: str) -> bytes:
        decrypt_calls.append(version_id)
        return real_decrypt(blob, key, version_id)

    monkeypatch.setattr(preset_crypto, "decrypt_payload", spy_decrypt)
    with _http(preview_cloud) as http:
        for slug, _tier, _price, _pf, marker in TIER_ASSETS:
            ident = f"model.{slug}"
            resp = http.get(f"/public/assets/{ident}/preview")
            assert resp.status_code == 403, (ident, resp.status_code, resp.text)
            assert resp.json()["code"] == "PREVIEW_LINK_INVALID"
            assert marker.encode("utf-8") not in resp.content
    assert decrypt_calls == []


def test_fresh_link_returns_payload_anonymously_for_every_tier(preview_cloud):
    master = cloud_assets.master_key(preview_cloud.store)
    with _http(preview_cloud) as http:
        for slug, _tier, _price, _pf, marker in TIER_ASSETS:
            ident = f"model.{slug}"
            ticket = _issue(http, ident)
            path, params = _parse_url(ticket["url"])
            assert path == f"/public/assets/{ident}/preview"
            assert set(params) == {"v", "exp", "sig"}
            assert int(params["exp"]) == ticket["expiresAt"]
            # Domain separation: the master key itself is never used directly as the HMAC key.
            direct_hmac = hmac.new(
                master,
                preset_crypto.canonical([ident, params["v"], int(params["exp"])]),
                hashlib.sha256,
            ).hexdigest()
            assert params["sig"] != direct_hmac

            # Stateless: works with no session, and can be fetched again before expiry.
            first = http.get(ticket["url"])
            assert first.status_code == 200
            assert first.headers.get("cache-control") == "no-store"
            assert first.content == preview_cloud.payloads[ident]
            assert marker.encode("utf-8") in first.content

            second = http.get(ticket["url"])
            assert second.status_code == 200 and second.content == preview_cloud.payloads[ident]


def test_tampered_malformed_or_cross_asset_links_refused(preview_cloud):
    ident = "model.tier_credits"
    other = "model.tier_plan"
    marker = preview_cloud.markers[ident]
    other_marker = preview_cloud.markers[other]
    with _http(preview_cloud) as http:
        ticket = _issue(http, ident)
        path, params = _parse_url(ticket["url"])
        bad_sig = params["sig"][:-1] + ("0" if params["sig"][-1] != "0" else "1")
        cases = [
            (path, {**params, "sig": bad_sig}),
            (path, {**params, "sig": "not-hex"}),
            (path, {**params, "sig": params["sig"].upper()}),
            (path, {**params, "exp": str(int(params["exp"]) + 1)}),
            (path, {**params, "exp": "not-a-number"}),
            (path, {**params, "exp": "-1"}),
            (path, {**params, "v": "av_000000000000000000000000"}),
            (path, {"v": params["v"], "exp": params["exp"]}),
            (path, {"v": params["v"], "sig": params["sig"]}),
            (path, {"exp": params["exp"], "sig": params["sig"]}),
            (f"/public/assets/{other}/preview", params),
        ]
        for req_path, req_params in cases:
            resp = http.get(req_path, params=req_params)
            assert resp.status_code == 403, (req_path, req_params, resp.status_code, resp.text)
            assert resp.json()["code"] == "PREVIEW_LINK_INVALID"
            assert marker not in resp.content and other_marker not in resp.content


def test_expired_link_refused_and_new_link_works(preview_cloud, monkeypatch):
    now = [int(time.time())]
    monkeypatch.setattr(cloud_assets.time, "time", lambda: float(now[0]))
    ident = "model.tier_credits"
    marker = preview_cloud.markers[ident]
    with _http(preview_cloud) as http:
        ticket = _issue(http, ident)
        assert http.get(ticket["url"]).status_code == 200

        # Move cloud clock past exp.
        now[0] = ticket["expiresAt"] + 1
        expired = http.get(ticket["url"])
        assert expired.status_code == 410
        assert expired.json()["code"] == "PREVIEW_LINK_EXPIRED"
        assert marker not in expired.content

        # A freshly issued link works immediately.
        fresh = _issue(http, ident)
        assert fresh["expiresAt"] > ticket["expiresAt"]
        ok = http.get(fresh["url"])
        assert ok.status_code == 200 and ok.content == preview_cloud.payloads[ident]


def test_ttl_env_override_and_clamps(preview_cloud, monkeypatch):
    now = [1_800_000_000]
    monkeypatch.setattr(cloud_assets.time, "time", lambda: float(now[0]))
    ident = "model.tier_free"
    with _http(preview_cloud) as http:
        monkeypatch.delenv("ASSET_STUDIO_PREVIEW_LINK_TTL", raising=False)
        assert _issue(http, ident)["expiresAt"] - now[0] == cloud_assets.DEFAULT_PREVIEW_LINK_TTL == 300

        monkeypatch.setenv("ASSET_STUDIO_PREVIEW_LINK_TTL", "120")
        assert _issue(http, ident)["expiresAt"] - now[0] == 120

        monkeypatch.setenv("ASSET_STUDIO_PREVIEW_LINK_TTL", "5")
        assert _issue(http, ident)["expiresAt"] - now[0] == 30

        monkeypatch.setenv("ASSET_STUDIO_PREVIEW_LINK_TTL", "99999")
        assert _issue(http, ident)["expiresAt"] - now[0] == 3600

        monkeypatch.setenv("ASSET_STUDIO_PREVIEW_LINK_TTL", "not-an-int")
        assert _issue(http, ident)["expiresAt"] - now[0] == 300


def test_draft_delisted_and_withdrawn_assets_refused(preview_cloud):
    draft_marker = "MARKER_DRAFT_ONLY_9301"
    _upload_model(preview_cloud, "draft_only", _marked_glb(draft_marker), tier="credits", price=10, publish=False)

    lifecycle_marker = "MARKER_LIFECYCLE_9302"
    lifecycle_payload = _marked_glb(lifecycle_marker)
    _upload_model(preview_cloud, "lifecycle_prop", lifecycle_payload, tier="credits", price=10, publish=True)
    ident = "model.lifecycle_prop"

    with _http(preview_cloud) as http:
        # Draft: no link issued.
        r_draft = http.post("/public/assets/model.draft_only/preview-link")
        assert r_draft.status_code == 404 and r_draft.json()["code"] == "ASSET_NOT_FOUND"

        # Published -> issue link -> works.
        link_before_delist = _issue(http, ident)
        assert http.get(link_before_delist["url"]).content == lifecycle_payload

        # Delist -> no new link, and previously issued unexpired link stops working.
        assert preview_cloud.client.post(f"/ops/assets/{ident}/delist", headers=preview_cloud.ops).status_code == 200
        r_delist_ticket = http.post(f"/public/assets/{ident}/preview-link")
        assert r_delist_ticket.status_code == 404 and r_delist_ticket.json()["code"] == "ASSET_NOT_FOUND"
        r_delist_get = http.get(link_before_delist["url"])
        assert r_delist_get.status_code == 404 and r_delist_get.json()["code"] == "ASSET_NOT_FOUND"
        assert lifecycle_marker.encode("utf-8") not in r_delist_get.content

        # Re-publish -> issue link -> withdraw -> no new link and old link stops working.
        assert preview_cloud.client.post(f"/ops/assets/{ident}/publish", headers=preview_cloud.ops).status_code == 200
        link_before_withdraw = _issue(http, ident)
        assert http.get(link_before_withdraw["url"]).content == lifecycle_payload

        prev = preview_cloud.client.get(f"/ops/assets/{ident}/withdraw-preview", headers=preview_cloud.ops).json()
        wd = preview_cloud.client.post(
            f"/ops/assets/{ident}/withdraw",
            headers=preview_cloud.ops,
            json={"expected": {"accounts": prev["accounts"], "credits": prev["credits"]}},
        )
        assert wd.status_code == 200, wd.text

        r_wd_ticket = http.post(f"/public/assets/{ident}/preview-link")
        assert r_wd_ticket.status_code == 404 and r_wd_ticket.json()["code"] == "ASSET_NOT_FOUND"
        r_wd_get = http.get(link_before_withdraw["url"])
        assert r_wd_get.status_code == 404 and r_wd_get.json()["code"] == "ASSET_NOT_FOUND"
        assert lifecycle_marker.encode("utf-8") not in r_wd_get.content


def test_new_published_version_invalidates_old_version_link(preview_cloud):
    v1_marker = "MARKER_VERSION_ONE_9401"
    v2_marker = "MARKER_VERSION_TWO_9402"
    v1_payload = _marked_glb(v1_marker)
    v2_payload = _marked_glb(v2_marker)
    _upload_model(preview_cloud, "versioned_prop", v1_payload, tier="plan", publish=True)
    ident = "model.versioned_prop"

    with _http(preview_cloud) as http:
        link_v1 = _issue(http, ident)
        assert http.get(link_v1["url"]).content == v1_payload

        # Uploading v2 as draft does not disturb the published v1 link yet.
        _upload_model(preview_cloud, "versioned_prop", v2_payload, tier="plan", publish=False)
        assert http.get(link_v1["url"]).content == v1_payload

        # Publishing v2 invalidates the link for v1 immediately.
        assert preview_cloud.client.post(f"/ops/assets/{ident}/publish", headers=preview_cloud.ops).status_code == 200
        stale = http.get(link_v1["url"])
        assert stale.status_code == 404 and stale.json()["code"] == "ASSET_NOT_FOUND"
        assert v1_marker.encode("utf-8") not in stale.content
        assert v2_marker.encode("utf-8") not in stale.content

        # Issuing a fresh link serves v2.
        link_v2 = _issue(http, ident)
        ok_v2 = http.get(link_v2["url"])
        assert ok_v2.status_code == 200 and ok_v2.content == v2_payload


# ---------------------------------------------------------------------------
# Daemon side: preset_store.open_preview, retry-once, previewOnly & export gate
# ---------------------------------------------------------------------------
class _CountingProxyClient:
    """Wraps a real httpx.Client, counting POST/GET requests and optionally returning PREVIEW_LINK_EXPIRED."""

    def __init__(self, inner: httpx.Client, *, expire_first_n_gets: int = 0) -> None:
        self.inner = inner
        self.expire_remaining = expire_first_n_gets
        self.posts: list[str] = []
        self.gets: list[str] = []

    def post(self, url: str, **kw: Any) -> httpx.Response:
        self.posts.append(url)
        return self.inner.post(url, **kw)

    def get(self, url: str, **kw: Any) -> httpx.Response:
        self.gets.append(url)
        if self.expire_remaining > 0:
            self.expire_remaining -= 1
            return httpx.Response(
                410,
                json={"detail": "试看链接已过期", "code": "PREVIEW_LINK_EXPIRED"},
                request=httpx.Request("GET", url),
            )
        return self.inner.get(url, **kw)


def test_daemon_open_preview_signed_out_retry_once_and_export_gate(preview_cloud, tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", preview_cloud.url)
    store = Store(tmp_path / "visitor")
    preset_store.configure(store=store, root=None, client=None, cache_limit=None, pinned=True)
    try:
        # Signed out: open_preview fetches a paid preset through a signed link and writes nothing in clear or link to disk.
        assert preset_store.signed_in() is False
        paid_id = "model.tier_credits"
        paid_data = preset_store.open_preview(paid_id)
        assert paid_data == preview_cloud.payloads[paid_id]
        for path in Path(preset_store._root()).rglob("*"):
            if path.is_file():
                raw = path.read_bytes()
                assert preview_cloud.markers[paid_id] not in raw
                assert b"sig=" not in raw and b"preview-link" not in raw

        # Retry exactly once when cloud answers PREVIEW_LINK_EXPIRED once.
        with _http(preview_cloud) as real_http:
            proxy_once = _CountingProxyClient(real_http, expire_first_n_gets=1)
            preset_store.configure(client=proxy_once)
            retried = preset_store.open_preview(paid_id)
            assert retried == preview_cloud.payloads[paid_id]
            assert len(proxy_once.posts) == 2 and len(proxy_once.gets) == 2
            assert all(p == f"/public/assets/{paid_id}/preview-link" for p in proxy_once.posts)
            assert all(g.startswith(f"/public/assets/{paid_id}/preview?") for g in proxy_once.gets)

            # When cloud answers PREVIEW_LINK_EXPIRED twice, retry once then fail with CLOUD_ERROR.
            proxy_always = _CountingProxyClient(real_http, expire_first_n_gets=5)
            preset_store.configure(client=proxy_always)
            with pytest.raises(Problem) as err:
                preset_store.open_preview(paid_id)
            assert err.value.code == "CLOUD_ERROR"
            assert len(proxy_always.posts) == 2 and len(proxy_always.gets) == 2

        # Restore default client and verify VFX preview is marked previewOnly and refused by the existing export gate.
        preset_store.configure(client=None)
        preview = vfx_library.preview_design("paid_shield")
        assert preview["previewOnly"] is True
        assert "MARKER_VFX_PAID_9201" in json.dumps(preview["graph"])

        # Existing export gate refuses previewOnly items.
        preview_item = {
            "kind": preview["preset"]["kind"],
            "name": preview["preset"]["name"],
            "color": preview["preset"]["color"],
            "category": preview["preset"]["category"],
            "graph": preview["graph"],
            "previewOnly": True,
        }
        with pytest.raises(Problem) as gate_err:
            paid_export.collect_paid_presets(store, vfx_items=[preview_item])
        assert gate_err.value.code == "NOT_ENTITLED" and gate_err.value.status == 402
        with pytest.raises(Problem) as delivery_err:
            vfx_delivery.editable_graph(preview_item)
        assert delivery_err.value.status == 422

        # Local daemon HTTP preview routes keep working anonymously, and /production/vfx/source refuses previewOnly.
        token = "preview-gate-local-token-0123456789"
        local_client = TestClient(api.create_app(store, token))
        hdr = {"Authorization": f"Bearer {token}"}
        r_model_prev = local_client.get("/production/models/presets/tier_credits/preview", headers=hdr)
        assert r_model_prev.status_code == 200 and r_model_prev.content == preview_cloud.payloads[paid_id]
        r_prev = local_client.get("/production/vfx/presets/paid_shield/preview", headers=hdr)
        assert r_prev.status_code == 200 and r_prev.headers.get("cache-control") == "no-store"
        assert r_prev.json()["previewOnly"] is True
        r_src = local_client.post("/production/vfx/source", json=preview_item, headers=hdr)
        assert r_src.status_code == 402

        # Signed-in entitled user still gets the real design with previewOnly: False.
        entitled_store = Store(tmp_path / "entitled")
        preset_account(preview_cloud, entitled_store)
        preset_store.configure(store=entitled_store, root=None, client=None, pinned=True)
        real_design = vfx_library.preview_design("free_shield")
        assert real_design["previewOnly"] is False
        assert "MARKER_VFX_FREE_9202" in json.dumps(real_design["graph"])
    finally:
        preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)
