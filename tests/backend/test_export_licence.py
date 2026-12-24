"""What an export says about its use: for good and commercially, whoever made what is in it. An export with paid content also
carries the code of the account, and that is what tells it apart from own work."""
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core_daemon import cloud_client, commercial
from core_daemon.api import create_app
from core_daemon.i18n import use_locale
from core_daemon.presets import licence_mark, paid_export, store as preset_store
from core_daemon.store import Problem, Store
from glb_fixture import sample_glb

OWN = {"licence": "commercial", "licenceUntil": "perpetual"}


def stamped_before(glb: bytes, **marks) -> bytes:
    """A GLB with marks an earlier version of the app wrote."""
    size, = struct.unpack("<I", glb[12:16])
    doc = json.loads(glb[20:20 + size])
    doc["asset"]["extras"] = {"assetstudio": {"generator": "kept", **marks}}
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(head) + len(glb) - 20 - size, len(head), b"JSON") + head + glb[20 + size:]


def paid_answer(monkeypatch, **answer) -> None:
    monkeypatch.setattr(paid_export, "collect_paid_presets", lambda *a, **k: [{"assetId": "paid-1", "versionId": "v1"}])
    monkeypatch.setattr(paid_export.preset_store, "require_live_grant", lambda *a, **k: {"versionId": "v1"})
    monkeypatch.setattr(paid_export, "_authorize_export_cloud", lambda *a, **k: answer)


def test_own_work_may_be_used_commercially_without_a_subscription(tmp_path, monkeypatch):
    def asked(*a, **k):
        raise AssertionError("an export of the user's own work does not depend on a plan")

    monkeypatch.setattr(commercial, "licence_state", asked)
    store = Store(tmp_path / "data")
    source = tmp_path / "own.glb"
    source.write_bytes(sample_glb())
    asset = store.import_path(source)
    grant = paid_export.authorize_export(store, target="glb", asset_ids=[asset["id"]])
    assert grant.manifest_fields() == OWN
    # The date and the code of an earlier export give way, what else stands there stays.
    stamped = grant.stamp_glb_bytes(stamped_before(source.read_bytes(), licence="commercial", licenceUntil="2026-01-31", accountCode="A-1"),
                                    asset_id=asset["id"])
    assert licence_mark.read_glb_licence(stamped) == "commercial"
    assert licence_mark.read_glb_licence_until(stamped) == "perpetual"
    assert licence_mark.read_glb_account_code(stamped) is None
    assert b'"generator":"kept"' in stamped


def test_paid_content_is_exported_for_good_and_carries_the_account_code(tmp_path, monkeypatch):
    paid_answer(monkeypatch, accountCode="A-1")
    grant = paid_export.authorize_export(Store(tmp_path / "data"), target="glb", preset_ids=["paid-1"])
    assert grant.contains_paid and grant.manifest_fields() == {**OWN, "accountCode": "A-1"}
    dated = stamped_before(sample_glb(), licence="commercial", licenceUntil="2026-01-31", accountCode="A-0")
    gltf = tmp_path / "scene.gltf"
    gltf.write_text('{"asset": {"version": "2.0"}}', encoding="utf-8")
    grant.stamp_gltf_file(gltf)
    for mark in (licence_mark._read_glb_assetstudio(grant.stamp_glb_bytes(dated)),
                 json.loads(gltf.read_text(encoding="utf-8"))["asset"]["extras"]["assetstudio"]):
        assert licence_mark.marked(mark) == {**OWN, "accountCode": "A-1"}
    with use_locale("en"):
        assert grant.report_line() == "Licence: may be used in commercial projects, for good"


@pytest.mark.parametrize("answer", [{}, {"accountCode": None}, {"accountCode": ""}, {"accountCode": "  "}, {"accountCode": 7}])
def test_paid_content_without_an_account_code_is_not_exported(tmp_path, monkeypatch, answer):
    """It would be the mark of own work."""
    paid_answer(monkeypatch, **answer)
    with pytest.raises(Problem) as refused:
        paid_export.authorize_export(Store(tmp_path / "data"), target="glb", preset_ids=["paid-1"])
    assert (refused.value.status, refused.value.code) == (502, "CLOUD_ERROR")


def test_a_mark_that_says_nothing_true_cannot_be_written():
    for contains_paid, code in ((True, None), (True, ""), (False, "A-1")):
        with pytest.raises(ValueError, match="account code"):
            paid_export.ExportAuthorization(contains_paid=contains_paid, paid_presets=(), account_code=code)
    with pytest.raises(ValueError, match="empty"):
        licence_mark.manifest_fields(account_code=" ")
    # Bytes that cannot carry the code are not handed out as own work.
    assert licence_mark.stamp_glb_bytes(b"BVH") == b"BVH"
    with pytest.raises(ValueError, match="glTF 2.0"):
        licence_mark.stamp_glb_bytes(b"BVH", account_code="A-1")


def test_a_damaged_model_file_gets_no_mark(tmp_path):
    data = struct.pack("<4sIII4s", b"glTF", 2, 28, 8, b"JSON") + b"{broken "
    with pytest.raises(ValueError):
        licence_mark.stamp_glb_bytes(data)
    (tmp_path / "bad.glb").write_bytes(data)
    with pytest.raises(ValueError):
        licence_mark.stamp_glb_file(tmp_path / "bad.glb")
    with pytest.raises(OSError):
        licence_mark.read_glb_licence(tmp_path / "missing.glb")


def test_the_licence_terms_are_shown_and_a_missing_file_is_an_error(tmp_path, monkeypatch):
    client = TestClient(create_app(Store(tmp_path), "t" * 32), headers={"Authorization": "Bearer " + "t" * 32})
    shown = client.get("/public/licence-terms")
    assert shown.status_code == 200 and "AssetStudio" in shown.text
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    missing = client.get("/public/licence-terms")
    assert missing.status_code == 500 and "LICENCE_TERMS.md" in missing.text


# --- The account ---------------------------------------------------------------------------------


def test_the_client_shows_plans_when_the_cloud_says_so(tmp_path, monkeypatch):
    """Whether plans and credits are shown is the operator's switch, whatever plans are listed."""
    store = Store(tmp_path / "data")
    assert commercial.get_commercial_status(store)["subscriptionOpen"] is False  # nothing heard from the cloud yet
    assert commercial.paid_offered(store) is False
    for sent, shown in (({}, False), ({"subscriptionOpen": True}, True), ({"subscriptionOpen": False}, False)):
        monkeypatch.setattr(cloud_client, "call", lambda *a, **k: {"plans": [{"id": "commercial", "commercial": True}], **sent})
        assert cloud_client._plans_from_cloud(store) is None
        assert commercial.get_commercial_status(store)["subscriptionOpen"] is shown, sent
        assert commercial.paid_offered(store) is shown, sent
    # Closed again, an account that has a subscription keeps what it opens.
    view = commercial.entitlement_view(store)
    monkeypatch.setattr(commercial, "entitlement_view", lambda _store: {**view, "commercial": True})
    assert commercial.paid_offered(store) is True


def test_without_an_answer_of_the_cloud_there_are_no_plans_no_packs_and_no_figures(tmp_path, monkeypatch):
    """A price or an allowance the app brings along would be shown as an offer the moment subscriptions open."""
    store = Store(tmp_path / "data")
    for shown in (commercial.get_commercial_status(store), commercial.get_catalog_metrics(store)):
        assert shown["plans"] == [] and shown["creditPacks"] == [] and shown["subscriptionOpen"] is False
    assert commercial.get_commercial_status(store)["entitlements"]["creditDiscount"] == 1.0
    assert commercial.compute_entitlements("commercial")["creditDiscount"] == 1.0

    plan, pack = {"id": "p", "commercial": True, "priceUsd": 3}, {"id": "k", "credits": 5}
    for plans, packs in (([plan], [pack]), ([plan], []), ([], [])):  # the last answer counts, also when it takes things away
        monkeypatch.setattr(cloud_client, "call", lambda *a, sent=(plans, packs), **k: {"plans": sent[0], "creditPacks": sent[1]})
        assert cloud_client._plans_from_cloud(store) is None
        for shown in (commercial.get_commercial_status(store), commercial.get_catalog_metrics(store)):
            assert (shown["plans"], shown["creditPacks"]) == (plans, packs)


def test_the_export_quota_says_when_it_is_old_or_unknown(tmp_path, monkeypatch):
    store = Store(tmp_path / "data")

    def cloud(status: int = 200, error: Exception | None = None) -> None:
        def get(*_a, **_k):
            if error:
                raise error
            return SimpleNamespace(status_code=status, json=lambda: {})

        monkeypatch.setattr(preset_store, "_client", lambda: SimpleNamespace(get=get))

    monkeypatch.setattr(preset_store, "_token", lambda: "tok")
    monkeypatch.setattr(preset_store, "_headers", lambda _t: {})
    monkeypatch.setattr(preset_store, "_offline_error", lambda: (OSError,))
    monkeypatch.setattr(preset_store, "mark_offline", lambda: None)
    cloud(status=502)
    with pytest.raises(Problem) as err:
        paid_export.quota_status(store)
    assert err.value.code == "CLOUD_ERROR"
    cloud(error=OSError("net down"))
    with pytest.raises(Problem) as err:
        paid_export.quota_status(store)
    assert err.value.status == 503
    commercial.cache_cloud_answer(store, {"paidExportQuota": {"remaining": 3}})
    quota = paid_export.quota_status(store)
    assert (quota["remaining"], quota["stale"]) == (3, True) and "net down" in quota["offlineError"]


def test_a_cloud_that_cannot_be_reached_is_neither_a_free_preset_nor_a_finished_sign_out(tmp_path, monkeypatch):
    def unreachable(*_a, **_k):
        raise Problem(503, "cloud offline", code="CLOUD_UNREACHABLE")

    monkeypatch.setattr(preset_store, "_catalog_tiers", lambda: {})
    monkeypatch.setattr(preset_store, "remembered", lambda _family: [])
    monkeypatch.setattr(preset_store, "get", unreachable)
    with pytest.raises(Problem) as err:
        preset_store.is_paid_preset("vfx.paid_spark")
    assert err.value.code == "CLOUD_UNREACHABLE"

    monkeypatch.setattr(cloud_client, "session_token", lambda _s=None: "at")
    monkeypatch.setattr(cloud_client, "_forget_session", lambda _s=None: None)
    monkeypatch.setattr(cloud_client, "call", unreachable)
    out = cloud_client.logout(Store(tmp_path / "data"))
    assert out["remoteLogoutFailed"] is True and out["warnings"]
