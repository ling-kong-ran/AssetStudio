"""What an export says about its use: anybody's own work for any purpose and for good, paid cloud content while subscribed."""
import pytest

from core_daemon import commercial

from core_daemon.presets import licence_mark, paid_export
from core_daemon.store import Store
from glb_fixture import sample_glb


def test_own_work_may_be_used_commercially_without_a_subscription(tmp_path, monkeypatch):
    def asked(*a, **k):
        raise AssertionError("an export of the user's own work does not depend on a plan")

    monkeypatch.setattr(commercial, "licence_state", asked)
    store = Store(tmp_path / "data")
    source = tmp_path / "own.glb"
    source.write_bytes(sample_glb())
    asset = store.import_path(source)
    grant = paid_export.authorize_export(store, target="glb", asset_ids=[asset["id"]])
    assert grant.manifest_fields() == {"licence": "commercial", "licenceUntil": "perpetual"}
    # A date from an earlier export gives way.
    dated = licence_mark.stamp_glb_bytes(source.read_bytes(), "commercial", "2026-01-31")
    stamped = grant.stamp_glb_bytes(dated, asset_id=asset["id"])
    assert licence_mark.read_glb_licence(stamped) == "commercial"
    assert licence_mark.read_glb_licence_until(stamped) == "perpetual"


def test_paid_cloud_content_keeps_the_end_of_the_subscription(tmp_path, monkeypatch):
    monkeypatch.setattr(paid_export, "collect_paid_presets", lambda *a, **k: [{"assetId": "paid-1", "versionId": "v1"}])
    monkeypatch.setattr(paid_export.preset_store, "require_live_grant", lambda *a, **k: {"versionId": "v1"})
    monkeypatch.setattr(paid_export, "_authorize_export_cloud", lambda *a, **k: {"planExpiresAt": 1893456000, "accountCode": "A-1"})
    grant = paid_export.authorize_export(Store(tmp_path / "data"), target="glb", preset_ids=["paid-1"])
    assert grant.manifest_fields() == {"licence": "commercial", "licenceUntil": "2030-01-01", "accountCode": "A-1"}
    assert "2030-01-01" in grant.report_line()


def test_a_mark_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="Allowed: commercial"):
        licence_mark.manifest_fields("free")
