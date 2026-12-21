import os
from pathlib import Path

from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.editors import discover_editor, list_editors, save_editor_override
from core_daemon.store import Store


def test_editors_discovery_and_override_roundtrip(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "core")
    fake_exe = tmp_path / "CustomBlender" / ("blender.exe" if os.name == "nt" else "blender")
    fake_exe.parent.mkdir(parents=True, exist_ok=True)
    fake_exe.write_bytes(b"MZ-fake-blender")

    monkeypatch.delenv("ASSET_STUDIO_BLENDER", raising=False)
    monkeypatch.delenv("ASSET_STUDIO_GODOT", raising=False)

    # Save manual override -> takes effect immediately as source="saved"
    editors = save_editor_override(store, "blender", str(fake_exe))
    assert editors["blender"]["available"] is True
    assert editors["blender"]["source"] == "saved"
    assert Path(editors["blender"]["path"]).resolve() == fake_exe.resolve()
    assert editors["blender"]["downloadUrl"].startswith("https://www.blender.org/")
    assert editors["blender"]["required"] is True

    # Directory path also resolves to expected exe
    editors_dir = save_editor_override(store, "blender", str(fake_exe.parent))
    assert Path(editors_dir["blender"]["path"]).resolve() == fake_exe.resolve()

    # Clearing override removes savedPath cleanly
    cleared = save_editor_override(store, "blender", None)
    assert cleared["blender"]["savedPath"] is None

    # All 4 editors report download URLs and descriptions
    all_ed = list_editors(store, probe_version=False)
    for kind in ("blender", "godot", "unity", "unreal"):
        assert kind in all_ed
        assert all_ed[kind]["downloadUrl"].startswith("https://")
        assert all_ed[kind]["purpose"]


def test_editors_api_endpoints_and_validation(tmp_path: Path, monkeypatch):
    token = "test-editors-token-1234567890"
    headers = {"Authorization": f"Bearer {token}"}
    store = Store(tmp_path / "core")
    app = create_app(store, token)
    client = TestClient(app)

    fake_godot = tmp_path / "godot" / ("godot.exe" if os.name == "nt" else "godot")
    fake_godot.parent.mkdir(parents=True, exist_ok=True)
    fake_godot.write_bytes(b"MZ-fake-godot")
    monkeypatch.delenv("ASSET_STUDIO_GODOT", raising=False)

    r_status = client.get("/production/status", headers=headers)
    assert r_status.status_code == 200
    data = r_status.json()
    assert "editors" in data and "blender" in data["editors"]
    assert "faceRetopo" in data and "videoMotion" in data

    # Configure valid Godot path
    r_cfg = client.post(
        "/production/editors/config",
        json={"editor": "godot", "path": str(fake_godot)},
        headers=headers,
    )
    assert r_cfg.status_code == 200, r_cfg.text
    assert r_cfg.json()["editors"]["godot"]["available"] is True
    assert r_cfg.json()["editors"]["godot"]["source"] == "saved"

    # Reject missing executable path
    r_bad = client.post(
        "/production/editors/config",
        json={"editor": "godot", "path": str(tmp_path / "does_not_exist.exe")},
        headers=headers,
    )
    assert r_bad.status_code == 422

    # Reject unsupported editor name
    r_unknown = client.post(
        "/production/editors/config",
        json={"editor": "maya", "path": str(fake_godot)},
        headers=headers,
    )
    assert r_unknown.status_code == 422

    # Clear saved override
    r_clr = client.post(
        "/production/editors/config",
        json={"editor": "godot", "path": None},
        headers=headers,
    )
    assert r_clr.status_code == 200
    assert r_clr.json()["editors"]["godot"]["savedPath"] is None


def test_no_hardcoded_personal_blender_path_in_core_daemon():
    root = Path(__file__).resolve().parents[2] / "core_daemon"
    for py_file in root.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "blander" not in text.lower(), f"Found personal hardcoded path in {py_file.name}"
