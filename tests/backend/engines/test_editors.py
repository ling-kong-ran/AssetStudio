"""Where the engines and Blender are: found by the app, or set by the user in the settings window."""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import editors
from core_daemon.api import create_app
from core_daemon.store import Store

TOKEN = "test-editors-token-1234567890"


@pytest.mark.parametrize("kind", ["blender", "godot"])
def test_a_program_the_user_picks_is_used_until_the_choice_is_cleared(tmp_path: Path, monkeypatch, kind: str):
    monkeypatch.delenv(f"ASSET_STUDIO_{kind.upper()}", raising=False)
    program = tmp_path / "Custom" / (f"{kind}.exe" if os.name == "nt" else kind)
    program.parent.mkdir()
    program.write_bytes(b"MZ-fake")
    client = TestClient(create_app(Store(tmp_path / "core"), TOKEN), headers={"Authorization": f"Bearer {TOKEN}"})

    def choose(path: Path | None, editor: str = kind):
        return client.post("/production/editors/config", json={"editor": editor, "path": str(path) if path else None})

    for picked in (program, program.parent):  # the folder it is in will do
        row = choose(picked).json()["editors"][kind]
        assert row["available"] is True and row["source"] == "saved" and Path(row["path"]).resolve() == program.resolve()
    assert choose(tmp_path / "does_not_exist.exe").status_code == 422
    assert choose(program, editor="maya").status_code == 422
    assert choose(None).json()["editors"][kind]["savedPath"] is None

    status = client.get("/production/status").json()
    assert "faceRetopo" in status and "videoMotion" in status
    assert set(status["editors"]) >= {"blender", "godot", "unity", "unreal"}
    for name, row in status["editors"].items():
        assert row["downloadUrl"].startswith("https://") and row["purpose"], name
    blender = status["editors"]["blender"]
    assert blender["required"] is True and blender["downloadUrl"].startswith("https://www.blender.org/")


@pytest.mark.skipif(os.name == "nt", reason="lays the drives of Windows out as folders")
def test_a_locked_drive_does_not_hide_a_program_on_another_one(tmp_path: Path, monkeypatch):
    class Windows:
        name = "nt"

        def __getattr__(self, name):
            return getattr(os, name)

    program = tmp_path / "D:" / "Program Files" / "Blender Foundation" / "Blender 5.2" / "blender.exe"
    program.parent.mkdir(parents=True)
    program.write_bytes(b"")
    (tmp_path / "C:").mkdir()
    ask = os.stat

    def locked(path, *args, **options):
        if str(path).startswith("C:"):
            raise PermissionError(13, "Access is denied", str(path))
        return ask(path, *args, **options)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(os, "stat", locked)
    monkeypatch.setattr(editors, "os", Windows())
    assert editors._discover_disk_scan("blender") == program
