"""Where the engines and Blender are: found by the app, or set by the user in the settings window."""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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
