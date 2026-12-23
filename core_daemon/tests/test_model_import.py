from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.model_import import CONVERTIBLE_MODEL_EXTS, is_glb_magic
from core_daemon.store import Problem, Store


def _minimal_glb() -> bytes:
    gltf = json.dumps({"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "scene": 0}).encode("utf-8")
    pad = (4 - (len(gltf) % 4)) % 4
    gltf += b" " * pad
    total = 12 + 8 + len(gltf)
    return struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(gltf), b"JSON") + gltf


def test_is_glb_magic(tmp_path: Path):
    glb = tmp_path / "box.glb"
    glb.write_bytes(_minimal_glb())
    assert is_glb_magic(glb) is True

    obj = tmp_path / "box.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    assert is_glb_magic(obj) is False


def test_upload_glb_direct_and_unsupported_rejected(tmp_path: Path):
    store = Store(tmp_path / "data")
    client = TestClient(create_app(store, token="test-tok"))
    headers = {"Authorization": "Bearer test-tok"}

    res = client.post("/assets?name=hero.glb&source=local", content=_minimal_glb(), headers=headers)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["name"] == "hero.glb"
    assert body["source"] == "local"

    bad = client.post("/assets?name=notes.txt&source=local", content=b"not a model", headers=headers)
    assert bad.status_code == 422


def test_upload_fbx_invokes_converter_and_archives_glb(tmp_path: Path):
    store = Store(tmp_path / "data")
    client = TestClient(create_app(store, token="test-tok"))
    headers = {"Authorization": "Bearer test-tok"}

    seen: list[Path] = []

    def fake_convert(src_path: Path, out_glb: Path, *, store=None):
        seen.append(src_path)
        assert src_path.suffix.lower() == ".fbx"
        out_glb.write_bytes(_minimal_glb())
        return out_glb

    assert ".fbx" in CONVERTIBLE_MODEL_EXTS
    assert ".obj" in CONVERTIBLE_MODEL_EXTS
    assert ".usdz" in CONVERTIBLE_MODEL_EXTS
    assert ".blend" in CONVERTIBLE_MODEL_EXTS

    with patch("core_daemon.model_import.convert_model_to_glb", side_effect=fake_convert):
        res = client.post("/assets?name=mech_rig.fbx&source=local", content=b"Kaydara FBX Binary  \x00", headers=headers)
    assert res.status_code == 200, res.text
    body = res.json()
    assert len(seen) == 1
    assert body["name"] == "mech_rig.glb"
    assert body["source"] == "local"


def test_agent_attachment_staging_and_prompt_formatting(tmp_path: Path):
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    client = TestClient(create_app(store, token="test-tok"))
    headers = {"Authorization": "Bearer test-tok"}

    res = client.post(
        "/production/agent-attachments?name=concept_spec.png",
        content=b"\x89PNG\r\n\x1a\nfake",
        headers={**headers, "Content-Type": "image/png"},
    )
    assert res.status_code == 200, res.text
    att = res.json()["attachment"]
    assert att["kind"] == "image"
    assert att["name"] == "concept_spec.png"
    assert Path(att["path"]).is_file()

    # A staged file is included; one that is outside the staging folders or gone is refused by its name.
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    lines = agent_cli.format_attachments_lines(store, [att])
    assert len(lines) == 1
    assert "concept_spec.png (image):" in lines[0]
    gone = {"name": "gone.png", "path": str(Path(att["path"]).with_name("gone.png")), "kind": "image"}
    for refused in ({"name": "secret.txt", "path": str(outside), "kind": "text"}, gone):
        with pytest.raises(Problem, match=refused["name"]) as err:
            agent_cli.format_attachments_lines(store, [att, refused])
        assert err.value.status == 422 and "concept_spec.png" not in str(err.value)

    # Sandbox read_dirs and MCP file roots must both allow reading staged attachments.
    att_path = Path(att["path"]).resolve()
    assert any(att_path.is_relative_to(r) for r in agent_cli.agent_read_dirs(store))
    assert any(att_path.is_relative_to(r) for r in agent_cli.agent_file_roots(store, assets=True))


def test_single_asset_views_skip_switches_in_place_to_direct_mode(tmp_path: Path):
    from PIL import Image
    from core_daemon import single_asset

    store = Store(tmp_path / "data")
    img_path = tmp_path / "concept.png"
    Image.new("RGB", (512, 512), (40, 80, 140)).save(img_path)

    created = single_asset.create(store, {"reference": str(img_path), "quality": "balanced", "usage": "prop"}, "TestProp")
    assert created["turnaround"]["status"] == "needed"

    skipped = single_asset.run(store, "asset_views", created["id"], {"skip": True})
    assert skipped["id"] == created["id"]
    assert skipped["turnaround"]["status"] == "off"
    assert skipped["suggestedStep"] == "asset_preview"
