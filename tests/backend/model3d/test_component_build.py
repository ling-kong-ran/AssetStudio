"""Integration across sheet review, modelling and what a delivery says about it."""

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import component_sheets
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, file_digest
from image_channel import MINE, artist, drawn


BUILD = {"resolution": 32, "budget": 3400, "material_plan": {"metallic": 0.2, "roughness": 0.55}}


def _sheet(path, intensity):
    pixels = np.zeros((256, 256, 4), np.uint8)
    for x, y, w, h in [(64, 64, 90, 70), (192, 64, 96, 64), (64, 192, 64, 32), (192, 192, 96, 32)]:
        pixels[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2] = [intensity, 85, 190, 255]
    Image.fromarray(pixels).save(path)
    return str(path)


def _piece():
    return {
        "id": "a",
        "description": "独立的紫色矩形基座，去掉相邻零件",
        "details": ["俯视长方形轮廓", "正面宽度为高度两倍"],
        "seed": 37,
        "size_y_up": [1, 1, 2],
        "center_y_up": [0.5, 0.5, 0],
        "method": "visual_hull",
    }


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    store = Store(tmp_path / "assets")
    mcp = create_compact_mcp(store)
    generated = []

    def redraw(_store, source, output, prompt, *, task, usage, **_options):
        seed = int(task.rsplit(":", 1)[1])
        generated.append((file_digest(source), prompt, seed))
        _sheet(output, 170 + (seed % 37))
        return drawn(output, model="test-image-model")

    artist(monkeypatch, None, {**MINE, "model": "test-image-model"})
    monkeypatch.setattr(component_sheets, "_redraw", redraw)

    def invoke(action, job_id=None, *, error=None, **params):
        payload = {"action": action, "params": params}
        if job_id is not None:
            payload["job_id"] = job_id
        response = asyncio.run(mcp.call_tool("model_3d", payload))
        data = json.loads((response[0] if isinstance(response, tuple) else response)[0].text)
        if error is not None:
            assert not data["ok"] and data["error"]["code"] == f"HTTP_{error}", data.get("error")
            return data["error"]
        assert data["ok"], data.get("error")
        return data["data"]

    return store, invoke, generated


def _wait_for_sheets(call, draft):
    deadline = time.monotonic() + 10
    while draft["stage"] == "generating" and time.monotonic() < deadline:
        time.sleep(0.02)
        draft = call("component_views", draft["id"])
    assert draft["stage"] == "review" and not draft["errors"], (draft["stage"], draft["errors"])
    return draft


def _review(draft):
    return {
        "sheet_sha256": draft["components"][0]["sheetSha256"],
        "views": {
            "iso": "紫色实体独立可见",
            "top": "俯视投影左右较长",
            "front": "正面呈扁平矩形",
            "right": "右视深度比正视宽度大",
        },
        "details": ["俯视长边约为短边的 1.5 倍", "正面宽高比约为 2"],
    }


def _submit_review(call, draft, review, *, error=None):
    return call("component_views", draft["id"], components=[{"id": "a", "review": review}], error=error)


def _assert_closeups(package):
    model = package["componentModels"][0]
    assert file_digest(Path(model["masterPath"])) == model["masterSha256"]
    assert Path(model["inspectionPath"]).is_file() and not model["inspectionWarnings"]
    assert set(model["inspectionRenders"]) == {"iso", "top", "front", "right", "reverse", "underside"}
    for view in model["inspectionRenders"].values():
        assert set(view) == {"clay", "color"} and all(Path(path).is_file() for path in view.values())


def test_assembly_revision_and_delivery(pipeline, tmp_path):
    store, call, generated = pipeline
    whole = _sheet(tmp_path / "whole.png", 50)
    part = _sheet(tmp_path / "piece.png", 170)
    start = call("component_views", ref_image_path=whole, target_length=2.0)
    assert start["stage"] == "planning"
    assert start["workflow"] == "image_model_v1" and start["imageRedrawAvailable"]
    call("component_views", start["id"], components=[{"id": "a", "sheet_path": part}], error=422)
    parts = [_piece(), {"id": "b", "mirror_of": "a"}]
    draft = _wait_for_sheets(call, call("component_views", start["id"], components=parts))
    assert draft["pendingReview"] == ["a"]
    assert len(generated) == 1
    source_sha, prompt, seed = generated[0]
    assert source_sha == start["sourceSha256"] == draft["sourceSha256"] == file_digest(Path(whole))
    assert seed == parts[0]["seed"] and parts[0]["description"] in prompt
    assert all(detail in prompt for detail in parts[0]["details"])
    sheet = draft["components"][0]
    generation = sheet["generation"]
    assert generation["sourceSha256"] == source_sha
    assert generation["sheetSha256"] == sheet["sheetSha256"] == file_digest(Path(sheet["sheetPath"]))
    assert generation["model"] == draft["imageModel"] == "test-image-model"
    assert generation["seed"] == seed and generation["description"] == parts[0]["description"]
    assert all(v["source"] == "channel_redraw" for v in sheet["views"].values())
    call("build_game_asset", component_set_id=draft["id"], error=422)
    review = _review(draft)
    _submit_review(call, draft, dict(review, sheet_sha256=source_sha), error=409)
    _submit_review(call, draft, dict(review, details=review["details"][:1]), error=422)
    _submit_review(call, draft, dict(review, views={"iso": "局部"}), error=422)
    assert not store.list_assets()
    reviewed = _submit_review(call, draft, review)
    assert reviewed["parentId"] == draft["id"] and not reviewed["pendingReview"]
    assert reviewed["components"][0]["generation"] == generation and len(generated) == 1
    assert call("component_views", draft["id"]) == draft
    assert reviewed["components"][0]["review"]["details"] == review["details"]
    kwargs = {**BUILD, "component_set_id": reviewed["id"]}
    package = call("build_game_asset", **kwargs)
    assert len(package["components"]) == 2 and len(package["componentModels"]) == 1
    assert len(store.list_assets()) == 1
    assert Path(package["engineBundlePath"]).is_file()
    assert set(package["assemblyRenders"]) == {"threeQuarter", "reverse", "underside"}
    assert all(isinstance(lod["depthConflicts"], dict) for lod in package["lods"])
    assert all(Path(view["clay"]).is_file() for view in package["assemblyRenders"].values())
    assert len(package["contactChecks"]["groups"]) == 1
    assert min(package["lods"][0]["silhouetteVsLod0"].values()) == 100
    assert "threeQuarter" in package["lods"][2]["silhouetteVsLod0"]
    assert Path(package["bundlePath"]).is_file()
    model = package["componentModels"][0]
    assert model["details"] == parts[0]["details"]
    assert model["generation"] == generation and model["sheetReview"] == review
    _assert_closeups(package)
    aid = package["asset"]["id"]
    # A finished asset can stand in for a reviewed component, and its mirrored copy follows.
    for binding in (
        {"b": aid},
        {"a": {"asset_id": aid, "nodes": ["absent"]}},
        {"a": {"asset_id": aid, "preserve_nodes": "yes"}},
    ):
        call("build_game_asset", **kwargs, component_assets=binding, error=422)
    upgraded = call("build_game_asset", **kwargs, component_assets={
        "a": {"asset_id": aid, "nodes": ["a", "b"], "preserve_nodes": True}
    })
    (model,) = upgraded["componentModels"]
    assert model["method"] == "component_asset" and model["fit"]["assetId"] == aid
    assert model["sheetSha256"] == draft["components"][0]["sheetSha256"]
    assert [c["mirrorX"] for c in upgraded["components"]] == [False, True]
    assert [n["name"] for c in upgraded["components"] for n in c["nodes"]] == ["a__a", "a__b", "b__a", "b__b"]
    assert all(c["pivotMode"] == "source_nodes" for c in upgraded["components"])


def test_clay_counts_that_cannot_be_made_out_are_reported_as_uncertain(pipeline, tmp_path, monkeypatch):
    _, call, _ = pipeline
    monkeypatch.setattr("core_daemon.component_repeat.radial_repeat", lambda *_: None)
    source = _sheet(tmp_path / "whole.png", 50)
    piece = dict(_piece(), radial_counts={"front": 12, "top": 6})
    draft = _wait_for_sheets(call, call("component_views", ref_image_path=source, target_length=2.0, components=[piece]))
    reviewed = _submit_review(call, draft, _review(draft))
    package = call("build_game_asset", component_set_id=reviewed["id"], **BUILD)
    model = package["componentModels"][0]
    assert {view: row["status"] for view, row in model["clayRadialCounts"].items()} == {
        "front": "uncertain", "top": "uncertain",
    }


def test_single_concept_and_tampered_references(pipeline, tmp_path):
    store, call, generated = pipeline
    path = tmp_path / "concept.png"
    pixels = np.zeros((200, 200, 4), np.uint8)
    pixels[22:52, 30:72] = [120, 30, 128, 255]
    Image.fromarray(pixels).save(path)
    draft = call(
        "component_views",
        ref_image_path=str(path),
        target_length=2.0,
        components=[dict(_piece(), center_y_up=[0, 0.5, 0])],
    )
    draft = _wait_for_sheets(call, draft)
    assert draft["inputKind"] == "concept"
    assert len(generated) == 1 and generated[0][0] == file_digest(path)
    reviewed = _submit_review(call, draft, _review(draft))
    # Simulate a previous build or external edits to the on-disk snapshot.
    # Changing only provenance must be rejected even when image bytes are intact.
    manifest = Path(reviewed["manifestPath"])
    original = manifest.read_bytes()
    data = json.loads(original)
    item = data["components"][0]
    for target, field, value in [
        (data, "workflow", "legacy"),
        (item, "source", "agent_drawing"),
        (item["generation"], "sourceSha256", "0" * 64),
        (item["views"]["right"], "source", "observed"),
    ]:
        prior = target[field]
        target[field] = value
        manifest.write_text(json.dumps(data), encoding="utf8")
        call("build_game_asset", component_set_id=reviewed["id"], **BUILD, error=409)
        target[field] = prior
    manifest.write_bytes(original)
    Path(reviewed["components"][0]["sheetPath"]).write_bytes(b"changed")
    call("build_game_asset", component_set_id=reviewed["id"], **BUILD, error=409)
    assert not store.list_assets()
