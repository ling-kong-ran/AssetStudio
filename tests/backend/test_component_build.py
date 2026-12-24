"""Integration across task registration, sheet review, modelling and delivery receipts."""

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import component_sheets
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, file_digest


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

    backend = {"source": "channel_redraw", "model": "test-image-model"}

    def redraw(_store, source, output, prompt, seed, **_options):
        generated.append((file_digest(source), prompt, seed))
        _sheet(output, 170 + (seed % 37))
        return {**backend, "warning": None}

    monkeypatch.setattr(component_sheets, "resolve_image_backend", lambda _store: backend)
    monkeypatch.setattr(component_sheets, "_redraw_via_channel", redraw)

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

    app = create_app(store, "test-token")
    with TestClient(
        app, headers={"Authorization": "Bearer test-token", "X-Studio-Client": "workspace"}
    ) as client:
        yield store, invoke, generated, client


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


def _submit_review(call, tid, draft, review, *, error=None):
    return call(
        "component_views", draft["id"], task_id=tid, components=[{"id": "a", "review": review}], error=error
    )


def _assert_closeup_gate(call, tid, package):
    model = package["componentModels"][0]
    assert file_digest(Path(model["masterPath"])) == model["masterSha256"]
    assert Path(model["inspectionPath"]).is_file() and not model["inspectionWarnings"]
    assert set(model["inspectionRenders"]) == {"iso", "top", "front", "right", "reverse", "underside"}
    for view in model["inspectionRenders"].values():
        assert set(view) == {"clay", "color"} and all(Path(path).is_file() for path in view.values())

    findings = {
        "masterSha256": model["masterSha256"],
        "details": ["俯视白模的长边突出", "正面彩色与白模轮廓吻合"],
    }
    complete = {"task_id": tid, "asset_id": package["asset"]["id"]}
    call("task_complete", **complete, error=422)
    for record, code in [
        ({"b": findings}, 422),
        ({"a": dict(findings, masterSha256=model["sheetSha256"])}, 409),
        ({"a": dict(findings, details=findings["details"][:1])}, 422),
    ]:
        call("task_complete", **complete, deliverables={"componentReviews": record}, error=code)
    for extra, field in [
        ({"accept": False}, "accept=false"),
        ({"accept": 1}, "accept"),
        ({"accepted": True}, "accepted"),
        ({"radialReviews": {"front": {"count": 12, "observation": "正面检查"}}}, "radialReviews"),
    ]:
        record = {"a": {**findings, **extra}}
        error = call("task_complete", **complete, deliverables={"componentReviews": record}, error=422)
        assert field in error["message"]
    return {"componentReviews": {"a": findings}}


def test_task_assembly_revision_delivery_and_media(pipeline, tmp_path, monkeypatch):
    store, call, generated, client = pipeline
    whole = _sheet(tmp_path / "whole.png", 50)
    part = _sheet(tmp_path / "piece.png", 170)
    tid = call("task_start", ref_image_path=whole, component_workflow=True)["taskId"]
    info = call("task_get", task_id=tid)
    assert info["componentWorkflow"] and info["inputKind"] == "sheet"
    assert "component_views" in info["componentInstructions"] and not info["passCriteria"]["heldOut"]
    assert (
        info["passCriteria"]["requiresGeneratedSheets"] and info["passCriteria"]["requiresComponentReviews"]
    )
    start = call("component_views", task_id=tid, target_length=2.0)
    assert start["stage"] == "planning"
    assert start["workflow"] == "image_model_v1" and start["imageRedrawAvailable"]
    call("component_views", task_id=tid, ref_image_path=part, target_length=2.0, error=409)
    call("component_views", start["id"], task_id=tid, components=[{"id": "a", "sheet_path": part}], error=422)
    parts = [_piece(), {"id": "b", "mirror_of": "a"}]
    draft = _wait_for_sheets(call, call("component_views", start["id"], task_id=tid, components=parts))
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
    call("component_views", start["id"], task_id=tid, components=parts, error=409)
    status_url = f"/production/agent-model/jobs/{tid}/components"
    result = client.get(status_url).json()["data"]
    assert result["id"] == draft["id"]
    a, b = result["components"]
    assert "sheetPath" not in a and b["mirrorOf"] == "a"
    assert result["pendingReview"] == ["a"] and a["details"] == parts[0]["details"]
    assert a["generation"]["sourceSha256"] == source_sha and "review" not in a
    assert client.get(b["sheetUrl"]).content == Path(sheet["sheetPath"]).read_bytes()
    assert client.get(a["sheetUrl"].replace(draft["id"], start["id"])).status_code == 404
    call("build_game_asset", component_set_id=draft["id"], error=422)
    review = _review(draft)
    _submit_review(call, tid, draft, dict(review, sheet_sha256=source_sha), error=409)
    _submit_review(call, tid, draft, dict(review, details=review["details"][:1]), error=422)
    _submit_review(call, tid, draft, dict(review, views={"iso": "局部"}), error=422)
    assert not store.list_assets()
    reviewed = _submit_review(call, tid, draft, review)
    assert reviewed["parentId"] == draft["id"] and not reviewed["pendingReview"]
    assert reviewed["components"][0]["generation"] == generation and len(generated) == 1
    assert call("component_views", draft["id"]) == draft
    assert client.get(b["sheetUrl"]).status_code == 404
    result = client.get(status_url).json()["data"]
    assert result["id"] == reviewed["id"] and not result["pendingReview"]
    assert result["components"][0]["review"]["details"] == review["details"]
    kwargs = {
        "component_set_id": reviewed["id"],
        "resolution": 32,
        "budget": 3400,
        "material_plan": {"metallic": 0.2, "roughness": 0.55},
    }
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
    receipt = Path(package["reportPath"])
    original = receipt.read_bytes()
    aid = package["asset"]["id"]
    deliverables = _assert_closeup_gate(call, tid, package)
    complete = {"task_id": tid, "asset_id": aid, "deliverables": deliverables}
    receipt.write_bytes(original.replace(reviewed["id"].encode(), start["id"].encode()))
    call("task_complete", **complete, error=409)
    inconsistent = json.loads(original)
    inconsistent["componentModels"][0]["clayRadialCounts"] = {
        "front": {"expected": 12, "count": 10, "status": "mismatch"}
    }
    receipt.write_text(json.dumps(inconsistent), encoding="utf8")
    history = store.history(aid)
    for row in history:
        if row["operation"].get("kind") == "build_game_asset":
            row["operation"]["reportSha256"] = file_digest(receipt)
    with monkeypatch.context() as patch:
        patch.setattr(store, "history", lambda _: history)
        call("task_complete", **complete, error=422)
    receipt.write_bytes(original)
    for key in ("masterPath", "sheetPath"):
        asset = Path(model[key])
        prior = asset.read_bytes()
        asset.write_bytes(b"changed")
        call("task_complete", **complete, error=409)
        asset.write_bytes(prior)
    for missing in (model["inspectionPath"], model["inspectionRenders"]["underside"]["clay"]):
        path = Path(missing)
        saved = path.read_bytes()
        path.unlink()
        call("task_complete", **complete, error=422)
        path.write_bytes(saved)
    final = call("task_complete", **complete)["job"]
    assert final["stage"] == "completed" and not final["best"]["passed"] and not final["best"]["heldOut"]
    assert final["deliverables"]["reportPath"] == str(receipt)
    assert final["deliverables"]["componentReviews"] == deliverables["componentReviews"]
    call("component_views", reviewed["id"], task_id=tid, components=parts, error=409)
    call("build_game_asset", **kwargs, component_assets={"b": aid}, error=422)
    call(
        "build_game_asset",
        **kwargs,
        component_assets={"a": {"asset_id": aid, "nodes": ["absent"]}},
        error=422,
    )
    upgraded = call("build_game_asset", **kwargs, component_assets={"a": {"asset_id": aid, "nodes": ["a"]}})
    model = upgraded["componentModels"][0]
    assert model["method"] == "component_asset" and model["fit"]["assetId"] == aid
    assert model["sheetSha256"] == draft["components"][0]["sheetSha256"]
    assert upgraded["components"][1]["mirrorX"] and len(upgraded["components"]) == 2
    call("build_game_asset", **kwargs, component_assets={"a": {"asset_id": aid, "preserve_nodes": "yes"}}, error=422)
    kept = call("build_game_asset", **kwargs, component_assets={
        "a": {"asset_id": aid, "nodes": ["a", "b"], "preserve_nodes": True}
    })
    assert len(kept["componentModels"]) == 1
    assert [n["name"] for c in kept["components"] for n in c["nodes"]] == ["a__a", "a__b", "b__a", "b__b"]
    assert all(c["pivotMode"] == "source_nodes" for c in kept["components"])


def test_uncertain_clay_counts_need_per_view_observations(pipeline, tmp_path, monkeypatch):
    _, call, _, _ = pipeline
    monkeypatch.setattr("core_daemon.component_repeat.radial_repeat", lambda *_: None)
    source = _sheet(tmp_path / "whole.png", 50)
    tid = call("task_start", ref_image_path=source, component_workflow=True)["taskId"]
    assert "radialReviews" in call("task_get", task_id=tid)["componentInstructions"]
    piece = dict(_piece(), radial_counts={"front": 12, "top": 6})
    draft = _wait_for_sheets(call, call("component_views", task_id=tid, target_length=2.0, components=[piece]))
    reviewed = _submit_review(call, tid, draft, _review(draft))
    package = call(
        "build_game_asset",
        component_set_id=reviewed["id"],
        resolution=32,
        budget=3400,
        material_plan={"metallic": 0.2, "roughness": 0.55},
    )
    model = package["componentModels"][0]
    assert {view: row["status"] for view, row in model["clayRadialCounts"].items()} == {
        "front": "uncertain", "top": "uncertain",
    }
    findings = {
        "accept": True,
        "masterSha256": model["masterSha256"],
        "details": ["俯视白模的长边突出", "正面彩色与白模轮廓吻合"],
    }
    complete = {"task_id": tid, "asset_id": package["asset"]["id"]}
    front = {"count": 12, "observation": "正面沿外圈逐一检查，四个象限各三个凸起"}
    top = {"count": 6, "observation": "俯视可见左右各三处间隔"}
    for evidence, field in [
        ({}, "radialReviews"),
        ({"front": front}, "top"),
        ({"right": front, "top": top}, "front"),
        ({"front": dict(front, count=11), "top": top}, "count"),
        ({"front": dict(front, count=12.0), "top": top}, "count"),
        ({"front": dict(front, observation=" "), "top": top}, "observation"),
        ({"front": dict(front, accept=False), "top": top}, "front"),
    ]:
        record = dict(findings, radialReviews=evidence) if evidence else findings
        result = call("task_complete", **complete, deliverables={"componentReviews": {"a": record}}, error=422)
        assert field in result["message"]

    record = dict(findings, radialReviews={"front": front, "top": top})
    final = call("task_complete", **complete, deliverables={"componentReviews": {"a": record}})["job"]
    assert final["stage"] == "completed"
    assert final["deliverables"]["componentReviews"] == {"a": record}


def test_single_concept_and_tampered_references(pipeline, tmp_path):
    store, call, generated, client = pipeline
    path = tmp_path / "concept.png"
    pixels = np.zeros((200, 200, 4), np.uint8)
    pixels[22:52, 30:72] = [120, 30, 128, 255]
    Image.fromarray(pixels).save(path)
    tid = call("task_start", ref_image_path=str(path), component_workflow=True)["taskId"]
    draft = call(
        "component_views",
        task_id=tid,
        target_length=2.0,
        components=[dict(_piece(), center_y_up=[0, 0.5, 0])],
    )
    draft = _wait_for_sheets(call, draft)
    assert draft["inputKind"] == "concept"
    assert len(generated) == 1 and generated[0][0] == file_digest(path)
    reviewed = _submit_review(call, tid, draft, _review(draft))
    foreign = call("task_start", ref_image_path=str(path))["taskId"]
    call("component_views", task_id=foreign, target_length=2.0, error=422)
    assert (
        client.get(f"/production/agent-model/jobs/{foreign}/components/{reviewed['id']}/a.png").status_code
        == 404
    )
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
        call(
            "build_game_asset",
            component_set_id=reviewed["id"],
            budget=3400,
            material_plan={"metallic": 0.2, "roughness": 0.55},
            error=409,
        )
        target[field] = prior
    manifest.write_bytes(original)
    Path(reviewed["components"][0]["sheetPath"]).write_bytes(b"changed")
    call(
        "build_game_asset",
        component_set_id=reviewed["id"],
        budget=3400,
        material_plan={"metallic": 0.2, "roughness": 0.55},
        error=409,
    )
    assert not store.list_assets()
