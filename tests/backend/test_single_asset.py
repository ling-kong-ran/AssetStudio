import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from image_channel import channel, flow, flow_model, turned_down
from PIL import Image, ImageDraw
from playwright.sync_api import Error as BrowserError
from test_engine_lods import _box

from core_daemon import agent_cli, single_asset
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store, file_digest
from scripts.blind_asset_benchmark import evaluate, prepare


@pytest.fixture
def studio(tmp_path, monkeypatch):
    # A machine with no dialogue model and no agent command line, whatever the developer has installed.
    monkeypatch.setattr(agent_cli, "_which_cli", lambda name: None)
    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).rectangle((12, 48, 116, 80), fill="#4f80a3")
    src = tmp_path / "input.png"
    image.save(src)
    store = Store(tmp_path / "data")
    return store, {"reference": str(src)}


def _sheet(path):
    """Front, side, back and top of a 0.6 x 0.3 x 1.0 box, one unit is 300 px."""
    image = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(image)
    for (column, row), (w, h) in {(0, 0): (180, 300), (1, 0): (90, 300), (0, 1): (180, 300), (1, 1): (180, 90)}.items():
        x, y = column * 512 + (512 - w) // 2, row * 512 + (512 - h) // 2
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill="#4f80a3")
    image.save(path)
    return str(path)


def _passes(monkeypatch):
    from core_daemon import model_critic

    monkeypatch.setattr(model_critic, "review", lambda *a: {
        "available": True, "shape": 8, "surface": 8, "clean": 8, "defects": [], "pass": True, "bar": 6, "seconds": 0})


def test_mcp_create_status_and_input_lock(studio):
    store, config = studio
    mcp = create_compact_mcp(store)

    def call(**args):
        res = asyncio.run(mcp.call_tool("model_3d", args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    created = call(action="create_asset", params=config)
    assert created["ok"] and "asset_views" in created["nextHint"]
    job = created["data"]
    assert job["turnaround"]["status"] == "needed" and "orthographic" in job["turnaround"]["prompt"]
    assert job["suggestedStep"] == "asset_views"
    assert job["timeBudget"] == 600 and job["usage"]["imageCalls"] == 0
    assert job["purpose"] == ""
    assert call(action="asset_status", job_id=job["id"])["data"]["stage"] == "planning"
    # Without drawings nothing can be measured, so a preview has to wait for them.
    blocked = call(action="asset_preview", job_id=job["id"], params={"script": "import bpy", "inventory": {"A": "box"}})
    assert not blocked["ok"] and "asset_views" in blocked["error"]["message"]
    # There is no way around them, neither at the start nor later.
    direct = call(action="create_asset", params=dict(config, views="off"))
    assert not direct["ok"] and "views" in direct["error"]["message"]
    skipped = call(action="asset_views", job_id=job["id"], params={"skip": True})
    assert not skipped["ok"] and "skip" in skipped["error"]["message"]
    Path(job["conceptPath"]).write_bytes(b"changed")
    with pytest.raises(Problem, match="input changed"):
        single_asset.run(store, "asset_preview", job["id"], {})


def test_views_hint_names_what_the_product_changed(studio, tmp_path):
    from test_turnaround import _TONGUE, _drawn

    store, config = studio
    mcp = create_compact_mcp(store)

    def call(**args):
        res = asyncio.run(mcp.call_tool("model_3d", args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    job = call(action="create_asset", params=config)["data"]
    # The side view faces the wrong way and the back view shows another outline.
    cells = {**_TONGUE, "side": [(-u1, v0, -u0, v1) for u0, v0, u1, v1 in _TONGUE["side"]],
             "back": [(-.3, -.3, .3, -.1), (-.3, .2, .3, .3)]}
    done = call(action="asset_views", job_id=job["id"], params={"sheet_path": str(_drawn(tmp_path / "sheet.png", cells))})
    assert done["ok"] and done["data"]["turnaround"]["consistency"]["trusted"] == ["front", "side", "top"]
    hint = done["nextHint"]
    assert "was mirrored" in hint and "swap_front_rear" in hint and "Not modelling targets" in hint and "back" in hint
    assert "staleRevisions" not in hint and done["data"]["staleRevisions"] == []
    # The agent looked at the concept and found the front at the other end.
    swapped = call(action="asset_views", job_id=job["id"], params={"swap_front_rear": True})
    assert swapped["data"]["turnaround"]["consistency"]["repairs"] == ["side_mirrored", "front_rear_swapped"]


@pytest.mark.parametrize(
    "bad",
    [
        {"quality": "oops"},
        {"time_budget_seconds": True},
        {"triangle_budget": -1},
        {"articulated": "yes"},
        {"ref_4view_path": "extra"},
        {"views": "maybe"},
        {"prior": "trellis"},
    ],
)
def test_validation(studio, bad):
    store, config = studio
    with pytest.raises(Problem):
        single_asset.create(store, {**config, **bad})


def test_turnaround_is_inferred_and_budgeted(studio, tmp_path):
    store, config = studio
    job = single_asset.create(store, dict(config, quality="quick"))

    def views(**params):
        return single_asset.run(store, "asset_views", job["id"], params)

    with pytest.raises(Problem, match="exactly one"):
        views()
    with pytest.raises(Problem, match="exactly one"):
        views(generate=True, sheet_path=_sheet(tmp_path / "sheet.png"))
    ready = views(sheet_path=_sheet(tmp_path / "sheet.png"), size=2.0)
    sheet = ready["turnaround"]
    assert sheet["status"] == "ready" and sheet["source"] == "provided"
    assert sheet["dimensions"]["height"] == pytest.approx(2.0, abs=0.03)
    assert sheet["consistency"]["consistent"] and "not observations" in sheet["provenance"]
    assert Path(sheet["rulersPath"]).is_file() and ready["suggestedStep"] == "asset_preview"


def test_nothing_stands_in_for_a_view_that_was_not_drawn(studio, tmp_path):
    store, config = studio
    key = single_asset.create(store, config)["id"]
    drawn = {}
    for view, (w, h) in {"front": (180, 300), "side": (90, 300), "back": (180, 300), "top": (180, 90)}.items():
        image = Image.new("RGB", (600, 600), "white")
        ImageDraw.Draw(image).rectangle((200, 100, 199 + w, 99 + h), fill="#4f80a3" if view != "back" else "#4f80a5")
        image.save(tmp_path / f"{view}.png")
        drawn[view] = str(tmp_path / f"{view}.png")

    def views(**images):
        return single_asset.run(store, "asset_views", key, {"images": images})

    with pytest.raises(Problem, match="missing: back, top") as lacking:
        views(front=drawn["front"], side=drawn["side"])
    assert lacking.value.status == 422
    with pytest.raises(Problem, match="images.side is the same picture as the concept picture"):
        views(**{**drawn, "side": config["reference"]})
    copy = tmp_path / "copy.png"
    Image.open(drawn["front"]).save(copy, compress_level=1)
    with pytest.raises(Problem, match="images.back is the same picture as images.front"):
        views(**{**drawn, "back": str(copy)})
    assert _turnaround(store, key)["status"] == "needed"
    ready = views(**drawn)["turnaround"]
    assert ready["status"] == "ready" and ready["consistency"]["trusted"] == ["front", "side", "back", "top"]


def test_immutable_review_and_cache(studio, monkeypatch, tmp_path):
    store, config = studio
    job = single_asset.create(store, dict(config, quality="quick"))
    single_asset.run(store, "asset_views", job["id"], {"sheet_path": _sheet(tmp_path / "sheet.png")})
    model = tmp_path / "box.glb"
    _box(model, 4)
    monkeypatch.setattr(store, "asset_path", lambda key: model)
    observed = []
    inventory = {"Panel": "broad blue face", "Second": "mirrored end"}

    def build(script, controls, _):
        observed.append(controls)
        return {"asset": {"id": "box"}}, model

    def preview(**params):
        return single_asset.run(store, "asset_preview", job["id"], params, build)

    args = {
        "script": "import bpy\r\n",
        "inventory": inventory,
        "parameters": {"size": 7, "width": 3},
    }
    row = preview(**args)["revisions"][0]
    assert not row["check"]["blockers"]
    assert Path(row["sheet"]).is_file()
    # A unit box misses the drawings, so it is not a delivery candidate and is not reviewed at all.
    assert "review" not in row["check"] and "轮廓还没有对上图纸" in single_asset.not_reviewed_reason(row["check"])
    compared = row["check"]["turnaround"]
    assert set(compared["views"]) == {"front", "side", "back", "top"}
    assert all(0 <= view["match"] <= 100 for view in compared["views"].values())
    assert "not independent" in compared["provenance"]
    # The job asks for another preview and refuses delivery.
    assert compared["ready"] is False and compared["trustedViews"] == ["front", "side", "back", "top"]
    assert "below 90" in compared["verdict"]
    assert single_asset.run(store, "asset_status", job["id"], {})["suggestedStep"] == "asset_preview"
    # A unit box does not fill the drawings: the gaps come back as boxes in metres.
    assert compared["hints"] and all(len(h["box"]) == 4 and h["view"] in compared["views"] for h in compared["hints"])
    assert observed[0]["_studio_views"].endswith("views.npz")
    assert preview(parameters={"size": 8})["usage"]["previews"] == 2
    assert {k: observed[1][k] for k in ("size", "width")} == {"size": 8, "width": 3}
    assert preview(**args)["selectedRevision"] == 1
    reply = single_asset.brief(single_asset.run(store, "asset_status", job["id"], {}))
    # The reply carries the selected revision in full and the other one as a summary.
    assert "check" in reply["revisions"][0] and set(reply["revisions"][1]) == {
        "revision", "sheet", "triangles", "blockers", "buildSeconds", "match", "reviewShape"}
    assert preview(parameters={"size": 8})["usage"]["cacheHits"] == 2 and len(observed) == 2
    with pytest.raises(Problem, match="reserved"):
        preview(parameters={"_studio_views": "elsewhere"})
    for n in range(2):
        preview(script=f"import bpy  # {n}")
    with pytest.raises(Problem, match="exhausted"):
        preview(script="import bmesh")
    with pytest.raises(Problem, match="every"):
        single_asset.run(
            store, "asset_deliver", job["id"], {"review": {"Panel": "looks OK"}}
        )
    # Out of previews with nothing ready: the agent reports back, nothing ships.
    with pytest.raises(Problem, match="not ready.*No previews remain") as refused:
        single_asset.run(store, "asset_deliver", job["id"], {"review": dict.fromkeys(inventory, "checked")})
    assert refused.value.extra["previewsLeft"] == 0 and set(refused.value.extra["belowReady"]) >= {"front", "side"}
    assert single_asset.run(store, "asset_status", job["id"], {})["suggestedStep"] == "report_to_user"
    model.write_bytes(b"replaced")
    with pytest.raises(Problem, match="digest"):
        preview(**args)


def test_authenticated_review(studio):
    store, config = studio
    job = single_asset.create(store, config)
    with TestClient(create_app(store, "test"), client=("127.0.0.1", 5000)) as client:
        assert client.get("/mcp/concepts").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        jobs = client.get("/mcp/concepts").json()["jobs"]
        assert jobs[0]["id"] == job["id"] and "conceptPath" not in jobs[0]
        endpoint = "/mcp/concepts/" + job["id"]
        assert (
            client.get(endpoint + "/concept").content
            == Path(config["reference"]).read_bytes()
        )
        assert jobs[0]["turnaround"]["status"] == "needed" and jobs[0]["revisions"] == []
        for name in ("rulers", "check", "front", "model.glb", "job.json", "model.py"):
            assert client.get(endpoint + "/" + name).status_code == 404


def test_blind_freeze_before_scoring(tmp_path, studio):
    _, config = studio
    sheet = tmp_path / "sheet.png"
    tiles = Image.new("RGB", (256, 256))
    with Image.open(config["reference"]) as src:
        for x in (0, 128):
            for y in (0, 128):
                tiles.paste(src, (x, y))
    tiles.save(sheet)
    work, judge = tmp_path / "trial", tmp_path / "holdout"
    concept = prepare(sheet, work, judge)
    assert list(work.iterdir()) == [concept]
    model = work / "delivery.glb"
    _box(model, 4)
    data = {
        "id": "trial",
        "stage": "completed",
        "elapsedSeconds": 15,
        "usage": {},
        "sourceSha256": file_digest(concept),
        "delivery": {"path": str(model), "lods": [{"sha256": file_digest(model)}]},
    }
    receipt = work / "receipt.json"
    receipt.write_text(json.dumps({"data": data}))
    score = evaluate(work, judge, receipt)
    assert score["sha256"] == file_digest(model) and len(score["perViewIoU"]) == 3
    model.write_bytes(b"replacement")
    data["delivery"]["lods"][0]["sha256"] = file_digest(model)
    receipt.write_text(json.dumps({"data": data}))
    with pytest.raises(ValueError, match="different submission"):
        evaluate(work, judge, receipt)


def test_cli_single_image_uses_new_job(studio, monkeypatch):
    import sys

    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    monkeypatch.setattr(
        jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None
    )
    captured = []

    def command(store, cli_name, cli_exe, instruction, directory, url, token):
        captured.append(instruction)
        return [sys.executable, "-c", "pass"], {}, None

    monkeypatch.setattr(jobs, "_build_cli_command", command)
    job = jobs.start_job(
        store,
        ref_image_path=config["reference"],
        single_quality="quick",
        run_async=False,
    )
    assert (
        job["stage"] == "failed"
    )  # CLI exit without delivery must never count as completion
    assert job["singleAssetId"] in captured[0] and "asset_status" in captured[0]
    status = single_asset.run(store, "asset_status", job["singleAssetId"], {})
    assert status["quality"] == "quick" and status["turnaround"]["status"] == "needed"
    assert "asset_views" in captured[0]
    with pytest.raises(Problem):
        jobs.start_job(
            store,
            component_workflow=True,
            single_quality="quick",
            ref_image_path=config["reference"],
        )


def test_launcher_says_why_nothing_was_delivered(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    job = {"singleAssetId": key}
    monkeypatch.setattr(jobs, "_write", lambda store_, row: None)
    # No preview yet: the agent simply left, which the launcher reports on its own.
    assert not jobs._single_result(store, job) and "stage" not in job
    model = tmp_path / "box.glb"
    _box(model, 4)
    monkeypatch.setattr(store, "asset_path", lambda name: model)
    single_asset.run(store, "asset_preview", key, {"script": "import bpy", "inventory": {"Panel": "face", "Second": "end"}},
                     lambda *a: ({"asset": {"id": "box"}}, model))
    assert jobs._single_result(store, job) and job["stage"] == "failed"
    assert "不低于 90%" in job["error"] and "没有交付" in job["message"]


def test_compact_textures_by_sampler_and_source(tmp_path):
    from core_daemon.motion_edit import _dump_glb, _load_glb

    path = tmp_path / "packed.glb"
    doc = _box(path, 3)
    g = doc.gltf
    refs = g["materials"][1]["pbrMetallicRoughness"]
    idx = refs["metallicRoughnessTexture"]["index"]
    before = len(g["textures"])
    g["textures"].append(g["textures"][idx].copy())
    g["textures"].append({**g["textures"][idx], "sampler": 17})
    g["materials"][0]["occlusionTexture"] = {"index": before}
    g["materials"][0]["normalTexture"] = {"index": before + 1}
    path.write_bytes(_dump_glb(doc))
    single_asset.compact_textures(path)
    after = _load_glb(path).gltf
    assert len(after["textures"]) == before + 1
    assert after["materials"][0]["occlusionTexture"]["index"] == idx
    assert after["materials"][0]["normalTexture"]["index"] == before
    assert after["textures"][before]["sampler"] == 17


def test_replay_protects_shared_images_with_custom_extensions(tmp_path):
    from core_daemon.motion_edit import _dump_glb

    path = tmp_path / "packed.glb"
    doc = _box(path, 3)
    doc.gltf["extensionsUsed"] = ["EXT_unrecognized"]
    doc.gltf["textures"] *= 2
    path.write_bytes(_dump_glb(doc))
    before = file_digest(path)
    single_asset.compact_textures(path)
    assert file_digest(path) == before


def test_import_keeps_agent_metadata(studio, tmp_path):
    store, _ = studio
    path = tmp_path / "model.glb"
    _box(path, 3)
    mcp = create_compact_mcp(store)
    result = asyncio.run(
        mcp.call_tool(
            "assets",
            {
                "action": "import_glb",
                "path": str(path),
                "name": "Revision 2",
                "category": "scene_prop",
                "tags": ["verified"],
            },
        )
    )
    row = json.loads((result[0] if isinstance(result, tuple) else result)[0].text)[
        "data"
    ]["asset"]
    assert row["name"] == "Revision 2"
    assert row["tags"] == ["verified"] and row["category"] == "scene_prop"
    assert file_digest(store.asset_path(row["id"])) == file_digest(path)


@pytest.mark.blender
def test_measured_build_traces_paints_and_delivers(studio, monkeypatch, tmp_path):
    """The whole route in a real Blender: drawings in, textured and checked parts out."""
    _passes(monkeypatch)
    from core_daemon.motion_edit import _load_glb

    store, config = studio
    mcp = create_compact_mcp(store)

    def call(**args):
        res = asyncio.run(mcp.call_tool("model_3d", args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    job = call(action="create_asset", name="Crate", params=dict(config, quality="quick"))["data"]
    ready = call(action="asset_views", job_id=job["id"], params={"sheet_path": _sheet(tmp_path / "sheet.png")})
    assert ready["ok"] and "rulersPath" in ready["nextHint"]
    # The agent's own job directory: script_path is only read from there.
    script = store.root / "agent_model_jobs" / "mdl_crate" / "crate.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "from studio_forms import Part, mat, finish, X, Y, Z, VIEWS\n"
        "paint = mat('Paint', '4f80a3', 0, .6)\n"
        "w, d, h = VIEWS.size\n"
        "body = Part('Body', (0, 0, h / 2))\n"
        "body.form(paint, Z, front=(-w, 0, w, h * .7), side=(-d, 0, d, h * .7), power=10, steps=6, n=16)\n"
        "lid = Part('Lid', (0, d / 2, h * .7))\n"
        "lid.trace(paint, 'front', depth=(-d / 2, d / 2), box=(-w, h * .7, w, h))\n"
        "finish(texture_size=512)\n",
        "utf8",
    )
    # First preview without authored materials returns per-part measurements and blocks delivery
    meas_built = call(action="asset_preview", job_id=job["id"],
                      params={"script_path": str(script), "inventory": {"Body": "lower box", "Lid": "upper slab"}})
    assert meas_built["ok"], meas_built
    mrep = meas_built["data"]["revisions"][0]["check"]["materialReport"]
    assert mrep["status"] == "awaiting_authored_materials"
    assert set(mrep["missingParts"]) == {"Body", "Lid"}
    assert "Body" in mrep["partMeasurements"] and "Lid" in mrep["partMeasurements"]

    # Author explicit distinct stacks for Body and Lid matching the measured blue colour (#3e75a8)
    authored_materials = {
        "Body": {
            "layers": [
                {
                    "type": "noise",
                    "mask": {"source": "all"},
                    "opacity": 1.0,
                    "blend": "normal",
                    "color": "#3e75a8",
                    "secondary_color": "#2b5277",
                    "variation": 0.12,
                    "scale": 10.0,
                    "octaves": 3,
                    "roughness": 0.55,
                    "roughness_variation": 0.06,
                    "metallic": 0.1,
                    "height_strength": 0.12,
                },
                {
                    "type": "dirt",
                    "mask": {"source": "ao", "low": 0.15, "high": 0.75},
                    "opacity": 0.40,
                    "blend": "multiply",
                    "color": "#1e3750",
                    "variation": 0.08,
                    "scale": 9.0,
                    "octaves": 3,
                    "roughness": 0.85,
                    "roughness_variation": 0.04,
                    "metallic": 0.0,
                    "height_strength": -0.04,
                },
            ]
        },
        "Lid": {
            "layers": [
                {
                    "type": "grain",
                    "mask": {"source": "all"},
                    "opacity": 1.0,
                    "blend": "normal",
                    "color": "#457db0",
                    "secondary_color": "#2f577e",
                    "variation": 0.14,
                    "scale": 14.0,
                    "ring_freq": 0.0,
                    "anisotropy": 6.0,
                    "direction": "along_horizontal",
                    "roughness": 0.48,
                    "roughness_variation": 0.06,
                    "metallic": 0.25,
                    "height_strength": 0.14,
                },
                {
                    "type": "wear",
                    "mask": {"source": "curvature_convex", "low": 0.25, "high": 0.85},
                    "opacity": 0.35,
                    "blend": "normal",
                    "color": "#8cb5db",
                    "variation": 0.10,
                    "scale": 16.0,
                    "scratch_anisotropy": 5.0,
                    "roughness": 0.36,
                    "roughness_variation": 0.05,
                    "metallic": 0.55,
                    "height_strength": 0.05,
                },
            ]
        },
    }
    built = call(action="asset_preview", job_id=job["id"],
                 params={"materials": authored_materials})
    assert built["ok"], built
    row = built["data"]["revisions"][1]
    check = row["check"]
    assert check["meshCount"] == 2 and not check["blockers"]
    assert all(check["turnaround"]["views"][view]["match"] >= 95 for view in ("front", "side", "back", "top"))
    assert check["turnaround"]["ready"] and "Every trusted view" in built["nextHint"]
    gltf = _load_glb(store.asset_path(row["sourceAsset"])).gltf
    img_names = {image["name"] for image in gltf["images"]}
    assert {"Material_BaseColor", "Material_ORM", "Material_Normal"}.issubset(img_names)
    review = {"Body": "matches all four drawings", "Lid": "matches all four drawings"}
    done = call(action="asset_deliver", job_id=job["id"], params={"review": review})
    assert done["ok"] and done["data"]["stage"] == "completed"
    assert Path(done["data"]["delivery"]["path"]).is_file()


def test_delivery_waits_for_a_ready_revision(studio, monkeypatch, tmp_path):
    from core_daemon import game_asset, turnaround_check

    store, config = studio
    _passes(monkeypatch)
    job = single_asset.create(store, dict(config, quality="quick"))
    single_asset.run(store, "asset_views", job["id"], {"sheet_path": _sheet(tmp_path / "sheet.png")})
    model = tmp_path / "box.glb"
    _box(model, 4)
    monkeypatch.setattr(store, "asset_path", lambda key: model)
    matches = iter((70.0, 95.0, 80.0))

    def compare(glb, views_dir, out_dir, concept, trusted):
        match = next(matches)
        return {"ready": match >= 90, "verdict": "", "trustedViews": ["front", "side"], "sheetPath": str(model),
                "views": {view: {"match": match, "iou": match} for view in ("front", "side", "back", "top")}}

    monkeypatch.setattr(turnaround_check, "compare", compare)
    inventory = {"Panel": "broad blue face", "Second": "mirrored end"}
    review = dict.fromkeys(inventory, "checked against the drawings")

    def preview(number):
        return single_asset.run(store, "asset_preview", job["id"], {"script": f"import bpy  # {number}",
                                                                    "inventory": inventory},
                                lambda *a: ({"asset": {"id": "box"}}, model))

    assert preview(1)["suggestedStep"] == "asset_preview"
    with pytest.raises(Problem, match="front matches at 70.0, side matches at 70.0.*3 previews remain"):
        single_asset.run(store, "asset_deliver", job["id"], {"review": review})
    assert preview(2)["suggestedStep"] == "review"
    # A later attempt that got worse does not take the ready one away.
    assert preview(3)["suggestedStep"] == "asset_preview"
    with pytest.raises(Problem, match="Revision 2 is ready") as refused:
        single_asset.run(store, "asset_deliver", job["id"], {"review": review})
    assert refused.value.extra["readyRevisions"] == [2]
    lods = [{"level": 0, "triangles": 12, "target": 24000, "withinBudget": True, "sha256": file_digest(model)}]
    monkeypatch.setattr(game_asset, "build_game_asset",
                        lambda *a, **k: {"lods": lods, "path": str(model), "engineBundlePath": "engines.zip"})
    done = single_asset.run(store, "asset_deliver", job["id"], {"review": review, "revision": 2})
    assert done["stage"] == "completed" and done["selectedRevision"] == 2


def test_replaced_drawings_need_a_new_preview(studio, monkeypatch, tmp_path):
    from core_daemon import game_asset, turnaround_check

    store, config = studio
    _passes(monkeypatch)
    job = single_asset.create(store, dict(config, quality="quick"))

    def views(**params):
        return single_asset.run(store, "asset_views", job["id"], params)

    with pytest.raises(Problem, match="already registered"):
        views(swap_front_rear=True)
    views(sheet_path=_sheet(tmp_path / "sheet.png"), size=2.0)
    model = tmp_path / "box.glb"
    _box(model, 4)
    monkeypatch.setattr(store, "asset_path", lambda key: model)
    monkeypatch.setattr(turnaround_check, "compare", lambda glb, views_dir, out_dir, concept, trusted: {
        "ready": True, "verdict": "", "trustedViews": list(trusted), "sheetPath": str(model),
        "views": {view: {"match": 95.0, "iou": 95.0} for view in ("front", "side", "back", "top")}})
    inventory = {"Panel": "broad blue face"}
    review = {"Panel": "checked against the drawings"}

    def preview(**params):
        return single_asset.run(store, "asset_preview", job["id"], params, lambda *a: ({"asset": {"id": "box"}}, model))

    assert preview(script="import bpy", inventory=inventory)["suggestedStep"] == "review"
    # A box reads the same from either end: the drawings did not change and the revision stays good.
    turned = views(swap_front_rear=True)
    sheet = turned["turnaround"]
    assert sheet["source"] == "provided" and sheet["consistency"]["repairs"] == ["front_rear_swapped"]
    assert sheet["dimensions"]["height"] == pytest.approx(2.0, abs=0.03)
    assert turned["staleRevisions"] == [] and turned["suggestedStep"] == "review"
    assert views(swap_front_rear=True)["turnaround"]["consistency"]["repairs"] == []
    # The check showed the drawings were the problem: they can still be replaced.
    image = Image.open(_sheet(tmp_path / "late.png"))
    ImageDraw.Draw(image).rectangle((166, 86, 345, 105), fill="#4f80a3")
    image.save(tmp_path / "late.png")
    late = views(sheet_path=str(tmp_path / "late.png"))
    # What was built from the earlier drawings stays to look at and cannot ship.
    assert late["staleRevisions"] == [1] and late["suggestedStep"] == "asset_preview"
    with pytest.raises(Problem, match="since been replaced.*3 previews remain"):
        single_asset.run(store, "asset_deliver", job["id"], {"review": review})
    # Without a script the selected revision is built again from the drawings in place now.
    again = preview()
    assert len(again["revisions"]) == 2 and again["staleRevisions"] == [1] and again["suggestedStep"] == "review"
    with pytest.raises(Problem, match="Revision 2 matches the current drawings"):
        single_asset.run(store, "asset_deliver", job["id"], {"review": review, "revision": 1})
    lods = [{"level": 0, "triangles": 12, "target": 24000, "withinBudget": True, "sha256": file_digest(model)}]
    monkeypatch.setattr(game_asset, "build_game_asset",
                        lambda *a, **k: {"lods": lods, "path": str(model), "engineBundlePath": "engines.zip"})
    assert single_asset.run(store, "asset_deliver", job["id"], {"review": review})["stage"] == "completed"


def test_user_accepts_a_revision_below_the_bar(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon import game_asset, turnaround_check

    store, config = studio
    _passes(monkeypatch)
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    model = tmp_path / "box.glb"
    _box(model, 4)
    monkeypatch.setattr(store, "asset_path", lambda name: model)
    matches = iter((84.0, 95.0))
    monkeypatch.setattr(turnaround_check, "compare", lambda glb, views_dir, out_dir, concept, trusted: (
        lambda match: {"ready": match >= 90, "verdict": "", "trustedViews": ["front", "side"], "sheetPath": str(model),
                       "meanMatch": match,
                       "views": {view: {"match": match, "iou": match} for view in ("front", "side", "back", "top")}}
    )(next(matches)))
    inventory = {"Panel": "broad blue face"}

    def preview(number):
        return single_asset.run(store, "asset_preview", key, {"script": f"import bpy  # {number}", "inventory": inventory},
                                lambda *a: ({"asset": {"id": "box"}}, model))

    preview(1)
    preview(2)
    launched = {"id": "amj_0123456789abcdef", "singleAssetId": key, "stage": "failed"}
    monkeypatch.setattr(jobs, "_read_raw", lambda store_, name: launched)
    monkeypatch.setattr(jobs, "_write", lambda store_, row: None)
    monkeypatch.setattr(jobs, "_JOB_ID_RE", __import__("re").compile(".*"))
    (jobs._jobs_root(store) / "one").mkdir(parents=True, exist_ok=True)
    lods = [{"level": 0, "triangles": 12, "target": 24000, "withinBudget": True, "sha256": file_digest(model)}]
    monkeypatch.setattr(game_asset, "build_game_asset",
                        lambda *a, **k: {"lods": lods, "path": str(model), "engineBundlePath": "engines.zip",
                                         "asset": {"id": "box"}, "bundlePath": "godot.zip"})
    saved = store.exports / "single_assets" / key / "job.json"
    aged = json.loads(saved.read_text("utf8"))
    aged["createdAt"] -= 3600
    saved.write_text(json.dumps(aged), "utf8")
    with TestClient(create_app(store, "test"), client=("127.0.0.1", 5000)) as client:
        endpoint = "/mcp/concepts/" + key + "/accept"
        assert client.post(endpoint + "?revision=1").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        # The bar is the user's to overrule only where it is what stands in the way.
        assert client.post(endpoint + "?revision=2").status_code == 409
        assert client.post(endpoint + "?revision=3").status_code == 422
        assert single_asset.run(store, "asset_status", key, {})["stage"] == "review"
        assert client.post(endpoint + "?revision=1").json() == {"ok": True}
        shown = client.get("/mcp/concepts").json()["jobs"][0]
        assert shown["stage"] == "completed" and shown["accepted"] == 1 and shown["selectedRevision"] == 1
        assert client.post(endpoint + "?revision=1").status_code == 409
    state = single_asset.run(store, "asset_status", key, {})
    assert state["accepted"]["belowReady"] == {"front": 84.0, "side": 84.0}
    # The hour spent waiting for the user is not the job's work time.
    assert state["elapsedSeconds"] < 60
    assert state["review"]["Panel"].startswith("Accepted by the user") and "broad blue face" in state["review"]["Panel"]
    # The task that launched the agent ends as delivered, not as failed.
    assert launched["stage"] == "completed" and launched["assetId"] == "box"


def _reviewed_job(studio, monkeypatch, tmp_path, matches, replies, lost=None):
    """A measured job whose outline matches and review replies come in order. Returns preview(number) and the key.
    `lost` ends a drawing request before the sheet is handed over."""
    from core_daemon import model_critic, turnaround_check, vfx_model

    store, config = studio
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    if lost:
        channel(monkeypatch, [lost])
        with pytest.raises((Problem, KeyboardInterrupt)):
            single_asset.run(store, "asset_views", key, {"generate": True})
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    model = tmp_path / "box.glb"
    _box(model, 4)
    monkeypatch.setattr(store, "asset_path", lambda name: model)
    matches = iter(matches)
    monkeypatch.setattr(turnaround_check, "compare", lambda glb, views_dir, out_dir, concept, trusted: (
        lambda match: {"ready": match >= 90, "verdict": "", "trustedViews": ["front", "side"], "sheetPath": str(model),
                       "meanMatch": match,
                       "views": {view: {"match": match, "iou": match} for view in ("front", "side", "back", "top")}}
    )(next(matches)))
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(model_critic.secrets, "randbelow", lambda n: 654321)
    monkeypatch.setattr(vfx_model, "active", lambda store_: {"model": "vision-x"})
    replies = iter(replies)
    calls = []

    def request(config_, instruction, *, timeout, study_png=None, store=None):
        calls.append(study_png)
        return next(replies)

    monkeypatch.setattr(vfx_model, "request", request)
    inventory = {"Panel": "broad blue face"}

    def preview(number):
        return single_asset.run(store, "asset_preview", key, {"script": f"import bpy  # {number}", "inventory": inventory},
                                lambda *a: ({"asset": {"id": "box"}}, model))

    lods = [{"level": 0, "triangles": 12, "target": 24000, "withinBudget": True, "sha256": file_digest(model)}]
    from core_daemon import game_asset
    monkeypatch.setattr(game_asset, "build_game_asset",
                        lambda *a, **k: {"lods": lods, "path": str(model), "engineBundlePath": "engines.zip",
                                         "asset": {"id": "box"}, "bundlePath": "godot.zip"})
    return preview, key, calls


def _score(shape, proof="654321", defects=("Handle is a flat slab, should be a round tube",)):
    return {"proof": proof, "defects": list(defects), "shape": shape, "surface": 7, "clean": 7}


def test_review_gates_delivery_with_its_defects(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0, 95.0),
                                        (_score(4), _score(8, defects=())))
    review = {"Panel": "checked against the concept"}
    first = preview(1)
    critic = first["revisions"][0]["check"]["review"]
    assert critic["available"] and not critic["pass"] and critic["shape"] == 4 and critic["model"] == "vision-x"
    assert first["usage"]["reviewSeconds"] >= 0 and first["suggestedStep"] == "asset_preview"
    # The outline matches, so the review is what stands in the way, and the agent learns what to fix.
    with pytest.raises(Problem, match=r"shape 4/10.*needs 6.*1\) Handle is a flat slab.*3 previews remain") as refused:
        single_asset.run(store, "asset_deliver", key, {"review": review})
    assert refused.value.status == 409 and refused.value.extra["review"]["shape"] == 4
    assert preview(2)["suggestedStep"] == "review"
    # A cache hit returns the stored review without asking the model again.
    assert preview(1)["selectedRevision"] == 1 and len(calls) == 2
    with pytest.raises(Problem, match="Revision 2 passes"):
        single_asset.run(store, "asset_deliver", key, {"review": review, "revision": 1})
    done = single_asset.run(store, "asset_deliver", key, {"review": review, "revision": 2})
    assert done["stage"] == "completed" and done["delivery"]["modelReview"]["shape"] == 8 and len(calls) == 2


def test_review_time_is_not_spent_from_the_agents_budget(studio, monkeypatch, tmp_path):
    import itertools
    from types import SimpleNamespace

    from core_daemon import model_critic

    store, _ = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(8, defects=()),))
    ticks = itertools.count(0, 120)
    monkeypatch.setattr(model_critic, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    first = preview(1)
    waited = first["usage"]["reviewSeconds"]
    assert waited >= 120 and first["revisions"][0]["check"]["review"]["seconds"] == waited
    assert first["elapsedSeconds"] < 60 and first["remainingSeconds"] == first["timeBudget"]
    saved = store.exports / "single_assets" / key / "job.json"
    aged = json.loads(saved.read_text("utf8"))
    created = aged["createdAt"]
    aged["createdAt"] -= waited + 50
    saved.write_text(json.dumps(aged), "utf8")
    state = single_asset.run(store, "asset_status", key, {})
    # 50 s older, plus the real time since the job began (the build alone takes ten seconds on a busy machine).
    spent = time.time() - created + 50
    assert state["elapsedSeconds"] == pytest.approx(spent, abs=10) and not state["overBudget"]
    assert state["remainingSeconds"] == pytest.approx(state["timeBudget"] - spent, abs=10)


def test_preview_below_the_outline_bar_is_not_reviewed(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (80.0, 80.0), ())
    first = preview(1)
    check = first["revisions"][0]["check"]
    # No model call, no review, no review time: the revision cannot be delivered whatever a review would say.
    assert calls == [] and "review" not in check and first["usage"]["reviewSeconds"] == 0
    assert check["turnaround"]["ready"] is False and first["suggestedStep"] == "asset_preview"
    # The panel says why instead of showing nothing.
    shown = recent(store)[0]["revisions"][0]["review"]
    assert shown["available"] is False and "轮廓还没有对上图纸" in shown["reason"] and shown["shape"] is None
    hint = _hint(store, key, tmp_path, "import bpy  # 2")
    assert "hints" in hint and "no independent review yet" in hint and "runs once the outlines agree" in hint
    assert "shape" not in hint
    assert calls == []


def test_a_ready_preview_is_reviewed_once_and_a_cache_hit_does_not_review_again(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(8),))
    first = preview(1)
    assert len(calls) == 1 and first["revisions"][0]["check"]["review"]["available"]
    seconds = first["usage"]["reviewSeconds"]
    again = preview(1)
    assert len(calls) == 1 and again["usage"]["cacheHits"] == 1 and again["usage"]["reviewSeconds"] == seconds
    assert again["revisions"][0]["check"]["review"]["shape"] == 8


def test_a_cached_unreviewed_revision_stays_unreviewed(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (80.0, 95.0), (_score(8),))
    preview(1)
    preview(1)
    assert calls == [] and "review" not in single_asset.run(store, "asset_status", key, {})["revisions"][0]["check"]
    # The next preview, which agrees with the drawings, is the first one to be reviewed.
    preview(2)
    assert len(calls) == 1


def test_a_preview_with_blockers_is_not_reviewed(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(8),))
    real = single_asset._structure
    monkeypatch.setattr(single_asset, "_structure", lambda *a: {**real(*a), "blockers": ["Open edges"]})
    assert "review" not in preview(1)["revisions"][0]["check"] and calls == []


def test_the_panel_always_gets_a_review_with_its_reason(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, _ = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0, 80.0), ())
    real = single_asset._structure
    monkeypatch.setattr(single_asset, "_structure", lambda *a: {**real(*a), "blockers": ["Open edges"]})
    preview(1)
    preview(2)
    blocked, short = recent(store)[0]["revisions"]
    assert blocked["ready"] and blocked["blockers"] == ["Open edges"] and blocked["review"]["available"] is False
    assert "网格检查" in blocked["review"]["reason"] and "轮廓" in short["review"]["reason"]


def test_worth_reviewing_needs_no_blockers_and_matching_outlines():
    worth = single_asset._worth_reviewing
    assert worth({"blockers": [], "turnaround": {"ready": True}})
    assert not worth({"blockers": ["x"], "turnaround": {"ready": True}})
    assert not worth({"blockers": [], "turnaround": {"ready": False}})


def _hint(store, key, tmp_path, script="import bpy"):
    real, model = single_asset.run, tmp_path / "box.glb"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(single_asset, "run", lambda store_, action, job, params, build=None: real(
            store_, action, job, params, lambda *a: ({"asset": {"id": "box"}}, model)))
        res = asyncio.run(create_compact_mcp(store).call_tool("model_3d", {
            "action": "asset_preview", "job_id": key, "params": {"script": script, "inventory": {"Panel": "face"}}}))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)["nextHint"]


def test_failing_outlines_show_the_budget_and_a_passing_reviews_defects(studio, monkeypatch, tmp_path):
    store, _ = studio
    two = ("Handle is a flat slab", "Ears are plates", "Tail is missing")
    _, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (80.0, 95.0), (_score(6, defects=two),))
    hint = _hint(store, key, tmp_path)
    job = single_asset.run(store, "asset_status", key, {})
    each = round(job["revisions"][0]["buildSeconds"] + 30)
    # The hint and this status are read a moment apart, so the remaining seconds may have ticked down.
    told = re.search(r"Previews left: (\d+); about (\d+)s", hint)
    assert told and int(told[1]) == job["maxPreviews"] - 1 and 0 <= int(told[2]) - job["remainingSeconds"] <= 5
    assert f"roughly {min(job['maxPreviews'] - 1, int(told[2]) // each)} more at about {each}s" in hint
    assert "a target, not a cutoff" in hint and "Handle is a flat slab" not in hint
    # The review, and so its defects, arrive with the first preview whose outlines agree.
    hint = _hint(store, key, tmp_path, "import bpy  # 2")
    assert "passes narrowly: shape 6 against a bar of 6" in hint and "1) Handle is a flat slab 2) Ears are plates" in hint
    assert "Tail is missing" not in hint and hint.count("Handle is a flat slab") == 1


def test_matching_outlines_and_a_failed_review_show_the_defects_and_the_budget(studio, monkeypatch, tmp_path):
    store, _ = studio
    _, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(4),))
    hint = _hint(store, key, tmp_path)
    assert hint.startswith("The outlines match. ") and "shape 4/10, below 6" in hint
    assert "1) Handle is a flat slab" in hint and "Previews left: 3;" in hint and hint.count("Handle is a flat slab") == 1


def test_deliver_hints_have_no_budget_sentence(studio, monkeypatch, tmp_path):
    store, _ = studio
    _, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(8),))
    hint = _hint(store, key, tmp_path)
    assert "asset_deliver" in hint and "Previews left" not in hint and "It still sees: 1) Handle" in hint


def test_out_of_previews_after_failed_reviews_the_user_decides(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0, 80.0, 95.0, 95.0),
                                        [_score(5)] * 3)
    for n in range(4):
        preview(n)
    status = single_asset.run(store, "asset_status", key, {})
    assert status["suggestedStep"] == "report_to_user"
    with pytest.raises(Problem, match="shape 5/10.*No previews remain.*desktop panel"):
        single_asset.run(store, "asset_deliver", key, {"review": {"Panel": "checked"}})
    assert len(calls) == 3
    shown = recent(store)[0]["revisions"][0]["review"]
    assert shown["shape"] == 5 and shown["pass"] is False and shown["defects"]
    # Revision 2 missed the outlines and was never reviewed: it can only be below the outline bar.
    assert "review" not in single_asset.run(store, "asset_status", key, {})["revisions"][1]["check"]
    single_asset.accept(store, key, 2)
    state = single_asset.run(store, "asset_status", key, {})
    assert state["accepted"]["below"] == ["outline"] and "belowReview" not in state["accepted"]
    assert state["accepted"]["belowReady"] == {"front": 80.0, "side": 80.0}
    assert state["review"]["Panel"].startswith("Accepted by the user below the outline bar, not reviewed")
    delivery = state["delivery"]
    assert delivery["modelReview"]["available"] is False and "轮廓还没有对上图纸" in delivery["modelReview"]["reason"]
    assert any("did not run because the outlines did not match" in w for w in delivery["warnings"])
    assert recent(store)[0]["acceptedBelow"] == ["outline"]


def test_user_accepts_a_revision_below_the_review_bar_only(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0, 95.0), (_score(3), _score(7)))
    preview(1)
    preview(2)
    with pytest.raises(Problem, match="except the outline, review or motion bar"):
        single_asset.accept(store, key, 2)
    state = single_asset.accept(store, key, 1)
    assert state["stage"] == "completed" and state["selectedRevision"] == 1
    assert state["accepted"]["below"] == ["review"] and "belowReady" not in state["accepted"]
    assert state["delivery"]["modelReview"]["shape"] == 3


def test_light_model_delivers_when_only_far_lods_miss_their_targets(studio, monkeypatch, tmp_path):
    from core_daemon import game_asset

    store, _ = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(8),))
    preview(1)
    model = tmp_path / "box.glb"
    lods = [{"level": 0, "triangles": 556, "target": 24000, "withinBudget": True, "sha256": file_digest(model)},
            {"level": 1, "triangles": 500, "target": 278, "withinBudget": False},
            {"level": 2, "triangles": 402, "target": 139, "withinBudget": False}]
    result = {"lods": lods, "path": str(model), "engineBundlePath": "engines.zip", "warnings": []}
    monkeypatch.setattr(game_asset, "build_game_asset", lambda *a, **k: result)
    review = {"Panel": "checked against the concept"}
    lods[0].update(triangles=90000, withinBudget=False)
    with pytest.raises(Problem, match="LOD0 90000/24000"):
        single_asset.run(store, "asset_deliver", key, {"review": review})
    lods[0].update(triangles=556, withinBudget=True)
    done = single_asset.run(store, "asset_deliver", key, {"review": review})
    assert done["stage"] == "completed"
    assert "LOD1 500/278, LOD2 402/139" in done["delivery"]["warnings"][-1]


def test_without_an_image_channel_the_job_waits_at_the_drawings(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, config = studio
    mcp = create_compact_mcp(store)
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    # The panel says so before anything was tried.
    assert "生图渠道" in recent(store)[0]["waitingFor"]
    res = asyncio.run(mcp.call_tool("model_3d", {"action": "asset_views", "job_id": key, "params": {"generate": True}}))
    refused = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
    assert not refused["ok"] and refused["error"]["details"]["code"] == "IMAGE_GEN_NOT_CONFIGURED"
    assert "AI 渠道" in refused["error"]["message"] and "recovery" not in refused["error"]
    assert refused["skill"]["name"].endswith("#IMAGE_GEN_NOT_CONFIGURED")
    assert "call `asset_views` again with the same `job_id`" in refused["skill"]["content"]
    waiting = single_asset.run(store, "asset_status", key, {})
    assert waiting["turnaround"]["status"] == "needed" and waiting["suggestedStep"] == "asset_views"
    assert waiting["usage"]["imageCalls"] == 0
    with pytest.raises(Problem, match="nothing is modelled without"):
        single_asset.run(store, "asset_preview", key, {"script": "import bpy", "inventory": {"Panel": "face"}})
    # A channel was added: the same call on the same job goes on.
    asked = channel(monkeypatch, [_sheet(tmp_path / "drawn.png")], warning="came out smaller")
    assert recent(store)[0]["waitingFor"] is None
    drawn = single_asset.run(store, "asset_views", key, {"generate": True})
    assert drawn["turnaround"]["status"] == "ready" and drawn["turnaround"]["source"] == "generated_channel"
    assert len(asked) == 1 and drawn["usage"]["imageCalls"] == 1
    assert drawn["turnaround"]["warning"] == "came out smaller"


def test_a_chosen_channel_that_is_gone_is_named_as_missing(studio, monkeypatch):
    from core_daemon import ai_keys
    from core_daemon.single_review import recent

    store, config = studio

    def gone(store_, *a):
        raise Problem(422, "gone", code="MEDIA_SOURCE")

    monkeypatch.setattr(ai_keys, "get_active_image_config", gone)
    key = single_asset.create(store, config)["id"]
    assert "生图渠道" in recent(store)[0]["waitingFor"]
    with pytest.raises(Problem) as refused:
        single_asset.run(store, "asset_views", key, {"generate": True})
    assert refused.value.code == "IMAGE_GEN_NOT_CONFIGURED"


def _lost(store, key):
    return _turnaround(store, key)["asked"]["task"]


def test_a_drawing_without_an_answer_is_paid_again_only_when_a_person_agrees(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, config = studio
    key = single_asset.create(store, config)["id"]
    asked = channel(monkeypatch, [TimeoutError("read timed out"), _sheet(tmp_path / "drawn.png")])

    def views():
        return single_asset.run(store, "asset_views", key, {"generate": True})

    for _ in range(2):  # the second call is stopped before it reaches the provider
        with pytest.raises(Problem, match="read timed out.*再次计费") as unknown:
            views()
        assert unknown.value.code == "IMAGE_OUTCOME_UNKNOWN" and len(asked) == 1
    assert "再次计费" in recent(store)[0]["waitingFor"]
    single_asset.consent(store, key, _lost(store, key))
    done = views()
    assert len(asked) == 2 and asked[0][0] != asked[1][0]
    # The lost picture may have been charged too.
    assert done["turnaround"]["status"] == "ready" and done["usage"]["imageCalls"] == 2
    assert recent(store)[0]["waitingFor"] is None


def test_repeated_requests_without_an_answer_use_up_the_picture_budget(studio, monkeypatch):
    store, config = studio
    key = single_asset.create(store, dict(config, quality="premium"))["id"]
    asked = channel(monkeypatch, [TimeoutError("read timed out") for _ in range(20)])
    stops = []
    for _ in range(12):
        with pytest.raises(Problem) as stopped:
            single_asset.run(store, "asset_views", key, {"generate": True})
        stops.append(stopped.value.code or str(stopped.value))
        if stops[-1] == "IMAGE_OUTCOME_UNKNOWN":
            single_asset.consent(store, key, _lost(store, key))
    state = single_asset.run(store, "asset_status", key, {})
    # One request for each picture of the budget, and the one a person may still agree to.
    assert len(asked) == state["maxImageCalls"] + 1 and state["usage"]["imageCalls"] == state["maxImageCalls"]
    assert "Image budget exhausted" in stops[-1]


def test_an_agent_has_no_way_to_agree_to_a_second_charge(studio, monkeypatch, tmp_path):
    from test_mcp_workshop_entry import _rpc, _session

    store, config = studio
    key = single_asset.create(store, dict(config, quality="premium"))["id"]
    asked = channel(monkeypatch, [TimeoutError("read timed out")])
    url = agent_cli.resolve_mcp_connection(store, 4178, scope="model_3d")[0].replace("http://127.0.0.1:4178", "")
    with TestClient(create_app(store, "tok"), base_url="http://127.0.0.1:4178") as client:
        session = _session(client, url)

        def views(**params):
            out = _rpc(client, url, session, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "model_3d", "arguments": {"action": "asset_views", "job_id": key, "params": params}}})
            return json.loads(out["result"]["content"][0]["text"])

        lost = views(generate=True)
        assert lost["error"]["details"]["code"] == "IMAGE_OUTCOME_UNKNOWN" and "charge_again" not in json.dumps(lost)
        refused = views(generate=True, charge_again=True)
    assert "Unknown parameters ['charge_again']" in refused["error"]["message"] and len(asked) == 1


@pytest.mark.parametrize("lost", [TimeoutError("read timed out"), KeyboardInterrupt()])
def test_a_handed_over_sheet_settles_a_lost_one(studio, monkeypatch, tmp_path, lost):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon.single_review import recent

    store, _ = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(9, proof="111111"),), lost)
    preview(1)
    # What the person reads is what is really missing.
    waits = recent(store)[0]["waitingFor"]
    assert "第 1 版" in waits and "计费" not in waits
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    assert jobs.get_job(store, key)["error"] == waits


@pytest.mark.parametrize("match, reason", [(95.0, "第 1 版还缺模型评审"), (80.0, "重合率 80.0%")])
def test_a_lost_redraw_does_not_hide_what_else_is_missing(studio, monkeypatch, tmp_path, match, reason):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon.single_review import recent

    store, config = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (match,), (_score(9, proof="111111"),))
    preview(1)
    channel(monkeypatch, [TimeoutError("read timed out")])

    def redraw():
        with pytest.raises(Problem, match="read timed out"):
            single_asset.run(store, "asset_views", key, {"generate": True})

    _agent(monkeypatch, (redraw,))
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    task = jobs.retry_job(store, key, run_async=False)
    error = jobs.get_job(store, task["id"])["error"]
    assert reason in error and error.count("再次计费") == 1
    if match > 90:
        waits = recent(store)[0]["waitingFor"]
        assert reason in waits and "再次计费" in waits and jobs.get_job(store, key)["error"] == waits


def test_an_undecided_redraw_is_shown_beside_the_sheet_it_should_replace(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon.single_review import recent

    store, config = studio
    key = single_asset.create(store, dict(config, quality="premium"))["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "own.png")})
    asked = channel(monkeypatch, [TimeoutError("read timed out"), _sheet(tmp_path / "drawn.png")])
    with pytest.raises(Problem, match="read timed out"):
        single_asset.run(store, "asset_views", key, {"generate": True})
    assert "再次计费" in recent(store)[0]["waitingFor"]
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    shown = jobs.get_job(store, key)["error"]
    assert "read timed out" in shown and "再次计费" in shown
    # Somebody who read about another request did not agree to pay, turning the drawings does not either.
    single_asset.consent(store, key, "another request")
    single_asset.run(store, "asset_views", key, {"swap_front_rear": True})
    with pytest.raises(Problem) as unknown:
        single_asset.run(store, "asset_views", key, {"generate": True})
    assert unknown.value.code == "IMAGE_OUTCOME_UNKNOWN" and len(asked) == 1
    _agent(monkeypatch, (lambda: single_asset.run(store, "asset_views", key, {"generate": True}),))
    jobs.retry_job(store, key, run_async=False)
    assert len(asked) == 2 and recent(store)[0]["waitingFor"] is None


def test_a_refused_drawing_may_be_asked_for_again(studio, monkeypatch, tmp_path):
    store, config = studio
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    asked = channel(monkeypatch, [turned_down(Problem(402, "no credit left")), _sheet(tmp_path / "drawn.png")])
    with pytest.raises(Problem, match="no credit left") as refused:
        single_asset.run(store, "asset_views", key, {"generate": True})
    assert refused.value.status == 402
    # Nothing was made, so nothing is counted, and the reason stays with the job until the next try.
    state = single_asset.run(store, "asset_status", key, {})
    assert state["usage"]["imageCalls"] == 0 and "no credit left" in state["turnaround"]["problem"]
    done = single_asset.run(store, "asset_views", key, {"generate": True})
    assert len(asked) == 2 and "problem" not in done["turnaround"]


def _flow_job(studio, monkeypatch, tmp_path, quality="quick"):
    """A job drawn by Flow with its real receipts. `views` returns the code of the refusal, or None with a sheet."""
    store, config = studio
    seen = flow(monkeypatch, store, _sheet(tmp_path / "drawn.png"))
    key = single_asset.create(store, dict(config, quality=quality))["id"]

    def views(**params):
        try:
            single_asset.run(store, "asset_views", key, {"generate": True, **params})
        except Problem as exc:
            return exc.code

    return store, key, seen, views


def _turnaround(store, key):
    return single_asset.run(store, "asset_status", key, {})["turnaround"]


def test_flow_is_only_asked_for_the_picture_it_has(studio, monkeypatch, tmp_path):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)
    seen.loses = "download_unavailable"
    assert views() == "FLOW_DOWNLOAD_UNAVAILABLE" and seen.submitted == 1
    seen.signs_in = "login_required"  # Flow was not even reached: signing in still finds the picture
    assert views() == "FLOW_LOGIN_REQUIRED"
    assert "reason" not in _turnaround(store, key)["asked"]
    seen.signs_in = seen.loses = None
    assert views() is None
    assert seen.submitted == 1 and _turnaround(store, key)["status"] == "ready"


def test_a_paid_sheet_is_fetched_before_the_one_with_other_words_is_drawn(studio, monkeypatch, tmp_path):
    from core_daemon.flow_media import editor

    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path, "balanced")
    fetched, collect = [], editor.collect
    monkeypatch.setattr(editor, "collect", lambda page, project, req, *a, **k: (collect(page, project, req, *a, **k), fetched.append(req.prompt)))
    seen.loses = "outcome_unknown"
    assert views() == "FLOW_OUTCOME_UNKNOWN"
    seen.loses = "download_unavailable"  # nothing new is ordered while the first one is still to be fetched
    assert views(notes="a round handle") == "FLOW_DOWNLOAD_UNAVAILABLE" and seen.submitted == 1
    seen.loses = None
    assert views(notes="a round handle") is None and seen.submitted == 2
    assert ["a round handle" in words for words in fetched] == [False, True]
    state = single_asset.run(store, "asset_status", key, {})
    assert state["usage"]["imageCalls"] == 2 and state["turnaround"]["asked"] is None


def test_a_paid_sheet_that_uses_up_the_budget_is_kept_and_the_caller_told(studio, monkeypatch, tmp_path):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)
    seen.loses = "outcome_unknown"
    assert views() == "FLOW_OUTCOME_UNKNOWN"
    seen.loses = None
    with pytest.raises(Problem, match="Image budget exhausted. Use the sheet you have"):
        single_asset.run(store, "asset_views", key, {"generate": True, "notes": "a round handle"})
    assert seen.submitted == 1 and _turnaround(store, key)["status"] == "ready"


def test_a_request_flow_never_submitted_is_dropped(studio, monkeypatch, tmp_path):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)
    seen.refuses = "model_unavailable"
    assert views() == "FLOW_MODEL_UNAVAILABLE" and _turnaround(store, key)["asked"] is None
    flow_model(store, "nano-banana-2.1")
    seen.refuses = None
    assert views() is None and seen.submitted == 1


def test_a_request_flow_never_submitted_does_not_hold_up_another_channel(studio, monkeypatch, tmp_path):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)

    def cut_off(*_a, **_k):
        raise KeyboardInterrupt  # the program ended before the request went out

    with monkeypatch.context() as broken:
        from core_daemon.flow_media import browser

        broken.setattr(browser, "lobby", cut_off)
        with pytest.raises(KeyboardInterrupt):
            views()
    assert _turnaround(store, key)["asked"] and seen.submitted == 0
    asked = channel(monkeypatch, [_sheet(tmp_path / "other.png")])
    assert views() is None and len(asked) == 1


@pytest.mark.parametrize("trouble", ["download_unavailable", "project_changed", BrowserError("net::ERR_NETWORK_CHANGED")])
def test_a_failed_look_does_not_give_up_a_picture_flow_has(studio, monkeypatch, tmp_path, trouble):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)
    seen.loses = "outcome_unknown"
    assert views() == "FLOW_OUTCOME_UNKNOWN" and seen.submitted == 1
    seen.loses = trouble
    for _ in range(2):
        assert views().startswith("FLOW_")
        assert "reason" not in _turnaround(store, key)["asked"]
    seen.loses = None
    assert views() is None and seen.submitted == 1


def test_other_flow_settings_still_find_the_picture_that_was_ordered(studio, monkeypatch, tmp_path):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)
    seen.loses = "outcome_unknown"
    assert views() == "FLOW_OUTCOME_UNKNOWN"
    flow_model(store, "nano-banana-2.1")
    seen.loses = "download_unavailable"
    assert views() == "FLOW_DOWNLOAD_UNAVAILABLE"
    seen.loses = None
    assert views() is None and seen.submitted == 1


@pytest.mark.parametrize("ending", ["outcome_unknown", "ambiguous_result", "account_changed", "platform_restricted"])
def test_a_picture_flow_does_not_have_is_left_to_the_person(studio, monkeypatch, tmp_path, ending):
    store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path, "premium")
    seen.loses = "outcome_unknown"
    assert views() == "FLOW_OUTCOME_UNKNOWN"
    if ending == "account_changed":
        seen.account = "somebody else"
    else:
        seen.loses = ending
    for _ in range(2):
        assert views() == "IMAGE_OUTCOME_UNKNOWN" and seen.submitted == 1
    held = _turnaround(store, key)
    assert ending.upper() in held["asked"]["reason"] and "再次计费" in held["problem"]
    seen.loses = None
    single_asset.consent(store, key, _lost(store, key))
    assert views() is None and seen.submitted == 2


def test_flow_finds_the_picture_under_the_project_of_the_job(studio, monkeypatch, tmp_path):
    from core_daemon import projects

    store, _ = studio
    mine, other = (projects.create_project(store, name=name)["id"] for name in ("Mine", "Other"))
    with projects.use_project(mine):
        store, key, seen, views = _flow_job(studio, monkeypatch, tmp_path)
    seen.loses = "download_unavailable"
    with projects.use_project(other):  # the agent works in another project than the job
        assert views() == "FLOW_DOWNLOAD_UNAVAILABLE"
    assert _turnaround(store, key)["asked"]["project"] == mine
    seen.loses = None
    projects.move_items(store, other, "single_asset", [key])  # it stays findable where it was asked for
    with projects.use_project(other):
        assert views() is None and seen.submitted == 1


def test_the_whole_answer_of_the_provider_is_kept(studio, monkeypatch):
    store, config = studio
    key = single_asset.create(store, config)["id"]
    words = "the picture size is explained first. " * 20 + "account suspended"
    channel(monkeypatch, [turned_down(Problem(403, words)), TimeoutError(words)])
    for _ in range(2):
        with pytest.raises(Problem, match="account suspended"):
            single_asset.run(store, "asset_views", key, {"generate": True})
    assert "account suspended" in _turnaround(store, key)["problem"]


def test_a_missing_review_stops_delivery_and_is_repeated_without_a_preview(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, _ = studio
    # The first reply has the wrong proof code, so it is no review. The second attempt fails too, the third one works.
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (
        _score(9, proof="111111"), _score(9, proof="222222"), _score(8, defects=())))
    review = {"Panel": "checked against the concept"}
    first = preview(1)
    assert first["revisions"][0]["check"]["review"]["available"] is False
    assert first["suggestedStep"] == "review_and_deliver" and len(calls) == 1
    shown = recent(store)[0]
    assert "校验码" in shown["waitingFor"] and "第 1 版" in shown["waitingFor"]
    with pytest.raises(Problem, match="no independent review.*Stop and tell the user.*without a preview") as refused:
        single_asset.run(store, "asset_deliver", key, {"review": review})
    assert refused.value.status == 409 and refused.value.code == "REVIEW_UNAVAILABLE" and len(calls) == 2
    done = single_asset.run(store, "asset_deliver", key, {"review": review})
    assert done["stage"] == "completed" and done["usage"]["previews"] == 1 and len(calls) == 3
    assert done["delivery"]["modelReview"]["shape"] == 8 and recent(store)[0]["waitingFor"] is None


def test_a_worse_preview_does_not_hide_the_revision_that_waits_for_its_review(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon.single_review import recent

    store, _ = studio
    _, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0, 80.0, 80.0, 80.0), (
        _score(9, proof="111111"), _score(8, defects=())))
    for number in range(1, 5):
        hint = _hint(store, key, tmp_path, f"import bpy  # {number}")
    assert "Revision 1 matches the drawings and lacks only its independent review" in hint and "revision:1" in hint
    state = single_asset.run(store, "asset_status", key, {})
    assert state["selectedRevision"] == 4 and state["suggestedStep"] == "review_and_deliver"
    assert state["awaitsReview"]["revision"] == 1 and "第 1 版" in recent(store)[0]["waitingFor"]
    res = asyncio.run(create_compact_mcp(store).call_tool("model_3d", {"action": "asset_status", "job_id": key}))
    assert "revision:1" in json.loads((res[0] if isinstance(res, tuple) else res)[0].text)["nextHint"]
    with pytest.raises(Problem, match="Revision 1 matches the drawings.*revision:1"):
        single_asset.run(store, "asset_deliver", key, {"review": {"Panel": "checked"}})
    record = store.exports / "single_assets" / key / "job.json"
    whole = record.read_text("utf8")
    faulty = json.loads(whole)
    faulty["revisions"][3]["check"]["blockers"] = ["Open edges"]
    record.write_text(json.dumps(faulty), "utf8")
    with pytest.raises(Problem, match="Correct the failed checks.*Revision 1 matches the drawings.*revision:1") as refused:
        single_asset.run(store, "asset_deliver", key, {"review": {"Panel": "checked"}})
    assert refused.value.extra["blockers"] == ["Open edges"]
    record.write_text(whole, "utf8")
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    assert "第 1 版" in jobs.get_job(store, key)["error"]
    _agent(monkeypatch, (lambda: single_asset.run(store, "asset_deliver", key, {
        "review": {"Panel": "checked"}, "revision": 1}),))
    assert jobs.retry_job(store, key, run_async=False)["stage"] == "completed" and len(calls) == 2


def test_joints_are_declared_again_although_the_review_could_not_run(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0, 80.0, 80.0, 80.0), (
        _score(9, proof="111111"), _score(8, defects=())))
    clear = {"ready": True, "status": "ready", "warnings": [], "joints": []}
    colliding = {"ready": False, "status": "ready", "warnings": [], "joints": [
        {"name": "Panel", "type": "hinge", "verified": True, "range": [0, 10], "declaredRange": [0, 90],
         "hits": [{"with": "Body", "from": 10}]}]}
    monkeypatch.setattr(single_asset, "_motion", lambda *a: dict(colliding))
    state = preview(1)
    assert state["suggestedStep"] == "declare_joints" and state["jointsOnlyRevisions"] == [1]
    for number in range(2, 5):
        state = preview(number)
    assert state["suggestedStep"] == "declare_joints"  # free, although the previews are used up
    monkeypatch.setattr(single_asset, "_motion", lambda *a: dict(clear))
    state = single_asset.run(store, "asset_preview", key, {"revision": 1, "joints": {}})
    assert state["awaitsReview"]["revision"] == 1 and state["suggestedStep"] == "review_and_deliver"
    done = single_asset.run(store, "asset_deliver", key, {"review": {"Panel": "checked"}})
    assert done["stage"] == "completed"


def test_a_repeated_review_can_fail_the_revision(studio, monkeypatch, tmp_path):
    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(9, proof="111111"), _score(3)))
    preview(1)
    with pytest.raises(Problem, match="shape 3/10"):
        single_asset.run(store, "asset_deliver", key, {"review": {"Panel": "checked"}})
    assert len(calls) == 2 and single_asset.run(store, "asset_status", key, {})["suggestedStep"] == "asset_preview"


def test_the_hint_for_a_missing_review_does_not_make_the_agent_the_reviewer(studio, monkeypatch, tmp_path):
    store, _ = studio
    _, key, _ = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(9, proof="111111"),))
    hint = _hint(store, key, tmp_path)
    assert "nothing is delivered without it" in hint and "asset_deliver" in hint and "tell the user" in hint
    assert "yourself" not in hint


def test_the_person_can_deliver_an_unreviewed_revision_and_the_reason_is_kept(studio, monkeypatch, tmp_path):
    from core_daemon.single_review import recent

    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(9, proof="111111"),))
    preview(1)
    state = single_asset.accept(store, key, 1)
    # Their decision replaces the review, so no other model call is made.
    assert state["stage"] == "completed" and len(calls) == 1
    assert state["accepted"]["below"] == ["review"] and "校验码" in state["accepted"]["belowReview"]["reason"]
    assert state["review"]["Panel"].startswith("Accepted by the user without an independent review, not reviewed")
    assert any("did not run" in w and "accepted this revision without it" in w for w in state["delivery"]["warnings"])
    assert recent(store)[0]["acceptedBelow"] == ["review"]


def _agent(monkeypatch, acts=()):
    """An agent program that does what `acts` say, one per start. Returns the instructions it was given."""
    import sys

    from core_daemon import agent_model_jobs as jobs

    monkeypatch.setattr(jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None)
    monkeypatch.setattr(agent_cli, "_which_cli", lambda name: sys.executable if name == "claude" else None)
    told, acts = [], iter(acts)

    def command(store, cli_name, cli_exe, instruction, directory, url, token):
        told.append(instruction)
        next(acts, lambda: None)()
        return [sys.executable, "-c", "pass"], {}, None

    monkeypatch.setattr(jobs, "_build_cli_command", command)
    return told


def test_a_retry_goes_on_at_the_drawings_when_a_channel_was_added(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    held = {}

    def draw():
        try:
            single_asset.run(store, "asset_views", held["key"], {"generate": True})
        except Problem as exc:
            held["refused"] = exc.code

    real = single_asset.create

    def create(*a, **k):
        data = real(*a, **k)
        held["key"] = data["id"]
        return data

    monkeypatch.setattr(single_asset, "create", create)
    told = _agent(monkeypatch, (draw, draw))
    first = jobs.start_job(store, ref_image_path=config["reference"], single_quality="premium", run_async=False)
    # The person reads what is missing, not that a program ended early.
    assert first["stage"] == "failed" and held["refused"] == "IMAGE_GEN_NOT_CONFIGURED" and "AI 渠道" in first["error"]
    assert "skip" not in told[0] and "Nothing is modelled without the drawings" in told[0]
    channel(monkeypatch, [_sheet(tmp_path / "drawn.png")])
    again = jobs.retry_job(store, first["id"], run_async=False)
    assert again["singleAssetId"] == first["singleAssetId"] and again["singleQuality"] == "premium"
    state = single_asset.run(store, "asset_status", first["singleAssetId"], {})
    assert state["turnaround"]["status"] == "ready" and state["quality"] == "premium"
    assert len(list((store.exports / "single_assets").glob("sa_*"))) == 1


def _draws(store, key):
    def draw():
        try:
            single_asset.run(store, "asset_views", key, {"generate": True})
        except Problem:
            pass

    return draw


def test_one_retry_draws_again_after_the_app_closed_while_it_was_drawing(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon.single_review import recent

    store, config = studio
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    asked = channel(monkeypatch, [KeyboardInterrupt(), _sheet(tmp_path / "drawn.png")])
    with pytest.raises(KeyboardInterrupt):
        single_asset.run(store, "asset_views", key, {"generate": True})
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    (store.exports / "single_assets" / key / "active").write_text(str(ended.pid), "ascii")  # nobody took the lock away
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    # The panel and the task both say it before anybody retries.
    assert "再次计费" in recent(store)[0]["waitingFor"] and "再次计费" in jobs.get_job(store, key)["error"]
    _agent(monkeypatch, (_draws(store, key),))
    assert jobs.retry_job(store, key, run_async=False)["singleAssetId"] == key
    assert len(asked) == 2 and _turnaround(store, key)["status"] == "ready"


@pytest.mark.parametrize("changed", ["cancelled", "language"])
def test_the_retry_of_a_task_agrees_to_the_request_it_told_about(studio, monkeypatch, tmp_path, changed):
    from core_daemon import agent_model_jobs as jobs
    from core_daemon.i18n import use_locale

    store, config = studio
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    asked = channel(monkeypatch, [TimeoutError("read timed out"), _sheet(tmp_path / "drawn.png")])
    draw = _draws(store, key)

    def draw_and_stop():
        draw()
        if changed == "cancelled":
            [running] = [job for job in jobs.list_jobs(store) if job["stage"] == "queued"]
            jobs.cancel_job(store, running["id"])

    _agent(monkeypatch, (draw_and_stop, draw))
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    first = jobs.retry_job(store, key, run_async=False)
    assert first["stage"] == ("cancelled" if changed == "cancelled" else "failed") and len(asked) == 1
    with use_locale("de" if changed == "language" else "zh-CN"):
        shown = jobs.get_job(store, first["id"])
        assert "read timed out" in shown["error"] and shown["lostPicture"] == _lost(store, key)
        jobs.retry_job(store, first["id"], run_async=False)
    assert len(asked) == 2 and _turnaround(store, key)["status"] == "ready"
    # The older task has nothing to say about it any more.
    assert "read timed out" not in (jobs.get_job(store, first["id"])["error"] or "")


def test_a_retry_repeats_only_the_missing_review(studio, monkeypatch, tmp_path):
    from core_daemon import agent_model_jobs as jobs

    store, _ = studio
    preview, key, calls = _reviewed_job(studio, monkeypatch, tmp_path, (95.0,), (_score(9, proof="111111"), _score(8)))
    preview(1)
    monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
    assert "校验码" in jobs.get_job(store, key)["error"]
    told = _agent(monkeypatch, (lambda: single_asset.run(store, "asset_deliver", key, {"review": {"Panel": "checked"}}),))
    done = jobs.retry_job(store, key, run_async=False)
    assert key in told[0] and done["stage"] == "completed" and len(calls) == 2
    # A finished job starts again from the picture.
    assert jobs.retry_job(store, key, run_async=False)["singleAssetId"] != key


def test_two_agents_do_not_work_on_one_job(studio, monkeypatch):
    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    key = single_asset.create(store, config)["id"]
    with pytest.raises(Problem, match="仍在运行中"):  # its agent was active a moment ago
        jobs.retry_job(store, key, run_async=False)


def test_a_second_retry_is_refused_while_an_agent_works_on_the_job(studio, monkeypatch):
    import threading

    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    working, finish = threading.Event(), threading.Event()

    def work():
        working.set()
        assert finish.wait(60)

    _agent(monkeypatch, (lambda: None, work))
    first = jobs.start_job(store, ref_image_path=config["reference"], single_quality="quick", run_async=False)
    assert first["stage"] == "failed"
    again = jobs.retry_job(store, first["id"])
    try:
        assert working.wait(60) and again["id"] != first["id"]
        # The older task and the concept job itself look finished, and both belong to the job that is being worked on.
        for older in (first["id"], first["singleAssetId"]):
            monkeypatch.setattr(jobs, "MCP_IDLE_TIMEOUT_SECONDS", -1)
            assert jobs.get_job(store, older)["stage"] == "failed"
            with pytest.raises(Problem, match="仍在运行中"):
                jobs.retry_job(store, older, run_async=False)
    finally:
        finish.set()
        for thread in threading.enumerate():
            if thread.name == f"agent-model-{again['id']}":
                thread.join(60)


def test_waiting_for_the_person_is_not_taken_from_the_time_budget(studio, monkeypatch):
    import os

    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    key = single_asset.create(store, dict(config, quality="quick"))["id"]
    record = store.exports / "single_assets" / key / "job.json"
    state = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps({**state, "createdAt": time.time() - 5000}), encoding="utf-8")
    os.utime(record, (time.time() - 4900,) * 2)  # the agent stopped after 100 seconds
    assert single_asset.run(store, "asset_status", key, {})["remainingSeconds"] == 0
    left = []
    _agent(monkeypatch, (lambda: left.append(single_asset.run(store, "asset_status", key, {})["remainingSeconds"]),))
    jobs.retry_job(store, key, run_async=False)
    assert 150 < left[0] <= 200


@pytest.mark.parametrize("code, first", [(1, "Invalid API key"), (0, "没有可用的生图渠道")])
def test_an_agent_that_failed_itself_is_named_before_the_missing_channel(studio, monkeypatch, code, first):
    import sys

    from core_daemon import agent_model_jobs as jobs

    store, config = studio
    _agent(monkeypatch)
    monkeypatch.setattr(jobs, "_build_cli_command", lambda *a: (
        [sys.executable, "-c", f"print('Invalid API key. Please run /login'); raise SystemExit({code})"], {}, None))
    error = jobs.start_job(store, ref_image_path=config["reference"], single_quality="quick", run_async=False)["error"]
    assert "没有可用的生图渠道" in error
    # One that ended normally stopped for the missing channel, and that is all there is to say.
    assert ("Invalid API key" in error) is bool(code)
    assert min((error.index(text), text) for text in ("Invalid API key", "没有可用的生图渠道") if text in error)[1] == first
