"""The MCP tools: their names and envelope, what each caller sees, the transport, and the Blender session behind model_3d."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from core_daemon import ui_vector
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO, SCHEMA_VERSION, create_compact_mcp
from core_daemon.presets import store as preset_store
from core_daemon.store import Store
from core_daemon.vfx import api as effects, schema
from joint_fixtures import box, write_glb
from scene_fixtures import effect, scene
from sound_designs import PLATE
from vfx_designs import planned, synthetic

TOOLS = ["assets", "character_assembly", "frame_notes", "model_3d", "motion", "scene", "sfx", "studio_info", "ui", "vfx"]


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def call(store: Store):
    server = create_compact_mcp(store)

    def use(tool: str, action: str, **args) -> dict:
        res = asyncio.run(server.call_tool(tool, {"action": action, **args}))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
    return use


def test_compact_mcp_schema_stability_and_token_budget(store: Store):
    server = create_compact_mcp(store)
    listed = asyncio.run(server.list_tools())
    # `workflow` is the surface of clients the user connects (tests/backend/agents/test_mcp_workshop_entry.py); the rest are the
    # tools of the agents the app starts, which this budget is about.
    assert "workflow" in {t.name for t in listed}
    tools = [t for t in listed if t.name != "workflow"]
    assert sorted(t.name for t in tools) == TOOLS

    def tokens(value) -> int:
        return len(json.dumps(value, ensure_ascii=False)) // 4

    def dump(tool) -> dict:
        return {"name": tool.name, "description": tool.description, "inputSchema": tool.inputSchema}

    assert tokens([dump(t) for t in tools]) <= 8000

    # `provider_browser` is only listed for a task on a model website. The rules for one tool hold for it as well.
    website = MCP_CLIENT_INFO.set({"mcp": True, "appRun": True, "scope": "website"})
    try:
        tools += asyncio.run(server.list_tools())
    finally:
        MCP_CLIENT_INFO.reset(website)
    assert [t.name for t in tools[len(TOOLS):]] == ["provider_browser"]

    for t in tools:
        # Not every client follows references, so each tool has a flat schema with an `action` enum.
        assert '"$defs"' not in json.dumps(t.inputSchema) and '"definitions"' not in json.dumps(t.inputSchema), t.name
        assert len(t.inputSchema["properties"]["action"]["enum"]) >= 3, t.name
        # studio_info hands out every skill.
        assert t.name == "studio_info" or "Skill:" in t.description or "Skills:" in t.description, f"{t.name} must name its skill"

    uris = {str(r.uri) for r in asyncio.run(server.list_resources())}
    assert {"assetstudio://guide", "assetstudio://catalog/summary"} <= uris

    ceilings = {"model_3d": (650, 1150), "motion": (500, 980)}  # the description, and the tool with its parameters
    sizes = {t.name: (len(t.description) // 4, tokens(dump(t))) for t in tools}
    too_large = {name: size for name, size in sizes.items() if any(a > b for a, b in zip(size, ceilings.get(name, (400, 820))))}
    assert too_large == {}


def test_a_scoped_run_sees_and_reaches_only_its_tools(store: Store):
    server = create_compact_mcp(store)
    token = MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "model_3d"})
    try:
        # A workshop scope has its own tool and the shared ones. Shared media needs a live workshop turn.
        assert {t.name for t in asyncio.run(server.list_tools())} == {"model_3d", "assets", "studio_info"}
        blocked = asyncio.run(server._tool_manager.get_tool("sfx").fn(action="list"))
        assert blocked["ok"] is False and blocked["error"]["code"] == "TOOL_OUT_OF_SCOPE"
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_compact_mcp_domain_actions_and_envelope(call, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(effects, "planned", lambda *a, **k: planned("lightning"))  # no configured external planner

    def data(*args, **options) -> dict:
        res = call(*args, **options)
        assert res["ok"] is True, res
        return res["data"]

    def refusal(*args, **options) -> dict:
        res = call(*args, **options)
        assert res["ok"] is False, res
        return res["error"]

    overview = call("studio_info", "overview")
    assert overview["schemaVersion"] == SCHEMA_VERSION and len(overview["data"]["domains"]) == len(TOOLS)

    # What ships with the app is listed; the cloud catalogue is empty when nobody is signed in, and says so when asked for.
    ships = [e["slug"] for e in preset_store.bundled("vfx").values()]
    presets = data("vfx", "list_presets", limit=5, offset=0)
    assert presets["total"] == len(ships) and presets["hasMore"] is False and [r["id"] for r in presets["items"]] == ships[:5]
    assert refusal("vfx", "unlock_preset", preset_id=ships[0])["details"]["code"] == "NOTHING_TO_UNLOCK"
    assert refusal("vfx", "unlock_preset", preset_id="nonexistent_vfx_xyz")["details"]["code"] == "AUTH_REQUIRED"
    assert refusal("vfx", "add_to_scene", preset_id="rune")["details"]["code"] == "AUTH_REQUIRED"

    # vfx.plan returns a design that add_to_scene takes as it is.
    plan = data("vfx", "plan", prompt="炽热陨石坠落")
    assert plan["texturesToDraw"] == {} and schema.validate(plan["spec"]["graph"]) == synthetic("lightning")["graph"]

    made, = data("sfx", "save", name="Tray", category="sfx", params={"design": PLATE})["audio"]
    assert [row["id"] for row in data("sfx", "list")["items"]] == [made["id"]]
    assert "waveform" not in made  # a large array of numbers only costs the agent tokens

    assert refusal("scene", "export", params={"target": "blender", "format": "package", "scene": scene()})["details"]["code"] == "SCENE_FORMAT"
    bundle = data("scene", "export", name="Boss_Fight_Test", params={"target": "godot", "scene": scene(items=[effect("light1", "lightning")])})
    assert bundle["counts"] == {"models": 0, "vfx": 1, "audio": 0, "interfaces": 0, "shots": 1}
    assert "Boss_Fight_Test" in bundle["path"] and Path(bundle["open"]).is_file()

    saved = data("scene", "save", name="Demo Battle", params={"scene": scene()})["scene"]
    assert [s["id"] for s in data("scene", "list_saved")["items"]] == [saved["id"]]
    data("scene", "delete", scene_id=saved["id"])
    assert data("scene", "list_saved")["total"] == 0

    missing = refusal("assets", "get", asset_id="nonexistent_asset_xyz")
    assert missing["code"].startswith("HTTP_") or missing["code"] == "INVALID_ARGUMENT"
    picture = tmp_path / "not_an_image.png"
    picture.write_bytes(b"definitely not a png")
    review = refusal("studio_info", "request_review", command={"title": "Check", "images": [{"path": str(picture), "label": "bad"}]})
    assert "Invalid review image" in review["message"]


def test_frame_notes_of_one_workshop_are_out_of_reach_of_another(call):
    for frame, comment, scope in ((24, "增强星环亮度", "vfx"), (12, "调整镜头高度", "scene")):
        assert call("frame_notes", "add", frame=frame, comment=comment, scope=scope)["ok"] is True
    note, = call("frame_notes", "list", scope="scene")["data"]["notes"]
    assert call("frame_notes", "update_progress", note_id=note["id"], status="resolved", scope="vfx")["ok"] is False
    assert call("frame_notes", "delete", note_id=note["id"], scope="vfx")["ok"] is False
    assert [n["status"] for n in call("frame_notes", "list", scope="scene")["data"]["notes"]] == ["open"]
    assert [n["comment"] for n in call("frame_notes", "list", scope="vfx")["data"]["notes"]] == ["增强星环亮度"]


def test_ui_documents_and_edits_over_mcp(call, store: Store, monkeypatch):
    def data(action: str, **args) -> dict:
        res = call("ui", action, **args)
        assert res["ok"] is True, res
        return res["data"]

    listed = data("projects")
    assert (listed["projects"], {example["id"] for example in listed["examples"]}) == ([], {row["id"] for row in ui_vector.examples()})
    assert call("ui", "create_project", project_name="No size")["ok"] is False
    first = data("create_project", project_name="星穹战纪战斗UI", game_tag="星穹战纪", size=[1280, 720])["projectId"]
    copy = data("duplicate_project", project_id=first, project_name="星穹战纪DLC")
    assert (copy["name"], copy["totalProjects"]) == ("星穹战纪DLC", 2)
    assert data("delete_project", project_id=copy["projectId"])["totalProjects"] == 1
    assert data("switch_project", project_id=first)["projectId"] == first == data("projects")["activeProjectId"]

    badge = {"id": "badge", "type": "text", "width": "hug", "height": "hug", "text": "MCP LIVE", "style": "body"}
    done = data("edit", operations=[
        {"on": "colors", "op": "set", "name": "accent", "value": "#38BDF8"},
        {"on": "node", "op": "add", "artboardId": "screen", "parent": "root", "node": badge},
        {"on": "node", "op": "set", "artboardId": "screen", "id": "badge", "fields": {"text": "MCP UPDATED", "color": "$accent"}},
        {"on": "artboard", "op": "duplicate", "artboardId": "screen"},
    ])
    assert len(done["applied"]) == 4 and [board["id"] for board in done["artboards"]] == ["screen", done["applied"][3]["id"]]
    shown = data("get", artboard_id="screen")
    assert shown["artboard"]["root"]["children"] == [{**badge, "text": "MCP UPDATED", "color": "$accent"}] and shown["colors"]["accent"] == "#38BDF8"
    # An operation has one spelling, and what is wrong is told with its place.
    for wrong in ({"on": "node", "op": "update", "id": "badge"}, {"on": "node", "op": "set", "artboard_id": "screen", "id": "badge", "fields": {}}):
        assert call("ui", "edit", operations=[wrong])["ok"] is False, wrong
    refused = call("ui", "edit", operations=[{"on": "node", "op": "set", "artboardId": "screen", "id": "badge", "fields": {"color": "$gold"}}])
    assert refused["ok"] is False and "artboards.screen.badge.color" in json.dumps(refused)
    undone = data("undo")
    assert len(undone["artboards"]) == 1 and undone["canRedo"] is True
    assert len(data("redo")["artboards"]) == 2
    path = Path(data("export", export_format="json")["path"])
    assert json.loads(path.read_text(encoding="utf-8")) == ui_vector.load_document(store)
    assert Path(data("export", export_format="unity")["path"]).suffix == ".zip"

    def disconnected(*_args, **_options):
        raise RuntimeError("ui bridge disconnected")

    monkeypatch.setattr(store, "submit", disconnected)  # the document is saved, the open window does not know
    assert "ui bridge disconnected" in data("rename_project", project_id=first, project_name="HUD")["syncWarning"]


def test_mcp_streamable_http_end_to_end_and_activity_log(store: Store):
    token = "test-secret-token-123"
    api = {"Authorization": f"Bearer {token}"}
    mcp = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    with TestClient(create_app(store, token), base_url="http://127.0.0.1:4178") as client:
        def post(url: str, method: str, params: dict | None = None, *, session: dict | None = None, **more):
            return client.post(url, headers={**mcp, **(session or {}), **more},
                               json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})

        def result(resp) -> dict:
            assert resp.status_code == 200, resp.text
            return json.loads(next((line[6:] for line in resp.text.splitlines() if line.startswith("data: ")), resp.text))["result"]

        def connect(url: str, name: str = "pytest-mcp-client", version: str = "1.0") -> tuple[dict, str]:
            """The session of a client and the instructions it gets."""
            resp = post(url, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": name, "version": version}})
            session = {"Mcp-Session-Id": resp.headers["mcp-session-id"]}
            ready = client.post(url, headers={**mcp, **session}, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            assert ready.status_code in (200, 202)
            return session, result(resp)["instructions"]

        assert client.get("/health").json()["mcp"]["transport"] == "streamable-http"
        # A client the user connects sees the workshops' input-box entry only, in the app's own window as over MCP.
        info = client.get("/mcp/info", headers=api).json()
        assert info["toolCount"] == 1 and [t["name"] for t in info["tools"]] == ["workflow"]
        assert info["endpoint"].endswith("/mcp") and "claudeCode" in info["configs"]
        session, instructions = connect("/mcp")
        assert "workflow(action='list')" in instructions
        assert [t["name"] for t in result(post("/mcp", "tools/list", session=session))["tools"]] == ["workflow"]
        overview = {"name": "studio_info", "arguments": {"action": "overview"}}
        assert result(post("/mcp", "tools/call", overview, session=session))["isError"] is True
        assert result(post("/mcp", "resources/list", session=session))["resources"] == []
        # A web page elsewhere may not reach it.
        assert post("/mcp", "initialize", Origin="https://evil.example.com").status_code == 403

        # An agent the app started has the workshops' own tools.
        app_url = programs.resolve_mcp_connection(store, scope="all")[0].replace("http://127.0.0.1:4178", "")
        session, instructions = connect(app_url)
        assert "10 tools" in instructions
        assert sorted(t["name"] for t in result(post(app_url, "tools/list", session=session))["tools"]) == TOOLS
        inner = json.loads(result(post(app_url, "tools/call", overview, session=session))["content"][0]["text"])
        assert inner["ok"] is True and inner["tool"] == "studio_info"

        connect("/mcp?scope=motion", "antigravity", "1.9.0")
        activity = client.get("/mcp/activity", headers=api).json()
        assert activity["totalCalls"] >= 1
        assert (activity["items"][0]["tool"], activity["items"][0]["action"]) == ("studio_info", "overview")
        assert ("Antigravity", "1.9.0", "motion", True) in {(c["name"], c["version"], c["scope"], c["active"]) for c in activity["clients"]}


# --- model_3d: the reference sheet and the Blender session -------------------------------


@pytest.fixture()
def sheet(tmp_path: Path) -> Path:
    path = tmp_path / "ref_4view.png"
    image = Image.new("RGB", (800, 600), (246, 248, 252))
    draw = ImageDraw.Draw(image)
    for ox, oy in ((0, 0), (400, 0), (0, 300), (400, 300)):
        draw.polygon([(ox + 60, oy + 150), (ox + 160, oy + 95), (ox + 340, oy + 120), (ox + 340, oy + 185), (ox + 160, oy + 205)], fill=(180, 178, 182))
        draw.rectangle((ox + 120, oy + 125, ox + 300, oy + 175), fill=(198, 128, 48))
        draw.rectangle((ox + 230, oy + 110, ox + 325, oy + 125), fill=(112, 72, 185))
    image.save(path)
    return path


def test_blueprint_analyze_takes_one_spelling_of_its_parameters(call, sheet: Path):
    def analyze(**params) -> dict:
        return call("model_3d", "blueprint_analyze", params={"samples": 17, **params})

    res = analyze(ref_image_path=str(sheet), target_length=3.5, forward_axis="-x", forward_origin=-1.75)
    assert res["ok"] is True and {"cameraAngles", "orthographicConsistency"} <= set(res["data"])
    assert res["data"]["semanticAnchors"]["coordinateFrame"] == {
        "targetLength": 3.5, "forwardAxis": "-x", "forwardOrigin": -1.75, "zOrigin": 0.0}
    other = analyze(ref_image_path=str(sheet), targetLength=9.0, forwardAxis="-x")["data"]["semanticAnchors"]["coordinateFrame"]
    assert (other["targetLength"], other["forwardAxis"]) == (2.0, "+y")
    assert analyze(ref_image_path=str(sheet), forward_axis="+Y")["error"]["code"] == "HTTP_422"
    for wrong in ({"refImagePath": str(sheet)}, {"ref_image_path": r"\\attacker\share\x.png"}):
        assert analyze(**wrong)["ok"] is False, wrong


@pytest.fixture()
def session(call, store: Store, sheet: Path, monkeypatch):
    """`session(op, id, ...)` runs a Blender session action with Blender replaced; `session.requests` is what it was asked."""
    solved = {"ok": True, "isoAzimuthDeg": 38.5, "isoElevationDeg": 29.0, "isoLens": 48.0, "distanceMult": 1.55,
              "baselineIoU": 71.0, "bestIoU": 88.4, "improvementPct": 17.4}
    quadrants = {"iso": (0, 0, 400, 300), "top": (400, 0, 800, 300), "front": (0, 300, 400, 600), "side": (400, 300, 800, 600)}

    def picture(name: str, broken: bool, probe: bool) -> Image.Image:
        if broken:
            image = Image.new("RGB", (400, 300), (246, 248, 252))
            ImageDraw.Draw(image).rectangle((160, 120, 240, 180), fill=(90, 90, 90))
            return image
        with Image.open(sheet) as reference:
            shown = reference.crop(quadrants.get(name, quadrants["side"]))
        return shown.point(lambda v: int(v * 0.85)) if probe else shown  # a probe that comes out too dark

    def answer(_script: Path, args: list, **_options):
        blend, request, reply = map(Path, args[:3])
        asked = json.loads(request.read_text(encoding="utf-8"))
        run.requests.append(asked)
        blend.parent.mkdir(parents=True, exist_ok=True)
        blend.touch()
        captures = {}
        for shot in asked.get("shots") or []:
            path = Path(asked["shots_dir"]) / f"shot_{shot['name']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            picture(shot["name"], blend.parent.name == "broken", asked.get("save_blend") is False).save(path)
            captures[shot["name"]] = str(path)
        meta = {"ok": True, "op": asked["op"], "scene": {"meshCount": 3}, "captures": captures}
        if asked["op"] == "auto_fit":
            meta["autoFit"] = {"ok": True, "mode": "transform", "evalCount": 6, "baselineScore": 70.0, "bestScore": 84.0, "improvement": 14.0}
        if asked.get("base_glb_spec"):
            meta["baseGlbImport"] = {"imported": True, "meshCount": 1, "triangles": 42000, "alignment": {"ran": True, "selectedHeadingDeg": 180.0}}
        if asked.get("silhouette_snap_spec"):
            meta["silhouetteSnap"] = {"applied": True, "deformedObjects": 2, "rigidRiders": 1, "deformedVertices": 120}
        if asked.get("iso_camera_spec"):
            meta["isoCameraFit"] = solved
        if asked.get("triview_proj_spec"):
            meta["triviewProjection"] = {"applied": True, "materialsProjected": 2, "views": ["top", "side", "front"]}
        reply.write_text(json.dumps(meta), encoding="utf-8")

    def run(op: str, session_id: str, **params) -> dict:
        run.requests.clear()
        return call("model_3d", "blender_session", params={"op": op, "session_id": session_id, **params})

    run.requests = []
    run.sheet = {"ref_4view_path": str(sheet)}
    # script_path is only read from an agent job directory.
    script = store.root / "agent_model_jobs" / "am_0123456789ab" / "build.py"
    script.parent.mkdir(parents=True)
    script.write_text("# mock build\n", encoding="utf-8")
    run.script = {"script_path": str(script)}
    base = store.root / "agent_model_jobs" / "am_0123456789ab" / "base.glb"
    write_glb(base, {"Hull": (box((-2, 0, 0), (1, 1, 1)), (0, 0, 0)), "Mast": (box((0, 1, 0), (0.1, 3.5, 0.1)), (0, 1, 0))})
    run.base = {"base_glb_path": str(base)}
    broken = base.with_name("broken.glb")
    broken.write_bytes(b"glTF\x02\x00\x00\x00")
    run.broken = str(broken)
    monkeypatch.setattr("core_daemon.blender.run", answer)
    return run


def test_a_blender_session_checks_its_request(session):
    for op, params, named in (
        ("bogus", {}, "op"),
        ("auto_fit", session.sheet, "transform_groups"),  # parts are named by the caller, never found by guessing
        ("exec", {**session.base, **session.script}, "target_length"),
        ("init", {"base_glb_path": session.broken}, "GLB"),
        ("init", {**session.base, "target_length": 4.2, "forward_axis": "+Y"}, "forward_axis"),
        ("init", {**session.base, "target_length": 4.2, "forward_axis": "prow"}, "forward_axis"),
    ):
        res = session(op, "checks", **params)
        assert res["ok"] is False and named in str(res["error"]) and session.requests == [], (op, params, res)

    assert session("exec", "checks", **session.script, shots=[{"name": "../../../../evil_pwn", "preset": "top"}])["ok"] is True
    assert session.requests[-1]["shots"][0]["name"] == "evil_pwn"
    assert session("init", "checks", **session.base, target_length=4.2, forward_axis="-y", base_auto_align=False)["ok"] is True
    spec = session.requests[-1]["base_glb_spec"]
    assert (spec["forwardAxis"], spec["targetLength"], spec["exportLength"]) == ("-y", 4.2, 4.2)
    # Opened without a new size the model is worked on, and exported, as large as it is: 3.5 m is its longest side.
    assert session("init", "checks", **session.base)["ok"] is True
    spec = session.requests[-1]["base_glb_spec"]
    assert spec["targetLength"] == pytest.approx(3.5) and "exportLength" not in spec
    assert session("silhouette_snap", "checks", **session.sheet, snap_strength=0.8)["ok"] is True
    assert (session.requests[-1]["op"], session.requests[-1]["silhouette_snap_spec"]["strength"]) == ("silhouette_snap", 0.8)
    assert session("fit_iso_camera", "checks", **session.sheet)["ok"] is True
    assert session.requests[-1]["op"] == "fit_iso_camera" and session.requests[-1]["iso_camera_spec"]["bundleNpzPath"]


def test_the_pipeline_fits_captures_probes_and_projects(session):
    res = session("auto_pipeline", "pipe", **session.script, **session.sheet,
                  transform_groups=[{"name": "z", "objects": ["Hull"], "op": "translate", "axis": "z", "min": -0.1, "max": 0.1}],
                  skip_projection="false", bake_export="false", auto_tone_calibrate=True, auto_studio_lighting=True)
    assert res["ok"] is True, res
    fit, capture, probe, final = session.requests
    assert [r["op"] for r in session.requests] == ["auto_fit", "capture", "exec", "exec"]
    assert fit["strip_triview_projection"] is True and capture["strip_triview_projection"] is True
    assert len(fit["silhouette_snap_spec"]["envelopes"]["top"]["halfWidthByU"]) == 64 and fit["iso_camera_spec"]
    # The camera solved in the first stage is the one the later pictures are taken with.
    iso = next(shot for shot in capture["shots"] if shot["name"] == "iso")
    assert (iso["azimuth_deg"], iso["elevation_deg"], iso["lens"], iso["distance_mult"]) == (38.5, 29.0, 48.0, 1.55)
    assert probe["save_blend"] is False and final["save_blend"] is True  # the probe never overwrites the scene
    assert (probe["triview_proj_spec"]["delightStrength"], probe["triview_proj_spec"]["isoWeight"]) == (0.45, 0.16)
    assert "iso" in probe["triview_proj_spec"]["maps"] and probe["studio_lighting"] is not None
    assert len(final["triview_proj_spec"]["liftTopRGB"]) == 3

    data = res["data"]
    assert data["stage1SilhouetteSnap"]["applied"] is True and data["stage1IsoCameraFit"]["bestIoU"] == 88.4
    assert data["studioLightingEstimate"] is not None
    tone = data["stage3ToneCalibration"]
    for view in ("liftTop", "liftSide", "liftFront"):  # the probe was too dark, so every view is lifted
        assert tone["calibratedLifts"][view] > tone["initialLifts"][view], view


def test_the_pipeline_stops_when_the_geometry_does_not_match(session):
    res = session("auto_pipeline", "broken", **session.script, **session.sheet, category="scene_prop", strict_geometry_gate=True)
    assert res["ok"] is True and res["data"]["haltedAtStage"] == 2
    gate = res["data"]["stage2GeometryGate"]
    assert gate["passed"] is False and gate["minGeometryScore"] == 85.0
    assert [r["op"] for r in session.requests] == ["init", "capture"]


def test_the_pipeline_starts_from_a_model_made_elsewhere(session):
    model = {**session.base, **session.sheet, "target_length": 1.0, "bake_export": False}
    res = session("auto_pipeline", "made", **model, skip_projection=True)
    assert res["ok"] is True and res["data"]["stage1BaseGlbImport"]["imported"] is True
    assert [r["op"] for r in session.requests] == ["init", "capture", "exec"]
    spec = session.requests[0]["base_glb_spec"]
    assert Path(spec["baseGlbPath"]) == Path(session.base["base_glb_path"]).resolve()
    assert spec["autoAlign"] is True and spec["dechromePbr"] is False and spec["bundleNpzPath"]
    native = session.requests[2]["native_pbr_spec"]
    assert native["dechrome"] is False and len(native["rgbGain"]) == 3

    # Only the view the model lacks is projected, and its metal is only taken away when asked for.
    assert session("auto_pipeline", "made_top", **model, proj_views="top", base_dechrome_pbr=True)["ok"] is True
    assert [r["op"] for r in session.requests] == ["init", "capture", "exec", "exec"]
    final = session.requests[3]
    assert final["triview_proj_spec"]["viewWeights"] == {"top": 1.0, "side": 0.0, "front": 0.0, "iso": 0.0}
    assert final["native_pbr_spec"]["dechrome"] is True
