"""Contract tests for AssetStudio Compact 11-Domain MCP Server & Streamable HTTP transport."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from core_daemon import agent_cli
from core_daemon.api import create_app
from core_daemon.mcp_compact import SCHEMA_VERSION, create_compact_mcp
from core_daemon.store import Store


def _walk_schema(obj, path=""):
    """Collect any $defs or deep nested schemas to guarantee cross-model flatness."""
    defs = []
    if isinstance(obj, dict):
        if "$defs" in obj or "definitions" in obj:
            defs.append(path or "root")
        for k, v in obj.items():
            defs.extend(_walk_schema(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            defs.extend(_walk_schema(v, f"{path}[{i}]"))
    return defs


def test_compact_mcp_schema_stability_and_token_budget(tmp_path: Path):
    store = Store(tmp_path)
    server = create_compact_mcp(store)
    listed = asyncio.run(server.list_tools())
    # `workflow` is the surface of clients the user connects (tests/backend/test_mcp_workshop_entry.py); the rest are the
    # tools of the agents the app starts, which this budget is about.
    assert "workflow" in {t.name for t in listed}
    tools = [t for t in listed if t.name != "workflow"]
    names = sorted(t.name for t in tools)

    assert names == [
        "assets",
        "character_assembly",
        "frame_notes",
        "model_3d",
        "motion",
        "provider_browser",
        "scene",
        "sfx",
        "studio_info",
        "ui",
        "vfx",
    ]
    assert len(tools) == 11

    schema_dump = json.dumps(
        [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in tools],
        ensure_ascii=False,
    )
    estimated_tokens = len(schema_dump) // 4
    # Must stay well below ~22,000 tokens for 46+ flat tools while giving each tool honest guidance
    assert estimated_tokens <= 8000, f"Schema too large: {estimated_tokens} tokens ({len(schema_dump)} bytes)"

    # Per-tool description floor (no terse bare verb lists) and per-tool ceilings
    per_tool_desc_ceiling = {"model_3d": 650, "motion": 500}
    per_tool_total_ceiling = {"model_3d": 1150, "motion": 980}

    # Every tool must have flat cross-model schema (no $defs / definitions) and an `action` enum
    for t in tools:
        assert not _walk_schema(t.inputSchema), f"Tool {t.name} has nested $defs: {t.inputSchema}"
        props = t.inputSchema.get("properties") or {}
        assert "action" in props, f"Tool {t.name} missing action parameter"
        assert isinstance(props["action"].get("enum"), list) and len(props["action"]["enum"]) >= 3
        desc = t.description or ""
        desc_tokens = len(desc) // 4
        tool_dump = json.dumps({"name": t.name, "description": desc, "inputSchema": t.inputSchema}, ensure_ascii=False)
        tool_tokens = len(tool_dump) // 4
        assert desc_tokens >= 120, f"Tool {t.name} description too terse: {desc_tokens} tokens"
        assert desc_tokens <= per_tool_desc_ceiling.get(t.name, 400), f"Tool {t.name} description too large: {desc_tokens} tokens"
        assert tool_tokens <= per_tool_total_ceiling.get(t.name, 820), f"Tool {t.name} total schema too large: {tool_tokens} tokens"
        assert ("Skill:" in desc or "Skills:" in desc), f"Tool {t.name} description must name its skill"

    # Resources registered for progressive discovery
    resources = asyncio.run(server.list_resources())
    uris = {str(r.uri) for r in resources}
    assert "assetstudio://guide" in uris
    assert "assetstudio://catalog/summary" in uris
    assert "assetstudio://skills/blender-hardsurface" not in uris


def test_compact_mcp_domain_actions_and_envelope(tmp_path: Path, monkeypatch):
    # Exercise the tool contract without invoking a configured external planner.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    from core_daemon import planner
    from vfx_designs import synthetic

    monkeypatch.setattr(planner, "plan_vfx", lambda *a, **k: {"name": "法阵", "kind": "rune", "color": "#7fd0ff", "graph": synthetic("strike")["graph"], "planner": "fixed"})
    store = Store(tmp_path)
    server = create_compact_mcp(store)

    def call(name: str, args: dict):
        res = asyncio.run(server.call_tool(name, args))
        blocks = res[0] if isinstance(res, tuple) else res
        return json.loads(blocks[0].text)

    # 1. studio_info overview
    res = call("studio_info", {"action": "overview"})
    assert res["ok"] is True
    assert res["schemaVersion"] == SCHEMA_VERSION
    assert len(res["data"]["domains"]) == 11

    # 2. vfx list_presets (paginated): the cloud catalogue, which is empty when nobody is signed in
    vfx_res = call("vfx", {"action": "list_presets", "limit": 5, "offset": 0})
    assert vfx_res["ok"] is True
    assert vfx_res["data"]["total"] == 0 and vfx_res["data"]["items"] == []
    assert vfx_res["data"]["hasMore"] is False

    # 3. sfx sound classes + synthesis (summary strips raw waveform array!)
    sfx_c = call("sfx", {"action": "list_classes"})
    assert sfx_c["ok"] is True
    assert "swing" in [c["id"] for c in sfx_c["data"]["classes"]]

    synth = call("sfx", {"action": "synthesize", "sound_class": "swing", "params": {"material": "blade", "weight": "light"}})
    assert synth["ok"] is True
    audio = synth["data"]["audio"]
    assert audio["soundClass"] == "swing" and synth["data"]["roundRobin"] == ["swing_blade_01"]
    assert audio["id"]
    assert "waveform" not in audio  # token-optimized summary strips large float arrays

    # 4. frame_notes scope isolation (vfx vs scene) including update/delete enforcement (H8)
    n_vfx = call("frame_notes", {"action": "add", "frame": 24, "comment": "增强星环亮度", "scope": "vfx"})
    n_scn = call("frame_notes", {"action": "add", "frame": 12, "comment": "调整镜头高度", "scope": "scene"})
    assert n_vfx["ok"] is True and n_scn["ok"] is True
    scn_note_id = n_scn["data"]["note"]["id"]
    # Mismatched scope must NOT mutate or delete the scene note
    bad_upd = call("frame_notes", {"action": "update_progress", "note_id": scn_note_id, "status": "resolved", "scope": "vfx"})
    assert bad_upd["ok"] is False
    bad_del = call("frame_notes", {"action": "delete", "note_id": scn_note_id, "scope": "vfx"})
    assert bad_del["ok"] is False
    vfx_notes = call("frame_notes", {"action": "list", "scope": "vfx"})["data"]["notes"]
    scn_notes = call("frame_notes", {"action": "list", "scope": "scene"})["data"]["notes"]
    assert len(vfx_notes) == 1 and vfx_notes[0]["comment"] == "增强星环亮度"
    assert len(scn_notes) == 1 and scn_notes[0]["status"] == "open"

    # 4b. Finished presets are cloud presets: signed out, vfx lists nothing and refuses to place or unlock one with the
    # preset store's code (tests/backend/test_vfx_library_delivery.py covers the signed-in states).
    listed = call("vfx", {"action": "list_presets"})
    assert listed["ok"] is True and listed["data"]["items"] == []
    unlock_bad = call("vfx", {"action": "unlock_preset", "preset_id": "nonexistent_vfx_xyz"})
    assert unlock_bad["ok"] is False and unlock_bad["error"]["details"]["code"] == "AUTH_REQUIRED"
    placed = call("vfx", {"action": "add_to_scene", "preset_id": "rune"})
    assert placed["ok"] is False and placed["error"]["details"]["code"] == "AUTH_REQUIRED"

    # 4c. vfx.plan returns a valid version-1 graph with layers and nodes (M2)
    plan_res = call("vfx", {"action": "plan", "prompt": "炽热陨石坠落"})
    assert plan_res["ok"] is True
    g = plan_res["data"]["plan"]["graph"]
    assert g["version"] == 1
    if "design" in g:
        from core_daemon.vfx_design import validate
        assert validate(g) == g
        # The planner varies the number of forms with the requested effect.
        assert 1 <= len(g["layers"]) <= 10
        assert [layer["id"] for layer in g["layers"]] == [f"form{i}" for i in range(len(g["layers"]))]
    else:
        assert isinstance(g["layers"], list) and len(g["layers"]) == 3
    assert all(isinstance(layer.get("nodes"), list) and len(layer["nodes"]) > 0 for layer in g["layers"])

    # 4d. scene.export_bundle maps custom name to sceneName & returns both bundleDir/bundlePath
    empty = call("scene", {"action": "export_bundle", "params": {"target": "unity", "actors": [], "items": [], "audioClips": []}})
    assert empty["ok"] is False and empty["error"]["code"] == "HTTP_422"
    exp = call("scene", {"action": "export_bundle", "name": "Boss_Fight_Test",
                         "params": {"target": "unity", "items": [{"id": "light1", "kind": "sparks", "color": "#ffd27f", "graph": synthetic("strike")["graph"]}]}})
    assert exp["ok"] is True
    assert exp["data"]["counts"] == {"models": 0, "vfx": 1, "audio": 0}
    assert "Boss_Fight_Test" in exp["data"]["bundleDir"]
    assert exp["data"]["bundlePath"] == exp["data"]["bundleDir"]

    # 5. scene CRUD
    saved = call("scene", {"action": "save", "name": "Demo Battle", "params": {"scene": {"actors": [], "items": [], "audioClips": []}}})
    assert saved["ok"] is True
    sid = saved["data"]["scene"]["id"]
    listed = call("scene", {"action": "list_saved"})
    assert listed["data"]["total"] == 1
    deleted = call("scene", {"action": "delete", "scene_id": sid})
    assert deleted["ok"] is True

    # 6. UI Vector Studio MCP domain (multi-game projects, templates, themes, batch_design, exports)
    ui_tpls = call("ui", {"action": "list_templates"})
    assert ui_tpls["ok"] is True and len(ui_tpls["data"]["templates"]) == 6
    # Fresh store starts empty; creating a project requires explicit template_id and theme_id.
    ui_bad = call("ui", {"action": "create_project", "project_name": "Missing Template"})
    assert ui_bad["ok"] is False
    ui_p2 = call(
        "ui",
        {
            "action": "create_project",
            "project_name": "星穹战纪战斗UI",
            "game_tag": "星穹战纪",
            "template_id": "apocalypse_suite",
            "theme_id": "cyber_neon",
        },
    )
    assert ui_p2["ok"] is True and ui_p2["data"]["totalProjects"] == 1
    p2_id = ui_p2["data"]["project"]["projectId"]
    ui_list = call("ui", {"action": "list_projects"})
    assert ui_list["ok"] is True and ui_list["data"]["total"] == 1 and ui_list["data"]["activeProjectId"] == p2_id
    ui_dup = call("ui", {"action": "duplicate_project", "project_id": p2_id, "project_name": "星穹战纪DLC"})
    assert ui_dup["ok"] is True and ui_dup["data"]["totalProjects"] == 2
    dup_id = ui_dup["data"]["project"]["projectId"]
    ui_del = call("ui", {"action": "delete_project", "project_id": dup_id})
    assert ui_del["ok"] is True and ui_del["data"]["totalProjects"] == 1
    ui_sw = call("ui", {"action": "switch_project", "project_id": p2_id})
    assert ui_sw["ok"] is True and ui_sw["data"]["activeProjectId"] == p2_id

    ui_batch = call(
        "ui",
        {
            "action": "batch_design",
            "operations": [
                {"op": "set_tokens", "tokens": {"accent": "#38BDF8"}},
                {"op": "add_node", "parentId": "inv_root", "node": {"id": "mcp_badge", "type": "text", "text": "MCP LIVE"}},
                {"op": "update_node", "nodeId": "mcp_badge", "patch": {"text": "MCP UPDATED"}},
                {"op": "duplicate_artboard", "artboardId": "ab_combat_hud"},
            ],
        },
    )
    assert ui_batch["ok"] is True and len(ui_batch["data"]["applied"]) == 4
    assert ui_batch["data"]["summary"]["artboardCount"] == 5
    dup_ab_id = ui_batch["data"]["applied"][3]["artboardId"]
    ui_del_ab = call("ui", {"action": "batch_design", "operations": [{"op": "delete_artboard", "artboardId": dup_ab_id}]})
    assert ui_del_ab["ok"] is True and ui_del_ab["data"]["summary"]["artboardCount"] == 4
    # Undo restores the deleted 5th artboard; Redo removes it again
    ui_undo = call("ui", {"action": "undo"})
    assert ui_undo["ok"] is True and ui_undo["data"]["summary"]["artboardCount"] == 5 and ui_undo["data"]["canRedo"] is True
    ui_redo = call("ui", {"action": "redo"})
    assert ui_redo["ok"] is True and ui_redo["data"]["summary"]["artboardCount"] == 4
    for fmt, marker in (
        ("svg", "<svg"),
        ("ue5", "unreal.WidgetBlueprintFactory"),
        ("unity", "UnityEngine.UIElements"),
        ("godot", "[gd_scene format=3]"),
        ("json", "apocalypse_suite"),
    ):
        ui_exp = call("ui", {"action": "export", "export_format": fmt, "artboard_id": "ab_inventory"})
        assert ui_exp["ok"] is True, f"UI export failed for {fmt}: {ui_exp}"
        exp_path = Path(ui_exp["data"]["path"])
        assert exp_path.is_file()
        assert marker in exp_path.read_text(encoding="utf-8"), f"Missing marker {marker} in {fmt} export"

    # 7. Error envelope is structured and safe
    err = call("assets", {"action": "get", "asset_id": "nonexistent_asset_xyz"})
    assert err["ok"] is False
    assert err["error"]["code"].startswith("HTTP_") or err["error"]["code"] == "INVALID_ARGUMENT"


def test_mcp_streamable_http_end_to_end_and_activity_log(tmp_path: Path):
    store = Store(tmp_path)
    token = "test-secret-token-123"
    app = create_app(store, token)
    headers_api = {"Authorization": f"Bearer {token}"}
    mcp_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        # 1. Health advertises streamable-http /mcp
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["mcp"]["transport"] == "streamable-http"

        # 2. /mcp/info returns compact metadata & client configs
        info = client.get("/mcp/info", headers=headers_api)
        assert info.status_code == 200
        info_data = info.json()
        # A client the user connects sees the workshops' input-box entry only.
        assert info_data["toolCount"] == 1 and [t["name"] for t in info_data["tools"]] == ["workflow"]
        assert info_data["endpoint"].endswith("/mcp")
        assert "claudeCode" in info_data["configs"]

        # 3. Cross-origin browser request to /mcp is blocked (403)
        evil = client.post(
            "/mcp",
            headers={**mcp_headers, "Origin": "https://evil.example.com"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert evil.status_code == 403

        def rpc(url: str, headers: dict, body: dict) -> dict:
            resp = client.post(url, headers=headers, json=body)
            assert resp.status_code == 200, resp.text
            if resp.headers.get("content-type", "").startswith("text/event-stream"):
                for line in resp.text.splitlines():
                    if line.startswith("data: "):
                        return json.loads(line[6:])
                raise AssertionError(resp.text)
            return resp.json()

        def session(url: str) -> tuple[dict, dict]:
            """4. Initialize handshake; returns the session headers and the initialize result."""
            init_resp = client.post(url, headers=mcp_headers, json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                           "clientInfo": {"name": "pytest-mcp-client", "version": "1.0"}},
            })
            assert init_resp.status_code == 200, init_resp.text
            session_id = init_resp.headers.get("mcp-session-id")
            assert session_id, f"Missing mcp-session-id header: {dict(init_resp.headers)}"
            init = None
            for line in init_resp.text.splitlines():
                if line.startswith("data: "):
                    init = json.loads(line[6:])
            init = init or init_resp.json()
            sess_headers = {**mcp_headers, "Mcp-Session-Id": session_id}
            notif = client.post(url, headers=sess_headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            assert notif.status_code in (200, 202)
            return sess_headers, init["result"]

        # 5. A client the user connects: only the workflow entry, no internal tools or resources.
        public, init = session("/mcp")
        assert "workflow(action='list')" in init["instructions"]
        listed = rpc("/mcp", public, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert [t["name"] for t in listed["result"]["tools"]] == ["workflow"]
        refused = rpc("/mcp", public, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                       "params": {"name": "studio_info", "arguments": {"action": "overview"}}})
        assert refused["result"]["isError"] is True
        assert rpc("/mcp", public, {"jsonrpc": "2.0", "id": 4, "method": "resources/list", "params": {}})["result"]["resources"] == []

        # 6. An agent the app started: the workshops' own tools over Streamable HTTP.
        app_url = agent_cli.resolve_mcp_connection(store, mcp_port=4178)[0].replace("http://127.0.0.1:4178", "")
        internal, init = session(app_url)
        assert "11 tools" in init["instructions"]
        listed = rpc(app_url, internal, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert len(listed["result"]["tools"]) == 11 and "workflow" not in {t["name"] for t in listed["result"]["tools"]}
        call_payload = rpc(app_url, internal, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                               "params": {"name": "studio_info", "arguments": {"action": "overview"}}})
        inner = json.loads(call_payload["result"]["content"][0]["text"])
        assert inner["ok"] is True
        assert inner["tool"] == "studio_info"

        # 7. Activity log captured the Streamable HTTP call!
        act = client.get("/mcp/activity", headers=headers_api)
        assert act.status_code == 200
        act_data = act.json()
        assert act_data["totalCalls"] >= 1
        assert act_data["items"][0]["tool"] == "studio_info"
        assert act_data["items"][0]["action"] == "overview"

def test_blender_session_autofit_and_auto_pipeline_contracts(tmp_path: Path, monkeypatch):
    """Verify MCP contracts & security gates for blueprint_analyze, auto_fit, and 3-stage auto_pipeline."""
    from PIL import Image, ImageDraw
    from core_daemon import production

    store = Store(tmp_path / "store_pipe")
    mcp = create_compact_mcp(store)

    async def _call_tool_json(server, name: str, args: dict):
        res = await server.call_tool(name, args)
        blocks = res[0] if isinstance(res, tuple) else res
        return json.loads(blocks[0].text)

    # Create mock 4-view reference blueprint
    ref_p = tmp_path / "ref_4view.png"
    im = Image.new("RGB", (800, 600), (246, 248, 252))
    draw = ImageDraw.Draw(im)
    for ox, oy in ((0, 0), (400, 0), (0, 300), (400, 300)):
        draw.polygon([(ox + 60, oy + 150), (ox + 160, oy + 95), (ox + 340, oy + 120), (ox + 340, oy + 185), (ox + 160, oy + 205)], fill=(180, 178, 182))
        draw.rectangle((ox + 120, oy + 125, ox + 300, oy + 175), fill=(198, 128, 48))
        draw.rectangle((ox + 230, oy + 110, ox + 325, oy + 125), fill=(112, 72, 185))
    im.save(ref_p)

    # Create a tiny valid user build script
    # script_path is only read from an agent job directory.
    user_py = store.root / "agent_model_jobs" / "am_0123456789ab" / "build.py"
    user_py.parent.mkdir(parents=True)
    user_py.write_text("# mock build\n", encoding="utf-8")

    # 1. blueprint_analyze works and returns semanticAnchors + cameraAngles
    res_bp = asyncio.run(
        _call_tool_json(mcp, "model_3d", {"action": "blueprint_analyze", "params": {"ref_image_path": str(ref_p), "samples": 17}})
    )
    assert res_bp["ok"] is True
    assert "semanticAnchors" in res_bp["data"]
    assert "cameraAngles" in res_bp["data"]

    # 2. Validation errors: invalid op, missing ref_4view_path, UNC path rejection
    bad_op = asyncio.run(_call_tool_json(mcp, "model_3d", {"action": "blender_session", "params": {"op": "bogus"}}))
    assert bad_op["ok"] is False
    bad_unc = asyncio.run(
        _call_tool_json(mcp, "model_3d", {"action": "blueprint_analyze", "params": {"ref_image_path": r"\\attacker\share\x.png"}})
    )
    assert bad_unc["ok"] is False

    # 3. Mock _run_blender_script to inspect exact Stage 1 -> Stage 2 -> Stage 3A -> Stage 3B payloads!
    recorded_reqs: list[dict] = []

    def _fake_run_blender(script_name: str, args: list[str], cwd: Path, error_prefix: str = "", timeout: float = 120.0):
        blend_p, req_p, meta_p = Path(args[0]), Path(args[1]), Path(args[2])
        req = json.loads(req_p.read_text(encoding="utf-8"))
        recorded_reqs.append(req)
        blend_p.parent.mkdir(parents=True, exist_ok=True)
        if not blend_p.exists():
            blend_p.write_bytes(b"MOCK_BLEND")
        caps: dict[str, str] = {}
        if req.get("shots"):
            sdir = Path(req["shots_dir"])
            sdir.mkdir(parents=True, exist_ok=True)
            with Image.open(ref_p) as ref_im:
                qboxes = {"iso": (0, 0, 400, 300), "top": (400, 0, 800, 300), "front": (0, 300, 400, 600), "side": (400, 300, 800, 600)}
                for sh in req["shots"]:
                    sname = sh["name"]
                    # Make Pass 3A slightly darker so gamma-aware calibration raises lifts > initial!
                    # Make pipe_halt Stage 2 intentionally warped so strict_geometry_gate halts at Stage 2!
                    crop = ref_im.crop(qboxes.get(sname, (400, 300, 800, 600)))
                    if req.get("save_blend") is False:
                        crop = crop.point(lambda v: int(v * 0.85))
                    elif blend_p.parent.name == "pipe_halt":
                        crop = Image.new("RGB", (400, 300), (246, 248, 252))
                        ImageDraw.Draw(crop).rectangle((160, 120, 240, 180), fill=(90, 90, 90))
                    fp = sdir / f"shot_{sname}.png"
                    crop.save(fp)
                    caps[sname] = str(fp)
        meta: dict = {"ok": True, "op": req["op"], "scene": {"meshCount": 3}, "captures": caps}
        if req["op"] == "auto_fit":
            meta["autoFit"] = {"ok": True, "mode": "transform", "evalCount": 6, "baselineScore": 70.0, "bestScore": 84.0, "improvement": 14.0}
        if req.get("base_glb_spec"):
            meta["baseGlbImport"] = {"imported": True, "meshCount": 1, "triangles": 42000, "alignment": {"ran": True, "selectedHeadingDeg": 180.0}}
        if req.get("silhouette_snap_spec") or req["op"] == "silhouette_snap":
            meta["silhouetteSnap"] = {"applied": True, "deformedObjects": 2, "rigidRiders": 1, "deformedVertices": 120}
        if req.get("iso_camera_spec") or req["op"] == "fit_iso_camera":
            meta["isoCameraFit"] = {
                "ok": True,
                "isoAzimuthDeg": 38.5,
                "isoElevationDeg": 29.0,
                "isoLens": 48.0,
                "distanceMult": 1.55,
                "baselineIoU": 71.0,
                "bestIoU": 88.4,
                "improvementPct": 17.4,
            }
        if req.get("triview_proj_spec"):
            meta["triviewProjection"] = {"applied": True, "materialsProjected": 2, "views": ["top", "side", "front"]}
        meta_p.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr(production, "_run_blender_script", _fake_run_blender)

    # 3a. Path traversal shot name sanitization + bool("false") does NOT trigger skip_projection
    res_cap = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "exec",
                    "session_id": "test_san",
                    "script_path": str(user_py),
                    "shots": [{"name": "../../../../evil_pwn", "preset": "top"}],
                },
            },
        )
    )
    assert res_cap["ok"] is True
    assert recorded_reqs[-1]["shots"][0]["name"] == "evil_pwn"

    # 3b. Full 3-stage auto_pipeline with bool("false") on skip_projection & bake_export
    recorded_reqs.clear()
    res_pipe = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "auto_pipeline",
                    "session_id": "pipe_test",
                    "script_path": str(user_py),
                    "ref_4view_path": str(ref_p),
                    "transform_groups": [{"name": "z", "objects": ["Hull"], "op": "translate", "axis": "z", "min": -0.1, "max": 0.1}],
                    "skip_projection": "false",
                    "bake_export": "false",
                    "auto_tone_calibrate": True,
                    "auto_studio_lighting": True,
                },
            },
        )
    )
    assert res_pipe["ok"] is True
    # Stage 1 collapsed init+auto_fit into ONE auto_fit call, Stage 2 capture, Stage 3A probe, Stage 3B final = 4 calls!
    assert [r["op"] for r in recorded_reqs] == ["auto_fit", "capture", "exec", "exec"]
    assert recorded_reqs[0]["strip_triview_projection"] is True
    assert recorded_reqs[0].get("silhouette_snap_spec") is not None
    assert len(recorded_reqs[0]["silhouette_snap_spec"]["envelopes"]["top"]["halfWidthByU"]) == 64
    assert recorded_reqs[0].get("iso_camera_spec") is not None
    assert recorded_reqs[1]["strip_triview_projection"] is True
    # Solved ISO camera from Stage 1 MUST propagate into Stage 2 & Stage 3B "iso" shots!
    iso_shot_s2 = next(s for s in recorded_reqs[1]["shots"] if s["name"] == "iso")
    assert iso_shot_s2["azimuth_deg"] == 38.5
    assert iso_shot_s2["elevation_deg"] == 29.0
    assert iso_shot_s2["lens"] == 48.0
    assert iso_shot_s2["distance_mult"] == 1.55
    assert recorded_reqs[2]["save_blend"] is False  # Pass 3A never overwrites scene.blend!
    assert recorded_reqs[2]["triview_proj_spec"]["delightStrength"] == 0.45
    assert recorded_reqs[2]["triview_proj_spec"]["isoWeight"] == 0.16
    assert "iso" in recorded_reqs[2]["triview_proj_spec"]["maps"]
    assert recorded_reqs[2].get("studio_lighting") is not None
    assert recorded_reqs[3]["save_blend"] is True
    assert isinstance(recorded_reqs[3]["triview_proj_spec"].get("liftTopRGB"), list)
    assert len(recorded_reqs[3]["triview_proj_spec"]["liftTopRGB"]) == 3
    assert res_pipe["data"]["stage1SilhouetteSnap"]["applied"] is True
    assert res_pipe["data"]["stage1IsoCameraFit"]["bestIoU"] == 88.4
    assert res_pipe["data"].get("studioLightingEstimate") is not None
    cal = res_pipe["data"]["stage3ToneCalibration"]["calibratedLifts"]
    init_l = res_pipe["data"]["stage3ToneCalibration"]["initialLifts"]
    # Darkened Pass 3A probe -> gamma-aware calibration MUST lift all 3 views upward!
    assert cal["liftTop"] > init_l["liftTop"]
    assert cal["liftSide"] > init_l["liftSide"]
    assert cal["liftFront"] > init_l["liftFront"]

    # 3c. strict_geometry_gate halts at Stage 2 when geometry is broken!
    recorded_reqs.clear()
    res_halt = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "auto_pipeline",
                    "session_id": "pipe_halt",
                    "category": "scene_prop",
                    "script_path": str(user_py),
                    "ref_4view_path": str(ref_p),
                    "strict_geometry_gate": True,
                },
            },
        )
    )
    assert res_halt["ok"] is True
    assert res_halt["data"].get("haltedAtStage") == 2
    assert res_halt["data"]["stage2GeometryGate"]["passed"] is False
    assert res_halt["data"]["stage2GeometryGate"]["minGeometryScore"] == 85.0
    assert [r["op"] for r in recorded_reqs] == ["init", "capture"]  # Stopped cleanly after Stage 2 capture!

    # 3d. Standalone silhouette_snap and fit_iso_camera ops
    recorded_reqs.clear()
    res_snap = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "silhouette_snap",
                    "session_id": "pipe_test",
                    "ref_4view_path": str(ref_p),
                    "snap_strength": 0.8,
                },
            },
        )
    )
    assert res_snap["ok"] is True
    assert recorded_reqs[-1]["op"] == "silhouette_snap"
    assert recorded_reqs[-1]["silhouette_snap_spec"]["strength"] == 0.8

    res_iso = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "fit_iso_camera",
                    "session_id": "pipe_test",
                    "ref_4view_path": str(ref_p),
                },
            },
        )
    )
    assert res_iso["ok"] is True
    assert recorded_reqs[-1]["op"] == "fit_iso_camera"
    assert recorded_reqs[-1]["iso_camera_spec"]["bundleNpzPath"]

    # 3e. Tripo / External GLB -> Blender auto_pipeline bridge (`base_glb_path`)
    recorded_reqs.clear()
    mock_glb = tmp_path / "tripo_base.glb"
    mock_glb.write_bytes(b"glTF\x02\x00\x00\x00")
    res_tripo_pipe = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "auto_pipeline",
                    "session_id": "pipe_tripo",
                    "base_glb_path": str(mock_glb),
                    "target_length": 1.0,
                    "ref_4view_path": str(ref_p),
                    "skip_projection": True,
                    "bake_export": False,
                },
            },
        )
    )
    assert res_tripo_pipe["ok"] is True
    assert [r["op"] for r in recorded_reqs] == ["init", "capture", "exec"]
    assert recorded_reqs[0]["base_glb_spec"]["baseGlbPath"] == str(mock_glb.resolve())
    assert recorded_reqs[0]["base_glb_spec"]["autoAlign"] is True
    assert recorded_reqs[0]["base_glb_spec"]["dechromePbr"] is False
    assert recorded_reqs[0]["base_glb_spec"]["bundleNpzPath"]
    assert recorded_reqs[2]["native_pbr_spec"]["dechrome"] is False
    assert len(recorded_reqs[2]["native_pbr_spec"]["rgbGain"]) == 3
    assert res_tripo_pipe["data"]["stage1BaseGlbImport"]["imported"] is True

    # 3f. Tripo + Normal-Gated Missing-View Projection (`proj_views="top"`) + opt-in `base_dechrome_pbr=True`
    recorded_reqs.clear()
    res_tripo_top = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "auto_pipeline",
                    "session_id": "pipe_tripo_top",
                    "base_glb_path": str(mock_glb),
                    "target_length": 1.0,
                    "ref_4view_path": str(ref_p),
                    "proj_views": "top",
                    "base_dechrome_pbr": True,
                    "bake_export": False,
                },
            },
        )
    )
    assert res_tripo_top["ok"] is True
    assert [r["op"] for r in recorded_reqs] == ["init", "capture", "exec", "exec"]
    assert recorded_reqs[3]["triview_proj_spec"]["viewWeights"] == {"top": 1.0, "side": 0.0, "front": 0.0, "iso": 0.0}
    assert recorded_reqs[3]["native_pbr_spec"]["dechrome"] is True
    assert "orthographicConsistency" in res_bp["data"]

    # 3g. auto_fit rejects missing transform_groups/param_space (no autoDiscoverParts default)
    res_af_empty = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "auto_fit",
                    "session_id": "pipe_test",
                    "ref_4view_path": str(ref_p),
                },
            },
        )
    )
    assert res_af_empty["ok"] is False
    assert "transform_groups" in str(res_af_empty.get("error", ""))

    # 3h. silhouette_snap rejects legacy prefix parameters and accepts explicit object lists
    res_snap_bad = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "silhouette_snap",
                    "session_id": "pipe_test",
                    "ref_4view_path": str(ref_p),
                    "snap_exclude_prefixes": ["Mast"],
                },
            },
        )
    )
    assert res_snap_bad["ok"] is False

    # 3i. forward_axis validates canonical values and forwards forwardAxis in base_glb_spec
    recorded_reqs.clear()
    res_fwd = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "init",
                    "session_id": "pipe_fwd",
                    "base_glb_path": str(mock_glb),
                    "target_length": 1.0,
                    "forward_axis": "+x",
                    "base_auto_align": False,
                },
            },
        )
    )
    assert res_fwd["ok"] is True
    assert recorded_reqs[-1]["base_glb_spec"]["forwardAxis"] == "+x"

    res_fwd_bad = asyncio.run(
        _call_tool_json(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "op": "init",
                    "session_id": "pipe_fwd",
                    "base_glb_path": str(mock_glb),
                    "forward_axis": "prow",
                    "base_auto_align": False,
                },
            },
        )
    )
    assert res_fwd_bad["ok"] is False
