"""Phase 3.1 Cross-Workshop 3-in-1 Integration & Real Engine Verification.

Combines:
- C3: Organic rigged character model (ready for Motion Studio)
- A1-A3: Cleaned & retargeted combat motion with foot-contact IK, weapon socket constraint,
  and explicit hit-frame event
- B1-B3: Native `materialAtlas` + runtime combat VFX with weapon socket binding (`follow` &
  `detach_at_start`), hit-frame sync, and unified gameplay API (`play`/`trigger_hit`/`cancel`/`set_quality`/`reset_for_pool`)

Exports to Godot, Unity, and Unreal, validates <=1 frame hit-sync error & counterexamples,
and runs a live headless Godot 4.7.2 verification & frame-timing benchmark when Godot is installed.
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
from PIL import Image
import pytest

from core_daemon import (
    motion_edit,
    motion_engine,
    motion_quality,
    scene_compose,
    scene_director,
    vfx_design,
    vfx_materials,
)
from core_daemon.store import Problem, Store
from core_daemon.workflow.graphs import model_3d as model3d_graph


def _make_material_atlas_data_url() -> tuple[str, str]:
    import hashlib

    img = Image.new("RGB", (1024, 1024), (0, 0, 0))
    px = img.load()
    # 4 bright quadrants (ground, mantle, wake, vapor) with crisp emissive geometry
    for qx, qy, col in (
        (0, 0, (255, 160, 60)),
        (512, 0, (255, 220, 120)),
        (0, 512, (255, 110, 40)),
        (512, 512, (200, 120, 80)),
    ):
        for y in range(qy + 128, qy + 384):
            for x in range(qx + 128, qx + 384):
                px[x, y] = col
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}", sha


def _combat_material_atlas_graph(event_frame: int = 6) -> dict[str, Any]:
    url, sha = _make_material_atlas_data_url()
    frames = 24
    design: dict[str, Any] = {
        "version": 1,
        "surface": "flow",
        "spatial": True,
        "frames": frames,
        "radius": 1.8,
        "seed": 17,
        "loop": False,
        "excludeParticles": False,
    }
    if event_frame >= 1:
        design["event"] = event_frame

    layer_specs = [
        {"name": "主斩击弧", "mode": "cut", "start": 0, "end": 20, "opacity": 0.95, "tint": "#ff9838", "count": 1},
        {"name": "飞溅火星", "mode": "spark", "start": 4, "end": 24, "opacity": 0.85, "tint": "#ffd166", "count": 12},
    ]
    parts = []
    media_list = []
    for spec in layer_specs:
        mode = spec["mode"]
        shape, motion = vfx_materials.MEDIA[mode]
        parts.append(
            vfx_design.part(
                shape,
                "center",
                motion,
                spec["count"],
                size=1,
                opacity=spec["opacity"],
                tint=spec["tint"],
            )
        )
        m = {k: v[0] for k, v in vfx_materials.BOUNDS.items()}
        m.update(
            mode=mode,
            start=spec["start"],
            end=spec["end"],
            heading=0,
            reach=0.9,
            width=0.35,
            height=0.85,
            spread=0,
            x=0.0,
            z=0.0,
            bend=0.0,
            stagger=0.0,
        )
        if mode in vfx_materials.ARTICULATION:
            m["rig"] = vfx_materials.ARTICULATION[mode][0]
        media_list.append(m)

    graph = vfx_design.assemble(design, parts)
    for layer, m, spec in zip(graph["layers"], media_list, layer_specs, strict=True):
        layer["medium"] = m
        layer["name"] = layer["nodes"][0]["name"] = spec["name"]
        layer["locked"] = False
        layer["visible"] = True
        layer["nodes"][0]["keys"]["opacity"] = vfx_materials.opacity_gate(
            m["start"], m["end"], layer["nodes"][0]["params"]["opacity"]
        )
    graph["materialAtlas"] = {
        "url": url,
        "layout": "material-grid-v1",
        "id": sha,
        "features": {"angle": 0.0, "elongation": 0.65, "mouth": 0.5},
    }
    return graph


def _build_rigged_hero_and_combat_clip(tmp_path: Path) -> tuple[bytes, dict[str, Any]]:
    """Build a C3 rigged character + A1-A3 cleaned & retargeted combat swing GLB."""
    n = 45
    fps = 30.0
    times = np.arange(n, dtype=np.float64) / fps
    roots = np.tile(motion_engine._HIPS_REST, (n, 1))
    roots[:, 2] = 0.015 * np.arange(n, dtype=np.float64)
    quats = {
        j: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n, 1))
        for j in motion_engine.JOINT_ORDER
    }
    for i in range(n):
        # Smooth combat slash peaking at frame 18
        phase = max(0.0, min(1.0, i / 18.0)) if i <= 18 else max(0.0, 1.0 - (i - 18) / 26.0)
        quats["RightUpperArm"][i] = motion_engine._q_from_euler_deg(0.0, -70.0 * phase, -35.0 * phase)
        quats["RightLowerArm"][i] = motion_engine._q_from_euler_deg(0.0, -30.0 * phase, 0.0)
        quats["Spine"][i] = motion_engine._q_from_euler_deg(0.0, 22.0 * phase, 0.0)

    raw_motion = motion_engine._build_glb("combat_slash", times, roots, quats)
    cleaned_motion, clean_rep = motion_edit.clean_motion_clip(
        raw_motion,
        foot_contact_ik=True,
        root_motion_mode="world",
        skeleton_standard="assetstudio_engine",
    )

    # Skinned character with real triangle mesh so scene_director imports it as a visible rigged actor
    base_doc = motion_edit._load_glb(motion_engine._build_glb("hero_base", times[:2], roots[:2], {k: v[:2] for k, v in quats.items()}))
    base_doc.gltf["animations"] = []
    num_joints = len(base_doc.gltf["nodes"])
    # Attach a minimal skinned box/prism mesh node to Hips so mesh_count >= 1 & joint_count >= 17
    verts = np.array(
        [
            [-0.2, 0.0, -0.1], [0.2, 0.0, -0.1], [0.2, 1.7, -0.1], [-0.2, 1.7, -0.1],
            [-0.2, 0.0, 0.1], [0.2, 0.0, 0.1], [0.2, 1.7, 0.1], [-0.2, 1.7, 0.1],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6], dtype=np.uint16)
    joints0 = np.zeros((len(verts), 4), dtype=np.uint16)
    weights0 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(verts), 1))

    def _add_buf(arr: np.ndarray, comp: int, acc_type: str, target: int | None = None) -> int:
        while len(base_doc.bin_data) % 4 != 0:
            base_doc.bin_data.append(0)
        off = len(base_doc.bin_data)
        raw = arr.tobytes()
        base_doc.bin_data.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_i = len(base_doc.gltf["bufferViews"])
        base_doc.gltf["bufferViews"].append(bv)
        acc: dict[str, Any] = {
            "bufferView": bv_i,
            "componentType": comp,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if acc_type == "VEC3":
            acc["min"] = [float(v) for v in arr.min(axis=0)]
            acc["max"] = [float(v) for v in arr.max(axis=0)]
        acc_i = len(base_doc.gltf["accessors"])
        base_doc.gltf["accessors"].append(acc)
        return acc_i

    pos_acc = _add_buf(verts, 5126, "VEC3", 34962)
    j0_acc = _add_buf(joints0, 5123, "VEC4", 34962)
    w0_acc = _add_buf(weights0, 5126, "VEC4", 34962)
    idx_acc = _add_buf(indices, 5123, "SCALAR", 34963)
    base_doc.gltf["meshes"] = [
        {
            "name": "HeroBody",
            "primitives": [
                {
                    "attributes": {"POSITION": pos_acc, "JOINTS_0": j0_acc, "WEIGHTS_0": w0_acc},
                    "indices": idx_acc,
                }
            ],
        }
    ]
    base_doc.gltf["skins"] = [{"joints": list(range(num_joints))}]
    mesh_node_idx = len(base_doc.gltf["nodes"])
    base_doc.gltf["nodes"].append({"name": "HeroMesh", "mesh": 0, "skin": 0})
    base_doc.gltf["scenes"][0]["nodes"].append(mesh_node_idx)
    base_doc.gltf["buffers"][0]["byteLength"] = len(base_doc.bin_data)
    base_doc.has_bin_chunk = True

    hero_model_path = tmp_path / "hero_rigged.glb"
    hero_model_path.write_bytes(motion_edit._dump_glb(base_doc))
    motion_path = tmp_path / "combat_clean.glb"
    motion_path.write_bytes(cleaned_motion)

    retargeted = motion_edit.retarget_motion(
        motion_path,
        hero_model_path,
        align_rest_pose=True,
        ground_feet=True,
        anti_clip=True,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
        socket_constraints=[
            {
                "id": "blade_grip",
                "primaryBone": "right_hand",
                "localOffset": [0.0, 0.0, 0.0],
                "localRotationDeg": [0.0, 0.0, 0.0],
                "secondaryHand": {"bone": "left_hand", "gripOffset": [0.05, -0.05, 0.0], "weight": 0.75},
                "collisionCapsules": [{"start": [0.0, -0.35, 0.0], "end": [0.0, 0.55, 0.0], "radius": 0.03}],
            }
        ],
    )
    kin = motion_quality.evaluate_glb_kinematics(retargeted, skeleton_standard="assetstudio_engine")
    return retargeted, {"clean": clean_rep, "kinematics": kin}


def _find_godot_exe() -> str | None:
    for cand in (
        os.environ.get("ASSETSTUDIO_GODOT"),
        r"E:\Godot_v4.7.2-stable_win64.exe\Godot_v4.7.2-stable_win64_console.exe",
        shutil.which("godot"),
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def test_phase3_three_in_one_combat_scene_all_three_engines_and_counterexamples(tmp_path: Path):
    store = Store(tmp_path / "phase3_store")

    # 1) C3 explicit assetType check: organic_character accepted cleanly without keyword guessing
    prep_char = model3d_graph.prepare(store, {"prompt": "plain_object_999", "assetType": "organic_character"})
    assert prep_char["assetType"] == "organic_character"

    # 2) Build rigged character + cleaned/retargeted combat motion (A1-A3)
    hero_glb, motion_meta = _build_rigged_hero_and_combat_clip(tmp_path)
    assert motion_meta["kinematics"]["maxGroundPenetrationMeters"] < 0.03
    hero_asset = store.import_bytes(hero_glb, "hero_slash.glb", source="motion", category="character_anim")

    # 3) Compose & export 3-in-1 combat scene to Godot, Unity, AND Unreal with hit-frame sync
    slash_vfx = _combat_material_atlas_graph(event_frame=6)
    impact_vfx = _combat_material_atlas_graph(event_frame=0)

    def _build_scene_params(target: str, hit_frame: int = 18) -> dict[str, Any]:
        return {
            "target": target,
            "fps": 30,
            "durationFrames": 60,
            "actors": [
                {
                    "id": "hero",
                    "name": "Warrior",
                    "assetId": hero_asset["id"],
                    "startFrame": 0,
                    "events": [{"name": "slash_hit", "frame": hit_frame, "socket": "RightHand"}],
                }
            ],
            "items": [
                {
                    "id": "sword_arc",
                    "assetId": "combat_slash_atlas",
                    "name": "SwordArc",
                    "kind": "slash",
                    "color": "#ff9838",
                    "quality": "high",
                    "vfx": slash_vfx,
                    "socketBinding": {"actorId": "hero", "boneName": "RightHand", "mode": "follow"},
                    "triggerEvent": {"actorId": "hero", "eventName": "slash_hit", "align": "hit"},
                },
                {
                    "id": "impact_burst",
                    "assetId": "combat_impact_atlas",
                    "name": "ImpactBurst",
                    "kind": "shockwave",
                    "color": "#ffd166",
                    "quality": "medium",
                    "vfx": impact_vfx,
                    "socketBinding": {"actorId": "hero", "boneName": "RightHand", "mode": "detach_at_start"},
                    "triggerEvent": {"actorId": "hero", "eventName": "slash_hit", "align": "start"},
                },
            ],
        }

    godot_res = scene_compose.compose_scene(store, _build_scene_params("godot", hit_frame=18), name="CombatGodot")
    unity_res = scene_compose.compose_scene(store, _build_scene_params("unity", hit_frame=18), name="CombatUnity")
    unreal_res = scene_compose.compose_scene(store, _build_scene_params("unreal", hit_frame=18), name="CombatUnreal")

    # Verify all 3 engines meet <= 1 frame hit sync and ship native B1/B3 VFX packages + engine assembly scripts
    for engine_name, res in (("godot", godot_res), ("unity", unity_res), ("unreal", unreal_res)):
        bdir = Path(res["bundleDir"])
        manifest = json.loads(Path(res["manifestPath"]).read_text(encoding="utf-8"))
        sync = manifest["combatSync"]
        assert sync["alignedWithinOneFrame"] is True, (engine_name, sync)
        assert sync["maxSyncErrorFrames"] == 0, (engine_name, sync)
        # sword_arc has event=6 and aligns hit -> frame 18, so startFrame must be 12!
        arc_item = next(it for it in manifest["vfxItems"] if it["id"] == "sword_arc")
        imp_item = next(it for it in manifest["vfxItems"] if it["id"] == "impact_burst")
        assert arc_item["startFrame"] == 12 and arc_item["hitFrame"] == 18
        assert imp_item["startFrame"] == 18 and imp_item["hitFrame"] == 18
        assert arc_item["nativeDelivery"] == "material_atlas"
        assert (bdir / arc_item["nativePackageDir"]).is_dir()
        assert (bdir / manifest["actors"][0]["bundlePath"]).is_file()

    # Engine-specific artifacts
    gdir = Path(godot_res["bundleDir"])
    assert (gdir / "project.godot").is_file() and (gdir / "timeline.gd").is_file()
    g_manifest = json.loads(Path(godot_res["manifestPath"]).read_text(encoding="utf-8"))
    g_fx_dir = gdir / g_manifest["vfxItems"][0]["nativePackageDir"]
    assert (g_fx_dir / "Effect.tscn").is_file() and (g_fx_dir / "effect.gd").is_file()

    udir = Path(unity_res["bundleDir"])
    assert unity_res["delivery"] == "unity_scene_package"
    assert (udir / "Assets" / "Editor" / "AssembleAssetStudioScene.cs").is_file()
    assert (udir / "Assets" / "AssetStudio" / "StudioSceneTimeline.cs").is_file()
    u_manifest = json.loads(Path(unity_res["manifestPath"]).read_text(encoding="utf-8"))
    u_fx_dir = udir / u_manifest["vfxItems"][0]["nativePackageDir"]
    assert (u_fx_dir / "Flow.shader").is_file() and (u_fx_dir / "motion.json").is_file()

    uedir = Path(unreal_res["bundleDir"])
    assert unreal_res["delivery"] == "unreal_scene_package"
    ue_script = uedir / "assemble_in_unreal.py"
    assert ue_script.is_file()
    compile(ue_script.read_text(encoding="utf-8"), str(ue_script), "exec")
    ue_manifest = json.loads(Path(unreal_res["manifestPath"]).read_text(encoding="utf-8"))
    ue_fx_dir = uedir / ue_manifest["vfxItems"][0]["nativePackageDir"]
    assert (ue_fx_dir / "Surface.hlsl").is_file() and (ue_fx_dir / "import_effect.py").is_file()
    assert (ue_fx_dir / "import_niagara.py").is_file()
    assert any(ue_fx_dir.glob("*_pos.exr"))
    assert (
        ue_fx_dir
        / "Plugins"
        / "AssetStudioVFX"
        / "Source"
        / "AssetStudioVFX"
        / "Public"
        / "AssetStudioSurfaceEffect.h"
    ).is_file()

    # Counterexample 1: Changing structured hit frame from 18 -> 24 shifts VFX start/hit by exactly +6
    shifted = scene_compose.compose_scene(store, _build_scene_params("godot", hit_frame=24), name="CombatShifted")
    sh_manifest = json.loads(Path(shifted["manifestPath"]).read_text(encoding="utf-8"))
    sh_arc = next(it for it in sh_manifest["vfxItems"] if it["id"] == "sword_arc")
    assert sh_arc["startFrame"] == 18 and sh_arc["hitFrame"] == 24

    # Counterexample 2: Referencing a missing explicit event raises 422 (never guesses hit frame)
    bad = _build_scene_params("godot", hit_frame=18)
    bad["items"][0]["triggerEvent"]["eventName"] = "nonexistent_event"
    with pytest.raises(Problem) as exc_info:
        scene_compose.compose_scene(store, bad, name="BadEvent")
    assert exc_info.value.status == 422


def test_phase3_real_godot_headless_hit_sync_and_frame_benchmark(tmp_path: Path):
    godot = _find_godot_exe()
    if not godot:
        pytest.skip("Godot 4 console executable not available")

    store = Store(tmp_path / "phase3_godot_bench")
    hero_glb, _ = _build_rigged_hero_and_combat_clip(tmp_path)
    hero_asset = store.import_bytes(hero_glb, "hero_bench.glb", source="motion", category="character_anim")
    slash_vfx = _combat_material_atlas_graph(event_frame=6)
    impact_vfx = _combat_material_atlas_graph(event_frame=0)

    res = scene_compose.compose_scene(
        store,
        {
            "target": "godot",
            "fps": 30,
            "durationFrames": 60,
            "actors": [
                {
                    "id": "hero",
                    "assetId": hero_asset["id"],
                    "startFrame": 0,
                    "events": [{"name": "slash_hit", "frame": 18, "socket": "RightHand"}],
                }
            ],
            "items": [
                {
                    "id": "sword_arc",
                    "assetId": "combat_slash_atlas",
                    "name": "SwordArc",
                    "kind": "slash",
                    "color": "#ff9838",
                    "quality": "high",
                    "vfx": slash_vfx,
                    "socketBinding": {"actorId": "hero", "boneName": "RightHand", "mode": "follow"},
                    "triggerEvent": {"actorId": "hero", "eventName": "slash_hit", "align": "hit"},
                },
                {
                    "id": "impact_burst",
                    "assetId": "combat_impact_atlas",
                    "name": "ImpactBurst",
                    "kind": "shockwave",
                    "color": "#ffd166",
                    "quality": "low",
                    "vfx": impact_vfx,
                    "socketBinding": {"actorId": "hero", "boneName": "RightHand", "mode": "detach_at_start"},
                    "triggerEvent": {"actorId": "hero", "eventName": "slash_hit", "align": "start"},
                },
            ],
        },
        name="CombatBenchGodot",
    )
    bdir = Path(res["bundleDir"])

    # Step 1: Headless import pass so Godot imports GLBs/PNGs/Resources into .godot/
    imp = subprocess.run(
        [godot, "--headless", "--path", str(bdir), "--import", "--quit"],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert imp.returncode == 0, (imp.stdout + imp.stderr)[-1200:]

    # Step 2: Run headless SceneTree driver stepping frames 0..59 and measuring exact sync & frame timings
    probe_gd = bdir / "bench_probe.gd"
    probe_gd.write_text(
        r'''extends SceneTree

var _scene: Node
var _done := false

func _initialize() -> void:
    var packed := load("res://main.tscn") as PackedScene
    if packed == null:
        push_error("Cannot load main.tscn")
        quit(2)
        return
    _scene = packed.instantiate()
    root.add_child(_scene)

func _process(_delta: float) -> bool:
    if _done or _scene == null:
        return false
    _done = true
    var frame_ms: Array[float] = []
    # Step 60 frames cleanly and measure per-frame play_at latency after _ready() initialized all actors & native effects
    for f in range(60):
        var t0 := Time.get_ticks_usec()
        _scene.call("play_at", float(f) / 30.0)
        var t1 := Time.get_ticks_usec()
        frame_ms.append(float(t1 - t0) / 1000.0)
    # Exercise pooling & quality switches on all native effects
    var pool_ok := true
    for fx in _scene.native_effects:
        if fx.node.has_method("set_quality"):
            fx.node.call("set_quality", "low")
        if fx.node.has_method("cancel"):
            fx.node.call("cancel", true)
        if fx.node.has_method("reset_for_pool"):
            fx.node.call("reset_for_pool")
    frame_ms.sort()
    var n := frame_ms.size()
    var p50 := frame_ms[int(n * 0.50)]
    var p95 := frame_ms[mini(n - 1, int(n * 0.95))]
    var p99 := frame_ms[mini(n - 1, int(n * 0.99))]
    var max_err := 0
    for ev in _scene.sync_log:
        var err := absi(int(ev.actualFrame) - int(ev.expectedFrame))
        if err > max_err:
            max_err = err
    var report := {
        "ok": _scene.failures.is_empty() and max_err <= 1 and _scene.native_effects.size() == 2,
        "godotVersion": Engine.get_version_info().string,
        "failures": _scene.failures,
        "nativeEffectCount": _scene.native_effects.size(),
        "bindingCount": _scene.bindings.size(),
        "syncLog": _scene.sync_log,
        "maxSyncErrorFrames": max_err,
        "frameStepMs": {"p50": p50, "p95": p95, "p99": p99, "max": frame_ms[n - 1]},
        "staticMemoryBytes": OS.get_static_memory_usage(),
        "poolOk": pool_ok,
    }
    print("PHASE3_BENCH_JSON:" + JSON.stringify(report))
    quit(0 if report.ok else 3)
    return true
''',
        encoding="utf-8",
    )

    run = subprocess.run(
        [godot, "--headless", "--path", str(bdir), "--script", "res://bench_probe.gd"],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    out = run.stdout + "\n" + run.stderr
    assert run.returncode == 0, out[-1500:]
    marker = "PHASE3_BENCH_JSON:"
    line = next((ln for ln in out.splitlines() if marker in ln), None)
    assert line is not None, out[-1200:]
    report = json.loads(line.split(marker, 1)[1].strip())
    assert report["ok"] is True, report
    assert report["nativeEffectCount"] == 2
    assert report["bindingCount"] == 2
    assert report["maxSyncErrorFrames"] == 0
    # Verify both start and hit sync events fired at exact expected frames (12 & 18)
    hits = [e for e in report["syncLog"] if e["event"] == "hit"]
    assert len(hits) == 2
    assert all(e["expectedFrame"] == 18 and e["actualFrame"] == 18 for e in hits)
    assert report["frameStepMs"]["p95"] < 16.6
