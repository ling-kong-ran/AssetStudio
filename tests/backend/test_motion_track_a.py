"""Comprehensive unit, integration, and counterexample tests for Track A (A1 / A2 / A3).

Follows AGENTS.md: verifies general kinematic/protocol contracts, explicit provider/backend
errors (zero silent fallback, zero duplicate billing), prompt-name invariance, real
Draco/Meshopt decompression, foot-contact IK, weapon socket constraints, and unrelated
non-humanoid rigs (quadruped + tail, mechanical crane).
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

import httpx
import numpy as np
import pytest

from core_daemon import (
    blender,
    glb_codec,
    motion_ai,
    motion_doc,
    motion_edit,
    motion_engine,
    motion_library,
    motion_mocap,
    motion_quality,
    motion_t2m,
    rig_linter,
)
from core_daemon.store import Problem, Store
from core_daemon.workflow.motion_steps import steps as motion_steps

from _workflow_model3d_helpers import run_context


# ---------------------------------------------------------------------------
# Helpers: synthetic humanoid, quadruped+tail, and mechanical crane GLBs
# ---------------------------------------------------------------------------


def _q_euler_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    return motion_engine._q_from_euler_deg(rx, ry, rz)


def _humanoid_clip_bytes(
    *,
    name: str = "test_clip",
    n_frames: int = 30,
    fps: float = 30.0,
    root_fn: Any = None,
    quat_fn: Any = None,
) -> bytes:
    times = np.arange(n_frames, dtype=np.float64) / fps
    roots = np.tile(motion_engine._HIPS_REST, (n_frames, 1))
    if root_fn is not None:
        for i in range(n_frames):
            roots[i] = root_fn(i, times[i])
    quats = {
        j: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n_frames, 1))
        for j in motion_engine.JOINT_ORDER
    }
    if quat_fn is not None:
        for i in range(n_frames):
            overrides = quat_fn(i, times[i])
            for j, q in overrides.items():
                quats[j][i] = q
    return motion_engine._build_glb(name, times, roots, quats)


def _skinned_humanoid_model_bytes(scale: float = 1.0, *, a_pose: bool = True) -> bytes:
    raw = _humanoid_clip_bytes(n_frames=4)
    doc = motion_edit._load_glb(raw)
    nodes = doc.gltf["nodes"]
    for node in nodes:
        if "translation" in node:
            node["translation"] = [float(v) * scale for v in node["translation"]]
        if a_pose:
            if node.get("name") == "LeftLowerArm":
                node["translation"] = [0.21 * scale, -0.17 * scale, 0.0]
            elif node.get("name") == "RightLowerArm":
                node["translation"] = [-0.21 * scale, -0.17 * scale, 0.0]
    doc.gltf["skins"] = [{"joints": list(range(len(nodes)))}]
    pos_acc = motion_edit._append_float32_accessor(
        doc,
        np.array([[0.0, 0.0, 0.0], [0.2 * scale, 0.0, 0.0], [0.0, 1.6 * scale, 0.0]], dtype=np.float32),
        "VEC3",
    )
    doc.gltf["meshes"] = [{"name": "Body", "primitives": [{"attributes": {"POSITION": pos_acc}}]}]
    nodes[0]["mesh"] = 0
    doc.gltf["animations"] = []
    return motion_edit._dump_glb(doc)


def _build_custom_skeleton_glb(
    joints: list[tuple[str, int | None, tuple[float, float, float]]],
    *,
    with_skin: bool = True,
    n_frames: int = 0,
    fps: float = 30.0,
    rot_fn: Any = None,
    trans_fn: Any = None,
) -> bytes:
    nodes: list[dict[str, Any]] = []
    children_map: dict[int, list[int]] = {}
    roots: list[int] = []
    for idx, (name, parent, offset) in enumerate(joints):
        nodes.append(
            {
                "name": name,
                "translation": [float(offset[0]), float(offset[1]), float(offset[2])],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0],
            }
        )
        if parent is None:
            roots.append(idx)
        else:
            children_map.setdefault(parent, []).append(idx)
    for p, kids in children_map.items():
        nodes[p]["children"] = kids

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "AssetStudioTest"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "buffers": [{"byteLength": 0}],
        "bufferViews": [],
        "accessors": [],
    }
    if with_skin:
        gltf["skins"] = [{"joints": list(range(len(nodes)))}]

    bin_data = bytearray()
    if n_frames > 0:
        times = np.arange(n_frames, dtype=np.float32) / float(fps)

        def _append(arr: np.ndarray, acc_type: str) -> int:
            while len(bin_data) % 4 != 0:
                bin_data.append(0)
            off = len(bin_data)
            raw = np.asarray(arr, dtype=np.float32).tobytes()
            bin_data.extend(raw)
            bv_i = len(gltf["bufferViews"])
            gltf["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
            acc_i = len(gltf["accessors"])
            acc: dict[str, Any] = {
                "bufferView": bv_i,
                "componentType": 5126,
                "count": int(arr.shape[0]),
                "type": acc_type,
            }
            if acc_type == "SCALAR":
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            gltf["accessors"].append(acc)
            return acc_i

        t_acc = _append(times, "SCALAR")
        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for idx, (name, parent, offset) in enumerate(joints):
            qs = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_frames, 1))
            if rot_fn is not None:
                for fi in range(n_frames):
                    q = rot_fn(name, fi, float(times[fi]))
                    if q is not None:
                        qs[fi] = np.asarray(q, dtype=np.float32)
            q_acc = _append(qs, "VEC4")
            s_idx = len(samplers)
            samplers.append({"input": t_acc, "output": q_acc, "interpolation": "LINEAR"})
            channels.append({"sampler": s_idx, "target": {"node": idx, "path": "rotation"}})
            if trans_fn is not None:
                ts = trans_fn(name, n_frames, times, offset)
                if ts is not None:
                    tr_acc = _append(np.asarray(ts, dtype=np.float32), "VEC3")
                    ts_idx = len(samplers)
                    samplers.append({"input": t_acc, "output": tr_acc, "interpolation": "LINEAR"})
                    channels.append({"sampler": ts_idx, "target": {"node": idx, "path": "translation"}})
        gltf["animations"] = [{"name": "custom_clip", "samplers": samplers, "channels": channels}]

    gltf["buffers"][0]["byteLength"] = len(bin_data)
    doc = motion_edit._GLBDocument(
        gltf=gltf, bin_data=bin_data, has_bin_chunk=bool(bin_data), extra_chunks=[]
    )
    return motion_edit._dump_glb(doc)


# ===========================================================================
# A1: World-space 3D Mocap (GVHMR) + Root Motion + Kinematic Quality Metrics
# ===========================================================================


def test_a1_gvhmr_world_root_motion_and_in_place_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Create a fake GVHMR adapter directory using the standardized adapter.json CLI protocol
    gvhmr_dir = tmp_path / "gvhmr_adapter"
    gvhmr_dir.mkdir()
    script = gvhmr_dir / "mock_gvhmr.py"
    script.write_text(
        """
import argparse, numpy as np
p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--output", required=True)
p.add_argument("--max-seconds", type=float, default=30.0)
p.add_argument("--max-fps", type=float, default=30.0)
args = p.parse_args()
n = 30
times = np.arange(n, dtype=np.float64) / 30.0
global_orient = np.zeros((n, 3), dtype=np.float64)
body_pose = np.zeros((n, 21, 3), dtype=np.float64)
# Gentle arm swing + 2.2m forward world root traversal + vertical hop
body_pose[:, 15, 2] = 0.25 * np.sin(2.0 * np.pi * times)
transl = np.zeros((n, 3), dtype=np.float64)
transl[:, 1] = 0.94 + 0.18 * np.sin(np.pi * times)
transl[:, 2] = 2.2 * times
np.savez(args.output, times=times, fps=30.0, global_orient=global_orient, body_pose=body_pose, transl=transl)
""".strip(),
        encoding="utf-8",
    )
    (gvhmr_dir / "adapter.json").write_text(
        json.dumps({"command": [sys.executable, "./mock_gvhmr.py"]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ASSET_STUDIO_GVHMR_DIR", str(gvhmr_dir))
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_CMD", raising=False)

    fake_video = tmp_path / "sprint_hop.mp4"
    fake_video.write_bytes(b"fake video bytes")

    status = motion_ai.get_ai_engine_status()
    assert status["videoMocap"]["gvhmrAvailable"] is True

    # 1) World root motion preserves >1.5m metric traversal (not clamped to MediaPipe [-0.55, 0.55])
    world_glb = motion_engine.video_motion_glb(
        fake_video, foot_lock=True, backend="gvhmr", root_motion_mode="world"
    )
    q_world = motion_quality.video_quality(world_glb)
    assert q_world["engine"] == "gvhmr"
    assert q_world["correction"] == "world-metric"
    assert q_world["rootMotionMode"] == "world"
    assert q_world["kinematics"]["rootHorizontalDisplacementMeters"] > 1.8

    # 2) Lossless in_place switch zeroes XZ traversal while keeping vertical hop
    inplace_glb = motion_engine.video_motion_glb(
        fake_video, foot_lock=True, backend="gvhmr", root_motion_mode="in_place"
    )
    q_inplace = motion_quality.video_quality(inplace_glb)
    assert q_inplace["correction"] == "in-place"
    assert q_inplace["kinematics"]["rootHorizontalDisplacementMeters"] < 0.02
    doc_in = motion_edit._load_glb(inplace_glb)
    clip_in = motion_edit._SampledClip(doc_in, 0, 30.0, skeleton_standard="assetstudio_engine")
    hips_y = clip_in.track(clip_in.rig["hips"], "translation")[:, 1]
    assert float(np.ptp(hips_y)) > 0.10


def test_a1_explicit_gvhmr_unavailable_raises_without_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_DIR", raising=False)
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_CMD", raising=False)
    fake_video = tmp_path / "demo.mp4"
    fake_video.write_bytes(b"x")
    with pytest.raises(motion_mocap.MocapBackendError) as exc_info:
        motion_engine.video_motion_glb(fake_video, backend="gvhmr")
    assert exc_info.value.backend == "gvhmr"


def test_a1_a_real_path_is_captured_or_refused_before_the_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from core_daemon import media
    from core_daemon.workflow.graphs import motion as motion_graph

    for name in ("ASSET_STUDIO_GVHMR_DIR", "ASSET_STUDIO_GVHMR_CMD", "ASSET_STUDIO_MOCAP_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    light = motion_mocap.MediaPipePoseBackend.id
    capture = motion_mocap.get_backend(light)
    monkeypatch.setattr(type(capture), "extract", lambda *a, **k: pytest.fail("captured"))
    monkeypatch.setattr(media, "video", lambda *a, **k: pytest.fail("paid"))
    video = tmp_path / "run.mp4"
    video.write_bytes(b"x")
    store = Store(tmp_path / "store")
    for backend in ("auto", light, "gvhmr"):
        with pytest.raises(motion_mocap.MocapBackendError, match="ASSET_STUDIO_GVHMR_DIR") as refused:
            motion_engine.video_motion_glb(video, backend=backend, root_motion_mode="world")
        assert refused.value.status_code == 503
        for source in ({"videoPath": str(video)}, {"videoPrompt": "a run"}):
            with pytest.raises(Problem, match="ASSET_STUDIO_GVHMR_CMD") as stopped:
                motion_graph.prepare(store, {**source, "mocapBackend": backend, "rootMotionMode": "world"})
            assert stopped.value.status == 503
    # The other modes do not ask for the path, and with GVHMR set up it is what an open choice means.
    for mode in ("auto", "in_place", "relative_hips"):
        assert motion_mocap.resolve_backend("auto", mode).id == light
        assert motion_graph.prepare(store, {"videoPath": str(video), "rootMotionMode": mode})["rootMotionMode"] == mode
    monkeypatch.setenv("ASSET_STUDIO_GVHMR_CMD", "gvhmr --run")
    assert motion_mocap.resolve_backend("auto", "world").id == "gvhmr" and motion_mocap.resolve_backend("auto").id == light

    # A capture without the path in it is no result either.
    result = motion_mocap.VideoMocapResult(engine="gvhmr", source_fps=30.0, times=[0.0], frames=[None], confidence=[1.0])
    monkeypatch.setattr(motion_mocap.GVHMRBackend, "extract", lambda *a, **k: result)
    with pytest.raises(motion_mocap.MocapBackendError) as empty:
        motion_engine.video_motion_glb(video, root_motion_mode="world")
    assert empty.value.status_code == 502 and "rootMotionMode" in str(empty.value)

    # Set up when the run began and gone when it reaches the step that pays for the video.
    started = motion_graph.prepare(store, {"videoPrompt": "a run", "rootMotionMode": "world"})
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_CMD")
    with run_context(store), pytest.raises(Problem, match="ASSET_STUDIO_GVHMR_DIR") as stopped:
        motion_steps.source(started)
    assert stopped.value.status == 503 and stopped.value.code == "MOCAP_BACKEND"


def test_a1_kinematics_metrics_and_rig_linter_augmentation(tmp_path: Path):
    # Clean stationary clip: zero skating, zero penetration, low angular velocity
    clean_glb = _humanoid_clip_bytes(n_frames=20)
    clean_kin = motion_quality.evaluate_glb_kinematics(clean_glb, skeleton_standard="assetstudio_engine")
    assert clean_kin["maxFootSkatingMps"] < 0.01
    assert clean_kin["maxGroundPenetrationMeters"] < 0.005
    assert clean_kin["angularSpikeCount"] == 0

    # Faulty clip: slides feet rapidly along ground, sinks hips -0.15m below floor, and spikes arm 120 deg in 1 frame
    def _bad_root(i: int, t: float) -> np.ndarray:
        return np.array([0.08 * i, motion_engine._HIPS_REST[1] - 0.15, 0.0], dtype=np.float64)

    def _bad_quat(i: int, t: float) -> dict[str, np.ndarray]:
        if i == 10:
            return {"RightUpperArm": _q_euler_deg(120.0, 0.0, 0.0)}
        return {}

    bad_glb = _humanoid_clip_bytes(n_frames=20, root_fn=_bad_root, quat_fn=_bad_quat)
    bad_kin = motion_quality.evaluate_glb_kinematics(bad_glb, skeleton_standard="assetstudio_engine")
    assert bad_kin["maxFootSkatingMps"] > 1.0
    assert bad_kin["totalFootSlipMeters"] > 0.5
    assert bad_kin["maxGroundPenetrationMeters"] > 0.10
    assert bad_kin["maxAngularVelocityDegPerSec"] > 1000.0
    assert bad_kin["angularSpikeCount"] >= 2

    # Verify rig_linter._augment_with_kinematics emits all 3 structured issues on bad_glb and 0 on clean_glb
    bad_path = tmp_path / "bad.glb"
    bad_path.write_bytes(bad_glb)
    augmented = rig_linter._augment_with_kinematics(
        {"ok": True, "healthScore": 100, "pass": True, "issues": []},
        bad_path,
        skeleton_standard="assetstudio_engine",
    )
    codes = {iss["code"] for iss in augmented["issues"]}
    assert {"FOOT_SKATING", "GROUND_PENETRATION", "ANGULAR_VELOCITY_SPIKE"} <= codes
    assert all(iss["autoFixable"] for iss in augmented["issues"])

    clean_path = tmp_path / "clean.glb"
    clean_path.write_bytes(clean_glb)
    aug_clean = rig_linter._augment_with_kinematics(
        {"ok": True, "healthScore": 100, "pass": True, "issues": []},
        clean_path,
        skeleton_standard="assetstudio_engine",
    )
    assert aug_clean["issues"] == []


# ===========================================================================
# A2: Pluggable T2M Adapters + Counterexamples + Flow -> Mocap -> Clean -> Retarget
# ===========================================================================


def test_a2_local_neural_t2m_adapter_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    t2m_dir = tmp_path / "local_t2m"
    t2m_dir.mkdir()
    infer = t2m_dir / "infer_mock.py"
    infer.write_text(
        """
import argparse, json, numpy as np
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--request", required=True)
p.add_argument("--output", required=True)
args = p.parse_args()
req = json.loads(Path(args.request).read_text(encoding="utf-8"))
n = 24
times = (np.arange(n, dtype=np.float64) / float(req.get("fps", 30.0))).tolist()
roots = [[0.0, 0.94, 0.05 * i] for i in range(n)]
quats = {"RightUpperArm": [[0.0, 0.0, 0.0, 1.0] for _ in range(n)]}
Path(args.output).with_suffix(".json").write_text(
    json.dumps({"name": "neural_spin_kick", "times": times, "roots": roots, "quats": quats}),
    encoding="utf-8",
)
""".strip(),
        encoding="utf-8",
    )
    (t2m_dir / "adapter.json").write_text(
        json.dumps({"command": [sys.executable, "./infer_mock.py"]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ASSET_STUDIO_LOCAL_T2M_DIR", str(t2m_dir))
    monkeypatch.delenv("ASSET_STUDIO_LOCAL_T2M_CMD", raising=False)

    res = motion_t2m.generate_text_motion(
        motion_t2m.T2MRequest(prompt="spinning roundhouse kick", root_motion_mode="world"),
        provider="local_neural",
    )
    assert res.provider == "local_neural"
    assert res.name == "neural_spin_kick"
    assert res.glb_bytes[:4] == b"glTF"
    assert res.metadata["kinematics"]["rootHorizontalDisplacementMeters"] > 1.0


def test_a2_cloud_api_t2m_single_call_no_retry_no_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ASSET_STUDIO_T2M_ENDPOINT", "https://t2m.example.test/v1/generate")
    monkeypatch.setenv("ASSET_STUDIO_T2M_API_KEY", "test-secret")

    calls: list[dict[str, Any]] = []
    valid_glb = _humanoid_clip_bytes(name="cloud_combo", n_frames=16)

    def _fake_post_ok(self, url, json=None, headers=None):
        calls.append({"url": url, "json": json, "auth": (headers or {}).get("Authorization")})
        return httpx.Response(
            200,
            json={"name": "cloud_combo", "glbBase64": base64.b64encode(valid_glb).decode("ascii")},
            headers={"content-type": "application/json"},
        )

    monkeypatch.setattr(httpx.Client, "post", _fake_post_ok)
    res = motion_t2m.generate_text_motion(
        motion_t2m.T2MRequest(prompt="heavy axe slam", seed=42),
        provider="cloud_api",
    )
    assert len(calls) == 1
    assert calls[0]["auth"] == "Bearer test-secret"
    assert calls[0]["json"]["seed"] == 42
    assert res.provider == "cloud_api" and res.glb_bytes == valid_glb

    # Counterexample: HTTP 500 MUST raise T2MProviderError after EXACTLY 1 request (zero retries, zero fallback)
    fail_calls = 0

    def _fake_post_500(self, url, json=None, headers=None):
        nonlocal fail_calls
        fail_calls += 1
        return httpx.Response(500, text="upstream overloaded")

    monkeypatch.setattr(httpx.Client, "post", _fake_post_500)
    with pytest.raises(motion_t2m.T2MProviderError) as exc_info:
        motion_t2m.generate_text_motion(motion_t2m.T2MRequest(prompt="jump"), provider="cloud_api")
    assert fail_calls == 1
    assert exc_info.value.provider == "cloud_api"


def test_a2_counterexample_prompt_words_never_override_provider_or_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ASSET_STUDIO_T2M_PROVIDER", raising=False)
    monkeypatch.delenv("ASSET_STUDIO_MOCAP_BACKEND", raising=False)
    # Regardless of prompt wording or negation, explicit provider resolution is strictly structural
    assert motion_t2m.resolve_provider_id("auto") == "agent_ik"
    assert motion_t2m.resolve_provider_id("cloud_api") == "cloud_api"
    assert motion_mocap.resolve_backend("auto").id == "mediapipe_3d_savgol"


def test_a2_flow_generated_video_mocap_clean_retarget_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from core_daemon import media
    from tests.backend.test_workflow_motion_graph import FakeBlender, drive, operations

    store = Store(tmp_path / "catalog")
    model = store.import_bytes(
        _skinned_humanoid_model_bytes(),
        "hero.glb",
        source="local",
        skeleton_standard="assetstudio_engine",
    )
    fake_blender = FakeBlender()
    fake_blender.install(monkeypatch)

    ref_video = tmp_path / "flow_veo.mp4"
    ref_video.write_bytes(b"veo-video-payload")
    video_calls: list[dict[str, Any]] = []

    def _fake_media_video(st, prompt, *, seconds=6, task=""):
        video_calls.append({"prompt": prompt, "seconds": seconds, "task": task})
        return {"path": str(ref_video), "media": {"channel": "google-flow", "seconds": seconds}}

    # Produce a noisy mocap clip with an angular velocity spike so `clean` node measurably cleans it
    noisy_glb = _humanoid_clip_bytes(
        name="noisy_mocap",
        n_frames=24,
        root_fn=lambda i, t: np.array([0.0, motion_engine._HIPS_REST[1] - 0.08, 0.02 * i]),
        quat_fn=lambda i, t: {"RightUpperArm": _q_euler_deg(115.0, 0.0, 0.0)} if i == 10 else {},
    )
    monkeypatch.setattr(media, "video", _fake_media_video)
    monkeypatch.setattr(motion_engine, "video_motion_glb", lambda *a, **kw: noisy_glb)

    final, seen, runtime = drive(
        store,
        {"videoPrompt": "knight forward thrust", "seconds": 6, "modelId": model["id"]},
        {"mode": "auto"},
    )
    runtime.close()  # its worker threads would outlive the test
    assert final["status"] == "completed", final.get("error")
    assert len(video_calls) == 1
    assert video_calls[0]["task"] == "motion-reference"

    ops = operations(store)
    clean_ops = [op for op in ops if op.get("kind") == "motion_clean"]
    assert len(clean_ops) == 1
    assert clean_ops[0]["spikesFixed"] >= 1
    assert clean_ops[0]["after"]["maxGroundPenetrationMeters"] < clean_ops[0]["before"]["maxGroundPenetrationMeters"]
    assert clean_ops[0]["after"]["maxAngularVelocityDegPerSec"] < clean_ops[0]["before"]["maxAngularVelocityDegPerSec"]


# ===========================================================================
# A3: Draco/Meshopt Decompression + Foot-Contact IK + Socket Constraints + Non-Humanoid
# ===========================================================================


def test_a3_glb_codec_inspection_and_error_without_decoder(monkeypatch: pytest.MonkeyPatch):
    # Uncompressed GLB fast-path returns zero-copy
    plain = _humanoid_clip_bytes(n_frames=4)
    info_plain = glb_codec.inspect_glb_compression(plain)
    assert info_plain == {"compressed": False, "extensions": [], "required": []}
    out_plain, rep_plain = glb_codec.decompress_glb_bytes(plain)
    assert out_plain is plain and rep_plain["decompressed"] is False

    # Synthetic Draco/Meshopt GLB is detected and raises GlbCompressionError when decoder unavailable
    doc = motion_edit._load_glb(plain)
    doc.gltf["extensionsUsed"] = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"]
    doc.gltf["extensionsRequired"] = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"]
    comp_bytes = motion_edit._dump_glb(doc)

    info_comp = glb_codec.inspect_glb_compression(comp_bytes)
    assert info_comp["compressed"] is True
    assert set(info_comp["extensions"]) == {"EXT_meshopt_compression", "KHR_draco_mesh_compression"}

    monkeypatch.setenv("ASSET_STUDIO_BLENDER", "/no/such/blender")
    with pytest.raises(glb_codec.GlbCompressionError, match="ASSET_STUDIO_BLENDER") as exc_info:
        glb_codec.decompress_glb_bytes(comp_bytes)
    assert "KHR_draco_mesh_compression" in exc_info.value.extensions

    # With a mock Blender decompression backend, motion_edit._load_glb transparently decompresses
    monkeypatch.setattr(glb_codec, "decompress_glb_bytes", lambda raw, **kw: (plain, {"decompressed": True, "decoder": "mock"}))
    loaded = motion_edit._load_glb(comp_bytes)
    assert "extensionsRequired" not in loaded.gltf
    # Strict allow_decompress=False still rejects compressed GLB
    with pytest.raises(ValueError, match="Unsupported compressed"):
        motion_edit._load_glb(comp_bytes, allow_decompress=False)


def test_a3_foot_contact_ik_and_retarget_without_hips_translation(tmp_path: Path):
    # Build clip with sliding feet during stance + no hips translation channel
    def _stride_quat(i: int, t: float) -> dict[str, np.ndarray]:
        ang = 25.0 * math.sin(2.0 * math.pi * i / 20.0)
        return {
            "LeftUpperLeg": _q_euler_deg(ang, 0.0, 0.0),
            "LeftLowerLeg": _q_euler_deg(-abs(ang) * 0.5, 0.0, 0.0),
            "RightUpperLeg": _q_euler_deg(-ang, 0.0, 0.0),
            "RightLowerLeg": _q_euler_deg(-abs(ang) * 0.5, 0.0, 0.0),
        }

    clip_raw = _humanoid_clip_bytes(
        n_frames=20,
        root_fn=lambda i, t: np.array([0.0, motion_engine._HIPS_REST[1] - 0.10, 0.03 * i]),
        quat_fn=_stride_quat,
    )
    cleaned, rep = motion_edit.clean_motion_clip(
        clip_raw,
        foot_contact_ik=True,
        root_motion_mode="world",
        skeleton_standard="assetstudio_engine",
    )
    assert rep["after"]["maxGroundPenetrationMeters"] <= 0.015

    # Remove hips translation channel from source and verify retarget_motion STILL grounds feet!
    doc_no_trans = motion_edit._load_glb(clip_raw)
    anim = doc_no_trans.gltf["animations"][0]
    anim["channels"] = [ch for ch in anim["channels"] if ch["target"]["path"] != "translation"]
    src_path = tmp_path / "no_hips_trans.glb"
    src_path.write_bytes(motion_edit._dump_glb(doc_no_trans))
    dst_path = tmp_path / "tall_hero.glb"
    dst_path.write_bytes(_skinned_humanoid_model_bytes(scale=1.25))

    retargeted = motion_edit.retarget_motion(
        src_path,
        dst_path,
        ground_feet=True,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
    )
    ret_doc = motion_edit._load_glb(retargeted)
    paths = [ch["target"]["path"] for ch in ret_doc.gltf["animations"][0]["channels"]]
    assert "translation" in paths
    kin = motion_quality.evaluate_glb_kinematics(retargeted, skeleton_standard="assetstudio_engine")
    assert kin["maxGroundPenetrationMeters"] < 0.03


def test_a3_weapon_socket_constraint_secondary_hand_ik_and_anti_clip(tmp_path: Path):
    # Right arm raises in front of chest; left arm hangs out to the side (far from right hand)
    src_bytes = _humanoid_clip_bytes(
        name="two_handed_greatsword",  # counterexample name!
        n_frames=16,
        quat_fn=lambda i, t: {
            "RightUpperArm": _q_euler_deg(0.0, -75.0, -25.0),
            "RightLowerArm": _q_euler_deg(0.0, -35.0, 0.0),
            "LeftUpperArm": _q_euler_deg(0.0, 0.0, 20.0),
        },
    )
    src_path = tmp_path / "two_handed_greatsword.glb"
    src_path.write_bytes(src_bytes)
    dst_path = tmp_path / "fighter.glb"
    dst_path.write_bytes(_skinned_humanoid_model_bytes(scale=1.0, a_pose=False))

    def _measure_hand_gap(glb_bytes: bytes, grip_off: list[float]) -> float:
        clip = motion_edit._SampledClip(
            motion_edit._load_glb(glb_bytes), 0, 30.0, skeleton_standard="assetstudio_engine"
        )
        w = clip.world()
        rh = clip.rig["right_hand"]
        lh = clip.rig["left_hand"]
        g = np.asarray(grip_off, dtype=np.float64)
        dists = []
        for fi in range(len(clip.times)):
            m_rh = w[rh][fi]
            tgt = m_rh[:3, 3] + m_rh[:3, :3] @ g
            p_lh = w[lh][fi, :3, 3]
            dists.append(float(np.linalg.norm(tgt - p_lh)))
        return float(np.mean(dists))

    grip_offset = [0.05, -0.05, 0.0]
    # Counterexample: clip name alone ("two_handed_greatsword") without socketConstraints does NOT pull left hand
    without_socket = motion_edit.retarget_motion(
        src_path,
        dst_path,
        align_rest_pose=False,
        ground_feet=False,
        anti_clip=False,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
    )
    gap_before = _measure_hand_gap(without_socket, grip_offset)
    assert gap_before > 0.35

    # Explicit SocketConstraint pulls left_hand cleanly onto the right_hand weapon grip + tests collision capsule
    constraints = [
        {
            "id": "staff_main",
            "primaryBone": "right_hand",
            "localOffset": [0.0, 0.0, 0.0],
            "localRotationDeg": [0.0, 0.0, 0.0],
            "secondaryHand": {
                "bone": "left_hand",
                "gripOffset": grip_offset,
                "weight": 1.0,
            },
            "collisionCapsules": [
                {"start": [0.0, -0.45, 0.0], "end": [0.0, 0.45, 0.0], "radius": 0.04}
            ],
        }
    ]
    with_socket = motion_edit.retarget_motion(
        src_path,
        dst_path,
        align_rest_pose=False,
        ground_feet=False,
        anti_clip=True,
        socket_constraints=constraints,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
    )
    gap_after = _measure_hand_gap(with_socket, grip_offset)
    assert gap_after < gap_before * 0.45

    # Also verify MotionDocumentModel accepts and applies socketConstraints directly
    doc_out = motion_edit.apply_motion_document(
        src_path,
        {
            "assetId": "a1",
            "socketConstraints": constraints,
        },
        skeleton_standard="assetstudio_engine",
    )
    assert _measure_hand_gap(doc_out, grip_offset) < gap_before * 0.45


def test_a3_non_humanoid_quadruped_and_mechanical_crane_retargeting(tmp_path: Path):
    # Unrelated non-humanoid rig #1: Quadruped + 3-bone tail
    quad_joints = [
        ("Pelvis", None, (0.0, 0.70, 0.0)),
        ("Spine", 0, (0.0, 0.05, 0.35)),
        ("Neck", 1, (0.0, 0.15, 0.25)),
        ("Head", 2, (0.0, 0.10, 0.20)),
        ("Tail_01", 0, (0.0, 0.02, -0.25)),
        ("Tail_02", 4, (0.0, 0.0, -0.22)),
        ("Tail_03", 5, (0.0, 0.0, -0.20)),
        ("LeftFrontUpperLeg", 1, (0.16, -0.10, 0.0)),
        ("LeftFrontLowerLeg", 7, (0.0, -0.30, 0.0)),
        ("LeftFrontPaw", 8, (0.0, -0.28, 0.0)),
        ("RightFrontUpperLeg", 1, (-0.16, -0.10, 0.0)),
        ("RightFrontLowerLeg", 10, (0.0, -0.30, 0.0)),
        ("RightFrontPaw", 11, (0.0, -0.28, 0.0)),
        ("LeftHindUpperLeg", 0, (0.16, -0.10, 0.0)),
        ("LeftHindLowerLeg", 13, (0.0, -0.30, 0.0)),
        ("LeftHindPaw", 14, (0.0, -0.28, 0.0)),
        ("RightHindUpperLeg", 0, (-0.16, -0.10, 0.0)),
        ("RightHindLowerLeg", 16, (0.0, -0.30, 0.0)),
        ("RightHindPaw", 17, (0.0, -0.28, 0.0)),
    ]

    def _quad_rot(name: str, fi: int, t: float) -> np.ndarray | None:
        if name.startswith("Tail_"):
            return _q_euler_deg(0.0, 22.0 * math.sin(2.0 * math.pi * fi / 12.0), 0.0)
        if "UpperLeg" in name:
            return _q_euler_deg(25.0 * math.cos(2.0 * math.pi * fi / 12.0), 0.0, 0.0)
        return None

    def _quad_trans(name: str, n: int, times: np.ndarray, offset: tuple[float, float, float]):
        if name != "Pelvis":
            return None
        out = np.tile(np.asarray(offset, dtype=np.float32), (n, 1))
        out[:, 2] += 0.5 * times
        return out

    src_quad = tmp_path / "wolf_run.glb"
    dst_quad = tmp_path / "panther_rig.glb"
    src_quad.write_bytes(
        _build_custom_skeleton_glb(quad_joints, with_skin=False, n_frames=12, rot_fn=_quad_rot, trans_fn=_quad_trans)
    )
    # Slightly larger target quadruped with different naming convention on tail/legs
    dst_quad_joints = [
        ("Hips", None, (0.0, 0.85, 0.0)),
        ("Spine", 0, (0.0, 0.06, 0.42)),
        ("Neck", 1, (0.0, 0.18, 0.30)),
        ("Head", 2, (0.0, 0.12, 0.24)),
        ("Tail_1", 0, (0.0, 0.03, -0.30)),
        ("Tail_2", 4, (0.0, 0.0, -0.26)),
        ("Tail_3", 5, (0.0, 0.0, -0.24)),
        ("FrontUpperLeg_L", 1, (0.20, -0.12, 0.0)),
        ("FrontLowerLeg_L", 7, (0.0, -0.36, 0.0)),
        ("FrontPaw_L", 8, (0.0, -0.34, 0.0)),
        ("FrontUpperLeg_R", 1, (-0.20, -0.12, 0.0)),
        ("FrontLowerLeg_R", 10, (0.0, -0.36, 0.0)),
        ("FrontPaw_R", 11, (0.0, -0.34, 0.0)),
        ("HindUpperLeg_L", 0, (0.20, -0.12, 0.0)),
        ("HindLowerLeg_L", 13, (0.0, -0.36, 0.0)),
        ("HindPaw_L", 14, (0.0, -0.34, 0.0)),
        ("HindUpperLeg_R", 0, (-0.20, -0.12, 0.0)),
        ("HindLowerLeg_R", 16, (0.0, -0.36, 0.0)),
        ("HindPaw_R", 17, (0.0, -0.34, 0.0)),
    ]
    dst_quad.write_bytes(_build_custom_skeleton_glb(dst_quad_joints, with_skin=True, n_frames=0))

    # Without an explicit rig profile, inspect_target_rig does NOT guess rigType from bone names,
    # and retarget_motion fails loudly with RIG_MAP_REQUIRED.
    from core_daemon.store import Problem

    rig_info = motion_edit.inspect_target_rig(dst_quad)
    assert rig_info["rigType"] == "unknown"
    assert len(rig_info["hierarchy"]) == len(dst_quad_joints)
    with pytest.raises(Problem) as err:
        motion_edit.retarget_motion(src_quad, dst_quad, ground_feet=False, anti_clip=False)
    assert err.value.code == "RIG_MAP_REQUIRED"

    quad_src_profile = {
        "version": 2,
        "rigType": "quadruped",
        "rootBone": "Pelvis",
        "slotMap": {
            "hips": "Pelvis",
            "spine": "Spine",
            "neck": "Neck",
            "head": "Head",
            "tail_1": "Tail_01",
            "tail_2": "Tail_02",
            "tail_3": "Tail_03",
            "left_front_upper_leg": "LeftFrontUpperLeg",
            "left_front_lower_leg": "LeftFrontLowerLeg",
            "left_front_paw": "LeftFrontPaw",
            "right_front_upper_leg": "RightFrontUpperLeg",
            "right_front_lower_leg": "RightFrontLowerLeg",
            "right_front_paw": "RightFrontPaw",
            "left_hind_upper_leg": "LeftHindUpperLeg",
            "left_hind_lower_leg": "LeftHindLowerLeg",
            "left_hind_paw": "LeftHindPaw",
            "right_hind_upper_leg": "RightHindUpperLeg",
            "right_hind_lower_leg": "RightHindLowerLeg",
            "right_hind_paw": "RightHindPaw",
        },
    }
    quad_dst_profile = {
        "version": 2,
        "rigType": "quadruped",
        "rootBone": "Hips",
        "slotMap": {
            "hips": "Hips",
            "spine": "Spine",
            "neck": "Neck",
            "head": "Head",
            "tail_1": "Tail_1",
            "tail_2": "Tail_2",
            "tail_3": "Tail_3",
            "left_front_upper_leg": "FrontUpperLeg_L",
            "left_front_lower_leg": "FrontLowerLeg_L",
            "left_front_paw": "FrontPaw_L",
            "right_front_upper_leg": "FrontUpperLeg_R",
            "right_front_lower_leg": "FrontLowerLeg_R",
            "right_front_paw": "FrontPaw_R",
            "left_hind_upper_leg": "HindUpperLeg_L",
            "left_hind_lower_leg": "HindLowerLeg_L",
            "left_hind_paw": "HindPaw_L",
            "right_hind_upper_leg": "HindUpperLeg_R",
            "right_hind_lower_leg": "HindLowerLeg_R",
            "right_hind_paw": "HindPaw_R",
        },
    }

    quad_ret = motion_edit.retarget_motion(
        src_quad,
        dst_quad,
        source_rig_profile=quad_src_profile,
        bone_map=quad_dst_profile,
        ground_feet=False,
        anti_clip=False,
    )
    quad_doc = motion_edit._load_glb(quad_ret)
    channels = quad_doc.gltf["animations"][0]["channels"]
    animated_names = {quad_doc.gltf["nodes"][c["target"]["node"]]["name"] for c in channels}
    assert {"Hips", "Tail_1", "Tail_2", "Tail_3", "FrontUpperLeg_L", "HindUpperLeg_R"} <= animated_names
    assert any(c["target"]["path"] == "translation" for c in channels)

    # Unrelated non-humanoid rig #2: Custom 3-bone mechanical crane with arbitrary bone names via v2 rig profile
    store = Store(tmp_path / "store_v2")
    crane_src = tmp_path / "crane_motion.glb"
    crane_dst = tmp_path / "crane_target.glb"
    crane_src.write_bytes(
        _build_custom_skeleton_glb(
            [("ArmBase", None, (0.0, 0.0, 0.0)), ("ArmBoom", 0, (0.0, 1.0, 0.0)), ("ArmJib", 1, (0.0, 1.0, 0.0))],
            with_skin=False,
            n_frames=10,
            rot_fn=lambda nm, fi, t: _q_euler_deg(0.0, 0.0, 4.0 * fi) if nm == "ArmBoom" else None,
            trans_fn=lambda nm, n, times, off: np.column_stack([times * 0.2, np.zeros(n), np.zeros(n)]) if nm == "ArmBase" else None,
        )
    )
    crane_dst.write_bytes(
        _build_custom_skeleton_glb(
            [("TurretRoot", None, (0.0, 0.0, 0.0)), ("MainGantry", 0, (0.0, 1.5, 0.0)), ("HookTip", 1, (0.0, 1.2, 0.0))],
            with_skin=True,
            n_frames=0,
        )
    )

    v2_profile = {
        "version": 2,
        "rigType": "custom",
        "rootBone": "TurretRoot",
        "slotMap": {},
        "directPairs": {
            "ArmBase": "TurretRoot",
            "ArmBoom": "MainGantry",
            "ArmJib": "HookTip",
        },
        "chains": [["TurretRoot", "MainGantry", "HookTip"]],
    }
    motion_doc.save_bone_map(store, "crane_model_1", v2_profile)
    loaded_v2 = motion_doc.load_rig_profile(store, "crane_model_1")
    assert loaded_v2 is not None and loaded_v2["directPairs"]["ArmBoom"] == "MainGantry"

    crane_ret = motion_edit.retarget_motion(crane_src, crane_dst, bone_map=loaded_v2, ground_feet=False)
    crane_doc = motion_edit._load_glb(crane_ret)
    crane_ch = crane_doc.gltf["animations"][0]["channels"]
    crane_targets = {(crane_doc.gltf["nodes"][c["target"]["node"]]["name"], c["target"]["path"]) for c in crane_ch}
    assert ("TurretRoot", "translation") in crane_targets
    assert ("MainGantry", "rotation") in crane_targets
    assert ("HookTip", "rotation") in crane_targets


@pytest.mark.blender
def test_a3_real_blender_draco_decompression_and_retarget(tmp_path: Path):
    """End-to-end test: generate a real KHR_draco_mesh_compression GLB in Blender, then load and decompress transparently."""
    draco_glb = tmp_path / "draco_cube.glb"
    blender.run_source(
        f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1.0)
bpy.ops.export_scene.gltf(
    filepath=r"{draco_glb}",
    export_format="GLB",
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=4,
)
""",
        {}, cwd=tmp_path, what="fixture", timeout=60,
    )
    raw = draco_glb.read_bytes()
    info = glb_codec.inspect_glb_compression(raw)
    assert info["compressed"] is True and "KHR_draco_mesh_compression" in info["extensions"]

    # Transparent decompression via motion_edit._load_glb
    doc = motion_edit._load_glb(draco_glb)
    assert "KHR_draco_mesh_compression" not in (doc.gltf.get("extensionsRequired") or [])
    assert len(doc.gltf.get("meshes") or []) >= 1

    # Also verify motion_library.import_mocap_file stores uncompressed GLB
    store = Store(tmp_path / "draco_store")
    res = motion_library.import_mocap_file(store, draco_glb, name="draco_imported.glb")
    assert res["ok"] is True and res["decompressed"] is True
    stored_bytes = store.read_asset_bytes(res["asset"]["id"])
    assert glb_codec.inspect_glb_compression(stored_bytes)["compressed"] is False

