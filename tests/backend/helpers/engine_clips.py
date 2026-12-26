"""Clips and characters on the app's own 17-joint skeleton (`skeletonStandard` "assetstudio_engine"), built from the
angles of its joints."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from core_daemon import motion_edit, motion_engine

STANDARD = "assetstudio_engine"
Row = Sequence[float]


def engine_clip(name: str = "clip", *, frames: int = 30, times: Sequence[float] | None = None,
                hips: Sequence[Row] | None = None, turns: Mapping[str, Sequence[Row]] | None = None) -> bytes:
    """A GLB without a body. Keys lie at `times` (seconds), or on `frames` frames at 30 per second. `hips` has the metres
    from where the hips rest, `turns` the degrees around x, y and z of each joint, both with one row per key. What is not
    given rests in the T-pose."""
    stamps = np.arange(frames) / 30 if times is None else np.asarray(times, dtype=float)
    places = np.zeros((len(stamps), 3)) if hips is None else np.asarray(hips, dtype=float)
    quats = {joint: np.tile([0.0, 0.0, 0.0, 1.0], (len(stamps), 1)) for joint in motion_engine.JOINT_ORDER}
    for joint, rows in (turns or {}).items():
        quats[joint] = np.array([motion_edit._euler_xyz_deg_to_quat(*row) for row in rows])
    return motion_engine._build_glb(name, stamps, places + motion_engine.JOINTS["Hips"]["offset"], quats)


def engine_character(scale: float = 1.0, *, a_pose: bool = False, names: Mapping[str, str] | None = None) -> bytes:
    """A character with a skin and no clip. `a_pose` lets its arms hang, `names` calls its bones something else."""
    doc = motion_edit._load_glb(engine_clip(frames=2))
    nodes = doc.gltf["nodes"]
    for node in nodes:
        node["translation"] = [value * scale for value in node["translation"]]
        if a_pose and node["name"] in ("LeftLowerArm", "RightLowerArm"):
            node["translation"] = [(0.21 if node["name"] == "LeftLowerArm" else -0.21) * scale, -0.17 * scale, 0.0]
        node["name"] = (names or {}).get(node["name"], node["name"])
    corners = np.array([[0, 0, 0], [0.2, 0, 0], [0, 1.6, 0]], dtype=np.float32) * scale
    body = {"attributes": {"POSITION": motion_edit._append_float32_accessor(doc, corners, "VEC3")}}
    nodes[0]["mesh"] = 0
    doc.gltf.update(meshes=[{"name": "Body", "primitives": [body]}], skins=[{"joints": list(range(len(nodes)))}])
    del doc.gltf["animations"]
    return motion_edit._dump_glb(doc)
