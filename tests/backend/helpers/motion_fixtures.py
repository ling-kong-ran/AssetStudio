"""What the motion tests share: reading the tracks of a clip, waiting for a job, and skeletons that are no person."""
from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
import pytest

from core_daemon import motion_edit


def sampler(doc, bone: str, path: str, clip: int = 0) -> dict[str, Any]:
    animation = doc.gltf["animations"][clip]
    node = next(i for i, item in enumerate(doc.gltf["nodes"]) if item["name"] == bone)
    channel = next(c for c in animation["channels"] if c["target"] == {"node": node, "path": path})
    return animation["samplers"][channel["sampler"]]


def track(doc, bone: str, path: str, clip: int = 0) -> np.ndarray:
    """The values of one channel, a row per key."""
    return motion_edit._read_accessor(doc, sampler(doc, bone, path, clip)["output"])


def stamps(doc, bone: str, path: str, clip: int = 0) -> np.ndarray:
    """The seconds at which one channel has its keys."""
    return motion_edit._read_accessor(doc, sampler(doc, bone, path, clip)["input"]).ravel()


def job_of(client, response, seconds: float = 30.0) -> dict[str, Any]:
    """The production job a request started, once it is over."""
    assert response.status_code == 200, response.text
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        job = client.get("/production/jobs/" + response.json()["jobId"]).json()
        if job["status"] in ("failed", "succeeded"):
            return job
        time.sleep(0.05)
    pytest.fail("the production job did not end")


def asset_of(client, response) -> dict[str, Any]:
    job = job_of(client, response)
    assert job["status"] == "succeeded", job
    return job["asset"]


def skeleton(joints: Sequence[tuple[str, int | None, Sequence[float]]], *, frames: int = 0,
             turns: Callable[[str, int], Sequence[float] | None] | None = None,
             places: Callable[[str, int], Sequence[float] | None] | None = None) -> bytes:
    """A GLB of `joints`: (name, number of its parent, metres from it). With `frames` it is a clip at 30 per second in which
    `turns(name, frame)` has the degrees around x, y and z and `places(name, frame)` the metres from the parent; without,
    a character with a skin."""
    nodes: list[dict[str, Any]] = [{"name": name, "translation": [float(v) for v in offset]} for name, _, offset in joints]
    for number, (_, parent, _) in enumerate(joints):
        if parent is not None:
            nodes[parent].setdefault("children", []).append(number)
    doc = motion_edit._GLBDocument(
        gltf={"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
              "buffers": [{"byteLength": 0}], "bufferViews": [], "accessors": []},
        bin_data=bytearray(), has_bin_chunk=True, extra_chunks=[])
    if not frames:
        doc.gltf["skins"] = [{"joints": list(range(len(nodes)))}]
        return motion_edit._dump_glb(doc)
    clock = motion_edit._append_float32_accessor(doc, np.arange(frames) / 30, "SCALAR")
    animation: dict[str, Any] = {"name": "clip", "samplers": [], "channels": []}

    def add(node: int, path: str, rows: list, kind: str) -> None:
        animation["channels"].append({"sampler": len(animation["samplers"]), "target": {"node": node, "path": path}})
        animation["samplers"].append({
            "input": clock, "interpolation": "LINEAR",
            "output": motion_edit._append_float32_accessor(doc, np.asarray(rows, dtype=float), kind)})

    for node, (name, _, _) in enumerate(joints):
        degrees = [turns(name, frame) if turns else None for frame in range(frames)]
        add(node, "rotation", [motion_edit._euler_xyz_deg_to_quat(*(row or (0, 0, 0))) for row in degrees], "VEC4")
        if places and places(name, 0) is not None:
            add(node, "translation", [places(name, frame) for frame in range(frames)], "VEC3")
    doc.gltf["animations"] = [animation]
    return motion_edit._dump_glb(doc)
