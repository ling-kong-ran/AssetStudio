"""Replay archived emitter parameters with explicit fixture timing and bounds.

These are regression examples after the first review. The assertions cover motion,
scale and delivery. They cannot evaluate art direction or model generalization.
"""

import json
import math
from pathlib import Path

import pytest

from core_daemon import vfx_design, vfx_native

DATA = Path(__file__).parents[2] / "docs/vfx-evidence/advection-replay.json"
CASES = json.loads(DATA.read_text(encoding="utf8"))["cases"]


@pytest.mark.parametrize(
    "case,frames,radius,loop,mode",
    [
        (CASES[0], 120, 2, True, "flow"),
        (CASES[1], 60, 3, False, "burst"),
        (CASES[2], 72, 3, False, "trail"),
    ],
    ids=["curved-source", "crystal-shatter", "open-arch"],
)
def test_replay_emitter_brief(case, frames, radius, loop, mode):
    from copy import deepcopy
    response = deepcopy(case["response"])
    timeline = dict(version=1, surface="flow", frames=frames, seed=17, radius=radius, loop=loop)
    if not loop:
        timeline["event"] = 8
    parts = response["parts"]
    for part in parts:
        part.pop("envelope", None)
        if "emitter" in part:
            part["emitter"]["contain"] = True
            guide_r = max((math.hypot(pt[0], pt[2]) for pt in part["emitter"].get("path", ())), default=0.0)
            if guide_r > 1.0:
                part["emitter"]["fit"] = min(float(part["emitter"].get("fit") or 1.0), 0.98 / guide_r)
    if mode == "burst":
        parts[2]["emitter"]["maxBounces"] = 1
    plan = dict(kind=response["kind"], color=response["color"], graph=vfx_design.assemble(timeline, parts))
    clip = vfx_native.scene(plan)
    assert (clip["frames"], clip["radius"], clip["loop"]) == (frames, radius, loop)
    layers = [layer for layer in clip["layers"] if layer["motion"] == "advect"]
    assert layers
    for layer in layers:
        count = layer["count"]
        samples = layer["samples"]
        assert len(samples) == 6 * count * (frames + 1)
        assert len(layer["azimuth"]) == count * (frames + 1)
        if loop:
            assert samples[: 6 * count] == samples[-6 * count :]
        active = [
            samples[j : j + 6]
            for j in range(0, len(samples), 6)
            if min(samples[j + 4 : j + 6]) > 0.002
        ]
        assert active
        assert max(math.hypot(x, z) for x, _, z, *_ in active) <= 1.001
        assert min(s[1] for s in active) >= 0
    emitters = [
        layer.get("emitter", {})
        for layer in plan["graph"]["layers"]
        if layer["motion"] == "advect"
    ]
    assert any(source.get("mode", "flow") == mode for source in emitters)
    if mode == "burst":
        assert clip["event"] == 8
        shard = next(layer for layer in layers if layer["form"] == "shard")
        assert shard["count"] == 24
        field = next(
            layer["emitter"]
            for layer in plan["graph"]["layers"]
            if layer["id"] == shard["id"]
        )
        assert field["maxBounces"] == 1
        assert not any(shard["samples"][4 : 6 * 24 * 9 : 6])
        # Visible trajectories drift to the left of their source after release.
        width = shard["samples"][4::6]
        active_x = [x for x, w in zip(shard["samples"][0::6], width) if w > 0.002]
        assert sum(active_x) / len(active_x) < -0.15
        samples = shard["samples"]
        for i in range(shard["count"]):
            heights = [
                samples[j + 1] - shard["lift"]
                for j in range(i * 6, len(samples), 6 * shard["count"])
                if min(samples[j + 4 : j + 6]) > 0.002
            ]
            # At 30 Hz the exact instant of impact can lie between samples.
            assert 0 <= min(heights) < 0.02
            assert (
                sum(
                    b < a and b < c
                    for a, b, c in zip(heights, heights[1:], heights[2:])
                )
                == 1
            )
    elif mode == "trail":
        # The leading knot crosses the arch and returns to ground level.
        front = next(layer for layer in layers if layer["form"] == "comet")
        stride = 6 * front["count"]
        points = front["samples"]
        assert points[stride] < -0.5 and points[-stride] > 0.5
        assert points[36 * stride + 1] > max(points[1], points[-stride + 1]) + 0.5
    else:
        assert any(len(source.get("path", [])) >= 4 for source in emitters)
        assert all(layer["form"] != "ring" for layer in clip["layers"])
