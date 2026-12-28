"""The geometry operations of blender_session, run in a real Blender."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core_daemon.fidelity import _iou, load_view
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from blender_env import has_blender

pytestmark = pytest.mark.skipif(not has_blender(), reason="Blender executable not available")


def _session(tmp_path: Path, session_id: str):
    tool = create_compact_mcp(Store(tmp_path / "data"))._tool_manager.get_tool("model_3d")

    def call(op: str, **params) -> dict:
        return asyncio.run(tool.fn(action="blender_session", params={"session_id": session_id, "op": op, **params}))

    return call


def _solid(result: dict) -> dict:
    """The part an operation made, which must be closed and manifold."""
    assert result["ok"] is True, result
    part = result["data"]["part"]
    assert part["isClosed"] is True and part["nonManifoldEdges"] == 0
    return part


def _rasterize_outline(view: str, poly: list[list[float]], size: int = 256) -> np.ndarray:
    """Rasterize a 2D world outline in the view's image orientation (top: u=+Y,v=+X; side: u=+Y,v=-Z; front: u=+X,v=-Z)."""
    pts = np.asarray(poly, dtype=np.float64)
    us, vs = (pts[:, 1], pts[:, 0]) if view == "top" else (pts[:, 0], -pts[:, 1])
    u0, u1 = float(us.min()), float(us.max())
    v0, v1 = float(vs.min()), float(vs.max())
    span = max(u1 - u0, v1 - v0, 1e-6)
    sc = (size - 32.0) / span
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    c = size * 0.5
    px_pts = [(c + (u - cu) * sc, c + (v - cv) * sc) for u, v in zip(us, vs)]
    im = Image.new("L", (size, size), 0)
    ImageDraw.Draw(im).polygon(px_pts, fill=255)
    return np.asarray(im) > 127


def _fit_mask_square(mask: np.ndarray, size: int = 256) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return np.zeros((size, size), dtype=bool)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    sw, sh = x1 - x0, y1 - y0
    sc = (size - 32.0) / max(sw, sh)
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    sub = Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)
    out = np.zeros((size, size), dtype=bool)
    out[oy : oy + nh, ox : ox + nw] = np.asarray(sub) >= 128
    return out


SQUARE = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]


def test_extrude_outline_square_and_replace_guard(tmp_path: Path) -> None:
    call = _session(tmp_path, "extrude")
    block = {"part_id": "block_a", "view": "top", "outline": SQUARE}
    part = _solid(call("extrude_outline", **block, depth=[0.0, 0.8]))
    assert part["partId"] == "block_a" and part["quadRatio"] >= 0.99
    assert part["bounds"]["size"] == pytest.approx([1.0, 1.0, 0.8], rel=0.005)
    assert part["bounds"]["z"] == pytest.approx([0.0, 0.8], abs=0.004)
    # A part that exists is only overwritten on request.
    assert call("extrude_outline", **block, depth=[0.0, 1.2])["ok"] is False
    part = _solid(call("extrude_outline", **block, depth=[0.0, 1.2], replace=True))
    assert part["bounds"]["size"][2] == pytest.approx(1.2, rel=0.005)


def test_revolved_and_lofted_parts_are_closed_and_all_quads(tmp_path: Path) -> None:
    call = _session(tmp_path, "sections")
    part = _solid(call("revolve_outline", part_id="cyl_a", axis="z", center=[0.1, -0.2], segments=32,
                       profile=[[0.0, 0.0], [0.35, 0.0], [0.35, 1.1], [0.0, 1.1]]))
    assert part["partId"] == "cyl_a" and part["quadRatio"] == 1.0
    assert part["bounds"]["size"] == pytest.approx([0.7, 0.7, 1.1], rel=0.01)

    def ring(points, radius):
        return [[radius * math.cos(2 * math.pi * i / points), radius * math.sin(2 * math.pi * i / points)] for i in range(points)]

    # The sections have 4, 6 and 8 points.
    part = _solid(call("loft_sections", part_id="loft_a", axis="z", closed_ends=True, sections=[
        {"t": 0.0, "outline": SQUARE}, {"t": 0.6, "outline": ring(6, 0.45)}, {"t": 1.2, "outline": ring(8, 0.25)}]))
    assert part["quadRatio"] == 1.0
    assert part["bounds"]["z"] == pytest.approx([0.0, 1.2], abs=0.005)


@pytest.mark.parametrize("mode, options, bar", [
    ("boolean", {}, 0.98), ("voxel", {"resolution": 64, "smooth": 0.0}, 0.95)])
def test_intersected_outlines_match_every_view(tmp_path: Path, mode: str, options: dict, bar: float) -> None:
    outlines = {
        "top": SQUARE,
        "side": [[-0.5, 0.0], [0.5, 0.0], [0.5, 0.4], [0.0, 0.4], [0.0, 1.0], [-0.5, 1.0]],
        "front": [[-0.5, 0.0], [0.5, 0.0], [0.5, 1.0], [-0.5, 1.0]],
    }
    shots = [{"name": view, "preset": view, "width": 384, "height": 384, "samples": 4} for view in outlines]
    result = _session(tmp_path, mode)("intersect_outlines", part_id="l_shape", outlines=outlines, mode=mode, shots=shots,
                                      samples=4, **options)
    part = _solid(result)
    assert mode == "boolean" or part["quadRatio"] == 1.0
    for view, outline in outlines.items():
        _, rendered = load_view(result["data"]["captures"][view], is_ref=False)
        iou = _iou(_rasterize_outline(view, outline, 256), _fit_mask_square(rendered, 256))
        assert iou >= bar, f"{view} IoU={iou:.4f}"


def test_hull_section_and_envelope_check(tmp_path: Path) -> None:
    call = _session(tmp_path, "envelope")
    _solid(call("extrude_outline", part_id="Carved_BaseMesh", view="top", outline=SQUARE, depth=[0.0, 1.0]))
    # The object to cut has to be named.
    assert call("hull_section", axis="z", at=0.5)["ok"] is False
    cut = call("hull_section", axis="z", at=0.5, object="Carved_BaseMesh")
    assert cut["ok"] is True
    assert cut["data"]["hullSection"]["loopCount"] >= 1 and len(cut["data"]["hullSection"]["loops"][0]) >= 4

    # Half of this block stands outside the hull, and half of the hull stays uncovered.
    _solid(call("extrude_outline", part_id="protruding_block", view="top", depth=[0.0, 1.0],
                outline=[[0.0, -0.5], [1.0, -0.5], [1.0, 0.5], [0.0, 0.5]]))
    checked = call("envelope_check", hull_object="Carved_BaseMesh", parts=["protruding_block"], resolution=40)
    assert checked["ok"] is True
    env = checked["data"]["envelopeCheck"]
    [part] = env["parts"]
    assert part["partId"] == "protruding_block" and part["excessRatio"] == pytest.approx(0.5, abs=0.08)
    assert env["uncoveredRatio"] == pytest.approx(0.5, abs=0.08)
    assert env["maxExcessBbox"] is not None and env["maxUncoveredBbox"] is not None


def test_a_session_script_builds_with_the_modelling_kernel(tmp_path: Path) -> None:
    call = _session(tmp_path, "kernel")
    _solid(call("extrude_outline", part_id="block_a", view="top", outline=SQUARE, depth=[0.0, 0.8]))
    script = (
        "import bpy\n"
        "from studio_forms import Part, mat, finish, Z, VIEWS\n"
        "assert VIEWS is None\n"
        "Part('Knob', (0, 0, 1)).turn((0, 0, 1), Z, [(0, .1), (.2, .1)], mat('Brass', 'b08d57', 1, .3), n=24)\n"
        "finish()\n"
        "assert {'block_a', 'Knob'} <= {o.name for o in bpy.data.objects if o.type == 'MESH'}\n"
    )
    done = call("exec", script=script)
    assert done["ok"] is True, done
    # The parts are in the session now, beside what was there.
    left = call("exec", script="import bpy\nassert {'block_a', 'Knob'} <= {o.name for o in bpy.data.objects}\n"
                               "assert bpy.data.objects['Knob'].data.materials[0].name == 'Brass'\n")
    assert left["ok"] is True, left

    # What reads drawings says so instead of building something else.
    drawn = call("exec", script="from studio_forms import Part, mat\n"
                                "Part('Lid').trace(mat('Tin', '808080'), 'front', depth=(-.1, .1))\n")
    assert drawn["ok"] is False and "turnaround drawings" in str(drawn["error"]), drawn


def test_a_build_script_has_the_same_kernel(tmp_path: Path) -> None:
    tool = create_compact_mcp(Store(tmp_path / "data"))._tool_manager.get_tool("model_3d")
    script = ("from studio_forms import Part, mat, finish\n"
              "Part('Step').box((0, 0, .1), (1, .4, .2), mat('Stone', '777777'))\nfinish()\n")
    built = asyncio.run(tool.fn(action="blender_build", params={"script": script, "name": "Step", "category": "scene_prop", "bake_ao": False, "render_4view": False}))
    assert built["ok"] is True, built
