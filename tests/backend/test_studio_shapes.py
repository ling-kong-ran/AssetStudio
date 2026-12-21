"""Rounded and tapered traces and traced tubes: pure numpy parts here, real builds in Blender."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import studio_views  # noqa: E402

PPM = 200  # pixels per metre in the fixture drawings


def _canvas(width, height):
    image = Image.new("L", (width, height), 0)
    return image, ImageDraw.Draw(image)


def _ladder(width=120, height=200, bar=6):
    image, draw = _canvas(width, height)
    for x in (20, width - 20 - bar):
        draw.rectangle((x, 10, x + bar - 1, height - 11), fill=255)
    for y in (40, 90, 140):
        draw.rectangle((20, y, width - 21, y + bar - 1), fill=255)
    return np.asarray(image) > 0


def _views(path):
    """Front: a shield with a hole on the left, a ladder of 6 px bars on the right. 200 px per metre."""
    image, draw = _canvas(400, 300)
    draw.ellipse((20, 30, 180, 270), fill=255)
    draw.ellipse((80, 120, 120, 170), fill=0)
    draw.polygon([(30, 40), (60, 20), (70, 60)], fill=255)
    front = np.asarray(image) > 0
    front[50:250, 240:360] |= _ladder()
    plain = np.zeros((300, 100), bool)
    plain[20:280, 20:80] = True
    data = {"mask_front": front, "extent_front": (-1, 1, 0, 1.5), "mask_back": front[:, ::-1].copy(),
            "extent_back": (1, -1, 0, 1.5), "mask_side": plain, "extent_side": (-.25, .25, 0, 1.5),
            "mask_top": np.ones((100, 400), bool), "extent_top": (-1, 1, -.25, .25)}
    for view in ("front", "back", "side", "top"):
        mask = data["mask_" + view]
        data["rgb_" + view] = np.where(mask[..., None], 150, 255).astype(np.uint8).repeat(3, axis=2)
    np.savez(path, **{k: np.asarray(v) for k, v in data.items()})
    return front


def _plus(size=101, bar=9):
    mask = np.zeros((size, size), bool)
    middle = size // 2
    mask[middle - bar // 2:middle + bar // 2 + 1, 5:-5] = True
    mask[5:-5, middle - bar // 2:middle + bar // 2 + 1] = True
    return mask


def _ring(size=120, outer=50, inner=42):
    rows, cols = np.mgrid[:size, :size] - (size - 1) / 2
    distance = np.hypot(rows, cols)
    return (distance <= outer) & (distance >= inner)


def _covered(mask, lines, joints=()):
    """Pixel centres within each run's radius of its centre line or inside a joint."""
    rows, cols = np.mgrid[:mask.shape[0], :mask.shape[1]]
    pixels = np.stack([rows.ravel(), cols.ravel()], axis=1).astype(float)
    out = np.zeros(len(pixels), bool)
    for line, radius in lines:
        for p, q in zip(line[:-1], line[1:]):
            d = q - p
            t = np.clip(((pixels - p) @ d) / max(d @ d, 1e-12), 0, 1)
            out |= np.hypot(*(pixels - p - t[:, None] * d).T) <= radius
    for centre, radius in joints:
        out |= np.hypot(*(pixels - centre).T) <= radius
    return out.reshape(mask.shape)


def _grow(mask):
    padded = np.pad(mask, 1)
    return np.any([np.roll(np.roll(padded, dr, 0), dc, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1)], axis=0)[1:-1, 1:-1]


def test_thinning_leaves_one_pixel_lines():
    skeleton = studio_views.thin(_plus())
    assert skeleton.sum() > 150
    padded = np.pad(skeleton, 1)
    count = sum(np.roll(np.roll(padded, dr, 0), dc, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
    count = count[1:-1, 1:-1][skeleton]
    # Two neighbours along the lines, one at the four tips, a few at the crossing.
    assert (count == 2).mean() > .9 and (count == 1).sum() == 4


def test_plus_becomes_four_runs_from_one_junction():
    lines, joints = studio_views.centrelines(_plus())
    assert len(lines) == 4
    centre = [p for p, r in joints if np.hypot(*(np.asarray(p) - 50)) < 3]
    assert len(centre) == 1 and len(joints) == 5
    for line, radius in lines:
        assert radius == pytest.approx(4.5, abs=.5)
        assert np.hypot(*(line[0] - line[-1])) > 35


def test_ring_is_one_closed_run():
    mask = _ring()
    lines, joints = studio_views.centrelines(mask)
    assert len(lines) == 1 and not joints
    line, radius = lines[0]
    assert np.allclose(line[0], line[-1]) and radius == pytest.approx(4, abs=.4)
    assert np.hypot(*(line - 59.5).T) == pytest.approx(46, abs=1.5)


def test_ladder_runs_cover_the_drawing():
    mask = _ladder()
    noisy = mask.copy()
    noisy[60, 26] = True  # a bump on a rail edge must not grow a branch
    noisy[117:122, 100:103] = True  # nor a stub on the other rail
    noisy[5, 5] = True  # nor a speck a tube
    lines, joints = studio_views.centrelines(noisy)
    # Two rails cut at three rungs each, and three rungs.
    assert len(lines) == 11 and len(joints) == 10
    # Within a pixel of the drawing both ways, except the square corners at the rail ends.
    covered = _covered(mask, lines, joints)
    assert not (covered & ~_grow(mask)).any()
    missed = np.argwhere(mask & ~_grow(covered))
    assert all(min(abs(r - 10), abs(r - 189)) <= 1 for r, _ in missed)


def test_profiles():
    assert studio_views.fillet([0, .5, 1, 3], 1).tolist() == pytest.approx([0, .75 ** .5, 1, 1])
    factor = studio_views.taper([(0, 0), (1, 5), (2, 1)], (1, 0), floor=.1)
    assert factor.tolist() == pytest.approx([1, .55, .1])
    square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    hole = [(.5, .5), (1.5, .5), (1.5, 1.5), (.5, 1.5)]
    points = [(.25, 1), (1, 1), (1.75, 1.9), (3, 1)]
    assert studio_views.inside(points, [square, hole]).tolist() == [True, False, True, False]
    assert studio_views.clearance(points, [square, hole]).tolist() == pytest.approx([.25, .5, .1, 1])
    # A handle that stands straight, then bends back: through every pair, flat before the bend, monotone.
    rows = [(0, .09), (.8, .09), (.9, .12), (1, .2)]
    curve = studio_views.bend(np.linspace(-.2, 1.2, 141), rows)
    assert studio_views.bend([r[0] for r in rows], rows).tolist() == pytest.approx([r[1] for r in rows])
    assert np.all(np.diff(curve) >= -1e-12) and curve[:100].tolist() == pytest.approx([.09] * 100)
    assert curve[-1] == pytest.approx(.2)


BUILD = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import bmesh
import numpy as np
from studio_forms import Part, mat, finish

m = mat("M", "808080")
counts = {}
for name, view, depth, box in (("Shield", "front", (0, .1), (-1, 0, 0, 1.5)), ("Ladder", "front", (0, .1), (0, 0, 1, 1.5)),
                               ("All", "front", (-.05, .05), None), ("Side", "side", (-.2, .2), None)):
    part = Part(name)
    part.trace(m, view, depth, box=box)
    counts[name] = [len(part.verts), len(part.faces)]
shield = (-1, 0, 0, 1.5)
Part("Pillow").trace(m, "front", (0, .1), box=shield, round=1)
Part("Rim").trace(m, "front", (0, .1), box=shield, round=.2)
Part("Wedge").trace(m, "front", (0, .1), box=shield, edge="right")
Part("Blade").trace(m, "front", (0, .1), box=shield, round=.3, edge="left")
Part("Tubes").tubes(m, "front", .05, box=(0, 0, 1, 1.5))
Part("Bent").tubes(m, "front", [(.5, 0), (1.2, .3)], box=(0, 0, 1, 1.5))
out = {"counts": counts, "parts": {}}
shapes = {}
for ob in finish(texture=False):
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    xyz = np.array([v.co + ob.location for v in me.vertices])
    tris = np.array([p.vertices[:] for p in me.polygons])
    out["parts"][ob.name] = {"triangles": len(me.polygons), "manifold": all(e.is_manifold for e in bm.edges),
                             "volume": bm.calc_volume(), "y": [float(xyz[:, 1].min()), float(xyz[:, 1].max())]}
    shapes[ob.name + "_xyz"], shapes[ob.name + "_tris"] = xyz, tris
    bm.free()
np.savez(Path(__file__).with_name("shapes.npz"), **shapes)
print("RESULT" + json.dumps(out))
"""


def _silhouette(xyz, tris, scale=4):
    """Front view coverage of a mesh at `scale` times the fixture's pixels."""
    image = Image.new("L", (400 * scale, 300 * scale), 0)
    draw = ImageDraw.Draw(image)
    columns = (xyz[:, 0] + 1) * PPM * scale
    rows = (1.5 - xyz[:, 2]) * PPM * scale
    for tri in tris:
        draw.polygon([(columns[i], rows[i]) for i in tri], fill=255)
    return np.asarray(image) > 0


@pytest.mark.blender
def test_rounded_wedge_and_tube_builds(tmp_path):
    from core_daemon.production import find_blender_executable

    for name in ("studio_forms.py", "studio_views.py"):
        shutil.copyfile(SCRIPTS / name, tmp_path / name)
    front = _views(tmp_path / "views.npz")
    (tmp_path / "controls.json").write_text(json.dumps({"_studio_views": str(tmp_path / "views.npz")}), "utf8")
    (tmp_path / "build.py").write_text(BUILD, "utf8")
    result = subprocess.run([str(find_blender_executable()), "-b", "--factory-startup", "--python-exit-code", "1",
                             "--python", str(tmp_path / "build.py")], cwd=tmp_path, capture_output=True,
                            encoding="utf8", errors="replace", timeout=300, env={**os.environ})
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-1000:]
    report = json.loads(next(line for line in result.stdout.splitlines() if line.startswith("RESULT"))[6:])
    # Plain traces are what they were before rounding and tubes existed.
    assert report["counts"] == {"Shield": [82, 123], "Ladder": [40, 64], "All": [122, 187], "Side": [8, 8]}
    parts = report["parts"]
    assert all(row["manifold"] for row in parts.values()), parts
    shapes = np.load(tmp_path / "shapes.npz")

    def seen(name):
        return _silhouette(shapes[name + "_xyz"], shapes[name + "_tris"])

    flat = seen("Shield")
    for name in ("Pillow", "Rim", "Wedge", "Blade"):
        row = parts[name]
        assert row["triangles"] < 5000 and 0 < row["volume"] < parts["Shield"]["volume"], (name, row)
        assert (seen(name) ^ flat).sum() < .002 * flat.sum(), name
    # A fully rounded section holds well under the slab's volume, a rounded rim a little less.
    assert parts["Pillow"]["volume"] < .8 * parts["Shield"]["volume"] < parts["Rim"]["volume"]
    assert parts["Wedge"]["volume"] == pytest.approx(.53 * parts["Shield"]["volume"], rel=.05)
    # Tubes are round: as deep as they are wide, and within the drawing's tolerance in the front view.
    tubes = parts["Tubes"]
    assert tubes["y"][1] - tubes["y"][0] == pytest.approx(6 / PPM, abs=1.5 / PPM)
    drawn = np.zeros_like(front)
    drawn[:, 200:] = front[:, 200:]
    covered = _silhouette(shapes["Tubes_xyz"], shapes["Tubes_tris"], scale=1)
    assert not (covered & ~_grow(_grow(drawn))).any() and not (drawn & ~_grow(_grow(covered))).any()
    assert (covered ^ drawn).sum() < .25 * drawn.sum()
    # The same ladder leaning back with height.
    assert parts["Bent"]["y"][1] == pytest.approx(.3, abs=.02)
