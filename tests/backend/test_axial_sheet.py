"""Evidence, closed topology, UV charts and engine delivery of measured solids."""

import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from core_daemon.axial_sheet import _fit, reconstruct_axial
from core_daemon.component_assembly import assemble_components
from core_daemon.delivery_audit import _geometry, audit_delivery
from core_daemon.engine_lods import build_engine_lods
from core_daemon.local_reconstruction import reference_inputs
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.store import Problem


def _sheet(path, *, axis="Y", hole=True, bad=None, rgb=False):
    y, x = np.mgrid[-96:96, -96:96] + 0.5
    radius = np.hypot(x, y)
    end = radius <= 64
    if bad == "square":
        end = np.maximum(abs(x), abs(y)) <= 64
    if hole:
        end &= np.hypot(x - (18 if bad == "offset" else 0), y) > 16
    if bad == "multiple":
        end &= np.hypot(x + 36, y) > 6
    if bad == "slot":
        end &= ~((abs(x) < 19) & (abs(y + 38) < 1))
    front = (abs(y) <= 48) & (abs(x) <= np.where(y < -20, 34, np.where(y < 34, 48, 64)))
    right = front.copy()
    if bad == "side":
        right = (abs(y) <= 48) & (abs(x) <= 64)
    if bad == "lean":
        front[:85] = np.roll(front[:85], 22, axis=1)
    if bad == "window":
        front[radius < 20] = False
    if bad == "cut":
        front[90:100] = False
    if axis == "Y":
        panels = [front, end, front, right]
    if axis == "X":
        panels = [front, np.rot90(front, 2), np.rot90(right, -1), np.rot90(end, -1)]
    if axis == "Z":
        panels = [front, np.rot90(right, 1), np.rot90(end, 2), np.rot90(front, 1)]
    image = np.zeros((384, 384, 4), dtype=np.uint8)
    image[:, :, :3] = 250
    for i, mask in enumerate(panels):
        cell = image[
            (i // 2) * 192 : (i // 2 + 1) * 192, (i % 2) * 192 : (i % 2 + 1) * 192
        ]
        cell[mask] = [35, 120, 160, 255]
        cell[:, :, 1][mask] += ((y[mask] + 100) % 17).astype(np.uint8)
        if i == 1 and axis == "Y" and not hole:
            cell[radius < 16] = [12, 12, 12, 255]
    im = Image.fromarray(image)
    (im.convert("RGB") if rgb else im).save(path)
    return path


def _topology(path, hole):
    doc = _load_glb(path)
    edges = Counter()
    vertices = set()
    for prim in doc.gltf["meshes"][0]["primitives"]:
        pos, faces = _geometry(doc, prim, np.eye(4))
        normals = _read_accessor(doc, prim["attributes"]["NORMAL"])
        a, b, c = pos[faces].transpose(1, 0, 2)
        assert (
            np.einsum("ij,ikj->ik", np.cross(b - a, c - a), normals[faces]) > 0
        ).all()
        for face in pos[faces]:
            for a, b in zip(face, np.roll(face, 1, axis=0)):
                edges[tuple(a), tuple(b)] += 1
                vertices.add(tuple(a))
    assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
    assert len(vertices) - len(edges) // 2 + len(edges) // 3 == (0 if hole else 2)


@pytest.mark.parametrize(
    "axis,hole,rgb",
    [("Y", True, False), ("Y", False, True), ("X", False, False), ("Z", True, True)],
)
def test_stepped_solid_and_bore_are_supported_by_the_orthographic_views(
    tmp_path, axis, hole, rgb
):
    sheet = _sheet(tmp_path / "views.png", axis=axis, hole=hole, rgb=rgb)
    output = tmp_path / "part.glb"
    report = reconstruct_axial(sheet, output, resolution=48, target_length=2, metallic=0.25, roughness=0.45)
    json.dumps(report, allow_nan=False)
    assert report["axis"] == axis
    assert report["throughHole"] is hole
    assert report["holeDiameter"] == pytest.approx(0.5 if hole else 0, abs=0.01)
    assert report["stepCount"] == 2
    assert report["sizeYUp"]["XYZ".index(axis)] == pytest.approx(1.5)
    _topology(output, hole)
    refs, _ = reference_inputs(sheet, None)
    audit = audit_delivery(output, masks=refs, top_orientation="y_horiz")
    assert min(audit["perViewIoU"].values()) > 96, audit["perViewIoU"]
    assert audit["triangles"] == report["triangles"]
    assert audit["baseColorImageCount"] >= 2
    assert audit["zeroAreaTexturedUVs"] == audit["degenerateTriangles"] == 0
    assert audit["surfaceMaterials"]["invalidMapCount"] == 0
    assert audit["bounds"]["size"] == pytest.approx(report["sizeYUp"])
    if axis == "Y":
        master = tmp_path / "master.glb"
        assemble_components(
            [{"id": "A", "path": output, "sizeYUp": [1, 1, 1], "centerYUp": [1, 2, 3]}],
            master,
        )
        levels = build_engine_lods(
            master, tmp_path / "game", budget=report["triangles"]
        )
        assert len(levels["lods"]) == 3
        for row in levels["lods"]:
            lod = tmp_path / "game" / row["file"]
            assert audit_delivery(lod)["zeroAreaTexturedUVs"] == 0
            _topology(lod, hole)


@pytest.mark.parametrize(
    "bad", ["square", "offset", "multiple", "slot", "side", "lean", "window", "cut"]
)
def test_refuse_inconsistent_or_non_axial_silhouettes(tmp_path, bad):
    sheet = _sheet(tmp_path / "views.png", bad=bad)
    dst = tmp_path / "reject.glb"
    with pytest.raises(Problem) as exc:
        reconstruct_axial(sheet, dst, resolution=48, target_length=1.0, metallic=0.25, roughness=0.45)
    assert exc.value.status == 422
    assert not dst.exists()


@pytest.mark.parametrize("bore", [False, True])
def test_streaks_in_the_mask_are_not_extra_holes_and_shifted_steps_match(bore):
    # Downsampling a bright edge may remove the darker samples between highlights.
    y, x = np.mgrid[-64:64, -64:64] + 0.5
    radius = np.hypot(x, y)
    disk = (radius <= 64) & (radius > (16 if bore else 0))
    streak = (abs(x) < 19) & (abs(y + 38) < 1)
    rgb = np.full((*disk.shape, 3), 110, np.uint8)
    rgb[~disk | streak] = 250
    rgb[streak & (x < -12)] = 173
    # Several short lands shift by one source row in the second projection.
    views = {"top": (rgb, disk & ~streak)}
    for i, key in enumerate(("front", "right")):
        profile = np.where(((y + i) // 16) % 2 == 0, 64, 42)
        views[key] = (rgb, abs(x) < profile)
    recovered, _, _, _, hole, evidence = _fit(views, "Y")
    assert evidence["highlightStreaks"] == 1
    assert np.array_equal(recovered[2][1], disk)
    assert hole == pytest.approx(0.125 if bore else 0.0, abs=0.002)
    # A uniform background slot with identical footprint remains a real opening.
    rgb[streak] = 250
    with pytest.raises(ValueError, match="偏心孔"):
        _fit(views, "Y")


def test_different_panel_scales_do_not_create_steps_on_a_smooth_profile(tmp_path):
    from test_fidelity import _sheet as scaled_sheet

    y, x = np.mgrid[-58:58, -58:58] + 0.5
    side = (abs(y) < 46) & (abs(x) < 35 + 10 * np.cos(y / 10))
    sheet = scaled_sheet(
        {"front": side, "side": side, "top": np.hypot(x, y) < 45},
        tmp_path / "scaled.png",
    )
    dst = tmp_path / "model.glb"
    report = reconstruct_axial(sheet, dst, resolution=72, target_length=0.1, metallic=0.25, roughness=0.45)
    assert report["stepCount"] == 0

    # Omitting metallic/roughness is rejected cleanly.
    with pytest.raises(Problem) as mat_err:
        reconstruct_axial(sheet, tmp_path / "missing_mat.glb", resolution=72, target_length=0.1)
    assert mat_err.value.status == 422
    refs, _ = reference_inputs(sheet, None)
    audit = audit_delivery(dst, masks=refs, top_orientation="y_horiz")
    assert min(audit["perViewIoU"].values()) > 96
    assert audit["uvStretch"]["aboveLimitMappedAreaPct"] < 1.0
    _topology(dst, False)
