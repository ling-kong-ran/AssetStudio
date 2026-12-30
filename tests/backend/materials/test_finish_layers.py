"""Mechanical invariants of world-space contact and material calibration."""

import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from core_daemon import bake_backend as backend
from core_daemon import finish_layers, surface_detail, surface_program
from core_daemon.component_assembly import assemble_components
from core_daemon.motion_edit import _dump_glb, _load_glb, _read_accessor
from core_daemon.solid_model import construct
from core_daemon.solid_surfaces import (
    _normals,
    _smooth_fans,
    export_glb,
    finish_maps,
    validate_palette,
)
from core_daemon.workflow.model3d import engineering
from core_daemon.workflow.types import Cancelled


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_planar_splits_interpolate_only_on_their_side_of_a_crease(reverse):
    from core_daemon import solid_model, solid_ops

    count = 16
    angle = np.arange(count) * (2 * np.pi / count)
    ring = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)
    positions = np.vstack([ring, ring + [0, 0, 2], [[0, 0, 0], [0, 0, 2]]])
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.extend([[i, j, j + count], [i, j + count, i + count],
                      [j, i, 2 * count], [i + count, j + count, 2 * count + 1]])
    shell = solid_model.Shell(
        *solid_ops._triangle_quads(positions, np.asarray(faces), np.full(len(faces), "a")),
        smooth=True, sides=count, detail=0, source=0, interpolate_normals=True,
    )
    if reverse:
        shell = replace(shell, faces=shell.faces.reshape(-1, 3, 4)[:, ::-1].reshape(-1, 4))
    step = solid_model.triangle_split(shell)
    assert step == (1 if reverse else -1)
    quads = shell.points[shell.faces]
    old = _normals(replace(shell, interpolate_normals=False), quads)
    normal = _normals(shell, quads)
    np.testing.assert_array_equal(old[:, 0], normal[:, 0])
    groups = normal.reshape(-1, 3, 4, 3)
    corners = groups[:, :, 0]
    mid = corners + np.roll(corners, step, axis=1)
    center = corners.mean(axis=1)
    np.testing.assert_allclose(groups[:, :, 1], mid / np.linalg.norm(mid, axis=2, keepdims=True))
    np.testing.assert_allclose(groups[:, 0, 2], center / np.linalg.norm(center, axis=1, keepdims=True))
    assert np.max(abs(old - normal)) > .01
    assert np.allclose(abs(normal[:, :, 2]), np.isclose(np.ptp(quads[:, :, 2], axis=1), 0)[:, None])
    np.testing.assert_allclose(np.linalg.norm(normal, axis=-1), 1)
    changed = shell.points.copy()
    changed[shell.faces[0, 2], 1] += .01
    assert not solid_model.triangle_split(replace(shell, points=changed))


def test_smooth_normals_recover_all_lanes_under_reindexing():
    (shell,) = construct(
        [["cylinder", "a", 0, 0, 0, 70, 95, 85, {"n": 40, "bevel": 8}]], [1.7, 1.3, 1.8], high_poly=True
    )
    order = np.arange(len(shell.faces))[::-1]
    shifted = replace(shell, faces=np.roll(shell.faces[order], 1, axis=1))
    first = _normals(shell, shell.points[shell.faces])
    other = _normals(shifted, shifted.points[shifted.faces])
    np.testing.assert_allclose(np.linalg.norm(first, axis=-1), 1.0, atol=1.0e-7)
    np.testing.assert_allclose(np.roll(other[order], -1, axis=1), first, atol=1.0e-7)
    # Quad centres of a 40-sector disc have valence 20. A point-only
    # contact and a 90 degree crease are separate smoothing islands.
    faces = np.array([[0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 7], [0, 8, 9, 10]])
    normal = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]])
    ids = _smooth_fans(faces, normal, 11).reshape(-1, 4)[:, 0]
    assert ids[0] == ids[1] and len(set(ids)) == 3


def test_explicit_surfaces_are_invariant_under_renaming():
    params = ["2c4788", 0.38, 0.51, {"micro": [0.1, 0.2, 0.3]}]
    design = {"palette": {"a": params}}
    result = finish_layers.prepare(design)
    assert result == finish_layers.prepare(result)
    assert result["palette"]["a"] == [*params, 0, 1, 1]
    assert result["surfaceProfile"] == finish_layers.PROFILE
    assert "surfaceProfile" not in design
    for key in ("arbitrary", "transparent", "emissive", "chrome"):
        other = finish_layers.prepare({"palette": {key: params}})
        assert other["palette"][key] == result["palette"]["a"]
        assert not finish_layers.optics(other["palette"][key])
    # Metalness, glow and coverage add no optical extension; only the surface itself does.
    values = ["fcffee", 0.35, 0.1, {}, 1, 0.2, 1]
    assert finish_layers.optics(values) == {}
    values[3] = {"clearcoat": [0.79, 0.06]}
    assert finish_layers.optics(values) == {
        "KHR_materials_clearcoat": {"clearcoatFactor": 0.79, "clearcoatRoughnessFactor": 0.06}
    }


@pytest.mark.parametrize("op", surface_program.OPERATORS)
def test_authored_periodic_fields_preserve_mips_and_channel_variation(op):
    surface = {"layers": [[op, 3, -2, [0.24, -0.16, 0], 0.13, 0.28, 0.05, 0.15]],
               "seed": 13, "micro": [0.05, 0.06, 0.35]}
    values = ["79a1bb", 0.32, 0.42, surface, 0, 1, 1]
    preview = surface_detail.render(values, 512)
    full = surface_detail.render(values, 1024)
    for i in (0, 1):
        np.testing.assert_array_equal(surface_detail.reduce_base(full[i], 512), preview[i])
    assert full[0].std(axis=(0, 1)).max() > 2
    assert full[1][..., 1].std() > 2 and full[1][..., 2].std() > 2
    assert np.ptp(full[2][..., 0]) > 0
    for field in surface_program.fields(surface_program.canonical(surface), 256):
        diff = np.abs(field - np.roll(field, 1, axis=1))
        assert diff[:, 0].mean() <= 8 * diff.mean() + 1.e-5


@pytest.mark.parametrize("color", ["fda224", "000000"])
def test_no_implicit_treatment_on_uniform_inputs(color):
    params = validate_palette({"a": [color, 0.0, 1.0]})["a"]
    assert params[3] == {} and not finish_layers.volume(params)
    for side in (128, 512):
        data = finish_maps(color, 0, 1, {}, 1, side)
        for raw, expected in zip(data, (list(bytes.fromhex(color)), [255, 0, 255], [128, 128, 255]), strict=True):
            actual = np.asarray(Image.open(BytesIO(raw)))
            assert np.all(actual == expected)


@pytest.mark.parametrize("surface", [
    "named_preset", {"tag": "arbitrary"}, {"seed": -1}, {"volume": ["333333", 1, 1]},
    {"layers": [["noise", 0, 0, 0, 0, 0]]}, {"layers": [["feature", 1, 1, 0, 0, 0]]},
    {"micro": [0, 0, float("nan")]}, {"transmission": [0.8, 0]},
])
def test_reject_unknown_or_underspecified_recipes(surface):
    with pytest.raises(ValueError):
        validate_palette({"m": ["445566", 0.4, 0.1, surface]})


def _pair(tmp_path):
    palette = validate_palette(
        {"dark": ["3b2f51", 0.4, 0.6, {"contact": [0.5, 0.0, 0.0]}],
         "clear": ["58b0e0", 0.2, 0.1, {"transmission": [0.58, 1.25], "volume": ["729cb4", 0.5, 0.2]}, 0, 0.62]}
    )
    ops = [["box", "dark", 0, 0, 0, 100, 100, 100, {"bevel": 7, "cap": "clear"}]]
    recipe = {"size": [1, 1, 1], "solids": ops, "palette": palette, "purpose": "highpoly", "density": 1024}
    shells = construct(ops, recipe["size"], high_poly=True)
    src = tmp_path / "part.glb"
    src.write_bytes(export_glb(shells, palette))
    parts = [
        {"id": key, "path": str(src), "centerYUp": [x, 0.0, 0.0], "sizeYUp": [1.0, 1.0, 1.0], "mirrorX": x > 0.0}
        for key, x in (("body", 0.0), ("other", 1.003))
    ]
    out = tmp_path / "pair.glb"
    assemble_components(parts, out)
    return recipe, parts, out


def test_optional_cuda_contact_and_thickness_match_cpu(tmp_path, monkeypatch):
    pytest.importorskip("warp")
    if not backend._get_device() or backend._free_bytes(backend._get_device()) < (600 << 20):
        pytest.skip("no compatible CUDA adapter with free memory")
    _, _, src = _pair(tmp_path)
    monkeypatch.setenv("ASSET_STUDIO_BAKE_BACKEND", "cpu")
    original = finish_layers._sample_layers(_load_glb(src), lambda: None, 10, {})
    monkeypatch.setenv("ASSET_STUDIO_BAKE_BACKEND", "cuda")
    current = finish_layers._sample_layers(_load_glb(src), lambda: None, 10, {})
    assert current[-1] == len(current[0]) and original[-1] == 0
    for key in (0, 2, 3):
        np.testing.assert_allclose(original[key], current[key], atol=0.001)


def test_contact_cancel_is_not_retried_on_cpu(monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_BAKE_BACKEND", "cuda")
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 1:
            raise Cancelled()

    with pytest.raises(Cancelled):
        backend._attempt(check, check)
    assert len(calls) == 2
    assert not backend._lock.locked()


def test_rigid_group_prevents_shadows_on_moving_parts_and_preserves_corners(tmp_path):
    recipe, parts, src = _pair(tmp_path)
    moving = tmp_path / "moving.glb"
    fixed = tmp_path / "fixed.glb"
    original = src.read_bytes()
    a = finish_layers.write(src, fixed, lambda: None)
    b = finish_layers.write(src, moving, lambda: None, joints={"other": {"parent": "body", "type": "hinge"}})
    assert src.read_bytes() == original
    assert a["occlusion"] > b["occlusion"] + 0.001
    doc = _load_glb(fixed)
    assert set(doc.gltf["extensionsUsed"]) >= {
        "KHR_materials_volume",
        "KHR_materials_ior",
        "KHR_materials_transmission",
    }
    assert "extensions" not in next(m for m in doc.gltf["materials"] if m["name"] == "dark")
    original = _load_glb(src)
    for i, mesh in enumerate(doc.gltf["meshes"]):
        for j, p in enumerate(mesh["primitives"]):
            old = original.gltf["meshes"][i]["primitives"][j]["attributes"]
            assert {**old, "COLOR_0": p["attributes"]["COLOR_0"]} == p["attributes"]
            c = _read_accessor(doc, p["attributes"]["COLOR_0"])
            assert c.min() > 0 and c.max() <= 1.0
    with pytest.raises(ValueError, match="already"):
        finish_layers.layer(doc)
    color, _ = engineering._read_layers(fixed, a["version"])
    archive = tmp_path / "arrays.npz"
    slots, dim = engineering._arrays(recipe, archive, parts, color)
    np.testing.assert_allclose(dim, 1.0)
    with np.load(archive) as npz:
        values = npz["tint"].reshape(2, -1, 4, 3)
        for i, p in enumerate(parts):
            for f, k in enumerate(slots.values()):
                np.testing.assert_allclose(values[i, npz["material"] == f], color[p["id"]][k], atol=1.0e-6)


def test_rigid_parent_loop_is_invalid():
    with pytest.raises(ValueError, match="cyclic"):
        finish_layers._rigid_group("a", {"a": {"type": "fixed", "parent": "a"}})


def test_asset_extras_are_interchange_strings_with_legacy_readback(tmp_path):
    _, _, src = _pair(tmp_path)
    output = tmp_path / "source.glb"
    stats = finish_layers.write(src, output, lambda: None)
    doc = _load_glb(output)
    metadata = doc.gltf["asset"]["extras"]
    assert isinstance(metadata["studioLayers"], str)
    values = json.loads(metadata["studioLayers"])
    assert values == {k: v for k, v in stats.items() if k != "cudaCorners"}
    metadata["studioLayers"] = values
    output.write_bytes(_dump_glb(doc))
    colors, _ = engineering._read_layers(output, stats["version"])
    assert colors
    with pytest.raises(ValueError, match="already"):
        finish_layers.layer(doc)


def test_transmission_is_independent_of_coverage_and_older_versions_are_read_only(tmp_path):
    _, _, src = _pair(tmp_path)
    output = tmp_path / "explicit.glb"
    finish_layers.write(src, output, lambda: None)
    material = next(m for m in _load_glb(output).gltf["materials"] if m["name"] == "clear")
    assert material["pbrMetallicRoughness"]["baseColorFactor"][-1] == pytest.approx(0.62)
    assert material["alphaMode"] == "BLEND"
    ext = material["extensions"]
    assert ext["KHR_materials_transmission"]["transmissionFactor"] == pytest.approx(0.58)
    assert ext["KHR_materials_ior"]["ior"] == pytest.approx(1.25)
    assert ext["KHR_materials_volume"]["attenuationDistance"] == 0.5
    assert ext["KHR_materials_volume"]["thicknessFactor"] == 0.2
    for version in finish_layers.SUPPORTED - {finish_layers.PROFILE}:
        with pytest.raises(ValueError, match="explicit surface"):
            finish_layers.layer(_load_glb(src), profile=version)
        with pytest.raises(ValueError, match="inconsistent"):
            engineering._read_layers(output, version)
    assert not _load_glb(src).gltf["asset"].get("extras", {}).get("studioLayers")


def test_volume_extents_join_seams_without_bridging_adjacent_copies():
    # Split corners, two different offsets, a signed zero and a narrow air gap.
    quad = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 1], [-0., 0, 0], [1, 1, 1], [0, 0, 1]], np.float32)
    second = quad + np.array([1.000001, 1, 0], np.float32)
    points = np.concatenate((quad, second, quad * 3 + 100))
    owners, bounds = finish_layers._body_ranges(points, np.arange(len(points)).reshape(-1, 3))
    assert len(bounds) == 3 and len(set(owners[::6])) == 3
    for i, size in enumerate([1, 1, 3]):
        assert len(set(owners[6*i:6*i+6])) == 1
        lo, hi = bounds[owners[i*6]]
        np.testing.assert_allclose(hi-lo, size, atol=1e-6)


def test_any_number_of_layers_and_any_strength_of_light_is_rendered():
    layers = [["noise", 2 + i % 7, 3, [0.05, 0, -0.05], 0.02, 0.01, 0.02, 0.1] for i in range(20)]
    params = validate_palette({"a": ["79a1bb", 0.5, 0.2, {"layers": layers, "seed": 3, "micro": [0, 0, 0]}, 40, 1, 6]})["a"]
    assert params[4] == 40 and params[6] == 6 and len(params[3]["layers"]) == 20
    twenty, one = (surface_detail.render([*params[:3], {**params[3], "layers": layers[:n]}, *params[4:]], 512) for n in (20, 1))
    assert not np.array_equal(twenty[0], one[0])
