"""Check the actual embedded PNGs, scalar factors and surface provenance."""

from io import BytesIO
import json
import struct

import numpy as np
from PIL import Image
import pytest

from core_daemon.multiview_glb import _GLB, build_textured_glb
from core_daemon.surface_materials import surface_material


def _material(writer, index):
    writer.primitive(np.eye(3), np.eye(3), np.eye(3, 2), np.array([[0, 1, 2]]), index)
    raw = writer.pack({})
    size, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20 : 20 + size])
    material = doc["materials"][index]
    pbr = material["pbrMetallicRoughness"]

    def pixels(slot):
        texture = doc["textures"][pbr[slot]["index"]]
        desc = doc["images"][texture["source"]]
        assert desc["mimeType"] == "image/png"
        view = doc["bufferViews"][desc["bufferView"]]
        offset = 28 + size + view["byteOffset"]
        assert offset % 4 == 0
        return np.asarray(Image.open(BytesIO(raw[offset : offset + view["byteLength"]])))

    return pbr, material["extras"]["surfaceSource"], pixels


def _grain(h=96, w=160):
    y, x = np.indices((h, w))
    pattern = np.sin(.87 * x) * np.cos(.32 * y)
    return np.rint(125 + pattern[:, :, None] * 15 + [1, 3, -2]).astype(np.uint8)


def test_projected_maps_obey_linear_gb_and_share_images_across_provenance():
    rgb = _grain()
    rgb[:, 80:] = (63, 50, 156)
    rgb[8:12, 10:14] = 255
    rgb[:3] = (255, 0, 255)
    mask = np.ones(rgb.shape[:2], bool)
    mask[:3] = False
    writer = _GLB()
    idx = surface_material(writer, "Shell", image=rgb, mask=mask, metallic=.6, roughness=.4)
    inferred = writer.inferred(idx)
    assert inferred == writer.inferred(idx) == writer.inferred(inferred) != idx
    assert writer.materials[inferred]["extras"]["surfaceSource"] == "inferred"
    pbr, source, pixels = _material(writer, idx)
    assert source == "projected" and len(writer.images) == 2
    assert writer.materials[inferred]["pbrMetallicRoughness"] == pbr
    assert pbr["metallicFactor"] == pbr["roughnessFactor"] == 1
    albedo = pixels("baseColorTexture")
    np.testing.assert_array_equal(albedo[15:], rgb[15:])
    np.testing.assert_array_equal(albedo[0], rgb[3])
    assert 220 < albedo[9, 11].min() < 255
    red, green, blue = pixels("metallicRoughnessTexture").transpose(2, 0, 1)
    assert red.min() == 255
    assert 102 == green.min() < green.max() <= 131
    assert green[:, :65].mean() > green[:, 100:].mean() + 5
    assert blue[:, :65].min() > blue[:, 100:].max() > 0
    assert blue.max() <= 153


def test_dielectric_detail_is_bounded_without_inventing_metal_or_normals():
    image = _grain(128, 1088)
    writer = _GLB()
    idx = surface_material(writer, "Inset", image=image, metallic=0.0, roughness=0.55)
    _, _, pixels = _material(writer, idx)
    packed = pixels("metallicRoughnessTexture")
    assert max(packed.shape) <= 512
    assert not packed[:, :, 2].any()
    assert np.ptp(packed[:, :, 1]) >= 4
    assert "normalTexture" not in writer.materials[idx]
    assert np.array_equal(pixels("baseColorTexture"), image)


def test_borrow_only_same_finish_variation_with_a_matching_seam():
    rgb = _grain()
    rgb[:16] = (206, 47, 20)
    target = np.array([120, 122, 115])
    mask = np.ones(rgb.shape[:2], bool)
    patches = []
    for donor in (rgb, rgb[:, ::-1]):
        writer = _GLB()
        idx = surface_material(writer, "Lip", color=target, donor=(donor, mask), metallic=.5, roughness=.55)
        _, source, pixels = _material(writer, idx)
        assert source == "inferred"
        patch = pixels("baseColorTexture")
        assert patch.shape[1] <= 96 and patch[:, :, 0].std() > 1
        np.testing.assert_array_equal(patch[0], patch[-1])
        packed = pixels("metallicRoughnessTexture")
        np.testing.assert_array_equal(packed[0], packed[-1])
        np.testing.assert_allclose(patch.mean(axis=(0, 1)), target, atol=1)
        assert np.ptp(patch, axis=2).max() <= 9
        patches.append(patch)
    assert not np.array_equal(*patches)


@pytest.mark.parametrize("case", ["flat", "gradient", "logo", "wrong_tint", "tiny"])
def test_unreliable_donor_leaves_real_scalar_color(case):
    rgb = np.full((96, 160, 3), 128, np.uint8)
    mask = np.ones(rgb.shape[:2], bool)
    if case == "gradient":
        rgb[:] = np.arange(160)[None, :, None] + 48
    elif case == "logo":
        rgb[32:64, 50:90] = (215, 57, 43)
    elif case == "wrong_tint":
        rgb = _grain()
        rgb[:, :, 2] += 60
    elif case == "tiny":
        rgb = _grain()
        mask[3:] = False
    writer = _GLB()
    idx = surface_material(writer, "Bottom", color=[128] * 3, donor=(rgb, mask), metallic=.23, roughness=.55)
    pbr, source, _ = _material(writer, idx)
    assert source == "constant" and not writer.textures
    np.testing.assert_allclose(pbr["baseColorFactor"], [.215861] * 3 + [1], atol=1e-6)
    assert pbr["metallicFactor"] == .23 and pbr["roughnessFactor"] == .55
    assert writer.inferred(idx) == idx


def test_inferred_solid_color_does_not_create_texture_coverage():
    writer = _GLB()
    image = np.full((32, 32, 3), 193, np.uint8)
    idx = surface_material(writer, "Back", image=image, metallic=0.0, roughness=0.55, inferred=True)
    assert not writer.textures and writer.materials[idx]["extras"]["surfaceSource"] == "constant"


def test_flat_color_regions_do_not_generate_roughness_along_borders():
    writer = _GLB()
    image = np.full((72, 85, 3), 137, np.uint8)
    image[21:36, 48:62] = [56, 130, 82]
    idx = surface_material(writer, "Strip", image=image, metallic=.27, roughness=.55)
    pbr, source, _ = _material(writer, idx)
    assert source == "projected" and pbr["metallicFactor"] == .27
    assert "metallicRoughnessTexture" not in pbr


@pytest.mark.parametrize("flat", [False, True])
def test_generated_camera_is_never_counted_as_observed_and_aliases_rejected(flat):
    # Perpendicular planes, two triangles apiece with a 2:1 surface area ratio.
    mesh = {
        "_verts": [[-1, -1, 0], [1, -1, 0], [1, -1, 2], [-1, -1, 2], [1, 0, 0], [1, 0, 2]],
        "_quads": [[0, 1, 2, 3], [1, 4, 5, 2]],
    }
    rgb = _grain()
    mask = np.ones(rgb.shape[:2], bool)
    right = np.full_like(rgb, 80) if flat else rgb
    views = {"front": (rgb, mask), "right": (right, mask)}
    with pytest.raises(ValueError):
        build_textured_glb(mesh, {"front": (rgb, mask), "side": (right, mask)}, metallic=0.0, roughness=0.74)
    with pytest.raises(ValueError):
        build_textured_glb(mesh, views, inferred_views=["side"], metallic=0.0, roughness=0.74)
    with pytest.raises(ValueError):
        build_textured_glb(mesh, views)
    data, stats = build_textured_glb(mesh, views, inferred_views=["right"], metallic=0.0, roughness=0.74)
    size, = struct.unpack_from("<I", data, 12)
    doc = json.loads(data[20 : 20 + size])
    labels = {m["name"]: m["extras"]["surfaceSource"] for m in doc["materials"]}
    assert labels == {"front": "projected", "right": "constant" if flat else "inferred"}
    assert stats["projectedTriangles"] == 2 and stats["projectedAreaPct"] == 66.67
    assert stats["inferredTriangles"] == (0 if flat else 2)
    assert stats["inferredAreaPct"] == (0 if flat else 33.33)
    assert stats["textureCoveragePct"] == (66.67 if flat else 100)
    assert stats["texturedTriangles"] + stats["fallbackTriangles"] == 4
    assert len(doc["images"]) == 2  # identical inputs and their data maps are shared
