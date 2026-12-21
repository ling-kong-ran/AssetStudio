"""Exercise camera calibration, visibility and the packaged GLB bytes."""
from collections import Counter
from io import BytesIO
import json
import struct

import numpy as np
from PIL import Image
import pytest

from core_daemon.multiview_glb import build_textured_glb
from core_daemon.voxel_carving import carve_multiview_voxel_mesh


def _decode(data, stats):
    magic, version, total, n, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, total, kind) == (b"glTF", 2, len(data), b"JSON")
    manifest = json.loads(data[20:20+n])
    assert manifest["extras"]["assetStudioMultiview"] == stats
    length, kind = struct.unpack_from("<I4s", data, 20+n)
    binary = data[28+n:]
    assert kind == b"BIN\0" and len(binary) == length == manifest["buffers"][0]["byteLength"]
    assert manifest["scene"] == 0 and manifest["nodes"][0]["mesh"] == 0

    def view(idx):
        v = manifest["bufferViews"][idx]
        offset = v["byteOffset"]
        assert offset % 4 == 0 and offset+v["byteLength"] <= len(binary)
        return binary[offset:offset+v["byteLength"]]

    def read(idx):
        a = manifest["accessors"][idx]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        return np.frombuffer(view(a["bufferView"]), dtype).reshape(a["count"], size)

    groups = []
    edges = Counter()
    for prim in manifest["meshes"][0]["primitives"]:
        pos, uv, normal = (read(prim["attributes"][key]) for key in ("POSITION", "TEXCOORD_0", "NORMAL"))
        ids = read(prim["indices"]).reshape(-1, 3)
        assert len(pos) == len(normal) == len(uv) and ids.max() < len(pos)
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-5)
        assert np.isfinite(pos).all() and np.all((uv >= 0) & (uv <= 1))
        a, b, c = pos[ids].astype(float).transpose(1, 0, 2)
        assert (np.sum(np.cross(b-a, c-a)*normal[ids].mean(axis=1), axis=1) > 0).all()
        a, b, c = uv[ids].astype(float).transpose(1, 0, 2)
        assert np.all(np.linalg.det(np.stack((b-a, c-a), axis=1)) != 0)
        for triangle in pos[ids]:
            i, j, k = map(tuple, triangle)
            edges.update(((i, j), (j, k), (k, i)))
        material = manifest["materials"][prim["material"]]
        assert material["alphaMode"] == "OPAQUE"
        pbr = material["pbrMetallicRoughness"]
        image = None
        if "baseColorTexture" in pbr:
            tex = manifest["textures"][pbr["baseColorTexture"]["index"]]
            src = manifest["images"][tex["source"]]
            assert src["mimeType"] == "image/png" and "uri" not in src
            image = np.asarray(Image.open(BytesIO(view(src["bufferView"]))))
        groups.append((material["name"], pos[ids], uv[ids], image, pbr))
    assert all(n == edges[j, i] == 1 for (i, j), n in edges.items())
    assert len(manifest["materials"]) == stats["materials"]
    assert len(manifest.get("images", [])) == stats["textureCount"]
    assert sum(len(g[1]) for g in groups) == stats["triangles"]
    return groups


@pytest.mark.parametrize("orientation,flip", [("x_horiz", (False, False)), ("y_horiz", (True, True))])
def test_real_six_camera_images_reproject_to_correct_pixels(orientation, flip):
    # A non-cubic block at nonzero elevation, with different camera scales,
    # image margins, and a two-axis gradient encoding each source pixel.
    sizes = {"front": (40, 32), "right": (24, 32), "back": (80, 64),
             "left": (48, 64), "top": (40, 24), "bottom": (80, 48)}
    sources = {}
    for i, (name, (w, h)) in enumerate(sizes.items()):
        if orientation == "y_horiz" and name in ("top", "bottom"):
            w, h = h, w
        mask = np.zeros((h+28, w+31), bool)
        mask[4+i:4+i+h, 3+i:3+i+w] = True
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        y, x = np.indices((h, w))
        rgb[mask] = np.stack((x+20, y+30, x*0+i+100), axis=-1).reshape(-1, 3)
        sources[name] = rgb, mask
    mesh = carve_multiview_voxel_mesh({k: m for k, (_, m) in sources.items()}, resolution=40,
                                       target_extent=2., z_origin=.25, top_orientation=orientation)
    mesh["_projection"]["flip_top"] = flip
    data, stats = build_textured_glb(mesh, sources, metallic=0.0, roughness=0.74)
    assert data == build_textured_glb(mesh, {**sources, "iso": sources["left"]}, metallic=0.0, roughness=0.74)[0]
    assert stats["textureCount"] == 6 and stats["textureCoveragePct"] == 100
    assert stats["fallbackTriangles"] == 0 and stats["warnings"] == []
    assert stats["texturedTriangles"] == 2*mesh["quadCount"] == sum(stats["trianglesByView"].values())
    for name, triangles, uv, image, _ in _decode(data, stats):
        assert len(triangles) == stats["trianglesByView"][name]
        X, Z, minusY = triangles.mean(axis=1).T
        x, y, z = X/2+.5, .5-minusY/1.2, (Z-.25)/1.6
        assert np.median({"front": y, "back": 1-y, "right": 1-x,
                          "left": x, "top": 1-z, "bottom": z}[name]) < .02
        lx, ly = {"front": (x, 1-z), "right": (y, 1-z), "back": (1-x, 1-z),
                  "left": (1-y, 1-z), "top": (x, 1-y), "bottom": (x, y)}[name]
        w, h = sizes[name]
        if name in ("top", "bottom"):
            if orientation == "y_horiz":
                w, h = h, w
                lx, ly = y, x if name == "top" else 1-x
            lx, ly = 1-lx if flip[0] else lx, 1-ly if flip[1] else ly
        sx, sy = np.floor(uv.mean(axis=1)*image.shape[1::-1]).astype(int).T
        sample = image[sy, sx]
        np.testing.assert_allclose(sample[:, 0], 20+np.floor(lx*w), atol=1)
        np.testing.assert_allclose(sample[:, 1], 30+np.floor(ly*h), atol=1)
        assert np.all(sample[:, 2] == 100+list(sizes).index(name))


def _boxes(count):
    vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
                         [-1, -1, 2], [1, -1, 2], [1, 1, 2], [-1, 1, 2]], dtype=float)
    quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
                      [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]])
    return {"_verts": np.vstack([vertices+[0, i*3, 0] for i in range(count)]),
            "_quads": np.vstack([quads+i*8 for i in range(count)])}


def _paint(hole=False):
    mask = np.zeros((64, 64), bool)
    mask[8:56, 8:56] = True
    if hole:
        mask[35:45, 35:45] = False
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[~mask] = (255, 0, 255)
    rgb[mask] = (128, 64, 32)
    return rgb, mask


def test_hidden_faces_and_missing_cameras_stay_unobserved_unless_fill_given():
    data, stats = build_textured_glb(_boxes(2), {"front": _paint()}, metallic=0.0, roughness=0.74)
    assert stats["texturedTriangles"] == 2 and stats["fallbackTriangles"] == 22
    assert stats["fallbackReasons"] == {"noView": 20, "occluded": 2, "outsideMask": 0}
    assert stats["textureCoveragePct"] == 8.33
    assert stats["fallbackByDirection"]["front"] == 2
    assert stats["warnings"]
    for name, triangles, _, image, pbr in _decode(data, stats):
        if name == "front":
            assert np.all(triangles[:, :, 2] == 1) and image is not None
        else:
            assert image is None
            assert "baseColorFactor" not in pbr
    # Explicit fill paints unobserved faces with the caller's color instead of median guessing.
    filled, _ = build_textured_glb(_boxes(2), {"front": _paint()}, metallic=0.0, roughness=0.74, unobserved_fill=[128, 64, 32])
    for name, _, _, image, pbr in _decode(filled, stats):
        if name != "front":
            assert image is None
            np.testing.assert_allclose(pbr["baseColorFactor"], [.215861, .051269, .014444, 1], atol=1e-6)


def test_inside_hole_excluded_and_background_bled_for_mipmaps():
    with pytest.raises(ValueError):
        build_textured_glb(_boxes(1), {"side": _paint(True)}, metallic=0.0, roughness=0.74)
    data, stats = build_textured_glb(_boxes(1), {"right": _paint(True)}, metallic=0.0, roughness=0.74)
    assert stats["trianglesByView"] == {"right": 1}
    assert stats["fallbackReasons"]["outsideMask"] == 1
    tex = next(image for name, _, _, image, _ in _decode(data, stats) if name == "right")
    assert np.all(tex == [128, 64, 32])


def test_invalid_texture_and_geometry_rejected():
    rgb, mask = _paint()
    for views in [{"iso": (rgb, mask)}, {"top": (rgb, ~np.ones_like(mask))},
                  {"right": (rgb[:-1], mask)}, {"left": (rgb.astype(float), mask)}]:
        with pytest.raises(ValueError):
            build_textured_glb(_boxes(1), views, metallic=0.0, roughness=0.74)
    mesh = _boxes(1)
    mesh["_quads"][0, 0] = -1
    with pytest.raises(ValueError):
        build_textured_glb(mesh, {"front": (rgb, mask)}, metallic=0.0, roughness=0.74)
