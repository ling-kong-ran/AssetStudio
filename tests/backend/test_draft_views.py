"""The six audit cameras must preserve GLB texture, scale and handedness."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core_daemon.draft_views import render_draft_views
from core_daemon.motion_edit import _GLBDocument, _dump_glb


def _cube(*, textured=False):
    # Each vertex encodes the three Y-up local coordinates as linear RGB.
    points = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                       [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]], dtype="<f4")
    colors = ((points+1)*127.5).astype(np.uint8)
    indices = np.array([[0, 1, 2, 0, 2, 3], [1, 5, 6, 1, 6, 2],
                        [5, 4, 7, 5, 7, 6], [4, 0, 3, 4, 3, 7],
                        [3, 2, 6, 3, 6, 7], [4, 5, 1, 4, 1, 0]], dtype="<u2")
    attrs = {"POSITION": 0}
    primitive = {"attributes": attrs, "indices": 1}
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"translation": [-10, 3, 4], "children": [1]},
                      {"mesh": 0, "matrix": np.diag([2., 1., .5, 1.]).ravel().tolist()},
                      {"mesh": 0, "translation": [10, 10, 0]}],
            "meshes": [{"primitives": [primitive]}],
            "buffers": [{"byteLength": 0}], "bufferViews": [], "accessors": []}
    binary = bytearray()

    def buffer(raw):
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)})
        binary.extend(raw)
        binary.extend(b"\0"*(-len(binary) % 4))

    def accessor(values, kind, component, **extra):
        gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]), "type": kind, "count": len(values),
                                  "componentType": component, **extra})
        buffer(values.tobytes())

    accessor(points, "VEC3", 5126, min=[-1]*3, max=[1]*3)
    accessor(indices.ravel(), "SCALAR", 5123)
    if textured:
        attrs["TEXCOORD_0"] = 2
        accessor(np.array([[0, 1], [1, 1], [1, 0], [0, 0]]*2, dtype="<f4"), "VEC2", 5126)
        pixels = np.array([[[40, 200, 80, 0], [140, 80, 120, 255]],
                           [[230, 40, 110, 255], [70, 90, 220, 255]]], dtype=np.uint8)
        raw = BytesIO()
        Image.fromarray(pixels).save(raw, format="PNG")
        gltf.update(images=[{"bufferView": len(gltf["bufferViews"]), "mimeType": "image/png"}],
                    textures=[{"source": 0, "sampler": 0}], samplers=[{"magFilter": 9728}],
                    materials=[{"alphaMode": "OPAQUE", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}])
        primitive["material"] = 0
        buffer(raw.getvalue())
    else:
        attrs["COLOR_0"] = 2
        accessor(colors, "VEC3", 5121, normalized=True)
    return _GLBDocument(gltf, binary, True, [])


def test_six_orthographic_views_use_world_transforms_and_nearest_vertex_colors(tmp_path):
    path = tmp_path/"草稿.glb"
    path.write_bytes(_dump_glb(_cube()))
    views = render_draft_views(path, tmp_path/"多视图")
    # One-based signed projection axes: horizontal, downward, towards viewer.
    axes = {"front": (1, -2, 3), "back": (-1, -2, -3), "right": (-3, -2, 1),
            "left": (3, -2, -1), "top": (1, 3, 2), "bottom": (1, -3, -2)}
    assert set(views) == set(axes)
    for name, (u, v, z) in axes.items():
        assert Path(views[name]).is_absolute()
        with Image.open(views[name]) as im:
            assert im.mode == "RGBA" and im.format == "PNG"
            width, height = im.size
            assert width == height and width >= 512
            assert im.getpixel((0, 0)) == (0, 0, 0, 0)
            x0, y0, x1, y1 = im.getbbox()
            radii = np.array([2., 1., .5]) * width*.9/4
            assert x1-x0 == pytest.approx(radii[abs(u)-1]*2, abs=1)
            assert y1-y0 == pytest.approx(radii[abs(v)-1]*2, abs=1)
            # Check two off-center points to catch flipped axes and inverted depth.
            for dx, dy in ((53, -36), (-42, 29)):
                local = np.zeros(3)
                local[abs(z)-1] = np.sign(z)
                local[abs(u)-1] = np.sign(u)*(dx+.5)/radii[abs(u)-1]
                local[abs(v)-1] = np.sign(v)*(dy+.5)/radii[abs(v)-1]
                color = (local+1)/2
                srgb = np.where(color < .0031308, 12.92*color, 1.055*color**(1/2.4)-.055)
                pixel = im.getpixel((width//2+dx, height//2+dy))
                np.testing.assert_allclose(pixel, [*(srgb*255), 255], atol=1)


def test_opaque_texture_ignores_embedded_editing_mask_and_preserves_uv_orientation(tmp_path):
    source = tmp_path/"texture.glb"
    source.write_bytes(_dump_glb(_cube(textured=True)))
    result = render_draft_views(source, tmp_path/"render")
    with Image.open(result["front"]) as im:
        cx, cy = im.width//2, im.height//2
        assert im.getpixel((cx-40, cy-40)) == (40, 200, 80, 255)
        assert im.getpixel((cx+40, cy-40)) == (140, 80, 120, 255)
        assert im.getpixel((cx-40, cy+40)) == (230, 40, 110, 255)
        assert im.getpixel((cx+40, cy+40)) == (70, 90, 220, 255)
    with Image.open(result["back"]) as im:
        assert im.getpixel((cx-40, cy-40)) == (140, 80, 120, 255)


def test_masked_pixels_and_embedded_only_images(tmp_path):
    source = tmp_path/"alpha.glb"
    doc = _cube(textured=True)
    doc.gltf["materials"][0]["alphaMode"] = "MASK"
    source.write_bytes(_dump_glb(doc))
    result = render_draft_views(source, tmp_path/"views")
    with Image.open(result["front"]) as im:
        cx, cy = im.width//2, im.height//2
        assert im.getpixel((cx-40, cy-40))[3] == 0
        assert im.getpixel((cx+40, cy-40))[3] == 255
    doc.gltf["images"] = [{"uri": "https://example.invalid/texture.png"}]
    source.write_bytes(_dump_glb(doc))
    with pytest.raises(ValueError, match="embedded"):
        render_draft_views(source, tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
