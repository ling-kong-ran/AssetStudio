"""A model may be as large as its file format holds. Past that, every way in says how large it is and what to do."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import run_context
from core_daemon import glb_file
from core_daemon.motion_edit import _dump_glb, _load_glb, _save_glb
from core_daemon.store import Problem, Store
from core_daemon.workflow import edits
from core_daemon.workflow.model3d import assemble


def triangle(path: Path, *, payload: int = 0, image: bytes = b"") -> Path:
    """One closed tetrahedron, with `payload` bytes that nothing refers to or a texture."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "<f4")
    faces = np.array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3], "<u4")
    data = bytearray(points.tobytes() + faces.tobytes() + points[:, :2].tobytes())
    views = [{"buffer": 0, "byteOffset": at, "byteLength": size} for at, size in ((0, 48), (48, 48), (96, 32))]
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": path.stem, "mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 2}, "indices": 1, "material": 0}]}],
            "materials": [{"name": path.stem}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]},
                          {"bufferView": 1, "componentType": 5125, "count": 12, "type": "SCALAR"},
                          {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"}],
            "bufferViews": views}
    for extra in filter(None, (image, bytes(payload))):
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(extra)})
        data.extend(extra)
    if image:
        gltf["images"] = [{"bufferView": 3, "mimeType": "image/png"}]
        gltf["textures"] = [{"source": 0}]
        gltf["materials"][0]["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0}}
    data.extend(bytes(-len(data) % 4))
    gltf["buffers"] = [{"byteLength": len(data)}]
    return glb_file.write(path, gltf, data)


@pytest.mark.parametrize("size", [0, 1, 4, 1000, 16 * 2**20 - 1, 16 * 2**20, 40 * 2**20 + 3])
def test_a_model_put_together_on_disk_is_the_same_file_as_one_from_memory(tmp_path, size):
    data = np.random.default_rng(size).integers(0, 256, size, np.uint8).tobytes()
    gltf = {"asset": {"version": "2.0"}, "name": "桥" * (size % 7)}
    with glb_file.Spool(tmp_path / "spool.glb") as spool:
        for start in range(0, size, 5 * 2**20 + 1):
            spool.extend(data[start:start + 5 * 2**20 + 1])
        spool.finish(gltf)
    padded = data + bytes(-size % 4)
    assert (tmp_path / "spool.glb").read_bytes() == glb_file.dump(gltf, padded)
    assert glb_file.write(tmp_path / "written.glb", gltf, padded).read_bytes() == glb_file.dump(gltf, padded)
    assert glb_file.read(tmp_path / "spool.glb") == (gltf, bytearray(padded), [])


def join(store, tmp_path, sources):
    components = {cid: {"id": cid, "label": cid, "material": "stone", "placements": [
        {"id": cid, "centerYUp": [2 * k, .5, 0], "sizeYUp": [1, 1, 1], "rotationYDeg": 0.0, "mirrorX": False}]}
        for k, cid in enumerate(sources)}
    state = {"name": "model", "components": components, "built": {cid: {"glbPath": str(path)} for cid, path in sources.items()}}
    with run_context(store):
        return assemble.join(state)["assembly"]


def noise(seed: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (128, 128, 3), np.uint8)).save(out, "PNG")
    return out.getvalue()


@pytest.mark.parametrize("way", ["join", "library", "edit"])
def test_only_a_model_that_the_file_format_cannot_hold_is_refused(tmp_path, monkeypatch, way):
    store = Store(tmp_path / "studio")
    parts = {name: triangle(tmp_path / f"{name}.glb", image=noise(seed)) for seed, name in enumerate(("mast", "hull"))}

    def go():
        if way == "join":
            return store.asset_path(join(store, tmp_path, parts)["assetId"])
        if way == "library":
            return store.asset_path(store.import_path(parts["mast"])["id"])
        return edits.write_glb(edits.read_glb(parts["mast"]), tmp_path / "edited.glb")

    whole = Path(go())
    size = whole.stat().st_size
    assert _load_glb(whole).gltf["images"]
    monkeypatch.setattr(glb_file, "MAX_BYTES", size - 4)
    with pytest.raises((Problem, ValueError)) as refused:
        go()
    assert "4 GB" in str(refused.value) and f"{size / 2**30:.2f}" in str(refused.value)
    monkeypatch.setattr(glb_file, "MAX_BYTES", size)
    assert Path(go()).stat().st_size == size


def test_a_file_that_ends_before_its_stated_length_is_refused(tmp_path):
    whole = triangle(tmp_path / "whole.glb", payload=1000).read_bytes()
    (tmp_path / "cut.glb").write_bytes(whole[:-500])
    with pytest.raises(ValueError):
        _load_glb(tmp_path / "cut.glb")
    longer = bytearray(whole)
    struct.pack_into("<I", longer, 12, 2**31)  # a chunk that promises more than the file holds
    with pytest.raises(ValueError):
        glb_file.read(bytes(longer))


def test_a_model_is_written_as_it_was_read(tmp_path):
    source = triangle(tmp_path / "rock.glb", payload=333, image=noise(3))
    doc = _load_glb(source)
    _save_glb(doc, tmp_path / "again.glb")
    assert (tmp_path / "again.glb").read_bytes() == source.read_bytes() == _dump_glb(doc)
