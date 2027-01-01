"""Portable procedural materials. Only the caller's run knows the temporary finish marks."""
from __future__ import annotations

import tempfile
import time
import unicodedata
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from . import material_center as center, material_nodes, shared_files, solid_surfaces, storage
from .i18n import tr
from .store import Problem, file_digest

CHANNELS = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture")
FIELDS = ("substance", "finish", "tone")


def designation(raw):
    """Words describe a reusable surface. They never select it or decide which surface uses it."""
    if not isinstance(raw, dict) or set(raw) != set(FIELDS):
        raise ValueError("Material names require substance, finish and tone")
    parts = {}
    for field in FIELDS:
        word = raw[field]
        if not isinstance(word, str) or not word.strip() or "·" in word:
            raise ValueError(f"{field}: give one nonempty name segment without the separator ·")
        parts[field] = " ".join(unicodedata.normalize("NFC", word).split())
    return parts


def _program(params):
    return solid_surfaces.validate_palette({"sample": params})["sample"]


def _key(params, side, density):
    return material_nodes.digest([params, side, density])


def binding(row):
    """An already checked and accepted source needs no authoring job."""
    tile = row["tile"]
    return {"version": row["id"], "signature": _key(tile["parameters"], row["side"], tile["density"]), "accepted": True}


def _checked(store, row):
    """Bind both pixels and their source. A valid JSON record alone cannot supply a channel."""
    if "tile" not in row or row["surface"] is not None:
        raise Problem(422, tr("该版本没有可复用的程序化材质源"))
    center.bound_images(store, row["images"], row["sources"])
    center.source_file(store, row["id"], "blend")
    center.source_file(store, row["id"], "swatch")
    return tuple(center.source_file(store, row["id"], key).read_bytes() for key in CHANNELS)


def accepted(store, key):
    row = center.version(store, key)
    if not center.accepted(store, key):
        raise Problem(409, tr("材质尚未验收，请先核对样片"))
    _checked(store, row)
    return row


def available(store):
    """Only immutable, explicitly accepted, model-independent sources can be chosen by a planner."""
    catalogue = center.library(store)
    return [{"version": item["id"], "name": item["name"]} for item in catalogue["items"] if item.get("tile")], catalogue["skipped"]


def _editable(folder, maps):
    """Represent the native three channels as an editable Blender graph with exact, unresampled inputs."""
    nodes, outputs, images = [], {}, {}
    for i, (slot, data) in enumerate(zip(CHANNELS, maps, strict=True)):
        path = folder / (slot + ".png")
        path.write_bytes(data)
        key = sha256(data).hexdigest()
        images[key] = str(path)
        nodes.append({"id": slot, "type": "ShaderNodeTexImage", "location": [-850, 350 - 360 * i],
                      "image": key, "colorSpace": "sRGB" if slot == "baseColorTexture" else "Non-Color"})
        outputs[slot] = [slot, "Color"]
    nodes.append({"id": "normal", "type": "ShaderNodeNormalMap", "location": [-460, -370]})
    outputs["normalTexture"] = ["normal", "Normal"]
    graph = {"nodes": nodes, "links": [[["normalTexture", "Color"], ["normal", "Color"]]], "outputs": outputs}
    return graph, images


# How often the tile repeats from pole to pole of the sphere that shows it from afar.
REPEATS = 16


def _sphere(ctx, folder, params, maps, side, density, repeats, lights):
    """A neutral UV sphere under the lights of the model inspection viewer, with the writer that holds its material."""
    from .workflow.model3d import material_views

    # The sphere spans `repeats` tiles at their real size from pole to pole and twice as many around the equator.
    # Its tessellation affects the inspection fixture only and never the delivered model.
    v, u = np.mgrid[0:1:65j, 0:1:129j]
    a, b = np.pi * v.ravel(), np.pi * 2 * u.ravel()
    normals = np.column_stack([np.sin(a) * np.sin(b), -np.sin(a) * np.cos(b), np.cos(a)])
    radius = repeats * side / (density * np.pi)
    start = np.arange(v.size).reshape(v.shape)[:-1, :-1].ravel()
    step = v.shape[1]
    faces = start[:, None] + [0, step, 1, 1, step, step + 1]
    writer = solid_surfaces._GLB()
    mat = solid_surfaces._finish(writer, "sample", params, side, density, source_maps=maps)
    from .finish_layers import optics
    if layers := optics(params):
        writer.materials[mat].setdefault("extensions", {}).update(layers)
    writer.primitive(normals * radius, normals, np.column_stack([u.ravel() * 2, v.ravel()]) * repeats, faces, mat)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": writer.primitives}], "materials": writer.materials,
           "buffers": [{}], "bufferViews": writer.views, "accessors": writer.accessors,
           "images": writer.images, "textures": writer.textures,
           "samplers": [{"wrapS": 10497, "wrapT": 10497, "minFilter": 9987, "magFilter": 9729}]}
    path = folder / "preview.glb"
    path.write_bytes(solid_surfaces._write_maps(doc, writer))
    camera = {"center": [0, 0, 0], "eye": [0, 0, 1], "up": [0, 1, 0], "span": radius * 2.14, "depth": radius}
    frames, _ = material_views.capture(ctx, path, None, file_digest(path),
                                       {mode: {**camera, "lighting": mode} for mode in lights}, side)
    path.unlink()
    return frames, writer.materials[mat]


def from_afar(ctx, params, side, density):
    """The sphere with many repeats of the tile under studio light: what a face much larger than one tile looks like."""
    params = _program(params)
    color, rough, metal, surface, _, _, variation = params[:7]
    maps = solid_surfaces.finish_maps(color, rough, metal, surface, variation, side)
    with tempfile.TemporaryDirectory() as tmp:
        frames, _ = _sphere(ctx, Path(tmp), params, maps, side, density, REPEATS, ("studio",))
    return Image.fromarray(frames["studio"][0])


def _swatch(ctx, folder, params, maps, side, density):
    frames, surface = _sphere(ctx, folder, params, maps, side, density, 1, ("studio", "soft"))
    first, second = frames["studio"], frames["soft"]
    if not np.array_equal(first[1], second[1]):
        raise Problem(422, tr("材质样片的两组光照没有覆盖同一表面"))
    # A dark studio shows nothing behind a surface: one that lets light through is also drawn over a checkerboard.
    through = [] if first[2] is None else [first[2]]
    Image.fromarray(np.concatenate((first[0], second[0], *through), axis=1)).save(folder / "swatch.png")
    # The same glTF factors as the swatch, excluding texture indices and the inspection fixture's ID.
    return {"parameters": params, "density": density, "through": bool(through),
            "factors": {k: surface[k] for k in ("emissiveFactor", "extensions", "alphaMode", "alphaCutoff",
                                                "doubleSided") if k in surface},
            "opacity": surface["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1])[3]}


def _stage(ctx, folder, params, side, density):
    folder.mkdir()
    storage.need_room(folder, side * side * 4 * (len(CHANNELS) + 2))
    color, rough, metal, surface, _, _, variation = params[:7]
    maps = solid_surfaces.finish_maps(color, rough, metal, surface, variation, side)
    graph, images = _editable(folder, maps)
    keys = {s: material_nodes.digest([1, side, "tile", data])
            for s, data in material_nodes.dependencies(graph, images).items()}
    tile = _swatch(ctx, folder, params, maps, side, density)
    job = {"graph": graph, "images": images, "side": side, "geometry": "tile", "out": str(folder), "bake": [],
           "tile": tile}
    return job, keys


def _publish(store, job, keys, title, params, density, parent, elapsed):
    folder = Path(job["out"])
    # Native PNGs are already validated compiler output. Keep an immutable copy for graph edits.
    root = center._place(store, "images")
    for key, path in job["images"].items():
        target = root / (key + ".png")
        if target.exists():
            center._verified(target, key)
        else:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                copy = Path(tmp) / "image.png"
                copy.write_bytes(Path(path).read_bytes())
                shared_files.replace(copy, target)
    hashes = {s: file_digest(folder / (s + ".png")) for s in CHANNELS}
    hashes["blend"] = file_digest(folder / "source.blend")
    title = designation(title)
    return center._publish(center._place(store, "versions"), folder, {
        "name": " · ".join(title.values()), "prompt": "", "side": job["side"], "geometry": "tile",
        "graph": job["graph"], "images": list(job["images"]), "sources": [], "surface": None, "parent": parent,
        "keys": keys, "files": hashes, "reused": [], "baked": [], "openedSnapshot": False, "retainedNodes": [],
        "createdAt": time.time(), "seconds": elapsed, "swatch": file_digest(folder / "swatch.png"),
        "tile": {"designation": title, "parameters": params, "density": density},
    })


def prepare(ctx, palette, sources, side, density):
    """One batched Blender session per set of missing sources. A shared source is only authored once."""
    store = ctx.store
    if not isinstance(sources, dict) or not sources.keys() <= palette.keys():
        raise ValueError("Declare the material source against its explicit palette ID")
    root = center._place(store, "versions")
    ready, new = {}, {}
    started = time.monotonic()
    for mark, spec in sources.items():
        params = _program(palette[mark])
        signature = _key(params, side, density)
        if "version" in spec:
            row = accepted(store, spec["version"])
            tile = row["tile"]
            if _key(tile["parameters"], row["side"], tile["density"]) != signature:
                raise Problem(409, tr("材质版本与本次表面参数不一致"))
            ready[mark] = binding(row)
        else:
            title, parent = designation(spec["designation"]), spec.get("parent")
            if parent is not None:
                center.version(store, parent)
            key = material_nodes.digest([title, signature, parent])
            new.setdefault(key, (title, params, parent, signature, []))[-1].append(mark)

    if not new:
        return ready
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        pending = []
        for key, (title, params, parent, signature, marks) in new.items():
            ctx.check_cancelled()
            job, keys = _stage(ctx, Path(tmp) / key, params, side, density)
            pending.append((job, keys, title, params, parent, signature, marks))
        material_nodes.snapshot_tiles(store, Path(tmp), [row[0] for row in pending])
        for job, keys, title, params, parent, signature, marks in pending:
            ctx.check_cancelled()
            row = _publish(store, job, keys, title, params, density, parent, time.monotonic() - started)
            for mark in marks:
                ready[mark] = {"version": row["id"], "signature": signature, "accepted": False}
    return ready


def read_maps(store, bindings, palette, side, density):
    """A modified palette invalidates only that specific binding. Never silently replace a missing source."""
    result = {}
    for mark, source in bindings.items():
        if mark not in palette or source["signature"] != _key(_program(palette[mark]), side, density):
            continue
        row = center.version(store, source["version"])
        tile = row.get("tile")
        if not tile or _key(tile["parameters"], row["side"], tile["density"]) != source["signature"]:
            raise Problem(409, tr("材质版本与本次表面参数不一致"))
        if source["accepted"] and not center.accepted(store, row["id"]):
            raise Problem(409, tr("材质尚未验收，请先核对样片"))
        result[mark] = _checked(store, row)
    return result
