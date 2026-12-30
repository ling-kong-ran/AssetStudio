"""Pair a native editable Blender project with a lossless exchange archive.

Only locally generated, validated geometry and PNG resources enter the
streaming writer. Never load a multi-gigabyte exchange file into the viewer
or RAM.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ... import blender, component_assembly, glb_file, solid_surfaces, storage
from ...i18n import tr
from ...store import file_digest
from . import assemble, master_source, material_source, module_lods

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "assetstudio_master.py"


def _commit(root, path):
    digest = file_digest(path)
    output = root / "source" / (digest + path.suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(path, output)
    except FileExistsError:
        pass
    except OSError:
        try:
            with output.open("xb") as dest, path.open("rb") as src:
                shutil.copyfileobj(src, dest, 1024 * 1024)
        except FileExistsError:
            pass
    if file_digest(output) != digest:
        raise master_source._failure()
    return output.name


def _pad(n):
    return (-n) % 4


def _exchange(directory, assets, out, check, joint_specs=None):
    """Make one complete GLB, keeping the original lossless PNG bytes verbatim."""
    gltf = json.loads((directory / assets["file"]).read_bytes())
    component_assembly.bind_assembly_joints(gltf, joint_specs)
    geometry = gltf["buffers"][0]
    chunks = [directory / geometry.pop("uri")]
    length = geometry["byteLength"]
    views = {}
    for image in gltf["images"]:
        name = image.pop("uri")
        path = directory / name
        size = path.stat().st_size
        length += _pad(length)
        image["bufferView"] = len(gltf["bufferViews"])
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": length, "byteLength": size})
        views[name] = (length, size)
        length += size
        chunks.append(path)
    geometry["byteLength"] = length
    length += _pad(length)
    meta = material_source._json(gltf)
    meta += b" " * _pad(len(meta))
    total = 28 + len(meta) + length
    if total > glb_file.MAX_BYTES:
        raise glb_file.TooLarge(glb_file.too_large(total))
    with out.open("xb") as target:
        target.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(meta), b"JSON"))
        target.write(meta)
        target.write(struct.pack("<I4s", length, b"BIN\0"))
        start = target.tell()
        for part in chunks:
            check()
            with part.open("rb") as src:
                shutil.copyfileobj(src, target, 1024 * 1024)
            target.write(b"\0" * _pad(target.tell()))
        if target.tell() != total:
            raise master_source._failure()
        target.flush()
        os.fsync(target.fileno())
    return {name: [start + offset, size] for name, (offset, size) in views.items()}


def _profile(recipe, shells):
    """Compute a real shape derivative of the parametric bevel or corner cut.

    Keep the complete nominal mesh in edit mode. A non-destructive node
    modifier exposes the connected profile to adjustments around that value.
    """
    edited = copy.deepcopy(recipe)
    # Only the nominal design has an immutable source digest. This auxiliary
    # variant supplies a profile derivative and must never replace that source.
    edited.pop("geometrySha256", None)
    changed = False
    for op in edited["solids"]:
        if not isinstance(op[-1], dict):
            continue
        for k in ("bevel", "cut", "bevelEnds", "corners"):
            if op[-1].get(k):
                v = op[-1][k]
                op[-1][k] = [x * 0.8 for x in v] if isinstance(v, list) else v * 0.8
                changed = True
    if changed:
        try:
            other = module_lods.detail_shells(edited)
            if len(shells) == len(other) and all(
                s.source == o.source and s.points.shape == o.points.shape and np.array_equal(s.faces, o.faces)
                for s, o in zip(shells, other, strict=True)
            ):
                return np.vstack([(s.points - o.points) * 5 for s, o in zip(shells, other, strict=True)])
        except ValueError:
            pass
    return np.zeros((sum(len(s.points) for s in shells), 3), np.float32)


def _read_layers(source, profile):
    from ... import finish_layers
    from ...delivery_audit import _instances
    from ...motion_edit import _load_glb, _read_accessor

    doc = _load_glb(source)
    stats = doc.gltf["asset"].get("extras", {}).get("studioLayers", {})
    if isinstance(stats, str):
        stats = json.loads(stats)
    if profile not in finish_layers.SUPPORTED or not isinstance(stats, dict) or stats.get("version") != profile:
        raise ValueError("inconsistent source layer version")
    colors = {}
    optical = {}
    for _, node, _, _ in _instances(doc.gltf):
        fields = {}
        for prim in doc.gltf["meshes"][node["mesh"]]["primitives"]:
            mat = doc.gltf["materials"][prim["material"]]
            k = material_source.material_key(mat["extras"]["studioTile"]["parameters"])
            optical[k] = {
                "extensions": mat.get("extensions", {}),
                "coverage": mat["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1])[3],
            }
            a = _read_accessor(doc, prim["attributes"]["COLOR_0"])
            if a.shape[1] != 3 or len(a) % 4 or not np.isfinite(a).all():
                raise ValueError("invalid surface corner fields")
            fields.setdefault(k, []).append(a.reshape(-1, 4, 3))
        colors[node["name"]] = {k: np.concatenate(v) for k, v in fields.items()}
    return colors, optical


def _source_corners(shells, palette, placements, layers, *, finish_order=None):
    # export_glb orders material groups by first shell, then key. Matching
    # materials may share a draw call. Reverse that order on original quads.
    used = {}
    offset = 0
    for shell in shells:
        names = np.asarray(shell.finishes)
        for kind in sorted(set(shell.finishes)):
            used.setdefault(kind, []).append(np.flatnonzero(names == kind) + offset)
        offset += len(names)
    groups = {}
    if finish_order is not None and (len(finish_order) != len(used) or set(finish_order) != set(used)):
        raise ValueError("inconsistent source slot order")
    for kind in used if finish_order is None else finish_order:
        key = material_source.material_key(palette[kind])
        groups.setdefault(key, []).extend(used[kind])
    tint = np.ones((len(placements), offset, 4, 3), np.float32)
    for i, p in enumerate(placements):
        local = layers[p["id"]]
        if set(local) != set(groups):
            raise ValueError("inconsistent source finishes")
        for key, indices in groups.items():
            idx = np.concatenate(indices)
            if len(idx) != len(local[key]):
                raise ValueError("inconsistent source corners")
            tint[i, idx] = local[key]
    return tint.reshape(len(placements), offset * 4, 3)


def _arrays(recipe, path, placements=None, layers=None, *, reuse=False):
    shells = module_lods.detail_shells(recipe)
    palette = solid_surfaces.validate_palette(recipe["palette"])
    fields = []
    faces = []
    normals = []
    charts = []
    offset = 0
    td = recipe["density"] / recipe.get("tileSize", 256)
    names = sorted({key for s in shells for key in s.finishes})
    slots = {key: material_source.material_key(palette[key]) for key in names}
    points = np.vstack([s.points for s in shells])
    low, high = points.min(0), points.max(0)
    centre = (low + high) * 0.5
    extra = {}
    if layers is not None:
        extra["tint"] = _source_corners(shells, palette, placements, layers,
                                        finish_order=recipe.get("sourceFinishOrder"))
    if reuse:
        # Send only what Blender needs for origin checks and per-instance contact fields.
        np.savez(path, **extra, points=points - centre, face_count=sum(len(s.faces) for s in shells))
        return slots, high - low
    for i, s in enumerate(shells):
        q = s.points[s.faces]
        faces.append(s.faces + offset)
        fields.extend(names.index(f) for f in s.finishes)
        normals.append(solid_surfaces._normals(s, q))
        charts.append(solid_surfaces.material_uv(s, i, 1 / td))
        offset += len(s.points)
    centers = np.vstack([np.tile((s.points.min(0) + s.points.max(0)) * 0.5, (len(s.points), 1)) for s in shells])
    tex = np.vstack(charts).reshape(-1, 2)
    tex[:, 1] = 1 - tex[:, 1]
    np.savez(
        path,
        **extra,
        points=points - centre,
        faces=np.vstack(faces).astype(np.int32),
        material=np.array(fields, np.int32),
        normals=np.vstack(normals).reshape(-1, 3).astype(np.float32),
        uv=tex.astype(np.float32),
        resize=points - centers,
        profile=_profile(recipe, shells),
        operation=np.concatenate([np.full(len(s.points), s.source, np.int32) for s in shells]),
    )
    return slots, high - low


def _run(store, folder, scene):
    if scene.get("project"):
        # Blender must open the exact bytes just verified, even when the catalogue is changed mid-export.
        project = Path(scene["project"])
        staged = folder / "original.blend"
        if project.is_symlink() or not project.is_file():
            raise master_source._failure()
        storage.need_room(folder, project.stat().st_size)
        shutil.copyfile(project, staged)
        if file_digest(staged) != scene["projectSha256"]:
            raise master_source._failure()
        scene = {**scene, "project": str(staged)}
    path = folder / "project.json"
    path.write_bytes(material_source._json(scene))
    result = folder / "project.blend"
    blender.run(_SCRIPT, [path, result], cwd=folder, what=tr("保存 Blender 工程"), writes=[result],
                reads=[p for p in folder.iterdir() if p.is_file()], store=store)
    if scene.get("project") and (file_digest(staged) != scene["projectSha256"]
                                 or file_digest(project) != scene["projectSha256"]):
        raise master_source._failure()
    return result


def _scene(folder, assets, bundle, check, source=None, *, reuse=()):
    layers, optical = None, {}
    if bundle.get("surfaceProfile"):
        layers, optical = _read_layers(source, bundle["surfaceProfile"])
    scene = {"components": {}, "materials": {}, "design": bundle}
    for i, cid in enumerate(bundle["order"]):
        check()
        rec = bundle["recipes"][cid]
        comp = bundle["components"][cid]
        path = folder / f"part_{i}.npz"
        slots, dim = _arrays(rec, path, comp["placements"], layers, reuse=cid in reuse)
        palette = solid_surfaces.validate_palette(rec["palette"])
        for slot, k in slots.items():
            scene["materials"][k] = {
                "name": slot,
                "parameters": palette[slot],
                **assets["materials"][k],
                "layered": layers is not None,
                "optics": optical.get(k, {}).get("extensions", {}),
                "coverage": optical.get(k, {}).get("coverage", palette[slot][5]),
            }
        copies = []
        for p in comp["placements"]:
            pivot = assemble._placement_pivot(comp, p) or p["centerYUp"]
            scale = np.array(p["sizeYUp"]) / dim
            if p.get("mirrorX"):
                scale[0] *= -1
            angle = p.get("rotationYDeg", 0.0)
            matrix = component_assembly.placement_rotation(p)
            offset = (np.subtract(p["centerYUp"], pivot) @ matrix) / scale
            copies.append(
                {
                    "name": p["id"],
                    "pivot": pivot,
                    "angle": angle,
                    "scale": scale.tolist(),
                    "offset": offset.tolist(),
                    "pitch": p.get("rotationXDeg", 0.0),
                    "roll": p.get("rotationZDeg", 0.0),
                }
            )
        scene["components"][cid] = {
            "data": path.name,
            "slots": list(slots.values()),
            "copies": copies,
            "module": comp.get("assembly") or "Model",
        }
    return scene


def publish(store, root, source, bundle, check, *, snapshot=None):
    """Only content-addressed, complete files survive successful publication."""
    root.mkdir(parents=True, exist_ok=True)
    # In particular Blender and libpng on Windows may still enforce MAX_PATH.
    # Keep 64-character source hashes out of the scratch directory prefix.
    with tempfile.TemporaryDirectory(prefix="as-author-", dir=store.stage, ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        assets = material_source.publish(folder, source, bundle["recipes"], check, ctx=SimpleNamespace(store=store))
        scene = _scene(folder, assets, bundle, check, source, reuse=snapshot["reuse"] if snapshot else ())
        if snapshot:
            scene.update(snapshot)
        native = _run(store, folder, scene)
        exchange = folder / "master.glb"
        spans = _exchange(folder / "source", assets, exchange, check, bundle.get("joints"))
        return {
            "file": _commit(root, exchange),
            "project": _commit(root, native),
            "materials": assets["materials"],
            "views": spans,
        }


def imported(store, root, source):
    """Archive an existing mesh without pretending it has a parametric history."""
    from ...motion_edit import _load_glb

    doc = _load_glb(source).gltf
    if any(
        item.get("uri") and not item["uri"].startswith("data:")
        for key in ("images", "buffers")
        for item in doc.get(key, ())
    ):
        raise master_source._failure()
    exchange = file_digest(source) + ".glb"
    master_source._publish(root / "source" / exchange, source.read_bytes())
    marker = root / "source" / "import.json"
    if not marker.exists():
        with tempfile.TemporaryDirectory(prefix="as-import-", dir=store.stage, ignore_cleanup_errors=True) as tmp:
            staged = Path(tmp) / "input.glb"
            shutil.copyfile(source, staged)
            native = _run(store, Path(tmp), {"import": str(staged)})
            project = _commit(root, native)
        # Blender never writes the same project twice. Of two runs with the same model both go on with the one that was first.
        master_source._claim(marker, material_source._json({"file": exchange, "project": project}))
    bindings = json.loads(marker.read_bytes())
    if bindings["file"] != exchange:
        raise master_source._failure()
    return material_source.verify(root, bindings)
