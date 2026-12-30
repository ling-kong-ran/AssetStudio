"""Blender shader graph shared by model, VFX texture and set authoring."""

from __future__ import annotations

from pathlib import Path
from copy import deepcopy
import hashlib
import json
import math
import shutil
import tempfile

import numpy as np

from . import ai, blender, material_binding, materials_apart, storage
from .const import const
from .i18n import tr
from .image_limits import open_texture
from .motion_edit import _load_glb, _read_accessor
from .scene_design.bounds import Model, primitives
from .store import Problem, file_digest


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def _charts(doc, raw, vertices, faces, areas, slots):
    """Bake into the same UV set and transform that will read each map after export."""
    from .delivery_audit import _mapping
    from .scripts.studio_bakes import _count_uv_overlaps

    material = doc.gltf["materials"][raw["material"]] if "material" in raw else {}
    charts, seen, channels = {}, {}, {}
    for slot in slots:
        use = material_binding.section(material, slot).get(slot, {})
        try:
            address = materials_apart.lies(use)
            uv, invalid, scale, offset, rotation = _mapping(doc, raw, vertices, faces, use, channels)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"{slot}: invalid texture mapping or missing UV attribute: {exc}") from exc
        if address not in seen:
            c, s = np.cos(rotation), np.sin(rotation)
            target = (uv * scale) @ [[c, s], [-s, c]] + offset
            chart = target[faces]
            if not np.isfinite(chart).all() or chart.min() < 0 or chart.max() > 1:
                raise ValueError(f'{slot}: ' + tr("表面烘焙需要 0 到 1 内的独立 UV。平铺 UV 请使用平铺烘焙。"))
            if np.any(invalid & (areas > 0)) or (_count_uv_overlaps(chart) > 1).any():
                raise ValueError(f'{slot}: ' + tr("选中表面的 UV 存在重叠或零面积，请展开独立 UV 或使用平铺烘焙。"))
            target[:, 1] = 1 - target[:, 1]
            seen[address] = target
        if address != (0, (1, 1), (0, 0), 0):
            charts[slot] = seen[address]
    return charts


def geometry(path: Path, node: int, primitive: int, *, bake: Path | None = None, slots=()):
    """The selected triangle surface in the file pose, including skinned and mirrored geometry."""
    model = Model(_load_glb(path))
    region = model.part_slices.get((node, primitive))
    if region is None:
        raise ValueError("The selected node and primitive do not identify a triangle surface in this scene")
    for (_, span, _), (raw, points, normals, faces) in zip(model.parts, primitives(model), strict=True):
        if span != region:
            continue
        p = points[faces]
        areas = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
        if not np.isfinite(areas).all() or not areas.sum():
            raise ValueError("No measurable surface on this primitive")
        bounds = p.reshape(-1, 3)
        facts = {"node": node, "primitive": primitive, "triangles": len(faces), "areaM2": float(areas.sum()),
                 "minM": bounds.min(0).tolist(), "maxM": bounds.max(0).tolist(),
                 "normalMin": normals.min(0).tolist(), "normalMax": normals.max(0).tolist()}
        if "TEXCOORD_0" not in raw["attributes"]:
            if bake:
                raise ValueError("Surface baking requires TEXCOORD_0")
            return facts
        uv = _read_accessor(model.doc, raw["attributes"]["TEXCOORD_0"], "VEC2").astype(float)
        chart = uv[faces]
        if not np.isfinite(chart).all():
            raise ValueError("TEXCOORD_0 contains non-finite values")
        facts.update(uvMin=chart.min((0, 1)).tolist(), uvMax=chart.max((0, 1)).tolist())
        if bake:
            if not slots:
                raise ValueError("Select at least one surface bake output")
            charts = _charts(model.doc, raw, len(points), faces, areas, slots)
            # glTF Y up, V down -> Blender Z up, V up.
            uv[:, 1] = 1 - uv[:, 1]
            np.savez(bake, points=points[:, [0, 2, 1]] * [1, -1, 1],
                     normals=normals[:, [0, 2, 1]] * [1, -1, 1], faces=faces, uv=uv, **charts)
        return facts
    raise ValueError("Missing surface binding")


def _ref(token):
    return (isinstance(token, list) and len(token) == 2 and isinstance(token[0], str)
            and (isinstance(token[1], str) or type(token[1]) is int and token[1] >= 0))


def _pairs(rows):
    return isinstance(rows, list) and all(isinstance(row, list) and len(row) == 2 for row in rows)


def dependencies(graph, images):
    """Return the exact upstream graph for each channel. Reject cycles and foreign references."""
    if not isinstance(graph, dict) or set(graph) - {"alpha"} != {"nodes", "links", "outputs"}:
        raise ValueError('A material graph requires "nodes", "links", "outputs" and accepts an optional "alpha"')
    nodes, links, outputs = graph["nodes"], graph["links"], graph["outputs"]
    if not isinstance(nodes, list) or not _pairs(links) or not isinstance(outputs, dict) or not outputs:
        raise ValueError("Supply a node list, a list of socket pairs and at least one output")
    if outputs.keys() - set(material_binding.SLOTS):
        raise ValueError(f"Allowed outputs: {material_binding.SLOTS}")
    full, incoming = {}, {}
    for row in nodes:
        fields = {"id", "type", "location", "settings", "inputs", "constants", "ramp", "image", "colorSpace"}
        if (not isinstance(row, dict) or row.keys() - fields or not isinstance(row.get("id"), str) or not row["id"]
                or row["id"] in full or not isinstance(row.get("type"), str)):
            raise ValueError(f"Each Blender node needs a unique id and type. Fields: {sorted(fields)}")
        key = row["id"]
        xy = row.get("location")
        if (not isinstance(xy, list) or len(xy) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in xy)):
            raise ValueError(f"{key}: give the node editor position as location [x,y]")
        if (not isinstance(row.get("settings", {}), dict) or not _pairs(row.get("inputs", []))
                or not _pairs(row.get("constants", []))):
            raise ValueError(f"{key}: settings is an object, inputs and constants are lists of [socket,value]")
        for ref, _ in [*row.get("inputs", []), *row.get("constants", [])]:
            if not _ref([key, ref]):
                raise ValueError(f"{key}: a socket must be its name or a nonnegative integer")
        if "ramp" in row and (row["type"] != "ShaderNodeValToRGB" or not row["ramp"] or not _pairs(row["ramp"])
                or any(type(pos) not in (int, float) or not 0 <= pos <= 1 or not isinstance(color, list)
                       or len(color) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in color)
                       for pos, color in row["ramp"])):
            raise ValueError(f"{key}: ShaderNodeValToRGB ramp requires [position (0..1), RGBA] entries")
        if row["type"] == "ShaderNodeTexImage" or "image" in row or "colorSpace" in row:
            if (row["type"] != "ShaderNodeTexImage" or not isinstance(row.get("image"), str) or row["image"] not in images
                    or row.get("colorSpace") not in ("sRGB", "Non-Color")):
                raise ValueError(f"{key}: supply an available image digest and colorSpace sRGB or Non-Color")
        full[key], incoming[key] = row, []
    for start, end in links:
        if not all(_ref(ref) and ref[0] in full for ref in (start, end)):
            raise ValueError(f"Unbound socket in link {start} -> {end}")
        incoming[end[0]].append([start, end])
    pending = {k: {src[0] for src, _ in edges} for k, edges in incoming.items()}
    ancestors = {}
    while pending:
        ready = [k for k, needed in pending.items() if needed <= ancestors.keys()]
        if not ready:
            raise ValueError(f"Cycle in Blender links: {sorted(pending)}")
        for key in ready:
            ancestors[key] = {key}.union(*(ancestors[k] for k in pending.pop(key)))
    result = {}
    if "alpha" in graph and ("baseColorTexture" not in outputs or not _ref(graph["alpha"]) or graph["alpha"][0] not in full):
        raise ValueError("alpha needs an output socket and a baseColorTexture to store its coverage")
    for slot, ref in outputs.items():
        if not _ref(ref) or ref[0] not in full:
            raise ValueError(f"{slot}: output does not name an existing node socket")
        used = ancestors[ref[0]]
        if slot == "baseColorTexture" and "alpha" in graph:
            used = used | ancestors[graph["alpha"][0]]
        result[slot] = {"output": ref, "nodes": [
            [{k: v for k, v in full[key].items() if k != "location"}, sorted(incoming[key], key=canonical)]
            for key in sorted(used)]}
        if slot == "baseColorTexture" and "alpha" in graph:
            result[slot]["alpha"] = graph["alpha"]
    canonical(graph)
    # An editor can update its graph in place. The saved dependency description must not change with it.
    return deepcopy(result)


CONTRACT = """Author an editable Blender shader for the requested material. Return the graph as JSON, no Python.
It is saved in a .blend file. Individual channels are baked by Cycles on a UV tile or the supplied surface.
The material can be used on a model, as a VFX texture, or as a scene picture. Input data can include the existing
graph, geometric measurements in metres, and archived image digests. Keep IDs of nodes that stay in use.
The object has nodes (list), links (list), outputs (object). Optional top-level alpha is a scalar
[node id, output socket] baked into baseColorTexture's alpha on the same UVs. 0 is transparent and 1 opaque.
Without this socket the base colour has no alpha channel. A model's OPAQUE mode ignores alpha.
A node has id (unique string), type (actual Blender ShaderNode class name), location [x,y] in the node editor.
Optional fields: settings (Blender scalar, enum or bool RNA properties), inputs (array of [input socket, value]),
constants (array of [output socket, value] on constant nodes), ramp ([[position,RGBA],...] on ShaderNodeValToRGB).
For ShaderNodeTexImage include image (one supplied digest) and colorSpace ("sRGB" or "Non-Color"). Script, IES and
external node groups are unavailable because the .blend must be self-contained. Input and output sockets are exact
Blender names or zero-based integers. Use indices for repeated names. RGBA values are linear floats. A link is
[[source node id, output socket], [destination node id, input socket]]. Each output maps a channel to [node id, socket].
Allowed channels: baseColorTexture (linear color saved in sRGB), metallicRoughnessTexture (linear RGB, G roughness,
B metallic), normalTexture (the shader normal vector, baked in tangent space), occlusionTexture (linear red),
emissiveTexture (linear color saved in sRGB). Only supplied outputs are baked. Independent unchanged channel graphs
can reuse their previous maps. Geometry is fixed. In tile mode the surface is an XY square with full 0..1 UVs.
"""


def _inspect(store, graph, images):
    dependencies(graph, images)
    script = Path(__file__).parent / "scripts" / "blender_material_nodes.py"
    job = {"graph": graph, "images": {k: str(path) for k, path in images.items()}, "inspect": True}
    with tempfile.TemporaryDirectory(dir=store.root) as temp:
        folder = Path(temp)
        config = folder / "job.json"
        config.write_text(canonical(job), encoding="utf-8")
        result = folder / "sockets.json"
        blender.run(script, [config], cwd=folder, what=tr("检查材质节点"), store=store, writes=[result],
                    limit="wait.blender_bake", reads=list(images.values()))
        return json.loads(result.read_text(encoding="utf-8"))


def _checked_graph(store, graph, images):
    report = _inspect(store, graph, images)
    issues = report["issues"]
    if not issues:
        return graph

    def restore(answer):
        values = answer.get("indices") if isinstance(answer, dict) else None
        if (not isinstance(values, list) or set(answer) != {"indices"} or len(values) != len(issues)
                or any(type(n) is not int or n not in {row[0] for row in issue["allowed"]}
                       for issue, n in zip(issues, values, strict=True))):
            raise ValueError("Return one enabled socket index for each rejected connection, in the order given.")
        corrected = deepcopy(graph)
        for issue, n in zip(issues, values, strict=True):
            target = corrected
            for part in issue["path"][:-1]:
                target = target[part]
            target[issue["path"][-1]] = n
        return _checked_graph(store, corrected, images)

    question = (
        'Correct only unavailable or ambiguous sockets. Return {"indices":[...]} in the given order. '
        'Each allowed entry is [index, actual name, data type] from Blender. All other fields are retained. '
        + canonical(report)
    )
    raise ai.Repair(tr("节点接口与本机 Blender 不一致，请检查连接"), question, restore)


def repair(store, graph, images):
    try:
        return _checked_graph(store, graph, images)
    except ai.Repair as exc:
        return ai.ask(ai.here(store), exc.instruction, exc.check, agent=True).value


def design(store, prompt, graph, facts, images, *, sources=()):
    if not prompt.strip():
        raise ValueError(tr("请填写材质要求"))
    data = {"request": prompt, "existing": graph, "geometry": facts, "images": list(images), "sources": list(sources)}

    def check(raw):
        try:
            return _checked_graph(store, raw, images)
        except blender.BlenderError as exc:
            raise ValueError(str(exc)) from exc

    return ai.ask(ai.here(store), CONTRACT + canonical(data), check, agent=True,
                  files={k + ".png": path for k, path in images.items()}).value


def snapshot_tiles(store, folder, jobs):
    """Open native channel images as editable, packed nodes. The pixels already exist, so do not bake them again."""
    if not jobs:
        return
    config = folder / "tiles.json"
    config.write_text(canonical({"tiles": jobs}), encoding="utf-8")
    writes = [Path(job["out"]) / "source.blend" for job in jobs]
    reads = [Path(path) for job in jobs for path in job["images"].values()]
    source = Path(__file__).parent / "scripts" / "blender_material_nodes.py"
    result = blender.result(blender.run(source, [config], cwd=folder, what=tr("烘焙材质"), store=store,
                                        writes=writes, limit="wait.blender_bake", reads=reads))
    if result.get("tiles") != len(writes):
        raise Problem(422, tr("材质烘焙未完成"))


def author(store, folder, graph, images, side, geometry_id, *, prior=None, previous=None, mesh=None):
    """Copy earlier maps only on verified channel identity. Any change is baked against the new graph."""
    if type(side) is not int or side <= 0 or side > const("format.texture_side"):
        raise ValueError(tr("贴图边长应为正整数，最多 {limit} 像素", limit=const("format.texture_side")))
    inputs = dependencies(graph, images)
    keys = {name: digest([2 if mesh else 1, side, geometry_id, program]) for name, program in inputs.items()}
    can_open = bool(prior and prior["geometry"] == geometry_id)
    retained, pending = [], []
    for name, key in keys.items():
        if can_open and prior["keys"].get(name) == key:
            source = previous / (name + ".png")
            if file_digest(source) != prior["files"][name]:
                raise ValueError(tr("材质文件已变更，请检查来源"))
            shutil.copyfile(source, folder / source.name)
            retained.append(name)
        else:
            pending.append(name)
    mask = "baseColorTexture" in pending and "alpha" in graph
    storage.need_room(folder, side * side * 4 * (len(pending) + int(mask)))
    job = {"graph": graph, "images": {k: str(path) for k, path in images.items()}, "side": side,
           "geometry": geometry_id, "out": str(folder), "bake": pending}
    if mesh is not None:
        job["mesh"] = str(mesh)
    if can_open:
        path = previous / "source.blend"
        if file_digest(path) != prior["files"]["blend"]:
            raise ValueError(tr("材质文件已变更，请检查来源"))
        job.update(snapshot=str(path), prior=prior["graph"])
    config = folder / "job.json"
    config.write_text(canonical(job), encoding="utf-8")
    source = Path(__file__).parent / "scripts" / "blender_material_nodes.py"
    writes = [folder / "source.blend", *(folder / (k + ".png") for k in pending)]
    if mask:
        writes.append(folder / "alpha.png")
    result = blender.result(blender.run(source, [config], cwd=folder, what=tr("烘焙材质"), store=store,
                                        writes=writes, limit="wait.blender_bake",
                                        reads=[*images.values(), *([path] if can_open else []), *([mesh] if mesh else [])]))
    if result.get("baked") != pending:
        raise Problem(422, tr("材质烘焙未完成"))
    if mask:
        # Cycles emission bakes RGB. Keep the RGB colour transform separate from linear coverage.
        base, alpha = folder / "baseColorTexture.png", folder / "alpha.png"
        with open_texture(base.read_bytes(), formats=["PNG"]) as rgb, open_texture(alpha.read_bytes(), formats=["PNG"]) as channel:
            if rgb.size != channel.size or rgb.size != (side, side):
                raise ValueError(tr("材质烘焙未完成"))
            rgba = rgb.convert("RGBA")
            rgba.putalpha(channel.getchannel("R"))
            rgba.save(base)
        alpha.unlink()
    hashes = {"blend": file_digest(writes[0])}
    for slot in keys:
        data = (folder / (slot + ".png")).read_bytes()
        with open_texture(data, formats=["PNG"]) as im:
            if im.size != (side, side):
                raise ValueError(tr("材质烘焙未完成"))
            im.verify()
        hashes[slot] = hashlib.sha256(data).hexdigest()
    config.unlink()
    return {"geometry": geometry_id, "graph": graph, "side": side, "keys": keys, "files": hashes,
            "reused": retained, "baked": pending, "openedSnapshot": can_open, "retainedNodes": result["retained"]}
