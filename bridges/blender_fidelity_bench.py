"""Blender side of the fidelity benchmark (core_daemon/fidelity_benchmark.py).

Imports a ground-truth GLB, normalises it once, then for every requested variant (the ground truth itself or a
controlled perturbation of it) renders the product's standard 4-view capture (same cameras as
blender_session_runner.py `_render_shots` default shots) in a chosen look, and samples surface points + normals
for exact 3D error metrics.

Usage: blender --background --factory-startup --python blender_fidelity_bench.py -- <req.json> <meta.json>

req = {
  "glb_path": str, "out_dir": str, "width": 768, "height": 576, "samples": 10, "points": 6000, "seed": 7,
  "variants": [{"name": "gt", "style": "studio"}, {"name": "len+5%", "op": "scale", "axis": "Y", "factor": 1.05}, ...]
}
ops: scale(axis, factor) | inflate(amount) | noise(amount, scale) | decimate(ratio) | smooth(iterations, factor)
     | drop_part(rank) | shift_part(rank, axis, amount) | taper(factor)
     amount values are fractions of the normalised size (longest side = 2.0).
styles: studio (product capture lighting) | alt_light (moved key light, warm world) | concept (flat light + ink lines)
"""
from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
if len(argv) < 2:
    raise SystemExit("Usage: blender_fidelity_bench.py -- <req.json> <meta.json>")
REQ = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
META_PATH = Path(argv[1])
OUT_DIR = Path(REQ["out_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _meshes() -> list[bpy.types.Object]:
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data and len(o.data.polygons) > 0 and not o.hide_render]


def _bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    """World bounds from vertex data (`bound_box` stays stale after mesh.transform until a depsgraph update)."""
    mn = np.full(3, 1e18)
    mx = np.full(3, -1e18)
    for o in objs:
        n = len(o.data.vertices)
        if n == 0:
            continue
        co = np.empty(n * 3, dtype=np.float64)
        o.data.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world)
        w = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        mn = np.minimum(mn, w.min(0))
        mx = np.maximum(mx, w.max(0))
    return Vector(mn.tolist()), Vector(mx.tolist())


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_normalised() -> None:
    """Import GLB, bake transforms, put the longer horizontal side on +Y (the product's length axis), longest side = 2."""
    _reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(REQ["glb_path"]))
    for o in list(bpy.context.scene.objects):
        if o.type not in ("MESH", "EMPTY"):
            bpy.data.objects.remove(o, do_unlink=True)
    meshes = _meshes()
    if not meshes:
        raise RuntimeError("GLB contains no meshes")
    # Bake parent transforms into the meshes so later ops work in world space
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.context.scene.objects):
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.transform(o.matrix_world)
        o.matrix_world = Matrix.Identity(4)
    mn, mx = _bounds(meshes)
    size = mx - mn
    rot = Matrix.Rotation(math.pi / 2.0, 4, "Z") if size.x > size.y else Matrix.Identity(4)
    for o in meshes:
        o.data.transform(rot)
    mn, mx = _bounds(meshes)
    span = max(mx - mn)
    s = 2.0 / max(1e-9, span)
    t = Vector((-(mn.x + mx.x) / 2.0, -(mn.y + mx.y) / 2.0, -mn.z))
    m = Matrix.Diagonal((s, s, s, 1.0)) @ Matrix.Translation(t)
    for o in meshes:
        o.data.transform(m)
        o.data.update()


def _apply_modifier(o: bpy.types.Object, mod: bpy.types.Modifier) -> None:
    bpy.context.view_layer.objects.active = o
    for other in bpy.context.selected_objects:
        other.select_set(False)
    o.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _parts_by_size() -> list[bpy.types.Object]:
    """Loose parts (separated per object) sorted by bounding-box volume, largest first."""
    for o in _meshes():
        bpy.context.view_layer.objects.active = o
        for other in bpy.context.selected_objects:
            other.select_set(False)
        o.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        try:
            bpy.ops.mesh.separate(type="LOOSE")
        except RuntimeError:
            pass  # Mesh already consists of a single connected component.
        bpy.ops.object.mode_set(mode="OBJECT")

    def vol(o: bpy.types.Object) -> float:
        mn, mx = _bounds([o])
        d = mx - mn
        return max(1e-9, d.x) * max(1e-9, d.y) * max(1e-9, d.z)

    return sorted(_meshes(), key=vol, reverse=True)


def _apply_variant(v: dict) -> dict:
    op = str(v.get("op") or "none")
    info: dict = {"op": op}
    meshes = _meshes()
    if op == "none":
        return info
    if op == "scale":
        ax = "XYZ".index(str(v.get("axis", "Y")).upper())
        f = float(v.get("factor", 1.05))
        sc = [1.0, 1.0, 1.0]
        sc[ax] = f
        for o in meshes:
            o.data.transform(Matrix.Diagonal((sc[0], sc[1], sc[2], 1.0)))
    elif op == "taper":
        f = float(v.get("factor", 0.2))
        for o in meshes:
            for vert in o.data.vertices:
                k = 1.0 + f * (vert.co.z / 2.0 - 0.5)  # wider at the top for f > 0
                vert.co.x *= k
                vert.co.y *= k
    elif op in ("inflate", "noise"):
        amount = float(v.get("amount", 0.01)) * 2.0
        for o in meshes:
            mod = o.modifiers.new("bench_disp", "DISPLACE")
            mod.strength = amount
            mod.mid_level = 0.0 if op == "inflate" else 0.5
            if op == "noise":
                tex = bpy.data.textures.new("bench_noise", type="CLOUDS")
                tex.noise_scale = float(v.get("scale", 0.12))
                mod.texture = tex
                mod.texture_coords = "GLOBAL"
            _apply_modifier(o, mod)
    elif op == "decimate":
        for o in meshes:
            mod = o.modifiers.new("bench_dec", "DECIMATE")
            mod.ratio = float(v.get("ratio", 0.05))
            _apply_modifier(o, mod)
    elif op == "smooth":
        for o in meshes:
            mod = o.modifiers.new("bench_smooth", "SMOOTH")
            mod.iterations = int(v.get("iterations", 20))
            mod.factor = float(v.get("factor", 0.8))
            _apply_modifier(o, mod)
    elif op in ("drop_part", "shift_part"):
        parts = _parts_by_size()
        rank = int(v.get("rank", 1))
        if len(parts) <= rank:
            info["skipped"] = f"only {len(parts)} parts"
            return info
        target = parts[rank]
        mn, mx = _bounds([target])
        info["part"] = target.name
        info["partSize"] = [round(c, 4) for c in (mx - mn)]
        if op == "drop_part":
            bpy.data.objects.remove(target, do_unlink=True)
        else:
            ax = "XYZ".index(str(v.get("axis", "Z")).upper())
            off = [0.0, 0.0, 0.0]
            off[ax] = float(v.get("amount", 0.05)) * 2.0
            target.data.transform(Matrix.Translation(Vector(off)))
    else:
        raise ValueError(f"unknown op {op}")
    for o in _meshes():
        o.data.update()
    return info


# ---------------------------------------------------------------------------
# Lighting / looks (studio = blender_session_runner._setup_studio_lighting_and_cam default branch)
# ---------------------------------------------------------------------------

def _look_at(cam_loc: Vector, target: Vector) -> Euler:
    d = target - cam_loc
    if d.length < 1e-6:
        return Euler((math.pi / 2.0, 0.0, 0.0), "XYZ")
    d = d.normalized()
    if abs(d.z) > 0.9995:
        return Euler((0.0 if d.z < 0 else math.pi, 0.0, math.pi / 2.0), "XYZ")
    return d.to_track_quat("-Z", "Y").to_euler()


def _setup_look(style: str, center: Vector, span: float, samples: int):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("bench_world")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    refl = nt.nodes.new("ShaderNodeBackground")
    w_str = {"studio": 0.80, "alt_light": 0.95, "concept": 1.6}[style]
    tint = (0.36, 0.30, 0.24) if style == "alt_light" else (0.33, 0.31, 0.29)
    refl.inputs["Color"].default_value = (*tint, 1.0)
    refl.inputs["Strength"].default_value = w_str
    camb = nt.nodes.new("ShaderNodeBackground")
    camb.inputs["Color"].default_value = (0.98, 0.98, 0.99, 1.0)
    camb.inputs["Strength"].default_value = 3.2
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(refl.outputs[0], mix.inputs[1])
    nt.links.new(camb.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])

    ls = max(0.45, span / 5.2)

    def light(tag: str, energy: float, loc: Vector, rot: Euler, size: float) -> None:
        ld = bpy.data.lights.new(f"bench_{tag}", type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(f"bench_{tag}", ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = rot

    if style == "alt_light":
        k_loc = center + Vector((3.6, 2.2, 2.6)) * ls
        light("Key", 330 * ls ** 2, k_loc, _look_at(k_loc, center), 4.0 * ls)
        f_loc = center + Vector((-3.0, -2.0, 3.0)) * ls
        light("Fill", 150 * ls ** 2, f_loc, _look_at(f_loc, center), 6.0 * ls)
    elif style == "concept":
        k_loc = center + Vector((-2.0, -3.0, 4.5)) * ls
        light("Key", 160 * ls ** 2, k_loc, _look_at(k_loc, center), 8.0 * ls)
    else:
        light("Key", 270 * ls ** 2, center + Vector((-3.2, -1.8, 3.8)) * ls, Euler(tuple(math.radians(a) for a in (42, -12, -32)), "XYZ"), 5.6 * ls)
        light("Fill", 250 * ls ** 2, center + Vector((3.8, 0.2, 3.4)) * ls, Euler(tuple(math.radians(a) for a in (48, 0, 80)), "XYZ"), 5.6 * ls)
        light("Rim", 260 * ls ** 2, center + Vector((-0.5, 3.8, 4.0)) * ls, Euler(tuple(math.radians(a) for a in (-36, 0, 175)), "XYZ"), 5.4 * ls)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(4, int(samples))
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.max_bounces = 6
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.render.use_freestyle = style == "concept"
    if style == "concept":
        scene.render.line_thickness_mode = "ABSOLUTE"
        scene.render.line_thickness = 1.6
        vl = bpy.context.view_layer
        vl.use_freestyle = True
        fs = vl.freestyle_settings
        ls0 = fs.linesets[0] if fs.linesets else fs.linesets.new("bench_lines")
        ls0.select_by_visibility = True
        ls0.select_silhouette = True
        ls0.select_border = True
        ls0.select_crease = True
        if ls0.linestyle is None:
            ls0.linestyle = bpy.data.linestyles.new("bench_linestyle")
        ls0.linestyle.color = (0.08, 0.08, 0.10)
        ls0.linestyle.thickness = 1.6
    cam_data = bpy.data.cameras.new("bench_cam")
    cam = bpy.data.objects.new("bench_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam, cam_data


def _cleanup_look() -> None:
    for o in list(bpy.context.scene.objects):
        if o.name.startswith("bench_"):
            bpy.data.objects.remove(o, do_unlink=True)


def _ortho_scale(view: str, mn: Vector, mx: Vector, w: int, h: int, margin: float) -> float:
    sx, sy, sz = max(0.05, mx.x - mn.x), max(0.05, mx.y - mn.y), max(0.05, mx.z - mn.z)
    vw, vh = {"top": (sy, sx), "side": (sy, sz), "front": (sx, sz)}[view]
    return max(vw, vh * (w / h)) * margin


def _render_4view(prefix: str, style: str) -> dict[str, str]:
    scene = bpy.context.scene
    meshes = _meshes()
    mn, mx = _bounds(meshes)
    center = (mn + mx) / 2.0
    span = max(0.1, (mx - mn).length)
    w, h = int(REQ.get("width", 768)), int(REQ.get("height", 576))
    cam, cd = _setup_look(style, center, span, int(REQ.get("samples", 10)))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    shots: dict[str, str] = {}
    try:
        for view in ("iso", "top", "front", "side"):
            if view == "top":
                cam.location = center + Vector((0.0, 0.0, span * 2.2))
                cam.rotation_euler = Euler((0.0, 0.0, math.pi / 2.0), "XYZ")
                cd.type, cd.ortho_scale = "ORTHO", _ortho_scale("top", mn, mx, w, h, 1.32)
            elif view == "front":
                cam.location = center + Vector((0.0, -span * 2.2, 0.0))
                cam.rotation_euler = _look_at(cam.location, center)
                cd.type, cd.ortho_scale = "ORTHO", _ortho_scale("front", mn, mx, w, h, 1.30)
            elif view == "side":
                cam.location = center + Vector((span * 2.2, 0.0, 0.0))
                cam.rotation_euler = _look_at(cam.location, center)
                cd.type, cd.ortho_scale = "ORTHO", _ortho_scale("side", mn, mx, w, h, 1.28)
            else:
                az, el, dist = math.radians(42.0), math.radians(28.0), span * 1.75
                cam.location = center + Vector((dist * math.cos(el) * math.sin(az), -dist * math.cos(el) * math.cos(az), dist * math.sin(el)))
                cam.rotation_euler = _look_at(cam.location, center)
                cd.type, cd.lens = "PERSP", 52.0
            cd.clip_end = span * 20.0
            fp = OUT_DIR / f"{prefix}_{view}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            shots[view] = str(fp)
    finally:
        _cleanup_look()
    return shots


def _sample_points(path: Path, n: int, seed: int) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    tris, nrm = [], []
    for o in _meshes():
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(o.matrix_world)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        idx = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", idx)
        t = co[idx.reshape(-1, 3)]
        tris.append(t)
        ev.to_mesh_clear()
    if not tris:
        raise RuntimeError("nothing to sample")
    t = np.concatenate(tris)
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    cr = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-14
    t, cr, area = t[keep], cr[keep], area[keep]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(t), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    a, b, c = (1 - sq), sq * (1 - r2), sq * r2
    pts = a[:, None] * t[pick, 0] + b[:, None] * t[pick, 1] + c[:, None] * t[pick, 2]
    nr = cr[pick] / np.linalg.norm(cr[pick], axis=1, keepdims=True)
    np.savez_compressed(path, points=pts.astype(np.float32), normals=nr.astype(np.float32))
    return {"triangles": int(len(t)), "surfaceArea": float(area.sum())}


def _export_mesh(path: Path) -> dict:
    """World-space vertices + triangles of every mesh (sorted by name) for core_daemon.silhouette_fit."""
    verts, faces, slices, cursor = [], [], [], 0
    for o in sorted(_meshes(), key=lambda ob: ob.name):
        me = o.data
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world)
        verts.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        faces.append(tri.reshape(-1, 3) + cursor)
        slices.append({"name": o.name, "start": cursor, "count": n})
        cursor += n
    np.savez_compressed(path, verts=np.concatenate(verts).astype(np.float32), faces=np.concatenate(faces).astype(np.int32))
    return {"vertices": cursor, "slices": slices}


def _apply_verts(path: Path) -> dict:
    with np.load(path) as z:
        allv = z["verts"].astype(np.float64)
    cursor = 0
    for o in sorted(_meshes(), key=lambda ob: ob.name):
        n = len(o.data.vertices)
        w = allv[cursor : cursor + n]
        inv = np.array(o.matrix_world.inverted())
        o.data.vertices.foreach_set("co", (w @ inv[:3, :3].T + inv[:3, 3]).ravel())
        o.data.update()
        cursor += n
    if cursor != len(allv):
        raise RuntimeError(f"vertex count mismatch applying {path.name}: scene {cursor} vs npz {len(allv)}")
    return {"applied": cursor}


result: dict = {"ok": True, "variants": {}}
try:
    for v in REQ.get("variants") or [{"name": "gt"}]:
        name = str(v["name"])
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        _import_normalised()
        info = _apply_variant(v)
        rec = {"info": info}
        if v.get("export_mesh"):
            rec["export"] = _export_mesh(Path(v["export_mesh"]))
        if v.get("apply_verts"):
            rec["apply"] = _apply_verts(Path(v["apply_verts"]))
        if v.get("render", True) is False:
            result["variants"][name] = rec
            continue
        if not info.get("skipped"):
            rec["renders"] = _render_4view(safe, str(v.get("style") or "studio"))
            if v.get("points", True):
                pp = OUT_DIR / f"{safe}_points.npz"
                rec["mesh"] = _sample_points(pp, int(REQ.get("points", 6000)), int(REQ.get("seed", 7)))
                rec["points"] = str(pp)
        result["variants"][name] = rec
except Exception as exc:  # report, never hang the caller
    result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:], "partial": result.get("variants")}
META_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("ASTUDIO_FIDELITY_BENCH_DONE", json.dumps({"ok": result.get("ok")}))
