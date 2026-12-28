"""Editable drafts during a design question. Only an explicit selection becomes an answer.

The session that started the question and its tools share a working directory. A draft is
data owned by that session, never a command attached to the resulting effect. A later
step, a retry after a crash and the engine players all receive the expanded design.
"""
from __future__ import annotations

import copy
import hashlib
import math
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from .. import agent_files, blender, designing, input_checks, vfx_textures
from ..const import const, shown
from ..formats import SpecError, keys_of
from ..i18n import tr
from ..store import Problem
from . import gas, images, meshes, parts, review
from .compile import compile_design, mesh_probes

HELP = """# Working in the design session
vfx(action="prototype", params={...}) compiles a working effect without placing or saving over anything.
params.frames is a list of absolute frame numbers from 0 at the start. It renders those instants with the actual player. [] skips scene frames.
With params.view {eye:[x,y,z], target:[x,y,z]} the camera stays at those world coordinates in metres with a 40 degree vertical field of view. Without view the camera follows the effect. Each view can set daylight (-1 off, 0 night, 1 noon), ruled (grid), size [width,height] in pixels (640 by 360 if omitted), channel and ev. channel is final for the stage, rgb for the effect's colour against black, alpha for opacity, depth for opaque depth. Additive light can contribute colour with zero alpha. ev multiplies linear colour by 2^ev before clipping to the screen, only for final and rgb. The default is final at 0 EV. These are inspection settings and do not change the design.
params.view can be a list of cameras. A single build renders each requested frame from each camera, in list order. params.sheet=true also returns labelled contact sheets, with F for frame and V for camera numbered from 1. Original files remain individually available. A dialogue channel receives the sheets in place of separate images for that call.
params.patterns is an optional list of {layer,cell?} queries for the actual baked textures before dynamic UV mapping, noise and lighting. A flipbook requires cell from 0 at top left in row order. Each file shows the named columns, one tile above, 2 by 2 below. seams reports mean and maximum absolute differences of opposite edge pixels on each axis (0..1), not a rating. For RGBA, rgb displays colour with alpha and the rgb measurements use premultiplied linear channels. paths has a coverage map for each bend or straighten operation at its zero-based index, in the coordinates of that step. covered counts pixel centres inside the strip. overlaps counts those reached at different distances along it, shown in orange.
params.probes is an optional list of {layer,frame,near:[x,y,z]} or {layer,frame,vertex} queries. layer names a mesh layer with an asset, frame is a frame of its phase from zero, coordinates are metres relative to the effect before travel. With repeat also give copy from zero. Each result lists matches with position and pin for the given vertex or every nearest vertex. A layer with follow set to that layer id and pin set to a returned pin follows the vertex on the actual moving mesh. No binding is created by a query. Probes also work with frames=[].
Any probe may include gapTo:{layer,copy?} for an asset mesh in the same phase (copy required with repeat). Each match then includes gap, the unsigned distance in metres from the matched vertex to the nearest nondegenerate triangle on that moving surface at that frame. Geometry ignores visibility and transparency. inLifetime on the result and gapTo reports whether each instance is within its lifetime. Probes hold the endpoint pose outside that interval.
params.graph accepts a complete design. Alternatively params.script (inline Blender Python) or params.script_path (a Python file in this session) computes the complete design in the variable graph.
For prototype and blender_texture a successful script returns scriptSource with its SHA-256 and session file. Instead of resending a script you can supply params.script_patch as described by scriptPatchGuide. Its baseSha256 identifies the exact source used by this action in this session. It changes only the source, not the initial graph. Draft selection is independent.
When currentBuild is present, this session has a checked copy of the prototype script explicitly selected for the previous version. sections lists the locations of its top-level Python definitions. The exact input used for that run may precede the current design.
To read a prototype source call vfx(action="prototype", params={"readSource":{"sha256":"...","line":1,"count":...}}) alone. Line is one-based. Omitting count reads to the end. This works with currentBuild.sha256 and this session's prototype script receipts. To edit that source, script_patch takes {"baseSha256":"...","edits":[{"line":1,"remove":0,"text":"..."}]} in rising non-overlapping original line numbers. Remove that many complete lines, then insert the exact text including line breaks.
With a script or script_patch, params.fromBuild=currentBuild.sha256 initializes graph to the original script input, including None for a new design. It excludes params.draft. Without fromBuild or draft the input is the current design. A script runs only on an explicit request. The checked result is still a draft until selected.
In that script asset(obj) or asset([obj, ...]) returns one id for shape.asset. Each call freezes only the listed Blender objects at their evaluated world transforms, with modifiers, at the time of the call. Z-up (x,y,z) becomes Y-up (x,z,-y) in metres. Use fileScale=1 to keep those coordinates. The result contains triangles, normals and UVs where present. Multiple calls can build independent meshes in the same script. Only referenced meshes are kept.
asset(objects, frames=[...]) plays the scene frame by frame from scene.frame_start and records the objects at the listed Blender frame numbers and at every whole frame between two neighbours of the list. shape.pose=0 is the first listed frame, 1 is the next, and so on; a fractional pose is that share of the way in Blender frames, through all that was recorded between them. The shape.pose curve controls the sampling over lifetime independently of the scene frame rate. All recorded frames must have identical vertex and face ordering. Only positions and normals change; UVs and materials come from the first listed frame. The current Blender frame is restored after capture. asset without frames reads the current state and does not play the scene.
The script begins with graph set to the design being revised (None for a new design), or to the earlier draft named by params.draft.
Only plain JSON data in graph is used. The script runs in a separate Blender session, not in the game.
params.changes applies the same changes as a revision to the specified draft or existing design. Omit graph, script and changes to inspect that version again.
The tool returns a draft id and the rendered pictures. A draft with missing images or fluid recordings can be checked but cannot be rendered yet.
Instead of writing the graph again in the final answer, you may put {"draft":"the returned id"} in its graph field. Supply the other answer fields as usual.
Only drafts made in this question exist. A selected draft is checked against the same locks and requirements as a direct answer."""

_lock = threading.RLock()


def help_with_limits():
    return (HELP + f"\nA view fits a GPU texture of up to {const('format.texture_side')} pixels per side. "
            f"The configured limit is {const('size.effect_preview_pixels')} pixels in one shot for multisample colour, depth and output memory. "
            f"ev accepts {-const('format.exposure_down')} to {const('format.exposure_up')} so its multiplier fits a normal 32-bit float.")


def _owner(store, info):
    return agent_files.tool_session(store, info, Workshop.scope)


def show_tool_picture(store, info, path: Path) -> None:
    """Alongside the tool response, a dialogue channel needs the image itself, unlike a program that reads the file."""
    owner = _owner(store, info)
    if owner is not None and owner.dialogue:
        if path.resolve().parent != owner.folder.resolve():
            raise Problem(422, tr("工具无法将预览图交给当前工作目录"), code="PATH_OUTSIDE_JOB_DIR")
        owner.attach(path.name, path.read_bytes())


def call(store, info, params):
    working = _owner(store, info)
    if working is None:
        raise Problem(409, tr("只能在当前特效设计会话中试做"), code="VFX_SESSION")
    try:
        return working.make(params)
    except SpecError as exc:
        from .api import refusal
        raise refusal(exc) from exc


# This is part of the host, not code supplied by the agent. A temporary scene ensures
# selection, hidden siblings and transform parents never add content to an asset.
_ASSETS = blender.PLAY + """import hashlib
import struct
output = Path(job["out"]).parent

import numpy as np

def _read_surface(obj, deps):
    current = obj.evaluated_get(deps)
    mesh = bpy.data.meshes.new_from_object(current, preserve_all_data_layers=True, depsgraph=deps)
    if not mesh or not mesh.polygons:
        raise ValueError("asset needs surfaces with faces on each object")
    mesh.transform(current.matrix_world)
    if current.matrix_world.to_3x3().determinant() < 0:
        mesh.flip_normals()
    for index, slot in enumerate(current.material_slots):
        if slot.link == "OBJECT":
            mesh.materials[index] = slot.material
    return mesh

def _topology(mesh):
    loops = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    first = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", first)
    return len(mesh.vertices), loops.tobytes(), first.tobytes()

def _between(a, b):
    whole = range(math.floor(min(a, b)) + 1, math.ceil(max(a, b)))
    return list(whole if a <= b else reversed(whole))

def _record(scene, objects, frames):
    # Coordinates of every object at each listed frame and each whole frame between neighbours of the list.
    wanted = set(frames).union(*(_between(a, b) for a, b in zip(frames, frames[1:])))
    meshes, topology, seen = [], None, {}
    for frame in play(scene, wanted):
        deps = bpy.context.evaluated_depsgraph_get()
        now, coords = [_read_surface(obj, deps) for obj in objects], []
        shapes = [_topology(mesh) for mesh in now]
        topology = topology or shapes
        for j, mesh in enumerate(now):
            if shapes[j] != topology[j]:
                raise ValueError(f"asset object {j}, frame {frame}: morphs require the original vertex and face ordering")
            coords.append(np.empty(3 * len(mesh.vertices), np.float32))
            mesh.vertices.foreach_get("co", coords[-1])
        seen[frame] = coords
        if frame == frames[0]:
            meshes = now
        else:
            for mesh in now:
                bpy.data.meshes.remove(mesh)
    return meshes, seen

def _samples(frames, seen):
    # What to keep, as (position in the list, coordinates). Between two listed frames nothing is kept when a straight
    # line from one to the other passes through all of it, to a hundred-thousandth of the size of what was recorded.
    points = np.concatenate([part.reshape(-1, 3) for coords in seen.values() for part in coords])
    close = 1e-5 * float(np.ptp(points, axis=0).max())
    for i, (a, b) in enumerate(zip(frames, frames[1:])):
        inner = [(f, (f - a) / (b - a)) for f in _between(a, b)]
        if any(np.abs(here - (start + (end - start) * share)).max() > close
               for f, share in inner for start, here, end in zip(seen[a], seen[f], seen[b])):
            yield from ((i + share, seen[f]) for f, share in inner)
        yield i + 1, seen[b]

def _note(path, positions):
    raw = path.read_bytes()
    size, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20 + size])
    doc.setdefault("extras", {})["assetStudioPoses"] = positions
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + raw[20 + size:]
    path.write_bytes(raw[:8] + struct.pack("<I", 12 + len(body)) + body)

def asset(objects, *, frames=None):
    if isinstance(objects, bpy.types.Object):
        objects = [objects]
    if not isinstance(objects, (tuple, list)) or not objects:
        raise ValueError("asset needs a Blender object or a nonempty list of objects")
    if not all(isinstance(obj, bpy.types.Object) for obj in objects):
        raise ValueError("asset accepts Blender objects only")
    if len(set(objects)) != len(objects):
        raise ValueError("asset received the same object more than once")
    if bpy.context.mode != 'OBJECT':
        raise ValueError("asset reads the evaluated mesh in OBJECT mode")
    if frames is not None and (
            not isinstance(frames, (list, tuple)) or len(frames) < 2 or
            any(type(f) not in (int, float) or not math.isfinite(f) for f in frames)):
        raise ValueError("asset frames needs a file pose and at least one morph sample, as finite Blender frame numbers")
    if not all(obj.name in bpy.context.view_layer.objects for obj in objects):
        raise ValueError("asset needs objects in the active view layer")
    scene = bpy.context.scene
    restore = scene.frame_current, scene.frame_subframe
    copies = []
    stage = bpy.data.scenes.new("Snapshot")
    positions = []
    try:
        if frames is None:
            deps = bpy.context.evaluated_depsgraph_get()
            surfaces = [_read_surface(obj, deps) for obj in objects]
        else:
            surfaces, seen = _record(scene, objects, frames)
        for mesh in surfaces:
            part = bpy.data.objects.new("Surface", mesh)
            copies.append(part)
            stage.collection.objects.link(part)
        if frames is not None:
            for part in copies:
                part.shape_key_add(name="Basis", from_mix=False)
            for position, coords in _samples(frames, seen):
                positions.append(position)
                for part, here in zip(copies, coords):
                    key = part.shape_key_add(name=f"Pose {len(positions)}", from_mix=False)
                    key.data.foreach_set("co", here)
                    key.value = 0
        path = output / "snapshot.glb"
        path.unlink(missing_ok=True)
        with bpy.context.temp_override(scene=stage, view_layer=stage.view_layers[0]):
            options = bpy.ops.export_scene.gltf.get_rna_type().properties
            dense = {p: False for p in ("export_try_sparse_sk", "export_try_omit_sparse_sk") if p in options}
            status = bpy.ops.export_scene.gltf(
                filepath=str(path), export_format="GLB", use_active_scene=True,
                export_yup=True, export_normals=True, export_texcoords=True,
                export_animations=False, export_skins=False, export_morph=frames is not None,
                export_morph_normal=True, **dense)
        if status != {"FINISHED"} or not path.is_file():
            raise RuntimeError("Blender did not create the requested mesh")
        if frames is not None and len(positions) >= len(frames):
            _note(path, positions)
        with path.open("rb") as stream:
            key = "glb-" + hashlib.file_digest(stream, "sha256").hexdigest()
        path.replace(output / (key + ".glb"))
        return key
    finally:
        bpy.data.scenes.remove(stage)
        for obj in copies:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        if frames is not None:
            scene.frame_set(restore[0], subframe=restore[1])

scope["asset"] = asset
"""


def _collect(store, folder, graph):
    if not isinstance(graph, dict):
        return
    selected = {s["asset"] for _, s in meshes.used(graph) if isinstance(s.get("asset"), str)}
    # Read only files the host created in its own temporary directory. A key from
    # the graph is never interpreted as a path or used as a new library name.
    for path in folder.glob("glb-*.glb"):
        if path.stem not in selected:
            continue
        with path.open("rb") as src:
            key = "glb-" + hashlib.file_digest(src, "sha256").hexdigest()
        if key != path.stem:
            raise SpecError("script", "网格内容已经变化，需要重新运行生成它的脚本")
        item = store.import_path(path, source="mcp", operation={"kind": "blender_build", "workflowIntermediate": True})
        if item["id"] != key:
            raise SpecError("script", "存档后的网格与本次生成的编号不一致")


def _build(store, script, before):
    if not isinstance(script, str) or not script.strip():
        raise SpecError("script", "需要生成 graph 的 Blender 脚本")
    return blender.compose(script, variable="graph", before=before, what=tr("用 Blender 计算特效设计"), store=store,
                           helpers=_ASSETS, collect=lambda folder, result: _collect(store, folder, result))


def _view(data, path="view"):
    keys_of(data, ("eye", "target", "daylight", "ruled", "size", "channel", "ev"), ("eye", "target"), path)
    for name in ("eye", "target"):
        point = data[name]
        if (not isinstance(point, list) or len(point) != 3 or
                any(type(n) not in (int, float) or not math.isfinite(n) for n in point)):
            raise SpecError(f"{path}.{name}", "需要三个有限数字组成的世界坐标")
    if data["eye"] == data["target"]:
        raise SpecError(path, "相机位置和目标不能重合")
    if "daylight" in data:
        try:
            input_checks.validate_finite_float(data["daylight"], -1, 1, f"{path}.daylight")
        except input_checks.InputError as exc:
            raise SpecError(f"{path}.daylight", exc.user_message) from exc
    if "size" in data:
        size = data["size"]
        if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
            raise SpecError(f"{path}.size", "需要正整数像素尺寸 [width, height]")
        if max(size) > const("format.texture_side"):
            raise SpecError(f"{path}.size", f"{shown('format.texture_side')}上限为 {const('format.texture_side')} 像素")
        if size[0] * size[1] > const("size.effect_preview_pixels"):
            raise SpecError(f"{path}.size", f"试渲染每帧最多 {const('size.effect_preview_pixels')} 像素，"
                            f"可在「设置 → 运行限制」调整「{shown('size.effect_preview_pixels')}」")
    if "channel" in data and data["channel"] not in ("final", "rgb", "alpha", "depth"):
        raise SpecError(f"{path}.channel", "可选 final、rgb、alpha 或 depth")
    if "ev" in data:
        if data.get("channel") in ("alpha", "depth"):
            raise SpecError(f"{path}.ev", "曝光仅影响 final 和 rgb 的亮度")
        try:
            input_checks.validate_finite_float(data["ev"], -const("format.exposure_down"), const("format.exposure_up"), "ev")
        except input_checks.InputError as exc:
            raise SpecError(f"{path}.ev", exc.user_message) from exc
    if "ruled" in data and type(data["ruled"]) is not bool:
        raise SpecError(f"{path}.ruled", "需要 true 或 false")
    return data


def _cameras(data):
    if not isinstance(data, list):
        return _view(data)
    if not data:
        raise SpecError("view", "指定相机时需要至少一个视角")
    return [_view(row, f"view[{i}]") for i, row in enumerate(data)]


class Workshop:
    scope = "vfx_design"

    def __init__(self, store, previous, *, render_with=None, earlier=None):
        self.render_with = render_with
        self.store = store
        self.previous = previous
        self.earlier = earlier
        self.pinned = {}
        self.selected = None

    def describe_build(self):
        """Only structural information is sent up front. The exact text is readable on demand."""
        import ast

        record = self.earlier
        text = record["script"]
        sections = [dict(name=node.name, line=node.lineno, end=node.end_lineno)
                    for node in ast.parse(text).body if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))]
        return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "lines": len(text.splitlines()),
                "sections": sections, "hasInput": record["input"] is not None}

    @contextmanager
    def open(self, folder, check_cancelled, *, dialogue=False):
        # A correction opens a new session. Nothing from a refused or interrupted
        # question can be implicitly selected by the next one, even in a reused folder.
        self.selected = None
        working = _Session(self.store, self.previous, folder, check_cancelled, dialogue, self.render_with, self.pinned)
        with agent_files.bind_tool_session(self.store, folder, self.scope, working) as live:
            working.sources = live.sources("prototype")
            if self.earlier is not None:
                receipt = working.sources.record(self.earlier["script"])
                working.base = {receipt["sha256"]: self.earlier["input"]}
            self._working = working
            try:
                yield
            finally:
                self._working = None

    def images(self):
        return self._working.take_images()

    def select(self, answer):
        """Keep only the chosen draft. Missing ids remain a format error, never the last successful graph."""
        self.selected = None
        if not isinstance(answer, dict):
            return answer
        choice = answer.get("graph")
        if not isinstance(choice, dict) or set(choice) != {"draft"}:
            return answer
        graph = self._working.find(choice["draft"])
        if graph is None:
            return answer
        if self.previous is not None:
            from .design import without_pictures
            graph = parts.between(without_pictures(self.previous), graph)
        self.selected = self._working.build_of(choice["draft"])
        return {**answer, "graph": graph}


class _Session:
    def __init__(self, store, previous, folder, check_cancelled, dialogue, render_with=None, pinned=None):
        self.pinned = pinned
        self.render_with = render_with
        self.store, self.previous, self.folder = store, previous, folder
        self.check_cancelled, self.dialogue = check_cancelled, dialogue
        self._drafts, self._images = {}, []
        self._builds, self.base = {}, {}
        self.sources = None

    def build_of(self, key):
        with _lock:
            return copy.deepcopy(self._builds.get(key))

    def attach(self, name, image):
        with _lock:
            self._images.append((name, image))

    def take_images(self):
        with _lock:
            drawings, self._images = self._images, []
            return drawings

    def find(self, key):
        with _lock:
            return copy.deepcopy(self._drafts.get(key)) if isinstance(key, str) else None

    def make(self, params):
        from . import design
        from ..workflow import procs

        self.check_cancelled()
        if "readSource" in params:
            keys_of(params, ("readSource",), ("readSource",), "params")
            try:
                return self.sources.excerpt(params["readSource"])
            except ValueError as exc:
                raise SpecError("readSource", str(exc)) from exc
        keys_of(params, ("graph", "changes", "script", "draft", "frames", "view", "sheet", "probes", "patterns",
                         "withComponents", "fromBuild"), ("frames",), "params")
        frames = params["frames"]
        if not isinstance(frames, list) or any(type(f) is not int or f < 0 for f in frames):
            raise SpecError("frames", "需要从 0 开始计数的非负整数列表")
        beside = params.get("withComponents")
        if "withComponents" in params:
            if self.render_with is None:
                raise SpecError("withComponents", "当前任务没有可供试渲染的前置特效组件")
            if (not isinstance(beside, list) or not beside or not all(isinstance(k, str) and k for k in beside)
                    or len(set(beside)) != len(beside) or not frames):
                raise SpecError("withComponents", "请列出互不重复的前置特效组件编号，frames 需要至少一帧")
        view = _cameras(params["view"]) if "view" in params else None
        sheet = params.get("sheet", False)
        if type(sheet) is not bool:
            raise SpecError("sheet", "需要 true 或 false")
        if len(params.keys() & {"graph", "script", "changes"}) > 1 or "graph" in params and "draft" in params:
            raise SpecError("params", "graph 提供完整设计，script 或 changes 修改指定版本，不能同时使用")
        source = None
        if "fromBuild" in params:
            sha = params["fromBuild"]
            if "script" not in params or "draft" in params or not isinstance(sha, str) or sha not in self.base:
                raise SpecError("fromBuild", "Use currentBuild.sha256 with a script and without draft.")
            graph = copy.deepcopy(self.base[sha])
        elif "draft" in params:
            graph = self.find(params["draft"])
            if graph is None:
                raise SpecError("draft", "当前会话中没有这个草稿")
            if "changes" not in params and "script" not in params:
                source = self.build_of(params["draft"])
        else:
            graph = design.without_pictures(self.previous) if self.previous is not None else None
        if "script" in params:
            procs.log(tr("正在用 Blender 计算特效草稿"))
            source = {"script": params["script"], "input": copy.deepcopy(graph)}
            graph = _build(self.store, params["script"], graph)
        elif "graph" in params:
            graph = copy.deepcopy(params["graph"])
        elif "changes" in params and graph is not None:
            graph, wrong = parts.put(params["changes"], graph)
            if wrong:
                raise wrong[0]
        if not isinstance(graph, dict):
            raise SpecError("graph", "需要一个完整的特效设计")
        if "meshes" in graph:
            raise SpecError("graph.meshes", "网格由系统嵌入，在 shape.asset 填入模型编号即可")
        # Restore the snapshots of untouched inputs exactly as the final answer will.
        ready = copy.deepcopy(graph)
        if self.previous:
            meshes.include(self.previous, ready)
            for name, old in (self.previous.get("textures") or {}).items():
                entries = ready.get("textures")
                if isinstance(entries, dict) and entries.get(name) == {k: v for k, v in old.items() if k != "url"}:
                    entries[name] = copy.deepcopy(old)
        wrong = design._textures(ready, self.previous)
        if wrong:
            raise wrong[0]
        ready = meshes.attached(self.store, vfx_textures.with_pictures(self.store, ready), pinned=self.pinned)
        missing = list(design.missing_textures(ready))
        printable = design.with_blanks(ready) if missing else ready
        compiled = compile_design(printable)
        probes = mesh_probes(printable, params["probes"]) if "probes" in params else []
        header = compiled.header
        total = header["total"]
        waiting = gas.missing(header["gases"])
        if frames and (missing or waiting):
            raise SpecError("frames", f"尚不能播放，缺少贴图 {missing} 或流体记录 {waiting}，仅检查可用 frames=[]")
        if any(f >= total for f in frames):
            raise SpecError("frames", f"该设计共 {total} 帧，帧号范围为 0 到 {total - 1}")
        draft = uuid.uuid4().hex
        pictures, sheets, page, patterns = [], [], [], []
        assembly = {}
        if "patterns" in params:
            from .schema import texture_names

            pending = {row["id"]: sorted(wants) for row in ready["layers"]
                       if (wants := texture_names(row).intersection(missing))}
            def pattern_image(png, label, tag):
                self.check_cancelled()
                name = f"{draft}-pattern-{len(patterns) + 1}{tag}.png"
                path = self.folder / name
                path.write_bytes(png)
                if self.dialogue:
                    self.attach(name, png)
                procs.log(label, picture=path)
                return name

            for facts, png, paths in images.patterns(compiled, params["patterns"], graph=printable, pending=pending):
                label = tr("图案检查 · {layer}", layer=facts["layer"])
                name = pattern_image(png, label, "")
                traces = []
                for detail, view in paths:
                    number = detail["index"] + 1
                    file = pattern_image(view, f"{label} · #{number}", f"-path-{number}")
                    traces.append({**detail, "file": file})
                patterns.append({**facts, "file": name, "paths": traces})
        if frames:
            procs.log(tr("正在用工坊播放器检查 {n} 帧草稿", n=len(frames)))
            count = len(view) if isinstance(view, list) else 1
            scene = self.render_with(printable, beside) if beside else compiled
            if beside:
                assembly = dict(withComponents=beside, assemblyExtent=scene.header["extent"],
                                assemblyNotes=scene.header["notes"])
            if absent := gas.missing(scene.header["gases"]):
                raise SpecError("withComponents", f"组合试渲染缺少流体记录 {absent}")
            for i, (frame, png) in enumerate(review.samples(scene, frames, self.check_cancelled, view=view)):
                name = f"{draft}-{i}.png"
                path = self.folder / name
                path.write_bytes(png)
                if self.dialogue and not sheet:
                    self.attach(name, png)
                camera = i % count + 1
                label = tr("试渲染 · 第 {frame} 帧", frame=frame)
                if isinstance(view, list):
                    label += f" · V{camera}"
                procs.log(label, picture=path)
                row = {"frame": frame, "file": name}
                if isinstance(view, list):
                    row["view"] = camera
                pictures.append(row)
                if sheet:
                    page.append(designing.Picture(f"F{frame}  V{camera}", png))
                    if len(page) == designing.ON_SHEET or i + 1 == len(frames) * count:
                        overview = designing.sheet(page)
                        file = f"{draft}-sheet-{len(sheets) + 1}.png"
                        (self.folder / file).write_bytes(overview)
                        if self.dialogue:
                            self.attach(file, overview)
                        sheets.append({"file": file, "labels": [pic.label for pic in page]})
                        page.clear()
            if len(pictures) != len(frames) * count:
                raise SpecError("frames", "试渲染缺少画面，请重新渲染")
        self.check_cancelled()
        with _lock:
            self._drafts[draft] = graph
            if source is not None:
                self._builds[draft] = source
        procs.log(tr("草稿已编译，共 {n} 帧，{layers} 个图层", n=total, layers=len(graph["layers"])))
        return dict(draft=draft, pictures=pictures, sheets=sheets, probes=probes, patterns=patterns,
                    totalFrames=total, notes=header["notes"], **assembly,
                    extent=header["extent"], texturesToDraw=missing, simulations=waiting)
