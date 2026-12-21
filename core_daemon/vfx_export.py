"""Compile layered VFX designs into ordinary glTF meshes and transform tracks
(vfx_design.build); an old graph is converted to its design first.

The GLB carries the authoring graph as scene extras. Emissive geometry, animated
particle instances and geometric fades keep the clip playable in all three editors.
"""
from copy import deepcopy
import json
from math import cos, floor, isfinite, radians, sin, tau
from pathlib import Path
import re
import struct

from .i18n import tr
from .store import MAX_GLB_BYTES, Problem


BAKE_INFO = {
    "mode": "portable_mesh_animation",
    "label": "GLB 简化烘焙",
    "limitations": ["程序着色器转为网格和贴图", "动态透明度部分转换为缩放", "不包含引擎原生粒子系统"],
}
FRAMES = 180
FPS = 30
KINDS = {"rune", "portal", "sparks", "trail", "shockwave", "mist",
         "fissure", "lightning", "slash", "beam", "shield", "vortex",
         "meteor", "frost", "flame"}


# The bounds of a node parameter (curve() clamps a parameter and its keys to them).
RANGES = {"opacity": (0, 1), "count": (0, 256), "speed": (0, 5), "size": (.05, 4),
          "spin": (-3, 3), "height": (0, 4)}


def bounded(value, default, lo, hi):
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not isfinite(value):
        return default
    return min(hi, max(lo, value))


def curve(node, field, default, start):
    lo, hi = RANGES[field]
    params, keys = node.get("params", {}), node.get("keys", {})
    val = bounded(params.get(field), default, lo, hi)
    samples = {0: val}
    for key in keys.get(field, [])[:360]:
        if not isinstance(key, dict):
            continue
        frame = key.get("frame")
        if type(frame) is int and 0 <= frame < FRAMES:
            samples[frame] = bounded(key.get("value"), val, lo, hi)
    points = sorted(samples.items())
    index = 0
    output = []
    for global_frame in range(FRAMES):
        local = max(0, global_frame - start)
        while index+1 < len(points) and points[index+1][0] <= local:
            index += 1
        frame, value = points[index]
        if index+1 < len(points):
            nf, nv = points[index+1]
            value += (nv-value) * (local-frame)/(nf-frame)
        output.append(floor(value+.5) if field == "count" else value)
    return output


def integrated_rate(times, rates):
    # Trapezoids are exact for the studio's linear curves, including delayed starts.
    phase = [0.]
    for i in range(1, len(times)):
        phase.append(phase[-1] + (times[i]-times[i-1])*(rates[i]+rates[i-1])*.5)
    return phase


def yaw(angle):
    return [0, sin(angle/2), 0, cos(angle/2)]


def uniform(value):
    return [value]*3


class Gltf:
    def __init__(self, items, *, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None):
        from .licence_mark import manifest_fields

        self.bytes = bytearray()
        self.scene = {"nodes": [], "extras": {"assetStudioVfx": {"version":1,"fps":FPS,"items":items,"delivery":BAKE_INFO}}}
        self.anim = {"name": "StudioTimeline", "samplers": [], "channels": []}
        self.doc = {"asset":{"version":"2.0","generator":"AssetStudio VFX compiler","extras":{"assetstudio":manifest_fields(licence, licence_until, account_code=account_code)}},"scene":0,"scenes":[self.scene],
                    "accessors":[],"bufferViews":[],"nodes":[],"meshes":[],"materials":[]}
        self.clock = self.access([(i/FPS,) for i in range(FRAMES)], bounds=True)
        self.geometry = {}
        self.images = {}
        self.samplers = {}
        self.textures = {}
        self.material_counts = {}

    def add(self, table, value):
        entries = self.doc.setdefault(table, [])
        entries.append(value)
        return len(entries)-1

    def access(self, rows, bounds=False, *, joints=False):
        dim = len(rows[0])
        offset = len(self.bytes)
        pack = struct.Struct("<"+("H" if joints else "f")*dim).pack
        for row in rows:
            self.bytes.extend(pack(*row))
        if len(self.bytes) > MAX_GLB_BYTES-4*1024*1024:
            raise Problem(413, tr("烘焙的动画超过 GLB 容量，请分段导出特效"))
        view = self.add("bufferViews", {"buffer":0,"byteOffset":offset,"byteLength":len(self.bytes)-offset})
        result = {"bufferView":view,"type":{1:"SCALAR",2:"VEC2",3:"VEC3",4:"VEC4",16:"MAT4"}[dim],
                  "componentType":5123 if joints else 5126,"count":len(rows)}
        if bounds:
            result.update(min=[min(v) for v in zip(*rows)], max=[max(v) for v in zip(*rows)])
        return self.add("accessors", result)

    def node(self, name, parent=None, **fields):
        i = self.add("nodes", {"name":name, **fields})
        holder = self.scene["nodes"] if parent is None else self.doc["nodes"][parent].setdefault("children",[])
        holder.append(i)
        return i

    def track(self, idx, path, rows, *, interpolation="LINEAR"):
        if path == "scale":
            # Engine importers decompose transforms even before an emitter starts.
            # An exactly zero axis has no recoverable rotation.
            rows = [[max(.0001, value) for value in row] for row in rows]
        if all(row == rows[0] for row in rows):
            self.doc["nodes"][idx][path] = list(rows[0])
            return
        target = {"node":idx, "path":path}
        self.doc["nodes"][idx][path] = list(rows[0])
        self.anim["channels"].append({"target":target,"sampler":len(self.anim["samplers"])})
        self.anim["samplers"].append({"input":self.clock,"output":self.access(rows),"interpolation":interpolation})

    def layer_texture(self, binding, tile):
        from .vfx_textures import PNG_DATA_URL, decode_image_base64, read_texture_image

        url = binding.get("url")
        if not isinstance(url, str) or not url.startswith(PNG_DATA_URL):
            raise Problem(422, tr("特效图层贴图需要内嵌的 PNG 图像"))
        if url not in self.images:
            png = decode_image_base64(url)
            # Validate the decoded pixels while keeping the original encoding and alpha.
            read_texture_image(png, formats=("PNG",)).close()
            offset = len(self.bytes)
            if offset + len(png) > MAX_GLB_BYTES:
                raise Problem(413, tr("特效贴图超出 GLB 容量"))
            view = self.add("bufferViews", {"buffer": 0, "byteOffset": offset, "byteLength": len(png)})
            self.bytes.extend(png)
            self.bytes.extend(b"\0" * (-len(self.bytes) % 4))
            self.images[url] = self.add("images", {"name": str(binding.get("label") or "VFX texture")[:160],
                                                   "mimeType": "image/png", "bufferView": view})
        wrap = 10497 if tile > 1 else 33071  # REPEAT or CLAMP_TO_EDGE.
        if wrap not in self.samplers:
            self.samplers[wrap] = self.add("samplers", {"magFilter": 9729, "minFilter": 9729,
                                                        "wrapS": wrap, "wrapT": wrap})
        image, sampler = self.images[url], self.samplers[wrap]
        key = (image, sampler)
        if key not in self.textures:
            self.textures[key] = self.add("textures", {"source": image, "sampler": sampler})
        return self.textures[key]

    def material(self, name, rgb, opacity, texture=None):
        # Blender resolves each FBX conversion material by its glTF name.
        # Multi-effect scenes reuse "emitter" and may repeat an entire preset.
        number = self.material_counts.get(name, 0)
        self.material_counts[name] = number + 1
        if number:
            name = f"{name}_{number}"
        material = {"name":name,"doubleSided":True,"alphaMode":"BLEND",
            "emissiveFactor":rgb, "pbrMetallicRoughness":{"baseColorFactor":[*rgb,opacity],
            "metallicFactor":0, "roughnessFactor":.75}}
        if texture is not None:
            material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture}
            material["emissiveTexture"] = {"index": texture}
        return self.add("materials", material)

    def geometry_mesh(self, name, mat, points, uv=None):
        attrs = {"POSITION": self.access(points, bounds=True)}
        if uv:
            attrs["TEXCOORD_0"] = self.access(uv)
        return self.add("meshes", {"name": name, "primitives": [{"attributes": attrs, "material": mat}]})

    def rigid_batch(self, name, parent, mat, pts, uv, joints):
        """Repeat local geometry once per animated joint in one world-space mesh."""
        self.rigid_variants(name, parent, mat, joints, [(pts, uv)] * len(joints))

    def rigid_variants(self, name, parent, mat, joints, variants):
        """Batch independent silhouettes with one set of weights per particle."""
        n = len(joints)
        identity = tuple(float(i % 5 == 0) for i in range(16))
        pts = [p for vertices, _ in variants for p in vertices]
        uv = [t for _, coords in variants if coords for t in coords]
        attrs = {
            "POSITION": self.access(pts, bounds=True),
            "JOINTS_0": self.access([(i,0,0,0) for i,(vertices,_) in enumerate(variants) for _ in vertices], joints=True),
            "WEIGHTS_0": self.access([(1,0,0,0)]*len(pts)),
        }
        if uv:
            attrs["TEXCOORD_0"] = self.access(uv)
        mesh = self.add("meshes", {"name": name, "primitives": [{"attributes": attrs, "material": mat}]})
        skin = self.add("skins", {"joints": joints, "skeleton": parent,
                                  "inverseBindMatrices": self.access([identity]*n)})
        # Parent and scene transforms are already carried by the bones.
        self.node(f"{name}_{parent}_{skin}", mesh=mesh, skin=skin)

    def save(self, path):
        if self.images:
            graph_extras = self.scene["extras"]["assetStudioVfx"]
            graph_extras["items"] = deepcopy(graph_extras["items"])
            # Both graph spellings can be present. Reference the embedded pixels once.
            for item in graph_extras["items"]:
                for graph in (item.get("graph"), item.get("vfx")):
                    if not isinstance(graph, dict):
                        continue
                    for layer in graph.get("layers", []):
                        binding = layer.get("texture") if isinstance(layer, dict) else None
                        if isinstance(binding, dict) and binding.get("url") in self.images:
                            binding["image"] = self.images[binding.pop("url")]
        if self.anim["channels"]:
            self.doc["animations"] = [self.anim]
        self.doc["buffers"] = [{"byteLength":len(self.bytes)}]
        raw = json.dumps(self.doc, ensure_ascii=False, allow_nan=False, separators=(",",":")).encode()
        raw += b" "*(-len(raw)%4)
        size = 28 + len(raw) + len(self.bytes)
        if size > MAX_GLB_BYTES or len(raw) > 16*1024*1024:
            raise Problem(413, tr("特效组合超出 GLB 入库大小限制"))
        with Path(path).open("wb") as out:
            out.write(struct.pack("<4sIII4s", b"glTF", 2, size, len(raw), b"JSON"))
            out.write(raw)
            out.write(struct.pack("<I4s", len(self.bytes), b"BIN\0"))
            out.write(self.bytes)


def build_item(doc, item):
    kind = item.get("kind")
    if kind not in KINDS:
        raise Problem(422,tr("未知的特效类型"))
    name = str(item.get("name") or kind)[:160]
    graph = item.get("graph") or item.get("vfx") or {"version":1,"layers":[]}
    if not isinstance(graph,dict) or graph.get("version")!=1 or not isinstance(graph.get("layers"),list):
        raise Problem(422,tr("特效图结构无效"))
    if "design" not in graph:
        graph = _as_design(item)["graph"]
    color = item.get("color")
    if not color or not re.fullmatch(r"#[0-9a-fA-F]{6}", str(color)):
        raise Problem(422,tr("特效颜色需要六位 RGB"))
    rgb = []
    for pos in (1,3,5):
        v = int(color[pos:pos+2],16)/255
        rgb.append(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)
    start = int(bounded(item.get("startFrame"),0,0,179))
    intensity = bounded(item.get("intensity"),1,0,2)
    size = bounded(item.get("scale"),1,.01,100)
    root = doc.node(name, rotation=yaw(radians(bounded(item.get("rotation"),0,-36000,36000))))
    doc.track(root,"scale",[uniform(size if f>=start and item.get("visible",True) and intensity>0 else 0)
                            for f in range(FRAMES)])
    x,y,z = [bounded(item.get(k),0,-10000,10000) for k in ("x","y","z")]
    if item.get("anchor") == "preview":
        doc.track(root,"translation",[(x+sin(f*tau/120)*2.15, y+.55+sin(f*tau/60)*.18,
                                        z+cos(f*tau/120)*.92-1.35) for f in range(FRAMES)])
    else:
        doc.doc["nodes"][root]["translation"] = [x,y,z]
    from . import vfx_design

    if graph.get("materialAtlas"):
        from . import vfx_mesh_tracks

        vfx_mesh_tracks.build(doc, root, graph, color, start, intensity)
    else:
        vfx_design.build(doc, root, graph, rgb, start, intensity)


def design_of(item):
    """Export only an explicitly authored graph."""
    graph = item.get("graph") or item.get("vfx")
    if isinstance(graph, dict) and graph.get("design") and graph.get("layers"):
        return graph
    raise Problem(422, tr("需要组合特效图"))


def _as_design(item):
    return {**{k: v for k, v in item.items() if k != "vfx"}, "graph": design_of(item)}


def compile_vfx(items: list, file: Path, *, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None):
    """Write a self-contained GLB of the items' layered designs. Returns the path; the
    designs are kept in extras."""
    if not isinstance(items,list) or not items or any(not isinstance(item,dict) for item in items):
        raise Problem(422,tr("请至少选择一个特效实例"))
    try:
        items = [_as_design(item) for item in items]
        doc = Gltf(items, licence=licence, licence_until=licence_until, account_code=account_code)
        for item in items:
            build_item(doc,item)
        doc.save(file)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise Problem(422,tr("特效参数或关键帧无效")) from exc
    return Path(file)
