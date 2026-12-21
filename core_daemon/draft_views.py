"""Offline, orthographic Y-up GLB review images. No GPU or Blender required."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .motion_edit import _get_buffer_bytes, _load_glb, _read_accessor


_SIZE = 768
# First camera is at the positive end of the depth axis. Its opposite
# shares the same rays, with one image axis reversed after depth testing.
# (near, far, screen-right axis/sign, screen-down axis/sign, depth, flip)
_PAIRS = (
    ("front", "back", 0, 1, 1, -1, 2, 1),
    ("right", "left", 2, -1, 1, -1, 0, 1),
    ("top", "bottom", 0, 1, 2, 1, 1, 0),
)


@dataclass
class _Primitive:
    points: np.ndarray
    indices: np.ndarray
    factor: np.ndarray
    colors: np.ndarray | None
    uv: np.ndarray | None
    image: np.ndarray | None
    sampler: dict
    alpha_mode: str
    cutoff: float
    plain: bool


def _matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], float).reshape(4, 4).T
    q = np.asarray(node.get("rotation", [0, 0, 0, 1]), dtype=float)
    if not np.linalg.norm(q):
        raise ValueError("Invalid GLB rotation")
    x, y, z, w = q/np.linalg.norm(q)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ]) * node.get("scale", [1, 1, 1])
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


def _texture(doc, index, *, max_side=None):
    source = doc.gltf["images"][index]
    if "bufferView" in source:
        view = doc.gltf["bufferViews"][source["bufferView"]]
        data = _get_buffer_bytes(doc, view["buffer"])
        offset = view.get("byteOffset", 0)
        raw = data[offset:offset+view["byteLength"]]
    elif source.get("uri", "").startswith("data:image/"):
        raw = base64.b64decode(source["uri"].split(",", 1)[1], validate=True)
    else:
        raise ValueError("Draft views require embedded GLB textures")
    with Image.open(BytesIO(raw)) as im:
        if im.width*im.height > 67_108_864:
            raise ValueError("Draft texture exceeds 64 megapixels")
        if max_side is not None:
            im.thumbnail((max_side,max_side),Image.Resampling.BOX)
        return np.asarray(im.convert("RGBA"))


def _primitives(path):
    doc = _load_glb(path)
    gltf = doc.gltf
    nodes = gltf.get("nodes", [])
    images = {}

    def visit(index, parent, ancestors):
        if index in ancestors or not 0 <= index < len(nodes):
            raise ValueError("Invalid GLB node hierarchy")
        node = nodes[index]
        world = parent @ _matrix(node)
        for child in node.get("children", []):
            yield from visit(child, world, ancestors | {index})
        if "mesh" not in node:
            return
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            attr = prim["attributes"]
            pos = _read_accessor(doc, attr["POSITION"], "VEC3")
            points = pos @ world[:3, :3].T + world[:3, 3]
            if "indices" in prim:
                indices = _read_accessor(doc, prim["indices"], "SCALAR").astype(np.int32)
            else:
                indices = np.arange(len(pos), dtype=np.int32)
            if indices.min() < 0 or indices.max() >= len(points):
                raise ValueError("Draft triangle index outside vertex array")
            mat = gltf["materials"][prim["material"]] if "material" in prim else {}
            pbr = mat.get("pbrMetallicRoughness", {})
            factor = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]), dtype=np.float32)
            color = uv = image = None
            sampler = {}
            if "COLOR_0" in attr:
                color = _read_accessor(doc, attr["COLOR_0"]).astype(np.float32)
                if len(color) != len(points) or color.ndim != 2 or color.shape[1] not in (3, 4):
                    raise ValueError("Invalid draft vertex colors")
            if "baseColorTexture" in pbr:
                info = pbr["baseColorTexture"]
                tex = gltf["textures"][info["index"]]
                transform = info.get("extensions", {}).get("KHR_texture_transform", {})
                coord = transform.get("texCoord", info.get("texCoord", 0))
                uv = _read_accessor(doc, attr[f"TEXCOORD_{coord}"], "VEC2")
                if len(uv) != len(points):
                    raise ValueError("Invalid draft UV count")
                if transform:
                    r = transform.get("rotation", 0.)
                    c, s = np.cos(r), np.sin(r)
                    uv = uv*transform.get("scale", [1, 1]) @ [[c, s], [-s, c]] + transform.get("offset", [0, 0])
                if "sampler" in tex:
                    sampler = gltf["samplers"][tex["sampler"]]
                source = tex["source"]
                if source not in images:
                    images[source] = _texture(doc, source)
                image = images[source]
            yield _Primitive(points, indices.reshape(-1, 3), factor, color, uv, image, sampler,
                             mat.get("alphaMode", "OPAQUE"), mat.get("alphaCutoff", .5),
                             color is None and image is None and "baseColorFactor" not in pbr)

    if gltf.get("scenes"):
        roots = gltf["scenes"][gltf.get("scene", 0)].get("nodes", [])
    else:
        children = {child for node in nodes for child in node.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    for index in roots:
        yield from visit(index, np.eye(4), set())


def _wrap(index, size, mode):
    if mode == 33071:
        return np.clip(index, 0, size-1)
    if mode == 33648:
        index = index % (size*2)
        return np.minimum(index, size*2-1-index)
    return index % size


def _sample(prim, uv):
    h, w = prim.image.shape[:2]
    s, t = prim.sampler.get("wrapS"), prim.sampler.get("wrapT")
    # glTF UV origin is the upper left, exactly as in decoded PNG pixels.
    if prim.sampler.get("magFilter") == 9728:
        x, y = np.floor(uv*[w, h]).astype(int).T
        return prim.image[_wrap(y, h, t), _wrap(x, w, s)].astype(np.float32)/255
    pixel = uv*[w, h]-.5
    xy = np.floor(pixel).astype(int)
    dx, dy = (pixel-xy).astype(np.float32).T[:, :, None]
    x, y = xy.T
    x0, x1 = _wrap(x, w, s), _wrap(x+1, w, s)
    y0, y1 = _wrap(y, h, t), _wrap(y+1, h, t)
    return (((1-dx)*prim.image[y0, x0] + dx*prim.image[y0, x1])*(1-dy)
            + ((1-dx)*prim.image[y1, x0] + dx*prim.image[y1, x1])*dy)/255


def _colors(prim, tri, weights, depth):
    rgba = np.broadcast_to(prim.factor, (len(tri), 4)).copy()
    if prim.colors is not None:
        rgba[:, :prim.colors.shape[1]] *= np.einsum("ij,ijk->ik", weights, prim.colors[tri])
    if prim.image is not None:
        uv = np.einsum("ij,ijk->ik", weights, prim.uv[tri])
        samples = _sample(prim, uv)
        rgb = samples[:, :3]
        samples[:, :3] = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        rgba *= samples
    if prim.plain:
        # A material-free mesh would otherwise render as a solid white mask.
        a, b, c = prim.points[tri].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        lighting = np.abs(normal[:, depth])/np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
        rgba[:, :3] *= (.24+.58*lighting[:, None])
    if prim.alpha_mode == "OPAQUE":
        rgba[:, 3] = 1
    elif prim.alpha_mode == "MASK":
        rgba[:, 3] = rgba[:, 3] >= prim.cutoff
    rgb = np.clip(rgba[:, :3], 0, 1)
    rgba[:, :3] = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
    return np.rint(np.clip(rgba, 0, 1)*255).astype(np.uint8)


def _pixels(screen, triangles):
    """Vectorize triangle spans, keeping temporary buffers bounded for dense GLBs."""
    for first in range(0, len(triangles), 65536):
        tri = triangles[first:first+65536]
        pts = screen[tri]
        a, b, c = pts.transpose(1, 0, 2)
        ab, ac = b-a, c-a
        det = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
        lo = np.maximum(0, np.ceil(pts.min(axis=1))).astype(np.int32)
        hi = np.minimum(_SIZE-1, np.floor(pts.max(axis=1))).astype(np.int32)
        w, h = (hi-lo+1).T
        counts = np.where((w > 0) & (h > 0) & (np.abs(det) > 1e-10), w*h, 0)
        ends = np.cumsum(counts)
        begin = 0
        while begin < len(tri):
            stop = np.searchsorted(ends, ends[begin]+180000, side="right")
            ids = np.repeat(np.arange(begin, stop), counts[begin:stop])
            begin = stop
            if not len(ids):
                continue
            offset = np.arange(len(ids)) + ends[ids[0]]-counts[ids[0]] - ends[ids]+counts[ids]
            x = lo[ids, 0] + offset % w[ids]
            y = lo[ids, 1] + offset // w[ids]
            dx, dy = x-a[ids, 0], y-a[ids, 1]
            u = (dx*ac[ids, 1]-dy*ac[ids, 0])/det[ids]
            v = (dy*ab[ids, 0]-dx*ab[ids, 1])/det[ids]
            hit = (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8)
            if hit.any():
                yield (y[hit]*_SIZE+x[hit], tri[ids[hit]],
                       np.column_stack((1-u[hit]-v[hit], u[hit], v[hit])))


def _render_pair(primitives, center, scale, u, su, v, sv, depth):
    total = _SIZE*_SIZE
    closest = np.full(total, -np.inf)
    farthest = np.full(total, np.inf)
    front = np.zeros((total, 4), dtype=np.uint8)
    back = np.zeros_like(front)
    for prim in primitives:
        screen = ((prim.points[:, [u, v]]-center[[u, v]])*[su*scale, sv*scale] + (_SIZE-1)/2)
        for pixels, tri, weights in _pixels(screen, prim.indices):
            z = np.einsum("ij,ij->i", weights, prim.points[:, depth][tri])
            rgb = _colors(prim, tri, weights, depth)
            if prim.alpha_mode != "OPAQUE":
                visible = rgb[:, 3] > 0
                pixels, z, rgb = pixels[visible], z[visible], rgb[visible]
            np.maximum.at(closest, pixels, z)
            np.minimum.at(farthest, pixels, z)
            near, far = z == closest[pixels], z == farthest[pixels]
            front[pixels[near]] = rgb[near]
            back[pixels[far]] = rgb[far]
    return front.reshape(_SIZE, _SIZE, 4), back.reshape(_SIZE, _SIZE, 4)


def render_draft_views(glb_path: Path, output_dir: Path) -> dict[str, str]:
    """Render the default static scene at a common pixel scale in all six views."""
    primitives = list(_primitives(Path(glb_path)))
    if not primitives:
        raise ValueError("GLB contains no triangle meshes in the default scene")
    lo = np.min([p.points.min(axis=0) for p in primitives], axis=0)
    hi = np.max([p.points.max(axis=0) for p in primitives], axis=0)
    span = float((hi-lo).max())
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Invalid GLB dimensions")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    for near, far, u, su, v, sv, depth, flip in _PAIRS:
        a, b = _render_pair(primitives, (hi+lo)/2, _SIZE*.9/span, u, su, v, sv, depth)
        for name, image in ((near, a), (far, np.flip(b, axis=flip))):
            path = root/f"{name}.png"
            Image.fromarray(image).save(path, compress_level=3)
            result[name] = str(path)
    return {name: result[name] for name in ("front", "right", "top", "back", "left", "bottom")}
