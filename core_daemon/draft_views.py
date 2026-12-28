"""Pixel coverage, colour and texture sampling for the offline GLB renderers. No GPU or Blender required."""
from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .image_limits import open_texture
from .motion_edit import _get_buffer_bytes


_SIZE = 768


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
    with open_texture(raw) as im:
        if max_side is not None:
            im.thumbnail((max_side,max_side),Image.Resampling.BOX)
        return np.asarray(im.convert("RGBA"))


class Pictures:
    """The decoded pictures of one model, for measuring and previews.

    Past `MEMORY` all of them are halved, as often as it takes: the whole model is looked at in a few hundred pixels.
    """

    MEMORY = 256*1024**2

    def __init__(self, doc, max_side=None):
        self.doc, self.max_side = doc, max_side
        self.by_index = {}

    def add(self, index):
        if index in self.by_index:
            return
        self.by_index[index] = _texture(self.doc, index, max_side=self.max_side)
        while sum(p.nbytes for p in self.by_index.values()) > self.MEMORY:
            self.max_side = max(max(p.shape[:2]) for p in self.by_index.values())//2
            for key, picture in self.by_index.items():
                if max(picture.shape[:2]) > self.max_side:
                    small = Image.fromarray(picture)
                    small.thumbnail((self.max_side, self.max_side), Image.Resampling.BOX)
                    self.by_index[key] = np.asarray(small)

    def __getitem__(self, index):
        return self.by_index[index]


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


def _colors(prim, tri, weights):
    rgba = np.broadcast_to(prim.factor, (len(tri), 4)).copy()
    if prim.colors is not None:
        rgba[:, :prim.colors.shape[1]] *= np.einsum("ij,ijk->ik", weights, prim.colors[tri])
    if prim.image is not None:
        uv = np.einsum("ij,ijk->ik", weights, prim.uv[tri])
        samples = _sample(prim, uv)
        rgb = samples[:, :3]
        samples[:, :3] = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        rgba *= samples
    if prim.alpha_mode == "OPAQUE":
        rgba[:, 3] = 1
    elif prim.alpha_mode == "MASK":
        rgba[:, 3] = rgba[:, 3] >= prim.cutoff
    rgb = np.clip(rgba[:, :3], 0, 1)
    rgba[:, :3] = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
    return np.rint(np.clip(rgba, 0, 1)*255).astype(np.uint8)


def _pixels(screen, triangles, *, width=_SIZE, height=_SIZE):
    """Rasterize [0, width) x [0, height), yielding row-major indices, triangles and barycentric weights."""
    extent = np.array([width, height])
    for first in range(0, len(triangles), 65536):
        tri = triangles[first:first+65536]
        pts = screen[tri]
        a, b, c = pts.transpose(1, 0, 2)
        ab, ac = b-a, c-a
        det = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
        # Clip before converting large off-camera coordinates to integers. An
        # entirely outside triangle has a zero span, not a pixel on the border.
        lo = np.clip(np.ceil(pts.min(axis=1)), 0, extent).astype(np.int32)
        hi = np.clip(np.floor(pts.max(axis=1)), -1, extent - 1).astype(np.int32)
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
                yield (y[hit]*width+x[hit], tri[ids[hit]],
                       np.column_stack((1-u[hit]-v[hit], u[hit], v[hit])))
