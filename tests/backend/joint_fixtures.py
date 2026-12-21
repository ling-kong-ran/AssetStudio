"""Small multi-part GLBs built from manifold solids, one flat named node per part, pivots in glTF world."""

import json
import struct

import manifold3d as md
import numpy as np

from core_daemon.multiview_glb import _GLB

_PALETTE = [(196, 140, 72), (92, 132, 186), (120, 170, 96), (200, 190, 80), (150, 110, 170), (90, 170, 170)]


def write_glb(path, parts):
    """parts maps a node name to (manifold solid or (points, triangles) in world metres, pivot)."""
    w = _GLB()
    nodes, meshes = [], []
    for i, (name, (shape, pivot)) in enumerate(parts.items()):
        if hasattr(shape, "to_mesh64"):
            mesh = shape.to_mesh64()
            shape = mesh.vert_properties[:, :3], mesh.tri_verts
        points = np.asarray(shape[0], float) - np.asarray(pivot, float)
        prim = {"attributes": {"POSITION": w.array(points, "VEC3", True)},
                "material": w.material(name, color=_PALETTE[i % len(_PALETTE)], metallic=0.0, roughness=.6),
                "indices": w.array(np.asarray(shape[1]).ravel(), "SCALAR")}
        meshes.append({"name": name, "primitives": [prim]})
        nodes.append({"name": name, "mesh": i, "translation": [float(v) for v in pivot]})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
           "nodes": nodes, "meshes": meshes, "materials": w.materials,
           "buffers": [{"byteLength": len(w.data)}], "bufferViews": w.views, "accessors": w.accessors}
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    data = bytes(w.data) + b"\0" * (-len(w.data) % 4)
    total = 12 + 8 + len(raw) + 8 + len(data)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(raw), b"JSON") + raw
                     + struct.pack("<I4s", len(data), b"BIN\0") + data)
    return path


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return md.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def chest(path, *, extra=False):
    """A 0.6 x 0.3 x 0.4 m chest, front at +Z. The lid hinges on its rear top edge at (0, 0.3, -0.2):
    it opens by turning about -X, so a positive range about +X drives it into the body."""
    parts = {
        "Body": (box((-.3, 0, -.2), (.3, .3, .2)), (0, 0, 0)),
        "Lid": (box((-.3, .3, -.2), (.3, .36, .2)), (0, .3, -.2)),
    }
    if extra:
        parts.update({
            "Latch": (box((-.04, .28, .2), (.04, .35, .23)), (0, .33, .2)),
            "Handle": (box((-.36, .12, -.05), (-.3, .18, .05)), (-.3, .15, 0)),
            "Wheel": (md.Manifold.cylinder(.02, .06, .06, 32, True).rotate((0, 90, 0)).translate((.33, -.0, .1)),
                      (.33, 0, .1)),
            "Drawer": (box((-.25, .03, -.18), (.25, .12, .2)), (0, .075, .2)),
        })
    return write_glb(path, parts)
