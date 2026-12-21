"""World-space finish layers shared by authoring, exchange, LOD and runtime.

The tiling surface contains the micro detail. These fields are computed on
actual geometry in the complete assembly. They depend on contact, exposed
edges, object thickness and scale, independent of the viewing camera.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import surface_program

PROFILE = "surface-v4"
# Old files can still be inspected without reconstructing their materials.
SUPPORTED = frozenset(("surface-v1", "surface-v2", "surface-v3", PROFILE))


def volume(parameters):
    return "volume" in surface_program.validate(parameters[3])


def prepare(design):
    """Validate the authored surface contract without deriving colours from a reference."""
    from .solid_surfaces import validate_palette

    return {**design, "palette": validate_palette(design["palette"]), "surfaceProfile": PROFILE}


def optics(parameters):
    return surface_program.optics(surface_program.validate(parameters[3]))


def optical_layers(doc):
    # Area coverage and optical transmission are independent inputs.
    used = set(doc.gltf.get("extensionsUsed", []))
    for mat in doc.gltf["materials"]:
        props = optics(mat["extras"]["studioTile"]["parameters"])
        if props:
            mat.setdefault("extensions", {}).update(props)
            used.update(props)
    if used:
        doc.gltf["extensionsUsed"] = sorted(used)


def _rigid_group(name, joints):
    # Cross-object contact survives animation only in the same rigid frame.
    seen = set()
    while name in joints:
        if name in seen:
            raise ValueError("cyclic surface attachment")
        seen.add(name)
        joint = joints[name]
        if joint.get("type") not in ("fixed", "rigid"):
            return name
        name = joint.get("parent")
    return None


def _body_ranges(points, triangles):
    """Weld UV and material splits for measurement only, without changing topology."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    # The same position at a split has exactly the same world coordinates.
    # Do not weld across a narrow air gap, even on a very large assembly.
    packed = np.ascontiguousarray(points + 0.0)
    ids = np.unique(packed.view(np.dtype((np.void, packed.strides[0]))).ravel(), return_inverse=True)[1]
    a, b, c = ids[triangles].T
    graph = csr_matrix(
        (np.ones(2 * len(a), bool), (np.r_[a, b], np.r_[b, c])),
        shape=(ids.max() + 1,) * 2,
    )
    count, labels = connected_components(graph, directed=False)
    owners = labels[ids]
    bounds = np.empty((count, 2, 3), points.dtype)
    bounds[:, 0] = np.inf
    bounds[:, 1] = -np.inf
    np.minimum.at(bounds[:, 0], owners, points)
    np.maximum.at(bounds[:, 1], owners, points)
    return owners, bounds


def _gather(doc, joints, *, local_bodies=False):
    from .delivery_audit import _geometry, _instances
    from .motion_edit import _read_accessor
    from .solid_surfaces import _unit

    coords = []
    normals = []
    samples = []
    groups = {}
    slots = []
    owners = []
    slices = []
    ranges = []
    count = 0
    for _, node, world, _ in _instances(doc.gltf):
        group = groups.setdefault(_rigid_group(node["name"], joints), [[], []])
        mesh = doc.gltf["meshes"][node["mesh"]]
        split = local_bodies and any(
            volume(doc.gltf["materials"][prim["material"]]["extras"]["studioTile"]["parameters"])
            for prim in mesh["primitives"]
        )
        topology = []
        first = count
        for prim in mesh["primitives"]:
            pts, faces = _geometry(doc, prim, world)
            attrs = prim["attributes"]
            if "NORMAL" not in attrs:
                raise ValueError("layered surfaces require design normals")
            normal = _unit(_read_accessor(doc, attrs["NORMAL"]) @ np.linalg.inv(world[:3, :3]))
            n = len(pts)
            if count + n > 4_000_000:
                raise ValueError("too many shading corners")
            pts = np.asarray(pts, np.float32)
            tris = pts[faces]
            # Each corner belongs to one face. Trace just inside its triangle to
            # avoid sampling across a seam. Handle both halves of a quad.
            idx = np.zeros(n, np.int32)
            idx[faces.ravel()] = np.repeat(np.arange(len(faces)), 3)
            samples.append(pts * 0.93 + tris.mean(1)[idx] * 0.07)
            coords.append(pts)
            normals.append(normal.astype(np.float32))
            group[0].append(tris)
            group[1].append((count, count + n))
            slots.append(np.full(n, prim["material"], np.int32))
            if split:
                topology.append(faces.astype(np.int32) + (count - first))
            slices.append((attrs, slice(count, count + n)))
            count += n
        data = np.vstack(coords[-len(mesh["primitives"]) :])
        if split:
            # Arrays share a draw call and sometimes span a whole building.
            # Their lengths are local. Cross-body AO still uses the rigid group.
            body, bounds = _body_ranges(data, np.vstack(topology))
            start = 0
            for part in slots[-len(mesh["primitives"]) :]:
                if not volume(doc.gltf["materials"][part[0]]["extras"]["studioTile"]["parameters"]):
                    body[start : start + len(part)] = len(bounds)
                start += len(part)
            owners.append(body + len(ranges))
            ranges.extend(bounds)
            ranges.append([data.min(0), data.max(0)])
        else:
            owners.append(np.full(len(data), len(ranges), np.int32))
            ranges.append([data.min(0), data.max(0)])
    return (
        np.vstack(coords),
        np.vstack(samples),
        np.vstack(normals),
        np.concatenate(slots),
        np.concatenate(owners),
        np.array(ranges, np.float32),
        groups,
        slices,
    )


def _sample_layers(doc, check, samples, joints):
    from . import bake_backend
    from .solid_bake import _contact, _Scene
    from .solid_surfaces import _unit

    pos, p, n, ids, owners, ranges, groups, parts = _gather(doc, joints, local_bodies=True)
    scale = float(np.ptp(pos, axis=0).max())
    size = ranges[:, 1] - ranges[:, 0]
    beta = np.maximum(size.min(1), size.max(1) * 0.055)[owners].clip(scale * 0.0015)
    contact = np.zeros(len(pos), np.float32)
    thickness = np.zeros(len(pos), np.float32)
    exposed = np.zeros_like(contact)
    minimum = pos.min(0)
    if scale <= 1e-12 or not np.isfinite(scale):
        raise ValueError("invalid surface dimensions")
    accelerated = 0
    while groups:
        check()
        _, (tri, spans) = groups.popitem()
        triangles = np.vstack(tri)
        del tri
        indices = np.concatenate([np.arange(a, b, dtype=np.int32) for a, b in spans])
        fields = bake_backend.layer_fields(triangles, p, n, indices, scale, samples, check)
        check()
        if fields is not None:
            accelerated += len(indices)
            contact[indices] = fields[:, 0]
            distance = fields[:, 1]
            thickness[indices] = np.where(
                distance < np.float32(scale), np.clip(distance / beta[indices], 0, 1), 0.5
            )
            del fields, distance
        else:
            scene = _Scene(triangles)
            for start in range(0, len(indices), 85000):
                check()
                k = indices[start : start + 85000]
                contact[k] = 1.0 - _contact(scene, p[k], n[k], scale * 0.042, samples)
                d = scene.distances(p[k] - n[k] * (scale * 0.000025), -n[k], scale)
                thickness[k] = np.where(d < scale, np.clip(d / beta[k], 0, 1), 0.5)
            del scene
        del triangles
        # Compare both sides of split edges only within one rigid frame.
        grid = np.round((pos[indices] - minimum) * (800000 / scale)).astype(np.int64)
        key = grid @ np.array([1, 1 << 20, 1 << 40], np.int64)
        _, inv = np.unique(key, return_inverse=True)
        directions = n[indices]
        smooth = _unit(np.stack([np.bincount(inv, weights=axis) for axis in directions.T], axis=1))[inv]
        exposed[indices] = np.clip((1.0 - (smooth * directions).sum(1)) * 3.0, 0.0, 1.0) * (1 - contact[indices])
    # Apply only requested darkening. Volumetric attenuation is evaluated once
    # by the renderer using the physical distances in KHR_materials_volume.
    layers = np.ones_like(n)
    for mi, mat in enumerate(doc.gltf["materials"]):
        params = mat["extras"]["studioTile"]["parameters"]
        surface = surface_program.validate(params[3])
        baked_weathering = bool((mat.get("extras") or {}).get("studioBake", {}).get("weathering"))
        for key, mask in (("edge", exposed), ("contact", contact)):
            if baked_weathering and key == "edge":
                continue
            if key in surface and surface[key][0]:
                sel = ids == mi
                layers[sel] *= np.clip(1 - surface[key][0] * params[6] * mask[sel, None], 0, 1)
    optical_layers(doc)
    return layers, parts, contact, thickness, accelerated


def layer(doc, check=lambda: None, *, samples=10, joints=None, profile=PROFILE):
    """Multiply material tint once on a fresh assembly. Leave its geometry, UVs and pivots unchanged."""
    check()
    if doc.gltf["asset"].get("extras", {}).get("studioLayers"):
        raise ValueError("surface layers already applied")
    from .motion_edit import _append_float32_accessor, _read_accessor

    if type(samples) is not int or not 1 <= samples <= 64:
        raise ValueError("invalid ambient occlusion sampling density")
    if profile != PROFILE:
        raise ValueError("rebuilding requires explicit surface parameters for every material")
    tint, parts, contact, thickness, accelerated = _sample_layers(
        doc, check, samples, joints or {}
    )
    for attrs, span in parts:
        colors = tint[span]
        if "COLOR_0" in attrs:
            prev = _read_accessor(doc, attrs["COLOR_0"])
            if prev.shape[1] != 3:
                raise ValueError("unexpected prototype tint")
            colors = colors * prev
        attrs["COLOR_0"] = _append_float32_accessor(doc, colors, "VEC3")
    stats = {
        "version": profile,
        "vertices": len(tint),
        "occlusion": round(float(contact.mean()), 5),
        "thickness": round(float(thickness.mean()), 5),
        "samples": samples,
    }
    # UE Interchange reads each asset.extras value as a string. Keep the
    # structured information round-trippable even through that reader.
    doc.gltf["asset"].setdefault("extras", {})["studioLayers"] = json.dumps(
        stats, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return {**stats, "cudaCorners": accelerated}


def write(source: Path, destination: Path, check, *, joints=None, authoring=False, profile=PROFILE,
          volume_pages=None, distant=False):
    from .motion_edit import _dump_glb, _load_glb
    from .store import MAX_AUTHORING_BYTES, MAX_GLB_BYTES

    check()
    doc = _load_glb(source)
    stats = layer(doc, check, joints=joints, profile=profile)
    if distant:
        from . import volume_maps

        if authoring or volume_pages:
            raise ValueError("unexpected distant surface mode")
        volume_maps.distant(doc, check)
    elif volume_pages:
        from . import volume_maps

        volume_maps.bind(doc, volume_pages, check)
    data = _dump_glb(doc)
    if len(data) > (MAX_AUTHORING_BYTES if authoring else MAX_GLB_BYTES):
        raise ValueError("layered assembly exceeds the GLB viewer limit")
    check()
    destination.write_bytes(data)
    return stats
