"""Blender bridge: matter heavier than the air, thrown into a box by Blender's own fluid solver (FLIP).

Usage: blender --background --python blender_fluid.py -- <job_json> <out_npz>

The job is written by `thrown` of core_daemon/vfx/gas.py: metres and seconds, y up, the box from its corner at 0 on. Out, for
every picture: `value` [picture, z, y, x], 65535 for a full voxel of what has just left the source, `second` the same for the second
substance if the job has one, and `flow` [picture, z, y, x, 3], m/s along x, y and z in voxels twice as long.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

FULL = 8  # particles that the solver puts into a full cell, two along each side
GONE = 1 << 10  # flag of a particle that has left the box
SECOND = 2.5  # units of time of the solver in a second, whatever the frame rate
LEAST = 1.7  # cells: a ball with a smaller radius slips through between them
PIECES = 600  # balls that a source is made of at most
FLOOR = 1  # cells under the floor: the solver keeps the lowest one of the box empty


def _turned(vector):
    """Our x, y up, z towards the viewer as Blender has them, with z up."""
    return vector[0], -vector[2], vector[1]


def _smooth(places, seed):
    """Noise from 0 to 1 that changes over a length of 1, at each of the places."""
    rng = np.random.default_rng(seed)
    low = np.floor(places).astype(int)
    part = places - low
    part = part * part * (3 - 2 * part)
    first = low.min(0)
    values = rng.uniform(0, 1, low.max(0) - first + 2)
    out = np.zeros(len(places))
    for corner in range(8):
        side = np.array([corner >> k & 1 for k in range(3)])
        out += values[tuple((low - first + side).T)] * np.prod(np.where(side, part, 1 - part), 1)
    return out


def _pieces(job):
    """What leaves the source, as balls so close that they are one body: (place around its middle, radius, speed). Their speeds
    change smoothly from one to the next, so the body is drawn out between them. None when all of it is thrown alike."""
    source, share = job["source"], job["patches"]
    radius, inner = source["radius"], source["inner"]
    if not share and not job["outward"] and not inner:
        return None
    disc = source["type"] == "disc"
    high = source["thickness"] / 2 if disc else radius
    apart = max(2 * job["cell"], ((2 * radius) ** 2 * 2 * high / PIECES) ** (1 / 3))
    sides = [np.arange(-(n := int(side / apart)), n + 1) * apart for side in (radius, high, radius)]
    places = np.stack(np.meshgrid(*sides, indexing="ij"), -1).reshape(-1, 3)
    ways = places * (1, 0, 1) if disc else places
    away = np.linalg.norm(ways, axis=1)
    strength = _smooth(places / job["grain"], job["seed"])
    kept = (away <= radius) & (away >= inner) & (strength >= 0.4 * share)
    # Nothing is torn in the very middle: the speed away from it grows over the inner half.
    speeds = (np.array(job["velocity"]) + job["outward"] * ways / np.maximum(away, radius / 2)[:, None]) * (1 - 0.7 * share * (1 - strength))[:, None]
    return [(place, max(0.85 * apart, LEAST * job["cell"]), speed) for place, speed in zip(places[kept], speeds[kept])]


def _fluid(ob, kind):
    made = ob.modifiers.new("Fluid", "FLUID")
    made.fluid_type = kind
    return made.domain_settings if kind == "DOMAIN" else made.flow_settings


def _scene(job, cache, rate):
    scene, cell, source = bpy.context.scene, job["cell"], job["source"]
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    scene.render.fps = math.ceil(rate)
    scene.render.fps_base = scene.render.fps / rate
    scene.frame_start, scene.frame_end = 1, 100_000
    scene.gravity = (0, 0, job["lift"])

    x, y, z = (n * cell for n in job["grid"])
    under = FLOOR * cell
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x / 2, -z / 2, (y - under) / 2))
    box = bpy.context.object
    box.scale = x, z, y + under
    bpy.ops.object.transform_apply(location=False, scale=True)
    domain = _fluid(box, "DOMAIN")
    domain.domain_type = "LIQUID"
    domain.resolution_max = max(job["grid"][0], job["grid"][1] + FLOOR, job["grid"][2])
    domain.cache_directory = str(cache)
    domain.cache_type, domain.cache_data_format = "REPLAY", "UNI"
    domain.cache_frame_start, domain.cache_frame_end = 1, 100_000
    domain.use_mesh = False
    domain.particle_number = 2
    # The solver tops up cells that are short of particles with ones at rest, which slows down whatever flies, and by itself takes
    # those out that lie deep inside, where the pictures would show a hole.
    domain.particle_min, domain.particle_radius, domain.particle_band_width = 0, 0.7, 1000
    domain.flip_ratio = 1 - job["cohesion"]
    for side in ("front", "back", "left", "right", "top"):
        setattr(domain, f"use_collision_border_{side}", False)
    domain.use_collision_border_bottom = True

    pieces = _pieces(job)
    if pieces is None:
        if source["type"] == "disc":
            bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=source["radius"], depth=max(source["thickness"], 2 * LEAST * cell))
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=max(source["radius"], LEAST * cell))
        bodies = [(bpy.context.object, (0, 0, 0), job["velocity"])]
    else:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
        ball, bodies = bpy.context.object, []
        for place, size, speed in pieces:
            one = bpy.data.objects.new("Piece", ball.data)
            one.scale = size, size, size
            scene.collection.objects.link(one)
            bodies.append((one, place, speed))
        bpy.data.objects.remove(ball)
    last = max(1, round(job["open"] * rate))
    for body, place, speed in bodies:
        body.location = _turned((x / 2 + place[0], job["height"] + place[1], z / 2 + place[2]))
        flow = _fluid(body, "FLOW")
        flow.flow_type, flow.flow_behavior = "LIQUID", "INFLOW"  # of many bodies as GEOMETRY nothing arrives
        flow.use_initial_velocity = True
        speed = np.array(_turned([float(one) for one in speed]))
        flow.velocity_coord = speed
        if job["open"] >= 0:
            for on, frame in ((True, 2), (False, 2 + last)):  # nothing leaves it before the second one, see main
                flow.use_inflow = on
                flow.keyframe_insert("use_inflow", frame=frame)
                # Ever more slowly until it closes: what comes last stays behind and the rest is drawn out from it.
                flow.velocity_coord = speed * on
                flow.keyframe_insert("velocity_coord", frame=frame)


def _read(path, dims):
    """The particles of one file of the solver: a line of numbers for each."""
    raw = gzip.open(path).read()
    kind, count, *cells, _, wide = struct.unpack("<4s6i", raw[:28])
    if kind not in (b"PB02", b"PD01") or len(raw) < 28 + count * wide:
        raise ValueError(f"{path.name} is no list of particles")
    if cells != dims:
        raise ValueError(f"The solver has {cells} cells, not {dims}")
    return np.frombuffer(raw, "<f4", count * wide // 4, len(raw) - count * wide).reshape(count, wide // 4)


def _particles(folder, frame, job):
    """Places in cells and speeds in cells per second of all that is in the box, along our x, y and z."""
    x, y, z = job["grid"]
    parts, speeds = (_read(folder / f"{name}_{frame:04}.uni", [x, z, y + FLOOR]) for name in ("pp", "pVel"))
    there = np.frombuffer(parts.tobytes(), "<i4").reshape(-1, 4)[:, 3] & GONE == 0
    parts, speeds = parts[there].astype(float), speeds[there].astype(float) * SECOND
    # Along Blender's y the box runs the other way.
    return np.stack([parts[:, 0], parts[:, 2] - FLOOR, z - parts[:, 1]], 1), np.stack([speeds[:, 0], speeds[:, 2], -speeds[:, 1]], 1)


def _around(places, grid):
    """The eight voxels around each place: which places have one there, its number, and its share."""
    low = np.floor(places - 0.5).astype(int)
    part = places - 0.5 - low
    for corner in range(8):
        side = np.array([corner >> k & 1 for k in range(3)])
        at = low + side
        inside = ((at >= 0) & (at < grid)).all(1)
        x, y, z = at[inside].T
        yield inside, (z * grid[1] + y) * grid[0] + x, np.prod(np.where(side, part, 1 - part), 1)[inside]


def _spread(places, grid, *amounts):
    """Particles shared out to the voxels around them [z, y, x], and with them each of the `amounts` they carry."""
    out = np.zeros((1 + len(amounts), math.prod(grid)))
    for inside, at, share in _around(places, grid):
        out[0] += np.bincount(at, share, len(out[0]))
        for held, amount in zip(out[1:], amounts):
            held += np.bincount(at, share * amount[inside], len(held))
    return out.reshape(-1, *grid[::-1])


def _aged(places, speeds, before, grid, step):
    """Seconds since each particle left the source: as old as what was where it came from, and new where nothing was."""
    count, sums = np.zeros(len(places)), np.zeros(len(places))
    for inside, at, share in _around(places - speeds * step, grid):
        count[inside] += share * before[0].reshape(-1)[at]
        sums[inside] += share * before[1].reshape(-1)[at]
    return np.where(count > 0.01, sums / np.maximum(count, 0.01) + step, 0)


def _at_source(places, job):
    around = places * job["cell"] - (job["grid"][0] * job["cell"] / 2, job["height"], job["grid"][2] * job["cell"] / 2)
    source = job["source"]
    if source["type"] == "disc":
        return (np.hypot(around[:, 0], around[:, 2]) <= source["radius"]) & (abs(around[:, 1]) <= max(source["thickness"] / 2, job["cell"]))
    return np.linalg.norm(around, axis=1) <= source["radius"]


def _softer(field):
    for axis in range(3):
        wide = np.concatenate([np.take(field, [0], axis), field, np.take(field, [-1], axis)], axis)
        before, here, after = (np.take(wide, range(first, first + field.shape[axis]), axis) for first in range(3))
        field = (before + 2 * here + after) / 4
    return field


def _picture(places, speeds, ages, job):
    """How full every voxel is, times how much what is there is still worth, and how fast it moves."""
    worth = [np.interp(ages / one["life"], np.linspace(0, 1, len(one["course"])), one["course"], right=0) for one in job["substances"]]
    held, *shares = map(_softer, _spread(places, job["grid"], *worth))
    # Loosely packed after a flight, a full voxel holds a fifth less than when it left the source.
    full = np.clip(held / FULL * 1.25, 0, 1) / np.maximum(held, 1e-6)
    half = [n // 2 for n in job["grid"]]
    held, *way = _spread(places / 2, half, *(speeds * job["cell"]).T)
    flow = np.stack(way, -1) / np.maximum(held, 1e-6)[..., None] * (held > 0.05)[..., None]
    return [(np.clip(share * full, 0, 1) * 65535).astype("u2") for share in shares], flow.astype("f4")


def main():
    job_path, out = map(Path, sys.argv[sys.argv.index("--") + 1:][:2])
    job = json.loads(job_path.read_text("utf8"))
    grid, cache = job["grid"], out.parent / "solver"
    # Frames of the solver for each picture, short enough for the source to close when it should. It divides them further by itself.
    steps = max(1, round((60 if job["open"] >= 0 else 30) / job["fps"]))
    step = 1 / job["fps"] / steps
    _scene(job, cache, 1 / step)
    scene = bpy.context.scene
    # The first two are the empty box and the filled source; nothing has moved before the third.
    for frame in (1, 2):
        scene.frame_set(frame)
    values, flows, before = [], [], np.zeros((2, math.prod(grid)))
    for frame in range(3, 3 + (job["first"] + job["pictures"]) * steps):
        scene.frame_set(frame)
        places, speeds = _particles(cache / "data", frame, job)
        ages = _aged(places, speeds, before, grid, step)
        if job["open"] < 0 or (frame - 2) * step <= job["open"]:
            ages[_at_source(places, job)] = 0
        before = _spread(places, grid, ages)
        done, rest = divmod(frame - 2, steps)
        if rest == 0 and done > job["first"]:
            value, flow = _picture(places, speeds, ages, job)
            values.append(value)
            flows.append(flow)
        for old in (cache / "data").glob(f"*_{frame - 2:04}.uni"):  # the solver goes on from the last one
            old.unlink()
    names = ("value", "second")
    np.savez(out, flow=np.stack(flows), **{name: np.stack(pictures) for name, pictures in zip(names, zip(*values))})


main()
