"""Turn a design into tables that a player only has to replay.

The result is one JSON header, one block of 32 bit floats (and indices) and PNG pictures. The workshop, Godot and
Unity all replay exactly this, so a design cannot look different because a formula was ported differently.

Rows are 12 floats: position, age 0..1 (below 0 is not drawn), turn (x, y, z, w), scale, lifetime in seconds.
Everything a player reads per frame sits in one block of four-float texels, so it needs a single data texture.
"""

from __future__ import annotations

import functools
import hashlib
import json
import struct
from dataclasses import dataclass, field

import numpy as np

from ..i18n import current_locale, tr
from . import curves, gas as simulation, geometry, images, particles
from .schema import FPS, SpecError, body_of, length_of, longest, phase_of, start_of, validate

LUT = 64  # moments of a life for which every player reads the curves of a look; it draws straight lines between them
NOISE_CHANNEL = {"clouds": 0, "cells": 1, "streaks": 2, "veins": 3}


@dataclass
class Compiled:
    header: dict
    data: bytes
    images: dict = field(default_factory=dict)
    contacts: list = field(default_factory=list)  # measured facts for review, players need only the baked tables

    def pack(self) -> bytes:
        """AVX2 container: magic, header length, header, then the blocks the header points at."""
        head = dict(self.header)
        blocks, at = [self.data], len(self.data)
        head["pictures"] = {}
        for name, png in self.images.items():
            head["pictures"][name] = [at, len(png)]
            blocks.append(png)
            at += len(png)
        raw = json.dumps(head, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        raw += b" " * (-len(raw) % 4)
        return b"AVX2" + struct.pack("<I", len(raw)) + raw + b"".join(blocks)


def packed_header(data: bytes) -> dict:
    """The header of a container that `Compiled.pack` made."""
    return json.loads(data[8:8 + struct.unpack_from("<I", data, 4)[0]])


class _Blob:
    def __init__(self):
        self.parts, self.size, self.seen = [], 0, {}

    def add(self, array):
        """Offset in 4 byte units, always at the start of a texel of four."""
        a = np.ascontiguousarray(array)
        raw = a.astype("<u4" if a.dtype.kind in "iu" else "<f4").tobytes()
        key = hashlib.sha256(raw).digest()
        if key not in self.seen:
            self.seen[key] = self.size // 4
            raw += b"\0" * (-len(raw) % 16)
            self.parts.append(raw)
            self.size += len(raw)
        return self.seen[key]


def upright(way):
    """Axes across, up and along a direction, as the players build them between two places."""
    side = np.cross([0.0, 1, 0], way)
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-3 else np.array([1.0, 0, 0])
    return np.stack([side, np.cross(way, side), way])


class _Build:
    """Compiles the layers of one phase at a time; shapes, pictures and tables are shared between phases."""

    def __init__(self, graph, recolor, load, clear):
        self.graph, self.design = graph, graph["design"]
        self.recolor, self.load, self.clear = recolor, load, clear
        self.blob, self.images = _Blob(), {}
        self.geometries, self.gases, self.notes = [], [], []
        self.contacts = []
        self.by_id = {layer["id"]: layer for layer in graph["layers"]}
        self.sims, self.paths, self.shapes = {}, {}, {}
        self.memory = 1 / FPS  # seconds for which a player has to remember where the effect was
        self.points = {}  # outside places that layers are held by: their preview, and how long a player remembers them
        self.given = {}  # models of the game that layers lie on or leave: what stands in for them in the preview
        self.wide = self.high = self.low = 0.0  # metres most of it covers around, above and below its origin

    # ---------------------------------------------------------------------------------------------- outside places
    def begins(self, ident):
        """First preview frame of a phase."""
        before = self.design["phases"][:self.design["phases"].index(phase_of(self.design, ident))]
        return sum(p["frames"] * p["repeats"] for p in before)

    def moves(self, outside):
        """Where something outside the effect is in the preview, and how it is turned, at every frame."""
        phase = phase_of(self.design, outside["phase"])
        lasts = phase["frames"] * phase["repeats"]
        at = np.arange(length_of(self.design) + 1) - self.begins(phase["id"])
        local = np.where((at >= 0) & (at < lasts), at % phase["frames"], np.where(at < 0, 0, phase["frames"]))
        t = (local - outside["start"]) / outside["length"]
        p, q = curves.track(outside["position"], t, 3), np.tile([0.0, 0, 0, 1], (len(t), 1))
        if outside.get("turn"):
            q = curves.quat_euler(curves.track(outside["turn"]["rotation"], t, 3))
            p = p + curves.rotate(q, np.tile(np.asarray(outside["turn"]["arm"], float), (len(t), 1)))
        return p, q

    def point(self, name, seconds):
        """Number of an outside place in the header. `seconds` is how far back the layer looks for it."""
        if name not in self.points:
            p, _ = self.moves(self.design["points"][name])
            way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            self.points[name] = dict(number=len(self.points), way=np.concatenate([p, way[:, None]], 1), memory=1 / FPS)
        held = self.points[name]
        held["memory"] = max(held["memory"], seconds)
        return held["number"]

    def body(self, name):
        """What stands in for a model of the game: its number in the header, its shape, and where it stands at every frame of the preview."""
        if name not in self.given:
            body = self.design["bodies"][name]
            places, turns = self.moves(body)
            for i in range(1, len(turns)):  # the short way round from one frame to the next
                turns[i] *= -1 if turns[i] @ turns[i - 1] < 0 else 1
            shape = self.shape(body["shape"], f"design.bodies.{name}.shape")
            self.given[name] = dict(number=len(self.given), shape=shape, geometry=geometry.build(body["shape"], self.design["seed"], self.load), places=places, turns=turns)
        return self.given[name]

    def standing(self, body, frames):
        """Place and turn of such a stand-in at frames of the phase, also between two of them."""
        at = np.clip(self.begins(self.phase["id"]) + frames, 0, len(body["places"]) - 1)
        lo = np.floor(at).astype(int)
        hi, w = np.minimum(lo + 1, len(body["places"]) - 1), (at - lo)[:, None]
        q = body["turns"][lo] * (1 - w) + body["turns"][hi] * w
        return body["places"][lo] * (1 - w) + body["places"][hi] * w, q / np.linalg.norm(q, axis=1, keepdims=True)

    def held(self, layer, first, last, seconds=0.0):
        """Numbers of the places that hold a layer, -1 for none. They count as part of the effect while the layer is there."""
        names = layer.get("heldBy") or ()
        numbers = [self.point(name, seconds) for name in names]
        begin = self.begins(self.phase["id"])
        turns = self.phase["repeats"] if self.phase["loop"] else 1
        for name in names:
            way = self.points[name]["way"]  # it stays at its last place once it has arrived
            end = min(begin + (turns - 1) * self.phase["frames"] + last, len(way) - 1)
            self.cover(way[min(begin + first, end):end + 1, :3], 0, 100)
        return [*numbers, -1, -1][:2]

    # ---------------------------------------------------------------------------------------------- timelines
    def path_of(self, layer):
        """World position of a layer at every whole frame, including the layers it follows."""
        ident = layer["id"]
        if ident not in self.paths:
            past = 2 * longest()  # a layer may begin in the last frame, and what it releases then may live as long again
            t = (np.arange(self.phase["frames"] + past) - start_of(layer, self.design)) / layer["length"]
            p = curves.track(layer["position"], t, 3)
            if layer.get("follow"):
                p = p + self.path_of(self.by_id[layer["follow"]])
            self.paths[ident] = p
        return self.paths[ident]

    def at(self, layer, frames):
        path = self.path_of(layer)
        f = np.clip(frames, 0, len(path) - 1)
        lo = np.floor(f).astype(int)
        hi = np.minimum(lo + 1, len(path) - 1)
        w = (f - lo)[:, None]
        return path[lo] * (1 - w) + path[hi] * w

    def follower(self, layer, sim):
        """Where the layer has carried these particles in frames of the phase, a function of the frames and the particles. Of a later copy it is
        where the layer was that much earlier."""
        path, end = self.path_of(layer), self.phase["frames"]

        def carried(frames, who):
            frames = frames - sim["late"][who]
            if not self.phase["loop"]:
                return self.at(layer, frames)
            frames = np.mod(frames, end)
            lo = np.minimum(np.floor(frames).astype(int), end - 1)
            return path[lo] + (path[(lo + 1) % end] - path[lo]) * (frames - lo)[:, None]

        return carried

    def turns(self, layer, t):
        if layer.get("rotation") is None:
            return np.tile([0.0, 0, 0, 1], (len(t), 1))
        return curves.quat_euler(curves.track(layer["rotation"], t, 3))

    def scales(self, layer, t):
        return curves.track(layer["scale"], t, 1)[:, 0] if layer.get("scale") is not None else np.ones(len(t))

    def stretched(self, layer, t):
        """The factor of a whole body along x, y and z. A surface has no height."""
        out = np.tile(self.scales(layer, t)[:, None], (1, 3))
        if layer.get("stretch") is not None:
            along = [0, 2] if layer["kind"] == "surface" else [0, 1, 2]
            out[:, along] *= curves.track(layer["stretch"], t, len(along))
        return out

    def room(self, layer, field, *shape):
        """Raises when a table of this shape is more than an effect may have, before it is made."""
        particles.fits(f"layers.{layer['id']}.{field}", shape, self.blob.size)

    def copies(self, layer):
        """Offset, turn, size and delay of each copy."""
        r = layer.get("repeat")
        if not r:
            return np.zeros((1, 3)), np.array([[0.0, 0, 0, 1]]), np.ones(1), np.zeros(1, int)
        n, gen = r["count"], curves.rng(self.design["seed"], layer["id"], "repeat")
        self.room(layer, "repeat.count", n, 12)
        if r["layout"] == "ring":
            a = 2 * np.pi * np.arange(n) / n
            p = np.stack([np.sin(a), np.zeros(n), np.cos(a)], 1) * r["extent"]
        elif r["layout"] == "line":
            p = np.stack([np.linspace(-0.5, 0.5, n) * r["extent"], np.zeros(n), np.zeros(n)], 1)
            a = np.zeros(n)
        else:
            a = 2.399963 * np.arange(n) + gen.uniform(0, 1, n) * r["vary"]
            p = np.stack([np.sin(a), np.zeros(n), np.cos(a)], 1) * (r["extent"] * np.sqrt((np.arange(n) + 0.5) / n))[:, None]
        yaw = np.degrees(a) if r["outward"] else np.zeros(n)
        yaw = yaw + r["vary"] * gen.uniform(-180, 180, n) * (0 if r["outward"] else 1)
        q = curves.quat_euler(np.stack([np.zeros(n), yaw, np.zeros(n)], 1))
        size = 1 + r["vary"] * gen.uniform(-0.45, 0.45, n)
        if layer.get("heldBy"):
            # Copies stand around the line between the two places, which runs along z.
            p, q = p[:, [0, 2, 1]], curves.quat_euler(np.stack([np.zeros(n), np.zeros(n), -yaw], 1))
        return p, q, size, np.arange(n) * r["stagger"]

    def window(self, layer, delay=0):
        """Frames in which a layer or its last copy is alive."""
        begin = start_of(layer, self.design)
        if self.phase["loop"]:
            return 0, self.phase["frames"] - 1
        return begin, begin + layer["length"] + delay

    def pose(self, layer, age, offset, turn):
        """Place, turn and size of one copy at given ages in frames."""
        t = age / layer["length"]
        q = self.turns(layer, t)
        p = self.at(layer, start_of(layer, self.design) + np.clip(age, 0, layer["length"])) + curves.rotate(q, offset)
        return p, curves.quat_mul(q, np.tile(turn, (len(t), 1))), self.scales(layer, t)

    def bodies(self, layer):
        """Rows of a layer that is drawn as whole copies."""
        if layer.get("source"):
            rows, first = self.responses[layer["id"]]
            return rows.copy(), first
        offsets, turn, size, delay = self.copies(layer)
        first, last = self.window(layer, int(delay.max()))
        frames = np.arange(first, last + 1)
        begin, length, total = start_of(layer, self.design), layer["length"], self.phase["frames"]
        self.room(layer, "repeat" if len(offsets) > 1 else "length", len(frames), len(offsets), 28 if layer["kind"] == "volume" else 12)
        rows = np.zeros((len(frames), len(offsets), 12), "f4")
        for i in range(len(offsets)):
            age = frames - begin - delay[i]
            if self.phase["loop"]:
                age = age % total
            alive = (age >= 0) & (age <= length)
            p, q, _ = self.pose(layer, age, offsets[i], turn[i])
            rows[:, i, :3] = p
            rows[:, i, 3] = np.where(alive, np.clip(age / length, 0, 1), -1)
            rows[:, i, 4:8] = q
            rows[:, i, 8:11] = self.stretched(layer, age / length) * size[i]
            rows[:, i, 11] = length / FPS
        return rows, first

    # ---------------------------------------------------------------------------------------------- shared parts
    def shape(self, spec, place=""):
        """The number of a shape in the header. `place` is where the design describes it."""
        key = json.dumps(spec, sort_keys=True) if isinstance(spec, dict) else str(spec)
        if key not in self.shapes:
            if isinstance(spec, dict):
                particles.fits(place, (geometry.corners(spec), 9), self.blob.size)
            if spec == "quad":
                mesh = geometry.quad()
            elif isinstance(spec, tuple):
                mesh = geometry.sheet(spec[1])
            else:
                mesh = geometry.build(spec, self.design["seed"], self.load)
            p, n, uv, idx = mesh
            self.shapes[key] = len(self.geometries)
            self.geometries.append(dict(vertices=len(p), positions=self.blob.add(p), normals=self.blob.add(n),
                                        uvs=self.blob.add(uv), indices=self.blob.add(idx), count=len(idx)))
        return self.shapes[key]

    def pattern(self, look, along=None):
        """The name of the picture of a pattern. `along`: on which side of a ribbon the upper border of a drawn one lies (images.mask_png)."""
        png = images.mask_png(look["mask"], self.design["seed"], self.graph.get("textures") or {}, along=along)
        name = "mask_" + hashlib.sha256(png).hexdigest()[:10]
        self.images[name] = png
        return name

    def look(self, layer, seconds, along=None, ages=None):
        """How a layer looks over its life. `ages` are those of its rows, in place: players read a look at LUT moments, and by moving
        them every key of its curves is one, however short a flash is. A player also takes the time from them where a flipbook plays, for a
        path that is drawn anew and for particles: there the moments are the same everywhere and a key goes to the nearest."""
        look, sheet = layer["look"], layer["look"]["mask"]
        relief, erode, reveal = layer.get("relief"), look.get("erode"), look.get("reveal")
        even = np.linspace(0, 1, LUT)
        plays = sheet["type"] == "image" and sheet["cycles"] and sheet["grid"] != [1, 1]
        over = [look["glow"], look["opacity"], relief, erode, reveal, *([look["color"]] if look["colorBy"] == "life" else [])]
        t = even
        if ages is not None and not plays:
            t = curves.places(LUT, *over)
            ages[ages >= 0] = np.interp(ages[ages >= 0], t, even)
        lut, whole = np.zeros((2, LUT, 4), "f4"), []

        def put(row, channel, value, at, sample=curves.curve):
            lut[row, :, channel], told = curves.kept(value, at, sample)
            whole.append(told)

        colours, told = curves.kept(look["color"], t if look["colorBy"] == "life" else even, lambda keys, at: curves.gradient(keys, at, self.recolor))
        lut[0, :, :3] = colours
        whole.append(told)
        lut[1, :, 3] = 1
        for row, channel, value in ((0, 3, relief), (1, 0, look["glow"]), (1, 1, look["opacity"]), (1, 2, erode), (1, 3, reveal)):
            if value is not None:
                put(row, channel, value, t)
        self.crowded(layer, all(whole))
        sheet = sheet if sheet["type"] == "image" else dict(grid=[1, 1], cycles=0)
        noise = look.get("noise")
        out = dict(blend=look["blend"], colorBy=look["colorBy"], lut=self.blob.add(lut) // 4, mask=self.pattern(look, along),
                   # The checker asks for these where they show; elsewhere the shaders do not use them.
                   edge=look["edge"] if look.get("edge") is not None else 1, rim=look.get("rim") or 0,
                   roughness=look["roughness"] if look.get("roughness") is not None else 1,
                   metallic=look.get("metallic") or 0, clear=look.get("clear") or 0, bump=look.get("bump") or 0, noise=[0, 0, 0, 0], scale=[1, 1], flow=[0, 0], amount=0, warp=0,
                   sheet=[*sheet["grid"], sheet["cycles"]])
        if noise:
            self.images["noise"] = images.noise_png()
            flow = list(noise["flow"])
            if self.phase["loop"]:
                # Whole repeats per turn, so the pattern closes. A moving pattern never rounds to a standstill.
                asked = flow
                flow = [np.sign(v) * max(1, round(abs(v) * seconds)) / seconds if v else 0.0 for v in asked]
                if any(abs(a - b) > 0.5 * abs(a) for a, b in zip(asked, flow)):
                    self.notes.append(tr("{layer}：噪声流动 {asked} 在 {seconds} 秒的循环里接不上，改用 {used}", layer=layer["name"], asked=asked,
                                         seconds=f"{seconds:g}", used=[round(float(v), 3) for v in flow]))
            weights = [0, 0, 0, 0]
            weights[NOISE_CHANNEL[noise["type"]]] = 1
            out.update(noise=weights, scale=noise["scale"], flow=[float(v) for v in flow], amount=noise["amount"], warp=noise["warp"])
        return out

    def crowded(self, layer, told):
        if not told:
            self.notes.append(tr("{layer}：有的关键点挨得太近。播放器把它从头到尾分成 {steps} 段来读，比一段还短的变化会变长，或者看不到", layer=layer["name"], steps=LUT - 1))

    def cover(self, places, half, share=85):
        """Counts these places as part of the effect, without the few that lie farthest out."""
        if len(places):
            self.wide = max(self.wide, float(np.percentile(np.hypot(places[:, 0], places[:, 2]) + half, share)))
            self.high = max(self.high, float(np.percentile(places[:, 1] + half, share)))
            self.low = max(self.low, float(np.percentile(half - places[:, 1], share)))

    def draw(self, layer, kind, rows, first, **more):
        if kind in ("instances", "volume", "skin"):
            seen = rows[(rows[..., 3] >= 0) & (rows[..., 3] <= 1)]
            if body_of(layer) is None:
                self.cover(seen[:, :3], np.abs(seen[:, 8:11]).max(-1) / 2)
            active = np.any(rows[..., 3] >= 0, axis=1)
            edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
            more["intervals"] = [[first + int(a), first + int(b) - 1] for a, b in edges]
        self.draws.append(dict(layer=layer["id"], order=self.graph["layers"].index(layer), type=kind, first=first,
                               frames=len(rows), count=rows.shape[1], rows=self.blob.add(rows) // 4, length=layer["length"],
                               attached=layer["attached"] if layer["kind"] == "particles" else True,
                               body=layer["kind"] != "particles", **more))

    # ---------------------------------------------------------------------------------------------- layer kinds
    def particles(self, layer):
        sim = self.simulation(layer)
        if not len(sim["births"]):
            self.notes.append(tr("{layer}：来源图层没有产生事件，这一层不会出现", layer=layer["name"]))
            return
        design = self.design
        follow = self.follower(layer, sim) if layer["attached"] else None
        gen = curves.rng(design["seed"], layer["id"], "draw")
        rows, first = particles.table(layer, sim, self.phase, gen, follow, held=self.blob.size)
        if follow is None:
            self.memory = max(self.memory, float(sim["life"].max()) / FPS)
        look = self.look(layer, self.phase["frames"] / FPS)
        kind, more = layer["draw"]["type"], {}
        if name := body_of(layer):
            seen = rows[(rows[..., 3] >= 0) & (rows[..., 3] <= 1)].astype(float)
            who = seen[:, 13].astype(int)
            self.cover(sim["sown"].places[who] + sim["heading"][who] * seen[:, 12:13] + seen[:, :3], np.abs(seen[:, 8:11]).max(-1) / 2)
            more = dict(on=self.body(name)["number"], births=self.blob.add(particles.sowing(sim)) // 4, born=len(sim["births"]), offset=layer["area"]["offset"],
                        smear=layer["draw"]["smear"] if kind == "streak" else 0)
        self.draw(layer, "instances", rows, first, look=look,
                  geometry=self.shape(layer["draw"]["shape"], f"layers.{layer['id']}.draw.shape") if kind == "solid" else self.shape("quad"),
                  facing={"sprite": "camera", "streak": "axis", "solid": "none"}[kind], curved=kind == "solid", **more)
        if layer.get("trail"):
            lines, first = particles.trails(layer, sim, self.phase, gen, follow, held=self.blob.size)
            self.trail(layer, lines, first, {**look, "mask": self.pattern(layer["look"], 0)}, "camera", False)

    def trail(self, layer, lines, first, look, facing, body):
        """Lines drawn anew every frame. Each point knows how long ago the effect was at the place it belongs to."""
        ago = float(lines[..., 7].max())
        self.memory = max(self.memory, ago)
        held = self.held(layer, first, first + len(lines) - 1, ago)
        if held[0] < 0:
            seen = lines[(lines[..., 5] >= 0) & (lines[..., 5] <= 1)]
            self.cover(seen[:, :3], seen[:, 3] / 2)
        self.draws.append(dict(layer=layer["id"], order=self.graph["layers"].index(layer), type="strips", first=first,
                               frames=len(lines), count=1, rows=-1, length=layer["length"], attached=False, body=body,
                               lines=self.blob.add(lines) // 4, sets=len(lines), strips=lines.shape[1], points=lines.shape[2],
                               texels=lines.shape[3] // 4, hold=1, facing=facing, normal=[0, 1, 0],
                               held=held, chord=0, metres=0, tile=layer.get("tile") or 0, look=look))

    def simulation(self, layer):
        ident = layer["id"]
        if ident in self.sims:
            return self.sims[ident]
        design = self.design
        gen = curves.rng(design["seed"], ident, "motion")
        begin, events = start_of(layer, design), None
        if layer.get("source"):
            parent = self.by_id[layer["source"]["layer"]]
            events = self.events(parent, layer["source"]["on"])
        offsets, yaw, sizes, delay = self.copies(layer)
        self.room(layer, "count", layer["count"], len(offsets) if events is None else len(events["frame"]), 12)
        if events is None:
            births = np.concatenate([particles.births_of(layer, begin, gen, None)[0] for _ in offsets])
            copy, owner = np.repeat(np.arange(len(offsets)), layer["count"]), None
        else:
            births, owner = particles.births_of(layer, begin, gen, events)
            copy = np.zeros(len(births), int)
        # `births` count for the first copy until all that depends on the tracks of the layer is known, which every copy plays from its own start.
        t = (births - begin) / layer["length"]
        turn = self.turns(layer, t) if len(births) else np.zeros((0, 4))
        scale = self.scales(layer, t) if len(births) else np.zeros(0)
        origin = self.at(layer, births) if len(births) else np.zeros((0, 3))
        beside, late = None, delay[copy]
        if layer.get("repeat"):
            beside, turn, scale, births = curves.rotate(turn, offsets[copy]), curves.quat_mul(turn, yaw[copy]), scale * sizes[copy], births + late
        sim = None
        if len(births):
            at = None if owner is None else events["p"][owner] + curves.track(layer["position"], t, 3)
            sown = None
            if name := body_of(layer):
                body = self.body(name)
                sown = particles.Sown(body["geometry"], layer["area"]["offset"], len(births), gen)
                sown.move(*self.standing(body, births))
            sim = particles.simulate(layer, gen, births, origin, turn, scale, at, self.air(layer), sown, beside, self.blob.size)
            sim["late"] = late
            if layer.get("collide"):
                ids = np.flatnonzero(sim["landed"] >= 0)
                frame = births[ids] + sim["landed"][ids]
                position = sim["contact"][ids]
                if layer["attached"] and len(ids):
                    position += self.follower(layer, sim)(frame, ids)
                if self.phase["loop"]:
                    frame = frame % self.phase["frames"]
                self.contacts.extend(dict(layer=ident, particle=int(i), plane=layer["collide"].get("plane"),
                                          phase=layer["phase"], frame=float(f), position=p.tolist(),
                                          normal=sim["normal"].tolist(), relativeVelocity=sim["incoming"][i].tolist())
                                     for i, f, p in zip(ids, frame, position))
        else:
            sim = dict(births=births, life=np.zeros(0, int))
        self.sims[ident] = sim
        return sim

    def air(self, layer):
        """How fast the fluid that carries these particles moves at places and frames, a function of both. None: it stands still."""
        carrier = self.by_id.get(layer.get("carriedBy"))
        if not carrier or carrier.get("source") and carrier["id"] not in self.responses and not self.respond(carrier):
            return None
        rows, first = self.bodies(carrier)
        field = carrier["field"]
        name, entry = simulation.remember(carrier["size"], field)
        flow = simulation.flow(name)
        # How fast the recording runs where it is looked at: it may be slowed down, stopped or played backwards.
        life = np.maximum(rows[..., 3], 0)
        before, after = np.maximum(life - 0.25 / carrier["length"], 0), np.minimum(life + 0.25 / carrier["length"], 1)
        rate = (self.played(field, after) - self.played(field, before)) / (after - before) / (carrier["length"] / FPS) * field["seconds"]
        moment = self.moment(field, life, entry["frames"])

        def blows(places, frames):
            at = np.rint(frames).astype(int)
            at = (at % self.phase["frames"] if self.phase["loop"] else at) - first
            out = np.zeros_like(places)
            for i in range(rows.shape[1]):
                row = rows[np.clip(at, 0, len(rows) - 1), i].astype(float)
                size = row[:, 8:11] * carrier["size"]
                inside = curves.rotate(row[:, 4:8] * [-1, -1, -1, 1], places - row[:, :3]) / np.maximum(size, 1e-9) + 0.5
                there = np.flatnonzero((at >= 0) & (at < len(rows)) & (row[:, 3] >= 0) & np.all((inside >= 0) & (inside <= 1) & (size > 1e-6), axis=1))
                if len(there):
                    speed = simulation.speed_at(flow, moment[at[there], i], inside[there]) * row[there, 8:11] * rate[at[there], i, None]
                    out[there] += curves.rotate(row[there, 4:8], speed)
            return out

        return blows

    @staticmethod
    def played(field, life):
        """Which share of its recording a fluid has played. A steady one goes on past the end, any other stops there."""
        play = curves.curve(field["play"], life)
        return play if field["steady"] else np.minimum(play, 1)

    def moment(self, field, life, pictures):
        """The picture of the recording it shows. A loop holds its first one once more at the end, so its last moment runs into the first."""
        play = self.played(field, life)
        return (play % 1 if field["steady"] else play) * (pictures - 1)

    def events(self, parent, on):
        """Where and when these particles land or end, in frames of the phase. In a loop what happens after its end happens in the next turn."""
        sim = self.simulation(parent)
        n = len(sim["births"])
        if not n:
            return dict(frame=np.zeros(0), p=np.zeros((0, 3)))
        age = sim["landed"] if on == "land" else sim["life"]
        ok = age >= 0
        p = sim["contact"][ok] if on == "land" else sim["p"][age[ok], np.arange(n)[ok]]
        frame = sim["births"][ok] + age[ok]
        if parent["attached"]:
            p = p + self.follower(parent, sim)(frame, np.flatnonzero(ok))
        if self.phase["loop"]:
            return dict(frame=frame % self.phase["frames"], p=p)
        inside = frame < self.phase["frames"]
        return dict(frame=frame[inside], p=p[inside])

    def respond(self, layer):
        source = layer["source"]
        events = self.events(self.by_id[source["layer"]], source["on"])
        if not len(events["frame"]):
            self.notes.append(tr("{layer}：来源图层没有产生事件，这一层不会出现", layer=layer["name"]))
            return False
        start = events["frame"] + layer["start"]
        length, loop = layer["length"], self.phase["frames"] if self.phase["loop"] else None
        first, last = (0, loop - 1) if loop else (int(np.floor(start.min())), int(np.ceil(start.max())) + length)
        shape = (last - first + 1, len(start), 12)
        particles.fits(f"layers.{layer['id']}.source", (*shape[:2], 28 if layer["kind"] == "volume" else 12), self.blob.size)
        rows = np.zeros(shape, "f4")
        age = np.arange(first, last + 1)[:, None] - start
        if loop:
            age = age % loop
        t = np.clip(age.ravel() / length, 0, 1)
        rows[..., :3] = curves.track(layer["position"], t, 3).reshape(*shape[:2], 3) + events["p"]
        rows[..., 3] = np.where((age >= 0) & (age <= length), age / length, -1)
        rows[..., 4:8] = self.turns(layer, t).reshape(*shape[:2], 4)
        rows[..., 8:11] = self.stretched(layer, t).reshape(*shape[:2], 3)
        rows[..., 11] = length / FPS
        self.responses[layer["id"]] = rows, first
        return True

    def surface(self, layer):
        rows, first = self.bodies(layer)
        rows[..., 1] += self.clear
        look = self.look(layer, self.phase["frames"] / FPS, ages=rows[..., 3])
        rows[..., 8] *= layer["size"][0]
        rows[..., 10] *= layer["size"][1]
        if layer.get("relief") is not None:
            rows[..., 9] = 1
        self.draw(layer, "instances", rows, first, look=look, geometry=self.shape(("sheet", 96 if layer.get("relief") is not None else 1)),
                  facing="none", curved=False, relief=layer.get("relief") is not None)

    def skin(self, layer):
        """A layer on a model that the game gives. Its rows are those of a mesh, counted from the place of that model."""
        rows, first = self.bodies(layer)
        body = self.body(body_of(layer))
        # A few hundred points of the stand-in say how much room it takes up.
        some = body["geometry"][0].astype(float)
        some = np.concatenate([some[np.r_[some.argmin(0), some.argmax(0)]], some[::max(1, len(some) // 300)]])
        places, turns = self.standing(body, np.arange(first, first + len(rows)))
        for f, i in np.argwhere((rows[..., 3] >= 0) & (rows[..., 3] <= 1)):
            row, all_ = rows[f, i].astype(float), np.ones((len(some), 1))
            self.cover(places[f] + row[:3] + curves.rotate(all_ * row[4:8], curves.rotate(all_ * turns[f], some) * row[8:11]), 0, 100)
        self.draw(layer, "skin", rows, first, look=self.look(layer, self.phase["frames"] / FPS, ages=rows[..., 3]), on=body["number"], offset=layer["shape"]["offset"])

    def mesh(self, layer):
        if body_of(layer) is not None:
            return self.skin(layer)
        rows, first = self.bodies(layer)
        self.draw(layer, "instances", rows, first, look=self.look(layer, self.phase["frames"] / FPS, ages=rows[..., 3]),
                  geometry=self.shape(layer["shape"], f"layers.{layer['id']}.shape"), facing="none", curved=True)

    def wake(self, layer):
        standing = layer["facing"] == "flat" and not layer.get("heldBy")
        between = layer.get("width") is None  # As wide as the two places are apart, which only the player knows.
        offsets, turn, size, delay = self.copies(layer)
        first, last = self.window(layer, int(delay.max()))
        frames = np.arange(first, last + 1)
        begin, length, total = start_of(layer, self.design), layer["length"], self.phase["frames"]
        endless = self.phase["loop"] and length == total
        # Its places are known for every frame, and what its width does is met where it does it.
        reach = layer["path"]["seconds"] * FPS
        along = np.unique(np.r_[np.linspace(0, 1, max(32, int(np.ceil(reach)) + 1)), curves.times(layer.get("width"))])
        share, points = 1 - along, len(along)
        self.room(layer, "path.seconds", len(frames), len(offsets), points, 12 if standing else 8)
        lines = np.zeros((len(frames), len(offsets), points, 12 if standing else 8), "f4")
        for i in range(len(offsets)):
            age = (frames - begin - delay[i]) % total if self.phase["loop"] else frames - begin - delay[i]
            alive = (age >= 0) & (age <= length)
            then = age[:, None] - share[None, :] * reach
            # An endless layer has always been under way; any other begins where it appeared.
            then = then if endless else np.maximum(then, 0)
            p, q, s = self.pose(layer, (then % total if endless else then).ravel(), offsets[i], turn[i])
            row = lines[:, i]
            row[..., :3] = p.reshape(row.shape[0], points, 3)
            row[..., 3] = (0 if between else curves.curve(layer["width"], along)[None, :]) * s.reshape(-1, points) * size[i]
            row[..., 4] = along
            row[..., 5] = np.where(alive, np.clip(age / length, 0, 1), -1)[:, None]
            row[..., 6] = length / FPS
            row[..., 7] = np.maximum(age[:, None] - then, 0) / FPS
            if standing:
                row[..., 8:11] = curves.rotate(q, np.array([1.0, 0, 0])).reshape(row.shape[0], points, 3)
        # The side of the second place, or of the layer's +X. What is flat behind a single place, or turns to the viewer, has it on its left.
        side = 1 if between or standing else 0
        self.trail(layer, lines, first, self.look(layer, total / FPS, side, lines[..., 5]), layer["facing"], True)

    def ribbon(self, layer):
        path = layer["path"]
        if path["type"] == "wake":
            return self.wake(layer)
        rows, first = self.bodies(layer)
        hold, normal = 1, np.array([0.0, 1, 0])
        if path["type"] == "bolt":
            hold = path["hold"]
            # The course depends on the path alone: layers that share one lie on top of each other.
            course = json.dumps({k: path[k] for k in ("end", "jitter", "hold")}, sort_keys=True)
            gen = curves.rng(self.design["seed"], course)
            many = int(np.ceil(layer["length"] / hold))
            self.room(layer, "path", many, path["branches"] + 1, 33, 8)
            sets = [self.bolt(path, layer, np.random.default_rng(s)) for s in gen.integers(0, 2**32, many)]
        else:
            if path["type"] == "arc":
                self.room(layer, "path.sweep", int(abs(path["sweep"]) / 5), 8)
                u = np.unique(np.r_[np.linspace(0, 1, max(49, int(np.ceil(abs(path["sweep"]) / 5)) + 1)), curves.times(layer["width"])])
                a = np.radians(path["start"] + path["sweep"] * u)
                r = path["radius"] * (1 - path["shrink"] * u)
                p = np.stack([r * np.sin(a), path["rise"] * u, r * np.cos(a)], 1)
            else:
                p, u = geometry.spline(path["points"], path["smooth"], 49 if path["smooth"] else 4 * len(path["points"]), curves.times(layer["width"]))
                spread = p - p.mean(0)
                if np.linalg.matrix_rank(spread, tol=1e-6) >= 2:
                    normal = np.linalg.svd(spread, full_matrices=False)[2][-1]
            sets = [np.concatenate([p, curves.curve(layer["width"], u)[:, None], u[:, None], np.zeros((len(u), 3))], 1)[None]]
        # Which side is on the left for who goes along it and is seen from above, or of what stands upright, from the front. Of a flat arc it is the outer one.
        side = 0
        if layer["facing"] == "flat":
            side = int(path["sweep"] > 0) if path["type"] == "arc" else int(tuple(np.round(normal, 4)[[1, 2, 0]]) < (0, 0, 0))
        lines, chord = np.stack(sets), 0.0
        metres = float(np.linalg.norm(np.diff(lines[0, 0, :, :3], axis=0), axis=1).sum())
        held = self.held(layer, first, first + len(rows) - 1)
        if held[0] >= 0:
            # Told in the frame of its own two ends, x across, y up and z along, so that a player only has to put that
            # frame between the two places.
            begin, way = lines[0, 0, 0, :3].copy(), lines[0, 0, -1, :3] - lines[0, 0, 0, :3]
            chord = float(np.linalg.norm(way))
            frame = upright(way / chord)
            lines[..., :3] = (lines[..., :3] - begin) @ frame.T
            normal = frame @ normal
        lines = lines.astype("f4")
        if held[0] < 0:
            seen = rows[(rows[..., 3] >= 0) & (rows[..., 3] <= 1)]
            course = lines[0].reshape(-1, lines.shape[-1])[:, :3]
            turned = curves.rotate(np.repeat(seen[:, 4:8], len(course), 0), np.tile(course, (len(seen), 1)) * np.repeat(seen[:, 8:9], len(course), 0))
            self.cover(turned + np.repeat(seen[:, :3], len(course), 0), 0)
        self.draw(layer, "strips", rows, first, lines=self.blob.add(lines) // 4, sets=len(lines), strips=lines.shape[1],
                  points=lines.shape[2], texels=2, hold=hold, facing=layer["facing"], normal=[round(float(v), 5) for v in normal],
                  held=held, chord=chord, metres=metres, tile=layer.get("tile") or 0,
                  look=self.look(layer, self.phase["frames"] / FPS, side, rows[..., 3] if len(sets) == 1 else None))

    def bolt(self, path, layer, gen):
        """A broken line by midpoint displacement, with branches that leave it and die out."""
        n = 33

        def broken(a, b, rough):
            p = np.array([a, b], float)
            size = np.linalg.norm(p[1] - p[0]) * rough
            while len(p) < n:
                mid = (p[1:] + p[:-1]) / 2 + gen.normal(size=(len(p) - 1, 3)) * size * 0.32
                q = np.empty((2 * len(p) - 1, 3))
                q[::2], q[1::2] = p, mid
                p, size = q, size * 0.52
            return p

        end = np.asarray(path["end"], float)
        main = broken(np.zeros(3), end, path["jitter"])
        u = np.linspace(0, 1, n)
        out = [np.concatenate([main, curves.curve(layer["width"], u)[:, None], u[:, None], np.zeros((n, 3))], 1)]
        for _ in range(path["branches"]):
            i = int(gen.integers(n // 8, 7 * n // 8))
            left = 1 - i / (n - 1)
            side = gen.normal(size=3) * np.linalg.norm(end) * 0.3
            tip = main[i] + end * left * gen.uniform(0.25, 0.7) + side * left
            line = broken(main[i], tip, path["jitter"])
            w = curves.curve(layer["width"], u[i]) * 0.55 * (1 - 0.9 * u)
            out.append(np.concatenate([line, w[:, None], (u[i] + left * u)[:, None], np.zeros((n, 3))], 1))
        return np.stack(out)

    def light(self, layer):
        rows, first = self.bodies(layer)
        life = np.maximum(rows[..., 3], 0)
        power = curves.curve(layer["intensity"], life) * (rows[..., 3] >= 0)
        if layer["flicker"] and layer["flickerRate"]:
            gen = curves.rng(self.design["seed"], layer["id"], "flicker")
            seconds = self.phase["frames"] / FPS
            t = np.arange(first, first + len(rows)) / FPS
            for i in range(rows.shape[1]):
                wave = np.zeros(len(t))
                for k, w in ((1, 0.5), (1.73, 0.3), (2.91, 0.2)):
                    cycles = max(1, round(layer["flickerRate"] * k * seconds))
                    wave += w * np.sin(2 * np.pi * (cycles * t / seconds + gen.random()))
                power[:, i] *= 1 - layer["flicker"] * (0.5 + 0.5 * wave)
        out = np.zeros((*rows.shape[:2], 8), "f4")
        out[..., :3] = rows[..., :3]
        out[..., 3] = layer["range"] * rows[..., 8]
        out[..., 4:7] = curves.gradient(layer["color"], life, self.recolor) * power[..., None]
        self.lights.append((first, out))
        self.draw(layer, "light", out, first, shadows=layer["shadows"])

    def volume(self, layer):
        self.images["lattice"] = images.lattice_png()
        rows, first = self.bodies(layer)
        rows[..., 8:11] *= np.asarray(layer["size"], float)
        life = np.maximum(rows[..., 3], 0)
        field_ = layer["field"]
        out = np.zeros((*rows.shape[:2], 28), "f4")
        out[..., :12] = rows
        gas, frames, grid = None, 1, None
        if field_["type"] == "simulated":
            gas, entry = simulation.remember(layer["size"], field_)
            frames, grid = entry["frames"], entry["size"]
            out[..., 12] = self.moment(field_, life, frames)
        if gas and gas not in self.gases:
            self.gases.append(gas)
        emission, scattering = layer.get("emission"), layer.get("scattering")
        ramp = np.zeros((LUT, 4), "f4")
        if emission:
            ramp[:, :3], told = curves.kept(emission["color"], np.linspace(0, 1, LUT), lambda keys, at: curves.gradient(keys, at, self.recolor))
            self.crowded(layer, told)
            # Red where the row had room for one number, green and blue at the ends of two others.
            out[..., [13, 19, 27]] = curves.curve(emission["glow"], life)[..., None]
            if tint := emission.get("tint"):
                out[..., [13, 19, 27]] *= curves.gradient(tint, life, self.recolor)
            out[..., 14] = curves.curve(emission["density"], life)
        if scattering:
            out[..., 15] = curves.curve(scattering["density"], life)
            out[..., 16:19] = curves.gradient(scattering["color"], life, self.recolor)
            for f in range(len(rows)):
                for i in range(rows.shape[1]):
                    lamp = self.strongest(first + f, rows[f, i, :3])
                    if lamp is not None:
                        out[f, i, 20:23], out[f, i, 24:27], out[f, i, 23] = lamp[:3], lamp[4:7], lamp[3]
        shape = {k: field_.get(k, 0) for k in ("hollow", "top", "falloff", "thickness")}
        self.draw(layer, "volume", out, first, gas=gas, gasFrames=frames, grid=grid, field="recorded" if gas else field_["type"],
                  param=max(shape.values()), skin=scattering.get("roughness") or 0 if scattering else 0, detail=layer["detail"], detailScale=layer["detailScale"],
                  drift=layer["drift"], ramp=self.blob.add(ramp) // 4, size=layer["size"])

    def strongest(self, frame, point):
        best, value = None, 0.0
        for first, rows in self.lights:
            if not first <= frame < first + len(rows):
                continue
            for lamp in rows[frame - first]:
                d = max(0.25, float(np.sum((lamp[:3] - point) ** 2)))
                power = float(lamp[4:7].max()) / d
                if power > value:
                    best, value = lamp, power
        return best

    def shake(self, layer):
        """Per frame: camera offset (3), roll in degrees, place (3), range."""
        rows, first = self.bodies(layer)
        life, on = np.maximum(rows[:, 0, 3], 0), rows[:, 0, 3] >= 0
        gen, seconds = curves.rng(self.design["seed"], layer["id"], "shake"), self.phase["frames"] / FPS
        t = np.arange(first, first + len(rows)) / FPS
        out = np.zeros((len(rows), 1, 8), "f4")
        for axis in range(4):
            wave = np.zeros(len(t))
            for k, w in ((1, 0.6), (1.37, 0.4)):
                cycles = max(1, round(layer["rate"] * k * seconds))
                wave += w * np.sin(2 * np.pi * (cycles * t / seconds + gen.random()))
            out[:, 0, axis] = wave * on * curves.curve(layer["roll" if axis == 3 else "strength"], life)
        out[:, 0, 4:7], out[:, 0, 7] = rows[:, 0, :3], layer["range"]
        self.draw(layer, "shake", out, first)

    def play(self, phase):
        self.phase, self.lights, self.draws = phase, [], []
        self.sims, self.paths, self.responses = {}, {}, {}
        layers = [l for l in self.graph["layers"] if l.get("visible", True) and l["phase"] == phase["id"]]
        # Lights first: volumes catch the light of the same effect.
        for layer in sorted(layers, key=lambda l: l["kind"] != "light"):
            # What an event of another layer sets off begins with it, and may run on into the next turn.
            begin = 0 if layer.get("source") else start_of(layer, self.design)
            if phase["loop"] and begin + layer["length"] > phase["frames"]:
                raise SpecError(f"layers.{layer['id']}.length", f"循环阶段每 {phase['frames']} 帧重来一次，图层要在一圈里结束：{begin} + {layer['length']} 超出了它")
            if layer["kind"] != "particles" and layer.get("source") and not self.respond(layer):
                continue
            getattr(self, layer["kind"])(layer)
        self.draws.sort(key=lambda d: d["order"])
        if phase["loop"]:
            lives = [sim["life"].max() for sim in self.sims.values() if len(sim["life"])]
            tail = max([phase["fade"], *map(int, lives)])
        else:
            tail = max([0, *(d["first"] + d["frames"] - 1 - phase["frames"] for d in self.draws)])
        return dict(id=phase["id"], frames=phase["frames"], loop=phase["loop"], repeats=phase["repeats"], fade=phase["fade"],
                    travel=phase["travel"], tail=tail, draws=self.draws)

    def run(self):
        d = self.design
        phases = [self.play(p) for p in d["phases"]]
        last = phases[-1]
        total = sum(p["frames"] * p["repeats"] for p in phases) + (0 if last["loop"] else last["tail"])
        # Preview of the outside places, one texel per frame: place, and the way it has come so far.
        points = [dict(name=name, memory=p["memory"], rows=self.blob.add(p["way"]) // 4, frames=len(p["way"])) for name, p in self.points.items()]
        # What stands in for the models of the game, two texels per frame of the preview: place, turn.
        bodies = [dict(name=name, geometry=b["shape"], rows=self.blob.add(np.concatenate([b["places"], np.zeros((len(b["places"]), 1)), b["turns"]], 1)) // 4,
                       frames=len(b["places"])) for name, b in self.given.items()]
        header = dict(version=3, fps=FPS, total=total, radius=d["radius"], extent=[round(self.wide, 3), round(self.high, 3)], low=round(self.low, 3), memory=self.memory, markers=d["markers"],
                      points=points, phases=phases,
                      geometries=self.geometries, gases=self.gases, notes=self.notes, **({"bodies": bodies} if bodies else {}))
        return Compiled(header, b"".join(self.blob.parts), self.images, self.contacts)


def compile_design(graph, *, color=None, load=None, clear=0.0) -> Compiled:
    """`color` is the main colour picked for this use of the effect, None keeps the design's own. `clear`: metres by which every surface
    is raised, the same for all of them, for a player that does not shift their depth itself."""
    raw = json.dumps(graph, sort_keys=True, separators=(",", ":"))
    return _compile(raw, color, clear, current_locale()) if load is None else _build(raw, color, load, clear)


@functools.lru_cache(maxsize=48)
def _compile(raw, color, clear, locale):  # its notes are in the language of `locale`
    return _build(raw, color, None, clear)


def _build(raw, color, load, clear):
    graph = validate(json.loads(raw))
    return _Build(graph, curves.recolorer(graph["design"]["color"], color), load, clear).run()
