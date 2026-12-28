"""How large things really are: points on the surface of posed models and effects, in metres, at any frame of a scene."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..glb_file import Document, triangles
from ..i18n import tr
from ..motion_edit import _load_glb, _node_local_trs, _read_accessor, _sample_channel
from ..store import Problem
from ..workflow import procs
from .schema import WHOLE

ENOUGH = 4000  # points of one surface that stand for all of it
AT_ONCE = 48  # frames posed together
KEPT = 24  # models that stay in memory
PERSON = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (0.0, 1.8) for z in (-0.5, 0.5)])  # stands in where nothing is known
UNKNOWN = 0.5  # metres around an effect whose design cannot be opened


def _around():
    """Directions spread evenly over a sphere."""
    k = np.arange(64) + 0.5
    up, turn = 1 - k / 32, k * np.pi * (1 + 5**0.5)
    level = np.sqrt(1 - up**2)
    return np.stack([np.cos(turn) * level, up, np.sin(turn) * level], 1)


def _spread(points, owners):
    """Indices of vertices that reach as far as all of them do, whatever pose the bones they belong to take."""
    if len(points) <= ENOUGH:
        return np.arange(len(points))
    keep = [np.linspace(0, len(points) - 1, ENOUGH // 2).astype(int)]
    ways = _around()
    for owner in np.unique(owners):
        mine = np.flatnonzero(owners == owner)
        keep.append(mine[np.argmax(points[mine] @ ways.T, axis=0)])
    return np.unique(np.concatenate(keep))


def _matrices(t, q, s):
    """Rows of place, turn [x, y, z, w] and scale as matrices."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    turn = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    out = np.zeros((len(t), 4, 4))
    out[:, :3, :3], out[:, :3, 3], out[:, 3, 3] = turn * s[:, None, :], t, 1
    return out


class Model:
    """A model file that can be posed. Every vertex hangs on movers: the bones of its skin, or the node it lies under. `parts` has every
    primitive with a surface, where its vertices lie among `points` and its triangles; `bare` says that others are only lines or points."""

    def __init__(self, data: bytes | Document):
        self.doc = data if isinstance(data, Document) else _load_glb(data)
        gltf = self.doc.gltf
        self.nodes = gltf.get("nodes") or []
        self.order, self.parent = self._walk(gltf)
        self.rest = [tuple(np.asarray(v, float)[None] for v in _node_local_trs(node)) for node in self.nodes]
        self.clips = [self._clip(clip) for clip in gltf.get("animations") or []]
        self.names = {}
        for node in self.order:
            self.names.setdefault(self.nodes[node].get("name"), node)
        self._surface(gltf)

    def _walk(self, gltf):
        """The nodes that are shown, parents first."""
        scenes = gltf.get("scenes") or []
        roots = scenes[gltf.get("scene", 0)].get("nodes", []) if scenes else []
        order, parent, todo = [], {}, [(node, None) for node in reversed(roots)]
        while todo:
            node, above = todo.pop()
            order.append(node)
            parent[node] = above
            todo += [(child, node) for child in reversed(self.nodes[node].get("children", []))]
        return order, parent

    def _clip(self, clip):
        samplers, moved, length = clip["samplers"], [], 0.0
        for channel in clip["channels"]:
            node, sampler = channel["target"].get("node"), samplers[channel["sampler"]]
            length = max(length, float(_read_accessor(self.doc, sampler["input"], "SCALAR")[-1]))
            if node in self.parent:
                moved.append((node, channel["target"]["path"], sampler))
        return {"length": length, "moved": moved}

    def _surface(self, gltf):
        points, faces, joints, weights, self.morphs, movers, at = [], [], [], [], [], [], 0
        self.extra_weights = False
        self.parts, self.bare = [], False
        self.part_slices: dict[tuple[int, int], slice] = {}  # (node, mesh primitive) -> vertices in placed()
        for node in self.order:
            if "mesh" not in self.nodes[node]:
                continue
            skin = self.nodes[node].get("skin")
            first = len(movers)
            if skin is None:
                movers.append((node, np.eye(4)))
            else:
                skin = gltf["skins"][skin]
                inverse = (_read_accessor(self.doc, skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).transpose(0, 2, 1)
                           if "inverseBindMatrices" in skin else np.broadcast_to(np.eye(4), (len(skin["joints"]), 4, 4)))
                movers += list(zip(skin["joints"], inverse))
            mesh = gltf["meshes"][self.nodes[node]["mesh"]]
            for primitive_index, part in enumerate(mesh["primitives"]):
                here = _read_accessor(self.doc, part["attributes"]["POSITION"], "VEC3")
                order = _read_accessor(self.doc, part["indices"], "SCALAR").astype(int) if "indices" in part else np.arange(len(here))
                face = triangles(order, part.get("mode", 4))
                if not len(face):
                    self.bare = True
                    continue
                attrs = part["attributes"]
                held = []
                if skin is not None:
                    # glTF attributes come in consecutive pairs of VEC4 accessors, starting at zero.
                    groups = sum(key.startswith("JOINTS_") for key in attrs)
                    if (groups != sum(key.startswith("WEIGHTS_") for key in attrs)
                            or any(f"JOINTS_{i}" not in attrs or f"WEIGHTS_{i}" not in attrs for i in range(groups))):
                        raise ValueError(tr("节点 {node} 的 JOINTS 和 WEIGHTS 须从 0 起连续编号并逐组配对", node=node))
                    held = [(attrs[f"JOINTS_{i}"], attrs[f"WEIGHTS_{i}"]) for i in range(groups)]
                if held:
                    joint = np.concatenate([_read_accessor(self.doc, j, "VEC4") for j, _ in held], 1).astype(int)
                    weight = np.concatenate([_read_accessor(self.doc, w, "VEC4") for _, w in held], 1)
                    if len(joint) != len(here) or len(weight) != len(here) or (joint < 0).any() or (joint >= len(skin["joints"])).any():
                        raise ValueError(tr("节点 {node} 的蒙皮顶点数或关节编号无效", node=node))
                    total = weight.sum(1, keepdims=True)
                    if not np.isfinite(total).all() or (weight < 0).any() or (total <= 0).any():
                        raise ValueError(tr("节点 {node} 的蒙皮权重须非负且每个顶点的总权重须为有限正数", node=node))
                    self.extra_weights |= bool(np.any(weight[:, 4:]))
                    joint += first
                    weight = weight / total
                else:
                    # An unweighted primitive is attached to its own node, never to the first joint.
                    rigid = first
                    if skin is not None:
                        rigid = len(movers)
                        movers.append((node, np.eye(4)))
                    joint, weight = np.full((len(here), 1), rigid), np.ones((len(here), 1))
                # A target containing only normals still occupies a slot in the node's weights.
                targets = [_read_accessor(self.doc, t["POSITION"], "VEC3") if "POSITION" in t else np.zeros_like(here)
                           for t in part.get("targets", [])]
                if targets:
                    still = self.nodes[node].get("weights") or mesh.get("weights") or [0.0] * len(targets)
                    self.morphs.append((node, at, np.stack(targets), np.asarray(still, float)))
                region = slice(at, at + len(here))
                self.parts.append((part, region, face))
                self.part_slices[node, primitive_index] = region
                faces.append(face + at)
                points.append(here)
                joints.append(joint)
                weights.append(weight)
                at += len(here)
        self.movers = movers
        if not points:
            self.points, self.faces, self.few = np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int)
            return
        most = max(w.shape[1] for w in weights)
        pad = lambda rows: np.concatenate([np.pad(r, ((0, 0), (0, most - r.shape[1]))) for r in rows])
        self.points, self.faces, self.joints, self.weights = np.concatenate(points), np.concatenate(faces), pad(joints), pad(weights)
        self.few = _spread(self.points, self.joints[np.arange(at), self.weights.argmax(1)])

    # ---------------------------------------------------------------- posing
    def seconds(self, clip, seconds, loop):
        """Seconds since the motion began as places in the clip."""
        length = self.clips[clip]["length"]
        return np.mod(seconds, length) if loop and length else np.minimum(seconds, length)

    def pose(self, clip, seconds):
        """World matrices [times, node], and the weights of the shapes a clip mixes. No clip is the pose of the file."""
        local, mixed = {n: self.rest[n] for n in self.order}, {}
        for node, path, sampler in self.clips[clip]["moved"] if clip is not None else ():
            values = _sample_channel(self.doc, sampler, path, seconds)
            if path == "weights":
                mixed[node] = values
            else:
                t, q, s = local[node]
                local[node] = (values if path == "translation" else t, values if path == "rotation" else q, values if path == "scale" else s)
        world = np.zeros((len(seconds), len(self.nodes), 4, 4))
        for node in self.order:
            t, q, s = local[node]
            size = max(len(t), len(q), len(s))
            here = _matrices(*(np.broadcast_to(v, (size, v.shape[1])) for v in (t, q, s)))
            above = self.parent[node]
            world[:, node] = here if above is None else world[:, above] @ here
        return world, mixed

    def placed(self, clip, seconds, which=None):
        """The vertices [times, vertex, 3], all of them or only `which`."""
        world, mixed = self.pose(clip, seconds)
        return self.deformed(len(seconds), lambda node: world[:, node], mixed, which)

    def deformed(self, count, world, mixed, which=None):
        """The same vertices for a pose known already. world(node) returns [count, 4, 4], mixed holds morph weights by node."""
        if not len(self.points) or (which is not None and not len(which)):
            return np.zeros((count, 0, 3))
        if which is None:
            which = np.arange(len(self.points))
            joints, movers = self.joints, self.movers
        else:
            selected = self.joints[which]
            used, ids = np.unique(selected, return_inverse=True)
            joints = ids.reshape(selected.shape)
            movers = [self.movers[i] for i in used]
        points = np.broadcast_to(self.points[which], (count, len(which), 3))
        for node, first, targets, still in self.morphs:
            amount = mixed.get(node, still[None])
            mine = np.flatnonzero((which >= first) & (which < first + targets.shape[1]))
            if len(mine) and np.any(amount):
                points = points.copy()
                points[:, mine] += np.einsum("tm,mnk->tnk", np.broadcast_to(amount, (count, len(targets))), targets[:, which[mine] - first])
        moved = np.stack([world(node) @ inverse for node, inverse in movers], 1)
        out = np.zeros((count, len(which), 3))
        for k in range(joints.shape[1]):
            m = moved[:, joints[:, k]]
            out += (np.einsum("tnij,tnj->tni", m[..., :3, :3], points) + m[..., :3, 3]) * self.weights[which, k][None, :, None]
        return out

    def branch(self, node):
        """This node and everything below it."""
        below = {node}
        for one in self.order:
            if self.parent[one] in below:
                below.add(one)
        return below

    def below(self, node):
        """The vertices that mostly hang on this node and what is below it."""
        branch = self.branch(node)
        mine = np.array([one in branch for one, _ in self.movers])
        return np.flatnonzero((self.weights * mine[self.joints]).sum(1) >= 0.5) if len(self.points) else np.zeros(0, int)

    def box(self, clip=None, seconds=0.0):
        """(lowest, highest) corner in the units of the file."""
        placed = self.placed(clip, np.array([seconds]))[0]
        if not len(placed):
            raise ValueError("the model has no surface")
        return placed.min(0), placed.max(0)


def primitives(model: Model, *, target: int | None = None):
    """File pose, or a specified glTF target on every node with morphs. Static parts stay put."""
    world, _ = model.pose(None, np.zeros(1))
    moved = np.stack([world[0, node] @ inverse for node, inverse in model.movers])
    mixed = {}
    if target is not None:
        if not model.morphs:
            raise ValueError("模型中没有形态键")
        for node, _, targets, _ in model.morphs:
            if not 0 <= target < len(targets):
                raise ValueError(f"节点 {node} 有 {len(targets)} 个形态键，不能读取第 {target + 1} 个")
            amount = np.zeros((1, len(targets)))
            amount[0, target] = 1
            mixed[node] = amount
    placed = model.deformed(1, lambda node: world[:, node], mixed)[0]
    for primitive, here, faces in model.parts:
        position = placed[here]
        mover = moved[model.joints[here][np.arange(len(position)), model.weights[here].argmax(1)]][:, :3, :3]
        if (np.linalg.det(mover) < 0).mean() > 0.5:
            faces = faces[:, ::-1]
        change = primitive["targets"][target] if target is not None and primitive.get("targets") else {}
        if "NORMAL" in primitive["attributes"] and ("POSITION" not in change or "NORMAL" in change):
            original = _read_accessor(model.doc, primitive["attributes"]["NORMAL"], "VEC3")
            if "NORMAL" in change:
                original = original + _read_accessor(model.doc, change["NORMAL"], "VEC3")
            normal = np.einsum("nji,nj->ni", np.linalg.pinv(mover), original)
        else:
            corners = position[faces]
            normal = np.zeros_like(position)
            np.add.at(normal, faces.reshape(-1), np.repeat(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), 3, 0))
        yield primitive, position, normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12), faces


_models: OrderedDict[str, Model] = OrderedDict()
_busy = threading.Lock()


def model(store, asset: str) -> Model:
    """The model of the library, read once."""
    with _busy:
        if asset in _models:
            _models.move_to_end(asset)
            return _models[asset]
    try:
        made = Model(store.read_asset_bytes(asset, purpose="internal"))
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise Problem(422, tr("模型「{id}」的尺寸读不出来：{reason}", id=asset, reason=exc), code="SCENE_MODEL_UNREADABLE") from exc
    with _busy:
        _models[asset] = made
        while len(_models) > KEPT:
            _models.popitem(last=False)
    return made


# -------------------------------------------------------------------------------------------------------------- in a scene
@dataclass(frozen=True)
class Surface:
    """What an actor shows at one frame: corners of triangles in metres."""
    actor: str
    triangles: np.ndarray


def _turn(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


class Cast:
    """Everything that stands in a scene, as points in metres. Place * turn * scale * -pivot, like the view and the engines."""

    def __init__(self, store, scene: dict[str, Any]):
        self.store, self.scene = store, scene
        self.actors = {a["id"]: a for a in scene["actors"]}
        self.items = {i["id"]: i for i in scene["items"]}
        self.unknown: dict[str, str] = {}  # what has no size now, and why: something as large as a person stands in for it
        self._bodies: dict[str, Model | None] = {}
        self._extents: dict[str, tuple[float, float, float] | None] = {}

    def everything(self) -> list[str]:
        """What a shot without subjects is of."""
        shown = [a for a in self.actors.values() if a["visible"]]
        some = [a["id"] for a in shown if a.get("role") != "environment"] + [i["id"] for i in self.items.values() if i["visible"]]
        return some or [a["id"] for a in shown]

    def front(self, subject) -> float:
        """Degrees around the vertical axis that a subject looks to."""
        ident = subject if isinstance(subject, str) else subject["actor"]
        return (self.actors.get(ident) or self.items[ident])["rotation"]

    def _body(self, actor) -> Model | None:
        ident = actor["id"]
        if ident not in self._bodies:
            try:
                body = model(self.store, actor["assetId"])
                why = "" if len(body.points) else tr("它没有可见的网格")
            except Problem as exc:
                body, why = None, str(exc)
            if why:
                body, self.unknown[ident] = None, why
            self._bodies[ident] = body
        return self._bodies[ident]

    def _clock(self, actor, body, frames):
        if not body.clips:
            return None, np.zeros(len(frames))
        if actor["clipIndex"] >= len(body.clips):
            raise Problem(422, tr("「{name}」没有第 {index} 个动作。", name=actor["name"], index=actor["clipIndex"]), code="SCENE_NO_CLIP", extra={"actorId": actor["id"]})
        since = np.maximum(0, np.asarray(frames, float) - actor["startFrame"]) / self.scene["fps"] * actor["speed"]
        return actor["clipIndex"], body.seconds(actor["clipIndex"], since, actor["loop"])

    @staticmethod
    def _stand(actor, points):
        return (points - actor["pivot"]) * actor["scale"] @ _turn(actor["rotation"]).T + [actor["x"], actor["y"], actor["z"]]

    def bone(self, ident: str, name: str, frames, offset=(0, 0, 0)) -> np.ndarray:
        """Where a bone of an actor is [frames, 3], or the actor itself for Root, and from there `offset` metres along its
        axes, however large it is drawn."""
        actor = self.actors[ident]
        body, turn = self._body(actor), _turn(actor["rotation"])
        if name == WHOLE or body is None:
            return np.broadcast_to(np.array([actor["x"], actor["y"], actor["z"]], float) + turn @ offset, (len(frames), 3))
        clip, seconds = self._clock(actor, body, frames)
        if name not in body.names:
            raise Problem(422, tr("「{name}」没有骨骼「{bone}」。", name=actor["name"], bone=name), code="SCENE_NO_BONE", extra={"actorId": ident, "bone": name})
        world = body.pose(clip, seconds)[0][:, body.names[name]]
        axes = turn @ (world[:, :3, :3] / np.linalg.norm(world[:, :3, :3], axis=1, keepdims=True))
        return self._stand(actor, world[:, :3, 3]) + axes @ np.asarray(offset, float)

    def points(self, subject, frames) -> np.ndarray:
        """Points [frames, point, 3] on the surface of an actor, of what hangs on one of its bones, or of an effect."""
        ident, bone = (subject, WHOLE) if isinstance(subject, str) else (subject["actor"], subject["bone"])
        if ident in self.items:
            return self._effect(self.items[ident], frames)
        actor = self.actors[ident]
        body = self._body(actor)
        if body is None:
            return np.broadcast_to(PERSON + [actor["x"], actor["y"], actor["z"]], (len(frames), *PERSON.shape))
        clip, seconds = self._clock(actor, body, frames)
        which = body.few
        if bone != WHOLE:
            if bone not in body.names:
                raise Problem(422, tr("「{name}」没有骨骼「{bone}」。", name=actor["name"], bone=bone), code="SCENE_NO_BONE", extra={"actorId": ident, "bone": bone})
            which = body.below(body.names[bone])
            if not len(which):
                raise Problem(422, tr("「{name}」的骨骼「{bone}」不带动任何看得见的部分，镜头对不准它。", name=actor["name"], bone=bone), code="SCENE_BARE_BONE",
                              extra={"actorId": ident, "bone": bone})
            which = which[np.linspace(0, len(which) - 1, min(len(which), ENOUGH)).astype(int)]
        out = []
        for i in range(0, len(seconds), AT_ONCE):
            procs.check_stop()
            out.append(body.placed(clip, seconds[i:i + AT_ONCE], which))
        return self._stand(actor, np.concatenate(out))

    def boxes(self, frame: float) -> dict[str, dict[str, list[float]]]:
        """The lowest and the highest corner of everything whose size is known, in metres of the scene."""
        points = {ident: self.points(ident, [frame])[0] for ident in (*self.actors, *self.items)}
        return {ident: {"min": p.min(0).round(3).tolist(), "max": p.max(0).round(3).tolist()} for ident, p in points.items() if ident not in self.unknown}

    def surface(self, ident: str, frame: float) -> Surface:
        actor = self.actors[ident]
        body = self._body(actor)
        if body is None:
            return Surface(ident, np.zeros((0, 3, 3)))
        clip, seconds = self._clock(actor, body, [frame])
        return Surface(ident, self._stand(actor, body.placed(clip, seconds)[0])[body.faces])

    def _extent(self, item):
        """(around, over, under) its origin in metres, None when the design cannot be opened now."""
        if item["id"] not in self._extents:
            from ..vfx.compile import compile_design

            header = compile_design(item["vfx"]).header if item.get("vfx") else None
            if header is None:
                self.unknown[item["id"]] = (item.get("unavailable") or {}).get("detail") or tr("它的设计不在场景里")
            self._extents[item["id"]] = header and (*header["extent"], header["low"])
        return self._extents[item["id"]]

    def stands(self, item: dict[str, Any], frames) -> np.ndarray:
        """Where the origin of an effect is [frames, 3]."""
        own, hold = np.array([item["x"], item["y"], item["z"]], float), item.get("socketBinding")
        if not hold:
            return np.broadcast_to(own, (len(frames), 3))
        when = frames if hold["mode"] == "follow" else np.minimum(frames, item["startFrame"])
        return self.bone(hold["actorId"], hold["boneName"], when, own)

    def _effect(self, item, frames):
        extent = self._extent(item)
        around, over, under = extent if extent and max(extent) > 0 else (UNKNOWN, UNKNOWN, UNKNOWN)
        a = np.arange(24) * np.pi / 12
        ring = np.stack([np.cos(a) * around, np.zeros(24), np.sin(a) * around], 1)
        shape = np.concatenate([ring + [0, over, 0], ring - [0, under, 0]]) * item["scale"]
        return self.stands(item, frames)[:, None] + shape
