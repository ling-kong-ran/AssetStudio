"""A model that moves, with all of it on one skeleton whose bones are the nodes of the file. Unreal has nothing else that a clip can
move: of every other skeleton in a file it makes a mesh and a motion of its own, and what only hangs on a node is lost."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ...motion_edit import _decompose_trs_matrix, _node_local_trs, _quat_to_mat3, _trs_to_mat4
from ...workflow import shape
from ...workflow.edits import read_glb_bytes, write_glb_bytes

WHOLE = "Model"  # the node above all where a file has more than one at the top
STILL = "still"
SAME = 1e-4  # by which two places of one bone may differ
BARELY = 1e-3
KINDS = {"f": ("<f4", 5126), "u": ("<u2", 5123)}


def one_skeleton(raw: bytes) -> tuple[bytes, dict[str, np.ndarray]]:
    """The same picture at every moment of every clip, whatever its skins and its loose parts were. A model without a clip gets one that
    is STILL, for Unreal shows it as its skin was bound and not as its nodes stand. No bone is mirrored, which Unreal cannot take apart
    again: [1 or -1 for each axis] by the names of the nodes whose axes are now the other way round."""
    rig = _Rig(raw)
    raw = rig.made()
    return raw, {rig.nodes[node]["name"]: signs for node, signs in rig.signs.items() if (signs < 0).any()}


def flat(raw: bytes) -> bytes:
    """A model that stands still, with its corners where its nodes put them: Unreal cannot draw a node askew."""
    rig = _Rig(raw)
    nodes = []
    for node in rig.order:
        if "mesh" in rig.nodes[node]:
            rig.gltf["meshes"].append(rig.mesh(rig.nodes[node]["mesh"], rig.rest[node] @ rig.mirror(node)))
            nodes.append({"name": rig.nodes[node].get("name", f"node_{node}"), "mesh": len(rig.gltf["meshes"]) - 1})
    rig.gltf["nodes"], rig.scene["nodes"] = nodes, [*range(len(nodes))]
    return write_glb_bytes(rig.doc)


def _turning(signs: np.ndarray) -> np.ndarray:
    """What [x, y, z, w] is multiplied with, seen from axes of which some go the other way."""
    return np.append(signs * signs.prod(), 1.0)


class _Rig:
    def __init__(self, raw: bytes):
        self.doc = read_glb_bytes(raw)
        self.gltf = gltf = self.doc.gltf
        self.nodes, self.scene = gltf["nodes"], gltf["scenes"][gltf.get("scene", 0)]
        self.signs: dict[int, np.ndarray] = {}  # what the axes of a node were times those of its bone
        self.straighten()
        self.order: list[int] = []
        self.rest: dict[int, np.ndarray] = {}  # where the nodes are while nothing moves them
        self.shown: dict[int, np.ndarray] = {}  # and where Unreal has them, which takes sizes and turns together one by one
        todo = [(node, np.eye(4), (np.zeros(3), np.eye(3), np.ones(3))) for node in reversed(self.scene["nodes"])]
        while todo:
            node, above, (at, turned, sized) = todo.pop()
            place, turn, size = _node_local_trs(self.nodes[node])
            # What begins with no size at all is bound at its own.
            size = np.where(np.abs(size) < 1e-6, 1.0, size)
            self.rest[node] = above @ _trs_to_mat4(place, turn, size)
            at, turned, sized = at + turned @ (sized * place), turned @ _quat_to_mat3(turn), sized * size
            self.shown[node] = np.vstack([np.column_stack([turned * sized, at]), [0, 0, 0, 1]])
            self.order.append(node)
            todo += [(child, self.rest[node], (at, turned, sized)) for child in reversed(self.nodes[node].get("children", []))]
        self.bones: list[int] = []
        self.binds: dict[int, np.ndarray] = {}  # from where the corners are to the bone
        self.at = np.eye(4)  # where the first skin has what is at rest

    def straighten(self) -> None:
        """Every node stands as before but for the directions of its axes, and none has a size below nothing."""
        todo, above = [(node, np.ones(3)) for node in self.scene["nodes"]], {}
        while todo:
            node, signs = todo.pop()
            place, turn, size = _node_local_trs(self.nodes[node])
            above[node], own = signs, np.where(size < 0, -1.0, 1.0)
            self.signs[node] = signs * own
            if (signs < 0).any() or (own < 0).any():
                self.nodes[node].pop("matrix", None)
                self.nodes[node] |= {"translation": (place * signs).tolist(), "rotation": (turn * _turning(signs)).tolist(), "scale": (size * own).tolist()}
            todo += [(child, self.signs[node]) for child in self.nodes[node].get("children", [])]
        for clip in self.gltf.get("animations", []):
            samplers = []
            for channel in clip["channels"]:
                (node, path), sampler = (channel["target"].get(key) for key in ("node", "path")), dict(clip["samplers"][channel["sampler"]])
                by = {"translation": lambda: above[node], "rotation": lambda: _turning(above[node]), "scale": lambda: above[node] * self.signs[node]}
                if node in above and path in by and (by[path]() < 0).any():
                    sampler["output"] = self.add(self.read(sampler["output"], "VEC4" if path == "rotation" else "VEC3") * by[path](), "VEC4" if path == "rotation" else "VEC3")
                samplers.append(sampler)
                channel["sampler"] = len(samplers) - 1
            clip["samplers"] = samplers

    def made(self) -> bytes:
        gltf, dressed, worn = self.gltf, [(node, self.nodes[node]) for node in self.order if "mesh" in self.nodes[node]], {}
        skins = {index: self.skin(gltf["skins"][index]) for index in dict.fromkeys(about["skin"] for _, about in dressed if "skin" in about)}
        back = {}  # from where a loose part is to be, to its corners
        for node in self.order:
            if node not in self.binds:
                # As large on every side: Unreal takes apart the way back from a bone too, where uneven sizes would be askew.
                place, turn, size = _decompose_trs_matrix((self.at @ self.rest[node]).T.reshape(16))
                stands = _trs_to_mat4(place, turn, np.full(3, np.cbrt(np.abs(size).prod())))
                self.bone(node, np.linalg.inv(stands))
                back[node] = stands @ np.linalg.inv(self.shown[node])
            self.nodes[node].setdefault("name", f"node_{node}")
        for node, about in dressed:
            mesh, skin, weights = about.pop("mesh"), about.pop("skin", None), about.pop("weights", None)
            if skin is not None:
                made = self.worn(self.mesh(mesh, skins[skin][0]), skins[skin][1])
            elif node in back:
                own = self.rest[node] @ self.mirror(node)
                # Unreal turns what stands upright on a surface like a corner, also where the bone is stretched.
                made = self.worn(self.mesh(mesh, back[node] @ own, np.linalg.inv(own[:3, :3]) @ back[node][:3, :3].T), self.bones.index(node))
            else:
                made = self.worn(self.mesh(mesh, np.linalg.inv(self.binds[node]) @ self.mirror(node)), self.bones.index(node))
            gltf["meshes"].append(made)
            self.nodes.append({"name": about["name"], "mesh": len(gltf["meshes"]) - 1, "skin": 0, **({"weights": weights} if weights else {})})
            worn[node] = len(self.nodes) - 1
        for clip in gltf.get("animations", []):
            for channel in clip["channels"]:
                if channel["target"]["path"] == "weights":
                    channel["target"]["node"] = worn[channel["target"]["node"]]
        if not gltf.get("animations"):
            gltf["animations"] = [self.still()]
        if len(self.scene["nodes"]) > 1:
            self.nodes.append({"name": WHOLE, "children": self.scene["nodes"]})
            self.bone(len(self.nodes) - 1, np.linalg.inv(self.at))
            self.scene["nodes"] = [len(self.nodes) - 1]
        self.along([part for node in worn.values() for part in gltf["meshes"][self.nodes[node]["mesh"]]["primitives"]])
        binds = np.stack([self.binds[node].T.reshape(16) for node in self.bones])
        gltf["skins"] = [{"joints": self.bones, "inverseBindMatrices": self.add(binds, "MAT4"), "skeleton": self.scene["nodes"][0]}]
        self.scene["nodes"] = [*self.scene["nodes"], *worn.values()]
        return write_glb_bytes(self.doc)

    def still(self) -> dict[str, Any]:
        """A clip in which every node stays as it is."""
        clip = {"name": STILL, "samplers": [], "channels": []}
        clock = self.add(np.array([0.0, 1.0]), "SCALAR", min=[0.0], max=[1.0])
        for node in self.order:
            for path, kind, value in zip(("translation", "rotation", "scale"), ("VEC3", "VEC4", "VEC3"), _node_local_trs(self.nodes[node])):
                clip["channels"].append({"sampler": len(clip["samplers"]), "target": {"node": node, "path": path}})
                clip["samplers"].append({"input": clock, "output": self.add(np.stack([value, value]), kind)})
        return clip

    def mirror(self, node: int) -> np.ndarray:
        return np.diag([*self.signs.get(node, np.ones(3)), 1.0])

    def bone(self, node: int, bind: np.ndarray) -> int:
        if node not in self.binds:
            self.bones.append(node)
            self.binds[node] = bind
        return self.bones.index(node)

    def skin(self, skin: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
        """What moves the corners of its parts to those of the first skin, and which of the bones its own ones are."""
        joints = skin["joints"]
        own = shape._read_accessor(self.doc, skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).swapaxes(1, 2) if "inverseBindMatrices" in skin else np.stack([np.eye(4)] * len(joints))
        own = np.stack([self.mirror(node) for node in joints]) @ own
        way = np.eye(4)
        if known := [i for i, node in enumerate(joints) if node in self.binds]:
            way = np.linalg.inv(self.binds[joints[known[0]]]) @ own[known[0]]
        elif self.binds:
            way = self.at @ self.rest[joints[0]] @ own[0]
        else:
            self.at = np.linalg.inv(self.rest[joints[0]] @ own[0])
        slots, back = [], np.linalg.inv(way)
        for node, bind in zip(joints, own @ back):
            if np.abs(self.binds.get(node, bind) - bind).max() > SAME * max(1.0, np.abs(bind).max()):
                # Bound here in another pose than elsewhere: a bone of its own that goes along with it.
                self.nodes.append({"name": self.nodes[node].get("name", f"node_{node}")})
                self.nodes[node].setdefault("children", []).append(node := len(self.nodes) - 1)
            slots.append(self.bone(node, bind))
        return way, slots

    def mesh(self, index: int, way: np.ndarray, turned: np.ndarray | None = None) -> dict[str, Any]:
        """A mesh with its corners moved. `turned`: its rows turn what stands upright on a surface, where that does not follow from `way`."""
        mesh, turned = copy.deepcopy(self.gltf["meshes"][index]), np.linalg.inv(way[:3, :3]) if turned is None else turned
        for part in mesh["primitives"]:
            rows = part["attributes"]
            if not np.allclose(way, np.eye(4), atol=1e-7):
                self.move(part, way, turned)
            for change in part.get("targets", []):
                if "NORMAL" in rows:
                    upright = self.read(rows["NORMAL"], "VEC3")
                    turns = self.read(change["NORMAL"], "VEC3") if "NORMAL" in change else np.zeros_like(upright)
                    if np.abs(turns).max(initial=0) < BARELY:
                        # Unreal works out rounded ones for a change that turns nothing at all, so a corner turns by a tenth of a degree.
                        turns[0] = np.eye(3)[np.abs(upright[0]).argmin()] * 2 * BARELY
                        change["NORMAL"] = self.add(turns, "VEC3")
        return mesh

    def worn(self, mesh: dict[str, Any], on: list[int] | int) -> dict[str, Any]:
        """The mesh on these bones, or all of it on one."""
        for part in mesh["primitives"]:
            rows = part["attributes"]
            if isinstance(on, int):
                count = self.gltf["accessors"][rows["POSITION"]]["count"]
                rows = {name: at for name, at in rows.items() if not name.startswith(("JOINTS_", "WEIGHTS_"))}
                rows["JOINTS_0"], rows["WEIGHTS_0"] = self.add(np.tile(np.array([on, 0, 0, 0], "u2"), (count, 1)), "VEC4"), self.add(np.tile([1.0, 0, 0, 0], (count, 1)), "VEC4")
                part["attributes"] = rows
            elif on != [*range(len(on))]:
                for name in [name for name in rows if name.startswith("JOINTS_")]:
                    rows[name] = self.add(np.array(on, "u2")[shape._read_accessor_raw(self.doc, rows[name], "VEC4")[0].astype(int)], "VEC4")
        return mesh

    def move(self, part: dict[str, Any], way: np.ndarray, turned: np.ndarray) -> None:
        rows, mirrored = part["attributes"], np.linalg.det(way[:3, :3]) < 0
        rows["POSITION"] = self.add(self.read(rows["POSITION"], "VEC3") @ way[:3, :3].T + way[:3, 3], "VEC3")
        long = 1.0
        if "NORMAL" in rows:
            upright = self.read(rows["NORMAL"], "VEC3") @ turned
            long = np.maximum(np.linalg.norm(upright, axis=1, keepdims=True), 1e-30)
            rows["NORMAL"] = self.add(upright / long, "VEC3")
        if "TANGENT" in rows:
            along = self.read(rows["TANGENT"], "VEC4")
            ahead = along[:, :3] @ way[:3, :3].T
            ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-30)
            rows["TANGENT"] = self.add(np.concatenate([ahead, along[:, 3:] * (-1 if mirrored else 1)], 1), "VEC4")
        for change in part.get("targets", []):
            for name, by, over in (("POSITION", way[:3, :3].T, 1.0), ("NORMAL", turned, long), ("TANGENT", way[:3, :3].T, 1.0)):
                if name in change:
                    change[name] = self.add(self.read(change[name], "VEC3") @ by / over, "VEC3")
        if mirrored and part.get("mode", 4) == 4:
            part["indices"] = self.add(self.triangles(part)[:, ::-1].reshape(-1).astype("<u4"), "SCALAR")

    def along(self, parts: list[dict[str, Any]]) -> None:
        """Gives all corners the direction of their picture if a corner with a change of shape has none, as where the picture has no extent:
        Unreal divides by it and draws such a corner black. From a file it takes the directions of all parts or of none."""
        found = [(part, *self.directions(part)) for part in parts if "NORMAL" in part["attributes"]]
        if any("TANGENT" in part["attributes"] or "targets" in part and lost for part, _, lost in found):
            for part, rows, _ in found:
                part["attributes"]["TANGENT"] = self.add(rows, "VEC4")

    def directions(self, part: dict[str, Any]) -> tuple[np.ndarray, bool]:
        """Where the picture goes to the right at every corner, with 1 or -1 for one that is not or is mirrored, and whether that had to be
        made up for a corner."""
        rows = part["attributes"]
        upright, hand = self.read(rows["NORMAL"], "VEC3"), 1.0
        right, down = np.zeros_like(upright), np.zeros_like(upright)
        if "TANGENT" in rows:
            given = self.read(rows["TANGENT"], "VEC4")
            right, hand = given[:, :3], given[:, 3:]
        elif "TEXCOORD_0" in rows and part.get("mode", 4) == 4:
            order = self.triangles(part)
            at, (u, v) = self.read(rows["POSITION"], "VEC3")[order], np.moveaxis(self.read(rows["TEXCOORD_0"], "VEC2")[order], 2, 0)
            one, two, u, v = at[:, 1] - at[:, 0], at[:, 2] - at[:, 0], u[:, 1:] - u[:, :1], v[:, 1:] - v[:, :1]
            sign = np.sign(u[:, :1] * v[:, 1:] - u[:, 1:] * v[:, :1])
            np.add.at(right, order, ((one * v[:, 1:] - two * v[:, :1]) * sign)[:, None])
            np.add.at(down, order, ((two * u[:, :1] - one * u[:, 1:]) * sign)[:, None])
            hand = np.where((np.cross(upright, right) * down).sum(1, keepdims=True) > 0, -1.0, 1.0)
        flat = right - upright * (right * upright).sum(1, keepdims=True)
        lost = np.linalg.norm(flat, axis=1) <= BARELY * np.linalg.norm(right, axis=1)
        other = np.eye(3)[np.abs(upright).argmin(1)]
        flat[lost] = (other - upright * (other * upright).sum(1, keepdims=True))[lost]
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-30)
        return np.concatenate([flat, np.broadcast_to(hand, (len(flat), 1))], 1), bool(lost.any())

    def triangles(self, part: dict[str, Any]) -> np.ndarray:
        """Three corners in a row."""
        order = shape._read_accessor_raw(self.doc, part["indices"], "SCALAR")[0].reshape(-1) if "indices" in part else np.arange(self.gltf["accessors"][part["attributes"]["POSITION"]]["count"])
        return order[:len(order) // 3 * 3].reshape(-1, 3)

    def read(self, index: int, kind: str) -> np.ndarray:
        return np.asarray(shape._read_accessor(self.doc, index, kind), float)

    def add(self, rows: np.ndarray, kind: str, **about: Any) -> int:
        store, code = ("<u4", 5125) if rows.dtype == np.dtype("<u4") else KINDS[rows.dtype.kind]
        rows = np.ascontiguousarray(rows.astype(store))
        about |= {"min": rows.min(0).tolist(), "max": rows.max(0).tolist()} if kind == "VEC3" else {}
        self.gltf["accessors"].append({"bufferView": shape._append_buffer_view(self.doc, rows.tobytes()), "componentType": code, "count": len(rows), "type": kind, **about})
        return len(self.gltf["accessors"]) - 1
