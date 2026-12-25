"""A scene as a file of Blender 5: its models, lamps, cameras and sounds are objects and strips of their own on the time line of the scene.

Only Blender can write such a file, so `build` says what is in it, with every number as Blender takes it (z up, the front of the scene
along -y), and bridges/scene/blender/build_scene.py makes it.

Light. A sun of strength 1 gives a white surface that faces it the light 1 / pi, as a lux does, a point lamp of 4 pi and an area lamp of
pi shine like a candela. Everything is multiplied with `light`, so the numbers before the tone curve are those of the app and the exposure
of the file stays at that of the curve.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ... import blender
from ...editor_versions import series_of
from ...editors import discover_editor
from ...engine_place import NAME, Shared, bridge_scripts
from ...i18n import tr
from ...motion_edit import _CHANNEL_TYPES, _dump_glb, _load_glb, _read_accessor, _sample_channel
from ...store import Problem
from .. import sets
from .manifest import Names, Scene
from .places import frames_of, set_model, towards
from .unity_models import finer, one_way, straight_keys, turned

PLAYS = frozenset()
FORMATS = ("project",)  # a file is all there is
FOLDER = "{name}"
OPENS = "{name}/{name}.blend"
OLDEST = (5, 2)  # the script builds what this version has
UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # x y z of the scene in Blender
CURVE = math.log2(1 / 0.6)  # the app divides light by 0.6 before its curve, which is that of ACES 1.3 within a few steps of 255
BLOOM = 0.24  # share of the light that bloom 1 spreads (BLOOM in src/scene/picture/finish.ts)
SOFT_EDGE = 0.3  # share of the half angle of a spot over which it fades (SOFT_EDGE in src/scene/picture/lights.ts)
BLURRED = (128, 64)  # the sky as the haze in front of it has its colours (hazeAt in src/scene/picture/surface.ts)
REST = "rest"  # as in build_scene.py
SPLINE = 1 / 120  # seconds between the keys that a curved motion gets: Blender would bend it in its own way


def check_tools(store) -> None:
    blender.executable(store)
    version = discover_editor("blender", store, probe_version=True)["version"]
    if (series_of(version) or (0, 0)) < OLDEST:
        raise Problem(422, tr("整个场景需要 Blender {oldest} 或更新的版本，这台电脑上的是 {version}。请先升级 Blender。", oldest="%d.%d" % OLDEST, version=version or "-"), code="BLENDER_VERSION")


def shared(made: Scene) -> list[Shared]:
    return []


def project(made: Scene) -> dict[str, str]:
    return {}


def usage(made: Scene) -> list[str]:
    return [
        tr("Blender 5.2 · 打开 {file} 就能看到整个场景，按空格播放：模型、灯光、天空、相机都是独立的物体，贴图和声音已经打包在文件里。", file=f"`{NAME}.blend`"),
        tr("时间就是 Blender 的时间轴，第 0 帧是场景的开头。角色的动作是非线性动画（{nla}）里的片段，可以移动、拉长、替换；没用到的动作也在文件里。", nla="`Nonlinear Animation`"),
        tr("每个镜头是一台相机，绑定在时间轴的标记上，移动标记就是改剪辑点。声音在视频序列编辑器（{editor}）里。", editor="`Video Sequencer`"),
        tr("打开时是实时预览。渲染成片用的是 Cycles：没有合适的显卡时比较慢，可以在渲染属性里减少采样，或换成 EEVEE。"),
        tr("放进自己的文件时，用 {append} 选这个文件里的集合 {cast}、{cameras} 或 {set}。要把角色或布景单独给游戏用，选中它们再导出 glTF，材质会跟着走；FBX 带不走和颜色混合过的贴图。",
           append="`File > Append > Collection`", cast="`Cast`", cameras="`Cameras`", set="`Set`"),
    ]


def differs(made: Scene) -> list[str]:
    about = made.about
    out = [tr("成片的光由 Cycles 逐条追踪：露天的地方和应用里一样，屋顶下面、角落和离窗远的墙会比应用里暗。实时预览里，四周的光取自应用里算好的一张图，移动灯或墙以后这部分光不会跟着变。")]
    if about["set"]["finish"]["bloom"] or about["set"]["finish"]["vignette"]:
        out.append(tr("泛光和四角变暗在合成器里，叫 {bloom} 和 {corners}，泛光的形状和应用里略有不同。", bloom="`Bloom`", corners="`Corners`"))
    if about["set"]["haze"]:
        out.append(tr("雾写在材质里，节点组 {haze} 改一处，所有材质一起变。自己加的物体没有雾，要在它的材质里也接上这个节点组。", haze="`Haze`"))
    return out


def build(made: Scene, grant) -> dict[str, bytes | str | Path]:
    package = _Package(made, grant)
    with tempfile.TemporaryDirectory(prefix="scene_blender_", dir=made.store.stage) as temp:
        home, output = Path(temp), Path(temp) / "scene.blend"
        plan = package.plan()
        for path, content in package.files.items():
            (home / path).write_bytes(content.read_bytes() if isinstance(content, Path) else content)
        (home / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        try:
            blender.run(bridge_scripts() / "scene" / "blender" / "build_scene.py", [home / "plan.json", output], cwd=home, what=tr("生成 Blender 场景"), writes=[output],
                        reads=[home / path for path in package.files], store=made.store)
        except blender.BlenderError as exc:
            raise Problem(exc.status, exc.user_message, code=exc.code) from exc
        return {f"{NAME}.blend": output.read_bytes()}


# ------------------------------------------------------------------------------------------------------------- the scene
def _at(places) -> list:
    return _numbers(np.asarray(places, float) @ UP.T)


def _numbers(values) -> list:
    """Short enough to read, and far finer than anything that is seen."""
    return np.round(np.asarray(values, float), 7).tolist()


def _turns(rows) -> list:
    """[w, x, y, z] of rotations [x, y, z, w] of the scene, for what looks along its -z here and there."""
    x, y, z, w = np.atleast_2d(np.asarray(rows, float)).T * math.sqrt(0.5)
    return _numbers(one_way(np.stack([w - x, w + x, y - z, y + z], 1)))


class _Package:
    def __init__(self, made: Scene, grant):
        self.made, self.grant, self.about = made, grant, made.about
        self.fps, self.light, self.names = made.about["fps"], made.about["light"], Names(made.about["names"])
        self.files: dict[str, bytes | Path] = {}

    def name(self, group: str, row: dict[str, Any]) -> str:
        """Objects of a Blender file share one list of names, whatever they are."""
        return self.names.of("object", f"{group}/{row['id']}", row["node"])

    def plan(self) -> dict[str, Any]:
        about = self.about
        plan = {
            "title": self.names.of("scene", "scene", self.made.title), "fps": self.fps, "frames": about["frames"], "width": about["width"], "height": about["height"],
            "models": [self.model(i, row) for i, row in enumerate(about["models"])], "cast": [self.actor(row) for row in about["actors"]],
            "shots": [self.shot(row) for row in about["shots"]], "lamps": [self.lamp(row) for row in about["set"]["lights"]], "set": self.set(), "sounds": self.sounds(),
            "picture": {"exposure": CURVE, "bloom": about["set"]["finish"]["bloom"] * BLOOM, "vignette": about["set"]["finish"]["vignette"]},
            "licence": self.grant.report_line(),
        }
        about["names"] = self.names.all
        return plan

    # ---------------------------------------------------------------------------------------------- models and motions
    def model(self, i: int, row: dict[str, Any]) -> dict[str, Any]:
        self.files[f"m{i}.glb"] = self.grant.stamp_glb_bytes(plain_motions(self.made.raw[row["id"]]), asset_id=row["id"])
        return {"file": f"m{i}.glb", "clips": [{"name": self.names.of("motion", f"{row['id']}/{k}", clip["name"]), "frames": clip["seconds"] * self.fps} for k, clip in enumerate(row["clips"])]}

    def actor(self, row: dict[str, Any]) -> dict[str, Any]:
        motion, plays = row["motion"], None
        if motion:
            once = motion["seconds"] * self.fps / motion["speed"]
            left = self.about["frames"] - row["start"]
            plays = {"clip": motion["clip"], "from": row["start"], "length": motion["seconds"] * self.fps or 1.0, "speed": motion["speed"],
                     "rounds": max(1.0, left / once) if motion["loop"] and once > 0 else 1.0}
        return {"name": self.name("actor", row), "label": row["name"], "model": next(i for i, one in enumerate(self.about["models"]) if one["id"] == row["model"]),
                "at": _at(row["position"]), "turn": math.radians(row["turn"]), "scale": row["scale"], "pivot": _at(row["pivot"]), "seen": row["visible"], "plays": plays}

    # --------------------------------------------------------------------------------------------------------- sounds
    def sounds(self) -> list[dict[str, Any]]:
        """Every sound in the lowest lane of the sequencer that is free then."""
        takes, ends, out = {}, [], []
        for i, take in enumerate(self.about["takes"]):
            takes[take["id"]] = {"file": f"s{i}.wav", "take": take["node"], "seconds": take["seconds"]}
            self.files[f"s{i}.wav"] = self.made.takes[take["id"]]
        for sound in sorted(self.about["sounds"], key=lambda sound: sound["start"]):
            take, start = takes[sound["take"]], sound["start"]
            frames = max(1, math.ceil(min(sound["seconds"], take["seconds"]) * self.fps - 1e-6))
            lane = next((i for i, end in enumerate(ends) if end <= start), len(ends))
            ends[lane:lane + 1] = [start + frames]
            out.append({"file": take["file"], "take": take["take"], "name": sound["name"], "lane": lane + 1, "from": start, "frames": frames, "volume": sound["volume"], "muted": sound["muted"]})
        return out

    # -------------------------------------------------------------------------------------------------------- cameras
    def shot(self, shot: dict[str, Any]) -> dict[str, Any]:
        track, wide = self.about["camera"], self.about["width"] / self.about["height"]
        frames = frames_of(self.about["shots"], shot)
        still = lambda rows: rows[:1] if all(row == rows[0] for row in rows) else rows
        return {"name": self.name("shot", shot), "label": shot["name"], "from": shot["from"], "sensor": [shot["sensor"] * wide, shot["sensor"]], "fStop": shot["fStop"],
                "near": track["near"], "far": track["far"], "frames": frames, "moves": {
                    "place": still(_at(np.reshape(track["position"], (-1, 3))[frames])), "turn": still(_turns(np.reshape(track["rotation"], (-1, 4))[frames])),
                    "focal": still(_numbers(shot["sensor"] / 2 / np.tan(np.radians(np.array(track["fov"])[frames]) / 2))), "focus": still(_numbers(np.array(track["focus"])[frames]))}}

    # -------------------------------------------------------------------------------------------------------- the set
    def set(self) -> dict[str, Any]:
        about = self.about["set"]
        self.files |= {"set.glb": set_model(self.made.set.file("set.glb").read_bytes(), about["nodes"], self.light), "sky.hdr": self.made.set.file("sky.hdr"), "around.hdr": self.made.around}
        haze, shown = about["haze"], about["scale"] * self.light
        if haze and haze["sky"]:
            self.files["haze.hdr"] = sets.radiance(cv2.resize(sets.pixels(self.made.set.file("sky.hdr")), BLURRED, interpolation=cv2.INTER_AREA) * shown)
        return {"sky": shown, "haze": {**haze, "color": _numbers(np.array(haze["color"]) * shown)} if haze else None}

    def lamp(self, light: dict[str, Any]) -> dict[str, Any]:
        most = max(max(light["color"]), 1e-9)
        far, size = math.dist(light["at"], light["to"]) if "to" in light else 0.0, float(light.get("size") or 0)
        row = {"name": self.name("light", {"id": light["id"], "node": light["node"]}), "type": light["type"], "at": _at(light["at"]), "turn": _turns(turned(towards(light["at"], light["to"])))[0] if far else [1, 0, 0, 0],
               "color": _numbers([c / most for c in light["color"]]), "power": light["strength"] * most * self.light * {"sun": 1, "area": math.pi}.get(light["type"], 4 * math.pi),
               "shadow": light["shadow"], "size": size, "range": light.get("range")}
        if light["type"] == "sun":
            return {**row, "covers": 2 * math.atan(size / 2 / far)}
        if light["type"] == "spot":
            half = min(math.pi / 2, math.radians(light["angle"]) / 2)
            edge = math.cos(half)
            return {**row, "angle": 2 * half, "blend": (math.cos(half * (1 - SOFT_EDGE)) - edge) / (1 - edge)}
        return row


# ------------------------------------------------------------------------------------------------------------- motions
def plain_motions(raw: bytes) -> bytes:
    """The model with motions that are the same when a program goes straight from one key to the next: rotations in small steps, and
    curves as many keys. Its clips are called by their numbers, and before them comes `rest`: what they move, as it is without them."""
    doc = _load_glb(raw)
    clips, moved = doc.gltf.get("animations"), {}
    if not clips:
        return raw
    for i, clip in enumerate(clips):
        clip["name"] = str(i)
        for channel in clip["channels"]:
            path, given = channel["target"]["path"], clip["samplers"][channel["sampler"]]
            if path not in _CHANNEL_TYPES or "node" not in channel["target"]:
                continue
            moved[channel["target"]["node"], path] = None
            mode = given.get("interpolation", "LINEAR")
            if mode == "STEP" or (mode == "LINEAR" and path != "rotation"):
                continue
            times = np.ravel(_read_accessor(doc, given["input"], "SCALAR")).astype(float)
            if mode == "LINEAR":
                more, rows = finer(doc, given, times, np.asarray(_read_accessor(doc, given["output"], "VEC4"), float))
                if more is times:
                    continue
            else:
                more = np.concatenate([[times[0]], *(np.linspace(a, b, max(1, math.ceil((b - a) / SPLINE)) + 1)[1:] for a, b in zip(times, times[1:]))])
                rows = np.asarray(_sample_channel(doc, given, path, more), float)
            channel["sampler"] = straight_keys(doc, clip, path, more, rows)
    rest: dict[str, Any] = {"name": REST, "channels": [], "samplers": []}
    for node, path in moved:
        rest["channels"].append({"target": {"node": node, "path": path}, "sampler": straight_keys(doc, rest, path, np.zeros(1), _own(doc.gltf, node, path))})
    clips.insert(0, rest)
    return _dump_glb(doc)


def _own(gltf: dict[str, Any], index: int, path: str) -> np.ndarray:
    """What a node has where no motion moves it, as glTF says."""
    node = gltf["nodes"][index]
    if path != "weights":
        return np.array([node.get(path, {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}[path])], float)
    mesh = gltf["meshes"][node["mesh"]]
    return np.array(node.get("weights") or mesh.get("weights") or [0] * len(mesh["primitives"][0]["targets"]), float)
