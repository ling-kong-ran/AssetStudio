"""A scene as levels of Unreal 5.8: its models, lamps, cameras, effects and interfaces are actors, and one Level Sequence moves them all.

Only the editor can write such assets, so a delivery is what they are made from: the files of the parts, `build.json`, which has every
number as Unreal takes it, and `build_scene.py`, which makes the levels in the editor (bridges/scene/unreal).

    places    centimetres, forward right up; turns [roll, pitch, yaw] in degrees; times in frames of `fps`, which may lie between two

Light. The picture is taken with the exposure of the scene and nothing that adapts, so lux, candela and cd/m2 are those of the app.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ... import materials_apart, unreal_materials
from ...engine_place import NAME, ImportWith, Shared, as_part, bridge_scripts
from ...i18n import tr
from ...ui_design import engines as ui_engines
from ...ui_design.engines import unreal as interfaces
from ...vfx import native
from ...workflow.edits import read_glb_bytes, write_glb_bytes
from .. import sets
from ..sky import mean_light
from . import unreal_models
from .manifest import FAR, NEAR, Names, Scene
from .places import around, axes, frames_of, reach, towards

PLAYS = frozenset({"effects", "interfaces"})
FOLDER = "AssetStudioAssets/{name}"
OPENS = "Scene.uproject"
SCRIPT, PLAN = "build_scene.py", "build.json"
BUILT = "/Game/" + FOLDER  # where the editor puts what it makes
SCENE = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]], float)  # x y z of the scene as forward, right and up
FILE = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)  # how the importer lays the axes of a model file
TICKS = 24000  # parts of a second in which the time line reckons, which hold a frame of every usual speed
SOFT_EDGE = 0.3  # share of the half angle of a spot over which it fades (SOFT_EDGE in src/scene/picture/lights.ts)
CONTACT = 160.0  # centimetres around a place in which things keep light from it
LONGEST_SHADOW = 15000.0  # centimetres
CLEAR = "r.Translucent.UsesRectLights"
# The devices for which a new project of Unreal is set up. Its shadows are not drawn by older ones.
DEVICES = ("[/Script/WindowsTargetPlatform.WindowsTargetSettings]", "DefaultGraphicsRHI=DefaultGraphicsRHI_DX12", "-D3D12TargetedShaderFormats=PCD3D_SM5", "+D3D12TargetedShaderFormats=PCD3D_SM6", "",
           "[/Script/LinuxTargetPlatform.LinuxTargetSettings]", "-TargetedRHIs=SF_VULKAN_SM5", "+TargetedRHIs=SF_VULKAN_SM6", "",
           "[/Script/MacTargetPlatform.MacTargetSettings]", "-TargetedRHIs=SF_METAL_SM5", "+TargetedRHIs=SF_METAL_SM6", "")
# The curve of the app drawn with the numbers of Unreal's: greys agree to 1 of 255, saturated colours to 9.
CURVE = {"film_slope": 0.8381, "film_toe": 0.5672, "film_shoulder": 0.4149, "film_black_clip": 0.0, "film_white_clip": 0.0067, "color_gain": [1, 1, 1, 1.1407],
         "blue_correction": 0.0, "expand_gamut": 0.0}
BLOOM = 0.24  # share of the light that bloom 1 spreads (BLOOM in src/scene/picture/finish.ts)
RINGS = (0.4, 0.24, 0.144, 0.0864, 0.0518, 0.0778)  # how the app deals it out over pictures that halve
WIDTHS = (3.3, 9.2, 18.3, 36.6, 73.2, 146.0)  # how far each of them reaches, in hundredths of the height
HAZE_HEIGHT, HAZE_LOWEST = 32, 0.01  # rows of the picture that a haze takes its colour from, and the lowest direction in it


def shared(made: Scene) -> list[Shared]:
    return [native.shared_player("unreal")] if made.effects or made.documents else []


def build(made: Scene, grant) -> dict[str, bytes | str | Path]:
    return _Package(made, grant).all()


def check_editor(made: Scene) -> None:
    """Refuses an editor that cannot load the plugin as it comes, when the scene needs the plugin."""
    if shared(made):
        native.check_plays_in_unreal(made.store)


def import_with(made: Scene) -> ImportWith:
    """Has the editor build the levels, and says which assets are for people to complete."""
    def run(run_script, destination, receipt):
        rows = run_script(Path(receipt["path"]) / SCRIPT, {"destination": destination, "before": [row["path"] for row in receipt["assets"]]})["assets"]
        filled = {f"{destination}/Interfaces/{row['node']}/{path}.{path.rpartition('/')[2]}" for row in made.about["documents"] for path in interfaces.for_the_game(made.documents[row["id"]])}
        return [{**row, "filled": True} if row["path"] in filled else row for row in rows]

    return run


def project(made: Scene) -> dict[str, str]:
    """What makes a project of its own out of it. `{scene}`: the folder of the scene."""
    level = f"{BUILT}/{NAME}.{NAME}"
    plugins = [{"Name": name, "Enabled": True, "TargetAllowList": ["Editor"]} for name in ("PythonScriptPlugin", "SequencerScripting")]
    return {
        OPENS: json.dumps({"FileVersion": 3, "EngineAssociation": "5.8", "Category": "", "Description": made.title.replace("{", "(").replace("}", ")"), "Plugins": plugins}, ensure_ascii=False, indent=1),
        "Config/DefaultEngine.ini": "\n".join([
            "[/Script/EngineSettings.GameMapsSettings]", f"EditorStartupMap={level}", f"GameDefaultMap={level}", "",
            "[/Script/Engine.RendererSettings]", "r.AllowStaticLighting=False", "r.DynamicGlobalIlluminationMethod=0", "r.ReflectionMethod=0", "r.Shadow.Virtual.Enable=1", "r.DefaultFeature.MotionBlur=False", f"{CLEAR}=1", "",
            *DEVICES]),
        "Config/DefaultGame.ini": "\n".join(["[/Script/UnrealEd.ProjectPackagingSettings]", f'+MapsToCook=(FilePath="{BUILT}/{NAME}")', ""]),
        "Content/Python/init_unreal.py": (bridge_scripts() / "scene" / "unreal" / "first_open.py").read_text(encoding="utf-8").replace("<script>", f"{{scene}}/{SCRIPT}"),
    }


def usage(made: Scene) -> list[str]:
    level, sequence, set_ = f"`{NAME}`", f"`{NAME}_Sequence`", f"`{NAME}_Set`"
    return [
        tr("Unreal Engine 5.8 · 打开关卡 {level} 就能看到整个场景：模型、灯光、天空、相机、特效和界面都是独立的 Actor，在大纲里按类别放在文件夹中。", level=level),
        tr("下载的是工程时，第一次打开会自动建好关卡，需要等一会儿。下载的是资源包时，关闭编辑器，解到工程根目录，在插件里启用 {python} 和 {sequencer}，再用 {menu} 选 {script}。",
           python="`Python Editor Script Plugin`", sequencer="`Sequencer Scripting`", menu="`Tools > Execute Python Script`", script=f"`{FOLDER}/{SCRIPT}`"),
        tr("双击 {sequence} 打开时间轴：动作、特效、声音、镜头和界面各有一条轨道，可以拖动、移动和修改。", sequence=sequence),
        tr("运行时时间轴会自己开始。想由游戏来开始，选中 {sequence}，关掉 {auto}，再调用它的 {play}；播完会发出 {finished}。", sequence=sequence, auto="`Auto Play`", play="`Sequence Player → Play`",
           finished="`On Finished`"),
        tr("放进自己的关卡时，在 {levels} 窗口里把 {level} 加为子关卡，得到角色、特效、镜头和时间轴；要连天空、灯光和地面一起用，再加上 {set}。", levels="`Window > Levels`", level=level, set=set_),
        tr("每个 Actor 都有和它同名的标签，蓝图里可以用 {call} 找到它。", call="`Get All Actors With Tag`"),
        *(native.compile_notes() if made.effects or made.documents else []),
    ]


def differs(made: Scene) -> list[str]:
    about = made.about
    out = [tr("天空、地面和墙壁反射过来的光已经在应用里算好，放在 {file} 里，场景里的后期处理因此关掉了 Lumen。在 Unreal 里移动灯、墙或屋顶后，这部分光不会跟着变；需要时在 {volume} 里打开 Lumen，再把 {light} 调暗。",
              file="`set/around.hdr`", volume="`Finish`", light="`Around`")]
    if about["set"]["finish"]["vignette"]:
        out.append(tr("画面四角变暗的范围在 Unreal 里是圆形，在应用里随画面变宽；四个角一样暗，上下边会略亮，左右边会略暗。"))
    if any(light["type"] == "area" for light in about["set"]["lights"]):
        out.append(tr("面光只有在项目设置里打开 {setting} 以后才照亮半透明的表面，包括地面渐隐的边缘。下载的工程已经打开。", setting=f"`{CLEAR}`"))
    if about["effects"]:
        out.append(tr("特效的烟雾由最强的太阳照亮，但在 Unreal 里接受不到别的东西投下的影子。"))
    if any(design["shakes"] for design in about["designs"]):
        out.append(tr("特效带来的镜头震动只在游戏运行时出现，在编辑器里拖动时间时看不到。"))
    return out


# --------------------------------------------------------------------------------------------------------- geometry
def _turned(rows: np.ndarray) -> np.ndarray:
    """[roll, pitch, yaw] of [..., 3, 3], whose columns are where forward, right and up go."""
    forward, right, up = np.moveaxis(rows, -1, 0)
    yaw, pitch = np.arctan2(forward[..., 1], forward[..., 0]), np.arctan2(forward[..., 2], np.hypot(forward[..., 0], forward[..., 1]))
    level = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], -1)
    return np.degrees(np.stack([np.arctan2((up * level).sum(-1), (right * level).sum(-1)), pitch, yaw], -1))


def _at(places) -> np.ndarray:
    return np.asarray(places, float) @ SCENE.T * 100


def _looks(rows: np.ndarray) -> np.ndarray:
    """The turn of what looks along its -z in the scene, as cameras and lamps do."""
    side, up, back = np.moveaxis(rows, -1, 0)
    return _turned(SCENE @ np.stack([-back, side, up], -1))


def _numbers(values) -> list:
    """Short enough to read, and far finer than anything that is seen."""
    return np.round(np.asarray(values, float), 6).tolist()


def _color(linear) -> tuple[list[float], float]:
    """A colour with no part above 1, and what is left of its light."""
    most = max(max(linear), 1e-9)
    return _numbers([c / most for c in linear]), most


# ------------------------------------------------------------------------------------------------------------- the scene
class _Package:
    def __init__(self, made: Scene, grant):
        self.made, self.grant, self.about = made, grant, made.about
        self.fps, self.light = made.about["fps"], made.about["light"]
        self.files: dict[str, bytes | str | Path] = {}
        self.names = Names(self.about["names"])
        self.holds: dict[tuple, dict[str, Any]] = {}
        holding = {held["actor"] for one in self.about["effects"] for held in filter(None, (one["hold"], *one["points"])) if held["bone"]}
        self.held = {row["model"] for row in self.about["actors"] if row["id"] in holding}  # models with something at one of their nodes
        self.stretch: dict[str, list[float]] = {}  # of the clips of each model
        self.mirrored: dict[str, dict[str, np.ndarray]] = {}  # the bones of each model whose axes go the other way than those of the file

    def frame(self, seconds: float) -> float:
        return seconds * self.fps

    def all(self) -> dict[str, bytes | str | Path]:
        about = self.about
        plan = {
            "fps": self.fps, "frames": about["frames"], "ticks": self.fps * math.ceil(TICKS / self.fps),
            "models": [self.model(row) for row in about["models"]], "cast": [self.actor(row) for row in about["actors"]],
            "effects": [self.effect(row) for row in about["effects"]], "holds": list(self.holds.values()), **self.sounds(), "screens": self.screens(),
            "shots": [self.shot(row) for row in about["shots"]], "set": self.set(), "lamps": [self.lamp(light) for light in about["set"]["lights"]], "picture": self.picture(),
        }
        self.files[PLAN] = json.dumps(plan, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        self.files[SCRIPT] = bridge_scripts() / "scene" / "unreal" / SCRIPT
        self.files[unreal_materials.SCRIPT] = unreal_materials.script()
        about["names"] = self.names.all
        return self.files

    # ---------------------------------------------------------------------------------------------- models and motions
    def model(self, row: dict[str, Any]) -> dict[str, Any]:
        moves = row["bones"] or bool(row["clips"]) or row["id"] in self.held
        doc = unreal_materials.readable(unreal_materials.laid_out(read_glb_bytes(self.made.raw[row["id"]])), row["name"])
        self.made.notes.extend(materials_apart.differences(doc.gltf, row["name"], "Unreal", unreal_materials.KNOWN))
        made = unreal_models.model(write_glb_bytes(doc), moves, row["clips"], self.light)
        file = f"models/{row['node']}.glb"
        self.files[file] = self.grant.stamp_glb_bytes(made.raw, asset_id=row["id"])
        self.stretch[row["id"]], self.mirrored[row["id"]] = made.stretch, made.mirrored  # none of a model that is a still mesh
        if made.leans:
            self.made.notes.append(tr("模型 {name} 里有部件跟着被拉长或压扁的部件一起转动。Unreal 的骨骼不能让部件歪斜，动起来以后这些部件的形状会和应用里不完全一样。", name=row["name"]))
        return {"file": file, "name": row["node"], "skeleton": moves, "rate": made.rate, "clips": made.clips, "complete": made.complete}

    def actor(self, row: dict[str, Any]) -> dict[str, Any]:
        index = next(i for i, one in enumerate(self.about["models"]) if one["id"] == row["model"])
        turn = around(row["turn"])
        at = np.array(row["position"]) - row["scale"] * turn @ np.array(row["pivot"], float)
        return {"name": row["node"], "model": index, "at": _numbers(_at(at)), "turn": _numbers(_turned(SCENE @ turn @ FILE)), "scale": row["scale"], "seen": row["visible"],
                "plays": self.plays(row, self.stretch[row["model"]])}

    def plays(self, row: dict[str, Any], stretch: list[float]) -> list[dict[str, Any]]:
        """What the actor does one after the other: `rate` seconds of its clip in a second, from `offset` seconds on."""
        motion, last = row["motion"], self.about["frames"]
        if not motion:
            return [{"clip": 0, "from": 0, "to": last, "rate": 0.0, "offset": 0.0}] if stretch else []
        start, by = min(row["start"], last), stretch[motion["clip"]]
        ends = last if motion["loop"] or not motion["seconds"] else min(last, start + self.frame(motion["seconds"] / motion["speed"]))
        begins = [start]
        if motion["loop"] and motion["seconds"] and last - start <= self.frame(motion["seconds"] * by) * 1.01:
            # However fast it runs, Unreal takes a clip round again only in a section that is longer than the clip.
            once = self.frame(motion["seconds"] / motion["speed"])
            begins = [start + once * i for i in range(max(1, math.ceil((last - start) / once - 1e-6)))]
        rows = [(0, start, 0.0, 0.0), *((a, b, motion["speed"] * by, 0.0) for a, b in zip(begins, [*begins[1:], ends])), (ends, last, 0.0, motion["seconds"] * by)]
        return [{"clip": motion["clip"], "from": a, "to": b, "rate": rate, "offset": offset} for a, b, rate, offset in rows if b > a]

    def hold(self, held: dict[str, Any]) -> str:
        """The name of the marker that is where something is held."""
        actor = next(row for row in self.about["actors"] if row["id"] == held["actor"])
        bone, offset = held["bone"], tuple(map(float, held["offset"]))
        if (actor["id"], bone, offset) not in self.holds:
            title = self.names.of("hold", json.dumps([actor["id"], bone, offset]), f"{actor['node']} {bone or 'Whole'}")
            aside = np.array(offset) * self.mirrored[actor["model"]].get(bone, 1)
            # The axes of a bone are those of the file, the axes of the whole actor too: it stands turned by a quarter.
            grip = {"grip": self.names.of("grip", json.dumps([actor["id"], bone]), f"{actor['node']} {bone} Bone"), "bone": unreal_models.bone_name(bone)} if bone else {"bone": None}
            self.holds[actor["id"], bone, offset] = {"name": title, "actor": actor["node"], **grip, "offset": _numbers(FILE @ aside * 100), "pivot": _numbers(FILE @ np.array(actor["pivot"], float) * 100)}
        return self.holds[actor["id"], bone, offset]["name"]

    # -------------------------------------------------------------------------------------------------------- effects
    def effect(self, row: dict[str, Any]) -> dict[str, Any]:
        design = next(one for one in self.about["designs"] if one["id"] == row["design"])
        folder = f"effects/{design['node']}"
        file = f"{folder}/{design['node']}{native.ENTRY['unreal']}"
        if file not in self.files:
            files = native.delivery(self.made.effects[design["id"]], "unreal", self.grant)
            files.pop("README.txt")
            files = {(NAME + native.ENTRY["unreal"] if path.endswith(native.ENTRY["unreal"]) else path): content for path, content in files.items()}
            self.files |= as_part("unreal", files, design["node"], ("vfx", design["id"]), ("scene", self.made.ident), folder)
        last = self.about["frames"]
        # A frame more than all of it, so that nothing of its last moment stays.
        seconds = max((last - row["start"]) / self.fps, 1 / self.fps) if design["endless"] else design["seconds"] + 1 / self.fps
        return {"name": row["node"], "file": file, "design": design["node"], "at": _numbers(_at(row["position"])), "turn": [0, 0, -row["turn"]], "scale": row["scale"], "intensity": float(row["intensity"]),
                "quality": row["quality"], "around": _numbers(self.smoke_light()), "shakes": design["shakes"], "hold": self.hold(row["hold"]) if row["hold"] else None,
                "points": {one["point"]: self.hold(one) for one in row["points"]}, "from": row["start"], "to": min(last, row["start"] + self.frame(seconds)), "seconds": seconds}

    def smoke_light(self) -> np.ndarray:
        """What a cloud catches from all around, as bright as it is in the picture."""
        return mean_light(sets.pixels(self.made.around))

    # --------------------------------------------------------------------------------------------------------- sounds
    def sounds(self) -> dict[str, Any]:
        takes = {row["id"]: row for row in self.about["takes"]}
        for take in takes.values():
            self.files[f"sounds/{take['node']}.wav"] = self.made.takes[take["id"]]
        voices: dict[str, list[dict[str, Any]]] = {}
        for clip in sorted(self.about["sounds"], key=lambda clip: clip["start"]):
            voices.setdefault(clip["node"], []).append({
                "take": takes[clip["take"]]["node"], "from": clip["start"], "to": min(self.about["frames"], clip["start"] + self.frame(clip["seconds"])), "volume": clip["volume"], "muted": clip["muted"]})
        return {"takes": [{"name": take["node"], "file": f"sounds/{take['node']}.wav", "loop": take["loop"]} for take in takes.values()],
                "voices": [{"name": name, "clips": clips} for name, clips in voices.items()]}

    # -------------------------------------------------------------------------------------------------------- cameras
    def shot(self, shot: dict[str, Any]) -> dict[str, Any]:
        track, width, height = self.about["camera"], self.about["width"], self.about["height"]
        frames = frames_of(self.about["shots"], shot)
        turns = _looks(axes(np.reshape(track["rotation"], (-1, 4))[frames]))
        moves = np.concatenate([_at(np.reshape(track["position"], (-1, 3))[frames]), np.degrees(np.unwrap(np.radians(turns), axis=0))], 1)
        still = lambda rows: rows[:1] if (rows == rows[0]).all() else rows
        focal = shot["sensor"] / 2 / np.tan(np.radians(np.array(track["fov"])[frames]) / 2)
        return {"name": shot["node"], "from": shot["from"], "to": shot["to"], "sensor": [shot["sensor"] * width / height, shot["sensor"]], "fStop": shot["fStop"], "near": NEAR * 100,
                "moves": _numbers(still(moves)), "focal": _numbers(still(focal)), "focus": _numbers(still(np.array(track["focus"])[frames] * 100))}

    # ----------------------------------------------------------------------------------------------------- interfaces
    def screens(self) -> list[dict[str, Any]]:
        places = {}
        for document in self.about["documents"]:
            part, folder = self.made.documents[document["id"]], f"interfaces/{document['node']}"
            self.files |= as_part("unreal", ui_engines.delivery(part, self.grant), document["node"], ("ui", part.ident), ("scene", self.made.ident), folder)
            places |= {(document["id"], screen["id"]): (document["node"], f"{folder}/{interfaces.FILE}", screen["path"]) for screen in part.screens}
        out = []
        for order, row in enumerate(self.about["interfaces"], 1):
            name, file, screen = places[row["document"], row["screen"]]
            out.append({"name": row["node"], "document": name, "file": file, "screen": screen, "from": row["from"], "to": row["to"], "order": order})
        return out

    # -------------------------------------------------------------------------------------------------------- the set
    def set(self) -> dict[str, Any]:
        about = self.about["set"]
        raw = write_glb_bytes(unreal_materials.laid_out(read_glb_bytes(self.made.set.file("set.glb").read_bytes())))
        self.files["set/set.glb"], rows = unreal_models.parts_of_set(raw, about["nodes"], self.light)
        self.files["set/sky.hdr"], self.files["set/around.hdr"] = self.made.set.file("sky.hdr"), self.made.around
        parts = []
        for said, places, turns, sizes in rows:
            stands = np.concatenate([_at(places), _turned(SCENE @ axes(turns) @ FILE), sizes[:, [0, 2, 1]]], 1)
            parts.append({"name": said["name"], "shadow": said["shadow"], "stands": _numbers(stands)})
        haze = about["haze"]
        if haze and haze["sky"]:
            self.files["set/haze.hdr"] = self.haze()
        return {"parts": parts, "sky": about["scale"], "around": 1 / self.light, "haze": {
            # Unreal thins by 2 ^ -height, and writes both numbers for a kilometre and a tenth.
            "density": haze["density"] * 10 / math.log(2) ** 2, "falloff": haze["falloff"] * 10 / math.log(2), "sky": bool(haze["sky"]), "light": _numbers([c * about["scale"] for c in haze["color"]]),
            "strength": about["scale"], "until": FAR * 100} if haze else None}

    def haze(self) -> bytes:
        """The sky as a haze takes its colour from it (hazeAt in src/scene/picture/surface.ts): coarse, and never from below the horizon."""
        small = cv2.resize(sets.pixels(self.made.set.file("sky.hdr")), (2 * HAZE_HEIGHT, HAZE_HEIGHT), interpolation=cv2.INTER_AREA)
        lowest = (np.pi / 2 - math.asin(HAZE_LOWEST)) / np.pi * HAZE_HEIGHT - 0.5
        row = min(int(lowest), HAZE_HEIGHT - 2)
        edge = small[row] + (small[row + 1] - small[row]) * (lowest - row)
        return sets.radiance(np.concatenate([small[:row + 1], np.repeat(edge[None], HAZE_HEIGHT - row - 1, 0)]))

    def lamp(self, light: dict[str, Any]) -> dict[str, Any]:
        color, most = _color(light["color"])
        far, size = math.dist(light["at"], light["to"]) if "to" in light else 0.0, float(light.get("size") or 0)
        row = {"name": light["node"], "type": light["type"], "at": _numbers(_at(light["at"])), "turn": _numbers(_looks(towards(light["at"], light["to"]))) if far else [0, 0, 0],
               # Unreal spreads twice the candelas it is given over the face of an area lamp.
               "color": color, "strength": light["strength"] * most * (0.5 if light["type"] == "area" else 1), "shadow": light["shadow"], "size": size * 100}
        if light["type"] == "sun":
            widest = max(math.dist((0, 0, 0), corner) for corner in self.about["set"]["bounds"])
            return {**row, "covers": math.degrees(2 * math.atan(size / 2 / far)), "shadows": min(LONGEST_SHADOW, 200 * widest)}
        row["reach"] = reach(light, self.light) * 100
        if light["type"] == "spot":
            # Unreal squares the way from the edge to the middle. Half as bright at the same angle as in the app.
            half = min(math.pi / 2, math.radians(light["angle"]) / 2)
            edge, inside = math.cos(half), math.cos(half * (1 - SOFT_EDGE))
            row |= {"outer": math.degrees(half), "inner": math.degrees(math.acos(min(1.0, edge + (inside - edge) * math.sqrt(0.5))))}
        return row

    def picture(self) -> dict[str, Any]:
        """The numbers of the Post Process Volume, by their names there."""
        finish, wide = self.about["set"]["finish"], self.about["width"] / self.about["height"]
        bloom = finish["bloom"] * BLOOM
        return {
            **CURVE, "auto_exposure_bias": math.log2(self.light), "auto_exposure_apply_physical_camera_exposure": False, "motion_blur_amount": 0.0, "lens_flare_intensity": 0.0,
            "scene_fringe_intensity": 0.0, "ambient_occlusion_intensity": 1.0, "ambient_occlusion_power": 1.0, "ambient_occlusion_radius": CONTACT, "vignette_intensity": math.sqrt(finish["vignette"] / 2),
            # What is spread is taken from the picture, and every ring gives a sixth of its number.
            "scene_color_tint": [1 - bloom, 1 - bloom, 1 - bloom, 1], "bloom_intensity": bloom * len(RINGS), "bloom_threshold": -1.0, "bloom_size_scale": 1.0,
            **{f"bloom{i}_tint": [share, share, share, 1] for i, share in enumerate(RINGS, 1)}, **{f"bloom{i}_size": width / wide for i, width in enumerate(WIDTHS, 1)},
        }
