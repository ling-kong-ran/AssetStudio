"""A scene as scenes of Godot 4.8: its models, lamps, cameras, effects, sounds and interfaces are nodes of their own, and one
AnimationPlayer moves them all.

Light. A lamp of `energy` 1 gives a white surface that faces it the light 1, where a lux gives it 1 / pi, so
energy = strength * light / pi, and the numbers before the tone curve are those of the app. The few things Godot has no node or
track for are in the scripts of bridges/scene/godot.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from ... import godot_materials, materials_apart
from ...editor_versions import series_of
from ...engine_place import NAME, Shared, as_part, bridge_scripts, godot_uid
from ...i18n import tr
from ...store import Problem
from ...ui_design import engines as ui_engines
from ...ui_design.engines.godot_scene import File, Item, Made, Raw, name, path, resource, scene
from ...vfx import native
from ...workflow.edits import read_glb_bytes, write_glb_bytes
from .. import sets
from .godot_motions import STANDING, bone_name, clip_names, library, one_name_each
from .manifest import Names, Scene
from .places import around, axes, frames_of, reach, set_model, towards

PLAYS = frozenset({"effects", "interfaces"})
FOLDER = "assetstudio_scenes/{name}"
OPENS = "project.godot"
OLDEST = (4, 8)  # scenes are written as this version does
ADDON = "addons/assetstudio_scene"
RENDERER = "forward_plus"  # what Godot takes where a project names none
ANIMATION = "scene"  # on the AnimationPlayer `Timeline`; studio_scene.gd plays it
PLAYABLE = "game/playable.tscn"  # instances the same scene with its timeline stopped
BEFORE, IN_STEP, AFTER_BONES, AFTER_HOLDS = -1, 1, 2, 3  # process_priority: the time line, 0 the motions, studio_scene.gd, what is held by bones, effects that look where it is
SILENT = -80.0  # dB
CURVE = 1.8 * 0.6  # Godot multiplies light by 1.8 before the curve that the app divides it by 0.6 before
WHITE = 16.0  # light that becomes white, far above what the curve lets through
RINGS = (0.4, 0.24, 0.144, 0.0864, 0.0518, 0.0778)  # how the bloom of the app is dealt out over pictures that halve, the first one RING lines high
RING = 288
BLOOM = 0.24  # share of the light that bloom 1 spreads (BLOOM in src/scene/picture/finish.ts)
SOFT_EDGE = 0.3  # share of the half angle of a spot over which it fades (SOFT_EDGE in src/scene/picture/lights.ts)
EARLY = 1e-4  # seconds by which something begins before its frame, so that it has begun at the frame however its time is rounded
IN_SCENE = "in_scene"  # the library of the clips as the scene plays them, beside those of the model as they are
SAMPLES = 120  # poses a second that Godot reads from a motion, the most it takes: they meet every key of motions with 24, 30, 40 or 60
CONTACT = 1.6  # metres around a place in which things keep light from it
KEEPS, CATCHES = (1.0, 0.595, 0.177), (1.0, 2 / 3, 0.25)  # of each degree of the light from all around: what Godot's matt surfaces get, and what they should
PEAK = 4.0  # times the mean of that light that a place may shine: Godot looks 32 times into it, and sees too much of a small bright one or nothing
ROUNDS = 3  # in which the light is dealt out anew, because no place can shine less than nothing


def _setting(folder: Path, name: str) -> str:
    """What a project says about itself, as project.godot has it, or "" where it says nothing."""
    found = re.search(rf"^{re.escape(name)}=(.*)$", (folder / OPENS).read_text(encoding="utf-8", errors="replace"), re.M)
    return found[1] if found else ""


def check_project(store, folder: Path) -> None:
    """Godot writes into a project which version saved it last. An older one cannot open the scene."""
    for version in re.findall(r'"(\d+\.\d+)"', _setting(folder, "config/features")):
        if series_of(version) < OLDEST:
            raise Problem(422, tr("场景需要 Godot {oldest} 或更新的版本，这个工程是 {version} 的。请先用新版本打开并保存一次工程。", oldest="%d.%d" % OLDEST, version=version), code="GODOT_VERSION")


def shared(made: Scene) -> list[Shared]:
    root = bridge_scripts() / "scene" / "godot"
    return [Shared(ADDON, {file.name: file for file in [*sorted(root.iterdir()), *godot_materials.files()] if file.suffix in (".gd", ".gdshader", ".gdshaderinc")}),
            *([native.shared_player("godot")] if made.effects else []), *({part.shared.folder: part.shared for part in made.documents.values() if part.shared}.values())]


def build(made: Scene, grant) -> dict[str, bytes | str | Path]:
    return _Package(made, grant).all()


def usage(made: Scene) -> list[str]:
    play = []
    if controls := made.about.get("controls"):
        play.append(tr("运行 {path} 可操控角色。移动按键按前、后、左、右排列为 {keys}。场景根节点元数据 assetstudio_controls 保存键位和角色绑定。",
                       path=f"`{PLAYABLE}`", keys=" · ".join(controls["keys"][way] for way in ("forward", "backward", "left", "right"))))
        if len(controls["players"]) > 1:
            play.append(tr("按 Tab 切换角色，也可以调用 select_player(actor_id) 指定要操控的角色。"))
        for player in controls["players"]:
            if player["actions"]:
                play.append(tr("角色 {actor} 的动作键为 {keys}。", actor=player["actorId"], keys=" · ".join(one["key"] for one in player["actions"])))
    return [*play,
        tr("Godot 4.8 以上，Forward+ 渲染器 · 打开 {scene} 就能看到整个场景：模型、灯光、天空、相机、特效和界面都是独立的节点。", scene=f"`{NAME}.tscn`"),
        tr("选中节点 {timeline}，打开动画面板里的 {animation}，就能拖动时间：动作、特效、声音、镜头和界面各有一条轨道，可以移动和修改。", timeline="`Timeline`", animation=f"`{ANIMATION}`"),
        tr("放进自己的关卡时，实例化这个场景，再调用 {play}；播完会发出 {finished}，{stop} 会收起它的镜头、特效、声音和界面。要用关卡自己的天空和灯光，关掉根节点的 {set}。",
           play="`play()`", finished="`finished`", stop="`stop()`", set="`With Set`"),
        tr("想让别的东西跟着骨骼，给角色加一个节点，挂上脚本 {hold}，选好模型和骨骼，再把东西放到它下面。", hold=f"`{ADDON}/studio_hold.gd`"),
        f"```gdscript\n@onready var scene: StudioScene = $Scene  # {NAME}.tscn\n\nfunc start() -> void:\n\tscene.play()\n\tawait scene.finished\n\tscene.stop()\n```",
    ]


def differs(made: Scene) -> list[str]:
    haze, out = made.about["set"]["haze"], []
    if haze and haze["falloff"]:
        out.append(tr("Godot 自带的雾高处和低处一样浓，这里按镜头的平均高度取浓度，高处和低处会和应用里略有不同。"))
    if haze and haze["sky"]:
        out.append(tr("Godot 自带的雾只有一个颜色，这里取天边一圈的平均值，迎着光的方向会和应用里略有不同。"))
    out.append(tr("天空、地面和墙壁反射过来的光已经在应用里算好，放在 {file} 里。在 Godot 里移动灯、墙或屋顶后，这部分光不会跟着变；需要时可以打开环境里的 SDFGI，或自己烘焙光照。", file="`set/around.hdr`"))
    out.append(tr("屋顶下面和角落里照不到天空的地方，在这里会比应用里略亮。"))
    if any(design["shakes"] for design in made.about["designs"]):
        out.append(tr("特效带来的镜头震动只在游戏运行时出现，在编辑器里拖动时间时看不到。"))
    if made.project and (used := _setting(made.project, "renderer/rendering_method").strip('"') or RENDERER) != RENDERER:
        out.append(tr("这个工程用的渲染器是 {used}，场景是按 {needed} 做的，灯光、雾和特效会和应用里不同，有的看不到。可以在 {place} 里换。", used=f"`{used}`", needed=f"`{RENDERER}`",
                      place="`Project Settings › Rendering › Renderer`"))
    return out


def project(made: Scene) -> dict[str, str]:
    """What makes a project of its own out of it. `{scene}`: the folder of the scene."""
    width, height = made.about["width"], made.about["height"]
    shown = min(1.0, 1280 / width, 720 / height)
    playable = bool(made.about.get("controls"))
    entry = PLAYABLE if playable else f"{NAME}.tscn"
    return {
        "project.godot": "\n".join([
            "config_version=5", "", "[application]", "", f"config/name={json.dumps(made.title, ensure_ascii=False)}", 'run/main_scene="res://main.tscn"',
            'config/features=PackedStringArray("4.8", "Forward Plus")', "", "[display]", "", f"window/size/viewport_width={width}", f"window/size/viewport_height={height}",
            f"window/size/window_width_override={round(width * shown)}", f"window/size/window_height_override={round(height * shown)}",
            'window/stretch/mode="canvas_items"', "", "[rendering]", "", "anti_aliasing/quality/msaa_3d=2", "anti_aliasing/quality/use_debanding=true",
            "textures/default_filters/anisotropic_filtering_level=3", "lights_and_shadows/directional_shadow/soft_shadow_filter_quality=3",
            "lights_and_shadows/positional_shadow/soft_shadow_filter_quality=3", ""]),
        "main.tscn": "\n".join([
            "[gd_scene format=3]", "", f'[ext_resource type="PackedScene" path="{{scene}}/{entry}" id="1"]', "", '[node name="Main" type="Node"]', "",
            '[node name="Scene" parent="." instance=ExtResource("1")]', *([] if playable else ["auto_play = true"]), ""]),
    }


# --------------------------------------------------------------------------------------------------------- geometry
def _number(value: float) -> Raw:
    text = f"{float(value):.8g}"
    return Raw(text if set(text) & set(".e") else text + ".0")  # a key without a point is a whole number, and so is all between two of them


def _floats(values) -> Raw:
    return Raw(f"PackedFloat32Array({', '.join(map(_number, np.ravel(values)))})")


def _place(axes: np.ndarray, at) -> Raw:
    """A Transform3D: the rows of the matrix whose columns are the axes, then the place."""
    return Raw(f"Transform3D({', '.join(map(_number, [*np.ravel(axes), *at]))})")


def _written(linear: float) -> float:
    return linear * 12.92 if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def _color(linear) -> tuple[Raw, float]:
    """A colour as Godot takes one, no part above 1, and what is left of its light."""
    most = max(max(linear), 1e-9)
    return Raw(f"Color({', '.join(_number(_written(c / most)) for c in linear)}, 1)"), most


# ------------------------------------------------------------------------------------------------------------- tracks
class _Tracks:
    """The tracks of one animation."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, kind: str, at: str, keys: Any, *, enabled: bool = True, **more: Any) -> None:
        self.rows.append({"type": kind, "imported": False, "enabled": enabled, "path": path(at), "interp": 1, "loop_wrap": False, "keys": keys, **more})

    def steps(self, at: str, keys: dict[float, Any]) -> None:
        """A value that changes at once at these seconds."""
        self._values(at, _early(keys), 1)

    def values(self, at: str, keys: dict[float, float]) -> None:
        self._values(at, {time: _number(value) for time, value in keys.items()}, 0)

    def _values(self, at: str, keys: dict[float, Any], update: int) -> None:
        self.add("value", at, {"times": _floats(list(keys)), "transitions": _floats([1] * len(keys)), "update": update, "values": list(keys.values())})

    def clips(self, at: str, keys: dict[float, str]) -> None:
        """Clips that another player plays from these seconds on."""
        names = ", ".join(json.dumps(one, ensure_ascii=False) for one in keys.values())
        self.add("animation", at, {"clips": Raw(f"PackedStringArray({names})"), "times": _floats(list(_early(keys)))})

    def animation(self, seconds: float, step: float) -> Made:
        tracks = {f"tracks/{i}/{key}": value for i, row in enumerate(self.rows) for key, value in row.items()}
        return Made("Animation", {"length": _number(seconds), "step": Raw(repr(step)), **tracks})


def _early(keys: dict[float, Any]) -> dict[float, Any]:
    return {max(0.0, time - EARLY): value for time, value in keys.items()}


def _library(animations: dict[str, Made]) -> Made:
    return Made("AnimationLibrary", {"_data": {name(key): one for key, one in animations.items()}})


# ------------------------------------------------------------------------------------------------------------- the scene
class _Package:
    def __init__(self, made: Scene, grant):
        self.made, self.grant, self.about = made, grant, made.about
        self.fps, self.length = made.about["fps"], made.about["frames"] / made.about["fps"]
        self.files: dict[str, bytes | str | Path] = {}
        self.tracks, self.names = _Tracks(), Names(self.about["names"])
        self.models = {row["id"]: row for row in self.about["models"]}
        self.places: dict[str, str] = {}  # the files of the models
        self.original_clips: dict[str, list[str]] = {}
        self.holds: dict[str, dict[tuple, Item]] = {}  # by actor: what goes along with it

    def seconds(self, frame: float) -> float:
        return frame / self.fps

    def all(self) -> dict[str, bytes | str | Path]:
        root = Item("Node3D", self.names.of("scene", "scene", self.made.title), {"process_priority": IN_STEP, "script": self.script("studio_scene")})
        for row in self.about["effects"]:  # every actor knows then what goes along with it
            for held in filter(None, (row["hold"], *row["points"])):
                self.hold(held)
        root.children = [part for part in (
            # Before the players that it starts, so that they begin in the same frame.
            Item("AnimationPlayer", "Timeline", {"process_priority": BEFORE, "libraries/": File("timeline.tres", "AnimationLibrary")}),
            self.set(), self.group("Cast", [self.actor(row) for row in self.about["actors"]]), self.group("Effects", [self.effect(row) for row in self.about["effects"]]), self.group("Sounds", self.sounds(), "Node"),
            self.group("Cameras", [self.camera(row) for row in self.about["shots"]]), self.group("Interfaces", self.interfaces(), "Node"), self.corners()) if part]
        self.files["timeline.tres"] = resource("timeline.tres", _library({ANIMATION: self.tracks.animation(self.length, 1 / self.fps)}))
        if controls := self.about.get("controls"):
            self.playable(root, controls)
        self.files[f"{NAME}.tscn"] = scene(f"{NAME}.tscn", root, {})
        self.about["names"] = self.names.all
        return self.files

    def playable(self, root: Item, controls: dict[str, Any]) -> None:
        """Resolve authoring ids once. Keep the timeline and all of its nodes in the original scene.

        Store bindings there as typed metadata so NodePaths and AudioStreams survive a Godot export,
        even when the editor omits the raw manifest. Only the wrapper takes over input and the camera.
        """
        players = {player["actorId"] for player in controls["players"]}
        actors = {}
        for row in self.about["actors"]:
            if row["id"] not in players:
                continue
            route = f"Cast/{row['node']}"
            link = {"path": path(route), "start": row["start"], "motion": row["motion"]}
            if row["motion"]:
                link.update(player=path(f"{route}/{row['node']}"), clips=self.original_clips[row["model"]])
            actors[row["id"]] = link
        effects = {row["id"]: {"path": path(f"Effects/{row['node']}"), "start": row["start"], "end": row["end"]}
                   for row in self.about["effects"]}
        screens = {row["id"]: {"path": path(f"Interfaces/{row['node']}"), "from": row["from"], "to": row["to"]}
                   for row in self.about["interfaces"]}
        takes = {row["id"]: File(f"sounds/{row['node']}.wav", "AudioStream") for row in self.about["takes"]}
        voices = {row["id"]: {"stream": takes[row["take"]], "start": row["start"], "seconds": row["seconds"],
                              "volume": row["volume"], "muted": row["muted"]} for row in self.about["sounds"]}
        root.props["metadata/assetstudio_controls"] = controls
        root.props["metadata/assetstudio_bindings"] = {"fps": self.fps, "actors": actors, "effects": effects, "screens": screens, "voices": voices}
        play = Item("Node3D", "Playable", {"script": self.script("studio_playable"), "process_priority": BEFORE - 1}, [
            Item("Node3D", "Stage", scene=File(f"{NAME}.tscn", "PackedScene")), Item("Camera3D", "Follow", {"current": True})])
        # The regular scene's file name is determined when the bundle is placed in a project.
        self.files[PLAYABLE] = scene(PLAYABLE, play, {}).decode("utf-8")

    @staticmethod
    def group(title: str, parts: list[Item], kind: str = "Node3D") -> Item | None:
        return Item(kind, title, {}, parts) if parts else None

    @staticmethod
    def script(title: str) -> File:
        return File(f"res://{ADDON}/{title}.gd", "Script")

    def imported(self, place: str, importer: str, kind: str, params: dict[str, Any]) -> None:
        """How Godot reads a file, where it would read it differently by itself."""
        lines = [f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in params.items()]
        self.files[f"{place}.import"] = "\n".join(["[remap]", "", f'importer="{importer}"', f'type="{kind}"', f'uid="{godot_uid("scene", self.made.ident, place)}"', "", "[params]", "",
                                                   *lines, ""]).encode()

    # ---------------------------------------------------------------------------------------------- models and motions
    def model(self, asset: str) -> tuple[File, dict[str, File], dict[tuple[int, tuple], str]]:
        """A model, the libraries of its motions by their names, and what the clips that the scene plays are called there."""
        about = self.models[asset]
        uses = {use for row in self.about["actors"] if row["model"] == asset and row["motion"] for use in self.ways(row)}
        whole, ways = clip_names(about["clips"], uses)
        self.original_clips[asset] = whole
        kept = {title: (clip, (1, False)) for clip, title in enumerate(whole)} if uses else {}
        played = {title: use for use, title in ways.items() if title not in kept}
        # Godot reads the settings of a file only when it is new, so a file with other clips that go round is another file.
        rounds = [title for title, (_, way) in played.items() if way != STANDING and way[1]]
        libraries = {"": (about["node"], kept, []), IN_SCENE: (f"{IN_SCENE}/{self.names.of('motions', json.dumps([asset, rounds]), about['node'])}", played, rounds)}
        libraries = {title: row for title, row in libraries.items() if row[1]}
        nodes = {"nodes/use_name_suffixes": False, "nodes/use_node_type_suffixes": False, "gltf/naming_version": 2, "animation/remove_immutable_tracks": False}
        if asset not in self.places:
            doc = read_glb_bytes(raw := one_name_each(self.made.raw[asset]))
            laid_out = godot_materials.laid_out(doc)
            # As above: one whose pictures a script has to lay is another file than one that Godot reads rightly by itself.
            place = self.places[asset] = f"models/{'laid_out/' if laid_out else ''}{about['node']}.glb"
            self.made.notes.extend(materials_apart.differences(doc.gltf, about["name"], "Godot", godot_materials.KNOWN, godot_materials.not_shown(doc.gltf)))
            self.files[place] = self.grant.stamp_glb_bytes(write_glb_bytes(laid_out) if laid_out else raw, asset_id=asset)
            self.imported(place, "scene", "PackedScene", {**nodes, "meshes/light_baking": 3, **({"import_script/path": f"res://{ADDON}/{godot_materials.SCRIPT}"} if laid_out else {})})
            for file, clips, loops in libraries.values():
                own = {"animations": {title: {"settings/loop_mode": 1} for title in loops}, "nodes": {"PATH:AnimationPlayer": {"optimizer/enabled": False}}}
                self.files[f"motions/{file}.glb"] = self.grant.stamp_glb_bytes(library(raw, clips), asset_id=asset)
                self.imported(f"motions/{file}.glb", "animation_library", "AnimationLibrary", {**nodes, "animation/fps": SAMPLES, "_subresources": own})
        return (File(self.places[asset], "PackedScene"), {title: File(f"motions/{file}.glb", "AnimationLibrary") for title, (file, *_) in libraries.items()},
                {use: title if title in kept else f"{IN_SCENE}/{title}" for use, title in ways.items()})

    @staticmethod
    def ways(row: dict[str, Any]) -> list[tuple[int, tuple]]:
        motion = row["motion"]
        return [(motion["clip"], (motion["speed"], motion["loop"])), *([(motion["clip"], STANDING)] if row["start"] else [])]

    def actor(self, row: dict[str, Any]) -> Item:
        model, libraries, ways = self.model(row["model"])
        parts = [Item("Node3D", "Model", {"transform": _place(np.eye(3), np.negative(row["pivot"]))} if any(row["pivot"]) else {}, scene=model)]
        if row["motion"]:
            # Called like the actor, for the time line shows no more than the name of a player.
            parts.append(Item("AnimationPlayer", row["node"], {"root_node": path("../Model"), **{f"libraries/{title}": file for title, file in libraries.items()}}))
            plays, *standing = (ways[use] for use in self.ways(row))
            self.tracks.clips(f"Cast/{row['node']}/{row['node']}", {**({0.0: standing[0]} if standing else {}), self.seconds(row["start"]): plays})
        parts += self.holds.get(row["id"], {}).values()
        return Item("Node3D", row["node"], {"transform": _place(around(row["turn"]) * row["scale"], row["position"]), **({} if row["visible"] else {"visible": False})}, parts)

    def hold(self, held: dict[str, Any]) -> str:
        """The node that is where something is held, by its path in the scene."""
        actor = next(row for row in self.about["actors"] if row["id"] == held["actor"])
        bone, offset = held["bone"], tuple(map(float, held["offset"]))
        mine = self.holds.setdefault(actor["id"], {})
        if (bone, offset) not in mine:
            title = self.names.of(f"hold of {actor['id']}", json.dumps([bone, offset]), f"{bone or 'Whole'} hold")
            props = {"process_priority": AFTER_BONES, "script": self.script("studio_hold"), "target": path("../Model" if bone else "..")}
            mine[bone, offset] = Item("Node3D", title, {**props, **({"bone": name(bone_name(bone))} if bone else {}), **({"offset": offset} if any(offset) else {})}, nodes=("target",))
        return f"Cast/{actor['node']}/{mine[bone, offset].name}"

    # -------------------------------------------------------------------------------------------------------- effects
    def effect(self, row: dict[str, Any]) -> Item:
        design = next(one for one in self.about["designs"] if one["id"] == row["design"])
        folder = f"effects/{design['node']}"
        if f"{folder}/effect.tscn" not in self.files:
            files = native.delivery(self.made.effects[design["id"]], "godot", self.grant)
            files.pop("README.txt")
            self.files |= as_part("godot", files, design["node"], ("vfx", design["id"]), ("scene", self.made.ident), folder)
        props = {"process_priority": AFTER_HOLDS, "transform": _place(around(row["turn"]) * row["scale"], row["position"]), "auto_play": False, "intensity": float(row["intensity"]),
                 "quality": ("low", "medium", "high").index(row["quality"]), **({"stays_at": path("../../" + self.hold(row["hold"]))} if row["hold"] else {}),
                 **{f"points/{one['point']}": path("../../" + self.hold(one)) for one in row["points"]}}
        # A frame more than all of it, so that nothing of its last moment stays.
        seconds = max(self.length - self.seconds(row["start"]), 1 / self.fps) if design["endless"] else design["seconds"] + 1 / self.fps
        plays, waits = _Tracks(), _Tracks()
        plays.values(".:moment", {0.0: 0.0, seconds: seconds})
        waits.steps(".:moment", {0.0: -1.0})
        clips = {"play": plays.animation(seconds, 1 / self.fps), **({"wait": waits.animation(0.001, 0.001)} if row["start"] else {})}
        self.tracks.clips(f"Effects/{row['node']}/{row['node']}", {**({0.0: "wait"} if row["start"] else {}), self.seconds(row["start"]): "play"})
        return Item("Node3D", row["node"], props, [Item("AnimationPlayer", row["node"], {"libraries/": _library(clips)})], scene=File(f"{folder}/effect.tscn", "PackedScene"),
                    nodes=("stays_at",) if row["hold"] else ())

    # --------------------------------------------------------------------------------------------------------- sounds
    def sounds(self) -> list[Item]:
        takes = {row["id"]: row for row in self.about["takes"]}
        for take in takes.values():
            self.files[f"sounds/{take['node']}.wav"] = self.made.takes[take["id"]]
        voices: dict[str, list[dict[str, Any]]] = {}
        for clip in sorted(self.about["sounds"], key=lambda clip: clip["start"]):
            voices.setdefault(clip["node"], []).append(clip)
        return [self.voice(title, clips, takes) for title, clips in voices.items()]

    def voice(self, title: str, clips: list[dict[str, Any]], takes: dict[str, dict[str, Any]]) -> Item:
        at, loud = f"Sounds/{title}", {self.seconds(clip["start"]): SILENT if clip["volume"] <= 0 else max(SILENT, 20 * math.log10(clip["volume"])) for clip in clips}
        for muted in sorted({clip["muted"] for clip in clips}):
            mine, rows = [clip for clip in clips if clip["muted"] == muted], []
            for clip in mine:
                take = takes[clip["take"]]
                # A sound that goes round never ends by itself, and here it is heard once.
                left = max(take["seconds"] - clip["seconds"], 0.001 if take["loop"] else 0.0)
                rows.append({"end_offset": _number(left), "start_offset": 0.0, "stream": File(f"sounds/{take['node']}.wav", "AudioStream")})
            self.tracks.add("audio", at, {"clips": rows, "times": _floats([self.seconds(clip["start"]) for clip in mine])}, enabled=not muted, use_blend=True)
        if len(set(loud.values())) > 1:
            self.tracks.steps(f"{at}:volume_db", {time: _number(volume) for time, volume in loud.items()})
        return Item("AudioStreamPlayer", title, {"volume_db": _number(next(iter(loud.values()))), "max_polyphony": len(clips)})

    # -------------------------------------------------------------------------------------------------------- cameras
    def camera(self, shot: dict[str, Any]) -> Item:
        track, shots, at = self.about["camera"], self.about["shots"], f"Cameras/{shot['node']}"
        frames = frames_of(shots, shot)
        places, turns = np.reshape(track["position"], (-1, 3))[frames], np.reshape(track["rotation"], (-1, 4))[frames]
        fov, focus = np.array(track["fov"])[frames], np.array(track["focus"])[frames]
        for kind, rows in (("position_3d", places), ("rotation_3d", turns)):
            keys = rows[:1] if (rows == rows[0]).all() else rows
            self.tracks.add(kind, at, _floats([value for frame, row in zip(frames, keys) for value in (self.seconds(frame), 1, *row)]))
        props: dict[str, Any] = {"transform": _place(axes(turns[0]), places[0]), "fov": _number(fov[0]), "near": track["near"], "far": track["far"]}

        def moves(what: str, values: np.ndarray) -> None:
            if (values != values[0]).any():
                self.tracks.values(f"{at}:{what}", {self.seconds(frame): value for frame, value in zip(frames, values)})

        if shot["fStop"]:
            # Godot reckons with a sensor 24 mm high. This is the lens with the same view and the same blur in the picture.
            long = 12 / np.tan(np.radians(fov) / 2)
            props["attributes"] = Made("CameraAttributesPhysical", {
                "frustum_focus_distance": _number(focus[0]), "frustum_focal_length": _number(long[0]), "frustum_near": track["near"], "frustum_far": track["far"],
                "exposure_aperture": _number(shot["fStop"] * 24 / shot["sensor"])}, own=shot["id"])
            moves("attributes:frustum_focal_length", long)
            moves("attributes:frustum_focus_distance", focus)
        else:
            moves("fov", fov)
        self.tracks.steps(f"{at}:current", {**({0.0: False} if shot["from"] else {}), self.seconds(shot["from"]): True, **({self.seconds(shot["to"]): False} if shot["to"] < self.about["frames"] else {})})
        return Item("Camera3D", shot["node"], props)

    # ----------------------------------------------------------------------------------------------------- interfaces
    def interfaces(self) -> list[Item]:
        places = {}
        for document in self.about["documents"]:
            part, folder = self.made.documents[document["id"]], f"interfaces/{document['node']}"
            self.files |= as_part("godot", ui_engines.delivery(part, self.grant), document["node"], ("ui", part.ident), ("scene", self.made.ident), folder)
            places |= {(document["id"], screen["id"]): f"{folder}/{screen['path']}" for screen in part.screens}
        out = []
        for layer, row in enumerate(self.about["interfaces"], 1):
            gone = {self.seconds(row["to"]): False} if row["to"] < self.about["frames"] else {}
            self.tracks.steps(f"Interfaces/{row['node']}:visible", {**({0.0: False} if row["from"] else {}), self.seconds(row["from"]): True, **gone})
            out.append(Item("CanvasLayer", row["node"], {"layer": layer, "visible": False}, [Item("Control", "Screen", scene=File(places[row["document"], row["screen"]], "PackedScene"))]))
        return out

    def corners(self) -> Item | None:
        if not (strength := self.about["set"]["finish"]["vignette"]):
            return None
        shade = Made("ShaderMaterial", {"shader": File(f"res://{ADDON}/corners.gdshader", "Shader"), "shader_parameter/strength": float(strength)})
        return Item("CanvasLayer", "Corners", {"layer": -1, "visible": False},
                    [Item("ColorRect", "Shade", {"material": shade, "anchor_right": 1.0, "anchor_bottom": 1.0, "mouse_filter": 2})])

    # -------------------------------------------------------------------------------------------------------- the set
    def set(self) -> Item:
        about = self.about["set"]
        raw = set_model(self.made.set.file("set.glb").read_bytes(), about["nodes"], self.about["light"])
        laid_out = godot_materials.laid_out(read_glb_bytes(raw))
        self.files["set/set.glb"] = write_glb_bytes(laid_out) if laid_out else raw
        self.imported("set/set.glb", "scene", "PackedScene", {"nodes/use_name_suffixes": False, "nodes/use_node_type_suffixes": False, "gltf/naming_version": 2,
                                                              "import_script/path": f"res://{ADDON}/import_set.gd"})
        for title, file in (("sky", self.made.set.file("sky.hdr")), ("around", lit_by(self.made.around))):
            self.files[f"set/{title}.hdr"] = file
            self.imported(f"set/{title}.hdr", "texture", "CompressedTexture2D", {"compress/mode": 3, "mipmaps/generate": False, "detect_3d/compress_to": 0})
        root = Item("Node3D", "Set", {}, [
            Item("Node3D", "Model", scene=File("set/set.glb", "PackedScene")), Item("WorldEnvironment", "Environment", {"environment": self.environment()}),
            *(self.lamp(light) for light in about["lights"])])
        self.files["set/set.tscn"] = scene("set/set.tscn", root, {})
        return Item("Node3D", "Set", scene=File("set/set.tscn", "PackedScene"))

    def lamp(self, light: dict[str, Any]) -> Item:
        color, most = _color(light["color"])
        candela, size = light["strength"] * self.about["light"] / math.pi, float(light.get("size") or 0)
        far = math.dist(light["at"], light["to"]) if "to" in light else 0.0
        props = {"transform": _place(towards(light["at"], light["to"]) if far else np.eye(3), light["at"]), "light_color": color, "light_energy": _number(candela * most), "light_specular": 1.0, "shadow_enabled": light["shadow"]}
        if light["type"] == "sun":
            widest = max(math.dist((0, 0, 0), corner) for corner in self.about["set"]["bounds"])
            # Godot blurs by the tangent of this angle to every side: half of what the sun covers.
            props |= {"light_angular_distance": _number(math.degrees(math.atan(size / 2 / far))), "directional_shadow_max_distance": _number(min(150.0, 2 * widest))}
        elif light["type"] == "point":
            props |= {"light_size": size / 2, "omni_range": _number(reach(light, self.about["light"])), "omni_attenuation": 2.0}
        elif light["type"] == "spot":
            half = min(math.pi / 2, math.radians(light["angle"]) / 2)
            # Godot fades by 1 - x ^ (1 / attenuation), x from 0 in the middle to 1 at the edge. Half as bright at the same angle as in the app.
            middle = (math.cos(half) + math.cos(half * (1 - SOFT_EDGE))) / 2
            props |= {"light_size": size / 2, "spot_range": _number(reach(light, self.about["light"])), "spot_attenuation": 2.0, "spot_angle": _number(math.degrees(half)),
                      "spot_angle_attenuation": _number(math.log((1 - middle) / (1 - math.cos(half))) / math.log(0.5))}
        else:
            props |= {"area_size": (size, size), "area_range": _number(reach(light, self.about["light"])), "area_attenuation": 2.0}
        kind = {"sun": "DirectionalLight3D", "point": "OmniLight3D", "spot": "SpotLight3D", "area": "AreaLight3D"}[light["type"]]
        return Item(kind, light["node"], props)

    def environment(self) -> Made:
        about, light = self.about["set"], self.about["light"]
        haze, bloom = about["haze"], about["finish"]["bloom"]
        sky = Made("ShaderMaterial", {"shader": File(f"res://{ADDON}/sky.gdshader", "Shader"), **{f"shader_parameter/{key}": value for key, value in {
            "seen": File("set/sky.hdr", "Texture2D"), "seen_energy": _number(about["scale"] * light), "around": File("set/around.hdr", "Texture2D"), "around_energy": 1.0}.items()}})
        props: dict[str, Any] = {
            "background_mode": 2, "sky": Made("Sky", {"sky_material": sky}), "sky_rotation": Raw(f"Vector3(0, {_number(math.pi / 2)}, 0)"), "ambient_light_source": 3, "reflected_light_source": 2,
            "tonemap_mode": 3, "tonemap_exposure": _number(1 / CURVE), "tonemap_white": WHITE, "ssao_enabled": True, "ssao_radius": CONTACT,
        }
        if bloom:
            # Level 1 of Godot is half as high as its picture.
            before = min(max(round(math.log2(self.about["height"] / 2 / RING)), 0), 7 - len(RINGS))
            rings = (*[0.0] * before, *RINGS, *[0.0] * (7 - len(RINGS) - before))
            props |= {"glow_enabled": True, **{f"glow_levels/{i}": _number(share) for i, share in enumerate(rings, 1)}, "glow_normalized": True, "glow_intensity": 1.0,
                      "glow_bloom": 1.0, "glow_blend_mode": 4, "glow_mix": _number(bloom * BLOOM), "glow_hdr_threshold": 0.0}
        if haze:
            heights = np.reshape(self.about["camera"]["position"], (-1, 3))[:, 1]
            color, most = _color(haze["color"])
            props |= {"fog_enabled": True, "fog_light_color": color, "fog_light_energy": _number(most * about["scale"] * light),
                      "fog_density": _number(haze["density"] * float(np.exp(-haze["falloff"] * np.maximum(heights, 0)).mean())), "fog_sky_affect": 0.0}
        return Made("Environment", props)


def lit_by(file: Path) -> bytes:
    """The picture of the light from all around that gives matt surfaces in Godot the light of this one. Godot blurs its sky for them, and
    too far, so what they would miss is added in the widest waves. Where nearly all light comes from one place that cannot be done, and
    the picture stays as it is."""
    seen = sets.pixels(file).astype(float)
    rows, columns = seen.shape[:2]
    up, side = (0.5 - (np.arange(rows) + 0.5) / rows) * np.pi, (np.arange(columns) + 0.5) / columns * 2 * np.pi
    flat, y = np.cos(up)[:, None], np.broadcast_to(np.sin(up)[:, None], (rows, columns))
    x, z, share = flat * np.cos(side), flat * np.sin(side), np.broadcast_to(flat / (flat.sum() * columns), (rows, columns))
    waves = np.stack([np.ones_like(x), *(math.sqrt(3) * axis for axis in (x, y, z)), *(math.sqrt(15) * pair for pair in (x * y, y * z, x * z, (x * x - y * y) / 2)),
                      math.sqrt(5) / 2 * (3 * z * z - 1)], -1)
    strength = lambda picture: np.einsum("rcw,rc,rck->wk", waves, share, picture)
    wanted = strength(seen) * np.repeat(np.divide(CATCHES, KEEPS), (1, 3, 5))[:, None]
    light = seen.mean(-1, keepdims=True)
    given = seen * np.minimum(1, PEAK * float((light[..., 0] * share).sum()) / np.maximum(light, 1e-9))
    for _ in range(ROUNDS):
        given = np.maximum(given + waves @ (wanted - strength(given)), 0)
    return sets.radiance(min(seen, given, key=lambda picture: np.abs(strength(picture) - wanted).max()))
