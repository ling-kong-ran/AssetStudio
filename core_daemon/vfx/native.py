"""Effects for game engines: the compiled tables of an effect next to the player that replays them, as an archive or straight
into a project.

The player is the same for every effect and lives in one folder of the game project, so ten effects bring it once.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..editors import discover_editor
from ..engine_place import NAME, RECORD, Shared, bridge_scripts, check_ready, place, shared_record, unreal_import
from ..i18n import tr
from ..presets.licence_mark import LICENCE, manifest_fields, report_line
from ..store import Problem
from . import gas as simulation, unreal_build
from .compile import compile_design
from .schema import body_of

TARGETS = ("godot", "unity", "unreal")
# Where the player and the effects lie in a game project.
PLAYER = {"godot": "addons/assetstudio_vfx", "unity": "Assets/AssetStudioVfx/Player", "unreal": "Plugins/AssetStudioVfx"}
EFFECTS = {"godot": "assetstudio_vfx", "unity": "Assets/AssetStudioVfx/Effects", "unreal": "AssetStudio/Effects"}
# What a game opens to show the effect.
# Metres. A surface at the very height of a floor flickers or goes missing there. The player of the workshop shifts the depth it is tested
# with (src/vfx/player.ts), those of the engines draw it where the tables say.
CLEAR = 0.004
ENTRY = {"godot": ".tscn", "unity": ".studioeffect", "unreal": ".studioeffect"}
# The names of the player's functions, as each engine writes them.
CALLS = {
    "godot": dict(play="play()", advance="advance()", hit="trigger_hit(point, normal)", attach="attach_to(node, bone)", cancel="cancel(seconds)",
                  bind="bind_point(name, node, bone)", place="set_point(name, position)",
                  fly="fly_to(point, normal)", shake="camera_shake(position)", radius="radius", quality="quality"),
    "unity": dict(play="Play()", advance="Advance()", hit="TriggerHit(point, normal)", attach="AttachTo(transform)", cancel="Cancel(seconds)",
                  bind="BindPoint(name, transform)", place="SetPoint(name, position)",
                  fly="FlyTo(point, normal)", shake="CameraShake(position)", radius="radius", quality="quality"),
    "unreal": dict(play="Play", advance="Advance", hit="TriggerHit", attach="AttachEffectTo", cancel="Cancel", fly="FlyTo", shake="CameraShake",
                   bind="BindPoint", place="SetPoint", radius="Radius", quality="Quality"),
}


def check_target(target):
    if target not in TARGETS:
        raise Problem(422, tr("不支持的引擎 {target}，可用 {names}", target=target, names="、".join(TARGETS)), code="VFX_TARGET")


def unported(graph) -> list[str]:
    """The ids of the layers that the players in the engines do not have yet: those on a model of the game. Goes when the players can show them."""
    return [layer["id"] for layer in graph["layers"] if layer.get("visible", True) and body_of(layer) is not None]


def check_ported(graph):
    """Refuses a design with such layers. Asked before the export is authorized, and again by `_effect`, so that nothing leaves incomplete."""
    missing = set(unported(graph))
    names = [layer["name"] for layer in graph["layers"] if layer["id"] in missing]
    if names:
        raise Problem(422, tr("还不能导出到游戏引擎：图层 {names} 在外部模型的表面上，引擎里的播放器还不支持。先隐藏或删掉这些图层再导出。", names="、".join(names)), code="VFX_ON_BODY")


def package(item, target, *, account_code=None) -> bytes:
    """Zip to unpack into the root of a game project."""
    check_target(target)
    stem = "effect" if target == "godot" else _file_name(item["name"])
    files, header, ident = _effect(item, target, stem, item["name"], account_code)
    folder, brought = f"{EFFECTS[target]}/{ident}", shared_player(target)
    files["README.txt"] = _readme(_install(target, f"{folder}/{stem}{ENTRY[target]}"), header, target)
    return _zip({**{f"{folder}/{path}": content for path, content in files.items()},
                 **{f"{brought.folder}/{path}": content for path, content in brought.files.items()},
                 f"{brought.folder}/{RECORD}": shared_record(brought, unpacked=True)})


def check_can_send(store, target, project_path):
    """What `send` needs is there. Asked before the export is authorized: one of paid content stays on record."""
    check_target(target)
    check_ready(store, target, project_path)
    if target == "unreal":
        check_plays_in_unreal(store)


def send(store, item, target, project_path, grant, *, ident, replaces=None) -> dict:
    """Puts an effect into a game project, or its new version where the last one is: `engine_place.place`."""
    return place(store, kind="vfx", ident=ident, title=item["name"], target=target, project_path=project_path, files=delivery(item, target, grant), grant=grant,
                 replaces=replaces, shared=(shared_player(target),),
                 import_with=unreal_import({NAME + ENTRY[target]: NAME}) if target == "unreal" else None)


def delivery(item, target, grant) -> dict:
    """The files of an effect in a game project by their paths below its folder, for a grant that covers it."""
    # Unity ties what a scene changes on an effect to the name inside the file, so that one must not follow the title.
    files, header, _ = _effect(item, target, "effect" if target == "godot" else NAME, "effect", grant.account_code)
    files["README.txt"] = _readme(_open(target), header, target)
    # What marks paid content knows it as an archive.
    with zipfile.ZipFile(io.BytesIO(grant.apply_export_bytes(_zip(files), family="vfx"))) as marked:
        return {path: marked.read(path) for path in marked.namelist()}


def _effect(item, target, stem, inside, account_code):
    """The files of an effect by their paths below its folder, the header of its tables, and a name for its content.
    `stem` names the file a game uses, and `inside` what the importers of Unity and Unreal make of it."""
    check_ported(item["graph"])
    compiled = compile_design(item["graph"], color=item["color"], clear=CLEAR)
    packed, header, name = compiled.pack(), compiled.header, item["name"]
    lit = _lit(item["graph"])
    gases = {key: _recording(key, lit=key in lit) for key in header["gases"]}
    ident = "fx_" + hashlib.sha256(packed).hexdigest()[:12]
    manifest = dict(schemaVersion=2, id=ident, name=name, target=target, phases=[p["id"] for p in header["phases"]], markers=header["markers"],
                    points=[p["name"] for p in header["points"]], radius=header["radius"],
                    **manifest_fields(account_code=account_code))
    files = {"manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2),
             "source.json": json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False)}
    if target == "godot":
        files |= _godot(stem, _node_name(name), packed, gases, waits=bool(header["points"]))
    else:
        files[stem + ENTRY[target]] = _listed(compiled, gases, inside)
    return files, header, ident


def _zip(files) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as made:
        for path, content in files.items():
            made.writestr(path, content.read_bytes() if isinstance(content, Path) else content)
    return out.getvalue()


def _readme(use, header, target):
    return "\n".join([*use, _usage(header, target), report_line(), *header["notes"]]) + "\n"


def shared_player(target) -> Shared:
    return Shared(PLAYER[target], {path.removeprefix(PLAYER[target] + "/"): source for path, source in player(target)})


def check_plays_in_unreal(store):
    """Refuses an editor that would have to compile the plugin first: it cannot import an effect or an interface then."""
    editor, version = discover_editor("unreal", store, probe_version=True)["versionNumber"], compiled()["unreal"]
    if editor and (os.name != "nt" or not version or not editor.startswith(version + ".")):
        raise Problem(422, "\n".join([
            tr("这里的 Unreal {version} 要先编译插件 AssetStudioVfx 才能导入，所以不能直接发送。请下载资源包，解到工程根目录后按说明编译。", version=editor),
            *compile_notes()]), code="VFX_PLAYER")


def compiled():
    """The engines whose player has to be compiled, each with the version it comes compiled for, None when it does not."""
    built = unreal_build.built(bridge_scripts())
    return {"unreal": built["engine"] if built else None}


def compile_notes():
    """Who can use the Unreal plugin as it comes, with the player of effects and the controls of interfaces, and what everyone
    else has to do first. src/vfxFormat.ts says the same."""
    version = compiled()["unreal"]
    return [
        tr("内含 C++ 插件 AssetStudioVfx，已为 Windows 上的 Unreal Engine {version} 编译好，在那里打开工程就能用。在 Mac、Linux 或其他引擎版本上，首次打开工程时按提示编译；把游戏打包成独立程序时也要编译。",
           version=version) if version else
        tr("内含 C++ 插件 AssetStudioVfx，首次打开工程时按提示编译。"),
        tr("编译前先装好工具：Windows 用 Visual Studio 的 C++ 工具，Mac 用 Xcode，Linux 用 Unreal 官方的 clang 工具链。插件目前只在 Windows 上测试过。"),
    ]


def _install(target, entry):
    """What to do with the archive."""
    if target == "godot":
        return [tr("Godot 4.4 以上 · 把压缩包解到项目根目录，实例化 {scene}。", scene=entry), _renderer()]
    if target == "unity":
        return [tr("Unity 2022.3 以上，内置渲染管线或 URP · 把压缩包解到工程根目录，把 {scene} 拖进场景。", scene=entry)]
    return [
        tr("Unreal Engine 5.8 · 关闭编辑器，把压缩包解到工程根目录。"),
        *compile_notes(),
        tr("把 {scene} 拖进内容浏览器，再把生成的资产拖进关卡；游戏里用 {name} 组件播放。", scene=entry, name="Studio Effect"),
    ]


def _open(target):
    """What to do with an effect that is in the project."""
    if target == "godot":
        return [tr("Godot 4.4 以上 · 实例化这个文件夹里的 {scene}。", scene="effect.tscn"), _renderer()]
    if target == "unity":
        return [tr("Unity 2022.3 以上，内置渲染管线或 URP · 把这个文件夹里的 {scene} 文件拖进场景。", scene=ENTRY[target])]
    return [tr("Unreal Engine 5.8 · 在内容浏览器的 AssetStudioAssets 里找到同名文件夹，把资产拖进关卡；游戏里用 {name} 组件播放。", name="Studio Effect"),
            *compile_notes()]


def _renderer():
    return tr("使用 Forward+ 渲染器，画面和工坊一致。兼容（Compatibility）渲染器在显示色彩里叠加光，火和光会更红、更硬。")


def _lit(graph) -> set[str]:
    """The recordings that a layer shows as gas that catches light."""
    layers = [row for row in graph["layers"] if row["kind"] == "volume" and row.get("scattering")]
    return {simulation.remember(row["size"], row["field"])[0] if row["field"]["type"] == "simulated" else row["field"].get("name") for row in layers}


def _recording(name, *, lit):
    """A recording for a game. Red is gas that shines; green and blue are gas that is lit and its shade, which no
    player reads for a layer that only shines. Alpha is how far away the nearest gas is, so that a player need not look
    where there is none."""
    entry, out = simulation.known(name), io.BytesIO()
    with Image.open(io.BytesIO(simulation.png(name))) as im:
        gas = np.array(im.convert("RGB"))
    if not lit:
        gas[..., 1:] = 0
    x, y, z = entry["size"]
    far = room(gas[..., :2].max(-1).reshape(entry["frames"], y, z, x)).reshape(gas.shape[:2])
    Image.fromarray(np.dstack([gas, far])).save(out, "PNG", compress_level=6)
    return dict(png=out.getvalue(), size=entry["size"], frames=entry["frames"])


def room(gas):
    """How far every voxel of [frames, y, z, x] is at least from the nearest gas, as a share of the box, 255 for all of
    it. Worked out for blocks of two voxels, up to a third of the shortest side, and always a little too small: a picture
    is read between voxels, and what is leapt over must not hide gas."""
    block, reach = 2, 12
    frames, *sides = gas.shape
    cells = [-(-n // block) for n in sides]
    full = np.zeros((frames, *(n * block for n in cells)), bool)
    full[:, :sides[0], :sides[1], :sides[2]] = gas > 0
    way = np.where(full.reshape(frames, cells[0], block, cells[1], block, cells[2], block).any(axis=(2, 4, 6)), 0, np.inf).astype("f4")
    for axis, (count, side) in enumerate(zip(cells, sides), 1):
        near = way.copy()
        for step in range(1, min(reach, count - 1) + 1):
            apart = ((step - 1) * block / side) ** 2
            ahead, behind = [slice(None)] * 4, [slice(None)] * 4
            ahead[axis], behind[axis] = slice(step, None), slice(None, -step)
            ahead, behind = tuple(ahead), tuple(behind)
            np.minimum(near[behind], way[ahead] + apart, out=near[behind])
            np.minimum(near[ahead], way[behind] + apart, out=near[ahead])
        way = near
    far = np.minimum(np.sqrt(way), reach * block / max(sides)) - 3 ** 0.5 / min(sides)
    far = (np.clip(far, 0, 1) * 255).astype("u1")
    for axis, side in enumerate(sides, 1):
        far = np.repeat(far, block, axis).take(range(side), axis)
    return far


def _node_name(name):
    # Godot forbids these characters in node names.
    return re.sub(r'[.:@/"%\\\x00-\x1f]', "_", (name or "").strip()) or "Effect"


def _file_name(name):
    # Windows forbids these characters, and a dot or space at the end.
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name)[:80].strip(". ") or "Effect"


def _usage(header, target):
    calls = CALLS[target]
    lines = [
        tr("阶段：{phases}。只播一次的阶段会自己往下走；循环阶段一直播放，直到调用 {advance} 或 {hit}。",
           phases=" → ".join(p["id"] + ("*" if p["loop"] else "") for p in header["phases"]), advance=calls["advance"], hit=calls["hit"]),
        tr("{play} 从头播放，{attach} 跟随节点或骨骼，{cancel} 淡出，{radius} 按米缩放整个特效，{quality} 分三档。",
           **{key: calls[key] for key in ("play", "attach", "cancel", "radius", "quality")}),
    ]
    if header["points"]:
        lines.append(tr("这个特效由外部点带动：{points}。先用 {bind} 让每个点跟随节点或骨骼，或每帧用 {place} 给出位置，再播放；缺一个就不播放并报错。",
                        points=", ".join(p["name"] for p in header["points"]), bind=calls["bind"], place=calls["place"]))
    if any(any(p["travel"]) for p in header["phases"]):
        lines.append(tr("{fly} 按设计速度飞向目标并在到达时命中。", fly=calls["fly"]))
    if any(d["type"] == "shake" for p in header["phases"] for d in p["draws"]):
        lines.append(tr("{shake} 返回这一刻的震屏位移（米）和倾斜（度），参数是摄像机的位置，是否使用由游戏决定。", shake=calls["shake"]))
    lines.append(tr("特效不需要任何后期处理，工坊里的画面同样没有泛光和调色。"))
    if target == "unity" and any(d["type"] == "light" and d["shadows"] for p in header["phases"] for d in p["draws"]):
        lines.append(tr("URP 工程要在管线资源里打开附加灯阴影（Additional Lights 的 Cast Shadows），特效自带的灯才会投下影子。"))
    return "\n".join(lines)


def player(target):
    """The files of the player: their place in a game project and their source here."""
    root = bridge_scripts() / "vfx" / target
    if target == "unreal":
        built = unreal_build.built(bridge_scripts())
        files = unreal_build.sources(bridge_scripts()) + (built["files"] if built else [])
        return [(f"{PLAYER[target]}/{name}", path) for name, path in files]
    kinds = {"godot": (".gd", ".gdshader", ".gdshaderinc"), "unity": (".cs", ".shader", ".hlsl", ".asmdef")}[target]
    return [(f"{PLAYER[target]}/{path.relative_to(root).as_posix()}", path) for path in sorted(root.rglob("*")) if path.suffix in kinds]


def _listed(compiled, gases, name):
    """The compiled effect in one file, for engines that read JSON without dictionaries: its header lists what is named there."""
    head, blocks, at = dict(compiled.header, name=name, licence=LICENCE), [compiled.data], len(compiled.data)

    def block(data):
        nonlocal at
        blocks.append(data)
        at += len(data)
        return dict(at=at - len(data), length=len(data))

    head["markers"] = [dict(marker, name=key) for key, marker in head["markers"].items()]
    head["pictures"] = [dict(name=key, **block(png)) for key, png in compiled.images.items()]
    head["recordings"] = [dict(name=key, size=entry["size"], frames=entry["frames"], **block(entry["png"])) for key, entry in gases.items()]
    head["bytes"] = at  # tells an importer that the file is complete
    raw = json.dumps(head, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return b"AVX2" + struct.pack("<I", len(raw)) + raw + b"".join(blocks)


def _godot(stem, name, packed, gases, waits):
    """The scene and its data. `waits`: the game has to bind the outside places first, so the scene does not play by itself."""
    folder_of_player = PLAYER["godot"]

    def raw(data):
        return f'PackedByteArray("{base64.b64encode(data).decode()}")'

    recordings = ", ".join(
        f'"{key}": {{"png": {raw(entry["png"])}, "size": {json.dumps(entry["size"])}, "frames": {entry["frames"]}}}'
        for key, entry in gases.items())
    return {
        f"{stem}.tres": "\n".join([
            '[gd_resource type="Resource" script_class="StudioEffectData" load_steps=2 format=4]', "",
            f'[ext_resource type="Script" path="res://{folder_of_player}/studio_effect_data.gd" id="1"]', "",
            "[resource]", 'script = ExtResource("1")', f"licence = {json.dumps(LICENCE)}", f"bytes = {raw(packed)}", f"gases = {{{recordings}}}", ""]),
        f"{stem}.tscn": "\n".join([
            "[gd_scene load_steps=3 format=3]", "",
            f'[ext_resource type="Script" path="res://{folder_of_player}/studio_effect.gd" id="1"]',
            f'[ext_resource type="Resource" path="{stem}.tres" id="2"]', "",
            f'[node name={json.dumps(name, ensure_ascii=False)} type="Node3D"]',
            'script = ExtResource("1")', 'data = ExtResource("2")', *(["auto_play = false"] if waits else []), ""]),
    }
