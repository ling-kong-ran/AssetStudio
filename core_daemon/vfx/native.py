"""Engine packages: the compiled tables of an effect next to the player that replays them.

The player is the same for every effect and lives in one folder of the game project, so ten effects bring it once.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import zipfile

from ..i18n import tr
from ..licence_mark import manifest_fields, normalize_licence, report_line
from ..publish import bridge_scripts
from ..store import Problem
from .compile import compile_design

TARGETS = ("godot",)
PLAYER = "addons/assetstudio_vfx"
EFFECTS = "assetstudio_vfx"


def check_target(target):
    if target not in TARGETS:
        raise Problem(422, tr("不支持的引擎 {target}，可用 {names}", target=target, names="、".join(TARGETS)), code="VFX_TARGET")


def package(item, target, *, licence="non-commercial", licence_until=None, account_code=None, perpetual_after_months=12) -> bytes:
    """Zip to unpack into the root of a game project."""
    check_target(target)
    mark = normalize_licence(licence)
    compiled = compile_design(item["graph"], color=item.get("color"))
    packed = compiled.pack()
    gases = {name: _recording(name) for name in compiled.header["gases"]}
    ident = "fx_" + hashlib.sha256(packed).hexdigest()[:12]
    folder = f"{EFFECTS}/{ident}"
    manifest = dict(schemaVersion=2, id=ident, name=item.get("name") or ident, target=target,
                    phases=[p["id"] for p in compiled.header["phases"]], markers=compiled.header["markers"],
                    radius=compiled.header["radius"], **manifest_fields(mark, licence_until, account_code=account_code))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as files:
        files.writestr(f"{folder}/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        files.writestr(f"{folder}/source.json", json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False))
        _godot(files, folder, _node_name(item.get("name")), packed, gases, mark)
        files.writestr(f"{folder}/README.txt", "\n".join([
            tr("Godot 4.4 以上 · 把压缩包解到项目根目录，实例化 {scene}。", scene=f"{folder}/effect.tscn"),
            _usage(compiled.header),
            report_line(mark, licence_until, perpetual_after_months=perpetual_after_months),
            *compiled.header["notes"],
        ]) + "\n")
    return out.getvalue()


def _recording(name):
    from .. import vfx_volume

    entry = vfx_volume.manifest()[name]
    return dict(png=vfx_volume.gas_png(name), size=entry["size"], frames=entry["frames"])


def _node_name(name):
    # Godot forbids these characters in node names.
    return re.sub(r'[.:@/"%\\\x00-\x1f]', "_", (name or "").strip()) or "Effect"


def _usage(header):
    lines = [
        tr("阶段：{phases}。只播一次的阶段会自己往下走；循环阶段一直播放，直到调用 advance() 或 trigger_hit(point, normal)。",
           phases=" → ".join(p["id"] + ("*" if p["loop"] else "") for p in header["phases"])),
        tr("play() 从头播放，attach_to(node, bone) 跟随节点或骨骼，cancel(秒) 淡出，radius 按米缩放整个特效，quality 分三档。"),
    ]
    if any(any(p["travel"]) for p in header["phases"]):
        lines.append(tr("fly_to(point, normal) 按设计速度飞向目标并在到达时命中。"))
    if any(d["type"] == "shake" for p in header["phases"] for d in p["draws"]):
        lines.append(tr("camera_shake(摄像机位置) 返回这一刻的震屏位移（米）和倾斜（度），是否使用由游戏决定。"))
    return "\n".join(lines)


def _godot(files, folder, name, packed, gases, licence):
    for source in sorted((bridge_scripts() / "vfx" / "godot").iterdir()):
        if source.suffix in (".gd", ".gdshader", ".gdshaderinc"):
            files.write(source, f"{PLAYER}/{source.name}")

    def raw(data):
        return f'PackedByteArray("{base64.b64encode(data).decode()}")'

    recordings = ", ".join(
        f'"{key}": {{"png": {raw(entry["png"])}, "size": {json.dumps(entry["size"])}, "frames": {entry["frames"]}}}'
        for key, entry in gases.items())
    files.writestr(f"{folder}/effect.tres", "\n".join([
        '[gd_resource type="Resource" script_class="StudioEffectData" load_steps=2 format=4]', "",
        f'[ext_resource type="Script" path="res://{PLAYER}/studio_effect_data.gd" id="1"]', "",
        "[resource]", 'script = ExtResource("1")', f"licence = {json.dumps(licence)}", f"bytes = {raw(packed)}", f"gases = {{{recordings}}}", ""]))
    files.writestr(f"{folder}/effect.tscn", "\n".join([
        "[gd_scene load_steps=3 format=3]", "",
        f'[ext_resource type="Script" path="res://{PLAYER}/studio_effect.gd" id="1"]',
        f'[ext_resource type="Resource" path="res://{folder}/effect.tres" id="2"]', "",
        f'[node name={json.dumps(name, ensure_ascii=False)} type="Node3D"]',
        'script = ExtResource("1")', 'data = ExtResource("2")', ""]))
