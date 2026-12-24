"""Sounds for game engines: the takes of a sound and the asset of the engine that plays them in turn, as an archive or
straight into a project.

One sound is the takes that were saved together, or an entry that stands alone; the entries that are asked for say which of
its takes come along. A take keeps its number, so a file is the same take in every delivery. The asset draws the next take by
chance, never the same twice in a row, and moves every play by up to what the design says under `vary`.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..engine_place import NAME, RECORD, SHARED, ImportWith, Shared, bridge_scripts, first_name, place, shared_record, unity_guid, unpacked, with_name
from ..i18n import tr
from ..presets import paid_export
from ..store import Problem, Store
from . import files, library


@dataclass(frozen=True)
class Take:
    id: str
    file: str
    name: str
    seconds: float
    channels: int
    rate: int
    wav: bytes


@dataclass(frozen=True)
class Sound:
    ident: str  # of the delivery: the group of the takes, or the entry
    title: str
    loop: bool
    pitch: float  # semitones up and down
    level: float  # dB up and down
    takes: list[Take]


# ------------------------------------------------------------------------------------------------------------ the sounds
def _chosen(store: Store, idents: list[str]) -> dict[str, set[str]]:
    """The entries that are asked for, by the sound they belong to."""
    chosen: dict[str, set[str]] = {}
    for ident in idents:
        chosen.setdefault(library.get(store, ident)["group"] or ident, set()).add(ident)
    return chosen


def _sound(store: Store, ident: str, chosen: set[str], target: str) -> Sound:
    together = library.takes(store, next(iter(chosen)))
    made = library.made_of(store, together[0]["id"])
    vary = (made["design"].get("vary") or {}) if made else {}
    takes = [_take(store, library.made_of(store, one["id"])["take"] + 1 if one["group"] else 1, one, target) for one in together if one["id"] in chosen]
    return Sound(ident, made["title"] if len(together) > 1 else together[0]["name"], together[0]["loop"], vary.get("pitch", 0), vary.get("gain", 0),
                 sorted(takes, key=lambda take: take.file))


def _take(store: Store, number: int, entry: dict[str, Any], target: str) -> Take:
    wav = files.wav_for_engine(library.path(store, entry["id"]).read_bytes(), loop=entry["loop"])
    channels, rate = files.shape(wav)
    if channels > (most := ENGINES[target].channels):
        raise Problem(422, tr("「{name}」有 {channels} 个声道，放进 {engine} 的声音最多 {most} 个。可以先在别处混成立体声再导入，或导出文件自己处理",
                              name=entry["name"], channels=channels, engine=target, most=most), code="SFX_CHANNELS")
    return Take(entry["id"], f"{NAME}_{number}.wav", entry["name"], entry["durationSec"], channels, rate, wav)


# ----------------------------------------------------------------------------------------------------------- the engines
@dataclass(frozen=True)
class Engine:
    folder: str  # where the sounds lie in a project that an archive is unpacked into
    channels: int  # the most of a take
    asset: Callable[[Sound], dict[str, str]]  # what plays the takes, by its path
    usage: Callable[[Sound], list[str]]
    knobs: tuple[str, str]  # what the engine calls the range of the pitch and that of the level
    shared: Callable[[], Shared] | None = None
    import_with: ImportWith | None = None


def _godot(sound: Sound) -> dict[str, str]:
    streams = "".join(f'[ext_resource type="AudioStream" path="{take.file}" id="{i}"]\n' for i, take in enumerate(sound.takes))
    pool = "".join(f'stream_{i}/stream = ExtResource("{i}")\n' for i in range(len(sound.takes)))
    return {f"{NAME}.tres": f'[gd_resource type="AudioStreamRandomizer" load_steps={len(sound.takes) + 1} format=3]\n\n{streams}\n[resource]\n'
                            f"random_pitch = {2 ** (sound.pitch / 12):.6f}\nrandom_volume_offset_db = {float(sound.level)}\n"
                            f"streams_count = {len(sound.takes)}\n{pool}"}


UNITY_PLAYER = "Assets/AssetStudioSfx/Player"


def _unity(sound: Sound) -> dict[str, str]:
    clips = "".join(f"\n  - {{fileID: 8300000, guid: {unity_guid('sfx', sound.ident, take.file)}, type: 3}}" for take in sound.takes)
    return {f"{NAME}.asset": f"""%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!114 &11400000
MonoBehaviour:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_GameObject: {{fileID: 0}}
  m_Enabled: 1
  m_EditorHideFlags: 0
  m_Script: {{fileID: 11500000, guid: {unity_guid(SHARED, UNITY_PLAYER, "StudioSound.cs")}, type: 3}}
  m_Name: "{NAME}"
  m_EditorClassIdentifier: AssetStudio.Sfx::AssetStudio.Sfx.StudioSound
  takes:{clips}
  pitch: {sound.pitch}
  level: {sound.level}
  loop: {int(sound.loop)}
"""}


def _unity_player() -> Shared:
    root = bridge_scripts() / "sfx" / "unity"
    return Shared(UNITY_PLAYER, {file.name: file for file in sorted(root.iterdir()) if file.suffix in (".cs", ".asmdef")})


def _import_script() -> Path:
    return bridge_scripts() / "sfx" / "unreal" / "import_sounds.py"


def _into_unreal(run_script, destination: str, receipt: dict) -> list[dict]:
    return run_script(_import_script(), {"folder": receipt["path"], "destination": destination})["assets"]


GODOT_CODE = f"""```gdscript
extends Node

@onready var sound: AudioStreamPlayer = $Sound  # Stream: {NAME}.tres

func on_hit() -> void:
	sound.play()
```"""
UNITY_CODE = f"""```csharp
using AssetStudio.Sfx;
using UnityEngine;

public class Hit : MonoBehaviour
{{
    public StudioSoundPlayer sound; // Sound: {NAME}

    public void OnHit() {{ sound.Play(); }}
}}
```"""
UNREAL_CODE = f"""```cpp
UPROPERTY(EditAnywhere)
TObjectPtr<USoundBase> Sound; // {NAME}

UGameplayStatics::PlaySoundAtLocation(this, Sound, GetActorLocation());
```"""


def _unpack() -> str:
    return tr("用资源包时，把压缩包解到工程根目录，编辑器会自己导入。")


def _godot_usage(sound: Sound) -> list[str]:
    return [
        tr("Godot 4.8 以上 · 把 {asset} 放进 {players} 的 {stream}，然后调用 {play}。", asset=f"`{NAME}.tres`", stream="`Stream`", play="`play()`",
           players="`AudioStreamPlayer` / `AudioStreamPlayer2D` / `AudioStreamPlayer3D`"),
        *([] if sound.loop else [tr("短时间里会响好几次时，把 {setting} 调大，后一次就不会切断前一次。", setting="`Max Polyphony`")]), _unpack(), GODOT_CODE]


def _unity_usage(sound: Sound) -> list[str]:
    return [
        tr("Unity 2022.3 以上 · 给物体加上组件 {player}，把 {asset} 放进它的 {sound}，然后调用 {play}。音量、混音组和距离在旁边的 {source} 里调。",
           player="`Studio Sound Player`", asset=f"`{NAME}.asset`", sound="`Sound`", play="`Play()`", source="`Audio Source`"),
        tr("要在物体出现时就开始放，勾选 {setting}。自己的程序集要引用 {assembly}。", setting="`Play On Enable`", assembly="`AssetStudio.Sfx`"), _unpack(), UNITY_CODE]


def _unreal_usage(sound: Sound) -> list[str]:
    return [
        tr("Unreal Engine 5.8 · {asset} 是一个 MetaSound，和其他声音一样用：放进关卡，设到 {component} 上，或在蓝图里用 {call}。", asset=f"`{NAME}`", component="`Audio Component`",
           call="`Play Sound at Location`"),
        tr("直接发送到工程时，资产已经在内容浏览器的 {folder} 里。用压缩包时，解到工程根目录，启用插件 {plugin}，再用 {menu} 运行 {script}；以后更新时再运行一次。", folder="`AssetStudioAssets`",
           plugin="`Python Editor Script Plugin`", menu="`Tools > Execute Python Script`", script=f"`{ENGINES['unreal'].folder}/{_import_script().name}`"), UNREAL_CODE]


ENGINES = {
    "godot": Engine("assetstudio_sfx", 2, _godot, _godot_usage, ("Random Pitch Semitones", "Random Volume Offset dB")),
    "unity": Engine("Assets/AssetStudioSfx/Sounds", 8, _unity, _unity_usage, ("Pitch", "Level"), shared=_unity_player),
    "unreal": Engine("AssetStudio/Sounds", 2, lambda sound: {}, _unreal_usage, ("Pitch Variation", "Level Variation"), import_with=_into_unreal),
}


# -------------------------------------------------------------------------------------------------------------- outwards
def _files(sound: Sound, target: str, grant) -> dict[str, bytes | str]:
    """Everything of a delivery by its path, with `{name}` in the paths and texts."""
    takes = [{"file": take.file, "name": take.name, "seconds": take.seconds, "channels": take.channels, "sampleRate": take.rate} for take in sound.takes]
    said = {"schemaVersion": 1, "id": sound.ident, "name": NAME, "title": sound.title, "target": target, "loop": sound.loop, "pitch": sound.pitch,
            "level": sound.level, "takes": takes, **grant.manifest_fields()}
    return {**{take.file: take.wav for take in sound.takes}, **ENGINES[target].asset(sound), "sound.json": json.dumps(said, ensure_ascii=False, indent=1),
            "README.md": _readme(sound, target, grant.report_line())}


def _readme(sound: Sound, target: str, licence: str) -> str:
    engine = ENGINES[target]
    pitch, level = (f"`{knob}`" for knob in engine.knobs)
    turns = [tr("每次随机换一条，不会连着放同一条。")] if len(sound.takes) > 1 else []
    differ = tr("每次播放的音高上下最多差 {pitch} 个半音，音量上下最多差 {level} dB；在 {at_pitch} 和 {at_level} 里改。",
                pitch=sound.pitch, level=sound.level, at_pitch=pitch, at_level=level) if sound.pitch or sound.level else tr(
        "音高和音量每次播放都一样；想让它们有变化，在 {at_pitch} 和 {at_level} 里设。", at_pitch=pitch, at_level=level)
    rows = "\n".join(f"- `{take.file}`: {take.name} · {take.seconds:.2f} s · {take.channels} ch · {take.rate} Hz" for take in sound.takes)
    return "\n\n".join([
        f"# {sound.title}", *engine.usage(sound), "".join([*turns, differ]), rows,
        tr("这里的文件改过以后，再次发送时不会被覆盖，AssetStudio 会列出改过的是哪些。想一直用自己的设置，复制一份再改。"), licence]) + "\n"


def _engine(target: str) -> Engine:
    if target not in ENGINES:
        raise Problem(422, tr("不支持的引擎 {target}，可用 {names}", target=target, names="、".join(ENGINES)), code="SFX_TARGET")
    return ENGINES[target]


def gathered(store: Store, idents: list[str], target: str) -> list[Sound]:
    """The sounds that these entries belong to, each checked for the engine."""
    return [_sound(store, ident, chosen, target) for ident, chosen in _chosen(store, idents).items()]


def unfolded(sounds: list[Sound], target: str, grant) -> Iterator[tuple[str, bytes | Path, str | None]]:
    """What lies in a project after these sounds were unpacked into it: path, content, and for the file of a take its entry."""
    engine = _engine(target)

    def placed(folder: str, kind: str, ident: str, content: dict, name: str = "") -> Iterator[tuple[str, bytes | Path]]:
        for path, data in unpacked(target, kind, ident, with_name(content, name)).items():
            yield f"{folder}/{path}", data

    for sound in sounds:
        name, entries = first_name("sfx", sound.ident, sound.title), {f"{engine.folder}/{NAME}/{take.file}": take.id for take in sound.takes}
        for path, data in placed(f"{engine.folder}/{NAME}", "sfx", sound.ident, _files(sound, target, grant), name):
            yield path.replace(NAME, name), data, entries.get(path)
    if engine.shared:
        shared = engine.shared()
        for path, data in placed(shared.folder, SHARED, shared.folder, shared.files):
            yield path, data, None
        yield f"{shared.folder}/{RECORD}", shared_record(shared, unpacked=True), None
    if engine.import_with:
        yield f"{engine.folder}/{_import_script().name}", _import_script(), None


def packed(store: Store, idents: list[str], target: str, kind: str | None = None) -> bytes:
    """The entries as a zip: `target` files, in the format `kind` or as WAV, or an engine, to unpack into the root of a project."""
    if target == "files":
        return library.packed(store, idents, kind or "wav")
    _engine(target)
    if kind:
        raise Problem(422, tr("文件格式只有导出文件时才能选，引擎的资源包里总是 WAV"), code="SFX_FORMAT")
    if not 1 <= len(idents) <= library.AT_ONCE:
        raise Problem(422, tr("一次导出 1 到 {most} 个音效", most=library.AT_ONCE))
    sounds = gathered(store, idents, target)
    grant, out = paid_export.authorize_export(store, target=f"sfx_{target}"), io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path, data, _ in unfolded(sounds, target, grant):
            zipped.writestr(path, data.read_bytes() if isinstance(data, Path) else data)
    return out.getvalue()


def send(store: Store, idents: list[str], target: str, project_path: str, *, replaces: str | None = None) -> dict[str, Any]:
    """Puts one sound into a game project, or its new version where the last one is: the receipt of `engine_place.place`."""
    engine, chosen = _engine(target), _chosen(store, idents)
    if len(chosen) != 1:
        raise Problem(422, tr("一次只能发送一个声音的变体，这里有 {count} 个声音。请分开发送", count=len(chosen)), code="SFX_ONE_SOUND")
    ((ident, entries),) = chosen.items()
    sound, grant = _sound(store, ident, entries, target), paid_export.authorize_export(store, target=f"sfx_{target}")
    return place(store, kind="sfx", ident=ident, title=sound.title, target=target, project_path=project_path, grant=grant, replaces=replaces,
                 files=_files(sound, target, grant), shared=(engine.shared(),) if engine.shared else (),
                 import_with=engine.import_with)
