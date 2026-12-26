"""What the settings of a project of Unity say: its render pipeline, its version and its colour space."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..editor_versions import series_of
from ..i18n import tr
from ..store import Problem

URP = "com.unity.render-pipelines.universal"
BINARY = "UNITY_SETTINGS_BINARY"
PIPELINE_SCRIPT = "bf2edee5c58d82540a51f03df9d42094"  # of the settings of URP


@dataclass(frozen=True)
class Pipeline:
    kind: Literal["urp", "built-in", "other"]
    settings: str = ""  # those of URP, as text


def text(folder: Path, name: str) -> str:
    """A file of the settings, or "" where there is none yet."""
    file = folder / "ProjectSettings" / name
    if not file.is_file():
        return ""
    raw = file.read_bytes()
    if name.endswith(".asset") and not raw.startswith(b"%YAML"):
        raise Problem(422, tr("工程的 {file} 是二进制的，读不出它用哪种渲染管线。请在 {place} 把 {option} 改成 {value}，保存工程后再发送。", file=f"`ProjectSettings/{name}`",
                              place="`Project Settings › Editor`", option="`Asset Serialization › Mode`", value="`Force Text`"), code=BINARY)
    return raw.decode("utf-8", "replace")


def version(folder: Path) -> tuple[str, tuple[int, int]] | None:
    """The version of Unity a project is made with, as it says it and as numbers. None where it does not say."""
    said = re.search(r"^m_EditorVersion: *(\S+)", text(folder, "ProjectVersion.txt"), re.M)
    return (said[1], series_of(said[1], "unity") or (0, 0)) if said else None


def _asset(folder: Path, guid: str) -> str | None:
    for place in ("Assets", "Packages"):
        for meta in (folder / place).rglob("*.asset.meta"):
            if guid in meta.read_text(encoding="utf-8", errors="replace"):
                return meta.with_suffix("").read_text(encoding="utf-8", errors="replace")
    return None


def pipeline(folder: Path) -> Pipeline:
    used = re.findall(r"^ *(?:m_CustomRenderPipeline|customRenderPipeline): \{fileID: \d+, guid: (\w{32})", text(folder, "GraphicsSettings.asset") + text(folder, "QualitySettings.asset"), re.M)
    if not used:
        return Pipeline("built-in")
    for guid in dict.fromkeys(used):
        found = _asset(folder, guid)
        if found and re.search(rf"^ *m_Script: \{{fileID: \d+, guid: {PIPELINE_SCRIPT}", found, re.M):
            return Pipeline("urp", found)
    return Pipeline("other")


def gamma(folder: Path) -> list[str]:
    """What to say of a project whose colours are not worked out as light."""
    if not re.search(r"^ *m_ActiveColorSpace: 0", text(folder, "ProjectSettings.asset"), re.M):
        return []
    return [tr("工程的颜色空间是 {gamma}，明暗会和应用里差很多。请在 {place} 改成 {linear}。", gamma="`Gamma`", place="`Project Settings › Player › Color Space`", linear="`Linear`")]
