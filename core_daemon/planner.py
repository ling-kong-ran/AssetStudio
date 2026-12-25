from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Mapping, Sequence

from .i18n import tr

HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PlannerValidationError(ValueError):
    """What a person typed or a model answered does not fit: `user_message` is for the user, `detail` (its text for logs
    and agents) says why."""

    def __init__(self, user_message: str, detail: str = "") -> None:
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.detail = detail


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_finite_float(value: Any, min_val: float, max_val: float, field_name: str) -> float:
    if not _is_real_number(value):
        raise PlannerValidationError(tr("字段 {field_name} 必须是有效有限数值", field_name=field_name))
    num = float(value)
    if num < min_val or num > max_val:
        raise PlannerValidationError(tr("字段 {field_name} 超出允许范围 [{min_val}, {max_val}]", field_name=field_name, min_val=min_val, max_val=max_val))
    return num


def validate_finite_int(value: Any, min_val: int, max_val: int | None, field_name: str) -> int:
    if not _is_real_number(value):
        raise PlannerValidationError(tr("字段 {field_name} 必须是有效整数", field_name=field_name))
    fval = float(value)
    ival = int(round(fval))
    if abs(fval - ival) > 1e-6:
        raise PlannerValidationError(tr("字段 {field_name} 必须是整数", field_name=field_name))
    if max_val is None and ival < min_val:
        raise PlannerValidationError(tr("字段 {field_name} 至少为 {min_val}", field_name=field_name, min_val=min_val))
    if max_val is not None and not min_val <= ival <= max_val:
        raise PlannerValidationError(tr("字段 {field_name} 超出允许范围 [{min_val}, {max_val}]", field_name=field_name, min_val=min_val, max_val=max_val))
    return ival


def validate_vec(value: Any, length: int, min_val: float, max_val: float, field_name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise PlannerValidationError(tr("字段 {field_name} 必须是长度为 {length} 的数值数组", field_name=field_name, length=length))
    return [validate_finite_float(item, min_val, max_val, f"{field_name}[{idx}]") for idx, item in enumerate(value)]


def validate_hex_color(value: Any, default: str | None = None) -> str:
    if value is None and default is not None:
        return default.lower()
    if not isinstance(value, str):
        raise PlannerValidationError(tr("颜色值必须是 #RRGGBB 格式的字符串"))
    cleaned = value.strip()
    if not HEX_COLOR_RE.fullmatch(cleaned):
        raise PlannerValidationError(tr("颜色格式无效，请使用 #RRGGBB"))
    return cleaned.lower()


def validate_prompt(prompt: Any) -> str:
    if not isinstance(prompt, str):
        raise PlannerValidationError(tr("提示词必须是文本"))
    cleaned = CONTROL_CHARS_RE.sub("", prompt).strip()
    if not cleaned:
        raise PlannerValidationError(tr("提示词不能为空"))
    return cleaned


def sanitize_name(value: Any, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    cleaned = CONTROL_CHARS_RE.sub("", value).strip()
    cleaned = re.sub(r"[\\/:*?\"<>|]", "_", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    return cleaned or fallback


VFX_PRIMARY_CATEGORIES: tuple[str, ...] = ("战斗特效", "环境特效", "交互特效")


def _should_use_agy() -> bool:
    mode = (os.environ.get("ASSET_STUDIO_PLANNER_MODE") or "auto").strip().lower()
    if mode in ("local", "offline", "deterministic", "fallback"):
        return False
    return True


def plan_scene_edit(
    instruction: str,
    scene_summary: Mapping[str, Any],
    frame: int | None,
    selection_ids: Mapping[str, Any] | None = None,
    *,
    issues: Sequence[Mapping[str, Any]] | None = None,
    sounds: Sequence[Mapping[str, Any]] = (),
    sounds_not_listed: int = 0,
    mode: str = "auto",
    store: Any = None,
) -> list[dict[str, Any]]:
    """Ask the configured dialogue model to return structured scene edit patches. `sounds`: what the library has, without the `sounds_not_listed` older ones."""
    from . import vfx_model
    from .scene_design import schema

    clean_instruction = str(instruction or "").strip()
    issue_list = [dict(i) for i in (issues or []) if isinstance(i, Mapping)]
    if not clean_instruction and not issue_list:
        raise PlannerValidationError(tr("请提供场景修改指令或结构化检查问题"))
    if clean_instruction:
        clean_instruction = validate_prompt(clean_instruction)
    vfx_model.require_model(mode)
    config = vfx_model.active(store)

    def between(*names: str) -> str:
        return "{:g}..{:g}".format(*schema.limits(*names))

    prompt_text = (
        "You are a 3D scene director planner converting an edit request into structured scene patches.\n"
        "Do not use tools, files, or external resources. Return strict JSON only with no markdown or extra text.\n"
        "Output schema:\n"
        "{\"patches\": [\n"
        "  {\"targetId\": \"<row id from scene_summary>\", \"field\": \"startFrame|scale|intensity|color|speed|volume|muted\", "
        "\"op\": \"set|scale|shift\", \"value\": <number|string|boolean>},\n"
        "  {\"targetId\": \"<actor or VFX row id>\", \"sound\": \"<id in the sounds of that row>\", \"field\": \"volume|spread|delay\", "
        "\"op\": \"set|scale|shift\", \"value\": <number>},\n"
        "  {\"addSound\": {\"name\": \"<short name>\", \"frame\": <integer frame>, \"audioIds\": [\"<id from sound_library>\"]}},\n"
        "  {\"addSound\": {\"name\": \"<short name>\", \"frame\": <integer frame>, \"request\": \"<the missing sound in words>\"}}\n"
        "]}\n"
        "Field rules:\n"
        "- VFX rows support: startFrame (int, set/shift), "
        f"scale ({between('items', 'scale')}, set/scale/shift), intensity ({between('items', 'intensity')}, set/scale/shift), "
        "color (#rrggbb, set).\n"
        f"- Actor rows support: startFrame (int, set/shift), speed ({between('actors', 'speed')}, set/scale/shift).\n"
        f"- Audio rows support: startFrame (int, set/shift), volume ({between('audioClips', 'volume')}, set/scale/shift), muted (bool, set).\n"
        "- The sounds of an actor or VFX row play again at every one of their moments (`when`), `plays` times now, and follow the row: "
        f"volume ({between('actors', 'sounds', 'volume')}, set/scale/shift), spread ({between('actors', 'sounds', 'spread')} dB, how much quieter weak moments and chance make it, set/scale/shift), "
        f"delay ({between('actors', 'sounds', 'delay')} frames after the moment, int, set/shift). Change them here when all of them are meant. An audio row with `by` is a single one "
        "of them: changed by itself, it no longer follows.\n"
        "- Only target IDs that exist in scene_summary.\n"
        "- addSound: give audioIds when sound_library has a sound that is what the request describes; of several one is played. "
        "Otherwise give request: what is heard, in the words of the instruction, so that the sound can be made later. Never both.\n"
        + (f"Sound library, without {sounds_not_listed} older ones you cannot see:\n" if sounds_not_listed else "Sound library:\n")
        + f"{json.dumps([dict(one) for one in sounds], ensure_ascii=False)}\n"
        + f"Scene summary:\n{json.dumps(dict(scene_summary), ensure_ascii=False)}\n"
        + f"Target frame (null means whole scene): {json.dumps(frame)}\n"
        + f"Explicit selection IDs: {json.dumps(dict(selection_ids or {}), ensure_ascii=False)}\n"
        + (f"Structured review issues:\n{json.dumps(issue_list, ensure_ascii=False)}\n" if issue_list else "")
        + (f"User instruction: {clean_instruction}\n" if clean_instruction else "")
        + "Return strict JSON only."
    )
    raw = vfx_model.request(config, prompt_text, store=store)
    if not isinstance(raw, Mapping):
        raise PlannerValidationError(tr("场景修改规划结果必须是 JSON 对象"))
    patches = raw.get("patches")
    if not isinstance(patches, list) or not patches or any(not isinstance(p, Mapping) for p in patches):
        raise PlannerValidationError(tr("场景修改规划结果缺少有效的 patches 列表"))
    return [dict(p) for p in patches]
