from __future__ import annotations

import math
import re
from typing import Any

from .i18n import tr

MAX_PROMPT_LENGTH = 2000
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


def validate_finite_int(value: Any, min_val: int, max_val: int, field_name: str) -> int:
    if not _is_real_number(value):
        raise PlannerValidationError(tr("字段 {field_name} 必须是有效整数", field_name=field_name))
    fval = float(value)
    ival = int(round(fval))
    if abs(fval - ival) > 1e-6:
        raise PlannerValidationError(tr("字段 {field_name} 必须是整数", field_name=field_name))
    if ival < min_val or ival > max_val:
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
    if len(cleaned) > MAX_PROMPT_LENGTH:
        raise PlannerValidationError(tr("提示词过长，最多允许 {MAX_PROMPT_LENGTH} 个字符", MAX_PROMPT_LENGTH=MAX_PROMPT_LENGTH))
    return cleaned


def sanitize_name(value: Any, fallback: str, max_len: int = 60) -> str:
    if not isinstance(value, str):
        return fallback[:max_len]
    cleaned = CONTROL_CHARS_RE.sub("", value).strip()
    cleaned = re.sub(r"[\\/:*?\"<>|]", "_", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    if not cleaned:
        return fallback[:max_len]
    return cleaned[:max_len]


VFX_PRIMARY_CATEGORIES: tuple[str, ...] = ("战斗特效", "环境特效", "交互特效")
