"""Optional procedural tracks. Only the resulting ordinary design or section keys enter the solver and the library."""

from __future__ import annotations

import hashlib
import json

from .. import blender, script_check
from ..formats import SpecError
from ..i18n import tr
from ..store import Problem


def help_for(variable):
    return (f"Instead of {variable} you can give script, a string of Blender Python computing {variable}. "
            f"The variable {variable} starts as the previous {variable} or None. Set it to plain JSON data of that same format. "
            "The script runs in a separate empty Blender with bpy. math, mathutils and numpy are available. "
            "Files, processes and network access are not part of this interface. The host checks the script and the resulting data.")


def compute(store, script, *, variable, before):
    if not isinstance(script, str) or not script.strip():
        raise Problem(422, tr("请填写生成动作数据的 Blender 脚本"), code="MOTION_DESIGN")
    return blender.compose(script, variable=variable, before=before, what=tr("用 Blender 计算动作轨道"), store=store)


def expanded(store, raw, *, variable, before, other, optional=()):
    """A resumed planning step sees the same computed keys, including when the original script used random numbers."""
    if not isinstance(raw, dict) or "script" not in raw:
        return raw, []
    if raw.keys() - set(optional) != {"script", *other}:
        return None, [SpecError("script", f"script 代替 {variable}，不能与其他动作数据同时提交")]
    from ..workflow import gates

    def generate():
        return compute(store, raw["script"], variable=variable, before=before)

    try:
        if ctx := gates.current():
            key = hashlib.sha256(json.dumps([raw["script"], variable, before], ensure_ascii=False).encode()).hexdigest()
            result = ctx.kept(f"motion:computed:{gates.task_id()}:{key}", generate)
        else:
            result = generate()
    except (blender.Crashed, blender.TimedOut, blender.NotInstalled):
        raise
    except Problem as exc:
        if exc.code not in (script_check.CODE, "MOTION_DESIGN"):
            raise
        return None, [SpecError("script", str(exc))]
    except blender.BlenderError as exc:
        return None, [SpecError("script", str(exc))]
    return {**{key: value for key, value in raw.items() if key != "script"}, variable: result}, []
