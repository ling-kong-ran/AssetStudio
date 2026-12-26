"""How many triangles a model is meant to have: the number the model that answers questions suggests for a request, and the
line that tells an agent about the one the person confirmed."""
from __future__ import annotations

import io
from typing import Any

from . import ai, quality_render
from .deliver import load_game_budgets
from .i18n import current_locale, tr
from .references import sent_picture
from .store import Problem, Store


def budget_text(budget: dict[str, Any] | None) -> str | None:
    if not isinstance(budget, dict):
        return None
    max_tris = budget.get("maxTriangles")
    if not isinstance(max_tris, (int, float)) or int(max_tris) <= 0:
        return None
    cat = str(budget.get("category") or budget.get("categoryLabel") or "").strip()
    plat = str(budget.get("platform") or "").strip().lower()
    plat_lbl = "Mobile" if plat == "mobile" else ("PC" if plat == "pc" else plat)
    parts = [p for p in (plat_lbl, cat) if p]
    lods = budget.get("lodLevels")
    lod_str = ""
    if isinstance(lods, list) and lods:
        lod_str = ", LOD: " + "/".join(f"{round(float(x) * 100)}%" for x in lods if isinstance(x, (int, float)))
    prefix = f"{' / '.join(parts)}, " if parts else ""
    return (
        f"- Target delivery budget (confirmed): {prefix}final low-poly <= {int(max_tris):,} tris{lod_str}. "
        f"Workflow: build a clean high-poly mesh with crisp silhouettes & bevels first (do not sacrifice detail early), "
        f"then retopo/decimate and bake normal/AO maps (e.g. model_3d refine decimate/quad_retopo with preserve_uv=true, bake_maps=true) to meet the cap."
    )


def estimate(
    store: Store,
    *,
    prompt: str = "",
    platform: str = "pc",
    image_base64: str | None = None,
    asset_id: str | None = None,
) -> dict[str, Any]:
    """What the model that answers questions takes for a fitting number of triangles of the finished model. It is shown the one in the
    library that `asset_id` names."""
    clean_prompt = str(prompt or "").strip()
    plat = str(platform or "").strip().lower()
    if plat not in ("pc", "mobile"):
        raise Problem(422, tr("无效的目标平台：{platform}（可选：pc, mobile）", platform=platform))
    valid_cats = tuple(load_game_budgets()["categories"])

    files: dict[str, Any] = {}
    if image_base64 and str(image_base64).strip():
        try:
            im = sent_picture(str(image_base64))
            im.thumbnail((512, 512))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            files["study.png"] = buf.getvalue()
        except Exception as exc:
            raise Problem(422, tr("参考图无法解码：{exc}", exc=exc)) from exc

    asset_note = ""
    if asset_id and str(asset_id).strip():
        rec = store.asset(str(asset_id).strip())
        if isinstance(rec, dict):
            asset_note = f"Editing existing asset: {rec.get('name') or asset_id}."
            with store.open_asset_path(rec["id"]) as path:
                try:
                    sides = quality_render.both_sides(path)
                except ValueError as exc:
                    raise Problem(422, tr("模型中没有可见网格")) from exc
            files.update({f"model_{side}.png": picture for side, picture in sides.items()})
            asset_note += " model_front.png and model_behind.png show it as it is now."

    if not clean_prompt and not files:
        raise Problem(422, tr("估算建模预算至少需要提供文字描述、参考图或已有资产"))

    locale = current_locale()
    reason_lang = "Chinese" if locale.startswith("zh") else locale
    eval_lines = [
        "Evaluate a realistic game-ready final low-poly triangle cap (after high-poly sculpt + retopo/normal bake) for this 3D asset.",
        f"Target platform: {plat.upper()}.",
        *(["Inspect study.png for visual complexity."] if "study.png" in files else []),
        *([asset_note] if asset_note else []),
        *([f"User request: {clean_prompt}"] if clean_prompt else []),
        "Account for visible geometry, instance counts, intended viewing distance and the target platform.",
        f'Return ONLY valid JSON: {{"maxTriangles": <int, 500 or more>, "category": "<one of: {", ".join(valid_cats)}>", "lodLevels": [1.0, 0.5, 0.25, 0.1], "reason": "<one concise sentence in {reason_lang}>"}}',
    ]

    def check(raw: dict[str, Any]) -> dict[str, Any]:
        most, kind, lods = raw.get("maxTriangles"), raw.get("category"), raw.get("lodLevels")
        if type(most) not in (int, float) or most < 500:
            raise ValueError(f'"maxTriangles" must be a number of 500 or more, not {most!r}')
        if kind not in valid_cats:
            raise ValueError(f'"category" must be one of {", ".join(valid_cats)}, not {kind!r}')
        if not isinstance(lods, list) or not lods or any(type(x) not in (int, float) or not 0 < x <= 1 for x in lods):
            raise ValueError('"lodLevels" must be a list of shares above 0 and up to 1')
        return {"category": kind, "maxTriangles": round(most), "lodLevels": [round(max(0.05, x), 2) for x in lods],
                "reason": str(raw.get("reason") or "").strip()}

    try:
        found = ai.ask(ai.here(store), "\n".join(eval_lines), check, files=files).value
    except Problem as exc:
        raise Problem(exc.status, tr("无法取得智能体预算估算：{exc}", exc=exc), code=exc.code) from exc
    return {"ok": True, "source": "agent", "platform": plat, **found}
