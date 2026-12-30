"""Measure game meshes against the selected platform. No generation session is involved."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import deliver
from .i18n import tr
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
        f"This counts the mesh that is delivered. It can be made from a mesh of any size: model_3d refine decimate or quad_retopo reduces "
        f"one, and with preserve_uv=true, bake_maps=true the relief that is lost goes into its normal and AO maps."
    )


def measure(path: Path, *, master, category, platform, check):
    """The workflow and inspector measure the same verified input, counting every placement."""
    from .workflow.model3d import game_mesh, master_source, plan

    check()
    categories = plan.CATEGORIES
    if not isinstance(category, str) or category not in categories:
        raise Problem(422, tr("不支持的资产类别：{category}（可选 {categories}）", category=str(category),
                              categories=", ".join(categories)))
    if platform not in ("pc", "mobile"):
        raise Problem(422, tr("不支持的目标平台：{platform}（可选 pc / mobile）", platform=str(platform)))
    profile = deliver.resolve_budget(category, platform)
    bundle = master_source.load_recipe(master, path)
    if bundle:
        measured = game_mesh.measure_budget(bundle, profile, check)
        measured.update(recipeSha256=master["recipeSha256"], texelDensity=profile["texelDensity"])
    else:
        from . import engine_lods

        measured = engine_lods.measure_triangles(path, profile["maxTriangles"], check)
    check()
    return {"category": category, "platform": platform, "source": "geometry",
            "lodLevels": profile["lodLevels"], **measured}


def estimate(store: Store, *, asset_id: str, platform: str, category: str) -> dict[str, Any]:
    """Resolve a library revision like the derivative workflow, never by display name."""
    from . import model_masters
    from .workflow import procs
    from .workflow.model3d import master_source

    store.check_asset_access(asset_id)
    pair = model_masters.lookup(store, asset_id, verify=True)
    if pair and pair["version"]:
        digest = pair["masterId"][4:]
        path = Path(pair["previewPath"])
        manifest = master_source.source_root(store, digest) / (pair["version"] + ".json")
        master = {**pair, "path": str(path), "sha256": digest, "previewSha256": digest,
                  "recipePath": str(manifest), "recipeSha256": pair["version"]}
        result = measure(path, master=master, category=category, platform=platform, check=procs.check_stop)
    else:
        with store.open_asset_path(pair["masterId"] if pair else asset_id) as path:
            result = measure(path, master=None, category=category, platform=platform, check=procs.check_stop)
    return {"ok": True, **{k: result[k] for k in ("source", "category", "platform", "maxTriangles")}}
