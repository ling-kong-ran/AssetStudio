"""Rebuild game topology from the archived design without touching its vertices."""

from __future__ import annotations

import json
from pathlib import Path

from ... import texture_plan
from ...store import file_digest
from . import master_source, module_lods, plan


def _recipe_limit(state, source, maximum):
    if state.get("order") and state.get("targetLength"):
        ledger = plan.game_contract(state)
        parts = {c["id"]: int(c["budget"]["triangleBudget"]) for c in ledger["components"]}
        if set(parts) == set(source["order"]):
            return parts
    return {}


def _game_recipes(bundle, density, check):
    recipes = {}
    copies = {}
    for cid in bundle["order"]:
        check()
        original = bundle["recipes"][cid]
        copies[cid] = len(bundle["components"][cid]["placements"])
        recipes[cid] = {k: original[k] for k in ("size", "palette", "solids")}
        # The high/low projection pairs shells by operation identity. Keep
        # the archived join rules even when an older master is re-opened.
        recipes[cid]["constructionVersion"] = original.get("constructionVersion", 1)
        # New sampling schedules are independent of the archive's construction
        # rules. A resumed game recipe without this field keeps its old mesh.
        recipes[cid]["gameSampling"] = 1
        scale = texture_plan.fit_scale(bundle["components"][cid], original["size"])
        if original.get("texturePlan"):
            recipes[cid]["texturePlan"] = texture_plan.fitted(original["texturePlan"], scale)
        if original.get("texturePages"):
            recipes[cid]["texturePages"] = original["texturePages"]
            wanted = original.get("tileSize", 256) * density / original.get("density", 1024)
            recipes[cid]["tileSize"] = texture_plan._side(wanted, 256, 512)
        # Use metres in the fitted scene. Do not upsample any archived images.
        recipes[cid].update(
            purpose="game", density=max(16, min(4096, round(density * scale))), targetDensity=density
        )
    return recipes, copies


def measure_budget(bundle, profile, check):
    """Measure the actual tessellation. A map cannot replace a missing piece of geometry."""
    from ...store import Problem
    from ...i18n import tr

    density = profile["texelDensity"]
    recipes, copies = _game_recipes(bundle, density, check)
    counts = {cid: module_lods._count(module_lods.detail_shells(rec)) for cid, rec in recipes.items()}
    total = sum(counts[cid] * n for cid, n in copies.items())
    if total <= 0 or any(not n or not counts[cid] for cid, n in copies.items()):
        raise Problem(422, tr("模型中没有可见网格"))
    parts, sampling = {}, {}
    for cid, recipe in recipes.items():
        check()
        # Use the largest stretch along any axis of any copy. One texel of
        # the delivery surface bounds a change to the sampled outer profile.
        stretch = max(dim / original for placement in bundle["components"][cid]["placements"]
                      for dim, original in zip(placement["sizeYUp"], recipe["size"], strict=True))
        target = max(1, round(profile["maxTriangles"] * counts[cid] / total))
        selected = module_lods.fit_budget({**recipe, "target": target},
                                          max_deviation=1 / (density * stretch), check=check)
        sampling[cid] = selected.get("resolutions", {})
        parts[cid] = module_lods._count(module_lods.detail_shells(selected))
    return {"parts": parts, "sampling": sampling, "maxTriangles": sum(parts[k] * n for k, n in copies.items())}


def _write_low(state, bundle, out, targets, density, check):
    """Allocate the total across prototypes, including all their instances."""
    maximum, shares = targets
    recipes, copies = _game_recipes(bundle, density, check)
    budget = state.get("budget") or {}
    if "sampling" in budget:
        if (budget["recipeSha256"] != state["master"]["recipeSha256"]
                or budget["sampling"].keys() != recipes.keys() or budget["texelDensity"] != density):
            raise master_source._failure()
        for cid, recipe in recipes.items():
            recipe["resolutions"] = budget["sampling"][cid]
        meshes = {cid: module_lods.detail_shells(rec) for cid, rec in recipes.items()}
        counts = {cid: module_lods._count(mesh) for cid, mesh in meshes.items()}
        if counts != budget["parts"] or sum(counts[k] * n for k, n in copies.items()) != maximum:
            raise master_source._failure()
        return recipes, meshes
    initial = {cid: module_lods._count(module_lods.detail_shells(rec)) for cid, rec in recipes.items()}
    total = sum(n * copies[c] for c, n in initial.items())
    target = maximum
    originals = recipes
    for _ in range(3):
        check()
        if total > maximum:
            recipes = next(
                module_lods._selections(originals, copies, [target], plans=True, shares=shares, check=check)
            )
        meshes = {cid: module_lods.detail_shells(rec) for cid, rec in recipes.items()}
        realised = sum(module_lods._count(m) * copies[cid] for cid, m in meshes.items())
        if realised <= maximum or realised >= total:
            break
        # Mixed resolution joins and boolean cuts can change the exact
        # savings. Feed back only the measured overrun before exporting.
        target = max(1, target - (realised - maximum))
        total = realised
    return recipes, meshes


def export_parts(bundle, meshes, out, destination, check, *, phase="shape", extras=None, volume_pages=None, reused=None):
    """Use the same prototype splice as downstream UV, bake and paint."""
    from .game_surface import _export_selective_parts

    return _export_selective_parts(
        bundle, meshes, out, destination, check,
        phase=phase, extras=extras, volume_pages=volume_pages, reused_glbs=reused,
    )


def retopologize(state, source, stats, budget, ctx):
    """The game topology has its own mesh files, quad loops and sampling rates."""
    import numpy as np

    from . import deliver_steps as ds
    from . import game_outline, sample_repair

    bundle = master_source.load_recipe(state.get("master"), source)
    if not bundle:
        return None
    folder = ctx.new_dir()
    limit = int(budget["maxTriangles"])
    targets = (limit, {} if "sampling" in (state.get("budget") or {}) else _recipe_limit(state, bundle, limit))
    recipes, meshes = _write_low(state, bundle, folder, targets, int(budget["texelDensity"]), ctx.check_cancelled)
    copies = {cid: len(bundle["components"][cid]["placements"]) for cid in meshes}
    sampling = sample_repair.refine(recipes, meshes, copies, limit, ctx.check_cancelled)
    if sampling:
        ctx.log(f"retopo: prototype sampling checks {sampling}")
    masks, anchors = ds._silhouettes(source)
    minimum = ds.stage_quality.load_stage_thresholds("lod")["minSilhouetteIoUPct"]
    pivots = ds._mesh_pivots(source)
    changes = {}
    reused = {}
    path = folder / "game.glb"
    while True:
        game = {**bundle, "recipes": recipes}
        prototypes = export_parts(game, meshes, folder / "geometry", path, ctx.check_cancelled, reused=reused)
        ds._verify_mesh_pair(pivots, path)
        actual = ds._measure_glb_mesh_stats(path)
        if actual["quadRatio"] < budget["quadRatioMin"] or actual["triangles"] > limit:
            ctx.log(f"retopo: candidate {actual['triangles']} triangles, "
                    f"quad ratio {actual['quadRatio']}, testing general solver")
            return None
        low, _ = ds._silhouettes(path, anchors)
        scores = {
            k: float(100 * np.count_nonzero(m & low[k]) / max(1, np.count_nonzero(m | low[k])))
            for k, m in masks.items()
        }
        iou = {k: round(v, 2) for k, v in scores.items()}
        if min(scores.values()) >= minimum:
            break
        ctx.log(f"retopo: discarded a silhouette change {iou}")
        if changes:
            return None  # The reallocated derivative also failed its real GLB check.
        repair = game_outline.repair(
            recipes, meshes, bundle["components"], limit, masks, low, anchors, minimum, ctx.check_cancelled
        )
        if not repair:
            return None
        recipes, meshes, changes = repair
        ctx.log(f"retopo: recovering projected detail {changes}")
        reused = {cid: Path(row["glbPath"]) for cid, row in prototypes.items() if cid not in changes}
        changed_recipes = {cid: recipes[cid] for cid in changes}
        changed_meshes = {cid: meshes[cid] for cid in changes}
        available = limit - sum(module_lods._count(meshes[cid]) * copies[cid] for cid in reused)
        sampling.update(sample_repair.refine(changed_recipes, changed_meshes, copies, available, ctx.check_cancelled))
        recipes.update(changed_recipes)
        meshes.update(changed_meshes)
    game_path = folder / "game.json"
    game_path.write_text(
        json.dumps(game, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    info = {
        "path": str(path),
        "sha256": file_digest(path),
        "triangles": actual["triangles"],
        "sourcePath": str(source),
        "sourceTriangles": stats["triangles"],
        "masterSha256": bundle["master"],
        "quadRatio": actual["quadRatio"],
        "retopo": True,
        "method": "analytic",
        "sampleRepairs": sampling,
        **({"outlineRepairs": changes} if changes else {}),
        "silhouetteIoUPct": iou,
        "recipePath": str(game_path),
        "recipeSha256": file_digest(game_path),
        "qaRound": int(state.get("qaRound") or 0),
    }
    ctx.log(f"retopo: {stats['triangles']} -> {actual['triangles']} triangles, silhouette {iou}")
    return {
        "low": info,
        "history": [
            {
                "node": "retopo",
                "retopo": True,
                "triangles": actual["triangles"],
                "qaRound": info["qaRound"],
                "method": "analytic",
            }
        ],
    }


def load_game(state):
    master = state.get("master") or {}
    low = state.get("low") or {}
    if low.get("method") != "analytic":
        return None
    if low.get("masterSha256") != master.get("sha256"):
        raise master_source._failure()
    for key, sha in (("path", "sha256"), ("recipePath", "recipeSha256")):
        path = Path(low[key])
        if not path.is_file() or file_digest(path) != low[sha]:
            raise master_source._failure()
    saved = json.loads(Path(low["recipePath"]).read_text(encoding="utf8"))
    if saved.get("master") != master["sha256"] or any(r["purpose"] != "game" for r in saved["recipes"].values()):
        raise master_source._failure()
    # Unversioned checkpoints predate continuous strips and joined rods.
    # Restore the original UV stream and face order when resuming them.
    for recipe in saved["recipes"].values():
        recipe.setdefault("constructionVersion", 1)
    return saved
