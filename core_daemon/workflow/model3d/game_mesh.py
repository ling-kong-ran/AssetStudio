"""Rebuild game topology from the archived design without touching its vertices."""

from __future__ import annotations

import json
from pathlib import Path

from ... import component_assembly, texture_plan
from ...solid_surfaces import export_glb
from ...store import file_digest
from . import assemble, master_source, module_lods, plan


def _recipe_limit(state, source, maximum):
    if state.get("order") and state.get("targetLength"):
        ledger = plan.game_contract(state)
        parts = {c["id"]: int(c["budget"]["triangleBudget"]) for c in ledger["components"]}
        if set(parts) == set(source["order"]):
            return parts
    return {}


def _write_low(state, bundle, out, targets, density, check):
    """Allocate the total across prototypes, including all their instances."""
    maximum, shares = targets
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


def export_parts(bundle, meshes, out, destination, check, *, phase="shape", extras=None, volume_pages=None):
    out.mkdir(parents=True, exist_ok=True)
    built = {}
    for i, cid in enumerate(bundle["order"]):
        check()
        recipe = bundle["recipes"][cid]
        path = out / f"prototype_{i}.glb"
        ext = extras(cid, meshes[cid]) if extras else {}
        path.write_bytes(
            export_glb(
                meshes[cid],
                recipe["palette"],
                stage=phase,
                texels_per_metre=recipe["density"],
                tile_size=recipe.get("tileSize", 256),
                **ext,
            )
        )
        built[cid] = {"glbPath": str(path)}
    items, owners, missing = assemble.assembly_items({**bundle, "built": built})
    if missing:
        raise ValueError("missing prototypes: " + str(missing))
    if all(r.get("constructionVersion", 1) >= 2 for r in bundle["recipes"].values()):
        module_lods.retain_frame(items, owners, bundle["recipes"], meshes)
    component_assembly.assemble_components(
        items, destination, joint_specs=bundle.get("joints"), authoring=phase == "maps"
    )
    if phase == "maps" and bundle.get("surfaceProfile"):
        from ... import finish_layers

        if bundle["surfaceProfile"] not in finish_layers.SUPPORTED:
            raise ValueError("unknown surface layer version")
        finish_layers.write(
            destination,
            destination,
            check,
            joints=bundle.get("joints"),
            authoring=True,
            profile=bundle["surfaceProfile"],
            volume_pages=volume_pages,
        )


def retopologize(state, source, stats, budget, ctx):
    """The game topology has its own mesh files, quad loops and sampling rates."""
    import numpy as np

    from . import deliver_steps as ds
    from . import sample_repair

    bundle = master_source.load_recipe(state.get("master"), source)
    if not bundle:
        return None
    folder = ctx.new_dir()
    limit = int(budget["maxTriangles"])
    targets = (limit, _recipe_limit(state, bundle, limit))
    recipes, meshes = _write_low(state, bundle, folder, targets, int(budget["texelDensity"]), ctx.check_cancelled)
    copies = {cid: len(bundle["components"][cid]["placements"]) for cid in meshes}
    sampling = sample_repair.refine(recipes, meshes, copies, limit, ctx.check_cancelled)
    if sampling:
        ctx.log(f"retopo: prototype sampling checks {sampling}")
    game = {**bundle, "recipes": recipes}
    path = folder / "game.glb"
    export_parts(game, meshes, folder / "geometry", path, ctx.check_cancelled)
    ds._verify_mesh_pair(ds._mesh_pivots(source), path)
    actual = ds._measure_glb_mesh_stats(path)
    if actual["quadRatio"] < budget["quadRatioMin"] or actual["triangles"] > limit:
        ctx.log(f"retopo: analytic candidate needs {actual['triangles']} triangles, testing general solver")
        return None
    masks, anchors = ds._silhouettes(source)
    low, _ = ds._silhouettes(path, anchors)
    iou = {
        k: round(100 * np.count_nonzero(m & low[k]) / max(1, np.count_nonzero(m | low[k])), 2)
        for k, m in masks.items()
    }
    if min(iou.values()) < ds.stage_quality.load_stage_thresholds("lod")["minSilhouetteIoUPct"]:
        ctx.log(f"retopo: discarded a silhouette change {iou}")
        return None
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
