"""Local topology migration for older checkpoints with procedural UV0 only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ... import component_assembly, solid_model, solid_surfaces, stage_quality
from ...store import file_digest
from . import assemble, module_lods


def reconstruct(state, source, stats, budget, ctx):
    """Try a newer solid kernel on only the defective prototypes.

    This can repair e.g. interior caps left by a previous extrusion kernel.
    Never use it for changed or projected inputs, or to alter the master.
    All unaffected prototypes are reused byte-for-byte. A fresh projection
    is unnecessary when the exact same metric UV material is retained.
    """
    if (
        (state.get("master") or {}).get("recipePath")
        or not module_lods._matches(state, source)
        or (state.get("baked") or {}).get("baked")
    ):
        return None
    problems = [p for p in (state.get("qa") or {}).get("faults", []) if p.get("fix") == "retopo"]
    if not problems or any(p.get("check") != "topology" for p in problems):
        return None
    owners = state["assembly"]["owners"]
    ids = {owners.get(f.get("part")) for f in problems}
    if not ids or None in ids:
        return None
    from . import deliver_steps as ds

    built = dict(state["built"])
    folder = ctx.new_dir()
    for i, cid in enumerate(sorted(ids)):
        ctx.check_cancelled()
        old = built[cid]
        recipe = json.loads(Path(old["constructionPath"]).read_bytes())
        if recipe.get("purpose") == "highpoly":
            return None
        shells = solid_model.construct(recipe["solids"], recipe["size"], resolutions=recipe.get("resolutions"))
        data = solid_surfaces.export_glb(
            shells, recipe["palette"], texels_per_metre=recipe["density"], tile_size=recipe.get("tileSize", 256)
        )
        new = folder / f"corrected_{i}.glb"
        new.write_bytes(data)
        if file_digest(new) == old["sha256"] or stage_quality.check_uvs(new)["defects"]:
            return None
        built[cid] = {**old, "glbPath": str(new)}
    items, _, missing = assemble.assembly_items({**state, "built": built})
    if missing:
        return None
    path = folder / "local_repair.glb"
    component_assembly.assemble_components(items, path)
    ds._verify_mesh_pair(ds._mesh_pivots(source), path)
    actual = ds._measure_glb_mesh_stats(path)
    if (
        actual["quadRatio"] < budget["quadRatioMin"]
        or stage_quality.check_topology(path, max_triangles=budget["maxTriangles"])["defects"]
    ):
        return None
    masks, anchors = ds._silhouettes(source)
    low, _ = ds._silhouettes(path, anchors)
    iou = {
        k: round(float(100 * np.count_nonzero(m & low[k]) / max(1, np.count_nonzero(m | low[k]))), 2)
        for k, m in masks.items()
    }
    if min(iou.values()) < stage_quality.load_stage_thresholds("lod")["minSilhouetteIoUPct"]:
        return None
    result = {
        "path": str(path),
        "sha256": file_digest(path),
        "triangles": actual["triangles"],
        "sourcePath": str(source),
        "sourceTriangles": stats["triangles"],
        "quadRatio": actual["quadRatio"],
        "method": "localRepair",
        "retopo": False,
        "repairedParts": sorted(ids),
        "changedPrototypes": sorted(ids),
        "silhouetteIoUPct": iou,
        "qaRound": int(state["qaRound"]),
    }
    ctx.log(f"retopo: repaired {sorted(ids)}, retained UVs and materials, silhouette {iou}")
    return {"low": result, "history": [{"node": "retopo", "method": "localRepair", "parts": sorted(ids)}]}


def selective_retopologize(state, source, stats, budget, ctx):
    """Selectively re-sample and re-splice only QA-faulted analytic prototypes.

    Leaves untouched prototypes intact so downstream `low_uv`, `bake`, and `paint`
    reuse unchanged prototype UV/bake/paint artifacts byte-for-byte.
    """
    from . import deliver_steps as ds
    from . import game_mesh, master_source, sample_repair

    game = game_mesh.load_game(state)
    master = master_source.load_recipe(state.get("master"), source)
    if not game or not master:
        return None
    problems = [p for p in (state.get("qa") or {}).get("faults", []) if p.get("fix") == "retopo"]
    if not problems:
        return None
    owners = (state.get("assembly") or {}).get("owners") or {}
    faulty = {owners.get(f.get("part"), f.get("part")) for f in problems if f.get("part")}
    faulty.discard(None)
    if not faulty or not faulty.issubset(set(game["order"])) or len(faulty) >= len(game["order"]):
        return None

    limit = int(budget["maxTriangles"])
    recipes = {cid: dict(game["recipes"][cid]) for cid in game["order"]}
    meshes = {cid: module_lods.detail_shells(recipes[cid]) for cid in game["order"]}
    copies = {cid: len(game["components"][cid]["placements"]) for cid in game["order"]}

    # Refine only the faulty subset while leaving untouched prototypes unchanged.
    subset_recipes = {cid: recipes[cid] for cid in faulty}
    subset_meshes = {cid: meshes[cid] for cid in faulty}
    subset_copies = {cid: copies[cid] for cid in faulty}
    untouched_tris = sum(module_lods._count(meshes[cid]) * copies[cid] for cid in game["order"] if cid not in faulty)
    subset_limit = max(12, limit - untouched_tris)

    sampling = sample_repair.refine(subset_recipes, subset_meshes, subset_copies, subset_limit, ctx.check_cancelled)
    if not any(info.get("repaired") for info in (sampling or {}).values()):
        return None
    for cid in faulty:
        recipes[cid] = subset_recipes[cid]
        meshes[cid] = subset_meshes[cid]

    folder = ctx.new_dir()
    updated_game = {**game, "recipes": recipes}
    path = folder / "game.glb"
    game_mesh.export_parts(updated_game, meshes, folder / "geometry", path, ctx.check_cancelled)
    ds._verify_mesh_pair(ds._mesh_pivots(source), path)
    actual = ds._measure_glb_mesh_stats(path)
    if actual["quadRatio"] < budget["quadRatioMin"] or actual["triangles"] > limit:
        return None
    masks, anchors = ds._silhouettes(source)
    low_masks, _ = ds._silhouettes(path, anchors)
    iou = {
        k: round(float(100 * np.count_nonzero(m & low_masks[k]) / max(1, np.count_nonzero(m | low_masks[k]))), 2)
        for k, m in masks.items()
    }
    if min(iou.values()) < stage_quality.load_stage_thresholds("lod")["minSilhouetteIoUPct"]:
        return None
    game_path = folder / "game.json"
    game_path.write_text(
        json.dumps(updated_game, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    info = {
        "path": str(path),
        "sha256": file_digest(path),
        "triangles": actual["triangles"],
        "sourcePath": str(source),
        "sourceTriangles": stats["triangles"],
        "masterSha256": master["master"],
        "quadRatio": actual["quadRatio"],
        "retopo": True,
        "method": "analytic",
        "repairedParts": sorted(faulty),
        "changedPrototypes": sorted(faulty),
        "sampleRepairs": {**((state.get("low") or {}).get("sampleRepairs") or {}), **(sampling or {})},
        "silhouetteIoUPct": iou,
        "recipePath": str(game_path),
        "recipeSha256": file_digest(game_path),
        "qaRound": int(state.get("qaRound") or 0),
    }
    ctx.log(f"retopo: selectively repaired prototypes {sorted(faulty)} (silhouette {iou})")
    return {
        "low": info,
        "history": [{"node": "retopo", "method": "analytic", "selective": True, "parts": sorted(faulty)}],
    }
