"""Recompile analytic detail levels without collapsing UV or joint boundaries."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import defaultdict
from dataclasses import replace
from itertools import product
from math import gcd
from pathlib import Path

import numpy as np

from ... import component_assembly
from ...solid_model import CONSTRUCTION_VERSION, SMOOTH_SIDES
from ...solid_surfaces import export_glb
from . import assemble, lod_sweeps, plan
from .geometry_cache import geometry


def _count(shells):
    return sum(len(s.faces) // 3 if s.facets else 2 * len(s.faces) for s in shells)


def _same_finishes(original, variant):
    """Preserve a finish on each copy even if it exists elsewhere in the prototype."""
    return len(original) == len(variant) and all(
        a.joined == b.joined and set(a.finishes) == set(b.finishes) for a, b in zip(original, variant)
    )


# Axes and diagonals alone miss changes between them. Sample the intermediate
# directions too, keeping one unit vector for each pair of opposite rays.
_DIRECTIONS = np.array([v for v in product(range(-2, 3), repeat=3) if v > (0, 0, 0) and gcd(*v) == 1], float).T
_DIRECTIONS /= np.linalg.norm(_DIRECTIONS, axis=0)


def _points_in_frame(shell, source, size):
    if shell.frame == source.frame:
        return shell.points
    lo, hi = np.asarray(shell.frame)
    a, b = np.asarray(source.frame)
    return shell.points * (hi - lo) / (b - a) + ((hi + lo) - (a + b)) * 0.5 * np.asarray(size) / (b - a)


def _envelope(group, reference, size):
    """Extremes of the actual vertices, expressed in the unsimplified part's frame."""
    low = np.full(_DIRECTIONS.shape[1], np.inf)
    high = -low
    for shell in group:
        points = _points_in_frame(shell, reference, size)
        # Keep the temporary projection matrix small even for large fields.
        for start in range(0, len(points), 4096):
            along = points[start : start + 4096] @ _DIRECTIONS
            low = np.minimum(low, along.min(0))
            high = np.maximum(high, along.max(0))
    return np.array([low, high])


def _outline_cost(original, size):
    """Compare the displaced outer strip against one triangle's share of projected area."""
    envelope = _envelope(original, original[0], size)
    span = (envelope[1] - envelope[0]).max()
    density = _count(original) / len(original) / span

    def cost(variant):
        return density * np.max(np.abs(envelope - _envelope(variant, original[0], size)))

    return cost


def _groups(recipe, level):
    grouped = defaultdict(list)
    for shell in geometry(
        recipe["solids"],
        recipe["size"],
        simplify=level,
        construction_version=recipe.get("constructionVersion", 2),
        game_sampling=recipe.get("gameSampling", 0),
    ):
        grouped[shell.source].append(shell)
    return grouped


def _resolution_plan(groups, levels):
    """Set the side count on every member of a mitred chain or branch.

    The constructor uses the finest cross section of all the rods touching
    the join. An operation can also own unjoined copies. In that case keep
    the finer of the two requested levels and measure the realised mesh.
    """
    out = dict(levels)
    for k, shells in groups.items():
        for s in shells:
            for member in s.joined:
                level = levels.get(str(k), 0)
                out[str(member)] = min(level, out.get(str(member), level))
    return out


def detail_shells(recipe):
    """Rebuild the exact same per-operation resolutions at each authoring stage."""
    # Fit the combined bounds only once, after choosing every resolution.
    high = recipe.get("purpose") == "highpoly"
    version = recipe.get("constructionVersion", 1 if high else 2)
    if type(version) is not int or not 1 <= version <= CONSTRUCTION_VERSION:
        raise ValueError("unsupported construction version")
    shells = geometry(
        recipe["solids"],
        recipe["size"],
        resolutions=recipe.get("resolutions"),
        high_poly=high,
        construction_version=version,
        game_sampling=recipe.get("gameSampling", 0),
    )
    skipped = set(recipe.get("bakeOnly") or [])
    if skipped and recipe.get("purpose") != "game":
        raise ValueError("a master cannot omit detail")
    if recipe.get("geometrySha256"):
        from . import geometry_cache, master_source

        if geometry_cache.mesh_digest(shells) != recipe["geometrySha256"]:
            raise master_source._failure()
    if "pairedCuts" in recipe:
        if recipe["pairedCuts"] is not True or recipe.get("purpose") != "game":
            raise ValueError("paired cuts require a game mesh")
        from .game_outline import pair_cuts

        # A restored operation can precede another operation in the list.
        # Keep the material phase from the full source, before any omissions.
        return [
            pair_cuts(s if s.tile_index >= 0 else replace(s, tile_index=i))
            for i, s in enumerate(shells) if s.source not in skipped
        ]
    return [s for s in shells if s.source not in skipped]


def fit_budget(recipe):
    """Reduce sampling before asking for a revision. Never remove a solid in LOD0."""
    if recipe.get("purpose") == "highpoly":
        raise ValueError("derive a separate game mesh before fitting a target")
    selected = _groups(recipe, 0)
    target = int(recipe["target"])
    total = sum(map(_count, selected.values()))
    if total <= target:
        return recipe
    variants = [_groups(recipe, level) for level in range(1, 5)]
    candidates = []
    for k, shells in selected.items():
        size = np.sort(np.ptp(shells[0].points, axis=0))
        importance = (1.0, 0.7, 0.45, 0.25)[shells[0].detail] * size[-2] * size[-1]
        count = _count(shells)
        outline = _outline_cost(shells, recipe["size"])
        for level, bank in enumerate(variants, 1):
            group = bank.get(k)
            if not group or len(group) != len(shells) or _count(group) >= count:
                continue
            # Protect every finish and the outer profile of visible rings.
            if not _same_finishes(shells, group):
                continue
            if shells[0].smooth and group[0].sides < (8 if shells[0].detail <= 1 else 6):
                continue
            cost = (level * level + outline(group)) * importance * len(group) / (count - _count(group))
            candidates.append((cost, level, k))
    steps = {}
    for _, level, k in sorted(candidates):
        if total <= target:
            break
        candidate = variants[level - 1][k]
        saving = _count(selected[k]) - _count(candidate)
        if saving <= 0 or total - saving < target * 0.8:
            continue
        steps[str(k)] = level
        selected[k] = candidate
        total -= saving
    return {**recipe, "resolutions": _resolution_plan(selected, steps)}


def _compact(shell):
    """Undo a complete planar split, never a cap adjoining unsplit walls."""
    if len(shell.faces) % 3 or shell.facets:
        return shell
    groups = shell.faces.reshape(-1, 3, 4)
    if not np.all(groups[:, :, 2] == groups[:, :1, 2]):
        return shell
    shared = groups[:, :, 1]
    if not any(np.array_equal(shared, np.roll(groups[:, :, 3], d, axis=1)) for d in (1, -1)):
        return shell
    names = np.asarray(shell.finishes).reshape(-1, 3)
    if not np.all(names == names[:, :1]):
        return shell
    p = shell.points[groups]
    scale = max(np.max(np.abs(p)), 1.0e-8)
    # Never undo a split if a deformation moved a midpoint or the centre.
    if np.max(abs(p[:, :, 2] - p[:, :, 0].mean(1, keepdims=True))) > scale * 4.0e-7:
        return shell
    if np.max(abs(p[:, :, 1] + p[:, :, 3] - p[:, :, 0] * 0.5 - p[:, :, 2] * 1.5)) > scale * 8.0e-7:
        return shell
    return replace(shell, facets=True)


def _in_frame(shell, source, size):
    """Undo independent fit-to-box of a simplified variant before combining levels."""
    if shell.frame == source.frame:
        return replace(shell, tile_index=source.tile_index)
    xyz = _points_in_frame(shell, source, size)
    from ...solid_model import _rescale_charts

    charts = _rescale_charts(xyz[shell.faces], shell.charts)
    return replace(shell, points=xyz, frame=source.frame, charts=charts, tile_index=source.tile_index)


def _intermediate_rings(recipe, groups, protected, check):
    """Bridge the gap between the authored circular rim and a broad faceted one.

    Keep the bevel and smooth shading as the circumference is halved. Rebuild
    the prototype in its original context for coincident surface offsets.
    The base recipe and recorded resolutions remain unchanged.
    """
    from ... import solid_ops

    solids = recipe["solids"]
    steps = {}
    for key, choices in groups.items():
        op = solids[key]
        first = choices[0][0]
        if key in protected or first.joined or not first.bands or first.sides <= SMOOTH_SIDES:
            continue
        # Only a regular lathed wall has one circle per station. In
        # particular, never reinterpret a polygon's vertices as samples.
        options = op[-1] if isinstance(op[-1], dict) else {}
        if op[0] not in ("tube", "cylinder", "loft") or solid_ops.EXTRA.intersection(options):
            continue
        steps[key] = first.sides
    while steps:
        check()
        ops = list(solids)
        for key, sides in steps.items():
            op = solids[key]
            if not isinstance(op[-1], dict):
                op = [*op, {}]
            # The cap fan consumes two edges per quad.
            n = max(SMOOTH_SIDES, (sides // 4) * 2)
            ops[key] = [*op[:-1], {**op[-1], "n": n, "smooth": groups[key][0][0].smooth}]
        reduced = _groups({**recipe, "solids": ops}, 0)
        following = {}
        for key, sides in steps.items():
            group, choices = reduced.get(key, []), groups[key]
            if not _same_finishes(choices[0], group) or group[0].sides >= sides:
                continue
            extra = [_in_frame(s, t, recipe["size"]) for s, t in zip(group, choices[0], strict=True)]
            if _count(extra) < _count(choices[0]):
                by_count = {_count(v): v for v in [*choices, extra]}
                groups[key] = [by_count[k] for k in sorted(by_count, reverse=True)]
            if group[0].sides > SMOOTH_SIDES:
                following[key] = group[0].sides
        steps = following


def _variants(recipe, levels=None, *, distant=False, protected=(), check=lambda: None):
    """Keep all copies of one operation together, at each possible resolution."""
    groups = defaultdict(list)
    skip = set(recipe.get("bakeOnly") or [])
    if distant:
        originals = defaultdict(list)
        for idx, s in enumerate(detail_shells(recipe)):
            originals[s.source].append(s if s.tile_index >= 0 else replace(s, tile_index=idx))
        for key, group in originals.items():
            groups[key].append(group)
            compact = [_compact(s) for s in group]
            if _count(compact) < _count(group):
                groups[key].append(compact)
    for level in range(5):
        check()
        level_groups = _groups(recipe, level)
        for key, group in level_groups.items():
            if key in skip or (recipe.get("resolutions") or {}).get(str(key), 0) > level:
                continue
            if distant:
                sources = originals.get(key, [])
                if len(sources) != len(group) or any(s.joined != t.joined for s, t in zip(group, sources)):
                    continue
                group = [_compact(_in_frame(s, t, recipe["size"])) for s, t in zip(group, sources)]
            if not groups[key] or _count(group) < _count(groups[key][-1]):
                if levels is not None:
                    levels[key, len(groups[key])] = level
                groups[key].append(group)
    if distant:
        _intermediate_rings(recipe, groups, protected, check)
        for key, choices in groups.items():
            if key in protected or recipe["solids"][key][0] != "sweep":
                continue
            while True:
                check()
                thinner = [lod_sweeps.simplify(s) for s in choices[-1]]
                if _count(thinner) >= _count(choices[-1]):
                    break
                choices.append(thinner)
    return groups


def _features(shells, palette):
    finishes = {key for shell in shells for key in shell.finishes}
    requirements = set()
    for slot in finishes:
        _color, _r, _m, _pattern, light, alpha, _var = palette[slot]
        requirements.add("finish:" + slot)
        if light:
            requirements.add("light")
        requirements.add("transparent:" + slot if alpha < 1 else "opaque")
    return requirements


def _operations(groups, size, visibility=None):
    """Simplify decorative and small solids first. Preserve mounts and the silhouette."""
    candidates = []
    bounds = {k: np.vstack([s.points for s in choices[0]]) for k, choices in groups.items()}
    main = max(groups, key=lambda k: float(np.prod(np.ptp(bounds[k], axis=0))))
    # Sample support along face normals and diagonals. Dropping protruding
    # details tends to damage the silhouette more than interior trim.
    dirs = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    dirs = dirs[np.any(dirs, axis=1)]
    support = np.array([(p @ dirs.T).max(0) for p in bounds.values()])
    winners = np.argmax(support, axis=0)
    exposed = dict(zip(bounds, np.bincount(winners, minlength=len(groups)), strict=True))
    for k, choices in groups.items():
        s = choices[0][0]
        lengths = np.sort(np.ptp(s.points, axis=0))
        projected = lengths[2] * lengths[1]
        priority = projected * (1.0, 0.65, 0.28, 0.12)[s.detail] * (1 + 0.6 * exposed[k])
        if visibility is not None:
            observed = visibility.get(k, 0.0) / len(choices[0])
            priority = 0.09 * priority + observed * (1.0, 0.9, 0.85, 0.8)[s.detail]
        outline = _outline_cost(choices[0], size) if len(choices) > 1 else None
        for i, choice in enumerate(choices[1:], 1):
            saving = _count(choices[i - 1]) - _count(choice)
            cost = priority * (i + outline(choice)) * len(choice) / saving
            if choice[0].facets and not choices[i - 1][0].facets and choice[0].points is s.points:
                cost = 0.0
            elif visibility is not None and not s.smooth and s.sides >= 6 and choice[0].sides < s.sides:
                # Rotating a broad facet changes its reflection across
                # the whole panel, even if the bounding box did not move.
                cost *= 16
            candidates.append((cost, k, i))
        if k != main:
            # Dropping an entire object costs more than reducing its bevels.
            penalty = (48, 12, 7, 5)[s.detail] * (1 + 3 * exposed[k])
            candidates.append((priority * penalty * len(choices[0]) / _count(choices[-1]), k, len(choices)))
    return candidates


def _matches(state, src_path):
    assembly = state.get("assembly") or {}
    if not state.get("modulePlan") or not assembly.get("glbPath") or not assembly.get("procedural"):
        return False
    if plan._file_sha(Path(assembly["glbPath"])) != plan._file_sha(src_path):
        return False
    for cid in state["order"]:
        part = state["built"].get(cid) or {}
        path = part.get("constructionPath")
        if (
            not path
            or not Path(path).is_file()
            or plan._file_sha(Path(path)) != part.get("constructionSha256")
            or not part.get("glbPath")
            or plan._file_sha(Path(part["glbPath"])) != part.get("sha256")
        ):
            return False
    return True


def _thin_repeats(selected, copies, total, target, *, protected=None):
    """Final distant LOD fallback for arrays. Keep endpoints, spacing and real material coverage."""
    from heapq import heappop, heappush

    directions = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    directions = directions[np.any(directions, axis=1)]
    options = []
    supports = {}
    for cid, parts in selected.items():
        points = np.vstack([s.points for group in parts.values() for s in group])
        span = np.linalg.norm(np.ptp(points, axis=0))
        projected = np.array([(s.points @ directions.T).max(0) for group in parts.values() for s in group])
        supports[cid] = (projected.max(0), max(1.0e-6, span))

    def schedule(cid, k):
        group = selected[cid][k]
        if len(group) < 2 or k in (protected or {}).get(cid, ()):
            return
        overall, scale = supports[cid]
        centres = np.array([s.points.mean(0) for s in group])
        spacing = np.linalg.norm(centres[:, None] - centres[None, :], axis=2)
        np.fill_diagonal(spacing, np.inf)
        for i, s in enumerate(group):
            # At least one real example of every finish must stay on this
            # prototype, even if its position is different from the first.
            other = [t for j, t in enumerate(group) if j != i]
            if set(s.finishes) - {f for t in other for f in t.finishes}:
                continue
            support = (s.points @ directions.T).max(0)
            exposed = int((overall - support < scale * 0.001).sum())
            dim = np.sort(np.ptp(s.points, axis=0))
            cost = (dim[-1] * dim[-2]) * (1 + 0.3 * exposed) * (1 + spacing[i].min() / scale)
            cost *= (1.0, 0.65, 0.32, 0.15)[s.detail]
            # Preserve the occupied interval as long as there is an interior copy.
            if len(group) > 2 and (i == 0 or i == len(group) - 1):
                cost *= 2
            saving = _count([s]) * copies[cid]
            heappush(options, (cost * copies[cid] / saving, cid, k, len(group), i, saving))

    for cid, parts in selected.items():
        for k in parts:
            schedule(cid, k)
    while options and total > target:
        _, cid, k, length, index, saving = heappop(options)
        chosen = selected[cid][k]
        if length != len(chosen) or total - saving < target * 0.82:
            continue
        selected[cid][k] = chosen[:index] + chosen[index + 1 :]
        total -= saving
        schedule(cid, k)
    return total


def _selections(
    recipes, copies, targets, *, plans=False, shares=None, check=lambda: None, visibility=None, protected=None
):
    """Use a global triangle target rather than over-reducing small modules."""
    levels = {cid: {} for cid in recipes}
    groups = {}
    for cid, recipe in recipes.items():
        check()
        groups[cid] = _variants(
            recipe, levels[cid], distant=not plans and recipe.get("purpose") == "game",
            protected=(protected or {}).get(cid, ()), check=check,
        )
    options = []
    for cid, bank in groups.items():
        starting = sum(_count(choices[0]) for choices in bank.values())
        weight = np.clip((shares or {}).get(cid, starting) / max(1, starting), 0.4, 2.0)
        options.extend((cost * weight, cid, k, i) for cost, k, i in _operations(bank, recipes[cid]["size"], (visibility or {}).get(cid)))
    if plans:
        # In the game master reduce tessellation before changing any
        # copy's surface slots or how its normals interpolate. Only then
        # move entire shells into the bake, where their outline is lost.
        def loss(row):
            _, cid, k, i = row
            choices = groups[cid][k]
            if i == len(choices):
                return 2
            a, b = choices[0], choices[i]
            return int(not _same_finishes(a, b) or any(s.smooth != t.smooth for s, t in zip(a, b)))

        options.sort(key=lambda row: (loss(row), *row))
    elif any(recipe.get("purpose") == "game" for recipe in recipes.values()):
        # Even a small part can be visible between neighbours. Exhaust
        # lower sampling levels before omitting a whole source operation.
        options.sort(key=lambda row: (row[3] == len(groups[row[1]][row[2]]), *row))
    else:
        options.sort()
    selected = {cid: {k: choices[0] for k, choices in bank.items()} for cid, bank in groups.items()}
    requirements = {}
    active = {}
    for cid, parts in selected.items():
        active[cid] = {k: _features(v, recipes[cid]["palette"]) for k, v in parts.items()}
        requirements[cid] = set().union(*active[cid].values())
    total = sum(_count(v) * copies[cid] for cid, bank in selected.items() for v in bank.values())
    for target in targets:
        deferred = []
        for cost, cid, k, i in options:
            if total <= target:
                deferred.append((cost, cid, k, i))
                continue
            choices = groups[cid][k]
            variant = choices[i] if i < len(choices) else []
            if not variant and k in (protected or {}).get(cid, ()):
                continue
            delta = (_count(selected[cid][k]) - _count(variant)) * copies[cid]
            if delta <= 0:
                continue
            # A large array may erase much more detail than necessary.
            # Keep trying smaller steps before thinning repeated instances.
            if total - delta < target * (0.97 if target >= 1024 else 0.82):
                deferred.append((cost, cid, k, i))
                continue
            keep = _features(variant, recipes[cid]["palette"])
            others = set().union(*(f for key, f in active[cid].items() if key != k))
            if requirements[cid] - (keep | others):
                continue
            active[cid][k] = keep
            selected[cid][k] = variant
            total -= delta
        options = deferred
        if not plans and total > target:
            total = _thin_repeats(selected, copies, total, target, protected=protected)
        if plans:
            result = {}
            for cid, choices in selected.items():
                rec = recipes[cid]
                skipped = set(rec.get("bakeOnly") or [])
                resolutions = dict(rec.get("resolutions") or {})
                for k, group in choices.items():
                    if not group:
                        skipped.add(k)
                        continue
                    index = next(i for i, v in enumerate(groups[cid][k]) if group is v)
                    resolutions[str(k)] = levels[cid][k, index]
                result[cid] = {
                    **rec,
                    "bakeOnly": sorted(skipped),
                    "resolutions": _resolution_plan(choices, resolutions),
                }
            yield result
        else:
            yield {cid: [s for group in choices.values() for s in group] for cid, choices in selected.items()}


def retain_frame(items, owners, recipes, meshes):
    """Keep the same physical transform when a level loses an extremity.

    assemble_components fits each source's actual bounds to the requested
    box. Changing the box by the lost margin prevents the reduced mesh from
    expanding into it. Pivots stay at their original bearing in world space.
    """
    extents = {}
    for cid, shells in meshes.items():
        size = np.asarray(recipes[cid]["size"], float)
        xyz = np.concatenate([s.points for s in shells])
        lo, hi = xyz.min(0), xyz.max(0)
        extents[cid] = (hi - lo) / size, (hi + lo) / 2 / size
    for item in items:
        ratio, delta = extents[owners[item["id"]]]
        if np.max(np.abs(delta)) + np.max(np.abs(1 - ratio)) < 1.0e-6:
            continue
        size = np.array(item["sizeYUp"], float)
        centre = np.array(item["centerYUp"], float)
        offset = delta * size
        if item.get("mirrorX"):
            offset[0] *= -1.0
        item.setdefault("pivotYUp", centre.tolist())
        item["sizeYUp"] = (size * ratio).tolist()
        item["centerYUp"] = (centre + component_assembly.placement_rotation(item) @ offset).tolist()


def build(state, src_path, out, triangles, budget, check_cancelled):
    """Reconstruct lower levels only when input, placements and editable sources still agree."""
    game = None
    if (state.get("low") or {}).get("method") == "analytic":
        from .game_mesh import load_game

        game = load_game(state)
    if game:
        baked = state.get("baked") or {}
        if not baked.get("sha256") or plan._file_sha(src_path) != baked["sha256"]:
            return None
        state = {**state, "components": game["components"], "order": game["order"]}
        recipes = game["recipes"]
    else:
        low = state.get("low") or {}
        if low.get("method") == "localRepair":
            if plan._file_sha(src_path) != low["sha256"] or not _matches(state, Path(low["sourcePath"])):
                return None
        elif not _matches(state, src_path):
            return None
        recipes = {
            cid: json.loads(Path(state["built"][cid]["constructionPath"]).read_text(encoding="utf-8"))
            for cid in state["order"]
        }
    out.mkdir(exist_ok=True)
    copies = {cid: len(state["components"][cid]["placements"]) for cid in state["order"]}
    levels = [
        {
            "level": 0,
            "file": "lod0.glb",
            "triangles": triangles,
            "target": budget,
            "withinBudget": triangles <= budget,
        }
    ]
    shutil.copyfile(src_path, out / "lod0.glb")
    warnings = []
    targets = [max(1, triangles // 2), max(1, triangles // 4)]
    visibility, protected = None, None
    if game:
        from . import lod_exposure

        originals = {cid: detail_shells(r) for cid, r in recipes.items()}
        visibility = lod_exposure.measure(recipes, game["components"], originals, check_cancelled)
        protected = lod_exposure.support_operations(
            recipes, game["components"], originals, state.get("interfaces"), check_cancelled
        )
    for level, selection in enumerate(
        _selections(recipes, copies, targets, visibility=visibility, check=check_cancelled, protected=protected), 1
    ):
        check_cancelled()
        parts = {}
        target = targets[level - 1]
        name = f"lod{level}.glb"
        joint_specs = (game or {}).get("joints")
        with tempfile.TemporaryDirectory(dir=out, prefix="parts-") as tmp:
            for j, (cid, shells) in enumerate(selection.items()):
                recipe = recipes[cid]
                part = Path(tmp) / f"{j}.glb"
                part.write_bytes(
                    export_glb(
                        shells,
                        recipe["palette"],
                        texels_per_metre=recipe["density"],
                        tile_size=recipe.get("tileSize", 256),
                    )
                )
                parts[cid] = {"glbPath": str(part)}
            items, owners, missing = assemble.assembly_items({**state, "built": parts})
            if missing:
                raise ValueError("missing LOD prototype")
            retain_frame(items, owners, recipes, selection)
            joined = component_assembly.assemble_components(items, out / name, joint_specs=joint_specs)
        if (game or {}).get("surfaceProfile"):
            from ... import finish_layers

            finish_layers.write(
                out / name, out / name, check_cancelled, joints=joint_specs, profile=game["surfaceProfile"],
                distant=True,
            )
        count = sum(c["triangles"] for c in joined["components"])
        if count > target:
            warnings.append(
                f"LOD{level}: preserving structural shapes requires {count} triangles (target {target})"
            )
        levels.append(
            {"level": level, "file": name, "triangles": count, "target": target, "withinBudget": count <= target}
        )
    return {"sourceTriangles": triangles, "editorCompatible": True, "lods": levels, "warnings": warnings}
