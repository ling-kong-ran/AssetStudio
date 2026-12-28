"""Distant simplification and retessellation must preserve the source contracts."""

import copy

import pytest

from core_daemon import solid_surfaces
from core_daemon.workflow.model3d import lod_exposure, module_lods, sample_repair


def _prototype(items):
    return {
        "size": [1, 1, 1],
        "solids": items,
        "purpose": "game",
        "palette": solid_surfaces.validate_palette({"blue": ["abcdee", 0.3, 0.8]}),
        "gameSampling": 1,
        "constructionVersion": 7,
    }


@pytest.mark.parametrize("shape, sides, width, target", [
    (["sweep", "blue", [[-34, -4, 0], [-15, 8, 0]], 20, 22, {"n": 24}], 16, 24, 200),
    (["cylinder", "blue", -31, 0, 0, 32, 16, 32, {"n": 24}], 40, 40, 393),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_game_budget_preserves_curvature_between_axis_and_diagonal_views(shape, sides, width, target, reverse):
    operations = [shape, ["cylinder", "blue", 25, 0, 0, width, 42, width, {"n": sides, "bevel": 2}],
                  ["box", "blue", 0, 37, 0, 100, 6, 100]]
    if reverse:
        operations.reverse()
    recipe = {**_prototype(operations), "size": [1.1, 1, .8], "constructionVersion": 13}
    variants = module_lods._variants(recipe)[operations.index(shape)]
    error = module_lods._outline_cost(variants[0], recipe["size"])
    assert error(variants[0]) == 0
    assert error(variants[1]) < error(variants[2])
    (chosen,) = module_lods._selections({"unit": recipe}, {"unit": 1}, [target], plans=True)
    after = module_lods.detail_shells(chosen["unit"])
    before = module_lods.detail_shells(recipe)
    assert module_lods._count(after) <= target < module_lods._count(before)
    assert [(s.source, s.smooth) for s in after] == [(s.source, s.smooth) for s in before]
    assert after[operations.index(shape)].sides > 8


def test_game_budget_keeps_a_local_finish_even_when_used_on_another_operation():
    recipe = _prototype([
        ["box", "blue", -31, 0, 0, 12, 12, 12, {"bevel": 5, "rim": "rim", "detail": 3}],
        ["cylinder", "blue", 25, 0, 0, 32, 44, 32, {"n": 24}],
        ["box", "rim", 0, 38, 0, 100, 6, 100],
    ])
    recipe["size"] = [1.1, 1, .8]
    recipe["palette"].update(solid_surfaces.validate_palette({"rim": ["007766", .1, .5]}))
    initial = module_lods.detail_shells(recipe)
    cap = module_lods._count(initial) - 30
    (chosen,) = module_lods._selections({"unit": recipe}, {"unit": 1}, [cap], plans=True)
    after = module_lods.detail_shells(chosen["unit"])
    assert module_lods._count(after) <= cap
    assert [(s.source, set(s.finishes)) for s in after] == [(s.source, set(s.finishes)) for s in initial]


def test_mount_protects_only_the_touching_operation_at_distant_levels():
    items = [
        ["box", "blue", -10, 0, 0, 80, 100, 100],
        ["box", "blue", 40, 0, 0, 20, 5, 5, {"detail": 3}],
        ["box", "blue", -20, 42, 0, 5, 5, 5, {"detail": 3}],
    ]
    recipes = {"support": _prototype(items), "pad": _prototype(items[:1])}
    parts = {
        cid: {"placements": [{"id": name, "sizeYUp": [1, 1, 1], "centerYUp": [x, 0, 0], "rotationYDeg": 0}]}
        for cid, name, x in (("support", "wall", 0), ("pad", "detail", 1.001))
    }
    source = {k: module_lods.detail_shells(r) for k, r in recipes.items()}
    row = {"ok": True, "nodes": ["wall", "detail"], "contactRequired": True, "toleranceM": 0.005}
    guarded = lod_exposure.support_operations(recipes, parts, source, {"interfaceChecks": [row]}, lambda: None)
    assert guarded == {"support": {1}, "pad": {0}}
    copies = {"support": 1, "pad": 1}
    (far,) = module_lods._selections(recipes, copies, [24], protected=guarded)
    assert {s.source for s in far["support"]} == {0, 1}
    assert {s.source for s in source["support"]} == {0, 1, 2}


@pytest.mark.parametrize("kind", ["cylinder", "tube"])
def test_distant_levels_sample_the_rim_before_discarding_whole_solids(kind):
    shape = [kind, "blue", -12, 0, 0, 58, 40, 62, {"n": 80, "bevel": 6, "rim": "gold"}]
    trims = [["box", "blue", 35, y, 0, 5, 2, 10, {"detail": 3}] for y in range(-15, 16, 5)]
    recipe = {**_prototype([shape, *trims]), "constructionVersion": 13}
    recipe["palette"].update(solid_surfaces.validate_palette({"gold": ["c0a265", .25, .9]}))
    source = copy.deepcopy(recipe)
    before = module_lods.detail_shells(recipe)
    variants = module_lods._variants(recipe, distant=True)[0]
    counts = [module_lods._count(group) for group in variants]
    assert counts == sorted(set(counts), reverse=True)
    ring = next(group[0] for group in variants if group[0].sides == 40)
    assert ring.smooth and set(ring.finishes) == {"blue", "gold"}
    assert ring.tile_index == 0 and ring.frame == before[0].frame
    target = module_lods._count([ring, *before[1:]])
    (selection,) = module_lods._selections({"u": recipe}, {"u": 1}, [target])
    after = selection["u"]
    assert module_lods._count(after) <= target < module_lods._count(before)
    assert [(s.source, s.tile_index) for s in after] == [(i, i) for i in range(len(before))]
    assert recipe == source
    assert module_lods._count(module_lods.detail_shells(recipe)) == module_lods._count(before)


def test_sample_repair_changes_only_affected_operations_within_assembly_budget(monkeypatch):
    model = _prototype(
        [
            ["cylinder", "blue", 0, 0, 0, 50, 50, 50, {"n": 32}],
            ["box", "blue", 40, 0, 0, 10, 10, 10],
        ]
    )
    model["resolutions"] = {"0": 2, "1": 1}
    before = copy.deepcopy(model)
    src = module_lods.detail_shells(model)
    recipes, meshes = {"a": model}, {"a": src}
    # Simulate a coincidence that only the next finer tessellation resolves.
    monkeypatch.setattr(sample_repair, "_faults", lambda sh: ({0} if sh[0].sides <= src[0].sides else set(), 0))
    small = sample_repair.refine(recipes, meshes, {"a": 3}, 3 * module_lods._count(src), lambda: None)
    assert not small["a"]["repaired"] and meshes["a"] is src
    fixed = sample_repair.refine(recipes, meshes, {"a": 3}, 3000, lambda: None)
    assert fixed["a"]["repaired"]
    assert recipes["a"]["resolutions"] == {"0": 1, "1": 1}
    assert fixed["a"]["triangleDelta"] == 3 * (module_lods._count(meshes["a"]) - module_lods._count(src))
    assert model == before
