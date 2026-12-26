"""Distant simplification and retessellation must preserve the source contracts."""

import copy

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
