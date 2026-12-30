"""Screen-space repair must stay inside the original topology and texture contracts."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from stage_quality_helpers import make_box_mesh, make_checker_png, write_glb_parts

from core_daemon import component_assembly, solid_model, solid_ops, solid_surfaces, stage_quality
from core_daemon.store import file_digest
from core_daemon.workflow.model3d import (
    deliver_steps,
    game_mesh,
    game_outline,
    game_surface,
    master_source,
    module_lods,
    sample_repair,
)


def _faceted():
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], float)
    triangles = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ])
    return solid_model.Shell(
        *solid_ops._triangle_quads(vertices, triangles, np.array(["stone"] * len(triangles))),
        smooth=False, sides=0, detail=0, source=0,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_only_adjacent_planar_fragments_with_continuous_charts_share_a_patch(reverse):
    original = _faceted()
    if reverse:
        order = [0, 3, 2, 1]
        original = replace(
            original, points=original.points * [-1, 1, 1],
            faces=original.faces[:, order], charts=original.charts[:, order],
        )
    paired = game_outline.pair_cuts(original)
    assert len(original.faces) == 36 and len(paired.faces) == 24 and not paired.facets
    assert sample_repair._faults([paired]) == (set(), 0)
    # Each surviving UV coordinate is a corner from the original chart at the exact same position.
    before = {(tuple(original.points[v]), tuple(t)) for v, t in
              zip(original.faces.ravel(), original.charts.reshape(-1, 2), strict=True)}
    assert all((tuple(paired.points[v]), tuple(t)) in before for v, t in
               zip(paired.faces.ravel(), paired.charts.reshape(-1, 2), strict=True))

    for variant in (
        replace(original, smooth=True),
        replace(original, finishes=tuple(str(i // 3) for i in range(len(original.faces)))),
        replace(original, charts=original.charts + np.repeat(np.arange(12), 3)[:, None, None]),
    ):
        assert game_outline.pair_cuts(variant) is variant


def _recipe(solids):
    return {
        "purpose": "game", "constructionVersion": 15, "gameSampling": 1, "size": [1, 1, 1],
        "density": 512, "solids": solids,
        "palette": solid_surfaces.validate_palette({"stone": ["dedad3", .6, .2]}),
    }


def test_periodic_maps_keep_the_original_phase_when_an_earlier_operation_is_baked():
    recipe = _recipe([
        ["box", "stone", -30, 0, 0, 30, 30, 30],
        ["box", "stone", 20, 0, 0, 60, 70, 75],
    ])
    full = module_lods.detail_shells(recipe)
    derived = {**recipe, "pairedCuts": True, "bakeOnly": [0]}
    near, = module_lods.detail_shells(derived)
    far = module_lods._variants(derived, distant=True)[1][0][0]
    for shell in (near, far):
        assert shell.tile_index == 1
        np.testing.assert_array_equal(
            solid_surfaces.material_uv(shell, 0, .25),
            solid_surfaces.material_uv(full[1], 1, .25),
        )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit,stale", [(59, False), (60, False), (60, True)])
def test_restore_lost_footprint_and_recheck_actual_mesh(tmp_path, monkeypatch, reverse, limit, stale):
    body = ["box", "stone", -20, 0, 0, 60, 100, 100]
    end = ["box", "stone", 30, -25, 0, 40, 50, 65]
    recipes = {
        "a": _recipe([end, body] if reverse else [body, end]),
        "b": _recipe([["box", "stone", 0, 0, 0, 100, 100, 100]]),
    }
    components = {
        "a": {"id": "a", "placements": [
            {"id": "left", "centerYUp": [-1, 0, 0], "sizeYUp": [1, 1, 1], "rotationYDeg": 0},
            {"id": "right", "centerYUp": [1, 0, 0], "sizeYUp": [1, 1, 1], "rotationYDeg": 30, "mirrorX": True},
        ]},
        "b": {"id": "b", "placements": [
            {"id": "other", "centerYUp": [0, 0, 0], "sizeYUp": [.4, .3, .2], "rotationYDeg": 0},
        ]},
    }
    bundle = {"order": list(recipes), "components": components, "recipes": recipes}
    meshes = {key: module_lods.detail_shells(rec) for key, rec in recipes.items()}
    ctx = SimpleNamespace(check_cancelled=lambda: None, log=lambda _: None, new_dir=lambda: tmp_path)
    source = tmp_path / "source.glb"
    game_mesh.export_parts(bundle, meshes, tmp_path / "src", source, ctx.check_cancelled)
    bundle["master"] = file_digest(source)
    state = {"master": {"sha256": bundle["master"]}}
    omitted = 0 if reverse else 1
    trial = copy.deepcopy(recipes)
    trial["a"].update(bakeOnly=[omitted], resolutions={str(1 - omitted): 0})
    before = copy.deepcopy(trial)
    low = {key: module_lods.detail_shells(rec) for key, rec in trial.items()}
    monkeypatch.setattr(master_source, "load_recipe", lambda *_: bundle)
    monkeypatch.setattr(game_mesh, "_write_low", lambda *_: (trial, low))
    exports = []
    exporter = game_surface.export_glb

    def record(group, *args, **kwargs):
        exports.append(group)
        return exporter(group, *args, **kwargs)

    monkeypatch.setattr(game_surface, "export_glb", record)
    calls = []
    project = deliver_steps._silhouettes

    def observed(path, anchors=None):
        actual = project(path, anchors)
        if anchors is not None:
            calls.append(actual)
            if stale:
                # Simulate an exporter retaining the faulty first projection.
                # The allocation estimate must never count as an acceptance.
                return calls[0]
        return actual

    monkeypatch.setattr(deliver_steps, "_silhouettes", observed)
    result = game_mesh.retopologize(
        state, source, deliver_steps._measure_glb_mesh_stats(source),
        {"maxTriangles": limit, "texelDensity": 512, "quadRatioMin": .99}, ctx,
    )
    assert trial == before
    assert sum(group is low["b"] for group in exports) == 1
    assert len(calls) == (1 if limit < 60 else 2)
    if limit < 60 or stale:
        assert result is None and not (tmp_path / "game.json").exists()
        return
    info = result["low"]
    assert info["quadRatio"] == 1 and info["triangles"] == 60
    assert info["outlineRepairs"] == {"a": {"restored": [omitted], "savedTriangles": 0}}
    assert set(info["silhouetteIoUPct"].values()) == {100}
    assert not stage_quality.check_topology(info["path"], max_triangles=limit)["defects"]
    saved = game_mesh.load_game({**state, **result})
    assert saved["recipes"]["b"] == recipes["b"]
    assert {s.source for s in module_lods.detail_shells(saved["recipes"]["a"])} == {0, 1}
    assert file_digest(source) == bundle["master"]


@pytest.mark.parametrize("occupied", [1.0, 0.2])
def test_small_atlas_measured_independently_from_verified_repeat(tmp_path, occupied):
    positions, faces, normals, uvs = make_box_mesh((.15, .15, .15), uv_scale=occupied)
    atlas = write_glb_parts(
        tmp_path / "atlas.glb",
        [{"name": "body", "positions": positions, "faces": faces, "normals": normals, "uvs": uvs}],
        images_png=[make_checker_png(512)],
    )
    rec = _recipe([["box", "stone", 0, 0, 0, 100, 100, 100]])
    rec["size"] = [.02, .02, .02]
    tiled = tmp_path / "periodic.glb"
    tiled.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(rec), rec["palette"], tile_size=512))
    merged = tmp_path / "mixed.glb"
    component_assembly.assemble_components(
        [
            {"id": "regular", "path": str(atlas), "centerYUp": [0, 0, 0], "sizeYUp": [.15] * 3},
            {"id": "periodic", "path": str(tiled), "centerYUp": [0, .1, 0], "sizeYUp": [.02] * 3},
        ],
        merged,
    )
    actual = stage_quality.check_uvs(merged)
    reference = stage_quality.check_uvs(atlas)
    assert actual["metrics"]["verifiedTiledSets"] == 1
    for key in ("packingEfficiencyPct", "minPaddingPx", "closeBorderPct"):
        assert actual["metrics"][key] == reference["metrics"][key]
    checks = {row["name"]: row for row in actual["checks"]}
    assert checks["island_padding"]["passed"]
    assert checks["packing_efficiency"]["passed"] == (occupied == 1.0)
