"""Change the cross-section along open and welded paths, through editing and delivery."""

import numpy as np
import pytest

from core_daemon import solid_bake, solid_model, solid_ops, solid_surfaces, strip_uv
from core_daemon.workflow.model3d import lod_sweeps, module_build, module_lods
from core_daemon.workflow.model3d.geometry_cache import mesh_digest
from stage_quality_helpers import topology_faults


KEYS = [[0, 100, 50, 0], [25, 60, 125, 90], [70, 140, 75, 144], [100, 100, 50, 360]]
LINE = [[0, 0, 0], [25, 0, 0], [100, 0, 0]]
LOOP = [[-32, 0, -39], [31, 17, -38], [40, 0, 25], [10, 0, 36], [-32, 0, 39], [-32, 0, -39]]


@pytest.mark.parametrize("mode", ["linear", "smooth"])
def test_station_axes_and_arc_distances_are_preserved_at_every_resolution(mode):
    # The first axis is -Z, second is +Y, and the path runs along +X.
    # The second control coincides with an existing path vertex.
    opt = {"sections": KEYS, "interpolate": mode, "n": 4, "up": [0, 1, 0]}
    for level in (-1, 0, 1, 2, 3, 4):
        xyz, _, _, n, _ = solid_ops.sweep([LINE, 12, 4], np.ones(3), opt, "base", level < 0, max(level, 0))
        rings = xyz.reshape(-1, n, 3)
        assert np.all(np.diff(rings[:, 0, 0]) > 0)
        for dist, width, depth, roll in KEYS:
            section, = rings[np.isclose(rings[:, 0, 0], dist / 100)]
            angle = np.radians(roll)
            a = width / 100 * .06
            b = depth / 100 * .02
            np.testing.assert_allclose(section[0], [dist / 100, a * np.sin(angle), -a * np.cos(angle)], atol=1.e-11)
            np.testing.assert_allclose(section[1], [dist / 100, b * np.cos(angle), b * np.sin(angle)], atol=1.e-11)


@pytest.mark.parametrize("path,shape", [
    (LOOP, {"n": 20}),
    (LOOP, {"cut": 10, "bendRadius": 9}),
    (LOOP[:-1], {"outline": [[-45, -50], [50, -50], [32, 50], [-50, 40]], "bendRadius": 11}),
])
def test_changed_member_replays_as_one_closed_bakeable_surface_at_every_lod(path, shape):
    old = [["sweep", "surface", path, 3, 4, {**shape, "cap": "end"}]]
    solids = module_build._changes(old, {"edit": {"0": {"sections": KEYS, "interpolate": "smooth"}}})
    assert "sections" not in old[0][-1] and solids[0][-1]["sections"] == KEYS
    recipe = {"size": [2., 1.5, 2.7], "constructionVersion": 13, "solids": solids, "purpose": "highpoly"}
    high, = module_lods.detail_shells(recipe)
    palette = {"surface": ["908080", .42, .16, {}], "end": ["493452", .31, .9, {}]}
    assert solid_surfaces.export_glb([high], palette)[:4] == b"glTF"
    last = len(high.faces)
    for level in (None, 0, 1, 2, 3, 4):
        shell, = [high] if level is None else module_lods.detail_shells(
            {**recipe, "purpose": "game", "resolutions": {"0": level}})
        assert ("end" in shell.finishes) == (path[-1] != path[0])
        assert len(shell.faces) <= last
        last = len(shell.faces)
        assert not topology_faults(shell.points, shell.faces)
        assert np.isfinite(shell.charts).all()
        q = shell.points[shell.faces]
        tangents = solid_surfaces._tangents(q, shell.charts, solid_surfaces._normals(shell, q))
        np.testing.assert_allclose(np.linalg.norm(tangents[:, :, :3], axis=2), 1., atol=1.e-6)
        mapping, missing = solid_bake._correspondence([high], [shell], [])
        assert mapping == [0] and not missing.any()


def test_clearance_is_local_to_the_bend():
    path = [[-45, 0, 0], [0, 0, 0], [0, 0, 45]]
    keys = [[0, 100, 100, 0], [40, 20, 20, 0], [60, 20, 20, 0], [100, 100, 100, 0]]
    opt = {"bendRadius": 5, "n": 16, "sections": keys}
    op = ["sweep", "surface", path, 20, 20, opt]
    shell, = solid_model.construct([op], [1] * 3, construction_version=13)
    assert not topology_faults(shell.points, shell.faces)
    with pytest.raises(ValueError, match="mitre"):
        solid_model.construct([[*op[:-1], {**opt, "sections": [keys[0], keys[-1]]}]], [1] * 3, construction_version=13)


def _boundaries(shell):
    faces, order, closed = strip_uv.wall_rows(shell.points, shell.faces, shell.sides)
    rows, n = faces.shape[:2]
    labels = np.asarray(shell.finishes[:rows*n]).reshape(rows, n)
    changes = np.flatnonzero((labels[1:] != labels[:-1]).any(1)) + 1
    rings = shell.points[faces[np.r_[0, changes], :, 0]]
    return np.vstack([*rings, shell.points[faces[-1, :, 3]]]), order, closed


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("shape", [{"n": 12}, {"facets": ["left", None, "right", None]}])
def test_longitudinal_simplification_keeps_caps_mirror_and_finish_boundaries(closed, shape):
    t = np.linspace(0, 1, 33)
    p = 2 * np.pi * t
    path = np.array([35*np.cos(p), 35*np.sin(p), np.full_like(t, 20.)]).T if closed else np.array(
        [80*t - 40, 3*np.sin(p), 20 + 2*np.cos(p)]
    ).T
    if closed:
        path[-1] = path[0]
    stations = [[0,100,100,0], [27,85,130,12], [60,105,95,24], [100,100,100,0]]
    options = {**shape, "sections": stations, "bands": [None, "middle", None], "cap": "end", "mirror": "z"}
    solids = [["sweep", "surface", path.tolist(), 4, 3, options]]
    shells = solid_model.construct(solids, [1, 1, .7], construction_version=13)
    assert len(shells) == 2
    original = mesh_digest(shells)
    for before in shells:
        edges, order, welded = _boundaries(before)
        assert welded == closed
        part = lod_sweeps.simplify(before)
        assert len(part.faces) < len(before.faces)
        while True:
            new_edges, new_order, new_welded = _boundaries(part)
            np.testing.assert_array_equal(new_edges, edges)
            assert new_order == order and new_welded == closed
            assert set(part.finishes) == set(before.finishes)
            assert not topology_faults(part.points, part.faces)
            quads = part.points[part.faces]
            solid_model._validate(quads)
            tangents = solid_surfaces._tangents(quads, part.charts, solid_surfaces._normals(part, quads))
            np.testing.assert_allclose(np.linalg.norm(tangents[..., :3], axis=-1), 1., atol=1.e-6)
            candidate = lod_sweeps.simplify(part)
            if candidate is part:
                break
            assert len(candidate.faces) < len(part.faces)
            part = candidate
    assert mesh_digest(shells) == original


def test_twisted_join_unfolds_each_triangle_at_its_real_scale():
    # The two charts have different UV frames, and their combined height
    # is much larger than the chord on the simplified wall.
    chart = np.array([[[[0,0], [2,0], [2,4], [0,4]]],
                      [[[9,5], [9,6], [7,6], [7,5]]]], float)
    quads = np.array([[[[0,0,0], [2,0,0], [1,1,.5], [0,1,0]]]], float)
    uv = strip_uv.joined_rows(chart, quads)
    assert strip_uv.valid_rows(quads, uv).all()
    for a, b in ((0,1), (1,2), (2,3), (3,0), (0,2)):
        assert np.linalg.norm(uv[0,0,a] - uv[0,0,b]) == pytest.approx(
            np.linalg.norm(quads[0,0,a] - quads[0,0,b]))
    chart[1,0,0] = chart[1,0,1]
    assert not strip_uv.valid_rows(quads, strip_uv.joined_rows(chart, quads)).any()


def test_distant_strips_do_not_cut_across_an_elbow_or_a_protected_mount():
    corner = [[-45, 0, 0], [0, 0, 0], [0, 0, 45]]
    straight = [[int(x), 10, 20] for x in range(-40, 41, 5)]
    recipe = {"size": [1, .3, .8], "constructionVersion": 13, "purpose": "game",
              "solids": [["sweep", "plain", p, 5, 5] for p in (corner, straight)]}
    guarded = module_lods._variants(recipe, distant=True, protected={1})
    free = module_lods._variants(recipe, distant=True)
    assert len(free[0]) == len(guarded[0]) == len(guarded[1]) == 1
    assert len(free[1]) > 1
    assert len(free[1][-1][0].faces) == 6
    assert len(guarded[1][0][0].faces) == 4 * (len(straight) - 1) + 2


@pytest.mark.parametrize("path", [LINE, LOOP, LOOP[:-1]])
def test_material_changes_follow_the_same_arc_interval_and_rotate_with_the_walls(path):
    opt = {"sections": KEYS, "interpolate": "smooth", "cap": "end"}
    if path != LINE:
        opt["bendRadius"] = 9
    base = [["sweep", "surface", path, 4, 3, opt]]
    patch = {"facets": ["right", None, "left", "base"], "bands": [None, "middle", None]}
    changed = module_build._changes(base, {"edit": {"0": patch}})
    recipe = {"size": [1, .1, .08] if path == LINE else [1, 1, 1], "constructionVersion": 13, "solids": base, "purpose": "highpoly"}
    for level in (None, 0, 1, 2, 3, 4):
        current = recipe if level is None else {**recipe, "purpose": "game", "resolutions": {"0": level}}
        plain = module_lods.detail_shells(current)
        shells = module_lods.detail_shells({**current, "solids": changed})
        assert mesh_digest(shells, include_finishes=False) == mesh_digest(plain, include_finishes=False)
        shell, = shells
        closed = path[0] == path[-1]
        sides = shell.finishes if closed else shell.finishes[:-2]
        walls = np.asarray(sides).reshape(-1, 4)
        stripe = np.flatnonzero(walls[:, 0] == "middle")
        assert stripe[0] > 0 and stripe[-1] < len(walls)-1
        assert (walls[stripe[0]:stripe[-1]+1] == "middle").all()
        assert ((walls[walls[:, 0] != "middle"]) == ["base", "right", "surface", "left"]).all()
        if not closed:
            assert tuple(shell.finishes[-2:]) == ("end", "end")
        if path == LINE:
            rings = shell.points.reshape(-1, 4, 3)
            boundary = rings[[stripe[0], stripe[-1]+1], :, 0]
            np.testing.assert_allclose(boundary.mean(axis=1), [-.25, .20], atol=1.e-6)
        finishes = {name: ["887755", .3, .8] for name in shell.finishes}
        assert solid_surfaces.export_glb(shells, finishes, tile_size=128)[:4] == b"glTF"


def test_a_uniform_profile_can_have_facets_but_a_band_needs_its_source_interval():
    op = ["sweep", "body", LINE, 4, 5]
    named = [*op, {"cut": 10, "facets": ["p", "q", "r", "s", "t", "u", "v", "w"]}]
    part, = solid_model.construct([named], [1] * 3, construction_version=13)
    assert set(part.finishes) == {"body", *named[-1]["facets"]}
    with pytest.raises(ValueError, match="version 13"):
        solid_model.construct([named], [1] * 3, construction_version=12)
    for options in ({"bands": ["coat"]}, {"sections": KEYS, "bands": ["coat"]}):
        with pytest.raises(ValueError, match="source sections"):
            solid_model.construct([[*op, options]], [1] * 3, construction_version=13)


def test_broad_turns_gain_crosswise_sampling_after_fitting_without_changing_the_controls():
    options = {"sections": KEYS, "interpolate": "smooth", "cap": "tip", "facets": ["p", None, "q", None]}
    recipe = {"solids": [["sweep", "base", LINE, 4, 3, options]], "size": [1, 1, 1], "constructionVersion": 13}
    for level in (None, 0, 1, 2, 3, 4):
        shell, = module_lods.detail_shells({**recipe, "purpose": "highpoly" if level is None else "game",
                                         "resolutions": {"0": level or 0}})
        assert shell.sides > 4
        assert not topology_faults(shell.points, shell.faces)
        assert set(shell.finishes) == {"base", "p", "q", "tip"}
        assert shell.finishes.count("tip") == shell.sides
        rings = shell.points[:-2].reshape(-1, shell.sides, 3)
        assert all(np.any(np.isclose(rings[:, 0, 0], k[0]/100 - .5)) for k in KEYS)
        assert solid_surfaces.export_glb([shell], {k: ["ffffaa", .34, .8] for k in shell.finishes}, tile_size=64)[:4] == b"glTF"


@pytest.mark.parametrize("welded", [True, False])
def test_refinement_keeps_welded_and_reflected_winding(welded):
    path = LOOP if welded else [[x, -17, z] for x, _, z in LINE]
    keys = [*KEYS[:-1], [100, 100, 50, 720]] if welded else KEYS
    options = {"sections": keys, "interpolate": "smooth", "cap": "end", **({} if welded else {"mirror": "y"})}
    shells = solid_model.construct([["sweep", "base", path, 4, 3, options]], [1]*3, construction_version=13, high_poly=True)
    assert len(shells) == (1 if welded else 2)
    for shell in shells:
        assert shell.sides > 4 and not topology_faults(shell.points, shell.faces)
        assert ("end" not in shell.finishes) == welded
        assert np.isfinite(shell.charts).all()


def test_profile_refinement_cannot_make_a_folded_strip_regular():
    crossing = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]])
    with pytest.raises(ValueError, match="folded"):
        solid_ops._profile_splits(crossing, 0)


def test_explicit_unpainted_facets_do_not_change_an_existing_weld():
    solids = [["rod", "a", 0, -35, 0, 0, 10, 0, 6, {"n": 24}],
              ["sweep", "b", [[0, 10, -35], [0, 10, 0], [10, 0, 35]], 6, 6, {"n": 12}]]
    changed = module_build._changes(solids, {"edit": {"1": {"facets": [None, "b", None, "b"]}}})
    first, second = [solid_model.construct(rows, [2, 2, 2], construction_version=13) for rows in (solids, changed)]
    assert len(first) == 1 and first[0].joined == (0, 1)
    assert mesh_digest(first) == mesh_digest(second)


@pytest.mark.parametrize("opt,message", [
    ({"sections": None}, "cover"),
    ({"sections": [[0, 100, 50, 0]]}, "cover"),
    ({"sections": [[0, 100, 50, 0], [100, 100, 50]]}, "4 finite"),
    ({"sections": [[0, 100, 50, 0], [100, 100, 50, np.nan]]}, "4 finite"),
    ({"sections": KEYS[1:]}, "increase"),
    ({"sections": KEYS[:-1]}, "increase"),
    ({"sections": [KEYS[0], KEYS[1], KEYS[1], KEYS[-1]]}, "increase"),
    ({"sections": [KEYS[0], [65, 0, 100, 90], KEYS[-1]]}, "positive"),
    ({"sections": [KEYS[0], [100, 70, 50, 360]]}, "welded"),
    ({"sections": [KEYS[0], [100, 100, 50, 160]]}, "welded"),
    ({"sections": KEYS, "interpolate": "unspecified"}, "linear or smooth"),
    ({"interpolate": "smooth"}, "requires sections"),
    ({"sections": KEYS, "endOutline": [[-50, -50], [-50, 50], [50, 50], [50, -50]]}, "loft"),
])
def test_invalid_section_contracts_report_the_specific_problem(opt, message):
    with pytest.raises(ValueError, match=message):
        solid_model.construct([["sweep", "a", LOOP, 4, 3, opt]], [1] * 3, construction_version=13)


def test_legacy_static_sweep_and_unrelated_operations_are_unchanged():
    recipe = {"size": [1, 1, 1], "purpose": "highpoly",
              "solids": [["sweep", "a", LOOP, 4, 3, {"n": 12, "up": [0, 0, 1]}]]}
    old, new = [module_lods.detail_shells({**recipe, "constructionVersion": v}) for v in (12, 13)]
    assert mesh_digest(old) == mesh_digest(new)
    altered = module_build._changes(recipe["solids"], {"edit": {"0": {"sections": KEYS}}})
    with pytest.raises(ValueError, match="version 13"):
        module_lods.detail_shells({**recipe, "solids": altered, "constructionVersion": 12})
    with pytest.raises(ValueError, match="require a sweep"):
        solid_model.construct([["box", "a", 0, 0, 0, 10, 20, 30, {"sections": KEYS}]], [1] * 3, construction_version=13)
