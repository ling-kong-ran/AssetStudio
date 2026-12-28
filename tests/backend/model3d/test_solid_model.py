from dataclasses import replace

import manifold3d
import numpy as np
import pytest

from core_daemon import solid_model, solid_ops
from core_daemon import solid_surfaces as ss
from core_daemon.solid_model import construct
from core_daemon.workflow.model3d.geometry_cache import mesh_digest
from core_daemon.workflow.model3d.module_lods import detail_shells

from stage_quality_helpers import topology_faults


@pytest.mark.parametrize(
    "shape, axis, bevel", [("prism", "x", 0), ("prism", "y", 9), ("prism", "z", 9), ("loft", "z", 0)]
)
def test_uneven_convex_profile_works_with_either_cap_diagonal(shape, axis, bevel):
    outline = [[-50, -44], [-32, -50], [40, 28], [50, 42], [30, 50], [-50, 50]]
    opt = {"outline": outline, "axis": axis, "mirror": "x", "cap": "lid"}
    if shape == "loft":
        opt["rings"] = [[-50, 98, 100], [-15, 92, 85, -2, 1], [50, 76, 80, 5, -4]]
    else:
        opt["bevel"] = bevel
    row = [shape, "body", 31, -21, -3, 5, 25, 59, opt]
    if shape == "prism":
        with pytest.raises(ValueError, match="folded"):
            construct([row], [1.5, 1.2, 2.5], high_poly=True, construction_version=8)
    for reverse in (False, True):
        opt["outline"] = outline[::-1] if reverse else outline
        shells = construct([row], [1.5, 1.2, 2.5], high_poly=True, construction_version=9)
        assert len(shells) == 2
        for shell in shells:
            assert set(shell.finishes) == {"body", "lid"}
            assert np.isfinite(shell.charts).all()
            solid_model._validate(shell.points[shell.faces[:, ::-1]])
            assert not topology_faults(shell.points, shell.faces)


@pytest.mark.parametrize(
    "options, shape, rise",
    [
        ({"high_poly": True}, {"n": 12}, 13),
        ({"high_poly": True}, {"cut": 14}, 0),
        ({"game_sampling": 1}, {"cut": 14}, 13),
        ({"game_sampling": 1}, {}, 0),
        ({"simplify": 3}, {}, 13),
        ({"simplify": 3}, {"n": 12}, 0),
    ],
)
def test_periodic_sweep_shares_one_mitred_return_section(options, shape, rise):
    path = [[-32, 0, -39], [31, rise, -38], [40, 0, 25], [10, 0, 36], [-32, 0, 39]]
    row = ["sweep", "trim", [*path, path[0]], 3, 4, {**shape, "cap": "plug"}]
    (loop,) = construct([row], [2, 1.5, 2.7], construction_version=8, **options)
    assert len(loop.points) == len(loop.faces) == len(path) * loop.sides
    assert set(loop.finishes) == {"trim"}
    assert np.isfinite(loop.charts).all()
    assert not topology_faults(loop.points, loop.faces)
    (archived,) = construct([row], [2, 1.5, 2.7], construction_version=7, **options)
    assert "plug" in archived.finishes


def test_sweep_only_welds_exact_return_and_rejects_reversing_at_the_seam():
    path = [[0, 0, 0], [40, 0, 0], [40, 0, 30], [0, 0, 30], [0, 0, 0.2]]
    op = ["sweep", "trim", path, 4, 4, {"cap": "end"}]
    (a,) = construct([op], [1, 1, 1], construction_version=7)
    (b,) = construct([op], [1, 1, 1], construction_version=8)
    assert np.array_equal(a.points, b.points)
    assert np.array_equal(a.charts[-2:], b.charts[-2:])
    assert np.array_equal(a.faces, b.faces)
    assert a.finishes == b.finishes and "end" in b.finishes
    op[2] = [[0, 0, 0], [40, 0, 0], [40, 0, 30], [10, 0, 0], [0, 0, 0]]
    with pytest.raises(ValueError, match="sweep doubles back"):
        construct([op], [1, 1, 1], construction_version=8)


@pytest.mark.parametrize("shape, straight", [({"n": 12}, False), ({"cut": 14}, False), ({}, True)])
def test_fitted_mitre_strips_keep_edge_lengths_and_one_longitudinal_cut(shape, straight):
    path = [[14, -34, -40], [15, 35, 35]]
    if not straight:
        path.insert(1, [36, 0, 0])
    op = ["sweep", "trim", path, 3, 4, {**shape, "mirror": "x"}]
    shells = construct([op], [1.6, 0.9, 4.2], construction_version=8)
    assert len(shells) == 2
    for shell in shells:
        count, n = len(path) - 1, shell.sides
        # Put mirrored corners in the same path order before comparing.
        order = [0, 3, 2, 1] if shell.faces[0, 1] != shell.faces[1, 0] else [0, 1, 2, 3]
        uv = shell.charts[: count * n, order].reshape(count, n, 4, 2)
        xyz = shell.points[shell.faces[: count * n, order]].reshape(count, n, 4, 3)
        delta = uv[:, :, [1, 2]] - np.roll(uv, -1, axis=1)[:, :, [0, 3]]
        assert (np.count_nonzero(abs(delta).max(axis=(2, 3)) > 1e-6, axis=1) == 1).all()
        for step in (1, 2):
            actual = np.linalg.norm(uv - np.roll(uv, step, axis=2), axis=-1)
            expected = np.linalg.norm(xyz - np.roll(xyz, step, axis=2), axis=-1)
            np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("options", [{"high_poly": True}, {"game_sampling": 1}, {"simplify": 3}])
def test_round_sweep_and_equal_radius_branch_are_one_closed_skin(options):
    items = [
        ["rod", "post", 0, -35, 0, 0, 10, 0, 6, {"n": 24}],
        ["sweep", "tube", [[0, 10, -35], [0, 10, 0], [10, 0, 35]], 6, 6, {"n": 12}],
    ]
    assert len(construct(items, [2, 2, 2], construction_version=6, **options)) == 2
    (joined,) = construct(items, [2, 2, 2], construction_version=7, **options)
    assert joined.joined == (0, 1)
    assert set(joined.finishes) == {"post", "tube"}
    assert not topology_faults(joined.points, joined.faces)
    items[1][4] = 5
    assert len(construct(items, [2, 2, 2], construction_version=7, **options)) == 2


def test_bent_strip_keeps_connected_uv_pairs_and_joins_only_shallow_patches():
    shell = construct([["cylinder", "body", 0, 0, 0, 100, 100, 100, {"n": 32}]], [1, 1, 1])[0]
    # Simulate a wrap cut into many short, already connected strips.
    charts = shell.charts.copy()
    charts[:32] += np.repeat(np.arange(16) * 3.0, 2)[:, None, None]
    cut = replace(shell, charts=charts)
    old = ss.stitch_metric(cut)
    result = ss.stitch_patches(cut)
    a, b = ss._pairs(shell.faces, len(shell.points))
    an = (a // 4) * 4 + (a + 1) % 4
    bn = (b // 4) * 4 + (b + 1) % 4

    def shared(data):
        uv = data.reshape(-1, 2)
        return (abs(uv[a] - uv[bn]).max(1) < 1e-7) & (abs(uv[an] - uv[b]).max(1) < 1e-7)

    assert shared(result)[shared(old)].all()
    assert shared(result).sum() > shared(old).sum()
    # The old revolving UVs have negative handedness. Only newly
    # projected patches use the oriented geometric frame.
    np.testing.assert_array_equal(result[32:], charts[32:])
    changed = np.any(result[:32] != charts[:32], axis=(1, 2))
    for u, v in [(1, 2), (2, 3)]:
        tri = result[:32, [0, u, v]]
        area = np.linalg.det(tri[:, 1:] - tri[:, :1])
        points = shell.points[shell.faces[:32, [0, u, v]]]
        normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        assert (area[changed] > 0).all() and (area[~changed] < 0).all()
        assert (abs(area) >= np.linalg.norm(normal, axis=1) * 0.88).all()


def _solid(shape, *size, finish="body", centre=(0, 0, 0), **options):
    """One construction row, in percent of the module."""
    return [shape, finish, *centre, *size, options]


EXAMPLES = {
    "box": _solid("box", 100, 90, 60, bevel=13),
    "cylinder": _solid("cylinder", 100, 90, 60, bevel=8, n=16),
    "rod": ["rod", "body", -20, 0, 0, 20, 40, 30, 12],
    "tube": _solid("tube", 100, 95, 80, bevel=4, hole=78),
    "loft": _solid("loft", 100, 80, 90, cut=15, rings=[[-50, 100, 100], [20, 80, 78], [50, 30, 20, 5, -10]]),
    "prism": _solid("prism", 100, 40, 85, axis="x", outline=[[-40, -50], [0, 40], [50, -30]]),
}


@pytest.mark.parametrize("options", [{"high_poly": True}, {"simplify": 0}, {"simplify": 3}])
def test_finish_sectors_follow_real_sections_through_deformation_without_changing_geometry(options):
    base = ["loft", "a", 0, 0, 0, 85, 100, 85]
    sections = {"rings": [[-50, 95], [0, 80], [50, 70]], "bend": [0, 28], "twist": 31, "cap": "end"}
    painted = {**sections, "bands": [None, "upper"], "facets": ["right", "front", "left", "back"]}
    (plain,) = construct([[*base, sections]], [1, 2, 1], **options)
    (shell,) = construct([[*base, painted]], [1, 2, 1], **options)
    _check_shell(shell)
    for name in ("points", "faces", "charts"):
        np.testing.assert_array_equal(getattr(shell, name), getattr(plain, name))
    assert list(shell.finishes[:4]) == ["back", "right", "front", "left"]
    first = shell.finishes.index("upper")
    assert set(shell.finishes[first:-2]) == {"upper"}
    assert shell.finishes.count("upper") == first
    assert shell.finishes[-2:] == ("end", "end")


@pytest.mark.parametrize(
    "bad",
    [
        {"bands": ["one"]},
        {"bands": [None, False]},
        {"facets": []},
        {"facets": ["a"] * 9},
        {"facets": [None, None, "Not a slot", None]},
        {"facets": "a"},
    ],
)
def test_invalid_finish_layout_is_rejected(bad):
    with pytest.raises(ValueError):
        construct([["loft", "a", 0, 0, 0, 10, 10, 10, {"rings": [[-50, 100], [0, 90], [50, 80]], **bad}]], [1, 1, 1])


@pytest.mark.parametrize("feature", ["straight", "material_seam", "ridge"])
def test_subgrid_cut_preserves_supporting_planes_and_paint_seams(feature):
    # A tetrahedron with one extra point next to a corner on edge 0-1.
    tip = [2.0e-5, -1.0e-5 if feature == "ridge" else 0, 0]
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], tip], float)
    faces = np.array([[0, 2, 4], [4, 2, 1], [0, 4, 3], [4, 1, 3], [0, 3, 2], [1, 2, 3]])
    names = np.array(["a", "b" if feature == "material_seam" else "a", "c", "c", "d", "d"])
    xyz, tris, slots = solid_ops._straight_cuts(pts, faces, names, 1.0e-5)
    assert len(xyz) == (4 if feature == "straight" else 5)
    assert set(slots) == set(names)
    solid_ops._triangle_quads(xyz, tris, slots)
    if feature == "straight":
        np.testing.assert_array_equal(xyz, pts[:4])
        assert len(tris) == 4
        assert set(map(tuple, tris)) == {(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)}
    else:
        np.testing.assert_array_equal(tris, faces)
        np.testing.assert_array_equal(xyz, pts)


def test_fracture_clearance_moves_only_unsafe_procedural_cut():
    # A diagonal plane just missing a corner produces two vertices closer
    # together than export welding can represent after quad subdivision.
    body = manifold3d.Manifold.cube(size=(1, 1, 1))
    normal = np.ones(3) / np.sqrt(3)
    weld = 1e-5
    near = float(normal[0] + 0.22 * weld)
    initial = body.trim_by_plane(normal, near)
    corrected = solid_ops._safe_fracture(body, normal, near, near, weld)
    assert solid_ops._cut_margin(initial, weld) < 1 <= solid_ops._cut_margin(corrected, weld)
    assert corrected.volume() == pytest.approx(initial.volume(), rel=0.001)
    far = near + 0.06
    clean = body.trim_by_plane(normal, far)
    kept = solid_ops._safe_fracture(body, normal, far, far, weld)
    np.testing.assert_array_equal(kept.to_mesh64().vert_properties, clean.to_mesh64().vert_properties)
    # If the only safe nudge would noticeably change volume, retain the
    # original and let the existing topology check report it.
    coarse = 1e-3
    dubious = float(normal[0] + 0.22 * coarse)
    guard = solid_ops._safe_fracture(body, normal, dubious, dubious, coarse)
    assert guard.volume() == pytest.approx(body.trim_by_plane(normal, dubious).volume(), abs=1.0e-12)


def _check_shell(s):
    q = s.points[s.faces]
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    a, b, c = f.transpose(1, 0, 2)
    volume = (a * np.cross(b, c)).sum() / 6
    u, v, w, x = s.charts.transpose(1, 0, 2)

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    uv = np.min(cross(v - u, w - u) * cross(w - u, x - u))
    e = np.column_stack([s.faces.ravel(), np.roll(s.faces, -1, axis=1).ravel()])
    assert sorted(e.tolist()) == sorted(e[:, ::-1].tolist())
    assert len(np.unique(e, axis=0)) == len(e)
    assert volume > 0 and uv > 0
    return len(s.faces), round(volume, 3)


@pytest.mark.parametrize("op", EXAMPLES.values(), ids=EXAMPLES)
@pytest.mark.parametrize("level", [0, 1, 2, 4])
def test_closed_shells_and_charts(op, level):
    size = [1.2, 2.2, 1.6]
    (shell,) = construct([op], size, centre=[0, 0.75, -0.5], simplify=level)
    _check_shell(shell)
    np.testing.assert_allclose(np.ptp(shell.points, axis=0), size, atol=1e-6)
    np.testing.assert_allclose(shell.points.min(0) + shell.points.max(0), [0, 1.5, -1], atol=1e-6)
    assert len(shell.faces) == len(shell.finishes) == len(shell.charts)


def test_array_and_mirror_share_winding_and_skip_copies_on_the_symmetry_plane():
    look = {"cap": "enamel", "rim": "trim", "bevel": 3}
    row = ["box", "anodized", 20, -40, 0, 15, 20, 40, {"array": [5, 0, 20, 0], "mirror": "x", "rotate": [0, -15, 0], **look}]
    shells = construct([row], [2, 2, 2])
    assert len(shells) == 10
    for s in shells:
        _check_shell(s)
        assert set(s.finishes) == {"enamel", "trim", "anodized"}
    assert shells[0].points[:, 0].mean() == pytest.approx(-shells[1].points[:, 0].mean())
    assert len(construct([["box", "case", 0, 0, 0, 20, 100, 30, {"mirror": "xyz"}]], [1, 1, 1])) == 1


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("bevel", [0, 4])
def test_concave_prism_caps_are_closed_and_leave_notch_open(reverse, bevel):
    outline = [[-50, -50], [0, -50], [50, -50], [50, 50], [25, 50], [25, 0], [-25, 0], [-25, 50], [-50, 50], [-50, -50]]
    op = ["prism", "metal", 0, 0, 0, 100, 100, 100, {"outline": outline[::-1] if reverse else outline, "bevel": bevel}]
    (shell,) = construct([op], [1, 1, 1])
    _, volume = _check_shell(shell)
    if not bevel:
        assert volume == pytest.approx(0.75)
    centres = shell.points[shell.faces].mean(axis=1)
    assert not ((np.abs(centres[:, 0]) < 0.2) & (centres[:, 2] > 0.005)).any()


@pytest.mark.parametrize(
    "row",
    [
        ["box", "bad path", 1, 2, 3, 4, 5, 6],
        ["box", "case", 0, 0, 0, -1, 3, 4],
        ["box", "case", 0, 0, 0, 10, 20, float("nan")],
        ["prism", "top", 0, 0, 0, 10, 10, 10, {"outline": [[0, 0], [20, 20], [0, 20], [20, 0]]}],
        ["loft", "top", 0, 0, 0, 10, 10, 10, {"rings": [[10, 40], [10, 60]]}],
        ["tube", "top", 0, 0, 0, 10, 10, 10, {"hole": 100}],
        ["cylinder", "bolt", 0, 0, 0, 10, 10, 10, {"n": 1e8}],
        ["loft", "case", 0, 0, 0, 10, 20, 30, {"n": 96, "rings": [[100 * y / 23, 100] for y in range(24)],
                                               "array": [48, 30, 0, 0], "radial": ["y", 48]}],
        ["box", "case", 0, 0, 0, 10, 20, 30, {"file": "a.py"}],
    ],
)
def test_invalid_construction_reports_the_operation(row):
    with pytest.raises(ValueError, match=r"solids\[0\]"):
        construct([row], [1, 2, 3])


PATH = [[-50, -40, 0], [20, -40, 0], [30, 32, 45], [0, 40, 50]]
DRILL = ["cylinder", "metal", 16, -3, 5, 32, 134, 42, {"rotate": [6, 0, 14], "n": 12}]
STUDS = {"on": 0, "count": 14, "spacing": 7, "seed": 12345, "tilt": 20, "spin": 30, "scale": 25}
ADVANCED = {
    "nested_inset": [
        _solid(
            "box", 75, 85, 60, corners=[8, 14, 12, 6], bevelEnds=[3, 7],
            inset=[[89, 89, 3, "rim"], [71, 68, -30, "cavity"]],
        )
    ],
    "raised_floor": [_solid("box", 60, 90, 50, inset=[[75, 75, -20, "rim"], [50, 50, 12]], cut=10)],
    "bent_cylinder": [_solid("cylinder", 50, 100, 50, bend=[35, 12], taper=[20, 40], twist=50, bevel=4)],
    "bent_box": [_solid("box", 50, 100, 50, corners=[0, 18, 0, 0], bend=[22, 15], twist=15)],
    "twisted_loft": [
        _solid(
            "loft", 30, 100, 42, twist=-45, outline=[[-43, -50], [50, -30], [14, 50], [-14, 50]],
            rings=[[-50, 100], [10, 45], [50, 20]],
        )
    ],
    "cut_sweep": [["sweep", "body", PATH, 8, 4, {"cut": 15, "cap": "rim"}]],
    "round_sweep": [["sweep", "body", PATH, 8, 4, {"n": 24}]],
    "fracture": [_solid("box", 100, 100, 100, fracture=[6, 18, 123], rim="rim")],
    "drilled": [_solid("box", 100, 100, 100, difference=[DRILL])],
    "pocket_and_fracture": [
        _solid("box", 100, 100, 100, bevel=6, difference=[["box", "rim", 0, 0, 43, 40, 55, 37]], fracture=[2, 11, 4])
    ],
    "curve": [_solid("box", 2, 6, 10, finish="trim", curve=[7, [-42, -44, 0], [0, 37, 10], [43, 48, 25]])],
    "scatter": [
        ["box", "body", 0, 0, 0, 100, 100, 100],
        _solid("cylinder", 3, 5, 3, finish="trim", centre=(0, 2, 0), n=8, scatter=STUDS),
    ],
}


@pytest.mark.parametrize("ops", ADVANCED.values(), ids=ADVANCED)
def test_advanced_solids_remain_closed_and_uv_safe_across_lods(ops):
    previous = None
    for level in range(-1, 5):
        shells = construct(ops, [1.5, 1.2, 1.08], high_poly=level < 0, simplify=max(level, 0))
        for shell in shells:
            _check_shell(shell)
        materials = {f for s in shells for f in s.finishes}
        data = ss.export_glb(shells, {key: ["223344", 0.47, 0.64] for key in materials}, stage="uv")
        assert data[:4] == b"glTF"
        if previous:
            assert [s.source for s in shells] == [s.source for s in previous]
        previous = shells


@pytest.mark.parametrize(("option", "points"), [
    ({"array": [3, -25, 0, 0]}, [(25, 0), (0, 0), (-25, 0)]),
    ({"radial": ["z", 4]}, [(25, 0), (0, 25), (-25, 0), (0, -25)]),
    ({"mirror": "x"}, [(25, 0), (-25, 0)]),
])
def test_identical_cutter_positions_are_replayable_without_repeating_geometry(option, points):
    def cut(x, y):
        return ["box", "inner", x, y, 0, 8, 10, 130]

    def build(cutters, version=15):
        return construct([["box", "outer", 0, 0, 0, 100, 100, 100, {"difference": cutters}]],
                         [1, 1, 1], construction_version=version)

    copied = [[*cut(25, 0), option]]
    with pytest.raises(ValueError, match="copies require"):
        build(copied, 14)
    grouped, = build(copied)
    plain, = build([cut(x, y) for x, y in points])
    assert set(grouped.finishes) == {"inner", "outer"}
    _, volume = _check_shell(grouped)
    assert volume == pytest.approx(1 - len(points) * .08 * .1)
    assert volume == pytest.approx(_check_shell(plain)[1])
    assert mesh_digest([grouped]) == mesh_digest(build(copied))
    old = build([cut(25, 0)], 14)
    assert mesh_digest(old) == mesh_digest(build([cut(25, 0)], 13))


def test_cut_surface_failures_identify_measured_location_and_export_precision():
    square = np.array([[1., 0, 0], [2., 0, 0], [2., 1, 0], [1., 1, 0]])
    thin = square * [1., 1.e-12, 1.]
    with pytest.raises(ValueError, match=r"undersized feature.*1 invalid quads.*face 1 near \[1.5, 5e-13, 0\].*area 5e-13"):
        solid_model._validate(np.stack((square, thin)))
    with pytest.raises(solid_model._Folded, match=r"folded.*2 invalid quads.*1 folded/zero, 1 below"):
        solid_model._validate(np.stack((square[[0, 2, 1, 3]], thin)))


def test_difference_checks_cancellation_and_memory_before_boolean(monkeypatch):
    from core_daemon.workflow import procs
    import threading

    row = ["box", "a", 0, 0, 0, 100, 100, 100,
           {"difference": [["box", "b", x, 0, 0, 9, 10, 150, {"array": [2, 20, 0, 0]}] for x in (-30, 10)]}]
    stop = threading.Event()
    stop.set()
    with procs.bind(None, "", lambda: "", stop=stop), pytest.raises(procs.Cancelled):
        construct([row], [1, 1, 1], construction_version=15)
    original = solid_model.const
    monkeypatch.setattr(solid_model, "const", lambda key: 20 if key == "model3d.faces" else original(key))
    with pytest.raises(ValueError, match=r"difference\[1\].*host and cutting meshes.*20"):
        construct([row], [1, 1, 1], construction_version=15)


def test_nested_cutters_use_the_parent_section_capabilities_and_report_their_location():
    block = ["box", "body", 0, 0, 0, 100, 100, 100]
    turns = {"axis": "z", "outline": [[-40, -45], [45, -45], [40, 40], [-42, 35]],
             "rings": [[-50, 100, 100, 0, 0, -17], [0, 80, 98, 8, 0, 0], [50, 90, 85, -4, 2, 11]]}
    cutter = ["loft", "rim", 8, -9, 0, 42, 34, 170, turns]
    ops = [block + [{"difference": [cutter]}]]
    with pytest.raises(ValueError, match=r"difference\[0\]: ring"):
        construct(ops, [1, 1, 1], construction_version=14)
    for high in (True, False):
        mesh, = construct(ops, [1, 1, 1], high_poly=high, construction_version=15)
        assert set(mesh.finishes) == {"body", "rim"}
        assert 0.75 < _check_shell(mesh)[1] < 1
    invalid = [*cutter[:-1], {**turns, "rings": [[0, 50], [0, 90]]}]
    with pytest.raises(ValueError, match=r"solids\[0\]: difference\[1\]: ring heights"):
        construct([block + [{"difference": [cutter, invalid]}]], [1, 1, 1], construction_version=15)


def test_real_cut_and_hollow_body_preserve_material_and_volume():
    block = ["box", "body", 0, 0, 0, 100, 100, 100]
    punch = ["box", "rim", 10, 0, 0, 40, 135, 60]
    spec = [block + [{"difference": [punch]}]]
    mesh = construct(spec, [1.0, 1.0, 1.0])
    assert set(mesh[0].finishes) == {"body", "rim"}
    _, volume = _check_shell(mesh[0])
    assert volume == pytest.approx(1.0 - 0.4 * 0.6)
    assert mesh_digest(mesh) == mesh_digest(construct(spec, [1.0, 1.0, 1.0]))
    relief = construct([block + [{"inset": [[80, 80, -25, "rim"]]}]], [1.0, 1.0, 1.0])
    assert _check_shell(relief[0])[1] == pytest.approx(1.0 - 0.8 * 0.8 * 0.25)


def test_scatter_keeps_its_spacing_and_repeats_with_the_seed():
    def anchors(params, size):
        support = construct([["box", "base", 0, 0, 0, 100, 100, 100]], size)
        return np.stack([point for _, point, _ in solid_ops.scatter(params, support)])

    def closest(points):
        return np.linalg.norm(points[None] - points[:, None], axis=2)[np.triu_indices(len(points), 1)].min()

    # A tight fit takes restarts, which leave no partial copies and do not shrink the gaps.
    plate, tight = [2, 0.2, 2], {"spacing": 21, "count": 22, "seed": 3}
    points = anchors(tight, plate)
    np.testing.assert_array_equal(points, anchors(tight, plate))
    np.testing.assert_allclose(points[:, 1], 0.1)
    assert len(points) == 22 and closest(points) >= 0.42
    with pytest.raises(ValueError, match="spacing cannot fit"):
        anchors({**tight, "spacing": 94}, plate)

    # Automatic spacing follows the small cap that faces the normal, not the tall sides; an explicit gap is kept.
    pole, auto = [0.2, 5.0, 0.2], {"count": 7, "seed": 41, "normal": [0, 1, 0], "spacing": "auto"}
    points = anchors(auto, pole)
    np.testing.assert_array_equal(points, anchors(auto, pole))
    assert len(points) == 7 and closest(points) > 0.055
    assert np.allclose(points[:, 1], 2.5) and np.abs(points[:, [0, 2]]).max() <= 0.101
    with pytest.raises(ValueError, match="spacing cannot fit"):
        anchors({**auto, "spacing": 12}, pole)

    # The copies stay in the operation that scattered them, and stick into the surface.
    first, again = (construct(ADVANCED["scatter"], [1, 1, 1], high_poly=True) for _ in range(2))
    assert len(first) == 15 and {s.source for s in first} == {0, 1}
    assert mesh_digest(first) == mesh_digest(again)
    top = first[0].points[:, 1].max()
    assert all(s.points[:, 1].min() < top < s.points[:, 1].max() for s in first[1:])


@pytest.mark.parametrize(
    "options",
    [
        {"inset": [[110, 90, 2]]},
        {"inset": [[94, 94, -100]]},
        {"inset": [[80, 80, 1], [81, 81, 1]]},
        {"bend": [125, 90]},
        {"taper": [-5, 10]},
        {"corners": [12, -10, 12, 12]},
        {"scatter": {"on": 0, "count": 3}},
        {"fracture": [0, 10, 1]},
        {"difference": [["box", "cut", 0, 0, 0, 200, 200, 200]]},
        {"difference": [["box", "cut", 0, 0, 0, 40, 150, 40, {"difference": [[]]}]]},
        {"curve": [10, [2, 2, 2], [2, 2, 2]]},
    ],
)
def test_operator_fails_before_invalid_geometry_can_be_published(options):
    with pytest.raises(ValueError, match=r"solids\[0\]"):
        construct([["box", "body", 0, 0, 0, 100, 100, 100, options]], [1.0, 1.0, 1.0])


@pytest.mark.parametrize("high", [False, True])
def test_capsule_inlay_and_mixed_finish_closed_frame(high):
    inlay = _solid("box", 100, 100, 100, corners=[50] * 4, inset=[[92, 92, 0, "edge"], [80, 80, -10, "edge"]])
    (capsule,) = construct([inlay], [2, 3, 2], high_poly=high)
    _check_shell(capsule)
    assert "edge" in capsule.finishes

    corners = [[-25, 0, -25], [25, 0, -25], [25, 0, 25], [-25, 0, 25]]
    frame = [["rod", ("edge", "body")[i % 2], *corners[i - 1], *corners[i], 5, {"n": 8}] for i in range(4)]
    (loop,) = construct(frame, [1, 0.08, 1], high_poly=high)
    _check_shell(loop)
    assert len(loop.faces) == 4 * 8 and set(loop.finishes) == {"body", "edge"}
    assert len(construct(frame, [1, 0.08, 1], high_poly=high, construction_version=1)) == 4


def test_game_preserves_broad_planes_and_bakes_only_shallow_chips():
    params = {"n": 6, "rings": [[-50, 100], [0, 92], [50, 64]], "fracture": [3, 6, 3], "rim": "edge"}
    base = ["loft", "body", 0, 0, 0, 80, 95, 60]
    rec = {"size": [2, 3, 2], "solids": [[*base, params]], "constructionVersion": 5}
    master = {**rec, "purpose": "highpoly"}
    (before,) = detail_shells(master)
    game = {**rec, "purpose": "game", "resolutions": {"0": 4}}
    (legacy,) = detail_shells(game)
    (current,) = detail_shells({**game, "gameSampling": 1})
    assert legacy.sides == 4 and before.sides == current.sides == 6
    assert len(current.faces) < len(legacy.faces)
    for shell in (before, legacy, current):
        _check_shell(shell)
    assert detail_shells(master)[0] is before
    with pytest.raises(ValueError, match="sampling"):
        detail_shells({**master, "gameSampling": 1})

    for update in ({"fracture": [2, 20, 31]}, {"difference": [["box", "void", 0, 0, 0, 14, 150, 12]]}):
        explicit = [[*base, {**params, **update}]]
        (preserved,) = detail_shells({**game, "gameSampling": 1, "solids": explicit})
        _check_shell(preserved)
        assert "edge" in preserved.finishes
        if "difference" in update:
            assert "void" in preserved.finishes


@pytest.mark.parametrize("kind", ["tube", "cylinder", "loft"])
def test_developed_curves_share_uv_after_nonuniform_fit(kind):
    opts = {"n": 40, "axis": "z", "rotate": [-5, 0, 0], "mirror": "x"}
    if kind == "loft":
        opts["rings"] = [[-50, 100], [-25, 96], [30, 88], [50, 83]]
    else:
        opts["bevel"] = 6
    for s in construct([[kind, "body", 22, 0, 0, 29, 41, 80, opts]], [1.7, 1.04, 3.9], high_poly=True):
        _check_shell(s)
        mirror = s.faces[0, 1] != s.faces[1, 0]
        for band in s.bands:
            row = s.charts[band * s.sides : (band + 1) * s.sides]
            if mirror:
                row = row[:, [0, 3, 2, 1]]
            split = np.linalg.norm(row[:, 1] - np.roll(row[:, 0], -1, axis=0), axis=1)
            assert np.count_nonzero(split > 1.0e-6) <= 1
