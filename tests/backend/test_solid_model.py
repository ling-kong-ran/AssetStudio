import numpy as np
import pytest

from core_daemon.solid_model import construct


@pytest.mark.parametrize("shape", ["prism", "loft"])
@pytest.mark.parametrize("axis", list("xyz"))
@pytest.mark.parametrize("bevel", [0, 9])
def test_uneven_convex_profile_works_with_either_cap_diagonal(shape, axis, bevel):
    from core_daemon import solid_model, stage_quality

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
            tri = shell.faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            check = stage_quality._analyze_part_topology(shell.points, tri, None)
            assert not len(check["boundaryEdges"]) and not len(check["nonManifoldEdges"])
            assert not any(check[k].any() for k in ("inwardMask", "degenerateMask", "duplicateMask"))


def test_automatic_spacing_uses_the_small_eligible_cap_and_never_relaxes_explicit_gaps():
    from core_daemon import solid_ops

    support = construct([["box", "base", 0, 0, 0, 100, 100, 100]], [.2, 5., .2])
    info = {"count": 7, "seed": 41, "normal": [0, 1, 0], "spacing": "auto"}
    points = np.array([p for _, p, _ in solid_ops.scatter(info, support)])
    np.testing.assert_array_equal(points, [p for _, p, _ in solid_ops.scatter(info, support)])
    assert len(points) == 7 and np.allclose(points[:, 1], 2.5)
    assert np.max(abs(points[:, (0, 2)])) <= .101
    d = np.linalg.norm(points[None] - points[:, None], axis=2)
    assert d[np.triu_indices(7, 1)].min() > .055
    with pytest.raises(ValueError, match="spacing cannot fit"):
        list(solid_ops.scatter({**info, "spacing": 12}, support))


def test_tight_scatter_restarts_without_partial_copies_or_reduced_spacing():
    from core_daemon import solid_ops

    plate = construct([["box", "base", 0, 0, 0, 100, 100, 100]], [2, .2, 2])
    params = {"spacing": 21, "count": 22, "seed": 3}

    def anchors():
        return np.stack([p for _, p, _ in solid_ops.scatter(params, plate)])

    points = anchors()
    assert len(points) == 22
    np.testing.assert_array_equal(points, anchors())
    np.testing.assert_allclose(points[:, 1], .1)
    distance = np.linalg.norm(points[:, None] - points[None], axis=2)
    assert np.min(distance[np.triu_indices(len(points), 1)]) >= .42
    with pytest.raises(ValueError, match="spacing cannot fit"):
        next(solid_ops.scatter({**params, "spacing": 94}, plate))


@pytest.mark.parametrize("options", [{"high_poly": True}, {"game_sampling": 1}, {"simplify": 3}])
@pytest.mark.parametrize("shape", [{"n": 12}, {"cut": 14}, {}])
@pytest.mark.parametrize("rise", [0, 13])
def test_periodic_sweep_shares_one_mitred_return_section(options, shape, rise):
    from core_daemon import stage_quality

    path = [[-32, 0, -39], [31, rise, -38], [40, 0, 25], [10, 0, 36], [-32, 0, 39]]
    row = ["sweep", "trim", [*path, path[0]], 3, 4, {**shape, "cap": "plug"}]
    (loop,) = construct([row], [2, 1.5, 2.7], construction_version=8, **options)
    assert len(loop.points) == len(loop.faces) == len(path) * loop.sides
    assert set(loop.finishes) == {"trim"}
    assert np.isfinite(loop.charts).all()
    triangles = loop.faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    measured = stage_quality._analyze_part_topology(loop.points, triangles, None)
    assert not len(measured["boundaryEdges"]) and not len(measured["nonManifoldEdges"])
    assert not any(measured[k].any() for k in ("interiorMask", "inwardMask", "degenerateMask", "duplicateMask"))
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


@pytest.mark.parametrize("shape", [{"n": 12}, {"cut": 14}, {}])
@pytest.mark.parametrize("straight", [True, False])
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
    from core_daemon import stage_quality

    items = [
        ["rod", "post", 0, -35, 0, 0, 10, 0, 6, {"n": 24}],
        ["sweep", "tube", [[0, 10, -35], [0, 10, 0], [10, 0, 35]], 6, 6, {"n": 12}],
    ]
    assert len(construct(items, [2, 2, 2], construction_version=6, **options)) == 2
    (joined,) = construct(items, [2, 2, 2], construction_version=7, **options)
    assert joined.joined == (0, 1)
    assert set(joined.finishes) == {"post", "tube"}
    triangles = joined.faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    measured = stage_quality._analyze_part_topology(joined.points, triangles, None)
    assert not len(measured["boundaryEdges"]) and not len(measured["nonManifoldEdges"])
    assert not any(measured[k].any() for k in ("interiorMask", "inwardMask", "degenerateMask", "duplicateMask"))
    items[1][4] = 5
    assert len(construct(items, [2, 2, 2], construction_version=7, **options)) == 2


def test_bent_strip_keeps_connected_uv_pairs_and_joins_only_shallow_patches():
    from dataclasses import replace

    from core_daemon import solid_surfaces as ss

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


EXAMPLES = [
    ["box", "body", 0, 0, 0, 100, 90, 60, {"bevel": 13}],
    ["cylinder", "body", 0, 0, 0, 100, 90, 60, {"bevel": 8, "n": 16}],
    ["rod", "body", -20, 0, 0, 20, 40, 30, 12],
    ["tube", "body", 0, 0, 0, 100, 95, 80, {"bevel": 4, "hole": 78}],
    [
        "loft",
        "body",
        0,
        0,
        0,
        100,
        80,
        90,
        {"cut": 15, "rings": [[-50, 100, 100], [20, 80, 78], [50, 30, 20, 5, -10]]},
    ],
    ["prism", "body", 0, 0, 0, 100, 40, 85, {"axis": "x", "outline": [[-40, -50], [0, 40], [50, -30]]}],
]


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
        construct(
            [["loft", "a", 0, 0, 0, 10, 10, 10, {"rings": [[-50, 100], [0, 90], [50, 80]], **bad}]], [1, 1, 1]
        )


@pytest.mark.parametrize("feature", ["straight", "material_seam", "ridge"])
def test_subgrid_cut_preserves_supporting_planes_and_paint_seams(feature):
    from core_daemon.solid_ops import _straight_cuts, _triangle_quads

    # A tetrahedron with one extra point next to a corner on edge 0-1.
    tip = [2.0e-5, -1.0e-5 if feature == "ridge" else 0, 0]
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], tip], float)
    faces = np.array([[0, 2, 4], [4, 2, 1], [0, 4, 3], [4, 1, 3], [0, 3, 2], [1, 2, 3]])
    names = np.array(["a", "b" if feature == "material_seam" else "a", "c", "c", "d", "d"])
    xyz, tris, slots = _straight_cuts(pts, faces, names, 1.0e-5)
    assert len(xyz) == (4 if feature == "straight" else 5)
    assert set(slots) == set(names)
    _triangle_quads(xyz, tris, slots)
    if feature == "straight":
        np.testing.assert_array_equal(xyz, pts[:4])
        assert len(tris) == 4
        assert set(map(tuple, tris)) == {(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)}
    else:
        np.testing.assert_array_equal(tris, faces)
        np.testing.assert_array_equal(xyz, pts)


def test_fracture_clearance_moves_only_unsafe_procedural_cut():
    import manifold3d

    from core_daemon.solid_ops import _cut_margin, _safe_fracture

    # A diagonal plane just missing a corner produces two vertices closer
    # together than export welding can represent after quad subdivision.
    body = manifold3d.Manifold.cube(size=(1, 1, 1))
    normal = np.ones(3) / np.sqrt(3)
    weld = 1e-5
    near = float(normal[0] + 0.22 * weld)
    initial = body.trim_by_plane(normal, near)
    corrected = _safe_fracture(body, normal, near, near, weld)
    assert _cut_margin(initial, weld) < 1 <= _cut_margin(corrected, weld)
    assert corrected.volume() == pytest.approx(initial.volume(), rel=0.001)
    far = near + 0.06
    clean = body.trim_by_plane(normal, far)
    kept = _safe_fracture(body, normal, far, far, weld)
    np.testing.assert_array_equal(kept.to_mesh64().vert_properties, clean.to_mesh64().vert_properties)
    # If the only safe nudge would noticeably change volume, retain the
    # original and let the existing topology check report it.
    coarse = 1e-3
    dubious = float(normal[0] + 0.22 * coarse)
    guard = _safe_fracture(body, normal, dubious, dubious, coarse)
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


@pytest.mark.parametrize("op", EXAMPLES)
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_closed_shells_and_charts(op, level):
    size = [1.2, 2.2, 1.6]
    (shell,) = construct([op], size, centre=[0, 0.75, -0.5], simplify=level)
    _check_shell(shell)
    np.testing.assert_allclose(np.ptp(shell.points, axis=0), size, atol=1e-6)
    np.testing.assert_allclose(shell.points.min(0) + shell.points.max(0), [0, 1.5, -1], atol=1e-6)
    assert len(shell.faces) == len(shell.finishes) == len(shell.charts)


def test_array_mirror_and_rotation_share_winding():
    recipe = [
        [
            "box",
            "anodized",
            20,
            -40,
            0,
            15,
            20,
            40,
            {
                "array": [5, 0, 20, 0],
                "mirror": "x",
                "rotate": [0, -15, 0],
                "cap": "enamel",
                "rim": "trim",
                "bevel": 3,
            },
        ]
    ]
    shells = construct(recipe, [2, 2, 2])
    assert len(shells) == 10
    for s in shells:
        _check_shell(s)
        assert set(s.finishes) == {"enamel", "trim", "anodized"}
    assert shells[0].points[:, 0].mean() == pytest.approx(-shells[1].points[:, 0].mean())


def test_mirror_on_the_symmetry_plane_does_not_double_faces():
    assert len(construct([["box", "case", 0, 0, 0, 20, 100, 30, {"mirror": "xyz"}]], [1, 1, 1])) == 1


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("bevel", [0, 4])
def test_concave_prism_caps_are_closed_and_leave_notch_open(reverse, bevel):
    outline = [
        [-50, -50],
        [0, -50],
        [50, -50],
        [50, 50],
        [25, 50],
        [25, 0],
        [-25, 0],
        [-25, 50],
        [-50, 50],
        [-50, -50],
    ]
    op = [
        "prism",
        "metal",
        0,
        0,
        0,
        100,
        100,
        100,
        {"outline": outline[::-1] if reverse else outline, "bevel": bevel},
    ]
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
        ["cylinder", "bolt", 0, 0, 0, 10, 10, 10, {"n": 1e6}],
        ["box", "case", 0, 0, 0, 10, 20, 30, {"array": [48, 30, 0, 0], "radial": ["y", 48]}],
        ["box", "case", 0, 0, 0, 10, 20, 30, {"file": "a.py"}],
    ],
)
def test_invalid_construction_reports_the_operation(row):
    with pytest.raises(ValueError, match=r"solids\[0\]"):
        construct([row], [1, 2, 3])


ADVANCED = [
    [
        [
            "box",
            "body",
            0,
            0,
            0,
            75,
            85,
            60,
            {
                "inset": [[89, 89, 3, "rim"], [71, 68, -30, "cavity"]],
                "corners": [8, 14, 12, 6],
                "bevelEnds": [3, 7],
            },
        ]
    ],
    [["box", "body", 0, 0, 0, 60, 90, 50, {"inset": [[75, 75, -20, "rim"], [50, 50, 12]], "cut": 10}]],
    [["cylinder", "body", 0, 0, 0, 50, 100, 50, {"bend": [35, 12], "taper": [20, 40], "twist": 50, "bevel": 4}]],
    [["box", "body", 0, 0, 0, 50, 100, 50, {"corners": [0, 18, 0, 0], "bend": [22, 15], "twist": 15}]],
    [
        [
            "loft",
            "body",
            0,
            0,
            0,
            30,
            100,
            42,
            {
                "outline": [[-43, -50], [50, -30], [14, 50], [-14, 50]],
                "rings": [[-50, 100], [10, 45], [50, 20]],
                "twist": -45,
            },
        ]
    ],
    [["sweep", "body", [[-50, -40, 0], [20, -40, 0], [30, 32, 45], [0, 40, 50]], 8, 4, {"cut": 15, "cap": "rim"}]],
    [["sweep", "body", [[-50, -40, 0], [20, -40, 0], [30, 32, 45], [0, 40, 50]], 8, 4, {"n": 24}]],
    [["box", "body", 0, 0, 0, 100, 100, 100, {"fracture": [6, 18, 123], "rim": "rim"}]],
    [
        [
            "box",
            "body",
            0,
            0,
            0,
            100,
            100,
            100,
            {"difference": [["cylinder", "metal", 16, -3, 5, 32, 134, 42, {"rotate": [6, 0, 14], "n": 12}]]},
        ]
    ],
    [
        [
            "box",
            "body",
            0,
            0,
            0,
            100,
            100,
            100,
            {"bevel": 6, "difference": [["box", "rim", 0, 0, 43, 40, 55, 37]], "fracture": [2, 11, 4]},
        ]
    ],
    [["box", "trim", 0, 0, 0, 2, 6, 10, {"curve": [7, [-42, -44, 0], [0, 37, 10], [43, 48, 25]]}]],
    [
        ["box", "body", 0, 0, 0, 100, 100, 100],
        [
            "cylinder",
            "trim",
            0,
            2,
            0,
            3,
            5,
            3,
            {
                "n": 8,
                "scatter": {"on": 0, "count": 14, "spacing": 7, "seed": 12345, "tilt": 20, "spin": 30, "scale": 25},
            },
        ],
    ],
]


@pytest.mark.parametrize("ops", ADVANCED)
def test_advanced_solids_remain_closed_and_uv_safe_across_lods(ops):
    from core_daemon.solid_surfaces import export_glb

    previous = None
    for level in range(-1, 5):
        shells = construct(ops, [1.5, 1.2, 1.08], high_poly=level < 0, simplify=max(level, 0))
        for shell in shells:
            _check_shell(shell)
        materials = {f for s in shells for f in s.finishes}
        data = export_glb(shells, {key: ["223344", 0.47, 0.64] for key in materials}, stage="uv")
        assert data[:4] == b"glTF"
        if previous:
            assert [s.source for s in shells] == [s.source for s in previous]
        previous = shells


def test_real_cut_and_hollow_body_preserve_material_and_volume():
    from core_daemon.workflow.model3d.geometry_cache import mesh_digest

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


def test_scatter_is_seeded_on_the_surface_and_not_a_new_task_per_copy():
    from core_daemon.workflow.model3d.geometry_cache import mesh_digest

    ops = ADVANCED[-1]
    a, b = (construct(ops, [1, 1, 1], high_poly=True) for _ in range(2))
    assert len(a) == 15 and {s.source for s in a} == {0, 1}
    assert mesh_digest(a) == mesh_digest(b)
    assert all(s.points[:, 1].min() < a[0].points[:, 1].max() < s.points[:, 1].max() for s in a[1:])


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
        {"fracture": [555, 10, 1]},
        {"difference": [["box", "cut", 0, 0, 0, 200, 200, 200]]},
        {"difference": [["box", "cut", 0, 0, 0, 40, 150, 40, {"difference": [[]]}]]},
        {"curve": [10, [2, 2, 2], [2, 2, 2]]},
    ],
)
def test_operator_fails_before_invalid_geometry_can_be_published(options):
    with pytest.raises(ValueError, match=r"solids\[0\]"):
        construct([["box", "body", 0, 0, 0, 100, 100, 100, options]], [1.0, 1.0, 1.0])


def test_capsule_inlay_and_mixed_finish_closed_frame():
    for high in (False, True):
        solid = construct(
            [
                [
                    "box",
                    "body",
                    0,
                    0,
                    0,
                    100,
                    100,
                    100,
                    {"corners": [50] * 4, "inset": [[92, 92, 0, "edge"], [80, 80, -10, "edge"]]},
                ]
            ],
            [2, 3, 2],
            high_poly=high,
        )
        _check_shell(solid[0])
        assert "edge" in solid[0].finishes
        corners = [[-25, 0, -25], [25, 0, -25], [25, 0, 25], [-25, 0, 25]]
        frame = [["rod", ("edge", "body")[i % 2], *corners[i - 1], *corners[i], 5, {"n": 8}] for i in range(4)]
        (obj,) = construct(frame, [1, 0.08, 1], high_poly=high)
        assert len(obj.faces) == 4 * 8 and set(obj.finishes) == {"body", "edge"}
        _check_shell(obj)
        assert len(construct(frame, [1, 0.08, 1], high_poly=high, construction_version=1)) == 4


def test_game_preserves_broad_planes_and_bakes_only_shallow_chips():
    from core_daemon.workflow.model3d.module_lods import detail_shells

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
