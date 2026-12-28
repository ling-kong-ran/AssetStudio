"""The measured surface is the requested one, even with shared mesh instances and an existing animation."""

from types import SimpleNamespace

import numpy as np
import pytest
from glb_fixture import GlbBuilder
from places import ROOT

from core_daemon import draft_views, mesh_clearance, motion_edit, quality_render
from core_daemon.motion_design import limit, make, measure, rig, skin
from core_daemon.scene_design.bounds import Model, primitives
from core_daemon.store import Store


@pytest.mark.parametrize("width,height", [(37, 9), (12, 43)])
def test_rasterized_parts_are_clipped_before_converting_to_a_linear_index(width, height):
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    for a, b, c, d in ((-2, -3, 3, 4), (width - 3, height - 2, width + 1, height + 3),
                       (width, 0, width + 1, 3), (0, height, 4, height + 1),
                       (-1e12, -8, -9e11, -3), (1e12, 1, 2e12, 4)):
        screen = np.array([[a, b], [c, b], [c, d], [a, d]], float)
        result = set()
        for indices, tri, weights in draft_views._pixels(screen, triangles, width=width, height=height):
            x, y = indices % width, indices // width
            projected = np.einsum("ij,ijk->ik", weights, screen[tri])
            np.testing.assert_allclose(projected, np.column_stack([x, y]), atol=1e-8)
            result.update(zip(x, y))
        assert result == {(x, y) for y in range(height) for x in range(width) if a <= x <= c and b <= y <= d}


def test_a_close_up_does_not_wrap_the_off_camera_mesh_onto_the_next_row():
    builder = GlbBuilder()
    part = builder.primitive({"pos": [[.4, -.4, 1.], [2., -.4, 1.], [2., -2., 1.], [.4, -2., 1.]], "faces": [[0, 1, 2], [0, 2, 3]]})
    scene, *_ = quality_render.load_scene(builder.pack([{"mesh": 0}], [part]))
    shot = quality_render.render(scene, -np.ones(3), np.ones(3), "front", "y_horiz", (False, False),
                                 size=64, check_overlap=True, owner_ids=[7])
    expected = np.zeros((64, 64), dtype=bool)
    expected[44:, 44:] = True  # 31.5 + .4 * 28.8 = 43.02
    np.testing.assert_array_equal(shot.rgba[..., 3] > 0, expected)
    np.testing.assert_array_equal(shot.owners, expected * 7)
    assert not shot.overlap.any()


def test_deformed_vertices_follow_explicit_instances_even_when_a_primitive_is_not_rendered():
    builder = GlbBuilder()
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    mesh = {"pos": points, "normals": np.tile([0., 0, 1.], (3, 1)), "faces": [[0, 1, 2]]}
    skipped = builder.primitive(mesh, mode=0)
    face = builder.primitive(mesh)
    nodes = [{"mesh": 0, "translation": [3., 0, 0]}, {"mesh": 0, "translation": [-2., 0, 0]}]
    data = builder.pack(nodes, [], meshes=[{"primitives": [skipped, face]}])
    sources = []
    scene, *_ = quality_render.load_scene(data, sources=sources)
    model = Model(data)
    assert set(sources) == {(0, 0, 1), (1, 0, 1)} and set(model.part_slices) == {(0, 1), (1, 1)}
    posed = model.placed(None, np.array([0.]))[0]
    posed[model.part_slices[1, 1], 2] = [0, 0, 1]
    parts = quality_render.posed(scene[::-1], sources[::-1], model.part_slices, posed)
    for (prim, normals), where in zip(parts, sources[::-1], strict=True):
        assert prim.points[0, 0] == nodes[where.node_index]["translation"][0]
        assert normals[0, 1] < 0 if where.node_index else normals[0, 1] == 0
    with pytest.raises(ValueError):
        quality_render.posed(scene, sources[:1], model.part_slices, posed)


def weighted():
    builder = GlbBuilder()
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    face = builder.primitive({"pos": points, "normals": np.tile([0., 0, 1.], (3, 1)), "faces": [[0, 1, 2]]})
    # The last source bone only appears in the fifth VEC4. Earlier sets do not move.
    for group in range(5):
        indices = np.arange(group * 4, group * 4 + 4)
        values = (indices <= 16).astype(float) / 17
        face["attributes"][f"JOINTS_{group}"] = builder.accessor(np.tile(np.where(indices <= 16, indices, 0), (3, 1)))
        face["attributes"][f"WEIGHTS_{group}"] = builder.accessor(np.tile(values, (3, 1)))
    face["targets"] = [{"NORMAL": builder.accessor(np.tile([0., 1., 0.], (3, 1)))},
                       {"POSITION": builder.accessor(np.tile([0., 0., 2.], (3, 1)))}]
    nodes = [{"mesh": 0, "skin": 0, "weights": [.5, .5]}, {"children": list(range(2, 18))},
             *({} for _ in range(15)), {"translation": [0, 1.7, 0]}]
    times = builder.accessor([0., 1.])
    samplers = [{"input": times, "output": builder.accessor([[0., 1.7, 0.], [0., 3.4, 0.]])},
                {"input": times, "output": builder.accessor([1., 0., 0., 1.])}]
    channels = [{"sampler": 0, "target": {"node": 17, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "weights"}}]
    return builder.pack(nodes, [face], skins=[{"joints": list(range(1, 18))}],
                        animations=[{"samplers": samplers, "channels": channels}])


def test_every_weight_set_and_each_morph_slot_survive_static_and_animated_sampling():
    body = Model(weighted())
    assert body.extra_weights
    np.testing.assert_allclose(body.placed(None, np.array([0]))[0, 0], [0., .1, 1.], atol=1e-6)
    times = np.array([0., .25, .75, 1.])
    expected = np.column_stack([np.zeros(4), .1 + .1 * times, 2 * times])
    np.testing.assert_allclose(body.placed(0, times, np.array([0]))[:, 0], expected, atol=1e-6)
    for target in (0, 1):
        first = next(iter(primitives(body, target=target)))
        np.testing.assert_allclose(first[1][0], [0., .1, 2. * target], atol=1e-6)


@pytest.mark.parametrize("missing", [("JOINTS_4",), ("WEIGHTS_0",), ("JOINTS_3", "WEIGHTS_3")])
def test_missing_or_skipped_influence_sets_are_reported(missing):
    doc = motion_edit._load_glb(weighted())
    for key in missing:
        del doc.gltf["meshes"][0]["primitives"][0]["attributes"][key]
    with pytest.raises(ValueError, match="JOINTS"):
        Model(doc)


def test_a_rigid_primitive_follows_its_node_even_beside_a_skinned_one():
    doc = motion_edit._load_glb(weighted())
    parts = doc.gltf["meshes"][0]["primitives"]
    parts.append({**parts[0], "attributes": {"POSITION": parts[0]["attributes"]["POSITION"]}})
    doc.gltf["nodes"][0]["translation"] = [2., 0., 0.]
    body = Model(doc)
    frames = body.placed(0, np.array([0., 1.]))
    np.testing.assert_allclose(frames[:, 0], [[0., .1, 0.], [0., .2, 2.]], atol=1e-6)
    np.testing.assert_allclose(frames[:, 3], [[2., 0., 0.], [2., 0., 2.]], atol=1e-6)


def test_contact_on_a_shared_edge_is_distinct_from_a_surface_crossing():
    points = np.array([[0., 0, -1], [0, 0, 1], [1, 0, 0], [-1, -1, 0], [-1, 1, 0], [2, 0, 0]])
    groups = {"one": np.array([[0, 1, 2]]), "two": np.array([[3, 4, 5]])}
    hits = {}
    assert mesh_clearance.surface_crossings(points, groups, 1e-6, hits=hits) == {("one", "two"): 1}
    first, second, at = hits["one", "two"]
    np.testing.assert_array_equal(first, groups["one"])
    np.testing.assert_array_equal(second, groups["two"])
    assert at.shape == (1, 3)
    points[0, 2] = 0
    assert mesh_clearance.surface_crossings(points, groups, 1e-6) == {}
    groups["two"] = np.array([[0, 2, 3]])
    assert mesh_clearance.surface_crossings(points, groups, 1e-6) == {}


def test_topology_joins_exact_seams_only_within_the_same_instance_and_reports_disconnected_pairs():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [1., 1., 0.], [2., 0., 0.],
                       [2., 1., 0.], [3., 0., 0.], [3., 1., 0.], [0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2], [3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 8], [9, 10, 11]])
    instances = np.repeat([19, 21], [9, 3])
    edges = mesh_clearance.SurfaceEdges(points, faces, instances)
    assert edges.between(faces[[0]], faces[[1]]) == (1, 0)
    assert edges.between(faces[[0]], faces[[4]]) == (1, 2)
    assert edges.between(faces[[0, 0]], faces[[4, 5]]) == (1, 2)
    assert edges.between(faces[[5]], faces[[0]]) == (0, None)
    points[3, 0] += 1e-9
    assert mesh_clearance.SurfaceEdges(points, faces, instances).between(faces[[0]], faces[[1]]) == (0, None)


def test_intersection_evidence_uses_actual_joint_indices_and_the_first_peak_of_each_burst(monkeypatch):
    v = object.__new__(skin.Views)
    v.times, v.crossed, v.peak_faces = np.arange(5) / rig.FPS, {}, {}
    v.owners = np.repeat(["a", "b"], [3, 6])
    v.faces = np.arange(9).reshape(3, 3)
    points = np.arange(27, dtype=float).reshape(9, 3)
    # Two entries in the skin palette identify node 7. Zero weights must never establish a shared influence.
    v.body = SimpleNamespace(points=points, placed=lambda *_: points[None], part_slices={(i, 0): slice(i*3, i*3+3) for i in range(3)},
                             movers=[(7, None), (9, None), (7, None)], joints=np.repeat([[0, 1], [1, 0], [2, 1]], 3, axis=0),
                             weights=np.tile([1., 0.], (9, 1)))
    peaks, pair = {}, ("a", "b")
    for frame, targets in enumerate(([1], [1, 2], [1, 2], [], [1])):
        n = len(targets)
        hits = {pair: (v.faces[[0]*n], v.faces[targets], np.zeros((n, 3)))} if n else {}
        v._observe(frame, points, hits, peaks)
    assert set(v.peak_faces) == {(pair, 1), (pair, 4)}
    captured = []

    def capture(text, **values):
        if "shared" in values:
            captured.append(values)
        return text.format(**values)

    monkeypatch.setattr(skin, "tr", capture)
    rows = list(v._intersections())
    assert captured == [{"shared": 1, "connected": 0}, {"shared": 0, "connected": 0}]
    assert all(not row.fails for row in rows)


def test_joins_use_velocity_vectors_even_when_a_cut_reverses_at_the_same_speed():
    times = np.arange(7) / rig.FPS
    places = np.zeros((len(times), 3))
    places[:, 2] = np.array([0, 1, 2, 3, 2, 1, 0]) / rig.FPS
    for design, jobs in (({"clips": [{"at": 0}, {"at": .1}]}, []), ({}, [{"from": 0, "to": .1}, {"from": .1, "to": .2}])):
        goal = {**design, "loop": False, "seconds": .2}
        out = measure.continuity(goal, jobs, times, {"hips": places}, shift=np.zeros_like(places))
        assert len(out) == 1 and out[0].begin == .1 and "2.000" in out[0].what and not out[0].fails
        on_spot = measure.continuity({**goal, "inPlace": True}, jobs, times, {"hips": np.zeros_like(places)}, shift=places)
        assert on_spot[0].what == out[0].what


def test_flight_measurements_include_hips_on_both_sides_of_a_subframe_contact_even_when_a_limb_moves_more():
    from core_daemon.workflow.motion_steps import section_steps

    times = np.arange(10) / rig.FPS
    hips = np.zeros((len(times), 3))
    hips[:, 1] = np.array([0, 1, 2, 1, 0, -1, -1, -1, -1, -1]) / rig.FPS
    foot = hips * 2
    target = {"loop": False, "seconds": .3, "jumps": [{"from": 2 / rig.FPS, "to": .15}]}
    measurements = measure.continuity(target, [], times, {"hips": hips, "right_foot": foot}, shift=np.zeros_like(hips))
    assert [m.begin for m in measurements] == [times[2], times[4], times[5]]
    assert all(not row.fails for row in measurements)
    assert measurements[-1].part == "right_foot"
    assert "[0.0, -1.0, 0.0]" in measurements[-1].what and "[0.0, 0.0, 0.0]" in measurements[-1].what
    assert "1.000" in measurements[-1].what and "2.000" in measurements[-1].what
    jobs = [{"id": section, "from": a, "to": b, "needs": []} for section, a, b in
            (("x", 0., .15), ("y", .15, .24), ("z", .24, .3))]
    state = {"sections": {"about": "", "mark": None, "anchors": {j["id"]: {} for j in jobs}, "shared": target, "clips": {}},
             "preview": {"measurements": [m.out() for m in measurements]}, "plan": {"goal": ""}}
    a, b, c = [section_steps._task(state, job)["sectionJob"]["measuredProblems"] for job in jobs]
    assert a[1:] == b == [str(m) for m in measurements[-2:]]
    assert c == []


def test_a_travelling_loop_compares_positions_and_velocity_after_its_declared_heading_change():
    times = np.arange(4) / rig.FPS
    root = np.array([[0., 1., 0.], [1 / 30, 1., 0.], [2 + 1 / 30, 1., 1.], [2., 1., 1.]])
    places = {"hips": root, "left_hand": root + [[1, 0, 0], [1, 0, 0], [-1, 0, 0], [-1, 0, 0]]}
    design = {"seconds": .1, "loop": True, "path": [{"face": -90}, {"face": 90}]}
    pose, speed = measure.continuity(design, [], times, places, shift=np.zeros_like(root))
    assert "0.00" in pose.what and "0.000" in speed.what
    shift = root - root[:1]
    fixed = {name: track - shift for name, track in places.items()}
    repeated = measure.continuity({**design, "inPlace": True}, [], times, fixed, shift=shift)
    assert [row.what for row in repeated] == [pose.what, speed.what]
    design["path"][1]["face"] = -90
    pose, speed = measure.continuity(design, [], times, places, shift=np.zeros_like(root))
    assert pose.part == "left_hand" and "2000.00" in pose.what and "2.000" in speed.what


def test_local_edit_cannot_swap_surfaces_just_because_the_rig_is_identical(tmp_path):
    store = Store(tmp_path / "studio")
    data = (ROOT / "bridges/mannequins/female_mannequin.glb").read_bytes()
    target = motion_edit._load_glb(data)
    target.gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = [.3, .6, .7, 1]
    other = motion_edit._dump_glb(target)
    standard = "assetstudio_mannequin"
    first, second = [store.import_bytes(value, "body.glb", source="local", skeleton_standard=standard)["id"] for value in (data, other)]
    design = {"seconds": .1, "loop": False, "beats": [{"t": 0, "name": "start", "shows": "start"}]}
    solved, _ = make.checked(design, {}, store)
    old = make.save(store, design, {}, solved=solved, name="old", category="combat", model_id=first)["id"]
    assert limit._same_body(store, old, first) and not limit._same_body(store, old, second)
    part = limit.marked(store, old, ["head"], None)
    new = make.build(store, design, {}, solved=solved, name="new", model_id=second, mark=part, parent_id=old)
    assert motion_edit._load_glb(new.data).gltf["materials"] == target.gltf["materials"]
    assert old != "glb-" + new.sha256 and not any(x["id"] == "glb-" + new.sha256 for x in store.list_assets())
