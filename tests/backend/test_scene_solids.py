"""The simple bodies of a set: closed, standing on their foot, put or dealt out where the set says, and the sets that ship with the app."""
import json

import numpy as np
import pytest
from glb_fixture import read_accessor, rotation, unpack_glb
from scene_fixtures import PLAIN

from core_daemon.presets import library, store as preset_store
from core_daemon.scene_design import relief, schema, sets, shipped, spread
from core_daemon.store import Store

STONE = {"color": "#8a8078", "rough": .8, "metal": 0, "grain": {"scale": .3, "contrast": .5, "bump": .5, "fine": .8, "lumps": 0, "seed": 3, "fill": {"share": .3, "color": "#4c5a26", "rough": .9, "bump": 1}}}


def solid(shape, size, **more):
    return {"shape": shape, "size": size, "edge": 0, "uneven": 0, "material": STONE, "seed": 5, **more}


def built(store, **parts):
    made = sets.build(store, {**PLAIN, **parts})
    return made, *unpack_glb(made.file("set.glb").read_bytes())


def points(gltf, data, name):
    """Points, normals and triangles of the one primitive of a node."""
    node = next(n for n in gltf["nodes"] if n["name"] == name)
    one, = gltf["meshes"][node["mesh"]]["primitives"]
    return *(read_accessor(gltf, data, one["attributes"][k]).astype(float) for k in ("POSITION", "NORMAL")), read_accessor(gltf, data, one["indices"]).astype(int).reshape(-1, 3)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return Store(tmp_path_factory.mktemp("solids"))


BODIES = [solid("box", [4, 2, .5]), solid("box", [1, 1, 1], edge=.1), solid("box", [1, .4, 3], edge=5, taper=1), solid("box", [2, 9, 2], uneven=1, taper=.3), solid("cylinder", [.6, 5, .9]),
          solid("cylinder", [2, .4, 2], edge=.05, taper=.2), solid("cylinder", [.5, 12, .5], uneven=.6), solid("ball", [2, 1, 3]), solid("ball", [30, 20, 26], uneven=1)]


def test_bodies_are_closed_and_as_large_as_they_say(store):
    """Every edge belongs to two triangles that run it in opposite ways, so there is no hole and no side turned inwards."""
    _, gltf, data = built(store, solids=[{"solid": body, "places": [{"at": [0, 0, 0]}]} for body in BODIES])
    for i, body in enumerate(BODIES):
        position, normal, faces = points(gltf, data, f"solids-{i}-0-0")
        size = np.array(body["size"])
        _, same = np.unique(np.round(position / size.max() * 1e5).astype(int), axis=0, return_inverse=True)
        joined = same.ravel()[faces]
        joined = joined[(joined != np.roll(joined, 1, 1)).all(1)]
        edges = np.concatenate([joined[:, [0, 1]], joined[:, [1, 2]], joined[:, [2, 0]]])
        ways, counts = np.unique(edges, axis=0, return_counts=True)
        assert (counts == 1).all() and {tuple(e) for e in ways} == {tuple(e[::-1]) for e in ways}, body
        corners = position[faces]
        assert np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() > 0, body
        flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        large = np.linalg.norm(flat, axis=1) > 1e-5 * size.max() ** 2
        assert (np.einsum("ij,ij->i", flat, normal[faces].mean(1))[large] > 0).mean() > .995, body
        assert position[:, 1].min() == pytest.approx(0, abs=1e-6)
        if not (body["uneven"] or body.get("taper")):
            assert np.ptp(position, axis=0) == pytest.approx(size, rel=.02), body


def test_a_body_stands_where_it_is_put_and_turned(store):
    """The height counts from the ground there. A turn goes around z, then around x, then around the vertical."""
    hills = {"flat": 5, "height": 20, "scale": 60, "sharp": .3, "seed": 2}
    places = [{"at": [0, 0, 0]}, {"at": [40, 1.5, -25], "turn": [90, 90, 0]}, {"at": [-30, 0, 30], "turn": [0, 90, 90]}]
    made, gltf, data = built(store, ground={"material": STONE, "size": 200, "relief": hills}, solids=[{"solid": solid("box", [1, 2, 3]), "places": places}])
    node, = (n for n in gltf["nodes"] if n["name"].startswith("solids"))
    place, turn = (read_accessor(gltf, data, node["extensions"][spread.INSTANCES]["attributes"][k]).astype(float) for k in ("TRANSLATION", "ROTATION"))
    land = relief.Relief(hills, 100)
    assert land.height(place[1:, [0, 2]]).min() > .1
    assert place[:, 1] == pytest.approx(land.height(place[:, [0, 2]]) + [0, 1.5, 0], abs=1e-4)
    up = np.array([rotation(q)[:3, :3] @ [0, 1, 0] for q in turn])
    assert up == pytest.approx(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]), abs=1e-5)
    assert {n["name"] for n in made.about["nodes"] if n["shadow"]} >= {node["name"]} and made.about["bounds"][1][1] >= place[1, 1] + .5


def test_broken_bodies_are_dealt_out_in_kinds_and_smooth_ones_in_one(store):
    row = {"count": 60, "area": [3, 40], "gather": .5, "size": [.5, 2], "sink": .5, "align": True, "seed": 1}
    made, gltf, data = built(store, spread=[{**row, "solid": solid("ball", [1, 1, 1], uneven=.8)}, {**row, "solid": solid("ball", [1, 1, 1])}])
    names = [n["name"] for n in gltf["nodes"] if n["name"].startswith("spread")]
    kinds = [name for name in names if name.startswith("spread-0")]
    assert len(kinds) > 3 and [name for name in names if name not in kinds] == ["spread-1-0-0"]
    shapes = [points(gltf, data, name)[0] for name in kinds]
    assert all(shapes[0].shape != other.shape or np.abs(shapes[0] - other).max() > .05 for other in shapes[1:])
    assert points(gltf, data, "spread-1-0-0")[0][:, 1].min() == pytest.approx(-.5, abs=.01)
    # The nearest one is seen from close by, so it is finer than one that stays far away.
    far = built(store, spread=[{**row, "area": [300, 400], "solid": solid("ball", [1, 1, 1])}])
    assert len(points(*far[1:], "spread-0-0-0")[2]) < len(points(gltf, data, "spread-1-0-0")[2]) / 2


def test_what_glows_is_in_the_file_with_its_brightness(store):
    """In cd/m2, so that every program can bring it to the exposure of its own picture."""
    lamp = {"color": "#ffffff", "rough": .5, "metal": 0, "glow": {"color": "#ff0000", "strength": 250}}
    _, gltf, _ = built(store, solids=[{"solid": solid("box", [.2, .3, .2], material=lamp), "places": [{"at": [0, 2, 0]}]}])
    node, = (n for n in gltf["nodes"] if n["name"].startswith("solids"))
    made = gltf["materials"][gltf["meshes"][node["mesh"]]["primitives"][0]["material"]]
    assert made["emissiveFactor"] == [1, 0, 0] and made["extensions"] == {"KHR_materials_emissive_strength": {"emissiveStrength": 250}}
    assert "KHR_materials_emissive_strength" in gltf["extensionsUsed"]


@pytest.mark.parametrize("slug", [entry["slug"] for entry in preset_store.bundled(shipped.FAMILY).values()])
def test_a_shipped_set_fits_the_format_and_builds(store, slug):
    values = shipped.values(slug)
    assert schema.set_problems(values) == []
    # Nothing in it hangs on a library that another person does not have.
    assert '"asset"' not in json.dumps(values) and '"maps"' not in json.dumps(values)
    made = sets.build(store, values)
    assert made.about["notes"] == [] and sum(made.file(name).stat().st_size for name in sets.FILES) < 40e6


def test_shipped_sets_are_listed_with_their_values():
    entries = preset_store.bundled(shipped.FAMILY)
    assert len(entries) >= 8
    listed = library.listing("set")
    assert listed["skipped"] == 0 and {row["id"]: row["set"] for row in listed["presets"]} == {entry["slug"]: shipped.values(entry["slug"]) for entry in entries.values()}
    assert all(row["thumb"] and row["bundled"] and len(row["i18n"]) == 13 for row in listed["presets"])
    assert set(shipped.catalogue()) == {entry["slug"] for entry in entries.values()}
    # A new scene begins in one of them.
    assert schema.blank()["set"] in [row["set"] for row in listed["presets"]]
