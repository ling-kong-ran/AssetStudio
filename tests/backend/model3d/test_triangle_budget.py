"""A geometry measurement used by the inspector and the after-archive workflow node."""

from pathlib import Path

import pytest
from joint_fixtures import chest

from core_daemon import ai, engine_lods, glb_file, triangle_budget
from core_daemon.store import Problem, Store, file_digest


@pytest.fixture
def store(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(ai, "ask", lambda *a, **kw: pytest.fail("geometry must not start a generation session"))
    return Store(tmp_path / "data")


def test_recorded_delivery_can_still_be_described():
    line = triangle_budget.budget_text({
        "category": "medium_prop", "platform": "pc", "maxTriangles": 8000, "lodLevels": [1.0, 0.5, 0.25, 0.1]})
    assert "8,000" in line


def test_measurement_counts_placements_only_in_the_active_scene(store, tmp_path):
    path = chest(tmp_path / "original.glb")
    gltf, data, extra = glb_file.read(path)
    gltf["nodes"].append({"mesh": 0, "translation": [1, 1, 1]})
    gltf["nodes"].append({"mesh": 1, "translation": [2, 1, 1]})
    gltf["scenes"] = [{"nodes": [3]}, {"nodes": [0, 1, 2]}]
    gltf["scene"] = 1
    glb_file.write(path, gltf, data, extra)
    asset = store.import_path(path, source="test")
    before = file_digest(path)
    for platform in ("mobile", "pc"):
        estimate = triangle_budget.estimate(store, asset_id=asset["id"], platform=platform, category="small_prop")
        assert estimate["ok"] and estimate["maxTriangles"] == 36 and estimate["source"] == "geometry"
        assert estimate["category"] == "small_prop" and estimate["platform"] == platform
    assert file_digest(path) == before
    with store.open_asset_path(asset["id"]) as stored:
        assert file_digest(stored) == before


def test_a_tiny_guide_cannot_delete_a_closed_component(tmp_path):
    path = chest(tmp_path / "parts.glb")
    result = engine_lods.measure_triangles(path, 1, lambda: None)
    assert 1 < result["maxTriangles"] <= 24


@pytest.mark.parametrize("category, platform", [("", "pc"), ("medium_prop", ""), ("other", "pc"),
                                                 (" Medium_Prop", "pc"), ("medium_prop", "Mobile")])
def test_invalid_profile_is_refused_before_mesh_work(tmp_path, category, platform):
    with pytest.raises(Problem) as caught:
        triangle_budget.measure(tmp_path / "missing.glb", master=None, category=category,
                                platform=platform, check=lambda: None)
    assert caught.value.status == 422


def test_invalid_or_invisible_input_has_no_estimate(tmp_path):
    path = chest(tmp_path / "hidden.glb")
    gltf, data, extra = glb_file.read(path)
    for nodes in ([], [0, 0], [4]):
        gltf.update(scenes=[{"nodes": nodes}], scene=0)
        glb_file.write(path, gltf, data, extra)
        with pytest.raises(Problem):
            engine_lods.measure_triangles(path, 100, lambda: None)
    path.write_bytes(b"missing")
    with pytest.raises(Problem):
        engine_lods.measure_triangles(path, 100, lambda: None)


def test_cancellation_propagates_before_each_prototype(tmp_path):
    path = chest(tmp_path / "parts.glb")
    calls = []
    def check():
        calls.append(True)
        if len(calls) == 2:
            raise InterruptedError()
    with pytest.raises(InterruptedError):
        engine_lods.measure_triangles(path, 20, check)
