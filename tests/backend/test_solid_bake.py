"""Projection evidence, true detail transfer and immutable geometry reuse."""

import numpy as np
import pytest
from PIL import Image

from core_daemon import solid_bake as sb
from core_daemon import solid_surfaces, surface_detail, texture_plan
from core_daemon.store import Problem
from core_daemon.workflow.model3d import game_surface, geometry_cache, module_lods


def _design():
    return {
        "purpose": "highpoly",
        "size": [1, 0.25, 1],
        "palette": solid_surfaces.validate_palette({"base": ["101522", 0.6, 0.2], "mark": ["ca1205", 0.35, 0.6]}),
        "solids": [["box", "base", 0, 0, 0, 100, 90, 100], ["box", "mark", 0, 48, 0, 32, 9, 32, {"detail": 3}]],
    }


def test_variable_tessellation_mitre_regrouping_preserves_every_rod(tmp_path):
    # Rounding a short shared radius can put different pairs in the same
    # junction bucket. This old recipe must remain replayable without edits.
    starts = [(44, 4.8, -33), (44, -12, -19), (44, -12, -47)]
    rec = {
        **_design(), "constructionVersion": 10, "size": [1.910218, 2.842709, 1.889016],
        "solids": [["rod", "base", *p, 48, -6.5, -33, .53, {"detail": 2}] for p in starts],
    }
    high = module_lods.detail_shells(rec)
    low = module_lods.detail_shells(dict(rec, purpose="game", gameSampling=1, resolutions={"0": 2, "1": 3, "2": 3}))
    assert [s.joined for s in high] == [(0, 1), ()]
    assert [s.joined for s in low] == [(), (1, 2)]
    assert sb._correspondence(high, low, [])[0] == [0, (0, 1)]
    assert sb._correspondence(low, high, [])[0] == [(0, 1), 1]
    uv, _ = sb.unwrap(low, rec["palette"], 256)
    result = sb.maps(high, low, rec["palette"], uv, 256, tmp_path)
    assert result["bakeQuality"]["projectionHitRatio"] > .999
    assert result["bakeQuality"]["backend"] == "cpu"
    with pytest.raises(ValueError, match="operations differ"):
        sb._correspondence(high, low[:-1], [])
    with pytest.raises(ValueError, match="operations differ"):
        sb._correspondence(high + high, low + low, [])
    updated = dict(rec, constructionVersion=11)
    for mode in (updated, dict(updated, purpose="game", gameSampling=1, resolutions={"0": 2, "1": 3, "2": 3})):
        assert [s.joined for s in module_lods.detail_shells(mode)] == [(0, 1, 2)]


def test_removed_detail_projects_material_id_ao_thickness_and_true_source_colour(tmp_path):
    rec = _design()
    high = module_lods.detail_shells(rec)
    low = module_lods.detail_shells({**rec, "purpose": "game", "bakeOnly": [1]})
    uv, report = sb.unwrap(low, rec["palette"], 128)
    assert report["triangles"] == 12
    base = [np.full((32, 32, 3), c, np.uint8) for c in ((16, 21, 34), (202, 18, 5))]
    with pytest.raises(ValueError, match="operations differ"):
        sb.maps(high, low, rec["palette"], uv, 128, tmp_path)
    result = sb.maps(high, low, rec["palette"], uv, 128, tmp_path, bake_only=[1], base=base)
    assert set(result["maps"]) == {*sb.CHANNELS, "albedo"}
    assert result["bakeQuality"]["detailProjectedPixels"] > 5
    assert result["bakeQuality"]["bakeOnlyShells"] == 1
    assert result["bakeQuality"]["unprojectedShells"] == 0

    def image(key):
        with Image.open(result["maps"][key]) as im:
            return np.asarray(im)

    mask = image("material_id") == 2
    assert mask.any() and (~mask).any()
    assert (image("albedo")[mask] == [202, 18, 5]).all()
    assert (image("albedo")[~mask] == [16, 21, 34]).all()
    assert image("ao").min() < 255 and image("thickness").max() > 0
    assert len(sb.paint(result, rec["palette"])["orm"]) > 0
    with pytest.raises(ValueError, match="unknown bake-only"):
        sb.maps(high, low, rec["palette"], uv, 128, tmp_path, bake_only=[1, 3])
    with pytest.raises(ValueError, match="cannot omit"):
        module_lods.detail_shells({**rec, "bakeOnly": [1]})


def test_nearest_surface_uses_barycentrics_and_rejects_backfaces_and_distant_fills():
    tri = np.asarray([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], np.float32)
    points = np.array([[0.25, 0.25, 0.01], [0.7, 0.7, 0.01], [0.35, 0.35, -0.01], [4.0, 0.0, 0.0]], np.float32)
    normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, 1]], np.float32)
    ids, bary, dist = sb._nearest_surface(points, normals, tri, 0.4)
    np.testing.assert_array_equal(ids, [0, 0, -1, -1])
    np.testing.assert_allclose(bary[:2], [[0.5, 0.25, 0.25], [0, 0.5, 0.5]], atol=1.0e-6)
    assert 0.282 < dist[1] < 0.284


def test_geometry_cache_does_not_recompile_for_colour_and_rejects_changed_source():
    rec = _design()
    built = module_lods.detail_shells(rec)
    rec["geometrySha256"] = geometry_cache.mesh_digest(built)
    rec["palette"]["base"][0] = "203080"
    assert module_lods.detail_shells(rec)[0] is built[0]
    with pytest.raises(ValueError):
        built[0].points[0, 0] = 0
    rec["solids"][1][2] = 21
    with pytest.raises(Problem) as error:
        module_lods.detail_shells(rec)
    assert error.value.code == "MASTER_INTEGRITY"


def test_master_texture_plan_separate_from_platform_and_native_detail():
    rec = _design()
    shells = module_lods.detail_shells(rec)
    close = texture_plan.assess(shells, importance=1.8, view_distance=0.3)
    far = texture_plan.assess(shells, importance=0.55, view_distance=30.0)
    assert 1024 <= far["sourcePx"] < close["sourcePx"] <= 8192
    assert texture_plan.for_platform(close, 512, 512) <= 512
    assert texture_plan.for_platform(close, 4096, 1024) > 512
    params = rec["palette"]["mark"]
    params[3] = {"micro": [0.11, 0.12, 0.13]}
    native = surface_detail.render(params, 1024)[0]
    mip = surface_detail.reduce_base(native, 512)
    np.testing.assert_array_equal(mip, surface_detail.render(params, 512)[0])
    assert not np.array_equal(native[::2, ::2], native[1::2, 1::2])


def test_strip_refinement_keeps_periodic_neighbours_across_chunk_edges():
    rng = np.random.default_rng(155)
    source = rng.integers(0, 256, (85, 251), dtype=np.uint8)
    dx, dy = rng.normal(size=(2, 85, 251)).astype(np.float32)
    full = surface_detail._refine(source, dx, dy)
    strips = []
    for start in range(0, len(source), 16):
        stop = min(len(source), start + 16)
        halo = source[np.arange(start - 1, stop + 1) % len(source)]
        strips.append(surface_detail._refine(halo, dx[start:stop], dy[start:stop], halo=True))
    np.testing.assert_array_equal(np.vstack(strips), full)


def test_large_projection_and_small_jobs_complete_in_source_order(monkeypatch):
    from core_daemon.workflow import runtime

    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 0.1)
    submitted = []

    def work(entry):
        submitted.append(entry[1])
        return entry[1], entry[0]

    plan = {"b": {"side": 1024, "triangles": 10}, "a": {"side": 256, "triangles": 10}}
    result = game_surface._run_projections(list(enumerate(["a", "b"])), plan, work, lambda: None)
    assert submitted == ["b", "a"]
    assert list(result.items()) == [("a", 0), ("b", 1)]


def test_cuda_failure_only_retries_regular_errors_and_respects_cpu_mode(monkeypatch):
    from core_daemon import bake_backend as backend

    monkeypatch.setenv("ASSET_STUDIO_BAKE_BACKEND", "cuda")
    calls = []

    def cpu(*args):
        calls.append("cpu")
        return None, None, {}, None

    def fail(*args):
        calls.append("cuda")
        args[5]()
        raise RuntimeError("driver error")

    monkeypatch.setattr(backend, "_cuda", fail)

    def invoke(check=lambda: None):
        return backend.sample(cpu, None, None, None, 1024, 12, check, None, None)

    assert invoke()[2] == {"backend": "cpu", "cudaFallback": "RuntimeError"}
    assert calls == ["cuda", "cpu"]
    calls.clear()

    def check():
        if calls:
            raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"):
        invoke(check)
    assert calls == ["cuda"]
    monkeypatch.setenv("ASSET_STUDIO_BAKE_BACKEND", "cpu")
    assert invoke()[2] == {"backend": "cpu"}
    assert calls == ["cuda", "cpu"]


def test_bake_does_not_infer_optics_or_material_from_colour_and_thickness(tmp_path):
    maps = {}
    for k, data in {
        "material_id": [[1, 2, 3, 4, 5, 6]] * 2,
        "ao": [[255] * 6] * 2,
        "curvature": [[128] * 6] * 2,
        "thickness": [[0] * 6, [255] * 6],
        "normal": [[128] * 6] * 2,
    }.items():
        maps[k] = tmp_path / f"{k}.png"
        Image.fromarray(np.array(data, np.uint8)).save(maps[k])
    palette = {
        name: [colour, 0.3, metal, {}, emission, alpha, 0.0]
        for name, colour, metal, emission, alpha in [
            ("warm", "ff6600", 0, 0, 0.4),
            ("green", "22ff22", 0, 0, 0.45),
            ("white", "eeeeee", 0, 0, 0.4),
            ("opaque", "ff0000", 0, 0, 1),
            ("metal", "ff2211", 0.9, 0, 0.3),
            ("light", "88ffff", 0, 1, 0.5),
        ]
    }
    tint = sb.paint({"maps": maps, "finishes": list(palette), "resolution": 6}, palette)["tint"]
    np.testing.assert_allclose(tint, 1)
    from io import BytesIO

    palette["warm"][3] = {"edge": [0.6, 0.2, 0.5]}
    palette["warm"][6] = 1
    Image.fromarray(np.full((2, 6), 255, np.uint8)).save(maps["curvature"])
    out = sb.paint({"maps": maps, "finishes": list(palette), "resolution": 6}, palette)
    packed = np.asarray(Image.open(BytesIO(out["orm"])))
    assert packed[0, 0].tolist() == [255, 128, 128]
    assert packed[0, 1].tolist() == [255, 77, 0]


def test_busy_adapter_is_not_permanently_disabled(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from core_daemon import bake_backend as backend

    def busy(_):
        raise RuntimeError("Failed to acquire primary context for device")

    driver = SimpleNamespace(ScopedDevice=busy)
    device = SimpleNamespace(free_memory=2 << 30)
    monkeypatch.setitem(sys.modules, "warp", driver)
    monkeypatch.setattr(backend, "nvidia_free_bytes", lambda: 3 << 30)
    assert backend._free_bytes(device) == 0
    driver.ScopedDevice = nullcontext
    assert backend._free_bytes(device) == device.free_memory


def test_optional_cuda_respects_source_ids_cage_uv_and_sampling(tmp_path, monkeypatch):
    from core_daemon import bake_backend as backend

    pytest.importorskip("warp")
    if not backend._get_device() or backend._free_bytes(backend._get_device()) < 600 * 1024**2:
        pytest.skip("no compatible CUDA adapter with free memory")
    rec = _design()
    high = module_lods.detail_shells(rec)
    low = module_lods.detail_shells({**rec, "purpose": "game", "bakeOnly": [1]})
    uv, _ = sb.unwrap(low, rec["palette"], 128)
    base = [np.full((32, 32, 3), c, np.uint8) for c in ((16, 21, 34), (202, 18, 5))]
    output = {}
    for mode in ("cpu", "cuda"):
        monkeypatch.setenv("ASSET_STUDIO_BAKE_BACKEND", mode)
        result = sb.maps(high, low, rec["palette"], uv, 128, tmp_path / mode, bake_only=[1], base=base)
        assert result["bakeQuality"]["backend"] == mode
        assert not result["bakeQuality"]["misses"]
        assert result["bakeQuality"]["detailProjectedPixels"] > 5
        for name, path in result["maps"].items():
            with Image.open(path) as im:
                data = np.asarray(im, dtype=np.int16)
            if mode == "cpu":
                output[name] = data
            else:
                assert np.max(np.abs(data - output[name])) <= (0 if name in ("albedo", "material_id") else 1)


def test_silhouette_cuts_retained_on_thin_simplified_panels():
    rec = {
        "purpose": "game",
        "solids": [["box", "base", 0, 0, 0, 100, 1, 100, {"cut": 27}]],
        "size": [1, 0.01, 1],
        "resolutions": {"0": 4},
    }
    (legacy,) = module_lods.detail_shells({**rec, "constructionVersion": 1})
    (panel,) = module_lods.detail_shells({**rec, "constructionVersion": 2})
    assert len(legacy.faces) == 6 and len(panel.faces) > 6
    assert not np.any((np.abs(panel.points[:, 0]) > 0.48) & (np.abs(panel.points[:, 2]) > 0.48))
