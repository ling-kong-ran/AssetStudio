from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from core_daemon import const, solid_bake, solid_surfaces
from core_daemon.store import file_digest
from core_daemon.workflow.model3d import derivation_cache as cache
from core_daemon.workflow.model3d import game_surface as gs
from core_daemon.workflow.model3d import module_lods


def _context(root, monkeypatch):
    monkeypatch.setattr(cache, "RESERVE", 0)
    return SimpleNamespace(store=SimpleNamespace(root=root), check_cancelled=lambda: None)


def test_review_cache_preserves_original_maps_and_resists_damage(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import material_source as ms

    ctx = _context(tmp_path, monkeypatch)
    params = ["367494", 0.37, 0.24, {"layers": [["wave", 6, -4, 0.12, 0.08, 0.13]], "micro": [0.1, 0.2, 0.2]}, 0, 1, 0.67]
    calls = []
    original = ms.surface_detail.render

    def instrumented(params, side, **kw):
        calls.append(side)
        return original(params, side, **kw)

    monkeypatch.setattr(ms.surface_detail, "render", instrumented)

    def store(path, p=params):
        return ms._maps(path, p, 512, lambda: None, ctx=ctx)

    approved = tmp_path / "verified"
    reference = ms._maps(approved, params, 512, lambda: None)
    store(None)
    assert calls == [512, 512]
    assert store(tmp_path / "copy") == reference
    assert calls == [512, 512]
    # Editing one channel of the speculative cache must never modify the master.
    next(cache._root(ctx).glob("*.aspart")).write_bytes(b"incomplete")
    assert store(tmp_path / "restored") == reference
    assert calls == [512] * 3
    assert store(tmp_path / "tinted", ["863797", *params[1:]]) != reference
    assert calls == [512] * 4
    assert all(file_digest(approved / p) + ".png" == p for p in reference)
    # A valid cache envelope is insufficient when the PNG itself is damaged.
    key = cache.key("native-pbr1", [params, 512, ms.SLOTS[0]])
    original_png = (approved / reference[0]).read_bytes()
    for png in (original_png[:30], original_png[:-24] + bytes([original_png[-24] ^ 1]) + original_png[-23:]):
        assert cache.put(ctx, key, {}, {"png": png})
        assert store(tmp_path / "recovered") == reference
    assert calls == [512] * 6
    assert not ms._native_png(original_png, 2048)


def test_review_worker_obeys_memory_cancellation_and_review_failure(tmp_path, monkeypatch):
    import threading

    import pytest

    from core_daemon.workflow import runtime
    from core_daemon.workflow.model3d import material_source as ms

    active, done = threading.Event(), threading.Event()
    ctx = _context(tmp_path, monkeypatch)

    def work(state, ctx, stop):
        active.set()
        if stop.wait(5):
            done.set()

    monkeypatch.setattr(ms, "_warm", work)
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 0.5)
    state = {"built": {"a": {}}}
    with ms.during_review(state, ctx):
        assert not active.is_set()
    assert not active.is_set()
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 6.0)
    with pytest.raises(ValueError, match="review"), ms.during_review(state, ctx):
        assert active.wait(3)
        raise ValueError("review")
    assert done.is_set()


def test_atomic_cache_is_bounded_and_recovers_from_damage(tmp_path, monkeypatch):
    ctx = _context(tmp_path, monkeypatch)
    key = cache.key("testing", [1, 2, 3])

    def publish(i):
        assert cache.put(ctx, key, {"id": i}, {"pixels": bytes([i]) * 1000, "alpha": b"a"})
        value, data = cache.read(ctx, key, ["alpha", "pixels"])
        assert data["pixels"] == bytes([value["id"]]) * 1000

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(publish, range(8)))
    assert cache.read(ctx, key, ["alpha"]) is None
    p = cache._file(ctx, key)
    body = p.read_bytes()
    for corrupt in (body[:-5], body + b"x", body[:25] + b"x" * 20 + body[45:], body[:-3] + b"abc"):
        p.write_bytes(corrupt)
        assert cache.read(ctx, key, ["alpha", "pixels"]) is None
    monkeypatch.setitem(const.ENTRIES["disk.model_steps"], "value", 1500 / 2**30)
    unknown = p.with_name("keep.aspart")
    unknown.write_bytes(b"user draft")
    other = cache.key("testing", [2])
    assert cache.put(ctx, other, {}, {"x": b"a" * 1000})
    assert not p.exists() and unknown.read_bytes() == b"user draft"
    monkeypatch.setattr(cache, "RESERVE", 10**19)
    assert not cache.put(ctx, key, {}, {"x": b"test"})


def test_material_only_change_uses_same_projection_and_atlas(tmp_path, monkeypatch):
    ctx = _context(tmp_path, monkeypatch)
    recipe = {
        "solids": [["box", "a", 0, 0, 0, 100, 90, 100], ["box", "b", 0, 48, 0, 25, 10, 25]],
        "palette": solid_surfaces.validate_palette({"a": ["373035", 0.35, 0.2], "b": ["c12022", 0.65, 0.1]}),
        "density": 1024,
        "tileSize": 512,
        "size": [1, 0.3, 1],
        "purpose": "highpoly",
    }
    high = module_lods.detail_shells(recipe)
    game = {**recipe, "purpose": "game", "bakeOnly": [1]}
    low = module_lods.detail_shells(game)
    a, m = gs._atlas(ctx, low, game, 128, 128)
    atlas = tmp_path / "atlas.npy"
    np.save(atlas, a)
    row = {**m, "path": str(atlas), "sha256": file_digest(atlas)}
    assert not m["cached"]
    base = [np.full((32, 32, 3), c, np.uint8) for c in ((55, 48, 53), (193, 32, 34))]
    output = gs._projection(ctx, high, low, game, row, tmp_path / "original", base)
    assert not output["cached"]

    def stop(*a, **k):
        raise AssertionError("unexpected geometry recomputation")

    monkeypatch.setattr(solid_bake, "unwrap", stop)
    monkeypatch.setattr(solid_bake, "maps", stop)
    for i in (1, 2):
        if i == 2:
            game["palette"]["b"][0] = "10a009"
            base[1][:] = [16, 160, 9]
        b, reused = gs._atlas(ctx, low, game, 128, 128)
        np.testing.assert_array_equal(a, b)
        assert reused["cached"]
        result = gs._projection(ctx, high, low, game, row, tmp_path / str(i), base)
        assert result["cached"] and result["recolored"] == (i == 2)
        changed = {
            k for k, p in output["maps"].items() if file_digest(Path(p)) != file_digest(Path(result["maps"][k]))
        }
        assert changed == ({"albedo"} if i == 2 else set())
        assert result["bakeQuality"] == output["bakeQuality"]
    with Image.open(result["maps"]["material_id"]) as image:
        marked = np.asarray(image) == 2
    with Image.open(result["maps"]["albedo"]) as image:
        assert marked.any() and (np.asarray(image)[marked] == [16, 160, 9]).all()
    assert gs._projection(ctx, high, low, recipe | {"bakeOnly": [1]}, row, tmp_path / "copy", base)["cached"]
