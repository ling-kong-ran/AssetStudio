"""Real compiler pixels, isolated stand-ins for the two external renderers."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from core_daemon import ai, material_center as center, material_nodes, material_tiles as tiles, solid_surfaces
from core_daemon.store import Problem, Store
from core_daemon.workflow.model3d import material_line as line, module_plan


SOURCE = {"designation": {"tone": "  深  灰 ", "substance": "测试合金", "finish": "E\u0301tire\u0301"}}
PARAMS = ["67839a", .35, .6, {}, 0, 1, .1]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    ctx = ai.Outside(Store(tmp_path))
    batches = []

    def swatch(ctx, folder, params, maps, side, density):
        Image.new("RGB", (side * 2, side)).save(folder / "swatch.png")

    def snapshot(store, root, jobs):
        batches.append(len(jobs))
        for job in jobs:
            assert job["bake"] == []
            assert all(Path(name).is_file() for name in job["images"].values())
            (Path(job["out"]) / "source.blend").write_bytes(b"test-source")

    monkeypatch.setattr(tiles, "_swatch", swatch)
    monkeypatch.setattr(material_nodes, "snapshot_tiles", snapshot)
    monkeypatch.setattr(module_plan, "MASTER_TILE_SIZE", 64)
    monkeypatch.setattr(module_plan, "MASTER_DENSITY", 128)
    return ctx, batches


def new_sample(ctx):
    return tiles.prepare(ctx, {"temporary": PARAMS}, {"temporary": SOURCE}, 64, 128)["temporary"]


def test_versions_outlive_marks_and_reuse_all_exact_pixels(lab, monkeypatch):
    ctx, batches = lab
    sources = {"temporary": SOURCE, "shared": SOURCE}
    versions = tiles.prepare(ctx, {mark: PARAMS for mark in sources}, sources, 64, 128)
    assert batches == [1] and versions["shared"] == versions["temporary"]
    key = versions["shared"]["version"]
    assert not line.catalogue(ctx)
    assert center.samples(ctx.store)["items"][0]["id"] == key
    with pytest.raises(Problem):
        tiles.accepted(ctx.store, key)
    row = center.accept(ctx.store, key)
    assert not center.samples(ctx.store)["items"]
    assert row["name"] == "测试合金 · Étiré · 深 灰"
    assert "temporary" not in str(row) and "shared" not in str(row)
    monkeypatch.setattr(solid_surfaces, "finish_maps", lambda *_: pytest.fail("regenerated"))
    new = {"materialSources": {"other": {"version": key}}}
    design = line.resolve(ctx.store, new, line.catalogue(ctx))
    assert not line.children({"modulePlan": design})
    stored = tiles.prepare(ctx, design["palette"], design["materialSources"], 64, 128)
    assert stored == design["materialVersions"] and batches == [1]
    maps = tiles.read_maps(ctx.store, stored, design["palette"], 64, 128)
    for channel, data in zip(tiles.CHANNELS, maps["other"], strict=True):
        assert sha256(data).hexdigest() == row["files"][channel]
    changed = deepcopy(design["palette"])
    changed["other"][1] += .1
    assert tiles.read_maps(ctx.store, stored, changed, 64, 128) == {}
    assert tiles.read_maps(ctx.store, stored, design["palette"], 128, 128) == {}
    assert tiles.read_maps(ctx.store, stored, design["palette"], 64, 256) == {}


@pytest.mark.parametrize("channel", ["blend", "swatch", *tiles.CHANNELS])
def test_damage_never_causes_generation_or_acceptance(lab, channel):
    ctx, _ = lab
    version = new_sample(ctx)
    key = version["version"]
    center.accept(ctx.store, key)
    center.source_file(ctx.store, key, channel).write_bytes(b"changed")
    with pytest.raises(Problem):
        tiles.accepted(ctx.store, key)
    with pytest.raises(Problem):
        tiles.read_maps(ctx.store, {"x": version}, {"x": PARAMS}, 64, 128)


def test_mixed_work_only_waits_for_explicit_marks_and_merges_after_checks(lab, monkeypatch):
    ctx, batches = lab
    monkeypatch.setattr(line.gates, "context", lambda: ctx)
    key = new_sample(ctx)["version"]
    center.accept(ctx.store, key)
    source = {"next": {"designation": {**SOURCE["designation"], "tone": "蓝"}}, "known": {"version": key}}
    raw = {"palette": {"next": ["445566", .6, .1, {}]}, "materialSources": source}
    design = line.resolve(ctx.store, raw, line.catalogue(ctx))
    state = {"modulePlan": design, "components": {"a": {"material": "known next"}}}
    job, = line.children(state).values()
    assert set(job["input"]["sources"]) == set(job["input"]["palette"]) == {"next"}
    components = {"first": {"material": "known"}, "second": {"material": "known next"}}
    assert not line.needs_samples(job, components, ["first"])
    assert line.needs_samples(job, components, ["second"])
    assert line.needs_samples(job, components, ["first", "second"])
    report = {"key": job["key"], "status": "completed", "output": {"versions": design["materialVersions"]}}
    with pytest.raises(Problem):
        line.received(design, job, report)
    sample = tiles.prepare(ctx, **job["input"], side=64, density=128)
    report["output"] = {"versions": sample}
    ready = line.received(design, job, report)
    assert batches == [1, 1] and set(ready["materialVersions"]) == {"known", "next"}
    assert ready["materialVersions"]["known"]["accepted"] is True
    assert ready["materialVersions"]["next"]["accepted"] is False
    assert not line.children({"modulePlan": ready})
    assert set(design["materialVersions"]) == {"known"}
    with pytest.raises(Problem):
        line.received(design, job, {**report, "status": "failed"})


def test_source_selection_is_never_inferred_from_a_name_or_a_coincidence(lab):
    ctx, _ = lab
    key = new_sample(ctx)["version"]
    raw = {"materialSources": {"test": {"version": key}}}
    with pytest.raises(ValueError):
        line.resolve(ctx.store, raw, line.catalogue(ctx))
    center.accept(ctx.store, key)
    options = line.catalogue(ctx)
    for spec in [{"name": options[0]["name"]}, {"version": "missing"}, {"version": key, **SOURCE},
                 {"designation": {**SOURCE["designation"], "tone": " · "}}, {"designation": {}}]:
        with pytest.raises(ValueError):
            line.resolve(ctx.store, {"materialSources": {"test": spec}}, options)
    with pytest.raises(ValueError):
        line.resolve(ctx.store, {**raw, "palette": {"test": PARAMS}}, options)
    with pytest.raises(ValueError):
        line.resolve(ctx.store, {"palette": {"test": PARAMS}, "materialSources": {"other": SOURCE}}, options)
