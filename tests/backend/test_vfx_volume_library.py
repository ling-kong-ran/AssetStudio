"""Solver field dumps become product volumes; the set of volumes comes from the manifest."""

import copy
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vfx_designs import form
from core_daemon import vfx_design, vfx_native, vfx_volume, vfx_volume_bake

ROOT = Path(__file__).resolve().parents[2]


def dump(folder, shape=(24, 32, 24), frames=8, loop=True, fire=True):
    """A synthetic field dump: a hot, sooty blob circling once per sequence."""
    folder.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = shape
    z, y, x = np.indices(shape, dtype="f4")
    for f in range(frames):
        a = 2 * np.pi * f / frames if loop else 0.0
        cx, cz = nx / 2 + 3 * np.cos(a), nz / 2 + 3 * np.sin(a)
        cy = ny * (0.4 if loop else 0.2 + 0.5 * f / frames)
        r2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
        blob = np.exp(-r2 / 30).astype("<f4")
        (blob * 0.8).tofile(folder / f"density_{f:04d}.f32")
        (blob * 1.2).tofile(folder / f"temperature_{f:04d}.f32")
        (blob * (1.0 if fire else 0.0)).tofile(folder / f"flame_{f:04d}.f32")
    names = {k: dict(file=k + "_%04d.f32", components=1) for k in ("density", "temperature", "flame")}
    meta = dict(
        format="assetstudio.gas-fields",
        version=1,
        preset="test",
        shape=list(shape),
        simulationGrid=[nx, ny, nz],
        fps=30,
        frames=frames,
        loop=loop,
        fields=names,
        emissionWeights={"flame": 1.0, "temperature": 0.25} if fire else {"flame": 0.0, "temperature": 0.0},
    )
    (folder / "fields.json").write_text(json.dumps(meta))
    return folder


def volume(atlas, entry):
    x, y, z = entry["size"]
    return atlas.reshape(entry["frames"], y, z, x, 3)


def occupied_p90(channel):
    values = channel[channel > 1].astype(float)
    return float(np.percentile(values, 90))


@pytest.mark.parametrize("loop", [True, False])
def test_bake_shape_and_channel_ranges(tmp_path, loop):
    atlas, entry, report = vfx_volume_bake.bake(dump(tmp_path / "d", loop=loop), crop=False)
    assert atlas.dtype == np.uint8
    assert entry == dict(size=[24, 32, 24], frames=8, fps=30.0, burst=not loop, fire=True, smoke=[1.0, 1.0, 1.0])
    assert atlas.shape == (8 * 32, 24 * 24, 3)
    grid = volume(atlas, entry)
    reference = vfx_volume_bake.REFERENCE[not loop]
    # The 90th percentile of the occupied voxels lands on the reference asset's.
    assert occupied_p90(grid[..., 0]) == pytest.approx(reference["heat"][1], abs=3)
    assert occupied_p90(grid[..., 1]) == pytest.approx(reference["soot"][1], abs=3)
    assert report["heat"]["p90"] == pytest.approx(reference["heat"][1], abs=1)
    # Transmission is only baked where there is soot (the build script's soft gate).
    assert grid[..., 2][grid[..., 1] == 0].max() <= 2


def test_bake_keeps_the_loop_seam(tmp_path):
    atlas, entry, _ = vfx_volume_bake.bake(dump(tmp_path / "d"), crop=False)
    grid = volume(atlas, entry).astype(float)
    steps = [np.abs(grid[(i + 1) % 8] - grid[i]).mean() for i in range(8)]
    # The seam (last back to first) is an ordinary step.
    assert steps[-1] <= 1.2 * max(steps[:-1])
    assert steps[-1] >= 0.8 * min(steps[:-1])
    # Fewer frames resample cyclically: every other frame of the loop.
    frames = [np.full(2, i, "f4") for i in range(8)]
    assert [f[0] for f in vfx_volume_bake.retime(frames, 4, True)] == [0, 2, 4, 6]
    assert [f[0] for f in vfx_volume_bake.retime(frames, 3, False)] == [0, 3.5, 7]
    half, entry2, _ = vfx_volume_bake.bake(tmp_path / "d", crop=False, frames=4)
    assert entry2["frames"] == 4 and entry2["fps"] == 15.0
    assert np.abs(volume(half, entry2).astype(float) - grid[::2]).mean() < 1


def test_bake_fades_the_box_faces(tmp_path):
    folder = dump(tmp_path / "d")
    # Gas everywhere: the fade alone must clear the side faces, the top and the floor.
    for f in range(8):
        np.full((24, 32, 24), 0.5, "<f4").tofile(folder / f"density_{f:04d}.f32")
        np.full((24, 32, 24), 0.5, "<f4").tofile(folder / f"flame_{f:04d}.f32")
    atlas, entry, _ = vfx_volume_bake.bake(folder, crop=False)
    gas = volume(atlas, entry)[..., :2]
    assert gas[:, :, 0].max() == gas[:, :, -1].max() == 0
    assert gas[:, :, :, 0].max() == gas[:, :, :, -1].max() == 0
    assert gas[:, -1].max() == gas[:, 0].max() == 0
    assert gas[:, 16, 12, 12].min() > 0


def test_bake_crop_resample_and_smoke_only(tmp_path):
    folder = dump(tmp_path / "d", shape=(40, 32, 40), fire=False)
    atlas, entry, report = vfx_volume_bake.bake(folder, grid=(16, 20, 16))
    assert entry["size"] == [16, 20, 16] and entry["fire"] is False
    grid = volume(atlas, entry)
    assert grid[..., 0].max() == 0 and grid[..., 1].max() > 0
    # Cropped to the gas: square in X and Z, floor kept, empty top removed.
    assert report["crop"][0] < 40 and report["crop"][0] == report["crop"][2]
    assert report["crop"][1] < 32
    with pytest.raises(ValueError):
        vfx_volume_bake.bake(tmp_path / "d", grid=(16, 20, 12))


def test_bake_keep_aspect_pads_instead_of_stretching(tmp_path):
    # A flat, wide layer of gas (like a dust burst) baked into a taller grid.
    folder = dump(tmp_path / "d", shape=(40, 32, 40), fire=False)
    z, y, x = np.indices((40, 32, 40), dtype="f4")
    flat = ((y < 6) & (np.hypot(x - 20, z - 20) < 14)).astype("<f4")
    for f in range(8):
        flat.tofile(folder / f"density_{f:04d}.f32")
    stretched, entry, _ = vfx_volume_bake.bake(folder, grid=(16, 12, 16))
    kept, entry2, report = vfx_volume_bake.bake(folder, grid=(16, 12, 16), keep_aspect=True)
    assert entry2["size"] == [16, 12, 16]
    # The crop box has the grid's proportions (height / width = 0.75), padded with empty air on top.
    assert report["crop"][1] / report["crop"][0] == pytest.approx(0.75, abs=0.03)

    def height(atlas, e):
        soot = volume(atlas, e)[..., 1]
        return np.flatnonzero(soot.max(axis=(0, 2, 3)) > 10).max() + 1

    assert height(kept, entry2) < 0.5 * height(stretched, entry)


def test_bake_hot_threshold_keeps_only_hot_gas_glowing(tmp_path):
    folder = dump(tmp_path / "d", loop=False)
    _, _, plain = vfx_volume_bake.bake(folder, crop=False, glow=(0, 1))
    _, _, hot = vfx_volume_bake.bake(folder, crop=False, glow=(0, 1), hot=0.6)
    # The blob peaks at 1.2: half of its temperature range no longer glows.
    assert hot["heat"]["occupied"] < 0.6 * plain["heat"]["occupied"]
    assert hot["soot"] == plain["soot"]


def test_bake_settings_come_from_the_solver_preset(tmp_path):
    folder = dump(tmp_path / "d", loop=False)
    assert vfx_volume_bake.preset_settings(folder) == {}  # preset "test" is not a solver preset
    meta = json.loads((folder / "fields.json").read_text())
    presets = json.loads(vfx_volume_bake.PRESETS.read_text())
    for name, preset in presets.items():
        (folder / "fields.json").write_text(json.dumps({**meta, "preset": name}))
        options = vfx_volume_bake.preset_settings(folder)
        volume = preset.get("volume", {})
        assert set(options) == {vfx_volume_bake.SETTING_KEYS[k] for k in volume}
        # Within the engines' budget: 64 x 96 x 64 and 32 frames at most.
        if "grid" in options:
            x, y, z = options["grid"]
            assert x == z <= 64 and y <= 96 and options["frames"] <= 32
    # The options are bake() arguments.
    (folder / "fields.json").write_text(json.dumps({**meta, "preset": "explosion_small"}))
    atlas, entry, _ = vfx_volume_bake.bake(folder, **vfx_volume_bake.preset_settings(folder))
    assert entry["size"] == presets["explosion_small"]["volume"]["grid"]


def test_wall_contact_flags_gas_the_box_cuts_off(tmp_path):
    # A blob well inside the box passes; the same gas filling the box sideways fails.
    _, _, inside = vfx_volume_bake.bake(dump(tmp_path / "a", shape=(48, 64, 48)), crop=False)
    assert inside["walls"]["pass"] and inside["walls"]["side"] < 0.01
    folder = dump(tmp_path / "b", shape=(24, 32, 24))
    for f in range(8):
        slab = np.zeros((24, 32, 24), "<f4")
        slab[:, 4:20] = 1.0  # wall to wall in X and Z
        slab.tofile(folder / f"density_{f:04d}.f32")
    _, _, full = vfx_volume_bake.bake(folder, crop=False)
    assert not full["walls"]["pass"] and full["walls"]["side"] > vfx_volume_bake.WALL_LIMIT["side"]
    # Gas that rises through the top fade.
    folder = dump(tmp_path / "t", shape=(24, 16, 24))
    for f in range(8):
        column = np.zeros((24, 16, 24), "<f4")
        column[8:16, :, 8:16] = 1.0
        column.tofile(folder / f"density_{f:04d}.f32")
    _, _, tall = vfx_volume_bake.bake(folder, crop=False)
    assert tall["walls"]["top"] > vfx_volume_bake.WALL_LIMIT["top"] and not tall["walls"]["pass"]
    # The report's measure is the one a shipped PNG gives.
    atlas, entry, report = vfx_volume_bake.bake(dump(tmp_path / "c"), crop=False)
    x, y, z = entry["size"]
    assert vfx_volume_bake.wall_contact(atlas.reshape(entry["frames"], y, z, x, 3)) == report["walls"]


def test_crop_mass_ignores_faint_far_wisps_and_domain_walls_are_reported(tmp_path):
    folder = dump(tmp_path / "d", shape=(48, 32, 48), fire=False)
    for f in range(8):
        grid = np.fromfile(folder / f"density_{f:04d}.f32", "<f4").reshape(48, 32, 48)
        grid[:, 2, :] += 0.03  # a faint haze reaching every wall of the solver domain
        grid.tofile(folder / f"density_{f:04d}.f32")
    _, _, by_level = vfx_volume_bake.bake(folder)
    _, _, by_mass = vfx_volume_bake.bake(folder, crop_mass=0.9)
    assert by_level["crop"][0] == 48 and by_mass["crop"][0] < 40
    assert by_level["domainWalls"]["side"] > 0


def test_smoke_colour_goes_from_preset_to_manifest_to_tracks(monkeypatch, tmp_path):
    folder = dump(tmp_path / "d", loop=False)
    entry, _ = vfx_volume_bake.write(folder, tmp_path / "vol" / "dust.png", smoke=(1.3, 1.0, 0.6))
    assert entry["dust"]["smoke"] == [1.3, 1.0, 0.6]
    with pytest.raises(ValueError):
        vfx_volume_bake.bake(folder, smoke=(1, 1, 9))
    # The preset's volume block carries it like the other bake settings.
    presets = json.loads(vfx_volume_bake.PRESETS.read_text())
    meta = json.loads((folder / "fields.json").read_text())
    smoky = [n for n, p in presets.items() if "smoke" in p.get("volume", {})]
    assert smoky, "no preset sets a smoke colour"
    (folder / "fields.json").write_text(json.dumps({**meta, "preset": smoky[0]}))
    assert vfx_volume_bake.preset_settings(folder)["smoke"] == tuple(presets[smoky[0]]["volume"]["smoke"])
    # Without a value the bake writes neutral multipliers; every manifest entry needs one.
    assert vfx_volume_bake.write(folder, tmp_path / "vol" / "plain.png")[0]["plain"]["smoke"] == [1, 1, 1]
    entries = json.loads((vfx_volume.ROOT / "manifest.json").read_text("utf8"))
    bare = copy.deepcopy(entries)
    del bare["volumes"]["rise"]["smoke"]
    with pytest.raises(ValueError):
        vfx_volume.check_manifest(bare)
    # The manifest value reaches every track of the volume.
    graph = form("explosion", "shockwave")["graph"]
    assert all(t["smoke"] == entries["volumes"]["blast"]["smoke"] for t in vfx_volume.tracks(graph, [1, 1, 1]))
    entries["volumes"]["blast"]["smoke"] = [1.3, 1.0, 0.6]
    monkeypatch.setattr(vfx_volume, "manifest", lambda: vfx_volume.check_manifest(entries)["volumes"])
    tracks = vfx_volume.tracks(graph, [1, 1, 1])
    assert tracks and all(t["smoke"] == [1.3, 1.0, 0.6] for t in tracks)


def test_product_volumes_are_not_cut_by_their_box():
    folder = ROOT / "public" / "vfx" / "volume"
    for name, entry in vfx_volume.manifest().items():
        walls = vfx_volume_bake.wall_contact(vfx_volume_bake.read_volume(folder / entry["file"], entry))
        assert walls["pass"], f"{name}: {walls}"


def test_encode_matches_the_build_script_at_64_cells():
    spec = importlib.util.spec_from_file_location("build_vfx_volume", ROOT / "scripts/build_vfx_volume.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rng = np.random.default_rng(3)
    heat, soot = rng.random((2, 64, 20, 64), dtype="f4") * 1.2
    assert np.array_equal(vfx_volume_bake.encode(heat, soot), script.encode(heat, soot))


def test_cli_writes_png_and_entry(tmp_path):
    folder = dump(tmp_path / "d")
    entry, _ = vfx_volume_bake.write(folder, tmp_path / "lib" / "blob.png")
    assert entry["blob"]["file"] == "blob.png"
    data = dict(version=1, volumes={**vfx_volume.manifest(), **entry})
    assert vfx_volume.check_manifest(data)["volumes"]["blob"]["size"] == entry["blob"]["size"]
    with pytest.raises(ValueError):
        vfx_volume_bake.write(folder, tmp_path / "Bad-Name.png")


def test_product_manifest_volumes_decode():
    # Only the two basic volumes ship in the repo; every other one is a cloud preset (test_vfx_volume_delivery.py).
    entries = vfx_volume.manifest()
    assert set(entries) == {"rise", "blast"} == set(vfx_volume.BASIC)
    assert {p.stem for p in vfx_volume.ROOT.glob("*.png")} == {"rise", "blast"}
    assert entries["rise"]["size"] == [64, 96, 64] and entries["blast"]["size"] == [64, 64, 64]
    assert entries["rise"]["frames"] == entries["blast"]["frames"] == 32
    assert not entries["rise"]["burst"] and entries["blast"]["burst"]
    for name, entry in entries.items():
        assert len(vfx_volume.gas_frames(name)) == entry["frames"]
        assert vfx_volume.gas_png(name) == (vfx_volume.ROOT / f"{name}.png").read_bytes()


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update({"Bad": v["rise"]}),
        lambda v: v["rise"].update(size=[64, 96]),
        lambda v: v["rise"].update(size=[64, 96.0, 64]),
        lambda v: v["rise"].update(frames=1),
        lambda v: v["rise"].update(file="../rise.png"),
        lambda v: v["rise"].update(burst="no"),
        lambda v: v["rise"].update(fps=0),
        lambda v: v.pop("blast"),
        lambda v: v["blast"].update(burst=False),
        lambda v: v["blast"].update(smoke=[1, 1]),
        lambda v: v["blast"].update(smoke=[1, 1, 3.5]),
        lambda v: v["blast"].update(smoke=[0, 1, 1]),
        lambda v: v["blast"].update(smoke="tan"),
    ],
)
def test_manifest_validation_rejects(change):
    data = json.loads((vfx_volume.ROOT / "manifest.json").read_text("utf8"))
    vfx_volume.check_manifest(copy.deepcopy(data))
    change(data["volumes"])
    with pytest.raises(ValueError):
        vfx_volume.check_manifest(data)


@pytest.fixture(scope="module")
def design():
    return form("explosion", "shockwave")["graph"]["design"]


def test_layer_option_names_a_volume(design):
    graph = vfx_design.assemble(
        design,
        [
            dict(shape="flame", motion="billow", volume="blast"),
            dict(shape="mist", motion="updraft", volume="rise"),
            dict(shape="flame", motion="burn"),
        ],
    )
    assert [l.get("volume") for l in graph["layers"]] == ["blast", "rise", None]
    assert [vfx_volume.kind(l) for l in graph["layers"][:2]] == ["blast", "rise"]
    assert [vfx_volume.volume_layer(l) for l in graph["layers"]] == [True, True, False]
    for bad, message in (
        (dict(shape="flame", motion="billow", volume="rise"), "单次"),
        (dict(shape="glow", motion="pulse", volume="rise"), "三维体积"),
        (dict(shape="flame", motion="burn", layout="scatter", volume="rise"), "三维体积"),
        (dict(shape="mist", motion="updraft", volume=3), "未知体积"),
    ):
        with pytest.raises(ValueError, match=message):
            vfx_design.assemble(design, [bad])


def test_named_volume_drives_tracks_and_package(monkeypatch, tmp_path):
    item = form("explosion", "shockwave")
    plain = vfx_volume.tracks(item["graph"], [1, 0.5, 0.2])
    assert {t["gas"] for t in plain} == {"blast"}
    assert all(t["grid"] == [64, 64, 64] and t["gasFrames"] == 32 for t in plain)

    # A library entry with other dimensions and frame count.
    folder = tmp_path / "vol"
    folder.mkdir()
    entries = {**vfx_volume.manifest()}
    entry, _ = vfx_volume_bake.write(dump(tmp_path / "d", loop=False, frames=12), folder / "puff.png")
    for name in ("rise", "blast"):
        (folder / f"{name}.png").write_bytes((vfx_volume.ROOT / f"{name}.png").read_bytes())
    (folder / "manifest.json").write_text(json.dumps(dict(version=1, volumes={**entries, **entry})))
    monkeypatch.setattr(vfx_volume, "ROOT", folder)
    vfx_volume.bundled.cache_clear()
    vfx_volume._strips.cache_clear()
    try:
        graph = copy.deepcopy(item["graph"])
        for layer in graph["layers"]:
            if vfx_volume.volume_layer(layer):
                layer["volume"] = "puff"
        vfx_design.validate(graph)
        named = vfx_volume.tracks(graph, [1, 0.5, 0.2])
        assert {t["gas"] for t in named} == {"puff"}
        assert all(t["grid"] == [24, 32, 24] and t["gasFrames"] == 12 for t in named)
        # Burst frame index runs over 0..count-1 instead of 0..31.
        for a, b in zip(plain, named):
            span = 6 + 7 * a["boxes"]
            first = a["samples"][:: a["groups"] * span]
            second = b["samples"][:: b["groups"] * span]
            assert second == pytest.approx([v * 11 / 31 for v in first], abs=1e-4)
        strips = vfx_volume.gas_frames("puff")
        assert len(strips) == 12
        package = vfx_native.package({**item, "graph": graph}, "unreal")
        with zipfile.ZipFile(io.BytesIO(package)) as pack:
            names = pack.namelist()
            assert len([n for n in names if "/Volume/puff_" in n]) == 12
            payload = json.loads(pack.read(next(n for n in names if n.endswith("/volume.json"))))
            assert payload["layers"][0]["grid"] == [24, 32, 24]
        godot = vfx_native.package({**item, "graph": graph}, "godot")
        with zipfile.ZipFile(io.BytesIO(godot)) as pack:
            assert any(n.endswith("/volume_puff.png") for n in pack.namelist())
            readme = pack.read("README.txt").decode()
            assert "采样 12 帧气体数据" in readme
    finally:
        monkeypatch.undo()
        vfx_volume.bundled.cache_clear()
        vfx_volume._strips.cache_clear()


def test_volume_bake_rejects_missing_emission_weights_and_unknown_motion(tmp_path):
    folder = dump(tmp_path / "no_weights")
    meta = json.loads((folder / "fields.json").read_text())
    meta.pop("emissionWeights")
    meta["emission"] = "flipbook heat = 1 * flame + 0.25 * temperature"
    (folder / "fields.json").write_text(json.dumps(meta))
    # Prose-only emission without structured emissionWeights or explicit glow raises ValueError.
    with pytest.raises(ValueError, match="emissionWeights"):
        vfx_volume_bake.read_dump(folder)
    # Explicit glow argument still works.
    assert vfx_volume_bake.read_dump(folder, glow=(1.0, 0.25))[0] is not None

    # Unknown volume motion raises ValueError instead of falling back to updraft.
    with pytest.raises(ValueError, match="unknown_motion"):
        vfx_volume._profile({"motion": "unknown_motion", "shape": "flame"}, 4)
