"""Gas recordings: what a stored one must look like, and that the set of them comes from the manifest."""

import copy
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vfx_designs import synthetic
from core_daemon import vfx_volume, vfx_volume_bake
from core_daemon.vfx import native, schema
from core_daemon.vfx.compile import compile_design

ROOT = Path(__file__).resolve().parents[2]


def test_wall_contact_flags_gas_the_box_cuts_off():
    frames, x, y, z = 4, 48, 32, 48
    walls = {}
    for name, inside in dict(blob=np.s_[:, 4:16, 18:30, 18:30], slab=np.s_[:, 4:16], column=np.s_[:, :, 18:30, 18:30]).items():
        pictures = np.zeros((frames, y, z, x, 3), "u1")
        pictures[inside] = 200
        walls[name] = vfx_volume_bake.wall_contact(pictures)
    assert walls["blob"]["pass"] and walls["blob"]["side"] == walls["blob"]["top"] == 0
    assert not walls["slab"]["pass"] and walls["slab"]["side"] > vfx_volume_bake.WALL_LIMIT["side"] and walls["slab"]["top"] == 0
    assert not walls["column"]["pass"] and walls["column"]["top"] > vfx_volume_bake.WALL_LIMIT["top"] and walls["column"]["side"] == 0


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


def test_product_manifest_volumes_decode():
    # Only the two basic volumes ship in the repo; every other one is a cloud preset (test_vfx_volume_delivery.py).
    entries = vfx_volume.manifest()
    assert set(entries) == {"rise", "blast"} == set(vfx_volume.BASIC)
    assert {p.stem for p in vfx_volume.ROOT.glob("*.png")} == {"rise", "blast"}
    assert entries["rise"]["size"] == [64, 96, 64] and entries["blast"]["size"] == [64, 64, 64]
    assert entries["rise"]["frames"] == entries["blast"]["frames"] == 32
    assert not entries["rise"]["burst"] and entries["blast"]["burst"]
    for name in entries:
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
        lambda v: v["rise"].pop("smoke"),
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


def recorded(name):
    """A design whose recorded gas is `name`."""
    item = synthetic("projectile_impact")
    fields = [x["field"] for x in item["graph"]["layers"] if x["kind"] == "volume" and x["field"]["type"] == "recorded"]
    assert fields
    for field in fields:
        field["name"] = name
    return item


def test_a_design_plays_any_recording_of_the_library_and_the_package_carries_it(monkeypatch, tmp_path):
    folder = tmp_path / "vol"
    folder.mkdir()
    entry = {"puff": dict(file="puff.png", size=[24, 32, 24], frames=12, fps=15, burst=True, fire=True, smoke=[1, 1, 1])}
    pictures = np.zeros((12, 32, 24, 24, 3), "u1")
    pictures[:, 8:20, 8:16, 8:16] = 180
    Image.fromarray(pictures.reshape(12 * 32, 24 * 24, 3)).save(folder / "puff.png")
    for name in ("rise", "blast"):
        (folder / f"{name}.png").write_bytes((vfx_volume.ROOT / f"{name}.png").read_bytes())
    (folder / "manifest.json").write_text(json.dumps(dict(version=1, volumes={**vfx_volume.manifest(), **entry})))
    with pytest.raises(schema.SpecError, match="puff"):
        compile_design(recorded("puff")["graph"])
    monkeypatch.setattr(vfx_volume, "ROOT", folder)
    vfx_volume.bundled.cache_clear()
    try:
        item = recorded("puff")
        assert compile_design(item["graph"]).header["gases"] == ["puff"]
        with zipfile.ZipFile(io.BytesIO(native.package(item, "godot"))) as pack:
            data = pack.read(next(n for n in pack.namelist() if n.endswith("effect.tres"))).decode()
        assert '"puff": {"png"' in data and '"blast": {"png"' not in data
    finally:
        monkeypatch.undo()
        vfx_volume.bundled.cache_clear()
