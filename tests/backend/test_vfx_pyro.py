"""Exercise the offline Pyro importer without Houdini or production assets."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts import build_vfx_volume as bake
from scripts import import_vfx_pyro as pyro


def test_fixed_cache_coordinates(monkeypatch, tmp_path):
    # Stand in for the HOM file reader, with an asymmetric grid and a named
    # scalar field of each supported type. Real hython is a separate check.
    class Volume:
        def __init__(self, name, sample):
            self.name, self.sample = name, sample

        def attribValue(self, key):
            assert key == "name"
            return self.name

        def channelCount(self):
            return 1

    class VDB(Volume):
        def dataType(self):
            return float

        def isSDF(self):
            return False

    class Geometry:
        def loadFromFile(self, path):
            self.frame = int(Path(path).stem)

        def prims(self):
            return [
                VDB("density", lambda p: self.frame),
                Volume("flame", lambda p: p[0] + 10 * p[1] + 100 * p[2]),
            ]

    fake = SimpleNamespace(
        Geometry=Geometry,
        Volume=Volume,
        VDB=VDB,
        vdbData=SimpleNamespace(Float=float),
        Error=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "hou", fake)
    monkeypatch.setattr(pyro, "SIDE", 4)
    monkeypatch.setitem(pyro.HEIGHT, "rise", 6)
    numbers = np.arange(101, 169, 2)
    for i in numbers:
        (tmp_path / f"{i:04d}.vdb").touch()
    out = tmp_path / "pyro.npz"
    pyro.main(
        [
            "extract",
            "rise",
            str(tmp_path / "{frame:04d}.vdb"),
            str(out),
            "--bounds",
            "-2",
            "0",
            "10",
            "2",
            "12",
            "22",
            "--heat-field",
            "flame",
            "--start",
            "101",
            "--step",
            "2",
            "--overlap",
            "2",
        ]
    )
    with np.load(out, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["frames"], numbers)
        np.testing.assert_array_equal(cache["density"][:, 0, 0, 0], numbers)
        heat = cache["temperature"]
        assert heat.shape == (34, 4, 6, 4)
        assert heat[0, 0, 0, 0] == -1.5 + 10 * 1 + 100 * 11.5
        assert heat[-1, 2, 4, 1] == -0.5 + 10 * 9 + 100 * 17.5
    for name, count in [("absent", 0), ("flame", 2)]:
        duplicate = SimpleNamespace(prims=lambda: Geometry().prims() * 2)
        with pytest.raises(ValueError, match=f"found {count}"):
            pyro.scalar_field(fake, duplicate, name)


@pytest.mark.parametrize("kind,height,overlap", [("blast", 64, 0), ("rise", 96, 4)])
def test_pack_full_atlas(tmp_path, kind, height, overlap):
    shape = (bake.FRAMES + overlap, bake.SIDE, height, bake.SIDE)
    heat, density = np.zeros((2, *shape), dtype="f")
    heat[:, 19, 31, 13] = np.arange(shape[0]) + 1
    density[:, 19:28, 24:40, 13:20] = 1
    # Exercise each boundary independently of the interior marker.
    for axis in (1, 2, 3):
        for field in (heat, density):
            np.swapaxes(field, 1, axis)[:, [0, -1]] = 50
    source = tmp_path / "cache.npz"
    np.savez(
        source,
        temperature=heat,
        density=density,
        bounds=[-2, 0, -2, 2, 6, 2],
        frames=np.arange(shape[0]),
    )
    del heat, density
    target = tmp_path / f"{kind}.png"
    pyro.main(
        [
            "pack",
            kind,
            str(source),
            str(target),
            "--overlap",
            str(overlap),
            "--heat-max",
            "40",
            "--density-max",
            "2",
        ]
    )
    with Image.open(target) as image:
        assert image.mode == "RGB"
        assert image.size == (4096, 32 * height)
        volume = np.asarray(image).reshape(32, height, 64, 64, 3)
    for axis in (1, 2, 3):
        assert not volume.take([0, -1], axis=axis).any()
    # Frame 0 after overlap follows frame 31. At the midpoint the two
    # sequences have equal weight. The remaining samples are unchanged.
    expected = np.arange(1, 33, dtype="f")
    if overlap:
        expected[:4] = [33, 29, 19, 9]
    np.testing.assert_array_equal(
        volume[:, 31, 19, 13, 0], (expected / 40 * 255 + 0.5).astype("u1")
    )
    a, b = np.zeros((2, 64, height, 64), dtype="f")
    a[19, 31, 13] = 32 / 40
    b[19:28, 24:40, 13:20] = 0.5
    np.testing.assert_array_equal(volume[-1], bake.encode(a, b))


@pytest.mark.parametrize(
    "bounds",
    [
        [0, 0, 0, 0, 1, 1],
        [1, 0, 0, 0, 1, 1],
        [0, 0, 0, np.inf, 1, 1],
        [0, 0, 1],
    ],
)
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError, match="xmin"):
        pyro.sample_axes(bounds, (4, 5, 6))


def test_invalid_inputs_cannot_replace_assets(tmp_path, capsys):
    target = tmp_path / "new.png"
    source = tmp_path / "bad.npz"
    np.savez(source, temperature=np.ones((1, 1)), bounds=[0, 0, 0, 1, 1, 1])
    command = ["pack", "blast", str(source), str(target)]
    for options, message in [
        ([], "frame, Z, Y, X"),
        (["--overlap", "4"], "Only rise"),
        (["--heat-max", "nan"], "finite and positive"),
        (["--density-max", "0"], "finite and positive"),
    ]:
        with pytest.raises(SystemExit):
            pyro.main(command + options)
        assert message in capsys.readouterr().err
        assert not target.exists()
    target.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        pyro.main(command)
    assert "Choose a new" in capsys.readouterr().err
    assert target.read_bytes() == b"keep"
    with pytest.raises(ValueError, match="Non-finite"):
        pyro.read_field({"temperature": np.array([np.nan])}, "temperature", (1,))


def test_missing_cache_file_fails_before_sampling(tmp_path, capsys):
    pattern = str(tmp_path / "smoke.{frame:04d}.bgeo.sc")
    Path(pattern.format(frame=1)).touch()
    target = tmp_path / "new.npz"
    with pytest.raises(SystemExit):
        pyro.main(
            [
                "extract",
                "blast",
                pattern,
                str(target),
                "--bounds",
                "-1",
                "0",
                "-1",
                "1",
                "2",
                "1",
            ]
        )
    assert "smoke.0002.bgeo.sc" in capsys.readouterr().err
    assert not target.exists()


def test_nonuniform_frames(tmp_path, capsys):
    source = tmp_path / "dropped.npz"
    frames = np.arange(32)
    frames[7:] += 1
    np.savez(source, bounds=[0, 0, 0, 1, 1, 1], frames=frames)
    with pytest.raises(SystemExit):
        pyro.main(["pack", "blast", str(source), str(tmp_path / "out.png")])
    assert "constant step" in capsys.readouterr().err
