"""Post-pack validation of float32 UV coordinates before texturing."""
import shutil

import numpy as np
import pytest

from _workflow_model3d_helpers import FakeStore, run_context
from core_daemon.delivery_audit import _geometry, _mapping
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.store import file_digest
from core_daemon.workflow.model3d import packed_uv, surface
from stage_quality_helpers import write_glb_parts


def triangle(*, tiny=True, offset=(0, 0)):
    return {"name": "island", "positions": np.array([[0, 0, 0], [1, 0, 0], [1, 2.e-8 if tiny else .5, 0]]),
            "normals": np.array([[0, 0, 1]] * 3),
            "faces": np.array([[0, 1, 2]]), "uvs": np.array([[.25, .5], [.75, .5], [.75, .5]]) + offset}


def test_only_a_new_isolated_island_moves_and_only_by_a_rounding_unit(tmp_path):
    same = triangle(offset=(0, -.25))
    same["uvs"][2, 1] -= .1
    path = write_glb_parts(tmp_path / "atlas.glb", [triangle(), same])
    before = _load_glb(path)
    assert packed_uv.check(path, 1024, generated=True) == {"faces": 2, "restored": 1}
    after = _load_glb(path)
    for i in range(2):
        p = before.gltf["meshes"][i]["primitives"][0]
        q = after.gltf["meshes"][i]["primitives"][0]
        for key in ("POSITION", "NORMAL"):
            assert np.array_equal(_read_accessor(before, p["attributes"][key]), _read_accessor(after, q["attributes"][key]))
        xyz, faces = _geometry(before, p, np.eye(4))
        xyz2, faces2 = _geometry(after, q, np.eye(4))
        assert np.array_equal(xyz, xyz2) and np.array_equal(faces, faces2)
        old = _mapping(before, p, len(xyz), faces, {}, {})
        new = _mapping(after, q, len(xyz), faces, {}, {})
        assert old.invalid.any() == (i == 0) and not new.invalid.any()
        difference = np.abs(old[0] - new[0])
        assert np.count_nonzero(difference) == (1 if i == 0 else 0)
        assert difference.max() <= np.finfo(np.float32).eps
    digest = file_digest(path)
    assert not packed_uv.check(path, 1024, generated=True)["restored"]
    assert file_digest(path) == digest


@pytest.mark.parametrize("problem", ["joined", "overlap", "original", "metric", "cancelled"])
def test_cannot_move_a_shared_corner_or_assume_a_safe_projection(tmp_path, problem, monkeypatch):
    objects = [triangle(tiny=problem != "metric")]
    if problem == "joined":
        objects[0]["faces"] = np.array([[0, 1, 2], [1, 0, 2]])
    if problem == "overlap":
        objects.append(triangle())
    if problem == "cancelled":
        monkeypatch.setattr(packed_uv.procs, "check_stop", lambda: (_ for _ in ()).throw(InterruptedError()))
    path = write_glb_parts(tmp_path / "atlas.glb", objects)
    digest = file_digest(path)
    with pytest.raises(InterruptedError if problem == "cancelled" else ValueError):
        packed_uv.check(path, 2048, generated=problem != "original")
    assert file_digest(path) == digest


def test_usable_uv_or_a_technical_failure_before_the_material_session(tmp_path, monkeypatch):
    source = write_glb_parts(tmp_path / "source.glb", [triangle(tiny=False)])
    state = {"shape": {"glbPath": str(source)}, "checks": {"next": "uv"},
             "contract": {"budget": {"textureBudgetPx": 1024}}}

    def generate(ctx, name, args, **kwargs):
        assert name == "blender_unwrap.py"
        if not corrected:
            shutil.copyfile(source, args[1])
        else:
            write_glb_parts(args[1], [triangle()])
        args[2].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(surface, "_run_blender", generate)
    with run_context(FakeStore(tmp_path)):
        corrected = False
        failed = surface.uv(state)
        assert surface.route_uv({**state, **failed}) == "partcheck"
        assert failed["unwrapped"]["code"] == "UV_INVALID"
        assert "triangle 0" in failed["unwrapped"]["error"]
        corrected = True
        result = surface.uv(state)
        assert result["unwrapped"]["report"]["packedUV"]["restored"] == 1
        assert surface.route_uv({**state, **result}) is None
