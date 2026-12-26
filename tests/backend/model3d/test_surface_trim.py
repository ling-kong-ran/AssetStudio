"""Regression checks for the source recipe boundary."""

import pytest

from _workflow_model3d_helpers import FakeStore, answered, run_context
from core_daemon.workflow.model3d import module_build


@pytest.mark.parametrize("key", ["support", "ornament", "transparent", "x"])
def test_module_shape_forwards_authored_geometry_without_repositioning(monkeypatch, tmp_path, key):
    from copy import deepcopy
    from core_daemon import solid_surfaces

    palette = solid_surfaces.validate_palette({key: ["47582a", 0.5, 0.4]})
    recipes = {"member": {
        "size": [1, 1, 1],
        "palette": deepcopy(palette),
        "solids": [
            ["box", key, 0, 0, 0, 100, 100, 100],
            ["box", key, 0, 0, 48, 60, 4, 1, {"detail": 2}],
        ],
    }}
    expected = deepcopy(recipes)
    monkeypatch.setattr(module_build, "_active", lambda state: list(recipes))
    monkeypatch.setattr(module_build, "_sources", lambda *a: {})
    monkeypatch.setattr(module_build, "_sources_for_cli", lambda *a: {})
    monkeypatch.setattr(module_build, "_instructions", lambda *a: "test")
    monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: answered(recipes))
    monkeypatch.setattr(module_build, "_compile_stage", lambda state, stage, rec: {stage: rec})
    state = {"design": {"palette": palette}}
    with run_context(FakeStore(tmp_path)):
        assert module_build.module_shape(state) == {"shape": expected, "round": 1}
