"""The numbers of a solid are the designer's: designs far beyond the counts and angles that were allowed once are built, closed and written."""
import numpy as np
import pytest

from core_daemon import solid_model
from core_daemon.solid_model import construct
from core_daemon.solid_surfaces import export_glb, validate_palette

from stage_quality_helpers import topology_faults

PALETTE = validate_palette({"a": ["8090a0", 0.5, 0.0]})
AROUND = np.linspace(0, 2 * np.pi, 240, endpoint=False)
GEAR = [[float(r * np.cos(a)), float(r * np.sin(a))] for a, r in zip(AROUND, np.tile([50, 50, 38, 38], 60))]
STAIRS = [[float(x), float(y)] for i in range(20) for x, y in ((-50 + 5 * i, -45 + 4.5 * i), (-45 + 5 * i, -45 + 4.5 * i))] + [[50, -50], [-50, -50]]


@pytest.mark.parametrize("shape, options, copies", [
    pytest.param("prism", {"outline": GEAR}, 1, id="outline_of_240_points"),
    pytest.param("prism", {"outline": STAIRS}, 1, id="concave_outline"),
    pytest.param("loft", {"n": 24, "rings": [[-50 + 100 * i / 39, 70 + 20 * (i % 2), 70, 0, 0, 20 * i] for i in range(40)]}, 1, id="40_rings_turned_twice"),
    pytest.param("box", {"array": [130, 3, 0, 0]}, 130, id="130_in_a_row"),
    pytest.param("box", {"radial": ["y", 90]}, 90, id="90_around"),
    pytest.param("cylinder", {"n": 200}, 1, id="200_sides"),
    pytest.param("box", {"inset": [[95 - 5 * i, 95 - 5 * i, 2] for i in range(12)]}, 1, id="12_steps"),
])
def test_a_design_beyond_the_old_counts_is_closed_and_written(shape, options, copies):
    shells = construct([[shape, "a", 30, 0, 0, 2, 20, 20, options]], [400, 400, 400], high_poly=True, construction_version=solid_model.CONSTRUCTION_VERSION)
    assert shells
    for shell in shells:
        assert not topology_faults(shell.points, shell.faces)
    assert len(shells) == copies
    assert export_glb(shells, PALETTE)[:4] == b"glTF"


def test_a_path_can_have_any_number_of_points():
    turn = np.linspace(0, 6 * np.pi, 150)
    path = [[float(40 * np.cos(a)), float(5 * a), float(40 * np.sin(a))] for a in turn]
    (coil,) = construct([["sweep", "a", path, 3, 3, {"n": 8}]], [100, 100, 100], high_poly=True)
    assert not topology_faults(coil.points, coil.faces) and np.ptp(coil.points[:, 1]) > 0.8


def test_what_would_not_fit_in_memory_is_refused_before_it_is_made(monkeypatch):
    monkeypatch.setattr(solid_model, "const", lambda name: 5_000)
    with pytest.raises(ValueError, match="safety limit is 5000"):
        construct([["box", "a", 0, 0, 0, 1, 1, 1, {"array": [10_000, 1, 0, 0]}]], [1, 1, 1])
