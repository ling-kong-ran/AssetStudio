import numpy as np
import pytest

from core_daemon.component_contacts import _separation


def test_oblique_gap_with_overlapping_axis_aligned_bounds():
    # Two parallel skewed plates have overlapping AABBs on all three axes.
    plate = np.array([[x, x + d, z] for x in (0.0, 1.0) for d in (0.0, 0.1) for z in (0.0, 1.0)])
    other = plate + [0, 0.5, 0]
    assert _separation(plate, other) == pytest.approx(0.4 / np.sqrt(2), abs=1e-5)
    assert _separation(other, plate) == pytest.approx(0.4 / np.sqrt(2), abs=1e-5)
    assert _separation(plate, plate) == 0
    assert _separation(plate, plate + [0, 0.1, 0]) == 0
    assert _separation(plate, plate + [0, 0.04, 0]) == 0
