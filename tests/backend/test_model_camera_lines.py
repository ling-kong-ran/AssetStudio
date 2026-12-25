import numpy as np
from PIL import Image

from core_daemon.workflow.model3d import blockout, camera_lines, module_plan


def _synth(one_axis=False):
    rng = np.random.default_rng(925)
    right, up, eye = blockout._basis(34.0, 40.0)
    p = rng.uniform(0.06, 0.94, (320, 2))
    axis = np.zeros(320, dtype=int) if one_axis else rng.integers(0, 3, len(p))
    dx = right[axis] + (p[:, 0] - 0.5) * eye[axis] * 0.38
    dy = -up[axis] + (p[:, 1] - 0.5) * eye[axis] * 0.38
    a = np.arctan2(dy, dx) + rng.normal(0, 0.005, len(p))
    a[:50] = rng.uniform(0, np.pi, 50)
    return p, np.column_stack([-np.sin(a), np.cos(a)]), rng.uniform(0.7, 1.1, len(p))


def test_independent_line_camera_handles_clutter():
    estimate = camera_lines._fit(_synth(), 1)
    assert abs(estimate["azimuthMod90"] - 34) < 1
    assert abs(estimate["elevationDeg"] - 40) < 1
    assert abs(estimate["inverseFocalWidths"] - 0.38) < 0.04
    assert estimate["heldOut"] > 0.7
    assert "4 to 6" in module_plan.lead_request(6, 20, estimate)
    assert "4 to 8" in module_plan.lead_request(48, 20)
    assert "4 to 4" in module_plan.lead_request(2, 20)
    assert "4 to 5" in module_plan.lead_request(48, 5) and "at most 5 members" in module_plan.lead_request(48, 5)
    assert "1 to 1" in module_plan.lead_request(48, 1)


def test_sparse_or_parallel_edges_cannot_set_camera():
    assert camera_lines.camera_prior(Image.new("RGB", (320, 300))) is None
    assert camera_lines.camera_prior(Image.new("RGB", (16, 16))) is None
    assert not camera_lines._fit(_synth(True), 1)
