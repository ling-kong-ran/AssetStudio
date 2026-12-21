"""Lit flipbook format and the reference runtime shader on tiny synthetic gas."""

import numpy as np
import pytest

from core_daemon import vfx_flipbook as fb

SHAPE = (12, 16, 12)


def blob(center, radius=2.5, value=1.5):
    z, y, x = np.indices(SHAPE, dtype="f4")
    r2 = (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2
    return value * np.exp(-r2 / radius**2)


def moving(step, count, velocity=(0, 0, 0)):
    v = np.broadcast_to(np.array(velocity, "f4")[:, None, None, None], (3, *SHAPE))
    frames = []
    for i in range(count):
        soot = blob((6, 8, 3 + step * i))
        frames.append(fb.render(soot, 0.6 * soot, v))
    return frames


@pytest.fixture(scope="module")
def book():
    frames = moving(1.5, 5, (0, 0, 1.5))
    return frames, fb.pack(frames, fps=24, loop=True, bounds=[[0, 0, 0], [12, 16, 12]])


def test_layout_and_sidecar(book):
    frames, (a, b, m, meta) = book
    assert (meta["columns"], meta["rows"]) == fb.layout(5) == (4, 2)
    assert meta["cell"] == [24, 32] and meta["frames"] == 5 and meta["fps"] == 24
    assert meta["loop"] and meta["version"] == fb.VERSION
    assert meta["channels"]["a"] == ["right", "top", "back", "opacity"]
    assert meta["channels"]["b"] == ["left", "bottom", "front", "emissive"]
    assert meta["mvScale"] > 0 and meta["emissiveScale"] > 0
    for atlas in (a, b, m):
        assert atlas.dtype == np.uint8 and atlas.shape == (64, 96, 4)
    # Frame 1 is the second cell of the top row; unused cells stay empty.
    alpha = fb._byte(frames[1]["alpha"])
    np.testing.assert_array_equal(a[:32, 24:48, 3], alpha)
    assert not a[32:, 24:, 3].any()
    assert b[:32, 24:48, 3].max() > 128
    assert (m[:32, :, 3] == 255).all()
    # Empty texels carry the nearest visible lighting instead of black.
    assert a[:32, :24, :3][a[:32, :24, 3] == 0].min() > 0


def test_slab_lit_from_right():
    soot = np.zeros(SHAPE, "f4")
    soot[3:9, 4:12, 3:9] = 2.0
    out = fb.render(soot)
    right, left = out["light"][0], out["light"][3]
    rows = slice(10, 22)
    # Image columns 6..17 cover x = 3..9.
    assert (right[rows, 13:18] > left[rows, 13:18] + 0.05).all()
    assert (left[rows, 6:11] > right[rows, 6:11] + 0.05).all()
    assert right[rows, 13:18].mean() > right[rows, 6:11].mean() + 0.2
    # Top and bottom split the same way; front and back are symmetric here.
    assert out["light"][1][9:13, 8:16].mean() > out["light"][4][9:13, 8:16].mean()


def test_motion_of_translating_blob():
    frames = moving(0, 1, (0.4, -0.5, 1.5))
    _, _, m, meta = fb.pack(frames)
    visible = frames[0]["alpha"] > 0.05
    mv = (m[..., :2].astype("f4") / 255 - 0.5) * 2 * meta["mvScale"]
    tolerance = 1.5 * meta["mvScale"] / 255
    np.testing.assert_allclose(mv[visible][:, 0], 1.5 / 12, atol=tolerance)
    np.testing.assert_allclose(mv[visible][:, 1], -0.5 / 16, atol=tolerance)


def test_motion_beats_cross_fade():
    truth = moving(1.0, 3)
    a, b, m, meta = fb.pack(moving(2.0, 2, (0, 0, 2.0)), fps=1)
    expected = fb.pack(truth[1:2])
    target = fb.shade(*expected, 0, (0, 0, 1))
    err = [
        np.abs(fb.shade(a, b, m, meta, 0.5, (0, 0, 1), motion=k) - target).mean()
        for k in (True, False)
    ]
    assert err[0] < 0.5 * err[1]


def test_shade_at_frame_start_is_exact(book):
    _, (a, b, m, meta) = book
    toward = np.array([0.6, -0.6, 0.5])
    got = fb.shade(a, b, m, meta, 2 / 24, toward, ambient=(0.2, 0.2, 0.2))
    ta = a[:32, 48:72].astype("f8") / 255
    tb = b[:32, 48:72].astype("f8") / 255
    d = toward / np.linalg.norm(toward)
    light = ta[..., 0] * d[0] ** 2 + tb[..., 1] * d[1] ** 2 + tb[..., 2] * d[2] ** 2
    light = light + 0.2 * (ta[..., :3].sum(-1) + tb[..., :3].sum(-1)) / 6
    rgb = ta[..., 3:] * light[..., None] + fb.blackbody(tb[..., 3])
    np.testing.assert_allclose(got[..., :3], rgb, atol=1e-5)
    np.testing.assert_allclose(got[..., 3], ta[..., 3], atol=1e-6)


def test_loop_wraps_to_first_frame(book):
    _, (a, b, m, meta) = book
    first = fb.shade(a, b, m, meta, 0, (1, 0, 0))
    np.testing.assert_allclose(fb.shade(a, b, m, meta, 5 / 24, (1, 0, 0)), first, atol=1e-6)
    np.testing.assert_allclose(fb.shade(a, b, m, meta, 10 / 24, (1, 0, 0)), first, atol=1e-6)
    # Halfway from the last frame back to the first, without motion.
    half = fb.shade(a, b, m, meta, 4.5 / 24, (1, 0, 0), motion=False)
    ta = (a[32:, :24].astype("f8") + a[:32, :24]) / 510
    tb = (b[32:, :24].astype("f8") + b[:32, :24]) / 510
    expected = ta[..., 3:] * ta[..., :1] + fb.blackbody(tb[..., 3])
    np.testing.assert_allclose(half[..., :3], expected, atol=1e-5)
    # A one-shot holds its last frame.
    once = {**meta, "loop": False}
    last = fb.shade(a, b, m, once, 4 / 24, (1, 0, 0))
    np.testing.assert_allclose(fb.shade(a, b, m, once, 9 / 24, (1, 0, 0)), last)


def test_motion_confirmed_by_next_frame():
    # A fixed source with gas streaming through it keeps its pattern still.
    still = fb.verify(moving(0, 3, (0, 0, 1.5)), loop=False)
    gliding = fb.verify(moving(1.5, 3, (0, 0, 1.5)), loop=False)
    visible = moving(0, 1)[0]["alpha"] > 0.05
    assert np.abs(still[0][0][visible]).max() < 0.2 * 1.5 / 12
    np.testing.assert_allclose(gliding[0][0][visible], 1.5 / 12, rtol=0.1)
