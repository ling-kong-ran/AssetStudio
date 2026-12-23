"""The built-in mannequins: made by scripts/build_mannequins.py from MHR (Apache-2.0)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core_daemon import motion_edit as me

FOLDER = Path(__file__).resolve().parents[2] / "bridges" / "mannequins"


@pytest.mark.parametrize("name, height", [("female", 1.68), ("male", 1.78)])
def test_a_mannequin_is_a_complete_standing_figure(name, height):
    doc = me._load_glb(FOLDER / f"{name}_mannequin.glb")
    gltf = doc.gltf
    skin, primitive = gltf["skins"][0], gltf["meshes"][0]["primitives"][0]
    named = {gltf["nodes"][j]["name"] for j in skin["joints"]}
    assert set(me.SKELETON_STANDARD_MAPS["assetstudio_mannequin"].values()) <= named

    read = {k: me._read_accessor(doc, v) for k, v in primitive["attributes"].items()}
    points = read["POSITION"]
    assert points[:, 1].min() == pytest.approx(0, abs=1e-4) and points[:, 1].max() == pytest.approx(height, abs=1e-3)
    assert np.allclose(read["WEIGHTS_0"].sum(axis=1), 1, atol=1e-4)
    assert read["JOINTS_0"].max() < len(skin["joints"])

    # At rest the skin leaves every vertex where it is, and the figure faces +Z with its left side at +X.
    *_, world = me._build_hierarchy(gltf["nodes"])
    bind = me._read_accessor(doc, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    at = {}
    for joint, inverse in zip(skin["joints"], bind):
        assert np.allclose(world[joint] @ inverse, np.eye(4), atol=1e-4)
        at[gltf["nodes"][joint]["name"]] = world[joint][:3, 3]
    assert at["LeftHand"][0] > 0.3 > -0.3 > at["RightHand"][0]
    assert at["LeftToeBase"][2] > at["LeftFoot"][2]


def test_the_licence_ships_with_the_mannequins():
    assert "Apache License" in (FOLDER / "LICENSE-MHR.txt").read_text(encoding="utf-8")
    for name in ("female", "male"):
        assert "Apache-2.0" in me._load_glb(FOLDER / f"{name}_mannequin.glb").gltf["asset"]["copyright"]
