"""Levels of detail: ratios, silhouettes at screen size, UVs and materials kept, and no new holes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core_daemon.engine_lods import build_engine_lods
from core_daemon.stage_quality import _silhouette_union, check_lods

from stage_quality_helpers import box_part, failed_checks, make_checker_png, write_glb_parts


def _pillar(path: Path, base: dict, top: dict) -> Path:
    """A textured prop of two parts with a material each."""
    materials = [
        {"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": metallic}}
        for name, metallic in (("Stone", 0.0), ("Brass", 0.8))
    ]
    return write_glb_parts(path, [base, top], materials=materials, images_png=[make_checker_png(256, tiles=8)])


def _base(subdiv: int, **changes) -> dict:
    return box_part("Base", (0.8, 0.5, 0.8), (0.0, 0.25, 0.0), subdiv=subdiv, **{"material": 0, **changes})


def _top(size: tuple, centre_y: float, subdiv: int, **changes) -> dict:
    return box_part("Top", size, (0.0, centre_y, 0.0), subdiv=subdiv, **{"material": 1, **changes})


def test_lod_check_accepts_the_engine_chain_and_reports_planted_defects(tmp_path: Path) -> None:
    full = (0.46, 0.7, 0.46)
    source = _pillar(tmp_path / "source.glb", _base(5), _top(full, 0.85, 5))
    engine = build_engine_lods(source, tmp_path / "lods", budget=600)
    lod0, lod1, lod2 = [tmp_path / "lods" / level["file"] for level in engine["lods"]]

    # The upper column is reduced to a stub, so its material survives but the outline does not.
    chopped1 = _pillar(tmp_path / "chopped1.glb", _base(4), _top((0.12, 0.12, 0.12), 0.55, 3))
    chopped2 = _pillar(tmp_path / "chopped2.glb", _base(3), _top((0.10, 0.10, 0.10), 0.54, 2))
    # Six faces, all UVs and one material slot are lost.
    holed = _base(4, uvs=None)
    holed["faces"] = holed["faces"][6:]
    damaged = _pillar(tmp_path / "damaged.glb", holed, _top(full, 0.85, 3, uvs=None, material=0))

    for name, chain, defects in (
        ("engine chain", [lod0, lod1, lod2], set()),
        ("levels never reduced", [lod0, lod0, lod0], {"ratio_accuracy"}),
        ("outline chopped", [lod0, chopped1, chopped2], {"silhouette_at_screen_size"}),
        ("holes, UVs and material lost", [lod0, damaged, lod2], {"no_new_holes", "materials_and_uvs_kept"}),
    ):
        failed = failed_checks(check_lods(chain, [1.0, 0.5, 0.25]))
        assert defects <= failed and bool(defects) == bool(failed), (name, failed)


def test_silhouette_union_matches_per_triangle_raster():
    import cv2

    rng = np.random.default_rng(1984)
    for size, radius in [(256, 1), (191, 7), (165, 36)]:
        origins = rng.integers(-2, size + 2, (19057, 1, 2), dtype=np.int32)
        faces = origins + rng.integers(0, radius + 1, (len(origins), 3, 2), dtype=np.int32)
        # Sparse islands, a clear middle, clipped edges and duplicates.
        faces[abs(origins[:, 0, 0] - size // 2) < size // 4] -= size
        faces[100:200] = faces[:100]
        expected = np.zeros((size, size), np.uint8)
        for tri in faces:
            cv2.fillConvexPoly(expected, tri, 1)
        np.testing.assert_array_equal(_silhouette_union(faces, size), expected > 0)
