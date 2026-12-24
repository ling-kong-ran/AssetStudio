"""Export round trip: what a re-imported file may lose compared with its source."""
from __future__ import annotations

import pytest

from core_daemon.stage_quality import check_export_roundtrip

from stage_quality_helpers import failed_checks

SOURCE = {
    "triangles": 24, "lodCount": 1, "longest": 1.1, "size": [0.8, 0.5, 1.1],
    "names": ["BaseBlock", "TowerArm"],
    "materialSlots": ["BaseMetal", "TowerPaint"], "materialCount": 2, "textureRefCount": 5,
}
REIMPORTED = {**SOURCE, "nodeScales": [[1.0, 1.0, 1.0]], "ngons": 0}
NO_AO = {
    "explainedUnsupportedTextureRefs": 1,
    "explainedUnsupportedMaps": [{"format": "fbx", "material": "BaseMetal", "channel": "occlusion", "slotCount": 1}],
    "notices": ["FBX has no separate AO map"],
}


@pytest.mark.parametrize(
    "changes, defects",
    [
        pytest.param({}, set(), id="unchanged"),
        pytest.param(
            {"longest": 110.0, "size": [80.0, 50.0, 110.0], "nodeScales": [[100.0, 100.0, 100.0]]},
            {"scale_preserved", "axes_preserved"}, id="centimetre_scale",
        ),
        pytest.param({"size": [0.8, 1.1, 0.5]}, {"axes_preserved"}, id="axes_swapped"),
        pytest.param(
            {"triangles": 18, "names": ["Cube"], "materialSlots": ["BaseMetal"], "materialCount": 1, "textureRefCount": 0},
            {"names_preserved", "material_slots_preserved", "texture_refs_preserved", "counts_preserved"},
            id="parts_materials_and_triangles_lost",
        ),
        pytest.param({"textureRefCount": 4, **NO_AO}, set(), id="unsupported_map_dropped_with_notice"),
        pytest.param({"textureRefCount": 4, **NO_AO, "notices": []}, {"texture_refs_preserved"}, id="dropped_without_notice"),
        pytest.param({"textureRefCount": 3, **NO_AO}, {"texture_refs_preserved"}, id="supported_map_dropped_too"),
    ],
)
def test_roundtrip_check_reports_what_was_lost(changes: dict, defects: set[str]) -> None:
    report = check_export_roundtrip(SOURCE, {**REIMPORTED, **changes}, fmt="fbx", engine="generic")
    failed = failed_checks(report)
    assert defects <= failed and bool(defects) == bool(failed)
    if changes.get("notices"):
        assert report["metrics"]["explainedUnsupportedTextureRefs"] == 1
