"""Stage 3 & 4 Per-Part Authoring Validation & Concept Check tests (`test_material_authoring_check.py`).

Verifies the AUTHORED, NOT PICKED rules and post-review fixes:
  1. Selection by stack/material/preset name is rejected outright.
  2. Missing required layer parameters (including `direction` on every directional layer) raise
     an error naming the missing parameter (no silent defaults).
  3. Any unauthored part stops texturing with MissingAuthoredMaterialsError naming the missing part(s).
  4. Deliberately wrong stacks are rejected with exact diagnostic reasons:
       - wood stack on an ice crop -> rejected (dominant colour CIE deltaE)
       - vertical planks on a horizontal plank crop -> rejected (structure direction mismatch)
       - horizontal planks on a vertical-plank crop with low global anisotropy -> rejected (90 deg error never passes)
       - one stack reused on two visibly different parts -> rejected outright (duplicate stack)
  5. Painted light/shadow brightness span on a shaded armour crop does NOT send back a clean fitting armour stack.
  6. Masking a concept crop to the part's own region (RGBA mask) excludes dark surroundings (e.g. armour behind ice)
     before measuring colour and structure.
  7. A fitting authored stack passes cleanly; an explicit per-part `intended_difference` passes single-part checks
     while duplicate stacks on visibly different parts remain rejected outright.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.backend.material_fixtures import build_synthetic_bakes  # noqa: E402
import studio_materials  # noqa: E402
from core_daemon import material_process  # noqa: E402
from tests.backend.material_fixtures import build_fixture_part  # noqa: E402


def _render_unlit_patch(bakes: dict, part_plan: dict) -> np.ndarray:
    """Evaluate a part's authored stack on a synthetic flat panel and return sRGB uint8."""
    maps = studio_materials.generate_maps(bakes, part_plan)
    return np.clip(np.rint(maps["base_color_srgb"] * 255.0), 0, 255).astype(np.uint8)


def _make_horizontal_plank_crop(size: int = 128) -> np.ndarray:
    """Synthetic horizontal wood plank concept crop (orientation ~0 deg)."""
    b = build_synthetic_bakes(size=size, shape="cube")
    part = build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])
    # Ensure planks run horizontally (along_horizontal -> seams run horizontally at 0 deg)
    part["layers"][0]["direction"] = "along_horizontal"
    part["layers"][1]["direction"] = "along_horizontal"
    return _render_unlit_patch(b, {"TestPart": part})


def _make_ice_crop(size: int = 128) -> np.ndarray:
    """Synthetic blue-white glacier ice concept crop."""
    b = build_synthetic_bakes(size=size, shape="cube")
    part = build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])
    return _render_unlit_patch(b, {"TestPart": part})


def test_rejects_selection_by_name_missing_param_and_missing_part():
    # 1. Selection by stack name is rejected
    with pytest.raises(ValueError, match="selection by name"):
        material_process.validate_authored_materials({"Body": {"stack": "wood_plank"}})
    with pytest.raises(ValueError, match="selection by name"):
        material_process.validate_authored_materials({"Body": {"material": "metal_bare"}})

    # 2. Missing required parameter names the exact parameter (no silent default!)
    incomplete_layer = {
        "Body": {
            "layers": [
                {
                    "type": "planks",
                    "mask": {"source": "all"},
                    "opacity": 1.0,
                    "blend": "normal",
                    "color": "#9b6b43",
                    "secondary_color": "#6e4628",
                    "variation": 0.2,
                    # missing plank_width!
                    "plank_length": 0.65,
                    "grain_scale": 10.0,
                    "seam_width": 0.04,
                    "direction": "along_horizontal",
                    "roughness": 0.65,
                    "roughness_variation": 0.08,
                    "metallic": 0.0,
                    "height_strength": 0.35,
                }
            ]
        }
    }
    with pytest.raises(ValueError, match="plank_width"):
        material_process.validate_authored_materials(incomplete_layer)

    # Missing explicit direction on a directional layer MUST raise ValueError naming 'direction'
    no_dir = copy.deepcopy(incomplete_layer)
    no_dir["Body"]["layers"][0]["plank_width"] = 0.18
    del no_dir["Body"]["layers"][0]["direction"]
    with pytest.raises(ValueError, match="direction"):
        material_process.validate_authored_materials(no_dir)

    # Missing mask is also an explicit error
    no_mask = {
        "Body": {
            "layers": [
                {
                    "type": "base",
                    "opacity": 1.0,
                    "blend": "normal",
                    "color": "#888888",
                    "roughness": 0.5,
                    "metallic": 0.0,
                    "height_strength": 0.0,
                }
            ]
        }
    }
    with pytest.raises(ValueError, match="mask"):
        material_process.validate_authored_materials(no_mask)

    # 3. Missing part stops texturing naming the exact missing part(s)
    bakes = build_synthetic_bakes(size=48, shape="ice_and_metal")
    only_metal = {"MetalPlate": build_fixture_part("metal_armour_panel")}
    with pytest.raises(studio_materials.MissingAuthoredMaterialsError, match="IceShard"):
        studio_materials.generate_maps(bakes, only_metal)


def test_wood_stack_on_ice_crop_is_rejected_and_fitting_ice_passes():
    ice_crop = _make_ice_crop(128)
    b = build_synthetic_bakes(size=128, shape="cube")

    # Wrong: brown wood stack rendered against blue glacier ice crop
    wood_part = build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])
    wood_render = _render_unlit_patch(b, {"TestPart": wood_part})
    chk_wrong = material_process.check_part_against_crop("IceShard", wood_render, ice_crop)
    assert chk_wrong["passed"] is False
    assert chk_wrong["rawPassed"] is False
    assert chk_wrong["metrics"]["deltaE"] > 25.0
    assert any("colour mismatch" in r.lower() for r in chk_wrong["reasons"]), chk_wrong

    # Right: fitting glacier ice stack passes
    ice_part = build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])
    ice_render = _render_unlit_patch(b, {"TestPart": ice_part})
    chk_right = material_process.check_part_against_crop("IceShard", ice_render, ice_crop)
    assert chk_right["passed"] is True, chk_right
    assert chk_right["rawPassed"] is True
    assert chk_right["metrics"]["deltaE"] < 12.0


def test_vertical_planks_on_horizontal_plank_crop_is_rejected_and_horizontal_passes():
    horiz_crop = _make_horizontal_plank_crop(128)
    b = build_synthetic_bakes(size=128, shape="cube")

    # Wrong: vertical planks (along_up -> planks run along Z / vertical in image!)
    vert_part = build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])
    vert_part["layers"][0]["direction"] = "along_up"
    vert_part["layers"][1]["direction"] = "along_up"
    vert_render = _render_unlit_patch(b, {"TestPart": vert_part})

    chk_vert = material_process.check_part_against_crop(
        "StallWall", vert_render, horiz_crop, authored_stack=vert_part
    )
    assert chk_vert["passed"] is False, f"Vertical planks on horizontal crop should be rejected: {chk_vert}"
    assert any("direction mismatch" in r.lower() for r in chk_vert["reasons"]), chk_vert
    assert chk_vert["metrics"]["orientationDiffDeg"] is not None
    assert chk_vert["metrics"]["orientationDiffDeg"] > 45.0

    # Right: horizontal planks (along_horizontal) match orientation & period cleanly
    horiz_part = build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])
    horiz_part["layers"][0]["direction"] = "along_horizontal"
    horiz_part["layers"][1]["direction"] = "along_horizontal"
    horiz_render = _render_unlit_patch(b, {"TestPart": horiz_part})
    chk_horiz = material_process.check_part_against_crop(
        "StallWall", horiz_render, horiz_crop, authored_stack=horiz_part
    )
    assert chk_horiz["passed"] is True, chk_horiz
    assert chk_horiz["metrics"]["orientationDiffDeg"] is not None
    assert chk_horiz["metrics"]["orientationDiffDeg"] < 15.0


def test_duplicate_stack_across_visibly_different_parts_is_rejected_outright():
    horiz_wood_crop = _make_horizontal_plank_crop(128)
    ice_crop = _make_ice_crop(128)
    b = build_synthetic_bakes(size=128, shape="cube")

    shared_stack = build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])
    # Even if an agent tries to excuse it with `intended_difference`, identical stacks on visibly
    # different concept parts MUST be rejected outright!
    plan = {
        "WoodWall": copy.deepcopy(shared_stack),
        "IceBase": {**copy.deepcopy(shared_stack), "intended_difference": "testing override"},
    }
    wood_render = _render_unlit_patch(b, {"TestPart": shared_stack})

    gate = material_process.evaluate_authoring_check_gate(
        plan,
        {"WoodWall": wood_render, "IceBase": wood_render},
        {"WoodWall": horiz_wood_crop, "IceBase": ice_crop},
    )
    assert gate["passed"] is False
    assert len(gate["duplicateErrors"]) == 1
    assert set(gate["duplicateErrors"][0]["parts"]) == {"WoodWall", "IceBase"}


def test_intended_difference_allows_single_part_and_records_for_user():
    ice_crop = _make_ice_crop(128)
    b = build_synthetic_bakes(size=128, shape="cube")
    alt_part = build_fixture_part("metal_armour_panel", color_overrides=["#5a7394", "#334358", "#c2d0de"])
    alt_part["intended_difference"] = "Director requested darker battle-scarred armour plate instead of bright frost"
    alt_render = _render_unlit_patch(b, {"TestPart": alt_part})

    gate = material_process.evaluate_authoring_check_gate(
        {"ArmourPanel": alt_part},
        {"ArmourPanel": alt_render},
        {"ArmourPanel": ice_crop},
    )
    assert gate["passed"] is True
    assert gate["parts"]["ArmourPanel"]["rawPassed"] is False
    assert gate["acceptedDifferences"]["ArmourPanel"] == alt_part["intended_difference"]


def test_horizontal_planks_on_vertical_plank_crop_with_low_anisotropy_never_passes():
    """Horizontal planks must NEVER pass on a vertical-plank crop — even when global anisotropy is low
    and even when the part's principal axes are arbitrarily swapped on a near-square panel."""
    # Construct a vertical-plank concept crop with strong isotropic cross-grain / brushstroke mottle so
    # global tensor anisotropy is low (< 0.28), mirroring the real stall planks crop where vertical plank
    # gaps are clear but overall anisotropy was ~0.21.
    b = build_synthetic_bakes(size=128, shape="cube")
    vert_ref = build_fixture_part("wood_plank", color_overrides=["#c67025", "#7c4115", "#df8c3d"])
    vert_ref["seed"] = 51681  # Keep the original test image independent of part identifiers.
    vert_ref["layers"][0]["direction"] = "along_up"
    vert_ref["layers"][0]["plank_width"] = 0.24
    vert_ref["layers"][1]["direction"] = "along_up"
    crop_f = _render_unlit_patch(b, {"TestPart": vert_ref})[::-1].astype(np.float32)
    # Superpose smooth multi-angle wood-grain mottle + cross-band shading so global tensor anisotropy drops < 0.28
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    cross_mottle = 20.0 * np.sin(yy * 0.28 + 1.2 * np.sin(xx * 0.13)) + 14.0 * np.cos((xx - yy) * 0.22)
    crop = np.clip(crop_f + cross_mottle[:, :, None], 0, 255).astype(np.uint8)

    meas = studio_materials.measure_crop_appearance(crop)
    st = meas["structure"]
    assert st["anisotropy"] < 0.30, f"Expected low global anisotropy (<0.30) to test line detector: {st}"
    assert st["dominantDirectionDeg"] is not None
    assert abs(st["dominantDirectionDeg"] - 90.0) < 12.0, st
    assert st["confidence"] >= 0.15, st
    assert st["periodPx"] is not None

    # Simulate an arbitrary principal-axis swap on a near-square panel: explicit `direction` must ignore PCA!
    b_swapped = copy.deepcopy(b)
    b_swapped["part_axes"][0]["axes"] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    b_swapped["part_axes"][0]["frame_axes"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    # Wrong: horizontal planks (90 deg error) -> MUST be rejected
    horiz_part = build_fixture_part("wood_plank", color_overrides=["#c67025", "#7c4115", "#df8c3d"])
    horiz_part["seed"] = 88993  # Keep the original test image independent of part identifiers.
    horiz_part["layers"][0]["direction"] = "along_horizontal"
    horiz_part["layers"][0]["plank_width"] = 0.25
    horiz_part["layers"][1]["direction"] = "along_horizontal"
    horiz_render = _render_unlit_patch(b_swapped, {"TestPart": horiz_part})[::-1]

    chk_wrong = material_process.check_part_against_crop(
        "StallPlanks", horiz_render, crop, authored_stack=horiz_part
    )
    assert chk_wrong["passed"] is False, f"90 deg plank error must never pass: {chk_wrong}"
    assert any("direction mismatch" in r.lower() for r in chk_wrong["reasons"]), chk_wrong
    assert chk_wrong["metrics"]["orientationDiffDeg"] is not None
    assert chk_wrong["metrics"]["orientationDiffDeg"] > 70.0

    # Right: vertical planks (`along_up`) stay vertical even with swapped PCA and pass cleanly
    vert_part = build_fixture_part("wood_plank", color_overrides=["#c67025", "#7c4115", "#df8c3d"])
    vert_part["seed"] = 31424  # Keep the original test image independent of part identifiers.
    vert_part["layers"][0]["direction"] = "along_up"
    vert_part["layers"][0]["plank_width"] = 0.25
    vert_part["layers"][1]["direction"] = "along_up"
    vert_render = _render_unlit_patch(b_swapped, {"TestPart": vert_part})[::-1]

    chk_right = material_process.check_part_against_crop(
        "StallPlanks", vert_render, crop, authored_stack=vert_part
    )
    assert chk_right["passed"] is True, chk_right
    assert chk_right["metrics"]["orientationDiffDeg"] is not None
    assert chk_right["metrics"]["orientationDiffDeg"] < 15.0


def test_shaded_armour_crop_does_not_send_back_clean_armour_for_brightness():
    """Concept crop with strong painted specular highlight + dark shadow must NOT send back a clean
    lit-albedo armour material for brightness span."""
    sz = 128
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / float(sz)
    # Base blue-grey armour colour (#5d6b94) modulated by strong painted top highlight & bottom shadow (L* span > 55!)
    base_lin = studio_materials.srgb_to_linear(studio_materials.hex_to_srgb("#5d6b94"))
    # Smooth painted lighting ramp: bright specular near top, deep shadow near bottom, lit midtone across middle
    shade = np.where(yy < 0.22, 2.4 - yy * 4.5, np.where(yy > 0.62, np.clip(1.0 - (yy - 0.62) * 2.2, 0.10, 1.0), 1.0))
    crop_lin = np.clip(base_lin[None, None, :] * shade[:, :, None], 0.0, 1.0)
    crop_u8 = np.clip(np.rint(studio_materials.linear_to_srgb(crop_lin) * 255.0), 0, 255).astype(np.uint8)

    # Clean, evenly-lit armour material matching #5d6b94 without artificial junk contrast
    b = build_synthetic_bakes(size=sz, shape="cube")
    armour_part = build_fixture_part("metal_armour_panel", color_overrides=["#5d6b94", "#3d4a6e", "#a9b7d1"])
    armour_render = _render_unlit_patch(b, {"TestPart": armour_part})

    chk = material_process.check_part_against_crop(
        "FortressArmour", armour_render, crop_u8, authored_stack=armour_part
    )
    assert chk["passed"] is True, f"Clean armour must not be sent back for painted brightness range: {chk}"
    assert chk["rawPassed"] is True
    assert chk["metrics"]["deltaE"] < 12.0
    assert chk["reasons"] == []


def test_masked_crop_excludes_dark_armour_surroundings_for_ice(tmp_path: Path):
    """An ice crop surrounded by dark armour must be masked to the ice region before measuring
    colour and structure, and saved as a masked RGBA crop."""
    sz = 128
    # Surroundings: dark blue-grey armour covering 70% of the rectangular bounding box
    unmasked_crop = np.full((sz, sz, 3), (24, 34, 58), dtype=np.uint8)
    # Part region: bright glacier ice shard in the interior (~30% of pixels)
    ice_patch = _make_ice_crop(sz)
    ice_mask = np.zeros((sz, sz), dtype=bool)
    ice_mask[24:108, 36:92] = True
    unmasked_crop[ice_mask] = ice_patch[ice_mask]

    # Save masked RGBA crop through the product helper (what the agent sees and what sheets display)
    masked_path = tmp_path / "fortress_ice_masked.png"
    meas_masked = material_process.save_masked_concept_crop(unmasked_crop, ice_mask, masked_path)
    assert masked_path.is_file()
    assert 0.25 < meas_masked["maskCoverage"] < 0.45

    # Fitting glacier ice render
    b = build_synthetic_bakes(size=sz, shape="cube")
    ice_part = build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])
    ice_render = _render_unlit_patch(b, {"TestPart": ice_part})

    # Against the unmasked crop, the dark armour surroundings ruin the colour check
    chk_unmasked = material_process.check_part_against_crop("FortressIce", ice_render, unmasked_crop, authored_stack=ice_part)
    assert chk_unmasked["passed"] is False
    assert chk_unmasked["metrics"]["deltaE"] > 20.0

    # Against the masked RGBA crop, surroundings are excluded and the exact same ice render passes cleanly!
    chk_masked = material_process.check_part_against_crop("FortressIce", ice_render, masked_path, authored_stack=ice_part)
    assert chk_masked["passed"] is True, chk_masked
    assert chk_masked["metrics"]["deltaE"] < 12.0
    assert chk_masked["metrics"]["cropMaskCoverage"] < 0.50


def test_single_elongated_feature_checks_colour_and_long_axis_only_never_period(tmp_path: Path):
    """Rule 1: A thin part with one elongated feature (pipe, trim line, light strip — decided by coverage
    and shape, never material type) is rendered on an elongated bar and checked for colour + long-axis
    direction only, never period. An elongated multi-stripe hazard bar still gets pattern/period checks."""
    # 1. Non-emissive metallic pipe crop at 80 deg (proves coverage & shape decide, not material type!)
    b_pipe_crop = build_synthetic_bakes(size=128, shape="bar", bar_angle_deg=80.0, bar_aspect=6.5)
    pipe_mask = b_pipe_crop["covered"][::-1]
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    # Cylindrical specular ridge running along the pipe's 80 deg long axis
    rad = np.radians(80.0)
    across = -(xx - 64.0) * np.sin(rad) + (yy - 64.0) * np.cos(rad)
    ridge = np.clip(1.0 - (across / 10.0) ** 2, 0.0, 1.0)
    pipe_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    pipe_rgb[:, :, 0] = np.clip(95 + 75 * ridge, 0, 255).astype(np.uint8)
    pipe_rgb[:, :, 1] = np.clip(105 + 75 * ridge, 0, 255).astype(np.uint8)
    pipe_rgb[:, :, 2] = np.clip(120 + 75 * ridge, 0, 255).astype(np.uint8)
    pipe_crop_path = tmp_path / "pipe_crop.png"
    meas_pipe = material_process.save_masked_concept_crop(pipe_rgb, pipe_mask, pipe_crop_path)

    assert meas_pipe["shape"]["singleElongatedFeature"] is True, meas_pipe
    assert meas_pipe["structure"]["periodPx"] is None, meas_pipe
    assert abs(meas_pipe["shape"]["longAxisDeg"] - 80.0) < 4.0
    sw_pipe = material_process.choose_check_swatch_shape(meas_pipe)
    assert sw_pipe["shape"] == "bar"
    assert abs(sw_pipe["longAxisDeg"] - 80.0) < 4.0

    # Solid non-striped metallic pipe rendered on an elongated bar aligned to 80 deg -> PASSES (no period check!)
    pipe_stack = {
        "tags": ["metal"],
        "layers": [
            {
                "type": "base",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "normal",
                "color": meas_pipe["measuredHex"],
                "roughness": 0.34,
                "metallic": 0.85,
                "height_strength": 0.0,
            }
        ],
    }
    rend_ok = _render_unlit_patch(b_pipe_crop, {"StripPart": pipe_stack})[::-1]
    chk_ok = material_process.check_part_against_crop(
        "ConduitPipe", rend_ok, pipe_crop_path, rendered_mask=pipe_mask, authored_stack=pipe_stack
    )
    assert chk_ok["passed"] is True, chk_ok
    assert chk_ok["metrics"]["singleElongatedFeature"] is True
    assert chk_ok["metrics"]["periodRatio"] is None
    assert chk_ok["metrics"]["orientationDiffDeg"] is not None
    assert chk_ok["metrics"]["orientationDiffDeg"] < 6.0

    # Same pipe rendered on a bar rotated 90 deg wrong (170 deg vs 80 deg) -> REJECTED for long-axis direction!
    b_wrong = build_synthetic_bakes(size=128, shape="bar", bar_angle_deg=170.0, bar_aspect=6.5)
    rend_wrong = _render_unlit_patch(b_wrong, {"StripPart": pipe_stack})[::-1]
    chk_wrong = material_process.check_part_against_crop(
        "ConduitPipe", rend_wrong, pipe_crop_path, rendered_mask=b_wrong["covered"][::-1], authored_stack=pipe_stack
    )
    assert chk_wrong["passed"] is False, chk_wrong
    assert any("long-axis direction mismatch" in r.lower() for r in chk_wrong["reasons"]), chk_wrong
    assert chk_wrong["metrics"]["periodRatio"] is None
    assert chk_wrong["metrics"]["orientationDiffDeg"] > 75.0

    # 2. Elongated hazard curb with diagonal yellow/charcoal stripes is NOT a single feature (stays patterned!)
    b_haz = build_synthetic_bakes(size=128, shape="bar", bar_angle_deg=14.0, bar_aspect=5.8)
    haz_mask = b_haz["covered"][::-1]
    haz_stack = {
        "tags": ["hazard"],
        "layers": [
            {
                "type": "stripes",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "normal",
                "color": "#d8ac62",
                "secondary_color": "#454248",
                "variation": 0.04,
                "stripe_width": 0.22,
                "duty": 0.5,
                "direction": 128.0,
                "weave_freq": 0.0,
                "roughness": 0.45,
                "roughness_variation": 0.05,
                "metallic": 0.15,
                "height_strength": 0.08,
            }
        ],
    }
    haz_rgb = _render_unlit_patch(b_haz, {"StripPart": haz_stack})[::-1]
    haz_meas = studio_materials.measure_crop_appearance(haz_rgb, haz_mask)
    assert haz_meas["shape"]["isElongated"] is True
    assert haz_meas["shape"]["singleElongatedFeature"] is False, haz_meas
    assert material_process.choose_check_swatch_shape(haz_meas)["shape"] == "panel"


def test_direction_checked_only_where_crop_has_direction_and_budgets_loaded(tmp_path: Path):
    """Rule 2: Direction budgets live in `game_budgets.json` (conf >= 0.45 or aniso >= 0.25).
    A painted_surface on an isotropic/grid-like armour crop is NOT rejected for angle mismatch,
    while a completely flat featureless render is rejected for lacking structure, and a rotated
    painted_surface on a truly directional plank crop IS rejected."""
    budgets = material_process.load_material_check_budgets()
    assert budgets["directionConfidenceMin"] >= 0.45
    assert budgets["directionAnisotropyMin"] >= 0.25

    # Build an isotropic/grid-like armour crop with low uniaxial anisotropy (<0.25) and low confidence (<0.45)
    sz = 128
    b_cube = build_synthetic_bakes(size=sz, shape="cube")
    armour_crop_stack = build_fixture_part("metal_armour_panel", color_overrides=["#4a66a8", "#2d4072", "#9eb4db"])
    armour_crop = _render_unlit_patch(b_cube, {"TestPart": armour_crop_stack})
    # Add mild isotropic painted noise so crop has clear surface detail (grad > 0.014) without a single direction
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 9.0, size=(sz, sz, 1)).astype(np.float32)
    armour_crop = np.clip(armour_crop.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    m_crop = studio_materials.measure_crop_appearance(armour_crop)
    assert m_crop["structure"]["confidence"] < budgets["directionConfidenceMin"], m_crop
    assert m_crop["structure"]["anisotropy"] < budgets["directionAnisotropyMin"], m_crop

    # Render a grid-like painted_surface armour swatch (even if its seam grid peaks ~67 deg away from crop noise)
    from PIL import Image

    swatch_path = tmp_path / "armour_grid_swatch.png"
    sw = np.full((128, 128, 3), (74, 102, 168), dtype=np.uint8)
    # Draw crisp orthogonal grid seams + rivets (strong structure, low anisotropy)
    sw[31:34, :] = (36, 52, 92)
    sw[95:98, :] = (36, 52, 92)
    sw[:, 31:34] = (36, 52, 92)
    sw[:, 95:98] = (36, 52, 92)
    sw[38:42, 38:42] = (145, 168, 210)
    sw[86:90, 86:90] = (145, 168, 210)
    Image.fromarray(sw).save(swatch_path)

    painted_armour_stack = {
        "tags": ["metal", "armour"],
        "layers": [
            {
                "type": "painted_surface",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "normal",
                "image_path": str(swatch_path),
                "real_world_size_m": 1.0,
                "direction": "along_up",
                "height_strength": 0.35,
                "roughness_min": 0.35,
                "roughness_max": 0.60,
                "metallic": 0.55,
            }
        ],
    }
    chk_painted = material_process.check_part_against_crop(
        "FortressArmour", sw, armour_crop, authored_stack=painted_armour_stack
    )
    assert chk_painted["passed"] is True, f"painted_surface on isotropic armour must pass: {chk_painted}"
    assert chk_painted["metrics"]["orientationDiffDeg"] is None

    # Flat featureless solid base on the structured armour crop -> REJECTED for lacking surface structure!
    flat_armour = np.full((sz, sz, 3), (74, 102, 168), dtype=np.uint8)
    flat_stack = {
        "tags": ["metal"],
        "layers": [
            {
                "type": "base",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "normal",
                "color": "#4a66a8",
                "roughness": 0.40,
                "metallic": 0.55,
                "height_strength": 0.0,
            }
        ],
    }
    chk_flat = material_process.check_part_against_crop(
        "FortressArmour", flat_armour, armour_crop, authored_stack=flat_stack
    )
    assert chk_flat["passed"] is False, f"Flat plastic base on structured armour should fail: {chk_flat}"
    assert any("flat/featureless" in r.lower() or "surface structure" in r.lower() for r in chk_flat["reasons"]), chk_flat

    # On a genuinely directional plank crop (conf >= 0.45), a rotated painted_surface MUST still be rejected!
    horiz_crop = _make_horizontal_plank_crop(128)
    vert_plank_render = np.rot90(horiz_crop)
    chk_rot_painted = material_process.check_part_against_crop(
        "StallPlanks", vert_plank_render, horiz_crop, authored_stack=painted_armour_stack
    )
    assert chk_rot_painted["passed"] is False, chk_rot_painted
    assert any("direction mismatch" in r.lower() for r in chk_rot_painted["reasons"]), chk_rot_painted


def test_emissive_part_colour_measured_from_emission_and_unlit_base_not_clipped_white(tmp_path: Path):
    """Rule 3: An emissive part's colour is measured from its emission colour and unlit base,
    never from a lit render that clips to pure white (#ffffff). Wrong-colour emission is still rejected."""
    b_bar = build_synthetic_bakes(size=128, shape="bar", bar_angle_deg=80.0, bar_aspect=6.5)
    bar_mask = b_bar["covered"][::-1]

    # Concept crop: glowing cyan-blue strip (#bedcf5)
    crop_rgb = np.full((128, 128, 3), (190, 220, 245), dtype=np.uint8)
    crop_path = tmp_path / "glow_strip_crop.png"
    material_process.save_masked_concept_crop(crop_rgb, bar_mask, crop_path)

    # Simulated lit render where high-strength emission clipped every pixel on the bar to #ffffff!
    clipped_white_lit = np.full((128, 128, 3), 255, dtype=np.uint8)

    # 1. Matching blue emissive stack (strength=5.0) -> PASSES despite clipped-white lit render!
    blue_emissive_stack = {
        "tags": ["emissive", "energy"],
        "layers": [
            {
                "type": "base",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "normal",
                "color": "#88beef",
                "roughness": 0.14,
                "metallic": 0.0,
                "height_strength": 0.0,
            },
            {
                "type": "emission",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "screen",
                "color": "#bedcf5",
                "strength": 5.0,
                "pattern_mode": "solid",
                "grid_scale": 8.0,
                "scanlines": 0.0,
                "roughness": 0.12,
                "metallic": 0.0,
                "height_strength": 0.0,
            },
        ],
    }
    chk_stack = material_process.check_part_against_crop(
        "GlowingStrip",
        clipped_white_lit,
        crop_path,
        rendered_mask=bar_mask,
        authored_stack=blue_emissive_stack,
    )
    assert chk_stack["passed"] is True, chk_stack
    assert chk_stack["metrics"]["deltaE"] < 8.0
    assert chk_stack["metrics"]["renderedHex"] != "#ffffff"
    assert chk_stack["metrics"]["colorSource"].startswith("emission_and_unlit_base")

    # 2. Same check with explicit unlit_base_rgb + emission_rgb maps (as exported by blender_light_check.py)
    unlit_base_map = np.full((128, 128, 3), (136, 190, 239), dtype=np.uint8)
    emission_map = np.full((128, 128, 3), (190, 220, 245), dtype=np.uint8)
    chk_maps = material_process.check_part_against_crop(
        "GlowingStrip",
        clipped_white_lit,
        crop_path,
        rendered_mask=bar_mask,
        authored_stack=blue_emissive_stack,
        unlit_base_rgb=unlit_base_map,
        emission_rgb=emission_map,
        emissive_strength=5.0,
    )
    assert chk_maps["passed"] is True, chk_maps
    assert chk_maps["metrics"]["deltaE"] < 8.0
    assert chk_maps["metrics"]["colorSource"] == "emission_and_unlit_base_maps"
    assert chk_maps["metrics"]["emissionHex"] == "#bedcf5"

    # 3. Wrong-colour red emissive strip (strength=5.0, also clipped white in lit render) -> REJECTED!
    red_emissive_stack = copy.deepcopy(blue_emissive_stack)
    red_emissive_stack["layers"][0]["color"] = "#cc2222"
    red_emissive_stack["layers"][1]["color"] = "#ff3322"
    chk_wrong = material_process.check_part_against_crop(
        "GlowingStrip",
        clipped_white_lit,
        crop_path,
        rendered_mask=bar_mask,
        authored_stack=red_emissive_stack,
    )
    assert chk_wrong["passed"] is False, chk_wrong
    assert chk_wrong["metrics"]["deltaE"] > 50.0
    assert any("colour mismatch" in r.lower() for r in chk_wrong["reasons"]), chk_wrong

    # 4. A mostly translucent ice part with only a faint thickness-masked inner glow stays on `lit_render`
    ice_crop = _make_ice_crop(128)
    b_cube = build_synthetic_bakes(size=128, shape="cube")
    ice_stack = build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])
    assert studio_materials.is_emissive_part_stack(ice_stack) is False
    ice_render = _render_unlit_patch(b_cube, {"TestPart": ice_stack})
    chk_ice = material_process.check_part_against_crop(
        "FortressIce",
        ice_render,
        ice_crop,
        authored_stack=ice_stack,
        emission_rgb=np.full((128, 128, 3), (120, 200, 245), dtype=np.uint8),
        emissive_strength=0.4,
    )
    assert chk_ice["passed"] is True, chk_ice
    assert chk_ice["metrics"]["colorSource"] == "lit_render"
