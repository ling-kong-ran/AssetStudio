"""Exercise AI compilation with a stub model and the real sampler and rasterizer."""

import json
from copy import deepcopy

import pytest

from core_daemon import vfx_design as design
from core_daemon import vfx_native


def plan(text, **reply):
    before = deepcopy(reply)
    result = design.compose_ai(text, "auto", None, lambda _: reply)
    assert reply == before
    return result


def test_behavior_catalog_covers_only_supported_motions_and_reaches_model():
    behaviors = design.BEHAVIORS
    assert set(behaviors) == set(design.MOTIONS)
    assert {m for m, meta in behaviors.items() if meta.get("contact")} == {
        "fall",
        "splash",
        "stream",
    }
    for meta in behaviors.values():
        assert meta["time"] and meta["path"]
        assert set(meta.get("shapes", ())) <= design.SHAPES.keys()
        assert set(meta.get("volume", ())) <= design.SHAPES.keys()
        assert set(meta.get("volumeLayouts", ())) <= set(design.LAYOUTS)

    def model(instruction):
        assert json.dumps(behaviors, separators=(",", ":")) in instruction
        assert "intent.contact" in instruction and "intent.timing" in instruction
        return {"parts": [{"shape": "ring"}]}

    design.compose_ai("A quiet circle", "auto", None, model)


def test_distributed_weather_reaches_native_surfaces_with_matching_clocks():
    result = plan(
        "loop, roof",
        kind="mist",
        parts=[
            {
                "shape": "drop",
                "motion": "hail",
                "layout": "scatter",
                "count": 32,
                "speed": 2,
            },
            {"shape": "wave", "motion": "splash", "size": 0.12},
        ],
    )
    rain, rings = result["graph"]["layers"]
    assert rain["motion"] == "fall"
    assert rings["layout"] == rain["layout"] == "scatter"
    assert rings["nodes"][0]["params"]["speed"] == 2
    assert any("单次陨落" in note for note in result["notices"])
    falling, splashing = vfx_native.scene(result)["layers"]
    assert falling["count"] == splashing["count"] == 32
    assert falling["landing"] == splashing["landing"]
    assert set(falling["landing"][1::3]) == {0, 0.65}
    assert all(s["pixels"] > 0 for s in result["checks"][0]["frames"])
    assert result["checks"][0]["seam"]


def test_impact_and_existing_sources_remain_author_controlled():
    parts = [
        {"shape": "drop", "motion": "hail", "layout": "scatter", "count": 6},
        {"shape": "comet", "motion": "hail"},
    ]
    result = plan(
        "loop, hit at frame 15",
        kind="meteor",
        intent={"timing": "triggered"},
        parts=parts,
    )
    assert all(layer["motion"] == "hail" for layer in result["graph"]["layers"])
    assert any("循环边界" in note for note in result["notices"])
    assert all("landing" not in layer for layer in vfx_native.scene(result)["layers"])
    legacy = design.assemble(design.brief("loop, roof")[0], parts)
    saved = deepcopy(legacy)
    list(design.sample(legacy, [1, 1, 1]))
    assert legacy == saved and legacy["layers"][0]["motion"] == "hail"


@pytest.mark.parametrize("different", [{"speed": 2}, {"count": 12}, {"layout": "grid"}])
def test_prefer_synchronized_pair_but_preserve_explicit_variation(different):
    fall = {
        "shape": "drop",
        "motion": "fall",
        "count": 32,
        "layout": "scatter",
        "speed": 1,
    }
    ripple = {
        "shape": "wave",
        "motion": "splash",
        "count": 32,
        "layout": "scatter",
        "speed": 1,
        "size": 0.13,
    }
    result = plan(
        "loop",
        parts=[fall, {**ripple, **different}],
        alternative=[fall, ripple],
        intent={"contact": "splash"},
    )
    first, second = result["checks"]
    assert not first["motionNotes"] and not result["notices"]
    assert any("同步" in note for note in second["motionNotes"])
    variant = result["variants"][0]["layers"][1]
    assert {**variant, **variant["nodes"][0]["params"]}.items() >= different.items()
    assert first["instances"] == 64 and second["instances"] == 32 + different.get(
        "count", 32
    )


def test_shot_and_sustained_motion_rank_differently_with_the_same_loop_setting():
    burst = [{"shape": "flame", "motion": "billow", "count": 4}]
    candle = [{"shape": "flame", "motion": "burn"}]
    continuous = plan(
        "loop",
        kind="flame",
        intent={"timing": "sustained"},
        parts=burst,
        alternative=candle,
    )
    assert continuous["graph"]["layers"][0]["motion"] == "burn"
    assert continuous["checks"][0]["instances"] == 1
    assert continuous["checks"][1]["motionNotes"]
    shot = plan(
        "loop, frame 22 impact",
        kind="flame",
        intent={"timing": "triggered"},
        parts=candle,
        alternative=burst,
    )
    assert shot["graph"]["layers"][0]["motion"] == "billow"
    assert shot["graph"]["design"]["event"] == 22
    assert not shot["notices"] and "22" in shot["checks"][1]["motionNotes"][0]


def test_contact_checks_use_motion_and_geometry_mode_not_shape_name():
    result = plan(
        "one-shot, flat mode",
        intent={"contact": "sweep"},
        parts=[{"shape": "comet", "motion": "hail"}],
        alternative=[{"shape": "comet", "motion": "stream", "count": 3, "size": 0.4}],
    )
    assert result["graph"]["layers"][0]["motion"] == "stream"
    assert result["graph"]["design"]["spatial"] is False
    assert any("空间效果" in n for n in result["notices"])


def test_unsuitable_volume_layout_and_reversing_cycle_are_disclosed():
    result = plan(
        "loop",
        parts=[
            {"shape": "flame", "motion": "burn", "layout": "scatter", "count": 3},
            {
                "shape": "flake",
                "motion": "fall",
                "layout": "scatter",
                "count": 8,
                "speed": 0.2,
                "size": 0.22,
            },
        ],
    )
    assert any("体积" in note for note in result["notices"])
    assert any("反向" in note for note in result["notices"])
    assert result["graph"]["layers"][1]["nodes"][0]["params"]["speed"] == 0.2


def test_actual_interpolated_endpoints_must_match_and_equal_scores_keep_order():
    # At t=0 the implicit opacity is 1, even though the first written key is 0.
    invalid = [{"shape": "ring", "envelope": [[0.1, 0], [0.5, 1], [1, 0]]}]
    valid = [{"shape": "glow", "envelope": [[0.2, 0], [1, 1]]}]
    result = plan("loop", parts=invalid, alternative=valid)
    assert not result["variants"] and result["graph"]["layers"][0]["shape"] == "glow"
    steady = plan(
        "loop",
        parts=[{"shape": "glow", "tone": "deep"}],
        alternative=[{"shape": "glow"}],
    )
    assert steady["graph"]["layers"][0]["tone"] == "deep"
