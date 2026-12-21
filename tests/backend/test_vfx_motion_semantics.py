"""Exercise AI compilation with a stub model and the real sampler and native exporter."""

import json
from copy import deepcopy

import pytest

from core_daemon import vfx_design as design
from core_daemon import vfx_native


def _part(**over):
    base = {
        "name": "Layer",
        "shape": "ring",
        "layout": "center",
        "motion": "pulse",
        "order": "all",
        "tone": "base",
        "count": 1,
        "size": 1.0,
        "opacity": 0.9,
        "speed": 1.0,
        "spin": 0.0,
    }
    base.update(over)
    return base


def _reply(**over):
    base = {
        "title": "Study",
        "kind": "rune",
        "category": "战斗特效",
        "color": "#44aaff",
        "frames": 60,
        "radius": 2.0,
        "event": None,
        "seed": 17,
        "loop": True,
        "excludeParticles": False,
        "surface": "flow",
        "spatial": True,
        "roof": None,
        "intent": {"role": "ambient", "source": "air", "contact": "ground", "exit": "fade"},
        "parts": [_part()],
    }
    base.update(over)
    return base


def plan(text, **overrides):
    reply = _reply(**overrides)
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
        assert '"rootFields"' in instruction and '"parts"' in instruction
        return _reply(parts=[_part(shape="ring")])

    out = design.compose_ai("A quiet circle", "auto", None, model)
    assert out["graph"]["layers"][0]["shape"] == "ring"


def test_distributed_weather_reaches_native_surfaces_with_matching_clocks():
    result = plan(
        "loop, roof",
        kind="mist",
        category="环境特效",
        loop=True,
        roof={"width": 0.5, "height": 0.65, "depth": 0.5},
        parts=[
            _part(name="Rain", shape="drop", motion="fall", layout="scatter", count=32, speed=2, size=0.14),
            _part(name="Splash", shape="wave", motion="splash", layout="scatter", count=32, speed=2, size=0.12),
        ],
    )
    rain, rings = result["graph"]["layers"]
    assert rain["motion"] == "fall"
    assert rings["layout"] == rain["layout"] == "scatter"
    assert rings["nodes"][0]["params"]["speed"] == 2
    falling, splashing = vfx_native.scene(result)["layers"]
    assert falling["count"] == splashing["count"] == 32
    assert falling["landing"] == splashing["landing"]
    assert set(falling["landing"][1::3]) == {0, 0.65}


def test_impact_and_existing_sources_remain_author_controlled():
    parts = [
        _part(name="Drops", shape="drop", motion="hail", layout="scatter", count=6),
        _part(name="Comet", shape="comet", motion="hail"),
    ]
    result = plan(
        "loop, hit at frame 15",
        kind="meteor",
        event=15,
        parts=parts,
    )
    assert all(layer["motion"] == "hail" for layer in result["graph"]["layers"])
    assert all("landing" not in layer for layer in vfx_native.scene(result)["layers"])
    saved = deepcopy(result["graph"])
    list(design.sample(result["graph"], [1, 1, 1]))
    assert result["graph"] == saved and result["graph"]["layers"][0]["motion"] == "hail"


@pytest.mark.parametrize("different", [{"speed": 2}, {"count": 12}, {"layout": "grid"}])
def test_prefer_synchronized_pair_but_preserve_explicit_variation(different):
    fall = _part(name="Fall", shape="drop", motion="fall", count=32, layout="scatter", speed=1)
    ripple = _part(name="Ripple", shape="wave", motion="splash", count=32, layout="scatter", speed=1, size=0.13)
    result = plan(
        "unrelated text",
        parts=[fall, {**ripple, **different}],
    )
    second = result["graph"]["layers"][1]
    assert {**second, **second["nodes"][0]["params"]}.items() >= different.items()
    # Incomplete replies are rejected instead of filled with defaults.
    with pytest.raises(ValueError):
        design.compose_ai("loop", "auto", None, lambda _: {"parts": [fall]})


def test_shot_and_sustained_motion_rank_differently_with_the_same_loop_setting():
    burst = [_part(name="Burst", shape="flame", motion="billow", count=4)]
    candle = [_part(name="Candle", shape="flame", motion="burn")]
    continuous = plan("any wording", kind="flame", loop=True, event=None, parts=candle)
    assert continuous["graph"]["layers"][0]["motion"] == "burn"
    assert "event" not in continuous["graph"]["design"]
    shot = plan("any wording", kind="flame", loop=True, event=22, parts=burst)
    assert shot["graph"]["layers"][0]["motion"] == "billow"
    assert shot["graph"]["design"]["event"] == 22


def test_contact_checks_use_motion_and_geometry_mode_not_shape_name():
    result = plan(
        "one-shot, flat mode",
        loop=False,
        spatial=False,
        parts=[_part(name="Sweep", shape="comet", motion="stream", count=3, size=0.4)],
    )
    assert result["graph"]["layers"][0]["motion"] == "stream"
    assert result["graph"]["design"]["spatial"] is False


def test_unsuitable_volume_layout_and_reversing_cycle_are_disclosed():
    # Scatter layout with a volume renderer is rejected explicitly by validation.
    with pytest.raises(ValueError):
        plan(
            "loop",
            parts=[_part(name="Fire", shape="flame", motion="burn", layout="scatter", count=3, volume="rise")],
        )
    # Valid non-volume scatter keeps explicit speed verbatim.
    result = plan(
        "loop",
        parts=[
            _part(name="Flake", shape="flake", motion="fall", layout="scatter", count=8, speed=0.2, size=0.22),
        ],
    )
    assert result["graph"]["layers"][0]["nodes"][0]["params"]["speed"] == 0.2


def test_actual_interpolated_endpoints_must_match_and_equal_scores_keep_order():
    # Looping envelopes whose first and last values differ are rejected explicitly.
    with pytest.raises(ValueError):
        plan("loop", loop=True, parts=[_part(name="Bad", shape="ring", envelope=[[0.0, 0.0], [0.5, 1.0], [1.0, 0.5]])])
    valid = plan("loop", loop=True, parts=[_part(name="Good", shape="glow", envelope=[[0.0, 1.0], [0.5, 0.3], [1.0, 1.0]])])
    assert valid["graph"]["layers"][0]["shape"] == "glow"
    steady = plan("loop", loop=True, parts=[_part(name="Deep", shape="glow", tone="deep")])
    assert steady["graph"]["layers"][0]["tone"] == "deep"
