"""The number of triangles suggested for a request: an answer that can be used, or an error."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon import triangle_budget
from core_daemon.store import Problem, Store

from glb_fixture import sample_glb
from other_programs import chosen_script


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def test_the_budget_is_the_agents_estimate_or_an_error(store: Store, tmp_path: Path) -> None:
    line = triangle_budget.budget_text({
        "category": "medium_prop", "categoryLabel": "中型道具", "platform": "pc", "maxTriangles": 8000, "lodLevels": [1.0, 0.5, 0.25, 0.1]})
    assert "8,000" in line

    chosen_script(store, tmp_path, "Estimator", """\
        import json
        print(json.dumps({"maxTriangles": 19500, "category": "architecture", "lodLevels": [1.0, 0.5], "reason": "多炮台要塞"}))
        """)
    estimate = triangle_budget.estimate(store, prompt="冰霜科幻要塞", platform="pc")
    assert (estimate["source"], estimate["maxTriangles"], estimate["category"]) == ("agent", 19500, "architecture")
    assert estimate["reason"] == "多炮台要塞"
    chosen_script(store, tmp_path, "Card", """\
        import json
        print(json.dumps({"maxTriangles": 2, "category": "small_prop", "lodLevels": [1, 0.02], "reason": "一张卡片"}))
        """)
    card = triangle_budget.estimate(store, prompt="一张卡片", platform="pc")
    assert (card["maxTriangles"], card["lodLevels"]) == (2, [1.0, 0.02]), "a number the estimate gives is taken as it is"
    with pytest.raises(Problem):
        triangle_budget.estimate(store, platform="pc")
    chosen_script(store, tmp_path, "BrokenEstimator", "raise SystemExit(1)")
    with pytest.raises(Problem):
        triangle_budget.estimate(store, prompt="冰霜科幻要塞", platform="pc")


def _pixels(data: bytes | Path) -> np.ndarray:
    with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as picture:
        return np.asarray(picture.convert("RGB"))


def test_the_estimate_sees_the_model_it_is_about(store: Store, tmp_path: Path, monkeypatch) -> None:
    asked = []

    def ask(ctx, instruction, check, *, files):
        asked.append((instruction, {name: _pixels(data) for name, data in files.items()}))
        return SimpleNamespace(value=check({"maxTriangles": 1500, "category": "architecture", "lodLevels": [1.0]}))

    monkeypatch.setattr(triangle_budget.ai, "ask", ask)
    asset = store.import_bytes(sample_glb(), "model.glb")
    triangle_budget.estimate(store, prompt="Tower", asset_id=asset["id"])
    instruction, files = asked[0]
    assert set(files) == {"model_front.png", "model_behind.png"} and "model_front.png and model_behind.png show it as it is now" in instruction
    assert all(len(np.unique(one.reshape(-1, 3), axis=0)) > 1 for one in files.values()), "not an empty picture"
    triangle_budget.estimate(store, prompt="a tower")
    assert asked[1][1] == {} and ".png" not in asked[1][0]


@pytest.mark.parametrize("wrong", [{"category": "castle"}, {"maxTriangles": 0}, {"lodLevels": [1.0, "half"]}, {"lodLevels": [0.5, 0.2]}, {"lodLevels": []}])
def test_a_budget_that_cannot_be_used_is_refused_with_the_reason(store: Store, monkeypatch, wrong: dict) -> None:
    field, = wrong
    good = {"maxTriangles": 1500, "category": "architecture", "lodLevels": [1.0, 0.5]}

    def ask(ctx, instruction, check, **_):
        with pytest.raises(ValueError, match=f'"{field}" must be'):
            check({**good, **wrong})
        return SimpleNamespace(value=check(good))

    monkeypatch.setattr(triangle_budget.ai, "ask", ask)
    estimate = triangle_budget.estimate(store, prompt="a tower")
    assert {name: estimate[name] for name in good} == good
