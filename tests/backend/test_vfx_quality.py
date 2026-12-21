"""Regression checks for the desktop planning and portable animation paths."""
import asyncio


from core_daemon import planner, vfx_export
from core_daemon.production import VfxPlanRequest, plan_vfx_sync


def test_desktop_prompt_needs_a_planner(monkeypatch):
    import pytest
    from fastapi import HTTPException

    monkeypatch.setattr(planner, "_should_use_agy", lambda: False)
    for kind in sorted(vfx_export.KINDS):
        with pytest.raises(HTTPException) as error:
            asyncio.run(plan_vfx_sync(VfxPlanRequest(prompt="一个特效", kind=kind, category="auto")))
        assert error.value.status_code == 503


def test_rate_integral_respects_delayed_start():
    rates = [2, 2, 2, 1, 0, 0]
    times = [0, 0, 0, .5, 1, 1.5]
    assert vfx_export.integrated_rate(times, rates) == [0, 0, 0, .75, 1, 1]
