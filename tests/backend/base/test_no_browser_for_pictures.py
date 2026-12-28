"""What a person reads when a picture is to be made in the background and this computer has no browser for it."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from ui_documents import ALL

from core_daemon import headless, installed_browser, ui_vector
from core_daemon.store import Problem, Store
from core_daemon.ui_design import look
from core_daemon.vfx import gas, stage


def _effect(_store):
    with stage.stage() as capture:
        capture(0, 64, 64)


def _interface(store):
    document = {**ui_vector.EMPTY, **ALL["settings"]()}
    look.draw(store, document, document["artboards"][0]["id"])


def _gas(_store):
    gas._computed(lambda page: None, "wait.page")


@pytest.mark.parametrize("picture", [_effect, _interface, _gas])
def test_the_error_says_in_words_which_program_is_missing(monkeypatch, tmp_path, picture):
    monkeypatch.setenv("ASSET_STUDIO_BROWSER", str(tmp_path / "absent"))
    monkeypatch.setattr(installed_browser, "find", lambda: pytest.fail("no system browser fallback"))
    monkeypatch.setattr(headless, "script", lambda page: Path(__file__))  # it comes to that only in a browser
    for module, name in ((stage, "_viewport"), (look, "_browser")):
        monkeypatch.setattr(module, name, headless.Browser("none", rest=0))
    with pytest.raises(Problem, match="ASSET_STUDIO_BROWSER.*Chromium"):
        picture(Store(tmp_path / "studio"))


def test_pictures_use_only_the_pinned_chromium_and_refuse_edge(monkeypatch, tmp_path):
    monkeypatch.delenv("ASSET_STUDIO_BROWSER", raising=False)
    monkeypatch.setattr(installed_browser, "find", lambda: pytest.fail("no system browser fallback"))
    program = tmp_path / "chromium"
    driver = SimpleNamespace(chromium=SimpleNamespace(executable_path=str(program)))
    with pytest.raises(installed_browser.BrowserMissing, match="python -m playwright install chromium"):
        headless.which(driver)
    program.touch()
    assert headless.which(driver) == {"executable_path": str(program.resolve())}
    for name in ["MSEdge.exe", "microsoft-edge", "Microsoft Edge"]:
        path = tmp_path / name
        path.touch()
        monkeypatch.setenv("ASSET_STUDIO_BROWSER", str(path))
        with pytest.raises(installed_browser.BrowserMissing, match="不使用 Edge"):
            headless.which(driver)
