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


def test_lite_verifies_before_reuse_and_never_installs_in_full_build(tmp_path, monkeypatch):
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    raw = b"checked component"
    spec = {"revision": "chromium-1", "executable": "bin/chrome", "size": len(raw),
            "files": {"bin/chrome": hashlib.sha256(raw).hexdigest()}}
    monkeypatch.delenv("ASSET_STUDIO_BROWSER", raising=False)
    monkeypatch.setattr(installed_browser, "_cache_home", lambda: tmp_path)
    monkeypatch.setattr(installed_browser, "_ready", None)
    monkeypatch.setattr(installed_browser, "lite_spec", lambda: None)
    calls = []

    def download(where, _spec, seconds):
        calls.append(where)
        dest = where / spec["revision"] / spec["executable"]
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"broken" if len(calls) == 1 else raw)

    monkeypatch.setattr(installed_browser, "_download", download)
    assert installed_browser.prepare_renderer() is None and not calls
    monkeypatch.setattr(installed_browser, "lite_spec", lambda: spec)
    with pytest.raises(installed_browser.BrowserMissing, match="校验失败"):
        installed_browser.prepare_renderer()
    assert not (tmp_path / "AssetStudio" / "Chromium" / spec["revision"]).exists()
    with ThreadPoolExecutor(4) as pool:
        programs = list(pool.map(lambda _: installed_browser.chromium(), range(4)))
    assert len(calls) == 2 and len(set(programs)) == 1 and programs[0].read_bytes() == raw
    monkeypatch.setattr(installed_browser, "_ready", None)
    assert installed_browser.chromium() == programs[0] and len(calls) == 2
    monkeypatch.setattr(installed_browser, "_ready", None)
    programs[0].write_bytes(b"tampered")
    with pytest.raises(installed_browser.BrowserMissing, match="校验失败"):
        installed_browser.chromium()
