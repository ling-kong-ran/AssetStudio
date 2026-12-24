"""A configured image channel that never leaves the test."""
import contextlib
import shutil
from pathlib import Path
from types import SimpleNamespace


def channel(monkeypatch, answers, protocol="openai", warning=None):
    """Every request takes the next of `answers`: a picture file, or an exception. Returns the (task, prompt) of each.
    `warning` is what the channel says about its pictures."""
    from core_daemon import ai_keys, media

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store, *a: {
        "id": "google_flow" if protocol == "google_flow" else "mine", "name": "My images", "protocol": protocol,
        "model": "m", "baseUrl": "", "apiKey": "k"})
    asked, answers = [], iter(answers)

    def configured_image(store, prompt, refs=(), *, task=None, **_):
        asked.append((task, prompt))
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return {"imageBytes": Path(answer).read_bytes(), "channelName": "My images", "model": "m", **({"warning": warning} if warning else {})}

    monkeypatch.setattr(media, "configured_image", configured_image)
    return asked


def turned_down(exc):
    """The provider turned the request down, so nothing was drawn."""
    exc.media_not_submitted = True
    return exc


def flow(monkeypatch, store, picture):
    """Google Flow with its real receipts and a browser that never opens. `refuses` stops a request before it is submitted,
    `signs_in` before Flow is reached at all, `loses` while its picture is looked for: each an error code of the driver, or
    an exception of the browser itself.
    `submitted` counts what was asked for."""
    from core_daemon.flow_media import browser, config, editor
    from core_daemon.workflow.records import Records

    seen = SimpleNamespace(refuses=None, signs_in=None, loses=None, submitted=0, account="me")
    page = SimpleNamespace(url="https://flow.google.com/project/abc-12345678")

    def stop(code):
        if code:
            raise code if isinstance(code, Exception) else browser.FlowError(code)

    def submit(_page, _project, mark):
        mark()
        seen.submitted += 1

    def collect(_page, _project, _req, path, *_a, **_k):
        stop(seen.loses)
        shutil.copyfile(picture, path)

    def lobby(*_a, **_k):
        stop(seen.signs_in)
        return page

    Records(store).put_setting(config.KEY, config.Preferences(images=True).model_dump())
    monkeypatch.setattr(browser, "session", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(browser, "lobby", lobby)
    monkeypatch.setattr(browser, "account_fingerprint", lambda _page: seen.account)
    monkeypatch.setattr(editor, "open_project", lambda *_a, **_k: page)
    monkeypatch.setattr(editor, "media", lambda *_a: [])
    monkeypatch.setattr(editor, "prepare", lambda _page, req, _log: stop(seen.refuses) or {
        "credits": 0, "model": req.model, "aspect": req.aspect, "resolution": "1K", "seconds": req.seconds})
    monkeypatch.setattr(editor, "submit", submit)
    monkeypatch.setattr(editor, "collect", collect)
    return seen


def flow_model(store, model):
    """The person picks another Flow model in the settings."""
    from core_daemon.flow_media import config
    from core_daemon.workflow.records import Records

    Records(store).put_setting(config.KEY, config.Preferences(images=True, imageModel=model).model_dump())
