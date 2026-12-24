"""A configured image channel that never leaves the test."""
from pathlib import Path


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
