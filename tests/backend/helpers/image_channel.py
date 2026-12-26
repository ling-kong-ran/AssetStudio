"""A configured image channel that never leaves the test."""
import contextlib
import io
import shutil
from pathlib import Path
from types import SimpleNamespace

from PIL import Image


MINE = {"id": "mine", "name": "My images", "protocol": "openai", "model": "m", "baseUrl": "", "apiKey": "k"}
FLOW = {**MINE, "id": "google_flow", "protocol": "google_flow"}


def artist(monkeypatch, draw, chosen=MINE, warning=None):
    """`draw(prompt, task)` gives the pictures of the image channel, as bytes, or raises. What is returned are the settings the test may
    change: `chosen` (None: no channel is set up) and `warning`, what the channel says about its pictures. `shown`: for each
    drawing what was asked for and the pictures that went with it, as bytes."""
    from core_daemon.ai import channels, pictures, work

    settings = SimpleNamespace(chosen=chosen, warning=warning, shown=[])

    def from_channel(ctx, channel, prompt, references, task, look):
        by = work.by_channel(channel)
        settings.shown.append((prompt, [Path(one).read_bytes() for one in references]))
        return pictures.Raw(draw(prompt, task), by, {"provider": by.label, "model": by.model}, settings.warning)

    monkeypatch.setattr(channels, "get_active_image_config", lambda store, *_: settings.chosen)
    monkeypatch.setattr(pictures, "from_channel", from_channel)
    return settings


def channel(monkeypatch, answers, protocol="openai", warning=None):
    """Every request takes the next of `answers`: a picture file, or an exception. Returns the (task, prompt) of each.
    `warning` is what the channel says about its pictures."""
    asked, answers = [], iter(answers)

    def draw(prompt, task):
        asked.append((task, prompt))
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return Path(answer).read_bytes()

    artist(monkeypatch, draw, FLOW if protocol == "google_flow" else {**MINE, "protocol": protocol}, warning)
    return asked


def drawn(path, *, warning=None, model="m"):
    """What `ai.draw` returns for the picture `path` of the channel."""
    from core_daemon.ai import pictures, work

    return pictures.Picture(Path(path), None, work.by_channel({**MINE, "model": model}), warning, {"provider": MINE["name"], "model": model})


def one(store, references=(), prompt="a crate"):
    """A picture that belongs to no run."""
    from core_daemon import ai

    return ai.draw(ai.Outside(store), prompt, task="one", references=references)


def shows(picture, data):
    """Whether the file of `picture` (`ai.draw`) shows what the picture `data`, as bytes, does."""
    with Image.open(picture.path) as made, Image.open(io.BytesIO(data)) as wanted:
        return made.size == wanted.size and made.convert("RGBA").tobytes() == wanted.convert("RGBA").tobytes()


def painter(monkeypatch, draw):
    """The service behind the image channel, whichever it is, answers with the picture `draw(prompt, references)`. All of these are what
    was sent: the references as PNG files."""
    from core_daemon.ai import image_channels

    def request(ctx, protocol, address, key, model, prompt, *, size, references=(), clear=False, tool_inputs=None, seconds=0):
        return image_channels.Drawn(draw(prompt, references), model)

    monkeypatch.setattr(image_channels, "request", request)


def step(store, said=None):
    """What the pictures of a step need of its run. `said` gets the lines of its log."""
    from core_daemon.ai.work import Outside

    ctx = Outside(store, say=said and (lambda event: said(event["text"])))
    ctx.run_id = "run"
    return ctx


def flow(monkeypatch, store, picture):
    """Google Flow with its real receipts and a browser that never opens. `refuses` stops a request before it is submitted,
    `signs_in` before Flow is reached at all, `loses` while its picture is looked for: each an error code of the driver, or
    an exception of the browser itself.
    `submitted` counts what was asked for."""
    from core_daemon.ai.flow import browser, config, editor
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
    from core_daemon.ai.flow import config
    from core_daemon.workflow.records import Records

    Records(store).put_setting(config.KEY, config.Preferences(images=True, imageModel=model).model_dump())
