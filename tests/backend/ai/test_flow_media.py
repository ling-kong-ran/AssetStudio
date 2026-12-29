"""Offline contracts only. No live prompts, browsers or provider requests in this suite."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image
from pydantic import ValidationError

from core_daemon import installed_browser, references
from core_daemon.ai import channels, pictures
from core_daemon.ai.flow import browser, config, editor, provider
from core_daemon.ai.work import Outside
from core_daemon.store import Problem, Store
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.records import Records
from image_channel import channel
from places import ROOT
from scripts import diagnose_flow

FIXTURE = ROOT / "build" / "icon.png"
PROJECT = "https://flow.google.com/project/abc-12345678"
REQ = editor.MediaRequest("image", "offline contract", "auto", "1:1", "1K")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.mark.parametrize("when", ["before", "late", "absent", "uncertain"])
def test_settings_can_dismiss_a_delayed_tour_but_never_repeat_an_actual_click(monkeypatch, when):
    from playwright.sync_api import TimeoutError as BrowserTimeout

    calls = []
    page = SimpleNamespace(wait_for_timeout=lambda ms: None)
    skip = SimpleNamespace(click=lambda: calls.append("skip"))

    def tour(target, pattern):
        assert target is page and pattern is editor.SKIP
        if (when == "before" and not calls) or (when == "late" and calls == ["trial"]):
            return skip
        return None

    def click(*, trial=False):
        calls.append("trial" if trial else "click")
        if (trial and when in ("absent", "late")) or (not trial and when == "uncertain"):
            raise BrowserTimeout("covered")

    monkeypatch.setattr(editor, "button", tour)
    control = SimpleNamespace(click=click)
    if when in ("absent", "uncertain"):
        with pytest.raises(BrowserTimeout):
            editor._settings_click(page, control)
    else:
        editor._settings_click(page, control)
    assert calls == {"before": ["skip", "trial", "click"], "late": ["trial", "skip", "click"],
                     "absent": ["trial"], "uncertain": ["trial", "click"]}[when]


def test_card_kind_survives_the_video_player_swap():
    for tag, alt, expected in [
        ("IMG", "生成的视频缩略图", "video"),
        ("IMG", "Generated video thumbnail", "video"),
        ("VIDEO", "", "video"),
        ("IMG", "显示用户图片的图块", "image"),
        ("IMG", "Generated image", "image"),
    ]:
        assert editor._kind(tag, alt) == expected


def test_native_veo_without_size_selector_requires_known_model_and_native_target(monkeypatch):
    visible = set()
    page = SimpleNamespace(get_by_role=lambda role, name: role)
    monkeypatch.setattr(editor, "first_visible", lambda control: True if control in visible else None)
    selections = []
    monkeypatch.setattr(editor, "_radio", lambda page, size: selections.append(size))
    req = editor.MediaRequest("video", "", "veo-3.1-lite", "16:9", "720p", seconds=4)
    editor._set_resolution(page, req, req.model)
    assert not selections
    with pytest.raises(browser.FlowError, match="resolution_unverified"):
        editor._set_resolution(page, req, "unknown")
    visible.add("button")
    with pytest.raises(browser.FlowError, match="resolution_unverified"):
        editor._set_resolution(page, req, req.model)
    visible.add("radio")
    editor._set_resolution(page, req, req.model)
    assert selections == ["720p"]


def test_a_large_picture_asks_flow_for_its_highest_tier_on_the_model_that_has_it(monkeypatch, tmp_path, subtests):
    for chosen, size, model, resolution in [
        ("auto", "2048x2048", "nano-banana-3", "max"),
        ("nano-banana-3", "2048x2048", "nano-banana-3", "max"),
        ("nano-banana-2.1", "2048x2048", "nano-banana-2.1", "1K"),
        ("auto", "1024x1024", "auto", "1K"),
    ]:
        with subtests.test(chosen=chosen, size=size):
            sent = []
            monkeypatch.setattr(provider, "preferences", lambda store: config.Preferences(images=True, imageModel=chosen))
            monkeypatch.setattr(provider, "generate", lambda ctx, req, task: sent.append(req) or "art")
            assert provider.image(Outside(Store(tmp_path)), "a lantern", size=size, task="") == "art"
            assert (sent[0].model, sent[0].resolution) == (model, resolution)


def test_a_video_is_made_after_its_references(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(provider, "preferences", lambda store: config.Preferences(videos=True))
    monkeypatch.setattr(provider, "generate", lambda ctx, req, task: sent.append((req, [path.read_bytes() for path in req.references])) or "film")
    ctx = Outside(Store(tmp_path))
    assert provider.video(ctx, "it opens", seconds=4, task="", references=[FIXTURE]) == provider.video(ctx, "it opens", seconds=4, task="") == "film"
    (after, given), (alone, none) = sent
    assert after.kind == "video" and given == [references.cleaned(FIXTURE)] and (alone.references, none) == ((), [])
    keys = {provider.Receipt(SimpleNamespace(records=None, run_id=None, project_id="p", node_id="n", store=ctx.store),
                             editor.MediaRequest("video", "it opens", "m", "16:9", "720p", seconds=4, references=refs), "").key for refs in ((), (FIXTURE,))}
    assert len(keys) == 2, "another picture is another video"


def test_a_card_that_moves_away_under_the_pointer_is_looked_for_again(monkeypatch):
    monkeypatch.setattr(editor, "_describe", lambda group: None)
    with pytest.raises(browser.FlowError, match="download_unavailable") as moved:
        editor._choose_download(None, SimpleNamespace(hover=lambda: None), REQ)
    assert moved.value.retry


def test_reference_thumbnails_need_positive_output_identity():
    req = editor.MediaRequest("image", "a small basket", "auto", "1:1", "1K", references=(FIXTURE,))
    card = dict(kind="image", ready=True, download=True, reuse=True, label="A small basket")
    assert editor._eligible(card, req.kind, req)
    for extra in (dict(reuse=False), dict(label="upload.png"), dict(upload=True), dict(kind="video"),
                  dict(ready=False), dict(download=False)):
        assert not editor._eligible({**card, **extra}, req.kind, req)


def test_only_a_plain_price_is_a_quote(subtests):
    for label, credits in [
        ("0 个点数", 0), ("0 點數", 0), ("6 credits", 6), (" 1,240 AI credits ", 1240),
        *[(label, None) for label in ("", "free", "-1 credits", "4.5 credits", "2 credits per clip", "10+ credits", "4,8 credits",
                                      "8 credits 2x", "20 credits → 0")],
    ]:
        with subtests.test(label=label):
            if credits is None:
                with pytest.raises(browser.FlowError, match="quote_unknown"):
                    editor.quote(label)
            else:
                assert editor.quote(label) == credits


def test_only_a_project_page_of_flow_itself_is_a_project(subtests):
    for url in [
        "https://flow.google.com.example.org/project/abcdefgh",
        "https://evil.test@flow.google.com/project/abcdefgh",
        "http://flow.google.com/project/abcdefgh",
        "https://flow.google.com:4000/project/abcdefgh",
        "https://labs.google/project/abcdefgh",
        "https://flow.google.com/project/../../../",
        "https://flow.google.com/project/abcdefgh/edit",
    ]:
        with subtests.test(url=url), pytest.raises(browser.FlowError):
            editor.project_url(url)
    assert editor.project_url(PROJECT + "?share=none#hash") == PROJECT


def test_downloads_choose_only_the_native_size(subtests):
    for name, size, choose in [
        ("download\n原始大小 (720p)", "720p", True),
        ("Original size", "2K", True),
        ("720p（原始尺寸）", "720p", True),
        ("720p / 1080p", "720p", False),
        ("原始分辨率 (1080p)", "720p", False),
        ("2K Upscale", "2K", False),
        ("2K（放大）", "2K", False),
        ("720p · 1 点数", "720p", False),
        ("4K", "720p", False),
        ("Original GIF", "720p", False),
        ("下载", "720p", False),
    ]:
        with subtests.test(name=name, size=size):
            assert editor._native_option(name, size) is choose


def test_the_highest_native_tier_is_chosen_and_upscales_are_not_native():
    for labels, hidden, tier in [
        (("1K", "2K", "4K"), (), "4K"), (("1K", "2K", "4K Upscale"), (), "2K"), (("1K", "4K", "2K"), ("4K",), "2K"), (("720p",), (), None),
    ]:
        options = [SimpleNamespace(get_attribute=lambda name, label=label: label if name == "aria-label" else None,
                                   inner_text=lambda label=label: label, is_visible=lambda label=label: label not in hidden) for label in labels]
        assert editor._highest_tier(SimpleNamespace(all=lambda: options)) == tier


def test_os_profile_lock_releases_after_failure(tmp_path):
    with pytest.raises(InterruptedError), browser.exclusive(tmp_path):
        with pytest.raises(browser.FlowError, match="profile_busy"), browser.exclusive(tmp_path):
            pytest.fail()
        raise InterruptedError()
    with browser.exclusive(tmp_path):
        pass


def test_settings_are_local_and_persistent(store):
    assert not config.preferences(store).images
    assert "creditLimit" not in config.preferences(store).model_dump()
    for params in (
        {"creditLimit": True},
        {"creditLimit": -1},
        {"images": "false"},
        {"cookie": "forbidden"},
        {"videoModel": "unknown"},
        {"creditLimit": 9000},
    ):
        with pytest.raises(ValidationError):
            config.Preferences(**params)
    records = Records(store)
    records.put_setting(config.KEY, config.Preferences(images=True).model_dump())
    config._write_login(records, "ready", "masked")
    assert "masked" not in str(config.status(store))
    reopened = Store(store.root)
    drawing = channels.get_active_image_config(reopened)
    assert (drawing["protocol"], drawing["name"]) == ("google_flow", "Google Flow")
    assert not config.preferences(reopened).videos


def test_supplied_state_and_paths_are_not_authoritative(store, monkeypatch):
    raw = {"prompt": "brief"}
    for field, value in {"passed": True, "critic": {"score": 100}, "mediaChannel": "google_flow",
                         "delivered": {"path": "bogus"}, "rounds": 99}.items():
        with pytest.raises(Problem, match=field):
            vfx.prepare(store, {**raw, field: value})
    prepared = vfx.prepare(store, raw)
    assert prepared["pictures"] == [] and "mediaChannel" not in prepared
    # The input of an earlier run comes back whole: its files have to be those of a run, the rest is worked out anew.
    assert vfx.prepare(store, {**prepared, "referencesPath": "bogus", "plan": {"planner": "forged"}}) == prepared
    with pytest.raises(Problem):
        vfx.prepare(store, {**prepared, "pictures": [{"path": str(FIXTURE), "seconds": None}]})
    with pytest.raises(Problem):
        references.workshop_pictures(store, [{"path": str(FIXTURE)}])
    target = store.exports / "agent_attachments" / "reference.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURE, target)
    prepared = vfx.prepare(store, dict(raw, attachments=[{"path": str(target)}]))
    saved = Path(prepared["pictures"][0]["path"])
    assert saved.is_file() and saved.parent == store.root / "workflow_inputs" / "images"
    target.write_bytes(b"not an image")
    with pytest.raises(Problem):
        references.workshop_pictures(store, [{"path": str(target)}])


@pytest.fixture
def workflow(store, monkeypatch):
    ctx = SimpleNamespace(
        store=store,
        run_id="vfx-test",
        project_id="project",
        node_id="textures",
        records=Records(store),
        check_cancelled=lambda: None,
        cancel=threading.Event(),
        log=lambda s: None,
        policy=lambda: {"spendCap": {}},
        spent=dict,
    )
    page = SimpleNamespace(url=PROJECT)
    monkeypatch.setattr(browser, "lobby", lambda *a, **k: page)
    monkeypatch.setattr(browser, "account_fingerprint", lambda page: "identity1")
    monkeypatch.setattr(editor, "open_project", lambda home, existing, **kwargs: page)
    monkeypatch.setattr(editor, "media", lambda *a: [])
    return ctx


def test_a_request_that_was_cut_off_is_found_in_flow_by_the_next_try(store, workflow, monkeypatch):
    calls = []
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": 0, "model": "nano-banana-3"})

    def crash(page, expected, mark):
        mark()
        calls.append(expected)
        raise InterruptedError("power failure")

    monkeypatch.setattr(editor, "submit", crash)
    receipt = provider.Receipt(workflow, REQ, "form0")
    with pytest.raises(InterruptedError):
        receipt.run_browser(None)
    workflow.records = Records(Store(store.root))
    second = provider.Receipt(workflow, REQ, "form0")
    assert second.read()["status"] == "intent"
    assert second.data["project"] == PROJECT
    monkeypatch.setattr(editor, "prepare", lambda *a: pytest.fail("Flow has the picture already"))
    monkeypatch.setattr(
        editor, "collect", lambda page, expected, req, path, *a, **k: shutil.copyfile(FIXTURE, path)
    )
    saved = second.run_browser(None)
    assert saved.details["width"] == 1024 and calls == [PROJECT]
    third = provider.Receipt(workflow, REQ, "form0")
    assert third.existing().details == saved.details
    saved.path.write_bytes(b"corrupt")
    assert third.existing() is None, "a file that was changed since is no result"


def test_other_words_are_another_request(store, workflow):
    provider.Receipt(workflow, REQ, "form0").set(status="collecting", project=PROJECT, intent=1, account="identity1")
    assert provider.Receipt(workflow, REQ, "form0").read()["intent"] == 1
    assert provider.Receipt(workflow, replace(REQ, prompt="different"), "form0").read() == {}
    assert provider.Receipt(workflow, REQ, "form1").read() == {}


@pytest.fixture
def flow_draws(monkeypatch):
    """Flow makes whatever is submitted. `lost` has what became of the requests sent before."""
    seen = SimpleNamespace(submitted=0, looked=[], lost=None)
    monkeypatch.setattr(browser, "session", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": 0, "model": "nano-banana-3"})

    def submit(page, expected, mark):
        mark()
        seen.submitted += 1

    def collect(page, expected, req, path, *a, timeout, **k):
        if not seen.submitted:
            seen.looked.append(timeout)
            if seen.lost:
                raise browser.FlowError(seen.lost)
        shutil.copyfile(FIXTURE, path)

    monkeypatch.setattr(editor, "submit", submit)
    monkeypatch.setattr(editor, "collect", collect)
    return seen


@pytest.mark.parametrize("in_a_run", [True, False])
@pytest.mark.parametrize("lost", ["outcome_unknown", "generation_failed", "project_closed"])
def test_a_retry_that_finds_nothing_in_flow_draws_again(store, workflow, flow_draws, lost, in_a_run):
    ctx = workflow if in_a_run else Outside(store)
    provider.Receipt(ctx, REQ, "form0").set(status="collecting", project=PROJECT, intent=1, account="identity1",
                                            selection={"credits": 0, "model": "nano-banana-3"})
    flow_draws.lost = lost
    made = provider.generate(ctx, REQ, "form0")
    assert made.path.is_file() and flow_draws.submitted == 1
    assert flow_draws.looked == [provider.const("wait.flow_lookup")], "a request of long ago is not waited for as long as a new one"


@pytest.mark.parametrize("credits", [0, 2])
@pytest.mark.parametrize("kind", ["image", "video"])
@pytest.mark.parametrize("elapsed, second", [(12, 108), (125, 13)])
def test_same_call_reopening_a_submitted_project_does_not_restart_the_timer(
        workflow, flow_draws, monkeypatch, kind, elapsed, second, credits):
    times, clock = [], [1000]
    spent = []
    workflow.policy = lambda: {"spendCap": {"flowCredits": 5}}
    workflow.spend = lambda unit, number: spent.append((unit, number))
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": credits, "model": "test"})
    # The browser disconnects while waiting. There must be only one Generate,
    # even if the recovery attempt fails to find the result.
    def collect(page, expected, req, path, *args, timeout, **kwargs):
        times.append(timeout)
        clock[0] += elapsed
        raise browser.FlowError("outcome_unknown", retry=True)

    limits = {"wait.picture" if kind == "image" else "wait.flow_video": 120, "wait.flow_lookup": 13}
    monkeypatch.setattr(provider, "time", SimpleNamespace(time=lambda: clock[0], sleep=lambda _: None))
    monkeypatch.setattr(provider, "const", limits.__getitem__)
    monkeypatch.setattr(editor, "collect", collect)
    req = REQ if kind == "image" else editor.MediaRequest("video", "offline", "omni", "16:9", "720p", seconds=8)
    with pytest.raises(Problem, match="无法确认.*outcome_unknown"):
        provider.generate(workflow, req, "one")
    assert times == [120, second]
    assert spent == ([("flowCredits", credits)] if credits else [])
    assert flow_draws.submitted == 1


@pytest.mark.parametrize("in_a_run", [True, False])
@pytest.mark.parametrize("since", ["another account", "a reference is left in the project", "the project was deleted"])
def test_a_try_that_submitted_nothing_does_not_bind_the_next_one(store, workflow, flow_draws, monkeypatch, since, in_a_run):
    ctx = workflow if in_a_run else Outside(store)
    account, cards, opened = ["identity1"], {}, []

    def open_project(home, existing, *, save, begin):
        if existing and since == "the project was deleted":
            raise browser.FlowError("project_changed")
        opened.append(existing or f"https://flow.google.com/project/abc-{len(opened):08d}")
        return SimpleNamespace(url=opened[-1])

    def prepare(page, req, log):
        cards[page.url] = ["the uploaded reference"]
        if len(opened) == 1:
            raise browser.FlowError("generate_disabled")
        return {"credits": 0, "model": "nano-banana-3"}

    monkeypatch.setattr(browser, "account_fingerprint", lambda page: account[0])
    monkeypatch.setattr(editor, "open_project", open_project)
    monkeypatch.setattr(editor, "prepare", prepare)
    if since == "a reference is left in the project":
        monkeypatch.setattr(editor, "media", lambda page, kind: cards.get(page.url, []))
    with pytest.raises(Problem, match="generate_disabled"):
        provider.generate(ctx, REQ, "form0")
    if since == "another account":
        account[0] = "identity2"
    assert provider.generate(ctx, REQ, "form0").path.is_file() and flow_draws.submitted == 1


def test_a_retry_with_another_account_draws_there(store, workflow, flow_draws):
    provider.Receipt(workflow, REQ, "form0").set(status="collecting", project=PROJECT, intent=1, account="other",
                                                 selection={"credits": 0, "model": "nano-banana-3"})
    assert provider.generate(workflow, REQ, "form0").path.is_file()
    assert flow_draws.submitted == 1 and not flow_draws.looked


def test_a_retry_without_a_sign_in_draws_nothing_and_keeps_what_was_sent(store, workflow, flow_draws, monkeypatch):
    provider.Receipt(workflow, REQ, "form0").set(status="collecting", project=PROJECT, intent=1, account="identity1",
                                                 selection={"credits": 0, "model": "nano-banana-3"})

    def signed_out(*a, **k):
        raise browser.FlowError("login_required")

    with monkeypatch.context() as patch:
        patch.setattr(browser, "lobby", signed_out)
        with pytest.raises(Problem, match="连接 Google Flow"):
            provider.generate(workflow, REQ, "form0")
    assert provider.generate(workflow, REQ, "form0").path.is_file()
    assert flow_draws.submitted == 0 and len(flow_draws.looked) == 1, "Flow still had it"


def test_outside_a_run_the_same_words_are_another_picture_once_the_first_was_handed_over(store, workflow, flow_draws):
    for number in (1, 2):
        assert provider.generate(Outside(store), REQ, "draft").path.is_file() and flow_draws.submitted == number
    flow_draws.submitted = 0
    for _ in (1, 2):
        assert provider.generate(workflow, REQ, "step").path.is_file() and flow_draws.submitted == 1


def test_a_submitted_picture_is_looked_for_with_the_settings_it_was_made_with(store, workflow, monkeypatch):
    chosen = {"credits": 0, "model": "nano-banana-3", "aspect": "1:1", "resolution": "1K"}
    provider.Receipt(workflow, REQ, "form0").set(status="collecting", project=PROJECT, intent=1, account="identity1", selection=chosen)
    looked = []

    def collect(page, expected, req, path, *a, **k):
        looked.append((req.aspect, req.resolution))
        shutil.copyfile(FIXTURE, path)

    monkeypatch.setattr(editor, "collect", collect)
    monkeypatch.setattr(browser, "session", lambda: contextlib.nullcontext(None))
    now = replace(REQ, model="nano-banana-2.1", aspect="16:9", resolution="max")
    made = provider.Receipt(workflow, now, "form0").execute()
    assert looked == [("1:1", "1K")] and made.details["model"] == "nano-banana-3"


@pytest.mark.parametrize("kind, credits, cap", [("image", 1, None), ("video", 24, None), ("video", 1100, None), ("video", 8, 20)])
def test_a_quote_is_metered_and_only_the_cap_the_user_set_stops_it(store, workflow, monkeypatch, kind, credits, cap):
    # An older version kept a ceiling of zero per item, which denied any price.
    workflow.records.put_setting(config.KEY, {"images": True, "videos": True, "creditLimit": 0})
    request = REQ if kind == "image" else editor.MediaRequest(kind, "offline", "omni", "16:9", "720p", seconds=8)
    spent = []
    workflow.spend = lambda unit, amount: spent.append((unit, amount))
    if cap:
        workflow.policy = lambda: {"spendCap": {"flowCredits": cap}}
        workflow.spent = lambda: {"flowCredits": 14}
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": credits, "model": request.model})

    def click(page, project, mark):
        mark()
        raise InterruptedError("stop before any network activity")

    monkeypatch.setattr(editor, "submit", click)
    receipt = provider.Receipt(workflow, request, "offline-quote")
    if cap:
        with pytest.raises(browser.FlowError, match="over_budget"):
            receipt.run_browser(None)
        assert "intent" not in receipt.read() and spent == []
    else:
        with pytest.raises(InterruptedError):
            receipt.run_browser(None)
        assert spent == [("flowCredits", credits)]
        assert receipt.read()["selection"]["credits"] == credits


def test_flow_jpeg_result_and_reference_without_animation_attribute(store, tmp_path):
    original = tmp_path / "pending.image"
    with Image.open(FIXTURE) as img:
        img.convert("RGB").save(original, format="JPEG")
    details = provider._verify(original, REQ)
    assert details["mime"] == "image/jpeg"
    with Image.open(references.clean_image(store, original)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.size == (details["width"], details["height"])


def test_a_download_must_have_the_size_and_the_shape_asked_for(tmp_path, subtests):
    for tier, size, code in [
        ("4K", (4096, 4096), None), ("2K", (2048, 2048), None), ("1K", (1024, 1024), None),
        ("4K", (2048, 2048), "unexpected_resolution"), ("1K", (256, 256), "unexpected_resolution"), ("1K", (1500, 1000), "unexpected_aspect"),
    ]:
        with subtests.test(tier=tier, size=size):
            path = tmp_path / "x.png"
            Image.new("RGB", size, (90, 90, 90)).save(path)
            request = editor.MediaRequest("image", "x", "nano-banana-3", "1:1", tier)
            if code is None:
                assert provider._verify(path, request)["width"] == size[0]
            else:
                with pytest.raises(browser.FlowError, match=code):
                    provider._verify(path, request)


def test_signing_in_opens_the_channels_and_a_failed_sign_in_does_not(store, monkeypatch):
    def failed(stop, status):
        raise browser.FlowError("login_timeout")

    def sign_in(login) -> config.Preferences:
        monkeypatch.setattr(browser, "login", login)
        config._run_login(store, threading.Event(), True)
        return config.preferences(Store(store.root))

    after = sign_in(failed)
    assert not after.images and not after.videos
    assert config.status(store)["state"] == "login_timeout" and not config.status(store)["configured"]
    after = sign_in(lambda stop, status: "masked")
    assert after.images and after.videos and "creditLimit" not in after.model_dump()
    assert config.status(store)["configured"]
    # Signing in again leaves what the user chose since.
    Records(store).put_setting(config.KEY, config.Preferences(images=False, videos=True, creditLimit=7).model_dump())
    after = sign_in(lambda stop, status: "masked")
    assert not after.images and after.videos and "creditLimit" not in after.model_dump()


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_flow_does_not_open_edge_when_chrome_is_missing(platform, tmp_path, monkeypatch):
    def install(name, command):
        path = tmp_path / f"Applications/{name}.app/Contents/MacOS/{name}" if platform == "darwin" else tmp_path / command
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        path.chmod(0o755)
        return path

    monkeypatch.setattr(installed_browser.sys, "platform", platform)
    monkeypatch.setattr(installed_browser, "Path", lambda p="": tmp_path / str(p).lstrip("/") if str(p) == "/Applications" else Path(p))
    installed_browser.Path.home = lambda: tmp_path / "home"
    monkeypatch.setenv("PATH", str(tmp_path))
    standalone = tmp_path / "standalone"
    def independent(driver=None, *, render):
        assert not render
        if not standalone.is_file():
            raise installed_browser.BrowserMissing
        return standalone

    monkeypatch.setattr(installed_browser, "chromium", independent)
    with pytest.raises(installed_browser.BrowserMissing):
        installed_browser.find()
    with pytest.raises(browser.FlowError, match="browser_missing"):
        browser._browser()
    install("Microsoft Edge", "microsoft-edge")
    with pytest.raises(installed_browser.BrowserMissing):
        installed_browser.find()
    standalone.touch()
    assert installed_browser.find() == ("chromium", standalone)
    chrome = install("Google Chrome", "google-chrome")
    assert installed_browser.find() == ("chrome", chrome)


def test_manual_login_uses_native_browser_until_exit_and_keeps_same_profile(tmp_path, monkeypatch):
    seen = []
    root = tmp_path / "Flow Profile"
    monkeypatch.setattr(browser, "profile_root", lambda: root)
    monkeypatch.setattr(installed_browser, "find", lambda driver: ("chromium", Path("chrome.exe")))
    class Process:
        pid = os.getpid()
        def poll(self):
            assert browser._native_open(root)
            seen.append("closed")
            return 0
    def launch(args, **options):
        destination = urlsplit(args[-1])
        assert args[0] == "chrome.exe" and destination.scheme == "https"
        assert destination.netloc == "accounts.google.com" and destination.path == "/ServiceLogin"
        assert parse_qs(destination.query) == {"continue": [browser.FLOW_HOME]}
        assert "--user-data-dir=" + str(root / "chromium") in args
        assert not any(any(flag in a for flag in ("automation", "remote-debugging", "headless")) for a in args)
        assert not options.get("shell")
        seen.append("native")
        return Process()
    @contextlib.contextmanager
    def reopen():
        assert seen == ["native", "login_window", "closed", "reopening"]
        assert not browser._native_open(root) and (root / "chromium").is_dir()
        yield object()
    monkeypatch.setattr(browser.subprocess, "Popen", launch)
    monkeypatch.setattr(browser, "session", reopen)
    monkeypatch.setattr(browser, "lobby", lambda *a, **kw: object())
    monkeypatch.setattr(browser, "account_fingerprint", lambda page: "verified")
    assert browser.login(None, seen.append) == "verified"


def test_restart_never_opens_another_window_or_reads_login_storage(store, tmp_path, monkeypatch):
    marker = tmp_path / "login.pid"
    marker.write_text(str(os.getpid()), encoding="ascii")
    monkeypatch.setattr(browser.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected new browser"))
    stop = threading.Event()
    stop.set()
    with pytest.raises(browser.FlowError, match="login_window"):
        browser._sign_in(tmp_path, stop, None, True)
    assert marker.is_file()
    marker.unlink()
    browser._sign_in(tmp_path, None, None, True)
    calls = []
    monkeypatch.setattr(config, "connect", lambda s, **kw: calls.append(kw))
    config.resume_login(store)
    assert not calls
    config._write_login(Records(store), "login_window")
    config.resume_login(store)
    assert calls == [{"interactive": True, "resume": True}]


def test_a_stated_generation_failure_is_told_and_the_next_try_submits_again(store, workflow, flow_draws, monkeypatch):
    def refused(page, expected, req, path, *a, **k):
        raise browser.FlowError("generation_failed")

    monkeypatch.setattr(editor, "collect", refused)
    for number in (1, 2):
        with pytest.raises(Problem, match="明确表示生成失败"):
            provider.generate(workflow, REQ, "form0")
        assert flow_draws.submitted == number


def test_a_full_disk_is_not_called_an_unusable_picture(store, monkeypatch):
    def full(path, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(references, "archive_once", full)
    with pytest.raises(OSError, match="No space left"):
        references.clean_image(store, FIXTURE, **references.GENERATED)
    channel(monkeypatch, [FIXTURE])
    with pytest.raises(OSError, match="No space left"):
        pictures.draw(Outside(store), "a crack", task="one")


def test_a_project_that_was_never_created_is_opened_again(store, workflow, monkeypatch):
    provider.Receipt(workflow, REQ, "form0").set(status="opening_project", account="identity1")
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": 0, "model": "nano-banana-3"})
    monkeypatch.setattr(editor, "submit", lambda page, expected, mark: mark())
    monkeypatch.setattr(editor, "collect", lambda page, expected, req, path, *a, **k: shutil.copyfile(FIXTURE, path))
    receipt = provider.Receipt(workflow, REQ, "form0")
    receipt.read()
    assert receipt.run_browser(None).details["width"] == 1024


class Node:
    def __init__(self, text, editor=False):
        self.text, self.editor = text, editor

    def is_visible(self):
        return True

    def evaluate(self, script):
        return self.editor

    def inner_text(self):
        return self.text


def test_only_messages_of_the_platform_count_as_a_refusal(subtests):
    for nodes, blocked in [
        ([Node("light partly blocked by the column", editor=True)], False),
        ([Node("Light partly blocked by the column")], False),
        ([Node("light partly blocked by…")], False),
        ([Node("Prompt: light partly blocked by the column")], False),
        ([Node("This request was blocked by our policy")], True),
        ([Node("light partly blocked by the column"), Node("This request was blocked by our policy")], True),
    ]:
        with subtests.test(nodes=[(n.text, n.editor) for n in nodes]):
            page = SimpleNamespace(url=PROJECT, get_by_text=lambda pattern: SimpleNamespace(
                all=lambda: [n for n in nodes if pattern.search(n.text)]))
            prompt = "light partly blocked by the column"
            if blocked:
                with pytest.raises(browser.FlowError, match="platform_restricted"):
                    editor._guard(page, PROJECT, prompt)
            else:
                editor._guard(page, PROJECT, prompt)


def test_login_pid_marker_detects_pid_reuse_and_cleans_stale_file(tmp_path, monkeypatch):
    marker = tmp_path / "login.pid"
    pid = os.getpid()
    real_stamp = browser._process_start_time(pid)

    # Legacy plain-PID marker still resolves as open while process is alive.
    marker.write_text(str(pid), encoding="ascii")
    assert browser._native_open(tmp_path) is True

    # Stamped marker matches the live process.
    if real_stamp is not None:
        marker.write_text(f"{pid}:{real_stamp}", encoding="ascii")
        assert browser._native_open(tmp_path) is True
        # Counterexample: same live PID but different creation stamp -> PID reused; clean stale marker.
        marker.write_text(f"{pid}:{real_stamp + 1}", encoding="ascii")
        assert browser._native_open(tmp_path) is False
        assert not marker.exists()

    # Simulated dead PID cleans stale marker.
    marker.write_text("999999:12345", encoding="ascii")
    monkeypatch.setattr(browser, "_alive", lambda p: False)
    assert browser._native_open(tmp_path) is False
    assert not marker.exists()


def test_prune_standalone_receipts_keeps_the_recent_ones(store):
    records = Records(store)
    records.put_setting(config.KEY, config.Preferences().model_dump())

    now, day = 1_800_000_000.0, 86400

    def folder(key: str) -> Path:
        return store.root / "generated_media" / "google_flow" / key.split(":")[1]

    def add(letter: str, status: str, age: float) -> str:
        key = "google-flow:" + letter * 64
        records.put_setting(key, {"status": status, "updatedAt": now - age, **({} if status == "ready" else {"intent": now - age})})
        folder(key).mkdir(parents=True)
        (folder(key) / "source.image").write_bytes(b"data")
        return key

    recent = add("b", "ready", 60)
    # Nobody comes back for a request of last month either.
    gone = [add("a", "ready", 10 * day), add("c", "ready", 120), add("e", "intent", 30 * day)]
    assert provider.prune_standalone_receipts(store, max_age_seconds=7 * day, keep_latest=1, now=now) == 3
    for key in gone:
        assert records.get_setting(key) is None and not folder(key).exists()
    assert records.get_setting(recent)["status"] == "ready" and (folder(recent) / "source.image").is_file()
    assert records.get_setting(config.KEY) is not None


def test_the_report_for_support_holds_no_account(store):
    records = Records(store)
    config._write_login(records, "ready", "person@example.test")
    records.put_setting(config.KEY, config.Preferences(imageSource="missing_channel").model_dump())
    report = diagnose_flow.collect_report(store, live=False)
    assert report["routing"]["nobodyDraws"] == "MEDIA_SOURCE"
    assert "person@example.test" not in json.dumps(report, ensure_ascii=False, default=str)
