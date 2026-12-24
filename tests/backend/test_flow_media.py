"""Offline contracts only. No live prompts, browsers or provider requests in this suite."""

from __future__ import annotations

import contextlib
import errno
import shutil
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from core_daemon import installed_browser, references
from core_daemon.ai import channels, pictures
from core_daemon.ai.flow import browser, config, editor, provider
from core_daemon.ai.work import Helper, Outside
from core_daemon.store import Problem, Store
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.records import Records

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "build" / "icon.png"
CODEX = Helper("program", "codex", "Codex")
PROJECT = "https://flow.google.com/project/abc-12345678"
REQ = editor.MediaRequest("image", "offline contract", "auto", "1:1", "1K")


@pytest.mark.parametrize("tag, alt, expected", [
    ("IMG", "生成的视频缩略图", "video"),
    ("IMG", "Generated video thumbnail", "video"),
    ("VIDEO", "", "video"),
    ("IMG", "显示用户图片的图块", "image"),
    ("IMG", "Generated image", "image"),
])
def test_card_kind_survives_the_video_player_swap(tag, alt, expected):
    assert editor._kind(tag, alt) == expected


@pytest.mark.parametrize("name,size,choose", [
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
])
def test_downloads_choose_only_the_native_size(name, size, choose):
    assert editor._native_option(name, size) is choose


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


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.mark.parametrize(
    "label, expected",
    [
        ("0 个点数", 0),
        ("6 credits", 6),
        (" 1,240 AI credits ", 1240),
        ("0 點數", 0),
    ],
)
def test_quote(label, expected):
    assert editor.quote(label) == expected


@pytest.mark.parametrize(
    "label",
    [
        "",
        "free",
        "-1 credits",
        "4.5 credits",
        "2 credits per clip",
        "10+ credits",
        "4,8 credits",
        "8 credits 2x",
        "20 credits → 0",
    ],
)
def test_rejects_missing_or_ambiguous_quotes(label):
    with pytest.raises(browser.FlowError, match="quote_unknown"):
        editor.quote(label)


@pytest.mark.parametrize(
    "url",
    [
        "https://flow.google.com.example.org/project/abcdefgh",
        "https://evil.test@flow.google.com/project/abcdefgh",
        "http://flow.google.com/project/abcdefgh",
        "https://flow.google.com:4000/project/abcdefgh",
        "https://labs.google/project/abcdefgh",
        "https://flow.google.com/project/../../../",
        "https://flow.google.com/project/abcdefgh/edit",
    ],
)
def test_rejects_untrusted_or_ambiguous_projects(url):
    with pytest.raises(browser.FlowError):
        editor.project_url(url)


@pytest.mark.parametrize("kind", ["image", "video"])
def test_direct_mode_role_pattern_escapes_browser_selector_delimiter(kind, monkeypatch):
    actions = []
    def option(role, *, name):
        assert role == "option" and name.pattern.startswith(r"^\/")
        assert name.search("/"+kind+" description")
        assert not name.search("/"+kind+"other")
        return SimpleNamespace(click=lambda: actions.append("choose"))
    field = SimpleNamespace(fill=lambda v: None, press=lambda v: actions.append(v))
    page = SimpleNamespace(locator=lambda _:field, get_by_role=option)
    monkeypatch.setattr(editor, "button", lambda *args:None)
    monkeypatch.setattr(editor, "_button", lambda *args:None)
    monkeypatch.setattr(editor, "_show", lambda _p, locator, _code:locator)
    editor._enter_command(page, kind)
    assert actions == ["/","choose"]


def test_project_identity_strips_query():
    assert editor.project_url(PROJECT + "?share=none#hash") == PROJECT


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
    assert channels.get_active_image_config(reopened)["protocol"] == "google_flow"
    assert channels.get_image_generation_info(reopened) == {"configured": True, "providerName": "Google Flow"}
    assert not config.preferences(reopened).videos


def test_image_channel_precedes_agent_image_capability(store, monkeypatch):
    from core_daemon import media
    from core_daemon.ai import channels, programs
    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: ("codex", "codex.exe"))
    monkeypatch.setattr(channels, "get_active_image_config", lambda store: None)
    assert media.image_route(store) == "codex_image"
    for protocol in ("mcp_image", "openai_image", "gemini_image", "google_flow"):
        monkeypatch.setattr(channels, "get_active_image_config", lambda store: {
            "id": "google_flow" if protocol == "google_flow" else "mine", "name": "", "model": "", "protocol": protocol})
        expected = "google_flow" if protocol == "google_flow" else "image_channel"
        assert media.image_route(store) == expected


def test_supplied_state_and_paths_are_not_authoritative(store, monkeypatch):
    from core_daemon.ai import programs
    monkeypatch.setattr(programs, "resolve_cli", lambda store: ("other", "/unused"))
    raw = {"prompt": "brief"}
    for field, value in {"passed": True, "critic": {"score": 100}, "pictures": [str(FIXTURE)], "mediaChannel": "google_flow",
                         "delivered": {"path": "bogus"}, "rounds": 99}.items():
        with pytest.raises(Problem, match=field):
            vfx.prepare(store, {**raw, field: value})
    prepared = vfx.prepare(store, raw)
    assert prepared["pictures"] == []
    with pytest.raises(Problem):
        references.workshop_images(store, [{"path": str(FIXTURE)}])
    target = store.exports / "agent_attachments" / "reference.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURE, target)
    prepared = vfx.prepare(store, dict(raw, attachments=[{"path": str(target)}]))
    saved = Path(prepared["pictures"][0]["path"])
    assert saved.is_file() and saved.parent == store.root / "workflow_inputs" / "images"
    target.write_bytes(b"not an image")
    with pytest.raises(Problem):
        references.workshop_images(store, [{"path": str(target)}])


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
    assert flow_draws.looked == [provider.LOOK_S], "a request of long ago is not waited for as long as a new one"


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


@pytest.mark.parametrize("kind,credits", [("image", 1), ("video", 24), ("video", 1100)])
def test_explicit_flow_quote_is_metered_without_an_implicit_ceiling(store, workflow, monkeypatch, kind, credits):
    # A migrated zero used to deny any positive quote. There is no per-item
    # ceiling, even for an amount above the old form's numeric maximum.
    workflow.records.put_setting(config.KEY, {"images": True, "videos": True, "creditLimit": 0})
    request = REQ if kind == "image" else editor.MediaRequest(kind, "offline", "omni", "16:9", "720p", seconds=8)
    spent = []
    workflow.spend = lambda unit, amount: spent.append((unit, amount))
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": credits, "model": request.model})

    def fake_click(page, project, mark):
        mark()
        raise InterruptedError("stop before any network activity")

    monkeypatch.setattr(editor, "submit", fake_click)
    receipt = provider.Receipt(workflow, request, "offline-quote")
    with pytest.raises(InterruptedError):
        receipt.run_browser(None)
    assert spent == [("flowCredits", credits)]
    assert receipt.read()["selection"]["credits"] == credits


def test_blocks_over_cap_before_click(store, workflow, monkeypatch):
    workflow.policy = lambda: {"spendCap": {"flowCredits": 20}}
    workflow.spent = lambda: {"flowCredits": 14}
    req = editor.MediaRequest("video", "offline", "omni", "16:9", "720p", seconds=8)
    monkeypatch.setattr(editor, "prepare", lambda *a: {"credits": 8, "model": "omni"})
    monkeypatch.setattr(editor, "submit", lambda *a: pytest.fail("over cap"))
    receipt = provider.Receipt(workflow, req, "video")
    with pytest.raises(browser.FlowError, match="over_budget"):
        receipt.run_browser(None)
    assert "intent" not in receipt.read()


def test_flow_jpeg_result_and_reference_without_animation_attribute(store, tmp_path):
    from PIL import Image

    original = tmp_path / "pending.image"
    with Image.open(FIXTURE) as img:
        img.convert("RGB").save(original, format="JPEG")
    details = provider._verify(original, REQ)
    assert details["mime"] == "image/jpeg"
    with Image.open(references.clean_image(store, original)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.size == (details["width"], details["height"])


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


def test_refuses_thumbnail_and_wrong_aspect():
    with pytest.raises(browser.FlowError, match="unexpected_resolution"):
        provider._verify(ROOT / "public" / "icon.png", REQ)
    with pytest.raises(browser.FlowError, match="unexpected_aspect"):
        provider._verify(FIXTURE, editor.MediaRequest("image", "", "auto", "3:2", "1K"))


def test_first_interactive_sign_in_keeps_channels_without_a_clip_ceiling(store, monkeypatch):
    import threading

    monkeypatch.setattr(browser, "login", lambda stop, status: "masked")
    config._run_login(store, threading.Event(), True)
    reopened = Store(store.root)
    prefs = config.preferences(reopened)
    assert prefs.images and prefs.videos and "creditLimit" not in prefs.model_dump()
    assert config.status(reopened)["configured"]
    Records(reopened).put_setting(config.KEY, config.Preferences(images=False, videos=True, creditLimit=7).model_dump())
    config._run_login(store, threading.Event(), True)
    assert not config.preferences(reopened).images
    assert "creditLimit" not in config.preferences(reopened).model_dump()


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_edge_is_used_where_there_is_no_chrome(platform, tmp_path, monkeypatch):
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
    with pytest.raises(installed_browser.BrowserMissing):
        installed_browser.find()
    with pytest.raises(browser.FlowError, match="browser_missing"):
        browser._browser()
    edge = install("Microsoft Edge", "microsoft-edge")
    assert installed_browser.find() == ("msedge", edge)
    chrome = install("Google Chrome", "google-chrome")
    assert installed_browser.find() == ("chrome", chrome)


def test_manual_login_uses_native_browser_until_exit_and_keeps_same_profile(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import os

    seen = []
    root = tmp_path / "Flow Profile"
    monkeypatch.setattr(browser, "profile_root", lambda: root)
    monkeypatch.setattr(installed_browser, "find", lambda: ("msedge", Path("msedge.exe")))
    class Process:
        pid = os.getpid()
        def poll(self):
            assert browser._native_open(root)
            seen.append("closed")
            return 0
    def launch(args, **options):
        from urllib.parse import parse_qs, urlsplit
        destination = urlsplit(args[-1])
        assert args[0] == "msedge.exe" and destination.scheme == "https"
        assert destination.netloc == "accounts.google.com" and destination.path == "/ServiceLogin"
        assert parse_qs(destination.query) == {"continue": [browser.FLOW_HOME]}
        assert "--user-data-dir=" + str(root / "msedge") in args
        assert not any(any(flag in a for flag in ("automation", "remote-debugging", "headless")) for a in args)
        assert not options.get("shell")
        seen.append("native")
        return Process()
    @contextmanager
    def reopen():
        assert seen == ["native", "login_window", "closed", "reopening"]
        assert not browser._native_open(root) and (root / "msedge").is_dir()
        yield object()
    monkeypatch.setattr(browser.subprocess, "Popen", launch)
    monkeypatch.setattr(browser, "session", reopen)
    monkeypatch.setattr(browser, "lobby", lambda *a, **kw: object())
    monkeypatch.setattr(browser, "account_fingerprint", lambda page: "verified")
    assert browser.login(None, seen.append) == "verified"


def test_restart_never_opens_another_window_or_reads_login_storage(store, tmp_path, monkeypatch):
    import os
    import threading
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


def test_failed_login_does_not_change_global_channels(store, monkeypatch):
    def failed(stop, status):
        raise browser.FlowError("login_timeout")

    monkeypatch.setattr(browser, "login", failed)
    config._run_login(store, threading.Event(), True)
    assert not config.preferences(store).images and not config.preferences(store).videos
    assert config.status(store)["state"] == "login_timeout"
    assert not config.status(store)["configured"]


def test_a_stated_generation_failure_is_told_and_the_next_try_submits_again(store, workflow, flow_draws, monkeypatch):
    def refused(page, expected, req, path, *a, **k):
        raise browser.FlowError("generation_failed")

    monkeypatch.setattr(editor, "collect", refused)
    for number in (1, 2):
        with pytest.raises(Problem, match="明确表示生成失败"):
            provider.generate(workflow, REQ, "form0")
        assert flow_draws.submitted == number


@pytest.fixture
def codex_session(workflow, tmp_path, monkeypatch):
    """Runs a stand-in for Codex that prints `events`, leaves `picture` and ends with the code `ending`. Returns its calls."""
    from core_daemon.ai import codex_picture as codex

    thread = "0199a213-81c0-7800-8aa1-bbab2a035a53"
    script, runs, home = tmp_path / "codex.py", tmp_path / "runs", tmp_path / "home"
    (home / "generated_images" / thread).mkdir(parents=True)
    runs.write_text("")
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setattr(codex.programs, "_which_cli", {"codex": str(script)}.get)
    monkeypatch.setattr(codex.commands, "wrap_executable", lambda program, args: [sys.executable, program, *args])

    def set_up(events, picture=None, ending="sys.exit(0)"):
        events = [{"type": "thread.started", "thread_id": thread}, *events]
        script.write_text(f"""import json, os, pathlib, sys
sys.stdin.read()
open({str(runs)!r}, "a").write("x")
if {picture!r} is not None:
    pathlib.Path({str(home / "generated_images" / thread / "drawn.png")!r}).write_bytes({picture!r})
for event in {events!r}:
    print(json.dumps(event), flush=True)
{ending}
""", encoding="utf-8")
        return runs

    return set_up


DREW = {"type": "item.completed", "item": {"id": "i", "type": "image_generation"}}
ENDED = {"type": "turn.completed"}


@pytest.mark.parametrize("events, picture, ending", [
    ([], None, "sys.exit(1)"),  # no login, no quota
    ([DREW], None, "sys.exit(1)"),
    ([], None, "os.kill(os.getpid(), 9)"),
    ([ENDED], None, "sys.exit(0)"),  # it answered without a picture
    ([DREW, ENDED], None, "sys.exit(0)"),
    ([DREW, ENDED], b"cut off", "sys.exit(0)"),
])
def test_a_retry_asks_codex_again_however_its_last_session_ended(workflow, tmp_path, codex_session, events, picture, ending):
    workflow.new_dir = lambda: tmp_path
    runs = codex_session(events, picture, ending)
    for number in (1, 2):
        with pytest.raises(Problem) as failed:
            pictures.drawn_by(workflow, CODEX, "a crack", (), "one")
        assert failed.value.code == ("ANSWER_REFUSED" if picture else "CODEX_VFX_IMAGE") and len(runs.read_text()) == number
    codex_session([DREW, ENDED], FIXTURE.read_bytes())
    assert pictures.drawn_by(workflow, CODEX, "a crack", (), "one").path.is_file()


def test_a_picture_of_codex_that_takes_too_long(workflow, codex_session):
    from core_daemon.ai import codex_picture, net

    codex_session([], None, "__import__('time').sleep(60)")
    with pytest.raises(net.TimeUp) as late:
        codex_picture.picture(workflow, "a crack", (), 1)
    assert late.value.code == "CODEX_VFX_IMAGE" and "超时" in str(late.value)


def test_a_full_disk_is_not_called_an_unusable_picture(workflow, tmp_path, codex_session, monkeypatch):
    workflow.new_dir = lambda: tmp_path
    codex_session([DREW, ENDED], FIXTURE.read_bytes())

    def full(path, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(references, "archive_once", full)
    with pytest.raises(OSError, match="No space left"):
        pictures.drawn_by(workflow, CODEX, "a crack", (), "one")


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


@pytest.mark.parametrize("nodes,blocked", [
    ([Node("light partly blocked by the column", editor=True)], False),
    ([Node("Light partly blocked by the column")], False),
    ([Node("light partly blocked by…")], False),
    ([Node("Prompt: light partly blocked by the column")], False),
    ([Node("This request was blocked by our policy")], True),
    ([Node("light partly blocked by the column"), Node("This request was blocked by our policy")], True),
])
def test_only_messages_of_the_platform_count_as_a_refusal(nodes, blocked):
    page = SimpleNamespace(url=PROJECT, get_by_text=lambda pattern: SimpleNamespace(
        all=lambda: [n for n in nodes if pattern.search(n.text)]))
    prompt = "light partly blocked by the column"
    if blocked:
        with pytest.raises(browser.FlowError, match="platform_restricted"):
            editor._guard(page, PROJECT, prompt)
    else:
        editor._guard(page, PROJECT, prompt)


def test_login_pid_marker_detects_pid_reuse_and_cleans_stale_file(tmp_path, monkeypatch):
    import os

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

    now = 1_800_000_000.0
    old_ready = "google-flow:" + "a" * 64
    recent_ready = "google-flow:" + "b" * 64
    excess_ready = "google-flow:" + "c" * 64
    old_intent = "google-flow:" + "e" * 64

    for key, payload in (
        (old_ready, {"status": "ready", "updatedAt": now - 10 * 86400}),
        (recent_ready, {"status": "ready", "updatedAt": now - 60}),
        (excess_ready, {"status": "ready", "updatedAt": now - 120}),
        (old_intent, {"status": "intent", "intent": now - 30 * 86400, "updatedAt": now - 30 * 86400}),
    ):
        records.put_setting(key, payload)
        folder = store.root / "generated_media" / "google_flow" / key.split(":")[1]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "source.image").write_bytes(b"data")

    removed = provider.prune_standalone_receipts(store, max_age_seconds=7 * 86400, keep_latest=1, now=now)
    assert removed == 3
    assert records.get_setting(old_ready) is None
    assert records.get_setting(excess_ready) is None
    assert not (store.root / "generated_media" / "google_flow" / ("a" * 64)).exists()
    assert not (store.root / "generated_media" / "google_flow" / ("c" * 64)).exists()
    assert records.get_setting(old_intent) is None, "nobody comes back for a request of last month"
    # The newest receipt and unrelated settings are untouched.
    assert records.get_setting(recent_ready)["status"] == "ready"
    assert (store.root / "generated_media" / "google_flow" / ("b" * 64) / "source.image").is_file()
    assert records.get_setting(config.KEY) is not None


def test_diagnose_flow_offline_report_has_no_secrets(store):
    import scripts.diagnose_flow as diag

    report = diag.collect_report(store, live=False)
    assert "browser" in report and "playwright" in report and "routing" in report
    assert report["routing"]["imageSource"] == "auto"
    assert report["routing"]["imageSourceError"] is None
    assert report["playwright"]["ok"] is True

    # Missing explicit BYOK provider is reported cleanly instead of crashing diagnostics.
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="missing_byok").model_dump())
    degraded = diag.collect_report(store, live=False)
    assert degraded["routing"]["activeImageProvider"] is None
    assert degraded["routing"]["imageSourceError"] == "MEDIA_SOURCE"


@pytest.mark.parametrize("chosen,size,model,resolution", [
    ("auto", "2048x2048", "nano-banana-3", "max"),
    ("nano-banana-3", "2048x2048", "nano-banana-3", "max"),
    ("nano-banana-2.1", "2048x2048", "nano-banana-2.1", "1K"),
    ("auto", "1024x1024", "auto", "1K"),
])
def test_a_large_picture_asks_flow_for_its_highest_tier_on_the_model_that_has_it(monkeypatch, tmp_path, chosen, size, model, resolution):
    sent = []
    monkeypatch.setattr(provider, "preferences", lambda store: config.Preferences(images=True, imageModel=chosen))
    monkeypatch.setattr(provider, "generate", lambda ctx, req, task: sent.append(req) or "art")
    assert provider.image(Outside(Store(tmp_path)), "a lantern", size=size, task="") == "art"
    assert (sent[0].model, sent[0].resolution) == (model, resolution)


class _Option:
    def __init__(self, label, visible=True):
        self.label, self.visible = label, visible

    def get_attribute(self, name):
        return self.label if name == "aria-label" else None

    def inner_text(self):
        return self.label

    def is_visible(self):
        return self.visible


def test_the_highest_native_tier_is_chosen_and_upscales_are_not_native():
    def options(*labels):
        return SimpleNamespace(all=lambda: [_Option(x) if isinstance(x, str) else x for x in labels])

    assert editor._highest_tier(options("1K", "2K", "4K")) == "4K"
    assert editor._highest_tier(options("1K", "2K", "4K Upscale")) == "2K"
    assert editor._highest_tier(options("1K", _Option("4K", visible=False), "2K")) == "2K"
    assert editor._highest_tier(options("720p")) is None


@pytest.mark.parametrize("tier,side,ok", [("4K", 4096, True), ("4K", 2048, False), ("2K", 2048, True), ("1K", 1024, True)])
def test_a_download_must_reach_its_tier(tmp_path, tier, side, ok):
    from PIL import Image

    path = tmp_path / "x.png"
    Image.new("RGB", (side, side), (90, 90, 90)).save(path)
    req = editor.MediaRequest("image", "x", "nano-banana-3", "1:1", tier)
    if ok:
        assert provider._verify(path, req)["width"] == side
    else:
        with pytest.raises(editor.FlowError):
            provider._verify(path, req)


def test_a_generated_picture_keeps_its_size_but_a_reference_is_reduced(tmp_path):
    from PIL import Image

    big = tmp_path / "big.png"
    Image.new("RGB", (4096, 4096), (10, 120, 200)).save(big)
    store = Store(tmp_path / "store")
    with Image.open(references.clean_image(store, big, **references.GENERATED)) as kept:
        assert kept.size == (4096, 4096)
    with Image.open(references.clean_image(store, big)) as reduced:
        assert reduced.size == (2048, 2048)

