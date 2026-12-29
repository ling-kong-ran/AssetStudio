"""Adapter for Flow's project editor. Only actions exposed by the page are used.

Every request uses a dedicated empty project. Pin that project *before* the
single Generate click. An uncertain click is only followed by read-only result
collection. Never replace a failed download with a thumbnail or screenshot.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlsplit

from ...i18n import tr
from .browser import FLOW_HOME, FlowError, button, first_visible, flow_page

MODELS = {
    "nano-banana-3": r"Nano\s*Banana\s*3\b",
    "nano-banana-2.1": r"Nano\s*Banana\s*2\.1\b",
    "nano-banana-2-lite": r"Nano\s*Banana\s*2\s*Lite\b",
    "veo-3.1-lite": r"Veo\s*3\.1\s*[-–—]?\s*Lite\b",
    "omni": r"(?:Gemini\s+)?Omni(?:\s*1\.2\s*Flash)?\b",
}
PROJECT = re.compile(r"^/(?:fx/(?:[a-zA-Z-]+/)?tools/flow/)?project/[a-zA-Z0-9_-]{8,110}/?$")
PROJECTS = re.compile(r"^(?:项目|專案|Projects)$", re.IGNORECASE)
SUBMIT = re.compile(r"^(?:开始生成|開始生成|Generate|Start generating|Create)$", re.IGNORECASE)
CONFIG = re.compile(
    r"^(?:设置触发器|設定觸發條件|Settings trigger|Generation settings|Model settings)$", re.IGNORECASE
)
FAMILY = re.compile(
    r"^(?:选择模型系列|選取模型系列|Select model family|Choose model family|Select model)$", re.IGNORECASE
)
CREDIT = re.compile(r"^\s*(\d[\d,]*)\s*(?:个点数|點數|点数|积分|(?:AI\s*)?credits?)\s*$", re.IGNORECASE)
EDITOR = '[role="textbox"][contenteditable="true"]'
ATTACH = re.compile(
    r"在提示框中添加素材|新增素材|Add (?:media|ingredients|assets) to (?:the )?prompt", re.IGNORECASE
)
UPLOAD = re.compile(r"^(上传媒体|上傳媒體|Upload media|Upload)$", re.IGNORECASE)
DOWNLOAD = re.compile(r"^(?:download\s*)?(?:下载|下載|Download)(?:$| )", re.IGNORECASE)
MORE = re.compile(r"^(?:更多(?:选项|操作)?|更多選項|More(?: options| actions)?|more_vert)$", re.IGNORECASE)
SKIP = re.compile(r"^(跳过|略過|Skip)$", re.IGNORECASE)
REMOVE = re.compile(r"^(?:移除命令|Remove command)$", re.IGNORECASE)
DENIAL = re.compile(
    r"违反.*政策|内容.*已被屏蔽|违反.*准则|violates our|policy violation|blocked by|not allowed|unusual activity|异常活动",
    re.IGNORECASE,
)
FAILED = re.compile(
    r"生成失败|未能生成|Generation failed|Failed to generate|Couldn't generate", re.IGNORECASE
)


@dataclass(frozen=True)
class MediaRequest:
    kind: Literal["image", "video"]
    prompt: str
    model: str
    aspect: str
    resolution: str
    seconds: int = 0
    references: tuple[Path, ...] = ()


def quote(text: str) -> int:
    match = CREDIT.fullmatch(text.replace("\u00a0", " "))
    if not match or not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)", match[1]):
        raise FlowError("quote_unknown")
    return int(match[1].replace(",", ""))


def project_url(url: str) -> str:
    split = urlsplit(url)
    if not flow_page(url) or not PROJECT.fullmatch(split.path):
        raise FlowError("project_identity_missing")
    return f"https://{split.hostname}{split.path}"


def _show(page, locator, code: str, timeout=12.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        target = first_visible(locator)
        if target is not None:
            return target
        page.wait_for_timeout(220)
    raise FlowError(code)


def _button(page, name, code="layout_unknown", timeout=9.0):
    return _show(page, page.get_by_role("button", name=name), code, timeout)


def _notice(page, pattern: re.Pattern, prompt: str = ""):
    """A visible platform message. The page repeats our own prompt in the editor and on result cards; its words
    are not a message."""
    own = " ".join(prompt.split()).casefold()
    for node in page.get_by_text(pattern).all():
        if not node.is_visible() or node.evaluate(
            "e => !!e.closest('[contenteditable=true],[role=textbox],textarea,input')"
        ):
            continue
        text = " ".join(node.inner_text().split()).casefold()
        if own and (text.rstrip(".… ") in own or not pattern.search(text.replace(own, " "))):
            continue
        return node
    return None


def _guard(page, expected: str, prompt: str = ""):
    if project_url(page.url) != expected:
        raise FlowError("project_changed")
    if _notice(page, DENIAL, prompt):
        raise FlowError("platform_restricted")


def _dismiss_tour(page):
    skip = button(page, SKIP)
    if skip is not None:
        skip.click()
        page.wait_for_timeout(250)
        return True
    return False


def _settings_click(page, control):
    """A first-use tour may mount only after entering a media mode or opening settings.

    Retry just a blocked *preflight*, never a click whose result is uncertain.
    Other dialogs (including consent) must continue to block the action.
    """
    from playwright.sync_api import TimeoutError as BrowserTimeout

    _dismiss_tour(page)
    try:
        control.click(trial=True)
    except BrowserTimeout:
        if not _dismiss_tour(page):
            raise
    control.click()


def _projects(page):
    """Visible project links only, normalized to trusted project roots."""
    urls = set()
    for link in page.locator('a[href*="/project/"]:visible').all():
        try:
            urls.add(project_url(urljoin(page.url, link.get_attribute("href") or "")))
        except FlowError:
            continue
    return urls


def _editor_ready(page, url, save):
    # Save the remote identity *before* waiting for React or handling a first-use tour.
    if save:
        save(url)
    _show(page, page.locator(EDITOR), "editor_missing", 35.0)
    page.wait_for_timeout(650)
    _dismiss_tour(page)
    if project_url(page.url) != url:
        raise FlowError("project_changed")
    return page


def open_project(home, existing: str | None, *, save=None, begin=None):
    if existing:
        expected = project_url(existing)
        home.goto(expected, wait_until="domcontentloaded", timeout=45000)
        return _editor_ready(home, expected, None)

    tab = first_visible(home.get_by_role("tab", name=PROJECTS))
    if tab is not None and tab.get_attribute("aria-selected") != "true":
        tab.click()
    create = _button(
        home, re.compile(r"^(?:新建项目|新增專案|New project|Create project)$", re.IGNORECASE),
        "project_create_missing", 25.0,
    )
    home.wait_for_timeout(850)
    prior = _projects(home)
    origin_pages = set(home.context.pages) - {home}
    if begin:
        begin()
    create.click()
    started = time.monotonic()
    refreshed = False
    while time.monotonic() - started < 45.0:
        # The site may open a new tab, navigate the current one, or just insert
        # a project card. Never assume the last tab belongs to this request.
        for page in home.context.pages:
            if page in origin_pages or page.is_closed() or not flow_page(page.url) or not PROJECT.fullmatch(urlsplit(page.url).path):
                continue
            url = project_url(page.url)
            if url not in prior:
                return _editor_ready(page, url, save)
        if not home.is_closed() and flow_page(home.url):
            if first_visible(home.get_by_text(DENIAL)):
                raise FlowError("platform_restricted")
            added = _projects(home) - prior
            if len(added) > 1:
                raise FlowError("ambiguous_project")
            if added:
                url = added.pop()
                if save:
                    save(url)
                home.goto(url, wait_until="domcontentloaded", timeout=45000)
                return _editor_ready(home, url, None)
            # Some Flow releases create a project but don't navigate. Refresh
            # the grid once to find its new link without clicking Create twice.
            if not refreshed and time.monotonic() - started > 12:
                refreshed = True
                home.goto(FLOW_HOME, wait_until="domcontentloaded", timeout=45000)
        if home.is_closed():
            raise FlowError("project_closed")
        home.wait_for_timeout(360)
    raise FlowError("project_not_ready")


def _radio(page, label: str):
    choice = _show(
        page,
        page.get_by_role("radio", name=re.compile("^" + re.escape(label) + r"(?:\s|$)", re.IGNORECASE)),
        "option_unavailable",
        6.0,
    )
    if choice.get_attribute("aria-checked") != "true":
        choice.click()
        page.wait_for_timeout(230)
    if choice.get_attribute("aria-checked") != "true" and not choice.is_checked():
        raise FlowError("option_unverified")


def _set_model(page, req):
    choose = _button(page, FAMILY, "model_settings_missing")

    def current():
        label = choose.inner_text()
        return next((k for k, v in MODELS.items() if re.search(v, label, re.IGNORECASE)), None)

    model = current()
    if req.model == "auto":
        wanted = model if model and model.startswith("nano-banana") else "nano-banana-3"
    else:
        wanted = req.model
    if wanted not in MODELS or wanted.startswith("nano-banana") != (req.kind == "image"):
        raise FlowError("model_unavailable")
    if model != wanted:
        choose.click()
        _show(
            page,
            page.get_by_role("menuitem", name=re.compile(MODELS[wanted], re.IGNORECASE)),
            "model_unavailable",
            6.0,
        ).click()
        page.wait_for_timeout(450)
    if current() != wanted:
        raise FlowError("model_unverified")
    return wanted


def _set_duration(page, seconds: int):
    label = re.compile(r"^(?:时长|長度|Duration)$", re.IGNORECASE)
    slider = first_visible(page.get_by_role("slider", name=label))
    if slider is None:
        _radio(
            page,
            f"{seconds} 秒"
            if first_visible(page.get_by_role("radio", name=re.compile("秒")))
            else f"{seconds}s",
        )
        return
    # Slider aria-valuenow is an *index* in Flow. Observe visible duration, never assume its offset.
    duration = page.get_by_text(re.compile(r"^\s*\d+\s*(?:秒|s|seconds?)\s*$", re.IGNORECASE))
    for _ in range(16):
        texts = {int(re.search(r"\d+", el.inner_text())[0]) for el in duration.all() if el.is_visible()}
        if not texts:
            break
        if texts == {seconds}:
            return
        slider.press("ArrowRight" if max(texts) < seconds else "ArrowLeft")
        page.wait_for_timeout(180)
    raise FlowError("duration_unverified")


def _enter_command(page, kind: str):
    clear = button(page, REMOVE)
    if clear is not None:
        clear.click()
    editor = _show(page, page.locator(EDITOR), "editor_missing")
    # Set the direct /image or /video mode. Do not submit through Flow Agent.
    editor.fill("")
    editor.press("/")
    # Playwright embeds the regex between slashes in its role selector.
    # A bare / ends that selector early even though Python accepts the pattern.
    pattern = re.compile(r"^\/" + kind + r"(?:\s|$)", re.IGNORECASE)
    _show(page, page.get_by_role("option", name=pattern), "direct_mode_missing").click()
    _button(page, CONFIG, "direct_mode_missing")
    _button(page, REMOVE, "direct_mode_missing")


def _references(page, paths):
    for index, path in enumerate(paths):
        _button(page, ATTACH, "attachments_unavailable").click()
        with page.expect_file_chooser(timeout=12000) as chooser:
            _button(page, UPLOAD, "upload_unavailable").click()
        chooser.value.set_files(str(path))
        # Flow may require a new terms confirmation on first upload. Never accept it automatically.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if first_visible(
                page.get_by_text(re.compile(r"使用条款|Terms of Service|I (?:accept|agree)", re.IGNORECASE))
            ):
                raise FlowError("upload_terms_required")
            attached = page.get_by_role(
                "button",
                name=re.compile(
                    r"移除(?:图片|参考|素材|媒体)|Remove (?:media|image|reference|ingredient)|删除参考图片",
                    re.IGNORECASE,
                ),
            )
            if sum(el.is_visible() for el in attached.all()) == index + 1:
                break
            page.wait_for_timeout(600)
        else:
            raise FlowError("attachment_unverified")


def _highest_tier(options) -> str | None:
    """The largest native image tier among visible options ("4K" over "2K"); upscale options are not native."""
    tiers = {}
    for option in options.all():
        label = " ".join((option.get_attribute("aria-label") or option.inner_text() or "").split())
        match = re.match(r"^(\d+)K(?:\s|$)", label, re.IGNORECASE)
        if option.is_visible() and match and not re.search(r"upscal|enhance|放大|升级|升頻", label, re.I):
            tiers[int(match[1])] = f"{match[1]}K"
    return tiers[max(tiers)] if tiers else None


def _set_resolution(page, req: MediaRequest, model: str) -> str:
    """Select the requested tier and return it; "max" selects the highest native image tier the model offers."""
    options = page.get_by_role("radio", name=re.compile(r"^\d+[Kp]", re.IGNORECASE))
    if first_visible(options) is not None:
        wanted = _highest_tier(options) if req.resolution == "max" else req.resolution
        if not wanted:
            raise FlowError("resolution_unverified")
        _radio(page, wanted)
        return wanted
    if req.kind == "image" and req.resolution == "max" and model in ("nano-banana-2.1", "nano-banana-2-lite"):
        return "1K"
    # Some native modes have no resolution setting. Never infer an upscale or
    # skip a visible selector. The downloaded file must still pass _verify.
    if req.kind == "image" and req.resolution == "1K" and model in ("nano-banana-2.1", "nano-banana-2-lite"):
        return req.resolution
    if req.kind == "video" and model == "veo-3.1-lite" and req.resolution == "720p":
        control = re.compile(r"分辨率|解析度|resolution|\b\d{3,4}p\b|\b\dK\b", re.I)
        if first_visible(page.get_by_role("button", name=control)) is None:
            return req.resolution
    raise FlowError("resolution_unverified")


def prepare(page, req: MediaRequest, progress=None) -> dict:
    expected = project_url(page.url)
    _guard(page, expected, req.prompt)
    _dismiss_tour(page)
    _enter_command(page, req.kind)
    if progress:
        progress(tr("Flow 已进入图片模式") if req.kind == "image" else tr("Flow 已进入视频模式"))
    editor = _show(page, page.locator(EDITOR), "editor_missing")
    editor.fill(req.prompt)
    if " ".join(req.prompt.split()) not in " ".join(editor.inner_text().split()):
        raise FlowError("prompt_unverified")
    _references(page, req.references)
    _guard(page, expected, req.prompt)
    if " ".join(req.prompt.split()) not in " ".join(editor.inner_text().split()):
        raise FlowError("prompt_unverified")
    trigger = _button(page, CONFIG)
    _settings_click(page, trigger)
    model = _set_model(page, req)
    if progress:
        progress(tr("已选定 {model}，正在核对输出规格", model=model))
    if req.kind == "image":
        aspect_button = _button(
            page, re.compile(r"^(?:宽高比|長寬比|Aspect ratio)", re.IGNORECASE), "aspect_unavailable"
        )
        if req.aspect not in aspect_button.inner_text():
            _settings_click(page, aspect_button)
            _show(
                page,
                page.get_by_role(
                    "menuitemradio", name=re.compile(r"^" + re.escape(req.aspect) + r"(?:\s|$)")
                ),
                "aspect_unavailable",
            ).click()
            page.wait_for_timeout(300)
        if req.aspect not in aspect_button.inner_text():
            raise FlowError("aspect_unverified")
    else:
        _radio(page, req.aspect)
        _set_duration(page, req.seconds)
    resolution = _set_resolution(page, req, model)
    _radio(page, "x1")
    if progress:
        progress(tr("已核对单份输出与尺寸"))

    # A transient quote from the previous model or output count must not be used.
    def read_cost():
        rows = [item for item in page.get_by_role("link", name=CREDIT).all() if item.is_visible()]
        if len(rows) != 1:
            raise FlowError("quote_unknown")
        return quote(rows[0].inner_text())

    page.wait_for_timeout(600)
    amount = read_cost()
    page.wait_for_timeout(620)
    if amount != read_cost():
        raise FlowError("quote_changing")
    page.keyboard.press("Escape")
    page.wait_for_timeout(290)
    _guard(page, expected, req.prompt)
    summary = trigger.inner_text()
    if not re.search(MODELS[model], summary, re.IGNORECASE) or not re.search(
        r"[x×]\s*1\b", summary, re.IGNORECASE
    ):
        raise FlowError("selection_unverified")
    action = _button(page, SUBMIT, "generate_missing")
    if not action.is_enabled():
        raise FlowError("generate_disabled")
    return {
        "model": model,
        "aspect": req.aspect,
        "resolution": resolution,
        "count": 1,
        "credits": amount,
        "seconds": req.seconds,
    }


def submit(page, expected: str, mark_intent: Callable[[], None]):
    _guard(page, expected)
    action = _button(page, SUBMIT, "generate_missing")
    action.click(trial=True, timeout=9000)
    mark_intent()
    action.click(timeout=10000)


VIDEO_POSTER = re.compile(r"视频缩略图|影片縮圖|影片縮略圖|video.*(?:thumbnail|poster)|(?:thumbnail|poster).*video", re.I)
REUSE = re.compile(r"重复使用提示|重新使用提示|重複使用提示|reuse (?:the |this )?prompt|use prompt again", re.I)
UPLOAD_CARD = re.compile(r"上传的(?:图|视频|媒体)|上傳的(?:圖片|影片)|uploaded (?:image|video|media)", re.I)


def _kind(tag: str, alt: str) -> str:
    # An idle video is an IMG poster until its parent card is hovered.
    return "video" if tag == "VIDEO" or VIDEO_POSTER.search(alt) else "image"


def _eligible(card: dict, kind: str, req: MediaRequest | None = None) -> bool:
    if card.get("kind") != kind or not card.get("ready") or not card.get("download"):
        return False
    if req is None:
        return True
    if card.get("upload"):
        return False
    if not req.references:
        return True
    # A reference may also be a full-size image in the gallery. Require
    # positive attribution before using a result from a nonempty project.
    prompt = " ".join(req.prompt.split()).casefold()
    label = " ".join(card.get("label", "").split()).casefold()
    return bool(card.get("reuse") and prompt and prompt[:42] in label)


def _describe(group):
    # Scope the controls to the same card as the original. Never rely on a
    # transient thumbnail locator that becomes detached when playback starts.
    data = group.evaluate("""g => {
        if (g.closest('[contenteditable=true],[role=dialog],[role=listbox]')) return null;
        const items=[...g.querySelectorAll('img,video')].filter(el=>{
            const b=el.getBoundingClientRect();
            return el.closest('[role=group]')===g && Math.min(b.width,b.height)>=65;
        });
        if (!items.length) return null;
        const el=items.find(el=>el.tagName==='VIDEO')||items[0];
        const actions=[...g.querySelectorAll('button,[role=button]')].filter(
            b=>b.closest('[role=group]')===g).map(b=>b.getAttribute('aria-label')||b.title||'');
        return {tag:el.tagName, alt:el.alt||el.getAttribute('aria-label')||'', actions,
                label:g.getAttribute('aria-label')||'',
                ready:el.tagName==='VIDEO'||(el.complete&&el.naturalWidth>=160)};
    }""", timeout=2500)
    if not data:
        return None
    actions = data["actions"]
    return {
        "kind": _kind(data["tag"], data["alt"]),
        "ready": data["ready"],
        "label": data["label"],
        "download": any(DOWNLOAD.search(name) or MORE.search(name) for name in actions),
        "reuse": any(REUSE.search(name) for name in actions),
        "upload": bool(UPLOAD_CARD.search(data["alt"])),
    }


def media(page, kind: str, req: MediaRequest | None = None):
    cards = page.get_by_role("group").filter(has=page.locator("img,video"))
    return [group for group in cards.all()
            if (card := _describe(group)) and _eligible(card, kind, req)]


def _native_option(label: str, resolution: str) -> bool:
    label = " ".join(label.split())
    if re.search(r"upscal|enhance|放大|升级|提高|升頻|点数|點數|积分|credits|GIF|watermark|去水印", label, re.I):
        return False
    sizes = {x.casefold() for x in re.findall(r"(?<!\d)\d+[Kp](?![a-z])", label, re.I)}
    if sizes and sizes != {resolution.casefold()}:
        return False
    return bool(re.match(
        r"^(?:download\s*)?(?:原始(?:大小|尺寸|解析度|分辨率)?|原图|原圖|Original(?: size| resolution)?|"
        + re.escape(resolution) + r")(?:\s|\(|（|$)", label, re.I))


def _choose_download(page, group, req):
    group.hover()
    # Reconfirm identity after hover; Flow can replace the node or reorder the grid.
    card = _describe(group)
    if not card or not _eligible(card, req.kind, req):
        raise FlowError("download_unavailable", retry=True)
    action = button(group, DOWNLOAD)
    if not action:
        more = button(group, MORE)
        if not more:
            raise FlowError("download_unavailable", retry=True)
        more.click()
        action = _show(page, page.get_by_role("menuitem", name=DOWNLOAD), "download_unavailable", 6)
    if action.get_attribute("aria-haspopup") == "menu" and action.get_attribute("role") == "menuitem":
        action.hover()
    else:
        action.click()
    # A direct download may already be underway. Only act on an actual file
    # option, never on project settings or a second Generate button.
    menus = page.locator('[role="menu"],[role="dialog"],[role="listbox"]')
    for _ in range(8):
        page.wait_for_timeout(180)
        for item in menus.locator('[role="menuitem"],[role="menuitemradio"],[role="option"],button').all():
            if not item.is_visible():
                continue
            text = item.inner_text()
            if _native_option(item.get_attribute("aria-label") or text, req.resolution):
                if not _native_option(text or item.get_attribute("aria-label"), req.resolution):
                    continue
                item.click()
                return


def collect(page, expected: str, req: MediaRequest, output: Path, stop: Callable, *, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        stop()
        _guard(page, expected, req.prompt)
        if _notice(page, FAILED, req.prompt):
            raise FlowError("generation_failed")
        tiles = media(page, req.kind, req)
        if len(tiles) > 1:
            raise FlowError("ambiguous_result")
        if len(tiles) == 1:
            try:
                with page.expect_download(timeout=28000) as download:
                    _choose_download(page, tiles[0], req)
                download.value.save_as(output)
            except FlowError:
                raise
            except Exception as exc:
                raise FlowError("download_unavailable", retry=True) from exc
            return
        page.wait_for_timeout(1800)
    raise FlowError("outcome_unknown", retry=True)
