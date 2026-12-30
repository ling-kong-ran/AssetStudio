"""Pictures and videos from Google Flow.

A receipt says which project a request went to and which verified local file came of it, so that a retry finds a result that Flow
finished meanwhile. When Flow does not have it, the retry asks for a new one.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterator, Sequence

from PIL import Image

from ... import agent_files
from ...const import const, took_too_long
from ...i18n import tr
from ...references import cleaned
from ...store import Passing, Problem, Store
from ...workflow.records import Records
from . import browser, editor
from .browser import FlowError
from .config import _write_login, preferences

_browser_lock = threading.Lock()
LIMITS = {"image": 96 * 1024 * 1024, "video": 120 * 1024 * 1024}
REFERENCES = 8  # the most pictures that can go along with one request
PASSES = {"profile_busy", "site_unreachable"}  # goes away by itself, and nothing was submitted yet


# Only an unavailable browser, sign-in or service can move an unsubmitted image to
# the current agent. A quote, policy, prompt, permission or result problem must surface.
_UNAVAILABLE = {
    "browser_missing", "driver_missing", "browser_unavailable", "browser_closed",
    "login_required", "account_unverified", "login_window", "profile_busy", "site_unreachable",
    "layout_unknown", "project_not_ready", "project_closed", "model_unavailable",
}


def _hash(obj) -> str:
    return sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    ).hexdigest()


def _verify(path, req) -> dict:
    size = path.stat().st_size
    if not 0 < size <= LIMITS[req.kind]:
        raise FlowError("invalid_download")
    if req.kind == "image":
        try:
            with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as img:
                w, h = img.size
                if not 256 <= min(w, h) or max(w, h) > 8192 or w * h > 8192 * 8192 or getattr(img, "is_animated", False):
                    raise FlowError("invalid_image")
                mime = Image.MIME[img.format]
                img.load()
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise FlowError("invalid_image") from exc
    else:
        import cv2

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened() or not cap.read()[0]:
                raise FlowError("invalid_video")
            w, h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not 0 < fps <= 240 or abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps - req.seconds) > 0.7:
                raise FlowError("unexpected_duration")
            mime = "video/mp4"
        finally:
            cap.release()
    tier = re.fullmatch(r"(\d+)K", req.resolution)
    min_edge = int(tier[1]) * 768 if tier else {"720p": 720}.get(req.resolution)
    if not min_edge or (max(w, h) if req.kind == "image" else min(w, h)) < min_edge:
        raise FlowError("unexpected_resolution")
    a, b = map(int, req.aspect.split(":"))
    if not w or not h or abs(w / h - a / b) > 0.04:
        raise FlowError("unexpected_aspect")
    return {
        "width": w,
        "height": h,
        "mime": mime,
        "size": size,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


@dataclass
class MediaResult:
    path: Path
    details: dict


class Receipt:
    """What is known of one request, in the database of the workflows."""

    def __init__(self, ctx: Any, req: editor.MediaRequest, task: str):
        self.ctx = ctx
        self.records = ctx.records
        self.req = req
        self.run = ctx.run_id  # None outside of a run
        # The same `task` with other words or references is another request. Model and format come from the settings: what
        # an earlier request was made with is in its `selection`.
        self.key = "google-flow:" + _hash([
            ctx.project_id, self.run, ctx.node_id, task,
            req.kind, req.prompt, req.seconds, [sha256(p.read_bytes()).hexdigest() for p in req.references]])
        self.home = ctx.store.root / "generated_media" / "google_flow" / self.key.split(":")[1]
        self.data: dict = {}
        self.looking = False  # for the result of a request that an earlier try sent
        self.signed_in = False
        self.submitted = False
        self.output = self.home / ("source.mp4" if req.kind == "video" else "source.image")

    def read(self):
        if self.run:
            self.data = (self.records.once_get(self.run, self.key) or {}).get("value") or {}
        else:
            self.data = self.records.get_setting(self.key, {})
        self.submitted |= "intent" in self.data
        return self.data

    def set(self, **updates):
        self.submitted |= "intent" in updates
        self.data = {**self.data, **updates, "updatedAt": time.time()}
        if self.run:
            self.records.once_done(self.run, self.key, self.data)
        else:
            self.records.put_setting(self.key, self.data)

    def result(self):
        info = self.data["file"]
        return MediaResult(
            self.output,
            {**info, **self.data["selection"], "provider": "google_flow", "receipt": self.key.split(":")[1]},
        )

    def existing(self):
        data = self.read()
        if (data.get("status") == "ready" and self.output.is_file()
                and sha256(self.output.read_bytes()).hexdigest() == data["file"]["sha256"]):
            return self.result()
        return None

    def run_browser(self, context):
        req, state = self.req, self.data
        self.ctx.check_cancelled()
        home = browser.lobby(context, check=self.ctx.check_cancelled)
        identity = browser.account_fingerprint(home)
        if not identity:
            raise FlowError("account_unverified")
        self.signed_in = True
        if state.get("account") and identity != state["account"]:
            raise FlowError("account_changed")
        _write_login(self.records, "ready", identity)
        self.ctx.check_cancelled()
        # Creating the project may have been cut off. Nothing is submitted before a project is known, so at worst an
        # empty one is left behind; open another.
        self.ctx.log(tr("正在打开已保存的 Flow 项目") if state.get("project") else tr("已连接 Google Flow，正在准备专用项目"))

        def opening():
            self.set(status="opening_project", account=identity)

        def remember(url):
            self.set(project=editor.project_url(url), account=identity, status="editing")

        page = editor.open_project(home, state.get("project"), save=remember, begin=opening)
        expected = editor.project_url(page.url)
        if not self.data.get("project"):
            remember(expected)
        limit = "wait.picture" if req.kind == "image" else "wait.flow_video"
        wait = const(limit)
        if "intent" not in self.data:
            if editor.media(page, req.kind):
                raise FlowError("project_not_empty")
            self.ctx.log(tr("已打开 Flow 编辑器，正在核对模型与报价"))
            selection = editor.prepare(page, req, self.ctx.log)
            req = replace(req, resolution=selection.get("resolution") or req.resolution)
            cost = selection["credits"]
            if self.run and cost:  # only a run has a cap
                cap = self.ctx.policy()["spendCap"].get("flowCredits")
                if cap is not None and self.ctx.spent().get("flowCredits", 0) + cost > cap:
                    raise FlowError("over_budget")
            self.ctx.log(
                tr(
                    "Google Flow · {model} · {size} · 1 × {credits} 点",
                    model=selection["model"],
                    size=req.resolution,
                    credits=cost,
                )
            )

            def mark():
                self.ctx.check_cancelled()
                self.set(status="intent", selection=selection, intent=time.time())
                if cost:
                    self.ctx.spend("flowCredits", cost)

            editor.submit(page, expected, mark)
            self.set(status="collecting")
        else:
            # The settings may have changed since: look for what was chosen then.
            chosen = state["selection"]
            req = replace(req, aspect=chosen.get("aspect") or req.aspect, resolution=chosen.get("resolution") or req.resolution)
            # This includes a browser reopened in attempts() during the original call.
            # A reconnect never grants a second full generation window.
            left = wait - max(0.0, time.time() - state["intent"])
            lookup = const("wait.flow_lookup")
            if left < lookup:
                limit, wait = "wait.flow_lookup", lookup
            else:
                wait = left
            self.ctx.log(tr("正在 Google Flow 里找上次提交的结果") + f" · {wait:.0f} s")
        self.home.mkdir(exist_ok=True, parents=True)
        partial = self.home / ("pending.mp4" if req.kind == "video" else "pending.image")
        try:
            editor.collect(page, expected, req, partial, self.ctx.check_cancelled, timeout=wait)
        except FlowError as exc:
            if exc.code == "outcome_unknown":
                self.ctx.log(took_too_long(limit, const(limit)))
            raise
        details = _verify(partial, req)
        self.ctx.check_cancelled()
        partial.replace(self.output)
        self.set(status="ready", file=details)
        if not self.run:
            try:
                prune_standalone_receipts(self.ctx.store)
            except OSError:
                pass
        self.ctx.log(
            tr(
                "Google Flow 已下载并校验 {width} × {height} 的原始素材",
                width=details["width"],
                height=details["height"],
            )
        )
        return self.result()

    def execute(self):
        if (ready := self.existing()) is not None:
            if self.run:
                return ready
            self.restart()  # it was handed over: outside of a run, asking again is asking for another one
        self.looking = "intent" in self.data
        if self.data and not self.looking:
            self.restart()  # nothing was submitted: the next try is bound to neither its project nor its account
        if not _browser_lock.acquire(timeout=0.5):
            self.ctx.log(tr("Google Flow 一次只能处理一个请求，正在排队"))
            while not _browser_lock.acquire(timeout=0.5):
                self.ctx.check_cancelled()
        try:
            if self.looking:
                try:
                    return self.attempts()
                except FlowError:
                    if not self.signed_in:
                        raise  # nobody could look
                self.looking = False
                self.restart()
            return self.attempts()
        finally:
            _browser_lock.release()

    def restart(self):
        self.data = {}
        self.set(status="new")

    def attempts(self):
        for attempt in range(2):
            try:
                with browser.session() as context:
                    if (ready := self.existing()) is not None:
                        return ready
                    return self.run_browser(context)
            except FlowError as exc:
                error = exc
            except Exception as exc:
                from playwright.sync_api import Error as BrowserError

                if not isinstance(exc, BrowserError):
                    raise
                # Playwright errors can contain account names, prompts and signed links.
                # Expose only a known operation and a fixed classification to the workflow.
                import traceback
                frames = [f for f in traceback.extract_tb(exc.__traceback__)
                          if Path(f.filename).name in {"editor.py", "browser.py", "provider.py"}]
                frame = frames[-1] if frames else None
                location = "/".join(f"{f.name}@{f.lineno}" for f in frames[-3:]) if frame else "browser"
                reason = next((code for phrase, code in (
                    ("strict mode violation", "multiple_matches"), ("intercepts pointer events", "covered"),
                    ("element is not enabled", "disabled"), ("element is not stable", "moving"),
                    ("Timeout", "timeout"),
                    ("Target closed", "closed"), ("not attached", "detached"),
                    ("Execution context was destroyed", "navigation"),
                    ("has been closed", "closed"),
                    ("not an HTML", "element_type"), ("not a valid selector", "selector"),
                    ("InvalidSelectorError", "selector"), ("Invalid regular expression", "pattern"), ("not editable", "read_only")
                ) if phrase in str(exc)), "browser_error")
                self.ctx.log(f"Flow · {location} · {reason}")
                error = FlowError(
                    "outcome_unknown" if "intent" in self.data else "layout_unknown",
                    retry="intent" in self.data,
                )
            if error.code == "login_required":
                _write_login(self.records, error.code)
            if error.code == "generation_failed":
                self.restart()  # Flow made nothing, so the next try has nothing to look for
            if not error.retry or attempt or error.code == "profile_busy":
                raise error
            self.ctx.check_cancelled()
            time.sleep(1.0)


STANDALONE_RECEIPT_MAX_AGE = 7 * 86400
STANDALONE_RECEIPT_KEEP_LATEST = 100


def prune_standalone_receipts(
    store: Store,
    *,
    max_age_seconds: float = STANDALONE_RECEIPT_MAX_AGE,
    keep_latest: int = STANDALONE_RECEIPT_KEEP_LATEST,
    now: float | None = None,
) -> int:
    """Prune standalone Flow receipts with their files: the old ones, and all but the newest. One in use is new."""
    if not (store.root / "workflows.db").is_file():
        return 0
    records = Records(store)
    cutoff = (time.time() if now is None else float(now)) - max(0.0, float(max_age_seconds))
    receipts: list[tuple[float, str]] = []
    for key, value in records.settings_with_prefix("google-flow:"):
        if not isinstance(value, dict):
            continue
        updated = value.get("updatedAt")
        stamp = float(updated) if isinstance(updated, (int, float)) else 0.0
        receipts.append((stamp, key))
    receipts.sort(key=lambda item: item[0], reverse=True)
    removed = 0
    media_root = (store.root / "generated_media" / "google_flow").resolve()
    for idx, (stamp, key) in enumerate(receipts):
        if idx < max(0, int(keep_latest)) and stamp >= cutoff:
            continue
        if records.delete_setting(key):
            removed += 1
            digest = key.split(":", 1)[1] if ":" in key else ""
            if digest and re.fullmatch(r"[0-9a-f]{32,64}", digest):
                folder = (media_root / digest).resolve()
                if folder.parent == media_root and folder.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
    return removed


def generate(ctx: Any, req: editor.MediaRequest, task: str) -> MediaResult:
    if not req.prompt.strip() or len(req.prompt) > 16000 or len(req.references) > REFERENCES:
        raise Problem(422, tr("Google Flow 提示词或参考图数量无效"), code="FLOW_INPUT")
    receipt = Receipt(ctx, req, task)
    try:
        return receipt.execute()
    except FlowError as exc:
        extra = {"agentEligible": True} if req.kind == "image" and not receipt.submitted and exc.code in _UNAVAILABLE else {}
        if exc.code == "browser_missing":
            raise Problem(503, str(exc.__cause__), code="BROWSER_MISSING", extra=extra) from exc
        if exc.code in ("login_required", "account_unverified", "profile_busy"):
            reason = tr("请在「设置 → AI 模型与密钥」连接 Google Flow")
        elif exc.code == "generation_failed":
            reason = tr("Google Flow 明确表示生成失败")
        elif "intent" in receipt.data:
            reason = tr("无法确认 Google Flow 的生成结果。重试会先查找原结果，找不到时可能重新生成并消耗点数。")
        else:
            reason = tr("Google Flow 尚未提交生成，保留当前工作进度")
        failure = Passing if exc.code in PASSES else Problem
        raise failure(503, f"{reason} ({exc.code})", code="FLOW_" + exc.code.upper(), extra=extra) from exc


def image(ctx: Any, prompt: str, *, size: str, task: str, references: Sequence[Path] = ()) -> MediaResult:
    cfg = preferences(ctx.store)
    if not cfg.images:
        raise Problem(422, tr("未启用 Google Flow 生图"), code="FLOW_DISABLED")
    w, h = (int(side) for side in size.split("x"))
    options = ("1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "5:4", "4:5")
    aspect = min(options, key=lambda s: abs(int(s.split(":")[0]) / int(s.split(":")[1]) - w / h))
    # A large picture asks for the highest native tier the model offers on the Flow page ("max"). Only Nano Banana 3
    # draws above 1K, and "auto" keeps whichever model the page has selected, so it names Nano Banana 3 explicitly.
    model, resolution = cfg.imageModel, "1K"
    if max(w, h) > 1024 and model in ("auto", "nano-banana-3"):
        model, resolution = "nano-banana-3", "max"
    with _handed_in(ctx, references) as given:
        return generate(ctx, editor.MediaRequest("image", prompt, model, aspect, resolution, references=given), task)


@contextmanager
def _handed_in(ctx: Any, references: Sequence[Path]) -> Iterator[tuple[Path, ...]]:
    """The references as files the page can take, without what else a picture's file may say."""
    with tempfile.TemporaryDirectory(prefix="flow_", dir=agent_files.scratch_root(ctx.store), ignore_cleanup_errors=True) as folder:
        given = tuple(Path(folder, f"{number}.png") for number in range(1, len(references) + 1))
        for there, path in zip(given, references):
            there.write_bytes(cleaned(Path(path)))
        yield given


def video(ctx: Any, prompt: str, *, seconds: int, task: str, references: Sequence[Path] = ()) -> MediaResult:
    cfg = preferences(ctx.store)
    if not cfg.videos:
        raise Problem(422, tr("未启用 Google Flow 视频"), code="FLOW_DISABLED")
    if seconds not in (4, 6, 8):
        raise Problem(422, tr("视频时长仅支持 4、6 或 8 秒"), code="FLOW_DURATION")
    with _handed_in(ctx, references) as given:
        return generate(ctx, editor.MediaRequest("video", prompt, cfg.videoModel, "16:9", "720p", seconds=seconds, references=given), task)
