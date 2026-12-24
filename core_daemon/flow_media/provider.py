"""Media provider for the existing workflow, usable from any local workshop.

Workflow checkpoints own recovery. A receipt describes only the remote side
effect and the verified local file. It is written through before the click.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import threading
import time
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .. import projects
from ..i18n import tr
from ..store import Problem, Store
from ..workflow import gates
from ..workflow.records import Records
from . import browser, editor
from .browser import FlowError
from .config import _write_login, preferences

_browser_lock = threading.Lock()
LIMITS = {"image": 96 * 1024 * 1024, "video": 120 * 1024 * 1024}
# How a search of Flow ends that shows it does not have what was ordered. After any other error it may still have it.
NOT_THERE = {"outcome_unknown", "ambiguous_result", "account_changed", "platform_restricted", "unexpected_resolution",
             "unexpected_aspect", "unexpected_duration"}


def _context(store):
    try:
        ctx = gates.context()
    except RuntimeError:
        return None
    return ctx if store.root == ctx.store.root else None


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

    def image(self):
        uri = (
            "data:"
            + self.details["mime"]
            + ";base64,"
            + base64.b64encode(self.path.read_bytes()).decode("ascii")
        )
        return {
            "imageBase64": uri,
            "protocol": "google_flow",
            "model": self.details["model"],
            "source": "google_flow",
            "media": self.details,
        }


def _key(ctx, kind: str, name: str) -> str:
    return "google-flow:" + _hash([ctx.project_id if ctx else projects.current_project(), ctx.run_id if ctx else None,
                                   ctx.node_id if ctx else None, kind, name])


def _made(data) -> bool:
    """Whether Flow was told to generate. What Flow itself reported as failed was not made."""
    return "intent" in data and data.get("reason") != "generation_failed"


def submitted(ctx, kind: str, task: str) -> bool:
    """Whether the current step had Flow make `task`."""
    return _made((ctx.records.once_get(ctx.run_id, _key(ctx, kind, task)) or {}).get("value") or {})


def outcome(store: Store, kind: str, task: str) -> str | None:
    """What became of `task`, asked for outside a workflow run and under the current project: None when nothing was made
    of it, "open" while asking for it again finds it, "lost" when it was looked for and Flow does not have it."""
    data = Records(store).get_setting(_key(None, kind, task), {})
    return None if not _made(data) else "lost" if data.get("lost") else "open"


class Receipt:
    """Keep durable per-run state in the same database as the graph checkpoint."""

    def __init__(self, store: Store, req: editor.MediaRequest, task: str | None):
        from ..media import active_turn

        self.store = store
        self.ctx = ctx = _context(store)
        self.activity = ctx or active_turn.get()
        self.records = ctx.records if ctx else Records(store)
        self.req = req
        # Model and format come from the settings. What a submitted request was made with is in its `selection`.
        ordered = [req.kind, req.prompt, req.seconds, [sha256(p.read_bytes()).hexdigest() for p in req.references]]
        self.request_hash = _hash(ordered)
        self.run = ctx.run_id if ctx else None
        self.key = _key(ctx, req.kind, task or (
            _hash([ordered, req.model, req.aspect, req.resolution]) if ctx else uuid4().hex))
        self.home = store.root / "generated_media" / "google_flow" / self.key.split(":")[1]
        self.data: dict = {}
        self.searched = False  # whether this attempt got as far as looking for the result
        self.output = self.home / ("source.mp4" if req.kind == "video" else "source.image")

    def read(self):
        if self.run:
            self.data = (self.records.once_get(self.run, self.key) or {}).get("value") or {}
        else:
            self.data = self.records.get_setting(self.key, {})
        if self.data and self.data.get("requestHash") != self.request_hash:
            raise FlowError("request_changed")
        return self.data

    def set(self, **updates):
        self.data = {**self.data, **updates, "requestHash": self.request_hash, "updatedAt": time.time()}
        if self.run:
            self.records.once_done(self.run, self.key, self.data)
        else:
            self.records.put_setting(self.key, self.data)

    def log(self, text):
        if self.activity:
            self.activity.log(text)

    def check(self):
        if self.activity:
            self.activity.check_cancelled()

    def result(self):
        info = self.data["file"]
        return MediaResult(
            self.output,
            {**info, **self.data["selection"], "provider": "google_flow", "receipt": self.key.split(":")[1]},
        )

    def existing(self):
        data = self.read()
        if data.get("status") == "ready" and self.output.is_file():
            if sha256(self.output.read_bytes()).hexdigest() != data["file"]["sha256"]:
                raise FlowError("receipt_mismatch")
            return self.result()
        return None

    def run_browser(self, context):
        req, state = self.req, self.data
        self.searched = False
        self.check()
        home = browser.lobby(context, stop=getattr(self.ctx, "cancel", None))
        identity = browser.account_fingerprint(home)
        if not identity:
            raise FlowError("account_unverified")
        if state.get("account") and identity != state["account"]:
            self.searched = True
            raise FlowError("account_changed")
        _write_login(self.records, "ready", identity)
        self.check()
        # Creating the project may have been cut off. Nothing is submitted before a project is known, so at worst an
        # empty one is left behind; open another.
        self.log(tr("正在打开已保存的 Flow 项目") if state.get("project") else tr("已连接 Google Flow，正在准备专用项目"))

        def opening():
            self.set(status="opening_project", account=identity)

        def remember(url):
            self.set(project=editor.project_url(url), account=identity, status="editing")

        page = editor.open_project(home, state.get("project"), save=remember, begin=opening)
        expected = editor.project_url(page.url)
        if not self.data.get("project"):
            remember(expected)
        # From intent onward a retry may only inspect/download. A failed or
        # ambiguous result must never cause another billed click.
        if "intent" not in self.data:
            if editor.media(page, req.kind):
                raise FlowError("project_not_empty")
            self.log(tr("已打开 Flow 编辑器，正在核对模型与报价"))
            selection = editor.prepare(page, req, self.log)
            req = replace(req, resolution=selection.get("resolution") or req.resolution)
            cost = selection["credits"]
            if self.ctx and cost:
                limit = self.ctx.policy()["spendCap"].get("flowCredits")
                if limit is not None and self.ctx.spent().get("flowCredits", 0) + cost > limit:
                    raise FlowError("over_budget")
            self.log(
                tr(
                    "Google Flow · {model} · {size} · 1 × {credits} 点",
                    model=selection["model"],
                    size=req.resolution,
                    credits=cost,
                )
            )

            def mark():
                self.check()
                self.set(status="intent", selection=selection, intent=time.time())
                if self.ctx and cost:
                    self.ctx.spend("flowCredits", cost)

            editor.submit(page, expected, mark)
            self.set(status="collecting")
        else:
            # The settings may have changed since: look for what was chosen and paid for.
            chosen = state["selection"]
            req = replace(req, aspect=chosen.get("aspect") or req.aspect, resolution=chosen.get("resolution") or req.resolution)
            self.log(tr("Google Flow 正在恢复下载，不会再次提交"))
        self.home.mkdir(exist_ok=True, parents=True)
        partial = self.home / ("pending.mp4" if req.kind == "video" else "pending.image")
        self.searched = True
        editor.collect(page, expected, req, partial, self.check, timeout=720 if req.kind == "video" else 300)
        details = _verify(partial, req)
        self.check()
        if self.data.get("file") and self.data["file"]["sha256"] != details["sha256"]:
            raise FlowError("receipt_mismatch")
        partial.replace(self.output)
        self.set(status="ready", file=details, reason=None, lost=False)
        if not self.run:
            try:
                prune_standalone_receipts(self.store)
            except OSError:
                pass
        self.log(
            tr(
                "Google Flow 已下载并校验 {width} × {height} 的原始素材",
                width=details["width"],
                height=details["height"],
            )
        )
        return self.result()

    def execute(self):
        if (ready := self.existing()) is not None:
            return ready
        if self.ctx and self.data.get("reason") == "generation_failed":
            # Flow itself said that generation failed, and this step only runs again because a person resumed the
            # run: submit once more, in a new project. Every other outcome stays tied to its first submission.
            self.data = {"account": self.data.get("account")}
            self.set(status="resubmitting")
        again = "intent" in self.data
        while not _browser_lock.acquire(timeout=0.5):
            self.check()
        try:
            for attempt in range(2):
                try:
                    with browser.session() as context:
                        if (ready := self.existing()) is not None:
                            return ready
                        return self.run_browser(context)
                except FlowError as exc:
                    error = exc
                    lost = again and self.searched and exc.code in NOT_THERE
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
                        ("strict mode violation", "multiple_matches"), ("Timeout", "timeout"),
                        ("Target closed", "closed"), ("not attached", "detached"),
                        ("Execution context was destroyed", "navigation"),
                        ("has been closed", "closed"), ("intercepts pointer events", "covered"),
                        ("not an HTML", "element_type"), ("not a valid selector", "selector"),
                        ("InvalidSelectorError", "selector"), ("Invalid regular expression", "pattern"), ("not editable", "read_only")
                    ) if phrase in str(exc)), "browser_error")
                    self.log(f"Flow · {location} · {reason}")
                    lost = False
                    error = FlowError(
                        "outcome_unknown" if "intent" in self.data else "layout_unknown",
                        retry="intent" in self.data,
                    )
                if error.code == "login_required":
                    _write_login(self.records, error.code)
                if "intent" in self.data:
                    self.set(status="unresolved", reason=error.code, lost=lost)
                if not error.retry or attempt or error.code == "profile_busy":
                    raise error
                self.check()
                time.sleep(1.0)
            raise FlowError("outcome_unknown")
        finally:
            _browser_lock.release()


STANDALONE_RECEIPT_MAX_AGE = 7 * 86400
STANDALONE_RECEIPT_KEEP_LATEST = 100


def prune_standalone_receipts(
    store: Store,
    *,
    max_age_seconds: float = STANDALONE_RECEIPT_MAX_AGE,
    keep_latest: int = STANDALONE_RECEIPT_KEEP_LATEST,
    now: float | None = None,
) -> int:
    """Prune expired completed standalone Flow receipts. Never deletes unresolved or in-flight receipts."""
    if not (store.root / "workflows.db").is_file():
        return 0
    records = Records(store)
    cutoff = (time.time() if now is None else float(now)) - max(0.0, float(max_age_seconds))
    ready: list[tuple[float, str]] = []
    for key, value in records.settings_with_prefix("google-flow:"):
        if not isinstance(value, dict) or value.get("status") != "ready":
            continue
        updated = value.get("updatedAt")
        stamp = float(updated) if isinstance(updated, (int, float)) else 0.0
        ready.append((stamp, key))
    ready.sort(key=lambda item: item[0], reverse=True)
    removed = 0
    media_root = (store.root / "generated_media" / "google_flow").resolve()
    for idx, (stamp, key) in enumerate(ready):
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


def generate(store: Store, req: editor.MediaRequest, task: str | None = None) -> MediaResult:
    if not req.prompt.strip() or len(req.prompt) > 16000 or len(req.references) > 8:
        raise Problem(422, tr("Google Flow 提示词或参考图数量无效"), code="FLOW_INPUT")
    receipt = Receipt(store, req, task)
    try:
        return receipt.execute()
    except FlowError as exc:
        if exc.code in ("login_required", "account_unverified", "profile_busy"):
            reason = tr("请在「设置 → AI 模型与密钥」连接 Google Flow")
        elif receipt.ctx and receipt.data.get("reason") == "generation_failed":
            reason = tr("Google Flow 明确表示生成失败；恢复运行会重新提交一次，并再次消耗点数")
        elif "intent" in receipt.data:
            reason = tr("Google Flow 已保存提交记录，恢复时只检查结果，不重复提交")
        else:
            reason = tr("Google Flow 尚未提交生成，保留当前工作进度")
        problem = Problem(503, f"{reason} ({exc.code})", code="FLOW_" + exc.code.upper())
        problem.submitted = "intent" in receipt.data and receipt.data.get("reason") != "generation_failed"
        raise problem from exc


def image(store: Store, prompt: str, *, size: str, references=(), task=None) -> MediaResult:
    cfg = preferences(store)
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
    from .references import clean_image

    safe_files = tuple(clean_image(store, Path(path)) for path in (references or ()))
    return generate(
        store,
        editor.MediaRequest("image", prompt, model, aspect, resolution, references=safe_files),
        task,
    )


def video(store: Store, prompt: str, *, seconds=6, task=None) -> MediaResult:
    cfg = preferences(store)
    if not cfg.videos:
        raise Problem(422, tr("未启用 Google Flow 视频"), code="FLOW_DISABLED")
    if seconds not in (4, 6, 8):
        raise Problem(422, tr("视频时长仅支持 4、6 或 8 秒"), code="FLOW_DURATION")
    req = editor.MediaRequest("video", prompt, cfg.videoModel, "16:9", "720p", seconds=seconds)
    return generate(store, req, task)
