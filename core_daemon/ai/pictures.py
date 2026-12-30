"""One picture or one video, whoever makes it: the channel the person set up, the agent program without one, or Google Flow."""
from __future__ import annotations

import io
import math
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Sequence, TypeVar

from PIL import Image

from . import agent_pictures, channels, image_channels, net, work
from .flow import provider as flow
from .work import Helper, Outside, by_channel, who
from .. import agent_files
from .. import references as reference_pictures
from ..const import const
from ..i18n import tr
from ..store import Problem

MOST = {"google_flow": flow.REFERENCES, "openai_image": 16, "gemini_image": 14}  # references a provider takes with one picture, by its protocol
TOGETHER = """
Only {most} references fit into one request. Reference {most} is therefore one sheet with all {all} of them, each under its number: look there for references {most} to {all}."""

T = TypeVar("T")
Made = TypeVar("Made")
SIZE = "2048x2048"  # what the current models of every provider draw, for a channel the person has set no size for


SHAPES = {"square": (1, 1), "wide": (3, 2), "tall": (2, 3)}  # width to height


@dataclass(frozen=True)
class Look:
    """What a picture has to be beside what the prompt says. `shape`: a key of `SHAPES`, None for the one the channel gives. `clear`:
    nothing around what it shows, the ground is transparent."""

    shape: str | None = None
    clear: bool = False

    def size(self, size: str) -> str:
        """The size of the channel in this shape, its side as the shorter one."""
        if self.shape is None:
            return size
        side = min(int(one) for one in size.split("x"))
        width, height = SHAPES[self.shape]
        return f"{side * width // min(width, height)}x{side * height // min(width, height)}"

    def told(self, prompt: str) -> str:
        """The prompt for somebody who has only the text to go by."""
        shape = "The picture is {} wide to {} high.".format(*SHAPES[self.shape]) if self.shape else ""
        clear = "There is no background: everything around what it shows is transparent, in a PNG with an alpha channel." if self.clear else ""
        return "\n\n".join(filter(None, (prompt, " ".join(filter(None, (shape, clear))))))

    def check(self, data: bytes) -> None:
        """ValueError when it came out otherwise."""
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
            if self.shape and abs(math.log(width / height * SHAPES[self.shape][1] / SHAPES[self.shape][0])) > 0.25:
                raise ValueError(tr("要的是 {wanted} 的图片，画出来是 {width} × {height}", wanted=":".join(map(str, SHAPES[self.shape])), width=width, height=height))
            if self.clear and picture.convert("RGBA").getchannel("A").getextrema()[0] > 0:
                raise ValueError(tr("要的是背景透明的图片，画出来的没有透明的地方"))


@dataclass(frozen=True)
class Picture(Generic[T]):
    """`checked`: what the check made of it. `warning`: reduced size or a change of provider. `details`: what else is known of how it
    was made, at least `provider` and `model`."""

    path: Path
    checked: T
    by: Helper
    warning: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Film:
    path: Path
    by: Helper
    details: dict[str, Any]


def draw(
    ctx: Any, prompt: str, *, task: str, references: Sequence[Path] = (), look: Look = Look(), check: Callable[[bytes], T] | None = None
) -> Picture[T | None]:
    """One picture, at the size set for the channel. One that has not the wanted `look` is refused like one that `check` refuses.

    In a run the finished picture `task` is returned again, and a picture `check` refuses (ValueError or Problem) is drawn anew,
    `again.picture` times; then the refusal is raised, and the next call draws a new one. Outside a run nothing is kept: every call draws once,
    and `task` only lets Google Flow find a request that was sent and never fetched. The file lies in the scratch folder: copy what you
    keep.
    """
    def look_at(made: Picture[None]) -> T | None:
        if check is None and look == Look():
            return None
        data = made.path.read_bytes()
        look.check(data)
        return check(data) if check else None

    made, checked = usable(
        ctx, task, lambda name: kept(ctx, name) or drawn_by(ctx, who(ctx).need("draws"), prompt, references, name, look), look_at)
    return replace(made, checked=checked)


def usable(ctx: Any, task: str, make: Callable[[str], Made], check: Callable[[Made], T]) -> tuple[Made, T]:
    """What `make(name)` made for `task`, and what `check` made of it. `draw` says what becomes of one that cannot be used."""
    left = const("again.picture") if ctx.run_id else 0
    while True:
        name = task_for(ctx, task)
        try:
            made = make(name)
        except Problem as exc:
            if exc.code != "ANSWER_REFUSED":
                raise
            refused: Exception = exc
        else:
            try:
                return made, check(made)
            except (ValueError, Problem) as exc:
                refused = exc
        refuse(ctx, name)
        if not left:
            if isinstance(refused, Problem):
                raise refused
            raise Problem(502, str(refused), code="ANSWER_REFUSED") from refused
        ctx.log(tr("{reason}（重新画一张，还能重画 {n} 次）", reason=str(refused), n=left))
        left -= 1


def drawn(ctx: Any, task: str) -> Picture[None] | None:
    """The finished picture `task` of this run, which `draw` returns again; None when `draw` has to ask for one."""
    return kept(ctx, task_for(ctx, task))


def film(ctx: Any, prompt: str, *, task: str, seconds: int, references: Sequence[Path] = ()) -> Film:
    """One video of 4, 6 or 8 seconds, from Google Flow, made after `references` when there are any. In a run the finished video
    `task` of the same prompt and references is returned again."""
    with _fitting(ctx, "google_flow", prompt, references) as (prompt, references):
        made = flow.video(ctx, prompt, seconds=seconds, task=task, references=references)
    return Film(made.path, Helper("channel", "google_flow", "Google Flow", made.details["model"]), made.details)


def task_for(ctx: Any, task: str) -> str:
    """The name `task` is kept under: a new one after each picture or answer that came back and could not be used."""
    number = 0
    while ctx.marked(f"refused:{task}:{number}"):
        number += 1
    return f"{task}:{number}"


def refuse(ctx: Any, name: str) -> None:
    """What came back cannot be used. The next call asks for a new one instead of taking it once more."""
    ctx.mark("refused:" + name)


def kept(ctx: Any, name: str) -> Picture[None] | None:
    """The finished picture `name` of this run, whoever drew it."""
    found = ctx.records.once_get(ctx.run_id, "picture:" + name) if ctx.run_id else None
    if not found or found["state"] != "done":
        return None
    about = found["value"]
    if not Path(about["path"]).is_file():
        return None
    return Picture(**{**about, "path": Path(about["path"]), "by": Helper(**about["by"])})


def cannot_draw(store: Any, look: Look, program: str | None = None) -> str | None:
    """Why nobody can draw a picture that looks like this for this person, as far as it is known without asking."""
    try:
        by = who(Outside(store, program=program)).need("draws")
        if by.kind == "channel":
            _can(channels.get_active_image_config(store, by.id), look)
    except Problem as exc:
        return str(exc)
    return None


def _can(channel: dict[str, Any], look: Look) -> None:
    if look.clear and not image_channels.can_be_clear(channel["protocol"]):
        raise Problem(422, tr("{name} 画不出背景透明的图片。请在「设置 → AI 模型与密钥」里换一个能画的生图渠道。", name=channel["name"]), code="IMAGE_NOT_CLEAR")


def drawn_by(ctx: Any, by: Helper, prompt: str, references: Sequence[Path], name: str, look: Look = Look()) -> Picture[None]:
    """A new picture, from `by`. A run keeps it as `name`."""
    made = raw(ctx, by, prompt, references, name, look)
    path = ctx.new_dir() / "original.png"
    path.write_bytes(made.data)
    path.write_bytes(_clean(ctx.store, path))
    picture = Picture(path, None, made.by, made.warning, made.details)
    if ctx.run_id:
        ctx.records.once_done(ctx.run_id, "picture:" + name, {**asdict(picture), "path": str(path)})
    return picture


@dataclass(frozen=True)
class Raw:
    """A picture as it came."""

    data: bytes = field(repr=False)
    by: Helper
    details: dict[str, Any]
    warning: str | None = None


def raw(ctx: Any, by: Helper, prompt: str, references: Sequence[Path], task: str, look: Look = Look()) -> Raw:
    """A new picture from `by`, which `who` named, as it came."""
    if by.kind == "program":  # what it draws with it does not say
        return Raw(agent_pictures.picture(ctx, by, look.told(prompt), references), by, {"provider": by.label, "model": by.label})
    channel = channels.get_active_image_config(ctx.store, by.id)
    if channel is None:
        raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
    return from_channel(ctx, channel, prompt, references, task, look)


def from_channel(ctx: Any, channel: dict[str, Any], prompt: str, references: Sequence[Path], task: str, look: Look = Look()) -> Raw:
    """One picture from an image channel (`channels.get_active_image_config`)."""
    _can(channel, look)
    with _fitting(ctx, channel["protocol"], prompt, references) as (sent, given):
        if channel["protocol"] != "google_flow":
            return _asked(ctx, channel, sent, given, task, look)

        def request(_: float) -> Raw | tuple[Helper, Problem]:
            try:
                return _asked(ctx, channel, sent, given, task, look)
            except Problem as exc:
                if exc.extra.get("agentEligible") is not True:
                    raise
                ctx.check_cancelled()
                try:
                    return work.drawing_program(ctx), exc
                except Problem as missing:
                    # Without an agent the existing Flow retry policy and diagnosis still apply.
                    ctx.log(str(missing))
                    raise exc from missing

        result = net.patiently(ctx, channel["name"], const("wait.picture"), request)
    if isinstance(result, Raw):
        return result
    # The agent receives the original prompt and references, not the Flow montage.
    # Its own retries must not repeat a browser request.
    agent, issue = result
    reason = tr("Google Flow 不可用（{reason}），由 {agent} 选择生图工具。", reason=str(issue), agent=agent.label)
    ctx.log(reason)
    made = raw(ctx, agent, prompt, references, task, look)
    return replace(made, warning=reason, details={**made.details, "fallbackFrom": channel["id"], "fallbackCode": issue.code})


@contextmanager
def _fitting(ctx: Any, protocol: str, prompt: str, references: Sequence[Path]) -> Iterator[tuple[str, Sequence[Path]]]:
    """The prompt and the references as a provider takes them: when there are more than that, the last one is a sheet of all, so that none
    is left out."""
    most = MOST.get(protocol, len(references))
    if len(references) <= most:
        yield prompt, references
        return
    from ..designing import numbered

    with tempfile.TemporaryDirectory(dir=agent_files.scratch_root(ctx.store), ignore_cleanup_errors=True) as folder:
        sheet = Path(folder, "all.png")
        sheet.write_bytes(numbered(references))
        yield prompt + TOGETHER.format(most=most, all=len(references)), [*references[:most - 1], sheet]


def _asked(ctx: Any, channel: dict[str, Any], prompt: str, references: Sequence[Path], task: str, look: Look) -> Raw:
    usual = channel.get("imageSize") or SIZE
    size = look.size(usual)
    by = by_channel(channel)
    if channel["protocol"] == "google_flow":
        made = flow.image(ctx, prompt, size=size, task=task, references=references)
        data = made.path.read_bytes()
        return Raw(data, replace(by, model=made.details["model"]), made.details, _smaller(data, usual, True))
    if channel["protocol"] == "mcp_image":
        prompt = look.told(prompt)
    given = [_as_png(path) for path in references]
    try:
        with net.limited("wait.picture") as most:
            drawn = net.patiently(ctx, by.label, most, lambda seconds: image_channels.request(
                ctx, channel["protocol"], channel["baseUrl"], channel["apiKey"] or "", channel["model"], prompt, size=size, references=given,
                clear=look.clear, tool_inputs=image_channels.ToolInputs.of(channel.get("toolInputs") or {}), seconds=seconds))
    except Problem as exc:
        if exc.code == "CHANNEL_UNUSABLE":  # says which of the channels it is
            raise Problem(exc.status, tr("生图渠道出错（{reason}）", reason=str(exc)), code=exc.code) from exc
        if exc.code != "IMAGE_REFUSED":
            raise
        raise Problem(exc.status, tr(
            "生图渠道没有画出 {size} 的图片。如果它画不了这个尺寸，请在「设置 → AI 模型与密钥」里给这个渠道选它支持的图片尺寸，再重试。渠道的答复：{reason}",
            size=_shown(size), reason=str(exc)), code=exc.code, extra=exc.extra) from exc
    return Raw(drawn.data, replace(by, model=drawn.model), {"provider": by.label, "model": drawn.model}, _smaller(drawn.data, usual, False))


def _as_png(path: Path) -> bytes:
    data = io.BytesIO()
    with Image.open(path) as picture:
        picture.convert("RGBA" if picture.mode in ("RGBA", "LA", "P") else "RGB").save(data, format="PNG")
    return data.getvalue()


def _clean(store: Any, path: Path) -> bytes:
    """The picture as a PNG without anything else in it, at the size it was drawn at."""
    try:
        return reference_pictures.clean_image(store, path, **reference_pictures.GENERATED).read_bytes()
    except Problem as exc:  # its own words are for a picture the person has chosen
        raise Problem(502, tr("图像模型返回的图片不能用"), code="ANSWER_REFUSED") from exc


def _shown(size: str) -> str:
    return size.replace("x", " × ")


def _smaller(data: bytes, size: str, flow_drew: bool) -> str | None:
    try:
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None  # not a picture that can be read: whoever uses it says so
    # Another aspect ratio at the same resolution has fewer pixels, not less detail.
    if max(width, height) >= max(int(side) for side in size.split("x")):
        return None
    found = {"got": f"{width} × {height}", "size": _shown(size)}
    if flow_drew:  # it has no setting for the size
        return tr("Google Flow 画出的图片是 {got}，比要求的 {size} 小，细节会少一些。可以在「设置 → AI 模型与密钥」里给它换一个图像模型。", **found)
    return tr("生图渠道画出的图片是 {got}，比要求的 {size} 小，细节会少一些。可以在「设置 → AI 模型与密钥」里给这个渠道换模型，或改它的图片尺寸。", **found)
