"""Paid workflows: which are offered, how a run is paid for, opens its package, asks our server and hands its result over, and how its
credits come back.

The catalogue of the cloud lists a workflow with its public part (`front`) and our signature over it. Everything a person sees before
paying is taken from there and from nowhere else. A run is one use, from its start to its export, and costs the price once. What happens
in between is free and not counted:

    prepare       the form, what has to be set up, the price the person agreed to, subscription and balance: no run yet, nothing paid
    paid.begin    the hidden first step: the encrypted file is fetched and compared with the catalogue, the run is paid for under its
                  own number, then the package is opened and every file compared with the signed list. A package that is not the one
                  that was promised is given back at once
    every step    asks for the key again. Refused: the step does not start. No answer: the key it has is good for an hour at most
    a cloud step  is worked out on our server. From then on the credits do not come back by themselves
    export        the cloud is told before the first of the result leaves the run. That makes the charge final, too, and ends the
                  making: no step is done again (`_closed`). What had not run yet, or was cut off, is still carried out
    end, delete   as long as neither has happened the credits come back

What a run keeps is `WorkflowDefinition.package`, plain and public: `asset`, `versionId`, `version`, `texts` (name and description by
language), `front`, `files` (SHA-256 of `files.json`), `blob` (where the encrypted file is, its size and SHA-256). Nothing else of a
package reaches a database, a folder of a run or a log. The number of a use is that of the whole run; its parts share it."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, TypeVar

from ... import cloud_client, commercial, signed, skill_packages
from ...const import const
from ...i18n import current_locale, tr
from ...presets import crypto, library, store as preset_store
from ...store import Passing, Problem
from .. import gates, procs
from ..records import Records
from ..types import NodeSpec, State, WorkflowDefinition
from . import build, forms as f, read as reader
from .front import needs_for
from .types import Refused

T = TypeVar("T")
FAMILY = "workflow"
PURPOSE, DOMAIN = "workflow", b"assetstudio-workflow-pkg-v1\n"
SIGNED = {"purpose", "v", "asset", "version", "minAppVersion", "front", "files", "calculations"}
# The public keys, `{"keys": [{"kid", "publicKey"}]}`. The private one is with the owner; none is ever fetched.
KEYS_FILE = Path(__file__).resolve().parents[2] / "data" / "workflow_keys.json"
PRODUCT = reader.APP
FILES, _ = reader.SIGNING
BEGIN = "paid.begin"
SEEN = "workflow_versions.json"  # in the folder of the presets: the highest version ever offered here, by asset
KEY_S = 3600.0  # a key is good for so long when the cloud does not answer; the cloud says less when the subscription ends before
SAME_STEP_S = 60.0  # one step opens the package several times, and asks once
END_S = 45.0  # the page waits for the answer when somebody ends a run
PAUSE_S = 5.0
# Marks of a run, which going back does not take away: the cloud was asked for the payment; it has worked out a step; it was told of an
# export; it has noted it; somebody wants to end the use; it is ended.
ASKED, USED, EXPORTING, EXPORTED, ENDING, ENDED = "paid.asked", "paid.used", "paid.exporting", "paid.exported", "paid.ending", "paid.ended"

_lock = threading.Lock()
_fetching = threading.Lock()
_built: dict[tuple[str, str, str], WorkflowDefinition] = {}
_keys: dict[str, _Key] = {}  # by the number of the whole run
_opened: dict[str, tuple[Any, str, float]] = {}  # run -> the context, step and time it was last opened for


@dataclass(frozen=True)
class _Key:
    wrapped: str
    at: float
    seconds: float

    def good(self) -> bool:
        return 0 <= time.time() - self.at < self.seconds


class Untrusted(preset_store.Unreadable):
    """What the cloud lists is not what we signed."""

    def __init__(self, asset: str, why: str):
        Problem.__init__(self, 502, tr("工作流 {id} 没有通过核对，不能使用：{reason}", id=asset[:80], reason=why), code="WORKFLOW_UNTRUSTED",
                         extra={"assetId": asset})


class _Broken(Exception):
    """The package is not the one that was signed."""


# ---------------------------------------------------------------- what is offered

def keys() -> dict[str, bytes]:
    found = {}
    if KEYS_FILE.is_file():
        try:
            found = signed.public_keys(json.loads(KEYS_FILE.read_text(encoding="utf-8"))["keys"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Problem(500, tr("应用自带的工作流公钥读不出来，请重新安装应用"), code="WORKFLOW_KEYS_CORRUPT") from exc
    if not found:
        raise preset_store.NotOffered(409, tr("这个版本的应用没有核对付费工作流的公钥，用不了付费工作流"), code="WORKFLOW_KEYS_MISSING")
    return found


def package_of(entry: Mapping[str, Any]) -> dict[str, Any]:
    """What a run keeps of a workflow in the catalogue. `Unreadable` when the entry is not what we signed, `NotOffered` when this app
    cannot check it or carry it out."""
    asset, pinned = entry["id"], keys()
    try:
        told = signed.verified(entry.get("signature"), pinned, purpose=PURPOSE, domain=DOMAIN)
    except signed.PackageError as exc:
        raise Untrusted(asset, tr("签名不对")) from exc
    if set(told) != SIGNED or told["asset"] != asset or told["version"] != entry.get("version"):
        raise Untrusted(asset, tr("签名是另一个工作流或另一个版本的"))
    texts = {locale: {name: row[name] for name in ("name", "description") if row.get(name)} for locale, row in (entry.get("i18n") or {}).items()}
    lacking = [name for name in ("versionId", "blobUrl", "blobSha256", "size", "price") if not entry.get(name)]
    lacking += [f"i18n.{locale}.name" for locale in ("zh-CN", "en") if not texts.get(locale, {}).get("name")]
    if lacking:
        raise preset_store.Unreadable(asset, *lacking)
    _not_older(asset, told["version"])
    package = {"asset": asset, **{name: entry[name] for name in ("versionId", "version")}, "texts": texts, "front": told["front"], "files": told["files"],
               "blob": {name: entry[name] for name in ("versionId", "version", "blobUrl", "blobSha256", "size")}}
    try:
        if not skill_packages.is_app_compatible(skill_packages.app_version(), told["minAppVersion"], None):
            raise Problem(409, tr("这个工作流需要更新版本的应用，请先更新"), code="WORKFLOW_NEEDS_UPDATE")
        need_fit(package)
        build.need_platform(told["front"])
    except Problem as exc:
        raise preset_store.NotOffered(exc.status, str(exc), code=exc.code, extra=exc.extra) from exc
    return package


def _not_older(asset: str, version: int) -> None:
    """Somebody who can answer for our cloud must not bring back a version that was replaced for a reason. Runs of it go on: they have
    kept what they need."""
    with _lock:
        seen = preset_store.read_json(SEEN, {})
        if version < seen.get(asset, 0):
            raise Untrusted(asset, tr("它比这里见过的版本旧"))
        if version > seen.get(asset, 0):
            preset_store.write_json(SEEN, {**seen, asset: version})


def need_fit(package: Mapping[str, Any]) -> None:
    """Refuse a package whose steps this version of the app cannot carry out."""
    build.usable(package["front"], PRODUCT)


def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """What only a workflow has in the list of finished assets (presets/library.py). It is known by its asset id, and named in the
    language of the request. `front` is described in `front.py`."""
    if not library.charged_per_use(FAMILY, entry["tier"]):
        raise preset_store.Unreadable(entry["id"], "tier (paid)")
    package = package_of(entry)
    return {"id": entry["id"], "name": _text(package, "name"), "description": _text(package, "description"), "domain": package["front"]["domain"],
            "starts": "prompt", "version": package["version"], "versionId": package["versionId"], "front": package["front"]}


def offered(workflow: str) -> WorkflowDefinition | None:
    """The workflow as it is on sale now, or None when nobody offers one with this id."""
    if preset_store.family_of(workflow) != FAMILY:
        return None
    keys()
    if preset_store.signed_in():
        try:
            entry = preset_store.get(workflow)
        except Problem as exc:
            if exc.code != "PRESET_NOT_FOUND":
                raise
            return None
    else:
        entry = next((one for one in preset_store.public_catalog(FAMILY) if one["id"] == workflow), None)
    return definition(package_of(entry)) if entry else None


def _text(package: Mapping[str, Any], field: str) -> str:
    texts = {locale: row[field] for locale, row in package["texts"].items() if field in row}
    return f.said({"zh-CN": "", "en": "", **texts}, current_locale())


# ---------------------------------------------------------------- the workflow of a package

def definition(package: Mapping[str, Any]) -> WorkflowDefinition:
    """From what a run keeps, without the cloud and without the package. Also for looking at a run that this version of the app cannot
    go on with (`need_fit`)."""
    name = _text(package, "name")
    key = (package["versionId"], current_locale(), name)
    with _lock:
        found = _built.get(key)
    if found is None:
        begin = NodeSpec(BEGIN, BEGIN, package["front"]["stages"][0]["id"], fn=lambda state: _begin(package, state), hidden=True)
        made = build.definition(
            package["front"], id=package["asset"], label=name, version=package["version"], opened=lambda: _open(package),
            summary=_text(package, "description"), before=build.Before([begin], {"_terms": dict}, _agreed), product=PRODUCT, shown=True)
        prepared = made.prepare
        made = dataclasses.replace(made, package=package, on_delete=_on_delete, ended=_ended, closed=_closed, prepare=lambda store, given: _ready(package, store, prepared(store, given)))
        with _lock:
            found = _built.setdefault(key, made)
    return found


def _agreed(store: Any, given: dict[str, Any]) -> dict[str, Any]:
    """The price a person has seen. The one of an earlier run counts for that run alone."""
    given.pop("_terms", None)
    return {"_terms": {"credits": given.pop("expectedCredits", None)}}


def _ready(package: Mapping[str, Any], store: Any, prepared: dict[str, Any]) -> dict[str, Any]:
    """Everything that can stand in the way of a run, before there is one. The cloud looks at price, subscription and balance again
    when it takes the credits."""
    from ...mcp_workflows import environment, missing

    asset, agreed = package["asset"], prepared["_terms"]["credits"]
    if not cloud_client.session_token(store):
        raise Problem(401, tr("请先登录账号"), code="AUTH_REQUIRED")
    if gaps := missing(needs_for(package["front"], prepared["input"]), environment(store)):
        raise Problem(409, tr("开始之前还要设置好：{what}", what=" ".join(gap["detail"] for gap in gaps)), code="WORKFLOW_NOT_READY", extra={"missing": gaps})
    account = cloud_client.refresh(store)
    entry = preset_store.fresh(asset)
    if entry["versionId"] != package["versionId"]:
        raise Problem(409, tr("这个工作流有新版本，请刷新后重新开始"), code="VERSION_CHANGED", extra={"versionId": entry["versionId"]})
    price = entry["price"]
    if type(agreed) is not int:
        raise Problem(422, tr("这个工作流每次 {price} 点。请在 expectedCredits 里写上你同意的点数", price=price), code="EXPECTED_CREDITS", extra={"cost": price})
    if agreed != price:
        raise Problem(409, tr("价格已变更，请刷新后重新选择"), code="PRICE_CHANGED", extra={"cost": price})
    if not account["commercial"]:
        lapsed = bool((commercial.licence_state(store)["payload"] or {}).get("subscriptionLapsed"))
        raise Problem(403, tr("需要商业授权"), code="NOT_ENTITLED", extra={
            "price": price, "subscriptionRequired": True, "subscriptionLapsed": lapsed,
            "reason": "subscription_lapsed" if lapsed else "subscription_required"})
    if account["credits"] < price:
        raise Problem(402, tr("点数不足：需要 {cost} 点，当前余额 {credits} 点", cost=price, credits=account["credits"]), code="INSUFFICIENT_CREDITS",
                      extra={"requiredCredits": price, "currentCredits": account["credits"]})
    return prepared


# ---------------------------------------------------------------- paying

def _begin(package: Mapping[str, Any], state: State) -> dict[str, Any]:
    ctx = gates.context()
    _until(ctx, lambda: _fetch(ctx, package))
    ctx.mark(ASKED, lasting=True)  # from here on the cloud may have taken the credits, whether or not its answer arrives
    use = _until(ctx, lambda: cloud_client.call(ctx.store, "POST", "/cloud/workflows/runs", {
        "run": ctx.root_run_id, "assetId": package["asset"], "versionId": package["versionId"], "expectedCredits": state["_terms"]["credits"]}))
    if ctx.marked(ENDING):  # while it was being paid for; the cloud may have looked before there was anything to end
        end(ctx.store, ctx.root_run_id)
        raise Problem(409, tr("这次制作已经结束，点数已经退回"), code="RUN_ENDED")
    ctx.log(tr("这次制作 {price} 点，重试、返工和接着做都不再扣点", price=use["price"]))
    try:
        wrapped = _until(ctx, lambda: _key(ctx, package))
        files = _Files(package, wrapped)
        files.compare()
        _read(package, files)
    except _Broken as exc:
        raise _given_back(ctx.store, ctx.root_run_id) from exc
    return {}


def _given_back(store: Any, run: str) -> Problem:
    """A package that cannot be used costs nothing. Which file was wrong stays out of the text: it is stored with the run."""
    try:
        end(store, run)
    except Problem as exc:
        return Problem(502, tr("下载到的工作流和我们签名的不一致，不能使用。点数还没有退回（{reason}），结束或删除这次制作时会退回", reason=str(exc)),
                       code="WORKFLOW_PACKAGE_BROKEN")
    return Problem(502, tr("下载到的工作流和我们签名的不一致，不能使用。点数已经退回"), code="WORKFLOW_PACKAGE_BROKEN")


def _until(ctx: Any, ask: Callable[[], T]) -> T:
    """`ask()` of our server, and again as long as its failure passes, up to the time of `wait.cloud`. A stop ends the waiting."""
    ends, told = time.monotonic() + const("wait.cloud"), float("-inf")
    while True:
        ctx.check_cancelled()
        try:
            return ask()
        except Passing as exc:
            pause = max(0.0, float(exc.extra.get("retryAfter") or PAUSE_S))
            if time.monotonic() + pause > ends:
                raise
            if time.monotonic() - told > 60:
                told = time.monotonic()
                ctx.log(tr("我们的服务器现在没有给出结果（{reason}），会自动再试", reason=str(exc)))
            ctx.cancel.wait(pause)


def end(store: Any, run: str) -> dict[str, Any]:
    """Ends the use of a run and brings the credits back, or says why they stay. Asked again it answers the same."""
    records = Records(store)
    records.once_begin(run, ENDING, lasting=True)  # before the cloud is asked, so that a payment on its way sees it
    try:
        use = _end(store, run)
    except BaseException:
        records.once_clear(run, ENDING)
        raise
    if use["state"] == "refunded":
        records.once_begin(run, ENDED, lasting=True)
    return use


def _end(store: Any, run: str) -> dict[str, Any]:
    ends = time.monotonic() + END_S
    while True:
        try:
            return cloud_client.call(store, "POST", f"/cloud/workflows/runs/{run}/end")
        except Passing as exc:
            # A calculation is at work, which takes seconds and decides whether there is something to bring back.
            pause = exc.extra.get("retryAfter")
            if pause is None or time.monotonic() + pause > ends:
                raise
            time.sleep(pause)


def use_of(store: Any, run: str) -> dict[str, Any]:
    """The state of a use as the cloud has it: "unpaid", "paid", "computing", "used" (the credits do not come back by themselves) or
    "refunded", with price, balance and dates."""
    use = cloud_client.call(store, "GET", f"/cloud/workflows/runs/{run}")
    if use["state"] == "refunded":  # also by the cloud itself, when nobody went on with it
        Records(store).once_begin(run, ENDED, lasting=True)
    return use


def _ended(store: Any, run: str) -> bool:
    return Records(store).once_get(run, ENDED) is not None


def _on_delete(store: Any, run: dict[str, Any]) -> None:
    """The credits come back first, as long as the cloud has not worked out a key step and nothing was exported. A number that never
    asked for anything, or whose use is over, needs no cloud."""
    records = Records(store)
    if run["parent_run_id"] or not records.once_get(run["run_id"], ASKED) or any(
            records.once_get(run["run_id"], key) for key in (USED, EXPORTED, ENDED)):
        return
    try:
        end(store, run["run_id"])
    except Problem as exc:
        if exc.code in ("KEY_STEP_DONE", "RUN_EXPORTED"):
            return
        why = tr("这次制作的点数还没有退回，所以没有删除。{reason}", reason=str(exc))
        raise Problem(exc.status, why, code=exc.code, extra=exc.extra) from exc


# ---------------------------------------------------------------- opening

def _open(package: Mapping[str, Any]) -> reader.Package:
    """The package for the step that is running here."""
    ctx = gates.context()
    try:
        return _read(package, _Files(package, _key(ctx, package), lambda: _fetch(ctx, package)))
    except _Broken as exc:
        preset_store.drop_version(package["asset"], package["versionId"])
        raise Problem(502, tr("本机保存的工作流和我们签名的不一致，已经删掉，接着做时会重新下载"), code="WORKFLOW_PACKAGE_BROKEN") from exc


def _read(package: Mapping[str, Any], files: _Files) -> reader.Package:
    try:
        return reader.read(files, product=PRODUCT, front=package["front"])
    except Refused as exc:
        raise _Broken from exc


def _fetch(ctx: Any, package: Mapping[str, Any]) -> None:
    def going_on(have: int, size: int) -> None:
        ctx.check_cancelled()

    with procs.turn(_fetching):
        preset_store.keep_version(package["asset"], package["blob"], going_on)


def _key(ctx: Any, package: Mapping[str, Any]) -> str:
    """The key of this run's version, wrapped for this computer. Asked for by every step; the parts of a run ask for themselves."""
    run, held, last = ctx.root_run_id, _keys.get(ctx.root_run_id), _opened.get(ctx.run_id)
    if held and held.good() and last and last[0] is ctx and last[1] == ctx.node_id and time.monotonic() - last[2] < SAME_STEP_S:
        return held.wrapped
    try:
        grant = cloud_client.call(ctx.store, "POST", f"/cloud/assets/{package['asset']}/grant?run={run}&versionId={package['versionId']}")
    except Passing as exc:
        if held and held.good():
            ctx.log(tr("连不上我们的服务器，这一步先用手里的钥匙"))
            return held.wrapped
        problem = Passing(exc.status, tr("连不上我们的服务器，这个付费工作流现在打不开。已经做好的都保留着，联网后可以接着做"), code=exc.code)
        problem.extra.update(exc.extra)
        raise problem from exc
    except Problem as exc:
        with _lock:
            _keys.pop(run, None)
        if exc.code == "RUN_ENDED":
            ctx.records.once_begin(run, ENDED, lasting=True)
        raise
    held = _Key(grant["wrappedKey"], time.time(), min(KEY_S, float(grant["grantTtl"])))
    with _lock:
        for old in [one for one, key in _keys.items() if not key.good()]:
            del _keys[old]
        for gone in [one for one, (_, _, at) in _opened.items() if time.monotonic() - at > SAME_STEP_S]:
            del _opened[gone]
        _keys[run], _opened[ctx.run_id] = held, (ctx, ctx.node_id, time.monotonic())
    return held.wrapped


class _Files(Mapping[str, bytes]):
    """The files of a package. Each is read out of the encrypted file when it is asked for, and handed out only when it is the signed
    one."""

    def __init__(self, package: Mapping[str, Any], wrapped: str, fetch: Callable[[], None] = lambda: None):
        self._package, self._wrapped = package, wrapped
        fetch()  # it may have made room for something else since the last step
        with self._zip() as packed:
            listed = packed.read(FILES)
        if hashlib.sha256(listed).hexdigest() != package["files"]:
            raise _Broken
        self._listed: dict[str, str] = json.loads(listed)

    def _zip(self) -> _Zip:
        return _Zip(self._package["asset"], self._package["versionId"], self._wrapped)

    def __getitem__(self, path: str) -> bytes:
        signed_as = self._listed[path]
        with self._zip() as packed:
            content = packed.read(path)
        if hashlib.sha256(content).hexdigest() != signed_as:
            raise _Broken
        return content

    def __iter__(self) -> Iterator[str]:
        return iter(self._listed)

    def __len__(self) -> int:
        return len(self._listed)

    def __contains__(self, path: object) -> bool:
        return path in self._listed

    def compare(self) -> None:
        """Every file is the signed one, none is missing and none was added. A large file goes by in pieces."""
        with self._zip() as packed:
            if sorted(packed.namelist()) != sorted([*self._listed, *reader.SIGNING]):
                raise _Broken
            for path, signed_as in self._listed.items():
                with packed.open(path) as content:
                    if hashlib.file_digest(content, "sha256").hexdigest() != signed_as:
                        raise _Broken


class _Zip:
    """The archive in the encrypted file, for one look into it. What does not open or does not fit together is `_Broken`."""

    def __init__(self, asset: str, version_id: str, wrapped: str):
        self._what = asset, version_id, wrapped

    def __enter__(self) -> zipfile.ZipFile:
        try:
            self._payload = preset_store.open_version(*self._what)
        except Problem as exc:
            raise _Broken from exc
        try:
            self._packed = zipfile.ZipFile(self._payload)
        except (zipfile.BadZipFile, crypto.IntegrityError) as exc:
            self._payload.close()
            raise _Broken from exc
        return self._packed

    def __exit__(self, kind: Any, exc: BaseException | None, trace: Any) -> None:
        self._packed.close()
        self._payload.close()
        if isinstance(exc, (zipfile.BadZipFile, crypto.IntegrityError, KeyError, EOFError)):
            raise _Broken from exc


# ---------------------------------------------------------------- the steps on our server

def calculate(ctx: Any, step: str, calculation: str, values: Any) -> Any:
    """The answer of our server for one step. Nothing weaker takes its place when it cannot be had."""
    try:
        done = _until(ctx, lambda: cloud_client.call(
            ctx.store, "POST", f"/cloud/workflows/runs/{ctx.root_run_id}/calculations/{calculation}", {"step": step, "values": values}, timeout=60.0))
    except Passing as exc:
        raise Problem(503, tr("这一步在我们的服务器上计算，等了 {minutes} 分钟还没有结果。已经做好的都保留着，稍后可以接着做", minutes=f"{const('wait.cloud') / 60:.3g}"),
                      code="CLOUD_STEP_AWAY") from exc
    ctx.records.once_begin(ctx.root_run_id, USED, lasting=True)
    return done["answer"]


# ---------------------------------------------------------------- handing the result over

def export(ctx: Any) -> None:
    """Every step that lets something of the result out of the run calls this first: when all that can go wrong with the content is
    behind it, and nothing has left yet. Without a yes of the cloud nothing leaves. A run that was not paid for needs none. A kind or
    an operation that calls this says so with `exports`, so that the reader sees what stands behind it."""
    run = ctx.root_run_id
    if ctx.records.run(run)["package"] is None or ctx.records.once_get(run, EXPORTED):
        return
    ctx.records.once_begin(run, EXPORTING, lasting=True)
    try:
        _until(ctx, lambda: cloud_client.call(ctx.store, "POST", f"/cloud/workflows/runs/{run}/export"))
    except Passing as exc:
        raise Problem(503, tr("我们的服务器没有回答，所以还没有交付任何东西。已经做好的都保留着，联网后可以接着做，不再扣点数"),
                      code="EXPORT_UNANSWERED") from exc
    ctx.records.once_begin(run, EXPORTED, lasting=True)


def _closed(store: Any, run: dict[str, Any], sure: bool) -> Problem | None:
    """An export ends the making. When the app has not heard what became of one, the cloud knows it."""
    records, number = Records(store), run["run_id"]
    if sure and records.once_get(number, EXPORTING) and not records.once_get(number, EXPORTED) and use_of(store, number).get("exportedAt"):
        records.once_begin(number, EXPORTED, lasting=True)
    if not records.once_get(number, EXPORTED):
        return None
    return Problem(409, tr("这次制作已经导出，不能再重做；导出的文件可以用别的工具修改，要重新做请再开始一次"), code="WORKFLOW_EXPORTED")
