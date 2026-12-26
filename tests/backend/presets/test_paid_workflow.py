"""Paid workflows without a cloud: what is offered, what a run keeps of its package, and what somebody outside gets to see.

The packages are signed with a key made here, the cloud is a stand-in that keeps books, and the steps make their results up. The real
cloud, its refusals and lost answers are covered in the private repository."""
from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import io
import json
import sqlite3
import types
import zipfile

import pytest
from PIL import Image
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

import workflow_package_fixture as fx
from glb_fixture import sample_glb
from workflow_fixture import RecordingBus, counter, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon import cloud_client, const, mcp_workflows, signed
from core_daemon.i18n import use_locale
from core_daemon.presets import library, store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.workflow import registry
from core_daemon.workflow.package import front as fronts, paid, read as reader
from core_daemon.workflow.runtime import WorkflowRuntime

GUIDE = "workflow.guide"
PRICE = 7
SETTLED = ("completed", "failed", "waiting_human", "cancelled")
AGREED = {"action": "approve", "formValues": {"title": "Kitchen", "lead": "cup"}}


class Shelf:
    """A signing key, the packages on sale and the books of a cloud."""

    def __init__(self, product):
        key = Ed25519PrivateKey.generate()
        self.private = key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        self.public = base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
        self.product, self.entry, self.zips, self.asked, self.paid, self.away = product, None, {}, [], {}, False
        self.cut = self.lost = 0  # so many exports never arrive, and so many answers to one get lost on their way

    def on_sale(self, version=1, change=lambda doc, files: None, sign=None, **over):
        doc, files = fx.sample()
        change(doc, files)
        files = fx.packed(doc, files)
        files["files.json"] = json.dumps({name: hashlib.sha256(body).hexdigest() for name, body in files.items()}).encode()
        front = json.loads(json.dumps(fronts.front(reader.read(files, product=self.product))))
        told = {"v": 1, "asset": GUIDE, "version": version, "minAppVersion": "0.0.1", "front": front, "files": hashlib.sha256(files["files.json"]).hexdigest(),
                "calculations": {}, **(sign or {})}
        envelope = signed.sign({"purpose": "workflow", **told}, purpose=told.get("purpose", "workflow"), domain=paid.DOMAIN, kid="one", private_key=self.private)
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as out:
            for name, body in {**files, "signature.json": b"{}"}.items():
                out.writestr(name, body)
        self.zips[f"v{version}"] = packed.getvalue()
        self.entry = {"id": GUIDE, "slug": "guide", "family": "workflow", "tier": "paid", "price": PRICE, "access": "per_use", "state": "locked", "meta": {},
                      "version": version, "versionId": f"v{version}", "blobUrl": "/b", "blobSha256": "0" * 64, "size": 9, "signature": envelope,
                      "i18n": {"zh-CN": {"name": "指南", "description": "一本指南"}, "en": {"name": "Guide", "description": "A guide"}}, **over}
        return self.entry

    def call(self, store, method, path, body=None, **_):
        self.asked.append(path)
        if self.away:
            raise paid.Passing(503, "no line", code="CLOUD_UNREACHABLE")
        if path == "/cloud/workflows/runs":
            use = self.paid.setdefault(body["run"], {"run": body["run"], "state": "paid", "price": PRICE, "credits": 100 - PRICE})
            return use
        if method == "GET" and path.startswith("/cloud/workflows/runs/"):
            return {"exportedAt": None, **self.paid[path.split("/")[-1]]}
        if path.endswith("/export"):
            self.cut -= 1
            if self.cut >= 0:
                raise paid.Passing(503, "no line", code="CLOUD_UNREACHABLE")
            use = self.paid[path.split("/")[-2]]
            use.update(state="used", exportedAt=use.get("exportedAt", len(self.asked)))
            self.lost -= 1
            if self.lost >= 0:
                raise paid.Passing(503, "no line", code="CLOUD_UNREACHABLE")
            return use
        if path.endswith("/end"):
            return {**self.paid.get(path.split("/")[-2], {}), "state": "refunded"}
        if "/grant?" in path:
            return {"wrappedKey": "k", "grantTtl": 3600}
        raise AssertionError(path)


@pytest.fixture
def shelf(rt, monkeypatch, tmp_path):  # noqa: F811
    acting = fx.Acting()
    one = Shelf(acting.product)
    one.acting = acting
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"keys": [{"kid": "one", "publicKey": one.public}]}))
    monkeypatch.setattr(paid, "KEYS_FILE", keys)
    monkeypatch.setattr(paid, "PRODUCT", acting.product)
    monkeypatch.setattr(preset_store, "signed_in", lambda: True)
    monkeypatch.setattr(preset_store, "catalog", lambda family, refresh=False: [one.entry])
    monkeypatch.setattr(preset_store, "get", lambda asset: one.entry)
    monkeypatch.setattr(preset_store, "fresh", lambda asset: one.entry)
    monkeypatch.setattr(preset_store, "keep_version", lambda asset, blob, progress=None: None)
    monkeypatch.setattr(preset_store, "open_version", lambda asset, version, key: io.BytesIO(one.zips[version]))
    monkeypatch.setattr(cloud_client, "session_token", lambda store: "token")
    monkeypatch.setattr(cloud_client, "refresh", lambda store: {"commercial": True, "credits": 100})
    monkeypatch.setattr(cloud_client, "call", one.call)
    monkeypatch.setattr(mcp_workflows, "environment", lambda store: {name: {"ok": True, "detail": ""} for name in (
        "agentCli", "modelWebsites", "dialogueModel", "imageChannel", "imageChannelShape", "imageChannelClear", "blender",
        "appWindow", "signedIn")})
    preset_store.attach(rt.store)
    monkeypatch.setattr(paid, "_built", {})
    registry.register(fx.voice())  # the workflow of the app that the sample has a part made by
    yield one
    registry.unregister("demo.voice")
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


def settled(runtime, run_id):
    # A whole run with its parts, which writes to the disk at every step: only a run that stands still takes this long.
    wait_for(lambda: runtime.records.run(run_id)["status"] in SETTLED, timeout=120)
    return runtime.records.run(run_id)


def begun(rt, **form):  # noqa: F811
    run = rt.start(GUIDE, {**fx.FORM, "expectedCredits": PRICE, **form})["run_id"]
    settled(rt, run)
    return run


def ended(rt, run):  # noqa: F811
    """How the run ended, with every question answered on the way."""
    for _ in range(8):
        if settled(rt, run)["status"] != "waiting_human":
            break
        rt.resume(run, AGREED, "in_app")
    return rt.records.run(run)


def finished(rt, run):  # noqa: F811
    assert ended(rt, run)["status"] == "completed", rt.records.run(run)["error"]


# ---------------------------------------------------------------- what is offered

def test_without_our_key_no_paid_workflow_is_offered_and_naming_one_says_why(shelf):
    shelf.on_sale()
    paid.KEYS_FILE.unlink()
    assert library.listing("workflow") == {"presets": [], "skipped": 0}
    with pytest.raises(Problem) as refused:
        registry.get(GUIDE)
    assert refused.value.code == "WORKFLOW_KEYS_MISSING"
    paid.KEYS_FILE.write_text("{")
    with pytest.raises(Problem) as broken:  # an installation that is damaged is no app without paid workflows
        registry.get(GUIDE)
    assert broken.value.code == "WORKFLOW_KEYS_CORRUPT"


def test_the_app_ships_without_a_key_it_made_up():
    """Until the owner puts the public key there, nothing paid is offered. When it is there, it has to be readable."""
    if paid.KEYS_FILE.is_file():
        assert paid.keys()


@pytest.mark.parametrize("sign, over, code", [
    ({"asset": "workflow.other"}, {}, "WORKFLOW_UNTRUSTED"), ({"version": 2}, {}, "WORKFLOW_UNTRUSTED"), ({"more": 1}, {}, "WORKFLOW_UNTRUSTED"),
    ({"purpose": "skill_package"}, {}, "WORKFLOW_UNTRUSTED"), ({}, {"signature": None}, "WORKFLOW_UNTRUSTED"),
    ({}, {"i18n": {"en": {"name": "Guide"}}}, "PRESET_UNREADABLE"), ({}, {"blobSha256": ""}, "PRESET_UNREADABLE"), ({}, {"tier": "free", "price": 0, "access": "granted"}, "PRESET_UNREADABLE"),
])
def test_an_entry_that_is_not_what_we_signed_is_counted_and_never_starts(shelf, rt, sign, over, code):  # noqa: F811
    shelf.on_sale(sign=sign, **over)
    assert library.listing("workflow") == {"presets": [], "skipped": 1}
    with pytest.raises(Problem) as refused:
        begun(rt)
    assert refused.value.code == code and rt.records.runs(domain=None) == [] and shelf.asked == []


@pytest.mark.parametrize("sign, code", [
    ({"minAppVersion": "99.0.0"}, "WORKFLOW_NEEDS_UPDATE"),
    ({"front": {"kinds": {"dream": 1}}}, "WORKFLOW_NEEDS_UPDATE"), ({"front": {"platforms": ["toaster-x1"]}}, "WORKFLOW_PLATFORM"),
])
def test_what_this_app_cannot_carry_out_is_not_mentioned_and_naming_it_says_why(shelf, sign, code):
    whole = json.loads(shelf.on_sale()["signature"]["payload"])["front"]
    shelf.on_sale(sign={**sign, **({"front": {**whole, **sign["front"]}} if "front" in sign else {})})
    assert library.listing("workflow") == {"presets": [], "skipped": 0}
    with pytest.raises(Problem) as refused:
        registry.get(GUIDE)
    assert refused.value.code == code


def test_a_kind_without_a_run_keeps_a_package_off_the_list_and_no_switch_does(shelf, monkeypatch):
    shelf.on_sale()
    assert len(library.listing("workflow")["presets"]) == 1
    kinds = {name: dataclasses.replace(kind, run=None) if name == "ask" else kind for name, kind in shelf.product.kinds.items()}
    monkeypatch.setattr(paid, "PRODUCT", dataclasses.replace(shelf.product, kinds=kinds))
    assert library.listing("workflow") == {"presets": [], "skipped": 0}
    with pytest.raises(Problem) as refused:
        registry.get(GUIDE)
    assert refused.value.code == "WORKFLOW_KIND_WITHOUT_RUN" and refused.value.extra["lacking"] == ["kind ask"]


def test_a_version_older_than_one_that_was_offered_here_is_refused(shelf):
    shelf.on_sale(version=3)
    assert len(library.listing("workflow")["presets"]) == 1
    shelf.on_sale(version=2)
    assert library.listing("workflow") == {"presets": [], "skipped": 1}
    shelf.on_sale(version=4)
    assert library.listing("workflow")["presets"][0]["version"] == 4


def test_the_name_is_in_the_language_of_the_request(shelf):
    shelf.on_sale()
    for locale, name in (("zh-CN", "指南"), ("zh-TW", "指南"), ("en", "Guide"), ("fr", "Guide")):
        with use_locale(locale):
            assert library.listing("workflow")["presets"][0]["name"] == registry.get(GUIDE).label == name


# ---------------------------------------------------------------- what a run keeps

def test_a_run_and_its_parts_keep_the_package_they_began_with(shelf, rt):  # noqa: F811
    shelf.on_sale()
    run = begun(rt)
    finished(rt, run)
    tree = [one for one in rt.records.runs(parents_only=False, domain=None) if one["root_run_id"] == run]
    parts = [one for one in tree if one["parent_run_id"] and one["workflow_id"] == GUIDE]
    assert len(parts) >= 3 and shelf.paid.keys() == {run} and shelf.asked.count("/cloud/workflows/runs") == 1
    kept = rt.records.run(run)["package"]
    assert set(kept) == {"asset", "versionId", "version", "texts", "front", "files", "blob"} and all(one["package"] == kept for one in parts)
    spoken = [one for one in tree if one["workflow_id"] == "demo.voice"]
    assert spoken and all(one["package"] is None and registry.of_run(one).id == "demo.voice" for one in spoken)  # its steps are not in the package
    assert len({int(one.split("=")[1].split("&")[0] == run) for one in shelf.asked if "/grant?" in one}) == 1  # parts ask with the number of the whole
    # Built again from that alone, by another process: no list, no line to the cloud, no key file.
    shelf.away, shelf.entry = True, None
    paid.KEYS_FILE.unlink()
    paid._built.clear()
    asked = len(shelf.asked)
    for one in (run, *(part["run_id"] for part in parts)):
        record = rt.records.run(one)
        assert registry.of_run(record).package == kept and rt.summary(record)["fits"] is True and rt.detail(one)["workflowLabel"] == "指南"
    assert len(shelf.asked) == asked


def test_runs_of_several_versions_stand_side_by_side(shelf, rt):  # noqa: F811
    def longer(doc, files):
        fx.step(doc, "order")["label"] = {"zh-CN": "新的排法", "en": "A new order"}

    shelf.on_sale()
    old = begun(rt)
    shelf.on_sale(version=2, change=longer)
    new = begun(rt)
    label = lambda run: next(node["label"] for node in rt.detail(run)["nodes"] if node["id"] == "order")  # noqa: E731
    assert label(new) == "新的排法" != label(old)
    finished(rt, old)  # with its own version, although it is no longer on sale
    assert rt.records.run(old)["workflow_version"] == 1 and rt.records.run(new)["workflow_version"] == 2


def test_a_stopped_run_goes_on_after_the_app_started_again_and_is_paid_once(shelf, rt):  # noqa: F811
    shelf.on_sale()
    run = begun(rt)
    rt.close()
    paid._built.clear()
    again = WorkflowRuntime(Store(rt.store.root), bus=RecordingBus())
    try:
        again.startup()
        finished(again, run)
        assert list(shelf.paid) == [run]
    finally:
        again.close()


def test_a_library_from_before_gets_the_new_column(tmp_path):
    from core_daemon.workflow.records import Records

    store = Store(tmp_path / "data")
    Records(store).runs()
    path = next(path for path in store.root.rglob("*.db") if "workflow_runs" in {row[0] for row in sqlite3.connect(path).execute("SELECT name FROM sqlite_master")})
    with sqlite3.connect(path) as con:
        con.execute("ALTER TABLE workflow_runs DROP COLUMN package_json")
    assert Records(Store(tmp_path / "data")).runs() == []
    assert "package_json" in {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(workflow_runs)")}


def test_the_number_of_a_run_is_no_guess(shelf, rt):  # noqa: F811
    shelf.on_sale()
    first, second = begun(rt), begun(rt)
    tails = [run.rpartition("-")[2] for run in (first, second)]
    assert all(len(tail) == 20 and int(tail, 16) >= 0 for tail in tails) and tails[0] != tails[1]


# ---------------------------------------------------------------- what an agent from outside sees

def test_whoever_names_a_part_is_told_of_the_whole_and_nothing_of_the_package(shelf, rt, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mcp_workflows, "_services", lambda store: types.SimpleNamespace(runtime=rt, records=rt.records))
    shelf.on_sale()
    run = begun(rt)
    waiting = mcp_workflows.detail(rt.store, run)
    assert (waiting["status"], waiting["price"], waiting["workflowName"]) == ("waiting_for_person", PRICE, "指南") and waiting["waitingFor"]
    finished(rt, run)
    parts = [one["run_id"] for one in rt.records.runs(parents_only=False, domain=None) if one["root_run_id"] == run and one["run_id"] != run]
    told = [ask(rt.store, one) for one in (run, *parts) for ask in (mcp_workflows.status, mcp_workflows.detail)]
    assert parts and all(one == told[0] for one in told) and told[0]["runId"] == run
    shown = json.dumps([waiting, *told], ensure_ascii=False)
    front = rt.records.run(run)["package"]["front"]
    said = [text for graph in front["graphs"].values() for step in graph["steps"] for text in (step["id"], *step["label"].values())]
    assert not [text for text in said if f'"{text}"' in shown] and not {"stages", "outputs", "feed", "step", "reviews", "parts", "digest"} & set(told[0])


def test_naming_a_part_stops_the_whole_run(shelf, rt, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mcp_workflows, "_services", lambda store: types.SimpleNamespace(runtime=rt, records=rt.records))
    shelf.on_sale()
    run = begun(rt)
    child = copy.deepcopy(rt.records.run(run))
    monkeypatch.setattr(mcp_workflows, "_find", lambda store, run_id: {**child, "run_id": run_id, "package": None, "root_run_id": run})
    assert mcp_workflows.cancel(rt.store, "a-part")["status"] == "cancelled" == rt.records.run(run)["status"]
    assert shelf.asked.count(f"/cloud/workflows/runs/{run}/end") == 0  # a stop is no end: what was paid for stays paid


def test_the_page_is_told_what_a_paid_run_is_and_that_a_refunded_one_is_over(shelf, rt):  # noqa: F811
    shelf.on_sale()
    run = begun(rt)
    told = rt.detail(run)
    assert (told["paid"], told["ended"], told["closed"], told["refundUntil"]) == (True, False, False, ["measure"])
    rt.cancel(run)
    settled(rt, run)
    assert rt.summary(rt.records.run(run))["recoverable"] is True
    # The cloud has given the credits back by itself; the app learns of it when it asks.
    shelf.paid[run]["state"] = "refunded"
    assert paid.use_of(rt.store, run)["state"] == "refunded"
    told = rt.detail(run)
    assert (told["paid"], told["ended"], told["recoverable"], told["restartable"]) == (True, True, False, True)
    assert not [node["id"] for node in told["nodes"] if node["canRedo"]]
    # One that nobody pays for says nothing of it.
    registry.register(fx.voice())
    free = rt.start("demo.voice", {"text": "a", "aloud": True})["run_id"]
    assert settled(rt, free)["status"] == "completed"
    told = rt.detail(free)
    assert (told["paid"], told["ended"], told["closed"], told["refundUntil"]) == (False, False, False, [])


def test_what_is_missing_names_every_way_to_get_it():
    nothing = {name: {"ok": False, "detail": f"no {name}"} for name in ("agentCli", "dialogueModel", "blender")}
    assert mcp_workflows.missing((("dialogueModel", "agentCli"), ("blender",)), nothing) == [
        {"needs": "dialogueModel or agentCli", "anyOf": ["dialogueModel", "agentCli"], "detail": "no dialogueModel / no agentCli"},
        {"needs": "blender", "anyOf": ["blender"], "detail": "no blender"}]


def test_deleting_ends_the_use_and_no_answer_keeps_the_run(shelf, rt):  # noqa: F811
    shelf.on_sale()
    run = begun(rt)
    rt.cancel(run)
    shelf.away = True
    with pytest.raises(Problem, match="没有删除"):
        rt.delete(run)
    assert rt.records.run(run) is not None
    shelf.away = False
    rt.delete(run)
    assert rt.records.run(run) is None and shelf.asked[-1] == f"/cloud/workflows/runs/{run}/end"


# ---------------------------------------------------------------- handing the result over

@pytest.fixture
def exporting(shelf, monkeypatch):
    """The made-up steps that let something out ask as the real ones do. What went out, and what the cloud had noted by then."""
    out = []

    def lets_out(step):
        paid.export(step.ctx)
        out.append((step.id, shelf.paid[step.ctx.root_run_id].get("exportedAt")))
        return fx.made_up(step.result, step.id)

    shelf.acting.answers.update({name: lets_out for name in ("keep", "also", "hand")})
    monkeypatch.setattr(paid, "PAUSE_S", 0.0)
    return out


def exports(shelf):
    return [path for path in shelf.asked if path.endswith("/export")]


def redone(rt, run, step):  # noqa: F811
    """The code with which doing a step again is refused, None when it is done."""
    try:
        rt.rollback(run, node_id=step)
    except Problem as exc:
        return exc.code


def test_the_cloud_is_told_of_an_export_and_asked_until_it_answers(shelf, rt, exporting):  # noqa: F811
    shelf.on_sale()
    run = begun(rt)
    shelf.lost = 2
    finished(rt, run)
    assert exports(shelf) == [f"/cloud/workflows/runs/{run}/export"] * 3 and len(exporting) == 1 and exporting[0][1]
    rt.delete(run)  # the charge is final, so there is nothing to bring back
    assert rt.records.run(run) is None and not [path for path in shelf.asked if path.endswith("/end")]


def test_an_export_ends_the_making_and_before_it_everything_is_free(shelf, rt, exporting):  # noqa: F811
    shelf.on_sale()
    run = begun(rt)
    assert [node["id"] for node in rt.detail(run)["nodes"] if node["canRedo"]] and redone(rt, run, "plan") is None
    finished(rt, run)
    asked, ran, status = len(shelf.asked), len(shelf.acting.calls), rt.records.run(run)["status"]
    detail = rt.detail(run)
    assert detail["closed"] is True and detail["ended"] is False
    assert not [step for step in (*detail["nodes"], *(one for part in detail["children"] for one in part["steps"])) if step["canRedo"]]
    page = next(part["id"] for part in detail["children"] if part["graph"] == "page")
    assert {redone(rt, *one) for one in ((run, "plan"), (run, "arrange"), (run, "hand"), (run, "paint"), (page, "paint"))} == {"WORKFLOW_EXPORTED"}
    # The records know it, so nobody was asked, and nothing has happened.
    assert len(shelf.asked) == asked and len(shelf.acting.calls) == ran and rt.records.run(run)["status"] == status == "completed"
    assert shelf.asked.count("/cloud/workflows/runs") == 1 and len(exporting) == 1


def test_what_stands_behind_an_export_is_still_carried_out(shelf, rt, exporting):  # noqa: F811
    lets_out, broken = shelf.acting.answers["also"], [RuntimeError("no room")]

    def also(step):
        if broken:
            raise broken.pop()
        return lets_out(step)

    shelf.acting.answers["also"] = also
    shelf.on_sale()
    run = begun(rt, context={"assetId": rt.store.import_bytes(sample_glb(), "stand.glb", source="mcp")["id"]})
    assert ended(rt, run)["status"] == "failed" and [name for name, _ in exporting] == ["keep"]
    assert redone(rt, run, "arrange") == redone(rt, run, "also") == "WORKFLOW_EXPORTED"
    # The page learns it from the run itself, and offers to go on.
    told = rt.detail(run)
    assert told["closed"] and told["recoverable"] and not any(node["canRedo"] for node in told["nodes"])
    rt.recover(run)
    finished(rt, run)
    assert [name for name, _ in exporting] == ["keep", "also", "hand"] and len({at for _, at in exporting}) == 1 and len(exports(shelf)) == 1


@pytest.mark.parametrize("arrived", [False, True])
def test_without_an_answer_nothing_leaves_and_the_cloud_is_asked_whether_the_making_is_over(shelf, rt, exporting, monkeypatch, arrived):  # noqa: F811
    monkeypatch.setitem(const.ENTRIES["wait.cloud"], "value", 0)
    monkeypatch.setattr(paid, "PAUSE_S", 1.0)
    shelf.on_sale()
    run = begun(rt)
    shelf.lost, shelf.cut = int(arrived), int(not arrived)
    stopped = ended(rt, run)
    assert stopped["status"] == "failed" and "还没有交付任何东西" in stopped["error"] and exporting == []
    shelf.away = True  # nobody knows, so nothing is done that the cloud might refuse later
    assert redone(rt, run, "arrange") == "CLOUD_UNREACHABLE" and rt.records.run(run)["status"] == "failed"
    shelf.away = False
    if arrived:
        assert redone(rt, run, "arrange") == "WORKFLOW_EXPORTED"
        rt.recover(run)
    else:
        assert redone(rt, run, "arrange") is None
    finished(rt, run)
    assert len(exporting) == 1 and redone(rt, run, "arrange") == "WORKFLOW_EXPORTED"
    # Whoever has heard of the export by asking does not tell the cloud again.
    assert (len(exports(shelf)), shelf.acting.order().count("arrange")) == ((1, 1) if arrived else (2, 2))


def test_an_agent_fills_in_the_form_with_paths_and_the_price(shelf, rt, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(mcp_workflows, "_services", lambda store: types.SimpleNamespace(runtime=rt, records=rt.records))
    shelf.on_sale()
    front = json.loads(shelf.entry["signature"]["payload"])["front"]
    account = {"signedIn": True, "commercial": True, "credits": 3}
    row = mcp_workflows._paid_row(library.listing("workflow")["presets"][0], mcp_workflows.environment(rt.store), account)
    assert row["paid"] == {"price": PRICE, "credits": 3} and [gap["needs"] for gap in row["missing"]] == ["credits"] and set(row["options"]) == set(front["input"]) - {"stand"}
    assert row["options"]["request"]["required"] is True and "path of a file" in row["options"]["references"]["file"].lower()
    picture = tmp_path / "cup.png"
    Image.new("RGB", (8, 8), "white").save(picture)
    ask = lambda options, **more: mcp_workflows.run(rt.store, front["domain"], "Things in a kitchen", None, None, options, workflow=GUIDE, **more)  # noqa: E731
    good = {"binding": "folded", "spoken": True, "references": [str(picture)]}
    with pytest.raises(Problem) as refused:
        ask(good)
    assert refused.value.code == "EXPECTED_CREDITS" and refused.value.extra["cost"] == PRICE and shelf.paid == {}
    with pytest.raises(ValueError, match="no option colour"):
        ask({**good, "colour": "red"}, expected_credits=PRICE)
    with pytest.raises(ValueError, match="given among the options already"):
        ask({**good, "request": "Other things"}, expected_credits=PRICE)
    told = ask(good, expected_credits=PRICE)
    given = rt.records.run(told["runId"])["input"]["input"]
    assert given["request"] == "Things in a kitchen" and [one["type"] for one in given["references"]] == ["picture"]
    settled(rt, told["runId"])


def test_a_paid_workflow_makes_and_changes_like_the_one_of_the_app_beside_it(shelf, rt, monkeypatch):  # noqa: F811
    """What is marked in the workshop, or named as `target` by an agent from outside, is changed; without it something new is made."""
    monkeypatch.setattr(mcp_workflows, "_services", lambda store: types.SimpleNamespace(runtime=rt, records=rt.records))
    monkeypatch.setattr(mcp_workflows, "_flow", lambda workshop: dataclasses.replace(registry.find("demo.voice"), domain=workshop))
    shelf.on_sale()
    row = mcp_workflows._paid_row(library.listing("workflow")["presets"][0], mcp_workflows.environment(rt.store),
                                  {"signedIn": True, "commercial": True, "credits": 100})
    assert row["takesTarget"] and "stand" not in row["options"] and "needsTarget" not in row
    lacking = {**mcp_workflows.environment(rt.store), "agentCli": {"ok": False, "detail": "no agent"}}
    assert [gap["needs"] for gap in mcp_workflows._paid_row(library.listing("workflow")["presets"][0], lacking, {
        "signedIn": True, "commercial": True, "credits": 100})["missingForTarget"]] == ["agentCli"]

    stand = rt.store.import_bytes(sample_glb(), "stand.glb", source="local")["id"]
    ask = lambda **more: mcp_workflows.run(rt.store, "model_3d", "Things in a kitchen", None, None, {"binding": "folded", "spoken": True, **more.pop("options", {})},  # noqa: E731
                                           workflow=GUIDE, expected_credits=PRICE, **more)["runId"]
    with pytest.raises(ValueError, match="no option stand"):
        ask(options={"stand": stand})
    new, change = ask(), ask(target=stand)
    rows = {name: rt.records.run(run) for name, run in (("new", new), ("change", change))}
    assert rows["new"]["input"]["input"]["stand"] is None and "context" not in rows["new"]["input"]
    assert rows["change"]["input"]["input"]["stand"] == stand and rows["change"]["input"]["context"] == {"assetId": stand}
    steps = {name: {node["id"] for node in rt.detail(run)["nodes"]} for name, run in (("new", new), ("change", change))}
    assert steps["change"] - steps["new"] == {"build", "keep", "also"} and not steps["new"] - steps["change"]
    for run in (new, change):
        finished(rt, run)
    assert shelf.acting.order().count("build") == 1 and shelf.acting.order().count("hand") == 2

    # Again from the start it is the same change, until something else is marked.
    other = rt.store.import_bytes(sample_glb(), "another.glb", source="local")["id"]
    settled(rt, again := rt.start_again(change, None, {"expectedCredits": PRICE})["run_id"])
    assert rt.records.run(again)["input"]["context"] == {"assetId": stand}
    settled(rt, again := rt.start_again(change, None, {"expectedCredits": PRICE, "context": {"assetId": other}})["run_id"])
    assert rt.records.run(again)["input"]["input"]["stand"] == other
