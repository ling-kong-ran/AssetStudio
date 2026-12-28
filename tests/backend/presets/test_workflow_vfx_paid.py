"""A paid effect handed to the effects workflow stays what it is: whoever may use it can check, change, finish and package
it, no clear copy of its design lies on disk, and what comes out is tied to the account like the preset itself. An effect
of one's own and a free preset go through as before. A real HTTP cloud on loopback; the design model, the image provider
and the browser are fakes."""
from __future__ import annotations

import base64
import json
import time
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cloud_fixture import _serve, make_cloud, preset_account, seed_vfx_preset
from core_daemon import api, cloud_client, designing, vfx_library
from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.vfx import parts, sift
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.vfx_steps import library
from test_workflow_vfx_graph import CATEGORY, FADES, LEFT, RED, clip, drive, halves, is_, judged, match, pending, png, runtime, said, scene, state_of, still, wait, watched, world  # noqa: F401  (fixtures)
from vfx_designs import textured

TOKEN = "local-token-0123456789abcdef0123"
PAID, FREE, OWN = ("AS_PAID_WORKFLOW_MARKER_51D7", "AS_FREE_WORKFLOW_MARKER_9A22", "AS_OWN_WORKFLOW_MARKER_7C40")
UNLOCKED = ("vfx.paid_dome", "model.paid_model_prop", "motion.paid_motion_combo")  # the last two: test_paid_origin_kept.py


def marked(marker: str) -> dict:
    """A design with a picture of its own, and words in it that a clear copy would give away."""
    graph = deepcopy(textured("shield")["graph"])
    graph["layers"][0]["name"] = graph["textures"]["ramp"]["prompt"] = marker
    return graph


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    made = make_cloud(tmp_path_factory.mktemp("workflow_vfx_cloud"), patch)
    stop = _serve(made)
    made.open_subscriptions()
    seed_vfx_preset(made, "paid_dome", marked(PAID), tier="paid", price=10)
    seed_vfx_preset(made, "free_dome", marked(FREE), tier="free")
    try:
        yield made
    finally:
        stop()
        patch.undo()


@pytest.fixture
def store(shop, tmp_path, monkeypatch):
    """The data folder of a subscriber who unlocked what these tests use; `runtime` and `world` use it too."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", shop.url)
    store = Store(tmp_path / "client")
    store.account_id = preset_account(shop, store, plan="commercial", unlocks=UNLOCKED)
    preset_store.configure(store=store, root=None, client=None, cache_limit=None, pinned=True)
    preset_store.invalidate_catalog()
    yield store
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


@pytest.fixture
def web(store):
    with TestClient(api.create_app(store, TOKEN), headers={"Authorization": "Bearer " + TOKEN}) as client:
        yield client


def lapse(shop, store) -> None:
    from assetstudio_cloud import cloud_accounts

    cloud_accounts.adjust_account(shop.store, store.account_id, plan="free", plan_expires_at=int(time.time()) - 60)
    cloud_client.refresh(store)


def hand_over(runtime, graph, origin=None, *, mode="key", **given):
    """What the workshop sends when a person hands the selected effect to the workflow."""
    data = {"prompt": "Dome", "name": "Dome", "category": CATEGORY, "color": "#3366ff", "graph": graph, **given}
    if origin is not None:
        data["originPreset"] = origin
    return runtime.start("vfx.standard", data, policy={"mode": mode})["run_id"]


def kept(store, runtime, run_id: str) -> str:
    """Everything this computer keeps: the files as they are, and what the workflow holds in its database, unpacked."""
    graph, config = runtime._graph(runtime.records.run(run_id)), runtime._config(run_id)
    rows = [runtime.records.run(run_id), runtime.records.events(run_id), runtime.records.pending_interrupts(run_id),
            [[snap.values, [[task.interrupts, task.result] for task in snap.tasks]] for snap in graph.get_state_history(config)]]
    files = [path.read_bytes().decode("latin-1") for path in sorted(store.root.rglob("*"))
             if path.is_file() and path.suffix != ".zip"]  # a package was given out, with the account's leave
    return json.dumps(rows, ensure_ascii=False, default=str) + "\n".join(files)


def pictures(graph) -> list[str]:
    return [entry["url"] for entry in graph["textures"].values()]


def leaks(store, runtime, run_id, graph) -> list[str]:
    text = kept(store, runtime, run_id)
    raw = [base64.b64decode(url.partition(",")[2]).decode("latin-1") for url in pictures(graph)]
    return [name for name, found in (("design", PAID in text), ("picture", any(url in text for url in pictures(graph))),
                                     ("picture file", any(data in text for data in raw))) if found]


def delivered(store, runtime, run_id):
    """The row of the library and the file it names, as the workshop opens it."""
    row = next(item for item in library.finished(store, runtime.records, None)["items"] if item["id"] == run_id)
    folder = store.root / "workflow_runs" / row["runId"]
    return row, folder / row["file"]


def test_a_paid_design_is_checked_finished_and_packaged_without_a_clear_copy(shop, store, runtime, web):
    graph = vfx_library.design("paid_dome")["graph"]
    graph["layers"][1]["name"] = "a layer the person renamed"
    run_id = hand_over(runtime, graph, "vfx.paid_dome", engines=["godot"])
    asked = pending(runtime, run_id)["payload"]
    assert asked["data"]["effect"]["originPreset"] == "vfx.paid_dome" and "graph" not in asked["data"]
    # The stage opens what is asked about like any effect file, with the account's own leave.
    shown = web.get(f"/workflow/runs/{run_id}/files/{asked['data']['file']}")
    assert shown.status_code == 200 and PAID not in shown.text
    opened = web.post("/production/vfx/source", json=shown.json())
    assert opened.status_code == 200, opened.text
    assert opened.json()["graph"] == graph and opened.json()["originPreset"] == "vfx.paid_dome"
    assert leaks(store, runtime, run_id, graph) == []

    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed", run["error"]
    row, path = delivered(store, runtime, run_id)
    assert row["originPreset"] == "vfx.paid_dome" and run["output"]["digest"]["originPreset"] == "vfx.paid_dome"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "graph" not in saved and saved["originPreset"] == "vfx.paid_dome" and saved["name"] == "Dome"
    again = web.post("/production/vfx/source", json=saved).json()
    assert again["graph"] == graph and again["originPreset"] == "vfx.paid_dome" and again["color"] == "#3366ff"
    assert leaks(store, runtime, run_id, graph) == []

    # The package was given out by the cloud, for this item and once, and says so.
    records = shop.client.get(f"/ops/assets/exports?account={store.account_id}", headers=shop.ops).json()["exports"]
    assert [(item["assetId"], item["target"]) for item in records] == [("vfx.paid_dome", "vfx_godot")]
    with zipfile.ZipFile(path.with_name(run["output"]["digest"]["packages"][0])) as files:
        read = {name.rpartition("/")[2]: name for name in files.namelist()}
        manifest, source = (json.loads(files.read(read[name])) for name in ("manifest.json", "source.json"))
    assert (manifest["licence"], manifest["licenceUntil"]) == ("commercial", "perpetual") and manifest["accountCode"].startswith("ac_")
    assert source["originPreset"] == "vfx.paid_dome"  # opened again, it is still the paid effect


def test_changed_by_words_it_is_still_the_paid_effect(store, runtime, world, web):
    graph = vfx_library.design("paid_dome")["graph"]
    world.graph = deepcopy(graph)
    # What the compiler has to say about a design may name one of its layers, so the marker stays with the picture only.
    world.graph["layers"][0]["name"], world.graph["design"]["color"] = "wider", "#3366ff"
    del world.graph["textures"]["ramp"]["url"]  # the model never sees the bytes of a picture
    answers = iter([{"action": "revise", "note": "wider"}, {"action": "approve"}])
    run, asked = drive(runtime, hand_over(runtime, graph, "vfx.paid_dome"), lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    assert [row["data"]["effect"]["originPreset"] for row in asked] == ["vfx.paid_dome"] * 2
    assert asked[0]["data"]["file"] != asked[1]["data"]["file"]
    row, path = delivered(store, runtime, run["run_id"])
    result = web.post("/production/vfx/source", json=json.loads(path.read_text(encoding="utf-8"))).json()
    assert row["originPreset"] == result["originPreset"] == "vfx.paid_dome"
    assert result["graph"]["layers"][0]["name"] == "wider" and pictures(result["graph"]) == pictures(graph)
    assert leaks(store, runtime, run["run_id"], graph) == []


def test_held_against_a_video_a_marked_paid_effect_gives_none_of_its_layers_away(store, runtime, world, web, scene):  # noqa: F811
    graph = vfx_library.design("paid_dome")["graph"]
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    world.graph, world.far = deepcopy(graph), [40, 30, 35]
    world.graph["design"]["color"] = "#3366ff"
    del world.graph["textures"]["ramp"]["url"]
    world.layers = [{"seconds": 0.5, "mark": 1, "layers": {PAID: {"covers": [0.1, 0.2]}}, "unseen": []}]
    answers = iter([{"action": "review"}, {"action": "review"}, {"action": "fallback"}, {"action": "approve"}])
    given = {"prompt": "wider", "context": {"itemId": "dome"}, "attachments": clip(store)}
    run, asked = drive(runtime, runtime.start("vfx.standard", given, policy={"mode": "key"})["run_id"], lambda request: next(answers))
    assert run["status"] == "completed" and len(world.captures) == 3, run["error"]
    state = state_of(runtime, run["run_id"])
    assert state["preview"]["version"] == 2 and state["best"]["sealed"] == state["sealed"] and "graph" not in state["best"]
    # The model that changes the design sees its layers, the page and the files of the run do not show them.
    assert PAID in world.questions[1] and world.files[1]["alone.png"] == png(77)
    assert all("alone" not in {item["id"] for item in request["items"]} for request in asked)
    # What the checks and the notes say about a layer is kept in the clear: it gives the number of the layer.
    assert world.named == [[f"#{number}" for number in range(1, len(graph["layers"]) + 1)]] * 3
    assert run["output"]["digest"]["notices"][0].startswith("#1：")
    folder = Path(state["preview"]["alonePath"]).parent
    assert png(77) not in [path.read_bytes() for path in folder.iterdir()] and leaks(store, runtime, run["run_id"], graph) == []
    assert scene["dome"]["originPreset"] == "vfx.paid_dome" and pictures(scene["dome"]["vfx"]) == pictures(graph)


def test_what_changed_beside_the_marked_layer_of_a_paid_effect_is_counted_and_not_named(store, runtime, world, scene, monkeypatch):  # noqa: F811
    graph, model = vfx_library.design("paid_dome")["graph"], world.model
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    world.graph = deepcopy(graph)
    world.graph["layers"][0]["name"] = "wider"
    del world.graph["textures"]["ramp"]["url"]
    monkeypatch.setattr(designing, "ask_once", lambda *args, **options: {**model(*args, **options), "outside": f"{PAID} covers it"})
    given = {"prompt": "wider", "context": {"itemId": "dome", "layerId": graph["layers"][1]["id"]}}
    run, _ = drive(runtime, runtime.start("vfx.standard", given, policy={"mode": "auto"})["run_id"])
    assert run["status"] == "completed" and scene["dome"]["vfx"]["layers"][0]["name"] == "wider", run["error"]
    assert any("还改了 1 处" in said for said in run["output"]["digest"]["notices"]) and leaks(store, runtime, run["run_id"], graph) == []
    # A mark that is not there any more is refused without the names of the others.
    run, _ = drive(runtime, runtime.start("vfx.standard", {**given, "context": {"itemId": "dome", "layerId": "gone"}}, policy={"mode": "auto"})["run_id"])
    assert run["status"] == "failed" and "#1、#2" in run["error"]


def test_whoever_watches_a_paid_effect_hears_the_number_of_the_marked_layer(store, runtime, world, scene, monkeypatch):  # noqa: F811
    graph, asked = vfx_library.design("paid_dome")["graph"], watched(world, monkeypatch, FADES)
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    world.graph = deepcopy(graph)
    world.graph["layers"][0]["name"] = "fainter"
    del world.graph["textures"]["ramp"]["url"]
    given = {"prompt": "fainter", "context": {"itemId": "dome", "layerId": graph["layers"][0]["id"]}}
    run, _ = drive(runtime, runtime.start("vfx.standard", given, policy={"mode": "auto"})["run_id"])
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    assert len(asked) == 1 and 'Only the layers ["#1"] may change' in asked[0] and PAID not in asked[0]
    assert leaks(store, runtime, run["run_id"], graph) == []


def test_what_the_model_says_when_it_hands_a_paid_effect_on_is_not_written_down(store, runtime, world, scene, monkeypatch):  # noqa: F811
    def handed_on(_state):
        raise Problem(500, "an agent begins here")

    graph = vfx_library.design("paid_dome")["graph"]
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    monkeypatch.setattr(designing, "ask_once", lambda *_args, **_options: {"tools": f"{PAID} has to move"})
    monkeypatch.setitem(vars(next(node for node in vfx.NODES if node.id == "make")), "fn", handed_on)  # the graph is built when a run starts
    run_id = runtime.start("vfx.standard", {"prompt": "to the left", "context": {"itemId": "dome"}}, policy={"mode": "auto"})["run_id"]
    assert "an agent begins here" in wait(runtime, run_id)["error"]
    assert "to the left" in state_of(runtime, run_id)["notices"][0] and leaks(store, runtime, run_id, graph) == []


def test_a_marked_paid_effect_is_changed_where_it_stands_and_no_clear_copy_stays(shop, store, runtime, world, web, scene):  # noqa: F811
    graph = vfx_library.design("paid_dome")["graph"]
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    world.graph = deepcopy(graph)
    world.graph["layers"][0]["name"], world.graph["design"]["color"] = "wider", "#3366ff"
    del world.graph["textures"]["ramp"]["url"]
    run, asked = drive(runtime, runtime.start("vfx.standard", {"prompt": "wider", "context": {"itemId": "dome"}}, policy={"mode": "key"})["run_id"])
    assert run["status"] == "completed", run["error"]
    # What the model is given to change is the design itself.
    assert PAID in json.dumps(world.questions[0], default=str) and "graph" not in asked[0]["data"]
    now = scene["dome"]
    assert now["vfx"]["layers"][0]["name"] == "wider" and pictures(now["vfx"]) == pictures(graph) and now["originPreset"] == "vfx.paid_dome"
    assert run["output"]["digest"]["originPreset"] == "vfx.paid_dome" and leaks(store, runtime, run["run_id"], graph) == []

    # Without the right to use it any more the run stands where it needs the design, and what is on the stage stays.
    world.graph["layers"][0]["name"] = "wider still"
    run_id = runtime.start("vfx.standard", {"prompt": "wider still", "context": {"itemId": "dome"}}, policy={"mode": "key"})["run_id"]
    asked = pending(runtime, run_id)
    before = scene.shown("vfx")
    lapse(shop, store)
    runtime.resume(asked["run_id"], {"interruptId": asked["interrupt_id"], "action": "approve"}, "in_app")
    assert wait(runtime, run_id)["status"] == "failed" and scene.shown("vfx") == before and leaks(store, runtime, run_id, graph) == []


def test_a_change_that_cannot_be_opened_any_more_never_reaches_the_window(shop, store):
    patch = {"name": "Dome", "vfx": vfx_library.design("paid_dome")["graph"]}
    store.submit("late", {"type": "item.update", "target": "vfx", "id": "dome", "patch": patch}, origin="vfx.paid_dome")
    lapse(shop, store)
    # Without its design the change would take the one that is there away.
    assert store.claim("window") is None
    job = store.job("late")
    assert job["status"] == "failed" and job["result"]["code"] == "NOT_ENTITLED"


def test_what_is_taken_back_of_a_paid_effect_is_sealed_too(store, runtime, world, scene, monkeypatch):  # noqa: F811
    graph = vfx_library.design("paid_dome")["graph"]
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    judged(world, monkeypatch, 0.05)
    world.checks, world.graph, world.far = [match()], deepcopy(graph), [40, 30, 35]
    world.graph["design"]["color"] = "#3366ff"
    del world.graph["textures"]["ramp"]["url"]
    ask = world.model

    def model(ctx, instruction, **options):
        world.graph["layers"][0]["length"] = world.graph["design"]["seed"] = len(world.questions) + 20
        return ask(ctx, instruction, **options)

    def sifted(old, new, *given, **options):
        layer = parts.between(old, new)["layers"]
        return sift.Sifted(parts.put({"design": {"seed": new["design"]["seed"]}}, old)[0], 2, [{"change": {"layers": layer}, "farther": 2.0}])

    monkeypatch.setattr(designing, "ask_once", model)
    monkeypatch.setattr(sift, "snapshots", sifted)
    answers = iter([{"action": "review"}, {"action": "review"}, {"action": "fallback"}, {"action": "approve"}])
    given = {"prompt": "wider", "context": {"itemId": "dome"}, "attachments": [*still(store), *clip(store)]}
    run, _ = drive(runtime, runtime.start("vfx.standard", given, policy={"mode": "key"})["run_id"], lambda request: next(answers))
    assert run["status"] == "completed" and len(world.captures) == 3, run["error"]
    # The model that changes the design hears which of its layers were tried, no file of the run says it, and whoever compares two versions
    # sees nothing but pictures of the whole effect.
    told = [json.loads(question.rpartition("\n")[2]).get("lost") for question in world.questions]
    assert told[:2] == [None, None] and [row["change"]["layers"][0]["name"] for row in told[2]] == [PAID]
    state = state_of(runtime, run["run_id"])
    assert len(vfx.steps._lost(state)) == 3 and PAID not in Path(state["lost"]).read_text(encoding="utf-8")
    assert len(world.compared) == 4 and not any(PAID in question for question, _ in world.compared)
    assert leaks(store, runtime, run["run_id"], graph) == []
    assert scene["dome"]["vfx"]["design"]["seed"] >= 20 and pictures(scene["dome"]["vfx"]) == pictures(graph)


def test_a_picture_drawn_for_a_paid_design_joins_it(store, runtime, world, web):
    graph = vfx_library.design("paid_dome")["graph"]
    layer = next(row for row in graph["layers"][1:] if (row.get("look") or {}).get("mask"))
    layer["look"]["mask"] = {"type": "image", "texture": "extra", "grid": [1, 1], "cycles": 1}
    graph["textures"]["extra"] = {"prompt": "a new crack"}
    run, asked = drive(runtime, hand_over(runtime, graph, "vfx.paid_dome", mode="every"))
    assert run["status"] == "completed", run["error"]
    assert len(world.drawn) == 1 and [item["id"] for item in asked[0]["items"]] == ["extra"]  # only what was drawn here is looked at
    _, path = delivered(store, runtime, run["run_id"])
    result = web.post("/production/vfx/source", json=json.loads(path.read_text(encoding="utf-8"))).json()["graph"]
    assert result["textures"]["ramp"]["url"] == graph["textures"]["ramp"]["url"] and result["textures"]["extra"]["url"]
    assert leaks(store, runtime, run["run_id"], {"textures": {"ramp": graph["textures"]["ramp"]}}) == []


def test_a_paid_picture_that_is_drawn_anew_is_shown_to_nobody_and_the_place_of_the_reference_is(store, runtime, world, scene):  # noqa: F811
    graph = vfx_library.design("paid_dome")["graph"]
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    world.graph = deepcopy(graph)
    world.graph["design"]["color"] = "#3366ff"
    world.graph["textures"]["ramp"] = {"prompt": "a worn ring", "reference": LEFT}
    answers = iter([{"action": "approve"}, {"action": "revise", "itemDecisions": {"ramp": {"accept": False, "note": "thinner"}}}])
    given = {"prompt": "like the video", "context": {"itemId": "dome"}, "attachments": halves(store)}
    run, _ = drive(runtime, runtime.start("vfx.standard", given, policy={"mode": "every"})["run_id"], lambda request: next(answers, {"action": "approve"}))
    assert run["status"] == "completed", run["error"]
    # The first time the old picture is the one that was paid for; what was drawn here is seen by whoever draws it once more.
    (_, first), (_, second) = world.images.shown
    assert len(first) == 1 and is_(first[0], RED) and len(second) == 2 and second[0] == first[0]
    assert any("属于付费特效" in line for line in said(runtime, run["run_id"], before="方案来自"))
    result = scene["dome"]["vfx"]
    assert set(result["textures"]["ramp"]) >= {"prompt", "url"} and "reference" not in result["textures"]["ramp"] and pictures(result) != pictures(graph)
    assert scene["dome"]["originPreset"] == "vfx.paid_dome" and leaks(store, runtime, run["run_id"], graph) == []


@pytest.mark.parametrize("brightness, passed", [([0.5, 0.05], True), ([0.5, 0.4, 0.3], False)])
def test_a_marked_paid_effect_has_to_hold_against_a_still_and_gives_nothing_away(store, runtime, world, scene, monkeypatch, brightness, passed):  # noqa: F811
    graph, model, seen = vfx_library.design("paid_dome")["graph"], world.model, judged(world, monkeypatch, *brightness)
    scene.place(graph, "dome", name="Dome", color="#3366ff", originPreset="vfx.paid_dome")
    world.graph = deepcopy(graph)
    world.graph["design"]["color"] = "#3366ff"
    del world.graph["textures"]["ramp"]["url"]
    before = scene.shown("vfx")

    def changed(ctx, instruction, **options):
        world.graph["layers"][1]["name"] = f"version {len(world.questions) + 1}"
        answer = model(ctx, instruction, **options)
        return {**answer, "referenceChecks": [match()]} if "referenceChecks" in answer else answer

    monkeypatch.setattr(designing, "ask_once", changed)
    given = {"prompt": "like this", "context": {"itemId": "dome"}, "attachments": still(store)}
    run, _ = drive(runtime, runtime.start("vfx.standard", given, policy={"mode": "auto", "maxRework": 2})["run_id"])
    digest = run["output"]["digest"]
    assert run["status"] == "completed" and len(seen) == len(brightness), run["error"]
    assert (digest["passed"], digest["referenceStatus"]) == (passed, "passed" if passed else "failed")
    if passed:
        assert scene["dome"]["vfx"]["layers"][1]["name"] == f"version {len(brightness)}" and pictures(scene["dome"]["vfx"]) == pictures(graph)
    else:
        assert scene.shown("vfx") == before
    assert scene["dome"]["originPreset"] == "vfx.paid_dome" and leaks(store, runtime, run["run_id"], graph) == []


def test_without_the_right_to_use_it_nothing_starts_and_nothing_goes_on(shop, store, runtime, web):
    graph = vfx_library.design("paid_dome")["graph"]
    waiting = hand_over(runtime, graph, "vfx.paid_dome", engines=["godot"])
    asked = pending(runtime, waiting)
    file = web.get(f"/workflow/runs/{waiting}/files/{asked['payload']['data']['file']}").json()
    lapse(shop, store)
    refused = web.post("/production/vfx/source", json=file)
    assert (refused.status_code, refused.json()["code"]) == (403, "NOT_ENTITLED")
    with pytest.raises(Problem) as err:
        hand_over(runtime, graph, "vfx.paid_dome")
    assert err.value.code == "NOT_ENTITLED"
    # A run that was waiting stops at the step that needs the design, and says why.
    runtime.resume(asked["run_id"], {"interruptId": asked["interrupt_id"], "action": "approve"}, "in_app")
    run = wait(runtime, waiting)
    assert run["status"] == "failed" and run["error"] == str(err.value)
    assert not library.finished(store, runtime.records, None)["items"]
    assert not list((store.root / "workflow_runs").rglob("*.zip")) and leaks(store, runtime, waiting, graph) == []


def test_a_run_started_again_opens_the_sealed_design_of_the_first(shop, store, runtime, web):
    graph = vfx_library.design("paid_dome")["graph"]
    first, _ = drive(runtime, hand_over(runtime, graph, "vfx.paid_dome", engines=["godot"]))
    again, _ = drive(runtime, runtime.start_again(first["run_id"])["run_id"])
    assert again["status"] == "completed", again["error"]
    row, path = delivered(store, runtime, again["run_id"])
    result = web.post("/production/vfx/source", json=json.loads(path.read_text(encoding="utf-8"))).json()
    assert row["originPreset"] == result["originPreset"] == "vfx.paid_dome" and result["graph"] == graph
    assert leaks(store, runtime, first["run_id"], graph) == leaks(store, runtime, again["run_id"], graph) == []
    lapse(shop, store)
    with pytest.raises(Problem) as err:
        runtime.start_again(first["run_id"])
    assert err.value.code == "NOT_ENTITLED" and len(runtime.records.runs()) == 2


@pytest.mark.parametrize("origin", [None, "vfx.free_dome"])
def test_a_design_of_ones_own_or_of_a_free_preset_goes_through_as_before(store, runtime, web, origin):
    graph = vfx_library.design("free_dome")["graph"] if origin else marked(OWN)
    run, asked = drive(runtime, hand_over(runtime, graph, origin, engines=["godot"]))
    assert run["status"] == "completed", run["error"]
    assert "graph" not in asked[0]["data"]
    view = runtime.tree_dir(run["run_id"]) / asked[0]["data"]["file"]
    assert json.loads(view.read_text(encoding="utf-8"))["graph"]["layers"] == graph["layers"]
    row, path = delivered(store, runtime, run["run_id"])
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert row["originPreset"] is None and "originPreset" not in saved and saved["graph"]["layers"] == graph["layers"]
    assert web.post("/production/vfx/source", json=saved).json() == saved
    with zipfile.ZipFile(path.with_name(run["output"]["digest"]["packages"][0])) as files:
        manifest = json.loads(files.read(next(name for name in files.namelist() if name.endswith("/manifest.json"))))
    assert manifest["licenceUntil"] == "perpetual" and not manifest.get("accountCode")


def test_an_origin_that_means_nothing_is_refused_before_anything_starts(store, runtime, world):
    graph = vfx_library.design("paid_dome")["graph"]
    good = {"prompt": "Dome", "name": "Dome", "category": CATEGORY, "graph": graph}
    for bad in ({"prompt": "x", "originPreset": "vfx.paid_dome"}, {**good, "originPreset": ""}, {**good, "originPreset": 5},
                {"batch": ["one thing", "another"], "originPreset": "vfx.paid_dome"}):
        with pytest.raises(Problem) as err:
            vfx.prepare(store, bad)
        assert (err.value.status, err.value.code) == (422, "WORKFLOW_BAD_INPUT") and "originPreset" in str(err.value), bad
    for unknown in ("vfx.nobody_made_this", "vfx."):
        with pytest.raises(Problem) as err:
            vfx.prepare(store, {**good, "originPreset": unknown})
        assert err.value.code == "PRESET_NOT_FOUND"
    assert not world.questions and PAID not in "".join(p.read_bytes().decode("latin-1") for p in store.root.rglob("*") if p.is_file())


def test_a_file_that_was_tampered_with_or_names_another_preset_is_not_opened(store, runtime, web):
    graph = vfx_library.design("paid_dome")["graph"]
    asked = pending(runtime, run_id := hand_over(runtime, graph, "vfx.paid_dome"))["payload"]
    file = web.get(f"/workflow/runs/{run_id}/files/{asked['data']['file']}").json()
    sealed = file["vfxProtected"]
    middle = len(sealed["blob"]) // 2
    other = "A" if sealed["blob"][middle] != "A" else "B"
    for bad in ({**sealed, "blob": sealed["blob"][:middle] + other + sealed["blob"][middle + 1:]}, {**sealed, "blob": ""},
                {"originPreset": "vfx.paid_dome"}):
        refused = web.post("/production/vfx/source", json={**file, "vfxProtected": bad})
        assert refused.status_code >= 400 and PAID not in refused.text, refused.text
    assert web.post("/production/vfx/source", json={k: v for k, v in file.items() if k != "vfxProtected"}).status_code == 422
