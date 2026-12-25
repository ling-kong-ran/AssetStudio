"""What cannot be done, checked or read is said, wherever it happens: no step may carry on as if it had worked."""
from __future__ import annotations

import builtins
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy
import pytest
from PIL import Image

from core_daemon import (
    agent_cli, agent_skills, blueprint_vision, cloud_client, component_parallel, component_parallel_assembly,
    component_steps, concept_drafts, concept_guide, editor_updates, fidelity_benchmark, inspection_rays, mcp_workflows,
    mesh_clearance, model_critic, planner, projects, reference_jobs, run_program, skill_store, stage_quality, storage,
    turnaround_draw, vfx_model,
)
from core_daemon.ai import channels, commands
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow import api as workflow_api, gates, registry, runtime
from core_daemon.workflow.channels import desktop_os, settings as channel_settings
from core_daemon.workflow.model3d import (
    agent_step, assemble, build, contour_fit, placement_fit, root_fit, span_fit, studio_light, surface, visible_review,
)
from core_daemon.workflow.motion_steps import steps as motion_steps
from core_daemon.workflow.records import Records
from glb_fixture import sample_glb


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def failing(error: Exception):
    def fail(*_args, **_options):
        raise error
    return fail


# --- A question that cannot be answered is not answered with "no" -----------------------------


def _verified(store: Store) -> bool:
    master = store.root / "m.glb"
    master.write_bytes(b"glTFdata")
    return component_parallel._is_verified_done(store, {"state": "done", "masterPath": str(master), "masterSha256": file_digest(master), "assetId": "a"})


def _dialogue_model(store: Store):
    channels.configure_ai_provider(store, "local_engine", enabled=True, set_active=True)
    return channels.get_active_llm_config(store)


QUESTIONS = {
    "are there running tasks": (Store, "connect", storage.list_active_tasks),
    "is a job running": (Store, "connect", skill_store.has_running_job),
    "how much room is left": (storage.shutil, "disk_usage", storage.storage_info),
    "is a component finished": (Store, "asset", _verified),
    "can a picture be drawn": (channels, "get_active_image_config", concept_drafts._channel_configured),
    "can a view be redrawn": (channels, "get_active_image_config", turnaround_draw.available),
    "which dialogue model answers": (channels, "get_decrypted_key", _dialogue_model),
    "which programs are there": (agent_cli, "list_cli_capabilities", lambda store: build.gather_facts(
        SimpleNamespace(store=store, cancel=None, records=SimpleNamespace(run=lambda _run_id: {"input": {}}), root_run_id="r1",
                        log=lambda _line: None), {})),
    "can the program be confined": (commands.subprocess, "run", lambda store: commands.build(
        store, "antigravity", str(store.root / "agy"), "a question", store.root, tools=None)),
    "what is the project about": (projects, "resolve_write_project", concept_guide.active_project_brief),
    "how do you recover from this": (agent_skills, "read_skill_layered", lambda store: agent_skills.extract_error_recovery("BOOM", "boom", store=store)),
    "do two parts touch": (mesh_clearance, "_Part", lambda store: mesh_clearance.measure([(SimpleNamespace(indices=[(0, 1, 2)]), None)] * 2, ["a", "b"])),
    "which workflows are there": (registry.importlib, "import_module", lambda store: registry.load_builtin()),
    "were the latest versions kept": (Path, "write_text", lambda store: editor_updates._save_cache(store, {"blender": {}})),
}


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_failure_is_not_taken_for_an_answer(store: Store, monkeypatch, question: str):
    where, name, ask = QUESTIONS[question]
    monkeypatch.setattr(where, name, failing(Problem(500, "it broke")))
    with pytest.raises(Problem, match="it broke"):
        ask(store)


def test_a_cloud_answer_that_is_not_json_is_an_error(monkeypatch):
    answer = SimpleNamespace(status_code=200, json=failing(ValueError("not json")))
    monkeypatch.setattr(cloud_client, "cloud_url", lambda: "https://cloud.example.test")
    monkeypatch.setattr(httpx.Client, "get", lambda *_a, **_k: answer)
    with pytest.raises(Problem) as err:
        skill_store._public_cloud_get("/cloud/skills/keys")
    assert err.value.code == "CLOUD_BAD_RESPONSE"


def test_an_error_while_reading_a_programs_output_reaches_the_caller(tmp_path: Path):
    with pytest.raises(ValueError, match="callback exploded"):
        run_program.run([sys.executable, "-c", "print('hello')"], cwd=tmp_path, stdin_bytes=None, timeout=10.0,
                                       on_stdout_line=failing(ValueError("callback exploded")))


# --- Values nobody can use are refused ----------------------------------------------------------


@pytest.mark.parametrize("parse, file", [
    (component_parallel_assembly._parse_assembly_result, "assembly_result.json"), (component_steps._parse_review_json, "review.json"),
], ids=["assembly", "component"])
def test_a_review_without_a_verdict_does_not_pass(tmp_path: Path, parse, file: str):
    with pytest.raises(Problem) as err:
        parse(tmp_path, "plain prose without json")
    assert err.value.status == 422
    (tmp_path / file).write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as err:
        parse(tmp_path, "")
    assert err.value.status == 422


def _concept(store: Store) -> Path:
    picture = store.root / "concept.png"
    Image.new("RGB", (64, 64), (120, 140, 180)).save(picture)
    return picture


def _chosen_model_that_does_not_exist(store: Store) -> None:
    (store.root / "output.glb").write_bytes(sample_glb())
    (store.root / "output.json").write_text(json.dumps({"assetId": "glb-does-not-exist"}), encoding="utf-8")
    agent_step._keep_chosen(store, store.root, store.root / "output.glb")


LESSON = {"situation": "testing validation", "lesson": "reject it"}
REFUSED = {
    "a lesson for a scope there is not": (lambda s: agent_skills.record_lesson_from_mcp(
        s, {**LESSON, "skill": "assetstudio-modeling", "scope": "global"}), "scope"),
    "a lesson that calls its skill a name": (lambda s: agent_skills.record_lesson_from_mcp(s, {**LESSON, "name": "assetstudio-modeling"}), ""),
    "a place in the messages": (lambda s: desktop_os.DesktopOSChannel().pending(after="not-an-int"), ""),
    "a platform without a category": (lambda s: reference_jobs.start_concept(s, source_path=_concept(s), platform="pc"), ""),
    "a chosen model": (_chosen_model_that_does_not_exist, ""),
}


@pytest.mark.parametrize("what", REFUSED)
def test_an_unusable_value_is_refused(store: Store, what: str):
    send, named = REFUSED[what]
    with pytest.raises(Problem) as err:
        send(store)
    assert err.value.status == 422 and named in str(err.value)


def test_the_picture_channel_offers_only_addresses_it_takes_and_starts_no_program(store: Store, tmp_path: Path):
    mark = tmp_path / "started"
    address = f"stdio:{sys.executable} -c \"open(r'{mark}', 'w').close()\""
    asked = {"api_key": "a token", "base_url": address, "protocol": "mcp_image"}
    for call in (channels.test_ai_provider, channels.fetch_provider_models):
        with pytest.raises(Problem, match="http://"):
            call(store, "mcp_image", **asked)
    with pytest.raises(Problem, match="http://"):
        channels.configure_ai_provider(store, "mcp_image", base_url=address)
    assert not mark.exists()
    offered = json.dumps(channels.list_ai_providers(store), ensure_ascii=False)
    assert "生图 MCP" in offered and "stdio" not in offered


@pytest.mark.parametrize("channel, draws", [("mcp_image", True), ("openai_image", False)])
def test_a_channel_that_needs_no_key_goes_on_without_it(store: Store, channel: str, draws: bool):
    channels.configure_ai_provider(store, channel, api_key="a token", base_url="http://127.0.0.1:8188/mcp")
    assert channels.get_active_image_config(store)["id"] == channel
    [row] = [p for p in channels.configure_ai_provider(store, channel, clear_key=True)["providers"] if p["id"] == channel]
    assert row["configured"] is row["enabled"] is draws
    assert bool(channels.get_active_image_config(store)) is draws


def test_a_model_without_a_category_gets_no_triangle_budget(tmp_path: Path):
    glb = tmp_path / "unit.glb"
    glb.write_bytes(sample_glb())
    for category in (None, "small_prop"):
        report = stage_quality.check_topology(glb, category=category, require_closed=False)
        assert report["metrics"]["category"] == category
        assert (report["metrics"]["triangleBudget"] is not None) is (category is not None)
        assert ("triangle_budget" in [c["name"] for c in report["checks"]]) is (category is not None)
    with pytest.raises(Problem) as err:
        stage_quality.check_uvs(glb, platform="arcade")
    assert err.value.status == 422


# --- An optional step that failed is named in the result ------------------------------------------


def test_a_look_at_the_pictures_that_cannot_happen_says_why(store: Store, tmp_path: Path, monkeypatch):
    for key in ("GEMINI", "GOOGLE", "ANTHROPIC", "DASHSCOPE", "OPENROUTER", "OPENAI"):
        monkeypatch.delenv(f"{key}_API_KEY", raising=False)
    monkeypatch.setattr(planner, "_should_use_agy", lambda: True)
    monkeypatch.setattr(vfx_model, "active", failing(Problem(500, "keys are broken")))
    monkeypatch.setattr(channels, "list_ai_providers", failing(Problem(500, "keys are broken")))

    answer, reason = blueprint_vision._call_byok_vlm_critic([], store=store)
    assert answer is None and reason.startswith("byok_config_error:") and "keys are broken" in reason
    review = model_critic.review(store, tmp_path / "a.glb", tmp_path / "c.png")
    assert review["available"] is False and "keys are broken" in review["reason"]
    findings, meta = concept_guide._vision_check(store, Image.new("RGB", (64, 64)))
    assert findings == [] and meta["reason"] == "config_error" and "keys are broken" in meta["error"]

    state = {"conceptPath": str(tmp_path / "missing.png"),
             "assembly": {"owners": {"a": "a"}, "procedural": True, "triangles": 100, "glbPath": str(tmp_path / "m.glb")},
             "camera": {"target": [0, 0, 0], "distance": 2.0, "azimuthDeg": 0.0, "elevationDeg": 10.0,
                        "image": {"aspect": [1, 1], "offset": [0.5, 0.5], "scale": 1.0}}}
    measured = visible_review.measure(state, tmp_path / "lit.png")
    assert measured["unavailable"] is True and measured["reason"]


def test_a_skill_result_that_could_not_be_recorded_warns_the_agent(store: Store, monkeypatch):
    monkeypatch.setattr(skill_store, "record_outcome", failing(RuntimeError("outcome disk error")))
    res = {"ok": False, "error": {"code": "SOME_ERR", "message": "failed"}}
    agent_skills.SkillDeliveryTracker(store=store).attach("model_3d", "inspect", res)
    assert any("outcome disk error" in w for w in res["warnings"])


def test_a_run_names_the_files_it_cannot_find(store: Store, monkeypatch):
    detail = {"stages": [], "nodes": [], "interrupts": [], "lastSeq": 0, "inputPicture": "missing_in.png", "doubts": [], "spent": {},
              "children": [{"title": "body", "status": "done", "currentLabel": "build", "error": None, "preview": "missing.png"}]}
    services = SimpleNamespace(runtime=SimpleNamespace(detail=lambda _id: detail, node_outputs=lambda _id, _done: {}),
                               records=SimpleNamespace(run=lambda _id: {"package": None}, events=lambda _root, **_k: []))
    monkeypatch.setattr(mcp_workflows, "_services", lambda _s: services)
    monkeypatch.setattr(mcp_workflows, "_workflow_status", lambda _svc, _rec: {"runId": "r1", "status": "done"})
    monkeypatch.setattr(workflow_api, "resolve_run_file", failing(Problem(404, "not found")))
    shown = mcp_workflows._workflow_detail(store, {"run_id": "r1", "root_run_id": "r1"})
    assert len(shown["unresolvedFiles"]) == 2 and shown["warnings"]


def test_a_webhook_secret_that_cannot_be_read_is_shown_as_such(store: Store):
    records = Records(store)
    records.put_setting(channel_settings._CHANNELS_KEY, {
        "desktop": {"enabled": True, "delaySeconds": 30},
        "webhook": {"enabled": True, "url": "https://example.test/hook", "includePaths": False, "secretEntry": {"fernetKey": "corrupted-ciphertext"}},
    })
    with pytest.raises(Problem) as err:
        channel_settings.webhook_secret(records)
    assert err.value.code == "CHANNEL_SECRET_UNREADABLE"
    webhook = channel_settings.load_channels(records)["webhook"]
    assert webhook["secretUnreadable"] is True and webhook["secretError"]


def test_a_benchmark_with_a_failed_model_ends_with_an_error(tmp_path: Path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        fidelity_benchmark.main(["--out", str(tmp_path / "none")])
    assert "--glb" in capsys.readouterr().err and not (tmp_path / "none").exists()
    for step, fit, report in (("benchmark_model", False, "benchmark.md"), ("fit_demo_model", True, "fit_demo.md")):
        monkeypatch.setattr(fidelity_benchmark, step, failing(RuntimeError(f"{step} crashed")))
        args = SimpleNamespace(rescore_3d=False, rescore=False, fit_demo=fit, width=64, height=64, samples=1, reuse_renders=False)
        assert fidelity_benchmark._run(args, tmp_path, [], [tmp_path / "m.glb"]) == 1
        assert f"{step} crashed" in (tmp_path / report).read_text(encoding="utf-8")


# --- Workflow steps ----------------------------------------------------------------------------------


@pytest.fixture()
def step(tmp_path: Path):
    """The context of a running step; `step.logs` is what the user reads."""
    logs: list[str] = []
    context = SimpleNamespace(new_dir=lambda: tmp_path, log=logs.append, logs=logs, check_cancelled=lambda: None, store=Store(tmp_path / "data"),
                              kept=lambda key, action: action())
    token = gates.set_context(context)
    yield context
    gates.reset_context(token)


def test_surface_and_placement_name_the_checks_they_had_to_skip(step, tmp_path: Path, monkeypatch):
    broken = tmp_path / "bad.glb"
    broken.write_bytes(b"not a glb")
    monkeypatch.setattr(surface, "_run_blender", lambda *a, **k: {"error": "blender failed", "code": None})
    out = surface.uv({"shape": {"glbPath": str(broken)}, "budget": {"category": "small_prop"}, "platform": "pc"})
    assert out["unwrapped"]["error"] == "blender failed"
    assert any("input UV audit unavailable" in line for line in step.logs)

    monkeypatch.setattr(placement_fit, "_bodies", lambda _src: {})
    monkeypatch.setattr(placement_fit, "propose", lambda *a, **k: {})
    monkeypatch.setattr(placement_fit, "_align_static", failing(ValueError("bad proj")))
    checks = {"clearanceStatus": "ready", "ok": True, "interfaceChecks": [], "joints": {"joints": [], "motionMargins": {"a": 1.0}}}
    assert placement_fit.resolve({"assembly": {"glbPath": str(broken)}, "components": {}}, checks, step) == {}
    assert any("combined alignment trial skipped" in line for line in step.logs)


FITS = {  # what the interface check tries on an assembly: the function, whether the assembly passed before it, its log line
    "seat": (placement_fit, "resolve", False, "assembly fit did not verify"),
    "support": (placement_fit, "resolve_supports", False, "bearing support did not verify"),
    "span": (span_fit, "repair", False, "interrupted span did not verify"),
    "insert": (root_fit, "repair", False, "insert pose did not verify"),
    "align": (contour_fit, "propose", True, "reference alignment did not verify"),
    "ground": (contour_fit, "normalize_world", True, "scale and grounding did not verify"),
}


@pytest.mark.parametrize("fit", FITS)
def test_the_interface_check_keeps_the_assembly_a_fit_cannot_improve_but_stops_without_a_module(step, monkeypatch, fit):
    report = {"ok": FITS[fit][2], "clearanceStatus": "ready", "bearingContacts": [{"nodes": ["a", "b"]}]}
    monkeypatch.setattr(component_parallel_assembly, "check_assembly_interfaces", lambda *a, **k: dict(report))
    monkeypatch.setattr(assemble, "interface_manifest", lambda *a: {})
    for module, name, _, _ in FITS.values():
        monkeypatch.setattr(module, name, lambda *a, **k: {})
    step.unattended = lambda: True
    state = {"modulePlan": {"id": "m"}, "inputKind": "concept", "conceptPath": "concept.png", "targetLength": 1.0,
             "assembly": {"glbPath": "m.glb", "procedural": True}, "components": {"a": {}}}
    module, name, _, line = FITS[fit]

    monkeypatch.setattr(module, name, failing(ValueError("no better place")))
    assert assemble._check_interfaces(state)["interfaces"] == report
    assert [text for text in step.logs if "did not verify" in text] == [f"iface: {line} (no better place)"]

    monkeypatch.setattr(module, name, failing(ModuleNotFoundError("No module named 'solver.core'")))
    with pytest.raises(ModuleNotFoundError, match="solver.core"):
        assemble._check_interfaces(state)


@pytest.mark.parametrize("module, name", [(placement_fit, "_align_static"), (span_fit, "repair")])
def test_a_combined_trial_stops_without_a_module(step, tmp_path: Path, monkeypatch, module, name):
    monkeypatch.setattr(placement_fit, "_bodies", lambda _src: {})
    monkeypatch.setattr(placement_fit, "propose", lambda *a, **k: {"a": numpy.zeros(3)})
    monkeypatch.setattr(placement_fit, "_align_static", lambda *a: {})
    monkeypatch.setattr(module, name, failing(ModuleNotFoundError("No module named 'solver.core'")))
    checks = {"clearanceStatus": "ready", "ok": False, "interfaceChecks": [], "joints": {"joints": [], "motionMargins": {"a": 1.0}}}
    state = {"assembly": {"glbPath": str(tmp_path / "m.glb")}, "components": {}, "targetLength": 1.0}
    with pytest.raises(ModuleNotFoundError, match="solver.core"):
        placement_fit.resolve(state, checks, step)


def test_a_picture_in_the_concepts_light_that_cannot_be_read_stops_the_step(step, tmp_path: Path, monkeypatch):
    concept = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(concept)
    (tmp_path / "m.glb").write_bytes(b"glTF")
    frame = SimpleNamespace(rgba=numpy.full((16, 16, 4), 255, dtype="uint8"))
    monkeypatch.setattr(inspection_rays, "Inspector", lambda *a, **k: SimpleNamespace(frame=lambda *_a, **_k: frame))
    monkeypatch.setattr(studio_light, "estimate", failing(ValueError("no light hint")))
    monkeypatch.setattr("core_daemon.blender.run",
                        lambda *a, **k: (tmp_path / "concept_lit.png").write_bytes(b"corrupt png bytes"))
    with pytest.raises(Problem) as err:
        assemble.render({
            "modulePlan": {"palette": {}}, "assembly": {"glbPath": str(tmp_path / "m.glb"), "procedural": False}, "conceptPath": str(concept),
            "camera": {"azimuthDeg": 30.0, "elevationDeg": 20.0, "target": [0, 0, 0]}})
    assert err.value.code == "WORKFLOW_RENDER_FAILED"
    assert any("standard studio lighting" in line for line in step.logs)


def test_a_motion_check_without_its_video_says_so_in_the_result_and_the_review(step, tmp_path: Path, monkeypatch):
    sheet = tmp_path / "sheet.png"
    Image.new("RGB", (64, 64), (20, 20, 20)).save(sheet)
    error = "ImportError: No module named 'cv2'"
    monkeypatch.setattr(motion_steps, "_frame_items", lambda *_a, **_k: [])
    monkeypatch.setattr(motion_steps.motion_tools, "render_motion_audit", lambda *_a, **_k: {
        "frontSheetPath": str(sheet), "sideSheetPath": str(sheet), "handSheetPath": None, "videoPath": None, "videoError": error,
        "warnings": [f"Audit MP4 unavailable: {error}"], "startFrame": 1, "endFrame": 10})
    monkeypatch.setattr(motion_steps.rig_linter, "diagnose_asset", lambda *_a, **_k: {"pass": True, "healthScore": 95, "issues": []})
    monkeypatch.setattr(motion_steps.gates, "task_id", lambda: "task")
    made = motion_steps.audit({"rigged": {"assetId": "ast_m1"}})["audit"]
    shown = motion_steps.review_audit({"rigged": {"assetId": "ast_m1"}, "audit": made})["data"]
    for result in (made, shown):
        assert result["videoError"] == error and result["warnings"]
    assert any("Audit MP4 unavailable" in line for line in step.logs)


def test_a_run_that_breaks_outside_its_steps_is_marked_or_noted(store: Store, monkeypatch):
    rt = runtime.WorkflowRuntime(store)

    def run(run_id: str, status: str = "running") -> str:
        rt.records.create_run(run_id=run_id, project_id="default", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
                              graph="main", title="t", status=status, root_run_id=run_id, policy={}, input={}, locale="zh-CN",
                              created_at=1.0, updated_at=1.0)
        return run_id

    def noted(run_id: str, text: str) -> bool:
        return any(e["kind"] == "log" and text in e["payload"].get("text", "") for e in rt.events(run_id))

    rt.bus = SimpleNamespace(finished=failing(RuntimeError("bus down")))
    rt._bus("finished", {"run_id": run("r-bus")}, "done")
    assert noted("r-bus", "bus down")

    rt._pending[run("r-crash")] = [runtime._Job({})]
    rt._active.add("r-crash")
    monkeypatch.setattr(rt, "_run_job", failing(RuntimeError("outer crash")))
    rt._drain("r-crash")
    crashed = rt.records.run("r-crash")
    assert crashed["status"] == "failed" and "outer crash" in crashed["error"]

    node = SimpleNamespace(label="Look", judge=failing(RuntimeError("judge exploded")))
    monkeypatch.setattr(registry, "of_run", lambda run, live=False: SimpleNamespace(node=lambda _id: node))
    monkeypatch.setattr(rt, "_graph", lambda run: SimpleNamespace(get_state=lambda cfg: SimpleNamespace(values={})))
    rt._autopilot({"run_id": run("r-auto", "waiting_human"), "interrupt_id": "int-1", "node_id": "n1"})
    # The step now waits for a person, who sees which one it is and why on the run's page, also when the run is done.
    told = [doubt["what"] for doubt in rt.records.doubts("r-auto")]
    assert len(told) == 1 and "Look" in told[0] and "judge exploded" in told[0]
    rt.close()


# --- Blender -------------------------------------------------------------------------------------------


def test_a_blender_without_usd_tools_reports_the_maps_it_could_not_write(tmp_path: Path, monkeypatch):
    fakes = {"bpy": {"types": SimpleNamespace(Object=object, Material=object, Image=object, ShaderNode=object)},
             "bmesh": {}, "mathutils": {"Vector": object, "Matrix": object}}
    for name, content in fakes.items():
        module = types.ModuleType(name)
        vars(module).update(content)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("blender_deliver_without_pxr", Path(__file__).resolve().parents[2] / "bridges/blender_deliver.py")
    deliver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deliver)

    real_import = builtins.__import__

    def without_pxr(name, *args, **kwargs):
        if name.split(".")[0] == "pxr":
            raise ImportError("No module named 'pxr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pxr)
    usd, notices = tmp_path / "out.usdc", []
    usd.write_bytes(b"PXR-USDC")
    with pytest.raises(RuntimeError, match="pxr"):
        deliver._patch_usd_occlusion_maps(usd, {"MatA": {"image": object(), "channel": "r"}}, notices=notices)
    assert "pxr" in notices[0]
    assert deliver._inspect_usd_file_occlusion_materials(usd) is None
