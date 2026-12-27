"""find_gpu_python only trusts ASSET_STUDIO_GPU_PYTHON and the app's own interpreter, and says when the name is wrong."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
from pathlib import Path

import pytest

from core_daemon import gpu_diff_opt
from core_daemon.store import Problem, Store
from core_daemon.workflow.types import Cancelled


def test_the_named_interpreter_wins_and_no_other_installation_is_searched(monkeypatch, tmp_path):
    for python in (tmp_path / "named" / "python", tmp_path / "ComfyUI" / ".venv" / "Scripts" / "python.exe",
                   tmp_path / "ComfyUI" / ".venv" / "bin" / "python"):
        python.parent.mkdir(parents=True)
        python.write_text("")
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("COMFYUI_DIR", str(tmp_path / "ComfyUI"))
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("ASSET_STUDIO_GPU_PYTHON", str(tmp_path / "named" / "python"))
    assert gpu_diff_opt.find_gpu_python() == str(tmp_path / "named" / "python")
    monkeypatch.setenv("ASSET_STUDIO_GPU_PYTHON", str(tmp_path / "gone" / "python"))
    with pytest.raises(Problem, match="gone"):
        gpu_diff_opt.find_gpu_python()
    monkeypatch.delenv("ASSET_STUDIO_GPU_PYTHON")
    assert gpu_diff_opt.find_gpu_python() is None


def _session(store, params):
    from core_daemon.mcp_compact import create_compact_mcp

    res = asyncio.run(create_compact_mcp(store).call_tool("model_3d", {"action": "blender_session", "params": params}))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def test_a_configured_python_without_pytorch_does_not_count(monkeypatch, tmp_path):
    bare, answer = (tmp_path / "python.bat", "@exit /b {}\n") if os.name == "nt" else (tmp_path / "python", "#!/bin/sh\nexit {}\n")
    bare.write_text(answer.format(1))
    bare.chmod(0o755)
    monkeypatch.setenv("ASSET_STUDIO_GPU_PYTHON", str(bare))
    with pytest.raises(Problem, match="need a Python with PyTorch") as refused:
        gpu_diff_opt.require_gpu_python()
    assert refused.value.status == 422
    bare.write_text(answer.format(0))
    assert gpu_diff_opt.require_gpu_python() == str(bare)


@pytest.mark.parametrize("does, answer", [
    ("shutil.copy(given, result)", {"ok": True, "steps": 3}),
    ("open(result, 'w').write('[1]')", "output JSON was not an object"),
    ("open(result, 'w').write('{'); sys.exit(1)", "unreadable/corrupt JSON"),
    ("sys.exit('no card')", "exit=1: no card"),
], ids=["an answer", "a list", "half an answer", "none"])
def test_an_optimizer_run_gives_its_answer_or_says_why_there_is_none(tmp_path, does, answer):
    script = tmp_path / "optimizer.py"
    script.write_text(f"import shutil, sys\n*what, given, result = sys.argv[1:]\nassert what == ['-m', 'core_daemon.gpu_diff_opt', 'geometry']\n{does}\n")
    python = tmp_path / ("python.bat" if os.name == "nt" else "python")
    python.write_text(f'@"{sys.executable}" "{script}" %*\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    python.chmod(0o755)
    out = gpu_diff_opt.run_gpu_opt(str(python), "geometry", {"ok": True, "steps": 3}, "r1_geo", folder=tmp_path)
    if isinstance(answer, dict):
        assert out == answer
    else:
        assert out["ok"] is False and answer in out["error"]


@pytest.mark.parametrize("asked", ["enable_gpu_geometry", "enable_gpu_pbr"])
def test_a_gpu_pass_that_cannot_run_is_refused_before_any_work(monkeypatch, tmp_path, asked):
    store = Store(tmp_path / "data")
    monkeypatch.setattr(gpu_diff_opt, "find_gpu_python", lambda: None)
    params = {"op": "auto_refine_loop", "session_id": "s", "category": "scene_prop", asked: True}
    refused = _session(store, params)
    assert not refused["ok"] and refused["error"]["message"] == gpu_diff_opt.GPU_PYTHON_HINT
    assert refused["skill"]["name"].endswith("#GPU_PYTHON_MISSING")
    assert not (store.root / "blender_sessions").exists()
    # Not asked for: the loop goes on to what it really needs.
    params.pop(asked)
    assert "ref_4view_path" in _session(store, params)["error"]["message"]


def test_an_unknown_reviewer_is_refused_before_any_work(tmp_path):
    store = Store(tmp_path / "data")
    refused = _session(store, {"op": "init", "session_id": "s", "category": "scene_prop", "critic_provider": "gemini"})
    assert not refused["ok"] and "local_cv, model" in refused["error"]["message"]
    assert not (store.root / "blender_sessions").exists()


MEASURED: dict[str, dict] = {}


def _measure_once(monkeypatch, module, name):
    """Every scene here looks the same, so the pictures are measured for the first one and the answer serves the others."""
    real = getattr(module, name)

    def measure(*args, **kwargs):
        if name not in MEASURED:
            MEASURED[name] = real(*args, **kwargs)
        return copy.deepcopy(MEASURED[name])

    monkeypatch.setattr(module, name, measure)


class _Studio:
    """A session whose Blender and reviewer are fakes: every Blender run saves another scene and renders the same views."""

    def __init__(self, monkeypatch, tmp_path, scores: int = 0):
        from glb_fixture import sample_glb
        from test_blueprint_vision import sheet, tile

        from core_daemon import blender, blueprint_vision, fidelity, silhouette_fit

        self.store, self.asked, self.reviewed, self.toned = Store(tmp_path / "data"), [], [], []
        self.sheet = sheet(tmp_path / "ref.png", tile(([(60, 95), (340, 205)], (180, 178, 182)), ([(120, 125), (300, 175)], (198, 128, 48))))
        self.blend = self.store.root / "blender_sessions" / "s" / "scene.blend"

        def run(script, args, **_):
            scene, request, meta = map(Path, args)
            job = json.loads(request.read_text("utf8"))
            self.asked.append(job["op"])
            if "native_pbr_spec" in job:
                self.toned.append(job["native_pbr_spec"])
            scene.write_text(f"scene {len(self.asked)}")
            if job["op"] == "export_diff_geo":
                Path(job["out_mesh_npz"]).write_bytes(b"mesh")
            if job.get("out_glb"):
                Path(job["out_glb"]).write_bytes(sample_glb())
            meta.write_text(json.dumps({"diffGeoExport": {"ok": True}, "captures": {
                view: str(self.sheet) for view in ("top", "side", "front", "iso")},
                **({"baseGlbImport": {"ok": True}} if job.get("base_glb_spec") else {})}), "utf8")

        def fit(source, target, *a, **k):
            Path(target).write_bytes(b"moved")
            return {"ok": True, "meanIoUBefore": 50.0, "meanIoUAfter": 80.0}

        def critic(*a, **k):
            self.reviewed.append(self.blend.read_text())
            if len(self.reviewed) > scores:
                raise Problem(502, "no answer", code="CRITIC_NO_SCORE")
            return {"criticScore": 1.0, "defects": []}

        monkeypatch.setattr(blender, "run", run)
        monkeypatch.setattr(silhouette_fit, "fit_npz", fit)
        monkeypatch.setattr(blueprint_vision, "run_adversarial_critic_audit", critic)
        for module, name in ((blueprint_vision, "compute_dual_layer_diff"), (blueprint_vision, "build_microscope_audit_sheet"),
                             (fidelity, "reference_check"), (fidelity, "fidelity_report")):
            _measure_once(monkeypatch, module, name)

    def call(self, op, **params):
        return _session(self.store, {"op": op, "session_id": "s", "category": "scene_prop", "critic_provider": "model",
                                     "ref_4view_path": str(self.sheet), **params})


def test_a_loop_stopped_by_its_reviewer_keeps_the_best_state(monkeypatch, tmp_path):
    studio = _Studio(monkeypatch, tmp_path, scores=1)
    out = studio.call("auto_refine_loop", script="import bpy")
    # No GPU pass was asked for, so its missing Python stops nothing.
    assert studio.asked == ["init", "export_diff_geo", "apply_diff_geo"], out
    details = out["error"]["details"]
    assert not out["ok"] and details["code"] == "CRITIC_NO_SCORE" and "no answer" in out["error"]["message"], out
    assert studio.reviewed == ["scene 1", "scene 3"] and studio.blend.read_text() == "scene 1"
    assert details["blendPath"] == str(studio.blend) and [row["pass"] for row in details["roundHistory"]] == ["baseline"]
    assert details["criticAudit"]["criticScore"] == 1.0 and "auto_refine_loop without script" in out["error"]["message"]


def test_a_loop_that_a_person_stops_keeps_the_best_state(monkeypatch, tmp_path):
    from core_daemon import blueprint_vision

    studio = _Studio(monkeypatch, tmp_path)

    def critic(*a, **k):
        studio.reviewed.append(studio.blend.read_text())
        if len(studio.reviewed) > 1:
            raise Cancelled()
        return {"criticScore": 1.0, "defects": []}

    monkeypatch.setattr(blueprint_vision, "run_adversarial_critic_audit", critic)
    stopped = studio.call("auto_refine_loop", script="import bpy")
    assert not stopped["ok"] and stopped["error"]["details"]["code"] == "TURN_CANCELLED"
    assert studio.reviewed == ["scene 1", "scene 3"] and studio.blend.read_text() == "scene 1"


@pytest.mark.parametrize("broken_from, kept, rounds", [(1, "scene 1", 0), (2, "scene 1", 1)])
def test_a_loop_whose_fidelity_cannot_be_scored_stops(monkeypatch, tmp_path, broken_from, kept, rounds):
    from core_daemon import fidelity

    studio, real, asked = _Studio(monkeypatch, tmp_path, scores=99), fidelity.fidelity_report, []

    def report(*a, **k):
        asked.append(1)
        if len(asked) >= broken_from:
            raise ValueError("the sheet has no front view")
        return real(*a, **k)

    monkeypatch.setattr(fidelity, "fidelity_report", report)
    out = studio.call("auto_refine_loop", script="import bpy")
    # The older measure is only taken when the caller asks for it.
    assert not out["ok"] and out["error"]["details"]["code"] == "FIDELITY_NO_SCORE", out
    assert out["skill"]["name"].endswith("#FIDELITY_NO_SCORE")
    assert "the sheet has no front view" in out["error"]["message"] and len(asked) == broken_from
    assert studio.blend.read_text() == kept and len(out["error"]["details"]["roundHistory"]) == rounds
    asked.clear()
    assert studio.call("auto_refine_loop", accept_metric="legacy", max_rounds=1)["data"]["acceptMetric"] == "legacy"


@pytest.mark.parametrize("op", ["exec", "bake_export"])
def test_finished_work_is_kept_when_the_reviewer_gives_no_score(monkeypatch, tmp_path, op):
    studio = _Studio(monkeypatch, tmp_path, scores=1)
    assert studio.call("init", script="import bpy", run_critic=True)["ok"]
    params = {"script": "import bpy"} if op == "exec" else {"name": "crate"}
    out = studio.call(op, run_critic=True, shots=[{"preset": view, "name": view} for view in ("top", "side", "front", "iso")], **params)
    details = out["error"]["details"]
    assert not out["ok"] and details["code"] == "CRITIC_NO_SCORE" and "op 'critic_audit'" in out["error"]["message"], out
    assert details["blendPath"] == str(studio.blend) and studio.blend.read_text() == "scene 2"
    assert details["dualDiff"] and details["fidelity"] and len(details["captures"]) == 4 and "criticAudit" not in details
    if op == "bake_export":
        assert [row["id"] for row in studio.store.list_assets()] == [details["asset"]["id"]]
    # Only the audit runs again, and the scene is not built a second time.
    monkeypatch.setattr("core_daemon.blueprint_vision.run_adversarial_critic_audit", lambda *a, **k: {"criticScore": 88.0, "defects": []})
    again = studio.call("critic_audit")
    assert again["ok"] and again["data"]["criticAudit"]["criticScore"] == 88.0 and studio.asked[2:] == ["capture"]


@pytest.mark.parametrize("scores", [0, 1])
def test_a_pipeline_keeps_what_it_made_when_the_reviewer_gives_no_score(monkeypatch, tmp_path, scores):
    studio = _Studio(monkeypatch, tmp_path, scores=scores)
    out = studio.call("auto_pipeline", script="import bpy", bake_export=True, name="crate", auto_tone_calibrate=False)
    details = out["error"]["details"]
    assert not out["ok"] and details["code"] == "CRITIC_NO_SCORE" and studio.blend.is_file(), out
    if scores:  # the last review: the model is baked and in the library already
        assert details["asset"]["id"] == studio.store.list_assets()[0]["id"] and "op 'critic_audit'" in out["error"]["message"]
    else:  # the review the next stage depends on
        assert details["haltedAtStage"] == 2 and details["dualDiff"] and not studio.store.list_assets()
        assert "auto_pipeline without script" in out["error"]["message"]
        assert studio.asked == ["init", "capture"]


def test_a_pipeline_that_goes_on_still_corrects_the_tones_of_the_base_model(monkeypatch, tmp_path):
    from glb_fixture import sample_glb

    def studio(name, scores):
        (tmp_path / name).mkdir()
        return _Studio(monkeypatch, tmp_path / name, scores=scores)

    base = tmp_path / "base.glb"
    base.write_bytes(sample_glb())
    start = {"base_glb_path": str(base), "target_length": 2.0}
    whole = studio("whole", 99)
    assert whole.call("auto_pipeline", **start)["ok"] and whole.toned[-1]["enabled"]
    stopped = studio("stopped", 0)
    assert stopped.call("auto_pipeline", **start)["error"]["details"]["haltedAtStage"] == 2 and not stopped.toned
    monkeypatch.setattr("core_daemon.blueprint_vision.run_adversarial_critic_audit", lambda *a, **k: {"criticScore": 1.0, "defects": []})
    assert stopped.call("auto_pipeline")["ok"] and stopped.toned == whole.toned
    # The tones are corrected once, and only those of a base model.
    stopped.toned.clear()
    assert stopped.call("auto_pipeline")["ok"] and not any(stopped.toned)
    assert studio("script", 99).call("auto_pipeline", script="import bpy")["ok"]
