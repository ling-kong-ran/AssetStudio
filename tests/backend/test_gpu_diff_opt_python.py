"""find_gpu_python only trusts ASSET_STUDIO_GPU_PYTHON and the app's own interpreter."""
from __future__ import annotations

import asyncio
import builtins
import json
import sys
from pathlib import Path

import pytest

from core_daemon import gpu_diff_opt
from core_daemon.store import Problem, Store


def _block_torch(monkeypatch):
    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)


def test_env_variable_wins(monkeypatch, tmp_path):
    py = tmp_path / "python"
    py.write_text("")
    monkeypatch.setenv("ASSET_STUDIO_GPU_PYTHON", str(py))
    assert gpu_diff_opt.find_gpu_python() == str(py)


def test_does_not_probe_third_party_installations(monkeypatch, tmp_path):
    # A ComfyUI-style virtualenv exists, but the product must not look at it.
    for sub in (("Scripts", "python.exe"), ("bin", "python")):
        f = tmp_path / "ComfyUI" / ".venv" / Path(*sub)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
    monkeypatch.setenv("COMFYUI_DIR", str(tmp_path / "ComfyUI"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("ASSET_STUDIO_GPU_PYTHON", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    _block_torch(monkeypatch)
    assert gpu_diff_opt.find_gpu_python() is None


def test_hint_names_the_two_ways_to_enable_it_and_no_third_party_tool():
    hint = gpu_diff_opt.GPU_PYTHON_HINT
    assert "ASSET_STUDIO_GPU_PYTHON" in hint and "PyTorch" in hint
    assert "ComfyUI" not in hint


def _session(store, params):
    from core_daemon.mcp_compact import create_compact_mcp

    res = asyncio.run(create_compact_mcp(store).call_tool("model_3d", {"action": "blender_session", "params": params}))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def test_a_configured_python_without_pytorch_does_not_count(monkeypatch, tmp_path):
    bare = tmp_path / "python"
    bare.write_text("#!/bin/sh\nexit 1\n")
    bare.chmod(0o755)
    monkeypatch.setenv("ASSET_STUDIO_GPU_PYTHON", str(bare))
    with pytest.raises(Problem, match="need a Python with PyTorch") as refused:
        gpu_diff_opt.require_gpu_python()
    assert refused.value.status == 422
    bare.write_text("#!/bin/sh\nexit 0\n")
    assert gpu_diff_opt.require_gpu_python() == str(bare)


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
    assert not refused["ok"] and "local_cv, byok, ollama, claude, codex, auto" in refused["error"]["message"]
    assert not (store.root / "blender_sessions").exists()


def test_a_loop_stopped_by_its_reviewer_keeps_the_best_state(monkeypatch, tmp_path):
    from test_blueprint_vision import _make_mock_4view

    from core_daemon import blender, blueprint_vision, silhouette_fit

    store = Store(tmp_path / "data")
    sheet = _make_mock_4view(tmp_path / "ref.png")
    blend = store.root / "blender_sessions" / "s" / "scene.blend"
    reviewed, asked = [], []

    def run(script, args, **_):
        """Blender: every run saves another scene and renders the same views."""
        scene, request, meta = map(Path, args)
        job = json.loads(request.read_text("utf8"))
        asked.append(job["op"])
        scene.write_text(f"scene {len(asked)}")
        if job["op"] == "export_diff_geo":
            Path(job["out_mesh_npz"]).write_bytes(b"mesh")
        meta.write_text(json.dumps({"diffGeoExport": {"ok": True}, "captures": {
            view: str(sheet) for view in ("top", "side", "front", "iso")}}), "utf8")

    def fit(source, target, *a, **k):
        Path(target).write_bytes(b"moved")
        return {"ok": True, "meanIoUBefore": 50.0, "meanIoUAfter": 80.0}

    def critic(*a, **k):
        reviewed.append(blend.read_text())
        if len(reviewed) > 1:
            raise Problem(502, "no answer", code="CRITIC_NO_SCORE", extra={"providerTrace": [{"tier": "byok", "status": "down"}]})
        return {"criticScore": 1.0, "defects": []}

    monkeypatch.setattr(blender, "run", run)
    monkeypatch.setattr(silhouette_fit, "fit_npz", fit)
    monkeypatch.setattr(blueprint_vision, "run_adversarial_critic_audit", critic)
    out = _session(store, {"op": "auto_refine_loop", "session_id": "s", "category": "scene_prop", "critic_provider": "byok",
                           "ref_4view_path": str(sheet), "script": "import bpy"})
    # No GPU pass was asked for, so its missing Python stops nothing.
    assert asked == ["init", "export_diff_geo", "apply_diff_geo"], out
    assert not out["ok"] and out["error"]["details"]["providerTrace"] == [{"tier": "byok", "status": "down"}], out
    assert reviewed == ["scene 1", "scene 3"] and blend.read_text() == "scene 1"
