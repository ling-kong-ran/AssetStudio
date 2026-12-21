"""find_gpu_python only trusts ASSET_STUDIO_GPU_PYTHON and the app's own interpreter."""
from __future__ import annotations

import builtins
import sys
from pathlib import Path

from core_daemon import gpu_diff_opt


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
