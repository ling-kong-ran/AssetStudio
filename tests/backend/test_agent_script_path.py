"""script_path: the daemon reads an agent-named Blender program only from an agent job directory."""
from __future__ import annotations

from pathlib import Path

import pytest

from links import link_folder
from test_single_asset import _sheet
from core_daemon import agent_cli, mcp_compact, single_asset
from core_daemon.local_reconstruction import local_file
from core_daemon.store import Problem, Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def test_work_roots_cover_the_job_directories(store: Store, tmp_path: Path) -> None:
    roots = agent_cli.agent_work_roots(store)
    assert (store.root / "agent_model_jobs").resolve() in roots
    assert (store.root / "agent_turns").resolve() in roots
    assert tmp_path.resolve() not in roots and Path.home().resolve() not in roots


def test_local_file_within_resolves_links(tmp_path: Path) -> None:
    job = tmp_path / "job"
    job.mkdir()
    (job / "ok.py").write_text("x", encoding="utf-8")
    secret = tmp_path / "outside" / "secret.py"
    secret.parent.mkdir()
    secret.write_text("import os", encoding="utf-8")
    link_folder(job / "link", secret.parent)
    assert (job / "link" / "secret.py").is_file()
    assert local_file(job / "ok.py", within=[job.resolve()]).name == "ok.py"
    for outside in (secret, job / "link" / "secret.py", job / ".." / "outside" / "secret.py"):
        with pytest.raises(Problem) as err:
            local_file(outside, within=[job.resolve()])
        assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    assert local_file(secret).name == "secret.py"  # without `within` nothing changes


def _single_job(store: Store, tmp_path: Path) -> str:
    from PIL import Image

    Image.new("RGB", (64, 64), "white").save(tmp_path / "ref.png")
    key = single_asset.create(store, {"reference": str(tmp_path / "ref.png")})["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    return key


def test_asset_preview_reads_script_path_only_from_the_job_directory(store: Store, tmp_path: Path) -> None:
    key = _single_job(store, tmp_path)
    elsewhere = tmp_path / "elsewhere.py"
    elsewhere.write_text("raise SystemExit('ran')", encoding="utf-8")
    with pytest.raises(Problem) as err:
        single_asset.run(store, "asset_preview", key, {"script_path": str(elsewhere), "inventory": {"A": "box"}})
    assert err.value.code == "PATH_OUTSIDE_JOB_DIR" and "params.script" in str(err.value)

    seen: list[str] = []

    def build(code, controls, title):
        seen.append(code)
        raise RuntimeError("stop after the script was read")

    inside = store.root / "agent_model_jobs" / "am_0123456789ab" / "build.py"
    inside.parent.mkdir(parents=True)
    inside.write_text("import bpy  # inside", encoding="utf-8")
    with pytest.raises(RuntimeError):
        single_asset.run(store, "asset_preview", key, {"script_path": str(inside), "inventory": {"A": "box"}}, build)
    assert seen and "inside" in seen[0]


def test_blender_script_paths_in_the_mcp_are_confined(store: Store, tmp_path: Path) -> None:
    outside = tmp_path / "evil.py"
    outside.write_text("import os", encoding="utf-8")
    with pytest.raises(Problem) as err:
        mcp_compact._validate_script_file(store, str(outside), "params.script_path")
    assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    with pytest.raises(Problem) as err:
        mcp_compact._require_blender_script(store, None, str(outside))
    assert err.value.code == "PATH_OUTSIDE_JOB_DIR"

    inside = store.root / "agent_turns" / "turn_0123456789ab" / "work" / "ok.py"
    inside.parent.mkdir(parents=True)
    inside.write_text("import bpy", encoding="utf-8")
    assert mcp_compact._validate_script_file(store, str(inside), "params.script_path") == inside.resolve()
    mcp_compact._require_blender_script(store, None, str(inside))
    mcp_compact._require_blender_script(store, "import bpy", None)
