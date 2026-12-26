"""A run the app started names files only in its own job directory and the app's own folders, never in another job's."""
from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from links import link_folder
from other_programs import command
from test_single_asset import _sheet
from core_daemon import agent_files, single_asset
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem, Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def files(store: Store, tmp_path: Path) -> SimpleNamespace:
    """The same picture and script in the run's own job, another job, the export folder and a folder of the user."""
    jobs = store.root / "agent_model_jobs"
    found = SimpleNamespace(mine=jobs / "am_aaaaaaaaaaaa", other=jobs / "am_bbbbbbbbbbbb",
                            export=store.exports / "single_assets" / "sa_x", outside=tmp_path / "Pictures")
    for folder in vars(found).values():
        folder.mkdir(parents=True)
        Image.new("RGB", (64, 64), "white").save(folder / "ref.png")
        (folder / "build.py").write_text(f"import bpy  # {folder.name}\n", encoding="utf-8")
    link_folder(found.mine / "link", found.outside)
    return found


@contextmanager
def _app_run(workdir: Path | None = None):
    info = {"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", "appRun": True}
    token = MCP_CLIENT_INFO.set({**info, "workDir": str(workdir)} if workdir else info)
    try:
        yield
    finally:
        MCP_CLIENT_INFO.reset(token)


def _call(mcp, tool: str, **args):
    res = asyncio.run(mcp.call_tool(tool, args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def test_a_run_reaches_its_own_job_and_the_app_folders(store: Store, files, tmp_path: Path) -> None:
    def reach(path, **options):
        return agent_files.confine(store, path, "f", **options)

    escapes = {
        "another job": files.other / "ref.png", "another job by ..": files.mine / ".." / files.other.name / "ref.png",
        "a folder of the user": files.outside / "ref.png", "a link in the job": files.mine / "link" / "ref.png",
    }
    with _app_run(files.mine):
        assert reach(files.mine / "ref.png") == (files.mine / "ref.png").resolve()
        assert reach(files.export / "ref.png", assets=True) == (files.export / "ref.png").resolve()
        for name, path in escapes.items():
            assert path.is_file(), name
            with pytest.raises(Problem) as err:
                reach(path, assets=True)
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR", name
        with pytest.raises(Problem) as err:
            reach(files.export / "ref.png")  # the asset store is not a job directory
        assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
        for bad in (files.mine / "missing.png", "//server/share/x.png", ""):
            with pytest.raises(Problem):
                reach(bad, assets=True)
    with _app_run(tmp_path):  # not a job directory: the known job directories count, nothing wider
        assert reach(files.other / "ref.png")
        with pytest.raises(Problem):
            reach(files.outside / "ref.png")


def test_every_tool_that_takes_a_path_is_confined(store: Store, files) -> None:
    outside = str(files.outside / "ref.png")
    mcp = create_compact_mcp(store)
    with _app_run():
        for tool, args in (
            ("model_3d", {"action": "create_asset", "params": {"reference": outside}}),
            ("model_3d", {"action": "concept_check", "params": {"image_path": outside}}),
            ("model_3d", {"action": "asset_views", "job_id": "sa_" + "0" * 20, "params": {"sheet_path": outside}}),
            ("model_3d", {"action": "asset_views", "job_id": "sa_" + "0" * 20, "params": {"images": {"front": outside}}}),
            ("model_3d", {"action": "concept_draft", "params": {"images": [outside], "description": "x"}}),
            ("model_3d", {"action": "concept_draft", "params": {"redraw_from": outside}}),
            ("model_3d", {"action": "component_views", "params": {"ref_image_path": outside}}),
            ("model_3d", {"action": "component_views", "params": {"components": [{"name": "a", "sheet_path": outside}]}}),
            ("model_3d", {"action": "reference_check", "params": {"ref_image_path": outside}}),
            ("model_3d", {"action": "blender_session", "params": {"op": "init", "base_glb_path": outside}}),
            ("vfx", {"action": "set_texture", "params": {"imagePath": outside}}),
            ("sfx", {"action": "import", "category": "sfx", "params": {"filePath": outside}}),
            ("assets", {"action": "import_glb", "path": outside}),
        ):
            out = _call(mcp, tool, **args)
            assert not out["ok"], (tool, args)
            assert "PATH_OUTSIDE_JOB_DIR" in json.dumps(out) or "job directory" in json.dumps(out), (tool, args, out)


def test_an_app_run_can_pass_a_tools_output_back_in(store: Store, files) -> None:
    mcp = create_compact_mcp(store)
    with _app_run():
        made = _call(mcp, "model_3d", action="create_asset", params={"reference": str(files.mine / "ref.png")})
        assert made["ok"], made
        again = _call(mcp, "model_3d", action="concept_check", params={"image_path": made["data"]["conceptPath"]})
        assert again["ok"], again


def test_the_users_own_agent_is_not_confined(store: Store, files) -> None:
    mcp = create_compact_mcp(store)
    made = _call(mcp, "model_3d", action="create_asset", params={"reference": str(files.outside / "ref.png")})
    assert made["ok"], made


def test_over_http_the_url_the_app_gives_its_cli_decides(store: Store, files) -> None:
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    def ask(client, url: str, session: dict, body: dict):
        return client.post(url, headers={**headers, **session}, json={"jsonrpc": "2.0", **body})

    def create(client, url: str, reference: Path):
        init = ask(client, url, {}, {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}})
        session = {"Mcp-Session-Id": init.headers["mcp-session-id"]}
        ask(client, url, session, {"method": "notifications/initialized"})
        resp = ask(client, url, session, {"id": 2, "method": "tools/call", "params": {
            "name": "model_3d", "arguments": {"action": "create_asset", "params": {"reference": str(reference)}}}})
        data = next((line[6:] for line in resp.text.splitlines() if line.startswith("data: ")), resp.text)
        return json.loads(json.loads(data)["result"]["content"][0]["text"])

    marked, _token = programs.resolve_mcp_connection(store, scope="model_3d")
    own = command("claude", files.mine, store=store, url=marked)[1]["ASSETSTUDIO_MCP_URL"]
    with TestClient(create_app(store, "tok"), base_url="http://127.0.0.1:4178") as client:
        assert create(client, own, files.mine / "ref.png")["ok"]
        for refused in (create(client, own, files.other / "ref.png"), create(client, marked, files.outside / "ref.png")):
            assert not refused["ok"] and "PATH_OUTSIDE_JOB_DIR" in json.dumps(refused)
        # Without a workdir every job directory is known.
        assert create(client, marked, files.other / "ref.png")["ok"]


def test_a_preview_reads_the_script_only_from_the_runs_own_directory(store: Store, files) -> None:
    key = single_asset.create(store, {"reference": str(files.outside / "ref.png")})["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(files.outside / "sheet.png")})
    seen: list[str] = []

    def build(code, controls, title):
        seen.append(code)
        raise RuntimeError("stop after the script was read")

    def preview(script: Path):
        single_asset.run(store, "asset_preview", key, {"script_path": str(script), "inventory": {"A": "box"}}, build)

    with _app_run(files.mine):
        for folder in (files.outside, files.other, files.mine / "link"):
            with pytest.raises(Problem) as err:
                preview(folder / "build.py")
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR" and "params.script" in str(err.value), folder
        assert seen == []
        with pytest.raises(RuntimeError):
            preview(files.mine / "build.py")
    assert files.mine.name in seen[0]


def test_app_run_accepts_verified_cli_brain_images_but_blocks_non_images(store: Store, tmp_path: Path, monkeypatch) -> None:
    brain = tmp_path / "fake_home" / ".gemini" / "antigravity-cli" / "brain"
    drawn = brain / "conv-123" / "turnaround_sheet.jpg"
    screenshot = brain / "conv-123" / ".system_generated" / "browser" / "shot.png"
    spoof = brain / "conv-123" / "not_an_image.png"
    screenshot.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64), "white").save(drawn)
    Image.new("RGB", (64, 64), "white").save(screenshot)
    spoof.write_text("secret text", encoding="utf-8")
    monkeypatch.setattr(agent_files, "cli_image_artifact_roots", lambda: [brain.resolve()])
    mcp = create_compact_mcp(store)
    with _app_run():
        assert _call(mcp, "model_3d", action="concept_check", params={"image_path": str(drawn)})["ok"]
        for tool, args in (
            ("model_3d", {"action": "concept_check", "params": {"image_path": str(spoof)}}),
            ("model_3d", {"action": "concept_check", "params": {"image_path": str(screenshot)}}),
            ("sfx", {"action": "import", "category": "sfx", "params": {"filePath": str(drawn)}}),
            ("assets", {"action": "import_glb", "path": str(drawn)}),
        ):
            out = _call(mcp, tool, **args)
            assert not out["ok"] and "PATH_OUTSIDE_JOB_DIR" in json.dumps(out), (tool, args, out)


def test_a_run_cannot_name_a_file_in_a_siblings_scratch_dir(store: Store) -> None:
    own, sibling = (agent_files.make_scratch_dir(store, prefix) for prefix in ("comp_a_", "comp_b_"))
    with _app_run(own):
        for name, field in (("build.py", "script_path"), ("sheet.png", "image_path")):
            (sibling / name).write_bytes(b"x")
            with pytest.raises(Problem) as err:
                agent_files.confine(store, sibling / name, field, assets=True)
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
