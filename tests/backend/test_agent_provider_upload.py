"""provider_browser uploads: only files from an agent job directory or the asset store leave for a provider page."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core_daemon import agent_cli
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.mcp_server import create_mcp
from core_daemon.store import Problem, Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def _call(mcp, **args):
    res = asyncio.run(mcp.call_tool("provider_browser", args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def _files(store: Store, tmp_path: Path):
    secret = tmp_path / "home" / "id_rsa.png"
    secret.parent.mkdir()
    secret.write_bytes(b"not really an image, and not yours")
    job = store.root / "agent_model_jobs" / "am_0123456789ab" / "concept.png"
    job.parent.mkdir(parents=True)
    job.write_bytes(b"png")
    export = store.exports / "single_assets" / "sa_x" / "concept.png"
    export.parent.mkdir(parents=True)
    export.write_bytes(b"png")
    return secret, job, export


def test_confine_agent_file_roots(store: Store, tmp_path: Path) -> None:
    secret, job, export = _files(store, tmp_path)
    assert agent_cli.confine_agent_file(store, job, "f") == job.resolve()
    with pytest.raises(Problem) as err:
        agent_cli.confine_agent_file(store, export, "f")  # exports are asset store, not a job directory
    assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    assert agent_cli.confine_agent_file(store, export, "f", assets=True) == export.resolve()
    for bad in (secret, tmp_path / "missing.png", "//server/share/x.png", ""):
        with pytest.raises(Problem):
            agent_cli.confine_agent_file(store, bad, "f", assets=True)
    link = job.parent / "link.png"
    link.symlink_to(secret)
    with pytest.raises(Problem) as err:
        agent_cli.confine_agent_file(store, link, "f", assets=True)
    assert err.value.code == "PATH_OUTSIDE_JOB_DIR"


def test_compact_upload_and_generate_web_are_confined(store: Store, tmp_path: Path) -> None:
    secret, job, export = _files(store, tmp_path)
    mcp = create_compact_mcp(store)
    for kwargs in (
        {"action": "act", "browser_action": "upload", "file_path": str(secret), "params": {"waitSeconds": 0}},
        {"action": "act", "browser_action": "upload", "params": {"filePath": str(secret), "waitSeconds": 0}},
        {"action": "generate_web", "file_path": str(secret), "params": {"waitSeconds": 0}},
    ):
        out = _call(mcp, **kwargs)
        assert not out["ok"], out
        assert "PATH_OUTSIDE_JOB_DIR" in json.dumps(out) or "job directory" in json.dumps(out)
    for path in (job, export):
        out = _call(mcp, action="act", browser_action="upload", file_path=str(path), params={"waitSeconds": 0})
        assert out["ok"], out
        out = _call(mcp, action="generate_web", file_path=str(path), params={"waitSeconds": 0})
        assert out["ok"], out


def test_legacy_server_upload_and_web_generation_are_confined(store: Store, tmp_path: Path) -> None:
    secret, job, _export = _files(store, tmp_path)
    mcp = create_mcp(store)

    def call(name, **args):
        return asyncio.run(mcp.call_tool(name, args))

    for name, args in (
        ("provider_browser_act", {"action": "upload", "file_path": str(secret), "wait_seconds": 0}),
        ("generate_model_tripo_web", {"image_path": str(secret), "wait_seconds": 0}),
        ("generate_model_meshy_web", {"image_path": str(secret), "wait_seconds": 0}),
    ):
        with pytest.raises(Exception, match="job directory"):
            call(name, **args)
    call("provider_browser_act", action="upload", file_path=str(job), wait_seconds=0)
    call("generate_model_tripo_web", image_path=str(job), wait_seconds=0)
