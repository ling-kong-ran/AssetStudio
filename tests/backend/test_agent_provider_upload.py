"""provider_browser uploads: only files from an agent job directory or the asset store leave for a provider page."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from links import link_folder
from core_daemon import agent_cli
from core_daemon.mcp_compact import create_compact_mcp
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
    link = link_folder(job.parent / "link", secret.parent)
    assert (link / secret.name).is_file()
    with pytest.raises(Problem) as err:
        agent_cli.confine_agent_file(store, link / secret.name, "f", assets=True)
    assert err.value.code == "PATH_OUTSIDE_JOB_DIR"


def test_compact_upload_and_generate_web_are_confined(store: Store, tmp_path: Path) -> None:
    secret, job, export = _files(store, tmp_path)
    mcp = create_compact_mcp(store)
    for kwargs in (
        {"action": "act", "provider": "tripo", "browser_action": "upload", "file_path": str(secret), "params": {"waitSeconds": 0}},
        {"action": "act", "provider": "meshy", "browser_action": "upload", "params": {"filePath": str(secret), "waitSeconds": 0}},
        {"action": "generate_web", "provider": "tripo", "file_path": str(secret), "params": {"waitSeconds": 0}},
        {"action": "generate_web", "provider": "meshy", "file_path": str(secret), "params": {"waitSeconds": 0}},
    ):
        out = _call(mcp, **kwargs)
        assert not out["ok"], out
        assert "PATH_OUTSIDE_JOB_DIR" in json.dumps(out) or "job directory" in json.dumps(out)
    for path in (job, export):
        for provider in ("tripo", "meshy"):
            out = _call(mcp, action="act", provider=provider, browser_action="upload", file_path=str(path), params={"waitSeconds": 0})
            assert out["ok"], out
            out = _call(mcp, action="generate_web", provider=provider, file_path=str(path), params={"waitSeconds": 0})
            assert out["ok"], out
