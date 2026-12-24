"""A file an agent names has to lie in an agent job directory or, where that is allowed, in the asset store."""
from __future__ import annotations

from pathlib import Path

import pytest

from links import link_folder
from core_daemon import agent_cli
from core_daemon.store import Problem, Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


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
