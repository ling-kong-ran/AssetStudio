"""An agent-written glTF may not make Blender read files outside the agent's folders."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
from pathlib import Path

import pytest

from links import link_folder
from core_daemon import gltf_guard
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem, Store

DATA_PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def _doc(image="tex.png", buffer="model.bin") -> dict:
    return {"asset": {"version": "2.0"}, "images": [{"uri": image}], "buffers": [{"uri": buffer, "byteLength": 4}]}


def _gltf(path: Path, doc: dict) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _glb(path: Path, doc: dict) -> Path:
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(raw)) + struct.pack("<I4s", len(raw), b"JSON") + raw)
    return path


def _job(store: Store) -> Path:
    job = store.root / "agent_model_jobs" / "am_0123456789ab"
    job.mkdir(parents=True, exist_ok=True)
    (job / "tex.png").write_bytes(b"png")
    (job / "model.bin").write_bytes(b"bin!")
    return job


def _app_run(**more):
    return MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", "appRun": True, **more})


def test_uris_inside_the_job_directory_and_data_uris_pass(store: Store, tmp_path: Path) -> None:
    job = _job(store)
    for doc in (_doc(), _doc("sub/../tex.png", "./model.bin"), _doc(DATA_PNG, "data:application/octet-stream;base64,AAAA"),
                _doc(str(job / "tex.png"), (job / "model.bin").as_uri()), _doc("%74ex.png")):
        gltf_guard.check_model_uris(store, _gltf(job / "m.gltf", doc), "params.glb_path")
        gltf_guard.check_model_uris(store, _glb(job / "m.glb", doc), "params.glb_path")
    exports = store.exports / "tex.png"
    exports.write_bytes(b"png")
    gltf_guard.check_model_uris(store, _gltf(job / "m.gltf", _doc(str(exports))), "f")  # asset store counts


def test_references_outside_are_rejected_in_gltf_and_in_glb(store: Store, subtests) -> None:
    for image, buffer in [
        ("../../../outside/secret.png", "model.bin"),
        ("tex.png", "../../../outside/secret.bin"),
        ("/etc/passwd", "model.bin"),
        ("file:///etc/passwd", "model.bin"),
        ("file://localhost/etc/passwd", "model.bin"),
        ("tex.png", "%2e%2e/%2e%2e/outside/secret.bin"),
        ("http://example.invalid/x.png", "model.bin"),
        ("https://example.invalid/x.png", "model.bin"),
        ("ftp://example.invalid/x.png", "model.bin"),
        ("file://server/share/x.png", "model.bin"),
        *([(uri, "model.bin") for uri in ("C:/Windows/win.ini", "\\\\server\\share\\x.png", "file:///C:/Windows/win.ini")]
          if os.name == "nt" else []),  # absolute paths on Windows only
    ]:
        with subtests.test(image=image, buffer=buffer):
            job = _job(store)
            for write, name in ((_gltf, "m.gltf"), (_glb, "m.glb"), (_gltf, "disguised.glb")):
                with pytest.raises(Problem) as err:
                    gltf_guard.check_model_uris(store, write(job / name, _doc(image, buffer)), "params.base_glb_path")
                assert err.value.code == "PATH_OUTSIDE_JOB_DIR" and "data: URI" in str(err.value)


def test_a_link_and_another_job_do_not_help(store: Store, tmp_path: Path) -> None:
    job = _job(store)
    other = store.root / "agent_model_jobs" / "am_bbbbbbbbbbbb"
    outside = tmp_path / "outside"
    for folder in (other, outside):
        folder.mkdir()
        (folder / "secret.png").write_bytes(b"x")
    link_folder(job / "link", outside)
    assert (job / "link" / "secret.png").is_file()
    token = _app_run(workDir=str(job))
    try:
        gltf_guard.check_model_uris(store, _gltf(job / "m.gltf", _doc()), "f")
        for uri in ("link/secret.png", f"../{other.name}/secret.png", str(other / "secret.png"), (other / "secret.png").as_uri()):
            with pytest.raises(Problem) as err:
                gltf_guard.check_model_uris(store, _gltf(job / "m.gltf", _doc(uri)), "f")
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR", uri
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_a_file_that_is_not_a_model_is_refused(store: Store) -> None:
    job = _job(store)
    for content in (b"not json", b"[]", b"glTF\x02\x00", b""):
        bad = job / "bad.glb"
        bad.write_bytes(content)
        with pytest.raises(Problem) as err:
            gltf_guard.check_model_uris(store, bad, "f")
        assert err.value.code == "MODEL_NOT_READABLE"


def test_the_mcp_applies_it_to_runs_the_app_started(store: Store, tmp_path: Path) -> None:
    job = _job(store)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.png").write_bytes(b"x")
    evil = _gltf(job / "evil.gltf", _doc(str(outside / "secret.png")))
    mcp = create_compact_mcp(store)

    def call(**args):
        res = asyncio.run(mcp.call_tool("model_3d", args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    token = _app_run()
    try:
        for params in ({"op": "init", "base_glb_path": str(evil)}, {"op": "exec", "glb_path": str(evil), "script": "import bpy\n"}):
            out = call(action="blender_session", params=params)
            assert not out["ok"] and "PATH_OUTSIDE_JOB_DIR" in json.dumps(out), out
    finally:
        MCP_CLIENT_INFO.reset(token)
