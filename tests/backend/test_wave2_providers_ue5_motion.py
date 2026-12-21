"""Exercise provider HTTP jobs, UE5 exchange, retargeting and video inference."""
import asyncio
from collections import Counter
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from core_daemon import commercial, motion_edit, motion_engine, providers
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.publish import bridge_scripts, editor_path
from core_daemon.store import Problem, Store, file_digest, inspect_glb
from glb_fixture import assert_glb_matches_except_licence, sample_glb
from cloud_fixture import offline_licence


TOKEN = "wave2-test-local-service-token"
TEST_KEY = "msy_local_provider_test_1234"
API_PATH = "/openapi/v2/text-to-3d"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("MESHY_API_KEY", raising=False)
    store = Store(tmp_path / "catalog")
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield store, client


@pytest.fixture
def paid_workspace(workspace, monkeypatch):
    store, _ = workspace
    # A signed paid-plan licence for this temporary store; the entitlement check stays active.
    offline_licence(store, "commercial")
    return workspace


def wait_job(client, submission):
    assert submission.status_code == 200, submission.text
    job_id = submission.json()["jobId"]
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        response = client.get(f"/production/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for job {job_id}")


def entries(response):
    assert response.status_code == 200, response.text
    assert TEST_KEY not in response.text
    return {p["id"]: p for p in response.json()["providers"]}


def test_provider_configuration_and_mcp_discovery(workspace, monkeypatch):
    store, client = workspace
    registry = entries(client.get("/production/providers"))
    assert set(registry) == {"tripo_web", "meshy_web", "meshy_api"}
    assert registry["meshy_api"]["configured"] is False
    assert registry["tripo_web"]["url"] == "https://studio.tripo3d.ai/"
    assert registry["meshy_web"]["url"] == "https://app.meshy.ai/"

    def configure(key):
        return client.post("/production/providers/config", json={"provider": "meshy_api", "apiKey": key})

    configured = entries(configure(TEST_KEY))["meshy_api"]
    assert configured["configured"] and configured["maskedKey"] == "msy_****1234"
    config_path = store.root / "providers.json"
    assert config_path.is_file()
    if os.name == "nt":
        assert TEST_KEY not in config_path.read_text(encoding="utf-8")
    else:
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
    assert entries(client.get("/production/providers"))["meshy_api"] == configured
    status = client.get("/production/status")
    assert entries(status)["meshy_api"] == configured
    assert isinstance(status.json()["editors"]["unreal"]["available"], bool)
    bad_key = "invalid-" + TEST_KEY
    invalid = configure(bad_key)
    assert invalid.status_code == 422 and TEST_KEY not in invalid.text
    assert entries(client.get("/production/providers"))["meshy_api"] == configured

    mcp = create_compact_mcp(store)
    tools = {t.name: t.inputSchema for t in asyncio.run(mcp.list_tools())}
    assert "unreal" in schema_values(tools["assets"]["properties"]["target"])
    assert "generate_model" in schema_values(tools["model_3d"]["properties"]["action"])
    result = asyncio.run(mcp.call_tool("studio_info", {"action": "providers"}))
    assert configured["maskedKey"] in str(result) and TEST_KEY not in str(result)

    monkeypatch.setenv("MESHY_API_KEY", "msy_environment_override_5678")
    assert entries(configure(None))["meshy_api"]["maskedKey"] == "msy_****5678"
    monkeypatch.delenv("MESHY_API_KEY")
    assert entries(client.get("/production/providers"))["meshy_api"]["configured"] is False
    assert "meshy_api" not in json.loads(config_path.read_text(encoding="utf-8"))


def schema_values(prop):
    """Every literal a JSON Schema property accepts, through anyOf/enum/const (optional parameters nest them)."""
    found = list(prop.get("enum", [])) + ([prop["const"]] if "const" in prop else [])
    for branch in prop.get("anyOf", []):
        found += schema_values(branch)
    return found


@contextmanager
def meshy_server(monkeypatch, model_bytes):
    calls = []
    polls = Counter()

    class Meshy(BaseHTTPRequestHandler):
        def respond(self, status, payload):
            self.send_response(status)
            binary = isinstance(payload, bytes)
            data = payload if binary else json.dumps(payload).encode()
            self.send_header("Content-Type", "model/gltf-binary" if binary else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body))
            if self.path != API_PATH or body.get("mode") not in {"preview", "refine"}:
                self.respond(400, {})
            else:
                self.respond(202, {"result": body["mode"] + "-id"})

        def do_GET(self):
            calls.append((self.path, self.headers.get("Authorization"), None))
            if self.path.startswith("/files/"):
                self.respond(200, model_bytes)
                return
            task_id = self.path.rsplit("/", 1)[-1]
            if self.path != f"{API_PATH}/{task_id}" or task_id not in {"preview-id", "refine-id"}:
                self.respond(404, {})
                return
            polls[task_id] += 1
            url = f"http://127.0.0.1:{self.server.server_port}/files/{task_id}.glb"
            status = "IN_PROGRESS" if polls[task_id] == 1 else "SUCCEEDED"
            self.respond(200, {"id": task_id, "status": status, "model_urls": {"glb": url}})

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Meshy) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setattr(providers, "MESHY_TEXT_TO_3D_URL", f"http://127.0.0.1:{server.server_port}{API_PATH}")
        monkeypatch.setattr(providers, "MESHY_POLL_SECONDS", 0.005)
        try:
            yield calls
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("refine", [False, True], ids=["preview-httpx", "refine-urllib"])
def test_meshy_job_download_and_provenance(workspace, monkeypatch, refine):
    store, client = workspace
    monkeypatch.setenv("MESHY_API_KEY", TEST_KEY)
    if refine:
        monkeypatch.setattr(providers, "httpx", None)
    content = sample_glb()
    prompt = "A polished jade mask"
    body = {"prompt": prompt, "provider": "meshy_api", "artStyle": "sculpture", "refine": refine}
    with meshy_server(monkeypatch, content) as calls:
        job = wait_job(client, client.post("/production/model", json=body))
    assert job["status"] == "succeeded", job
    asset = job["asset"]
    assert asset["source"] == "meshy"
    assert asset["sha256"] == hashlib.sha256(content).hexdigest()
    assert store.asset_path(asset["id"]).read_bytes() == content
    history = client.get(f"/assets/{asset['id']}/history").json()["revisions"]
    assert len(history) == 1 and history[0]["source"] == "meshy"
    op = history[0]["operation"]
    assert (op["kind"], op["provider"], op["prompt"], op["artStyle"]) == ("model", "meshy_api", prompt, "sculpture")
    assert op["previewTaskId"] == "preview-id"
    if refine:
        assert op["refineTaskId"] == "refine-id"
    assert TEST_KEY not in json.dumps(history)
    modes = ["preview", "refine"] if refine else ["preview"]
    expected_paths = []
    for mode in modes:
        expected_paths.extend([API_PATH, f"{API_PATH}/{mode}-id", f"{API_PATH}/{mode}-id"])
    assert [path for path, _, _ in calls] == [*expected_paths, f"/files/{modes[-1]}-id.glb"]
    assert all(auth == "Bearer " + TEST_KEY for _, auth, _ in calls[:-1])
    assert calls[-1][1] is None
    posts = [payload for _, _, payload in calls if payload is not None]
    assert [p["mode"] for p in posts] == modes
    assert prompt in posts[0]["prompt"]
    assert "sculpture" in json.dumps(posts[0])
    assert [stage["request"] for stage in op["tasks"]] == posts
    if refine:
        assert posts[1]["preview_task_id"] == op["previewTaskId"]


def test_meshy_omits_art_style_when_not_supplied(workspace, monkeypatch):
    _, client = workspace
    monkeypatch.setenv("MESHY_API_KEY", TEST_KEY)
    with meshy_server(monkeypatch, sample_glb()) as calls:
        job = wait_job(client, client.post("/production/model", json={"prompt": "A wooden crate", "provider": "meshy_api"}))
    assert job["status"] == "succeeded", job
    posts = [payload for _, _, payload in calls if payload is not None]
    assert posts[0]["prompt"] == "A wooden crate"
    assert "Art style:" not in posts[0]["prompt"]
    assert "realistic" not in posts[0]["prompt"]


def test_meshy_rejects_invalid_download(workspace, monkeypatch):
    store, client = workspace
    monkeypatch.setenv("MESHY_API_KEY", TEST_KEY)
    with meshy_server(monkeypatch, b"incomplete glTF") as calls:
        job = wait_job(client, client.post("/production/model", json={"prompt": "An oak", "provider": "meshy_api"}))
    assert calls[-1][0] == "/files/preview-id.glb"
    assert job["status"] == "failed" and "GLB" in job["error"]
    assert not store.list_assets()
    assert not list(store.stage.iterdir())


@pytest.mark.blender
def test_mcp_generates_with_meshy_and_publishes_to_unreal(workspace, monkeypatch):
    store, _ = workspace
    mcp = create_compact_mcp(store)
    monkeypatch.setenv("MESHY_API_KEY", TEST_KEY)

    def call(tool, **args):
        res = asyncio.run(mcp.call_tool(tool, args))
        envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
        assert envelope["ok"] is True, envelope
        return envelope["data"]

    with meshy_server(monkeypatch, sample_glb()):
        asset = call("model_3d", action="generate_model", prompt="A bronze bell", params={"provider": "meshy_api"})
    assert asset["source"] == "meshy"
    assert store.history(asset["id"])[0]["operation"]["previewTaskId"] == "preview-id"
    receipt = call("assets", action="publish", asset_id=asset["id"], target="unreal")
    assert receipt["mode"] == "ue5_bundle"
    assert receipt["licence"] == "non-commercial"
    assert file_digest(store.asset_path(asset["id"])) == asset["sha256"]
    assert_glb_matches_except_licence(
        Path(receipt["glbPath"]).read_bytes(),
        store.asset_path(asset["id"]).read_bytes(),
        "non-commercial",
    )


@pytest.fixture(scope="module")
def skinned_model(tmp_path_factory):
    out = tmp_path_factory.mktemp("humanoid") / "performer.glb"
    script = Path(__file__).with_name("make_skeletal_fixture.py")
    subprocess.run([editor_path("blender"), "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python", str(script), "--", str(out)], check=True, timeout=90)
    inspect_glb(out)
    return out


def test_free_plan_can_publish_to_unreal_with_non_commercial_mark(workspace, tmp_path):
    store, client = workspace
    source = tmp_path / "free.glb"
    source.write_bytes(sample_glb())
    asset = store.import_path(source)
    response = client.post(f"/assets/{asset['id']}/publish/unreal", json={"projectPath": str(tmp_path)})
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["licence"] == "non-commercial"
    bundle = tmp_path / "AssetStudioAssets" / asset["id"]
    manifest = json.loads((bundle / "asset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["licence"] == "non-commercial"


@pytest.mark.blender
def test_publish_unreal_bundle_reuse_and_tamper(paid_workspace, skinned_model, tmp_path):
    store, client = paid_workspace
    asset = store.import_path(skinned_model)
    route = f"/assets/{asset['id']}/publish/unreal"
    response = client.post(route, json={"projectPath": str(tmp_path)})
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["mode"] == "ue5_bundle" and receipt["reused"] is False
    bundle = tmp_path / "AssetStudioAssets" / asset["id"]
    manifest = json.loads(Path(receipt["path"]).read_text(encoding="utf-8"))
    assert Path(receipt["path"]) == bundle / "asset_manifest.json"
    assert manifest["assetId"] == asset["id"]
    assert manifest["coordinates"] and manifest["units"]
    reopened = manifest["conversion"]["fbx"]
    assert reopened["meshes"] == 1 and reopened["armatures"] == 1 and reopened["actions"] > 0
    files = {"model.fbx": "fbxPath", "model.glb": "glbPath", "import_to_ue5.py": "importScript"}
    for name, field in files.items():
        path = bundle / name
        assert Path(receipt[field]) == path
        assert manifest["files"][name] == receipt["files"][str(path)] == file_digest(path)
    expected_until = commercial.licence_info(store)["licenceUntil"]
    assert manifest["licence"] == receipt["licence"] == "commercial"
    assert manifest["licenceUntil"] == receipt["licenceUntil"] == expected_until
    assert_glb_matches_except_licence(
        (bundle / "model.glb").read_bytes(),
        skinned_model.read_bytes(),
        "commercial",
        expected_until,
    )
    assert (bundle / "model.fbx").read_bytes().startswith(b"Kaydara FBX Binary")
    bridge = Path(__file__).resolve().parents[2] / "bridges" / "unreal" / "import_asset.py"
    assert (bundle / "import_to_ue5.py").read_bytes() == bridge.read_bytes()
    repeated = client.post(route, json={"projectPath": str(tmp_path)})
    assert repeated.status_code == 200, repeated.text
    assert repeated.json() == {**receipt, "reused": True}
    (bundle / "model.fbx").write_bytes(b"edited")
    assert client.post(route, json={"projectPath": str(tmp_path)}).status_code == 409


@pytest.mark.blender
def test_unreal_project_publish(paid_workspace, skinned_model, tmp_path, monkeypatch):
    store, client = paid_workspace
    project = tmp_path / "MotionProject.uproject"
    project.write_text(json.dumps({"FileVersion": 3}), encoding="utf-8")
    # Keep the editor's derived data in the temporary project, including on hosts
    # where no per-user Zen cache service is running.
    config = tmp_path / "Config"
    config.mkdir()
    (config / "DefaultEngine.ini").write_text(
        "[DerivedDataCacheGraphs]\n"
        "Installed=(ProjectPak, InstalledProjectPak, EnginePak=InstalledEnginePak, Local=InstalledLocal)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UE-LocalDataCachePath", str(tmp_path / "DDC"))
    asset = store.import_path(skinned_model)
    route = f"/assets/{asset['id']}/publish/unreal"
    try:
        editor_path("unreal")
    except Problem:
        expected_mode = "ue5_bundle"
    else:
        expected_mode = "ue5_import"
    with monkeypatch.context() as missing_editor:
        missing_editor.setenv("ASSET_STUDIO_UNREAL", str(tmp_path / "missing-editor.exe"))
        offline = client.post(route, json={"projectPath": str(project)})
    assert offline.status_code == 200, offline.text
    assert offline.json()["mode"] == "ue5_bundle"
    response = client.post(route, json={"projectPath": str(project)})
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["mode"] == expected_mode
    if expected_mode == "ue5_import":
        native = json.loads(Path(receipt["path"]).read_text(encoding="utf-8"))
        assert native["status"] == "succeeded" and native["assetId"] == asset["id"]
        assert {"AnimSequence", "Skeleton", "SkeletalMesh"} <= {item["class"] for item in native["assets"]}
        for item in native["assets"]:
            if item["class"] == "AnimSequence":
                assert item["durationSeconds"] > 0
            package = item["path"].removeprefix("/Game/").split(".")[0]
            assert package.startswith(f"AssetStudioAssets/{asset['id']}/")
            assert file_digest(tmp_path / "Content" / (package + ".uasset")) == item["sha256"]
    repeated = client.post(route, json={"projectPath": str(project)})
    assert repeated.status_code == 200 and repeated.json() == {**receipt, "reused": True}


def test_packaged_bridge_check(tmp_path, monkeypatch):
    scripts = ("unreal/import_asset.py", "blender_deliver.py", "blender_refine.py")
    source = Path(__file__).resolve().parents[2] / "bridges"
    for script in scripts:
        out = tmp_path / "bridges" / script
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((source / script).read_bytes())
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.delenv("ASSET_STUDIO_BRIDGES", raising=False)
    assert bridge_scripts() == tmp_path / "bridges"
    for script in scripts:
        path = tmp_path / "bridges" / script
        path.unlink()
        with pytest.raises(Problem, match=script):
            bridge_scripts()
        path.write_bytes((source / script).read_bytes())


@pytest.mark.blender
def test_retarget_motion_preserves_skin_and_drives_bones(tmp_path, skinned_model):
    plan = {"name": "LookUp", "fps": 12, "poses": [
        {"time": 0, "root": [0, 0, 0], "rotations": {"Head": [0, 0, 0]}},
        {"time": 1, "root": [0.2, 0, 0], "rotations": {"Head": [45, 0, 0]}},
    ]}
    source = tmp_path / "source.glb"
    source.write_bytes(motion_engine.text_motion_glb(plan))
    output = tmp_path / "retargeted.glb"
    output.write_bytes(
        motion_edit.retarget_motion(
            source,
            skinned_model,
            source_skeleton_standard="assetstudio_engine",
            target_skeleton_standard="assetstudio_engine",
        )
    )
    inspect_glb(output)
    before = motion_edit._load_glb(skinned_model)
    after = motion_edit._load_glb(output)
    assert after.gltf["skins"] == before.gltf["skins"]
    assert after.gltf["meshes"] == before.gltf["meshes"]
    clip, *original_clips = after.gltf["animations"]
    assert original_clips == before.gltf["animations"] and clip["name"] == "LookUp"
    joints = after.gltf["skins"][0]["joints"]
    tracks = {}
    for channel in clip["channels"]:
        node = channel["target"]["node"]
        assert node in joints
        sampler = clip["samplers"][channel["sampler"]]
        times = motion_edit._read_accessor(after, sampler["input"]).ravel()
        np.testing.assert_allclose(times, np.linspace(0, 1, 13), atol=1e-6)
        values = motion_edit._read_accessor(after, sampler["output"])
        tracks[(after.gltf["nodes"][node]["name"], channel["target"]["path"])] = values
    head = tracks["Head", "rotation"]
    np.testing.assert_allclose(np.linalg.norm(head, axis=1), 1, atol=1e-5)
    angle = 2 * np.arccos(np.clip(abs(np.dot(head[0], head[-1])), 0, 1))
    assert np.degrees(angle) == pytest.approx(45, abs=0.01)
    hips = tracks["Hips", "translation"]
    assert np.linalg.norm(hips[-1] - hips[0]) > 0.05


def test_video_motion_runs_pose_and_reports_no_human(workspace, tmp_path, monkeypatch):
    import mediapipe as mp

    store, client = workspace
    video = tmp_path / "empty-stage.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (128, 96))
    assert writer.isOpened()
    try:
        for brightness in range(8):
            writer.write(np.full((96, 128, 3), brightness * 8, np.uint8))
    finally:
        writer.release()
    # Count genuine inference calls so an early decoder/path failure cannot pass.
    process = mp.solutions.pose.Pose.process
    processed = []

    def observe(pose, rgb):
        result = process(pose, rgb)
        processed.append(result.pose_world_landmarks)
        return result

    monkeypatch.setattr(mp.solutions.pose.Pose, "process", observe)
    job = wait_job(client, client.post("/production/motion/video", params={"name": video.name},
                                       headers={"Content-Type": "video/mp4"}, content=video.read_bytes()))
    assert processed == [None] * 8
    assert job["kind"] == "motion_video" and job["status"] == "failed"
    assert "未检测到可靠的人体姿态" in job["error"]
    assert "asset" not in job and not store.list_assets()
