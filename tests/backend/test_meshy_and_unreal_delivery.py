"""What goes to an Unreal project."""
import asyncio
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

from core_daemon import blender
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.publish import _folder_name, bridge_scripts, editor_path
from core_daemon.store import Problem, Store, file_digest, inspect_glb
from glb_fixture import assert_glb_matches_except_licence


TOKEN = "unreal-test-local-token-01234567"


@pytest.fixture
def workspace(tmp_path):
    store = Store(tmp_path / "catalog")
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield store, client


def test_status_and_tools_know_the_unreal_editor(workspace):
    store, client = workspace
    status = client.get("/production/status")
    assert status.status_code == 200, status.text
    assert isinstance(status.json()["editors"]["unreal"]["available"], bool)
    tools = {t.name: t.inputSchema for t in asyncio.run(create_compact_mcp(store).list_tools())}
    assert "unreal" in schema_values(tools["assets"]["properties"]["target"])


def schema_values(prop):
    """Every literal a JSON Schema property accepts, through anyOf/enum/const (optional parameters nest them)."""
    found = list(prop.get("enum", [])) + ([prop["const"]] if "const" in prop else [])
    for branch in prop.get("anyOf", []):
        found += schema_values(branch)
    return found


@pytest.fixture(scope="module")
def skinned_model(tmp_path_factory):
    out = tmp_path_factory.mktemp("humanoid") / "performer.glb"
    script = Path(__file__).with_name("make_skeletal_fixture.py")
    blender.run(script, [out], cwd=out.parent, what="fixture", timeout=90)
    inspect_glb(out)
    return out


@pytest.mark.blender
def test_publish_unreal_bundle_reuse_and_tamper(workspace, skinned_model, tmp_path):
    store, client = workspace
    asset = store.import_path(skinned_model)
    route = f"/assets/{asset['id']}/publish/unreal"
    # A folder that is no Unreal project gets no files dropped into it.
    refused = client.post(route, json={"projectPath": str(tmp_path)})
    assert refused.status_code == 422 and str(tmp_path) in refused.json()["detail"] and not (tmp_path / "AssetStudioAssets").exists()
    response = client.post(route, json={})
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["mode"] == "ue5_bundle" and receipt["reused"] is False
    bundle = store.exports / "unreal" / "AssetStudioAssets" / _folder_name(asset["name"], asset["id"])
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
    # Signed out, the user may still use it commercially, for good. The model in the library stays as it is.
    assert manifest["licence"] == receipt["licence"] == "commercial"
    assert manifest["licenceUntil"] == receipt["licenceUntil"] == "perpetual"
    assert_glb_matches_except_licence((bundle / "model.glb").read_bytes(), skinned_model.read_bytes(), "commercial", "perpetual")
    assert file_digest(store.asset_path(asset["id"])) == asset["sha256"]
    assert (bundle / "model.fbx").read_bytes().startswith(b"Kaydara FBX Binary")
    bridge = Path(__file__).resolve().parents[2] / "bridges" / "unreal" / "import_asset.py"
    assert (bundle / "import_to_ue5.py").read_bytes() == bridge.read_bytes()
    repeated = client.post(route, json={})
    assert repeated.status_code == 200, repeated.text
    assert repeated.json() == {**receipt, "reused": True}
    (bundle / "model.fbx").write_bytes(b"edited")
    assert client.post(route, json={}).status_code == 409


@pytest.mark.blender
def test_unreal_project_publish(workspace, skinned_model, tmp_path, monkeypatch):
    store, client = workspace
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
    with monkeypatch.context() as missing_editor:
        missing_editor.setenv("ASSET_STUDIO_UNREAL", str(tmp_path / "missing-editor.exe"))
        offline = client.post(route, json={"projectPath": str(project)})
    assert offline.status_code == 503 and not (tmp_path / "AssetStudioAssets").exists()
    try:
        editor_path("unreal", None)
    except Problem:
        pytest.skip("no Unreal editor on this machine")
    response = client.post(route, json={"projectPath": str(project)})
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["mode"] == "ue5_import"
    native = json.loads(Path(receipt["path"]).read_text(encoding="utf-8"))
    assert native["status"] == "succeeded" and native["assetId"] == asset["id"]
    assert {"AnimSequence", "Skeleton", "SkeletalMesh"} <= {item["class"] for item in native["assets"]}
    for item in native["assets"]:
        if item["class"] == "AnimSequence":
            assert item["durationSeconds"] > 0
        package = item["path"].removeprefix("/Game/").split(".")[0]
        assert package.startswith(f"AssetStudioAssets/{_folder_name(asset['name'], asset['id'])}/")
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
