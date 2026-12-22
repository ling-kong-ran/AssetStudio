"""Verify VFX textures across image processing, the editor queue and GLB export."""
import asyncio
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from vfx_designs import synthetic
from core_daemon import media, motion_edit, vfx_export
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.vfx_textures import generate_vfx_texture, process_texture_bytes


TOKEN = "vfx-texture-integration-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
LAYER_FIELDS = ("url", "textureId", "label", "strength", "tile", "alphaFromLuma")
BLENDER = Path(r"E:\blander\blender.exe")


@pytest.fixture(autouse=True)
def _global_provider_only(monkeypatch):
    calls = []
    def provider(store, instruction, refs, **options):
        calls.append((instruction, refs, options))
        return {"imageBytes": _noise_png(), "source": "fixture"}
    monkeypatch.setattr(media, "configured_image", provider)
    return calls


def _encode(image, fmt="PNG"):
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def _noise_png():
    # A high-entropy image exercises texture URLs larger than 1 MiB.
    pixels = np.random.default_rng(543).integers(0, 256, (512, 512, 4), dtype=np.uint8)
    return _encode(Image.fromarray(pixels))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_process_black_to_alpha_and_resize(fmt):
    source = Image.new("RGB", (1200, 600), "black")
    source.paste("gray", (400, 0, 800, 600))
    source.paste("white", (800, 0, 1200, 600))
    png, width, height = process_texture_bytes(_encode(source, fmt))
    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG" and image.mode == "RGBA"
        assert image.size == (width, height) == (512, 256)
        alpha = image.getchannel("A")
        black, gray, white = (alpha.getpixel((x, 128)) for x in (85, 256, 426))
        assert black <= 3 and black < gray < white and white >= 245


@pytest.mark.parametrize("middle,edge", [(88, 0), (251, 254)])
def test_existing_transparency_survives_processing(middle, edge):
    source = Image.new("RGBA", (48, 16), (0, 0, 0, 255))
    source.paste((255, 255, 255, middle), (16, 0, 32, 16))
    source.paste((255, 255, 255, edge), (32, 0, 48, 16))
    png, width, height = process_texture_bytes(_encode(source), alpha_from_luma=True)
    assert (width, height) == source.size
    with Image.open(BytesIO(png)) as processed:
        assert processed.getchannel("A").tobytes() == source.getchannel("A").tobytes()


def _post_texture(client, operation, payload):
    response = client.post(f"/vfx/textures/{operation}", json=payload, headers=HEADERS)
    assert response.status_code == 200, response.text[:500]
    record = response.json()
    assert record["ok"] is True
    return record["texture"]


def _archived_png(client, texture):
    prefix = "data:image/png;base64,"
    assert texture["url"].startswith(prefix)
    png = base64.b64decode(texture["url"][len(prefix):], validate=True)
    ident = texture["textureId"]
    assert ident == hashlib.sha256(png).hexdigest()[:16]
    response = client.get(f"/vfx/textures/{ident}", headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == png
    path = Path(texture["path"])
    assert path.read_bytes() == png
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["textureId"] == ident and metadata["source"] == texture["source"]
    with Image.open(BytesIO(png)) as image:
        image.load()
        assert image.mode == "RGBA" and image.format == "PNG"
        assert image.size == (texture["width"], texture["height"])
    return png


def test_texture_api_auth_import_and_fetch(tmp_path):
    with TestClient(create_app(Store(tmp_path), TOKEN)) as client:
        source = Image.new("RGB", (80, 40), "black")
        source.paste("white", (40, 0, 80, 40))
        payload = {"imageBase64": base64.b64encode(_encode(source, "JPEG")).decode("ascii"),
                   "label": "导入遮罩", "layerId": "form0", "strength": .7, "tile": 2,
                   "alphaFromLuma": True}
        assert client.post("/vfx/textures/import", json=payload).status_code == 401
        assert client.post("/vfx/textures/generate", json={"prompt": "雾"}).status_code == 401
        texture = _post_texture(client, "import", payload)
        assert client.get(f"/vfx/textures/{texture['textureId']}").status_code == 401
        assert [texture[k] for k in ("label", "strength", "tile", "alphaFromLuma")] == ["导入遮罩", .7, 2, True]
        with Image.open(BytesIO(_archived_png(client, texture))) as image:
            assert image.size == source.size
            assert image.getpixel((10, 20))[3] == 0
            assert image.getpixel((60, 20))[3] >= 250
        assert client.get("/vfx/textures/0000000000000000", headers=HEADERS).status_code == 404


def test_texture_briefs_are_forwarded_verbatim(tmp_path, _global_provider_only):
    prompts = ["哥特血纹法阵", "剧毒浓雾", "撕裂雷电刀光", "科幻六角护盾"]
    with TestClient(create_app(Store(tmp_path), TOKEN)) as client:
        for prompt in prompts:
            texture = _post_texture(client, "generate", {"prompt": prompt})
            assert texture["source"] == "fixture"
            assert prompt in _global_provider_only[-1][0]
    assert len(_global_provider_only) == len(prompts)


@pytest.mark.parametrize("operation", ["import", "generate", "clear"])
def test_mcp_queues_layer_texture_command(tmp_path, operation):
    store = Store(tmp_path)
    mcp = create_compact_mcp(store)
    # The compact vfx tool forwards alphaFromLuma but not strength/tile: those stay at their defaults here and
    # the explicit values are covered by test_texture_api_auth_import_and_fetch on the shared texture service.
    params = {"alphaFromLuma": False, "waitSeconds": 0}
    args = {"action": "set_texture", "item_id": "effect-7", "layer_id": "form1", "params": params}
    if operation == "import":
        source = tmp_path / "noise.png"
        source.write_bytes(_noise_png())
        params["image_path"] = str(source)
        args["name"] = "颗粒"
    elif operation == "generate":
        args.update(action="generate_texture", prompt="剧毒浓雾")
        params.update(kind="mist", color="#8dff10")
    else:
        params["clear"] = True

    content = asyncio.run(mcp.call_tool("vfx", args))
    envelope = json.loads((content[0] if isinstance(content, tuple) else content)[0].text)
    assert envelope["ok"] is True, envelope
    job, summary = envelope["data"]["job"], envelope["data"]["texture"]
    assert job["status"] == "queued"
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        claimed = client.get("/commands/next", params={"clientId": "texture-test"}).json()["job"]
        assert claimed["id"] == job["id"]
        queued_texture = claimed["command"]["texture"]
        # The result never carries the inline image; only the queued command does.
        assert summary is None or "url" not in summary
        expected_texture = None
        archive = None
        if operation == "clear":
            assert summary is None
        else:
            expected_texture = {key: queued_texture[key] for key in LAYER_FIELDS}
            archive = {**summary, "url": queued_texture["url"]}
            assert {key: archive[key] for key in LAYER_FIELDS} == expected_texture
            assert (archive["strength"], archive["tile"], archive["alphaFromLuma"]) == (1.0, 1.0, False)
            png = _archived_png(client, archive)
            if operation == "import":
                assert archive["label"] == "颗粒" and len(archive["url"]) > 1024 * 1024
                with Image.open(source) as original, Image.open(BytesIO(png)) as processed:
                    assert original.tobytes() == processed.tobytes()
        assert claimed["command"] == {"type": "vfx.layer.texture", "id": "effect-7", "layerId": "form1",
                                      "texture": expected_texture, "target": "vfx"}
        ack = client.post(f"/commands/{job['id']}/complete",
                          json={"clientId": "texture-test", "lease": claimed["lease"], "result": {"ok": True}})
        assert ack.status_code == 200 and ack.json()["status"] == "succeeded"


def _rune():
    """A layered non-volume design with five layers (volume layers cannot carry 2D layer textures)."""
    graph = synthetic("campfire")["graph"]
    for layer in graph["layers"]:
        for key in ("volume", "atmosphere", "art", "solid", "ignition", "smokeCover"):
            layer.pop(key, None)
    return graph


@pytest.fixture(scope="module")
def textured_bake(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("layered-vfx-bake"))
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        # Three layers of the rune design get their own pictures.
        pixels = {"form0": _encode(Image.fromarray(np.random.default_rng(543).integers(0, 256, (96, 96, 4), dtype=np.uint8))),
                  "form4": _encode(Image.new("RGBA", (32, 24), (150, 45, 225, 78))),
                  "form3": _encode(Image.new("RGBA", (16, 8), (20, 240, 220, 99)))}
        graph = _rune()
        for layer in graph["layers"]:
            if layer["id"] in pixels:
                payload = {"imageBase64": base64.b64encode(pixels[layer["id"]]).decode("ascii"),
                           "layerId": layer["id"], "alphaFromLuma": False, "tile": 1}
                texture = _post_texture(client, "import", payload)
                layer["texture"] = {key: texture[key] for key in LAYER_FIELDS}
        items = [{"name": "Textured", "kind": "rune", "color": "#22ddff", "graph": graph},
                 {"name": "Original", "kind": "rune", "color": "#22ddff", "graph": _rune()}]
        response = client.post("/production/vfx/bake", json={"name": "textured rune", "items": items})
        assert response.status_code == 200, response.text[:500]
        job_url = "/production/jobs/" + response.json()["jobId"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            response = client.get(job_url)
            assert response.status_code == 200
            job = response.json()
            if job["status"] in ("failed", "succeeded"):
                assert job["status"] == "succeeded", job.get("error")
                asset_id = job["asset"]["id"]
                saved = store.history(asset_id)[0]["operation"]["items"][0]["graph"]
                assert saved == graph
                return store.asset_path(asset_id), pixels, graph
            time.sleep(.05)
        pytest.fail("Textured VFX bake did not finish within 30 seconds")


def test_bake_embeds_each_layer_texture_and_uvs(textured_bake):
    path, pixels, graph = textured_bake
    doc = motion_edit._load_glb(path)
    gltf = doc.gltf
    scene = gltf["scenes"][gltf["scene"]]
    edit_graph = scene["extras"]["assetStudioVfx"]["items"][0]["graph"]
    expected_ids = {layer["id"]: layer["texture"]["textureId"] for layer in graph["layers"] if "texture" in layer}
    bindings = {layer["id"]: layer["texture"] for layer in edit_graph["layers"] if "texture" in layer}
    assert {layer: binding["textureId"] for layer, binding in bindings.items()} == expected_ids
    textured_images = {binding["image"] for binding in bindings.values()}
    # Skinned batches sit at the scene root, so look at every primitive.
    used = set()
    for primitive in (p for mesh in gltf["meshes"] for p in mesh["primitives"]):
        material = gltf["materials"][primitive["material"]]
        slot = material["pbrMetallicRoughness"].get("baseColorTexture")
        if slot is None:
            continue
        assert material["alphaMode"] == "BLEND" and slot.get("texCoord", 0) == 0
        assert material["emissiveTexture"]["index"] == slot["index"]
        assert "TEXCOORD_0" in primitive["attributes"]
        used.add(gltf["textures"][slot["index"]]["source"])
    assert textured_images <= used
    for layer, binding in bindings.items():
        source = gltf["images"][binding["image"]]
        assert source["mimeType"] == "image/png" and "uri" not in source
        view = gltf["bufferViews"][source["bufferView"]]
        start = view.get("byteOffset", 0)
        assert view["buffer"] == 0 and start % 4 == 0
        # The picture is embedded as imported (src url), same size as the original.
        url = next(l["texture"]["url"] for l in graph["layers"] if l["id"] == layer)
        embedded = bytes(doc.bin_data[start:start + view["byteLength"]])
        assert embedded == base64.b64decode(url.split(",", 1)[1])
        with Image.open(BytesIO(embedded)) as actual, Image.open(BytesIO(pixels[layer])) as original:
            assert actual.size == original.size


@pytest.mark.skipif(not BLENDER.is_file(), reason="Headless Blender executable unavailable")
def test_blender_imports_baked_textures(textured_bake):
    path, _, _ = textured_bake
    script = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
assert bpy.ops.import_scene.gltf(filepath=sys.argv[-1]) == {'FINISHED'}
images = set()
for mesh in bpy.data.meshes:
    for material in mesh.materials:
        for node in material.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image:
                assert mesh.uv_layers.active is not None
                size = tuple(node.image.size)
                assert node.image.packed_file and len(node.image.pixels) == size[0] * size[1] * 4
                images.add(size)
assert {(96, 96), (32, 24), (16, 8)} <= images, images
"""
    result = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--offline-mode",
                             "--python-exit-code", "1", "--python-expr", script, "--", str(path)],
                            capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_global_media_failure_is_not_replaced_with_a_synthetic_texture(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise Problem(503, "provider unavailable")
    monkeypatch.setattr(media, "configured_image", fail)
    with pytest.raises(Problem, match="provider unavailable"):
        generate_vfx_texture(Store(tmp_path), prompt="material")


def test_rejects_corrupt_and_oversized_images():
    png = _encode(Image.new("RGB", (4, 4)))
    for invalid in (b"not an image", png[:-1], png[:-25], bytes(16 * 1024 * 1024 + 1)):
        with pytest.raises(Problem) as error:
            process_texture_bytes(invalid)
        assert error.value.status == 422


def test_direct_scene_item_export_packs_vfx_graph(tmp_path):
    png = _encode(Image.new("RGBA", (8, 8), (60, 80, 220, 128)))
    texture = {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}
    graph = _rune()
    graph["layers"][0]["texture"] = {**texture, "label": "test"}
    doc = motion_edit._load_glb(vfx_export.compile_vfx([{"kind": "mist", "color": "#88aacc", "graph": graph}], tmp_path / "mist.glb"))
    binding = doc.gltf["scenes"][0]["extras"]["assetStudioVfx"]["items"][0]["graph"]["layers"][0]["texture"]
    image = doc.gltf["images"][binding["image"]]
    view = doc.gltf["bufferViews"][image["bufferView"]]
    offset = view.get("byteOffset", 0)
    assert doc.bin_data[offset:offset + view["byteLength"]] == png


def test_opaque_material_passes_through_global_provider(tmp_path, _global_provider_only):
    result = generate_vfx_texture(Store(tmp_path), prompt="opaque", alpha_from_luma=False, size=128)
    assert result["alphaFromLuma"] is False
    assert "opaque" in _global_provider_only[0][0]
    with Image.open(result["path"]) as image:
        assert image.size == (128, 128)
