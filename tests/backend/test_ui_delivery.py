"""Self-contained engine exports and safe concurrent UI edits."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image
import pytest

from core_daemon import ui_vector, ui_raster
from core_daemon.store import Problem, Store


@pytest.mark.parametrize("template", list(ui_vector.UI_TEMPLATES))
def test_engine_ui_packages(tmp_path, template):
    store = Store(tmp_path)
    doc = ui_vector.build_template_document(template, "tactical_slate")
    special = 'A "quoted" & <escaped> name'
    doc["artboards"][0]["root"]["children"].append({"id":"probe","type":"text","text":special})
    ui_vector.save_document(store, doc)
    for i,board in enumerate(doc["artboards"]):
        for engine in ("unity","godot"):
            result = ui_vector.export_ui(store, fmt=engine, artboard_id=board["id"])
            assert Path(result["archivePath"]).read_bytes() == base64.b64decode(result["archiveBase64"])
            with ZipFile(result["archivePath"]) as z:
                assert z.testzip() is None
                assert set(z.namelist()) == {f["filename"] for f in result["files"]} | {"manifest.json"}
                manifest_raw = z.read("manifest.json")
                manifest = json.loads(manifest_raw.decode("utf-8"))
                assert manifest["schemaVersion"] == 1
                assert manifest["target"] == engine
                assert manifest["licence"] == result["licence"] == "commercial"
                assert manifest["licenceUntil"] == result["licenceUntil"] == "perpetual"
                assert manifest["licenceNotice"] == result["licenceNotice"]
                assert (Path(result["path"]).parent / "manifest.json").read_bytes() == manifest_raw
                assert all(Path(f["path"]).parent == Path(result["path"]).parent for f in result["files"])
                content = z.read(result["filename"]).decode()
                if engine=="unity":
                    xml = ET.fromstring(content)
                    if not i:
                        assert any(el.get("text")==special for el in xml.iter())
                    styles = z.read(xml.find("Style").get("src")).decode()
                    assert "position: absolute" in styles and "{" not in content
                    images = re.findall(r'url\("([^"]+)"\)',styles)
                    buttons = len(xml.findall(".//{UnityEngine.UIElements}Button"))
                else:
                    assert '[gd_scene format=3]' in content
                    images = re.findall(r'path="([^"]+\.png)"',content)
                    buttons = content.count('type="Button"')
                if board["id"]=="ab_inventory":
                    assert buttons == 42
                if board["id"]=="ab_radial_wheel":
                    assert buttons == 14
                assert images
                for key in set(images):
                    with Image.open(BytesIO(z.read(key))) as image:
                        assert image.mode == "RGBA" and image.getbbox()


def test_exports_do_not_overwrite_and_icon_paths_render(tmp_path):
    store = Store(tmp_path)
    doc = ui_vector.build_template_document("inventory_backpack", "tactical_slate")
    doc["artboards"][0]["id"] = "../board"
    ui_vector.save_document(store,doc)
    a,b = [ui_vector.export_ui(store, fmt="unity") for _ in range(2)]
    assert Path(a["path"]).parent != Path(b["path"]).parent
    assert Path(a["path"]).resolve().is_relative_to((tmp_path/"ui_exports").resolve())
    for path in ui_vector.VECTOR_ICONS.values():
        with Image.open(BytesIO(ui_raster.icon(path,(255,255,255,255)))) as image:
            assert image.getbbox()


def test_concurrent_mutations_preserve_all_fields(tmp_path):
    store = Store(tmp_path)
    doc = ui_vector.build_template_document("inventory_backpack", "tactical_slate")
    ui_vector.save_document(store, doc)
    def write(i):
        ui_vector.apply_operations(store,[{"op":"set_tokens","tokens":{f"field{i}":i}}],project_id=doc["projectId"])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write,range(12)))
    saved = ui_vector.load_document(store)
    assert all(saved["tokens"][f"field{i}"]==i for i in range(12))


def test_ui_vector_rejects_implicit_defaults_and_unknown_refs(tmp_path):
    store = Store(tmp_path)
    # Fresh store does not seed apocalypse_suite automatically.
    assert ui_vector.list_projects(store)["total"] == 0
    with pytest.raises(Problem) as no_proj:
        ui_vector.load_document(store)
    assert no_proj.value.status == 404

    # Unknown template/theme rejected rather than falling back.
    with pytest.raises(Problem) as bad_tpl:
        ui_vector.build_template_document("unknown_template", "tactical_slate")
    assert bad_tpl.value.status == 422
    with pytest.raises(Problem) as bad_thm:
        ui_vector.build_template_document("combat_hud", "unknown_theme")
    assert bad_thm.value.status == 422

    # Unspecified gameTag stays empty (no genre default).
    doc = ui_vector.build_template_document("combat_hud", "tactical_slate")
    assert doc["gameTag"] == ""

    # Missing $token reference raises 422 instead of returning raw token string.
    with pytest.raises(Problem) as bad_tok:
        ui_vector.resolve_token("$nonexistent_token", doc["tokens"])
    assert bad_tok.value.status == 422

    # Unknown icon raises 422 instead of substituting "diamond".
    doc["artboards"][0]["root"]["children"].append({"id": "bad_icon", "type": "path", "icon": "no_such_icon", "size": 20})
    with pytest.raises(Problem) as bad_icon:
        ui_vector.export_artboard_svg(doc, doc["artboards"][0]["id"])
    assert bad_icon.value.status == 422

    # UE5 radial wheel export leaves centerTitle empty when omitted (no "WHEEL" fallback).
    wheel_doc = ui_vector.build_template_document("radial_wheel", "tactical_slate")
    for node in wheel_doc["artboards"][0]["root"]["children"]:
        if node.get("type") == "radial_wheel":
            node.pop("centerTitle", None)
    ue_py = ui_vector.export_ue5_umg_python(wheel_doc, wheel_doc["artboards"][0]["id"])
    assert '"WHEEL"' not in ue_py
