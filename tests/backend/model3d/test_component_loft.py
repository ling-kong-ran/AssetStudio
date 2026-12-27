import asyncio
import json

import numpy as np
import pytest
from component_fixtures import small_uv_pictures
from PIL import Image

from core_daemon.local_reconstruction import measure_parts, reconstruct
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store


@pytest.fixture(autouse=True)
def small_pictures(monkeypatch):
    small_uv_pictures(monkeypatch)


def _sheet(images, path):
    """Front, right and top on a 2 x 2 sheet; the upper left repeats the right view."""
    sheet = Image.new("RGBA", (400, 400))
    for k, offset in (("front", (0, 200)), ("right", (200, 200)), ("top", (200, 0)), ("right", (0, 0))):
        sheet.paste(images[k], offset)
    sheet.save(path)
    return str(path)


def panels(root):
    images = {}
    for k, h, w in (("top", 120, 160), ("front", 80, 120), ("right", 80, 160)):
        pix = np.zeros((h, w, 4), np.uint8)
        y, x = np.indices((h, w))
        gray = (110, 110, 110, 255)
        blue = (54, 103, 198, 255)
        if k == "top":
            pix[36:84, :] = gray
            pix[40:80, 8:-8] = (189, 125, 70, 255)
            for c in (16, 103):
                hull = ((y - c) / 16.0) ** 2 + ((x - 56) / 32.0) ** 2 < 1.0
                patch = ((y - c) / 16.0) ** 2 + ((x - 56) / 18.0) ** 2 < 1.0
                pix[hull] = gray
                pix[patch] = blue
        elif k == "front":
            pix[:, 36:84] = gray
            for c in (16, 103):
                pix[(y - 40) ** 2 + (x - c) ** 2 < 16**2] = blue
        else:
            pix[:] = gray
            pix[24:56, 38:75] = blue
        im = Image.new("RGBA", (200, 200))
        im.paste(Image.fromarray(pix), ((200 - w) // 2, (200 - h) // 2))
        images[k] = im
    return _sheet(images, root / "input.png"), images


def _mcp(server, action, *, asset_id=None, **params):
    payload = {"action": action, "params": params}
    if asset_id:
        payload["asset_id"] = asset_id
    result = asyncio.run(server.call_tool("model_3d", payload))
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


MAT = {"metallic": 0.3, "roughness": 0.5}


def test_reviewed_independent_enclosure_needs_no_attached_pair(tmp_path):
    _, images = panels(tmp_path)
    images["top"].paste((0, 0, 0, 0), (0, 0, 200, 76))
    images["top"].paste((0, 0, 0, 0), (0, 124, 200, 200))
    images["front"].paste((0, 0, 0, 0), (0, 0, 76, 200))
    images["front"].paste((0, 0, 0, 0), (124, 0, 200, 200))
    result = reconstruct(
        Store(tmp_path / "db"),
        ref_4view_path=_sheet(images, tmp_path / "enclosure.png"),
        method="component_loft",
        resolution=48,
        material_plan=MAT,
        _refine={"independent": True},
    )
    assert not result["pairedCandidates"]
    assert result["audit"]["method"] == "component_loft"
    assert result["audit"]["delivery"]["meshCount"] == 1


def test_automatic_loft_and_reopen_through_mcp(tmp_path):
    store = Store(tmp_path / "db")
    mcp = create_compact_mcp(store)
    sheet, images = panels(tmp_path)
    response = _mcp(mcp, "reconstruct", ref_4view_path=sheet, target_length=3, material_plan=MAT)
    assert response["ok"], response
    data = response["data"]
    assert data["audit"]["method"] == "component_loft"
    assert len(data["pairedCandidates"]) == data["audit"]["pairCount"] == 1
    report = data["audit"]["delivery"]
    assert report["meshCount"] == data["audit"]["partCount"] == 3
    assert data["audit"]["regionCount"] == len(data["parts"])
    assert report["triangles"] == data["stats"]["triangles"]
    assert report["structure"]["distinctPivotCount"] == 3
    assert not report["degenerateTriangles"] and not report["zeroAreaTexturedUVs"]
    assert min(report["perViewIoU"].values()) > 70
    assert report["bounds"]["size"][2] == pytest.approx(3)
    assert report["heldOut"] and not data["audit"]["exact"]
    audit = _mcp(
        mcp,
        "delivery_audit",
        asset_id=data["asset"]["id"],
        ref_4view_path=sheet,
        expected_parts=data["stats"]["partNames"],
    )
    assert audit["ok"] and audit["data"]["structure"]["independentPivotCandidates"]
    assert audit["data"]["perViewIoU"] == report["perViewIoU"]
    assert len(store.list_assets()) == 1
    assert not _mcp(mcp, "delivery_audit", source_glb_path=data["path"], asset_id=data["asset"]["id"])["ok"]
    assert not _mcp(mcp, "delivery_audit", expected_parts=3)["ok"]
    assert not _mcp(mcp, "reconstruct", ref_4view_path=sheet, method="guess")["ok"]
    # The upper left image is strictly withheld from geometry and paint.
    original = Image.open(sheet)
    original.paste("#77aa00", (20, 12, 179, 183))
    original.save(sheet)
    again = reconstruct(store, ref_4view_path=sheet, method="component_loft", target_length=3, material_plan=MAT)
    assert again["asset"]["sha256"] == data["asset"]["sha256"]
    assert again["audit"]["heldOut"] != report["heldOut"]
    paths = {}
    for k, img in images.items():
        if k == "top":
            img = img.transpose(Image.Transpose.ROTATE_90)
        paths[k] = tmp_path / (k + ".png")
        img.save(paths[k])
    loose = reconstruct(store, views=paths, method="component_loft", target_length=3, material_plan=MAT)
    assert loose["asset"]["sha256"] == data["asset"]["sha256"]
    assert loose["audit"]["heldOut"] is None
    assert loose["stats"]["topOrientation"] == "x_horiz"


def test_explicit_mode_and_conservative_fallback(tmp_path):
    sheet, _ = panels(tmp_path)
    db = Store(tmp_path / "models")
    baseline = reconstruct(db, ref_4view_path=sheet, method="visual_hull", resolution=40, material_plan=MAT)
    assert baseline["audit"]["method"] == "visual_hull"
    assert baseline["stats"]["silhouetteStage"] == "voxel_grid"
    assert baseline["audit"]["delivery"]["structure"]["status"] == "single_mesh"
    im = Image.open(sheet)
    im.paste("#606060", (228, 80, 372, 120))
    im.save(sheet)
    with pytest.raises(Problem):
        reconstruct(db, ref_4view_path=sheet, method="component_loft", material_plan=MAT)
    assert len(db.list_assets()) == 1
    fallback = reconstruct(db, ref_4view_path=sheet, resolution=40, material_plan=MAT)
    assert fallback["audit"]["method"] == "visual_hull"
    assert fallback["audit"]["pairCount"] == 1
    assert fallback["audit"]["fallbackReason"]


def test_tiny_foreground_survives_only_before_downsampling():
    rgb = np.zeros((512, 512, 3), np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[10:14, 10:14] = True
    result = measure_parts({k: (rgb, mask) for k in ("front", "right", "top")})
    assert result["status"] == "insufficient_detail"
    assert not result["pairedCandidates"]


def test_mirrored_top_applies_to_both_loft_and_readback(tmp_path, monkeypatch):
    from core_daemon import fidelity

    db = Store(tmp_path / "db")
    sheet, images = panels(tmp_path)
    baseline = reconstruct(db, ref_4view_path=sheet, material_plan=MAT)
    image = Image.open(sheet)
    image.paste(images["top"].transpose(Image.Transpose.FLIP_LEFT_RIGHT), (200, 0))
    image.save(sheet)
    # The synthetic side is rectangular and gives no alignment preference.
    # Supply the registration result to isolate how the rest of the pipeline uses it.
    align = fidelity.hull_alignment

    def mirrored(*args, **kwargs):
        return {**align(*args, **kwargs), "flip": (True, False)}

    monkeypatch.setattr(fidelity, "hull_alignment", mirrored)
    result = reconstruct(db, ref_4view_path=sheet, material_plan=MAT)
    assert result["audit"]["method"] == "component_loft"
    assert result["audit"]["topFlip"] == [True, False]
    before = baseline["audit"]["delivery"]["perViewIoU"]
    assert result["audit"]["delivery"]["perViewIoU"] == pytest.approx(before, abs=1.0)
    mcp = create_compact_mcp(db)
    opts = {"asset_id": result["asset"]["id"], "ref_4view_path": sheet}
    check = _mcp(mcp, "delivery_audit", **opts, flip_top=result["audit"]["topFlip"])
    assert check["data"]["perViewIoU"] == result["audit"]["delivery"]["perViewIoU"]
    assert not _mcp(mcp, "delivery_audit", **opts, flip_top=[1, 0])["ok"]


def test_auto_retries_if_the_loft_glb_is_rejected(tmp_path, monkeypatch):
    from core_daemon import delivery_audit

    sheet, _ = panels(tmp_path)
    db = Store(tmp_path / "db")
    original = delivery_audit.audit_delivery

    def reject_parts(path, **kwargs):
        if kwargs.get("expected_parts"):
            raise Problem(422, "invalid candidate")
        return original(path, **kwargs)

    monkeypatch.setattr(delivery_audit, "audit_delivery", reject_parts)
    result = reconstruct(db, ref_4view_path=sheet, resolution=40, material_plan=MAT)
    assert result["audit"]["method"] == "visual_hull"
    assert "invalid candidate" in result["audit"]["fallbackReason"]
    assert result["audit"]["delivery"]["meshCount"] == 1
    with pytest.raises(Problem, match="invalid candidate"):
        reconstruct(db, ref_4view_path=sheet, resolution=40, method="component_loft", material_plan=MAT)
    assert len(db.list_assets()) == 1


@pytest.mark.parametrize("action", ["blender_build", "blender_session"])
def test_mcp_rejects_noop_scripts_before_session_is_created(tmp_path, action):
    server = create_compact_mcp(Store(tmp_path / "catalog"))
    empty = tmp_path / "empty.py"
    empty.write_text("    ")
    for opts in [{"code": "x = 1"}, {"script": "    "}, {"script": 10}, {"script_path": str(empty)}]:
        response = _mcp(server, action, op="exec", **opts)
        assert not response["ok"] and response["error"]["code"] == "HTTP_422", response
        assert "params.script" in response["error"]["message"]


def test_side_view_is_explicit_and_right_alias_is_rejected(tmp_path):
    sheet, images = panels(tmp_path)
    server = create_compact_mcp(Store(tmp_path / "catalog"))
    paths = {}
    for key, im in images.items():
        name = "side" if key == "right" else key
        paths[name] = str(tmp_path / (name + ".png"))
        im.save(paths[name])
    response = _mcp(
        server,
        "fidelity_score",
        ref_image_path=sheet,
        render_views=paths,
        construction_views=["front", "side", "top"],
    )
    assert response["ok"], response
    assert set(response["data"]["constructionViews"]) == {"front", "side", "top"}
    assert "side" not in response["data"]["heldOutViews"]
    # Aliasing "right" -> "side" in render_views is rejected.
    assert not _mcp(
        server,
        "fidelity_score",
        ref_image_path=sheet,
        render_views={"front": paths["front"], "right": paths["side"], "top": paths["top"]},
        construction_views=["front", "side", "top"],
    )["ok"]
