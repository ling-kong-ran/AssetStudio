import asyncio
import hashlib
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import pytest

from core_daemon.local_reconstruction import reconstruct
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, Problem


def _call(server, action, **params):
    response = asyncio.run(server.call_tool("model_3d", {"action": action, **params}))
    blocks = response[0] if isinstance(response, tuple) else response
    return json.loads(blocks[0].text)


def _images(root):
    paths = {}
    for k, box in {"front": (44, 24, 147, 167), "right": (54, 24, 137, 167), "top": (44, 54, 147, 137)}.items():
        im = Image.new("RGBA", (192, 192))
        ImageDraw.Draw(im).rectangle(box, fill="#477ab1")
        im.save(root / f"{k}.png")
        paths[k] = str(root / f"{k}.png")
    return paths


MAT = {"metallic": 0.1, "roughness": 0.65}


def test_reconstruct_mcp_local_measures_parts_and_preserves_source_bytes(tmp_path, monkeypatch):
    server = create_compact_mcp(Store(tmp_path / "catalog"))
    views = _images(tmp_path)
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kw: pytest.fail("network access"))
    got = _call(server, "reconstruct", params={"views": views, "target_length": 1.5, "resolution": 48, "material_plan": MAT})
    assert got["ok"], got
    result = got["data"]
    assert result["audit"]["exact"] is False and result["audit"]["heldOut"] is None
    assert result["parts"] and result["parts"][0]["bbox"]["z"][1] == pytest.approx(1.5, abs=.03)
    assert set(result["audit"]["unobservedViews"]) == {"back", "left", "bottom"}
    stats = result["stats"]
    assert stats["textureCount"] == 3 and stats["isWatertight"] and stats["bounds"]["size"][2] == 1.5
    assert 95 <= stats["meanSilhouetteIoU"] <= 100
    assert 40 < stats["textureCoveragePct"] < 60
    local = Path(result["path"])
    copied = _call(server, "reconstruct", params={"source_glb_path": str(local)})
    assert copied["ok"], copied
    audit = copied["data"]["audit"]
    assert audit["exact"] and audit["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    assert copied["data"]["asset"]["id"] == result["asset"]["id"]


def test_held_out_camera_does_not_modify_geometry(tmp_path):
    st = Store(tmp_path / "catalog")
    views = _images(tmp_path)
    sheet = Image.new("RGBA", (384, 384))
    for k, pos in {"front": (0, 192), "right": (192, 192), "top": (192, 0)}.items():
        with Image.open(views[k]) as im:
            sheet.paste(im.transpose(Image.Transpose.ROTATE_270) if k == "top" else im, pos)
    path = tmp_path / "sheet.png"
    ImageDraw.Draw(sheet).ellipse((20, 15, 170, 173), fill="red")
    sheet.save(path)
    a = reconstruct(st, ref_4view_path=path, resolution=40, material_plan=MAT)
    ImageDraw.Draw(sheet).rectangle((0, 0, 191, 191), fill=(0, 0, 0, 0))
    ImageDraw.Draw(sheet).rectangle((78, 15, 114, 173), fill="green")
    sheet.save(path)
    b = reconstruct(st, ref_4view_path=path, resolution=40, material_plan=MAT)
    assert a["asset"]["sha256"] == b["asset"]["sha256"]
    assert a["audit"]["heldOut"]["silhouetteIoU"] > b["audit"]["heldOut"]["silhouetteIoU"]
    assert "iso" not in b["audit"]["constructionViews"]


def test_reject_ambiguous_or_nonlocal_input(tmp_path):
    st = Store(tmp_path / "catalog")
    paths = _images(tmp_path)
    for args in ({"views": {"front": paths["front"], "back": paths["right"]}},
                 {"views": paths, "source_glb_path": "a.glb"}, {"views": paths, "resolution": 1},
                 {"views": paths, "target_length": -1}, {"ref_4view_path": "//server/art.png"}):
        with pytest.raises(Problem):
            reconstruct(st, **args)
    assert not st.list_assets()


@pytest.fixture
def no_image_model(monkeypatch):
    """A developer's configured image channel must never draw during these tests."""
    from core_daemon import turnaround_draw

    def unavailable(*args, **kwargs):
        raise Problem(422, "No image model could draw the turnaround.")

    monkeypatch.setattr(turnaround_draw, "draw", unavailable)


def test_offline_concept_mcp_requires_review_before_asset_import(tmp_path, no_image_model):
    st = Store(tmp_path / "catalog")
    server = create_compact_mcp(st)
    views = _images(tmp_path)
    result = _call(server, "concept_views", params={"ref_image_path": views["front"], "material_plan": MAT})
    assert result["ok"], result
    jid = result["data"]["id"]
    until = time.monotonic()+15
    while True:
        job = _call(server, "concept_status", job_id=jid)["data"]
        if job["stage"] != "preparing" or time.monotonic() > until:
            break
        time.sleep(.1)
    assert job["stage"] == "review" and job["conceptMethod"] == "silhouette", job
    assert job["parts"] and not st.list_assets()
    approved = _call(server, "concept_approve", job_id=jid, params={"replacements": {"right": views["right"]}})
    assert approved["ok"], approved
    delivered = approved["data"]
    assert delivered["stage"] == "completed" and Path(delivered["path"]).is_file(), delivered
    assert "right" not in delivered["audit"]["inferredViews"] and delivered["audit"]["heldOut"] is None
    assert not _call(server, "concept_approve", job_id=jid)["ok"]


def test_reference_status_reader_cannot_interrupt_atomic_publication(tmp_path, monkeypatch):
    from core_daemon import production, reference_jobs

    st = Store(tmp_path / "catalog")
    job = {"id": "r3d_0123456789ab", "stage": "preparing"}
    reference_jobs._write(st, job)
    folder = reference_jobs._job_dir(st, job["id"])
    replace = production.os.replace
    attempts = []

    def busy(source, target):
        attempts.append(target)
        if len(attempts) < 3:
            assert reference_jobs._read(folder)["stage"] == "preparing"
            raise PermissionError("status reader has the old file open")
        return replace(source, target)

    monkeypatch.setattr(production.os, "replace", busy)
    reference_jobs._write(st, {**job, "stage": "review"})
    assert len(attempts) == 3
    assert reference_jobs._read(folder)["stage"] == "review"
    assert not list(folder.glob("*.tmp"))


def _asymmetric_sheet(path):
    """A box with a low, narrow nose at its front, drawn as the turnaround prompt asks: front, right side
    with the object's front at the left, back, and top with the front at the bottom. One unit is 300 px."""
    cell, unit = 512, 300
    image = Image.new("RGB", (cell * 2, cell * 2), "white")
    draw = ImageDraw.Draw(image)

    def rect(column, row, x0, x1, y0, y1):
        """Units from the cell centre, y pointing down. The ground line is y = 0.3."""
        cx, cy = (column + 0.5) * cell, (row + 0.5) * cell
        draw.rectangle((cx + x0 * unit, cy + y0 * unit, cx + x1 * unit - 1, cy + y1 * unit - 1), fill=(70, 110, 160))

    for column, row in ((0, 0), (0, 1)):  # front and back: the nose hides inside the body outline
        rect(column, row, -0.3, 0.3, -0.3, 0.3)
    rect(1, 0, -0.375, -0.125, 0.1, 0.3)  # side: the nose at the left, on the ground line
    rect(1, 0, -0.125, 0.375, -0.3, 0.3)
    rect(1, 1, -0.3, 0.3, -0.375, 0.125)  # top: the body, then the narrow nose towards the bottom
    rect(1, 1, -0.1, 0.1, 0.125, 0.375)
    image.save(path)
    return path


def _concept(path):
    image = Image.new("RGBA", (240, 240))
    ImageDraw.Draw(image).rounded_rectangle((43, 35, 198, 212), 16, fill=(32, 93, 170, 255))
    image.save(path)
    return path


def _drawing(sheet):
    """A stand-in for turnaround_draw.draw that writes the given sheet and records its calls."""
    calls = []

    def draw(store, concept, text, out, provider="auto"):
        calls.append((store, Path(concept), text))
        sheet(out)
        return {"provider": "channel", "seconds": 0, "tried": [], "warning": "came out smaller"}

    return draw, calls


def test_concept_views_come_from_a_drawn_turnaround(tmp_path, monkeypatch):
    from core_daemon import concept_views, turnaround_draw

    draw, calls = _drawing(_asymmetric_sheet)
    monkeypatch.setattr(turnaround_draw, "draw", draw)
    store = Store(tmp_path / "catalog")
    out = tmp_path / "job"
    result = concept_views.prepare_concept(store, _concept(tmp_path / "concept.png"), out, target_length=1.0)
    assert result["method"] == "turnaround" and result["draftGlbPath"] is None
    assert len(calls) == 1 and calls[0][0] is store and "turnaround" in calls[0][2]
    assert set(result["views"]) == {"front", "right", "top"} and isinstance(result["parts"], list)
    assert all(Path(p).parent == out.resolve() and Path(p).is_file() for p in result["views"].values())
    assert Path(result["sheetPath"]).is_file()
    assert any("图像模型" in w and "推断" in w for w in result["warnings"]), result["warnings"]
    assert "came out smaller" in result["warnings"]
    assert not any("不一致" in w for w in result["warnings"]), result["warnings"]

    def alpha(key):
        with Image.open(result["views"][key]) as im:
            return np.asarray(im.convert("RGBA"))[:, :, 3] > 0

    # The registered drawings already have the orientation the reconstruction reads: in the right view the
    # object's front is at the left, in the top view at the bottom. A nose is short, so check both ends.
    side, top = alpha("right"), alpha("top")
    assert side[:, 0].sum() < side[:, -1].sum() * 0.5
    assert top[-1].sum() < top[0].sum() * 0.5
    # The nose is on the ground, so it spans the bottom of the side view only.
    assert side[:, 0].nonzero()[0].min() > side.shape[0] * 0.5


def test_concept_views_estimate_the_silhouette_without_an_image_model(tmp_path, no_image_model):
    from core_daemon import concept_views

    result = concept_views.prepare_concept(Store(tmp_path / "catalog"), _concept(tmp_path / "concept.png"),
                                           tmp_path / "job")
    assert result["method"] == "silhouette" and result["draftGlbPath"] is None
    assert set(result["views"]) == {"front", "right", "top"} and result["parts"]
    assert any("没有画出四视图" in w and "轮廓" in w for w in result["warnings"]), result["warnings"]
    # Nothing is configured: the message says what to set up and names no local model or generator.
    warning = next(w for w in result["warnings"] if "没有画出四视图" in w)
    assert "「AI 渠道」" in warning and "Agent" in warning
    for word in ("Qwen", "ComfyUI", "本机", "本地"):
        assert word not in warning


def test_concept_views_tell_a_failing_channel_from_a_missing_one(tmp_path, no_image_model, monkeypatch):
    from core_daemon import concept_views, turnaround_draw

    monkeypatch.setattr(turnaround_draw, "available", lambda store: ["channel"])
    result = concept_views.prepare_concept(Store(tmp_path / "catalog"), _concept(tmp_path / "concept.png"),
                                           tmp_path / "job")
    warning = next(w for w in result["warnings"] if "没有画出四视图" in w)
    assert "没有画出可用的四视图" in warning and "「AI 渠道」" in warning
    assert "没有可用的图像模型" not in warning


def test_concept_views_fall_back_when_the_drawn_sheet_cannot_be_split(tmp_path, monkeypatch):
    from core_daemon import concept_views, turnaround_draw
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_turnaround import _sheet

    draw, calls = _drawing(lambda out: _sheet(out, gap=False))
    monkeypatch.setattr(turnaround_draw, "draw", draw)
    result = concept_views.prepare_concept(Store(tmp_path / "catalog"), _concept(tmp_path / "concept.png"),
                                           tmp_path / "job")
    assert len(calls) == 1 and result["method"] == "silhouette"
    assert any("无法切分" in w for w in result["warnings"]), result["warnings"]
