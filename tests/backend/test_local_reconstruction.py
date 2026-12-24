import asyncio
import copy
import hashlib
import json
from pathlib import Path
import socket
import time

import numpy as np
from image_channel import channel
from PIL import Image, ImageDraw
import pytest

from core_daemon.concept_views import prepare_concept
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


def _box_sheet(path):
    """The turnaround of the box in `_images` with rounded corners, one unit is 2 px."""
    sheet = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(sheet)
    for (column, row), (w, h) in {(0, 0): (206, 286), (1, 0): (166, 286), (0, 1): (206, 286), (1, 1): (206, 166)}.items():
        x, y = column * 512 + (512 - w) // 2, row * 512 + (512 - h) // 2
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), 24, fill="#477ab1")
    sheet.save(path)
    return path


def test_offline_concept_mcp_requires_review_before_asset_import(tmp_path, monkeypatch):
    st = Store(tmp_path / "catalog")
    server = create_compact_mcp(st)
    views = _images(tmp_path)
    asked = channel(monkeypatch, [_box_sheet(tmp_path / "drawn.png")])
    result = _call(server, "concept_views", params={"ref_image_path": views["front"], "material_plan": MAT})
    assert result["ok"], result
    jid = result["data"]["id"]
    job = _settled(server, jid)
    assert job["stage"] == "review" and len(asked) == 1, job
    assert job["parts"] and not st.list_assets()
    approved = _call(server, "concept_approve", job_id=jid, params={"replacements": {"right": views["right"]}})
    assert approved["ok"], approved
    delivered = approved["data"]
    assert delivered["stage"] == "completed" and Path(delivered["path"]).is_file(), delivered
    assert "right" not in delivered["audit"]["inferredViews"] and delivered["audit"]["heldOut"] is None
    assert not _call(server, "concept_approve", job_id=jid)["ok"]


def _settled(server, jid):
    until = time.monotonic()+15
    while True:
        job = _call(server, "concept_status", job_id=jid)["data"]
        if job["stage"] != "preparing" or time.monotonic() > until:
            return job
        time.sleep(.1)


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


def test_concept_views_come_from_a_drawn_turnaround(tmp_path, monkeypatch):
    from core_daemon import concept_views

    asked, kept = channel(monkeypatch, [_asymmetric_sheet(tmp_path / "drawn.png")], warning="came out smaller"), []
    out, job = tmp_path / "job", {"id": "r3d_0123456789ab"}
    result = concept_views.prepare_concept(Store(tmp_path / "catalog"), _concept(tmp_path / "concept.png"), out, job,
                                           lambda: kept.append(copy.deepcopy(job)), target_length=1.0)
    assert len(asked) == 1 and "turnaround" in asked[0][1]
    assert kept[-1]["drawnBy"] == "My images"
    assert set(result["views"]) == {"front", "right", "top"} and isinstance(result["parts"], list)
    assert all(Path(p).parent == out.resolve() and Path(p).is_file() for p in result["views"].values())
    assert Path(result["sheetPath"]).is_file()
    assert any("图像模型" in w and "推断" in w for w in result["warnings"]), result["warnings"]
    assert not any("不一致" in w for w in result["warnings"]), result["warnings"]
    assert "came out smaller" in result["warnings"]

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


def test_concept_views_are_refused_without_an_image_channel(tmp_path):
    store = Store(tmp_path / "catalog")
    refused = _call(create_compact_mcp(store), "concept_views",
                    params={"ref_image_path": str(_concept(tmp_path / "concept.png")), "material_plan": MAT})
    assert not refused["ok"] and refused["error"]["details"]["code"] == "IMAGE_GEN_NOT_CONFIGURED"
    message = refused["error"]["message"]
    assert "「AI 渠道」" in message
    # Nobody hands drawings over to this job, and nothing else takes their place.
    for word in ("轮廓", "本机", "本地", "四视图", "交给 Agent"):
        assert word not in message
    # Before a job exists, so there is none to repair either.
    assert not list((store.root / "reference3d_jobs").glob("r3d_*"))
    # The channel may also be removed while a job waits for its turn.
    with pytest.raises(Problem) as later:
        prepare_concept(store, tmp_path / "concept.png", tmp_path / "job", {"id": "r3d_000000000000"}, lambda: None)
    assert str(later.value) == message and later.value.code == "IMAGE_GEN_NOT_CONFIGURED"


@pytest.mark.parametrize("failure", [Problem(402, "no credit left"), TimeoutError("no credit left")])
def test_concept_views_that_fail_keep_the_reason_and_run_again(tmp_path, monkeypatch, failure):
    store = Store(tmp_path / "catalog")
    server = create_compact_mcp(store)
    asked = channel(monkeypatch, [failure, failure, _asymmetric_sheet(tmp_path / "drawn.png")])
    jid = _call(server, "concept_views", params={"ref_image_path": str(_concept(tmp_path / "concept.png")),
                                                "material_plan": MAT})["data"]["id"]
    for number in (1, 2):
        failed = _settled(server, jid)
        assert failed["stage"] == "failed" and failed["error"] == "四视图没有画出来：no credit left" and "viewPaths" not in failed
        hint = _call(server, "concept_status", job_id=jid)["nextHint"]
        assert "it goes on with this job" in hint and "ask the user" not in hint and len(asked) == number
        assert _call(server, "concept_views", job_id=jid)["ok"]
    job = _settled(server, jid)
    assert job["stage"] == "review" and job["id"] == jid and len(asked) == 3 and not job["error"]
    # Only a failed job runs again.
    assert not _call(server, "concept_views", job_id=jid)["ok"] and len(asked) == 3


def test_a_drawn_sheet_is_used_again_after_a_later_step_failed(tmp_path, monkeypatch):
    from core_daemon import concept_views

    from core_daemon.ai import channels

    server = create_compact_mcp(Store(tmp_path / "catalog"))
    asked = channel(monkeypatch, [_asymmetric_sheet(tmp_path / "drawn.png")], warning="came out smaller")
    measure = concept_views.measure_parts
    monkeypatch.setattr(concept_views, "measure_parts", lambda *a, **k: (_ for _ in ()).throw(MemoryError("no memory")))
    jid = _call(server, "concept_views", params={"ref_image_path": str(_concept(tmp_path / "concept.png")),
                                                "material_plan": MAT})["data"]["id"]
    assert _settled(server, jid)["stage"] == "failed"
    monkeypatch.setattr(concept_views, "measure_parts", measure)
    # Nothing is left to draw, so the channel may be gone. Who drew the sheet, and how, stays with the job.
    monkeypatch.setattr(channels, "get_active_image_config", lambda store, *a: None)
    assert _call(server, "concept_views", job_id=jid)["ok"]
    job = _settled(server, jid)
    assert job["stage"] == "review" and len(asked) == 1
    assert any("My images" in w for w in job["conceptWarnings"]) and "came out smaller" in job["conceptWarnings"]


def test_views_name_the_channel_that_drew_them_and_not_the_one_of_the_failed_try(tmp_path, monkeypatch):
    from core_daemon import media
    from core_daemon.ai import channels

    server = create_compact_mcp(Store(tmp_path / "catalog"))
    names, sheet = iter(["First", "Second"]), Path(_asymmetric_sheet(tmp_path / "drawn.png")).read_bytes()
    chosen = {"name": "First"}
    monkeypatch.setattr(channels, "get_active_image_config", lambda store, *a: {
        "id": "mine", "name": chosen["name"], "protocol": "openai", "model": "m", "baseUrl": "", "apiKey": "k"})

    def draws(store, prompt, refs=(), *, task=None):
        name = next(names)
        if name == "First":
            raise TimeoutError("read timed out")
        chosen["name"] = "Third"  # the person changes it while the picture is drawn
        return {"source": "byok", "imageBytes": sheet, "channelName": name, "model": "m"}

    monkeypatch.setattr(media, "configured_image", draws)
    jid = _call(server, "concept_views", params={"ref_image_path": str(_concept(tmp_path / "concept.png")),
                                                "material_plan": MAT})["data"]["id"]
    assert _settled(server, jid)["stage"] == "failed"
    chosen["name"] = "Second"
    assert _call(server, "concept_views", job_id=jid)["ok"]
    job = _settled(server, jid)
    told = " ".join(job["conceptWarnings"])
    assert job["stage"] == "review" and "Second" in told and "First" not in told and "Third" not in told


def test_views_cut_off_after_the_drawing_are_drawn_again_rather_than_left_without_a_name(tmp_path, monkeypatch):
    from core_daemon import concept_views

    sheet = _asymmetric_sheet(tmp_path / "drawn.png")
    asked = channel(monkeypatch, [sheet, sheet])
    store, out, job = Store(tmp_path / "catalog"), tmp_path / "job", {"id": "r3d_0123456789ab"}

    def cut_off():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        concept_views.prepare_concept(store, _concept(tmp_path / "concept.png"), out, job, cut_off)
    job = {"id": job["id"]}  # as it was written down
    result = concept_views.prepare_concept(store, tmp_path / "concept.png", out, job, lambda: None)
    assert len(asked) == 2 and any("My images" in warning for warning in result["warnings"])


def test_a_sheet_that_cannot_be_split_fails_the_job_and_is_drawn_again(tmp_path, monkeypatch):
    from test_turnaround import _sheet

    server = create_compact_mcp(Store(tmp_path / "catalog"))
    joined = tmp_path / "joined.png"
    _sheet(joined, gap=False)
    asked = channel(monkeypatch, [joined, _asymmetric_sheet(tmp_path / "drawn.png")])
    jid = _call(server, "concept_views", params={"ref_image_path": str(_concept(tmp_path / "concept.png")),
                                                "material_plan": MAT})["data"]["id"]
    failed = _settled(server, jid)
    assert failed["stage"] == "failed" and "无法切分" in failed["error"]
    assert _call(server, "concept_views", job_id=jid)["ok"]
    assert _settled(server, jid)["stage"] == "review" and len(asked) == 2
