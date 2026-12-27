"""Regression fixtures for mask provenance, placement edits, delivery evidence and version restore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from _workflow_model3d_helpers import FakeStore, run_context
from core_daemon import solid_surfaces
from core_daemon.store import Problem, file_digest
from core_daemon.workflow.checkpointer import WorkflowSerializer
from core_daemon.workflow.model3d import assemble, blockout, inspection, outline_review, plan


def _plan():
    return {
        "order": ["a", "b", "c"], "targetLength": 4.0, "inputKind": "concept",
        "components": {name: {"id": name, "placements": [
            {"id": f"u{i}", "centerYUp": [i - 1, 1, 0], "sizeYUp": [1, 1, 1], "rotationYDeg": 0,
             "imageBox": [.1 + .25 * i, .3, .35 + .25 * i, .65]},
        ], "embedIn": []} for i, name in enumerate("abc")},
    }


def test_palette_alpha_holes_and_empty_foreground_survive_intake(tmp_path):
    image = Image.new("P", (128, 128), 0)
    draw = ImageDraw.Draw(image)
    draw.rectangle((15, 15, 113, 113), fill=1)
    draw.rectangle((35, 35, 89, 89), fill=0)
    source = tmp_path / "input.png"
    image.save(source, transparency=0)
    path = plan.save_concept(source, tmp_path)
    with Image.open(path) as im:
        raw, method = outline_review.foreground(im)
        mask, error = blockout.concept_mask(im)
    assert not error and method == "alpha" and np.array_equal(raw, mask)
    assert not raw[64, 64] and raw[17, 17] and not raw[2, 2]
    blank = Image.new("RGBA", image.size, (255, 255, 255, 0))
    ImageDraw.Draw(blank).ellipse((14, 14, 100, 100), fill=(0, 0, 0, 0))
    assert blockout.concept_mask(blank)[0] is None


def test_adjust_mask_does_not_bypass_bearings(tmp_path):
    state = _plan()
    item = state["components"]["b"]
    item["joint"] = {"type": "hinge", "parent": "a", "origin": [-.5, 1, 0], "axis": "Y", "range": [-25, 40]}
    item["placements"][0]["centerYUp"][0] = .25
    path = tmp_path / "input.png"
    im = Image.new("RGBA", (180, 100), (120, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((15, 26, 165, 74), fill=(120, 0, 0, 255))
    im.save(path)
    state["conceptPath"] = str(path)
    with run_context(FakeStore(tmp_path)):
        state.update(blockout.blockout(state))
        first = state["blockout"]
        assert first["placements"][1]["gapsM"] == {"u0": .25}
        assert first["structural"] and "approve" not in [o["action"] for o in blockout.review_blockout(state)["options"]]
        with pytest.raises(Problem):
            blockout.apply_blockout(state, {"action": "approve"})
        fix = blockout.apply_blockout(state, {"action": "review", "formValues": {
            "strokes": [{"include": False, "radius": .09, "points": [[.5, .5]]}]}})
        assert blockout.route_blockout(fix) == "blockout"
        assert Path(fix["conceptPath"]) != path
        state.update(fix)
        rerun = blockout.blockout(state)
        assert rerun["blockout"]["structural"]
        assert rerun["blockout"]["foreground"]["version"] == 1
        assert rerun["blockout"]["foreground"]["sha256"] != first["foreground"]["sha256"]
        assert Image.open(path).getpixel((90, 50))[-1] == 255
        assert Image.open(state["conceptPath"]).getpixel((90, 50))[-1] == 0
        serde = WorkflowSerializer()
        assert serde.loads_typed(serde.dumps_typed(rerun)) == rerun


def test_local_proxy_is_explicit_and_invalidates_dependent_only(tmp_path):
    state = _plan()
    state["components"]["b"]["mountOn"] = ["a"]
    state["order"].reverse()
    state["built"] = {k: {"glbPath": "already-built"} for k in state["order"]}
    with run_context(FakeStore(tmp_path)) as ctx:
        result = outline_review.correct(state, {"formValues": {"placement": {
            "id": "u0", "centerYUp": [-1, 1, .12]}}}, ctx)
        assert result["built"] == result["sheets"] == {"a": None, "b": None}
        assert result["rebuild"] == ["b", "a"]
        assert result["components"]["a"]["placements"][0]["centerYUp"] == [-1, 1, .12]
        assert state["components"]["a"]["placements"][0]["centerYUp"] == [-1, 1, 0]
        for patch in [{"id": "missing"}, {"id": "u0", "sizeYUp": [0, 1, 2]}, {"id": "u0", "jointParent": "u1"}]:
            with pytest.raises(Problem):
                outline_review.correct(state, {"formValues": {"placement": patch}}, ctx)


def test_same_camera_tracks_real_instances_and_openings(tmp_path):
    # An open frame and an opaque rectangle share their outer dimensions.
    frame = [{"id": key, "sizeYUp": size, "centerYUp": pos} for key, size, pos in [
        ("L", [.2, 2, .3], [-.9, 1, 0]), ("R", [.2, 2, .3], [.9, 1, 0]),
        ("T", [1.6, .2, .3], [0, 1.9, 0]), ("B", [1.6, .2, .3], [0, .1, 0]),
    ]]
    opened = blockout.boxes_glb(frame, tmp_path / "one.glb")
    closed = blockout.boxes_glb([{"id": "L", "centerYUp": [0, 1, 0], "sizeYUp": [2, 2, .3]}], tmp_path / "two.glb")
    owners = {"L": "a", "R": "a", "T": "b", "B": "b"}
    state = {"master": {"path": str(opened)}, "low": {"path": str(closed)}, "assembly": {"owners": owners}}
    with run_context(FakeStore(tmp_path)) as ctx:
        report = inspection.delivery(ctx, state, ctx.new_dir(), [closed])
        assert not ctx.doubts
        records = report["stages"]
        assert records["master"]["parts"]["a"]["triangles"] == 24
        assert records["low"]["missing"] == ["B", "R", "T"]
        assert records["low"]["views"]["front"]["master"]["extraPx"] > 1000
        assert records["LOD0"]["views"]["front"]["previous"]["iou"] == 1
        for path in records["low"]["views"]["front"]["images"].values():
            assert (ctx.run_dir / path).is_file()


def test_restore_rechecks_and_rejects_changed_source(tmp_path):
    state = _plan()
    path = blockout.boxes_glb(state["components"]["a"]["placements"], tmp_path / "part.glb")
    built = {"a": {"glbPath": str(path), "sha256": file_digest(path), "review": {"accept": True}}}
    state["assembly"] = {"inspection": {"parts": {"a": {}}, "cameras": {}}}
    verdict = {"score": 7, "issues": [], "missing": []}
    for _ in range(2):
        state["inspectionVersions"] = inspection.version(state, verdict, built)
    state["built"] = {"b": {"glbPath": "untouched"}}
    form = {"version": 1, "componentId": "a"}
    update = assemble.apply_highpoly(state, {"action": "revise", "formValues": {"restore": form}})
    assert assemble.route_highpoly(update) == "join" and list(update["built"]) == ["a"]
    assert not update["built"]["a"]["review"] and not update["interfaces"]
    assert all("sources" not in row for row in inspection.public_versions(state))
    path.write_bytes(b"different")
    with pytest.raises(Problem):
        inspection.restore(state, form)


def test_a_person_sees_the_finishes_the_review_would_change_and_can_take_them():
    state = _plan()
    for part, finish in zip("abc", ("skin", "glass", "trim skin")):
        state["components"][part]["material"] = finish
    state["components"]["a"]["label"] = "Hull"
    palette = solid_surfaces.validate_palette({"skin": ["445566", .55, .2, {}], "glass": ["88ccff", .1, 0, {}, 0, .7], "trim": ["222222", .4, 1], "spare": ["ffffff", .5, 0]})
    state["modulePlan"] = {"titles": {"m": "M"}, "palette": palette}
    assert inspection.proposed_finishes({**state, "verdict": {"issues": []}}) == []
    # As the review keeps it: whole entries. One is what the part has already, one is on no part.
    _, patch = solid_surfaces.apply_palette_patch(palette, {"skin": {"color": "aabbcc", "roughness": .25, "clearcoat": [.6, .1]},
                                                            "glass": {"opacity": .7}, "spare": {"roughness": .1}})
    state["verdict"] = {"accept": False, "missing": [], "palettePatch": patch, "issues": [{"componentId": "b", "from": "shape", "what": "too thin"}]}
    [skin] = inspection.proposed_finishes(state)
    assert skin["id"] == "skin" and skin["parts"] == [{"id": "a", "label": "Hull"}, {"id": "c", "label": "c"}]
    assert skin["changes"] == {"color": ["445566", "aabbcc"], "roughness": [.55, .25], "surface": [{}, {"clearcoat": [.6, .1]}]}
    # What the page sends for it paints those parts again and nothing else, not the part with the wrong shape.
    update = assemble.apply_highpoly(state, {"action": "revise", "formValues": {"palettePatch": {"skin": skin["entry"]}}, "selectedParts": [p["id"] for p in skin["parts"]]})
    assert update["modulePlan"]["palette"] == {**palette, "skin": patch["skin"]}
    assert update["buildFromByPart"] == {"a": "mat", "c": "mat"}


def test_assembly_geometry_uses_the_recorded_box_camera_and_authored_slots(tmp_path):
    from core_daemon.motion_edit import _load_glb, _dump_glb

    state = _plan()
    places = blockout.placements_of(state)
    path = blockout.boxes_glb(places, tmp_path / "actual.glb")
    doc = _load_glb(path)
    doc.gltf["materials"][0]["emissiveFactor"] = [.35, .25, .5]
    path.write_bytes(_dump_glb(doc))
    camera = {"target": [0, 1, 0], "distance": 20, "azimuthDeg": 0, "elevationDeg": 0,
              "image": {"aspect": [128, 128], "scale": .25, "offset": [.5, .5]}}
    state["conceptPath"] = str(tmp_path / "ref.png")
    pic = Image.new("RGBA", (128, 128))
    ImageDraw.Draw(pic).rectangle((14, 47, 114, 81), fill="white")
    pic.save(state["conceptPath"])
    with run_context(FakeStore(tmp_path)) as ctx:
        folder = ctx.new_dir()
        mask, kind = outline_review.foreground(pic)
        state["blockout"] = {"foreground": outline_review.save_mask(state, mask, kind, pic, folder),
                             "projection": camera, "box": {"iou": .625}, "placements": places}
        owners = {p["id"]: p["componentId"] for p in places}
        shot = inspection.preview(ctx, state, {"glbPath": str(path), "owners": owners}, folder, None)
        assert shot["outline"]["box"]["iou"] == .625
        # 128 × 0.25 px/m scaled by 20/19.5 to the front face.
        # Pixel centres span 98 × 32, inside the inclusive 101 × 35 reference.
        assert shot["outline"]["iou"] == round(98 * 32 / (101 * 35), 5)
        assert shot["outline"]["missingPx"] == 101 * 35 - 98 * 32
        assert shot["outline"]["extraPx"] == 0
        assert shot["parts"]["a"]["slots"][0]["emission"] == [.35, .25, .5]
        assert set(shot["outline"]["placements"]) == set(owners)
        image = ctx.run_dir / shot["views"]["front"]["images"]["emission"]
        assert np.max(np.asarray(Image.open(image))[..., :3]) > 0
