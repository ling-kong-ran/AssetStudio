"""Local evidence influences edit priority, never pass/fail or the published score."""

from types import SimpleNamespace

import numpy as np
from PIL import Image

from core_daemon.workflow.model3d import assembly_review, visible_review


def test_review_rechecks_the_same_registered_view_reference_and_mesh(tmp_path, monkeypatch):
    from core_daemon import fidelity

    model = tmp_path / "model.glb"
    lit = tmp_path / "concept_lit.png"
    concept = tmp_path / "input.png"
    state = {"assembly": {"glbPath": str(model)}, "conceptPath": str(concept),
             "renders": {"conceptCamera": str(tmp_path / "conceptCamera.png")}}
    monkeypatch.setattr(fidelity, "score_concept_view", lambda *a: {"score": 78})
    assert not assembly_review.measured(state)
    model.write_bytes(b"original")
    for path in (lit, concept):
        Image.new("RGBA", (48, 48), "white").save(path)
    evidence = assembly_review.measured(state)
    assert assembly_review.still_current(state, evidence)
    for path in (model, lit, concept):
        saved = path.read_bytes()
        path.write_bytes(b"modified")
        assert not assembly_review.still_current(state, evidence)
        path.write_bytes(saved)
    lit.unlink()
    assert not assembly_review.still_current(state, evidence)


def _scene():
    # Two visible copies share one prototype. The large backing is hidden.
    ids = np.full((80, 120), -1, dtype=np.int32)
    ids[10:70, 10:40] = 0
    ids[10:70, 50:80] = 1
    ids[25:50, 90:105] = 2
    frame = np.zeros((*ids.shape, 4), np.uint8)
    frame[ids >= 0] = [112, 144, 121, 255]
    frame[ids == 2] = [170, 78, 85, 255]
    ref = SimpleNamespace(mask=ids >= 0, rgb=frame[..., :3].copy(), size=(120, 80))
    ref.mask[10:70, 10:16] = False
    ref.mask[10:70, 80:84] = True
    ref.rgb[ids < 2] = [163, 110, 100]
    geo = SimpleNamespace(
        owners=["L", "R", "cap", "plate"], nodes=np.arange(4), slots=np.zeros(4, np.int32),
        materials=[{"extras": {"studioTile": {"parameters": ["177664", .3, .1]}}}],
    )
    return geo, ids, ref, frame, {"L": "bar", "R": "bar", "cap": "button", "plate": "back"}, {
        "green": ["177664", .3, .1]
    }


def test_measured_area_follows_first_hit_not_box_size():
    result = visible_review.observe(*_scene())
    members = result["members"]
    assert result["registration"] == 1
    assert members["bar"]["visiblePx"] == 3600
    assert members["bar"]["outsidePx"] == 360
    assert members["bar"]["adjacentGapPx"] == 240
    assert members["back"]["visiblePx"] == 0
    assert members["bar"]["lit"]["rgb"] == [112, 144, 121]
    assert members["bar"]["reference"]["rgb"] == [163, 110, 100]
    assert members["bar"]["finish"] == "green"
    assert not visible_review.note(members["back"])
    assert "outside" in visible_review.note(members["bar"])
    evidence = {"score": 81.23, "local": result}
    summary = visible_review.observations(evidence)
    assert "bar: Visible copies" in summary and "back:" not in summary
    assert "81.23" not in summary and "score" not in summary
    finish = visible_review.finish_note(members["bar"])
    assert "112, 144, 121" in finish and "163, 110, 100" in finish and "outside" not in finish
    assert finish in summary and not visible_review.finish_note(members["back"])
    assert not visible_review.observations({"local": {"unavailable": True}})
    assert visible_review.focus(members["bar"]) > visible_review.focus(members["button"])
    state = {"components": {k: {"placements": [{"sizeYUp": [x] * 3}]}
                            for k, x in zip(members, (1, 4, 12), strict=True)}}
    rows = {k: [{"priority": "major"}] for k in members}
    verdict = {"evidence": {"local": result}}
    assert list(assembly_review.revision_scope(state, {}, rows)) == ["back"]
    assert list(assembly_review.revision_scope(state, verdict, rows)) == ["bar"]
    rows["back"][0]["kind"] = "opening"
    assert list(assembly_review.revision_scope(state, verdict, rows)) == ["back"]
    assert len(rows) == 3


def test_misaligned_view_has_no_colour_or_area_advice():
    geo, ids, ref, frame, owners, palette = _scene()
    assert not visible_review.observe(geo, ids, ref, np.roll(frame, 11, 0), owners, palette)
    assert not visible_review.observe(geo, ids, ref, frame, {}, palette)
    ref.mask[:] = False
    assert not visible_review.observe(geo, ids, ref, frame, owners, palette)


def test_ambiguous_camera_skips_projection_without_accessing_the_mesh():
    assert visible_review.measure({
        "assembly": {"procedural": True, "owners": {"a": "x"}, "triangles": 2000},
        "camera": {"ambiguous": True},
    }, "not-on-disk.png") == {}


def test_camera_frame_restores_landscape_and_portrait_sensor(tmp_path):
    path = tmp_path / "sensor.png"
    y, x = np.indices((212, 212))
    square = np.stack([x, y, x * 0, x * 0 + 255], axis=-1).astype(np.uint8)
    Image.fromarray(square).save(path)
    for w, h in ((200, 110), (110, 200)):
        projected = visible_review._frame(path, (w, h))
        np.testing.assert_array_equal(projected, square[106 - h//2:106 + h//2, 106 - w//2:106 + w//2])
    Image.fromarray(square[..., :3]).save(path)
    assert visible_review._frame(path, (200, 110)) is None


def test_exported_finishes_with_render_flags_map_back_to_their_palette_names(tmp_path):
    from core_daemon import solid_model, solid_surfaces
    from core_daemon.motion_edit import _load_glb

    palette = solid_surfaces.validate_palette({
        "leaf": ["2f7333", 0.7, 0.0, {}, 0, 0.9, 1, {"alphaMode": "MASK", "alphaCutoff": 0.4, "doubleSided": True}],
        "bark": ["4a3424", 0.8, 0.0],
    })
    glb = tmp_path / "plant.glb"
    glb.write_bytes(solid_surfaces.export_glb(solid_model.construct(
        [["box", "leaf", 0, 0, 0, 100, 50, 100], ["box", "bark", 0, 50, 0, 100, 50, 100]], [0.5, 0.5, 0.5]), palette))
    geo = SimpleNamespace(materials=_load_glb(glb).gltf["materials"])
    assert sorted(visible_review._finishes(geo, palette).values()) == ["bark", "leaf"]
