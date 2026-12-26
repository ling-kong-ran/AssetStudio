"""Pictures in a review request become paths the run's file route can serve (core_daemon/workflow/files.py)."""

from __future__ import annotations

from pathlib import Path

from core_daemon.workflow.files import brief, found_files, part_pictures, portable_ref, portable_request


def _png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return str(path)


def test_a_local_file_gets_a_path_inside_the_run_folder_and_other_references_stay(tmp_path: Path) -> None:
    folder = tmp_path / "workflow_runs" / "r1"
    assert portable_ref(_png(folder / "draw" / "wall" / "1" / "crop.png"), folder) == "draw/wall/1/crop.png"
    sheet = _png(tmp_path / "exports" / "cs_1" / "parts" / "wall" / "sheet.png")
    copied = portable_ref(sheet, folder)
    assert copied.startswith("refs/") and copied.endswith("_sheet.png")
    assert (folder / copied).read_bytes() == b"png"
    assert portable_ref(sheet, folder) == copied and len(list((folder / "refs").iterdir())) == 1
    for kept in ("/production/sfx/file/a1", "data:image/png;base64,AA", "https://example.com/x.png", "draw/a.png", None):
        assert portable_ref(kept, folder) == kept
    assert portable_ref(str(tmp_path / "gone.png"), folder) == ""


def test_a_request_gets_an_image_url_for_every_item_and_the_reference(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    frame, concept = _png(folder / "frames" / "f00.png"), _png(tmp_path / "inputs" / "concept.png")
    request = {
        "kind": "gallery_review",
        "items": [{"id": "f00", "imagePath": frame, "referencePath": concept}, {"id": "s", "imageUrl": "/production/x"}, {"id": "none"}],
        "data": {"referenceUrl": concept, "componentId": "wall"},
    }
    out = portable_request(request, folder)
    assert [i.get("imageUrl") for i in out["items"]] == ["frames/f00.png", "/production/x", None]
    assert out["data"]["referenceUrl"].startswith("refs/") and out["data"]["componentId"] == "wall"
    assert [i.get("referenceUrl") for i in out["items"]] == [out["data"]["referenceUrl"], None, None]
    assert request["items"][0].get("imageUrl") is None  # the stored request is not changed in place


def test_a_part_shows_its_finished_sheet_and_until_then_its_crop_of_the_concept(tmp_path: Path) -> None:
    folder = tmp_path / "workflow_runs" / "r1"
    concept = _png(folder / "intake" / "concept.png")
    sheet = _png(tmp_path / "exports" / "cs_1" / "parts" / "wall" / "sheet.png")
    crop = _png(folder / "draw" / "wall" / "1" / "crop.png")
    drawing = {"component": {"id": "wall", "cropBox": [0.1, 0.2, 0.5, 0.6]}, "conceptPath": concept}

    assert part_pictures(drawing, {}, folder) == {
        "preview": None, "hint": {"src": "intake/concept.png", "box": [0.1, 0.2, 0.5, 0.6]},
    }
    done = part_pictures(drawing, {"output": {"sheet": {"path": sheet, "cropPath": crop}}}, folder)
    assert done["preview"].startswith("refs/") and done["preview"].endswith("_sheet.png")
    building = {"component": {"id": "wall", "cropPath": crop, "cropBox": [0.1, 0.2, 0.5, 0.6]}, "conceptPath": concept}
    assert part_pictures(building, {}, folder)["hint"] == {"src": "draw/wall/1/crop.png", "box": None}
    assert part_pictures({}, {}, folder) == {"preview": None, "hint": None}
    renders = {"lit": _png(folder / "maps" / "lit.png"), "iso_color": crop}
    assert part_pictures(building, {"output": {"renders": renders}}, folder)["preview"] == "maps/lit.png"


def test_files_in_a_step_output_are_found_with_where_they_sit(tmp_path: Path) -> None:
    folder = tmp_path / "workflow_runs" / "r1"
    sheet = _png(folder / "draw" / "wall" / "1" / "sheet.png")
    model = folder / "build" / "wall" / "part.glb"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"glb")
    value = {"sheet": {"path": sheet, "cropPath": str(folder / "gone.png"), "notes": "a.png is mentioned"},
             "model": {"glb": "build/wall/part.glb"}, "copies": [sheet]}
    assert found_files(value, folder) == [
        {"src": "draw/wall/1/sheet.png", "name": "sheet.png", "kind": "picture", "key": "sheet.path"},
        {"src": "build/wall/part.glb", "name": "part.glb", "kind": "model", "key": "model.glb"},
    ]


def test_a_step_says_what_a_file_is_and_an_ending_only_counts_where_it_does_not(tmp_path: Path) -> None:
    folder = tmp_path / "workflow_runs" / "r1"
    folder.mkdir(parents=True)
    for name in ("a.png", "loop.webp", "steps", "cloth.png", "take.wav", "walk.mp4", "frames.csv", "notes.txt"):
        (folder / name).write_bytes(b"x")
    outside = tmp_path / "far.wav"
    outside.write_bytes(b"x")
    value = {
        "keys": [{"type": "picture", "path": "a.png"}, {"type": "picture", "path": "gone.png"}],
        "clip": {"type": "video", "path": "loop.webp"}, "timing": {"type": "table", "path": str(folder / "steps")},
        "weights": {"type": "file", "path": "cloth.png"}, "layer": {"type": "cloth", "path": "notes.txt"},
        "plain": ["take.wav", "walk.mp4", "frames.csv", "notes.txt", str(outside)],
    }
    assert [(row["kind"], row["src"], row["name"], row["key"]) for row in found_files(value, folder)] == [
        ("picture", "a.png", "a.png", "keys"), ("video", "loop.webp", "loop.webp", "clip"), ("table", "steps", "steps", "timing"),
        ("file", "cloth.png", "cloth.png", "weights"), ("sound", "take.wav", "take.wav", "plain"),
        ("video", "walk.mp4", "walk.mp4", "plain"), ("table", "frames.csv", "frames.csv", "plain"),
        ("sound", None, "far.wav", "plain"),
    ]


def test_a_step_output_is_trimmed_for_reading(tmp_path: Path) -> None:
    out = brief({"text": "x" * 1000, "items": list(range(50)), "deep": {"a": {"b": {"c": {"d": {"e": 1}}}}}})
    assert len(out["text"]) < 400 and out["text"].endswith("…")
    assert out["items"][:3] == [0, 1, 2] and out["items"][-1] == "… +30" and len(out["items"]) == 21
    assert out["deep"]["a"]["b"]["c"] == "…"
