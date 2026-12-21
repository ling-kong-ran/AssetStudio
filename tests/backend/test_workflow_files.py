"""Pictures in a review request become paths the run's file route can serve (core_daemon/workflow/files.py)."""

from __future__ import annotations

from pathlib import Path

from core_daemon.workflow.files import portable_ref, portable_request


def test_a_file_inside_the_run_folder_becomes_a_relative_path(tmp_path: Path) -> None:
    folder = tmp_path / "workflow_runs" / "r1"
    picture = folder / "draw" / "wall" / "1" / "crop.png"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"png")
    assert portable_ref(str(picture), folder) == "draw/wall/1/crop.png"


def test_a_file_outside_the_run_folder_is_copied_in_once(tmp_path: Path) -> None:
    folder = tmp_path / "workflow_runs" / "r1"
    folder.mkdir(parents=True)
    sheet = tmp_path / "exports" / "component_views" / "cs_1" / "parts" / "wall" / "sheet.png"
    sheet.parent.mkdir(parents=True)
    sheet.write_bytes(b"sheet")
    first = portable_ref(str(sheet), folder)
    assert first.startswith("refs/") and first.endswith("_sheet.png")
    assert (folder / first).read_bytes() == b"sheet"
    assert portable_ref(str(sheet), folder) == first
    assert len(list((folder / "refs").iterdir())) == 1


def test_routes_urls_relative_paths_and_missing_files(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    for kept in ("/production/sfx/file/a1", "data:image/png;base64,AA", "https://example.com/x.png", "draw/a.png"):
        assert portable_ref(kept, folder) == kept
    assert portable_ref(str(tmp_path / "gone.png"), folder) == ""
    assert portable_ref(None, folder) is None


def test_a_request_gets_an_image_url_for_every_item_and_the_reference(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    (folder / "frames").mkdir(parents=True)
    frame = folder / "frames" / "f00.png"
    frame.write_bytes(b"f")
    concept = tmp_path / "inputs" / "concept.png"
    concept.parent.mkdir()
    concept.write_bytes(b"c")
    request = {
        "kind": "gallery_review",
        "items": [{"id": "f00", "imagePath": str(frame)}, {"id": "s", "imageUrl": "/production/x"}, {"id": "none"}],
        "data": {"referenceUrl": str(concept), "componentId": "wall"},
    }
    out = portable_request(request, folder)
    assert [i.get("imageUrl") for i in out["items"]] == ["frames/f00.png", "/production/x", None]
    assert out["data"]["referenceUrl"].startswith("refs/") and out["data"]["componentId"] == "wall"
    assert request["items"][0].get("imageUrl") is None  # the stored request is not changed in place


def _png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return str(path)


def test_a_part_shows_its_finished_sheet_and_until_then_its_crop_of_the_concept(tmp_path: Path) -> None:
    from core_daemon.workflow.files import part_pictures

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
    failed = part_pictures(building, {"output": {"renders": renders, "failed": True}}, folder)
    assert failed["outputFailed"] and failed["preview"] is None


def test_files_in_a_step_output_are_found_with_where_they_sit(tmp_path: Path) -> None:
    from core_daemon.workflow.files import found_files

    folder = tmp_path / "workflow_runs" / "r1"
    sheet = _png(folder / "draw" / "wall" / "1" / "sheet.png")
    model = folder / "build" / "wall" / "part.glb"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"glb")
    value = {"sheet": {"path": sheet, "cropPath": str(folder / "gone.png"), "notes": "a.png is mentioned"},
             "model": {"glb": "build/wall/part.glb"}, "copies": [sheet]}
    assert found_files(value, folder) == [
        {"src": "draw/wall/1/sheet.png", "name": "sheet.png", "kind": "image", "key": "sheet.path"},
        {"src": "build/wall/part.glb", "name": "part.glb", "kind": "model", "key": "model.glb"},
    ]


def test_a_step_output_is_trimmed_for_reading(tmp_path: Path) -> None:
    from core_daemon.workflow.files import brief

    out = brief({"text": "x" * 1000, "items": list(range(50)), "deep": {"a": {"b": {"c": {"d": {"e": 1}}}}}})
    assert len(out["text"]) < 400 and out["text"].endswith("…")
    assert out["items"][:3] == [0, 1, 2] and out["items"][-1] == "… +30" and len(out["items"]) == 21
    assert out["deep"]["a"]["b"]["c"] == "…"
