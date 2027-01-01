"""Material evidence, GLB identity and explicit retries for four-view review."""
from __future__ import annotations

import base64
import io
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, answered, mock_materials, run_context, sheet_observations
from joint_fixtures import box, write_glb
from core_daemon import finish_layers, headless, solid_model, solid_surfaces, stage_quality, tile_uv
from core_daemon.motion_edit import _append_float32_accessor, _load_glb, _save_glb
from core_daemon.store import Passing, Problem, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import material_recheck, material_views, module_build, part_views, sheets, surface_map


def test_turntable_uses_viewer_colour_and_closes_its_stream_on_cancellation(monkeypatch, tmp_path):
    from core_daemon.inspection_rays import Inspector, Projection
    from core_daemon.quality_render import PAD, SIZE

    def png(rgb):
        f = io.BytesIO()
        Image.new("RGB", (8, 8), rgb).save(f, format="PNG")
        return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()

    events = []

    @contextmanager
    def viewport(*args, **kwargs):
        events.append(args[4])
        try:
            yield lambda task: task(None)
        finally:
            events.append("closed")

    def ask(_page, code, arg):
        if "view.materials" in code:
            return [{"blended": True}]
        events.append(arg)
        return {"color": png((191, 31, 99)), "solid": png("white"), "transmission": None}

    monkeypatch.setattr(headless, "viewport", viewport)
    monkeypatch.setattr(headless, "ask", ask)
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    pose = Projection(Inspector._basis(0, 0), np.array([5, 2, 1]), 1.4)
    stream = material_views.turntable(ctx, tmp_path / "subject.glb", "digest", SimpleNamespace(radius=2), [pose, pose], 8)
    assert next(stream).getpixel((2, 2)) == (191, 31, 99)
    stream.close()
    assert events == [{"mesh": None, "size": 8, "sha256": "digest"},
                      {"center": [5, 2, 1], "eye": [0, 0, 1], "up": [0, 1, 0], "span": 1.4 / (1 - 2 * PAD / SIZE),
                       "depth": 2, "orbit": True}, "closed"]


def test_shared_viewport_waiting_cancellation_and_disposal_do_not_release_another_owners_turn(monkeypatch):
    class Cancelled(Exception):
        pass

    events = []
    turn = threading.BoundedSemaphore()
    page = SimpleNamespace(context=SimpleNamespace(close=lambda: events.append("close")),
                           evaluate=lambda code: events.append("dispose" if "dispose()" in code else "unknown"))
    browser = SimpleNamespace(turn=turn, call=lambda operation, **kwargs: operation(), page=lambda *_: page, software=False, graphics=False)
    monkeypatch.setattr(headless, "script", lambda name: Path(name))
    monkeypatch.setattr(headless, "ask", lambda page, code, arg: events.append("open"))

    def opened(stop):
        return headless.viewport(browser, "model", None, "ModelPage.open", {}, stop, code="MODEL_RENDER", missing="page")

    def cancelled():
        raise Cancelled

    with opened(lambda: None) as run:
        assert run(lambda target: target) is page
        assert not turn.acquire(blocking=False)
        attempts = iter([None, True])

        def waiting():
            if next(attempts):
                cancelled()

        with pytest.raises(Cancelled), opened(waiting):
            pytest.fail("a waiting task acquired the first task's turn")
        assert events == ["open"] and not turn.acquire(blocking=False)
    assert events == ["open", "dispose", "close"]
    stopped = threading.Event()
    with pytest.raises(Cancelled), opened(lambda: cancelled() if stopped.is_set() else None) as run:
        stopped.set()
        run(lambda _: pytest.fail("cannot draw after cancellation"))
    assert events == ["open", "dispose", "close"] * 2
    monkeypatch.setattr(headless, "script", lambda _: (_ for _ in ()).throw(Problem(500, "no page")))
    with pytest.raises(Problem, match="no page"), opened(lambda: None):
        pytest.fail("missing script")
    assert turn.acquire(blocking=False)
    turn.release()


@pytest.mark.parametrize("said, software, passes", [
    ("Error: WebGL failed to render the model (error 1285)", False, True),
    ("Error: WebGL failed to render the model (error 1285)", True, False),
    ("Error: WebGL context lost", True, True), ("Error: Empty model", False, False)])
def test_a_graphics_card_that_gives_up_between_two_pictures_is_done_without(monkeypatch, said, software, passes):
    from playwright.sync_api import Error

    closed = []
    page = SimpleNamespace(context=SimpleNamespace(close=lambda: None), evaluate=lambda code: None)
    browser = SimpleNamespace(turn=threading.BoundedSemaphore(), call=lambda operation, **_: operation(), page=lambda *_: page,
                              software=software, graphics=False, close=lambda: closed.append(True))
    monkeypatch.setattr(headless, "script", lambda name: Path(name))
    monkeypatch.setattr(headless, "ask", lambda *_: None)

    def draw(_):
        raise Error(said)
    with pytest.raises(Problem) as failed, headless.viewport(
            browser, "model", None, "ModelPage.open", {}, lambda: None, code="MODEL_RENDER", missing="page") as run:
        run(draw)
    assert isinstance(failed.value, Passing) is passes and failed.value.code == "MODEL_RENDER"
    assert bool(closed) is passes and browser.software is (software or passes) and not browser.graphics
    assert browser.turn.acquire(blocking=False)


@pytest.mark.parametrize("graphics", [True, False])
def test_a_graphics_card_that_has_drawn_before_is_tried_again_after_a_rest(monkeypatch, graphics):
    monkeypatch.setattr(headless.installed_browser, "prepare_renderer", lambda: None)
    browser = headless.Browser("resting", rest=.05)
    browser.software, browser.graphics = True, graphics
    with browser.turn:
        assert browser.call(lambda: browser.software)  # not in the middle of a piece of work
        worker = browser.worker
    worker.join(20)
    assert not worker.is_alive() and browser.worker is None and browser.software is not graphics


@pytest.mark.parametrize("through", [True, False])
def test_a_sample_that_lets_light_through_is_also_shown_over_a_checkerboard(monkeypatch, tmp_path, through):
    from core_daemon import material_tiles

    solid = np.ones((4, 4), bool)

    def shades(value):
        return np.full((4, 4, 3), value, np.uint8)
    frames = {"studio": (shades(10), solid, shades(30) if through else None), "soft": (shades(20), solid, None)}
    monkeypatch.setattr(material_tiles, "_sphere", lambda *_: (frames, {"pbrMetallicRoughness": {}}))
    tile = material_tiles._swatch(None, tmp_path, [], None, 4, 1)
    with Image.open(tmp_path / "swatch.png") as im:
        assert [im.getpixel((x, 1))[0] for x in range(2, im.width, 4)] == ([10, 20, 30] if through else [10, 20])
    assert tile["through"] is through


def sample(tmp_path, stage="maps", *, pair=False):
    palette = solid_surfaces.validate_palette({
        "pane": ["baa983", .22, .12, {"transmission": [.82, 1.4], "clearcoat": [.5, .3],
                                      "volume": ["daccbe", .02, .001]}, 1.4, 1, .2],
        "stand": ["162635", .6, .48],
    })
    solids = [["box", "pane", 0, 0, 0, 100, 100, 100]]
    if pair:
        solids.append(["box", "stand", 0, -70, 0, 70, 20, 60])
    size = [.017, .012, .003]
    version = solid_model.CONSTRUCTION_VERSION
    recipe = dict(palette=palette, solids=solids, size=size, density=1024, tileSize=128, purpose="highpoly",
                  constructionVersion=version)
    path = tmp_path / "made.glb"
    parts = solid_model.construct(solids, size, construction_version=version)
    path.write_bytes(solid_surfaces.export_glb(parts, palette, stage=stage, texels_per_metre=1024, tile_size=128))
    return path, recipe


@pytest.mark.parametrize("stage", ["mat", "maps"])
def test_compiled_member_already_declares_its_optics_before_assembly(tmp_path, stage):
    source, recipe = sample(tmp_path, stage)
    model = _load_glb(source).gltf
    extensions = model["materials"][0]["extensions"]
    for key, expected in finish_layers.optics(recipe["palette"]["pane"]).items():
        assert key in model["extensionsUsed"] and extensions[key] == expected
    if stage == "maps":
        assert extensions["KHR_materials_emissive_strength"]["emissiveStrength"] == pytest.approx(1.4)


def test_packing_only_exempts_verified_uv0_tiles_and_keeps_other_checks(tmp_path, monkeypatch):
    path, _ = sample(tmp_path, pair=True)

    def checks():
        report = stage_quality.check_uvs(path)
        return {row["name"]: row for row in report["checks"]}, report["metrics"]

    clean = path.read_bytes()
    result, info = checks()
    assert result["packing_efficiency"]["applicable"] is False
    assert result["island_padding"]["applicable"] is False
    assert result["seam_placement"].get("applicable", True)
    assert info["verifiedTiledSets"] == 2 and 0 < info["packingEfficiencyPct"] < 30
    for action in ("undeclared", "mixed", "bad-atlas", "missing-uv"):
        doc = _load_glb(clean)
        materials = doc.gltf["materials"]
        if action == "undeclared":
            doc.gltf["samplers"][0]["wrapS"] = 33071
        elif action == "mixed":
            del materials[0]["extras"]["studioTile"]
        elif action == "bad-atlas":
            materials[0]["extras"]["studioBake"] = {"texCoord": 1, "size": 64}
        else:
            del doc.gltf["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
        _save_glb(doc, path)
        result, info = checks()
        assert result["packing_efficiency"].get("applicable", True) and not result["packing_efficiency"]["passed"]
        if action == "mixed":
            assert info["verifiedTiledSets"] == 1
        if action == "bad-atlas":
            assert not result["bake_atlas"]["passed"]
        if action == "missing-uv":
            assert not result["every_face_mapped"]["passed"]
    path.write_bytes(clean)
    assert checks()[0]["packing_efficiency"]["applicable"] is False

    def unavailable(*_):
        raise RuntimeError("measurement unavailable")

    monkeypatch.setattr(tile_uv.TileSets, "_inspect", unavailable)
    with pytest.raises(RuntimeError, match="measurement unavailable"):
        checks()


def test_studio_uses_actual_materials_one_camera_and_a_second_background(tmp_path, page_browser, monkeypatch):
    path, _ = sample(tmp_path)
    browser = headless.Browser("material-inspection-test", rest=1)
    browser.software = True
    monkeypatch.setattr(material_views, "_viewport", browser)
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    try:
        studio = {}
        part = {"glbPath": str(path), "sha256": file_digest(path)}
        _, viewer, _ = part_views._studio(ctx, part, path, (*part_views.VIEWS, "back", "left", "bottom"), studio)
        assert set(viewer) == set(studio["cameras"]) == set(studio["coverage"])
        assert studio["materials"][0]["transmission"] == pytest.approx(.82)
        assert studio["materials"][0]["clearcoat"] == pytest.approx(.5)
        assert studio["transmissionGrid"] is True
        assert min(d["solidRegistrationIoU"] for d in studio["coverage"].values()) > .94
        color, solid, grid = viewer["front"]
        assert np.abs(color[solid].astype(float) - grid[solid]).mean() > 8
        assert np.std(grid[solid].astype(float)) > 10
        cameras = {name: studio["cameras"][name] for name in ("front", "right")}
        lighting = material_views.light_pair(ctx, part, cameras, tmp_path, part_views.SIDE)
        with Image.open(lighting) as paired:
            pixels = np.asarray(paired)
        n = part_views.SIDE
        assert pixels.shape == (2 * n + 4, 2 * n, 3)
        for i, name in enumerate(cameras):
            # The next camera must start back in studio after a soft-light pass.
            row = pixels[i * n + 19:(i + 1) * n]
            assert np.array_equal(row[:, :n], viewer[name][0][19:])
            assert not np.array_equal(row[:, :n], row[:, n:])
        with pytest.raises(Problem, match="changed before rendering"):
            material_views.capture(ctx, path, None, "x", studio["cameras"], part_views.SIDE)
    finally:
        if browser.worker:
            browser.call(browser.close)


def test_viewer_surface_ids_respect_occlusion_cutouts_blending_and_backface_culling(tmp_path, page_browser, monkeypatch):
    def slab(x, z=0., y=0.):
        return box((x - .1, y - .1, z - .02), (x + .1, y + .1, z + .02)), (0, 0, 0)

    def reversed_face(x):
        return ([(x - .1, -.1, 0), (x + .1, -.1, 0), (x, .1, 0)], [(0, 2, 1)]), (0, 0, 0)

    parts = {"block": slab(-.8, .1), "covered": slab(-.8), "blend": slab(-.5), "mask": slab(-.25),
             "solid": slab(0), "partial": slab(.25), "single": reversed_face(.5), "double": reversed_face(.8),
             "cutout": slab(-.8, y=.4), "offset": slab(-.5, y=.4), "vertex": slab(-.25, y=.4)}
    path = write_glb(tmp_path / "surfaces.glb", parts)
    doc = _load_glb(path)
    data = io.BytesIO()
    Image.fromarray(np.uint8([[[255, 255, 255, 0], [255, 255, 255, 255]]])).save(data, format="PNG")
    doc.gltf.update(images=[{"uri": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}],
                    textures=[{"source": 0, "sampler": 0}], samplers=[{"magFilter": 9728, "minFilter": 9728}],
                    extensionsUsed=["KHR_texture_transform"])
    for key, mat, mesh in zip(parts, doc.gltf["materials"], doc.gltf["meshes"], strict=True):
        mat["doubleSided"] = key == "double"
        attrs = mesh["primitives"][0]["attributes"]
        count = doc.gltf["accessors"][attrs["POSITION"]]["count"]
        if key in {"cutout", "offset"}:
            mat["alphaMode"] = "MASK"
            attrs["TEXCOORD_0"] = _append_float32_accessor(doc, np.tile([.25, .5], (count, 1)), "VEC2")
            texture = {"index": 0}
            if key == "offset":
                texture["extensions"] = {"KHR_texture_transform": {"offset": [.5, 0]}}
            mat["pbrMetallicRoughness"]["baseColorTexture"] = texture
        if key == "vertex":
            mat["alphaMode"] = "BLEND"
            attrs["COLOR_0"] = _append_float32_accessor(doc, np.tile([1, 1, 1, 0], (count, 1)), "VEC4")
        if key in {"blend", "partial", "mask", "solid"}:
            mat["alphaMode"] = {"mask": "MASK", "solid": "OPAQUE"}.get(key, "BLEND")
            mat["pbrMetallicRoughness"]["baseColorFactor"][3] = {"mask": .25, "partial": .5}.get(key, 0)
    doc.gltf["scenes"][0]["nodes"].append(len(parts))
    doc.gltf["nodes"].append({"name": "copy", "mesh": list(parts).index("solid"), "translation": [0, .4, 0]})
    _save_glb(doc, path)
    # An unselected opaque blocker must still hide the selected surface behind it.
    locator = surface_map.Locator([{"id": key, "surface": key} for key in (*parts, "copy") if key != "block"])
    browser = headless.Browser("surface-id-test", rest=1)
    browser.software = True
    monkeypatch.setattr(material_views, "_viewport", browser)
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    try:
        studio = {}
        part = {"glbPath": str(path), "sha256": file_digest(path)}
        part_views._studio(ctx, part, path, ("front", "back"), studio, locator)
        assert studio["transmissionGrid"] and locator.rows["partial"]["optical"]
        shown = {key: {view for view, n in row["pixels"].items() if n} for key, row in locator.rows.items()}
        assert shown == {"blend": set(), "mask": set(), "solid": {"front", "back"}, "partial": {"front", "back"},
                         "single": {"back"}, "double": {"front", "back"}, "covered": {"back"}, "copy": {"front", "back"},
                         "cutout": set(), "offset": {"front", "back"}, "vertex": set()}
        assert locator.rows["solid"]["node"] != locator.rows["copy"]["node"]
        assert locator.rows["solid"]["material"] == locator.rows["copy"]["material"]
        # A second shot reads new samples, even for a region outside the original framing.
        closeup = {**studio["cameras"]["front"], "span": .25, "center": [.8, 0, 0]}
        material_views.capture(ctx, path, None, part["sha256"], {"double": closeup}, part_views.SIDE,
                               locator=locator, detail=True)
        samples = locator.rows["double"]["pixels"]
        assert samples["detail_double"] > samples["front"] and not locator.rows["solid"]["pixels"]["detail_double"]
    finally:
        if browser.worker:
            browser.call(browser.close)


def rejected(tmp_path, ctx):
    path, recipe = sample(tmp_path)
    doc = _load_glb(path)
    mat = doc.gltf["materials"][0]
    # The earlier assembly stage added these extensions only on the combined model.
    for key in finish_layers.optics(recipe["palette"]["pane"]):
        del mat["extensions"][key]
        doc.gltf["extensionsUsed"].remove(key)
    source = _save_glb(doc, tmp_path / "before.glb")
    comp = {"id": "panel", "placements": [{"sizeYUp": recipe["size"]}]}
    drawing = tmp_path / "ref.png"
    part_views.write_sheet(part_views._pictures(ctx, "panel", source), drawing)
    sheet = {"path": str(drawing), "sha256": file_digest(drawing), "binding": sheets.binding(comp, ""),
             "componentId": "panel", "approved": True, "verified": True, "check": {"ok": True},
             "verdict": sheet_observations(comp)}
    design = tmp_path / "editable.json"
    design.write_text(json.dumps(recipe), encoding="utf-8")
    before = {"sha256": file_digest(source), "glbPath": str(source), "constructionPath": str(design),
              "constructionSha256": file_digest(design), "backend": "procedural", "checks": {"ok": False},
              "attempts": 1}
    board = tmp_path / "earlier.png"
    part_views.compare(ctx, "panel", sheet, before, board)
    angles = {key: {"status": "match", "note": key} for key in part_views.VIEWS}
    angles["front"] = {"status": "change", "fix": "mat", "note": "surface"}
    record = {**part_views.verdict({"views": angles}), "componentId": "panel", "sheetSha256": sheet["sha256"],
              "modelSha256": before["sha256"], "comparison": str(board), "comparisonSha256": file_digest(board),
              "binding": sheet["binding"]}
    before["viewReview"] = record
    return {"members": {"panel": {"previous": before, "start": "mat", "assemblyRevision": 0,
                                   "component": comp, "sheet": sheet, "comparison": str(board),
                                   "request": part_views.feedback(record["faults"])}},
            "design": {"palette": recipe["palette"]}, "platform": "pc"}


def test_retry_without_material_findings_matches_first_checkpoint_and_clears_only_stale_retention(monkeypatch):
    from core_daemon.workflow.model3d import seam_repair

    state = {"members": {"p": {"start": "shape"}}, "design": {"palette": {}}}
    monkeypatch.setattr(gates, "context", lambda: object())
    monkeypatch.setattr(seam_repair, "candidates", lambda ctx, state, active: ({key: {} for key in active}, {}))
    monkeypatch.setattr(solid_surfaces, "validate_palette", lambda palette: palette)

    def build(state, stage, recipes):
        assert not state.get("retainedViews") and set(recipes) == {"p"}
        return {"drafts": {"p": {"stage": stage}}}

    monkeypatch.setattr(module_build, "_compile_stage", build)
    monkeypatch.setattr(gates, "retrying", lambda: False)
    initial = module_build.module_shape(state)
    assert set(initial) == {"drafts", "round"}
    monkeypatch.setattr(gates, "retrying", lambda: True)
    assert module_build.module_shape(state) == initial
    assert module_build.module_shape({**state, "retainedViews": ["p"]}) == {**initial, "retainedViews": []}


def test_explicit_retry_preserves_the_matching_earlier_mesh_and_rechecks_the_actual_export(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    calls = []

    def review(ctx, question, check, *, files, **kw):
        calls.append(question)
        assert "PBR" in question and kw["review"]
        with Image.open(files["comparison.png"]) as board:
            assert board.width == 5 * part_views.SIDE
        return answered(check({"views": {a: {"status": "match", "note": a} for a in part_views.VIEWS}}))

    monkeypatch.setattr(gates, "retrying", lambda: True)
    monkeypatch.setattr(part_views.ai, "ask", review)
    with run_context(FakeStore(tmp_path)) as ctx:
        state = rejected(tmp_path, ctx)
        old = state["members"]["panel"]["previous"]
        snapshot = Path(old["glbPath"]).read_bytes()
        before = json.dumps(state)
        for _ in range(2):
            changed = module_build.module_shape(state)
            assert changed["retainedViews"] == ["panel"]
            draft = module_build.module_maps({**state, **changed})["drafts"]["panel"]
            assert draft["sha256"] == file_digest(tmp_path / "made.glb")
            assert draft["viewReview"]["materialRecheck"]["modelSha256"] == old["sha256"]
            assert part_views.trusted("panel", state["members"]["panel"]["sheet"], draft)
            assert Path(old["glbPath"]).read_bytes() == snapshot and before == json.dumps(state)
        assert len(calls) == 1
        Path(old["viewReview"]["comparison"]).write_bytes(b"replaced")
        with pytest.raises(Problem):
            module_build.module_shape(state)


def test_no_stale_approval_or_inferred_repair_from_text(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = rejected(tmp_path, ctx)
        row = state["members"]["panel"]
        prior = row["previous"]
        for changed in ({"assemblyRevision": 1}, {"request": "also change something\n" + row["request"]},
                        {"comparison": "other"}, {"start": "shape"},
                        {"previous": {**prior, "viewReview": {**prior["viewReview"], "studio": {}}}}):
            assert not material_recheck._eligible({**row, **changed})
        monkeypatch.setattr(gates, "retrying", lambda: False)
        monkeypatch.setattr(material_recheck, "on_retry", lambda *_: pytest.fail("ordinary rerun"))
        state["conceptPath"] = str(tmp_path / "concept.png")
        monkeypatch.setattr(module_build, "_sources", lambda *_: (_ for _ in ()).throw(LookupError("ordinary repair")))
        with pytest.raises(LookupError, match="ordinary repair"):
            module_build.module_shape(state)


def test_palette_only_retry_measures_an_actual_change_on_this_member(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = rejected(tmp_path, ctx)
        previous = module_build._sources(state, ["panel"])
        for patches in ({}, {"panel": {"edit": {}}}):
            result = module_build._validate_answer({"patches": patches, "palettePatch": {"pane": {"roughness": .5}}},
                                                   state, ["panel"], previous)
            assert result["panel"]["solids"] == previous["panel"] and result["panel"]["palette"]["pane"][1] == .5
        with pytest.raises(ValueError, match="used on the member"):
            module_build._validate_answer({"palettePatch": {"stand": {"roughness": .5}}}, state, ["panel"], previous)
        with pytest.raises(ValueError, match="has no changes"):
            module_build._validate_answer({"patches": {"panel": {"edit": {}}}}, state, ["panel"], previous)
