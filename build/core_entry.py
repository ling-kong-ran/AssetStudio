"""Frozen entry point for the local HTTP service and stdio MCP server."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def check_rays():
    """One look that meets a triangle and one that misses it, cast with the native library that model steps use."""
    import numpy as np
    from core_daemon.solid_bake import _Scene

    scene = _Scene(np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], np.float32))
    hit = scene.hit([[0.25, 0.25, 2], [3, 3, 2]], [[0, 0, -1], [0, 0, -1]])
    if hit["primID"].tolist() != [0, -1] or abs(float(hit["tfar"][0]) - 2) > 1e-4:
        raise RuntimeError("Ray casting failed")


def check_package_scripts():
    """A script of a workflow package runs in this program itself, with every module it may import."""
    from core_daemon import package_script, script_check

    names = sorted(script_check.python_script_modules(sys.platform))
    with TemporaryDirectory(prefix="assetstudio-self-test-") as tmp:
        script = Path(tmp, "probe.py")
        script.write_text("import importlib\nfrom PIL import Image, ImageFilter\nfrom scipy import ndimage, optimize, stats\n\n\n"
                          "def run(values, files, out):\n    for name in values['names']:\n        importlib.import_module(name)\n"
                          "    Image.new('RGB', (8, 8)).filter(ImageFilter.BLUR).save(out / 'made.png')\n    return len(values['names'])\n", encoding="utf-8")
        done, out = package_script.run(script, {"names": names}, {}, folder=Path(tmp), inside="python", minutes=5, what="Script of a workflow package")
        if done != len(names) or not (out / "made.png").is_file():
            raise RuntimeError("Scripts of workflow packages do not run")


def check_studio_runtime():
    """Exercise packaged resources without opening a user library or a model process."""
    import numpy as np
    from scipy import ndimage, signal
    from core_daemon import deliver, headless, vfx_library
    from core_daemon.presets import crypto as preset_crypto
    from core_daemon.scene_design import schema as scene_schema
    from core_daemon.sound_design import clips as sound_clips, files as sound_files, make as sound_make
    from core_daemon.ui_design import engines as ui_engines, look as ui_look, schema as ui_schema
    from core_daemon.vfx import native as vfx_native
    from core_daemon.api import create_app
    from core_daemon.scripts.studio_materials import load_vocabulary
    from core_daemon.store import Store

    vocabulary = load_vocabulary()
    if not vocabulary.get("layer_types") or not vocabulary.get("mask_sources"):
        raise RuntimeError("Missing material layer or mask definitions")
    budget = deliver.resolve_budget("medium_prop", "pc")
    if budget["maxTriangles"] <= 0:
        raise RuntimeError("Invalid packaged game budget")
    hit = np.zeros((4800, 1))
    hit[10:400, 0] = np.exp(-np.arange(390) / 60.0) * np.sin(np.arange(390) * 0.3)
    # OGG export must not depend on a system ffmpeg: the packaged libsndfile has to load and round-trip.
    if sound_files.soundfile_module() is None:
        raise RuntimeError("Bundled OGG encoder failed")
    with TemporaryDirectory(prefix="assetstudio-self-test-") as tmp:
        ogg = Path(tmp) / "hit.ogg"
        ogg.write_bytes(sound_files.encode_ogg(sound_files.write_wav(Path(tmp) / "hit.wav", [hit], 1, 48000)))
        if sound_files.opened(ogg, Path(tmp) / "back.wav").frames != len(hit):
            raise RuntimeError("Bundled OGG encoder failed")
    # Model and motion presets come from the cloud; the decryption path has to work.
    if preset_crypto.decrypt_payload(preset_crypto.encrypt_payload(b"probe", bytes(32), "probe"), bytes(32), "probe") != b"probe":
        raise RuntimeError("Preset decryption failed")
    filtered = signal.sosfilt(signal.butter(2, 0.5, output="sos"), np.ones(16))
    if not np.isfinite(ndimage.gaussian_filter(filtered, 1)).all():
        raise RuntimeError("SciPy native filters failed")
    check_rays()
    check_package_scripts()

    with TemporaryDirectory(prefix="assetstudio-self-test-") as tmp:
        app = create_app(Store(Path(tmp)), "local-build-probe")
        for route, expected in (
            ("get_motion_ai_engines_endpoint", "/production/motion/ai-engines"),
            ("sound_render", "/production/sfx/render"),
            ("scene_sounds", "/production/scene/sounds/deal"),
        ):
            if str(app.url_path_for(route)) != expected:
                raise RuntimeError(f"Missing production route: {expected}")
        if not app.state.mcp:
            raise RuntimeError("Missing MCP service")

    from core_daemon.presets import library, store as preset_store
    shipped = {family.name: preset_store.bundled(family.name) for family in preset_store.BUNDLED.iterdir()}
    if not all(shipped.get(family) for family in ("model", "motion", "vfx", "sfx", "ui", "set", "scene", "skill")):
        raise RuntimeError(f"Missing packaged presets: {preset_store.BUNDLED}")
    for family, entries in shipped.items():
        for asset_id in entries:
            files = preset_store.bundled_files(asset_id)
            if not files or not all(files.values()) or bool(preset_store.thumbnail(asset_id)) != library.FAMILIES[family].thumb:
                raise RuntimeError(f"Empty packaged preset: {asset_id}")
    sound = sound_clips.design_of(next(iter(sound_clips.shipped())))
    if not sound_make.picture(sound, sound_make.take(sound, {}, seed=0)[0]).startswith(b"\x89PNG"):
        raise RuntimeError("Sound rendering failed")
    if wrong := scene_schema.problems(scene_schema.blank(name="probe")):
        raise RuntimeError(f"Packaged empty scene: {wrong[0]}")
    for asset_id in shipped["set"]:
        if wrong := scene_schema.set_problems(json.loads(preset_store.open(asset_id))):
            raise RuntimeError(f"Packaged set {asset_id}: {wrong[0]}")
    design = {
        "version": 2,
        "design": {"radius": 1, "color": "#ffffff", "seed": 1, "markers": {}, "phases": [
            {"id": "only", "frames": 30, "loop": True, "repeats": 1, "fade": 0, "travel": [0, 0, 0]}]},
        "layers": [{"id": "light", "name": "light", "kind": "light", "phase": "only", "marker": None, "start": 0, "length": 30,
                    "position": [0, 1, 0], "color": [[0, "#ffffff"]], "intensity": [[0, 1]], "range": 2, "flicker": 0,
                    "flickerRate": 1, "shadows": False}],
    }
    packed, extension = vfx_library.pack_payload(design)
    if extension != "json" or vfx_library.parse_payload(packed) != design:
        raise RuntimeError("VFX preset payload round trip failed")
    effect = {"name": "probe", "category": vfx_library.CATEGORIES[0], "color": "#ffffff", "graph": design}
    for target in vfx_native.TARGETS:
        if not vfx_native.package(effect, target).startswith(b"PK"):
            raise RuntimeError(f"Incomplete {target} effect package")
    for asset_id in shipped["ui"]:
        if wrong := ui_schema.problems(json.loads(preset_store.open(asset_id))):
            raise RuntimeError(f"Packaged interface {asset_id}: {wrong[0]}")
    if len(ui_look.faces()) != 3 or not ui_schema.icons():
        raise RuntimeError("Missing packaged fonts or icons of the interface workshop")
    for target, maker in ui_engines.ENGINES.items():
        if (shared := maker.shared()) and not shared.files:
            raise RuntimeError(f"Missing the scripts of interfaces for {target}")
    # Verify the bundled Playwright driver and the pages it draws with, so packaged desktop builds cannot
    # silently fail at the first Flow login or the first picture of an effect or interface.
    from playwright._impl._driver import compute_driver_executable
    from playwright.sync_api import sync_playwright

    driver_node, driver_cli = compute_driver_executable()
    if not Path(driver_node).is_file() or not Path(driver_cli).is_file():
        raise RuntimeError(f"Missing packaged Playwright driver: {driver_node} / {driver_cli}")
    if getattr(sys, "frozen", False):
        with sync_playwright() as driver:
            renderer = Path(driver.chromium.executable_path).resolve()
            from core_daemon import installed_browser
            if spec := installed_browser.lite_spec():
                expected = Path(sys._MEIPASS, "playwright/driver/package/.local-browsers", spec["revision"], spec["executable"])
                if expected.resolve() != renderer or renderer.exists() or spec["executable"] not in spec["files"]:
                    raise RuntimeError("Invalid on-demand Chromium package")
            elif not renderer.is_file() or not renderer.is_relative_to(Path(sys._MEIPASS).resolve()):
                raise RuntimeError(f"Missing packaged Chromium: {renderer}")
        for page in headless.PAGES:
            bundle = headless.script(page)
            if not bundle.is_file() or bundle.stat().st_size == 0:
                raise RuntimeError(f"Missing packaged page: {bundle}")
    return {"bundledPresets": sum(map(len, shipped.values())), "propBudget": budget["maxTriangles"],
            "playwright": sync_playwright.__name__}


def smoke_test():
    import cv2
    import mediapipe as mp
    import numpy as np
    from mcp.server.fastmcp import FastMCP
    from core_daemon.publish import bridge_scripts

    blank = np.zeros((96, 96, 3), dtype=np.uint8)
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                enable_segmentation=False) as pose:
        result = pose.process(blank)
    # Load the same face graphs as face_retopo, from the packaged model files.
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True) as mesh:
        mesh.process(blank)
    with mp.solutions.face_detection.FaceDetection() as detector:
        detector.process(blank)
    required = ["blender/import_glb.py", "godot/import_model.gd", "unity/AssetStudioBridge.cs",
                "blender_deliver.py", "blender_session_runner.py", "ui/godot/studio_screen.gd", "ui/unity/StudioScreen.cs", "scene/godot/studio_scene.gd",
                "mannequins/male_mannequin.glb", "mannequins/female_mannequin.glb", "mannequins/demo_walk_cycle.glb"]
    for relative in required:
        if not (Path(bridge_scripts()) / relative).is_file():
            raise RuntimeError(f"Missing packaged bridge: {relative}")
    from core_daemon import agent_skills
    from core_daemon.workflow import registry
    registry.load_builtin()
    skills_list = agent_skills.list_skills()
    if not skills_list:
        raise RuntimeError("Missing packaged skills")
    for row in skills_list:
        for chapter in (None, *row["chapters"]):
            if not agent_skills.read_skill(row["name"], chapter)[3].strip():
                raise RuntimeError(f"Empty packaged skill: {row['name']}/{chapter or 'SKILL'}")
    # Every skill a workflow step names has to be there: the step refuses to start without it.
    for workflow in registry.all():
        for graph in workflow.graphs.values():
            for node in graph.nodes:
                for ref in node.skills:
                    agent_skills.read_ref(None, ref, None)
    if result.pose_landmarks is not None:
        raise RuntimeError("Unexpected pose in blank self-test frame")
    print(json.dumps({"ok": True, "mediapipe": mp.__version__, "opencv": cv2.__version__,
                      "mcp": FastMCP.__name__, "bridges": required, **check_studio_runtime()}))


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "0"
    if sys.argv[1:] == ["--self-test"]:
        smoke_test()
    else:
        from core_daemon.__main__ import main
        if getattr(sys, "frozen", False) and sys.argv[1:2] == ["mcp"] and "streamable-http" not in sys.argv:
            # FastMCP re-wraps the binary stdout stream and can close it at EOF.
            # Keep the bootloader's own handle open for its final flush.
            import os
            from contextlib import redirect_stdout
            with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as transport:
                with redirect_stdout(transport):
                    main()
        else:
            main()
