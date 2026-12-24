"""Frozen entry point for the local HTTP service and stdio MCP server."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def check_studio_runtime():
    """Exercise packaged resources without opening a user library or a model process."""
    import numpy as np
    from scipy import ndimage, signal
    from core_daemon import deliver, scene_runtime
    from core_daemon.presets import crypto as preset_crypto
    from core_daemon import sfx_master, ui_engine, ui_vector, vfx_library
    from core_daemon.vfx import native as vfx_native
    from core_daemon.api import create_app
    from core_daemon.scripts.studio_materials import load_vocabulary
    from core_daemon.store import Store
    from core_daemon import skill_packages

    version = skill_packages.app_version()
    skill_packages.parse_semver(version)

    vocabulary = load_vocabulary()
    if not vocabulary.get("layer_types") or not vocabulary.get("mask_sources"):
        raise RuntimeError("Missing material layer or mask definitions")
    budget = deliver.resolve_budget("medium_prop", "pc")
    if budget["maxTriangles"] <= 0:
        raise RuntimeError("Invalid packaged game budget")
    hit = np.zeros((4800, 1))
    hit[10:400, 0] = np.exp(-np.arange(390) / 60.0) * np.sin(np.arange(390) * 0.3)
    if sfx_master.master(hit, 48000, "impact")[1]["after"]["truePeakDb"] > -0.9:
        raise RuntimeError("SFX mastering failed")
    # OGG export must not depend on a system ffmpeg: the packaged libsndfile has to load and round-trip.
    if sfx_master._soundfile_module() is None or len(sfx_master.read_ogg(sfx_master.encode_ogg(hit, 48000))[0]) != len(hit):
        raise RuntimeError("Bundled OGG encoder failed")
    # Model and motion presets come from the cloud; the decryption path has to work.
    if preset_crypto.decrypt_payload(preset_crypto.encrypt_payload(b"probe", bytes(32), "probe"), bytes(32), "probe") != b"probe":
        raise RuntimeError("Preset decryption failed")
    filtered = signal.sosfilt(signal.butter(2, 0.5, output="sos"), np.ones(16))
    if not np.isfinite(ndimage.gaussian_filter(filtered, 1)).all():
        raise RuntimeError("SciPy native filters failed")

    with TemporaryDirectory(prefix="assetstudio-self-test-") as tmp:
        app = create_app(Store(Path(tmp)), "local-build-probe")
        for route, expected in (
            ("get_motion_ai_engines_endpoint", "/production/motion/ai-engines"),
            ("sfx_synthesize_endpoint", "/production/sfx/synthesize"),
            ("scene_export_bundle_endpoint", "/production/scene/export-bundle"),
        ):
            if str(app.url_path_for(route)) != expected:
                raise RuntimeError(f"Missing production route: {expected}")
        if not app.state.mcp:
            raise RuntimeError("Missing MCP service")

    if not scene_runtime.GODOT_SCRIPT:
        raise RuntimeError("Scene export failed")
    from core_daemon.presets import library, store as preset_store
    shipped = {family.name: preset_store.bundled(family.name) for family in preset_store.BUNDLED.iterdir()}
    if not all(shipped.get(family) for family in ("motion", "vfx", "skill")):
        raise RuntimeError(f"Missing packaged presets: {preset_store.BUNDLED}")
    for family, entries in shipped.items():
        for asset_id in entries:
            files = preset_store.bundled_files(asset_id)
            if not files or not all(files.values()) or bool(preset_store.thumbnail(asset_id)) != library.FAMILIES[family].thumb:
                raise RuntimeError(f"Empty packaged preset: {asset_id}")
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
    doc = ui_vector.build_template_document("inventory_backpack", "tactical_slate")
    for target in ("unity", "godot"):
        main, files = ui_engine.build_files(doc["artboards"][0], doc["tokens"], target)
        if not files.get(main) or not any(key.endswith(".png") for key in files):
            raise RuntimeError(f"Incomplete {target} UI export")
    # Verify bundled Playwright driver and frozen VFX preview script so packaged desktop builds cannot
    # silently fail at first Flow login or VFX preview render.
    from playwright._impl._driver import compute_driver_executable
    from playwright.sync_api import sync_playwright
    from core_daemon.vfx import stage as vfx_stage

    driver_node, driver_cli = compute_driver_executable()
    if not Path(driver_node).is_file() or not Path(driver_cli).is_file():
        raise RuntimeError(f"Missing packaged Playwright driver: {driver_node} / {driver_cli}")
    if getattr(sys, "frozen", False):
        review_js = vfx_stage.script()
        if not review_js.is_file() or review_js.stat().st_size == 0:
            raise RuntimeError(f"Missing packaged VFX preview bundle: {review_js}")
    return {"appVersion": version, "bundledPresets": sum(map(len, shipped.values())), "propBudget": budget["maxTriangles"],
            "playwright": sync_playwright.__name__}


def smoke_test():
    import cv2
    import mediapipe as mp
    import numpy as np
    from mcp.server.fastmcp import FastMCP
    from core_daemon.publish import bridge_scripts

    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                enable_segmentation=False) as pose:
        result = pose.process(np.zeros((96, 96, 3), dtype=np.uint8))
    required = ["blender/import_glb.py", "godot/import_model.gd", "unity/AssetStudioBridge.cs",
                "blender_deliver.py", "blender_session_runner.py",
                "mannequins/male_mannequin.glb", "mannequins/female_mannequin.glb", "mannequins/demo_walk_cycle.glb"]
    for relative in required:
        if not (Path(bridge_scripts()) / relative).is_file():
            raise RuntimeError(f"Missing packaged bridge: {relative}")
    from core_daemon import agent_skills
    skills_list = agent_skills.list_skills()
    if len(skills_list) < 12:
        raise RuntimeError(f"Expected packaged built-in skills, found {len(skills_list)}")
    _, _, _, legacy_index = agent_skills.read_skill("INDEX")
    if not legacy_index.strip():
        raise RuntimeError("Missing packaged modeling INDEX.md")
    for sk in skills_list:
        _, _, _, idx_text = agent_skills.read_skill(sk["name"])
        if not idx_text.strip():
            raise RuntimeError(f"Missing or empty packaged skill index: {sk['name']}")
        if sk["chapters"]:
            first_ch = sk["chapters"][0]
            _, _, _, ch_text = agent_skills.read_skill(sk["name"], first_ch)
            if not ch_text.strip():
                raise RuntimeError(f"Missing or empty packaged skill chapter: {sk['name']}/{first_ch}")
    if result.pose_landmarks is not None:
        raise RuntimeError("Unexpected pose in blank self-test frame")
    print(json.dumps({"ok": True, "mediapipe": mp.__version__, "opencv": cv2.__version__,
                      "mcp": FastMCP.__name__, "bridges": required, **check_studio_runtime()}))


if __name__ == "__main__":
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
