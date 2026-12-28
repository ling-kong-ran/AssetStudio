import sys
import os
import importlib.util
import subprocess
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata, collect_dynamic_libs

root = Path(SPECPATH).parent
embree_dir = Path(importlib.util.find_spec("embreex").origin).parent
embree_libs = [
    (str(lib), folder.name)
    for folder in (embree_dir.parent / "embreex.libs", embree_dir / ".dylibs")
    for lib in folder.glob("*")
    if lib.is_file() and (lib.suffix in (".dll", ".dylib") or ".so" in lib.name)
]
# Pictures of effects, scenes and interfaces are drawn with the same modules as the editor.
subprocess.run(["node", str(root / "scripts" / "build-pages.mjs")], cwd=root, check=True)
# The finished assets that ship with the app, <family>/<slug>/. A published version of one replaces the repository's
# (scripts/sync_published_skills_for_build.py).
bundled = root / "core_daemon" / "presets" / "bundled"
published = root / ".cache" / "published-presets"
bundled_datas = [
    (str(published / asset if (published / asset).is_dir() else bundled / asset),
     f"core_daemon/presets/bundled/{asset.as_posix()}")
    for asset in sorted(place.relative_to(bundled) for place in bundled.glob("*/*") if place.is_dir())
]
datas = [
    (str(root / "bridges"), "bridges"),
    (str(root / ".cache" / "vfx-render" / "review.js"), "public/vfx"),
    (str(root / ".cache" / "scene-render" / "scene.js"), "public/scene"),
    (str(root / ".cache" / "ui-render" / "page.js"), "public/ui"),
    (str(root / ".cache" / "model-render" / "inspect.js"), "public/model"),
    # Icons and default fonts of interfaces.
    (str(root / "core_daemon" / "ui_design" / "data"), "core_daemon/ui_design/data"),
    *bundled_datas,
    # Tables of the daemon, and in a release build the cloud URL and pinned licence key that
    # scripts/write_cloud_client_config.py writes.
    (str(root / "core_daemon" / "data" / "*.json"), "core_daemon/data"),
    (str(root / "core_daemon" / "scene_design" / "blank.json"), "core_daemon/scene_design"),
    # The version of the app (skill_packages.app_version).
    (str(root / "package.json"), "."),
    # Blender runs these as files (material_process.SCRIPTS_DIR, single_asset.FORMS), so they ship as data, all of them.
    (str(root / "core_daemon" / "scripts" / "*.py"), "core_daemon/scripts"),
    # Translations of the daemon's messages (i18n.LOCALE_DIR); the generated source list is for translators only.
    *[(str(f), "core_daemon/locales") for f in sorted((root / "core_daemon" / "locales").glob("*.json"))
      if not f.name.endswith(".source.json")],
    # Of the names in the messages that name built-in content (i18n.CONTENT_DIR).
    *[(str(f), "src/locales/content") for f in sorted((root / "src" / "locales" / "content").glob("*.json"))
      if not f.name.endswith(".source.json")],
    (str(root / "THIRD_PARTY_NOTICES.md"), "."),
    (str(root / "docs" / "LICENCE_TERMS.md"), "docs"),
]
# What a script of a workflow package may import. It comes with the package, so the analysis never sees one.
sys.path.insert(0, str(root))
from core_daemon.script_check import ALSO, FREE, GUARDED
script_modules = [name for top in sorted(FREE | GUARDED | ALSO["python"]) if importlib.util.find_spec(top) for name in (
    collect_submodules(top, filter=lambda one: ".tests" not in one, on_error="ignore") or [top])]
datas += collect_data_files("mediapipe", includes=["modules/**", "tasks/**"], excludes=["**/testdata/**", "**/*test*"])
datas += collect_data_files("_soundfile_data", includes=["COPYING"])
datas += collect_data_files("playwright")
# Only the matching Chromium distribution, without Playwright's .links (absolute paths
# from the build machine), other browser versions or data from a user's profile.
from playwright.sync_api import sync_playwright
browser_cache = Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"]).resolve()
with sync_playwright() as driver:
    chrome = Path(driver.chromium.executable_path).resolve(strict=True)
revision = chrome.relative_to(browser_cache).parts[0]
datas.append((str(browser_cache / revision), "playwright/driver/package/.local-browsers/" + revision))
for package in ("mcp", "uvicorn", "fastapi", "pydantic", "mediapipe", "soundfile", "playwright",
                "langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite", "langchain-core", "langsmith"):
    datas += copy_metadata(package)
a = Analysis(
    [str(root / "build" / "core_entry.py")],
    pathex=[str(root)], datas=datas, binaries=collect_dynamic_libs("fcl") + collect_dynamic_libs("_soundfile_data") + collect_dynamic_libs("embreex") + embree_libs,
    # The compiled modules of embreex load embreex.rtcore themselves, which the analysis cannot see.
    hiddenimports=collect_submodules("core_daemon") + collect_submodules("embreex") + collect_submodules("uvicorn") + collect_submodules("langgraph") + collect_submodules("playwright") + ["_soundfile_data", "greenlet"] + script_modules + (["win32crypt"] if sys.platform == "win32" else []),
    excludes=["jax", "jaxlib", "tensorflow", "torch", "pytest", "IPython", "tkinter"],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="assetstudio-core", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="assetstudio-core", upx=False)
