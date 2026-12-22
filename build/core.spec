import sys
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
skills_root = root / ".agents" / "skills"
bundled_skills_override = root / ".cache" / "bundled-skills"
# The VFX preview node needs exactly the same render modules as the editor.
subprocess.run(["node", str(root / "scripts" / "build-vfx-review.mjs")], cwd=root, check=True)
skill_datas = [
    (
        str(
            (bundled_skills_override / d.name if (bundled_skills_override / d.name / "SKILL.md").is_file() else d)
            / "*.md"
        ),
        f".agents/skills/{d.name}",
    )
    for d in sorted(skills_root.iterdir())
    if d.is_dir() and (d.name.startswith("assetstudio-") or d.name == "provider-browser-3d") and (d / "SKILL.md").is_file()
]
if (bundled_skills_override / "bundled_versions.json").is_file():
    skill_datas.append((str(bundled_skills_override / "bundled_versions.json"), ".agents/skills"))
datas = [
    (str(root / "bridges"), "bridges"),
    (str(root / "public" / "vfx" / "flow"), "public/vfx/flow"),
    (str(root / "public" / "vfx" / "art"), "public/vfx/art"),
    (str(root / ".cache" / "vfx-render" / "review.js"), "public/vfx"),
    # Gas grids for volume layers in engine packages.
    (str(root / "public" / "vfx" / "volume"), "public/vfx/volume"),
    (str(root / "core_daemon" / "data" / "vfx_motion.json"), "core_daemon/data"),
    (str(root / "core_daemon" / "data" / "vfx_forms.json"), "core_daemon/data"),
    (str(root / "core_daemon" / "data" / "game_budgets.json"), "core_daemon/data"),
    (str(root / "core_daemon" / "data" / "materials.json"), "core_daemon/data"),
    # Effect material and layer form tables (vfx_art, vfx_forms). Finished presets are cloud presets, not bundled.
    (str(root / "core_daemon" / "data" / "vfx_effect_materials.json"), "core_daemon/data"),
    (str(root / "core_daemon" / "data" / "vfx_layer_forms.json"), "core_daemon/data"),
    # Cloud URL and pinned licence key, written by scripts/write_cloud_client_config.py before a release build.
    *([(str(root / "core_daemon" / "data" / "cloud_public_key.json"), "core_daemon/data")] if (root / "core_daemon" / "data" / "cloud_public_key.json").is_file() else []),
    *skill_datas,
    # Blender runs these as files (material_process.SCRIPTS_DIR, single_asset.FORMS), so they ship as data, all of them.
    (str(root / "core_daemon" / "scripts" / "*.py"), "core_daemon/scripts"),
    # Translations of the daemon's messages (i18n.LOCALE_DIR); the generated source list is for translators only.
    *[(str(f), "core_daemon/locales") for f in sorted((root / "core_daemon" / "locales").glob("*.json"))
      if not f.name.endswith(".source.json")],
    (str(root / "THIRD_PARTY_NOTICES.md"), "."),
    (str(root / "docs" / "LICENCE_TERMS.md"), "docs"),
]
datas += collect_data_files("mediapipe", includes=["modules/**", "tasks/**"], excludes=["**/testdata/**", "**/*test*"])
datas += collect_data_files("_soundfile_data", includes=["COPYING"])
datas += collect_data_files("playwright")
for package in ("mcp", "uvicorn", "fastapi", "pydantic", "mediapipe", "soundfile", "playwright",
                "langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite", "langchain-core", "langsmith"):
    datas += copy_metadata(package)
a = Analysis(
    [str(root / "build" / "core_entry.py")],
    pathex=[str(root)], datas=datas, binaries=collect_dynamic_libs("fcl") + collect_dynamic_libs("_soundfile_data") + collect_dynamic_libs("embreex") + embree_libs,
    hiddenimports=collect_submodules("core_daemon") + collect_submodules("uvicorn") + collect_submodules("langgraph") + collect_submodules("playwright") + ["_soundfile_data", "greenlet"] + (["win32crypt"] if sys.platform == "win32" else []),
    excludes=["jax", "jaxlib", "tensorflow", "torch", "pytest", "IPython", "tkinter"],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="assetstudio-core", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="assetstudio-core", upx=False)
