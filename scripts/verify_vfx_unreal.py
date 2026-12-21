"""Build and reopen an isolated Win64 UE 5.8 project. Run with --engine D:/UE_5.8.

NullRHI commandlets inspect component transforms, rain contacts and material parameters.
Pass --project-dir <new-directory> to keep the project, logs and verification report.
Pass --render-dir <new-directory> for an additional offscreen GPU run.
"""

import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def write_project(folder):
    project = folder / "FXProbe.uproject"
    project.write_text(
        json.dumps(
            {
                "FileVersion": 3,
                "EngineAssociation": "5.8",
                "Modules": [{"Name": "FXProbe", "Type": "Runtime"}],
                "Plugins": [{"Name": "PythonScriptPlugin", "Enabled": True}],
            }
        )
    )
    source = folder / "Source" / "FXProbe"
    source.mkdir(parents=True)
    (folder / "Content").mkdir()
    (folder / "Config").mkdir()
    (folder / "Config/DefaultEngine.ini").write_text(
        "[DevOptions.Shaders]\nNumUnusedShaderCompilingThreads=13\n"
        "ShaderCompilerCoreCountThreshold=64\nPercentageUnusedShaderCompilingThreads=84\n"
    )
    (source / "FXProbe.cpp").write_text(
        '#include "CoreMinimal.h"\n'
        'IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, FXProbe, "FXProbe");\n'
    )
    (source / "FXProbe.Build.cs").write_text(
        """using UnrealBuildTool;
public class FXProbe : ModuleRules {
    public FXProbe(ReadOnlyTargetRules Target) : base(Target) {
        PublicDependencyModuleNames.AddRange(new[] {"Core", "CoreUObject", "Engine"});
    }
}
"""
    )
    for name, target in (("FXProbe", "Game"), ("FXProbeEditor", "Editor")):
        (source.parent / (name + ".Target.cs")).write_text(
            f"""using UnrealBuildTool;
public class {name}Target : TargetRules {{
    public {name}Target(TargetInfo Target) : base(Target) {{
        Type = TargetType.{target};
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("FXProbe");
    }}
}}
"""
        )
    return project


def _synthetic_surface_item():
    import base64
    import hashlib
    import numpy as np
    from PIL import Image
    from core_daemon import vfx_design, vfx_materials, vfx_textures
    from core_daemon.workflow.vfx_steps.atlas import thickness_field

    # Synthetic 1024x1024 4-quadrant test fixture for UE materialAtlas verification.
    arr = np.zeros((1024, 1024, 3), dtype=np.uint8)
    arr[120:390, 90:420] = (230, 140, 60)       # ground (top-left)
    arr[110:400, 620:910] = (120, 210, 250)     # mantle (top-right)
    arr[620:880, 110:400] = (250, 220, 110)     # wake (bottom-left)
    arr[610:900, 610:900] = (180, 190, 220)     # vapor (bottom-right)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=6)
    raw = buf.getvalue()
    thick = base64.b64encode(thickness_field(arr[:512, 512:])).decode("ascii")
    base = {k: v[0] for k, v in vfx_materials.BOUNDS.items()}
    base.update(heading=0, reach=0.8, width=0.4, height=0.9, spread=0, x=0.0, z=0.0, bend=0.0, stagger=0.0)
    design = {
        "version": 1, "surface": "flow", "spatial": True,
        "frames": 30, "event": 10, "radius": 2.0, "seed": 17, "loop": False, "excludeParticles": False,
    }
    specs = [
        ("core", "apparition", 1, 0.9, "#66ccff", {**base, "mode": "apparition", "rig": "spirit", "start": 0, "end": 28,
                                                    "follow": {"axis": 0, "delay": 0.12, "sweep": 0.3, "roll": 0.2}}),
        ("mist", "vapor", 2, 0.7, "#99ddee", {**base, "mode": "vapor", "start": 4, "end": 30}),
        ("sparks", "spark", 4, 0.85, "#ffdd88", {**base, "mode": "spark", "rig": "dust", "start": 8, "end": 26}),
    ]
    parts = [vfx_design.part(*vfx_materials.MEDIA[mode][:1], "center", vfx_materials.MEDIA[mode][1], cnt, size=1, opacity=op, tint=tint)
             for _, mode, cnt, op, tint, _ in specs]
    graph = vfx_design.assemble(design, parts)
    for layer, (name, _, _, _, _, med) in zip(graph["layers"], specs, strict=True):
        layer["medium"] = med
        layer["name"] = layer["nodes"][0]["name"] = name
        layer["nodes"][0]["keys"]["opacity"] = vfx_materials.opacity_gate(med["start"], med["end"], layer["nodes"][0]["params"]["opacity"])
    graph["materialAtlas"] = {
        "layout": "material-grid-v1",
        "id": hashlib.sha256(raw).hexdigest(),
        "url": vfx_textures.PNG_DATA_URL + base64.b64encode(raw).decode("ascii"),
        "thickness": thick,
        "features": {"angle": 0.0, "elongation": 0.2, "mouth": 0.5},
    }
    return {"id": "surface_probe", "name": "SurfaceProbe", "kind": "flame", "color": "#66ccff", "graph": graph}


def verify(engine, folder, render_dir=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core_daemon import vfx_native

    scripts = []
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/vfx-designs.json"
    data = json.loads(fixture.read_text(encoding="utf8"))
    for name, key in (("fx", "campfire"), ("rain", "rain")):
        item = {**data["items"][key], "graph": data["designs"][key]}
        if name == "rain":
            # Exercise frame-dependent landing rows and inactive slots.
            for layer in item["graph"]["layers"]:
                layer["nodes"][0]["keys"]["count"] = [
                    dict(frame=0, value=24), dict(frame=15, value=64)
                ]
        with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, "unreal"))) as pack:
            fx = pack.namelist()[0].split("/")[0]
            pack.extractall(folder)
        (folder / (name + ".txt")).write_text(fx)
        scripts.append(folder / fx / "import_effect.py")
    # Also package and import a materialAtlas surface effect (+ Niagara surface import).
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(_synthetic_surface_item(), "unreal"))) as pack:
        sfx = pack.namelist()[0].split("/")[0]
        pack.extractall(folder)
    (folder / "surface.txt").write_text(sfx)
    scripts.append(folder / sfx / "import_effect.py")
    scripts.append(folder / sfx / "import_niagara.py")
    shutil.copytree(scripts[0].parent / "Plugins", folder / "Plugins")
    project = write_project(folder)
    subprocess.run(
        [
            str(engine / "Build/BatchFiles/Build.bat"),
            "FXProbeEditor",
            "Win64",
            "Development",
            f"-project={project}",
            "-NoHotReloadFromIDE",
            "-MaxParallelActions=2",
        ],
        check=True,
        cwd=folder,
    )
    probe = folder / "probe.py"
    shutil.copyfile(Path(__file__).with_name("verify_vfx_unreal_editor.py"), probe)
    scripts.append(probe)
    if render_dir:
        render_dir.mkdir(parents=True, exist_ok=False)
        render = folder / "render.py"
        shutil.copyfile(Path(__file__).with_name("verify_vfx_unreal_render.py"), render)
        scripts.append(render)
    for script in scripts:
        mode = ["-run=pythonscript", f"-script={script}", "-nullrhi", "-NoShaderCompile"]
        if render_dir and script == render:
            mode = [
                f"-ExecutePythonScript={script}",
                "-RenderOffscreen",
                "-NoScreenMessages",
                "-NoTextureStreaming",
                "-NoLoadStartupPackages",
                "-NoRestoreOpenAssetTabs",
            ]
        log = folder / (script.parent.name + "-" + script.stem + ".log")
        with log.open("wb") as stream:
            result = subprocess.run(
                [
                    str(engine / "Binaries/Win64/UnrealEditor-Cmd.exe"),
                    str(project),
                    *mode,
                    "-unattended",
                    "-nosound",
                    "-nop4",
                    "-nosplash",
                    "-NoLiveCoding",
                    "-DDC=InstalledNoZenLocalFallback",
                    "-NoZenServer",
                    "-stdout",
                    "-FullStdOutLogOutput",
                ],
                check=False,
                cwd=folder,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            print(log.read_text(encoding="utf8", errors="replace")[-10000:])
            result.check_returncode()
    report = folder / "verified.json"
    if render_dir:
        from PIL import Image, ImageChops

        images = []
        for name in ("front-f20", "oblique-f20", "oblique-f37", "tint-f37"):
            path = folder / (name + ".png")
            with Image.open(path) as frame:
                images.append(frame.convert("RGB"))
            shutil.copyfile(path, render_dir / path.name)
        for left, right in zip(images, images[1:]):
            change = ImageChops.difference(left, right).convert("L")
            assert sum(change.histogram()[16:]) > 1000, "Expected motion or tint change"
        # Ray-marched flames and materialAtlas surface shaders must compile cleanly without errors.
        for log in folder.glob("*.log"):
            for line in log.read_text(encoding="utf8", errors="replace").splitlines():
                assert not ("M_Volume" in line and "rror" in line), line
                assert not ("M_Surface" in line and "rror" in line), line
        for name in ("volume-eye-f20", "volume-high-f20", "volume-top-f20", "surface-f0", "surface-hit", "surface-low"):
            path = folder / (name + ".png")
            if path.is_file():
                with Image.open(path) as frame:
                    assert frame.convert("L").getbbox(), "Empty capture " + name
                shutil.copyfile(path, render_dir / path.name)
        shutil.copyfile(report, render_dir / report.name)
    print(report.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="UE 5.8 installation")
    parser.add_argument("--render-dir", type=Path)
    parser.add_argument("--project-dir", type=Path)
    args = parser.parse_args()
    if args.project_dir:
        args.project_dir.mkdir(parents=True, exist_ok=False)
        verify(args.engine.resolve() / "Engine", args.project_dir.resolve(), args.render_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="AssetStudioFX_") as tmp:
            verify(args.engine.resolve() / "Engine", Path(tmp), args.render_dir)
