"""Native runtime contracts and opt-in engine checks.

Set ASSETSTUDIO_VFX_CHECK to godot, builtin, urp or all, then run
python -m pytest -s tests/backend/test_vfx_runtime_controls.py
Unity uses a graphics device for the camera readback tests. All projects are temporary.
"""

import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from vfx_designs import form
from core_daemon import editors, vfx_native
from core_daemon.publish import bridge_scripts

PROBES = Path(__file__).resolve().parents[1] / "vfx_engine"
CHECK = os.environ.get("ASSETSTUDIO_VFX_CHECK", "")


def _packages(target):
    item = form("portal", "portal")
    for variant in ("FLOW", "PLAIN"):
        if variant == "PLAIN":
            item["graph"]["design"].pop("surface", None)
            for layer in item["graph"]["layers"]:
                layer.pop("art", None)
        with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, target))) as archive:
            ident = next(
                p.split("/")[0]
                for p in archive.namelist()
                if p.endswith("/source.json")
            )
            yield variant, ident, archive


def test_both_unity_packages_preserve_their_materials():
    portable = (bridge_scripts() / "unity/AssetStudioVfx.shader").read_text(
        encoding="utf8"
    )
    for variant, ident, archive in _packages("unity"):
        shader = archive.read(f"{ident}/Flow.shader").decode()
        code = archive.read(f"{ident}/{ident}.cs").decode()
        layers = json.loads(archive.read(f"{ident}/motion.json"))["layers"]
        # Spatial flow: colour atlases, or real meshes for art layers (the portal's coil).
        assert any(layer.get("cells") or layer.get("mesh") for layer in layers) == (variant == "FLOW")
        for source in (shader, portable):
            assert '"RenderPipeline"="UniversalPipeline"' in source
            assert 'Name "AssetStudioBuiltIn"' in source
            assert source.count("#pragma fragment frag") == 2
        for prop in ("_Tile", "_FrameAlpha", "_Intensity", "_Tint"):
            assert prop in shader and prop in code
        assert (
            "Shader.Find(" not in code and "ShaderUtil.ShaderHasError(shader)" in code
        )
        assert "MaterialPropertyBlock" in code and "render.sharedMaterial=mat" in code
        assert all(
            signature in code
            for signature in ("AttachTo(", "Trigger()", "Play()", "Seek(", "TriggerHit(", "Cancel(", "Stop()", "SetQuality(", "ResetForPool()")
        )


def test_godot_packages_expose_instance_controls():
    for _, ident, archive in _packages("godot"):
        code = archive.read(f"{ident}/effect.gd").decode()
        for field in ("tint", "intensity", "duration"):
            assert f"var {field} " in code
        for method in ("attach_to", "play", "trigger", "trigger_hit", "cancel", "stop", "set_quality", "reset_for_pool", "seek_frame"):
            assert f"func {method}(" in code
        assert "BoneAttachment3D.new()" in code and "ShaderMaterial.new()" in code


def _run(args, log):
    with log.open("wb") as out:
        result = subprocess.run(
            args,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    text = log.read_text(encoding="utf8", errors="replace")
    assert result.returncode == 0, text[-3000:]
    assert "SCRIPT ERROR:" not in text and "Shader error" not in text, text[-3000:]
    return text


@pytest.mark.skipif(CHECK not in ("all", "godot"), reason="requires Godot 4")
def test_run_godot(tmp_path):
    (tmp_path / "project.godot").write_text(
        'config_version=5\n[application]\nconfig/name="VFX test"\n'
    )
    scenes = []
    for _, ident, archive in _packages("godot"):
        archive.extractall(tmp_path)
        scenes.append(f"res://{ident}/Effect.tscn")
    cmd = [editors.resolve_editor_path("godot"), "--headless", "--path", tmp_path]
    _run([*cmd, "--editor", "--import"], tmp_path / "import.log")
    text = _run(
        [
            *cmd,
            "--quit-after",
            "60",
            "--script",
            PROBES / "runtime_probe.gd",
            "--",
            *scenes,
        ],
        tmp_path / "runtime.log",
    )
    assert "VFX_RUNTIME_OK" in text, text
    print(text.strip())


@pytest.mark.skipif(CHECK not in ("all", "godot"), reason="requires Godot 4")
def test_run_godot_surface_mechanisms(tmp_path):
    """Run real Godot 4 headless probe on all 5 distinct materialAtlas mechanisms."""
    from test_vfx_track_b import _layer, _surface_item

    (tmp_path / "project.godot").write_text(
        'config_version=5\n[application]\nconfig/name="VFX Surface Test"\n'
    )
    items = [
        _surface_item([
            _layer("form0", "blade", "cut", rig="cleave", start=2, end=18),
            _layer("form1", "wake", "wake", start=4, end=22),
            _layer("form2", "sparks", "spark", rig="dust", count=4, start=6, end=20),
        ], event=8, loop=False, with_thickness=False),
        _surface_item([
            _layer("form0", "rupture", "fault", rig="split", front={"travel": 0.35, "uplift": 0.6, "heat": 0.25}, start=0, end=24),
            _layer("form1", "chunks", "spall", count=5, start=4, end=22, bind={"relation": "surface", "source": "form0"}),
            _layer("form2", "smoke", "vapor", count=2, start=6, end=24),
        ], event=6, loop=False, with_thickness=False),
        _surface_item([
            _layer("form0", "jet", "surge", start=0, end=24),
            _layer("form1", "crest", "crest", start=2, end=22),
            _layer("form2", "spray", "vapor", count=2, start=4, end=24),
        ], event=7, loop=False, with_thickness=False),
        _surface_item([
            _layer("form0", "ward", "seal", rig="ward", start=0, end=24),
            _layer("form1", "ground", "print", start=0, end=24),
            _layer("form2", "mist", "vapor", count=2, start=0, end=24),
        ], loop=True, with_thickness=False),
        _surface_item([
            _layer("form0", "telegraph", "draw", start=0, end=10),
            _layer("form1", "entity", "apparition", rig="wings", start=8, end=24, follow={"axis": 0, "delay": 0.14, "sweep": 0.3, "roll": 0.15}),
            _layer("form2", "embers", "spark", rig="feather", count=4, start=10, end=24),
        ], event=10, loop=False, with_thickness=True),
    ]
    scenes = []
    for item in items:
        with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, "godot"))) as archive:
            ident = next(p.split("/")[0] for p in archive.namelist() if p.endswith("/source.json"))
            archive.extractall(tmp_path)
            scenes.append(f"res://{ident}/Effect.tscn")
    cmd = [editors.resolve_editor_path("godot"), "--headless", "--path", tmp_path]
    _run([*cmd, "--editor", "--import"], tmp_path / "import.log")
    text = _run(
        [
            *cmd,
            "--quit-after",
            "90",
            "--script",
            PROBES / "runtime_probe.gd",
            "--",
            *scenes,
        ],
        tmp_path / "runtime_surface.log",
    )
    assert "VFX_RUNTIME_OK" in text, text
    print(text.strip())


@pytest.mark.parametrize("pipeline", ["builtin", "urp"])
def test_run_unity(tmp_path, pipeline):
    if CHECK not in ("all", pipeline):
        pytest.skip("requires Unity 6 and graphics device")
    editor = Path(editors.resolve_editor_path("unity"))
    project = tmp_path / "Project"
    assets = project / "Assets"
    for folder in (
        assets / "Editor",
        project / "Packages",
        project / "ProjectSettings",
    ):
        folder.mkdir(parents=True)
    deps = {
        f"com.unity.modules.{module}": "1.0.0"
        for module in ("physics", "particlesystem", "jsonserialize")
    }
    code = (PROBES / "RuntimeProbe.cs").read_text(encoding="utf8")
    if pipeline == "urp":
        packages = editor.parent / "Data/Resources/PackageManager/BuiltInPackages"
        urp = "com.unity.render-pipelines.universal"
        deps[urp] = json.loads(
            (packages / urp / "package.json").read_text(encoding="utf8")
        )["version"]
        code = "#define PROBE_URP\n" + code
    (project / "Packages/manifest.json").write_text(json.dumps({"dependencies": deps}))
    version = (
        subprocess.check_output(
            [editor, "-version"],
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        .decode()
        .strip()
    )
    (project / "ProjectSettings/ProjectVersion.txt").write_text(
        f"m_EditorVersion: {version}\n"
    )
    shutil.copyfile(
        bridge_scripts() / "unity/AssetStudioVfx.shader",
        assets / "AssetStudioVfx.shader",
    )
    for variant, ident, archive in _packages("unity"):
        archive.extractall(assets)
        code = code.replace(f"__{variant}__", ident)
    (assets / "Editor/RuntimeProbe.cs").write_text(code, encoding="utf8")
    text = _run(
        [
            editor,
            "-batchmode",
            "-projectPath",
            project,
            "-executeMethod",
            "RuntimeProbe.Run",
            "-logFile",
            "-",
        ],
        tmp_path / "unity.log",
    )
    assert "VFX_RUNTIME_OK" in text, text[-3000:]
    print(next(line for line in text.splitlines() if "VFX_RUNTIME_OK" in line))
