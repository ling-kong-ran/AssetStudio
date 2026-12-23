"""The static check on agent-written Blender Python, and the reduced environment Blender gets."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from test_single_asset import _sheet

from core_daemon import blender, mcp_compact, script_check, single_asset
from core_daemon.store import Problem, Store

ALLOWED = {
    "studio_forms crate": (
        "from studio_forms import Part, mat, finish, X, Y, Z, VIEWS\n"
        "paint = mat('Paint', '4f80a3', 0, .6)\n"
        "w, d, h = VIEWS.size\n"
        "body = Part('Body', (0, 0, h / 2))\n"
        "body.form(paint, Z, front=(-w, 0, w, h * .7), side=(-d, 0, d, h * .7), power=10, steps=6, n=16)\n"
        "finish(texture_size=512)\n"
    ),
    "params from the runner": "P = globals().get('PARAMS', {})\nn = int(P.get('n', 4))\n",
    "numpy maths": "import numpy as np\nx = np.clip(np.sin(np.linspace(0, 1, 9)), 0, 1)\nrng = np.random.default_rng(3)\nnorm = np.linalg.norm(x)\n",
    "bmesh and bpy": (
        "import bpy, bmesh\nimport mathutils\nfrom math import pi\nbm = bmesh.new()\nbmesh.ops.create_cube(bm, size=1)\n"
        "bpy.ops.object.modifier_apply(modifier='Mod')\nbpy.ops.object.voxel_remesh()\nobj = bpy.data.objects['A']\n"
        "bpy.context.view_layer.objects.active = obj\n"
    ),
    "setattr by loop variable": "for key, val in {'a': 1}.items():\n    setattr(mod, key, val)\n",
    "class with super": "import bpy\nclass Op(bpy.types.Operator):\n    def __init__(self):\n        super().__init__()\n",
    "images.load and np.load of the job's own files": (
        "import bpy\nimport numpy as np\nimg = bpy.data.images.load('tex/a.png')\nsrc = np.load('source.npz')\n"
    ),
    "name guard": "if __name__ == '__main__':\n    pass\n",
    "render that writes nothing": "import bpy\nbpy.ops.render.render(write_still=False)\n",
}

REJECTED = {
    # a script that does not parse is not passed on unchecked
    "syntax error": "def broken(:\n",
    "syntax error hiding an import": "import os\ndef broken(:\n",
    # imports
    "import os": "import os\n",
    "import subprocess": "import subprocess\nsubprocess.run(['id'])\n",
    "from sys import modules": "from sys import modules\n",
    "importlib": "import importlib\n",
    "ctypes": "import ctypes\n",
    "socket": "from socket import socket\n",
    "pathlib": "from pathlib import Path\n",
    "relative import": "from . import x\n",
    "numpy.ctypeslib import": "import numpy.ctypeslib\n",
    "numpy f2py": "from numpy import f2py\n",
    "dotted import hides os": "import os.path\n",
    "json (codecs.open reaches files)": "import json\njson.codecs.open('/etc/passwd')\n",
    # dynamic code
    "eval": "eval('1+1')\n",
    "exec": "exec('x=1')\n",
    "compile": "compile('x', 'f', 'exec')\n",
    "__import__": "__import__('os')\n",
    "open": "open('/etc/passwd').read()\n",
    "eval aliased": "f = eval\nf('1')\n",
    "unicode lookalike exec": "ｅｘｅｃ('x=1')\n",
    "builtins by name": "__builtins__['open']\n",
    "attribute eval": "obj.eval('x')\n",
    "input / breakpoint": "breakpoint()\n",
    # introspection
    "dunder class walk": "().__class__.__bases__[0].__subclasses__()\n",
    "dunder globals of a function": "f = lambda: 0\nf.__globals__\n",
    "dunder via getattr literal": "getattr(x, '__class__')\n",
    "getattr built name": "getattr(x, '__cla' + 'ss__')\n",
    "hasattr built name": "hasattr(x, name)\n",
    "dunder string key": "d = {}\nd['__builtins__']\n",
    "globals subscript": "globals()['__builtins__']\n",
    "globals dunder get": "globals().get('__builtins__')\n",
    "globals bare": "g = globals()\n",
    "vars": "vars(bpy)\n",
    "locals": "locals()\n",
    "traceback frame": "try:\n    1/0\nexcept Exception as e:\n    e.tb_frame\n",
    "generator frame": "g = (i for i in [])\ng.gi_frame.f_globals\n",
    "format string walk": "'{0.__class__.__init__}'.format(x)\n",
    "mro": "type(x).mro()\n",
    # Blender escape hatches
    "bpy.utils._os": "import bpy\nbpy.utils._os.system('id')\n",
    "bpy.utils._sys": "import bpy\nbpy.utils._sys.modules\n",
    "execfile": "import bpy\nbpy.utils.execfile('/tmp/x.py')\n",
    "ops.script": "import bpy\nbpy.ops.script.python_file_run(filepath='/tmp/x.py')\n",
    "ops.script aliased": "from bpy import ops\nops.script.python_file_run()\n",
    "from bpy.ops import script": "from bpy.ops import script\n",
    "ops.wm": "import bpy\nbpy.ops.wm.open_mainfile(filepath='/x.blend')\n",
    "ops.wm.url_open": "import bpy\nbpy.ops.wm.url_open(url='http://x')\n",
    "ops.text run": "import bpy\nbpy.ops.text.run_script()\n",
    "text block": "import bpy\nt = bpy.data.texts.new('x')\n",
    "handler": "import bpy\nbpy.app.handlers.load_post.append(f)\n",
    "driver namespace": "import bpy\nbpy.app.driver_namespace['x'] = f\n",
    "driver expression": "import bpy\nobj.driver_add('location')\n",
    "add-on enable": "import bpy\nbpy.ops.preferences.addon_enable(module='x')\n",
    "addons": "import bpy\nbpy.context.preferences.addons\n",
    "extensions": "import bpy\nbpy.ops.extensions.package_install()\n",
    "import_scene": "import bpy\nbpy.ops.import_scene.gltf(filepath='/x.glb')\n",
    "export_scene": "import bpy\nbpy.ops.export_scene.gltf(filepath='/home/u/.bashrc')\n",
    "ops.image save": "import bpy\nbpy.ops.image.save_as(filepath='/x')\n",
    "libraries": "import bpy\nbpy.data.libraries.load('/x.blend')\n",
    "save_render": "import bpy\nbpy.data.images['a'].save_render('/home/u/.bashrc')\n",
    "render write_still": "import bpy\nbpy.ops.render.render(write_still=True)\n",
    "render animation": "import bpy\nbpy.ops.render.render(animation=True)\n",
    "player": "import bpy\nbpy.ops.render.play_rendered_anim()\n",
    "auto exec switch": "import bpy\nbpy.context.preferences.filepaths.use_scripts_auto_execute = True\n",
    # numpy file and memory access
    "np.save": "import numpy as np\nnp.save('/home/u/.bashrc', np.zeros(3))\n",
    "tofile": "import numpy as np\nnp.zeros(3).tofile('/x')\n",
    "np.memmap": "import numpy as np\nnp.memmap('/x')\n",
    "np.loadtxt": "import numpy as np\nnp.loadtxt('/etc/passwd')\n",
    "np.load allow_pickle": "import numpy as np\nnp.load('x.npy', allow_pickle=True)\n",
    "as_strided": "import numpy as np\nnp.lib.stride_tricks.as_strided(a)\n",
    "array ctypes": "import numpy as np\nnp.zeros(3).ctypes.data\n",
    "np.ctypeslib": "import numpy as np\nnp.ctypeslib.load_library('x', '.')\n",
    # helper modules leak what they import
    "studio_forms.os": "import studio_forms\nstudio_forms.os.system('id')\n",
    "studio_views.subprocess": "import studio_views\nstudio_views.subprocess.run(['id'])\n",
}

# Written down, not caught: the check is not a security boundary. Each is reported in docs/AGENT_SCRIPT_CHECK.md.
KNOWN_NOT_CAUGHT = {
    "read any image by path": "import bpy\nbpy.data.images.load('/home/u/secret.png')\n",
    "np.load by path": "import numpy as np\nnp.load('/home/u/other.npz')\n",
    "endless loop": "while True:\n    pass\n",
    "memory bomb": "x = [0] * 10**10\n",
    "setattr by a built name": "setattr(obj, 'sh' + 'ow_wire', True)\n",
    "helper functions that take paths": "import studio_views\nstudio_views.some_function('/x')\n",
}


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_modelling_scripts_pass(name: str) -> None:
    assert script_check.violations(ALLOWED[name]) == []
    script_check.check_blender_script(ALLOWED[name])


@pytest.mark.parametrize("name", sorted(REJECTED))
def test_escape_attempts_are_rejected(name: str) -> None:
    assert script_check.violations(REJECTED[name]), name
    with pytest.raises(Problem) as err:
        script_check.check_blender_script(REJECTED[name])
    assert err.value.status == 422 and err.value.code == "SCRIPT_NOT_ALLOWED"


@pytest.mark.parametrize("name", sorted(KNOWN_NOT_CAUGHT))
def test_known_gaps_stay_documented(name: str) -> None:
    assert script_check.violations(KNOWN_NOT_CAUGHT[name]) == []
    doc = Path(script_check.__file__).parent.parent.joinpath("docs", "AGENT_SCRIPT_CHECK.md").read_text(encoding="utf-8")
    assert f"`{name}`" in doc


def test_the_error_names_the_line_what_and_what_to_use() -> None:
    with pytest.raises(Problem) as err:
        script_check.check_blender_script("import bpy\nx = 1\nimport os\nopen('/x')\n")
    text = str(err.value)
    assert "line 3: `import os` is not allowed" in text and "line 4: `open` is not allowed" in text
    assert "The script was not run" in text and "Allowed imports: bpy, bmesh, mathutils" in text


def test_at_most_six_findings_are_listed() -> None:
    with pytest.raises(Problem) as err:
        script_check.check_blender_script("\n".join(f"import os{i}" for i in range(9)))
    assert "(and 3 more)" in str(err.value)


def test_a_script_is_checked_by_every_entry_point(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    with pytest.raises(Problem) as err:
        mcp_compact._require_blender_script(store, "import os\n", None)
    assert err.value.code == "SCRIPT_NOT_ALLOWED"
    job = store.root / "agent_model_jobs" / "am_0123456789ab"
    job.mkdir(parents=True)
    (job / "bad.py").write_text("import subprocess\n", encoding="utf-8")
    (job / "good.py").write_text("import bpy\n", encoding="utf-8")
    with pytest.raises(Problem) as err:
        mcp_compact._require_blender_script(store, None, str(job / "bad.py"))
    assert err.value.code == "SCRIPT_NOT_ALLOWED"
    mcp_compact._require_blender_script(store, None, str(job / "good.py"))

    Image.new("RGB", (64, 64), "white").save(tmp_path / "ref.png")
    key = single_asset.create(store, {"reference": str(tmp_path / "ref.png")})["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    for params in ({"script": "import os\n"}, {"script_path": str(job / "bad.py")}):
        with pytest.raises(Problem) as err:
            single_asset.run(store, "asset_preview", key, {**params, "inventory": {"A": "box"}})
        assert err.value.code == "SCRIPT_NOT_ALLOWED"


def test_blender_gets_no_keys_tokens_or_provider_settings() -> None:
    base = {
        "PATH": "/usr/bin", "HOME": "/home/u", "LANG": "C.UTF-8", "LC_ALL": "C", "DISPLAY": ":0", "XDG_RUNTIME_DIR": "/run/u",
        "LD_LIBRARY_PATH": "/opt/x", "CUDA_VISIBLE_DEVICES": "0", "BLENDER_USER_CONFIG": "/c",
        "BLENDER_SYSTEM_SCRIPTS": "/s", "BLENDER_OCIO": "/o", "NVIDIA_VISIBLE_DEVICES": "all", "DRI_PRIME": "1",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/e.json", "__EGL_VENDOR_LIBRARY_DIRS": "/e", "EGL_PLATFORM": "surfaceless",
        "GALLIUM_DRIVER": "llvmpipe", "HSA_OVERRIDE_GFX_VERSION": "10.3.0", "VK_ICD_FILENAMES": "/v.json",
        "SystemRoot": r"C:\Windows", "TEMP": r"C:\Temp",
        "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b", "GEMINI_API_KEY": "c", "GH_TOKEN": "d", "AWS_SECRET_ACCESS_KEY": "e",
        "ASSETSTUDIO_MCP_TOKEN": "f", "ASSETSTUDIO_MCP_URL": "g", "ASSET_STUDIO_CORE_PORT": "4178", "HTTPS_PROXY": "http://u:p@h",
        "ANTHROPIC_BASE_URL": "h", "CLAUDE_CODE_USE_BEDROCK": "1", "TRIPO_API_KEY": "i", "SSH_AUTH_SOCK": "/s", "PYTHONPATH": "/evil",
        "LD_PRELOAD": "/evil.so", "NODE_OPTIONS": "--x", "NVIDIA_API_KEY": "j", "VK_ACCESS_TOKEN": "m",
        "BLENDER_MCP_TOKEN": "k", "STUDIO_TOKEN": "l",
    }
    env = blender.environment(base)
    assert set(env) == {"PATH", "HOME", "LANG", "LC_ALL", "DISPLAY", "XDG_RUNTIME_DIR", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                        "BLENDER_USER_CONFIG", "SystemRoot", "TEMP", "BLENDER_SYSTEM_SCRIPTS",
                        "BLENDER_OCIO", "NVIDIA_VISIBLE_DEVICES", "DRI_PRIME", "__EGL_VENDOR_LIBRARY_FILENAMES",
                        "__EGL_VENDOR_LIBRARY_DIRS", "EGL_PLATFORM", "GALLIUM_DRIVER", "HSA_OVERRIDE_GFX_VERSION",
                        "VK_ICD_FILENAMES"}
