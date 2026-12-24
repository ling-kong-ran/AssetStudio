"""All pages on one sheet, pressed by a program of the package."""

import subprocess
from pathlib import Path

import bpy


def run(values, files, out):
    subprocess.run([str(Path(files["press"], "press")), *map(str, files["pages"])], check=True, cwd=out)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    raise NotImplementedError("the tests give the result of this step")
