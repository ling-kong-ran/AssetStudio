"""All pages on one sheet, pressed by a program of the package."""

import subprocess
from pathlib import Path

import bpy
import numpy as np

SIDE = 64


def pixels(path):
    picture = bpy.data.images.load(path)
    picture.scale(SIDE, SIDE)
    return np.array(picture.pixels[:]).reshape(SIDE, SIDE, 4)


def run(values, files, out):
    names = {entry["id"]: entry["name"] for entry in values["entries"]}
    pages = [{"id": key, "name": names[key], "picture": path, "remark": None} for key, path in zip(values["made"], files["pages"]) if path]
    subprocess.run([str(Path(files["press"], "press")), *(page["picture"] for page in pages)], check=True, cwd=out)
    count = int(Path(out, "pressed.txt").read_text())
    back = [files["back"]] if isinstance(files["back"], str) else files["back"]  # one picture, or an empty list
    row = [pixels(path) for path in (files["cover"], *(page["picture"] for page in pages), *back)]
    sheet = bpy.data.images.new("sheet", SIDE * len(row), SIDE)
    sheet.pixels = np.concatenate(row, axis=1).ravel()
    sheet.filepath_raw, sheet.file_format = str(Path(out, "sheet.png")), "PNG"
    sheet.save()
    return {"sheet": "sheet.png", "pages": pages, "table": {"pages": count, "even": count % 2 == 0},
            "remarks": [{"key": one["key"], "note": one["error"]} for one in values["failed"]]}
