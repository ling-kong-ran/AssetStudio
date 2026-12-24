"""A picture with a border."""

from pathlib import Path

from PIL import Image, ImageOps


def run(values, files, out):
    with Image.open(files["picture"]) as picture:
        ImageOps.expand(picture.convert("RGB"), 4, values["ink"]).save(Path(out, "page.png"))
    return {"picture": {"type": "picture", "path": "page.png"}}
