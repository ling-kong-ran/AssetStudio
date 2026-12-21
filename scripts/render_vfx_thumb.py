#!/usr/bin/env python3
"""Renders the thumbnail of a VFX preset from its design with the real workshop renderer, headless.

    python scripts/render_vfx_thumb.py design.json --color '#52f5c0' --out thumb.png [--pack content]

A 2 by 2 strip of four moments at a three-quarter view: for a loop at 12, 38, 62 and 88 percent of its length, for a
one-shot after the hit at 2 frames, and 25, 50 and 80 percent of the way to the end. The picture is drawn by
private/tools/vfx_verify/workshop/parity.mjs, from the closed repository (src/sceneEffect.ts -> createDesignView, the workshop's linear viewport mode, on
SwiftShader), so it needs node with esbuild and playwright, a Chromium, and a display: it starts itself under
`xvfb-run -a` when that is installed (a DISPLAY that is set may be a dead one). parity.mjs finds the headless shell in ~/.cache/ms-playwright; point
CHROMIUM at a browser build when it is somewhere else. A design that draws a gas volume from the content pack needs --pack; the
volumes are served to the renderer from there. Docs: docs/PRESET_DELIVERY.md.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARITY = ROOT / "private" / "tools" / "vfx_verify" / "workshop" / "parity.mjs"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIMIT = 2 << 20  # the cloud's thumbnail limit


def moments(design: dict) -> list[int]:
    frames, event = design["frames"], design.get("event")
    if design["loop"] or event is None:
        return [round(frames * f) for f in (0.12, 0.38, 0.62, 0.88)]
    end = frames - event
    return [min(frames - 1, event + 2)] + [round(event + end * f) for f in (0.25, 0.5, 0.8)]


def _volumes_dir(graph: dict, pack: Path | None, scratch: Path) -> Path | None:
    """A folder in the layout of public/vfx/volume with the pack's volumes added, when the design needs any."""
    from core_daemon import vfx_library, vfx_volume

    extra = [n for n in vfx_library.facts(graph)["volumes"] if n not in vfx_volume.bundled()]
    if not extra:
        return None
    if pack is None:
        raise SystemExit(f"the design draws {extra}: give --pack <content pack> so the volumes can be loaded")
    folder = scratch / "volumes"
    shutil.copytree(vfx_volume.ROOT, folder)
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in extra:
        asset = pack / "vfx_volume" / name
        meta = json.loads((asset / "meta.json").read_text(encoding="utf-8"))["meta"]
        shutil.copy(asset / "payload.png", folder / f"{name}.png")
        doc["volumes"][name] = {"file": f"{name}.png", **meta}
    (folder / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


def render(graph: dict, color: str, out: Path, *, pack: Path | None = None, size: int = 256) -> bytes:
    """Writes the 2 by 2 thumbnail (2*size square) to `out` and returns its bytes."""
    from PIL import Image

    design = graph["design"]
    frames = moments(design)
    radius = float(design["radius"])
    spec = {
        "cameras": {"view": [30, 38]},
        "azimuth": 38,
        "fov": 40,
        "cases": {
            "thumb": {
                "item": {"id": "thumb", "name": "thumb", "kind": "rune", "color": color, "graph": graph},
                "frames": frames,
                "target": [0, radius * 0.5, 0],
                "distance": radius * 3.6 + 2.5,
                "props": [],
                "all": True,
            }
        },
    }
    with tempfile.TemporaryDirectory(prefix="as-thumb-") as tmp:
        scratch = Path(tmp)
        (scratch / "cases.json").write_text(json.dumps(spec), encoding="utf-8")
        command = ["node", str(PARITY), f"--size={size}",
                   f"--out={scratch / 'out'}", f"--cases={scratch / 'cases.json'}", "--mode=linear"]
        volumes = _volumes_dir(graph, pack, scratch)
        if volumes:
            command.append(f"--volumes={volumes}")
        if shutil.which("xvfb-run"):
            command = ["xvfb-run", "-a", *command]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise SystemExit(f"the renderer failed:\n{done.stdout}\n{done.stderr}")
        sheet = Image.new("RGB", (2 * size, 2 * size))
        for index, frame in enumerate(frames):
            shot = Image.open(scratch / "out" / f"thumb_f{frame}_view.png").convert("RGB")
            sheet.paste(shot, ((index % 2) * size, (index // 2) * size))
    data = io.BytesIO()
    sheet.save(data, "PNG", optimize=True)
    body = data.getvalue()
    if len(body) > LIMIT:
        data = io.BytesIO()
        sheet.quantize(256).save(data, "PNG", optimize=True)
        body = data.getvalue()
    if len(body) > LIMIT:
        raise SystemExit(f"the thumbnail is {len(body)} bytes, over the {LIMIT} byte limit")
    out.write_bytes(body)
    return body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("design", type=Path, help="design.json (a layered design, textures inline as data URLs), or a payload.zip")
    ap.add_argument("--color", required=True, help="the item colour, #rrggbb")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, help="content pack, for the volumes the design draws")
    ap.add_argument("--size", type=int, default=256, help="each of the four pictures, in pixels")
    args = ap.parse_args(argv)
    from core_daemon import vfx_library

    graph = vfx_library.parse_payload(args.design.read_bytes())
    body = render(graph, args.color, args.out, pack=args.pack, size=args.size)
    print(f"{args.out}  {len(body)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
