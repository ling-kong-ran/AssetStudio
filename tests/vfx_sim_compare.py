"""Compare a GPU lit-flipbook bake with the NumPy reference bake of the same volumes.

python tests/vfx_sim_compare.py OUT_DIR [--json RESULT.json]

OUT_DIR is a tools/vfx_sim/run.mjs output made with --bake-volumes (the
bake input of every frame as bake/vol_NNNN.f32, float32 [z][y][x][soot,
heat, displacement x, displacement y]). Each frame goes through
core_daemon/vfx_flipbook.render and pack exactly as scripts/build_vfx_flipbook.py
does, and the result is compared byte for byte with the GPU atlases and
sidecar. Prints per-channel mean and max differences in 0..255 levels.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_daemon import vfx_flipbook as fb  # noqa: E402

SIDE_KEYS = ["format", "version", "columns", "rows", "frames", "fps", "loop", "cell", "colorSpace",
             "channels", "order", "uv", "camera", "lighting", "motionConfirmed"]


def load(out):
    report = json.loads((out / "report.json").read_text())
    meta = report["sidecar"]
    nx, ny, nz = report["grid"]
    volumes = []
    for i in range(meta["frames"]):
        raw = np.fromfile(out / "bake" / f"vol_{i:04d}.f32", "<f4").reshape(nz, ny, nx, 4)
        volumes.append(raw)
    gpu = {k: np.asarray(Image.open(out / meta["textures"][k]).convert("RGBA")) for k in "abm"}
    return report, meta, volumes, gpu


def reference(report, meta, volumes):
    frames = []
    for v in volumes:
        soot, heat = v[..., 0], v[..., 1]
        motion = np.stack([np.zeros_like(soot), v[..., 3], v[..., 2]])
        frames.append(fb.render(soot, heat, motion, scale=report["scale"]))
    bounds = meta["camera"]["bounds"]
    a, b, m, ref_meta = fb.pack(frames, fps=meta["fps"], loop=meta["loop"], bounds=bounds,
                                confirm=meta["motionConfirmed"])
    return {"a": a, "b": b, "m": m}, ref_meta, frames


def compare(gpu, ref):
    alpha = np.maximum(gpu["a"][..., 3], ref["a"][..., 3])
    visible = alpha > 0
    names = {k: v for k, v in fb.CHANNELS.items()}
    rows = {}
    for key in "abm":
        diff = np.abs(gpu[key].astype(int) - ref[key].astype(int))
        for c, name in enumerate(names[key]):
            d = diff[..., c]
            rows[f"{key}.{name}"] = {
                "mean": float(d.mean()),
                "max": int(d.max()),
                "meanVisible": float(d[visible].mean()) if visible.any() else 0.0,
                "maxVisible": int(d[visible].max()) if visible.any() else 0,
                "over2Visible": float((d[visible] > 2).mean()) if visible.any() else 0.0,
            }
    return rows


def check_sidecar(meta, ref_meta):
    problems = []
    for key in SIDE_KEYS + ["mvScale", "emissiveScale"]:
        if key not in meta:
            problems.append(f"missing {key}")
    for key in SIDE_KEYS:
        if key in meta and json.loads(json.dumps(ref_meta[key])) != meta[key]:
            problems.append(f"{key}: gpu {meta[key]!r} vs numpy {ref_meta[key]!r}")
    for key in ("mvScale", "emissiveScale"):
        if not np.isclose(meta[key], ref_meta[key], rtol=0.02):
            problems.append(f"{key}: gpu {meta[key]} vs numpy {ref_meta[key]}")
    for key, name in meta.get("textures", {}).items():
        if key not in "abm" or not name.endswith(f"_{key}.png"):
            problems.append(f"textures.{key} = {name}")
    return problems


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    out = Path(args[0])
    report, meta, volumes, gpu = load(out)
    ref, ref_meta, _ = reference(report, meta, volumes)
    rows = compare(gpu, ref)
    problems = check_sidecar(meta, ref_meta)
    print(f"{out}: {meta['frames']} frames, cell {meta['cell']}, mvScale gpu {meta['mvScale']} / numpy {ref_meta['mvScale']},"
          f" emissiveScale gpu {meta['emissiveScale']} / numpy {ref_meta['emissiveScale']}")
    print(f"{'channel':18} {'mean':>7} {'max':>4} {'mean vis':>9} {'max vis':>8} {'>2 vis':>7}")
    for name, r in rows.items():
        print(f"{name:18} {r['mean']:7.3f} {r['max']:4d} {r['meanVisible']:9.3f} {r['maxVisible']:8d} {r['over2Visible']:7.2%}")
    print("sidecar:", "ok" if not problems else "; ".join(problems))
    if "--json" in args:
        Path(args[args.index("--json") + 1]).write_text(json.dumps({"channels": rows, "sidecar": problems,
            "mvScale": [meta["mvScale"], ref_meta["mvScale"]], "emissiveScale": [meta["emissiveScale"], ref_meta["emissiveScale"]]}, indent=1))
    worst = max(r["meanVisible"] for r in rows.values())
    sys.exit(0 if not problems and worst < 2 else 1)


if __name__ == "__main__":
    main()
