"""Bake lit flipbooks (six-way light, emission, motion) of the rise and blast gas.

Run python scripts/build_vfx_flipbook.py [rise|blast] [--evidence]. Writes
public/vfx/lit/<name>_a.png, _b.png, _m.png and <name>.json. With --evidence
it also renders the volume directly under oblique lights and from every
second frame, and writes the comparisons to docs/vfx-evidence/lit-flipbook.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_daemon import vfx_flipbook as fb  # noqa: E402
from scripts.build_vfx_volume import solve  # noqa: E402

OUT = ROOT / "public/vfx/lit"
EVIDENCE = ROOT / "docs/vfx-evidence/lit-flipbook"
FPS = 30
OBLIQUE = {"key": (0.6, 0.6, 0.5), "rim": (-0.5, 0.3, -0.8)}
VIEW = dict(toward=(0.6, 0.6, 0.5), ambient=(0.25, 0.25, 0.25))


def bake(name):
    start = time.time()
    frames = list(solve(name == "blast", motion=True))
    solved = time.time() - start
    rendered = [fb.render(soot, heat, move) for heat, soot, move in frames]
    height = frames[0][1].shape[1]
    bounds = {"min": [0, 0, 0], "max": [64, height, 64], "unit": "cell"}
    a, b, m, meta = fb.pack(rendered, fps=FPS, loop=name == "rise", bounds=bounds)
    OUT.mkdir(parents=True, exist_ok=True)
    meta["textures"] = {}
    for key, atlas in zip("abm", (a, b, m)):
        path = OUT / f"{name}_{key}.png"
        Image.fromarray(atlas).save(path, compress_level=9)
        meta["textures"][key] = path.name
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
    took = time.time() - start
    sizes = {p.name: p.stat().st_size for p in sorted(OUT.glob(name + "*"))}
    print(name, f"solve {solved:.0f}s, total {took:.0f}s", sizes, flush=True)
    return frames, (a, b, m, meta), {"solve": solved, "total": took, "bytes": sizes}


def direct(args):
    heat, soot = args
    return fb.render(soot, heat, lights=list(OBLIQUE.values()))


def show(x):
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype("uint8")


def over(light, alpha, ground=0.12):
    return alpha * light + (1 - alpha) * ground


def grid(tiles, labels, rows_text):
    rows, cols = len(tiles), len(tiles[0])
    h, w = tiles[0][0].shape[:2]
    pad = 18
    sheet = Image.new("RGB", (cols * w + 90, rows * h + pad), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for c, text in enumerate(labels):
        draw.text((90 + c * w + 4, 3), text, fill=(230, 230, 230))
    for r, row in enumerate(tiles):
        draw.text((4, pad + r * h + 4), rows_text[r], fill=(230, 230, 230))
        for c, tile in enumerate(row):
            if tile.ndim == 2:
                tile = np.repeat(tile[..., None], 3, -1)
            sheet.paste(Image.fromarray(tile[..., :3]), (90 + c * w, pad + r * h))
    return sheet


def cell(atlas, meta, i):
    cw, ch = meta["cell"]
    y, x = (i // meta["columns"]) * ch, (i % meta["columns"]) * cw
    return atlas[y : y + ch, x : x + cw]


def relight(name, frames, book):
    a, b, m, meta = book
    with ProcessPoolExecutor(8) as pool:
        truth = list(pool.map(direct, [(heat, soot) for heat, soot, _ in frames]))
    stats = {}
    shown = (4, 14, 26) if name == "blast" else (0, 10, 20)
    tiles, rows = [], []
    for k, (label, toward) in enumerate(OBLIQUE.items()):
        errors, flat, weighted, best = [], [], [], []
        for i, t in enumerate(truth):
            ta, tb = (cell(x, meta, i)[..., :3] / 255 for x in (a, b))
            recon = fb.six_way(ta, tb, toward)
            visible = t["alpha"] > 0.05
            if not visible.any():
                continue
            diff = np.abs(recon - t["light"][k])
            errors.append(diff[visible].mean())
            weighted.append((diff * t["alpha"]).sum() / t["alpha"].sum())
            ambient = (ta.sum(-1) + tb.sum(-1)) / 6
            flat.append(np.abs(ambient - t["light"][k])[visible].mean())
            # Floor for any per-frame linear mix of the six maps plus a constant.
            basis = np.column_stack([ta[visible], tb[visible], np.ones(visible.sum())])
            fit = np.linalg.lstsq(basis, t["light"][k][visible], rcond=None)[0]
            best.append(np.abs(basis @ fit - t["light"][k][visible]).mean())
            if i in shown:
                alpha = t["alpha"]
                tiles.append(
                    [
                        show(over(t["light"][k], alpha)),
                        show(over(recon, alpha)),
                        (np.minimum(1, 4 * diff * (alpha > 0.02)) * 255).astype("uint8"),
                    ]
                )
                rows.append(f"{label} f{i}")
        stats[label] = {
            "toward": list(np.round(np.array(toward) / np.linalg.norm(toward), 4)),
            "frames": len(errors),
            "maeVisible": round(float(np.mean(errors)), 4),
            "maeVisibleWorstFrame": round(float(np.max(errors)), 4),
            "maeAlphaWeighted": round(float(np.mean(weighted)), 4),
            "meanLight": round(
                float(np.mean([t["light"][k][t["alpha"] > 0.05].mean() for t in truth if (t["alpha"] > 0.05).any()])), 4
            ),
            "maeIfUnlit": round(float(np.mean(flat)), 4),
            "maeBestLinearFit": round(float(np.mean(best)), 4),
        }
    grid(tiles, ["direct", "six-way", "|diff| x4"], rows).save(
        EVIDENCE / f"{name}_relight.png", optimize=True
    )
    return stats


def psnr(x, y, mask=None):
    d = (np.clip(x, 0, 1) - np.clip(y, 0, 1)) ** 2
    if mask is not None:
        d = d[mask]
    return 10 * np.log10(1 / max(d.mean(), 1e-12))


def interpolate(name, frames, book):
    a, b, m, meta = book
    loop = meta["loop"]
    pairs = len(frames) // 2
    half = []
    for j in range(pairs):
        heat, soot, move = frames[2 * j]
        half.append(fb.render(soot, heat, move + frames[2 * j + 1][2]))
    hb = fb.pack(half, fps=FPS / 2, loop=loop)
    raw = fb.pack(half, fps=FPS / 2, loop=loop, confirm=False)
    scores = {k: [] for k in ("motion", "fade", "motionRaw", "motionVisible", "fadeVisible", "motionRawVisible")}
    tiles, rows = [], []
    for j in range(pairs if loop else pairs - 1):
        truth = fb.shade(a, b, m, meta, (2 * j + 1) / FPS, **VIEW)
        time = (j + 0.5) / (FPS / 2)
        guesses = {
            "motion": fb.shade(*hb, time, **VIEW),
            "fade": fb.shade(*hb, time, motion=False, **VIEW),
            "motionRaw": fb.shade(*raw, time, **VIEW),
        }
        mask = (truth[..., 3] > 0.02) | (guesses["fade"][..., 3] > 0.02)
        for k, g in guesses.items():
            scores[k].append(psnr(g, truth))
            scores[k + "Visible"].append(psnr(g, truth, mask))
        if j in (3, 8):
            tiles.append(
                [show(x[..., :3] + 0.12 * (1 - x[..., 3:])) for x in (truth, guesses["motion"], guesses["fade"])]
                + [
                    (np.minimum(1, 4 * np.abs(guesses[k] - truth).max(-1)) * 255).astype("uint8")
                    for k in ("motion", "fade")
                ]
            )
            rows.append(f"frame {2 * j + 1}")
    grid(
        tiles, ["true frame", "motion t=.5", "cross-fade", "|err| x4 mv", "|err| x4 fade"], rows
    ).save(EVIDENCE / f"{name}_interpolate.png", optimize=True)
    return {
        "skippedFrames": len(scores["motion"]),
        "mvScaleHalfRate": hb[3]["mvScale"],
        **{f"psnr_{k}": round(float(np.mean(v)), 2) for k, v in scores.items()},
        "framesWhereMotionWins": int(np.sum(np.array(scores["motion"]) > np.array(scores["fade"]))),
    }


def contact(name, book):
    a, b, m, meta = book
    shown = (4, 14, 26) if name == "blast" else (0, 10, 20)
    tiles = []
    for i in shown:
        ta, tb, tm = (cell(x, meta, i) for x in (a, b, m))
        motion = tm.copy()
        motion[..., 2] = 128
        tiles.append(
            [ta[..., c] for c in range(3)]
            + [tb[..., c] for c in range(3)]
            + [ta[..., 3], tb[..., 3], motion, tm[..., 2]]
        )
    labels = ["right", "top", "back", "left", "bottom", "front", "opacity", "emissive", "motion RG", "depth"]
    grid(tiles, labels, [f"frame {i}" for i in shown]).save(
        EVIDENCE / f"{name}_channels.png", optimize=True
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    evidence = "--evidence" in args
    names = [a for a in args if a != "--evidence"] or ["rise", "blast"]
    report = {}
    for name in names:
        if name not in ("rise", "blast"):
            raise SystemExit("Expected rise or blast")
        frames, book, timing = bake(name)
        if not evidence:
            continue
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        contact(name, book)
        report[name] = {
            "bake": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in timing.items()},
            "mvScale": book[3]["mvScale"],
            "emissiveScale": book[3]["emissiveScale"],
            "relight": relight(name, frames, book),
            "interpolate": interpolate(name, frames, book),
        }
        print(json.dumps(report[name], indent=1), flush=True)
    if evidence:
        path = EVIDENCE / "metrics.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **report}, indent=1) + "\n")
