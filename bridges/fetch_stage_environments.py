r"""Fetch the CC0 Poly Haven skies of the director's showcase stages and pack them for the app.

For each stage that uses a photographed sky this script downloads the HDRI once (cached in
`.cache/polyhaven_hdri/`), turns it to the stage's yaw, measures the sun and writes into
`public/stage/<stage>/`:

  sky.jpg       the upper hemisphere (plus a few degrees below the horizon) as an 8-bit JPEG.
                Each channel stores v = ln(1 + x) / ln(1 + range) with x = radiance / skyScale (the sky
                median), so every stop of the 12-stop range gets the same precision and the runtime
                recovers linear HDR radiance with x = exp(v * ln(1 + range)) - 1. The sun is kept up
                to `range` times the sky median: brighter than anything else, so it blooms.
  lighting.json the measured sun (world direction, linear colour, irradiance in the sky's units,
                cone it was measured in and the sky level around it, which the runtime uses to
                cut the sun out of the image-based lighting so it is not counted twice), the sky
                encoding and the source credits.

Everything else about a stage (lights it adds, fog, bloom, exposure) is tuned in its module under
`src/stage/`.

Usage:
  .venv/bin/python bridges/fetch_stage_environments.py [--force] [--source <polyhaven id>] [stage ...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

USER_AGENT = "AssetStudio/1.0"
FILES_API = "https://api.polyhaven.com/files/{asset_id}"
INFO_API = "https://api.polyhaven.com/info/{asset_id}"

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "public" / "stage"
CACHE_DIR = REPO_ROOT / ".cache" / "polyhaven_hdri"

# yawDeg turns the panorama so the sun sits where the director cameras look (azimuth -130 deg,
# three.js convention: azimuth = atan2(z, x)). skyWidth is the packed panorama width.
STAGES: dict[str, dict] = {
    "saltlake": {
        "polyhavenId": "drackenstein_quarry_puresky",
        "resolution": "8k",
        "sunAzimuthDeg": -150.0,
        "skyWidth": 6144,
        "belowHorizonDeg": 3.0,
        "jpegQuality": 94,
    },
}

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.loads(res.read().decode("utf-8"))


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as res, open(tmp, "wb") as fh:
        while chunk := res.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)


def fetch_hdri(asset_id: str, resolution: str, force: bool) -> Path:
    dest = CACHE_DIR / f"{asset_id}_{resolution}.hdr"
    if dest.is_file() and not force:
        return dest
    files = _get_json(FILES_API.format(asset_id=asset_id))
    url = files["hdri"][resolution]["hdr"]["url"]
    print(f"  downloading {url}")
    _download(url, dest)
    return dest


def directions(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Elevation and azimuth (radians) of each pixel centre, three.js equirect convention."""
    elev = (0.5 - (np.arange(h, dtype=np.float32) + 0.5) / h) * math.pi
    azim = ((np.arange(w, dtype=np.float32) + 0.5) / w - 0.5) * 2 * math.pi
    return elev, azim


def to_vec(elev: float, azim: float) -> np.ndarray:
    return np.array([math.cos(azim) * math.cos(elev), math.sin(elev), math.sin(azim) * math.cos(elev)])


def measure_sun(full: np.ndarray) -> dict:
    # Area resampling keeps the energy of the sun, so measure on a 2K copy.
    img = cv2.resize(full, (2048, 1024), interpolation=cv2.INTER_AREA)
    h, w, _ = img.shape
    lum = img @ LUMA
    elev, azim = directions(h, w)
    upper = cv2.GaussianBlur(lum[: h // 2], (0, 0), max(1.0, w / 2048))
    y, x = np.unravel_index(int(np.argmax(upper)), upper.shape)
    sun_dir = to_vec(float(elev[y]), float(azim[x]))
    # Angle of every pixel to the sun.
    ce, se = np.cos(elev)[:, None], np.sin(elev)[:, None]
    dirs_x = ce * np.cos(azim)[None, :]
    dirs_z = ce * np.sin(azim)[None, :]
    cosang = dirs_x * sun_dir[0] + se * sun_dir[1] + dirs_z * sun_dir[2]
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    ring = (ang > 14) & (ang < 24) & (se > 0)
    background = np.median(img[ring], axis=0)
    cone_deg = 12.0
    cone = ang < cone_deg
    d_omega = (ce * (2 * math.pi / w) * (math.pi / h)).astype(np.float32)
    excess = np.maximum(img - background[None, None, :], 0) * d_omega[..., None]
    irradiance = excess[cone].sum(axis=0)
    luminance = float(irradiance @ LUMA)
    color = irradiance / max(float(irradiance.max()), 1e-6)
    return {
        "direction": [round(float(v), 5) for v in sun_dir],
        "elevationDeg": round(math.degrees(float(elev[y])), 2),
        "azimuthDeg": round(math.degrees(float(azim[x])), 2),
        "color": [round(float(v), 4) for v in color],
        "irradiance": round(luminance, 4),
        "coneDeg": cone_deg,
        "background": [round(float(v), 5) for v in background],
        "peak": round(float(full.max()), 2),
    }


LOG_RANGE = 4096.0


def encode_sky(img: np.ndarray, scale: float, below_deg: float, width: int, quality: int, dest: Path) -> dict:
    h, w, _ = img.shape
    rows = int(round(h * (90 + below_deg) / 180))
    upper = img[:rows]
    out_h = int(round(width / w * rows))
    upper = cv2.resize(upper, (width, out_h), interpolation=cv2.INTER_AREA)
    x = np.maximum(upper, 0) / scale
    v = np.log1p(x) / math.log1p(LOG_RANGE)
    data = np.clip(np.round(v * 255), 0, 255).astype(np.uint8)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), data[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    return {
        "file": dest.name,
        "width": width,
        "height": out_h,
        "scale": round(scale, 5),
        "logRange": LOG_RANGE,
        "minElevationDeg": -below_deg,
    }


def build(stage: str, cfg: dict, force: bool) -> None:
    print(f"[{stage}] {cfg['polyhavenId']}")
    src = fetch_hdri(cfg["polyhavenId"], cfg["resolution"], force)
    img = cv2.imread(str(src), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {src}")
    img = img[:, :, ::-1].astype(np.float32)
    h, w, _ = img.shape
    # Turn the panorama so the sun lands on the configured azimuth.
    sun = measure_sun(img)
    shift = int(round((cfg["sunAzimuthDeg"] - sun["azimuthDeg"]) / 360 * w))
    img = np.roll(img, shift, axis=1)
    sun = measure_sun(img)
    lum = img @ LUMA
    scale = float(np.median(lum[: h // 2]))
    stage_dir = OUT_DIR / stage
    sky = encode_sky(img, scale, cfg["belowHorizonDeg"], cfg["skyWidth"], cfg["jpegQuality"], stage_dir / "sky.jpg")
    info = _get_json(INFO_API.format(asset_id=cfg["polyhavenId"]))
    lighting = {
        "source": {
            "polyhavenId": cfg["polyhavenId"],
            "name": info.get("name", cfg["polyhavenId"]),
            "authors": info.get("authors", {}),
            "url": f"https://polyhaven.com/a/{cfg['polyhavenId']}",
            "license": "CC0 1.0",
            "resolution": cfg["resolution"],
        },
        "sky": sky,
        "sun": sun,
    }
    (stage_dir / "lighting.json").write_text(json.dumps(lighting, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    size = (stage_dir / "sky.jpg").stat().st_size
    print(f"  sky {sky['width']}x{sky['height']} {size / 1e6:.2f} MB, sun elev {sun['elevationDeg']} azim {sun['azimuthDeg']} E {sun['irradiance']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stages", nargs="*", help="stage ids (default: all)")
    parser.add_argument("--force", action="store_true", help="download the HDRIs again")
    parser.add_argument("--source", help="try another Poly Haven HDRI for the given stage")
    args = parser.parse_args()
    for stage in args.stages or list(STAGES):
        if stage not in STAGES:
            print(f"unknown stage {stage}; known: {', '.join(STAGES)}", file=sys.stderr)
            return 2
        cfg = dict(STAGES[stage], polyhavenId=args.source) if args.source else STAGES[stage]
        build(stage, cfg, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
