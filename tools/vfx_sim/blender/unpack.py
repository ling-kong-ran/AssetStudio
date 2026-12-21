"""Turns the Blender host's fields.npz into the float32 field dump that the
volume baker reads (core_daemon/vfx_volume_bake.py, scripts/bake_vfx_volume.py),
the same layout as `node tools/vfx_sim/run.mjs --fields` writes:

  <dump>/fields.json            header, format "assetstudio.gas-fields"
  <dump>/<field>_<ffff>.f32     little-endian float32, C order [z][y][x] (velocity [z][y][x][3])

  python tools/vfx_sim/blender/unpack.py tools/vfx_sim/blender/out/campfire_128/fields.npz .cache/vfx_sim/campfire_128/fields
  python scripts/bake_vfx_volume.py .cache/vfx_sim/campfire_128/fields <library>/campfire.png

Needs numpy only. If the run stopped early, the frames from 0 up to the first
missing one are written and fields.json says how many.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


def header_of(z, npz_path):
    if "fields_json" in z.files:
        return json.loads(bytes(z["fields_json"]).decode("utf-8"))
    side = Path(npz_path).with_name("fields.json")
    if side.exists():
        return json.loads(side.read_text(encoding="utf-8"))
    raise SystemExit(f"{npz_path}: no fields_json entry and no fields.json next to it (did the run finish?)")


def unpack(npz_path, out, only=None):
    npz_path, out = Path(npz_path), Path(out)
    if npz_path.is_dir():
        npz_path = npz_path / "fields.npz"
    z = np.load(npz_path)
    meta = header_of(z, npz_path)
    if meta.get("format") != "assetstudio.gas-fields":
        raise SystemExit(f"{npz_path}: not a gas field dump")
    present = {}
    for key in z.files:
        m = re.fullmatch(r"([a-z]+)_(\d{4})", key)
        if m and m[1] in meta["fields"]:
            present.setdefault(m[1], set()).add(int(m[2]))
    names = [n for n in meta["fields"] if n in present and (not only or n in only)]
    if not names:
        raise SystemExit(f"{npz_path}: none of the requested fields are stored ({', '.join(meta['fields'])})")
    frames = 0
    while all(frames in present[n] for n in names):
        frames += 1
    if frames < meta["frames"]:
        print(f"warning: only frames 0..{frames - 1} of {meta['frames']} are complete", file=sys.stderr)
    shape = tuple(meta["shape"])
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in names:
        comps = meta["fields"][name]["components"]
        want = shape + ((comps,) if comps > 1 else ())
        for f in range(frames):
            a = z[f"{name}_{f:04d}"]
            if a.shape != want:
                raise SystemExit(f"{name}_{f:04d} has shape {a.shape}, header says {want}")
            data = np.ascontiguousarray(a, dtype="<f4")
            data.tofile(out / (meta["fields"][name]["file"] % f))
            total += data.nbytes
    head = dict(meta)
    head["fields"] = {n: meta["fields"][n] for n in names}
    head["frames"] = frames
    head["dtype"] = "float32 little-endian, no header"
    head["unpackedFrom"] = {"file": npz_path.name, "stored": meta.get("npz", {}).get("dtype")}
    (out / "fields.json").write_text(json.dumps(head, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(names)} fields x {frames} frames ({total / 2**20:.1f} MiB) to {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz", help="fields.npz or the run's output folder")
    p.add_argument("out", help="folder for fields.json and the .f32 files")
    p.add_argument("--fields", help="comma-separated subset, e.g. density,temperature,flame")
    a = p.parse_args()
    unpack(a.npz, a.out, a.fields.split(",") if a.fields else None)


if __name__ == "__main__":
    main()
