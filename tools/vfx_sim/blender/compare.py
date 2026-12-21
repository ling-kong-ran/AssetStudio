"""Compares the Blender host with the WebGPU host, number by number.

Run with any Python that has numpy (not inside Blender):

  # 1. WebGPU reference: campfire, 32 cells, 16 frames, no warm-up or loop blending
  node tools/vfx_sim/run.mjs --reference --out <ref>
  # 2. the same run in Blender, float32, all fields, bake input and raw state
  blender --python tools/vfx_sim/blender/run.py -- --preset campfire --size 32 --frames 16 --warmup 0 \
      --no-loop --fields density,temperature,fuel,flame --velocity --dtype float32 --bake-volumes \
      --export-state --name ref32 --out <bl>
  # 3. free-running comparison per frame (frame 1 = one step from the same empty state)
  python tools/vfx_sim/blender/compare.py frames <ref> <bl>
  # 4. per-step: restart Blender from the WebGPU state of every frame, one frame each
  python tools/vfx_sim/blender/compare.py seeds <ref> <bl> <seeds>
  blender --python tools/vfx_sim/blender/run.py -- --job <seeds>/jobs.json
  python tools/vfx_sim/blender/compare.py perstep <ref> <seeds>
  # 5. the small reference that run.py's "check" option compares with (check.json job)
  python tools/vfx_sim/blender/compare.py pack <ref> tools/vfx_sim/blender/reference/campfire32.npz

Differences are given relative to the range (max - min) of each field in the
WebGPU reference over all frames: max |a - b| / range and mean |a - b| / range.
The WebGPU dump has cell-centred velocity only; the seeds rebuild the MAC face
velocity from it exactly (face 0 from the boundary rule, then each next face
from the cell average), and take the pressure, which the WebGPU dump does not
have, from the Blender run at the same frame.
"""

import json
import sys
from pathlib import Path

import numpy as np

SCALARS = ["density", "temperature", "fuel", "flame"]


def load_ref(ref):
    ref = Path(ref)
    meta = json.loads((ref / "fields" / "fields.json").read_text())
    report = json.loads((ref / "report.json").read_text())
    shape = tuple(meta["shape"])

    def field(name, f):
        comps = meta["fields"][name]["components"]
        a = np.fromfile(ref / "fields" / (meta["fields"][name]["file"] % f), "<f4")
        return a.reshape(shape + ((comps,) if comps > 1 else ()))

    def bake(f):
        p = ref / "bake" / f"vol_{f:04d}.f32"
        return np.fromfile(p, "<f4").reshape(shape + (4,)) if p.exists() else None

    return meta, report, field, bake


def ranges(meta, field, frames):
    out = {}
    for name in SCALARS + ["velocity"]:
        lo = min(float(field(name, f).min()) for f in range(frames))
        hi = max(float(field(name, f).max()) for f in range(frames))
        out[name] = max(hi - lo, 1e-30)
    return out


def diff(a, b, scale):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(d.max() / scale), float(d.mean() / scale)


def fmt(x):
    return f"{x:.1e}"


def params_check(report, bl_report):
    a = np.array(report["params0"], np.float32)
    b = np.array(bl_report["params0"], np.float32)
    same = a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))
    return same, (int(np.flatnonzero(a != b)[0]) if not same and a.shape == b.shape else None)


def frames(ref, bl):
    meta, report, field, bake = load_ref(ref)
    bl = Path(bl)
    bl_report = json.loads((bl / "report.json").read_text())
    z = np.load(bl / "fields.npz")
    n = meta["frames"]
    scale = ranges(meta, field, n)
    same, first = params_check(report, bl_report)
    print(f"uniform block of the first substep (68 floats): {'bit-identical' if same else f'differs at float {first}'}")
    ref_steps = [(s["substeps"], s["peak"]) for s in report["steps"]]
    bl_steps = [(s["substeps"], s["peak"]) for s in bl_report["steps"] if not s.get("warmup")]
    print("substeps per frame identical:", [s[0] for s in ref_steps] == [s[0] for s in bl_steps])
    print("peak face speed (cells/s) rel. diff per frame:",
          " ".join(f"{abs(a[1] - b[1]) / max(abs(a[1]), 1e-9):.0e}" for a, b in zip(ref_steps, bl_steps)))
    rows = {}
    bake_scale = None
    if bake(0) is not None:
        allb = np.stack([bake(f) for f in range(n)])
        bake_scale = np.maximum(allb.max(axis=(0, 1, 2, 3)) - allb.min(axis=(0, 1, 2, 3)), 1e-30)
    print("\nper frame: max / mean |Blender - WebGPU| relative to the field's range over the run")
    head = ["frame"] + SCALARS + ["velocity", "disp x", "disp y"]
    print(" | ".join(f"{h:>17}" for h in head))
    for f in range(n):
        cells = []
        for name in SCALARS + ["velocity"]:
            a = field(name, f)
            b = z[f"{name}_{f:04d}"]
            cells.append(diff(a, b, scale[name]))
        if bake_scale is not None and f"bake_{f:04d}" in z:
            ra, rb = bake(f), z[f"bake_{f:04d}"]
            cells += [diff(ra[..., c], rb[..., c], bake_scale[c]) for c in (2, 3)]
        rows[f] = cells
        print(" | ".join([f"{f:>17}"] + [f"{fmt(m):>8} {fmt(a):>8}" for m, a in cells]))
    out = {"params0Identical": same, "fieldRange": scale, "rows": {f: [[m, a] for m, a in r] for f, r in rows.items()},
           "columns": head[1:]}
    return out


def faces_from_centres(vel_world, dx):
    """MAC faces (cells/s) from cell-centred velocity (world/s), [z][y][x][3] -> [z][y][x][4].
    vel_centre: c_i = (F_i + F_{i-1}) / 2 with F_{-1} = F_0 on x and z (clamp) and
    F_{-1} = 0 under the floor (y)."""
    c = vel_world.astype(np.float64) / dx
    out = np.zeros(c.shape[:3] + (4,), np.float64)
    for comp, axis in ((0, 2), (1, 1), (2, 0)):
        cc = np.moveaxis(c[..., comp], axis, 0)
        f = np.zeros_like(cc)
        f[0] = 2 * cc[0] if comp == 1 else cc[0]
        for i in range(1, cc.shape[0]):
            f[i] = 2 * cc[i] - f[i - 1]
        out[..., comp] = np.moveaxis(f, 0, axis)
    return out.astype(np.float32)


def seeds(ref, bl, out):
    meta, report, field, _ = load_ref(ref)
    bl, out = Path(bl), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(bl / "fields.npz")
    dx = report["dx"]
    # How exact is the face rebuild? Check it on the Blender run's own state.
    own = faces_from_centres(z["velocity_0008"], dx)
    true = z["state_vel_0008"]
    print(f"face rebuild check on the Blender state (frame 8): max |rebuilt - stored| = {np.abs(own[..., :3] - true[..., :3]).max():.2e} cells/s "
          f"(faces up to {np.abs(true).max():.2f})")
    jobs = []
    for f in range(1, meta["frames"] - 1):
        scal = np.stack([field(name, f) for name in SCALARS], -1)
        vel = faces_from_centres(field("velocity", f), dx)
        np.savez(out / f"seed_{f:04d}.npz", scal=scal, vel=vel, p=z[f"state_p_{f:04d}"])
        jobs.append({"name": f"step_{f:04d}", "out": str(out / f"step_{f:04d}"), "frames": 2,
                     "initialState": {"file": str(out / f"seed_{f:04d}.npz"), "frame": f, "peak": report["steps"][f - 1]["peak"]}})
    job = {"defaults": {"preset": "campfire", "size": 32, "warmup": 0, "loop": False, "dtype": "float32",
                        "fields": SCALARS, "velocity": True, "exportState": True},
           "jobs": jobs}
    (out / "jobs.json").write_text(json.dumps(job, indent=1))
    print(f"wrote {len(jobs)} seeds and {out / 'jobs.json'}")


def perstep(ref, seeds_dir):
    meta, report, field, _ = load_ref(ref)
    seeds_dir = Path(seeds_dir)
    scale = ranges(meta, field, meta["frames"])
    print("per step from the WebGPU state of frame f: max / mean |Blender(f -> f+1) - WebGPU(f+1)| relative to range")
    print(" | ".join(f"{h:>17}" for h in ["step"] + SCALARS + ["velocity"]))
    rows = {}
    for f in range(1, meta["frames"] - 1):
        d = seeds_dir / f"step_{f:04d}"
        bl_report = json.loads((d / "report.json").read_text())
        z = np.load(d / "fields.npz")
        # recorded frame 0 is the seed itself, frame 1 the state one frame later
        cells = []
        for name in SCALARS + ["velocity"]:
            cells.append(diff(field(name, f + 1), z[f"{name}_0001"], scale[name]))
        sub_ok = bl_report["steps"][0]["substeps"] == report["steps"][f]["substeps"]
        rows[f] = cells
        print(" | ".join([f"{f:>2}->{f + 1:<2} sub {'ok' if sub_ok else 'NO':>2}"] + [f"{fmt(m):>8} {fmt(a):>8}" for m, a in cells]))
    return {"rows": {f: [[m, a] for m, a in r] for f, r in rows.items()}}


def pack(ref, out, frames=(1, 15)):
    """Small WebGPU reference for run.py's "check" option (the GPU machine has no
    browser): a few float32 frames, the field ranges, substeps and params0."""
    meta, report, field, _ = load_ref(ref)
    arrays = {f"{name}_{f:04d}": field(name, f) for f in frames for name in SCALARS + ["velocity"]}
    info = {
        "about": "WebGPU reference: node tools/vfx_sim/run.mjs --reference (campfire, 32 cells, 16 frames, no warm-up, no loop); "
                 "frame 1 is one substep from empty air, frame 15 the end of the free run",
        "job": {"preset": "campfire", "size": 32, "frames": 16, "warmup": 0, "loop": False},
        "adapter": "SwiftShader (Chromium's CPU WebGPU)",
        "params0": report["params0"],
        "substeps": [s["substeps"] for s in report["steps"]],
        "range": ranges(meta, field, meta["frames"]),
        "limits": {"0001": 1e-4, "default": 1e-2},
    }
    arrays["meta_json"] = np.frombuffer(json.dumps(info).encode("utf-8"), np.uint8)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"wrote {out} ({Path(out).stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    args = sys.argv[1:]
    save = None
    if "--json" in args:
        i = args.index("--json")
        save = args[i + 1]
        del args[i:i + 2]
    cmd = args[0] if args else ""
    if cmd == "frames" and len(args) == 3:
        result = frames(args[1], args[2])
    elif cmd == "seeds" and len(args) == 4:
        result = seeds(args[1], args[2], args[3])
    elif cmd == "perstep" and len(args) == 3:
        result = perstep(args[1], args[2])
    elif cmd == "pack" and len(args) == 3:
        result = pack(args[1], args[2])
    else:
        print(__doc__)
        sys.exit(2)
    if save and result is not None:
        Path(save).write_text(json.dumps(result, indent=1))
