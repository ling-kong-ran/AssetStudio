"""Blender host for the gas solver: the WebGPU solver's kernels (src/vfxSim)
run through Blender's gpu module, as a build tool for volume sequences and to
measure real GPU speed. See docs/VFX_SIM.md, section "Blender 宿主".

Needs Blender 4.x/5.x with a live GPU context (not -b/--background) and the
OpenGL or Vulkan backend; uses only bpy, gpu and numpy.

  blender --python tools/vfx_sim/blender/run.py -- --preset campfire --size 128 --frames 64 --output-width 64

Options come from, in rising priority: tools/vfx_sim/blender/job.json (or
--job FILE), the `parameters` dict a bridge passes into the script's
namespace, and command-line arguments (after `--` on Blender's command line,
or sys.argv[1:] when a bridge sets sys.argv to [script, *args]).
A job file holds one job object, or {"defaults": {...}, "jobs": [{...}, ...]}.

Job keys (command-line form in brackets):
  name           output folder name, default <preset>_<size>          [--name]
  preset         one of src/vfxSim/presets.json                        [--preset]
  size           cells along the longest side of the domain            [--size]
  frames         recorded frames, default the preset's                 [--frames]
  warmup         seconds simulated before recording, default preset's  [--warmup]
  loop           cross-fade the loop seam, default preset's            [--loop / --no-loop]
  downsample     integer box-filter factor on the GPU (export kernel)  [--downsample]
  outputWidth    cells along x of the output; integer ratios use the GPU
                 export kernel, others a numpy area average             [--output-width]
  fields         subset of density, temperature, fuel, flame, velocity [--fields a,b,c]
                 default density, temperature, flame
  velocity       true adds velocity to fields                          [--velocity]
  dtype          float16 (default) or float32                          [--dtype]
  compressLevel  zlib level 0-9 for the .npz, default 6                [--compress-level]
  mode           blocking (default) or timer: one frame per bpy.app.timers
                 callback, the script returns at once and Blender stays
                 responsive; poll progress.json                         [--mode]
  quit           quit Blender afterwards (default: only when started from
                 Blender's own command line with `--`)                  [--quit / --no-quit]
  solver         overrides of preset.solver, e.g. {"vcycles": 3}       [--vcycles N ...]
  bakeVolumes    also store the flipbook bake input (compose output)   [--bake-volumes]
  exportState    also store the raw solver state at every frame start  [--export-state]
  initialState   {"file": npz, "frame": f, "peak": p}: start from a stored
                 state (arrays scal, vel, optionally p) instead of empty air
  compileAll     compile all 21 kernels first, as a check              [--compile-all]
  syncEverySubstep  wait for the GPU after every substep               [--sync-every-substep]

Output in tools/vfx_sim/blender/out/<name>/ (or "out": folder):
  fields.npz     per frame f: <field>_<ffff> arrays [z][y][x] (velocity
                 [z][y][x][3]), plus fields_json (the header as UTF-8 bytes);
                 written frame by frame, valid after every frame
  fields.json    same header as the WebGPU harness's fields/fields.json
  report.json    GPU, grid, timings per stage, substeps and peaks per frame
  progress.json  rewritten after every frame while the run goes on
tools/vfx_sim/blender/unpack.py turns fields.npz into the float32 dump that
scripts/bake_vfx_volume.py reads.
"""

import gc
import json
import math
import os
import sys
import time
import traceback
import zipfile

import numpy as np

try:
    import bpy
    import gpu
except ImportError:  # imported outside Blender, e.g. by a test
    bpy = gpu = None

FIELD_CHANNELS = {"density": 0, "temperature": 1, "fuel": 2, "flame": 3}
FIELD_ABOUT = {
    "density": "soot density, extinction per cell = 36/64 * density in the flipbook bake",
    "temperature": "temperature, 0 ambient, sources inject about 1",
    "fuel": "unburnt fuel",
    "flame": "flame (recent burning), 0..1",
}
SIGMA = 36 / 64
LIFT = 0.5
SOLVER_KERNELS = [
    "react", "curl", "cellforce", "apply", "divergence", "jacobi", "restrict", "prolong", "project",
    "accum", "advect_back", "advect_fwd", "maccormack", "advect_vel", "peak", "export",
]
BAKE_KERNELS = ["compose", "loopstore", "loopmix"]


# ---------------------------------------------------------------- locations

def find_root():
    """Repository root: from __file__, the working directory or its parents."""
    starts = []
    here = globals().get("__file__")
    if here and os.path.isfile(here):
        starts.append(os.path.dirname(os.path.abspath(here)))
    starts.append(os.getcwd())
    for start in starts:
        d = start
        for _ in range(8):
            if os.path.isfile(os.path.join(d, "src", "vfxSim", "presets.json")) and os.path.isdir(
                os.path.join(d, "tools", "vfx_sim", "glsl")
            ):
                return d
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    raise RuntimeError("cannot find the repository (src/vfxSim/presets.json) from the script or working directory")


# ---------------------------------------------------------------- options

DEFAULTS = {
    "name": None, "preset": "campfire", "size": 48, "frames": None, "warmup": None, "loop": None,
    "downsample": 1, "outputWidth": None, "fields": ["density", "temperature", "flame"], "velocity": False,
    "dtype": "float16", "compressLevel": 6, "mode": "blocking", "quit": None, "solver": {}, "out": None,
    "bakeVolumes": False, "exportState": False, "initialState": None, "compileAll": False,
    "syncEverySubstep": False, "check": None,
}
FLAGS = {
    "--loop": ("loop", True), "--no-loop": ("loop", False), "--quit": ("quit", True), "--no-quit": ("quit", False),
    "--velocity": ("velocity", True), "--bake-volumes": ("bakeVolumes", True), "--export-state": ("exportState", True),
    "--compile-all": ("compileAll", True), "--sync-every-substep": ("syncEverySubstep", True),
}
VALUES = {
    "--name": ("name", str), "--preset": ("preset", str), "--size": ("size", int), "--frames": ("frames", int),
    "--warmup": ("warmup", float), "--downsample": ("downsample", int), "--output-width": ("outputWidth", int),
    "--fields": ("fields", lambda s: [f for f in s.split(",") if f]), "--dtype": ("dtype", str),
    "--compress-level": ("compressLevel", int), "--mode": ("mode", str), "--out": ("out", str), "--job": ("job", str),
    "--check": ("check", str),
}
SOLVER_FLAGS = {
    "--vcycles": "vcycles", "--jacobi": "jacobi", "--smooth": "smooth", "--coarse-sweeps": "coarseSweeps",
    "--cfl": "cfl", "--max-substeps": "maxSubsteps",
}


def parse_args(argv):
    out = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in FLAGS:
            key, value = FLAGS[a]
            out[key] = value
        elif a in VALUES or a in SOLVER_FLAGS:
            if i + 1 >= len(argv):
                raise ValueError(f"{a} needs a value")
            i += 1
            if a in VALUES:
                key, conv = VALUES[a]
                out[key] = conv(argv[i])
            else:
                out.setdefault("solver", {})[SOLVER_FLAGS[a]] = float(argv[i])
        else:
            raise ValueError(f"unknown argument {a}")
        i += 1
    return out


def script_args():
    """(arguments, started from Blender's own command line)."""
    argv = list(sys.argv)
    if "--" in argv:
        return argv[argv.index("--") + 1:], True
    here = globals().get("__file__")
    if argv and here and os.path.abspath(argv[0]) == os.path.abspath(here):
        return argv[1:], False
    return [], False


def load_jobs(root, cli, params):
    """List of job dicts: job file, then bridge parameters, then command line."""
    here = os.path.join(root, "tools", "vfx_sim", "blender")
    path = cli.get("job") or (params or {}).get("job") or os.path.join(here, "job.json")
    if not os.path.isabs(path):
        path = os.path.join(root, path)
    base = {}
    jobs = [{}]
    params = dict(params or {})
    if "jobs" in params:
        base, jobs = params.pop("defaults", {}), params.pop("jobs")
    elif os.path.isfile(path) and not (cli.get("preset") or params.get("preset")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "jobs" in data:
            base = data.get("defaults", {})
            jobs = data["jobs"]
        else:
            jobs = [data]
    out = []
    for job in jobs:
        merged = {**DEFAULTS, **base, **job, **{k: v for k, v in (params or {}).items() if k != "job"}}
        merged.update({k: v for k, v in cli.items() if k != "job"})
        for key in ("solver",):
            merged[key] = {**DEFAULTS[key], **base.get(key, {}), **job.get(key, {}), **(params or {}).get(key, {}), **cli.get(key, {})}
        out.append(merged)
    return out


# ---------------------------------------------------------------- presets (src/vfxSim/params.ts)

def js_round(x):
    return math.floor(x + 0.5)


def grid_of(preset, size):
    dx = max(preset["domain"]) / size
    dims = [max(8, 8 * js_round(s / dx / 8)) for s in preset["domain"]]
    return dims, dx


def pack_params(preset, dims, dx, clock, knobs):
    s, b, a, h, v, k = (preset[x] for x in ("source", "burn", "air", "shape", "solver", "bake"))
    return np.array([
        dims[0], dims[1], dims[2], dx,
        clock["time"], clock["dt"], 1 if clock["first"] else 0, preset["seed"],
        s["centre"][0], s["centre"][1], s["centre"][2], s["radius"],
        1 if s["shape"] == "disc" else 0, s["halfHeight"], s["edgeNoise"], s["noiseScale"],
        s["fuel"], s["temperature"], s["soot"], s["velocityBlend"],
        s["velocity"][0], s["velocity"][1], s["velocity"][2], s["radial"],
        s["start"], s["end"], s["pulse"], s["pulseRate"],
        b["ignition"], b["rate"], b["heat"], b["soot"],
        b["expansion"], b["flameGain"], b["flameLife"], b["fuelDissipation"],
        a["buoyancy"], a["sootWeight"], a["cooling"], a["sootDissipation"],
        a["wind"][0], a["wind"][1], a["wind"][2], a["drag"],
        h["vorticity"], h["flameVorticity"], h["disturbance"], h["disturbanceBlock"],
        h["turbulence"], h["turbulenceScale"], h["turbulenceSpeed"], h["maskReference"],
        v["cfl"], v["maxTemperature"], v["maxSoot"], 0,
        SIGMA, LIFT, knobs["scale"], k["edgeFade"],
        k["glowFlame"], k["glowTemperature"], knobs["loopWeight"], knobs["downsample"],
        s["expansion"], 6 / 7 if v["vcycles"] > 0 else 1, 0, 0,
    ], dtype=np.float64).astype(np.float32)


def smooth(lo, hi, x):
    t = min(max((x - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- GPU side

FORMAT_BYTES = {"R32F": 4, "RGBA16F": 8, "RGBA32F": 16, "R32UI": 4}


class Kernels:
    """The generated GLSL of tools/vfx_sim/glsl, compiled through GPUShaderCreateInfo."""

    def __init__(self, glsl_dir):
        self.dir = glsl_dir
        self.meta = {}
        self.shaders = {}
        self.ubo = gpu.types.GPUUniformBuf(np.zeros(68, np.float32).tobytes())

    def compile(self, names):
        for name in names:
            if name in self.shaders:
                continue
            with open(os.path.join(self.dir, name + ".json"), encoding="utf-8") as f:
                meta = json.load(f)
            with open(os.path.join(self.dir, name + ".glsl"), encoding="utf-8") as f:
                source = f.read()
            info = gpu.types.GPUShaderCreateInfo()
            info.typedef_source(meta["typedef"])
            for u in meta["uniformBuffers"]:
                info.uniform_buf(u["slot"], u["type"], u["name"])
            for s in meta["samplers"]:
                info.sampler(s["slot"], s["type"], s["name"])
            for im in meta["images"]:
                info.image(im["slot"], im["format"], im["type"], im["name"], qualifiers=set(im["access"]))
            info.local_group_size(*meta["localGroupSize"])
            info.compute_source(source)
            try:
                self.shaders[name] = gpu.shader.create_from_info(info)
            except Exception as e:
                raise RuntimeError(f"kernel {name} failed to compile (details in Blender's console): {e}") from None
            self.meta[name] = meta

    def write(self, data):
        self.ubo.update(data.tobytes())

    def run(self, name, extent, resources):
        """Dispatch over `extent` threads; resources fill WGSL bindings 1, 2, ..."""
        shader, meta = self.shaders[name], self.meta[name]
        shader.bind()
        if meta["uniformBuffers"]:
            shader.uniform_block("P", self.ubo)
        for b in meta["bindings"]:
            tex = resources[b["binding"] - 1]
            if b["kind"] == "sampler":
                shader.uniform_sampler(b["name"], tex)
            elif b["kind"] == "image":
                shader.image(b["name"], tex)
        g = meta["localGroupSize"]
        e = list(extent) + [1] * (3 - len(extent))
        gpu.compute.dispatch(shader, -(-e[0] // g[0]), -(-e[1] // g[1]), -(-e[2] // g[2]))


def texture(dims, fmt, data=None):
    size = tuple(int(n) for n in dims)
    if data is not None:
        flat = np.ascontiguousarray(data, dtype=np.float32).ravel()
        tex = gpu.types.GPUTexture(size, format=fmt, data=gpu.types.Buffer("FLOAT", flat.size, flat))
    else:
        tex = gpu.types.GPUTexture(size, format=fmt)
        tex.clear(format="UINT" if fmt.endswith("UI") else "FLOAT", value=(0,) if fmt.endswith("UI") else (0.0, 0.0, 0.0, 0.0))
    return tex


def read_texture(tex, channels):
    """[z][y][x] (or [z][y][x][c]) float32 copy of a 3D texture."""
    buf = tex.read()
    a = np.asarray(buf)
    if channels == 1 and a.ndim == 4 and a.shape[-1] == 1:
        a = a[..., 0]
    return np.array(a, dtype=np.float32, copy=True)


class Solver:
    """src/vfxSim/solver.ts GasSolver, same fields, formats and dispatch order."""

    def __init__(self, kernels, preset, size):
        self.K = kernels
        self.preset = preset
        self.dims, self.dx = grid_of(preset, size)
        d = self.dims
        self.bytes = 0
        self.textures = []

        def make(fmt, dims=d, data=None):
            self.bytes += int(np.prod(dims)) * FORMAT_BYTES[fmt]
            t = texture(dims, fmt, data)
            self.textures.append(t)
            return t

        self.make = make
        self.scal = [make("RGBA32F"), make("RGBA32F")]
        self.vel = [make("RGBA32F"), make("RGBA32F")]
        self.disp = [make("RGBA32F"), make("RGBA32F")]
        self.p = [make("R32F"), make("R32F")]
        self.snap = None
        self.curl = make("RGBA32F")
        self.force = make("RGBA32F")
        self.tmp = [self.curl, self.force]
        self.grow = make("R32F")
        self.div = make("R32F")
        self.levels = [{"dims": d, "p": self.p, "b": self.div}]
        dd = d
        while min(dd) > 4:
            dd = [-(-n // 2) for n in dd]
            self.levels.append({"dims": dd, "p": [make("R32F", dd), make("R32F", dd)], "b": make("R32F", dd)})
        self.peak_tex = texture((4, 1), "R32UI")
        self.exports = {}
        self.time = 0.0
        self.frame = 0
        self.peak = 0.0
        self.knobs = {"scale": 2, "loopWeight": 0, "downsample": 1}
        self.clock = {"time": 0.0, "dt": 0.0, "first": True}
        self.sync_every_substep = False

    def write_params(self):
        data = pack_params(self.preset, self.dims, self.dx, self.clock, self.knobs)
        self.K.write(data)
        return data

    def substeps_for(self, frame_dt):
        s, a, h, v = (self.preset[x] for x in ("source", "air", "shape", "solver"))
        t = self.time
        active = t + frame_dt >= s["start"] and (s["end"] < 0 or t < s["end"])
        source = (math.hypot(*s["velocity"]) + s["radial"]) / self.dx if active else 0.0
        accel = (a["buoyancy"] * max(s["temperature"], 1) + h["disturbance"] + h["turbulence"]) / self.dx
        speed = max(self.peak, source) * 1.25 + accel * frame_dt
        return int(min(v["maxSubsteps"], max(1, math.ceil(speed * frame_dt / v["cfl"]))))

    def advance(self):
        frame_dt = 1 / self.preset["fps"]
        n = self.substeps_for(frame_dt)
        dt = frame_dt / n
        K, d = self.K, self.dims
        for s in range(n):
            self.clock = {"time": self.time, "dt": dt, "first": s == 0}
            self.write_params()
            K.run("react", d, [self.scal[0], self.scal[1], self.grow])
            self.scal.reverse()
            K.run("curl", d, [self.vel[0], self.curl])
            K.run("cellforce", d, [self.scal[0], self.curl, self.force])
            K.run("apply", d, [self.vel[0], self.force, self.vel[1]])
            self.vel.reverse()
            K.run("divergence", d, [self.vel[0], self.grow, self.div])
            self.pressure()
            K.run("project", d, [self.vel[0], self.p[0], self.vel[1]])
            self.vel.reverse()
            K.run("accum", d, [self.vel[0], self.disp[0], self.disp[1]])
            self.disp.reverse()
            K.run("advect_back", d, [self.vel[0], self.scal[0], self.tmp[0]])
            K.run("advect_fwd", d, [self.vel[0], self.tmp[0], self.tmp[1]])
            K.run("maccormack", d, [self.vel[0], self.scal[0], self.tmp[0], self.tmp[1], self.scal[1]])
            self.scal.reverse()
            K.run("advect_vel", d, [self.vel[0], self.vel[1]])
            self.vel.reverse()
            if s == n - 1:
                self.peak_tex.clear(format="UINT", value=(0,))
                K.run("peak", d, [self.vel[0], self.peak_tex])
            elif self.sync_every_substep:
                self.peak_tex.read()  # waits for the GPU
            self.time += dt
        self.time = (self.frame + 1) * frame_dt
        self.frame += 1
        bits = np.asarray(self.peak_tex.read()).astype(np.uint32).ravel()
        if not bits[0] < 0x7F800000:
            raise RuntimeError(f"Velocity blew up (NaN or infinity) in frame {self.frame - 1}")
        self.peak = float(bits[:1].view(np.float32)[0])
        return {"substeps": n, "dt": dt, "peak": self.peak}

    def pressure(self):
        v, K = self.preset["solver"], self.K

        def sweep(level, count):
            for _ in range(int(count)):
                K.run("jacobi", level["dims"], [level["p"][0], level["b"], level["p"][1]])
                level["p"].reverse()

        def cycle(k):
            level = self.levels[k]
            if k == len(self.levels) - 1:
                return sweep(level, v["coarseSweeps"])
            sweep(level, v["smooth"])
            c = self.levels[k + 1]
            K.run("restrict", c["dims"], [level["p"][0], level["b"], c["b"], c["p"][0]])
            cycle(k + 1)
            K.run("prolong", level["dims"], [level["p"][0], c["p"][0], level["p"][1]])
            level["p"].reverse()
            sweep(level, v["smooth"])

        if v["vcycles"] > 0:
            for _ in range(int(v["vcycles"])):
                cycle(0)
        else:
            sweep(self.levels[0], v["jacobi"])

    def export_pair(self, factor):
        if factor not in self.exports:
            out = [-(-n // factor) for n in self.dims]
            self.exports[factor] = (out, self.make("RGBA32F", out), self.make("RGBA32F", out))
        return self.exports[factor]

    def read_fields(self, factor):
        """Box-averaged scalars [z][y][x][4] and cell-centre velocity [z][y][x][3] (world/s)."""
        out, s, u = self.export_pair(factor)
        self.knobs = {**self.knobs, "downsample": factor}
        self.write_params()
        self.K.run("export", out, [self.scal[0], self.vel[0], s, u])
        return read_texture(s, 4), read_texture(u, 4)[..., :3]

    def snapshot(self):
        """scal[0] -> snap. No texture copy in Blender's API: export at factor 1 is an exact copy."""
        if self.snap is None:
            self.snap = self.make("RGBA32F")
            self.snap_vel = self.make("RGBA32F")
        knobs = self.knobs
        self.knobs = {**knobs, "downsample": 1}
        self.write_params()
        self.K.run("export", self.dims, [self.scal[0], self.vel[0], self.snap, self.snap_vel])
        self.knobs = knobs

    def state(self):
        return {
            "scal": read_texture(self.scal[0], 4), "vel": read_texture(self.vel[0], 4),
            "p": read_texture(self.p[0], 1), "disp": read_texture(self.disp[0], 4),
        }

    def load_state(self, arrays):
        """Replace scal[0], vel[0] (and p[0]) with stored [z][y][x](4) float32 arrays."""
        nx, ny, nz = self.dims
        for key, pair, fmt, ch in (("scal", self.scal, "RGBA32F", 4), ("vel", self.vel, "RGBA32F", 4), ("p", self.p, "R32F", 1)):
            if key not in arrays:
                continue
            a = np.asarray(arrays[key], np.float32)
            want = (nz, ny, nx, ch) if ch > 1 else (nz, ny, nx)
            if a.shape != want:
                raise ValueError(f"initial state {key} has shape {a.shape}, the grid needs {want}")
            t = texture(self.dims, fmt, a)
            self.textures.append(t)
            pair[0] = t


class Baker:
    """The parts of src/vfxSim/bake.ts that make the bake input volume."""

    def __init__(self, solver, scale, overlap):
        self.s = solver
        self.scale = scale
        self.vol = solver.make("RGBA32F")
        self.mixed = solver.make("RGBA32F")
        self.early = [solver.make("RGBA16F") for _ in range(overlap)]

    def _params(self):
        self.s.knobs = {**self.s.knobs, "scale": self.scale}
        self.s.write_params()

    def compose(self):
        self._params()
        self.s.K.run("compose", self.s.dims, [self.s.snap, self.s.disp[0], self.vol])

    def store(self, slot):
        self._params()
        self.s.K.run("loopstore", self.s.dims, [self.vol, self.early[slot]])

    def blend(self, slot, w):
        self.s.knobs = {**self.s.knobs, "loopWeight": w}
        self._params()
        self.s.K.run("loopmix", self.s.dims, [self.vol, self.early[slot], self.mixed])
        self.s.knobs = {**self.s.knobs, "loopWeight": 0}
        self.vol, self.mixed = self.mixed, self.vol

    def read(self):
        return read_texture(self.vol, 4)


# ---------------------------------------------------------------- output

def area_matrix(n_in, n_out):
    """Rows: output cells, columns: input cells, weights = overlap / output cell length."""
    edges_in = np.arange(n_in + 1, dtype=np.float64)
    edges_out = np.linspace(0, n_in, n_out + 1)
    lo = np.maximum(edges_out[:-1, None], edges_in[None, :-1])
    hi = np.minimum(edges_out[1:, None], edges_in[None, 1:])
    w = np.clip(hi - lo, 0, None)
    return w / w.sum(axis=1, keepdims=True)


def resample(a, shape):
    """Area-weighted average of [z][y][x](c) to another cell count per axis.
    Each output cell covers only a few input cells, so this sums a few shifted
    slices instead of a matrix product (Blender's numpy has a slow BLAS)."""
    out = np.asarray(a, np.float32)
    for axis, n in enumerate(shape):
        if out.shape[axis] == n:
            continue
        m = area_matrix(out.shape[axis], n)
        first = np.argmax(m > 0, axis=1)
        taps = int((m > 0).sum(axis=1).max())
        moved = np.moveaxis(out, axis, 0)
        acc = np.zeros((n,) + moved.shape[1:], np.float32)
        last = m.shape[1] - 1
        for k in range(taps):
            idx = np.minimum(first + k, last)
            w = m[np.arange(n), idx] * (first + k <= last)
            acc += w.astype(np.float32).reshape((n,) + (1,) * (moved.ndim - 1)) * moved[idx]
        out = np.moveaxis(acc, 0, axis)
    return np.ascontiguousarray(out)


class NpzWriter:
    """An .npz (zip of .npy) written entry by entry; closed after every frame so a
    crash or timeout keeps every finished frame readable with numpy.load."""

    def __init__(self, path, level):
        self.path = path
        self.level = level
        if os.path.exists(path):
            os.remove(path)
        self.bytes_raw = 0

    def add(self, arrays):
        mode = "a" if os.path.exists(self.path) else "w"
        with zipfile.ZipFile(self.path, mode, compression=zipfile.ZIP_DEFLATED, compresslevel=self.level, allowZip64=True) as z:
            for key, a in arrays.items():
                a = np.ascontiguousarray(a)
                self.bytes_raw += a.nbytes
                with z.open(key + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, a, allow_pickle=False)


def write_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


class Progress:
    def __init__(self, path, job_index, jobs, name):
        self.path = path
        self.state = {"state": "running", "job": name, "jobIndex": job_index, "jobs": jobs, "phase": "starting",
                      "frame": 0, "frames": 0, "elapsedSeconds": 0, "etaSeconds": None, "messages": []}
        self.started = time.perf_counter()

    def say(self, line, **fields):
        print("[vfx-sim] " + line, flush=True)
        self.state["messages"] = (self.state["messages"] + [line])[-20:]
        self.state.update(fields)
        self.state["elapsedSeconds"] = round(time.perf_counter() - self.started, 2)
        self.state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            write_json(self.path, self.state)
        except OSError:
            pass


def gpu_info():
    info = {"backend": None, "vendor": None, "renderer": None, "glVersion": None}
    try:
        info["backend"] = gpu.platform.backend_type_get()
        info["vendor"] = gpu.platform.vendor_get()
        info["renderer"] = gpu.platform.renderer_get()
        info["glVersion"] = gpu.platform.version_get()
        info["deviceType"] = gpu.platform.device_type_get()
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- one run

def stats_of(scal, vel, frame, cell_volume):
    speed = np.sqrt((vel.astype(np.float64) ** 2).sum(-1))
    finite = np.isfinite(scal).all(-1) & np.isfinite(speed)
    s = scal[finite].astype(np.float64)
    return {
        "frame": frame, "nan": int((~finite).sum()),
        "maxSoot": float(max(s[:, 0].max(initial=0), 0)), "maxTemperature": float(max(s[:, 1].max(initial=0), 0)),
        "maxFlame": float(max(s[:, 3].max(initial=0), 0)), "sootVolume": float(s[:, 0].sum() * cell_volume),
        "maxSpeed": float(max(speed[finite].max(initial=0), 0)),
    }


def run_job(root, job, job_index=0, job_count=1):
    """Generator: yields after every frame so a timer can drive it."""
    with open(os.path.join(root, "src", "vfxSim", "presets.json"), encoding="utf-8") as f:
        presets = json.load(f)
    if job["preset"] not in presets:
        raise ValueError(f"unknown preset {job['preset']}; known: {', '.join(presets)}")
    base = presets[job["preset"]]
    preset = {
        **base,
        "frames": int(job["frames"] if job["frames"] is not None else base["frames"]),
        "warmup": float(job["warmup"] if job["warmup"] is not None else base["warmup"]),
        "loop": bool(job["loop"] if job["loop"] is not None else base["loop"]),
        "solver": {**base["solver"], **job["solver"]},
    }
    size = int(job["size"])
    name = job["name"] or f"{job['preset']}_{size}"
    out_dir = job["out"] or os.path.join(root, "tools", "vfx_sim", "blender", "out", name)
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(root, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    progress = Progress(os.path.join(out_dir, "progress.json"), job_index, job_count, name)
    fields = list(dict.fromkeys(job["fields"] + (["velocity"] if job["velocity"] else [])))
    for f in fields:
        if f not in FIELD_CHANNELS and f != "velocity":
            raise ValueError(f"unknown field {f}")
    dtype = {"float16": np.float16, "float32": np.float32}[job["dtype"]]
    started = time.perf_counter()
    clock = time.perf_counter
    timing = {"compile": 0.0, "allocate": 0.0, "simulate": 0.0, "readback": 0.0, "resample": 0.0, "write": 0.0, "total": 0.0}

    t = clock()
    K = Kernels(os.path.join(root, "tools", "vfx_sim", "glsl"))
    K.compile(sorted(set(SOLVER_KERNELS + BAKE_KERNELS + (
        [f[:-5] for f in os.listdir(K.dir) if f.endswith(".glsl")] if job["compileAll"] else []))))
    timing["compile"] = clock() - t
    t = clock()
    solver = Solver(K, preset, size)
    solver.sync_every_substep = bool(job["syncEverySubstep"])
    dims = solver.dims
    loop = preset["loop"]
    overlap = min(preset["overlap"], preset["frames"] // 2) if loop else 0
    scale = 2 if size <= 64 else 1
    factor = max(1, int(job["downsample"] or 1))
    out_shape = [-(-n // factor) for n in dims]  # x, y, z
    numpy_shape = None
    if job["outputWidth"]:
        w = int(job["outputWidth"])
        if dims[0] % w == 0:
            factor = dims[0] // w
            out_shape = [-(-n // factor) for n in dims]
        else:
            factor = 1
            numpy_shape = [max(1, js_round(n * w / dims[0])) for n in dims]
            out_shape = numpy_shape
    solver.knobs = {"scale": scale, "loopWeight": 0, "downsample": factor}
    baker = Baker(solver, scale, overlap) if job["bakeVolumes"] else None
    if baker:
        solver.snapshot()  # allocates snap
    init = job["initialState"]
    if init:
        with np.load(os.path.join(root, init["file"]) if not os.path.isabs(init["file"]) else init["file"]) as z:
            solver.load_state({k: z[k] for k in z.files})
        solver.frame = int(init.get("frame", 0))
        solver.time = solver.frame / preset["fps"]
        solver.peak = float(init.get("peak", 0.0))
    timing["allocate"] = clock() - t
    params0 = [float(x) for x in pack_params(preset, dims, solver.dx, {"time": solver.time, "dt": 0, "first": True},
                                             {"scale": scale, "loopWeight": 0, "downsample": factor})]
    cell = [solver.dx * dims[i] / out_shape[i] for i in range(3)] if numpy_shape else [solver.dx * factor] * 3
    cell_volume = cell[0] * cell[1] * cell[2]
    info = gpu_info()
    memory = solver.bytes
    progress.say(f"{name}: preset {job['preset']}, grid {'x'.join(map(str, dims))} (dx {solver.dx:.4f}), "
                 f"{preset['frames']} frames, output {'x'.join(map(str, out_shape))}, GPU textures {memory / 2**20:.1f} MiB",
                 phase="compiled", frames=preset["frames"])
    yield

    npz = NpzWriter(os.path.join(out_dir, "fields.npz"), int(job["compressLevel"]))
    steps = []
    stats = [None] * preset["frames"]
    ranges = {}
    early = {}

    def timed(key, fn, *a):
        t0 = clock()
        r = fn(*a)
        timing[key] += clock() - t0
        return r

    warm = js_round(preset["warmup"] * preset["fps"]) if not init else 0
    for f in range(warm):
        rec = timed("simulate", solver.advance)
        steps.append({"frame": f - warm, "warmup": True, **rec})
        if f % 10 == 0 or f == warm - 1:
            progress.say(f"warmup {f + 1}/{warm}: {rec['substeps']} substeps, peak {rec['peak']:.1f} cells/s",
                         phase="warmup", frame=f + 1, frames=warm)
        yield

    def emit(scal, vel, frame, extra):
        if numpy_shape:
            scal, vel = timed("resample", lambda: (resample(scal, numpy_shape[::-1]), resample(vel, numpy_shape[::-1])))
        stats[frame] = stats_of(scal, vel, frame, cell_volume)
        t0 = clock()
        arrays = {}
        for fname in fields:
            a = vel if fname == "velocity" else scal[..., FIELD_CHANNELS[fname]]
            r = ranges.setdefault(fname, [math.inf, -math.inf])
            r[0] = min(r[0], float(a.min()))
            r[1] = max(r[1], float(a.max()))
            arrays[f"{fname}_{frame:04d}"] = a.astype(dtype)
        for key, a in extra.items():
            arrays[f"{key}_{frame:04d}"] = a
        npz.add(arrays)
        timing["write"] += clock() - t0

    total = preset["frames"] + overlap
    record_started = clock()
    for r in range(total):
        def read():
            s, u = solver.read_fields(factor)
            return s, u, (solver.state() if job["exportState"] else None)
        scal, vel, state = timed("readback", read)
        extra = {}
        if state:
            extra = {"state_scal": state["scal"], "state_vel": state["vel"], "state_p": state["p"]}
        if r < overlap:
            early[r] = (scal, vel, extra)
        elif r >= preset["frames"]:
            i = r - preset["frames"]
            w = smooth(0, overlap, i)
            es, ev, ex = early.pop(i)
            mix = lambda a, b: (a.astype(np.float64) * w + b.astype(np.float64) * (1 - w)).astype(np.float32)
            emit(mix(es, scal), mix(ev, vel), i, ex)
        else:
            emit(scal, vel, r, extra)
        if baker:
            solver.snapshot()
        rec = timed("simulate", solver.advance)
        steps.append({"frame": r, **rec})
        if baker:
            t0 = clock()
            baker.compose()
            vol = None
            if r < overlap:
                baker.store(r)
            elif r >= preset["frames"]:
                i = r - preset["frames"]
                baker.blend(i, smooth(0, overlap, i))
                vol = (i, baker.read())
            else:
                vol = (r, baker.read())
            timing["readback"] += clock() - t0
            if vol:
                t0 = clock()
                npz.add({f"bake_{vol[0]:04d}": vol[1]})
                timing["write"] += clock() - t0
        done = r + 1
        per = (clock() - record_started) / done
        progress.say(f"frame {done}/{total}: {rec['substeps']} substeps, peak {rec['peak']:.1f} cells/s",
                     phase="record", frame=done, frames=total, etaSeconds=round(per * (total - done), 1),
                     substeps=rec["substeps"], peakCellsPerSecond=round(rec["peak"], 3))
        yield

    header = {
        "format": "assetstudio.gas-fields",
        "version": 1,
        "preset": job["preset"],
        "simulationGrid": dims,
        "downsample": factor if not numpy_shape else dims[0] / out_shape[0],
        "shape": [out_shape[2], out_shape[1], out_shape[0]],
        "axisOrder": "files are C order [z][y][x] (x fastest); x right, y up, z toward the flipbook camera; velocity adds a last axis of 3 components (x, y, z)",
        "cellSize": cell[0],
        "cellSizeXYZ": cell,
        "domain": preset["domain"],
        "origin": [0, 0, 0],
        "voxelCentre": "voxel (i, j, k) is centred at ((i + 0.5) * cellSize, (j + 0.5) * cellSize, (k + 0.5) * cellSize) world units",
        "fps": preset["fps"],
        "frames": preset["frames"],
        "loop": loop,
        "loopBlend": f"the first {overlap} frames are cross-faded with the frames one loop later, as in the flipbook" if loop else None,
        "time": "frame f is the state at the start of frame interval f, t = f / fps after recording began",
        "dtype": "float32 little-endian, no header",
        "fields": {
            **{f: {"file": f"{f}_%04d.f32", "components": 1, "about": FIELD_ABOUT[f], "range": ranges.get(f)} for f in fields if f != "velocity"},
            **({"velocity": {"file": "velocity_%04d.f32", "components": 3, "unit": "world units per second",
                             "about": "cell-centred velocity (average of the MAC faces)", "range": ranges.get("velocity")}} if "velocity" in fields else {}),
        },
        "emission": f"flipbook heat = {num(preset['bake']['glowFlame'])} * flame + {num(preset['bake']['glowTemperature'])} * temperature",
        "perFrame": stats,
        "host": "tools/vfx_sim/blender/run.py",
        "npz": {"file": "fields.npz", "dtype": job["dtype"], "keys": "<field>_%04d, arrays [z][y][x] or [z][y][x][3]",
                "resample": "numpy area average from the full grid" if numpy_shape else "GPU export kernel, integer box filter"},
    }
    t0 = clock()
    npz.add({"fields_json": np.frombuffer(json.dumps(header, ensure_ascii=False).encode("utf-8"), np.uint8)})
    write_json(os.path.join(out_dir, "fields.json"), header)
    timing["write"] += clock() - t0
    timing["total"] = clock() - started
    recorded = [s for s in steps if not s.get("warmup")]
    valid = [s for s in stats if s]
    report = {
        "preset": job["preset"],
        "name": name,
        "size": size,
        "grid": dims,
        "dx": solver.dx,
        "frames": preset["frames"],
        "warmupFrames": warm,
        "overlap": overlap,
        "outputShape": [out_shape[2], out_shape[1], out_shape[0]],
        "gpu": info,
        "blender": bpy.app.version_string if bpy else None,
        "memoryBytes": {"textures": solver.bytes, "estimateMiB": round(solver.bytes / 2**20, 1)},
        "timingMs": {k: round(v * 1000) for k, v in timing.items()},
        "perFrameMs": {
            "simulate": timing["simulate"] * 1000 / max(len(steps), 1),
            "simulatePerSubstep": timing["simulate"] * 1000 / max(sum(s["substeps"] for s in steps), 1),
            "readback": timing["readback"] * 1000 / max(total, 1),
            "write": timing["write"] * 1000 / max(preset["frames"], 1),
        },
        "substeps": sum(s["substeps"] for s in steps),
        "substepsPerFrame": [s["substeps"] for s in recorded],
        "steps": steps,
        "peaks": {
            "maxSoot": max((s["maxSoot"] for s in valid), default=0),
            "maxTemperature": max((s["maxTemperature"] for s in valid), default=0),
            "maxFlame": max((s["maxFlame"] for s in valid), default=0),
            "maxSpeedWorld": max((s["maxSpeed"] for s in valid), default=0),
            "maxFaceSpeedCells": max((s["peak"] for s in steps), default=0),
            "nan": sum(s["nan"] for s in valid),
        },
        "stats": valid,
        "params0": params0,
        "solver": preset["solver"],
        "job": job,
        "files": {f: os.path.getsize(os.path.join(out_dir, f)) for f in ("fields.npz", "fields.json")},
        "npzRawBytes": npz.bytes_raw,
    }
    if job.get("check"):
        report["check"] = check_against(root, job["check"], os.path.join(out_dir, "fields.npz"), report, params0)
        progress.say(f"check against {job['check']}: {'PASS' if report['check']['pass'] else 'FAIL'}, "
                     f"worst {report['check']['worst']:.1e} of the field range")
        write_json(os.path.join(out_dir, "check.json"), report["check"])
    write_json(os.path.join(out_dir, "report.json"), report)
    progress.say(f"done in {timing['total']:.1f} s: simulate {timing['simulate']:.1f} s, readback {timing['readback']:.1f} s, "
                 f"write {timing['write']:.1f} s, fields.npz {report['files']['fields.npz'] / 2**20:.1f} MiB",
                 state="done", phase="done", etaSeconds=0)
    del solver, baker, K
    gc.collect()
    return report


def check_against(root, ref_path, npz_path, report, params0):
    """Compares this run with stored WebGPU frames (tools/vfx_sim/blender/reference/,
    made by compare.py pack): max and mean |difference| / field range per frame."""
    path = ref_path if os.path.isabs(ref_path) else os.path.join(root, ref_path)
    out = {"reference": ref_path, "frames": {}}
    with np.load(path) as ref, np.load(npz_path) as run:
        meta = json.loads(bytes(ref["meta_json"]).decode("utf-8"))
        a = np.array(meta["params0"], np.float32)
        b = np.array(params0, np.float32)
        out["params0Identical"] = bool(a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32)))
        mine = [s["substeps"] for s in report["steps"] if not s.get("warmup")]
        out["substepsIdentical"] = mine[:len(meta["substeps"])] == meta["substeps"][:len(mine)]
        worst = 0.0
        for key in ref.files:
            if key == "meta_json" or key not in run.files:
                continue
            field, frame = key.rsplit("_", 1)
            d = np.abs(ref[key].astype(np.float64) - run[key].astype(np.float64)) / meta["range"][field]
            entry = out["frames"].setdefault(str(int(frame)), {})
            entry[field] = [float(d.max()), float(d.mean())]
            limit = meta["limits"][frame] if frame in meta["limits"] else meta["limits"]["default"]
            worst = max(worst, float(d.max()) / limit)
        out["limits"] = meta["limits"]
        out["worst"] = max(float(v[0]) for e in out["frames"].values() for v in e.values()) if out["frames"] else math.inf
        out["pass"] = bool(out["frames"]) and worst <= 1 and out["params0Identical"] and out["substepsIdentical"]
    return out


def num(x):
    """Number as JavaScript prints it (1 not 1.0), for the emission string."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


# ---------------------------------------------------------------- driver

def run_all(root, jobs):
    """Generator over every job; failures are written to that job's progress.json."""
    reports = []
    for i, job in enumerate(jobs):
        gen = run_job(root, job, i, len(jobs))
        try:
            while True:
                next(gen)
                yield
        except StopIteration as stop:
            reports.append(stop.value)
        except Exception as e:
            name = job.get("name") or f"{job.get('preset')}_{job.get('size')}"
            out_dir = job.get("out") or os.path.join(root, "tools", "vfx_sim", "blender", "out", name)
            if not os.path.isabs(out_dir):
                out_dir = os.path.join(root, out_dir)
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, "progress.json")
            state = {}
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    state = json.load(f)
            state.update(state="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:],
                         updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
            write_json(path, state)
            print(traceback.format_exc(), flush=True)
            reports.append({"name": name, "error": str(e)})
            RESULT["failed"] = True
    RESULT["reports"] = [{k: r.get(k) for k in ("name", "error", "grid", "timingMs", "substeps", "files")} for r in reports]


RESULT = {"failed": False}


def main():
    global result
    root = find_root()
    argv, from_command_line = script_args()
    cli = parse_args(argv)
    params = globals().get("parameters")
    jobs = load_jobs(root, cli, params if isinstance(params, dict) else None)
    if bpy is None or bpy.app.background:
        raise RuntimeError("run.py needs Blender with a GPU context: start Blender normally (not -b/--background); "
                           "on a Linux machine without a display use xvfb-run (see docs/VFX_SIM.md)")
    quit_after = jobs[0]["quit"] if jobs[0]["quit"] is not None else from_command_line
    mode = jobs[0]["mode"]
    gen = run_all(root, jobs)

    def finish():
        if quit_after:
            # Hard exit so the exit code reaches the shell (wm.quit_blender always gives 0).
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1 if RESULT["failed"] else 0)

    if mode == "timer":
        def tick():
            try:
                next(gen)
                return 0.0
            except StopIteration:
                finish()
                return None
        bpy.app.timers.register(tick, first_interval=0.0)
        result = {"started": True, "mode": "timer", "jobs": [j.get("name") or f"{j['preset']}_{j['size']}" for j in jobs]}
        print("[vfx-sim] running in timer mode; poll progress.json", flush=True)
        return
    for _ in gen:
        pass
    result = RESULT
    finish()


if __name__ == "__main__":
    main()
