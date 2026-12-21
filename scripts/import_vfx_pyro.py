"""Extract solved Pyro caches with hython, then pack the sampled NPZ with Python.

See docs/VFX_PYRO.md. Only the extract command imports hou. Both commands
write a new file at the requested path and leave existing assets untouched.
"""

import argparse
from pathlib import Path

import numpy as np

# Keep the extraction stage independent of the solver's SciPy/Pillow imports.
HEIGHT = {"blast": 64, "rise": 96}
FRAMES = 32
SIDE = 64


def grid_shape(kind, overlap):
    if overlap and (kind != "rise" or not 2 <= overlap < FRAMES):
        raise ValueError("Only rise supports --overlap, use 0 or 2 to 31 frames")
    return FRAMES + overlap, SIDE, HEIGHT[kind], SIDE


def sample_axes(bounds, shape):
    """Cell centres in the cache's XYZ coordinates, shared by every frame."""
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.shape != (6,)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:3] >= bounds[3:])
    ):
        raise ValueError("Expected finite xmin ymin zmin xmax ymax zmax with min < max")
    return tuple(
        (lo + (np.arange(n) + 0.5) * ((hi - lo) / n)).tolist()
        for lo, hi, n in zip(bounds[:3], bounds[3:], reversed(shape))
    )


def sample_field(primitive, axes):
    xs, ys, zs = axes
    sample = primitive.sample
    values = (sample((x, y, z)) for z in zs for y in ys for x in xs)
    return np.fromiter(values, dtype=np.float32).reshape(len(zs), len(ys), len(xs))


def scalar_field(hou, geometry, name):
    fields = [
        p
        for p in geometry.prims()
        if isinstance(p, (hou.VDB, hou.Volume)) and p.attribValue("name") == name
    ]
    if len(fields) != 1:
        raise ValueError(f"Expected one unpacked field {name!r}, found {len(fields)}")
    field = fields[0]
    if isinstance(field, hou.VDB):
        if field.dataType() != hou.vdbData.Float or field.isSDF():
            raise ValueError(f"{name!r} must be a floating-point scalar fog VDB")
    elif hasattr(field, "channelCount") and field.channelCount() != 1:
        raise ValueError(f"{name!r} must be a single-channel volume")
    return field


def extract(args, shape):
    axes = sample_axes(args.bounds, shape[1:])
    if args.step <= 0 or args.heat_field == args.density_field:
        raise ValueError("Use a positive frame step and two distinct field names")
    numbers = [args.start + i * args.step for i in range(shape[0])]
    paths = [Path(args.source.format(frame=n)) for n in numbers]
    if len(set(paths)) != len(paths):
        raise ValueError("Use a unique path per frame, e.g. pyro.{frame:04d}.vdb")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    try:
        import hou
    except ImportError as exc:
        raise ValueError("Run extract with Houdini's hython interpreter") from exc

    heat, density = np.empty((2, *shape), dtype=np.float32)
    for i, path in enumerate(paths):
        geometry = hou.Geometry()
        try:
            geometry.loadFromFile(path.as_posix())
            for name, target in (
                (args.heat_field, heat),
                (args.density_field, density),
            ):
                target[i] = sample_field(scalar_field(hou, geometry, name), axes)
                if not np.isfinite(target[i]).all():
                    raise ValueError(f"Non-finite samples in field {name!r}")
        except (hou.Error, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        print(f"{i + 1}/{len(paths)} {path}", flush=True)
    print(f"Peak heat {heat.max():.5g}, peak density {density.max():.5g}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez(
            out, temperature=heat, density=density, bounds=args.bounds, frames=numbers
        )


def read_field(cache, name, shape):
    values = cache[name]
    if values.shape != shape or values.dtype.kind != "f":
        raise ValueError(
            f"Expected floating-point {name} in (frame, Z, Y, X) order {shape}"
        )
    with np.errstate(over="ignore"):
        values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite samples in field {name!r}")
    return values


def pack(args, shape):
    from PIL import Image

    if __package__:
        from . import build_vfx_volume as bake
    else:
        import build_vfx_volume as bake

    scales = np.array([args.heat_max, args.density_max], dtype=np.float32)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Heat and density maxima must be finite and positive")
    source = np.load(args.source, allow_pickle=False)
    if not isinstance(source, np.lib.npyio.NpzFile):
        raise TypeError("Expected a sampled NPZ archive")
    with source as cache:
        sample_axes(cache["bounds"], shape[1:])
        if "frames" in cache:
            frames = cache["frames"]
            if frames.shape != (shape[0],) or frames.dtype.kind != "i":
                raise ValueError("Expected one signed integer frame number per sample")
            step = np.diff(frames)
            if step[0] <= 0 or not (step == step[0]).all():
                raise ValueError("Frame numbers must increase at a constant step")
        heat = read_field(cache, "temperature", shape)
        density = read_field(cache, "density", shape)

    # Match the solver's transparent border. The shader warps samples outside
    # the domain, where the GPU clamps to the outermost voxel.
    height = shape[2]
    z, y, x = np.indices(shape[1:], dtype=np.float32)
    edge = np.minimum.reduce([x, z, SIDE - 1 - x, SIDE - 1 - z])
    fade = bake.smooth(0, 7, edge) * bake.smooth(height - 1, height - 15, y)
    fade *= bake.smooth(0, 2, y)

    atlas = np.empty((FRAMES, height, SIDE, SIDE, 3), dtype=np.uint8)
    for i in range(FRAMES):
        if i < args.overlap:
            w = bake.smooth(0, args.overlap, i)
            for field in (heat, density):
                field[i] = field[i] * w + field[i + FRAMES] * (1 - w)
        h = np.clip(heat[i] / scales[0], 0, 1) * fade
        d = np.clip(density[i] / scales[1], 0, 1) * fade
        atlas[i] = bake.encode(h, d)
    for channel, name in enumerate(("heat", "density")):
        if not atlas[..., channel].any():
            raise ValueError(f"No visible {name} in sequence, check bounds and scale")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        Image.fromarray(atlas.reshape(-1, SIDE * SIDE, 3)).save(out, format="PNG")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    sample = commands.add_parser("extract", help="hython: sample a solved cache")
    convert = commands.add_parser(
        "pack", help="Python: pack the sampled NPZ as RGB PNG"
    )
    for command in (sample, convert):
        command.add_argument("kind", choices=HEIGHT)
        command.add_argument(
            "source", help="cache pattern for extract, NPZ file for pack"
        )
        command.add_argument(
            "output", type=Path, help="new file, NPZ for extract or PNG for pack"
        )
        command.add_argument(
            "--overlap", type=int, default=0, help="extra frames for a rise loop"
        )
    sample.add_argument(
        "--bounds",
        type=float,
        nargs=6,
        required=True,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
    )
    sample.add_argument("--start", type=int, default=1)
    sample.add_argument("--step", type=int, default=1)
    sample.add_argument("--heat-field", default="temperature")
    sample.add_argument("--density-field", default="density")
    convert.add_argument("--heat-max", type=float, default=1)
    convert.add_argument("--density-max", type=float, default=1)
    args = parser.parse_args(argv)
    try:
        shape = grid_shape(args.kind, args.overlap)
        suffix = ".npz" if args.command == "extract" else ".png"
        if args.output.suffix.lower() != suffix or args.output.exists():
            raise ValueError(f"Choose a new {suffix} output path, got {args.output}")
        if args.command == "extract":
            extract(args, shape)
        else:
            pack(args, shape)
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(args.output, args.output.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
