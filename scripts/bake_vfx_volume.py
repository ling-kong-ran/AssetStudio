"""Bake a gas solver field dump into a product volume PNG and print its manifest entry.

python scripts/bake_vfx_volume.py <dump>/fields <out>/<name>.png [--grid X Y Z] [--frames N] [--no-crop] [--glow F T]
    [--hot T] [--keep-aspect] [--crop-level L] [--crop-mass Q] [--smoke R G B] [--no-preset]
    [--pack <content pack> --title-zh T --title-en T --about-zh D --about-en D]

Options not given on the command line come from the `volume` block of the dump's solver
preset in src/vfxSim/presets.json (--no-preset ignores it).

<dump> is the --out folder of `node tools/vfx_sim/run.mjs --fields`. The volume name is the file name of <out>.
A basic volume (rise, blast) goes into public/vfx/volume/: copy the PNG there and the entry into manifest.json under
"volumes". Every other volume is a cloud preset: with --pack the bake writes vfx_volume/<name>/{payload.png, meta.json,
thumb.png} into the content pack instead of <out> (and refuses a volume whose box cuts the gas); see
docs/VFX_VOLUME_EXPORT.md and docs/PRESET_DELIVERY.md.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core_daemon import vfx_volume_bake  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dump", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--grid", type=int, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--frames", type=int)
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--glow", type=float, nargs=2, metavar=("FLAME", "TEMPERATURE"),
                        help="emission weights instead of the dump's own")
    parser.add_argument("--hot", type=float,
                        help="temperature below which gas does not glow (subtracted before weighting)")
    parser.add_argument("--keep-aspect", action="store_true", default=None,
                        help="grow the crop to the proportions of --grid instead of stretching the gas")
    parser.add_argument("--crop-level", type=float, help="fraction of the peak that counts as gas for the crop")
    parser.add_argument("--crop-mass", type=float, help="crop to the box holding this share of every frame's gas")
    parser.add_argument("--smoke", type=float, nargs=3, metavar=("R", "G", "B"),
                        help="smoke colour multipliers written into the manifest entry")
    parser.add_argument("--no-preset", action="store_true", help="ignore the preset's volume settings")
    parser.add_argument("--report", type=Path, help="write the bake report as JSON")
    parser.add_argument("--pack", type=Path, help="write the volume as an asset directory of this content pack")
    for flag in ("title-zh", "title-en", "about-zh", "about-en"):
        parser.add_argument("--" + flag, help="with --pack: the name / description shown in that language")
    args = parser.parse_args()
    texts = {"zh-CN": (args.title_zh, args.about_zh), "en": (args.title_en, args.about_en)}
    if args.pack and not all(all(pair) for pair in texts.values()):
        parser.error("--pack needs --title-zh, --title-en, --about-zh and --about-en")
    dump = args.dump if (args.dump / "fields.json").exists() else args.dump / "fields"
    options = {} if args.no_preset else vfx_volume_bake.preset_settings(dump)
    given = dict(grid=args.grid, frames=args.frames, glow=args.glow, hot=args.hot,
                 keep_aspect=args.keep_aspect, crop_level=args.crop_level, crop_mass=args.crop_mass,
                 smoke=args.smoke)
    options.update({k: v for k, v in given.items() if v is not None})
    if args.pack:
        with tempfile.TemporaryDirectory() as scratch:
            entry, report = vfx_volume_bake.write(dump, Path(scratch) / args.out.name, crop=not args.no_crop, **options)
            name = next(iter(entry))
            if not report["walls"]["pass"]:
                sys.exit("体积的盒子切掉了气体，没有写入内容包：加大解算域或减小扩散，再重新解算。")
            png = (Path(scratch) / args.out.name).read_bytes()
        text = {loc: {"name": title, "description": about} for loc, (title, about) in texts.items()}
        folder = vfx_volume_bake.write_pack_asset(args.pack, name, png, entry[name], text)
        print(f"已写入 {folder}", file=sys.stderr)
    else:
        entry, report = vfx_volume_bake.write(dump, args.out, crop=not args.no_crop, **options)
    report["options"] = {k: list(v) if isinstance(v, tuple) else v for k, v in options.items()}
    if args.report:
        args.report.write_text(json.dumps(report, indent=1))
    walls = report["walls"]
    if not walls["pass"]:
        limit = vfx_volume_bake.WALL_LIMIT
        print(f"警告：体积的盒子切掉了气体（侧面 {walls['side']:.1%}，上限 {limit['side']:.0%}；"
              f"顶部 {walls['top']:.1%}，上限 {limit['top']:.0%}）。从上方或侧面能看到盒子的轮廓："
              "加大解算域或减小扩散，再重新解算。", file=sys.stderr)
    domain = report["domainWalls"]
    if not domain["pass"]:
        print(f"警告：气体在解算域的边上被切掉（侧面 {domain['side']:.1%}，顶部 {domain['top']:.1%}）。"
              "体积里会留下一道直的切口：加大解算域再重新解算。", file=sys.stderr)
    print(json.dumps(entry, ensure_ascii=False))
    print(json.dumps(report, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
