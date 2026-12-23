"""Gas that a design describes by numbers: simulated once on the graphics card, then a recording like any other.

The compiler names the recording after everything that shapes it, so the same numbers never run twice and a change of
one number never shows an old picture. The physics are those of src/vfxSim, run by the page behind stage.py in a browser
without a window. Players only ever see the finished recording.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..i18n import tr
from ..store import Problem, default_root

VERSION = 1  # part of every name: raise it when the same numbers would give another picture
CELLS = 3_300_000  # simulated cells in the box, eight for every stored voxel
LONGEST = 256  # simulated cells along one side at most
PICTURES = (8, 28)  # stored pictures of a recording, without the last one of a loop, which repeats the first
RATE = 40  # pictures per second as long as they fit
FADE = 5  # voxels over which the gas thins out before a side of the box
OVERLAP = 6  # pictures over which the end of a loop runs into its beginning
KEEP = 2_000_000_000  # bytes of recordings on disk; the ones used longest ago go first
FULL = 8  # what 65535 stands for in the voxels of recording.ts
PATIENCE = 600_000  # milliseconds for one simulation
EMULATED = False  # whether the processor may imitate a missing graphics card: only for a handful of cells, as in the tests

_known: dict[str, dict] = {}
_folder: list[Path] = []
_running = threading.Lock()
_card: list[str] = []


def attach(root: Path) -> None:
    """Where recordings are kept: the library of the running daemon."""
    _folder[:] = [Path(root) / "vfx_gas"]


def folder() -> Path:
    return _folder[0] if _folder else default_root() / "vfx_gas"


def cells(size) -> tuple[int, list[int]]:
    """Simulated cells along the longest side, and along every side, as GasSolver lays them out."""
    step = max((math.prod(size) / CELLS) ** (1 / 3), max(size) / LONGEST)
    longest = max(8, math.floor(max(size) / step / 8 + 1e-6) * 8)
    step = max(size) / longest
    return longest, [max(8, 8 * math.floor(side / step / 8 + 0.5)) for side in size]


def job(size, field) -> dict:
    """The run behind one gas: the numbers of a design as the physics of src/vfxSim/params.ts."""
    longest, sides = cells(size)
    source, swirl, steady = field["source"], field["turbulence"], field["steady"]
    pictures = min(PICTURES[1], max(PICTURES[0], round(field["seconds"] * RATE)))
    fastest = max(math.hypot(*field["velocity"]) + field["outward"], math.sqrt(2 * abs(field["lift"]) * size[1]), 0.5)
    return dict(cells=longest, grid=[n // 2 for n in sides], preset=dict(
        domain=list(size), fps=pictures / field["seconds"], frames=pictures, loop=steady, overlap=OVERLAP if steady else 0,
        # Long enough for the gas to cross the box a few times.
        warmup=min(4.0, max(0.4, 2.5 * max(size) / fastest)) if steady else 0, seed=field["seed"],
        source=dict(shape=source["type"], centre=[size[0] / 2, field["height"], size[2] / 2], radius=source["radius"],
                    halfHeight=source.get("thickness", 0) / 2, inner=source["inner"], patches=field["patches"], edgeNoise=0.8,
                    noiseScale=field["grain"], fuel=field["fuel"], temperature=1, soot=field["smoke"], velocity=list(field["velocity"]),
                    radial=field["outward"], velocityBlend=1, start=0, end=-1 if steady else field["open"] * field["seconds"],
                    pulse=0, pulseRate=0, expansion=field["swell"]),
        burn=dict(ignition=0.2, rate=field["burn"], heat=1.6, soot=0.4, expansion=0, flameGain=0.08,
                  flameLife=min(0.6, max(0.03, 0.6 / field["burn"])), fuelDissipation=0.6),
        air=dict(buoyancy=field["lift"], sootWeight=0, cooling=field["cooling"], sootDissipation=1.2, wind=[0, 0, 0], drag=field["drag"]),
        shape=dict(vorticity=0.2, flameVorticity=1, disturbance=0.25 * swirl["strength"], disturbanceBlock=0.3 * swirl["size"],
                   turbulence=swirl["strength"], turbulenceScale=swirl["size"], turbulenceSpeed=0.5, maskReference=0.6),
        solver=dict(cfl=1.5, maxSubsteps=24, vcycles=2, smooth=2, coarseSweeps=16, jacobi=40, maxTemperature=4, maxSoot=FULL),
        bake=dict(glowFlame=1, glowTemperature=0.3, edgeFade=0)))


def entry(name: str, run: dict) -> dict:
    """What a player has to know about the recording. The last picture of a loop is its first one again."""
    preset = run["preset"]
    return dict(file=f"{name}.png", size=run["grid"], frames=preset["frames"] + bool(preset["loop"]))


def name_of(run: dict) -> str:
    raw = json.dumps([VERSION, run], sort_keys=True, separators=(",", ":"))
    return "simulated_" + hashlib.sha256(raw.encode()).hexdigest()[:20]


def remember(size, field) -> tuple[str, dict]:
    """Name and entry of the gas of a layer, which can be asked for by that name from now on."""
    run = job(size, field)
    name = name_of(run)
    _known[name] = run
    return name, entry(name, run)


def known(name: str) -> dict | None:
    return entry(name, _known[name]) if name in _known else None


def png(name: str) -> bytes:
    """The pictures of a remembered gas, simulated now if this computer has not done it before."""
    path = folder() / f"{name}.png"
    if not path.is_file():
        with _running:
            if not path.is_file():
                run = _known[name]
                keep(name, pictures(run, simulate(run)))
    path.touch()
    return path.read_bytes()


def keep(name: str, atlas: np.ndarray) -> None:
    path = folder() / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = io.BytesIO()
    Image.fromarray(atlas).save(data, "PNG", compress_level=5)
    part = path.with_suffix(".part")
    part.write_bytes(data.getvalue())
    part.replace(path)
    rows = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in path.parent.glob("simulated_*.png") if p != path), reverse=True)
    held = path.stat().st_size
    for _, size, old in rows:
        held += size
        if held > KEEP:
            old.unlink(missing_ok=True)


def pictures(run: dict, frames: list[np.ndarray]) -> np.ndarray:
    """Heat and soot of every picture [z][y][x][2] as the atlas players read: lines of X within Z, pictures below each
    other, red heat, green soot, blue what reaches a voxel of the key light."""
    from ..vfx_volume_bake import encode

    preset = run["preset"]
    x, y, z = run["grid"]
    count, over = preset["frames"], preset["overlap"]
    gas = np.stack(frames).astype("f4") * (FULL / 65535)
    for i in range(over):
        near = (i + 0.5) / over
        gas[i] = gas[i] * near + gas[count + i] * (1 - near)
    gas = gas[:count]

    # What leaves the box thins out before it reaches a side, or the side would show as a cut.
    def side(n, both):
        way = np.minimum(np.arange(n), n - 1 - np.arange(n)) if both else n - 1 - np.arange(n)
        return np.clip(way / min(FADE, n / 4), 0, 1) ** 1.5

    gas *= (side(z, True)[:, None, None] * side(y, False)[None, :, None] * side(x, True)[None, None, :])[None, ..., None].astype("f4")
    heat, soot = gas[..., 0], gas[..., 1]
    for channel in (heat, soot):
        top = float(channel.max())
        if top > 1e-4:
            channel /= np.percentile(channel[channel > 0.02 * top], 98)
    if preset["loop"]:
        heat, soot = np.concatenate([heat, heat[:1]]), np.concatenate([soot, soot[:1]])
    return np.concatenate([encode(h, s).reshape(y, z * x, 3) for h, s in zip(np.minimum(heat, 1), np.minimum(soot, 1))])


def at_sides(name: str, channel: int) -> float:
    """Share of the four upright sides where gas still shows, over all pictures: there the box shows as a straight cut.
    `channel` is 0 for the fire, 1 for the smoke. Looks where the fade towards the side begins."""
    x, y, z = _known[name]["grid"]
    with Image.open(io.BytesIO(png(name))) as im:
        gas = np.asarray(im)[..., channel].reshape(-1, y, z, x)
    i, k = min(FADE, x // 4), min(FADE, z // 4)
    sides = np.concatenate([side.reshape(-1) for side in (gas[..., i], gas[..., -1 - i], gas[:, :, k], gas[:, :, -1 - k])])
    return float((sides > 25).mean())


def no_card() -> str:
    """Why this computer cannot simulate, empty when it can. The answer takes the start of a browser and is kept."""
    from .stage import computing

    def look():
        with computing(20_000) as page:
            return page.evaluate("emulated => StudioReview.noCard(emulated)", EMULATED)

    with _running:
        if not _card:
            try:
                with ThreadPoolExecutor(1) as pool:
                    _card.append(pool.submit(look).result())
            except Exception as exc:  # a browser that did not start may do so the next time
                return str(exc).splitlines()[0][:200]
        return _card[0]


def missing(names) -> list[str]:
    """Those of the simulated gases in a compiled effect that have no recording yet."""
    return [name for name in names if name in _known and not (folder() / f"{name}.png").is_file()]


def simulate(run: dict) -> list[np.ndarray]:
    """Every picture of the run from the page's gas solver. Needs a graphics card the browser may compute on."""
    from .stage import ORIGIN, computing

    x, y, z = run["grid"]
    preset = run["preset"]
    got: dict[int, np.ndarray] = {}

    def picture(route):
        number = int(route.request.url.rsplit("/", 1)[1])
        got[number] = np.frombuffer(route.request.post_data_buffer, "<u2").reshape(z, y, x, 2)
        route.fulfill(status=204, body="")

    def work():
        with computing(PATIENCE) as page:
            page.route(ORIGIN + "/picture/*", picture)
            return page.evaluate("job => StudioReview.simulate(job)", {**run, "emulated": EMULATED})

    try:
        # Playwright wants a thread that nothing else of it runs on.
        with ThreadPoolExecutor(1) as pool:
            said = pool.submit(work).result()
    except Exception as exc:
        raise Problem(502, tr("气体模拟没有完成：{reason}", reason=str(exc).splitlines()[0][:200]), code="VFX_GAS") from exc
    if said["noCard"]:
        raise Problem(503, tr("模拟气体需要一块浏览器能用来计算的显卡（WebGPU），这台电脑上没有找到：{reason}", reason=said["noCard"][:200]), code="VFX_GAS_NO_CARD")
    return [got[i] for i in range(preset["frames"] + preset["overlap"])]
