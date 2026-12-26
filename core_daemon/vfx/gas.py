"""The fluid that a design describes by numbers, a gas or, with cohesion, matter heavier than the air: simulated once on the graphics card, then a recording like any other.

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
from pathlib import Path

import numpy as np
from PIL import Image

from .. import headless, installed_browser
from ..const import const
from ..i18n import tr
from ..presets import store as preset_store
from ..store import Problem, default_root
from ..workflow import procs

VERSION = 2  # part of every name: raise it when the same numbers would give another picture
CELLS = 3_300_000  # simulated cells in the box, eight for every stored voxel
LONGEST = 256  # simulated cells along one side: every graphics card takes that much in a 3D texture, and some take no more
PICTURES = (8, 28)  # stored pictures of a recording, without the last one of a loop, which repeats the first
RATE = 40  # pictures per second as long as they fit
FADE = 5  # voxels over which the gas thins out before a side of the box
OVERLAP = 6  # pictures over which the end of a loop runs into its beginning
EMULATED = False  # whether the processor may imitate a missing graphics card: only for a handful of cells, as in the tests

_known: dict[str, dict] = {}
_folder: list[Path] = []
_running = threading.Lock()
_asking = threading.Lock()  # apart from the above: whether there is a card is known while a simulation runs
_card: list[str] = []


def attach(root: Path) -> None:
    """Where recordings are kept: the library of the running daemon."""
    _folder[:] = [Path(root) / "vfx_gas"]


def folder() -> Path:
    return _folder[0] if _folder else default_root() / "vfx_gas"


def cells(size, heavy: float = 0) -> tuple[int, list[int]]:
    """Simulated cells along the longest side, and along every side, as the solvers of src/vfxSim lay them out. `heavy`: share of
    the box that is full of matter. A full cell of it takes as much memory as eleven cells of gas, an empty one less than one."""
    step = max((math.prod(size) * max(1, 0.75 + 11 * heavy) / CELLS) ** (1 / 3), max(size) / LONGEST)
    longest = max(8, math.floor(max(size) / step / 8 + 1e-6) * 8)
    step = max(size) / longest
    return longest, [max(8, 8 * math.floor(side / step / 8 + 0.5)) for side in size]


def job(size, field) -> dict:
    """The run behind one recording: the numbers of a design as the physics of src/vfxSim/params.ts."""
    source, swirl, steady, heavy = field["source"], field["turbulence"], field["steady"], field["cohesion"] > 0
    pictures = min(PICTURES[1], max(PICTURES[0], round(field["seconds"] * RATE)))
    fastest = max(math.hypot(*field["velocity"]) + field["outward"], math.sqrt(2 * abs(field["lift"]) * size[1]), 0.5)
    # Long enough for the gas to cross the box a few times.
    warmup = min(4.0, max(0.4, 2.5 * max(size) / fastest)) if steady else 0
    fed = min(field["life"], warmup + 2 * field["seconds"] if steady else field["open"] * field["seconds"])
    longest, sides = cells(size, _poured(size, field, fed) / math.prod(size) if heavy else 0)
    return dict(cells=longest, grid=[n // 2 for n in sides], physics=dict(
        domain=list(size), fps=pictures / field["seconds"], frames=pictures, loop=steady, overlap=OVERLAP if steady else 0,
        warmup=warmup, seed=field["seed"],
        source=dict(shape=source["type"], centre=[size[0] / 2, field["height"], size[2] / 2], radius=source["radius"],
                    halfHeight=source.get("thickness", 0) / 2, inner=source["inner"], patches=field["patches"], edgeNoise=0.8,
                    noiseScale=field["grain"], velocity=list(field["velocity"]), radial=field["outward"], expansion=field["swell"],
                    end=-1 if steady else field["open"] * field["seconds"]),
        air=dict(lift=field["lift"], life=field["life"], drag=field["drag"]),
        swirl=dict(vorticity=0.2, reference=0.6, disturbance=0.25 * swirl["strength"], disturbanceBlock=0.3 * swirl["size"],
                   turbulence=swirl["strength"], turbulenceScale=swirl["size"], turbulenceSpeed=0.5),
        **(dict(heavy=dict(cohesion=field["cohesion"], volume=_poured(size, field, fed, 2 * max(size) / longest))) if heavy else {}),
        solver=dict(cfl=1.5, maxSubsteps=24, vcycles=2, smooth=2, coarseSweeps=16)))


def _poured(size, field, seconds, least=0.0) -> float:
    """The most matter that can be in the box at once, in cubic metres: what fills the source, and what leaves it while it feeds
    the box for so long. No source is smaller than `least`."""
    source, speed, r = field["source"], field["velocity"], max(field["source"]["radius"], least)
    level = math.hypot(speed[0], speed[2])
    if source["type"] == "disc":
        high = max(source["thickness"], least)
        filled, flows = math.pi * r * r * high, math.pi * r * r * abs(speed[1]) + 2 * r * high * level + 2 * math.pi * r * high * field["outward"]
    else:
        filled, flows = 4 / 3 * math.pi * r ** 3, math.pi * r * r * math.hypot(level, speed[1]) + 4 * math.pi * r * r * field["outward"]
    return min(math.prod(size), filled + (flows + field["swell"] * filled) * seconds)


def entry(name: str, run: dict) -> dict:
    """What a player has to know about the recording. The last picture of a loop is its first one again."""
    physics = run["physics"]
    return dict(file=f"{name}.png", size=run["grid"], frames=physics["frames"] + bool(physics["loop"]))


def name_of(run: dict) -> str:
    def plain(value):  # 1 and 1.0 are one number: a design that has been through a browser has the first where Python has the second
        if isinstance(value, dict):
            return {key: plain(part) for key, part in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(part) for part in value]
        return float(value) if type(value) is int else value

    raw = json.dumps(plain([VERSION, run]), sort_keys=True, separators=(",", ":"))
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
    if ours := _shipped(name):
        return ours.read_bytes()
    path = folder() / f"{name}.png"
    if not path.is_file():
        with procs.turn(_running):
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
    held, keep = path.stat().st_size, const("disk.gas")  # the ones used longest ago go first
    for _, size, old in rows:
        held += size
        if held > keep:
            old.unlink(missing_ok=True)


def pictures(run: dict, frames: list[np.ndarray]) -> np.ndarray:
    """What the gas is worth in every picture [z][y][x] as the atlas players read: lines of X within Z, pictures below each
    other. Red is for a layer that shines and green for one that is lit, blue is what reaches a voxel of the key light."""
    physics = run["physics"]
    x, y, z = run["grid"]
    count, over = physics["frames"], physics["overlap"]
    gas = np.stack(frames).astype("f4") / 65535
    for i in range(over):
        near = (i + 0.5) / over
        gas[i] = gas[i] * near + gas[count + i] * (1 - near)
    gas = gas[:count]

    # What leaves the box thins out before it reaches a side, or the side would show as a cut.
    def side(n, both):
        way = np.minimum(np.arange(n), n - 1 - np.arange(n)) if both else n - 1 - np.arange(n)
        return np.clip(way / min(FADE, n / 4), 0, 1) ** 1.5

    gas *= (side(z, True)[:, None, None] * side(y, False)[None, :, None] * side(x, True)[None, None, :])[None].astype("f4")
    if physics["loop"]:
        gas = np.concatenate([gas, gas[:1]])
    return np.concatenate([_lit(picture).reshape(y, z * x, 3) for picture in gas])


def _lit(gas: np.ndarray) -> np.ndarray:
    """One picture [z][y][x] as [y][z][x][3], with the key light from above and one side worked out."""
    z, y, x = gas.shape
    step = 15.36 / x  # how much a full voxel takes from the light, the same over the whole box at every size
    depth = np.zeros_like(gas)
    for row in reversed(range(y - 1)):
        previous = depth[:, row + 1] + step * gas[:, row + 1]
        depth[:-1, row, 1:] = 0.5 * (previous[:-1, 1:] + previous[1:, :-1])
    edge = np.clip(gas / 0.046, 0, 1)
    light = np.exp(-depth) * edge * edge * (3 - 2 * edge)
    return (np.clip(np.stack([gas, gas, light], axis=-1), 0, 1) * 255 + 0.5).astype("uint8").transpose(1, 0, 2, 3)


def at_sides(name: str) -> float:
    """Share of the four upright sides where gas still shows, over all pictures: there the box shows as a straight cut.
    Looks where the fade towards the side begins."""
    x, y, z = _known[name]["grid"]
    with Image.open(io.BytesIO(png(name))) as im:
        gas = np.asarray(im)[..., 0].reshape(-1, y, z, x)
    i, k = min(FADE, x // 4), min(FADE, z // 4)
    sides = np.concatenate([side.reshape(-1) for side in (gas[..., i], gas[..., -1 - i], gas[:, :, k], gas[:, :, -1 - k])])
    return float((sides > 25).mean())


def obstacle(again: bool = False) -> Problem | None:
    """What keeps this computer from simulating, None when nothing does. The answer about its graphics card takes the start
    of a browser and is kept. `again` asks anew after a no: the user may have put right what was missing."""
    with procs.turn(_asking):
        if again and _card and _card[0]:
            _card.clear()
        if not _card:
            try:
                _card.append(_computed(lambda page: page.evaluate("emulated => StudioReview.noCard(emulated)", EMULATED), "wait.page"))
            except Problem as exc:  # a browser that did not start may do so the next time
                return exc
        return _refused(_card[0]) if _card[0] else None


def check(names, again: bool = False) -> None:
    """Raises when these gases have to be simulated and this computer cannot. Nothing else is shown in their place."""
    if names and (problem := obstacle(again)):
        raise problem


def _refused(reason: str) -> Problem:
    return Problem(503, tr("模拟气体需要一块浏览器能用来计算的显卡（WebGPU），这台电脑上没有找到：{reason}", reason=reason), code="VFX_GAS_NO_CARD")


def _computed(work, limit: str):
    """`stage.computing`, whose failures say what did not work."""
    from . import stage

    try:
        return stage.computing(work, limit)
    except Exception as exc:
        reason = tr("没有找到 Edge 或 Chrome，请先安装其中一个") if isinstance(exc, installed_browser.BrowserMissing) else str(exc).splitlines()[0]
        raise headless.problem(exc, 502, tr("气体模拟没有完成：{reason}", reason=reason), "VFX_GAS") from exc


def _shipped(name: str) -> Path | None:
    """The recording that came with a finished effect of the app, which shows on any computer."""
    return next(preset_store.BUNDLED.glob(f"vfx/*/gas/{name}.png"), None)


def missing(names) -> list[str]:
    """Those of the simulated gases in a compiled effect that have no recording yet."""
    return [name for name in names if name in _known and not _shipped(name) and not (folder() / f"{name}.png").is_file()]


def simulate(run: dict) -> list[np.ndarray]:
    """Every picture of the run from the page's gas solver. Needs a graphics card the browser may compute on."""
    from .stage import ORIGIN

    x, y, z = run["grid"]
    physics = run["physics"]
    got: dict[int, np.ndarray] = {}

    def picture(route):
        number = int(route.request.url.rsplit("/", 1)[1])
        got[number] = np.frombuffer(route.request.post_data_buffer, "<u2").reshape(z, y, x)
        route.fulfill(status=204, body="")

    def work(page):
        page.route(ORIGIN + "/picture/*", picture)
        return page.evaluate("job => StudioReview.simulate(job)", {**run, "emulated": EMULATED})

    said = _computed(work, "wait.program")
    if said["noCard"]:
        raise _refused(said["noCard"])
    return [got[i] for i in range(physics["frames"] + physics["overlap"])]
