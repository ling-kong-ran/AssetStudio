"""The fluid that a design describes by numbers, a gas or, with cohesion, matter heavier than the air: simulated once, then a
recording like any other.

The compiler names the recording after everything that shapes it, so the same numbers never run twice and a change of
one number never shows an old picture. A gas is simulated by src/vfxSim on the graphics card, in the page behind stage.py in a
browser without a window; matter by Blender's fluid solver, in scripts/blender_fluid.py. Players only ever see the recording.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, PngImagePlugin

from .. import blender, headless
from ..const import const
from ..i18n import tr
from ..presets import store as preset_store
from ..store import Problem, default_root
from ..workflow import procs
from . import curves

VERSION = 2  # part of every name: raise it when the same numbers would give another picture
CELLS = 3_300_000  # simulated cells in the box, eight for every stored voxel
LONGEST = 256  # simulated cells along one side: every graphics card takes that much in a 3D texture, and some take no more
PICTURES = (8, 28)  # stored pictures of a recording whose design does not say how many, without the last one of a loop, which repeats the first
RATE = 40  # of these per second as long as they fit
TALLEST = 16384  # pixels: the pictures lie below each other in one file, and Unity reads no higher one
FADE = 5  # voxels over which the gas thins out before a side of the box
OVERLAP = 6  # pictures over which the end of a loop runs into its beginning
THROWN = 1  # part of the name of all matter: raise it when Blender or its script would give another picture
COURSE = 64  # numbers of the course of a second substance, as in src/vfxSim/params.ts
PNG, FLOW = ".png", ".flow.png"  # what is kept of a simulation: its pictures, and how fast the fluid moves in them
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "blender_fluid.py"
EMULATED = False  # whether the processor may imitate a missing graphics card: only for a handful of cells, as in the tests

_known: dict[str, dict] = {}
_library: list = []  # the store of the running daemon
_running = threading.Lock()
_asking = threading.Lock()  # apart from the above: whether there is a card is known while a simulation runs
_card: list[str] = []


class Recording(NamedTuple):
    """What the solver hands over: arrays [picture, z, y, x], with the pictures by which a loop runs over its end."""

    value: np.ndarray  # 16 bits, 65535 for 1
    second: np.ndarray | None  # the same of the second substance
    flow: np.ndarray  # [..., 3] m/s along x, y and z, in voxels twice as long


def attach(store) -> None:
    """The library of the running daemon: recordings are kept there, and its settings say where Blender is."""
    _library[:] = [store]


def folder() -> Path:
    return (Path(_library[0].root) if _library else default_root()) / "vfx_gas"


def cells(size) -> tuple[int, list[int]]:
    """Simulated cells of a gas along the longest side, and along every side, as src/vfxSim lays them out."""
    step = max((math.prod(size) / CELLS) ** (1 / 3), max(size) / LONGEST)
    longest = max(8, math.floor(max(size) / step / 8 + 1e-6) * 8)
    step = max(size) / longest
    return longest, [max(8, 8 * math.floor(side / step / 8 + 0.5)) for side in size]


def job(size, field) -> dict:
    """The run behind one recording: the numbers of a design as the physics of src/vfxSim/params.ts, or as the job of
    scripts/blender_fluid.py for what has cohesion."""
    source, swirl, steady = field["source"], field["turbulence"], field["steady"]
    pictures = field.get("pictures") or min(PICTURES[1], max(PICTURES[0], round(field["seconds"] * RATE)))
    fastest = max(math.hypot(*field["velocity"]) + field["outward"], math.sqrt(2 * abs(field["lift"]) * size[1]), 0.5)
    # Long enough for the fluid to cross the box a few times.
    warmup = min(4.0, max(0.4, 2.5 * max(size) / fastest)) if steady else 0
    second = field.get("second")
    course = [round(float(v), 5) for v in curves.curve(second["amount"], np.linspace(0, 1, COURSE))] if second else None
    longest, sides = cells(size)
    grain = max(field["grain"], 2 * max(size) / longest)  # what is finer than a voxel cannot be told apart, and takes memory all the same
    if field["cohesion"]:
        grid, fps = [n // 2 for n in sides], pictures / field["seconds"]
        return dict(grid=grid, physics=dict(frames=pictures, loop=steady, overlap=OVERLAP if steady else 0), thrown=dict(
            version=THROWN, grid=grid, cell=2 * max(size) / longest, fps=fps, first=round(warmup * fps), pictures=pictures + (OVERLAP if steady else 0),
            seed=field["seed"], source=source, height=field["height"], open=-1 if steady else field["open"] * field["seconds"],
            patches=field["patches"], grain=grain, velocity=list(field["velocity"]), outward=field["outward"], lift=field["lift"],
            cohesion=field["cohesion"],
            substances=[dict(life=field["life"], course=[1, 0]), *([dict(life=second["life"], course=course)] if second else [])]))
    return dict(cells=longest, grid=[n // 2 for n in sides], physics=dict(
        domain=list(size), fps=pictures / field["seconds"], frames=pictures, loop=steady, overlap=OVERLAP if steady else 0,
        warmup=warmup, seed=field["seed"],
        source=dict(shape=source["type"], centre=[size[0] / 2, field["height"], size[2] / 2], radius=source["radius"],
                    halfHeight=source.get("thickness", 0) / 2, inner=source["inner"], patches=field["patches"], edgeNoise=0.8,
                    noiseScale=grain, velocity=list(field["velocity"]), radial=field["outward"], expansion=field["swell"],
                    end=-1 if steady else field["open"] * field["seconds"]),
        air=dict(lift=field["lift"], life=field["life"], drag=field["drag"]),
        **(dict(second=dict(life=second["life"], lift=second["lift"], course=course)) if second else {}),
        swirl=dict(vorticity=0.2, reference=0.6, disturbance=0.25 * swirl["strength"], disturbanceBlock=0.3 * swirl["size"],
                   turbulence=swirl["strength"], turbulenceScale=swirl["size"], turbulenceSpeed=0.5),
        solver=dict(cfl=1.5, maxSubsteps=24, vcycles=2, smooth=2, coarseSweeps=16)))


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
    return _kept(name, PNG).read_bytes()


def flow(name: str) -> np.ndarray:
    """How fast a remembered fluid moves in every picture, [picture, y, z, x, 3] in m/s, simulated now like its pictures."""
    x, y, z = (n // 2 for n in _known[name]["grid"])
    with Image.open(_kept(name, FLOW)) as im:
        way, fastest = np.asarray(im, "f4") / 127.5 - 1, float(im.text["fastest"])
    return (np.sign(way) * way * way * fastest).reshape(-1, y, z, x, 3)


def speed_at(flow: np.ndarray, moment: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The speeds in between: at pictures `moment` and places [n, 3] of the box, each from 0 to 1 along x, y and z."""
    pictures, y, z, x = flow.shape[:4]
    at = np.concatenate([moment[:, None], np.clip(places[:, [1, 2, 0]] * (y, z, x) - 0.5, 0, None)], 1)
    top = np.array([pictures, y, z, x]) - 1
    low = np.minimum(np.floor(at).astype(int), top)
    share = np.minimum(at - low, 1)
    out = np.zeros((len(at), 3))
    for corner in range(16):
        side = np.array([corner >> k & 1 for k in range(4)])
        weight = np.prod(np.where(side, share, 1 - share), axis=1)
        out += weight[:, None] * flow[tuple(np.minimum(low + side, top).T)]
    return out


def _kept(name: str, end: str) -> Path:
    if ours := _shipped(name, end):
        return ours
    path = folder() / f"{name}{end}"
    if not path.is_file():
        with procs.turn(_running):
            if not path.is_file():
                run = _known[name]
                recording = simulate(run)
                keep(name, pictures(run, recording), *speeds(run, recording))
    path.touch()
    return path


def keep(name: str, atlas: np.ndarray, way: np.ndarray, fastest: float) -> None:
    said = PngImagePlugin.PngInfo()
    said.add_text("fastest", f"{fastest:g}")
    ours = {folder() / f"{name}{FLOW}": (way, said), folder() / f"{name}{PNG}": (atlas, None)}
    folder().mkdir(parents=True, exist_ok=True)
    for path, (picture, words) in ours.items():
        part = path.with_suffix(".part")
        Image.fromarray(picture).save(part, "PNG", compress_level=5, pnginfo=words)
        part.replace(path)
    rows = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in folder().glob("simulated_*.png") if p not in ours), reverse=True)
    held, keep = sum(path.stat().st_size for path in ours), const("disk.gas")  # the ones used longest ago go first
    for _, size, old in rows:
        held += size
        if held > keep:
            old.unlink(missing_ok=True)


def _closed(run: dict, taken: np.ndarray) -> np.ndarray:
    """The pictures of a run without those beyond its end, into whose beginning a loop runs instead, with its first one again at the end."""
    count, over = run["physics"]["frames"], run["physics"]["overlap"]
    out = taken[:count].astype("f4")
    for i in range(over):
        near = (i + 0.5) / over
        out[i] = out[i] * near + taken[count + i] * (1 - near)
    return np.concatenate([out, out[:1]]) if run["physics"]["loop"] else out


def speeds(run: dict, recording: Recording) -> tuple[np.ndarray, float]:
    """How fast the fluid moves, laid out like its pictures: red, green and blue along x, y and z, 0 in the middle, as the root of
    their share of the fastest of all, which comes with it in m/s. So slow ones are kept more finely."""
    way = _closed(run, recording.flow)
    x, y, z = (n // 2 for n in run["grid"])
    fastest = max(float(np.abs(way).max()), 1e-3)
    held = np.sign(way) * np.sqrt(np.abs(way) / fastest)
    return ((held + 1) * 127.5 + 0.5).astype("uint8").transpose(0, 2, 1, 3, 4).reshape(-1, z * x, 3), fastest


def pictures(run: dict, recording: Recording) -> np.ndarray:
    """What the gas is worth in every picture as the atlas players read: lines of X within Z, pictures below each other. Red is for a
    layer that shines and green for one that is lit, which are two substances or the same, blue is what reaches a voxel of the key light."""
    x, y, z = run["grid"]

    # What leaves the box thins out before it reaches a side, or the side would show as a cut.
    def side(n, both):
        way = np.minimum(np.arange(n), n - 1 - np.arange(n)) if both else n - 1 - np.arange(n)
        return np.clip(way / min(FADE, n / 4), 0, 1) ** 1.5

    within = (side(z, True)[:, None, None] * side(y, False)[None, :, None] * side(x, True)[None, None, :])[None].astype("f4") / 65535
    shines = _closed(run, recording.value) * within
    lit = shines if recording.second is None else _closed(run, recording.second) * within
    return np.concatenate([_lit(*both).reshape(y, z * x, 3) for both in zip(shines, lit)])


def _lit(shines: np.ndarray, gas: np.ndarray) -> np.ndarray:
    """One picture [z][y][x] as [y][z][x][3], with the key light from above and one side worked out for what is lit."""
    z, y, x = gas.shape
    step = 15.36 / x  # how much a full voxel takes from the light, the same over the whole box at every size
    depth = np.zeros_like(gas)
    for row in reversed(range(y - 1)):
        previous = depth[:, row + 1] + step * gas[:, row + 1]
        depth[:-1, row, 1:] = 0.5 * (previous[:-1, 1:] + previous[1:, :-1])
    edge = np.clip(gas / 0.046, 0, 1)
    light = np.exp(-depth) * edge * edge * (3 - 2 * edge)
    return (np.clip(np.stack([shines, gas, light], axis=-1), 0, 1) * 255 + 0.5).astype("uint8").transpose(1, 0, 2, 3)


def at_sides(name: str) -> float:
    """Share of the four upright sides where gas still shows, over all pictures: there the box shows as a straight cut.
    Looks where the fade towards the side begins."""
    x, y, z = _known[name]["grid"]
    with Image.open(io.BytesIO(png(name))) as im:
        gas = np.asarray(im)[..., :2].max(-1).reshape(-1, y, z, x)
    i, k = min(FADE, x // 4), min(FADE, z // 4)
    sides = np.concatenate([side.reshape(-1) for side in (gas[..., i], gas[..., -1 - i], gas[:, :, k], gas[:, :, -1 - k])])
    return float((sides > 25).mean())


def obstacle(names, again: bool = False) -> Problem | None:
    """What keeps this computer from simulating these, None when nothing does. A gas needs a graphics card, matter needs Blender."""
    thrown = {name: "thrown" in _known[name] for name in names}
    if any(thrown.values()):
        try:
            blender.executable(*_library)
        except blender.NotInstalled as exc:
            return Problem(exc.status, tr("模拟抱成团的流体要用 Blender：{reason}", reason=str(exc)), code=exc.code)
    return None if all(thrown.values()) else _no_card(again)


def _no_card(again: bool) -> Problem | None:
    """The answer about the graphics card takes the start of a browser and is kept. `again` asks anew after a no: the user may
    have put right what was missing."""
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
    """Raises when these have to be simulated and this computer cannot. Nothing else is shown in their place."""
    if names and (problem := obstacle(names, again)):
        raise problem


def _refused(reason: str) -> Problem:
    return Problem(503, tr("模拟气体需要一块浏览器能用来计算的显卡（WebGPU），这台电脑上没有找到：{reason}", reason=reason), code="VFX_GAS_NO_CARD")


def _computed(work, limit: str):
    """`stage.computing`, whose failures say what did not work."""
    from . import stage

    try:
        return stage.computing(work, limit)
    except Exception as exc:
        raise headless.problem(exc, 502, tr("气体模拟没有完成：{reason}", reason=str(exc).splitlines()[0]), "VFX_GAS") from exc


def _shipped(name: str, end: str = PNG) -> Path | None:
    """The recording that came with a finished effect of the app, which shows on any computer."""
    return next(preset_store.BUNDLED.glob(f"vfx/*/gas/{name}{end}"), None)


def missing(names) -> list[str]:
    """Those of the simulated gases in a compiled effect that have no recording yet."""
    return [name for name in names if name in _known and not _shipped(name) and not (folder() / f"{name}.png").is_file()]


def simulate(run: dict) -> Recording:
    """The run from the solver it is written for."""
    return _thrown(run) if "thrown" in run else _gas(run)


def _thrown(run: dict) -> Recording:
    folder().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder(), prefix="thrown-", ignore_cleanup_errors=True) as work:
        job, out = Path(work) / "job.json", Path(work) / "out.npz"
        job.write_text(json.dumps(run["thrown"]), "utf8")
        try:
            blender.run(SCRIPT, [job, out], cwd=Path(work), what=tr("用 Blender 模拟流体"), writes=[out], store=_library[0] if _library else None)
        except blender.BlenderError as exc:
            raise Problem(exc.status, str(exc), code=exc.code or "VFX_GAS") from exc
        with np.load(out) as made:
            return Recording(made["value"], made["second"] if "second" in made else None, made["flow"])


def _gas(run: dict) -> Recording:
    """Needs a graphics card the browser may compute on."""
    from .stage import ORIGIN

    x, y, z = run["grid"]
    physics = run["physics"]
    voxels, got = x * y * z, {}

    def picture(route):  # as recordGas of src/vfxSim/recording.ts writes it
        raw, both = route.request.post_data_buffer, "second" in physics
        values = np.frombuffer(raw, "<u2", voxels * (1 + both)).reshape(-1, z, y, x)
        way = np.frombuffer(raw, "<f4", offset=values.nbytes).reshape(z // 2, y // 2, x // 2, 3)
        got[int(route.request.url.rsplit("/", 1)[1])] = values[0], values[1] if both else None, way
        route.fulfill(status=204, body="")

    def work(page):
        page.route(ORIGIN + "/picture/*", picture)
        return page.evaluate("job => StudioReview.simulate(job)", {**run, "emulated": EMULATED})

    said = _computed(work, "wait.program")
    if said["noCard"]:
        raise _refused(said["noCard"])
    taken = [got[i] for i in range(physics["frames"] + physics["overlap"])]
    return Recording(*(None if part[0] is None else np.stack(part) for part in zip(*taken)))
