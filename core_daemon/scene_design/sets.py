"""Builds a set once for the view, the stills and every engine: one model, the picture of its sky and the list of its lights."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import shared_files
from ..i18n import tr
from ..store import Problem, Store
from ..vfx import stage
from ..workflow import procs
from . import backdrop, below, clouds, grain, schema, skins, sky, spread, terrain
from .color import LUMINANCE, of_luminance_one, temperature, written
from .cover import Cover
from .glb import Glb
from .relief import ENDS, Relief

BUILDER = 32  # goes up when the same set gives other files, or `surround` in src/scene/picture/picture.ts another light
KEPT = 40  # sets that stay on disk
AROUND, AROUND_HEIGHT = "around.hdr", 256
FILES = {"set.glb": "model/gltf-binary", "sky.hdr": "image/vnd.radiance", "built.json": "application/json"}
FAR = 1000.0  # metres to the sun in the list of lights
# What a person is told about a set. Its file holds the name and the values, so that it reads the same in every language.
NOTES = {
    "no-room": lambda: tr("地面中间平的部分占满了整块地，起伏没有地方出现；把 ground.size 加大或把 relief.flat 减小"),
    "too-small": lambda **values: tr("地面有 {size} 米大，间距 {scale} 米的起伏只在离中间 {far} 米以内做得出来；把 relief.scale 加大或把 ground.size 减小", **values),
    "many": lambda **values: tr("布景里的物体一共有 {n} 百万个三角形，画面会变慢", **values),
    "plainer": lambda **values: tr("散布的模型少了一部分材质效果（{names}），看起来会和单独放进场景时不一样", **values),
    "bare": lambda **values: tr("散布的模型「{names}」里有线条或点，它们没有表面，布景里不会出现", **values),
    "no-sun": lambda: tr("全景图里没有一处亮到能投出影子，需要影子时在 lights 里加一盏灯"),
}
_building = threading.Lock()
_painter = ThreadPoolExecutor(1, thread_name_prefix="set-far")


@dataclass(frozen=True)
class Built:
    digest: str
    folder: Path

    @property
    def about(self) -> dict[str, Any]:
        """What `built.json` says, its notes in the language of the request."""
        about = json.loads(shared_files.read_text(self.folder / "built.json"))
        return {**about, "notes": [NOTES[name](**values) for name, values in about["notes"]]}

    def file(self, name: str) -> Path:
        return self.folder / name


def around(built: Built) -> Path:
    """`around.hdr`, laid out like sky.hdr: the light from all around in the middle of a set, which is the sky and what the ground and
    the walls send back of it and of the lamps, times the exposure. The picture of the app lights everything with it, and an engine
    has nothing that finds the same. Made when it is asked for the first time."""
    file = built.file(AROUND)
    if not file.is_file():
        seen = radiance(stage.around(built, AROUND_HEIGHT))
        fresh = file.with_name(f".{uuid.uuid4().hex}")
        fresh.write_bytes(seen)
        fresh.replace(file)
    return file


def folder(store: Store) -> Path:
    return store.root / "scene_sets"


def digest(set_: dict[str, Any]) -> str:
    """The same for the same set and the same builder. The files of a set are in it: models and pictures go by names made from their content."""
    return hashlib.sha256(_said([BUILDER, set_]).encode()).hexdigest()[:32]


def _said(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def find(store: Store, digest: str) -> Built | None:
    place = folder(store) / digest
    return Built(digest, place) if all((place / name).is_file() for name in FILES) else None


def build(store: Store, set_: dict[str, Any]) -> Built:
    """The files of a set. What was built before is not built again."""
    schema.refuse(schema.set_problems(set_))
    name = digest(set_)
    with procs.turn(_building):
        if done := find(store, name):
            return done
        home = folder(store)
        home.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=home, prefix=".new-", ignore_cleanup_errors=True) as fresh:
            try:
                made = _made(store, set_)
            except BaseException:
                for kept in KEPT_PARTS:  # one of them may hold a picture that failed
                    kept.cache_clear()
                raise
            for file, data in made.items():
                (Path(fresh) / file).write_bytes(data)
            shutil.rmtree(home / name, ignore_errors=True)
            shutil.copytree(fresh, home / name, dirs_exist_ok=True)
        _forget(home, name)
    return Built(name, home / name)


def _forget(home: Path, newest: str) -> None:
    done = sorted((p for p in home.iterdir() if p.is_dir() and p.name != newest), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in done[KEPT - 1:]:
        shutil.rmtree(old, ignore_errors=True)


def _made(store: Store, set_: dict[str, Any]) -> dict[str, bytes]:
    with ThreadPoolExecutor(1) as pool:
        air = pool.submit(procs.carried(_sky), store, _said(set_["sky"]), tuple(skins.mean_of(store, set_["ground"]["material"]).tolist()))
        glb, nodes, bounds, notes, rough = _model(store, _said({k: set_.get(k) for k in ("ground", "back", "spread", "solids")}))
        raw = air.result()
    procs.check_stop()
    notes = [*notes, *([name, {}] for name in raw.notes)]
    lights = [_light(row) for row in set_["lights"]]
    if raw.sun:
        lights.insert(0, _sun(raw.sun))
    seen, material = raw.picture, set_["ground"]["material"]
    if raw.lost is not None:
        suns, color = [light for light in lights if light["type"] == "sun"], skins.mean_of(store, material)
        seen = np.concatenate([seen[:sky.HALF], below.ground(seen, suns, color=color, rough=rough, metal=material["metal"], lost=raw.lost)])
    scale = _scale(seen)
    haze = _haze(set_.get("haze"), seen, lights)
    procs.check_stop()
    if haze:
        seen = sky.through_haze(seen, None if haze["sky"] else haze["color"], haze["density"], haze["falloff"])
        haze["color"] = [float(f"{c:.5g}") for c in haze["color"] / scale]
    procs.check_stop()
    finish = set_["finish"]
    about = dict(
        scale=scale, lights=lights, haze=haze, finish=dict(exposure=finish["exposure"], bloom=finish.get("bloom") or 0, vignette=finish.get("vignette") or 0),
        nodes=nodes, bounds=bounds, notes=notes)
    return {"set.glb": glb, "sky.hdr": radiance(seen / scale), "built.json": json.dumps(about, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()}


def _half(ground: dict[str, Any], back: dict[str, Any] | None) -> float:
    """From the middle to where nothing of the ground is left; it reaches the wall."""
    return max(ground["size"] / 2, back["radius"] / terrain.FADES if back else 0)


def _skin_of_back(store: Store, back: dict[str, Any]) -> skins.Skin:
    return skins.of(store, back["material"], (backdrop.wall(grain.cell_of(back["material"]), back).level,))


@functools.lru_cache(maxsize=2)
def _sky(store: Store, said: str, ground: tuple[float, ...]) -> sky.Sky:
    return sky.make(json.loads(said), np.array(ground), store)


@functools.lru_cache(maxsize=3)
def _land(said: str, half: float) -> Relief:
    return Relief(json.loads(said), half)


def land_of(set_: dict[str, Any]) -> Relief:
    """How high the ground of a set is anywhere."""
    return _land(_said(set_["ground"].get("relief")), _half(set_["ground"], set_.get("back")))


@functools.lru_cache(maxsize=1)
def _floor(store: Store, said: str, half: float) -> tuple[Cover, Future[skins.Level] | None]:
    """The ground without its mesh, and the picture of its far part. A set whose copies or wall are being tried out keeps it."""
    ground = json.loads(said)
    with ThreadPoolExecutor(1) as pool:
        land = pool.submit(procs.carried(_land), _said(ground.get("relief")), half)
        skin = skins.of(store, ground["material"], terrain.levels_of(grain.cell_of(ground["material"]), half))
    cover = Cover(skin, land.result(), terrain.cell_edge(skin, half, bool(land.result().relief)))
    return cover, _painter.submit(procs.carried(cover.picture)) if cover.shows_far(half) else None


@functools.lru_cache(maxsize=2)
def _model(store: Store, said: str) -> tuple[bytes, list[dict[str, Any]], list[list[float]], list[list], float]:
    """The model file, its nodes, its lowest and highest corner, notes, and how rough its ground is from afar. A set whose lamps or finish
    are being tried out keeps it."""
    set_, glb, notes = json.loads(said), Glb(), []
    ground, back = set_["ground"], set_["back"]
    half, relief = _half(ground, back), ground.get("relief")
    with ThreadPoolExecutor(1) as pool:
        behind = pool.submit(procs.carried(_skin_of_back), store, back) if back else None
        cover, far = _floor(store, _said(ground), half)
    if relief and relief["height"]:
        ends, reach = ENDS[0] * half, cover.land.reach(relief["scale"])
        if relief["flat"] >= ends:
            notes.append(["no-room", {}])
        elif reach < ends:
            notes.append(["too-small", dict(size=round(2 * half), scale=f"{relief['scale']:g}", far=round(reach))])
    procs.check_stop()
    nodes, boxes = [dict(name="ground", shadow=True)], [terrain.put(glb, "ground", cover, half, terrain.FADES * half, far)]
    if back:
        nodes.append(dict(name="back", shadow=False))
        boxes.append(backdrop.put(glb, "back", behind.result(), back))
    triangles, lost, bare = 0, set(), set()
    for what, put in (("spread", spread.dealt), ("solids", spread.placed)):
        for i, row in enumerate(set_[what] or ()):
            procs.check_stop()
            made = put(glb, f"{what}-{i}", store, row, cover.land)
            nodes += [dict(name=name, shadow=True, **({"model": True} if row.get("asset") else {})) for name in made.names]
            lost |= made.lost
            bare |= made.bare
            boxes.append((made.low, made.high))
            triangles += made.triangles
    if triangles > spread.MANY:
        notes.append(["many", dict(n=round(triangles / 1e6, 1))])
    if lost:
        notes.append(["plainer", dict(names=", ".join(sorted(lost)))])
    if bare:
        notes.append(["bare", dict(names="、".join(sorted(bare)))])
    for picture in (far, *cover.skin.levels):  # the ground is kept: none of its pictures may still end with this run
        if picture:
            picture.result()
    corners = [np.round(np.min([b[0] for b in boxes], 0), 3).tolist(), np.round(np.max([b[1] for b in boxes], 0), 3).tolist()]
    return glb.bytes(), nodes, corners, notes, cover.skin.rough_from_afar


KEPT_PARTS = (skins._of, clouds._block, _sky, _land, _floor, _model)


def _sun(sun: dict[str, Any]) -> dict[str, Any]:
    strength = float(sun["light"] @ LUMINANCE)
    return dict(id=schema.SKY_SUN, type="sun", color=_rounded(of_luminance_one(sun["light"])), strength=float(f"{strength:.5g}"), shadow=True,
                at=_rounded(sky.direction(sun["height"], sun["side"]) * FAR), to=[0.0, 0.0, 0.0],
                size=round(2 * FAR * math.tan(math.radians(sun["width"] / 2)), 3))


def _rounded(values: np.ndarray) -> list[float]:
    return np.round(values, 5).tolist()


def _scale(picture: np.ndarray) -> float:
    """A power of ten that brings the light of the sky near 1, where every engine keeps it exactly."""
    mean = float((sky.light_on_ground(picture) @ LUMINANCE) / math.pi)
    return 10.0 ** round(math.log10(mean)) if mean > 0 else 1.0


def radiance(picture: np.ndarray) -> bytes:
    done, raw = cv2.imencode(".hdr", picture[..., ::-1].astype("f4"))
    if not done:
        raise Problem(500, tr("天空图片没有写成"), code="SCENE_SET")
    return raw.tobytes()


def pixels(file: Path) -> np.ndarray:
    """What `radiance` wrote."""
    return cv2.imdecode(np.frombuffer(file.read_bytes(), "u1"), cv2.IMREAD_UNCHANGED)[..., ::-1]


def _light(row: dict[str, Any]) -> dict[str, Any]:
    color = temperature(row["kelvin"]) if row.get("kelvin") is not None else written(row["color"])
    if not color.any():
        raise Problem(422, tr("灯 {id} 的颜色是黑色，照不出光", id=row["id"]), code="SCENE_FORMAT")
    kept = {k: row[k] for k in ("at", "to", "size", "angle", "range") if row.get(k) is not None}
    return dict(id=row["id"], type=row["type"], color=_rounded(of_luminance_one(color)), strength=row["strength"], shadow=row["shadow"], **kept)


def _haze(haze: dict[str, Any] | None, picture: np.ndarray, lights: list[dict[str, Any]]) -> dict[str, Any] | None:
    """`color`: cd/m2 of the haze where nothing shines through it. `density`: share lost per metre, as the exponent of the distance."""
    if not haze:
        return None
    if haze["color"] == "sky":
        color = sky.horizon(picture).mean(0)
    else:
        # Fine white drops send on what comes from everywhere: the mean of the sky, and the sun spread over all directions.
        level = sky.mean_light(picture) @ LUMINANCE + sum(light["strength"] for light in lights if light["type"] == "sun") / (4 * math.pi)
        color = written(haze["color"]) * level
    return dict(color=color, sky=haze["color"] == "sky", density=float(f"{-math.log(max(1 - haze['density'], 1e-6)):.6g}"), falloff=haze["falloff"])
