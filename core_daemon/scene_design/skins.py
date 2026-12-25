"""What a material is made of in the model file: textures for near, middle and far, and the glTF materials that use them."""

from __future__ import annotations

import functools
import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..i18n import tr
from ..store import Problem, Store
from ..workflow import procs
from . import cells, grain, pictures
from .color import encoded, written
from .glb import SHINES, Glb

TIMES = 8  # cells of one level along the edge of a cell of the next
LEVELS = 3
LESS = 16  # points of a level that become one of the next
CHANGES = 0.22  # of the tone over larger stretches, for a grain of full contrast
GATHERS, SINKS = 0.8, 0.5  # share of what fills the low places that is missing in one stretch and more in another, and on hills and in hollows
DIM = 0.7  # how much darker the ground gets with the share of the sky that it sees, as an exponent
# What a picture may take, in bytes for each of its points; the quality goes down from the best until it fits.
ROOM = {"color": 0.2, "normal": 0.33, "rough": 0.18}
BEST, WORST = 90, 60
_encoders = ThreadPoolExecutor(3, thread_name_prefix="set-textures")


@dataclass(frozen=True)
class Level:
    """Encoded pictures: colour, slopes, and occlusion, roughness and metal in one."""

    color: bytes
    normal: bytes
    rough: bytes


@dataclass(frozen=True)
class Skin:
    """`mean`: share of light sent back, rgb. `cell`: edge of a cell of the finest level in metres, None without cells. Over larger
    stretches the tone goes up and down by `change`, and `share` of the ground, which looks like `fill`, becomes more or less than what
    is `bare`. As colours of vertices can only darken, the pictures are stored brighter by `room`. `uneven`: mean square of its slopes,
    `open`: mean share of the sky that reaches its points."""

    material: dict[str, Any]
    mean: np.ndarray
    cell: float | None = None
    tile: float = 1.0
    levels: tuple[Future[Level] | None, ...] = ()
    change: float = 0.0
    share: float = 0.0
    bare: np.ndarray | None = None
    fill: np.ndarray | None = None
    room: np.ndarray = field(default_factory=lambda: np.ones(3))
    uneven: float = 0.0
    open: float = 1.0

    @property
    def seed(self) -> int:
        return (self.material.get("grain") or {}).get("seed", 0)

    def covered(self, gathers, hollow=0.0, holds=1.0):
        """Share of the ground that is covered at a place. `gathers`: -1.5 to 1.5 for less and more, `hollow`: -1 on a back to 1 in a
        hollow, `holds`: the part that does not slide off."""
        return _covered(self.share, gathers, hollow) * holds

    def looks(self, light, covered=None, open_=1.0) -> np.ndarray:
        """rgb: share of light sent back where the tone is up by `light` and this share is covered. Where less of the sky is seen it
        is darker for both, sun and sky: what stands around takes the light that is sent to and fro."""
        times = (np.exp(self.change * light) * open_**DIM)[..., None].astype("f4")
        if covered is None or self.fill is None:
            return self.mean.astype("f4") * times
        bare = self.bare.astype("f4")
        return (bare + (self.fill.astype("f4") - bare) * np.asarray(covered, "f4")[..., None]) * times

    def dimmed(self, colour: np.ndarray) -> np.ndarray:
        """What the pictures are multiplied by to look like this colour."""
        return np.clip(colour / np.maximum(self.mean * self.room, 1e-6), 0, 1)

    def roughness(self, covered: np.ndarray | None) -> np.ndarray:
        """From so far away that slopes cannot be told apart: they are roughness then."""
        bare = (self.material["rough"] ** 4 + 0.5 * self.uneven) ** 0.25
        if covered is None:
            return np.full((8, 8), min(bare, 1), "f4")
        fill = self.material["grain"]["fill"]
        return np.clip(bare + ((fill["rough"] ** 4 + 0.05 * fill["bump"] ** 2) ** 0.25 - bare) * covered, 0, 1).astype("f4")

    @property
    def rough_from_afar(self) -> float:
        return float(self.roughness(None if self.fill is None else np.array(self.share)).mean())

    def put(self, glb: Glb, name: str, level: int, fades: bool, pictures: Level | None = None) -> int:
        """Adds the glTF material of one level, or of `pictures` made for a place."""
        made = {"name": f"{name}-{level}" + ("-rim" if fades else ""), **({"alphaMode": "BLEND"} if fades else {})}
        metal, glow = self.material["metal"], self.material.get("glow")
        if glow:
            glb.uses(SHINES)
            made |= {"emissiveFactor": np.round(written(glow["color"]), 6).tolist(), "extensions": {SHINES: {"emissiveStrength": glow["strength"]}}}
        if not self.levels and not pictures:
            return glb.material(**made, pbrMetallicRoughness={"baseColorFactor": [*np.round(self.mean, 6).tolist(), 1],
                                                              "metallicFactor": metal, "roughnessFactor": self.material["rough"]})
        level = pictures or self.levels[min(level, len(self.levels) - 1)].result()
        rough = glb.picture(level.rough, "image/jpeg")
        return glb.material(**made, normalTexture=glb.picture(level.normal, "image/jpeg"), occlusionTexture=rough,
                            pbrMetallicRoughness={"baseColorTexture": glb.picture(level.color, "image/jpeg"), "metallicRoughnessTexture": rough,
                                                  "metallicFactor": metal, "roughnessFactor": 1})


def _covered(share, gathers, hollow=0.0):
    return np.clip(share + min(share, 1 - share) * (GATHERS * np.clip(gathers, -1, 1) + SINKS * hollow), 0, 1)


def mean_of(store: Store, material: dict[str, Any]) -> np.ndarray:
    """rgb: share of light the material sends back on the whole, known before its pictures are made."""
    if maps := material.get("maps"):
        color = written(material["color"])
        return pictures.linear(store, maps["color"]).mean((0, 1)) * color if maps.get("color") else color
    return grain.mean_of(material) if material.get("grain") else written(material["color"])


def of(store: Store, material: dict[str, Any], wanted: tuple[int, ...] = tuple(range(LEVELS))) -> Skin:
    """`wanted`: the levels that will be used. Their pictures may still be on their way when this returns."""
    return _of(store, json.dumps(material, sort_keys=True), wanted)


@functools.lru_cache(maxsize=8)
def _of(store: Store, said: str, wanted: tuple[int, ...]) -> Skin:
    material = json.loads(said)
    if maps := material.get("maps"):
        return _mapped(store, material, maps)
    if material.get("grain"):
        return _grown(material, wanted)
    return Skin(material, mean_of(store, material))


def bare(material: dict[str, Any]) -> Skin:
    """Without its pictures, for bodies of which only the shape is asked for: they are cut into the same cells."""
    grown = {} if material.get("maps") else material.get("grain") or {}
    return Skin(material, np.ones(3), grain.cell_of(material) if grown else None, change=CHANGES * grown.get("contrast", 0.0), share=(grown.get("fill") or {}).get("share", 0.0))


def _jpeg(picture: np.ndarray, kind: str) -> bytes:
    sampling = cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444 if kind == "normal" else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420
    points = (np.clip(picture, 0, 1) * 255 + 0.5).astype("u1")[..., ::-1]
    room = max(ROOM[kind] * points.shape[0] * points.shape[1], 20_000)
    for quality in range(BEST, WORST - 1, -10):
        procs.check_stop()
        done, raw = cv2.imencode(".jpg", points, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling])
        if not done:
            raise Problem(500, tr("贴图没有写成"), code="SCENE_SET")
        if len(raw) <= room:
            break
    return raw.tobytes()


def _normals(slope: np.ndarray, faces: np.ndarray | None) -> np.ndarray:
    """Slopes to the right and down in the picture as a glTF normal map, whose green points up in it."""
    right, down = slope[..., 0], slope[..., 1]
    if faces is None:
        normal = np.dstack([-right, down, np.ones_like(right)])
    else:
        to_right, to_down = faces[..., 0], faces[..., 1]
        square = 1 + to_right**2
        whole = np.sqrt(square + to_down**2)
        normal = np.dstack([(to_right - right) * whole, down * square - to_down * (1 + right * to_right), (1 + right * to_right + down * to_down) * np.sqrt(square)])
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True) / 2 + 0.5


def pictures_of(color: np.ndarray, slope: np.ndarray, open_: np.ndarray, rough: np.ndarray, faces: np.ndarray | None = None) -> Level:
    """`color`: share of light sent back. `slope`: rise per metre to the right and downwards in the picture. `faces`: that of the normals of
    the mesh that carries the picture, level when left out."""
    return Level(_jpeg(encoded(color), "color"), _jpeg(_normals(slope, faces), "normal"), _jpeg(np.dstack([open_, rough, np.ones_like(rough)]), "rough"))


def _level(made: grain.Surface, room: np.ndarray) -> Level:
    open_, rough = (cv2.resize(field, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for field in (made.open, made.rough))
    return pictures_of(made.color * room.astype("f4"), made.slope, open_, rough)


def _room(color: np.ndarray, change: float, brightest: np.ndarray | float = 1.0) -> np.ndarray:
    """How much brighter it gets anywhere, as far as a picture can hold it. `brightest`: times its mean that a covered or bare place has."""
    most = np.quantile(color.reshape(-1, 3), 0.995, 0)
    return np.clip(np.exp(1.5 * change) * brightest, 1, np.maximum(1 / np.maximum(most, 1e-6), 1))


# ---------------------------------------------------------------------------------------------- computed
def _grown(material: dict[str, Any], wanted: tuple[int, ...]) -> Skin:
    made, cell = grain.surface(material)
    mean, change, brightest, over = grain.mean_of(material), CHANGES * material["grain"]["contrast"], 1.0, {}
    if fill := material["grain"].get("fill"):
        bare, own = written(material["color"]), written(fill["color"])
        over = dict(share=fill["share"], bare=bare, fill=own)
        brightest = np.maximum(bare, bare + (own - bare) * _covered(fill["share"], 1, 1)) / np.maximum(mean, 1e-3)
    room = _room(made.color[::8, ::8], change, brightest)
    uneven, open_ = float((made.slope[::8, ::8] ** 2).sum(-1).mean()), float(made.open[::8, ::8].mean())
    levels = []
    for k in range(max(wanted) + 1):
        if k:
            made = _farther(made, material["grain"]["seed"] + k, change, mean)
        levels.append(_encoders.submit(procs.carried(_level), made, room) if k in wanted else None)
    return Skin(material, mean, cell, levels=tuple(levels), change=change, uneven=uneven, open=open_, room=room, **over)


def _farther(near: grain.Surface, seed: int, change: float, mean: np.ndarray) -> grain.Surface:
    """The same surface from farther away: every cell is made of TIMES x TIMES small ones, set together as they are on the ground.
    Slopes too small to be seen are roughness from there, hollows are darker spots, and the tone goes up and down by `change` between
    one cell and the next."""
    size = len(near.rough) // cells.ACROSS
    point = size // LESS

    def small(field):
        """[kind of cell, point, point, ...]"""
        mean = cv2.resize(field, None, fx=1 / LESS, fy=1 / LESS, interpolation=cv2.INTER_AREA)
        block = mean.reshape(cells.ACROSS, point, cells.ACROSS, point, -1).swapaxes(1, 2)
        return block[cells.places()[:, 0], cells.places()[:, 1]]

    corners = (cells.noise(seed, 90, TIMES, uniform=True) > 0.5).astype(int)
    kinds = cells.kind(corners, np.roll(corners, -1, 1), np.roll(corners, -1, 0), np.roll(corners, -1, (0, 1)))
    across = len(kinds) * point

    def spread(field):
        procs.check_stop()
        return np.squeeze(small(field)[kinds].swapaxes(1, 2).reshape(across, across, -1))

    steep = near.slope.astype("f4")
    hidden = spread((steep**2).sum(-1))
    slope = spread(steep)
    hidden = np.maximum(hidden - (slope**2).sum(-1), 0)
    rough = (spread(near.rough) ** 4 + 0.5 * hidden) ** 0.25
    color = spread((near.color * (0.5 + 0.5 * near.open[..., None])).astype("f4"))
    if change:
        tone = np.exp(change * cv2.resize(grain.clouds(seed, 91, *grain.octaves(grain.LARGEST, 0.8)), (across, across), interpolation=cv2.INTER_AREA))
        color = color * tone[..., None]
    color *= (mean / np.maximum(color.mean((0, 1)), 1e-9)).astype("f4")
    return grain.Surface(np.clip(color, 0, 1), slope, np.clip(rough, 0, 1).astype("f4"), np.full_like(rough, near.open[::8, ::8].mean(), "f4"))


# ---------------------------------------------------------------------------------------------- from pictures of the library
def _mapped(store: Store, material: dict[str, Any], maps: dict[str, Any]) -> Skin:
    color = written(material["color"]).astype("f4")
    side = grain.SIDE

    def fitted(pixels):
        return cv2.resize(pixels, (side, side), interpolation=cv2.INTER_AREA if pixels.shape[1] > side else cv2.INTER_CUBIC)

    shade = fitted(pictures.linear(store, maps["color"])) * color if maps.get("color") else np.broadcast_to(color, (8, 8, 3))
    rough = fitted(pictures.stored(store, maps["rough"]))[..., 0] * material["rough"] if maps.get("rough") else np.full((8, 8), material["rough"], "f4")
    normal = fitted(pictures.stored(store, maps["normal"])) if maps.get("normal") else np.broadcast_to(np.array([0.5, 0.5, 1], "f4"), (8, 8, 3))
    change = CHANGES * material["grain"]["contrast"] if material.get("grain") else 0.0
    room = _room(shade[:: max(1, len(shade) // 256), :: max(1, len(shade) // 256)], change)
    level = _encoders.submit(procs.carried(lambda: Level(_jpeg(encoded(shade * room.astype("f4")), "color"), _jpeg(normal, "normal"),
                                                         _jpeg(np.dstack([np.ones_like(rough), rough, np.ones_like(rough)]), "rough"))))
    return Skin(material, shade.mean((0, 1)), None, maps["tile"], (level,), change, room=room)
