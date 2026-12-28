"""Pictures of a motion: a body of round limbs from the front and from its right side, drawn without a graphics card.
The left arm and leg are blue, the right ones orange, so a viewer never mixes them up."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from ..workflow import procs
from .limbs import FINGERS
from .rig import FPS, Motion, X, Y, Z, frame_index, rot, unit

BODY, LEFT, RIGHT, ROD = (0.80, 0.78, 0.74), (0.36, 0.60, 0.95), (0.98, 0.60, 0.25), (0.35, 0.85, 0.45)
# As on the 3D stage, camera right × up points towards the viewer. Reversing right mirrors every gesture.
VIEWS = {"front": (X, Y, Z), "side": (Z, Y, -X), "angle": (unit(X * 0.8 - Z * 0.6), Y, unit(Z * 0.8 + X * 0.6))}
LIGHT = unit(np.array([-0.4, 0.75, 0.55]))  # right, up, towards the viewer
BACK, GRID, AXIS = (30, 33, 40), (52, 57, 68), (110, 118, 135)


def _limbs():
    rows = [("Hips", "Spine1", .105, .110, BODY), ("Spine1", "Spine2", .110, .115, BODY), ("LeftUpperLeg", "RightUpperLeg", .085, .085, BODY),
            ("LeftUpperArm", "RightUpperArm", .062, .062, BODY), ("Neck", "Head", .050, .050, BODY)]
    for side, end, colour in (("Left", "l", LEFT), ("Right", "r", RIGHT)):
        rows += [(f"{side}UpperArm", f"{side}LowerArm", .050, .040, colour), (f"{side}LowerArm", f"{side}Hand", .040, .027, colour),
                 (f"{side}UpperLeg", f"{side}LowerLeg", .078, .054, colour), (f"{side}LowerLeg", f"{side}Foot", .054, .036, colour),
                 (f"{side}Foot", f"{side}ToeBase", .040, .026, colour), (f"{side}ToeBase", f"ball_leaf_{end}", .026, .018, colour),
                 (f"{side}Hand", f"index_01_{end}", .022, .015, colour), (f"{side}Hand", f"pinky_01_{end}", .022, .014, colour)]
        for finger in FINGERS:
            joints = [f"{finger}_{i:02d}_{end}" for i in (1, 2, 3)] + [f"{finger}_04_leaf_{end}"]
            rows += [(a, b, .0095, .0085, colour) for a, b in zip(joints, joints[1:])]
    return rows


LIMBS = _limbs()


def balls(motion: Motion, frame: int, rods=()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The body at one frame as many balls: centres, radii and colours. `rods`: (from, to) points at that frame."""
    one = Motion({name: turn[frame:frame + 1] for name, turn in motion.turns.items()}, motion.hips[frame:frame + 1])
    at = {name: place[0] for name, place in one.places().items()}
    head, heel = one.turn("Head")[0], {"Left": LEFT, "Right": RIGHT}
    pieces = [(at[a], at[b], ra, rb, colour) for a, b, ra, rb, colour in LIMBS]
    skull = at["Head"] + rot(head, np.array([0, 0.095, 0.012]))
    pieces += [(skull - rot(head, Y * 0.02), skull + rot(head, Y * 0.02), .088, .092, BODY),
               (skull + rot(head, np.array([0, -0.005, 0.085])), skull + rot(head, np.array([0, -0.025, 0.098])), .012, .016, (0.95, 0.35, 0.35))]
    pieces += [(at[f"{side}Foot"], at[f"{side}Foot"] + rot(one.turn(f"{side}Foot")[0], np.array([0, -0.066, -0.035])), .036, .036, colour)
               for side, colour in heel.items()]
    pieces += [(np.asarray(a, float), np.asarray(b, float), .014, .014, ROD) for a, b in rods]
    centres, radii, colours = [], [], []
    for a, b, ra, rb, colour in pieces:
        count = max(2, int(np.ceil(np.linalg.norm(b - a) / (0.3 * min(ra, rb)))) + 1)
        u = np.linspace(0, 1, count)[:, None]
        centres.append(a + (b - a) * u)
        radii.append(ra + (rb - ra) * u[:, 0])
        colours.append(np.tile(colour, (count, 1)))
    return np.concatenate(centres), np.concatenate(radii), np.concatenate(colours)


def grid(wide, high, left, bottom, scale, fine=1):
    """A fixed world grid behind either a skeleton or the actual deformed surface."""
    canvas = Image.new("RGB", (wide, high), BACK)
    draw = ImageDraw.Draw(canvas)
    # When successive lines are closer than one pixel, only the origin is readable.
    for step in range(int(np.floor(left * 2)), int(np.ceil((left + wide / scale) * 2)) + 1) if scale >= 2 else (0,):
        x = (step / 2 - left) * scale
        draw.line([(x, 0), (x, high)], fill=AXIS if step == 0 else GRID, width=fine)
    for step in range(int(np.floor(bottom * 2)), int(np.ceil((bottom + high / scale) * 2)) + 1) if scale >= 2 else (0,):
        y = high - (step / 2 - bottom) * scale
        draw.line([(0, y), (wide, y)], fill=AXIS if step == 0 else GRID, width=fine * (2 if step == 0 else 1))
    return canvas


def picture(motion: Motion, frame: int, view: str, *, size=(340, 340), box, rods=(), fine=2) -> Image.Image:
    """`box`: (left, bottom, width, height) in metres along the view's right and up axis."""
    procs.check_stop()
    right, up, near = VIEWS[view]
    wide, high = size[0] * fine, size[1] * fine
    left, bottom, across, _ = box
    scale = wide / across
    colour = np.asarray(grid(wide, high, left, bottom, scale, fine), float) / 255
    depth = np.full((high, wide), -np.inf)
    centres, radii, colours = balls(motion, frame, rods)
    xs, ys, zs = (centres @ right - left) * scale, high - (centres @ up - bottom) * scale, centres @ near * scale
    for x, y, z, r, tint in zip(xs, ys, zs, radii * scale, colours):
        x0, x1, y0, y1 = max(0, int(x - r)), min(wide, int(x + r) + 2), max(0, int(y - r)), min(high, int(y + r) + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = (np.arange(x0, x1) - x) / r, (y - np.arange(y0, y1)[:, None]) / r
        out = np.sqrt(np.maximum(1 - dx ** 2 - dy ** 2, 0))
        here = (out > 0) & (z + out * r > depth[y0:y1, x0:x1])
        light = 0.38 + 0.68 * np.maximum(dx * LIGHT[0] + dy * LIGHT[1] + out * LIGHT[2], 0) - 0.25 * (1 - out) ** 3
        colour[y0:y1, x0:x1][here] = np.clip(light[..., None] * tint, 0, 1)[here]
        depth[y0:y1, x0:x1][here] = (z + out * r)[here]
    # Where the depth jumps there is an edge: limbs in front of the body stay readable.
    solid = np.where(np.isfinite(depth), depth, -1e4)
    jump = np.zeros_like(solid, bool)
    jump[:, 1:] |= np.abs(np.diff(solid, axis=1)) > 0.045 * scale
    jump[1:] |= np.abs(np.diff(solid, axis=0)) > 0.045 * scale
    colour[jump] *= 0.35
    return Image.fromarray((colour * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)


def _boxes(motion: Motion, frames, view: str, rods, shape):
    """One scale for all frames; every picture keeps the ground in it and follows the body along the ground."""
    right, up, _ = VIEWS[view]
    reach = []
    for frame in frames:
        centres, radii, _ = balls(motion, frame, rods[frame] if rods else ())
        x, y = centres @ right, centres @ up
        reach.append(((x - radii).min(), (x + radii).max(), min((y - radii).min(), 0), (y + radii).max()))
    reach = np.array(reach)
    wide = max((reach[:, 1] - reach[:, 0]).max() * 1.08, (reach[:, 3].max() - reach[:, 2].min()) * 1.08 * shape)
    bottom = (reach[:, 3].max() + reach[:, 2].min()) / 2 - wide / shape / 2
    return [((row[0] + row[1]) / 2 - wide / 2, bottom, wide, wide / shape) for row in reach]


def moments(motion: Motion, seconds: list[float], *, rods=None, size=(340, 340)) -> list[Image.Image]:
    """For every moment one picture: from the front on the left, from its right side on the right."""
    frames = [min(motion.frames - 1, max(0, frame_index(at))) for at in seconds]
    boxes = [_boxes(motion, frames, view, rods, size[0] / size[1]) for view in ("front", "side")]
    out = []
    for i, frame in enumerate(frames):
        pair = Image.new("RGB", (2 * size[0], size[1]))
        for k, view in enumerate(("front", "side")):
            pair.paste(picture(motion, frame, view, size=size, box=boxes[k][i], rods=rods[frame] if rods else ()), (k * size[0], 0))
        out.append(pair)
    return out


def sequence(motion: Motion, frames, *, rods=None, size=(440, 440)):
    """Same view and timing for every consumer, without keeping a full-length movie in memory."""
    boxes = _boxes(motion, frames, "angle", rods, size[0] / size[1])
    for frame, box in zip(frames, boxes, strict=True):
        yield picture(motion, frame, "angle", size=size, box=box, rods=rods[frame] if rods else (), fine=1)


def thumbnail_stride(count, most=90):
    """Bound the decoded memory for the small animated thumbnail, independently of full video playback."""
    return max(2, -(-count // most))


def film(motion: Motion, *, rods=None, size=(440, 440), most=90) -> bytes:
    """The motion as a moving picture from in front of its left, in real time. A long one shows fewer pictures a second."""
    step = thumbnail_stride(motion.frames, most)
    frames = list(range(0, motion.frames, step))
    shots = list(sequence(motion, frames, rods=rods, size=size))
    return thumbnail(shots, step)


def thumbnail(shots, step):
    """Only for the compact animated thumbnail. Both reviewers get the full frame stream."""
    data = io.BytesIO()
    shots[0].save(data, "WEBP", save_all=True, append_images=shots[1:], duration=round(1000 * step / FPS), loop=0, quality=80, method=2)
    return data.getvalue()


def guide_points(lines, frame, origin, hands, scale=1.0):
    """Each endpoint in the space of the displayed body. Hand centres already include any in-place shift."""
    out = []
    for line in lines:
        points = np.array([line["from"], line["to"]], float) * scale
        if line["in"] == "world":
            points += origin[frame]
        else:
            middle, axes = hands[line["in"]]
            points = middle[frame] + points @ axes[frame]
        out.append((points[0], points[1]))
    return out


def lines(design: dict, solved) -> list[list[tuple[np.ndarray, np.ndarray]]] | None:
    """The drawn lines of a design, per frame, where the motion shows the body."""
    if not design.get("lines"):
        return None

    hands = {side + "Hand": (middle - solved.shift, axes) for side, (middle, axes) in solved.hands.items()}
    origin = -solved.shift
    return [guide_points(design["lines"], frame, origin, hands) for frame in range(solved.motion.frames)]
