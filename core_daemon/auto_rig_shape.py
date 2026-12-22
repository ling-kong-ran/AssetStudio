"""Where the joints of a standing humanoid are, read from the shape of its surface alone.

The surface is turned into a solid of voxels, which also works for models made of many open or intersecting pieces.
The body is then measured on that solid: the crotch is where the two legs meet, a hand is the point farthest from the
chest through the body, a limb runs along the middle of its cross-sections. Nothing is read from names or materials.

Every position says how it was found. What cannot be measured is placed by proportion and marked `estimated`, for
the user to check: the result is a proposal, and `auto_rig.bind` only takes positions that were given to it.

Frame: +Y up, the character faces +Z, so its left is +X.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .i18n import tr
from .store import Problem

# Voxels along the longest side of the model.
RESOLUTION = 160
# Bulky shapes get larger voxels, so that memory and time stay bounded; a person at full resolution has 50 to 200 thousand.
MAX_VOXELS = 400_000
# Gaps up to twice this many voxels are closed before the inside is filled.
_CLOSING = (0, 1, 2, 3)

MEASURED, MIRRORED, ESTIMATED = "measured", "mirrored", "estimated"


@dataclass
class Solid:
    """Filled voxels of a model and the graph that joins neighbours, with lengths in the model's unit."""

    pitch: float
    origin: np.ndarray
    grid: np.ndarray  # -1 outside, else the index of the voxel in `points`
    points: np.ndarray
    graph: csr_matrix
    hollow: bool

    def nearest(self, points: np.ndarray) -> np.ndarray:
        return self.tree.query(points)[1]

    def reach(self, point: np.ndarray, axis: int) -> float:
        """How far one can go from the voxel nearest to a point along +axis without leaving the body."""
        cell = np.floor((self.points[self.nearest(point)] - self.origin) / self.pitch).astype(int)
        line = [slice(int(c), int(c) + 1) for c in cell]
        line[axis] = slice(int(cell[axis]), None)
        return float(np.argmin(np.append(self.grid[tuple(line)].reshape(-1) >= 0, False))) * self.pitch

    @property
    def tree(self) -> cKDTree:
        if not hasattr(self, "_tree"):
            self._tree = cKDTree(self.points)
        return self._tree


def _surface_points(vertices: np.ndarray, faces: np.ndarray, step: float) -> Iterator[np.ndarray]:
    """Points on the triangles, no farther than `step` apart, in batches of bounded size."""
    corners = vertices[faces]
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    parts = np.maximum(np.ceil(longest / step).astype(int), 1)
    for n in np.unique(parts):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        bary = np.stack([i[keep], j[keep], n - i[keep] - j[keep]], axis=1) / n
        chosen = corners[parts == n]
        batch = max(2_000_000 // len(bary), 1)
        for start in range(0, len(chosen), batch):
            yield np.einsum("pk,tkd->tpd", bary, chosen[start:start + batch]).reshape(-1, 3)


def _fill(surface: np.ndarray) -> tuple[np.ndarray, bool]:
    """The surface with its inside. Closes only the gaps it has to: every closing also joins what is merely near."""
    ball = ndimage.generate_binary_structure(3, 1)
    found = []
    for gap in _CLOSING:
        closed = ndimage.binary_dilation(surface, ball, iterations=gap) if gap else surface
        filled = ndimage.binary_fill_holes(closed)
        if gap:
            filled = ndimage.binary_erosion(filled, ball, iterations=gap)
        found.append(filled | surface)
    volumes = [int(f.sum()) for f in found]
    best = next(i for i, v in enumerate(volumes) if v >= 0.92 * volumes[-1])
    return found[best], volumes[best] < 1.25 * int(surface.sum())


def _link_pieces(points: np.ndarray, rows: list, cols: list, lengths: list, count: int, pitch: float) -> None:
    """Join pieces that do not touch (a floating helmet, a buckle) to the nearest piece already joined, wherever the
    two are about as close as they get."""
    def graph():
        return coo_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(cols))), shape=(count, count))

    pieces, label = connected_components(graph(), directed=False)
    if pieces == 1:
        return
    sizes = np.bincount(label)
    joined = label == int(sizes.argmax())
    waiting = [k for k in range(pieces) if k != int(sizes.argmax())]
    distance = np.full(count, np.inf)
    target = np.zeros(count, dtype=int)
    fresh = np.nonzero(joined)[0]
    rest = np.nonzero(~joined)[0]
    while waiting:
        d, near = cKDTree(points[fresh]).query(points[rest])
        better = d < distance[rest]
        distance[rest[better]], target[rest[better]] = d[better], fresh[near[better]]
        pick = rest[int(distance[rest].argmin())]
        bridge = rest[(label[rest] == label[pick]) & (distance[rest] <= distance[pick] + pitch)]
        rows.append(bridge), cols.append(target[bridge]), lengths.append(distance[bridge])
        fresh = np.nonzero(label == label[pick])[0]
        waiting.remove(int(label[pick]))
        rest = rest[label[rest] != label[pick]]


def solidify(vertices: np.ndarray, faces: np.ndarray, resolution: int = RESOLUTION) -> Solid:
    low, high = vertices[faces].min(axis=(0, 1)), vertices[faces].max(axis=(0, 1))
    pitch = float((high - low).max()) / resolution
    if not pitch > 0:
        raise Problem(422, tr("模型没有体积，无法绑骨"), code="RIG_NO_BODY")
    margin = max(_CLOSING) + 2
    origin = low - margin * pitch
    shape = np.ceil((high - low) / pitch).astype(int) + 2 * margin + 1
    surface = np.zeros(shape, dtype=bool)
    for points in _surface_points(vertices, faces, 0.5 * pitch):
        surface[tuple(np.floor((points - origin) / pitch).astype(np.int64).T)] = True
    filled, hollow = _fill(surface)
    count = int(filled.sum())
    if count > 1.2 * MAX_VOXELS:
        return solidify(vertices, faces, max(int(resolution * (MAX_VOXELS / count) ** (1 / 3)), 1))
    index = np.argwhere(filled)
    grid = np.full(shape, -1, dtype=np.int64)
    grid[tuple(index.T)] = np.arange(len(index))
    points = origin + (index + 0.5) * pitch

    rows, cols, lengths = [], [], []
    steps = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]
    for step in steps:
        other = grid[tuple((index + step).T)]
        here = np.nonzero(other >= 0)[0]
        rows.append(here), cols.append(other[here])
        lengths.append(np.full(len(here), pitch * float(np.linalg.norm(step))))
    _link_pieces(points, rows, cols, lengths, len(points), pitch)
    graph = coo_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(len(points), len(points))).tocsr()
    return Solid(pitch, origin, grid, points, graph, hollow)


# ---------------------------------------------------------------------------
# Measuring the body
# ---------------------------------------------------------------------------


def _middle(points: np.ndarray, pitch: float) -> float:
    """The x about which the front view mirrors onto itself best, whatever one hand is holding."""
    x = np.round((points[:, 0] - points[:, 0].min()) / pitch).astype(int)
    y = np.round((points[:, 1] - points[:, 1].min()) / pitch).astype(int)
    front = np.zeros((y.max() + 1, x.max() + 1))
    front[y, x] = 1.0
    width = front.shape[1]
    size = 2 * width
    spectrum = np.fft.rfft(front, size, axis=1)
    match = np.fft.irfft((spectrum * spectrum).sum(axis=0), size)
    return float(points[:, 0].min() + 0.5 * pitch * int(match[:2 * width - 1].argmax()))


def _width(section: np.ndarray, mid: float, pitch: float) -> float:
    """Width of the run of voxels around the middle; hands beside the hips are not part of it."""
    if not len(section):
        return 0.0
    low = section[:, 0].min()
    filled = np.unique(np.round((section[:, 0] - low) / pitch).astype(int))
    runs = np.split(filled, np.nonzero(np.diff(filled) > 1)[0] + 1)
    run = min(runs, key=lambda x: np.abs(low + x * pitch - mid).min())
    return float(len(run)) * pitch


def _parts(solid: Solid, chosen: np.ndarray) -> np.ndarray:
    """Which connected piece each of the chosen voxels belongs to."""
    return connected_components(solid.graph[chosen][:, chosen], directed=False)[1]


def _along(points: np.ndarray, share: float) -> np.ndarray:
    """The point at this share of the length of a polyline."""
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return np.array([np.interp(share * lengths[-1], lengths, points[:, k]) for k in range(3)])


def _bend(line: np.ndarray, share: float) -> np.ndarray:
    """The middle joint of a limb: where it visibly bends, else at its usual share of the length."""
    start, end = line[0], line[-1]
    chord = end - start
    length = float(np.linalg.norm(chord))
    direction = chord / length
    away = (line - start) - ((line - start) @ direction)[:, None] * direction
    off = np.linalg.norm(away, axis=1)
    reach = (line - start) @ direction / length
    off[(reach < 0.35) | (reach > 0.65)] = 0.0
    k = int(off.argmax())
    return line[k] if off[k] > 0.08 * length else _along(line, share)


def _smooth(line: np.ndarray, width: int = 2) -> np.ndarray:
    padded = np.concatenate([np.repeat(line[:1], width, axis=0), line, np.repeat(line[-1:], width, axis=0)])
    return np.stack([padded[k:k + 2 * width + 1].mean(axis=0) for k in range(len(line))])


@dataclass
class _Body:
    solid: Solid
    mid: float
    floor: float
    height: float

    @property
    def points(self) -> np.ndarray:
        return self.solid.points

    @property
    def rows(self) -> np.ndarray:
        """The horizontal layer of every voxel, counted from the floor."""
        if not hasattr(self, "_rows"):
            self._rows = np.floor((self.points[:, 1] - self.floor) / self.solid.pitch).astype(int)
        return self._rows

    def section(self, y: float, chosen: np.ndarray, reach: int = 0) -> np.ndarray:
        """The chosen voxels of the layer at this height, and of `reach` layers above and below it."""
        return chosen & (np.abs(self.rows - int((y - self.floor) / self.solid.pitch)) <= reach)


def _joint_in_shoulder(body: _Body, line: np.ndarray, radius: float) -> np.ndarray:
    """An arm that hangs parts from the torso at the armpit, below its joint: follow it up, the farther the more it
    hangs, to no less than one arm's radius under the top of the shoulder. A raised arm is already there."""
    solid, end = body.solid, line[-1]
    direction = end - line[int(0.7 * (len(line) - 1))]
    direction = direction / np.linalg.norm(direction)
    if direction[1] <= 0:
        return end
    best = end
    for distance in np.arange(0.0, 2.6 * direction[1] ** 2 * radius, solid.pitch):
        point = end + distance * direction
        cell = np.floor((point - solid.origin) / solid.pitch).astype(int)
        if not (0 <= cell[0] < solid.grid.shape[0] and 0 <= cell[2] < solid.grid.shape[2]):
            break
        column = solid.grid[cell[0], :, cell[2]] >= 0
        if cell[1] >= len(column) or not column[cell[1]]:
            break
        above = np.nonzero(~column[cell[1]:])[0]
        best = point
        if int(above[0]) * solid.pitch <= radius:
            break
    return best


def _crotch(body: _Body) -> float | None:
    """The height from which the body is one piece in the middle, with a leg on either side below it."""
    p, pitch = body.points, body.solid.pitch
    centre = np.abs(p[:, 0] - body.mid) <= 1.5 * pitch
    if not centre.any():
        return None
    rows = body.rows
    count = rows.max() + 1
    column = np.round((p[centre, 0] - p[centre, 0].min()) / pitch).astype(int)
    filled = np.zeros((count, column.max() + 1), dtype=bool)
    filled[rows[centre], column] = True
    closed = filled.all(axis=1)
    sides = [np.bincount(rows[(p[:, 0] - body.mid) * s > 1.5 * pitch], minlength=count) > 0 for s in (1, -1)]
    run = max(int(0.12 * count), 3)
    for y in range(count - run):
        if closed[y:y + run].all():
            # Thighs may brush against each other lower down.
            open_below = y > 0 and bool(closed[:y].mean() < 0.2)
            legs = y > 0 and bool((sides[0][:y] & sides[1][:y]).mean() > 0.9)
            return body.floor + y * pitch if open_below and legs and y > 0.1 * count else None
    return None


def _leg(body: _Body, crotch: float, sign: int) -> dict[str, np.ndarray] | None:
    p, pitch = body.points, body.solid.pitch
    side = ((p[:, 0] - body.mid) * sign > 0) & (p[:, 1] < crotch)
    index = np.nonzero(side)[0]
    if not len(index):
        return None
    label = _parts(body.solid, index)
    foot = label[int(p[index, 1].argmin())]
    leg = np.zeros(len(p), dtype=bool)
    leg[index[label == foot]] = True
    length = crotch - body.floor
    if p[leg, 1].min() > body.floor + 0.1 * length or p[leg, 1].max() < crotch - 0.1 * length:
        return None

    heights = np.arange(body.floor + 0.5 * pitch, crotch, pitch)
    rows = [np.nonzero(body.section(y, leg))[0] for y in heights]
    deep = np.array([np.ptp(p[r, 2]) + pitch if len(r) else np.inf for r in rows])
    centre = np.array([p[r].mean(axis=0) if len(r) else [np.nan] * 3 for r in rows])
    ok = np.isfinite(centre[:, 0])
    heights, deep, centre = heights[ok], deep[ok], centre[ok]
    share = (heights - body.floor) / length
    # The foot ends where the section is no longer longer than the shin above it.
    shin = float(np.median(deep[(share > 0.18) & (share < 0.4)]))
    low = np.nonzero((share < 0.25) & (deep > 1.35 * shin))[0]
    top = int(low[-1]) + 1 if len(low) else int(np.searchsorted(share, 0.08))
    ankle = centre[min(top, len(centre) - 1)].copy()
    sole = p[leg & (p[:, 1] < ankle[1])]
    heel, tip = np.percentile(sole[:, 2], [1, 99])
    front = sole[sole[:, 2] > heel + 0.6 * (tip - heel)]
    ball = np.array([front[:, 0].mean(), body.floor + 0.35 * (ankle[1] - body.floor), heel + 0.68 * (tip - heel)])
    ankle[2] = heel + 0.28 * (tip - heel) if len(low) else ankle[2]
    # The joint sits above the crotch by a share of the width of the pelvis, whatever the length of the legs.
    pelvis = p[body.section(crotch + 2 * pitch, np.abs(p[:, 0] - body.mid) < 0.25 * body.height)]
    hip_height = crotch + 0.32 * _width(pelvis, body.mid, pitch)
    thigh = centre[share > 0.85].mean(axis=0)
    hip = np.array([body.mid + 0.85 * (thigh[0] - body.mid), hip_height, thigh[2]])
    middle = _smooth(centre[top:])
    knee = _bend(np.concatenate([[ankle], middle, [hip]])[::-1], 0.52)
    shins = np.nonzero(side & (p[:, 1] < body.floor + 0.3 * length))[0]
    pieces = np.bincount(_parts(body.solid, shins), weights=p[shins, 1] < body.floor + 0.06 * length)
    return {"upper_leg": hip, "lower_leg": knee, "foot": ankle, "toes": ball, "_mask": leg,
            "_feet": np.array((pieces > 0.25 * pieces.max()).sum()), "_forward": np.array(tip - ankle[2] - (ankle[2] - heel))}


def _arm(body: _Body, rest: np.ndarray, start: int, sign: int, lowest: float) -> dict[str, np.ndarray] | None:
    """Follow the arm from the finger tips to the place where its section opens into the torso."""
    p, pitch = body.points, body.solid.pitch
    index = np.nonzero(rest)[0]
    graph = body.solid.graph[index][:, index]
    local = int(np.nonzero(index == start)[0][0])
    from_chest = dijkstra(graph, directed=False, indices=local)
    q = p[index]
    side = ((q[:, 0] - body.mid) * sign > 0.04 * body.height) & (q[:, 1] > lowest)
    if not side.any():
        return None
    tip = int(np.where(side & np.isfinite(from_chest), from_chest, -1.0).argmax())
    from_tip = dijkstra(graph, directed=False, indices=tip)
    step = 1.5 * pitch
    total = float(from_tip[local])
    bins = np.floor(from_tip / step).astype(int)
    areas, line = [], []
    for k in range(int(total / step)):
        ring = np.nonzero(bins == k)[0]
        if not len(ring):
            continue  # a slit between two pieces of the arm
        areas.append(len(ring))
        line.append(q[ring].mean(axis=0))
    areas, line = np.array(areas, dtype=float), np.array(line)
    if len(areas) < 8:
        return None
    # An arm keeps its thickness; the torso is several arms wide.
    first = max(int(0.35 * len(areas)), 4)
    end = next((k for k in range(first, len(areas)) if areas[k] > 2.1 * np.median(areas[max(k // 3, 1):k])), None)
    if end is None or abs(line[end - 1][0] - body.mid) < 0.04 * body.height:
        return None
    line = _smooth(line[:end])
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    share = lengths / lengths[-1]
    radius = float(np.sqrt(np.median(areas[max(int(0.6 * end), 1):end]) * pitch ** 3 / step / np.pi))
    if lengths[-1] < max(0.12 * body.height, 3.5 * radius):
        return None  # a corner of the body, not a limb
    band = np.nonzero((share > 0.17) & (share < 0.36))[0]
    wrist = int(band[areas[band].argmin()]) if len(band) else int(np.searchsorted(share, 0.25))
    shoulder = _joint_in_shoulder(body, line, radius)
    elbow = _bend(np.concatenate([[shoulder], line[wrist:][::-1]]), 0.52)
    return {"upper_arm": shoulder, "lower_arm": elbow, "hand": line[wrist]}


def _neck(body: _Body, shoulder: float, top: float) -> tuple[np.ndarray, np.ndarray, bool]:
    """The neck and head joints: the narrowest section above the shoulders, if there is one."""
    p, pitch = body.points, body.solid.pitch
    rows = []
    for y in np.arange(shoulder, top - 0.3 * (top - shoulder), pitch):
        cut = np.nonzero(body.section(y, np.abs(p[:, 0] - body.mid) < 0.5 * body.height))[0]
        if not len(cut):
            continue
        label = _parts(body.solid, cut)
        mine = cut[label == label[int(np.abs(p[cut, 0] - body.mid).argmin())]]
        rows.append((y, len(mine), p[mine].mean(axis=0)))
    if not rows:
        return np.array([body.mid, shoulder, 0.0]), np.array([body.mid, top, 0.0]), False
    areas = np.array([r[1] for r in rows], dtype=float)
    k = int(areas.argmin())
    found = 0 < k < len(rows) - 1 and areas[k] < 0.8 * areas[k:].max() and areas[k] < 0.8 * areas[:k + 1].max()
    if not found:
        k = int(0.3 * len(rows))
    narrow = rows[k][2]
    head = narrow.copy()
    neck = narrow.copy()
    neck[1] -= 0.35 * (narrow[1] - shoulder) if found else 0.0
    head[1] += 0.14 * (top - narrow[1])
    neck[0] = head[0] = body.mid
    return neck, head, found


def _torso_centre(body: _Body, y: float) -> np.ndarray:
    p = body.points
    cut = body.section(y, np.abs(p[:, 0] - body.mid) < 0.06 * body.height, 1)
    z = float(p[cut, 2].mean()) if cut.any() else float(np.median(p[:, 2]))
    return np.array([body.mid, y, z])


def find_joints(solid: Solid) -> dict:
    """Positions of the joints of a standing humanoid, how each was found, and what the user should know."""
    p = solid.points
    floor = float(p[:, 1].min()) - 0.5 * solid.pitch
    height = float(p[:, 1].max()) + 0.5 * solid.pitch - floor
    body = _Body(solid, _middle(p, solid.pitch), floor, height)
    joints: dict[str, np.ndarray] = {}
    how: dict[str, str] = {}
    warnings: list[str] = []

    def nobody() -> Problem:
        return Problem(422, tr("看不出人形：没有找到分开的双腿、手臂和脖子。自动绑骨只支持站立的人形角色。"), code="RIG_NOT_HUMANOID")

    def put(slot: str, position: np.ndarray, source: str) -> None:
        joints[slot], how[slot] = np.asarray(position, dtype=float), source

    def mirrored(position: np.ndarray) -> np.ndarray:
        return np.array([2 * body.mid - position[0], position[1], position[2]])

    def pair(found: dict[int, dict | None], names: tuple[str, ...], guess) -> None:
        for sign, side in ((1, "left"), (-1, "right")):
            mine, other = found[sign], found[-sign]
            for name in names:
                if mine is not None:
                    put(f"{side}_{name}", mine[name], MEASURED)
                elif other is not None:
                    put(f"{side}_{name}", mirrored(other[name]), MIRRORED)
                else:
                    put(f"{side}_{name}", guess(name, sign), ESTIMATED)

    trunk = np.abs(p[:, 0] - body.mid) < max(0.06 * height, 1.5 * solid.pitch)
    if not trunk.any():
        raise nobody()
    crotch = _crotch(body)
    legs = {s: _leg(body, crotch, s) if crotch is not None else None for s in (1, -1)}
    if all(leg is not None and leg["_feet"] > 1 for leg in legs.values()):
        raise Problem(422, tr("模型有四条腿。自动绑骨只支持站立的人形角色。"), code="RIG_NOT_HUMANOID")
    walks = any(leg is not None for leg in legs.values())
    # What a hand holds up may rise above the head.
    top = float(p[trunk, 1].max()) + 0.5 * solid.pitch
    if not walks:
        warnings.append(tr("没有找到分开的两条腿，腿部关节是按比例估计的，请逐个核对。"))
        crotch = floor + 0.45 * (top - floor)

    rest = np.ones(len(p), dtype=bool)
    for leg in legs.values():
        if leg is not None:
            rest &= ~leg["_mask"]
    start = np.array([body.mid, crotch + 0.45 * (top - crotch), _torso_centre(body, crotch + 0.1 * height)[2]])
    inside = np.nonzero(rest)[0]
    start_voxel = int(inside[np.linalg.norm(p[inside] - start, axis=1).argmin()])
    arms = {s: _arm(body, rest, start_voxel, s, floor if walks else crotch) for s in (1, -1)}
    if all(arm is not None for arm in arms.values()):
        reach = {s: float(np.linalg.norm(arm["hand"] - arm["upper_arm"])) for s, arm in arms.items()}
        far = max(reach, key=reach.get)
        if reach[far] > 1.25 * reach[-far]:
            arms[far] = None
            warnings.append(tr("一只手量出来比另一只长得多，像是拿着东西，已改用另一侧手臂的镜像，请核对。"))
    reaches = any(arm is not None for arm in arms.values())
    if not reaches:
        warnings.append(tr("没有找到与身体分开的手臂，手臂关节是按比例估计的。T 形或 A 形站姿的模型才能量出手臂。"))
        if np.ptp(p[:, 2]) > 1.5 * np.ptp(p[:, 0]):
            warnings.append(tr("模型前后比左右宽得多，正面方向可能选错了。"))
    shoulder = float(np.mean([a["upper_arm"][1] for a in arms.values() if a is not None])) if reaches \
        else crotch + 0.62 * (top - crotch)
    if not walks and reaches:
        crotch = floor + 0.57 * (shoulder - floor)

    length = crotch - floor
    depth = _torso_centre(body, crotch + 0.1 * height)[2]

    def leg_guess(name: str, sign: int) -> np.ndarray:
        y = {"upper_leg": 1.09, "lower_leg": 0.55, "foot": 0.08, "toes": 0.03}[name]
        return np.array([body.mid + sign * 0.055 * height, floor + y * length, depth + (0.07 * height if name == "toes" else 0)])

    def arm_guess(name: str, sign: int) -> np.ndarray:
        out = {"upper_arm": 0.1, "lower_arm": 0.26, "hand": 0.41}[name]
        return np.array([body.mid + sign * out * height, shoulder, _torso_centre(body, shoulder)[2]])

    pair(legs, ("upper_leg", "lower_leg", "foot", "toes"), leg_guess)
    pair(arms, ("upper_arm", "lower_arm", "hand"), arm_guess)

    neck, head, found = _neck(body, shoulder, top)
    if not found:
        warnings.append(tr("没有找到明显变细的脖子，脖子和头的关节是按比例估计的，请核对。"))
    put("neck", neck, MEASURED if found else ESTIMATED)
    put("head", head, MEASURED if found else ESTIMATED)

    if not found and not walks and not reaches:
        raise nobody()
    base = 0.5 * (joints["left_upper_leg"][1] + joints["right_upper_leg"][1])
    how_torso = MEASURED if found and walks else ESTIMATED
    for slot, share in (("hips", 0.0), ("spine", 0.18), ("chest", 0.44), ("upper_chest", 0.7)):
        put(slot, _torso_centre(body, base + share * (neck[1] - base)), how_torso)
    for side in ("left", "right"):
        arm = joints[f"{side}_upper_arm"]
        put(f"{side}_shoulder", np.array([body.mid + 0.2 * (arm[0] - body.mid), arm[1], 0.5 * (arm[2] + neck[2])]),
            how[f"{side}_upper_arm"])

    forward = [float(leg["_forward"]) for leg in legs.values() if leg is not None]
    if forward and max(forward) < -0.01 * height:
        warnings.append(tr("脚尖朝后，角色可能背对选定的正面，请先核对朝向。"))
    if solid.hollow:
        warnings.append(tr("模型的外壳有大面积缺口，内部无法填满，关节和权重可能不准。"))
    return {"joints": joints, "sources": how, "warnings": warnings, "height": height}
