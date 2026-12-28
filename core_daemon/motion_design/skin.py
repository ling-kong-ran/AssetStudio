"""Review the actual first animation delivered by make.build, before putting a character in the library."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .. import mesh_clearance, motion_edit, quality_render
from ..i18n import tr
from ..scene_design import bounds
from ..store import Problem
from ..workflow import procs
from . import clips, look, measure
from .limbs import SIDES
from .rig import FPS, STANDARD, frame_index, inv, mul
from .solve import hand_frame

_VIEWS = (("front", 0), ("left", 2))


def _parts(body, rig, faces):
    """Faces wholly weighted to one mapped branch. Leave out the seams where the branches join."""
    names = [slot for slot in ("left_upper_arm", "right_upper_arm", "left_upper_leg", "right_upper_leg") if slot in rig]
    owner, mixed = np.full(len(body.points), -1), np.zeros(len(body.points), bool)
    for i, slot in enumerate(names):
        vertices = body.below(rig[slot])
        mixed[vertices] |= owner[vertices] >= 0
        owner[vertices] = i
    middle = body.below(rig["hips"])
    owner[middle[owner[middle] < 0]] = len(names)
    owner[mixed] = -1
    labels = owner[faces]
    return {name: faces[(labels == i).all(1)] for i, name in enumerate([*names, "trunk"])}


def _owners(body, rig):
    """Map each vertex's dominant skin influence to a joint through the supplied rig, including unmapped descendants."""
    slots = ("hips", "spine", "chest", "upper_chest", "neck", "head",
             "left_upper_arm", "left_lower_arm", "left_hand", "right_upper_arm", "right_lower_arm", "right_hand",
             "left_upper_leg", "left_lower_leg", "left_foot", "right_upper_leg", "right_lower_leg", "right_foot")
    mapped = {rig[slot]: slot for slot in slots if slot in rig}
    for node in body.order:
        if node not in mapped and body.parent[node] in mapped:
            mapped[node] = mapped[body.parent[node]]
    strongest = body.joints[np.arange(len(body.points)), body.weights.argmax(axis=1)]
    return np.array([mapped.get(node) for node, _ in body.movers], dtype=object)[strongest]


class Views:
    """Two views on one time base, with a fixed vertical scale and the grid fixed in the world.

    Scanning the deformed surface once keeps the camera stable through jumps without storing
    one complete mesh per frame. All clips built by make.build put the reviewed motion first.
    """

    def __init__(self, data: bytes, **rig):
        self.body = bounds.Model(data)
        self.warnings = [tr("角色有顶点使用了 WEIGHTS_0 以外的权重。审片按文件全部权重计算，网页视口只读取第一组，姿势可能不同")] if self.body.extra_weights else []
        self.clip = motion_edit._SampledClip(self.body.doc, 0, FPS, **rig)
        self.times = self.clip.times
        self.sources = []
        self.scene, *_ = quality_render.load_scene(data, sources=self.sources)
        self.faces = np.concatenate([prim.indices + self.body.part_slices[source.node_index, source.primitive_index].start
                                     for (prim, _), source in zip(self.scene, self.sources, strict=True)])
        self.visible = np.unique(self.faces)
        self.joints = self._joints()
        self.source = motion_edit._SampledClip(motion_edit._load_glb(clips.skeleton()), 0, FPS, skeleton_standard=STANDARD)
        self.ratio = motion_edit._compute_height_ratio(
            self.source.rest_world, self.source.rig, motion_edit._collect_skin_joints(self.source.doc.gltf),
            self.clip.rest_world, self.clip.rig, motion_edit._collect_skin_joints(self.clip.doc.gltf))
        self.groups = _parts(self.body, self.clip.rig, self.faces)
        self.owners = _owners(self.body, self.clip.rig)
        self.crossed = {}
        self.peak_faces = {}
        self.feet = {side: np.intersect1d(self.visible, self.body.below(self.clip.rig[side + "_foot"]))
                     for side in ("left", "right") if side + "_foot" in self.clip.rig}
        self.feet = {side: indices for side, indices in self.feet.items() if len(indices)}
        self.rest_floor = 0.0
        if self.feet:
            soles = np.concatenate(list(self.feet.values()))
            self.rest_floor = float(self.body.placed(None, np.array([0.]), soles)[0, :, 1].min())
        self.low = {side: np.empty(len(self.times)) for side in self.feet}
        self.drag = {side: np.zeros((len(self.times), 2)) for side in self.feet}
        self._frame()

    def _joints(self):
        if "hips" not in self.clip.rig or self.clip.rig["hips"] not in self.body.parent:
            raise Problem(422, tr("目标角色当前场景缺少映射的胯部关节，请检查骨架映射"), code="RIG_MAP_REQUIRED")
        out = {slot: np.empty((len(self.times), 3)) for slot, node in self.clip.rig.items() if node in self.body.parent}
        for i in range(0, len(self.times), bounds.AT_ONCE):
            procs.check_stop()
            part = slice(i, i + bounds.AT_ONCE)
            world, _ = self.body.pose(0, self.times[part])
            for slot, places in out.items():
                places[part] = world[:, self.clip.rig[slot], :3, 3]
        return out

    def _points(self, frame):
        procs.check_stop()
        return self.body.placed(0, self.times[frame:frame + 1])[0]

    def _observe(self, frame, points, hits, peaks):
        """Preserve the actual triangle pairs only at the peak of each continuous intersection."""
        here = {}
        for pair, (a, b, at) in hits.items():
            def nearest(faces):
                d = np.linalg.norm(points[faces] - at[:, None], axis=2)
                return self.owners[faces[np.arange(len(faces)), d.argmin(1)]]

            for one, two, face, other in zip(nearest(a), nearest(b), a, b, strict=True):
                where = (one or pair[0], two or pair[1])
                here.setdefault(where, []).append((face, other))
        for where, pairs in here.items():
            if where not in self.crossed:
                self.crossed[where] = np.zeros(len(self.times), dtype=int)
            counts = self.crossed[where]
            counts[frame] = len(pairs)
            if frame and counts[frame - 1]:
                peak = peaks[where]
                if counts[peak] >= len(pairs):
                    continue
                del self.peak_faces[where, peak]
            peaks[where] = frame
            self.peak_faces[where, frame] = np.asarray(pairs)

    def _frame(self):
        self.center = self.joints["hips"].copy()
        bottom, top, across = self.rest_floor, self.rest_floor, 0.0
        previous, peaks = {}, {}
        for frame in range(len(self.times)):
            points = self._points(frame)
            used = points[self.visible]
            if not np.isfinite(used).all():
                raise Problem(422, tr("目标角色第 {frame} 帧的顶点坐标无效", frame=frame), code="MOTION_MESH_INVALID")
            bottom, top = min(bottom, used[:, 1].min()), max(top, used[:, 1].max())
            across = max(across, 2 * np.abs(used[:, [0, 2]] - self.center[frame, [0, 2]]).max())
            tolerance = float(np.ptp(used, axis=0).max()) * 2e-6  # Same geometric precision as workflow.shape.
            hits = {}
            mesh_clearance.surface_crossings(points, self.groups, tolerance, hits=hits)
            self._observe(frame, points, hits, peaks)
            for side, indices in self.feet.items():
                here = points[indices]
                self.low[side][frame] = here[:, 1].min()
                if frame:
                    # Follow the same piece of surface across this interval. The lowest vertex
                    # can change as a foot rolls; subtracting two different vertices invents slip.
                    last = previous[side]
                    i = np.argmin(here[:, 1] + last[:, 1])
                    self.drag[side][frame] = (here[i] - last[i])[[0, 2]]
                previous[side] = here
        self.center[:, 1] = (top + bottom) / 2
        self.span = max(across, top - bottom)
        if not self.span > 0:
            raise Problem(422, tr("目标角色变形后没有可见的表面"), code="MOTION_MESH_INVALID")

    def picture(self, frame: int):
        scene = quality_render.posed(self.scene, self.sources, self.body.part_slices, self._points(frame))
        center, radius = self.center[frame], self.span / 2
        size = quality_render.SIZE
        scale = (size - 2 * quality_render.PAD) / self.span
        edge = center - size / (2 * scale)
        pair = Image.new("RGB", (2 * size, size))
        # Same handedness as look.VIEWS: screen right is +X in front, +Z in the side view.
        for i, (view, axis) in enumerate(_VIEWS):
            shot = quality_render.render(scene, center - radius, center + radius, view, "y_horiz", (False, False))
            lit = shot.rgba.copy()
            lit[:, :, :3] = np.uint8(lit[:, :, :3] * (shot.clay()[:, :, :1].astype(float) / 240))
            background = look.grid(size, size, edge[axis], edge[1], scale)
            surface = Image.fromarray(lit)
            background.paste(surface, mask=surface)
            pair.paste(background, (size * i, 0))
        return pair

    def sequence(self):
        for frame in range(len(self.times)):
            yield self.picture(frame)

    def shift(self, solved):
        return np.stack([np.interp(self.times, solved.times, axis) for axis in solved.shift.T], axis=1) * self.ratio

    def measurements(self, design, solved, jobs):
        return self.contacts(design, solved) + measure.continuity(design, jobs, self.times, self.joints, shift=self.shift(solved))

    def guides(self, design, solved, frames):
        """World guides use the same height calibration as the clip. A hand guide follows its delivered wrist."""
        lines = (design or {}).get("lines")
        if not lines:
            return {}
        if solved is None:
            self.warnings.append(tr("没有原始设计的位移轨迹，未在角色附图中绘制辅助线"))
            return {}
        src, dst = self.source, self.clip
        base = dst.rest_world[dst.rig["hips"]][:3, 3] - src.rest_world[src.rig["hips"]][:3, 3] * self.ratio
        if self.feet:
            base[1] = self.rest_floor
        elif any(row["in"] == "world" for row in lines):
            self.warnings.append(tr("没有可测量的脚底，世界辅助线以角色站姿胯部对齐"))
        origin = base - self.shift(solved)
        hands = {}
        aligned = motion_edit._compute_aligned_dst_world_qs(
            src.rest_world, src.rig, dst.rest_world, dst.rest_turns, dst.rig, dst.parents)
        for side in SIDES:
            space, slot = side + "Hand", side + "_hand"
            if not any(row["in"] == space for row in lines):
                continue
            if slot not in self.joints:
                self.warnings.append(tr("角色缺少 {slot} 映射，未绘制绑定在该关节的辅助线", slot=slot))
                lines = [line for line in lines if line["in"] != space]
                continue
            node = dst.rig[slot]
            chain = motion_edit._parents_first({node}, dst.parents)
            turns = {idx: dst.track(idx, "rotation") for idx in chain}
            world = motion_edit._turned_over_time(node, dst.parents, turns, np.arange(len(self.times)))
            hands[space] = hand_frame(side, self.joints[slot], mul(world, inv(aligned[node])), self.ratio)
        return {frame: look.guide_points(lines, frame, origin, hands, self.ratio) for frame in frames} if lines else {}

    def annotated(self, picture, frame, guides):
        """Draw only on a copy of the two panels. Each panel clips its own off-screen endpoints."""
        import cv2

        size = quality_render.SIZE
        scale = (size - 2 * quality_render.PAD) / self.span
        points = np.asarray(guides).reshape(-1, 3)
        color = tuple(round(255 * value) for value in look.ROD)
        out = np.array(picture)
        for i, (view, _) in enumerate(_VIEWS):
            axes, sign = quality_render._camera(view, "y_horiz", (False, False))
            pixels, _ = quality_render.project(points, self.center[frame], axes, sign, scale, size)
            panel = out[:, i * size:(i + 1) * size]
            for a, b in pixels.round().reshape(-1, 2, 2):
                cv2.line(panel, tuple(map(int, a)), tuple(map(int, b)), color, 1, cv2.LINE_AA)
        return Image.fromarray(out)

    def _intersections(self):
        """Report adjacency evidence alongside raw counts. A shared joint does not make a crossing acceptable."""
        if not self.crossed:
            return
        instances = np.empty(len(self.body.points), dtype=int)
        for (node, _), region in self.body.part_slices.items():
            instances[region] = node
        edges = mesh_clearance.SurfaceEdges(self.body.placed(None, np.array([0.]))[0], self.faces, instances)

        def influences(face):
            joints, weights = self.body.joints[face], self.body.weights[face]
            return {self.body.movers[idx][0] for idx in joints[weights > 0]}

        for (a, b), counts in self.crossed.items():
            for start, end in measure._runs(counts > 0):
                procs.check_stop()
                peak = start + int(np.argmax(counts[start:end + 1]))
                faces = self.peak_faces[(a, b), peak]
                shared = sum(not influences(one).isdisjoint(influences(two)) for one, two in faces)
                connected, distance = edges.between(faces[:, 0], faces[:, 1])
                message = tr("目标角色与 {part} 区域的相穿三角面在第 {frame} 帧最多，共 {n} 对", part=b, frame=peak, n=int(counts[peak]))
                message += " · " + tr("共享蒙皮关节的有 {shared} 对，沿网格相连的有 {connected} 对", shared=shared, connected=connected)
                if distance is not None:
                    message += " · " + tr("两组相交面之间最少相隔 {edges} 条网格边", edges=distance)
                yield measure.Finding(a, self.times[start], self.times[end], message, False)

    def contacts(self, design, solved):
        """Surface displacement in contact intervals from the design. Restore travel only for measurement."""
        shift = self.shift(solved)[:, [0, 2]]
        out = []
        if self.feet and abs(self.rest_floor) > 1e-4:
            out.append(measure.Finding("hips", 0, self.times[-1], tr(
                "目标角色站姿脚底的世界坐标 Y 为 {y} 米，指定的支撑高度以此为零点", y=f"{self.rest_floor:.4f}"), False))
        if sum(bool(len(group)) for group in self.groups.values()) < 2:
            out.append(measure.Finding("hips", 0, self.times[-1], tr("目标角色没有足够的独立蒙皮区域，未测量肢体表面相交"), False))
        out.extend(self._intersections())
        for side, intervals in solved.planted.items():
            part = side + "Foot"
            if side not in self.feet:
                out.append(measure.Finding(part, 0, self.times[-1], tr("目标角色没有足够的脚部蒙皮顶点，未测量表面接触"), False))
                continue
            level = np.interp(self.times, solved.times, solved.ground[side]) * self.ratio
            height = (self.low[side] - self.rest_floor - level) * 1000
            # Treat adjacent stands separately even when no airborne frame lies between them.
            for interval in intervals:
                down = measure._down([interval], self.times, design["seconds"], design["loop"])
                for a, b in measure._runs(down):
                    delta = self.drag[side][a + 1:b + 1] + np.diff(shift[a:b + 1], axis=0)
                    drift = np.linalg.norm(delta, axis=1).sum() * 1000
                    gap = height[a:b + 1]
                    out.append(measure.Finding(part, self.times[a], self.times[b], tr(
                        "目标角色支撑期脚底相对指定地面为 {low} 至 {high} 毫米，逐帧跟踪最低处同一顶点的累计水平位移为 {drag} 毫米",
                        low=f"{gap.min():z.1f}", high=f"{gap.max():z.1f}", drag=f"{drift:.1f}"), False))
        return out


def gallery(folder, review, views, design, solved_or_motion, *, original=False):
    """One posed stream feeds the full video, compact thumbnail and annotated moments."""
    from . import make

    count = len(views.times)
    solved = solved_or_motion if isinstance(solved_or_motion, make.Solved) else None
    motion = solved.motion if solved else solved_or_motion
    at = {}
    for seconds, title in make.moments(design, motion):
        at.setdefault(min(count - 1, frame_index(seconds)), []).append(title)
    for (a, b), counts in views.crossed.items():
        frame = int(counts.argmax())
        at.setdefault(frame, []).append(tr("{part} 和 {other} 表面相交", part=a, other=b))
    guides = views.guides(design, solved, at)
    selected, small, step = [], [], look.thumbnail_stride(count)

    def frames():
        for frame, picture in enumerate(views.sequence()):
            if frame in at:
                selected.append(views.annotated(picture, frame, guides[frame]) if guides else picture)
            if frame % step == 0:
                small.append(picture)
            yield picture

    path = review.movie(None if original else folder / "movement.mp4", frames(), count, FPS, screen=folder / "movement.webm")
    times = [(frame / FPS, " · ".join(filter(None, names))) for frame, names in sorted(at.items())]
    gallery = make.gallery(folder, "motion", views.times[-1], look.thumbnail(small, step), times, selected)
    if guides:
        gallery["guides"] = tr("关键帧附图中的绿线是设计辅助线，能透过角色显示。角色视频和交付文件不含辅助线")
    if views.warnings:
        gallery["surfaceNotes"] = views.warnings
    return path, count, gallery
