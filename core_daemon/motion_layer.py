"""Pose keys on top of a clip: brought from one body onto another, baked into the clip, and kept so that they can be changed
again later."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Callable, Sequence

from . import motion_doc, motion_edit, motion_library, production, projects
from .i18n import tr
from .motion_doc import ClipRef, MotionDocumentModel, PoseKeyOverride, StageBody
from .presets import library, store as preset_store
from .store import Problem, Store


SAMPLE_STANDARD = "quaternius_ual"


@dataclass
class _Clip:
    data: bytes
    rig: dict[str, Any]  # how its bone map is found
    loop: bool


def _bytes_of(store: Store, ident: str) -> motion_edit.GlbBytes:
    return motion_edit.GlbBytes(store.read_asset_bytes(ident, purpose="internal"), ident)


def _opened(store: Store, clip: ClipRef, clip_index: int) -> _Clip:
    """The clip without its keys."""
    if clip.assetId:
        kept = motion_doc.kept(store, clip.assetId, clip_index)
        return _Clip(_bytes_of(store, kept.baseAssetId if kept else clip.assetId), {"store": store, "source_asset_id": clip.assetId},
                     motion_doc.asset_loop(store, clip.assetId, clip_index) is True)
    if clip.presetId:
        entry = library.get(f"motion.{clip.presetId}")
        return _Clip(motion_library.prepared_clip(clip.presetId), {"source_skeleton_standard": entry.get("skeletonStandard")}, entry["loop"])
    return _Clip(production.find_demo_walk_glb().read_bytes(), {"source_skeleton_standard": SAMPLE_STANDARD}, production.DEMO_WALK["loop"])


def _carried(document: Any, rig: dict[str, int], key: PoseKeyOverride, found: tuple[int, Any, Any] | None) -> PoseKeyOverride | None:
    """`key` as `_Calibration.key_onto` gives it for the skeleton of `document`, its joint named by the slot where that names the same one."""
    if found is None or (found[1] is None and found[2] is None):
        return None
    node, rotation, translation = found
    return key.model_copy(update={"body": None, "bone": key.bone if rig.get(key.bone) == node else document.gltf["nodes"][node]["name"],
                                  "rotation": rotation, "translation": translation})


class _Bridge:
    """Between a clip and the bodies its keys were set on."""

    def __init__(self, store: Store, clip: _Clip, clip_index: int, fps: float):
        if clip_index:
            raise Problem(422, tr("只有文件里的第一段动作能在角色身上摆姿势"), code="KEYS_FIRST_CLIP_ONLY")
        self.store, self.clip, self.fps, self._opened = store, clip, fps, {}
        document = motion_edit._load_glb(clip.data)
        self.source = motion_edit._SampledClip(document, clip_index, fps, allow_empty=True)

    def to(self, body: StageBody) -> motion_edit._Calibration:
        key = (body.modelId, body.mannequin)
        if key not in self._opened:
            rig = {"store": self.store, "target_asset_id": body.modelId} if body.modelId else {"target_skeleton_standard": "assetstudio_mannequin"}
            data = _bytes_of(self.store, body.modelId) if body.modelId else production.find_mannequin_glb(body.mannequin)
            self._opened[key] = motion_edit._Calibration(motion_edit._load_glb(self.clip.data), motion_edit._load_glb(data),
                                                       source_loop=self.clip.loop, **{**self.clip.rig, **rig})
        return self._opened[key]

    def on_clip(self, key: PoseKeyOverride) -> PoseKeyOverride | None:
        """The key on the clip's own skeleton; None if that has no such joint."""
        if key.body is None:
            return key
        if key.body.modelId and not _there(self.store, key.body.modelId):
            raise Problem(404, tr("摆这些关键帧用的角色已经删除，它们不能换到别的角色上，也不能保存"), code="KEY_BODY_GONE", extra={"modelId": key.body.modelId})
        there = self.to(key.body)
        return _carried(there.src_doc, there.src_map, key, there.key_onto(
            key.bone, self.source.seconds(key.frame), key.rotation, key.translation, back=True))

    def on_body(self, key: PoseKeyOverride, body: StageBody) -> PoseKeyOverride | None:
        """The key on `body`; None if either of the two has no such joint."""
        if key.body == body:
            return key
        own, there = self.on_clip(key), self.to(body)
        found = own and there.key_onto(own.bone, self.source.seconds(own.frame), own.rotation, own.translation)
        if not found or (found[1] is None and found[2] is None):
            return None
        slot = key.bone if there.dst_map.get(key.bone) == found[0] else next((name for name, node in there.dst_map.items() if node == found[0]), None)
        return own.model_copy(update={"body": body, "bone": slot, "rotation": found[1], "translation": found[2]}) if slot else None


def on_body(store: Store, clip: ClipRef, body: StageBody, clip_index: int, fps: float, keys: Sequence[PoseKeyOverride]) -> dict[str, Any]:
    """What the stage needs to show and change the keys of a clip on `body`: `joints` are the slots both have, `keys` the
    given ones there, None for one that has no joint there."""
    opened = _opened(store, clip, clip_index)
    bridge = _Bridge(store, opened, clip_index, fps)
    there = bridge.to(body)
    carried = {target for _, _, target in there.mapped_pairs}
    return {"joints": [slot for slot, node in there.dst_map.items() if node in carried], "loop": opened.loop, "lastFrame": len(bridge.source.times) - 1,
            "keys": [bridge.on_body(key, body) for key in keys]}


def onto(store: Store, doc: MotionDocumentModel, data: bytes, **rig: Any) -> tuple[MotionDocumentModel, list[PoseKeyOverride]]:
    """What a saved document adds to its clip, for another motion on the skeleton `data` has, and the keys that motion has no frame
    or no joint for. `rig`: how the bone map of `data` is found (`target_*` of `retarget_motion`)."""
    own = _bytes_of(store, doc.baseAssetId)
    source = motion_edit._SampledClip(motion_edit._load_glb(own), doc.clipIndex, doc.fps, allow_empty=True)
    there = motion_edit._Calibration(motion_edit._load_glb(own), motion_edit._load_glb(data), store=store, source_asset_id=doc.assetId, ground_feet=False, **rig)
    last = len(motion_edit._SampledClip(motion_edit._load_glb(data), 0, doc.fps, allow_empty=True).times) - 1
    keys, left = [], []
    for key in doc.overrides:
        found = key.frame <= last and _carried(there.dst_doc, there.dst_map, key, there.key_onto(
            key.bone, source.seconds(key.frame), key.rotation, key.translation))
        if found and (found.rotation is None, found.translation is None) == (key.rotation is None, key.translation is None):
            keys.append(found)
        else:
            left.append(key)
    # Without `contacts`: where the feet stand belongs to the old motion.
    more = doc.model_dump(include={"fps", "rootMotionMode", "socketConstraints", "autoPhysics", "physicsBlend"})
    return MotionDocumentModel.model_validate({**more, "assetId": doc.assetId, "overrides": keys}), left


def adds(doc: MotionDocumentModel) -> bool:
    """Whether a document changes its clip at all."""
    return bool(doc.overrides or (doc.autoPhysics and doc.physicsBlend) or doc.socketConstraints)


def bake(data: bytes, doc: MotionDocumentModel, *, loop: bool, **rig: Any) -> bytes:
    """`data` with its document. Where the feet stand is measured when physics needs it and the document does not say."""
    if doc.autoPhysics and "contacts" not in doc.model_fields_set:
        doc.contacts = motion_edit.default_motion_document(data, doc.assetId, doc.clipIndex, doc.fps, **rig).contacts
    return motion_edit.apply_motion_document(data, doc.model_dump(), loop=loop, **rig)


def document(store: Store, asset_id: str, clip_index: int) -> MotionDocumentModel:
    """The document a change goes on from: the saved one while the clip its keys lie on is there, else a new one."""
    kept = motion_doc.kept(store, asset_id, clip_index)
    if kept is not None:
        return kept
    fresh = motion_edit.default_motion_document(_bytes_of(store, asset_id), asset_id, clip_index, store=store)
    return fresh.model_copy(update={"keysInClip": _keys_inside(store, asset_id)})


def _keys_inside(store: Store, asset_id: str) -> bool:
    """Whether a motion was made out of one with keys that can no longer be told from it."""
    from .motion_design.make import KIND as DESIGNED, PARTLY

    ahead, seen = [asset_id], set()
    while ahead:
        ident = ahead.pop()
        if ident in seen:
            continue
        seen.add(ident)
        rows = store.history(ident)
        made = {row["id"]: row for row in rows}
        row = next(row for row in rows if row["asset"] == ident)
        while row:
            operation = row["operation"] if isinstance(row["operation"], dict) else {}
            if operation.get("kind") in motion_doc.BAKED:
                return True
            if operation.get("kind") == DESIGNED:  # starts from the clip without the keys
                break
            if operation.get("kind") == PARTLY:  # beside its design it is `rest`, and not its parent
                ahead += [operation["rest"]] if _there(store, operation["rest"]) else []
                break
            # A motion put on a character or joined to others comes from these; its parent is the character or the first of them.
            sources = [operation.get("motionId"), *(clip.get("assetId") for clip in operation.get("clips") or ())]
            ahead += [source for source in sources if source and _there(store, source)]
            row = made.get(row["parent"])
    return False


def _there(store: Store, asset_id: str) -> bool:
    try:
        store.asset(asset_id)
    except Problem as exc:
        if exc.status == 404:
            return False
        raise
    return True


def commit(store: Store, given: MotionDocumentModel, *, name: str | None = None, source: str = "motion", reviewed: str | None = None) -> dict[str, Any]:
    """Bakes a document into a new version of its clip. The keys are kept with the clip they lie on, so that the next change
    starts from that one. With `replaceSource` the version it was made from leaves the library's list and stays in its history."""
    asset_id, meta = given.assetId, store.asset(given.assetId)
    kept = motion_doc.kept(store, asset_id, given.clipIndex)
    base = given.baseAssetId or asset_id
    if base != asset_id and (kept is None or base != kept.baseAssetId):
        raise Problem(422, tr("关键帧所在的原始动作不是这段动作的，请重新打开它再修改"), code="MOTION_BASE_UNKNOWN", extra={"baseAssetId": base})
    clip = _Clip(_bytes_of(store, base), {"store": store, "source_asset_id": asset_id},
                 motion_doc.asset_loop(store, asset_id, given.clipIndex) is True)
    keys = list(given.overrides)
    if any(key.body for key in keys):
        bridge = _Bridge(store, clip, given.clipIndex, given.fps)
        keys = [bridge.on_clip(key) for key in given.overrides]
        for key, there in zip(given.overrides, keys):
            if there is None:
                raise Problem(422, tr("这段动作里没有关节 {bone}，第 {frame} 帧的关键帧放不上去", bone=key.bone, frame=key.frame),
                              code="KEY_JOINT_NOT_IN_CLIP", extra={"bone": key.bone, "frame": key.frame})
    doc = given.model_copy(update={"overrides": keys, "baseAssetId": base, "keysInClip": _keys_inside(store, base), "replaceSource": False})
    if not adds(doc):
        if base == asset_id:
            raise Problem(422, tr("没有关键帧，也没有打开物理校正，没有可以保存的修改"), code="NOTHING_TO_SAVE")
        store.bring_back(base)
        if given.replaceSource:
            store.set_aside(asset_id)
        return store.asset(base)
    data = bake(clip.data, doc, loop=clip.loop, store=store)
    if reviewed is not None and hashlib.sha256(data).hexdigest() != reviewed:
        raise Problem(409, tr("应用关键帧后的动作和审片时不同，请重新预览并确认后入库"), code="MOTION_REVIEW_CHANGED")
    stem = production._clean_motion_base_stem(meta.get("name"), "motion") + ("" if given.replaceSource else "_edited")
    # The document first: a version whose keys cannot be told from its motion any more must not come to be.
    motion_doc.save_doc(store, doc.model_copy(update={"assetId": "glb-" + hashlib.sha256(data).hexdigest()}))
    record = store.import_bytes(
        data, f"{production.sanitize_name(name, stem) if name else stem}.glb", source=source, parent_id=asset_id, category=meta.get("category"),
        tags=meta.get("tags") or None, skeleton_standard=meta.get("skeletonStandard"), motion_category=meta.get("motionCategory"),
        operation={"kind": motion_doc.BAKED[0], "parentId": asset_id, "baseAssetId": base, "clipIndex": doc.clipIndex, "keys": len(keys),
                   "replaceSource": given.replaceSource, **motion_doc.inherited_loop(store, asset_id)})
    motion_doc.copy_rig_profile(store, asset_id, record["id"])
    if given.replaceSource and record["id"] != asset_id:
        store.set_aside(asset_id)
    return record


def commit_builtin(store: Store, clip: ClipRef, given: dict[str, Any]) -> dict[str, Any]:
    """Keys on a motion that is not in the library: a copy of it with the keys. `given` is a document without its `assetId`."""
    def base() -> dict[str, Any]:
        if clip.presetId:
            return motion_library.generate_preset_motion(store, clip.presetId)["asset"]
        return store.import_bytes(
            production.find_demo_walk_glb().read_bytes(), production.DEMO_WALK["name"] + ".glb", source="motion", category="motion_clip",
            tags=list(production.DEMO_WALK["tags"]), operation={"kind": "sample", "loop": production.DEMO_WALK["loop"]},
            skeleton_standard=SAMPLE_STANDARD, motion_category="locomotion")

    return commit_on_new(store, base, lambda _: given)


def commit_on_new(store: Store, make: Callable[[], dict[str, Any]], given: Callable[[dict[str, Any]], dict[str, Any] | None], *,
                  reviewed: str | None = None) -> dict[str, Any]:
    """The motion that `make` puts into the library, with the document `given` has for it (without its `assetId`), if any. The motion
    without the keys is only listed in the library if it was there before."""
    began, listed = time.time(), {row["id"] for row in store.list_assets(project=projects.ALL_PROJECTS)}
    base = make()
    alone = base["id"] not in listed
    try:
        on_it = given(base)
        return base if on_it is None else commit(store, MotionDocumentModel.model_validate({**on_it, "assetId": base["id"], "replaceSource": alone}),
                                               reviewed=reviewed)
    except BaseException:
        if base["createdAt"] >= began:
            store.delete_asset(base["id"])
        elif alone:
            store.set_aside(base["id"])
        raise
