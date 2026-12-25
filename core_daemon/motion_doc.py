"""Editable motion documents and immutable, per-clip SQLite revisions."""
from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from typing import Annotated, Any, Literal

from pydantic import Field, FiniteFloat, model_validator

from .i18n import tr
from .store import Problem, Store
from .request_body import RequestBody


class StageBody(RequestBody):
    """The body a motion is shown on: a rigged model of the library, or one of the built-in mannequins."""
    modelId: str | None = Field(default=None, min_length=1)
    mannequin: Literal["female", "male"] | None = None

    @model_validator(mode="after")
    def one_body(self):
        if (self.modelId is None) == (self.mannequin is None):
            raise ValueError("A body is named by modelId or by mannequin")
        return self


class ClipRef(RequestBody):
    """A motion of the library, one that is built in, or the sample the empty stage shows."""
    assetId: str | None = None
    presetId: str | None = None
    sample: Literal["walk"] | None = None

    @model_validator(mode="after")
    def one_clip(self):
        if sum(value is not None for value in (self.assetId, self.presetId, self.sample)) != 1:
            raise ValueError("A clip is named by assetId, by presetId or by sample")
        return self


class PoseKeyOverride(RequestBody):
    """The pose of one joint at one frame, in the space of its parent bone. `body` names the body it was set on; without it,
    `bone` and the values are those of the clip's own skeleton. `reach` has the frames over which the key fades out before and
    after it where no other key of the joint follows; a side without a number fades up to the end of the clip."""
    frame: int = Field(ge=0)
    bone: str = Field(min_length=1)
    rotation: Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)] | None = None
    translation: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] | None = None
    ease: Literal["linear", "smooth", "step"] = "smooth"
    reach: tuple[Annotated[int, Field(ge=0)] | None, Annotated[int, Field(ge=0)] | None] | None = None
    body: StageBody | None = None

    @model_validator(mode="after")
    def valid_pose(self):
        if self.rotation is None and self.translation is None:
            raise ValueError("A pose key needs a rotation or translation")
        if self.rotation is not None and sum(v * v for v in self.rotation) < 1e-24:
            raise ValueError("Rotation quaternion has zero length")
        return self


class ContactInterval(RequestBody):
    effector: Literal["left_foot", "right_foot", "left_hand", "right_hand"]
    startFrame: int = Field(ge=0)
    endFrame: int = Field(ge=0)
    locked: bool = True

    @model_validator(mode="after")
    def ordered_interval(self):
        if self.endFrame < self.startFrame:
            raise ValueError("endFrame precedes startFrame")
        return self


class SocketCapsule(RequestBody):
    start: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
    end: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
    radius: FiniteFloat = Field(default=0.035, gt=0)


class SecondaryHandTarget(RequestBody):
    bone: str = Field(min_length=1)
    gripOffset: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    gripAxis: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] | None = None
    poleHint: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] | None = None
    weight: FiniteFloat = Field(default=1.0, ge=0, le=1)
    startFrame: int | None = Field(default=None, ge=0)
    endFrame: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def valid_range(self):
        if self.startFrame is not None and self.endFrame is not None and self.endFrame < self.startFrame:
            raise ValueError("endFrame precedes startFrame")
        return self


class SocketConstraint(RequestBody):
    id: str = Field(min_length=1)
    primaryBone: str = Field(min_length=1)
    localOffset: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    localRotationDeg: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    secondaryHand: SecondaryHandTarget | None = None
    collisionCapsules: list[SocketCapsule] = Field(default_factory=list)


class RigProfileModel(RequestBody):
    version: Literal[2] = 2
    rigType: Literal["humanoid", "quadruped", "winged", "multi_limb", "custom"] = "humanoid"
    skeletonStandard: str | None = None
    rootBone: str | None = None
    slotMap: dict[str, str] = Field(default_factory=dict)
    directPairs: dict[str, str] = Field(default_factory=dict)
    chains: list[list[str]] = Field(default_factory=list)


class MotionDocumentModel(RequestBody):
    """What was changed on a clip. `baseAssetId` is the clip the keys lie on, which does not have them; None: the asset
    itself. `keysInClip`: the asset was made from keys that can no longer be told from its motion."""
    assetId: str
    baseAssetId: str | None = None
    keysInClip: bool = False
    clipIndex: int = Field(default=0, ge=0)
    fps: FiniteFloat = Field(default=30.0, gt=0)
    rootMotionMode: Literal["in_place", "root_motion"] = "in_place"
    overrides: list[PoseKeyOverride] = Field(default_factory=list)
    contacts: list[ContactInterval] = Field(default_factory=list)
    socketConstraints: list[SocketConstraint] = Field(default_factory=list)
    autoPhysics: bool = False
    physicsBlend: FiniteFloat = Field(default=0.65, ge=0, le=1)
    replaceSource: bool = False


def _connect(store: Store) -> sqlite3.Connection:
    folder = store.root / "production"
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "motion_docs.db")
    db.execute("""CREATE TABLE IF NOT EXISTS motion_docs (
        asset_id TEXT NOT NULL, clip_index INTEGER NOT NULL, revision INTEGER NOT NULL,
        payload TEXT NOT NULL, PRIMARY KEY (asset_id, clip_index, revision)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS bone_maps (
        model_id TEXT PRIMARY KEY,
        payload TEXT NOT NULL
    )""")
    return db


def save_bone_map(store: Store, model_id: str, bone_map: dict[str, Any]) -> dict[str, Any]:
    import json

    if isinstance(bone_map, dict) and bone_map.get("version") == 2:
        profile = RigProfileModel.model_validate(bone_map)
        cleaned_payload: dict[str, Any] = {
            "version": 2,
            "rigType": profile.rigType,
            "skeletonStandard": (profile.skeletonStandard or "").strip() or None,
            "rootBone": (profile.rootBone or "").strip() or None,
            "slotMap": {
                str(k).strip(): str(v).strip()
                for k, v in profile.slotMap.items()
                if str(k).strip() and str(v).strip()
            },
            "directPairs": {
                str(k).strip(): str(v).strip()
                for k, v in profile.directPairs.items()
                if str(k).strip() and str(v).strip()
            },
            "chains": [
                [str(b).strip() for b in ch if str(b).strip()]
                for ch in profile.chains
                if len([b for b in ch if str(b).strip()]) >= 2
            ],
        }
        with closing(_connect(store)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO bone_maps(model_id, payload) VALUES(?, ?) "
                "ON CONFLICT(model_id) DO UPDATE SET payload=excluded.payload",
                (model_id, json.dumps(cleaned_payload, ensure_ascii=False, sort_keys=True)),
            )
        return cleaned_payload

    cleaned = {
        str(k).strip(): str(v).strip()
        for k, v in (bone_map or {}).items()
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
    }
    with closing(_connect(store)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "INSERT INTO bone_maps(model_id, payload) VALUES(?, ?) "
            "ON CONFLICT(model_id) DO UPDATE SET payload=excluded.payload",
            (model_id, json.dumps(cleaned, ensure_ascii=False, sort_keys=True)),
        )
    return cleaned


def load_rig_profile(store: Store, model_id: str) -> dict[str, Any] | None:
    """Load saved v2 rig profile. Raises INVALID_RIG_PROFILE if the stored payload is invalid."""
    import json

    with closing(_connect(store)) as db:
        row = db.execute("SELECT payload FROM bone_maps WHERE model_id=?", (model_id,)).fetchone()
    if not row:
        return None
    try:
        parsed = json.loads(row[0])
    except ValueError as exc:
        raise Problem(
            422,
            tr("资产 {asset_id} 的骨架映射配置 JSON 无效", asset_id=model_id),
            code="INVALID_RIG_PROFILE",
            extra={"assetId": model_id},
        ) from exc
    if not isinstance(parsed, dict):
        raise Problem(
            422,
            tr("资产 {asset_id} 的骨架映射配置格式无效", asset_id=model_id),
            code="INVALID_RIG_PROFILE",
            extra={"assetId": model_id},
        )
    if parsed.get("version") == 2:
        try:
            return RigProfileModel.model_validate(parsed).model_dump()
        except Exception as exc:
            raise Problem(
                422,
                tr("资产 {asset_id} 的骨架映射配置校验失败：{reason}", asset_id=model_id, reason=str(exc)),
                code="INVALID_RIG_PROFILE",
                extra={"assetId": model_id},
            ) from exc
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in parsed.items()):
        raise Problem(
            422,
            tr("资产 {asset_id} 的骨架槽位映射包含非字符串键值", asset_id=model_id),
            code="INVALID_RIG_PROFILE",
            extra={"assetId": model_id},
        )
    flat = {k.strip(): v.strip() for k, v in parsed.items() if k.strip() and v.strip()}
    return {
        "version": 2,
        "rigType": "humanoid",
        "skeletonStandard": None,
        "rootBone": None,
        "slotMap": flat,
        "directPairs": {},
        "chains": [],
    }


def recorded_loop(operation: Any) -> bool | None:
    """Whether the operation that made a motion says that it loops; None when it does not say. The engine importers
    loop a clip only on this mark, never on its name."""
    if not isinstance(operation, dict):
        return None
    if isinstance(operation.get("loop"), bool):
        return operation["loop"]
    frames = operation.get("loopBlendFrames")
    return True if isinstance(frames, (int, float)) and int(frames) > 0 else None


def inherited_loop(store: Store, motion_id: str, blended_frames: int = 0) -> dict[str, bool]:
    """The `loop` entry for the operation of a motion made from `motion_id` over its full length: a clip that loops
    still loops after a retarget or an edit. Blending the end into the start makes it loop whatever the source was."""
    loop = True if blended_frames > 0 else recorded_loop(store.operation(motion_id))
    return {} if loop is None else {"loop": loop}


def copy_rig_profile(store: Store, src_model_id: str | None, dst_model_id: str) -> None:
    if not src_model_id or src_model_id == dst_model_id:
        return
    profile = load_rig_profile(store, src_model_id)
    if profile:
        save_bone_map(store, dst_model_id, profile)


def save_doc(store: Store, document: MotionDocumentModel | dict[str, Any]) -> int:
    doc = MotionDocumentModel.model_validate(document)
    key = (doc.assetId, doc.clipIndex)
    with closing(_connect(store)) as db, db:
        # Serialize revision allocation and insertion across worker connections.
        db.execute("BEGIN IMMEDIATE")
        revision, = db.execute(
            "SELECT COALESCE(MAX(revision), 0) + 1 FROM motion_docs WHERE asset_id=? AND clip_index=?", key
        ).fetchone()
        db.execute("INSERT INTO motion_docs VALUES (?, ?, ?, ?)", (*key, revision, doc.model_dump_json()))
    return revision


def load_doc(store: Store, asset_id: str, clip_index: int = 0, *, revision: int | None = None) -> MotionDocumentModel | None:
    query = "SELECT payload FROM motion_docs WHERE asset_id=? AND clip_index=?"
    args = (asset_id, clip_index)
    if revision is not None:
        query += " AND revision=?"
        args += (revision,)
    with closing(_connect(store)) as db:
        row = db.execute(query + " ORDER BY revision DESC LIMIT 1", args).fetchone()
    return MotionDocumentModel.model_validate_json(row[0]) if row else None


# The kinds of operation that bake a document. Older versions of the app wrote the second one for an agent.
BAKED = ("motion_document_commit", "motion_doc_commit")


def kept(store: Store, asset_id: str, clip_index: int = 0) -> MotionDocumentModel | None:
    """The saved document of a clip that still has the clip its keys lie on; None: the clip is its own start."""
    saved = load_doc(store, asset_id, clip_index)
    if saved is None or saved.baseAssetId is None:
        return None
    try:
        store.asset(saved.baseAssetId)
    except Problem as exc:
        if exc.status == 404:
            return None
        raise
    return saved


def kept_keys(store: Store, asset_id: str) -> MotionDocumentModel | None:
    """The document of a clip that is nothing but its base with keys on it. Physics and grips are only in the baked clip."""
    saved = kept(store, asset_id)
    if saved is None or (saved.autoPhysics and saved.physicsBlend) or saved.socketConstraints:
        return None
    return saved


def bases(store: Store) -> dict[str, set[str]]:
    """The clips that documents lie on, each with the assets whose current document needs it. Of a document that cannot be read,
    the last revision that can counts: opening it reports the damage, deleting a motion does not wait for that."""
    found: dict[str, set[str]] = {}
    with closing(_connect(store)) as db:
        rows = db.execute("SELECT asset_id, payload, MAX(revision) FROM motion_docs WHERE json_valid(payload) GROUP BY asset_id, clip_index").fetchall()
    for asset_id, payload, _ in rows:
        base = json.loads(payload).get("baseAssetId")
        if base and base != asset_id:
            found.setdefault(base, set()).add(asset_id)
    return found
