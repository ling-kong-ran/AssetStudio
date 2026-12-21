"""Editable motion documents and immutable, per-clip SQLite revisions."""
from __future__ import annotations

from contextlib import closing
import sqlite3
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from .store import Store


class PoseKeyOverride(BaseModel):
    frame: int = Field(ge=0)
    bone: str = Field(min_length=1)
    rotation: Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)] | None = None
    translation: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)] | None = None
    ease: Literal["linear", "smooth", "step"] = "smooth"

    @model_validator(mode="after")
    def valid_pose(self):
        if self.rotation is None and self.translation is None:
            raise ValueError("A pose key needs a rotation or translation")
        if self.rotation is not None and sum(v * v for v in self.rotation) < 1e-24:
            raise ValueError("Rotation quaternion has zero length")
        return self


class ContactInterval(BaseModel):
    effector: Literal["left_foot", "right_foot", "left_hand", "right_hand"]
    startFrame: int = Field(ge=0)
    endFrame: int = Field(ge=0)
    locked: bool = True

    @model_validator(mode="after")
    def ordered_interval(self):
        if self.endFrame < self.startFrame:
            raise ValueError("endFrame precedes startFrame")
        return self


class SocketCapsule(BaseModel):
    start: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
    end: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
    radius: FiniteFloat = Field(default=0.035, gt=0)


class SecondaryHandTarget(BaseModel):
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


class SocketConstraint(BaseModel):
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


class RigProfileModel(BaseModel):
    version: Literal[2] = 2
    rigType: Literal["humanoid", "quadruped", "winged", "multi_limb", "custom"] = "humanoid"
    rootBone: str | None = None
    slotMap: dict[str, str] = Field(default_factory=dict)
    directPairs: dict[str, str] = Field(default_factory=dict)
    chains: list[list[str]] = Field(default_factory=list)


class MotionDocumentModel(BaseModel):
    assetId: str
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
    """Load saved v2 rig profile (or upgrade a legacy flat slot map into v2 shape)."""
    import json

    with closing(_connect(store)) as db:
        row = db.execute("SELECT payload FROM bone_maps WHERE model_id=?", (model_id,)).fetchone()
    if not row:
        return None
    try:
        parsed = json.loads(row[0])
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("version") == 2:
        try:
            return RigProfileModel.model_validate(parsed).model_dump()
        except Exception:
            return None
    flat = {
        str(k): str(v)
        for k, v in parsed.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }
    return {
        "version": 2,
        "rigType": "humanoid",
        "rootBone": None,
        "slotMap": flat,
        "directPairs": {},
        "chains": [],
    }


def load_bone_map(store: Store, model_id: str) -> dict[str, str]:
    import json

    with closing(_connect(store)) as db:
        row = db.execute("SELECT payload FROM bone_maps WHERE model_id=?", (model_id,)).fetchone()
    if not row:
        return {}
    try:
        parsed = json.loads(row[0])
        if isinstance(parsed, dict):
            if parsed.get("version") == 2:
                slot_map = parsed.get("slotMap")
                if isinstance(slot_map, dict):
                    return {
                        str(k): str(v)
                        for k, v in slot_map.items()
                        if isinstance(k, str) and isinstance(v, str) and v.strip()
                    }
                return {}
            return {
                str(k): str(v)
                for k, v in parsed.items()
                if isinstance(k, str) and isinstance(v, str) and v.strip()
            }
    except ValueError:
        pass
    return {}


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
