"""The time line of a scene as an asset of the Timeline package, and what the director of a prefab needs to know of it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .unity_files import MAIN, NONE, Asset, Flow, Ref, behaviour, seconds, straight

SCRIPTS = {  # of com.unity.timeline
    "Timeline": "bfda56da833e2384a9677cd3c976a436", "Group": "d0fc6f5187a81dc47999eefade6f0935",
    "Animation": "d21dcc2386d650c4597f3633c75a1f98", "Animation clip": "030f85c3f73729f4f976f66ffb23b875",
    "Activation": "21bf7f712d84d26478ebe6a299f21738", "Activation clip": "fde0d25a170598d46a0b9dc16b4527a5",
    "Audio": "8b22792c3b570444eb18cb78c2af3a74", "Audio clip": "4f10dd60657c6004587f237a7e90f8e4",
    "Control": "15e0374501f39d54eb30235764636e0e", "Control clip": "48853ae485fa386428341ac1ea122570",
}
FLAT = Flow("{x: 0, y: 0, z: 0}")
EVEN = Flow("{x: 0, y: 0, z: 0, w: 1}")
TRACKS = {  # what a track has beside its clips
    "Group": {}, "Control": {}, "Activation": {"m_PostPlaybackState": 2},  # as it was before
    "Audio": {"m_TrackProperties": {"volume": 1, "stereoPan": 0, "spatialBlend": 0}},
    "Animation": {
        "m_InfiniteClipPreExtrapolation": 0, "m_InfiniteClipPostExtrapolation": 0, "m_InfiniteClipOffsetPosition": FLAT, "m_InfiniteClipOffsetEulerAngles": FLAT, "m_InfiniteClipTimeOffset": 0,
        "m_InfiniteClipRemoveOffset": 0, "m_InfiniteClipApplyFootIK": 1, "mInfiniteClipLoop": 0, "m_MatchTargetFields": 63, "m_Position": FLAT, "m_EulerAngles": FLAT, "m_AvatarMask": NONE,
        "m_ApplyAvatarMask": 1, "m_TrackOffset": 1, "m_InfiniteClip": NONE, "m_OpenClipOffsetRotation": EVEN, "m_Rotation": EVEN, "m_ApplyOffsets": 0},
}
BLENDS = {"Animation", "Audio"}  # where the clips of a track may overlap


class Timeline:
    def __init__(self, title: str, guid: str, fps: float, length: float):
        self.asset, self.title, self.guid, self.fps, self.length = Asset(), title, guid, fps, length
        self.first: list[Ref] = []
        self.within: dict[int, list[Ref]] = {}
        self.clips: dict[int, list[Mapping[str, Any]]] = {}
        self.bindings: list[Mapping[str, Any]] = []
        self.references: list[Mapping[str, Any]] = []

    def track(self, kind: str, key: str, name: str, *, group: int | None = None, moves: int | None = None, muted: bool = False) -> int:
        """`moves`: the object of the prefab that the track belongs to."""
        at = self.asset.id(f"track {key}")
        (self.first if group is None else self.within[group]).append(Ref(at))
        self.within[at], self.clips[at] = [], []
        self.asset.put("MonoBehaviour", at, behaviour(Ref(MAIN_SCRIPT, SCRIPTS[kind]), {
            "m_Version": 3, "m_AnimClip": NONE, "m_Locked": 0, "m_Muted": muted, "m_CustomPlayableFullTypename": "", "m_Curves": NONE, "m_Parent": Ref(MAIN if group is None else group),
            "m_Children": self.within[at], "m_Clips": self.clips[at], "m_Markers": {"m_Objects": []}, **TRACKS[kind]}, name=name, hidden=1))
        if moves is not None:
            self.bindings.append({"key": Ref(at, self.guid, 2), "value": Ref(moves)})
        return at

    def clip(self, kind: str, track: int, key: str, name: str, start: float, lasts: float, fields: Mapping[str, Any], *, speed: float = 1, holds: bool = False) -> None:
        """`start` and `lasts` in seconds of the time line. `holds`: what it moves stays as it is at its ends before and after it."""
        at = self.asset.id(f"clip {key}")
        self.asset.put("MonoBehaviour", at, behaviour(Ref(MAIN_SCRIPT, SCRIPTS[f"{kind} clip"]), fields, name=name, hidden=1))
        blend = -1 if kind in BLENDS else 0
        self.clips[track].append({
            "m_Version": 1, "m_Start": seconds(start), "m_ClipIn": 0, "m_Asset": Ref(at), "m_Duration": seconds(lasts), "m_TimeScale": seconds(speed), "m_ParentTrack": Ref(track), "m_EaseInDuration": 0,
            "m_EaseOutDuration": 0, "m_BlendInDuration": blend, "m_BlendOutDuration": blend, "m_MixInCurve": straight((0, 1), (0, 1)), "m_MixOutCurve": straight((0, 1), (1, 0)), "m_BlendInCurveMode": 0,
            "m_BlendOutCurveMode": 0, "m_ExposedParameterNames": [], "m_AnimationCurves": NONE, "m_Recordable": 0, "m_PostExtrapolationMode": int(holds), "m_PreExtrapolationMode": int(holds),
            "m_PostExtrapolationTime": Flow("Infinity") if holds else 0, "m_PreExtrapolationTime": seconds(start) if holds else 0, "m_DisplayName": name})

    # what the tracks play
    def motion(self, track: int, key: str, name: str, start: float, lasts: float, asset: Ref, *, speed: float = 1, loop: bool = False, holds: bool = True) -> None:
        self.clip("Animation", track, key, name, start, lasts, {
            "m_Clip": asset, "m_Position": FLAT, "m_EulerAngles": FLAT, "m_UseTrackMatchFields": 1, "m_MatchTargetFields": 63, "m_RemoveStartOffset": 1, "m_ApplyFootIK": 1, "m_Loop": 1 if loop else 2,
            "m_Version": 1, "m_Rotation": EVEN}, speed=speed, holds=holds)

    def shown(self, track: int, key: str, name: str, start: float, lasts: float) -> None:
        self.clip("Activation", track, key, name, start, lasts, {})

    def sound(self, track: int, key: str, name: str, start: float, lasts: float, asset: Ref, volume: float, loop: bool) -> None:
        self.clip("Audio", track, key, name, start, lasts, {"m_Clip": asset, "m_Loop": loop, "m_bufferingTime": 0.1, "m_ClipProperties": {"volume": volume}})

    def control(self, track: int, key: str, name: str, start: float, lasts: float, at: int, *, shows: bool) -> None:
        """`at`: a GameObject of the prefab, which the clip shows or whose scripts it leads."""
        said = f"object-{self.asset.id(key)}"
        self.clip("Control", track, key, name, start, lasts, {
            "sourceGameObject": {"exposedName": said, "defaultValue": NONE}, "prefabGameObject": NONE, "updateParticle": 0, "particleRandomSeed": 1, "updateDirector": 0, "updateITimeControl": not shows,
            "searchHierarchy": 0, "active": shows, "postPlayback": 2, "directorOnClipEnd": 0})
        self.references.append({said: Ref(at)})

    def bytes(self) -> bytes:
        self.asset.put("MonoBehaviour", MAIN, behaviour(Ref(MAIN_SCRIPT, SCRIPTS["Timeline"]), {
            "m_Version": 0, "m_Tracks": self.first, "m_FixedDuration": seconds(self.length), "m_EditorSettings": {"m_Framerate": seconds(self.fps), "m_ScenePreview": 1}, "m_DurationMode": 1,
            "m_MarkerTrack": NONE}, name=self.title))
        return self.asset.text()

    def director(self) -> dict[str, Any]:
        """The fields of the PlayableDirector that plays it when a game asks for it."""
        return {"m_Enabled": 1, "serializedVersion": 3, "m_PlayableAsset": Ref(MAIN, self.guid, 2), "m_InitialState": 0, "m_WrapMode": 2, "m_DirectorUpdateMode": 1, "m_InitialTime": 0,
                "m_SceneBindings": self.bindings, "m_ExposedReferences": {"m_References": self.references}}


MAIN_SCRIPT = 11500000  # the class in the file of a script
