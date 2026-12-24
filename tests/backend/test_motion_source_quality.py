"""Source reliability is decided before any interpolation can hide failed tracking."""
from types import SimpleNamespace
import struct
import sys

import numpy as np
import pytest
from engine_clips import engine_clip
from motion_fixtures import track

from core_daemon import motion_edit, motion_engine as engine, motion_quality as quality


def measured():
    return {j: np.array([0.,0.,0.,1.]) for j in engine.JOINT_ORDER}


def assess(frames):
    return quality.assess([i/30 for i in range(len(frames))],frames,[.9]*len(frames),
                          source_fps=30.,limited=False,foot_lock=True)


def without(joints, frames=range(40), count=40):
    """`count` measured frames, of which `frames` lack `joints`; None: the whole person."""
    rows = [measured() for _ in range(count)]
    for i in frames:
        rows[i] = {**rows[i], **{joint: None for joint in joints}} if joints else None
    return rows


@pytest.mark.parametrize("frames,blockers", [
    *(pytest.param(without(None, range(5, n), n), ["sparse_pose"], id=f"all-of-{n}-frames") for n in (1, 2, 5)),
    pytest.param([], ["sparse_pose", "limb_coverage"], id="no-frames"),
    pytest.param(without(None, range(5, 180), 180), ["sparse_pose", "limb_coverage"], id="five-of-180-frames"),
    pytest.param(without(["LeftLowerArm"]), ["limb_coverage", "limb_gap"], id="one-arm-cropped"),
    pytest.param(without([j for j in engine.JOINT_ORDER if "Left" in j or "Right" in j]), ["limb_coverage", "limb_gap"], id="torso-only"),
    # Most samples are good here: the gap alone is too long to fill in.
    pytest.param(without(None, range(17, 30), 180), ["long_gap"], id="nobody-for-13-of-180-frames"),
    pytest.param(without(["RightLowerLeg"], range(17, 36), 180), ["limb_gap"], id="a-leg-hidden-for-19-of-180-frames"),
])
def test_a_video_that_does_not_show_enough_makes_no_keys(frames, blockers):
    with pytest.raises(engine.InsufficientPoseError) as refused:
        assess(frames)
    assert refused.value.report["blockers"] == blockers


def test_trim_and_interpolation_report_use_input_time():
    frames = [None]*2+[measured()]*15+[None]*4+[measured()]*24+[None]
    lo,hi,report = assess(frames)
    assert (lo,hi) == (2,45)
    assert report["validFrames"] == 39
    assert report["interpolatedFrames"] == 4
    assert report["gaps"] == [{"first":17,"count":4,"seconds":.1333}]
    assert report["torsoConfidence"][17:21] == [0]*4


def test_airborne_height_requires_paired_visible_takeoff_and_landing():
    t = np.arange(36)/30
    rest = (.94,.93,.54,.23)
    jump = (.77,.78,.42,.23)
    marks = [rest]*12+[jump]*12+[rest]*12
    flight = quality.flight_height(t,marks)
    assert np.count_nonzero(flight) == 12 and .26 < max(flight) < .4
    for case in ([rest]*12+[jump]*24, [None]*36, [rest]*12+[(.74,.94,.48,.23)]*12+[rest]*12,
                 [rest]*12+[(.74,.74,.57,.23)]*12+[rest]*12):
        assert not np.any(quality.flight_height(t,case))


def pose_result(valid=True, raised=False):
    if not valid:
        return SimpleNamespace(pose_world_landmarks=None)
    points = np.zeros((33,3))
    points[0] = (0,-.71,-.1)
    for offset, sign in ((0,-1),(1,1)):
        for idx, x, y, z in ((7,.1,-.71,0),(11,.18,-.45,0),(13,.32,-.24,-.02),(15,.35,-.04,-.07),
                             (19,.37,.03,-.11),(23,.11,0,0),(25,.12,.43,-.03),(27,.13,.84,0),
                             (29,.13,.9,.04),(31,.13,.9,-.13)):
            points[idx+offset] = (x*sign,y,z)
    def marks(screen):
        return SimpleNamespace(landmark=[SimpleNamespace(x=.5+x*.5 if screen else x,
            y=.50+y*.48-(.15 if raised else 0) if screen else y,z=z,visibility=.96) for x,y,z in points])
    return SimpleNamespace(pose_world_landmarks=marks(False),pose_landmarks=marks(True))


class Camera:
    def __init__(self,count,fps):
        self.n = count
        self.i = 0
        self.fps = fps
        self.closed = False

    def isOpened(self):
        return True

    def read(self):
        self.i += 1
        return self.i <= self.n, np.zeros((6,6,3),np.uint8)

    def get(self,key):
        if key == 5:
            return self.fps
        # Faulty timestamps at some decoders should not duplicate keys or shift the first frame.
        return 0 if self.i%4 == 0 else (self.i-1)*1000/self.fps+200.

    def release(self):
        self.closed = True


def setup_video(tmp_path,monkeypatch,count=90,fps=45,invalid=False,broken=False):
    camera = Camera(count,fps)
    pose = SimpleNamespace(closed=False)
    pose.process = lambda frame: pose_result(not invalid and camera.i not in (12,13,14),
                                              31<=camera.i<53)
    pose.close = lambda: setattr(pose,"closed",True)
    def tracker(**kwargs):
        if broken:
            raise RuntimeError("model missing")
        return pose
    monkeypatch.setitem(sys.modules,"cv2",SimpleNamespace(VideoCapture=lambda _:camera,CAP_PROP_FPS=5,
                           CAP_PROP_POS_MSEC=0,COLOR_BGR2RGB=4,cvtColor=lambda img,c:img))
    monkeypatch.setitem(sys.modules,"mediapipe",SimpleNamespace(solutions=SimpleNamespace(
                           pose=SimpleNamespace(Pose=tracker))))
    src = tmp_path/"test.mp4"
    src.write_bytes(b"camera test")
    return src, camera, pose


def test_full_pipeline_preserves_signal_and_source_metadata(tmp_path,monkeypatch):
    src,cap,pose = setup_video(tmp_path,monkeypatch)
    blob = engine.video_motion_glb(src)
    assert cap.closed and pose.closed
    report = quality.video_quality(blob)
    assert report["sampledFrames"] == 60 and report["sourceFps"] == 45
    assert report["sampleSeconds"][0] == 0 and 1.94 < report["sampleSeconds"][-1] < 2
    assert np.all(np.diff(report["sampleSeconds"]) > 0)
    assert report["airborneFrames"] > 9 and report["footLock"]
    assert report["interpolatedFrames"] and not report["blockers"]
    doc = motion_edit._load_glb(blob)
    root = track(doc, "Hips", "translation")
    assert len(root) == 60 and np.ptp(root[:,1]) > .2 and np.isfinite(root).all()
    for joint in engine.JOINT_ORDER:
        turns = track(doc, joint, "rotation")
        assert np.allclose(np.linalg.norm(turns, axis=1), 1, atol=1e-5) and (np.sum(turns[1:]*turns[:-1], axis=1) >= 0).all()
    summary = quality.quality_summary(blob)["sourceQuality"]
    assert "torsoConfidence" not in summary and summary["validFrames"] == report["validFrames"]
    assert quality.quality_summary(b"legacy") == {}
    src,_,_ = setup_video(tmp_path,monkeypatch)
    manual = quality.video_quality(engine.video_motion_glb(src,foot_lock=False))
    assert manual["footLock"] is False and manual["correction"] == "relative-hips"


def test_the_trembling_of_a_measured_arm_is_smoothed(tmp_path,monkeypatch):
    src,_,pose = setup_video(tmp_path,monkeypatch)
    shakes = []

    def tremble(_frame):
        seen = pose_result()
        elbow,wrist = (seen.pose_world_landmarks.landmark[i] for i in (13,15))
        shake = .03 if len(shakes)%2 else -.03
        elbow.z,wrist.z = elbow.z+shake,wrist.z+shake
        shakes.append(shake)
        return seen

    pose.process = tremble
    turns = track(motion_edit._load_glb(engine.video_motion_glb(src)), "LeftUpperArm", "rotation")
    steps = np.degrees(2*np.arccos(np.clip(np.sum(turns[1:]*turns[:-1], axis=1), -1, 1)))
    # As measured, the arm turns by up to 25 degrees to and fro between two frames.
    assert len(shakes) == 60 and steps.max() < 7


def test_a_clip_without_a_report_has_none_and_a_broken_one_is_an_error():
    assert quality.video_quality(engine_clip()) is None
    broken = b"{not valid json "
    with pytest.raises(ValueError):
        quality.video_quality(struct.pack("<4sIII4s", b"glTF", 2, 20+len(broken), len(broken), b"JSON")+broken)


def test_release_decoder_on_model_or_source_failure(tmp_path,monkeypatch):
    src,cap,pose = setup_video(tmp_path,monkeypatch,invalid=True)
    with pytest.raises(engine.InsufficientPoseError):
        engine.video_motion_glb(src)
    assert cap.closed and pose.closed
    src,cap,_ = setup_video(tmp_path,monkeypatch,broken=True)
    with pytest.raises(RuntimeError,match="model missing"):
        engine.video_motion_glb(src)
    assert cap.closed
