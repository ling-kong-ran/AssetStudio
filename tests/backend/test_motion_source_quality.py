"""Source reliability is decided before any interpolation can hide failed tracking."""
from types import SimpleNamespace
import json
import struct
import sys

import numpy as np
import pytest

from core_daemon import motion_engine as engine, motion_quality as quality


def measured():
    return {j: np.array([0.,0.,0.,1.]) for j in engine.JOINT_ORDER}


def assess(frames):
    return quality.assess([i/30 for i in range(len(frames))],frames,[.9]*len(frames),
                          source_fps=30.,limited=False,foot_lock=True)


@pytest.mark.parametrize("n", [0, 1, 2, 5, 180])
def test_sparse_video_cannot_create_keys(n):
    frames = [measured() if i < 5 else None for i in range(n)]
    with pytest.raises(engine.InsufficientPoseError) as exc:
        assess(frames)
    assert "sparse_pose" in exc.value.report["blockers"]


def test_reject_torso_only_and_one_cropped_arm():
    for absent in [("LeftLowerArm",), tuple(j for j in engine.JOINT_ORDER if "Left" in j or "Right" in j)]:
        frames = [measured() for _ in range(40)]
        for frame in frames:
            for key in absent:
                frame[key] = None
        with pytest.raises(engine.InsufficientPoseError) as exc:
            assess(frames)
        assert "limb_coverage" in exc.value.report["blockers"]


def test_limits_on_sustained_gaps_even_if_most_samples_are_good():
    frames = [measured() for _ in range(180)]
    frames[17:30] = [None]*13
    with pytest.raises(engine.InsufficientPoseError) as exc:
        assess(frames)
    assert "long_gap" in exc.value.report["blockers"] and exc.value.report["coverage"] > .9
    frames = [measured() for _ in range(180)]
    for frame in frames[17:36]:
        frame["RightLowerLeg"] = None
    with pytest.raises(engine.InsufficientPoseError) as exc:
        assess(frames)
    assert "limb_gap" in exc.value.report["blockers"]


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
    size, = struct.unpack_from("<I",blob,12)
    doc = json.loads(blob[20:20+size])
    view = doc["bufferViews"][doc["accessors"][doc["animations"][0]["samplers"][0]["output"]]["bufferView"]]
    root = np.frombuffer(blob, dtype="<f4", count=60*3,offset=28+size+view["byteOffset"]).reshape(-1,3)
    assert np.ptp(root[:,1]) > .2 and np.isfinite(root).all()
    summary = quality.quality_summary(blob)["sourceQuality"]
    assert "torsoConfidence" not in summary and summary["validFrames"] == report["validFrames"]
    assert quality.quality_summary(b"legacy") == {}
    src,_,_ = setup_video(tmp_path,monkeypatch)
    manual = quality.video_quality(engine.video_motion_glb(src,foot_lock=False))
    assert manual["footLock"] is False and manual["correction"] == "relative-hips"


def test_release_decoder_on_model_or_source_failure(tmp_path,monkeypatch):
    src,cap,pose = setup_video(tmp_path,monkeypatch,invalid=True)
    with pytest.raises(engine.InsufficientPoseError):
        engine.video_motion_glb(src)
    assert cap.closed and pose.closed
    src,cap,_ = setup_video(tmp_path,monkeypatch,broken=True)
    with pytest.raises(RuntimeError,match="model missing"):
        engine.video_motion_glb(src)
    assert cap.closed
