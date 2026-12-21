"""Contract checks for the approval gate. No live models, renderers or workflow submissions."""

from pathlib import Path
from uuid import uuid4

import pytest

from core_daemon import agent_cli, vfx_design
from core_daemon.store import Problem
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.vfx_steps import sheet, steps


def test_codex_on_windows_receives_json_as_stdin(tmp_path: Path):
    text = '第 13 帧 {"json":">100% & <"}' * 1000
    cmd, data, *_ = agent_cli.build_print_command("codex", "codex.cmd", text, tmp_path)
    assert cmd[-1] == "-" and data == text.encode("utf8")
    assert text not in cmd


def test_sample_times_cover_impact_and_endpoints():
    for count in range(6, 180):
        for cue in [None, 1, count // 2, count - 1]:
            frames = sheet.pick_frames(count, cue)
            assert len(set(frames)) == min(16, count)
            assert frames[0] == 0 and frames[-1] == count - 1
            if cue:
                assert cue in frames and min(count - 1, cue + 1) in frames


def _state():
    state = {"graph": {}, "color": "#ffffff", "prompt": "source", "passed": True}
    version = steps._version(state)
    state["preview"] = {"render": "studio-webgl", "version": version, "technical": {
        "points": 30, "axes": dict.fromkeys(sheet.TECHNICAL_AXES, 5)}}
    state["inspection"] = {"version": version, "technical": 30, "blocked": False}
    return state


def test_unapproved_bake_export_and_stale_digest_are_blocked():
    state = _state()
    state["inspection"] = {}
    state.update(baked={"assetId": "obsolete"})
    assert steps.route_confirm(state) == "__end__"
    assert vfx.digest(state)["assetId"] is None
    assert steps.judge_confirm(state)["action"] == "retain"
    for fn in [steps.bake, steps.export]:
        with pytest.raises(Problem):
            fn(state)


def test_native_image_protocol_only_accepts_the_matching_tool_pair():
    from core_daemon.flow_media.codex import _thread
    run=str(uuid4())
    def event(step, ident, tool):
        return {"type":step,"item":{"type":"tool_call","tool":tool,"id":ident}}
    start={"type":"thread.started","thread_id":run}
    done={"type":"turn.completed"}
    native=[event("item.started","two","image_generation"),event("item.completed","two","image_generation")]
    first=event("item.started","one","exec")
    last=event("item.completed","one","exec")
    assert _thread([start,*native,done])==run
    assert _thread([start,first,*native,last,done])==run
    for events in [
        [first,last], [first,*native], [*native,*native], [first,*native,event("item.completed","different","exec")],
        [*native,event("item.completed","two","other")],
        [{"type":"item.completed","item":{"type":"command_execution"}},*native],
        [start,*native],
    ]:
        with pytest.raises(Problem):
            _thread([start,*events,done])


def test_material_metadata_limits_and_srgb():
    from core_daemon.vfx_materials import BOUNDS,validate_medium
    medium={"mode":"crest","start":0,"end":38,**{k:lo for k,(lo,_) in BOUNDS.items()}}
    validate_medium(medium)
    for bad in [{"mode":"run"}, {"height":float("nan")},{"heading":True},
                {"end":0},{"shader":"exec"},{"width":55}]:
        with pytest.raises(ValueError):
            validate_medium(dict(medium,**bad))
    assert vfx_design.tone_color("base","#80ff00")==pytest.approx([.21586,1,0],abs=.00001)
    assert vfx_design.tone_color("base","#101010") == vfx_design.tone_color("base",[.005181516702338386]*3)


def test_codex_output_is_restricted_to_schema_when_requested(tmp_path):
    schema = {"type":"object","required":["frames"],"properties":{"frames":{"type":"integer"}},"additionalProperties":False}
    cmd, _, *_=agent_cli.build_print_command("codex","codex.exe","brief",tmp_path,output_schema=schema)
    assert cmd[cmd.index("--output-schema")+1]=="schema.json"
    assert cmd[cmd.index("--output-last-message")+1]=="result.json"
    assert cmd[-1]=="brief" and (tmp_path/"schema.json").is_file()
    # Strict mode refuses an open object, so its shape goes into the prompt and the answer is still captured.
    cmd, _, *_=agent_cli.build_print_command("codex","codex.exe","brief",tmp_path,output_schema={"type":"object"})
    assert "--output-schema" not in cmd and cmd[cmd.index("--output-last-message")+1]=="result.json"
    assert cmd[-1].startswith("brief") and '{"type":"object"}' in cmd[-1]

def test_review_compares_distinct_poses_at_four_angles():
    for count in (3, 4, 6, 23, 44, 179):
        for peak in (0, count//2, count-1):
            for event in (None, peak, 2, count-1):
                frames = sheet.study_poses(count, event, peak)
                assert frames == sorted(set(frames))
                assert len(frames) == min(4, count)
                assert peak in frames and (event is None or event in frames)
                assert 0 <= min(frames) and max(frames) < count


def test_transient_between_samples_is_never_removed_by_motion_selection():
    from PIL import Image
    regular = sheet.representative_frames(57, 15, 15)
    ghost = next(i for i in range(5, 56) if i not in regular)
    tiles = [Image.new("RGB", (60, 60), "#020202") for _ in range(57)]
    tiles[ghost] = Image.new("RGB", (60, 60), "#ff2054")
    frames = sheet.motion_frames(tiles, 15, 15)
    assert len(set(frames)) == 20 and frames == sorted(frames)
    assert set(regular).issubset(frames)
    assert ghost in frames


def test_sheet_includes_the_true_peak_and_hit():
    for count in (6, 16, 17, 57, 179):
        event = count // 3
        for peak in range(count):
            frames = sheet.representative_frames(count, event, peak)
            assert {0, event, event + 1, peak, count - 1} <= set(frames)
            assert len(set(frames)) == len(frames) == min(count, 16)


def test_hires_preview_uses_30_fps_without_drift():
    for frames in range(6,180):
        times=sheet.frame_durations(frames)
        assert len(times)==frames
        assert set(times)<={33,34}
        assert sum(times)==round(frames*1000/30)


def test_a_different_renderer_invalidates_measurements(monkeypatch):
    from core_daemon.workflow.vfx_steps import render
    fixture=_state()
    assert steps.accepted(fixture)
    monkeypatch.setattr(render, "signature", lambda:"different")
    assert not steps.accepted(fixture)
