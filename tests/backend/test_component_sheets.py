"""Exercise the component reference lifecycle through the public model_3d tool."""

import asyncio
import json
import os
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PIL import Image

from core_daemon import component_sheets
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, file_digest


@pytest.fixture
def call(tmp_path, monkeypatch):
    store = Store(tmp_path / "catalog")
    server = create_compact_mcp(store)

    def post(args):
        response = asyncio.run(server.call_tool("model_3d", args))
        blocks = response[0] if isinstance(response, tuple) else response
        result = json.loads(blocks[0].text)
        assert result["action"] == "component_views"
        return result

    def request(job_id=None, *, error=None, hint_contains=None, wait=True, omit_target_length=False, **params):
        if job_id is None and not omit_target_length and "target_length" not in params:
            params["target_length"] = 2.0
        args = {"action": "component_views", "params": params}
        if job_id is not None:
            args["job_id"] = job_id
        result = post(args)
        if error:
            assert not result["ok"] and result["error"]["code"] == error, result
            return result["error"]
        # With an image channel the sheets are drawn on the worker queue: wait for it unless the test drives it.
        for _ in range(400 if wait else 0):
            if not result["ok"] or result["data"]["stage"] != "generating":
                break
            time.sleep(0.025)
            result = post({"action": "component_views", "params": {}, "job_id": result["data"]["id"]})
        assert result["ok"] and result["nextHint"], result.get("error", result)
        if hint_contains:
            assert hint_contains in result["nextHint"]
        return result["data"]

    yield request
    assert store.list_assets() == []
    assert not list(store.root.rglob("*.glb"))


def _sheet(path, color=(28, 168, 90), *, missing_right=False):
    # 128 px panels. Orthographic extents are 64 px wide, 32 high, 96 deep.
    rgba = np.zeros((256, 256, 4), np.uint8)
    rgba[32:96, 32:96] = (*color, 255)
    rgba[56:72, 56:72] = (242, 12, 20, 255)  # Contrasting occluder in iso.
    rgba[32:96, 144:240] = (*color, 255)
    rgba[176:208, 32:96] = (*color, 255)
    rgba[176:208, 64:72] = (42, 80, 210, 255)  # Off-centre mark in front.
    if not missing_right:
        rgba[176:208, 144:240] = (*color, 255)
    Image.fromarray(rgba).save(path)
    return str(path)


def _use_drawer(monkeypatch, draw):
    """Stand in for the user's configured image channel: `draw(src, out, prompt, seed, **options)` writes the sheet."""
    backend = {"source": "channel_redraw", "model": "test-image-model"}

    def channel(store, src, out, prompt, seed, **options):
        return {**backend, "warning": draw(src, out, prompt, seed, **{k: v for k, v in options.items() if v is not None})}

    monkeypatch.setattr(component_sheets, "resolve_image_backend", lambda store: backend)
    monkeypatch.setattr(component_sheets, "_redraw_via_channel", channel)


def _rows(data):
    return {part["id"]: part for part in data["components"]}


def _spec(key="shell", seed=42, **kw):
    return dict(
        id=key,
        description="独立外壳，去掉旁边的支架",
        details=["侧面通风孔", "上沿双铆钉"],
        seed=seed,
        **kw,
    )


def _review(row):
    return {
        "sheet_sha256": row["sheetSha256"],
        "views": {
            "iso": "侧面有两道台阶",
            "top": "上盖完整",
            "front": "圆形接口位置正确",
            "right": "前端朝左",
        },
        "details": ["侧板有通风孔", "铆钉分两排"],
    }


@pytest.fixture
def generated(monkeypatch):
    calls = []

    def generate(src, out, prompt, seed):
        calls.append((src, out, prompt, seed))
        if seed == 0:
            raise ValueError("GPU unavailable")
        if seed == 1:
            return out.write_bytes(src.read_bytes())
        _sheet(out, (seed % 200 + 40, 50, 110), missing_right=(seed == 2))

    _use_drawer(monkeypatch, generate)
    return calls


def test_planning_and_only_whole_image_conditioning(call, generated, tmp_path):
    source = _sheet(tmp_path / "whole.png")
    plan = call(ref_4view_path=source, target_length=3)
    assert plan["stage"] == "planning" and plan["components"] == []
    assert plan["inputKind"] == "sheet" and plan["targetLength"] == 3
    assert plan["sizeYUp"] == pytest.approx([2, 1, 3], abs=0.001)
    assert set(plan["sourceViews"]) == {"iso", "front", "right", "top"}
    assert file_digest(Path(plan["sourcePath"])) == plan["sourceSha256"]
    assert call(plan["id"]) == plan
    parts = [
        {"id": "left", "mirror_of": "right"},
        _spec(label="A < B", center_y_up=[0, 0.5, 0], size_y_up=[1, 1, 2]),
        _spec(
            "right",
            99,
            pivot_y_up=[0.12, 0.7, -0.2],
            center_y_up=[0.375, 0.75, 0.75],
            size_y_up=[0.75, 0.5, 1],
        ),
    ]
    draft = call(plan["id"], components=parts)
    assert draft["stage"] == "review" and draft["errors"] == []
    assert draft["parentId"] == plan["id"] != draft["id"]
    assert draft["workflow"] == "image_model_v1"
    assert draft["pendingReview"] == ["shell", "right"]
    assert draft["generationPlan"] == {
        "independentSheets": 2,
        "mirrorInstances": 1,
        "reusedSheets": 0,
        "regenerate": ["shell", "right"],
        "minimumModelCalls": 2,
    }
    assert "镜像实例 1 个" in Path(draft["reviewPath"]).read_text(encoding="utf8")
    assert "A &lt; B" in Path(draft["reviewPath"]).read_text(encoding="utf8")
    assert len(generated) == 2
    for src, out, prompt, seed in generated:
        assert str(src) == draft["sourcePath"]
        assert file_digest(src) == file_digest(Path(source))
        assert all(detail in prompt for detail in parts[1]["details"])
        item = _rows(draft)[out.parent.name]
        assert item["generation"]["seed"] == seed
        assert item["generation"]["model"] == draft["imageModel"]
        assert item["generation"]["sourceSha256"] == plan["sourceSha256"]
        assert item["source"] == "channel_redraw"
        assert all(v["source"] == "channel_redraw" for v in item["views"].values())
        assert (
            item["generation"]["sheetSha256"] == item["sheetSha256"] == file_digest(out)
        )
    rows = _rows(draft)
    right, left = rows["right"], rows["left"]
    assert left["centerYUp"] == [-0.375, 0.75, 0.75]
    assert left["sizeYUp"] == right["sizeYUp"]
    assert left["pivotYUp"] == [-0.12, 0.7, -0.2]
    assert left["mirrorOf"] == right["id"] and left["sheetPath"] == right["sheetPath"]


def test_a_sheet_that_came_out_smaller_says_so(call, monkeypatch, tmp_path):
    def draw(src, out, prompt, seed):
        _sheet(out)
        return "came out smaller"

    _use_drawer(monkeypatch, draw)
    job = call(ref_4view_path=_sheet(tmp_path / "whole.png", (90, 90, 90)), components=[_spec()])
    assert "came out smaller" in _rows(job)["shell"]["warnings"]


def test_cannot_use_crops_drawings_or_patches(call, generated, tmp_path):
    source = _sheet(tmp_path / "whole.png")
    job = call(ref_4view_path=source, components=[_spec()])
    for key, value in [
        ("sheet_origin", "agent_drawing"),
        ("regions", {"iso": {"polygon": [[0, 0], [1, 1], [0, 1]]}}),
        ("patch_views", {"right": {"path": source}}),
        ("focus", {"front": [0, 0, 1, 1]}),
    ]:
        call(job["id"], components=[{"id": "shell", key: value}], error="HTTP_422")
        call(
            ref_4view_path=source,
            components=[{**_spec(), key: value}],
            error="HTTP_422",
        )
    assert len(generated) == 1


def test_external_sheet_path_registers_and_audits_without_an_image_channel(call, tmp_path):
    """Agent-drawn component sheets via sheet_path work with no image channel configured, while blocking raw source copies."""
    source = _sheet(tmp_path / "whole.png")
    part_sheet = _sheet(tmp_path / "part_ext.png", color=(40, 140, 210))
    # Passing the raw whole input as sheet_path is rejected.
    bad = call(ref_4view_path=source, components=[{**_spec("raw_copy"), "sheet_path": str(source)}])
    assert bad["stage"] == "incomplete" and bad["errors"][0]["id"] == "raw_copy"

    # Passing a distinct component sheet succeeds synchronously and goes through review.
    ok = call(
        ref_4view_path=source,
        components=[{**_spec("ext_part"), "sheet_path": str(part_sheet)}],
    )
    assert ok["stage"] == "review"
    assert ok["errors"] == []
    assert ok["pendingReview"] == ["ext_part"]
    row = ok["components"][0]
    assert row["source"] == "agent_image"
    assert row["generation"]["model"] == "Agent Image Tool"
    reviewed = call(
        ok["id"],
        components=[
            {
                "id": "ext_part",
                "review": {
                    "accept": True,
                    "sheet_sha256": row["sheetSha256"],
                    "views": {k: f"Verified {k} angle" for k in ("iso", "top", "front", "right")},
                    "details": ["Verified recessed vent openings", "Verified top edge chamfer"],
                },
            }
        ],
    )
    assert reviewed["stage"] == "review" and reviewed["pendingReview"] == []


def test_user_configured_api_key_and_mcp_image_extensions_sign_provenance(tmp_path, monkeypatch):
    """Component sheets generated via user-configured API Key or custom Image MCP are server-signed."""
    import io
    from core_daemon.ai import channels, image_channels

    store = Store(tmp_path / "catalog")

    part_bytes_buf = io.BytesIO()
    part_img_path = _sheet(tmp_path / "part_generated.png", color=(40, 140, 210))
    Image.open(part_img_path).convert("RGB").save(part_bytes_buf, format="PNG")
    fake_png = part_bytes_buf.getvalue()

    # 1. Configure a custom Image MCP extension (requires no API key)
    channels.configure_ai_provider(
        store,
        "mcp_image",
        base_url="http://127.0.0.1:8188/mcp",
        model="draw_component",
        enabled=True,
    )
    backend = component_sheets.resolve_image_backend(store)
    assert backend is not None and backend["source"] == "mcp_redraw"

    called = []

    def fake_conditioned(st, prompt, refs, *, size, task_id=None):
        called.append({"refs": len(refs), "prompt": prompt})
        return {"source": "byok", "imageBytes": fake_png, "model": "mcp:draw_component", "channelName": "生图 MCP"}

    monkeypatch.setattr(image_channels, "generate_conditioned_image", fake_conditioned)
    source = _sheet(tmp_path / "whole.png")
    job = component_sheets.component_views(
        store, ref_4view_path=source, target_length=2.0, components=[_spec("mcp_part")]
    )
    # Poll async worker to completion
    import time as _time
    for _ in range(80):
        if job["stage"] != "generating":
            break
        _time.sleep(0.05)
        job = component_sheets.component_views(store, job_id=job["id"])
    assert job["stage"] == "review" and job["errors"] == []
    assert len(called) == 1
    row = job["components"][0]
    assert row["source"] == "mcp_redraw"
    assert row["generation"].get("signature")
    # Valid HMAC signature passes verify_origin
    component_sheets.verify_origin(row, job["sourceSha256"], store=store)
    # Tampering with signature is rejected with 409
    forged = dict(row, generation={**row["generation"], "signature": "0" * 64})
    with pytest.raises(Exception) as exc_info:
        component_sheets.verify_origin(forged, job["sourceSha256"], store=store)
    assert getattr(exc_info.value, "status", None) == 409


@pytest.mark.parametrize("failure", [TimeoutError("read timed out"), TimeoutError()], ids=["with words", "without words"])
def test_a_sheet_without_an_answer_is_drawn_by_the_next_call_and_names_the_channel_that_drew_it(tmp_path, monkeypatch, failure):
    from core_daemon.ai import channels, image_channels
    from core_daemon.store import Store

    store = Store(tmp_path / "studio_lib")
    closeup, sheet = (Path(_sheet(tmp_path / f"{name}.png", color=color)).read_bytes()
                      for name, color in (("closeup", (210, 140, 40)), ("part", (40, 140, 210))))

    def chosen(tool):
        channels.configure_ai_provider(store, "mcp_image", base_url="http://127.0.0.1:8188/mcp", model=tool, enabled=True)

    asked = []

    def conditioned(st, prompt, refs, *, size, task_id=None):
        asked.append(len(refs))
        if len(asked) == 1:
            raise failure
        chosen("second_tool")  # the person picks another one while the close-up is drawn
        return {"source": "byok", "imageBytes": closeup if len(asked) == 2 else sheet, "model": "m", "channelName": "x"}

    def settled(job):
        until = time.monotonic() + 60
        while job["stage"] == "generating" and time.monotonic() < until:
            time.sleep(0.05)
            job = component_sheets.component_views(store, job_id=job["id"])
        return job

    chosen("first_tool")
    monkeypatch.setattr(image_channels, "generate_conditioned_image", conditioned)
    spec = _spec("part", isolate_first=True)
    job = settled(component_sheets.component_views(store, ref_4view_path=_sheet(tmp_path / "whole.png"), target_length=2.0, components=[spec]))
    assert job["stage"] == "incomplete" and len(asked) == 1
    assert job["errors"][0]["message"] == f"生图渠道出错（{str(failure) or 'TimeoutError'}）"
    job = settled(component_sheets.component_views(store, job_id=job["id"], components=[spec]))
    row = _rows(job)["part"]
    assert len(asked) == 3 and "second_tool" in row["generation"]["model"] and "first_tool" not in row["generation"]["model"]
    component_sheets.verify_origin(row, job["sourceSha256"], store=store)


def test_no_image_channel_fails_with_what_to_configure_and_never_falls_back(call, tmp_path):
    plan = call(ref_4view_path=_sheet(tmp_path / "input.png"))
    assert plan["imageRedrawAvailable"] is False and plan["imageProvider"] is None and plan["imageModel"] is None
    draft = call(ref_4view_path=_sheet(tmp_path / "input.png"), components=[_spec()])
    assert draft["stage"] == "incomplete" and draft["components"] == []
    assert draft["imageRedrawAvailable"] is False and "localRedrawAvailable" not in draft
    message = draft["errors"][0]["message"]
    assert "「AI 渠道」" in message and "sheet_path" in message
    for word in ("Qwen", "ComfyUI", "本机", "本地"):
        assert word not in message
    assert not list(Path(draft["manifestPath"]).parent.glob("parts/*/sheet.png"))


def test_resubmitting_unchanged_units_does_not_regenerate_them(call, generated, tmp_path):
    specs = [_spec("first"), _spec("second", seed=59), {"id": "copy", "mirror_of": "first"}]
    job = call(ref_4view_path=_sheet(tmp_path / "full.png"), components=specs)
    assert len(generated) == 2
    submitted = call(job["id"], components=specs)
    assert len(generated) == 2
    assert submitted["generationPlan"]["regenerate"] == []
    assert submitted["generationPlan"]["minimumModelCalls"] == 0
    assert submitted["generationPlan"]["reusedSheets"] == 2
    specs[1]["seed"] = 61
    updated = call(submitted["id"], components=specs)
    assert len(generated) == 3
    assert updated["generationPlan"]["regenerate"] == ["second"]
    assert _rows(updated)["copy"]["sheetSha256"] == _rows(job)["first"]["sheetSha256"]


def test_actual_generation_cost_ignores_mirrors_and_reused_reviews(call, tmp_path, monkeypatch):
    def record(src, out, prompt, seed):
        _sheet(out, (158, seed, 110))
        sample = '{"stage":"sampling"}\n'
        out.with_name("redraw.log").write_text(
            "unrelated\n{broken\n" + sample + sample + '{"stage":"complete","elapsed":5.33}', encoding="utf8"
        )
        out.with_name("rejected.log").write_text(
            sample + '{"stage":"complete","elapsed":3.31}', encoding="utf8"
        )

    _use_drawer(monkeypatch, record)
    job = call(ref_4view_path=_sheet(tmp_path / "orig.png"),
               components=[_spec(), {"id": "other", "mirror_of": "shell"}])
    assert job["generationUsage"] == {"calls": 3, "seconds": 8.64, "totalCalls": 3, "totalSeconds": 8.64}
    keep = call(job["id"], components=[{"id": "shell", "review": _review(job["components"][0])}])
    assert keep["generationUsage"] == {"calls": 0, "seconds": 0, "totalCalls": 3, "totalSeconds": 8.64}
    newer = call(keep["id"], components=[_spec(seed=98)])
    assert newer["generationUsage"] == {"calls": 3, "seconds": 8.64, "totalCalls": 6, "totalSeconds": 17.28}
    # Reopening an old set after upgrading recovers each local log once.
    for entry in (job, keep, newer):
        path = Path(entry["manifestPath"])
        prior = json.loads(path.read_text(encoding="utf8"))
        del prior["usageVersion"], prior["generationUsage"]
        path.write_text(json.dumps(prior), encoding="utf8")
    resumed = call(newer["id"], components=[])
    assert resumed["generationUsage"] == {"calls": 0, "seconds": 0, "totalCalls": 6, "totalSeconds": 17.28}


def test_check_colour_landmarks_on_a_generated_sheet_without_inference(call, generated, tmp_path):
    job = call(ref_4view_path=_sheet(tmp_path / "full.png"), components=[_spec()])
    spec = {"name": "indicator", "color": "#23fb44", "views": {"front": [0, 0, 1, 1, 2]}}
    checked = call(job["id"], components=[{"id": "shell", "landmarks": [spec]}])
    assert checked["stage"] == "review"
    row = checked["components"][0]
    assert row["sheetSha256"] == job["components"][0]["sheetSha256"]
    assert row["check"]["landmarks"]["status"] == "advisory"
    assert not row["check"]["requiresRegeneration"]
    assert any("局部核对" in w for w in row["warnings"])
    assert checked["generationPlan"]["minimumModelCalls"] == 0
    cleared = call(checked["id"], components=[{"id": "shell", "landmarks": []}])
    assert "landmarks" not in cleared["components"][0]["check"]
    assert not any("局部核对" in w for w in cleared["components"][0]["warnings"])
    call(job["id"], components=[{"id": "shell", "landmarks": "bad"}], error="HTTP_422")
    assert len(generated) == 1


def test_invalid_spec_and_source_rejected(call, tmp_path):
    source = _sheet(tmp_path / "whole.png")
    invalid = _sheet(tmp_path / "missing.png", missing_right=True)
    call(ref_4view_path=invalid, error="HTTP_422")
    call(ref_4view_path=source, ref_image_path=source, error="HTTP_422")
    for component in [
        _spec(size_y_up=[1, 0, 1]),
        _spec(center_y_up=[0, 1]),
        {"id": "missing", "mirror_of": "absent"},
        _spec(mirror_of="other"),
        {"id": "unit", "description": "主壳体"},
        {"id": "unit", "details": ["前盖"]},
        {**_spec(), "details": [""]},
        {**_spec(), "details": ["同一项", "同一项"]},
        {**_spec(), "details": True},
        {**_spec(), "description": "   "},
        _spec(view_notes={"side": "前端朝左"}),
        _spec(view_notes={"front": " "}),
        _spec(view_notes={"iso": 7}),
        _spec(view_notes={"top": "a" * 241}),
        _spec(isolate_first=1),
        _spec(review={}),
    ]:
        call(ref_4view_path=source, components=[component], error="HTTP_422")


def test_regeneration_and_review_are_bound_to_sheet(call, generated, tmp_path):
    first = call(
        ref_4view_path=_sheet(tmp_path / "whole.png"),
        components=[_spec("a"), _spec("b", 99)],
    )
    a, b = first["components"]
    review = _review(a)
    for invalid in [
        None,
        {},
        dict(review, views={"iso": "checked"}),
        dict(review, details=["one"]),
        dict(review, details=["a", " "]),
    ]:
        call(first["id"], components=[{"id": "a", "review": invalid}], error="HTTP_422")
    call(first["id"], components=[{"id": "b", "review": review}], error="HTTP_409")
    approved = call(
        first["id"],
        components=[{"id": "a", "review": review}, {"id": "b", "review": _review(b)}],
    )
    assert approved["pendingReview"] == [] and len(generated) == 2
    moved = call(
        approved["id"],
        components=[
            {
                "id": "a",
                "center_y_up": [0, 1, 0],
                "size_y_up": [1, 2, 1],
                "method": "component_loft",
            }
        ],
    )
    assert _rows(moved)["a"]["review"] == review and len(generated) == 2
    assert _rows(moved)["a"]["check"]["placementStretch"]["front"] > 2
    new = call(moved["id"], components=[{"id": "a", "seed": 83}])
    assert len(generated) == 3 and new["pendingReview"] == ["a"]
    assert _rows(new)["b"]["sheetSha256"] == b["sheetSha256"]
    assert _rows(new)["a"]["details"] == a["details"]
    assert _rows(new)["a"]["sheetSha256"] != a["sheetSha256"]
    call(new["id"], components=[{"id": "a", "review": review}], error="HTTP_409")
    assert call(first["id"]) == first
    changed = call(new["id"], components=[{"id": "b", "details": ["更深的槽口"]}])
    assert changed["pendingReview"] == ["a", "b"] and "更深的槽口" in generated[-1][2]
    assert len(generated) == 4


def test_bad_outputs_and_partial_failure_are_repairable(call, generated, tmp_path):
    source = _sheet(tmp_path / "src.png")
    draft = call(
        ref_4view_path=source,
        components=[
            _spec("valid"),
            _spec("failed", 0),
            _spec("whole", 1),
            _spec("blank", 2),
            _spec("dup"),
        ],
    )
    assert draft["stage"] == "incomplete" and set(_rows(draft)) == {"valid"}
    assert {e["id"] for e in draft["errors"]} == {"failed", "whole", "blank", "dup"}
    repaired = call(
        draft["id"],
        remove=["whole", "blank", "dup"],
        components=[{"id": "failed", "seed": 51}],
    )
    assert repaired["stage"] == "review" and set(_rows(repaired)) == {"valid", "failed"}
    assert len(generated) == 6
    call(repaired["id"], components=[], target_length=7, error="HTTP_422")
    Path(_rows(repaired)["valid"]["sheetPath"]).write_bytes(b"external change")
    damaged = call(repaired["id"], components=[{"id": "valid", "method": "axial"}])
    assert damaged["stage"] == "incomplete" and damaged["errors"][0]["id"] == "valid"
    manifest = Path(draft["manifestPath"])
    old = json.loads(manifest.read_text("utf8"))
    del old["workflow"]
    manifest.write_text(json.dumps(old), "utf8")
    assert call(draft["id"])["id"] == draft["id"]
    call(draft["id"], components=[_spec()], error="HTTP_409")


def test_unrelated_review_defers_failed_units_until_explicit_retry(call, generated, tmp_path):
    draft = call(
        ref_4view_path=_sheet(tmp_path / "src.png"),
        components=[_spec("a"), _spec("b", 0), {"id": "other", "mirror_of": "b"}],
    )
    assert draft["stage"] == "incomplete" and len(generated) == 2
    a = _rows(draft)["a"]
    checked = call(draft["id"], components=[{"id": "a", "review": _review(a)}])
    assert checked["stage"] == "incomplete" and checked["errors"] == draft["errors"]
    assert checked["generationPlan"] == {
        "independentSheets": 2,
        "mirrorInstances": 1,
        "reusedSheets": 1,
        "regenerate": [],
        "deferred": ["b"],
        "minimumModelCalls": 0,
    }
    assert len(generated) == 2 and not checked["pendingReview"]
    same = call(checked["id"], components=[])
    assert same["errors"] == draft["errors"] and len(generated) == 2
    retry = call(same["id"], components=[{"id": "b"}])
    assert retry["generationPlan"]["regenerate"] == ["b"] and len(generated) == 3
    fixed = call(retry["id"], components=[{"id": "b", "seed": 91}])
    assert fixed["stage"] == "review" and fixed["pendingReview"] == ["b"]
    assert _rows(fixed)["other"]["sheetSha256"] == _rows(fixed)["b"]["sheetSha256"]
    assert len(generated) == 4


def test_exit_detection_handles_live_other_process_and_reaped_child():
    assert not component_sheets._owner_exited(os.getpid())
    assert not component_sheets._owner_exited(None)
    assert not component_sheets._owner_exited(-1)
    with subprocess.Popen(
        [sys.executable, "-S", "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as child:
        try:
            assert not component_sheets._owner_exited(child.pid)
        finally:
            child.communicate(timeout=20)
        assert child.returncode == 0 and component_sheets._owner_exited(child.pid)


def test_interrupted_generation_keeps_completed_rows_and_can_resume(
    call, generated, tmp_path, monkeypatch
):
    job = call(
        ref_4view_path=_sheet(tmp_path / "src.png"),
        components=[_spec("a"), _spec("b", 86)],
    )
    path = Path(job["manifestPath"])
    state = json.loads(path.read_text("utf8"))
    state.update(stage="generating", activeComponent="b", components=state["components"][:1])
    path.write_text(json.dumps(state), encoding="utf8")
    # A legacy worker may still be active. There is no safe age cutoff.
    assert call(job["id"], wait=False)["stage"] == "generating"
    call(job["id"], components=[], error="HTTP_422")
    state["ownerPid"] = 4321
    path.write_text(json.dumps(state), encoding="utf8")
    monkeypatch.setattr(component_sheets, "_owner_exited", lambda pid: pid == 4321)
    recovered = call(job["id"])
    assert recovered["stage"] == "incomplete" and "activeComponent" not in recovered
    assert recovered["pendingReview"] == ["a"]
    assert [e["id"] for e in recovered["errors"]] == ["b"]
    assert call(job["id"]) == recovered
    assert json.loads(path.read_text("utf8"))["stage"] == "incomplete"
    saved = call(job["id"], components=[{"id": "a", "review": _review(_rows(job)["a"])}])
    assert saved["stage"] == "incomplete" and len(generated) == 2
    done = call(saved["id"], components=[{"id": "b"}])
    assert done["stage"] == "review" and done["pendingReview"] == ["b"]
    assert len(generated) == 3


def test_poll_rereads_terminal_snapshot_if_owner_exited_during_poll(
    call, generated, tmp_path, monkeypatch
):
    job = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec()])
    path = Path(job["manifestPath"])
    finished = path.read_text("utf8")
    active = dict(json.loads(finished), stage="generating", ownerPid=123)
    path.write_text(json.dumps(active), encoding="utf8")

    def exited(pid):
        assert pid == 123
        path.write_text(finished, encoding="utf8")
        return True

    monkeypatch.setattr(component_sheets, "_owner_exited", exited)
    assert call(job["id"]) == job
    assert path.read_text("utf8") == finished


def test_review_write_error_leaves_recoverable_async_job(call, generated, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise PermissionError("review.html busy")

    with ThreadPoolExecutor(max_workers=1) as queue, monkeypatch.context() as patch:
        patch.setattr(component_sheets, "_QUEUE", queue)
        patch.setattr(component_sheets, "_review", fail)
        job = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec()], wait=False)
        assert job["stage"] == "generating"
        queue.shutdown(wait=True)
    failed = call(job["id"])
    assert failed["stage"] == "incomplete" and failed["pendingReview"] == ["shell"]
    assert "review.html busy" in failed["errors"][0]["message"]
    fixed = call(job["id"], components=[])
    assert fixed["stage"] == "review" and Path(fixed["reviewPath"]).is_file()
    assert fixed["components"][0]["sheetSha256"] == failed["components"][0]["sheetSha256"]
    assert len(generated) == 1


@pytest.mark.parametrize("mode", ["closed", "cancelled", "broken"])
def test_queue_failure_never_leaves_a_generating_job(call, generated, tmp_path, monkeypatch, mode):
    future = Future()

    def submit(*_args):
        if mode == "closed":
            raise RuntimeError("closed")
        return future

    monkeypatch.setattr(component_sheets._QUEUE, "submit", submit)
    job = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec()], wait=False)
    if mode == "cancelled":
        future.cancel()
    elif mode == "broken":
        future.set_exception(RuntimeError("executor unavailable"))
    failed = call(job["id"])
    assert not generated and failed["stage"] == "incomplete"
    assert failed["errors"][0]["id"] == "shell"
    assert "队列" in failed["errors"][0]["message"]


def test_single_concept_redraw_is_async_and_pollable(call, tmp_path, monkeypatch):
    source = tmp_path / "concept.png"
    Image.new("RGB", (120, 80), (30, 60, 90)).save(source)
    started, release = Event(), Event()

    def mock_redraw(src, out, prompt, seed):
        started.set()
        assert release.wait(10)
        assert "提取外壳" in prompt and seed == 73
        with Image.open(src) as im:
            assert im.size == (120, 80)
        _sheet(out)

    _use_drawer(monkeypatch, mock_redraw)
    plan = call(ref_image_path=str(source))
    assert plan["inputKind"] == "concept" and set(plan["sourceViews"]) == {"iso"}
    with ThreadPoolExecutor(max_workers=1) as queue:
        monkeypatch.setattr(component_sheets, "_QUEUE", queue)
        try:
            job = call(
                plan["id"],
                components=[
                    {
                        "id": "shell",
                        "description": "提取外壳",
                        "details": ["开口"],
                        "seed": 73,
                    }
                ],
                wait=False,
            )
            assert job["stage"] == "generating" and started.wait(5)
            assert json.loads(Path(job["manifestPath"]).read_text("utf8"))["ownerPid"] == os.getpid()
            assert call(job["id"], wait=False)["activeComponent"] == "shell"
            call(job["id"], components=[], error="HTTP_422")
        finally:
            release.set()
    done = call(job["id"])
    assert done["stage"] == "review" and "activeComponent" not in done, done["errors"]
    assert _rows(done)["shell"]["source"] == "channel_redraw"


def test_correction_guidance_only_accepts_bound_model_output(
    call, generated, monkeypatch, tmp_path
):
    source = _sheet(tmp_path / "source.png")
    call(
        ref_4view_path=source, components=[_spec(correction="adjust")], error="HTTP_422"
    )
    first = call(
        ref_4view_path=source,
        components=[_spec(), {"id": "other", "mirror_of": "shell"}],
    )
    draft = first["components"][0]
    approved = call(first["id"], components=[{"id": "shell", "review": _review(draft)}])
    for patch in [
        {"id": "other", "correction": "fix"},
        {"id": "shell", "correction": source, "review": _review(draft)},
        {"id": "shell", "draft": source},
        {"id": "shell", "correction": " "},
    ]:
        call(approved["id"], components=[patch], error="HTTP_422")
    calls = []

    def redraw(src, out, prompt, seed, *, draft):
        calls.append((src, draft))
        assert file_digest(src) == first["sourceSha256"]
        assert draft == Path(approved["components"][0]["sheetPath"])
        assert "保留孔位，调整顶视图" in prompt and seed == 83
        _sheet(out, (90, 80, 70))

    _use_drawer(monkeypatch, redraw)
    change = {"id": "shell", "correction": "保留孔位，调整顶视图", "seed": 83}
    new = call(approved["id"], components=[change])
    assert new["pendingReview"] == ["shell"] and len(calls) == 1
    fresh = new["components"][0]
    assert (
        fresh["generation"]["draftSha256"]
        == draft["sheetSha256"]
        != fresh["sheetSha256"]
    )
    assert fresh["generation"]["correction"] == change["correction"]
    assert new["components"][1]["sheetSha256"] == fresh["sheetSha256"]
    locked = call(new["id"], components=[{"id": "shell", "review": _review(fresh)}])
    assert locked["pendingReview"] == [] and len(calls) == 1
    Path(locked["components"][0]["sheetPath"]).write_bytes(b"external change")
    failed = call(locked["id"], components=[change])
    assert failed["stage"] == "incomplete" and len(calls) == 1


def test_manifest_write_recovers_from_brief_windows_sharing_violation(
    tmp_path, monkeypatch
):
    replace = component_sheets.os.replace
    calls = []

    def once(src, dest):
        calls.append(dest)
        if len(calls) == 1:
            raise PermissionError("sharing violation")
        return replace(src, dest)

    monkeypatch.setattr(component_sheets.os, "replace", once)
    component_sheets._save(tmp_path, {"id": "test"})
    assert len(calls) == 2 and json.loads(
        (tmp_path / "manifest.json").read_text("utf8")
    ) == {"id": "test"}


def test_component_set_publication_retries_only_the_move(tmp_path, monkeypatch, call):
    rename = Path.rename
    attempts = []

    def transient_lock(src, dest):
        if src.name == "set" and dest.parent.name == "component_views":
            attempts.append((src, dest))
            if len(attempts) == 1:
                assert (src / "manifest.json").is_file() and not dest.exists()
                raise PermissionError("sharing violation")
        return rename(src, dest)

    monkeypatch.setattr(Path, "rename", transient_lock)
    result = call(ref_4view_path=_sheet(tmp_path / "source.png"))
    assert result["stage"] == "planning"
    assert len(attempts) >= 2 and len(set(attempts)) == 1
    assert Path(result["manifestPath"]).is_file()


def test_component_set_publication_preserves_existing_data_and_reports_denial(tmp_path, monkeypatch):
    staged, dest = tmp_path / "staged", tmp_path / "published"
    staged.mkdir()
    (staged / "manifest.json").write_text("{}", encoding="utf8")
    failures = []

    def denied(src, dst):
        failures.append(dst)
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "rename", denied)
    monkeypatch.setattr(component_sheets.time, "sleep", lambda delay: None)
    with pytest.raises(PermissionError, match="access denied"):
        component_sheets._publish_path(staged, dest)
    assert len(failures) == 6 and staged.is_dir() and not dest.exists()
    dest.mkdir()
    (dest / "manifest.json").write_text("original", encoding="utf8")
    with pytest.raises(FileExistsError):
        component_sheets._publish_path(staged, dest)
    assert (dest / "manifest.json").read_text("utf8") == "original"
    assert (staged / "manifest.json").is_file()


def test_angle_redraw_locks_unselected_model_views(
    call, generated, monkeypatch, tmp_path
):
    selected_views = component_sheets.selected_views

    initial = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec()])
    part = initial["components"][0]
    for bad in [[], ["up"], ["top", "top"], "top", ["iso", "top", "front", "right"]]:
        call(
            initial["id"],
            components=[
                {"id": "shell", "correction": "recapture", "redraw_views": bad}
            ],
            error="HTTP_422",
        )
    call(
        initial["id"],
        components=[{"id": "shell", "redraw_views": ["iso"]}],
        error="HTTP_422",
    )

    def mock(src, out, prompt, seed, *, draft, redraw_views):
        assert str(draft) == part["sheetPath"]
        assert file_digest(src) == initial["sourceSha256"]
        mask = selected_views(256, 256, redraw_views)
        assert mask.sum() == 128**2 and mask[200, 200]
        with Image.open(draft) as im:
            arr = np.array(im)
        arr[mask, 1] = 120
        if seed == 55:
            arr[10, 10, 1] = 20
        Image.fromarray(arr).save(out)

    _use_drawer(monkeypatch, mock)
    correction = {"id": "shell", "correction": "右侧重生", "redraw_views": ["right"]}
    valid = call(initial["id"], components=[correction])
    changed = valid["components"][0]
    assert changed["sheetSha256"] != part["sheetSha256"]
    for key in ["iso", "top", "front"]:
        assert changed["views"][key] == part["views"][key]
    assert changed["views"]["right"]["sheetSha256"] == changed["sheetSha256"]
    assert changed["generation"]["redrawViews"] == ["right"]
    assert (
        call(valid["id"], components=[{"id": "shell", "review": _review(changed)}])[
            "pendingReview"
        ]
        == []
    )
    bad = call(initial["id"], components=[{**correction, "seed": 55}])
    assert bad["stage"] == "incomplete" and "iso" in bad["errors"][0]["message"]
    for removed in ("reset_views", "redraw_strength", "focus_view"):
        call(initial["id"], components=[{**correction, removed: True}], error="HTTP_422")
    again = call(initial["id"], components=[{**correction, "seed": 77}])
    assert again["components"][0]["views"]["iso"] == part["views"]["iso"]
    next_job = call(again["id"], components=[{"id": "shell", "label": "case"}])
    assert next_job["generationPlan"]["minimumModelCalls"] == 0


def test_localized_draft_repair_checks_exact_pixel_boundary(call, generated, monkeypatch, tmp_path):
    selected_views = component_sheets.selected_views

    job = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec()])
    box = {"top": [[0, 0, .25, .5], [.5, .5, .75, .75]]}
    spec = {"id": "shell", "correction": "补齐细节", "redraw_views": ["top"], "redraw_boxes": box}
    bad = [None, {}, {"iso": box["top"]}, {"top": []}, {"top": [[0, True, .5, 1]]},
           {"top": [[0, 0, 1, 2]]}, {"top": [[0, 1, .5, .5]]}]
    for value in bad:
        call(job["id"], components=[{**spec, "redraw_boxes": value}], error="HTTP_422")
    call(job["id"], components=[{"id": "shell", "redraw_boxes": box}], error="HTTP_422")

    def edit(src, out, prompt, seed, *, draft, redraw_views, redraw_boxes):
        assert str(draft) == job["components"][0]["sheetPath"]
        assert str(src) != str(draft)
        mask = selected_views(256, 256, redraw_views, redraw_boxes)
        assert mask.sum() == 32 * 64 + 32**2
        assert mask[0, 128] and mask[95, 223] and not mask[96, 224]
        with Image.open(draft) as im:
            arr = np.array(im)
        arr[mask, 2] = 100
        if seed == 7:
            arr[96, 224, 1] ^= 1
        Image.fromarray(arr).save(out)

    _use_drawer(monkeypatch, edit)
    result = call(job["id"], components=[spec])
    assert result["stage"] == "review", result["errors"]
    row = result["components"][0]
    assert row["generation"]["redrawBoxes"] == box
    assert row["check"]["repairEdges"]
    keep = call(result["id"], components=[{"id": "shell", "label": "Light"}])
    assert keep["generationUsage"]["calls"] == 0 and not keep["errors"]
    after = call(result["id"], components=[{"id": "shell", "review": _review(row)}])
    assert not after["pendingReview"] and after["generationPlan"]["minimumModelCalls"] == 0
    failed = call(job["id"], components=[{**spec, "seed": 7}])
    assert failed["stage"] == "incomplete" and "框外" in failed["errors"][0]["message"]


def test_leaked_assembly_views_trigger_one_retry_and_block_review(
    call, monkeypatch, tmp_path
):
    calls = []

    def mixing(src, out, prompt, seed):
        calls.append(seed)
        _sheet(out, (28, 156, 85) if seed in [10, 11, 12] else (170, 0, 190))

    _use_drawer(monkeypatch, mixing)
    original = _sheet(tmp_path / "whole.png")
    bad = call(ref_4view_path=original, components=[_spec(seed=10)])
    assert bad["stage"] == "incomplete" and calls == [10, 11]
    item = bad["components"][0]
    assert (
        item["check"]["verdict"] == "regenerate"
        and item["generation"]["rejectedSeed"] == 10
    )
    call(
        bad["id"],
        components=[{"id": "shell", "review": _review(item)}],
        error="HTTP_422",
    )
    fixed = call(bad["id"], components=[{"id": "shell", "seed": 12}])
    assert calls == [10, 11, 12, 13] and fixed["stage"] == "review"
    row = fixed["components"][0]
    assert row["generation"]["seed"] == 13
    assert not row["check"]["requiresRegeneration"]
    assert row["check"]["verdict"] == "review_required"
    assert row["check"]["isolation"]["similarViewPairs"]


def test_rejected_sheet_requires_new_model_output(call, generated, tmp_path):
    job = call(ref_4view_path=_sheet(tmp_path / "input.png"), components=[_spec()])
    notes = _review(job["components"][0])
    call(
        job["id"],
        components=[{"id": "shell", "review": {**notes, "accept": "true"}}],
        error="HTTP_422",
    )
    failed = call(
        job["id"], components=[{"id": "shell", "review": {**notes, "accept": False}}]
    )
    assert failed["pendingReview"] == failed["rejected"] == ["shell"]
    assert "已退回" in Path(failed["reviewPath"]).read_text("utf8")
    call(failed["id"], components=[{"id": "shell", "review": notes}], error="HTTP_422")
    unchanged = call(failed["id"], components=[{"id": "shell", "seed": 42}])
    assert (
        unchanged["stage"] == "incomplete"
        and "已退回" in unchanged["errors"][0]["message"]
    )
    fresh = call(unchanged["id"], components=[{"id": "shell", "seed": 49}])
    assert fresh["pendingReview"] == ["shell"] and not fresh["rejected"]
    assert len(generated) == 3 and "review" not in fresh["components"][0]


def test_all_rejected_hashes_survive_revision_of_legacy_record(call, generated, tmp_path):
    first = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec()])
    one = _rows(first)["shell"]
    fail1 = call(first["id"], components=[{"id": "shell", "review": dict(_review(one), accept=False)}])
    path = Path(fail1["manifestPath"])
    legacy = json.loads(path.read_text("utf8"))
    legacy["rejectedSheets"] = {"shell": one["sheetSha256"]}
    path.write_text(json.dumps(legacy), encoding="utf8")
    second = call(fail1["id"], components=[{"id": "shell", "seed": 43}])
    two = _rows(second)["shell"]
    fail2 = call(second["id"], components=[{"id": "shell", "review": dict(_review(two), accept=False)}])
    assert fail2["rejectedSheets"]["shell"] == two["sheetSha256"]
    for seed in [42, 43]:
        replay = call(fail2["id"], components=[{"id": "shell", "seed": seed}])
        assert replay["stage"] == "incomplete" and not replay["components"]
        assert "已退回" in replay["errors"][0]["message"]
    fresh = call(replay["id"], components=[{"id": "shell", "seed": 44}])
    assert fresh["stage"] == "review" and len(generated) == 5


def test_radial_count_contract_is_checked_on_revisions(
    call, generated, tmp_path, monkeypatch
):
    from core_daemon import component_repeat

    path = _sheet(tmp_path / "input.png")
    for invalid in [
        42,
        {"iso": 4},
        {"top": True},
        {"front": 25},
        {"right": 2},
        {"top": 4.5},
    ]:
        call(
            ref_4view_path=path,
            components=[_spec(radial_counts=invalid)],
            error="HTTP_422",
        )
    spec = _spec(radial_counts={"front": 12})
    measured = {"count": 10, "confidence": 0.92}
    monkeypatch.setattr(component_repeat, "radial_repeat", lambda rgb, mask: measured)
    result = call(ref_4view_path=path, components=[spec])
    assert result["stage"] == "incomplete" and [c[3] for c in generated] == [42, 43]
    assert "12" in generated[0][2] and "检测到 10" in generated[1][2]
    assert "正视图" in result["errors"][0]["message"]
    item = result["components"][0]
    assert item["generation"]["rejectedViews"] == ["front"]
    assert item["check"]["radialCounts"]["front"]["status"] == "mismatch"
    call(
        result["id"],
        components=[{"id": "shell", "review": _review(item)}],
        error="HTTP_422",
    )
    measured["count"] = 12
    fixed = call(result["id"], components=[{"id": "shell", "seed": 45}])
    row = fixed["components"][0]
    assert row["check"]["radialCounts"]["front"]["status"] == "match"
    assert fixed["stage"] == "review" and fixed["pendingReview"] == ["shell"]
    call(
        fixed["id"],
        components=[{"id": "shell", "review": _review(row), "radial_counts": {}}],
        error="HTTP_422",
    )
    monkeypatch.setattr(component_repeat, "radial_repeat", lambda rgb, mask: None)
    changed = call(
        fixed["id"], components=[{"id": "shell", "radial_counts": {"top": 9}}]
    )
    assert len(generated) == 4
    unknown = changed["components"][0]
    assert unknown["check"]["radialCounts"] == {
        "top": {"expected": 9, "status": "uncertain"}
    }
    assert any("无法可靠计数" in note for note in unknown["warnings"])


def _turned_sheet(path, color):
    _sheet(path, color)
    with Image.open(path) as im:
        arr = np.array(im)
    arr[:128, 128:] = np.rot90(arr[:128, 128:]).copy()
    Image.fromarray(arr).save(path)


def test_sheet_check_identifies_turned_projection(tmp_path):
    path = tmp_path / "turned.png"
    _turned_sheet(path, (175, 35, 80))
    check = component_sheets._sheet_check(path)
    assert check["requiresRegeneration"] and check["verdict"] == "regenerate"
    projection = check["projection"]
    assert projection["status"] == "mismatch"
    assert projection["redrawViews"] == ["top"]
    assert projection["issues"][0]["code"] == "quarter_turn"
    assert "前端朝左" in projection["correction"]
    assert projection["views"]["top"]["expectedAspect"] == 1.5


def test_front_down_workflow_uses_the_same_frame_for_geometry_and_projection(tmp_path):
    path = tmp_path / "down.png"
    _turned_sheet(path, (175, 35, 80))
    check = component_sheets._sheet_check(path, size_y_up=[2, 1, 3], top_front="down")
    assert not check["requiresRegeneration"]
    assert check["projection"]["views"]["top"]["expectedAspect"] == 0.6667
    assert check["crossViewAspectErrorPct"] == check["projection"]["crossViewErrorPct"] == 0
    assert "front pointing down" in component_sheets.sheet_prompt("", top_front="down")
    assert "top-down orthographic view (front pointing left)" in component_sheets.sheet_prompt("")


def test_projection_retry_blocks_approval_and_can_recover(call, tmp_path, monkeypatch):
    attempts = []

    def redraw(src, out, prompt, seed):
        attempts.append((prompt, seed))
        draw = _turned_sheet if seed < 45 else _sheet
        draw(out, (160, seed, 80))

    _use_drawer(monkeypatch, redraw)
    bad = call(ref_4view_path=_sheet(tmp_path / "input.png"), components=[_spec()])
    item = bad["components"][0]
    assert bad["stage"] == "incomplete"
    assert [seed for _, seed in attempts] == [42, 43]
    assert item["generation"]["rejectedViews"] == ["top"]
    assert item["generation"]["rejectedSeed"] == 42
    correction = item["check"]["projection"]["correction"]
    assert correction in attempts[1][0] and correction in bad["errors"][0]["message"]
    call(
        bad["id"],
        components=[{"id": "shell", "review": _review(item)}],
        error="HTTP_422",
    )
    repaired = call(bad["id"], components=[{"id": "shell", "seed": 44}])
    assert [seed for _, seed in attempts] == [42, 43, 44, 45]
    assert repaired["stage"] == "review" and repaired["pendingReview"] == ["shell"]
    row = repaired["components"][0]
    assert row["check"]["projection"]["status"] == "consistent"
    assert row["generation"]["rejectedSeed"] == 44


def test_projection_retry_does_not_resample_a_locked_view(call, tmp_path, monkeypatch):
    attempts = []

    def redraw(src, out, prompt, seed, *, draft=None, redraw_views=None):
        attempts.append(redraw_views)
        if draft is None:
            _turned_sheet(out, (160, seed, 80))
            return
        with Image.open(draft) as im:
            rgba = np.array(im)
        rgba[176:208, 144:240, 0] = 125
        Image.fromarray(rgba).save(out)

    _use_drawer(monkeypatch, redraw)
    initial = call(ref_4view_path=_sheet(tmp_path / "input.png"), components=[_spec()])
    change = {
        "id": "shell",
        "correction": "只重绘右侧",
        "redraw_views": ["right"],
        "view_notes": {"right": "尾端为深色"},
    }
    failed = call(initial["id"], components=[change])
    assert failed["stage"] == "incomplete" and attempts == [None, None, ["right"]]
    record = failed["components"][0]["generation"]
    assert record["viewNotes"] == change["view_notes"]
    assert record["retrySkipped"] == "locked_view"
    assert record["rejectedViews"] == ["top"]


def test_automatic_correction_preserves_clean_angles_and_first_portrait(call, tmp_path, monkeypatch):
    attempts = []

    def redraw(src, out, prompt, seed, *, isolate=None, draft=None, redraw_views=None):
        attempts.append(seed)
        if not draft:
            assert isolate is not None
            Image.new("RGB", (64, 64), "purple").save(out.with_name("isolation.png"))
            _turned_sheet(out, (160, 40, 80))
            return
        assert draft.name == "rejected.png" and redraw_views == ["top"]
        assert isolate is None
        with Image.open(draft) as image:
            arr = np.array(image)
        arr[:128, 128:] = np.rot90(arr[:128, 128:], -1).copy()
        Image.fromarray(arr).save(out)

    _use_drawer(monkeypatch, redraw)
    result = call(ref_4view_path=_sheet(tmp_path / "src.png"), components=[_spec(isolate_first=True)])
    row = result["components"][0]
    assert attempts == [42, 43] and result["stage"] == "review"
    assert row["generation"]["autoCorrection"]
    assert row["generation"]["draftSha256"] == file_digest(Path(row["sheetPath"]).with_name("rejected.png"))
    assert row["views"]["front"]["seed"] == 42 and row["views"]["top"]["seed"] == 43
    assert row["check"]["projection"]["status"] == "consistent"
    assert row["generation"]["isolationSha256"] == file_digest(Path(row["isolationPath"]))


def test_advisory_projection_updates_after_placement_without_retry(
    call, generated, tmp_path
):
    initial = call(
        ref_4view_path=_sheet(tmp_path / "input.png"),
        components=[_spec(size_y_up=[1, 1, 1])],
    )
    row = initial["components"][0]
    check = row["check"]
    assert check["projection"]["status"] == "advisory"
    assert check["verdict"] == "review_required" and not check["requiresRegeneration"]
    note = check["projection"]["issues"][0]["message"]
    assert any(note in warning for warning in row["warnings"])
    assert note in Path(initial["reviewPath"]).read_text("utf8")
    approved = call(initial["id"], components=[{"id": "shell", "review": _review(row)}])
    assert approved["pendingReview"] == []
    adjusted = call(
        approved["id"], components=[{"id": "shell", "size_y_up": [2, 1, 3]}]
    )
    new = adjusted["components"][0]
    assert new["check"]["projection"]["status"] == "consistent"
    assert not any(note in text for text in new["warnings"])
    assert len(generated) == 1 and new["sheetSha256"] == row["sheetSha256"]


def test_isolated_closeup_and_view_notes_are_bound_to_the_revision(
    call, tmp_path, monkeypatch
):
    attempts = []
    notes = {
        "iso": "展示台阶高度",
        "top": "沿中线排列",
        "front": "孔口正对镜头",
        "right": "尾部铆钉在右边",
    }
    spec = _spec(view_notes=notes, isolate_first=True)

    def redraw(src, out, prompt, seed, *, isolate):
        attempts.append((src, prompt, seed, isolate))
        Image.new("RGB", (64, 64), (90, 20, 30)).save(out.with_name("isolation.png"))
        _sheet(out, (160, seed, 80))

    _use_drawer(monkeypatch, redraw)
    initial = call(ref_4view_path=_sheet(tmp_path / "input.png"), components=[spec])
    assert initial["stage"] == "review", initial["errors"]
    [(src, prompt, seed, isolate)] = attempts
    assert initial["generationPlan"]["minimumModelCalls"] == 2
    assert str(src) == initial["sourcePath"] and seed == spec["seed"]
    assert all(text in isolate for text in [spec["description"], *spec["details"]])
    for label, key in (
        ("左上斜视", "iso"),
        ("右上俯视", "top"),
        ("左下正视", "front"),
        ("右下右视", "right"),
    ):
        assert f"{label}：{notes[key]}" in prompt
    row = initial["components"][0]
    portrait = Path(row["isolationPath"])
    assert portrait == Path(row["sheetPath"]).with_name("isolation.png")
    assert row["generation"]["isolationSha256"] == file_digest(portrait)
    assert row["generation"]["viewNotes"] == notes
    call(
        initial["id"],
        components=[{"id": "shell", "isolate_first": True, "correction": "修正"}],
        error="HTTP_422",
    )
    revised = call(initial["id"], components=[{"id": "shell", "review": _review(row)}])
    inherited = revised["components"][0]
    assert revised["generationPlan"]["reusedSheets"] == 1
    assert revised["generationPlan"]["minimumModelCalls"] == 0
    new_path = Path(inherited["isolationPath"])
    assert (
        new_path != portrait and new_path.parent == Path(inherited["sheetPath"]).parent
    )
    assert inherited["generation"] == row["generation"]
    assert file_digest(new_path) == file_digest(portrait)
    new_path.write_bytes(b"changed after approval")
    damaged = call(revised["id"], components=[{"id": "shell", "method": "axial"}])
    assert damaged["stage"] == "incomplete"
    assert "特写" in damaged["errors"][0]["message"]
    assert file_digest(portrait) == row["generation"]["isolationSha256"]
    assert len(attempts) == 1


@pytest.mark.parametrize("portrait", ["missing", "source", "sheet"])
def test_isolation_requires_a_distinct_model_output(
    call, monkeypatch, tmp_path, portrait
):
    def redraw(src, out, prompt, seed, *, isolate):
        _sheet(out, (160, seed, 80))
        if portrait != "missing":
            duplicate = src if portrait == "source" else out
            out.with_name("isolation.png").write_bytes(duplicate.read_bytes())

    _use_drawer(monkeypatch, redraw)
    result = call(
        ref_image_path=_sheet(tmp_path / "input.png"),
        components=[_spec(isolate_first=True)],
    )
    assert result["stage"] == "incomplete" and not result["components"]
    assert "特写" in result["errors"][0]["message"]


def test_isolation_retry_cannot_reuse_rejected_portrait(call, tmp_path, monkeypatch):
    seeds = []

    def redraw(src, out, prompt, seed, *, isolate):
        seeds.append(seed)
        if seed == 42:
            Image.new("RGB", (64, 64), (90, 20, 30)).save(
                out.with_name("isolation.png")
            )
            # Leakage across the full sheet requires an entirely new portrait.
            _sheet(out, (28, 156, 85))
        else:
            _sheet(out, (160, seed, 80))

    _use_drawer(monkeypatch, redraw)
    result = call(
        ref_4view_path=_sheet(tmp_path / "input.png"),
        components=[_spec(isolate_first=True)],
    )
    assert seeds == [42, 43]
    assert not result["components"] and "特写" in result["errors"][0]["message"]


def test_inventory_preserves_missing_units_and_independent_parts(
    call, generated, tmp_path
):
    inventory = {"shell": "中间的外壳", "bracket": "右侧单独连接的支架"}
    source = tmp_path / "original.png"
    Image.new("RGB", (96, 64), (30, 160, 20)).save(source)
    plan = call(ref_image_path=str(source), inventory=inventory)
    assert plan["stage"] == "planning" and plan["inventory"] == inventory
    assert plan["missingComponents"] == ["bracket", "shell"]
    partial = call(plan["id"], components=[_spec()], hint_contains="missingComponents")
    assert partial["missingComponents"] == ["bracket"]
    complete = call(partial["id"], components=[_spec("bracket", seed=79)])
    assert not complete["missingComponents"] and not complete["planChanges"]

    removed = call(
        complete["id"],
        remove=["bracket"],
        inventory={"shell": inventory["shell"]},
        hint_contains="missingComponents",
    )
    assert removed["missingComponents"] == ["bracket"]
    assert removed["inventory"] == inventory
    mirrored = call(
        removed["id"],
        components=[{"id": "bracket", "mirror_of": "shell"}],
        hint_contains="planChanges",
    )
    assert not mirrored["missingComponents"]
    assert mirrored["planChanges"] == [{"id": "bracket", "field": "mirror_of"}]
    assert len(generated) == 2
    restored = call(mirrored["id"], components=[_spec("bracket", seed=83)])
    assert not restored["planChanges"] and not restored["missingComponents"]
    assert restored["replans"] == [] and len(generated) == 3

    reason = "原图显示支架是外壳一体折边，已纳入外壳的结构"
    revised = call(
        removed["id"], inventory={"shell": "带折边的外壳"}, replan_reason=reason
    )
    assert not revised["missingComponents"] and not revised["planChanges"]
    assert revised["replans"] == [
        {"parentId": removed["id"], "reason": reason, "removed": ["bracket"]}
    ]
    assert revised["inventory"] == {"shell": "带折边的外壳"}
    assert call(removed["id"]) == removed
    approved = call(
        revised["id"],
        components=[{"id": "shell", "review": _review(revised["components"][0])}],
    )
    assert approved["replans"] == revised["replans"] and len(generated) == 3


def test_missing_detail_and_radial_count_survive_partial_revisions(
    call, generated, tmp_path, monkeypatch
):
    from core_daemon import component_repeat

    monkeypatch.setattr(component_repeat, "radial_repeat", lambda *_: None)
    spec = _spec(radial_counts={"top": 6})
    original = call(ref_image_path=_sheet(tmp_path / "input.png"), components=[spec])
    changed = call(
        original["id"],
        components=[{"id": "shell", "details": ["侧面通风孔"], "radial_counts": {}}],
        hint_contains="planChanges",
    )
    assert not changed["missingComponents"]
    by_field = {issue["field"]: issue for issue in changed["planChanges"]}
    assert by_field["details"]["missing"] == ["上沿双铆钉"]
    assert by_field["radial_counts"]["expected"] == {"top": 6}
    partial = call(
        changed["id"],
        components=[{"id": "shell", "details": spec["details"]}],
        hint_contains="replan_reason",
    )
    assert partial["planChanges"] == [by_field["radial_counts"]]
    restored = call(
        partial["id"],
        components=[{"id": "shell", "radial_counts": spec["radial_counts"]}],
    )
    assert restored["planChanges"] == restored["replans"] == []
    reason = "原图铆钉和环形孔属于相邻组件"
    revised = call(changed["id"], replan_reason=reason)
    assert revised["planChanges"] == [] and revised["replans"][0]["reason"] == reason
    review = _review(revised["components"][0])
    review["details"] = ["侧面通风孔完整"]
    approved = call(revised["id"], components=[{"id": "shell", "review": review}])
    assert approved["pendingReview"] == approved["planChanges"] == []
    assert approved["replans"] == revised["replans"]
    assert len(generated) == 4 and call(changed["id"]) == changed


def test_inventory_validation_precedes_generation(call, generated, tmp_path):
    source = _sheet(tmp_path / "input.png")
    for invalid in [
        {"inventory": ["shell"]},
        {"inventory": {"invalid-id": "主壳"}},
        {"inventory": {"shell": " "}},
        {"inventory": {"shell": "主壳", "Shell": "重复"}},
        {"replan_reason": "  "},
        {"replan_reason": 4},
    ]:
        call(ref_image_path=source, components=[_spec()], error="HTTP_422", **invalid)
    assert not generated
