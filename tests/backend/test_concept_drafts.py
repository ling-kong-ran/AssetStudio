"""Tests for concept_guide, concept_drafts, MCP isolation, and project membership."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from core_daemon import agent_cli, ai_keys, concept_drafts, concept_guide, damaged_files, media, projects, single_asset, vfx_model
from core_daemon.api import create_app
from core_daemon.i18n import use_locale
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from image_channel import channel, flow, turned_down


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _data_uri(im: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(im)).decode("ascii")


def _clean_image(size: int = 1024) -> Image.Image:
    im = Image.new("RGBA", (size, size), (242, 244, 246, 255))
    d = ImageDraw.Draw(im)
    m = int(size * 0.24)
    d.rounded_rectangle((m, m, size - m, size - m), radius=max(12, size // 16), fill=(190, 92, 54, 255))
    d.rectangle((int(size * 0.34), int(size * 0.34), int(size * 0.66), int(size * 0.48)), fill=(62, 112, 174, 255))
    return im


def _busy_bg_image(size: int = 1024) -> Image.Image:
    rng = np.random.default_rng(7)
    # High-contrast colourful checkerboard + noise background.
    yy, xx = np.mgrid[0:size, 0:size]
    checker = (((xx // 32) + (yy // 32)) % 2) == 0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[checker] = (40, 120, 190, 255)
    arr[~checker] = (210, 170, 60, 255)
    noise = rng.integers(-25, 25, size=(size, size, 3))
    arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, "RGBA")
    d = ImageDraw.Draw(im)
    d.ellipse((300, 300, 724, 724), fill=(185, 65, 55, 255))
    return im


def _cropped_image(size: int = 1024) -> Image.Image:
    im = Image.new("RGBA", (size, size), (242, 244, 246, 255))
    d = ImageDraw.Draw(im)
    # Object extends right to the left and top edges.
    d.rectangle((0, 0, int(size * 0.65), int(size * 0.72)), fill=(170, 88, 52, 255))
    return im


def _two_objects_image(size: int = 1024) -> Image.Image:
    im = Image.new("RGBA", (size, size), (242, 244, 246, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((130, 300, 420, 720), radius=32, fill=(185, 82, 52, 255))
    d.rounded_rectangle((600, 300, 890, 720), radius=32, fill=(58, 125, 165, 255))
    return im


def _ground_shadow_image(size: int = 1024) -> Image.Image:
    im = Image.new("RGBA", (size, size), (240, 240, 240, 255))
    d = ImageDraw.Draw(im)
    s = size / 1024.0
    # Dark colourless shadow oval under the base on the plain ground.
    d.ellipse((int(230 * s), int(715 * s), int(830 * s), int(865 * s)), fill=(155, 155, 155, 255))
    d.rounded_rectangle((int(280 * s), int(250 * s), int(740 * s), int(760 * s)), radius=max(8, int(54 * s)), fill=(190, 92, 54, 255))
    d.rectangle((int(350 * s), int(330 * s), int(670 * s), int(460 * s)), fill=(62, 112, 174, 255))
    return im


def _gradient_lighting_image(size: int = 1024) -> Image.Image:
    arr = np.full((size, size, 4), (242, 244, 246, 255), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    mask = ((xx - size // 2) ** 2 + (yy - size // 2) ** 2) <= int(size * 0.26) ** 2
    t = np.clip((xx - size * 0.24) / (size * 0.52), 0.0, 1.0)
    shade = 1.0 - 0.82 * t
    arr[mask, 0] = np.clip(225 * shade[mask], 0, 255).astype(np.uint8)
    arr[mask, 1] = np.clip(145 * shade[mask], 0, 255).astype(np.uint8)
    arr[mask, 2] = np.clip(95 * shade[mask], 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def _clashing_bg_image(size: int = 1024) -> Image.Image:
    im = Image.new("RGBA", (size, size), (240, 240, 240, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((250, 240, 770, 780), radius=56, fill=(234, 235, 236, 255), outline=(140, 140, 145, 255), width=6)
    d.rectangle((390, 410, 630, 510), fill=(60, 100, 180, 255))
    return im


# ---------------------------------------------------------------------------
# 1. Rules, localization, and prompt builders
# ---------------------------------------------------------------------------

def test_rules_localized_and_prompts_contain_every_rule(tmp_path: Path):
    store = Store(tmp_path)
    proj = projects.create_project(store, name="IceWorld", settings={"brief": "stylised low-poly winter sci-fi"}, activate=True)
    assert proj["settings"]["brief"] == "stylised low-poly winter sci-fi"

    with use_locale("zh-CN"):
        zh_rules = concept_guide.rules()
    with use_locale("en"):
        en_rules = concept_guide.rules()
    with use_locale("de"):
        de_rules = concept_guide.rules()

    assert [r["id"] for r in zh_rules] == list(concept_guide.RULE_IDS)
    assert all(z["title"] != e["title"] and e["title"] != d["title"] for z, e, d in zip(zh_rules, en_rules, de_rules))
    assert all(z["reason"] != e["reason"] and e["reason"] != d["reason"] for z, e, d in zip(zh_rules, en_rules, de_rules))

    prompt = concept_guide.build_concept_prompt(
        "a sci-fi fortress on an ice shelf with rail guns",
        notes="make the turrets larger",
        store=store,
    )
    redraw = concept_guide.build_redraw_prompt(
        description="fortress",
        notes="remove floor shadow",
        findings=[{"ruleId": "no_ground_shadow"}],
        store=store,
    )

    assert "a sci-fi fortress on an ice shelf with rail guns" in prompt
    assert "stylised low-poly winter sci-fi" in prompt
    assert "make the turrets larger" in prompt
    assert "no_ground_shadow" in redraw
    assert "exact design reference" in redraw

    for spec in concept_guide.RULE_SPECS:
        assert spec["clause"] in prompt, f"Missing rule {spec['id']} in concept prompt"
        assert spec["clause"] in redraw, f"Missing rule {spec['id']} in redraw prompt"

    guide = concept_guide.agent_guide()
    assert "Never start modelling from a picture the user has not approved" in guide
    assert "emissive" in guide.lower()

    # Empty description is rejected instead of substituting "a single prop".
    with pytest.raises(Problem) as empty_err:
        concept_guide.build_concept_prompt("   ")
    assert empty_err.value.status == 422


# ---------------------------------------------------------------------------
# 2. Measured checks & vision checklist on synthetic images
# ---------------------------------------------------------------------------

def test_measured_checks_on_synthetic_pictures():
    clean = concept_guide.check(_clean_image(1024), use_vision=False)
    assert clean["ok"] is True
    assert clean["findings"] == []

    small_warn = concept_guide.check(_clean_image(384), use_vision=False)
    assert any(f["ruleId"] == "min_resolution" and f["severity"] == "warning" for f in small_warn["findings"])

    small_note = concept_guide.check(_clean_image(768), use_vision=False)
    assert any(f["ruleId"] == "min_resolution" and f["severity"] == "note" for f in small_note["findings"])

    busy = concept_guide.check(_busy_bg_image(1024), use_vision=False)
    assert any(f["ruleId"] == "plain_background" and f["severity"] == "warning" for f in busy["findings"])

    clash = concept_guide.check(_clashing_bg_image(1024), use_vision=False)
    assert any(f["ruleId"] == "plain_background" for f in clash["findings"])

    cropped = concept_guide.check(_cropped_image(1024), use_vision=False)
    assert any(f["ruleId"] == "whole_in_frame" and f["severity"] == "warning" for f in cropped["findings"])

    two = concept_guide.check(_two_objects_image(1024), use_vision=False)
    assert any(f["ruleId"] == "single_object" and f["severity"] == "warning" for f in two["findings"])

    shadow = concept_guide.check(_ground_shadow_image(1024), use_vision=False)
    assert any(f["ruleId"] == "no_ground_shadow" and f["severity"] == "warning" for f in shadow["findings"])

    gradient = concept_guide.check(_gradient_lighting_image(1024), use_vision=False)
    assert any(f["ruleId"] == "even_lighting" and f["severity"] == "warning" for f in gradient["findings"])


def test_vision_checklist_validation(tmp_path: Path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(vfx_model, "active", lambda _st: {"model": "vision-test"})
    monkeypatch.setattr(concept_guide.secrets, "randbelow", lambda _n: 123456)

    # Valid proof code -> vision findings appended
    monkeypatch.setattr(
        vfx_model,
        "request",
        lambda cfg, prompt, *, timeout, study_png=None, store=None: {
            "proof": "123456",
            "text_or_watermark": True,
            "several_objects": False,
            "view_direction": "front",
            "cropped": False,
            "heavy_shadow": False,
        },
    )
    res = concept_guide.check(_clean_image(1024), store=store, use_vision=True)
    assert res["vision"]["used"] is True
    ids = {f["ruleId"] for f in res["findings"]}
    assert "no_overlay" in ids
    assert "three_quarter_above" in ids

    # Wrong proof code -> rejected safely, measured results still stand alone
    monkeypatch.setattr(
        vfx_model,
        "request",
        lambda cfg, prompt, *, timeout, study_png=None, store=None: {
            "proof": "999999",
            "text_or_watermark": True,
            "several_objects": True,
            "view_direction": "front",
            "cropped": True,
            "heavy_shadow": True,
        },
    )
    res_bad = concept_guide.check(_clean_image(1024), store=store, use_vision=True)
    assert res_bad["vision"]["used"] is False
    assert res_bad["vision"]["reason"] == "invalid_reply"
    assert res_bad["findings"] == []


# ---------------------------------------------------------------------------
# 3. Draft lifecycle, channel absence, candidate cap, MCP isolation, projects
# ---------------------------------------------------------------------------

def _call_mcp(server, tool_name: str, args: dict) -> dict:
    res = asyncio.run(server.call_tool(tool_name, args))
    blocks = res[0] if isinstance(res, tuple) else res
    return json.loads(blocks[0].text)


def test_no_channel_configured_plain_guidance(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path)
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: None)
    server = create_compact_mcp(store)

    res = _call_mcp(
        server,
        "model_3d",
        {"action": "concept_draft", "prompt": "a sci-fi fortress on an ice shelf with rail guns"},
    )
    assert res["ok"] is True
    data = res["data"]
    assert data["state"] == "waiting"
    assert data["candidates"] == []
    assert data["channelAvailable"] is False
    assert "prompt" in data and "fortress" in data["prompt"]
    assert "No image channel is configured" in res["nextHint"]
    assert "own image tool" in res["nextHint"]


def test_a_draft_says_before_the_approval_that_nobody_draws_the_four_views(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    monkeypatch.setattr(agent_cli, "_which_cli", lambda name: None)
    store = Store(tmp_path)
    picture = tmp_path / "crate.png"
    Image.new("RGB", (1024, 1024), "white").save(picture)
    channel = {"value": None}
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: channel["value"])
    draft = concept_drafts.propose(store, description="crate", images=[str(picture)])
    assert "四视图" in draft["viewsWarning"] and "「AI 渠道」" in draft["viewsWarning"]
    channel["value"] = {"id": "mine", "name": "Mine", "protocol": "openai", "model": "m", "baseUrl": "", "apiKey": "k"}
    assert concept_drafts.get_draft(store, draft["id"])["viewsWarning"] is None
    channel["value"] = None
    # The warning stops nobody: an agent with its own image tool can still draw them. The job repeats it.
    approved = concept_drafts.approve(store, draft["id"], candidate_id=draft["candidates"][0]["id"])["draft"]
    assert approved["viewsWarning"] is None and approved["singleAssetJobId"]


def test_draft_lifecycle_mcp_cannot_approve_and_user_approval_starts_job(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path)
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: None)

    agent_img_1 = tmp_path / "agent_cand_1.png"
    agent_img_2 = tmp_path / "agent_cand_2.png"
    _ground_shadow_image(1024).save(agent_img_1)
    _clean_image(1024).save(agent_img_2)

    server = create_compact_mcp(store)

    # Agent proposes draft with a picture from its own tool.
    prop = _call_mcp(
        server,
        "model_3d",
        {
            "action": "concept_draft",
            "prompt": "brass lantern with handle",
            "params": {"images": [str(agent_img_1)], "assumption": "weathered brass with glass panes"},
        },
    )
    assert prop["ok"] is True
    draft_id = prop["data"]["id"]
    assert prop["data"]["state"] == "waiting"
    assert len(prop["data"]["candidates"]) == 1
    assert prop["data"]["candidates"][0]["source"] == "agent_tool"
    assert any(f["ruleId"] == "no_ground_shadow" for f in prop["data"]["candidates"][0]["check"]["findings"])

    # MCP client CANNOT approve or decline.
    for bad_call in (
        {"action": "concept_draft", "job_id": draft_id, "operation": "approve"},
        {"action": "concept_draft", "job_id": draft_id, "params": {"approve": True}},
        {"action": "concept_draft", "job_id": draft_id, "operation": "decline", "params": {"notes": "no"}},
    ):
        denied = _call_mcp(server, "model_3d", bad_call)
        assert denied["ok"] is False
        assert denied["error"]["code"] == "USER_ONLY_ACTION"

    # Desktop UI HTTP routes enforce Bearer auth; user declines with a note.
    with TestClient(create_app(store, "test-secret"), client=("127.0.0.1", 5000)) as client:
        assert client.post(f"/concept-drafts/{draft_id}/approve", json={}).status_code == 401
        assert client.post(f"/concept-drafts/{draft_id}/decline", json={"note": "x"}).status_code == 401

        client.headers["Authorization"] = "Bearer test-secret"
        dec = client.post(f"/concept-drafts/{draft_id}/decline", json={"note": "remove the ground shadow and widen the roof"})
        assert dec.status_code == 200
        assert dec.json()["draft"]["state"] == "declined"
        assert dec.json()["draft"]["declineNote"] == "remove the ground shadow and widen the roof"

        # Agent polls draft state via MCP and receives the user's words.
        polled = _call_mcp(server, "model_3d", {"action": "concept_draft", "job_id": draft_id, "operation": "status"})
        assert polled["ok"] is True
        assert polled["data"]["state"] == "declined"
        assert "widen the roof" in polled["data"]["declineNote"]
        assert "widen the roof" in polled["nextHint"]

        # Agent submits round 2 with clean image.
        r2 = _call_mcp(
            server,
            "model_3d",
            {
                "action": "concept_draft",
                "job_id": draft_id,
                "params": {"images": [str(agent_img_2)], "notes": "cleaned shadow and widened roof"},
            },
        )
        assert r2["ok"] is True
        assert r2["data"]["state"] == "waiting"
        assert r2["data"]["currentRound"] == 2
        c2_id = r2["data"]["candidates"][-1]["id"]
        assert r2["data"]["candidates"][-1]["check"]["ok"] is True

        # Candidate image endpoint works.
        img_resp = client.get(f"/concept-drafts/{draft_id}/candidates/{c2_id}/image")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")

        # User approves candidate 2 -> starts linked single_asset job.
        app_resp = client.post(f"/concept-drafts/{draft_id}/approve", json={"candidateId": c2_id, "quality": "quick"})
        assert app_resp.status_code == 200
        payload = app_resp.json()
        assert payload["draft"]["state"] == "approved"
        assert payload["draft"]["approvedCandidateId"] == c2_id
        sa_id = payload["draft"]["singleAssetJobId"]
        assert sa_id and sa_id.startswith("sa_")
        assert payload["job"]["id"] == sa_id
        assert payload["job"]["draftId"] == draft_id
        assert payload["job"]["conceptCheck"]["ok"] is True
        assert payload["job"]["purpose"] == "brass lantern with handle"

        # Agent polls again via MCP and sees approved + singleAssetJobId.
        done_poll = _call_mcp(server, "model_3d", {"action": "concept_draft", "job_id": draft_id, "operation": "status"})
        assert done_poll["data"]["state"] == "approved"
        assert done_poll["data"]["singleAssetJobId"] == sa_id
        assert sa_id in done_poll["nextHint"]

        # Second approval is rejected.
        assert client.post(f"/concept-drafts/{draft_id}/approve", json={"candidateId": c2_id}).status_code == 409


def test_candidate_cap_and_channel_generation_and_redraw(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path)
    calls = {"direct": 0, "conditioned": 0}
    clean_uri = _data_uri(_clean_image(1024))
    clean_bytes = _png_bytes(_clean_image(1024))

    monkeypatch.setattr(
        ai_keys,
        "get_active_image_config",
        lambda _s: {
            "id": "img-test",
            "name": "TestImg",
            "protocol": "openai_image",
            "baseUrl": "https://example.invalid/v1",
            "apiKey": "sk-test",
            "model": "img-1",
        },
    )

    def fake_direct(**kwargs):
        calls["direct"] += 1
        return {"imageBase64": clean_uri, "model": "img-1", "protocol": "openai_image"}

    def fake_conditioned(st, prompt, refs, **kwargs):
        calls["conditioned"] += 1
        return {"source": "byok", "imageBytes": clean_bytes, "model": "img-1", "channelName": "TestImg"}

    monkeypatch.setattr(ai_keys, "generate_image_direct", fake_direct)
    monkeypatch.setattr(ai_keys, "generate_conditioned_image", fake_conditioned)

    # Cap > 4 rejected on propose
    with pytest.raises(Problem) as exc_info:
        concept_drafts.propose(store, description="crate", count=5)
    assert exc_info.value.status == 422

    # Default generates exactly 1 candidate
    d1 = concept_drafts.propose(store, description="wooden crate")
    assert len(d1["candidates"]) == 1
    assert d1["candidates"][0]["source"] == "image_channel"
    assert calls["direct"] == 1

    # User asks for "another" up to 4 total in round 1; 5th fails with 409 CANDIDATE_LIMIT
    for expected in (2, 3, 4):
        d_next = concept_drafts.another(store, d1["id"])
        assert len(d_next["candidates"]) == expected
    with pytest.raises(Problem) as cap_exc:
        concept_drafts.another(store, d1["id"])
    assert cap_exc.value.status == 409
    assert cap_exc.value.code == "CANDIDATE_LIMIT"

    # A picture of the user's is drawn anew from itself, and its text stays theirs: nothing is made up for it.
    shadow = tmp_path / "shadow.png"
    _ground_shadow_image(1024).save(shadow)
    redrawn = concept_drafts.propose(store, redraw_from=str(shadow))
    assert redrawn["state"] == "waiting" and len(redrawn["candidates"]) == 1 and redrawn["description"] == ""
    assert redrawn["rounds"][-1]["action"] == "redraw" and calls["conditioned"] == 1


def _picture(tmp_path: Path) -> Path:
    path = tmp_path / "drawn.png"
    _clean_image(1024).save(path)
    return path


def test_a_draft_whose_picture_was_refused_says_why_and_can_be_tried_again(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    picture = _picture(tmp_path)
    asked = channel(monkeypatch, [picture, turned_down(Problem(402, "no credits left", code="MEDIA_QUOTA")),
                                  turned_down(Problem(402, "still no credits")), picture])
    with pytest.raises(Problem, match="no credits left") as refused:
        concept_drafts.propose(store, description="crate", count=2)
    assert refused.value.status == 402 and refused.value.code == "MEDIA_QUOTA"
    draft = concept_drafts.get_draft(store, refused.value.extra["draftId"])
    # The picture that did arrive is kept.
    assert draft["state"] == "waiting" and [c["id"] for c in draft["candidates"]] == ["c1"]
    assert draft["drawError"] == "概念图没有画出来：no credits left"
    status = _call_mcp(create_compact_mcp(store), "model_3d", {"action": "concept_draft", "job_id": draft["id"], "operation": "status"})
    assert "no credits left" in status["nextHint"] and "button to try again" in status["nextHint"]

    concept_drafts.decline(store, draft["id"], note="wider")
    with pytest.raises(Problem, match="still no credits"):
        concept_drafts.another(store, draft["id"])
    again = concept_drafts.another(store, draft["id"])
    assert again["state"] == "waiting" and again["drawError"] == "" and [c["round"] for c in again["candidates"]] == [1, 2]
    assert "wider" in asked[-1][1] and len(asked) == 4


def test_a_lost_picture_is_only_paid_again_by_the_person_who_read_it(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    asked = channel(monkeypatch, [TimeoutError("no answer in time"), _picture(tmp_path)])
    with pytest.raises(Problem, match="会再次计费") as lost:
        concept_drafts.propose(store, description="crate")
    assert lost.value.code == "IMAGE_OUTCOME_UNKNOWN"
    ident = lost.value.extra["draftId"]
    with use_locale("de"):  # the language of the screen has nothing to do with it
        shown = concept_drafts.get_draft(store, ident)
    assert "no answer in time" in shown["drawError"] and shown["lostPicture"]
    # The agent never decides about it, and neither does a click on a screen that did not say so yet.
    for call in (lambda: concept_drafts.propose(store, draft_id=ident), lambda: concept_drafts.another(store, ident),
                 lambda: concept_drafts.another(store, ident, lost="an earlier request")):
        with pytest.raises(Problem) as refused:
            call()
        assert refused.value.code == "IMAGE_OUTCOME_UNKNOWN" and len(asked) == 1
        assert concept_drafts.get_draft(store, ident)["state"] == "waiting"
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000)) as client:
        client.headers["Authorization"] = "Bearer tok"
        drawn = client.post(f"/concept-drafts/{ident}/another", json={"lostPicture": shown["lostPicture"]})
    assert drawn.status_code == 200 and len(drawn.json()["draft"]["candidates"]) == 1 and len(asked) == 2
    assert drawn.json()["draft"]["drawError"] == ""


def test_an_attached_picture_settles_a_lost_one(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    picture = _picture(tmp_path)
    asked = channel(monkeypatch, [TimeoutError("no answer in time"), picture])
    with pytest.raises(Problem) as lost:
        concept_drafts.propose(store, description="crate")
    draft = concept_drafts.propose(store, draft_id=lost.value.extra["draftId"], images=[str(picture)])
    assert draft["drawError"] == "" and len(draft["candidates"]) == 1 and len(asked) == 1
    assert len(concept_drafts.another(store, draft["id"])["candidates"]) == 2


def test_a_draft_that_cannot_be_shown_is_named_and_the_others_are_listed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    good, bad = (concept_drafts.propose(store, description="a crate", images=[str(_picture(tmp_path))])["id"] for _ in range(2))
    record = concept_drafts._folder(store, bad) / "draft.json"
    state = json.loads(record.read_text("utf-8"))
    del state["candidates"][0]["check"]["vision"]
    record.write_text(json.dumps(state), "utf-8")
    assert [row["id"] for row in concept_drafts.list_drafts(store)] == [good]
    assert [row["path"] for row in damaged_files.listed(store)] == [str(record)]


@pytest.mark.parametrize("sent", [False, True])
def test_a_draft_cut_off_while_it_was_drawn_does_not_stay_in_generating(tmp_path: Path, monkeypatch, sent):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    picture = _picture(tmp_path)
    asked = channel(monkeypatch, [picture, picture])
    draft = concept_drafts.propose(store, description="crate")
    record = store.root / "concept_drafts" / draft["id"] / "draft.json"
    request = {"channel": "mine", "project": "p", "task": "t", "text": "crate"}
    state = json.loads(record.read_text("utf-8"))
    record.write_text(json.dumps({**state, "state": "generating", "toDraw": 1, "asked": request if sent else None}), "utf-8")
    [listed] = concept_drafts.list_drafts(store)
    assert listed["state"] == "waiting" and "任务已中断" in listed["drawError"] and ("会再次计费" in listed["drawError"]) is sent
    assert len(asked) == 1
    assert len(concept_drafts.another(store, draft["id"], lost=listed["lostPicture"])["candidates"]) == 2


def _late_draft(tmp_path, monkeypatch, note="make it round and red"):
    """A draft whose first picture Flow still has, declined with `note`."""
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    seen = flow(monkeypatch, store, _picture(tmp_path))
    seen.loses = "outcome_unknown"
    with pytest.raises(Problem) as stopped:
        concept_drafts.propose(store, description="crate")
    ident = stopped.value.extra["draftId"]
    concept_drafts.decline(store, ident, note=note)
    return store, seen, ident


def _kept(store, ident):
    return json.loads((store.root / "concept_drafts" / ident / "draft.json").read_text("utf-8"))


def test_a_late_picture_stays_with_its_round_and_the_new_round_is_drawn(tmp_path: Path, monkeypatch):
    store, seen, ident = _late_draft(tmp_path, monkeypatch)
    seen.loses = "download_unavailable"  # nothing new is ordered while the first one is still to be fetched
    with pytest.raises(Problem, match="FLOW|download"):
        concept_drafts.propose(store, draft_id=ident)
    assert seen.submitted == 1 and _kept(store, ident)["declineNote"] == "make it round and red"
    seen.loses = None
    draft = concept_drafts.propose(store, draft_id=ident)
    assert seen.submitted == 2 and draft["declineNote"] == "" and draft["roundCandidateCount"] == 1
    late, new = _kept(store, ident)["candidates"]
    assert (late["round"], new["round"]) == (1, 2) and draft["selectedCandidateId"] == new["id"]
    assert "round and red" not in late["prompt"] and "round and red" in new["prompt"]
    rounds = _kept(store, ident)["rounds"]
    assert rounds[0]["candidateIds"] == [late["id"]] and rounds[-1]["candidateIds"] == [new["id"]]


def test_a_late_picture_that_fills_the_round_stops_the_next_one_before_it_is_paid(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    picture = _picture(tmp_path)
    seen = flow(monkeypatch, store, picture)
    ident = concept_drafts.propose(store, description="crate", images=[str(picture)] * 3)["id"]
    seen.loses = "outcome_unknown"
    with pytest.raises(Problem):
        concept_drafts.another(store, ident)
    seen.loses = None
    with pytest.raises(Problem) as full:
        concept_drafts.another(store, ident, notes="red")
    draft = concept_drafts.get_draft(store, ident)
    assert full.value.code == "CANDIDATE_LIMIT" and seen.submitted == 1
    assert len(draft["candidates"]) == 4 and "4" in draft["drawError"]


def test_a_check_that_did_not_look_at_the_picture_says_so(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    store = Store(tmp_path / "data")
    monkeypatch.setattr(vfx_model, "active", lambda _st: None)
    draft = concept_drafts.propose(store, description="crate", images=[str(_picture(tmp_path))])
    [row] = draft["candidates"]
    assert row["check"]["findings"] == [] and "没有配置对话模型" in row["check"]["unchecked"]

    def answers(reply):
        monkeypatch.setattr(vfx_model, "active", lambda _st: {"model": "vision-test"})
        monkeypatch.setattr(vfx_model, "request", lambda *a, **k: reply(*a, **k))
        return concept_guide.localize_check(concept_guide.check(_clean_image(1024), store=store))["unchecked"]

    monkeypatch.setattr(concept_guide.secrets, "randbelow", lambda _n: 123456)
    clean = {"proof": "123456", "text_or_watermark": False, "several_objects": False, "view_direction": "three_quarter_above",
             "cropped": False, "heavy_shadow": False}
    assert answers(lambda *a, **k: clean) is None
    assert "校验码" in answers(lambda *a, **k: {**clean, "proof": "1"})
    assert "没有返回结果：TimeoutError" in answers(lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    assert "没有返回结果：HTTP 401" in answers(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("HTTP 401")))
    # Every reason the check gives has its words, and no result at all is not a pass either.
    assert "没有检查" in concept_guide.localize_check(None)["unchecked"]
    for reason in ("skipped", "offline_or_no_store", "config_error"):
        assert concept_guide.localize_check({"findings": [], "vision": {"used": False, "reason": reason}})["unchecked"]


def test_nobody_changes_a_draft_while_its_picture_is_drawn(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    picture = _picture(tmp_path)
    channel(monkeypatch, [picture, picture])
    draft = concept_drafts.propose(store, description="crate")
    meanwhile, real = [], media.configured_image

    def drawing(*args, **kwargs):
        meanwhile.append(concept_drafts.get_draft(store, draft["id"])["state"])
        for call in (lambda: concept_drafts.approve(store, draft["id"]), lambda: concept_drafts.decline(store, draft["id"], note="no"),
                     lambda: concept_drafts.another(store, draft["id"])):
            with pytest.raises(Problem, match="正在生成概念图") as busy:
                call()
            assert busy.value.status == 409
        return real(*args, **kwargs)

    monkeypatch.setattr(media, "configured_image", drawing)
    assert len(concept_drafts.another(store, draft["id"])["candidates"]) == 2 and meanwhile == ["generating"]


def test_a_flow_picture_is_looked_for_under_the_project_of_the_draft(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path / "data")
    seen = flow(monkeypatch, store, _picture(tmp_path))
    seen.refuses = "model_unavailable"
    mine, other = (projects.create_project(store, name=name)["id"] for name in "AB")
    with projects.use_project(mine), pytest.raises(Problem) as stopped:
        concept_drafts.propose(store, description="crate")
    draft_id = stopped.value.extra["draftId"]
    seen.refuses, seen.loses = None, "sign_in"
    with projects.use_project(other), pytest.raises(Problem):
        concept_drafts.another(store, draft_id)
    kept = json.loads((store.root / "concept_drafts" / draft_id / "draft.json").read_text("utf8"))
    assert kept["asked"]["project"] == mine
    seen.loses = None
    found = concept_drafts.another(store, draft_id)
    assert len(found["candidates"]) == 1 and seen.submitted == 1


def test_single_asset_create_attaches_advisory_concept_check(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path)
    img_path = tmp_path / "shadow_upload.png"
    _ground_shadow_image(768).save(img_path)

    job = single_asset.create(store, {"reference": str(img_path), "quality": "quick"}, name="ShadowProp")
    # Advisory check never blocks creation, and surfaces findings on the job.
    assert job["stage"] == "planning"
    ids = {f["ruleId"] for f in job["conceptCheck"]["findings"]}
    assert "min_resolution" in ids
    assert "no_ground_shadow" in ids


def test_concept_drafts_project_membership(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path)
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: None)

    pa = projects.create_project(store, name="ProjA")
    pb = projects.create_project(store, name="ProjB")

    with projects.use_project(pa["id"]):
        da = concept_drafts.propose(store, description="item in A")
    with projects.use_project(pb["id"]):
        db = concept_drafts.propose(store, description="item in B")

    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000)) as client:
        hdr_a = {"Authorization": "Bearer tok", "X-Studio-Project": pa["id"]}
        hdr_b = {"Authorization": "Bearer tok", "X-Studio-Project": pb["id"]}

        assert [d["id"] for d in client.get("/concept-drafts", headers=hdr_a).json()["drafts"]] == [da["id"]]
        assert [d["id"] for d in client.get("/concept-drafts", headers=hdr_b).json()["drafts"]] == [db["id"]]
        assert {d["id"] for d in client.get("/concept-drafts?project=all", headers=hdr_a).json()["drafts"]} == {da["id"], db["id"]}

    assert projects.get_project(store, pa["id"])["counts"]["concept_draft"] == 1
    assert projects.get_project(store, pb["id"])["counts"]["concept_draft"] == 1
