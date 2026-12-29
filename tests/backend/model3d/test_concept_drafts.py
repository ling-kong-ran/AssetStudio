"""Concept pictures: the rules, the checks, the drafts a person decides on, and where agents may not decide."""

from __future__ import annotations

import asyncio
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from core_daemon import ai, concept_drafts, concept_guide, damaged_files, projects, single_asset
from core_daemon.ai import channels
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from dialogue_channel import answers
from image_channel import MINE, channel, flow, painter
from other_programs import installed

WARM, BLUE = (190, 92, 54), (62, 112, 174)


@pytest.fixture
def store(tmp_path, monkeypatch) -> Store:
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    monkeypatch.setattr(channels, "get_active_image_config", lambda _store: None)
    return Store(tmp_path)


def _picture(*shapes, size: int = 1024, background=(242, 244, 246)) -> Image.Image:
    """Boxes ("box"), rounded boxes ("round") and ellipses ("oval"); the corners are in thousandths of the size."""
    image = Image.new("RGBA", (size, size), (*background, 255))
    draw = ImageDraw.Draw(image)
    for shape, corners, colour, *outline in shapes:
        corners = [value * size // 1000 for value in corners]
        style = {"fill": colour, **({"outline": outline[0], "width": 6} if outline else {})}
        if shape == "round":
            draw.rounded_rectangle(corners, radius=size // 18, **style)
        else:
            (draw.ellipse if shape == "oval" else draw.rectangle)(corners, **style)
    return image


def _clean_image(size: int = 1024) -> Image.Image:
    return _picture(("round", (240, 240, 760, 760), WARM), ("box", (340, 340, 660, 480), BLUE), size=size)


def _ground_shadow_image(size: int = 1024) -> Image.Image:
    return _picture(("oval", (225, 698, 811, 845), (155, 155, 155)), ("round", (273, 244, 723, 742), WARM),
                    ("box", (342, 322, 654, 449), BLUE), size=size, background=(240, 240, 240))


def _busy_image() -> Image.Image:
    yy, xx = np.mgrid[:1024, :1024]
    checker = ((xx // 32 + yy // 32) % 2 == 0)[..., None]
    pixels = np.where(checker, (40, 120, 190), (210, 170, 60)) + np.random.default_rng(7).integers(-25, 25, size=(1024, 1024, 3))
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    ImageDraw.Draw(image).ellipse((300, 300, 724, 724), fill=(185, 65, 55))
    return image


def _lit_from_one_side() -> Image.Image:
    pixels = np.full((1024, 1024, 3), (242, 244, 246), dtype=np.uint8)
    yy, xx = np.mgrid[:1024, :1024]
    ball = (xx - 512) ** 2 + (yy - 512) ** 2 <= 266 ** 2
    shade = 1 - 0.82 * np.clip((xx - 246) / 532, 0, 1)
    pixels[ball] = (shade[..., None] * (225, 145, 95))[ball].astype(np.uint8)
    return Image.fromarray(pixels)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _call_mcp(server, **args) -> dict:
    result = asyncio.run(server.call_tool("model_3d", {"action": "concept_draft", **args}))
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


# ---------------------------------------------------------------------------
# 1. Prompts
# ---------------------------------------------------------------------------

def test_every_rule_and_everything_the_user_said_reaches_the_prompts(store):
    projects.create_project(store, name="Any", settings={"brief": "stylised low-poly winter"}, activate=True)
    prompt = concept_guide.build_concept_prompt("a crate with two latches", notes="make the latches larger", store=store)
    redraw = concept_guide.build_redraw_prompt(description="crate", notes="remove floor shadow", findings=[{"ruleId": "no_ground_shadow"}],
                                               store=store)
    assert [rule["id"] for rule in concept_guide.rules()] == list(concept_guide.RULE_IDS)
    for spec in concept_guide.RULE_SPECS:
        assert spec["clause"] in prompt and spec["clause"] in redraw, spec["id"]
    for said in ("a crate with two latches", "make the latches larger", "stylised low-poly winter"):
        assert said in prompt
    [shadow] = [spec["agent"] for spec in concept_guide.RULE_SPECS if spec["id"] == "no_ground_shadow"]
    assert shadow in redraw and shadow not in prompt and "remove floor shadow" in redraw
    with pytest.raises(Problem) as error:  # nothing is made up for a missing description
        concept_guide.build_concept_prompt("   ")
    assert error.value.status == 422


# ---------------------------------------------------------------------------
# 2. Checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("draw, rule, severity", [
    pytest.param(lambda: _clean_image(384), "min_resolution", "warning", id="far-too-small"),
    pytest.param(lambda: _clean_image(768), "min_resolution", "note", id="rather-small"),
    pytest.param(_busy_image, "plain_background", "warning", id="busy-background"),
    pytest.param(lambda: _picture(("round", (244, 234, 752, 762), (234, 235, 236), (140, 140, 145)), ("box", (381, 400, 615, 498), (60, 100, 180)),
                                  background=(240, 240, 240)), "plain_background", None, id="background-like-the-object"),
    pytest.param(lambda: _picture(("box", (0, 0, 650, 720), WARM)), "whole_in_frame", "warning", id="cropped"),
    pytest.param(lambda: _picture(("round", (127, 293, 410, 703), WARM), ("round", (586, 293, 869, 703), BLUE)), "single_object", "warning",
                 id="two-objects"),
    pytest.param(_ground_shadow_image, "no_ground_shadow", "warning", id="ground-shadow"),
    pytest.param(_lit_from_one_side, "even_lighting", "warning", id="lit-from-one-side"),
])
def test_a_picture_that_breaks_a_rule_is_found_by_measuring(draw, rule, severity):
    findings = concept_guide.check(draw(), use_vision=False)["findings"]
    assert any(f["ruleId"] == rule and severity in (None, f["severity"]) for f in findings), findings


def test_a_good_picture_has_no_findings():
    result = concept_guide.check(_clean_image(), use_vision=False)
    assert result["ok"] is True and result["findings"] == []


def test_the_answer_of_a_vision_model_counts_only_with_the_code_from_the_picture(store, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE")
    monkeypatch.setattr(concept_guide.secrets, "randbelow", lambda _n: 123456)

    def checked(proof):
        reply = {"proof": proof, "overlay": True, "several_objects": False, "single_side": True, "cropped": False, "heavy_shadow": False}
        answers(monkeypatch, reply)
        return concept_guide.check(_clean_image(), store=store, use_vision=True)

    seen = checked("123456")
    assert seen["vision"]["used"] is True and {"no_overlay", "depth_shown"} <= {f["ruleId"] for f in seen["findings"]}
    guessed = checked("999999")
    assert guessed["vision"]["used"] is False and "校验码" in guessed["vision"]["error"] and guessed["findings"] == []


def test_a_check_that_did_not_look_at_the_picture_says_so(store, tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE")
    installed(monkeypatch, "claude")  # which is not asked for this
    _clean_image().save(tmp_path / "drawn.png")
    [row] = concept_drafts.propose(store, description="crate", images=[str(tmp_path / "drawn.png")])["candidates"]
    assert row["check"]["findings"] == [] and "没有配置对话模型" in row["check"]["unchecked"]

    def unchecked(reply):
        answers(monkeypatch, reply)
        return concept_guide.localize_check(concept_guide.check(_clean_image(), store=store))["unchecked"]

    monkeypatch.setattr(concept_guide.secrets, "randbelow", lambda _n: 123456)
    clean = {"proof": "123456", "overlay": False, "several_objects": False, "single_side": False, "cropped": False,
             "heavy_shadow": False}
    assert unchecked(clean) is None
    assert "校验码" in unchecked({**clean, "proof": "1"})
    assert "true" in unchecked({**clean, "cropped": "no"}) and "true" in unchecked({**clean, "single_side": "front"})
    assert "I see nothing." in unchecked("I see nothing.")
    assert "没有返回结果：HTTP 401" in unchecked(Problem(503, "HTTP 401"))
    # Every reason the check gives has its words, and no result at all is not a pass either.
    assert "没有检查" in concept_guide.localize_check(None)["unchecked"]
    for reason in ("skipped", "offline_or_no_store", "config_error"):
        assert concept_guide.localize_check({"findings": [], "vision": {"used": False, "reason": reason}})["unchecked"]


# ---------------------------------------------------------------------------
# 3. Drafts
# ---------------------------------------------------------------------------

def test_without_an_image_channel_the_draft_waits_with_its_prompt(store):
    data = _call_mcp(create_compact_mcp(store), prompt="a crate with two latches")["data"]
    assert (data["state"], data["candidates"], data["channelAvailable"]) == ("waiting", [], False)
    assert "a crate with two latches" in data["prompt"]


def test_only_the_user_decides_and_an_approval_starts_the_job(store, tmp_path):
    shadowed, clean = tmp_path / "first.png", tmp_path / "second.png"
    _ground_shadow_image().save(shadowed)
    _clean_image().save(clean)
    server = create_compact_mcp(store)

    draft = _call_mcp(server, prompt="brass lantern with handle", params={"images": [str(shadowed)], "assumption": "weathered brass"})["data"]
    (candidate,) = draft["candidates"]
    assert draft["state"] == "waiting" and candidate["source"] == "agent_tool"
    assert any(f["ruleId"] == "no_ground_shadow" for f in candidate["check"]["findings"])
    draft_id = draft["id"]
    for attempt in ({"operation": "approve"}, {"params": {"approve": True}}, {"operation": "decline", "params": {"notes": "no"}}):
        denied = _call_mcp(server, job_id=draft_id, **attempt)
        assert denied["ok"] is False and denied["error"]["code"] == "USER_ONLY_ACTION", attempt

    with TestClient(create_app(store, "test-secret"), client=("127.0.0.1", 5000)) as client:
        assert client.post(f"/concept-drafts/{draft_id}/approve", json={}).status_code == 401
        assert client.post(f"/concept-drafts/{draft_id}/decline", json={"note": "x"}).status_code == 401
        client.headers["Authorization"] = "Bearer test-secret"

        note = "remove the ground shadow and widen the roof"
        declined = client.post(f"/concept-drafts/{draft_id}/decline", json={"note": note}).json()["draft"]
        assert declined["state"] == "declined" and declined["declineNote"] == note
        polled = _call_mcp(server, job_id=draft_id, operation="status")
        assert polled["data"]["state"] == "declined" and note in polled["data"]["declineNote"] and note in polled["nextHint"]

        second = _call_mcp(server, job_id=draft_id, params={"images": [str(clean)], "notes": "wider roof"})["data"]
        chosen = second["candidates"][-1]
        assert second["state"] == "waiting" and second["currentRound"] == 2 and chosen["check"]["ok"] is True
        image = client.get(f"/concept-drafts/{draft_id}/candidates/{chosen['id']}/image")
        assert image.status_code == 200 and image.headers["content-type"].startswith("image/png")

        approved = client.post(f"/concept-drafts/{draft_id}/approve", json={"candidateId": chosen["id"], "quality": "quick"}).json()
        draft, job = approved["draft"], approved["job"]
        assert draft["state"] == "approved" and draft["approvedCandidateId"] == chosen["id"]
        assert draft["singleAssetJobId"] == job["id"] and job["id"].startswith("sa_") and job["draftId"] == draft_id
        assert job["conceptCheck"]["ok"] is True and job["purpose"] == "brass lantern with handle"
        done = _call_mcp(server, job_id=draft_id, operation="status")
        assert done["data"]["state"] == "approved" and done["data"]["singleAssetJobId"] == job["id"] and job["id"] in done["nextHint"]
        assert client.post(f"/concept-drafts/{draft_id}/approve", json={"candidateId": chosen["id"]}).status_code == 409


def test_an_agent_gets_four_drawn_candidates_a_round_and_the_person_as_many_as_they_ask_for(store, tmp_path, monkeypatch):
    calls = []
    config = {"id": "img-test", "name": "TestImg", "protocol": "openai_image", "baseUrl": "https://example.invalid/v1", "apiKey": "sk-test", "model": "img-1"}

    def draw(prompt, references):
        calls.append("conditioned" if references else "direct")
        return _png_bytes(_clean_image())

    monkeypatch.setattr(channels, "get_active_image_config", lambda _store, *_: config)
    painter(monkeypatch, draw)

    with pytest.raises(Problem) as error:
        concept_drafts.propose(store, description="crate", count=0)
    assert error.value.status == 422 and not calls
    draft = concept_drafts.propose(store, description="wooden crate")
    assert [c["source"] for c in draft["candidates"]] == ["image_channel"] and calls == ["direct"]
    assert [len(concept_drafts.another(store, draft["id"])["candidates"]) for _ in range(4)] == [2, 3, 4, 5]
    assert len(concept_drafts.propose(store, draft_id=draft["id"], count=6)["candidates"]) == 11 and calls == ["direct"] + ["conditioned"] * 10

    # A picture of the user's is drawn anew from itself, and its text stays theirs: nothing is made up for it.
    calls.clear()
    shadowed = tmp_path / "shadow.png"
    _ground_shadow_image().save(shadowed)
    redrawn = concept_drafts.propose(store, redraw_from=str(shadowed))
    assert redrawn["state"] == "waiting" and len(redrawn["candidates"]) == 1 and redrawn["description"] == ""
    assert redrawn["rounds"][-1]["action"] == "redraw" and calls == ["conditioned"]


def _colour(data: bytes) -> tuple:
    with Image.open(io.BytesIO(data)) as picture:
        return picture.convert("RGB").getpixel((picture.width // 2, picture.height // 2))


def test_the_next_drawing_is_made_with_the_draft_in_view_that_the_person_spoke_about(store, tmp_path, monkeypatch):
    colours, asked = [(200, 0, 0), (0, 200, 0), (0, 0, 200), (200, 200, 0), (0, 200, 200)], []

    def draw(prompt, references):
        asked.append((prompt, [_colour(data) for data in references]))
        return _png_bytes(_picture(("box", (200, 200, 800, 800), colours[len(asked) - 1])))

    monkeypatch.setattr(channels, "get_active_image_config", lambda *_: MINE)
    painter(monkeypatch, draw)
    draft = concept_drafts.propose(store, description="crate", count=2)
    ident, (first, second) = draft["id"], draft["candidates"]
    assert [seen for _, seen in asked] == [[], []] and "last draft" not in asked[0][0]
    with TestClient(create_app(store, "test-secret"), client=("127.0.0.1", 5000), headers={"Authorization": "Bearer test-secret"}) as client:
        # They look at the first one, although the second was selected as the newest.
        assert client.post(f"/concept-drafts/{ident}/decline", json={"note": "wider", "candidateId": "c9"}).status_code == 422
        assert client.post(f"/concept-drafts/{ident}/decline", json={"note": "wider", "candidateId": first["id"]}).status_code == 200
        server = create_compact_mcp(store)
        polled = _call_mcp(server, job_id=ident, operation="status")
        assert polled["data"]["references"] == [first["path"]] and "data.references" in polled["nextHint"]
        concept_drafts.propose(store, draft_id=ident)
        assert asked[2][1] == [colours[0]] and "notes are about that draft" in asked[2][0] and "wider" in asked[2][0]
        # Another one without a word about the last: it is to differ from the one they look at.
        assert client.post(f"/concept-drafts/{ident}/another", json={"candidateId": second["id"]}).status_code == 200
    assert asked[3][1] == [colours[1]] and "asks for another one" in asked[3][0]


def test_a_redraw_is_shown_the_person_s_picture_and_the_last_draft_of_it(store, tmp_path, monkeypatch):
    given, asked = tmp_path / "given.png", []
    _picture(("box", (200, 200, 800, 800), (90, 0, 90))).save(given)

    def draw(prompt, references):
        asked.append((prompt, [_colour(data) for data in references]))
        return _png_bytes(_clean_image())

    monkeypatch.setattr(channels, "get_active_image_config", lambda *_: MINE)
    painter(monkeypatch, draw)
    draft = concept_drafts.propose(store, redraw_from=str(given))
    concept_drafts.decline(store, draft["id"], note="a flat lid")
    concept_drafts.propose(store, draft_id=draft["id"])
    assert [seen for _, seen in asked] == [[(90, 0, 90)], [(90, 0, 90), _colour(_png_bytes(_clean_image()))]]
    assert "Two images are attached" in asked[1][0] and "Two images" not in asked[0][0]


def test_without_a_channel_the_agent_is_told_which_pictures_to_draw_from(store, drawn):
    server = create_compact_mcp(store)
    draft = _call_mcp(server, prompt="crate", params={"images": [str(drawn)]})["data"]
    concept_drafts.decline(store, draft["id"], note="wider")
    again = _call_mcp(server, job_id=draft["id"], operation="propose", params={"notes": "wider"})
    assert again["data"]["references"] == [draft["candidates"][0]["path"]]
    assert "data.references attached" in again["nextHint"] and "data.references attached" in _call_mcp(server, job_id=draft["id"], operation="status")["nextHint"]


def test_notes_alone_ask_for_the_next_round_and_are_not_dropped(store, monkeypatch):
    server = create_compact_mcp(store)
    first = _call_mcp(server, prompt="a crate")["data"]
    asked = {}
    propose = concept_drafts.propose
    monkeypatch.setattr(concept_drafts, "propose", lambda *a, **given: asked.update(given) or propose(*a, **given))
    assert _call_mcp(server, job_id=first["id"], params={"notes": "larger latches"})["ok"]
    assert (asked["draft_id"], asked["notes"]) == (first["id"], "larger latches")
    refused = _call_mcp(server, job_id=first["id"], operation="status", params={"notes": "larger latches"})
    assert not refused["ok"] and "propose" in json.dumps(refused)
    assert _call_mcp(server, job_id=first["id"])["data"]["id"] == first["id"]


def test_findings_of_an_uploaded_picture_are_shown_and_never_block_the_job(store, tmp_path):
    path = tmp_path / "upload.png"
    _ground_shadow_image(768).save(path)
    job = single_asset.create(store, {"reference": str(path), "quality": "quick"}, name="ShadowProp")
    assert job["stage"] == "planning"
    assert {"min_resolution", "no_ground_shadow"} <= {f["ruleId"] for f in job["conceptCheck"]["findings"]}


def test_drafts_belong_to_the_project_they_were_made_in(store):
    drafts = {}
    for name in ("ProjA", "ProjB"):
        project = projects.create_project(store, name=name)["id"]
        with projects.use_project(project):
            drafts[project] = concept_drafts.propose(store, description=f"item in {name}")["id"]
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000), headers={"Authorization": "Bearer tok"}) as client:
        def listed(project, query="") -> list[str]:
            return [d["id"] for d in client.get(f"/concept-drafts{query}", headers={"X-Studio-Project": project}).json()["drafts"]]

        for project, draft in drafts.items():
            assert listed(project) == [draft] and sorted(listed(project, "?project=all")) == sorted(drafts.values())
            assert projects.get_project(store, project)["counts"]["concept_draft"] == 1


# ---------------------------------------------------------------------------
# 4. A picture that does not come
# ---------------------------------------------------------------------------

@pytest.fixture
def drawn(tmp_path):
    """A good picture, as a file."""
    path = tmp_path / "drawn.png"
    _clean_image().save(path)
    return path


def test_a_draft_says_before_the_approval_that_nobody_draws_the_four_views(store, drawn, monkeypatch, agent_draws):
    installed(monkeypatch)
    draft = concept_drafts.propose(store, description="crate", images=[str(drawn)])
    assert "四视图" in draft["viewsWarning"] and "「AI 渠道」" in draft["viewsWarning"]
    config = {"id": "mine", "name": "Mine", "protocol": "openai", "model": "m", "baseUrl": "", "apiKey": "k"}
    with monkeypatch.context() as configured:
        configured.setattr(channels, "get_active_image_config", lambda _store: config)
        assert concept_drafts.get_draft(store, draft["id"])["viewsWarning"] is None
    # The warning stops nobody: an agent with its own image tool can still draw them. The job repeats it.
    approved = concept_drafts.approve(store, draft["id"], candidate_id=draft["candidates"][0]["id"])["draft"]
    assert approved["viewsWarning"] is None and approved["singleAssetJobId"]


def test_a_draft_whose_picture_was_refused_says_why_and_can_be_tried_again(store, drawn, monkeypatch):
    asked = channel(monkeypatch, [drawn, Problem(402, "no credits left", code="MEDIA_QUOTA"), Problem(402, "still no credits"), drawn])
    with pytest.raises(Problem, match="no credits left") as refused:
        concept_drafts.propose(store, description="crate", count=2)
    assert refused.value.status == 402 and refused.value.code == "MEDIA_QUOTA"
    draft = concept_drafts.get_draft(store, refused.value.extra["draftId"])
    # The picture that did arrive is kept.
    assert draft["state"] == "waiting" and [c["id"] for c in draft["candidates"]] == ["c1"]
    assert draft["drawError"] == "概念图没有画出来：no credits left"
    status = _call_mcp(create_compact_mcp(store), job_id=draft["id"], operation="status")
    assert "no credits left" in status["nextHint"] and "button to try again" in status["nextHint"]

    concept_drafts.decline(store, draft["id"], note="wider")
    with pytest.raises(Problem, match="still no credits"):
        concept_drafts.another(store, draft["id"])
    again = concept_drafts.another(store, draft["id"])
    assert again["state"] == "waiting" and again["drawError"] == "" and [c["round"] for c in again["candidates"]] == [1, 2]
    assert "wider" in asked[-1][1] and len(asked) == 4


def test_a_picture_without_an_answer_is_drawn_again_by_the_next_try(store, drawn, monkeypatch):
    asked = channel(monkeypatch, [Problem(504, "no answer in time"), Problem(504, "the line broke"), drawn, drawn])
    with pytest.raises(Problem, match="^概念图没有画出来：no answer in time$") as lost:
        concept_drafts.propose(store, description="crate")
    ident = lost.value.extra["draftId"]
    shown = concept_drafts.get_draft(store, ident)
    assert shown["state"] == "waiting" and shown["drawError"] == str(lost.value)
    server = create_compact_mcp(store)
    told = _call_mcp(server, job_id=ident, operation="status")["nextHint"]
    assert "no answer in time" in told and "operation='propose'" in told
    # The agent may ask for it again, and so may the person: nobody has to agree to anything.
    with pytest.raises(Problem, match="the line broke"):
        concept_drafts.propose(store, draft_id=ident)
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000), headers={"Authorization": "Bearer tok"}) as client:
        answer = client.post(f"/concept-drafts/{ident}/another", json={})
        assert client.post(f"/concept-drafts/{ident}/another", json={"lostPicture": "x"}).status_code == 422
    assert answer.status_code == 200 and len(answer.json()["draft"]["candidates"]) == 1 and answer.json()["draft"]["drawError"] == ""
    assert len(_call_mcp(server, job_id=ident, operation="propose")["data"]["candidates"]) == 2 and len(asked) == 4


def test_an_attached_picture_takes_the_place_of_the_missing_one(store, drawn, monkeypatch):
    asked = channel(monkeypatch, [Problem(504, "no answer in time")])
    with pytest.raises(Problem) as lost:
        concept_drafts.propose(store, description="crate")
    draft = concept_drafts.propose(store, draft_id=lost.value.extra["draftId"], images=[str(drawn)])
    assert draft["drawError"] == "" and len(draft["candidates"]) == 1 and len(asked) == 1


def test_a_draft_that_cannot_be_shown_is_named_and_the_others_are_listed(store, drawn):
    good, bad = (concept_drafts.propose(store, description="a crate", images=[str(drawn)])["id"] for _ in range(2))
    record = concept_drafts._folder(store, bad) / "draft.json"
    state = json.loads(record.read_text("utf-8"))
    del state["candidates"][0]["check"]["vision"]
    record.write_text(json.dumps(state), "utf-8")
    assert [row["id"] for row in concept_drafts.list_drafts(store)] == [good]
    assert [row["path"] for row in damaged_files.listed(store)] == [str(record)]


def test_a_draft_cut_off_while_it_was_drawn_does_not_stay_in_generating(store, drawn, monkeypatch):
    asked = channel(monkeypatch, [drawn, drawn])
    draft = concept_drafts.propose(store, description="crate")
    record = store.root / "concept_drafts" / draft["id"] / "draft.json"
    state = json.loads(record.read_text("utf-8"))
    record.write_text(json.dumps({**state, "state": "generating", "toDraw": 1}), "utf-8")
    [listed] = concept_drafts.list_drafts(store)
    assert listed["state"] == "waiting" and listed["drawError"] == "概念图没有画出来：任务已中断" and len(asked) == 1
    again = concept_drafts.another(store, draft["id"])
    assert len(again["candidates"]) == 2 and again["drawError"] == ""


def test_with_google_flow_a_retry_takes_what_flow_has_and_every_picture_is_another_one(tmp_path, drawn, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    store = Store(tmp_path / "data")
    seen = flow(monkeypatch, store, drawn)
    seen.loses = "outcome_unknown"
    with pytest.raises(Problem, match="无法确认 Google Flow 的生成结果.*先查找原结果.*消耗点数.*outcome_unknown") as stopped:
        concept_drafts.propose(store, description="crate")
    ident, seen.loses = stopped.value.extra["draftId"], None
    draft = concept_drafts.another(store, ident)
    assert seen.submitted == 1 and draft["roundCandidateCount"] == 1, "Flow had it by now"
    assert concept_drafts.another(store, ident)["roundCandidateCount"] == 2 and seen.submitted == 2
    # The next round has other words. Nobody waits for a picture of the round before.
    seen.loses = "outcome_unknown"
    with pytest.raises(Problem):
        concept_drafts.another(store, ident)
    concept_drafts.decline(store, ident, note="make it round and red")
    seen.loses = None
    draft = concept_drafts.propose(store, draft_id=ident)
    assert seen.submitted == 4 and draft["roundCandidateCount"] == 1 and len(draft["candidates"]) == 3


def test_nobody_changes_a_draft_while_its_picture_is_drawn(store, drawn, monkeypatch):
    channel(monkeypatch, [drawn, drawn])
    draft = concept_drafts.propose(store, description="crate")
    meanwhile, real = [], ai.draw

    def drawing(*args, **kwargs):
        meanwhile.append(concept_drafts.get_draft(store, draft["id"])["state"])
        for call in (lambda: concept_drafts.approve(store, draft["id"]), lambda: concept_drafts.decline(store, draft["id"], note="no"),
                     lambda: concept_drafts.another(store, draft["id"])):
            with pytest.raises(Problem, match="正在生成概念图") as busy:
                call()
            assert busy.value.status == 409
        return real(*args, **kwargs)

    monkeypatch.setattr(ai, "draw", drawing)
    assert len(concept_drafts.another(store, draft["id"])["candidates"]) == 2 and meanwhile == ["generating"]
