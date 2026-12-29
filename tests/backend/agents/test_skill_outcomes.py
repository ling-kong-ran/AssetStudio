"""What is kept about a job that used a skill: what was measured, whether a file was delivered, and what the user decided."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core_daemon import agent_skills, mcp_compact, skill_store
from core_daemon.store import Store

VFX, SFX, UI = "assetstudio-vfx", "assetstudio-sfx", "assetstudio-ui"


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "library")


def rows(store: Store) -> dict[str, dict]:
    return {row["jobKey"]: row for row in skill_store.list_outcomes(store)}


def lesson(store: Store, skill: str = VFX, author: str = "agent") -> str:
    return skill_store.add_lesson(store, skill=skill, situation="When building radial shockwaves.",
                                  lesson="Fade the outer edge early.", author_kind=author)["id"]


def state(store: Store, ident: str) -> dict:
    return next(row for row in skill_store.list_lessons(store) if row["id"] == ident)


def test_an_export_is_kept_and_proves_nothing(store: Store):
    ident = lesson(store)
    done = skill_store.record_outcome(store, job_key="job:one", skill=VFX, lesson_ids=[ident], delivered=True, finalize=True)
    assert done["delivered"] is True and done["userAccepted"] is None and done["lessonStates"] == {}
    assert (state(store, ident)["state"], state(store, ident)["jobsCount"]) == ("unverified", 0)
    assert skill_store.extract_job_evidence(store, "job:one")["supportsLesson"] is False

    # Nor does it set the measure for the jobs that have a score.
    for key in ("job:two", "job:three"):
        skill_store.record_outcome(store, job_key=key, skill=VFX, delivered=True, finalize=True)
    scored = skill_store.record_outcome(store, job_key="job:scored", skill=VFX, lesson_ids=[ident], delivered=True, review_score=6, finalize=True)
    assert scored["lessonStates"] == {ident: "supported"}


@pytest.mark.parametrize("accepted, after", [(True, "supported"), (False, "unverified")])
def test_a_decision_after_the_export_counts_once(store: Store, accepted: bool, after: str):
    ident = lesson(store)
    skill_store.record_outcome(store, job_key="job:one", skill=VFX, lesson_ids=[ident], delivered=True, review_score=5, finalize=True)
    for _ in range(2):  # the agent may read the same decision again
        skill_store.record_outcome(store, job_key="job:one", skill=VFX, user_accepted=accepted, finalize=True)
    kept = state(store, ident)
    assert (kept["jobsCount"], kept["betterCount"], kept["worseCount"]) == (1, int(accepted), int(not accepted))
    assert skill_store.extract_job_evidence(store, "job:one")["supportsLesson"] is accepted
    if accepted:
        assert kept["state"] == after


@pytest.mark.parametrize("author, back", [("user", "supported"), ("agent", "supported")])
def test_a_later_approval_takes_back_a_rejection(store: Store, author: str, back: str):
    ident = lesson(store, author=author)
    for key in ("job:one", "job:two"):
        skill_store.record_outcome(store, job_key=key, skill=VFX, lesson_ids=[ident], user_accepted=False, finalize=True)
    assert state(store, ident)["state"] == "contradicted"
    for key in ("job:one", "job:two"):
        skill_store.record_outcome(store, job_key=key, skill=VFX, user_accepted=True)
    assert state(store, ident)["state"] == back and state(store, ident)["worseCount"] == 0


def test_a_job_counted_by_an_older_version_is_not_counted_again(store: Store):
    ident = lesson(store)
    skill_store.record_outcome(store, job_key="job:old", skill=VFX, lesson_ids=[ident], delivered=True, finalize=True)
    with store.write() as db:
        db.execute("ALTER TABLE skill_outcomes DROP COLUMN counted_json")
    skill_store.record_outcome(store, job_key="job:old", skill=VFX, user_accepted=True)
    assert rows(store)["job:old"]["userAccepted"] is True and state(store, ident)["jobsCount"] == 0


def test_the_skills_of_one_session_have_their_own_results(store: Store):
    track = agent_skills.SkillDeliveryTracker(store=store).attach
    session = {"sessionId": "s1"}
    for tool, action, data in (("vfx", "add_to_scene", {}), ("sfx", "render", {"path": "a.wav"}), ("sfx", "save", {"audio": []})):
        track(tool, action, {"ok": True, "data": data}, session)
    kept = rows(store)
    assert {key: (row["skill"], row["delivered"]) for key, row in kept.items()} == {
        f"session:s1:{VFX}": (VFX, True), f"session:s1:{SFX}": (SFX, True)}
    assert all(row["userAccepted"] is None for row in kept.values())


def test_the_decision_on_a_review_goes_to_the_work_it_names(store: Store, tmp_path: Path, monkeypatch):
    logs: list = []

    class Kept(mcp_compact.McpActivityLog):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            logs.append(self)

    monkeypatch.setattr(mcp_compact, "McpActivityLog", Kept)
    server = mcp_compact.create_compact_mcp(store)

    def call(action: str, **args) -> dict:
        res = asyncio.run(server.call_tool("studio_info", {"action": action, **args}))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    def decide(decision: str, **names):
        review = call("request_review", command={"title": "Look", **names})["data"]["review"]
        logs[0].respond_review(review["id"], decision=decision)
        assert call("review_status", command_id=review["id"])["data"]["review"]["decision"] == decision

    skill_store.record_outcome(store, job_key="job:ui_1", skill=UI, delivered=True, finalize=True)
    decide("approve")  # names no work
    decide("option", jobId="ui_1")  # neither yes nor no
    assert {key: row["userAccepted"] for key, row in rows(store).items()} == {"job:ui_1": None}
    decide("reject", jobId="ui_1")
    decide("approve", skill=SFX)
    kept = rows(store)
    assert (kept["job:ui_1"]["skill"], kept["job:ui_1"]["userAccepted"]) == (UI, False)
    other, = (row for key, row in kept.items() if key != "job:ui_1")
    assert (other["skill"], other["userAccepted"], other["delivered"]) == (SFX, True, False)
    assert call("request_review", command={"title": "Look", "skill": "sound"})["ok"] is False
