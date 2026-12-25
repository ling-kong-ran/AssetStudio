"""Who does it: the one the person chose, or the first one that is ready where nothing was chosen."""
from __future__ import annotations

import pytest

import ai_engines as engines
from ai_engines import in_a_step, runs, store  # noqa: F401
from ai_stand_ins import only_this_computer, place  # noqa: F401
from core_daemon import agent_cli, media
from core_daemon.ai.work import Helper, Outside, who
from core_daemon.ai.flow.config import KEY
from core_daemon.store import Problem
from core_daemon.workflow import gates
from core_daemon.workflow.records import Records
from other_programs import installed

CLAUDE, CODEX, GEMINI = (Helper("program", name, label) for name, label in (("claude", "Claude Code"), ("codex", "Codex CLI"), ("gemini", "Gemini CLI")))


def channel(store, name, **more):  # noqa: F811
    engines.channel(store, name, "http://127.0.0.1:9", **more)
    return Helper("channel", name, name, more.get("model", "model-a"))


def test_without_a_channel_the_program_does_it(store, monkeypatch, agent_draws):  # noqa: F811
    installed(monkeypatch, "claude", "gemini")
    found = who(Outside(store))
    assert (found.agent, found.answers, found.reviews) == (CLAUDE, CLAUDE, CLAUDE)
    assert (found.draws, found.films) == (CLAUDE, None), "whether it can draw is known once it was asked"
    assert {name: (exc.status, exc.code) for name, exc in found.missing.items()} == {"films": (422, "FLOW_DISABLED")}
    assert found.need("agent") == CLAUDE
    with pytest.raises(Problem) as nobody:
        found.need("films")
    assert nobody.value is found.missing["films"]


def test_nothing_is_there(store, monkeypatch, agent_draws):  # noqa: F811
    installed(monkeypatch)
    found = who(Outside(store))
    assert (found.agent, found.answers, found.reviews, found.draws, found.films) == (None,) * 5
    assert {name: exc.code for name, exc in found.missing.items()} == {
        "agent": "NO_AGENT_CLI", "answers": "NO_AGENT_CLI", "reviews": "NO_AGENT_CLI", "draws": "IMAGE_GEN_NOT_CONFIGURED", "films": "FLOW_DISABLED"}


def test_the_program_the_person_named_or_an_error(store, monkeypatch):  # noqa: F811
    installed(monkeypatch, "claude", "gemini", "cursor")
    assert who(Outside(store, program="gemini")).agent == GEMINI
    found = who(Outside(store, program="codex"))
    assert found.agent is None and "Codex CLI" in str(found.missing["agent"]) and found.missing["answers"].code == "NO_AGENT_CLI"
    assert who(Outside(store, program="cursor")).missing["agent"].code == "AGENT_CLI_UNRESTRICTED"
    agent_cli.save_cli_settings(store, preferred_cli="gemini")
    assert who(Outside(store)).agent == GEMINI
    installed(monkeypatch, "claude")
    found, listed = who(Outside(store)), agent_cli.list_cli_capabilities(store)
    assert found.agent is found.answers is None and "Gemini CLI" in str(found.missing["agent"])
    assert (listed["available"], listed["activeCli"], listed["preferredCli"]) == (False, None, "gemini")
    assert who(Outside(store, program="claude")).agent == CLAUDE


def test_a_dialogue_channel_answers_and_reviews_until_there_is_one_for_pictures(store, monkeypatch):  # noqa: F811
    installed(monkeypatch, "claude")
    talks = channel(store, "talks", protocol="gemini")
    found = who(Outside(store))
    assert (found.agent, found.answers, found.reviews) == (CLAUDE, talks, talks)
    looks = channel(store, "looks", capability="multimodal")
    found = who(Outside(store, program="claude"))
    assert (found.answers, found.reviews) == (talks, looks)


def test_a_program_answers_and_reviews_with_the_model_the_app_asks_it_for(store, monkeypatch):  # noqa: F811
    monkeypatch.setenv("ASSET_STUDIO_AGY_MODEL", "large")
    for ready, model in (("antigravity", "large"), ("gemini", "")):
        installed(monkeypatch, ready)
        found = who(Outside(store))
        assert (found.agent.model, found.answers.model, found.reviews.model) == ("", model, model)


def test_switched_off_nobody_is_asked_but_programs_still_work(store, monkeypatch):  # noqa: F811
    installed(monkeypatch, "claude")
    channel(store, "talks")
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    found = who(Outside(store))
    assert found.agent == CLAUDE and found.answers is found.reviews is None
    assert found.missing["answers"].code == found.missing["reviews"].code == "AI_OFFLINE"


@pytest.mark.parametrize("ready, named, reviewer", [
    (("claude", "codex"), None, CODEX), (("claude",), None, CLAUDE), (("claude", "codex"), "claude", CLAUDE), (("claude", "cursor"), None, CLAUDE)])
def test_nobody_reviews_their_own_work_in_a_run(store, runs, monkeypatch, ready, named, reviewer):  # noqa: F811
    installed(monkeypatch, *ready)
    found = in_a_step(runs, lambda: who(gates.context()), **({"cli": named} if named else {}))
    assert (found.agent, found.answers, found.reviews) == (CLAUDE, CLAUDE, reviewer)


def test_who_draws(store, monkeypatch, agent_draws):  # noqa: F811
    installed(monkeypatch, "claude", "codex", "cursor")
    assert who(Outside(store, program="codex")).draws == CODEX and who(Outside(store)).draws == CLAUDE
    assert media.image_route(store) == media.image_route(store, cli="codex") == "agent"
    refused = who(Outside(store, program="cursor"))
    assert refused.draws is None and refused.missing["draws"].code == "IMAGE_GEN_NOT_CONFIGURED", "it may not run without the person's word"
    paints = channel(store, "paints", protocol="openai_image", capability="image", model="painter")
    assert who(Outside(store, program="codex")).draws == paints == who(Outside(store)).draws
    assert media.image_route(store) == "image_channel"
    Records(store).put_setting(KEY, {"imageSource": "gone", "videoSource": "google_flow"})
    found = who(Outside(store, program="codex"))
    assert found.draws is None and found.missing["draws"].code == "MEDIA_SOURCE", "nobody else in place of the chosen one"
    assert found.films == Helper("channel", "google_flow", "Google Flow", "veo-3.1-lite")


def test_who_works_on_a_website(store, monkeypatch):  # noqa: F811
    installed(monkeypatch, "gemini")
    found = who(Outside(store), scope="website")
    assert found.agent is None and found.missing["agent"].code == "AGENT_CLI_NOT_FOR_WEBSITES"
    assert found.answers == GEMINI == who(Outside(store)).agent
    installed(monkeypatch, "gemini", "codex")
    assert who(Outside(store, program="codex"), scope="website").agent == CODEX
    with pytest.raises(ValueError, match="no such scope: sites"):
        who(Outside(store), scope="sites")
