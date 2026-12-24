"""Single-turn text runs: no tools beyond reading the attached image, and the same opt-in gate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_daemon import agent_cli
from core_daemon.ai import commands, programs
from core_daemon.store import Problem, Store

PNG = b"\x89PNG\r\n\x1a\n"
BYPASS = ("--dangerously-skip-permissions", "--allow-all-tools", "--allow-all", "--yolo", "--force", "-y",
          "bypassPermissions", "--dangerously-bypass-approvals-and-sandbox", "danger-full-access")


@pytest.fixture(autouse=True)
def _no_user_claude_settings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no_claude_config"))
    monkeypatch.setattr(commands, "_agy_supports_sandbox", lambda exe: False)


def _print(cli: str, tmp_path: Path, study: bool = False):
    work = tmp_path / f"w_{cli}"
    work.mkdir(exist_ok=True)
    if study:
        (work / "study.png").write_bytes(PNG)
    return commands.build(None, cli, f"/bin/{cli}", "say hi", work, tools=None), work


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


@pytest.mark.parametrize("cli", ("antigravity", "claude", "codex", "gemini", "copilot"))
@pytest.mark.parametrize("study", (False, True))
def test_restricted_cli_print_run_has_no_bypass(tmp_path: Path, cli: str, study: bool) -> None:
    made, _work = _print(cli, tmp_path, study)
    cmd = made.argv
    assert not [a for a in cmd if a in BYPASS]


def test_claude_text_run_has_no_tool_and_reading_stays_in_the_directory(tmp_path: Path) -> None:
    made, work = _print("claude", tmp_path)
    cmd, stdin = made.argv, made.stdin
    assert stdin == b"say hi"
    assert _flag(cmd, "--permission-mode") == "dontAsk" and _flag(cmd, "--setting-sources") == ""
    assert _flag(cmd, "--tools") == "" and "--strict-mcp-config" in cmd and "--allowedTools" not in cmd
    denied = cmd[cmd.index("--disallowedTools") + 1 :]
    assert {"Bash", "WebFetch", "WebSearch", "Write", "Edit"} <= set(denied)

    made, work = _print("claude", tmp_path, True)
    cmd = made.argv
    assert _flag(cmd, "--tools") == "Read"
    rule = commands._claude_path_rule(work)
    assert _flag(cmd, "--allowedTools") == f"Read({rule}/**)"  # a bare "Read" would read anywhere


def test_claude_text_run_keeps_the_provider(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "settings.json").write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gw.example"}, "apiKeyHelper": "k"}), encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))
    made, _work = _print("claude", tmp_path)
    cmd, env = made.argv, made.env
    assert env == {"ANTHROPIC_BASE_URL": "https://gw.example"}
    assert json.loads(_flag(cmd, "--settings")) == {"apiKeyHelper": "k"}


def test_codex_text_run_has_no_tools_and_the_prompt_is_not_taken_for_an_image(tmp_path: Path) -> None:
    made, work = _print("codex", tmp_path, True)
    cmd, stdin = made.argv, made.stdin
    assert _flag(cmd, "-s") == "read-only" and "--ignore-user-config" in cmd
    assert "shell_tool" in [cmd[i + 1] for i, a in enumerate(cmd) if a == "--disable"]
    assert 'web_search="disabled"' in cmd
    # `-i` takes a list: the prompt, which is read from stdin, has to come after `--`.
    assert cmd[-4:] == ["-i", str((work / "study.png").resolve()), "--", "-"] and stdin == b"say hi"


def test_antigravity_text_run_denies_everything_but_reading_the_directory(tmp_path: Path) -> None:
    made, work = _print("antigravity", tmp_path)
    cmd, stdin = made.argv, made.stdin
    assert _flag(cmd, "--mode") == "plan"
    rules = json.loads(_flag(cmd, "--settings"))["permissions"]
    assert rules["allow"] == [f"read_file({work.resolve()})"]
    assert {"command(*)", "write_file(*)", "read_url(*)", "mcp(*)"} <= set(rules["deny"])
    assert b"say hi" in stdin


def test_gemini_and_copilot_text_runs(tmp_path: Path) -> None:
    made, work = _print("gemini", tmp_path)
    cmd = made.argv
    settings = json.loads((work / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    assert {"run_shell_command", "web_fetch", "google_web_search", "write_file"} <= set(settings["tools"]["exclude"])
    assert "-y" not in cmd and "--approval-mode" not in cmd
    made, _work = _print("copilot", tmp_path)
    cmd = made.argv
    assert [cmd[i + 1] for i, a in enumerate(cmd) if a == "--deny-tool"] == ["shell", "url", "write"]
    assert "--allow-tool" not in cmd
    made, _work = _print("copilot", tmp_path, True)
    cmd = made.argv
    assert [cmd[i + 1] for i, a in enumerate(cmd) if a == "--allow-tool"] == ["read"]


# --- the gate covers single-turn runs too -----------------------------------------------------


@pytest.fixture()
def store(tmp_path: Path, monkeypatch) -> Store:
    monkeypatch.setattr(programs, "_which_cli", lambda name: f"/bin/{name}")
    return Store(tmp_path / "data")


@pytest.mark.parametrize("cli", ("opencode", "qwen", "cursor"))
def test_an_unrestricted_cli_cannot_run_a_text_job_until_switched_on(store: Store, cli: str) -> None:
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, cli)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"
    with pytest.raises(Problem) as err:
        agent_cli.invoke_json("{}", store=store, cli=cli)
    assert (err.value.status, err.value.code) == (503, "AGENT_CLI_UNRESTRICTED")
    agent_cli.save_cli_settings(store, allow_unrestricted={cli: True})
    assert agent_cli.resolve_cli(store, cli)[0] == cli


def test_custom_cli_text_run_is_gated(store: Store) -> None:
    import sys

    agent_cli.save_cli_settings(store, custom_cli_command=sys.executable, preferred_cli="custom")
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, None)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"
