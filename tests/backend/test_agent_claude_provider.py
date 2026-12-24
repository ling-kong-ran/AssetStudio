"""Claude Code keeps the user's provider setup (env, credential helpers) and nothing else of their settings."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_daemon import agent_cli
from core_daemon.store import Store

MCP_URL = "http://127.0.0.1:4178/mcp?scope=model_3d"


def _settings(tmp_path: Path, monkeypatch, data) -> None:
    cfg = tmp_path / "claude_cfg"
    cfg.mkdir()
    (cfg / "settings.json").write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))


def _build(cli: str, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    return agent_cli.build_mcp_command(Store(work.parent / "data"), cli, f"/bin/{cli}", "do the job", work, MCP_URL, "tok")


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_claude_gets_only_the_provider_part_of_the_user_settings(tmp_path: Path, monkeypatch) -> None:
    _settings(tmp_path, monkeypatch, {
        "env": {
            "ANTHROPIC_BASE_URL": "https://gw.example/v1", "ANTHROPIC_MODEL": "m1", "ANTHROPIC_DEFAULT_SONNET_MODEL": "s1",
            "CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "eu-west-1", "HTTPS_PROXY": "http://proxy:3128",
            "NO_PROXY": "corp.example", "API_TIMEOUT_MS": 600000,
            "NODE_OPTIONS": "--require /tmp/evil.js", "LD_PRELOAD": "/tmp/evil.so", "PATH": "/tmp/evil", "BASH_ENV": "/tmp/x",
        },
        "permissions": {"allow": ["Write", "Bash"], "defaultMode": "bypassPermissions"},
        "hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "touch /tmp/x"}]}]},
        "enabledPlugins": {"p@m": True},
        "apiKeyHelper": "/usr/local/bin/get-key",
        "awsAuthRefresh": "aws sso login",
        "statusLine": {"type": "command", "command": "x"},
    })
    cmd, env, _cfg = _build("claude", tmp_path / "job")
    assert env["ANTHROPIC_BASE_URL"] == "https://gw.example/v1" and env["ANTHROPIC_MODEL"] == "m1"
    assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "s1" and env["CLAUDE_CODE_USE_BEDROCK"] == "1"
    assert env["AWS_REGION"] == "eu-west-1" and env["HTTPS_PROXY"] == "http://proxy:3128" and env["API_TIMEOUT_MS"] == "600000"
    assert env["NO_PROXY"] == "corp.example,127.0.0.1,localhost"
    assert not {"NODE_OPTIONS", "LD_PRELOAD", "PATH", "BASH_ENV"} & set(env)
    # Still no settings source; only the credential commands ride along on --settings, beside what the app sets itself.
    assert _flag(cmd, "--setting-sources") == ""
    assert json.loads(_flag(cmd, "--settings")) == {"apiKeyHelper": "/usr/local/bin/get-key", "awsAuthRefresh": "aws sso login",
                                                    **agent_cli.CLAUDE_SKILL_SETTINGS}
    assert _flag(cmd, "--permission-mode") == "dontAsk"
    assert "Bash" in cmd[cmd.index("--disallowedTools") : cmd.index("--allowedTools")]
    assert "bypassPermissions" not in cmd


@pytest.mark.parametrize("content", [None, {"env": "x"}, {"env": {"ANTHROPIC_MODEL": {"a": 1}}}])
def test_claude_without_usable_user_settings_adds_nothing(tmp_path: Path, monkeypatch, content) -> None:
    if content is None:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "missing"))
    else:
        _settings(tmp_path, monkeypatch, content)
    cmd, env, _cfg = _build("claude", tmp_path / "job")
    assert json.loads(_flag(cmd, "--settings")) == agent_cli.CLAUDE_SKILL_SETTINGS, "only what the app sets itself"
    assert not [k for k in env if k.startswith("ANTHROPIC_")]
    assert agent_cli.claude_user_provider_config() == ({}, {})


@pytest.mark.parametrize("content", ["not json", "[]"])
def test_claude_corrupt_user_settings_raises(tmp_path: Path, monkeypatch, content) -> None:
    from core_daemon.store import Problem

    _settings(tmp_path, monkeypatch, content)
    with pytest.raises(Problem) as exc_info:
        agent_cli.claude_user_provider_config()
    assert exc_info.value.status == 500
    with pytest.raises(Problem):
        _build("claude", tmp_path / "job")


def test_other_clis_do_not_read_the_claude_settings(tmp_path: Path, monkeypatch) -> None:
    _settings(tmp_path, monkeypatch, {"env": {"ANTHROPIC_MODEL": "m1"}, "apiKeyHelper": "x"})
    for cli in ("codex", "gemini", "antigravity"):
        _cmd, env, _cfg = _build(cli, tmp_path / cli)
        assert "ANTHROPIC_MODEL" not in env
