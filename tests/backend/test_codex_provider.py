"""Only the selected Codex connection may cross the user-config isolation boundary."""
import os

import pytest

from core_daemon import agent_cli


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    return tmp_path / "config.toml"


@pytest.mark.parametrize("mode", ["mcp", "workflow", "print", "stdin"])
def test_selected_connection_only(config, tmp_path, mode):
    config.write_text("""
model = "from-config"
model_provider = "custom-2"
sandbox_mode = "danger-full-access"
[model_providers.other]
base_url = "https://other.invalid"
[model_providers.custom-2]
base_url = "http://127.0.0.1:8080/v1"
experimental_bearer_token = "dummy-secret"
wire_api = "responses"
supports_websockets = true
notify = ["unwanted"]
[mcp_servers.foreign]
command = "unwanted"
""", encoding="utf-8-sig")
    job = tmp_path / "job"
    job.mkdir()
    if mode in ("mcp", "workflow"):
        cmd, env, _ = agent_cli.build_mcp_command(
            "codex", "codex", "task", job, "http://localhost/mcp", "job-token",
            codex_model="pinned", workflow_stage="shape" if mode == "mcp" else "split",
        )
        assert cmd[cmd.index("--model") + 1] == "pinned"
        assert env["ASSETSTUDIO_MCP_TOKEN"] == "job-token"
        assert cmd[cmd.index("-s") + 1] == "workspace-write"
    else:
        prompt = "x" * (6000 if mode == "stdin" else 1)
        cmd, stdin, env, _ = agent_cli.build_print_command(
            "codex", "codex", prompt, job, model="other-cli-default",
        )
        assert (stdin is not None) == (mode == "stdin")
        assert cmd[cmd.index("--model") + 1] == "from-config"
        assert cmd[cmd.index("-s") + 1] == "read-only"
    assert "--ignore-user-config" in cmd and "--ignore-rules" in cmd
    assert 'model_provider="custom-2"' in cmd
    assert 'model_providers.custom-2.base_url="http://127.0.0.1:8080/v1"' in cmd
    assert 'model_providers.custom-2.wire_api="responses"' in cmd
    assert "model_providers.custom-2.supports_websockets=true" in cmd
    assert 'model_providers.custom-2.env_key="ASSETSTUDIO_CODEX_PROVIDER_KEY"' in cmd
    assert env["ASSETSTUDIO_CODEX_PROVIDER_KEY"] == "dummy-secret"
    assert os.getenv("ASSETSTUDIO_CODEX_PROVIDER_KEY") != "dummy-secret"
    for forbidden in ("other.invalid", "dummy-secret", "unwanted", "foreign", "danger-full-access"):
        assert forbidden not in " ".join(cmd)
    assert not list(job.iterdir())


def test_default_and_named_provider(config):
    assert agent_cli.codex_connection(None) == ([], {})
    config.write_text('model_provider = "openai"', encoding="utf-8")
    assert agent_cli.codex_connection(None) == (["-c", 'model_provider="openai"'], {})
    config.write_text("""
model_provider = "another"
[model_providers.another]
base_url = "https://example.invalid/v1"
env_key = "PROVIDER_API_KEY"
""", encoding="utf-8")
    args, env = agent_cli.codex_connection(None)
    assert 'model_providers.another.env_key="PROVIDER_API_KEY"' in args and not env


@pytest.mark.parametrize("field", [
    'base_url = "https://example.invalid/?token=private"',
    'base_url = "https://user:private@example.invalid"',
    'base_url = "https://example.invalid/v1"\nauth = { command = "unwanted" }',
    'base_url = "https://example.invalid/v1"\nenv_key = "ASSETSTUDIO_MCP_TOKEN"',
    'base_url = "https://example.invalid/v1"\nenv_key = "KEY"\nexperimental_bearer_token = "private"',
])
def test_unsupported_connection_fails_without_exposing_values(config, field):
    config.write_text('model_provider = "custom"\n[model_providers.custom]\n' + field, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        agent_cli.codex_connection(None)
    assert "private" not in str(exc.value)
