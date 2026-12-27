"""Least privilege for agent runs: the command line per CLI, what a run may read, the opt-in gate and the settings.

Nothing here depends on which CLIs are installed: executables are fake paths and `which` is stubbed.
"""
from __future__ import annotations

import json
import uuid
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import agent_files, ai, live_turns, run_program, single_asset_jobs
from core_daemon.ai import agent, api, commands, programs
from core_daemon.api import create_app
from core_daemon.store import Problem, Store
from limits_fixture import changed
from other_programs import MCP_URL, command

PNG = b"\x89PNG\r\n\x1a\n"

RESTRICTED = ("antigravity", "claude", "codex", "gemini", "copilot")
UNRESTRICTED = ("cursor", "opencode", "qwen", "custom")
ON_WEBSITES = ("claude", "codex", "antigravity")

# Every spelling a CLI uses to switch its permission prompts off wholesale.
BYPASS_FLAGS = {
    "--dangerously-skip-permissions",
    "--dangerously-bypass-approvals-and-sandbox",
    "--allow-all-tools",
    "--allow-all",
    "--allow-all-paths",
    "--allow-all-urls",
    "--yolo",
    "--force",
    "--approve-mcps",
    "-y",
    "bypassPermissions",
    "danger-full-access",
}


@pytest.fixture(autouse=True)
def _nothing_of_this_computer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no_claude_config"))
    monkeypatch.setitem(commands._AGY_SANDBOX_CACHE, "/bin/antigravity", False)


@pytest.fixture()
def store(tmp_path: Path, monkeypatch) -> Store:
    monkeypatch.setattr(programs, "_which_cli", lambda name: f"/bin/{name}")
    return Store(tmp_path / "data")


def _job(cli: str, work: Path, instruction: str = "do the job", **options):
    """A run with the app's tools: (command, environment, config file)."""
    return command(cli, work, instruction, store=Store(work.parent / "library"), **options)


def _text(cli: str, work: Path, *, picture: bool = False) -> commands.Command:
    """A single-turn text run, without the app's tools."""
    work.mkdir(parents=True, exist_ok=True)
    if picture:
        (work / "study.png").write_bytes(PNG)
    return commands.build(None, cli, f"/bin/{cli}", "say hi", work, tools=None)


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def _values(cmd: list[str], name: str) -> list[str]:
    return [cmd[i + 1] for i, arg in enumerate(cmd[:-1]) if arg == name]


# --- the command line per CLI ------------------------------------------------------------


@pytest.mark.parametrize("cli", RESTRICTED)
def test_restricted_cli_has_no_bypass_flag(tmp_path: Path, cli: str) -> None:
    for cmd in (_job(cli, tmp_path / "job")[0], _text(cli, tmp_path / "text").argv, _text(cli, tmp_path / "picture", picture=True).argv):
        assert not BYPASS_FLAGS & set(cmd)
        assert "auto" not in cmd  # antigravity "--mode auto" reads outside the workspace


@pytest.mark.parametrize("cli", (*RESTRICTED, *UNRESTRICTED))
def test_every_job_gets_the_tools_and_the_untrusted_content_notice_before_the_task(tmp_path: Path, cli: str) -> None:
    made = commands.build(Store(tmp_path / "library"), cli, f"/bin/{cli}", "build the castle", tmp_path, tools=(MCP_URL, "tok"))
    prompt, = [said for said in (*made.argv, (made.stdin or b"").decode()) if "build the castle" in said]
    assert prompt.count(commands.UNTRUSTED_CONTENT_NOTICE) == 1
    assert prompt.index(commands.UNTRUSTED_CONTENT_NOTICE) < prompt.index("build the castle")
    assert made.env["ASSETSTUDIO_MCP_URL"] == MCP_URL
    assert made.secret is None if cli == "codex" else made.secret.is_file()  # codex takes the server on its command line


LONG = "carve every rune of the gate\n" * 5000  # more than Windows takes on a command line, and Linux in one argument


@pytest.mark.parametrize("cli", (*RESTRICTED, *UNRESTRICTED))
def test_an_instruction_of_any_length_reaches_the_program(tmp_path: Path, subtests, cli: str) -> None:
    exe, store = f"/bin/{cli}", Store(tmp_path / "library")
    for run in ("job", "text", "picture"):
        work = tmp_path / run
        work.mkdir()
        with subtests.test(run):
            made = (commands.build_picture(None, cli, exe, LONG, work, []) if run == "picture" else
                    commands.build(store, cli, exe, LONG, work, tools=(MCP_URL, "tok") if run == "job" else None))
            assert len(subprocess.list2cmdline(made.argv)) < 32_767
            path = work.resolve() / agent_files.TASK_FILE
            if made.stdin is not None:
                said = made.stdin.decode()
                assert LONG in said or json.dumps(LONG)[1:-1] in said
                assert not path.exists()
            else:
                assert path.read_text(encoding="utf-8").endswith(LONG) and any(str(path) in word for word in made.argv)
                assert cli != "copilot" or "read" in _values(made.argv, "--allow-tool"), "it has to be allowed to open the file"


@pytest.mark.skipif(sys.platform != "win32", reason="npm installs .cmd files on Windows only")
@pytest.mark.parametrize("text", ("light the forge\nand ring the bell", LONG))
def test_a_program_installed_by_npm_gets_every_line(tmp_path: Path, text: str) -> None:
    """cmd.exe, which runs it, ends an argument at its first line break."""
    (tmp_path / "tell.py").write_text("import sys; print(sys.argv[2])", encoding="utf-8")
    shim = tmp_path / "gemini.cmd"
    shim.write_text(f'@"{sys.executable}" "%~dp0tell.py" %*\n', encoding="utf-8")
    made = commands.build(None, "gemini", str(shim), text, tmp_path, tools=None)
    told = subprocess.run(made.argv, capture_output=True, text=True, check=True).stdout
    assert str(made.told) in told and made.told.read_text(encoding="utf-8") == text


def test_antigravity_says_when_an_instruction_for_a_website_is_too_long(tmp_path: Path) -> None:
    """It may open no file there, so nothing can be handed over beside the command line."""
    with pytest.raises(Problem) as err:
        _job("antigravity", tmp_path / "job", LONG, scope="website")
    assert err.value.code == "AGENT_INSTRUCTION_TOO_LONG" and "Claude Code, Codex" in str(err.value)
    assert _job("claude", tmp_path / "other", LONG, scope="website")


def test_claude_allows_only_mcp_and_the_job_directory(tmp_path: Path) -> None:
    cmd, _env, cfg = _job("claude", tmp_path)
    assert _flag(cmd, "--permission-mode") == "dontAsk"
    assert "--strict-mcp-config" in cmd and _flag(cmd, "--mcp-config") == str(cfg)
    assert _flag(cmd, "--setting-sources") == ""
    assert _flag(cmd, "--tools") == "Read,Write,Edit,Glob,Grep,Skill"
    rule = commands._claude_path_rule(tmp_path)
    assert rule.startswith("//") and ":" not in rule  # a drive is spelled /c/
    skills = commands._claude_path_rule(Path(_flag(cmd, "--plugin-dir")))
    assert cmd[cmd.index("--allowedTools") + 1 : cmd.index("--output-format")] == [
        "mcp__assetstudio__*", f"Edit({rule}/**)", f"Read({skills}/**)"]
    denied = cmd[cmd.index("--disallowedTools") + 1 : cmd.index("--allowedTools")]
    assert {"Bash", "PowerShell", "WebFetch", "WebSearch"} <= set(denied)
    assert "--resume" not in cmd
    assert _flag(_job("claude", tmp_path, resume="abc")[0], "--resume") == "abc"


def test_claude_text_run_has_no_tool_and_reading_stays_in_the_directory(tmp_path: Path) -> None:
    made = _text("claude", tmp_path)
    cmd = made.argv
    assert made.stdin == b"say hi"
    assert _flag(cmd, "--permission-mode") == "dontAsk" and _flag(cmd, "--setting-sources") == ""
    assert _flag(cmd, "--tools") == "" and "--strict-mcp-config" in cmd and "--allowedTools" not in cmd
    denied = cmd[cmd.index("--disallowedTools") + 1 :]
    assert {"Bash", "WebFetch", "WebSearch", "Write", "Edit"} <= set(denied)

    cmd = _text("claude", tmp_path, picture=True).argv
    assert _flag(cmd, "--tools") == "Read"
    assert _flag(cmd, "--allowedTools") == f"Read({commands._claude_path_rule(tmp_path)}/**)"  # a bare "Read" would read anywhere


def test_antigravity_denies_commands_and_urls(tmp_path: Path) -> None:
    cmd, _env, cfg = _job("antigravity", tmp_path)
    assert _flag(cmd, "--mode") == "accept-edits"
    rules = json.loads(_flag(cmd, "--settings"))["permissions"]
    assert {"command(*)", "unsandboxed(*)", "read_url(*)", "execute_url(*)"} <= set(rules["deny"])
    job = tmp_path.resolve()
    assert {"mcp(assetstudio/*)", f"write_file({job})", f"read_file({job})"} <= set(rules["allow"])
    assert not any(r.endswith("(*)") for r in rules["allow"] if not r.startswith("mcp("))
    assert cfg.relative_to(tmp_path).as_posix() == ".agents/mcp_config.json"
    server = json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]["assetstudio"]
    assert server == {"serverUrl": MCP_URL, "headers": {"Authorization": "Bearer tok"}}


def test_antigravity_gets_the_system_temp_directory_denied_unless_the_job_lives_in_it(tmp_path: Path, monkeypatch) -> None:
    system = tmp_path / "systmp"
    system.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(system))
    rules = {f"read_file({system.resolve()})", f"write_file({system.resolve()})"}
    for job, denied in ((tmp_path / "data" / "job", rules), (system / "job", set())):
        deny = json.loads(_flag(_job("antigravity", job)[0], "--settings"))["permissions"]["deny"]
        assert rules & set(deny) == denied, job


def test_antigravity_text_run_denies_everything_but_reading_the_directory(tmp_path: Path) -> None:
    made = _text("antigravity", tmp_path)
    cmd = made.argv
    assert _flag(cmd, "--mode") == "plan"
    rules = json.loads(_flag(cmd, "--settings"))["permissions"]
    assert rules["allow"] == [f"read_file({tmp_path.resolve()})"]
    assert {"command(*)", "write_file(*)", "read_url(*)", "mcp(*)"} <= set(rules["deny"])
    assert b"say hi" in made.stdin


@pytest.mark.parametrize("failure", (OSError("spawn denied"), subprocess.TimeoutExpired("agy", 10)), ids=("spawn", "timeout"))
def test_a_sandbox_probe_that_fails_does_not_count_as_an_answer(tmp_path: Path, monkeypatch, failure: Exception) -> None:
    def run(*_args, **_options):
        raise failure

    monkeypatch.setattr(commands.subprocess, "run", run)
    with pytest.raises(type(failure)):
        commands.build(None, "antigravity", "/nonexistent/agy", "say hi", tmp_path, tools=None)


def test_codex_keeps_the_sandbox_and_drops_the_tools(tmp_path: Path) -> None:
    cmd = _job("codex", tmp_path)[0]
    assert _flag(cmd, "-s") == "workspace-write" and _flag(cmd, "-C") == str(tmp_path)
    assert "--ignore-user-config" in cmd and "--ignore-rules" in cmd
    assert {"shell_tool", "unified_exec", "hooks", "plugins", "apps"} <= set(_values(cmd, "--disable"))
    configs = _values(cmd, "-c")
    assert {
        'web_search="disabled"',
        "sandbox_workspace_write.exclude_slash_tmp=true",
        "sandbox_workspace_write.exclude_tmpdir_env_var=true",
        'mcp_servers.assetstudio.default_tools_approval_mode="approve"',
    } <= set(configs)
    assert not any("network_access" in c for c in configs)


def test_codex_text_run_has_no_tools_and_the_prompt_is_not_taken_for_an_image(tmp_path: Path) -> None:
    made = _text("codex", tmp_path, picture=True)
    cmd = made.argv
    assert _flag(cmd, "-s") == "read-only" and "--ignore-user-config" in cmd
    assert "shell_tool" in _values(cmd, "--disable") and 'web_search="disabled"' in cmd
    # `-i` takes a list: the `-` for the prompt on stdin has to come after `--`.
    assert cmd[-4:] == ["-i", str((tmp_path / "study.png").resolve()), "--", "-"] and made.stdin == b"say hi"


def test_gemini_excludes_shell_and_web_and_other_servers(tmp_path: Path) -> None:
    cmd, _env, cfg = _job("gemini", tmp_path / "job")
    assert _flag(cmd, "--approval-mode") == "auto_edit"
    assert _flag(cmd, "--allowed-mcp-server-names") == "assetstudio"
    settings = json.loads(cfg.read_text(encoding="utf-8"))
    assert settings["mcp"] == {"allowed": ["assetstudio"]}
    web_and_shell = {"run_shell_command", "web_fetch", "google_web_search"}
    assert web_and_shell <= set(settings["tools"]["exclude"])

    cmd = _text("gemini", tmp_path / "text").argv
    settings = json.loads((tmp_path / "text" / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    assert web_and_shell | {"write_file"} <= set(settings["tools"]["exclude"])
    assert "--approval-mode" not in cmd


def test_copilot_pre_approves_only_file_tools_and_the_server(tmp_path: Path) -> None:
    for run, allowed, denied in (
        (_job("copilot", tmp_path / "job")[0], ["assetstudio", "read", "write"], ["shell", "url"]),
        (_text("copilot", tmp_path / "text").argv, [], ["shell", "url", "write"]),
        (_text("copilot", tmp_path / "text", picture=True).argv, ["read"], ["shell", "url", "write"]),
    ):
        assert sorted(_values(run, "--allow-tool")) == allowed
        assert sorted(_values(run, "--deny-tool")) == denied


def test_the_export_folder_may_be_read_and_not_written(store: Store, tmp_path: Path) -> None:
    exports, = agent_files.read_dirs(store)
    assert exports == store.exports.resolve()
    for cli, flag in (("claude", "--add-dir"), ("gemini", "--include-directories"), ("copilot", "--add-dir")):
        assert _flag(_job(cli, tmp_path / "job", read_dirs=[exports])[0], flag) == str(exports), cli
        assert flag not in _job(cli, tmp_path / "job")[0], cli
    cmd = _job("claude", tmp_path / "job", read_dirs=[exports], native_skills=False)[0]
    allowed = cmd[cmd.index("--allowedTools") + 1 : cmd.index("--output-format")]
    rule = commands._claude_path_rule(tmp_path / "job")
    assert allowed == ["mcp__assetstudio__*", f"Edit({rule}/**)"]  # writes stay in the job directory
    allow = json.loads(_flag(_job("antigravity", tmp_path / "job", read_dirs=[exports])[0], "--settings"))["permissions"]["allow"]
    assert f"read_file({exports})" in allow and f"write_file({exports})" not in allow


# --- what a run keeps of the user's own Claude settings: the provider, nothing else ------


def _claude_settings(tmp_path: Path, monkeypatch, data) -> None:
    folder = tmp_path / "claude_cfg"
    folder.mkdir()
    (folder / "settings.json").write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(folder))


def test_claude_gets_only_the_provider_part_of_the_user_settings(tmp_path: Path, monkeypatch) -> None:
    provider = {
        "ANTHROPIC_BASE_URL": "https://gw.example/v1", "ANTHROPIC_MODEL": "m1", "ANTHROPIC_DEFAULT_SONNET_MODEL": "s1",
        "CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "eu-west-1", "HTTPS_PROXY": "http://proxy:3128",
    }
    fetching = {"apiKeyHelper": "/usr/local/bin/get-key", "awsAuthRefresh": "aws sso login"}
    _claude_settings(tmp_path, monkeypatch, {
        "env": {
            **provider, "NO_PROXY": "corp.example", "API_TIMEOUT_MS": 600000,
            "NODE_OPTIONS": "--require /tmp/evil.js", "LD_PRELOAD": "/tmp/evil.so", "PATH": "/tmp/evil", "BASH_ENV": "/tmp/x",
        },
        "permissions": {"allow": ["Write", "Bash"], "defaultMode": "bypassPermissions"},
        "hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "touch /tmp/x"}]}]},
        "enabledPlugins": {"p@m": True},
        **fetching,
        "statusLine": {"type": "command", "command": "x"},
    })
    text = _text("claude", tmp_path / "text")
    for (cmd, env), own in ((_job("claude", tmp_path / "job")[:2], commands.CLAUDE_SKILL_SETTINGS), ((text.argv, text.env), {})):
        assert provider.items() <= env.items() and env["API_TIMEOUT_MS"] == "600000"
        assert env["NO_PROXY"].startswith("corp.example")
        assert not {"NODE_OPTIONS", "LD_PRELOAD", "PATH", "BASH_ENV"} & set(env)
        # Still no settings source; only the credential commands ride along on --settings, beside what the app sets itself.
        assert _flag(cmd, "--setting-sources") == "" and json.loads(_flag(cmd, "--settings")) == {**fetching, **own}
        assert _flag(cmd, "--permission-mode") == "dontAsk" and "Bash" in cmd[cmd.index("--disallowedTools") :]
    assert _job("claude", tmp_path / "job")[1]["NO_PROXY"] == "corp.example,127.0.0.1,localhost"
    for cli in ("codex", "gemini", "antigravity"):
        assert "ANTHROPIC_MODEL" not in _job(cli, tmp_path / cli)[1], cli


@pytest.mark.parametrize("content", [None, {"env": "x"}, {"env": {"ANTHROPIC_MODEL": {"a": 1}}}], ids=["none", "no table", "no text"])
def test_claude_without_usable_user_settings_adds_nothing(tmp_path: Path, monkeypatch, content) -> None:
    if content is not None:
        _claude_settings(tmp_path, monkeypatch, content)
    cmd, env, _cfg = _job("claude", tmp_path / "job")
    assert json.loads(_flag(cmd, "--settings")) == commands.CLAUDE_SKILL_SETTINGS, "only what the app sets itself"
    assert not [k for k in env if k.startswith("ANTHROPIC_")]
    assert "--settings" not in _job("claude", tmp_path / "step", native_skills=False)[0]


@pytest.mark.parametrize("content", ["not json", "[]"])
def test_claude_corrupt_user_settings_raises(tmp_path: Path, monkeypatch, content) -> None:
    _claude_settings(tmp_path, monkeypatch, content)
    with pytest.raises(Problem) as err:
        _job("claude", tmp_path / "job")
    assert err.value.status == 500


# --- the opt-in gate and the settings ----------------------------------------------------


def test_every_cli_says_whether_it_can_be_restricted(store: Store) -> None:
    assert {*RESTRICTED, *UNRESTRICTED} == set(programs.PROGRAMS) and set(programs.UNRESTRICTED_CLIS) == set(UNRESTRICTED)
    clis = api.capabilities(store)["clis"]
    for cid in RESTRICTED:
        assert (clis[cid]["sandbox"], clis[cid]["runnable"], clis[cid]["sandboxReason"]) == ("restricted", True, ""), cid
    for cid in UNRESTRICTED:
        info = clis[cid]
        assert info["sandbox"] == "unrestricted" and info["sandboxReason"].strip(), cid
        assert info["unrestrictedAllowed"] is False and info["runnable"] is False, cid


@pytest.mark.parametrize("cli, label", [("cursor", "Cursor"), ("opencode", "OpenCode"), ("qwen", "Qwen")])
def test_unrestricted_cli_needs_an_explicit_opt_in(store: Store, cli: str, label: str) -> None:
    for restricted in RESTRICTED:
        assert programs.resolve_cli(store, restricted)[0] == restricted
    with pytest.raises(Problem) as err:
        programs.resolve_cli(store, cli)
    assert err.value.status == 422 and err.value.code == "AGENT_CLI_UNRESTRICTED"
    assert label in str(err.value) and "AI" in str(err.value)
    with pytest.raises(Problem) as err:  # a single-turn text run goes through the same gate
        ai.ask(ai.Outside(store, program=cli), "{}", dict)
    assert (err.value.status, err.value.code) == (422, "AGENT_CLI_UNRESTRICTED")

    saved = programs.save_cli_settings(store, allow_unrestricted={cli: True})
    assert saved["allowUnrestricted"] == {cli: True}  # the switch is per CLI
    assert programs.resolve_cli(store, cli)[0] == cli
    assert api.capabilities(store)["clis"][cli]["unrestrictedAllowed"] is True

    programs.save_cli_settings(store, allow_unrestricted={cli: False})
    with pytest.raises(Problem):
        programs.resolve_cli(store, cli)


def test_settings_reject_unknown_names_and_values(store: Store) -> None:
    for bad in (
        {"allow_unrestricted": {"claude": True}}, {"allow_unrestricted": {"nope": True}}, {"allow_unrestricted": {"cursor": "yes"}},
        {"preferred_cli": "agy"}, {"preferred_cli": "custom"}, {"custom_cli_args": '--prompt "unclosed'},
    ):
        with pytest.raises(Problem) as err:
            programs.save_cli_settings(store, **bad)
        assert err.value.status == 422, bad
    settings = programs.get_cli_settings(store)
    assert settings["allowUnrestricted"] == {} and settings["preferredCli"] == "auto"
    with pytest.raises(Problem) as err:
        programs.resolve_cli(store, "agy")
    assert err.value.status == 422 and err.value.code == "INVALID_AGENT_CLI"


def test_custom_cli_runs_the_saved_command_once_allowed(store: Store, tmp_path: Path) -> None:
    programs.save_cli_settings(
        store, preferred_cli="custom", custom_cli_name="My Custom Agent", custom_cli_command=sys.executable,
        custom_cli_args='-c "import sys; print(sys.argv)" --cfg {mcp_config} --url {mcp_url} --prompt {prompt}')
    with pytest.raises(Problem) as err:
        programs.resolve_cli(store, None)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"
    programs.save_cli_settings(store, allow_unrestricted={"custom": True})
    assert programs.resolve_cli(store, None)[0] == "custom"
    caps = programs.list_cli_capabilities(store)
    assert (caps["activeCli"], caps["activeCliLabel"]) == ("custom", "My Custom Agent") and caps["clis"]["custom"]["installed"]

    cmd, env, cfg = command("custom", tmp_path / "job", "build lantern", store=store)
    assert cfg.is_file() and str(cfg) in cmd and MCP_URL in cmd and cmd[-1].endswith("build lantern")
    assert env["ASSETSTUDIO_MCP_TOKEN"] == "tok"
    prompt = Path(env["ASSETSTUDIO_PROMPT_FILE"]).read_text(encoding="utf-8")
    assert prompt == f"{commands.UNTRUSTED_CONTENT_NOTICE}\n\nbuild lantern"


def test_selected_cli_avoids_probing_unrelated_tools_but_rechecks_availability(store: Store, monkeypatch) -> None:
    programs.save_cli_settings(store, preferred_cli="codex")
    installed = {"codex", "claude"}
    probes = []

    def locate(name):
        probes.append(name)
        return f"/bin/{name}" if name in installed else None

    monkeypatch.setattr(programs, "_which_cli", locate)
    assert programs.resolve_cli(store) == ("codex", "/bin/codex")
    assert probes == ["codex"]
    probes.clear()
    assert programs.resolve_cli(store, "claude")[0] == "claude"
    assert probes == ["claude"]
    installed.remove("codex")
    for asked in (None, "auto", "codex"):  # the person chose it, so nobody takes its place
        with pytest.raises(Problem, match="Codex CLI") as err:
            programs.resolve_cli(store, asked)
        assert err.value.code == "NO_AGENT_CLI"
    programs.save_cli_settings(store, preferred_cli="auto")
    assert programs.resolve_cli(store)[0] == "claude"


def test_automatic_choice_skips_a_cli_that_may_not_run(tmp_path: Path, monkeypatch) -> None:
    installed = {"agy", "cursor-agent", "qwen", "copilot"}
    monkeypatch.setattr(programs, "_which_cli", lambda name: f"/bin/{name}" if name in installed else None)
    store = Store(tmp_path / "data")
    caps = programs.list_cli_capabilities(store)
    assert (caps["activeCli"], caps["activeCliLabel"]) == ("antigravity", "Antigravity CLI")
    assert programs.resolve_cli(store, None) == ("antigravity", "/bin/agy")

    installed.discard("agy")
    # cursor and qwen come first in the order but are not switched on: copilot is the one that runs.
    assert programs.list_cli_capabilities(store)["activeCli"] == "copilot"
    assert programs.resolve_cli(store, None)[0] == "copilot"

    installed.discard("copilot")
    # Nothing may run: the first installed one is named, so starting a job explains the opt-in.
    assert programs.list_cli_capabilities(store)["activeCli"] == "cursor"
    with pytest.raises(Problem) as err:
        programs.resolve_cli(store, None)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"


def test_a_job_with_an_unswitched_cli_fails_with_the_reason(store: Store) -> None:
    job_id = f"am_{uuid.uuid4().hex[:12]}"  # a cancelled id stays cancelled for the whole process
    single_asset_jobs._job_dir(store, job_id).mkdir(parents=True)
    single_asset_jobs._write(store, {"id": job_id, "stage": "queued", "progress": 0, "input": {}, "createdAt": 1, "updatedAt": 1})
    result = single_asset_jobs.launch(store, job_id, cli_name="qwen")
    assert result["stage"] == "failed"
    assert "Qwen" in result["error"] and "agent" not in result, "nothing was started"


def test_the_settings_window_reads_and_saves_over_http(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(programs, "_which_cli", lambda name: None)
    client = TestClient(create_app(Store(tmp_path / "data"), "test-token"), headers={"Authorization": "Bearer test-token"})
    caps = client.get("/production/agent-model/capabilities").json()
    assert caps["ok"] is True and caps["available"] is False and caps["componentImageAvailable"] is False and caps["componentImageError"] is None
    saved = client.put("/production/agent-model/settings", json={"preferredCli": "codex", "customCliName": "Mine"})
    assert saved.status_code == 200
    assert (saved.json()["preferredCli"], saved.json()["customCliName"]) == ("codex", "Mine")


def test_an_agent_gets_only_the_key_of_its_own_provider(monkeypatch) -> None:
    keys = {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "TRIPO_API_KEY"}
    for key in keys:
        monkeypatch.setenv(key, "secret")
    for cli, own in (("claude", "ANTHROPIC_API_KEY"), ("codex", "OPENAI_API_KEY")):
        assert keys & set(programs.build_isolated_env(cli_name=cli)) == {own}, cli


# --- the instruction ---------------------------------------------------------------------


def test_a_retry_names_the_files_and_the_work_that_is_done(tmp_path: Path) -> None:
    (tmp_path / "draft_poses.json").write_text("{}", encoding="utf-8")
    events = [
        {"kind": "tool", "tool": "studio_media", "ok": True, "text": "transport"},
        {"kind": "tool", "tool": "studio_media.video", "ok": True, "text": "studio_media · video"},
        {"kind": "tool", "tool": "studio_info", "ok": True, "text": "other work"},
    ]
    # Media are told by what was made, not by the events of the tool.
    call = {"kind": "video", "prompt": "跳过箱子 " + "x" * 400, "seconds": 4}
    prefix = agent._what_was_done(tmp_path, {"events": events, "mediaCalls": [{"call": call, "path": None}]})
    assert "transport" not in prefix and "studio_media · video" not in prefix and "other work" in prefix and "draft_poses.json" in prefix
    assert "Unfinished studio_media call" in prefix and json.dumps(call, ensure_ascii=False) in prefix
    prefix = agent._what_was_done(tmp_path, {"events": events, "mediaCalls": [{"call": call, "path": "/made/v1.mp4"}]})
    assert "Unfinished" not in prefix and "/made/v1.mp4" in prefix and "跳过箱子" in prefix and "x" * 301 not in prefix


def test_codex_workshop_turn_preserves_multiline_mcp_input(store: Store, tmp_path: Path, monkeypatch) -> None:
    task = '仅生成参考视频\n参数 "kind=video" & 目标 4s\n' + "长字串" * 3000
    turn = live_turns.create(task, store=store, scope="motion", cli="codex")[0]["id"]
    calls = []

    def capture(cmd, **opts):
        calls.append((cmd, opts))
        return 0, b'{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}', b"", False

    monkeypatch.setattr(run_program, "run", capture)
    with changed(tmp_path, wait__agent=15):
        ai.run_agent(ai.Outside(store, program="codex"), task, scope="motion", native_skills=False, folder=tmp_path / "job", turn=turn)
    (cmd, opts), = calls
    prompt = opts["stdin_bytes"].decode("utf-8")
    assert prompt.startswith(commands.UNTRUSTED_CONTENT_NOTICE)
    assert "studio_media" in prompt and prompt.endswith(task)
    assert cmd[-1] == "-" and not any("仅生成" in arg or "\n" in arg for arg in cmd)
    assert "mcp_servers.assetstudio.tool_timeout_sec=900" in _values(cmd, "-c")
    assert opts["timeout"] == 900


# --- an agent on a model website: strangers write what it reads, so it has one tool and no files --------


def test_a_model_website_is_only_given_to_a_program_that_can_be_held_to_it(store: Store) -> None:
    for name in ON_WEBSITES:
        assert programs.website_cli(store, name)[0] == name
    # Switching on unrestricted runs does not help, so that is not what the person is told.
    for allowed in (False, True):
        programs.save_cli_settings(store, allow_unrestricted={"cursor": allowed})
        with pytest.raises(Problem) as err:
            programs.website_cli(store, "cursor")
        assert err.value.code == "AGENT_CLI_NOT_FOR_WEBSITES"
        assert all(name in str(err.value) for name in ("Cursor", "Claude Code", "Codex CLI", "Antigravity CLI"))
    # The person's own choice is refused as well, although another program would do.
    programs.save_cli_settings(store, preferred_cli="gemini")
    with pytest.raises(Problem, match="Gemini CLI"):
        programs.website_cli(store)
    with pytest.raises(Problem) as err:
        programs.website_cli(store, "no_such_program")
    assert err.value.code == "INVALID_AGENT_CLI"


def _website(cli: str, tmp_path: Path):
    work = tmp_path / "job"
    return work, *_job(cli, work, "make the bell", scope="website", read_dirs=[tmp_path / "exports"])


def test_claude_on_a_website_has_no_built_in_tool(tmp_path: Path) -> None:
    work, cmd, _env, _cfg = _website("claude", tmp_path)
    assert _flag(cmd, "--tools") == "" and _flag(cmd, "--permission-mode") == "dontAsk"
    assert cmd[cmd.index("--allowedTools") + 1 : cmd.index("--output-format")] == ["mcp__assetstudio__*"]
    assert not {"--add-dir", "--plugin-dir"} & set(cmd) and sorted(p.name for p in work.iterdir()) == ["mcp_config.json"]


def test_antigravity_on_a_website_may_not_touch_files(tmp_path: Path) -> None:
    work, cmd, _env, _cfg = _website("antigravity", tmp_path)
    rules = json.loads(_flag(cmd, "--settings"))["permissions"]
    assert rules["allow"] == ["mcp(assetstudio/*)"]
    assert {"read_file(*)", "write_file(*)", "command(*)", "unsandboxed(*)", "read_url(*)", "execute_url(*)"} == set(rules["deny"])
    assert [str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()] == [str(Path(".agents", "mcp_config.json"))]


def test_codex_on_a_website_cannot_write_and_waits_for_the_tool(tmp_path: Path) -> None:
    from core_daemon.website_task import TOOL_S, WAIT_S

    work, cmd, _env, _cfg = _website("codex", tmp_path)
    assert _flag(cmd, "-s") == "read-only" and not any("sandbox_workspace_write" in arg for arg in cmd)
    assert {"shell_tool", "unified_exec"} <= set(_values(cmd, "--disable")) and list(work.iterdir()) == []
    # Its own tools that need no command: pictures of this computer or drawn on the account, further agents, going on by itself.
    limits = {"features.view_image=false", "features.image_generation=false", "features.multi_agent=false", "agents.enabled=false",
              "features.goals=false", "features.sleep_tool=false"}
    assert limits <= set(_values(cmd, "-c"))
    assert f"mcp_servers.assetstudio.tool_timeout_sec={TOOL_S}" in _values(cmd, "-c") and TOOL_S > WAIT_S
    elsewhere = _job("codex", tmp_path / "other")[0]
    assert not any("tool_timeout_sec" in arg for arg in elsewhere) and not limits & set(_values(elsewhere, "-c"))


@pytest.mark.parametrize("cli", sorted(({*RESTRICTED, *UNRESTRICTED}) - set(ON_WEBSITES)))
def test_a_program_that_cannot_be_held_to_one_tool_is_not_started_on_a_website(tmp_path: Path, cli: str) -> None:
    with pytest.raises(Problem) as err:
        _website(cli, tmp_path)
    assert err.value.code == "AGENT_CLI_NOT_FOR_WEBSITES"
