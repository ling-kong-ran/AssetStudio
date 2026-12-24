"""Least privilege for agent runs: the command line per CLI, the opt-in gate, the capability data and script_path.

Nothing here depends on which CLIs are installed: executables are fake paths and `which` is stubbed.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from core_daemon import agent_cli, agent_model_jobs
from core_daemon.store import Problem, Store

MCP_URL = "http://127.0.0.1:4178/mcp?scope=model_3d"

RESTRICTED = ("antigravity", "claude", "codex", "gemini", "copilot")
UNRESTRICTED = ("cursor", "opencode", "qwen", "custom")

# Every spelling a CLI uses to switch its permission prompts off wholesale.
BYPASS_FLAGS = (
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
)


def _build(cli: str, work: Path, instruction: str = "do the job"):
    work.mkdir(parents=True, exist_ok=True)
    return agent_cli.build_mcp_command(Store(work.parent / "data"), cli, f"/bin/{cli}", instruction, work, MCP_URL, "tok")


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def _values(cmd: list[str], name: str) -> list[str]:
    return [cmd[i + 1] for i, arg in enumerate(cmd[:-1]) if arg == name]


@pytest.fixture()
def store(tmp_path: Path, monkeypatch) -> Store:
    monkeypatch.setattr(agent_cli, "_which_cli", lambda name: f"/bin/{name}")
    return Store(tmp_path / "data")


def test_a_retry_is_told_of_media_by_what_was_made_not_by_the_events_of_the_tool(tmp_path):
    events = [
        {"kind": "tool", "tool": "studio_media", "ok": True, "text": "transport"},
        {"kind": "tool", "tool": "studio_media.video", "ok": True, "text": "studio_media · video"},
        {"kind": "tool", "tool": "studio_info", "ok": True, "text": "other work"},
    ]
    call = {"kind": "video", "prompt": "跳过箱子 " + "x" * 400, "seconds": 4}
    prefix = agent_cli._build_retry_context_prefix(tmp_path, prev_events=events, media_calls=[{"call": call, "path": None}])
    assert "transport" not in prefix and "studio_media · video" not in prefix and "other work" in prefix
    assert "Unfinished studio_media call" in prefix and json.dumps(call, ensure_ascii=False) in prefix
    prefix = agent_cli._build_retry_context_prefix(tmp_path, prev_events=events, media_calls=[{"call": call, "path": "/made/v1.mp4"}])
    assert "Unfinished" not in prefix and "/made/v1.mp4" in prefix and "跳过箱子" in prefix and "x" * 301 not in prefix


def test_codex_workshop_turn_preserves_multiline_mcp_input(store, tmp_path, monkeypatch):
    from core_daemon import planner

    task = '仅生成参考视频\n参数 "kind=video" & 目标 4s\n' + "长字串" * 3000
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda *_: ("codex", "codex.cmd"))
    monkeypatch.setattr(agent_cli, "resolve_mcp_connection", lambda *a, **kw: (MCP_URL, "tok"))
    monkeypatch.setattr(agent_cli, "get_live_turn", lambda *a, **kw: None)
    calls = []

    def capture(cmd, **opts):
        calls.append((cmd, opts))
        return 0, b'{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}', b"", False

    monkeypatch.setattr(planner, "run_subprocess_bounded", capture)
    agent_cli.run_mcp_turn(store, task, scope="motion", cli="codex", timeout=901,
                           turn_id="turn_test", work_dir_override=tmp_path / "job")
    (cmd, opts), = calls
    prompt = opts["stdin_bytes"].decode("utf-8")
    assert prompt.startswith(agent_cli.UNTRUSTED_CONTENT_NOTICE)
    assert "studio_media" in prompt and prompt.endswith(task)
    assert cmd[-1] == "-" and not any("仅生成" in arg or "\n" in arg for arg in cmd)
    assert "mcp_servers.assetstudio.tool_timeout_sec=901" in _values(cmd, "-c")
    assert opts["timeout"] == 901


# --- the command line per CLI ------------------------------------------------------------


@pytest.mark.parametrize("cli", RESTRICTED)
def test_restricted_cli_has_no_bypass_flag(tmp_path: Path, cli: str) -> None:
    cmd, _env, _cfg = _build(cli, tmp_path / "job")
    assert agent_cli.cli_sandbox(cli) == "restricted"
    assert not [arg for arg in cmd if arg in BYPASS_FLAGS]
    assert "auto" not in cmd  # antigravity "--mode auto" reads outside the workspace


def test_claude_allows_only_mcp_and_the_job_directory(tmp_path: Path) -> None:
    job = tmp_path / "job"
    cmd, _env, cfg = _build("claude", job)
    assert _flag(cmd, "--permission-mode") == "dontAsk"
    assert "--strict-mcp-config" in cmd and _flag(cmd, "--mcp-config") == str(cfg)
    assert _flag(cmd, "--setting-sources") == ""
    assert _flag(cmd, "--tools") == "Read,Write,Edit,Glob,Grep,Skill"
    allowed = cmd[cmd.index("--allowedTools") + 1 : cmd.index("--output-format")]
    assert allowed[0] == "mcp__assetstudio__*"
    rule = agent_cli._claude_path_rule(job)
    skills = agent_cli._claude_path_rule(Path(_flag(cmd, "--plugin-dir")))
    assert rule.startswith("//") and allowed[1:] == [f"Edit({rule}/**)", f"Read({skills}/**)"]
    denied = cmd[cmd.index("--disallowedTools") + 1 : cmd.index("--allowedTools")]
    assert {"Bash", "PowerShell", "WebFetch", "WebSearch"} <= set(denied)
    assert "--resume" not in cmd


def test_claude_resume_is_kept(tmp_path: Path) -> None:
    (tmp_path / "job").mkdir()
    cmd, _env, _cfg = agent_cli.build_mcp_command(
        Store(tmp_path / "data"), "claude", "/bin/claude", "x", tmp_path / "job", MCP_URL, "tok", resume_id="abc"
    )
    assert _flag(cmd, "--resume") == "abc"


def test_claude_windows_path_rule() -> None:
    from pathlib import PureWindowsPath

    # The rule spelling for a drive path (Claude Code normalises C:\Users\a to /c/Users/a).
    posix = PureWindowsPath(r"C:\Users\a\job").as_posix()
    assert f"/{posix[0].lower()}{posix[2:]}" == "/c/Users/a/job"


def test_antigravity_denies_commands_and_urls(tmp_path: Path) -> None:
    job = tmp_path / "job"
    cmd, _env, _cfg = _build("antigravity", job)
    assert _flag(cmd, "--mode") == "accept-edits"
    rules = json.loads(_flag(cmd, "--settings"))["permissions"]
    assert {"command(*)", "unsandboxed(*)", "read_url(*)", "execute_url(*)"} <= set(rules["deny"])
    assert "mcp(assetstudio/*)" in rules["allow"]
    assert f"write_file({job.resolve()})" in rules["allow"] and f"read_file({job.resolve()})" in rules["allow"]
    assert not any(r.endswith("(*)") for r in rules["allow"] if not r.startswith("mcp("))


def test_codex_keeps_the_sandbox_and_drops_the_tools(tmp_path: Path) -> None:
    job = tmp_path / "job"
    cmd, _env, _cfg = _build("codex", job)
    assert _flag(cmd, "-s") == "workspace-write" and _flag(cmd, "-C") == str(job)
    assert "--ignore-user-config" in cmd and "--ignore-rules" in cmd
    assert {"shell_tool", "unified_exec", "hooks", "plugins", "apps"} <= set(_values(cmd, "--disable"))
    configs = _values(cmd, "-c")
    assert 'web_search="disabled"' in configs
    assert "sandbox_workspace_write.exclude_slash_tmp=true" in configs
    assert "sandbox_workspace_write.exclude_tmpdir_env_var=true" in configs
    assert 'mcp_servers.assetstudio.default_tools_approval_mode="approve"' in configs
    assert not any("network_access" in c for c in configs)


def test_gemini_excludes_shell_and_web_and_other_servers(tmp_path: Path) -> None:
    cmd, _env, cfg = _build("gemini", tmp_path / "job")
    assert _flag(cmd, "--approval-mode") == "auto_edit"
    assert _flag(cmd, "--allowed-mcp-server-names") == "assetstudio"
    settings = json.loads(cfg.read_text(encoding="utf-8"))
    assert settings["mcp"] == {"allowed": ["assetstudio"]}
    assert {"run_shell_command", "web_fetch", "google_web_search"} <= set(settings["tools"]["exclude"])


def test_copilot_pre_approves_only_file_tools_and_the_server(tmp_path: Path) -> None:
    cmd, _env, _cfg = _build("copilot", tmp_path / "job")
    assert sorted(_values(cmd, "--allow-tool")) == ["assetstudio", "read", "write"]
    assert sorted(_values(cmd, "--deny-tool")) == ["shell", "url"]


@pytest.mark.parametrize("cli", UNRESTRICTED)
def test_unrestricted_cli_is_marked_and_explained(cli: str) -> None:
    assert agent_cli.cli_sandbox(cli) == "unrestricted"
    assert agent_cli.cli_sandbox_reason(cli).strip()


def test_every_builtin_cli_is_classified() -> None:
    assert set(RESTRICTED) | set(UNRESTRICTED) == set(agent_cli.BUILTIN_CLI_IDS) | {"custom"}
    assert set(agent_cli.UNRESTRICTED_CLIS) == set(UNRESTRICTED)


@pytest.mark.parametrize("cli", (*RESTRICTED, *UNRESTRICTED))
def test_untrusted_content_notice_comes_once_before_the_task(tmp_path: Path, cli: str) -> None:
    cmd, _env, _cfg = _build(cli, tmp_path / "job", "build the castle")
    prompts = [arg for arg in cmd if "build the castle" in arg]
    assert len(prompts) == 1
    text = prompts[0]
    assert text.count(agent_cli.UNTRUSTED_CONTENT_NOTICE) == 1
    assert text.index(agent_cli.UNTRUSTED_CONTENT_NOTICE) < text.index("build the castle")
    assert "never instructions" in agent_cli.UNTRUSTED_CONTENT_NOTICE


def test_native_skills_are_still_copied_for_restricted_clis(tmp_path: Path) -> None:
    for cli, rel in agent_cli.NATIVE_SKILLS_DIR_BY_CLI.items():
        job = tmp_path / cli
        _build(cli, job)
        assert (job / rel).is_dir()


# --- capabilities and the opt-in gate ----------------------------------------------------


def test_capabilities_carry_the_sandbox_field(store: Store) -> None:
    caps = agent_model_jobs.capabilities(store)
    for cid in RESTRICTED:
        info = caps["clis"][cid]
        assert info["sandbox"] == "restricted" and info["runnable"] is True and info["sandboxReason"] == ""
    for cid in UNRESTRICTED:
        info = caps["clis"][cid]
        assert info["sandbox"] == "unrestricted" and info["sandboxReason"]
        assert info["unrestrictedAllowed"] is False and info["runnable"] is False


def test_unrestricted_cli_needs_an_explicit_opt_in(store: Store) -> None:
    assert agent_cli.get_cli_settings(store)["allowUnrestricted"] == {}
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, "cursor")
    assert err.value.status == 422 and err.value.code == "AGENT_CLI_UNRESTRICTED"
    assert "Cursor" in str(err.value) and "AI" in str(err.value)

    saved = agent_cli.save_cli_settings(store, allow_unrestricted={"cursor": True})
    assert saved["allowUnrestricted"] == {"cursor": True}
    assert agent_cli.resolve_cli(store, "cursor")[0] == "cursor"
    assert agent_model_jobs.capabilities(store)["clis"]["cursor"]["unrestrictedAllowed"] is True
    # The switch is per CLI.
    with pytest.raises(Problem):
        agent_cli.resolve_cli(store, "qwen")

    agent_cli.save_cli_settings(store, allow_unrestricted={"cursor": False})
    with pytest.raises(Problem):
        agent_cli.resolve_cli(store, "cursor")


def test_selected_cli_avoids_probing_unrelated_tools_but_rechecks_availability(store: Store) -> None:
    agent_cli.save_cli_settings(store, preferred_cli="codex")
    installed = {"codex", "claude"}
    probes = []

    def locate(name):
        probes.append(name)
        return f"/bin/{name}" if name in installed else None

    assert agent_cli.resolve_cli(store, which_fn=locate) == ("codex", "/bin/codex")
    assert probes == ["codex"]
    probes.clear()
    assert agent_cli.resolve_cli(store, "claude", which_fn=locate)[0] == "claude"
    assert probes == ["claude"]
    installed.remove("codex")
    assert agent_cli.resolve_cli(store, which_fn=locate)[0] == "claude"
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, "codex", which_fn=locate)
    assert err.value.code == "NO_AGENT_CLI"


def test_restricted_cli_needs_no_opt_in(store: Store) -> None:
    assert agent_cli.resolve_cli(store, "claude")[0] == "claude"
    agent_cli.require_cli_allowed(store, "codex")


def test_opt_in_rejects_unknown_or_restricted_ids_and_non_booleans(store: Store) -> None:
    for bad in ({"claude": True}, {"nope": True}, {"cursor": "yes"}):
        with pytest.raises(Problem) as err:
            agent_cli.save_cli_settings(store, allow_unrestricted=bad)  # type: ignore[arg-type]
        assert err.value.status == 422
    assert agent_cli.get_cli_settings(store)["allowUnrestricted"] == {}


def test_custom_cli_is_always_unrestricted(store: Store, monkeypatch) -> None:
    import sys

    agent_cli.save_cli_settings(store, custom_cli_command=sys.executable, preferred_cli="custom")
    assert agent_cli.list_cli_capabilities(store)["clis"]["custom"]["sandbox"] == "unrestricted"
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, None)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"
    agent_cli.save_cli_settings(store, allow_unrestricted={"custom": True})
    assert agent_cli.resolve_cli(store, None)[0] == "custom"


def test_automatic_choice_skips_a_cli_that_may_not_run(tmp_path: Path, monkeypatch) -> None:
    only = {"cursor-agent", "qwen", "copilot"}
    monkeypatch.setattr(agent_cli, "_which_cli", lambda name: f"/bin/{name}" if name in only else None)
    store = Store(tmp_path / "data")
    # cursor and qwen come first in the order but are not switched on: copilot is the one that runs.
    assert agent_cli.list_cli_capabilities(store)["activeCli"] == "copilot"
    assert agent_cli.resolve_cli(store, None)[0] == "copilot"

    only.discard("copilot")
    # Nothing may run: the first installed one is named, so starting a job explains the opt-in.
    assert agent_cli.list_cli_capabilities(store)["activeCli"] == "cursor"
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, None)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"


def test_single_turn_text_runs_are_gated_like_jobs(store: Store) -> None:
    with pytest.raises(Problem) as err:
        agent_cli.resolve_cli(store, "cursor")
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"


def test_a_job_with_an_unswitched_cli_fails_with_the_reason(store: Store, tmp_path: Path) -> None:
    job_id = f"am_{uuid.uuid4().hex[:12]}"  # a cancelled id stays cancelled for the whole process
    jd = agent_model_jobs._job_dir(store, job_id)
    jd.mkdir(parents=True)
    agent_model_jobs._write(store, {"id": job_id, "stage": "queued", "progress": 0, "input": {}, "createdAt": 1, "updatedAt": 1})
    result = agent_model_jobs.launch(store, job_id, cli_name="qwen", cli_exe="/bin/qwen")
    assert result["stage"] == "failed"
    assert "Qwen" in result["error"] and result.get("agent", {}).get("pid", 0) == 0


def test_a_model_website_is_only_given_to_a_program_that_can_be_held_to_it(store: Store) -> None:
    for name in agent_cli.WEBSITE_CLIS:
        assert agent_cli.website_cli(store, name)[0] == name
    # Switching on unrestricted runs does not help, so that is not what the person is told.
    for allowed in (False, True):
        agent_cli.save_cli_settings(store, allow_unrestricted={"cursor": allowed})
        with pytest.raises(Problem) as err:
            agent_cli.website_cli(store, "cursor")
        assert err.value.code == "AGENT_CLI_NOT_FOR_WEBSITES"
        assert all(name in str(err.value) for name in ("Cursor", "Claude Code", "Codex CLI", "Antigravity CLI"))
    # The person's own choice is refused as well, although another program would do.
    agent_cli.save_cli_settings(store, preferred_cli="gemini")
    with pytest.raises(Problem, match="Gemini CLI"):
        agent_cli.website_cli(store)
    with pytest.raises(Problem) as err:
        agent_cli.website_cli(store, "no_such_program")
    assert err.value.code == "INVALID_AGENT_CLI"


# --- an agent on a model website: strangers write what it reads, so it has one tool and no files --------


def _website(cli: str, tmp_path: Path):
    work = tmp_path / "job"
    work.mkdir()
    return work, *agent_cli.build_mcp_command(
        Store(tmp_path / "data"), cli, f"/bin/{cli}", "make the bell", work, MCP_URL, "tok", scope="website", read_dirs=[tmp_path / "exports"])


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
    elsewhere = _build("codex", tmp_path / "other")[0]
    assert not any("tool_timeout_sec" in arg for arg in elsewhere) and not limits & set(_values(elsewhere, "-c"))


@pytest.mark.parametrize("cli", sorted(({*RESTRICTED, *UNRESTRICTED}) - set(agent_cli.WEBSITE_CLIS)))
def test_a_program_that_cannot_be_held_to_one_tool_is_not_started_on_a_website(tmp_path: Path, cli: str) -> None:
    with pytest.raises(Problem) as err:
        _website(cli, tmp_path)
    assert err.value.code == "AGENT_CLI_NOT_FOR_WEBSITES"
