import pytest

from core_daemon.ai import commands, programs


def test_model_menu_uses_cli_catalog_and_reports_empty_or_failed_lists(monkeypatch):
    from core_daemon.store import Problem

    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli: (cli, "program"))
    results = iter([(0, b"studio-model\tStudio model\nother\tOther model\n", b"", False),
                    (0, b"", b"", False), (1, b"", b"offline", False)])

    def probe(argv, **kwargs):
        assert argv == ["program", "models"]
        return next(results)

    monkeypatch.setattr(programs.run_program, "run", probe)
    assert programs.available_models(None, "antigravity") == [
        {"id": "studio-model", "label": "Studio model"}, {"id": "other", "label": "Other model"}]
    with pytest.raises(Problem):
        programs.available_models(None, "antigravity")
    with pytest.raises(Problem, match="offline"):
        programs.available_models(None, "antigravity")
    with pytest.raises(Problem):
        programs.available_models(None, "unknown")


@pytest.mark.parametrize("cli,expected", [
    ("antigravity", ["--effort", "low"]),
    ("claude", ["--effort", "low"]),
    ("codex", ["-c", 'model_reasoning_effort="low"']),
])
def test_node_model_and_effort_are_session_arguments_only(tmp_path, monkeypatch, cli, expected):
    monkeypatch.setattr(commands, "_agy_supports_sandbox", lambda _exe: True)
    monkeypatch.delenv("ASSET_STUDIO_AGY_MODEL", raising=False)
    assert programs.default_model(cli) is None
    args = (None, cli, "program", "instruction", tmp_path)
    for build in (lambda **kw: commands.build(*args, tools=None, **kw),
                  lambda **kw: commands.build_picture(*args, [], **kw)):
        default = build().argv
        assert "--model" not in default and "--effort" not in default
        assert not any("model_reasoning_effort=" in item for item in default)
        argv = build(model="project/model-2", effort="low").argv
        assert argv[argv.index("--model") + 1] == "project/model-2"
        assert any(argv[i:i+len(expected)] == expected for i in range(len(argv)))
        assert "--model" not in build(effort="low").argv
