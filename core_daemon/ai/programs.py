"""The agent programs a person can have on their computer: which there are and what each can do, which one is chosen and may run,
the environment it gets and the address of our tools."""
from __future__ import annotations

import json
import os
import re
import shutil
import tomllib
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .. import damaged_files, projects, run_program
from ..i18n import tr
from ..store import Problem, Store, read_token


@dataclass(frozen=True)
class Program:
    """What `commands` can start, and what it can do. `commands` holds the options of each."""

    label: str
    binaries: tuple[str, ...]
    # Its own API key; every other vendor's is taken out of its environment.
    keys: frozenset[str] = frozenset()
    # Why its session cannot be kept to our tools and its own folder. Such a program runs only after the person has allowed it
    # (settings key `allowUnrestricted`).
    unconfined: Callable[[], str] | None = None
    # It can be started with the page of a model website and nothing else: no files, no commands.
    websites: bool = False
    # Where it finds skills by itself, seen from the folder it starts in, as its own documentation says (docs/AGENT_SKILLS.md,
    # "Native skills in agent CLIs"). "" where nobody has verified a place. Claude Code gets them another way (skill_files.py).
    skills: str = ""
    # Optional isolated ACP stdio transport. Prompt capabilities are negotiated before sending any media.
    acp: tuple[str, ...] = ()
    # Session switches supported by the adapter. An empty tuple accepts a
    # provider-defined effort value. None means the adapter cannot select one.
    efforts: tuple[str, ...] | None = None
    # A read-only command returning tab-separated model IDs and display names.
    model_list: tuple[str, ...] = ()


OPENAI, ANTHROPIC, GOOGLE = {"OPENAI_API_KEY"}, {"ANTHROPIC_API_KEY"}, {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
DEEPSEEK, OPENROUTER, DASHSCOPE = {"DEEPSEEK_API_KEY"}, {"OPENROUTER_API_KEY"}, {"DASHSCOPE_API_KEY"}
OTHERS = {"MOONSHOT_API_KEY", "ZHIPU_API_KEY"}

# The only table of them. The order is the one in which `auto` looks for a program.
PROGRAMS: dict[str, Program] = {
    "antigravity": Program("Antigravity CLI", ("agy", "antigravity"), frozenset(GOOGLE), websites=True, skills=".agents/skills",
                           efforts=("none", "low", "medium", "high", "xhigh", "max"), model_list=("models",),
                           acp=("acp", "--sandbox", "--include-default-customizations=false", "--disable-telemetry")),
    "claude": Program("Claude Code", ("claude",), frozenset(ANTHROPIC), websites=True, efforts=("low", "medium", "high", "max")),
    "codex": Program("Codex CLI", ("codex",), frozenset(OPENAI), websites=True, skills=".agents/skills", efforts=()),
    "gemini": Program("Gemini CLI", ("gemini",), frozenset(GOOGLE), skills=".gemini/skills"),
    # Its documentation does not say where the command line looks for skills.
    "cursor": Program("Cursor Agent", ("cursor-agent", "agent"),
                      unconfined=lambda: tr("无人值守时只能用 --force 整体放行，无法限定只读写任务目录、也无法禁止命令执行")),
    "opencode": Program("OpenCode", ("opencode",), frozenset(OPENAI | ANTHROPIC | GOOGLE | OPENROUTER | DEEPSEEK), skills=".opencode/skills",
                        unconfined=lambda: tr("权限默认全部放行，无人值守时遇到需确认的操作如何处理没有文档说明，无法保证限制生效")),
    "qwen": Program("Qwen Code", ("qwen",), frozenset(DASHSCOPE | OPENAI), skills=".qwen/skills",
                    unconfined=lambda: tr("无人值守时只能用 -y 整体放行，文档没有说明如何单独限制命令执行和目录")),
    # It reads skills only in a git repository the person trusts, which the folder of a session is not.
    "copilot": Program("GitHub Copilot", ("copilot",)),
    # The command line the person has typed in the settings, with a name of their own.
    "custom": Program("", (), frozenset(OPENAI | ANTHROPIC | GOOGLE | DEEPSEEK | OPENROUTER | DASHSCOPE | OTHERS),
                      unconfined=lambda: tr("自定义命令行的行为无法预知，始终按无限制处理")),
}
VALID_CLIS: tuple[str, ...] = ("auto", *PROGRAMS)
UNRESTRICTED_CLIS: tuple[str, ...] = tuple(name for name, program in PROGRAMS.items() if program.unconfined)

# What a program does not get of the daemon's environment, apart from its own key.
_WITHHELD = frozenset({
    "PWD", "INIT_CWD", "AGY_WORKSPACE", "AGY_PROJECT_ROOT", "TRIPO_API_KEY", "MESHY_API_KEY",
    *OPENAI, *ANTHROPIC, *GOOGLE, *DEEPSEEK, *OPENROUTER, *DASHSCOPE, *OTHERS,
})


# ------------------------------------------------------------------------------------------------ settings


def split_custom_args(template: str) -> list[str]:
    if not template.strip():
        return []
    try:
        return run_program.words(template)
    except ValueError as exc:
        raise Problem(422, tr("自定义 Agent 参数格式无效（引号未闭合）：{exc}", exc=exc)) from exc


def _settings_path(store: Store) -> Path:
    return store.root / "agent_cli_settings.json"


def get_cli_settings(store: Store | None) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if store is not None:
        p = _settings_path(store)
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise Problem(500, tr("无法读取 Agent CLI 配置文件：{exc}", exc=exc)) from exc
            if not isinstance(loaded, dict):
                raise Problem(500, tr("Agent CLI 配置文件格式无效"))
            data = loaded
    pref = str(data.get("preferredCli") or "auto").strip().lower()
    if pref not in VALID_CLIS:
        pref = "auto"
    custom_name = str(data.get("customCliName") or "").strip()
    custom_cmd = str(data.get("customCliCommand") or "").strip()
    custom_args = str(data.get("customCliArgs") or "").strip()
    raw_allow = data.get("allowUnrestricted")
    allow = {
        cid: True
        for cid in UNRESTRICTED_CLIS
        if isinstance(raw_allow, dict) and raw_allow.get(cid) is True
    }
    return {
        "preferredCli": pref,
        "customCliName": custom_name,
        "customCliCommand": custom_cmd,
        "customCliArgs": custom_args,
        "allowUnrestricted": allow,
    }


def save_cli_settings(
    store: Store,
    *,
    preferred_cli: str | None = None,
    custom_cli_name: str | None = None,
    custom_cli_command: str | None = None,
    custom_cli_args: str | None = None,
    allow_unrestricted: dict[str, bool] | None = None,
) -> dict[str, Any]:
    cur = damaged_files.for_saving(store, _settings_path(store), lambda: get_cli_settings(store))
    if allow_unrestricted is not None:
        if not isinstance(allow_unrestricted, dict):
            raise Problem(422, tr("无限制运行的开关格式无效"))
        allow = dict(cur["allowUnrestricted"])
        for raw_id, flag in allow_unrestricted.items():
            cid = str(raw_id or "").strip().lower()
            if cid not in UNRESTRICTED_CLIS or not isinstance(flag, bool):
                raise Problem(422, tr("无限制运行的开关格式无效"))
            if flag:
                allow[cid] = True
            else:
                allow.pop(cid, None)
        cur["allowUnrestricted"] = allow
    if custom_cli_name is not None:
        name_val = str(custom_cli_name).strip()
        if "\x00" in name_val or "\n" in name_val or "\r" in name_val:
            raise Problem(422, tr("自定义 Agent 名称不能包含换行符"))
        cur["customCliName"] = name_val
    if custom_cli_command is not None:
        cmd_val = str(custom_cli_command).strip()
        if "\x00" in cmd_val or "\n" in cmd_val or "\r" in cmd_val:
            raise Problem(422, tr("自定义 Agent 命令不能包含换行符"))
        cur["customCliCommand"] = cmd_val
    if custom_cli_args is not None:
        args_val = str(custom_cli_args).strip()
        if "\x00" in args_val or "\n" in args_val or "\r" in args_val:
            raise Problem(422, tr("自定义 Agent 参数不能包含换行符"))
        split_custom_args(args_val)
        cur["customCliArgs"] = args_val
    if preferred_cli is not None:
        v = str(preferred_cli).strip().lower()
        if v not in VALID_CLIS:
            raise Problem(
                422,
                tr("无效的 agent 命令行选项：{preferred_cli}（可选：{allowed}）", preferred_cli=preferred_cli, allowed=", ".join(VALID_CLIS)),
            )
        if v == "custom" and not cur.get("customCliCommand"):
            raise Problem(422, tr("启用自定义 Agent 命令行前请先填写可执行命令"))
        cur["preferredCli"] = v
    p = _settings_path(store)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return cur


# ------------------------------------------------------------------------------------------------ which there are, and which may run


def _which_cli(name: str) -> str | None:
    return shutil.which(name)


def _find(program: Program) -> tuple[str | None, str | None]:
    """The first of its names there is on this computer, and where."""
    return next(((name, path) for name in program.binaries if (path := _which_cli(name))), (None, None))


def _custom_path(command: str) -> str | None:
    if not command:
        return None
    file = Path(command).expanduser()
    return str(file.resolve()) if file.is_file() else _which_cli(command)


def cli_sandbox(cli_name: str) -> str:
    return "unrestricted" if cli_name in UNRESTRICTED_CLIS else "restricted"


def cli_sandbox_reason(cli_name: str) -> str:
    program = PROGRAMS.get(cli_name)
    return program.unconfined() if program and program.unconfined else ""


def _permission(name: str, settings: dict[str, Any]) -> dict[str, Any]:
    allowed = cli_sandbox(name) == "restricted" or bool(settings["allowUnrestricted"].get(name))
    return {"sandbox": cli_sandbox(name), "sandboxReason": cli_sandbox_reason(name), "unrestrictedAllowed": allowed, "runnable": allowed}


def require_cli_allowed(store: Store | None, cli_name: str) -> None:
    """Refuse to run an unrestricted CLI until the user switched it on in the CLI settings."""
    if cli_sandbox(cli_name) == "restricted" or get_cli_settings(store)["allowUnrestricted"].get(cli_name):
        return
    raise Problem(
        422,
        tr(
            "{label} 无法限制权限地无人值守运行（{reason}），默认不会启动。确认风险后，可在「AI 渠道」的 Agent 命令行设置里勾选「允许 {label} 无限制运行」。",
            label=active_cli_label(store, cli_name),
            reason=cli_sandbox_reason(cli_name),
        ),
        code="AGENT_CLI_UNRESTRICTED",
    )


def list_cli_capabilities(store: Store | None) -> dict[str, Any]:
    settings = get_cli_settings(store)
    clis: dict[str, dict[str, Any]] = {}
    for name, program in PROGRAMS.items():
        if name == "custom":
            continue
        binary, path = _find(program)
        clis[name] = {
            "id": name, "label": program.label, "binary": binary or program.binaries[0], "binaries": list(program.binaries),
            "installed": bool(path), "path": path, **_permission(name, settings),
            "mediaTransport": "ACP" if program.acp else "CLI",
            "efforts": list(program.efforts) if program.efforts is not None else None,
            "listsModels": bool(program.model_list),
            "negotiatedMedia": ["audio/wav", "video/mp4"] if program.acp else [],
        }
    command = settings["customCliCommand"]
    path = _custom_path(command)
    clis["custom"] = {
        "id": "custom", "label": settings["customCliName"] or (Path(command).stem if command else tr("自定义 Agent")),
        "binary": command, "binaries": [command] if command else [], "configured": bool(command),
        "installed": bool(path), "path": path, **_permission("custom", settings),
    }

    pref = settings["preferredCli"]
    active: str | None = None
    if pref != "auto":  # the one the person chose, or none: no other takes its place
        active = pref if clis[pref]["installed"] else None
    else:
        # Automatic choice: the first installed CLI that may run; when none may, the first
        # installed one, so starting a job names the opt-in instead of saying nothing is installed.
        installed = [name for name in PROGRAMS if clis[name]["installed"]]
        active = next((name for name in installed if clis[name]["runnable"]), installed[0] if installed else None)

    return {
        "available": active is not None,
        "clis": clis,
        "cliOrder": list(PROGRAMS),
        "preferredCli": pref,
        "activeCli": active,
        "activeCliLabel": clis[active]["label"] if active else None,
        "customCli": {"name": settings["customCliName"], "command": command, "args": settings["customCliArgs"]},
    }


def resolve_cli(store: Store | None, requested: str | None = None) -> tuple[str, str]:
    """Return `(cli_name, executable_path)` or raise Problem(422, code='NO_AGENT_CLI').

    An unrestricted CLI the user has not switched on is refused (code='AGENT_CLI_UNRESTRICTED').
    """
    req = str(requested or "").strip().lower()
    if req in ("", "auto"):
        chosen = get_cli_settings(store)["preferredCli"]
        req = "" if chosen == "auto" else chosen
    # With a program the person has chosen, avoid searching the entire PATH for unrelated ones on every start.
    # Installation and permission are looked at each time.
    if req in PROGRAMS and (path := _find(PROGRAMS[req])[1]):
        require_cli_allowed(store, req)
        return req, path
    caps = list_cli_capabilities(store)
    clis = caps["clis"]
    if req and req not in clis:
        raise Problem(
            422,
            tr("不支持的 agent 命令行：{requested}（可选：{allowed}）", requested=requested, allowed=", ".join(VALID_CLIS)),
            code="INVALID_AGENT_CLI",
        )
    if req and not clis[req]["path"]:
        raise Problem(
            422,
            tr("未找到自定义的 Agent 可执行命令。请在「AI 渠道」检查自定义命令路径后重试。") if req == "custom" else
            tr("未找到已安装的 {req} 命令行。请安装并登录后再试，或者直接在你的 agent 里调用 AssetStudio MCP。", req=clis[req]["label"]),
            code="NO_AGENT_CLI",
        )
    name = req or caps["activeCli"]
    if not name:
        raise Problem(
            422,
            tr("没有找到已安装的本地 Agent 命令行（支持 Antigravity / Claude Code / Codex / Gemini / Cursor / OpenCode / Qwen / Copilot 或自定义 CLI）。安装后或配置自定义命令再试，也可直接在你的 Agent 中调用 AssetStudio MCP。"),
            code="NO_AGENT_CLI",
        )
    require_cli_allowed(store, name)
    return name, str(clis[name]["path"])


def another(store: Store | None, builder: str | None = None) -> str | None:
    """An installed and allowed program that is not the one that builds (`builder`, else the chosen one), so that nobody reviews
    their own work. `builder` when there is no other."""
    found = list_cli_capabilities(store)
    building = found["activeCli"] if builder in (None, "", "auto") else builder
    return next((name for name, info in found["clis"].items()
                 if name not in (building, "custom") and info["installed"] and info["runnable"]), builder)


def website_cli(store: Store | None, requested: str | None = None) -> tuple[str, str]:
    """`resolve_cli` for work on a model website: another program is refused, never replaced by one that would do."""
    asked = str(requested or "").strip().lower()
    chosen = asked if asked and asked != "auto" else list_cli_capabilities(store)["activeCli"]
    # Before `resolve_cli`, which would send the person to a permission that does not help here.
    if chosen in VALID_CLIS:
        require_website_cli(store, chosen)
    return resolve_cli(store, requested)


def require_website_cli(store: Store | None, cli_name: str) -> None:
    if not PROGRAMS[cli_name].websites:
        raise Problem(
            422,
            tr("{label} 不能操作建模网站。请在「AI 渠道」的 Agent 命令行设置里改用其中一个：{names}",
               label=active_cli_label(store, cli_name), names=", ".join(program.label for program in PROGRAMS.values() if program.websites)),
            code="AGENT_CLI_NOT_FOR_WEBSITES",
        )


def active_cli_label(store: Store | None, cli_name: str) -> str:
    if cli_name in PROGRAMS and cli_name != "custom":
        return PROGRAMS[cli_name].label
    info = list_cli_capabilities(store)["clis"].get(cli_name)
    return str(info["label"]) if info else cli_name


# ------------------------------------------------------------------------------------------------ what a session gets


def build_isolated_env(*, extra: dict[str, str] | None = None, cli_name: str) -> dict[str, str]:
    withheld = _WITHHELD - PROGRAMS[cli_name].keys
    env = {key: value for key, value in os.environ.items() if key not in withheld}
    tokens = [t.strip() for t in (env.get("NO_PROXY") or env.get("no_proxy") or "").split(",") if t.strip()]
    env["NO_PROXY"] = env["no_proxy"] = ",".join(dict.fromkeys([*tokens, "127.0.0.1", "localhost"]))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return {**env, **(extra or {})}


def available_models(store: Store, cli: str) -> list[dict[str, str]]:
    """Only an installed adapter may provide the invocation. Never start a prompt."""
    import time
    from tempfile import TemporaryDirectory
    from ..const import const, took_too_long
    from .commands import wrap_executable

    spec = PROGRAMS.get(cli)
    if not spec or not spec.model_list:
        raise Problem(422, tr("节点模型参数无效"), code="INVALID_NODE_AGENT")
    _, path = resolve_cli(store, cli)
    limit = const("wait.program")
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        rc, out, err, expired = run_program.run(wrap_executable(path, list(spec.model_list)), cwd=Path(tmp),
                                                timeout=limit, env=build_isolated_env(cli_name=cli))
    elapsed = time.monotonic() - start
    if expired:
        raise Problem(504, took_too_long("wait.program", limit), code="CLI_MODELS_TIMEOUT")
    if rc:
        raise Problem(502, run_program.text(err).strip() or tr("agent 提前退出（退出码 {rc}）", rc=rc),
                      code="CLI_MODELS_UNAVAILABLE")
    choices = {}
    for row in run_program.text(out).splitlines():
        key, sep, label = row.strip().partition("\t")
        if sep and key and label:
            choices[key] = label
    if not choices:
        raise Problem(502, tr("接口连通（{latency_ms} ms），但未返回标准模型列表，请手动填写模型名", latency_ms=round(elapsed * 1000)),
                      code="CLI_MODELS_EMPTY")
    return [{"id": key, "label": label} for key, label in choices.items()]


def default_model(cli_name: str) -> str | None:
    """The model of a question without tools when its caller names none. None: the program takes its own."""
    if cli_name == "antigravity":
        return (os.getenv("ASSET_STUDIO_AGY_MODEL") or "").strip() or None
    return None


def node_options(cli: str, values: dict[str, Any]) -> dict[str, str]:
    """Check explicit session arguments, including arguments persisted by another app version."""
    spec = PROGRAMS.get(cli) if isinstance(cli, str) else None
    if not spec or spec.efforts is None:
        raise Problem(422, tr("此 CLI 不支持节点模型参数"), code="INVALID_NODE_AGENT")
    if (not isinstance(values, dict) or not values or set(values) - {"model", "effort"}
            or any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+@-]*", v) for v in values.values())):
        raise Problem(422, tr("节点模型参数无效"), code="INVALID_NODE_AGENT")
    if "effort" in values and spec.efforts and values["effort"] not in spec.efforts:
        raise Problem(422, tr("思考等级可选 {levels}", levels=", ".join(spec.efforts)), code="INVALID_NODE_AGENT")
    return dict(values)


def codex_model() -> str | None:
    """The model the settings file of Codex names, and nothing else of it: its plugins, hooks and tools stay off."""
    config_path = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
    if not config_path.is_file():
        return None
    model = tomllib.loads(config_path.read_text(encoding="utf-8-sig")).get("model")
    return model if isinstance(model, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}", model) else None


def named_in_run(cli_name: str) -> dict[str, str]:
    """How the input of a run names the program that works on it. The settings file of Codex is not read, so the model it is set to goes along."""
    model = codex_model() if cli_name == "codex" else None
    return {"cli": cli_name, **({"cliModel": model} if model else {})}


def resolve_mcp_connection(store: Store, *, scope: str, turn_id: str | None = None) -> tuple[str, str]:
    """The address of our tools for one session, and the key to them."""
    from ..mcp_workflows import app_run_params

    # `run=app` with this process's key marks a CLI the app started itself (it reads untrusted material), as opposed
    # to the user's own agent calling the MCP: the daemon confines file paths for these runs, and only they see the
    # workshops' own tools (the user's agent gets the input-box entry of `mcp_workflows`).
    params = {**app_run_params(), **({"scope": scope} if scope != "all" else {}), **({"turn": turn_id} if turn_id else {}),
              **projects.mcp_project_param(store)}
    # A local agent talks to the loopback listener with the local token; the remote token is for other machines.
    port = int(os.getenv("ASSET_STUDIO_CORE_PORT") or 4178)
    return f"http://127.0.0.1:{port}/mcp?{urllib.parse.urlencode(params)}", read_token(store.root)
