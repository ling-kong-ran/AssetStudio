"""The files of an agent's session: the folder it works in, the places it may read and name files from, what the user
attached, the model it hands to the workflow step that started it, and clearing away the folders nobody uses any more.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .i18n import tr
from .store import Problem, Store

if TYPE_CHECKING:
    from .script_revisions import Sources

_LOG = logging.getLogger(__name__)

SCRATCH_DIR = "agent_scratch"
TASK_FILE = "instruction.txt"  # in the folder of a session: its instruction, for a program that reads it from a file
WORKFLOW_RUNS_DIR = "workflow_runs"
WORKFLOW_OPEN_DIR = "workflow_open"  # files of workflow packages while a step uses them, and the folders of their agents
# Prefixes of the working directories the app used to create in the system temp directory.
LEGACY_TEMP_PREFIXES = ("assetstudio_session_", "assetstudio_assistant_", "assetstudio_cli_plan_", "assetstudio_model_turn_")
TURN_ID = re.compile(r"^turn_[0-9a-f]{8,24}$")
_session_lock = threading.Lock()


@dataclass
class _ToolSession:
    scope: str
    owner: Any
    folder: Path
    operation: str | None = None
    originals: dict[str, Sources] = field(default_factory=dict)

    def sources(self, action: str) -> Sources:
        from .script_revisions import Sources

        with _session_lock:
            if action not in self.originals:
                self.originals[action] = Sources(self.folder)
            return self.originals[action]


_tool_sessions: dict[tuple[Path, Path], _ToolSession] = {}


@contextmanager
def bind_tool_session(store: Store, folder: Path, scope: str, owner: Any, *, operation: str | None = None):
    """MCP requests run on other threads. One active question owns its folder until it exits."""
    key = store.root.resolve(), folder.resolve()
    with _session_lock:
        if key in _tool_sessions:
            raise RuntimeError("A design session already owns this folder")
        _tool_sessions[key] = live = _ToolSession(scope, owner, key[1], operation)
    try:
        yield live
    finally:
        with _session_lock:
            del _tool_sessions[key]


def _live_tool(store: Store, info: dict[str, Any] | None, scope: str) -> _ToolSession | None:
    """Only the exact workshop, library and app session may access a running question's tools."""
    if not info or info.get("scope") != scope or info.get("appRun") is not True or not info.get("workDir"):
        return None
    key = store.root.resolve(), Path(info["workDir"]).resolve()
    with _session_lock:
        live = _tool_sessions.get(key)
        return live if live is not None and live.scope == scope else None


def tool_session(store: Store, info: dict[str, Any] | None, scope: str, *, operation: str | None = None):
    live = _live_tool(store, info, scope)
    return live.owner if live is not None and live.operation == operation else None


def tool_sources(store: Store, info: dict[str, Any] | None, scope: str, action: str) -> Sources | None:
    """A fresh registry per action and question, even when a later question reuses the same folder."""
    live = _live_tool(store, info, scope)
    return live.sources(action) if live is not None and live.operation in (None, action) else None


def turns_root(store: Store) -> Path:
    root = store.root / "agent_turns"
    root.mkdir(parents=True, exist_ok=True)
    return root


def turn_folder(store: Store, turn_id: str) -> Path:
    if not TURN_ID.fullmatch(str(turn_id or "")):
        raise Problem(400, tr("无效的会话 ID"))
    return turns_root(store) / turn_id


def scratch_root(store: Store) -> Path:
    """Session, assistant and single-turn working directories live here, in the app data directory."""
    root = store.root / SCRATCH_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def make_scratch_dir(store: Store | None, prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix, dir=scratch_root(store) if store is not None else None))


def remove_work_dir(path: Path) -> None:
    """Delete a scratch directory; one more try after a moment when something (a scanner, a late writer) held it."""
    for attempt in range(3):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.05 * (attempt + 1))
    _LOG.warning("a scratch directory could not be removed: %s", path)


def work_roots(store: Store) -> list[Path]:
    """Directories an agent run uses as its job directory (the only places it may name a script file in)."""
    return [r.resolve() for r in (
        store.root / "agent_model_jobs", store.root / "agent_turns", store.root / SCRATCH_DIR,
        store.root / WORKFLOW_RUNS_DIR,
    )]


def workflow_work_dir(store: Store) -> Path | None:
    """The folder of the workflow step whose agent makes this MCP call; None for every other caller."""
    from .mcp_compact import MCP_CLIENT_INFO

    declared = (MCP_CLIENT_INFO.get() or {}).get("workDir")
    if not declared:
        return None
    own = Path(str(declared)).resolve()
    roots = [(store.root / name).resolve() for name in (WORKFLOW_RUNS_DIR, WORKFLOW_OPEN_DIR)]
    return own if any(own != root and own.is_relative_to(root) for root in roots) and own.is_dir() else None


_BUILD_LOCK = threading.RLock()
# Build files sit deep inside a workflow run, so they are named by a hash prefix: Windows refuses paths over 260
# characters. Every file is checked against the full hash recorded in its receipt before it is used.
BUILD_KEY = 16


def _build_file(versions: Path, digest: str, suffix: str) -> Path:
    """`digest` is a SHA-256 hex digest, optionally prefixed like an asset id (`glb-...`)."""
    prefix, _, hexdigest = digest.rpartition("-")
    return versions / f"{prefix + '-' if prefix else ''}{hexdigest[:BUILD_KEY]}{suffix}"


def _publish_file(path: Path, content: bytes) -> None:
    # Keep the sibling temporary path shorter than a SHA-256 receipt on Windows.
    temp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temp.write_bytes(content)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def workflow_build_receipt(folder: Path, asset_id: str | None = None) -> tuple[str, str] | None:
    """A recorded model id and its script digest. Reading a receipt never replaces the selected files."""
    with _BUILD_LOCK:
        versions = folder / ".builds"
        if not (versions / "latest.json").is_file():
            return None
        if asset_id is not None and not re.fullmatch(r"glb-[0-9a-f]{64}", asset_id):
            return None
        manifest = _build_file(versions, asset_id, ".json") if asset_id else versions / "latest.json"
        if not manifest.is_file():
            return None
        version = json.loads(manifest.read_text(encoding="utf-8"))
        ident, digest = version["assetId"], version["scriptSha256"]
        if not re.fullmatch(r"glb-[0-9a-f]{64}", ident) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid workflow build receipt")
        if asset_id and asset_id != ident:
            raise ValueError("Mismatched workflow build receipt")
        return ident, digest


def restore_workflow_build(store: Store, folder: Path, asset_id: str | None = None) -> bool:
    """Recover the exact successful pair even after an interrupted write or a later failed edit."""
    with _BUILD_LOCK:
        versions = folder / ".builds"
        receipt = workflow_build_receipt(folder, asset_id)
        if receipt is None:
            return False
        ident, digest = receipt
        script = _build_file(versions, digest, ".py").read_bytes()
        if not script or hashlib.sha256(script).hexdigest() != digest:
            raise ValueError("Workflow script checksum mismatch")
        model = store.asset_path(ident).read_bytes()
        if "glb-" + hashlib.sha256(model).hexdigest() != ident:
            raise ValueError("Workflow model checksum mismatch")
        _publish_file(folder / "build.py", script)
        _publish_file(folder / "output.glb", model)
        return True


def publish_workflow_build(store: Store, own: Path, asset_id: str, script: bytes) -> str:
    """Commit the chosen pair. Only a workflow or its authenticated tool supplies the destination."""
    if not script or not re.fullmatch(r"glb-[0-9a-f]{64}", asset_id):
        raise ValueError("A workflow build needs a model and its source.")
    with _BUILD_LOCK:
        versions = own / ".builds"
        versions.mkdir(exist_ok=True)
        digest = hashlib.sha256(script).hexdigest()
        receipt = json.dumps({"assetId": asset_id, "scriptSha256": digest}).encode()
        _publish_file(_build_file(versions, digest, ".py"), script)
        _publish_file(_build_file(versions, asset_id, ".json"), receipt)
        _publish_file(versions / "latest.json", receipt)
        if not restore_workflow_build(store, own):
            raise ValueError("Missing workflow build receipt")
    return str(own / "output.glb")


_SELECTION_REQUIRED = ".selection-required"


def reserve_workflow_build(folder: Path) -> None:
    """This folder will only accept a chosen build. A late tool call can outlive the session registry."""
    with _BUILD_LOCK:
        _publish_file(folder / _SELECTION_REQUIRED, b"1")


def require_direct_handoff(folder: Path) -> None:
    """Unreserved jobs, including legacy jobs, still accept direct tool output."""
    if (folder / _SELECTION_REQUIRED).exists():
        raise Problem(409, "This workflow folder only accepts a build selected by its active part session.",
                      code="BUILD_SELECTION_REQUIRED")


def hand_to_workflow(store: Store, asset_id: str, *, script: bytes | None = None) -> str | None:
    """Put a model a tool just built into the calling workflow step's folder as output.glb.

    The agent of a step has no command to copy files with, and a build may finish after its CLI stopped waiting for
    the tool; either way the step finds the model where it looks for it.
    """
    own = workflow_work_dir(store)
    if own is None:
        return None
    target = own / "output.glb"
    if script:
        with _BUILD_LOCK:
            require_direct_handoff(own)
            return publish_workflow_build(store, own, asset_id, script)
    require_direct_handoff(own)
    temp = own / f".output-{uuid.uuid4().hex}.glb"
    try:
        shutil.copyfile(store.asset_path(asset_id), temp)
        with _BUILD_LOCK:
            require_direct_handoff(own)
            os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return str(target)


def current_work_roots(store: Store) -> list[Path]:
    """The job directory of the run making this MCP call; every job directory when the caller is not an app-started run.

    An app-started CLI carries its own directory in the MCP url (`workdir=`, added by `ai.commands.build`), so a
    run can name files in its own job directory but not in another job's. What a step of a workflow package has open is for its
    own agent alone, so it is no job directory for everybody else.
    """
    from .mcp_compact import MCP_CLIENT_INFO

    declared = (MCP_CLIENT_INFO.get() or {}).get("workDir")
    if declared:
        own = Path(str(declared)).resolve()
        if any(own.is_relative_to(root) for root in (*work_roots(store), (store.root / WORKFLOW_OPEN_DIR).resolve())):
            return [own]
    return work_roots(store)


def file_roots(store: Store, *, assets: bool = False) -> list[Path]:
    """Where a file an agent names may live: its own job directory, and with `assets` the asset store too."""
    return [*current_work_roots(store), *((store.objects.resolve(), *tool_dirs(store)) if assets else ())]


def tool_dirs(store: Store) -> list[Path]:
    """The folders the app's own tools write their results into."""
    return [root.resolve() for root in (store.exports, store.stage, *(store.root / name for name in (
        "captures", "concept_drafts", "reference3d_jobs", "vfx_textures", "sfx_audio", "deliverables", "agent_attachments", "generated_media",
    )))]


def read_dirs(store: Store) -> list[Path]:
    """Folders a run may read besides its job directory: where the app's tools write what they show the agent."""
    return [store.exports.resolve()]


def preview_folder(store: Store) -> Path | None:
    """Where a tool of this session can expose its own output without sharing another session's files."""
    from .mcp_compact import MCP_CLIENT_INFO

    info = MCP_CLIENT_INFO.get() or {}
    if not info.get("appRun") or not info.get("workDir"):
        return None
    folder = Path(info["workDir"]).resolve()
    roots = [*work_roots(store), (store.root / WORKFLOW_OPEN_DIR).resolve()]
    if not folder.is_dir() or not any(folder != root and folder.is_relative_to(root) for root in roots):
        raise Problem(422, tr("工具无法将预览图交给当前工作目录"), code="PATH_OUTSIDE_JOB_DIR")
    return folder


def show_picture(store: Store, picture: Path) -> Path:
    """A tool has archived this picture. Put only that file within reach of the requesting program."""
    folder = preview_folder(store)
    if folder is None or picture.resolve().is_relative_to(folder):
        return picture
    target = folder / (uuid.uuid4().hex + picture.suffix)
    _publish_file(target, picture.read_bytes())
    return target


_CLI_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def cli_image_artifact_roots() -> list[Path]:
    """Where CLIs put the pictures of their own picture tool: Antigravity and Codex, each in a folder named after the session."""
    try:
        home = Path.home()
    except RuntimeError:
        return []
    codex = Path(os.environ.get("CODEX_HOME") or home / ".codex")
    return [root.resolve() for root in (
        home / ".gemini" / "antigravity-cli" / "brain", home / ".gemini" / "antigravity" / "brain", codex / "generated_images",
    ) if root.is_dir()]


def _is_verified_cli_image(path: Path) -> bool:
    """True only for a real raster image directly produced inside a CLI image-artifact dir (never `.system_generated`)."""
    if path.suffix.lower() not in _CLI_IMAGE_EXTS:
        return False
    if ".system_generated" in path.parts:
        return False
    roots = cli_image_artifact_roots()
    if not roots or not any(path.is_relative_to(root) for root in roots):
        return False
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def confine(
    store: Store,
    raw_path: Any,
    field: str,
    *,
    assets: bool = False,
    allow_cli_images: bool = False,
) -> Path:
    """An existing file the agent named, resolved (symlinks included) and kept inside `file_roots`."""
    text = str(raw_path or "").strip()
    if not text:
        raise Problem(422, f"Provide {field}")
    if text.startswith(("\\\\", "//")):
        raise Problem(422, f"UNC/network paths are not allowed for {field}")
    path = Path(text).expanduser().resolve()
    if not path.is_file():
        raise Problem(404, f"{field} not found: {path}")
    if not any(path.is_relative_to(root) for root in file_roots(store, assets=assets)):
        if allow_cli_images and _is_verified_cli_image(path):
            return path
        where = "your job directory or the AssetStudio asset store" if assets else "your job directory"
        raise Problem(
            422,
            f"{field} must be a file in {where} ({path.name} is not). Copy or write the file into your working directory first.",
            code="PATH_OUTSIDE_JOB_DIR",
        )
    return path


def attachment_files(store: Store, attachments: Any, gone: list[str] | None = None) -> list[tuple[str, str, Path]]:
    """(name, kind, file) of the staged attachments. One that is gone, or lies outside the staging folders, is refused,
    or its name goes to `gone` when the caller gives one."""
    if attachments is None:
        return []
    if not isinstance(attachments, list) or not all(isinstance(row, dict) and str(row.get("path") or "").strip() for row in attachments):
        raise Problem(422, tr("每个附件都要有文件路径"), code="ATTACHMENTS")
    roots = [(store.exports / "agent_attachments").resolve(), (store.root / "agent_attachments").resolve()]
    found, missing = [], []
    for row in attachments:
        path = store.resolve(str(row["path"]).strip())
        name = str(row.get("name") or path.name)
        try:
            resolved = path.resolve()
            there = any(resolved.is_relative_to(root) for root in roots) and resolved.is_file()
        except (OSError, ValueError):
            there = False
        if there:
            found.append((name, str(row.get("kind") or "file"), resolved))
        else:
            missing.append(name)
    if gone is not None:
        gone += missing
    elif missing:
        raise Problem(422, tr("找不到附件 {names}。请移除后重新添加，再发送", names=", ".join(missing)), code="ATTACHMENTS")
    return found


# What the names of the pictures of the attachments start with, in the folder of a session: of this message, and of the ones before.
SHOWN, EARLIER = "attachment_", "earlier_"


def _put_to_look_at(store: Store, path: Path, folder: Path, name: str) -> str:
    """Puts what there is to see of a file into `folder` as `name`*.png, and says in a line where. Empty for a file with nothing to see."""
    from . import references

    moments = references.seen(store, path)
    shown = [folder / (f"{name}.png" if row["seconds"] is None else f"{name}_{row['seconds']:.2f}s.png") for row in moments]
    for row, there in zip(moments, shown):
        shutil.copyfile(row["path"], there)
    if shown and moments[0]["seconds"] is None:
        return f"\n    to look at: {shown[0]}"
    return "\n    a video; look at its moments, each named after its second: " + ", ".join(map(str, shown)) if shown else ""


def earlier_line(store: Store, path: Path, folder: Path, number: int) -> str:
    """The same for a file of an earlier message. A picture is opened where it lies; no program can open a video."""
    from .references import is_video

    return _put_to_look_at(store, path, folder, f"{EARLIER}{number}") if is_video(path) else ""


def attachment_lines(store: Store, attachments: Any, folder: Path) -> list[str]:
    """The prompt lines that point an agent at the staged attachments. The pictures are put into `folder`, where its session works: some
    programs show their model nothing else. A video, which none of them can open, is there as the pictures of its telling moments."""
    for old in (*folder.glob(SHOWN + "*.png"), *folder.glob(EARLIER + "*.png")):  # of an earlier message of the same conversation
        old.unlink()
    items = [f"  - {name} ({kind}): {path}" + _put_to_look_at(store, path, folder, f"{SHOWN}{number}")
             for number, (name, kind, path) in enumerate(attachment_files(store, attachments), 1)]
    return ["- Attached local files. Look at every picture before you begin; a tool takes the file itself:\n" + "\n".join(items)] if items else []


def _referenced_by_store(store: Store, folder: Path) -> list[str]:
    """Where the app's own records still name `folder`: turn and job files, and the catalogue.

    Looks for the directory's own name, which mkdtemp made unique. The whole path is not found reliably: Windows paths are
    stored with their backslashes escaped, once more for every level of JSON inside JSON.
    """
    needle = folder.name
    hits: list[str] = []
    candidates = [*(store.root / "agent_turns").glob("*/*.json"), *(store.root / "agent_model_jobs").glob("*/job.json")]
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except FileNotFoundError:
            continue
        except OSError:
            hits.append(f"unreadable {path.relative_to(store.root).as_posix()}")
            continue
        if needle in text:
            hits.append(path.relative_to(store.root).as_posix())
    try:
        from contextlib import closing

        with closing(store.connect()) as db:
            for table, column in (("jobs", "body"), ("jobs", "result"), ("revisions", "operation")):
                if db.execute(f"SELECT 1 FROM {table} WHERE instr({column}, ?) > 0 LIMIT 1", (needle,)).fetchone():
                    hits.append(f"catalogue {table}.{column}")
    except Exception:  # an unreadable catalogue must not stop the sweep: treat as referenced
        hits.append("catalogue unreadable")
    return sorted(set(hits))


def _newest_mtime(folder: Path) -> float:
    newest = folder.lstat().st_mtime
    try:
        for child in folder.iterdir():
            newest = max(newest, child.lstat().st_mtime)
    except OSError:
        pass
    return newest


def cleanup_legacy_temp_dirs(store: Store, in_use: set[str], *, dry_run: bool = False, min_age_s: float = 3600.0) -> dict[str, list[str]]:
    """One time per data directory: remove (or move into the app data directory, when the app's own records
    still point at them) the working directories this app left in the system temp directory.

    Touches only directories directly in the temp directory whose name starts with one of our old prefixes,
    that belong to the current user, are not symbolic links, are not `in_use` by a live session and have not
    changed within `min_age_s`. Nothing is followed out of them: `shutil.rmtree` unlinks a link, never its target.
    """
    marker = store.root / ".legacy_agent_tmp_cleaned"
    report: dict[str, list[str]] = {"removed": [], "moved": [], "kept": [], "skipped": []}
    if marker.exists() and not dry_run:
        return report
    tmp = Path(tempfile.gettempdir())
    uid = os.getuid() if hasattr(os, "getuid") else None
    try:
        entries = sorted(tmp.iterdir())
    except OSError:
        return report
    for entry in entries:
        if not entry.name.startswith(LEGACY_TEMP_PREFIXES):
            continue
        try:
            st = entry.lstat()
            if entry.is_symlink() or not stat.S_ISDIR(st.st_mode) or (uid is not None and st.st_uid != uid):
                report["skipped"].append(f"{entry.name}: not a plain directory of ours")
                continue
            if str(entry.resolve()) in in_use or time.time() - _newest_mtime(entry) < min_age_s:
                report["kept"].append(f"{entry.name}: in use or changed within the last hour")
                continue
            refs = _referenced_by_store(store, entry)
            if refs:
                target = scratch_root(store) / f"legacy_{entry.name}"
                if not dry_run:
                    shutil.move(str(entry), str(target))
                report["moved"].append(f"{entry.name} -> {target.name} (referenced by {', '.join(refs)})")
            else:
                if not dry_run:
                    shutil.rmtree(entry)
                report["removed"].append(entry.name)
        except OSError as exc:
            report["skipped"].append(f"{entry.name}: {exc}")
    if not dry_run:
        marker.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def forget_instructions(store: Store, before: float) -> int:
    """Deletes the instructions that programs had as files when the app was killed: they may be those of a paid workflow.
    `before` is the start of this app, whose own sessions still read theirs. Returns the count removed."""
    removed = 0
    for root in work_roots(store):
        for folder, _folders, files in os.walk(root):
            path = Path(folder) / TASK_FILE
            try:
                if TASK_FILE in files and path.stat().st_mtime < before:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
    return removed


def sweep_stale_scratch_dirs(store: Store, in_use: set[str], *, min_age_s: float = 3600.0) -> int:
    """Sessions do not survive a restart, so what they left in the scratch folder is dead weight. Returns the count removed."""
    root = store.root / SCRATCH_DIR
    if not root.is_dir():
        return 0
    removed = 0
    for entry in root.iterdir():
        try:
            if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("legacy_"):
                continue
            if str(entry.resolve()) in in_use or time.time() - _newest_mtime(entry) < min_age_s:
                continue
            shutil.rmtree(entry)
            removed += 1
        except OSError:
            continue
    return removed
