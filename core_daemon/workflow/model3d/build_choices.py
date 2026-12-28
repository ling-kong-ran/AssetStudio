"""A modelling session can try several meshes. Only its explicit, fully bound selection goes to UV and finish."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path

from ... import agent_files, shared_files
from ...i18n import tr
from ...store import Problem, file_digest
from . import sheets


def _path(folder):
    return folder / ".builds" / "choices.json"


def recorded(folder):
    return _path(folder).is_file()


def _invalid(why):
    return Problem(409, str(why), code="INVALID_BUILD_RECEIPT")


def _key(context, entry):
    raw = json.dumps([context, entry], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _context(owner, folder):
    sheet, cid = owner.sheet, owner.component_id
    sheets._verify_file(sheet, cid)
    if sheet.get("componentId") != cid:
        raise _invalid(f"Drawing does not belong to {cid}")
    return {"componentId": cid, "runId": owner.ctx.run_id,
            "folder": folder.resolve().relative_to(owner.ctx.run_dir.resolve()).as_posix(),
            "sheetSha256": sheet["sha256"],
            "extraSha256": {k: item["sha256"] for k, item in sheet.get("extraViews", {}).items()}}


def _read(folder):
    file = _path(folder)
    try:
        value = json.loads(shared_files.read_text(file))
        if (not isinstance(value, dict) or not isinstance(value["trials"], dict) or not value["trials"]
                or not isinstance(value["session"], str) or not value["session"]
                or not isinstance(value["binding"], dict)):
            raise _invalid("Incomplete modelling session")
        for key, entry in value["trials"].items():
            if key != _key([value["session"], value["binding"]], entry):
                raise _invalid("Changed build receipt")
        if value["selection"] is not None and value["selection"] not in value["trials"]:
            raise _invalid("Unknown selected build")
        return value
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _invalid(exc) from exc


def _write(folder, data):
    path = _path(folder)
    path.parent.mkdir(exist_ok=True)
    shared_files.write_text(path, json.dumps(data, separators=(",", ":"), allow_nan=False))


def pending(folder):
    return recorded(folder) and _read(folder)["selection"] is None


def _file(folder, name, digest):
    path = folder / name
    if (path.name != name or path.is_symlink() or path.resolve().parent != folder.resolve()
            or not path.is_file() or file_digest(path) != digest):
        raise ValueError(f"Missing or changed modelling file: {name}")
    return path


def selected_source(folder: Path, key: str | None, cid: str | None) -> str:
    """A downstream version can have new UVs and maps, but its geometry source stays bound to its own selection."""
    data = _read(folder)
    if not key or key != data["selection"] or (cid is not None and cid != data["binding"].get("componentId")):
        raise _invalid("The earlier model source does not belong to this part's selected build")
    entry = data["trials"][key]
    try:
        source = entry["scriptSource"]
        _file(folder, source["file"], source["sha256"])
        if agent_files.workflow_build_receipt(folder) != (entry["assetId"], source["sha256"]):
            raise ValueError("The published model source differs from the earlier selection")
        return source["sha256"]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise _invalid(exc) from exc


def replay_selection(store, owner, folder, key):
    """Return only the recorded source and raw mesh reviewed together in this workflow tree."""
    data = _read(folder)
    if not key or data["selection"] != key:
        raise _invalid("The recorded build is not the selected trial")
    try:
        binding = data["binding"]
        source_run = binding["runId"]
        if not source_run or binding != {**_context(owner, folder), "runId": source_run}:
            raise ValueError("The selected trial is from a different part, folder or drawing")
        entry = data["trials"][key]
        script = _verify(store, owner, folder, entry)
        digest = entry["geometryComparison"]["modelSha256"]
        geometry = _file(folder, "output.glb", digest)
        return source_run, script, geometry, digest
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise _invalid(exc) from exc


def _verify(store, owner, folder, entry):
    from . import part_views

    owner.check_cancelled()
    try:
        source, comparison = entry["scriptSource"], entry["geometryComparison"]
        binding = _context(owner, folder)
        if (any(comparison[key] != binding[key] for key in ("componentId", "sheetSha256", "extraSha256"))
                or entry["assetId"] != "glb-" + comparison["modelSha256"]
                or set(comparison["contours"]) != {*part_views.VIEWS, *binding["extraSha256"]}):
            raise ValueError("The chosen model does not match its reference or comparison")
        try:
            model = store.asset_path(entry["assetId"])
        except Problem as exc:
            raise _invalid(exc) from exc
        part_views.checked_mesh(owner.component_id, {"glbPath": str(model), "sha256": comparison["modelSha256"]})
        _file(folder, comparison["file"], comparison["comparisonSha256"])
        for row in comparison["contours"].values():
            _file(folder, row["file"], row["sha256"])
        script = _file(folder, source["file"], source["sha256"]).read_bytes()
        if hashlib.sha256(script).hexdigest() != source["sha256"]:
            raise ValueError("Changed model source")
        return script
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _invalid(exc) from exc


def _install(store, owner, folder, entry):
    """A crash after selection may leave the pair partially published. Never substitute another trial."""
    script = _verify(store, owner, folder, entry)
    ident, digest = entry["assetId"], entry["scriptSource"]["sha256"]
    if (folder / "output.json").exists():
        raise _invalid("A file cannot override the selected modelling trial")
    try:
        receipt = agent_files.workflow_build_receipt(folder)
        if receipt is None:
            return agent_files.publish_workflow_build(store, folder, ident, script)
        if receipt != (ident, digest):
            raise ValueError("The published build differs from the chosen trial")
        for name, check in (("build.py", digest), ("output.glb", entry["geometryComparison"]["modelSha256"])):
            if (folder / name).exists():
                _file(folder, name, check)
        if not ((folder / "build.py").is_file() and (folder / "output.glb").is_file()):
            if not agent_files.restore_workflow_build(store, folder, ident):
                raise ValueError("Missing selected build archive")
        return str(folder / "output.glb")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise _invalid(exc) from exc


def restore(store, owner, folder):
    data = _read(folder)
    if owner is None or data["binding"] != _context(owner, folder):
        raise _invalid("The selected build belongs to a different component or session")
    if data["selection"] is None:
        raise Problem(409, tr("这次外形试做尚未选稿。重试后可从已保存的对照图继续选择。"), code="BUILD_CHOICE_REQUIRED")
    entry = data["trials"][data["selection"]]
    agent_files.reserve_workflow_build(folder)
    _install(store, owner, folder, entry)
    return {"dir": str(folder), "glbPath": str(folder / "output.glb"), "scriptPath": str(folder / "build.py"),
            "scriptSha256": entry["scriptSource"]["sha256"], "selectedBuild": data["selection"]}


class Choices:
    """A new question gets fresh selectors even on resuming the same unfinished set of candidates."""

    def __init__(self):
        self._lock = threading.RLock()
        self._data = None
        self._ended = False

    def closed(self):
        with self._lock:
            return self._ended or self._data is not None and self._data["selection"] is not None

    def finish(self, folder):
        """An unregistered file cannot be a build. Seal the question before the MCP binding is released."""
        with self._lock:
            self._ended = True
            if self._data["trials"]:
                if _read(folder) != self._data:
                    raise _invalid("The session's build receipts changed")
            elif (recorded(folder) or (folder / "output.glb").exists() or (folder / "output.json").exists()
                  or (folder / ".builds" / "latest.json").exists()):
                raise _invalid("No registered trial. Use blender_build, then select_build.")

    def start(self, store, owner, sources):
        with self._lock:
            folder = sources.folder
            context = _context(owner, folder)
            agent_files.reserve_workflow_build(folder)
            self._ended = False
            self._data = {"session": uuid.uuid4().hex, "binding": context, "trials": {}, "selection": None}
            if not recorded(folder):
                return ""
            previous = _read(folder)
            if previous["binding"] != context or previous["selection"] is not None:
                raise _invalid("This question cannot inherit the saved trials")
            options = []
            for entry in previous["trials"].values():
                raw = _verify(store, owner, folder, entry)
                entry["scriptSource"] = sources.record(raw.decode("utf-8"))
                key = self._add(entry)
                board = entry["geometryComparison"]
                options.append({"buildChoice": key, "version": board["version"], "comparison": board["file"],
                                "contours": board["contours"], "scriptSource": entry["scriptSource"]})
            _write(folder, self._data)
            return "\nUnselected trials from this same interrupted component: " + json.dumps(options)

    def _add(self, entry):
        data = self._data
        key = _key([data["session"], data["binding"]], entry)
        data["trials"][key] = entry
        return key

    def offer(self, owner, sources, asset, source, comparison):
        with self._lock:
            if self._ended:
                raise _invalid("This modelling session ended.")
            if self._data is None:
                self.start(owner.ctx.store, owner, sources)
            data = self._data
            if data["selection"] is not None:
                raise Problem(409, "This modelling session has already selected its build.")
            if data["trials"] and _read(sources.folder) != data:
                raise _invalid("The session's build receipts changed")
            comparison["version"] = len(data["trials"]) + 1
            key = self._add({"assetId": asset, "scriptSource": source, "geometryComparison": comparison})
            _write(sources.folder, data)
            return key

    def choose(self, store, owner, sources, key):
        with self._lock:
            data = self._data
            if self._ended or data is None or not isinstance(key, str) or key not in data["trials"]:
                raise Problem(422, "params.select_build must be a buildChoice returned by this active component session.")
            if data["selection"] is not None and data["selection"] != key:
                raise Problem(409, "This modelling session has already selected a different build.")
            if data != _read(sources.folder) or data["binding"] != _context(owner, sources.folder):
                raise _invalid("The session's build receipts changed")
            entry = data["trials"][key]
            _verify(store, owner, sources.folder, entry)
            sources.read(entry["scriptSource"]["sha256"])
            owner.check_cancelled()
            data["selection"] = key
            _write(sources.folder, data)
            saved = _install(store, owner, sources.folder, entry)
            return {"selectedBuild": key, "savedTo": saved, **entry}
