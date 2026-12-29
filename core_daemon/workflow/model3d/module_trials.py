"""Isolated geometry trials for the procedural construction question."""

from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path
from threading import Lock

import jsonpatch

from ... import agent_files, ai, shared_files
from ...store import Problem
from .. import procs
from . import part_views, sheets


ACTION = "preview_component"
GUIDE = """
To test geometry, call model_3d with exactly two top-level arguments: action="preview_component"
and proposal, a string containing the entire candidate answer in JSON. Leave params out.
To change just part of a trial, proposal can instead contain {"baseTrial":"trialId","changes":[...]}.
changes uses JSON Patch (add, remove, replace) against that trial's submitted JSON, in order.
path is a JSON Pointer starting with /; array indices start at 0. This creates a separate candidate.
Only trial IDs from this question are valid. Omit unused fields. The tool compiles
the candidate and renders its actual geometry beside each approved drawing, including previously
matched views. data.comparisons gives readable board and contour files in this folder, camera rows
and measured differences. They show opaque geometry; material and assembly review follow delivery.
To submit an existing trial, reply with {"selectedTrial":"the exact trialId from data"} alone.
You can also submit a complete answer directly. A trial does not change the working model.
"""


class Trials:
    def __init__(self, ctx, drawings, validate):
        self.ctx = ctx
        self.drawings = drawings
        self.validate = validate
        self._lock = Lock()
        self._trials = {}
        self._proposals = {}
        self._scope = None
        self._saved = set()

    def reopen(self, task, description, files):
        """Only a retry of the same question may inspect its own complete candidates.

        The workflow retains proposals and GLB digests, not tool sessions or agent directories.
        Revalidate, render into a new directory and issue fresh selection IDs for this question.
        """
        refs = {cid: [sheet.get("binding"), sheet["sha256"], part_views._extra_hashes(sheet)]
                for cid, sheet in self.drawings.items()}
        identity = [self.ctx.run_id, task, description, refs, part_views._file_proof(", ".join(refs), files)]
        self._scope = "component-trial:" + part_views._evidence_hash(identity)
        restored = []
        while self.ctx.marked(self._slot()):
            self.check_cancelled()
            item = self.ctx.kept(self._slot(), self._damaged)
            if (not isinstance(item, dict) or not isinstance(item.get("proposal"), dict)
                    or not isinstance(item.get("meshes"), dict)
                    or item.get("signature") != part_views._evidence_hash([item["proposal"], item["meshes"]])):
                self._damaged()
            data = item["proposal"]
            signature = part_views._evidence_hash(data)
            if signature in self._saved:
                self._damaged()
            folder = self.ctx.new_dir()
            for cid, sheet in self.drawings.items():
                sheets._verify_file(sheet, cid)
            recipes = self.validate(data)
            token, boards = self._render(folder, recipes, self.check_cancelled)
            if item["meshes"] != {cid: board["modelSha256"] for cid, board in boards.items()}:
                self._damaged()
            source = folder / f"trial_{token}.json"
            shared_files.write_text(source, json.dumps(data, ensure_ascii=False, allow_nan=False))
            files[source.name] = source
            for board in boards.values():
                for record in [board, *board["contours"].values()]:
                    files[record["file"]] = folder / record["file"]
            restored.append({"trialId": token, "proposal": source.name,
                             "comparisons": {cid: board["file"] for cid, board in boards.items()}})
            self._trials[token] = deepcopy(recipes)
            self._proposals[token] = deepcopy(data)
            self._saved.add(signature)
        if not restored:
            return ""
        return ("\nPreviously rendered candidates for these exact inputs were revalidated and rendered again. "
                "The trial IDs below are valid in this question. No candidate is selected or approved yet. "
                "The proposal files contain the operations relative to your original input.\n"
                + json.dumps(restored, ensure_ascii=False) + "\n")

    def _slot(self):
        return f"{self._scope}:{len(self._saved)}"

    def _damaged(self):
        raise Problem(409, "The saved component trial or its geometry changed. Restart this modelling step.",
                      code="INVALID_BUILD_RECEIPT")

    def check_cancelled(self):
        procs.check_stop()
        self.ctx.check_cancelled()

    def answer(self, data):
        if not isinstance(data, dict):
            raise ValueError("The component answer must be an object.")
        if "selectedTrial" not in data:
            return self.validate(data)
        if set(data) != {"selectedTrial"} or not isinstance(data["selectedTrial"], str):
            raise ValueError("Return selectedTrial alone with a trialId from this question.")
        with self._lock:
            selected = self._trials.get(data["selectedTrial"])
        if selected is None:
            raise ValueError("No completed trial with this trialId in the current question.")
        for cid, sheet in self.drawings.items():
            sheets._verify_file(sheet, cid)
        return deepcopy(selected)

    def _proposal(self, data):
        if "baseTrial" not in data:
            return data
        changes = data.get("changes")
        if (set(data) != {"baseTrial", "changes"} or not isinstance(data["baseTrial"], str)
                or not isinstance(changes, list) or not changes):
            raise ValueError("Supply a baseTrial ID and a nonempty changes array.")
        with self._lock:
            original = self._proposals.get(data["baseTrial"])
        if original is None:
            raise ValueError("No completed trial with this trialId in the current question.")
        # Only insert values supplied in this call. Copy operations can expand a proposal exponentially.
        for op in changes:
            if (not isinstance(op, dict) or op.get("op") not in ("add", "replace", "remove")
                    or not isinstance(op.get("path"), str) or not op["path"].startswith("/")
                    or set(op) != ({"op", "path"} if op["op"] == "remove" else {"op", "path", "value"})):
                raise ValueError("Use JSON Patch add, replace or remove with a /path. Only add and replace take value.")
        try:
            return jsonpatch.apply_patch(original, changes, in_place=False)
        except (jsonpatch.JsonPatchException, jsonpatch.JsonPointerException, TypeError, ValueError, IndexError) as e:
            raise ValueError(f"Cannot apply changes to baseTrial: {e}") from e

    def preview(self, store, info, proposal):
        def current():
            self.check_cancelled()
            if agent_files.tool_session(store, info, "model_3d", operation=ACTION) is not self:
                raise Problem(409, "The component trial session is no longer active.")

        current()
        folder = agent_files.preview_folder(store)
        if folder is None or folder != Path(info["workDir"]).resolve():
            raise Problem(422, "No matching working directory for this trial.")
        data = self._proposal(ai.strict_object(proposal))
        recipes = self.validate(data)
        token, comparisons = self._render(folder, recipes, current)
        current()
        with self._lock:
            if self._scope:
                signature = part_views._evidence_hash(data)
                if signature not in self._saved:
                    meshes = {cid: board["modelSha256"] for cid, board in comparisons.items()}
                    item = {"proposal": data, "meshes": meshes, "signature": part_views._evidence_hash([data, meshes])}
                    if self.ctx.kept(self._slot(), lambda: item) != item:
                        self._damaged()
                    self._saved.add(signature)
            self._trials[token] = deepcopy(recipes)
            self._proposals[token] = deepcopy(data)
        return {"trialId": token, "comparisons": comparisons}

    def _render(self, folder, recipes, current):
        from . import module_build

        token = uuid.uuid4().hex
        comparisons = {}
        with tempfile.TemporaryDirectory(prefix="as_component_") as temp:
            for i, (cid, sheet) in enumerate(self.drawings.items()):
                current()
                raw, _ = module_build.compile_member(recipes[cid], "maps")
                model = Path(temp) / f"{i}.glb"
                model.write_bytes(raw)
                target = folder / f"trial_{token}_{i}.png"
                part = {"glbPath": str(model), "sha256": hashlib.sha256(raw).hexdigest()}
                comparisons[cid] = part_views.geometry_evidence(self, cid, sheet, part, target)
        return token, comparisons
