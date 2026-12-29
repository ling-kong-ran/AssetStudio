"""Isolated geometry trials for the procedural construction question."""

from __future__ import annotations

import hashlib
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path
from threading import Lock

from ... import agent_files, ai
from ...store import Problem
from .. import procs
from . import part_views, sheets


ACTION = "preview_component"
GUIDE = """
To test geometry, call model_3d with exactly two top-level arguments: action="preview_component"
and proposal, a string containing the entire candidate answer in JSON. Leave params out. Each
trial starts at the original inputs to this question. Omit unused fields. The tool compiles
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

    def preview(self, store, info, proposal):
        from . import module_build

        def current():
            self.check_cancelled()
            if agent_files.tool_session(store, info, "model_3d", operation=ACTION) is not self:
                raise Problem(409, "The component trial session is no longer active.")

        current()
        folder = agent_files.preview_folder(store)
        if folder is None or folder != Path(info["workDir"]).resolve():
            raise Problem(422, "No matching working directory for this trial.")
        recipes = self.validate(ai.strict_object(proposal))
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
        current()
        with self._lock:
            self._trials[token] = deepcopy(recipes)
        return {"trialId": token, "comparisons": comparisons}
