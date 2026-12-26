"""The window of the app as far as a run needs one: a scene and the effects, with the history src/commandBus.ts keeps of each."""

from __future__ import annotations

import copy
import itertools
from typing import Any


class Window:
    """Called with a command and its id it answers as the window does. `change` and `undo` are what a person does there."""

    def __init__(self, scene: dict[str, Any]):
        self.rows = {place: {f"{place}-0": {"id": f"{place}-0", "parentId": None, "scene": scene}} for place in ("scene", "vfx")}
        self.head = {place: f"{place}-0" for place in self.rows}
        self.numbers = itertools.count(1)

    def shown(self, place: str) -> dict[str, Any]:
        return self.rows[place][self.head[place]]["scene"]

    def way(self, place: str) -> list[dict[str, Any]]:
        """The states that led to this one, the latest first."""
        found = [self.rows[place][self.head[place]]]
        while parent := found[-1]["parentId"]:
            found.append(self.rows[place][parent])
        return found

    def made_outside(self) -> tuple[str, ...]:
        """The commands that stand in what is open."""
        return tuple(row["requestId"] for place in self.rows for row in self.way(place) if "requestId" in row)

    def change(self, place: str, patch: dict[str, Any], only: str | None = None, **more: Any) -> str:
        """The effect `only` gets `patch`, or every one."""
        scene = copy.deepcopy(self.shown(place))
        for item in scene["items"]:
            if only in (None, item["id"]):
                item.update(patch)
        ident = f"{place}-{next(self.numbers)}"
        self.rows[place][ident] = {"id": ident, "parentId": self.head[place], "scene": scene, **more}
        self.head[place] = ident
        return ident

    def undo(self, place: str) -> None:
        self.head[place] = self.way(place)[1]["id"]

    def __call__(self, command: dict[str, Any], ident: str) -> dict[str, Any]:
        place, kind, data = command["target"], command["type"], {}
        if command.get("expectedRevision", self.head[place]) != self.head[place]:
            return {"ok": False, "revision": self.head[place], "code": "CONFLICT", "error": "the revision is another one"}
        if kind == "workspace.read":
            rows = [{key: value for key, value in row.items() if key != "scene"} for row in self.rows[place].values()]
            data = {"scene": self.shown(place), "currentRevision": self.head[place], "revisions": rows}
        elif kind == "history.checkout":
            assert command["revisionId"] in self.rows[place]
            self.head[place] = command["revisionId"]
        elif kind == "history.undo":
            self.undo(place)
        elif kind == "item.update":
            self.change(place, command["patch"], command["id"], requestId=ident)
        elif kind == "item.read":
            data = next(item for item in self.shown(place)["items"] if item["id"] == command["id"])
        else:
            raise AssertionError(f"no stand-in for the command {command}")
        return {"ok": True, "revision": self.head[place], "data": copy.deepcopy(data)}
