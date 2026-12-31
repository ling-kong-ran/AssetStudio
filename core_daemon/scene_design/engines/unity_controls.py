"""Transform the optional input bindings into native Unity references, kept beside the director."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ...i18n import tr
from ...store import Problem
from ...unity.files import CLIP, NONE, SOUND, Ref, xyz
from .unity_models import there

if TYPE_CHECKING:
    from .unity import _Package


class Bindings:
    def __init__(self, about: dict[str, Any]) -> None:
        self.about = about
        self.controls = about.get("controls")
        self.effects: dict[str, Ref] = {}
        self.screens: dict[str, Ref] = {}

    def motions(self, model: dict[str, Any]):
        """A model may have clips that the director itself does not play."""
        if not self.controls:
            return
        actors = {actor["id"] for actor in self.about["actors"] if actor["model"] == model["id"]}
        for player in self.controls["players"]:
            if player["actorId"] in actors:
                for slot in ("idleClip", "moveClip"):
                    if player.get(slot) is not None:
                        yield {"clip": player[slot], "loop": True}
                for action in player["actions"]:
                    if action.get("clipIndex") is not None:
                        yield {"clip": action["clipIndex"], "loop": False}

    def fields(self, package: _Package) -> dict[str, Any]:
        controls, about = self.controls, self.about
        effects = {row["id"]: row for row in about["effects"]}
        screens = {row["id"]: row for row in about["interfaces"]}
        sounds = {row["id"]: row for row in about["sounds"]}
        takes = {row["id"]: row for row in about["takes"]}
        models = {row["id"]: row for row in about["models"]}

        def screen(ident: str) -> Ref:
            if ident not in self.screens:
                raise Problem(422, tr("操作绑定的界面 {id} 不在这次导出中。请包含该界面或解除绑定。", id=ident))
            return self.screens[ident]

        def effect(ident: str) -> dict[str, Any]:
            if ident not in self.effects:
                raise Problem(422, tr("操作绑定的特效 {id} 不在这次导出中。请显示并导出该特效或解除绑定。", id=ident))
            row = effects[ident]
            return {"target": self.effects[ident], "start": row["start"], "end": row["end"] if row["end"] is not None else about["frames"], "held": bool(row["hold"])}

        def sound(ident: str) -> dict[str, Any]:
            row = sounds[ident]
            take = takes[row["take"]]
            return {"clip": Ref(SOUND, package.guid(f"sounds/{take['node']}.wav")), "start": row["start"], "seconds": row["seconds"],
                    "volume": min(row["volume"], 1), "loop": take["loop"]}

        def interface(ident: str) -> dict[str, Any]:
            target, row = screen(ident), screens[ident]
            return {"target": target, "start": row["from"], "end": row["to"] if row["to"] is not None else about["frames"]}

        def player(data: dict[str, Any]) -> dict[str, Any]:
            row, node, instance, _ = package.cast[data["actorId"]]
            model = models[row["model"]]

            def motion(index: int | None) -> Ref:
                if index is None:
                    return NONE
                name = package.motion(model, index)
                return Ref(CLIP, package.guid(f"motions/{model['node']}/{name}.anim"), 2)

            return {
                "actorId": data["actorId"], "actor": Ref(node.transform), "model": Ref(instance.inner(instance.object, "GameObject")),
                "idleClip": motion(data.get("idleClip")), "moveClip": motion(data.get("moveClip")), "metresPerSecond": data["metresPerSecond"],
                "actorStart": row["start"],
                **({"initialPose": motion(row["motion"]["clip"]), "actorSpeed": row["motion"]["speed"], "actorLoop": row["motion"]["loop"]} if row["motion"] else {}),
                **{key: xyz(there(np.array(data[key], float), "translation")) for key in ("cameraPosition", "cameraTarget")},
                "actions": [
                    {**{key: action[key] for key in ("key", "actionFrom", "actionTo", "actionSpeed")}, "clip": motion(action.get("clipIndex")),
                     "effects": [effect(i) for i in action["itemIds"]], "interfaces": [interface(i) for i in action["interfaceIds"]],
                     "sounds": [sound(i) for i in action["audioIds"] if not sounds[i]["muted"]]}
                    for action in data["actions"]]
            }

        return {
            "runOnStart": False, "director": Ref(package.prefab.component("scene", "director")),
            "eye": Ref(package.prefab.id(f"shot {about['shots'][0]['id']}/Transform")),
            "fps": about["fps"], "actorId": controls["actorId"], "keys": controls["keys"],
            "hud": [screen(i) for i in controls["hudIds"]], "players": [player(p) for p in controls["players"]],
        }
