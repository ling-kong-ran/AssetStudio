"""Puts a model a step made into the library. The library names a file by its content, so the same file saved twice is one asset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...i18n import tr
from ...store import ASSET_CATEGORIES, inspect_glb
from ..kinds.base import Operation, Step
from ..package import made, types as t


def _run(step: Step) -> dict[str, Any]:
    from ..package import paid

    given = step.settings
    path = Path(given["file"]["path"])
    inspect_glb(path)  # what the library would refuse has not been exported
    paid.export(step.ctx)
    asset = step.ctx.store.import_path(path, source="workflow", name=given["name"], category=given["category"],
                                       operation={"type": "workflow", "run": step.ctx.root_run_id, "step": step.id},
                                       origin_presets=made.paid_origins(step.ctx))
    return {"asset": asset["id"]}


SAVE_ASSET = Operation(
    name="save_asset", version=1, label=lambda: tr("存进素材库"), text=lambda: tr("把做好的模型存成素材库里的素材"),
    input=t.record(file=t.file("model"), name=t.Type("string", least=1, most=120), category=t.choice(*ASSET_CATEGORIES)),
    result=t.record(asset=t.file("model-asset")), many=True, exports=True, run=_run,
)
