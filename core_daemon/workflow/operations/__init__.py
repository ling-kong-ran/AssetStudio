"""Operations of the product that a `tool` step of a workflow package can name. How one is declared: `kinds/base.py`."""

from ...i18n import tr
from ...store import ASSET_CATEGORIES
from ..kinds.base import Operation
from ..package import types as t

SAVE_ASSET = Operation(
    name="save_asset", version=1, label=lambda: tr("存进素材库"), text=lambda: tr("把做好的模型存成素材库里的素材"),
    input=t.record(file=t.file("model"), name=t.Type("string", least=1, most=120), category=t.choice(*ASSET_CATEGORIES)),
    result=t.record(asset=t.file("model-asset")), many=True,
)

OPERATIONS: dict[str, Operation] = {operation.name: operation for operation in (SAVE_ASSET,)}
