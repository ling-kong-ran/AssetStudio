"""Operations of the product that a `tool` step of a workflow package can name. How one is declared: `kinds/base.py`."""

from ..kinds.base import Operation
from .save_asset import SAVE_ASSET

OPERATIONS: dict[str, Operation] = {operation.name: operation for operation in (SAVE_ASSET,)}
