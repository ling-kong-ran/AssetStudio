"""The stages that workshops have in common, under the same names everywhere. A workshop adds one of its own only for work the
others do not have."""

from __future__ import annotations

from ..i18n import tr
from .types import StageSpec

DESIGN = StageSpec("design", tr("方案"))
MAKE = StageSpec("make", tr("制作"))
LOOK = StageSpec("look", tr("预览与确认"))
DELIVER = StageSpec("deliver", tr("交付"))
