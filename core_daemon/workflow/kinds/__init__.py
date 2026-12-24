"""The kinds of steps a workflow package can use, one file each. How one is declared: `base.py`."""

from .agent import AGENT
from .ask import ASK
from .base import StepKind
from .cloud import CLOUD
from .deliver import DELIVER
from .draw import DRAW
from .person import PERSON
from .run import RUN
from .script import SCRIPT
from .tool import TOOL

KINDS: dict[str, StepKind] = {kind.name: kind for kind in (ASK, DRAW, AGENT, SCRIPT, CLOUD, PERSON, RUN, TOOL, DELIVER)}
