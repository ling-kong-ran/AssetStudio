"""One operation of the product, by name (`workflow/operations/`)."""

import dataclasses
from typing import Any

from ...i18n import tr
from ..package import types as t
from .base import Needs, Operation, Refers, Setting, Step, StepKind, Worked, Written


def _operation(written: Written) -> Operation | None:
    return written.product.operations.get(written.plain("operation"))


def _several(written: Written) -> bool:
    return written.type("input").kind == "array"


def _input(written: Written) -> t.Type:
    operation = _operation(written)
    if operation is None:
        return t.ANY
    return t.listing(operation.input) if operation.many and _several(written) else operation.input


def _result(written: Written) -> t.Type:
    operation = _operation(written)
    if operation is None:
        return t.ANY
    if not (operation.many and _several(written)):
        return operation.result
    given = written.type("input")
    return t.record(**{name: t.listing(kind, least=given.least, most=given.most) for name, kind in operation.result.properties.items()})


def _needs(written: Written) -> Needs:
    operation = _operation(written)
    return operation.needs if operation else ()


def _exports(written: Written) -> bool:
    operation = _operation(written)
    return operation is not None and operation.exports


def _run(step: Step) -> Any:
    operation, given = step.settings["operation"], step.settings["input"]
    if not isinstance(given, list):
        return operation.run(dataclasses.replace(step, settings=given))
    done = [operation.run(dataclasses.replace(step, settings=one)) for one in given]
    return {name: [one[name] for one in done] for name in operation.result.properties}


TOOL = StepKind(
    name="tool", version=1, by="program", label=lambda: tr("应用操作"), text=lambda: tr("执行应用自带的一项操作"),
    settings={"operation": Setting(Refers("operation")), "input": Setting(Worked(_input, named=True))},
    # For a list, every field of the operation's result is a list in the same order.
    result=_result, needs=_needs, exports=_exports, run=_run,
)
