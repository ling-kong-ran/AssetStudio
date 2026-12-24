"""References of an interface document to its own tables: finding them, and following a new name."""

from __future__ import annotations

from typing import Any, Callable

from .schema import (ARTBOARD, COMMON, CONTROL, GRADIENT, PATCH, ROLES, STATE, TEXT_STYLE, TYPES)

# Kinds of fields that name an entry of a table. The first two write it as "$name".
KINDS = {"tone": "colors", "paint": "colors", "stops": "colors", "backdrop": "colors", "amount": "numbers", "size": "numbers", "sides": "numbers",
         "corners": "numbers", "gaps": "numbers", "limits": "numbers", "style": "textStyles", "font": "fonts", "key": "texts", "component": "components"}


def _by_field() -> dict[str, str]:
    """Name of a field to the table it names entries of. A field name means the same everywhere in the format."""
    out: dict[str, str] = {}

    def look(fields):
        for name, spec in fields.items():
            table = KINDS.get(spec["type"])
            if table and out.setdefault(name, table) != table:
                raise ValueError(f"{name} names entries of {out[name]} and of {table}")
            look(spec.get("fields", {}))

    for fields in (ARTBOARD, COMMON, CONTROL, GRADIENT, PATCH, STATE, TEXT_STYLE, *TYPES.values(), *ROLES.values()):
        look(fields)
    return out


FIELDS = _by_field()


def mapped(value: Any, change: Callable[[str, str], str], field: str = "") -> Any:
    """A copy in which every reference is what `change(table, name)` makes of it."""
    if isinstance(value, dict):
        return {name: mapped(inner, change, name) for name, inner in value.items()}
    table = FIELDS.get(field)
    if isinstance(value, list):
        return [mapped(inner, change, "" if isinstance(inner, dict) else field) for inner in value]
    if table is None or not isinstance(value, str):
        return value
    if table in ("colors", "numbers"):
        return "$" + change(table, value[1:]) if value.startswith("$") else value
    return change(table, value)


def renamed(document: dict[str, Any], table: str, old: str, new: str) -> None:
    """Gives an entry of `colors`, `numbers`, `fonts` or `textStyles` another name, there and wherever it is used."""
    def change(where, name):
        return new if (where, name) == (table, old) else name

    for part in ("components", "artboards", "textStyles"):
        document[part] = mapped(document[part], change)
    document[table] = {change(table, name): value for name, value in document[table].items()}
