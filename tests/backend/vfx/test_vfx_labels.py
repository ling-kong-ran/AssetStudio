"""The forms of the effect workshop are built from the format; every name in it has a label in the interface."""

import re

from places import ROOT

from core_daemon.vfx import schema

SOURCE = (ROOT / "src" / "vfxLabels.ts").read_text(encoding="utf-8")


def table(name):
    body = re.search(rf"const {name}: Record<string, \(\) => string> = \{{(.*?)\n\}};", SOURCE, re.S)[1]
    return set(re.findall(r'^  "?([\w./]+)"?: \(\) =>', body, re.M))


def walk(fields, owner, seen):
    for name, spec in fields.items():
        here = (*owner, name)
        seen["fields"].add(here)
        if spec.get("unit"):
            seen["units"].add(spec["unit"])
        if spec["type"] == "choice":
            seen["options"].update(f"{name}.{o}" for o in spec["options"])
        elif spec["type"] in ("group", "rows"):
            walk(spec["fields"], here, seen)
        elif spec["type"] == "variant":
            for option, inner in spec["options"].items():
                seen["options"].add(f"{name}.{option}")
                walk(inner, (*here, option), seen)


def test_every_name_of_the_format_has_a_label_and_no_label_is_left_over():
    seen = {"fields": set(), "options": set(), "units": set()}
    walk(schema.DESIGN, ("design",), seen)
    walk(schema.PHASE, ("phase",), seen)
    walk(schema.POINT, ("point",), seen)
    walk(schema.BODY, ("body",), seen)
    walk(schema.COMMON, ("layer",), seen)
    for kind, fields in schema.KINDS.items():
        walk(fields, (kind,), seen)
    labels, used = table("FIELDS"), set()
    for path in seen["fields"]:
        found = next((".".join(path[i:]) for i in range(len(path)) if ".".join(path[i:]) in labels), None)
        assert found, f"no label for {'.'.join(path)}"
        used.add(found)
    assert labels == used
    patterns = {f"{field}.{name}" for field in ("mask", "base") for name in table("PATTERNS")}
    assert patterns.isdisjoint(table("OPTIONS"))
    assert table("OPTIONS") | patterns == seen["options"]
    assert table("UNITS") == seen["units"]
    assert table("KINDS") == set(schema.KINDS)
    assert table("EASES") == set(schema.EASES)
