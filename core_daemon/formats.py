"""A format declared once as tables of fields, for designs a model writes.

Checking, the text that explains the format to the model and what a panel shows are read from the same tables. A field
is needed unless it is optional; leaving an optional field out means that thing is not done. Everything wrong is
reported with its place, so that the author can put it right in one go.

A bound stands only where something needs it, and its help says what; None is no bound. It may be a function, for one that a
person can change (`const.py`): it is asked at every use.
"""

from __future__ import annotations

import contextlib
import math
import re

from .i18n import tr

HEX = re.compile(r"#[0-9a-fA-F]{6}")
EASES = ("linear", "in", "out", "smooth", "hold")
FARTHEST = 1e9  # either side of 0: files and graphics cards keep seven digits of a number, so beyond this not even its hundreds are right


class SpecError(ValueError):
    """A value outside the contract. `path` locates it, for example layers[2].particles.speed."""

    def __init__(self, path: str, message: str):
        super().__init__(f"{path}: {message}")
        self.path, self.message = path, message


# -------------------------------------------------------------------------------------------------------------- declarations
def bounds(spec):
    """Between which values a field lies now, None where nothing ends it."""
    return tuple(bound() if callable(bound) else bound for bound in (spec["min"], spec["max"]))


def plain(spec):
    """Tables as data, for a panel or a model of another language. A bound that is not there is left out."""
    if isinstance(spec, dict):
        return {key: plain(value) for key, value in spec.items() if value is not None or key not in ("min", "max")}
    return [plain(value) for value in spec] if isinstance(spec, (list, tuple)) else spec() if callable(spec) else spec


def number(lo, hi, help, unit="", **k):
    return dict(type="number", min=lo, max=hi, help=help, unit=unit, **k)


def integer(lo, hi, help, unit="", **k):
    return dict(type="integer", min=lo, max=hi, help=help, unit=unit, **k)


def curve(lo, hi, help, unit="", **k):
    return dict(type="curve", min=lo, max=hi, help=help, unit=unit, **k)


def span(lo, hi, help, unit="", **k):
    return dict(type="range", min=lo, max=hi, help=help, unit=unit, **k)


def track(lo, hi, size, help, unit="", **k):
    return dict(type="track", min=lo, max=hi, size=size, help=help, unit=unit, **k)


def vector(lo, hi, size, help, unit="", **k):
    """`whole`: whole numbers only. `rising`: the second is not below the first."""
    return dict(type="vector", min=lo, max=hi, size=size, help=help, unit=unit, **k)


def choice(options, help, **k):
    return dict(type="choice", options=list(options), help=help, **k)


def flag(help, **k):
    return dict(type="flag", help=help, **k)


def gradient(help, **k):
    return dict(type="gradient", help=help, **k)


def group(fields, help, **k):
    """`called`: the text for the model has only this name where the group stands; whoever writes that text explains it once."""
    return dict(type="group", fields=fields, help=help, **k)


def variant(options, help, more=None, **k):
    """An object whose `type` picks one of several field sets. `more`: those that only this one has beside `options`, when these are
    explained elsewhere (`called`)."""
    return dict(type="variant", options={**options, **(more or {})}, help=help, **({"more": list(more)} if more else {}), **k)


def rows(fields, most, help, **k):
    """`most` None: as many as wanted. `once` is a field that no two rows may have in common. `kinds` are the fields a row has beside these because of its `type`."""
    return dict(type="rows", fields=fields, most=most, help=help, **k)


def fields_of(spec, row):
    """The fields that one row of a list has."""
    kind = row.get("type") if isinstance(row, dict) else None
    return {**spec["fields"], **(spec.get("kinds", {}).get(kind, {}) if isinstance(kind, str) else {})}


def points(size, least, most, lo, hi, help, unit="", **k):
    """`most` None: as many as wanted."""
    return dict(type="points", size=size, least=least, most=most, min=lo, max=hi, help=help, unit=unit, **k)


def ref(kind, said, help, **k):
    """The name of something else in the design. The format it belongs to checks it: ctx["refs"][kind]."""
    return dict(type=kind, said=said, help=help, **k)


def text(most, help, **k):
    """`most` None: as long as wanted, for what a person says or names."""
    return dict(type="text", most=most, help=help, **k)


# -------------------------------------------------------------------------------------------------------------- checking
def fail(path, message):
    raise SpecError(path, message)


def real(value, lo, hi, path, whole=False):
    if type(value) not in ((int,) if whole else (int, float)) or type(value) is float and not math.isfinite(value):
        fail(path, tr("需要整数") if whole else tr("需要数字"))
    lo, hi = bounds({"min": lo, "max": hi})
    under, over = lo is not None and value < lo, hi is not None and value > hi
    if (under or over) and None not in (lo, hi):
        fail(path, tr("需要在 {low} 到 {high} 之间", low=f"{lo:g}", high=f"{hi:g}"))
    if under or over:
        fail(path, tr("不能小于 {low}", low=f"{lo:g}") if under else tr("不能大于 {high}", high=f"{hi:g}"))
    if abs(value) > FARTHEST:
        fail(path, tr("数字太大：文件和显卡只保留七位有效数字，最多 {most}", most=f"{FARTHEST:g}"))
    return value


def within(size, spec):
    return spec["most"] is None or size <= spec["most"]


def times(keys, path):
    if not isinstance(keys, list) or not keys:
        fail(path, "需要至少 1 个关键点")
    last = -1.0
    for i, key in enumerate(keys):
        if not isinstance(key, list) or len(key) < 2:
            fail(f"{path}[{i}]", "关键点写成 [时间, 值]")
        t = real(key[0], 0, 1, f"{path}[{i}][0]")
        if t <= last:
            fail(f"{path}[{i}][0]", tr("时间必须递增"))
        last = t


def _known(value, allowed, path):
    if not isinstance(value, dict):
        fail(path, "需要对象")
    extra = sorted(set(value) - set(allowed))
    if extra:
        fail(path, f"不认识的字段 {', '.join(extra)}；可用 {', '.join(allowed)}")


def keys_of(value, allowed, needed, path):
    _known(value, allowed, path)
    _complete(value, needed, path)


def _complete(value, needed, path):
    missing = [k for k in needed if k not in value]
    if missing:
        fail(path, f"缺少字段 {', '.join(missing)}")


def check(value, spec, path, ctx):
    """`ctx`: "null" says whether null leaves out an optional field, which the text for the model then has to say too; "found"
    collects the problems of single fields, "refs" checks the format's own kinds."""
    kind, null = spec["type"], ctx["null"]
    if value is None and (spec.get("optional") or spec.get("nullable")):
        if not null and not spec.get("nullable"):
            fail(path, "不能是 null；不需要时去掉这一项")
        return
    if kind in ("number", "integer"):
        real(value, spec["min"], spec["max"], path, kind == "integer")
    elif kind == "flag":
        if type(value) is not bool:
            fail(path, "需要 true 或 false")
    elif kind == "choice":
        if value not in spec["options"]:
            fail(path, f"只能是 {', '.join(spec['options'])}")
    elif kind == "text":
        if not isinstance(value, str) or not value.strip() or not within(len(value), spec):
            fail(path, tr("需要 1 到 {most} 个字符", most=spec["most"]) if spec["most"] else tr("不能是空的"))
        try:
            value.encode()
        except UnicodeEncodeError:
            fail(path, "有一个字符只剩一半")  # half of an emoji can neither be stored nor sent
    elif kind == "vector":
        if not isinstance(value, list) or len(value) != spec["size"]:
            fail(path, f"需要 {spec['size']} 个数字")
        for i, v in enumerate(value):
            real(v, spec["min"], spec["max"], f"{path}[{i}]", spec.get("whole", False))
        if spec.get("rising") and value[0] > value[1]:
            fail(path, tr("起点不能大于终点"))
    elif kind == "range":
        pair = value if isinstance(value, list) else [value, value]
        if len(pair) != 2:
            fail(path, "需要一个数字或 [最小, 最大]")
        for i, v in enumerate(pair):
            real(v, spec["min"], spec["max"], f"{path}[{i}]")
        if pair[0] > pair[1]:
            fail(path, tr("最小值不能大于最大值"))
    elif kind == "curve":
        if not isinstance(value, list):
            real(value, spec["min"], spec["max"], path)
            return
        times(value, path)
        for i, key in enumerate(value):
            if len(key) != 2:
                fail(f"{path}[{i}]", "关键点写成 [时间, 值]")
            real(key[1], spec["min"], spec["max"], f"{path}[{i}][1]")
    elif kind == "track":
        size = spec["size"]

        def one(v, where):
            if size == 1:
                real(v, spec["min"], spec["max"], where)
            else:
                check(v, dict(type="vector", min=spec["min"], max=spec["max"], size=size), where, ctx)

        if size == 1 and not isinstance(value, list) or size > 1 and isinstance(value, list) and value and not isinstance(value[0], list):
            one(value, path)
            return
        times(value, path)
        for i, key in enumerate(value):
            one(key[1], f"{path}[{i}][1]")
            if len(key) > 3 or len(key) == 3 and key[2] not in EASES:
                fail(f"{path}[{i}][2]", f"过渡方式只能是 {', '.join(EASES)}")
    elif kind == "color":
        if not isinstance(value, str) or not HEX.fullmatch(value):
            fail(path, "颜色写成 #RRGGBB")
    elif kind == "gradient":
        times(value, path)
        for i, key in enumerate(value):
            if len(key) != 2 or not isinstance(key[1], str) or not HEX.fullmatch(key[1]):
                fail(f"{path}[{i}]", "颜色写成 [位置, \"#rrggbb\"]")
    elif kind == "points":
        if not isinstance(value, list) or not (spec["least"] <= len(value) and within(len(value), spec)):
            fail(path, f"需要 {spec['least']} 到 {spec['most']} 个点" if spec["most"] else f"需要至少 {spec['least']} 个点")
        for i, p in enumerate(value):
            check(p, dict(type="vector", min=spec["min"], max=spec["max"], size=spec["size"]), f"{path}[{i}]", ctx)
    elif kind == "rows":
        least = spec.get("least", 1)
        if not isinstance(value, list) or not (least <= len(value) and within(len(value), spec)):
            fail(path, tr("需要 {least} 到 {most} 项", least=least, most=spec["most"]) if spec["most"] else tr("需要至少 {least} 项", least=least))
        for i, row in enumerate(value):
            check_fields(row, fields_of(spec, row), f"{path}[{i}]", ctx)
        if once := spec.get("once"):
            seen = set()
            for i, one in enumerate(row[once] for row in value if once in row):
                if one in seen:
                    fail(f"{path}[{i}].{once}", tr("{name} 重复", name=one))
                seen.add(one)
    elif kind == "group":
        check_fields(value, spec["fields"], path, ctx)
    elif kind == "variant":
        if not isinstance(value, dict) or not isinstance(value.get("type"), str) or value["type"] not in spec["options"]:
            fail(f"{path}.type", f"只能是 {', '.join(spec['options'])}")
        check_fields({k: v for k, v in value.items() if k != "type"}, spec["options"][value["type"]], path, ctx)
    else:
        ctx["refs"][kind](value, spec, path, ctx)


def check_fields(value, fields, path, ctx):
    """A missing field ends the check of this object, because the check of another one may need it."""
    if not isinstance(value, dict):
        fail(path, "需要对象")
    with noting(ctx.get("found")):
        _known(value, fields, path)
    _complete(value, [k for k, s in fields.items() if not s.get("optional") and not s.get("nullable")], path)
    for key, item in value.items():
        if key in fields:
            with noting(ctx.get("found")):
                check(item, fields[key], f"{path}.{key}", ctx)


@contextlib.contextmanager
def noting(found):
    """Collects a problem into `found` and goes on, or lets it pass when nothing collects."""
    try:
        yield
    except SpecError as exc:
        if found is None:
            raise
        found.append(exc)


# -------------------------------------------------------------------------------------------------------------- in words
def limits(spec):
    unit = f" {spec['unit']}" if spec.get("unit") else ""
    low, high = bounds(spec)
    if low is None and high is None:
        return f"without limits{', in' + unit if unit else ''}"
    return (f"{low:g} or more" if high is None else f"{high:g} or less" if low is None else f"{low:g}..{high:g}") + unit


def words(spec, depth):
    """One field as text for the model that designs. Written from the definitions above, so it cannot disagree with them."""
    kind, pad = spec["type"], "  " * depth
    note = f"  // {spec['help']}" if spec.get("help") else ""
    if kind in ("number", "integer", "curve", "range"):
        return f"{'span' if kind == 'range' else kind} {limits(spec)}{note}"
    if kind in ("track", "vector"):
        return f"{kind}{spec['size'] if spec['size'] > 1 else ''} {'of whole numbers ' if spec.get('whole') else ''}{limits(spec)}{note}"
    if kind == "points":
        many = f"{spec['least']} or more" if spec["most"] is None else f"{spec['least']}..{spec['most']}"
        return f"points{spec['size']}, {many} of them, {limits(spec)}{note}"
    if kind == "choice":
        return " | ".join(f'"{o}"' for o in spec["options"]) + note
    if kind == "text":
        return ("text" if spec["most"] is None else f"text up to {spec['most']} characters") + note
    if kind == "group":
        if spec.get("called"):
            return f"{spec['called']}{note}"
        return "{" + note + "\n" + fields_in_words(spec["fields"], depth + 1) + f"\n{pad}}}"
    if kind == "rows":
        kinds = f"\n{pad}  and by type\n" + options_in_words(spec["kinds"], depth + 2) if "kinds" in spec else ""
        return f"list of {spec.get('least', 1)}{' or more' if spec['most'] is None else '..' + str(spec['most'])} {{" + note + "\n" + fields_in_words(spec["fields"], depth + 1) + kinds + f"\n{pad}}}"
    if kind == "variant":
        if spec.get("called"):
            own = {name: spec["options"][name] for name in spec.get("more", ())}
            return f"{spec['called']}{' or one of these' if own else ''}{note}" + ("\n" + options_in_words(own, depth + 1) if own else "")
        return f"object with type{note}\n" + options_in_words(spec["options"], depth + 1)
    if "said" in spec:
        return spec["said"] + note
    return {"flag": "true | false", "gradient": "gradient", "color": '"#RRGGBB"'}[kind] + note


def options_in_words(options, depth):
    pad = "  " * depth
    return "\n".join(f'{pad}"{name}"' + (":\n" + fields_in_words(fields, depth + 1) if fields else "") for name, fields in options.items())


def fields_in_words(fields, depth=0):
    pad = "  " * depth
    return "\n".join(f"{pad}{name}{'?' if spec.get('optional') else ''}: {words(spec, depth)}" for name, spec in fields.items())
