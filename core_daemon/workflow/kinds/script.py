"""A script of the package in a process of its own: `def run(values, files, out)`, which returns the declared result.

`values` are plain, `files` are paths or lists of paths, None for a file that is missing, `out` is a folder. A file in the result is a path relative to `out`, or one
of the files that were given. The lists below catch mistakes, not malice: a script may do what the person may do."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from ...i18n import tr
from ..package import types as t
from .base import Declares, Fixed, Packs, Setting, StepKind, Worked

LONGEST = 60  # minutes; longer work is cut into the entries of a `run` step

# Part of Python and harmless. What is in no list here is refused.
FREE = frozenset("""
__future__ abc array base64 binascii bisect bz2 calendar cmath codecs collections colorsys contextlib copy csv dataclasses datetime
decimal difflib enum errno fractions functools gc glob graphlib gzip hashlib heapq html inspect io itertools json keyword logging lzma
math numbers operator pathlib platform pprint queue random re reprlib secrets shutil stat statistics string struct sys tarfile tempfile
textwrap threading time timeit tomllib traceback types typing unicodedata uuid warnings wave weakref xml zipfile zlib zoneinfo
""".split())
# Beside Python itself, by where the script runs.
ALSO = {"python": frozenset({"numpy", "scipy", "PIL", "cv2", "soundfile"}),
        "blender": frozenset({"numpy", "bpy", "bmesh", "mathutils", "bpy_extras"})}
# Reach the network, start programs or load native code. A package names them in `modules`, and the page tells the person.
GUARDED = frozenset("""
asyncio ctypes concurrent ftplib http imaplib mmap multiprocessing os poplib pty selectors signal smtplib socket socketserver ssl
subprocess urllib webbrowser xmlrpc
""".split())
EVALUATES = frozenset({"eval", "exec", "compile", "__import__"})
ARGUMENTS = ("values", "files", "out")


@dataclass(frozen=True)
class Source:
    """What the text of a script says of itself."""

    imports: tuple[tuple[int, str], ...]  # line, first part of the module
    evaluates: tuple[tuple[int, str], ...]
    runs: bool  # has `def run(values, files, out)`


def read_source(text: str) -> Source:
    """Raises ValueError when it is no Python."""
    try:
        tree = ast.parse(text, feature_version=(3, 11))
    except SyntaxError as exc:
        raise ValueError(f"line {exc.lineno}: {exc.msg}") from None
    except (RecursionError, MemoryError):
        raise ValueError("nested too deeply") from None
    imports, evaluates = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports += [(node.lineno, name.name.split(".")[0]) for name in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.lineno, "." * node.level + (node.module or "").split(".")[0]))
        elif isinstance(node, ast.Name) and node.id in EVALUATES:
            evaluates.append((node.lineno, node.id))
    runs = any(isinstance(node, ast.FunctionDef) and node.name == "run" and tuple(a.arg for a in node.args.args) == ARGUMENTS
               and not (node.args.posonlyargs or node.args.kwonlyargs or node.args.vararg or node.args.kwarg) for node in tree.body)
    return Source(tuple(dict.fromkeys(imports)), tuple(evaluates), runs)


SCRIPT = StepKind(
    name="script", version=1, by="program", early=True, label=lambda: tr("计算"), text=lambda: tr("在单独的进程里运行工作流自带的脚本"),
    settings={
        "script": Setting(Packs("script", runs_in="in")),
        "in": Setting(Fixed(t.choice("python", "blender"))),
        "values": Setting(Worked(t.named(t.DATA.or_null()), named=True), default={}),
        "files": Setting(Worked(t.named(t.handed(*t.FILES, "folder").or_null()), named=True), default={}),
        "result": Setting(Declares(files=True)),
        "minutes": Setting(Fixed(t.Type("number", least=0.1, most=LONGEST)), default=5),
    },
    result=lambda written: written.type("result"),
    needs=lambda written: (("blender",),) if written.plain("in") == "blender" else (),
)
