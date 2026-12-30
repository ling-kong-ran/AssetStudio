"""Static checks of Python that is not ours: what an agent writes for Blender, and the scripts of a workflow package.

**What an agent writes** is checked before Blender sees it.

The modelling tools execute agent-written Python inside Blender with the user's privileges. This check
parses the program with `ast` and rejects what a modelling script has no use for: imports outside a short
list, `eval`/`exec`/`open` and friends, dunder attribute walks, the module attributes Blender leaks
(`bpy.utils._os`), its script, add-on, handler, driver and text-block hooks, its file import/export
operators and the numpy functions that write files.

It stops mistakes and plain attempts. It is NOT a security boundary: Python is too dynamic for a static
check to be complete (see docs/AGENT_SCRIPT_CHECK.md for the bypasses considered and what each check does).

**A script of a workflow package** (`read_source`) is written by us and signed with the package. It may do much more, and the check is
made when the package is read: which modules it imports, whether it runs texts as programs, whether it has the function that is called.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .store import Problem

CODE = "SCRIPT_NOT_ALLOWED"

# Pure-computation modules plus Blender's own and this app's helper modules (measured: real scripts import
# math, numpy, bpy, mathutils, bmesh, studio_forms and studio_views).
ALLOWED_MODULES = frozenset({
    "bpy", "bmesh", "mathutils", "math", "cmath", "random", "numpy", "colorsys", "itertools",
    "functools", "collections", "operator", "copy", "typing", "dataclasses", "enum", "statistics", "heapq",
    "bisect", "string", "textwrap", "fractions",
    "studio_forms", "studio_views", "studio_uv", "studio_bakes", "studio_materials", "studio_painted_surface", "__future__",
})
# numpy submodules reach into files, C libraries or the build system.
ALLOWED_NUMPY_SUBMODULES = frozenset({"linalg", "random"})

FORBIDDEN_CALLS = {
    "eval": "evaluate expressions", "exec": "run code", "compile": "compile code", "__import__": "import by name",
    "open": "open files", "input": "read input", "breakpoint": "start a debugger", "help": "start help",
    "exit": "exit", "quit": "quit", "vars": "read namespaces", "locals": "read namespaces",
    "getattr": "look up an attribute by a built name", "hasattr": "look up an attribute by a built name",
    "delattr": "delete an attribute by a built name", "memoryview": "map raw memory",
    "globals": "read namespaces (only `globals().get(\"PARAMS\", {})` is allowed)",
}
SAFE_DUNDER_ATTRS = frozenset({"__init__", "__name__", "__doc__"})
SAFE_DUNDER_NAMES = frozenset({"__name__"})

# Modules that Blender's own Python modules import and so expose as attributes (`bpy.utils._os`), and the
# standard modules that run processes, open sockets or load code.
LEAKED_MODULES = frozenset({
    "os", "_os", "sys", "_sys", "subprocess", "_subprocess", "importlib", "_importlib", "builtins", "_builtins",
    "ctypes", "_ctypes", "socket", "_socket", "shutil", "pathlib", "io", "_io", "posix", "nt", "pickle", "marshal",
    "runpy", "imp", "codeop", "sysconfig", "platform", "webbrowser", "urllib", "http", "ftplib", "smtplib",
    "tempfile", "threading", "_thread", "multiprocessing", "atexit", "inspect", "pkgutil",
    "zipimport", "zipfile", "tarfile", "ssl", "asyncio", "concurrent", "_bpy",
    "bpy_types", "_bpy_types", "addon_utils", "bl_ext", "bl_ui", "bl_operators", "bl_app_override", "bl_i18n_utils",
    "bl_rna_utils", "bl_keymap_utils", "bl_previews_utils", "bl_pkg", "sitecustomize",
})
# Frame and code-object walks that reach globals without a dunder.
FRAME_ATTRS = frozenset({
    "tb_frame", "tb_next", "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "gi_frame", "gi_code",
    "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code", "func_globals", "mro",
})
# Blender's script, add-on, handler, driver and text-block hooks, and path-based writers.
HOOK_ATTRS = {
    "execfile": "execute a file", "load_scripts": "load scripts", "driver_namespace": "register driver code",
    "handlers": "register callbacks that outlive the script", "drivers": "attach driver expressions",
    "driver_add": "attach driver expressions", "texts": "use text blocks (they can hold code)",
    "addons": "touch add-ons", "addon_enable": "enable add-ons", "addon_disable": "disable add-ons",
    "addon_install": "install add-ons", "addon_remove": "remove add-ons", "addon_refresh": "refresh add-ons",
    "preferences": "change user preferences", "use_scripts_auto_execute": "change script auto-execution",
    "libraries": "link or append other .blend files", "url_open": "open a URL", "url_open_preset": "open a URL",
    "save": "write a file", "save_render": "write a file", "save_as_mainfile": "write a .blend file",
    "save_mainfile": "write a .blend file", "write": "write a file", "write_still": "write rendered images",
    "savez": "write a file", "savez_compressed": "write a file", "savetxt": "write a file", "tofile": "write a file",
    "memmap": "map a file", "fromfile": "read a file by path", "loadtxt": "read a file by path",
    "genfromtxt": "read a file by path", "fromregex": "read a file by path", "ctypeslib": "load C libraries",
    "f2py": "build native code", "open_memmap": "map a file", "as_strided": "read raw memory",
    "stride_tricks": "read raw memory", "distutils": "run the build system", "DataSource": "download or open files",
    "exec": "run code", "eval": "evaluate expressions", "play_rendered_anim": "launch an external player",
}
# `bpy.ops.<namespace>` that run scripts, open or write files, or change the application.
FORBIDDEN_OPS_NAMESPACES = frozenset({
    "wm", "script", "text", "file", "preferences", "sound", "clip", "font", "cachefile", "outliner", "extensions",
})
IMPORT_EXPORT = re.compile(r"^(import|export)_")
FORMAT_WALK = re.compile(r"\{[^{}]*\.__\w+__")
DUNDER_STRING = re.compile(r"^__\w+__$")

ALLOWED_RULE = (
    "Allowed imports: bpy, bmesh, mathutils, math, random, numpy, studio_forms (and a few pure-computation "
    "modules, see docs/AGENT_SCRIPT_CHECK.md). Do not use open/eval/exec/getattr, dunder attributes, os/sys, bpy.ops.wm/script/import_*/export_*, "
    "handlers, drivers or text blocks."
)


class _Violations:
    def __init__(self) -> None:
        self.items: list[tuple[int, str, str]] = []

    def add(self, node: ast.AST, what: str, use: str) -> None:
        self.items.append((getattr(node, "lineno", 0), what, use))


class _Checker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.found = _Violations()
        self.allowed_globals: set[int] = set()

    # --- imports -----------------------------------------------------------
    def _module(self, node: ast.AST, dotted: str) -> None:
        parts = dotted.split(".")
        top = parts[0]
        if top not in ALLOWED_MODULES:
            self.found.add(node, f"`import {dotted}` is not allowed", "a modelling script needs bpy, bmesh, mathutils, math, random, numpy and studio_forms only")
            return
        if top == "numpy" and len(parts) > 1 and parts[1] not in ALLOWED_NUMPY_SUBMODULES:
            self.found.add(node, f"`import {dotted}` is not allowed", "use numpy, numpy.linalg or numpy.random")
        for before, part in zip(parts, parts[1:]):
            self._attr_name(node, part)
            if before == "ops":
                self._ops_member(node, part)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._module(node, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.found.add(node, "relative imports are not allowed", "import from bpy, bmesh, mathutils, math, random, numpy or studio_forms")
            return
        self._module(node, node.module or "")
        for alias in node.names:
            if alias.name != "*":
                self._attr_name(node, alias.name)
                if (node.module or "").split(".")[-1] == "ops":
                    self._ops_member(node, alias.name)

    # --- names and attributes ---------------------------------------------
    def _attr_name(self, node: ast.AST, attr: str) -> None:
        if attr.startswith("__") and attr.endswith("__") and attr not in SAFE_DUNDER_ATTRS:
            self.found.add(node, f"the dunder name `{attr}` is not allowed", "use the public bpy/bmesh/mathutils API instead of walking Python internals")
        elif attr in LEAKED_MODULES:
            self.found.add(node, f"`{attr}` (a system module) is not allowed", "files, processes and the network are not available to a modelling script")
        elif attr in FRAME_ATTRS:
            self.found.add(node, f"`{attr}` is not allowed", "frames and code objects are not available to a modelling script")
        elif attr in HOOK_ATTRS and attr not in ("exec", "eval"):
            self.found.add(node, f"`{attr}` is not allowed", f"a modelling script must not {HOOK_ATTRS[attr]}; build the geometry with bpy, bmesh or studio_forms and let the app export it")

    def _ops_member(self, node: ast.AST, attr: str) -> None:
        if attr in FORBIDDEN_OPS_NAMESPACES:
            self.found.add(node, f"`bpy.ops.{attr}` is not allowed", "it runs scripts, opens or writes files or changes the application; use bpy.ops.object, bpy.ops.mesh, bmesh or studio_forms")
        elif IMPORT_EXPORT.match(attr):
            self.found.add(node, f"`bpy.ops.{attr}` is not allowed", "files are imported and exported by the app, not by the script")
        elif attr == "image":
            self.found.add(node, "`bpy.ops.image` is not allowed", "it saves and opens files; use bpy.data.images from the job directory")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if attr in ("exec", "eval"):
            self.found.add(node, f"`.{attr}` is not allowed", "do not evaluate code")
        else:
            self._attr_name(node, attr)
        base = node.value
        base_name = base.attr if isinstance(base, ast.Attribute) else base.id if isinstance(base, ast.Name) else ""
        if base_name == "ops":
            self._ops_member(node, attr)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        name = node.id
        if name in FORBIDDEN_CALLS:
            if name == "globals" and id(node) in self.allowed_globals:
                return
            self.found.add(node, f"`{name}` is not allowed", f"a modelling script has no use to {FORBIDDEN_CALLS[name]}")
        elif name.startswith("__") and name.endswith("__") and name not in SAFE_DUNDER_NAMES:
            self.found.add(node, f"the dunder name `{name}` is not allowed", "use the public bpy/bmesh/mathutils API")

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            if DUNDER_STRING.match(node.value) and node.value != "__main__":
                self.found.add(node, f"the string \"{node.value}\" is not allowed", "dunder names are not available to a modelling script")
            elif FORMAT_WALK.search(node.value):
                self.found.add(node, "a format string that walks dunder attributes is not allowed", "format plain values")

    # --- calls -------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "get" and isinstance(func.value, ast.Call):
            inner = func.value
            if (
                isinstance(inner.func, ast.Name) and inner.func.id == "globals" and not inner.args and not inner.keywords
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                and not node.args[0].value.startswith("__")
            ):
                self.allowed_globals.add(id(inner.func))
        if isinstance(func, ast.Name) and func.id in ("setattr", "getattr", "hasattr", "delattr") and len(node.args) >= 2:
            name_arg = node.args[1]
            if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
                self._attr_name(node, name_arg.value)
            elif func.id == "setattr":
                pass  # measured: real scripts set modifier properties by a loop variable; a write cannot reach a dunder read
            # getattr/hasattr/delattr are rejected as names already
        for keyword in node.keywords:
            if keyword.arg == "allow_pickle" and not (isinstance(keyword.value, ast.Constant) and keyword.value.value is False):
                self.found.add(node, "`allow_pickle=` is not allowed", "pickled arrays run code when loaded; leave allow_pickle at its default")
            if keyword.arg in ("write_still", "animation") and not (
                isinstance(keyword.value, ast.Constant) and keyword.value.value is False
            ):
                self.found.add(node, f"`{keyword.arg}=` in a render call is not allowed", "renders are written by the app, not by the script")
        self.generic_visit(node)


def violations(code: str) -> list[tuple[int, str, str]]:
    """`[(line, what, use instead)]`, empty when the script passes. A script that does not parse is a violation:
    letting it through would run it unchecked wherever Blender's Python accepts syntax this one does not."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        return [(getattr(exc, "lineno", None) or 0, f"the script does not parse ({getattr(exc, 'msg', None) or exc})", "fix the syntax")]
    checker = _Checker()
    checker.visit(tree)
    seen: set[tuple[int, str]] = set()
    out = []
    for line, what, use in sorted(checker.found.items, key=lambda v: v[0]):
        if (line, what) not in seen:
            seen.add((line, what))
            out.append((line, what, use))
    return out


def check_blender_script(code: str) -> None:
    """Raise a 422 `SCRIPT_NOT_ALLOWED` naming each line, what is not allowed and what to use instead."""
    found = violations(code)
    if not found:
        return
    shown = "; ".join(f"line {line}: {what}, {use}" for line, what, use in found[:6])
    more = f" (and {len(found) - 6} more)" if len(found) > 6 else ""
    raise Problem(
        422,
        f"The script was not run: {shown}{more}. {ALLOWED_RULE}",
        code=CODE,
    )


# ---------------------------------------------------------------- the scripts of workflow packages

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


def python_script_modules(platform: str) -> frozenset[str]:
    """Modules the frozen interpreter must provide. Package declarations themselves are portable."""
    modules = FREE | GUARDED | ALSO["python"]
    # Windows ships pty.py but not its Unix-only native dependency termios.
    return modules - {"pty"} if platform == "win32" else modules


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
