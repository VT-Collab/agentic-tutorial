"""Run LLM-written code against the robot API.

Visitors steer the model (task text, corrections), so model code is untrusted. Layers:
1. The process that runs it holds no secrets: the server has no model keys (models run in the visitor's browser).
2. Code is checked before it runs (check()): no attributes starting with "_" (how Python sandbox
   escapes walk from any object to os.environ) and no dunder names; no file or ctypes attributes;
   no str.format (it can reach attributes from inside a string).
3. Builtins are a small whitelist; numpy is replaced by a numeric-only stand-in (no file I/O, no ctypes).
4. Deployment: workers run as an unprivileged user in a read-only container with no route out but the
   gateway (site/docker-compose.prod.yml).
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import math
import traceback
from types import SimpleNamespace

import numpy

from ..errors import Interrupted, Stopped

_SAFE = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance",
         "len", "list", "map", "max", "min", "print", "range", "reversed", "round", "set", "sorted",
         "str", "sum", "tuple", "zip", "ValueError", "KeyError", "IndexError", "TypeError", "Exception",
         "RuntimeError", "ZeroDivisionError", "True", "False", "None"]

# attributes that reach files, memory or Python internals from ordinary-looking objects
_BLOCKED_ATTRS = {
    "format", "format_map", "tofile", "dump", "dumps", "ctypes", "ctypeslib", "lib", "load", "loads", "save",
    "savez", "savez_compressed", "savetxt", "loadtxt", "fromfile", "genfromtxt", "memmap", "fromregex",
    "f_globals", "f_locals", "f_back", "gi_frame", "gi_code", "cr_frame", "tb_frame", "mro", "func_globals",
}

# numpy, numeric parts only
_NP_NAMES = [
    "array", "asarray", "zeros", "ones", "full", "eye", "linspace", "arange", "dot", "cross", "outer",
    "clip", "sqrt", "square", "exp", "log", "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2",
    "hypot", "deg2rad", "rad2deg", "radians", "degrees", "pi", "e", "inf", "mean", "median", "std", "sum",
    "prod", "abs", "absolute", "min", "max", "minimum", "maximum", "argmin", "argmax", "round", "floor",
    "ceil", "sign", "where", "isclose", "allclose", "concatenate", "stack", "vstack", "hstack", "interp",
    "cumsum", "diff", "sort", "argsort", "unwrap", "float64", "int64",
]
np = SimpleNamespace(**{n: getattr(numpy, n) for n in _NP_NAMES},
                     linalg=SimpleNamespace(norm=numpy.linalg.norm, inv=numpy.linalg.inv, det=numpy.linalg.det,
                                            solve=numpy.linalg.solve))
_ALLOWED_IMPORTS = {"math": math, "numpy": np}


class UnsafeCode(Exception):
    """Model code used something the sandbox does not allow."""


def check(code: str) -> None:
    """Reject code that could reach outside the robot API. Raises UnsafeCode with a readable reason."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCode(f"syntax error: {e.msg} (line {e.lineno})") from None
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.Attribute):
            name = node.attr
            if name in _BLOCKED_ATTRS:
                raise UnsafeCode(f"'.{name}' is not allowed here (line {node.lineno})")
        elif isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, ast.alias):
            name = node.name
        # attributes: nothing private (that is how escapes walk to os.environ); names: no dunders
        bad = name and (name.startswith("_") if isinstance(node, ast.Attribute) else name.startswith("__"))
        if bad:
            raise UnsafeCode(f"'{name}' is not allowed here (line {getattr(node, 'lineno', '?')})")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise UnsafeCode("global/nonlocal are not allowed")


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in _ALLOWED_IMPORTS:
        return _ALLOWED_IMPORTS[name]
    raise ImportError(f"import of {name!r} is not allowed; math and numpy (as np) are available")


def make_namespace(**extra) -> dict:
    b = {k: getattr(builtins, k) for k in _SAFE if hasattr(builtins, k)}
    b["__import__"] = _import
    return {"__builtins__": b, "math": math, "np": np, **extra}


def strip_fences(text: str) -> str:
    if "```" not in text:
        return text.strip()
    blocks = text.split("```")[1::2]
    code = "\n".join(b.split("\n", 1)[1] if b.split("\n", 1)[0].strip().isalpha() else b for b in blocks)
    return code.strip()


def run_code(code: str, ns: dict) -> tuple[str, str | None]:
    """Check, then execute code in ns. Returns (stdout, error or None). Interrupts propagate."""
    try:
        check(code)
    except UnsafeCode as e:
        return "", f"UnsafeCode: {e}"
    out = io.StringIO()
    err = None
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(code, "<llm>", "exec"), ns)
        except (Interrupted, Stopped):
            raise
        except Exception:
            tb = traceback.format_exc().splitlines()
            frames = [l for l in tb if "<llm>" in l]
            err = "\n".join(frames[-1:] + tb[-1:])
    return out.getvalue(), err
