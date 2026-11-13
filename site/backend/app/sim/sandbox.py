"""Run LLM-written code against the robot API.

Restricted builtins only prevent accidents. The real boundary is the worker process
(rlimits, no secrets) and its container.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import math
import traceback

import numpy as np

from ..errors import Interrupted, Stopped

_ALLOWED_IMPORTS = {"math": math, "numpy": np}
_SAFE = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance",
         "len", "list", "map", "max", "min", "print", "range", "reversed", "round", "set", "sorted",
         "str", "sum", "tuple", "zip", "ValueError", "KeyError", "Exception", "True", "False", "None"]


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
    """Execute code in ns. Returns (stdout, error or None). Interrupts propagate."""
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
