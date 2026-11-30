"""Tools: Python functions whose signature and docstring are the description the model reads."""

from __future__ import annotations

import inspect
import re
import typing

_TYPES = {float: "number", int: "integer", str: "string", bool: "boolean", list: "array", dict: "object"}


def tool_schema(fn) -> dict:
    """A tool's description as the model reads it, built like transformers' get_json_schema: the docstring
    before "Args:" is the description, and each documented argument gets its type and description."""
    doc = inspect.getdoc(fn) or ""
    m = re.search(r"\n\s*Args:\s*\n", doc)
    description = (doc[:m.start()] if m else doc).strip()
    args = {}
    if m:
        for name, text in re.findall(r"^\s*(\w+)\s*:\s*(.*?)(?=^\s*\w+\s*:|\Z)", doc[m.end():], re.M | re.S):
            args[name] = re.sub(r"\s*\n+\s*", " ", text.strip())
    hints = typing.get_type_hints(fn)
    properties, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        properties[name] = {"type": _TYPES.get(hints.get(name), "string")}
        if name in args:
            properties[name]["description"] = args[name]
        if p.default is inspect.Parameter.empty:
            required.append(name)
    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": fn.__name__, "description": description, "parameters": parameters}}
