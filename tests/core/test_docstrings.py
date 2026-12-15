"""
The docstrings of the documented API are numpydoc with Markdown.

The documentation (great-docs, ``docs/great-docs.yml``) parses docstrings with
griffe's numpy parser and renders their text as Markdown: reST field lists
(``:param x:``), Sphinx roles (``:func:`x```) and directives print as raw text,
and a function documented in prose only gets no parameter table. These tests
read the objects the API reference lists, and the public methods of its
classes, and fail on any of those.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import logging
import re
from pathlib import Path

import griffe
import pytest

GREAT_DOCS = Path(__file__).resolve().parents[2] / "docs" / "great-docs.yml"

FIELD_LIST = re.compile(r"^\s*:(param|type|returns?|rtype|raises?|yields?|ivar|var)\b")
SPHINX_ROLE = re.compile(r":(?:py:)?[a-z]+:`")
DIRECTIVE = re.compile(r"^\s*\.\. [a-z-]+::")
LITERAL_MARKER = re.compile(r"\S::\s*$")
PARAMETERS = re.compile(r"^Parameters\n-{3,}$", re.M)


def reference_names() -> list[str]:
    """The entries of the API reference (``reference: ... contents:``)."""
    if not GREAT_DOCS.is_file():
        pytest.skip(f"{GREAT_DOCS} is not here (the tests run outside the repository)")
    text = GREAT_DOCS.read_text()
    reference = text[text.index("\nreference:") :]
    return re.findall(r"^\s+- ([A-Za-z_][\w.]*)\s*$", reference, re.M)


def resolve(name: str):
    """The object ``aseis.<name>``: the longest importable module, then attributes."""
    parts = f"aseis.{name}".split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        for part in parts[i:]:
            obj = getattr(obj, part)
        return obj
    raise AssertionError(f"cannot import aseis.{name}")


def is_compiled(obj) -> bool:
    """A class of the extension module: documented from the Python source by
    static analysis, its constructor written out in the attribute docstring."""
    return getattr(obj, "__module__", "").startswith("aseis._aseis")


def documented_objects() -> list[tuple[str, object]]:
    """The listed objects, and the public functions defined in each listed
    class; a method with no docstring that overrides a base class method
    keeps the base class documentation and is left out of the reference."""
    out = []
    for name in reference_names():
        obj = resolve(name)
        if is_compiled(obj):
            continue
        out.append((name, obj))
        if not inspect.isclass(obj):
            continue
        for key, value in vars(obj).items():
            if key.startswith("_"):
                continue
            func = getattr(value, "__func__", value)
            if isinstance(value, property):
                func = value.fget
            if not inspect.isfunction(func):
                continue
            inherited = any(key in vars(base) for base in obj.__mro__[1:])
            if func.__doc__ is None and inherited:
                continue
            out.append((f"{name}.{key}", value))
    return out


OBJECTS = documented_objects()


def doc_of(obj) -> str:
    doc = obj.__doc__
    return "" if doc is None else inspect.cleandoc(doc)


def parameters_of(obj) -> list[str]:
    """Parameters a Parameters section must cover (not self/cls, not private)."""
    if isinstance(obj, property):
        return []
    if inspect.isclass(obj):
        own_init = "__init__" in vars(obj) or dataclasses.is_dataclass(obj)
        if not (own_init or hasattr(obj, "_fields")):
            return []
    func = getattr(obj, "__func__", obj)
    names = inspect.signature(func).parameters
    return [n for n in names if n not in ("self", "cls") and not n.startswith("_")]


def test_reference_is_not_empty():
    assert len(OBJECTS) > 100


@pytest.mark.parametrize(("name", "obj"), OBJECTS, ids=[n for n, _ in OBJECTS])
def test_docstring_is_numpydoc_markdown(name, obj):
    doc = doc_of(obj)
    assert doc, f"aseis.{name} has no docstring"
    bad = [
        line
        for line in doc.splitlines()
        if FIELD_LIST.match(line)
        or SPHINX_ROLE.search(line)
        or DIRECTIVE.match(line)
        or LITERAL_MARKER.search(line)
    ]
    assert not bad, (
        f"aseis.{name}: reST in a docstring prints as raw text; use numpydoc "
        f"sections and Markdown (`code`, ```python fences): {bad}"
    )
    params = parameters_of(obj)
    if params:
        if inspect.isclass(obj) and "__init__" in vars(obj):
            doc += "\n" + doc_of(vars(obj)["__init__"])
        assert PARAMETERS.search(doc), (
            f"aseis.{name} takes {params} but has no numpydoc Parameters section"
        )


def test_griffe_parses_without_warnings(caplog):
    """griffe's numpy parser (the one great-docs uses) reads every documented
    docstring without a warning: no unknown sections, no parameters missing
    from the signature, no missing types, no bad indentation."""
    package = griffe.load(
        "aseis",
        docstring_parser=griffe.Parser.numpy,
        allow_inspection=False,
        resolve_aliases=False,
    )
    with caplog.at_level(logging.WARNING, logger="griffe"):
        for name, _ in OBJECTS:
            obj = package[name]
            target = obj.final_target if obj.is_alias else obj
            if target.docstring is not None:
                target.docstring.parse(griffe.Parser.numpy)
    assert not [r.getMessage() for r in caplog.records]
