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
import functools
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
    """The object ``seis.<name>``: the longest importable module, then attributes."""
    parts = f"seis.{name}".split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        for part in parts[i:]:
            obj = getattr(obj, part)
        return obj
    raise AssertionError(f"cannot import seis.{name}")


def is_compiled(obj) -> bool:
    """A class of the extension module: documented from the Python source by
    static analysis, its constructor written out in the attribute docstring."""
    return getattr(obj, "__module__", "").startswith("seis._seis")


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


def is_data(obj) -> bool:
    """A constant (``DEFAULTS``, ``STATUS``): documented by the docstring
    under its assignment, which only static analysis sees."""
    return not (callable(obj) or inspect.ismodule(obj))


@functools.cache
def griffe_package():
    return griffe.load(
        "seis",
        docstring_parser=griffe.Parser.numpy,
        allow_inspection=False,
        resolve_aliases=False,
    )


def griffe_target(name: str):
    obj = griffe_package()[name]
    return obj.final_target if obj.is_alias else obj


def doc_of(obj, name: str | None = None) -> str:
    if name is not None and is_data(obj):
        docstring = griffe_target(name).docstring
        doc = None if docstring is None else docstring.value
    else:
        doc = obj.__doc__
    return "" if doc is None else inspect.cleandoc(doc)


def parameters_of(obj) -> list[str]:
    """Parameters a Parameters section must cover (not self/cls, not private)."""
    if isinstance(obj, property) or is_data(obj):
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
    doc = doc_of(obj, name)
    assert doc, f"seis.{name} has no docstring"
    bad = [
        line
        for line in doc.splitlines()
        if FIELD_LIST.match(line)
        or SPHINX_ROLE.search(line)
        or DIRECTIVE.match(line)
        or LITERAL_MARKER.search(line)
    ]
    assert not bad, (
        f"seis.{name}: reST in a docstring prints as raw text; use numpydoc "
        f"sections and Markdown (`code`, ```python fences): {bad}"
    )
    params = parameters_of(obj)
    if params:
        if inspect.isclass(obj) and "__init__" in vars(obj):
            doc += "\n" + doc_of(vars(obj)["__init__"])
        assert PARAMETERS.search(doc), (
            f"seis.{name} takes {params} but has no numpydoc Parameters section"
        )


def parsed_docstrings():
    """``(name, griffe object, sections)`` of every documented object with a
    docstring, parsed by griffe's numpy parser as great-docs parses them."""
    out = []
    for name, _ in OBJECTS:
        target = griffe_target(name)
        if target.docstring is not None:
            out.append((name, target, target.docstring.parse(griffe.Parser.numpy)))
    return out


#: Sections whose entries have a name or type line and an indented description.
ENTRY_SECTIONS = {"parameters", "other parameters", "returns", "yields", "raises"}
#: A line the renderer shows as code outside a fence: a doctest prompt or
#: continuation followed by text (``>>> x``, ``... count``).
PROMPT = re.compile(r"^\s*(?:>>>|\.\.\.) \S")


def test_prose_lines_do_not_render_as_code():
    """A prose line starting with ``...`` or ``>>>`` renders as a code block
    (an elided enumeration wrapped onto a new line, ``Pg, Sn\n... count``);
    examples belong in an Examples section or a fence."""
    bad = []
    for name, _, sections in parsed_docstrings():
        for section in sections:
            kind = section.kind.value
            if kind == "examples":
                continue
            value = section.value
            if isinstance(value, list):
                texts = [getattr(entry, "description", str(entry)) for entry in value]
            else:
                texts = [getattr(value, "description", str(value))]
            for text in texts:
                fence = False
                for line in text.splitlines():
                    if line.strip().startswith("```"):
                        fence = not fence
                    elif not fence and PROMPT.match(line):
                        bad.append((name, line.strip()))
    assert not bad, f"prose lines that render as code: {bad}"


def test_entries_have_descriptions():
    """Every Parameters, Returns and Raises entry has an indented description.
    Unindented prose under Returns parses as one entry per line, each line a
    type, and renders as a list of code-styled declarations."""
    bad = [
        (name, section.kind.value, str(entry.annotation or entry.name)[:60])
        for name, _, sections in parsed_docstrings()
        for section in sections
        if section.kind.value in ENTRY_SECTIONS
        for entry in section.value
        if not entry.description.strip()
    ]
    assert not bad, f"entries without an indented description: {bad}"


def test_grouped_parameters_share_their_type():
    """Parameters documented together without a type (``a, b``) all take the
    signature type of the first one in the reference, so they must have the
    same signature type (``table_spacing, solver`` showed `solver` as
    ``float | None``); document them separately otherwise."""
    group = re.compile(r"^(\w+(?:, *\*{0,2}\w+)+)\s*$")
    bad = []
    for name, target, sections in parsed_docstrings():
        signature = getattr(target, "parameters", None)
        if signature is None or not any(s.kind.value == "parameters" for s in sections):
            continue
        lines = inspect.cleandoc(target.docstring.value).splitlines()
        section = ""
        for i, line in enumerate(lines):
            if i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1]):
                section = line.strip().lower()
            match = group.match(line)
            # Declarations only: unindented lines of a parameter section.
            if not match or section not in ("parameters", "other parameters"):
                continue
            names = [n.strip().lstrip("*") for n in match.group(1).split(",")]
            types = {str(signature[n].annotation) for n in names if n in signature}
            if len(types) > 1:
                bad.append((name, names, sorted(types)))
    assert not bad, f"grouped parameters of different types: {bad}"


def test_griffe_parses_without_warnings(caplog):
    """griffe's numpy parser (the one great-docs uses) reads every documented
    docstring without a warning: no unknown sections, no parameters missing
    from the signature, no missing types, no bad indentation."""
    package = griffe.load(
        "seis",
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


#: A call of a Trace or Stream method that changes its object in ObsPy, as a
#: statement or a code span of its own, its result unused
#: (``st.differentiate()``).
DISCARDED = re.compile(
    r"(?:^\s*(?:>>> )?|``?)(?:[a-z_]\w*(?:\[\d+\])?\."
    r"(?:(?:remove_response|remove_sensitivity|differentiate|integrate|detrend"
    r"|taper|normalize|trim|slice|merge|resample|decimate|interpolate|simulate"
    r"|rotate|attach_response|cutout)\(|filter\([\"'])"
    # List methods only on names of streams: other lists keep them.
    r"|(?:st|stream)\d*\.(?:sort|append|extend|insert|reverse)\()"
)


def discarded_calls(text: str) -> list[str]:
    """The lines of ``text`` calling a processing method for its effect."""
    bad, previous = [], ""
    for line in text.splitlines():
        continued = previous.rstrip().endswith(("(", "=", ",", "\\"))
        if not continued and DISCARDED.search(line):
            bad.append(line.strip())
        previous = line if line.strip() else previous
    return bad


def test_examples_keep_the_new_stream():
    """seis's Trace and Stream methods return a new object: the API
    reference, the guides and the README assign it, never call them for an
    effect in place."""
    root = GREAT_DOCS.parents[1]
    texts = [(name, doc_of(obj, name)) for name, obj in OBJECTS]
    pages = [root / "README.md", *sorted((root / "docs").rglob("*.qmd"))]
    texts += [(str(p.relative_to(root)), p.read_text()) for p in pages]
    bad = [(name, line) for name, text in texts for line in discarded_calls(text)]
    assert not bad, f"processing calls whose result is lost: {bad}"
