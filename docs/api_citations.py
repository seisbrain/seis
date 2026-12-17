"""
API reference extension: each function and class lists what to cite when
it is used, from the marks of `seis.citations` (never hand-written in
docstrings). seis's own citation, which every entry would repeat, and
warning classes are left out.
"""

from __future__ import annotations

import inspect

import griffe

from seis import citations
from seis.citations import _bib, _marks


def references(path: str) -> str | None:
    """The Markdown list of what to cite for the object at ``path``."""
    objs = _marks.walk(path)
    if len(objs) != path.count(".") + 1:
        return None
    obj = objs[-1]
    if not (inspect.isfunction(obj) or inspect.isclass(obj) or callable(obj)):
        return None
    if inspect.isclass(obj) and issubclass(obj, (Warning, Exception)):
        return None
    refs = [r for r in citations.of(path) if r.key != _bib.SEIS]
    if not refs:
        return None
    return "\n".join(f"- {_bib.markdown(r)}" for r in refs)


def setup(extension) -> None:
    @extension.on_docstring_parsed
    def add_references(obj, sections):
        if not (obj.is_function or obj.is_class):
            return sections
        text = references(obj.path)
        if text is None:
            return sections
        intro = "Using this, cite (see `seis.citations`):\n\n"
        section = griffe.DocstringSectionAdmonition(
            kind="references", text=intro + text, title="References"
        )
        return [*sections, section]
