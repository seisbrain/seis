"""
API reference extension: turn Sphinx roles in numpy docstrings into code spans.

The aseis docstrings use numpy sections with Sphinx cross-reference roles such
as :func:`locate`. great-docs converts roles only for the Sphinx parser, so
with ``parser: numpy`` they would print as text. This hook rewrites each role
as a code span, which great-docs links when it names a documented object.
"""

import re

import griffe as gf

_ROLES = "exc|class|func|meth|attr|const|mod|obj|data|type"
_ROLE = re.compile(rf":(?:py:)?(?P<role>{_ROLES}):`(?P<target>[^`]+)`")


def _code_span(match: re.Match[str]) -> str:
    target = match.group("target")
    if target.startswith("~"):  # Sphinx's "show the last name" marker
        target = "~" + target
    if match.group("role") in ("func", "meth") and not target.endswith("()"):
        target += "()"
    return f"`{target}`"


def _strip_roles(obj: gf.Object | gf.Alias) -> gf.Object | gf.Alias:
    docstring = obj.docstring
    if docstring is not None and docstring.parser != gf.Parser.sphinx:
        docstring.value = _ROLE.sub(_code_span, docstring.value)
    return obj


def setup(extension) -> None:
    extension.on_object_resolved(_strip_roles)
