"""
What lists seis's programs lists all of them: each program's guide has a card
on the home page and a row in the licence table, and the docstring of `seis`
names each namespace and program.
"""

import inspect
import pkgutil
import re
from collections import Counter
from pathlib import Path

import pytest

import seis

DOCS = Path(__file__).resolve().parents[2] / "docs"
#: The guides that are not about one program or task.
GENERAL = {
    "basics",
    "check_picks",
    "citations",
    "cli",
    "installation",
    "io",
    "patch",
    "workflow",
}
#: The modules of the task namespaces that are not programs.
SHARED = {"core", "weights"}
#: The about-note of a guide, where it is not the page of the same name.
NOTES = {"xcorr": "waveform", "dvv": "waveform"}

needs_docs = pytest.mark.skipif(
    not DOCS.is_dir(),
    reason="the docs are not here (the tests run outside the repository)",
)


def guides() -> list[str]:
    """The names of the programs' guides."""
    return [
        p.stem for p in (DOCS / "user_guide").glob("*.qmd") if p.stem not in GENERAL
    ]


def linked(page: str, pattern: str) -> Counter:
    """How often ``pattern`` finds each name on ``page``, comments aside."""
    text = (DOCS / page).read_text(encoding="utf-8")
    return Counter(
        re.findall(pattern, re.sub(r"<!--.*?-->", "", text, flags=re.S), re.M)
    )


@needs_docs
def test_every_program_has_a_card_on_the_home_page():
    cards = linked("index.qmd", r"\]\(user-guide/(\w+)\.qmd\)\{[^}]*\.gd-cta-card\b")
    assert cards == Counter(guides())


@needs_docs
def test_every_program_has_a_row_in_the_licence_table():
    rows = linked("about/00-seis.qmd", r"^\|.*\]\((\w+)\.qmd(?:#[\w-]+)?\) \|$")
    assert rows == Counter(NOTES.get(guide, guide) for guide in guides())


def test_the_docstring_of_seis_names_every_program():
    names = {n for n in dir(seis) if inspect.ismodule(getattr(seis, n))}
    names = {f"seis.{n}" for n in names if not n.startswith("_")}
    for task in ("associate", "greens", "locate", "pick", "source"):
        modules = pkgutil.iter_modules(getattr(seis, task).__path__)
        programs = {m.name for m in modules if not m.name.startswith("_")}
        names |= {f"seis.{task}.{p}" for p in programs - SHARED}
    named = set(re.findall(r"`(seis\.[\w.]+)`", seis.__doc__))
    assert names <= named
