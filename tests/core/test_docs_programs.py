"""
The pages that list seis's programs list all of them: a program's guide has
a card on the home page, and its about-note a row in the licence table.
"""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
#: The guides and about-notes that are not about one program or task.
GENERAL_GUIDES = {
    "basics",
    "check_picks",
    "citations",
    "cli",
    "installation",
    "io",
    "workflow",
}
GENERAL_NOTES = {"00-seis", "conventions", "io", "shared_methods"}

pytestmark = pytest.mark.skipif(
    not DOCS.is_dir(),
    reason="the docs are not here (the tests run outside the repository)",
)


def pages(folder: str) -> set[str]:
    """The names of the pages of ``docs/<folder>``."""
    return {p.stem for p in (DOCS / folder).glob("*.qmd")}


def test_every_program_guide_has_a_card_on_the_home_page():
    home = (DOCS / "index.qmd").read_text(encoding="utf-8")
    cards = re.findall(r"\]\(user-guide/(\w+)\.qmd\)\{\.gd-cta-card\}", home)
    assert len(cards) == len(set(cards))
    assert set(cards) == pages("user_guide") - GENERAL_GUIDES


def test_every_program_note_has_a_row_in_the_licence_table():
    about = (DOCS / "about" / "00-seis.qmd").read_text(encoding="utf-8")
    rows = re.findall(r"^\|.*\]\((\w+)\.qmd\) \|$", about, re.M)
    assert set(rows) == pages("about") - GENERAL_NOTES
