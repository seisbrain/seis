"""The Case Studies pages of the docs are those of their committed studies.json."""

import importlib.util
import json
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs" / "case_studies"


@pytest.fixture(scope="module")
def refresh():
    spec = importlib.util.spec_from_file_location(
        "case_studies_refresh", DOCS / "_refresh.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(*slugs):
    return {
        "schema": 1,
        "studies": [
            {
                "slug": slug,
                "path": f"studies/{slug}/",
                "title": f"Study {slug} & relocation_test [x]",
                "subtitle": "2024 to 2026",
                "description": "One line.",
                "region": "Somewhere",
                "programs": ["HASH"],
                "seis_version": "0.1.0",
                "seis_commit": "0123456789abcdef",
                "run_date": "2026-12-16",
            }
            for slug in slugs
        ],
    }


def test_committed_pages_match_studies_json(refresh):
    assert refresh.check(DOCS) == []


def test_write_then_check_and_stale_pages(refresh, tmp_path):
    refresh.write(_record("01-a", "02-b"), tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.qmd")) == [
        "01-a.qmd",
        "02-b.qmd",
        "index.qmd",
    ]
    assert refresh.check(tmp_path) == []
    page = (tmp_path / "01-a.qmd").read_text(encoding="utf-8")
    assert 'src="https://seisbrain.github.io/seis_studies/studies/01-a/"' in page
    # Plain text in the front matter, which great-docs copies to the sidebar
    front = page.split("---")[1]
    # Numbered by the slug's prefix; the frame's title stays the study's own
    assert 'title: "1. Study 01-a & relocation_test [x]"' in front
    assert 'subtitle: "2024 to 2026"' in front
    assert "repo-actions: false" in front
    assert 'title="Study 01-a &amp; relocation_test [x]"' in page  # escaped in HTML
    assert '<p class="seis-study-summary">One line.</p>' in page
    assert "View on its own" in page
    # The fallback's text comes from case-studies.html, out of the search index
    assert '<p class="seis-study-fallback" hidden></p>' in page
    index = (tmp_path / "index.qmd").read_text(encoding="utf-8")
    assert "repo-actions: false" in index
    assert '<a href="a.html">1. Study 01-a &amp; relocation_test [x]</a>' in index
    assert '<a href="b.html">2. Study 02-b &amp; relocation_test [x]</a>' in index
    (tmp_path / "02-b.qmd").write_text(
        (tmp_path / "02-b.qmd").read_text(encoding="utf-8") + "edited\n",
        encoding="utf-8",
    )
    assert refresh.check(tmp_path) == ["02-b.qmd is missing or out of date"]
    (tmp_path / "notes.qmd").write_text("A page of its own\n", encoding="utf-8")
    # A study that drops out is removed only when asked
    before = {p.name: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match=r"02-b\.qmd would be removed"):
        refresh.write(_record("01-a"), tmp_path)
    assert {p.name: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()} == before
    refresh.write(_record("01-a"), tmp_path, prune=True)
    assert sorted(p.name for p in tmp_path.glob("*.qmd")) == [
        "01-a.qmd",
        "index.qmd",
        "notes.qmd",
    ]


def test_programs_are_tags_that_link_to_their_guides(refresh, tmp_path):
    record = _record("01-a")
    record["studies"][0]["programs"] = [
        "Locate · Hypoinverse",
        "Measure · Aftershocks",
        "An <old> name",
    ]
    refresh.write(record, tmp_path)
    for name in ("01-a.qmd", "index.qmd"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert (
            '<span class="seis-study-programs">'
            '<a href="../user-guide/hypoinverse.html">Locate · Hypoinverse</a> '
            '<a href="../user-guide/catalog.html#etas">Measure · Aftershocks</a></span>'
        ) in text
        # The line with the region has only the name without a card
        assert "Somewhere · An &lt;old&gt; name · seis 0.1.0" in text
        assert text.count("Locate · Hypoinverse") == 1
    record["studies"][0]["programs"] = []
    refresh.write(record, tmp_path)
    assert "seis-study-programs" not in (tmp_path / "01-a.qmd").read_text("utf-8")


def test_every_card_of_the_front_page_has_a_guide(refresh):
    home = (DOCS.parent / "index.qmd").read_text(encoding="utf-8")
    guides = refresh.guides()
    assert len(guides) == home.count("{.gd-cta-title}") > 20
    for link in guides.values():
        page = link.removeprefix("../user-guide/").split("#")[0]
        assert (DOCS.parent / "user_guide" / page.replace(".html", ".qmd")).is_file()


def test_empty_list(refresh, tmp_path):
    refresh.write({"schema": 1, "studies": {}}, tmp_path)
    refresh.write(_record("01-a"), tmp_path)
    with pytest.raises(ValueError, match=r"01-a\.qmd would be removed"):
        refresh.write({"schema": 1, "studies": []}, tmp_path)
    refresh.write({"schema": 1, "studies": []}, tmp_path, prune=True)
    assert "No case studies yet." in (tmp_path / "index.qmd").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "record",
    [
        [],
        {"schema": 2, "studies": []},
        {"schema": 1, "studies": "x"},
        {"schema": 1, "studies": [1]},
        {"schema": 1, "studies": [{**_record("01-a")["studies"][0], "title": ""}]},
        {"schema": 1, "studies": [{**_record("01-a")["studies"][0], "path": "../x/"}]},
        {
            "schema": 1,
            "studies": [
                {**_record("01-a")["studies"][0], "slug": "a b", "path": "studies/a b/"}
            ],
        },
        {
            "schema": 1,
            "studies": [{**_record("01-a")["studies"][0], "programs": "HASH"}],
        },
        {"schema": 1, "studies": _record("01-a")["studies"] * 2},
        # great-docs drops the number: these would replace a page
        _record("01-a", "02-a"),
        _record("01-index"),
        {"schema": 1, "studies": [{**_record("01-a")["studies"][0], "region": 3}]},
        # a line break would end the raw HTML block
        {
            "schema": 1,
            "studies": [{**_record("01-a")["studies"][0], "region": "x\n```\n# Hi"}],
        },
        {
            "schema": 1,
            "studies": [{**_record("01-a")["studies"][0], "programs": ["a\rb"]}],
        },
        # the title and subtitle must read the same as Markdown and as text
        *(
            {"schema": 1, "studies": [{**_record("01-a")["studies"][0], key: text}]}
            for key in ("title", "subtitle")
            for text in (
                "<b>x</b>",
                "a *b*",
                "a _b_",
                "[c](d)",
                "&amp;",
                "$x$",
                "@cite",
                "`x`",
                "> x",
                "[x]{.c}",
                "a<!-- c -->",
                "x <http://a>",
                "a\\b",
            )
        ),
        # Quarto reads "{{" as a shortcode even when escaped
        {
            "schema": 1,
            "studies": [
                {**_record("01-a")["studies"][0], "title": "{{< pagebreak >}}"}
            ],
        },
    ],
)
def test_bad_records_are_refused(refresh, record):
    with pytest.raises(ValueError, match=r"studies\.json"):
        refresh.validate(record)


@pytest.mark.parametrize(
    "title",
    [
        "Location & relocation_test [x]",
        "M < 3 and a > b",
        "Aftershocks [km] (2025)",
        "Study [Mw]: Results",
        "1. Trona",
        "Ridgecrest's swarm, 2019--2024",
    ],
)
def test_plain_titles_are_accepted(refresh, title):
    """Titles that Pandoc renders as written (but for typography) pass."""
    study = {**_record("01-a")["studies"][0], "title": title, "subtitle": title}
    assert refresh.validate({"schema": 1, "studies": [study]}) == [study]


def test_text_from_studies_json_stays_text(refresh, tmp_path):
    study = _record("01-a")["studies"][0]
    study["title"] = 'M_w & b-value "x" {e} [draft] a=b !x 50 %'
    study["description"] = "<script>x</script> ``` *b* [c](d) $f$ @g"
    study["region"] = '"><img src=x>'
    refresh.write({"schema": 1, "studies": [study]}, tmp_path)
    page = (tmp_path / "01-a.qmd").read_text(encoding="utf-8")
    index = (tmp_path / "index.qmd").read_text(encoding="utf-8")
    front = page.split("---")[1]
    assert 'title: "1. M_w & b-value \\"x\\" {e} [draft] a=b !x 50 %"' in front
    for text in (page, index):
        assert "<script>" not in text and "<img" not in text and "{{<" not in text
    assert "&lt;script&gt;x&lt;/script&gt; ```" in index
    assert "&quot;&gt;&lt;img src=x&gt;" in page


def test_main_check_and_from(refresh, tmp_path, monkeypatch, capsys):
    source = tmp_path / "studies.json"
    source.write_text(json.dumps(_record("01-a")), encoding="utf-8")
    monkeypatch.setattr(refresh, "HERE", tmp_path)
    assert refresh.main(["--from", str(source)]) == 0
    assert refresh.main(["--check"]) == 0
    (tmp_path / "01-a.qmd").unlink()
    assert refresh.main(["--check"]) == 1
    assert "01-a.qmd is missing" in capsys.readouterr().err
    empty = tmp_path / "empty.json"
    empty.write_text('{"schema": 1, "studies": []}', encoding="utf-8")
    refresh.main(["--from", str(source)])
    assert refresh.main(["--from", str(empty)]) == 1
    assert "--prune" in capsys.readouterr().err
    assert refresh.main(["--from", str(empty), "--prune"]) == 0


def test_numbers_come_from_the_slug(refresh):
    """Two-digit prefixes read as plain numbers: 12-late is study 12."""
    study = _record("12-late")["studies"][0]
    assert refresh.numbered_title(study) == "12. Study 12-late & relocation_test [x]"


def test_every_page_warns_it_is_unreviewed_agent_work(refresh, tmp_path):
    """The warning comes first on every page, above the study and the list."""
    refresh.write(_record("01-a", "02-b"), tmp_path)
    for name in ("01-a.qmd", "02-b.qmd", "index.qmd"):
        body = (tmp_path / name).read_text(encoding="utf-8").split("---", 2)[2]
        first = body.split(refresh.MARKER, 1)[1].lstrip().splitlines()[0]
        assert first.startswith("::: {.callout-warning"), name
        assert "have not been reviewed by a human" in body, name


@pytest.mark.parametrize(
    "slugs", [("09-a", "1-b"), ("01-a", "01-b"), ("01-a", "001-b")]
)
def test_study_numbers_are_unique_and_one_width(refresh, slugs):
    """The sidebar sorts names as text, so "12." would precede "9."."""
    with pytest.raises(ValueError, match="study number"):
        refresh.validate(_record(*slugs))
