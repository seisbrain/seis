"""The Case studies pages of the docs are those of their committed studies.json."""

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
                "title": f"Study <{slug}>",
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
    assert "Study &lt;01-a&gt;" in page  # escaped in the HTML
    assert "<noscript>" in page and "View on its own" in page
    index = (tmp_path / "index.qmd").read_text(encoding="utf-8")
    assert '<a href="a.html">Study &lt;01-a&gt;</a>' in index
    (tmp_path / "02-b.qmd").write_text(
        (tmp_path / "02-b.qmd").read_text(encoding="utf-8") + "edited\n",
        encoding="utf-8",
    )
    assert refresh.check(tmp_path) == ["02-b.qmd is missing or out of date"]
    (tmp_path / "notes.qmd").write_text("A page of its own\n", encoding="utf-8")
    refresh.write(_record("01-a"), tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.qmd")) == [
        "01-a.qmd",
        "index.qmd",
        "notes.qmd",
    ]


def test_empty_list(refresh, tmp_path):
    refresh.write({"schema": 1, "studies": {}}, tmp_path)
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


def test_text_from_studies_json_stays_text(refresh, tmp_path):
    study = _record("01-a")["studies"][0]
    study["title"] = "A *b* [c](d) {e} $f$ @g <h>"
    study["description"] = "<script>x</script> ```"
    study["region"] = '"><img src=x>'
    refresh.write({"schema": 1, "studies": [study]}, tmp_path)
    page = (tmp_path / "01-a.qmd").read_text(encoding="utf-8")
    index = (tmp_path / "index.qmd").read_text(encoding="utf-8")
    front = page.split("---")[1]
    assert r"A \\*b\\* \\[c\\](d) \\{e\\} \\$f\\$ \\@g \\<h\\>" in front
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
