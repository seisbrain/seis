"""The citation marks and seis's bibliography: every key marked exists,
every entry is cited somewhere, entries are complete, each program carries
its papers, and `of` and `format` give them."""

from __future__ import annotations

import importlib
import inspect
import json
import pickle
import pkgutil
import re
from pathlib import Path
from types import MappingProxyType

import pytest

import seis
from seis import citations
from seis.citations import _bib, _marks

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
BIB = Path(_bib.__file__).with_name("references.bib")

#: The fields every entry of a kind must have.
REQUIRED = {
    "article": {"author", "title", "journal", "year", "volume"},
    "incollection": {"author", "title", "booktitle", "publisher", "year"},
    "inproceedings": {"author", "title", "booktitle", "year"},
    "book": {"author", "title", "publisher", "year"},
    "techreport": {"author", "title", "institution", "number", "year"},
    "manual": {"author", "title", "year"},
    "misc": {"author", "title", "year", "url"},
    "software": {"author", "title", "year", "url"},
}

#: The papers each program's package carries (AGENTS.md's program table):
#: the package's own mark, or, for packages of several methods, the marks
#: of the functions named.
PROGRAMS = {
    "seis.source.hash": {"hardebeck2002", "hardebeck2003", "hardebeck2008hash"},
    "seis.source.satsi": {
        "michael1984",
        "michael1987",
        "hardebeck2006",
        "skoumal2026pysatsi",
        "vavrycuk2014",
        "lund2007",
    },
    "seis.locate.growclust": {"trugman2017", "trugman2023"},
    "seis.locate.hypoinverse": {"klein2002"},
    "seis.locate.nonlinloc": {"lomax2000", "lomax2014"},
    "seis.locate.hypodd": {"waldhauser2000", "waldhauser2001"},
    "seis.pick": {
        "lomax2012",
        "allen1978",
        "withers1998",
        "baer1987",
        "zhu2019phasenet",
        "mousavi2020eqtransformer",
        "woollam2022seisbench",
    },
    "seis.pick.seisbench": {"woollam2022seisbench"},
    "seis.associate.octo": {"munchmeyer2024pyocto"},
    "seis.associate.real": {"zhang2019real"},
    "seis.waveform": {"schaff2004", "harris2006", "snieder2002"},
    "seis.inventory": {*_bib.OBSPY},
    "seis.source": {"satriano2024sourcespec", "hutton1987"},
    "seis.source.isola": {
        "sokos2008",
        "zahradnik2018isola",
        "zahradnik2025isola2024",
        "zahradnik2026baboo",
        "zahradnik2025isolababoo",
        "vackar2017",
    },
    "seis.catalog": {
        *("wiemer2000", "woessner2005", "aki1965", "vanderelst2021"),
        *("gardner1974", "reasenberg1985", "zaliapin2013"),
        "truttmann2023",
    },
    "seis.taup": {"buland1983", "crotwell1999", "krischer2015"},
    "seis.surface": {"herrmann2013cps", "dunkin1965", "wittrick1971", "cercato2007"},
    "seis.greens": {"aki2002"},
    "seis.greens.qseis": {"wang1999"},
    "seis.greens.hspec96": {"herrmann2013cps", "bouchon1981", "wang1980"},
}
#: For packages of several methods: the functions that carry the papers.
FUNCTIONS = {
    "seis.catalog": [
        *("completeness_magnitude", "b_value", "b_positive"),
        *("decluster_windows", "decluster_links", "decluster_nearest_neighbors"),
        "event_planes",
    ],
    "seis.pick": ["filterpicker", "trigger", "baer", "model_pick"],
    "seis.waveform": ["correlation_differential_times", "cluster", "mwcs"],
    "seis.source": ["spectra", "local_magnitudes"],
    "seis.surface": ["dispersion", "sensitivity"],
    "seis.greens.hspec96": ["compute"],
}


def seis_modules() -> list:
    """Every module of seis (its ``__main__`` runs the command line)."""
    out = [seis]
    for info in pkgutil.walk_packages(seis.__path__, "seis."):
        if not info.name.endswith("__main__"):
            out.append(importlib.import_module(info.name))
    return out


def marked_keys() -> dict[str, set[str]]:
    """Every key marked in seis, with the names that mark it."""
    out: dict[str, set[str]] = {}
    for mod in seis_modules():
        for key in _marks.marks(mod):
            out.setdefault(key, set()).add(mod.__name__)
        for name, obj in vars(mod).items():
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            members = vars(obj).items() if inspect.isclass(obj) else ()
            for qual, item in [(name, obj), *((f"{name}.{k}", v) for k, v in members)]:
                for key in _marks.marks(item):
                    out.setdefault(key, set()).add(f"{mod.__name__}.{qual}")
    return out


MARKED = marked_keys()


def test_the_bibliography_parses_every_entry():
    text = BIB.read_text(encoding="utf-8")
    bib = _bib.bibliography()
    assert len(bib) == len(re.findall(r"^@\w+\{", text, re.M))
    assert list(bib) == re.findall(r"^@\w+\{([^,]+),", text, re.M)


def test_every_marked_key_is_in_the_bibliography():
    missing = {k: sorted(v) for k, v in MARKED.items() if k not in _bib.bibliography()}
    assert not missing


def test_every_entry_is_cited_by_a_mark_or_the_docs():
    if not DOCS.is_dir():
        pytest.skip("the docs are not here (the tests run outside the repository)")
    cited = set()
    for page in DOCS.rglob("*.qmd"):
        cited |= set(re.findall(r"@([A-Za-z][\w-]*\d{4}\w*|dlmf)", page.read_text()))
    unused = set(_bib.bibliography()) - set(MARKED) - cited
    assert not unused
    unknown = {k for k in cited if k not in _bib.bibliography()}
    assert not unknown, "the docs cite keys the bibliography lacks"


@pytest.mark.parametrize("ref", _bib.bibliography().values(), ids=lambda r: r.key)
def test_entries_are_complete(ref):
    assert REQUIRED[ref.kind] <= set(ref.fields), ref.key
    assert re.fullmatch(r"\d{4}", ref.fields["year"])
    if ref.kind == "article":  # Seismica numbers no pages: the DOI finds it
        assert "pages" in ref.fields or ref.doi is not None, ref.key
    if ref.doi is not None:
        assert re.fullmatch(r"10\.\d{4,}/\S+", ref.doi), ref.doi
    if ref.kind == "software" and ref.key != _bib.SEIS:
        assert "version" in ref.fields


def test_the_docs_read_the_packaged_bibliography():
    if not DOCS.is_dir():
        pytest.skip("the docs are not here (the tests run outside the repository)")
    config = (DOCS / "great-docs.yml").read_text()
    entries = re.findall(r"^bibliography:\n((?:  - .*\n)+)", config, re.M)
    assert entries, "great-docs.yml has no bibliography"
    paths = re.findall(r"  - (.*)", entries[0])
    assert paths == ["../src/seis/citations/references.bib"]


def test_an_object_and_its_public_name_cite_the_same():
    """``of(obj)`` follows the module defining ``obj`` (``seis._seis`` for
    the classes of the bindings), ``of(name)`` the package exporting it."""
    differ = []
    for mod in seis_modules():
        for name in getattr(mod, "__all__", ()):
            obj = getattr(mod, name)
            if not (inspect.isclass(obj) or inspect.isfunction(obj)):
                continue
            by_name = {r.key for r in citations.of(f"{mod.__name__}.{name}")}
            if {r.key for r in citations.of(obj)} != by_name:
                differ.append(f"{mod.__name__}.{name}")
    assert not differ


def test_every_program_of_agents_md_carries_its_papers():
    agents = REPO / "AGENTS.md"
    if not agents.is_file():
        pytest.skip("AGENTS.md is not here (the tests run outside the repository)")
    table = agents.read_text().split("The programs:", 1)[1].split("\n\n", 2)[1]
    packages = re.findall(r"^\|[^|]*\|[^|]*\| `(seis[\w.]*)` \|", table, re.M)
    assert set(packages) == set(PROGRAMS)
    for package, papers in PROGRAMS.items():
        names = FUNCTIONS.get(package)
        if names is None:
            module = importlib.import_module(package)
            assert papers <= set(_marks.marks(module)), package
            continue
        carried = {k for name in names for k in _marks.keys_of(f"{package}.{name}")}
        assert papers <= carried, package


def test_seis_cites_itself():
    assert _marks.marks(seis) == (_bib.SEIS,)
    ref = _bib.bibliography()[_bib.SEIS]
    assert ref.fields["version"] == seis.__version__
    cff = REPO / "CITATION.cff"
    if cff.is_file():
        text = cff.read_text()
        assert f"version: {seis.__version__}\n" in text
        assert f'title: "{_bib.plain(ref.fields["title"])}"' in text
        assert "family-names: Chambers" in text


# --- marks ----------------------------------------------------------------


def test_cite_changes_nothing_but_the_mark():
    def f(a, *, b=1):
        """Doc."""
        return a + b

    g = citations.cite("lomax2000")(f)
    assert g is f
    assert f.__cite__ == ("lomax2000",)
    assert inspect.signature(f).parameters["b"].default == 1
    assert f.__doc__ == "Doc." and f(1) == 2
    assert not hasattr(f, "__wrapped__")
    citations.cite("lomax2014", "lomax2000")(f)
    assert f.__cite__ == ("lomax2000", "lomax2014")


def test_marked_objects_pickle_and_keep_their_signatures():
    import seis.locate.nonlinloc as nll

    assert pickle.loads(pickle.dumps(nll.locate)) is nll.locate
    assert not hasattr(nll.locate, "__wrapped__")
    assert "solver" in inspect.signature(nll.locate).parameters
    spool = seis.Spool([])
    assert type(pickle.loads(pickle.dumps(spool))) is seis.Spool


@pytest.mark.parametrize("keys", [(), ("",), (3,)])
def test_cite_needs_keys(keys):
    with pytest.raises(TypeError, match="bibliography keys"):
        citations.cite(*keys)


def test_class_marks_are_not_inherited():
    class Child(seis.Patch):
        pass

    assert set(_marks.marks(seis.Patch)) == {*_bib.OBSPY, "virtanen2020"}
    assert _marks.marks(Child) == ()
    assert _marks.marks(property(lambda self: 1)) == ()
    assert _marks.marks(3) == ()


# --- of -------------------------------------------------------------------


def keys(refs) -> list[str]:
    return [r.key for r in refs]


def test_of_a_program_function():
    import seis.locate.nonlinloc as nll

    found = keys(citations.of(nll.locate))
    assert found[:3] == ["seis", "lomax2000", "lomax2014"]
    assert {"tarantola1982", "podvin1991", "sethian1996"} <= set(found)
    assert keys(citations.of("seis.locate.nonlinloc.locate")) == found
    assert keys(citations.of(nll)) == ["seis", "lomax2000", "lomax2014"]
    io_keys = keys(citations.of(nll.io.read_obs))
    assert io_keys == ["seis", "lomax2000", "lomax2014"]


def test_of_a_method_cites_its_class():
    # A scan sees seis.spool, never the methods called on what it returns
    expected = {"seis", "virtanen2020", *_bib.OBSPY}
    assert set(keys(citations.of("seis.spool"))) == expected
    assert set(keys(citations.of(seis.Patch.remove_response))) == expected
    for made in (seis.spool, seis.Patch, seis.Spool):
        assert set(keys(citations.of(made))) == expected


def test_of_plumbing_cites_seis_only():
    from seis import core

    assert keys(citations.of(core.to_tables)) == ["seis"]
    assert keys(citations.of("seis.locate.nonlinloc.nope")) == [
        "seis",
        "lomax2000",
        "lomax2014",
    ]
    assert keys(citations.of("obspy.read")) == list(_bib.OBSPY)
    # a name that is not there, and an object seis imports from ObsPy
    assert set(keys(citations.of("seis.Patch.nope"))) == {
        "seis",
        "virtanen2020",
        *_bib.OBSPY,
    }
    assert keys(citations.of("seis.core._obspy.UTCDateTime")) == [
        "seis",
        *_bib.OBSPY,
    ]
    assert citations.of("numpy.zeros") == ()


def test_of_an_object_defined_outside_seis():
    import obspy

    assert keys(citations.of(obspy.read)) == list(_bib.OBSPY)
    assert keys(citations.of(property(obspy.read))) == list(_bib.OBSPY)


def test_of_refuses_what_has_no_name():
    with pytest.raises(TypeError, match="cannot name"):
        citations.of(3)


# --- format ---------------------------------------------------------------


def test_format_styles():
    refs = citations.of("seis.pick.seisbench.pick")
    text = citations.format(refs)
    assert "Woollam, J., Münchmeyer, J." in text
    assert "https://doi.org/10.1785/0220210324" in text
    assert "citation` attribute" in text
    md = citations.format(refs, style="markdown")
    assert md.startswith("- Chambers, D. (")
    assert "<https://doi.org/10.1785/0220210324>" in md
    bib = citations.format(refs, style="bibtex")
    assert "% Also cite the paper of each SeisBench model used" in bib
    assert _bib.parse(bib).keys() == {"seis", "woollam2022seisbench"}
    data = json.loads(citations.format(refs, style="json"))
    assert [d["key"] for d in data] == ["seis", "woollam2022seisbench"]
    assert data[1]["fields"]["doi"] == "10.1785/0220210324" and "remark" in data[1]
    # the BibTeX type is kept beside a field named type
    (report,) = json.loads(citations.format(["klein2002"], style="json"))
    assert report["type"] == "techreport" and "type" in report["fields"]
    assert citations.format([]) == ""


def test_format_takes_keys_and_scan_tables():
    import pandas as pd

    table = pd.DataFrame({"key": ["lomax2000", "seis", "lomax2000"]})
    assert citations.format(table) == citations.format(["lomax2000", "seis"])


def test_format_refuses_unknown_styles_and_keys():
    with pytest.raises(ValueError, match="unknown style"):
        citations.format(["seis"], style="html")
    with pytest.raises(ValueError, match="unknown style"):
        _bib.render((), "html")
    with pytest.raises(KeyError, match="not in seis's bibliography"):
        citations.format(["nope2000"])


def ref(kind: str, **fields) -> _bib.Reference:
    fields = {"author": "Doe, Jane Q. and {ACME}", "year": "2000", **fields}
    return _bib.Reference("doe2000", kind, MappingProxyType(fields))


@pytest.mark.parametrize(
    ("entry", "text"),
    [
        (
            ref(
                "article",
                title="Why?",
                journal="J",
                volume="1",
                number="2",
                pages="3--4",
            ),
            "Doe, J. Q., & ACME (2000). Why? J, 1(2), 3–4.",
        ),
        (ref("article", title="T", journal="J"), "Doe, J. Q., & ACME (2000). T. J."),
        (
            ref("inproceedings", title="T", booktitle="Proc", address="Here"),
            "Doe, J. Q., & ACME (2000). T. In Proc. Here.",
        ),
        (
            ref("book", title="T", edition="2", publisher="P", address="A"),
            "Doe, J. Q., & ACME (2000). T (2nd ed.). P.",
        ),
        (ref("book", title="T", publisher="P"), "Doe, J. Q., & ACME (2000). T. P."),
        (
            ref("techreport", title="T", institution="I", type="OFR", number="9"),
            "Doe, J. Q., & ACME (2000). T (OFR 9). I.",
        ),
        (
            ref("techreport", title="T", institution="I"),
            "Doe, J. Q., & ACME (2000). T. I.",
        ),
        (
            ref("software", title="T", version="1", url="https://x", doi="10.1/y"),
            "Doe, J. Q., & ACME (2000). T (version 1) [Software]. "
            "https://doi.org/10.1/y https://x",
        ),
        (
            ref("software", title="T", url="https://x"),
            "Doe, J. Q., & ACME (2000). T [Software]. https://x",
        ),
        (
            ref("manual", title="T", note="N", organization="O"),
            "Doe, J. Q., & ACME (2000). T. N. O.",
        ),
        (ref("misc", title="T", author="{NIST}"), "NIST (2000). T."),
    ],
)
def test_text_of_each_kind(entry, text):
    assert entry.text() == text


def test_plain_text_of_latex():
    assert _bib.plain(r"M{\"u}nchmeyer, Jozinovi{\'c}, {\.I}lhan, \S 8, A \& B") == (
        "Münchmeyer, Jozinović, İlhan, § 8, A & B"
    )
    assert _bib.plain("{M$_L$} --- 1--2") == "ML — 1–2"
    assert _bib._authors("Lomax, Anthony") == "Lomax, A."
    assert _bib._authors("Plato") == "Plato"
    assert (
        _bib._authors("Carey, C. J. and Le-Roux, Jean-Paul")
        == "Carey, C. J., & Le-Roux, J.-P."
    )


def test_parse_bibtex():
    entries = _bib.parse(
        "comment @misc{a, title = {A {B} c}, month = jan, year = 2000}\n"
        "@Book{b,\n  author = {X, Y},\n}"
    )
    assert dict(entries["a"].fields) == {
        "title": "A {B} c",
        "month": "jan",
        "year": "2000",
    }
    assert entries["b"].kind == "book"
    quoted = _bib.parse('@misc{q, title = "A {"}quoted{"} title", year = 2000}')
    assert quoted["q"].fields["title"] == 'A {"}quoted{"} title'
    with pytest.raises(ValueError, match="unclosed quote"):
        _bib.parse('@misc{q, title = "open}')
    # BibTeX's month macros stay bare, so the entry reads back the same
    again = _bib.parse(_bib.bibtex(entries["a"]))
    assert again["a"] == entries["a"] and "month = jan," in _bib.bibtex(entries["a"])
    with pytest.raises(ValueError, match="duplicate"):
        _bib.parse("@misc{a, title={x}}\n@misc{a, title={y}}")
    with pytest.raises(ValueError, match="unbalanced"):
        _bib.parse("@misc{a, title={x}")


def test_lookup_keeps_order_and_takes_references():
    bib = _bib.bibliography()
    found = _bib.lookup(["lomax2014", bib["lomax2000"], "lomax2014"])
    assert keys(found) == ["lomax2014", "lomax2000"]


def test_seis_citations_is_a_lazy_namespace():
    assert "citations" in dir(seis)
    assert seis.citations is citations
    with pytest.raises(AttributeError):
        citations.nope  # noqa: B018
