"""`seis.citations.scan` and ``seis citations``: the uses found in a project
of every import form, aliases, shadowing, branches, marimo and Jupyter
notebooks, files with syntax errors, and the command line end to end."""

from __future__ import annotations

import json
import os
import sys
import types

import citations_helpers as _project
import pytest

from seis import _cli, citations
from seis.citations import _bib, _scan
from seis.warnings import CitationScanWarning


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return _project.make(tmp_path_factory.mktemp("project"))


def uses_of(root, name: str) -> set[tuple[int, str]]:
    found, errors = _scan.scan_file(root / name)
    assert not errors
    return {(u.line, u.name) for u in found}


def test_every_import_form(project):
    assert uses_of(project, "imports.py") == {
        (3, "obspy"),
        (4, "seis"),
        (5, "seis.locate.hypoinverse"),
        (6, "seis.locate.nonlinloc"),
        (7, "seis.pick"),
        (8, "seis.locate.nonlinloc.locate"),
        (9, "seis.source.hash"),
        (10, "seis.waveform.cluster"),
        (14, "seis.locate.hypoinverse.locate"),
        (15, "seis.source.hash.focal_mechanisms"),  # import seis, full name
        (16, "seis.locate.nonlinloc.travel_time_grids"),
        (17, "seis.pick.filterpicker"),
        (18, "seis.locate.nonlinloc.locate"),
        (19, "seis.source.hash.takeoff_table"),  # the star import
        (20, "seis.waveform.cluster"),
        (21, "seis.spool"),  # the method called on its result is not followed
        (22, "seis.Spool"),
        (23, "obspy.read"),
        (24, "seis.locate.hypoinverse"),
        (25, "seis.locate.hypoinverse.locate"),  # through alias = hypo
        (26, "seis.pick.filterpicker"),
        (27, "seis.pick.filterpicker"),
    }


def test_shadowing(project):
    # a parameter, a local variable, a lambda parameter and a comprehension
    # variable named hash hide the module; a function using the global does not
    assert uses_of(project, "shadow.py") == {
        (2, "seis.source.hash"),
        (15, "seis.source.hash.focal_mechanisms"),
        (20, "seis.source.hash.takeoff_table"),
    }
    assert uses_of(project, "reassigned.py") == {
        (2, "seis.source.hash"),
        (4, "seis.source.hash.focal_mechanisms"),
    }


def test_conditional_imports(project):
    assert uses_of(project, "conditional.py") == {
        (3, "seis.locate.growclust"),
        (7, "seis.locate.growclust"),
        (10, "seis.locate.hypodd"),
        (12, "seis.locate.growclust.relocate"),
        (13, "seis.locate.hypodd.relocate"),
    }


def test_marimo_cells_share_their_names(project):
    # the third cell's own hdd hides the first cell's
    assert uses_of(project, "marimo_app.py") == {
        (8, "seis.locate.hypodd"),
        (10, "seis.locate.hypodd"),
        (15, "seis.locate.hypodd.relocate"),
        (28, "seis.locate.hypodd"),  # an alias of a parameter, two cells on
        (29, "seis.locate.hypodd"),
        (34, "seis.locate.hypodd.relocate"),
    }


def test_flow(project):
    """Annotations, unpacking, patterns, class bodies and type parameters;
    no use on a path where the alias is gone (p.baer(5), r.baer(4)), nor of
    a type parameter named seis (line 55)."""
    pick = "seis.pick"
    assert uses_of(project, "flow.py") == {
        (3, "seis"),
        (4, pick),
        (6, "seis.Patch"),  # an annotation alone
        (7, pick),
        (8, f"{pick}.baer"),  # q: object = seis.pick
        (9, pick),
        (9, "seis.waveform"),
        (10, f"{pick}.ar_aic"),  # unpacked
        (11, "seis.waveform.cluster"),
        (16, pick),
        (17, f"{pick}.baer"),
        (22, "seis.Spool"),  # matched classes and values
        (22, "seis.Patch"),
        (24, "seis.waveform.CHANNELS"),
        (31, pick),
        (35, f"{pick}.baer"),  # bound before the break
        (39, f"{pick}.baer"),  # a function in a branch sees the later import
        (42, pick),
        (43, pick),
        (48, f"{pick}.baer"),  # comprehensions and lambdas skip the class body
        (49, f"{pick}.ar_aic"),
        (57, "seis.Spool"),
        (62, pick),
        (65, f"{pick}.baer"),  # bound in the try before the raise
        (67, "seis.spool"),
        (72, pick),
        (74, f"{pick}.baer"),  # bound before the continue
        (78, pick),
        (79, f"{pick}.baer"),  # := in a comprehension binds in the function
        (87, "seis.source"),
        (91, "seis.source.kagan_angle"),  # imported by another function, global
    }


def test_every_statement_kind(project):
    found = uses_of(project, "tour.py")
    hypo = "seis.locate.hypoinverse"
    expected = {
        (4, "obspy"),
        (5, hypo),
        (6, "seis.core.traveltime"),
        (7, "seis.nope"),
        (13, hypo),
        (14, f"{hypo}.locate"),
        (15, hypo),
        (17, f"{hypo}.locate_arrays"),
        (22, f"{hypo}.origin_table"),
        (26, f"{hypo}.layered_model"),
        (30, f"{hypo}.io"),
        (31, hypo),
        (33, f"{hypo}.DEFAULTS"),
        (38, hypo),
        (39, f"{hypo}.STATUS"),  # through the walrus
        (40, f"{hypo}.REMARKS"),
        (41, f"{hypo}.CrustModel"),
        (42, f"{hypo}.HYPOINVERSE_DEFAULTS"),
        (42, "seis.core.traveltime.first_arrival"),  # a star import without __all__
        (45, f"{hypo}.CrustModel"),
        (46, f"{hypo}.locate"),
        (49, f"{hypo}.locate_arrays"),
        (59, f"{hypo}.REMARKS"),  # a default value
        (73, f"{hypo}.origin_table"),  # declared global in a nested function
        (82, f"{hypo}.CrustModel"),  # annotations
        (82, f"{hypo}.REMARKS"),
        (84, f"{hypo}.locate"),  # the comprehension's own hypo hides nothing here
        (87, hypo),  # *rest is not an alias
        (90, f"{hypo}.CrustModel"),  # a class decorator
    }
    assert found == expected


def test_scan_table(project):
    with pytest.warns(CitationScanWarning, match="2 files or cells") as record:
        table = citations.scan(project, root=project)
    message = str(record[0].message)
    assert "broken.py:3" in message and "notebook.ipynb[cell 3]:1" in message
    assert list(table.columns) == ["path", "cell", "line", "name", "key"]
    assert not table.duplicated().any()
    paths = set(table["path"])
    assert "sub/nested.py".replace("/", os.sep) in paths
    assert not {p for p in paths if "skipped" in p}  # hidden and venv dirs
    nested = table[table["path"].str.startswith("sub")]
    assert set(nested["key"]) == {"seis", "kagan1991"}
    nb = table[table["path"] == "notebook.ipynb"]
    assert set(zip(nb["cell"], nb["line"], nb["name"], strict=True)) == {
        (2, 3, "seis.associate.octo"),
        (4, 1, "seis.associate.octo.associate"),
        (6, 3, "seis.associate.octo.travel_time_table"),  # under %%time
        (7, 1, "seis.associate.octo.station_tables"),  # after %time
        (7, 2, "seis.associate.octo.resolve_model"),  # after %timeit -n 10 ...
        (7, 4, "seis.locate.growclust.relocate"),  # imported in a later cell
        (8, 1, "seis.locate.growclust"),
        (9, 4, "seis.associate.octo.station_tables"),  # %prun -s cumulative
        (9, 5, "seis.source"),  # after `files = !ls` and `octo.associate?`
        (10, 3, "seis.source.local_magnitudes"),  # % and != continuing a line
        (10, 7, "seis.source.kagan_angle"),
    }
    assert "munchmeyer2024pyocto" in set(nb["key"])
    assert set(table.loc[table["name"] == "obspy.read", "key"]) == set(_bib.OBSPY)
    assert table["cell"].isna().sum() == len(table) - len(nb)


def test_scan_paths(project, monkeypatch):
    one = citations.scan(project / "sub" / "nested.py")
    assert set(one["line"]) == {1, 3}
    with pytest.warns(CitationScanWarning):
        globbed = citations.scan([str(project / "*.ipynb"), str(project / "su*")])
    assert set(map(os.path.basename, globbed["path"])) == {
        "notebook.ipynb",
        "nested.py",
    }
    monkeypatch.chdir(project / "sub")
    assert set(citations.scan()["path"]) == {"nested.py"}
    assert _scan.files([project / "sub", project / "sub" / "nested.py"]) == [
        project / "sub" / "nested.py"
    ]


def test_scan_finds_nothing(tmp_path):
    (tmp_path / "plain.py").write_text("import numpy\n")
    table = citations.scan(tmp_path)
    assert table.empty and list(table.columns) == [
        "path",
        "cell",
        "line",
        "name",
        "key",
    ]
    assert citations.format(table) == ""


@pytest.mark.parametrize("name", ["missing.py", "nothing*.py", "notes.txt"])
def test_scan_refuses_bad_paths(project, name):
    with pytest.raises(ValueError, match="paths: "):
        citations.scan(project / name)


@pytest.mark.parametrize(
    "text",
    ["{not json", '{"cells": null}', "[]", '{"cells": [{"cell_type": "code"}, 1]}'],
)
def test_unreadable_notebooks_are_reported(tmp_path, text):
    bad = tmp_path / "bad.ipynb"
    bad.write_text(text)
    found, errors = _scan.scan_file(bad)
    assert found == [] and errors[0][0] == str(bad)
    cell = {"cell_type": "code", "source": 3}
    bad.write_text(json.dumps({"cells": [cell]}))
    assert "cell 1 has no source text" in _scan.scan_file(bad)[1][0][1]


def test_unreadable_files_are_reported(tmp_path):
    deep = tmp_path / "deep.py"
    deep.write_text("import seis\nx = " + " + ".join(["seis.spool"] * 5000) + "\n")
    found, errors = _scan.scan_file(deep)
    assert found == [] and errors == [(str(deep), "nested too deeply to analyse")]
    found, errors = _scan.scan_file(tmp_path / "gone.py")
    assert found == [] and errors[0][0] == str(tmp_path / "gone.py")


def test_notebooks_without_ipython(project, monkeypatch):
    with_ipython = _scan.scan_file(project / "notebook.ipynb")
    monkeypatch.setattr(_scan, "_ipython", lambda: None)
    assert _scan.scan_file(project / "notebook.ipynb") == with_ipython
    assert _scan._python_lines("x = %timeit -o f()\nhelp?\n?help\n!ls") == (
        "x = None\n\n\n"
    )


def test_ipython_transforms_cells(monkeypatch):
    """IPython's transformer where IPython is installed (a stand-in here,
    so that both paths run with or without it)."""
    seen = []

    class TransformerManager:
        def transform_cell(self, text):
            seen.append(text)
            return text.replace("!ls", "None")

    for name in ("IPython", "IPython.core", "IPython.core.inputtransformer2"):
        module = types.ModuleType(name)
        module.TransformerManager = TransformerManager  # ty: ignore[unresolved-attribute]
        monkeypatch.setitem(sys.modules, name, module)
    assert _scan._python_lines("\n\nfiles = !ls\n%time f()") == "\n\nfiles = None\nf()"
    assert seen == ["files = !ls\nf()"]  # without the leading blank lines
    monkeypatch.setitem(sys.modules, "IPython.core.inputtransformer2", None)
    assert _scan._ipython() is None


def test_main_is_never_imported():
    # importing seis.__main__ would run the command line
    assert _scan.star_names("seis.__main__") == []
    assert citations._marks.keys_of("seis.__main__") == ("seis",)


def test_star_names():
    assert "locate" in _scan.star_names("seis.locate.hypoinverse")
    assert _scan.star_names("obspy") == []
    assert _scan.star_names("seis.nope") == []


# --- the command line -------------------------------------------------------


def run(capsys, *argv) -> tuple[int, str]:
    status = _cli.main(["citations", *map(str, argv)])
    return status, capsys.readouterr().out


def test_cli_text(project, capsys):
    status, out = run(capsys, project / "imports.py", project / "broken.py")
    assert status == 0
    assert out.startswith("seis citations: ")
    assert "1. Chambers, D. (" in out and "every use of seis:" in out
    assert "Lomax, A., Virieux, J." in out
    assert f"seis.locate.nonlinloc.locate: {project / 'imports.py'}:8, " in out
    assert "Method calls on objects" in out
    assert f"Not read, left out:\n    {project / 'broken.py'}:3" in out


def test_cli_formats(project, capsys, tmp_path):
    nb = project / "notebook.ipynb"
    with pytest.warns(CitationScanWarning):
        found = citations.scan(nb)["key"].unique().tolist()
    octo = sorted(found, key=lambda key: key != "seis")  # seis, then by first use
    assert octo[:2] == ["seis", "munchmeyer2024pyocto"]
    status, out = run(capsys, nb, "--format", "markdown")
    assert status == 0 and "- Münchmeyer, J. (2024)." in out
    assert f"    - `seis.associate.octo.associate`: {nb}[cell 4]:1" in out
    status, out = run(capsys, nb, "--format", "bibtex")
    assert out.startswith("% seis citations: ")
    assert list(_bib.parse(out)) == octo
    assert f"% seis.associate.octo: {nb}[cell 2]:3" in out
    assert f"% Not read, left out:\n%     {nb}[cell 3]:1: invalid syntax" in out
    status, out = run(capsys, nb, "--format", "json")
    data = json.loads(out)
    assert data["files"] == [str(nb)]
    assert [r["key"] for r in data["references"]] == octo
    assert data["references"][1]["uses"]["seis.associate.octo"] == [f"{nb}[cell 2]:3"]
    assert data["errors"] == [{"where": f"{nb}[cell 3]:1", "message": "invalid syntax"}]
    target = tmp_path / "refs.bib"
    status, out = run(capsys, nb, "--format", "bibtex", "--output", target)
    assert status == 0 and out == f"seis citations: wrote {target}\n"
    assert list(_bib.parse(target.read_text())) == octo
    with pytest.raises(SystemExit) as exit_:
        run(capsys, nb, "--output", tmp_path / "missing" / "refs.txt")
    assert exit_.value.code == 2
    assert "--output: cannot write" in capsys.readouterr().err


def test_cli_finds_nothing(tmp_path, capsys):
    (tmp_path / "plain.py").write_text("print(1)\n")
    status, out = run(capsys, tmp_path)
    assert status == 0
    assert out.startswith("seis citations: No use of seis or ObsPy found in 1 files.")


def test_cli_bad_arguments(capsys, tmp_path):
    with pytest.raises(SystemExit) as exit_:
        _cli.main(["citations", str(tmp_path / "missing.py")])
    assert exit_.value.code == 2
    assert "no file or directory matches" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exit_:
        _cli.main(["citations", "--format", "html"])
    assert exit_.value.code == 2
