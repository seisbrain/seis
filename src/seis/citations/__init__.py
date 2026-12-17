"""
What to cite when you use seis: the original programs, their papers and
the methods each function implements.

seis rewrites other people's programs and methods. Each function, class
or module that implements a published program or method is marked with
its references (`cite`), and seis's bibliography holds them with their
DOIs. `of()` gives the references of one function, `scan()` finds those
of a whole project by reading its source (without running it), and
`format()` writes them out as text, Markdown, BibTeX or JSON. On the
command line: ``seis citations [PATH ...]``.

```python
from seis import citations
import seis.locate.nonlinloc as nll

print(citations.format(citations.of(nll.locate)))
table = citations.scan("analysis/")  # the uses, one row per reference
print(citations.format(table, style="bibtex"))
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from seis import _lazy
from seis.citations._bib import STYLES, Reference, lookup, render
from seis.citations._marks import cite, keys_of, marks, name_of

if TYPE_CHECKING:  # imported on access: it needs seis.core
    from seis.citations._warnings import ScanWarning as ScanWarning

__getattr__, __dir__ = _lazy.attributes(
    __name__, globals(), names={"ScanWarning": "seis.citations._warnings"}
)


def of(obj) -> tuple[Reference, ...]:
    """
    The references to cite for using a seis function, class or module.

    They are the marks of the object, of each module and class along its
    name (a module's mark covers everything in it), and of the modules
    that define it, with seis itself first.

    Parameters
    ----------
    obj : callable, module or str
        A seis function, class, method or module, or its dotted name
        (``"seis.locate.nonlinloc.locate"``).

    Returns
    -------
    tuple of Reference
        The references, each once.

    Raises
    ------
    TypeError
        If ``obj`` is not a function, class, module or name.

    Examples
    --------
    ```python
    from seis import citations
    import seis.source.hash as hash

    for ref in citations.of(hash.focal_mechanisms):
        print(ref.text())
    ```
    """
    if isinstance(obj, str):
        name = obj
        extra: tuple[str, ...] = ()
    else:
        name = name_of(obj)
        extra = marks(obj)
    return lookup(keys_of(name) + extra)


def scan(paths=".", *, root: str | None = None):
    """
    Find the seis functions, classes and modules a project uses, and the
    references each needs.

    The files are parsed, never imported or run. Imports of seis are
    followed through their aliases (``import seis.locate.nonlinloc as
    nll``, then ``nll.locate(...)``; ``from seis import pick``; star
    imports; assignments such as ``locate = nll.locate``), with Python's
    scoping (a parameter or variable of the same name shadows an alias).
    Importing a seis module is a use of it, and so of its module's
    references. Method calls on objects (``st.filter()``) are not
    followed: the function or class that made the object is the use.
    ObsPy imports count as uses of ObsPy.

    Parameters
    ----------
    paths : str, path or list of them, default "."
        Python files (``.py``, marimo notebooks included), Jupyter
        notebooks (``.ipynb``), directories (searched recursively, without
        hidden directories and virtual environments) or glob patterns
        (``"src/**/*.py"``).
    root : str, optional
        Report paths relative to this directory.

    Returns
    -------
    pandas.DataFrame
        One row per use and reference: ``path``, ``cell`` (the code cell
        of a Jupyter notebook, counted from 1, else missing), ``line``,
        ``name`` (the seis or ObsPy name used) and ``key`` (the
        reference's bibliography key; `format()` writes them out). No
        rows when nothing is used.

    Raises
    ------
    ValueError
        If a path does not exist and matches no file, or a file is not
        Python or a notebook.

    Warns
    -----
    ScanWarning
        Files or notebook cells that could not be parsed (a syntax error),
        listed and left out; the rest are scanned.

    Examples
    --------
    ```python
    from seis import citations

    table = citations.scan(["analysis/", "notebooks/*.ipynb"])
    table.groupby("key")["name"].unique()
    print(citations.format(table))
    ```
    """
    import os
    import warnings

    import pandas as pd

    from seis.citations import _scan
    from seis.citations._warnings import ScanWarning

    uses, errors = [], []
    for path in _scan.files(paths):
        found, problems = _scan.scan_file(path)
        uses += found
        errors += problems
    if errors:
        listed = "; ".join(f"{where}: {message}" for where, message in errors)
        warnings.warn(
            f"{len(errors)} files or cells could not be parsed and were left "
            f"out: {listed}",
            ScanWarning,
            stacklevel=2,
        )
    rows = []
    for use in uses:
        path = use.path if root is None else os.path.relpath(use.path, root)
        for key in keys_of(use.name):
            rows.append((path, use.cell, use.line, use.name, key))
    table = pd.DataFrame(rows, columns=["path", "cell", "line", "name", "key"])
    table["cell"] = table["cell"].astype("Int64")
    table["line"] = table["line"].astype("int64")
    return table.drop_duplicates(ignore_index=True)


def format(entries, style: str = "text") -> str:
    """
    Write references out.

    Parameters
    ----------
    entries : iterable of Reference or str, or pandas.DataFrame
        References, their bibliography keys, or a table of `scan()` (its
        ``key`` column, each once in the order found).
    style : {"text", "markdown", "bibtex", "json"}, default "text"
        Plain text (author-year, with the DOI), a Markdown list, BibTeX
        entries, or a JSON list of the entries' fields.

    Returns
    -------
    str
        The references; empty when there are none.

    Raises
    ------
    ValueError
        For an unknown style.
    KeyError
        For a key that is not in seis's bibliography.

    Examples
    --------
    ```python
    from seis import citations

    print(citations.format(["lomax2000", "lomax2014"], style="bibtex"))
    ```
    """
    if style not in STYLES:
        raise ValueError(f"style: unknown style {style!r}; use one of {list(STYLES)}")
    keys = getattr(entries, "columns", None)
    if keys is not None:
        entries = entries["key"]
    return render(lookup(entries), style)


__all__ = ["Reference", "ScanWarning", "cite", "format", "of", "scan"]
