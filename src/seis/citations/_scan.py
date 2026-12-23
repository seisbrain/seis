"""Find the seis names a program uses, from its source.

The code is parsed with `ast`, never imported or run. A file has one list of
the names its imports of seis and ObsPy bind, wherever they stand, and every
name or attribute chain that starts with one of them is a use, as the import
is. A variable of the same name counts as a use, and an assignment to another
name (``x = nll``) is not followed.
"""

from __future__ import annotations

import ast
import glob
import importlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

#: The top-level packages whose uses are reported.
ROOTS = ("seis", "obspy")
SUFFIXES = (".py", ".ipynb")


@dataclass(frozen=True)
class Use:
    """One use: ``name`` (a dotted seis or ObsPy name) at ``line`` of
    ``path`` (of notebook cell ``cell``, counted from 1)."""

    path: str
    line: int
    name: str
    cell: int | None = None


def star_names(module: str) -> list[str]:
    """The names ``from <module> import *`` binds: the module's
    ``__all__``, else its public names (seis modules only)."""
    parts = module.split(".")
    if parts[0] != "seis" or "__main__" in parts:  # it would run the CLI
        return []
    try:
        mod = importlib.import_module(module)
    except ImportError:
        return []
    names = getattr(mod, "__all__", None)
    if names is None:
        names = [n for n in vars(mod) if not n.startswith("_")]
    return list(names)


def _uses(path: str, trees: list[tuple[int | None, ast.Module]]) -> list[Use]:
    """The uses in one file: its tree, or the trees of its notebook cells."""
    nodes = [(cell, node) for cell, tree in trees for node in ast.walk(tree)]
    names: dict[str, set[str]] = defaultdict(set)  # what each imported name is
    uses = []
    for cell, node in nodes:
        if isinstance(node, ast.Import):
            modules = [a for a in node.names if a.name.split(".")[0] in ROOTS]
            for a in modules:
                uses.append(Use(path, node.lineno, a.name, cell))
                root = a.name.split(".")[0]
                names[a.asname or root].add(a.name if a.asname else root)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            module = node.module or ""
            if module.split(".")[0] not in ROOTS:
                continue
            for a in node.names:
                star = a.name == "*"
                name = module if star else f"{module}.{a.name}"
                uses.append(Use(path, node.lineno, name, cell))
                for bound in star_names(module) if star else [a.name]:
                    names[a.asname or bound].add(f"{module}.{bound}")
    inner = set()  # the parts of longer chains, which ast.walk() gives first
    for cell, node in nodes:
        if isinstance(node, ast.Attribute):
            inner.add(node.value)
        if node in inner:
            continue
        attrs = ""
        first = node
        while isinstance(first, ast.Attribute):
            attrs = f".{first.attr}{attrs}"
            first = first.value
        if isinstance(first, ast.Name):
            for name in sorted(names.get(first.id, ())):
                uses.append(Use(path, first.lineno, name + attrs, cell))
    return sorted(uses, key=lambda use: (use.cell or 0, use.line))


# --- files ---------------------------------------------------------------

#: What IPython adds to Python: the code after ``%time`` and ``%timeit`` is
#: kept, other commands (``%matplotlib inline``, ``!ls``, ``f?``) are not.
TIMED = re.compile(r"^(\s*)%%?time(?:it)?\b(?:[ \t]+-\w+(?:[ \t]+\d+)?)*[ \t]*", re.M)
COMMAND = re.compile(r"^[ \t]*(?:[%!?](?![\s=]).*|[\w.]+\?+[ \t]*)$", re.M)
#: The first line of a cell in another language, such as ``%%bash``.
OTHER = re.compile(r"\s*%%(?!time|timeit|capture|prun)")


def _code_cells(path: Path) -> list[tuple[int, str]]:
    """The Python cells of a Jupyter notebook, numbered from 1."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list) or not all(isinstance(c, dict) for c in cells):
        raise ValueError("not a Jupyter notebook: no list of cells")
    out = []
    for i, cell in enumerate(cells, start=1):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        if not isinstance(source, str):
            raise ValueError(f"not a Jupyter notebook: cell {i} has no source text")
        if not OTHER.match(source):
            out.append((i, COMMAND.sub("", TIMED.sub(r"\1", source))))
    return out


def scan_file(path: Path) -> tuple[list[Use], list[tuple[str, str]]]:
    """The uses in one file, and the problems that kept parts of it from
    being read (``(location, message)``)."""
    name = str(path)
    errors: list[tuple[str, str]] = []
    try:
        if path.suffix != ".ipynb":
            return _uses(name, [(None, ast.parse(path.read_bytes()))]), []
        trees: list[tuple[int | None, ast.Module]] = []
        for number, source in _code_cells(path):
            try:
                trees.append((number, ast.parse(source)))
            except SyntaxError as e:
                errors.append((f"{name}[cell {number}]:{e.lineno}", e.msg))
        return _uses(name, trees), errors
    except SyntaxError as e:
        return [], [(f"{name}:{e.lineno}", e.msg)]
    except (OSError, ValueError) as e:
        return [], [(name, str(e))]


def scan_paths(paths) -> tuple[list[Path], list[Use], list[tuple[str, str]]]:
    """The files of ``paths``, the uses in them, and the problems that kept
    files or cells from being read."""
    found = files(paths)
    uses: list[Use] = []
    errors: list[tuple[str, str]] = []
    for path in found:
        more, problems = scan_file(path)
        uses += more
        errors += problems
    return found, uses, errors


def _skip_dir(path: Path) -> bool:
    """Hidden directories, caches and virtual environments."""
    return (
        path.name.startswith(".")
        or path.name in ("__pycache__", "node_modules", "site-packages")
        or (path / "pyvenv.cfg").exists()
    )


def _walk(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not _skip_dir(here / d))
        out += [here / f for f in sorted(filenames) if Path(f).suffix in SUFFIXES]
    return out


def files(paths) -> list[Path]:
    """The Python files and notebooks of ``paths`` (files, directories
    searched recursively, or glob patterns), once each."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    out: list[Path] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            out += _walk(path)
        elif path.is_file():
            if path.suffix not in SUFFIXES:
                raise ValueError(
                    f"paths: {item} is not a Python file (.py) or notebook (.ipynb)"
                )
            out.append(path)
        else:
            matches = sorted(glob.glob(str(item), recursive=True))
            if not matches:
                raise ValueError(f"paths: no file or directory matches {item}")
            for match in map(Path, matches):
                if match.is_dir():
                    out += _walk(match)
                elif match.suffix in SUFFIXES:
                    out.append(match)
    return list(dict.fromkeys(out))
