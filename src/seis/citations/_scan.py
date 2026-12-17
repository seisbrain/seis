"""Find the seis symbols a program uses, by static analysis of its source.

The code is parsed with `ast`, never imported or run. Imports of seis and
ObsPy are followed through aliases (``import seis.locate.nonlinloc as
nll``, ``from seis import pick``, star imports, ``x = nll``) with Python's
scoping: a name assigned, a parameter or a loop variable shadows an alias
from where it is bound, and the branches of ``if``, ``try`` and loops each
keep the aliases they may bind. A use is an import of a seis module or
name, or a name or attribute chain that resolves to one. Method calls on
objects (``st.filter()``) are not followed: the import or call that made
the object is the use.
"""

from __future__ import annotations

import ast
import glob
import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

#: The top-level packages whose uses are reported.
ROOTS = ("seis", "obspy")
SUFFIXES = (".py", ".ipynb")

Env = dict[str, frozenset[str]]


@dataclass(frozen=True)
class Use:
    """One use: ``name`` (a dotted seis or ObsPy name) at ``line`` of
    ``path`` (of notebook cell ``cell``, counted from 1)."""

    path: str
    line: int
    name: str
    cell: int | None = None


def _tracked(module: str | None) -> bool:
    return module is not None and module.split(".")[0] in ROOTS


def star_names(module: str) -> list[str]:
    """The names ``from <module> import *`` binds: the module's
    ``__all__``, else its public names (seis modules only)."""
    if module.split(".")[0] != "seis":
        return []
    try:
        mod = importlib.import_module(module)
    except ImportError:
        return []
    names = getattr(mod, "__all__", None)
    if names is None:
        names = [n for n in vars(mod) if not n.startswith("_")]
    return list(names)


def _merge(*envs: Env) -> Env:
    """The aliases any of ``envs`` may bind."""
    out: dict[str, frozenset[str]] = {}
    for env in envs:
        for name, targets in env.items():
            out[name] = out.get(name, frozenset()) | targets
    return {k: v for k, v in out.items() if v}


def _target_names(node: ast.AST) -> set[str]:
    """The names an assignment target binds."""
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _Bound(ast.NodeVisitor):
    """The names a function body binds in its own scope (not in nested
    functions or classes), less those declared global or nonlocal."""

    def __init__(self):
        self.names: set[str] = set()
        self.declared: set[str] = set()
        self.globals: set[str] = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_alias(self, node):
        if node.name != "*":
            self.names.add((node.asname or node.name).split(".")[0])

    def visit_FunctionDef(self, node):
        self.names.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node):
        pass

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_Lambda

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        if node.name:
            self.names.add(node.name)

    def visit_MatchMapping(self, node):
        if node.rest:
            self.names.add(node.rest)
        self.generic_visit(node)

    def visit_Global(self, node):
        self.declared.update(node.names)
        self.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.declared.update(node.names)


def _scope(body: list[ast.stmt], args: ast.arguments | None) -> _Bound:
    """The names a function binds (``names``, its parameters included, less
    those declared global or nonlocal) and those it declares global."""
    finder = _Bound()
    for stmt in body:
        finder.visit(stmt)
    if args is not None:
        finder.names |= {
            a.arg
            for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]
            + [a for a in (args.vararg, args.kwarg) if a is not None]
        }
    finder.names -= finder.declared
    return finder


def _locals(body: list[ast.stmt], args: ast.arguments | None) -> set[str]:
    return _scope(body, args).names


def _is_marimo_cell(node: ast.AST) -> bool:
    """A function decorated with ``@app.cell`` (or ``@app.cell(...)``)."""
    for dec in getattr(node, "decorator_list", ()):
        func = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(func, ast.Attribute) and func.attr == "cell":
            return True
    return False


class Analyzer:
    """The uses of seis and ObsPy in one module or notebook."""

    def __init__(self, path: str, marimo: bool = False):
        self.path = path
        self.marimo = marimo
        self.uses: list[Use] = []
        self.cell: int | None = None
        self.record = True
        self.cells: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, int | None]] = []
        self.globals: Env = {}  # the module's aliases, for `global` names

    # --- uses --------------------------------------------------------

    def _use(self, node: ast.stmt | ast.expr, name: str) -> None:
        if self.record:
            self.uses.append(Use(self.path, node.lineno, name, self.cell))

    def _resolve(self, node: ast.expr, env: Env) -> frozenset[str]:
        """The names a Name or attribute chain stands for."""
        attrs: list[str] = []
        while isinstance(node, ast.Attribute):
            attrs.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in env:
            return frozenset()
        suffix = "".join(f".{a}" for a in reversed(attrs))
        return frozenset(t + suffix for t in env[node.id])

    def expr(self, node: ast.AST | None, env: Env) -> None:
        """Record the uses in an expression."""
        if node is None:
            return
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
            node.ctx, ast.Load
        ):
            targets = self._resolve(node, env)
            if targets:
                for t in sorted(targets):
                    self._use(node, t)
                return
            if isinstance(node, ast.Attribute):
                self.expr(node.value, env)
            return
        if isinstance(node, ast.Lambda):
            inner = {k: v for k, v in env.items() if k not in _locals([], node.args)}
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                self.expr(default, env)
            self.expr(node.body, inner)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            bound = set().union(*(_target_names(g.target) for g in node.generators))
            inner = {k: v for k, v in env.items() if k not in bound}
            for i, gen in enumerate(node.generators):
                self.expr(gen.iter, env if i == 0 else inner)
                for cond in gen.ifs:
                    self.expr(cond, inner)
            for part in ("elt", "key", "value"):
                self.expr(getattr(node, part, None), inner)
            return
        if isinstance(node, ast.NamedExpr):
            self.expr(node.value, env)
            self._bind(env, [node.target.id], self._resolve(node.value, env))
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expr(child, env)
            elif isinstance(child, (ast.keyword, ast.comprehension, ast.arg)):
                for grand in ast.iter_child_nodes(child):
                    self.expr(grand, env)

    # --- statements --------------------------------------------------

    def block(self, body: list[ast.stmt], env: Env, top: bool = False) -> Env:
        """Run ``body`` from ``env``; the aliases bound after it. The
        functions defined in it run after it, as they are called later."""
        env = dict(env)
        deferred: list = []
        for stmt in body:
            env = self.stmt(stmt, env, deferred)
        if top:
            self.globals = env
        for item in deferred:
            self.function(item, env)
        return env

    def _bind(self, env: Env, names, targets: frozenset[str] = frozenset()) -> None:
        for name in names:
            if targets:
                env[name] = targets
            else:
                env.pop(name, None)

    def stmt(self, node: ast.stmt, env: Env, deferred: list) -> Env:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _tracked(alias.name):
                    self._use(node, alias.name)
                    if alias.asname:
                        env[alias.asname] = frozenset({alias.name})
                    else:
                        root = alias.name.split(".")[0]
                        env[root] = frozenset({root})
                else:
                    self._bind(env, [(alias.asname or alias.name).split(".")[0]])
            return env
        if isinstance(node, ast.ImportFrom):
            module = node.module if node.level == 0 else None
            for alias in node.names:
                if module is None or not _tracked(module):
                    if alias.name != "*":
                        self._bind(env, [alias.asname or alias.name])
                    continue
                if alias.name == "*":
                    self._use(node, module)
                    for name in star_names(module):
                        env[name] = frozenset({f"{module}.{name}"})
                    continue
                full = f"{module}.{alias.name}"
                self._use(node, full)
                env[alias.asname or alias.name] = frozenset({full})
            return env
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                self.expr(dec, env)
            args = node.args
            every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            every += [a for a in (args.vararg, args.kwarg) if a is not None]
            for part in [*args.defaults, *args.kw_defaults, node.returns]:
                self.expr(part, env)
            for arg in every:
                self.expr(arg.annotation, env)
            if self.marimo and _is_marimo_cell(node):
                self.cells.append((node, self.cell))
            else:
                deferred.append((node, self.cell))
            self._bind(env, [node.name])
            return env
        if isinstance(node, ast.ClassDef):
            for part in [*node.decorator_list, *node.bases, *node.keywords]:
                self.expr(part, env)
            inner: list = []
            class_env = dict(env)
            for stmt in node.body:
                class_env = self.stmt(stmt, class_env, inner)
            deferred.extend(inner)  # methods see the module, not the class
            self._bind(env, [node.name])
            return env
        if isinstance(node, ast.Assign):
            self.expr(node.value, env)
            targets = self._resolve(node.value, env)
            for target in node.targets:
                self._store(target, env, targets)
            return env
        if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            self.expr(node.value, env)
            self._store(node.target, env, frozenset())
            return env
        if isinstance(node, ast.Delete):
            for target in node.targets:
                self._store(target, env, frozenset())
            return env
        if isinstance(node, ast.If):
            self.expr(node.test, env)
            return _merge(self.block(node.body, env), self.block(node.orelse, env))
        if isinstance(node, ast.While):
            self.expr(node.test, env)
            looped = self.block(node.body, env)
            return _merge(env, looped, self.block(node.orelse, _merge(env, looped)))
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.expr(node.iter, env)
            inner = dict(env)
            self._store(node.target, inner, frozenset())
            looped = self.block(node.body, inner)
            return _merge(env, looped, self.block(node.orelse, _merge(env, looped)))
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr, env)
                if item.optional_vars is not None:
                    self._store(item.optional_vars, env, frozenset())
            return self.block(node.body, env)
        if isinstance(node, (ast.Try, ast.TryStar)):
            body = self.block(node.body, env)
            start = _merge(env, body)
            branches = [self.block(node.orelse, body)]
            for handler in node.handlers:
                self.expr(handler.type, start)
                inner = dict(start)
                if handler.name:
                    inner.pop(handler.name, None)
                branches.append(self.block(handler.body, inner))
            return self.block(node.finalbody, _merge(*branches))
        if isinstance(node, ast.Match):
            self.expr(node.subject, env)
            branches = []
            for case in node.cases:
                inner = dict(env)
                self._bind(inner, _pattern_names(case.pattern))
                self.expr(case.guard, inner)
                branches.append(self.block(case.body, inner))
            return _merge(env, *branches)
        # Expr, Return, Raise, Assert, ...: their expressions
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expr(child, env)
        return env

    def _store(self, target: ast.AST, env: Env, targets: frozenset[str]) -> None:
        """Bind an assignment target: a name to ``targets`` (an alias of an
        alias), anything else unbinds the names in it."""
        if isinstance(target, ast.Name):
            self._bind(env, [target.id], targets)
            return
        if isinstance(target, (ast.Attribute, ast.Subscript)):
            self.expr(target.value, env)
            self.expr(getattr(target, "slice", None), env)
            return
        self._bind(env, _target_names(target))

    def function(self, item, outer: Env, params: Env | None = None) -> Env:
        """Run a function body: its locals shadow ``outer``; ``params``
        binds parameters (a marimo cell's, to other cells' names)."""
        node, cell = item
        saved, self.cell = self.cell, cell
        scope = _scope(node.body, node.args)
        env = {k: v for k, v in outer.items() if k not in scope.names}
        for name in scope.globals:
            env.pop(name, None)
            if name in self.globals:
                env[name] = self.globals[name]
        env.update(params or {})
        out = self.block(node.body, env)
        self.cell = saved
        return out

    def module(self, body: list[ast.stmt]) -> None:
        """Run a module; then a marimo app's cells, whose parameters are
        the names the other cells define."""
        env = self.block(body, {}, top=True)
        if not self.cells:
            return
        self.record = False
        defined: list[Env] = []
        for node, cell in self.cells:
            bound = _locals(node.body, None)
            out = self.function((node, cell), env)
            defined.append({k: v for k, v in out.items() if k in bound})
        self.record = True
        shared = _merge(*defined)
        for node, cell in self.cells:
            names = {a.arg for a in node.args.args}
            params = {k: v for k, v in shared.items() if k in names}
            self.function((node, cell), env, params)


def _pattern_names(pattern: ast.AST) -> set[str]:
    """The names a ``case`` pattern captures."""
    finder = _Bound()
    finder.visit(pattern)
    return finder.names


# --- files ---------------------------------------------------------------


def _is_marimo(tree: ast.Module) -> bool:
    imports = any(
        isinstance(n, ast.Import) and any(a.name == "marimo" for a in n.names)
        for n in ast.walk(tree)
    )
    return imports and any(_is_marimo_cell(n) for n in tree.body)


def _code_cells(path: Path) -> list[tuple[int, str]]:
    """The code cells of a Jupyter notebook, numbered from 1, with IPython
    magics and shell lines blanked; cells of a cell magic (``%%bash``) are
    left out."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for i, cell in enumerate(notebook.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        if source.lstrip().startswith("%%"):
            continue
        lines = [
            "" if line.lstrip().startswith(("%", "!")) else line
            for line in source.splitlines()
        ]
        cells.append((i, "\n".join(lines)))
    return cells


def scan_file(path: Path) -> tuple[list[Use], list[tuple[str, str]]]:
    """The uses in one file, and the problems that kept parts of it from
    being read (``(location, message)``)."""
    name = str(path)
    errors: list[tuple[str, str]] = []
    try:
        if path.suffix == ".ipynb":
            analyzer = Analyzer(name)
            env: Env = {}
            for number, source in _code_cells(path):
                try:
                    tree = ast.parse(source)
                except SyntaxError as e:
                    errors.append((f"{name}[cell {number}]:{e.lineno}", e.msg))
                    continue
                analyzer.cell = number
                env = analyzer.block(tree.body, env, top=True)
            return analyzer.uses, errors
        tree = ast.parse(path.read_bytes(), filename=name)
    except SyntaxError as e:
        return [], [(f"{name}:{e.lineno}", e.msg)]
    except (OSError, ValueError) as e:
        return [], [(name, str(e))]
    analyzer = Analyzer(name, marimo=_is_marimo(tree))
    analyzer.module(tree.body)
    return analyzer.uses, errors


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
