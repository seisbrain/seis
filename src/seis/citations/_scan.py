"""Find the seis symbols a program uses, by static analysis of its source.

The code is parsed with `ast`, never imported or run. Imports of seis and
ObsPy are followed through aliases (``import seis.locate.nonlinloc as
nll``, ``from seis import pick``, star imports, ``x = nll``) with Python's
scoping: a name assigned, a parameter or a loop variable shadows an alias
from where it is bound (class bodies and type parameters included), and
the branches of ``if``, ``try``, ``match`` and loops each keep the aliases
they may bind, unless they end in ``return``, ``raise``, ``break`` or
``continue``. Jupyter cells run as one module, with the Python under
``%time``, ``%timeit``, ``%%time`` and the like; marimo cells take the
names other cells define. A use is an import of a seis module or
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
import re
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
    """The uses of seis and ObsPy in one module or notebook.

    Statements run in order on an environment of aliases (a name to the
    dotted names it may stand for). A statement that does not fall through
    (``return``, ``raise``, ``break``, ``continue``) gives None; branches
    merge the environments of the paths that reach the next statement.
    Function bodies run after the scope that defines them, as they are
    called later, with the aliases the scope ends with.
    """

    def __init__(self, path: str, marimo: bool = False):
        self.path = path
        self.marimo = marimo
        self.uses: list[Use] = []
        self.cell: int | None = None
        self.record = True
        self.cells: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, int | None]] = []
        self.globals: Env = {}  # the module's aliases, for `global` names
        self.global_writes: Env = {}  # aliases functions bind to `global` names
        self._returns: list[list[Env]] = []  # per function being run
        self._loops: list[tuple[list[Env], list[Env]]] = []  # breaks, continues
        self._enclosing: Env | None = None  # in a class body: the scope around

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
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                self.expr(default, env)
            outer = env if self._enclosing is None else self._enclosing
            shadow = _locals([], node.args)
            saved, self._enclosing = self._enclosing, None
            self.expr(node.body, {k: v for k, v in outer.items() if k not in shadow})
            self._enclosing = saved
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            self._comprehension(node, env)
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

    def _comprehension(self, node, env: Env) -> None:
        """A comprehension's own scope: its first iterable is read where it
        stands; the rest sees the enclosing function or module (not a class
        body) less its loop variables. ``:=`` binds in the scope around."""
        outer = env if self._enclosing is None else self._enclosing
        bound = set().union(*(_target_names(g.target) for g in node.generators))
        inner = {k: v for k, v in outer.items() if k not in bound}
        saved, self._enclosing = self._enclosing, None
        for i, gen in enumerate(node.generators):
            self.expr(gen.iter, env if i == 0 else inner)
            for cond in gen.ifs:
                self.expr(cond, inner)
        for part in ("elt", "key", "value"):
            self.expr(getattr(node, part, None), inner)
        self._enclosing = saved
        for walrus in ast.walk(node):
            if isinstance(walrus, ast.NamedExpr):
                name = walrus.target.id
                self._bind(env, [name], inner.get(name, frozenset()))

    # --- statements --------------------------------------------------

    def run(self, body: list[ast.stmt], env: Env, deferred: list, trace=None):
        """Run ``body`` from ``env``: the aliases bound after it, or None if
        it does not fall through. ``trace`` collects the aliases after each
        statement (for the handlers of a ``try``)."""
        out: Env | None = dict(env)
        for stmt in body:
            assert out is not None
            out = self.stmt(stmt, out, deferred)
            if out is None:
                return None
            if trace is not None:
                trace.append(out)
        return out

    def scope(self, body: list[ast.stmt], env: Env, top: bool = False) -> Env:
        """Run a module or function body, then the functions it defines."""
        deferred: list = []
        self._returns.append([])
        out = self.run(body, env, deferred)
        returned = self._returns.pop()
        final = _merge(*(e for e in [out, *returned] if e is not None))
        if top:
            self.globals = final
            self._functions(deferred, final)
        else:
            for item in deferred:
                self.function(item, final)
        return final

    def _functions(self, deferred: list, env: Env) -> None:
        """Run a module's functions. Where they bind aliases to ``global``
        names (``global x; from seis import x``), first run them unrecorded
        until those aliases stop changing, as any of them may run first."""
        if any(
            isinstance(n, ast.Global) for item in deferred for n in ast.walk(item[0])
        ):
            record, self.record = self.record, False
            for _ in deferred:
                before = dict(self.global_writes)
                for item in deferred:
                    self.function(item, _merge(env, self.global_writes))
                if self.global_writes == before:
                    break
            self.record = record
        for item in deferred:
            self.function(item, _merge(env, self.global_writes))

    def _bind(self, env: Env, names, targets: frozenset[str] = frozenset()) -> None:
        for name in names:
            if targets:
                env[name] = targets
            else:
                env.pop(name, None)

    def stmt(self, node: ast.stmt, env: Env, deferred: list) -> Env | None:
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
            for default in [*args.defaults, *args.kw_defaults]:
                self.expr(default, env)
            typed = _without(env, _type_params(node))  # the annotation scope
            every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            every += [a for a in (args.vararg, args.kwarg) if a is not None]
            for part in [*(a.annotation for a in every), node.returns]:
                self.expr(part, typed)
            if self.marimo and _is_marimo_cell(node):
                self.cells.append((node, self.cell))
            else:
                deferred.append((node, self.cell))
            self._bind(env, [node.name])
            return env
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                self.expr(dec, env)
            typed = _without(env, _type_params(node))
            for part in [*node.bases, *node.keywords]:
                self.expr(part, typed)
            saved = self._enclosing
            if saved is None:
                self._enclosing = env
            inner: list = []
            self.run(node.body, typed, inner)
            self._enclosing = saved
            deferred.extend(inner)  # methods see the scope around, not the class
            self._bind(env, [node.name])
            return env
        if isinstance(node, ast.TypeAlias):
            self.expr(node.value, _without(env, _type_params(node)))
            self._bind(env, [node.name.id])
            return env
        if isinstance(node, ast.Assign):
            self.expr(node.value, env)
            for target in node.targets:
                self._assign(target, node.value, env)
            return env
        if isinstance(node, ast.AnnAssign):
            self.expr(node.annotation, env)
            if node.value is not None:  # `x: int` alone binds nothing
                self.expr(node.value, env)
                self._assign(node.target, node.value, env)
            return env
        if isinstance(node, ast.AugAssign):
            self.expr(node.value, env)
            self._store(node.target, env, frozenset())
            return env
        if isinstance(node, ast.Delete):
            for target in node.targets:
                self._store(target, env, frozenset())
            return env
        if isinstance(node, (ast.Return, ast.Raise)):
            for child in ast.iter_child_nodes(node):
                self.expr(child, env)
            if isinstance(node, ast.Return) and self._returns:
                self._returns[-1].append(env)
            return None
        if isinstance(node, (ast.Break, ast.Continue)):
            if self._loops:
                breaks, continues = self._loops[-1]
                (continues if isinstance(node, ast.Continue) else breaks).append(env)
            return None
        if isinstance(node, ast.If):
            self.expr(node.test, env)
            body = self.run(node.body, env, deferred)
            return _join(body, self.run(node.orelse, env, deferred))
        if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            inner = dict(env)
            if isinstance(node, ast.While):
                self.expr(node.test, env)
            else:
                self.expr(node.iter, env)
                self._store(node.target, inner, frozenset())
            self._loops.append(([], []))
            looped = self.run(node.body, inner, deferred)
            breaks, continues = self._loops.pop()
            # the loop ends (or never starts) at its test, then runs `else`
            ended = _join(env, looped, *continues)
            assert ended is not None
            return _join(self.run(node.orelse, ended, deferred), *breaks)
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr, env)
                if item.optional_vars is not None:
                    self._store(item.optional_vars, env, frozenset())
            return self.run(node.body, env, deferred)
        if isinstance(node, (ast.Try, ast.TryStar)):
            trace: list[Env] = []
            body = self.run(node.body, env, deferred, trace)
            start = _merge(env, *trace)  # where the body may have raised
            branches = [None if body is None else self.run(node.orelse, body, deferred)]
            for handler in node.handlers:
                self.expr(handler.type, start)
                inner = dict(start)
                if handler.name:
                    inner.pop(handler.name, None)
                branches.append(self.run(handler.body, inner, deferred))
            after = _join(*branches)
            final = self.run(
                node.finalbody, start if after is None else after, deferred
            )
            return None if after is None else final
        if isinstance(node, ast.Match):
            self.expr(node.subject, env)
            branches = []
            for case in node.cases:
                for part in ast.walk(case.pattern):  # values and classes matched
                    if isinstance(part, ast.MatchValue):
                        self.expr(part.value, env)
                    elif isinstance(part, ast.MatchClass):
                        self.expr(part.cls, env)
                    elif isinstance(part, ast.MatchMapping):
                        for key in part.keys:
                            self.expr(key, env)
                inner = dict(env)
                self._bind(inner, _pattern_names(case.pattern))
                self.expr(case.guard, inner)
                branches.append(self.run(case.body, inner, deferred))
            last = node.cases[-1]
            catch_all = (
                isinstance(last.pattern, ast.MatchAs)
                and last.pattern.pattern is None
                and last.guard is None
            )
            return _join(*branches) if catch_all else _join(env, *branches)
        # Expr, Assert, Global, Pass, ...: their expressions
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expr(child, env)
        return env

    def _assign(self, target: ast.AST, value: ast.expr, env: Env) -> None:
        """Bind ``target = value``, pairing the items of tuples and lists
        written out on both sides (``a, b = seis.pick, seis.waveform``)."""
        pairs = list(_pairs(target, value))
        resolved = [
            (t, frozenset() if v is None else self._resolve(v, env)) for t, v in pairs
        ]
        for t, targets in resolved:
            self._store(t, env, targets)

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
        binds parameters (a marimo cell's, to other cells' names). The
        aliases at its ends (returns included)."""
        node, cell = item
        saved = self.cell, self._loops, self._enclosing
        self.cell, self._loops, self._enclosing = cell, [], None
        scope = _scope(node.body, node.args)
        hidden = scope.names | _type_params(node)
        env = {k: v for k, v in outer.items() if k not in hidden}
        known = _merge(self.globals, self.global_writes)
        for name in scope.globals:
            env.pop(name, None)
            if name in known:
                env[name] = known[name]
        env.update(params or {})
        out = self.scope(node.body, env)
        for name in scope.globals & out.keys():
            self.global_writes[name] = (
                self.global_writes.get(name, frozenset()) | out[name]
            )
        self.cell, self._loops, self._enclosing = saved
        return out

    def module(self, body: list[ast.stmt]) -> None:
        """Run a module; then a marimo app's cells, whose parameters are
        the names the other cells define (found by running the cells until
        they bind nothing new)."""
        env = self.scope(body, {}, top=True)
        if not self.cells:
            return
        self.record = False
        shared: Env = {}
        for _ in range(len(self.cells)):
            defined = []
            for node, cell in self.cells:
                out = self.function((node, cell), env, self._params(node, shared))
                bound = _locals(node.body, None)
                defined.append({k: v for k, v in out.items() if k in bound})
            if _merge(*defined) == shared:
                break
            shared = _merge(*defined)
        self.record = True
        for node, cell in self.cells:
            self.function((node, cell), env, self._params(node, shared))

    @staticmethod
    def _params(node, shared: Env) -> Env:
        names = {a.arg for a in node.args.args}
        return {k: v for k, v in shared.items() if k in names}

    def notebook(self, cells) -> None:
        """Run a Jupyter notebook's cells (``(number, tree)``) as one
        module: functions run after the last cell."""
        env: Env = {}
        deferred: list = []
        for number, tree in cells:
            self.cell = number
            out = self.run(tree.body, env, deferred)
            env = env if out is None else out
        self.globals = env
        self._functions(deferred, env)


def _join(*envs: Env | None) -> Env | None:
    """The aliases the paths that fall through may bind; None if none does."""
    reached = [e for e in envs if e is not None]
    return _merge(*reached) if reached else None


def _without(env: Env, names: set[str]) -> Env:
    return {k: v for k, v in env.items() if k not in names} if names else env


def _type_params(node) -> set[str]:
    """The type parameters of a generic function, class or alias."""
    return {p.name for p in getattr(node, "type_params", ())}


def _pairs(target: ast.AST, value: ast.expr | None):
    """``(target, value)`` pairs of an assignment, item by item where both
    sides are tuples or lists of the same length (no ``*``); the value is
    None where it is not known."""
    sides = (ast.Tuple, ast.List)
    if (
        isinstance(target, sides)
        and isinstance(value, sides)
        and len(target.elts) == len(value.elts)
        and not any(isinstance(e, ast.Starred) for e in [*target.elts, *value.elts])
    ):
        for t, v in zip(target.elts, value.elts, strict=True):
            yield from _pairs(t, v)
    elif isinstance(target, sides):
        yield target, None
    else:
        yield target, value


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


#: Cell magics whose cell is Python (the rest, like ``%%bash``, are not).
PYTHON_CELL_MAGICS = ("time", "timeit", "capture", "prun")
#: Line magics followed by Python, with their options that take a value.
TIMING_MAGICS = {"time": "", "timeit": "nrp", "prun": "slTD"}
TIMING = re.compile(r"(\s*)%(time|timeit|prun)\b")
OPTION = re.compile(r"\s+-([A-Za-z]+)")
VALUE = re.compile(r"\s*\S*")  # always matches
#: ``files = !ls``, ``t = %timeit -o f()``: the value of a shell or magic.
ESCAPED_VALUE = re.compile(r"(\s*[\w.,\[\]()* ]+=\s*)[!%]")


def _timed_code(line: str) -> str | None:
    """The Python after ``%time``, ``%timeit`` or ``%prun`` and their
    options, indented as the line; None for other lines."""
    timed = TIMING.match(line)
    if timed is None:
        return None
    rest, takes = line[timed.end() :], TIMING_MAGICS[timed.group(2)]
    while (option := OPTION.match(rest)) is not None:
        rest = rest[option.end() :]
        if option.group(1)[-1] in takes:
            value = VALUE.match(rest)
            assert value is not None
            rest = rest[value.end() :]
    return timed.group(1) + rest.lstrip()


def _escaped(line: str) -> str:
    """A line of IPython syntax as Python, without IPython: the value of a
    shell or magic assignment None, magics, shell lines and help blank."""
    stripped = line.strip()
    value = ESCAPED_VALUE.match(line)
    if value is not None:
        return value.group(1) + "None"
    if stripped.startswith(("%", "!", "?")) or stripped.endswith("?"):
        return ""
    return line


class _Lines:
    """Where a cell's lines start logical lines: not inside brackets or a
    triple-quoted string, nor after a backslash (IPython's escapes only
    count there; ``% f(x)`` inside brackets is Python)."""

    def __init__(self):
        self.depth = 0
        self.quote: str | None = None  # an open triple quote
        self.joined = False

    @property
    def starting(self) -> bool:
        return self.depth == 0 and self.quote is None and not self.joined

    def feed(self, line: str) -> None:
        i, n = 0, len(line)
        while i < n:
            if self.quote is not None:
                end = line.find(self.quote, i)
                if end < 0:
                    break
                i, self.quote = end + 3, None
                continue
            c = line[i]
            if c == "#":
                n = i  # the backslash test below ignores the comment
                break
            if c in "\"'":
                if line.startswith(c * 3, i):
                    self.quote, i = c * 3, i + 3
                    continue
                i += 1
                while i < n and line[i] != c:
                    i += 2 if line[i] == "\\" else 1
            elif c in "([{":
                self.depth += 1
            elif c in ")]}":
                self.depth = max(self.depth - 1, 0)
            i += 1
        self.joined = self.quote is None and line[:n].rstrip().endswith("\\")


def _ipython():
    """IPython's transformer of cells to Python, or None without IPython."""
    try:  # IPython is optional: not a dependency of seis
        module = importlib.import_module("IPython.core.inputtransformer2")
    except ImportError:
        return None
    return module.TransformerManager().transform_cell


def _python_lines(source: str) -> str | None:
    """A cell's source as Python, line for line; None for a cell of another
    language (``%%bash``). The code under ``%%time`` and after ``%time``,
    ``%timeit`` and ``%prun`` is kept; the rest of IPython's syntax is
    rewritten by IPython where it is installed, else blanked (``x = !ls``
    becomes ``x = None``)."""
    lines = source.splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None and lines[first].lstrip().startswith("%%"):
        magic = lines[first].lstrip()[2:].split(maxsplit=1)
        if not magic or magic[0] not in PYTHON_CELL_MAGICS:
            return None
        lines[first] = ""
    transform = _ipython()
    state, out = _Lines(), []
    for line in lines:
        if state.starting:
            code = _timed_code(line)
            if code is not None:
                line = code
            elif transform is None:
                line = _escaped(line)
        state.feed(line)
        out.append(line)
    if transform is None:
        return "\n".join(out)
    blank = next((i for i, line in enumerate(out) if line.strip()), len(out))
    return "\n" * blank + transform("\n".join(out[blank:]))  # it drops them


def _code_cells(path: Path) -> list[tuple[int, str]]:
    """The code cells of a Jupyter notebook, numbered from 1, as Python
    (`_python_lines`); cells of another language are left out."""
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
        python = _python_lines(source)
        if python is not None:
            out.append((i, python))
    return out


def scan_file(path: Path) -> tuple[list[Use], list[tuple[str, str]]]:
    """The uses in one file, and the problems that kept parts of it from
    being read (``(location, message)``)."""
    name = str(path)
    errors: list[tuple[str, str]] = []
    try:
        if path.suffix == ".ipynb":
            analyzer = Analyzer(name)
            trees = []
            for number, source in _code_cells(path):
                try:
                    trees.append((number, ast.parse(source)))
                except SyntaxError as e:
                    errors.append((f"{name}[cell {number}]:{e.lineno}", e.msg))
            analyzer.notebook(trees)
        else:
            tree = ast.parse(path.read_bytes(), filename=name)
            analyzer = Analyzer(name, marimo=_is_marimo(tree))
            analyzer.module(tree.body)
    except SyntaxError as e:
        return [], [(f"{name}:{e.lineno}", e.msg)]
    except (OSError, ValueError) as e:
        return [], [(name, str(e))]
    except RecursionError:
        return [], [(name, "nested too deeply to analyse")]
    return analyzer.uses, errors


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
