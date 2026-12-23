"""Helpers shared by the test directories (``from shared import ...``).

``tests/`` is on ``sys.path`` (pytest puts the directory of
``tests/conftest.py`` there), and no test directory has a module of this
name, so every directory imports the same module. Helpers that ship in the
wheel belong in :mod:`seis.test` instead; these need pytest or
hypothesis.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import io
import math
import os
import pickle
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from obspy.core import event as ev
from obspy.core.event import Catalog

from seis import Spool, examples
from seis.core import _lanes
from seis.core.grid import geometry
from seis.core.tables import to_catalog
from seis.core.times import to_utcdatetimes
from seis.test.reference._programs import PROGRAMS, available_programs
from seis.test.reference.pyocto import VERSION as PYOCTO_VERSION


def programs() -> dict[str, dict]:
    """The entries of ``docs/programs.toml``, the one list of the programs."""
    path = Path(__file__).resolve().parents[1] / "docs" / "programs.toml"
    if not path.is_file():
        pytest.skip(
            f"{path} is not here (the tests run outside the repository)",
            allow_module_level=True,
        )
    return tomllib.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# environment switches, oracles and markers
# --------------------------------------------------------------------------

_OFF = ("", "0", "false", "no", "off")
_ON = ("1", "true", "yes", "on")


def env_flag(name: str) -> bool:
    """
    Whether the environment switch ``name`` (``SEIS_SLOW_TESTS``,
    ``SEIS_GOLDEN_EXACT``, ...) is on. One rule for every switch, the same
    as ``seis_testsupport::env::flag`` in Rust: off when unset, empty, ``0``,
    ``false``, ``no`` or ``off``; on for ``1``, ``true``, ``yes`` or ``on``
    (case-insensitive, surrounding ASCII whitespace ignored); any other value
    raises ``ValueError``, so a misspelled switch cannot silently skip.
    """
    value = os.environ.get(name, "").strip(" \t\n\x0c\r").lower()
    if value in _OFF:
        return False
    if value in _ON:
        return True
    raise ValueError(
        f"{name}={os.environ[name]!r} is neither on (1, true, yes, on) nor "
        "off (unset, empty, 0, false, no, off)"
    )


#: Whether pytest runs with ``--oracle`` (set by ``tests/conftest.py``).
ORACLE = False

#: The pip packages that are oracles, with the version the tests compare with.
ORACLE_PACKAGES = {
    "pyocto": PYOCTO_VERSION,
    "filterpicker": "1.1.0",
    "sourcespec": "1.8",
    "seisbench": "0.13.0",
    "disba": "0.7.0",
}

#: Undeclared requirements of the oracle packages: SourceSpec 1.8 imports
#: ``six`` without depending on it (its ``scipy.integrate.cumtrapz``, gone
#: from SciPy 1.14, is shimmed by ``tests/oracle_tests/test_source.py``).
ORACLE_REQUIREMENTS = {"sourcespec": ("six",)}

#: The HypoDD example data (``hypodd_examples``) is an oracle too.
HYPODD_EXAMPLES = "hypodd_examples"

#: So is ISOLA-BaBoo's Event20 example (``isola_example``).
ISOLA_EXAMPLE = "isola_example"

#: SeisDvv.jl, run through Julia (`seis.test.reference.dvv`), is the oracle of
#: the dv/v measurements: ``SEIS_SEISDVV_PROJECT`` names its pinned Julia
#: project and ``SEIS_JULIA`` the Julia executable (else ``julia`` on PATH).
SEISDVV = "seisdvv"

#: TauP Java's ``TauP_Time`` (``tests/taup/taup_helpers.py``) is an oracle of
#: ``seis.taup``: ``SEIS_TAUP_JAR`` names the TauP jar and ``SEIS_JAVA``
#: the Java executable (else ``java`` on PATH).
TAUP_JAVA = "taup-java"

#: pySATSI (``tests/satsi/satsi_helpers.py``) is the oracle of
#: ``seis.source.satsi``, in an environment of its own, as it needs numpy
#: below 2: ``SEIS_PYSATSI_PYTHON`` names its Python.
PYSATSI = "pysatsi"

#: SeismoStats (``tests/catalog/catalog_helpers.py``) is the oracle of
#: ``seis.catalog``, in an environment of its own: ``SEIS_SEISMOSTATS_PYTHON``
#: names its Python.
SEISMOSTATS = "seismostats"

#: The oracle name of bruces, the reference of declustering by windows and
#: nearest neighbours: ``SEIS_BRUCES_PYTHON`` names its Python.
BRUCES = "bruces"
#: The oracle name of hypo_fault_imaging, the reference of the planes of
#: events: ``SEIS_FAULT_IMAGING_PYTHON`` names the Python of its environment.
FAULT_IMAGING = "hypo_fault_imaging"
#: The oracle name of FaultNVC, the reference of the planes that events lie on:
#: ``SEIS_FAULTNVC_PYTHON`` names the Python of its environment.
FAULTNVC = "faultnvc"
#: The oracle name of etas, the reference of the ETAS model:
#: ``SEIS_ETAS_PYTHON`` names the Python of its environment.
ETAS = "etas"
#: EQcorrscan (``tests/detect/detect_helpers.py``) is the oracle of
#: ``seis.detect``: ``SEIS_EQCORRSCAN_PYTHON`` names the Python of its
#: environment.
EQCORRSCAN = "eqcorrscan"
#: The oracle name of swprocess, SeisLib and NoisePy, references of
#: `seis.surface`'s measurements in one environment (``tests/surface/
#: surface_helpers.py``): ``SEIS_DISPERSION_PYTHON`` names its Python.
DISPERSION = "swprocess, seislib and noisepy"


def requires_reference(*names: str):
    """Mark a test that compares with the named oracles: reference programs
    (:data:`seis.test.reference._programs.PROGRAMS`, built by
    ``scripts/build_reference.sh`` and found through ``SEIS_BIN_DIR``),
    :data:`ORACLE_PACKAGES`, :data:`HYPODD_EXAMPLES`, :data:`ISOLA_EXAMPLE`,
    :data:`SEISDVV`, :data:`TAUP_JAVA`, :data:`PYSATSI`, :data:`SEISMOSTATS`,
    :data:`BRUCES`, :data:`FAULT_IMAGING`, :data:`FAULTNVC`, :data:`ETAS`,
    :data:`EQCORRSCAN` or :data:`DISPERSION`.

    Such tests live in ``tests/oracle_tests``: ``tests/conftest.py`` skips
    them unless pytest runs with ``--oracle``, and then refuses to run when
    an oracle they name is missing (:func:`missing_oracles`).
    """
    known = (
        set(PROGRAMS)
        | set(ORACLE_PACKAGES)
        | {HYPODD_EXAMPLES, ISOLA_EXAMPLE, SEISDVV, TAUP_JAVA, PYSATSI}
        | {SEISMOSTATS, BRUCES, FAULT_IMAGING, FAULTNVC, ETAS, EQCORRSCAN, DISPERSION}
    )
    unknown = sorted(set(names) - known)
    assert names and not unknown, f"unknown oracles: {unknown}"
    return pytest.mark.oracle(*names)


def hypodd_examples() -> Path | None:
    """The HypoDD example data: ``SEIS_HYPODD_EXAMPLES``, else the
    examples of the HypoDD build next to a directory of ``SEIS_BIN_DIR``
    (``build/reference/seis/bin``)."""
    candidates = []
    if os.environ.get("SEIS_HYPODD_EXAMPLES"):
        candidates.append(Path(os.environ["SEIS_HYPODD_EXAMPLES"]))
    for directory in os.environ.get("SEIS_BIN_DIR", "").split(os.pathsep):
        if directory:
            root = Path(directory).resolve().parent.parent
            candidates.append(root / "cmake/_deps/hypodd_upstream-src/examples")
    return next((c for c in candidates if (c / "example1").is_dir()), None)


def isola_example() -> Path | None:
    """ISOLA-BaBoo 2024's Event20 example: ``SEIS_ISOLA_EXAMPLE``, else the
    download of the ISOLA build next to a directory of ``SEIS_BIN_DIR``."""
    candidates = []
    if os.environ.get("SEIS_ISOLA_EXAMPLE"):
        candidates.append(Path(os.environ["SEIS_ISOLA_EXAMPLE"]))
    for directory in os.environ.get("SEIS_BIN_DIR", "").split(os.pathsep):
        if directory:
            root = Path(directory).resolve().parent.parent
            candidates.append(root / "cmake/_deps/isola_event20-src")
    return next((c for c in candidates if (c / "invert/inpinv.dat").is_file()), None)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def missing_oracles(names) -> list[str]:
    """For each of the oracles ``names`` that is missing, what is missing
    and how to get it."""
    problems = []
    have = available_programs()
    programs = sorted({n for n in names if n in PROGRAMS} - set(have))
    if programs:
        problems.append(
            f"reference programs {programs} are not in SEIS_BIN_DIR="
            f"{os.environ.get('SEIS_BIN_DIR', '(unset)')}: build them with "
            "scripts/build_reference.sh and set SEIS_BIN_DIR to the directory "
            "it prints"
        )
    for name, version in ORACLE_PACKAGES.items():
        if name not in names:
            continue
        extra = ORACLE_REQUIREMENTS.get(name, ())
        absent = [p for p in extra if _package_version(p) is None]
        if _package_version(name) != version or absent:
            wanted = " ".join([f"{name}=={version}", *extra])
            lacking = f", without {' '.join(absent)}" if absent else ""
            problems.append(
                f"{wanted} is not installed (found "
                f"{_package_version(name) or 'none'}{lacking}): pip install {wanted}"
            )
    if HYPODD_EXAMPLES in names and hypodd_examples() is None:
        problems.append(
            "the HypoDD example data is missing: set SEIS_HYPODD_EXAMPLES to its "
            "examples directory (the one holding example1), or build HypoDD with "
            "scripts/build_reference.sh and set SEIS_BIN_DIR"
        )
    if ISOLA_EXAMPLE in names and isola_example() is None:
        problems.append(
            "ISOLA's Event20 example is missing: set SEIS_ISOLA_EXAMPLE to the "
            "extracted EXAMPLE_Event20.zip of doi:10.5281/zenodo.16745285 (the "
            "directory holding invert and green), or build ISOLA with "
            "scripts/build_reference.sh and set SEIS_BIN_DIR"
        )
    if SEISDVV in names:
        from seis.test.reference import dvv

        if not dvv.have_seisdvv():
            problems.append(
                f"SeisDvv.jl is missing: set {dvv.PROJECT_VARIABLE} to a Julia project "
                f"made by `julia {dvv.SETUP} <directory>`, and {dvv.JULIA_VARIABLE} "
                "to Julia (1.10) unless julia is on PATH"
            )
    if TAUP_JAVA in names:
        import taup_helpers as th

        if not th.have_taup_java():
            problems.append(
                f"TauP Java is missing: set {th.JAR_VARIABLE} to a TauP 2.x jar "
                f"(such as TauP-2.1.1.jar) and {th.JAVA_VARIABLE} to Java unless "
                "java is on PATH"
            )
    if PYSATSI in names:
        import satsi_helpers as sh

        if not sh.have_pysatsi():
            problems.append(
                f"pySATSI is missing: set {sh.PYSATSI_VARIABLE} to the Python of an "
                f"environment with pysatsi=={sh.PYSATSI_VERSION}"
            )
    if EQCORRSCAN in names:
        variable = "SEIS_EQCORRSCAN_PYTHON"
        if not Path(os.environ.get(variable, "")).is_file():
            problems.append(
                f"EQcorrscan is missing: set {variable} to the Python of an "
                "environment with eqcorrscan==0.5.2"
            )
    own = {SEISMOSTATS, BRUCES, FAULT_IMAGING, FAULTNVC, ETAS, DISPERSION}
    if not own.isdisjoint(names):
        import catalog_helpers
        import surface_helpers

        for name, variable, content in (
            (SEISMOSTATS, catalog_helpers.SEISMOSTATS_VARIABLE, "seismostats==1.0.1"),
            (BRUCES, catalog_helpers.BRUCES_VARIABLE, "bruces==0.5.0 and scikit-learn"),
            (
                FAULT_IMAGING,
                catalog_helpers.FAULT_IMAGING_VARIABLE,
                "the packages and the release that docs/developers/00-tests.qmd names",
            ),
            (
                FAULTNVC,
                catalog_helpers.FAULTNVC_VARIABLE,
                "the packages and the release that docs/developers/00-tests.qmd names",
            ),
            (
                ETAS,
                catalog_helpers.ETAS_VARIABLE,
                "the package and the data that docs/developers/00-tests.qmd names",
            ),
            (
                DISPERSION,
                surface_helpers.DISPERSION_VARIABLE,
                "swprocess==0.3.0, seislib==1.2.1 and noisepy-seis==0.9.93",
            ),
        ):
            if name in names and not catalog_helpers.have_python(variable):
                problems.append(
                    f"{name} is missing: set {variable} to the Python of an "
                    f"environment with {content}"
                )
    return problems


#: Marks tests that take minutes or gigabytes; they run with
#: ``SEIS_SLOW_TESTS=1``.
slow = pytest.mark.skipif(
    not env_flag("SEIS_SLOW_TESTS"), reason="slow test (set SEIS_SLOW_TESTS=1)"
)

# --------------------------------------------------------------------------
# fuzz cases
# --------------------------------------------------------------------------

#: The seed of the sampled fuzz cases of the statistics tests.
SAMPLE_SEED = 20261214


class Draws:
    """
    The choices of a fuzz case builder: from hypothesis (``draw``) for the
    robustness properties, or from a seeded numpy ``rng`` for the
    statistics tests, whose samples must not depend on hypothesis's example
    sequence (which mixes in constants from local modules, so it differs
    between an editable install and a wheel, and with the modules imported).

    A program that needs more kinds of draws subclasses this. The seeded
    samples have measured success fractions, so the generator calls each
    method makes (their kind and order) must not change.
    """

    def __init__(self, draw=None, rng=None):
        assert (draw is None) != (rng is None)
        self.draw, self.rng = draw, rng

    def integer(self, lo: int, hi: int) -> int:
        if self.draw is not None:
            return self.draw(st.integers(lo, hi))
        return int(self.rng.integers(lo, hi, endpoint=True))

    def boolean(self) -> bool:
        return self.choice([False, True])

    def choice(self, items):
        if self.draw is not None:
            return self.draw(st.sampled_from(items))
        return items[int(self.rng.integers(len(items)))]

    def real(self, lo: float, hi: float) -> float:
        if self.draw is not None:
            return self.draw(st.floats(lo, hi))
        return float(self.rng.uniform(lo, hi))


def restated(traces, **changes):
    """A copy of an ObsPy trace or stream with these changes of its headers."""
    out = traces.copy()
    for tr in [out] if hasattr(out, "stats") else out:
        tr.stats.update(changes)
    return out


def of_obspy(example):
    """An example of `seis.examples` with its catalog (frozen), stations and
    true times as ObsPy's objects, for the tests of what the programs make of
    those."""
    example.catalog = to_catalog(example.catalog)
    example.inventory = example.inventory.to_obspy()
    if "time" in example.truth:
        times = to_utcdatetimes(example.truth["time"])
        example.truth = example.truth.assign(time=times)
    return example


def load(name: str = "synthetic"):
    """`of_obspy()` of `seis.examples.load()`."""
    return of_obspy(examples.load(name))


def make_synthetic(*args, **kwargs):
    """`of_obspy()` of `seis.examples.make_synthetic()`."""
    return of_obspy(examples.make_synthetic(*args, **kwargs))


def source_example(*args, **kwargs):
    """`of_obspy()` of `seis.examples.make_source()`, with its records as a
    ``stream`` too."""
    data = of_obspy(examples.make_source(*args, **kwargs))
    data.stream = data.waveforms.to_obspy()
    return data


def dvv_traces(*args, **kwargs):
    """`seis.examples.make_dvv_pair()` as a trace and a stream."""
    reference, current = examples.make_dvv_pair(*args, **kwargs)
    return reference.to_obspy()[0], current.to_obspy()


def seeded_cases(build, n: int, seed: int = SAMPLE_SEED, draws=Draws) -> list:
    """``n`` cases of ``build(draws)`` from one seeded generator."""
    d = draws(rng=np.random.default_rng(seed))
    return [build(d) for _ in range(n)]


def run_fuzz(build, check, success, *, sampled: bool, max_examples=150, draws=Draws):
    """Run ``check`` on the cases ``build(draws)`` makes: it returns whether
    the case reached the successful path, or raises ValueError or
    TypeError. ``sampled`` cases come from a generator seeded with
    :data:`SAMPLE_SEED`, and the fraction of them that succeed must be
    within ``success`` (low, high): the measured fractions, noted at each
    call (``pytest -s`` prints them), with a margin. The high bound keeps
    the perturbations reaching the error paths. hypothesis cases fail only
    on a crash."""
    outcomes = []

    def one(case):
        try:
            outcomes.append(bool(check(case)))
        except (ValueError, TypeError):
            outcomes.append(False)

    if sampled:
        rng = np.random.default_rng(SAMPLE_SEED)
        for _ in range(max_examples):
            one(build(draws(rng=rng)))
    else:

        @settings(
            max_examples=max_examples,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        )
        @given(st.data())
        def run(data):
            one(build(draws(draw=data.draw)))

        run()
    assert outcomes
    print(f"{check.__qualname__}: {sum(outcomes)} of {len(outcomes)} succeeded")
    if sampled:
        assert len(outcomes) == max_examples
        low, high = success
        assert low <= np.mean(outcomes) <= high, (np.mean(outcomes), len(outcomes))


# --------------------------------------------------------------------------
# thread-count determinism
# --------------------------------------------------------------------------


def written(write, *args, **kwargs) -> str:
    """The text a program file writer (``write(*args, path, **kwargs)``)
    writes, through a binary file object."""
    out = io.BytesIO()
    assert write(*args, out, **kwargs) is None
    return out.getvalue().decode("utf-8")


def assert_same(a, b, where: str = "result") -> None:
    """``a`` and ``b`` are equal: dicts (same keys), lists and tuples (same
    length) compared item by item, everything else exactly with
    :func:`numpy.testing.assert_array_equal` (NaN equals NaN; same shape
    and dtype)."""
    if isinstance(a, dict):
        assert isinstance(b, dict), where
        assert a.keys() == b.keys(), where
        for key in a:
            assert_same(a[key], b[key], f"{where}[{key!r}]")
    elif isinstance(a, list | tuple):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(x, y, f"{where}[{i}]")
    elif isinstance(a, str | bytes):
        assert a == b, where
    else:
        np.testing.assert_array_equal(a, b, err_msg=where, strict=True)


def run_with_threads(script: str, threads=("1", "4"), path=()) -> list:
    """Run ``script`` in a fresh interpreter once per thread count
    (``RAYON_NUM_THREADS``; ``None`` leaves it unset), with the directories
    ``path`` first on ``sys.path``. The script writes a pickle to stdout.
    Asserts the results are the same (:func:`assert_same`) and returns them,
    one per thread count."""
    code = f"import sys\nsys.path[:0] = {[str(p) for p in path]!r}\n{script}"
    results = []
    for n in threads:
        env = dict(os.environ)
        env.pop("RAYON_NUM_THREADS", None)
        if n is not None:
            env["RAYON_NUM_THREADS"] = str(n)
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, check=False
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-4000:]
        results.append(pickle.loads(proc.stdout))
    for n, other in zip(threads[1:], results[1:], strict=True):
        assert_same(results[0], other, f"threads={threads[0]} vs {n}")
    return results


def fresh_value_error(code: str) -> str:
    """The message of the ``ValueError`` that ``code`` raises, run in a
    fresh interpreter (:func:`run_with_threads`), for calls that would abort
    the process, not fail, if they regressed (such as a huge allocation)."""
    body = textwrap.indent(code, "    ")
    script = (
        f"import pickle, sys\ntry:\n{body}\nexcept ValueError as e:\n"
        "    sys.stdout.buffer.write(pickle.dumps(str(e)))\n"
    )
    [message] = run_with_threads(script, threads=(None,))
    return message


# --------------------------------------------------------------------------
# docstrings
# --------------------------------------------------------------------------

GREAT_DOCS = Path(__file__).resolve().parents[1] / "docs" / "great-docs.yml"


def _reference() -> str:
    """The API reference of the configuration."""
    if not GREAT_DOCS.is_file():
        pytest.skip(
            f"{GREAT_DOCS} is not here (the tests run outside the repository)",
            allow_module_level=True,
        )
    text = GREAT_DOCS.read_text()
    return text[text.index("\nreference:") :]


def reference_names() -> list[str]:
    """The entries of the API reference (``reference: ... contents:``)."""
    return re.findall(r"^\s+- (?:name: )?([A-Za-z_][\w.]*)\s*$", _reference(), re.M)


def resolve(name: str):
    """The object ``seis.<name>``: the longest importable module, then attributes."""
    parts = f"seis.{name}".split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        for part in parts[i:]:
            obj = getattr(obj, part)
        return obj
    raise AssertionError(f"cannot import seis.{name}")


def is_compiled(obj) -> bool:
    """A class of the extension module: documented from the Python source by
    static analysis, its constructor written out in the attribute docstring."""
    return getattr(obj, "__module__", "").startswith("seis._seis")


def documented_objects() -> list[tuple[str, object]]:
    """The listed objects, and the public functions defined in each listed
    class (and in its bases in seis with ``include_inherited``); a method
    with no docstring that overrides a base class method keeps the base
    class documentation and is left out of the reference."""
    out = []
    whole = re.findall(r"- name: (\S+)\s+include_inherited: true", _reference())
    for name in reference_names():
        obj = resolve(name)
        if is_compiled(obj):
            continue
        out.append((name, obj))
        if not inspect.isclass(obj):
            continue
        bases = [b for b in obj.__mro__[1:] if b.__module__.startswith("seis.")]
        members = {}
        for cls in (*reversed(bases if name in whole else []), obj):
            members |= vars(cls)
        for key, value in members.items():
            if key.startswith("_"):
                continue
            func = getattr(value, "__func__", value)
            if isinstance(value, property):
                func = value.fget
            if not inspect.isfunction(func):
                continue
            inherited = any(key in vars(base) for base in obj.__mro__[1:])
            if func.__doc__ is None and inherited:
                continue
            out.append((f"{name}.{key}", value))
    return out


def doc_sections(doc: str) -> dict[str, list[str]]:
    """The numpydoc sections of a docstring: title to lines."""
    lines = inspect.cleandoc(doc).splitlines()
    out: dict[str, list[str]] = {"": []}
    title = ""
    for k, line in enumerate(lines):
        if k + 1 < len(lines) and set(lines[k + 1]) == {"-"} and line.strip():
            title = line.strip()
            out[title] = []
        elif set(line) != {"-"}:
            out[title].append(line)
    return out


def parameter_entries(sections: dict[str, list[str]]) -> list[str]:
    """The names of the Parameters entries of `doc_sections()`, repeats
    kept (an entry may name several, ``a, b : type``)."""
    return [
        n.strip()
        for line in sections.get("Parameters", [])
        if line and not line[0].isspace()
        for n in line.split(" : ")[0].split(",")
    ]


# --------------------------------------------------------------------------
# catalogs
# --------------------------------------------------------------------------


def spy_arrays(spied: str, call, *args, also=None, **kwargs):
    """
    ``call(*args, **kwargs)`` and the dict of arrays its call of ``spied``
    (``"package.module.<verb>_arrays"``, the module attribute ``call``
    looks up) returned, None without a call: the raw result of a catalog
    or table function, which returns none itself. ``also`` adds keywords
    to that call (e.g. to keep a pdf that only the arrays hold).
    """
    import importlib

    module_name, name = spied.rsplit(".", 1)
    module = importlib.import_module(module_name)
    real = getattr(module, name)
    results = []

    def spy(*a, **k):
        results.append(real(*a, **k, **(also or {})))
        return results[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, name, spy)
        out = call(*args, **kwargs)
    assert len(results) <= 1, f"{spied} ran {len(results)} times"
    return out, (results[0] if results else None)


def as_kind(obj, kind: str):
    """``obj`` (anything :func:`seis.core.to_tables` reads) as ``kind``:
    ``"obspy"``, ``"pydantic"`` or ``"tables"``."""
    from seis.core import tables as T

    convert = {
        "obspy": T.to_catalog,
        "pydantic": T.to_pydantic,
        "tables": T.to_tables,
    }
    return convert[kind](obj)


def assert_frozen(obj) -> int:
    """Every event object within ``obj`` (an ObsPy catalog, event or
    object) is frozen, every list a ``FrozenList`` and every ``extra`` a
    frozen ``AttribDict``; returns the number of objects checked."""
    from collections.abc import Mapping

    from obspy.core.util import AttribDict

    from seis.core import _frozen

    seen = 0

    def walk(x):
        nonlocal seen
        if isinstance(x, list):
            assert type(x) is _frozen.FrozenList, type(x)
            for item in x:
                walk(item)
        elif isinstance(x, ev.Catalog | AttribDict | Mapping):
            assert _frozen.is_frozen(x), type(x)
            seen += 1
            for value in (x if isinstance(x, Mapping) else x.__dict__).values():
                walk(value)

    walk(obj)
    return seen


class Unreadable(Catalog):
    """A catalog that fails when its events are read, in any way: to show
    that parameters are checked before the catalog is read."""

    @property
    def events(self):
        raise AssertionError("the catalog was read")

    @events.setter
    def events(self, value):
        pass

    def __iter__(self):
        raise AssertionError("the catalog was read")


#: The P-pick weights of two events at the stations ST0 to ST5, for the
#: weight rule of differential times (:func:`weighted_picks_catalog`).
PICK_WEIGHTS = ([1.0, 0.5, 1.0, 0.8, 0.3, 0.0], [1.0, 0.5, 0.5, 0.2, 0.6, 1.0])


def weighted_picks_catalog(weights=PICK_WEIGHTS) -> Catalog:
    """One event per row of ``weights``, with a P pick at each station
    ``ST<k>`` whose arrival has the weight ``weights[e][k]``."""
    t0 = UTCDateTime(2020, 1, 1)
    out = []
    for e, ws in enumerate(weights, start=1):
        origin = ev.Origin(
            time=t0 + 10 * e, latitude=35.0, longitude=-117.0, depth=5000.0
        )
        picks = []
        for k, w in enumerate(ws):
            pick = ev.Pick(
                time=origin.time + 1 + 0.1 * k + 0.01 * e,
                waveform_id=ev.WaveformStreamID("XX", f"ST{k}"),
                phase_hint="P",
            )
            picks.append(pick)
            origin.arrivals.append(
                ev.Arrival(pick_id=pick.resource_id, phase="P", time_weight=w)
            )
        out.append(ev.Event(picks=picks, origins=[origin]))
    return Catalog(events=out)


def check_carried_arrivals(before, after, inventory) -> int:
    """
    Check that each relocated event of ``after`` (a new preferred origin
    whose method is not that of ``before``'s) carries the arrivals of its
    origin in ``before``: the same picks, phases and time weights, with the
    distance and azimuth from the new epicentre (geodesic, to the station)
    and no takeoff angle or residual. Returns the number of relocated
    events.
    """
    from obspy.geodetics import gps2dist_azimuth, kilometer2degrees

    coords = {(n.code, s.code): (s.latitude, s.longitude) for n in inventory for s in n}
    relocated = 0
    for old_event, event in zip(before, after, strict=True):
        old, new = old_event.preferred_origin(), event.preferred_origin()
        if new.method_id == old.method_id:
            continue
        relocated += 1
        picks = {p.resource_id.id: p for p in event.picks}
        assert [(a.pick_id.id, a.phase, a.time_weight) for a in new.arrivals] == [
            (a.pick_id.id, a.phase, a.time_weight) for a in old.arrivals
        ]
        for a in new.arrivals:
            wid = picks[a.pick_id.id].waveform_id
            lat, lon = coords[(wid.network_code, wid.station_code)]
            dist, az, _ = gps2dist_azimuth(new.latitude, new.longitude, lat, lon)
            assert a.distance == pytest.approx(kilometer2degrees(dist / 1000.0))
            assert a.azimuth == pytest.approx(az)
            assert a.takeoff_angle is None and a.time_residual is None
    return relocated


def in_parts_of(size: int, monkeypatch) -> list[int]:
    """Makes `Lanes.parts()` give parts of this size, and returns a list that
    gets the first lane of each."""
    parts, count = _lanes.Lanes.parts, []

    def counted(self):
        for first, part in parts(self):
            count.append(first)
            yield first, part

    monkeypatch.setattr(_lanes, "PART", size)
    monkeypatch.setattr(_lanes, "LARGE_PART", size)
    monkeypatch.setattr(_lanes.Lanes, "parts", counted)
    return count


# --------------------------------------------------------------------------
# geometry, apart from seis's
# --------------------------------------------------------------------------


def _vectors(*mechanism) -> tuple[np.ndarray, np.ndarray]:
    """The fault normal and the slip (north, east, down) of a strike, dip and
    rake (Aki and Richards, 2002)."""
    (ss, sd, sr), (cs, cd, cr) = (f(np.radians(mechanism)) for f in (np.sin, np.cos))
    slip = [cr * cs + cd * sr * ss, cr * ss - cd * sr * cs, -sr * sd]
    return np.array([-sd * ss, sd * cs, -cd]), np.array(slip)


def rotation(a, b) -> float:
    """Smallest rotation (degrees) between two double couples (s, d, r)."""
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), (a, b)
    (n1, s1), (n2, s2) = _vectors(*a), _vectors(*b)
    f1 = np.column_stack([n1, s1, np.cross(n1, s1)])
    best = 180.0
    for n, s in ((n2, s2), (s2, n2), (-n2, -s2), (-s2, -n2)):
        f2 = np.column_stack([n, s, np.cross(n, s)])
        c = (np.trace(f2 @ f1.T) - 1.0) / 2.0
        assert math.isfinite(c), (a, b)
        best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return best


# --------------------------------------------------------------------------
# velocity models
# --------------------------------------------------------------------------


def assert_same_layers(got: pd.DataFrame, want: pd.DataFrame) -> None:
    """Two 1D velocity models are equal to the last bit, and their names."""
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    assert got.attrs == want.attrs


def by_station(grids: Spool) -> dict[tuple[str, str], Spool]:
    """The travel-time grid, and its angles if any, of each station and phase."""
    keys = dict.fromkeys((g.attrs["station"], g.attrs["phase"]) for g in grids)
    return {(s, p): grids.select(station=s, phase=p) for s, p in keys}


def assert_same_grids(got, want) -> None:
    """Grids of the same nodes and attrs, and of the same values to the bit."""
    for grid, other in zip(got, want, strict=True):
        assert grid.attrs == other.attrs and geometry(grid) == geometry(other)
        assert grid.dtype == other.dtype and grid.data.tobytes() == other.data.tobytes()


def assert_mapped(array: np.ndarray, mapped: bool = True) -> None:
    """The memory of a read-only array is that of a file, or is not. Only
    Linux tells: elsewhere this passes."""
    assert not array.flags.writeable
    if sys.platform != "linux":
        return
    address = array.__array_interface__["data"][0]
    for line in Path("/proc/self/maps").read_text().splitlines():
        first, last = (int(n, 16) for n in line.split()[0].split("-"))
        if first <= address < last:
            assert line.rstrip().endswith(".buf") == mapped, line


def node_grid(table: pd.DataFrame, phase: str, column: str = "time") -> pd.DataFrame:
    """A column of a phase of a travel-time table, distances by depths."""
    rows = table[table["phase"] == phase]
    return rows.pivot(index="distance", columns="depth", values=column)


def layers_dataset(model: pd.DataFrame) -> xr.Dataset:
    """A 1D velocity model as seis once held it, a Dataset: no program takes
    it, but files of it are read."""
    return model.set_index("depth").to_xarray().assign_attrs(model.attrs)
