"""
The API contract every catalog-taking program keeps (AGENTS.md, "Program
API conventions"), checked once over a registry with a row per program:
the result is of the input's kind, ``inplace``, parameters checked before the catalog
is read, unknown keywords, read-only ``DEFAULTS``, and docstrings that
document exactly the parameters of their signatures.

A new program adds a row to :data:`PROGRAMS` (and its package to
:data:`DOC_PACKAGES`). Program-specific cases stay in the program's own
tests.
"""

from __future__ import annotations

import importlib
import inspect
import pickle
import warnings
from collections.abc import Callable, Mapping
from functools import cache
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
from shared import Unreadable, as_kind

from aseis.core import tables as T
from aseis.core.params import Defaults
from aseis.core.select import preferred_origins
from aseis.testing import make_synthetic_dataset


class Program(NamedTuple):
    """One row of the registry."""

    #: The program package, e.g. ``"aseis.hash"``.
    package: str
    #: The public function that takes the catalog (or the pick table).
    verb: str
    #: The data of a small run: a :class:`types.SimpleNamespace` whose
    #: ``input`` is the catalog (or pick table). Cached.
    data: Callable[[], Any]
    #: ``call(verb, input, data, **kw)``: run ``verb`` on ``input`` with
    #: the rest of ``data`` and the keywords of a small run.
    call: Callable[..., Any]
    #: A bad keyword and a fragment of its ValueError's message.
    bad: tuple[dict, str]
    #: The numbers of a result to compare: ``(values, times)``, floats
    #: compared exactly and times (ns) to a microsecond, the resolution of
    #: obsplus pydantic catalogs.
    summary: Callable[[Any], tuple[np.ndarray, np.ndarray]]
    #: Contract items that do not apply, with the reason.
    skip: Mapping[str, str] = MappingProxyType({})

    def function(self):
        return getattr(importlib.import_module(self.package), self.verb)

    def run(self, data_input, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.call(self.function(), data_input, self.data(), **kw)


def origins(result) -> tuple[np.ndarray, np.ndarray]:
    """Latitude, longitude and depth, and the time (ns), of each event's
    preferred origin."""
    o = preferred_origins(T.to_tables(result))
    values = o[["latitude", "longitude", "depth"]].to_numpy(np.float64)
    return values, o["time"].to_numpy().view(np.int64)


def mechanisms(result) -> tuple[np.ndarray, np.ndarray]:
    """The first nodal plane, misfit and station distribution ratio of
    every focal mechanism."""
    fm = T.to_tables(result).focal_mechanisms
    columns = ["strike_1", "dip_1", "rake_1", "misfit", "station_distribution_ratio"]
    return fm[columns].to_numpy(np.float64), np.zeros(0, np.int64)


@cache
def _synthetic(**kw):
    return make_synthetic_dataset(**kw)


def _catalog_data(**kw):
    ds = _synthetic(**kw)
    return SimpleNamespace(
        input=ds.catalog, inventory=ds.inventory, model=ds.model, dataset=ds
    )


@cache
def _growclust_data():
    from aseis.growclust import catalog_differential_times

    data = _catalog_data(n_events=12, event_radius=2.0, depth_range=(8.0, 10.0), seed=5)
    data.dts = catalog_differential_times(data.input)
    return data


@cache
def _hypodd_data():
    from aseis.hypodd import catalog_differential_times

    data = _catalog_data(n_events=12, seed=3)
    data.dts = catalog_differential_times(
        data.input, data.inventory, data.model, **_PH2DT
    )
    return data


@cache
def _source_data():
    import aseis.source as asrc
    from aseis.testing import make_source_dataset

    ds = make_source_dataset(n_events=2, n_stations=6)
    return SimpleNamespace(
        input=ds.catalog, inventory=ds.inventory, wa=asrc.wood_anderson(ds.stream)
    )


def magnitudes(result) -> tuple[np.ndarray, np.ndarray]:
    """Every magnitude value."""
    mags = T.to_tables(result).magnitudes
    return mags["mag"].to_numpy(np.float64), np.zeros(0, np.int64)


@cache
def _pyocto_data():
    ds = _synthetic(n_events=6, n_stations=16, pick_noise=0.02)
    picks = T.to_tables(ds.catalog).picks.drop(columns="event_id")
    return SimpleNamespace(input=picks, inventory=ds.inventory, model=ds.model)


#: ph2dt and hypoDD parameters for the small catalog.
_PH2DT = dict(min_links=2, min_observations=4, max_distance=200000.0)
_HYPODD = dict(min_obs_ct=4, max_distance=200000.0)
#: The synthetic catalog is about 2 km off, beyond GrowClust's default
#: limits on cluster shifts.
_GROWCLUST = dict(hshiftmax=10.0, vshiftmax=10.0)
#: Coarse travel-time and search grids, for speed.
_NONLINLOC = dict(grid_spacing=1000.0, search_spacing=2000.0)

#: The pick table of ``associate`` is not a catalog.
_PICK_TABLE = "associate takes a pick table, not a catalog"

#: One row per catalog-taking program. (pick takes streams.)
PROGRAMS = {
    "hash": Program(
        package="aseis.hash",
        verb="focal_mechanisms",
        data=lambda: _catalog_data(n_events=3, n_stations=16, seed=5),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, n_trials=4, **kw),
        bad=(dict(grid_spacing=0.5), "grid_spacing"),
        summary=mechanisms,
    ),
    "hypoinverse": Program(
        package="aseis.hypoinverse",
        verb="locate",
        data=lambda: _catalog_data(n_events=3, seed=5, pick_noise=0.03),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, **kw),
        bad=(dict(trial_depth=-1000.0), "trial"),
        summary=origins,
    ),
    "hypodd": Program(
        package="aseis.hypodd",
        verb="relocate",
        data=_hypodd_data,
        call=lambda f, x, d, **kw: f(
            x, d.inventory, d.model, differential_times=d.dts, **_HYPODD, **kw
        ),
        bad=(dict(solver="qr"), "solver"),
        summary=origins,
    ),
    "nonlinloc": Program(
        package="aseis.nonlinloc",
        verb="locate",
        data=lambda: _catalog_data(n_events=3, seed=5, pick_noise=0.03),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, **_NONLINLOC, **kw),
        bad=(dict(method="L1"), "method"),
        summary=origins,
    ),
    "growclust": Program(
        package="aseis.growclust",
        verb="relocate",
        data=_growclust_data,
        call=lambda f, x, d, **kw: f(
            x, d.inventory, d.model, differential_times=d.dts, **_GROWCLUST, **kw
        ),
        bad=(dict(norm=7), "norm"),
        summary=origins,
    ),
    "pyocto": Program(
        package="aseis.pyocto",
        verb="associate",
        data=_pyocto_data,
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, zlim=(0, 30000.0), **kw),
        bad=(dict(tolerance=-1.0), "tolerance"),
        summary=origins,
        skip={
            "inplace": f"{_PICK_TABLE}; it has no inplace",
            "input kinds": _PICK_TABLE,
            "unreadable": _PICK_TABLE,
        },
    ),
    "source": Program(
        package="aseis.source",
        verb="local_magnitudes",
        data=_source_data,
        call=lambda f, x, d, **kw: f(x, d.inventory, d.wa, **kw),
        bad=(dict(n_iqr=-1.0), "n_iqr"),
        summary=magnitudes,
    ),
}

#: The program packages whose docstrings are checked: the registry's and
#: those without a catalog.
DOC_PACKAGES = sorted({p.package for p in PROGRAMS.values()} | {"aseis.pick"})


def skip_unless_applies(p: Program, item: str) -> None:
    """Skip the calling test when its contract ``item`` does not apply to
    ``p``."""
    if item in p.skip:
        pytest.skip(p.skip[item])


def fresh(data_input, kind: str | None = None):
    """A copy of ``data_input`` that shares nothing with it, as ``kind``
    (None: as it is)."""
    copied = pickle.loads(pickle.dumps(data_input))
    return copied if kind is None else as_kind(copied, kind)


def assert_same_summary(a, b) -> None:
    (values_a, times_a), (values_b, times_b) = a, b
    np.testing.assert_array_equal(values_a, values_b)
    assert times_a.shape == times_b.shape
    assert (np.abs(times_a - times_b) < 1000).all(), times_a - times_b


@pytest.fixture(params=sorted(PROGRAMS))
def prog(request) -> Program:
    return PROGRAMS[request.param]


def test_unreadable_fails_when_read():
    """The sentinel of the checks below fails on any read of its events."""
    with pytest.raises(AssertionError, match="was read"):
        T.to_tables(Unreadable())
    with pytest.raises(AssertionError, match="was read"):
        list(Unreadable())
    with pytest.raises(AssertionError, match="was read"):
        Unreadable().events  # noqa: B018


def test_result_kind_is_fixed(prog):
    """An ObsPy catalog gives an ObsPy catalog, and a pick table (not a
    catalog) event tables: the kind never depends on a keyword."""
    result = prog.run(prog.data().input)
    want = "tables" if "input kinds" in prog.skip else "obspy"
    assert T.object_kind(result) == want
    assert len(prog.summary(result)[0]) > 0
    if want == "tables":
        assert isinstance(result, T.EventTables)


@pytest.mark.parametrize("name", ["output", "return_arrays", "with_angles"])
def test_no_keyword_chooses_the_return_type(name):
    """No public program or core function takes a keyword that chooses its
    return type: other kinds come from ``aseis.core.to_obspy``,
    ``to_pydantic`` and ``to_tables``, raw arrays from ``<verb>_arrays``,
    take-off angles from their own functions
    (``aseis.core.grid.travel_time_and_angles``,
    ``aseis.nonlinloc.travel_time_angle_grids``)."""
    takers = []
    for package in [
        *DOC_PACKAGES,
        "aseis.core",
        "aseis.core.grid",
        "aseis.core.tables",
    ]:
        module = importlib.import_module(package)
        for attr in module.__all__:
            obj = getattr(module, attr)
            if inspect.isfunction(obj) and name in inspect.signature(obj).parameters:
                takers.append(f"{package}.{attr}")
    assert not takers, takers


@pytest.mark.parametrize("kind", ["pydantic", "tables"])
def test_result_is_of_the_input_kind(prog, kind):
    skip_unless_applies(prog, "input kinds")
    data = prog.data()
    result = prog.run(fresh(data.input, kind))
    assert T.object_kind(result) == kind
    # The same events and results, within the precision of the input kind
    # (times of pydantic catalogs are whole microseconds).
    (values, times), (want, want_times) = (
        prog.summary(result),
        prog.summary(prog.run(data.input)),
    )
    np.testing.assert_allclose(values, want, rtol=1e-6)
    assert (np.abs(times - want_times) < 10_000).all()


def test_input_is_unchanged(prog):
    """Without ``inplace`` the input is left as it was."""
    given = fresh(prog.data().input)
    before = pickle.dumps(given)
    result = prog.run(given)
    assert result is not given
    assert pickle.dumps(given) == before


@pytest.mark.parametrize("kind", ["obspy", "tables"])
def test_inplace_returns_the_input(prog, kind):
    """``inplace=True`` changes and returns the input itself, with the
    result ``inplace=False`` gives."""
    skip_unless_applies(prog, "inplace")
    data = prog.data()
    want = prog.summary(prog.run(fresh(data.input, kind)))
    given = fresh(data.input, kind)
    same = prog.run(given, inplace=True)
    assert same is given
    assert_same_summary(prog.summary(given), want)


@pytest.mark.parametrize("inplace", [False, True])
def test_bad_parameter_raises_before_the_catalog_is_read(prog, inplace):
    skip_unless_applies(prog, "unreadable")
    with pytest.raises(AssertionError, match="was read"):
        prog.run(Unreadable())  # the sentinel is reached without the error
    kw, match = prog.bad
    with pytest.raises(ValueError, match=match):
        prog.run(Unreadable(), inplace=inplace, **kw)


def test_bad_parameter_raises_value_error(prog):
    kw, match = prog.bad
    with pytest.raises(ValueError, match=match):
        prog.run(prog.data().input, **kw)


def test_unknown_keyword_raises_type_error(prog):
    data_input = Unreadable() if "unreadable" not in prog.skip else prog.data().input
    with pytest.raises(TypeError):
        prog.run(data_input, not_a_keyword_of_any_program=1)


def test_defaults_are_read_only(prog):
    """``DEFAULTS`` refuses every change (lists within are tuples), and the
    keywords it names default to None in the signature."""
    defaults = importlib.import_module(prog.package).DEFAULTS
    assert isinstance(defaults, Defaults)
    before = dict(defaults)
    key = next(iter(defaults))
    for change in (
        lambda d: d.__setitem__(key, 1),
        lambda d: d.__delitem__(key),
        lambda d: d.update({key: 1}),
        lambda d: d.pop(key),
        lambda d: d.popitem(),
        lambda d: d.setdefault("not_a_parameter", 1),
        lambda d: d.clear(),
        lambda d: d.__ior__({key: 1}),
    ):
        with pytest.raises(TypeError):
            change(defaults)
    assert dict(defaults) == before
    copied = defaults.copy()
    copied[key] = 1
    assert type(copied) is dict and dict(defaults) == before

    def frozen(value) -> bool:
        if isinstance(value, dict):
            return isinstance(value, Defaults) and all(map(frozen, value.values()))
        if isinstance(value, tuple):
            return all(map(frozen, value))
        if isinstance(value, np.ndarray):
            return not value.flags.writeable
        return not isinstance(value, list | set)

    assert all(map(frozen, defaults.values()))
    signature = inspect.signature(prog.function()).parameters
    named = [n for n in defaults if n in signature]
    assert named
    assert all(signature[n].default is None for n in named), named


def _sections(doc: str) -> dict[str, list[str]]:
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


def _public_callables() -> list[str]:
    """``package.name`` of every public function (not class) of the
    packages of :data:`DOC_PACKAGES` with a Parameters section."""
    names = []
    for package in DOC_PACKAGES:
        module = importlib.import_module(package)
        for name in sorted(module.__all__):
            obj = getattr(module, name)
            if not callable(obj) or isinstance(obj, type):
                continue
            if "Parameters" in _sections(obj.__doc__ or ""):
                names.append(f"{package}.{name}")
    return names


def documented_parameters_match(obj) -> bool:
    """Whether the Parameters entries of ``obj``'s docstring (an entry may
    name several, ``a, b : type``) are exactly its signature's parameters:
    ``*args`` and ``**kwargs`` may be documented (as ``**kwargs``) or not."""
    entries = {
        n.strip()
        for line in _sections(obj.__doc__)["Parameters"]
        if line and not line[0].isspace()
        for n in line.split(" : ")[0].split(",")
    }
    params, variadic = set(), set()
    for p in inspect.signature(obj).parameters.values():
        if p.kind == p.VAR_POSITIONAL:
            variadic.add(f"*{p.name}")
        elif p.kind == p.VAR_KEYWORD:
            variadic.add(f"**{p.name}")
        elif not p.name.startswith("_"):
            params.add(p.name)
    return entries - variadic == params


def test_documented_parameter_rule():
    """The rule catches a missing, an extra and a misnamed entry."""

    def documented(a, b, *, c=None, **kw):
        """
        Summary.

        Parameters
        ----------
        a, b : float
            The first two.
        c : int, optional
            The third.
        **kw
            The rest.
        """

    def undocumented(a, b, *, c=None):
        """
        Summary.

        Parameters
        ----------
        a : float
            One.
        d : int
            Not a parameter.
        """

    assert documented_parameters_match(documented)
    assert not documented_parameters_match(undocumented)
    documented.__doc__ = documented.__doc__.replace("        **kw\n", "")
    assert documented_parameters_match(documented)  # **kw may go undocumented
    documented.__doc__ = documented.__doc__.replace("a, b", "a")
    assert not documented_parameters_match(documented)


@pytest.mark.parametrize("name", _public_callables())
def test_docstrings_document_every_parameter(name):
    """The API reference reads the docstrings statically (numpydoc): one
    Parameters entry per parameter and no others."""
    package, attr = name.rsplit(".", 1)
    obj = getattr(importlib.import_module(package), attr)
    assert documented_parameters_match(obj), name
