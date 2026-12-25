"""
The API contract every catalog-taking program keeps (AGENTS.md, "Program
API conventions"), checked once over a registry with a row per program:
the result is of the input's kind, the input never changed (no ``inplace``),
the results of a second run beside those of the first, parameters checked
before the catalog is read, unknown keywords, read-only ``SETTINGS``, and
docstrings that document exactly the parameters of their signatures.

A new program that takes a catalog adds a row to :data:`PROGRAMS`; the
docstrings of every program in ``docs/programs.toml`` are checked.
Program-specific cases stay in the program's own tests.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import pickle
import warnings
from collections.abc import Callable, Mapping
from functools import cache
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from obspy.core.event import Event
from shared import (
    Unreadable,
    as_kind,
    doc_sections,
    layers_dataset,
    make_synthetic,
    parameter_entries,
    programs,
)

from seis.core import tables as T
from seis.core._keys import is_obspy
from seis.core._obspy import pin_references
from seis.core._params import Defaults
from seis.core.select import preferred_origins
from seis.core.stations import channel_table
from seis.warnings import MissingStationWarning, SeisWarning


class Program(NamedTuple):
    """One row of the registry."""

    #: The program package, e.g. ``"seis.source.hash"``.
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
    #: The numbers of a result to compare exactly: ``(values, times)``, floats
    #: and times (ns).
    summary: Callable[[Any], tuple[np.ndarray, np.ndarray]]
    #: Contract items that do not apply, with the reason.
    skip: Mapping[str, str] = MappingProxyType({})

    def function(self):
        return getattr(importlib.import_module(self.package), self.verb)

    def result(self, data_input, data, **kw):
        return self.call(self.function(), data_input, data, **kw).catalog

    def run(self, data_input, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.result(data_input, self.data(), **kw)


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
    return make_synthetic(**kw)


def _catalog_data(**kw):
    ds = _synthetic(**kw)
    return SimpleNamespace(
        input=ds.catalog, inventory=ds.inventory, model=ds.model, dataset=ds
    )


@cache
def _growclust_data():
    from seis.locate import catalog_differential_times

    data = _catalog_data(
        n_events=12, event_radius=2000.0, depth_min=8000.0, depth_max=10000.0, seed=5
    )
    data.dts = catalog_differential_times(data.input).assign(cc=1.0)
    return data


@cache
def _hypodd_data():
    from seis.locate.hypodd import ph2dt_differential_times

    data = _catalog_data(n_events=12, seed=3)
    data.dts = ph2dt_differential_times(data.input, data.inventory, **_PH2DT)
    return data


@cache
def _source_data():
    from shared import source_example

    from seis import source

    ds = source_example(n_events=2, n_stations=6)
    spectra = source.spectra(ds.catalog, ds.waveforms)
    return SimpleNamespace(
        input=ds.catalog,
        inventory=ds.inventory,
        wa=source.wood_anderson(ds.waveforms),
        fits=source.fit_spectra(ds.catalog, ds.inventory, ds.model, spectra),
    )


def magnitudes(result) -> tuple[np.ndarray, np.ndarray]:
    """Every magnitude value."""
    mags = T.to_tables(result).magnitudes
    return mags["magnitude"].to_numpy(np.float64), np.zeros(0, np.int64)


@cache
def _association_data():
    ds = _synthetic(n_events=6, n_stations=16, pick_noise=0.02)
    picks = T.to_tables(ds.catalog).picks.drop(columns="event_id")
    return SimpleNamespace(input=picks, inventory=ds.inventory, model=ds.model)


@cache
def _isola_data():
    from isola_helpers import QUICK, dataset

    d = dataset()
    return SimpleNamespace(
        input=d.input, inventory=d.inventory, store=d.store, stream=d.stream, kw=QUICK
    )


#: ph2dt and hypoDD parameters for the small catalog.
_PH2DT = dict(min_obs=4, settings=dict(maxdist=200000.0))
_HYPODD = dict(min_obs=4, max_station_distance=200000.0)
#: The synthetic catalog is about 2 km off, beyond GrowClust's default
#: limits on cluster shifts.
_GROWCLUST = dict(settings=dict(hshiftmax=10000.0, vshiftmax=10000.0))
#: Coarse travel-time and search grids, for speed.
_NONLINLOC = dict(grid_spacing=1000.0)

#: What a 1D velocity model may have besides ``vp`` and ``vs``.
_MORE = dict(density=2700.0, qp=200.0, qs=100.0)

#: The pick table of ``associate`` is not a catalog.
_PICK_TABLE = "associate takes a pick table, not a catalog"

#: One row per catalog-taking program. (pick takes streams.)
PROGRAMS = {
    "hash": Program(
        package="seis.source.hash",
        verb="focal_mechanisms",
        data=lambda: _catalog_data(n_events=3, n_stations=16, seed=5),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, n_trials=4, **kw),
        bad=(dict(settings=dict(dang=0.5)), "dang"),
        summary=mechanisms,
        skip={"no stations": "an error, as no polarity has a ray"},
    ),
    "hypoinverse": Program(
        package="seis.locate.hypoinverse",
        verb="locate",
        data=lambda: _catalog_data(n_events=3, seed=5, pick_noise=0.03),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, **kw),
        bad=(dict(trial_depth=-1000.0), "trial"),
        summary=origins,
    ),
    "hypodd": Program(
        package="seis.locate.hypodd",
        verb="relocate",
        data=_hypodd_data,
        call=lambda f, x, d, **kw: f(
            x, d.inventory, d.model, differential_times=d.dts, **(_HYPODD | kw)
        ),
        bad=(dict(solver="qr"), "solver"),
        summary=origins,
    ),
    "nonlinloc": Program(
        package="seis.locate.nonlinloc",
        verb="locate",
        data=lambda: _catalog_data(n_events=3, seed=5, pick_noise=0.03),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, **_NONLINLOC, **kw),
        bad=(dict(settings=dict(method="L1")), "method"),
        summary=origins,
    ),
    "growclust": Program(
        package="seis.locate.growclust",
        verb="relocate",
        data=_growclust_data,
        call=lambda f, x, d, **kw: f(
            x, d.inventory, d.model, differential_times=d.dts, **(_GROWCLUST | kw)
        ),
        bad=(dict(settings=dict(irelonorm=7)), "irelonorm"),
        summary=origins,
    ),
    "octo": Program(
        package="seis.associate.octo",
        verb="associate",
        data=_association_data,
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, **kw),
        bad=(dict(max_residual=-1.0), "max_residual"),
        summary=origins,
        skip={
            "input kinds": _PICK_TABLE,
            "unreadable": _PICK_TABLE,
        },
    ),
    "isola": Program(
        package="seis.source.isola",
        verb="moment_tensors",
        data=_isola_data,
        call=lambda f, x, d, **kw: f(
            x,
            d.inventory,
            None,
            d.stream,
            store=d.store,
            **(d.kw | kw),
        ),
        bad=(dict(frequency_min=-1.0), "frequency_min"),
        summary=mechanisms,
    ),
    "real": Program(
        package="seis.associate.real",
        verb="associate",
        data=_association_data,
        call=lambda f, x, d, **kw: f(
            x, d.inventory, d.model, **{"search_radius": 40e3} | kw
        ),
        bad=(dict(max_rms=-1.0), "max_rms"),
        summary=origins,
        skip={
            "input kinds": _PICK_TABLE,
            "unreadable": _PICK_TABLE,
        },
    ),
    "source": Program(
        package="seis.source",
        verb="local_magnitudes",
        data=_source_data,
        call=lambda f, x, d, **kw: f(x, d.inventory, d.wa, **kw),
        bad=(dict(n_iqr=-1.0), "n_iqr"),
        summary=magnitudes,
    ),
    "velocity": Program(
        package="seis.locate",
        verb="invert_velocity_model",
        data=lambda: _catalog_data(n_events=3, seed=5, pick_noise=0.03),
        call=lambda f, x, d, **kw: f(x, d.inventory, d.model, n_trials=2, **kw),
        bad=(dict(delay_uncertainty=-1.0), "delay_uncertainty"),
        summary=origins,
        skip={
            "no stations": "an error, as there is no model without picks",
            "settings": "all its parameters are options",
        },
    ),
}

#: The packages whose docstrings are checked: every program's.
DOC_PACKAGES = sorted({program["package"] for program in programs().values()})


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
    for one, other in zip(a, b, strict=True):  # (values, times)
        np.testing.assert_array_equal(one, other)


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


@pytest.mark.parametrize(
    "name, key, beyond",
    [
        ("hash", "max_station_distance", 5e6),
        ("hypodd", "max_station_distance", 5e6),
        ("hypodd", "maxds", 5e6),
        ("hypodd", "maxgap", 360.0),
        ("nonlinloc", "max_dist_sta_grid", 5e6),
        ("growclust", "delmax", 5e6),
        ("growclust", "max_rms", 1e3),
        ("growclust", "rmedmax", 1e3),
        ("growclust", "distmax", 5e6),
        ("growclust", "distmax2", 5e6),
        ("octo", "association_cutoff_distance", 5e6),
        ("octo", "location_cutoff_distance", 5e6),
        ("real", "max_station_distance", 180 * 111190.0),
        ("real", "gap", 360.0),
    ],
)
def test_inf_is_no_limit(name, key, beyond):
    """``inf`` gives what a limit beyond everything gives (for REAL, whose time
    windows grow with the limit, 180 degrees)."""
    prog = PROGRAMS[name]
    option = key in inspect.signature(prog.function()).parameters

    def run(value):
        kw = {key: value} if option else {"settings": {key: value}}
        return prog.summary(prog.run(prog.data().input, **kw))

    result = run(np.inf)
    assert len(result[0]) > 0
    assert_same_summary(result, run(beyond))


def test_inf_is_no_limit_for_pairs():
    """The same for the functions that pair events."""
    from seis.locate import catalog_differential_times
    from seis.locate.hypodd import ph2dt_differential_times

    d = _hypodd_data()
    pairs = (d.input, d.inventory)
    for run in (
        lambda far: catalog_differential_times(d.input, max_separation=far),
        lambda far: ph2dt_differential_times(
            *pairs, min_obs=4, max_separation=far, settings={"maxdist": far}
        ),
    ):
        far, inf = run(5e6), run(np.inf)
        assert len(inf) > 0
        pd.testing.assert_frame_equal(inf, far)


@pytest.mark.parametrize("name", ["output", "return_arrays", "with_angles", "inplace"])
def test_no_keyword_chooses_the_return_type(name):
    """No public program or core function takes a keyword that chooses its
    return type, and none changes the input (``inplace``): other kinds come
    from ``seis.core.to_catalog`` and ``to_tables``, raw arrays from
    ``<verb>_arrays``,
    take-off angles from their own function
    (``seis.core.grid.travel_time_and_angles``). The ``output`` of
    ``seis.viz.response`` is the motion of the amplitudes, as in
    ``Response.spectrum``: it returns the axes for each."""
    takers = []
    for package in [
        *DOC_PACKAGES,
        "seis.core",
        "seis.core.grid",
        "seis.core.tables",
    ]:
        module = importlib.import_module(package)
        for attr in module.__all__:
            obj = getattr(module, attr)
            if inspect.isfunction(obj) and name in inspect.signature(obj).parameters:
                takers.append(f"{package}.{attr}")
    assert takers == (["seis.viz.response"] if name == "output" else [])


def test_result_is_of_the_input_kind(prog):
    skip_unless_applies(prog, "input kinds")
    given = prog.data().input
    results = {kind: prog.run(fresh(given, kind)) for kind in ("obspy", "tables")}
    for kind, result in results.items():
        assert T.object_kind(result) == kind
    assert_same_summary(*map(prog.summary, results.values()))
    made_up = ["resource_id", "origin_id", "creation_time"]
    for name in ("origins", "arrivals"):
        rows = (
            getattr(T.to_tables(result), name)
            .drop(columns=made_up, errors="ignore")
            .sort_values("event_id", kind="stable")  # (events' rows together)
            .reset_index(drop=True)
            for result in results.values()
        )
        pd.testing.assert_frame_equal(*rows)


@pytest.mark.parametrize("name", ["hash", "hypoinverse", "nonlinloc"])
def test_an_event_gives_an_event(name):
    """With the result that it has in a catalog."""
    prog = PROGRAMS[name]
    catalog = prog.data().input
    one = prog.run(catalog[0])
    assert isinstance(one, Event)
    assert_same_summary(prog.summary(one), prog.summary(prog.run(catalog[:1])))


def _assert_equal_input(given, before) -> None:
    """``given`` equals its deepcopy ``before``: a catalog, event tables or
    a DataFrame."""
    if isinstance(given, pd.DataFrame):
        pd.testing.assert_frame_equal(given, before)
    elif isinstance(given, T.EventTables):
        for name, df in given.as_dict().items():
            pd.testing.assert_frame_equal(df, before.as_dict()[name], obj=name)
    else:
        assert given == before


@pytest.mark.parametrize("kind", [None, "tables"])
def test_input_is_unchanged(prog, kind):
    """The input equals a deep copy taken before the call: no function
    changes its input."""
    if kind is not None:
        skip_unless_applies(prog, "input kinds")
    given = fresh(prog.data().input, kind)
    before = copy.deepcopy(given)
    if is_obspy(given, "Catalog"):  # (its references remember their objects)
        for event in given:
            pin_references(event)
    pickled = pickle.dumps(given)
    result = prog.run(given)
    assert result is not given
    _assert_equal_input(given, before)
    assert pickle.dumps(given) == pickled


#: It takes no stations, which the other checks are about.
SPECTRAL_MAGNITUDES = Program(
    package="seis.source",
    verb="spectral_magnitudes",
    data=_source_data,
    call=lambda f, x, d, **kw: f(x, d.fits, **kw),
    bad=(dict(n_iqr=-1.0), "n_iqr"),
    summary=magnitudes,
)

#: The tables that a program adds a preferred result to, if not to the origins.
ADDS_TO = {
    "hash": ("focal_mechanisms",),
    "isola": ("focal_mechanisms", "magnitudes"),
    "source": ("magnitudes",),
    "spectra": ("magnitudes",),
}


def _ids(tables: T.EventTables) -> dict[str, pd.Series]:
    """The ids of the rows of each table that has any."""
    return {
        name: table["event_id" if name == "events" else "resource_id"]
        for name, table in tables.as_dict().items()
        if len(table)
    }


@pytest.mark.parametrize("kind", ["obspy", "tables"])
@pytest.mark.parametrize("name", [*PROGRAMS, "spectra"])
def test_a_second_run_adds_to_the_first(name, kind):
    """A program run on its own result: no id is there twice, nothing of the
    first run is lost, and the newest result of an event is its one preferred."""
    prog = PROGRAMS.get(name, SPECTRAL_MAGNITUDES)
    skip_unless_applies(prog, "input kinds")
    result = prog.run(fresh(prog.data().input, kind))
    first, second = T.to_tables(result), T.to_tables(prog.run(result))
    before, after = _ids(first), _ids(second)
    for table, ids in after.items():
        assert ids.notna().all() and ids.is_unique, table
    for table, ids in before.items():
        assert ids.isin(after[table]).all(), table
    given = _ids(T.to_tables(prog.data().input))
    for table in ADDS_TO.get(name, ("origins",)):
        old = given.get(table, pd.Series(dtype=str))
        made, again = (
            rows[~rows["resource_id"].isin(known)]
            for rows, known in (
                (getattr(first, table), old),
                (getattr(second, table), before[table]),
            )
        )
        # As much as the first run, for the same events.
        assert len(made)
        assert sorted(again["event_id"]) == sorted(made["event_id"])
        rows = getattr(second, table)
        best = rows[rows["preferred"] & rows["event_id"].isin(made["event_id"])]
        assert sorted(best["event_id"]) == sorted(made["event_id"].unique())
        assert best["resource_id"].isin(again["resource_id"]).all()


def test_a_model_may_have_density_and_quality_factors(prog):
    """A program of ``vp`` and ``vs`` leaves the model's other columns alone."""
    data = prog.data()
    if not hasattr(data, "model"):
        pytest.skip("its registry row has no velocity model")
    model = data.model.replace(**_MORE)
    more = prog._replace(data=lambda: SimpleNamespace(**vars(data) | {"model": model}))
    want = prog.summary(prog.run(data.input))
    assert_same_summary(prog.summary(more.run(data.input)), want)


def test_a_model_of_another_kind(prog):
    """The error for anything but layers, such as a Dataset, says how to make them."""
    data = prog.data()
    if not hasattr(data, "model"):
        pytest.skip("its registry row has no velocity model")
    dataset = layers_dataset(data.model.to_frame())
    data = SimpleNamespace(**vars(data) | {"model": dataset})
    with pytest.raises(TypeError, match=r"seis\.LayeredModel\(\)"):
        prog._replace(data=lambda: data).run(data.input)


def test_inplace_is_gone(prog):
    """No input is changed: ``inplace`` is an unknown keyword."""
    with pytest.raises(TypeError, match="inplace"):
        prog.run(fresh(prog.data().input), inplace=True)


def test_bad_parameter_raises_before_the_catalog_is_read(prog):
    skip_unless_applies(prog, "unreadable")
    with pytest.raises(AssertionError, match="was read"):
        prog.run(Unreadable())  # the sentinel is reached without the error
    kw, match = prog.bad
    with pytest.raises(ValueError, match=match):
        prog.run(Unreadable(), **kw)


def _run_and_warnings(prog: Program, stations):
    """``prog`` on its data with ``stations`` for the data's inventory, and
    seis's warnings as ``{class: message}``."""
    data = prog.data()
    given = SimpleNamespace(**(vars(data) | {"inventory": stations}))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = prog.result(fresh(data.input), given)
    seen = [w for w in record if issubclass(w.category, SeisWarning)]
    messages = {w.category: str(w.message) for w in seen}
    assert len(messages) == len(seen)
    return result, messages


def _run_with_stations(prog: Program, stations):
    """`_run_and_warnings()` without the warnings."""
    return _run_and_warnings(prog, stations)[0]


def _missing_station(messages) -> str:
    """The one missing-station warning of ``messages``."""
    kinds = [c for c in messages if issubclass(c, MissingStationWarning)]
    assert len(kinds) == 1
    return messages[kinds[0]]


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("column", ["latitude", "longitude"])
def test_a_station_without_coordinates_is_left_out(prog, column, value):
    """
    A station without a finite latitude and longitude has no coordinates:
    the result and the warnings are those of a run without the station. So
    are those of a run in which no station has any.
    """
    table = channel_table(prog.data().inventory)
    code = table["station"][0]
    for broken, without in (
        (table["station"] == code, table[table["station"] != code]),
        (table["station"].notna(), table[:0]),
    ):
        stations = table.assign(**{column: table[column].mask(broken, value)})
        if without.empty and "no stations" in prog.skip:
            with pytest.raises(ValueError, match=r"no event|no others"):
                _run_with_stations(prog, stations)
            continue
        result, messages = _run_and_warnings(prog, stations)
        want, expected = _run_and_warnings(prog, without)
        assert_same_summary(prog.summary(result), prog.summary(want))
        assert messages == expected
        assert code in _missing_station(messages)


@pytest.mark.parametrize(
    "name, column, value",
    [
        ("hypoinverse", "latitude", 95.0),
        ("hypoinverse", "longitude", 400.0),
        ("growclust", "latitude", 95.0),
        ("real", "latitude", 95.0),
    ],
)
def test_a_coordinate_out_of_range_is_an_error(name, column, value):
    """A finite coordinate out of range is not a missing one."""
    table = channel_table(PROGRAMS[name].data().inventory)
    first = table["station"] == table["station"][0]
    with pytest.raises(ValueError, match=r"\blat|\blongitude|coordinates"):
        _run_with_stations(
            PROGRAMS[name], table.assign(**{column: table[column].mask(first, value)})
        )


def test_receivers_are_at_the_sensor(prog):
    """
    Every program places a receiver at the station elevation less the
    channel's burial depth (finding 5): sensors 512 m down at every other
    station, 512 m up, give the results of sensors at the surface.
    """
    table = channel_table(prog.data().inventory)
    depth = 512.0 * (pd.factorize(table["station"])[0] % 2)
    buried = table.assign(elevation=table["elevation"] + depth, depth=depth)
    assert (buried["elevation"] - buried["depth"] == table["elevation"]).all()
    assert_same_summary(
        prog.summary(_run_with_stations(prog, buried)),
        prog.summary(_run_with_stations(prog, table)),
    )


#: Programs whose one position per station ignores the pick times (`seis.locate`
#: is `invert_velocity_model()`).
_STATION_LEVEL = ("growclust", "hypodd", "octo", "real", "locate")


def test_receivers_are_in_the_epoch_of_the_pick(prog):
    """
    Stations that moved: each one's earlier epoch, listed first and at
    another station's position (so that the network's extent, which sizes
    NonLinLoc's grids, is the same), is not used for picks of the later
    one (finding 11).
    """
    if prog.package.rsplit(".", 1)[-1] in _STATION_LEVEL:
        pytest.skip("one position per station: the first listed, with a warning")
    table = channel_table(prog.data().inventory)
    sites = table.drop_duplicates("station").set_index("station")
    elsewhere = dict(zip(sites.index, np.roll(sites.index, 1), strict=True))
    before = sites.loc[table["station"].map(elsewhere)]
    moved = pd.concat(
        [
            table.assign(
                latitude=before["latitude"].to_numpy(),
                longitude=before["longitude"].to_numpy(),
                time_max=_MOVED,
            ),
            table.assign(time_min=_MOVED),
        ],
        ignore_index=True,
    )
    assert_same_summary(
        prog.summary(_run_with_stations(prog, moved)),
        prog.summary(_run_with_stations(prog, table)),
    )


#: When the stations of `test_receivers_are_in_the_epoch_of_the_pick` moved
#: (the synthetic catalogs are of 2024).
_MOVED = pd.Timestamp("2000-01-01")


def test_bad_parameter_raises_value_error(prog):
    kw, match = prog.bad
    with pytest.raises(ValueError, match=match):
        prog.run(prog.data().input, **kw)


def test_unknown_keyword_raises_type_error(prog):
    data_input = Unreadable() if "unreadable" not in prog.skip else prog.data().input
    with pytest.raises(TypeError):
        prog.run(data_input, not_a_keyword_of_any_program=1)


def test_defaults_are_read_only(prog):
    """``SETTINGS`` refuses every change (lists within are tuples)."""
    skip_unless_applies(prog, "settings")
    defaults = importlib.import_module(prog.package).SETTINGS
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
            if "Parameters" in doc_sections(obj.__doc__ or ""):
                names.append(f"{package}.{name}")
    return names


def documented_parameters_match(obj) -> bool:
    """Whether the Parameters entries of ``obj``'s docstring (an entry may
    name several, ``a, b : type``) are exactly its signature's parameters:
    ``*args`` and ``**kwargs`` may be documented (as ``**kwargs``) or not."""
    entries = set(parameter_entries(doc_sections(obj.__doc__)))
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
