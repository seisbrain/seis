"""
Catalogs on the shared event tables (:mod:`seis.core.tables`): the
deliberate changes of the migration onto the shared core (PORTING.md,
"Migration onto the shared core"), each against the result on a clean
catalog.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from growclust_helpers import with_arrays
from obspy import UTCDateTime
from obspy.core.event import Origin, ResourceIdentifier
from shared import make_synthetic

from seis import Inventory, locate
from seis.core import to_obspy
from seis.core.tables import to_tables
from seis.locate import catalog_differential_times
from seis.locate.growclust import relocate, relocate_tables
from seis.warnings import (
    DuplicateWarning,
    EventSkippedWarning,
    MissingCorrelationWarning,
    MissingRayWarning,
    TimeOutOfRangeWarning,
)

SHIFTS = {"hshiftmax": 10000.0, "vshiftmax": 10000.0}
#: The warning of differential times of events left out, not of large ones.
UNKNOWN_EVENTS = (
    "ignore:.*not in the catalog:seis.warnings.DifferentialTimeSkippedWarning"
)


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic(
        n_events=12, event_radius=2000.0, depth_range=(8000.0, 10000.0), seed=5
    )


@pytest.fixture(scope="module")
def dts(dataset):
    d = catalog_differential_times(dataset.catalog)
    rng = np.random.default_rng(4)
    d["dt"] += rng.normal(0, 0.004, len(d))
    d["cc"] = rng.uniform(0.5, 1.0, len(d)).round(4)
    return d


@pytest.fixture(scope="module")
def clean(dataset, dts):
    return run(dataset.catalog, dataset, dts)


def run(cat, dataset, dts, **kw):
    """The new preferred origins (None for an event that keeps its own) as
    (time ns, latitude, longitude, depth) and the binding results."""
    out, res = with_arrays(
        relocate,
        cat,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
        **kw,
    )
    rows = []
    for e in out:
        o = e.preferred_origin()
        new = o is not None and o.method_id is not None
        rows.append((o.time.ns, o.latitude, o.longitude, o.depth) if new else None)
    return rows, res


def test_reference_origin_is_the_events_own(dataset, dts, clean):
    """An event whose preferred id names another event's origin starts
    from its own last origin (ObsPy's ``preferred_origin`` follows the id
    to the other event's origin, which the port used before)."""
    cat = to_obspy(dataset.catalog)
    cat[1].preferred_origin_id = cat[2].origins[0].resource_id
    ev = locate.events_table(cat)
    own = cat[1].origins[-1]
    assert (ev["latitude"][1], ev["depth"][1]) == (own.latitude, own.depth)
    rows, _ = run(cat, dataset, dts)
    assert rows == clean[0]
    # An extra older origin with another location is not used either.
    cat = to_obspy(dataset.catalog)
    extra = Origin(time=cat[0].origins[0].time, latitude=1.0, longitude=1.0)
    cat[0].origins.insert(0, extra)
    assert run(cat, dataset, dts)[0] == clean[0]


def test_events_without_ids_and_repeated_events(dataset):
    """Events without a resource id get one from their content and repeated
    events ``x#2``, as the differential times name them (before: a
    ``ValueError`` "event_id values must be unique")."""
    cat = to_obspy(dataset.catalog)
    cat[0].resource_id = None
    cat[1].resource_id = None
    cat.append(cat[2].copy())
    dts = catalog_differential_times(cat)
    ids = locate.events_table(cat)["event_id"]
    assert ids.is_unique and ids[12] == f"{cat[2].resource_id}#2"
    assert {*dts["event_id_1"], *dts["event_id_2"]} <= set(ids)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = relocate(
            cat, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    assert all(len(e.origins) == 2 for e in out)
    # Id-less output events carry the tables' ids, a repeated event keeps its
    # own; the input is not changed.
    assert [str(e.resource_id) for e in out[:12]] == list(ids[:12])
    assert out[12].resource_id == cat[2].resource_id
    assert cat[0].resource_id is None


def test_unreadable_reference_origin_leaves_the_event(dataset, dts):
    """A reference origin time outside datetime64[ns] leaves its event out
    with the shared ``EventSkippedWarning`` and unchanged (before: pandas'
    ``OutOfBoundsDatetime``); an unused origin or pick out of range is
    dropped with ``TimeOutOfRangeWarning`` and changes nothing. Without
    arrivals to carry, picks are not read (``to_tables(...,
    read_picks=False)``): one out of range is not even seen, and the
    output keeps it."""
    cat = to_obspy(dataset.catalog)
    cat[1].origins[-1].time = UTCDateTime(1500, 1, 1)
    with pytest.warns(EventSkippedWarning, match="1 event"):
        out = relocate(
            cat, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    assert len(out[1].origins) == 1 and out[1].origins[0].time.year == 1500
    assert all(len(e.origins) == 2 for k, e in enumerate(out) if k != 1)
    cat = to_obspy(dataset.catalog)
    cat[0].picks[0].time = UTCDateTime(1500, 1, 1)
    cat[1].origins.insert(0, Origin(time=UTCDateTime(1500, 1, 1)))
    with pytest.warns(TimeOutOfRangeWarning, match="^1 pick.*: origins "):
        rows, _ = run(cat, dataset, dts)
    assert rows == run(dataset.catalog, dataset, dts)[0]
    with pytest.warns(TimeOutOfRangeWarning):
        out = relocate(
            cat, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    assert out[0].picks[0].time.year == 1500


@pytest.mark.filterwarnings(UNKNOWN_EVENTS)
@pytest.mark.parametrize("dropped", [0, 5])
def test_results_reach_their_events(dataset, dts, dropped):
    """Each result row reaches its event of the catalog, also when the
    tables leave an event out (at the start or in the middle), which stays
    unchanged."""
    cat = to_obspy(dataset.catalog)
    cat[dropped].origins[-1].time = UTCDateTime(1500, 1, 1)
    with pytest.warns(EventSkippedWarning, match="1 event"):
        out, res = with_arrays(
            relocate,
            cat,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )
    kept = [k for k in range(len(cat)) if k != dropped]
    assert len(res["events"]["latitude"]) == len(kept)
    for row, k in enumerate(kept):
        o = out[k].preferred_origin()
        assert (o.latitude, o.depth) == (
            res["events"]["latitude"][row],
            res["events"]["depth"][row],
        )
    assert len(out[dropped].origins) == 1


@pytest.mark.filterwarnings(UNKNOWN_EVENTS)
@pytest.mark.parametrize("dropped", [0, 5])
def test_results_reach_the_events_of_a_mapping_of_tables(dataset, dts, dropped):
    """For a mapping of tables, each result row reaches its event, also
    when the tables leave an event out (here one whose time
    datetime64[ns] cannot hold, in a datetime64[us] column), and events
    that only another table names are relocated too."""
    columns = ["event_id", "time", "latitude", "longitude", "depth"]
    ev = to_tables(dataset.catalog).origins[columns]
    ev["time"] = ev["time"].astype("datetime64[us]")
    ev.loc[dropped, "time"] = pd.Timestamp("2300-01-01")
    ev.index = ev.index + 100  # (not the positions)
    with pytest.warns(EventSkippedWarning, match="1 event"):
        out, res = with_arrays(
            relocate,
            {"events": ev},
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )
    kept = [k for k in range(len(ev)) if k != dropped]
    new = out.origins[out.origins["method_id"].str.endswith("growclust")]
    lat = dict(zip(new["event_id"], new["latitude"], strict=True))
    assert len(lat) == len(kept)
    for row, k in enumerate(kept):
        assert lat[ev["event_id"].iloc[k]] == res["events"]["latitude"][row]
    tables = to_tables(dataset.catalog)
    mapping = {"events": tables.events.drop(index=3), "origins": tables.origins}
    for given in (mapping, {"origins": tables.origins}):
        out = relocate(
            given, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
        assert out.origins["method_id"].str.endswith("growclust").sum() == 12


def test_a_mapping_of_tables_keeps_its_picks(dataset, dts):
    """A mapping of tables gives what its EventTables give: its picks,
    arrivals and amplitudes stay in the result, which adds the arrivals of
    the new origins."""
    tables = to_tables(dataset.catalog)
    pick = tables.picks.iloc[:1]
    origin = tables.origins[tables.origins["event_id"] == pick["event_id"].iloc[0]]
    common = {
        "event_id": pick["event_id"].to_numpy(),
        "pick_id": pick["resource_id"].to_numpy(),
    }
    arrivals = pd.DataFrame(
        {
            **common,
            "origin_id": origin["resource_id"].to_numpy()[:1],
            "resource_id": ["smi:x/arrival"],
            "phase": pick["phase_hint"].to_numpy(),
        }
    )
    amplitudes = pd.DataFrame(
        {**common, "resource_id": ["smi:x/amplitude"], "generic_amplitude": [1e-6]}
    )
    given = dict(tables.as_dict(), arrivals=arrivals, amplitudes=amplitudes)
    tables = to_tables(given)
    args = (dataset.inventory, dataset.model)
    want = relocate(tables, *args, differential_times=dts, **SHIFTS)
    got = relocate(tables.as_dict(), *args, differential_times=dts, **SHIFTS)
    for name in ("picks", "arrivals", "amplitudes"):
        assert len(getattr(tables, name)), name
        for out in (got, want):
            df = getattr(out, name)
            old = df[df["resource_id"].isin(getattr(tables, name)["resource_id"])]
            pd.testing.assert_frame_equal(
                old.reset_index(drop=True), getattr(tables, name)
            )
    ids = ["resource_id", "origin_id", "creation_time", "comments"]  # (new ids)
    for name in ("origins", "arrivals"):
        a, b = getattr(got, name), getattr(want, name)
        pd.testing.assert_frame_equal(
            a.drop(columns=ids, errors="ignore"), b.drop(columns=ids, errors="ignore")
        )
    # The relocated origin of the event with the arrival carries a copy.
    carried = got.arrivals[got.arrivals["pick_id"] == pick["resource_id"].iloc[0]]
    assert len(carried) == 2 and carried["phase"].nunique() == 1


def test_repeated_ids_warn_and_change_nothing(dataset, dts, clean):
    """A repeated origin id warns (``DuplicateWarning``); a repeated pick
    id is not seen, since picks are not read without arrivals to carry,
    and both change nothing."""
    cat = to_obspy(dataset.catalog)
    cat[2].origins.insert(0, cat[2].origins[0].copy())
    with pytest.warns(DuplicateWarning, match="repeat a resource id"):
        rows, _ = run(cat, dataset, dts)
    assert rows == clean[0]
    cat = to_obspy(dataset.catalog)
    cat[2].picks.append(cat[2].picks[0].copy())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows, _ = run(cat, dataset, dts)
    assert rows == clean[0]


def test_correlations(dataset, dts, clean):
    """rxcor is ``cc`` as given in [-1, 1], for either ``kind``, and 1.0
    where NaN (no correlation measured, as in a dt.cc file; a failed
    correlation is not in the table); ``weight`` is never read. A
    cross-correlation time (kind "cc") without a ``cc`` warns with a count,
    since it passes every ``min_cc`` cut. ``cc`` outside [-1, 1] and a
    table without ``cc`` (the former format, where ``weight`` was the
    correlation) are errors (before: kind "cc" rows with ``cc`` NaN were
    taken for failed correlations and left out, unlike the reference
    wrapper's dt.cc rows)."""
    assert (dts["kind"] == "ct").all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run(dataset.catalog, dataset, dts.assign(weight=0.01))[0] == clean[0]
        ones = run(dataset.catalog, dataset, dts.assign(cc=1.0))
        assert run(dataset.catalog, dataset, dts.assign(cc=np.nan))[0] == ones[0]
        as_cc = run(dataset.catalog, dataset, dts.assign(kind="cc"))
    # A given cc is read for catalog times too.
    assert ones[0] != clean[0]
    assert as_cc[0] == clean[0]
    nan = np.arange(len(dts)) % 4 == 0
    some = dts.assign(cc=np.where(nan, np.nan, dts["cc"]))
    n = int(nan.sum())
    filled = run(dataset.catalog, dataset, some.fillna({"cc": 1.0}))
    assert filled[0] != clean[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run(dataset.catalog, dataset, some)[0] == filled[0]
        kinds = some.assign(kind=np.where(nan, "ct", "cc"))
        assert run(dataset.catalog, dataset, kinds)[0] == filled[0]
        # Without a kind (no column, a missing value or ""), it is inferred
        # from cc: NaN is a catalog time.
        for kind in (None, pd.NA, ""):
            table = some.drop(columns="kind")
            if kind is not None:
                table["kind"] = np.where(nan, kind, "cc")
            assert run(dataset.catalog, dataset, table)[0] == filled[0]
    # Cross-correlation times without a cc read as 1.0 too, counted.
    missing = f"^{n} cross-correlation differential time.* rxcor 1\\.0"
    with pytest.warns(MissingCorrelationWarning, match=missing) as record:
        got = run(dataset.catalog, dataset, some.assign(kind="cc"))
    assert len(record) == 1
    assert got[0] == filled[0]
    for bad in (np.inf, -np.inf, 1.0001, -1.5):
        wrong = dts.copy()
        wrong.loc[wrong.index[5], "cc"] = bad
        with pytest.raises(ValueError, match=r"cc: must lie in \[-1, 1\].* 1 diff"):
            run(dataset.catalog, dataset, wrong)
    with pytest.raises(ValueError, match=r"no cc column.*weight is not read"):
        run(dataset.catalog, dataset, dts.drop(columns="cc"))
    # An empty table needs no cc.
    empty = dts.drop(columns="cc").iloc[:0]
    assert run(dataset.catalog, dataset, empty)[0] == [None] * len(dataset.catalog)


def test_origin_time_correction_is_applied(dataset, dts, clean):
    """GrowClust relocates dt less ``origin_time_correction`` (DT - OTC, as
    hypoDD reads dt.cc), NaN being none: the same result as the corrected
    times without the column (before: the column was ignored, so a table
    read from a dt.cc file relocated differently in the two programs)."""
    otc = np.where(np.arange(len(dts)) % 3 == 0, np.nan, 0.05)
    given = dts.assign(origin_time_correction=otc)
    corrected = dts.assign(dt=dts["dt"] - np.nan_to_num(otc))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = run(dataset.catalog, dataset, given)
        want = run(dataset.catalog, dataset, corrected)
    assert got[0] == want[0] and got[0] != clean[0]


def test_weight_column_is_required(dataset, dts, clean):
    """GrowClust does not read ``weight``, but the differential-time schema
    shared by every reader, writer and program requires it (a table made
    for one program runs in the other): a table without it is refused, in
    the catalog and the table API (before: GrowClust alone accepted it)."""
    bare = dts.drop(columns="weight")
    with pytest.raises(ValueError, match=r"missing columns \['weight'\]"):
        run(dataset.catalog, dataset, bare)
    events = locate.events_table(dataset.catalog)
    with pytest.raises(ValueError, match=r"missing columns \['weight'\]"):
        relocate_tables(
            events, dataset.inventory, dataset.model, differential_times=bare
        )


@pytest.mark.parametrize("min_cc_keep", [None, 0.7])
def test_min_cc_keep_cuts_correlations_as_given(dataset, dts, min_cc_keep):
    """``min_cc_keep`` (rmincut) cuts a differential time whose ``cc`` is
    below it, negative ones included (default 0): the result is the one
    without those rows, and not the one with their correlation taken as
    its magnitude. ``min_pair_cc`` -1 keeps every pair, since its average
    counts the cut rows too."""
    cc = np.where(np.arange(len(dts)) % 3 == 0, -dts["cc"], dts["cc"])
    low = dts.assign(cc=cc)
    cut = 0.0 if min_cc_keep is None else min_cc_keep
    kw = {"min_cc_keep": min_cc_keep, "min_pair_cc": -1.0}
    got, res = run(dataset.catalog, dataset, low, **kw)
    want, ref = run(dataset.catalog, dataset, low[low["cc"] >= cut], **kw)
    assert got == want
    for key in ("cluster", "n_pairs", "n_dt_p", "n_dt_s", "rms", "time_offset"):
        np.testing.assert_array_equal(res["events"][key], ref["events"][key])
    absolute, _ = run(dataset.catalog, dataset, low.assign(cc=np.abs(cc)), **kw)
    assert absolute != got


def test_events_table_keeps_nanoseconds(dataset):
    """Times are exact to the ns also when an event has none (before: a
    float column, rounded to about 0.1 us)."""
    cat = to_obspy(dataset.catalog)
    cat[3].origins = []
    cat[3].preferred_origin_id = None
    ev = locate.events_table(cat)
    assert pd.isna(ev["time"][3]) and ev["time"].dtype == "datetime64[ns]"
    for k in (0, 1, 2, 4):
        assert ev["time"][k].value == cat[k].preferred_origin().time.ns


def test_new_origins(dataset, dts):
    """The origins come from :func:`seis.core.tables.new_rows`: ids and
    method of the shared scheme, NaN uncertainties left unset."""
    out = relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    o = out[0].preferred_origin()
    assert str(o.resource_id).startswith("smi:local/seis/growclust/origin/")
    assert o.method_id == ResourceIdentifier("smi:local/seis/method/growclust")
    assert o.depth_type == "from location"
    assert o.origin_uncertainty is None and o.time_errors.uncertainty is None
    assert o.comments[0].text.startswith("GrowClust cluster 1 with 12 events")
    boot = relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        n_bootstrap=4,
        **SHIFTS,
    )
    o = boot[0].preferred_origin()
    assert o.origin_uncertainty.preferred_description == "horizontal uncertainty"
    assert o.origin_uncertainty.horizontal_uncertainty > 0
    assert o.depth_errors.uncertainty > 0 and o.time_errors.uncertainty > 0


def test_events_table_ids_are_read_as_the_differential_times(dataset, dts):
    """Pydantic resource ids in the events table give their id, as in the
    differential times (before: their repr, so that no differential time
    matched an event and nothing was relocated)."""
    from seis.core.tables import to_pydantic

    pydantic = to_pydantic(dataset.catalog)
    ev = locate.events_table(dataset.catalog)
    plain = relocate_tables(
        ev, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
    )
    rids = ev.assign(event_id=[e.resource_id for e in pydantic.events])
    assert not isinstance(rids["event_id"][0], str)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Differential times keyed by the id strings or by the same objects.
        to_rid = dict(zip(ev["event_id"], rids["event_id"], strict=True))
        objects = dts.assign(
            event_id_1=dts["event_id_1"].map(to_rid),
            event_id_2=dts["event_id_2"].map(to_rid),
        )
        for d in (dts, objects):
            got = relocate_tables(
                rids, dataset.inventory, dataset.model, differential_times=d, **SHIFTS
            )
            pd.testing.assert_frame_equal(got, plain)
        # Text as results give it (pandas str) and as pyarrow large_string
        # (the binding text convention) reads back the same.
        assert plain["event_id"].dtype == "str"
        large = pd.ArrowDtype(pa.large_string())
        arrow = dts.assign(
            event_id_1=dts["event_id_1"].astype(large),
            event_id_2=dts["event_id_2"].astype(large),
            network=dts["network"].astype(large),
            station=dts["station"].astype(large),
            phase=dts["phase"].astype(large),
            kind=dts["kind"].astype(large),
        )
        back = ev.assign(event_id=plain["event_id"].array)
        got = relocate_tables(
            back, dataset.inventory, dataset.model, differential_times=arrow, **SHIFTS
        )
        pd.testing.assert_frame_equal(got, plain)
    assert got["relocated"].all()


#: Unusable times of each kind of time column (rows 0, 4, 7 and 9), as
#: functions of the column's ns.
LEFT = [0, 4, 7, 9]
TIME_FORMS = {
    "seconds": (
        lambda ns: ns / 1e9,
        [np.inf, -np.inf, 1e12, np.nan],
    ),
    "datetime64[us]": (
        lambda ns: ns.astype("datetime64[ns]").astype("datetime64[us]"),
        ["2300-01-01", "1500-06-01", "9999-12-31", "NaT"],
    ),
    "datetime64[s]": (
        lambda ns: ns.astype("datetime64[ns]").astype("datetime64[s]"),
        ["2300-01-01", "1500-06-01", "9999-12-31", "NaT"],
    ),
    "Timestamps": (
        lambda ns: np.array(
            [pd.Timestamp(t) for t in ns.astype("datetime64[ns]")], dtype=object
        ),
        [pd.Timestamp("2300-01-01"), pd.Timestamp("1500-06-01"), None, pd.NaT],
    ),
}


@pytest.mark.filterwarnings(UNKNOWN_EVENTS)
@pytest.mark.parametrize("form", TIME_FORMS)
def test_result_table_of_unusable_events(dataset, dts, form):
    """An event left out for an unusable time (missing, infinite, outside
    ``datetime64[ns]``, whatever the column's type) gets NaT and the others
    are relocated (before: the conversion of the times failed the whole
    run, for numbers and then for datetime64 and Timestamps); left-out
    events have cluster -1 and the ids are an Arrow ``str`` column, as in
    HypoDD's results."""
    ev = locate.events_table(dataset.catalog)
    make, bad_values = TIME_FORMS[form]
    times = make(ev["time"].to_numpy("datetime64[ns]").astype(np.int64))
    clean = relocate_tables(
        ev.assign(time=times),
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    assert str(clean["event_id"].dtype) == "str"
    assert clean["event_id"].array.dtype.storage == "pyarrow"
    bad = times.copy()
    bad[LEFT] = np.array(bad_values, dtype=bad.dtype)
    assert ev.assign(time=bad)["time"].dtype == (
        object if form == "Timestamps" else form.replace("seconds", "float64")
    )
    with pytest.warns(EventSkippedWarning, match="^4 event"):
        got = relocate_tables(
            ev.assign(time=bad),
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )
    left = np.zeros(len(ev), dtype=bool)
    left[LEFT] = True
    assert got["time"][left].isna().all() and got["time"][~left].notna().all()
    assert (got["cluster"][left] == -1).all() and (got["cluster"][~left] >= 1).all()
    assert (got["cluster_size"][left] == 0).all()
    assert got["relocated"][~left].all() and not got["relocated"][left].any()
    assert str(got["event_id"].dtype) == "str"
    pd.testing.assert_series_equal(got["event_id"], clean["event_id"])
    # Also without events (pandas infers str only from values).
    none = relocate_tables(
        ev.iloc[:0], dataset.inventory, dataset.model, differential_times=dts.iloc[:0]
    )
    assert str(none["event_id"].dtype) == "str"


def test_result_times_are_exact_to_the_ns(dataset, dts):
    """An event that is not relocated keeps its input time to the ns, and a
    relocated one is its input time shifted by the time offset rounded to
    the ns (before: both went through float seconds since 1970, about
    0.24 us)."""
    ev = locate.events_table(dataset.catalog)
    ev["time"] = ev["time"] + pd.to_timedelta(np.arange(len(ev)) * 37 + 1, "ns")
    alone = ev["event_id"][11]
    d = dts[(dts["event_id_1"] != alone) & (dts["event_id_2"] != alone)]
    table, res = with_arrays(
        relocate_tables,
        ev,
        dataset.inventory,
        dataset.model,
        differential_times=d,
        **SHIFTS,
    )
    assert not table["relocated"][11] and table["relocated"][:11].all()
    assert table["time"][11] == ev["time"][11]
    shift = np.round(res["events"]["time_offset"][:11] * 1e9).astype(np.int64)
    want = ev["time"][:11].to_numpy("datetime64[ns]").astype(np.int64) + shift
    np.testing.assert_array_equal(
        table["time"][:11].to_numpy("datetime64[ns]").astype(np.int64), want
    )


def test_relocated_times_near_the_end_of_datetime64(dataset, dts):
    """A relocated time is converted over the whole ``datetime64[ns]``
    range (before: input times above 9.2e9 s plus a positive offset gave
    NaT on rows reported as relocated); one beyond it is reported as not
    relocated, with time NaT, the input location and a
    :class:`seis.warnings.TimeOutOfRangeWarning`."""
    from seis.warnings import TimeOutOfRangeWarning

    ev = locate.events_table(dataset.catalog)
    at = ev.assign(time=np.full(len(ev), np.datetime64(int(9.2e18), "ns")))
    table, res = with_arrays(
        relocate_tables,
        at,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    offsets = res["events"]["time_offset"]
    assert (offsets > 0).any() and (offsets < 0).any()
    assert table["relocated"].all() and table["time"].notna().all()
    # 50 us before the last time datetime64[ns] holds: the later ones are lost.
    end = np.iinfo(np.int64).max - 50_000
    late = ev.assign(time=np.full(len(ev), np.datetime64(end, "ns")))
    with pytest.warns(TimeOutOfRangeWarning) as record:
        table, res = with_arrays(
            relocate_tables,
            late,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )
    lost = res["events"]["time_offset"] * 1e9 > 50_000
    assert 0 < lost.sum() < len(ev)
    assert str(record[0].message).startswith(f"{lost.sum()} event(s) with a")
    assert table["time"][lost].isna().all() and table["time"][~lost].notna().all()
    assert not table["relocated"][lost].any() and table["relocated"][~lost].all()
    np.testing.assert_array_equal(table["latitude"][lost], ev["latitude"][lost])
    assert table["horizontal_uncertainty"][lost].isna().all()
    assert (table["cluster"] >= 1).all()


def test_tables_need_a_dataframe(dataset, dts):
    with pytest.raises(TypeError, match="events: must be a pandas DataFrame"):
        relocate_tables(
            dataset.catalog, dataset.inventory, dataset.model, differential_times=dts
        )


# --- The reference wrapper's own inputs --------------------------------------


def test_reference_inputs_are_built_independently(dataset):
    """The oracle reads origins and stations itself (not through the
    shared tables the rewrite uses), with the same rules."""
    from obspy.core.inventory import Station

    from seis.core.stations import station_table
    from seis.test.reference._events import reference_origin
    from seis.test.reference.growclust.core import _station_rows

    cat = to_obspy(dataset.catalog)
    cat[1].preferred_origin_id = cat[2].origins[0].resource_id
    assert reference_origin(cat[1]) is cat[1].origins[-1]
    assert reference_origin(cat[0]) is cat[0].preferred_origin()
    cat[0].origins = []
    assert reference_origin(cat[0]) is None
    inv = dataset.inventory.copy()
    inv[0].stations.append(Station("BARE", 40.5, -120.5, 12.0))
    rows = _station_rows(inv)
    pd.testing.assert_frame_equal(rows, station_table(inv))
    pd.testing.assert_frame_equal(_station_rows(Inventory.from_obspy(inv)), rows)
    assert rows.iloc[-1].tolist() == ["XX", "BARE", 40.5, -120.5, 12.0]
    table = station_table(inv)
    pd.testing.assert_frame_equal(_station_rows(pd.concat([table, table])), table)
    with pytest.raises(TypeError, match="Inventory or a pandas DataFrame"):
        _station_rows([])


def test_reference_inputs_leave_out_unusable_origins(dataset, tmp_path):
    """The reference wrapper's event list, pinned: each event's reference
    origin read from the ObsPy objects, without the events that lack a time,
    epicentre or depth, whose differential times are left out too (the
    original stops at a pair it has no event for). Before, an event without
    a depth was relocated from sea level, which the port refuses."""
    from seis.test.reference.growclust.core import write_inputs

    cat = to_obspy(dataset.catalog)[:6]
    for event in cat:
        event.magnitudes = []
    late = Origin(
        time=UTCDateTime(2024, 1, 1), latitude=40.0, longitude=-120.0, depth=2500.0
    )
    cat[0].origins.append(late)  # not preferred
    cat[1].origins.append(late.copy())
    cat[1].preferred_origin_id = cat[0].origins[0].resource_id  # not its own
    for event, name in zip(cat[2:5], ("time", "latitude", "depth"), strict=True):
        setattr(event.preferred_origin(), name, None)
    dts = catalog_differential_times(dataset.catalog)
    dts = dts[dts["event_id_2"].isin([str(e.resource_id) for e in cat])]
    # One station only has data of events left out: it is not a station of the
    # run, nor in the mean elevation that is GrowClust's datum.
    bad = [str(e.resource_id) for e in cat[2:5]]
    lost = dts["event_id_1"].isin(bad) | dts["event_id_2"].isin(bad)
    only = dts["station"].iloc[0]
    dts = dts[lost | (dts["station"] != only)]
    assert (dts["station"] == only).any()
    with pytest.warns(MissingCorrelationWarning):
        numbers, max_depth, _ = write_inputs(
            tmp_path,
            cat,
            dataset.inventory,
            dts.drop(columns="cc"),
            dataset.model,
        )

    def line(o, number):
        t = o.time
        return (
            f"{t.year} {t.month} {t.day} {t.hour} {t.minute} "
            f"{t.second + t.microsecond / 1e6:.4f} {o.latitude:.17g} "
            f"{o.longitude:.17g} {o.depth / 1000.0:.17g} 0.00 0.0 0.0 0.0 {number}"
        )

    first, last = cat[0].origins[0], cat[5].origins[0]
    assert (tmp_path / "evlist.txt").read_text().splitlines() == [
        line(first, 1),
        "2024 1 1 0 0 0.0000 40 -120 2.5 0.00 0.0 0.0 0.0 2",
        line(last, 6),
    ]
    assert max_depth == max(first.depth, last.depth, 2500.0) / 1000.0
    assert list(numbers.values()) == [1, 2, 3, 4, 5, 6]
    listed = [s.split()[0] for s in (tmp_path / "stlist.txt").read_text().splitlines()]
    kept = set(dts["station"][~lost])
    assert sorted(listed) == sorted(kept) and only not in kept
    text = (tmp_path / "xcordata.txt").read_text().splitlines()
    assert [t for t in text if t.startswith("#")] == [
        "# 1 2 0.0",
        "# 1 6 0.0",
        "# 2 6 0.0",
    ]


def test_reference_station_reader_reads_missing_values(dataset, tmp_path, monkeypatch):
    """Missing network or station codes are "" and missing coordinates NaN,
    as :mod:`seis.core.stations` reads them (before: the text "None" or
    "nan", so no differential time matched, and a TypeError for a None
    elevation); the largest distance skips NaN coordinates and is computed
    in blocks of events."""
    from seis.core.stations import station_table
    from seis.test.reference.growclust import core as ref

    table = station_table(dataset.inventory)
    odd = table.astype({"network": object, "elevation": object})
    odd["network"] = None
    odd.loc[1, "network"] = np.nan
    odd.loc[0, "elevation"] = None
    rows = ref._station_rows(odd)
    assert rows["network"].tolist() == [""] * len(table)
    assert np.isnan(rows["elevation"][0])
    assert rows["elevation"][1:].tolist() == table["elevation"][1:].tolist()
    dts = catalog_differential_times(dataset.catalog).assign(network="")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, distance = ref.write_inputs(
            tmp_path, dataset.catalog, odd, dts, dataset.model
        )
    stations = (tmp_path / "stlist.txt").read_text().splitlines()
    assert len(stations) == dts["station"].nunique()
    xcor = (tmp_path / "xcordata.txt").read_text().splitlines()
    assert sum(not line.startswith("#") for line in xcor) == len(dts)
    # A station without coordinates does not make the distance NaN.
    odd.loc[2, "latitude"] = np.nan
    _, _, with_nan = ref.write_inputs(
        tmp_path, dataset.catalog, odd, dts, dataset.model
    )
    assert np.isfinite(with_nan) and with_nan <= distance
    events = [(40.0 + 0.01 * k, -120.0) for k in range(10)]
    coords = [(39.5, -120.5), (np.nan, -120.0), (39.0, np.nan)]
    whole = ref._max_distance_km(events, coords)
    assert whole == ref._max_distance_km(events, coords[:1]) > 50.0
    assert ref._max_distance_km(events, coords[1:]) == 0.0
    assert ref._max_distance_km([], coords) == ref._max_distance_km(events, []) == 0.0
    # The farthest event is in the last block.
    monkeypatch.setattr(ref, "_DISTANCE_BLOCK", 3)
    assert ref._max_distance_km(events, coords) == whole


def test_reference_inputs_keep_exact_values(dataset, tmp_path):
    """The reference wrapper writes every number the original relocates with
    in full, so the original reads the values the port uses. Before, it
    wrote rxcor to four decimals, which reordered near-tied pairs and
    changed the original's merges in case study 16, and the model's depths
    to 0.1 m, which the original's own rounding of its fine model to whole
    metres then moved to the other metre for some interfaces (661.54 m
    written 0.6615, traced at 661 m and not 662 m). Event and station
    coordinates, depths and elevations come back exactly too, as do a time
    that prints with an exponent and a cc without a value (rxcor 1.0), and
    every xcordata line fits the 100 characters READ_XCORDATA reads."""
    from seis.core.stations import station_table
    from seis.core.velocity import layered_model
    from seis.test.reference.growclust import core as ref

    d = catalog_differential_times(dataset.catalog)
    rng = np.random.default_rng(11)
    dt = d["dt"].to_numpy() + rng.normal(0, 0.004, len(d))
    dt[0] = -1.2345678901234567e-7
    cc = rng.uniform(0.5, 1.0, len(d))
    cc[1] = np.nan
    stations = station_table(dataset.inventory)
    stations["elevation"] = 1234.5678 + 0.0101 * np.arange(len(stations))
    model = layered_model(
        [0.0, 661.54, 4000.0], [5000.0, 5500.0, 6000.0], [2900.0, 3200.0, 3500.0]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref.write_inputs(
            tmp_path, dataset.catalog, stations, d.assign(dt=dt, cc=cc), model
        )

    def numbers(name):
        text = (tmp_path / name).read_text().splitlines()
        return text, [line.split() for line in text if not line.startswith("#")]

    lines, rows = numbers("xcordata.txt")
    assert max(map(len, lines)) <= 100
    written = sorted((float(r[1]), float(r[2])) for r in rows)
    rxcor = np.where(np.isnan(cc), 1.0, cc)
    assert written == sorted(zip(dt.tolist(), rxcor.tolist(), strict=True))
    _, rows = numbers("evlist.txt")
    origins = [e.preferred_origin() for e in dataset.catalog]
    assert sorted(tuple(map(float, r[6:9])) for r in rows) == sorted(
        (o.latitude, o.longitude, o.depth / 1000.0) for o in origins
    )
    _, rows = numbers("stlist.txt")
    given = stations[["latitude", "longitude", "elevation"]].itertuples(index=False)
    assert sorted(tuple(map(float, r[1:])) for r in rows) == sorted(map(tuple, given))
    datum = stations["elevation"].sum() / len(stations) / 1000.0
    _, rows = numbers("vzmodel.txt")
    assert any(abs(float(r[0]) - (0.66154 + datum)) < 1e-12 for r in rows)


def test_table_inputs_are_counted_before_reading(dataset, dts, monkeypatch):
    """The size limit applies to event tables given as a mapping as well,
    on the count of their events table, before anything is read."""
    from seis.core.tables import to_tables
    from seis.locate.growclust import core as gc_core
    from seis.locate.growclust._catalog import n_events

    tables = to_tables(dataset.catalog)
    mapping = {"events": tables.events, "origins": tables.origins}
    assert n_events(mapping) == n_events(tables) == len(dataset.catalog)
    assert n_events({}) == 0
    monkeypatch.setattr(gc_core, "LIMITS", {**gc_core.LIMITS, "max_events": 5})
    for given in (tables, mapping):
        with pytest.raises(ValueError, match="events: 12 rows"):
            relocate(given, dataset.inventory, dataset.model, differential_times=dts)


def test_shared_result_columns(dataset, dts):
    """The result table uses the column names shared with HypoDD:
    ``depth_uncertainty`` (before: ``vertical_uncertainty``), and
    ``n_dt_p``/``n_dt_s`` count all of an event's differential times in
    its cluster's residuals."""
    from seis.locate.growclust import RESULT_COLUMNS

    assert "depth_uncertainty" in RESULT_COLUMNS
    assert "vertical_uncertainty" not in RESULT_COLUMNS
    ev = locate.events_table(dataset.catalog)
    table, res = with_arrays(
        relocate_tables,
        ev,
        dataset.inventory,
        dataset.model,
        differential_times=dts.assign(cc=0.9),
        n_bootstrap=4,
        **SHIFTS,
    )
    assert table["cluster_size"].eq(12).all()
    np.testing.assert_array_equal(table["depth_uncertainty"], res["events"]["mad_z"])
    # One cluster, every correlation above min_cc and every station within
    # max_pair_station_distance: every differential time of an event counts.
    for phase, column in (("P", "n_dt_p"), ("S", "n_dt_s")):
        d = dts[dts["phase"] == phase]
        expected = [
            int(((d["event_id_1"] == e) | (d["event_id_2"] == e)).sum())
            for e in ev["event_id"]
        ]
        assert table[column].tolist() == expected


def test_relocated_origins_carry_the_arrivals(dataset, dts):
    """
    Relocated origins carry the arrivals of the origin they started from
    (pick, phase, weight; distance and azimuth from the new epicentre; no
    takeoff angle or residual), so phases resolved from arrivals survive
    relocation. HASH then asks for rays, and traces them in 1D models.
    """
    from obspy.core.event import ResourceIdentifier
    from shared import check_carried_arrivals

    import seis.locate.hypoinverse as hypo
    import seis.source.hash as hash
    from seis.core.select import phase_picks

    located = to_obspy(hypo.locate(dataset.catalog, dataset.inventory, dataset.model))
    for event in located:
        for pick in event.picks:  # phases only from the arrivals
            pick.phase_hint = None
    # Two arrivals of one pick (e.g. Pg and Pn) are both carried, in order.
    first = located[0].preferred_origin()
    twin = first.arrivals[0].copy()
    twin.resource_id = ResourceIdentifier()
    twin.phase, twin.time_weight = first.arrivals[0].phase + "n", 0.4
    first.arrivals.append(twin)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EventSkippedWarning)
        out = relocate(
            located, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    assert check_carried_arrivals(located, out, dataset.inventory) == len(out)
    assert out[0].preferred_origin().arrivals[-1].phase == twin.phase
    picks = phase_picks(to_tables(out))
    assert len(picks) == sum(len(e.picks) for e in out)
    # Uncertainties are bootstrap MADs, of depth and time at the 50%
    # confidence level; the horizontal one (hypot of two MADs) has none.
    boot = relocate(
        located,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        n_bootstrap=5,
        **SHIFTS,
    )
    origin = boot[0].preferred_origin()
    assert origin.depth_errors.uncertainty > 0
    assert origin.depth_errors.confidence_level == 50.0
    assert origin.time_errors.confidence_level == 50.0
    assert origin.origin_uncertainty.horizontal_uncertainty > 0
    assert origin.origin_uncertainty.confidence_level is None
    with pytest.warns(MissingRayWarning, match="give stations and velocity"):
        hash.focal_mechanisms(out, n_trials=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingRayWarning)
        hash.focal_mechanisms(out, dataset.inventory, dataset.model, n_trials=1)


def test_picks_a_locator_rejected_do_not_hold_events_back():
    """30 picks of 960 are 3 s late and get weight 0 from Hypoinverse. Before,
    their differential times left 13 of 30 events relocated."""
    import seis.locate.hypoinverse as hypo

    data = make_synthetic(n_events=30, pick_noise=0.02, seed=3)
    tables = to_tables(data.catalog)
    late = np.zeros(len(tables.picks))
    late[np.random.default_rng(0).choice(len(late), 30, replace=False)] = 3.0
    time = tables.picks["time"] + pd.to_timedelta(late, "s")
    tables = tables.replace(picks=tables.picks.assign(time=time))
    located = hypo.locate(tables, data.inventory, data.model)
    assert (located.arrivals["time_weight"] == 0.0).sum() == 30
    out = relocate_tables(
        locate.events_table(located),
        data.inventory,
        data.model,
        differential_times=catalog_differential_times(located),
    )
    assert out["relocated"].sum() >= 29
