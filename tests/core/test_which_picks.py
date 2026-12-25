"""
Every program uses the same picks of a catalog: of each event, station and
phase the first listed that is not rejected (`seis.core.select.first_picks()`).

One catalog, to which readings that must not count are added, goes through
every program that reads the picks of a catalog: each gives the result of the
catalog without them, and says what it left out.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from seis import locate, source, taup
from seis import waveform as wf
from seis.associate import octo, real
from seis.core import channel_table, to_tables
from seis.core.select import first_picks, phase_picks, rejected
from seis.examples import make_source
from seis.locate import growclust, hypodd, hypoinverse, nonlinloc
from seis.source.hash import _catalog as hash_inputs
from seis.warnings import (
    AdjustedWarning,
    DuplicatePickWarning,
    PickSkippedWarning,
)


@pytest.fixture(scope="module")
def data():
    return make_source(n_events=2, n_stations=10)


def crowded(tables):
    """``tables`` with more readings of the station of its first pick: a
    rejected P listed before the good one, and after it a P on another channel
    (of the other polarity), a Pn, a second S, a P without a time, one with an
    unknown hint and one without a station code, and a pP."""
    picks = tables.picks
    p, s = (picks[picks["phase_hint"] == h].iloc[0].to_dict() for h in "PS")

    def more(name, base=p, shift=0.0, **changes):
        time = base["time"] + pd.Timedelta(shift, "s")
        return base | {"resource_id": f"smi:x/{name}", "time": time} | changes

    before = [more("rejected", shift=-0.4, evaluation_status="rejected")]
    other = {"positive": "negative", "negative": "positive"}[p["polarity"]]
    after = [
        more("channel", shift=-0.1, channel="HNZ", polarity=other),
        more("pn", shift=0.2, phase_hint="Pn"),
        more("s", s, shift=0.3),
        more("untimed", time=pd.NaT, polarity=""),
        more("unknown", phase_hint="?"),
        more("nowhere", station=""),
        more("depth", shift=1.0, phase_hint="pP"),
    ]
    rows = [pd.DataFrame(before), picks, pd.DataFrame(after)]
    return tables.replace(picks=pd.concat(rows, ignore_index=True))


def arrivals(out):
    """Pick, residual and weight of each arrival of the preferred origins."""
    origins = out.origins[out.origins["preferred"]]
    rows = out.arrivals[out.arrivals["origin_id"].isin(origins["resource_id"])]
    return rows[["pick_id", "time_residual", "time_weight"]].reset_index(drop=True)


def _hypoinverse(d, t):
    return arrivals(hypoinverse.locate(t, d.inventory, d.model).catalog)


def _nonlinloc(d, t):
    return arrivals(
        nonlinloc.locate(t, d.inventory, d.model, depth_max=30000.0).catalog
    )


def _ph2dt(d, t):
    kw = dict(min_obs=1, max_separation=50000.0)
    return hypodd.ph2dt_differential_times(t, d.inventory, **kw)


def _catalog_times(d, t):
    return locate.catalog_differential_times(t, max_separation=50000.0)


def _relocated(program, d, t, stations, **kw):
    kw["differential_times"] = _catalog_times(d, t)
    return program.relocate(t, stations, d.model, **kw).catalog.origins


def _correlation_times(d, t):
    return wf.correlation_differential_times(t, d.waveforms, max_separation=50000.0)


def _velocity_model(d, t):
    *_, fit = locate.invert_velocity_model(t, d.inventory, d.model, n_trials=0)
    return fit


def _spectra(d, t):
    kw = dict(pre=0.2, window_length=2.0)
    out = source.spectra(t, d.waveforms, **kw)
    names = ("station", "pick_time", "snr")
    return pd.DataFrame({name: np.asarray(out.get_array(name)) for name in names})


def _local_magnitudes(d, t, stations=None):
    records = source.wood_anderson(d.waveforms)
    out = source.local_magnitudes(
        t, d.inventory if stations is None else stations, records
    ).catalog
    return out.amplitudes[["pick_id", "generic_amplitude"]]


def _hash(d, t):
    # The observations: the mechanisms also depend on random numbers, whose
    # stream comes from all picks of an event.
    kw = dict(sp_ratios=None, takeoff_uncertainty=0.0)
    return hash_inputs.collect(t, d.inventory, True, **kw).observations


def _trim_to(d, t):
    out = wf.trim_to(d.waveforms, t, phase="P", pre=1.0, post=1.0)
    return pd.DataFrame({"start": [p.coords.get("time").values[0] for p in out]})


#: Each program that reads the picks of a catalog, with the picks that it
#: counts as duplicates among those that `crowded()` adds: the second S, but
#: neither the P on another channel nor the Pn.
PROGRAMS = {
    _hypoinverse: 1,
    _nonlinloc: 1,
    _ph2dt: 1,
    _catalog_times: 1,
    _correlation_times: 1,
    _velocity_model: 1,
    _spectra: 1,
    _local_magnitudes: 1,
    _hash: 0,  # it reads no S
    _trim_to: 0,  # each record is cut at the pick on its own channel
}


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda f: f.__name__.strip("_"))
def test_every_program_uses_the_first_reading(data, program):
    tables = to_tables(data.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = program(data, tables)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = program(data, crowded(tables))
    assert len(expected)
    pd.testing.assert_frame_equal(out, expected)
    said = [(w.category, str(w.message)) for w in record]
    count = PROGRAMS[program]
    twice = [m for kind, m in said if kind is DuplicatePickWarning]
    assert [m.split(" (")[0] for m in twice] == (
        [f"{count} duplicate pick(s) left out"] if count else []
    )
    skipped = [m for kind, m in said if kind is PickSkippedWarning]
    for text in (
        "1 pick(s) without a station code left out",
        "1 pick(s) left out, as seis knows no such phase: '?'",
    ):
        assert sum(m.startswith(text) for m in skipped) == 1, text


@pytest.mark.parametrize(
    "program", [_ph2dt, _catalog_times, _correlation_times], ids=lambda f: f.__name__
)
def test_picks_of_weight_0_are_not_used(data, program):
    """As those a locator rejected: the differential times are those without
    them, though the first of a station and phase counts."""
    located = hypoinverse.locate(
        to_tables(data.catalog), data.inventory, data.model
    ).catalog
    pick = located.picks["resource_id"].iloc[0]
    of_it = located.arrivals["pick_id"] == pick
    weight = located.arrivals["time_weight"].mask(of_it, 0.0)
    rejected = located.replace(arrivals=located.arrivals.assign(time_weight=weight))
    out, everything = program(data, rejected), program(data, located)
    without = everything[(everything[["pick_id_1", "pick_id_2"]] != pick).all(axis=1)]
    assert len(out) == len(everything) - 1
    pd.testing.assert_frame_equal(out, without.reset_index(drop=True))


@pytest.mark.parametrize(
    "program", [_ph2dt, _catalog_times, _spectra, _hash], ids=lambda f: f.__name__
)
def test_picks_of_events_left_out_are_not_counted(data, program):
    """The event with the added readings has no depth, so its picks are not
    read; the one event left makes no pairs."""
    tables = crowded(to_tables(data.catalog))
    crowd = tables.origins["event_id"] == tables.picks["event_id"].iloc[0]
    depth = tables.origins["depth"].mask(crowd)
    tables = tables.replace(origins=tables.origins.assign(depth=depth))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        program(data, tables)
    kinds = {w.category for w in record}
    assert not kinds & {DuplicatePickWarning, PickSkippedWarning}


@pytest.mark.parametrize(
    ("program", "options"),
    [(octo, {}), (real, {"search_radius": 40e3})],
    ids=["octo", "real"],
)
def test_association_takes_every_reading_but_the_rejected(data, program, options):
    """Picks without events have no first of an event; the rejected one,
    listed first, has the best of times and is not used."""
    tables = to_tables(data.catalog)
    picks = tables.picks.drop(columns="event_id")
    status = np.where(np.arange(len(picks)) == 0, "rejected", "")
    options = options | {"velocity_p": 6000.0, "velocity_s": 3500.0}
    out = program.associate(
        picks.assign(evaluation_status=status), data.inventory, **options
    ).catalog
    everything = program.associate(picks, data.inventory, **options).catalog
    with pytest.warns(PickSkippedWarning, match="every P and S pick is rejected"):
        nothing = program.associate(
            picks.assign(evaluation_status="rejected"), data.inventory, **options
        ).catalog
    assert nothing.arrivals.empty
    first = picks["resource_id"].iloc[0]
    assert first in set(everything.arrivals["pick_id"])
    assert set(out.arrivals["pick_id"]) == set(everything.arrivals["pick_id"]) - {first}


def test_rejected_needs_no_column():
    picks = pd.DataFrame({"evaluation_status": ["rejected", "final", "", None]})
    assert rejected(picks).tolist() == [True, False, False, False]
    assert not rejected(picks[[]]).any()


def test_a_frame_of_picks_follows_the_rules(data):
    """The hints of a frame go through the same rules as a catalog's."""
    picks = crowded(to_tables(data.catalog)).picks
    with pytest.warns(PickSkippedWarning) as record:
        wf.trim_to(data.waveforms, picks, phase="P", pre=1.0, post=1.0)
    said = sorted(str(w.message).split(":")[0] for w in record)
    assert said == [
        "1 pick(s) left out, as seis knows no such phase",
        "1 pick(s) without a station code left out",
        "1 pick(s) without a time left out",
    ]


def test_phases_that_are_known_need_no_warning(data):
    """Phases of travel-time tables and surface waves are left out in
    silence; an onset letter or a class of quality makes no phase."""
    tables = to_tables(data.catalog)
    known = ["pP", "sS", "PKP", "PKIKP", "PcP", "ScS", "Lg", "Rg", "LR", "PP", "SKSac"]
    unknown = ["?", "iP", "X", "eS", ""]
    base = tables.picks.iloc[0].to_dict()
    rows = [
        base | {"resource_id": f"smi:x/{k}", "phase_hint": hint}
        for k, hint in enumerate(known + unknown)
    ]
    with pytest.warns(PickSkippedWarning) as record:
        out = phase_picks(tables.replace(picks=pd.DataFrame(rows)))
    assert len(out) == 0
    [w] = record
    assert str(w.message).startswith(f"{len(unknown)} pick(s) left out, as seis")


def test_first_picks_keeps_order_and_index(data):
    picks = phase_picks(to_tables(data.catalog))
    twice = pd.concat([picks, picks.assign(location="00")]).iloc[::-1]
    kept = first_picks(twice)  # (no warning: another sensor)
    assert kept["location"].eq("00").all()
    assert kept.index.tolist() == picks.index[::-1].tolist()
    padded = picks.assign(phase_hint=picks["phase_hint"] + " ")  # (the same hint)
    for more in (picks, padded):
        with pytest.warns(DuplicatePickWarning, match=f"^{len(picks)} duplicate"):
            first_picks(pd.concat([twice, more]))


#: Limits of GrowClust that the two events are within.
_FAR = dict.fromkeys(("distmax", "distmax2", "hshiftmax", "vshiftmax"), 5e4)


@pytest.mark.parametrize(
    "run",
    [
        lambda d, t, s: _relocated(growclust, d, t, s, fill_cc=1.0, settings=_FAR),
        lambda d, t, s: _relocated(hypodd, d, t, s, min_obs=4),
        lambda d, t, s: hypoinverse.locate(t, s, d.model).catalog.origins,
        lambda d, t, s: nonlinloc.locate(t, s, d.model, depth_max=3e4).catalog.origins,
        lambda d, t, s: octo.associate(t.picks, s, d.model).catalog.origins,
        lambda d, t, s: (
            real.associate(
                t.picks, s, velocity_p=6000.0, velocity_s=3500.0, search_radius=4e4
            ).catalog.origins
        ),
        lambda d, t, s: taup.travel_times(t, s, phases=("p", "P")),
        lambda d, t, s: _local_magnitudes(d, t, s),
    ],
    ids=[
        "growclust",
        "hypodd",
        "hypoinverse",
        "nonlinloc",
        "octo",
        "real",
        "taup",
        "source",
    ],
)
def test_stations_without_an_elevation_are_at_sea_level(data, run):
    """The programs that located with an elevation of 0 do so without one;
    one warning counts the stations."""
    tables = to_tables(data.catalog)
    table = channel_table(data.inventory)
    first = table["station"].isin(table["station"].unique()[:2])
    sea = table.assign(elevation=table["elevation"].mask(first, 0.0))
    expected = run(data, tables, sea)
    # (all of a table without resource ids)
    columns = [c for c in expected if c != "resource_id" and c != "creation_time"]
    with pytest.warns(AdjustedWarning, match=r"^2 station.*: XX\.S000, ") as w:
        out = run(data, tables, sea.assign(elevation=sea["elevation"].mask(first)))
    assert len(w) == 1
    pd.testing.assert_frame_equal(out[columns], expected[columns])
