"""
The catalog API on the shared event tables: input kinds,
inputs left unchanged, checks before the catalog is read, and the deliberate changes
of the migration onto the shared core (PORTING.md, "Migration onto the
shared core").
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import Catalog, UTCDateTime
from obspy.core.event import (
    Event,
    Pick,
    QuantityError,
    ResourceIdentifier,
    WaveformStreamID,
)
from shared import Unreadable, make_synthetic

from seis.core import tables as T
from seis.core import to_obspy
from seis.core.select import preferred_origins, standard_deviation
from seis.locate.hypoinverse import (
    DEFAULTS,
    _catalog,
    layered_model,
    locate,
    weight_codes,
)
from seis.test.reference import hypoinverse as reference
from seis.test.reference.hypoinverse.formats import PhaseLine
from seis.warnings import (
    DuplicateWarning,
    LocationFailedWarning,
    MissingElevationWarning,
    MissingStationWarning,
    PickSkippedWarning,
    SeisWarning,
)


@pytest.fixture(scope="module")
def dataset():
    ds = make_synthetic(n_events=3, seed=5, pick_noise=0.03)
    events = [
        ev.replace(
            picks=[
                p.replace(resource_id=f"smi:local/pick/{e}/{k}")
                for k, p in enumerate(ev.picks)
            ]
        )
        for e, ev in enumerate(ds.catalog)
    ]
    ds.catalog = ds.catalog.replace(events=events)
    return ds


def located(result) -> np.ndarray:
    """(latitude, longitude, depth m, time ns) of each event's new origin."""
    t = T.to_tables(result)
    o = preferred_origins(t)
    o = o[o["method_id"].str.endswith("hypoinverse").to_numpy()]
    time = o["time"].to_numpy().view(np.int64).astype(np.float64)
    return np.column_stack(
        [o[c].to_numpy(np.float64) for c in ("latitude", "longitude", "depth")] + [time]
    )


def run(catalog, dataset, **kwargs):
    return locate(catalog, dataset.inventory, dataset.model, **kwargs)


def test_input_kinds_agree(dataset):
    cat = dataset.catalog
    out = run(cat, dataset)
    assert isinstance(out, Catalog) and out is not cat
    want = located(out)
    assert want.shape == (3, 4)
    tables = T.to_tables(cat)
    result = run(tables, dataset)
    assert isinstance(result, T.EventTables)
    np.testing.assert_array_equal(located(result), want)
    assert len(result.arrivals) - len(tables.arrivals) == sum(
        len(ev.preferred_origin().arrivals) for ev in out
    )
    # pydantic catalogs hold times to the microsecond, so their
    # picks move by up to 0.5 us and the locations by far less than that.
    result = run(T.to_pydantic(tables), dataset)
    assert T.object_kind(result) == "pydantic"
    diff = np.abs(located(result) - want).max(axis=0)
    assert (diff < [1e-7, 1e-7, 0.01, 2e3]).all(), diff  # deg, deg, m, ns
    one = run(cat[0], dataset)
    assert isinstance(one, Event)
    np.testing.assert_array_equal(located(one), want[:1])


def test_tables_with_events_interleaved(dataset):
    # Each event's picks go to the engine as phase cards in the order the
    # event lists its channels (as Hypoinverse reads a phase file; within
    # an event the order matters, see tests/oracle_tests/test_hypoinverse.py).
    # Tables may interleave the picks of several events: any interleaving
    # that keeps each event's own order gives the same results, bit for bit.
    tables = T.to_tables(dataset.catalog)
    want = located(run(tables, dataset))
    event = tables.picks["event_id"].to_numpy(dtype=object)
    for seed in range(5):
        labels = event[np.random.default_rng(seed).permutation(len(event))]
        order = np.empty(len(event), dtype=np.int64)
        for e in np.unique(event):
            order[labels == e] = np.flatnonzero(event == e)
        assert (order != np.arange(len(event))).any()
        shuffled = tables.replace(picks=tables.picks.iloc[order].reset_index(drop=True))
        np.testing.assert_array_equal(located(run(shuffled, dataset)), want)


def test_known_pick_rows_give_the_rows_found_by_id(dataset, monkeypatch):
    # The engine's readings come with their rows of the pick table; the
    # reference wrapper's are found by event and pick id. Both give the
    # same rows, including with a pick skipped by the time window.
    cat = to_obspy(dataset.catalog)
    event = cat[1]
    late = Pick(
        time=event.picks[0].time + 700.0,
        phase_hint="P",
        waveform_id=WaveformStreamID("XX", "S000", "", "HHN"),
    )
    event.picks.insert(3, late)
    seen, results = [], _catalog.results

    def both(inputs, solutions, readings, **kwargs):
        assert kwargs["pick_rows"] is not None
        out = results(inputs, solutions, readings, **kwargs)
        by_id = results(inputs, solutions, readings, **{**kwargs, "pick_rows": None})
        new = ["resource_id", "origin_id", "creation_time"]  # (made anew)
        for name, frame in out.items():
            ours = frame.drop(columns=new, errors="ignore")
            assert ours.equals(by_id[name].drop(columns=new, errors="ignore"))
        seen.append(len(readings["event"]))
        return out

    monkeypatch.setattr(_catalog, "results", both)
    with pytest.warns(PickSkippedWarning):
        run(cat, dataset)
    assert seen == [sum(len(ev.picks) for ev in cat) - 1]


#: S times after the P's minute at both ends of the card's F5.2 seconds
#: field and one centisecond beyond, with whether the S is on its P's card.
CARD_ENDS = {999.99: True, 1000.0: False, -99.99: True, -100.0: False}


def test_card_field_endpoints(dataset):
    # The card rule compares centiseconds: epoch differences put 999.99 s
    # just beyond the field (999.9900000095 s). The reference writer holds
    # what the rule puts on a card and refuses one centisecond more, also
    # below the minute.
    base = UTCDateTime(2020, 1, 1)
    cat = Catalog()
    for e, s in enumerate(CARD_ENDS):
        ev = Event(resource_id=ResourceIdentifier(f"smi:local/ends/{e}"))
        for phase, t in (("P", base + 10), ("S", base + s)):
            ev.picks.append(
                Pick(
                    time=t,
                    phase_hint=phase,
                    waveform_id=WaveformStreamID("XX", "S000", "", "HHZ"),
                )
            )
        cat.append(ev)
    inputs = _catalog.collect(
        cat,
        dataset.inventory,
        weight_thresholds=DEFAULTS["weight_thresholds"],
        use_catalog_trial=False,
    )
    t = inputs.picks["seconds"].to_numpy()
    assert t[1] - 60 * math.floor(t[0] / 60) > 999.99
    starts = inputs.card_starts()
    assert starts[::2].all()
    assert (~starts[1::2]).tolist() == list(CARD_ENDS.values())
    for s, on_card in CARD_ENDS.items():
        line = PhaseLine("S000", "XX", "HHZ", "", p_time=base + 10, s_time=base + s)
        if on_card:
            assert line.format()[41:46] == f"{round(s * 100):5d}"
        else:
            with pytest.raises(ValueError, match="does not fit"):
                line.format()


def test_picks_are_read_as_phase_cards(dataset):
    # One card per channel, in the order the channels first appear, with
    # its P before its S; an S beyond the card's seconds (999.99 s after
    # its P's minute) is a card of its own, as in the engine.
    cat = Catalog([to_obspy(dataset.catalog[0])])
    picks = cat[0].picks
    for p in picks:
        p.waveform_id.channel_code = "HHZ"
    picks.reverse()  # each station's S listed before its P
    late = next(p for p in picks if p.phase_hint == "S")
    late.time += 1000
    inputs = _catalog.collect(
        cat,
        dataset.inventory,
        weight_thresholds=DEFAULTS["weight_thresholds"],
        use_catalog_trial=False,
    )
    listed = [(p.waveform_id.station_code, p.phase_hint) for p in picks]
    first: dict[str, int] = {}
    for k, (station, _) in enumerate(listed):
        first.setdefault(station, k)
    want = sorted(listed, key=lambda x: (first[x[0]], x[1]))
    pk = inputs.picks
    assert list(zip(pk["station"], pk["phase"], strict=True)) == want
    assert want[0][1] == "P" and want[1][1] == "S"  # listed S, P
    on_p_card = (pk["phase"] == "S") & (pk["station"] != late.waveform_id.station_code)
    np.testing.assert_array_equal(inputs.card_starts(), ~on_p_card.to_numpy())


def test_arrivals_keep_the_catalog_order(dataset):
    cat = to_obspy(dataset.catalog)
    for ev in cat:
        ev.picks.reverse()
    for ev in run(cat, dataset):
        arrivals = [str(a.pick_id) for a in ev.preferred_origin().arrivals]
        listed = [str(p.resource_id) for p in ev.picks]
        assert arrivals == [i for i in listed if i in set(arrivals)]
        assert len(arrivals) > 2


def test_input_is_unchanged(dataset):
    cat = to_obspy(dataset.catalog)
    before = pickle.dumps(cat)
    deep = cat.copy()
    out = run(cat, dataset)
    assert pickle.dumps(cat) == before and cat == deep
    # Frozen copies of the ordinary input's objects; new origins are not
    # in the input.
    assert out[0].picks[0] == cat[0].picks[0]
    assert len(cat[0].origins) == 1 and len(out[0].origins) == 2
    # A frozen input shares its unchanged objects with the output.
    frozen = dataset.catalog
    assert run(frozen, dataset)[0].picks[0] is frozen[0].picks[0]
    tables = T.to_tables(dataset.catalog)
    frames = copy.deepcopy(tables.as_dict())
    out = run(tables, dataset)
    assert len(out.origins) == 6 and len(tables.origins) == 3
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])


def test_checks_come_before_the_catalog_is_read(dataset):
    def call(**kwargs):
        return locate(Unreadable(), dataset.inventory, dataset.model, **kwargs)

    with pytest.raises(AssertionError, match="was read"):
        call()  # the sentinel works
    with pytest.raises(TypeError, match="inplace"):
        locate({}, dataset.inventory, dataset.model, inplace=True)
    with pytest.raises(ValueError, match="trial"):
        call(trial_depth=-1000.0)
    with pytest.raises(ValueError, match="weight_thresholds"):
        call(weight_thresholds=[[0.1]])
    with pytest.raises(ValueError, match="own S velocities"):
        call(vp_vs_ratio=1.7)
    with pytest.raises(TypeError, match="velocity_model: must be"):
        locate(Unreadable(), dataset.inventory, 1)
    with pytest.raises(TypeError, match="inplace"):
        reference.locate({}, dataset.inventory, dataset.model, inplace=True)


def test_defaults_are_read_only():
    assert isinstance(DEFAULTS, dict)
    with pytest.raises(TypeError):
        DEFAULTS["trial_depth"] = 3000.0  # type: ignore[index]
    copied = DEFAULTS.copy()
    copied["trial_depth"] = 3000.0
    assert type(copied) is dict and json.loads(json.dumps(DEFAULTS)) == {
        k: list(v) if isinstance(v, tuple) else v for k, v in DEFAULTS.items()
    }
    assert DEFAULTS["trial_depth"] is None
    assert DEFAULTS["weight_thresholds"] == (0.05, 0.1, 0.2, 0.4)
    assert DEFAULTS["vp_vs_ratio"] == 1.73 and DEFAULTS["s_offset"] == 0.0


def test_shared_filters_catch_hypoinverse_warnings(dataset):
    cat = to_obspy(dataset.catalog[:1])
    cat[0].picks[0].waveform_id.station_code = "NOPE"
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingStationWarning)
        with pytest.raises(MissingStationWarning, match=r"XX\.NOPE\.\.HHZ"):
            run(cat, dataset)


def test_preferred_origin_of_another_event_is_not_used(dataset):
    # Before the migration ObsPy resolved the id to event 1's origin, an
    # hour away, so the picks were skipped and the event was not located.
    cat = to_obspy(dataset.catalog)
    cat[0].preferred_origin_id = cat[1].origins[0].resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeisWarning)
        out = run(cat, dataset)
    np.testing.assert_array_equal(located(out), located(run(dataset.catalog, dataset)))


def test_picks_without_ids_are_linked(dataset):
    cat = to_obspy(dataset.catalog[:1])
    for pick in cat[0].picks[:2]:
        pick.resource_id = None
    out = run(cat, dataset)[0]
    origin = out.preferred_origin()
    picks = {str(p.resource_id): p for p in out.picks}
    assert None not in [p.resource_id for p in out.picks]
    assert all(str(a.pick_id) in picks for a in origin.arrivals)
    used = {
        picks[str(a.pick_id)].waveform_id.station_code
        for a in origin.arrivals
        if a.time_weight is None or a.time_weight > 0
    }
    assert origin.quality.used_station_count == len(used) == 16


def test_events_without_ids_get_one(dataset):
    cat = to_obspy(dataset.catalog[:2])
    cat[0].resource_id = None
    cat[1].picks = []
    cat[1].resource_id = None
    ids = T.to_tables(cat).events["event_id"].tolist()
    assert all(i.startswith("smi:local/seis/tables/event/") for i in ids)
    with pytest.warns(LocationFailedWarning, match=f"{ids[1]} ") as rec:
        out = run(cat, dataset)
    assert len(rec) == 1
    # The located event carries its table id; the other is returned as it
    # was (an event of its own, sharing its objects with the input).
    assert str(out[0].resource_id) == ids[0]
    assert out[1] == cat[1] and out[1].resource_id is None
    assert out[1] is not cat[1] and out[1].origins is not cat[1].origins
    assert out[1].origins[0] == cat[1].origins[0]
    assert out[0].preferred_origin().method_id is not None


def test_repeated_pick_id_uses_the_first(dataset):
    # A pick appended twice is used once (the core keeps the first of a
    # repeated resource id, with a DuplicateWarning); the event is located
    # as without the copy. Before the migration the copy was left out as a
    # duplicate pick of its channel, with a DuplicatePickWarning.
    cat = to_obspy(dataset.catalog)
    base = run(cat, dataset)
    cat[1].picks.append(copy.deepcopy(cat[1].picks[0]))
    with pytest.warns(DuplicateWarning, match="smi:local/pick/1/0") as rec:
        out = run(cat, dataset)
    assert [r.category for r in rec] == [DuplicateWarning]
    assert [len(e.origins) for e in out] == [2] * len(cat)
    got, want = out[1].preferred_origin(), base[1].preferred_origin()
    assert (got.time, got.latitude, got.longitude, got.depth) == (
        want.time,
        want.latitude,
        want.longitude,
        want.depth,
    )
    assert len(got.arrivals) == len(want.arrivals)


def test_repeated_events_are_located_alike(dataset):
    ev = to_obspy(dataset.catalog[0])
    cat = Catalog([ev, copy.deepcopy(ev)])
    out = run(cat, dataset)
    assert [str(e.resource_id) for e in out] == [str(ev.resource_id)] * 2
    first, second = (e.preferred_origin() for e in out)
    assert first is not second and first.resource_id != second.resource_id
    assert (first.latitude, first.depth, first.time) == (
        second.latitude,
        second.depth,
        second.time,
    )
    # Warnings name the copy by its table id.
    cat[1].picks = []
    with pytest.warns(LocationFailedWarning, match=f"{ev.resource_id}#2 "):
        run(cat, dataset)


def test_nan_and_infinite_uncertainties(dataset):
    """
    Pick uncertainties follow the shared rule (`derived_uncertainty`): the
    uncertainty, else the mean of both bounds, else the one given; NaN is
    full weight; an infinite or negative one leaves the pick out with a
    warning (before: negative ones had full weight, an upper bound alone
    was ignored and a lower one alone halved).
    """
    np.testing.assert_array_equal(
        weight_codes([np.nan, 0.05, 0.06, 0.4, 0.41], DEFAULTS["weight_thresholds"]),
        [0, 0, 1, 3, 4],
    )
    # Above every threshold is code 4 (unused), with fewer than 4 too.
    np.testing.assert_array_equal(weight_codes([0.1, 0.3], (0.1, 0.2)), [0, 4])
    for bad in (-1.0, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite and not negative"):
            weight_codes([0.1, bad], DEFAULTS["weight_thresholds"])
    cat = to_obspy(dataset.catalog[:1])
    base = run(cat, dataset)[0].preferred_origin()
    picks = cat[0].picks
    ids = [str(p.resource_id) for p in picks]
    picks[0].time_errors = QuantityError(uncertainty=math.nan)  # full weight
    picks[2].time_errors = QuantityError(uncertainty=math.inf)  # left out
    picks[4].time_errors = QuantityError(uncertainty=-0.01)  # left out
    picks[6].time_errors = QuantityError(lower_uncertainty=0.0, upper_uncertainty=0.04)
    # One bound alone is the uncertainty: an upper one too, a lower one
    # is not halved.
    picks[8].time_errors = QuantityError(upper_uncertainty=0.6)  # code 4
    picks[10].time_errors = QuantityError(lower_uncertainty=0.3)  # code 3
    picks[12].time_errors = QuantityError(lower_uncertainty=0.9, upper_uncertainty=0.0)
    picks[14].time_errors = QuantityError(lower_uncertainty=-0.1, upper_uncertainty=1)
    picks[16].time = None  # left out, in the same warning
    with pytest.warns(PickSkippedWarning, match="infinite or negative") as record:
        origin = run(cat, dataset)[0].preferred_origin()
    message, unused = (str(w.message) for w in record)
    assert unused.startswith("2 pick(s) not used") and ids[8] in unused
    assert message.startswith("4 pick(s)")
    assert all(ids[k] in message for k in (2, 4, 14, 16))
    assert (
        f"{ids[16]} (no time)" in message
        and f"{ids[2]} (time uncertainty inf)" in message
    )
    weight = {str(a.pick_id): a.time_weight for a in origin.arrivals}
    before = {str(a.pick_id): a.time_weight for a in base.arrivals}
    for k in (2, 4, 14):
        assert ids[k] not in weight and ids[k] in before, k
    for k in (8, 12):  # code 4: unused
        assert weight[ids[k]] == 0.0 < before[ids[k]], k
    for k in (0, 6, 10):  # codes 0, 0, 3
        assert weight[ids[k]] > 0, k
    assert weight[ids[10]] < before[ids[10]]


@pytest.mark.parametrize(
    "thresholds",
    [
        [[0.1]],
        [],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.1],
        [0.1, 0.1],
        [-0.1, 0.2],
        [0.1, np.inf],
        [0.1, np.nan],
        ["a"],
    ],
)
def test_bad_weight_thresholds(dataset, thresholds):
    """Thresholds are 1 to 4 finite, non-negative values in increasing
    order, checked before the catalog is read."""
    with pytest.raises(ValueError, match="weight_thresholds"):
        weight_codes([0.1], thresholds)
    with pytest.raises(ValueError, match="weight_thresholds"):
        run(Unreadable(), dataset, weight_thresholds=thresholds)


def test_reference_takes_the_ports_defaults():
    import inspect

    params = inspect.signature(reference.locate).parameters
    for name in (
        "trial_depth",
        "fix_depth",
        "use_catalog_trial",
        "min_picks",
        "reading_error",
        "weight_thresholds",
    ):
        assert name in DEFAULTS and params[name].default is None
    assert "output" not in params and "inplace" not in params


def test_crust_model_catalog(dataset):
    # A CrustModel without S velocities locates P picks with vp_vs_ratio.
    p = layered_model(dataset.model, "P")
    out = locate(dataset.catalog[:1], dataset.inventory, p, vp_vs_ratio=1.75)
    assert out[0].preferred_origin().method_id is not None


def test_a_channel_without_coordinates_is_missing(dataset):
    """A channel without a finite latitude and longitude has no coordinates:
    its picks are left out with a warning. A channel that has them but no
    elevation has that of the station's others; a station without any is at
    sea level, which one warning says."""
    from test_hypoinverse_api import station_table

    cat = dataset.catalog[:1]
    stations = station_table(dataset, lambda k: 0.0)
    first = cat[0].picks[0].waveform_id
    row = (stations["station"] == first.station_code) & (
        stations["channel"] == first.channel_code
    )
    assert row.sum() == 1
    for column, value in (
        ("latitude", np.nan),
        ("latitude", np.inf),
        ("longitude", -np.inf),
        ("longitude", np.nan),
    ):
        missing = stations.copy()
        missing.loc[row, column] = value
        with pytest.warns(MissingStationWarning, match=first.get_seed_string()):
            out = locate(cat, missing, dataset.model)
        arrivals = out[0].preferred_origin().arrivals
        used = {str(a.pick_id) for a in arrivals}
        assert used and str(cat[0].picks[0].resource_id) not in used
    bad = stations.copy()
    bad.loc[row, "elevation"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingElevationWarning)
        locate(cat, bad, dataset.model)
    bad.loc[stations["station"] == first.station_code, "elevation"] = np.nan
    with pytest.warns(MissingElevationWarning, match=r"^1 station.*XX\.S000$"):
        out = locate(cat, bad, dataset.model)
    same = locate(cat, stations, dataset.model)[0].preferred_origin()
    assert out[0].preferred_origin().latitude == same.latitude
    assert out[0].preferred_origin().depth == same.depth


def test_errors_are_one_sigma(dataset):
    """ERH and ERZ (the largest projections of the principal standard
    errors) are recorded so that readers get them back as standard
    deviations: ERZ, of one quantity, at the one-sigma confidence level, ERH
    without one, as 68.27 % of a horizontal uncertainty is 1.5 of them."""
    origin = run(dataset.catalog[:1], dataset)[0].preferred_origin()
    assert origin.depth_errors.uncertainty > 0
    assert origin.depth_errors.confidence_level == 68.27
    erh = origin.origin_uncertainty.horizontal_uncertainty
    assert erh > 0
    level = origin.origin_uncertainty.confidence_level
    assert standard_deviation(erh, level, 2) == erh


def test_other_programs_read_erh_as_one_sigma(dataset):
    """The faults of `seis.catalog.event_planes()` are drawn from ERH itself;
    labelled 68.27 % it was divided by 1.5."""
    from seis.catalog._planes import _location_errors

    out = T.to_tables(run(dataset.catalog[:1], dataset))
    origins = out.origins[out.origins["preferred"]]
    erh = origins["horizontal_uncertainty"].iloc[0]
    errors = _location_errors(origins, np.nan, np.nan)
    assert erh > 0
    np.testing.assert_array_equal(errors.iloc[0, :2], [erh, erh])


def test_weight_codes_are_of_standard_deviations(dataset):
    """0.15 s at 95 % is a standard deviation of 0.077 s: code 1, not 2."""
    from seis.locate.hypoinverse._catalog import collect

    tables = T.to_tables(dataset.catalog)
    levels = np.where(tables.picks["phase_hint"] == "P", 95.0, np.nan)
    picks = tables.picks.assign(uncertainty=0.15, confidence_level=levels)
    inputs = collect(
        tables.replace(picks=picks),
        dataset.inventory,
        weight_thresholds=DEFAULTS["weight_thresholds"],
        use_catalog_trial=True,
    )
    codes = inputs.picks.groupby("phase")["code"].unique()
    assert codes["P"].tolist() == [1] and codes["S"].tolist() == [2]


def test_unsolved_depth_has_no_uncertainty(dataset):
    """A held depth has Hypoinverse's placeholder error (31.6 km, from a
    variance of 999 km²), which is not an uncertainty: the catalog gives
    none, so HASH takes its default instead (the raw ERZ stays in
    `locate_arrays`)."""
    from seis.locate.hypoinverse._catalog import UNSOLVED_ERROR, solved

    origin = run(dataset.catalog[:1], dataset, fix_depth=True)[0].preferred_origin()
    assert origin.depth_errors.uncertainty is None
    assert origin.depth_errors.confidence_level is None
    assert origin.origin_uncertainty.horizontal_uncertainty > 0
    np.testing.assert_array_equal(
        solved([UNSOLVED_ERROR, 31610.0, 31600.0, np.nan, 500.0]),
        [False, False, False, False, True],
    )
    for event in run(dataset.catalog, dataset, fix_depth=True):
        assert event.preferred_origin().depth_errors.uncertainty is None


def test_reference_crh_files_keep_three_decimals(tmp_path):
    # The reference writes CRH values with as many decimals as the five
    # columns hold (hycrh.for reads them with F5.2, which takes an explicit
    # decimal point), and the port reads them back as written. Two
    # decimals made the S velocities of 6.31 and 6.32 km/s over vp/vs 1.73
    # equal (3.65), on which hyp2000's HYTRH fails (PORTING.md, "Adjacent
    # layers of equal velocity are merged").
    from seis.core.velocity import layered_model as velocity_model
    from seis.locate.hypoinverse import io
    from seis.test.reference.hypoinverse.formats import crh_number, write_crh

    assert [crh_number(v) for v in (0.0, 3.6462, 9.9996, 26.0, 99.99)] == [
        "0.000",
        "3.646",
        "10.00",
        "26.00",
        "99.99",
    ]
    with pytest.raises(ValueError, match="five columns"):
        crh_number(99.999)
    vp = np.array([5000.0, 6310.0, 6320.0, 6321.6])
    model = velocity_model([0.0, 2500.0, 7654.3, 12346.0], vp, vp / 1.73)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_crh(tmp_path / "p.crh", model, "P")
        write_crh(tmp_path / "s.crh", model, "S")
    p = io.read_crh(tmp_path / "p.crh")[1].parameters()
    s = io.read_crh(tmp_path / "s.crh")[1].parameters()
    close = dict(rtol=0, atol=1e-9)
    np.testing.assert_allclose(p["velocity"], [5000, 6310, 6320, 6322], **close)
    np.testing.assert_allclose(p["top"], [0, 2500, 7654, 12350], **close)
    np.testing.assert_allclose(s["velocity"], [2890, 3647, 3653, 3654], **close)
    # Velocities that round to the same value warn, naming the top as written.
    tied = velocity_model([0.0, 2000.4], [6000.0, 6000.4], [3500.0, 3500.0])
    with pytest.warns(UserWarning, match=r"same velocity .* \[2\.0\] km"):
        write_crh(tmp_path / "p2.crh", tied, "P")
    with pytest.warns(UserWarning, match="S CRH file"):
        write_crh(tmp_path / "s2.crh", tied, "S")
