"""
The catalog API on the shared event tables (``seis.core``): input and
output kinds, inputs left unchanged, pick uncertainties, shared warnings, events and
picks without ids. Each deliberate change of the migration onto the shared
core (``crates/seis-nonlinloc/PORTING.md``) has a test here.
"""

from __future__ import annotations

import copy
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from nll_helpers import with_arrays
from obspy import Catalog
from obspy.core.event import Event, Pick, QuantityError
from obspy.geodetics import gps2dist_azimuth
from shared import Unreadable

from seis.core import _pydantic as schema
from seis.core import tables as T
from seis.core import to_catalog
from seis.core.stations import channel_table
from seis.core.traveltime import first_arrival
from seis.examples import make_synthetic
from seis.locate import nonlinloc as nll
from seis.locate.nonlinloc import core
from seis.warnings import (
    AdjustedWarning,
    DataSkippedWarning,
    DuplicatePickWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    PoorFitWarning,
    SearchEdgeWarning,
    SeisWarning,
)

#: Fast location parameters; every test compares runs with equal ones.
KW = dict(grid_spacing=1000.0)


@pytest.fixture(scope="module")
def two(synthetic):
    """Two events of the synthetic dataset (deep copies)."""
    return to_catalog(synthetic.catalog[:2])


def quiet_locate(cat, ds, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        return nll.locate(cat, ds.inventory, ds.model, **KW, **kw)


def hypocentre(origin) -> tuple:
    return (origin.time, origin.latitude, origin.longitude, origin.depth)


def errors(origin) -> tuple:
    """The values that come from the oct-tree samples, which depend on the
    event's random stream: errors, horizontal ellipse and ellipsoid."""
    u = origin.origin_uncertainty
    e = u.confidence_ellipsoid
    return (
        origin.latitude_errors.uncertainty,
        origin.longitude_errors.uncertainty,
        origin.depth_errors.uncertainty,
        u.min_horizontal_uncertainty,
        u.max_horizontal_uncertainty,
        e.semi_major_axis_length,
        e.semi_minor_axis_length,
        e.semi_intermediate_axis_length,
    )


def with_errors(cat: Catalog, errors: QuantityError) -> Catalog:
    out = cat.copy()
    for pick in out[0].picks:
        pick.time_errors = errors.copy()
    return out


def test_uncertainty_rule(synthetic, two):
    """
    A pick's error is its uncertainty, else the mean of its lower and upper
    uncertainties, else the one side given; NaN, None and 0 mean missing
    (``pick_uncertainty``). Before the migration a lone lower uncertainty
    was halved and a lone upper one ignored.
    """
    ds = synthetic

    def located(errors: QuantityError):
        return hypocentre(
            quiet_locate(with_errors(two, errors), ds)[0].preferred_origin()
        )

    tenth = located(QuantityError(uncertainty=0.1))
    assert located(QuantityError(lower_uncertainty=0.1)) == tenth
    assert located(QuantityError(upper_uncertainty=0.1)) == tenth
    assert (
        located(QuantityError(lower_uncertainty=0.05, upper_uncertainty=0.15)) == tenth
    )
    assert located(QuantityError(uncertainty=0.1, lower_uncertainty=0.9)) == tenth
    default = located(QuantityError())
    assert default != tenth
    for missing in (math.nan, 0.0):
        assert located(QuantityError(uncertainty=missing)) == default
    assert located(QuantityError(uncertainty=0.1)) == hypocentre(
        quiet_locate(with_errors(two, QuantityError()), ds, pick_uncertainty=0.1)[
            0
        ].preferred_origin()
    )


def test_uncertainties_at_a_confidence_level_are_standard_deviations(synthetic, two):
    """
    A pick's uncertainty at a confidence level is taken as one standard
    deviation, as HASH takes it: a 95 % half-width of 0.196 s is 0.100 s
    (divided by 1.959964), a MAD (50 %) 1.4826 times itself, also when the
    bounds give it; at a one-sigma level as catalogs round it (68.27,
    NonLinLoc's 68.3) or without one, it is used as it is. Before, the
    level was ignored.
    """
    from seis.core._uncertainty import standard_deviation

    ds = synthetic

    def located(errors: QuantityError):
        return hypocentre(
            quiet_locate(with_errors(two, errors), ds)[0].preferred_origin()
        )

    sigma = float(standard_deviation(0.196, 95.0))
    assert sigma == pytest.approx(0.1, rel=1e-4)
    as_sigma = located(QuantityError(uncertainty=sigma))
    assert located(QuantityError(uncertainty=0.196, confidence_level=95.0)) == as_sigma
    assert as_sigma != located(QuantityError(uncertainty=0.196))
    both = QuantityError(
        lower_uncertainty=0.196, upper_uncertainty=0.196, confidence_level=95.0
    )
    assert located(both) == as_sigma
    mad = float(standard_deviation(0.05, 50.0))
    assert mad == pytest.approx(0.05 * 1.482602, rel=1e-6)
    assert located(QuantityError(uncertainty=0.05, confidence_level=50.0)) == located(
        QuantityError(uncertainty=mad)
    )
    tenth = located(QuantityError(uncertainty=0.1))
    for level in (68.27, 68.3):
        assert located(QuantityError(uncertainty=0.1, confidence_level=level)) == tenth


def test_uncertainties_at_the_edge_levels(synthetic, two):
    """
    A level just below 100 % converts too (0.1 s is 0.0121 s), and an
    uncertainty of 0 is not given at any level, the edge levels included:
    it takes ``pick_uncertainty``, as without a level. After #60's first
    version, both left the pick out as an infinite uncertainty.
    """
    from seis.core._uncertainty import standard_deviation

    ds = synthetic

    def located(errors: QuantityError):
        cat = with_errors(two, errors)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SeisWarning)
            # (after the ignore filter, so that it comes first)
            warnings.simplefilter("error", PickSkippedWarning)
            origin = nll.locate(cat, ds.inventory, ds.model, **KW)[0].preferred_origin()
        # every pick is used
        assert len(origin.arrivals) == len(cat[0].picks)
        return hypocentre(origin)

    top = float(np.nextafter(100.0, 0.0))
    edge = float(standard_deviation(0.1, top))
    assert edge == pytest.approx(0.1 / 8.262956, rel=1e-6)
    assert located(QuantityError(uncertainty=0.1, confidence_level=top)) == located(
        QuantityError(uncertainty=edge)
    )
    default = located(QuantityError(uncertainty=0.0))
    for level in (95.0, top, 1e-17, 5e-324):
        assert (
            located(QuantityError(uncertainty=0.0, confidence_level=level)) == default
        )
    assert default != located(QuantityError(uncertainty=0.1))


@pytest.mark.parametrize(
    "errors",
    [
        QuantityError(uncertainty=math.inf),
        QuantityError(uncertainty=-0.1),
        # at a level: still negative, at an edge level too; or a level whose
        # divisor underflows to 0
        QuantityError(uncertainty=-0.1, confidence_level=95.0),
        QuantityError(uncertainty=-0.1, confidence_level=99.99999999999999),
        QuantityError(uncertainty=0.1, confidence_level=5e-324),
        QuantityError(lower_uncertainty=math.inf),
        QuantityError(upper_uncertainty=-math.inf),
        # bounds of opposite infinities (-inf), or an infinite mean
        QuantityError(lower_uncertainty=math.inf, upper_uncertainty=-math.inf),
        QuantityError(lower_uncertainty=math.inf, upper_uncertainty=0.1),
    ],
)
def test_infinite_or_negative_uncertainty_skips_the_pick(synthetic, two, errors):
    """
    An infinite or negative uncertainty is an error of the pick: it is left
    out with a :class:`PickSkippedWarning`, never given the default (before
    the migration it silently took ``pick_uncertainty``). The warning gives
    the uncertainty as given, not as a standard deviation, and its level.
    """
    ds = synthetic
    cat = two.copy()
    bad = cat[0].picks[0]
    bad.time_errors = errors
    with pytest.warns(
        PickSkippedWarning, match="infinite or negative time uncertainty"
    ) as record:
        out = nll.locate(cat, ds.inventory, ds.model, **KW)
    assert str(bad.resource_id) in str(record[0].message)
    if errors.uncertainty is not None:
        level = errors.confidence_level
        given = f"{errors.uncertainty}" + ("" if level is None else f" at {level} %")
        assert f"{bad.resource_id} (time uncertainty {given})" in str(record[0].message)
    used = {str(a.pick_id) for a in out[0].preferred_origin().arrivals}
    assert str(bad.resource_id) not in used
    assert len(used) == len(cat[0].picks) - 1
    # the same as locating without the pick
    cut = two.copy()
    del cut[0].picks[0]
    assert hypocentre(out[0].preferred_origin()) == hypocentre(
        quiet_locate(cut, ds)[0].preferred_origin()
    )


def test_output_kinds(synthetic, two):
    """
    The result is of the input's kind; ObsPy, pydantic and tables give the
    same origins.
    """
    ds = synthetic
    obspy_out = quiet_locate(two, ds)
    tables = T.to_tables(two)
    pyd = T.to_pydantic(tables)
    from_pyd = quiet_locate(pyd, ds)
    from_tables = quiet_locate(tables, ds)
    assert isinstance(obspy_out, Catalog)
    assert isinstance(from_pyd, schema.Catalog)
    assert isinstance(from_tables, T.EventTables)
    as_tables = T.to_tables(obspy_out)
    new = as_tables.origins[as_tables.origins["method_id"].str.endswith("nonlinloc")]
    assert len(new) == 2
    for k, event in enumerate(obspy_out):
        o = event.preferred_origin()
        row = new.iloc[k]
        assert (o.latitude, o.longitude, o.depth) == (
            row.latitude,
            row.longitude,
            row.depth,
        )
        assert o.time._ns == pd.Timestamp(row.time).value
        p = from_pyd.events[k]
        po = next(x for x in p.origins if x.resource_id.id == p.preferred_origin_id.id)
        assert (po.latitude, po.longitude, po.depth) == (
            o.latitude,
            o.longitude,
            o.depth,
        )
    for name in ("origins", "arrivals"):
        a, b = (
            getattr(t, name)
            .drop(
                columns=["resource_id", "origin_id", "creation_time"], errors="ignore"
            )
            .sort_values("event_id", kind="stable")  # (events' rows together)
            .reset_index(drop=True)
            for t in (from_tables, as_tables)
        )
        pd.testing.assert_frame_equal(a, b)
    obspy_from_tables = T.to_catalog(from_tables)
    assert [hypocentre(e.preferred_origin()) for e in obspy_from_tables] == [
        hypocentre(e.preferred_origin()) for e in obspy_out
    ]


def test_input_is_unchanged(synthetic, two):
    """The input (a catalog or event tables) equals a deep copy taken
    before the call."""
    ds = synthetic
    cat = two.copy()
    before = cat.copy()
    out = quiet_locate(cat, ds)
    assert cat == before
    assert [len(e.origins) for e in out] == [len(e.origins) + 1 for e in cat]
    tables = T.to_tables(cat)
    frames = copy.deepcopy(tables.as_dict())
    quiet_locate(tables, ds)
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])


def test_parameters_fail_before_the_catalog_is_read(synthetic):
    """Parameter errors come before the catalog is read (the
    sentinel itself fails when read)."""
    ds = synthetic
    cat = Unreadable()
    with pytest.raises(AssertionError, match="was read"):
        nll.locate(cat, ds.inventory, ds.model, **KW)
    for kwargs in (
        {"pick_uncertainty": math.inf},
        {"pick_uncertainty": -1.0},
        {"min_picks": -1},
        {"settings": {"method": "nope"}},
        {"settings": {"projection": "TRANS NONSENSE"}},
    ):
        with pytest.raises(ValueError):
            nll.locate(cat, ds.inventory, ds.model, **kwargs)
    with pytest.raises(ValueError, match="velocity_model: give one, or grids"):
        nll.locate(cat, ds.inventory)


def test_events_and_picks_without_ids(synthetic, two):
    """
    An event without a resource id gets the content id of the event tables
    (its random stream follows its picks, not its position or id), and
    arrivals of picks without ids link to the ids the tables gave them.
    """
    ds = synthetic
    cat = two.copy()
    cat[0].resource_id = None
    for pick in cat[1].picks:
        pick.resource_id = None
    out = quiet_locate(cat, ds)
    assert str(out[0].resource_id).startswith("smi:local/seis/tables/event/")
    for event in out:
        ids = {str(p.resource_id) for p in event.picks}
        arrivals = event.preferred_origin().arrivals
        assert arrivals and all(str(a.pick_id) in ids for a in arrivals)
    # the input keeps its missing ids
    assert cat[0].resource_id is None or str(cat[0].resource_id) in ("", "None")
    # position-independent: alone or after another event, the same result,
    # errors and ellipsoid (from the random stream) included
    alone = quiet_locate(Catalog([cat[0]]), ds)
    swapped = quiet_locate(Catalog([cat[1], cat[0]]), ds)
    for other in (alone[0], swapped[1]):
        a, b = other.preferred_origin(), out[0].preferred_origin()
        assert hypocentre(a) == hypocentre(b)
        assert errors(a) == errors(b)
    # the stream comes from the picks, not from any id: named, the event
    # gives the same errors
    named = cat[0].copy()
    named.resource_id = "smi:local/named"
    on_name = quiet_locate(Catalog([named]), ds)[0].preferred_origin()
    assert hypocentre(on_name) == hypocentre(out[0].preferred_origin())
    assert errors(on_name) == errors(out[0].preferred_origin())


def test_duplicate_picks_and_missing_stations_are_named(synthetic, two):
    """
    Second picks of a station and phase, and picks without station
    coordinates each have their own warning.
    """
    ds = synthetic
    cat = two.copy()
    dup = cat[0].picks[0].copy()
    dup.resource_id = "smi:x/dup"
    dup.time += 0.01
    cat[0].picks.append(dup)
    lost = cat[1].picks[0].copy()
    lost.resource_id = "smi:x/lost"
    lost.waveform_id.network_code = "ZZ"
    cat[1].picks.append(lost)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        nll.locate(cat, ds.inventory, ds.model, **KW)
    kinds = {type(w.message): str(w.message) for w in record}
    assert kinds[DuplicatePickWarning].endswith(" P XX.S000..HHZ")
    assert "ZZ." in kinds[MissingStationWarning]
    assert PickSkippedWarning not in kinds


def test_results_do_not_share_containers_with_the_input(synthetic, two):
    """Changing the lists of a result's events leaves the input unchanged,
    for located events and for events left as they were."""
    ds = synthetic
    cat = two.copy()
    cat.append(Event(resource_id="smi:x/empty"))
    out = quiet_locate(cat, ds)
    for new, old in zip(to_catalog(out), cat, strict=True):
        assert new is not old
        n = (len(old.picks), len(old.origins), len(old.comments))
        new.picks.append(Pick())
        new.origins.append(new.origins[0].copy() if new.origins else None)
        new.comments.clear()
        assert (len(old.picks), len(old.origins), len(old.comments)) == n


def test_repeated_pick_ids_keep_the_event(synthetic, two):
    """An event with a repeated pick id is located from the first pick of
    the id, with the shared duplicate warning (before the migration the
    repeated pick was dropped by the location as a duplicate; the first
    event tables left the whole event out)."""
    ds = synthetic
    cat = two.copy()
    cat[0].picks.append(cat[0].picks[0].copy())
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out, res = with_arrays(nll.locate, cat, ds.inventory, ds.model, **KW)
    new_origin_times(out, res, [0, 1])
    assert any(isinstance(w.message, DataSkippedWarning) for w in record)
    clean = two.copy()
    assert hypocentre(out[0].preferred_origin()) == hypocentre(
        quiet_locate(clean, ds)[0].preferred_origin()
    )


def test_search_info_is_a_text_column(synthetic, two):
    """``search_info`` follows seis's text-column convention: a pyarrow
    string array, one entry per event."""
    import pyarrow as pa

    ds = synthetic
    _, res = with_arrays(quiet_locate, two, ds)
    info = res["search_info"]
    assert isinstance(info, pa.Array) and pa.types.is_large_string(info.type)
    assert len(info) == len(res["status"]) == 2
    text = pd.array(info, dtype="str")
    assert all(t.startswith("OCTREE nInitial") for t in text)
    assert info[0].as_py() == text[0] == info.to_pylist()[0]


@pytest.mark.parametrize("n_samples", [200, 0])
def test_search_info_is_in_metres(synthetic, two, n_samples):
    """The lengths of ``search_info`` are m and m³: the sides of the smallest
    cell are the search volume's over the first cells and a power of 2, and the
    integrals over the volume are those of a normal distribution with the
    location's own covariance and largest probability, to its shape."""
    grid = ([41, 41, 21], [-20000.0, -20000.0, 0.0], [1000.0] * 3)
    kw = dict(settings={"num_scatter": n_samples, "search_grid": grid})
    _, res = with_arrays(quiet_locate, two, synthetic, **kw)
    first = np.array([40000.0, 40000.0, 20000.0]) / nll.SETTINGS["init_num_cells"]
    for k, text in enumerate(res["search_info"].to_pylist()):
        fields = text.split()
        info = dict(zip(fields[1::2], fields[2::2], strict=True))
        smallest = np.array([float(v) for v in info["smallestNodeSide"].split("/")])
        halvings = np.log2(first / smallest)
        np.testing.assert_allclose(halvings, np.round(halvings[0]), atol=1e-6)
        integral = float(info["oct_tree_integral"])
        assert integral * res["prob_max"][k] == pytest.approx(1.0, rel=1e-5)
        normal = np.sqrt((2 * np.pi) ** 3 * np.linalg.det(res["covariance"][k]))
        assert 0.4 * normal < integral < 1.5 * normal
        assert ("scatter_volume" in info) == (n_samples > 0)
        if n_samples:
            assert float(info["scatter_volume"]) == pytest.approx(integral, rel=0.05)


def new_origin_times(out, res, positions) -> None:
    """Each result row's event (at ``positions`` of the catalog) holds the
    new origin of that row, and only those events are located."""
    assert len(res["origin_time"]) == len(positions)
    for k, pos in enumerate(positions):
        o = out[pos].preferred_origin()
        assert str(o.method_id).endswith("nonlinloc")
        assert o.time.timestamp == pytest.approx(res["origin_time"][k], abs=1e-6)


def test_results_reach_their_events(synthetic):
    """Each result reaches its event: with a pick and a preferred origin
    whose times count as missing (dated 2300 and 1500), and an event without
    usable picks."""
    from obspy import UTCDateTime
    from obspy.core.event import Origin

    ds = synthetic
    cat = to_catalog(ds.catalog[:3])
    cat[0].picks[0].time = UTCDateTime(2300, 1, 1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out, res = with_arrays(nll.locate, cat, ds.inventory, ds.model, **KW)
    assert any(isinstance(w.message, AdjustedWarning) for w in record)
    new_origin_times(out, res, [0, 1, 2])
    # an event without picks in the middle
    gap = Catalog([cat[1], Event(resource_id="smi:x/none"), cat[2]])
    out, res = with_arrays(quiet_locate, gap, ds)
    new_origin_times(out, res, [0, 2])
    assert out[1].preferred_origin() is None
    bad = cat[1].copy()
    old = Origin(time=UTCDateTime(1500, 1, 1), latitude=0.0, longitude=0.0)
    bad.origins.append(old)
    bad.preferred_origin_id = old.resource_id
    out, res = with_arrays(quiet_locate, Catalog([bad, cat[1], cat[2]]), ds)
    new_origin_times(out, res, [0, 1, 2])


def test_tables_without_an_events_table(synthetic, two):
    """Tables input, a mapping of tables too (one without an ``events``
    table included), locates every event."""
    ds = synthetic
    tables = T.to_tables(two)
    given = {name: getattr(tables, name) for name in ("picks", "origins", "arrivals")}
    for source in (tables, dict(given, events=tables.events), given):
        out = quiet_locate(source, ds)
        assert out.origins["method_id"].str.endswith("nonlinloc").sum() == 2


def test_preferred_origin_of_another_event(synthetic, two):
    """
    Picks without phase hints take the phases of the arrivals of their
    event's reference origin. A preferred origin id naming another event's
    origin is not the event's: its own last origin is the reference, so the
    event is located from it (before the migration ObsPy resolved the id to
    the other event's origin, the picks got no phase, and the event was
    skipped).
    """
    from obspy.core.event import Arrival

    ds = synthetic
    hinted = quiet_locate(two, ds)
    cat = two.copy()
    own = cat[0].origins[-1]
    for pick in cat[0].picks:
        own.arrivals.append(Arrival(pick_id=pick.resource_id, phase=pick.phase_hint))
        pick.phase_hint = None
    cat[0].preferred_origin_id = cat[1].origins[-1].resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("error", EventSkippedWarning)
        out = quiet_locate(cat, ds)
    new = [o for o in out[0].origins if str(o.method_id).endswith("nonlinloc")]
    assert len(new) == 1
    assert hypocentre(new[0]) == hypocentre(hinted[0].preferred_origin())


def test_repeated_ids_of_unused_objects_keep_the_event(synthetic, two):
    """Repeated origin or magnitude ids, which NonLinLoc does not read,
    leave the event located (core round 4 keeps the first of each)."""
    from obspy.core.event import Magnitude

    ds = synthetic
    cat = two.copy()
    mag = Magnitude(resource_id="smi:x/mag", mag=1.0)
    cat[0].magnitudes.extend([mag, mag.copy()])
    cat[1].origins.append(cat[1].origins[0])
    out, res = with_arrays(quiet_locate, cat, ds)
    new_origin_times(out, res, [0, 1])


def test_an_unreadable_unused_origin_keeps_the_event(synthetic, two):
    """NonLinLoc reads only picks (and arrival phases), so an event whose
    preferred origin cannot be read is still located."""
    from obspy import UTCDateTime
    from obspy.core.event import Origin

    ds = synthetic
    cat = two.copy()
    old = Origin(time=UTCDateTime(1500, 1, 1), latitude=0.0, longitude=0.0)
    cat[0].origins.append(old)
    cat[0].preferred_origin_id = old.resource_id
    out, res = with_arrays(quiet_locate, cat, ds)
    new_origin_times(out, res, [0, 1])


@pytest.mark.parametrize(
    "errors",
    [
        QuantityError(lower_uncertainty=-0.1, upper_uncertainty=0.3),
        QuantityError(lower_uncertainty=-0.1, upper_uncertainty=0.1),
    ],
)
def test_each_uncertainty_bound_is_checked(synthetic, two, errors):
    """A negative or infinite bound skips the pick even when the mean of
    the bounds would be valid (or 0, which means missing)."""
    ds = synthetic
    cat = two.copy()
    bad = cat[0].picks[0]
    bad.time_errors = errors
    with pytest.warns(PickSkippedWarning, match="infinite or negative"):
        out = nll.locate(cat, ds.inventory, ds.model, **KW)
    used = {str(a.pick_id) for a in out[0].preferred_origin().arrivals}
    assert str(bad.resource_id) not in used


def test_shared_pick_without_id(synthetic, two):
    """Arrivals of a Pick object without an id that two events share link
    to the id the Pick carries in each output event; the input's Pick keeps
    no id."""
    ds = synthetic
    cat = two.copy()
    shared = cat[0].picks[0]
    shared.resource_id = None
    cat[1].picks.append(shared)
    out = quiet_locate(cat, ds)
    assert shared.resource_id is None
    for event in out:
        ids = {str(p.resource_id) for p in event.picks}
        arrivals = event.preferred_origin().arrivals
        assert all(str(a.pick_id) in ids for a in arrivals)


def _corrections(cat) -> pd.DataFrame:
    """Network, station, phase and time correction of the preferred
    origins' arrivals."""
    tb = T.to_tables(cat)
    preferred = tb.origins.loc[tb.origins["preferred"], "resource_id"]
    arrivals = tb.arrivals[tb.arrivals["origin_id"].isin(preferred)]
    picks = tb.picks[["resource_id", "network", "station"]]
    return arrivals.merge(picks.rename(columns={"resource_id": "pick_id"}))[
        ["network", "station", "phase", "time_correction"]
    ]


def test_delays_by_station_code_as_hypoinverse(synthetic, two):
    """Delays named by station code or NET.STA reach every label of the
    station, as Hypoinverse's do; a grid label or an unknown station
    raises rather than being ignored (Green River B1)."""
    ds = synthetic
    code = two[0].picks[0].waveform_id.station_code
    net = two[0].picks[0].waveform_id.network_code
    by_code = quiet_locate(two, ds, delays=[(code, "P", 0.3)])
    rows = _corrections(by_code)
    delayed = rows[rows["time_correction"].notna()]
    assert len(delayed) > 0
    assert set(zip(delayed["station"], delayed["phase"], strict=True)) == {(code, "P")}
    assert (delayed["time_correction"] == 0.3).all()
    by_name = quiet_locate(two, ds, delays=[(f"{net}.{code}", "P", 0.3)])
    pd.testing.assert_frame_equal(_corrections(by_name), rows)
    plain = quiet_locate(two, ds)
    assert plain[0].preferred_origin().time != by_code[0].preferred_origin().time
    for key in (f"{net}_{code}_--", "NOPE", f"ZZ.{code}"):
        with pytest.raises(ValueError, match=f"not among the stations: {key}"):
            nll.locate(two, ds.inventory, ds.model, delays=[(key, "P", 0.3)], **KW)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("column", ["latitude", "longitude"])
def test_a_station_without_coordinates_is_left_out(synthetic, two, column, value):
    """It takes no part in centring or sizing the grids, with picks or
    without: the locations are those without the station."""
    ds = synthetic
    table = channel_table(ds.inventory)
    code = two[0].picks[0].waveform_id.station_code
    at = table["station"] == code
    masked = table.assign(**{column: table[column].mask(at, value)})
    unpicked = two.copy()
    for event in unpicked:
        event.picks = [p for p in event.picks if p.waveform_id.station_code != code]

    def locate(cat, stations, missing):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            out = nll.locate(cat, stations, ds.model, **KW)
        assert [w.category for w in record] == [MissingStationWarning] * missing
        origins = [e.preferred_origin() for e in out]
        return [(hypocentre(o), errors(o)) for o in origins]

    want = locate(two, table[~at], 1)
    assert locate(two, masked, 1) == want
    # The sampled errors follow the event's random stream, which its picks set.
    assert [h for h, _ in locate(unpicked, masked, 0)] == [h for h, _ in want]


@pytest.mark.parametrize("name", ["Pg", "Pb"])
def test_a_delay_of_p_is_for_every_name_of_p(synthetic, two, name):
    """Picks named ``Pg``, a phase id, or ``Pb``, which is none, have it too."""
    ds = synthetic
    code = two[0].picks[0].waveform_id.station_code
    tables = T.to_tables(two)
    hint = tables.picks["phase_hint"].replace("P", name)
    named = tables.replace(picks=tables.picks.assign(phase_hint=hint))
    want, got = (
        _corrections(quiet_locate(t, ds, delays=[(code, "P", 0.3)]))
        for t in (tables, named)
    )
    assert (want["time_correction"] == 0.3).any() and (got["phase"] == name).any()
    pd.testing.assert_series_equal(got["time_correction"], want["time_correction"])


def test_delays_are_checked_before_the_catalog_is_read(synthetic):
    ds = synthetic
    for delays, match in (
        # (as in Hypoinverse: no pick here has this name, and P is for all)
        ([("S000", "Pg", 0.1)], "the phase must be 'P' or 'S', not 'Pg'"),
        ([("S000", "p", 0.1)], "the phase must be 'P' or 'S', not 'p'"),
        ([("S000", "P")], "each entry is"),
        ([("S000", "P", math.inf)], "must be finite in size"),
        ([("S000", "P", 0.1), ("S000", "P", 0.2)], "given twice"),
    ):
        with pytest.raises(ValueError, match=match):
            nll.locate(Unreadable(), ds.inventory, ds.model, delays=delays)


def edges(hypocenter, expectation, deviation: float, status) -> dict:
    """What `_warn_edges` reads of a result."""
    return {
        "status": np.array(status),
        "hypocenter": np.array(hypocenter),
        "expectation": np.array(expectation),
        "covariance": np.tile(np.eye(3) * deviation**2, (len(status), 1, 1)),
    }


def test_a_place_at_a_side_of_the_search_warns():
    """One within half a spacing of a side or the bottom; at the top the
    origin's comment says so."""
    grid = ([5, 5, 5], [0.0, 0.0, -1000.0], [1000.0, 1000.0, 1000.0])
    best = [
        [2000.0, 4000.0, -900.0],  # top and north
        [100.0, 3900.0, 1000.0],  # west and north
        [2000.0, 2000.0, 1000.0],  # inside
        [2000.0, 2000.0, 3000.0],  # not located
    ]
    result = edges(best, np.full((4, 3), 1500.0), 1.0, [0, 0, 0, 1])
    ids = np.array(["a", "b", "c", "d"], dtype=object)
    with pytest.warns(SearchEdgeWarning) as got:
        core._warn_edges(ids, result, grid, core._SIDES)
    assert [str(w.message).rpartition(": ")[2] for w in got] == [
        "a (north), b (west, north)"
    ]


#: What the comment of an origin says of a depth that may be the search's top.
TOP = "the depth is not resolved: it may be at the top of the search"


@pytest.mark.parametrize("locate", [nll.locate, nll.legacy.locate])
def test_a_depth_at_the_top_of_the_search_has_a_comment(synthetic, locate):
    ds = synthetic
    depth = ds.truth.set_index("event_id")["depth"]
    depth = depth[[depth.idxmin(), depth.idxmax()]]
    top = depth.mean()  # one event is above it, one below
    assert depth.min() < top - 1500.0 and depth.max() > top + 1500.0
    grid = ((101, 101, 21), (-50000.0, -50000.0, top), (1000.0, 1000.0, 1000.0))
    two = T.to_tables(ds.catalog).select(depth.index)
    out = locate(two, ds.inventory, ds.model, settings={"search_grid": grid})
    origins = out.origins.query("preferred").set_index("event_id")
    said = {
        e: any(TOP in c for c in comments)
        for e, comments in origins["comments"].items()
    }
    assert said == (depth < top).to_dict()
    assert origins.loc[depth.idxmin(), "depth"] < top + 500.0


def test_a_resolved_depth_near_the_top_has_no_comment(synthetic):
    """Whatever the spacing of the search grid: the depth's own uncertainty
    says whether it may be at the top."""
    ds = synthetic
    one = T.to_tables(ds.catalog).select(ds.truth["event_id"][:1])
    depth = ds.truth["depth"][0]
    said = []
    for above in (900.0, -900.0):
        for n in (2, 21):
            grid = ((n,) * 3, (-50000.0, -50000.0, depth - above))
            grid += ((100000.0 / (n - 1),) * 2 + (20000.0 / (n - 1),),)
            out = nll.locate(
                one.replace(picks=one.picks.assign(uncertainty=0.02)),
                ds.inventory,
                ds.model,
                model_uncertainty=(0.0, 0.03, 0.03),
                settings={"search_grid": grid},
            )
            o = out.origins.query("preferred").iloc[0]
            said.append((above, TOP in o["comments"][0]))
            assert above < 0.0 or o["depth_uncertainty"] < 500.0
    assert said == [(900.0, False)] * 2 + [(-900.0, True)] * 2


def test_a_distance_limit_without_a_station_is_named(synthetic, two):
    """One in km, by a slip; and an event whose own stations are all too far."""
    table = channel_table(synthetic.inventory)
    middle = table["latitude"].mean(), table["longitude"].mean()
    away = {
        code: gps2dist_azimuth(*middle, lat, lon)[0]
        for code, lat, lon in zip(
            table["station"], table["latitude"], table["longitude"], strict=True
        )
    }
    limit = round(np.median(list(away.values())))
    search = {
        "projection": "TRANS_MERC WGS-84 {} {} 0.0".format(*middle),
        "search_grid": ((61, 61, 31), (-3e4, -3e4, -1e3), (1e3, 1e3, 1e3)),
    }
    tables = T.to_tables(two)
    far = tables.picks["station"].map(away) > limit
    second = tables.picks["event_id"] == tables.events["event_id"][1]
    tables = tables.replace(picks=tables.picks[far | second])

    def says(**limits):
        out = quiet_locate(tables, synthetic, settings=search | limits)
        return list(T.to_tables(out).events["comments"])

    named = "NonLinLoc: not located (no station within max_dist_sta_grid={:g} m)"
    assert says() == [(), ()]
    assert says(max_dist_sta_grid=limit) == [(named.format(limit),), ()]
    assert says(max_dist_sta_grid=limit / 1e3) == [(named.format(limit / 1e3),)] * 2


def test_the_comment_is_the_newest_runs(synthetic, two):
    """One comment of an event that is not located, however often, none once it
    is, and the others stay; for every kind of catalog."""
    ds = synthetic
    failed = "NonLinLoc: not located (fewer than min_picks picks)"
    tables = T.to_tables(two)
    tables = tables.replace(
        events=tables.events.assign(comments=[("mine", "NonLinLoc: fine"), ()])
    )
    for kind in (tables, T.to_catalog(tables), T.to_pydantic(tables)):

        def texts(cat):
            return [list(c) for c in T.to_tables(cat).events["comments"]]

        once = quiet_locate(kind, ds, min_picks=100)
        twice = quiet_locate(once, ds, min_picks=100)
        for out in (once, twice):
            assert texts(out) == [["mine", "NonLinLoc: fine", failed], [failed]]
        assert texts(quiet_locate(twice, ds)) == [["mine", "NonLinLoc: fine"], []]
        assert texts(once) == texts(twice)  # (the input of the second is as it was)
    # an event without usable picks says so in the same words, also alone
    bare = Catalog([Event(resource_id="smi:x/bare")])
    for _ in range(2):
        bare = quiet_locate(bare, ds)
        said = "NonLinLoc: not located (no usable picks)"
        assert [c.text for c in bare[0].comments] == [said]


def test_probability_at_a_side_of_the_search_grid_warns():
    """An expectation within a standard deviation of a side or the bottom:
    the grid cuts the probability off, as for a location on an edge. Near the
    top there is no more to search."""
    grid = ([11, 11, 11], [0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0])
    mean = [
        [1900.0, 5000.0, 9000.0],  # west and bottom
        [5000.0, 5000.0, 1000.0],  # near the top
        [2100.0, 5000.0, 5000.0],  # over a deviation from the west
        [1900.0, 5000.0, 5000.0],  # not located
    ]
    result = edges(np.full((4, 3), 5000.0), mean, 2000.0, [0, 0, 0, 1])
    ids = np.array(["a", "b", "c", "d"], dtype=object)
    with pytest.warns(SearchEdgeWarning, match=r"enlarge .*: a \(west, bottom\)$"):
        core._warn_edges(ids, result, grid, core._SIDES)


def shifted(data, east: float, depth: float = 0.0):
    """``data``'s catalog with its picks as of events ``east`` m to the east
    and ``depth`` m deeper."""
    model, inv = data.model, channel_table(data.inventory).drop_duplicates("station")
    per_degree = 111190.0 * math.cos(math.radians(40.0))
    picks = data.catalog.picks
    at = data.truth.set_index("event_id").loc[picks["event_id"]]
    sta = inv.set_index("station").loc[picks["station"]]
    distance = np.hypot(
        (at["longitude"].to_numpy() - sta["longitude"].to_numpy()) * per_degree + east,
        (at["latitude"].to_numpy() - sta["latitude"].to_numpy()) * 111190.0,
    )
    seconds = [
        first_arrival(model, z, d, phase)[0]
        for z, d, phase in zip(
            at["depth"] + depth, distance, picks["phase_hint"], strict=True
        )
    ]
    time = at["time"].to_numpy() + pd.to_timedelta(seconds, unit="s").to_numpy()
    return data.catalog.replace(picks=picks.assign(time=time))


def messages(data, catalog, **kw) -> dict:
    """The warnings of a location, by class."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nll.locate(catalog, data.inventory, data.model, **KW, **kw)
    return {w.category: str(w.message) for w in caught}


@pytest.fixture(scope="module")
def tables():
    return make_synthetic(n_events=6, seed=5)


def test_events_beyond_a_side_name_it_and_what_to_give(tables):
    """NLLoc rejects an event whose best point is at a side or the bottom:
    the warning names the side."""
    near = shifted(tables, 75000.0)  # just outside the grid
    said = messages(tables, near)[LocationFailedWarning]
    assert "its best point is at a side of the search volume (east" in said
    assert messages(tables, near, margin=80000.0) == {}
    deep = shifted(tables, 0.0, 50000.0)
    assert "(bottom)" in messages(tables, deep)[LocationFailedWarning]


@pytest.mark.parametrize(
    "rotation, east", [(0, "east"), (5, "east"), (90, "low y"), (180, "low x")]
)
def test_the_sides_of_a_turned_grid_are_those_of_its_axes(tables, rotation, east):
    """The x axis of a turned frame does not point east."""
    grid = ([21, 21, 11], [-10000.0, -10000.0, 0.0], [1000.0] * 3)
    said = messages(
        tables,
        shifted(tables, 40000.0),
        settings={
            "search_grid": grid,
            "projection": f"SIMPLE 40 -120 {rotation}",
        },
    )[LocationFailedWarning]
    assert f"({east})" in said


def test_locations_that_fit_badly_warn():
    """An event outside the search grid can get a place inside it, and its RMS
    gives it away. Good data give no warning."""
    data = make_synthetic(n_events=6, n_stations=8, seed=5)
    far = shifted(data, 90000.0)
    said = messages(data, far)[PoorFitWarning]
    assert "an RMS residual over 3 times the pick and model errors" in said
    assert messages(data, far, margin=100000.0) == {}
    assert messages(data, data.catalog) == {}


def test_noisy_picks_fit_within_their_errors():
    data = make_synthetic(n_events=20, pick_noise=0.05, seed=6)
    assert messages(data, data.catalog) == {}


def test_label_delays_cover_the_picked_labels_only():
    from seis.locate.nonlinloc._catalog import label_delays

    channels = pd.DataFrame(
        {
            "network": ["XX", "XX", "XX"],
            "station": ["A", "A", "B"],
            "location": ["", "00", ""],
        }
    )
    delays = {("A", "P"): 0.2, ("B", "S"): 0.4}
    # B has no picks; both labels of A do
    assert label_delays(delays, channels, ["XX_A_--", "XX_A_00", "XX_A_--"]) == [
        ("XX_A_--", "P", 0.2),
        ("XX_A_00", "P", 0.2),
    ]
