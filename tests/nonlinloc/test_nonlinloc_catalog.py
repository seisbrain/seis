"""
The catalog API on the shared event tables (``aseis.core``): input and
output kinds, ``inplace``, pick uncertainties, shared warnings, events and
picks without ids. Each deliberate change of the migration onto the shared
core (``crates/aseis-nonlinloc/PORTING.md``) has a test here.
"""

from __future__ import annotations

import math
import warnings

import pandas as pd
import pytest
from obsplus.events import schema
from obspy import Catalog
from obspy.core.event import Event, Pick, QuantityError
from shared import Unreadable

from aseis import nonlinloc as nll
from aseis.core import tables as T
from aseis.core import warnings as aw

#: Fast location parameters; every test compares runs with equal ones.
KW = dict(search_spacing=2.0, grid_spacing=1.0)


@pytest.fixture(scope="module")
def two(synthetic):
    """Two events of the synthetic dataset (deep copies)."""
    return Catalog([e.copy() for e in synthetic.catalog[:2]])


def quiet_locate(cat, ds, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", nll.NonLinLocWarning)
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


@pytest.mark.parametrize(
    "errors",
    [
        QuantityError(uncertainty=math.inf),
        QuantityError(uncertainty=-0.1),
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
    the migration it silently took ``pick_uncertainty``).
    """
    ds = synthetic
    cat = two.copy()
    bad = cat[0].picks[0]
    bad.time_errors = errors
    with pytest.warns(
        nll.PickSkippedWarning, match="infinite or negative time uncertainty"
    ) as record:
        out = nll.locate(cat, ds.inventory, ds.model, **KW)
    assert str(bad.resource_id) in str(record[0].message)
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
    ``output`` is the input's kind by default; ObsPy, pydantic and tables
    give the same origins.
    """
    ds = synthetic
    obspy_out = quiet_locate(two, ds)
    tables = T.to_tables(two)
    pyd = T.from_tables(tables, "pydantic")
    from_pyd = quiet_locate(pyd, ds)
    from_tables = quiet_locate(tables, ds)
    assert isinstance(obspy_out, Catalog)
    assert isinstance(from_pyd, schema.Catalog)
    assert isinstance(from_tables, T.EventTables)
    as_tables = quiet_locate(two, ds, output="tables")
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
        a = getattr(from_tables, name).drop(
            columns=["resource_id", "origin_id", "creation_time"], errors="ignore"
        )
        b = getattr(as_tables, name).drop(
            columns=["resource_id", "origin_id", "creation_time"], errors="ignore"
        )
        pd.testing.assert_frame_equal(a, b)
    obspy_from_tables = quiet_locate(tables, ds, output="obspy")
    assert [hypocentre(e.preferred_origin()) for e in obspy_from_tables] == [
        hypocentre(e.preferred_origin()) for e in obspy_out
    ]


def test_inplace(synthetic, two):
    """``inplace`` adds the origins to the input; it needs output of the
    input's kind, checked before any work."""
    ds = synthetic
    cat = two.copy()
    n = [len(e.origins) for e in cat]
    same = quiet_locate(cat, ds, inplace=True)
    assert same is cat
    assert [len(e.origins) for e in cat] == [k + 1 for k in n]
    with pytest.raises(ValueError, match="inplace=True modifies the input"):
        nll.locate(cat, ds.inventory, ds.model, output="tables", inplace=True)
    # before any work: the catalog is not read
    with pytest.raises(ValueError, match="inplace=True modifies the input"):
        nll.locate(
            Unreadable(),
            ds.inventory,
            ds.model,
            output="tables",
            inplace=True,
        )


def test_parameters_fail_before_the_catalog_is_read(synthetic):
    """Parameter and output errors come before the catalog is read (the
    sentinel itself fails when read)."""
    ds = synthetic
    cat = Unreadable()
    with pytest.raises(AssertionError, match="was read"):
        nll.locate(cat, ds.inventory, ds.model, **KW)
    for kwargs in (
        {"pick_uncertainty": math.inf},
        {"pick_uncertainty": -1.0},
        {"sigma_time": -1.0},
        {"output": "xml"},
        {"solver": "nope"},
        {"projection": "TRANS NONSENSE"},
    ):
        with pytest.raises(ValueError):
            nll.locate(cat, ds.inventory, ds.model, **kwargs)
    with pytest.raises(ValueError, match="velocity_model or grids"):
        nll.locate(cat, ds.inventory)


def test_events_and_picks_without_ids(synthetic, two):
    """
    An event without a resource id gets the content id of the event tables
    (its random stream follows its content, not its position; before the
    migration every such event shared the stream of ``"None"``), and
    arrivals of picks without ids link to the ids the tables gave them.
    """
    ds = synthetic
    cat = two.copy()
    cat[0].resource_id = None
    for pick in cat[1].picks:
        pick.resource_id = None
    out = quiet_locate(cat, ds)
    assert str(out[0].resource_id).startswith("smi:local/aseis/event/")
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
    # the stream is that of the content id, not that of "None" (which every
    # event without an id used before the migration)
    named = cat[0].copy()
    named.resource_id = "None"
    on_none = quiet_locate(Catalog([named]), ds)[0].preferred_origin()
    assert hypocentre(on_none) == hypocentre(out[0].preferred_origin())
    assert errors(on_none) != errors(out[0].preferred_origin())


def test_shared_warning_kinds(synthetic, two):
    """
    Duplicates dropped by the location and picks without station
    coordinates raise NonLinLoc warnings that the shared kinds catch.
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
    assert "smi:x/dup" in kinds[nll.DuplicatePickWarning]
    assert issubclass(nll.DuplicatePickWarning, aw.DuplicatePickWarning)
    assert "ZZ." in kinds[nll.MissingStationWarning]
    assert issubclass(nll.MissingStationWarning, aw.MissingStationWarning)
    assert nll.PickSkippedWarning not in kinds
    # both are skipped picks: filters on PickSkippedWarning (NonLinLoc's or
    # the shared one) still catch them
    for kind in (nll.DuplicatePickWarning, nll.MissingStationWarning):
        assert issubclass(kind, nll.PickSkippedWarning)
        assert issubclass(kind, aw.PickSkippedWarning)


def test_defaults_are_read_only():
    """DEFAULTS is a frozen dict, nested values included, and shares no
    mutable state with the bindings' defaults."""
    from aseis._aseis import nonlinloc as _nll

    assert isinstance(nll.DEFAULTS, dict)
    with pytest.raises(TypeError):
        nll.DEFAULTS["pick_uncertainty"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        nll.LIMITS["max_grid_nodes"] = 1  # type: ignore[index]
    assert "limits" not in nll.DEFAULTS
    phase_ids = nll.DEFAULTS["phase_ids"]
    assert isinstance(phase_ids, tuple)
    assert all(isinstance(codes, tuple) for _, codes in phase_ids)
    with pytest.raises(AttributeError):
        phase_ids.clear()  # type: ignore[attr-defined]
    for name in ("delays", "exclude", "qual2err"):
        assert not isinstance(nll.DEFAULTS[name], list), name
    # changing the bindings' (mutable) dict does not reach DEFAULTS
    raw = _nll.DEFAULTS["phase_ids"]
    before = nll.DEFAULTS["phase_ids"]
    raw.append(("X", ["X"]))
    try:
        assert nll.DEFAULTS["phase_ids"] == before
    finally:
        raw.pop()
    assert dict(nll.DEFAULTS)["pick_uncertainty"] == 0.05


def test_results_do_not_share_containers_with_the_input(synthetic, two):
    """Changing the lists of a result's events leaves the input unchanged,
    for located events and for events left as they were."""
    ds = synthetic
    cat = two.copy()
    cat.append(Event(resource_id="smi:x/empty"))
    out = quiet_locate(cat, ds)
    for new, old in zip(out, cat, strict=True):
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
        out, res = nll.locate(cat, ds.inventory, ds.model, return_arrays=True, **KW)
    assert res["event_index"].tolist() == [0, 1]
    assert any(isinstance(w.message, aw.DuplicateWarning) for w in record)
    clean = two.copy()
    assert hypocentre(out[0].preferred_origin()) == hypocentre(
        quiet_locate(clean, ds)[0].preferred_origin()
    )


def test_search_info_is_a_text_column(synthetic, two):
    """``search_info`` follows aseis's text-column convention: a pyarrow
    string array, one entry per event."""
    import pyarrow as pa

    ds = synthetic
    _, res = quiet_locate(two, ds, return_arrays=True)
    info = res["search_info"]
    assert isinstance(info, pa.Array) and pa.types.is_large_string(info.type)
    assert len(info) == len(res["status"]) == 2
    text = pd.array(info, dtype="str")
    assert all(t.startswith("OCTREE nInitial") for t in text)
    assert info[0].as_py() == text[0] == info.to_pylist()[0]


def new_origin_times(out, res) -> None:
    """Each result row's event (``event_index``, a catalog position) holds
    the new origin of that row."""
    for k, pos in enumerate(res["event_index"]):
        o = out[int(pos)].preferred_origin()
        assert str(o.method_id).endswith("nonlinloc")
        assert o.time.timestamp == pytest.approx(res["origin_time"][k], abs=1e-6)


def test_event_index_is_the_catalog_position(synthetic):
    """``event_index`` gives catalog positions: with a pick the tables leave
    out (dated 2300), an event without usable picks, and an event the
    tables leave out (its preferred origin dated 1500)."""
    from obspy import UTCDateTime
    from obspy.core.event import Origin

    ds = synthetic
    cat = Catalog([e.copy() for e in ds.catalog[:3]])
    cat[0].picks[0].time = UTCDateTime(2300, 1, 1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out, res = nll.locate(cat, ds.inventory, ds.model, return_arrays=True, **KW)
    assert any(isinstance(w.message, aw.TimeOutOfRangeWarning) for w in record)
    assert res["event_index"].tolist() == [0, 1, 2]
    new_origin_times(out, res)
    # an event without picks in the middle
    gap = Catalog([cat[1], Event(resource_id="smi:x/none"), cat[2]])
    out, res = quiet_locate(gap, ds, return_arrays=True)
    assert res["event_index"].tolist() == [0, 2]
    new_origin_times(out, res)
    # an event whose reference origin is out of range: only that origin is
    # left out of the tables, and the event is located
    bad = cat[1].copy()
    old = Origin(time=UTCDateTime(1500, 1, 1), latitude=0.0, longitude=0.0)
    bad.origins.append(old)
    bad.preferred_origin_id = old.resource_id
    out, res = quiet_locate(Catalog([bad, cat[1], cat[2]]), ds, return_arrays=True)
    assert res["event_index"].tolist() == [0, 1, 2]
    new_origin_times(out, res)


def test_event_index_of_tables(synthetic, two):
    """For tables input, a mapping of tables too, ``event_index`` is the row
    of the events table of the normalized tables (a mapping without an
    ``events`` table included)."""
    ds = synthetic
    tables = T.to_tables(two)
    given = {name: getattr(tables, name) for name in ("picks", "origins", "arrivals")}
    for source in (tables, dict(given, events=tables.events), given):
        _, res = quiet_locate(source, ds, return_arrays=True)
        assert res["event_index"].tolist() == [0, 1]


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
        warnings.simplefilter("error", nll.EventSkippedWarning)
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
    out, res = quiet_locate(cat, ds, return_arrays=True)
    assert res["event_index"].tolist() == [0, 1]
    new_origin_times(out, res)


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
    _, res = quiet_locate(cat, ds, return_arrays=True)
    assert res["event_index"].tolist() == [0, 1]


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
    with pytest.warns(nll.PickSkippedWarning, match="infinite or negative"):
        out = nll.locate(cat, ds.inventory, ds.model, **KW)
    used = {str(a.pick_id) for a in out[0].preferred_origin().arrivals}
    assert str(bad.resource_id) not in used


def test_shared_pick_without_id_inplace(synthetic, two):
    """With ``inplace``, arrivals of a Pick object without an id that two
    events share link to the id the Pick carries in each event."""
    ds = synthetic
    cat = two.copy()
    shared = cat[0].picks[0]
    shared.resource_id = None
    cat[1].picks.append(shared)
    quiet_locate(cat, ds, inplace=True)
    for event in cat:
        ids = {str(p.resource_id) for p in event.picks}
        arrivals = event.preferred_origin().arrivals
        assert all(str(a.pick_id) in ids for a in arrivals)
