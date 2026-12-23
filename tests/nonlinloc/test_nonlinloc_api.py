"""The ObsPy-level API of :mod:`seis.locate.nonlinloc` against synthetic truth."""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from nll_helpers import (
    MODEL,
    PROJECTION,
    SEARCH,
    epicentral_m,
    pick_arrays,
    small_grids,
    stations,
    with_arrays,
)
from obspy import Catalog, UTCDateTime
from obspy.core.event import (
    Event,
    Pick,
    QuantityError,
    ResourceIdentifier,
    WaveformStreamID,
)
from obspy.geodetics import gps2dist_azimuth
from seis._seis import nonlinloc as _nll
from shared import Unreadable, assert_mapped, by_station, make_synthetic

from seis import examples
from seis.core import grid as G
from seis.core import tables as T
from seis.core import to_catalog
from seis.core._params import Defaults
from seis.core.proj import Projection, as_projection
from seis.core.stations import StationLookup, channel_table
from seis.core.velocity import layered_model
from seis.locate import nonlinloc as nll
from seis.locate.nonlinloc._catalog import grid_stations
from seis.locate.nonlinloc.core import _search_grid
from seis.warnings import (
    AdjustedWarning,
    DuplicatePickWarning,
    EventSkippedWarning,
    FitFailedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    SeisWarning,
)


@pytest.fixture(scope="module")
def located(synthetic):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return with_arrays(
            nll.locate, synthetic.catalog, synthetic.inventory, synthetic.model
        )


def test_locations_recover_the_truth(synthetic, located):
    """Exact picks of a 1D model (ray-traced in ``seis.test``): the
    maximum-likelihood point is within 100 m of the truth horizontally,
    200 m in depth and 0.03 s in time (500 m grid nodes, oct-tree cells
    down to 10 m)."""
    cat, res = located
    assert len(res["status"]) == len(cat) == 6
    for row, (event, truth) in enumerate(
        zip(cat, synthetic.truth.itertuples(index=False), strict=True)
    ):
        o = event.preferred_origin()
        assert o is not event.origins[0]
        assert (
            epicentral_m(o.latitude, o.longitude, truth.latitude, truth.longitude)
            < 100.0
        )
        assert abs(o.depth - truth.depth) < 200.0
        assert abs(o.time - UTCDateTime(truth.time)) < 0.03
        # the truth lies within 3 standard deviations
        assert abs(o.depth - truth.depth) < 3 * o.depth_errors.uncertainty
        assert o.latitude_errors.uncertainty > 0 and o.longitude_errors.uncertainty > 0
        q = o.quality
        assert q.used_phase_count == q.associated_phase_count == 32
        assert q.used_station_count == q.associated_station_count == 16
        assert 0 < q.standard_error < 0.05
        assert (
            0 < q.azimuthal_gap < 180 and q.secondary_azimuthal_gap >= q.azimuthal_gap
        )
        assert 0 < q.minimum_distance <= q.median_distance <= q.maximum_distance < 1
        u = o.origin_uncertainty
        e = u.confidence_ellipsoid
        assert u.confidence_level == 68.27
        assert (
            e.semi_minor_axis_length
            <= e.semi_intermediate_axis_length
            <= e.semi_major_axis_length
        )
        assert 100 < e.semi_major_axis_length < 3000  # m
        assert 0 <= u.azimuth_max_horizontal_uncertainty < 180
        assert u.min_horizontal_uncertainty <= u.max_horizontal_uncertainty
        assert "Vp/Vs" in o.comments[0].text and "OCTREE" in o.comments[0].text
        picks = {str(p.resource_id): p for p in event.picks}
        assert len(o.arrivals) == 32
        for a in o.arrivals:
            p = picks[str(a.pick_id)]
            assert a.phase == p.phase_hint
            assert abs(a.time_residual) < 0.1
            assert a.time_weight > 0
            assert 0 <= a.azimuth < 360 and 0 <= a.takeoff_angle <= 180
            assert 0 < a.distance < 1
        # The Vp/Vs estimate of exact picks is the model's.
        assert res["vp_vs"][row] == pytest.approx(1.75, rel=0.01)


def test_catalog_is_not_modified(synthetic, located):
    assert all(len(e.origins) == 1 for e in synthetic.catalog)
    assert all(len(e.origins) == 2 for e in located[0])


def test_arrival_takeoff_angles_and_azimuths(synthetic, located):
    """Arrival azimuths (clockwise from north, source to station) match the
    geodesic ones; take-off angles (from the downward vertical) match ray
    tracing in the 1D model at the located hypocenter: median within 1
    degree, 90% within 5 (rays near the head-wave crossover differ more:
    the grid angles come from travel-time gradients)."""
    from seis.core.traveltime import first_arrival

    cat, _ = located
    inv = {s.code: s for s in synthetic.inventory[0]}
    diffs = []
    for event in cat:
        o = event.preferred_origin()
        picks = {str(p.resource_id): p for p in event.picks}
        for a in o.arrivals:
            p = picks[str(a.pick_id)]
            sta = inv[p.waveform_id.station_code]
            dist, az, _ = gps2dist_azimuth(
                o.latitude, o.longitude, sta.latitude, sta.longitude
            )
            assert abs((a.azimuth - az + 180) % 360 - 180) < 0.5
            _, takeoff = first_arrival(synthetic.model, o.depth, dist, p.phase_hint)
            assert math.isfinite(takeoff) and math.isfinite(a.takeoff_angle)
            diffs.append(abs(a.takeoff_angle - takeoff))
    diffs = np.array(diffs)
    assert len(diffs) == 192
    assert np.median(diffs) < 1.0 and np.mean(diffs < 5.0) > 0.9, np.percentile(
        diffs, [50, 90, 100]
    )


def test_arrivals_keep_the_ray_azimuth(located):
    """The ray's take-off azimuth (``arrival_ray_azimuth``) is kept as
    seis's own ``takeoff_azimuth`` (ObsPy ``extra``), next to QuakeML's
    station ``azimuth``; HASH prefers it."""
    cat, res = located
    used = res["arrival_ignored"] == 0
    rays = np.sort(res["arrival_ray_azimuth"][used])
    got = np.sort(
        [
            a.extra.takeoff_azimuth.value
            for e in cat
            for a in e.preferred_origin().arrivals
        ]
    )
    np.testing.assert_array_equal(got, rays)
    t = T.to_tables(cat)
    assert t.arrivals["takeoff_azimuth"].notna().any()


def test_stream_does_not_depend_on_ids(synthetic):
    """Random event ids (as ObsPy and associators make) leave the random
    stream, and so the scatter-based errors, as they were."""
    cat = synthetic.catalog[:2]
    renamed = cat.copy()
    for event in renamed:
        event.resource_id = ResourceIdentifier()
    args = (synthetic.inventory, synthetic.model)
    kw = dict(n_samples=40)
    a, b = nll.locate(cat, *args, **kw), nll.locate(renamed, *args, **kw)
    for x, y in zip(a, b, strict=True):
        assert x.resource_id != y.resource_id
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert ox.origin_uncertainty == oy.origin_uncertainty
        assert ox.depth_errors.uncertainty == oy.depth_errors.uncertainty


def test_same_event_alone_or_in_a_catalog_gives_the_same_scatter():
    """Locating an event alone or with others (same search grid) gives the
    same scatter samples: its stream is its own, not its position."""
    grids = small_grids()
    arrays = pick_arrays(
        grids, [(1000.0, 2000.0, 6000.0), (-3000.0, 1000.0, 9000.0)], [100.0, 300.0]
    )
    stream = np.array([12345, -678])
    kw = dict(n_samples=40, keep_scatter=True, octree=(6, 6, 3, 50.0, 2000, True))
    both = nll.locate_arrays(
        **arrays, grids=grids, search_grid=SEARCH, random_stream=stream, **kw
    )
    n0 = arrays["offsets"][1]
    alone = nll.locate_arrays(
        station=arrays["station"][n0:],
        phase=arrays["phase"][n0:],
        time=arrays["time"][n0:],
        error=arrays["error"][n0:],
        offsets=np.array([0, len(arrays["station"]) - n0]),
        grids=grids,
        search_grid=SEARCH,
        random_stream=stream[1:],
        **kw,
    )
    np.testing.assert_array_equal(
        both["scatter"][both["scatter_event"] == 1], alone["scatter"]
    )
    np.testing.assert_array_equal(both["hypocenter"][1], alone["hypocenter"][0])


def test_catalog_events_alone_or_together(synthetic, located):
    """locate gives each event the same origin alone as in the catalog: the
    search volume does not depend on the other events (their epicentres,
    depths or picked stations)."""
    ds = synthetic
    batch, _ = located
    cat = to_catalog(ds.catalog)
    # a deep event with a far-off starting origin in the same call
    other = cat[0].copy()
    other.resource_id = "smi:x/other"
    other.origins[0].depth = 35000.0
    other.origins[0].latitude += 0.5
    for event in [cat[2], cat[4]]:
        for extra in ([], [other]):
            out = nll.locate(Catalog([event, *extra]), ds.inventory, ds.model)
            a = out[0].preferred_origin()
            b = batch[cat.events.index(event)].preferred_origin()
            for key in ("time", "latitude", "longitude", "depth"):
                assert a[key] == b[key], key
            assert a.depth_errors.uncertainty == b.depth_errors.uncertainty
            assert [x.time_residual for x in a.arrivals] == [
                x.time_residual for x in b.arrivals
            ]


def test_default_grids_ignore_which_stations_are_picked():
    """The default grids' top and reach come from all stations: an event
    picked only at sea-level stations gets the same origin whether or not
    another event of the call has picks at an elevated station."""
    ds = make_synthetic(n_events=2, n_stations=8, station_radius=5000.0, seed=5)
    high = ds.inventory[0][0]
    high.elevation = 300.0
    for cha in high.channels:
        cha.elevation = 300.0
    # a fast layer above sea level that only grids reaching -2 km contain
    model = layered_model(
        depth=np.array([-2000.0, -1000.0, 4000.0]),
        vp=np.array([10000.0, 2000.0, 6000.0]),
        vs=np.array([6000.0, 1000.0, 3400.0]),
    )
    low = to_catalog(ds.catalog[0])
    low.picks = [p for p in low.picks if p.waveform_id.station_code != high.code]
    kw = dict(grid_spacing=1000.0, search_spacing=250.0)
    alone = nll.locate(Catalog([low]), ds.inventory, model, **kw)
    both = nll.locate(Catalog([low, ds.catalog[1]]), ds.inventory, model, **kw)
    a, b = alone[0].preferred_origin(), both[0].preferred_origin()
    for key in ("time", "latitude", "longitude", "depth"):
        assert a[key] == b[key], key


def test_grid_labels_are_those_of_the_receivers(synthetic):
    """Picks of location 00 at a station-level inventory (no location) use
    the station's grids, labelled ``XX_STA_--``, and keep their own codes
    (finding 15: the grids were asked for ``XX_STA_00``)."""
    cat = to_catalog(synthetic.catalog[:1])
    for pick in cat[0].picks:
        pick.waveform_id.location_code = "00"
    table = channel_table(synthetic.inventory)
    stations = table.drop_duplicates(["network", "station"])[
        ["network", "station", "latitude", "longitude", "elevation"]
    ]
    kw = dict(grid_spacing=1000.0, search_spacing=2000.0)
    got = nll.locate(cat, stations, synthetic.model, **kw)
    want = nll.locate(synthetic.catalog[:1], synthetic.inventory, synthetic.model, **kw)
    a, b = got[0].preferred_origin(), want[0].preferred_origin()
    for key in ("time", "latitude", "longitude", "depth"):
        assert a[key] == b[key], key
    assert {p.waveform_id.location_code for p in got[0].picks} == {"00"}
    # labels follow the receivers: the grids of the label a pick resolves to
    picks = T.to_tables(cat).picks.assign(event=0)

    lookup = StationLookup(stations)
    picks["receiver"] = lookup.resolve(picks, picks["time"])
    grid_table = grid_stations(lookup.channels, picks)
    assert set(picks["label"]) <= {
        G.station_label(n, s, loc)
        for n, s, loc in zip(
            grid_table["network"],
            grid_table["station"],
            grid_table["location"],
            strict=True,
        )
    }
    assert picks["label"].str.endswith("_--").all()


def test_label_with_receivers_at_two_positions_warns(synthetic):
    """Picks of one label resolved to two epochs at different positions:
    one grid per label, the first pick's position, with a warning."""
    table = channel_table(synthetic.inventory)
    t0 = synthetic.catalog[0].preferred_origin().time
    split = pd.Timestamp((t0 + 3600).datetime)
    stations = pd.concat(
        [
            table.assign(end_date=split),
            table.assign(start_date=split, latitude=table["latitude"] + 0.01),
        ],
        ignore_index=True,
    )
    cat = to_catalog(synthetic.catalog[:1])
    later = cat[0].copy()
    for pick in later.picks:
        pick.time += 7200
    for origin in later.origins:
        origin.time += 7200
    cat.append(later)
    kw = dict(grid_spacing=1000.0, search_spacing=2000.0)
    with pytest.warns(AdjustedWarning, match="one position per grid label"):
        nll.locate(cat, stations, synthetic.model, **kw)


def test_default_grids_ignore_which_epochs_are_picked():
    """A station that moved (its earlier epoch 0.5 degree away): an event
    not picked there gets the same origin alone or with an event picked
    there, as the grids and the search are sized from every epoch."""
    ds = make_synthetic(n_events=2, n_stations=8, station_radius=5.0, seed=5)
    table = channel_table(ds.inventory)
    moved = table["station"] == table["station"].iloc[0]
    split = pd.Timestamp("2000-01-01")
    stations = pd.concat(
        [
            table[moved].assign(latitude=table["latitude"] + 0.5, end_date=split),
            table.assign(start_date=np.where(moved, split, pd.NaT)),
        ],
        ignore_index=True,
    )
    low = to_catalog(ds.catalog[0])
    low.picks = [
        p for p in low.picks if p.waveform_id.station_code != table["station"].iloc[0]
    ]
    kw = dict(grid_spacing=1000.0, search_spacing=250.0)
    alone = nll.locate(Catalog([low]), stations, ds.model, **kw)
    both = nll.locate(Catalog([low, ds.catalog[1]]), stations, ds.model, **kw)
    a, b = alone[0].preferred_origin(), both[0].preferred_origin()
    for key in ("time", "latitude", "longitude", "depth"):
        assert a[key] == b[key], key


def test_grids_count_each_receiver_once(synthetic):
    """The grids and the search are centred on the distinct receivers: a
    station listing more channels (here 5 more at its position), or the
    channels in another order, gives the same origin."""
    table = channel_table(synthetic.inventory)
    extra = pd.concat([table.iloc[[0]]] * 5, ignore_index=True)
    extra["channel"] = [f"HH{i}" for i in range(5)]
    more = pd.concat([table, extra], ignore_index=True)
    kw = dict(grid_spacing=1000.0, search_spacing=2000.0)
    cat = synthetic.catalog[:1]
    want = nll.locate(cat, table, synthetic.model, **kw)[0].preferred_origin()
    for given in (more, table.iloc[::-1]):
        got = nll.locate(cat, given, synthetic.model, **kw)[0].preferred_origin()
        for key in ("time", "latitude", "longitude", "depth"):
            assert got[key] == want[key], key


def test_grids_do_without_a_station_that_has_no_place(synthetic):
    table = channel_table(synthetic.inventory)
    lost = table["station"] == table["station"].iloc[0]
    label = "_".join([*table.iloc[-1][["network", "station"]], "--"])
    kw = dict(labels=[label], grid_spacing=1000.0)
    given = table.assign(latitude=table["latitude"].mask(lost))
    got = nll.travel_time_grids(given, synthetic.model, **kw)
    want = nll.travel_time_grids(table[~lost], synthetic.model, **kw)
    assert len(got) == len(want) > 0
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a.data, b.data)


def test_warnings_and_skipped_data(synthetic):
    ds = synthetic
    cat = to_catalog(ds.catalog)
    # an event without picks, an event whose picks have no station, and an
    # event with too few picks
    cat.append(Event(resource_id="smi:x/empty"))
    lone = Event(resource_id="smi:x/nostation")
    lone.picks.append(
        Pick(
            time=UTCDateTime(0),
            phase_hint="P",
            waveform_id=WaveformStreamID("ZZ", "NOPE", "", "HHZ"),
        )
    )
    cat.append(lone)
    few = cat[0].copy()
    few.resource_id = "smi:x/few"
    few.picks = few.picks[:3]
    few.origins = []
    few.preferred_origin_id = None
    cat.append(few)
    # a pick without a time is skipped; its event is still located
    cat[1].picks.append(
        Pick(
            resource_id="smi:x/notime",
            phase_hint="P",
            waveform_id=cat[1].picks[0].waveform_id,
        )
    )
    with pytest.warns(SeisWarning) as record:
        out, res = with_arrays(nll.locate, cat, ds.inventory, ds.model)
    kinds: dict[type, str] = {}
    for w in record:
        kinds[type(w.message)] = kinds.get(type(w.message), "") + str(w.message)
    assert set(kinds) == {
        PickSkippedWarning,
        MissingStationWarning,
        EventSkippedWarning,
        LocationFailedWarning,
    }
    assert (
        "1 channel(s) without coordinates, their picks are left out: ZZ.NOPE..HHZ"
        in (kinds[MissingStationWarning])
    )
    assert "left out: smi:x/notime (no time)" in kinds[PickSkippedWarning]
    assert out[1].preferred_origin() is not cat[1].preferred_origin()
    assert "smi:x/empty" in kinds[EventSkippedWarning]
    assert "smi:x/nostation" in kinds[EventSkippedWarning]
    assert "smi:x/few (not_located, too_few_phases)" in kinds[LocationFailedWarning]
    assert len(out[-1].origins) == 0 and len(out[-3].origins) == 0
    # (the events of the result rows: 0-5 and 8)
    assert len(res["status"]) == 7
    assert nll.STATUS[int(res["status"][-1])] == "not_located"


def test_nothing_to_locate(synthetic):
    cat = Catalog([Event()])
    with pytest.warns(EventSkippedWarning):
        out = nll.locate(cat, synthetic.inventory, synthetic.model)
    assert len(out) == 1 and out is not cat
    with pytest.warns(EventSkippedWarning):
        assert (
            with_arrays(nll.locate, cat, synthetic.inventory, synthetic.model)[1]
            is None
        )


def test_given_grids_and_their_projection(synthetic):
    """Grids carry the projection; locate uses it, and refuses a mix."""
    ds = synthetic
    proj = Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 20.0")
    grids = nll.travel_time_angle_grids(
        ds.inventory,
        ds.model,
        projection=proj,
        max_distance=150000.0,
        max_depth=40000.0,
    )
    assert len(grids) == 64 and {g.attrs["phase"] for g in grids} == {"P", "S"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = nll.locate(ds.catalog, ds.inventory, grids=grids)
    for event, truth in zip(cat, ds.truth.itertuples(index=False), strict=True):
        o = event.preferred_origin()
        assert (
            epicentral_m(o.latitude, o.longitude, truth.latitude, truth.longitude)
            < 100.0
        )
        assert proj.trans in o.comments[-1].text
    # the grids as a list and as a spool locate alike
    as_list = nll.locate(ds.catalog[:1], ds.inventory, grids=list(grids))
    assert as_list[0].preferred_origin().latitude == cat[0].preferred_origin().latitude

    def framed(g, projection):
        """``g`` in another frame (or none): attrs only, same values."""
        if projection is not None:
            projection = as_projection(projection).to_string()
        return g.update_attrs(nll_transform=None, projection=projection)

    for p in (PROJECTION, None):  # (None: grids with and without a projection)
        with pytest.raises(ValueError, match="different projections"):
            other = [*grids[:-2], *(framed(g, p) for g in grids[-2:])]
            nll.locate(ds.catalog, ds.inventory, grids=other)
    # TRANSFORM NONE grids (no projection or the identity): an explicit
    # projection is needed
    for p in (None, "NONE"):
        none = [framed(g, p) for g in grids]
        with pytest.raises(ValueError, match="no map projection"):
            nll.locate(ds.catalog, ds.inventory, grids=none)
        cat = nll.locate(ds.catalog[:1], ds.inventory, grids=none, projection=proj)
        assert proj.trans in cat[0].preferred_origin().comments[-1].text
    with pytest.raises(ValueError, match="not NONE"):
        nll.locate(ds.catalog, ds.inventory, ds.model, projection="NONE")
    # a projection other than that of the grids
    with pytest.raises(ValueError, match="is not that of the grids"):
        nll.locate(ds.catalog, ds.inventory, grids=grids, projection=PROJECTION)
    with pytest.raises(ValueError, match="velocity_model or grids"):
        nll.locate(ds.catalog, ds.inventory)
    # a model or grids, not both, and no grid options with grids; checked
    # before the model path is read
    for model in (ds.model, "missing-model.csv"):
        with pytest.raises(ValueError, match="not both"):
            nll.locate(ds.catalog, ds.inventory, model, grids=grids)
    for options, names in (
        ({"solver": "fmm"}, "solver"),
        ({"grid_spacing": 1000.0}, "grid_spacing"),
        ({"solver": "plfd", "grid_spacing": 500.0}, "solver and grid_spacing"),
    ):
        with pytest.raises(ValueError, match=f"^{names} set how locate computes"):
            nll.locate(ds.catalog, ds.inventory, grids=grids, **options)
    # not grids
    velocity = G.make_grid(
        np.ones((2, 2, 2)), origin=(0,) * 3, spacing=(1,) * 3, grid_type="VELOCITY"
    )
    for bad, match in (
        ([np.zeros(3)], "a grid is a seis.Patch, not ndarray"),
        ([grids[:2]], "a grid is a seis.Patch, not Spool"),
        ([grids[1]], "angle grids without their time grids"),
        ([velocity], "TIME or TIME2D"),
    ):
        with pytest.raises(ValueError, match=match):
            nll.locate(ds.catalog, ds.inventory, grids=bad)
    # a PROJ frame (no NonLinLoc form) is named by its text in the comments
    tm = Projection.from_proj("tmerc", "WGS84", 40.0, -120.0)
    cat = nll.locate(ds.catalog[:1], ds.inventory, grids=[framed(g, tm) for g in grids])
    assert tm.to_string() in cat[0].preferred_origin().comments[-1].text


def _true_gap(lat, lon, inventory) -> float:
    az = sorted(
        gps2dist_azimuth(lat, lon, s.latitude, s.longitude)[1]
        for net in inventory
        for s in net
    )
    return max(np.diff([*az, az[0] + 360.0]))


@pytest.mark.parametrize("margin", [None, 5.0])
def test_default_grids_cover_the_default_search(synthetic, margin):
    """Default travel_time_grids then locate(grids=...): no pick is dropped
    (with any margin used for both) and the gaps are those of the truth."""
    ds = synthetic
    kw = {} if margin is None else {"margin": margin}
    grids = nll.travel_time_angle_grids(ds.inventory, ds.model, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, res = with_arrays(nll.locate, ds.catalog, ds.inventory, grids=grids, **kw)
    assert len(res["dropped_pick"]) == 0
    for event, truth in zip(out, ds.truth.itertuples(index=False), strict=True):
        q = event.preferred_origin().quality
        assert q.used_phase_count == len(event.picks)
        gap = _true_gap(truth.latitude, truth.longitude, ds.inventory)
        assert q.azimuthal_gap == pytest.approx(gap, abs=1.0)
    # one station's grids too small for the search grid: its picks are dropped
    small = nll.travel_time_angle_grids(ds.inventory, ds.model, max_distance=60000.0)
    label = small[0].attrs["station"]
    mixed = [*(g for g in grids if g.attrs["station"] != label)]
    mixed += small.select(station=label)
    with pytest.warns(PickSkippedWarning, match="grid_too_small") as record:
        _, res = with_arrays(nll.locate, ds.catalog, ds.inventory, grids=mixed, **kw)
    assert len(record) == 1 and len(res["dropped_pick"]) == 2 * len(ds.catalog)


@pytest.mark.parametrize("mode", ["2D", "3D"])
def test_grids_cover_the_search_for_any_search_spacing(synthetic, mode):
    """travel_time_grids covers locate's automatic search grid whatever its
    spacing (the search nodes stay within ``margin`` of the stations), so
    no pick is dropped as ``grid_too_small``."""
    ds = synthetic
    grids = nll.travel_time_grids(
        ds.inventory, ds.model, mode=mode, grid_spacing=1000.0, margin=5000.0
    )
    for spacing in (0.7, 2.0, 3.0, 4.5, 11.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error", PickSkippedWarning)
            _, res = with_arrays(
                nll.locate,
                ds.catalog,
                ds.inventory,
                grids=grids,
                margin=5000.0 if mode == "2D" else None,
                search_spacing=spacing,
                octree=(4, 4, 2, 500.0, 300, True),
            )
        assert len(res["dropped_pick"]) == 0, spacing
    # the last node never rounds past the box plus margin
    for lo, hi, spacing in [(-0.013, 0.0, 0.001), (-30.3, 30.3, 0.1), (0, 1, 2)]:
        shape, origin, _ = _search_grid(([lo, hi], [lo, hi]), 0.0, 1.0, 0.0, spacing)
        last = origin[0] + (shape[0] - 1) * spacing
        assert origin[0] == lo and last <= hi < last + spacing + 1e-9


def test_2d_grids_that_all_end_inside_the_search(synthetic):
    """An error that gives the extent of the search, the stations' box and
    ``margin`` around it."""
    ds = synthetic
    small = nll.travel_time_grids(ds.inventory, ds.model, max_distance=60000.0)
    with pytest.raises(ValueError, match=r"^grids: none reaches all") as error:
        nll.locate(ds.catalog, ds.inventory, grids=small)
    frame = G.projection_of(small[0])
    where = np.array([(s.latitude, s.longitude) for net in ds.inventory for s in net])
    for name, v in zip("xy", frame.to_xy(*where.T), strict=True):
        low, high = re.search(rf"{name} (\S+) to (\S+) m", str(error.value)).groups()
        assert float(low) == pytest.approx(min(v) - 30000.0, abs=1.0)
        assert max(v) + 29000.0 - 1.0 < float(high) <= max(v) + 30001.0
    # also where the S picks have no grid at all
    only_p = [g for g in small if g.attrs["phase"] == "P"]
    with pytest.raises(ValueError, match=r"^grids: none reaches all"):
        nll.locate(ds.catalog, ds.inventory, grids=only_p)


@pytest.mark.parametrize("mode", ["2D", "3D"])
def test_grids_of_some_stations_are_those_of_all(synthetic, mode):
    """``labels`` only selects which grids are computed: they are sized
    (and the default projection centred) from all stations, so they equal
    those of a call without ``labels`` and cover the default search of
    ``locate``, which drops no pick."""
    ds = synthetic
    kw = dict(mode=mode, grid_spacing=1000.0, phases=["P", "S"])
    every = nll.travel_time_angle_grids(ds.inventory, ds.model, **kw)
    labels = sorted({g.attrs["station"] for g in every})[:3]
    some = nll.travel_time_angle_grids(ds.inventory, ds.model, labels=labels, **kw)
    assert len(some) == 12 and some == every.select(station=labels)
    # events picked only at those stations
    cat = to_catalog(ds.catalog)
    for event in cat:
        event.picks = [
            p
            for p in event.picks
            if G.station_label(
                p.waveform_id.network_code,
                p.waveform_id.station_code,
                p.waveform_id.location_code,
            )
            in labels
        ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LocationFailedWarning)
        warnings.simplefilter("error", PickSkippedWarning)
        _, res = with_arrays(nll.locate, cat, ds.inventory, grids=some)
    assert len(res["dropped_pick"]) == 0
    assert np.sum(res["used_phase_count"]) == sum(len(e.picks) for e in cat) > 0


def test_location_without_projection_has_no_latitude():
    """Without a projection (None or NONE) the location is rectangular
    only: latitude and longitude are NaN, not NLLoc's y and x."""
    grids = small_grids()
    arrays = pick_arrays(grids, [(2000.0, -1500.0, 6000.0)], [500.0])
    kw = dict(n_samples=100, octree=(6, 6, 3, 50.0, 2000, True))
    with_proj = nll.locate_arrays(
        **arrays, grids=grids, search_grid=SEARCH, projection=PROJECTION, **kw
    )
    assert np.isfinite(with_proj["latitude"]).all()
    assert np.isfinite(with_proj["expectation_latlon"]).all()
    for projection in (None, "NONE"):
        res = nll.locate_arrays(
            **arrays, grids=grids, search_grid=SEARCH, projection=projection, **kw
        )
        np.testing.assert_array_equal(res["hypocenter"], with_proj["hypocenter"])
        assert np.isnan(res["latitude"]).all() and np.isnan(res["longitude"]).all()
        assert np.isnan(res["expectation_latlon"]).all()
        assert np.isfinite(res["expectation"]).all()


def test_scatter_count_and_prob_max():
    """As in NLLoc, each cell's share of ``n_samples`` is rounded at
    random: the oct-tree draws at most ``n_samples`` samples, the grid
    search about as many. ``prob_max`` is the largest value of the
    normalized pdf for both searches (with the default EDT_OT_WT too);
    ``legacy_nonlinloc`` gives NLLoc's values, unnormalized for the
    oct-tree."""
    grids = small_grids()
    hypos = [
        (2000.0, -1500.0, 6000.0),
        (-3000.0, 2000.0, 4000.0),
        (1000.0, 1000.0, 8000.0),
    ]
    arrays = pick_arrays(grids, hypos, [500.0, 900.0, 1300.0])
    kw = dict(grids=grids, search_grid=SEARCH, keep_scatter=True, keep_pdf=True)
    oct_ = nll.locate_arrays(**arrays, n_samples=1000, **kw)
    grid = nll.locate_arrays(**arrays, n_samples=1000, search="grid", **kw)
    for res in (oct_, grid):
        counts = np.bincount(res["scatter_event"], minlength=3)
        assert np.all(np.abs(counts - 1000) < 60), counts
    assert np.all(np.bincount(oct_["scatter_event"]) <= 1000)
    for res in (oct_, grid):
        for e in range(3):
            ln = res["pdf"][res["pdf_event"] == e, 6]
            assert res["prob_max"][e] == pytest.approx(np.exp(ln.max()), rel=1e-9)
    legacy = nll.locate_arrays(**arrays, legacy_nonlinloc=True, **kw)
    np.testing.assert_array_equal(legacy["hypocenter"], oct_["hypocenter"])
    assert np.all(legacy["prob_max"] > 1e6 * oct_["prob_max"])
    # a legacy grid search's Pmax is a density, per m^3 as the others
    # (GAU_ANALYTIC: NLLoc re-evaluates the pdf at the searched node)
    for search in ("grid", "octree"):
        gau = dict(kw, method="GAU_ANALYTIC", search=search)
        normal = nll.locate_arrays(**arrays, **gau)
        legacy = nll.locate_arrays(**arrays, legacy_nonlinloc=True, **gau)
        if search == "grid":
            np.testing.assert_allclose(
                legacy["prob_max"], normal["prob_max"], rtol=1e-9
            )
        else:
            assert np.all(legacy["prob_max"] > 1e6 * normal["prob_max"])


def test_search_grid_above_the_travel_time_grids():
    """A search grid reaching above the travel-time grids drops every pick
    as ``grid_too_small``, and the event is not located for that reason."""
    grids = small_grids()
    arrays = pick_arrays(grids, [(2000.0, -1500.0, 6000.0)], [500.0])
    top = min(G.geometry(g)[0][-1] for g in grids)
    high = (SEARCH[0], [*SEARCH[1][:2], top - 2.0], SEARCH[2])
    res = nll.locate_arrays(**arrays, grids=grids, search_grid=high)
    assert nll.REASONS[int(res["reason"][0])] == "grid_too_small"
    assert {nll.DROP_REASONS[int(r)] for r in res["dropped_reason"]} == {
        "grid_too_small"
    }
    assert len(res["dropped_pick"]) == len(arrays["station"])


def test_phase_codes_select_grids(synthetic):
    """A Pn pick uses a Pn grid, and a Pg pick the P grid through the phase
    ids."""
    ds = synthetic
    grids = nll.travel_time_angle_grids(
        ds.inventory, ds.model, projection=PROJECTION, max_distance=150000.0
    )
    pn = [
        g.update(g.data - np.float32(0.5)).update_attrs(phase="Pn")
        for g in grids.select(phase="P", grid_type="TIME2D")
    ]
    cat = to_catalog(ds.catalog)
    event = cat[0]
    p = next(p for p in event.picks if p.phase_hint == "P")
    pg = p.copy()
    pg.resource_id = "smi:local/pg"
    pg.phase_hint = "Pg"
    p.phase_hint = "Pn"
    p.time -= 0.5
    index = next(i for i, q in enumerate(event.picks) if q is p)
    for pick, name in ((p, "Pn"), (pg, "Pg")):
        event.picks[index] = pick
        out = nll.locate(cat[:1], ds.inventory, grids=[*grids, *pn])
        [a] = [
            a
            for a in out[0].preferred_origin().arrivals
            if str(a.pick_id) == str(pick.resource_id)
        ]
        assert a.phase == name and abs(a.time_residual) < 0.1 and a.time_weight > 0
    event.picks[index] = p
    # unknown codes (no grid, no phase id) fall back to P or S
    p.phase_hint = "Pb"
    p.time += 0.5
    out = nll.locate(cat[:1], ds.inventory, grids=grids)
    (a,) = [
        a
        for a in out[0].preferred_origin().arrivals
        if str(a.pick_id) == str(p.resource_id)
    ]
    assert abs(a.time_residual) < 0.1 and a.phase == "Pb"


def test_rotation_does_not_change_geographic_results(synthetic):
    """The same events located in frames rotated by 0 and 30 degrees, with
    picks only from stations east of the events (an elongated error
    ellipse): same epicentres, arrival azimuths, ellipse azimuths and
    east/north errors. Grid search with ``GAU_ANALYTIC`` on 500 m nodes;
    the node positions differ between the frames, hence the tolerances."""
    ds = synthetic
    inv = {s.code: s for s in ds.inventory[0]}
    east = {k for k, s in inv.items() if s.longitude > -119.98}
    cat = to_catalog(ds.catalog[:2])
    for e in cat:
        e.picks = [p for p in e.picks if p.waveform_id.station_code in east]
    out = []
    for rot in (0.0, 30.0):
        proj = Projection.from_trans(f"AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 {rot}")
        grids = nll.travel_time_angle_grids(
            ds.inventory,
            ds.model,
            projection=proj,
            max_distance=150000.0,
            max_depth=30000.0,
        )
        located = nll.locate(
            cat,
            ds.inventory,
            grids=grids,
            method="GAU_ANALYTIC",
            search="grid",
            search_spacing=500.0,
        )
        out.append([e.preferred_origin() for e in located])
    for a, b in zip(*out, strict=True):
        assert epicentral_m(a.latitude, a.longitude, b.latitude, b.longitude) < 600.0
        assert len(a.arrivals) == len(b.arrivals) >= 12
        for o in (a, b):
            for x in o.arrivals:
                sta = inv[x.pick_id.get_referred_object().waveform_id.station_code]
                az = gps2dist_azimuth(
                    o.latitude, o.longitude, sta.latitude, sta.longitude
                )[1]
                assert abs((x.azimuth - az + 180) % 360 - 180) < 0.5
        ua, ub = a.origin_uncertainty, b.origin_uncertainty
        assert ua.max_horizontal_uncertainty > 1.5 * ua.min_horizontal_uncertainty
        d = (
            ua.azimuth_max_horizontal_uncertainty
            - ub.azimuth_max_horizontal_uncertainty
            + 90
        ) % 180 - 90
        assert abs(d) < 10
        ea, eb = ua.confidence_ellipsoid, ub.confidence_ellipsoid
        d = (ea.major_axis_azimuth - eb.major_axis_azimuth + 90) % 180 - 90
        assert abs(d) < 10
        assert a.latitude_errors.uncertainty == pytest.approx(
            b.latitude_errors.uncertainty, rel=0.2
        )
        assert a.longitude_errors.uncertainty == pytest.approx(
            b.longitude_errors.uncertainty, rel=0.2
        )


def test_travel_time_grids_options():
    sta = stations()
    g3 = nll.travel_time_grids(
        sta,
        MODEL,
        projection=PROJECTION,
        mode="3D",
        grid_spacing=1000.0,
        margin=5000.0,
        max_depth=10000.0,
        phases=["P"],
        labels=["XX_S00_--", "XX_S01_--"],
    )
    # (no angles)
    assert [g.attrs["station"] for g in g3] == ["XX_S00_--", "XX_S01_--"]
    g = g3[0]
    assert g.attrs["grid_type"] == "TIME" and g.attrs["phase"] == "P"
    sx, sy, sz = g.attrs["source"]
    assert sz == pytest.approx(-300.0)  # 300 m elevation
    origin, _, shape = G.geometry(g)
    assert origin[2] <= -300.0 and shape[0] > 2
    # interpolated between the nodes around the source (1 km apart, 5 km/s)
    t = G.travel_time(g, sx, sy, sz)
    assert 0 <= t < math.sqrt(3) / 5
    t = G.travel_time(g, sx + 3000.0, sy + 4000.0, 0.0)
    assert t == pytest.approx(5.0 / 5.0, rel=0.02)
    with pytest.raises(ValueError, match="mode"):
        nll.travel_time_angle_grids(sta, MODEL, mode="1D")
    with pytest.raises(ValueError, match=r"not among the stations: \['nope'\]"):
        nll.travel_time_angle_grids(sta, MODEL, labels=["XX_S00_--", "nope"])
    with pytest.raises(ValueError, match="no stations"):
        nll.travel_time_angle_grids(sta, MODEL, labels=[])
    with pytest.raises(ValueError, match="no phases"):
        nll.travel_time_angle_grids(sta, MODEL, phases=[])
    # a station below the grid fails alone
    deep = sta.assign(depth=[0.0] * 7 + [50000.0])
    with pytest.warns(FitFailedWarning, match="XX_S07_--"):
        grids = nll.travel_time_angle_grids(
            deep, MODEL, max_depth=10000.0, phases=["P"]
        )
    assert len(grids) == 2 * 7
    # default projection: centred on the stations
    g = nll.travel_time_angle_grids(
        sta, MODEL, max_depth=5000.0, grid_spacing=1000.0, phases=["S"]
    )[0]
    p = G.projection_of(g)
    assert p.kind == "aeqd_sphere" and p.rotation == 0.0
    assert (p.latitude, p.longitude) == pytest.approx((40.0, -120.0), abs=0.05)
    with pytest.raises(TypeError, match=r"layered_model\(\)\) or a spool of 3D"):
        nll.travel_time_angle_grids(sta, 1)
    # transverse Mercator: stations beyond its domain (85 degrees from the
    # central meridian on the equator) are refused
    tm = Projection.from_trans("TRANS_MERC WGS-84 40 -120 0")
    assert (
        len(nll.travel_time_angle_grids(sta, MODEL, projection=tm, max_depth=5000.0))
        == 2 * 16
    )
    with pytest.raises(ValueError, match=r"domain .*\['XX_S00_--'\]"):
        nll.travel_time_angle_grids(
            sta.assign(latitude=[0.0] + [40.0] * 7, longitude=[-35.0] + [-120.0] * 7),
            MODEL,
            projection=tm,
        )


def test_travel_time_grids_solvers(tmp_path):
    """
    Both solvers give P and S grids in one call (phase-major, each result
    paired with its station; the binding test compares the fused call with
    one phase at a time); their times agree within the methods'
    discretization errors. A bad solver or mode fails before any work.
    """
    sta = stations()
    labels = [f"XX_S{i:02d}_--" for i in range(8)]
    kw = dict(
        projection=PROJECTION, grid_spacing=1000.0, max_depth=10000.0, margin=5000.0
    )
    by_solver = {}
    for solver in ("fmm", "plfd"):
        grids = nll.travel_time_angle_grids(sta, MODEL, solver=solver, **kw)
        assert list(by_station(grids)) == [(k, p) for p in "PS" for k in labels]
        by_solver[solver] = grids.select(grid_type="TIME2D")
    for g, h in zip(by_solver["fmm"], by_solver["plfd"], strict=True):
        a, b = g.data, h.data
        assert np.max(np.abs(a - b) / (1 + b)) < 0.02
        assert np.any(a != b)
    out = tmp_path / "grids"
    for bad, match in [({"solver": "PLFD"}, "solver"), ({"mode": "4D"}, "mode")]:
        with pytest.raises(ValueError, match=match):
            nll.travel_time_angle_grids(sta, MODEL, directory=out, **kw, **bad)
        assert not out.exists()


def test_correlated_errors(synthetic):
    """
    A correlation length correlates the errors of nearby stations: the
    weights and the misfit change, the locations stay near the truth.
    """
    noisy = make_synthetic(pick_noise=0.05, seed=3)
    _, plain = with_arrays(nll.locate, noisy.catalog, noisy.inventory, noisy.model)
    _, corr = with_arrays(
        nll.locate,
        noisy.catalog,
        noisy.inventory,
        noisy.model,
        correlation_length=20000.0,
    )
    assert np.all(np.isfinite(corr["hypocenter"]))
    assert np.any(corr["arrival_weight"] != plain["arrival_weight"])
    shift = np.hypot(*(corr["hypocenter"] - plain["hypocenter"])[:, :2].T)
    assert np.all(shift < 2000.0) and np.any(shift > 0)


def test_travel_time_grids_to_a_directory(tmp_path):
    """Grids written as they finish and returned memory-mapped; the same
    values as in memory, for any memory budget."""
    sta = stations()
    kw = dict(projection=PROJECTION, grid_spacing=1000.0, max_depth=10000.0)
    mem = nll.travel_time_angle_grids(sta, MODEL, **kw)
    with pytest.warns(FitFailedWarning, match="XX_S07_--"):
        files = nll.travel_time_angle_grids(
            sta.assign(depth=[0.0] * 7 + [50000.0]),
            MODEL,
            directory=tmp_path / "grids",
            max_memory=0,
            **kw,
        )
    assert len(files) == len(mem) - 4
    names = sorted(p.name for p in (tmp_path / "grids").iterdir())
    assert "seis.P.XX_S00_--.time.buf" in names
    assert "seis.S.XX_S06_--.angle.hdr" in names and len(names) == 2 * len(files)
    keep = [g for g in mem if g.attrs["station"] != "XX_S07_--"]
    for g, m in zip(files, keep, strict=True):
        assert_mapped(g.data)
        for name in ("grid_type", "station", "phase"):
            assert g.attrs[name] == m.attrs[name]
        assert G.projection_of(g) == G.projection_of(m) == PROJECTION
        # headers keep 6 decimals of km, as Grid2Time's
        assert g.attrs["source"] == pytest.approx(m.attrs["source"], abs=1e-3)
        assert G.geometry(g) == G.geometry(m)
        np.testing.assert_array_equal(g.data.view(np.uint32), m.data.view(np.uint32))
    # rerun into the same directory without angles: the old angle grids go
    again = nll.travel_time_grids(sta, MODEL, directory=tmp_path / "grids", **kw)
    assert {g.attrs["grid_type"] for g in again} == {"TIME2D"}
    assert not list((tmp_path / "grids").glob("*.angle.*"))
    with pytest.raises(ValueError, match="max_memory"):
        nll.travel_time_angle_grids(sta, MODEL, max_memory=-1, **kw)
    with pytest.raises(ValueError, match="file name"):
        nll.travel_time_angle_grids(
            sta.assign(station="a/b"), MODEL, directory=tmp_path, **kw
        )
    assert nll.DEFAULTS["max_memory"] == 2**31


def test_dataframe_stations_with_locations():
    sta = stations().assign(location="00", channel="HHZ", depth=0.0)
    [g, _] = nll.travel_time_angle_grids(
        sta, MODEL, labels=["XX_S03_00"], phases=["P"], max_depth=5000.0
    )
    assert g.attrs["station"] == G.station_label("XX", "S03", "00") == "XX_S03_00"
    assert G.station_label("XX", "S03") == "XX_S03_--"


def test_grid_search_pdf_and_arrays(synthetic):
    """``search='grid'`` with ``keep_pdf`` gives the likelihood grid; its
    maximum is the located point."""
    ds = synthetic
    _, res = with_arrays(
        nll.locate,
        Catalog(ds.catalog[:1]),
        ds.inventory,
        ds.model,
        search="grid",
        method="GAU_ANALYTIC",
        keep_pdf=True,
        search_spacing=2000.0,
    )
    shape = (int(res["pdf"][:, 0].size),)
    assert shape[0] > 1000
    xs = np.unique(res["pdf"][:, 0])
    ys = np.unique(res["pdf"][:, 1])
    zs = np.unique(res["pdf"][:, 2])
    grid = ((len(xs), len(ys), len(zs)), (xs[0], ys[0], zs[0]), (2000.0,) * 3)
    pdf = nll.pdf_grid(res, 0, grid)
    assert pdf.attrs["grid_type"] == "PROB_DENSITY" and pdf.shape == grid[0]
    assert G.geometry(pdf) == (grid[1], grid[2], grid[0])
    assert G.projection_of(pdf) is None
    i = np.unravel_index(np.nanargmax(pdf.data), pdf.shape)
    best = [float(pdf.get_array(d)[k]) for d, k in zip(pdf.dims, i, strict=True)]
    np.testing.assert_allclose(best, res["hypocenter"][0], atol=1e-9)
    with pytest.raises(ValueError, match="no grid-search pdf"):
        nll.pdf_grid(res, 1, grid)
    # ln pdf normalized to unit integral (per m^3)
    dv = 2000.0**3
    assert np.nansum(np.exp(pdf.data)) * dv == pytest.approx(1.0, rel=1e-9)
    assert np.nanmax(np.exp(pdf.data)) == pytest.approx(res["prob_max"][0], rel=1e-9)
    # in a frame
    framed = nll.pdf_grid(res, 0, grid, projection=PROJECTION)
    assert G.projection_of(framed) == PROJECTION
    np.testing.assert_array_equal(framed.data, pdf.data)


def _scatter_checks(res, search_grid=None):
    """Scatter samples carry the ln pdf of their cell (oct-tree leaf or
    grid node) up to one offset, and lie inside the cell, spread over it."""
    cells = res["pdf"][res["pdf_event"] == 0]
    xyz = res["scatter"][res["scatter_event"] == 0]
    ln = res["scatter_ln_pdf"][res["scatter_event"] == 0]
    assert xyz.shape == (len(ln), 3) and len(ln) > 100
    lo, hi = cells[:, :3] - cells[:, 3:6] / 2, cells[:, :3] + cells[:, 3:6] / 2
    inside = np.all((xyz[:, None] >= lo - 1e-9) & (xyz[:, None] <= hi + 1e-9), axis=2)
    assert inside.any(axis=1).all()
    offsets = [ln[k] - cells[inside[k], 6].max() for k in range(len(ln))]
    np.testing.assert_allclose(offsets, offsets[0], atol=1e-6)
    # spread over the cells, not on their centres
    centre = cells[inside.argmax(axis=1), :3]
    assert np.abs(xyz - centre).max() > 0.2 * cells[:, 3:6].min()
    return offsets[0]


@pytest.mark.parametrize("search", ["octree", "grid"])
def test_scatter_values(synthetic, search):
    ds = synthetic
    _, res = with_arrays(
        nll.locate,
        Catalog(ds.catalog[:1]),
        ds.inventory,
        ds.model,
        search=search,
        method="GAU_ANALYTIC",
        n_samples=500,
        keep_scatter=True,
        keep_pdf=True,
        search_spacing=2000.0,
    )
    offset = _scatter_checks(res)
    if search == "grid":
        assert offset == pytest.approx(0.0, abs=1e-9)  # normalized


def test_defaults_come_from_rust():
    assert nll.DEFAULTS["method"] == _nll.DEFAULTS["method"] == "EDT_OT_WT"
    assert nll.DEFAULTS["octree"] == (10, 10, 5, 10.0, 20000, True)
    # the Rust values, lists frozen to tuples
    for k, v in _nll.DEFAULTS.items():
        assert nll.DEFAULTS[k] == Defaults({k: v})[k]
    assert isinstance(nll.DEFAULTS, dict)
    assert set(nll.STATUS.values()) == {"located", "rejected", "not_located", "invalid"}
    assert nll.REASONS[0] == "none" and nll.IGNORE_REASONS[0] == "used"
    assert "duplicate" in nll.DROP_REASONS.values()


def test_invalid_arguments(synthetic):
    ds = synthetic
    with pytest.raises(ValueError):
        nll.locate(ds.catalog, ds.inventory, ds.model, method="L1")
    with pytest.raises(ValueError):
        nll.locate(ds.catalog, ds.inventory, ds.model, sigma_time=-1.0)
    with pytest.raises(ValueError, match="solver"):
        nll.locate(ds.catalog, ds.inventory, ds.model, solver="podvin")
    with pytest.raises(TypeError):
        nll.locate(ds.catalog, ds.inventory, ds.model, nonsense=1)
    # keywords of seis.test.reference.nonlinloc.locate name their replacement;
    # names seis never released are plain unknown keywords
    for old in ("margin_km", "max_depth_km"):
        with pytest.raises(TypeError, match=f"argument '{old}'$"):
            nll.locate(ds.catalog, ds.inventory, ds.model, **{old: 1})
    for old, new in [
        ("octtree", "octree"),
        ("default_uncertainty", "pick_uncertainty"),
    ]:
        match = f"unexpected keyword argument '{old}': {new}"
        with pytest.raises(TypeError, match=match):
            nll.locate(ds.catalog, ds.inventory, ds.model, **{old: 1})
    # the 6th octree value is the stop flag (NonLinLoc's scatter count is refused)
    for bad in [(10, 10, 5, 0.01, 20000, 1), (10, 10, 5, 0.01, 20000, 1000), (1, 2)]:
        with pytest.raises(TypeError, match="bool last"):
            nll.locate(ds.catalog, ds.inventory, ds.model, octree=bad)
    out = nll.locate(
        ds.catalog[:1], ds.inventory, ds.model, octree=(4, 4, 2, 100.0, 500, np.True_)
    )
    assert out[0].preferred_origin() is not None


def test_legacy_flag_changes_only_the_documented_values(synthetic):
    """``legacy_nonlinloc`` reproduces the original's Vp/Vs estimate (pair 0
    left out, ``B`` not squared); the location is unchanged."""
    ds = synthetic
    noisy = make_synthetic(pick_noise=0.05, seed=3)
    _, new = with_arrays(nll.locate, noisy.catalog, noisy.inventory, noisy.model)
    _, old = with_arrays(
        nll.locate, noisy.catalog, noisy.inventory, noisy.model, legacy_nonlinloc=True
    )
    np.testing.assert_array_equal(new["hypocenter"], old["hypocenter"])
    assert np.all(np.isfinite(new["vp_vs"])) and np.all(np.isfinite(old["vp_vs"]))
    assert np.any(new["vp_vs"] != old["vp_vs"])
    assert ds is not None


def test_pick_uncertainty_default(synthetic):
    """Picks without uncertainty take ``pick_uncertainty``: a larger value
    gives a larger ellipsoid."""
    ds = synthetic
    cat = to_catalog(ds.catalog[:1])
    for p in cat[0].picks:
        p.time_errors = QuantityError()
    small = nll.locate(
        cat, ds.inventory, ds.model, pick_uncertainty=0.01, gau2=False, sigma_time=0.0
    )
    large = nll.locate(
        cat, ds.inventory, ds.model, pick_uncertainty=0.2, gau2=False, sigma_time=0.0
    )
    a = (
        small[0]
        .preferred_origin()
        .origin_uncertainty.confidence_ellipsoid.semi_major_axis_length
    )
    b = (
        large[0]
        .preferred_origin()
        .origin_uncertainty.confidence_ellipsoid.semi_major_axis_length
    )
    assert b > 5 * a


def test_sigma_time_is_refused_where_gau2_replaces_it(synthetic):
    """``sigma_time`` changed nothing by default, as ``gau2`` replaces it in the
    EDT methods. Giving it there is an error, before the catalog is read;
    it counts with ``gau2=False`` and in ``GAU_ANALYTIC``."""
    ds = synthetic
    match = "sigma_time: must be left out while gau2 is on.*got 0.5"
    for kw in ({}, {"gau2": (0.05, 0.1, 2.0)}, {"method": "EDT"}):
        with pytest.raises(ValueError, match=match):
            nll.locate(Unreadable(), ds.inventory, ds.model, sigma_time=0.5, **kw)
    with pytest.raises(ValueError, match=match):
        nll.locate_arrays([], [], [], [], [0], [], None, sigma_time=0.5)

    def error(**kw):
        out = nll.locate(ds.catalog[:1], ds.inventory, ds.model, **kw)
        return out[0].preferred_origin().depth_errors.uncertainty

    for kw in ({"gau2": False}, {"method": "GAU_ANALYTIC"}):
        assert error(sigma_time=0.5, **kw) > 2 * error(sigma_time=0.05, **kw)


def test_picks_at_the_same_time_in_any_order():
    """Two picks at the same time, exchanged, moved the event by 400 m in
    depth: `EDT_OT_WT` counts each pair of picks for the first one only."""
    data = examples.make_synthetic(n_events=12, n_stations=5, pick_noise=0.08, seed=5)
    picks = data.catalog.picks.query("phase_hint == 'P'")
    picks = picks.assign(time=picks["time"].dt.round("100ms"))
    event = picks.groupby("event_id", sort=False)["time"]
    tied = event.transform(lambda t: t.duplicated().any())
    assert tied.any() and not tied.all()
    grids = nll.travel_time_grids(
        data.inventory, data.model, grid_spacing=1000.0, max_depth=60000.0
    )

    def hypocentres(rows):
        catalog = data.catalog.replace(picks=rows)
        out = nll.locate(catalog, data.inventory, grids=grids, search_spacing=2000.0)
        best = out.origins[out.origins["preferred"].astype(bool)]
        return best.set_index("event_id")[["latitude", "longitude", "depth", "time"]]

    want = hypocentres(picks)
    pd.testing.assert_frame_equal(hypocentres(picks[::-1]), want, check_exact=True)


def test_station_frame_dataframe():
    """Station DataFrames with elevation in m and burial depth in m."""
    sta = stations()
    assert isinstance(sta, pd.DataFrame)
    g = nll.travel_time_angle_grids(
        sta.assign(depth=[100.0] + [0.0] * 7),
        MODEL,
        labels=["XX_S00_--"],
        phases=["P"],
        max_depth=5000.0,
    )
    assert g[0].attrs["source"][2] == pytest.approx(-200.0)
    assert math.isfinite(G.travel_time(g, 0.0, 0.0, 3000.0))


def test_input_untouched(synthetic):
    """The input is untouched and the result's events are new objects."""
    ds = synthetic
    cat = to_catalog(ds.catalog[:2])
    before = [(len(e.origins), e.preferred_origin_id) for e in cat]
    out = nll.locate(cat, ds.inventory, ds.model)
    assert out is not cat and out.resource_id == cat.resource_id
    assert [(len(e.origins), e.preferred_origin_id) for e in cat] == before
    for new, old in zip(out, cat, strict=True):
        assert new is not old
        assert len(new.origins) == len(old.origins) + 1
        assert new.preferred_origin() is new.origins[-1]
        assert old.preferred_origin() is old.origins[-1]
        assert new.preferred_origin().arrivals[0].pick_id.get_referred_object() in (
            old.picks
        )


def test_parameters_are_checked_before_the_catalog(synthetic):
    """Parameter errors come before any work on the catalog (which fails
    when read)."""
    ds = synthetic
    bad = [
        {"sigma_time": -1.0},
        {"method": "L1"},
        {"octree": (0, 1, 1, 0.1, 10, True)},
        {"pick_uncertainty": 0.0},
        {"search_spacing": math.nan},
        {"grid_spacing": -1.0},
        {"margin": -1.0},
        {"max_depth": math.inf},
        {"search_grid": ([0, 1, 1], [0.0] * 3, [1.0] * 3)},
        {"projection": "TRANS NONSENSE"},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            nll.locate(Unreadable(), ds.inventory, ds.model, **kwargs)
    with pytest.raises(TypeError, match="ObsPy or pydantic Catalog"):
        nll.locate(list(ds.catalog), ds.inventory, ds.model)


def test_networks_across_the_antimeridian():
    """The default projection is centred on the circular mean longitude."""
    centre = nll.core._centre_projection(
        np.array([0.0, 0.0]), np.array([179.0, -179.0])
    )
    assert abs(abs(centre.longitude) - 180.0) < 1e-9
    # a dataset at longitude 0 turned by 179.95 degrees (picks unchanged)
    ds = make_synthetic(n_events=2, center=(-17.0, 0.0), seed=4)

    def turn(lon):
        return (lon + 179.95 + 180.0) % 360.0 - 180.0

    for sta in ds.inventory[0]:
        sta.longitude = turn(sta.longitude)
        for cha in sta.channels:
            cha.longitude = turn(cha.longitude)
    for event in ds.catalog:
        for o in event.origins:
            o.longitude = turn(o.longitude)
    lons = [s.longitude for s in ds.inventory[0]]
    assert min(lons) < -179 and max(lons) > 179
    cat = nll.locate(ds.catalog, ds.inventory, ds.model)
    for event, truth in zip(cat, ds.truth.itertuples(index=False), strict=True):
        o = event.preferred_origin()
        assert o.method_id.id.endswith("nonlinloc")
        assert (
            epicentral_m(o.latitude, o.longitude, truth.latitude, turn(truth.longitude))
            < 100.0
        )


def test_s_times_from_p_grids_with_vp_vs_ratio(synthetic):
    """``vp_vs_ratio`` (NLLoc's ``LOCMETH`` ``VpVsRatio``): S picks take the
    P grids' times times the ratio, and the P take-off angles; without it,
    S picks without S grids are dropped, with a warning counting them."""
    grids = small_grids()
    p_only = grids.select(phase="P")
    truth = (2000.0, -1500.0, 6000.0)
    picks = pick_arrays(grids, [truth], [500.0])
    with pytest.warns(PickSkippedWarning, match=r"8 pick\(s\).*no_grid \(S 8\)"):
        off = nll.locate_arrays(**picks, grids=p_only, search_grid=SEARCH)
    assert list(off["status"]) == [0] and len(off["dropped_pick"]) == 8
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        on = nll.locate_arrays(
            **picks, grids=p_only, search_grid=SEARCH, vp_vs_ratio=1.75
        )
    assert len(on["dropped_pick"]) == 0 and on["used_phase_count"][0] == 16
    phase = np.array(picks["phase"])[on["arrival_pick"]]
    station = np.array(picks["station"])[on["arrival_pick"]]
    for label in set(station):
        p = (station == label) & (phase == "P")
        s = (station == label) & (phase == "S")
        assert on["arrival_travel_time"][s] == on["arrival_travel_time"][p] * 1.75
        for key in ("arrival_takeoff_angle", "arrival_ray_azimuth"):
            assert on[key][s] == on[key][p]
    # the model's vp/vs is 1.75: the location with its S grids
    both = nll.locate_arrays(**picks, grids=grids, search_grid=SEARCH)
    np.testing.assert_allclose(on["hypocenter"], both["hypocenter"], atol=0.01)
    assert on["rms"][0] == pytest.approx(both["rms"][0], rel=1e-3)
    assert nll.DEFAULTS["vp_vs_ratio"] is None
    for bad in (0.0, -1.0, math.nan, "x"):
        with pytest.raises(ValueError, match="vp_vs_ratio"):
            nll.locate_arrays(
                **picks, grids=p_only, search_grid=SEARCH, vp_vs_ratio=bad
            )


def test_locate_with_vp_vs_ratio_computes_p_grids_only(synthetic):
    """``locate`` with ``vp_vs_ratio`` computes P grids only, as a control
    file with ``GTFILES ... P`` and a positive ``VpVsRatio``; the model's
    own ratio locates as its S grids do."""
    ratio = float(synthetic.model["vp"][0] / synthetic.model["vs"][0])
    _, res = with_arrays(
        nll.locate,
        synthetic.catalog,
        synthetic.inventory,
        synthetic.model,
        vp_vs_ratio=ratio,
    )
    assert res is not None and len(res["dropped_pick"]) == 0
    _, plain = with_arrays(
        nll.locate, synthetic.catalog, synthetic.inventory, synthetic.model
    )
    assert plain is not None
    np.testing.assert_allclose(res["hypocenter"], plain["hypocenter"], atol=0.3)
    seen = []
    real = nll.core._locate

    def spy(*args, **kw):
        seen.extend(g.attrs["phase"] for g, _ in args[5])
        return real(*args, **kw)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nll.core, "_locate", spy)
        nll.locate(
            synthetic.catalog, synthetic.inventory, synthetic.model, vp_vs_ratio=1.7
        )
    assert set(seen) == {"P"}


def test_dropped_pick_warnings_of_locate_arrays():
    """One warning per kind and call, counting the dropped picks by reason
    and phase; duplicates have their own kind."""
    grids = small_grids()
    picks = pick_arrays(grids, [(2000.0, -1500.0, 6000.0)], [500.0])
    n = len(picks["station"])
    picks["station"] = [*picks["station"], picks["station"][0], *["NONE"] * 3]
    # a Series not indexed from 0: phases are read by position
    phases = [*picks["phase"], picks["phase"][0], "P", "$", ""]
    picks["phase"] = pd.Series(phases, index=range(100, 100 + n + 4))
    picks["time"] = np.append(picks["time"], [500.0, 501.0, 502.0, 503.0])
    picks["error"] = np.append(picks["error"], [0.05] * 4)
    picks["offsets"] = np.array([0, n + 4])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nll.locate_arrays(**picks, grids=grids, search_grid=SEARCH)
    messages = {type(w.message): str(w.message) for w in caught}
    assert len(caught) == 2
    assert messages[DuplicatePickWarning] == (
        "1 pick(s) left out of the location: duplicate (P 1)"
    )
    assert messages[PickSkippedWarning] == (
        "3 pick(s) left out of the location: no_grid (P 1, '' 1), dollar_phase ($ 1)"
    )


def test_max_distance_is_the_last_distance_node():
    """An explicit ``max_distance`` gives distance nodes up to the first at or
    beyond it (NLLoc's ``VGGRID 2 ny`` with ``ny = max_distance / spacing +
    1``); the automatic reach keeps one node beyond the stations' box."""
    for spacing, reach, last in (
        (1.0, 40.0, 40.0),
        (0.5, 10.25, 10.5),
        (0.1, 0.3, 0.3),
        # at least two nodes
        (1.0, 1e-10, 1.0),
    ):
        grids = nll.travel_time_grids(
            stations(),
            MODEL,
            projection=PROJECTION,
            phases=["P"],
            grid_spacing=spacing,
            max_distance=reach,
            max_depth=5000.0,
        )
        distance = grids[0].get_array("distance")
        assert float(distance[-1]) == pytest.approx(last, abs=1e-9)
        assert len(distance) == round(last / spacing) + 1
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="max_distance"):
            nll.travel_time_grids(
                stations(), MODEL, projection=PROJECTION, max_distance=bad
            )
