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
    locate_arrays,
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

from seis import LayeredModel, examples
from seis.core import grid as G
from seis.core import tables as T
from seis.core import to_catalog
from seis.core._params import Defaults
from seis.core.proj import Projection, as_projection
from seis.core.stations import StationLookup, channel_table
from seis.locate import nonlinloc as nll
from seis.locate.nonlinloc._catalog import M_PER_DEG, grid_stations
from seis.locate.nonlinloc.core import _WHY, _box
from seis.warnings import (
    AdjustedWarning,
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
        assert re.fullmatch(
            r"NonLinLoc \(seis\): Vp/Vs 1\.7\d* \(16 pairs\)", o.comments[0].text
        )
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
    kw = dict(settings={"num_scatter": 40})
    a, b = (
        nll.locate(cat, *args, **kw).catalog,
        nll.locate(renamed, *args, **kw).catalog,
    )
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
    kw = dict(num_scatter=40, keep_scatter=True, max_num_nodes=2000)
    both = locate_arrays(
        **arrays, grids=grids, search_grid=SEARCH, random_stream=stream, **kw
    )
    n0 = arrays["offsets"][1]
    alone = locate_arrays(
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
            out = nll.locate(Catalog([event, *extra]), ds.inventory, ds.model).catalog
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
    model = LayeredModel(
        depth_min=np.array([-2000.0, -1000.0, 4000.0]),
        vp=np.array([10000.0, 2000.0, 6000.0]),
        vs=np.array([6000.0, 1000.0, 3400.0]),
    )
    low = to_catalog(ds.catalog[0])
    low.picks = [p for p in low.picks if p.waveform_id.station_code != high.code]
    kw = dict(grid_spacing=1000.0)
    alone = nll.locate(Catalog([low]), ds.inventory, model, **kw).catalog
    both = nll.locate(Catalog([low, ds.catalog[1]]), ds.inventory, model, **kw).catalog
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
    kw = dict(grid_spacing=1000.0)
    got = nll.locate(cat, stations, synthetic.model, **kw).catalog
    want = nll.locate(
        synthetic.catalog[:1], synthetic.inventory, synthetic.model, **kw
    ).catalog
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
            table.assign(time_max=split),
            table.assign(time_min=split, latitude=table["latitude"] + 0.01),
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
    kw = dict(grid_spacing=1000.0)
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
            table[moved].assign(latitude=table["latitude"] + 0.5, time_max=split),
            table.assign(time_min=np.where(moved, split, pd.NaT)),
        ],
        ignore_index=True,
    )
    low = to_catalog(ds.catalog[0])
    low.picks = [
        p for p in low.picks if p.waveform_id.station_code != table["station"].iloc[0]
    ]
    kw = dict(grid_spacing=1000.0)
    alone = nll.locate(Catalog([low]), stations, ds.model, **kw).catalog
    both = nll.locate(Catalog([low, ds.catalog[1]]), stations, ds.model, **kw).catalog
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
    kw = dict(grid_spacing=1000.0)
    cat = synthetic.catalog[:1]
    want = nll.locate(cat, table, synthetic.model, **kw).catalog[0].preferred_origin()
    for given in (more, table.iloc[::-1]):
        got = (
            nll.locate(cat, given, synthetic.model, **kw).catalog[0].preferred_origin()
        )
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
    assert "smi:x/few (fewer than min_picks picks)" in kinds[LocationFailedWarning]
    assert len(out[-1].origins) == 0 and len(out[-3].origins) == 0
    # (the events of the result rows: 0-5 and 8)
    assert len(res["status"]) == 7
    assert _nll.STATUS[int(res["status"][-1])] == "not_located"
    assert out[-1].comments[0].text == (
        "NonLinLoc: not located (fewer than min_picks picks)"
    )


def test_nothing_to_locate(synthetic):
    cat = Catalog([Event()])
    with pytest.warns(EventSkippedWarning):
        out = nll.locate(cat, synthetic.inventory, synthetic.model).catalog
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
    grids = nll.travel_time_grids(
        ds.inventory,
        ds.model,
        settings={"projection": proj},
        depth_max=40000.0,
        angles=True,
    )
    assert len(grids) == 64 and {g.attrs["phase"] for g in grids} == {"P", "S"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = nll.locate(ds.catalog, ds.inventory, grids=grids).catalog
    for event, truth in zip(cat, ds.truth.itertuples(index=False), strict=True):
        o = event.preferred_origin()
        assert (
            epicentral_m(o.latitude, o.longitude, truth.latitude, truth.longitude)
            < 100.0
        )
        assert proj.trans in o.comments[-1].text
    # the grids as a list and as a spool locate alike
    as_list = nll.locate(ds.catalog[:1], ds.inventory, grids=list(grids)).catalog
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
        cat = nll.locate(
            ds.catalog[:1],
            ds.inventory,
            grids=none,
            settings={"projection": proj},
        ).catalog
        assert proj.trans in cat[0].preferred_origin().comments[-1].text
    with pytest.raises(ValueError, match="not NONE"):
        nll.locate(ds.catalog, ds.inventory, ds.model, settings={"projection": "NONE"})
    # a projection other than that of the grids
    with pytest.raises(ValueError, match="is not that of the grids"):
        nll.locate(
            ds.catalog,
            ds.inventory,
            grids=grids,
            settings={"projection": PROJECTION},
        )
    with pytest.raises(ValueError, match="velocity_model: give one, or grids"):
        nll.locate(ds.catalog, ds.inventory)
    # a model or grids, not both; checked before the model path is read
    for model in (ds.model, "missing-model.csv"):
        with pytest.raises(ValueError, match="not both"):
            nll.locate(ds.catalog, ds.inventory, model, grids=grids)
    # not grids
    velocity = G.make_grid(
        np.ones((2, 2, 2)), origin=(0,) * 3, grid_spacing=(1,) * 3, grid_type="VELOCITY"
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
    kw = dict(grid_spacing=1000.0, settings={"projection": tm})
    grids = nll.travel_time_grids(ds.inventory, ds.model, **kw)
    cat = nll.locate(ds.catalog[:1], ds.inventory, grids=grids).catalog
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
    grids = nll.travel_time_grids(ds.inventory, ds.model, **kw, angles=True)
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
    label = grids[0].attrs["station"]
    mixed = [
        g.select(distance=(0.0, 60000.0)) if g.attrs["station"] == label else g
        for g in grids
    ]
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
        ds.inventory,
        ds.model,
        grid_spacing=1000.0,
        margin=5000.0,
        settings={"grid_mode": mode},
    )
    for spacing in (0.7, 2.0, 3.0, 4.5, 11.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error", PickSkippedWarning)
            _, res = with_arrays(
                nll.locate,
                ds.catalog,
                ds.inventory,
                grids=grids,
                **({"margin": 5000.0} if mode == "2D" else {}),
                settings={
                    "search_spacing": spacing,
                    "min_node_size": 500.0,
                    "max_num_nodes": 300,
                },
            )
        assert len(res["dropped_pick"]) == 0, spacing
    # the last node is at the end of the box, whatever the spacing
    for lo, hi, spacing in [(-0.013, 0.0, 0.001), (-30.3, 30.3, 0.1), (0, 1, 2)]:
        shape, origin, step = _box([lo] * 3, [hi] * 3, spacing)
        last = origin[0] + (shape[0] - 1) * step[0]
        assert origin[0] == lo and last == pytest.approx(hi, abs=1e-12)
        assert step[0] <= spacing * (1 + 1e-9)


def test_2d_grids_that_all_end_inside_the_search(synthetic):
    """An error that gives the extent of the search, the stations' box and
    ``margin`` around it."""
    ds = synthetic
    small = nll.travel_time_grids(ds.inventory, ds.model, margin=1000.0)
    with pytest.raises(ValueError, match=r"^grids: none reaches all") as error:
        nll.locate(ds.catalog, ds.inventory, grids=small)
    frame = G.projection_of(small[0])
    where = np.array([(s.latitude, s.longitude) for net in ds.inventory for s in net])
    for name, v in zip("xy", frame.to_xy(*where.T), strict=True):
        low, high = re.search(rf"{name} (\S+) to (\S+) m", str(error.value)).groups()
        assert float(low) == pytest.approx(min(v) - 30000.0, abs=1.0)
        assert float(high) == pytest.approx(max(v) + 30000.0, abs=1.0)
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
    kw = dict(grid_spacing=1000.0, settings={"grid_mode": mode})
    every = nll.travel_time_grids(ds.inventory, ds.model, **kw, angles=True)
    labels = sorted({g.attrs["station"] for g in every})[:3]
    some = nll.travel_time_grids(
        ds.inventory, ds.model, labels=labels, **kw, angles=True
    )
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


def test_scatter_count():
    """As in NLLoc, each cell's share of ``num_scatter`` is rounded at random:
    at most ``num_scatter`` samples, and about as many."""
    grids = small_grids()
    hypos = [
        (2000.0, -1500.0, 6000.0),
        (-3000.0, 2000.0, 4000.0),
        (1000.0, 1000.0, 8000.0),
    ]
    arrays = pick_arrays(grids, hypos, [500.0, 900.0, 1300.0])
    kw = dict(grids=grids, keep_scatter=True)
    for method in ("EDT_OT_WT", "GAU_ANALYTIC"):
        out = locate_arrays(**arrays, method=method, **kw)
        counts = np.bincount(out["scatter_event"], minlength=3)
        assert np.all(counts > 940) and np.all(counts <= 1000), counts


def test_search_grid_above_the_travel_time_grids():
    """A search grid reaching above the travel-time grids drops every pick
    as ``grid_too_small``, and the event is not located for that reason."""
    grids = small_grids()
    arrays = pick_arrays(grids, [(2000.0, -1500.0, 6000.0)], [500.0])
    top = min(G.geometry(g)[0][-1] for g in grids)
    high = (SEARCH[0], [*SEARCH[1][:2], top - 2.0], SEARCH[2])
    res = locate_arrays(**arrays, grids=grids, search_grid=high)
    assert _nll.REASONS[int(res["reason"][0])] == "grid_too_small"
    assert {_nll.DROP_REASONS[int(r)] for r in res["dropped_reason"]} == {
        "grid_too_small"
    }
    assert len(res["dropped_pick"]) == len(arrays["station"])


def test_phase_codes_select_grids(synthetic):
    """A Pn pick uses a Pn grid, and a Pg pick the P grid through the phase
    ids."""
    ds = synthetic
    grids = nll.travel_time_grids(
        ds.inventory,
        ds.model,
        settings={"projection": PROJECTION},
        angles=True,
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
        out = nll.locate(cat[:1], ds.inventory, grids=[*grids, *pn]).catalog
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
    out = nll.locate(cat[:1], ds.inventory, grids=grids).catalog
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
    east/north errors. The cells differ between the frames, hence the
    tolerances."""
    ds = synthetic
    inv = {s.code: s for s in ds.inventory[0]}
    east = {k for k, s in inv.items() if s.longitude > -119.98}
    cat = to_catalog(ds.catalog[:2])
    for e in cat:
        e.picks = [p for p in e.picks if p.waveform_id.station_code in east]
    out = []
    for rot in (0.0, 30.0):
        proj = Projection.from_trans(f"AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 {rot}")
        grids = nll.travel_time_grids(
            ds.inventory,
            ds.model,
            settings={"projection": proj},
            depth_max=30000.0,
            angles=True,
        )
        located = nll.locate(
            cat,
            ds.inventory,
            grids=grids,
            settings={
                "method": "GAU_ANALYTIC",
                "num_scatter": 20000,
                "max_num_nodes": 100000,
            },
        ).catalog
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
        settings={"projection": PROJECTION, "grid_mode": "3D"},
        grid_spacing=1000.0,
        margin=5000.0,
        depth_max=10000.0,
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
    with pytest.raises(ValueError, match="grid_mode"):
        nll.travel_time_grids(sta, MODEL, settings={"grid_mode": "1D"})
    with pytest.raises(ValueError, match=r"not among the stations: \['nope'\]"):
        nll.travel_time_grids(sta, MODEL, labels=["XX_S00_--", "nope"], angles=True)
    with pytest.raises(ValueError, match="no stations"):
        nll.travel_time_grids(sta, MODEL, labels=[], angles=True)
    with pytest.raises(ValueError, match="phases: must have"):
        nll.travel_time_grids(sta, MODEL, phases=[], angles=True)
    # a station below the grid fails alone
    deep = sta.assign(depth=[0.0] * 7 + [50000.0])
    with pytest.warns(FitFailedWarning, match="XX_S07_--"):
        grids = nll.travel_time_grids(
            deep, MODEL, depth_max=10000.0, phases=["P"], angles=True
        )
    assert len(grids) == 2 * 7
    # default projection: centred on the stations
    g = nll.travel_time_grids(
        sta, MODEL, depth_max=5000.0, grid_spacing=1000.0, phases=["S"], angles=True
    )[0]
    p = G.projection_of(g)
    assert p.kind == "tmerc" and p.rotation == 0.0
    assert (p.latitude, p.longitude) == pytest.approx((40.0, -120.0), abs=0.05)
    with pytest.raises(TypeError, match=r"LayeredModel\(\), a table .* or the path"):
        nll.travel_time_grids(sta, 1, angles=True)
    # transverse Mercator: stations beyond its domain (85 degrees from the
    # central meridian on the equator) are refused
    tm = Projection.from_trans("TRANS_MERC WGS-84 40 -120 0")
    assert (
        len(
            nll.travel_time_grids(
                sta,
                MODEL,
                settings={"projection": tm},
                depth_max=5000.0,
                angles=True,
            )
        )
        == 2 * 16
    )
    with pytest.raises(ValueError, match=r"domain .*\['XX_S00_--'\]"):
        nll.travel_time_grids(
            sta.assign(latitude=[0.0] + [40.0] * 7, longitude=[-35.0] + [-120.0] * 7),
            MODEL,
            settings={"projection": tm},
            angles=True,
        )


def test_travel_time_grids_of_both_phases(tmp_path):
    """P and S grids in one call: phase-major, each result with its station
    (the binding test compares the call with one phase at a time). A bad mode
    fails before any work."""
    sta = stations()
    labels = [f"XX_S{i:02d}_--" for i in range(8)]
    kw = dict(grid_spacing=1000.0, depth_max=10000.0, margin=5000.0)
    grids = nll.travel_time_grids(sta, MODEL, **kw, angles=True)
    assert list(by_station(grids)) == [(k, p) for p in "PS" for k in labels]
    out = tmp_path / "grids"
    with pytest.raises(ValueError, match="grid_mode"):
        nll.travel_time_grids(
            sta, MODEL, directory=out, **kw, settings={"grid_mode": "4D"}
        )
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
        settings={"corr_len": 20000.0},
    )
    assert np.all(np.isfinite(corr["hypocenter"]))
    assert np.any(corr["arrival_weight"] != plain["arrival_weight"])
    shift = np.hypot(*(corr["hypocenter"] - plain["hypocenter"])[:, :2].T)
    assert np.all(shift < 2000.0) and np.any(shift > 0)


def test_travel_time_grids_to_a_directory(tmp_path):
    """Grids written as they finish and returned memory-mapped; the same
    values as in memory, for any memory budget."""
    sta = stations()
    kw = dict(grid_spacing=1000.0, depth_max=10000.0)
    frame = {"projection": PROJECTION}
    mem = nll.travel_time_grids(sta, MODEL, **kw, settings=frame, angles=True)
    with pytest.warns(FitFailedWarning, match="XX_S07_--"):
        files = nll.travel_time_grids(
            sta.assign(depth=[0.0] * 7 + [50000.0]),
            MODEL,
            directory=tmp_path / "grids",
            settings={"max_memory": 0} | frame,
            **kw,
            angles=True,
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
    again = nll.travel_time_grids(
        sta, MODEL, directory=tmp_path / "grids", settings=frame, **kw
    )
    assert {g.attrs["grid_type"] for g in again} == {"TIME2D"}
    assert not list((tmp_path / "grids").glob("*.angle.*"))
    with pytest.raises(ValueError, match="max_memory"):
        nll.travel_time_grids(sta, MODEL, settings={"max_memory": -1}, **kw)
    with pytest.raises(ValueError, match="file name"):
        nll.travel_time_grids(
            sta.assign(station="a/b"), MODEL, directory=tmp_path, **kw, angles=True
        )
    assert nll.SETTINGS["max_memory"] == 2**31


def test_dataframe_stations_with_locations():
    sta = stations().assign(location="00", channel="HHZ", depth=0.0)
    [g, _] = nll.travel_time_grids(
        sta, MODEL, labels=["XX_S03_00"], phases=["P"], depth_max=5000.0, angles=True
    )
    assert g.attrs["station"] == G.station_label("XX", "S03", "00") == "XX_S03_00"
    assert G.station_label("XX", "S03") == "XX_S03_--"
    # a NonLinLoc label of its own
    assert G.station_label("", "S03") == "S03"
    plain = sta.assign(network="", location="")
    [g] = nll.travel_time_grids(plain, MODEL, labels=["S03"], phases=["P"])
    assert g.attrs["station"] == "S03"


def test_location_samples_are_what_the_errors_come_from(synthetic, located):
    """The samples of an event have the standard deviations that `locate()`
    gives it, and lie around its place."""
    ds = synthetic
    out = nll.location_samples(ds.catalog, ds.inventory, ds.model)
    assert list(out) == ["event_id", "latitude", "longitude", "depth"]
    events = {str(e.resource_id): e.preferred_origin() for e in located[0]}
    assert list(out["event_id"].unique()) == list(events)
    for name, samples in out.groupby("event_id"):
        o = events[name]
        assert 900 < len(samples) <= 1000
        got = samples[["latitude", "longitude", "depth"]].to_numpy()
        # in m on the map, whose degrees are not quite those of the errors
        frame = as_projection(re.search(r"\((.*)\)", o.comments[1].text)[1])
        spread = np.std([*frame.to_xy(*got[:, :2].T), got[:, 2]], axis=1)
        want = [
            o[f"{c}_errors"].uncertainty for c in ("longitude", "latitude", "depth")
        ]
        degree = np.array([math.cos(math.radians(o.latitude)), 1.0]) * M_PER_DEG
        np.testing.assert_allclose(spread, want * np.append(degree, 1.0), rtol=1e-6)
        far = np.abs(got.mean(axis=0) - [o.latitude, o.longitude, o.depth])
        assert np.all(far < got.std(axis=0))
    # the options and settings of locate, and the same samples again
    some = dict(settings={"num_scatter": 50}, min_picks=33)
    few = nll.location_samples(
        ds.catalog[:1], ds.inventory, ds.model, settings={"num_scatter": 50}
    )
    assert 30 < len(few) <= 50
    again = nll.location_samples(ds.catalog, ds.inventory, ds.model)
    pd.testing.assert_frame_equal(out, again)
    # none of an event that is not located, or that has no picks
    with pytest.warns(LocationFailedWarning, match=r"6 event.*fewer than min_picks"):
        none = nll.location_samples(ds.catalog, ds.inventory, ds.model, **some)
    with pytest.warns(EventSkippedWarning, match="without usable picks"):
        bare = nll.location_samples(Catalog([Event()]), ds.inventory, ds.model)
    empty = nll.location_samples(ds.catalog[:0], ds.inventory, ds.model)
    with pytest.raises(ValueError, match="num_scatter must be above 0"):
        nll.location_samples(
            Unreadable(), ds.inventory, ds.model, settings={"num_scatter": 0}
        )
    for table in (none, bare, empty):
        assert len(table) == 0
        pd.testing.assert_series_equal(table.dtypes, out.dtypes)


def test_settings_come_from_rust():
    assert nll.SETTINGS["method"] == "EDT_OT_WT"
    assert nll.SETTINGS["init_num_cells"] == (10, 10, 5)
    # the Rust values, lists frozen to tuples
    for k, v in (_nll.DEFAULTS | _nll.GRID_DEFAULTS).items():
        if k not in ("min_picks", "model_uncertainty", "vp_vs_ratio"):
            assert nll.SETTINGS[k] == Defaults({k: v})[k]


def test_invalid_arguments(synthetic):
    ds = synthetic
    for bad, match in [
        ({"method": "L1"}, "method: "),
        ({"init_num_cells": (0, 1, 1)}, "init_num_cells"),
        ({"grid_mode": "3D"}, "grid_mode"),  # (of travel_time_grids alone)
        ({"nonsense": 1}, "nonsense"),
    ]:
        with pytest.raises(ValueError, match=match):
            nll.locate(ds.catalog, ds.inventory, ds.model, settings=bad)
    with pytest.raises(ValueError, match="corr_len"):
        nll.travel_time_grids(ds.inventory, ds.model, settings={"corr_len": 1.0})
    with pytest.raises(TypeError):
        nll.locate(ds.catalog, ds.inventory, ds.model, nonsense=1)


def test_legacy_flag_changes_only_the_documented_values(synthetic):
    """``legacy.locate`` reproduces the original's Vp/Vs estimate (pair 0
    left out, ``B`` not squared); the location is unchanged."""
    ds = synthetic
    noisy = make_synthetic(pick_noise=0.05, seed=3)
    _, new = with_arrays(nll.locate, noisy.catalog, noisy.inventory, noisy.model)
    _, old = with_arrays(nll.legacy.locate, noisy.catalog, noisy.inventory, noisy.model)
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
    kw = dict(model_uncertainty=(0.0, 0.0, 0.0))
    small = nll.locate(cat, ds.inventory, ds.model, pick_uncertainty=0.01, **kw).catalog
    large = nll.locate(cat, ds.inventory, ds.model, pick_uncertainty=0.2, **kw).catalog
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


def test_each_method_has_its_model_error(synthetic):
    """``model_uncertainty`` for the EDT methods and ``sigma_time`` for
    ``GAU_ANALYTIC``: the other one is an error, before the catalog is read."""
    ds = synthetic
    gauss = {"method": "GAU_ANALYTIC"}
    for kw, match in (
        (dict(settings={"sigma_time": 0.5}), "'sigma_time' .* give model_unc"),
        (dict(settings={"sigma_time": 0.5, "method": "EDT"}), "'sigma_time' has no"),
        (
            dict(settings=gauss, model_uncertainty=(0.05, 0.1, 2.0)),
            "^model_uncertainty: .* give sigma_time",
        ),
        (dict(model_uncertainty=False), "model_uncertainty: expected"),
    ):
        with pytest.raises((ValueError, TypeError), match=match):
            nll.locate(Unreadable(), ds.inventory, ds.model, **kw)

    def error(**kw):
        out = nll.locate(ds.catalog[:1], ds.inventory, ds.model, **kw).catalog
        return out[0].preferred_origin().depth_errors.uncertainty

    small, large = (
        [
            error(model_uncertainty=(0.0, v, v)),
            error(settings=gauss | {"sigma_time": v}),
        ]
        for v in (0.05, 0.5)
    )
    assert large[0] > 2 * small[0] and large[1] > 2 * small[1]


def test_what_has_no_effect_is_an_error(synthetic):
    ds = synthetic
    box = {"search_grid": SEARCH}
    grids = small_grids()
    model3 = examples.load("synthetic3d").model
    layered, three = dict(velocity_model=ds.model), dict(velocity_model=model3)
    for kw, name in (
        (dict(grids=grids, grid_spacing=100.0), "grid_spacing: "),
        (dict(**layered, settings=box, margin=1.0), "margin: "),
        (dict(**layered, settings=box, depth_max=9000.0), "depth_max: "),
        (dict(grids=grids, settings=box, depth_max=9000.0), "depth_max: "),
        (dict(**layered, settings=box | {"search_spacing": 9.0}), ".*search_spacing"),
        (dict(**three, margin=1.0), "margin: "),
        (dict(**three, grid_spacing=100.0), "grid_spacing: "),
        (dict(grids=small_grids("3D"), margin=1.0), "margin: "),
    ):
        with pytest.raises(ValueError, match=f"^{name}.*has no effect with"):
            nll.locate(Unreadable(), ds.inventory, **kw)
    for model, kw, name in (
        (model3, dict(settings={"grid_mode": "3D"}), ".*grid_mode"),
        (model3, dict(depth_max=1e4), "depth_max: "),
        (model3, dict(depth_min=0.0), "depth_min: "),
    ):
        with pytest.raises(ValueError, match=f"^{name}.*has no effect with"):
            nll.travel_time_grids(ds.inventory, model, **kw)


def test_the_search_reaches_margin_and_max_depth(synthetic, monkeypatch):
    """Exactly, for a model and for grids alike, and it begins one to two
    ``search_spacing`` above the highest station."""
    ds = synthetic
    seen = []
    real = _nll.locate
    monkeypatch.setattr(_nll, "locate", lambda *a, **k: seen.append(k) or real(*a, **k))
    grids = nll.travel_time_grids(ds.inventory, ds.model, grid_spacing=1000.0)
    kw = dict(margin=20250.0, depth_max=20500.0)
    nll.locate(ds.catalog[:1], ds.inventory, ds.model, grid_spacing=1000.0, **kw)
    nll.locate(ds.catalog[:1], ds.inventory, grids=grids, **kw)
    lat, lon = channel_table(ds.inventory)[["latitude", "longitude"]].to_numpy().T
    x, y = seen[0]["projection"].to_xy(lat, lon)
    highest = channel_table(ds.inventory)["elevation"].max()
    for k in seen:
        first, step = np.array(k["search_origin"]), np.array(k["search_spacing"])
        last = first + (np.array(k["search_shape"]) - 1) * step
        want = [min(x) - 20250.0, min(y) - 20250.0]
        np.testing.assert_allclose(first[:2], want, atol=1e-6)
        assert 1000.0 <= -highest - first[2] <= 2000.0 and np.all(step <= 1000.0)
        want = [max(x) + 20250.0, max(y) + 20250.0, 20500.0]
        np.testing.assert_allclose(last, want, atol=1e-6)


def test_grids_are_those_of_the_stations():
    """Grids of another place of a station, and two for one station and phase,
    are errors, and so are none."""
    grids, sta = small_grids(), stations()
    cat = make_synthetic(n_events=1).catalog
    picks = cat[0].picks[:4]
    for pick, code in zip(picks, sta["station"], strict=False):
        pick.waveform_id.network_code, pick.waveform_id.station_code = "XX", code
    cat[0].picks = picks
    moved = sta.assign(latitude=sta["latitude"] + 0.01 * (sta["station"] == "S01"))
    up = sta.assign(elevation=sta["elevation"] + 5.0 * (sta["station"] == "S01"))
    unused = sta.assign(latitude=sta["latitude"] + 0.01 * (sta["station"] == "S07"))
    for given, off in ((moved, r"111\d"), (up, "5")):
        with pytest.raises(ValueError, match=f"XX_S01_-- are of a place {off} m from"):
            nll.locate(cat, given, grids=grids)
    # the former place is of no use to the picks of the new one
    split = pd.Timestamp(picks[0].time.datetime) - pd.Timedelta("1h")
    both = [sta.assign(time_max=split), moved.assign(time_min=split)]
    with pytest.raises(ValueError, match=r"XX_S01_-- are of a place 111\d m from"):
        nll.locate(cat, pd.concat(both), grids=grids)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        kw = dict(margin=5000.0, depth_max=14000.0)
        nll.locate(cat, unused, grids=grids, **kw)  # (S07 has no picks)
    times = small_grids(angles=False)
    with pytest.raises(ValueError, match="grids: there are two of station XX_S00_--"):
        nll.locate(cat, sta, grids=[*times, *times])
    with pytest.raises(ValueError, match="grids: there are no travel-time grids"):
        nll.locate(cat, sta, grids=[])


@pytest.mark.parametrize("spacing, bottom", [(200.0, 18000.0), (300.0, 12000.0)])
def test_the_search_ends_at_the_last_node_of_the_grids(spacing, bottom):
    """Rounding of the last depth does not take the search out of the grids."""
    ds = make_synthetic(n_events=1)
    kw = dict(grid_spacing=spacing, depth_max=bottom)
    grids = nll.travel_time_grids(ds.inventory, ds.model, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        one, two = (
            nll.locate(ds.catalog, ds.inventory, grids=grids, **kw)
            .catalog[0]
            .preferred_origin()
            for kw in ({}, {"depth_max": bottom})
        )
    assert one.depth == two.depth


def test_every_reason_has_words():
    assert set(_WHY) == set(_nll.REASONS.values()) - {"none"}


def test_an_event_whose_phases_are_left_out(synthetic):
    """`phase_ids` can take all picks of an event; the others are located."""
    cat = to_catalog(synthetic.catalog[:2])
    for pick in cat[0].picks:
        pick.phase_hint = "Pg" if pick.phase_hint == "P" else "Sg"
    ids = [("$", ["Pg", "Sg"]), *nll.SETTINGS["phase_ids"]]
    with pytest.warns(SeisWarning):
        out = nll.locate(
            cat, synthetic.inventory, synthetic.model, settings={"phase_ids": ids}
        ).catalog
    said = "NonLinLoc: not located (no usable picks)"
    assert [c.text for c in out[0].comments] == [said]
    assert str(out[1].preferred_origin().method_id).endswith("nonlinloc")


def test_time_uncertainty(synthetic):
    """About as large as the origin times are wrong with noisy picks, and larger
    with fewer; none without samples."""
    noisy = make_synthetic(n_events=40, pick_noise=0.05, seed=3)
    args = noisy.inventory, noisy.model
    out = T.to_tables(nll.locate(noisy.catalog, *args).catalog).origins.query(
        "preferred"
    )
    at = noisy.truth.set_index("event_id").loc[out["event_id"], "time"]
    at = pd.to_datetime(at.astype(str)).dt.tz_localize(None).to_numpy()
    wrong = np.abs((out["time"].to_numpy() - at) / np.timedelta64(1, "s"))
    sigma = out["time_uncertainty"].to_numpy()
    assert (out["time_confidence_level"] == 68.27).all()
    assert np.mean(wrong < sigma) > 0.6 and np.all(wrong < 4 * sigma)
    assert 0.01 < np.median(sigma) < 0.2
    few = to_catalog(noisy.catalog[:1])
    few[0].picks = few[0].picks[:5]
    o = nll.locate(few, *args).catalog[0].preferred_origin()
    assert o.time_errors.uncertainty > 1.5 * sigma[0]
    none = nll.locate(noisy.catalog[:1], *args, settings={"num_scatter": 0}).catalog
    assert none[0].preferred_origin().time_errors.uncertainty is None


@pytest.mark.parametrize("n", [1, 3])
def test_too_few_samples_for_a_covariance(synthetic, n):
    """The uncertainties come from the cells of the search, as without samples."""
    ds = synthetic
    few, none = (
        nll.locate(ds.catalog[:1], ds.inventory, ds.model, settings={"num_scatter": v})
        .catalog[0]
        .preferred_origin()
        for v in (n, 0)
    )
    assert few.depth_errors.uncertainty == none.depth_errors.uncertainty > 0
    assert few.origin_uncertainty == none.origin_uncertainty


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
        data.inventory, data.model, grid_spacing=1000.0, depth_max=60000.0
    )

    def hypocentres(rows):
        catalog = data.catalog.replace(picks=rows)
        out = nll.locate(catalog, data.inventory, grids=grids).catalog
        best = out.origins[out.origins["preferred"].astype(bool)]
        return best.set_index("event_id")[["latitude", "longitude", "depth", "time"]]

    want = hypocentres(picks)
    pd.testing.assert_frame_equal(hypocentres(picks[::-1]), want, check_exact=True)


def test_station_frame_dataframe():
    """Station DataFrames with elevation in m and burial depth in m."""
    sta = stations()
    assert isinstance(sta, pd.DataFrame)
    g = nll.travel_time_grids(
        sta.assign(depth=[100.0] + [0.0] * 7),
        MODEL,
        labels=["XX_S00_--"],
        phases=["P"],
        depth_max=5000.0,
        angles=True,
    )
    assert g[0].attrs["source"][2] == pytest.approx(-200.0)
    assert math.isfinite(G.travel_time(g, 0.0, 0.0, 3000.0))


def test_input_untouched(synthetic):
    """The input is untouched and the result's events are new objects."""
    ds = synthetic
    cat = to_catalog(ds.catalog[:2])
    before = [(len(e.origins), e.preferred_origin_id) for e in cat]
    out = nll.locate(cat, ds.inventory, ds.model).catalog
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
        {"model_uncertainty": (-1.0, 0.0, 1.0)},
        {"min_picks": -1},
        {"settings": {"method": "L1"}},
        {"settings": {"max_num_nodes": -1}},
        {"pick_uncertainty": 0.0},
        {"pick_uncertainty": -1.0},
        {"pick_uncertainty": math.inf},
        {"settings": {"search_spacing": math.nan}},
        {"grid_spacing": -1.0},
        {"margin": -1.0},
        {"depth_max": math.inf},
        {"settings": {"search_grid": ([0, 1, 1], [0.0] * 3, [1.0] * 3)}},
        {"settings": {"projection": "TRANS NONSENSE"}},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            nll.locate(Unreadable(), ds.inventory, ds.model, **kwargs)
    with pytest.raises(TypeError, match="ObsPy Catalog"):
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
    cat = nll.locate(ds.catalog, ds.inventory, ds.model).catalog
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
    S picks without S grids are dropped."""
    grids = small_grids()
    p_only = grids.select(phase="P")
    truth = (2000.0, -1500.0, 6000.0)
    picks = pick_arrays(grids, [truth], [500.0])
    off = locate_arrays(**picks, grids=p_only)
    assert list(off["status"]) == [0] and len(off["dropped_pick"]) == 8
    on = locate_arrays(**picks, grids=p_only, vp_vs_ratio=1.75)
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
    both = locate_arrays(**picks, grids=grids, search_grid=SEARCH)
    np.testing.assert_allclose(on["hypocenter"], both["hypocenter"], atol=0.01)
    assert on["rms"][0] == pytest.approx(both["rms"][0], rel=1e-3)
    for bad in (0.0, -1.0, math.nan, "x"):
        with pytest.raises(ValueError, match="vp_vs_ratio"):
            locate_arrays(**picks, grids=p_only, search_grid=SEARCH, vp_vs_ratio=bad)


def test_locate_with_vp_vs_ratio_computes_p_grids_only(synthetic):
    """``locate`` with ``vp_vs_ratio`` computes P grids only, as a control
    file with ``GTFILES ... P`` and a positive ``VpVsRatio``; the model's
    own ratio locates as its S grids do."""
    first = synthetic.model.at(depth=0.0)
    ratio = first["vp"] / first["vs"]
    p_only = synthetic.model.replace(vs=None)
    _, res = with_arrays(
        nll.locate,
        synthetic.catalog,
        synthetic.inventory,
        p_only,
        vp_vs_ratio=ratio,
    )
    assert res is not None and len(res["dropped_pick"]) == 0
    _, plain = with_arrays(
        nll.locate, synthetic.catalog, synthetic.inventory, synthetic.model
    )
    assert plain is not None
    np.testing.assert_allclose(res["hypocenter"], plain["hypocenter"], atol=0.3)
    with pytest.MonkeyPatch.context() as patch:
        seen = {}
        patch.setattr(
            _nll,
            "locate",
            lambda *a, _real=_nll.locate, **kw: seen.update(kw) or _real(*a, **kw),
        )
        nll.locate(synthetic.catalog, synthetic.inventory, p_only, vp_vs_ratio=1.7)
    assert set(seen["grid_phase"]) == {"P"}


def test_a_station_below_the_search(synthetic):
    """The travel times reach down to it."""
    ds = synthetic
    stations = channel_table(ds.inventory)
    stations.loc[stations["station"] == "S000", "elevation"] = -42000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", PickSkippedWarning)
        _, res = with_arrays(nll.locate, ds.catalog[:1], stations, ds.model)
    assert res["used_phase_count"].tolist() == [32]


def test_a_model_without_s_velocities_takes_a_ratio(synthetic, tmp_path):
    """A table or a file with P velocities alone locates as with S velocities by
    the same ratio."""
    ds = synthetic
    p_only = ds.model.to_frame().drop(columns="vs")
    path = tmp_path / "model.csv"
    p_only.to_csv(path, index=False)
    kw = dict(vp_vs_ratio=1.75, grid_spacing=1000.0)
    with_vs = p_only.assign(vs=p_only["vp"] / 1.75)
    want = nll.locate(
        ds.catalog[:1], ds.inventory, with_vs, grid_spacing=1000.0
    ).catalog
    for model in (p_only, path):
        got = nll.locate(ds.catalog[:1], ds.inventory, model, **kw).catalog
        a, b = got[0].preferred_origin(), want[0].preferred_origin()
        assert str(a.method_id).endswith("nonlinloc") and a is not b
        assert (a.time, a.latitude, a.depth) == (b.time, b.latitude, b.depth)
        with pytest.raises(ValueError, match=r"^S picks need vs, .*vp_vs_ratio$"):
            nll.locate(ds.catalog[:1], ds.inventory, model)


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_a_file_is_as_the_same_table_in_memory(synthetic, tmp_path, suffix):
    ds = synthetic
    path = tmp_path / f"model.{suffix}"
    getattr(ds.model.to_frame(), f"to_{suffix}")(path, index=False)
    a, b = (
        nll.locate(ds.catalog[:1], ds.inventory, m, grid_spacing=1000.0)
        .catalog[0]
        .preferred_origin()
        for m in (ds.model, path)
    )
    assert str(a.method_id).endswith("nonlinloc")
    assert (a.time, a.latitude, a.depth) == (b.time, b.latitude, b.depth)


def test_a_crh_file_takes_the_ratio(synthetic, tmp_path):
    """It has P velocities alone, in the file's km: as such a table does."""
    ds = synthetic
    path = tmp_path / "model.crh"
    table = ds.model.to_frame()[["depth_min", "vp"]]
    rows = zip(table["vp"] / 1e3, table["depth_min"] / 1e3, strict=True)
    path.write_text("TEST\n" + "".join(f"{v:.2f} {z:.2f}\n" for v, z in rows))
    kw = dict(vp_vs_ratio=1.7, grid_spacing=1000.0)
    a, b = (
        nll.locate(ds.catalog[:1], ds.inventory, m, **kw).catalog[0].preferred_origin()
        for m in (table, path)
    )
    assert str(a.method_id).endswith("nonlinloc")
    assert (a.time, a.latitude, a.depth) == (b.time, b.latitude, b.depth)


def _network(width: float, n: int = 6) -> pd.DataFrame:
    """Stations at sea level in a network ``width`` m wide from west to east."""
    x = np.linspace(-0.5, 0.5, n) * width
    y = np.resize([0.3, -0.35, 0.1], n) * width
    lat, lon = as_projection(
        Projection.from_proj("aeqd", "WGS84", 40.0, -110.0)
    ).to_latlon(x, y)
    codes = [f"S{i}" for i in range(n)]
    return pd.DataFrame(
        dict(network="XX", station=codes, latitude=lat, longitude=lon, elevation=0.0)
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [(5000.0, 100.0), (200.0, 20.0), (25_000.0, 500.0), (100_000.0, 500.0)],
)
def test_default_spacing_follows_the_network(width, expected):
    """A fiftieth of the width, from 20 to 500 m, for grids and locations."""
    kw = dict(phases=["P"], margin=1000.0, depth_max=2000.0, labels=["XX_S0_--"])
    grid = nll.travel_time_grids(_network(width), MODEL, **kw)[0]
    spacing = np.diff(grid.get_array("depth"))
    assert np.allclose(spacing, expected, rtol=1e-3)
    if expected == 500.0:
        assert np.all(spacing == 500.0)


def test_default_spacing_of_one_station_and_of_3d_grids():
    """500 m where there is no width, and for 3D grids of a layered model."""
    kw = dict(phases=["P"], margin=2000.0, depth_max=2000.0)
    one = nll.travel_time_grids(_network(5000.0)[:1], MODEL, **kw)[0]
    three = [
        nll.travel_time_grids(
            _network(5000.0), MODEL, settings={"grid_mode": mode}, **kw
        )[0]
        for mode in ("3D", "GRID3D")
    ]
    for grid in (one, *three):
        assert np.allclose(np.diff(grid.get_array("depth")), 500.0)


def test_shallow_events_of_a_small_network():
    """Events 450 m under a network 2.2 km wide are found there, not in the air;
    legacy mode keeps the spacing of 500 m."""
    stations = _network(2200.0, 8)
    model = LayeredModel(
        depth_min=[0, 150, 520], vp=[2200, 3400, 4200], vs=[1100, 1900, 2400]
    )
    kw = dict(grid_spacing=5.0, margin=1000.0, depth_max=1500.0)
    grids = nll.travel_time_grids(stations, model, **kw)
    projection = as_projection(Projection.from_proj("aeqd", "WGS84", 40.0, -110.0))
    x, y = projection.to_xy(stations["latitude"], stations["longitude"])
    start, rows = pd.Timestamp("2030-01-01"), []
    depths = {"a": 300.0, "b": 450.0, "c": 600.0}
    for event, depth in depths.items():
        for name, distance in zip(
            stations["station"], np.hypot(x - 100.0, y + 50.0), strict=True
        ):
            for phase in "PS":
                grid = grids.select(station=f"XX_{name}_--", phase=phase)[0]
                time = _time_at(grid, distance, depth)
                rows.append(
                    (event, "XX", name, phase, start + pd.Timedelta(time, "s"), 0.004)
                )
    names = ["event_id", "network", "station", "phase_hint", "time", "uncertainty"]
    picks = {"picks": pd.DataFrame(rows, columns=names)}
    found = nll.locate(picks, stations, model).catalog.origins.set_index("event_id")[
        "depth"
    ]
    for event, depth in depths.items():
        assert abs(found[event] - depth) < 60.0
    # the spacing of each: that of the tables, and the original's
    tables = nll.travel_time_grids(stations, model, phases=["P"])[0]
    spacing = float(np.diff(tables.get_array("depth"))[0])
    given = nll.locate(picks, stations, model, grid_spacing=spacing).catalog.origins
    assert np.allclose(given["depth"], found.to_numpy(), atol=1e-6)
    legacy = nll.legacy.locate(picks, stations, model).catalog.origins["depth"]
    wide = nll.legacy.locate(picks, stations, model, grid_spacing=500.0).catalog.origins
    assert np.array_equal(legacy, wide["depth"])
    assert (legacy - found.to_numpy()).abs().max() > 100.0


def _time_at(grid, distance: float, depth: float) -> float:
    """The travel time (s) at a place, linear between the nodes of a 2D grid."""
    r, z = grid.get_array("distance"), grid.get_array("depth")
    times = np.asarray(grid.transpose("distance", "depth").data)
    column = [np.interp(distance, r, times[:, k]) for k in range(len(z))]
    return float(np.interp(depth, z, column))


@pytest.mark.parametrize(
    "moho, scale, down, options, within",
    [
        (25e3, 1.0, 0.0, {"depth_max": 15e3}, 200.0),
        (45e3, 1.0, 0.0, {}, 200.0),
        # stations in a mine that is deeper than they are far apart
        (100.0, 0.004, 3e3, {"depth_max": 3060.0, "margin": 100.0}, 15.0),
    ],
)
def test_the_bottom_of_the_search_does_not_cut_the_rays(
    moho, scale, down, options, within
):
    """An event above a refractor that is below the search: the first arrivals at the
    far stations run along it."""
    v = {"P": (6000.0, 8000.0), "S": (3464.0, 4619.0)}
    model = LayeredModel(depth_min=[0.0, down + moho], vp=v["P"], vs=v["S"])
    x = np.r_[np.tile([6 * moho, 8 * moho], 5), 12e3 * scale, 15e3 * scale]
    az = np.radians(np.r_[np.arange(0, 360, 36), 45, 180])
    lat, lon = PROJECTION.to_latlon(x * np.sin(az), x * np.cos(az))
    codes = {"network": "XX", "station": [f"S{i:02d}" for i in range(len(x))]}
    places = {"latitude": lat, "longitude": lon, "elevation": -down}
    stations = pd.DataFrame(codes | places)
    source, start, picks = 8000.0 * scale, pd.Timestamp("2024-01-01"), []
    for phase, (upper, lower) in v.items():
        slowness = np.sqrt(upper**-2 - lower**-2)
        head = x / lower + (2 * moho - source) * slowness
        time = np.minimum(np.hypot(x, source) / upper, head)
        assert (head < np.hypot(x, source) / upper).sum() == 10
        time = start + pd.to_timedelta(time, unit="s")
        picks.append(
            pd.DataFrame(codes | {"event_id": "e", "phase_hint": phase, "time": time})
        )
    found = nll.locate(pd.concat(picks), stations, model, **options)
    origin = found.catalog.origins.query("preferred").iloc[0]
    assert abs(origin["depth"] - down - source) < within
    assert origin["standard_error"] < max(0.1 * scale, 0.002)
