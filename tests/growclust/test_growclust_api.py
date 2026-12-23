"""The ObsPy-level ``seis.locate.growclust`` API against synthetic truth."""

from __future__ import annotations

import copy
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from growclust_helpers import COMMENT, cluster_arrays, small_tables, with_arrays
from obspy import Catalog, UTCDateTime
from obspy.core.event import Comment, Event, FocalMechanism, Origin
from seis._seis import growclust as _growclust
from shared import Unreadable, make_synthetic

from seis import locate
from seis.core import _warn, to_obspy
from seis.core import tables as T
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.locate import catalog_differential_times
from seis.locate.growclust import (
    relocate,
    relocate_arrays,
    table_grid,
    travel_time_tables,
)
from seis.warnings import (
    DifferentialTimeSkippedWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    OutsideModelWarning,
    SeisWarning,
)

#: Metres per degree of latitude (a 6371 km sphere).
DEG = 111194.92664455873
#: The synthetic catalog is off by about 2000 m, more than GrowClust's
#: default 2000 m limits on cluster shifts allow, so they are relaxed.
SHIFTS = {"hshiftmax": 10000.0, "vshiftmax": 10000.0}


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic(
        n_events=12, event_radius=2000.0, depth_range=(8000.0, 10000.0), seed=5
    )


@pytest.fixture(scope="module")
def dts(dataset):
    return catalog_differential_times(dataset.catalog).assign(cc=1.0)


def offsets(lat, lon, dep):
    """East, north and down offsets (m) from the mean location."""
    lat, lon, dep = (np.asarray(v, dtype=float) for v in (lat, lon, dep))
    coslat = np.cos(np.radians(lat.mean()))
    xyz = np.column_stack(
        [(lon - lon.mean()) * DEG * coslat, (lat - lat.mean()) * DEG, dep - dep.mean()]
    )
    return xyz


def origins(cat):
    o = [e.preferred_origin() for e in cat]
    return (
        [x.latitude for x in o],
        [x.longitude for x in o],
        [x.depth for x in o],
    )


def test_recovers_true_relative_locations(dataset, dts):
    cat = relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    truth = dataset.truth
    true = offsets(truth.latitude, truth.longitude, truth.depth)
    before = np.linalg.norm(offsets(*origins(dataset.catalog)) - true, axis=1)
    after = np.linalg.norm(offsets(*origins(cat)) - true, axis=1)
    # The starting catalog is 2000 m off. GrowClust's grid search (L1 norm,
    # 15 shrinking steps) stops within a few hundred metres with exact data.
    assert np.median(before) > 1000.0
    assert np.median(after) < 150.0, after
    assert after.max() < 350.0, after
    # Origin times: offsets from the true times are a common shift.
    true_times = np.array([t.timestamp for t in truth.time])
    times = np.array([e.preferred_origin().time.timestamp for e in cat])
    start = np.array([e.preferred_origin().time.timestamp for e in dataset.catalog])
    assert np.ptp(start - true_times) > 0.5
    assert np.ptp(times - true_times) < 0.03


def test_result_catalog(dataset, dts):
    original = [str(e.preferred_origin_id) for e in dataset.catalog]
    cat, res = with_arrays(
        relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    assert [str(e.preferred_origin_id) for e in dataset.catalog] == original
    assert cat is not dataset.catalog
    ev = res["events"]
    for k, event in enumerate(cat):
        assert len(event.origins) == 2
        o = event.preferred_origin()
        assert o.method_id.id.endswith("growclust")
        m = COMMENT.fullmatch(o.comments[0].text)
        assert m, o.comments[0].text
        assert int(m[1]) == ev["cluster"][k] == 1
        assert int(m[2]) == ev["cluster_size"][k] == 12
        assert int(m[4]) == ev["n_dt_p"][k] > 0
        assert o.origin_uncertainty is None
        assert o.depth == ev["depth"][k]
    assert res["summary"]["n_relocated"] == 12
    assert res["datum"] == 0.0
    assert res["bootstrap"] is None


def test_bootstrap_uncertainties(dataset, dts):
    noisy = dts.copy()
    noisy["dt"] += np.random.default_rng(1).normal(0, 0.01, len(noisy))
    cat, res = with_arrays(
        relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=noisy,
        n_bootstrap=8,
        seed=3,
        samp_type=2,
        **SHIFTS,
    )
    assert res["bootstrap"]["latitude"].shape == (8, 12)
    for k, event in enumerate(cat):
        o = event.preferred_origin()
        h = o.origin_uncertainty.horizontal_uncertainty
        assert h == res["events"]["mad_h"][k]
        assert 0 < h < 1000.0
        # Depth errors in m, the vertical MAD of the arrays (also m;
        # independent of any oracle: a unit slip would be a factor of 1000).
        z = o.depth_errors.uncertainty
        assert z == res["events"]["mad_z"][k]
        assert 0 < z < 1000.0
        assert 0 < o.time_errors.uncertainty < 0.1


def test_unrelocated_and_unusable_events(dataset, dts):
    cat = to_obspy(dataset.catalog)
    # A far event without differential times and an event without origin.
    far = cat[0].copy()
    far.resource_id = "smi:local/far"
    far.origins = [
        Origin(time=far.origins[0].time, latitude=41.0, longitude=-121.0, depth=5000.0)
    ]
    far.preferred_origin_id = far.origins[0].resource_id
    cat.append(far)
    cat.append(Event(resource_id="smi:local/empty"))
    extra = pd.DataFrame(
        {
            "event_id_1": ["smi:local/far", str(cat[0].resource_id)],
            "event_id_2": ["smi:local/nowhere", str(cat[1].resource_id)],
            "network": ["XX", "ZZ"],
            "station": ["S000", "NONE"],
            "location": "",
            "channel": "",
            "phase": "P",
            "dt": [0.1, 0.0],
            "weight": 0.9,
            "cc": 1.0,
            "kind": "ct",
        }
    )
    with pytest.warns(SeisWarning) as record:
        out, res = with_arrays(
            relocate,
            cat,
            dataset.inventory,
            dataset.model,
            differential_times=pd.concat([dts, extra]),
            **SHIFTS,
        )
    # One aggregated warning per kind, naming the stations or events.
    kinds = {type(w.message): str(w.message) for w in record}
    assert len(record) == len(kinds) == 4, [str(w.message) for w in record]
    assert kinds[MissingStationWarning].startswith("1 station(s) without coordinates")
    assert kinds[MissingStationWarning].endswith(": ZZ.NONE")
    assert kinds[DifferentialTimeSkippedWarning].startswith(
        "1 event(s) not in the catalog"
    )
    assert kinds[DifferentialTimeSkippedWarning].endswith(": smi:local/nowhere")
    assert kinds[EventSkippedWarning].startswith("1 event(s) without a usable")
    assert kinds[EventSkippedWarning].endswith(": smi:local/empty")
    assert "1 with no usable differential times" in kinds[LocationFailedWarning]
    assert len(out[12].origins) == 1
    assert out[12].preferred_origin().latitude == 41.0
    assert len(out[13].origins) == 0
    assert res["events"]["cluster_size"][12] == 1


def test_parameters(dataset, dts):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base = relocate(
            dataset.catalog, dataset.inventory, dataset.model, differential_times=dts
        )
        p_only = relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            p_only=True,
            min_cc=0.5,
            max_pair_station_distance=100000.0,
            max_rms=0.3,
            min_pair_cc=0.1,
            min_cc_keep=0.1,
            min_good=4,
            min_ray_parameter=0.0,
            distmax=10000.0,
            distmax2=5000.0,
            nclustshiftmin=20,
            hshiftmax=3000.0,
            vshiftmax=3000.0,
            rmedmax=0.1,
            boxwid=3000.0,
            n_iterations=15,
            norm=1,
            tdifmax=5.0,
            seed=1,
            samp_type=1,
        )
    assert " 0 S differential" in p_only[0].preferred_origin().comments[0].text
    assert " 0 S differential" not in base[0].preferred_origin().comments[0].text
    # One keyword surface: the binding's and the original's names are
    # TypeErrors that name the replacement; params= is a plain unknown keyword.
    for bad, match in [
        ({"rmsmax": 1.0}, "argument 'rmsmax': use max_rms"),
        ({"params": {"distmax": 1.0}}, "argument 'params'$"),
        ({"irelonorm": 2}, "argument 'irelonorm': use norm"),
        ({"iseed": 2}, "argument 'iseed': use seed"),
        (
            {"shallowmode": "flat"},
            "argument 'shallowmode': use shallow",
        ),
        ({"nboot": 2}, "argument 'nboot': use n_bootstrap"),
        ({"nit": 2}, "argument 'nit': use n_iterations"),
        ({"vpvs_factor": 1.7}, "argument 'vpvs_factor': use vp_vs_ratio"),
        ({"tt_ddel": 1.0}, "argument 'tt_ddel': use distance_spacing"),
    ]:
        with pytest.raises(TypeError, match=match):
            relocate(
                dataset.catalog,
                dataset.inventory,
                dataset.model,
                differential_times=dts,
                **bad,
            )
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            bogus=1,
        )
    with pytest.raises(ValueError, match="apply only to GrowClust3D"):
        relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            maxlink=3,
        )
    with pytest.raises(ValueError, match="nboot"):
        relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            n_bootstrap=-1,
        )
    with pytest.raises(ValueError, match="either a velocity_model or grids"):
        relocate(dataset.catalog, dataset.inventory, differential_times=dts)
    with pytest.raises(ValueError, match="either a velocity_model or grids"):
        relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            grids=[],
        )
    with pytest.raises(ValueError, match="missing columns"):
        relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts.drop(columns="dt"),
        )


def test_too_strict_cut_leaves_events_and_says_so(dataset, dts):
    noisy = dts.copy()
    noisy["dt"] += np.random.default_rng(2).normal(0, 0.05, len(noisy))
    with pytest.warns(LocationFailedWarning, match="12 with no link") as record:
        cat = relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=noisy,
            max_rms=0.001,
        )
    assert len(record) == 1
    assert all(len(e.origins) == 1 for e in cat)


def test_station_elevation_sets_the_datum(dataset, dts):
    inv = dataset.inventory.copy()
    for sta in inv[0]:
        sta.elevation = 1000.0
        for cha in sta:
            cha.elevation = 1000.0
    flat, res0 = with_arrays(
        relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    high, res1 = with_arrays(
        relocate, dataset.catalog, inv, dataset.model, differential_times=dts, **SHIFTS
    )
    assert (res0["datum"], res1["datum"]) == (0.0, 1000.0)
    # Depths are below sea level in both; the stations (the datum) move up
    # by 1000 m, with the top layer extended up to them.
    d0 = np.array(origins(flat)[2])
    d1 = np.array(origins(high)[2])
    assert np.all(np.abs(d1 - d0) < 1500.0)
    assert not np.allclose(d0, d1)


def test_the_datum_is_at_the_sensors(dataset, dts):
    """Sensors 1000 m down at stations 1000 m up are at sea level: the
    datum is the mean elevation of the sensors (finding 5)."""
    table = channel_table(dataset.inventory)
    buried = table.assign(elevation=1000.0, depth=1000.0)
    _, res = with_arrays(
        relocate,
        dataset.catalog,
        buried,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    assert res["datum"] == 0.0


def test_lower_level_functions():
    arrays, truth = cluster_arrays(n_events=10, noise=0.0)
    out = relocate_arrays(**arrays, tables=small_tables())
    ev = out["events"]
    assert (ev["cluster_size"] == 10).all()
    err = offsets(ev["latitude"], ev["longitude"], ev["depth"]) - offsets(
        truth["latitude"], truth["longitude"], truth["depth"]
    )
    # Exact data: horizontal errors of metres, depth (traded off against
    # origin time by the grid search) within a few hundred metres.
    assert np.abs(err[:, :2]).max() < 20.0
    assert np.median(np.abs(err[:, 2])) < 100.0
    assert np.abs(err[:, 2]).max() < 350.0
    grid = table_grid(10000.0, 50000.0)
    assert grid == dict(
        min_depth=0.0,
        max_depth=25000.0,
        depth_spacing=500.0,
        min_distance=0.0,
        max_distance=70000.0,
        distance_spacing=1000.0,
    )
    # Only the extent follows the data.
    big = table_grid(200000.0, 1000000.0)
    assert big == grid | dict(max_depth=310000.0, max_distance=1020000.0)
    # Up to the next whole km, as the reference wrapper's control file.
    assert table_grid(10001.0, 50001.0)["max_depth"] == 26000.0
    # weight= (HypoDD's column) names cc, also next to cc; cc is
    # required (no correlation coefficient is made up).
    cc = arrays.pop("cc")
    for kw, match in (
        ({"weight": cc, "cc": cc}, "'weight': GrowClust reads cc"),
        ({}, "missing 1 required positional argument: 'cc'"),
    ):
        with pytest.raises(TypeError, match=match):
            relocate_arrays(**arrays, tables=small_tables(), **kw)
    from seis.examples import DEFAULT_MODEL

    t = travel_time_tables(DEFAULT_MODEL, 10000.0, 50000.0, distance_spacing=5000.0)
    assert t.p.shape == (15, 51)
    grid = travel_time_tables(DEFAULT_MODEL, 10000.0, 50000.0, depth_spacing=None).grid
    assert (grid["depth_spacing"], grid["distance_spacing"]) == (500.0, 1000.0)
    assert t.fine_model[0][0] == 0.0


def test_vpvs_factor_scales_the_s_ray_parameter_cut(dataset, dts):
    """With a velocity model, ``vp_vs_ratio`` scales the S ray-parameter
    cut (``min_ray_parameter`` x factor) and None means the model's mean
    Vp/Vs, not ``DEFAULTS["vp_vs_ratio"]`` (as DEFAULTS and the docstring
    say)."""
    import seis.locate.growclust.core as core
    from seis.locate.growclust import DEFAULTS

    vp = np.array([5000.0, 6000.0, 6600.0, 8000.0])
    model = layered_model([0.0, 4000.0, 15000.0, 30000.0], vp, vp / 2.0)

    def tables(**kw):
        return travel_time_tables(
            model, 10000.0, 100000.0, distance_spacing=5000.0, **kw
        )

    none = tables(min_ray_parameter=0.16e-3)
    mean = tables(min_ray_parameter=0.16e-3, vp_vs_ratio=2.0)
    default = tables(min_ray_parameter=0.16e-3, vp_vs_ratio=DEFAULTS["vp_vs_ratio"])
    s_cut = tables(min_ray_parameter=0.32e-3, vp_vs_ratio=1.0)  # S cut 0.32e-3 too
    for a, b in ((none, mean), (none, s_cut)):
        np.testing.assert_array_equal(a.s, b.s)
    np.testing.assert_array_equal(none.p, default.p)  # the P cut is the same
    assert not np.array_equal(none.s, default.s)  # but not the S cut
    assert not np.array_equal(none.p, s_cut.p)
    # relocate builds the same tables: None is the model's mean.
    built = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(core, "travel_time_tables", _recording(core, built))
        for kw in ({}, {"vp_vs_ratio": 2.0}, {"vp_vs_ratio": 1.732}):
            relocate(
                dataset.catalog,
                dataset.inventory,
                model,
                differential_times=dts,
                min_ray_parameter=0.16e-3,
                **kw,
            )
    np.testing.assert_array_equal(built[0].s, built[1].s)
    assert not np.array_equal(built[0].s, built[2].s)


def test_model_nodes_are_below_the_datum():
    """Model depths are m below sea level; the tables' nodes are m below
    the datum (m above sea level), the top layer extended up to it or
    the model cut off at it (before: the first depth was discarded, so
    the model's top always sat at the datum)."""
    from seis.locate.growclust.core import model_nodes

    model = layered_model(depth=[0.0, 4000.0], vp=[5000.0, 6000.0], vs=[3000.0, 3500.0])
    depth, vp, vs = model_nodes(model, 5000.0, datum=1000.0)
    # Top layer from the datum (1000 m up) to 4000 m below sea level.
    assert depth.tolist()[:3] == [0.0, 5000.0, 5000.0]
    assert vp.tolist()[:3] == [5000.0, 5000.0, 6000.0]
    assert vs.tolist()[:3] == [3000.0, 3000.0, 3500.0]
    # A model starting above the datum is cut off there.
    high = layered_model(
        depth=[-2000.0, -500.0, 4000.0],
        vp=[3000.0, 5000.0, 6000.0],
        vs=[2000.0, 3000.0, 3500.0],
    )
    depth, vp, _ = model_nodes(high, 5000.0, datum=1000.0)
    assert depth.tolist()[:3] == [0.0, 500.0, 500.0]
    assert vp.tolist()[:3] == [3000.0, 3000.0, 5000.0]
    depth, vp, _ = model_nodes(high, 5000.0, datum=0.0)
    assert depth.tolist()[:2] == [0.0, 4000.0] and vp.tolist()[:2] == [5000.0, 5000.0]
    # A model whose top is at the datum is unchanged (only shifted).
    low = layered_model(
        depth=[-1000.0, 4000.0], vp=[5000.0, 6000.0], vs=[3000.0, 3500.0]
    )
    np.testing.assert_array_equal(
        model_nodes(low, 5000.0, datum=1000.0)[0], model_nodes(model, 5000.0, 1000.0)[0]
    )
    # The tables follow: 4500 m below the datum is 500 m into the
    # 6000 m/s layer with the datum at sea level, still in the top layer
    # with the datum 1000 m up.
    sea = travel_time_tables(model, 5000.0, 20000.0, distance_spacing=5000.0)
    up = travel_time_tables(
        model, 5000.0, 20000.0, distance_spacing=5000.0, datum=1000.0
    )
    k = sea.depth.tolist().index(4500.0)
    assert sea.p[0, k] == pytest.approx(4000.0 / 5000.0 + 500.0 / 6000.0, rel=1e-6)
    assert up.p[0, k] == pytest.approx(4500.0 / 5000.0, rel=1e-6)


def test_events_above_the_model_warn(dataset, dts):
    cat = to_obspy(dataset.catalog)
    cat[0].preferred_origin().depth = -300.0
    # in m, one clause naming both the table and the model
    with pytest.warns(
        OutsideModelWarning,
        match=r"^GrowClust: minimum event depth -300 m \(below the datum\) is above "
        r"the travel-time table's minimum depth 0 m and the velocity model's top 0 m$",
    ):
        relocate(
            cat, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )


def test_events_relocated_above_the_model_top_warn(dataset, dts):
    """Relocated events above the model top (here the datum, sea level)
    warn, where HypoDD leaves such airquakes out (Green River case
    study: 8 events up to 690 m above the top, silently)."""
    cat = to_obspy(dataset.catalog)
    for event in cat:
        event.preferred_origin().depth -= 9000.0
    with pytest.warns(OutsideModelWarning) as caught:
        out = relocate(
            cat, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    above = [w for w in caught if "relocated above the top" in str(w.message)]
    assert len(above) == 1
    message = str(above[0].message)
    assert "(0 m below sea level" in message
    depths = T.to_tables(out).origins.query("preferred")["depth"]
    assert f"({depths.iloc[0]:.0f} m)" in message
    assert message.count(" m)") == int((depths < 0).sum()) > 0


def test_events_below_some_grid_tops_are_not_above_the_model(dataset, dts):
    """With grids, the top is the highest grid top: S grids starting at
    12 km, unused by P-only times, do not put events at 8-10 km above
    the model."""
    import seis.locate.nonlinloc as nll
    from seis.core.grid import geometry, make_grid
    from seis.locate.growclust import relocate_tables

    grids = nll.travel_time_grids(dataset.inventory, dataset.model)
    deep = [
        *grids.select(phase="P"),
        *(
            make_grid(
                g.data,
                origin=(0.0, geometry(g)[0][1] + 12500.0),
                spacing=geometry(g)[1],
                **g.attrs,
            )
            for g in grids.select(phase="S")
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", OutsideModelWarning)
        table = relocate_tables(
            locate.events_table(dataset.catalog),
            dataset.inventory,
            differential_times=dts[dts["phase"] == "P"],
            grids=deep,
        )
    assert table["relocated"].sum() > 5


def test_empty_catalog(dataset, dts):

    assert (
        len(
            relocate(
                Catalog(),
                dataset.inventory,
                dataset.model,
                differential_times=dts.iloc[:0],
            )
        )
        == 0
    )
    with pytest.warns(DifferentialTimeSkippedWarning, match="not in the catalog"):
        assert (
            len(
                relocate(
                    Catalog(), dataset.inventory, dataset.model, differential_times=dts
                )
            )
            == 0
        )


# --- Tables, outputs and catalog cost (conventions 18-20) -------------------


def test_relocate_tables_matches_the_catalog_api(dataset, dts):
    from seis.core.stations import station_table
    from seis.locate.growclust import RESULT_COLUMNS, relocate_tables

    events = locate.events_table(dataset.catalog)
    assert list(events.columns) == [
        "event_id",
        "time",
        "latitude",
        "longitude",
        "depth",
    ]
    table = relocate_tables(
        events,
        station_table(dataset.inventory),
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    assert tuple(table.columns) == RESULT_COLUMNS
    assert table["time"].dtype == "datetime64[ns]"
    assert table["relocated"].all() and (table["cluster_size"] == 12).all()
    cat = relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
        **SHIFTS,
    )
    assert isinstance(cat, Catalog)
    for k, event in enumerate(cat):
        o = event.preferred_origin()
        assert o.latitude == table["latitude"][k]
        assert o.depth == pytest.approx(table["depth"][k])
        assert o.time.ns == table["time"][k].value
        assert o.quality.standard_error == table["standard_error"][k]
    # One relocate call gives the cluster and counts too: on the origins
    # (seis's own fields), as relocate_tables gives them.
    own = ["cluster", "cluster_size", "n_dt_p", "n_dt_s"]
    origins = T.to_tables(cat).origins.query("preferred")
    np.testing.assert_array_equal(origins[own].to_numpy(), table[own].to_numpy())
    assert cat[0].preferred_origin().extra.cluster_size.value == 12.0
    # A plain events table goes to relocate_tables, not relocate.
    with pytest.raises(
        TypeError, match=r"use seis\.locate\.growclust\.relocate_tables"
    ):
        relocate(
            events, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    # An Inventory, a station table and a channel table give one result.
    for stations in (dataset.inventory, channel_table(dataset.inventory)):
        same = relocate_tables(
            events, stations, dataset.model, differential_times=dts, **SHIFTS
        )
        pd.testing.assert_frame_equal(same, table)


@pytest.mark.parametrize(
    "convert",
    [
        lambda t: t,  # datetime64
        lambda t: [x.value / 1e9 for x in t],  # seconds since 1970
        lambda t: [str(UTCDateTime(x.value / 1e9)) for x in t],  # ISO with Z
        lambda t: [UTCDateTime(x.value / 1e9) for x in t],
    ],
)
def test_event_times_in_any_form(dataset, dts, convert):
    from seis.locate.growclust import relocate_tables

    events = locate.events_table(dataset.catalog)
    ref = relocate_tables(
        events, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
    )
    other = events.assign(time=convert(events["time"]))
    got = relocate_tables(
        other, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
    )
    # Microsecond agreement (float seconds carry about 0.2 us at 2024).
    diff = (got["time"] - ref["time"]).abs().max()
    assert diff < pd.Timedelta(microseconds=1), diff
    np.testing.assert_allclose(got["latitude"], ref["latitude"], rtol=0, atol=1e-9)


def test_table_inputs_are_checked(dataset, dts):
    from seis.locate.growclust import relocate_tables

    events = locate.events_table(dataset.catalog)
    stations = pd.DataFrame(
        dict(network=["XX"], station=["A"], latitude=[0.0], longitude=[0.0])
    )
    with pytest.raises(ValueError, match="stations table is missing"):
        relocate_tables(events, stations, dataset.model, differential_times=dts)
    with pytest.raises(ValueError, match="events table is missing"):
        relocate_tables(
            events.drop(columns="time"), stations, dataset.model, differential_times=dts
        )
    with pytest.raises(ValueError, match="either a velocity_model or grids"):
        relocate_tables(events, stations, differential_times=dts)
    with pytest.raises(TypeError, match="events: must be a pandas DataFrame"):
        relocate_tables(
            dataset.catalog, stations, dataset.model, differential_times=dts
        )
    doubled = pd.concat([events, events.iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        relocate_tables(
            doubled, dataset.inventory, dataset.model, differential_times=dts
        )
    # A missing time makes an event unusable.
    gap = events.copy()
    gap.loc[0, "time"] = pd.NaT
    with (
        pytest.warns(EventSkippedWarning, match=events["event_id"][0]) as record,
        pytest.warns(DifferentialTimeSkippedWarning),
    ):
        table = relocate_tables(
            gap, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    # Warnings point at the caller.
    assert {w.filename for w in record} == {__file__}
    assert not table["relocated"][0] and pd.isna(table["time"][0])
    assert table["relocated"][1:].all()
    # A depth is needed: none is not taken as sea level (the event is left
    # out), and a table without depths is refused.
    nodepth = events.assign(depth=[np.nan, *events["depth"][1:]])
    with (
        pytest.warns(EventSkippedWarning, match="and depth.*" + events["event_id"][0]),
        pytest.warns(DifferentialTimeSkippedWarning),
    ):
        table = relocate_tables(
            nodepth, dataset.inventory, dataset.model, differential_times=dts, **SHIFTS
        )
    assert not table["relocated"][0] and np.isnan(table["depth"][0])
    assert table["relocated"][1:].all()
    with pytest.raises(ValueError, match=r"missing columns \['depth'\]"):
        relocate_tables(
            events.drop(columns="depth"),
            dataset.inventory,
            dataset.model,
            differential_times=dts,
        )


def test_input_kinds_and_unchanged_input(dataset, dts):
    from seis.core import _pydantic as pyd
    from seis.core.tables import EventTables, to_pydantic, to_tables

    args = (dataset.inventory, dataset.model)
    with pytest.raises(TypeError, match="inplace"):
        relocate(dataset.catalog, *args, differential_times=dts, inplace=True)
    with pytest.raises(TypeError, match="ObsPy or pydantic Catalog"):
        relocate(list(dataset.catalog), *args, differential_times=dts)

    # Every input kind gives its own kind, with the same origins.
    tables = to_tables(
        relocate(dataset.catalog, *args, differential_times=dts, **SHIFTS)
    )
    new = tables.origins[tables.origins["method_id"].str.endswith("growclust")]
    assert len(new) == 12 and new["preferred"].all()
    pydantic = to_pydantic(dataset.catalog)
    from_pydantic = relocate(pydantic, *args, differential_times=dts, **SHIFTS)
    assert isinstance(from_pydantic, pyd.Catalog)
    from_tables = relocate(
        to_tables(dataset.catalog), *args, differential_times=dts, **SHIFTS
    )
    assert isinstance(from_tables, EventTables)
    for other in (from_pydantic, from_tables):
        o = to_tables(other).origins
        o = o[o["method_id"].str.endswith("growclust")]
        for col in ("latitude", "longitude", "depth", "standard_error"):
            np.testing.assert_array_equal(o[col], new[col], err_msg=col)
        # (ObsPy and pydantic times hold microseconds.)
        dt = (o["time"].to_numpy() - new["time"].to_numpy()).astype(np.int64)
        assert np.abs(dt).max() < 1000

    # The input is untouched; the result's events are new objects with
    # their own lists (the objects in them are shared).
    cat = to_obspy(dataset.catalog)
    cat.comments.append(Comment(text="input"))
    deep = cat.copy()

    def snapshot(c):
        lists = [
            (k, len(v)) for e in c for k, v in vars(e).items() if isinstance(v, list)
        ]
        own = [(k, len(v)) for k, v in vars(c).items() if isinstance(v, list)]
        return lists, own, [str(e.preferred_origin_id) for e in c]

    before = snapshot(cat)
    out = relocate(cat, *args, differential_times=dts, **SHIFTS)
    assert isinstance(out, Catalog)
    assert snapshot(cat) == before and cat == deep
    assert all(a is not b for a, b in zip(out, cat, strict=True))
    assert all(len(e.origins) == 2 for e in out)
    assert out[0].origins[0] == cat[0].origins[0]
    # Edits of an ordinary copy of the result (a focal mechanism added) and
    # appends to every list of it leave the input as it was.
    for e in to_obspy(out):
        e.focal_mechanisms.append(FocalMechanism())
        e.preferred_focal_mechanism_id = e.focal_mechanisms[-1].resource_id
        for value in vars(e).values():
            if isinstance(value, list):
                value.append(None)
    assert snapshot(cat) == before
    assert all(e.preferred_focal_mechanism_id is None for e in cat)
    assert out[0].preferred_origin().method_id.id.endswith("growclust")
    assert cat[0].preferred_origin().method_id is None
    # Tables input: the tables are not changed either.
    tables = to_tables(cat)
    frames = copy.deepcopy(tables.as_dict())
    relocate(tables, *args, differential_times=dts, **SHIFTS)
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])


class _Uniterable(Catalog):
    """A catalog whose events can be counted but not read, to show that the
    size limits are checked on the count before any conversion."""

    def __iter__(self):
        raise AssertionError("the catalog was read")


def test_parameters_fail_fast(dataset, dts):
    bad = Unreadable()
    with pytest.raises(AssertionError, match="the catalog was read"):
        relocate(bad, dataset.inventory, dataset.model, differential_times=dts)
    args = (dataset.inventory, dataset.model)
    for kw, err in [
        (dict(n_iterations=0), ValueError),
        (dict(max_rms="x"), ValueError),
        (dict(norm=7), ValueError),
        (dict(bogus=1), TypeError),
        (dict(maxlink=4), ValueError),
    ]:
        with pytest.raises(err):
            relocate(bad, *args, differential_times=dts, **kw)
    with pytest.raises(ValueError, match="torgdifmax"):
        relocate(
            bad, dataset.inventory, differential_times=dts, grids=[], torgdifmax=-1.0
        )


def test_defaults_are_the_defaults(dataset, dts):
    from seis._seis import growclust as _gc

    from seis.core._params import Defaults
    from seis.locate.growclust import DEFAULTS, relocate_tables
    from seis.test.reference.growclust.core import DEFAULTS as REFERENCE_DEFAULTS

    assert isinstance(DEFAULTS, Defaults)
    with pytest.raises(TypeError):
        DEFAULTS["n_iterations"] = 3  # read-only
    # The values are the Rust crate's (the binding's DEFAULTS), and those
    # the reference wrapper writes for None.
    assert DEFAULTS["max_rms"] == _gc.DEFAULTS["rmsmax"] == 0.2
    assert DEFAULTS["vp_vs_ratio"] == 1.732 and DEFAULTS["shallow"] == "flat"
    assert {k: DEFAULTS[k] for k in REFERENCE_DEFAULTS} == REFERENCE_DEFAULTS
    one_d = {
        k: v
        for k, v in DEFAULTS.items()
        if k not in ("maxlink", "nbeststa", "torgdifmax", "shallow")
    }
    # With resamples, so that samp_type and seed count as well.
    one_d["n_bootstrap"] = 4
    args = (locate.events_table(dataset.catalog), dataset.inventory, dataset.model)
    implicit = relocate_tables(*args, differential_times=dts, n_bootstrap=4, **SHIFTS)
    explicit = relocate_tables(*args, differential_times=dts, **{**one_d, **SHIFTS})
    pd.testing.assert_frame_equal(implicit, explicit)
    assert implicit["horizontal_uncertainty"].notna().all()
    # None is the default too.
    nones = {**dict.fromkeys(one_d), "n_bootstrap": 4, **SHIFTS}
    pd.testing.assert_frame_equal(
        implicit, relocate_tables(*args, differential_times=dts, **nones)
    )
    # The documented default resampling is whole vectors (2), which differs
    # from per-pair resampling (1).
    per_pair = relocate_tables(
        *args, differential_times=dts, n_bootstrap=4, samp_type=1, **SHIFTS
    )
    assert not per_pair.equals(implicit)


#: A non-default value of every keyword of DEFAULTS (GrowClust3D options
#: with a projection), which the binding's settings report by its name.
NON_DEFAULT = {
    "min_cc": 0.55,
    "max_pair_station_distance": 90000.0,
    "max_rms": 0.25,
    "min_pair_cc": 0.05,
    "min_cc_keep": 0.05,
    "min_good": 2,
    "p_only": True,
    "n_bootstrap": 3,
    "distmax": 9000.0,
    "distmax2": 5500.0,
    "nclustshiftmin": 3,
    "hshiftmax": 9000.0,
    "vshiftmax": 8000.0,
    "rmedmax": 0.15,
    "boxwid": 2500.0,
    "n_iterations": 12,
    "norm": 3,
    "tdifmax": 20.0,
    "seed": 7,
    "samp_type": 1,
    "vp_vs_ratio": 1.8,
    "maxlink": 5,
    "nbeststa": 7,
    "torgdifmax": 4.0,
    "shallow": "reflect",
}


def test_every_keyword_reaches_rust(dataset, dts):
    """Each keyword arrives in the binding's resolved settings, for both
    algorithms; min_ray_parameter (used only to build the tables) changes
    the result instead."""
    from seis.core.proj import Projection
    from seis.locate.growclust import DEFAULTS

    # (legacy_growclust is read in Python: tests/growclust/test_growclust_3d.py)
    # (the grid keywords reach the tables: test_grid_keywords_give_the_grid)
    python_side = {"min_ray_parameter", "legacy_growclust", *GRID}
    assert set(NON_DEFAULT) | python_side == set(DEFAULTS)
    args = (dataset.catalog, dataset.inventory, dataset.model)
    proj = Projection.from_proj("tmerc", "WGS84", 35.0, -117.0)
    three_d = {"maxlink", "nbeststa", "torgdifmax", "shallow"}
    _, base = with_arrays(relocate, *args, differential_times=dts)
    # The datum is the stations' mean elevation (m).
    assert base["settings"]["datum"] == base["datum"] == 0.0
    for key, value in NON_DEFAULT.items():
        kw = {key: value, "projection": proj} if key in three_d else {key: value}
        _, res = with_arrays(relocate, *args, differential_times=dts, **kw)
        assert res["settings"][key] == value, key
        if key in three_d:
            assert res["settings"]["datum"] == "zero"
        else:
            assert base["settings"][key] != value, key
    # vp_vs_ratio reaches the GrowClust3D binding too.
    _, res = with_arrays(
        relocate, *args, differential_times=dts, projection=proj, vp_vs_ratio=1.8
    )
    assert res["settings"]["vp_vs_ratio"] == 1.8
    # min_ray_parameter reaches the tables (GrowClust drops turning rays
    # with smaller ray parameters, so far first arrivals change).
    import seis.locate.growclust.core as core

    built = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(core, "travel_time_tables", _recording(core, built))
        relocate(*args, differential_times=dts, min_ray_parameter=0.16e-3)
        relocate(*args, differential_times=dts)
    cut, full = built
    assert cut.p.shape == full.p.shape == (len(full.distance), len(full.depth))
    assert not np.array_equal(cut.p, full.p, equal_nan=True)


#: The travel-time grid keywords.
GRID = (
    "min_depth",
    "max_depth",
    "depth_spacing",
    "min_distance",
    "max_distance",
    "distance_spacing",
)


def test_grid_keywords_give_the_grid(dataset, dts):
    """The grid keywords give the tables exactly that grid; each one given
    replaces the automatic value, which None keeps, and the result table
    reports the grid (attrs), which gives the same tables again."""
    import seis.locate.growclust.core as core
    from seis.locate.growclust import DEFAULTS, relocate_tables

    assert all(DEFAULTS[k] is None for k in GRID)
    args = (locate.events_table(dataset.catalog), dataset.inventory, dataset.model)
    built = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(core, "travel_time_tables", _recording(core, built))
        auto = relocate_tables(*args, differential_times=dts, **SHIFTS)
        grid = dict(min_depth=0.0, max_depth=20000.0, depth_spacing=1000.0)
        grid |= dict(min_distance=0.0, max_distance=60000.0, distance_spacing=2000.0)
        given = relocate_tables(*args, differential_times=dts, **SHIFTS, **grid)
        partial = relocate_tables(
            *args,
            differential_times=dts,
            **SHIFTS,
            depth_spacing=1000.0,
            distance_spacing=None,
        )
        again = relocate_tables(
            *args, differential_times=dts, **SHIFTS, **given.attrs["travel_time_grid"]
        )
    # The automatic grid is table_grid's: its depths for the deepest event,
    # its distances for (an upper bound of) the farthest station.
    expected = auto.attrs["travel_time_grid"]
    deepest = float(args[0]["depth"].max())
    dep = ("min_depth", "max_depth", "depth_spacing")
    assert {k: expected[k] for k in dep} == {
        k: table_grid(deepest, 0.0)[k] for k in dep
    }
    assert (expected["min_distance"], expected["distance_spacing"]) == (0.0, 1000.0)
    assert expected["max_distance"] > 20000.0
    np.testing.assert_array_equal(
        built[0].depth, np.arange(0.0, expected["max_depth"] + 250.0, 500.0)
    )
    assert given.attrs["travel_time_grid"] == grid
    np.testing.assert_array_equal(built[1].depth, np.arange(21.0) * 1000.0)
    np.testing.assert_array_equal(built[1].distance, np.arange(0.0, 61000.0, 2000.0))
    assert partial.attrs["travel_time_grid"] == {**expected, "depth_spacing": 1000.0}
    pd.testing.assert_frame_equal(given, again)
    np.testing.assert_array_equal(built[1].p, built[3].p)
    # A different grid gives different tables, so different locations.
    assert not np.array_equal(auto["depth"], given["depth"])


@pytest.mark.parametrize(
    ("grid", "match"),
    [
        ({"depth_spacing": 0.0}, "depth_spacing: the spacing must be positive"),
        (
            {"distance_spacing": -2000.0},
            "distance_spacing: the spacing must be positive",
        ),
        ({"min_depth": -1000.0}, "min_depth: must not be negative"),
        (
            {"min_distance": 5000.0, "max_distance": 5000.0},
            "max_distance: must be beyond min_distance",
        ),
        ({"max_depth": float("nan")}, "max_depth: must be finite"),
        ({"max_distance": "200"}, "max_distance: must be a number"),
        ({"depth_spacing": True}, "depth_spacing: must be a number"),
        # the resolved grid, checked when the tables are built
        ({"max_depth": 200.0}, "min_depth, max_depth, depth_spacing"),
        # the extent, checked by the relocation, as the original does
        ({"max_distance": 5000.0, "distance_spacing": 1000.0}, "extend max_distance"),
        ({"max_depth": 3000.0, "depth_spacing": 1000.0}, "extend max_depth"),
    ],
)
def test_bad_grids(dataset, dts, grid, match):
    from seis.locate.growclust import relocate_tables

    args = (locate.events_table(dataset.catalog), dataset.inventory, dataset.model)
    with pytest.raises(ValueError, match=match):
        relocate_tables(*args, differential_times=dts, **grid)
    if match.endswith(("positive", "negative", "min_distance", "finite", "number")):
        # (checked before the catalog is read)
        with pytest.raises(ValueError, match=match):
            relocate(
                Unreadable(),
                dataset.inventory,
                dataset.model,
                differential_times=dts,
                **grid,
            )


def test_grid_keywords_need_a_1d_model(dataset, dts):
    import seis.locate.nonlinloc as nll
    from seis.locate.growclust import relocate_tables

    grids = nll.travel_time_grids(dataset.inventory, dataset.model)
    events = locate.events_table(dataset.catalog)
    with pytest.raises(ValueError, match=r"depth_spacing.*not to grids"):
        relocate_tables(
            events,
            dataset.inventory,
            differential_times=dts,
            grids=grids,
            depth_spacing=1000.0,
        )
    table = relocate_tables(
        events, dataset.inventory, differential_times=dts, grids=grids
    )
    assert table.attrs["travel_time_grid"] is None


def test_relocate_arrays_reports_the_tables_grid():
    """The settings of relocate_arrays report the grid and ray-parameter
    cut of the tables used, which only the tables take; the original's
    names, the binding's model arrays and nbranch_min name their
    replacement."""
    data, _ = cluster_arrays()
    tables = small_tables(depth_spacing=500.0)
    assert tables.grid == {
        "min_depth": 0.0,
        "max_depth": 30000.0,
        "depth_spacing": 500.0,
        "min_distance": 0.0,
        "max_distance": 60000.0,
        "distance_spacing": 2000.0,
    }
    out = relocate_arrays(**data, tables=tables)
    assert {k: out["settings"][k] for k in GRID} == tables.grid
    # The settings by the keywords' names, without the original's output
    # and input formats or the tables' ray-parameter cut, which the
    # binding does not see.
    assert {"min_cc", "n_bootstrap", "max_rms", "datum"} <= set(out["settings"])
    removed = {"rmin", "nboot", "nbranch_min", "tdif_fmt", "min_ray_parameter"}
    assert not removed & set(out["settings"])
    for kw, match in (
        (
            {"depth_spacing": 500.0},
            "'depth_spacing': a setting of the travel-time tables",
        ),
        ({"min_ray_parameter": 0.0}, r"travel_time_tables\(model, ..., min_ray"),
        (
            {"min_ray_parameter": 0.0},
            r"TravelTimeTables\(depth, vp, vs, min_ray_parameter",
        ),
        ({"model_depth": np.zeros(2)}, "'model_depth': build tables="),
        ({"nbranch_min": 2}, "clusters of size >= nbranch_min"),
        ({"tdif_fmt": 21}, "travel time 1 minus travel time 2"),
        ({"iponly": 1}, "'iponly': use p_only"),
        ({"rmin": 0.5}, "'rmin': use min_cc"),
        ({"nboot": 2}, "'nboot': use n_bootstrap"),
    ):
        with pytest.raises(TypeError, match=match):
            relocate_arrays(**data, tables=tables, **kw)
    # The keywords of relocate_tables, by their names.
    renamed = relocate_arrays(**data, tables=tables, min_cc=0.95, n_bootstrap=2)
    order = inspect.signature(relocate_arrays).parameters
    raw = _growclust.relocate(
        *(data[k] for k in list(order)[:13]), tables=tables, rmin=0.95, nboot=2
    )
    for key, values in raw["bootstrap"].items():
        np.testing.assert_array_equal(renamed["bootstrap"][key], values)
    assert renamed["settings"]["min_cc"] == 0.95


def _recording(core, built):
    """``travel_time_tables`` that keeps what it builds."""
    original = core.travel_time_tables

    def record(*args, **kwargs):
        built.append(original(*args, **kwargs))
        return built[-1]

    return record


def test_stations_without_coordinates_are_dropped(dataset, dts):
    from seis.core.stations import station_table
    from seis.locate.growclust import relocate_tables
    from seis.warnings import MissingStationWarning

    stations = station_table(dataset.inventory)
    first = stations["station"].iloc[0]
    for column in ("latitude", "longitude"):
        bad = stations.copy()
        bad.loc[bad["station"] == first, column] = np.nan
        with pytest.warns(MissingStationWarning, match=first):
            table, res = with_arrays(
                relocate_tables,
                locate.events_table(dataset.catalog),
                bad,
                dataset.model,
                differential_times=dts,
                **SHIFTS,
            )
        used = res["summary"]["n_dt_p"] + res["summary"]["n_dt_s"]
        expected = int((dts["station"] != first).sum())
        assert used <= expected < len(dts)
        assert np.isfinite(table["latitude"]).all()
        assert np.isfinite(res["datum"])


def test_stations_without_an_elevation_are_at_sea_level(dataset, dts):
    from seis.core.stations import station_table
    from seis.locate.growclust import relocate_tables
    from seis.warnings import MissingElevationWarning

    stations = station_table(dataset.inventory)
    first = stations["station"] == stations["station"].iloc[0]

    def relocate(elevation):
        return relocate_tables(
            locate.events_table(dataset.catalog),
            stations.assign(elevation=stations["elevation"].mask(first, elevation)),
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )

    with pytest.warns(MissingElevationWarning, match=r"^1 station.*: XX\.S000$"):
        out = relocate(np.nan)
    pd.testing.assert_frame_equal(out, relocate(0.0))


def test_large_differential_times_are_skipped(dataset, dts, monkeypatch):
    from seis.warnings import DifferentialTimeSkippedWarning

    big = dts.copy()
    big.loc[big.index[:3], "dt"] = [40.0, -45.0, 60.0]
    # The same pair and dt at another station counts too (the message
    # names it once).
    other = next(s for s in dts["station"] if s != big["station"].iloc[0])
    big = pd.concat([big, big.iloc[[0]].assign(station=other)], ignore_index=True)
    with pytest.warns(
        DifferentialTimeSkippedWarning, match=r"^4 differential time\(s\)"
    ):
        out = relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=big,
            **SHIFTS,
        )
    assert len(out) == 12
    # Only the rows the message names are formatted; the rest are counted.
    many = dts.assign(dt=np.where(np.arange(len(dts)) < 40, 50.0, dts["dt"]))
    formatted = []

    def spy(what, items, **kw):
        items = list(items)
        formatted.append(len(items))
        return real(what, items, **kw)

    real = _warn.warning_message
    with monkeypatch.context() as m:
        m.setattr(_warn, "warning_message", spy)
        with pytest.warns(DifferentialTimeSkippedWarning) as record:
            relocate(
                dataset.catalog,
                dataset.inventory,
                dataset.model,
                differential_times=many,
            )
    message = str(record[0].message)
    assert message.startswith("40 differential time(s)")
    assert message.endswith(f" and {40 - _warn.MAX_LISTED} more")
    assert formatted == [_warn.MAX_LISTED]
    # Phases other than P and S are an error, not silently dropped.
    odd = dts.copy()
    odd.loc[odd.index[0], "phase"] = "X"
    with pytest.raises(ValueError, match="phases must be P or S"):
        relocate(
            dataset.catalog, dataset.inventory, dataset.model, differential_times=odd
        )
    # The limit is the keyword's.
    with pytest.warns(DifferentialTimeSkippedWarning):
        relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            tdifmax=1e-3,
        )


def test_size_limits_are_checked_first(dataset, dts, monkeypatch):
    from seis.locate.growclust import core

    bad = _Uniterable(events=list(dataset.catalog))
    args = (dataset.inventory, dataset.model)
    for name, limit, match in [
        ("max_events", 5, "events: 12 rows"),
        ("max_diff_times", 10, "differential_times"),
        ("max_boot_values", 100, "n_bootstrap x number of events"),
    ]:
        with monkeypatch.context() as m:
            m.setattr(core, "LIMITS", {**core.LIMITS, name: limit})
            with pytest.raises(ValueError, match=match):
                relocate(bad, *args, differential_times=dts, n_bootstrap=10)
    with monkeypatch.context() as m:
        m.setattr(core, "LIMITS", {**core.LIMITS, "max_stations": 1})
        from seis.core.stations import station_table
        from seis.locate.growclust import relocate_tables

        with pytest.raises(ValueError, match="stations"):
            relocate_tables(
                locate.events_table(dataset.catalog),
                station_table(dataset.inventory),
                dataset.model,
                differential_times=dts,
            )
