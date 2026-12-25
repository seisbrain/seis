"""The ObsPy-level ``seis.locate.growclust`` API against synthetic truth."""

from __future__ import annotations

import copy
import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from growclust_helpers import COMMENT, with_arrays
from obspy import Catalog
from obspy.core.event import Comment, Event, FocalMechanism, Origin
from shared import Unreadable, make_synthetic, station_table

import seis.locate.nonlinloc as nll
from seis import examples
from seis.core import tables as T
from seis.core import to_catalog
from seis.core.geo import wrap_longitude
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.locate import catalog_differential_times
from seis.locate.growclust import SETTINGS, relocate
from seis.locate.growclust.core import model_nodes
from seis.warnings import (
    AdjustedWarning,
    DataSkippedWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    SearchEdgeWarning,
    SeisWarning,
)

#: Metres per degree of latitude (a 6371 km sphere).
DEG = 111194.92664455873
#: The synthetic catalog is off by about 2000 m, more than GrowClust's
#: default 2000 m limits on cluster shifts allow, so they are relaxed.
SHIFTS = {"settings": {"hshiftmax": 10000.0, "vshiftmax": 10000.0}}


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic(
        n_events=12, event_radius=2000.0, depth_min=8000.0, depth_max=10000.0, seed=5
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
    cat = to_catalog(dataset.catalog)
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
    assert kinds[DataSkippedWarning].startswith("1 event(s) not in the catalog")
    assert kinds[DataSkippedWarning].endswith(": smi:local/nowhere")
    assert kinds[EventSkippedWarning].startswith("1 event(s) without a usable")
    assert kinds[EventSkippedWarning].endswith(": smi:local/empty")
    assert "1 with no usable differential times" in kinds[LocationFailedWarning]
    assert len(out[12].origins) == 1
    assert out[12].preferred_origin().latitude == 41.0
    assert len(out[13].origins) == 0
    assert res["events"]["cluster_size"][12] == 1


def test_wrong_calls(dataset, dts):
    args = (dataset.catalog, dataset.inventory)
    for model in ({}, {"velocity_model": dataset.model, "grids": []}):
        with pytest.raises(ValueError, match="either a velocity_model or grids"):
            relocate(*args, differential_times=dts, **model)
    args = (*args, dataset.model)
    with pytest.raises(ValueError, match="differential times: there is no column dt"):
        relocate(*args, differential_times=dts.drop(columns="dt"))
    odd = dts.replace({"phase": {"S": "X"}})
    with pytest.raises(ValueError, match="phases must be P or S"):
        relocate(*args, differential_times=odd)
    late = dts.assign(dt=np.where(np.arange(len(dts)) == 3, -40.0, dts["dt"]))
    with pytest.raises(ValueError, match=r"dt\[3\]: must be within 30 s.*got -40"):
        relocate(*args, differential_times=late)
    # No good time: nothing to rank the pairs by, and no residual.
    alone = dict(differential_times=dts.assign(cc=np.nan))
    for given in (
        dict(**alone, fill_cc=0.0),
        dict(**alone, fill_cc=1.0, settings={"delmax": 80.0}),
    ):
        with pytest.raises(
            ValueError, match=r"no .* good.*min_good_cc.*fill_cc.*delmax"
        ):
            relocate(*args, **given)
    # A setting that the run has no use for.
    for grids, name, given in (
        (None, "maxlink", "a velocity_model"),
        ([], "rayparam_min", "grids"),
    ):
        with pytest.raises(ValueError, match=f"'{name}' has no effect with {given}"):
            relocate(
                Unreadable(),
                dataset.inventory,
                dataset.model if grids is None else None,
                differential_times=dts,
                grids=grids,
                settings={name: 3},
            )


def test_the_table_needs_only_what_growclust_reads(dataset, dts):
    """One written by hand, and also joined to seis's own, where pandas fills
    the columns that it has not."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    base = relocate(*args, differential_times=dts, **SHIFTS)
    few = dts[["event_id_1", "event_id_2", "network", "station", "phase", "dt", "cc"]]
    for given in (few, pd.concat([dts[:9], few[9:]])):
        out = relocate(*args, differential_times=given, **SHIFTS)
        np.testing.assert_array_equal(origins(out), origins(base))


def test_a_pair_goes_in_either_order_and_in_both(dataset, dts):
    """The pair B, A with the signs turned is the pair A, B: for all of its
    times, and for a part of them, which the original takes as a second pair."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    ids, signed = ["event_id_1", "event_id_2"], ["dt", "origin_time_correction"]
    dts = dts.assign(origin_time_correction=0.01)

    def found(rows):
        turned = dts.copy()
        turned.loc[rows, ids] = dts.loc[rows, ids[::-1]].to_numpy()
        turned.loc[rows, signed] *= -1.0
        return origins(relocate(*args, differential_times=turned, **SHIFTS))

    base = found(np.zeros(len(dts), dtype=bool))
    for rows in (dts["event_id_1"] == dts["event_id_1"][0], dts["phase"] == "S"):
        np.testing.assert_array_equal(found(rows), base)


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


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (dict(settings={"distmax": 8.0}), "distmax=8 m"),
        (dict(min_obs=99), "min_obs=99"),
    ],
)
def test_the_limits_that_kept_events_apart_are_named(dataset, dts, given, said):
    """``distmax`` in km, as in GrowClust's control file, and more times asked for
    than any pair has."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with pytest.warns(LocationFailedWarning, match=f"12 with no link .*{said}"):
        relocate(*args, differential_times=dts, **given)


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


def test_a_swarm_on_the_date_line(dataset, dts):
    """The same swarm and stations turned around the Earth's axis, until the date
    line goes through the swarm, or between it and some of its stations."""
    noise = np.random.default_rng(6).normal(0, 0.002, len(dts))
    kw = dict(differential_times=dts.assign(dt=dts["dt"] + noise), **SHIFTS)
    stations, tables = channel_table(dataset.inventory), T.to_tables(dataset.catalog)

    def relocated(turn):
        there, sites = (
            table.assign(longitude=wrap_longitude(table["longitude"] + turn))
            for table in (tables.origins, stations)
        )
        out = relocate(tables.replace(origins=there), sites, dataset.model, **kw)
        return out.origins.query("cluster_size > 1")

    base = relocated(0.0)
    assert len(base) == 12
    for past in (0.0, 0.1):
        turn = 180.0 + past - tables.origins["longitude"].mean()
        out = relocated(turn)
        assert out["longitude"].between(-180, 180, inclusive="left").all()
        assert (out["longitude"] < 0).any()
        out = out.assign(longitude=wrap_longitude(out["longitude"] - turn))
        for name, close in (("longitude", 1e-9), ("latitude", 1e-9), ("depth", 1e-4)):
            np.testing.assert_allclose(out[name], base[name], rtol=0, atol=close)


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


def test_vpvs_factor_scales_the_s_ray_parameter_cut(dataset, dts):
    """The smallest ray parameter of the S tables is ``rayparam_min`` times
    ``vpvs_factor``, GrowClust's 1.732 whatever the model's ratio."""
    model = layered_model([0.0, 12000.0], vp=[6000.0, 8000.0], vs=[3500.0, 4500.0])

    def run(**settings):
        settings |= SHIFTS["settings"] | {"rayparam_min": 0.16e-3}
        cat = relocate(
            dataset.catalog,
            dataset.inventory,
            model,
            differential_times=dts,
            settings=settings,
        )
        return origins(cat)

    base = run()
    assert run(vpvs_factor=1.732) == base
    assert run(vpvs_factor=1.2) != base


def test_model_nodes_are_below_the_datum():
    """Model depths are m below sea level; the tables' nodes are m below
    the datum (m above sea level), the top layer extended up to it or
    the model cut off at it (before: the first depth was discarded, so
    the model's top always sat at the datum)."""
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


def test_events_above_the_model_warn(dataset, dts):
    cat = to_catalog(dataset.catalog)
    cat[0].preferred_origin().depth = -300.0
    # in m, one clause naming both the table and the model
    with pytest.warns(
        SearchEdgeWarning,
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
    cat = to_catalog(dataset.catalog)
    for event in cat:
        event.preferred_origin().depth -= 9000.0
    with pytest.warns(SearchEdgeWarning) as caught:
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
    from seis.core.grid import geometry, make_grid

    grids = nll.travel_time_grids(dataset.inventory, dataset.model)
    deep = [
        *grids.select(phase="P"),
        *(
            make_grid(
                g.data,
                origin=(0.0, geometry(g)[0][1] + 12500.0),
                grid_spacing=geometry(g)[1],
                **g.attrs,
            )
            for g in grids.select(phase="S")
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", SearchEdgeWarning)
        cat = relocate(
            dataset.catalog,
            dataset.inventory,
            differential_times=dts[dts["phase"] == "P"],
            grids=deep,
        )
    assert sum(len(e.origins) == 2 for e in cat) > 5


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
    with pytest.warns(DataSkippedWarning, match="not in the catalog"):
        assert (
            len(
                relocate(
                    Catalog(), dataset.inventory, dataset.model, differential_times=dts
                )
            )
            == 0
        )


def test_results_are_the_bindings(dataset, dts):
    """The new origins hold the binding's numbers, whatever form the
    stations have."""
    args = (dataset.inventory, station_table(dataset.inventory))
    args = (*args, channel_table(dataset.inventory))
    for stations in args:
        cat, res = with_arrays(
            relocate,
            T.to_tables(dataset.catalog),
            stations,
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )
        new = cat.origins[cat.origins["method_id"].str.endswith("growclust")]
        names = ["latitude", "longitude", "depth", "cluster", "cluster_size"]
        for name in (*names, "n_dt_p", "n_dt_s"):
            np.testing.assert_array_equal(new[name], res["events"][name], name)
        np.testing.assert_array_equal(new["standard_error"], res["events"]["rms"])
    # The counts are on an ObsPy origin too (seis's own fields).
    cat = to_catalog(cat)
    assert cat[0].preferred_origin().extra.cluster_size.value == 12.0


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
    cat = to_catalog(dataset.catalog)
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
    for e in to_catalog(out):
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


#: Another value than the default of every option and setting.
CHANGED = {
    "min_good_cc": 0.55,
    "max_rms": 0.25,
    "min_obs": 2,
    "n_bootstrap": 3,
    "seed": 7,
    "rpsavgmin": 0.05,
    "delmax": 90000.0,
    "distmax": 9000.0,
    "distmax2": 5500.0,
    "nclustshiftmin": 3,
    "hshiftmax": 9000.0,
    "vshiftmax": 8000.0,
    "rmedmax": 0.15,
    "boxwid": 2500.0,
    "nit": 12,
    "irelonorm": 3,
    "samp_type": 1,
    "tt_dep0": 100.0,
    "tt_dep1": 30000.0,
    "tt_ddep": 1000.0,
    "tt_del0": 100.0,
    "tt_del1": 90000.0,
    "tt_ddel": 2000.0,
    "rayparam_min": 1e-5,
    "vpvs_factor": 1.8,
    "maxlink": 5,
    "nbeststa": 7,
    "torgdifmax": 4.0,
    "shallowmode": "reflect",
}


def test_every_parameter_reaches_rust(dataset, dts):
    """Each option and setting arrives in the binding, with a model or with
    grids; without it, the binding has the default."""
    grids = nll.travel_time_grids(dataset.inventory, dataset.model)
    three_d = {"maxlink", "nbeststa", "torgdifmax", "shallowmode"}
    settings = {k: v for k, v in CHANGED.items() if k in SETTINGS}
    assert set(settings) == set(SETTINGS)
    for given in (dict(velocity_model=dataset.model), dict(grids=grids)):
        tables = {k for k in SETTINGS if k.startswith(("tt_", "ray", "vpvs"))}
        unused = tables if "grids" in given else three_d
        call = partial(
            with_arrays,
            relocate,
            dataset.catalog,
            dataset.inventory,
            differential_times=dts,
            **given,
        )
        changed = {k: v for k, v in CHANGED.items() if k not in unused}
        for name, value in changed.items():
            one = {name: value}
            _, res = call(**({"settings": one} if name in SETTINGS else one))
            _, base = call()
            assert res["settings"][name] == value, name
            assert base["settings"][name] != value, name


def test_the_tables_reach_the_events_and_stations(dataset, dts):
    """Half as deep again as the deepest event and 10 km, and 20 km beyond
    the farthest station, in whole km."""
    _, res = with_arrays(
        relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        differential_times=dts,
    )
    deepest = max(origins(dataset.catalog)[2])
    assert res["settings"]["tt_dep1"] == 1000.0 * np.ceil(deepest / 1000 * 1.5 + 10)
    lat, lon, _ = origins(dataset.catalog)
    sites = station_table(dataset.inventory)
    x = np.subtract.outer(lon, sites["longitude"].to_numpy())
    y = np.subtract.outer(lat, sites["latitude"].to_numpy())
    far = np.hypot(x * np.cos(np.radians(np.mean(lat))), y).max() * DEG
    assert far + 20000.0 < res["settings"]["tt_del1"] < far + 22000.0


def test_stations_without_coordinates_are_dropped(dataset, dts):
    stations = station_table(dataset.inventory)
    first = stations["station"].iloc[0]
    for column in ("latitude", "longitude"):
        bad = stations.copy()
        bad.loc[bad["station"] == first, column] = np.nan
        with pytest.warns(MissingStationWarning, match=first):
            cat, res = with_arrays(
                relocate,
                dataset.catalog,
                bad,
                dataset.model,
                differential_times=dts,
                **SHIFTS,
            )
        used = res["summary"]["n_dt_p"] + res["summary"]["n_dt_s"]
        expected = int((dts["station"] != first).sum())
        assert used <= expected < len(dts)
        assert np.isfinite(origins(cat)).all()
        assert np.isfinite(res["datum"])


def test_stations_without_an_elevation_are_at_sea_level(dataset, dts):
    stations = station_table(dataset.inventory)
    first = stations["station"] == stations["station"].iloc[0]

    def run(elevation):
        cat = relocate(
            dataset.catalog,
            stations.assign(elevation=stations["elevation"].mask(first, elevation)),
            dataset.model,
            differential_times=dts,
            **SHIFTS,
        )
        return origins(cat)

    with pytest.warns(AdjustedWarning, match=r"^1 station.*: XX\.S000$"):
        out = run(np.nan)
    assert out == run(0.0)


@pytest.mark.parametrize(
    ("width", "depth_step"),
    [(300.0, 20.0), (5000.0, 100.0), (26_000.0, 500.0), (0.0, 500.0)],
)
def test_table_steps_follow_the_network(monkeypatch, width, depth_step):
    """In proportion below 25 km, twice as far in distance as in depth; a step
    that is given holds."""
    from seis.locate.growclust import core

    asked = []

    def run(**params):
        asked.append((params["tt_ddep"], params["tt_ddel"]))
        raise RuntimeError("enough")

    monkeypatch.setattr(core._growclust, "relocate", run)
    ex = examples.load()
    table = channel_table(ex.inventory)
    names = table["station"].unique()
    place = dict(zip(names, np.linspace(-0.5, 0.5, len(names)) * width, strict=True))
    table = table.assign(
        latitude=40.0 + table["station"].map(place) / 111_035.0, longitude=-110.0
    )
    tables = T.to_tables(ex.catalog)
    under = tables.origins.assign(latitude=40.0, longitude=-110.0, depth=5000.0)
    tables = tables.replace(origins=under)
    for settings in (None, {"tt_ddep": None}, {"tt_ddel": 70.0}):
        with pytest.raises(RuntimeError, match="enough"):
            relocate(
                tables,
                table,
                ex.model,
                differential_times=ex.differential_times,
                fill_cc=1.0,
                settings=settings,
            )
    usual = (depth_step, 2 * depth_step)
    assert np.allclose(asked[:2], [usual] * 2, rtol=2e-3)
    assert asked[2] == (asked[0][0], 70.0)


def test_table_steps_of_a_small_network_and_a_far_event():
    """The steps reach the end of the table, whatever it is, and a table does
    not outgrow the limit."""
    from seis.locate.growclust.core import _table_step

    assert _table_step(111.035, 500.0, 20_000.0) == 20_000.0 / 181
    assert _table_step(20.0, 500.0, 100_000.0) == 100.0
    assert _table_step(40.0, 1000.0, 3.3e6) == 1000.0
    for step, usual in ((500.0, 500.0), (1000.0, 1000.0)):
        assert _table_step(step, usual, 10_300.0) == usual


def test_stations_around_the_globe_have_the_usual_steps():
    """No map holds them, so they have no width."""
    from seis.locate._spacing import spacing_around

    assert spacing_around(np.zeros(2), np.array([0.0, 180.0])) == 500.0


def test_small_networks_relocate_what_they_did():
    """Of a network 700 m wide: an event far away or deep, a last depth that the
    steps don't divide, and a station whose channels lie 11 cm apart."""
    ex = examples.load()
    table = channel_table(ex.inventory)
    names = list(table["station"].unique())
    order = table["station"].map(names.index)
    table = table.assign(latitude=40.0 + order * 0.006 / len(names), longitude=-120.0)
    kw = dict(differential_times=ex.differential_times, fill_cc=1.0)
    tables = T.to_tables(ex.catalog)
    for change in ({"latitude": 70.0}, {"depth": 60_000.0}):
        origins = tables.origins.copy()
        for column, value in change.items():
            origins.loc[0, column] = value
        relocate(tables.replace(origins=origins), table, ex.model, **kw)
    origins = tables.origins.copy()
    origins.loc[0, "depth"] = 20_000.0
    deep = tables.replace(origins=origins)
    relocate(deep, table, ex.model, settings={"tt_dep1": 20_000.0}, **kw)

    one = channel_table(ex.inventory)
    one = one[one["station"] == one["station"].iloc[0]].reset_index(drop=True)
    times = ex.differential_times
    kw["differential_times"] = times[times["station"] == one["station"].iloc[0]]
    moved = one.copy()
    moved.loc[len(moved) - 1, "latitude"] += 1e-6
    places = [relocate(tables, t, ex.model, **kw).origins for t in (one, moved)]
    pd.testing.assert_series_equal(places[0]["depth"], places[1]["depth"])
