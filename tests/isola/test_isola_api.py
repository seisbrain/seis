"""`seis.source.isola.moment_tensors` on synthetic records of a known
source, computed with a seis.greens store."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from isola_helpers import (
    DEPTHS,
    MODEL,
    QUICK,
    STATIONS,
    T0,
    TRUE_DEPTH,
    TRUE_SHIFT,
    TRUTH,
    catalog,
    dataset,
    records,
)

import seis
import seis.source.isola as isola
from seis.core import tables as T


def tensor_of(fm) -> np.ndarray:
    t = fm.moment_tensor.tensor
    return np.array([t.m_rr, t.m_tt, t.m_pp, t.m_rt, t.m_rp, t.m_tp])


def run(*args, **kw):
    d = dataset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", isola.IsolaWarning)
        catalog_, stations, stream = args or (d.input, d.inventory, d.stream)
        return isola.moment_tensors(
            catalog_,
            stations,
            None,
            stream,
            **({"store": d.store, "mode": "full"} | QUICK | kw),
        )


@pytest.fixture(scope="module")
def result():
    return run()


def test_recovers_the_source(result):
    """The tensor (to 1e-3 of its norm: the store's interpolation), the
    centroid's depth and time, Mw and the fit of the true source."""
    event = result[0]
    fm = event.preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), TRUTH, atol=1e-3 * np.linalg.norm(TRUTH))
    mt = fm.moment_tensor
    assert mt.variance_reduction > 99.9
    assert mt.inversion_type == "general" and mt.category == "regional"
    assert abs(mt.iso) + abs(mt.clvd) + mt.double_couple == pytest.approx(1.0)
    centroid = mt.derived_origin_id.get_referred_object()
    assert centroid.origin_type == "centroid"
    assert centroid.depth == TRUE_DEPTH
    assert centroid.time == T0 + TRUE_SHIFT
    assert centroid.time_errors.uncertainty >= 0
    assert centroid.depth_errors.uncertainty >= 0
    assert centroid is not event.preferred_origin()
    mw = mt.moment_magnitude_id.get_referred_object()
    m0 = np.sqrt((TRUTH[:3] ** 2).sum() + 2 * (TRUTH[3:] ** 2).sum()) / np.sqrt(2)
    assert mw.mag == pytest.approx((np.log10(m0) - 9.1) / 1.5, abs=1e-3)
    assert mw.magnitude_type == "Mw" and event.preferred_magnitude() is None
    assert mt.scalar_moment == pytest.approx(m0, rel=1e-3)
    assert fm.nodal_planes.nodal_plane_1.strike is not None
    assert fm.principal_axes.t_axis.length > 0 > fm.principal_axes.p_axis.length
    assert len(fm.waveform_id) == 15
    assert mt.data_used[0].station_count == 5
    assert mt.data_used[0].shortest_period == pytest.approx(10.0)
    assert mt.tensor.m_rr_errors.uncertainty > 0
    text = fm.comments[0].text
    assert "variance reduction" in text and "bootstrap median Kagan angle" in text


@pytest.mark.parametrize("kind", ["tables", "pydantic"])
def test_kinds(result, kind):
    from shared import as_kind

    out = run(as_kind(dataset().input, kind), STATIONS, dataset().stream)
    assert T.object_kind(out) == kind
    fm = T.to_tables(out).focal_mechanisms
    want = T.to_tables(result).focal_mechanisms
    np.testing.assert_allclose(fm["strike_1"], want["strike_1"])


def test_double_couple_mode_and_source_time_function(monkeypatch):
    """The double-couple label (deviatoric where the constraint was
    refused), and the centroid time of a triangle: half its duration
    after the time shift it starts at."""
    from seis.examples import double_couple_tensor

    dc = 1e15 * double_couple_tensor(30.0, 60.0, 90.0)
    out = run(
        catalog(),
        STATIONS,
        records(dc),
        mode="double_couple",
        n_samples=0,
        n_bootstrap=0,
    )
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), dc, atol=2e-3 * 1e15)
    assert fm.moment_tensor.inversion_type == "double couple"
    assert np.isnan(fm.moment_tensor.tensor.m_rr_errors.uncertainty or np.nan)
    assert "bootstrap" not in fm.comments[0].text
    # records of a triangle or boxcar starting at T0 + 1 s: the centroid
    # is half the duration later, off the 0.5 s samples for 1.5 s
    for shape, duration in [("triangle", 1.5), ("boxcar", 2.0)]:
        out = run(
            catalog(),
            STATIONS,
            records(dc, source_time_function=shape, duration=duration),
            mode="deviatoric",
            source_time_function=shape,
            source_duration=duration,
            n_samples=0,
            n_bootstrap=0,
        )
        mt = out[0].preferred_focal_mechanism().moment_tensor
        stf = mt.source_time_function
        assert stf.duration == duration
        assert stf.type == {"triangle": "triangle", "boxcar": "box car"}[shape]
        centroid = mt.derived_origin_id.get_referred_object()
        assert centroid.time == T0 + TRUE_SHIFT + duration / 2
        assert mt.variance_reduction > 99.9
    arrays = isola.core.moment_tensors_arrays

    def refused(*args, **kw):
        out = arrays(*args, **kw)
        return out | {"constrained": np.zeros_like(out["constrained"])}

    monkeypatch.setattr(isola.core, "moment_tensors_arrays", refused)
    out = run(
        catalog(),
        STATIONS,
        records(dc),
        mode="double_couple",
        n_samples=0,
        n_bootstrap=0,
    )
    mt = out[0].preferred_focal_mechanism().moment_tensor
    assert mt.inversion_type == "zero trace"


def test_fixed_mechanism_and_its_reverse():
    """The fixed mechanism's moment; reversed (rake + 180), it fits only
    with a negative moment at the true depth and shift: no solution, the
    event skipped."""
    from seis.examples import double_couple_tensor

    dc = 1e15 * double_couple_tensor(30.0, 60.0, 90.0)
    kw = dict(mode="fixed", n_samples=0, n_bootstrap=0)
    out = run(catalog(), STATIONS, records(dc), mechanism=(30.0, 60.0, 90.0), **kw)
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), dc, atol=2e-3 * 1e15)
    assert fm.moment_tensor.inversion_type == "double couple"
    with pytest.warns(isola.EventSkippedWarning, match="negative moment"):
        out = isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            records(dc),
            store=dataset().store,
            mechanism=(30.0, 60.0, -90.0),
            **(
                QUICK
                | kw
                | dict(
                    depths=[TRUE_DEPTH],
                    time_shift_min=TRUE_SHIFT,
                    time_shift_max=TRUE_SHIFT,
                )
            ),
        )
    assert len(out[0].focal_mechanisms) == 0


def test_posterior_spread_of_the_grid():
    """The centroid's depth and time uncertainties: the standard
    deviations of the probability over the grid; NaN without one."""
    points = pd.DataFrame({"depth": [1000.0, 3000.0]})
    none = {"point": np.array([], dtype=int)}
    stats = isola.core._posterior(none, np.full((2, 2), 0.5), points, [0.0, 2.0])
    assert stats["depth"] == pytest.approx(1000.0)
    assert stats["time"] == pytest.approx(1.0)
    assert np.isnan(stats["mw"]) and np.isnan(stats["errors"]).all()
    stats = isola.core._posterior(none, np.full((2, 2), np.nan), points, [0.0, 2.0])
    assert np.isnan(stats["depth"]) and np.isnan(stats["time"])


def test_station_settings_and_warnings():
    """Unknown and incomplete stations are left out with warnings; the
    settings weigh components and set bands."""
    d = dataset()
    stream = d.stream.select(station="A", component="[ZN]") + d.stream.select(
        station="[BCDE]"
    )
    settings = pd.DataFrame(
        {
            "network": "XX",
            "station": ["A", "B", "C", "D", "Q"],
            "use_e": [True, False, True, True, True],
            "weight": [1.0, 2.0, 1.0, 1.0, 1.0],
            "freq_max": [np.nan, 0.08, np.nan, np.nan, np.nan],
        }
    )
    with (
        pytest.warns(isola.MissingStationWarning, match="XX.Q"),
        pytest.warns(isola.MissingWaveformWarning, match="XX.A"),
    ):
        out = isola.moment_tensors(
            d.input,
            STATIONS,
            None,
            stream,
            store=d.store,
            station_settings=settings,
            **QUICK,
        )
    fm = out[0].preferred_focal_mechanism()
    assert fm.moment_tensor.data_used[0].station_count == 3
    assert len(fm.waveform_id) == 8  # B without E


def test_skipped_events_and_poor_fits():
    d = dataset()
    cat = catalog(2)
    cat[1].origins[0].depth = None
    with pytest.warns(isola.EventSkippedWarning, match="position"):
        out = isola.moment_tensors(
            cat, STATIONS, None, d.stream, store=d.store, **QUICK
        )
    assert len(out[1].focal_mechanisms) == 0
    with (
        pytest.warns(isola.EventSkippedWarning, match="no usable station"),
        pytest.warns(isola.MissingWaveformWarning, match="5 station"),
    ):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            d.stream.slice(T0, T0 + 10),
            store=d.store,
            **QUICK,
        )
    with pytest.warns(isola.EventSkippedWarning, match="below the model"):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            d.stream,
            store=d.store,
            **(QUICK | dict(depths=[-500.0])),
        )
    rng = np.random.default_rng(0)
    noisy = seis.Stream(
        [
            seis.Trace(data=rng.standard_normal(tr.stats.npts) * 1e-9, header=tr.stats)
            for tr in d.stream
        ]
    )
    with pytest.warns(isola.PoorFitWarning, match="variance reduction"):
        isola.moment_tensors(catalog(), STATIONS, None, noisy, store=d.store, **QUICK)
    with pytest.warns(isola.IllConditionedWarning, match="condition number"):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            d.stream,
            store=d.store,
            **QUICK,
            max_condition_number=1.0,
        )


def test_trial_grids_and_mapping_streams():
    """A 3 x 3 grid of nodes 1 km apart (between the store's distances,
    hence the warning) finds the epicentre; streams by event id."""
    from seis.greens import CoarseStoreWarning

    d = dataset()
    with pytest.warns(CoarseStoreWarning):
        out = run(
            catalog(),
            STATIONS,
            {"smi:local/isola-test/0": d.stream},
            horizontal_extent=1000.0,
            horizontal_spacing=1000.0,
            depths=[TRUE_DEPTH],
            n_samples=0,
            n_bootstrap=0,
        )
    centroid = out[0].preferred_focal_mechanism().moment_tensor.derived_origin_id
    o = centroid.get_referred_object()
    assert (o.latitude, o.longitude) == (0.0, 0.0)
    assert "of 9" in out[0].preferred_focal_mechanism().comments[0].text
    points = pd.DataFrame({"latitude": 0.0, "longitude": 0.0, "depth": DEPTHS})
    out = run(catalog(), STATIONS, d.stream, trial_sources=points, n_samples=0)
    o = out[0].preferred_focal_mechanism().moment_tensor.derived_origin_id
    assert o.get_referred_object().depth == TRUE_DEPTH


def test_store_from_the_velocity_model():
    """Without a store one is computed from the model (here for two
    stations and two depths, to keep it quick)."""
    d = dataset()
    out = isola.moment_tensors(
        catalog(),
        STATIONS.iloc[:2],
        MODEL,
        d.stream.select(station="[AB]"),
        **(QUICK | dict(depths=[7000.0, 8000.0], n_samples=0, n_bootstrap=0)),
    )
    fm = out[0].preferred_focal_mechanism()
    assert fm.moment_tensor.variance_reduction > 95.0
    with pytest.warns(isola.EventSkippedWarning, match="quarter"):
        isola.moment_tensors(
            catalog(), STATIONS, MODEL, d.stream, **(QUICK | dict(freq_max=0.9))
        )


def test_store_of_a_trial_grid_from_the_velocity_model(monkeypatch):
    """A 5 x 5 grid of trial sources, 125 source-station distances: the
    store is computed on a grid of distances at an eighth of the shortest
    S wavelength and interpolated. The true source is recovered; a store
    that cannot be computed is an error, not a skipped event."""
    from seis.greens import hspec96

    d = dataset()
    kw = QUICK | dict(
        depths=[TRUE_DEPTH],
        horizontal_spacing=1500.0,
        horizontal_extent=3000.0,
        n_samples=0,
        n_bootstrap=0,
        mode="full",
    )
    hspec = hspec96.compute
    asked = []

    def spy(*args, **kwargs):
        asked.append(np.asarray(kwargs["distances"]))
        return hspec(*args, **kwargs)

    monkeypatch.setattr(hspec96, "compute", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = isola.moment_tensors(catalog(), STATIONS, MODEL, d.stream, **kw)
    # 125 source-station distances over 27 km: a grid of 11 at 2.7 km,
    # under an eighth of 2.9 km/s at 0.1 Hz
    (grid,) = asked
    assert len(grid) < 20 and np.diff(grid).max() <= 2900.0 / 0.1 / 8
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), TRUTH, atol=0.02 * np.linalg.norm(TRUTH))
    centroid = fm.moment_tensor.derived_origin_id.get_referred_object()
    assert (centroid.latitude, centroid.longitude) == (0.0, 0.0)
    assert "of 25" in fm.comments[0].text
    dist = np.linspace(30e3, 60e3, 125)
    got, how = isola.core._store_distances(dist, MODEL, 0.1)
    step = MODEL["vs"].min() / 0.1 / 8
    assert how == "linear" and np.diff(got).max() <= step + 1e-6
    assert got[0] == dist[0] and got[-1] == dist[-1]
    few = dist[[0, 60, 124]]
    assert isola.core._store_distances(few, MODEL, 0.1)[1] is None

    def too_big(*args, **kwargs):
        raise ValueError("the request needs about 8e9 wavenumber evaluations")

    monkeypatch.setattr(hspec96, "compute", too_big)
    with pytest.raises(ValueError, match="store="):
        isola.moment_tensors(catalog(), STATIONS, MODEL, d.stream, **kw)
    # a model without shear velocities: hspec96's error, not a skip
    monkeypatch.setattr(hspec96, "compute", hspec)
    for model in (MODEL.drop(columns="vs"), MODEL.assign(vs=np.nan)):
        with pytest.raises(ValueError, match="store="):
            isola.moment_tensors(catalog(), STATIONS, model, d.stream, **kw)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(freq_min=-1.0), "freq_min"),
        (dict(freq_min=0.2), "below freq_max"),
        (dict(horizontal_spacing=0.0), "horizontal_spacing"),
        (dict(horizontal_extent=-1.0), "horizontal_extent"),
        (dict(depths=[np.nan]), "depths"),
        (dict(window_length=0.0), "window_length"),
        (dict(source_time_function="ramp"), "source_time_function"),
        (dict(source_time_function="triangle"), "source_duration"),
        (dict(max_condition_number=np.nan), "max_condition_number"),
        (dict(station_settings=[1]), "DataFrame"),
        (dict(station_settings=pd.DataFrame({"network": ["XX"]})), "station"),
        (
            dict(
                station_settings=pd.DataFrame(
                    {"network": ["X"], "station": "A", "x": 1}
                )
            ),
            "unknown",
        ),
        (
            dict(
                station_settings=pd.DataFrame({"network": "X", "station": ["A", "A"]})
            ),
            "repeats",
        ),
        (
            dict(
                station_settings=pd.DataFrame(
                    {"network": ["X"], "station": "A", "weight": -1.0}
                )
            ),
            "weights",
        ),
        (dict(trial_sources=[1]), "DataFrame"),
        (dict(trial_sources=pd.DataFrame({"latitude": [0.0]})), "lacks"),
        (
            dict(
                trial_sources=pd.DataFrame(
                    {"latitude": [0.0], "longitude": np.nan, "depth": 1.0}
                )
            ),
            "finite",
        ),
        (dict(mode="best"), "mode"),
        (dict(store=None), "velocity_model or a store"),
        (dict(datum=-100.0), "above the model's top"),
    ],
)
def test_bad_parameters(kw, match):
    with pytest.raises(ValueError, match=match):
        run(**kw)


def test_noise_covariance_and_receiver_depth():
    """Pre-event noise gives the data covariance; the receiver depth
    given is the one the datum implies."""
    d = dataset()
    rng = np.random.default_rng(3)
    padded = d.stream.trim(T0 - 120, T0 + 200, pad=True, fill_value=0.0)
    scale = 1e-3 * max(np.abs(tr.data).max() for tr in padded)
    noisy = seis.Stream(
        [
            seis.Trace(
                data=tr.data + scale * rng.standard_normal(tr.stats.npts),
                header=tr.stats,
            )
            for tr in padded
        ]
    )
    out = run(catalog(), STATIONS, noisy, covariance="noise", n_bootstrap=0)
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), TRUTH, atol=0.02 * np.linalg.norm(TRUTH))
    with pytest.warns(isola.MissingWaveformWarning, match="5 station"):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            d.stream,
            store=d.store,
            covariance="noise",
            **QUICK,
        )
    a = run(receiver_depth=0.0, n_samples=0, n_bootstrap=0)
    b = run(n_samples=0, n_bootstrap=0)
    fa, fb = (x[0].preferred_focal_mechanism() for x in (a, b))
    np.testing.assert_array_equal(tensor_of(fa), tensor_of(fb))


def test_records_need_one_rate_and_aligned_components():
    """A station whose components differ in rate or start is left out."""
    d = dataset()
    a = d.stream.select(station="A")
    other = d.stream.select(station="[BCDE]")
    slow = seis.Stream([a[0].replace_stats(sampling_rate=1.0), *a[1:]])
    late = seis.Stream(
        [a[0].replace_stats(starttime=a[0].stats.starttime + 0.3), *a[1:]]
    )
    for bad in (slow, late):
        with pytest.warns(isola.MissingWaveformWarning, match="XX.A"):
            out = isola.moment_tensors(
                catalog(), STATIONS, None, bad + other, store=d.store, **QUICK
            )
        mt = out[0].preferred_focal_mechanism().moment_tensor
        assert mt.data_used[0].station_count == 4


def test_catalog_helpers():
    """A single trace is a stream; the default depths are the origin's
    and 1 to 5 km above and below."""
    from types import SimpleNamespace

    from seis.source.isola import _catalog as C

    tr = dataset().stream[0]
    assert C.stream_for(tr, "x") == [tr]
    assert C.stream_for({"y": tr}, "x") == []
    origin = SimpleNamespace(latitude=0.0, longitude=0.0, depth=8000.0)
    points = C.trial_sources(origin, None, None, 1000.0, 0.0)
    np.testing.assert_array_equal(points["depth"], 8000.0 + 1000.0 * np.arange(-5, 6))


def _records(traces, inventory, missing, split=None):
    """`_catalog.records()` of station A's ``traces`` with the receivers of
    ``inventory``."""
    from seis.core.stations import StationLookup
    from seis.source.isola import _catalog as C

    return C.records(
        "x",
        list(traces),
        StationLookup(inventory),
        None,
        T0.ns,
        window_length=100.0,
        window_samples=1024,
        freq_min=0.02,
        freq_max=0.1,
        noise=False,
        datum=0.0,
        receiver_depth=None,
        missing_waveforms=missing,
        missing_stations=missing,
        split_stations=[] if split is None else split,
    )


def test_records_take_aligned_traces_at_one_position():
    """Of covering segments, the first three that align (not the first of
    each component); a receiver whose rows disagree on its position, or
    whose epoch ends at the origin time, is left out."""
    from seis.core.warnings import StationPositionWarning

    a = dataset().stream.select(station="A")
    z, n, e = (a.select(component=c)[0] for c in "ZNE")
    # an N segment a quarter sample late, first in the list
    late = n.replace_stats(starttime=n.stats.starttime + 0.25 / n.stats.sampling_rate)
    inventory = STATIONS.iloc[:1]
    missing: list[str] = []
    rec = _records([z, late, n, e], inventory, missing)
    assert not missing and rec is not None
    np.testing.assert_array_equal(rec.data[0, 1], n.slice(T0).data[:200])
    # the station's only rows, of other locations, at two positions
    here = inventory.assign(location="00", channel="HHZ")
    there = here.assign(location="10", latitude=inventory["latitude"] + 0.1)
    with pytest.warns(StationPositionWarning):
        assert _records([z, n, e], pd.concat([here, there]), missing) is None
    assert missing == ["XX.A (x)"]
    # an epoch that ends at the origin time
    ended = inventory.assign(end_date=pd.Timestamp(T0.ns, unit="ns"))
    missing.clear()
    assert _records([z, n, e], ended, missing) is None
    assert missing == ["XX.A (x)"]
    # each component's channel found, the east one 0.1 degrees away
    rows = pd.concat([inventory] * 3).assign(
        location=z.stats.location, channel=[tr.stats.channel for tr in (z, n, e)]
    )
    rows["latitude"] = rows["latitude"].to_numpy() + np.array([0.0, 0.0, 0.1])
    missing.clear()
    split: list[str] = []
    assert _records([z, n, e], rows, missing, split) is None
    assert (missing, split) == ([], ["XX.A (x)"])
    rows["latitude"] = inventory["latitude"].iloc[0]
    assert _records([z, n, e], rows, missing, split) is not None


def test_components_at_different_positions():
    """A station whose three channels are at different positions is not
    used, with one warning."""
    from seis.core.warnings import StationPositionWarning

    d = dataset()
    a = d.stream.select(station="A")
    rows = pd.concat([STATIONS.iloc[:1]] * 3).assign(
        location=a[0].stats.location, channel=[tr.stats.channel for tr in a]
    )
    rows["latitude"] = rows["latitude"].to_numpy() + np.array([0.0, 0.0, 0.1])
    stations = pd.concat([rows, STATIONS.iloc[1:]])
    with pytest.warns(StationPositionWarning, match="components at different"):
        out = isola.moment_tensors(
            catalog(), stations, None, d.stream, store=d.store, **QUICK
        )
    used = out[0].preferred_focal_mechanism().moment_tensor.data_used
    assert [u.station_count for u in used] == [4]


def test_records_take_the_covering_segment_and_its_instrument():
    """Of several segments of an instrument, the one covering the window;
    the coordinates of the instrument recorded, not the station's first."""

    d = dataset()
    a = d.stream.select(station="A")
    buried = seis.Stream([tr.replace_stats(location="10") for tr in a])
    early = seis.Stream(
        [tr.slice(T0 - 20, T0 - 5).replace_stats(location="10") for tr in a]
    )
    inventory = pd.concat(
        [
            STATIONS.iloc[:1].assign(location="00", channel=["XXZ"], depth=0.0),
            STATIONS.iloc[:1].assign(location="10", channel=["XXZ"], depth=200.0),
        ]
    )
    missing: list[str] = []
    rec = _records(early + buried, inventory, missing)
    assert not missing
    assert rec is not None
    assert rec.stations["location"].tolist() == ["10"]
    assert rec.stations["receiver_depth"].tolist() == [200.0]
    assert [c[2] for c in rec.channels] == ["10"] * 3
    np.testing.assert_array_equal(rec.data[0, 0], buried[0].slice(T0).data[:200])
