"""`seis.source.isola.moment_tensors` on synthetic records of a known
source, computed with a seis.greens store."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import obspy
import pandas as pd
import pytest
from isola_helpers import (
    DEPTHS,
    MODEL,
    QUICK,
    RATE,
    STATIONS,
    T0,
    TRUE_DEPTH,
    TRUE_SHIFT,
    TRUTH,
    catalog,
    dataset,
    records,
)
from shared import restated, slow

import seis
import seis.source.isola as isola
from seis.core import tables as T
from seis.core._lanes import lanes
from seis.core.stations import channel_table
from seis.warnings import (
    ChannelSkippedWarning,
    CoarseStoreWarning,
    EventSkippedWarning,
    IllConditionedWarning,
    MissingElevationWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    PoorFitWarning,
    SearchEdgeWarning,
)


def tensor_of(fm) -> np.ndarray:
    t = fm.moment_tensor.tensor
    return np.array([t.m_rr, t.m_tt, t.m_pp, t.m_rt, t.m_rp, t.m_tp])


def run(*args, **kw):
    d = dataset()
    with warnings.catch_warnings():
        for kind in (IllConditionedWarning, MissingWaveformWarning, PoorFitWarning):
            warnings.simplefilter("ignore", kind)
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
    # is half the duration later, off the 0.5 s samples for 1.5 s. The
    # input origin is preferred for the triangle, as seis's locators set it
    for shape, duration in [("triangle", 1.5), ("boxcar", 2.0)]:
        cat = catalog()
        if shape == "triangle":
            cat[0].preferred_origin_id = cat[0].origins[0].resource_id
        out = run(
            cat,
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
        # modelled from the result (at its tensor's origin, the centroid,
        # whether or not the input origin is preferred), the records come
        # back on time
        assert out[0].origins[-1] is centroid
        assert (out[0].preferred_origin() is None) is (shape == "boxcar")
        data = records(dc, source_time_function=shape, duration=duration)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spool = seis.greens.seismograms(
                dataset().store,
                out[0],
                STATIONS,
                quantity="velocity",
                sampling_rate=RATE,
                datum=0.0,
            )
        model = spool.to_obspy().trim(T0 - 20, T0 + 200, pad=True, fill_value=0.0)
        for a, b in zip(model, data, strict=True):
            assert a.stats.starttime == b.stats.starttime
            scale = np.abs(b.data).max()
            np.testing.assert_allclose(a.data, b.data, atol=1e-2 * scale)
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
    with pytest.warns(EventSkippedWarning, match="negative moment"):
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


def test_station_settings_and_warnings(monkeypatch):
    """Unknown and incomplete stations are left out with warnings; the
    settings weigh components and set each station's band (``freqmin``,
    ``freqmax``; NaN for the function's)."""
    from seis.source.isola import _catalog as IC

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
            "freqmin": [0.03, np.nan, np.nan, 0.04, np.nan],
            "freqmax": [np.nan, 0.08, np.nan, 0.09, np.nan],
        }
    )
    built, original = [], IC.records

    def keep(*args, **kwargs):
        built.append(original(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(IC, "records", keep)
    with (
        pytest.warns(MissingStationWarning, match="XX.Q"),
        pytest.warns(MissingWaveformWarning, match="XX.A"),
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
    # B, C and D, in that order, with their own bands where given
    (rec,) = built
    assert rec.stations["station"].tolist() == ["B", "C", "D"]
    np.testing.assert_array_equal(rec.freqmin, [0.02, 0.02, 0.04])
    np.testing.assert_array_equal(rec.freqmax, [0.08, 0.1, 0.09])


def test_skipped_events_and_poor_fits():
    d = dataset()
    cat = catalog(2)
    cat[1].origins[0].depth = None
    with pytest.warns(EventSkippedWarning, match="position"):
        out = isola.moment_tensors(
            cat, STATIONS, None, d.stream, store=d.store, **QUICK
        )
    assert len(out[1].focal_mechanisms) == 0
    with (
        pytest.warns(EventSkippedWarning, match="no usable station"),
        pytest.warns(MissingWaveformWarning, match="5 station"),
    ):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            d.stream.slice(T0, T0 + 10),
            store=d.store,
            **QUICK,
        )
    with pytest.warns(EventSkippedWarning, match="below the model"):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            d.stream,
            store=d.store,
            **(QUICK | dict(depths=[-500.0])),
        )
    rng = np.random.default_rng(0)
    noisy = obspy.Stream(
        [
            obspy.Trace(data=rng.standard_normal(tr.stats.npts) * 1e-9, header=tr.stats)
            for tr in d.stream
        ]
    )
    with pytest.warns(PoorFitWarning, match="variance reduction"):
        isola.moment_tensors(catalog(), STATIONS, None, noisy, store=d.store, **QUICK)
    with pytest.warns(IllConditionedWarning, match="condition number"):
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


def test_best_solution_at_an_end_of_the_search():
    """A `SearchEdgeWarning` names each end of the search that the best
    solution is at: the true depth as the shallowest trial depth, the
    true shift as the last one, the epicentre as the southernmost trial
    source. A search of one value has no ends, and the true source inside
    of all of them gives no warning."""

    def edges(**kw) -> list[str]:
        kw = dict(n_samples=0, n_bootstrap=0) | kw
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run(catalog(), STATIONS, dataset().stream, **kw)
        return [str(w.message) for w in caught if w.category is SearchEdgeWarning]

    (message,) = edges(depths=DEPTHS[2:])
    assert message.endswith("smi:local/isola-test/0 (depth 8000 m)")
    (message,) = edges(time_shift_max=TRUE_SHIFT)
    assert message.endswith("(time shift 1 s)")
    north = pd.DataFrame(
        {"latitude": [0.0, 0.005, 0.01], "longitude": 0.0, "depth": TRUE_DEPTH}
    )
    (message,) = edges(trial_sources=north)
    assert message.endswith("(edge of the trial sources)")
    (message,) = edges(depths=DEPTHS[:3], time_shift_min=TRUE_SHIFT)
    assert message.endswith("(time shift 1 s, depth 8000 m)")
    assert edges() == []
    one = dict(time_shift_min=TRUE_SHIFT, time_shift_max=TRUE_SHIFT)
    assert edges(depths=[TRUE_DEPTH], **one) == []
    around = pd.concat([north, north.assign(latitude=-0.005)])
    assert edges(trial_sources=around) == []
    # a source above the surface is not searched, and is no end
    above = pd.DataFrame({"latitude": [-0.01], "longitude": 0.0, "depth": -100.0})
    (message,) = edges(trial_sources=pd.concat([above, north]))
    assert message.endswith("(edge of the trial sources)")
    # the edge of a grid, and of sources on both sides of 180 degrees
    grid = isola._catalog.trial_sources(
        SimpleNamespace(latitude=60.0, longitude=20.0), None, [1e3, 2e3], 1e3, 2e3
    )
    edge = grid["edge"].to_numpy().reshape(5, 5, 2)
    assert not edge[1:-1, 1:-1].any() and edge.sum() == 2 * 16
    lon = pd.DataFrame({"latitude": 0.0, "longitude": [179.0, -180.0, -179.0]})
    table = isola._catalog.with_edges(lon)
    assert table["edge"].tolist() == [True, False, True]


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
    with pytest.warns(EventSkippedWarning, match="quarter"):
        isola.moment_tensors(
            catalog(), STATIONS, MODEL, d.stream, **(QUICK | dict(freqmax=0.9))
        )


def test_store_of_a_trial_grid_from_the_velocity_model(monkeypatch):
    """A 5 x 5 grid of trial sources, 125 source-station distances: the
    store is computed on a grid of distances at most an eighth of the
    shortest S wavelength (less for sources shallower than 8 km) and a
    tenth of the distance from the shallowest source apart, and
    interpolated. The true source is recovered; a store that cannot be
    computed is an error naming the event and its stations, not a
    skipped event."""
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
    # 125 source-station distances over 32 km: a grid of 10, 3.6 km
    # apart (an eighth of 2.9 km/s at 0.1 Hz; the source at 8 km)
    (grid,) = asked
    assert len(grid) == 10 and np.diff(grid).max() <= 2900.0 / 0.1 / 8 + 1e-6
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.02, error
    centroid = fm.moment_tensor.derived_origin_id.get_referred_object()
    assert (centroid.latitude, centroid.longitude) == (0.0, 0.0)
    assert "of 25" in fm.comments[0].text
    # far, the wavelength sets the spacing (finer for a source at 3 km
    # than at 8 km, and at 1 km no finer than a third); near, the depth
    dist = np.linspace(500.0, 60e3, 500)
    vs = MODEL["vs"].to_numpy()
    wave = vs.min() / 0.1 * isola.core.DISTANCE_SPACING
    for height, scale in [(3000.0, 3 / 8), (1000.0, 1 / 3), (9000.0, 1.0)]:
        got = isola.core._store_distances(dist, vs, 0.1, height)
        step = np.minimum(
            wave * scale, isola.core.GEOMETRY_SPACING * np.hypot(got[:-1], height)
        )
        assert len(got) < len(dist) and np.all(np.diff(got) <= step + 1e-6)
        assert np.isclose(np.diff(got)[-2], wave * scale)
        assert got[0] == dist[0] and got[-1] == dist[-1]
    got = isola.core._store_distances(dist, vs, 0.1, 1000.0)
    assert np.diff(got)[0] < 200.0
    wide = isola.core._store_distances(dist, vs, 0.1, 1000.0, shallow=False)
    assert np.isclose(np.diff(wide)[-2], wave)
    # a receiver at a source's depth: no larger steps than the geometry's,
    # and no step at all from 0
    close = np.array([1.0, 1.5, 2.0])
    for few, height in [
        (dist[[0, 250, 499]], 3000.0),
        (dist[:2], 3000.0),
        (dist[:1], 3000.0),
        (close, 0.0),
        (np.r_[0.0, close], 0.0),
    ]:
        got = isola.core._store_distances(few, vs, 0.1, height)
        np.testing.assert_array_equal(got, few)


def test_store_of_a_station_near_the_epicentre():
    """A station 3.1 km from the epicentre, nearer than the trial depths:
    noise-free records from exact Green's functions, inverted on a 5 x 5
    x 5 grid with the store computed from the model. Distances spaced by
    an eighth of the wavelength alone gave a tensor 10 % off, 3.3 degrees
    (Kagan) from the truth, at a centroid 1 km too deep; spaced by the
    source's depth too, the truth to within 2 % (measured 0.9 %, 0.2
    degrees)."""
    from seis import greens
    from seis.core.geo import gps2dist_azimuth

    near = pd.DataFrame(
        {"network": "XX", "station": ["G"], "latitude": [0.028], "longitude": [0.0]}
    )
    stations = pd.concat([STATIONS, near.assign(elevation=0.0)], ignore_index=True)
    dist = gps2dist_azimuth(0.0, 0.0, stations["latitude"], stations["longitude"])[0]
    assert 3000.0 < dist.min() < 3200.0
    exact = greens.hspec96.compute(
        MODEL,
        source_depths=[TRUE_DEPTH],
        distances=np.unique(dist),
        sampling_rate=2.0,
        duration=150.0,
    )
    src = greens.source(0.0, 0.0, TRUE_DEPTH, T0 + TRUE_SHIFT, moment_tensor=TRUTH)
    spool = greens.seismograms(
        exact, src, stations, quantity="velocity", sampling_rate=2.0, datum=0.0
    )
    stream = spool.to_obspy().trim(T0 - 20, T0 + 200, pad=True, fill_value=0.0)
    kw = QUICK | dict(
        horizontal_spacing=1500.0,
        horizontal_extent=3000.0,
        n_samples=0,
        n_bootstrap=0,
        mode="full",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoarseStoreWarning)
        warnings.simplefilter("error", PoorFitWarning)
        # CN 16: the near station's large amplitudes dominate
        warnings.simplefilter("ignore", IllConditionedWarning)
        out = isola.moment_tensors(catalog(), stations, MODEL, stream, **kw)
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.02, error
    centroid = fm.moment_tensor.derived_origin_id.get_referred_object()
    assert (centroid.latitude, centroid.longitude, centroid.depth) == (
        0.0,
        0.0,
        TRUE_DEPTH,
    )
    assert abs(centroid.time - (T0 + TRUE_SHIFT)) < 0.01


def test_store_beyond_hspec96s_limit(monkeypatch):
    """A store hspec96 refuses (its work limit) is computed again with
    distances an eighth of the wavelength apart whatever the depth, with
    a `CoarseStoreWarning` naming the event; if that fails too, the
    error names the event, its stations and both refusals."""
    from seis.greens import hspec96

    d = dataset()
    kw = QUICK | dict(depths=[4000.0, TRUE_DEPTH], n_samples=0, n_bootstrap=0)
    kw |= dict(horizontal_spacing=1500.0, horizontal_extent=1500.0, mode="full")
    hspec = hspec96.compute
    asked = []

    def limited(*args, **kwargs):
        asked.append(len(kwargs["distances"]))
        if len(asked) == 1 or fail:
            raise ValueError("the request needs about 8e9 wavenumber evaluations")
        return hspec(*args, **kwargs)

    monkeypatch.setattr(hspec96, "compute", limited)
    fail = False
    with pytest.warns(CoarseStoreWarning, match="isola-test/0"):
        out = isola.moment_tensors(catalog(), STATIONS, MODEL, d.stream, **kw)
    assert asked[1] < asked[0]  # an eighth, not a sixteenth, of the wavelength
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.02, error
    fail = True
    with pytest.raises(ValueError, match=r"isola-test/0.*XX\.A.*store=") as e:
        isola.moment_tensors(catalog(), STATIONS, MODEL, d.stream, **kw)
    message = str(e.value)  # each refusal: of either band, on either distances
    assert message.count("8e9") == 4 and f"at {asked[-1]} distances" in message


@pytest.mark.parametrize(
    "model", [MODEL.drop(columns="vs"), MODEL.assign(vs=np.nan)], ids=["none", "nan"]
)
def test_model_without_shear_velocities(model):
    """An error that names them, not a skipped event."""
    d = dataset()
    with pytest.raises(ValueError, match="vs"):
        isola.moment_tensors(catalog(), STATIONS, model, d.stream, **QUICK)


@pytest.mark.parametrize("model", [MODEL[:0], MODEL.assign(top=[np.nan, 1.0, 2.0])])
def test_model_without_layers(model):
    d = dataset()
    with pytest.raises(ValueError, match="velocity_model: must have layers"):
        isola.moment_tensors(catalog(), STATIONS, model, d.stream, **QUICK)


def test_store_depths():
    """Depths 1/24 of the layer's S wavelength apart at most, from the top to
    just above the bottom of each layer; near a receiver a tenth of the
    distance to it; the depths themselves where they are fewer."""
    top, vs = MODEL["top"].to_numpy(), MODEL["vs"].to_numpy()
    depths, surface = np.linspace(1000.0, 12000.0, 500), np.zeros(1)
    got = isola.core._store_depths(depths, surface, 50e3, top, vs, 0.1, 1e-3)
    assert (got[0], got[-1]) == (1000.0, 12000.0) and len(got) < 20
    assert {top[1] - 1e-3, top[1]} <= set(got)
    above, below = got[got < top[1]], got[got >= top[1]]
    assert np.diff(above).max() <= vs[0] / 0.1 / 24 + 1e-6
    assert vs[0] / 0.1 / 24 < np.diff(below).max() <= vs[1] / 0.1 / 24 + 1e-6
    near = isola.core._store_depths(depths, surface, 100.0, top, vs, 0.1, 1e-3)
    assert np.isclose(near[1] - near[0], 0.1 * np.hypot(100.0, 1000.0))
    # the deepest at an interface: the source just above it stays in its layer
    ending = np.r_[np.linspace(2500.0, 2999.0, 9), 3000.0]
    got = isola.core._store_depths(ending, surface, 20e3, top, vs, 0.1, 1e-3)
    np.testing.assert_allclose(got, [2500.0, 2999.999, 3000.0])
    for few in (depths[:2], depths[[0, 200, 499]]):
        same = isola.core._store_depths(few, surface, 50e3, top, vs, 0.1, 1e-3)
        np.testing.assert_array_equal(same, few)


def test_stations_at_many_depths(monkeypatch):
    """Stations of different elevations and burial depths (#138): the store
    has few depths however many stations there are, and what hspec96 refuses
    is asked for to a lower frequency: four times freqmax, or more where the
    first arrival comes soon after the origin time."""
    from seis.greens import hspec96

    asked = []

    def refused(*args, **kwargs):
        asked.append(kwargs)
        raise ValueError("the request needs about 8e9 wavenumber evaluations")

    monkeypatch.setattr(hspec96, "compute", refused)
    n = 60
    trial = np.arange(3000.0, 13001.0, 1000.0)[:, None]
    slant = np.hypot(20e3, 3000.0)
    for nearest, bands in (
        (60e3, {1.25, 0.4}),
        (20e3, {1.25, 2.0 * MODEL["vp"].max() / slant}),
        (5e3, {1.25}),
    ):
        asked.clear()
        with pytest.raises(ValueError, match="store="):
            isola.core._computed_store(
                MODEL,
                np.linspace(nearest, 90e3, n),
                source_depths=trial + 17.0 * np.arange(n),
                receiver_depths=np.resize([0.0, 1.0, 28.0], n),
                sampling_rate=5.0,
                duration=100.0,
                freqmax=0.1,
                where="event x",
                names=["XX.A"],
                coarse=[],
            )
        assert {kw["max_frequency"] for kw in asked} == bands
        assert max(len(kw["source_depths"]) for kw in asked) < 20
        assert len(asked[0]["receiver_depths"]) == 2


@slow  # 90 s; test_stations_at_many_depths looks at the requests alone
@pytest.mark.parametrize("narrow", [False, True])
def test_tensor_of_stations_at_many_depths(monkeypatch, narrow):
    """The case of #138: noise-free records of six stations, each from exact
    Green's functions at its own depths, give the tensor to 2 % (measured 1
    %), with the band that hspec96 is asked for first or the lower one."""
    import seis
    from seis import greens
    from seis.core.geo import gps2dist_azimuth

    n = 6
    angle, radius = np.arange(n) * 2 * np.pi / n, np.linspace(0.2, 0.6, n)
    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{k}" for k in range(n)],
            "latitude": radius * np.cos(angle),
            "longitude": radius * np.sin(angle),
            "elevation": 100.0 * np.arange(n),
            "depth": np.resize([0.0, 1.0, 28.0], n),
        }
    )
    dist = gps2dist_azimuth(0.0, 0.0, stations["latitude"], stations["longitude"])[0]
    src = greens.source(0.0, 0.0, TRUE_DEPTH, T0, moment_tensor=TRUTH)
    patches = []
    for k in range(n):
        one = stations.iloc[[k]].reset_index(drop=True)
        exact = greens.hspec96.compute(
            MODEL,
            source_depths=[TRUE_DEPTH + 100.0 * k],
            receiver_depths=one["depth"],
            distances=dist[[k]],
            sampling_rate=5.0,
            duration=150.0,
            lead=15.0,
        )
        patches += greens.seismograms(exact, src, one, quantity="velocity")
    compute, bands = greens.hspec96.compute, []

    def limited(*args, **kwargs):
        if narrow and kwargs["max_frequency"] == 1.25:
            raise ValueError("the request needs about 8e9 wavenumber evaluations")
        bands.append(kwargs["max_frequency"])
        return compute(*args, **kwargs)

    monkeypatch.setattr(greens.hspec96, "compute", limited)
    out = isola.moment_tensors(
        catalog(),
        stations,
        MODEL,
        seis.Spool(patches),
        freqmin=0.02,
        freqmax=0.1,
        window_length=100.0,
        mode="full",
    )
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.02, error
    (band,) = bands
    assert 0.4 < band < 0.8 if narrow else band == 1.25


def test_narrower_band_in_a_short_window(monkeypatch):
    """The store of the narrower band starts two periods before the first
    arrival, also where the window is short: the tensor is within 0.1 %
    (measured 0.02 %; 0.18 % with hspec96's lead, a twentieth of the
    window). A source shorter than the band gives no warning: what the band
    lacks is filtered out."""
    import seis
    from seis import greens
    from seis.core.geo import gps2dist_azimuth
    from seis.warnings import ShortSourceWarning

    angle = np.arange(6) * np.pi / 3
    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{k}" for k in range(6)],
            "latitude": 0.54 * np.cos(angle),
            "longitude": 0.54 * np.sin(angle),
            "elevation": 0.0,
            "depth": 0.0,
        }
    )
    dist = gps2dist_azimuth(0.0, 0.0, stations["latitude"], stations["longitude"])[0]
    stf = dict(source_time_function="triangle", duration=1.0)
    src = greens.source(0.0, 0.0, TRUE_DEPTH, T0, moment_tensor=TRUTH, **stf)
    compute, asked = greens.hspec96.compute, []
    exact = compute(
        MODEL,
        source_depths=[TRUE_DEPTH],
        receiver_depths=[0.0],
        distances=[dist.min() - 1.0, dist.max() + 1.0],
        sampling_rate=5.0,
        duration=80.0,
        lead=15.0,
    )
    patches = greens.seismograms(exact, src, stations, quantity="velocity")

    def limited(*args, **kwargs):
        if kwargs["max_frequency"] == 1.25:
            raise ValueError("the request needs about 8e9 wavenumber evaluations")
        asked.append(kwargs)
        return compute(*args, **kwargs)

    monkeypatch.setattr(greens.hspec96, "compute", limited)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShortSourceWarning)
        out = isola.moment_tensors(
            catalog(),
            stations,
            MODEL,
            seis.Spool(patches),
            depths=[TRUE_DEPTH],
            freqmin=0.03,
            freqmax=0.1,
            window_length=30.0,
            source_time_function="triangle",
            source_duration=1.0,
            mode="full",
            n_samples=0,
            n_bootstrap=0,
        )
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.001, error
    (kw,) = asked
    assert np.isclose(kw["max_frequency"], 0.4) and np.isclose(kw["lead"], 5.0)


@slow  # half a minute; test_store_beyond_hspec96s_limit fakes the refusal
def test_regional_store_at_1_hz(monkeypatch):
    """20 stations 10 to 300 km away, a 5 x 5 grid at 2 km, 11 depths
    from 4 km, 0.1 Hz, records at 1 Hz and 300 s: the store hspec96
    refuses on the finer spacing (173 distances) is computed on 96, an
    eighth of the wavelength (3625 m) apart at most."""
    from seis.greens import hspec96

    hspec = hspec96.compute
    asked = []

    def spy(*args, **kwargs):
        asked.append(np.asarray(kwargs["distances"]))
        return hspec(*args, **kwargs)

    monkeypatch.setattr(hspec96, "compute", spy)
    rng = np.random.default_rng(0)
    r = np.linspace(10e3, 300e3, 20)
    angle = rng.uniform(0, 2 * np.pi, 20)
    x, y = np.meshgrid(np.arange(-2, 3) * 2000.0, np.arange(-2, 3) * 2000.0)
    dist = np.hypot(
        (r * np.cos(angle))[None, :] - x.ravel()[:, None],
        (r * np.sin(angle))[None, :] - y.ravel()[:, None],
    )
    coarse: list[str] = []
    store = isola.core._computed_store(
        MODEL,
        dist,
        source_depths=np.arange(4000.0, 14001.0, 1000.0)[:, None],
        receiver_depths=np.zeros(20),
        sampling_rate=1.0,
        duration=300.0,
        freqmax=0.1,
        where="event x",
        names=["XX.A"],
        coarse=coarse,
    )
    assert coarse == ["event x"]
    fine, wide = asked
    assert (len(fine), len(wide)) == (173, 96)
    assert (wide[0], wide[-1]) == (dist.min(), dist.max())
    assert np.diff(wide).max() <= 2900.0 / 0.1 / 8 + 1e-6
    assert store.index["distance_max"].max() >= dist.max()


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(freqmin=-1.0), "freqmin"),
        (dict(freqmin=0.2), "below freqmax"),
        (dict(horizontal_spacing=0.0), "horizontal_spacing"),
        (dict(noise_duration=-1.0), "noise_duration"),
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
        (dict(covariance="noise", noise_duration=0.2), "0 sample.*2 or more"),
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
    padded = d.stream.copy().trim(T0 - 120, T0 + 200, pad=True, fill_value=0.0)
    scale = 1e-3 * max(np.abs(tr.data).max() for tr in padded)
    noisy = obspy.Stream(
        [
            obspy.Trace(
                data=tr.data + scale * rng.standard_normal(tr.stats.npts),
                header=tr.stats,
            )
            for tr in padded
        ]
    )
    out = run(catalog(), STATIONS, noisy, covariance="noise", n_bootstrap=0)
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), TRUTH, atol=0.02 * np.linalg.norm(TRUTH))
    # a station with less noise cuts the others': the warning says how much
    first = noisy[0].stats.station
    shorter = obspy.Stream(
        [tr.slice(T0 - 110) if tr.stats.station == first else tr for tr in noisy]
    )
    with pytest.warns(
        MissingWaveformWarning,
        match=rf"XX\.{first} \(.*: 220 samples, others up to 241; a window is 200\)",
    ):
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            shorter,
            store=d.store,
            covariance="noise",
            **QUICK | dict(n_samples=0, n_bootstrap=0),
        )
    with pytest.warns(MissingWaveformWarning, match=r"5 station.*noise before"):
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


@pytest.mark.parametrize(
    ("column", "value", "shown"),
    [
        ("elevation", np.inf, r"elevation \(inf m\) and burial depth \(0\.0 m\)"),
        ("elevation", -np.inf, r"elevation \(-inf m\)"),
        ("depth", np.inf, r"burial depth \(inf m\)"),
    ],
)
def test_infinite_elevations_are_errors(column, value, shown):
    """(They gave a huge finite depth, about 1.8e308 m.)"""
    stations = channel_table(STATIONS)
    stations[column] = stations[column].where(stations["station"] != "B", value)
    with pytest.raises(
        ValueError, match=rf"station XX\.B: the .*{shown}.*must be finite"
    ):
        run(catalog(), stations, dataset().stream, n_samples=0, n_bootstrap=0)


def test_stations_without_an_elevation_are_at_sea_level(result):
    """One warning counts them for all events."""
    stations = channel_table(STATIONS)
    stations["elevation"] = stations["elevation"].mask(stations["station"] == "B")
    d = dataset()
    with pytest.warns(MissingElevationWarning, match=r"^1 station.*: XX\.B$") as w:
        out = isola.moment_tensors(
            catalog(), stations, None, d.stream, store=d.store, mode="full", **QUICK
        )
    assert [r.category for r in w].count(MissingElevationWarning) == 1
    fm, want = (x[0].preferred_focal_mechanism() for x in (out, result))
    np.testing.assert_array_equal(tensor_of(fm), tensor_of(want))


def test_records_need_one_rate_and_aligned_components():
    """A station whose components differ in rate or start is left out."""
    d = dataset()
    a = d.stream.select(station="A")
    other = d.stream.select(station="[BCDE]")
    slow = obspy.Stream([restated(a[0], sampling_rate=1.0), *a[1:]])
    late = obspy.Stream([restated(a[0], starttime=a[0].stats.starttime + 0.3), *a[1:]])
    for bad in (slow, late):
        with pytest.warns(MissingWaveformWarning, match="XX.A"):
            out = isola.moment_tensors(
                catalog(), STATIONS, None, bad + other, store=d.store, **QUICK
            )
        mt = out[0].preferred_focal_mechanism().moment_tensor
        assert mt.data_used[0].station_count == 4


def test_catalog_helpers():
    """The default depths are the origin's and 1 to 5 km above and
    below."""
    from types import SimpleNamespace

    from seis.source.isola import _catalog as C

    origin = SimpleNamespace(latitude=0.0, longitude=0.0, depth=8000.0)
    points = C.trial_sources(origin, None, None, 1000.0, 0.0)
    np.testing.assert_array_equal(points["depth"], 8000.0 + 1000.0 * np.arange(-5, 6))


def _records(traces, inventory, missing, split=None, **kw):
    """`_catalog.records()` of station A's ``traces`` with the receivers of
    ``inventory``; ``kw``: ``noise`` and ``noise_duration``."""
    from seis.core.stations import StationLookup
    from seis.source.isola import _catalog as C

    return C.records(
        "x",
        lanes(traces),
        StationLookup(inventory),
        None,
        T0.ns,
        window_length=100.0,
        window_samples=1024,
        freqmin=0.02,
        freqmax=0.1,
        datum=0.0,
        receiver_depth=None,
        missing_waveforms=missing,
        missing_stations=missing,
        split_stations=[] if split is None else split,
        missing_noise=missing,
        no_elevation=[],
        short_noise=[],
        **({"noise": False, "noise_duration": None, "motion": "velocity"} | kw),
    )


def test_noise_records():
    """The noise before the window: ``noise_duration``, else as much as
    the components and stations all have, from one to four windows; the
    last samples before each window, aligned."""
    from seis.core.stations import StationLookup
    from seis.source.isola import _catalog as C

    rate, window = 2.0, 200  # 100 s

    def ramp(station, c, before, offset):
        """Samples numbered by their time after T0 (s, times 2), plus
        ``offset``, from ``before`` s before T0 to 200 s after."""
        n = round((before + 200.0) * rate)
        stats = dict(
            network="XX",
            station=station,
            channel=f"HH{c}",
            sampling_rate=rate,
            starttime=T0 - before,
        )
        return obspy.Trace(np.arange(n) - before * rate + offset, header=stats)

    short: list[str] = []
    lacking: list[str] = []

    def noise(histories, noise_duration=None, extra=()):
        """The stations used and the length of the noise of stations A,
        B (and C) whose Z N E traces start ``histories`` s before T0
        (after the traces ``extra``), checked sample by sample; the
        stations without the noise are added to ``lacking``, those
        cutting the others' to ``short``."""
        names = "ABC"[: len(histories)]
        traces = [*extra] + [
            ramp(station, c, before, 1000.0 * k + 100.0 * j)
            for k, (station, starts) in enumerate(zip(names, histories, strict=True))
            for j, (c, before) in enumerate(zip("ZNE", starts, strict=True))
        ]
        rec = C.records(
            "x",
            lanes(traces),
            StationLookup(STATIONS.iloc[:3]),
            None,
            T0.ns,
            window_length=100.0,
            window_samples=1024,
            freqmin=0.02,
            freqmax=0.1,
            noise=True,
            noise_duration=noise_duration,
            datum=0.0,
            receiver_depth=None,
            motion="velocity",
            missing_waveforms=[],
            missing_stations=[],
            split_stations=[],
            missing_noise=lacking,
            no_elevation=[],
            short_noise=short,
        )
        if rec is None:
            return None
        # every station's window starts at T0, sample 0 of the ramps
        used = "".join(rec.stations["station"])
        k = np.array(["ABC".index(x) for x in used])
        offsets = (1000.0 * k)[:, None] + (100.0 * np.arange(3))[None, :]
        np.testing.assert_array_equal(
            rec.data, offsets[..., None] + np.arange(window)[None, None, :]
        )
        m = rec.noise.shape[-1]
        np.testing.assert_array_equal(
            rec.noise, offsets[..., None] + np.arange(-m, 0)[None, None, :]
        )
        return used, m

    # the shortest history, B's N: 130 s, 260 samples, where A had 300 s
    assert noise([(400.0, 300.0, 350.0), (200.0, 130.0, 900.0)]) == ("AB", 260)
    assert short == ["XX.B (x: 260 samples, others up to 600; a window is 200)"]
    assert noise([(900.0,) * 3, (1000.0,) * 3]) == ("AB", 4 * window)
    # B has less than a window of noise: left out
    assert noise([(120.0,) * 3, (80.0,) * 3]) == ("A", 240)
    assert lacking == ["XX.B (x)"]
    assert noise([(120.0,) * 3, (80.0,) * 3], noise_duration=30.0) == ("AB", 60)
    assert noise([(900.0,) * 3] * 2, noise_duration=600.0) == ("AB", 1200)
    assert noise([(120.0,) * 3] * 2, noise_duration=200.0) is None
    assert lacking == ["XX.B (x)", "XX.A (x)", "XX.B (x)"]
    # equal histories cut nothing; two stations tied for the least, both
    assert noise([(150.0,) * 3] * 2) == ("AB", 300)
    assert len(short) == 1
    assert noise([(130.0,) * 3, (130.0,) * 3, (131.0,) * 3]) == ("ABC", 260)
    assert short[1:] == [
        f"XX.{s} (x: 260 samples, others up to 262; a window is 200)" for s in "AB"
    ]
    with pytest.raises(ValueError, match=r"0 sample.*2 or more"):
        noise([(120.0,) * 3] * 2, noise_duration=0.2)
    # 1 s is 2 samples at the event's 2 Hz, though 1 at another
    # instrument's 1 Hz
    other = obspy.Trace(
        np.zeros(400),
        header=dict(
            network="XX", station="A", channel="BHZ", sampling_rate=1.0, starttime=T0
        ),
    )
    assert noise([(120.0,) * 3] * 2, noise_duration=1.0, extra=[other]) == ("AB", 2)


def test_records_take_aligned_traces_at_one_position():
    """Of covering segments, the first three that align (not the first of
    each component); a receiver whose rows disagree on its position, or
    whose epoch ends at the origin time, is left out."""
    from seis.warnings import StationPositionWarning

    a = dataset().stream.select(station="A")
    z, n, e = (a.select(component=c)[0] for c in "ZNE")
    # an N segment a quarter sample late, first in the list
    late = restated(n, starttime=n.stats.starttime + 0.25 / n.stats.sampling_rate)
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


def test_patches_spools_and_files_give_the_same_tensor(tmp_path):
    """A spool of single channels, patches of three, a mapping of event ids
    to them and a miniSEED file, as the stream of the same records."""
    stream = dataset().stream
    stations = [stream.select(station=name) for name in STATIONS["station"]]
    patches = seis.Spool([seis.Patch.from_obspy(st) for st in stations])
    (event,) = cat = catalog()
    path = tmp_path / "event.mseed"
    stream.write(path, "MSEED")

    def result(records):
        out = run(cat, STATIONS, records, mode="deviatoric", n_samples=0)
        fm = out[0].preferred_focal_mechanism()
        return tensor_of(fm), [w.get_seed_string() for w in fm.waveform_id]

    want, channels = result(stream)
    assert np.linalg.norm(want - TRUTH) < 0.02 * np.linalg.norm(TRUTH)
    assert channels == [tr.id for tr in stream]
    other = {"another event": stream[:0], event.resource_id.id: patches}
    for given in (seis.spool(stream), patches, other):
        tensor, ids = result(given)
        np.testing.assert_array_equal(tensor, want)
        assert ids == channels
    # (the times of the file are those of its records, in microseconds)
    (tensor, ids), (want, channels) = result(path), result(obspy.read(path))
    np.testing.assert_array_equal(tensor, want)
    assert ids == channels


def test_a_log_channel_of_every_event():
    """One warning for the call names it once."""
    cat, stream = catalog(3), dataset().stream
    log = obspy.Trace(np.ones(9), {"station": "A", "channel": "LOG"})
    log.stats.sampling_rate = 0.0
    given = {event.resource_id.id: [*stream, log] for event in cat}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run(cat, STATIONS, given, mode="deviatoric", n_samples=0)
    said = [w for w in caught if w.category is ChannelSkippedWarning]
    (message,) = (str(w.message) for w in said)
    assert message.count(".A..LOG") == 1
    want = run(catalog(), STATIONS, stream, mode="deviatoric", n_samples=0)[0]
    for event in out:
        fm = event.preferred_focal_mechanism()
        assert tensor_of(fm) == pytest.approx(
            tensor_of(want.preferred_focal_mechanism())
        )


def test_records_of_a_patch():
    """The samples of each component, as float64 whatever the patch holds,
    and where they start; a patch of one station's channels in any order."""
    k = np.arange(420, dtype=np.int32)
    step = np.timedelta64(500, "ms")
    labels = {
        "time": seis.get_coord(
            start=np.datetime64(T0.ns, "ns") - 9 * step - np.timedelta64(200, "ms"),
            step=step,
            shape=len(k),
        ),
        **{
            name: ("channel", [code] * 3)
            for name, code in (("network", "XX"), ("station", "A"), ("location", ""))
        },
        "channel": ("channel", ["HHE", "HHZ", "HHN"]),
    }
    patch = seis.Patch([k, 1000 + k, 2000 + k], labels, ("channel", "time"))
    missing: list[str] = []
    rec = _records(patch, STATIONS.iloc[:1], missing)
    assert not missing
    assert rec.channels == [("XX", "A", "", f"HH{c}") for c in "ZNE"]
    assert rec.data.dtype == np.float64 and rec.sampling_rate == 2.0
    # the first sample at or after the origin time, the tenth, 0.3 s after it
    np.testing.assert_allclose(rec.start, [0.3], atol=1e-12)
    first = np.array([1000.0, 2000.0, 0.0]) + 10
    np.testing.assert_array_equal(rec.data[0], first[:, None] + np.arange(200))
    # (of the units a patch states, and of codes that name one channel)
    stated = patch.update_attrs(data_units="m/s")
    assert _records(stated, STATIONS.iloc[:1], missing) is not None
    for units, right, motion in (
        ("m/s", "m", "displacement"),
        ("m", "m/s", "velocity"),
    ):
        with pytest.raises(ValueError, match=rf"not in {right}: .*{motion}"):
            _records(
                patch.update_attrs(data_units=units),
                STATIONS.iloc[:1],
                missing,
                motion=motion,
            )
    labels["channel"] = ("channel", ["HHE", "HHZ", "HHZ"])
    twice = seis.Patch(patch.data, labels, ("channel", "time"))
    north = patch.select(channel="HHN")
    with pytest.raises(ValueError, match=r"codes XX\.A\.\.HHZ"):
        _records([twice, north], STATIONS.iloc[:1], missing)


def test_gaps_and_the_first_instrument():
    """A gap (masked samples) ends a record: one in the window leaves the
    station out, one before it does not; of two instruments, the one whose
    Z, N or E comes first."""
    inventory = STATIONS.iloc[:1]
    z, n, e = dataset().stream.select(station="A")
    origin = round((T0 - z.stats.starttime) * RATE)

    def holed(tr, at):
        data = np.ma.array(tr.data, mask=False)
        data[at : at + 3] = np.ma.masked
        return obspy.Trace(data=data, header=tr.stats)

    missing: list[str] = []
    assert _records([holed(z, origin + 20), n, e], inventory, missing) is None
    assert missing == ["XX.A (x)"]
    missing.clear()
    rec = _records([holed(z, origin - 20), n, e], inventory, missing)
    assert not missing
    np.testing.assert_array_equal(rec.data, _records([z, n, e], inventory, []).data)
    codes = ["BH1", "HHZ", "HHN", "HHE", "BHZ", "BHN", "BHE"]
    two = [restated(z, channel=code) for code in codes]
    assert [c for *_, c in _records(two, inventory, []).channels] == codes[1:4]


def test_components_at_different_positions():
    """A station whose three channels are at different positions is not
    used, with one warning."""
    from seis.warnings import StationPositionWarning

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
    buried = obspy.Stream([restated(tr, location="10") for tr in a])
    early = obspy.Stream(
        [restated(tr.slice(T0 - 20, T0 - 5), location="10") for tr in a]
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
