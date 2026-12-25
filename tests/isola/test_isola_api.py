"""`seis.source.isola.moment_tensors` on synthetic records of a known
source, computed with a seis.synthetic store."""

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
    RATE,
    STATIONS,
    T0,
    TRUE_DEPTH,
    TRUE_SHIFT,
    TRUTH,
    catalog,
    dataset,
    quick,
    records,
)
from seis._seis import isola as _isola
from shared import restated, slow

import seis
import seis.source.isola as isola
from seis.core import tables as T
from seis.core._lanes import lanes
from seis.core.stations import channel_table
from seis.exceptions import GreensStoreError
from seis.source.isola.core import _trials
from seis.warnings import (
    AdjustedWarning,
    EventSkippedWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    RiskySettingWarning,
    SearchEdgeWarning,
)

#: Settings of a run without its uncertainties.
PLAIN = {"n_samples": 0, "n_bootstrap": 0}

#: Settings of a run with all of them.
NOISE = {"data_variance": 1e-12}


def tensor_of(fm) -> np.ndarray:
    t = fm.moment_tensor.tensor
    return np.array([t.m_rr, t.m_tt, t.m_pp, t.m_rt, t.m_rp, t.m_tp])


def run(*args, **kw):
    d = dataset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingWaveformWarning)
        catalog_, stations, stream = args or (d.input, d.inventory, d.stream)
        return isola.moment_tensors(
            catalog_,
            stations,
            None,
            stream,
            **quick(**{"store": d.store, "mode": "full"} | kw),
        ).catalog


@pytest.fixture(scope="module")
def result():
    return run(settings=NOISE)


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
    assert centroid.time_errors.uncertainty > 0
    assert centroid.depth_errors.uncertainty > 0
    assert centroid is not event.preferred_origin()
    mw = mt.moment_magnitude_id.get_referred_object()
    m0 = np.sqrt((TRUTH[:3] ** 2).sum() + 2 * (TRUTH[3:] ** 2).sum()) / np.sqrt(2)
    assert mw.mag == pytest.approx((np.log10(m0) - 9.1) / 1.5, abs=1e-3)
    assert mw.magnitude_type == "Mw" and event.preferred_magnitude() is mw
    assert mt.scalar_moment == pytest.approx(m0, rel=1e-3)
    assert fm.nodal_planes.nodal_plane_1.strike is not None
    assert fm.principal_axes.t_axis.length > 0 > fm.principal_axes.p_axis.length
    assert len(fm.waveform_id) == 15
    assert mt.data_used[0].station_count == 5
    assert mt.data_used[0].shortest_period == pytest.approx(10.0)
    assert mt.tensor.m_rr_errors.uncertainty > 0
    text = fm.comments[0].text
    assert "variance reduction" in text and "bootstrap median Kagan angle" in text


def test_the_catalog_has_the_best_trial():
    """Of each event, with a covariance, of a triangle, and at places beside the
    epicentre: the trial of the highest correlation is the catalog's solution."""
    d = dataset()
    shape = {"source_time_function": "triangle", "source_duration": 4 / 3}
    kw = quick(
        store=d.store,
        covariance="toeplitz",
        search_radius=1000.0,
        settings=PLAIN | shape,
    )
    events = catalog(2)
    events[1].origins[0].latitude = 1e-3  # (so that the two fit differently)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SearchEdgeWarning)
        found = isola.moment_tensors(
            T.to_tables(events), STATIONS, None, d.stream, **kw
        )
    trials = found.trials
    ids = found.catalog.events["event_id"].tolist()
    assert trials["event_id"].tolist() == np.repeat(ids, 9 * len(DEPTHS)).tolist()
    assert not trials.duplicated(["event_id", "latitude", "longitude", "depth"]).any()
    best = trials.loc[trials.groupby("event_id")["correlation"].idxmax()]
    centroids = found.catalog.origins.query("origin_type == 'centroid'")
    names = ["event_id", "latitude", "longitude", "depth", "time"]
    pd.testing.assert_frame_equal(
        best[names].reset_index(drop=True), centroids[names].reset_index(drop=True)
    )
    tensors = [mt for (mt,) in found.catalog.focal_mechanisms["moment_tensor"]]
    for name in ("variance_reduction", "double_couple"):
        assert best[name].tolist() == [getattr(mt, name) for mt in tensors]
        assert best[name].nunique() == 2


def test_trials_without_a_solution():
    """A depth at which no time has one is missing; without an event there are no
    rows, but the same columns."""
    d = dataset()
    points = pd.DataFrame({"latitude": 0.0, "longitude": 0.0, "depth": DEPTHS[:3]})
    origin = SimpleNamespace(event_id="one", time=pd.Timestamp("2024-01-01"))
    out = {
        "shifts": np.array([-1.0, 0.0, 1.0]),
        "correlation": np.array([[0.2, np.nan, 0.9], [np.nan] * 3, [0.5, 0.5, 0.1]]),
        "variance_reduction": np.array([[0.3, np.nan, 0.8], [np.nan] * 3, [0.2] * 3]),
        "tensor": np.where([[[True]], [[False]], [[True]]], np.ones((3, 3, 6)), np.nan),
    }
    opts = {"source_time_function": "boxcar", "source_duration": 1.0}
    rows = _trials(origin, points, out, opts)
    seconds = (rows["time"] - origin.time).dt.total_seconds()
    np.testing.assert_array_equal(seconds, [1.5, np.nan, -0.5])
    np.testing.assert_array_equal(rows["correlation"], [0.9, np.nan, 0.5])
    np.testing.assert_array_equal(rows["variance_reduction"], [80.0, np.nan, 20.0])
    assert rows["double_couple"].isna().tolist() == [False, True, False]
    # a fixed mechanism whose moment would be negative: a tensor of 0, no solution
    zero = {k: out[k] if k == "shifts" else np.zeros_like(out[k]) for k in out}
    fit = _trials(origin, points, zero, opts).drop(columns=[*points, "event_id"])
    assert fit.isna().all(axis=None)
    # but a solution that correlates with nothing is one
    flat = _trials(origin, points, out | {"correlation": zero["correlation"]}, opts)
    np.testing.assert_array_equal(flat["correlation"], [0.0, np.nan, 0.0])
    for given in (catalog(0), T.to_tables(catalog(0))):
        with pytest.warns(EventSkippedWarning, match="it has no events"):
            none = isola.moment_tensors(
                given, STATIONS, None, d.stream, store=d.store, **quick()
            )
        assert T.object_kind(none.catalog) == T.object_kind(given)
        assert none.trials.empty
        assert none.trials.dtypes.to_dict() == rows.dtypes.to_dict()


@pytest.mark.parametrize("kind", ["tables", "obspy"])
def test_kinds(result, kind):
    from shared import as_kind

    out = run(as_kind(dataset().input, kind), STATIONS, dataset().stream)
    assert T.object_kind(out) == kind
    fm = T.to_tables(out).focal_mechanisms
    want = T.to_tables(result).focal_mechanisms
    np.testing.assert_allclose(fm["strike_1"], want["strike_1"])


def test_double_couple_mode_and_source_time_function(monkeypatch):
    """The double-couple label, and the centroid time of a triangle: half its duration
    after the time shift it starts at."""
    from seis.source import double_couple_tensor

    dc = double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    out = run(
        catalog(),
        STATIONS,
        records(dc),
        mode="double_couple",
        settings={"n_samples": None, "n_bootstrap": 0},
    )
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), dc, atol=2e-3 * 1e15)
    assert fm.moment_tensor.inversion_type == "double couple"
    assert fm.moment_tensor.tensor.m_rr_errors.uncertainty is None
    assert "bootstrap" not in fm.comments[0].text
    # records of a triangle or boxcar starting at T0 + 1 s: the centroid
    # is half the duration later, off the 0.5 s samples for 1.5 s. The
    # input origin is preferred for the triangle, as seis's locators set it
    for shape, duration in [("triangle", 1.5), ("boxcar", 2.0)]:
        cat = catalog()
        if shape == "triangle":
            cat[0].preferred_origin_id = cat[0].origins[0].resource_id
            cat[0].magnitudes = [obspy.core.event.Magnitude(mag=1.0)]
            cat[0].preferred_magnitude_id = cat[0].magnitudes[0].resource_id
        out = run(
            cat,
            STATIONS,
            records(dc, source_time_function=shape, duration=duration),
            mode="deviatoric",
            settings=PLAIN | dict(source_time_function=shape, source_duration=duration),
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
        # (the new magnitude is preferred beside an older one)
        mags = out[0].magnitudes
        assert out[0].preferred_magnitude() is mags[-1]
        assert len(mags) == (2 if shape == "triangle" else 1)
        data = records(dc, source_time_function=shape, duration=duration)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spool = seis.synthetic.seismograms(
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


def test_the_label_of_isolas_deviatoric_fallback(monkeypatch):
    """Where ISOLA finds no double couple it leaves the deviatoric tensor, which
    the row says. (`test_no_double_couple`: seis has no solution.)"""
    search = _isola.moment_tensors

    def refused(*args, **kw):
        out = search(*args, **kw)
        return out | {"constrained": np.zeros_like(out["constrained"])}

    fake = SimpleNamespace(**vars(_isola) | {"moment_tensors": refused})
    monkeypatch.setattr(isola.core, "_isola", fake)
    d = dataset()
    kw = quick(mode="double_couple", settings={"n_samples": None})
    out = isola.legacy.moment_tensors(
        catalog(), STATIONS, None, d.stream, store=d.store, **kw
    ).catalog
    mt = out[0].preferred_focal_mechanism().moment_tensor
    assert mt.inversion_type == "zero trace"


def test_fixed_mechanism_and_its_reverse():
    """The fixed mechanism's moment; reversed (rake + 180), it fits only
    with a negative moment at the true depth and shift: no solution, the
    event skipped."""
    from seis.source import double_couple_tensor

    dc = double_couple_tensor(30.0, 60.0, 90.0, 1e15)

    def fixed(rake):
        mechanism = np.array([30.0, 60.0, rake])
        given = dict(mechanism=mechanism, n_samples=None, n_bootstrap=None)
        return dict(mode="fixed", settings=given)

    out = run(catalog(), STATIONS, records(dc), **fixed(90.0))
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), dc, atol=2e-3 * 1e15)
    assert fm.moment_tensor.inversion_type == "double couple"
    assert "Kagan" not in fm.comments[0].text  # (it would be 0)
    with pytest.warns(EventSkippedWarning, match="negative moment"):
        out = isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            records(dc),
            store=dataset().store,
            **quick(
                **fixed(-90.0),
                trial_depths=TRUE_DEPTH,
                time_shift_min=TRUE_SHIFT,
                time_shift_max=TRUE_SHIFT,
            ),
        ).catalog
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
    settings weigh components and set each station's band (``frequency_min``,
    ``frequency_max``; NaN for the function's)."""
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
            "frequency_min": [0.03, np.nan, np.nan, 0.04, np.nan],
            "frequency_max": [np.nan, 0.08, np.nan, 0.09, np.nan],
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
            **quick(),
        ).catalog
    fm = out[0].preferred_focal_mechanism()
    assert fm.moment_tensor.data_used[0].station_count == 3
    assert len(fm.waveform_id) == 8  # B without E
    # B, C and D, in that order, with their own bands where given
    (rec,) = built
    assert rec.stations["station"].tolist() == ["B", "C", "D"]
    np.testing.assert_array_equal(rec.frequency_min, [0.02, 0.02, 0.04])
    np.testing.assert_array_equal(rec.frequency_max, [0.08, 0.1, 0.09])


@pytest.mark.parametrize(
    ("dtype", "missing"),
    [
        ("boolean", pd.NA),
        ("bool[pyarrow]", pd.NA),
        (object, np.nan),
        (object, pd.NA),
        (object, None),
    ],
)
def test_missing_flags_of_station_settings_are_the_default(dtype, missing):
    """A component is used unless its flag says no, whatever the column's type."""
    from seis.source.isola._catalog import check_station_settings

    settings = pd.DataFrame({"network": "XX", "station": ["A", "B", "C"]})
    for name in ("use_z", "use_n", "use_e"):
        settings[name] = pd.Series([False, missing, True], dtype=dtype)
    settings["use_z"] = True
    out = check_station_settings(settings)
    assert out["use_n"].tolist() == out["use_e"].tolist() == [False, True, True]
    assert out["use_n"].dtype == np.dtype(bool)


@pytest.mark.parametrize("flags", [["False", "True"], [0, 1], [1.0, np.nan]])
def test_flags_of_station_settings_are_booleans(flags):
    """(The text "False" kept the component.)"""
    settings = pd.DataFrame({"network": "XX", "station": ["A", "B"], "use_n": flags})
    with pytest.raises(
        ValueError, match=r"settings\.use_n: must be True or False, got"
    ):
        run(station_settings=settings)


def test_missing_numbers_of_the_tables():
    """A missing one of any type is NaN: the band of the function, and no
    weight."""
    from seis.source.isola._catalog import check_station_settings

    one = pd.DataFrame({"network": "XX", "station": ["A", "B"]})
    for column in (pd.array([pd.NA, 0.1], "Float64"), np.array([pd.NA, 0.1], object)):
        out = check_station_settings(one.assign(frequency_min=column))
        np.testing.assert_array_equal(out["frequency_min"], [np.nan, 0.1])
        with pytest.raises(ValueError, match="weights must be finite"):
            check_station_settings(one.assign(weight=column))
    with pytest.raises(ValueError, match=r"station_settings\.weight: must be numbers"):
        check_station_settings(one.assign(weight=pd.to_timedelta(1.0, unit="s")))


def test_skipped_events_and_poor_fits():
    d = dataset()
    cat = catalog(2)
    cat[1].origins[0].depth = None
    with pytest.warns(EventSkippedWarning, match="position"):
        out = isola.moment_tensors(
            cat, STATIONS, None, d.stream, store=d.store, **quick()
        ).catalog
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
            **quick(),
        )
    # trial depths, or the catalog's, not all below the lowest ground
    for shallow, kw, why in [
        (TRUE_DEPTH, {"trial_depths": [6000.0, 0.0]}, r"a trial depth, 0 m, is not"),
        (-10.0, {"trial_depths": None}, r"the catalog's depth, -10 m, is not"),
    ]:
        cat = catalog()
        cat[0].origins[0].depth = shallow
        match = why + r" below the model's top at 0 m: .* datum"
        with pytest.warns(EventSkippedWarning, match=match):
            isola.moment_tensors(
                cat, STATIONS, None, d.stream, store=d.store, **quick(**kw)
            )
    rng = np.random.default_rng(0)
    noisy = obspy.Stream(
        [
            obspy.Trace(data=rng.standard_normal(tr.stats.npts) * 1e-9, header=tr.stats)
            for tr in d.stream
        ]
    )
    out = run(catalog(), STATIONS, noisy)
    mt = out[0].preferred_focal_mechanism().moment_tensor
    assert mt.variance_reduction < 50.0


@pytest.mark.parametrize("top", [-4000.0, 700.0])
def test_the_depths_of_a_model_count_from_its_top(top):
    """Also where two of its layers begin above 0."""
    d = dataset()
    stream = d.stream.select(station="[AB]")
    settings = {"n_bootstrap": 0, "n_samples": 0}
    want, got = (
        isola.moment_tensors(
            catalog(),
            STATIONS.iloc[:2],
            MODEL.replace(depth_min=MODEL.to_frame()["depth_min"] + first),
            stream,
            **quick(trial_depths=[8000.0], settings=settings),
        )
        .catalog[0]
        .focal_mechanisms[0]
        for first in (0.0, top)
    )
    assert got.moment_tensor.tensor == want.moment_tensor.tensor


def test_a_store_without_a_model():
    from seis import synthetic

    d = dataset()
    store = synthetic.Store(list(d.store), engine="test")
    kw = quick(trial_depths=[8000.0])
    want, got = (
        isola.moment_tensors(catalog(), STATIONS, None, d.stream, store=s, **kw)
        .catalog[0]
        .focal_mechanisms[0]
        for s in (d.store, store)
    )
    assert got.moment_tensor.tensor == want.moment_tensor.tensor


def test_trial_grids_and_mapping_streams():
    """A 3 x 3 grid of nodes 1 km apart (between the store's distances)
    finds the epicentre, without a warning; streams by event id."""
    d = dataset()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RiskySettingWarning)
        out = run(
            catalog(),
            STATIONS,
            {"smi:local/isola-test/0": d.stream},
            search_radius=1000.0,
            trial_depths=[TRUE_DEPTH],
            settings=PLAIN,
        )
    centroid = out[0].preferred_focal_mechanism().moment_tensor.derived_origin_id
    o = centroid.get_referred_object()
    assert (o.latitude, o.longitude) == (0.0, 0.0)
    assert "of 9" in out[0].preferred_focal_mechanism().comments[0].text


def test_best_solution_at_an_end_of_the_search():
    """A `SearchEdgeWarning` names each end of the search that the best
    solution is at: the true depth as the shallowest trial depth, the
    true shift as the last one, the epicentre at the edge of the grid. A
    search of one value has no ends, and the true source inside of all of them
    gives no warning."""

    def edges(latitude=0.0, **kw) -> list[str]:
        cat = catalog()
        cat[0].origins[0].latitude = latitude
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = run(cat, STATIONS, dataset().stream, **{"settings": PLAIN} | kw)
        assert len(out[0].focal_mechanisms) == 1
        return [str(w.message) for w in caught if w.category is SearchEdgeWarning]

    (message,) = edges(trial_depths=DEPTHS[2:])
    assert message.endswith("smi:local/isola-test/0 (depth 8000 m)")
    (message,) = edges(time_shift_min=-3.0, time_shift_max=TRUE_SHIFT)
    assert message.endswith("(time shift 1 s)")
    # (the epicentre given 500 m too far south)
    grid = dict(trial_depths=TRUE_DEPTH, search_radius=500.0)
    grid["settings"] = PLAIN | {"horizontal_spacing": 500.0}
    (message,) = edges(latitude=-500.0 / 110574.0, **grid)
    assert message.endswith("(edge of the grid)")
    (message,) = edges(
        trial_depths=DEPTHS[:3], time_shift_min=TRUE_SHIFT, time_shift_max=3.0
    )
    assert message.endswith("(time shift 1 s, depth 8000 m)")
    assert edges() == edges(**grid) == []
    assert (
        edges(
            trial_depths=TRUE_DEPTH,
            time_shift_min=TRUE_SHIFT,
            time_shift_max=TRUE_SHIFT,
        )
        == []
    )
    grid = isola._catalog.trial_sources(
        SimpleNamespace(latitude=60.0, longitude=20.0), [1e3, 2e3], 1e3, 2e3
    )
    edge = grid["edge"].to_numpy().reshape(5, 5, 2)
    assert not edge[1:-1, 1:-1].any() and edge.sum() == 2 * 16


def test_time_shifts_without_a_solution_are_beyond_the_ends():
    """The first and last that have one at the best trial source are the ends,
    and so are those beside a gap: the best time may be in it."""
    points = pd.DataFrame({"depth": [1e3], "edge": [False]})
    shifts = np.arange(-3.0, 4.0)

    def ends(s, solved):
        given = np.isin(np.arange(7), solved)
        return isola.core._search_ends(points, 0, shifts, s, given)

    assert ends(2, range(2, 7)) == ["time shift -1 s"]
    assert ends(3, range(2, 7)) == []
    assert ends(3, [3]) == ends(3, [0, 1, 2, 3, 5, 6]) == ["time shift 0 s"]
    assert isola.core._search_ends(points, 0, shifts[:1], 0, np.array([True])) == []


def test_store_from_the_velocity_model():
    """Without a store one is computed from the model (here for two
    stations and two depths, to keep it quick)."""
    d = dataset()
    out = isola.moment_tensors(
        catalog(),
        STATIONS.iloc[:2],
        MODEL,
        d.stream.select(station="[AB]"),
        **quick(trial_depths=[7000.0, 8000.0], settings=PLAIN),
    ).catalog
    fm = out[0].preferred_focal_mechanism()
    assert fm.moment_tensor.variance_reduction > 95.0
    with pytest.raises(ValueError, match="quarter"):
        isola.moment_tensors(
            catalog(), STATIONS, MODEL, d.stream, **quick(frequency_max=0.9)
        )


def test_store_of_a_trial_grid_from_the_velocity_model(monkeypatch):
    """A 5 x 5 grid of trial sources, 125 source-station distances: the
    store is computed on a grid of distances at most a tenth of the
    shortest S wavelength (less for sources shallower than 8 km) and a
    tenth of the distance from the shallowest source apart, and
    interpolated. The true source is recovered; a store that cannot be
    computed is an error naming the event and its stations, not a
    skipped event."""
    from seis.synthetic import hspec96

    d = dataset()
    kw = quick(
        trial_depths=[TRUE_DEPTH],
        search_radius=3000.0,
        settings=PLAIN | {"horizontal_spacing": 1500.0},
        mode="full",
    )
    hspec = hspec96.core._compute
    asked = []

    def spy(*args, **kwargs):
        asked.append(np.asarray(kwargs["distances"]))
        return hspec(*args, **kwargs)

    monkeypatch.setattr(hspec96.core, "_compute", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = isola.moment_tensors(catalog(), STATIONS, MODEL, d.stream, **kw).catalog
    # 125 source-station distances over 32 km: a grid of 13, 2.9 km
    # apart (a tenth of 2.9 km/s at 0.1 Hz; the source at 8 km)
    (grid,) = asked
    assert len(grid) == 13 and np.diff(grid).max() <= 2900.0 / 0.1 / 10 + 1e-6
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.02, error
    centroid = fm.moment_tensor.derived_origin_id.get_referred_object()
    assert (centroid.latitude, centroid.longitude) == (0.0, 0.0)
    assert "of 25" in fm.comments[0].text


def test_store_of_a_station_near_the_epicentre():
    """A station 3.1 km from the epicentre, nearer than the trial depths:
    noise-free records from exact Green's functions, inverted on a 5 x 5
    x 5 grid with the store computed from the model. Distances spaced by
    an eighth of the wavelength alone gave a tensor 10 % off, 3.3 degrees
    (Kagan) from the truth, at a centroid 1 km too deep; spaced by the
    source's depth too, the truth to within 2 % (measured 0.9 %, 0.2
    degrees)."""
    from seis import synthetic
    from seis.core.geo import gps2dist_azimuth

    near = pd.DataFrame(
        {"network": "XX", "station": ["G"], "latitude": [0.028], "longitude": [0.0]}
    )
    stations = pd.concat([STATIONS, near.assign(elevation=0.0)], ignore_index=True)
    dist = gps2dist_azimuth(0.0, 0.0, stations["latitude"], stations["longitude"])[0]
    assert 3000.0 < dist.min() < 3200.0
    exact = synthetic.hspec96.compute(
        MODEL,
        source_depths=[TRUE_DEPTH],
        distances=np.unique(dist),
        sampling_rate=2.0,
        duration=142.0,
    )
    src = synthetic.source(0.0, 0.0, TRUE_DEPTH, T0 + TRUE_SHIFT, moment_tensor=TRUTH)
    spool = synthetic.seismograms(
        exact, src, stations, quantity="velocity", sampling_rate=2.0, datum=0.0
    )
    stream = spool.to_obspy().trim(T0 - 20, T0 + 200, pad=True, fill_value=0.0)
    kw = quick(
        search_radius=3000.0,
        settings=PLAIN | {"horizontal_spacing": 1500.0},
        mode="full",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RiskySettingWarning)
        out = isola.moment_tensors(catalog(), stations, MODEL, stream, **kw).catalog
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
    """The error names the event, its stations and what to give."""
    from seis.synthetic import hspec96

    def refuse(*args, **kwargs):
        raise ValueError("the request needs about 2e11 wavenumber evaluations")

    stream = dataset().stream  # (made with hspec96)
    monkeypatch.setattr(hspec96.core, "_compute", refuse)
    with pytest.raises(GreensStoreError, match=r"isola-test/0.*XX\.A.*2e11.*store="):
        isola.moment_tensors(catalog(), STATIONS, MODEL, stream, **quick())


@pytest.mark.parametrize(
    "model",
    [MODEL.replace(vs=None), MODEL.to_frame().assign(vs=np.nan)],
    ids=["none", "nan"],
)
def test_model_without_shear_velocities(model):
    """An error that names them, not a skipped event."""
    d = dataset()
    with pytest.raises(ValueError, match="vs"):
        isola.moment_tensors(catalog(), STATIONS, model, d.stream, **quick())


@pytest.mark.parametrize(
    "model",
    [MODEL.to_frame()[:0], MODEL.to_frame().assign(depth_min=[np.nan, 1.0, 2.0])],
)
def test_model_without_layers(model):
    d = dataset()
    with pytest.raises(
        ValueError, match=r"^depth_min.*: must be (at least one|finite)"
    ):
        isola.moment_tensors(catalog(), STATIONS, model, d.stream, **quick())


@slow  # 90 s
def test_tensor_of_stations_at_many_depths():
    """The case of #138: noise-free records of six stations, each from exact
    Green's functions at its own depths, give the tensor to 2 % (measured 1
    %)."""
    import seis
    from seis import synthetic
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
    src = synthetic.source(0.0, 0.0, TRUE_DEPTH, T0, moment_tensor=TRUTH)
    patches = []
    for k in range(n):
        one = stations.iloc[[k]].reset_index(drop=True)
        exact = synthetic.hspec96.compute(
            MODEL,
            source_depths=[TRUE_DEPTH + 100.0 * k],
            receiver_depths=one["depth"],
            distances=dist[[k]],
            sampling_rate=5.0,
            duration=135.0,
            lead=15.0,
        )
        patches += synthetic.seismograms(exact, src, one, quantity="velocity")
    out = isola.moment_tensors(
        catalog(),
        stations,
        MODEL,
        seis.Spool(patches),
        frequency_min=0.02,
        frequency_max=0.1,
        window_length=100.0,
        mode="full",
    ).catalog
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.02, error


def test_a_short_window():
    """The tensor from a window of 30 s and the store that is computed for it
    is within 0.1 %. A source shorter than its band gives no warning: what the
    band lacks is filtered out."""
    import seis
    from seis import synthetic
    from seis.core.geo import gps2dist_azimuth
    from seis.warnings import RiskySettingWarning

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
    src = synthetic.source(0.0, 0.0, TRUE_DEPTH, T0, moment_tensor=TRUTH, **stf)
    exact = synthetic.hspec96.compute(
        MODEL,
        source_depths=[TRUE_DEPTH],
        receiver_depths=[0.0],
        distances=[dist.min() - 1.0, dist.max() + 1.0],
        sampling_rate=5.0,
        duration=65.0,
        lead=15.0,
    )
    patches = synthetic.seismograms(exact, src, stations, quantity="velocity")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RiskySettingWarning)
        out = isola.moment_tensors(
            catalog(),
            stations,
            MODEL,
            seis.Spool(patches),
            trial_depths=[TRUE_DEPTH],
            frequency_min=0.03,
            frequency_max=0.1,
            window_length=30.0,
            settings=PLAIN | dict(source_time_function="triangle", source_duration=1.0),
            mode="full",
        ).catalog
    fm = out[0].preferred_focal_mechanism()
    error = np.linalg.norm(tensor_of(fm) - TRUTH) / np.linalg.norm(TRUTH)
    assert error < 0.001, error


#: The options for which None says nothing.
NOT_NONE = ("mode", "time_shift_min", "time_shift_max", "covariance", "seed")


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(frequency_min=-1.0), "frequency_min"),
        (dict(frequency_min=0.2), "below frequency_max"),
        (dict(settings={"horizontal_spacing": 0.0}), "horizontal_spacing"),
        (
            dict(covariance="noise", settings={"noise_length": -1.0}),
            "noise_length: must be",
        ),
        (dict(settings={"noise_length": 400.0}), "'noise_length' has no effect with c"),
        (dict(search_radius=999.0), "search_radius: smaller than horizontal_spacing"),
        (dict(time_shift_min=-100.0), r"time_shift_max: must be shorter than .*100 s"),
        (dict(time_shift_min=5.0), "time_shift_min: must not be above time_shift_max"),
        (dict(settings={"mechanism": (1.0, 2.0, 3.0)}), "mechanism: has no effect"),
        (dict(mode="fixed"), 'mechanism: mode="fixed" needs this setting'),
        (dict(mode="fixed", settings={"mechanism": (1.0, 2.0)}), "mechanism"),
        (
            dict(
                mode="fixed",
                settings={"mechanism": (1.0, 2.0, 3.0), "n_samples": None},
            ),
            "'n_bootstrap' has no effect with mode='fixed'",
        ),
        *((dict([(k, None)]), f"{k}: must not be None") for k in NOT_NONE),
        (dict(search_radius=-1.0), "search_radius"),
        (dict(trial_depths=[np.nan]), "trial_depths"),
        (dict(trial_depths=np.array([[6e3, 1.0], [7e3, 2.0]])), "trial_depths"),
        (dict(window_length=0.0), "window_length"),
        (dict(settings={"source_time_function": "ramp"}), "source_time_function"),
        (dict(settings={"source_time_function": "triangle"}), "source_duration"),
        (dict(settings={"source_duration": 1.0}), "a step has none"),
        (dict(settings={"source_duration": -1.0}), "source_duration: must"),
        (dict(settings={"receiver_depth": np.inf}), "receiver_depth: must"),
        (dict(settings={"moving_window": 9.0}), "'moving_window' has no effect with c"),
        (
            dict(covariance="noise", settings={"data_variance": 1.0}),
            "'data_variance' has no effect with covariance='noise'",
        ),
        (dict(mode="double_couple"), "'n_samples' has no effect with mode='double"),
        (
            dict(station_settings=pd.DataFrame({"network": ["XX"]})),
            "station_settings: there is no column station",
        ),
        (
            dict(
                station_settings=pd.DataFrame(
                    {"network": ["X"], "station": "A", "x": 1}
                )
            ),
            "station_settings: takes no column x, only network, ",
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
        (dict(mode="best"), "mode"),
        (dict(store=None), "either a velocity_model or a store"),
        (dict(settings={"datum": -100.0}), "above the model's top"),
        (
            dict(covariance="noise", settings={"noise_length": 0.2}),
            "2 or more samples, got 0.2 s, 0 at",
        ),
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
    noise = {"noise_length": 110.0, "n_bootstrap": 0}
    out = run(catalog(), STATIONS, noisy, covariance="noise", settings=noise)
    fm = out[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), TRUTH, atol=0.02 * np.linalg.norm(TRUTH))
    # four times the window, if not given
    with pytest.warns(MissingWaveformWarning) as said:
        isola.moment_tensors(
            catalog(),
            STATIONS,
            None,
            noisy,
            store=d.store,
            **quick(covariance="noise"),
        )
    (message,) = (str(w.message) for w in said if w.category is MissingWaveformWarning)
    assert message.startswith("5 station(s) without 400 s of records before the event")
    assert "a shorter noise_length in settings" in message
    a = run(settings=PLAIN | {"receiver_depth": 0.0})
    b = run(settings=PLAIN)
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
        run(
            catalog(),
            stations,
            dataset().stream,
            settings=PLAIN,
        )


def test_stations_without_an_elevation_are_at_sea_level(result):
    """One warning counts them for all events."""
    stations = channel_table(STATIONS)
    stations["elevation"] = stations["elevation"].mask(stations["station"] == "B")
    d = dataset()
    with pytest.warns(AdjustedWarning, match=r"^1 station.*: XX\.B$") as w:
        out = isola.moment_tensors(
            catalog(), stations, None, d.stream, store=d.store, **quick(mode="full")
        ).catalog
    assert [r.category for r in w].count(AdjustedWarning) == 1
    fm, want = (x[0].preferred_focal_mechanism() for x in (out, result))
    np.testing.assert_array_equal(tensor_of(fm), tensor_of(want))


def test_records_need_one_rate_and_aligned_components():
    """Components of several rates are an error, and a station whose components
    differ in start is left out."""
    d = dataset()
    a = d.stream.select(station="A")
    other = d.stream.select(station="[BCDE]")
    slow = obspy.Stream([restated(a[0], sampling_rate=1.0), *a[1:]])
    late = obspy.Stream([restated(a[0], starttime=a[0].stats.starttime + 0.3), *a[1:]])
    with pytest.raises(ValueError, match="sampling rates of 1 and 2 Hz"):
        run(catalog(), STATIONS, slow + other)
    with pytest.warns(MissingWaveformWarning, match="XX.A"):
        out = isola.moment_tensors(
            catalog(), STATIONS, None, late + other, store=d.store, **quick()
        ).catalog
    mt = out[0].preferred_focal_mechanism().moment_tensor
    assert mt.data_used[0].station_count == 4


def test_catalog_helpers():
    """The default depths are the origin's and 1 to 5 km above and
    below."""
    from seis.source.isola import _catalog as C

    origin = SimpleNamespace(latitude=0.0, longitude=0.0, depth=8000.0)
    points = C.trial_sources(origin, 8000.0 + C.DEPTH_OFFSETS, 1000.0, 0.0)
    np.testing.assert_array_equal(points["depth"], 8000.0 + 1000.0 * np.arange(-5, 6))


#: The origin of `catalog()` for `_catalog.records()`.
ORIGIN = SimpleNamespace(
    event_id="x", time=pd.Timestamp(T0.ns), latitude=0.0, longitude=0.0
)


def _records(traces, inventory, missing, noise_length=None):
    """`_catalog.records()` of station A's ``traces`` with the receivers of
    ``inventory``, those not used for whatever reason in ``missing``."""
    from seis.core.stations import StationLookup
    from seis.source.isola import _catalog as C

    reasons: dict[str, list[str]] = {}
    rec = C.records(
        ORIGIN,
        lanes(traces),
        StationLookup(inventory),
        None,
        window_length=100.0,
        frequency_min=0.02,
        frequency_max=0.1,
        datum=0.0,
        receiver_depth=None,
        missing_waveforms=reasons,
        missing_stations=missing,
        no_elevation=[],
        noise_length=noise_length,
    )
    missing.extend(name for names in reasons.values() for name in names)
    return rec


def test_noise_records():
    """``noise_length`` of noise before the window, aligned; stations without
    it are left out."""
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

    def noise(histories, noise_length):
        """The stations used, the length of their noise and those left out, of
        stations A and B whose Z N E traces start ``histories`` s before T0,
        checked sample by sample."""
        traces = [
            ramp(station, c, before, 1000.0 * k + 100.0 * j)
            for k, (station, starts) in enumerate(zip("AB", histories, strict=True))
            for j, (c, before) in enumerate(zip("ZNE", starts, strict=True))
        ]
        lacking: list[str] = []
        rec = _records(traces, STATIONS.iloc[:2], lacking, noise_length)
        if rec is None:
            return None, 0, lacking
        # every station's window starts at T0, sample 0 of the ramps
        used = "".join(rec.stations["station"])
        k = np.array(["AB".index(x) for x in used])
        offsets = (1000.0 * k)[:, None] + (100.0 * np.arange(3))[None, :]
        np.testing.assert_array_equal(
            rec.data, offsets[..., None] + np.arange(window)[None, None, :]
        )
        m = rec.noise.shape[-1]
        np.testing.assert_array_equal(
            rec.noise, offsets[..., None] + np.arange(-m, 0)[None, None, :]
        )
        return used, m, lacking

    histories = [(400.0, 300.0, 350.0), (200.0, 130.0, 900.0)]
    assert noise(histories, 130.0) == ("AB", 260, [])
    assert noise(histories, 131.0) == ("A", 262, ["XX.B (x)"])
    assert noise(histories, 600.0) == (None, 0, ["XX.A (x)", "XX.B (x)"])
    with pytest.raises(
        ValueError, match=r"2 or more samples, got 0\.2 s, 0 at 2\.0 Hz"
    ):
        noise(histories, 0.2)
    assert noise(histories, 1.0) == ("AB", 2, [])


def test_records_take_traces_at_one_position():
    """A station whose components are at different positions is an error."""
    from seis.warnings import AdjustedWarning

    a = dataset().stream.select(station="A")
    z, n, e = (a.select(component=c)[0] for c in "ZNE")
    inventory = STATIONS.iloc[:1]
    missing: list[str] = []
    # the station's only rows, of other locations, at two positions: the first
    here = inventory.assign(location="00", channel="HHZ")
    there = here.assign(location="10", latitude=inventory["latitude"] + 0.1)
    with pytest.warns(AdjustedWarning):
        rec = _records([z, n, e], pd.concat([here, there]), missing)
    assert rec is not None and not missing
    assert rec.stations["latitude"].tolist() == inventory["latitude"].tolist()
    # each component's channel found, the east one 0.1 degrees away
    rows = pd.concat([inventory] * 3).assign(
        location=z.stats.location, channel=[tr.stats.channel for tr in (z, n, e)]
    )
    rows["latitude"] = rows["latitude"].to_numpy() + np.array([0.0, 0.0, 0.1])
    with pytest.raises(ValueError, match=r"at one place, not those of XX\.A \(x\)"):
        _records([z, n, e], rows, missing)
    rows["latitude"] = inventory["latitude"].iloc[0]
    assert _records([z, n, e], rows, missing) is not None
    assert not missing
    # no position at all
    nowhere = rows.assign(latitude=np.nan)
    assert _records([z, n, e], nowhere, missing) is None
    assert missing == ["XX.A (x)"]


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
        out = run(cat, STATIONS, records, mode="deviatoric", settings={"n_samples": 0})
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
        out = isola.moment_tensors(
            cat,
            STATIONS,
            None,
            given,
            store=dataset().store,
            **quick(mode="deviatoric", settings={"n_samples": 0}),
        ).catalog
    said = [str(w.message) for w in caught if w.category is MissingWaveformWarning]
    (message,) = (m for m in said if "LOG" in m)
    assert message.count(".A..LOG") == 1
    want = run(
        catalog(), STATIONS, stream, mode="deviatoric", settings={"n_samples": 0}
    )[0]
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
    # (of the motion that a patch states, and of codes that name one channel)
    assert rec.motion == "velocity"
    for units, motion in (("m/s", "velocity"), ("m", "displacement")):
        stated = patch.update_attrs(data_units=units)
        assert _records(stated, STATIONS.iloc[:1], missing).motion == motion
    for units in ("m/s^2", "counts"):
        with pytest.raises(ValueError, match="must all be velocity or all displacem"):
            stated = patch.update_attrs(data_units=units)
            _records(stated, STATIONS.iloc[:1], missing)
    vertical, others = (patch.select(channel=c) for c in ("HHZ", "HH[NE]"))
    mixed = [vertical.update_attrs(data_units="m"), others]
    with pytest.raises(ValueError, match="must all be velocity or all displacement"):
        _records(mixed, STATIONS.iloc[:1], missing)
    labels["channel"] = ("channel", ["HHE", "HHZ", "HHZ"])
    twice = seis.Patch(patch.data, labels, ("channel", "time"))
    north = patch.select(channel="HHN")
    with pytest.raises(ValueError, match=r"codes XX\.A\.\.HHZ"):
        _records([twice, north], STATIONS.iloc[:1], missing)


def test_gaps_and_the_first_instrument():
    """A gap (masked samples) ends a record: one in the window leaves the
    station out, one before it does not; of two instruments, the first by its
    code."""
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
    codes = ["HHZ", "HHN", "HHE", "BH1", "BHZ", "BHN", "BHE"]
    two = [restated(z, channel=code) for code in codes]
    assert [c for *_, c in _records(two, inventory, []).channels] == codes[4:]


def test_displacement_gives_the_tensor_of_velocity(result):
    """What the records state decides, not an option."""
    d = dataset()
    spool = seis.spool(d.stream)
    moved = seis.Spool([patch.integrate("time") for patch in spool])
    moved = seis.Spool([patch.update_attrs(data_units="m") for patch in moved])
    fm = run(catalog(), STATIONS, moved)[0].preferred_focal_mechanism()
    np.testing.assert_allclose(tensor_of(fm), TRUTH, atol=0.02 * np.linalg.norm(TRUTH))


def test_the_function_with_isolas_errors(result):
    """The same source, and errors of ISOLA's norm: those over the root of the
    sample interval."""
    d = dataset()
    kw = quick(store=d.store, mode="full", settings=NOISE)
    out = isola.legacy.moment_tensors(catalog(), STATIONS, None, d.stream, **kw).catalog
    old, new = (x[0].preferred_focal_mechanism() for x in (out, result))
    np.testing.assert_allclose(tensor_of(old), tensor_of(new), rtol=1e-3)
    old, new = (x.moment_tensor.tensor.m_rr_errors.uncertainty for x in (old, new))
    assert old / new == pytest.approx(np.sqrt(RATE), rel=0.2)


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
            STATIONS.iloc[:1].assign(location=code, channel=f"XX{c}", depth=depth)
            for code, depth in (("00", 0.0), ("10", 200.0))
            for c in "ZNE"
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
