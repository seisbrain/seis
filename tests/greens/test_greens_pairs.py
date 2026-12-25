"""`synthetic.compute_for_pairs()`: the seismograms on the grid it chooses
against those at the exact distances and depths, and what it asks hspec96
for."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from greens_helpers import stations
from scipy.signal import butter, sosfilt
from shared import slow

from seis import synthetic
from seis.exceptions import GreensStoreError
from seis.synthetic import hspec96
from seis.synthetic._synth import basis_arrays

#: A three-layer crust over a half-space, with density and Q.
MODEL = pd.DataFrame(
    {
        "depth": [0.0, 3000.0, 25000.0],
        "vp": [5000.0, 6200.0, 7800.0],
        "vs": [2900.0, 3600.0, 4400.0],
        "density": [2500.0, 2800.0, 3300.0],
        "qp": [300.0, 600.0, 1000.0],
        "qs": [150.0, 300.0, 500.0],
    }
)

MOMENT = synthetic.MOMENT_COMPONENTS


def seismograms(store, distance, source_depth, receiver_depth, frequency_max, rate):
    """The displacement of the six moment-tensor elements at each pair,
    band-passed to two octaves below ``frequency_max``."""
    distance = np.atleast_1d(distance)
    n = len(distance)
    out = basis_arrays(
        store,
        source_depth=np.broadcast_to(source_depth, n),
        receiver_depth=np.broadcast_to(receiver_depth, n),
        distance=distance,
        azimuth=np.full(n, 30.0),
        elements=["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"],
        sampling_rate=rate,
        start=np.zeros(n),
        npts=int(70 * rate),
    )
    band = butter(
        4, [frequency_max / 4, frequency_max], "bandpass", fs=rate, output="sos"
    )
    return sosfilt(band, out["data"]).reshape(n, -1)


def misfit(a, b) -> np.ndarray:
    """The relative L2 difference of each pair's seismograms."""
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


@pytest.mark.parametrize(
    ("depth", "frequency_max", "far_error"),
    [(15e3, 0.08, 0.01), (6e3, 0.08, 0.018), (2.5e3, 0.08, 0.026), (4e3, 0.3, 0.01)],
)
def test_interpolated_distances(depth, frequency_max, far_error):
    """Midway between the distances of the store, the seismograms are as
    near to those at exact distances as the docstring says: 1 % out to two
    source depths, a few percent beyond at low frequencies."""
    distances = np.linspace(1e3, 60e3, 700)
    rate = 2.0 if frequency_max < 0.1 else 3.0
    store = synthetic.compute_for_pairs(
        MODEL,
        distances=distances,
        source_depths=depth,
        frequency_max=frequency_max,
        sampling_rate=rate,
        duration=60.0,
        components=MOMENT,
    )
    nodes = store[0].get_array("distance")
    assert len(nodes) < 130
    middle = ((nodes[1:] + nodes[:-1]) / 2)[::2]
    exact = hspec96.compute(
        MODEL,
        distances=middle,
        source_depths=[depth],
        sampling_rate=rate,
        duration=60.0,
        components=MOMENT,
    )
    error = misfit(
        *(
            seismograms(s, middle, depth, 0.0, frequency_max, rate)
            for s in (store, exact)
        )
    )
    near = middle < 2 * depth
    assert error[near].max() < 0.01 and error[~near].max() < far_error


def test_sources_and_stations_at_depth():
    """Sources on both sides of an interface and buried stations, all at
    depths of their own: the seismograms are as near to those of each pair
    computed by itself as with exact depths (measured 1.3 %; 2.1 % over more
    pairs, of which the distances alone give as much)."""
    rng = np.random.default_rng(0)
    distances = rng.uniform(15e3, 40e3, (12, 12))
    sources = np.sort(rng.uniform(2500.0, 4000.0, 12))[:, None]
    receivers = rng.uniform(0.0, 300.0, 12)
    frequency_max, rate = 0.08, 2.0
    kw = dict(sampling_rate=rate, duration=60.0, components=MOMENT)
    store = synthetic.compute_for_pairs(
        MODEL,
        distances=distances,
        source_depths=sources,
        receiver_depths=receivers,
        frequency_max=frequency_max,
        **kw,
    )
    n_sources, n_receivers = store[0].shape[:2]
    assert n_sources < 8 and n_receivers < 5
    assert sources[0, 0] < 3000.0 < sources[-1, 0]
    for i in range(0, 12, 3):
        d, z, r = distances[i, i], sources[i, 0], receivers[i]
        exact = hspec96.compute(
            MODEL, distances=[d], source_depths=[z], receiver_depths=[r], **kw
        )
        a, b = (seismograms(s, d, z, r, frequency_max, rate) for s in (store, exact))
        assert misfit(a, b)[0] < 0.026


def test_the_seismograms_are_good_to_the_frequency_asked_for():
    """`seismograms()` neither warns of the grid, though its traces go on to
    four times the frequency, nor of a source shorter than its period."""
    distances = np.linspace(30e3, 50e3, 40)
    store = synthetic.compute_for_pairs(
        MODEL,
        distances=distances,
        source_depths=9e3,
        frequency_max=0.1,
        sampling_rate=2.0,
        duration=30.0,
        components=MOMENT,
    )
    assert len(store[0].get_array("distance")) < 10
    at = stations(np.zeros(40), np.linspace(0.3, 0.44, 40))
    step = synthetic.source(0.0, 0.0, 9e3, 0.0, moment_tensor=[1e15, -1e15, 0, 0, 0, 0])
    long = step.replace(source_time_function="triangle", duration=20.0)
    short = long.replace(duration=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for source in (step, long, short):
            synthetic.seismograms(store, source, at)


def test_single_pair():
    """One pair, given as numbers: the store hspec96 computes for it, to the
    bit, with every component and the receiver on the surface."""
    kw = dict(sampling_rate=4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store = synthetic.compute_for_pairs(
            MODEL,
            distances=12e3,
            source_depths=8e3,
            frequency_max=0.5,
            duration=20.0,
            **kw,
        )
    kw |= dict(distances=[12e3], source_depths=[8e3], duration=20.0)
    exact = hspec96.compute(MODEL, **kw)
    np.testing.assert_array_equal(store[0].data, exact[0].data)
    assert store[0].shape[:4] == (1, 1, 1, 15)
    # what it is good to, not the 1 Hz of its traces
    assert store.index["frequency_max"].tolist() == [0.5]


@pytest.fixture
def hspec(monkeypatch):
    """Requests to hspec96, in place of computing them: ``refuse`` of them are
    refused, the others give the store ``"store"``."""

    class Hspec:
        refuse = 0
        asked: list[dict]

        def compute(self, legacy, model, **kwargs):
            assert not legacy and kwargs["good_to"] == 0.1
            self.asked.append(kwargs)
            if len(self.asked) <= self.refuse:
                raise ValueError("the request needs 8e9 evaluations: lower alp")
            return "store"

        def __call__(self, refuse=0, **pairs) -> list[dict]:
            self.asked, self.refuse = [], refuse
            kw = dict(frequency_max=0.1, sampling_rate=2.0, duration=100.0) | pairs
            assert synthetic.compute_for_pairs(MODEL, **kw) == "store"
            return self.asked

    fake = Hspec()
    monkeypatch.setattr(hspec96.core, "_compute", fake.compute)
    return fake


def test_grid_of_distances(hspec):
    """Far, the wavelength sets the spacing (finer for a source at 3 km than
    at 9 km, and at 1 km no finer than a third); near, the distance to the
    source; the distances themselves where they are fewer."""
    dist = np.linspace(500.0, 60e3, 500)
    wave = 2900.0 / 0.1 / 10
    for depth, scale in [(3000.0, 3 / 8), (1000.0, 1 / 3), (9000.0, 1.0)]:
        (kw,) = hspec(distances=dist, source_depths=depth)
        got = kw["distances"]
        step = np.minimum(wave * scale, 0.1 * np.hypot(got[:-1], depth))
        assert len(got) < len(dist) and np.all(np.diff(got) <= step + 1e-6)
        assert np.isclose(np.diff(got)[-2], wave * scale)
        assert got[0] == dist[0] and got[-1] == dist[-1]
    (kw,) = hspec(distances=dist, source_depths=1000.0)
    assert np.diff(kw["distances"])[0] < 200.0
    # a receiver at a source's depth: no larger steps than the distance's,
    # and no step at all from 0
    close = np.array([1.0, 1.5, 2.0])
    for few, depth in [
        (dist[[0, 250, 499]], 3000.0),
        (dist[:2], 3000.0),
        (dist[:1], 3000.0),
        (close, 0.0),
        (np.r_[0.0, close], 0.0),
    ]:
        (kw,) = hspec(distances=few, source_depths=depth)
        np.testing.assert_array_equal(kw["distances"], few)


def test_grid_of_depths(hspec):
    """Depths 1/24 of the layer's S wavelength apart at most, from the top to
    just above the bottom of each layer; near a receiver a tenth of the
    distance to it; the depths themselves where they are fewer. Those of
    receivers need no second depth at an interface."""

    def sources(depths, distance=50e3):
        return hspec(distances=distance, source_depths=depths)[0]["source_depths"]

    depths = np.linspace(1000.0, 12000.0, 500)
    got = sources(depths)
    assert (got[0], got[-1]) == (1000.0, 12000.0) and len(got) < 20
    assert {3000.0 - 1e-3, 3000.0} <= set(got)
    above, below = got[got < 3000.0], got[got >= 3000.0]
    assert np.diff(above).max() <= 2900.0 / 0.1 / 24 + 1e-6
    assert 2900.0 / 0.1 / 24 < np.diff(below).max() <= 3600.0 / 0.1 / 24 + 1e-6
    near = sources(depths, 100.0)
    assert np.isclose(near[1] - near[0], 0.1 * np.hypot(100.0, 1000.0))
    # the deepest at an interface: the source just above it stays in its layer
    ending = np.r_[np.linspace(2500.0, 2999.0, 9), 3000.0]
    np.testing.assert_allclose(sources(ending, 20e3), [2500.0, 2999.999, 3000.0])
    for few in (depths[:2], depths[[0, 200, 499]]):
        np.testing.assert_array_equal(sources(few), few)
    (kw,) = hspec(distances=50e3, source_depths=20e3, receiver_depths=depths)
    got = kw["receiver_depths"]
    assert len(got) < 20 and 3000.0 in got and 3000.0 - 1e-3 not in got


def test_the_band(hspec):
    """Four times ``frequency_max``, more where the first arrival comes soon
    after the origin time, at most a quarter of the sampling rate; and the
    traces go on for the duration after the first arrival."""
    trial = np.arange(3000.0, 13001.0, 1000.0)[:, None]
    pairs = dict(source_depths=trial, sampling_rate=5.0)
    slant = np.hypot(20e3, 3000.0)
    for nearest, band in ((60e3, 0.4), (20e3, 2.0 * 7800.0 / slant), (5e3, 1.25)):
        (kw,) = hspec(distances=np.linspace(nearest, 90e3, 60), **pairs)
        assert kw["frequency_max"] == pytest.approx(band)
        assert kw["duration"] == 100.0
        assert kw["lead"] == 4.0 / 0.4  # of the usual band, whatever the pairs
    (kw,) = hspec(distances=0.0, source_depths=0.0)
    assert kw["frequency_max"] == 0.5


def test_stores_of_other_depths_join():
    """The band differs, as one source is near the station, and the lead doesn't."""
    kw = dict(distances=[2000.0], frequency_max=0.1, sampling_rate=2.0, duration=10.0)
    parts = [
        synthetic.compute_for_pairs(MODEL, source_depths=z, components=["ZDD"], **kw)
        for z in (2000.0, 40e3)
    ]
    assert len(set(synthetic.concat(parts).index["lead"])) == 1


def test_what_hspec96_refuses(hspec):
    """It is asked once, and its reason is in the error."""
    match = r"3 distances, 1 source and 1 receiver depths to 0.4 Hz: .* 8e9 eval"
    with pytest.raises(GreensStoreError, match=match):
        hspec(1, distances=[60e3, 70e3, 80e3], source_depths=3000.0)
    assert len(hspec.asked) == 1


@slow  # half a minute
def test_regional_store_at_1_hz():
    """20 stations 10 to 300 km away, a 5 x 5 grid at 2 km, 11 depths
    from 4 km, 0.1 Hz, records at 1 Hz and 300 s."""
    rng = np.random.default_rng(0)
    r = np.linspace(10e3, 300e3, 20)
    angle = rng.uniform(0, 2 * np.pi, 20)
    x, y = np.meshgrid(np.arange(-2, 3) * 2000.0, np.arange(-2, 3) * 2000.0)
    dist = np.hypot(
        (r * np.cos(angle))[None, :] - x.ravel()[:, None],
        (r * np.sin(angle))[None, :] - y.ravel()[:, None],
    )
    store = synthetic.compute_for_pairs(
        MODEL,
        distances=dist[:, None, :],
        source_depths=np.arange(4000.0, 14001.0, 1000.0)[:, None],
        frequency_max=0.1,
        sampling_rate=1.0,
        duration=300.0,
        components=MOMENT,
    )
    (block,) = store
    got = block.get_array("distance")
    assert len(got) < dist.size and np.diff(got).max() <= 2900.0 / 0.1 / 20 + 1e-6
    assert store.index["distance_max"].max() >= dist.max()


def test_water_on_top():
    """hspec96 has no fluid layers: an error that says so, before it is asked."""
    water = pd.DataFrame(
        {"depth": [-2000.0], "vp": 1500.0, "vs": 0.0, "density": 1030.0}
    )
    model = pd.concat([water.assign(qp=np.inf, qs=np.inf), MODEL], ignore_index=True)
    with pytest.raises(ValueError, match="no fluid layers") as e:
        synthetic.compute_for_pairs(
            model,
            distances=20e3,
            source_depths=8e3,
            frequency_max=0.1,
            sampling_rate=2.0,
            duration=60.0,
        )
    assert not isinstance(e.value, GreensStoreError)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(frequency_max=0.6), "a quarter of the sampling rate"),
        (dict(frequency_max=0.0), "frequency_max"),
        (dict(sampling_rate=np.nan), "sampling_rate"),
        (dict(duration=-1.0), "duration"),
        (dict(distances=[]), "distances"),
        (dict(distances=[1e3, np.nan]), "distances"),
        (dict(source_depths=-10.0), "source_depths"),
        (dict(receiver_depths=[np.inf]), "receiver_depths"),
        (dict(distances=[1e3, 2e3], source_depths=[1e3, 2e3, 3e3]), "broadcast"),
    ],
)
def test_bad_values(kw, match):
    good = dict(distances=20e3, source_depths=8e3, frequency_max=0.1)
    with pytest.raises(ValueError, match=match):
        synthetic.compute_for_pairs(
            MODEL, **(good | dict(sampling_rate=2.0, duration=60.0) | kw)
        )


@pytest.mark.parametrize("model", [MODEL[:0], MODEL.assign(depth=[-np.inf, 1.0, 2.0])])
def test_a_model_without_layers(model):
    with pytest.raises(ValueError, match="must have layers, each with a finite top"):
        synthetic.compute_for_pairs(
            model,
            distances=20e3,
            source_depths=8e3,
            frequency_max=0.1,
            sampling_rate=2.0,
            duration=60.0,
        )
