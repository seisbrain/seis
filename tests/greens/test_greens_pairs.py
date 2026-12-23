"""`greens.compute_for_pairs()`: the seismograms on the grid it chooses
against those at the exact distances and depths, and what it asks hspec96
for."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfilt
from shared import slow

from seis import greens
from seis.exceptions import GreensStoreError
from seis.greens import hspec96
from seis.warnings import CoarseStoreWarning

#: A three-layer crust over a half-space, with density and Q.
MODEL = pd.DataFrame(
    {
        "top": [0.0, 3000.0, 25000.0],
        "vp": [5000.0, 6200.0, 7800.0],
        "vs": [2900.0, 3600.0, 4400.0],
        "density": [2500.0, 2800.0, 3300.0],
        "qp": [300.0, 600.0, 1000.0],
        "qs": [150.0, 300.0, 500.0],
    }
)

MOMENT = greens.MOMENT_COMPONENTS


def seismograms(store, distance, source_depth, receiver_depth, freqmax, rate):
    """The displacement of the six moment-tensor elements at each pair,
    band-passed to two octaves below ``freqmax``."""
    distance = np.atleast_1d(distance)
    n = len(distance)
    with warnings.catch_warnings():
        # (it warns of what the band-pass takes away)
        warnings.simplefilter("ignore", CoarseStoreWarning)
        out = greens.basis_seismograms_arrays(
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
    band = butter(4, [freqmax / 4, freqmax], "bandpass", fs=rate, output="sos")
    return sosfilt(band, out["data"]).reshape(n, -1)


def misfit(a, b) -> np.ndarray:
    """The relative L2 difference of each pair's seismograms."""
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


@pytest.mark.parametrize(
    ("depth", "freqmax", "far_error"),
    # measured 0.7, 1.6, 3.1 and 0.4 % (up to 3.7 % with other windows)
    [(15e3, 0.08, 0.011), (6e3, 0.08, 0.026), (2.5e3, 0.08, 0.037), (4e3, 0.3, 0.01)],
)
def test_interpolated_distances(depth, freqmax, far_error):
    """Midway between the distances of the store, the seismograms are as
    near to those at exact distances as the docstring says: 1 % out to two
    source depths, a few percent beyond at low frequencies."""
    distances = np.linspace(1e3, 60e3, 700)
    rate = 2.0 if freqmax < 0.1 else 3.0
    store = greens.compute_for_pairs(
        MODEL,
        distances=distances,
        source_depths=depth,
        max_frequency=freqmax,
        sampling_rate=rate,
        duration=60.0,
        components=MOMENT,
    )
    nodes = store[0].get_array("distance")
    assert len(nodes) < 110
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
        *(seismograms(s, middle, depth, 0.0, freqmax, rate) for s in (store, exact))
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
    freqmax, rate = 0.08, 2.0
    kw = dict(sampling_rate=rate, duration=60.0, components=MOMENT)
    store = greens.compute_for_pairs(
        MODEL,
        distances=distances,
        source_depths=sources,
        receiver_depths=receivers,
        max_frequency=freqmax,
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
        a, b = (seismograms(s, d, z, r, freqmax, rate) for s in (store, exact))
        assert misfit(a, b)[0] < 0.026


def test_warning_of_frequencies_above_the_highest():
    """`seismograms()` warns of a source that needs frequencies above the
    ``max_frequency`` of a grid, and of none as long as the docstring says."""
    distances = np.linspace(30e3, 50e3, 40)
    store = greens.compute_for_pairs(
        MODEL,
        distances=distances,
        source_depths=9e3,
        max_frequency=0.1,
        sampling_rate=2.0,
        duration=30.0,
        components=MOMENT,
    )
    assert len(store[0].get_array("distance")) < 10
    pairs = dict(source_depth=9e3, receiver_depth=0.0, distance=distances)
    tensor = [1e15, -1e15, 0.0, 0.0, 0.0, 0.0]
    kw = pairs | dict(azimuth=30.0, moment_tensor=tensor)
    with pytest.warns(CoarseStoreWarning):
        greens.seismograms_arrays(store, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        triangle = dict(source_time_function="triangle", duration=20.0)
        greens.seismograms_arrays(store, **kw, **triangle)


def test_single_pair():
    """One pair, given as numbers: the store hspec96 computes for it, to the
    bit, with every component and the receiver on the surface."""
    kw = dict(sampling_rate=4.0, duration=20.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store = greens.compute_for_pairs(
            MODEL, distances=12e3, source_depths=8e3, max_frequency=0.5, **kw
        )
    exact = hspec96.compute(MODEL, distances=[12e3], source_depths=[8e3], **kw)
    np.testing.assert_array_equal(store[0].data, exact[0].data)
    assert store[0].shape[:4] == (1, 1, 1, 15)
    assert store.index["max_frequency"].tolist() == [1.0]


@pytest.fixture
def hspec(monkeypatch):
    """Requests to hspec96, in place of computing them: ``refuse`` of them are
    refused, the others give the store ``"store"``."""

    class Hspec:
        refuse = 0
        asked: list[dict]

        def compute(self, model, **kwargs):
            self.asked.append(kwargs)
            if len(self.asked) <= self.refuse:
                raise ValueError("the request needs 8e9 evaluations: lower alp")
            return "store"

        def __call__(self, refuse=0, **pairs) -> list[dict]:
            self.asked, self.refuse = [], refuse
            kw = dict(max_frequency=0.1, sampling_rate=2.0, duration=100.0) | pairs
            assert greens.compute_for_pairs(MODEL, **kw) == "store"
            return self.asked

    fake = Hspec()
    monkeypatch.setattr(hspec96, "compute", fake.compute)
    return fake


def test_grid_of_distances(hspec):
    """Far, the wavelength sets the spacing (finer for a source at 3 km than
    at 9 km, and at 1 km no finer than a third); near, the distance to the
    source; the distances themselves where they are fewer."""
    dist = np.linspace(500.0, 60e3, 500)
    wave = 2900.0 / 0.1 / 8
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


def test_what_hspec96_refuses(hspec):
    """The finer distances for a shallow source are given up first, with a
    warning; then the band, down to four times ``max_frequency``, or more
    where the first arrival comes soon after the origin time."""
    dist = np.linspace(60e3, 90e3, 60)
    trial = np.arange(3000.0, 13001.0, 1000.0)[:, None]
    pairs = dict(
        source_depths=trial + 17.0 * np.arange(60),
        receiver_depths=np.resize([0.0, 1.0, 28.0], 60),
        sampling_rate=5.0,
    )
    with pytest.warns(CoarseStoreWarning, match="shallower than 8 km"):
        fine, wide = hspec(1, distances=dist, **pairs)
    assert np.isclose(np.diff(wide["distances"])[0], 2900.0 / 0.1 / 8)
    assert len(wide["distances"]) < len(fine["distances"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        *_, narrow = hspec(2, distances=dist, **pairs)
    np.testing.assert_array_equal(narrow["distances"], fine["distances"])
    assert (fine["max_frequency"], fine["lead"]) == (1.25, None)
    assert (narrow["max_frequency"], narrow["lead"]) == (0.4, 5.0)
    slant = np.hypot(20e3, 3000.0)
    for nearest, bands in (
        (60e3, {1.25, 0.4}),
        (20e3, {1.25, 2.0 * 7800.0 / slant}),
        (5e3, {1.25}),
    ):
        with pytest.raises(GreensStoreError) as e:
            hspec(9, distances=np.linspace(nearest, 90e3, 60), **pairs)
        assert {kw["max_frequency"] for kw in hspec.asked} == bands
        assert max(len(kw["source_depths"]) for kw in hspec.asked) < 20
        assert len(hspec.asked[0]["receiver_depths"]) == 2
        # each refusal, without hspec96's advice on its own parameters
        message = str(e.value)
        assert message.count("8e9 evaluations") == len(hspec.asked) == 2 * len(bands)
        assert "alp" not in message and "2 receiver depths" in message


@slow  # half a minute; test_what_hspec96_refuses fakes the refusal
def test_regional_store_at_1_hz(monkeypatch):
    """20 stations 10 to 300 km away, a 5 x 5 grid at 2 km, 11 depths
    from 4 km, 0.1 Hz, records at 1 Hz and 300 s: the store hspec96
    refuses on the finer spacing (173 distances) is computed on 96, an
    eighth of the wavelength (3625 m) apart at most."""
    compute, asked = hspec96.compute, []

    def spy(*args, **kwargs):
        asked.append(np.asarray(kwargs["distances"]))
        return compute(*args, **kwargs)

    monkeypatch.setattr(hspec96, "compute", spy)
    rng = np.random.default_rng(0)
    r = np.linspace(10e3, 300e3, 20)
    angle = rng.uniform(0, 2 * np.pi, 20)
    x, y = np.meshgrid(np.arange(-2, 3) * 2000.0, np.arange(-2, 3) * 2000.0)
    dist = np.hypot(
        (r * np.cos(angle))[None, :] - x.ravel()[:, None],
        (r * np.sin(angle))[None, :] - y.ravel()[:, None],
    )
    with pytest.warns(CoarseStoreWarning):
        store = greens.compute_for_pairs(
            MODEL,
            distances=dist[:, None, :],
            source_depths=np.arange(4000.0, 14001.0, 1000.0)[:, None],
            max_frequency=0.1,
            sampling_rate=1.0,
            duration=300.0,
            components=MOMENT,
        )
    fine, wide = asked
    assert (len(fine), len(wide)) == (173, 96)
    assert (wide[0], wide[-1]) == (dist.min(), dist.max())
    assert np.diff(wide).max() <= 2900.0 / 0.1 / 8 + 1e-6
    assert store.index["distance_max"].max() >= dist.max()


def test_water_on_top():
    """hspec96 has no fluid layers: an error that says so, before it is asked."""
    water = pd.DataFrame({"top": [-2000.0], "vp": 1500.0, "vs": 0.0, "density": 1030.0})
    model = pd.concat([water.assign(qp=np.inf, qs=np.inf), MODEL], ignore_index=True)
    with pytest.raises(ValueError, match="no fluid layers") as e:
        greens.compute_for_pairs(
            model,
            distances=20e3,
            source_depths=8e3,
            max_frequency=0.1,
            sampling_rate=2.0,
            duration=60.0,
        )
    assert not isinstance(e.value, GreensStoreError)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(max_frequency=0.6), "a quarter of the sampling rate"),
        (dict(max_frequency=0.0), "max_frequency"),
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
    good = dict(distances=20e3, source_depths=8e3, max_frequency=0.1)
    with pytest.raises(ValueError, match=match):
        greens.compute_for_pairs(
            MODEL, **(good | dict(sampling_rate=2.0, duration=60.0) | kw)
        )
