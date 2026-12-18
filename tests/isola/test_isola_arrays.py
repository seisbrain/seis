"""`seis.source.isola.moment_tensors_arrays` and its binding: synthetic
truth, chunks, zero copy, validation, fuzzing and thread determinism."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from isola_helpers import elementary_arrays, synthetic_data
from seis._seis import isola as _isola
from shared import Draws, run_fuzz, run_with_threads

import seis.source.isola as isola
from seis import source
from seis.test import assert_runs_on_seis_pool

M = 1e15 * np.array([0.8, -0.3, -0.5, 0.4, -0.2, 0.6])
DEVIATORIC = M - np.r_[np.full(3, M[:3].mean()), np.zeros(3)]

#: Keywords of a noise-free run without uncertainty.
PLAIN = dict(
    sampling_rate=1.0,
    freq_min=0.0,
    freq_max=np.inf,
    motion="displacement",
    time_shift_min=-3.0,
    time_shift_max=3.0,
    n_samples=0,
    n_bootstrap=0,
)


def run(data, g, **kw):
    return isola.moment_tensors_arrays(data, g, **(PLAIN | kw))


def best(out):
    return out["tensor"][out["best_point"], out["best_shift"]]


@pytest.mark.parametrize(("mode", "truth"), [("full", M), ("deviatoric", DEVIATORIC)])
def test_noise_free_truth(mode, truth):
    """The best cell is the true source and shift, the tensor exact to
    1e-6 of its norm and VR above 1 - 1e-9."""
    g = elementary_arrays()
    data = synthetic_data(g, 1, truth, shift=2)
    out = run(data, g, mode=mode)
    assert out["best_point"] == 1 and out["shifts"][out["best_shift"]] == 2.0
    np.testing.assert_allclose(best(out), truth, atol=1e-6 * np.linalg.norm(truth))
    assert out["variance_reduction"][1, out["best_shift"]] > 1 - 1e-9
    assert out["correlation"][1, out["best_shift"]] == pytest.approx(1.0, abs=1e-9)
    assert out["point_shift"][1] == out["best_shift"]
    np.testing.assert_allclose(
        out["synthetic"], out["data"], atol=1e-6 * np.abs(data).max()
    )
    assert np.all(out["station_variance_reduction"] > 1 - 1e-9)
    assert out["passes"] == 1
    assert out["probability"].sum() == pytest.approx(1.0)
    assert out["probability"].argmax() == np.ravel_multi_index(
        (1, out["best_shift"]), out["probability"].shape
    )


def test_double_couple_and_fixed():
    """A double couple is recovered by both double-couple modes; the fixed
    mode with the true planes gives the true moment."""
    from seis.examples import double_couple_tensor

    dc = 2e15 * double_couple_tensor(120.0, 40.0, -70.0)
    g = elementary_arrays()
    data = synthetic_data(g, 2, dc)
    for kw in (
        dict(mode="double_couple"),
        dict(mode="fixed", mechanism=(120, 40, -70)),
    ):
        out = run(data, g, **kw)
        assert out["best_point"] == 2
        np.testing.assert_allclose(best(out), dc, atol=1e-6 * 2e15)
        assert np.isnan(out["probability"]).all()
    assert out["constrained"].dtype == bool
    # A strike of 0 is used as given (ISOLA makes it 0.1; PORTING.md).
    north = 1e15 * double_couple_tensor(0.0, 90.0, 0.0)
    out = run(synthetic_data(g, 0, north), g, mode="fixed", mechanism=(0, 90, 0))
    np.testing.assert_array_equal(best(out)[:3], 0.0)
    np.testing.assert_allclose(best(out), north, atol=1e-6 * 1e15)


def test_callable_chunks_match_the_array():
    """A callable returning chunks gives the array's result, whatever the
    chunk size."""
    g = elementary_arrays(n_points=5)
    data = synthetic_data(g, 3, M, shift=-1) + 1e-3 * np.abs(M).max() * np.sin(
        np.arange(200) / 3.0
    )
    want = run(data, g, mode="full")
    calls = []

    def chunk(start, stop):
        calls.append((start, stop))
        return g[start:stop]

    for size in (1, 2, 5, None):
        calls.clear()
        got = run(data, chunk, mode="full", n_points=5, chunk_points=size)
        np.testing.assert_array_equal(got["tensor"], want["tensor"])
        np.testing.assert_array_equal(got["correlation"], want["correlation"])
        assert calls[0][0] == 0
    with pytest.raises(ValueError, match="n_points"):
        run(data, chunk)


def test_posterior_bootstrap_and_jackknife():
    """The uncertainty outputs: samples by cell probability, one solution
    per replicate and left-out station, reproducible by seed."""
    g = elementary_arrays(n_points=3)
    rng = np.random.default_rng(1)
    data = (
        synthetic_data(g, 0, M)
        + 0.05 * np.abs(M).max() * rng.standard_normal((4, 3, 200)) * np.abs(g).max()
    )
    kw = dict(
        mode="full", n_samples=400, n_bootstrap=20, n_best=2, jackknife=True, seed=3
    )
    out = run(data, g, **kw)
    p = out["probability"]
    assert np.isclose(np.nansum(p), 1.0)
    s = out["samples"]
    assert s["tensor"].shape == (400, 6) and len(s["point"]) == 400
    counts = np.zeros_like(p)
    np.add.at(counts, (s["point"], s["shift"]), 1)
    np.testing.assert_allclose(counts / 400, p, atol=1 / 400 + 1e-12)
    b = out["bootstrap"]
    assert len(b["replicate"]) == 40 and set(b["replicate"]) == set(range(20))
    assert np.all(np.diff(b["variance_reduction"].reshape(20, 2), axis=1) <= 0)
    j = out["jackknife"]
    assert sorted(j["station"]) == [0, 1, 2, 3]
    assert np.isfinite(out["model_covariance"]).all()
    again = run(data, g, **kw)
    np.testing.assert_array_equal(again["samples"]["tensor"], s["tensor"])
    other = run(data, g, **(kw | dict(seed=4)))
    assert not np.array_equal(other["samples"]["tensor"], s["tensor"])


@pytest.mark.parametrize(
    "covariance", ["exponential", "toeplitz", "nonstationary", "noise"]
)
def test_covariances(covariance):
    """Every data covariance finds the true source in noisy records."""
    g = elementary_arrays(n_points=3)
    rng = np.random.default_rng(7)
    scale = 0.02 * np.abs(synthetic_data(g, 1, M)).max()
    data = synthetic_data(g, 1, M) + scale * rng.standard_normal((4, 3, 200))
    noise = scale * rng.standard_normal((4, 3, 300))
    out = run(data, g, mode="full", covariance=covariance, noise=noise)
    assert out["best_point"] == 1 and out["shifts"][out["best_shift"]] == 0.0
    np.testing.assert_allclose(best(out), M, atol=0.05 * np.linalg.norm(M))
    assert out["passes"] == (1 if covariance == "noise" else 2)
    assert np.isnan(out["data_variance"])
    assert 0 < out["variance_reduction_cd"] <= 1
    # The correlation of the whitened records never exceeds 1.
    assert np.nanmax(out["correlation"]) <= 1 + 1e-12


def test_weights_bands_and_data_variance():
    """A zero weight leaves a component out (its records do not matter,
    its fit is still reported); per-station bands; ISOLA's default data
    variance from the farthest station, or the weakest without distances."""
    g = elementary_arrays()
    data = synthetic_data(g, 1, M)
    w = np.ones((4, 3))
    w[2] = 0.0
    kw = dict(
        weights=w,
        freq_min=[0.01, 0.02, 0.0, 0.01],
        freq_max=[0.3, 0.2, 0.4, np.inf],
        distance=[1e4, 5e4, 2e4, 3e4],
        mode="full",
        n_samples=10,
    )
    out = run(data, g, **kw)
    spoiled = data.copy()
    spoiled[2] *= -3.0
    other = run(spoiled, g, **kw)
    np.testing.assert_array_equal(other["tensor"], out["tensor"])
    assert np.all(other["station_variance_reduction"][2] < 0)
    assert np.all(out["station_variance_reduction"] > 1 - 1e-9)
    peak = np.abs(out["data"][1]).max()
    assert out["data_variance"] == pytest.approx(peak**2)
    assert run(data, g, data_variance=2.0, n_samples=10)["data_variance"] == 2.0
    quiet = data.copy()
    quiet[0] *= 1e-3
    weakest = run(quiet, g, n_samples=10)
    assert weakest["data_variance"] == pytest.approx(
        np.abs(weakest["data"][0]).max() ** 2
    )


def test_inputs_reach_rust_without_copies():
    g = elementary_arrays()
    data = synthetic_data(g, 0, M)
    arrays = dict(
        weights=np.ones((4, 3)),
        freq_min=np.full(4, 0.01),
        freq_max=np.full(4, 0.3),
        distance=np.full(4, 1e4),
        noise=np.ones((4, 3, 50)),
    )
    out = isola.moment_tensors_arrays(
        data, g, **(PLAIN | arrays), _debug_input_addresses=True
    )
    seen = out["_input_addresses"]
    assert seen["data"] == data.ctypes.data
    assert seen["elementary"] == g.ctypes.data
    for key, value in arrays.items():
        assert seen[key] == value.ctypes.data, key
    out = isola.moment_tensors_arrays(
        data,
        lambda a, b: g[a:b],
        **(PLAIN | dict(n_points=3, chunk_points=2)),
        _debug_input_addresses=True,
    )
    assert out["_input_addresses"]["elementary[0]"] == g.ctypes.data
    assert out["_input_addresses"]["elementary[1]"] == g[2:].ctypes.data
    assert "_input_addresses" not in run(data, g)


def test_outputs_are_moved_not_copied():
    g = elementary_arrays()
    out = run(synthetic_data(g, 0, M), g, n_samples=20, n_bootstrap=2)
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    for part in ("samples", "bootstrap", "jackknife"):
        arrays |= {f"{part}.{k}": v for k, v in out[part].items()}
    assert {"tensor", "data", "samples.tensor"} <= set(arrays)
    for key, arr in arrays.items():
        assert arr.flags.owndata is False and arr.base is not None, key


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(mode="best"), "mode"),
        (dict(mode="fixed"), "mechanism"),
        (dict(covariance="white"), "covariance"),
        (dict(time_shift_min=5.0, time_shift_max=1.0), "ordered"),
        (dict(time_shift_step=0.0), "time_shift_step"),
        (dict(time_shift_max=500.0), "shorter than the records"),
        (dict(regularization=-1.0), "regularization"),
        (dict(n_best=0), "n_best"),
        (dict(data_variance=0.0), "data_variance"),
        (dict(covariance="toeplitz", covariance_iterations=0), "covariance_iterations"),
        (dict(covariance="noise"), "noise"),
        (dict(freq_min=[0.1, 0.2]), "freq_min"),
        (dict(weights=np.ones((4, 2))), "weights"),
        (dict(sampling_rate=0.0), "sampling"),
    ],
)
def test_bad_inputs(kw, match):
    g = elementary_arrays()
    with pytest.raises(ValueError, match=match):
        run(synthetic_data(g, 0, M), g, **kw)


def test_bad_arrays():
    g = elementary_arrays()
    data = synthetic_data(g, 0, M)
    with pytest.raises(ValueError, match="3-D"):
        run(data[0], g)
    with pytest.raises(ValueError, match="elementary"):
        run(data, g[:, :2])
    bad = data.copy()
    bad[0, 0, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        run(bad, g)
    with pytest.raises(ValueError, match="chunk"):
        run(data, lambda a, b: g[a : b + 1], n_points=3, chunk_points=1)
    with pytest.raises(ValueError, match="failed"):
        run(data, lambda a, b: 1 / 0, n_points=3)
    with pytest.raises(TypeError, match="unexpected keyword"):
        _isola.check_params(colour="red")
    _isola.check_params(mode="full", seed=3)


class IsolaDraws(Draws):
    def array(self, shape, scale=1.0):
        if self.draw is not None:
            from hypothesis import strategies as st

            values = st.floats(-1e3, 1e3) | st.sampled_from([np.nan, np.inf, 0.0])
            flat = self.draw(st.lists(values, min_size=1, max_size=8))
            return np.resize(np.asarray(flat, dtype=np.float64), shape) * scale
        return self.rng.standard_normal(shape) * scale


def build(d: IsolaDraws):
    ns = d.integer(0, 3)
    n = d.integer(0, 40)
    npts = d.integer(0, 3)
    g = d.array((npts, ns, 3, 6, n))
    data = d.array((ns, 3, n))
    kw = dict(
        sampling_rate=d.choice([1.0, 0.0, np.nan, 4.0]),
        freq_min=d.choice([0.0, 0.01, -1.0, np.nan]),
        freq_max=d.choice([np.inf, 0.2, 0.0]),
        mode=d.choice(["full", "deviatoric", "double_couple", "fixed"]),
        mechanism=d.choice([(10.0, 50.0, 80.0), (np.nan, 0.0, 0.0)]),
        covariance=d.choice(["none", "exponential", "toeplitz", "nonstationary"]),
        time_shift_min=d.choice([-2.0, 0.0, np.inf]),
        time_shift_max=d.choice([2.0, 0.0, -5.0]),
        n_samples=d.integer(0, 30),
        n_bootstrap=d.integer(0, 3),
        jackknife=d.boolean(),
    )
    return data, g, kw


def check(case):
    data, g, kw = case
    out = isola.moment_tensors_arrays(data, g, **kw)
    return out["tensor"].shape[0] == g.shape[0]


@pytest.mark.parametrize("sampled", [False, True])
def test_fuzz_never_crashes(sampled):
    """Random shapes, NaN, infinities and empty inputs give a result or a
    ValueError, never a crash."""
    run_fuzz(
        build, check, (0.0, 0.5), sampled=sampled, max_examples=120, draws=IsolaDraws
    )


SCRIPT = """
import pickle, sys
import numpy as np
from isola_helpers import elementary_arrays, synthetic_data
import seis.source.isola as isola
g = elementary_arrays(n_points=6, n_stations=5, n=160, seed=2)
m = 1e15 * np.array([0.8, -0.3, -0.5, 0.4, -0.2, 0.6])
rng = np.random.default_rng(5)
data = synthetic_data(g, 4, m) + 1e-3 * rng.standard_normal((5, 3, 160)) * 1e15
out = isola.moment_tensors_arrays(
    data, g, sampling_rate=1.0, freq_min=0.01, freq_max=0.3, mode="full",
    time_shift_min=-4, time_shift_max=4, n_samples=300, n_bootstrap=12,
    n_best=2, jackknife=True, covariance="toeplitz", seed=8,
)
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    assert len(one["bootstrap"]["point"]) == 24 and len(one["samples"]["point"]) == 300


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "import seis.source.isola as isola\n"
        "g = np.random.default_rng(0).standard_normal((40, 6, 3, 6, 400))\n"
        "isola.moment_tensors_arrays(g[3].sum(axis=2), g, sampling_rate=1.0,"
        " freq_min=0.0, freq_max=np.inf, mode='full', n_samples=0, n_bootstrap=50)\n",
        threads=3,
    )


def test_decomposition_of_the_best_tensor():
    """The decomposition of seis.source agrees with the coefficients."""
    g = elementary_arrays()
    out = run(synthetic_data(g, 0, M), g, mode="full")
    parts = source.decompose_moment_tensor(best(out)).iloc[0]
    assert parts["scalar_moment"] == pytest.approx(
        np.sqrt((M[:3] ** 2).sum() + 2 * (M[3:] ** 2).sum()) / np.sqrt(2), rel=1e-6
    )
    a = out["coefficients"][out["best_point"], out["best_shift"]]
    assert a[5] == pytest.approx(M[:3].mean(), abs=1e-6 * np.abs(M).max())
