"""The search of `seis.source.isola`'s binding: synthetic truth, chunks, zero copy,
validation and fuzzing."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from isola_helpers import elementary_arrays, solve, synthetic_data
from seis._seis import isola as _isola
from shared import Draws, run_fuzz

from seis import source
from seis.test import assert_runs_on_seis_pool

M = 1e15 * np.array([0.8, -0.3, -0.5, 0.4, -0.2, 0.6])
FULL = M + 0.5e15 * np.r_[np.ones(3), np.zeros(3)]
DEVIATORIC = M - np.r_[np.full(3, M[:3].mean()), np.zeros(3)]

#: Keywords of a noise-free run: the probability of its cells, and no samples.
PLAIN = dict(
    sampling_rate=1.0,
    data_variance=1e24,
    frequency_min=0.0,
    frequency_max=np.inf,
    motion="displacement",
    time_shift=(-3.0, 3.0),
    n_samples=0,
    n_bootstrap=0,
)


def run(data, g, **kw):
    return solve(data, g, **(PLAIN | kw))


def best(out):
    return out["tensor"][out["best_point"], out["best_shift"]]


@pytest.mark.parametrize(
    ("mode", "truth"), [("full", FULL), ("deviatoric", DEVIATORIC)]
)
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
    np.testing.assert_allclose(
        out["synthetic"], out["data"], atol=1e-6 * np.abs(data).max()
    )
    assert out["probability"].sum() == pytest.approx(1.0)
    assert out["probability"].argmax() == np.ravel_multi_index(
        (1, out["best_shift"]), out["probability"].shape
    )


def test_no_double_couple():
    """A trial source and time at which none keeps half of the deviatoric
    tensor's fit has no solution; ISOLA leaves the deviatoric tensor."""
    g = elementary_arrays(n_points=1, n_stations=1, seed=6)
    noise = np.random.default_rng(6).normal(size=(1, 3, 200))
    kw = dict(
        mode="double_couple", time_shift=(0.0, 0.0), weights=np.array([[1.0, 0.0, 0.0]])
    )
    out = run(noise, g, legacy_isola=True, **kw)
    assert np.isfinite(out["correlation"]).all() and not out["constrained"].any()
    with pytest.raises(ValueError, match="a double couple that keeps half of the"):
        run(noise, g, **kw)


def test_double_couple_and_fixed():
    """A double couple is recovered by both double-couple modes; the fixed
    mode with the true planes gives the true moment."""
    from seis.source import double_couple_tensor

    dc = double_couple_tensor(120.0, 40.0, -70.0, 2e15)
    g = elementary_arrays()
    data = synthetic_data(g, 2, dc)
    for kw in (
        dict(mode="double_couple"),
        dict(mode="fixed", mechanism=(120.0, 40.0, -70.0)),
    ):
        out = run(data, g, **kw)
        assert out["best_point"] == 2
        np.testing.assert_allclose(best(out), dc, atol=1e-6 * 2e15)
        assert np.isnan(out["probability"]).all()
    assert out["constrained"].dtype == bool
    # A strike of 0 is used as given (ISOLA makes it 0.1; PORTING.md).
    north = double_couple_tensor(0.0, 90.0, 0.0, 1e15)
    out = run(synthetic_data(g, 0, north), g, mode="fixed", mechanism=(0.0, 90.0, 0.0))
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


def test_posterior_and_bootstrap():
    """The uncertainty outputs: samples by cell probability, one solution
    per replicate, reproducible by seed."""
    g = elementary_arrays(n_points=3)
    rng = np.random.default_rng(1)
    data = (
        synthetic_data(g, 0, M)
        + 0.05 * np.abs(M).max() * rng.standard_normal((4, 3, 200)) * np.abs(g).max()
    )
    kw = dict(mode="full", n_samples=400, n_bootstrap=20, seed=3, data_variance=1e30)
    out = run(data, g, **kw)
    p = out["probability"]
    assert np.isclose(np.nansum(p), 1.0)
    s = out["samples"]
    assert s["tensor"].shape == (400, 6) and len(s["point"]) == 400
    counts = np.zeros_like(p)
    np.add.at(counts, (s["point"], s["shift"]), 1)
    np.testing.assert_allclose(counts / 400, p, atol=1 / 400 + 1e-12)
    assert (counts > 0).sum() > 3
    b = out["bootstrap"]
    assert b["tensor"].shape == (20, 6) and len(np.unique(b["tensor"][:, 0])) == 20
    again = run(data, g, **kw)
    np.testing.assert_array_equal(again["samples"]["tensor"], s["tensor"])
    other = run(data, g, **(kw | dict(seed=4)))
    assert not np.array_equal(other["samples"]["tensor"], s["tensor"])


@pytest.mark.parametrize("covariance", ["toeplitz", "nonstationary", "noise"])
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
    # The correlation of the whitened records never exceeds 1.
    assert np.nanmax(out["correlation"]) <= 1 + 1e-12


def test_weights_and_bands():
    """A zero weight leaves a component out (its records do not matter); per-station
    bands."""
    g = elementary_arrays()
    data = synthetic_data(g, 1, M)
    w = np.ones((4, 3))
    w[2] = 0.0
    kw = dict(
        weights=w,
        frequency_min=[0.01, 0.02, 0.0, 0.01],
        frequency_max=[0.3, 0.2, 0.4, np.inf],
        mode="full",
    )
    out = run(data, g, **kw)
    spoiled = data.copy()
    spoiled[2] *= -3.0
    other = run(spoiled, g, **kw)
    np.testing.assert_array_equal(other["tensor"], out["tensor"])


def test_no_posterior_without_a_data_variance():
    """But the same tensors, in ISOLA's way too."""
    g = elementary_arrays()
    data = synthetic_data(g, 1, M)
    for legacy in (False, True):
        with_one, without = (
            run(data, g, n_samples=10, data_variance=v, legacy_isola=legacy)
            for v in (1e24, None)
        )
        assert len(with_one["samples"]["tensor"]) == 10
        assert not len(without["samples"]["tensor"])
        assert np.isnan(without["probability"]).all()
        np.testing.assert_array_equal(without["tensor"], with_one["tensor"])


def test_inputs_reach_rust_without_copies():
    g = elementary_arrays()
    data = synthetic_data(g, 0, M)
    arrays = dict(
        weights=np.ones((4, 3)),
        frequency_min=np.full(4, 0.01),
        frequency_max=np.full(4, 0.3),
        noise=np.ones((4, 3, 50)),
    )
    ones = dict(n_points=3, chunk_points=3)
    given = dict(data=data, elementary=lambda a, b: g[a:b], sampling_rate=1.0)
    out = _isola.moment_tensors(**given, **arrays, **ones, _debug_input_addresses=True)
    seen = out["_input_addresses"]
    assert seen["data"] == data.ctypes.data
    assert seen["elementary[0]"] == g.ctypes.data
    for key, value in arrays.items():
        assert seen[key] == value.ctypes.data, key
    chunks = dict(n_points=3, chunk_points=2)
    out = run(data, lambda a, b: g[a:b], **chunks, _debug_input_addresses=True)
    assert out["_input_addresses"]["elementary[0]"] == g.ctypes.data
    assert out["_input_addresses"]["elementary[1]"] == g[2:].ctypes.data
    assert "_input_addresses" not in run(data, g)


def test_outputs_are_moved_not_copied():
    g = elementary_arrays()
    out = run(synthetic_data(g, 0, M), g, n_samples=20, n_bootstrap=2)
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    for part in ("samples", "bootstrap"):
        arrays |= {f"{part}.{k}": v for k, v in out[part].items()}
    assert {"tensor", "data", "samples.tensor"} <= set(arrays)
    for key, arr in arrays.items():
        assert arr.flags.owndata is False and arr.base is not None, key


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(mode="best"), "mode"),
        (dict(mode="fixed"), 'mechanism: mode="fixed" needs this setting'),
        (dict(mechanism=(1.0, 2.0, 3.0)), "mechanism: has no effect"),
        (dict(covariance="white"), "covariance"),
        (
            dict(time_shift=(5.0, 1.0)),
            "time_shift_min and time_shift_max: must be finite and in order",
        ),
        (dict(time_shift_step=0.0), "time_shift_step"),
        (
            dict(time_shift=(0.0, 500.0)),
            "time_shift_min and time_shift_max: must be shorter than the records",
        ),
        (dict(regularization=-1.0), "regularization"),
        (dict(data_variance=0.0), "data_variance"),
        (dict(covariance="noise"), "noise"),
        (dict(frequency_min=[0.1, 0.2]), "frequency_min"),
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
    with pytest.raises(ValueError, match="3"):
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
    _isola.check_params(mode="full", seed=3, datum=0.0)


def build(d: Draws):
    """A valid case (noisy records of a double couple), then at most one
    perturbation."""
    npts, ns, n = d.integer(1, 3), d.integer(1, 3), d.integer(10, 40)
    mechanism = (10.0, 50.0, 80.0)
    rng = np.random.default_rng(d.integer(0, 99))
    g = rng.normal(size=(npts, ns, 3, 6, n))
    data = synthetic_data(g, 0, source.double_couple_tensor(*mechanism, 1.0))
    data += 0.01 * rng.normal(size=data.shape)
    rate = d.choice([1.0, 4.0])
    mode = d.choice(["full", "deviatoric", "double_couple", "fixed"])
    kw = dict(
        sampling_rate=rate,
        frequency_min=d.choice([0.0, 0.01]),
        frequency_max=d.choice([np.inf, 0.3 * rate]),
        mode=mode,
        mechanism=mechanism if mode == "fixed" else None,
        covariance=d.choice(["none", "toeplitz", "nonstationary"]),
        data_variance=d.choice([None, 1.0]),
        time_shift=(d.choice([-2.0, 0.0]), d.choice([2.0, 0.0])),
        n_samples=d.integer(0, 30),
        n_bootstrap=d.integer(0, 3),
    )
    perturb = d.choice([None, None, None, None, "value", "shape", "param"])
    if perturb == "value":
        array = data if d.boolean() else g
        array.flat[d.integer(0, array.size - 1)] = d.choice([np.nan, np.inf])
    elif perturb == "shape":
        p, s, t = d.choice([(0, ns, n), (npts, 0, n), (npts, ns, 0), (npts, ns, 1)])
        data, g = data[:s, :, :t], g[:p, :s, ..., :t]
    elif perturb == "param":
        name, value = d.choice(
            [
                ("sampling_rate", 0.0),
                ("sampling_rate", np.nan),
                ("frequency_min", -1.0),
                ("frequency_min", np.nan),
                ("frequency_max", 0.0),
                ("mechanism", (np.nan, 0.0, 0.0)),
                ("time_shift", (-np.inf, 0.0)),
                ("time_shift", (0.0, -5.0)),
            ]
        )
        kw[name] = value
    return perturb, data, g, kw


def check(case):
    perturb, data, g, kw = case
    try:
        out = solve(data, g, **kw)
    except (ValueError, TypeError):
        assert perturb
        return
    assert not perturb
    assert out["tensor"].shape[0] == g.shape[0]


def test_fuzz_never_crashes():
    """A valid case gives a result; NaN, infinities, empty inputs and bad
    settings a ValueError, never a crash."""
    run_fuzz(build, check, max_examples=120)


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "from seis._seis import isola\n"
        "g = np.random.default_rng(0).standard_normal((40, 6, 3, 6, 400))\n"
        "ones = np.ones(6)\n"
        "isola.moment_tensors(g[3].sum(axis=2), lambda a, b: g[a:b], np.ones((6, 3)),"
        " 0 * ones, np.inf * ones, 1.0, n_points=40, chunk_points=40,"
        " mode='full', n_samples=0, n_bootstrap=50)\n",
        threads=3,
    )


def test_decomposition_of_the_best_tensor():
    """That of seis.source."""
    g = elementary_arrays()
    out = run(synthetic_data(g, 0, M), g, mode="full")
    parts = source.decompose_moment_tensor(best(out)).iloc[0]
    assert parts["scalar_moment"] == pytest.approx(
        np.sqrt((M[:3] ** 2).sum() + 2 * (M[3:] ** 2).sum()) / np.sqrt(2), rel=1e-6
    )
