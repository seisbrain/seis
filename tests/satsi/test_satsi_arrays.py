"""`seis.source.satsi.stress_tensor_arrays` and its binding: a known stress,
what leaves it undetermined, zero copy, validation, fuzzing and threads."""

from __future__ import annotations

import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from satsi_helpers import apart, directions, mechanisms, random_axes
from seis._seis import common
from seis._seis import satsi as _satsi
from shared import Draws, run_fuzz, run_with_threads

import seis.source.satsi as satsi
from seis.test import assert_runs_on_seis_pool
from seis.warnings import IllConditionedWarning

NAMES = ("s1", "s2", "s3")


def group(n=40, *, seed=0, phi=0.4, **kwargs):
    """The axes of a random stress and ``n`` mechanisms of it."""
    rng = np.random.default_rng(seed)
    axes = random_axes(rng)
    *planes, swapped = mechanisms(rng, axes, phi, n, **kwargs)
    return axes, planes, swapped


def axes_of(out) -> np.ndarray:
    return np.array(
        [directions(out[f"{s}_azimuth"], out[f"{s}_plunge"]) for s in NAMES]
    )


def quakeml(tensor) -> np.ndarray:
    """A tensor in north, east, down as ``rr, tt, pp, rt, rp, tp``."""
    t = tensor
    return np.array([t[2, 2], t[0, 0], t[1, 1], t[0, 2], -t[1, 2], -t[0, 1]])


@pytest.mark.parametrize("phi", [0.2, 0.5, 0.9])
def test_recovers_a_known_stress(phi):
    axes, planes, _ = group(150, phi=phi, noise=3.0)
    out = satsi.stress_tensor_arrays(*planes, fault_plane_probability=1.0)
    errors = apart(axes_of(out), axes)
    assert (errors < [out[f"{s}_uncertainty"] + 2 for s in NAMES]).all()
    assert max(out[f"{s}_uncertainty"] for s in NAMES) < 12
    assert out["phi"] == pytest.approx(phi, abs=0.1)
    # the tensor is the stress of these axes: S1 - S3 = 1, no trace
    truth = -axes.T @ np.diag([1.0, phi, 0.0]) @ axes
    truth -= np.eye(3) * np.trace(truth) / 3
    np.testing.assert_allclose(out["tensor"], quakeml(truth), atol=0.12)
    assert out["tensor"][:3].sum() == pytest.approx(0, abs=1e-12)


def test_the_example_of_pysatsi():
    """The results that pySATSI 0.2.6 publishes for its example ``0D``, 100
    synthetic mechanisms (its ``OUT_verify``, rounded there to 6 decimals and
    0.1 degrees). Its bootstrap means are of 500 other samples: they may
    differ by four standard errors, 1.3 degrees and 0.016."""
    path = Path(__file__).parent / "data" / "pysatsi_0d_mechs.csv"
    planes = pd.read_csv(path).to_numpy(dtype=float).T
    out = satsi.stress_tensor_arrays(*planes, n_bootstrap=0)
    published = [0.085917, -0.342168, 0.256251, 0.063955, 0.204439, 0.330679]
    np.testing.assert_allclose(out["tensor"], published, atol=1e-6)
    assert out["phi"] == pytest.approx(0.529843, abs=1e-6)
    axes = [(24.6, 2.7), (119.8, 63.2), (293.2, 26.7)]
    assert apart(axes_of(out), directions(*np.transpose(axes))).max() < 0.1
    assert out["misfit_angle"] == pytest.approx(6.433, abs=0.01)
    out = satsi.stress_tensor_arrays(*planes, n_bootstrap=499)
    axes = [(27.6, 8.2), (129.3, 54.7), (292.0, 34.1)]
    assert apart(axes_of(out), directions(*np.transpose(axes))).max() < 1.3
    assert out["phi"] == pytest.approx(0.62819, abs=0.016)
    assert out["shmax_azimuth"] == pytest.approx(24.6, abs=1.3)


def test_shmax_is_the_direction_of_most_pressure():
    _, planes, _ = group()
    out = satsi.stress_tensor_arrays(*planes, n_bootstrap=0)
    tt, pp, tp = out["tensor"][[1, 2, 5]]
    azimuth = np.radians(np.arange(0, 180, 0.01))
    north, east = np.cos(azimuth), np.sin(azimuth)
    pressure = -(tt * north**2 + pp * east**2 - 2 * tp * north * east)
    best = np.degrees(azimuth[pressure.argmax()])
    assert out["shmax_azimuth"] == pytest.approx(best, abs=0.01)
    assert math.isnan(out["shmax_uncertainty"])


def test_the_choice_of_the_planes():
    """Unstable faults given by either plane: the iterations find them, and
    the planes returned are the mechanisms'."""
    _, planes, swapped = group(80, phi=0.5, swap=0.5, min_instability=0.9)
    out = satsi.stress_tensor_arrays(*planes, max_iterations=10, n_bootstrap=200)
    chosen = out["planes"]
    assert np.mean((chosen["fault_plane"] == 2) == swapped) > 0.9
    assert (chosen["probability"] >= 0.5).all()
    kept = chosen["fault_plane"] == 1
    other = common.auxiliary_plane(*planes)
    for name, given, auxiliary in zip(
        ("strike", "dip", "rake"), planes, other, strict=True
    ):
        np.testing.assert_array_equal(chosen[name][kept], given[kept])
        np.testing.assert_allclose(chosen[name][~kept], auxiliary[~kept], atol=1e-6)
    assert out["misfit_angle"] == pytest.approx(chosen["misfit_angle"].mean())


def test_known_planes_stay():
    _, planes, _ = group()
    known = np.where(np.arange(40) % 2, 1.0, 0.0)
    out = satsi.stress_tensor_arrays(*planes, fault_plane_probability=known)
    np.testing.assert_array_equal(out["planes"]["fault_plane"], 2 - known)
    assert (out["planes"]["probability"] == 1).all()


def test_one_probability_for_all_is_the_same_as_one_for_each():
    _, planes, _ = group(swap=0.5)
    out, each = (
        satsi.stress_tensor_arrays(*planes, fault_plane_probability=p, n_bootstrap=20)
        for p in (0.3, np.full(40, 0.3))
    )
    np.testing.assert_array_equal(out["samples"]["tensor"], each["samples"]["tensor"])
    assert (out["planes"]["probability"] == 0.7).all()


def test_the_samples_and_their_averages():
    _, planes, _ = group(swap=0.5)
    out = satsi.stress_tensor_arrays(*planes, n_bootstrap=499, confidence_level=80)
    samples = out["samples"]
    assert all(len(v) == 500 for v in samples.values())
    assert out["phi"] == pytest.approx(samples["phi"].mean())
    # the 80 % rank of 500 samples
    away = np.sort(np.abs(samples["phi"] - out["phi"]))
    assert out["phi_uncertainty"] == pytest.approx(away[499 - int(499 * 0.2)])
    for name in NAMES:
        v = directions(samples[f"{name}_azimuth"], samples[f"{name}_plunge"])
        mean = np.linalg.eigh(v.T @ v)[1][:, -1]
        got = directions(out[f"{name}_azimuth"], out[f"{name}_plunge"])
        assert apart(mean, got) < 1e-5
        cone = np.sort(apart(v, mean))[499 - int(499 * 0.2)]
        assert out[f"{name}_uncertainty"] == pytest.approx(cone, abs=1e-5)
    # a sample alone: that of the mechanisms themselves
    alone = satsi.stress_tensor_arrays(*planes, n_bootstrap=0)
    np.testing.assert_array_equal(alone["samples"]["tensor"][0], samples["tensor"][0])
    np.testing.assert_allclose(alone["tensor"], samples["tensor"][0], atol=1e-12)
    assert math.isnan(alone["phi_uncertainty"])


def test_mechanisms_that_are_alike_warn():
    """Fifty mechanisms within a few degrees: a small uncertainty far from
    the truth, which the warning says."""
    rng = np.random.default_rng(1)
    axes = random_axes(rng)
    normal = np.tile(rng.normal(size=3), (50, 1))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    *planes, _ = mechanisms(rng, axes, 0.5, 50, normals=normal, noise=4.0)
    with pytest.warns(IllConditionedWarning, match="alike"):
        out = satsi.stress_tensor_arrays(*planes, fault_plane_probability=1.0)
    assert out["condition_number"] > 4.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        varied = satsi.stress_tensor_arrays(*group()[1])
    assert varied["condition_number"] < satsi.MAX_CONDITION_NUMBER


@pytest.mark.parametrize("n", [0, 1, 2, 30])
def test_too_few_different_mechanisms_are_an_error(n):
    same = [np.full(n, v) for v in (30.0, 60.0, 90.0)]
    if n == 2:
        same[0][1] = 80.0
    with pytest.raises(ValueError, match=f"the {n} mechanisms do not determine"):
        satsi.stress_tensor_arrays(*same)


def test_inputs_reach_rust_without_copies():
    _, planes, _ = group()
    planes.append(np.full(40, 0.7))
    out = satsi.stress_tensor_arrays(
        *planes[:3], fault_plane_probability=planes[3], _debug_input_addresses=True
    )
    names = ("strike", "dip", "rake", "fault_plane_probability")
    seen = out["_input_addresses"]
    assert seen == {k: v.ctypes.data for k, v in zip(names, planes, strict=True)}


def test_outputs_are_moved_not_copied():
    out = satsi.stress_tensor_arrays(*group()[1], n_bootstrap=5)
    arrays = [out["tensor"], *out["planes"].values(), *out["samples"].values()]
    assert len(arrays) == 1 + 6 + 9
    assert all(a.flags.owndata is False and a.base is not None for a in arrays)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(n_bootstrap=-1), "n_bootstrap"),
        (dict(n_bootstrap=satsi.LIMITS["max_bootstrap"] + 1), "n_bootstrap"),
        (dict(confidence_level=0.0), "confidence_level"),
        (dict(max_iterations=1.5), "max_iterations"),
        (dict(instability_weight=math.nan), "instability_weight"),
        (dict(friction=0.6), "friction: expected a sequence"),
        (dict(friction=[]), "friction"),
        (dict(fault_plane_probability=1.2), "fault_plane_probability: must be"),
        (dict(fault_plane_probability=[0.5, 0.5]), "fault_plane_probability: must h"),
        (dict(fault_plane_probability=[1.2] * 40), r"fault_plane_probability\[0\]"),
    ],
)
def test_bad_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        satsi.stress_tensor_arrays(*group()[1], **kwargs)


def test_bad_arrays():
    _, (strike, dip, rake), _ = group()
    with pytest.raises(ValueError, match="rake: must have length 40"):
        satsi.stress_tensor_arrays(strike, dip, rake[:3])
    with pytest.raises(ValueError, match=r"dip\[0\]: must be from 0 to 90"):
        satsi.stress_tensor_arrays(strike, dip + 90, rake)
    with pytest.raises(ValueError, match="strike must have 1 dimension"):
        satsi.stress_tensor_arrays(*(np.ones((2, 2)),) * 3)
    with pytest.raises(TypeError, match="unexpected keyword"):
        _satsi.check_params(colour="red")
    _satsi.check_params(n_bootstrap=3)


class SatsiDraws(Draws):
    def column(self, n, low, high):
        values = [self.real(low, high) for _ in range(n)]
        if n and self.integer(0, 9) == 0:
            values[0] = self.choice([np.nan, np.inf, -1e300])
        return np.array(values)


def build(d: SatsiDraws):
    n = d.integer(0, 12)
    planes = [d.column(n, -360, 360), d.column(n, 0, 90), d.column(n, -180, 180)]
    return planes, dict(
        fault_plane_probability=d.choice([0.0, 0.5, 1.0, d.column(n, 0, 1)]),
        n_bootstrap=d.integer(0, 8),
        confidence_level=d.real(0, 100),
        max_iterations=d.integer(0, 3),
        instability_weight=d.choice([0.0, 0.5, 1.0]),
        friction=d.choice([[0.6], [0.0, 1.0], [1e300]]),
    )


def check(case):
    planes, kwargs = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IllConditionedWarning)
        out = satsi.stress_tensor_arrays(*planes, **kwargs)
    assert np.isfinite(out["tensor"]).all()
    assert 0 <= out["phi"] <= 1 and 0 <= out["shmax_azimuth"] < 180
    return True


@pytest.mark.parametrize("sampled", [False, True])
def test_fuzz_never_crashes(sampled):
    """Any mechanisms and parameters give a result or a ValueError."""
    run_fuzz(
        build, check, (0.3, 0.8), sampled=sampled, max_examples=200, draws=SatsiDraws
    )


SCRIPT = """
import pickle, sys
import seis.source.satsi as satsi
from test_satsi_arrays import group
out = satsi.stress_tensor_arrays(*group(swap=0.5)[1], max_iterations=4, seed=3)
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    assert len(one["samples"]["phi"]) == 1001


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "import seis.source.satsi as satsi\n"
        "rng = np.random.default_rng(0)\n"
        "satsi.stress_tensor_arrays(rng.uniform(0, 360, 3000),"
        " rng.uniform(0, 90, 3000), rng.uniform(-180, 180, 3000), n_bootstrap=3000)\n",
        threads=3,
    )
