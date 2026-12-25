"""The Green's-function engines against their originals.

**hspec96** against hprep96, hspec96 and hpulse96
(``seis.test.reference.hspec96``). The original computes in single
precision (its kernels and spectra are ``complex``, its Bessel functions
Abramowitz and Stegun's approximations to 1e-8) and prints 4 digits of
``xleng``; the rewrite runs with ``legacy=True`` at the original's
``xleng`` (a relative change of 1e-4 in it moves the traces by up to 3e-3
of their peak). Each trace must agree to 5e-4 of its peak (or of 1e-3 of
the largest trace of its source kind at its distance, for nodal traces);
observed up to 1.2e-4.

**QSEIS** against the original (``seis.test.reference.qseis``). Both
compute the step-response Green's functions of the same model, depths and
distances; seis with ``legacy=True``, QSEIS's wavelet and time
integration (seis's default band-limits the spectra with a taper instead).
The original runs with its start time later by half the wavelet less half
a sample: seis centres the wavelet on time zero and ends the time
integration at each sample (zero phase), QSEIS does neither (see
``crates/seis-qseis/PORTING.md``); the samples are then the same.
Tolerance: 1e-3 of each trace's peak. QSEIS prints four significant digits
(``E12.4``), so each of its values is rounded by up to 5e-4 of itself
(observed below 5e-4 of the peak everywhere). Its Numerical Recipes Bessel
functions (about 1e-8) and FFT differ from seis's by far less.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from greens_helpers import hspec96_arrays, qseis_arrays
from shared import requires_reference

from seis.test.reference import hspec96 as reference
from seis.test.reference.qseis import BASIS, green_functions

# --------------------------------------------------------------------------
# hspec96
# --------------------------------------------------------------------------

HSPEC96_TOLERANCE = 5e-4

CRUST = pd.DataFrame(
    {
        "depth": [0.0, 2000.0, 20000.0],
        "vp": [4500.0, 6000.0, 7800.0],
        "vs": [2600.0, 3460.0, 4400.0],
        "density": [2400.0, 2700.0, 3300.0],
        "qp": [200.0, 600.0, 1000.0],
        "qs": [100.0, 300.0, 500.0],
    }
)

# Hadley and Kanamori's southern California model, no attenuation.
SOCAL = pd.DataFrame(
    {
        "depth": [0.0, 5500.0, 16000.0, 32000.0],
        "vp": [5500.0, 6300.0, 6700.0, 7800.0],
        "vs": [3180.0, 3640.0, 3870.0, 4500.0],
        "density": [2400.0, 2670.0, 2800.0, 3300.0],
        "qp": [np.inf] * 4,
        "qs": [np.inf] * 4,
    }
)

CRUST_3 = pd.DataFrame(
    {
        "depth": [0.0, 5000.0, 15000.0],
        "vp": [5000.0, 6100.0, 6700.0],
        "vs": [2890.0, 3520.0, 3870.0],
        "density": [2500.0, 2730.0, 3000.0],
        "qp": [200.0, 400.0, 800.0],
        "qs": [100.0, 200.0, 400.0],
    }
)

WHOLE_SPACE = pd.DataFrame(
    {
        "depth": [0.0],
        "vp": [6000.0],
        "vs": [3464.0],
        "density": [2700.0],
        "qp": [np.inf],
        "qs": [np.inf],
    }
)

# Shallow sources under the free surface (the default receiver): the
# low-frequency wavenumber sums lose precision there (PORTING.md item 9), in
# single precision more, so the original agrees to 3e-3 at 100 m and 300 m
# (observed 1.1e-3); at 1 m its traces are noise at the 1e-2 to 3e-2 level
# and only the rewrite's smoothness in depth is tested
# (tests/greens/test_greens_hspec96.py).
SHALLOW_TOLERANCE = 3e-3


@pytest.mark.parametrize(
    (
        "model",
        "source_depths",
        "receiver_depths",
        "distances",
        "rate",
        "duration",
        "tolerance",
        "controls",
    ),
    [
        (
            CRUST,
            [8000.0, 1000.0],
            [0.0],
            [5000.0, 20000.0, 50000.0],
            10.0,
            25.5,
            HSPEC96_TOLERANCE,
            {},
        ),
        (
            SOCAL,
            [3000.0],
            [12000.0],
            [0.0, 10000.0, 30000.0],
            20.0,
            25.55,
            HSPEC96_TOLERANCE,
            {},
        ),
        (
            CRUST,
            [100.0, 300.0],
            [0.0],
            [10000.0, 100000.0],
            5.0,
            51.0,
            SHALLOW_TOLERANCE,
            {},
        ),
        (
            CRUST_3,
            [8000.0],
            [0.0],
            [5000.0, 20000.0, 50000.0],
            10.0,
            25.5,
            HSPEC96_TOLERANCE,
            {"xleng": 400000.0, "vred": 8000.0, "time_shift": -2.0},
        ),
        (
            WHOLE_SPACE,
            [10000.0],
            [4000.0],
            [8000.0],
            50.0,
            10.22,
            HSPEC96_TOLERANCE,
            {"xleng": 200000.0, "top_boundary": "halfspace", "time_shift": 0.0},
        ),
    ],
    ids=["crust", "socal", "shallow", "reduced-time", "whole-space"],
)
@requires_reference("hprep96", "hspec96", "hpulse96")
def test_hspec96_matches_the_original(
    model,
    source_depths,
    receiver_depths,
    distances,
    rate,
    duration,
    tolerance,
    controls,
):
    kw = dict(
        source_depths=source_depths,
        receiver_depths=receiver_depths,
        distances=distances,
        sampling_rate=rate,
        duration=duration,
    )
    controls = {"time_shift": -1.0, "vred": np.inf, "top_boundary": "free"} | controls
    want = reference.compute_arrays(model, **controls, **kw)
    params = {
        "legacy": True,
        "vred": controls["vred"],
        "lead": -controls["time_shift"],
        "top_boundary": controls["top_boundary"],
    }
    for i in range(len(source_depths)):
        kw["source_depths"], xleng = [source_depths[i]], float(want["xleng"][i, 0])
        if "xleng" not in controls:
            # the automatic one is the original's
            auto = hspec96_arrays(model, **kw, **params, max_frequency=0.5)["xleng"]
            assert auto == pytest.approx(xleng, rel=1e-3)
        got = hspec96_arrays(model, **kw, **params, xleng=xleng)
        assert got["components"] == want["components"]
        np.testing.assert_allclose(got["t0"][0], want["t0"][i], atol=1e-4)
        ours, theirs = got["data"][0], want["data"][i]
        assert np.isfinite(ours).all() and np.isfinite(theirs).all()
        force = np.array([name.endswith("F") for name in want["components"]])
        for d in range(len(distances)):
            for c, name in enumerate(want["components"]):
                # forces and moment tensors have different units: the floor
                # is the largest trace of the same kind
                floor = 1e-3 * np.abs(theirs[:, d, force == force[c]]).max()
                peak = max(np.abs(theirs[0, d, c]).max(), floor)
                err = np.abs(ours[0, d, c] - theirs[0, d, c]).max() / peak
                assert err < tolerance, (i, distances[d], name, err)


# --------------------------------------------------------------------------
# QSEIS
# --------------------------------------------------------------------------

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "qseis"
QSEIS_TOLERANCE = 1e-3

#: Layered models as QSEIS's nodes (two nodes at a depth are an
#: interface): a crust over a mantle; a low-velocity layer under a
#: gradient; an ocean over sediments.
MODELS = {
    "crust": dict(
        depth=[0.0, 2000.0, 2000.0, 10000.0, 10000.0],
        vp=[4000.0, 4000.0, 6000.0, 6000.0, 7000.0],
        vs=[2300.0, 2300.0, 3500.0, 3500.0, 4000.0],
        density=[2500.0, 2500.0, 2800.0, 2800.0, 3000.0],
        qp=[200.0, 200.0, 500.0, 500.0, 800.0],
        qs=[100.0, 100.0, 250.0, 250.0, 400.0],
    ),
    "low-velocity": dict(
        depth=[0.0, 3000.0, 3000.0, 5000.0, 5000.0, 20000.0, 20000.0],
        vp=[3500.0, 5500.0, 4500.0, 4500.0, 6200.0, 6800.0, 8000.0],
        vs=[2000.0, 3200.0, 2500.0, 2500.0, 3600.0, 3900.0, 4500.0],
        density=[2300.0, 2600.0, 2500.0, 2500.0, 2800.0, 2900.0, 3300.0],
        qp=[150.0, 300.0, 100.0, 100.0, 600.0, 600.0, 1000.0],
        qs=[75.0, 150.0, 50.0, 50.0, 300.0, 300.0, 500.0],
    ),
    "ocean": dict(
        depth=[0.0, 1500.0, 1500.0, 4000.0, 4000.0],
        vp=[1500.0, 1500.0, 2500.0, 2500.0, 6000.0],
        vs=[0.0, 0.0, 1200.0, 1200.0, 3400.0],
        density=[1030.0, 1030.0, 2000.0, 2000.0, 2800.0],
        qp=[10000.0, 10000.0, 100.0, 100.0, 500.0],
        qs=[0.0, 0.0, 50.0, 50.0, 250.0],
    ),
}

#: (model, source depth, receiver depth, distances, QSEIS controls).
CASES = {
    "surface": ("crust", 5000.0, 0.0, [10000.0, 20000.0, 40000.0], {}),
    "deep-receiver": ("crust", 1000.0, 8000.0, [5000.0, 15000.0], {}),
    "same-depth": ("crust", 3000.0, 3000.0, [5000.0, 15000.0], {}),
    "below-receiver": ("crust", 12000.0, 500.0, [8000.0, 30000.0], {}),
    "no-surface": ("crust", 5000.0, 0.0, [10000.0], {"isurf": 1}),
    "surface-corrected": (
        "crust",
        5000.0,
        0.0,
        [10000.0],
        {"isurf": 2},
    ),
    "transforms": ("crust", 3000.0, 0.0, [8000.0, 16000.0], {"sw_algorithm": 4}),
    "slowness-window": (
        "crust",
        5000.0,
        0.0,
        [10000.0, 20000.0],
        {"slw": (5e-5, 1e-4, 5e-4, 7e-4), "sw_algorithm": 1},
    ),
    "reduced": (
        "low-velocity",
        8000.0,
        0.0,
        [20000.0, 60000.0],
        {"t_reduce": 6000.0, "t_start": -2.0},
    ),
    "gradient": ("low-velocity", 10000.0, 1000.0, [15000.0], {"sw_algorithm": 2}),
    "flat-earth": (
        "low-velocity",
        10000.0,
        0.0,
        [50000.0, 90000.0],
        {"sw_flat_earth_transform": True},
    ),
    "strong-damping": (
        "low-velocity",
        4000.0,
        0.0,
        [12000.0],
        {"wavelet_duration": 4.0, "supp_factor": 0.01},
    ),
    "seafloor": ("ocean", 6000.0, 1500.0, [8000.0, 16000.0], {}),
}


def compare(model, source_depth, receiver_depth, distances, dt, n, controls):
    """Run both and assert every basis trace agrees within `QSEIS_TOLERANCE`."""
    # QSEIS's usual wavenumber sampling unless given (seis's default is
    # finer).
    controls = {"sample_rate": 2.5, **controls}
    tau = controls.get("wavelet_duration", 4.0) * dt
    original = dict(controls)
    original["t_start"] = controls.get("t_start", 0.0) + 0.5 * (tau - dt)
    want = green_functions(
        **model,
        source_depth=source_depth,
        receiver_depth=receiver_depth,
        distances=distances,
        dt=dt,
        n=n,
        **original,
    )
    got = qseis_arrays(
        list(model.values()),
        source_depths=[source_depth],
        receiver_depths=[receiver_depth],
        distances=distances,
        sampling_rate=1.0 / dt,
        duration=dt * (n - 1),
        components=list(BASIS),
        layers=False,
        legacy=True,
        **controls,
    )
    t_reduce = controls.get("t_reduce", 0.0)
    want_t0 = controls.get("t_start", 0.0) + (
        np.asarray(distances) / t_reduce if t_reduce else 0.0
    )
    np.testing.assert_allclose(got["t0"][0, 0], want_t0, rtol=1e-12)
    for i, name in enumerate(BASIS):
        ours = got["data"][0, 0, :, i, :]
        theirs = want["data"][name]
        peak = np.abs(theirs).max(axis=1, keepdims=True)
        assert np.all(peak > 0), name
        err = np.abs(ours - theirs) / peak
        assert err.max() < QSEIS_TOLERANCE, (name, float(err.max()))


@requires_reference("qseis")
@pytest.mark.parametrize("case", list(CASES))
def test_qseis_layered_models(case):
    model, zs, zr, distances, controls = CASES[case]
    compare(MODELS[model], zs, zr, distances, 0.05, 512, controls)


def _example_model():
    """The model of QSEIS's bundled example (``qs6inp.dat``) as nodes."""
    lines = (VENDOR / "doc" / "examples" / "qs6inp.dat").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if "|int: no_model_lines;" in line)
    count = int(lines[start].split("|")[0])
    rows = [
        line.split()
        for line in lines[start + 1 :]
        if line.strip() and not line.lstrip().startswith("#")
    ][:count]
    values = np.array([[float(v) for v in row[1:7]] for row in rows])
    scale = (1e3, 1e3, 1e3, 1e3, 1.0, 1.0)
    names = ("depth", "vp", "vs", "density", "qp", "qs")
    return {
        n: values[:, j] * s for j, (n, s) in enumerate(zip(names, scale, strict=True))
    }


@requires_reference("qseis")
def test_qseis_bundled_example():
    """QSEIS's example: a global model with gradients and a fluid core, at
    60° and 90° with the flat-earth transformation, its slowness reduction
    and integration controls (fewer samples and distances, for time)."""
    degree = 6.371e6 * np.pi / 180.0
    model = _example_model()
    assert len(model["depth"]) == 68
    controls = dict(
        t_start=180.0,
        t_reduce=degree / 6.5,
        sw_algorithm=2,
        sample_rate=1.0,
        supp_factor=0.01,
        sw_flat_earth_transform=True,
        vp_res=0.0025,
        vs_res=0.0025,
        ro_res=0.05,
    )
    compare(model, 1000.0, 0.0, [60.0 * degree, 90.0 * degree], 2.0, 160, controls)
