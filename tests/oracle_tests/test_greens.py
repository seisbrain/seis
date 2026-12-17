"""The rewrite against the original QSEIS (``seis.test.reference.qseis``).

Both compute the step-response Green's functions of the same model,
depths and distances; seis with ``legacy_qseis=True``, QSEIS's wavelet at
real frequencies (seis's default evaluates it at the complex frequencies
of the spectra). The original runs with its start time later by half the
wavelet less half a sample: seis centres the wavelet on time zero and
ends the time integration at each sample (zero phase), QSEIS does neither
(see ``crates/seis-qseis/PORTING.md``); the samples are then the same.

Tolerance: 1e-3 of each trace's peak. QSEIS prints four significant
digits (``E12.4``), so each of its values is rounded by up to 5e-4 of
itself (observed below 5e-4 of the peak everywhere). Its Numerical
Recipes Bessel functions (about 1e-8) and FFT differ from seis's by far
less.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from shared import requires_reference

from seis import greens
from seis.test.reference.qseis import BASIS, green_functions

pytestmark = requires_reference("qseis")

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "qseis"
TOLERANCE = 1e-3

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
    "no-surface": ("crust", 5000.0, 0.0, [10000.0], {"filter_surface_effects": 1}),
    "surface-corrected": (
        "crust",
        5000.0,
        0.0,
        [10000.0],
        {"filter_surface_effects": 2},
    ),
    "transforms": ("crust", 3000.0, 0.0, [8000.0, 16000.0], {"sw_algorithm": 4}),
    "slowness-window": (
        "crust",
        5000.0,
        0.0,
        [10000.0, 20000.0],
        {"slowness_window": (5e-5, 1e-4, 5e-4, 7e-4), "sw_algorithm": 1},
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
        {"flat_earth": True},
    ),
    "strong-damping": (
        "low-velocity",
        4000.0,
        0.0,
        [12000.0],
        {"wavelet_duration_samples": 4.0, "aliasing_suppression": 0.01},
    ),
    "seafloor": ("ocean", 6000.0, 1500.0, [8000.0, 16000.0], {}),
}


def compare(model, source_depth, receiver_depth, distances, dt, n, controls):
    """Run both and assert every basis trace agrees within `TOLERANCE`."""
    # QSEIS's usual wavenumber sampling unless given (seis's default is
    # finer).
    controls = {"wavenumber_sampling": 2.5, **controls}
    tau = controls.get("wavelet_duration_samples", 4.0) * dt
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
    got = greens.qseis.compute_arrays(
        **model,
        source_depths=[source_depth],
        receiver_depths=[receiver_depth],
        distances=distances,
        sampling_rate=1.0 / dt,
        duration=dt * (n - 1),
        components=list(BASIS),
        gradients=True,
        legacy_qseis=True,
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
        assert err.max() < TOLERANCE, (name, float(err.max()))


@pytest.mark.parametrize("case", list(CASES))
def test_layered_models(case):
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


def test_bundled_example():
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
        wavenumber_sampling=1.0,
        aliasing_suppression=0.01,
        flat_earth=True,
        gradient_resolution=(0.0025, 0.0025, 0.05),
    )
    compare(model, 1000.0, 0.0, [60.0 * degree, 90.0 * degree], 2.0, 160, controls)
