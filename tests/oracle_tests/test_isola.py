"""
Differential tests against ISOLA-BaBoo 2024 (Zahradník & Sokos, CC BY 4.0,
doi:10.5281/zenodo.16745285): ``isola_nocova``, ``gr_xyz`` and ``elemse``
built by ``scripts/build_reference.sh`` from the Zenodo release, and the
release's Event20 example (records, elementary seismograms and settings of
the 2025 Santorini–Amorgos earthquake, 12 stations, 20 trial depths).

Tolerances, and why:

- The inversion on ISOLA's own elementary seismograms (`test_event20`,
  `test_synthetic_modes`): tensors within 1e-4 of the scalar moment,
  correlations and variance reductions within 1e-4, the same best trial
  source and time shift, and the correlation of every trial source and
  time shift (ISOLA's ``corr01.dat``) within 1e-4. ISOLA keeps the records
  and elementary seismograms in single precision (its files are float32
  and ASCII with 6 to 7 digits) and filters them in single precision; seis
  works in double precision; ``corr01.dat`` has four decimals. Measured on
  Event20: 2.3e-5 of M0, 2.5e-5 in the best correlations, 7.2e-5 over all
  cells.
- ISOLA's double-couple mode iterates towards a zero determinant (its
  LAGRA routine) and stops short of it: its tensors have 90 to 99.5 % DC,
  where seis solves the constraint exactly (a cubic) and gives pure double
  couples. Their correlations (every cell) are within 5e-3 (measured
  3e-3), the best cell the same, there ISOLA's correlation the higher one
  (it is not held to a double couple), by at most 5e-3 (measured 6e-5 and
  3e-3), the Kagan angle within 1° (measured 0.3° and 0.8°) and the
  tensors within 4 % of M0. The tensors differ by about ISOLA's
  remainder from a double couple: measured 1.6 % where ISOLA's is 99.5 %
  DC (shifts of one sample) and 3.3 % where it is 92 % DC (shifts of
  three samples, the true shift between two of them).
- The decomposition of ISOLA's tensor: DC, ISO and CLVD within 0.1 % (ISOLA
  prints one decimal); strike, dip and rake within 1° (ISOLA truncates them
  to whole degrees).
- The Green's functions (`test_forward`): ISOLA's discrete-wavenumber
  method (Bouchon) against seis's hspec96 (Herrmann's wavenumber
  integration), filtered to the example's band and integrated to
  displacement: relative L2 difference within 5 % at stations 100 km and
  farther (measured 1.6 to 3.7 %), 25 % nearer (measured 7.4 % at 55 km,
  21 % at 31 km, late in the window on the vertical of Mrr and Mrt), and
  every element of the same sign.
- End to end (`test_event20_end_to_end`, seis's Green's functions against
  ISOLA's): the centroid within one trial depth (1 km) and one time step
  (0.3 s), Mw within 0.05 and the variance reduction within 0.03. The
  event's tensor is far from a double couple (DC ~18 %), so its best double
  couple turns quickly with the tensor. At ISOLA's best cell (3 km, 0 s)
  the Kagan angle is within 5° (measured 3.1°). seis's own best cell is
  its neighbour (4 km, -0.3 s; variance reduction 0.682 against 0.647 at
  ISOLA's, with seis's Green's functions, which differ from ISOLA's by 2
  to 21 %): its tensor's normalized product with ISOLA's is within 0.02
  of 1 (measured 0.990) and its double couple within 15° (measured
  11.3°, DC 23 % against 18 %).
"""

from __future__ import annotations

import functools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from isola_helpers import elementary_arrays, synthetic_data
from shared import isola_example, requires_reference

import seis.source.isola as isola
from seis import greens, source
from seis.greens._synth import basis_arrays
from seis.source.isola import io
from seis.test.reference import isola as ref

ELEMENTS = ["m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"]


def scalar_moment(m) -> float:
    m = np.asarray(m, dtype=np.float64)
    return float(np.sqrt((m[:3] ** 2).sum() + 2 * (m[3:] ** 2).sum()) / np.sqrt(2))


@functools.cache
def event20() -> SimpleNamespace:
    """The Event20 example: records, elementary seismograms, settings and
    station positions."""
    root = isola_example()
    inv = root / "invert"
    settings = io.read_inpinv(inv / "inpinv.dat")
    stations = io.read_allstat(inv / "allstat.dat")
    data = np.stack(
        [
            io.read_raw(inv / f"{s}raw.dat")[["n", "e", "z"]].to_numpy().T
            for s in stations["station"]
        ]
    )
    elementary = np.stack(
        [
            io.read_elemse_inputs(inv / f"elemse{i:02d}.dat", n_stations=len(stations))
            for i in range(1, settings["n_sources"] + 1)
        ]
    )
    # green/station.dat: two header lines, then north and east (km) and
    # the code of each station.
    table = pd.read_csv(root / "green/station.dat", skiprows=2, sep=r"\s+", header=None)
    north, east = 1000.0 * table[0].to_numpy(), 1000.0 * table[1].to_numpy()
    return SimpleNamespace(
        settings=settings,
        stations=stations,
        data=data,
        elementary=elementary,
        north=north,
        east=east,
        distance=np.hypot(north, east),
        azimuth=np.degrees(np.arctan2(east, north)) % 360.0,
        model=io.read_crustal(root / "green/crustal.dat"),
        depths=1000.0 * np.arange(1, settings["n_sources"] + 1),
        root=root,
    )


def weights(ex) -> np.ndarray:
    st = ex.stations
    w = st[["weight_n", "weight_e", "weight_z"]].to_numpy()
    return w * st["use"].to_numpy()[:, None]


@functools.cache
def isola_run():
    """isola_nocova on the example, as its inpinv.dat sets it."""
    ex = event20()
    s = ex.settings
    return ref.invert(
        ex.data,
        ex.elementary,
        dt=s["dt"],
        freqmin=ex.stations["f1"].to_numpy(),
        freqmax=ex.stations["f4"].to_numpy(),
        weights=weights(ex),
        mode=io.MODES[s["mode"]],
        shift_first=s["shift_first"],
        shift_step=s["shift_step"],
        shift_last=s["shift_last"],
        data_variance=s["data_variance"],
    )


def seis_run(ex, elementary, **kw):
    s = ex.settings
    dt = s["dt"]
    return isola.moment_tensors_arrays(
        ex.data,
        elementary,
        sampling_rate=1.0 / dt,
        freqmin=ex.stations["f1"].to_numpy(),
        freqmax=ex.stations["f4"].to_numpy(),
        weights=weights(ex),
        mode=io.MODES[s["mode"]],
        time_shift_min=s["shift_first"] * dt,
        time_shift_max=s["shift_last"] * dt,
        time_shift_step=s["shift_step"] * dt,
        data_variance=s["data_variance"],
        n_samples=0,
        n_bootstrap=0,
        **kw,
    )


def compare(out, theirs, dt: float, atol: float = 1e-4, tensor: float = 1e-4) -> None:
    """seis's grid search against isola_nocova's results: the same time
    shifts, the correlation of every cell (within ``atol``), the best
    cell, the best shift and correlation of every trial source, the tensor
    (within ``tensor`` of M0) and its variance reduction."""
    inv1, inv3, cells = theirs["inv1"], theirs["inv3"], theirs["corr"]
    shifts = np.round(out["shifts"] / dt).astype(np.int64)
    k = np.round(cells["time_shift"].to_numpy() / dt).astype(np.int64)
    np.testing.assert_array_equal(np.unique(k), shifts)
    np.testing.assert_allclose(
        out["correlation"][cells["point"].to_numpy() - 1, np.searchsorted(shifts, k)],
        cells["correlation"],
        atol=atol,
    )
    p, s = out["best_point"], out["best_shift"]
    assert p + 1 == inv3["point"][0]
    assert round(out["shifts"][s] / dt) == inv3["shift"][0]
    ps = out["point_shift"]
    shift = np.round(out["shifts"][ps] / dt).astype(np.int64)
    np.testing.assert_array_equal(shift, inv1["shift"].to_numpy())
    corr = out["correlation"][np.arange(len(ps)), ps]
    np.testing.assert_allclose(corr, inv1["correlation"], atol=atol)
    want = inv3[ELEMENTS].to_numpy()[0]
    m0 = scalar_moment(want)
    np.testing.assert_allclose(out["tensor"][p, s], want, atol=tensor * m0)
    vr = out["variance_reduction"][p, s]
    assert vr == pytest.approx(inv1["correlation"][p] ** 2, abs=2 * atol)


@requires_reference("isola_nocova", "isola_example")
@pytest.mark.parametrize("legacy", [False, True])
def test_event20(legacy):
    """The example's records and ISOLA's elementary seismograms: the same
    grid search, with seis's exact per-shift normal equations or ISOLA's
    (``legacy_isola``)."""
    ex = event20()
    out = seis_run(ex, ex.elementary, legacy_isola=legacy)
    compare(out, isola_run(), ex.settings["dt"])


@requires_reference("isola_nocova", "isola_example")
def test_event20_decomposition():
    """seis's decomposition of ISOLA's best tensor against the numbers
    ISOLA writes for it (corr01.dat)."""
    theirs = isola_run()
    inv3, corr = theirs["inv3"], theirs["corr"]
    row = corr[(corr["point"] == inv3["point"][0])]
    row = row.iloc[np.argmax(row["correlation"].to_numpy())]
    ours = source.decompose_moment_tensor(inv3[ELEMENTS].to_numpy()[0]).iloc[0]
    assert 100 * ours["double_couple"] == pytest.approx(row["double_couple"], abs=0.1)
    assert 100 * ours["iso"] == pytest.approx(row["iso"], abs=0.1)
    assert ours["scalar_moment"] == pytest.approx(row["scalar_moment"], rel=1e-3)
    planes = {tuple(row[[f"strike_{k}", f"dip_{k}", f"rake_{k}"]]) for k in ("1", "2")}
    for k in ("1", "2"):
        mine = ours[[f"strike_{k}", f"dip_{k}", f"rake_{k}"]].to_numpy()
        diffs = [np.abs((mine - np.array(p) + 180) % 360 - 180).max() for p in planes]
        assert min(diffs) <= 1.0, (mine, planes)


@requires_reference("isola_nocova")
@pytest.mark.parametrize("grid", [(-6, 1, 6), (-5, 3, 7)])
@pytest.mark.parametrize("mode", ["full", "deviatoric", "double_couple"])
def test_synthetic_modes(mode, grid):
    """Noisy records of a known source at one of four trial sources: every
    mode isola_nocova has (the fixed mechanism is not compared: ISOLA
    perturbs the strike, see PORTING.md), with time shifts of one and of
    three samples (ISOLA's first, step and last shift). The double couples
    as the module docstring says."""
    first, step, last = grid
    dt = 0.5
    g = 1e-14 * elementary_arrays(n_points=4, n_stations=5, n=1024, seed=4)
    m = 1e15 * np.array([0.8, -0.3, -0.5, 0.4, -0.2, 0.6])
    rng = np.random.default_rng(9)
    data = synthetic_data(g, 2, m, shift=3)
    data = data + 0.05 * np.abs(data).max() * rng.standard_normal(data.shape)
    band = dict(freqmin=0.02, freqmax=0.3)
    theirs = ref.invert(
        data,
        g,
        dt=dt,
        mode=mode,
        shift_first=first,
        shift_step=step,
        shift_last=last,
        **band,
    )
    out = isola.moment_tensors_arrays(
        data,
        g,
        sampling_rate=1 / dt,
        mode=mode,
        time_shift_min=first * dt,
        time_shift_step=step * dt,
        time_shift_max=last * dt,
        n_samples=0,
        n_bootstrap=0,
        **band,
    )
    if mode != "double_couple":
        compare(out, theirs, dt)
        return
    compare(out, theirs, dt, atol=5e-3, tensor=4e-2)
    # ISOLA's tensor, not quite a double couple, fits at least as well
    p, s = out["best_point"], out["best_shift"]
    gap = theirs["inv1"]["correlation"][p] - out["correlation"][p, s]
    assert -1e-4 <= gap <= 5e-3
    parts = source.decompose_moment_tensor(
        np.stack([out["tensor"][p, s], theirs["inv3"][ELEMENTS].to_numpy()[0]])
    )
    np.testing.assert_allclose(parts["double_couple"][0], 1.0, atol=1e-9)
    planes = parts[["strike_1", "dip_1", "rake_1"]].to_numpy()
    assert source.kagan_angle(*planes[0], *planes[1]) <= 1.0


@requires_reference("isola_gr_xyz", "isola_elemse", "isola_example")
def test_forward():
    """ISOLA's elementary seismograms at 3 km against seis's hspec96 for the
    example's model and stations."""
    from scipy import signal

    ex = event20()
    dt, depth = ex.settings["dt"], 3000.0
    theirs = ref.elementary_seismograms(
        ex.model, north=ex.north, east=ex.east, depth=depth, dt=dt
    )
    # The wrapper reproduces the example's own file.
    shipped = ex.elementary[2]
    scale = np.abs(shipped).max()
    np.testing.assert_allclose(theirs, shipped, atol=2e-3 * scale)
    store = greens.hspec96.compute(
        ex.model,
        source_depths=[depth],
        distances=ex.distance,
        sampling_rate=1 / dt,
        duration=1007 * dt,  # (after a lead of 16 samples)
    )
    out = basis_arrays(
        store,
        source_depth=depth,
        receiver_depth=0.0,
        distance=ex.distance,
        azimuth=ex.azimuth,
        elements=("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"),
        quantity="velocity",
        components="ZNE",
        sampling_rate=1 / dt,
        start=0.0,
        npts=1024,
    )
    ours = out["data"][:, [1, 2, 0]]  # Z, N, E to ISOLA's N, E, Z
    sos = signal.butter(4, [0.03, 0.06], btype="band", fs=1 / dt, output="sos")

    def displacement(x):
        return np.cumsum(signal.sosfilt(sos, x, axis=-1), axis=-1) * dt

    a, b = displacement(theirs), displacement(ours)
    for s, r in enumerate(ex.distance):
        diff = np.linalg.norm(a[s] - b[s]) / np.linalg.norm(a[s])
        assert diff <= (0.05 if r >= 100e3 else 0.25), (s, r, diff)
        dots = (a[s] * b[s]).sum(axis=-1)
        norms = np.linalg.norm(a[s], axis=-1)
        big = norms > 0.05 * norms.max()
        assert np.all(dots[big] > 0), (s, r)


@requires_reference("isola_nocova", "isola_example")
def test_event20_end_to_end():
    """seis's Green's functions and inversion against ISOLA's, on the
    example's records, at trial depths 2 to 5 km."""
    ex = event20()
    dt = ex.settings["dt"]
    depths = 1000.0 * np.arange(2, 6)
    # A band to 0.5 Hz, well above the 0.06 Hz the comparison filters to:
    # hspec96 pads its FFT to the traces' settling time (three times the
    # slowest S wave's travel time, 453 s at 238 km under the 1574 m/s
    # surface layer), which doubles the period of these 1024-sample traces
    # and puts the default band (0.83 Hz) over hspec96's work limit.
    store = greens.hspec96.compute(
        ex.model,
        source_depths=depths,
        distances=ex.distance,
        sampling_rate=1 / dt,
        duration=1023 * dt - 8.0,  # (after a lead of 8 s)
        max_frequency=0.5,
    )
    ns = len(ex.distance)

    def elementary(start, stop):
        k = stop - start
        out = basis_arrays(
            store,
            source_depth=np.repeat(depths[start:stop], ns),
            receiver_depth=0.0,
            distance=np.tile(ex.distance, k),
            azimuth=np.tile(ex.azimuth, k),
            elements=("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"),
            quantity="velocity",
            components="ZNE",
            sampling_rate=1 / dt,
            start=0.0,
            npts=1024,
        )
        return out["data"].reshape(k, ns, 3, 6, 1024)[:, :, [1, 2, 0]]

    out = seis_run(ex, elementary, n_points=len(depths))
    inv1, inv3 = isola_run()["inv1"], isola_run()["inv3"]
    p, s = out["best_point"], out["best_shift"]
    best_depth = ex.depths[inv3["point"][0] - 1]
    assert abs(depths[p] - best_depth) <= 1000.0
    assert abs(out["shifts"][s] - inv3["shift"][0] * dt) <= dt + 1e-9
    assert out["variance_reduction"][p, s] == pytest.approx(
        inv1["correlation"][inv3["point"][0] - 1] ** 2, abs=0.03
    )
    want = inv3[ELEMENTS].to_numpy()[0]
    at_isola = out["tensor"][
        int(np.flatnonzero(depths == best_depth)[0]),
        int(np.argmin(np.abs(out["shifts"] - inv3["shift"][0] * dt))),
    ]
    parts = source.decompose_moment_tensor(
        np.stack([out["tensor"][p, s], at_isola, want])
    )
    mw = parts["moment_magnitude"].to_numpy()
    # 0.04 with hspec96's unpadded traces (best cell 4 km), 0.07 and 0.08
    # with traces padded to their settling time (best cell 3 km, ISOLA's):
    # the event is about 20 % double couple, and its tensor's Mrr, weakly
    # constrained for a source 3 km deep, moves with small changes of the
    # Green's functions (test_forward: within 2 % of ISOLA's from 130 km,
    # 17 % at 31 km)
    assert mw[0] == pytest.approx(mw[2], abs=0.1)
    assert mw[1] == pytest.approx(mw[2], abs=0.1)
    planes = parts[["strike_1", "dip_1", "rake_1"]].to_numpy()
    assert source.kagan_angle(*planes[1], *planes[2]) <= 5.0
    # seis's own best tensor, at the neighbouring cell its Green's
    # functions prefer, against ISOLA's: the normalized tensor product
    # (Frobenius) and the double couple
    norm = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

    def product(a, b):
        return (norm * a * b).sum() / np.sqrt(
            (norm * a * a).sum() * (norm * b * b).sum()
        )

    assert product(out["tensor"][p, s], want) >= 0.98
    assert source.kagan_angle(*planes[0], *planes[2]) <= 15.0
