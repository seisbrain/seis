"""
`seis.source.satsi` against pySATSI 0.2.6, which runs in an environment of its
own (``SEIS_PYSATSI_PYTHON``, ``tests/satsi/satsi_helpers.py``).

Where nothing is random, the numbers agree. pySATSI solves the normal
equations by LSMR, whose stopping tolerances (1e-6) leave its tensors up to
about 1e-6 off the least-squares solution, times their condition number (3 to
10 here); seis solves them directly. So tensors and ``phi`` are compared to
1e-5 and angles to 1e-3 degrees, but ``phi`` near 0 or 1, where two axes turn
freely, is not used.

The bootstrap draws from another generator, so pySATSI's averages and
uncertainties are compared as one more draw of seis's: they must lie within
four standard deviations of the results for `N_SEEDS` seeds, about their mean.

``crates/seis-satsi/PORTING.md`` lists what differs by design.
"""

from __future__ import annotations

import numpy as np
import pytest
from satsi_helpers import (
    apart,
    directions,
    field,
    labels,
    mechanisms,
    pysatsi,
    random_axes,
    tables,
)
from shared import PYSATSI, requires_reference

import seis.source.satsi as satsi

pytestmark = requires_reference(PYSATSI)

N_BOOTSTRAP = 500
N_SEEDS = 30
KEYS = ("strike", "dip", "rake")


def groups():
    """Mechanisms of several stresses, some given by the auxiliary plane."""
    rng = np.random.default_rng(11)
    for phi, n, noise in [(0.2, 12, 5.0), (0.5, 40, 10.0), (0.7, 100, 15.0)]:
        for min_instability in (0.0, 0.8):
            axes = random_axes(rng)
            *planes, _ = mechanisms(
                rng,
                axes,
                phi,
                n,
                noise=noise,
                swap=0.4,
                min_instability=min_instability,
            )
            yield dict(zip(KEYS, planes, strict=True))


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    return list(groups())


def both(cases, ours: dict, theirs: dict):
    """seis's and pySATSI's results on ``cases`` with their parameters."""
    others = pysatsi([case | theirs for case in cases])
    for case, other in zip(cases, others, strict=True):
        yield satsi.stress_tensor_arrays(*case.values(), **ours), other


def axes_apart(ours: dict, other: dict, prefix: str, rows=slice(None)) -> np.ndarray:
    """The angles (degrees) between S1, S2 and S3 of the two."""
    return np.array(
        [
            apart(
                directions(ours[f"s{k}_azimuth"], ours[f"s{k}_plunge"]),
                directions(other[f"{prefix}_az{k}"], other[f"{prefix}_pl{k}"])[rows],
            )
            for k in (1, 2, 3)
        ]
    )


def test_the_mechanisms_as_given(cases):
    """One sample, on the planes given: tensor, axes, phi, SHmax, misfits."""
    for ours, other in both(cases, dict(n_bootstrap=0), dict(nboot=1)):
        # pySATSI's x is east, y north and z up
        names = ("st22", "st11", "st00", "st12", "st02", "st01")
        tensor = np.array([other[f"samples_{k}"][0] for k in names])
        tensor[[3, 5]] *= -1  # (t is south)
        np.testing.assert_allclose(ours["tensor"], tensor, atol=1e-5)
        assert ours["phi"] == pytest.approx(other["samples_phi"][0], abs=1e-5)
        assert axes_apart(ours, other, "samples", 0).max() < 1e-3
        shmax = other["mean_shmax"][0]
        assert abs((ours["shmax_azimuth"] - shmax + 90) % 180 - 90) < 1e-3
        misfit = ours["planes"]["misfit_angle"]
        np.testing.assert_allclose(misfit, other["misfit_angle"], atol=1e-3)


@pytest.mark.parametrize("weight", [0.0, 0.5, 0.9])
def test_one_update_of_the_probabilities(cases, weight):
    """The instability of both planes and the probabilities after one update
    from the same stress."""
    ours = dict(n_bootstrap=0, max_iterations=1, instability_weight=weight)
    theirs = dict(nboot=1, niterations=1, instability_weight=weight)
    for out, other in both(cases, ours, theirs):
        first = out["planes"]["fault_plane"] == 1
        p = out["planes"]["probability"]
        p = np.where(first, p, 1 - p)
        np.testing.assert_allclose(100 * p, other["fault_probability"], atol=1e-2)


def statistics(samples: dict, azimuth: str, plunge: str) -> tuple:
    """The mean axes of the samples, and the uncertainties of the axes with
    the mean and the standard deviation of phi."""
    axes, numbers = [], []
    for k in (1, 2, 3):
        v = directions(samples[azimuth % k], samples[plunge % k])
        axes.append(np.linalg.eigh(v.T @ v)[1][:, -1])
        rank = int((len(v) - 1) * 0.05)
        numbers.append(np.sort(apart(v, axes[-1]))[::-1][rank])
    phi = samples["phi"]
    return np.array(axes), np.array([*numbers, phi.mean(), phi.std()])


@pytest.mark.parametrize("max_iterations", [0, 3])
def test_the_bootstrap(cases, max_iterations):
    """The averages and the uncertainties over the samples. pySATSI takes the
    stress of the probabilities before its last update, so its ``k + 1``
    iterations give the stress of seis's ``k``, here before either stops."""
    ours = dict(n_bootstrap=N_BOOTSTRAP - 1)
    theirs = dict(nboot=N_BOOTSTRAP, convergence_threshold=0.0)
    theirs["niterations"] = max_iterations + 1 if max_iterations else 0
    for case, other in zip(cases, pysatsi([c | theirs for c in cases]), strict=True):
        outs = [
            satsi.stress_tensor_arrays(
                *case.values(), **ours, max_iterations=max_iterations, seed=seed
            )
            for seed in range(N_SEEDS)
        ]
        names = "s%d_azimuth", "s%d_plunge"
        draws = [statistics(out["samples"], *names) for out in outs]
        samples = {k.removeprefix("samples_"): v for k, v in other.items()}
        axes, numbers = statistics(samples, "az%d", "pl%d")
        # seis's own averages are these statistics
        first = outs[0]
        stated = [first[f"s{k}_uncertainty"] for k in (1, 2, 3)]
        np.testing.assert_allclose([*stated, first["phi"]], draws[0][1][:4], atol=1e-5)

        mean, scatter = (f([d[1] for d in draws], axis=0) for f in (np.mean, np.std))
        assert (np.abs(numbers - mean) < 4 * scatter).all()
        for k in range(3):
            v = np.array([d[0][k] for d in draws])
            centre = np.linalg.eigh(v.T @ v)[1][:, -1]
            assert apart(axes[k], centre) < 4 * np.sqrt(np.mean(apart(v, centre) ** 2))
        # pySATSI's own uncertainty of phi is that of the mean
        assert other["mean_uncert_phi"][0] < 0.15 * first["phi_uncertainty"]


def test_shmax():
    """The averages of SHmax agree, but for one near 135 degrees: pySATSI
    gives directions from -45 to 135 and averages those on both sides of the
    cut, which are nearly opposite, as if they were far apart."""
    rng = np.random.default_rng(3)
    *planes, _ = mechanisms(rng, random_axes(rng), 0.5, 40, noise=10.0)
    parameters = dict(n_bootstrap=N_BOOTSTRAP - 1), dict(nboot=N_BOOTSTRAP)
    away = []
    for azimuth in (45.0, 135.0):
        # turned about the vertical until SHmax is there
        shmax = satsi.stress_tensor_arrays(*planes)["shmax_azimuth"]
        planes[0] = (planes[0] + azimuth - shmax) % 360
        ((out, other),) = both([dict(zip(KEYS, planes, strict=True))], *parameters)
        assert out["shmax_azimuth"] == pytest.approx(azimuth, abs=0.5)
        difference = other["mean_shmax"][0] - out["shmax_azimuth"]
        away.append(abs((difference + 90) % 180 - 90))
    # four standard errors of the difference of two means of 500 samples
    assert away[0] < 0.13 * out["shmax_uncertainty"]
    assert away[1] > 20


@pytest.mark.parametrize("e", [0.4, 1.0, 2.5])
def test_a_damped_field(e):
    """Five cells one beside the other, the one in the middle empty, on the
    planes given (pySATSI numbers empty cells last). Its ``damp_param`` enters
    by its fourth power. With seis's differences between neighbours, its
    equations have the same solution. With its own, which leave out an element
    of the diagonal, S1 is within 5 degrees here."""
    _, planes, cell = field([12, 20, 5, 30, 0], 20)
    pairs = [(0, 1), (1, 4), (4, 2), (2, 3)]
    job = dict(zip(KEYS, planes, strict=True)) | dict(cell=cell, pairs=pairs)
    (other,) = pysatsi([job | dict(damp_param=e)])
    ours, _, _ = satsi.stress_field(
        tables(*planes),
        groups=labels(cell),
        neighbors=pairs,
        damping=e**4,
        n_bootstrap=0,
    )
    tensors = ours.filter(like="tensor_").to_numpy()
    axes = {}
    for name, elements in other.items():
        xx, xy, xz, yy, yz, zz = elements[:4].T
        theirs = np.stack([zz, yy, xx, -yz, xz, -xy], axis=1)
        if name == "frobenius":
            np.testing.assert_allclose(tensors, theirs, atol=1e-9)
        full = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        axes[name] = np.linalg.eigh(np.moveaxis(full, -1, 0))[1][..., 0]
    assert 0.01 < apart(axes["own"], axes["frobenius"]).max() < 5
