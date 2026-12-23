"""How often the stated 95 % uncertainties hold the truth, over many groups
of mechanisms of random stresses: the numbers of the About note."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from satsi_helpers import (
    apart,
    chain,
    directions,
    field,
    labels,
    mechanisms,
    random_axes,
    tables,
    turned,
)

import seis.source.satsi as satsi
from seis.warnings import IllConditionedWarning


def azimuth_apart(a, b):
    return np.abs((a - b + 90) % 180 - 90)


def shmax(axes, phi):
    """Lund & Townend's (2007) equation 11."""
    (n1, e1, _), (n2, e2, _) = axes[:2]
    y = 2 * (n1 * e1 + phi * n2 * e2)
    x = n1**2 - e1**2 + phi * (n2**2 - e2**2)
    return np.degrees(np.arctan2(y, x)) / 2


def study(n_groups, n, *, known, scatter=None, seed=0, phi=(0.1, 0.9), **kwargs):
    """
    For ``n_groups`` groups of ``n`` mechanisms, one row each: the errors of
    S1, S2, S3, SHmax and phi, their uncertainties, the condition number
    and the error of phi with its sign. The
    faults are ``known``, or given by either plane. With ``scatter``, they
    are turned at random by that many degrees from one plane.
    """
    rng = np.random.default_rng(seed)
    options = {k: kwargs.pop(k) for k in ("noise", "min_instability") if k in kwargs}
    rows = []
    for _ in range(n_groups):
        axes, shape = random_axes(rng), rng.uniform(*phi)
        if scatter is not None:
            normal = rng.normal(size=3)
            spread = np.radians(rng.uniform(*scatter)) * rng.normal(size=(n, 3))
            normals = normal / np.linalg.norm(normal) + spread
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            options["normals"] = normals
        *planes, _ = mechanisms(
            rng, axes, shape, n, swap=0.0 if known else 0.5, **options
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IllConditionedWarning)
            out = satsi.stress_tensor_arrays(
                *planes,
                fault_plane_probability=1.0 if known else 0.5,
                **{"n_bootstrap": 300} | kwargs,
            )
        names = ("s1", "s2", "s3")
        found = np.array(
            [directions(out[f"{k}_azimuth"], out[f"{k}_plunge"]) for k in names]
        )
        rows.append(
            [
                *apart(found, axes),
                azimuth_apart(out["shmax_azimuth"], shmax(axes, shape)),
                abs(out["phi"] - shape),
                *(out[f"{k}_uncertainty"] for k in (*names, "shmax", "phi")),
                out["condition_number"],
                out["phi"] - shape,
            ]
        )
    rows = np.array(rows)
    return rows[:, :5], rows[:, 5:10], rows[:, 10], rows[:, 11]


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("n", [20, 100])
def test_the_axes_are_within_their_uncertainty(known, n):
    """95 % cones hold S1, S2, S3 and SHmax in at least 86 % of 150 groups
    on random planes, with 10 degrees of noise (a true 95 % gives fewer than
    86 % once in 10^5)."""
    errors, stated, _, _ = study(150, n, known=known, noise=10.0)
    assert ((errors <= stated)[:, :4].mean(axis=0) >= 0.86).all()


def test_phi_is_drawn_towards_the_middle():
    """The inversion takes the shear traction to be equal on all faults,
    which draws phi towards 0.5 by up to 0.1: its interval holds the
    scatter, not this."""
    low = study(60, 100, known=True, noise=5.0, phi=(0.1, 0.1))[3]
    high = study(60, 100, known=True, noise=5.0, phi=(0.9, 0.9))[3]
    assert 0.03 < low.mean() < 0.12 and -0.12 < high.mean() < -0.03


def test_the_warning_marks_uncertainties_that_are_too_small():
    """Faults scattered about one plane: above `MAX_CONDITION_NUMBER` the
    cones miss S1 or S3 in most groups, well below it they hold both."""
    errors, stated, condition, _ = study(
        300, 40, known=False, noise=5.0, scatter=(0.0, 50.0)
    )
    held = (errors <= stated)[:, [0, 2]].all(axis=1)
    alike = condition > satsi.MAX_CONDITION_NUMBER
    assert alike.sum() > 30
    assert held[alike].mean() < 0.3
    assert held[condition < 1.4].mean() > 0.6


def warned(planes, group=None) -> bool:
    """Whether a warning says that all faults have about one direction: of one
    group, or of a row of groups."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if group is None:
            satsi.stress_tensor_arrays(*planes, n_bootstrap=0)
        else:
            row = dict(groups=labels(group), neighbors=chain(8), n_bootstrap=0)
            satsi.stress_field(tables(*planes), **row)
    return any("faults have about one direction" in str(w.message) for w in caught)


@pytest.mark.parametrize("n_groups", [1, 8])
def test_faults_of_one_direction_warn(n_groups):
    """Faults within 5 degrees of one direction nearly always do, also where
    the stress turns from group to group and their slips with it. Random ones
    and those close to failure hardly ever do."""
    rng = np.random.default_rng(4)

    def share(scatter, min_instability=0.0):
        count = 0
        for _ in range(60):
            normals = None
            if scatter is not None:
                normal = rng.normal(size=3)
                normals = normal / np.linalg.norm(normal)
                normals = normals + np.radians(scatter) * rng.normal(size=(20, 3))
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            axes, parts = random_axes(rng), []
            for g in range(n_groups):
                options = dict(normals=normals, min_instability=min_instability)
                stress = turned(axes, 10 * g)
                *planes, _ = mechanisms(
                    rng, stress, 0.5, 20, noise=10.0, swap=0.5, **options
                )
                parts.append(planes)
            planes = [np.concatenate(p) for p in zip(*parts, strict=True)]
            group = None if n_groups == 1 else np.repeat(np.arange(n_groups), 20)
            count += warned(planes, group)
        return count / 60

    assert share(0.0) >= 0.95 and share(5.0) >= 0.95
    assert share(None) <= 0.05 and share(None, 0.8) <= 0.05


def test_the_spread_of_the_planes():
    """Rows of six groups with the same stress. Faults that scatter by 15 degrees
    about one direction give no warning, but a small ``plane_spread``, and a wrong
    S1; those of any direction a large one, and the right S1."""
    rng = np.random.default_rng(8)

    def rows(scatter):
        for _ in range(20):
            axes, normals = random_axes(rng), None
            if scatter is not None:
                normals = np.radians(scatter) * rng.normal(size=(180, 3))
                normals += directions(*rng.uniform(0, 90, 2))
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            *planes, _ = mechanisms(
                rng, axes, 0.5, 180, noise=8.0, swap=0.5, normals=normals
            )
            catalog, group = tables(*planes), np.repeat(np.arange(6), 30)
            with warnings.catch_warnings():
                warnings.simplefilter("error", IllConditionedWarning)
                field, _, _ = satsi.stress_field(
                    catalog, groups=labels(group), neighbors=chain(6), n_bootstrap=0
                )
                whole, _ = satsi.stress_tensor(catalog, n_bootstrap=0)
            s1 = directions(field["s1_azimuth"], field["s1_plunge"])
            errors = apart(s1, axes[0])
            yield whole["plane_spread"], field["plane_spread"].median(), errors.mean()

    whole, cells, error = np.array(list(rows(15.0))).T
    assert (whole < 26).all() and (cells < 26).all() and np.median(error) > 12
    whole, cells, error = np.array(list(rows(None))).T
    assert (whole > 30).all() and (cells > 27).all() and np.median(error) < 6


@pytest.mark.parametrize("known", [True, False])
def test_faults_that_suit_the_stress_do_not_warn(known):
    """Faults close to failure form two families in most stresses. They are
    less varied than random ones, yet the cones hold."""
    errors, stated, condition, _ = study(
        150, 40, known=known, noise=5.0, min_instability=0.9
    )
    assert ((errors <= stated)[:, :3].mean(axis=0) >= 0.86).all()
    assert (condition > satsi.MAX_CONDITION_NUMBER).mean() < 0.1


@pytest.mark.parametrize(("size", "turn"), [(4, 0), (5, 10), (20, 10), (20, 30)])
def test_the_cones_of_a_field(size, turn):
    """Eight cells in a row, whose stress turns from one to the next: the 95 %
    cones hold S1, S2 and S3 in at least 90 % of the cells of 25 rows, also
    where the damping draws the stress away from the truth."""
    held = []
    for seed in range(25):
        truth, planes, group = field([size] * 8, turn, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IllConditionedWarning)
            stress, _, _ = satsi.stress_field(
                tables(*planes),
                groups=labels(group),
                neighbors=chain(8),
                n_bootstrap=300,
            )
        for k in range(3):
            name = f"s{k + 1}"
            found = directions(stress[f"{name}_azimuth"], stress[f"{name}_plunge"])
            held.append(apart(found, truth[:, k]) <= stress[f"{name}_uncertainty"])
    assert np.mean(held) >= 0.9
