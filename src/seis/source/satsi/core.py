"""The stress tensor of a group of focal mechanisms with the SATSI rewrite."""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from seis._seis import satsi as _satsi
from seis.core import _warn
from seis.core._params import Defaults
from seis.source.satsi._catalog import ANGLES, mechanisms
from seis.warnings import IllConditionedWarning

DEFAULTS = Defaults(_satsi.DEFAULTS)
"""
Defaults of the parameters left ``None``, from the Rust binding.

pySATSI's, but for ``n_bootstrap``, which is what its manual recommends.
"""

LIMITS = MappingProxyType(dict(_satsi.LIMITS))
"""
Largest inputs of a call (more are a ValueError): ``max_mechanisms``
mechanisms and ``max_bootstrap`` bootstrap samples.
"""

MAX_CONDITION_NUMBER = 8.0
"""
The ``condition_number`` above which an ``IllConditionedWarning`` says that
the mechanisms are too alike: the stated uncertainties are then too small.
"""

#: The parameters of the binding, which fills their defaults.
_ENGINE_KEYWORDS = tuple(k for k in DEFAULTS if k != "fault_plane_probability")

#: The columns of the ``stress`` table of `stress_tensor()`.
_STRESS_COLUMNS = (
    "n_mechanisms",
    "s1_azimuth",
    "s1_plunge",
    "s1_uncertainty",
    "s2_azimuth",
    "s2_plunge",
    "s2_uncertainty",
    "s3_azimuth",
    "s3_plunge",
    "s3_uncertainty",
    "shmax_azimuth",
    "shmax_uncertainty",
    "phi",
    "phi_uncertainty",
    "confidence_level",
    "misfit_angle",
    "condition_number",
)


def stress_tensor(
    catalog,
    *,
    fault_plane_probability: float | None = None,
    n_bootstrap: int | None = None,
    confidence_level: float | None = None,
    seed: int | None = None,
    n_iterations: int | None = None,
    iteration_weight: float | None = None,
    instability_weight: float | None = None,
    convergence_threshold: float | None = None,
    friction: Sequence[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The stress tensor that best explains the focal mechanisms of a catalog.

    All events are one group, taken to have slipped in the same stress:
    select those of one volume and time first. The stress is the one whose
    shear traction on the fault planes best fits their slip (Michael, 1984).
    Focal mechanisms give the directions of the three principal stresses and
    their relative size, not their absolute size.

    A focal mechanism does not tell which of its two nodal planes is the
    fault. The bootstrap samples therefore take either plane at random
    (Michael, 1987), and the uncertainties include the ambiguity. With
    ``n_iterations`` above 0, the planes closer to failure in the stress
    found so far become more probable (Vavryčuk, 2014).

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Events with focal mechanisms, as `seis.source.hash.focal_mechanisms()`
        returns them. Each event gives its preferred, else first, mechanism.
        Events without nodal planes are left out, with an
        ``EventSkippedWarning``.
    fault_plane_probability : float, default 0.5
        The probability (0 to 1) that the preferred nodal plane of a
        mechanism (plane 1 where it names none) is the fault; 1 if the faults
        are known.
    n_bootstrap : int, default 1000
        Bootstrap samples: as many mechanisms as given, drawn with
        replacement. 0 gives no uncertainties.
    confidence_level : float, default 95
        The percentage of the samples that the uncertainties hold.
    seed : int, default 0
        Seed of the bootstrap samples.
    n_iterations : int, default 0
        Most updates of the probabilities of the planes by their fault
        instability; they usually settle within 10.
    iteration_weight : float, default 0.5
        The share (0 to 1) of the new probability in an update.
    instability_weight : float, default 0.5
        How sharply the instability chooses, from 0 (the probability follows
        the difference between the planes) to 1 (the less stable plane is the
        fault).
    convergence_threshold : float, default 0.01
        The updates stop when the probabilities change by less on average.
    friction : sequence of float, default 0.4, 0.45, ..., 1
        Friction coefficients of the faults (0 to 10); the instability is the
        median over them.

    Returns
    -------
    stress : pandas.DataFrame
        One row: ``n_mechanisms``; ``s1_azimuth``, ``s1_plunge`` and
        ``s1_uncertainty`` of the most compressive principal stress S1, and
        the same for ``s2`` and the least compressive ``s3``;
        ``shmax_azimuth``, the direction (0 to 180) of the largest horizontal
        compression, and ``shmax_uncertainty``; ``phi``, the relative size
        ``(S2 - S3) / (S1 - S3)``, and ``phi_uncertainty``;
        ``confidence_level``; ``misfit_angle``, the mean of the ``planes``;
        and ``condition_number``, that of the equations, which is large where
        the mechanisms are too alike to determine the stress. All angles are
        in degrees. The values are means over the samples. The uncertainty of
        an axis is the angle around it that holds ``confidence_level`` % of
        the samples.
    planes : pandas.DataFrame
        One row per mechanism: ``event_id``, ``focal_mechanism_id``, the
        ``strike``, ``dip`` and ``rake`` of the plane that is more likely the
        fault, ``fault_plane`` (1 or 2, the nodal plane of the catalog), its
        ``probability``, and ``misfit_angle``, the angle between its slip and
        the shear traction of the stress.

    Raises
    ------
    ValueError
        If the mechanisms do not determine a stress tensor (fewer than three
        different ones), or a parameter is out of range.

    Warns
    -----
    IllConditionedWarning
        The mechanisms are too alike for the uncertainties to be right
        (``condition_number`` above `MAX_CONDITION_NUMBER`).

    Examples
    --------
    ```python
    import seis.source.hash as hash
    import seis.source.satsi as satsi

    mechanisms = hash.focal_mechanisms(catalog, inventory, model)
    stress, planes = satsi.stress_tensor(mechanisms)
    ```
    """
    params = DEFAULTS.collect(locals(), _ENGINE_KEYWORDS)
    _satsi.check_params(**params)
    prior = DEFAULTS.value("fault_plane_probability", fault_plane_probability)
    if np.ndim(prior) != 0:
        raise ValueError(
            "fault_plane_probability must be one number; stress_tensor_arrays takes "
            "one per mechanism"
        )
    rows = mechanisms(catalog)
    out = stress_tensor_arrays(
        *(rows[name].to_numpy(dtype=np.float64) for name in ANGLES),
        fault_plane_probability=prior,
        **params,
    )
    chosen = out.pop("planes")
    summary = {k: v for k, v in out.items() if k not in ("tensor", "samples")}
    level = DEFAULTS.value("confidence_level", confidence_level)
    stress = pd.DataFrame(
        {"n_mechanisms": len(rows), "confidence_level": float(level), **summary},
        index=[0],
    )
    first = chosen["fault_plane"] == 1
    given = rows["nodal_plane"].to_numpy()
    chosen["fault_plane"] = np.where(first, given, 3 - given)
    planes = pd.concat(
        [rows[["event_id", "focal_mechanism_id"]], pd.DataFrame(chosen)], axis=1
    )
    return stress[list(_STRESS_COLUMNS)], planes


def stress_tensor_arrays(
    strike,
    dip,
    rake,
    *,
    fault_plane_probability=None,
    n_bootstrap: int | None = None,
    confidence_level: float | None = None,
    seed: int | None = None,
    n_iterations: int | None = None,
    iteration_weight: float | None = None,
    instability_weight: float | None = None,
    convergence_threshold: float | None = None,
    friction: Sequence[float] | None = None,
    _debug_input_addresses: bool = False,
) -> dict[str, Any]:
    """
    The stress tensor of a group of focal mechanisms from arrays.

    As `stress_tensor()`, which describes the method and the parameters not
    listed here, with the tensor itself and every bootstrap sample.

    Parameters
    ----------
    strike, dip, rake : array_like of float
        One nodal plane of each mechanism (degrees, Aki & Richards).
    fault_plane_probability : float or array_like of float, default 0.5
        The probability (0 to 1) that the plane given, not the auxiliary
        plane, is the fault: one for all mechanisms, or one for each.
    n_bootstrap, seed, n_iterations : int
        As in `stress_tensor()`.
    confidence_level, iteration_weight, instability_weight : float
        As in `stress_tensor()`.
    convergence_threshold : float
        As in `stress_tensor()`.
    friction : sequence of float
        As in `stress_tensor()`.

    Returns
    -------
    dict
        The values of the ``stress`` table of `stress_tensor()` as floats
        (but ``n_mechanisms`` and ``confidence_level``), and:

        - ``tensor``: the stress as ``[rr, tt, pp, rt, rp, tp]`` (r up, t
          south, p east, QuakeML's order), tension positive, without its
          trace and scaled to ``S1 - S3 = 1``. The mean of the samples.
        - ``planes``: a dict of arrays, one value per mechanism, as the
          ``planes`` table of `stress_tensor()`; ``fault_plane`` is 1 for the
          plane given and 2 for the auxiliary plane.
        - ``samples``: a dict of arrays, one value per sample: ``tensor``
          (n, 6), ``s1_azimuth``, ``s1_plunge``, ..., ``s3_plunge``,
          ``shmax_azimuth`` and ``phi``. The first sample is the mechanisms
          themselves on their more probable planes, the ``n_bootstrap``
          others are the bootstrap's.

    Raises
    ------
    ValueError
        As `stress_tensor()`, or for a value that is not finite or a dip
        outside 0 to 90.
    """
    params = DEFAULTS.collect(locals(), _ENGINE_KEYWORDS)
    prior = DEFAULTS.value("fault_plane_probability", fault_plane_probability)
    planes = [np.asarray(x, dtype=np.float64) for x in (strike, dip, rake)]
    prior = np.asarray(prior, dtype=np.float64)
    if prior.ndim == 0:
        prior = np.full(planes[0].shape, prior)
    out = _satsi.stress_tensor(
        *planes, prior, _debug_input_addresses=_debug_input_addresses, **params
    )
    if out["condition_number"] > MAX_CONDITION_NUMBER:
        _warn.warn(
            IllConditionedWarning,
            "the mechanisms are too alike, or too few, to determine the stress well "
            f"(condition number {out['condition_number']:.0f}, above "
            f"{MAX_CONDITION_NUMBER:.0f}): it may lie outside the uncertainties",
        )
    return out
