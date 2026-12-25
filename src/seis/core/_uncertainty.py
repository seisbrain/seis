"""
Uncertainties as standard deviations: the one conversion for a program
that needs a sigma from a catalog's uncertainty and its confidence level.

seis writes an uncertainty with the confidence level that says what it is
(`ONE_SIGMA` for a standard deviation, 95 for HypoDD's 1.96 sigma,
`MAD_LEVEL` for GrowClust's bootstrap median absolute deviation). The level
of a horizontal ellipse is its coverage in two dimensions (95 for HypoDD's
2.4477 sigma, `ONE_SIGMA` for NonLinLoc's 1.515 sigma).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfinv

#: The confidence level (%) of one standard deviation of a Gaussian (the
#: level of a one-sigma uncertainty).
ONE_SIGMA = 68.27

#: The exact level of one sigma (%), 100 erf(1 / sqrt(2)).
_EXACT_ONE_SIGMA = 68.26894921370859

#: Levels (%) this close to one sigma's are one sigma, as rounded in
#: catalogs (68.27, NonLinLoc's 68.3): their uncertainties stay unchanged.
ONE_SIGMA_TOLERANCE = 0.05

#: The confidence level (%) of a median absolute deviation: half the
#: values lie within one MAD of the median, so a MAD is the half-width of
#: the central 50% interval (a Gaussian's is 0.6745 sigma: sigma is 1.4826
#: MAD).
MAD_LEVEL = 50.0


def standard_deviation(uncertainty, confidence_level, dimensions=1) -> np.ndarray:
    """
    Standard deviations (float64) of uncertainties given at confidence
    levels (%; arrays that broadcast).

    With ``dimensions=1`` (one quantity, such as a depth), an uncertainty
    at level p is taken as the half-width of a Gaussian's central p%
    interval and divided by its normal quantile (1.959964 at 95%, 0.674490
    at 50%, so a median absolute deviation becomes 1.4826 times itself);
    one at a one-sigma level as catalogs round it (68.27, 68.3; within
    `ONE_SIGMA_TOLERANCE` of 68.2689) is unchanged. With ``dimensions=2``
    (the semi-axes of a horizontal ellipse), it is taken as the semi-axis
    of the ellipse that holds p% of a two-dimensional Gaussian and divided
    by sqrt(-2 ln(1 - p/100)) (2.447747 at 95%, 1.515195 at 68.27%). Every
    level inside (0, 100) is converted, those just inside 0 and 100
    included, so a standard deviation falls as its level rises; an
    uncertainty without a level (NaN), or with one outside (0, 100), is
    taken as one standard deviation, unchanged. NaN stays NaN and 0 (not
    given, in HASH and NonLinLoc) stays 0, at any level; a standard
    deviation that underflows to 0 is the smallest float of its value's
    sign (a negative value is an error, and stays one), and one that
    overflows (at a level within about 1e-300 % of 0) is infinite.
    ``ValueError`` for other dimensions.
    """
    if dimensions not in (1, 2):
        raise ValueError(f"dimensions: must be 1 or 2, got {dimensions!r}")
    value = np.asarray(uncertainty, dtype=np.float64)
    level = np.asarray(confidence_level, dtype=np.float64)
    value, level = np.broadcast_arrays(value, level)
    known = (level > 0.0) & (level < 100.0)
    if dimensions == 1:
        known &= np.abs(level - _EXACT_ONE_SIGMA) > ONE_SIGMA_TOLERANCE
    factor = np.ones(value.shape)
    levels, where = np.unique(level[known], return_inverse=True)
    # (a level within 1e-321 % of 0 underflows to a divisor of 0, which gives inf)
    with np.errstate(all="ignore"):
        if dimensions == 1:
            scale = math.sqrt(2.0) * erfinv(levels / 100.0)
        else:
            scale = np.array([math.sqrt(-2.0 * math.log1p(-p / 100.0)) for p in levels])
        factor[known] = scale[where]
        sigma = value / factor
    # 0 (not given) stays 0; a standard deviation that underflows to 0 is the
    # smallest of its sign (0 would read as not given, and an error's sign
    # be lost)
    tiny = np.copysign(math.ulp(0.0), value)
    return np.where(value == 0.0, value, np.where(sigma == 0.0, tiny, sigma))


__all__ = ["MAD_LEVEL", "ONE_SIGMA", "ONE_SIGMA_TOLERANCE", "standard_deviation"]
