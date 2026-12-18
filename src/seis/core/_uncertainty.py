"""
Uncertainties as standard deviations: the one conversion for a program
that needs a sigma from a catalog's uncertainty and its confidence level.

seis writes an uncertainty with the confidence level that says what it is
(`ONE_SIGMA` for a standard deviation, 95 for HypoDD's 1.96 sigma,
`MAD_LEVEL` for GrowClust's bootstrap median absolute deviation).
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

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


def standard_deviation(uncertainty, confidence_level) -> np.ndarray:
    """
    Standard deviations (float64) of uncertainties given at confidence
    levels (%; arrays that broadcast).

    An uncertainty at level p is taken as the half-width of a Gaussian's
    central p% interval and divided by its normal quantile (1.959964 at
    95%, 0.674490 at 50%, so a median absolute deviation becomes 1.4826
    times itself). An uncertainty at a one-sigma level as catalogs round
    it (68.27, 68.3; within `ONE_SIGMA_TOLERANCE` of 68.2689), without a
    level (NaN), or with one outside (0, 100), is taken as one standard
    deviation, unchanged. A level inside (0, 100) but so close to 0 or 100
    that its quantile is 0 or infinite in double precision (within about
    1e-14 % of either) states no usable interval: its uncertainties become
    infinite, which every program rejects as invalid. NaN uncertainties
    stay NaN.
    """
    value = np.asarray(uncertainty, dtype=np.float64)
    level = np.asarray(confidence_level, dtype=np.float64)
    value, level = np.broadcast_arrays(value, level)
    one = np.abs(level - _EXACT_ONE_SIGMA) <= ONE_SIGMA_TOLERANCE
    known = (level > 0.0) & (level < 100.0) & ~one
    factor = np.ones(value.shape)
    levels, where = np.unique(level[known], return_inverse=True)
    quantiles = np.array([_quantile(p) for p in levels], dtype=np.float64)
    factor[known] = quantiles[where]
    usable = factor > 0.0
    sigma = value / np.where(usable, factor, 1.0)
    # a value that underflows to 0 keeps its sign: a negative one (an error)
    # must stay negative
    sigma = np.where(sigma == 0.0, value, sigma)
    return np.where(usable | np.isnan(value), sigma, np.inf)


def _quantile(level: float) -> float:
    """The normal quantile of a central interval of ``level`` % (in
    (0, 100)), or 0 where it is 0 or infinite in double precision
    (``NormalDist.inv_cdf`` refuses 1 and gives 0 at 0.5)."""
    p = 0.5 + level / 200.0
    return NormalDist().inv_cdf(p) if 0.5 < p < 1.0 else 0.0


__all__ = ["MAD_LEVEL", "ONE_SIGMA", "ONE_SIGMA_TOLERANCE", "standard_deviation"]
