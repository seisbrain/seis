"""
Completeness magnitudes and b-values of catalogs (the Rust crate
``seis-catalog``), and the ``SETTINGS`` of `seis.catalog`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from seis._seis import catalog as _catalog
from seis.citations import cite
from seis.core import tables as T
from seis.core._params import Defaults, check_settings, takes_settings
from seis.core._warn import skip_events, warn
from seis.core.select import preferred_magnitudes, usable_origins
from seis.warnings import RiskySettingWarning

#: The settings of each method of `completeness_magnitude()` and of
#: `seis.catalog.decluster()`.
COMPLETENESS = {
    "maximum_curvature": ("correction",),
    "goodness_of_fit": ("min_goodness",),
    "b_value_stability": ("stability_range",),
}
DECLUSTER = {
    "nearest_neighbors": ("fractal_dimension", "b_value", "threshold"),
    "links": ("taumin", "taumax", "p1", "xk", "rfact"),
    "windows": (),
}

#: The settings of `fault_planes()`; `event_planes()` has the first two.
_PLANES = ("min_planarity", "confidence_level", "min_plane_fraction")

_DEFAULTS = {
    **_catalog.COMPLETENESS_MAGNITUDE_DEFAULTS,
    **_catalog.DECLUSTER_DEFAULTS,
    **_catalog.FAULT_PLANES_DEFAULTS,
}

SETTINGS = Defaults(
    {
        name: _DEFAULTS[name]
        for names in (*COMPLETENESS.values(), *DECLUSTER.values(), _PLANES)
        for name in names
    }
)
"""
The ``settings`` of the functions of this module and their defaults, times in s.
Their docstrings say what each one does.
"""

#: The settings of `event_planes()`, and of `fault_planes()`.
EVENT_PLANES = SETTINGS.part(_PLANES[:2])
FAULT_PLANES = SETTINGS.part(_PLANES)


def of_method(settings, method: str, names: Mapping[str, tuple]) -> dict:
    """The ``settings`` that were given to ``method``, one of ``names``, which
    has those of each. One of another method is an error."""
    if method not in names:
        choices = ", ".join(map(repr, names))
        raise ValueError(f"method: must be one of {choices}, got {method!r}")
    known = SETTINGS.part(sum(names.values(), ()))
    others = set(known) - set(names[method])
    return check_settings(settings, known, others, f"method={method!r}")


def _magnitudes(catalog, *, in_time_order: bool = False) -> np.ndarray:
    """The magnitude of each event of ``catalog``, without the events that
    have none (or, in the order of time, no origin time)."""
    tables = T.to_tables(catalog, read_picks=False)
    magnitudes = preferred_magnitudes(tables)
    usable = magnitudes.notna().to_numpy()
    if not usable.any():
        raise ValueError(
            "no event has a magnitude (a table of events has them in the column "
            "'magnitude')"
        )
    skip_events("without a magnitude", magnitudes.index[~usable])
    values = magnitudes.to_numpy()
    if not in_time_order:
        return values[usable]
    origins, timed, _ = usable_origins(tables, require=("time",))
    skip_events("without an origin time", magnitudes.index[usable & ~timed])
    order = np.argsort(origins["time"].to_numpy(), kind="stable")
    return values[order[(usable & timed)[order]]]


def warn_cut(magnitudes: np.ndarray, lowest: float, magnitude_bin: float) -> None:
    """Warn of a catalog that was cut at ``lowest``, the centre of its lowest
    bin: without the lower half of that bin, b is too small."""
    above, half = (magnitudes - lowest).round(5), magnitude_bin / 2
    used = above[above >= -half]
    # The upper half, empty if the magnitudes are rounded, has about as many events
    # as are missing. b is wrong by their part of all n, uncertain by 1 / sqrt(n).
    upper = ((used > 0) & (used <= half)).sum()
    if used.min(initial=0) >= 0 and upper > math.sqrt(len(used)):
        warn(
            RiskySettingWarning,
            f"no magnitude is just below {lowest:g}, the centre of the lowest bin: "
            "half of that bin is missing and b is too small. Give "
            f"completeness_magnitude={lowest + magnitude_bin:g}, or the rounding of "
            "the magnitudes as magnitude_bin (0.01 for two decimals, 0 for none)",
        )


@cite("wiemer2000", "cao2002", "woessner2005", "tinti1987", "shi1982")
@takes_settings(sum(COMPLETENESS.values(), ()))
def completeness_magnitude(
    catalog,
    *,
    method: str = "maximum_curvature",
    magnitude_bin: float = 0.1,
    settings: Mapping | None = None,
) -> float:
    """
    The completeness magnitude of a catalog, from which on it is taken to
    have every event.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Any catalog, or ``{"events": df}``. An event counts with its preferred
        magnitude, else its last; one without is left out with a warning.
    method : str, default "maximum_curvature"
        ``"maximum_curvature"``, the magnitude with the most events plus 0.2;
        ``"goodness_of_fit"``, the lowest cutoff where the law fits to 95 %; or
        ``"b_value_stability"``, the lowest from which the b-value holds.
    magnitude_bin : float, default 0.1
        Width of the magnitude bins, whose centres are its multiples: the
        catalog's rounding, or a multiple of it.
    settings : dict, optional
        The numbers of the method, only those you change, such as
        ``{"correction": 0.0}``:

        - ``correction``, default 0.2: With ``"maximum_curvature"``: what is added
          to the magnitude with the most events.
        - ``min_goodness``, default 95: With ``"goodness_of_fit"``: the least fit of
          the law (%).
        - ``stability_range``, default 0.5: With ``"b_value_stability"``: the range
          of magnitudes over which b must hold.

    Returns
    -------
    float
        The completeness magnitude, for `b_value()`. ``ValueError`` if no cutoff
        meets the method's criterion.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    ids = [f"event {i}" for i in range(5000)]
    events = pd.DataFrame({"event_id": ids, "magnitude": magnitudes})
    print(catalog.completeness_magnitude({"events": events}))  # 1.2
    ```

    More in the [guide](../user-guide/catalog.qmd#completeness).
    """
    params = of_method(settings, method, COMPLETENESS)
    params["magnitude_bin"] = magnitude_bin
    _catalog.check_params(method, **params)
    values = _magnitudes(catalog)
    result = _catalog.completeness_magnitude(values, method, **params)
    if math.isnan(found := result["completeness_magnitude"]):
        raise ValueError(_unmet(method, SETTINGS | params, result))
    return found


def _unmet(method: str, params: dict, result: dict) -> str:
    """Why no cutoff of ``result`` meets the criterion of ``method``."""
    if method == "goodness_of_fit":
        fit, cutoff = result["goodness_of_fit"], result["cutoff"]
        best = np.nanargmax(fit)
        return (
            f"no cutoff reaches min_goodness={params['min_goodness']:g}: the best "
            f"fit is {fit[best]:.2f} % at {cutoff[best]:g}"
        )
    return (
        "no cutoff has a b-value within its uncertainty of the mean over "
        f"stability_range={params['stability_range']:g}"
    )


@cite("aki1965", "utsu1966", "tinti1987", "shi1982")
def b_value(
    catalog, completeness_magnitude: float, *, magnitude_bin: float = 0.1
) -> dict[str, float | int]:
    r"""
    The Gutenberg-Richter law $\log_{10} N(M) = a - b M$ of a catalog above its
    completeness magnitude, by maximum likelihood.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Any catalog, or ``{"events": df}``. An event counts with its preferred
        magnitude, else its last; one without is left out with a warning.
    completeness_magnitude : float
        The centre of the lowest bin to use, such as `completeness_magnitude()`
        gives: events from half a bin below it count. One between two centres
        counts as the upper.
    magnitude_bin : float, default 0.1
        Width of the magnitude bins, whose centres are its multiples: the
        catalog's rounding, or a multiple of it. 0 for magnitudes that are not
        rounded.

    Returns
    -------
    dict of float and int
        ``b_value`` and its standard deviation ``b_value_uncertainty``;
        ``a_value``, for the time and the region of the whole catalog; and the
        ``completeness_magnitude`` and the number of events ``n_events`` that
        were used. The law gives
        ``10 ** (a_value - b_value * (m - magnitude_bin / 2))`` events of
        magnitude ``m``, the centre of a bin, or larger.

    Warns
    -----
    RiskySettingWarning
        If the catalog was cut at its completeness magnitude and has finer
        magnitudes than the bins: half of the lowest bin is missing, and b is
        10 % too small (b = 1, bins of 0.1). It comes where that is more than
        the uncertainty of b. Give the rounding of the magnitudes as
        ``magnitude_bin``, or a completeness magnitude one bin higher.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    ids = [f"event {i}" for i in range(5000)]
    events = pd.DataFrame({"event_id": ids, "magnitude": magnitudes})
    fit = catalog.b_value({"events": events}, 1.0)
    print(f"{fit['b_value']:.2f} +- {fit['b_value_uncertainty']:.2f}")  # 0.99 +- 0.01
    ```

    More in the [guide](../user-guide/catalog.qmd#example).
    """
    _catalog.check_params(magnitude_bin=magnitude_bin)
    values = _magnitudes(catalog)
    fit = _catalog.b_value(values, completeness_magnitude, magnitude_bin=magnitude_bin)
    warn_cut(values, fit["completeness_magnitude"], magnitude_bin)
    return fit


@cite("vanderelst2021", "tinti1987", "shi1982")
def b_positive(
    catalog, *, magnitude_bin: float = 0.1, min_difference: float | None = None
) -> dict[str, float | int]:
    """
    The b-value of a catalog from the positive differences between the
    magnitudes of successive events, which needs no completeness magnitude.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Any catalog, or ``{"events": df}`` with the columns ``event_id``,
        ``time`` and ``magnitude``, which is put in the order of time. An event
        without a magnitude or an origin time is left out with a warning.
    magnitude_bin : float, default 0.1
        Width of the magnitude bins, whose centres are its multiples: the
        catalog's rounding, or a multiple of it. 0 for magnitudes that are not
        rounded.
    min_difference : float, optional
        The smallest difference to use, rounded up to a whole bin. Without it,
        one bin (with ``magnitude_bin=0``, any above 0).

    Returns
    -------
    dict of float and int
        ``b_value`` and its standard deviation ``b_value_uncertainty``, the
        ``min_difference`` used, and the number of differences
        ``n_differences``, a little less than half the events.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(5000)],
            "time": pd.date_range("2024-01-01", periods=5000, freq="min"),
            "magnitude": 0.95 + np.random.default_rng(1).exponential(0.434, 5000),
        }
    )
    fit = catalog.b_positive({"events": events})
    print(f"{fit['b_value']:.2f} +- {fit['b_value_uncertainty']:.2f}")  # 1.00 +- 0.02
    ```

    More in the [guide](../user-guide/catalog.qmd#b-positive).
    """
    params = {"magnitude_bin": magnitude_bin}
    if min_difference is not None:
        params["min_difference"] = min_difference
    _catalog.check_params(**params)
    return _catalog.b_positive(_magnitudes(catalog, in_time_order=True), **params)
