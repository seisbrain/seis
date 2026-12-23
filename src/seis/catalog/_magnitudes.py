"""
Completeness magnitudes and b-values (the Rust crate ``seis-catalog``), of
catalogs and of arrays of magnitudes.
"""

from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np

from seis._seis import catalog as _catalog
from seis.citations import cite
from seis.core import tables as T
from seis.core._arrays import unmasked
from seis.core._checks import as_1d
from seis.core._params import Defaults, method_params
from seis.core._warn import skip_events
from seis.core.select import preferred_magnitudes, usable_origins

DEFAULTS = Defaults(_catalog.DEFAULTS)
"""
Defaults of the keywords left ``None``, by function: ``"b_value"``,
``"b_positive"``, ``"decluster_links"``,
``"decluster_nearest_neighbors"``, ``"event_planes"``, ``"fault_planes"``,
``"fit_etas"`` and ``"simulate_etas"``, and for
`completeness_magnitude()` by method: ``"maximum_curvature"``,
``"goodness_of_fit"`` and ``"b_value_stability"``. ``None`` for
``min_difference`` is one ``magnitude_bin`` and for ``threshold`` one found from
the catalog.
"""

LIMITS = MappingProxyType(dict(_catalog.LIMITS))
"""
Largest calls of the functions with random numbers (read-only; more are a
ValueError): ``max_trials``, the ``n_trials`` of `event_planes()` and
`fault_planes()`, and ``max_simulated_events``, those of one catalog of
`simulate_etas()`.
"""

COMPLETENESS_METHODS = tuple(_catalog.COMPLETENESS_METHODS)
"""Methods of `completeness_magnitude()`."""

#: The keywords of each method.
_KEYWORDS = {method: tuple(DEFAULTS[method]) for method in COMPLETENESS_METHODS}


def _magnitudes(catalog, *, in_time_order: bool = False) -> np.ndarray:
    """The magnitude of each event of ``catalog``, without the events that
    have none (or, in the order of time, no origin time)."""
    tables = T.to_tables(catalog, need_origin=in_time_order, read_picks=False)
    magnitudes = preferred_magnitudes(tables)
    usable = magnitudes.notna().to_numpy()
    skip_events("without a magnitude", magnitudes.index[~usable])
    values = magnitudes.to_numpy()
    if not in_time_order:
        return values[usable]
    origins, timed, _ = usable_origins(tables, require=("time",))
    skip_events("without an origin time", magnitudes.index[usable & ~timed])
    order = np.argsort(origins["time"].to_numpy(), kind="stable")
    return values[order[(usable & timed)[order]]]


def _array(magnitudes):
    """``magnitudes`` as a 1-D array of floats; masked ones become NaN."""
    return as_1d(unmasked(magnitudes), np.float64, "magnitudes")


def _completeness_params(function: str, scope: dict) -> dict:
    """The keywords given in ``scope``, the ``locals()`` of ``function``,
    checked for its method."""
    names = {name for keywords in _KEYWORDS.values() for name in keywords}
    given = {k: v for k, v in scope.items() if k in names and v is not None}
    params = method_params(function, scope["method"], _KEYWORDS, given)
    _catalog.check_params(scope["method"], **params)
    return params


def _unmet(method: str, params: dict, result: dict) -> str:
    """Why no cutoff of ``result`` meets the criterion of ``method``."""
    params = DEFAULTS[method] | params
    if method == "goodness_of_fit":
        fit, cutoff = result["goodness_of_fit"], result["cutoff"]
        best = np.nanargmax(fit)
        why = (
            f"no cutoff reaches min_goodness={params['min_goodness']:g}: the best "
            f"fit is {fit[best]:.2f} % at {cutoff[best]:g}"
        )
    else:
        why = (
            "no cutoff has a b-value within its uncertainty of the mean over "
            f"stability_range={params['stability_range']:g}"
        )
    return f"{why} (completeness_magnitude_arrays() gives the values at each)"


@cite("wiemer2000", "cao2002", "woessner2005", "tinti1987", "shi1982")
def completeness_magnitude(
    catalog,
    method: str = "maximum_curvature",
    *,
    magnitude_bin: float | None = None,
    correction: float | None = None,
    min_goodness: float | None = None,
    stability_range: float | None = None,
) -> float:
    """
    The completeness magnitude of a catalog, from which on it is taken to
    have every event. By default, 0.2 above the magnitude with the most
    events, as small events usually go missing gradually (``correction``).

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. An event counts with its
        preferred magnitude, else its last.
    method : str, default "maximum_curvature"
        One of `COMPLETENESS_METHODS`:

        - ``"maximum_curvature"``: the magnitude with the most events, plus
          ``correction``. It needs the fewest events.
        - ``"goodness_of_fit"``: the lowest cutoff where the law fits the
          cumulative numbers of events to ``min_goodness`` percent.
        - ``"b_value_stability"``: the lowest cutoff whose b-value is within
          its uncertainty of the mean over the cutoffs of the next
          ``stability_range``. It is the most cautious in large catalogs,
          and unreliable below some hundred events.
    magnitude_bin : float, optional
        Width of the magnitude bins (default 0.1), whose centres are its
        multiples. Take the catalog's rounding or a multiple of it.
    correction : float, optional
        What to add to the magnitude with the most events (default 0.2; see
        the notes). 0 suits a catalog that has every event from some
        magnitude on and few or none below it, such as one that was cut
        there.
    min_goodness : float, optional
        The goodness of fit to reach (%, default 95). Small catalogs may not
        reach it.
    stability_range : float, optional
        The range of cutoffs to average b over (default 0.5), more than one
        bin: those from the one tested up to, not including, the end of the
        range.

    Returns
    -------
    float
        The completeness magnitude, for `b_value()`.

    Raises
    ------
    ValueError
        If no cutoff meets the method's criterion, or the magnitudes do not
        differ. `completeness_magnitude_arrays()` gives the values at every
        cutoff.
    TypeError
        For a keyword of another method.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude, which are left out.

    Notes
    -----
    Where small events go missing gradually, the magnitude with the most
    events is below the completeness magnitude. In simulated catalogs of
    2000 events, b above it was 5 % too small, and its 95 % interval held
    the truth in 40 % of them; with 0.2 added, 1 % and 93 %. Adding 0.2 is
    common practice too. Woessner and Wiemer (2005) give 0.2 as the mean
    underestimate in one aftershock sequence, not as a rule for every
    catalog: see [About catalog statistics](../about/catalog.qmd).

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    rng = np.random.default_rng(0)
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(5000)],
            "magnitude": 0.95 + rng.exponential(0.434, 5000),
        }
    )
    mc = catalog.completeness_magnitude({"events": events})
    print(mc)  # 1.2
    ```
    """
    params = _completeness_params("completeness_magnitude", locals())
    values = _magnitudes(catalog)
    result = _catalog.completeness_magnitude(values, method, **params)
    if math.isnan(found := result["completeness_magnitude"]):
        raise ValueError(_unmet(method, params, result))
    return found


@cite("wiemer2000", "cao2002", "woessner2005", "tinti1987", "shi1982")
def completeness_magnitude_arrays(
    magnitudes,
    method: str = "maximum_curvature",
    *,
    magnitude_bin: float | None = None,
    correction: float | None = None,
    min_goodness: float | None = None,
    stability_range: float | None = None,
) -> dict[str, float | np.ndarray]:
    """
    The completeness magnitude of an array of magnitudes, and what the
    methods compare at each cutoff (see `completeness_magnitude()`).

    Parameters
    ----------
    magnitudes : array_like
        The magnitudes, without missing values.
    method : str, default "maximum_curvature"
        One of `COMPLETENESS_METHODS`.
    magnitude_bin : float, optional
        Width of the magnitude bins (default 0.1).
    correction : float, optional
        For ``"maximum_curvature"``: added to the magnitude with the most
        events (default 0.2).
    min_goodness : float, optional
        For ``"goodness_of_fit"``: the goodness of fit to reach (%, default
        95).
    stability_range : float, optional
        For ``"b_value_stability"``: the range of cutoffs to average b over
        (default 0.5).

    Returns
    -------
    dict of float and numpy.ndarray
        ``completeness_magnitude``, NaN where no cutoff meets the
        criterion, and with one value for each bin from the smallest
        magnitude to the largest, whatever the method:

        - ``cutoff``: the centre of the bin.
        - ``n_events``: the events in it or above.
        - ``b_value``, ``b_value_uncertainty``: their b-value and its
          standard deviation, as `b_value()` gives them (NaN where all are
          in one bin).
        - ``goodness_of_fit``: 100 % less the misfit of the law to the
          cumulative numbers of events.
        - ``mean_b_value``: the mean b-value of the cutoffs of the next
          ``stability_range``.

    Examples
    --------
    ```python
    import numpy as np

    from seis import catalog

    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    result = catalog.completeness_magnitude_arrays(magnitudes)
    fit = result["goodness_of_fit"]
    print(result["cutoff"][0], fit[0].round())  # 1.0 99.0
    ```
    """
    params = _completeness_params("completeness_magnitude_arrays", locals())
    values = _array(magnitudes)
    return _catalog.completeness_magnitude(values, method, **params)


@cite("aki1965", "utsu1966", "tinti1987", "shi1982")
def b_value(
    catalog, completeness_magnitude: float, *, magnitude_bin: float | None = None
) -> dict[str, float | int]:
    r"""
    The Gutenberg-Richter law of a catalog above its completeness
    magnitude, by maximum likelihood.

    The law is $\log_{10} N(M) = a - b M$, for the number $N(M)$ of events
    of magnitude $M$ or larger.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. An event counts with its
        preferred magnitude, else its last.
    completeness_magnitude : float
        The smallest magnitude to use, such as `completeness_magnitude()`
        gives. One between the centres of two bins counts as the upper.
    magnitude_bin : float, optional
        Width of the magnitude bins (default 0.1), whose centres are its
        multiples. Take the catalog's rounding or a multiple of it; 0
        takes the magnitudes as they are, for a catalog that is not
        rounded.

    Returns
    -------
    dict of float and int
        ``b_value`` and its standard deviation ``b_value_uncertainty``;
        ``a_value``, for the time and the region of the whole catalog (for
        a yearly one, subtract $\log_{10}$ of its years); and the
        ``completeness_magnitude`` and the number of events ``n_events``
        that were used.

    Raises
    ------
    ValueError
        If fewer than two events, or only events of one magnitude, are at
        or above the completeness magnitude.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude, which are left out.

    Notes
    -----
    The uncertainty is that of the finite number of events. It does not
    include that of the completeness magnitude: too low a one makes b too
    small. With $n$ events, b is on average about $b / n$ too large, which
    matters below some 50 events.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    rng = np.random.default_rng(0)
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(5000)],
            "magnitude": 0.95 + rng.exponential(0.434, 5000),
        }
    )
    fit = catalog.b_value({"events": events}, 1.0)
    print(f"{fit['b_value']:.2f} +- {fit['b_value_uncertainty']:.2f}")  # 0.99 +- 0.01
    ```
    """
    params = DEFAULTS["b_value"].collect(locals())
    _catalog.check_params(**params)
    values = _magnitudes(catalog)
    return _catalog.b_value(values, completeness_magnitude, **params)


@cite("aki1965", "utsu1966", "tinti1987", "shi1982")
def b_value_arrays(
    magnitudes, completeness_magnitude: float, *, magnitude_bin: float | None = None
) -> dict[str, float | int]:
    """
    The Gutenberg-Richter law of an array of magnitudes (see `b_value()`).

    Parameters
    ----------
    magnitudes : array_like
        The magnitudes, without missing values.
    completeness_magnitude : float
        The smallest magnitude to use.
    magnitude_bin : float, optional
        Width of the magnitude bins (default 0.1); 0 takes the magnitudes
        as they are.

    Returns
    -------
    dict of float and int
        ``b_value``, ``b_value_uncertainty``, ``a_value``,
        ``completeness_magnitude`` and ``n_events``.

    Examples
    --------
    ```python
    import numpy as np

    from seis import catalog

    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    print(catalog.b_value_arrays(magnitudes, 1.0)["n_events"])  # 5000
    ```
    """
    params = DEFAULTS["b_value"].collect(locals())
    values = _array(magnitudes)
    return _catalog.b_value(values, completeness_magnitude, **params)


@cite("vanderelst2021", "tinti1987", "shi1982")
def b_positive(
    catalog,
    *,
    magnitude_bin: float | None = None,
    min_difference: float | None = None,
) -> dict[str, float | int]:
    """
    The b-value of a catalog from the positive differences between the
    magnitudes of successive events.

    It needs no completeness magnitude, and suits catalogs whose
    completeness changes with time, as after a mainshock: an event larger
    than the one before it was rarely missed.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. The events are put in the
        order of their origin times; those at the same time keep the order
        of the catalog. One counts with its preferred magnitude and origin,
        else its last.
    magnitude_bin : float, optional
        Width of the magnitude bins (default 0.1), whose centres are its
        multiples. Take the catalog's rounding or a multiple of it; 0
        takes the magnitudes as they are, for a catalog that is not
        rounded.
    min_difference : float, optional
        The smallest difference to use (default one bin, or with
        ``magnitude_bin=0`` any above 0), rounded up to a whole bin.

    Returns
    -------
    dict of float and int
        ``b_value`` and its standard deviation ``b_value_uncertainty``, the
        ``min_difference`` used, and the number of differences
        ``n_differences``, a little less than half the events.

    Raises
    ------
    ValueError
        If fewer than two differences, or only equal ones, are left.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude or an origin time, which are left
        out.

    Notes
    -----
    Where detection fades out gradually over a range of magnitudes, small
    differences between events in that range still make b too small. A
    ``min_difference`` about as wide as the range avoids this, and leaves
    fewer differences.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    rng = np.random.default_rng(1)
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(5000)],
            "time": pd.date_range("2024-01-01", periods=5000, freq="min"),
            "latitude": 35.0,
            "longitude": -117.0,
            "magnitude": 0.95 + rng.exponential(0.434, 5000),
        }
    )
    fit = catalog.b_positive({"events": events})
    print(f"{fit['b_value']:.2f} +- {fit['b_value_uncertainty']:.2f}")  # 1.00 +- 0.02
    ```
    """
    params = DEFAULTS["b_positive"].collect(locals())
    _catalog.check_params(**params)
    values = _magnitudes(catalog, in_time_order=True)
    return _catalog.b_positive(values, **params)


@cite("vanderelst2021", "tinti1987", "shi1982")
def b_positive_arrays(
    magnitudes,
    *,
    magnitude_bin: float | None = None,
    min_difference: float | None = None,
) -> dict[str, float | int]:
    """
    The b-value of an array of magnitudes from their positive differences
    (see `b_positive()`).

    Parameters
    ----------
    magnitudes : array_like
        The magnitudes in the order of time, without missing values.
    magnitude_bin : float, optional
        Width of the magnitude bins (default 0.1); 0 takes the magnitudes
        as they are.
    min_difference : float, optional
        The smallest difference to use (default one bin).

    Returns
    -------
    dict of float and int
        ``b_value``, ``b_value_uncertainty``, ``min_difference`` and
        ``n_differences``.

    Examples
    --------
    ```python
    import numpy as np

    from seis import catalog

    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    fit = catalog.b_positive_arrays(magnitudes, min_difference=0.3)
    print(fit["min_difference"])  # 0.3
    ```
    """
    params = DEFAULTS["b_positive"].collect(locals())
    values = _array(magnitudes)
    return _catalog.b_positive(values, **params)
