"""
Declustering of catalogs (the Rust crate ``seis-catalog``): by windows, by
links and by nearest neighbours, each with one row per event it can use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis.catalog._magnitudes import DEFAULTS
from seis.citations import cite
from seis.core import tables as T
from seis.core._warn import skip_events, warn
from seis.core.select import preferred_magnitudes, usable_origins
from seis.core.times import epoch_seconds
from seis.warnings import PoorFitWarning


def _events(catalog, *also: str) -> tuple[pd.Index, list[np.ndarray]]:
    """The ids of the events with a magnitude, a time and an epicentre, in
    the order of the catalog, and their times (s since 1970), latitudes,
    longitudes, magnitudes and the columns ``also`` of their origins."""
    tables = T.to_tables(catalog, read_picks=False)
    magnitudes = preferred_magnitudes(tables)
    origins, used, _ = usable_origins(tables, ("time", "latitude", "longitude"))
    known = magnitudes.notna().to_numpy()
    ids = magnitudes.index
    skip_events("without a magnitude", ids[~known])
    skip_events("without an origin time or an epicentre", ids[known & ~used])
    used &= known
    columns = [epoch_seconds(origins["time"][used])]
    columns += [
        origins[c].to_numpy(np.float64)[used] for c in ("latitude", "longitude")
    ]
    columns.append(magnitudes.to_numpy()[used])
    columns += [origins[c].to_numpy(np.float64)[used] for c in also]
    return ids[used], columns


def _table(events: pd.Index, result: dict) -> pd.DataFrame:
    """The columns that every method gives."""
    names = ("cluster_id", "is_mainshock")
    return pd.DataFrame({"event_id": events, **{k: result[k] for k in names}})


@cite("gardner1974", "vanstiphout2012")
def decluster_windows(catalog) -> pd.DataFrame:
    """
    Main shocks and their aftershocks, by the space and time windows of
    Gardner and Knopoff (1974).

    From the largest event to the smallest, every later event in the window
    of a main shock is its aftershock, and has no window of its own. Only
    aftershocks are looked for: an event before a main shock, a foreshock
    too, is a main shock itself.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. An event counts with its
        preferred origin and magnitude, else its last.

    Returns
    -------
    pandas.DataFrame
        One row per event that is not left out, in the order of the
        catalog:

        - ``event_id``.
        - ``cluster_id``: the number of its cluster. Clusters count from 0
          in the order of time, and many are one event.
        - ``is_mainshock``: whether it is the largest event of its cluster,
          the first of several. These events are the declustered catalog.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude, an origin time or an epicentre,
        which are left out.

    Notes
    -----
    For a main shock of magnitude $M$ the window is
    $10^{0.1238 M + 0.983}$ km around its epicentre, and
    $10^{0.5409 M - 0.547}$ days long, or $10^{0.032 M + 2.7389}$ days from
    magnitude 6.5 on: the approximation that van Stiphout and others (2012)
    give for the table of Gardner and Knopoff, magnitudes 2.5 to 8. Against
    the table, as they reprint it, distances are within 2 % and times
    within 8 %, but for 885 days instead of 790 at magnitude 6.5. The paper
    of 1974 itself was not read.

    Examples
    --------
    ```python
    import pandas as pd

    from seis import catalog, core

    events = pd.DataFrame(
        {
            "event_id": ["main", "aftershock", "elsewhere"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-09", "2024-01-09"]),
            "latitude": [35.0, 35.1, 38.0],
            "longitude": [-117.0, -117.1, -117.0],
            "magnitude": [5.6, 3.1, 3.4],
        }
    )
    tables = core.to_tables({"events": events})
    clusters = catalog.decluster_windows(tables)
    mainshocks = tables.select(clusters.query("is_mainshock")["event_id"])
    print(list(mainshocks.events["event_id"]))  # ['main', 'elsewhere']
    ```
    """
    events, columns = _events(catalog)
    return _table(events, _catalog.decluster_windows(*columns))


@cite("reasenberg1985", "vanstiphout2012")
def decluster_links(
    catalog,
    completeness_magnitude: float,
    *,
    tau_min: float | None = None,
    tau_max: float | None = None,
    p: float | None = None,
    xk: float | None = None,
    radius_factor: float | None = None,
) -> pd.DataFrame:
    r"""
    Clusters of linked events, by the method of Reasenberg (1985).

    Each event is linked to the later ones that are near it and follow it
    soon, and linked events are one cluster. The time to look ahead grows
    with the time since the largest event of the cluster, as aftershocks
    get rarer. Foreshocks are found as aftershocks are.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. An event counts with its
        preferred origin and magnitude, else its last. One without a depth
        is taken to be as deep as the event it is compared with.
    completeness_magnitude : float
        The magnitude from which the catalog has every event, such as
        `completeness_magnitude()` gives (Reasenberg's ``xmeff``). Smaller
        events are linked too.
    tau_min : float, optional
        The time to look ahead (s) from an event that is not in a cluster
        yet, and the least from any (default 86400, a day).
    tau_max : float, optional
        The longest time to look ahead (s, default 864000, 10 days).
    p : float, optional
        The probability of having the next event of a cluster within the
        time to look ahead (default 0.95). It sets that time.
    xk : float, optional
        The completeness magnitude during a cluster is higher by ``xk``
        times the largest magnitude in it (default 0.5).
    radius_factor : float, optional
        The distance within which an event is linked, in radii of its
        source (Reasenberg's ``rfact``, default 10).

    Returns
    -------
    pandas.DataFrame
        One row per event that is not left out, in the order of the
        catalog, with the columns of `decluster_windows()`: ``event_id``,
        ``cluster_id`` and ``is_mainshock``.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude, an origin time or an epicentre,
        which are left out.

    Notes
    -----
    An event of magnitude $M$ is linked to those within
    $f \cdot 0.011 \cdot 10^{0.4 M}$ km, with $f$ the ``radius_factor``,
    plus $0.011 \cdot 10^{0.4 M_1}$ km for the largest magnitude $M_1$ of
    its cluster, and never beyond 30 km. A time $t$ after that largest
    event it looks ahead by

    $$
    \tau = \frac{-\ln(1 - p) \; t}{10^{2 (\Delta M - 1) / 3}},
    \quad \Delta M = (1 - x_k) M_1 - M_c,
    $$

    held between ``tau_min`` and ``tau_max``. The defaults are those van
    Stiphout and others (2012) give as standard; they were derived for
    California, so try others. The paper of 1985 was not read: the formulas
    are from later ones and from tests of its program, CLUSTER2000 (see
    [About catalog statistics](../about/catalog.qmd#declustering)).

    Examples
    --------
    ```python
    import pandas as pd

    from seis import catalog

    events = pd.DataFrame(
        {
            "event_id": ["foreshock", "main", "aftershock", "later"],
            "time": pd.Timestamp("2024-01-01") + pd.to_timedelta([0, 9, 30, 900], "h"),
            "latitude": 35.0,
            "longitude": -117.0,
            "magnitude": [3.1, 5.6, 3.0, 3.4],
        }
    )
    clusters = catalog.decluster_links({"events": events}, 2.0)
    print(list(clusters["cluster_id"]))  # [0, 0, 0, 1]
    ```
    """
    params = DEFAULTS["decluster_links"].collect(locals())
    _catalog.check_decluster_params(**params)
    events, columns = _events(catalog, "depth")
    result = _catalog.decluster_links(*columns, completeness_magnitude, **params)
    return _table(events, result)


@cite("baiesi2004", "zaliapin2008", "zaliapin2013")
def decluster_nearest_neighbors(
    catalog,
    *,
    fractal_dimension: float | None = None,
    b_value: float | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    r"""
    Clusters of events that are close to an earlier one in space, time and
    magnitude (Zaliapin and others, 2008; Zaliapin and Ben-Zion, 2013).

    The parent of an event is the earlier event at the least distance
    $\eta = t \, r^d \, 10^{-b M}$, for the time $t$ (years) and the
    distance between epicentres $r$ (km) from an event of magnitude $M$. An
    event belongs to the cluster of its parent if $\eta$ is below a
    threshold.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. An event counts with its
        preferred origin and magnitude, else its last.
    fractal_dimension : float, optional
        The fractal dimension $d$ of the epicentres (default 1.6).
    b_value : float, optional
        The b-value of the catalog (default 1), such as
        `seis.catalog.b_value()` gives.
    threshold : float, optional
        The distance $\eta$ from which an event is not of its parent's
        cluster. By default it is where two normal distributions fitted to
        $\log_{10} \eta$, one of clustered and one of other events, cross.

    Returns
    -------
    pandas.DataFrame
        One row per event that is not left out, in the order of the
        catalog, with the columns of `decluster_windows()`, ``event_id``,
        ``cluster_id`` and ``is_mainshock``, and of each event:

        - ``parent_event_id``: its parent, also one beyond the threshold;
          missing for the first event.
        - ``nearest_neighbor_distance``: $\eta$ to it.
        - ``rescaled_time`` and ``rescaled_distance``: the factors
          $t \, 10^{-b M / 2}$ and $r^d \, 10^{-b M / 2}$ of $\eta$.

        ``attrs["threshold"]`` of the table is the threshold.

    Raises
    ------
    ValueError
        If no threshold is given and the two distributions do not cross, as
        for some catalogs without aftershocks and those of two events.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude, an origin time or an epicentre,
        which are left out.
    PoorFitWarning
        If the fitted threshold may mean nothing: the distances form one
        group, not two, or the fit did not converge. Give a threshold then,
        or use another method.

    Notes
    -----
    $\eta$ and its factors are in years and km, not in SI units, so that
    published thresholds hold ($10^{-5}$ for southern California with the
    defaults). Always look at the histogram of $\log_{10} \eta$: a fitted
    threshold means something only if it has two peaks. In a catalog of
    fewer than about 300 events these can come by chance, without a warning.

    Two events with the same epicentre are at the distance 0 and so of one
    cluster, however long the time between them. A catalog whose
    coordinates are rounded to 0.01 degrees can have many: rounding those
    of southern California (1981 to 2011) halves its main shocks.

    All pairs of events are compared: 10,000 events take 0.1 to 0.2 s and
    100,000 take 5 to 8 s on 24 threads, or a minute on one.

    Examples
    --------
    ```python
    import pandas as pd

    from seis import catalog

    events = pd.DataFrame(
        {
            "event_id": ["main", "aftershock", "later"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-03", "2025-01-01"]),
            "latitude": [35.0, 35.01, 35.5],
            "longitude": -117.0,
            "magnitude": [5.6, 3.0, 3.4],
        }
    )
    found = catalog.decluster_nearest_neighbors({"events": events}, threshold=1e-5)
    print(list(found["cluster_id"]))  # [0, 0, 1]
    print(f"{found['nearest_neighbor_distance'].max():.4f}")  # 0.0016
    ```
    """
    params = DEFAULTS["decluster_nearest_neighbors"].collect(locals())
    _catalog.check_decluster_params(**params)
    events, columns = _events(catalog)
    result = _catalog.decluster_nearest_neighbors(*columns, **params)
    if result["threshold_doubt"]:
        warn(
            PoorFitWarning,
            f"{result['threshold_doubt']}, so the fitted threshold "
            f"({result['threshold']:.2g}) may mean nothing: give a threshold",
        )
    table = _table(events, result)
    parents = events.array.take(result["parent"], allow_fill=True)
    table["parent_event_id"] = parents
    for name in ("nearest_neighbor_distance", "rescaled_time", "rescaled_distance"):
        table[name] = result[name]
    table.attrs["threshold"] = result["threshold"]
    return table
