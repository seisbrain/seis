"""
Declustering of catalogs (the Rust crate ``seis-catalog``): by nearest
neighbours, by links and by windows.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis.catalog._magnitudes import DECLUSTER, of_method
from seis.citations import cite
from seis.core import tables as T
from seis.core._params import takes_settings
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
    if len(known) and not (known & used).any():
        raise ValueError("no event has a magnitude, an origin time and an epicentre")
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


@cite(
    "zaliapin2008",
    "zaliapin2013",
    "baiesi2004",
    "reasenberg1985",
    "gardner1974",
    "vanstiphout2012",
)
@takes_settings(sum(DECLUSTER.values(), ()))
def decluster(
    catalog,
    *,
    method: str = "nearest_neighbors",
    completeness_magnitude: float | None = None,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    Divide a catalog into clusters, each a main shock with its aftershocks.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Any catalog, or a table of events. An event counts with its preferred origin and
        magnitude, else its last; one without a magnitude, an origin time or an
        epicentre is left out with a warning.
    method : str, default "nearest_neighbors"
        ``"nearest_neighbors"`` (Zaliapin and others, 2008): an event is of the
        cluster of an earlier one that is close in space, time and magnitude
        taken together. ``"links"`` (Reasenberg, 1985): near an event of the
        cluster, in depth too, and soon after it. ``"windows"`` (Gardner and
        Knopoff, 1974): after a larger event, within a distance and a time.
    completeness_magnitude : float, optional
        The magnitude from which the catalog has every event, such as
        `completeness_magnitude()` gives: ``"links"`` needs it, and the others
        don't take it.
    settings : dict, optional
        The numbers of the method, only those you change, such as
        ``{"threshold": 1e-5}``; those of ``"links"`` by the names of Reasenberg's
        program:

        - ``fractal_dimension``, default 1.6: With ``"nearest_neighbors"``: that of
          the epicentres.
        - ``b_value``, default 1: With ``"nearest_neighbors"``: the slope of the
          magnitudes.
        - ``threshold``, default None: With ``"nearest_neighbors"``: the distance
          (years times km to the power of ``fractal_dimension``) below which an
          event belongs to the cluster of its nearest neighbour; None: the gap
          between the two peaks.
        - ``taumin``, default 86400: With ``"links"``: the time (s) to look ahead
          from an event that is alone or the largest of its cluster, and the least
          from any.
        - ``taumax``, default 864000: With ``"links"``: the longest time (s) to look
          ahead.
        - ``p1``, default 0.95: With ``"links"``: the probability of having the next
          event of the cluster within the time to look ahead, which it sets.
        - ``xk``, default 0.5: With ``"links"``: the completeness magnitude is
          higher during a cluster, by this part of its largest magnitude.
        - ``rfact``, default 10: With ``"links"``: the distance within which an
          event is linked, in radii of its source.

    Returns
    -------
    pandas.DataFrame
        One row per event that is not left out, in the order of the catalog:
        ``event_id``; ``cluster_id``, from 0 in the order of time, also for an
        event on its own; and ``is_mainshock``, whether it is the largest event
        of its cluster, the first of several. With nearest neighbours also the
        ``parent_event_id``, the ``nearest_neighbor_distance`` to it with its
        factors ``rescaled_time`` and ``rescaled_distance`` (years and km), and
        the threshold in ``attrs["threshold"]``.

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
    tables = core.to_tables(events)
    clusters = catalog.decluster(tables, method="windows")
    mainshocks = tables.select(clusters.query("is_mainshock")["event_id"])
    print(list(mainshocks.events["event_id"]))  # ['main', 'elsewhere']
    ```

    More in the [guide](../user-guide/catalog.qmd#declustering).
    """
    params = of_method(settings, method, DECLUSTER)
    _catalog.check_decluster_params(**params)
    if (method == "links") == (completeness_magnitude is None):
        rule = "must be given" if method == "links" else "has no effect"
        raise ValueError(f"completeness_magnitude: {rule} with method={method!r}")
    tables = T.given_tables(catalog, read_picks=False)
    events, columns = _events(tables, *(["depth"] if method == "links" else []))
    if method == "nearest_neighbors":
        if not len(events) and params.get("threshold") is None:
            params["threshold"] = 1.0  # (there are none to find it from)
        found = _catalog.decluster_nearest_neighbors(*columns, **params)
    elif method == "links":
        found = _catalog.decluster_links(*columns, completeness_magnitude, **params)
    else:
        found = _catalog.decluster_windows(*columns)
    table = pd.DataFrame({"event_id": events})
    for name in ("cluster_id", "is_mainshock"):
        table[name] = found[name]
    if method != "nearest_neighbors":
        return table
    if found["threshold_doubt"]:
        warn(
            PoorFitWarning,
            f"{found['threshold_doubt']}, so the fitted threshold "
            f"({found['threshold']:.2g}) may mean nothing: give threshold in settings",
        )
    table["parent_event_id"] = events.array.take(found["parent"], allow_fill=True)
    for name in ("nearest_neighbor_distance", "rescaled_time", "rescaled_distance"):
        table[name] = found[name]
    table.attrs["threshold"] = found["threshold"]
    return table
