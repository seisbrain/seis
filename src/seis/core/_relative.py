"""Differential times and station codes for relative relocation programs."""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from seis.core import _objects, geo, select, tables
from seis.core import warnings as aw
from seis.core._checks import require_columns
from seis.core._keys import id_strings, isin

#: Required columns of a differential time table. dt is the travel time at
#: event 1 minus the travel time at event 2 (the HypoDD dt.cc convention);
#: weight is the observation's quality weight (0 to 1).
DT_COLUMNS = ["event_id_1", "event_id_2", "network", "station", "phase", "dt", "weight"]

#: The columns of the differential time tables made here: `DT_COLUMNS`
#: and two optional ones. ``cc`` is the cross-correlation coefficient, in
#: [-1, 1], NaN where none was measured. ``kind`` is where the row came
#: from (`DT_KINDS`): ``"ct"`` a catalog differential time (HypoDD's
#: dt.ct), ``"cc"`` a waveform cross-correlation one (dt.cc), so a "cc" row
#: with ``cc`` NaN is a failed correlation, not a catalog time. GrowClust
#: reads ``cc`` as its rxcor (``min_cc`` selects on it; 1.0 where NaN,
#: `growclust_rxcor()`); ``weight`` is never read as a correlation.
DT_ALL_COLUMNS = [*DT_COLUMNS, "cc", "kind"]

#: The values of ``kind``: catalog ("ct") and cross-correlation ("cc").
DT_KINDS = ("ct", "cc")


def growclust_rxcor(dt: pd.DataFrame) -> np.ndarray:
    """
    GrowClust's rxcor of each differential time: ``cc`` as given, and 1.0
    where NaN (no correlation measured, which counts as fully correlated,
    as the catalog weight 1.0 did). ``cc`` outside [-1, 1], infinite
    included, is a ``ValueError``: a failed correlation (0/0, x/0) must not
    pass every cut as a perfect one. Dropping failed correlations (``kind``
    "cc" with ``cc`` NaN) is the caller's choice.
    """
    cc = dt["cc"].to_numpy(dtype=np.float64)
    bad = np.flatnonzero(np.abs(cc) > 1.0)  # (infinite included, NaN not)
    if len(bad):
        raise ValueError(
            "cc must lie in [-1, 1], or be NaN where no correlation was "
            f"measured; {len(bad)} differential time(s) are not, e.g. "
            f"{float(cc[bad[0]])} in row {bad[0]}"
        )
    return np.where(np.isnan(cc), 1.0, cc)


def station_codes(keys, max_length: int) -> dict[tuple[str, str], str]:
    """
    Assign unique codes of at most ``max_length`` characters to (network,
    station) pairs: the station code when unique, else network + station
    when that fits, else a generated code.
    """
    keys = sorted(set(keys))
    by_station: dict[str, list] = {}
    for net, sta in keys:
        by_station.setdefault(sta, []).append(net)
    codes, used = {}, set()
    for net, sta in keys:
        candidates = []
        if len(by_station[sta]) == 1:
            candidates.append(sta)
        candidates.append(f"{net}{sta}")
        code = next(
            (c for c in candidates if len(c) <= max_length and c not in used), None
        )
        if code is None:
            for i in itertools.count(1):
                code = f"Z{i:0{max_length - 1}d}"
                if code not in used:
                    break
        codes[(net, sta)] = code
        used.add(code)
    return codes


def check_differential_times(
    dt: pd.DataFrame, *, reads_cc: bool = False
) -> pd.DataFrame:
    """
    Validate a differential time table and normalize its columns.

    Ids become text (ObsPy and pydantic resource ids give their id),
    ``phase`` becomes P or S (a first arrival: ``P``, ``Pg``, ``Pn``...;
    ``pP``, ``PKP`` and other phases are a ``ValueError``), and ``cc`` is
    NaN when not given.

    ``kind`` must be "ct" or "cc" where given. Where it is not (no column,
    as in tables made before it, or a missing value, as after concatenating
    such a table with a newer one) it is inferred from ``cc``: "cc" where
    ``cc`` is finite, else "ct". A failed correlation without a ``kind``
    therefore reads as a catalog time; give ``kind`` to tell them apart.

    Parameters
    ----------
    dt : pandas.DataFrame
        Differential times with the columns ``event_id_1``, ``event_id_2``,
        ``network``, ``station``, ``phase``, ``dt`` (s, travel time at event
        1 minus travel time at event 2) and ``weight`` (not checked here; each
        program reads it as its own weight), and
        optionally ``cc`` (correlation coefficient in [-1, 1]) and ``kind``
        ("ct" catalog, "cc" cross-correlation).
    reads_cc : bool, default False
        For callers that read ``cc`` (GrowClust's rxcor): a table without a
        ``cc`` column then raises one
        `seis.core.warnings.MissingCorrelationWarning`, since every rxcor
        becomes 1.0 and ``min_cc`` selects nothing out (``weight`` is not
        read as a correlation).

    Returns
    -------
    pandas.DataFrame
        The table with the columns ``event_id_1``, ``event_id_2``,
        ``network``, ``station``, ``phase``, ``dt``, ``weight``, ``cc`` and
        ``kind``.

    Raises
    ------
    ValueError
        If a column is missing, a phase is not a P or S first arrival or a
        ``kind`` is not "ct" or "cc".
    """
    require_columns(dt, DT_COLUMNS, "differential times")
    if "cc" not in dt.columns:
        if reads_cc and len(dt):
            aw.warn(
                aw.MissingCorrelationWarning,
                f"the {len(dt)} differential time(s) have no cc column, so "
                "GrowClust's rxcor is set to 1.0 for all of them and min_cc "
                "removes none (weight is not read as a correlation); give cc, "
                "NaN where unknown",
            )
        dt = dt.assign(cc=np.nan)
    given = dt["kind"] if "kind" in dt.columns else None
    # (No copy: pandas copies a column on write, and only four change.)
    out = dt[[*DT_COLUMNS, "cc"]]
    out["event_id_1"] = id_strings(out["event_id_1"])
    out["event_id_2"] = id_strings(out["event_id_2"])
    codes, kinds = select.phase_kind_codes(out["phase"])
    if (kinds == "")[codes].any():
        bad = pd.unique(out["phase"][(kinds == "")[codes]])[:5].tolist()
        raise ValueError(
            "differential time phases must be P or S first arrivals (P, Pg, Pn, "
            "Pb, P* or the same for S; see seis.core.select.FIRST_ARRIVALS), "
            f"not {bad}"
        )
    out["phase"] = pd.array(kinds, dtype="str").take(codes)
    out["kind"] = _dt_kinds(given, out["cc"])
    return out


def _dt_kinds(kind: pd.Series | None, cc: pd.Series):
    """``kind`` (None: not given) checked, missing values inferred from ``cc``."""
    if kind is None:
        codes = np.full(len(cc), -1, np.intp)
    else:
        # Each distinct value looked up once (missing ones are code -1).
        codes, values = pd.factorize(kind)
        values = np.asarray(values, dtype=object)
        found = pd.Index(DT_KINDS).get_indexer(values)
        bad = (found < 0) & (values != "")
        if bad.any():
            raise ValueError(
                f"differential time kind must be one of {list(DT_KINDS)} (or "
                f"missing, to infer it from cc), not {values[bad][0]!r}"
            )
        codes = np.append(found, -1)[codes]
    unread = codes < 0
    if unread.any():
        finite = np.isfinite(cc.to_numpy(dtype=np.float64))
        codes = np.where(unread, finite.astype(np.intp), codes)
    return pd.array(list(DT_KINDS), dtype="str").take(codes)


class DtEvents(NamedTuple):
    """The events of the rows of a differential time table (`dt_events()`)."""

    #: Position of each row's ``event_id_1`` in the event ids, -1 if unknown.
    event_1: np.ndarray
    #: Position of each row's ``event_id_2`` in the event ids, -1 if unknown.
    event_2: np.ndarray
    #: Whether both events of the row are known.
    known: np.ndarray
    #: The distinct unknown event ids, sorted.
    unknown: list


def dt_events(dt: pd.DataFrame, event_ids) -> DtEvents:
    """
    The position (int64) of each row's ``event_id_1`` and ``event_id_2`` in
    ``event_ids`` (unique; e.g. a program's event table), vectorized: each
    distinct id is looked up once, with one ``pd.Index.get_indexer``.
    Unknown ids are not an error here: they give -1, rows with one are
    ``~known``, and ``unknown`` names them, for the program to leave those
    rows out with its own warning (as GrowClust and HypoDD do). Ids are
    compared as text (`seis.core._keys.id_strings()`, as
    `check_differential_times()` gives them) on both sides, so event
    number 1 matches ``"1"``, and ids that are equal as text are not unique.
    """
    events = pd.Index(id_strings(pd.Series(event_ids, dtype=object)))
    if not events.is_unique:
        raise ValueError("event ids must be unique (as text)")
    codes_1, ids_1 = _text_codes(dt["event_id_1"])
    codes_2, ids_2 = _text_codes(dt["event_id_2"])
    ids = pd.concat([ids_1, ids_2], ignore_index=True)
    found = events.get_indexer(ids).astype(np.int64)
    event_1 = found[: len(ids_1)][codes_1]
    event_2 = found[len(ids_1) :][codes_2]
    unknown = sorted(set(ids[found < 0]))
    return DtEvents(event_1, event_2, (event_1 >= 0) & (event_2 >= 0), unknown)


def _text_codes(column: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """
    Codes of a column of ids into its distinct ids as text
    (`seis.core._keys.id_strings()`; the texts may repeat). A str or
    integer column is factorized first, so only its distinct values are
    converted; any other column (object, float) is converted first, since
    factorizing would merge values that differ as text (``1`` and ``1.0``,
    ``0.0`` and ``-0.0``).
    """
    if not (
        isinstance(column.dtype, pd.StringDtype)
        or pd.api.types.is_integer_dtype(column.dtype)
    ):
        column = id_strings(column)
    codes, uniques = pd.factorize(column, use_na_sentinel=False)
    return codes, id_strings(pd.Series(uniques, dtype=object))


def _located(t) -> pd.DataFrame:
    """Reference origins with a time and an epicentre, in event order."""
    origins = select.preferred_origins(t)
    ok = origins["time"].notna() & origins["latitude"].notna()
    return origins[ok & origins["longitude"].notna()]


def dt_table(picks: pd.DataFrame, travel_times, pick_1, pick_2, weight=None):
    """
    A differential time table (`DT_ALL_COLUMNS`) of pairs of picks:
    row ``i`` pairs pick ``pick_1[i]`` with pick ``pick_2[i]`` (positions in
    ``picks``, which has ``event_id``, ``network``, ``station`` and
    ``phase``, e.g. from `seis.core.select.phase_picks()`), at the
    same station and phase. ``dt`` is ``travel_times[pick_1] -
    travel_times[pick_2]`` (seconds, one travel time per pick); ``weight``
    is given per row, or by default the mean of the absolute values of the
    two picks' `seis.core.select.pick_weights()` (from
    ``time_weight``), (|w1| + |w2|) / 2, as HypoDD's ph2dt forms a pair's
    weight (a negative pick weight is its flag to select the reading, not
    a negative weight; OFR 01-113), so a default weight is never negative;
    ``cc`` is NaN and ``kind`` "ct". The table that
    `catalog_differential_times()` returns, for programs with their
    own pair selection (e.g. HypoDD's ph2dt).
    """
    # (Empty lists are float arrays: no positions.)
    p1, p2 = (
        np.asarray(p) if len(p) else np.zeros(0, np.int64) for p in (pick_1, pick_2)
    )
    travel = np.asarray(travel_times, dtype=np.float64)
    if p1.ndim != 1 or p1.shape != p2.shape:
        raise ValueError("pick_1 and pick_2 must be 1-D and of the same length")
    if len(travel) != len(picks):
        raise ValueError("travel_times must have one value per pick")
    if len(p1) and (
        p1.dtype.kind not in "iu"
        or p2.dtype.kind not in "iu"
        or min(p1.min(), p2.min()) < 0
        or max(p1.max(), p2.max()) >= len(picks)
    ):
        raise ValueError("pick_1 and pick_2 must be positions in picks")
    columns = {
        c: picks[c].to_numpy(dtype=object) for c in ("network", "station", "phase")
    }
    for c, values in columns.items():
        if (values[p1] != values[p2]).any():
            raise ValueError(f"paired picks must have the same {c}")
    if weight is None:
        w = select.pick_weights(picks["time_weight"])
        weight = 0.5 * (np.abs(w[p1]) + np.abs(w[p2]))
    weight = np.asarray(weight, dtype=np.float64)
    if weight.shape != p1.shape:
        raise ValueError("weight must have one value per pair")
    ids = picks["event_id"].to_numpy(dtype=object)
    return pd.DataFrame(
        {
            "event_id_1": ids[p1],
            "event_id_2": ids[p2],
            **{c: values[p1] for c, values in columns.items()},
            "dt": travel[p1] - travel[p2],
            "weight": weight,
            "cc": np.full(len(p1), np.nan),
            "kind": pd.array(["ct"] * len(p1), dtype="str"),
        },
        columns=DT_ALL_COLUMNS,
    )


class PickPairs(NamedTuple):
    """
    Pairs of picks of nearby events at one station and phase
    (`pick_pairs()`).
    """

    #: The P and S picks of the located events
    #: (`seis.core.select.phase_picks()`, default index).
    picks: pd.DataFrame
    #: Travel time of each pick (s): pick time minus origin time.
    travel_times: np.ndarray
    #: Position in ``picks`` of each pair's pick of event 1.
    pick_1: np.ndarray
    #: Position in ``picks`` of each pair's pick of event 2.
    pick_2: np.ndarray


def pick_pairs(
    catalog,
    max_separation: float = 10000.0,
    min_links: int = 1,
) -> PickPairs:
    """
    The pairs of picks of `catalog_differential_times()`, which turns them
    into differential times; waveform cross-correlation
    (`seis.waveform.correlation_differential_times()`) measures them.

    Parameters
    ----------
    catalog : Catalog or EventTables
        The events and their picks: anything
        `seis.core.tables.to_tables()` accepts.
    max_separation : float, default 10000.0
        Largest distance between the hypocentres of a pair (m, straight
        line on the 6371 km sphere; a missing depth counts as 0).
    min_links : int, default 1
        Pairs with fewer picks in common are dropped.

    Returns
    -------
    PickPairs
        The picks, their travel times and the positions of the two picks
        of each pair (int64), ordered by the events' order, then network,
        station and phase; event 1 comes first in the catalog.
    """
    t = tables.to_tables(catalog)
    origins = _located(t)
    picks = select.phase_picks(t)
    none = np.zeros(0, np.int64)
    empty = PickPairs(picks.iloc[:0].reset_index(drop=True), np.zeros(0), none, none)
    if len(origins) < 2:
        return empty
    picks = picks[isin(picks["event_id"], set(origins.index))]
    picks = picks.reset_index(drop=True)
    travel = select.relative_seconds(picks, origins)
    obs = pd.DataFrame(
        {
            "event": pd.Index(origins.index).get_indexer(picks["event_id"]),
            "network": picks["network"].to_numpy(dtype=object),
            "station": picks["station"].to_numpy(dtype=object),
            "phase": picks["phase"].to_numpy(dtype=object),
            "travel": travel,
            "row": np.arange(len(picks)),
        }
    )
    obs = obs[np.isfinite(obs["travel"])]
    obs = obs.drop_duplicates(["event", "network", "station", "phase"])
    depth = np.nan_to_num(origins["depth"].to_numpy(dtype=np.float64))
    xyz = geo.ecef(origins["latitude"], origins["longitude"], depth)
    pairs = KDTree(xyz).query_pairs(max_separation, output_type="ndarray")
    if not len(pairs):
        return empty
    pairs = pd.DataFrame({"event": pairs.min(axis=1), "event_2": pairs.max(axis=1)})
    links = pairs.merge(obs, on="event").merge(
        obs.rename(columns={"event": "event_2"}),
        on=["event_2", "network", "station", "phase"],
        suffixes=("", "_2"),
    )
    counts = links.groupby(["event", "event_2"])["travel"].transform("size")
    links = links[counts >= min_links].sort_values(
        ["event", "event_2", "network", "station", "phase"]
    )
    return PickPairs(
        picks,
        travel,
        links["row"].to_numpy(dtype=np.int64),
        links["row_2"].to_numpy(dtype=np.int64),
    )


def catalog_differential_times(
    catalog,
    max_separation: float = 10000.0,
    min_links: int = 1,
) -> pd.DataFrame:
    """
    Differential travel times between event pairs from catalog picks.

    For every pair of events whose reference origins
    (`seis.core.select.preferred_origins()`) are close enough, the
    travel-time differences of the P and S phases picked at the same
    station by both events. A travel time is the pick
    time minus the origin time, exact to the nanosecond before the
    conversion to float; the first pick of a station and phase in an event
    counts. `seis.waveform.correlation_differential_times()` measures the
    same pairs by waveform cross-correlation.

    Parameters
    ----------
    catalog : Catalog or EventTables
        The events and their picks: anything
        `seis.core.tables.to_tables()` accepts.
    max_separation : float, default 10000.0
        Largest distance between the hypocentres of a pair (m, straight
        line on the 6371 km sphere; a missing depth counts as 0).
    min_links : int, default 1
        Pairs with fewer observations are dropped.

    Returns
    -------
    pandas.DataFrame
        One row per observation with the columns ``event_id_1``,
        ``event_id_2``, ``network``, ``station``, ``phase``, ``dt`` (s),
        ``weight``, ``cc`` and ``kind``, ordered by the events' order, then
        network, station and phase. ``weight`` is the mean of the absolute
        values of the two picks' weights, (|w1| + |w2|) / 2 as in HypoDD's
        ph2dt, a pick's weight being its arrival's ``time_weight`` where that
        is set and finite and 1.0 otherwise. Only the averaging was checked
        against ph2dt (which reads its per-pick weights from its input
        file); this is seis's one catalog weight rule. ``cc`` is NaN and
        ``kind`` is ``"ct"``.

    Examples
    --------
    Compute the differential times from the catalog that is relocated, after
    locating: they are relative to its origin times.

    ```python
    import seis.locate.hypoinverse as hypo
    from seis import examples, locate

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = locate.catalog_differential_times(located)
    print(len(dt), list(dt.columns))  # 1824 ['event_id_1', 'event_id_2', ...]
    ```

    More in the [GrowClust guide](../user-guide/growclust.qmd).
    """
    return dt_table(*pick_pairs(catalog, max_separation, min_links))


def event_numbers(catalog) -> dict[str, int]:
    """
    1-based event numbers (catalog order) by event id of the tables: the
    resource id, ``x#2`` for the second event with id ``x`` (as the
    differential time tables name events), and
    ``smi:local/seis/event/<digest>`` (from its content) for an event
    without one. ``catalog`` is an ObsPy or pydantic catalog or event.
    """
    keys = _objects.event_keys(tables.events_of(catalog))
    return {key: i + 1 for i, key in enumerate(keys)}


def max_station_distance(catalog, coords: dict) -> float:
    """
    Largest epicentral distance (m, on the 6371 km sphere) between a
    reference origin of ``catalog`` and a station; ``coords`` maps station
    keys to (latitude, longitude).
    """
    origins = _located(tables.to_tables(catalog))
    if not len(origins) or not coords:
        return 0.0
    lat, lon = np.array(list(coords.values()), dtype=np.float64).reshape(-1, 2).T
    elat = origins["latitude"].to_numpy(dtype=np.float64)
    elon = origins["longitude"].to_numpy(dtype=np.float64)
    best = 0.0
    for i in range(0, len(elat), 4096):  # bounded memory: 4096 x stations
        d = geo.distance(elat[i : i + 4096, None], elon[i : i + 4096, None], lat, lon)
        best = max(best, float(np.nanmax(d, initial=0.0)))
    return best


__all__ = [
    "DT_ALL_COLUMNS",
    "DT_COLUMNS",
    "DT_KINDS",
    "DtEvents",
    "PickPairs",
    "catalog_differential_times",
    "check_differential_times",
    "dt_events",
    "dt_table",
    "event_numbers",
    "growclust_rxcor",
    "max_station_distance",
    "pick_pairs",
    "station_codes",
]
