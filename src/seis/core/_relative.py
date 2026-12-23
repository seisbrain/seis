"""
Differential times and station codes for relative relocation programs.

The differential time table
---------------------------
GrowClust and HypoDD take one table, made by
`catalog_differential_times()`, `seis.locate.hypodd.ph2dt_differential_times()`
and `seis.waveform.correlation_differential_times()`, read from the
programs' files and written by `seis.io`. One row per observation:

Required columns (`DT_COLUMNS`):

- ``event_id_1``, ``event_id_2``: the two events (text ids, as
  `seis.core.tables.to_tables()` gives them).
- ``network``, ``station``, ``location``, ``channel``: the station
  (text); ``location`` and ``channel`` may be ``""``, and are ``""`` where
  the two picks of a pair differ.
- ``phase``: ``"P"`` or ``"S"``.
- ``dt``: the measured differential travel time (s), travel time at event
  1 minus travel time at event 2, as the measurement gave it.
- ``weight``: the a-priori weight of the observation (HypoDD's data
  weight; GrowClust does not read it).

Optional columns (`DT_OPTIONAL`):

- ``cc``: the correlation coefficient, in [-1, 1]. NaN means no
  correlation was measured (a catalog time, or a dt.cc time, whose file
  holds no coefficient), never a failed correlation: a failed correlation
  is not a measurement, and its row is dropped where it is made. GrowClust
  reads ``cc`` (NaN as 1.0) and needs the column.
- ``kind``: ``"ct"`` for a catalog time (HypoDD's dt.ct) or ``"cc"`` for a
  cross-correlation time (dt.cc); where missing, ``"cc"`` where ``cc`` is
  finite, else ``"ct"``.
- ``origin_time_correction``: a correction (s) of the measurement to the
  catalog's origin times, as HypoDD's dt.cc OTC (USGS OFR 01-113). Every
  program uses ``dt - origin_time_correction``
  (`travel_time_differences()`), applied once, when it relocates; NaN or
  missing is no correction.

Provenance columns (`DT_PROVENANCE`), kept by the checks and by every
reader and writer: ``pick_id_1``, ``pick_id_2`` (the picks paired),
``travel_time_1``, ``travel_time_2`` (s, the catalog travel times whose
difference is ``dt``), ``lag`` (s) and ``n_components`` (of a
cross-correlation measurement). No program reads them, except that HypoDD
writes a catalog row's two travel times, where both are given, to its
dt.ct (they must agree with ``dt``; only their difference counts).
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from seis.core import _objects, _warn, geo, select, tables
from seis.core._checks import require_columns
from seis.core._keys import id_strings
from seis.warnings import DifferentialTimeSignWarning, EventSkippedWarning

#: Required columns of a differential time table (see the module
#: docstring): dt is the travel time at event 1 minus the travel time at
#: event 2 (the HypoDD dt.cc convention); weight is the observation's
#: a-priori weight.
DT_COLUMNS = [
    "event_id_1",
    "event_id_2",
    "network",
    "station",
    "location",
    "channel",
    "phase",
    "dt",
    "weight",
]

#: Optional columns read by the programs: the correlation coefficient
#: ``cc`` (NaN: none measured), the ``kind`` of the row (`DT_KINDS`) and
#: the ``origin_time_correction`` (s; `travel_time_differences()`).
DT_OPTIONAL = ["cc", "kind", "origin_time_correction"]

#: Provenance columns, kept as given and read by no program.
DT_PROVENANCE = [
    "pick_id_1",
    "pick_id_2",
    "travel_time_1",
    "travel_time_2",
    "lag",
    "n_components",
]

#: The velocities (m/s) and the length of a degree (m) of `check_sign()`, and
#: the smallest mean (s) of predicted times that says anything (6 mm of way).
_VP, _VS = 6000.0, 3460.0
METRES_PER_DEGREE = np.radians(6371000.0)
_MIN_PREDICTED = 1e-6

#: Every column of a differential time table, in order.
DT_ALL_COLUMNS = [*DT_COLUMNS, *DT_OPTIONAL, *DT_PROVENANCE]

#: The values of ``kind``: catalog ("ct") and cross-correlation ("cc").
DT_KINDS = ("ct", "cc")

#: Text columns of the table (missing values become ``""``).
_TEXT = ("network", "station", "location", "channel")
#: Id columns of the table (resource ids give their id; missing ``""``).
_IDS = ("pick_id_1", "pick_id_2")
#: Float columns besides ``dt``, ``weight`` and ``cc``.
_FLOATS = ("origin_time_correction", "travel_time_1", "travel_time_2", "lag")


def growclust_rxcor(dt: pd.DataFrame) -> np.ndarray:
    """
    GrowClust's rxcor of each differential time: ``cc`` as given, and 1.0
    where NaN (no correlation measured, which counts as fully correlated).
    ``cc`` outside [-1, 1], infinite included, is a ``ValueError``.
    """
    cc = dt["cc"].to_numpy(dtype=np.float64)
    bad = np.flatnonzero(np.abs(cc) > 1.0)  # (infinite included, NaN not)
    if len(bad):
        raise ValueError(
            "cc: must lie in [-1, 1], or be NaN where no correlation was "
            f"measured; {len(bad)} differential time(s) are not, e.g. "
            f"{float(cc[bad[0]])} in row {bad[0]}"
        )
    return np.where(np.isnan(cc), 1.0, cc)


def travel_time_differences(dt: pd.DataFrame) -> np.ndarray:
    """
    The differential travel times a program uses (float64, s): ``dt``
    minus ``origin_time_correction`` where that is given and not NaN (the
    dt.cc convention, DT - OTC; USGS OFR 01-113), else ``dt``. The one
    place the correction is applied.
    """
    values = dt["dt"].to_numpy(dtype=np.float64)
    if "origin_time_correction" not in dt.columns:
        return values
    otc = dt["origin_time_correction"].to_numpy(dtype=np.float64)
    return values - np.where(np.isnan(otc), 0.0, otc)


def check_sign(
    events, stations, event_1, event_2, station, is_s, dt: np.ndarray
) -> None:
    """
    One `DifferentialTimeSignWarning` where differential times ``dt`` (s) run
    against those that the starting locations predict.

    ``events`` are (latitude, longitude, depth) arrays (degrees, m below sea
    level), ``stations`` (latitude, longitude), and the others, one value a time,
    rows of them. Give only times that count in the relocation.

    Of a pair, the event farther from a station arrives later there, by direct and
    by refracted waves, however fast they are. So the times at the stations
    farther from event 1 are compared with those at the stations farther from
    event 2, each weighted with the difference in epicentral distance and both
    sides alike: an error of the origin times cancels, and right times give a
    positive sum whatever the speed at each station. Nothing is said of a pair
    with all stations on one side, nor of one whose events are not at least twice
    as far apart horizontally as in depth: deeper is later by direct waves and
    earlier by refracted ones.

    Starting locations with errors as large as the cluster predict nothing, and
    the correlation of N events scatters around 0: a limit of 3 / sqrt(3 N), or
    0.2 if that is more, lets one or two in a hundred such cases warn.
    """
    if not len(dt):
        return
    used = len(dt)
    (elat, elon, edep), (slat, slon) = events, stations

    def distance(event, lat, lon):
        north = lat - elat[event]
        east = (lon - elon[event] + 180.0) % 360.0 - 180.0
        east = east * np.cos(np.radians(elat[event]))
        return np.hypot(north, east) * METRES_PER_DEGREE

    at = slat[station], slon[station]
    farther = distance(event_1, *at) - distance(event_2, *at)
    farther = farther / np.where(is_s, _VS, _VP)
    pair, _ = pd.factorize(event_1 * len(elat) + event_2)
    count = np.bincount(pair)
    one = np.bincount(pair, np.maximum(farther, 0.0))
    two = np.bincount(pair, np.maximum(-farther, 0.0))
    apart = distance(event_1, elat[event_2], elon[event_2])
    tells = apart > 2.0 * np.abs(edep[event_1] - edep[event_2])
    tells &= (np.minimum(one, two) > _MIN_PREDICTED * count)[pair]
    if not tells.any():
        return
    event_1, event_2, dt, farther, pair = (
        values[tells] for values in (event_1, event_2, dt, farther, pair)
    )
    side = np.where(farther > 0, one[pair], two[pair])
    predicted = farther * np.minimum(one, two)[pair] / side
    observed = dt - (np.bincount(pair, dt, len(count)) / count)[pair]
    norm = np.sqrt((observed @ observed) * (predicted @ predicted))
    linked = np.zeros(len(elat), bool)
    linked[event_1] = linked[event_2] = True
    n = np.count_nonzero(linked)
    if norm > 0 and (r := (observed @ predicted) / norm) < -max(
        3.0 / np.sqrt(3.0 * n), 0.2
    ):
        _warn.warn(
            DifferentialTimeSignWarning,
            f"the {used} cross-correlation differential times run against those "
            f"that the starting locations predict (correlation {r:.2f}): dt must be "
            "the travel time of event 1 less that of event 2. With the sign reversed "
            "the relocated cluster is wrong, yet compact and with small residuals",
        )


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


def _text_column(values: pd.Series) -> pd.api.extensions.ExtensionArray:
    """A text column, missing values as ``""``."""
    if isinstance(values.dtype, pd.StringDtype):
        return values.fillna("").array
    out = values.to_numpy(dtype=object)
    missing = pd.isna(out)
    if missing.any():
        out = np.where(missing, "", out)
    return pd.array(out.astype(str), dtype="str")


def check_differential_times(dt: pd.DataFrame) -> pd.DataFrame:
    r"""
    Validate a differential time table and normalize its columns.

    The table is the one of `seis.locate.catalog_differential_times()`
    (columns in the [io guide](../user-guide/io.qmd#differential-times)).
    Ids become text (ObsPy and pydantic resource ids give their id), the
    station codes text (missing ``""``), ``phase`` P or S (a first
    arrival: ``P``, ``Pg``, ``Pn``...; ``pP``, ``PKP`` and other phases
    are a ``ValueError``), and ``kind`` is filled in: "cc" where ``cc`` is
    finite, else "ct", where not given. No ``cc`` is made up: a table
    without one stays without one.

    Parameters
    ----------
    dt : pandas.DataFrame
        Differential times with the columns ``event_id_1``,
        ``event_id_2``, ``network``, ``station``, ``location``,
        ``channel``, ``phase``, ``dt`` (s, travel time at event 1 minus
        travel time at event 2) and ``weight``; optionally ``cc``
        (correlation coefficient, NaN where none was measured), ``kind``
        ("ct" catalog, "cc" cross-correlation) and
        ``origin_time_correction`` (s), and the provenance columns
        ``pick_id_1``, ``pick_id_2``, ``travel_time_1``,
        ``travel_time_2``, ``lag`` and ``n_components``. Other columns are
        left out.

    Returns
    -------
    pandas.DataFrame
        The table with the required columns, ``kind``, and the optional
        and provenance columns that ``dt`` has, in that order.

    Raises
    ------
    ValueError
        If a required column is missing, a phase is not a P or S first
        arrival, a ``kind`` is not "ct" or "cc", or an
        ``origin_time_correction`` is infinite.

    Notes
    -----
    ``dt`` is a differential travel time at one station and phase,
    event 1 minus event 2, $\mathrm{dt}_k = \tau_k^{1} - \tau_k^{2}$ with
    $\tau$ the travel times (s): HypoDD's dt.cc ``DT = T1 - T2`` and
    GrowClust's ``tdif_fmt`` 12. Every program uses
    $\mathrm{dt}_k - \delta t_\mathrm{OTC}$, where $\delta t_\mathrm{OTC}$
    is ``origin_time_correction`` (0 where missing or NaN), applied once
    when it relocates; this function leaves ``dt`` as given. See
    [About the shared methods](../about/shared_methods.qmd).
    """
    require_columns(dt, DT_COLUMNS, "differential times")
    given = dt["kind"] if "kind" in dt.columns else None
    columns = [c for c in DT_ALL_COLUMNS if c in dt.columns and c != "kind"]
    # (No copy: pandas copies a column on write, and only a few change.)
    out = dt[columns]
    out["event_id_1"] = id_strings(out["event_id_1"])
    out["event_id_2"] = id_strings(out["event_id_2"])
    for c in _TEXT:
        if c in out.columns:
            out[c] = _text_column(out[c])
    for c in _IDS:
        if c in out.columns:
            ids = out[c].astype(object)
            out[c] = id_strings(ids.where(ids.notna(), ""))
    for c in ("dt", "weight", "cc", *_FLOATS):
        if c in out.columns and out[c].dtype != np.float64:
            out[c] = pd.to_numeric(out[c]).astype(np.float64)
    if "n_components" in out.columns:
        # A count: int64, or float64 with NaN where some are missing (as a
        # catalog table joined to a correlation one has them).
        n = pd.to_numeric(out["n_components"]).astype(np.float64)
        whole = np.isfinite(n).all() and (n == np.round(n)).all()
        out["n_components"] = n.astype(np.int64) if whole else n
    if "origin_time_correction" in out.columns:
        otc = out["origin_time_correction"].to_numpy()
        if np.isinf(otc).any():
            raise ValueError("origin_time_correction: must be finite, or NaN for none")
    codes, kinds = select._phase_kind_codes(out["phase"])
    if (kinds == "")[codes].any():
        bad = pd.unique(out["phase"][(kinds == "")[codes]])[:5].tolist()
        raise ValueError(
            "differential time phases must be P or S first arrivals (P, Pg, Pn, "
            "Pb, P* or the same for S; see seis.core.select.FIRST_ARRIVALS), "
            f"not {bad}"
        )
    out["phase"] = pd.array(kinds, dtype="str").take(codes)
    cc = out["cc"] if "cc" in out.columns else pd.Series(np.nan, index=out.index)
    out["kind"] = _dt_kinds(given, cc)
    return out[[c for c in DT_ALL_COLUMNS if c in out.columns]]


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


def _pair_code(values: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """The code of each pair of picks where both have it, else ``""``."""
    a, b = values[p1], values[p2]
    return np.where(a == b, a, "")


def dt_table(picks: pd.DataFrame, travel_times, pick_1, pick_2, weight=None):
    """
    A differential time table (the module docstring) of pairs of picks:
    row ``i`` pairs pick ``pick_1[i]`` with pick ``pick_2[i]`` (positions in
    ``picks``, which has ``event_id``, ``resource_id``, ``network``,
    ``station``, ``location``, ``channel`` and ``phase``, e.g. from
    `seis.core.select.phase_picks()`), at the same network, station and
    phase. ``location`` and ``channel`` are the picks' where both have the
    same, else ``""``. ``dt`` is ``travel_times[pick_1] -
    travel_times[pick_2]`` (seconds, one travel time per pick); ``weight``
    is given per row, or by default the mean of the absolute values of the
    two picks' `seis.core.select.pick_weights()` (from ``time_weight``),
    (|w1| + |w2|) / 2, as HypoDD's ph2dt forms a pair's weight (a negative
    pick weight is its flag to select the reading, not a negative weight;
    OFR 01-113), so a default weight is never negative; ``cc`` is NaN,
    ``kind`` "ct", and ``pick_id_1`` and ``pick_id_2`` are the picks' ids.
    """
    # (Empty lists are float arrays: no positions.)
    p1, p2 = (
        np.asarray(p) if len(p) else np.zeros(0, np.int64) for p in (pick_1, pick_2)
    )
    travel = np.asarray(travel_times, dtype=np.float64)
    if p1.ndim != 1 or p1.shape != p2.shape:
        raise ValueError("pick_1 and pick_2 must be 1-D and of the same length")
    if len(travel) != len(picks):
        raise ValueError("travel_times: must have one value per pick")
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
        raise ValueError("weight: must have one value per pair")
    ids = picks["event_id"].to_numpy(dtype=object)
    pick_ids = picks["resource_id"].to_numpy(dtype=object)

    def text(values):
        return pd.array(np.asarray(values, dtype=object).astype(str), dtype="str")

    return pd.DataFrame(
        {
            "event_id_1": text(ids[p1]),
            "event_id_2": text(ids[p2]),
            "network": text(columns["network"][p1]),
            "station": text(columns["station"][p1]),
            **{
                c: text(_pair_code(picks[c].to_numpy(dtype=object), p1, p2))
                for c in ("location", "channel")
            },
            "phase": text(columns["phase"][p1]),
            "dt": travel[p1] - travel[p2],
            "weight": weight,
            "cc": np.full(len(p1), np.nan),
            "kind": text(["ct"] * len(p1)),
            "pick_id_1": text(pick_ids[p1]),
            "pick_id_2": text(pick_ids[p2]),
        }
    )


class PickPairs(NamedTuple):
    """
    Pairs of picks of nearby events at one station and phase
    (`pick_pairs()`).
    """

    #: The P and S picks of the located events, one of each station and phase
    #: (`seis.core.select.first_picks()`, default index).
    picks: pd.DataFrame
    #: Travel time of each pick (s): pick time minus origin time.
    travel_times: np.ndarray
    #: Position in ``picks`` of each pair's pick of event 1.
    pick_1: np.ndarray
    #: Position in ``picks`` of each pair's pick of event 2.
    pick_2: np.ndarray


def check_pair_options(max_separation, min_observations) -> tuple[float, int]:
    """
    ``max_separation`` (m, not negative) and ``min_observations`` (an
    integer, at least 1) checked: ``TypeError`` for a value of the wrong
    type, ``ValueError`` for one out of range.
    """
    if isinstance(max_separation, bool) or not isinstance(
        max_separation, int | float | np.integer | np.floating
    ):
        raise TypeError(
            f"max_separation: must be a number (m), got {type(max_separation).__name__}"
        )
    if not max_separation >= 0:
        raise ValueError(f"max_separation: must be 0 m or more, got {max_separation}")
    if isinstance(min_observations, bool) or not isinstance(
        min_observations, int | np.integer
    ):
        raise TypeError(
            "min_observations: must be an integer, got "
            f"{type(min_observations).__name__}"
        )
    if min_observations < 1:
        raise ValueError(
            f"min_observations: must be at least 1, got {min_observations}"
        )
    return float(max_separation), int(min_observations)


def pick_pairs(
    catalog, *, max_separation: float = 10000.0, min_observations: int = 1
) -> PickPairs:
    """
    The pairs of picks of `catalog_differential_times()` (whose docstring
    states the rule), which turns them into differential times; waveform
    cross-correlation (`seis.waveform.correlation_differential_times()`)
    measures them. The options are checked (`check_pair_options()`) before
    the catalog is read.

    Returns
    -------
    PickPairs
        The picks, their travel times and the positions of the two picks
        of each pair (int64), ordered by the events' order, then network,
        station and phase; event 1 comes first in the catalog.
    """
    max_separation, min_observations = check_pair_options(
        max_separation, min_observations
    )
    t = tables.to_tables(catalog)
    origins, usable, missing = select.usable_origins(t)
    # Only the depth is missing: worth a warning. An event without a time
    # or an epicentre was never located.
    located = ~(missing["time"] | missing["latitude"] | missing["longitude"])
    _warn.warn_events(
        EventSkippedWarning,
        "without an origin depth left out of the pairs",
        origins["event_id"][located & ~usable],
    )
    origins = origins[usable].set_index("event_id", drop=False)
    if len(origins) < 2:  # no pair, so no picks to read (and to warn of)
        origins = origins.iloc[:0]
    picks = select.timed_picks(select.phase_picks(t.select(origins.index)))
    picks = select.first_picks(picks).reset_index(drop=True)
    none = np.zeros(0, np.int64)
    empty = PickPairs(picks.iloc[:0], np.zeros(0), none, none)
    if not len(origins):
        return empty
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
    depth = origins["depth"].to_numpy(dtype=np.float64)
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
    links = links[counts >= min_observations].sort_values(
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
    *,
    max_separation: float = 10000.0,
    min_observations: int = 1,
) -> pd.DataFrame:
    r"""
    Differential travel times between event pairs from catalog picks.

    The pairs: every two events whose reference origins
    (`seis.core.select.usable_origins()`: they need a time, latitude,
    longitude and depth; events that lack only the depth are left out with an
    `seis.warnings.EventSkippedWarning`) lie within
    ``max_separation`` of each other, with the P and S phases picked at
    the same network and station by both events (the first pick of a
    station and phase in an event counts, `seis.core.select.first_picks()`),
    and at least ``min_observations`` of
    them. This is the rule of every pair selection in seis except
    `seis.locate.hypodd.ph2dt_differential_times()`, which selects as
    HypoDD's ph2dt does; `seis.waveform.correlation_differential_times()`
    measures the same pairs by waveform cross-correlation.

    A travel time is the pick time minus the origin time, exact to the
    nanosecond before the conversion to float.

    Parameters
    ----------
    catalog : Catalog or EventTables
        The events and their picks: anything
        `seis.core.tables.to_tables()` accepts.
    max_separation : float, default 10000.0
        Largest distance between the hypocentres of a pair (m, straight
        line on the 6371 km sphere).
    min_observations : int, default 1
        Pairs with fewer observations are dropped.

    Returns
    -------
    pandas.DataFrame
        One row per observation, ordered by the events' order, then
        network, station and phase: the differential time table of the
        [io guide](../user-guide/io.qmd#differential-times) with the columns
        ``event_id_1``, ``event_id_2``, ``network``, ``station``,
        ``location`` and ``channel`` (the picks', ``""`` where the two
        differ), ``phase``, ``dt`` (s), ``weight``, ``cc`` (NaN),
        ``kind`` (``"ct"``), ``pick_id_1`` and ``pick_id_2``. ``weight``
        is the mean of the absolute values of the two picks' weights,
        (|w1| + |w2|) / 2 as in HypoDD's ph2dt, a pick's weight being its
        arrival's ``time_weight`` where that is set and finite and 1.0
        otherwise. Only the averaging was checked against ph2dt (which
        reads its per-pick weights from its input file); this is seis's
        one catalog weight rule.

    Raises
    ------
    TypeError
        For an option of the wrong type.
    ValueError
        For a negative ``max_separation`` or a ``min_observations``
        below 1 (checked before the catalog is read).

    Warns
    -----
    EventSkippedWarning
        Events whose reference origin has no depth, left out.
    PickSkippedWarning
        Picks left out: rejected, without a time or a station code, or of a
        phase that seis does not know (`seis.core.select.phase_picks()`).
    DuplicatePickWarning
        Second picks of a station and phase in an event, left out.

    Notes
    -----
    With pick times $t_k^{1}$, $t_k^{2}$ of a phase at station $k$ and the
    origin times $t_0^{1}$, $t_0^{2}$ of the two events' reference
    origins,

    $$
    \mathrm{dt}_k = (t_k^{1} - t_0^{1}) - (t_k^{2} - t_0^{2}),
    $$

    the observed travel time of event 1 (the one first in the catalog)
    minus that of event 2, with no origin time correction. The relocation
    programs fit the double difference of Waldhauser & Ellsworth (2000,
    eq. 4), $\mathrm{dt}_k - (T_k(\mathbf{x}_1) + \delta t_0^{1} -
    T_k(\mathbf{x}_2) - \delta t_0^{2})$, with $T_k$ the predicted travel
    times (s) from the two hypocentres and $\delta t_0$ the changes (s) of
    the origin times from the catalog's. See
    [About the shared methods](../about/shared_methods.qmd).

    The table has one row per pick shared by a pair: about the number of
    pairs within ``max_separation`` times the stations and phases they
    share. The pairs grow with the square of the event density (all
    $N (N - 1) / 2$ pairs of $N$ events within ``max_separation`` of each
    other), and so do the table and the relocation's run time: 2,658
    aftershocks with ``max_separation=5000.0`` and ``min_observations=8`` gave
    306,705 pairs and 7.9 million rows, and GrowClust took about 40 s per
    bootstrap resample. For a large catalog, lower ``max_separation``
    (pairs farther apart than a few location errors add little), raise
    ``min_observations`` (8, ph2dt's default) and check ``len()`` on a subset
    first. There is no neighbour limit here:
    `seis.locate.hypodd.ph2dt_differential_times()` stops each event's own
    search at ``max_neighbors`` strong neighbours, nearest first, as ph2dt
    does (an event can still have more partners: the events that chose it
    in their own searches).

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
    links = pick_pairs(
        catalog, max_separation=max_separation, min_observations=min_observations
    )
    return dt_table(*links)


def events_table(catalog) -> pd.DataFrame:
    """
    Build the events table that the relocation programs' ``relocate_tables`` take.

    Parameters
    ----------
    catalog : Catalog, Event, EventTables or Mapping
        Anything `seis.core.tables.to_tables()` reads.

    Returns
    -------
    pandas.DataFrame
        One row per event, in catalog order: ``event_id`` (the tables'
        event ids: an event's resource id, ``x#2`` for the second event
        with id ``x``), ``time`` (``datetime64[ns]``), ``latitude``,
        ``longitude`` and ``depth`` (m below sea level) of each event's
        reference origin (the preferred one, else the last; NaN or NaT
        without one). `seis.locate.growclust.relocate_tables()` and
        `seis.locate.hypodd.relocate_tables()` take it as their events.
    """
    ref = select.reference_origins(tables.to_tables(catalog, read_picks=False))
    return pd.DataFrame(
        {
            "event_id": ref["event_id"].to_numpy(dtype=object),
            "time": ref["time"].to_numpy("datetime64[ns]"),
            **{
                c: ref[c].to_numpy(np.float64)
                for c in ("latitude", "longitude", "depth")
            },
        }
    )


def event_numbers(catalog) -> dict[str, int]:
    """
    1-based event numbers (catalog order) by event id of the tables: the
    resource id, ``x#2`` for the second event with id ``x`` (as the
    differential time tables name events), and
    ``smi:local/seis/tables/event/<digest>`` (from its content) for an event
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
    origins, usable, _ = select.usable_origins(
        tables.to_tables(catalog), ("time", "latitude", "longitude")
    )
    origins = origins[usable]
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
    "DT_OPTIONAL",
    "DT_PROVENANCE",
    "DtEvents",
    "PickPairs",
    "catalog_differential_times",
    "check_differential_times",
    "check_pair_options",
    "dt_events",
    "dt_table",
    "event_numbers",
    "events_table",
    "growclust_rxcor",
    "max_station_distance",
    "pick_pairs",
    "station_codes",
    "travel_time_differences",
]
