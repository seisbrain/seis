"""
Vectorized selections on event tables (`seis.core.tables`): the
reference origin of each event, first-arrival P and S phases
(`FIRST_ARRIVALS`) and their integer codes (`PHASE_CODES`), the one reading
of each event, station and phase that programs use, polarity codes, pick
times relative to a per-event reference, and picks joined to station
coordinates.

A typical pick input for a program::

    from seis.core import select, tables

    t = tables.to_tables(catalog)
    origins = select.preferred_origins(t)                     # one per event
    picks = select.phase_picks(t)                             # P and S only
    picks = select.first_picks(picks)                         # one per station
    picks = select.join_stations(picks, stations)             # + coordinates
    picks["t"] = select.relative_seconds(picks, origins)      # s after origin
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa

from seis.core import _warn
from seis.core._checks import require_columns
from seis.core._keys import isin, keys
from seis.core._uncertainty import standard_deviation
from seis.core.stations import StationLookup, StationsLike
from seis.core.times import seconds_since
from seis.warnings import (
    DuplicatePickWarning,
    EventSkippedWarning,
    PickSkippedWarning,
)


def preferred_origins(tables) -> pd.DataFrame:
    """
    One origin per event that has any: the preferred one, else the last
    one listed, in the order of the events table. The index is the event
    id. The preferred id is looked up among the event's own origins: one
    that names none of them (an id of another event's origin too, which
    ObsPy's ``Event.preferred_origin`` follows) counts as not given.
    """
    origins = tables.origins
    if not len(origins):
        return origins.set_index("event_id", drop=False)
    return _in_event_order(tables, origins.iloc[_preferred_rows(origins)])


def preferred_mechanisms(tables) -> pd.DataFrame:
    """
    One focal mechanism per event that has any: the preferred one, else the
    first one listed (of origins it is the last), in the order of the events
    table. The index is the event id. As in `preferred_origins()`, a
    preferred id that names none of the event's own counts as not given.
    """
    mechanisms = tables.focal_mechanisms
    if not len(mechanisms):
        return mechanisms.set_index("event_id", drop=False)
    # The last one of the rows read backwards is the first one listed.
    mechanisms = mechanisms.iloc[::-1]
    return _in_event_order(tables, mechanisms.iloc[_preferred_rows(mechanisms)])


def _in_event_order(tables, rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` (one per event) in the order of the events table, by event id."""
    events = pd.Index(tables.events["event_id"])
    rows = rows.iloc[np.argsort(events.get_indexer(rows["event_id"]), kind="stable")]
    return rows.set_index("event_id", drop=False)


def preferred_magnitudes(tables) -> pd.Series:
    """
    The magnitude of each event: the preferred one, else the last one
    listed (NaN for an event without), indexed by event id, in the order of
    the events table.
    """
    mags = tables.magnitudes
    if not len(mags):
        return pd.Series(np.nan, index=pd.Index(tables.events["event_id"]))
    best = _preferred_rows(mags)
    values = mags["mag"].to_numpy(dtype=np.float64)[best]
    by_event = pd.Series(values, index=pd.Index(mags["event_id"].iloc[best]))
    return by_event.reindex(pd.Index(tables.events["event_id"]))


def _preferred_rows(rows: pd.DataFrame) -> np.ndarray:
    """
    The position in ``rows`` (``event_id`` and ``preferred`` columns) of
    one row per event id, in event-id order: its preferred row, else the
    last one listed.
    """
    order = pd.DataFrame(
        {
            "event_id": rows["event_id"].to_numpy(),
            "rank": np.where(rows["preferred"].to_numpy(), 1, 0),
            "pos": np.arange(len(rows)),
        }
    ).sort_values(["event_id", "rank", "pos"])
    return order.drop_duplicates("event_id", keep="last")["pos"].to_numpy()


def reference_origins(tables) -> pd.DataFrame:
    """
    The reference origin (`preferred_origins()`) of each row of
    ``tables.events``, in that order and with a default index: missing
    values (NaN, NaT) where an event has none, its ``event_id`` in every
    row, and a bool column ``found`` (whether the event has one).
    """
    ids = tables.events["event_id"]
    ref = preferred_origins(tables)
    pos = pd.Index(ref.index).get_indexer(ids)
    out = ref.reindex(pd.Index(ids)).reset_index(drop=True)
    out["event_id"] = ids.to_numpy()
    out["found"] = pos >= 0
    return out


def usable_origins(
    tables, require=("time", "latitude", "longitude", "depth")
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """
    The reference origin of each event (`reference_origins()`) and whether
    a program can use it.

    Parameters
    ----------
    tables : seis.core.tables.EventTables
        The event tables.
    require : tuple of str
        The columns an origin needs: a time (not NaT) and finite numbers.

    Returns
    -------
    origins : pandas.DataFrame
        `reference_origins()`: one row per event, in the events' order.
    usable : numpy.ndarray
        Whether each has every column of ``require`` (bool).
    missing : dict of numpy.ndarray
        For each column of ``require``, the rows that lack it (bool): all
        of them for an event without an origin.
    """
    origins = reference_origins(tables)
    missing = {
        name: np.isnat(origins[name].to_numpy(dtype="datetime64[ns]"))
        if name == "time"
        else ~np.isfinite(origins[name].to_numpy(dtype=np.float64))
        for name in require
    }
    usable = np.ones(len(origins), dtype=bool)
    for lacks in missing.values():
        usable &= ~lacks
    return origins, usable, missing


def _located_origins(tables) -> pd.DataFrame:
    """The reference origin of each event with a time, latitude, longitude
    and depth (`usable_origins()`), in the events' order and with a default
    index; the other events are left out with one `EventSkippedWarning`."""
    origins, usable, _ = usable_origins(tables)
    _warn.warn_events(
        EventSkippedWarning,
        "have no reference origin with a time, position and depth",
        origins.loc[~usable, "event_id"],
    )
    return origins[usable].reset_index(drop=True)


FIRST_ARRIVALS = {"P": "P", "p": "P", "S": "S", "s": "S"} | {
    f"{kind}{suffix}": kind for kind in "PS" for suffix in "gnbGNB*"
}
"""
The phase hints (stripped of surrounding whitespace) that count as a
first arrival, and their kind: the bare letter in either case (``P``,
``p``, ``S``, ``s``), and the capital letter with a crustal-path suffix
``g``, ``n``, ``b`` or ``*`` in either case (``Pg``, ``Pn``, ``Pb``,
``P*``, ``PG``...). Every other hint is no first arrival: depth phases
(lowercase-first, ``pP``, ``sP``, ``sS``, also ``pg``), reflected,
multiple and core phases (``PP``, ``PcP``, ``ScS``, ``PKP``), and any
other text (``P1``, ``Lg``). All five programs locate or relate events
from local and regional first arrivals, so those picks are left out.
"""


#: The phases that no program locates with, as IASPEI's list of standard names
#: writes them: depth, reflected, multiple, converted and core phases (two or
#: more letters, a capital one among them), and guided and surface waves.
_OTHER_PHASES = re.compile(
    r"(?=.*[PSK])[pPsS][pPsSKIJcimgnbw']+(?:ab|ac|bc|df|diff?|pre)?"
    r"|Lg|Rg|L[QR]?|R|G|T"
)


def phase_kind(hints) -> np.ndarray:
    """
    Return the kind of each phase hint: ``"P"``, ``"S"`` or ``""``.

    The kind is the hint's in `FIRST_ARRIVALS` once stripped of
    surrounding whitespace (``Pg``, ``Pn``, ``P*`` ... are ``"P"``), else
    ``""``: a phase no program uses (``pP``, ``PKP``, ``?``, empty or
    missing hints).

    Parameters
    ----------
    hints : array_like of str
        Phase hints, e.g. the ``phase_hint`` column of a pick table.

    Returns
    -------
    numpy.ndarray
        ``"P"``, ``"S"`` or ``""`` for each hint (object array).

    Examples
    --------
    ```python
    from seis.core import select

    select.phase_kind(["P", "Sg", "pP", ""])  # ['P', 'S', '', '']
    ```
    """
    codes, kinds = _phase_kind_codes(hints)
    return kinds[codes]


def _phase_kind_codes(hints) -> tuple[np.ndarray, np.ndarray]:
    """
    `phase_kind()` factorized: ``(codes, kinds)`` with
    ``kinds[codes]`` the phase kind of each hint, worked out once per
    distinct hint (a missing hint has code -1, the last kind, "").
    """
    if not isinstance(hints, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        hints = np.asarray(hints, dtype=object)
    arrow = _arrow_strings(hints)
    if arrow is not None:
        return _arrow_phase_codes(arrow)
    codes, uniques = pd.factorize(hints)
    text = pd.Series(np.asarray(uniques, dtype=object), dtype=object).astype(str)
    kinds = text.str.strip().map(FIRST_ARRIVALS).fillna("").to_numpy(dtype=object)
    return codes, np.append(kinds, "").astype(object)


def _arrow_strings(values):
    """The one pyarrow string array behind ``values`` (pandas ``str``), else None."""
    array = getattr(values, "array", values)
    if not (
        isinstance(array.dtype, pd.StringDtype) and array.dtype.storage == "pyarrow"
    ):
        return None
    chunked = array.__arrow_array__()
    return chunked.combine_chunks() if chunked.num_chunks != 1 else chunked.chunk(0)


#: The kinds that `_arrow_phase_codes()` codes refer to.
_KINDS = np.array(["P", "S", ""], dtype=object)


def _byte_tables() -> np.ndarray:
    """
    `FIRST_ARRIVALS` as codes into `_KINDS` by a hint's length
    (0, 1, 2, or 3 for longer), first byte and last byte, flattened
    (``length << 16 | first << 8 | last``), or 3 where the hint starts or
    ends with a byte that may be stripped (ASCII whitespace as
    ``str.strip`` takes it, and every non-ASCII byte, which may belong to
    a Unicode space): those take the general rule.
    """
    codes = np.full((4, 256, 256), 2, np.int8)
    for hint, kind in FIRST_ARRIVALS.items():
        b = hint.encode("ascii")
        codes[len(b), b[0], b[-1]] = "PS".index(kind)
    strip = np.zeros(256, bool)
    strip[[ord(c) for c in " \t\n\v\f\r\x1c\x1d\x1e\x1f"]] = True
    strip[0x80:] = True
    edge = strip[:, None] | strip[None, :]
    codes[2:][:, edge] = 3  # (one byte: stripped empty, or not UTF-8)
    return codes.ravel()


_BYTE_CODES = _byte_tables()


def _arrow_phase_codes(array) -> tuple[np.ndarray, np.ndarray]:
    """
    `_phase_kind_codes()` of a pyarrow string array from the bytes of
    each string (no Python object per row): its length, first and last
    byte give its code (`_byte_tables()`); only hints that start or
    end with a byte that may be stripped take the general rule, once per
    distinct hint.
    """
    n = len(array)
    _, offsets_buf, data_buf = array.buffers()
    width = np.int64 if pa.types.is_large_string(array.type) else np.int32
    offsets = np.frombuffer(offsets_buf, dtype=width)[
        array.offset : array.offset + n + 1
    ]
    data = np.frombuffer(data_buf, dtype=np.uint8) if data_buf is not None else None
    if data is None or not len(data):
        return np.full(n, 2, np.int8), _KINDS
    # key = min(length, 3) << 16 | first byte << 8 | last byte, in place.
    key = np.diff(offsets)
    np.minimum(key, 3, out=key)
    if array.null_count:  # (a null's bytes, if any, are not its value)
        key *= array.is_valid().to_numpy(zero_copy_only=False)
    key = key.astype(np.int32)
    np.left_shift(key, 16, out=key)
    # (Gathered without a mask, clipped: the bytes of an empty string are
    # not used.)
    key |= np.left_shift(data.take(offsets[:-1], mode="clip"), 8, dtype=np.int32)
    key |= data.take(offsets[1:] - 1, mode="clip")
    codes = _BYTE_CODES.take(key)
    other = np.flatnonzero(codes == 3)
    if len(other):
        hints = array.take(pa.array(other)).dictionary_encode()
        kinds = phase_kind(np.asarray(hints.dictionary.to_pylist(), dtype=object))
        lookup = np.where(kinds == "P", 0, np.where(kinds == "S", 1, 2))
        codes[other] = lookup[hints.indices.to_numpy()]
    return codes, _KINDS


def pick_weights(time_weight) -> np.ndarray:
    """
    A pick's weight (float64): its arrival's ``time_weight`` where finite,
    else 1.0 (seis's one catalog weight rule).
    """
    w = np.asarray(time_weight, dtype=np.float64)
    return np.where(np.isfinite(w), w, 1.0)


PHASE_CODES = MappingProxyType({"P": 0, "S": 1})
"""
Integer codes of the phases in every array interface of seis
(``*_arrays`` functions): 0 for P, 1 for S. A program whose original
numbers them otherwise (GrowClust's 1 and 2) converts internally.
"""


def phase_codes(phases) -> np.ndarray:
    """
    The `PHASE_CODES` code (int64) of each phase, ``"P"`` or ``"S"`` in
    either case; ``ValueError`` for any other value.
    """
    upper = pd.Series(phases, dtype=str).str.upper()
    codes = upper.map(PHASE_CODES)
    if codes.isna().any():
        bad = pd.unique(upper[codes.isna()])
        raise ValueError(f"phases: must be 'P' or 'S', got {bad[:5].tolist()}")
    return codes.to_numpy(dtype=np.int64)


POLARITY_CODES = {"positive": 1, "negative": -1, "undecidable": 0, "": 0}
"""Integer codes of pick polarities."""


def polarity_codes(polarity) -> np.ndarray:
    """+1 (positive), -1 (negative) or 0 (undecidable or missing), int8."""
    values = pd.Series(np.asarray(polarity, dtype=object)).fillna("").astype(str)
    return values.map(POLARITY_CODES).fillna(0).to_numpy(dtype=np.int8)


def derived_uncertainty(uncertainty, lower, upper) -> np.ndarray:
    """
    One time uncertainty per pick from its QuantityError fields (float64
    arrays, NaN where missing): ``uncertainty`` where it is not NaN, else
    the mean of ``lower`` and ``upper`` when both are given, else the one
    that is given, else NaN. NaN therefore means missing, never invalid.

    Values are not validated here, but an invalid one is never hidden: a
    negative bound (including -inf) makes the result the smaller bound
    (negative), not a mean that may look valid (-0.1 and 0.3 give -0.1,
    not 0.1; +inf and -inf give -inf, not NaN), and a +inf bound gives
    +inf. A program that rejects negative or infinite uncertainties thus
    sees every pick that has one.
    """
    unc = np.asarray(uncertainty, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    has_lo, has_hi = ~np.isnan(lo), ~np.isnan(hi)
    with np.errstate(invalid="ignore"):  # (inf and -inf: NaN, replaced below)
        # Halves first: the sum of two large finite values would overflow.
        mean = 0.5 * lo + 0.5 * hi
    mean = np.where((lo < 0) | (hi < 0), np.minimum(lo, hi), mean)
    side = np.where(has_lo & has_hi, mean, np.where(has_lo, lo, hi))
    return np.where(np.isnan(unc), side, unc)


def _reference_arrivals(tables, *, one_per_pick: bool = True) -> pd.DataFrame:
    """
    The arrivals of each event's reference origin (`preferred_origins()`),
    with ``one_per_pick`` the last one of each event and pick.
    """
    arrivals = tables.arrivals
    if not len(arrivals):
        return arrivals
    ref = preferred_origins(tables)
    # (event, origin) keys: origin ids may repeat across events.
    arr = arrivals[
        isin(
            keys(arrivals, "event_id", "origin_id"),
            keys(ref, "event_id", "resource_id"),
        )
    ]
    if not one_per_pick:
        return arr
    # Arrivals name picks of their own event only.
    return arr.drop_duplicates(["event_id", "pick_id"], keep="last")


def _hints(tables) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The phase hint of each pick of ``tables``, for one without a hint the
    phase of the arrival of its event's reference origin that uses it, and
    that arrival's time weight and id (NaN and "" without one).
    """
    picks = tables.picks
    hint = picks["phase_hint"].to_numpy(dtype=object)
    weight = np.full(len(picks), np.nan)
    arrival_id = np.full(len(picks), "", dtype=object)
    if len(tables.arrivals):
        arr = _reference_arrivals(tables)
        pos = pd.Index(keys(arr, "event_id", "pick_id")).get_indexer(
            keys(picks, "event_id", "resource_id")
        )
        hit = pos >= 0
        missing = hit & (hint == "")
        hint = hint.copy()
        hint[missing] = arr["phase"].to_numpy(dtype=object)[pos[missing]]
        weight[hit] = arr["time_weight"].to_numpy()[pos[hit]]
        arrival_id[hit] = arr["resource_id"].to_numpy(dtype=object)[pos[hit]]
    return hint, weight, arrival_id


def rejected(picks: pd.DataFrame) -> np.ndarray:
    """
    Whether each pick of a pick table was rejected: its
    ``evaluation_status`` is ``"rejected"`` (no pick of a table without that
    column was).
    """
    if "evaluation_status" not in picks:
        return np.zeros(len(picks), dtype=bool)
    return (picks["evaluation_status"].astype(object) == "rejected").to_numpy()


def warn_rejected(names: pd.Series) -> None:
    """One `seis.warnings.PickSkippedWarning` counting the rejected picks, one
    of ``names`` each."""
    _warn.warn_events(
        PickSkippedWarning,
        "with the evaluation_status rejected left out",
        names,
        noun="pick(s)",
        count=len(names),
    )


def _keep(picks: pd.DataFrame, hint: np.ndarray, kind: np.ndarray, phases):
    """
    Whether each pick, of the phase ``hint`` and its ``kind``
    (`phase_kind()`), is one of ``phases`` that a program can use. The
    others are counted in one `seis.warnings.PickSkippedWarning` for each
    reason: rejected, without a station code, of a phase that seis does not
    know. Those of a known phase that was not asked for (``pP``) are not.
    """
    asked = np.isin(kind, list(phases))
    bad = rejected(picks)
    named = picks["station"].to_numpy(dtype=object) != ""
    warn_rejected(seed_ids(picks[asked & bad]))
    lost = picks[asked & ~bad & ~named]
    _warn.warn_events(
        PickSkippedWarning,
        "without a station code left out",
        lost["event_id"] + " " + lost["phase_hint"],
        noun="pick(s)",
        count=len(lost),
    )
    other = pd.Series(hint[(kind == "") & ~bad], dtype=object).fillna("").astype(str)
    names = {h: h.strip() for h in other.unique()}
    unknown = [h for h, name in names.items() if not _OTHER_PHASES.fullmatch(name)]
    _warn.warn_events(
        PickSkippedWarning,
        "left out, as seis knows no such phase",
        [repr(names[h]) for h in unknown],
        noun="pick(s)",
        count=int(other.isin(unknown).sum()),
    )
    return asked & ~bad & named


def _pick_table(picks: pd.DataFrame) -> pd.DataFrame:
    """A pick table without events (a picker's, or one read from a file) with
    every column that `phase_picks()` reads."""
    require_columns(picks, ("station", "phase_hint"), "picks")
    text = (*NSLC, "event_id", "phase_hint")
    errors = ("uncertainty", "lower_uncertainty", "upper_uncertainty")
    new = {
        c: picks[c].astype(object).fillna("").astype(str) for c in text if c in picks
    }
    empty = {c: "" for c in text} | {c: np.nan for c in errors}
    return picks.assign(**{c: v for c, v in empty.items() if c not in picks}, **new)


def phase_picks(tables, phases=("P", "S"), *, arrivals: bool = True) -> pd.DataFrame:
    """
    The picks of the given phases, with a ``phase`` column (P or S, by
    `phase_kind()`: first arrivals only, so ``pP``, ``PKP`` and other
    hints outside `FIRST_ARRIVALS` are left out). A pick without a
    phase hint takes the phase of an arrival of its event's reference
    origin (`preferred_origins()`) that uses it, written into its
    ``phase_hint``; with ``arrivals`` that arrival's ``time_weight`` and
    ``arrival_id`` are joined too (NaN and "" without one). Rejected picks
    (``evaluation_status``) and picks without a station code are left out.

    The time errors are those of the picks table, as given
    (``uncertainty``, ``lower_uncertainty``, ``upper_uncertainty``, NaN
    where missing), for a program that keeps its own rule; the column
    ``derived_uncertainty`` holds one value per pick by the shared rule
    (`derived_uncertainty()`: the uncertainty, else the mean of both
    bounds, else the one bound given, else NaN for missing; a negative or
    infinite value given stays visible as negative or infinite).

    It is the one pick table of seis: every program reads its picks with it,
    and most of them use one reading of each station and phase, the one that
    `first_picks()` keeps.

    Parameters
    ----------
    tables : seis.core.tables.EventTables or pandas.DataFrame
        The event tables (`seis.core.tables.to_tables()` of a catalog), or a
        pick table without events: at least ``station`` and ``phase_hint``.
    phases : tuple of str, default ("P", "S")
        The phase kinds of the picks to keep.
    arrivals : bool, default True
        Join the ``time_weight`` and ``arrival_id`` of each pick's arrival.

    Returns
    -------
    pandas.DataFrame
        The kept rows of ``tables.picks`` (a new index), with ``phase``,
        ``derived_uncertainty`` and, with ``arrivals``, ``time_weight`` and
        ``arrival_id``.

    Warns
    -----
    PickSkippedWarning
        Rejected picks, picks without a station code, and picks with a phase
        hint that is no name of a phase (``?``, ``iP``, none at all): one
        warning for each, which counts them. Other phases (``pP``, ``PKP``,
        ``Lg``) are left out without one.

    Examples
    --------
    >>> from seis import examples
    >>> from seis.core import select
    >>> tables = examples.make_synthetic(n_events=2).catalog
    >>> sorted(set(select.phase_picks(tables)["phase"]))
    ['P', 'S']
    """
    if isinstance(tables, pd.DataFrame):
        tables = SimpleNamespace(picks=_pick_table(tables), arrivals=())
    hint, weight, arrival_id = _hints(tables)
    kind = phase_kind(hint)
    picks = tables.picks
    keep = _keep(picks, hint, kind, phases)
    out = picks[keep].copy()
    out["derived_uncertainty"] = pick_errors(out)[0]
    out["phase_hint"] = pd.array(hint[keep].astype(str), dtype="str")
    out["phase"] = pd.array(kind[keep].astype(str), dtype="str")
    if arrivals:
        out["time_weight"] = weight[keep]
        out["arrival_id"] = pd.array(arrival_id[keep], dtype="str")
    return out.reset_index(drop=True)


def first_picks(picks: pd.DataFrame) -> pd.DataFrame:
    """
    The one reading of each event, station and phase that programs use: the
    first listed.

    A station is a network and station code, whatever the location and
    channel, and a phase is P or S, so that of a ``Pg`` and a ``Pn`` of one
    station the first counts. A program leaves out what it cannot use (picks
    without a time, or at stations without coordinates) before it calls this.

    Parameters
    ----------
    picks : pandas.DataFrame
        Picks of `phase_picks()`, in the order of the catalog.

    Returns
    -------
    pandas.DataFrame
        The rows kept, in the same order and with their index.

    Warns
    -----
    DuplicatePickWarning
        The other picks, counted.

    Examples
    --------
    >>> from seis import examples
    >>> from seis.core import select, to_tables
    >>> tables = to_tables(examples.make_synthetic(n_events=2).catalog)
    >>> picks = select.phase_picks(tables)
    >>> len(select.first_picks(picks)) == len(picks)
    True
    """
    again = picks.duplicated(["event_id", "network", "station", "phase"])
    extra = picks[again]
    _warn.warn_events(
        DuplicatePickWarning,
        "left out (the first P and the first S pick of an event at a station are used)",
        extra["event_id"] + " " + extra["phase"] + " " + seed_ids(extra),
        noun="duplicate pick(s)",
        count=len(extra),
    )
    return picks[~again]


def timed_picks(picks: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``picks`` with a time; one
    `seis.warnings.PickSkippedWarning` counts the others."""
    timed = picks["time"].notna()
    lost = picks[~timed]
    _warn.warn_events(
        PickSkippedWarning,
        "without a time left out",
        lost["resource_id"],
        noun="pick(s)",
        count=len(lost),
    )
    return picks[timed]


def used_picks(tables, phases=("P", "S")) -> pd.DataFrame:
    """The picks of `phase_picks()` with a time, one for each event, station
    and phase (`first_picks()`), without those that have a time weight of 0 in
    the location of their event."""
    picks = first_picks(timed_picks(phase_picks(tables, phases)))
    return picks[picks["time_weight"] != 0.0]


def pick_errors(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The time error of each pick, for the programs that weight picks by it.

    Parameters
    ----------
    rows : pandas.DataFrame
        The picks, with the columns ``uncertainty``, ``lower_uncertainty``,
        ``upper_uncertainty`` (s) and ``confidence_level`` (%); a column
        that is absent counts as missing.

    Returns
    -------
    reported : numpy.ndarray
        The error as given (s, `derived_uncertainty()`), NaN where missing.
    sigma : numpy.ndarray
        The same as one standard deviation (s), converted from its
        confidence level; NaN where missing, 0 where given as 0.
    invalid : numpy.ndarray
        Whether the standard deviation is infinite or negative: an error of
        the pick, not a missing value.
    """

    def column(name: str) -> np.ndarray:
        if name not in rows:
            return np.full(len(rows), np.nan)
        return pd.to_numeric(rows[name], errors="coerce").to_numpy(dtype=np.float64)

    reported = derived_uncertainty(
        *(column(c) for c in ("uncertainty", "lower_uncertainty", "upper_uncertainty"))
    )
    sigma = standard_deviation(reported, column("confidence_level"))
    return reported, sigma, np.isinf(sigma) | (sigma < 0)


@dataclass(frozen=True)
class LocatedPicks:
    """
    The P and S picks of the events of a catalog with their receivers, for a
    program that locates events with them (`located_picks()`).
    """

    #: `phase_picks()` with ``event``, the row in ``tables.events`` of each
    #: pick's event, and ``listed``, the pick's position among the P and S
    #: picks; sorted by event, each event's picks in table order.
    picks: pd.DataFrame
    #: The channels of the stations (`seis.core.stations.StationLookup`).
    channels: pd.DataFrame
    #: The row in ``channels`` of each pick's receiver, -1 without
    #: coordinates.
    receiver: np.ndarray
    #: The picks' errors, as `pick_errors()` gives them.
    reported: np.ndarray
    sigma: np.ndarray
    #: Why each pick cannot be used: ``"time"``, ``"station"`` or
    #: ``"uncertainty"``, the first that applies; ``""`` for a usable pick.
    problem: np.ndarray

    @property
    def usable(self) -> np.ndarray:
        """Whether each pick can be used."""
        return self.problem == ""

    def warn(self, skipped: type[Warning], missing: type[Warning]) -> None:
        """
        Name the picks that cannot be used: those without a time or with an
        invalid uncertainty in one warning of the class ``skipped``, the
        channels without coordinates in one of the class ``missing``.
        """
        lost = self.picks[self.problem == "station"]
        _warn.warn_events(
            missing,
            "without coordinates, their picks are left out",
            sorted(set(seed_ids(lost))),
            noun="channel(s)",
        )
        ids = self.picks["resource_id"].to_numpy(dtype=object)
        bad = self.problem == "uncertainty"
        level = self.picks["confidence_level"].to_numpy(dtype=np.float64)
        names = [f"{r} (no time)" for r in ids[self.problem == "time"]]
        names += [
            f"{r} (time uncertainty {u}{'' if np.isnan(p) else f' at {p} %'})"
            for r, u, p in zip(ids[bad], self.reported[bad], level[bad], strict=True)
        ]
        _warn.warn_events(
            skipped,
            "without a time or with an infinite or negative time uncertainty left out",
            names,
            noun="pick(s)",
            count=len(names),
        )


def located_picks(tables, stations: StationsLike, *, phases=("P", "S")) -> LocatedPicks:
    """
    The picks of the given phases with their receivers and errors, and which
    of them a location can use: those with a time, a receiver with
    coordinates (`seis.core.stations.StationLookup`, at the pick's time) and
    no infinite or negative uncertainty. `LocatedPicks.warn()` names the
    others.

    Parameters
    ----------
    tables : seis.core.tables.EventTables
        The event tables (`seis.core.tables.to_tables()` of a catalog).
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Anything `seis.core.stations.channel_table()` reads.
    phases : tuple of str, default ("P", "S")
        The phase kinds of the picks to keep (`phase_picks()`).

    Returns
    -------
    LocatedPicks
        Every pick of the phases, in event order.
    """
    picks = phase_picks(tables, phases, arrivals=False)
    picks["event"] = pd.Index(tables.events["event_id"]).get_indexer(picks["event_id"])
    picks = picks.assign(listed=np.arange(len(picks)))
    picks = picks.iloc[np.argsort(picks["event"].to_numpy(), kind="stable")]
    lookup = StationLookup(stations)
    receiver = lookup.resolve(picks, picks["time"])
    reported, sigma, invalid = pick_errors(picks)
    return LocatedPicks(
        picks=picks,
        channels=lookup.channels,
        receiver=receiver,
        reported=reported,
        sigma=sigma,
        problem=np.select(
            [picks["time"].isna(), receiver < 0, invalid],
            ["time", "station", "uncertainty"],
            default="",
        ),
    )


def offsets(event, n_events: int) -> np.ndarray:
    """
    The int64 offsets of rows grouped by event: rows of event ``i`` are
    ``offsets[i]:offsets[i + 1]`` when ``event`` (each row's event, 0 to
    ``n_events - 1``) is sorted.
    """
    counts = np.bincount(np.asarray(event, dtype=np.int64), minlength=n_events)
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


def relative_seconds(rows: pd.DataFrame, reference, column: str = "time") -> np.ndarray:
    """
    Seconds of ``rows[column]`` after the reference time of each row's
    event (exact to the nanosecond before the conversion to float).
    ``reference`` maps event ids to times: a DataFrame indexed by event id
    with a ``time`` column (e.g. `preferred_origins()`), or a Series.
    Rows of events without a reference give NaN.
    """
    ref = reference["time"] if isinstance(reference, pd.DataFrame) else reference
    pos = pd.Index(ref.index).get_indexer(rows["event_id"])
    times = np.append(
        np.asarray(ref.to_numpy(), dtype="datetime64[ns]"), np.datetime64("NaT", "ns")
    )
    ref_times = times[pos]  # -1 (no reference) picks the NaT appended last
    return seconds_since(rows[column].to_numpy(), ref_times)


NSLC = ("network", "station", "location", "channel")
"""The channel columns of picks and stations."""


def seed_ids(rows: pd.DataFrame) -> pd.Series:
    """
    Return the SEED id ``NET.STA.LOC.CHA`` of each row.

    Parameters
    ----------
    rows : pandas.DataFrame
        Rows with ``network``, ``station``, ``location`` and ``channel``
        columns (text, ``""`` where unknown), e.g. a pick table.

    Returns
    -------
    pandas.Series
        The SEED id of each row, with the index of ``rows``.
    """
    net, sta, loc, cha = (rows[c] for c in NSLC)
    return net + "." + sta + "." + loc + "." + cha


def join_stations(
    rows: pd.DataFrame, stations: StationsLike, *, how: str = "inner"
) -> pd.DataFrame:
    """
    ``rows`` (with network, station, location and channel columns, and
    optionally ``time``) joined to the coordinates of their receivers
    (latitude, longitude, elevation in m above sea level, depth in m of
    burial below the ground surface), found by
    `seis.core.stations.StationLookup`: the first listed channel that fits
    the row's codes and is open at its ``time``, else the first of its
    station (with an `seis.warnings.AdjustedWarning` where others are
    at different positions). ``how="inner"`` drops
    rows without coordinates (see `missing_stations()` to warn about them),
    ``"left"`` keeps them with NaN. ``stations`` may be a channel table
    (`seis.core.stations.channel_table()`), used as is: build it once
    for several joins.
    """
    if how not in ("inner", "left"):
        raise ValueError(f"how: must be 'inner' or 'left', got {how!r}")
    times = rows["time"] if "time" in rows.columns else None
    out, pos = StationLookup(stations).join_with_positions(rows, times)
    if how == "inner":
        out = out[pos >= 0].reset_index(drop=True)
    return out


def missing_stations(rows: pd.DataFrame, stations: StationsLike) -> list[str]:
    """
    Return the stations of ``rows`` that ``stations`` has no coordinates for.

    Receivers are found as every program finds them
    (`seis.core.stations.StationLookup`); programs leave the picks of
    these stations out with a `seis.warnings.MissingStationWarning`.

    Parameters
    ----------
    rows : pandas.DataFrame
        Rows with ``network``, ``station``, ``location`` and ``channel``
        columns, and optionally ``time``, e.g. a pick table.
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Anything `seis.core.stations` reads: an inventory, or a station or
        channel table (`seis.core.channel_table()`).

    Returns
    -------
    list of str
        The ``NET.STA`` codes, each once, in the order of ``rows``.
    """
    joined = join_stations(rows, stations, how="left")
    lost = joined[joined["latitude"].isna()]
    return list(dict.fromkeys(lost["network"] + "." + lost["station"]))


__all__ = [
    "FIRST_ARRIVALS",
    "NSLC",
    "PHASE_CODES",
    "POLARITY_CODES",
    "LocatedPicks",
    "derived_uncertainty",
    "first_picks",
    "join_stations",
    "located_picks",
    "missing_stations",
    "offsets",
    "phase_codes",
    "phase_kind",
    "phase_picks",
    "pick_errors",
    "pick_weights",
    "polarity_codes",
    "preferred_magnitudes",
    "preferred_mechanisms",
    "preferred_origins",
    "reference_origins",
    "rejected",
    "relative_seconds",
    "seed_ids",
    "timed_picks",
    "usable_origins",
    "used_picks",
    "warn_rejected",
]
