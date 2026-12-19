"""
Inputs of `seis.pick.polarity()` from catalogs and pick tables, and its
results written back into the kind of input; the trace of each pick, for
`polarity()` and `refine()`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis.core import _objects
from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._keys import id_string
from seis.core._uncertainty import standard_deviation
from seis.core.select import derived_uncertainty, phase_kind, phase_picks
from seis.core.times import to_datetime64
from seis.pick._warnings import PickSkippedWarning
from seis.waveform._xcorr import CHANNELS, _Lookup

#: Start of the pick comment that holds the probabilities.
COMMENT_PREFIX = "seis.pick.polarity"

#: A comment written by `polarity()` (other comments are kept).
_GENERATED = re.compile(rf"{re.escape(COMMENT_PREFIX)} \w+: p_up=")

_LABELS = {1: "positive", -1: "negative", 0: "undecidable"}


@dataclass
class Rows:
    """The picks of an input, as one table, and where it came from."""

    #: The input kind: ``"frame"`` (a pick table), or that of
    #: `seis.core.tables.object_kind()`.
    kind: str
    #: One row per pick (pick schema columns).
    picks: pd.DataFrame
    #: The tables of a catalog input (None for a pick table).
    tables: T.EventTables | None = None


def read_picks(picks) -> Rows:
    """The picks of a pick table or of anything `to_tables()` reads."""
    if isinstance(picks, pd.DataFrame):
        need = ("network", "station", "time", "phase_hint")
        missing = [c for c in need if c not in picks]
        if missing:
            raise ValueError(f"picks: a pick table needs the columns {missing}")
        return Rows("frame", picks)
    kind = T.check_input(picks)
    tables = T.to_tables(picks, need_origin=False)
    return Rows(kind, tables.picks, tables)


def _text(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column ``name`` as str ("" where missing or absent), object array."""
    if name not in df:
        return np.full(len(df), "", dtype=object)
    return df[name].astype(object).where(df[name].notna(), "").astype(str).to_numpy()


def _float(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)


def pick_labels(df: pd.DataFrame) -> list[str]:
    """``NET.STA.LOC.CHA <time>`` of each pick, for warnings."""
    cols = [_text(df, c) for c in ("network", "station", "location", "channel")]
    times = pd.Series(np.atleast_1d(to_datetime64(df["time"].to_numpy())))
    text = times.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").fillna("no time").tolist()
    return [f"{'.'.join(v)} {t}" for *v, t in zip(*cols, text, strict=True)]


@dataclass
class Plan:
    """The picks to measure: rows, traces and sample positions."""

    #: Rows of the picks measured.
    rows: np.ndarray
    #: The traces measured (positions in the split stream).
    traces: list
    #: Each measured pick's trace (position in ``traces``).
    trace: np.ndarray
    #: Each measured pick's sample position (fractional).
    index: np.ndarray
    #: Each measured pick's time standard deviation (s, NaN: the default).
    uncertainty: np.ndarray


def p_picks(rows: Rows) -> np.ndarray:
    """
    Whether each pick of ``rows`` is a P pick: by its phase hint, and for
    a catalog by the rule of the other programs
    (`seis.core.select.phase_picks()`: a pick without a hint takes the
    phase of the arrival of its event's reference origin that uses it).
    """
    if rows.tables is None:
        return phase_kind(_text(rows.picks, "phase_hint")) == "P"
    # (Unchecked: the extra ``_row`` column, which `replace()` would drop,
    # maps the picks phase_picks() keeps back to the rows.)
    picks = rows.picks.assign(_row=np.arange(len(rows.picks)))
    tables = T.EventTables._trusted(
        {**rows.tables._stored(), "picks": picks}, rows.tables.unread
    )
    out = np.zeros(len(rows.picks), dtype=bool)
    out[phase_picks(tables, ("P",), arrivals=False)["_row"].to_numpy()] = True
    return out


def components(picks: pd.DataFrame) -> list[str]:
    """
    The trace components (last letters of channel codes) to look for each
    pick on, in order: its own where its channel code has one (three
    letters or more), else by its phase hint (`seis.waveform.CHANNELS`:
    P on Z, S on N, E, 1 or 2; none for other hints).
    """
    kind = phase_kind(_text(picks, "phase_hint"))
    return [
        c[-1].upper() if len(c) >= 3 else CHANNELS.get(str(k), "")
        for c, k in zip(_text(picks, "channel"), kind, strict=True)
    ]


def find_traces(traces: list, picks: pd.DataFrame, rows, letters):
    """
    The trace of each pick of ``rows`` (positions in ``picks``): the
    first of its component ``letters`` (a str per row) with a trace of
    the pick's station, location and band and instrument codes (where the
    pick has them) that holds the pick's time (`_Lookup`, as
    `seis.waveform.correlation_differential_times()` finds them); a trace
    of exactly the pick's location (an empty one too) before one of
    another location for a pick without one.
    Returns the rows found, their traces (positions in ``traces``) and
    sample positions (fractional), and the rows without one.
    """
    times = np.atleast_1d(to_datetime64(picks["time"]))
    ns = times.view(np.int64)
    net, sta, loc, cha = (
        _text(picks, c) for c in ("network", "station", "location", "channel")
    )
    lookup = _Lookup(traces)
    found, trace, index, missing = [], [], [], []
    for i, wanted in zip(rows, letters, strict=True):
        k, x = -1, np.nan
        pick = (net[i], sta[i], loc[i], cha[i], ns[i])
        # A trace of the pick's own location first (an empty location is a
        # location too), then of any location where the pick has none.
        tries = [(c, exact) for exact in (True, False) for c in wanted]
        for letter, exact in [] if np.isnat(times[i]) else tries:
            k, x = lookup.find(pick, letter, exact_location=exact)
            if k >= 0:
                break
        if k < 0:
            missing.append(i)
            continue
        found.append(i)
        trace.append(k)
        index.append(x)
    return (
        np.asarray(found, dtype=np.int64),
        np.asarray(trace, dtype=np.int64),
        np.asarray(index, dtype=np.float64),
        missing,
    )


def plan(traces: list, given: Rows) -> Plan:
    """
    The P picks of ``given`` (`p_picks()`) paired with the vertical trace
    that holds them; the others are left out with one
    `PickSkippedWarning` per reason.
    """
    picks = given.picks
    labels = pick_labels(picks)
    is_p = p_picks(given)
    aw.warn_events(
        PickSkippedWarning,
        "left unchanged: not P picks (polarity is measured on P picks only)",
        [labels[i] for i in np.flatnonzero(~is_p)],
        noun="pick(s)",
    )
    wanted = np.flatnonzero(is_p)
    rows, found, index, missing = find_traces(
        traces, picks, wanted, ["Z"] * len(wanted)
    )
    aw.warn_events(
        PickSkippedWarning,
        "left unchanged: no vertical (Z) trace of their station holds them",
        [labels[i] for i in missing],
        noun="pick(s)",
    )
    used, trace = np.unique(found, return_inverse=True)
    # as one standard deviation, the sigma of the "pugh" method
    unc = standard_deviation(
        derived_uncertainty(
            *(
                _float(picks, c)[rows]
                for c in ("uncertainty", "lower_uncertainty", "upper_uncertainty")
            )
        ),
        _float(picks, "confidence_level")[rows],
    )
    return Plan(
        rows=rows,
        traces=[traces[k] for k in used],
        trace=np.ascontiguousarray(trace, dtype=np.int64),
        index=np.asarray(index, dtype=np.float64),
        uncertainty=np.ascontiguousarray(unc, dtype=np.float64),
    )


@dataclass
class Results:
    """New values per pick row (None: unchanged)."""

    polarity: list
    p_up: np.ndarray
    p_down: np.ndarray
    #: The probability comment ("": remove an earlier one).
    comment: list


def results(
    picks: pd.DataFrame, p: Plan, r: dict, status_text, overwrite: bool, method: str
) -> Results:
    """
    The polarity label and comment of each pick of ``picks`` from the
    binding's result ``r`` for the rows of ``p`` (picks not measured are
    left unchanged with one `PickSkippedWarning` per status). A polarity
    the pick already has is kept unless ``overwrite``.
    """
    n = len(picks)
    labels = pick_labels(picks)
    status = np.asarray(r["status"], dtype=np.int64)
    for code in np.unique(status[status != 0]):
        aw.warn_events(
            PickSkippedWarning,
            f"left unchanged: {status_text[int(code)]}",
            [labels[i] for i in p.rows[status == code]],
            noun="pick(s)",
        )
    existing = _text(picks, "polarity")
    polarity: list = [None] * n
    comment: list = [None] * n
    p_up, p_down = np.full(n, np.nan), np.full(n, np.nan)
    ok = status == 0
    for row, pol, up, down in zip(
        p.rows[ok],
        np.asarray(r["polarity"])[ok],
        np.asarray(r["p_up"])[ok],
        np.asarray(r["p_down"])[ok],
        strict=True,
    ):
        written = overwrite or not existing[row]
        if written:
            polarity[row] = _LABELS[int(pol)]
        p_up[row], p_down[row] = up, down
        if not np.isnan(up):
            comment[row] = f"{COMMENT_PREFIX} {method}: p_up={up:.6f} p_down={down:.6f}"
        elif written:  # no probabilities for the new polarity
            comment[row] = ""
    return Results(polarity, p_up, p_down, comment)


def _with_comment(old, new) -> list:
    """The comments ``old`` (texts, or objects with a ``text``) without an
    earlier probability comment, then ``new`` (None: none)."""
    kept = [c for c in old if not _GENERATED.match(str(getattr(c, "text", c) or ""))]
    return kept if new is None else [*kept, new]


def write_frame(picks: pd.DataFrame, res: Results) -> pd.DataFrame:
    """A copy of the pick table with ``polarity``, ``p_up`` and ``p_down``."""
    out = picks.copy()
    if "polarity" not in out:
        out["polarity"] = pd.array([""] * len(out), dtype="str")
    rows = [i for i, v in enumerate(res.polarity) if v is not None]
    if rows:
        col = out["polarity"].copy()
        if isinstance(col.dtype, pd.CategoricalDtype):
            new = sorted(set(_LABELS.values()) - set(col.cat.categories))
            col = col.cat.add_categories(new)
        elif not pd.api.types.is_string_dtype(col.dtype):
            col = col.astype(object)
        col.iloc[rows] = [res.polarity[i] for i in rows]
        out["polarity"] = col
    out["p_up"] = res.p_up
    out["p_down"] = res.p_down
    return out


def write_tables(tables: T.EventTables, res: Results) -> T.EventTables:
    """Event tables with the picks' new polarities and comments."""
    picks = write_frame(tables.picks, res).drop(columns=["p_up", "p_down"])
    comments = picks["comments"].to_numpy(dtype=object).copy()
    for i, text in enumerate(res.comment):
        if text is not None:
            comments[i] = tuple(_with_comment(comments[i], text or None))
    picks["comments"] = comments
    return tables.replace(picks=picks)


def write_objects(source, rows: Rows, res: Results):
    """
    The ObsPy or pydantic input with the picks' new polarities and
    comments: changed picks are shallow copies, every event and the
    catalog shallow copies with lists of their own, as for the other
    programs' results. The input is not changed.
    """
    picks = rows.picks
    changes: dict[str, dict[str, tuple]] = {}
    for i in range(len(picks)):
        pol, text = res.polarity[i], res.comment[i]
        if pol is not None or text is not None:
            key, rid = picks["event_id"].iat[i], picks["resource_id"].iat[i]
            changes.setdefault(key, {})[rid] = (pol, text)
    k = _objects.kit(rows.kind)
    events = T.events_of(source)
    relink = rows.kind == "obspy"
    if relink:
        # The caller's references keep naming the caller's picks; the
        # output's name the copies (as `seis.core.tables.output_results`).
        for event in events:
            T._pin_references(event)
    out = []
    for event, key in zip(events, _objects.event_keys(events), strict=True):
        found = changes.get(key)
        if not found:
            out.append(_objects.updated(event, _objects.own_lists(event)))
            continue
        new_picks = []
        ids = _objects.child_ids(event.picks, key, "pick")
        for pick, rid in zip(event.picks, ids, strict=True):
            if rid not in found:
                new_picks.append(pick)
                continue
            # The tables hold the first pick of an id: consumed once.
            pol, text = found.pop(rid)
            updates = {} if pol is None else {"polarity": pol}
            if text is not None:
                comment = (
                    k.new(
                        "Comment",
                        resource_id=k.rid(f"{rid}/comment/polarity"),
                        text=text,
                    )
                    if text
                    else None
                )
                updates["comments"] = _with_comment(pick.comments, comment)
            new_picks.append(_objects.updated(pick, updates))
        updates = {"picks": new_picks}
        if relink:
            # Copies of the objects referring to the picks (origins with
            # their arrivals), and preferred ids bound to the copies.
            T._relink(event, updates)
            for name, column in T.PREFERRED.items():
                current = id_string(getattr(event, column))
                if name in updates and current:
                    updates[column] = k.rid(current)
        updates = _objects.own_lists(event, updates)
        target = _objects.updated(event, updates)
        if relink:
            T._bind_references(target, updates, {})
        out.append(target)
    if len(events) == 1 and events[0] is source:  # one Event
        return out[0]
    return _objects.updated(source, _objects.own_lists(source, {"events": out}))
