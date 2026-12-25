"""
Inputs of `seis.pick.polarity()` from catalogs and pick tables, and its
results written back into the kind of input; the trace of each pick, for
`polarity()` and `refine()`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sized
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis._seis import pick as _pick
from seis.core import _lanes, _objects, _warn
from seis.core import tables as T
from seis.core._checks import code_text
from seis.core.select import NSLC, _hints, check_picks, phase_kind, pick_errors
from seis.core.times import to_datetime64
from seis.warnings import MissingWaveformWarning, PickSkippedWarning
from seis.waveform._xcorr import CHANNELS

#: The ``method_id`` of a pick is this and the name of its method.
METHOD_ID = "smi:local/seis/method/pick/"

#: Those of the picks of `seis.pick.trigger()`.
_TRIGGERS = {METHOD_ID + m for m in _pick.METHODS if m != "filterpicker"}

#: Start of the pick comment that holds the probabilities.
COMMENT_PREFIX = "seis.pick.polarity"

#: A comment written by `polarity()` (other comments are kept).
_GENERATED = re.compile(rf"{re.escape(COMMENT_PREFIX)} \w+: p_up=")

#: The first motions of the binding as QuakeML polarities.
LABELS = {1: "positive", -1: "negative", 0: "undecidable"}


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
        check_picks(picks)
        if not len(picks):
            _warn.warn(PickSkippedWarning, "picks: the table has none")
        return Rows("frame", picks)
    tables = T.to_tables(picks)
    if not len(tables.picks):
        _warn.warn(PickSkippedWarning, "picks: the catalog has none")
    return Rows(T.object_kind(picks), tables.picks, tables)


def _text(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column ``name`` as str ("" where missing or absent), object array."""
    if name not in df:
        return np.full(len(df), "", dtype=object)
    if name in NSLC:
        return code_text(df[name], f"picks.{name}").to_numpy()
    return df[name].astype(object).where(df[name].notna(), "").astype(str).to_numpy()


def pick_labels(df: pd.DataFrame) -> list[str]:
    """``NET.STA.LOC.CHA <time>`` of each pick, for warnings."""
    cols = [_text(df, c) for c in ("network", "station", "location", "channel")]
    times = pd.Series(np.atleast_1d(to_datetime64(df["time"].to_numpy())))
    text = times.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").fillna("no time").tolist()
    return [f"{'.'.join(v)} {t}" for *v, t in zip(*cols, text, strict=True)]


@dataclass
class Plan:
    """The picks to measure: rows, lanes and sample positions."""

    #: Rows of the picks measured.
    rows: np.ndarray
    #: The lanes measured.
    lanes: _lanes.Lanes
    #: Each measured pick's lane (position in ``lanes``).
    trace: np.ndarray
    #: Each measured pick's sample position (fractional).
    index: np.ndarray
    #: Each measured pick's time standard deviation (s, NaN: the default).
    uncertainty: np.ndarray


def warn_unnamed(lanes: _lanes.Lanes, otherwise: str = "") -> None:
    """One `MissingWaveformWarning` counting the lanes without a channel code,
    for what picks by component; ``otherwise`` says how else."""
    if unnamed := int(np.sum(lanes.channel == "")):
        _warn.warn(
            MissingWaveformWarning,
            f"{unnamed} channel(s) left out: they have no channel code, which "
            "gives the component to pick; give the patch the codes, as the text "
            f"coordinate channel{otherwise}",
        )


def not_none(lanes: _lanes.Lanes, components: Iterable[str], waveforms) -> _lanes.Lanes:
    """The ``lanes`` of ``waveforms`` that are of `components`. If there are none,
    a ``ValueError``, but without any waveforms one `MissingWaveformWarning`."""
    if isinstance(waveforms, Sized) and not len(waveforms):
        _warn.if_none(waveforms, "waveforms: there are none", MissingWaveformWarning)
    elif not len(lanes):
        raise ValueError(
            "no channel to pick: the waveforms have none of component "
            + ", ".join(sorted(components))
        )
    return lanes


def p_picks(rows: Rows) -> np.ndarray:
    """
    Whether each pick of ``rows`` is a P pick: by its phase hint, and for
    a catalog by the rule of the other programs
    (`seis.core.select.phase_picks()`: a pick without a hint takes the
    phase of the arrival of its event's reference origin that uses it, and
    one without a station code does not count).
    """
    if rows.tables is None:
        return phase_kind(_text(rows.picks, "phase_hint")) == "P"
    hint, *_ = _hints(rows.tables)
    return (phase_kind(hint) == "P") & (rows.picks["station"] != "").to_numpy()


def components(picks: pd.DataFrame) -> list[str]:
    """
    The trace components (last letters of channel codes) to look for each
    pick on, in order: its own where its channel code has one (three
    letters or more), else by its phase hint (`CHANNELS`:
    P on Z, S on N, E, 1 or 2; none for other hints).
    """
    kind = phase_kind(_text(picks, "phase_hint"))
    return [
        c[-1].upper() if len(c) >= 3 else CHANNELS.get(str(k), "")
        for c, k in zip(_text(picks, "channel"), kind, strict=True)
    ]


def find_lanes(lanes: _lanes.Lanes, picks: pd.DataFrame, rows, letters, window):
    """
    The lane of each pick of ``rows`` (positions in ``picks``): that of the
    pick's station, location and band and instrument codes (where the pick
    has them) which holds the pick's time and, of several records, the
    ``window`` around it (s before and after, of all picks or of each;
    `Lanes.find()`), of the first of
    its component ``letters`` (a str per row) with one. The empty location of a
    pick with a channel code is one too: channels without a location code go
    before the others. Picks that
    several channels hold are left out with one `PickSkippedWarning`.
    Returns the rows found, the lanes that hold them, the position among
    those and the sample position (fractional) of each, and the rows
    without one. Refuses lanes whose codes do not tell them apart
    (`Lanes.check_codes()`).
    """
    ns = np.atleast_1d(to_datetime64(picks["time"])).view(np.int64)
    net, sta, loc, cha = (
        _text(picks, c) for c in ("network", "station", "location", "channel")
    )
    before, after = (np.broadcast_to(w, len(picks)) for w in window)
    found, lane, index, missing, several = [], [], [], [], {}
    for i, wanted in zip(rows, letters, strict=True):
        pick = (net[i], sta[i], loc[i], cha[i], ns[i])
        around = float(before[i]), float(after[i])
        holders = [lanes.find(pick, c, around) for c in wanted]
        if cha[i]:
            own = [[h for h in x if lanes.location[h[0]] == loc[i]] for x in holders]
            holders = own + holders
        held = next(filter(None, holders), [])
        if not held:
            missing.append(i)
        elif len(held) > 1:
            several[i] = ", ".join(sorted(lanes.ids[k] for k, _ in held))
        else:
            found.append(i)
            lane.append(held[0][0])
            index.append(held[0][1])
    labels = pick_labels(picks.iloc[list(several)])
    _warn.warn_events(
        PickSkippedWarning,
        "left unchanged: several channels of their station hold them, and their "
        "codes do not say which; give the picks its codes, or select one of the "
        "channels",
        [f"{pick} ({ids})" for pick, ids in zip(labels, several.values(), strict=True)],
        noun="pick(s)",
    )
    lanes.check_codes(set(lane))
    return (
        np.asarray(found, dtype=np.int64),
        *lanes.used(lane),
        np.asarray(index, dtype=np.float64),
        missing,
    )


def plan(lanes: _lanes.Lanes, given: Rows, window: tuple) -> Plan:
    """
    The P picks of ``given`` (`p_picks()`) but those of a trigger, paired with
    the vertical lane that holds them and the ``window`` around them; the others
    are left out with one `PickSkippedWarning` per reason, those of other
    phases without a word where there is a P pick.
    """
    picks = given.picks
    labels = pick_labels(picks)
    is_p = p_picks(given)
    if not is_p.any():
        _warn.warn_events(
            PickSkippedWarning,
            "left unchanged: none is a P pick, and polarity is measured on these only",
            list(labels),
            noun="pick(s)",
        )
    late = is_p & np.array([m in _TRIGGERS for m in _text(picks, "method_id")], bool)
    _warn.warn_events(
        PickSkippedWarning,
        "left unchanged: picks of a trigger, which come after the first motion: "
        "move them with refine() first",
        [labels[i] for i in np.flatnonzero(late)],
        noun="pick(s)",
    )
    wanted = np.flatnonzero(is_p & ~late)
    rows, used, trace, index, missing = find_lanes(
        lanes, picks, wanted, ["Z"] * len(wanted), window
    )
    _warn.warn_events(
        PickSkippedWarning,
        "left unchanged: no vertical (Z) trace of their station holds them",
        [labels[i] for i in missing],
        noun="pick(s)",
    )
    # as one standard deviation, the sigma of the "pugh" method
    sigma = pick_errors(picks)[1][rows]
    return Plan(
        rows=rows,
        lanes=used,
        trace=trace,
        index=index,
        uncertainty=np.ascontiguousarray(sigma, dtype=np.float64),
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
    picks: pd.DataFrame, p: Plan, r: dict, overwrite: bool, method: str
) -> Results:
    """
    The polarity label and comment of each pick of ``picks`` from the
    binding's result ``r`` for the rows of ``p`` (picks not measured are
    left unchanged with one `PickSkippedWarning` per status). A polarity
    the pick already has (undecidable is none) is kept unless ``overwrite``.
    """
    n = len(picks)
    labels = pick_labels(picks)
    status = np.asarray(r["status"], dtype=np.int64)
    ok = status == 0
    for code in np.unique(status[~ok]):
        _warn.warn_events(
            PickSkippedWarning,
            f"left unchanged: {_pick.POLARITY_STATUS[int(code)]}",
            [labels[i] for i in p.rows[status == code]],
            noun="pick(s)",
        )
    existing = _text(picks, "polarity")
    polarity: list = [None] * n
    comment: list = [None] * n
    p_up, p_down = np.full(n, np.nan), np.full(n, np.nan)
    for row, pol, up, down in zip(
        p.rows[ok],
        np.asarray(r["polarity"])[ok],
        np.asarray(r["p_up"])[ok],
        np.asarray(r["p_down"])[ok],
        strict=True,
    ):
        written = overwrite or existing[row] in ("", LABELS[0])
        if written:
            polarity[row] = LABELS[int(pol)]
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
    """A copy of the pick table with ``polarity``, ``p_up`` and ``p_down``, and
    the probabilities in its ``comments`` where it has those of event tables."""
    out = picks.copy()
    if "polarity" not in out:
        out["polarity"] = pd.array([""] * len(out), dtype="str")
    rows = [i for i, v in enumerate(res.polarity) if v is not None]
    if rows:
        col = out["polarity"].copy()
        if isinstance(col.dtype, pd.CategoricalDtype):
            new = sorted(set(LABELS.values()) - set(col.cat.categories))
            col = col.cat.add_categories(new)
        elif not pd.api.types.is_string_dtype(col.dtype):
            col = col.astype(object)
        col.iloc[rows] = [res.polarity[i] for i in rows]
        out["polarity"] = col
    if "comments" in out and len(out):  # (a column of no lists has another type)
        out["comments"] = [
            tuple(_with_comment(old, text or None))
            if text is not None and isinstance(old, tuple | list)
            else old
            for old, text in zip(out["comments"], res.comment, strict=True)
        ]
    out["p_up"] = res.p_up
    out["p_down"] = res.p_down
    return out


def write_tables(tables: T.EventTables, res: Results) -> T.EventTables:
    """Event tables with the picks' new polarities and comments."""
    picks = write_frame(tables.picks, res).drop(columns=["p_up", "p_down"])
    return tables.replace(picks=picks)


def write_objects(source, rows: Rows, res: Results):
    """The ObsPy or pydantic input with the picks' new polarities and
    comments (`seis.core.tables.update_children()`)."""
    kit = _objects.kit(rows.kind, source)

    def change(rid: str, polarity: str | None, text: str | None):
        """The new attributes of a pick (None: unchanged; a ``text`` of "":
        without its probability comment)."""

        def attributes(pick) -> dict:
            new: dict = {} if polarity is None else {"polarity": polarity}
            if text is not None:
                comment = None
                if text:
                    comment = kit.new(
                        "Comment",
                        resource_id=kit.rid(f"{rid}/comment/polarity"),
                        text=text,
                    )
                new["comments"] = _with_comment(pick.comments, comment)
            return new

        return attributes

    changes: dict[str, dict] = {}
    ids = rows.picks[["event_id", "resource_id"]].itertuples(index=False, name=None)
    for (event, rid), polarity, text in zip(
        ids, res.polarity, res.comment, strict=True
    ):
        if polarity is not None or text is not None:
            changes.setdefault(event, {})[rid] = change(rid, polarity, text)
    return T.update_children(source, "picks", changes)
