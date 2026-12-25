"""Events from the detections of several stations (`associate()`)."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core import _checks, _objects, _warn, select
from seis.core import tables as T
from seis.core._keys import is_event
from seis.core.times import to_datetime64
from seis.warnings import DataSkippedWarning, EventSkippedWarning

#: The columns of `scan()` that are read: text, times and numbers.
_TEXT = ("network", "station", "event_id", "magnitude_type")
_TIMES = ("time", "event_time")
_NUMBERS = (
    "sampling_rate",
    "statistic",
    "cc",
    "magnitude",
    "magnitude_uncertainty",
    "magnitude_uncertainty_shared",
)


class Association(NamedTuple):
    """What `associate()` finds."""

    #: The catalog with the new events.
    catalog: Any


@cite("harris2006", "chambers2015")
def associate(
    detections: pd.DataFrame,
    catalog,
    *,
    min_stations: int = 2,
    max_time_difference: float = 1.0,
) -> Association:
    """
    Join the detections of several stations into events.

    Detections belong together that give the same origin time, by the known event that
    each is most like. Those at the time of an event of the catalog are that event, all
    others are new ones.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detections of `scan()`, all or some of the rows. Join those of several scans,
        such as one for each day, with `pandas.concat()`, and call this function once.
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The known events, with their origins and picks: those that the detectors were
        made of, also if you have located them since, or a larger catalog that has
        them.
    min_stations : int, default 2
        Fewest stations of an event. With the records of one station give 1.
    max_time_difference : float, default 1.0
        How far apart (s) the origin times that the stations of an event give may be.
        Detections within it of an event of the catalog are that event.

    Returns
    -------
    catalog : Catalog or EventTables
        A copy of the catalog, of its kind. The known events come first, with ``is_new``
        reset to False in the ``events`` table, then the new ones, for which it is True.
        A new event has the place of the known one that it is most like, without an
        uncertainty: relocate it. Its time, its P and S picks and its magnitude have
        theirs (one standard deviation). The picks at a station are those of the event
        that the detection is most like, moved in time, on their channels.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before.waveforms)
    detections = detect.scan(ex.waveforms, detectors)
    catalog = detect.associate(detections, ex.catalog, min_stations=3).catalog
    print(catalog.events["is_new"].sum())
    ```

    More in the [guide](../user-guide/detect.qmd#events).
    """
    min_stations = _checks.count("min_stations", min_stations)
    width = _checks.positive("max_time_difference", max_time_difference)
    _checks.require_columns(detections, (*_TEXT, *_TIMES, *_NUMBERS), "detections")
    tables = T.to_tables(catalog)
    if not len(detections):
        what = "detections: there are none, so no event is added"
        _warn.warn(DataSkippedWarning, what)
    origins, usable, _ = select.usable_origins(tables)
    if len(detections) and not usable.any():
        raise ValueError(
            "catalog: no event has an origin with a time, position and depth: locate "
            "them first"
        )
    _warn.warn_events(
        EventSkippedWarning,
        "have no reference origin with a time, position and depth",
        origins["event_id"][~usable],
    )
    known = origins[usable].set_index("event_id")
    found = _with_origins(detections, known["time"], tables)
    stations = found["site"].nunique()
    if 0 < stations < min_stations:
        _warn.warn(
            EventSkippedWarning,
            f"the detections are of {stations} station(s), fewer than min_stations="
            f"{min_stations}, so they make no event: min_stations=1 makes events of "
            "those of a single station",
        )
    width = np.timedelta64(round(1e9 * width), "ns")
    found["event"] = _coincidences(found, width)
    # (s from the first of each event: sums of whole ns lose digits)
    first = found.groupby("event")["origin"].min()
    after = found["origin"] - first.reindex(found["event"]).to_numpy()
    found["origin"] = after.dt.total_seconds()
    events = found.groupby("event")["origin"]
    time = first + pd.to_timedelta(events.median().to_numpy(), unit="s")
    time = time[events.size() >= min_stations].sort_values(kind="stable")
    # (an event is known by its time, also without a place)
    times = origins["time"].dropna().sort_values()
    earlier = times.searchsorted(time - width)
    time = time[earlier == times.searchsorted(time + width, "right")]
    # (numbered in order of time)
    found = found[found["event"].isin(time.index)].copy()
    found["event"] = time.index.get_indexer(found["event"])
    made = _new_events(found, time, known, tables) if len(found) else T.EventTables()
    return Association(_joined(catalog, tables, made))


def _with_origins(
    detections: pd.DataFrame, known: pd.Series, tables: T.EventTables
) -> pd.DataFrame:
    """The detections with their ``site`` (network and station), the ``origin`` time
    that each gives, without those that give none, and the variance (s²) that its
    ``rounding`` to a sample has. ``known`` has the origin times of the events of the
    ``tables`` that can be used."""
    found = detections.reset_index(drop=True)
    for name in _TEXT:
        found[name] = _checks.code_text(found[name], f"detections.{name}")
    for name in _TIMES:
        found[name] = to_datetime64(found[name])
    for name in _NUMBERS:
        found[name] = _checks.floats(found[name], f"detections.{name}")
    found["site"] = found["network"] + "." + found["station"]
    events, picks = tables.events["event_id"], tables.picks
    others = found["event_id"][~found["event_id"].isin(events)].unique()
    if len(others):
        raise ValueError(
            f"detections: are like {len(others)} event(s) that the catalog doesn't "
            f"have: {', '.join(others[:5])}"
        )
    picked = picks["network"] + "." + picks["station"]
    others = found["site"][~found["site"].isin(picked)].unique()
    if len(others):
        raise ValueError(
            f"detections: are of {len(others)} station(s) at which the catalog has no "
            f"pick: {', '.join(others[:5])} (codes read as numbers? read a CSV file "
            "with dtype=str, na_filter=False)"
        )
    later = found["time"] - found["event_time"]
    _warn.warn_events(
        EventSkippedWarning,
        "without a time left out, at",
        found["site"][later.isna()],
        noun="detection(s)",
        count=int(later.isna().sum()),
    )
    found["origin"] = known.reindex(found["event_id"]).to_numpy() + later
    found["rounding"] = 1.0 / (12.0 * found["sampling_rate"] ** 2)
    return found[found["origin"].notna()].reset_index(drop=True)


def _coincidences(found: pd.DataFrame, width: np.timedelta64) -> np.ndarray:
    """Which event each detection is of, NaN for those that are of none, as
    another one of its station is."""
    time = found["origin"].to_numpy()
    site = pd.factorize(found["site"])[0]
    quality = found["statistic"].to_numpy()
    of = np.full(len(found), np.nan)
    order = np.argsort(time, kind="stable")
    apart = np.flatnonzero(np.diff(time[order]) > width) + 1
    number = 0
    for left in np.split(order, apart):
        while len(left):
            ends = np.searchsorted(time[left], time[left] + width, "right")
            spans = [left[i:end] for i, end in enumerate(ends.tolist())]
            best = max(
                spans, key=lambda x: (len(set(site[x].tolist())), quality[x].sum())
            )
            # (of two detections of a station the better one counts)
            ranked = best[np.argsort(-quality[best], kind="stable")]
            of[ranked[np.unique(site[ranked], return_index=True)[1]]] = number
            number += 1
            left = left[~np.isin(left, best)]
    return of


def _new_events(
    found: pd.DataFrame,
    time: pd.Series,
    known: pd.DataFrame,
    tables: T.EventTables,
) -> T.EventTables:
    """The events of the detections ``found`` at the origin times ``time``: the
    places and picks are of the ``known`` ones."""
    picks, arrival = _moved_picks(found, select.used_picks(tables))
    events = found.groupby("event")
    like = found.assign(like=found["cc"] ** 2).groupby(["event", "event_id"])["like"]
    like = like.sum().unstack().idxmax(axis=1)
    place = known.loc[like]
    origins = T.new_rows(
        "origins",
        "detect",
        time=time.to_numpy("datetime64[ns]"),
        # (of one station there is no scatter)
        time_uncertainty=np.sqrt(
            events["origin"].var() + events["rounding"].mean()
        ).to_numpy(),
        latitude=place["latitude"].to_numpy(),
        longitude=place["longitude"].to_numpy(),
        depth=place["depth"].to_numpy(),
        evaluation_mode=["automatic"] * len(like),
        associated_station_count=events.size().to_numpy(dtype=float),
        comments=[f"the place of {event}, the most similar event" for event in like],
    )
    made = T.new_events("detect", origins, picks, **arrival)
    magnitudes = _magnitudes(found)
    if not len(magnitudes):
        return made
    rows = T.new_rows(
        "magnitudes",
        "detect",
        event_id=made.events["event_id"].to_numpy()[magnitudes.pop("event")],
        evaluation_mode="automatic",
        **magnitudes,
    )
    return T.attach(made, {"magnitudes": rows})


def _moved_picks(found: pd.DataFrame, picks: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The ``picks`` that the known events have at the stations that detected one
    like them, moved in time, and the arrivals, which event each is of."""
    picks = picks.assign(stated=select.pick_errors(picks)[1])
    on = ["event_id", "network", "station"]
    rows = found.merge(picks, on=on, suffixes=("_found", ""))
    rows = rows.sort_values(["event", "network", "station", "phase"])
    made = T.new_rows(
        "picks",
        "detect",
        time=(rows["time_found"] + (rows["time"] - rows["event_time"])).to_numpy(),
        uncertainty=np.sqrt(rows["stated"] ** 2 + rows["rounding"]).to_numpy(),
        phase_hint=rows["phase"].to_numpy(),
        evaluation_mode=["automatic"] * len(rows),
        **{
            name: rows[name].to_numpy()
            for name in ("network", "station", "location", "channel")
        },
    )
    return made, {
        "arrival_origin": rows["event"].to_numpy(),
        "arrival_pick": np.arange(len(rows)),
        "phase": rows["phase"].to_numpy(),
    }


def _magnitudes(found: pd.DataFrame) -> pd.DataFrame:
    """The magnitude of each ``event`` that has one, from its stations."""
    found = found[found["magnitude"].notna()]
    # The noise is another one at each station, but the events that the
    # magnitudes are from are the same, or nearly so.
    shared = found["magnitude_uncertainty_shared"] ** 2
    noise = found["magnitude_uncertainty"] ** 2 - shared
    # (hardly any, of records without noise)
    weight = 1.0 / np.maximum(noise, 1e-6)
    event = found["event"]
    total = weight.groupby(event).sum()
    mean = (weight * found["magnitude"]).groupby(event).sum() / total
    count = weight.groupby(event).size()
    # As much as the stations say, or more where they differ by more.
    spread = weight * (found["magnitude"] - event.map(mean)) ** 2
    ratio = spread.groupby(event).sum() / np.maximum(count - 1, 1)
    variance = np.maximum(ratio, 1.0) / total + shared.groupby(event).mean()
    kind = found["magnitude_type"].groupby(event)
    return pd.DataFrame(
        {
            "event": mean.index,
            "magnitude": mean.to_numpy(),
            "magnitude_type": kind.first().where(kind.nunique() == 1, "").to_numpy(),
            "magnitude_uncertainty": np.sqrt(variance).to_numpy(),
            "station_count": count.to_numpy(dtype=float),
        }
    )


def _joined(catalog, tables: T.EventTables, made: T.EventTables):
    """A copy of the ``catalog`` of these ``tables`` with the events ``made`` after its
    own: they alone are marked as new."""
    marked = np.flatnonzero(tables.events["is_new"])
    if len(marked):
        tables = tables.replace(events=tables.events.assign(is_new=False))
    made = made.replace(events=made.events.assign(is_new=True))
    both, kind = T.concat_tables([tables, made]), T.object_kind(catalog)
    if kind == "tables":
        return both
    kit, out = _objects.kit(kind, catalog), T.output_results(catalog, tables, {})
    out = kit.catalog([out]) if is_event(out) else out
    for i in marked:
        kit.set_own(out.events[i], "is_new", 0.0)
    out.events.extend(_objects.build_events(made, kit))
    return out
