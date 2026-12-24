"""Events from the detections of several stations (`associate()`)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core import _checks, _warn
from seis.core import tables as T
from seis.core.select import pick_errors, reference_origins, used_picks
from seis.core.times import to_datetime64
from seis.warnings import EventSkippedWarning

#: The columns of `scan()` that are read: text, times and numbers.
_TEXT = ("network", "station", "event_id")
_TIMES = ("time", "event_time")
_NUMBERS = (
    "sampling_rate",
    "statistic",
    "cc",
    "magnitude",
    "magnitude_uncertainty",
    "magnitude_uncertainty_shared",
)

#: What gives event tables as each kind of catalog.
_AS = {"obspy": T.to_catalog, "pydantic": T.to_pydantic, "tables": T.to_tables}


@cite("harris2006", "chambers2015")
def associate(
    detections: pd.DataFrame,
    catalog,
    *,
    min_stations: int = 2,
    max_time_difference: float = 1.0,
):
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
    catalog : Catalog or EventTables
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
    Catalog or EventTables
        The events of the catalog and the new ones after them, as the kind of catalog
        that was given (objects are built from event tables). In the ``events`` table
        ``is_new`` is True for the new ones. A new event has the place of the known one
        that it is most like, without an uncertainty: relocate it. Its time, its P and S
        picks and its magnitude have theirs (one standard deviation). The picks at a
        station are those of the event that the detection is most like, moved in time,
        on their channels.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before.waveforms)
    detections = detect.scan(ex.waveforms, detectors)
    catalog = detect.associate(detections, ex.catalog, min_stations=3)
    print(catalog.events["is_new"].sum())
    ```

    More in the [guide](../user-guide/detect.qmd#events).
    """
    min_stations = _checks.count("min_stations", min_stations)
    width = _checks.positive("max_time_difference", max_time_difference)
    _checks.require_columns(detections, (*_TEXT, *_TIMES, *_NUMBERS), "detections")
    tables = T.to_tables(catalog)
    known = reference_origins(tables).set_index("event_id")
    if known["time"].isna().all():
        raise ValueError(
            "catalog: no event has an origin with a time: locate them first"
        )
    found = _with_origins(detections, known["time"])
    zero = known["time"].min()  # (s from there: sums of whole ns lose digits)
    times = np.sort((known["time"].dropna() - zero).dt.total_seconds().to_numpy())
    found["origin"] = (found["origin"] - zero).dt.total_seconds()
    found["event"] = _coincidences(found, width)
    events = found[found["event"] >= 0].groupby("event")["origin"]
    middle = events.median()[events.size() >= min_stations].sort_values(kind="stable")
    near = (np.searchsorted(times, middle + side) for side in (-width, width))
    middle = middle[np.equal(*near)]
    # (numbered in order of time)
    found = found[found["event"].isin(middle.index)].copy()
    found["event"] = middle.index.get_indexer(found["event"])
    time = zero + pd.to_timedelta(middle.to_numpy(), unit="s")
    made = _new_events(found, time, known, tables) if len(found) else T.EventTables()
    result = T.concat_tables([tables, made])
    is_new = result.events["event_id"].isin(made.events["event_id"])
    result = result.replace(events=result.events.assign(is_new=is_new))
    return _AS[T.object_kind(catalog)](result)


def _with_origins(detections: pd.DataFrame, known: pd.Series) -> pd.DataFrame:
    """The detections with their ``site`` (network and station), the ``origin`` time
    that each gives, without those that give none, and the variance (s²) that its
    ``rounding`` to a sample has. ``known`` has the origin time of each event."""
    found = detections.reset_index(drop=True)
    for name in _TEXT:
        found[name] = _checks.code_text(found[name], f"detections.{name}")
    for name in _TIMES:
        found[name] = to_datetime64(found[name])
    for name in _NUMBERS:
        found[name] = _checks.floats(found[name], f"detections.{name}")
    others = found["event_id"][~found["event_id"].isin(known.index)].unique()
    if len(others):
        raise ValueError(
            f"detections: are like {len(others)} event(s) that the catalog doesn't "
            f"have: {', '.join(others[:5])}"
        )
    later = found["time"] - found["event_time"]
    found["origin"] = found["event_id"].map(known) + later
    found["site"] = found["network"] + "." + found["station"]
    found["rounding"] = 1.0 / (12.0 * found["sampling_rate"] ** 2)
    lost = found["origin"].isna()
    _warn.warn_events(
        EventSkippedWarning,
        "without a time, or like an event without an origin, left out",
        found["event_id"][lost],
        noun="detection(s)",
        count=int(lost.sum()),
    )
    return found[~lost].reset_index(drop=True)


def _coincidences(found: pd.DataFrame, width: float) -> np.ndarray:
    """Which event each detection is of, -1 for those that are of none, as
    another one of its station is."""
    time = found["origin"].to_numpy()
    site = pd.factorize(found["site"])[0]
    quality = found["statistic"].to_numpy()
    of = np.full(len(found), -1)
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
    time: pd.DatetimeIndex,
    known: pd.DataFrame,
    tables: T.EventTables,
) -> T.EventTables:
    """The events of the detections ``found`` at the origin times ``time``: the
    places, picks and type of magnitude are of the ``known`` ones."""
    picks, arrival = _moved_picks(found, used_picks(tables))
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
    types = tables.magnitudes["magnitude_type"].unique()
    rows = T.new_rows(
        "magnitudes",
        "detect",
        event_id=made.events["event_id"].to_numpy()[magnitudes.pop("event")],
        magnitude_type=types[0] if len(types) == 1 else "",
        evaluation_mode="automatic",
        **magnitudes,
    )
    return T.attach(made, {"magnitudes": rows})


def _moved_picks(found: pd.DataFrame, picks: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The ``picks`` that the known events have at the stations that detected one
    like them, moved in time, and the arrivals, which event each is of."""
    picks = picks.assign(stated=pick_errors(picks)[1])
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
    return pd.DataFrame(
        {
            "event": mean.index,
            "mag": mean.to_numpy(),
            "mag_uncertainty": np.sqrt(variance).to_numpy(),
            "station_count": count.to_numpy(dtype=float),
        }
    )
