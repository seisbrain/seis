"""Events from the detections of several stations (`associate()`)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core import _checks, _warn
from seis.core import tables as T
from seis.core.select import (
    first_picks,
    phase_picks,
    pick_errors,
    reference_origins,
    timed_picks,
)
from seis.core.tables import EventTables
from seis.warnings import EventSkippedWarning

from ._detectors import Detectors, magnitude_variance

_NEEDED = ("detector", "time", "event_id", "cc", "magnitude", "magnitude_uncertainty")


@cite("harris2006", "chambers2015")
def associate(
    detections: pd.DataFrame,
    detectors: Detectors,
    *,
    min_stations: int = 2,
    max_time_difference: float = 1.0,
) -> EventTables:
    r"""
    Make events of the detections that several stations have of one origin time.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detections of `scan()`, all or some of the rows.
    detectors : Detectors
        The detectors that they are of.
    min_stations : int, default 2
        The fewest stations of an event.
    max_time_difference : float, default 1.0
        How far the origin times that the stations of an event give may be
        apart (s). Detections within it of an event of the catalog are that
        event.

    Returns
    -------
    seis.core.tables.EventTables
        The catalog of the detectors, as it was, and the new events after it,
        for relocation and statistics. A new event has

        - the median of the times that its stations give, with their scatter
          as the uncertainty (one standard deviation);
        - the place of the event that it is most like, without an uncertainty:
          relocate it;
        - the picks of P and S that the events of its detectors have, but for
          those that their location gave no weight, moved to it and to the
          instrument that detected it, with uncertainties;
        - a magnitude, the mean of its stations weighted by their
          uncertainties, if the events of the detectors have some.

    Raises
    ------
    ValueError
        For detections of other detectors, and parameters out of their range.

    Warns
    -----
    EventSkippedWarning
        Events of the detectors without an origin: detections that are like
        them have no origin time, and count for nothing.

    See Also
    --------
    seis.waveform.correlation_differential_times : Differential times of the
        events by cross-correlation.
    seis.locate.hypodd.relocate : Relocation with them.

    Notes
    -----
    A detection at time $t$ that is most like event $e$ has the origin time
    $t - (r_e - o_e)$, where $r_e$ is the reference time of $e$ at the station
    and $o_e$ its origin time. Of all times the one is taken first within
    ``max_time_difference`` of which most stations have a detection, and of as
    many the one with the largest statistics; and so on with those that are
    left.

    A pick is that of the detection and the mean of what the picks of the
    detector's events are after their reference times. Its uncertainty is one
    standard deviation, from how these differ, from their own uncertainties and
    from the sampling interval.

    Examples
    --------
    ```python
    import seis.waveform as wf
    from seis import detect, examples

    ex = examples.make_swarm()
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, ex.waveforms)
    detections = detect.scan(ex.waveforms, detectors)
    events = detect.associate(detections, detectors, min_stations=3)
    print(len(ex.catalog.events), len(events.events))
    ```
    """
    if min_stations < 1:
        raise ValueError(f"min_stations: must be at least 1, got {min_stations}")
    width = _checks.positive("max_time_difference", max_time_difference)
    _checks.require_columns(detections, _NEEDED, "detections")
    catalog = detectors.catalog
    found = _with_origins(detections, detectors)
    if not len(found):
        return catalog
    known = reference_origins(catalog).set_index("event_id")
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
    if not len(found):
        return catalog
    picks, arrival = _moved_picks(found, detectors)
    events = found.groupby("event")
    like = found.assign(like=found["cc"] ** 2).groupby(["event", "event_id"])["like"]
    like = like.sum().unstack().idxmax(axis=1)
    place = known.loc[like]
    count = events.size().to_numpy(dtype=float)
    origins = T.new_rows(
        "origins",
        "detect",
        time=(zero + pd.to_timedelta(middle.to_numpy(), unit="s")).to_numpy(
            "datetime64[ns]"
        ),
        # (of one station there is no scatter)
        time_uncertainty=events["origin"].std().to_numpy(),
        latitude=place["latitude"].to_numpy(),
        longitude=place["longitude"].to_numpy(),
        depth=place["depth"].to_numpy(),
        evaluation_mode=["automatic"] * len(like),
        associated_station_count=count,
        comments=[f"the place of {event}, the most similar event" for event in like],
    )
    made = T.new_events("detect", origins, picks, **arrival)
    magnitudes = _magnitudes(found, detectors)
    if len(magnitudes):
        names = made.events["event_id"].to_numpy()[magnitudes.pop("event")]
        rows = T.new_rows("magnitudes", "detect", event_id=names, **magnitudes)
        made = T.attach(made, {"magnitudes": rows})
    return T.concat_tables([catalog, made])


def _with_origins(detections: pd.DataFrame, detectors: Detectors) -> pd.DataFrame:
    """The detections with their ``site`` (network and station) and the
    ``origin`` time that each gives, without those that give none."""
    table, events = detectors.table, detectors.events
    found = detections.reset_index(drop=True)
    if not found["detector"].isin(table.index).all():
        raise ValueError("detections: are of other detectors than these")
    time = reference_origins(detectors.catalog).set_index("event_id")["time"]
    after = events["time"] - events["event_id"].map(time)
    after.index = pd.MultiIndex.from_frame(events[["detector", "event_id"]])
    like = pd.MultiIndex.from_frame(found[["detector", "event_id"]])
    if not like.isin(after.index).all():
        raise ValueError("detections: are like events that their detectors don't have")
    found["origin"] = found["time"] - after[like].to_numpy()
    codes = table.loc[found["detector"], ["network", "station"]]
    found["site"] = (codes["network"] + "." + codes["station"]).to_numpy()
    lost = found["origin"].isna()
    _warn.warn_events(
        EventSkippedWarning,
        "of the detectors without an origin: detections like them left out",
        found["event_id"][lost],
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


def _moved_picks(
    found: pd.DataFrame, detectors: Detectors
) -> tuple[pd.DataFrame, dict]:
    """The picks of the events that were found, and the arrivals, which event
    each is of."""
    table, codes = detectors.table, ["network", "station"]
    picks = first_picks(timed_picks(phase_picks(detectors.catalog, ("P", "S"))))
    picks = picks[picks["time_weight"] != 0.0]
    picks["stated"] = pick_errors(picks)[1] ** 2
    events = detectors.events[["detector", "event_id", "time"]]
    of = [*codes, "location", "instrument", "components", "sampling_rate"]
    events = events.join(table[of], on="detector")
    picks = picks.drop(columns="location")
    picks = events.merge(picks, on=["event_id", *codes], suffixes=("_of", ""))
    picks["after"] = (picks["time"] - picks["time_of"]).dt.total_seconds()
    # One row for each detector and phase, on the component of its first event.
    groups = picks.groupby(["detector", "phase"])
    first = groups[[*of, "channel"]].first().reset_index("phase")
    first["channel"] = [
        instrument + _component(channel[-1:], components, phase)
        for instrument, channel, components, phase in zip(
            *(first[c] for c in ("instrument", "channel", "components", "phase")),
            strict=True,
        )
    ]
    first = first.set_index("phase", append=True)
    first["after"] = groups["after"].mean()
    scatter = groups["after"].var().fillna(0.0)
    stated = groups["stated"].mean() / groups.size()
    first["uncertainty"] = np.sqrt(
        scatter + stated + 1.0 / (12.0 * first["sampling_rate"] ** 2)
    )
    rows = found[["event", "detector", "time"]].merge(
        first.reset_index(), on="detector"
    )
    rows = rows.sort_values(["event", "network", "station", "phase"])
    made = T.new_rows(
        "picks",
        "detect",
        time=(rows["time"] + pd.to_timedelta(rows["after"], unit="s"))
        .dt.as_unit("ns")
        .to_numpy(),
        phase_hint=rows["phase"].to_numpy(),
        evaluation_mode=["automatic"] * len(rows),
        **{
            name: rows[name].to_numpy()
            for name in (*codes, "location", "channel", "uncertainty")
        },
    )
    return made, {
        "arrival_origin": rows["event"].to_numpy(),
        "arrival_pick": np.arange(len(rows)),
        "phase": rows["phase"].to_numpy(),
    }


def _component(picked: str, components: str, phase: str) -> str:
    """The component for a pick on one that another instrument may have had: the
    same, else the vertical one for P and a horizontal one for S, if any."""
    if picked and picked in components:
        return picked
    return components[-1] if phase == "P" else components[0]


def _magnitudes(found: pd.DataFrame, detectors: Detectors) -> pd.DataFrame:
    """The magnitude of each ``event`` that has one, from its stations."""
    found = found[found["magnitude"].notna()]
    # The noise is another one at each station, but the events that the
    # magnitudes are from are the same, or nearly so.
    n_events = detectors.table["n_events"][found["detector"]].to_numpy()
    shared = magnitude_variance(detectors) / n_events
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
    common = pd.Series(shared, found.index).groupby(event).mean()
    variance = np.maximum(ratio, 1.0) / total + common
    types = detectors.catalog.magnitudes["magnitude_type"].unique()
    return pd.DataFrame(
        {
            "event": mean.index,
            "mag": mean.to_numpy(),
            "mag_uncertainty": np.sqrt(variance).to_numpy(),
            "magnitude_type": types[0] if len(types) == 1 else "",
            "station_count": count.to_numpy(dtype=float),
            "evaluation_mode": "automatic",
        }
    )
