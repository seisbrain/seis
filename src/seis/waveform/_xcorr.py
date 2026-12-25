"""Differential times by waveform cross-correlation (Rust crate ``seis-xcorr``)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _checks, _lanes, _warn
from seis.core._params import Defaults, check_settings, takes_settings
from seis.core._relative import dt_table, pick_pairs
from seis.warnings import MissingWaveformWarning, RiskySettingWarning

SETTINGS = Defaults({k: _xcorr.DEFAULTS[k] for k in ("combine", "allow_negative")})
"""
The ``settings`` of `correlation_differential_times()` and their defaults. Give
only those that you change. The function's docstring says what each one does.
"""

#: The components on which the waves of each phase are looked for, here and in
#: `seis.pick`: the vertical one for P, the horizontal ones for S.
CHANNELS = {"P": "Z", "S": "NE12"}

#: Why a pair was not measured, by the binding's status. The waveforms do not cover
#: a pair up to `_NOT_COVERED` (a pick at a station that has no record of the
#: components is counted apart); of the others the correlation failed.
_REASONS = {
    1: "without records of one instrument at both events",
    2: "with a window outside its record",
    3: "with missing samples",
    4: "with constant samples",
    5: "with the highest correlation at max_lag",
    6: "without a positive correlation",
    7: "with both picks on the same samples",
}
_NOT_COVERED = 3


@cite("schaff2004", "cespedes1995")
@takes_settings(SETTINGS)
def correlation_differential_times(
    catalog,
    waveforms,
    *,
    max_separation: float = 10000.0,
    min_obs: int = 1,
    components: Mapping[str, str] = {"P": "Z", "S": "NE12"},
    pre: float = 0.25,
    post: float = 1.0,
    max_lag: float = 0.3,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    Measure the differential times of a catalog's picks by cross-correlation.

    Two events that both have a pick of one phase at one station give one time: the
    window around the pick of the first event is compared with the record of the
    second, and the delay with the highest correlation corrects the difference of
    their picks.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The events with their origins and picks.
    waveforms : obspy.Stream, Patch or Spool
        The records that hold the picks, of each event or continuous: anything that
        `seis.spool()` reads. They are measured as they are, so filter them first.
        Of the instruments of a station, the one that both picks name is used, or
        else the first by code that recorded both. Both records must have one
        sampling rate.
    max_separation : float, default 10000.0
        Largest distance (m) between the hypocentres of two events.
    min_obs : int, default 1
        Fewest pairs of picks that must have been measured for two events.
    components : dict of str to str
        The phases to measure, ``"P"``, ``"S"`` or both, and the components of each,
        by the last letter of their channel codes. By default P on ``"Z"`` and S on
        ``"NE12"``, the horizontals.
    pre : float, default 0.25
        Start of the window (s before the pick).
    post : float, default 1.0
        End of the window (s after the pick). A window of P has to end before the S
        wave: a `RiskySettingWarning` counts those that reach the S pick.
    max_lag : float, default 0.3
        Longest delay (s) that is looked for, either way, at most the length of the
        window. A highest correlation there is no measurement.
    settings : dict, optional
        The rarely used parameters, only those you change, such as
        ``{"combine": "best"}``:

        - ``combine``, default "mean": Of several components, such as those of S:
          ``"mean"`` averages their correlations before the peak is taken;
          ``"best"`` takes the component with the highest peak.
        - ``allow_negative``, default False: Whether the largest negative
          correlation counts too, for events of opposite polarity. Without it their
          delay is wrong by up to half a period, and ``cc`` can still be high.

    Returns
    -------
    pandas.DataFrame
        The pairs that could be measured, as
        [differential times](../user-guide/io.qmd#differential-times) for
        `seis.locate.growclust.relocate()` and `seis.locate.hypodd.relocate()`:
        ``dt`` (s), its correlation ``cc``, the ``weight`` ``cc**2``, and also the
        ``lag`` (s) of the second event's record behind the first's, from pick to
        pick, and ``n_components``. ``location`` and ``channel`` are those of the
        records.

    Examples
    --------
    ```python
    import numpy as np

    import seis
    import seis.waveform as wf
    from seis import examples

    catalog = examples.load().catalog
    x = np.arange(2000) / 100.0 - 10.0  # s from the pick
    wavelet = np.exp(-((5 * x) ** 2)) * np.cos(2 * np.pi * 5 * x)
    records = [
        seis.Patch.from_timeseries(
            wavelet, start=p.time - np.timedelta64(10, "s"), step=0.01,
            channel=f"XX.{p.station}..HHZ")
        for p in catalog.picks.query("phase_hint == 'P'").itertuples()
    ]
    times = wf.correlation_differential_times(catalog, records, components={"P": "Z"})
    ```

    More in the
    [guide](../user-guide/xcorr.qmd#cross-correlation-differential-times).
    """
    settings = check_settings(settings, SETTINGS)
    params = dict(pre=pre, post=post, max_lag=max_lag, **settings)
    _xcorr.check_params(**params)
    window = round(pre + post, 9)
    if round(max_lag, 9) > window:
        raise ValueError(
            "max_lag: must be in s and at most as long as the window, "
            f"pre + post = {window:g} s, got {max_lag:g}"
        )
    rule = _letters(components)
    min_obs = _checks.count("min_obs", min_obs)
    links = pick_pairs(catalog, max_separation=max_separation)
    picks, travel = links.picks, links.travel_times
    event = pd.factorize(picks["event_id"])[0]
    pairs = pd.DataFrame({"pick_1": links.pick_1, "pick_2": links.pick_2})
    pairs = pairs[picks["phase"].isin(list(rule)).to_numpy(dtype=bool)[links.pick_1]]

    def enough(pairs):
        """The pairs of picks of two events that have ``min_obs`` of these."""
        events = [event[pairs[name]] for name in ("pick_1", "pick_2")]
        return pairs[pairs.groupby(events)["pick_1"].transform("size") >= min_obs]

    pairs = enough(pairs)
    if len(links.pick_1):
        what = (
            f"catalog: no two events within {max_separation:g} m (max_separation) have "
            f"{min_obs} pairs of {' or '.join(rule)} picks (min_obs)"
        )
        _warn.if_none(pairs, what)
    if not len(pairs):
        return _no_times(picks, travel)
    lanes = _lanes.given_lanes(waveforms)
    if not len(lanes):
        return _no_times(picks, travel)
    pick_1, pick_2 = pairs["pick_1"].to_numpy(), pairs["pick_2"].to_numpy()
    used = np.unique(np.concatenate([pick_1, pick_2]))
    letters = [rule[phase] for phase in picks["phase"].iloc[used]]
    trace, index, known, named = _held(
        lanes, picks.iloc[used], letters, (pre, post, max_lag)
    )
    lanes.check_codes(np.unique(trace[trace >= 0]))
    at_1, at_2 = np.searchsorted(used, pick_1), np.searchsorted(used, pick_2)
    # The first instrument that both picks name, else the first, of those with a
    # component whose records hold both picks.
    held = trace >= 0
    able = (held[0, at_1] & held[1, at_2]).any(axis=2)
    meant = able & named[at_1] & named[at_2]
    one = np.where(meant.any(axis=1), meant.argmax(axis=1), able.argmax(axis=1))
    trace_1, trace_2 = trace[0, at_1, one], trace[1, at_2, one]
    both = (trace_1 >= 0) & (trace_2 >= 0)
    kept = np.zeros(len(lanes), dtype=bool)
    kept[trace_1[both]] = kept[trace_2[both]] = True
    place = np.append(np.cumsum(kept) - 1, -1)  # (-1 of no record stays)
    trace_1, trace_2 = (np.where(both, place[t], -1) for t in (trace_1, trace_2))
    lanes = lanes.take(kept)
    lanes.rate = _lanes.equal_rates(lanes.rate)
    _check_rates(lanes, np.concatenate([trace_1, trace_2], axis=1))
    out = _xcorr.measure(
        list(lanes.data),
        lanes.rate,
        trace_1,
        index[0, at_1, one],
        trace_2,
        index[1, at_2, one],
        travel_time_1=travel[pick_1],
        travel_time_2=travel[pick_2],
        **params,
    )
    absent = ~(known[at_1] & known[at_2])
    stations = (picks["network"] + "." + picks["station"]).to_numpy(dtype=object)
    _report(out["status"], absent, stations[np.unique(pick_1[absent])].tolist())
    measured = pairs.reset_index(drop=True)[out["status"] == 0]
    ok = enough(measured).index.to_numpy()
    if not len(ok):
        what = f"min_obs: no two events have {min_obs} measured pairs of picks"
        _warn.if_none(ok, what, MissingWaveformWarning)
        return _no_times(picks, travel)
    _warn_of_s(picks, travel, np.union1d(pick_1[ok], pick_2[ok]), post)
    cc = out["cc"][ok]
    table = dt_table(picks, travel, pick_1[ok], pick_2[ok], weight=cc**2)
    of = trace_1[ok, out["component"][ok]]
    return table.assign(
        location=pd.array(lanes.location[of].astype(str), dtype="str"),
        channel=pd.array(lanes.channel[of].astype(str), dtype="str"),
        dt=out["dt"][ok],
        cc=cc,
        kind=pd.array(["cc"] * len(cc), dtype="str"),
        lag=out["lag"][ok],
        n_components=out["n_components"][ok],
    )


def _no_times(picks: pd.DataFrame, travel: np.ndarray) -> pd.DataFrame:
    """The table of `correlation_differential_times()` without a row."""
    table = dt_table(picks, travel, [], [], weight=[])
    text = pd.array([], dtype="str")
    return table.assign(
        location=text,
        channel=text,
        kind=text,
        lag=np.zeros(0),
        n_components=np.zeros(0, np.int64),
    )


def _letters(components: Mapping[str, str]) -> dict[str, str]:
    """The components of each phase to measure, upper case."""
    given = dict(components)
    if not given or not all(
        phase in ("P", "S") and isinstance(letters, str) and letters
        for phase, letters in given.items()
    ):
        raise ValueError(
            "components: must be the phases to measure and the last letters of their "
            f"channel codes, such as {CHANNELS}, not {components!r}"
        )
    return {phase: letters.upper() for phase, letters in given.items()}


def _held(
    lanes: _lanes.Lanes,
    picks: pd.DataFrame,
    letters: list[str],
    window: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    The records of the components ``letters`` (a str per pick) that hold each
    pick, on each instrument of its station in the order of their codes: the lane
    and the pick's sample position in it, of (0 or 1, picks, instruments,
    components), -1 and NaN where there is none. Those of 0, for the first event
    of a pair, are chosen by the pick's ``window`` (``pre``, ``post`` and
    ``max_lag``, s); those of 1, for the second, by it moved by up to ``max_lag``
    too. Also which picks have records of their components at any time, and which
    instruments (columns) each names.
    """
    instruments: dict[tuple, list[tuple]] = {}
    for (*site, location, code), of in sorted(lanes.by_instrument.items()):
        instruments.setdefault(tuple(site), []).append((location, code, of))
    most = max(map(len, instruments.values()), default=1)
    width = max(map(len, letters), default=1)
    trace = np.full((2, len(picks), most, width), -1, np.int64)
    index = np.full(trace.shape, np.nan)
    known = np.zeros(len(picks), dtype=bool)
    named = np.zeros((len(picks), most), dtype=bool)
    times = picks["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    network, station, location, channel = (
        picks[c].fillna("").to_numpy(dtype=object)
        for c in ("network", "station", "location", "channel")
    )
    alike: dict[tuple, list[int]] = {}
    for row, key in enumerate(zip(network, station, letters, strict=True)):
        alike.setdefault(key, []).append(row)
    pre, post, lag = window
    for (*site, wanted), rows in alike.items():
        for i, (at_site, code, of) in enumerate(instruments.get(tuple(site), ())):
            named[rows, i] = [
                len(channel[r]) >= 2
                and channel[r][:2] == code
                and location[r] in ("", at_site)
                for r in rows
            ]
            for j, letter in enumerate(wanted):
                records = of.get(letter, [])
                known[rows] |= len(records) > 0
                for role, more in (0, 0.0), (1, lag):
                    at = role, rows, i, j
                    around = pre + more, post + more
                    trace[at], index[at] = lanes.holding(records, times[rows], around)
    return trace, index, known, named


def _check_rates(lanes: _lanes.Lanes, traces: np.ndarray) -> None:
    """``ValueError`` where the lanes of a pair (a row; -1: none) have not one
    sampling rate."""
    rates = np.where(traces >= 0, np.append(lanes.rate, np.nan)[traces], np.nan)
    low, high = np.fmin.reduce(rates, axis=1), np.fmax.reduce(rates, axis=1)
    for pair in np.flatnonzero(low < high)[:1]:
        name = lanes.ids[traces[pair].max()][:-1]
        raise ValueError(
            f"waveforms: {name} has records of {low[pair]} and {high[pair]} Hz; "
            "resample them to one rate"
        )


def _report(status: np.ndarray, absent: np.ndarray, stations: list[str]) -> None:
    """One `MissingWaveformWarning` that counts the pairs that the waveforms do not
    cover, by reason: those with a pick at a station without any record of the
    components (``absent``, at ``stations``, NET.STA) apart from the others of status
    1. An error with all reasons if no pair was measured."""
    failed = (status > 0).all()
    counts = np.bincount(status[~absent], minlength=len(_REASONS) + 1)
    shown = [c for c in _REASONS if counts[c] and (failed or c <= _NOT_COVERED)]
    reasons = [f"{counts[c]} {_REASONS[c]}" for c in shown]
    if absent.any():
        # Last: the station list ends the message.
        where = _warn.warning_message(
            "without any record of the components in the waveforms",
            stations,
            noun="station(s)",
        )
        reasons.append(f"{np.count_nonzero(absent)} with a pick at {where}")
    if failed:
        raise ValueError(
            f"none of the {len(status)} pairs of picks was measured: "
            + "; ".join(reasons)
        )
    if reasons:
        missing = counts[shown].sum() + np.count_nonzero(absent)
        _warn.warn(
            MissingWaveformWarning,
            f"{missing} of {len(status)} pick pair(s) not measured: "
            + "; ".join(reasons),
        )


def _warn_of_s(
    picks: pd.DataFrame, travel: np.ndarray, used: np.ndarray, post: float
) -> None:
    """One `RiskySettingWarning` that counts the P windows, those of the picks
    ``used`` (positions), that reach the S pick of the same event and station."""
    site = ["event_id", "network", "station"]
    times = picks[[*site, "phase"]].assign(travel=travel)
    p = times.iloc[used].query("phase == 'P'")
    both = p.merge(times.query("phase == 'S'"), on=site)
    after = both["travel_y"] - both["travel_x"]
    reached = after[(after > 0) & (after <= post)]
    if len(reached):
        _warn.warn(
            RiskySettingWarning,
            f"post={post:g} s: {len(reached)} of {len(p)} P window(s) reach the S pick "
            f"of the same event and station, the first {reached.min():.2g} s after P, "
            "and can measure S: take a smaller post",
        )


__all__ = ["SETTINGS", "correlation_differential_times"]
