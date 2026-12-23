"""
Differential times from waveform cross-correlation (the Rust crate
``seis-xcorr``): the catalog function and its array form.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from functools import partial
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._seis import waveform as _waveform
from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _arrays, _lanes, _warn
from seis.core._params import Defaults
from seis.core._relative import dt_table, pick_pairs
from seis.warnings import MissingWaveformWarning

CHANNELS = MappingProxyType({"P": "Z", "S": "NE12"})
"""
The trace components (last letter of the channel code) correlated for
each phase by default: the vertical for P, the horizontals for S.
"""

DEFAULTS = Defaults({**_xcorr.DEFAULTS, "channels": dict(CHANNELS)})
"""
Defaults of the keywords of `correlation_differential_times()` and
`correlation_differential_times_arrays()`, and ``channels``.
"""

CORRELATION_STATUS = MappingProxyType(dict(_xcorr.STATUS))
"""
Meaning of the ``status`` codes of
`correlation_differential_times_arrays()` (0: measured).
"""

CORRELATION_LIMITS = MappingProxyType(dict(_xcorr.LIMITS))
"""Largest inputs of a call: ``max_rows``, rows times components."""

#: The keywords passed to the binding.
_KEYWORDS = tuple(_xcorr.DEFAULTS)

#: Statuses that mean the waveforms did not cover a pair (status 1 of a
#: pick whose channel has no record in the waveforms is counted apart).
_MISSING = {
    1: "without a record of the channels at one or both events",
    2: "with a window outside its record",
    3: "with records of different sampling rates",
    4: "with non-finite samples",
}

#: Band codes of short-period sensors: those of the same location and instrument
#: code in the other bands are another sensor, a broadband one (SEED manual).
_SHORT_PERIOD = ("D", "E", "G", "S")


@cite("schaff2004", "cespedes1995")
def correlation_differential_times_arrays(
    data,
    sampling_rate,
    trace_1,
    index_1,
    trace_2,
    index_2,
    *,
    travel_time_1=None,
    travel_time_2=None,
    pre: float | None = None,
    post: float | None = None,
    max_lag: float | None = None,
    combine: str | None = None,
    allow_negative: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    Differential times of pairs of picks on arrays, by cross-correlation.

    Row ``r`` pairs the pick at sample ``index_1[r]`` of trace
    ``trace_1[r]`` (event 1) with the pick at ``index_2[r]`` of
    ``trace_2[r]`` (event 2). Given 2-D, the four arrays hold one column
    per component (e.g. the two horizontals of an S pick), -1 in
    ``trace_1`` or ``trace_2`` where a component is missing; the
    components are combined as ``combine`` says. See
    `correlation_differential_times()` for the method and the keywords.

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        The traces: a 1-D array, a 2-D array (one trace per row) or a
        sequence of 1-D arrays of any lengths. float64 arrays are read
        without a copy.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    trace_1, trace_2 : array_like of int
        The trace of each row's pick of event 1 and event 2 (positions in
        ``data``; -1: none), 1-D or 2-D (rows, components).
    index_1, index_2 : array_like of float
        The picks' sample positions in their traces (fractional), of the
        shape of ``trace_1``.
    travel_time_1, travel_time_2 : array_like of float, optional
        The picks' travel times (s), one per row, for ``dt``; 0 when not
        given.
    pre, post, max_lag : float, optional
        As for `correlation_differential_times()`.
    allow_negative : bool, optional
        As for `correlation_differential_times()`.
    combine : str, optional
        As for `correlation_differential_times()`.

    Returns
    -------
    dict
        One numpy array per key, one value per row: ``lag`` (s, the time
        to add to pick 2 to align it with pick 1), ``dt`` (s,
        ``travel_time_1 - travel_time_2 - lag``), ``cc`` (the peak
        correlation coefficient), ``status`` (`CORRELATION_STATUS`, 0:
        measured), ``n_components`` (components correlated) and
        ``component`` (the one ``combine="best"`` chose, or the first one
        correlated). ``lag``, ``dt`` and ``cc`` are NaN and ``component`` -1
        where ``status`` is not 0.

    Raises
    ------
    ValueError
        Invalid parameters, shapes, trace positions or sampling rates. Bad
        data fails its row only (``status``).

    Notes
    -----
    With the peak of the normalized cross-correlation at $\hat\ell$ whole
    samples, refined by $\delta$ samples (see
    `correlation_differential_times()`),

    $$
    \mathrm{lag} = \frac{\hat\ell + \delta + (i_1 - c_1) - (i_2 - c_2)}{f_s},
    \qquad
    \mathrm{dt} = T_1 - T_2 - \mathrm{lag},
    $$

    where $i_k$ is ``index_k``, $c_k$ the nearest whole sample, $f_s$ the
    sampling rate (Hz) and $T_k$ ``travel_time_k`` (s).

    Examples
    --------
    One pair: a 5 Hz wavelet in each event's trace, event 2's picked 30
    ms early. Pass the pick arrays by keyword; their positional order is
    ``trace_1, index_1, trace_2, index_2``:

    ```python
    import numpy as np

    import seis.waveform as wf

    t = np.arange(1000) / 100.0  # 10 s at 100 Hz


    def wavelet(arrival):
        x = t - arrival
        return np.exp(-((5 * x) ** 2)) * np.cos(2 * np.pi * 5 * x)


    data = np.vstack([wavelet(4.0), wavelet(5.03)])  # one trace per event
    out = wf.correlation_differential_times_arrays(
        data,
        100.0,
        trace_1=[0], index_1=[400.0],  # event 1: trace 0, sample 400 (4 s)
        trace_2=[1], index_2=[500.0],  # event 2: trace 1, 5 s, 30 ms early
        travel_time_1=[2.0], travel_time_2=[3.0],
    )
    print(out["status"][0], round(out["lag"][0], 3))  # 0 0.03
    print(round(out["dt"][0], 3))  # -1.03: 2.0 - 3.0 - lag
    ```
    """
    params = DEFAULTS.collect(locals(), _KEYWORDS)
    arrays = _arrays.traces(data)
    return _xcorr.measure(
        arrays,
        _arrays.rates(sampling_rate, len(arrays)),
        np.asarray(trace_1, dtype=np.int64),
        np.asarray(index_1, dtype=np.float64),
        np.asarray(trace_2, dtype=np.int64),
        np.asarray(index_2, dtype=np.float64),
        travel_time_1=_optional(travel_time_1),
        travel_time_2=_optional(travel_time_2),
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )


def _optional(values) -> np.ndarray | None:
    return None if values is None else np.asarray(values, dtype=np.float64)


def _channels(channels: Mapping[str, str] | None) -> dict[str, str]:
    """The components of each phase: the defaults updated with
    ``channels``, upper case."""
    rule = dict(CHANNELS)
    for phase, letters in (channels or {}).items():
        if phase not in CHANNELS:
            raise ValueError(f"channels: phases are P and S, not {phase!r}")
        if not isinstance(letters, str):
            raise ValueError(
                f"channels: the components of {phase} must be a str of channel "
                f"code letters, not {letters!r}"
            )
        rule[phase] = letters
    return {phase: letters.upper() for phase, letters in rule.items()}


def _text(values) -> list[str]:
    return pd.Series(values, dtype=object).fillna("").astype(str).tolist()


@cite("schaff2004", "cespedes1995")
def correlation_differential_times(
    catalog,
    waveforms,
    *,
    max_separation: float = 10000.0,
    min_observations: int = 1,
    channels: Mapping[str, str] | None = None,
    pre: float | None = None,
    post: float | None = None,
    max_lag: float | None = None,
    combine: str | None = None,
    allow_negative: bool | None = None,
) -> pd.DataFrame:
    r"""
    Differential times of a catalog's picks measured by waveform cross-correlation.

    The pairs of picks are those of
    `seis.locate.catalog_differential_times()`, whose docstring states the
    rule (``max_separation`` and ``min_observations`` are its options): picks of
    weight 0, such as those a locator rejected, are not used. Each is
    measured on the traces of ``waveforms`` that hold both picks, of one
    instrument (see Notes). The table
    goes to `seis.locate.growclust.relocate()` and
    `seis.locate.hypodd.relocate()` as ``differential_times``, alone or
    joined with the catalog's (``pd.concat``; ``kind`` tells the rows
    apart).

    Parameters
    ----------
    catalog : Catalog or EventTables
        The events with their origins and picks: anything
        `seis.core.tables.to_tables()` accepts.
    waveforms : obspy.Stream, Patch or Spool
        Waveforms holding the picks (event waveforms or continuous data):
        a stream, or a `seis.Patch` or `seis.Spool` (anything `seis.spool()`
        reads). Traces with gaps are split at them. Measured as given:
        filter them first (see Notes).
    max_separation : float, default 10000.0
        Largest distance between the hypocentres of a pair (m), as in
        `seis.locate.catalog_differential_times()`.
    min_observations : int, default 1
        Pairs of events with fewer picks in common are left out (counted
        before correlation), as in
        `seis.locate.catalog_differential_times()`.
    channels : mapping of str to str, optional
        The trace components (last letters of the channel codes) used for
        each phase, ``DEFAULTS["channels"]`` (P on ``"Z"``, S on
        ``"NE12"``) updated with the given phases; ``""`` leaves a phase
        out. Use ``{"S": "Z"}`` to measure S on the vertical.
    pre : float, default 0.25
        Window start before the pick (s).
    post : float, default 1.0
        Window end after the pick (s).
    max_lag : float, default 0.3
        Largest lag searched either way (s), in whole samples from the
        picks' nearest samples; the refined ``lag``, which includes the
        picks' offsets from those samples, can exceed it by up to a
        sample.
    combine : str, default "mean"
        How the components of a phase (the horizontals of an S pick) make
        one measurement: ``"mean"``, the mean of their correlation
        functions, whose peak gives the lag and ``cc`` (a component whose
        picks fall at other fractions of a sample is first moved onto the
        first component's lag grid by linear interpolation); ``"best"``,
        the component with the largest peak.
    allow_negative : bool, default False
        Take the correlation peak largest in size, negative ones included
        (polarity reversals; ``cc`` is then negative), instead of the
        largest positive one.

    Returns
    -------
    pandas.DataFrame
        The pairs measured, as the differential time table of the
        [io guide](../user-guide/io.qmd#differential-times): ``event_id_1``,
        ``event_id_2``, ``network``, ``station``, ``location`` and
        ``channel`` (those of the records measured, of several components
        the first that counted; ``""`` for two bands), ``phase``,
        ``dt`` (travel time at event 1 minus travel time at event 2, s,
        from the catalog's origin times: the picks' travel-time difference
        minus ``lag``), ``weight`` (``cc**2``), ``cc`` (the peak
        correlation coefficient), ``kind`` ("cc"), ``pick_id_1`` and
        ``pick_id_2``, ``lag`` (s, the time added to the pick of event 2
        to align it with that of event 1) and ``n_components``. Rows are in
        the order of `seis.locate.catalog_differential_times()`; pairs not
        measured, failed correlations included, are left out
        (`correlation_differential_times_arrays()` gives the reasons).

    Warns
    -----
    PickSkippedWarning, DuplicatePickWarning
        Picks left out, as in `seis.locate.catalog_differential_times()`.
    MissingWaveformWarning
        Pairs not measured for lack of usable waveforms, counted by
        reason: a pick on a channel with no record in the waveforms
        (counted apart and its stations named: expected for the stations
        whose waveforms were not fetched), records of the two events of
        different instruments (their stations named too), no record of the
        channels at one or both events, a window outside its record,
        non-finite samples. Pairs whose correlation has no peak inside
        ``max_lag``,
        or no positive one, and pairs of picks on one record so close that
        the search reaches the first window's own samples, are left out
        without a warning.

    Notes
    -----
    The records of the two events come from one instrument (location, band
    and instrument code), the same for all components of the pair: between
    two instruments, the difference of their responses would count as a
    delay of the earthquakes, some 10 ms for a seismometer and an
    accelerometer. Two bands of one sensor count as one instrument, as
    ``BH`` and ``HH``, but not a short-period and a broadband sensor, as
    ``EH`` and ``HH``. Of several, the one with the most components whose
    records hold both windows is taken, then one band before two, then a
    high-gain seismometer (``HH`` before ``HN``), then the one whose records
    of these two picks are the fastest (the slower of the two counts), then
    the first by code. Components count whose records hold both windows without
    a missing sample, at the rate at which they are compared. Picks that name
    one instrument are measured on that. Where they name different ones, as
    ``HHZ`` for a small event and ``HNZ`` for a large one, any that recorded
    both events is taken.

    Two traces of a pair at different sampling rates are compared at the
    slower rate: the faster one is resampled to it (low-passed at 0.45
    times the slower rate by a zero-phase Butterworth filter of order 8,
    then interpolated at the slower rate's sample times from its own first
    sample, Lanczos with a = 20), so a 100 Hz and a 40 Hz record are
    measured at 40 Hz with no time shift. Filter the waveforms first for a
    narrower band.

    For each pair, the window from ``pre`` before to ``post`` after the
    pick of event 1 (rounded to whole samples around the pick's nearest
    sample) is compared with every equally long window of event 2's trace
    within ``max_lag`` of its pick; the coefficient is Pearson's, of the
    two windows each demeaned (ObsPy's ``correlate_template`` with
    ``normalize="full"``). The peak is refined between samples by a cosine
    through it and its two neighbours (Céspedes et al., 1995), exact for
    the cosine a band-limited correlation function is near its peak, where
    a parabola pulls the lag towards whole samples (by up to 0.05 sample
    at four samples per period). Where the cosine through the three
    samples would peak above 1.01, they are not a cosine and the parabola is
    used, or failing that the sample itself. A peak at ``max_lag`` is not
    a measurement. The picks' offsets from their nearest samples are part of
    ``lag``, so ``dt`` is the travel-time difference of the arrivals,
    whatever the picks' rounding.

    With $x_j$ the window of event 1 and $y_j(\ell)$ the window of event 2
    moved by $\ell$ samples ($|\ell| \le L$, ``max_lag`` in samples), the
    coefficient, the peak offset $\delta$ (samples) from the cosine through
    $C_0 = C(\hat\ell)$ and $C_\pm = C(\hat\ell \pm 1)$, and the results
    are

    $$
    C(\ell) = \frac{\sum_j (x_j - \bar x)(y_j(\ell) - \bar y(\ell))}
      {\sqrt{\sum_j (x_j - \bar x)^2 \sum_j (y_j(\ell) - \bar y(\ell))^2}},
    \qquad
    \delta = -\frac{\theta}{\omega_0}, \quad
    \cos\omega_0 = \frac{C_- + C_+}{2 C_0}, \quad
    \tan\theta = \frac{C_- - C_+}{2 C_0 \sin\omega_0},
    $$

    $$
    \mathrm{lag} = (\hat\ell + \delta)\,\Delta t
      + (t_1 - \hat t_1) - (t_2 - \hat t_2), \qquad
    \mathrm{dt} = (t_1 - t_{0,1}) - (t_2 - t_{0,2}) - \mathrm{lag},
    $$

    where $\Delta t$ is the sample interval (s), $t_k$ the time of the pick
    of event $k$, $\hat t_k$ that of its nearest sample and $t_{0,k}$ the
    event's origin time; ``cc`` is $C_0 / \cos\theta$, at most 1. No
    threshold is applied to ``cc``: select on it afterwards. See
    [About waveform processing](../about/waveform.qmd#method).

    The traces are measured as given, so filter them first
    (``spool.pass_filter(time=(1.0, 10.0))``). A zero-phase filter adds no
    phase delay, so the arrivals stay near their picks; a causal one delays
    each frequency by its own amount, which moves arrivals later in their
    windows and shifts events with different spectra differently.

    The weight ``cc**2`` is HypoDD's a-priori weight of the observation;
    GrowClust reads ``cc`` itself (its ``min_cc`` selects on it). The
    traces of a pick are those of its station whose component is in
    ``channels`` for its phase, with the pick's location and band and
    instrument codes where it has them, and that hold the pick's time
    (of overlapping traces, the one without missing samples in the window,
    for event 2 also within ``max_lag`` of it, then the one in which the pick
    is farthest from the ends, then the fastest, then the first by code).
    Rows run in parallel in Rust; the results do not depend on the number of
    threads.

    Examples
    --------
    Two example events with a 5 Hz wavelet at each P pick:

    ```python
    import numpy as np

    import seis
    import seis.waveform as wf
    from seis import examples

    ex = examples.load()
    cat = ex.catalog.select(ex.truth["event_id"][:2])
    x = np.arange(2000) / 100.0 - 10.0  # s from the pick
    wavelet = np.exp(-((5 * x) ** 2)) * np.cos(2 * np.pi * 5 * x)
    records = [
        seis.Patch.from_timeseries(
            wavelet, start=p.time - np.timedelta64(10, "s"), step=0.01,
            channel=f"XX.{p.station}..HHZ")
        for p in cat.picks.query("phase_hint == 'P'").itertuples()
    ]
    cc = wf.correlation_differential_times(cat, records, channels={"S": ""})
    print(len(cc), "delays, median cc", round(cc["cc"].median(), 3))  # 16 ... 1.0
    ```

    More in the
    [guide](../user-guide/xcorr.qmd#cross-correlation-differential-times).
    """
    params = DEFAULTS.collect(locals(), _KEYWORDS)
    rule = _channels(channels)
    _xcorr.check_params(**params)
    links = pick_pairs(
        catalog, max_separation=max_separation, min_observations=min_observations
    )
    picks, travel = links.picks, links.travel_times
    wanted = np.array([bool(rule[p]) for p in _text(picks["phase"])], dtype=bool)
    keep = wanted[links.pick_1]
    links = links._replace(pick_1=links.pick_1[keep], pick_2=links.pick_2[keep])
    used = np.unique(np.concatenate([links.pick_1, links.pick_2]))
    letters = [rule[str(picks["phase"].iat[p])] for p in used]
    width = max((len(w) for w in letters), default=1) or 1
    lanes = _lanes.lanes(waveforms)
    window = tuple(DEFAULTS.value(k, params.get(k)) for k in ("pre", "post", "max_lag"))
    rates = _lanes.equal_rates(lanes.rate)
    held = _held(lanes, rates, picks.iloc[used], letters, width, window)
    at_1 = np.searchsorted(used, links.pick_1)
    at_2 = np.searchsorted(used, links.pick_2)
    whole = partial(_whole, lanes, rates, held, window)
    one_1, one_2, found, absent, apart = _one_instrument(held, at_1, at_2, whole)
    trace_1, trace_2 = held.trace[0, at_1, one_1], held.trace[1, at_2, one_2]
    both = found[:, None] & (trace_1 >= 0) & (trace_2 >= 0)
    kept = np.zeros(len(lanes), dtype=bool)
    kept[trace_1[both]] = kept[trace_2[both]] = True
    asked = np.union1d(held.trace[:, held.own], np.flatnonzero(kept))
    lanes.check_codes(asked[asked >= 0])
    place = np.append(np.cumsum(kept) - 1, -1)  # (-1 of no record stays)
    trace_1, trace_2 = (np.where(both, place[t], -1) for t in (trace_1, trace_2))
    lanes = lanes.take(kept)
    index_1, index_2 = held.index[0, at_1, one_1], held.index[1, at_2, one_2]
    data, rates, pairs = _common_rates(lanes, (trace_1, index_1, trace_2, index_2))
    out = correlation_differential_times_arrays(
        data,
        rates,
        *pairs,
        travel_time_1=travel[links.pick_1],
        travel_time_2=travel[links.pick_2],
        **params,
    )
    status = out["status"]
    stations = _text(picks["network"] + "." + picks["station"])
    _warn_missing(
        status,
        absent,
        [stations[p] for p in np.unique(links.pick_1[absent])],
        apart,
        [stations[p] for p in np.unique(links.pick_1[apart])],
    )
    ok = status == 0
    cc = out["cc"][ok]
    table = dt_table(picks, travel, links.pick_1[ok], links.pick_2[ok], weight=cc**2)
    location, channel = _measured_on(
        lanes, trace_1[ok], trace_2[ok], out["component"][ok]
    )
    return table.assign(
        location=location,
        channel=channel,
        dt=out["dt"][ok],
        cc=cc,
        kind=pd.array(["cc"] * len(cc), dtype="str"),
        lag=out["lag"][ok],
        n_components=out["n_components"][ok],
    )


class _Held(NamedTuple):
    """The records that hold picks, on each instrument of the pick's station:
    those for the first record of a pair (0), which needs the pick's window, and
    for the second (1), which needs it moved by up to ``max_lag`` too."""

    #: The lane and the pick's sample position in it, of (0 or 1, picks,
    #: instruments, components); -1 and NaN where none holds the pick.
    trace: np.ndarray
    index: np.ndarray
    #: Whether that record holds what it needs, without missing samples, which
    #: are looked for where there is a ``choice``.
    whole: np.ndarray
    #: Whether several instruments hold the pick.
    choice: np.ndarray
    #: The sensor of (picks, instruments): the bands of one sensor have the same
    #: number; -1 where the station has no more instruments.
    sensor: np.ndarray
    #: The (picks, instruments) that the codes of the pick allow and that have
    #: records of the components, at any time.
    own: np.ndarray
    #: How far a record is preferred: by its rate, that of a high-gain
    #: seismometer (``HH`` before ``HN``) always before others. As `trace`.
    prefer: np.ndarray
    #: The location, band and instrument code of each pick, as a number.
    name: np.ndarray


def _span(at: np.ndarray, rate: np.ndarray, window: tuple, second: bool) -> tuple:
    """The first sample and the end of the window around samples ``at``, of the
    second record of a pair moved by up to ``max_lag`` both ways: whole samples
    as the kernel counts them, halves up."""
    pre, post, lag = (np.floor(t * rate + 0.5) for t in window)
    at, lag = np.floor(at + 0.5), lag if second else 0.0
    return at - pre - lag, at + post + lag + 1.0


def _held(
    lanes: _lanes.Lanes,
    rates: np.ndarray,
    picks: pd.DataFrame,
    letters: list[str],
    width: int,
    window: tuple[float, float, float],
) -> _Held:
    """The records of the components ``letters`` (a str per pick) that hold each
    pick and its ``window`` (``pre``, ``post`` and ``max_lag``, s). The
    instruments of a station (location, band and instrument code) are in the
    order of these codes."""
    stations: dict[tuple, list[tuple]] = {}
    for (*site, location, code), channels in lanes.by_instrument.items():
        of = [k for same in channels.values() for k in same]
        stations.setdefault(tuple(site), []).append((location, code, of))
    shape = len(picks), max(map(len, stations.values()), default=1)
    instrument = np.zeros(len(lanes), dtype=np.int64)
    sensors: dict[tuple, list[int]] = {}
    for site, found in stations.items():
        numbers: dict[tuple, int] = {}
        sensors[site] = [-1] * shape[1]
        for i, (location, code, of) in enumerate(sorted(found)):
            instrument[of] = i
            sensor = location, code[:1] in _SHORT_PERIOD, code[1:]
            sensors[site][i] = numbers.setdefault(sensor, i)
    held = _Held(
        trace=np.full((2, *shape, width), -1, np.int64),
        index=np.full((2, *shape, width), np.nan),
        whole=np.zeros((2, *shape, width), dtype=bool),
        sensor=np.full(shape, -1, np.int64),
        choice=np.zeros(len(picks), dtype=bool),
        own=np.zeros(shape, dtype=bool),
        prefer=np.full((2, *shape, width), -np.inf),
        name=np.zeros(len(picks), dtype=np.int64),
    )
    times = picks["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    alike: dict[tuple, list[int]] = {}
    codes = (_text(picks[c]) for c in ("network", "station", "location", "channel"))
    for row, key in enumerate(zip(*codes, letters, strict=True)):
        alike.setdefault(key, []).append(row)
    names: dict[tuple, int] = {}
    pre, post, lag = window
    roles = (0, 0.0), (1, lag)
    for (*site, location, code, components), alike_rows in alike.items():
        rows = np.array(alike_rows)
        held.sensor[rows] = sensors.get(tuple(site), -1)
        held.name[rows] = names.setdefault((location, code[:2]), len(names))
        for j, letter in enumerate(components):
            own = lanes.on_channel((*site, location, code, 0), letter)
            held.own[np.ix_(rows, np.unique(instrument[own]))] = True
            of = np.array(lanes.on_channel((*site, "", "", 0), letter), dtype=np.int64)
            of = of[np.argsort(lanes.order[of])]  # (the first of equals is taken)
            for i, (role, more) in itertools.product(np.unique(instrument[of]), roles):
                at = role, rows, i, j
                held.trace[at], held.index[at] = lanes.holding(
                    of[instrument[of] == i], times[rows], (pre + more, post + more)
                )
    high = np.array([code[:-1][1:2] == "H" for code in lanes.channel], dtype=bool)
    held.choice[:] = (held.trace[0] >= 0).any(axis=2).sum(axis=1) > 1
    for role, _ in roles:
        there = (role, *np.nonzero(held.trace[role] >= 0))
        of = held.trace[there]
        begin, end = _span(held.index[there], rates[of], window, bool(role))
        good = (begin >= 0) & (end <= lanes.npts[of])
        look = np.flatnonzero(good & held.choice[there[1]])
        n = lanes.finite(of[look], begin[look], end[look])
        good[look] = n == (end - begin)[look]
        held.whole[there] = good
        # (of the others below 0)
        held.prefer[there] = np.where(high, rates, -1.0 / rates)[of]
    return held


def _whole(
    lanes: _lanes.Lanes,
    rates: np.ndarray,
    held: _Held,
    window: tuple[float, float, float],
    one: tuple[np.ndarray, int],
    two: tuple[np.ndarray, int],
) -> np.ndarray:
    """Whether the records of pairs, at the (picks, instrument) ``one`` and
    ``two``, both hold their windows, of (pairs, components): at the slower of
    the two rates, at which they are compared (`_common_rates()`)."""
    lane_1, lane_2 = held.trace[0, *one], held.trace[1, *two]
    good_1, good_2 = held.whole[0, *one], held.whole[1, *two]
    out = good_1 & good_2
    both = (lane_1 >= 0) & (lane_2 >= 0)
    look = np.broadcast_to(
        (held.choice[one[0]] | held.choice[two[0]])[:, None], both.shape
    )
    for lane, other, index, good, second in (
        (lane_1, lane_2, held.index[0, *one], good_2, False),
        (lane_2, lane_1, held.index[1, *two], good_1, True),
    ):
        fast = both & (rates[lane] > rates[other])
        if fast.any():
            k, rate = lane[fast], rates[other[fast]]
            begin, end = _span(index[fast] * (rate / rates[k]), rate, window, second)
            fits = (begin >= 0) & (end <= _resampled(lanes.npts[k], rates[k], rate))
            # (a missing sample spreads over all that is resampled)
            at = np.flatnonzero(fits & look[fast])
            fits[at] = lanes.finite(k[at], 0, lanes.npts[k[at]]) == lanes.npts[k[at]]
            out[fast] = fits & good[fast]
    return out


def _one_instrument(
    held: _Held, at_1: np.ndarray, at_2: np.ndarray, holding: Callable
) -> tuple:
    """
    The instrument of each pair's records at event 1 and at event 2 (places in
    ``held``): one sensor for both, as the records of two differ by more than
    the delay of the events. Of several, that with the most components whose
    windows both records hold (`_whole()`, ``holding(one, two)``), then one
    instrument before two bands, then the one of which such a component is
    preferred, then the first by code. The codes of
    both picks have to allow it, but where these name different instruments and
    none that they allow holds the windows, any instrument will do.

    Also which pairs have one, and of the others those with a pick whose
    channels have no record at all and those whose picks lie in records of
    different instruments.
    """
    holds = held.trace[0] >= 0  # (or 1: any record of the time)
    one_1, one_2, most = (np.zeros(len(at_1), dtype=np.int64) for _ in range(3))
    places = itertools.product(range(holds.shape[1]), repeat=2)
    places = sorted(places, key=lambda x: (x[0] != x[1], x))

    def choose(rows: np.ndarray, own: np.ndarray) -> None:
        best = np.full(len(at_1), -np.inf)
        for i, j in places:
            same = (held.sensor[:, i] == held.sensor[:, j]) & (held.sensor[:, i] >= 0)
            k = rows[(same & own[:, i])[at_1[rows]] & own[at_2[rows], j]]
            a, b = at_1[k], at_2[k]
            whole = holding((a, i), (b, j))
            # (records without the windows are chosen last, to say why)
            count = 2 * whole.sum(axis=1) + (holds[a, i] & holds[b, j]).any(axis=1)
            prefer = np.minimum(held.prefer[0, a, i], held.prefer[1, b, j])
            prefer = np.where(whole, prefer, -np.inf).max(axis=1)
            equal = (count == most[k]) & ((i == j) | (one_1[k] != one_2[k]))
            better = (count > most[k]) | (equal & (prefer > best[k]))
            k = k[better]
            one_1[k], one_2[k], most[k] = i, j, count[better]
            best[k] = prefer[better]

    choose(np.arange(len(at_1)), held.own)
    differ = held.name[at_1] != held.name[at_2]
    choose(np.flatnonzero(differ & (most < 2)), np.ones_like(held.own))
    found = most > 0
    absent = ~held.own.any(axis=1)
    some = (holds & held.own[:, :, None]).any(axis=1)
    absent = ~found & (absent[at_1] | absent[at_2])
    apart = ~found & (some[at_1] & some[at_2]).any(axis=1)
    return one_1, one_2, found, absent, apart


def _measured_on(
    lanes: _lanes.Lanes, trace_1: np.ndarray, trace_2: np.ndarray, component: np.ndarray
) -> list:
    """The location and channel of the records that rows were measured on, of
    ``component``; ``""`` where those of the two events differ."""
    rows = np.arange(len(component))
    lane_1, lane_2 = trace_1[rows, component], trace_2[rows, component]
    out = []
    for codes in (lanes.location, lanes.channel):
        same = np.where(codes[lane_1] == codes[lane_2], codes[lane_1], "")
        out.append(pd.array(same.astype(str), dtype="str"))
    return out


def _common_rates(lanes: _lanes.Lanes, pairs: tuple):
    """
    The lanes' data and rates and the pairs' arrays with every pair of
    lanes at one sampling rate. ``pairs`` is ``(trace_1, index_1,
    trace_2, index_2)``: the lanes and the picks' sample positions (one
    column per component). Where a pair's two rates differ, by more than their last
    digits (`_lanes.same_rate()`), the faster lane is resampled to the slower
    rate (`_at_rate()`) and the pick's sample moved with it; the resampled
    samples follow those of the lanes in the data returned.
    """
    data = list(lanes.data)
    rates = _lanes.equal_rates(lanes.rate).tolist()
    trace_1, index_1, trace_2, index_2 = (a.copy() for a in pairs)
    resampled: dict[tuple[int, float], int] = {}
    both = (trace_1 >= 0) & (trace_2 >= 0)
    for r, j in zip(*np.nonzero(both), strict=True):
        k1, k2 = int(trace_1[r, j]), int(trace_2[r, j])
        rate = min(rates[k1], rates[k2])
        for k, trace, index in ((k1, trace_1, index_1), (k2, trace_2, index_2)):
            if rates[k] == rate:
                continue
            if (k, rate) not in resampled:
                data.append(_at_rate(data[k], rates[k], rate))
                rates.append(rate)
                resampled[k, rate] = len(data) - 1
            trace[r, j] = resampled[k, rate]
            index[r, j] *= rate / rates[k]
    return data, np.array(rates), (trace_1, index_1, trace_2, index_2)


#: The order of the low-pass filter before resampling.
_CORNERS = 8


def _resampled(npts, rate, new_rate):
    """How many samples `_at_rate()` makes of ``npts``."""
    n = np.floor((npts - 1) * new_rate / rate + 1e-9) + 1
    return np.where(npts <= 3 * (_CORNERS + 1), 0, n).astype(np.int64)


def _at_rate(data: np.ndarray, rate: float, new_rate: float) -> np.ndarray:
    """
    ``data`` (sampled at ``rate``) at the slower ``new_rate``, from its
    first sample: low-passed below the new Nyquist frequency (zero-phase
    Butterworth, so no time shift) and interpolated (Lanczos) at the new
    sample times. Fourier resampling (ObsPy's ``resample``) would stretch
    a record whose length is not a whole number of new samples. A record
    that the filter cannot take, as it is shorter than what it adds at each
    end, comes back without samples: no window lies in it.
    """
    n = int(_resampled(len(data), rate, new_rate))
    if not n:
        return data[:0]
    time = get_coord(start=0.0, step=1.0 / rate, shape=len(data))
    # Without its mean: a constant record stays one to the last digit, and the
    # interpolation, which takes zeros beyond the record, does not ring there.
    mean = data.mean(dtype=np.float64)
    patch = Patch(data - mean, {"time": time}, ("time",))
    smooth = patch.pass_filter(corners=_CORNERS, time=(None, 0.45 * new_rate)).data
    step = (1.0 / new_rate) / (1.0 / rate)
    return _waveform.lanczos_resample(smooth, step, n) + mean


def _warn_missing(
    status: np.ndarray, absent: np.ndarray, stations: list, apart: np.ndarray, at: list
) -> None:
    """One `MissingWaveformWarning` counting the pairs not measured for
    lack of waveforms, by reason: the pairs with a pick on a channel with
    no record in the waveforms (``absent``, at ``stations``, NET.STA) and
    those without a record of one instrument at both events (``apart``,
    ``at`` these stations) apart from the other pairs of status 1."""
    counts = {code: int((status == code).sum()) for code in _MISSING}
    n_absent, n_apart = int(np.count_nonzero(absent)), int(np.count_nonzero(apart))
    counts[1] -= n_absent + n_apart
    missing = n_absent + n_apart + sum(counts.values())
    if not missing:
        return
    reasons = [f"{n} {_MISSING[c]}" for c, n in counts.items() if n]
    if n_apart:
        where = _warn.warning_message(
            "whose records of the two events are of different instruments (location, "
            "band or instrument code)",
            at,
            noun="station(s)",
        )
        reasons.append(f"{n_apart} at {where}")
    if n_absent:
        # Last: the station list ends the message.
        where = _warn.warning_message(
            "without any record of the channels in the waveforms",
            stations,
            noun="station(s)",
        )
        reasons.append(f"{n_absent} with a pick at {where}")
    _warn.warn(
        MissingWaveformWarning,
        f"{missing} of {len(status)} pick pair(s) not measured: {'; '.join(reasons)}",
    )


__all__ = [
    "CHANNELS",
    "CORRELATION_LIMITS",
    "CORRELATION_STATUS",
    "DEFAULTS",
    "correlation_differential_times",
    "correlation_differential_times_arrays",
]
