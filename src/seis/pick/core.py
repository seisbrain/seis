"""Characteristic functions, triggers and pickers; onsets and first motions."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from functools import partial

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool
from seis._seis import pick as _pick
from seis.citations import cite
from seis.citations._bib import OBSPY
from seis.core import _lanes, _warn
from seis.core import tables as T
from seis.core._checks import not_negative
from seis.core._params import Defaults, compiled_names, refuse_unused
from seis.core.select import check_picks
from seis.core.times import to_datetime64
from seis.pick import _catalog as C
from seis.warnings import MissingWaveformWarning, PickSkippedWarning

# ------------------------------------------------------------------ inputs


def _phased(
    waveforms, phases: Mapping[str, str | None]
) -> tuple[_lanes.Lanes, list[str]]:
    """The lanes whose component is in ``phases``, with the phase hint of each.
    One warning counts the lanes without a channel code, unless ``phases`` has
    the component ""; no lane at all is a ``ValueError``."""
    if not isinstance(phases, Mapping):
        raise TypeError(
            'phases: must be a dict such as {"Z": "P", "N": "S", "E": "S", '
            f'"1": "S", "2": "S"}}, got {phases!r}'
        )
    rule = {str(k).upper(): hint or "" for k, hint in phases.items()}
    lanes = _lanes.lanes(_of_components(waveforms, {*rule, ""}))
    if "" not in rule:
        C.warn_unnamed(lanes, ', or pick them with phases={"": "P"}')
    of = [channel[-1:].upper() for channel in lanes.channel]
    lanes = lanes.take([k for k, c in enumerate(of) if c in rule])
    lanes = C.not_none(lanes, rule, waveforms)
    return lanes, [rule[c] for c in of if c in rule]


def _of_components(waveforms, components: set[str]):
    """``waveforms`` without the traces of ObsPy's that are of other components:
    they are not copied into patches, and may be ones that no patch can hold."""
    if isinstance(waveforms, list | tuple):
        return [_of_components(item, components) for item in waveforms]
    obspy = sys.modules.get("obspy")  # (an object of it exists only if imported)
    if obspy is None or not isinstance(waveforms, obspy.Stream | obspy.Trace):
        return waveforms
    traces = [waveforms] if isinstance(waveforms, obspy.Trace) else waveforms
    return [tr for tr in traces if tr.stats.channel[-1:].upper() in components]


def _picked(kernel, waveforms, phases: Mapping[str, str | None], **params):
    """The lanes picked, the columns of ``kernel`` and the phase hint of each
    of its rows. A run on no traces checks ``params`` before any is read."""
    kernel([], np.zeros(0), **params)
    lanes, hints = _phased(waveforms, phases)
    r = lanes.in_parts(partial(kernel, **params))
    return lanes, r, [hints[k] for k in r["trace"]]


# ----------------------------------------------------------------- outputs


def _table(
    method: str,
    lanes: _lanes.Lanes,
    lane,
    index,
    phase_hint: Sequence[str],
    *,
    uncertainty=np.nan,
    polarity=None,
    onset=None,
    strength=np.nan,
    end_index=None,
    period=np.nan,
) -> pd.DataFrame:
    """The pick table of picks at samples ``index`` of lanes ``lane``."""
    n = len(lane)
    df = T.new_rows(
        "picks",
        "pick",
        time=lanes.times(index, lane),
        **lanes.codes(lane),
        phase_hint=phase_hint,
        polarity=[None] * n
        if polarity is None
        else [C.LABELS[p] for p in polarity.tolist()],
        onset=[None] * n if onset is None else onset,
        uncertainty=np.broadcast_to(uncertainty, n),
        evaluation_mode=["automatic"] * n,
        evaluation_status=["preliminary"] * n,
        method_id=[C.METHOD_ID + method] * n,
    ).drop(columns="event_id")
    df["strength"] = strength
    df["time_max"] = lanes.times([-1] * n if end_index is None else end_index, lane)
    df["period"] = period
    return df.sort_values("time", kind="stable", ignore_index=True)


# --------------------------------------------------------- characteristic


@cite("allen1978", "withers1998", "lomax2012", *OBSPY)
def characteristic(
    waveforms,
    *,
    method: str = "recursive",
    sta: float = 0.5,
    lta: float = 10.0,
    filter_window: float = 3.0,
    long_window: float = 5.0,
    trigger_threshold: float = 10.0,
    period_ratio: int = 2,
) -> Patch | Spool:
    """
    The functions on which `trigger()` and `filterpicker()` trigger.

    An option of another method is an error. The functions of `trigger()` are of
    each record less its median.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: anything `seis.spool()` reads.
    method : str, default "recursive"
        ``"classic"`` or ``"recursive"``, as for `trigger()`, or
        ``"filterpicker"`` (Lomax et al., 2012).
    sta, lta : float, default 0.5 and 10.0
        Short and long window (s), for ``"classic"`` and ``"recursive"``. Rounded to
        samples, ``sta`` must be the shorter one.
    filter_window, long_window, trigger_threshold : float, default 3.0, 5.0 and 10.0
        Those of `filterpicker()`, for ``"filterpicker"``.
    period_ratio : int, default 2
        That of `filterpicker()`, for ``"filterpicker"``.

    Returns
    -------
    Patch or Spool
        The functions with the coordinates of the waveforms, NaN while the
        averages warm up: a patch for a patch, else a spool, held in memory.
        A trace with gaps gives one for each part.

    Examples
    --------
    ```python
    from seis import examples, pick

    spool = examples.make_source().waveforms
    cf = pick.characteristic(spool, method="classic", sta=0.5, lta=10.0)
    ```
    """
    return _characteristic(**locals())


def _characteristic(waveforms, method: str, **given):
    own = _pick.METHODS.get(method, given)  # (the binding refuses an unknown one)
    other = [name for name in given if name not in own]
    refuse_unused(characteristic, given, other, f"method={method!r}")
    kernel = partial(_pick.characteristic, method=method, **{k: given[k] for k in own})
    kernel([], np.zeros(0))  # (checks the options before anything is read)
    lanes = _lanes.given_lanes(waveforms)
    data = lanes.data
    cfs = kernel(data, lanes.rate, stack=isinstance(data, np.ndarray))
    return lanes.like(cfs, data_units=None)  # (they are ratios)


# ----------------------------------------------------------------- pickers


@cite("allen1978", "withers1998", *OBSPY)
@compiled_names(on="trigger_threshold", off="detrigger_threshold")
def trigger(
    waveforms,
    *,
    method: str = "recursive",
    sta: float = 0.5,
    lta: float = 10.0,
    trigger_threshold: float = 3.5,
    detrigger_threshold: float = 1.5,
    max_length: float = np.inf,
    phases: Mapping[str, str | None] = {"Z": "P"},
) -> pd.DataFrame:
    """
    Pick where the ratio of a short and a long average (STA/LTA) is high.

    The median of each record is taken out first, as an offset hides arrivals.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: anything `seis.spool()` reads.
    method : str, default "recursive"
        ``"classic"`` (Allen, 1978) or ``"recursive"`` (Withers et al., 1998).
    sta, lta : float, default 0.5 and 10.0
        Short and long window (s). Rounded to samples, ``sta`` must be the
        shorter one.
    trigger_threshold, detrigger_threshold : float, default 3.5 and 1.5
        A trigger begins where the function reaches the first, and ends before it
        falls below the second. Both must be above 0, and the first at most
        ``lta / sta`` (in samples), the largest value that the function can have.
    max_length : float, default inf
        Longest trigger (s). A longer one ends there, and another can begin.
    phases : dict, default {"Z": "P"}
        Which components to pick, and the phase that they are labelled with:
        only the vertical ones, as P. A letter that is not listed is not picked,
        so the horizontals need all of theirs: ``{"Z": "P", "N": "S", "E": "S",
        "1": "S", "2": "S"}``. ``None`` as a phase picks without a label.

    Returns
    -------
    pandas.DataFrame
        One row for each pick, the time at which a trigger begins, with its
        ``time_max`` and the largest value of the function as ``strength``.

    Examples
    --------
    ```python
    from seis import examples, pick

    waveforms = examples.make_source().waveforms
    band = waveforms.detrend("time").pass_filter(time=(2.0, 20.0), zerophase=False)
    picks = pick.trigger(band, method="classic", trigger_threshold=5.0)
    picks = pick.refine(band, picks)  # the picks of a trigger come late
    ```
    """
    return _trigger(**locals())


def _trigger(
    method: str, *, trigger_threshold, detrigger_threshold, **given
) -> pd.DataFrame:
    given |= {"on": trigger_threshold, "off": detrigger_threshold}
    lanes, r, hints = _picked(_pick.trigger, method=method, **given)
    return _table(
        method,
        lanes,
        r["trace"],
        r["on"],
        hints,
        strength=r["strength"],
        end_index=r["off"],
    )


@cite("lomax2012")
def filterpicker(
    waveforms,
    *,
    filter_window: float = 3.0,
    long_window: float = 5.0,
    up_window: float = 0.2,
    trigger_threshold: float = 10.0,
    pick_threshold: float = 10.0,
    period_ratio: int = 2,
    phases: Mapping[str, str | None] = {"Z": "P"},
) -> pd.DataFrame:
    """
    Pick onsets in several frequency bands at once with FilterPicker.

    FilterPicker (Lomax et al., 2012) compares the waveforms in each band with
    their average before. A trigger that lasts is a pick, at the last sample
    before it that was still at the level of the noise.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: anything `seis.spool()` reads.
    filter_window : float, default 3.0
        Longest period of the bands (s).
    long_window : float, default 5.0
        Length of the average (s). Nothing is picked in the first
        ``long_window`` of a record.
    up_window : float, default 0.2
        How long (s) a trigger must last on average to be a pick.
    trigger_threshold : float, default 10.0
        The level that starts a trigger, in standard deviations.
    pick_threshold : float, default 10.0
        The level that the average over ``up_window`` must reach.
    period_ratio : int, default 2
        Ratio of the periods of neighbouring bands.
    phases : dict, default {"Z": "P"}
        Which components to pick, and as what (see `trigger()`).

    Returns
    -------
    pandas.DataFrame
        One row for each pick, with its ``uncertainty`` (s), its ``polarity``,
        the level at the trigger as ``strength`` and the ``period`` (s) of the
        band that triggered. The uncertainty is the time from the pick to the
        trigger, a 40th of the period at least and no standard deviation: an
        emergent onset is often farther away.

    Examples
    --------
    ```python
    from seis import examples, pick

    picks = pick.filterpicker(examples.make_source().waveforms)
    ```

    More in the [guide](../user-guide/pick.qmd) and in
    [About the pickers](../about/pick.qmd).
    """
    return _filterpicker(**locals())


def _filterpicker(**given) -> pd.DataFrame:
    lanes, r, hints = _picked(_pick.filterpicker, **given)
    return _table(
        "filterpicker",
        lanes,
        r["trace"],
        r["index"],
        hints,
        uncertainty=r["uncertainty"],
        polarity=r["polarity"],
        strength=r["strength"],
        period=r["period"],
    )


@cite("baer1987", *OBSPY)
def baer(
    waveforms,
    *,
    max_down: float = 0.2,
    min_up: float = 0.6,
    trigger_threshold: float = 7.0,
    update_threshold: float = 12.0,
    noise_length: float = 1.0,
    amplitude_window: float = 1.0,
    phases: Mapping[str, str | None] = {"Z": "P"},
) -> pd.DataFrame:
    """
    Pick the first P onset of each record (Baer & Kradolfer, 1987).

    The picker is ObsPy's ``pk_baer``, with its numbers in seconds.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: anything `seis.spool()` reads.
    max_down : float, default 0.2
        How long (s) a trigger may fall below ``trigger_threshold``.
    min_up : float, default 0.6
        How long (s) a trigger must last to be a pick.
    trigger_threshold : float, default 7.0
        The level that starts a trigger, in standard deviations.
    update_threshold : float, default 12.0
        The level below which samples count as noise.
    noise_length : float, default 1.0
        Length (s) of the noise at the start of a record. Nothing is picked in
        twice that.
    amplitude_window : float, default 1.0
        Length (s) of the signal whose amplitude ``strength`` compares.
    phases : dict, default {"Z": "P"}
        Which components to pick, and as what (see `trigger()`).

    Returns
    -------
    pandas.DataFrame
        At most one row for each record, with its ``polarity``, its ``onset``
        (impulsive or emergent) and the ratio of the amplitudes after and
        before the pick as ``strength``.

    Examples
    --------
    ```python
    from seis import examples, pick

    picks = pick.baer(examples.make_source().waveforms)
    ```
    """
    return _baer(**locals())


def _baer(**given) -> pd.DataFrame:
    lanes, r, hints = _picked(_pick.baer, **given)
    return _table(
        "baer",
        lanes,
        r["trace"],
        r["index"],
        hints,
        polarity=r["polarity"],
        onset=["impulsive" if q <= 1 else "emergent" for q in r["quality"]],
        strength=r["amplitude_ratio"],
    )


_HORIZONTALS = (("N", "E"), ("1", "2"))


def _stations(lanes: _lanes.Lanes) -> tuple[list[list[int]], list[str]]:
    """
    Three-component groups ``[z, h1, h2]``: each vertical lane with the
    horizontal ones of its instrument that overlap it most, and the names
    of the instruments left out. Refused where channels of one patch have
    the same codes, which do not say which horizontals are a vertical's.
    """

    def overlap(a: int, b: int) -> int:  # (ns; negative: none)
        return min(lanes.end[a], lanes.end[b]) - max(lanes.start[a], lanes.start[b])

    complete, skipped = [], []
    for key, found in lanes.by_instrument.items():
        name = ".".join(key) + "?"
        pair = next((p for p in _HORIZONTALS if p[0] in found and p[1] in found), None)
        if "Z" not in found or pair is None:
            skipped.append(name)
            continue
        for z in found["Z"]:
            h = [max(found[c], key=partial(overlap, z)) for c in pair]
            if any(overlap(z, k) <= 0 for k in h):
                skipped.append(name)
            else:
                complete.append([z, *h])
    lanes.check_codes(sorted({k for group in complete for k in group}))
    return complete, skipped


@cite("leonard1999", "akazawa2004", *OBSPY)
@compiled_names(freqmin="frequency_min", freqmax="frequency_max")
def ar_aic(
    waveforms,
    *,
    frequency_min: float = 1.0,
    frequency_max: float = 15.0,
    p_lta: float = 1.0,
    p_sta: float = 0.1,
    s_lta: float = 4.0,
    s_sta: float = 1.0,
    p_order: int = 2,
    s_order: int = 6,
    p_window: float = 0.1,
    s_window: float = 0.2,
) -> pd.DataFrame:
    """
    Pick at most one P and one S on the components of each station (AR-AIC).

    The picker is that of Akazawa (2004) and Leonard & Kennett (1999). However
    long a record is, it gives at most one of each: cut windows around the events
    first. ObsPy's ``ar_pick``, which `seis.pick.legacy.ar_aic()` gives, uses
    each sample in its own prediction and drops picks whose criterion is not
    negative, so some of its picks differ.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: anything `seis.spool()` reads. An instrument needs its
        channels ``Z``, ``N`` and ``E`` (or ``Z``, ``1`` and ``2``) at one
        sampling rate; one without is left out with a warning.
    frequency_min, frequency_max : float, default 1.0 and 15.0
        Corners of the band-pass (Hz) for the first search of P and for S. The
        onset of P is then found on the records as given: filter low-frequency
        noise out first.
    p_lta, p_sta, s_lta, s_sta : float, default 1.0, 0.1, 4.0 and 1.0
        Long and short window (s) of the search for P and for S.
    p_order, s_order : int, default 2 and 6
        Numbers of coefficients of the autoregressive models.
    p_window, s_window : float, default 0.1 and 0.2
        Length (s) of the data to which the models are fitted.

    Returns
    -------
    pandas.DataFrame
        One row for each P, on the vertical, and each S, on the horizontal with
        the larger amplitude.

    Examples
    --------
    ```python
    from seis import examples, pick

    waveforms = examples.make_source().waveforms
    band = waveforms.detrend("time").pass_filter(time=(2.0, 20.0), zerophase=False)
    picks = pick.ar_aic(band)
    ```
    """
    return _ar_aic(**locals())


def _ar_aic(waveforms, frequency_min, frequency_max, **params) -> pd.DataFrame:
    params |= {"freqmin": frequency_min, "freqmax": frequency_max}
    lanes = _lanes.given_lanes(waveforms)
    found, skipped = _stations(lanes)
    _warn.warn_events(
        MissingWaveformWarning,
        "left out: no vertical and two horizontals at the same time",
        skipped,
        noun="station(s)",
    )
    spans = [(group, lanes.common(group)) for group in found]
    _warn.warn_events(
        MissingWaveformWarning,
        "left out: components of different sampling rates (resample them first), or "
        "no time they all share",
        [lanes.ids[group[0]] for group, span in spans if span is None],
        noun="station(s)",
    )
    used = [(group, *span) for group, span in spans if span is not None]

    def component(c: int) -> list[np.ndarray]:
        cut = [lanes.samples(g[c])[at[c] : at[c] + n] for g, at, n in used]
        return [np.ascontiguousarray(x, dtype=np.float64) for x in cut]

    rates = lanes.rate[[g[0] for g, *_ in used]]
    r = _pick.ar_aic(*(component(c) for c in range(3)), rates, **params)
    lane, index, hint = [], [], []
    for i, (group, first, _) in enumerate(used):
        for phase, k, c in (("P", r["p"][i], 0), ("S", r["s"][i], r["s_component"][i])):
            if k >= 0:
                lane.append(group[c])
                index.append(first[c] + k)
                hint.append(phase)
    return _table("ar_aic", lanes, lane, index, hint)


# ------------------------------------------------------------------ refine


@cite("maeda1985")
def refine(
    waveforms, picks: pd.DataFrame, *, pre: float = 1.0, post: float = 0.5
) -> pd.DataFrame:
    """
    Move picks to the onset, where noise becomes signal (Maeda, 1985).

    Useful after a trigger, which comes late: the window around each pick is
    split where the two parts differ most in their variance. Give filtered
    records, such as those that you picked on: on raw ones it can take a swing of
    low-frequency noise for the onset. It suits sharp onsets: a good pick of an
    emergent one moves late.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms of the picks: anything `seis.spool()` reads.
    picks : pandas.DataFrame
        A pick table: at least ``network``, ``station`` and ``time``.
    pre, post : float, default 1.0 and 0.5
        The window begins ``pre`` (s) before a pick and ends ``post`` after it.
        A pick that is off by as much as that can move farther away.

    Returns
    -------
    pandas.DataFrame
        ``picks`` with the new times, and ``refine`` as the ``method_id`` of
        those moved. A pick without a waveform, or one that does not say which
        of several channels it is on, stays as it is, with a
        `PickSkippedWarning`.

    Examples
    --------
    ```python
    from seis import examples, pick

    waveforms = examples.make_source().waveforms
    band = waveforms.detrend("time").pass_filter(time=(2.0, 20.0), zerophase=False)
    picks = pick.refine(band, pick.trigger(band))
    ```

    Which channel a pick is refined on is in the
    [guide](../user-guide/pick.qmd#which-channel).
    """
    pre, post = not_negative("pre", pre), not_negative("post", post)
    check_picks(picks, ("network", "station", "time"))
    _warn.if_none(picks, "picks: there are none", PickSkippedWarning)
    out = picks.copy()
    rows, lanes, lane, index, missing = C.find_lanes(
        _lanes.lanes(waveforms), out, range(len(out)), C.components(out), (pre, post)
    )
    _warn.warn_events(
        PickSkippedWarning,
        "kept unchanged: no trace holds them",
        C.pick_labels(out.iloc[missing]),
        noun="pick(s)",
    )
    at = np.round(index).astype(np.int64)

    def onsets(data, rates, trace, picks):
        new = _pick.refine(data, rates, trace, at[picks], pre=pre, post=post)
        return {"index": new}

    new = lanes.at_picks(onsets, lane)["index"]
    ok = new >= 0
    times = np.atleast_1d(to_datetime64(out["time"])).copy()
    times[rows[ok]] = lanes.times(new[ok], lane[ok])
    out["time"] = times
    methods = C._text(out, "method_id")
    methods[rows[ok]] = C.METHOD_ID + "refine"
    out["method_id"] = pd.array(methods, dtype="str")
    return out


# ---------------------------------------------------------------- polarity

#: The options of the methods of `polarity()`, with their defaults.
_POLARITY = Defaults(
    {k: v for m in _pick.POLARITY_METHODS.values() for k, v in m.items()}
)


@cite("pugh2016", "lomax2012")
def polarity(
    waveforms,
    picks,
    *,
    method: str = "pugh",
    min_probability: float | None = None,
    pick_uncertainty: float | str | None = None,
    pick_offset: float | None = None,
    noise_length: float | None = None,
    window_length: float | None = None,
    overwrite: bool = False,
):
    """
    Find whether the first motion of each P pick is up or down.

    Each is measured on the vertical channel of its station. A pick that comes
    after the first motion gets the polarity of a later swing, often the wrong
    one: refine the picks of a picker first (`refine()`), on the same records. A
    high-pass near the frequency of the waves turns polarities too: filter no
    more than low-frequency noise demands. The picks of `trigger()`, which come
    late, are left as they are until they are refined.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms, positive up: anything `seis.spool()` reads.
    picks : path, Catalog, Event, EventTables or pandas.DataFrame
        A catalog or event of any kind, or a pick table with ``network``,
        ``station``, ``time`` and ``phase_hint``.
    method : str, default "pugh"
        ``"pugh"`` gives the probability of each polarity from the noise and
        the first swing after the pick (Pugh et al., 2016). ``"sign"`` takes
        the direction of the waveform after the pick, as FilterPicker does. An
        option of the other method is an error.
    min_probability : float, optional
        ``"pugh"``: the probability that a polarity needs, 0.7 by default.
        With less a pick is ``"undecidable"``.
    pick_uncertainty : float or "own", optional
        ``"pugh"``: standard deviation (s) of the times of all picks, 0.01 by
        default. ``"own"`` takes each pick's own uncertainty. One below a sample
        counts as one sample.
    pick_offset : float, optional
        ``"pugh"``: how far after the pick the onset is expected, in
        ``pick_uncertainty``, 0.0 by default. Negative for picks that come late.
    noise_length : float, optional
        ``"pugh"``: length (s) of the noise before the pick, 1.0 by default.
    window_length : float, optional
        ``"sign"``: length (s) of the window after the pick, 0.03 by default.
    overwrite : bool, default False
        Replace the polarities that picks already have.

    Returns
    -------
    Catalog, EventTables or pandas.DataFrame
        The picks, of the kind given, with ``"positive"``, ``"negative"`` or
        ``"undecidable"`` as ``polarity``. A pick table also gets the
        probabilities, as ``p_up`` and ``p_down``; a catalog has no place for them.
        Picks of other phases stay as they are, and so do P picks that cannot be
        measured, with a `PickSkippedWarning`.

    Examples
    --------
    ```python
    from seis import examples, pick

    waveforms = examples.make_source().waveforms
    band = waveforms.detrend("time").pass_filter(time=(2.0, 20.0), zerophase=False)
    picks = pick.refine(band, pick.filterpicker(band))
    picks = pick.polarity(band, picks, overwrite=True)
    ```

    More in the [guide](../user-guide/pick.qmd#polarities) and in
    [About the pickers](../about/pick.qmd#first-motion-polarity).
    """
    own = pick_uncertainty == "own"
    params = {
        "method": method,
        "min_probability": min_probability,
        # (of a pick without one, too)
        "pick_uncertainty": _POLARITY["pick_uncertainty"] if own else pick_uncertainty,
        "pick_offset": pick_offset,
        "noise_length": noise_length,
        "window_length": window_length,
    }
    none = np.zeros(0)
    _pick.polarity([], none, none.astype(np.int64), none, **params)  # (checks them)
    rows = C.read_picks(picks)
    lanes = _lanes.lanes(waveforms)
    given = _POLARITY | {k: v for k, v in params.items() if v is not None}
    around = 0.0, given["window_length"]
    if method == "pugh":
        # Ten uncertainties, of a sample at least, on both sides of the onset.
        sigma = C.pick_errors(rows.picks)[1] if own else given["pick_uncertainty"]
        sigma = np.where(np.isfinite(sigma), sigma, given["pick_uncertainty"])
        sigma = np.maximum(sigma, 1 / lanes.rate.min(initial=np.inf))
        reach, late = _pick.POLARITY_SIGMAS * sigma, given["pick_offset"] * sigma
        around = given["noise_length"] + reach - late, reach + late
    p = C.plan(lanes, rows, around)

    def kernel(data, rates, trace, picks):
        uncertainty = p.uncertainty[picks] if own else None
        return _pick.polarity(data, rates, trace, p.index[picks], uncertainty, **params)

    r = p.lanes.at_picks(kernel, p.trace)
    res = C.results(rows.picks, p, r, overwrite)
    if rows.kind == "frame":
        return C.write_frame(picks, res)
    if rows.kind == "tables":
        assert rows.tables is not None
        return C.write_tables(rows.tables, res)
    return C.write_objects(picks, rows, res)
