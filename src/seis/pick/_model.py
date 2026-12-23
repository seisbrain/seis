"""Deep-learning pickers: PhaseNet and EQTransformer, run by seis-ml (no
PyTorch) or by a SeisBench model object."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from seis._patch import Patch, Spool
from seis._patch._convert import recorded, time_grid
from seis._seis import ml as _ml
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core._params import reject_unknown
from seis.core.select import NSLC
from seis.pick import weights as W
from seis.pick._channels import (
    lanes_for,
    lanes_for_seisbench,
    one_at_a_time,
)
from seis.warnings import (
    ModelComponentsWarning,
    ModelDataSkippedWarning,
    ModelPreprocessingWarning,
)

#: The names SeisBench gives the models' outputs (``PhaseNet_P``).
_NAMES = {"phasenet": "PhaseNet", "eqtransformer": "EQTransformer"}

#: The keywords of every model function: how the streams are annotated.
_ANNOTATE = (
    "overlap",
    "blinding",
    "stacking",
    "strict",
    "flexible_horizontal_components",
    "zerophase_resample",
    "batch_size",
)

#: SeisBench's names of seis's keywords, for its model objects.
_SEISBENCH_NAMES = {"p_threshold": "P_threshold", "s_threshold": "S_threshold"}

#: Hints for SeisBench's names given to seis's functions.
_REPLACED = {
    "P_threshold": "use p_threshold",
    "S_threshold": "use s_threshold",
    "stride": "PhaseNet and EQTransformer predict windows; use overlap (s)",
}

_CITES = (
    "zhu2019phasenet",
    "mousavi2020eqtransformer",
    "woollam2022seisbench",
    "munchmeyer2022picker",
)
#: Detections are EQTransformer's alone.
_DETECTION_CITES = (
    "mousavi2020eqtransformer",
    "woollam2022seisbench",
    "munchmeyer2022picker",
)

#: About how many samples `model_pick()` reads at a time, of all channels
#: together: three channels at 100 Hz for almost four hours.
PIECE = 4_000_000

#: How far off the model's a rate may be to be taken as it on a clock that
#: drifts. Up to here that changes picks as little as a start half a sample
#: later does, and less than resampling; at 5e-4 resampling changes less.
DRIFT = 1e-4

#: Largest sample count a duration may give (overlap, blinding).
_MAX_SAMPLES = 2**53


def _sb():
    """`seis.pick.seisbench`'s tables (imported on first use)."""
    from seis.pick.seisbench import core

    return core


# ------------------------------------------------------------------ inputs


def _keywords(function: str, params: Mapping[str, Any], allowed: tuple) -> dict:
    """The given keywords (``TypeError`` for others), Nones dropped."""
    reject_unknown(
        function, {k: v for k, v in params.items() if k not in allowed}, _REPLACED
    )
    return {k: v for k, v in params.items() if v is not None}


def _thresholds(kind: str, labels: tuple) -> tuple[str, ...]:
    if kind == "pick":
        return tuple(f"{p.lower()}_threshold" for p in labels if p in ("P", "S"))
    return ("detection_threshold",) if kind == "detection" else ()


def _is_seisbench(model, weights) -> bool:
    """Whether `model` is a SeisBench object (else a name of seis's)."""
    if isinstance(model, str):
        return False
    if not all(callable(getattr(model, m, None)) for m in ("annotate", "classify")):
        raise TypeError(
            "model must be 'phasenet', 'eqtransformer' or a SeisBench model, "
            f"not {type(model).__name__}"
        )
    if weights is not None:
        raise ValueError("weights is for a named model; a SeisBench object has its own")
    return True


def _check_detection(model: str, labels: tuple) -> None:
    if "Detection" not in labels:
        raise ValueError(
            f"{model} has no detection output; use model_pick(), or "
            "model='eqtransformer' for detections"
        )


def _number(value, name: str) -> float:
    """A finite real number, at least 0."""
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        x = np.nan
    if isinstance(value, (bool, np.bool_, str)) or not (np.isfinite(x) and x >= 0):
        raise ValueError(f"{name} must be a number of at least 0, got {value!r}")
    return x


def _duration(value, name: str) -> float:
    try:
        return _number(value, name)
    except ValueError:
        raise ValueError(
            f"{name} must be a duration of at least 0 s, got {value!r}"
        ) from None


def _check(given: dict) -> dict:
    """The keywords' values checked, as seis passes them on: thresholds and
    durations (s) as floats, ``blinding`` as two."""
    out = {}
    for key, value in given.items():
        if key.endswith("_threshold"):
            out[key] = _number(value, key)
        elif key == "overlap":
            out[key] = _duration(value, key)
        elif key == "blinding":
            try:
                before, after = value
            except (TypeError, ValueError):
                raise ValueError(
                    "blinding must be two durations (s), before and after, "
                    f"got {value!r}"
                ) from None
            out[key] = (_duration(before, key), _duration(after, key))
        elif key == "stacking":
            if not isinstance(value, str) or value not in ("avg", "max"):
                raise ValueError(f"stacking must be 'avg' or 'max', got {value!r}")
            out[key] = value
        elif key == "batch_size":
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(
                    f"batch_size must be a whole number of at least 1, got {value!r}"
                )
            out[key] = int(value)
        else:  # strict, flexible_horizontal_components, zerophase_resample
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{key} must be True or False, got {value!r}")
            out[key] = bool(value)
    return out


def _samples(seconds: float, rate: float, name: str) -> int:
    """A checked duration (s) in samples at `rate`."""
    n = seconds * rate
    if not n <= _MAX_SAMPLES:
        raise ValueError(f"{name} of {seconds} s is too long at {rate} Hz")
    return round(n)


def _settings(
    model: str, weights, function: str, kind: str, params, waveforms, net=None
):
    """The network, the registry entry, every keyword (with the weights'
    defaults, durations in samples) and the lanes of `waveforms`, all checked
    before anything is downloaded. ``net`` takes the place of the weights'
    network."""
    _, name, entry = W._entry(model, weights)
    if kind == "detection":
        _check_detection(model, entry["labels"])
    allowed = _ANNOTATE + _thresholds(kind, entry["labels"])
    given = _check(_keywords(function, params, allowed))
    rate, n = entry["sampling_rate"], entry["in_samples"]
    values = {k: given.get(k, entry["defaults"].get(k)) for k in allowed}
    overlap, blinding = values["overlap"], tuple(values["blinding"])
    values["overlap"] = _samples(overlap, rate, "overlap")
    if values["overlap"] >= n:
        raise ValueError(
            f"overlap must be below the window's {n / rate:g} s, got {overlap:g} s"
        )
    values["blinding"] = tuple(_samples(b, rate, "blinding") for b in blinding)
    if max(values["blinding"]) > n:
        raise ValueError(
            f"blinding must be at most the window's {n / rate:g} s at each end, "
            f"got {blinding[0]:g} s and {blinding[1]:g} s"
        )
    lanes = lanes_for(entry, values, waveforms)
    given = _given(lanes, Clocks(lanes, rate))
    lanes = one_at_a_time(lanes, given, _pipeline(entry, values))
    return net or W._network(model, name), entry, values, lanes


def _pipeline(entry: dict, values: dict) -> dict:
    """The keywords of seis-ml's pipeline: what the model needs, and how the
    streams are annotated."""
    needs = ("component_order", "in_samples", "norm", "norm_axes", "taper", "filter")
    return {
        **{name: entry[name] for name in needs},
        **{name: values[name] for name in _ANNOTATE},
        "model_sampling_rate": entry["sampling_rate"],
        "overlap": float(values["overlap"]),
    }


def _alike(codes: Mapping, names: Iterable[str]) -> dict[Hashable, np.ndarray]:
    """The rows of columns of codes by those called `names`."""
    names = list(names)
    columns = {name: np.asarray(codes[name], dtype=object) for name in names}
    return pd.DataFrame(columns).groupby(names).indices


def _without_drift(r: float, rate: float | None) -> float:
    """The rate of samples at `r` Hz, for a model at `rate` (None for any), on
    a clock that does not drift: `rate`, a round one, or a ratio of whole
    numbers to `rate`, whichever is near, else `r`."""
    ratio = r
    if rate is not None:
        if abs(r - rate) <= DRIFT * rate:
            return rate
        ratio = rate * float(Fraction(r / rate).limit_denominator(10_000))
        if abs(r - ratio) <= 1e-13 * r:  # (but for rounding)
            return r
    rates = (round(r), round(r, 1), round(r, 2), ratio, r)
    return next(near for near in rates if _lanes.same_rate(np.array(r), near))


class Clocks:
    """
    Lanes for a model at `rate` (None where it takes any), on the time that
    their recorders counted.

    A clock that drifts gives labels such as of 99.99998 Hz: what it takes
    for 10 ms is 10.000002 ms. That is taken as the rate that the file states,
    or as 100 Hz where none is stated (`_without_drift()`), and the starts are
    moved to the time of that clock: nothing is resampled for it, and samples
    that follow each other, or are in two files, still do and are. `true()`
    puts times back, and `stretches()` those of evenly spaced samples.

    Each instrument has its own clock, or, if `by_station`, each network,
    station and location, for models that take all channels there as one.
    """

    def __init__(
        self, lanes: _lanes.Lanes, rate: float | None, by_station: bool = False
    ):
        rates, of_lane = np.unique(lanes.rate, return_inverse=True)
        near = np.array([_without_drift(r, rate) for r in rates.tolist()], dtype=float)
        self.rates, self.start = near[of_lane], lanes.start.copy()
        ahead = lanes.rate / self.rates * lanes.speed - 1.0
        self._names = NSLC[:3] if by_station else (*NSLC[:3], "instrument")
        codes = lanes.codes() | {"instrument": [c[:-1] for c in lanes.channel]}
        #: By these codes the first start of a clock, and at some times after it
        #: (ns) how far it is ahead: straight lines between these.
        self._ahead: dict[Hashable, tuple[int, np.ndarray, np.ndarray]] = {}
        for key, of in _alike(codes, self._names).items() if ahead.any() else ():
            first = int(lanes.start[of].min())
            start = lanes.start[of] - first
            lasts = lanes.npts[of] * lanes.step[of]
            end = start + np.rint(lasts).astype(np.int64)
            at = np.unique(np.concatenate([start, end]))
            # At each time the clock runs as the longest record there says (a
            # rate is known to a part of a sample over its record), in a gap as
            # the last one, and so on for a while after the end.
            runs = np.full(len(at), np.nan)
            for k in np.argsort(lanes.npts[of], kind="stable"):
                runs[slice(*np.searchsorted(at, (start[k], end[k])))] = ahead[of[k]]
            runs = pd.Series(runs).ffill().to_numpy()
            at = np.append(at, at[-1] + 10**12)
            by = np.append(0.0, np.cumsum(np.diff(at) * runs))
            self._ahead[key] = first, at, by
            self.start[of] += np.rint(np.interp(start, at, by)).astype(np.int64)

    def true(self, codes: Mapping, time: np.ndarray) -> np.ndarray:
        """`time` (ns) by the clocks of `codes`, as it was."""
        out = time.copy()
        for key, of in _alike(codes, self._names).items() if self._ahead else ():
            first, at, by = self._ahead[key]
            ahead = np.interp(time[of] - first, at + by, by)
            out[of] -= np.rint(ahead).astype(np.int64)
        return out

    def stretches(self, codes: Mapping, start, rate, npts) -> tuple:
        """The starts (ns) and rates of stretches of samples, as they were."""
        end = start + np.rint(npts * 1e9 / rate).astype(np.int64)
        first = self.true(codes, start)
        return first, rate * ((end - start) / (self.true(codes, end) - first))


def _given(lanes: _lanes.Lanes, clocks: Clocks) -> dict:
    """What seis-ml is given of the lanes, but for their samples and how many
    there are."""
    last = lanes.start + np.rint(lanes.npts * lanes.step).astype(np.int64)
    return dict(
        sampling_rate=clocks.rates,
        start=clocks.start,
        recorded=(lanes.start, last),
        dtype=lanes.dtype,
        **{f"trace_{name}": code.tolist() for name, code in lanes.codes().items()},
    )


def _annotate(net, entry: dict, values: dict, lanes: _lanes.Lanes) -> dict:
    """seis-ml's annotate on `lanes`, warning about what SeisBench would
    warn about."""
    clocks = Clocks(lanes, entry["sampling_rate"])
    out = _ml.annotate(
        net,
        lanes.data,
        **_given(lanes, clocks),
        calib=np.ones(len(lanes)),
        **_pipeline(entry, values),
    )
    npts = np.array([max(len(x), 1) for x in out["data"]], dtype=np.int64)
    of = out["start"], out["sampling_rate"], npts
    out["start"], out["sampling_rate"] = clocks.stretches(out, *of)
    _warn_input(out)
    return out


def _warn_input(out: dict) -> None:
    """What SeisBench would warn about: one warning per kind."""
    skipped = []
    if out["short_fragments"]:
        skipped.append(
            "parts of the waveforms shorter than the model's window or misaligned "
            "were not annotated"
        )
    if out["mismatching_records"]:
        what = "had overlapping records that disagreed and were left out"
        items = [f"{c} ({n:.0f} s)" for c, n in out["mismatching_records"]]
        skipped.append(_warn.warning_message(what, items, noun="channel(s)"))
    if skipped:
        _warn.warn(ModelDataSkippedWarning, "; ".join(skipped))
    adjusted = [
        text
        for flag, text in (
            (
                "became_highpass",
                "the model's band-pass reaches the Nyquist frequency of some "
                "traces: a high-pass was applied instead",
            ),
            ("one_sample", "resampling left a trace with a single sample"),
        )
        if out[flag]
    ]
    if adjusted:
        _warn.warn(ModelPreprocessingWarning, "; ".join(adjusted))
    _warn.warn_events(
        ModelComponentsWarning,
        "have both 1 and N (or 2 and E) components, taken as one instrument "
        "(select one, or pass flexible_horizontal_components=False)",
        out["both_horizontals"],
        noun="station(s)",
    )


def _rules(labels: tuple, values: dict, kind: str) -> list[tuple[int, float, str]]:
    """The classification rules of `kind`: (label index, threshold, kind)."""
    if kind == "pick":
        return [
            (i, values[f"{p.lower()}_threshold"], "pick")
            for i, p in enumerate(labels)
            if p in ("P", "S")
        ]
    i = labels.index("Detection")
    return [(i, values["detection_threshold"], "detection")]


def _across(frame: pd.DataFrame, instrument: list[str]) -> pd.DataFrame:
    """
    `frame` with what is found of one instrument to where another takes over,
    and of that from there on, as one: the higher peak, from the first start to
    the last end. The two may be a tenth of a second apart, as each has its own
    probabilities.
    """
    keys = ["trace_id", "rule"]
    frame = frame.assign(instrument=instrument).sort_values([*keys, "start_time"])
    last = frame.shift()
    since = (frame["start_time"] - last["end_time"]).dt.total_seconds()
    goes_on = (frame[keys] == last[keys]).all(axis=1) & (since <= 0.1)
    goes_on &= frame["instrument"] != last["instrument"]
    of = frame.groupby((~goes_on).cumsum())
    best = frame.loc[of["peak_value"].idxmax()]
    ends = {"start_time": of["start_time"].min(), "end_time": of["end_time"].max()}
    return best.assign(**{name: x.to_numpy() for name, x in ends.items()})


def _find(net, entry: dict, values: dict, kind: str, lanes: _lanes.Lanes):
    """The picks or detections in `lanes`, as SeisBench's ``classify`` gives
    them, in the table of `seis.pick.seisbench`; with the warnings of
    `_annotate()`. The samples are read as seis-ml asks for them, and let go."""

    def read(lane, first, count, again):
        parts = lanes.read(lane, first, count, again)
        return [np.ascontiguousarray(x, dtype=np.float64) for x in parts]

    labels, rules = entry["labels"], _rules(entry["labels"], values, kind)
    clocks = Clocks(lanes, entry["sampling_rate"])
    found = _ml.pick(
        net,
        read,
        npts=lanes.npts,
        **_given(lanes, clocks),
        rules=rules,
        longest=PIECE,
        **_pipeline(entry, values),
    )
    _warn_input(found)
    sites = (found[name].to_pylist() for name in NSLC[:3])
    start, end, peak = (
        clocks.true(found, found[name]).astype("datetime64[ns]")
        for name in ("start", "end", "peak")
    )
    phase = [labels[rules[r][0]] if kind == "pick" else None for r in found["rule"]]
    frame = pd.DataFrame(
        {
            "trace_id": list(map(".".join, zip(*sites, strict=True))),
            "rule": found["rule"],
            "time": peak,
            "start_time": start,
            "end_time": end,
            "peak_value": found["peak_value"].astype(np.float64),
            "phase": pd.Series(phase, dtype=object),
            "polarity": pd.Series([None] * len(peak), dtype=object),
        }
    )
    instrument = found["instrument"].to_pylist()
    if len(set(instrument)) > 1:
        frame = _across(frame, instrument)
    if kind == "detection":
        frame["time"] = frame["start_time"]
    return _sort(_sb()._table(frame))


def _seisbench_detections(model, waveforms, kwargs: dict) -> pd.DataFrame:
    """A SeisBench model's detections of `waveforms`, as a table."""
    _sb()._require_seisbench()
    lanes = lanes_for_seisbench(model, kwargs, waveforms)
    plain, clocks = _sb()._plain(lanes, model)
    output = model.classify(plain, **kwargs)
    detections = getattr(output, "detections", None)
    if detections is None:
        raise ValueError(f"{type(model).__name__} has no detection output")
    return _sb()._recorded(detections, clocks)


def _seisbench_keywords(model, params: Mapping[str, Any], kind: str) -> dict:
    """seis's keywords, checked, under SeisBench's names, for a SeisBench
    model object."""
    allowed = (
        _ANNOTATE
        + {
            "pick": ("p_threshold", "s_threshold"),
            "detection": ("detection_threshold",),
            "characteristic": (),
        }[kind]
    )
    given = _check(_keywords(f"model_{kind}", params, allowed))
    kwargs = {}
    for key, value in given.items():
        if key in ("overlap", "blinding"):
            rate = float(model.sampling_rate)
            if key == "overlap":
                kwargs[key] = _samples(value, rate, key)
            else:
                kwargs[key] = tuple(_samples(b, rate, key) for b in value)
        else:
            kwargs[_SEISBENCH_NAMES.get(key, key)] = value
    return kwargs


# ----------------------------------------------------------------- outputs


def annotation_spool(rows: Iterable[tuple]) -> Spool:
    """Annotations (network, station, location, output of the model, start in
    ns, sampling rate, samples) as a patch for each instrument and stretch,
    with a channel for each output."""
    stretches: dict[tuple, list] = {}
    for *site, output, start, rate, data in rows:
        of = (*site, start, rate, len(data))
        stretches.setdefault(of, []).append((output, data))
    patches = []
    for (*site, start, rate, count), found in stretches.items():
        outputs, data = zip(*found, strict=True)
        coords = recorded([[*site, output] for output in outputs])
        # (rounded as the times of ObsPy's traces are)
        time = {"time": time_grid(start, rate, count)}
        patches.append(Patch(np.stack(data), coords | time, ("seed_id", "time")))
    return Spool(patches)


# ------------------------------------------------------------------- public


@cite(*_CITES)
def model_pick(waveforms, model="phasenet", *, weights=None, **params) -> pd.DataFrame:
    """
    Pick P and S phases with a deep-learning model: PhaseNet or
    EQTransformer.

    The waveforms are annotated as SeisBench does it (filtered and
    resampled for the model, cut into overlapping windows, run through the
    network, stacked) and a pick made at the peak of every stretch where a
    phase's probability exceeds its threshold.

    Recordings may be of any length and number: files are read as they are
    needed, about 4 million samples at a time, and let go (but see `Notes` on
    sampling rates such as 200.002 Hz).

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Raw waveforms, any rate and any number of stations: a stream, or a
        `seis.Patch` or `seis.Spool` (anything `seis.spool()` reads, such as
        the path of a miniSEED file). Each ``NET.STA.LOC`` is picked on its
        own, at each time from one instrument (see `Notes`). Traces are split
        at gaps (masked samples); overlaps are merged.
    model : str or seisbench.models.WaveformModel
        ``"phasenet"`` or ``"eqtransformer"``, run by seis without PyTorch;
        or a SeisBench model object, run by SeisBench (and PyTorch, the
        ``seis[seisbench]`` extra) with the same keywords, and traces split
        at gaps too. SeisBench holds all of the waveforms in memory: give it
        an hour or a day of them at a time.
    weights : str, optional
        The pretrained weights of a named model (`seis.pick.weights.available()`;
        default ``"original"``), downloaded on first use. Not for a SeisBench
        object, which has its weights.
    **params
        Keywords, defaults from the weights (`seis.pick.weights.info()`):

        - ``p_threshold``, ``s_threshold`` : float. The probabilities a
          pick needs.
        - ``overlap`` : float. Overlap of consecutive windows (s), below
          the model's window.
        - ``blinding`` : tuple of float. The prediction left out at the
          start and the end of each window (s), each at most the window.
        - ``stacking`` : str. ``"avg"`` or ``"max"``: how overlapping
          windows are combined.
        - ``strict`` : bool. Annotate only where every component has data
          (else missing components are zeros).
        - ``flexible_horizontal_components`` : bool. Take components 1 and
          2 for N and E.
        - ``zerophase_resample`` : bool. Zero-phase anti-alias filter
          before decimating.
        - ``batch_size`` : int. Windows held in memory at once (no effect
          on the result).

    Returns
    -------
    pandas.DataFrame
        One row per pick, sorted by time, the table of
        `seis.pick.seisbench.picks_table()`: the pick schema without
        ``event_id``, plus ``strength`` (the probability at the pick),
        ``start_time`` and ``end_time`` (where the probability rose above
        the threshold and fell below half of it). ``channel`` is empty, as
        the model picks an instrument's components together.

    Raises
    ------
    ValueError
        For an unknown model or weights, invalid keywords' values, or a
        patch in which several channels have the same codes, checked before
        anything is downloaded or run.
    TypeError
        For an unknown keyword, ``waveforms`` that are none, or a
        ``model`` that is neither a name nor a SeisBench model.
    OSError
        When the weights cannot be downloaded (`seis.pick.weights.fetch()`).

    Warns
    -----
    ModelDataSkippedWarning
        For fragments shorter than the model's window or misaligned (not
        annotated) and overlapping traces of one channel that disagree
        (left out).
    ModelPreprocessingWarning
        For a band-pass that reaches a trace's Nyquist frequency (applied
        as a high-pass) and a resampling that leaves a single sample.
    ModelComponentsWarning
        For stations with both 1 and N (or 2 and E) components, taken as
        one instrument.
    ChannelSkippedWarning
        For channels left out: those without a channel code, whose component
        is not known, those sampled at 2 Hz or less, in which the models find
        nothing, and all but one instrument where a station has several.

    The first three are what SeisBench warns about. There is one warning per
    kind and call.

    Notes
    -----
    Channels of other components (``LOG``) are not read. Where a station has
    records of several instruments (the channel code without its last letter,
    such as ``HH`` and ``BH``) at the same time, each is picked by itself, and at
    each time the picks of one are kept: that of the most components there, then
    the one sampled fastest (from the model's rate on all are alike), then a
    high-gain one (``HH`` before ``HN``), then the first by code. So the others
    are picked in the gaps of the first, where one of its components is missing,
    and where its records disagree. To choose otherwise, pick the station by
    itself: ``spool.select(station="ABC", channel="BH*")``.

    A record whose rate is no whole multiple of the model's (40 or 125 Hz for
    100 Hz) is cut at its end, by less than a second, to a whole number of
    samples at that rate, so that its picks do not depend on its last sample
    as SeisBench's do, see
    [the note on the pickers](../about/model_pick.qmd#differences-from-seisbench).
    A rate less than 1e-4 off the model's (99.9991 Hz) is taken as a clock
    that drifts: nothing is resampled, and the times of the picks are put
    right for it. Records at another rate on a clock that is off by more than
    1e-5, such as 200.01 Hz, are read whole, which takes 2.6 GB for 6 hours
    of three channels, so pick some hours at a time. Files that state 100 Hz
    but start by a clock that drifts are not joined: pass
    ``seis.spool(waveforms).chunk(time=None)``.

    Examples
    --------
    ```python
    from seis import pick

    picks = pick.model_pick(st, "phasenet", weights="instance", p_threshold=0.2)
    ```
    """
    if _is_seisbench(model, weights):
        kwargs = _seisbench_keywords(model, params, "pick")
        return _sort(_sb().pick(model, waveforms, **kwargs))
    net, entry, values, lanes = _settings(
        model, weights, "model_pick", "pick", params, waveforms
    )
    return _find(net, entry, values, "pick", lanes)


@cite(*_DETECTION_CITES)
def model_detection(
    waveforms, model="eqtransformer", *, weights=None, **params
) -> pd.DataFrame:
    """
    Detect earthquakes with a deep-learning model: EQTransformer.

    As `model_pick()`, on the model's detection output: one row per stretch
    where the probability of an earthquake exceeds ``detection_threshold``.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Raw waveforms, as for `model_pick()`.
    model : str or seisbench.models.WaveformModel
        ``"eqtransformer"``, or a SeisBench model object with detections.
        PhaseNet has no detection output.
    weights : str, optional
        As for `model_pick()`.
    **params
        ``detection_threshold`` (float, the probability a detection needs)
        and the annotation keywords of `model_pick()`: ``overlap``,
        ``blinding`` (s), ``stacking``, ``strict``,
        ``flexible_horizontal_components``, ``zerophase_resample``,
        ``batch_size``.

    Returns
    -------
    pandas.DataFrame
        The table of `seis.pick.seisbench.detections_table()`: ``time``
        and ``start_time`` the detection's start, ``end_time`` its end,
        ``strength`` its peak probability, ``phase_hint`` empty.

    Raises
    ------
    ValueError
        For a model without a detection output (PhaseNet), unknown weights
        or invalid keywords' values.
    TypeError
        For an unknown keyword.
    OSError
        When the weights cannot be downloaded.

    Warns
    -----
    ModelDataSkippedWarning, ModelPreprocessingWarning
        As `model_pick()`.
    ModelComponentsWarning, ChannelSkippedWarning
        As `model_pick()`.

    Notes
    -----
    Several instruments, records of other rates and drifting clocks as in
    `model_pick()`.

    Examples
    --------
    ```python
    from seis import pick

    detections = pick.model_detection(st, "eqtransformer", weights="stead")
    ```
    """
    if _is_seisbench(model, weights):
        kwargs = _seisbench_keywords(model, params, "detection")
        return _sort(_seisbench_detections(model, waveforms, kwargs))
    net, entry, values, lanes = _settings(
        model, weights, "model_detection", "detection", params, waveforms
    )
    return _find(net, entry, values, "detection", lanes)


@cite(*_CITES)
def model_characteristic(
    waveforms, model="phasenet", *, weights=None, **params
) -> Spool:
    """
    The probabilities of a deep-learning model: PhaseNet or EQTransformer.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Raw waveforms, as for `model_pick()`.
    model : str or seisbench.models.WaveformModel
        As for `model_pick()`.
    weights : str, optional
        As for `model_pick()`.
    **params
        The annotation keywords of `model_pick()`: ``overlap``,
        ``blinding`` (s), ``stacking``, ``strict``,
        ``flexible_horizontal_components``, ``zerophase_resample``,
        ``batch_size``.

    Returns
    -------
    Spool
        A patch per instrument and interval, at the model's rate, with
        probabilities from 0 to 1 (float32). All of them are held in memory,
        and the waveforms while the model runs: give it a day or so of a
        large archive at a time. Its channels are the model's
        outputs, named as SeisBench names them: ``channel``
        ``PhaseNet_P``, ``PhaseNet_S``, ``PhaseNet_N``,
        ``EQTransformer_Detection``, ...

    Raises
    ------
    ValueError
        For an unknown model or weights, or invalid keywords' values.
    TypeError
        For an unknown keyword.
    OSError
        When the weights cannot be downloaded.

    Warns
    -----
    ModelDataSkippedWarning, ModelPreprocessingWarning
        As `model_pick()`.
    ModelComponentsWarning, ChannelSkippedWarning
        As `model_pick()`.

    Notes
    -----
    Several instruments, records of other rates and drifting clocks as in
    `model_pick()`: the probabilities of a record that is cut end with it. An
    unbroken stretch has one even step from its first to its last sample, also
    over files of several rates.

    Examples
    --------
    ```python
    from seis import pick

    cf = pick.model_characteristic("day.mseed", "phasenet")
    cf.select(channel="PhaseNet_P").to_obspy().plot()
    ```
    """
    if _is_seisbench(model, weights):
        kwargs = _seisbench_keywords(model, params, "characteristic")
        return _sb().characteristic(model, waveforms, **kwargs)
    net, entry, values, lanes = _settings(
        model, weights, "model_characteristic", "characteristic", params, waveforms
    )
    ann = _annotate(net, entry, values, lanes)
    sites = (ann[name].to_pylist() for name in NSLC[:3])
    outputs = [f"{_NAMES[model]}_{entry['labels'][int(i)]}" for i in ann["label"]]
    starts, rates = ann["start"].tolist(), ann["sampling_rate"].tolist()
    return annotation_spool(
        zip(*sites, outputs, starts, rates, ann["data"], strict=True)
    )


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    """Both engines' tables in one order: by time, then id and phase."""
    keys = ["time", "network", "station", "location", "phase_hint"]
    return df.sort_values(keys, kind="stable", ignore_index=True)


def _windows(windows, entry: dict) -> np.ndarray:
    if np.ma.isMaskedArray(windows):
        raise ValueError("windows must not be masked; fill the gaps first")
    x = np.asarray(windows, dtype=np.float32)
    shape = (len(entry["component_order"]), entry["in_samples"])
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != shape:
        raise ValueError(
            f"windows must be (n, {shape[0]}, {shape[1]}): components "
            f"{entry['component_order']} at {entry['sampling_rate']} Hz; got {x.shape}"
        )
    return np.ascontiguousarray(x)


def _predict(model: str, weights, windows) -> tuple[dict, np.ndarray]:
    _, name, entry = W._entry(model, weights)
    x = _windows(windows, entry)
    out = _ml.predict(
        W._network(model, name),
        x,
        component_order=entry["component_order"],
        norm=entry["norm"],
        norm_axes=entry["norm_axes"],
        taper=entry["taper"],
    )
    return entry, out["prediction"]


@cite(*_CITES)
def model_characteristic_arrays(
    windows, model: str = "phasenet", *, weights: str | None = None
) -> dict[str, Any]:
    """
    The probabilities of a deep-learning model for windows of data.

    Each window is normalised as the model expects and run through the
    network once: no filter, resampling, stacking or blinding.

    Parameters
    ----------
    windows : numpy.ndarray
        ``(n, components, samples)`` (or one window, ``(components,
        samples)``): the model's components in its order
        (`seis.pick.weights.info()`'s ``component_order``) at its rate, its
        window length long (3001 samples for PhaseNet, 6000 for
        EQTransformer).
    model : str
        ``"phasenet"`` or ``"eqtransformer"``.
    weights : str, optional
        As for `model_pick()`.

    Returns
    -------
    dict
        ``probability``: float32 ``(n, classes, samples)``; ``label``: the
        classes in order, a pyarrow string array (``.to_pylist()`` for a
        list).

    Raises
    ------
    ValueError
        For an unknown model or weights, or windows of another shape or
        masked.

    Examples
    --------
    ```python
    from seis import pick

    info = pick.weights.info("phasenet")  # x: (n, 3, 3001) in this order
    order, rate = info["component_order"], info["sampling_rate"]  # "ENZ", 100.0
    out = pick.model_characteristic_arrays(x, "phasenet")
    ```
    """
    entry, y = _predict(model, weights, windows)
    return {"probability": y, "label": pa.array(entry["labels"], pa.large_string())}


def _array_rows(model, weights, windows, kind: str, function: str, params) -> dict:
    _, name, entry = W._entry(model, weights)
    if kind == "detection":
        _check_detection(model, entry["labels"])
    names = _thresholds(kind, entry["labels"])
    given = _check(_keywords(function, params, names))
    values = {k: given.get(k, entry["defaults"][k]) for k in names}
    entry, y = _predict(model, name, windows)
    n, k, _ = y.shape
    rate = entry["sampling_rate"]
    data = [y[i, c] for i in range(n) for c in range(k)]
    ann = {
        "label": np.tile(np.arange(k, dtype=np.int64), n),
        "start": np.zeros(n * k, dtype=np.int64),
        "sampling_rate": np.full(n * k, rate),
        "data": data,
    }
    labels = entry["labels"]
    rules = _rules(labels, values, kind)
    found = _ml.classify_annotations(**ann, rules=rules)
    window = found["trace"] // k
    order = np.lexsort((found["rule"], found["peak"], window))
    out = {
        "window": window[order],
        "time": found["peak"][order] / 1e9,
        "start_time": found["start"][order] / 1e9,
        "end_time": found["end"][order] / 1e9,
        "strength": found["peak_value"][order].astype(np.float64),
    }
    if kind == "pick":
        out["phase"] = pa.array(
            [labels[rules[r][0]] for r in found["rule"][order]], pa.large_string()
        )
    return out


@cite(*_CITES)
def model_pick_arrays(
    windows, model: str = "phasenet", *, weights: str | None = None, **params
) -> dict[str, Any]:
    """
    Picks of a deep-learning model in windows of data.

    Parameters
    ----------
    windows : numpy.ndarray
        As for `model_characteristic_arrays()`.
    model : str
        ``"phasenet"`` or ``"eqtransformer"``.
    weights : str, optional
        As for `model_pick()`.
    **params
        ``p_threshold``, ``s_threshold`` (float): the probabilities a pick
        needs; defaults from the weights.

    Returns
    -------
    dict
        One entry per pick, by window, then time: ``window`` (its index),
        ``phase`` (``"P"`` or ``"S"``, a pyarrow string array:
        ``.to_pylist()`` for a list), ``time``
        (s from the window's first sample, the probability's peak),
        ``start_time`` and ``end_time`` (s, where it rose above the
        threshold and fell below half of it) and ``strength`` (the peak
        probability).

    Raises
    ------
    ValueError
        For an unknown model or weights, windows of another shape, or a
        negative threshold.
    TypeError
        For an unknown keyword.

    Examples
    --------
    ```python
    from seis import pick

    picks = pick.model_pick_arrays(x, "phasenet", p_threshold=0.5)
    phases = picks["phase"].to_pylist()
    ```
    """
    return _array_rows(model, weights, windows, "pick", "model_pick_arrays", params)


@cite(*_DETECTION_CITES)
def model_detection_arrays(
    windows, model: str = "eqtransformer", *, weights: str | None = None, **params
) -> dict[str, Any]:
    """
    Detections of a deep-learning model in windows of data: EQTransformer.

    Parameters
    ----------
    windows : numpy.ndarray
        As for `model_characteristic_arrays()`.
    model : str
        ``"eqtransformer"`` (PhaseNet has no detection output).
    weights : str, optional
        As for `model_pick()`.
    **params
        ``detection_threshold`` (float); default from the weights.

    Returns
    -------
    dict
        One entry per detection, by window, then time: ``window``,
        ``time`` and ``start_time`` (s from the window's first sample, the
        detection's start), ``end_time`` (s) and ``strength`` (the peak
        probability).

    Raises
    ------
    ValueError
        For a model without a detection output, unknown weights or windows
        of another shape.
    TypeError
        For an unknown keyword.

    Examples
    --------
    ```python
    from seis import pick

    out = pick.model_detection_arrays(x, "eqtransformer", weights="stead")
    ```
    """
    return _array_rows(
        model, weights, windows, "detection", "model_detection_arrays", params
    )
