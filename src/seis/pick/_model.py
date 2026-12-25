"""Deep-learning pickers: PhaseNet and EQTransformer, run by seis-ml (no
PyTorch) or by a SeisBench model object."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool
from seis._patch._convert import recorded, time_grid
from seis._seis import ml as _ml
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core import tables as T
from seis.core._params import check_settings, takes_settings
from seis.core.select import NSLC
from seis.pick import _seisbench
from seis.pick import weights as W
from seis.pick._channels import lanes_for
from seis.warnings import (
    AdjustedWarning,
    MissingWaveformWarning,
    RiskySettingWarning,
)

#: The names SeisBench gives the models' outputs (``PhaseNet_P``).
_NAMES = {"phasenet": "PhaseNet", "eqtransformer": "EQTransformer"}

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

#: The ``settings`` by SeisBench's names. Their defaults are those of the weights.
_SETTINGS = dict.fromkeys(
    (
        "overlap",
        "blinding",
        "stacking",
        "strict",
        "flexible_horizontal_components",
        "zerophase_resample",
        "batch_size",
    )
)

#: About how many samples `model_pick()` reads at a time, of all channels
#: together: three channels at 100 Hz for almost four hours.
PIECE = 4_000_000

#: Channels sampled at this rate (Hz) or less are left out. The band-passes of
#: the models start at their Nyquist frequency, and nothing is found in them:
#: of 1,734 picks of PhaseNet in 4 h of six stations at 100 Hz, it finds 93 at
#: 4 Hz, 3 at 2.5 Hz, 2 at 2 Hz and none at 1 Hz.
SLOWEST = 2.0


# ------------------------------------------------------------------ inputs


def _is_seisbench(model, weights) -> bool:
    """Whether `model` is a SeisBench object (else a name of seis's)."""
    if isinstance(model, str):
        return False
    if not all(callable(getattr(model, m, None)) for m in ("annotate", "classify")):
        raise TypeError(
            "model: must be 'phasenet', 'eqtransformer' or a SeisBench model, got "
            f"{type(model).__name__}"
        )
    if weights is not None:
        raise ValueError(
            "weights: is for a named model; a SeisBench object has its own"
        )
    return True


def _checked(options: dict, defaults: dict) -> dict:
    """The options, checked: for None the one of `defaults`, or left out where
    that has none."""
    values = {n: defaults.get(n) if v is None else v for n, v in options.items()}
    values = {n: v for n, v in values.items() if v is not None}
    for name, value in values.items():
        if name.endswith("_threshold"):
            good, rule = 0 <= value <= 1, "a probability from 0 to 1"
        elif name == "overlap":
            good, rule = 0 <= value < np.inf, "a time (s) of at least 0"
        elif name == "blinding":
            good = np.shape(value) == (2,) and all(0 <= v < np.inf for v in value)
            rule = "two times (s) of at least 0, before and after"
        elif name == "stacking":
            good, rule = value in ("avg", "max"), "'avg' or 'max'"
        elif name == "batch_size":
            good, rule = value >= 1 and value % 1 == 0, "a whole number of at least 1"
        else:
            good, rule = isinstance(value, bool | np.bool_), "True or False"
        if not good:
            whose = ", the default of these weights" if options[name] is None else ""
            raise ValueError(f"{name}: must be {rule}, got {value!r}{whose}")
    return values


def _prepared(entry: dict, options: dict, waveforms) -> tuple[dict, _lanes.Lanes, dict]:
    """The options for weights of this registry `entry` (its defaults where None
    is given), and the lanes of `waveforms`, all checked before anything is
    downloaded; and what seis-ml is given of both but for the samples."""
    values = _checked(options, entry["defaults"])
    rate, n = entry["sampling_rate"], entry["in_samples"]
    overlap = round(values["overlap"] * rate)
    if overlap >= n:
        raise ValueError(
            f"overlap: must be below the model's window of {n / rate:g} s, got "
            f"{values['overlap']}"
        )
    blinding = tuple(round(b * rate) for b in values["blinding"])
    if sum(blinding) >= n:
        raise ValueError(
            f"blinding: must leave some of the model's window of {n / rate:g} s, got "
            f"{values['blinding']}"
        )
    flexible = values["flexible_horizontal_components"]
    order = entry["component_order"]
    lanes, rates = lanes_for(
        waveforms, order, flexible, values["strict"], rate, SLOWEST
    )
    needs = ("component_order", "in_samples", "norm", "norm_axes", "taper", "filter")
    how = ("stacking", "strict", "zerophase_resample", "batch_size")
    given = {
        "sampling_rate": rates,
        "start": lanes.start,
        "dtype": lanes.dtype,
        **{f"trace_{name}": code.tolist() for name, code in lanes.codes().items()},
        **{name: entry[name] for name in needs},
        "model_sampling_rate": rate,
        "overlap": float(overlap),
        "blinding": blinding,
        "flexible_horizontal_components": flexible,
        **{name: values[name] for name in how},
    }
    return values, lanes, given


# ----------------------------------------------------------------- outputs


def _warn_input(out: dict) -> None:
    """What SeisBench would warn about: one warning per kind."""
    skipped = []
    if out["short_fragments"]:
        skipped.append(
            "parts of the waveforms shorter than the model's window or misaligned "
            "were not annotated"
        )
    for kind, noun, what in (
        (
            "mismatching_records",
            "channel(s)",
            "had overlapping records that disagreed and were left out (those of a "
            "clock that drifts are joined by waveforms.chunk(time=None))",
        ),
        (
            "nan_samples",
            "instrument(s)",
            "not annotated where the model's window holds a NaN",
        ),
    ):
        if out[kind]:
            items = [f"{c} ({n:.{0 if n >= 1 else 2}f} s)" for c, n in out[kind]]
            skipped.append(_warn.warning_message(what, items, noun=noun))
    if skipped:
        _warn.warn(MissingWaveformWarning, "; ".join(skipped))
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
        _warn.warn(AdjustedWarning, "; ".join(adjusted))
    _warn.warn_events(
        RiskySettingWarning,
        "have both 1 and N (or 2 and E) components, taken as one instrument "
        "(select one, or pass settings={'flexible_horizontal_components': False})",
        out["both_horizontals"],
        noun="station(s)",
    )


def _codes(out: dict) -> list[tuple[str, ...]]:
    """Network, station, location and instrument code of each row of seis-ml's."""
    columns = (out[name].to_pylist() for name in (*NSLC[:3], "instrument"))
    return list(zip(*columns, strict=True))


def _table(
    codes, phase_hint, time, time_min, time_max, probability, polarity=None
) -> pd.DataFrame:
    """The table of the picks or detections of either engine, in one order."""
    df = T.new_rows(
        "picks",
        "seisbench",
        time=time,
        **dict(zip(NSLC, np.array(codes, dtype=object).reshape(-1, 4).T, strict=True)),
        phase_hint=phase_hint,
        polarity=polarity,
        evaluation_mode="automatic",
        evaluation_status="preliminary",
    ).drop(columns="event_id")
    df["probability"] = np.array(probability, dtype=np.float64)
    df["time_min"], df["time_max"] = time_min, time_max
    keys = ["time", *NSLC, "phase_hint"]
    return df.sort_values(keys, kind="stable", ignore_index=True)


def _found(waveforms, model, weights, outputs: tuple[str, ...], settings, **options):
    """The picks of a model on its ``outputs`` P and S, or its detections on
    ``Detection``. The samples are read as seis-ml asks for them, and let go."""
    kind = "detection" if outputs == ("Detection",) else "pick"
    options = {**options, **_SETTINGS, **check_settings(settings, _SETTINGS)}
    if _is_seisbench(model, weights):
        options = _checked(options, _seisbench.thresholds(model))
        return _table(**_seisbench.classify(model, waveforms, options, f"{kind}s"))
    model, weights, entry = W._entry(model, weights)
    labels = entry["labels"]
    if outputs[0] not in labels:
        raise ValueError(
            f"model: {model!r} has no detections, only picks; 'eqtransformer' has"
        )
    values, lanes, given = _prepared(entry, options, waveforms)

    if not len(lanes):  # (no weights to fetch for that)
        never = np.array([], "datetime64[ns]")
        return _table([], [], never, never, never, [])

    def read(lane, first, count, again):
        parts = lanes.read(lane, first, count, again)
        return [np.ascontiguousarray(x, dtype=np.float64) for x in parts]

    rules = [
        (labels.index(of), values[f"{of.lower()}_threshold"], kind) for of in outputs
    ]
    net = W._network(model, weights)
    out = _ml.pick(net, read, npts=lanes.npts, rules=rules, longest=PIECE, **given)
    _warn_input(out)
    start, end, peak = (
        out[name].astype("datetime64[ns]") for name in ("start", "end", "peak")
    )
    picks = kind == "pick"
    return _table(
        codes=_codes(out),
        phase_hint=[outputs[r] if picks else "" for r in out["rule"]],
        time=peak if picks else start,
        time_min=start,
        time_max=end,
        probability=out["peak_value"],
    )


def _spool(rows: Iterable[tuple]) -> Spool:
    """Annotations (network, station, location, instrument code, output of the
    model, start in ns, sampling rate, samples) as a patch for each instrument
    and stretch, with a channel for each output and the code as an attr."""
    stretches: dict[tuple, list] = {}
    for *site, output, start, rate, data in rows:
        of = (*site, start, rate, len(data))
        stretches.setdefault(of, []).append((output, data))
    patches = []
    for (*site, code, start, rate, count), found in stretches.items():
        outputs, data = zip(*found, strict=True)
        coords = recorded([[*site, output] for output in outputs])
        # (rounded as the times of ObsPy's traces are)
        time = {"time": time_grid(start, rate, count)}
        attrs = {"instrument": code}
        patches.append(Patch(np.stack(data), coords | time, ("seed_id", "time"), attrs))
    return Spool(patches)


# ------------------------------------------------------------------- public


@cite(*_CITES)
@takes_settings(_SETTINGS)
def model_pick(
    waveforms,
    model="phasenet",
    *,
    weights: str | None = None,
    p_threshold: float | None = None,
    s_threshold: float | None = None,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    Pick P and S phases with a deep-learning model, PhaseNet or EQTransformer.

    The model gives the probability of each phase at every sample. A pick is
    the highest point of a stretch above the threshold. The weights are
    SeisBench's, downloaded on first use, and the picks are SeisBench's too.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Raw waveforms at any sampling rate: anything `seis.spool()` reads. Each
        instrument (``HH``, ``HN``) is picked by itself. Files are read as they
        are needed.
    model : str or seisbench.models.WaveformModel, default "phasenet"
        ``"phasenet"`` or ``"eqtransformer"``, or a SeisBench model object,
        which SeisBench runs.
    weights : str, optional
        The name of the weights of `seis.pick.weights.available()`,
        ``"original"`` by default. A SeisBench object has its own.
    p_threshold, s_threshold : float, optional
        The probability that a pick needs, by default that of the weights
        (`seis.pick.weights.info()`).
    settings : dict, optional
        How the model is run, by SeisBench's names, only those you change, such as
        ``{"strict": True}``. None is the default of the weights:

        - ``overlap``, default None: How much the windows overlap that the model
          sees one after the other (s).
        - ``blinding``, default None: What is not used at the start and the end of a
          window (s, s). With an ``overlap`` below the sum of both, parts of the
          waveforms are not picked.
        - ``stacking``, default None: ``"avg"`` or ``"max"``: how overlapping
          windows are combined.
        - ``strict``, default None: Pick only where every component has data; else a
          missing component is zeros.
        - ``flexible_horizontal_components``, default None: Take components 1 and 2
          for N and E.
        - ``zerophase_resample``, default None: Filter with zero phase where the
          sampling rate falls by a whole factor, such as from 200 to 100 Hz; no
          effect at other rates.
        - ``batch_size``, default None: Windows in memory at once; no effect on the
          result.

    Returns
    -------
    pandas.DataFrame
        One row for each pick, by time, with its ``probability``, and the
        ``time_min`` and ``time_max`` of the stretch. ``channel`` is the
        instrument's code, such as ``HH``.

    Examples
    --------
    ```python
    from seis import examples, pick

    waveforms = examples.make_source().waveforms
    picks = pick.model_pick(waveforms, "phasenet", p_threshold=0.2)
    ```

    More in the [guide](../user-guide/model_pick.qmd).
    """
    return _found(**locals(), outputs=("P", "S"))


@cite(*_DETECTION_CITES)
@takes_settings(_SETTINGS)
def model_detection(
    waveforms,
    model="eqtransformer",
    *,
    weights: str | None = None,
    detection_threshold: float | None = None,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    Detect earthquakes with a deep-learning model, EQTransformer.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Raw waveforms, as for `model_pick()`.
    model : str or seisbench.models.WaveformModel, default "eqtransformer"
        ``"eqtransformer"``, or a SeisBench model object with detections.
        PhaseNet has none.
    weights : str, optional
        As for `model_pick()`.
    detection_threshold : float, optional
        The probability that a detection needs, by default that of the weights.
    settings : dict, optional
        How the model is run, by SeisBench's names, only those you change, such as
        ``{"strict": True}``. None is the default of the weights:

        - ``overlap``, default None: How much the windows overlap that the model
          sees one after the other (s).
        - ``blinding``, default None: What is not used at the start and the end of a
          window (s, s). With an ``overlap`` below the sum of both, parts of the
          waveforms are not picked.
        - ``stacking``, default None: ``"avg"`` or ``"max"``: how overlapping
          windows are combined.
        - ``strict``, default None: Pick only where every component has data; else a
          missing component is zeros.
        - ``flexible_horizontal_components``, default None: Take components 1 and 2
          for N and E.
        - ``zerophase_resample``, default None: Filter with zero phase where the
          sampling rate falls by a whole factor, such as from 200 to 100 Hz; no
          effect at other rates.
        - ``batch_size``, default None: Windows in memory at once; no effect on the
          result.

    Returns
    -------
    pandas.DataFrame
        One row for each detection: a pick table without phases, in which
        ``time`` and ``time_min`` are the start, ``time_max`` the end and
        ``probability`` the highest one.

    Examples
    --------
    ```python
    from seis import examples, pick

    detections = pick.model_detection(examples.make_source().waveforms)
    ```
    """
    return _found(**locals(), outputs=("Detection",))


@cite(*_CITES)
@takes_settings(_SETTINGS)
def model_characteristic(
    waveforms,
    model="phasenet",
    *,
    weights: str | None = None,
    settings: Mapping | None = None,
) -> Spool:
    """
    The probabilities on which `model_pick()` and `model_detection()` trigger.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Raw waveforms, as for `model_pick()`. All of them are in memory at once.
    model : str or seisbench.models.WaveformModel, default "phasenet"
        As for `model_pick()`.
    weights : str, optional
        As for `model_pick()`.
    settings : dict, optional
        How the model is run, by SeisBench's names, only those you change, such as
        ``{"strict": True}``. None is the default of the weights:

        - ``overlap``, default None: How much the windows overlap that the model
          sees one after the other (s).
        - ``blinding``, default None: What is not used at the start and the end of a
          window (s, s). With an ``overlap`` below the sum of both, parts of the
          waveforms are not picked.
        - ``stacking``, default None: ``"avg"`` or ``"max"``: how overlapping
          windows are combined.
        - ``strict``, default None: Pick only where every component has data; else a
          missing component is zeros.
        - ``flexible_horizontal_components``, default None: Take components 1 and 2
          for N and E.
        - ``zerophase_resample``, default None: Filter with zero phase where the
          sampling rate falls by a whole factor, such as from 200 to 100 Hz; no
          effect at other rates.
        - ``batch_size``, default None: Windows in memory at once; no effect on the
          result.

    Returns
    -------
    Spool
        A patch for each instrument and unbroken stretch, at the model's
        sampling rate. Its channels are the outputs of the model, such as
        ``PhaseNet_P``, and its attr ``instrument`` is the code of the
        instrument, such as ``HH``.

    Examples
    --------
    ```python
    from seis import examples, pick

    cf = pick.model_characteristic(examples.make_source().waveforms)
    p = cf.select(channel="PhaseNet_P")
    ```
    """
    return _probabilities(**locals())


def _probabilities(waveforms, model, weights, settings) -> Spool:
    options = _SETTINGS | check_settings(settings, _SETTINGS)
    if _is_seisbench(model, weights):
        return _spool(_seisbench.annotate(model, waveforms, _checked(options, {})))
    model, weights, entry = W._entry(model, weights)
    _, lanes, given = _prepared(entry, options, waveforms)
    if not len(lanes):
        return Spool([])
    net = W._network(model, weights)
    out = _ml.annotate(net, lanes.data, calib=np.ones(len(lanes)), **given)
    _warn_input(out)
    outputs = [f"{_NAMES[model]}_{entry['labels'][i]}" for i in out["label"]]
    starts, rates = out["start"].tolist(), out["sampling_rate"].tolist()
    codes = zip(*_codes(out), strict=True) if outputs else [()] * 4
    return _spool(zip(*codes, outputs, starts, rates, out["data"], strict=True))
