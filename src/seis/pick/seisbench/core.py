"""SeisBench's picks, detections and annotations as seis tables and spools."""

from __future__ import annotations

import importlib
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from seis._patch import Spool
from seis.core import _lanes
from seis.core import tables as T
from seis.core.select import NSLC
from seis.core.times import to_datetime64
from seis.pick._channels import by_instrument
from seis.pick._model import Clocks, annotation_spool

if TYPE_CHECKING:
    import obspy

EXTRA_COLUMNS = ("strength", "start_time", "end_time")
"""
Columns of `picks_table()` and `detections_table()` after the pick
schema of `seis.core._schema` (``event_id`` left out): ``strength``
(SeisBench's ``peak_value``, the model's probability), ``start_time``
and ``end_time`` (where the probability rose above and fell below the
trigger thresholds; NaT where SeisBench gives none). ``strength`` and
``end_time`` mean what they mean in `seis.pick.EXTRA_COLUMNS`.
"""

#: The oldest SeisBench whose ``classify`` returns a ``ClassifyOutput``.
_MIN_VERSION = (0, 5)
_INSTALL = "pip install 'seis[seisbench]'"

#: SeisBench's polarity labels (Down, Up, and EQTransformer-Polarity's
#: Neither) as QuakeML polarities.
_POLARITY = {"U": "positive", "D": "negative", "N": "undecidable"}


def _require_seisbench() -> None:
    """Import SeisBench (which does not import torch) and check its
    version, or raise ``ImportError`` naming the extra that installs it."""
    try:
        seisbench = importlib.import_module("seisbench")
    except ImportError as e:
        raise ImportError(f"seis.pick.seisbench needs SeisBench: {_INSTALL}") from e
    version = str(getattr(seisbench, "__version__", "0"))
    found = tuple(int(x) for x in re.findall(r"\d+", version)[:2])
    if found < _MIN_VERSION:
        raise ImportError(
            "seis.pick.seisbench needs SeisBench 0.5 or newer, not "
            f"{version}: {_INSTALL}"
        )


def _pick_frame(picks) -> pd.DataFrame:
    """
    SeisBench picks (or detections) as one row each: ``trace_id``,
    ``time`` (``peak_time``, else ``start_time``; NaT for neither), ``start_time``,
    ``end_time``, ``peak_value`` (NaN for none), ``phase`` and
    ``polarity`` (None for none), in their order. A detection has no
    ``peak_time``, ``phase`` or ``polarity``.
    """
    picks = list(picks)

    def values(name: str) -> list:
        return [getattr(p, name, None) for p in picks]

    peak = to_datetime64(values("peak_time"))
    start = to_datetime64(values("start_time"))
    value = values("peak_value")
    return pd.DataFrame(
        {
            "trace_id": [str(p.trace_id) for p in picks],
            "time": np.where(np.isnat(peak), start, peak),
            "start_time": start,
            "end_time": to_datetime64(values("end_time")),
            "peak_value": np.array(
                [np.nan if v is None else float(v) for v in value], dtype=float
            ),
            # (object columns: pandas would make None NaN in a str column)
            "phase": pd.Series(values("phase"), dtype=object),
            "polarity": pd.Series(values("polarity"), dtype=object),
        }
    )


def _codes(trace_ids: pd.Series) -> list[list[str]]:
    """Network, station, location and channel of SeisBench trace ids
    (``NET.STA.LOC``, channel empty, or ``NET.STA.LOC.CHA``)."""
    out = []
    for tid in trace_ids:
        parts = tid.split(".")
        if len(parts) not in (3, 4):
            raise ValueError(
                f"trace_id {tid!r} is not NET.STA.LOC or NET.STA.LOC.CHA, as "
                "SeisBench names traces"
            )
        out.append(parts + [""] * (4 - len(parts)))
    return [list(c) for c in zip(*out, strict=True)] if out else [[], [], [], []]


def _polarities(values) -> list[str | None]:
    out = []
    for v in values:
        if v is not None and v not in _POLARITY:
            raise ValueError(
                f"unknown SeisBench polarity {v!r}; expected one of {list(_POLARITY)}"
            )
        out.append(None if v is None else _POLARITY[v])
    return out


def _table(frame: pd.DataFrame) -> pd.DataFrame:
    """The pick table of `_pick_frame()` rows, sorted by time."""
    network, station, location, channel = _codes(frame["trace_id"])
    n = len(frame)
    df = T.new_rows(
        "picks",
        "seisbench",
        time=frame["time"].to_numpy(),
        network=network,
        station=station,
        location=location,
        channel=channel,
        phase_hint=[p or "" for p in frame["phase"]],
        polarity=_polarities(frame["polarity"]),
        onset=[None] * n,
        uncertainty=np.full(n, np.nan),
        evaluation_mode=["automatic"] * n,
        evaluation_status=["preliminary"] * n,
    ).drop(columns="event_id")
    df["strength"] = frame["peak_value"].to_numpy()
    df["start_time"] = frame["start_time"].to_numpy()
    df["end_time"] = frame["end_time"].to_numpy()
    return df.sort_values("time", kind="stable", ignore_index=True)


def picks_table(picks) -> pd.DataFrame:
    """
    A pick table of SeisBench picks.

    Parameters
    ----------
    picks : list of seisbench.util.Pick
        SeisBench picks, such as ``model.classify(stream).picks``. Anything
        with their attributes (``trace_id``, ``peak_time``, ``start_time``,
        ``end_time``, ``peak_value``, ``phase`` and, if present,
        ``polarity``) is taken.

    Returns
    -------
    pandas.DataFrame
        One row per pick, sorted by time: the columns of the pick schema
        (`seis.core.tables.SCHEMAS`) without ``event_id``, as in the tables of
        `seis.pick`, plus `EXTRA_COLUMNS`. ``time`` is the
        ``peak_time`` (the ``start_time`` of a pick without one);
        ``network``, ``station`` and ``location`` come from the
        ``trace_id`` (``NET.STA.LOC``); ``channel`` is empty, as SeisBench
        picks an instrument's components together (the ``CHA`` of a
        ``NET.STA.LOC.CHA`` id fills it); ``phase_hint`` is the
        ``phase``; ``strength`` is the ``peak_value``; ``polarity`` is
        positive, negative or undecidable for SeisBench's ``U``, ``D``
        and ``N``. The picks are automatic and preliminary, with method
        ``smi:local/seis/method/seisbench``. `seis.associate.octo.associate()`
        takes the table as it is.

    Raises
    ------
    ValueError
        For a ``trace_id`` that is not ``NET.STA.LOC`` or
        ``NET.STA.LOC.CHA``, or an unknown polarity.

    Examples
    --------
    ```python
    from seis.pick import seisbench

    output = model.classify(st)  # a SeisBench model
    picks = seisbench.picks_table(output.picks)
    ```
    """
    return _table(_pick_frame(picks))


def detections_table(detections) -> pd.DataFrame:
    """
    A table of SeisBench detections, in the form of a pick table.

    Parameters
    ----------
    detections : list of seisbench.util.Detection
        SeisBench detections, such as ``model.classify(stream).detections``
        of EQTransformer. Anything with their attributes (``trace_id``,
        ``start_time``, ``end_time``, ``peak_value``) is taken.

    Returns
    -------
    pandas.DataFrame
        The columns of `picks_table()`, one row per detection, sorted by
        time: ``time`` and ``start_time`` are the detection's start,
        ``end_time`` its end, ``strength`` its ``peak_value``, and
        ``phase_hint`` is empty, as for the detections of
        `seis.pick.trigger()` with ``phases={"Z": None}``.

    Raises
    ------
    ValueError
        For a ``trace_id`` that is not ``NET.STA.LOC`` or
        ``NET.STA.LOC.CHA``.

    Examples
    --------
    ```python
    from seis.pick import seisbench

    output = model.classify(st)  # EQTransformer
    detections = seisbench.detections_table(output.detections)
    ```
    """
    return _table(_pick_frame(detections))


def annotations(waveforms) -> Spool:
    """
    SeisBench's annotations (``model.annotate(stream)``) as a spool.

    Parameters
    ----------
    waveforms : obspy.Stream
        The stream ``model.annotate()`` returns: one trace per instrument
        and model output, with the output named in the channel code.

    Returns
    -------
    Spool
        Probabilities between 0 and 1, as `seis.pick.model_characteristic()`
        gives them: a patch per instrument and interval whose channels are
        the model's outputs (``channel`` ``PhaseNet_P``, ``PhaseNet_S``,
        ``PhaseNet_N``, ``EQTransformer_Detection``, ...).

    Raises
    ------
    TypeError
        If ``waveforms`` is not an ObsPy Stream.

    Examples
    --------
    ```python
    from seis.pick import seisbench

    cf = seisbench.annotations(model.annotate(st))
    cf.select(channel="PhaseNet_P")
    ```
    """
    import obspy

    if not isinstance(waveforms, obspy.Stream):
        raise TypeError(f"expected an obspy Stream, not {type(waveforms).__name__}")
    return annotation_spool(_rows(waveforms))


def _rows(waveforms: obspy.Stream, code=None, clocks: Clocks | None = None) -> zip:
    """The rows of `annotation_spool()` of SeisBench's annotations of the
    instrument `code`, with the times put back where they are those of `clocks`."""
    codes = {name: [tr.stats[name] for tr in waveforms] for name in NSLC}
    output, codes["instrument"] = codes.pop("channel"), [code] * len(waveforms)
    start = np.array([tr.stats.starttime.ns for tr in waveforms], dtype=np.int64)
    rate = np.array([tr.stats.sampling_rate for tr in waveforms], dtype=float)
    if clocks is not None:
        npts = np.array([max(len(tr), 1) for tr in waveforms], dtype=np.int64)
        start, rate = clocks.stretches(codes, start, rate, npts)
    data = [tr.data for tr in waveforms]
    columns = (*codes.values(), output, start.tolist(), rate.tolist(), data)
    return zip(*columns, strict=True)


def _plain(lanes: _lanes.Lanes, clocks: Clocks, of: np.ndarray) -> obspy.Stream:
    """
    The lanes `of` an instrument as a plain ObsPy Stream, with writable copies of
    the samples, which SeisBench changes in place.

    A trace has the rate that its file states and the time that its recorder
    counted, as in `seis.pick.model_pick()`, so that SeisBench does not
    resample for a clock that drifts; `clocks` puts the times back.
    """
    import obspy

    codes = {name: column.tolist() for name, column in lanes.codes(of).items()}
    traces = []
    for i, k in enumerate(of.tolist()):
        header = {name: codes[name][i] for name in NSLC}
        header["sampling_rate"] = float(clocks.rates[k])
        header["starttime"] = obspy.UTCDateTime(ns=int(clocks.start[k]))
        traces.append(obspy.Trace(np.array(lanes.samples(k)), header))
    return obspy.Stream(traces)


def _each(model, waveforms, params: dict) -> tuple[Clocks, Iterator[tuple]]:
    """The clocks of the waveforms, and each instrument code with the plain stream
    of its channels."""
    _require_seisbench()
    lanes, of = by_instrument(model, params, waveforms)
    clocks = Clocks(lanes, getattr(model, "sampling_rate", None))
    return clocks, ((code, _plain(lanes, clocks, ks)) for code, ks in of.items())


def _classified(model, waveforms, params: dict, what: str, none: str) -> pd.DataFrame:
    """The table of what (``picks`` or ``detections``) a SeisBench model finds,
    each instrument by itself, at the times recorded; ``ValueError`` with `none`
    if it finds no such thing."""
    clocks, streams = _each(model, waveforms, params)
    found, instrument = [], []
    for code, plain in streams:
        of = getattr(model.classify(plain, **params), what, None)
        if of is None:
            raise ValueError(none)
        found += of
        instrument += [code] * len(of)
    frame = _pick_frame(found)
    codes = dict(zip(NSLC, _codes(frame["trace_id"]), strict=True))
    codes["instrument"] = instrument
    ids = zip(*(codes[name] for name in (*NSLC[:3], "instrument")), strict=True)
    frame["trace_id"] = list(map(".".join, ids))
    for name in ("time", "start_time", "end_time"):
        time = frame[name].to_numpy("datetime64[ns]")
        true = clocks.true(codes, time.astype(np.int64)).astype("datetime64[ns]")
        frame[name] = np.where(np.isnat(time), time, true)
    return _table(frame)


def characteristic(model, waveforms, **params) -> Spool:
    """
    Characteristic functions of waveforms from a SeisBench model.

    Calls ``model.annotate()`` with the waveforms and converts its result
    with `annotations()`.

    Parameters
    ----------
    model : seisbench.models.WaveformModel
        A SeisBench model, such as
        ``seisbench.models.PhaseNet.from_pretrained("original")``.
    waveforms : obspy.Stream, Patch or Spool
        The raw waveforms: a stream, or a `seis.Patch` or `seis.Spool`
        (anything `seis.spool()` reads). Traces are split at gaps (masked
        samples). The model filters and resamples the waveforms itself.
    **params
        SeisBench's ``annotate`` arguments, passed on unchanged (such as
        ``batch_size`` or ``overlap``).

    Returns
    -------
    Spool
        Probabilities between 0 and 1, as `annotations()` gives them. The attr
        ``instrument`` is the code of the instrument, such as ``HH``:
        ``spool.select(instrument="HH")``.

    Raises
    ------
    ImportError
        If SeisBench 0.5 or newer is not installed (the ``seis[seisbench]``
        extra).
    TypeError
        If ``waveforms`` are none.
    ValueError
        If several channels of a patch have the same codes.

    Warns
    -----
    MissingWaveformWarning
        For channels without a channel code, whose component is not known
        (left out).

    Notes
    -----
    SeisBench takes all instruments of a station as one, the last by code over
    the others, so it is given one instrument (``HH``, then ``LH``) at a time,
    and of that the components that the model reads. A hydrophone (``HDH``) goes
    with each instrument beside it.

    SeisBench preprocesses in place with ObsPy's methods, so it is given a
    plain ObsPy Stream with writable copies of the samples. Where the clock
    of a digitizer drifted, its traces have the rate that the file states, so
    that nothing is resampled for the drift, and the result has the recorded
    times again.

    Examples
    --------
    ```python
    import seisbench.models as sbm

    from seis.pick import seisbench

    model = sbm.PhaseNet.from_pretrained("original")
    cf = seisbench.characteristic(model, st)
    ```
    """
    clocks, streams = _each(model, waveforms, params)
    return annotation_spool(
        row
        for code, plain in streams
        for row in _rows(model.annotate(plain, **params), code, clocks)
    )


def pick(model, waveforms, **params) -> pd.DataFrame:
    """
    Pick waveforms with a SeisBench model.

    Calls ``model.classify()`` with the waveforms and returns its picks as
    `picks_table()` does.

    Parameters
    ----------
    model : seisbench.models.WaveformModel
        A SeisBench picker, such as
        ``seisbench.models.PhaseNet.from_pretrained("original")``.
    waveforms : obspy.Stream, Patch or Spool
        The raw waveforms: a stream, or a `seis.Patch` or `seis.Spool`
        (anything `seis.spool()` reads). Traces are split at gaps (masked
        samples). The model filters and resamples the waveforms itself.
    **params
        SeisBench's ``classify`` arguments, passed on unchanged (such as
        ``P_threshold``, ``S_threshold`` or ``batch_size``).

    Returns
    -------
    pandas.DataFrame
        The pick table of `picks_table()`; ``channel`` is the code of the
        instrument, such as ``HH``.

    Raises
    ------
    ImportError
        If SeisBench 0.5 or newer is not installed (the ``seis[seisbench]``
        extra).
    TypeError
        If ``waveforms`` are none.
    ValueError
        If the model gives no picks (a detector, such as CRED: use
        ``model.classify`` and `detections_table()`), or several channels
        of a patch have the same codes.

    Warns
    -----
    MissingWaveformWarning
        As `characteristic()`.

    Notes
    -----
    SeisBench is given a plain ObsPy Stream of one instrument at a time, as in
    `characteristic()`.

    Examples
    --------
    ```python
    import seisbench.models as sbm

    from seis.pick import seisbench

    model = sbm.PhaseNet.from_pretrained("original")
    picks = seisbench.pick(model, st, P_threshold=0.3)
    ```
    """
    none = (
        f"{type(model).__name__} gives no picks; for detections use "
        "detections_table(model.classify(stream).detections)"
    )
    return _classified(model, waveforms, params, "picks", none)
