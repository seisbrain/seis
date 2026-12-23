"""The deep-learning pickers by a SeisBench model object."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from seis.core.select import NSLC
from seis.core.times import to_datetime64
from seis.pick._channels import lanes_for

if TYPE_CHECKING:
    import obspy

#: SeisBench's polarity labels (Down, Up, and EQTransformer-Polarity's
#: Neither) as QuakeML polarities.
_POLARITY = {"U": "positive", "D": "negative", "N": "undecidable"}


#: SeisBench's names of the thresholds.
_THRESHOLDS = {
    "p_threshold": "P_threshold",
    "s_threshold": "S_threshold",
    "detection_threshold": "detection_threshold",
}


def thresholds(model) -> dict:
    """The thresholds of the weights of a SeisBench model; None for one without."""
    own = getattr(model, "default_args", {})
    return {name: own.get(of) for name, of in _THRESHOLDS.items()}


def _options(model, options: dict) -> dict:
    """The options by SeisBench's names, with its samples for seconds."""
    out = {_THRESHOLDS.get(name, name): value for name, value in options.items()}
    if "overlap" in out:
        out["overlap"] = round(out["overlap"] * model.sampling_rate)
    if "blinding" in out:
        out["blinding"] = tuple(round(b * model.sampling_rate) for b in out["blinding"])
    return out


def _streams(model, options: dict, waveforms) -> Iterator[tuple[str, obspy.Stream]]:
    """
    Each instrument code (`HH`) of `waveforms`, with the channels of it that the
    model reads as a plain ObsPy Stream.

    SeisBench takes all instruments of a station as one, the last by code over
    the others, so it is given one at a time. It changes the samples in place:
    they are copies.
    """
    import obspy

    lanes, rates = lanes_for(
        waveforms,
        getattr(model, "component_order", None) or "ZNE",
        options.get("flexible_horizontal_components", True),
        options.get("strict", False),
        getattr(model, "sampling_rate", None),
    )
    code = np.array([c[:-1] for c in lanes.channel], dtype=str)
    codes = {name: column.tolist() for name, column in lanes.codes().items()}
    for one in np.unique(code).tolist():
        traces = []
        for k in np.flatnonzero(code == one).tolist():
            header = {name: codes[name][k] for name in NSLC}
            header["sampling_rate"] = float(rates[k])
            header["starttime"] = obspy.UTCDateTime(ns=int(lanes.start[k]))
            traces.append(obspy.Trace(np.array(lanes.samples(k)), header))
        yield one, obspy.Stream(traces)


def classify(model, waveforms, options: dict, kind: str) -> dict:
    """The columns of `seis.pick._model._table()` of the ``"picks"`` or
    ``"detections"`` (`kind`) of a SeisBench model."""
    codes, found = [], []
    for code, stream in _streams(model, options, waveforms):
        of = getattr(model.classify(stream, **_options(model, options)), kind, None)
        if of is None:
            raise ValueError(f"model: {type(model).__name__} gives no {kind}")
        codes += [(*str(x.trace_id).split(".")[:3], code) for x in of]
        found += of

    def each(name: str) -> list:
        return [getattr(x, name, None) for x in found]

    start = to_datetime64(each("start_time"))
    # (a detection has no peak, no phase and no polarity)
    peak = to_datetime64(each("peak_time"))
    return {
        "codes": codes,
        "phase_hint": [phase or "" for phase in each("phase")],
        "time": np.where(np.isnat(peak), start, peak),
        "start_time": start,
        "end_time": to_datetime64(each("end_time")),
        "probability": each("peak_value"),
        "polarity": [_POLARITY.get(p) for p in each("polarity")],
    }


def annotate(model, waveforms, options: dict) -> Iterator[tuple]:
    """The rows of `seis.pick._model._spool()` by a SeisBench model."""
    for code, stream in _streams(model, options, waveforms):
        for tr in model.annotate(stream, **_options(model, options)):
            s = tr.stats
            site = s.network, s.station, s.location, code
            yield *site, s.channel, s.starttime.ns, s.sampling_rate, tr.data
