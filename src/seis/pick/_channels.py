"""What a picking model reads of waveforms: its components, at rates at which
it finds something, and at each time one instrument of a station."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from seis._seis import ml as _ml
from seis.core import _lanes, _warn
from seis.pick import _catalog as C
from seis.warnings import ChannelSkippedWarning, ModelComponentsWarning

#: Channels sampled at this rate (Hz) or less are left out. The band-passes of
#: the models start at their Nyquist frequency, and nothing is found in them:
#: of 1,734 picks of PhaseNet in 4 h of six stations at 100 Hz, it finds 93 at
#: 4 Hz, 3 at 2.5 Hz, 2 at 2 Hz and none at 1 Hz.
SLOWEST = 2.0

#: The other names of components.
_SAME = {"1": "N", "2": "E"}


def _read(stream, components: Iterable[str] | None = None) -> _lanes.Lanes:
    """The lanes of `stream` whose component a model can tell, with a word on
    the others; only those of `components`, if given."""
    if isinstance(stream, np.ndarray):
        raise TypeError(
            "the waveforms are an array: the functions on arrays, such as "
            "model_pick_arrays(), take windows of data"
        )
    lanes = _lanes.lanes(stream)
    C.warn_unnamed(lanes)
    lanes = lanes.take(lanes.channel != "")
    return lanes if components is None else lanes.take(_of(lanes, components))


def _of(lanes: _lanes.Lanes, components: Iterable[str]) -> np.ndarray:
    """Which lanes are of `components`."""
    return np.array([c[-1:] in components for c in lanes.channel], dtype=bool)


def _rows(order: str, flexible: bool) -> dict[str, int]:
    """The row of a model's input that each component is, 1 and 2 as N and E if
    `flexible`."""
    rows = {c: k for k, c in enumerate(order)}
    return {a: rows[b] for a, b in _SAME.items() if flexible and b in rows} | rows


def lanes_for(entry: dict, values: dict, stream) -> _lanes.Lanes:
    """The lanes of `stream` in which the model of a registry `entry`, with the
    keywords `values`, can find something, with a word on others of its
    components."""
    flexible = values["flexible_horizontal_components"]
    lanes = _read(stream, _rows(entry["component_order"], flexible))
    slow = lanes.rate <= SLOWEST
    _warn.warn_events(
        ChannelSkippedWarning,
        f"left out, as the model finds nothing at {SLOWEST:g} Hz or less",
        [lanes.ids[k] for k in np.flatnonzero(slow)],
        noun="channel(s)",
    )
    lanes = lanes.take(~slow)
    lanes.check_codes(range(len(lanes)))
    return lanes


def lanes_for_seisbench(model, params: dict, stream) -> _lanes.Lanes:
    """The lanes of `stream` for a SeisBench model, all of them, with a word on
    stations with several instruments."""
    lanes = _read(stream)
    lanes.check_codes(range(len(lanes)))
    order = getattr(model, "component_order", None) or "ZNE"
    rows = _rows(order, params.get("flexible_horizontal_components", True))
    _warn.warn_events(
        ModelComponentsWarning,
        "have several instruments at the same time, which SeisBench takes as "
        "one, the last by code over the others (select one by seed_channel "
        "before picking)",
        [
            f"{'.'.join(site)} ({', '.join(sorted(name for _, _, _, name in found))})"
            for site, found in _several(lanes.take(_of(lanes, rows)), rows).items()
        ],
        noun="station(s)",
    )
    return lanes


def _several(lanes: _lanes.Lanes, rows: dict[str, int]) -> dict[tuple, list[tuple]]:
    """The stations (network, station and location) with records of several
    instruments at the same time: of each instrument the code (of the channels,
    without the component), how many `rows` it has, its lanes, and its name (the
    code, or the channels if they have one letter)."""
    # (a record ends where the next sample would be, but for rounding)
    end = lanes.start + np.rint((lanes.npts - 0.01) * 1e9 / lanes.rate).astype(np.int64)
    stations: dict[tuple, list[tuple]] = {}
    for (*site, code), channels in lanes.by_instrument.items():
        of = np.sort(np.concatenate([*channels.values()]))
        found = stations.setdefault(tuple(site), [])
        name = code or "/".join(sorted(channels))
        found.append((code, len({rows[c] for c in channels}), of, name))

    def meet(found):
        """Whether two of these instruments have records at the same time."""
        for k, (_, _, of, _) in enumerate(found[1:], start=1):
            others = np.concatenate([lane for _, _, lane, _ in found[:k]])
            others = others[np.argsort(lanes.start[others])]
            before = np.searchsorted(lanes.start[others], end[of])
            reach = np.maximum.accumulate(end[others])[before - 1]
            if ((before > 0) & (reach > lanes.start[of])).any():
                return True
        return False

    return {site: found for site, found in stations.items() if meet(found)}


def one_at_a_time(
    lanes: _lanes.Lanes, rates: np.ndarray, start: np.ndarray, pipeline: dict
) -> _lanes.Lanes:
    """
    `lanes` with one instrument of a station at each time, the others cut, with
    a word on these stations. `rates`, `start` and the keywords `pipeline` are
    what the model is given.

    The instrument of the most components comes first, then the one sampled
    fastest (from the model's rate on all are alike), then a high-gain one
    (``H``), then by code; decided once, from all records. Where the model
    predicts something from it, the others are cut: they are read beside its
    records, those shorter than the model's window, and the seconds at the ends
    of the others that the model leaves out. What is left of them between two
    records may be shorter than a window: the warning says for how long the
    model would have predicted something from them alone.
    """
    rate = pipeline["model_sampling_rate"]
    flexible = pipeline["flexible_horizontal_components"]
    stations = _several(lanes, _rows(pipeline["component_order"], flexible))
    blind = round(sum(pipeline["blinding"]) / rate * 1e9)
    step = 1e9 / rates

    def order(instrument):
        code, components, of, _ = instrument
        return -components, -min(np.median(rates[of]), rate), code[1:2] != "H", code

    several, cut, parts = [], np.zeros(len(lanes), dtype=bool), []
    for site, found in stations.items():
        found.sort(key=order)
        left, taken = [], np.empty((2, 0), dtype=np.int64)
        read, alone = [], []
        for _, _, of, _ in found:
            rest = _cut(of, lanes.npts[of], start[of], step[of], taken, 2e9 / rate)
            part, first, last = _annotated(lanes, rest, rates, start, pipeline)
            left.append(part)
            read.append((first, last))
            if len(part) < len(rest):
                given = rates[of], start[of], lanes.npts[of]
                alone.append(_stretches(lanes.take(of), *given, pipeline))
            # The others are read to where its predictions start and from where
            # they end, but not through the middle, or they would be whole.
            middle = first + (last - first) // 2
            ends = np.minimum(first + blind, middle), np.maximum(last - blind, middle)
            taken = np.sort(np.hstack([taken, ends]), axis=1)
        of = np.concatenate([of for _, _, of, _ in found])
        left = np.concatenate(left)
        if left[:, 2].sum() < lanes.npts[of].sum():
            lost = _predicted(read + alone, pipeline) - _predicted(read, pipeline)
            lost = f"; {lost:.0f} s not picked" if lost >= 0.5 else ""
            names = ", ".join(name for *_, name in found)
            several.append(f"{'.'.join(site)} ({names}{lost})")
            cut[of] = True
            parts.append(left)
    if not several:
        return lanes
    _warn.warn_events(
        ChannelSkippedWarning,
        "have several instruments at the same time, of which one is read, the "
        "first named where it has a record as long as the model's window (to "
        "choose, select by seed_channel before picking)",
        several,
        noun="station(s)",
    )
    parts = np.concatenate([_whole(np.flatnonzero(~cut), lanes.npts[~cut]), *parts])
    lane, _, count = parts.T
    if np.array_equal(count, lanes.npts[lane]):
        return lanes.take(np.sort(lane))
    return _lanes.lanes(lanes.pieces(_lanes.Piece(*x) for x in parts.tolist()))


def _annotated(
    lanes: _lanes.Lanes, part: np.ndarray, rates, start, pipeline: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The parts of the lanes of one instrument (lane, first sample and count)
    without the rests of which the model annotates nothing, and the stretches
    (start and end, ns) that it annotates of them."""
    while True:
        lane, skipped, count = part.T
        begin = start[lane] + np.rint(skipped * 1e9 / rates[lane]).astype(np.int64)
        end = begin + np.rint(count * 1e9 / rates[lane]).astype(np.int64)
        first, last = _stretches(lanes.take(lane), rates[lane], begin, count, pipeline)
        there = np.searchsorted(first, end) > np.searchsorted(last, begin, "right")
        kept = there | (count == lanes.npts[lane])
        if kept.all():
            return part, first, last
        # (a rest may have been at odds with a record that is now annotated)
        part = part[kept]


def _predicted(stretches: list[tuple], pipeline: dict) -> float:
    """The seconds for which the model predicts something from `stretches` (the
    start and the end of each, ns), each once."""
    first, last = np.concatenate(stretches, axis=1)
    of = np.argsort(first)
    before, after = np.array(pipeline["blinding"]) / pipeline["model_sampling_rate"]
    first, last = first[of] + before * 1e9, last[of] - after * 1e9
    reach = np.maximum.accumulate(last)
    begin = np.maximum(first, np.append(first[:1], reach[:-1]))
    return float(np.maximum(reach - begin, 0).sum()) / 1e9


def trace_codes(lanes: _lanes.Lanes) -> dict:
    """The codes of the lanes, as the bindings take them."""
    return {f"trace_{name}": code.tolist() for name, code in lanes.codes().items()}


def _stretches(
    lanes: _lanes.Lanes, rates, start, npts, pipeline: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Where the model can annotate these lanes of one instrument: the start and
    the end (ns) of each stretch of at least a window, in order."""
    of = trace_codes(lanes) | {"dtype": lanes.dtype}
    found = _ml.stretches(rates, start, npts, **of, **pipeline)
    lasts = np.rint(found["npts"] * 1e9 / pipeline["model_sampling_rate"])
    of = np.argsort(found["start"])
    return found["start"][of], (found["start"] + lasts.astype(np.int64))[of]


def _whole(of: np.ndarray, npts: np.ndarray) -> np.ndarray:
    """All samples of the lanes `of`: lane, first sample and count."""
    return np.stack([of, 0 * of, npts], axis=1)


def _cut(of, npts, start, step, taken, gap) -> np.ndarray:
    """What is left of the lanes `of` (lane, first sample and count) beside the
    stretches `taken` (first and last time of each, ns), in parts at least `gap`
    (ns) apart."""
    parts = _whole(of, npts)
    low = np.searchsorted(taken[1], start, "right")
    high = np.searchsorted(taken[0], start + npts * step)
    out = [parts[high <= low]]
    for k in np.flatnonzero(high > low):
        # (in samples, but for rounding)
        first, last = (taken[:, low[k] : high[k]] - start[k]) / step[k]
        until = np.append(np.floor(first + 1e-3), npts[k])
        begin = np.ceil(np.maximum(last - 1e-3, until[:-1] + gap / step[k]))
        until = until.clip(0, npts[k]).astype(np.int64)
        begin = np.append(0, begin.clip(0, npts[k])).astype(np.int64)
        left = np.stack([np.full(len(begin), of[k]), begin, until - begin], axis=1)
        out.append(left[until > begin])
    return np.concatenate(out)
