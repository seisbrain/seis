"""What a picking model reads of waveforms: its components, at rates at which
it finds something, and at each time one instrument of a station."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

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


def usable_lanes(stream, components: Iterable[str] | None = None) -> _lanes.Lanes:
    """The lanes of `stream` whose component a model can tell, with a word on
    the others; only those of `components`, if given."""
    if isinstance(stream, np.ndarray):
        raise TypeError(
            "the waveforms are an array: the functions on arrays, such as "
            "model_pick_arrays(), take windows of data"
        )
    lanes = _lanes.lanes(stream, None if components is None else {*components, ""})
    C.warn_unnamed(lanes)
    lanes = lanes.take(lanes.channel != "")
    if components is not None:
        lanes = lanes.take(_of(lanes, components))
    lanes.check_codes(range(len(lanes)))
    return lanes


def _of(lanes: _lanes.Lanes, components: Iterable[str]) -> np.ndarray:
    """Which lanes are of `components`."""
    return np.array([c[-1:] in components for c in lanes.channel], dtype=bool)


def lanes_for(entry: dict, values: dict, stream) -> _lanes.Lanes:
    """The lanes of `stream` that the model of a registry `entry` reads with
    the keywords `values`, with a word on others of its components."""
    components = set(entry["component_order"])
    if values["flexible_horizontal_components"]:
        components |= {a for a, b in _SAME.items() if b in components}
    lanes = usable_lanes(stream, components)
    slow = lanes.rate <= SLOWEST
    _warn.warn_events(
        ChannelSkippedWarning,
        f"left out, as the model finds nothing at {SLOWEST:g} Hz or less",
        [lanes.ids[k] for k in np.flatnonzero(slow)],
        noun="channel(s)",
    )
    lanes = lanes.take(~slow)
    rate = entry["sampling_rate"]
    window, blind = entry["in_samples"] / rate, sum(values["blinding"]) / rate
    several, parts = _one_at_a_time(lanes, rate, window, blind)
    if not several:
        return lanes
    _warn.warn_events(
        ChannelSkippedWarning,
        "have several instruments at the same time, of which one is read, the "
        "first whose record is as long as the model's window (to choose, select "
        "by seed_channel before picking)",
        several,
        noun="station(s)",
    )
    lane, _, count = parts.T
    if np.array_equal(count, lanes.npts[lane]):
        return lanes.take(np.sort(lane))
    return _lanes.lanes(lanes.pieces(_lanes.Piece(*x) for x in parts.tolist()))


def lanes_for_seisbench(model, stream) -> _lanes.Lanes:
    """The lanes of `stream` for a SeisBench model, all of them, with a word on
    stations with several instruments."""
    lanes = usable_lanes(stream)
    read = lanes.take(
        _of(lanes, {*(getattr(model, "component_order", None) or "ZNE"), *_SAME})
    )
    _warn.warn_events(
        ModelComponentsWarning,
        "have several instruments at the same time, which SeisBench takes as "
        "one, the last by code over the others (select one by seed_channel "
        "before picking)",
        _one_at_a_time(read, 100.0, 0.0, 0.0)[0],
        noun="station(s)",
    )
    return lanes


def _one_at_a_time(
    lanes: _lanes.Lanes, rate: float, window: float, blind: float
) -> tuple[list[str], np.ndarray]:
    """
    The stations (network, station and location) with records of several
    instruments (channel codes without the component) at the same time, and
    the parts of the lanes with one at a time: lane, first sample and count.

    The first instrument is that of the most components, then the one sampled
    fastest (from `rate` on all are alike), then a high-gain one (``H``), then
    by code; decided once, from all records. While it has records, the others
    are cut, but for the `blind` seconds at each end for which the model
    predicts nothing. Records shorter than the model's `window` (s), of which
    it picks nothing, come after the long ones of all instruments.
    """
    stations: dict[tuple, list[tuple]] = {}
    for (*site, code), channels in lanes.by_instrument.items():
        of = np.concatenate([*channels.values()])
        speed = min(round(float(np.median(lanes.rate[of])) / rate, 2), 1.0)
        components = {_SAME.get(c, c) for c in channels}
        order = (-len(components), -speed, code[1:2] != "H", code)
        stations.setdefault(tuple(site), []).append((order, of))
    several, kept = [], []
    for site, found in stations.items():
        found.sort(key=lambda instrument: instrument[0])
        parts = [np.stack([of, 0 * of, lanes.npts[of]], axis=1) for _, of in found]
        if len(found) > 1:
            given = sum(int(p[:, 2].sum()) for p in parts)
            parts = _beside(lanes, parts, window * 1e9, blind * 1e9)
            if sum(int(p[:, 2].sum()) for p in parts) < given:
                codes = ", ".join(code for (*_, code), _ in found)
                several.append(f"{'.'.join(site)} ({codes})")
        kept += parts
    return several, np.concatenate(kept) if kept else np.empty((0, 3), dtype=np.int64)


def _beside(
    lanes: _lanes.Lanes, parts: list[np.ndarray], window: float, blind: float
) -> list[np.ndarray]:
    """What is left of the `parts` of each instrument of a station beside
    those of the instruments before it (`window` and `blind` in ns)."""

    def lasting(part):
        first, last, which = _joined(*_times(lanes, part))
        return (last - first)[which]

    long = [lasting(part) >= window for part in parts]
    parts = [part[at] for part, at in zip(parts, long, strict=True)] + [
        part[~at] for part, at in zip(parts, long, strict=True)
    ]
    out, taken = [], np.empty((2, 0))
    for part in parts:
        left = _cut(lanes, part, taken)
        # (what is cut to less than a window is of no use)
        whole = left[:, 2] == lanes.npts[left[:, 0]]
        left = left[whole | (lasting(left) >= window)]
        out.append(left)
        first, last, _ = _joined(*_times(lanes, left))
        seen = np.stack([first + blind, last - blind])
        taken = np.hstack([taken, seen[:, seen[0] < seen[1]]])
        taken = np.stack(_joined(*taken, 0.0)[:2])
    return out


def _cut(lanes: _lanes.Lanes, parts: np.ndarray, taken: np.ndarray) -> np.ndarray:
    """The `parts`, whole lanes, without the stretches `taken` (the first and
    the last time of each, ns)."""
    start, end, step = _times(lanes, parts)
    low = np.searchsorted(taken[1], start)
    high = np.searchsorted(taken[0], end, "right")
    out = [parts[high <= low]]
    for k in np.flatnonzero(high > low):
        lane, _, count = parts[k]
        first, last = (taken[:, low[k] : high[k]] - start[k]) / step[k]
        begin = np.append(0, np.floor(last) + 1).clip(0, count).astype(np.int64)
        until = np.append(np.ceil(first), count).clip(0, count).astype(np.int64)
        left = np.stack([np.full(len(begin), lane), begin, until - begin], axis=1)
        out.append(left[until > begin])
    return np.concatenate(out)


def _times(lanes: _lanes.Lanes, parts: np.ndarray) -> tuple[np.ndarray, ...]:
    """The first and the last sample of `parts`, and the time between two (ns)."""
    lane, first, count = parts.T
    step = 1e9 / lanes.rate[lane]
    start = lanes.start[lane] + first * step
    return start, start + (count - 1) * step, step


def _joined(start: np.ndarray, end: np.ndarray, step) -> tuple[np.ndarray, ...]:
    """The stretches covered by records of which one follows the other after a
    `step`: the first and the last time of each, and the one of each record."""
    order = np.argsort(start, kind="stable")
    reach = np.maximum.accumulate((end + 1.5 * step)[order])
    new = np.append(True, start[order][1:] > reach[:-1])[: len(order)]
    which = np.empty(len(order), dtype=np.int64)
    which[order] = np.cumsum(new) - 1
    last = np.full(int(new.sum()), -np.inf)
    np.maximum.at(last, which, end)
    return start[order][new], last, which
