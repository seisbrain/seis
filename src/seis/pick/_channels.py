"""What a picking model reads of waveforms: its components, at rates that it
can be given."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from seis.core import _lanes, _warn
from seis.pick import _catalog as C
from seis.warnings import MissingWaveformWarning

#: The other names of components.
_SAME = {"1": "N", "2": "E", "N": "1", "E": "2"}


def lanes_for(
    waveforms,
    order: str,
    flexible: bool,
    strict: bool,
    rate: float | None,
    slowest: float = 0.0,
) -> tuple[_lanes.Lanes, np.ndarray]:
    """The lanes of `waveforms` of the components `order` of a model (1 and 2
    as N and E, or these as 1 and 2, if `flexible`), above `slowest` (Hz), and
    the rate of each for a model at `rate` (`_even_rates()`). One warning counts
    the lanes without a channel code, one names the slow ones. ``ValueError`` if
    `strict` and no instrument has all of the components."""
    lanes = _lanes.lanes(waveforms)
    C.warn_unnamed(lanes)
    read = {*order, *(a for a, b in _SAME.items() if flexible and b in order)}
    lanes = lanes.take(np.array([c[-1:] in read for c in lanes.channel], bool))
    slow = lanes.rate <= slowest
    _warn.warn_events(
        MissingWaveformWarning,
        f"left out, as the model finds nothing at {slowest:g} Hz or less",
        [lanes.ids[k] for k in np.flatnonzero(slow)],
        noun="channel(s)",
    )
    lanes = C.not_none(lanes.take(~slow), read, waveforms)
    if (
        strict
        and len(lanes)
        and not any(
            all(c in found or (flexible and _SAME.get(c) in found) for c in order)
            for found in lanes.by_instrument.values()
        )
    ):
        raise ValueError(
            "strict: no instrument has all components of the model, " + ", ".join(order)
        )
    lanes.check_codes(range(len(lanes)))
    return lanes, _even_rates(lanes, rate)


def _even_rates(lanes: _lanes.Lanes, rate: float | None) -> np.ndarray:
    """
    The rate of each lane for a model at `rate`, which resamples by the ratio of
    the two: as the file states it, but the next one with a ratio of whole
    numbers up to 10,000 (or `rate` itself within 1e-4 of it) where the times
    stay within a sample. A record without such a ratio is resampled whole, and
    loses amplitude: SAC files at 120 Hz say 119.9999904 Hz.

    ``ValueError`` where the times of a record leave the stated rate by a sample
    or more: its clock drifts.
    """
    if rate is None:
        return lanes.rate
    went = lanes.npts * np.abs(lanes.speed - 1.0)
    if (drift := np.flatnonzero(went >= 1.0)).size:
        ids = [f"{lanes.ids[k]} ({went[k]:.1f} samples)" for k in drift]
        what = "have a clock that drifts from their sampling rate"
        raise ValueError(
            f"waveforms: {_warn.warning_message(what, ids, noun='channel(s)')}; bring "
            f"them to one rate first, as waveforms.resample(time={1 / rate:g}) does"
        )
    near = np.empty(len(lanes))
    for r in np.unique(lanes.rate).tolist():
        most = max(1, int(10_000 * min(1.0, rate / r)))
        ratio = Fraction(r / rate).limit_denominator(most)
        near[lanes.rate == r] = rate * (
            1.0 if abs(r / rate - 1) < 1e-4 else float(ratio)
        )
    within = lanes.npts * np.abs(near / lanes.rate - 1.0) < 1.0
    return np.where(within, near, lanes.rate)
