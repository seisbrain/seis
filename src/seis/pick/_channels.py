"""What a picking model reads of waveforms: its components, at rates at which
it finds something, and the instruments of a station that are needed."""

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


def _read(waveforms, components: Iterable[str] | None = None) -> _lanes.Lanes:
    """The lanes of `waveforms` whose component a model can tell, with a word on
    the others; only those of `components`, if given."""
    if isinstance(waveforms, np.ndarray):
        raise TypeError(
            "the waveforms are an array: the functions on arrays, such as "
            "model_pick_arrays(), take windows of data"
        )
    lanes = _lanes.lanes(waveforms)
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


def lanes_for(entry: dict, values: dict, waveforms) -> _lanes.Lanes:
    """The lanes of `waveforms` in which the model of a registry `entry`, with the
    keywords `values`, can find something, with a word on others of its
    components."""
    flexible = values["flexible_horizontal_components"]
    lanes = _read(waveforms, _rows(entry["component_order"], flexible))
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


def lanes_for_seisbench(model, params: dict, waveforms) -> _lanes.Lanes:
    """The lanes of `waveforms` for a SeisBench model, all of them, with a word on
    stations with several instruments."""
    lanes = _read(waveforms)
    lanes.check_codes(range(len(lanes)))
    order = getattr(model, "component_order", None) or "ZNE"
    rows = _rows(order, params.get("flexible_horizontal_components", True))
    _warn.warn_events(
        ModelComponentsWarning,
        "have several instruments at the same time, which SeisBench takes as "
        "one, the last by code over the others (select one by channel "
        "before picking)",
        [
            f"{'.'.join(site)} ({', '.join(sorted(names))})"
            for site, names in _several(lanes.take(_of(lanes, rows))).items()
        ],
        noun="station(s)",
    )
    return lanes


def _name(code: str, channels: Iterable[str]) -> str:
    """The name of an instrument: its code (of the channels, without the
    component), or the channels if they have one letter."""
    return code or "/".join(sorted(channels))


def _several(lanes: _lanes.Lanes) -> dict[tuple, list[str]]:
    """The stations (network, station and location) with records of several
    instruments at the same time, and the names of these."""
    # (a record ends where the next sample would be, but for rounding)
    end = lanes.start + np.rint((lanes.npts - 0.01) * lanes.step).astype(np.int64)
    stations: dict[tuple, dict[str, np.ndarray]] = {}
    for (*site, code), channels in lanes.by_instrument.items():
        found = stations.setdefault(tuple(site), {})
        found[_name(code, channels)] = np.concatenate([*channels.values()])

    def meet(found):
        """Whether two of these instruments have records at the same time."""
        for k, of in enumerate(found[1:], start=1):
            others = np.concatenate(found[:k])
            others = others[np.argsort(lanes.start[others])]
            before = np.searchsorted(lanes.start[others], end[of])
            reach = np.maximum.accumulate(end[others])[before - 1]
            if ((before > 0) & (reach > lanes.start[of])).any():
                return True
        return False

    return {
        site: [*found] for site, found in stations.items() if meet([*found.values()])
    }


def one_at_a_time(lanes: _lanes.Lanes, given: dict, pipeline: dict) -> _lanes.Lanes:
    """
    `lanes` without the instruments that seis-ml does not need, as others of
    their station come first all the time, with a word on the stations with
    several. `given` is what seis-ml is given of the lanes (`_model._given()`),
    and `pipeline` its keywords.

    seis-ml chooses (`crates/seis-ml/src/choice.rs`). Here it only says what it
    will do, as far as the times of the records tell, before any is read.
    """
    share = _ml.shares(npts=lanes.npts, **given, **pipeline)
    alone, chosen = share["alone"], share["chosen"]
    stations: dict[tuple, list[tuple]] = {}
    for (*site, code), channels in lanes.by_instrument.items():
        of = next(iter(channels.values()))[0]
        found = -chosen[of], _name(code, channels), alone[of]
        stations.setdefault(tuple(site), []).append(found)
    _warn.warn_events(
        ChannelSkippedWarning,
        "have several instruments at the same time, of which one is picked: that of "
        "the most components, then the one sampled fastest (to choose, select by "
        "channel before picking)",
        [
            f"{'.'.join(site)} ({', '.join(name for _, name, _ in sorted(found))})"
            for site, found in stations.items()
            # (their records may begin and end a sample apart)
            if any(alone + less >= 0.5 for less, _, alone in found)
        ],
        noun="station(s)",
    )
    return lanes if share["read"].all() else lanes.take(share["read"])
