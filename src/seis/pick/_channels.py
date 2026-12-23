"""What a picking model reads of waveforms: its components, at rates at which
it finds something."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from seis.core import _lanes, _warn
from seis.pick import _catalog as C
from seis.warnings import MissingWaveformWarning

#: Channels sampled at this rate (Hz) or less are left out. The band-passes of
#: the models start at their Nyquist frequency, and nothing is found in them:
#: of 1,734 picks of PhaseNet in 4 h of six stations at 100 Hz, it finds 93 at
#: 4 Hz, 3 at 2.5 Hz, 2 at 2 Hz and none at 1 Hz.
SLOWEST = 2.0

#: The other names of components.
_SAME = {"1": "N", "2": "E", "N": "1", "E": "2"}


def _read(waveforms, components: Iterable[str]) -> _lanes.Lanes:
    """The lanes of `waveforms` of `components`, with a word on those whose
    component is not known."""
    if isinstance(waveforms, np.ndarray):
        raise TypeError(
            "the waveforms are an array: the functions on arrays, such as "
            "model_pick_arrays(), take windows of data"
        )
    lanes = _lanes.lanes(waveforms)
    C.warn_unnamed(lanes)
    return lanes.take(np.array([c[-1:] in components for c in lanes.channel], bool))


def _rows(order: str, flexible: bool) -> dict[str, int]:
    """The row of a model's input that each component is, 1 and 2 as N and E, or
    these as 1 and 2, if `flexible`."""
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
        MissingWaveformWarning,
        f"left out, as the model finds nothing at {SLOWEST:g} Hz or less",
        [lanes.ids[k] for k in np.flatnonzero(slow)],
        noun="channel(s)",
    )
    lanes = lanes.take(~slow)
    lanes.check_codes(range(len(lanes)))
    return lanes


def by_instrument(model, params: dict, waveforms) -> tuple[_lanes.Lanes, dict]:
    """
    The lanes of `waveforms` of the components of a SeisBench model, and which of
    them are of each instrument code (`HH`).

    SeisBench takes all instruments of a station as one, so it is given those of
    one code at a time. A hydrophone (`HDH`) goes with each instrument beside it.
    """
    order = getattr(model, "component_order", None) or "ZNE"
    flexible = params.get("flexible_horizontal_components", True)
    lanes = _read(waveforms, _rows(order, flexible))
    lanes.check_codes(range(len(lanes)))
    code = np.array([c[:-1] for c in lanes.channel], dtype=str)
    site = np.array([i.rpartition(".")[0] for i in lanes.ids], dtype=str)
    beside = np.array([c[-1] == "H" for c in lanes.channel], dtype=bool)
    beside &= np.isin(site, site[~beside])
    of = {}
    for one in np.unique(code[~beside]).tolist():
        own = ~beside & (code == one)
        of[one] = np.flatnonzero(own | (beside & np.isin(site, site[own])))
    return lanes, of
