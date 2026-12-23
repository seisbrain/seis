"""
The station delays of the locators, in one form: ``(station, phase, delay
s)``, the station a code (every channel of the station) or ``NET.STA``
(the station of one network, where several networks use its code); or the
table of `seis.locate.invert_velocity_model()`.
`seis.locate.hypoinverse.locate()` and `seis.locate.nonlinloc.locate()`
read them here, so the same list works in both.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

import numpy as np
import pandas as pd

from seis.core._checks import floats, require_columns

_COLUMNS = {"p_delay": "P", "s_delay": "S"}
#: What else the table of `seis.locate.invert_velocity_model()` has.
_UNREAD = ("p_delay_uncertainty", "s_delay_uncertainty")


def check_delays(
    delays, *, phases: Collection[str] | None = None, max_delay: float = math.inf
) -> dict[tuple[str, str], float]:
    """
    ``delays``, a sequence of ``(station, phase, delay s)``, as a mapping
    from ``(station, phase)`` to the delay, checked (``ValueError``): a
    station code or ``NET.STA``, a phase of ``phases`` (any phase code
    when None), a finite delay at most ``max_delay`` in size, and each
    station and phase once. A table has a row per station: ``network``,
    ``station``, ``p_delay`` and ``s_delay`` (missing for none), and no other
    column but the uncertainties of `seis.locate.invert_velocity_model()`.
    """
    if isinstance(delays, pd.DataFrame):
        known = ("network", "station", *_COLUMNS)
        require_columns(delays, known, "delays")
        if unknown := [c for c in delays if c not in (*known, *_UNREAD)]:
            raise ValueError(
                f"delays: unknown column(s) {unknown}; there are {', '.join(known)}"
            )
        names = delays["network"] + "." + delays["station"]
        delays = [
            (name, phase, delay)
            for column, phase in _COLUMNS.items()
            for name, delay in zip(
                names, floats(delays[column], f"delays.{column}"), strict=True
            )
            if not np.isnan(delay)
        ]
    if isinstance(delays, str) or not isinstance(delays, Sequence):
        raise ValueError(
            f"delays: must be a sequence of (station, phase, delay s), got {delays!r}"
        )
    out: dict[tuple[str, str], float] = {}
    for entry in delays:
        try:
            if isinstance(entry, str):
                raise TypeError
            station, phase, value = entry
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"delays: each entry is (station, phase, delay s), not {entry!r}"
            ) from None
        if not isinstance(station, str) or not station.strip("."):
            raise ValueError(
                f"delays: the station must be a code or NET.STA, not {station!r}"
            )
        if phases is None:
            if not isinstance(phase, str) or not phase:
                raise ValueError(f"delays: the phase must be a code, not {phase!r}")
        elif not isinstance(phase, str) or phase not in phases:
            names = " or ".join(repr(p) for p in phases)
            raise ValueError(f"delays: the phase must be {names}, not {phase!r}")
        if not (math.isfinite(value) and abs(value) <= max_delay):
            limit = "" if math.isinf(max_delay) else f" and at most {max_delay:g} s"
            raise ValueError(
                f"delays: the delay of {station} {phase} must be finite{limit} "
                f"in size, not {value!r}"
            )
        if (station, phase) in out:
            raise ValueError(f"delays: {station} {phase} is given twice")
        out[station, phase] = value
    return out


def station_delays(
    delays: dict[tuple[str, str], float], network, station
) -> dict[tuple[str, str, str], float]:
    """
    The delays of `check_delays()`'s mapping by network, station and
    phase, for the stations given by their ``network`` and ``station``
    codes (one pair per channel, repeats allowed: every station a call
    knows, picked or not). ``ValueError`` for a key that matches no
    station, a code that several networks use (name it ``NET.STA``) and a
    station and phase given twice (as a code and as ``NET.STA``).
    """
    pairs = set(
        zip(
            np.asarray(network, dtype=object).tolist(),
            np.asarray(station, dtype=object).tolist(),
            strict=True,
        )
    )
    networks: dict[str, list[str]] = {}
    for net, sta in sorted(pairs):
        networks.setdefault(sta, []).append(net)
    out: dict[tuple[str, str, str], float] = {}
    unknown = []
    for (key, phase), value in delays.items():
        net, dot, sta = key.partition(".")
        if dot:
            if (net, sta) not in pairs:
                unknown.append(key)
                continue
        elif key not in networks:
            unknown.append(key)
            continue
        else:
            sta = key
            if len(networks[sta]) > 1:
                raise ValueError(
                    f"delays: station {sta} is in networks "
                    f"{', '.join(networks[sta])}; name one as NET.STA "
                    f"({networks[sta][0]}.{sta})"
                )
            net = networks[sta][0]
        if (net, sta, phase) in out:
            raise ValueError(
                f"delays: {net}.{sta} {phase} is given twice (as {sta} and {net}.{sta})"
            )
        out[net, sta, phase] = value
    if unknown:
        raise ValueError(
            f"delays: {len(unknown)} station(s) not among the stations: "
            f"{', '.join(dict.fromkeys(unknown))} (a station code, or NET.STA)"
        )
    return out
