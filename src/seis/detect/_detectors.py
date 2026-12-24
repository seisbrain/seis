"""Subspace detectors (`Detectors`), as every step takes them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis.core.tables import EventTables

from ._law import Law

#: The energy of noise in a window is taken from so many windows before it, their
#: median: few of them hold another earthquake.
WINDOWS_BEFORE = 10


@dataclass(frozen=True, eq=False)
class Detectors:
    """
    The subspace detectors of `make_detectors()`, which `scan()` runs.

    Parameters
    ----------
    table : pandas.DataFrame
        A row for each detector, its index the number that results call it by.

        - ``network``, ``station``, ``location``, ``instrument`` (the channel
          codes without their last letter) and ``components`` (their last
          letters, in the order of ``bases``).
        - ``sampling_rate`` (Hz).
        - ``n_events`` and ``n_dimensions``.
        - ``energy_captured``: the mean share (0 to 1) of the energy of the
          events that is in the subspace.
        - ``false_alarm_rate``: that of `make_detectors()` (a day, at the station).
        - ``threshold``: the statistic (0 to 1) from which on it detects.
    events : pandas.DataFrame
        A row for each event of each detector, by ``detector`` and time.

        - ``detector`` and ``event_id``.
        - ``time`` (``datetime64[ns]``): the reference time of its window, the
          same moment of the waveform for all events of a detector, their picks
          on average.
        - ``energy_captured``: the share of its energy in the subspace.
        - ``amplitude``: the root of the energy of its window, in the units of
          the waveforms, without that of the noise (with it if the records have no
          whole window before it); NaN if it is not above the noise.
        - ``magnitude``: its preferred one, NaN without.
    bases : tuple of numpy.ndarray
        For each detector its orthonormal waveforms (dimension, component,
        sample), the one that captures most energy first.
    waveforms : tuple of numpy.ndarray
        For each detector the windows of its events (event, component,
        sample), lined up, in the order of ``events`` and the units of the
        waveforms, each component without its mean.
    pre, post : float
        How much of the waveform is before and after the reference time (s).
    catalog : seis.core.tables.EventTables
        The catalog of the events.
    """

    table: pd.DataFrame
    events: pd.DataFrame
    bases: tuple[np.ndarray, ...]
    waveforms: tuple[np.ndarray, ...]
    pre: float
    post: float
    catalog: EventTables
    #: How often noise gives a statistic, for each detector.
    _laws: tuple[Law, ...] = ()

    def __repr__(self) -> str:
        table = self.table
        stations = len(table[["network", "station"]].drop_duplicates())
        return (
            f"Detectors({len(table)} detectors of {self.events['event_id'].nunique()} "
            f"events at {stations} stations)"
        )


def instrument_names(rows: pd.DataFrame) -> list[str]:
    """The codes of the instruments of these detectors."""
    codes = rows[["network", "station", "location", "instrument"]]
    return [".".join(row) for row in codes.itertuples(index=False)]


def magnitude_variance(detectors: Detectors) -> float:
    """How far the magnitudes of the events are from what their amplitudes say,
    those of the events at one instrument compared with each other: the variance,
    0 if no instrument has two events with magnitudes."""
    events, codes = detectors.events, ["network", "station", "location", "instrument"]
    off = events["magnitude"] - np.log10(events["amplitude"])
    at = detectors.table[codes].loc[events["detector"]]
    groups = off.groupby([at[code].to_numpy() for code in codes])
    free = np.maximum(groups.count() - 1, 0).sum()
    return float(((off - groups.transform("mean")) ** 2).sum() / max(free, 1))


def split(window: float, before: float, rate: float) -> tuple[int, int]:
    """The samples of a window, and those of them before its reference time."""
    return max(round(window * rate), 2), round(before * rate)


def level(windows: np.ndarray) -> np.ndarray:
    """``windows`` with each channel without its mean."""
    return windows - windows.mean(axis=-1, keepdims=True)


def window_energies(data: np.ndarray, size: int) -> np.ndarray:
    """The energies of each channel (a row) of ``data`` in the windows of ``size``
    samples that follow one another up to its end, NaN in one with a gap."""
    count = data.shape[1] // size
    windows = data[:, data.shape[1] - count * size :].reshape(len(data), count, size)
    return (level(windows) ** 2).sum(axis=-1)
