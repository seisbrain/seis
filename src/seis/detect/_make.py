"""Detectors from the events of a catalog (`make_detectors()`)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pandas as pd

from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _checks, _lanes, _warn
from seis.core.select import preferred_magnitudes, used_picks
from seis.core.tables import to_tables
from seis.warnings import MissingWaveformWarning

from ._detectors import WINDOWS_BEFORE, Detectors, level, split, window_energies
from ._records import Records, instruments
from ._threshold import with_thresholds


@cite("harris2006", "chambers2015", "virtanen2020", "rice1945")
def make_detectors(
    catalog,
    waveforms,
    noise,
    *,
    pre: float,
    post: float,
    phase: str = "P",
    max_lag: float = 1.0,
    min_cc: float = 1.0,
    energy: float = 0.9,
    false_alarm_rate: float = 1.0,
) -> Detectors:
    """
    Make detectors of the events of a catalog, one of each event at each station.

    A detector finds what looks like its event, and the noise says from which likeness
    on it detects. With a lower `min_cc` the events that look alike are lined up and
    share a detector, made of the few waveforms that they have in common (a subspace
    detector).

    Parameters
    ----------
    catalog : Catalog or EventTables
        The events with their picks, and with magnitudes if the new events are to
        have some.
    waveforms : obspy.Stream, Patch or Spool
        Records that hold the events, filtered as the records to scan will be:
        anything that `seis.spool()` reads.
    noise : obspy.Stream, Patch, Spool or None
        Records of the same stations, filtered in the same way, that are mostly
        noise. Those to scan do if earthquakes are rare in them; for a swarm take
        some from before it. Up to a day of them is used, without the events that the
        detectors of the same instrument are made of. None for thresholds from theory,
        which are far off where the noise is not like it. A detector needs 17 minutes:
        if only some have them the others get the thresholds of theory, with a warning.
    pre : float
        Start of the window (s before the pick).
    post : float
        End of the window (s after the pick). It should hold the P and the S wave and
        most of the coda.
    phase : str, default "P"
        Which picks to cut around, ``"P"`` or ``"S"``.
    max_lag : float, default 1.0
        For groups: how far a pick may be off (s), the longest delay searched between
        two events. It takes nothing off the windows, which are read with what lies
        beside them.
    min_cc : float, default 1.0
        Lowest correlation with which events share a detector: 1 for a detector of
        each event, 0.5 for groups.
    energy : float, default 0.9
        For groups: share of the energy of its events, on average, that the waveforms
        of a detector must hold. It has as few waveforms as that needs.
    false_alarm_rate : float, default 1.0
        How often noise may give a detection at a station (a day), all of its
        detectors together. At most 1000.

    Returns
    -------
    Detectors
        The detectors, for `scan()`, with a ``table`` of them and their thresholds.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(
        ex.catalog, ex.waveforms, before.waveforms, pre=1.0, post=8.0
    )
    print(detectors.table[["station", "n_events", "threshold"]])
    ```

    More in the [guide](../user-guide/detect.qmd#detectors).
    """
    pre, post = (_checks.not_negative(n, v) for n, v in (("pre", pre), ("post", post)))
    _checks.positive("pre + post", pre + post)
    if phase not in ("P", "S"):
        raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
    if not 0.0 < energy <= 1.0:
        raise ValueError(f"energy: must be above 0 and at most 1, got {energy}")
    if not 0.0 < false_alarm_rate <= 1000.0:
        raise ValueError(
            "false_alarm_rate: must be above 0 and at most 1000, not "
            f"{false_alarm_rate}"
        )
    alike = {"max_lag": max_lag, "min_cc": min_cc}
    _xcorr.check_cluster_params(**alike)
    tables = to_tables(catalog)
    picks = used_picks(tables, (phase,))
    # (in order of time, so that of the catalog does not matter)
    picks = picks.sort_values(["time", "event_id"], kind="stable")
    magnitude = preferred_magnitudes(tables)
    of_station = {key: rows for key, rows in picks.groupby(["network", "station"])}
    used: set[str] = set()
    recorded = {}  # (the picks of the stations with records)
    rows, events, bases, windows = [], [], [], []
    for records in instruments(_lanes.some(waveforms)):
        here = of_station.get(records.site[:2])
        if here is None:
            continue
        recorded[records.site[:2]] = here
        times = here["time"].to_numpy("datetime64[ns]").astype(np.int64)
        found = _groups(records, times, pre, post, alike)
        for components, group, reference, lined, of_noise in found:
            of = here.iloc[group]
            used.update(of["resource_id"])
            basis, amplitudes, energies = _subspace(lined, energy)
            captured = (amplitudes[:, : len(basis)] ** 2).sum(axis=1)
            signal = energies - of_noise
            events.append(
                pd.DataFrame(
                    {
                        "detector": len(rows),
                        "event_id": of["event_id"].to_numpy(),
                        "time": [records.time(i) for i in reference.tolist()],
                        "energy_captured": captured / energies,
                        "amplitude": np.sqrt(np.where(signal > 0.0, signal, np.nan)),
                        "magnitude": magnitude[of["event_id"]].to_numpy(),
                    }
                )
            )
            rows.append(
                (
                    *records.site,
                    components,
                    records.rate,
                    len(group),
                    len(basis),
                    (captured / energies).mean(),
                )
            )
            bases.append(basis)
            windows.append(lined)
    if not rows:
        raise ValueError(
            f"waveforms: hold the window around none of the {len(picks)} {phase} picks "
            "of the catalog"
        )
    lost = pd.concat(recorded.values())
    lost = lost[~lost["resource_id"].isin(used)]
    _warn.warn_events(
        MissingWaveformWarning,
        "without waveforms around them on all components left out, at",
        lost["network"] + "." + lost["station"],
        noun="pick(s)",
        count=len(lost),
    )
    names = ["network", "station", "location", "instrument", "components"]
    names += ["sampling_rate", "n_events", "n_dimensions", "energy_captured"]
    table = pd.DataFrame(rows, columns=names).rename_axis("detector")
    detectors = Detectors(
        table=table,
        events=pd.concat(events, ignore_index=True),
        bases=tuple(bases),
        waveforms=tuple(windows),
        pre=pre,
        post=post,
        catalog=tables,
    )
    return with_thresholds(detectors, noise, false_alarm_rate)


def _groups(
    records: Records, times: np.ndarray, pre: float, post: float, alike: dict
) -> Iterator[tuple]:
    """The components of the detectors; and the events of each group (the places
    of their picks in ``times``, ns), those of their reference times on the grid
    of the records, their windows lined up, and the energy of the noise in each."""
    rate = records.rate
    size, before = split(pre + post, pre, rate)
    lag = math.floor(alike["max_lag"] * rate + 0.5)  # (as the kernel rounds)

    def cut(reference):
        """The windows of the events, and the energies of the channels in those
        before."""
        windows, earlier = [], []
        for i in (np.rint(reference).astype(np.int64) - before).tolist():
            part = records.read(i - WINDOWS_BEFORE * size, (WINDOWS_BEFORE + 1) * size)
            windows.append(level(part[:, -size:]))
            earlier.append(window_energies(part[:, :-size], size))
        return np.array(windows), np.array(earlier)

    at = records.index(times)
    windows, earlier = cut(at)
    windows[np.nansum(windows**2, axis=(1, 2)) == 0.0] = np.nan  # (no signal)
    there = np.isfinite(windows).all(axis=-1)
    if not there.any():
        return
    # The components that most events have (of as many the larger set).
    sets, counts = np.unique(there[there.any(axis=1)], axis=0, return_counts=True)
    most = np.flatnonzero(sets[::-1][counts[::-1].argmax()])
    components = "".join(records.components[c] for c in most)
    events = np.flatnonzero(there[:, most].all(axis=1))
    at, windows, earlier = at[events], windows[events][:, most], earlier[events]
    if alike["min_cc"] == 1.0:  # (each by itself, with nothing to compare)
        cluster, reference, lined = np.arange(len(events)), np.rint(at), windows
    else:
        # The components one after the other, so far apart that none meets another
        # when two events are moved past each other: the correlation of these is
        # that of all components with one lag.
        apart = np.pad(windows, ((0, 0), (0, 0), (0, lag))).reshape(len(events), -1)
        joined = np.pad(apart, ((0, 0), (lag, 0)))
        start = (np.rint(at) - at) / rate
        found = _xcorr.cluster(list(joined), np.full(len(events), rate), start, **alike)
        cluster, reference = found["cluster"], np.rint(at - found["shift"] * rate)
        lined, earlier = cut(reference)
        lined = lined[:, most]
    good = np.isfinite(lined).all(axis=(1, 2))
    noise = pd.DataFrame(earlier[:, most].sum(axis=1)).median(axis=1)
    # (none is known of an event without a whole window before it)
    noise = noise.fillna(0.0).to_numpy()
    at = reference.astype(np.int64)
    for of in np.unique(cluster[good]):
        group = np.flatnonzero((cluster == of) & good)
        yield components, events[group], at[group], lined[group], noise[group]


def _subspace(
    windows: np.ndarray, energy: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The basis of lined-up ``windows``, their amplitudes along it (and along
    what is left out), and their energies."""
    rows = windows.reshape(len(windows), -1)
    left, singular, right = np.linalg.svd(rows, full_matrices=False)
    amplitudes, energies = left * singular, (rows**2).sum(axis=1)
    rank = int((singular > 1e-8 * singular[0]).sum())
    captured = (np.cumsum(amplitudes**2, axis=1) / energies[:, None]).mean(axis=0)
    wanted = int(np.searchsorted(captured, energy - 1e-9)) + 1
    basis = right[: min(wanted, rank)]
    return basis.reshape(-1, *windows.shape[1:]), amplitudes, energies
