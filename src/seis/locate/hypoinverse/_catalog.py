"""
Event collection, weight codes and result rows shared by
`seis.locate.hypoinverse` and the reference wrapper
`seis.test.reference.hypoinverse`, so that both read a catalog and write
their results the same way. Both work on the shared event tables
(`seis.core.tables`), so ObsPy and obsplus pydantic catalogs and
event tables are all accepted.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import pandas as pd
import xarray as xr

import seis.io as sio
from seis._seis import hypoinverse as _hyp
from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._keys import keys
from seis.core._uncertainty import ONE_SIGMA
from seis.core.geo import metres_to_degrees
from seis.core.select import (
    NSLC,
    PHASE_CODES,
    _event_picks,
    offsets,
    reference_origins,
    seed_ids,
)
from seis.core.stations import StationLookup, StationsLike, receiver_elevation
from seis.core.times import epoch_seconds, to_datetime64
from seis.core.velocity import check_layered_model, require_1d
from seis.locate.hypoinverse._warnings import (
    DuplicatePickWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
)

PROGRAM = "hypoinverse"

STATUS = {
    0: "located",
    1: "located, but with fewer weighted readings than min_stations",
    2: "not enough usable readings",
    3: "travel time could not be computed",
    4: "invalid pick or trial",
}
"""Meaning of the ``status`` codes of `seis.locate.hypoinverse.locate_arrays()`."""

REMARKS = {
    " ": "none",
    "#": "convergence problem: iterations went past max_iterations, the last "
    "step was damped (dzmax, dxmax), moved back (rback) or kept below the "
    "model top, or distance and residual weighting were cancelled "
    "(keep_weak_events)",
    "-": "depth fixed or a parameter unresolved: the last iteration resolved "
    "fewer than 4 parameters (the depth held by fix_depth or until the "
    "epicentral step fell below dxfix, or a singular value at or below eigtol, "
    "whose direction may be horizontal)",
    "X": "hypocenter fixed: fix code X (trial_fix 2) with a trial epicenter",
    "O": "origin time fixed: fix code O (trial_fix 3) with a trial time; the "
    "depth fixed too, and the epicenter when the trial gives one",
}
"""
Meaning of Hypoinverse's remark codes (``remark`` of
`seis.locate.hypoinverse.locate_arrays()` and
`seis.locate.hypoinverse.origin_table()`; the program remark of the
summary record, ``hyloc.for``).
"""


#: The most weight thresholds: codes 0-3 (code 4 is unused).
MAX_THRESHOLDS = 4


def check_thresholds(thresholds) -> np.ndarray:
    """The weight thresholds as float64, checked: 1 to `MAX_THRESHOLDS`
    finite, non-negative values in increasing order (``ValueError``)."""
    try:
        limits = np.asarray(thresholds, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"weight_thresholds must be a sequence of numbers, not {thresholds!r}"
        ) from None
    if limits.ndim != 1 or not 1 <= len(limits) <= MAX_THRESHOLDS:
        raise ValueError(
            f"weight_thresholds must be a sequence of 1 to {MAX_THRESHOLDS} "
            f"numbers (codes 0-3), not {thresholds!r}"
        )
    if not (np.isfinite(limits).all() and (limits >= 0).all()):
        raise ValueError(
            f"weight_thresholds must be finite and not negative, not {thresholds!r}"
        )
    if (np.diff(limits) <= 0).any():
        raise ValueError(f"weight_thresholds must increase, not {thresholds!r}")
    return limits


#: The largest station delay (s) in size, the engine's ``MAX_DELAY``.
MAX_DELAY = 3600.0


def check_delays(delays) -> dict[tuple[str, str], float]:
    """
    ``delays``, a sequence of ``(station, phase, delay s)``, as a mapping
    from ``(station, phase)`` to the delay, checked (``ValueError``): a
    station code, phase ``"P"`` or ``"S"``, a finite delay at most
    `MAX_DELAY` in size, and each station and phase once.
    """
    if isinstance(delays, str) or not isinstance(delays, Sequence):
        raise ValueError(
            f"delays must be a sequence of (station, phase, delay s), not {delays!r}"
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
        if not isinstance(station, str) or not station:
            raise ValueError(f"delays: the station must be a code, not {station!r}")
        if not isinstance(phase, str) or phase not in PHASE_CODES:
            raise ValueError(f"delays: the phase must be 'P' or 'S', not {phase!r}")
        if not (np.isfinite(value) and abs(value) <= MAX_DELAY):
            raise ValueError(
                f"delays: the delay of {station} {phase} must be finite and at most "
                f"{MAX_DELAY:g} s in size, not {value!r}"
            )
        if (station, phase) in out:
            raise ValueError(f"delays: {station} {phase} is given twice")
        out[station, phase] = value
    return out


def weight_codes(uncertainty, thresholds: Sequence[float]) -> np.ndarray:
    """
    Hypoinverse weight codes of pick uncertainties.

    Parameters
    ----------
    uncertainty : array_like of float
        Pick uncertainties (s); NaN is missing.
    thresholds : sequence of float
        Uncertainties (s) at or below which codes 0, 1, 2 and 3 are
        assigned: 1 to 4 finite, non-negative values in increasing order.

    Returns
    -------
    numpy.ndarray of int64
        0 at or below the first threshold, 1 at or below the second and so
        on, 4 (unused) above every threshold; a missing uncertainty gets
        full weight (0).

    Raises
    ------
    ValueError
        For invalid thresholds, or a negative or infinite uncertainty.
    """
    limits = check_thresholds(thresholds)
    unc = np.asarray(uncertainty, dtype=np.float64)
    bad = ~np.isnan(unc) & ~(np.isfinite(unc) & (unc >= 0))
    if bad.any():
        raise ValueError(
            "pick uncertainties must be finite and not negative (NaN is "
            f"missing), not {unc[bad].ravel()[0]!r}"
        )
    # The first threshold at or above the uncertainty; above them all, 4.
    first = np.searchsorted(limits, unc, side="left")
    codes = np.where(first == len(limits), 4, first)
    return np.where(np.isnan(unc), 0, codes).astype(np.int64)


def weight_code(uncertainty: float | None, thresholds: Sequence[float]) -> int:
    """
    The weight code of one uncertainty, as `weight_codes()`.

    Parameters
    ----------
    uncertainty : float or None
        Pick uncertainty (s); None or NaN is missing.
    thresholds : sequence of float
        Uncertainties (s) at or below which codes 0, 1, 2 and 3 are
        assigned.

    Returns
    -------
    int
        The weight code.

    Raises
    ------
    ValueError
        As `weight_codes()`.
    """
    value = np.nan if uncertainty is None else uncertainty
    return int(weight_codes(value, thresholds))


#: What to do instead of giving Hypoinverse a 3D velocity model.
THREE_D_ALTERNATIVE = (
    "locate with seis.locate.nonlinloc.locate, which takes a 3D velocity_model"
)


def layered_model(
    velocity_model: xr.Dataset | str | os.PathLike, wave: str = "P"
) -> _hyp.CrustModel:
    """
    The P or S velocities of a layered model as a Hypoinverse CRH model.

    Parameters
    ----------
    velocity_model : xarray.Dataset or path
        A 1D model (`seis.core.velocity.layered_model()`), or a file of
        one (`seis.io.read_velocity_model()`).
    wave : str, default "P"
        ``"P"`` or ``"S"``.

    Returns
    -------
    CrustModel
        The layers, with depths measured from the model top (where the
        stations are).

    Raises
    ------
    ValueError
        For a 3D model: Hypoinverse supports 1D models only.
    """
    velocity_model = sio.as_velocity_model(
        velocity_model, program="Hypoinverse", only_1d=THREE_D_ALTERNATIVE
    )
    require_1d(velocity_model, "Hypoinverse", THREE_D_ALTERNATIVE)
    model = check_layered_model(velocity_model)
    wave = wave.upper()
    if wave not in ("P", "S"):
        raise ValueError(f"wave must be 'P' or 'S', got {wave!r}")
    depth = model["depth"].values
    # the velocities as they are (float64, contiguous); the tops are new
    return _hyp.CrustModel.layered(
        model["vp" if wave == "P" else "vs"].values, depth - depth[0]
    )


class Arrays(TypedDict):
    """The station and pick keywords of ``locate_arrays``."""

    station_latitude: np.ndarray
    station_longitude: np.ndarray
    station_elevation: np.ndarray
    event_offsets: np.ndarray
    pick_station: np.ndarray
    pick_phase: np.ndarray
    pick_time: np.ndarray
    pick_weight_code: np.ndarray


class Trials(TypedDict):
    """The trial keywords of ``locate_arrays``."""

    trial_latitude: np.ndarray
    trial_longitude: np.ndarray
    trial_model_depth: np.ndarray
    trial_origin_time: np.ndarray
    trial_fix: np.ndarray


@dataclass
class Inputs:
    """
    The events of a catalog with the picks and stations a location uses.

    ``events`` has one row per event of ``tables.events``, in its order:
    ``event_id`` and the trial, NaN where not given: ``latitude`` and
    ``longitude`` (degrees), ``depth`` (m below sea level),
    ``origin_time`` (epoch s) and ``model_depth`` (m, see
    `trial_model_depths()`). The ``picks`` of event ``i`` are rows
    ``offsets[i]:offsets[i + 1]``, in the order of a Hypoinverse phase file
    (see `collect()` and `card_starts()`):
    ``event`` (its row of ``events``), ``pick_id``, the channel (`NSLC`),
    ``phase`` (P or S), ``time`` (``datetime64[ns]``), ``seconds`` (epoch
    s), ``onset``, ``polarity``, ``code`` (the weight code), ``listed``
    (the pick's position in the catalog, which orders the arrivals) and
    ``station_row``, a row of ``stations``: the channels of the picks with
    coordinates (`NSLC`, ``latitude``, ``longitude``, ``elevation``
    in m (the receiver's, `seis.core.stations.receiver_elevation()`; a
    channel with receivers in several epochs has a row for each), and
    ``site``, shared by the channels of one network, station and location
    at one position), in order of their first pick.
    """

    tables: T.EventTables
    events: pd.DataFrame
    picks: pd.DataFrame
    offsets: np.ndarray
    stations: pd.DataFrame

    def arrays(self) -> Arrays:
        """Station and pick arrays for ``locate_arrays``."""
        st, pk = self.stations, self.picks
        return {
            "station_latitude": st["latitude"].to_numpy(dtype=np.float64),
            "station_longitude": st["longitude"].to_numpy(dtype=np.float64),
            "station_elevation": st["elevation"].to_numpy(dtype=np.float64),
            "event_offsets": self.offsets,
            "pick_station": pk["station_row"].to_numpy(dtype=np.int64),
            "pick_phase": pk["phase"].map(PHASE_CODES).to_numpy(dtype=np.int64),
            "pick_time": pk["seconds"].to_numpy(dtype=np.float64),
            "pick_weight_code": pk["code"].to_numpy(dtype=np.int64),
        }

    def trials(self) -> Trials:
        """Trial arrays for ``locate_arrays`` (no fix codes)."""
        ev = self.events
        return {
            "trial_latitude": ev["latitude"].to_numpy(dtype=np.float64),
            "trial_longitude": ev["longitude"].to_numpy(dtype=np.float64),
            "trial_model_depth": ev["model_depth"].to_numpy(dtype=np.float64),
            "trial_origin_time": ev["origin_time"].to_numpy(dtype=np.float64),
            "trial_fix": np.zeros(len(ev), dtype=np.int64),
        }

    def card_starts(self) -> np.ndarray:
        """
        Whether each pick starts a phase card, as the engine reads the
        picks (``seis._seis.hypoinverse.locate``): an S directly after
        the P of its channel is on that P's card when its time after the
        P's minute, rounded to the nearest centisecond (half away from
        zero), is within ``CARD_CENTISECONDS``; every other pick starts
        one. The same arithmetic as the engine's (``fits_card``).
        """
        pk = self.picks
        t = pk["seconds"].to_numpy(dtype=np.float64)
        s = (pk["phase"] == "S").to_numpy()
        row = pk["station_row"].to_numpy(dtype=np.int64)
        event = pk["event"].to_numpy(dtype=np.int64)
        after_p = np.zeros(len(pk), dtype=bool)
        after_p[1:] = (
            s[1:] & ~s[:-1] & (row[1:] == row[:-1]) & (event[1:] == event[:-1])
        )
        c = np.full(len(pk), np.nan)
        c[1:] = 100.0 * (t[1:] - 60.0 * np.floor(t[:-1] / 60.0))
        lo, hi = _hyp.CARD_CENTISECONDS
        return ~(after_p & (c > lo - 0.5) & (c < hi + 0.5))

    def delays(self, delays: dict[tuple[str, str], float]) -> dict:
        """
        The station delays of `check_delays()`'s mapping for
        ``locate_arrays``: ``station_p_delay`` and ``station_s_delay`` of
        every station row by its station code (0 where not given); none
        without delays, which leaves Hypoinverse's own S delays.
        ``ValueError`` for a delayed station code that several networks
        use: a delay belongs to one place.
        """
        if not delays:
            return {}
        st = self.stations
        networks = st.groupby("station")["network"].unique()
        for code in sorted({code for code, _ in delays} & set(networks.index)):
            if len(networks[code]) > 1:
                raise ValueError(
                    f"delays: station {code} is in networks "
                    f"{', '.join(sorted(networks[code]))}; a delay names one station"
                )
        codes = st["station"].to_numpy(dtype=object)
        return {
            f"station_{phase.lower()}_delay": np.array(
                [delays.get((code, phase), 0.0) for code in codes], dtype=np.float64
            )
            for phase in PHASE_CODES
        }

    @property
    def station_site(self) -> np.ndarray:
        """The ``site`` of each station row, for ``locate_arrays``."""
        return self.stations["site"].to_numpy(dtype=np.int64)


def _channels(picks: pd.DataFrame, stations: StationsLike):
    """
    The receivers of the picks' channels (`seis.core.stations.StationLookup`,
    at the pick's time): whether each pick has one, its row in the table of
    channels with coordinates (one row per channel and receiver, in order
    of first pick), and that table, whose ``elevation`` is the receiver's
    (`seis.core.stations.receiver_elevation()`).
    """
    lookup = StationLookup(stations)
    receiver = lookup.resolve(picks, picks["time"])
    # a receiver with a NaN latitude has no coordinates
    found = np.append(lookup.channels["latitude"].notna(), False)[receiver]
    channel = pd.factorize(keys(picks, *NSLC)[found])[0]
    rows = pd.factorize(channel * (len(lookup.channels) + 1) + receiver[found])[0]
    first = np.flatnonzero(found)[np.unique(rows, return_index=True)[1]]
    coords = lookup.channels.iloc[receiver[first]]
    table = picks.iloc[first][list(NSLC)].reset_index(drop=True)
    table["latitude"] = coords["latitude"].to_numpy(dtype=np.float64)
    table["longitude"] = coords["longitude"].to_numpy(dtype=np.float64)
    table["elevation"] = receiver_elevation(coords)
    # a site: one network, station and location at one position
    table["site"] = pd.factorize(
        keys(table, "network", "station", "location", *_POSITION),
        use_na_sentinel=False,
    )[0]
    station_row = np.full(len(picks), -1, dtype=np.int64)
    station_row[found] = rows
    return found, station_row, table


_POSITION = ("latitude", "longitude", "elevation")


def _trials(tables: T.EventTables, picks: pd.DataFrame) -> pd.DataFrame:
    """
    The trial of each event from its reference origin (preferred, else
    last): its epicenter (a latitude or longitude of exactly 0 counts as
    not given), depth and time, the time defaulting to the earliest pick.
    """
    ref = reference_origins(tables)

    def column(name) -> np.ndarray:
        return ref[name].to_numpy(dtype=np.float64, copy=True)

    lat = column("latitude")
    lon = column("longitude")
    lat[lat == 0.0] = np.nan
    lon[lon == 0.0] = np.nan
    first = np.full(len(ref), np.nan)
    earliest = picks.groupby("event")["seconds"].min()
    first[earliest.index.to_numpy(dtype=np.int64)] = earliest.to_numpy()
    time = epoch_seconds(ref["time"].to_numpy())
    return pd.DataFrame(
        {
            "latitude": lat,
            "longitude": lon,
            "depth": column("depth"),
            "origin_time": np.where(np.isnan(time), first, time),
        }
    )


def collect(
    catalog,
    stations: StationsLike,
    *,
    weight_thresholds: Sequence[float],
    use_catalog_trial: bool,
) -> Inputs:
    """
    The picks and trials of every event of ``catalog`` (anything
    `seis.core.tables.to_tables()` reads). Its P and S picks
    (`seis.core.select.phase_picks()`) are used, except picks on
    channels without coordinates, picks without a time or with an
    infinite or negative time uncertainty (`seis.core.select.derived_uncertainty()`)
    and second P or S picks of a channel, which are left out with one
    warning each. Each
    event's picks are ordered as the phase cards of a Hypoinverse phase
    file: one card per channel, in the order the channels first appear
    among the event's picks, with its P before its S. With
    ``use_catalog_trial`` the trial is the reference origin's epicenter,
    depth and time (see `_trials()`); otherwise nothing is given and
    Hypoinverse's own rule applies.
    """
    tables = T.to_tables(catalog)
    ev = tables.events
    # Each event's picks in catalog order (table row order); tables may
    # interleave the picks of several events, which does not matter.
    picks = _event_picks(tables)
    found, station_row, channels = _channels(picks, stations)
    timed = picks["time"].notna().to_numpy()
    # The shared rule (seis.core.select.derived_uncertainty): NaN (not
    # given) is full weight; an infinite or negative value is an error of
    # the pick.
    unc = picks["derived_uncertainty"].to_numpy(dtype=np.float64)
    bad = ~np.isnan(unc) & ~(np.isfinite(unc) & (unc >= 0))
    usable = picks.assign(station_row=station_row)[found & timed & ~bad]
    dup = usable.duplicated(["event", *NSLC, "phase"]).to_numpy()
    used = usable[~dup]
    # The phase cards of a Hypoinverse phase file, which the reference
    # minute, the trial station and the datum channel depend on: one per
    # channel, in the order the channels first appear among the event's
    # picks, P before S.
    first = used.groupby(["event", "station_row"])["listed"].transform("min")
    used = used.iloc[
        np.lexsort(
            (
                (used["phase"] == "S").to_numpy(),
                first.to_numpy(),
                used["event"].to_numpy(),
            )
        )
    ]
    aw.warn_events(
        MissingStationWarning,
        "without coordinates, their picks are left out",
        sorted(set(seed_ids(picks[~found]))),
        noun="channel(s)",
    )
    skipped = [f"{r} (no time)" for r in picks.loc[found & ~timed, "resource_id"]]
    skipped += [
        f"{r} (time uncertainty {u})"
        for r, u in zip(
            picks.loc[found & timed & bad, "resource_id"],
            unc[found & timed & bad],
            strict=True,
        )
    ]
    aw.warn_events(
        PickSkippedWarning,
        "without a time or with an infinite or negative time uncertainty left out",
        skipped,
        noun="pick(s)",
        count=len(skipped),
    )
    duplicates = usable[dup]
    aw.warn_events(
        DuplicatePickWarning,
        "left out (the first P or S pick of a channel is used)",
        duplicates["event_id"] + " " + duplicates["phase"] + " " + seed_ids(duplicates),
        noun="duplicate pick(s)",
        count=len(duplicates),
    )
    event = used["event"].to_numpy(dtype=np.int64)
    event_offsets = offsets(event, len(ev))
    out = pd.DataFrame(
        {
            "event": event,
            "pick_id": used["resource_id"].to_numpy(dtype=object),
            **{c: used[c].to_numpy(dtype=object) for c in NSLC},
            "phase": used["phase"].to_numpy(dtype=object),
            "time": used["time"].to_numpy(),
            "seconds": epoch_seconds(used["time"].to_numpy()),
            "onset": used["onset"].to_numpy(dtype=object),
            "polarity": used["polarity"].to_numpy(dtype=object),
            "code": weight_codes(used["derived_uncertainty"], weight_thresholds),
            "station_row": used["station_row"].to_numpy(dtype=np.int64),
            "listed": used["listed"].to_numpy(dtype=np.int64),
        }
    )
    events = pd.DataFrame({"event_id": ev["event_id"].to_numpy(dtype=object)})
    trial = (
        _trials(tables, out)
        if use_catalog_trial
        else pd.DataFrame(
            np.nan,
            index=range(len(ev)),
            columns=["latitude", "longitude", "depth", "origin_time"],
        )
    )
    events = pd.concat([events, trial], axis=1).assign(model_depth=np.nan)
    return Inputs(tables, events, out, event_offsets, channels)


def trial_model_depths(inputs: Inputs, p_model, **settings) -> None:
    """
    Set each event's trial model depth (m) from its catalog depth (m below
    sea level) plus the depth datum (m) the event would have at its trial epicenter
    (``seis._seis.hypoinverse.trial_datums``), so that a depth that came
    from a location converts back to the model depth it was found at. A
    depth at or above the model top counts as not given.
    """
    arrays = inputs.arrays()
    trials = inputs.trials()
    datum = _hyp.trial_datums(
        **arrays,
        p_model=p_model,
        trial_latitude=trials["trial_latitude"],
        trial_longitude=trials["trial_longitude"],
        trial_origin_time=trials["trial_origin_time"],
        station_site=inputs.station_site,
        **settings,
    )
    z = inputs.events["depth"].to_numpy(dtype=np.float64) + datum
    with np.errstate(invalid="ignore"):
        inputs.events["model_depth"] = np.where(z > p_model.min_depth, z, np.nan)


#: Columns of the solutions given to `results()`, one row per located
#: event.
SOLUTION_COLUMNS = (
    "event",  # row of Inputs.events
    "time",  # epoch s (float) or datetime64
    "latitude",
    "longitude",
    "depth",  # m below sea level
    "model_depth",  # m
    "datum",  # m above sea level
    "rms",  # s
    "erh",  # m; NaN when not known
    "erz",  # m; NaN when not known
    "gap",  # degrees
    "min_distance",  # m
    "error_azimuth",  # (n, 3) degrees clockwise from north
    "error_dip",  # (n, 3) degrees down
    "error_length",  # (n, 3) m
    "remark",
    "quality",
)

#: Columns of the readings given to `results()`.
READING_COLUMNS = (
    "event",  # row of Inputs.events (a located one)
    "pick_id",
    "network",
    "station",
    "phase",
    "residual",  # s; NaN when not known
    "weight",
    "distance",  # m
    "azimuth",  # degrees clockwise from north
    "takeoff",  # degrees from the downward vertical
    "delay",  # s, the station delay; the arrival's time_correction where not 0
)


def _comments(s: dict, k: int) -> tuple[str, ...]:
    """
    The comments of solution ``k``: model depth and depth datum (m, to
    the millimetre), principal errors (m), and the remark (with its
    meaning) and quality letter where not blank. `quality_columns()`
    reads them back.
    """
    axes = zip(
        s["error_azimuth"][k], s["error_dip"][k], s["error_length"][k], strict=True
    )
    out = [
        f"Hypoinverse model depth {s['model_depth'][k]:.3f} m, depth datum "
        f"{s['datum'][k]:.3f} m",
        "Hypoinverse principal errors (azimuth, dip, size m): "
        + "; ".join(f"{a:.0f} {d:.0f} {z:.0f}" for a, d, z in axes),
    ]
    remark, quality = str(s["remark"][k]), str(s["quality"][k])
    if remark.strip():
        meaning = REMARKS[remark].split(":")[0]  # "hypocenter fixed", ...
        out.append(f"Hypoinverse remark: {remark} ({meaning})")
    if quality.strip():
        out.append(f"Hypoinverse quality: {quality}")
    return tuple(out)


_NUMBER = r"([-+]?\d+(?:\.\d*)?)"
_DEPTH_COMMENT = re.compile(
    rf"Hypoinverse model depth {_NUMBER} (k?m), depth datum {_NUMBER} m"
)
_REMARK_COMMENT = re.compile(r"Hypoinverse remark: ([#\-XO])(?: \(.*\))?")
_QUALITY_COMMENT = re.compile(r"Hypoinverse quality: ([A-D])")


def quality_columns(
    comments,
) -> dict[str, np.ndarray | pd.api.extensions.ExtensionArray]:
    """
    The Hypoinverse columns of origins from their comments (one tuple of
    texts per origin, as `_comments()` writes them, or in km as earlier
    versions wrote the model depth): ``model_depth`` and
    ``depth_datum`` (m; NaN without the comment), ``remark`` (``" "``
    without one) and ``quality`` (``""`` without one). Other texts,
    malformed ones too, are not read.
    """
    n = len(comments)
    model_depth = np.full(n, np.nan)
    datum = np.full(n, np.nan)
    remark = np.full(n, " ", dtype=object)
    quality = np.full(n, "", dtype=object)
    for i, texts in enumerate(comments):
        for text in texts:
            if m := _DEPTH_COMMENT.fullmatch(text):
                # earlier seis versions wrote the model depth in km
                model_depth[i] = float(m[1]) * (1000.0 if m[2] == "km" else 1.0)
                datum[i] = float(m[3])
            elif m := _REMARK_COMMENT.fullmatch(text):
                remark[i] = m[1]
            elif m := _QUALITY_COMMENT.fullmatch(text):
                quality[i] = m[1]
    return {
        "model_depth": model_depth,
        "depth_datum": datum,
        "remark": pd.array(remark, dtype="str"),
        "quality": pd.array(quality, dtype="str"),
    }


def _per_origin(origin: np.ndarray, n: int, mask=None, *keys) -> np.ndarray:
    """Count of readings (distinct ``keys`` when given) of each origin."""
    if mask is not None:
        origin = origin[mask]
        keys = tuple(k[mask] for k in keys)
    if keys:
        distinct = pd.DataFrame(
            {"o": origin, **{f"k{i}": k for i, k in enumerate(keys)}}
        )
        origin = distinct.drop_duplicates()["o"].to_numpy(dtype=np.int64)
    return np.bincount(origin, minlength=n).astype(np.float64)


#: The error (m) Hypoinverse gives a parameter it did not solve for (a
#: held depth, a fixed hypocentre or origin time): the square root of the
#: placeholder variance of 999 km² (``hysol.for``, `solve.rs`), not an
#: uncertainty. Phase files print it as 31.61 km, hence the tolerance.
UNSOLVED_ERROR = 999.0**0.5 * 1000.0
UNSOLVED_TOLERANCE = 10.0


def solved(error) -> np.ndarray:
    """Whether each ERH or ERZ (m) is an uncertainty: finite and not
    `UNSOLVED_ERROR`."""
    e = np.asarray(error, dtype=np.float64)
    return np.isfinite(e) & ~(np.abs(e - UNSOLVED_ERROR) <= UNSOLVED_TOLERANCE)


def results(
    inputs: Inputs,
    solutions: dict,
    readings: dict,
    *,
    held_depth=None,
    pick_rows=None,
) -> dict[str, pd.DataFrame]:
    """
    New ``origins`` and ``arrivals`` rows (`seis.core.tables.new_rows()`)
    of the ``solutions`` (`SOLUTION_COLUMNS`) and their
    ``readings`` (`READING_COLUMNS`): each origin (depth in m below
    sea level, depth and horizontal uncertainties in m; depth type
    ``"operator assigned"`` where ``held_depth`` (one bool per solution),
    else ``"from location"``; no uncertainty for a parameter Hypoinverse
    did not solve for, `UNSOLVED_ERROR`)
    becomes its event's preferred origin, with arrivals linked to the
    picks (residual, weight, distance in degrees, azimuth, takeoff angle
    and the station delay as ``time_correction``, none where 0), quality
    (phase and station counts of the arrivals, those with a weight above 0
    as used; RMS, gap and closest distance in degrees)
    and comments with the model depth, depth datum, principal errors,
    remark and quality letter (`quality_columns()` reads them back).
    ``pick_rows``, where known, are the rows of ``inputs.picks`` of the
    readings; otherwise they are found by event and pick id.
    """
    s = solutions
    # Arrivals by event, in the order the catalog lists the picks (the
    # reference wrapper's readings come in hyp2000's output order).
    picks = inputs.picks
    if pick_rows is None:
        rows = pd.MultiIndex.from_arrays([picks["event"], picks["pick_id"]])
        pos = rows.get_indexer(
            pd.MultiIndex.from_arrays([readings["event"], readings["pick_id"]])
        )
        assert (pos >= 0).all(), "readings of unknown picks"
    else:
        pos = np.asarray(pick_rows, dtype=np.int64)
    listed = picks["listed"].to_numpy(dtype=np.int64)[pos]
    order = np.lexsort((listed, np.asarray(readings["event"], dtype=np.int64)))
    r = {k: np.asarray(v)[order] for k, v in readings.items()}
    event = np.asarray(s["event"], dtype=np.int64)
    n = len(event)
    origin_ids = np.asarray(T.new_ids(PROGRAM, "origin", n), dtype=object)
    row_of = np.full(len(inputs.events), -1, dtype=np.int64)
    row_of[event] = np.arange(n)
    origin = row_of[np.asarray(r["event"], dtype=np.int64)]
    assert (origin >= 0).all(), "readings of events without a solution"
    weight = np.asarray(r["weight"], dtype=np.float64)
    delay = np.asarray(r["delay"], dtype=np.float64)
    used = ~(weight <= 0.0)  # an unknown weight counts as used
    net = np.asarray(r["network"], dtype=object)
    sta = np.asarray(r["station"], dtype=object)
    erh = np.asarray(s["erh"], dtype=np.float64)
    erz = np.asarray(s["erz"], dtype=np.float64)
    ids = inputs.events["event_id"].to_numpy(dtype=object)
    time = s["time"]
    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=ids[event],
        resource_id=origin_ids,
        time=to_datetime64(np.asarray(time))
        if np.asarray(time).dtype.kind != "M"
        else np.asarray(time),
        latitude=np.asarray(s["latitude"], dtype=np.float64),
        longitude=np.asarray(s["longitude"], dtype=np.float64),
        depth=np.asarray(s["depth"], dtype=np.float64),
        depth_type=np.where(
            np.zeros(n, dtype=bool) if held_depth is None else held_depth,
            "operator assigned",
            "from location",
        ).astype(object),
        # (ERH and ERZ: the largest projections of the principal standard
        # errors, one sigma; not where a parameter was not solved for)
        depth_uncertainty=np.where(solved(erz), erz, np.nan),
        depth_confidence_level=np.where(solved(erz), ONE_SIGMA, np.nan),
        horizontal_uncertainty=np.where(solved(erh), erh, np.nan),
        preferred_description=np.where(
            solved(erh), "horizontal uncertainty", ""
        ).astype(object),
        confidence_level=np.where(solved(erh), ONE_SIGMA, np.nan),
        associated_phase_count=_per_origin(origin, n),
        used_phase_count=_per_origin(origin, n, used),
        associated_station_count=_per_origin(origin, n, None, net, sta),
        used_station_count=_per_origin(origin, n, used, net, sta),
        standard_error=np.asarray(s["rms"], dtype=np.float64),
        azimuthal_gap=np.asarray(s["gap"], dtype=np.float64),
        minimum_distance=metres_to_degrees(s["min_distance"]),
        comments=[_comments(s, k) for k in range(n)],
    )
    arrivals = T.new_rows(
        "arrivals",
        PROGRAM,
        event_id=ids[np.asarray(r["event"], dtype=np.int64)],
        origin_id=origin_ids[origin],
        pick_id=np.asarray(r["pick_id"], dtype=object),
        phase=np.asarray(r["phase"], dtype=object),
        time_residual=np.asarray(r["residual"], dtype=np.float64),
        time_weight=weight,
        distance=metres_to_degrees(r["distance"]),
        azimuth=np.asarray(r["azimuth"], dtype=np.float64),
        takeoff_angle=np.asarray(r["takeoff"], dtype=np.float64),
        time_correction=np.where(delay != 0.0, delay, np.nan),
    )
    return {"origins": origins, "arrivals": arrivals}


def warn_failed(inputs: Inputs, failed: dict[int, str]) -> None:
    """One warning about the ``failed`` events (row: reason), left unchanged."""
    ids = inputs.events["event_id"].to_numpy(dtype=object)
    aw.warn_events(
        LocationFailedWarning,
        "not located, left unchanged",
        [f"{ids[e]} ({reason})" for e, reason in sorted(failed.items())],
    )


__all__ = [
    "NSLC",
    "READING_COLUMNS",
    "REMARKS",
    "SOLUTION_COLUMNS",
    "STATUS",
    "Inputs",
    "check_delays",
    "check_thresholds",
    "collect",
    "layered_model",
    "quality_columns",
    "results",
    "trial_model_depths",
    "warn_failed",
    "weight_code",
    "weight_codes",
]
