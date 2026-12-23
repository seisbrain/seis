"""
Event collection, weight codes and result rows shared by
`seis.locate.hypoinverse` and the reference wrapper
`seis.test.reference.hypoinverse`, so that both read a catalog and write
their results the same way. Both work on the shared event tables
(`seis.core.tables`), so ObsPy and pydantic catalogs and
event tables are all accepted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import pandas as pd

from seis._seis import hypoinverse as _hyp
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import floats
from seis.core._keys import keys
from seis.core._uncertainty import ONE_SIGMA
from seis.core.geo import metres_to_degrees
from seis.core.select import (
    NSLC,
    PHASE_CODES,
    first_picks,
    located_picks,
    offsets,
    reference_origins,
)
from seis.core.stations import StationsLike, at_sea_level, receiver_elevation
from seis.core.times import epoch_seconds, to_datetime64
from seis.core.velocity import check_layered_model
from seis.locate import _delays
from seis.warnings import (
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
)

PROGRAM = "hypoinverse"

#: Meaning of Hypoinverse's remark codes (the program remark of its summary
#: record, ``hyloc.for``), for the comments. (Its "X" and "O" need a fix code of
#: the event, which seis does not give.)
REMARKS = {
    "#": "convergence problem",
    "-": "depth fixed or a parameter unresolved",
}


#: The most weight thresholds: codes 0-3 (code 4 is unused).
MAX_THRESHOLDS = 4


def check_thresholds(thresholds) -> np.ndarray:
    """The weight thresholds as float64, checked: 1 to `MAX_THRESHOLDS`
    finite, non-negative values in increasing order (``ValueError``)."""
    try:
        limits = np.asarray(thresholds, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"weight_thresholds: must be a sequence of numbers, got {thresholds!r}"
        ) from None
    if limits.ndim != 1 or not 1 <= len(limits) <= MAX_THRESHOLDS:
        raise ValueError(
            f"weight_thresholds: must be a sequence of 1 to {MAX_THRESHOLDS} "
            f"numbers (codes 0-3), got {thresholds!r}"
        )
    if not (np.isfinite(limits).all() and (limits >= 0).all()):
        raise ValueError(
            f"weight_thresholds: must be finite and not negative, got {thresholds!r}"
        )
    if (np.diff(limits) <= 0).any():
        raise ValueError(f"weight_thresholds: must increase, got {thresholds!r}")
    return limits


#: The largest station delay (s) in size, the engine's ``MAX_DELAY``.
MAX_DELAY = 3600.0


def check_delays(delays, vp_vs_ratio=None) -> dict[tuple[str, str], float]:
    """
    ``delays``, a sequence of ``(station, phase, delay s)``, checked as
    `seis.locate._delays.check_delays()` does, with phase ``"P"`` or
    ``"S"`` and delays at most `MAX_DELAY` in size. A table with a column
    ``delay``, as a delay file has it, holds that of P and, times
    ``vp_vs_ratio`` where there is one, that of S (``hyloc.for``).
    """
    if isinstance(delays, pd.DataFrame) and "delay" in delays:
        p = floats(delays["delay"], "delays.delay")
        s = p if vp_vs_ratio is None else vp_vs_ratio * p
        delays = delays.rename(columns={"delay": "p_delay"}).assign(s_delay=s)
    return _delays.check_delays(delays, phases=tuple(PHASE_CODES), max_delay=MAX_DELAY)


def weight_codes(uncertainty, limits: np.ndarray) -> np.ndarray:
    """
    Hypoinverse weight codes of pick uncertainties (s, finite and not
    negative, NaN for none): 0 at or below the first of the ``limits``
    (`check_thresholds()`), 1 at or below the second and so on, 4 (not used)
    above them all, and 0 without an uncertainty.
    """
    unc = np.asarray(uncertainty, dtype=np.float64)
    first = np.searchsorted(limits, unc, side="left")
    codes = np.where(first == len(limits), 4, first)
    return np.where(np.isnan(unc), 0, codes).astype(np.int64)


#: What to do instead of giving Hypoinverse a 3D velocity model.
THREE_D_ALTERNATIVE = (
    "locate with seis.locate.nonlinloc.locate, which takes a 3D velocity_model"
)


def crust_model(velocity_model: pd.DataFrame, wave: str) -> _hyp.CrustModel:
    """
    The P or S velocities (``wave``) of a layered model as a Hypoinverse CRH
    model, its depths from the model top, where the stations are.
    """
    model = check_layered_model(velocity_model)
    depth = model["depth"].to_numpy()
    # the velocities as they are (float64, contiguous); the tops are new
    return _hyp.CrustModel.layered(
        model["vp" if wave == "P" else "vs"].values, depth - depth[0]
    )


class Arrays(TypedDict):
    """The station and pick keywords of the binding's ``locate``."""

    station_latitude: np.ndarray
    station_longitude: np.ndarray
    station_elevation: np.ndarray
    event_offsets: np.ndarray
    pick_station: np.ndarray
    pick_phase: np.ndarray
    pick_time: np.ndarray
    pick_weight_code: np.ndarray


class Trials(TypedDict):
    """The trial keywords of the binding's ``locate``."""

    trial_latitude: np.ndarray
    trial_longitude: np.ndarray
    trial_model_depth: np.ndarray
    trial_origin_time: np.ndarray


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
    at one position), in order of their first pick. ``known`` has the
    ``network`` and ``station`` of every channel of the call's stations,
    picked or not.
    """

    tables: T.EventTables
    events: pd.DataFrame
    picks: pd.DataFrame
    offsets: np.ndarray
    stations: pd.DataFrame
    known: pd.DataFrame

    def arrays(self) -> Arrays:
        """Station and pick arrays for the binding's ``locate``."""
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
        """Trial arrays for the binding's ``locate``."""
        ev = self.events
        return {
            "trial_latitude": ev["latitude"].to_numpy(dtype=np.float64),
            "trial_longitude": ev["longitude"].to_numpy(dtype=np.float64),
            "trial_model_depth": ev["model_depth"].to_numpy(dtype=np.float64),
            "trial_origin_time": ev["origin_time"].to_numpy(dtype=np.float64),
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
        the binding's ``locate``: ``station_p_delay`` and ``station_s_delay`` of
        every station row, by its network and station
        (`seis.locate._delays.station_delays()`, which checks the keys
        against every station of the call), 0 where not given; none
        without delays, which leaves Hypoinverse's own S delays.
        """
        if not delays:
            return {}
        known = self.known
        by_station = _delays.station_delays(delays, known["network"], known["station"])
        st = self.stations
        pairs = list(zip(st["network"], st["station"], strict=True))
        return {
            f"station_{phase.lower()}_delay": np.array(
                [by_station.get((net, sta, phase), 0.0) for net, sta in pairs],
                dtype=np.float64,
            )
            for phase in PHASE_CODES
        }

    @property
    def station_site(self) -> np.ndarray:
        """The ``site`` of each station row, for the binding's ``locate``."""
        return self.stations["site"].to_numpy(dtype=np.int64)


def _channels(
    picks: pd.DataFrame, channels: pd.DataFrame
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    The receivers of the channels of ``picks`` (their ``receiver``, a row of
    ``channels``): each pick's row in the table of these channels (one row
    per channel and receiver, in order of first pick), and that table, whose
    ``elevation`` is the receiver's
    (`seis.core.stations.receiver_elevation()`).
    """
    receiver = picks["receiver"].to_numpy(dtype=np.int64)
    channel = pd.factorize(keys(picks, *NSLC))[0]
    rows = pd.factorize(channel * (len(channels) + 1) + receiver)[0]
    first = np.unique(rows, return_index=True)[1]
    coords = at_sea_level(channels.iloc[receiver[first]])
    table = picks.iloc[first][list(NSLC)].reset_index(drop=True)
    table["latitude"] = coords["latitude"].to_numpy(dtype=np.float64)
    table["longitude"] = coords["longitude"].to_numpy(dtype=np.float64)
    table["elevation"] = receiver_elevation(coords)
    # a site: one network, station and location at one position
    table["site"] = pd.factorize(
        keys(table, "network", "station", "location", *_POSITION),
        use_na_sentinel=False,
    )[0]
    return rows.astype(np.int64), table


_POSITION = ("latitude", "longitude", "elevation")


def _trials(tables: T.EventTables, picks: pd.DataFrame) -> pd.DataFrame:
    """
    The trial of each event from its reference origin (preferred, else
    last): its epicenter, depth and time, the time defaulting to the earliest
    pick.
    """
    ref = reference_origins(tables)

    def column(name) -> np.ndarray:
        return ref[name].to_numpy(dtype=np.float64)

    first = np.full(len(ref), np.nan)
    earliest = picks.groupby("event")["seconds"].min()
    first[earliest.index.to_numpy(dtype=np.int64)] = earliest.to_numpy()
    time = epoch_seconds(ref["time"].to_numpy())
    return pd.DataFrame(
        {
            "latitude": column("latitude"),
            "longitude": column("longitude"),
            "depth": column("depth"),
            "origin_time": np.where(np.isnan(time), first, time),
        }
    )


def check_start(start_from: str) -> None:
    """``ValueError`` unless ``start_from`` is one of the two."""
    if start_from not in ("catalog", "station"):
        raise ValueError(
            f"start_from: must be 'catalog' or 'station', got {start_from!r}"
        )


def collect(
    catalog,
    stations: StationsLike,
    *,
    weight_thresholds: np.ndarray,
    start_from: str,
) -> Inputs:
    """
    The picks and trials of every event of ``catalog`` (anything
    `seis.core.tables.to_tables()` reads). Of its P and S picks
    (`seis.core.select.located_picks()`) with a time, on channels with
    coordinates and without an infinite or negative time uncertainty, the
    first of each event, station and phase is used
    (`seis.core.select.first_picks()`); warnings name the others. Its weight
    code is that of its uncertainty as one standard deviation. Each event's
    picks are ordered as the phase cards of a
    Hypoinverse phase file: one card per channel, in the order the channels
    first appear among the event's picks, with its P before its S. With
    ``start_from="catalog"`` the trial is the reference origin's epicenter,
    depth and time (see `_trials()`); otherwise nothing is given and
    Hypoinverse's own rule applies.
    """
    tables = T.to_tables(catalog)
    ev = tables.events
    # Each event's picks in catalog order (table row order); tables may
    # interleave the picks of several events, which does not matter.
    located = located_picks(tables, stations)
    located.warn(PickSkippedWarning, MissingStationWarning)
    used = located.picks.assign(sigma=located.sigma, receiver=located.receiver)
    used = first_picks(used[located.usable])
    station_row, channels = _channels(used, located.channels)
    used = used.assign(station_row=station_row)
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
    code = weight_codes(used["sigma"], weight_thresholds)
    unused = used["resource_id"][code == 4]
    _warn.warn_events(
        PickSkippedWarning,
        "not used, as their uncertainty is over the last of weight_thresholds "
        f"({weight_thresholds[-1]:g} s)",
        unused,
        noun="pick(s)",
        count=len(unused),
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
            "code": code,
            "station_row": used["station_row"].to_numpy(dtype=np.int64),
            "listed": used["listed"].to_numpy(dtype=np.int64),
        }
    )
    events = pd.DataFrame({"event_id": ev["event_id"].to_numpy(dtype=object)})
    trial = (
        _trials(tables, out)
        if start_from == "catalog"
        else pd.DataFrame(
            np.nan,
            index=range(len(ev)),
            columns=["latitude", "longitude", "depth", "origin_time"],
        )
    )
    events = pd.concat([events, trial], axis=1).assign(model_depth=np.nan)
    known = located.channels[["network", "station"]]
    return Inputs(tables, events, out, event_offsets, channels, known)


def trial_datums(inputs: Inputs, p_model, **settings) -> np.ndarray:
    """The depth datum (m above sea level) of each event at its trial epicentre
    (``seis._seis.hypoinverse.trial_datums``), NaN without one or without
    picks."""
    trials = inputs.trials()
    return _hyp.trial_datums(
        **inputs.arrays(),
        p_model=p_model,
        trial_latitude=trials["trial_latitude"],
        trial_longitude=trials["trial_longitude"],
        trial_origin_time=trials["trial_origin_time"],
        station_site=inputs.station_site,
        **settings,
    )


def trial_model_depths(inputs: Inputs, p_model, *, fix_depth=None, **settings) -> None:
    """
    Set each event's trial model depth (m) from its catalog depth (m below
    sea level) plus the depth datum (m) the event would have at its trial epicenter
    (`trial_datums()`), so that a depth that came
    from a location converts back to the model depth it was found at. A
    depth at or above the model top counts as not given, and with ``fix_depth``
    is the top.
    """
    datum = trial_datums(inputs, p_model, **settings)
    z = inputs.events["depth"].to_numpy(dtype=np.float64) + datum
    top = p_model.min_depth
    above = top if fix_depth else np.nan
    with np.errstate(invalid="ignore"):
        inputs.events["model_depth"] = np.where(z <= top, above, z)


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
        out.append(f"Hypoinverse remark: {remark} ({REMARKS[remark]})")
    if quality.strip():
        out.append(f"Hypoinverse quality: {quality}")
    return tuple(out)


_NUMBER = r"([-+]?\d+(?:\.\d*)?)"
_DEPTH_COMMENT = re.compile(
    rf"Hypoinverse model depth {_NUMBER} m, depth datum {_NUMBER} m"
)
_REMARK_COMMENT = re.compile(r"Hypoinverse remark: ([#\-])(?: \(.*\))?")
_QUALITY_COMMENT = re.compile(r"Hypoinverse quality: ([A-D])")


def quality_columns(
    comments,
) -> dict[str, np.ndarray | pd.api.extensions.ExtensionArray]:
    """
    The Hypoinverse columns of origins from their comments (one tuple of
    texts per origin, as `_comments()` writes them): ``model_depth`` and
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
                model_depth[i], datum[i] = float(m[1]), float(m[2])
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
    of the ``solutions`` (a column for each value of an event) and their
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
        # errors, one sigma; not where a parameter was not solved for. ERH has
        # no level: that of a horizontal uncertainty is a coverage in two
        # dimensions, and without one it is read as one standard deviation)
        depth_uncertainty=np.where(solved(erz), erz, np.nan),
        depth_confidence_level=np.where(solved(erz), ONE_SIGMA, np.nan),
        horizontal_uncertainty=np.where(solved(erh), erh, np.nan),
        preferred_description=np.where(
            solved(erh), "horizontal uncertainty", ""
        ).astype(object),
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


def not_located(inputs: Inputs, failed: dict[int, str]) -> pd.DataFrame:
    """The ``events`` rows with a comment that says why each of the ``failed``
    (row: reason) was not located, with one warning."""
    ids = inputs.events["event_id"].to_numpy(dtype=object)
    rows, reasons = sorted(failed), [failed[e] for e in sorted(failed)]
    _warn.warn_events(
        LocationFailedWarning,
        "not located (the events' comments say why)",
        [f"{ids[e]} ({reason})" for e, reason in zip(rows, reasons, strict=True)],
    )
    return T.new_rows(
        "events",
        PROGRAM,
        event_id=ids[rows],
        comments=[(f"Hypoinverse: not located ({reason})",) for reason in reasons],
    )


__all__ = [
    "NSLC",
    "READING_COLUMNS",
    "REMARKS",
    "Inputs",
    "check_delays",
    "check_start",
    "check_thresholds",
    "collect",
    "crust_model",
    "not_located",
    "quality_columns",
    "results",
    "trial_datums",
    "trial_model_depths",
    "weight_codes",
]
