"""The velocity model of `seis.locate.invert_velocity_model()`."""

from __future__ import annotations

import os
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._seis import velocity as _velocity
from seis.citations import cite
from seis.core import _warn, select
from seis.core import tables as T
from seis.core._checks import one_or_each, velocity_uncertainty
from seis.core._keys import isin, keys
from seis.core._params import check_given
from seis.core.geo import azimuthal_gaps, gps2dist_azimuth, metres_to_degrees
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    first_channels,
    receiver_elevation,
)
from seis.core.times import from_seconds, seconds_since
from seis.core.velocity import _checked_1d

PROGRAM = "velocity-model"


class VelocityInversion(NamedTuple):
    """What `invert_velocity_model()` finds."""

    #: The layers with the new velocities.
    model: pd.DataFrame
    #: A row for each station: its delays.
    delays: pd.DataFrame
    #: The catalog, of the kind given, with the new hypocentres.
    located: Any
    #: A row for each pick used: its residual.
    fit: pd.DataFrame


@cite("kissling1994", "crosson1976", "pavlis1980", "tarantola1982")
def invert_velocity_model(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike,
    *,
    vp_uncertainty=None,
    vs_uncertainty=None,
    top_uncertainty=0.0,
    delay_uncertainty: float = 0.3,
    low_velocity_layers: bool = False,
    n_trials: int = 20,
    seed: int = 0,
) -> VelocityInversion:
    """
    The layered velocity model that explains the arrival times of a catalog.

    Finds the P and S velocities of the layers, a delay for each station and
    phase, and the hypocentres together, as the "minimum 1D model" of a
    network. The layers keep their depths. The answer is the model that best
    fits both the arrival times and the start model, as far as the
    uncertainties of each ask.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Events with P and S picks, and origins to start from. Use well recorded
        events: ten or more picks each, with stations on all sides and one of
        them near. Events with fewer than 5 usable picks are left out.
    stations : path, Inventory or pandas.DataFrame
        The stations with their coordinates.
    velocity_model : pandas.DataFrame or path
        The layers to start from (`seis.core.velocity.layered_model()`). The
        first one reaches up to the highest station.
    vp_uncertainty, vs_uncertainty : float or array_like, optional
        How wrong the velocities of the start model may be: one standard
        deviation in m/s, for all layers or one for each. 0 holds a layer
        fixed. The default is a tenth of the velocity.
    top_uncertainty : float or array_like, default 0.0
        How wrong the tops of the layers may be: one standard deviation in m,
        for all layers or one for each. 0 holds a top; the first is always held.
        With it the uncertainties of the velocities hold what wrong tops do to
        them, found from ``n_trials`` more start models whose velocities and tops
        are drawn at random. The velocities themselves stay the same.
    delay_uncertainty : float, default 0.3
        How large the station delays may be (s, one standard deviation). 0
        gives a model without delays.
    low_velocity_layers : bool, default False
        Whether a layer may be slower than the one above it. No first arrival
        turns in such a layer, so that its velocity trades off with others.
    n_trials : int, default 20
        How many more start models to try. They shift the velocities of yours
        together, slower and faster, and every second one also has a slower top
        and a faster bottom. With very few, such as 2, a better model can be
        missed although the spread is small.
    seed : int, default 0
        The seed of the start models drawn with ``top_uncertainty``.

    Returns
    -------
    model : pandas.DataFrame
        The layers of ``velocity_model`` with the new ``vp`` and ``vs`` (m/s),
        ready for every program that takes a velocity model, and more columns
        for each of the two (here of ``vp``): ``vp_uncertainty``, one standard
        deviation; ``vp_spread``, the root mean square distance from ``vp`` at
        which the search ended from all start models, those that fit worse
        counting less, or with ``top_uncertainty`` from those drawn (both m/s;
        NaN if ``n_trials`` is 0);
        ``vp_resolution``, the part of the start model's variance that the picks
        remove (0: none, near 1: almost all); and ``start_vp`` and
        ``start_vp_uncertainty`` (m/s), those of the start model, as used. The
        columns mean the same as those of `seis.surface.invert_dispersion()`.
        The attrs are ``p_time_uncertainty`` and ``s_time_uncertainty``, the
        uncertainty (s) of arrival times beyond the picks' own (NaN without picks
        of the phase), and whether the search ``converged``.
    delays : pandas.DataFrame
        A row per station: ``network``, ``station``, ``p_delay``,
        ``p_delay_uncertainty``, ``s_delay`` and ``s_delay_uncertainty`` (s),
        NaN without picks of the phase. The delays of P average 0. The table is
        the ``delays=`` of `seis.locate.hypoinverse.locate()` and
        `seis.locate.nonlinloc.locate()`.
    located : same type as ``catalog``
        The catalog with the new hypocentres as preferred origins, with their
        uncertainties and arrivals. Events left out keep theirs.
    fit : pandas.DataFrame
        A row per pick used: ``event_id``, ``pick_id``, ``network``,
        ``station``, ``phase``, epicentral ``distance`` (m), ``travel_time``,
        the ``predicted`` one with the delay, ``residual`` (observed minus
        predicted) and the ``uncertainty`` that the pick was given (all s).

    Raises
    ------
    ValueError
        If no event can be used, a value is not valid, or a layer of the start
        model is slower than the one above without ``low_velocity_layers``.

    Warns
    -----
    EventSkippedWarning
        If events are left out: without an origin, or with too few picks.
    PoorFitWarning
        If the search stopped before its best model, or, without a
        ``top_uncertainty``, if other start models ended further from the
        result than its uncertainty. Believe it also where the resolution is near
        1, which knows only the one model that was found.

    Notes
    -----
    The uncertainty of an arrival time is that of the pick and, on top, one for
    P and one for S that make the residuals as large as expected: what the
    layers and delays cannot explain counts as an error of the times. A pick
    more than 3 times its uncertainty from its prediction gets a third of its
    residual instead, so that a few wrong picks do little harm: ``residual``
    shows them, while the absolute value of its ratio to ``uncertainty`` stays near 3.

    The uncertainties of the results take the doubt about the start model as
    true. They leave out that the crust is not layered: with thousands of picks
    they are too small, by a few times. Compare the models of two halves of the
    events for that. What wrong tops do is in those of the velocities, with
    ``top_uncertainty``, but not in those of delays and hypocentres: in a made-up
    case a top 1 km too deep put the events 0.85 km too deep, with uncertainties
    of 0.18 km.

    Examples
    --------
    ```python
    import seis.locate.nonlinloc as nll
    from seis import examples, locate

    ex = examples.load()
    found = locate.invert_velocity_model(
        ex.catalog, ex.inventory, ex.model, vp_uncertainty=300.0
    )
    again = nll.locate(ex.catalog, ex.inventory, found.model, delays=found.delays)
    ```
    """
    options = {
        "delay_uncertainty": delay_uncertainty,
        "low_velocity_layers": low_velocity_layers,
        "n_trials": n_trials,
        "seed": seed,
    }
    check_given(options | {"top_uncertainty": top_uncertainty})
    _velocity.check_params(**options)
    layers = _layers(velocity_model, vp_uncertainty, vs_uncertainty)
    top_error = one_or_each("top_uncertainty", top_uncertainty, len(layers), "layers")
    moved_tops = top_error[1:].any()
    if moved_tops and n_trials == 0:
        raise ValueError("top_uncertainty: needs n_trials of 1 or more, got 0")
    tables = T.to_tables(catalog)
    picks, places, events = _collect(tables, stations)

    def columns(frame, *names):
        return {n: frame[n].to_numpy(dtype=np.float64) for n in names}

    out = _velocity.invert(
        columns(layers, *_LAYERS) | {"top_uncertainty": top_error},
        columns(places, "latitude", "longitude")
        | {"elevation": receiver_elevation(places)},
        columns(events, "latitude", "longitude", "depth")
        | {"offsets": np.append(events["first"], len(picks)).astype(np.int64)},
        columns(picks, "time", "uncertainty")
        | {n: picks[n].to_numpy(dtype=np.int64) for n in ("station", "phase")},
        **options,
    )
    start = {f"start_{n}": layers[n] for n in _LAYERS[1:]}
    of = ("", "_uncertainty", "_spread", "_resolution")
    model = layers.assign(**{n: out[n] for o in of for n in (f"vp{o}", f"vs{o}")})
    model = model.assign(**start)
    # (of a phase without picks nothing is known)
    known = np.isin([0, 1], picks["phase"])
    p, s = np.where(known, out["extra_uncertainty"], np.nan).tolist()
    model.attrs |= dict(
        p_time_uncertainty=p, s_time_uncertainty=s, converged=out["converged"]
    )
    if moved_tops:
        for v in ("vp", "vs"):
            doubt = np.hypot(model[f"{v}_uncertainty"], model[f"{v}_spread"])
            model[f"{v}_uncertainty"] = doubt
    _judge(model)
    of = [f"{n}{o}" for n in ("p_delay", "s_delay") for o in ("", "_uncertainty")]
    delays = places[["network", "station"]].assign(**{n: out[n] for n in of})
    results, fit = _results(picks, places, events, out)
    located = T.output_results(catalog, tables, results)
    return VelocityInversion(model, delays, located, fit)


_LAYERS = ("depth", "vp", "vs", "vp_uncertainty", "vs_uncertainty")


def _layers(velocity_model, vp_uncertainty, vs_uncertainty) -> pd.DataFrame:
    """The start model with the uncertainty of each layer."""
    of = "seis.locate.invert_velocity_model"
    layers = _checked_1d(velocity_model, of, "give a layered model")
    for v, given in (("vp", vp_uncertainty), ("vs", vs_uncertainty)):
        name = f"{v}_uncertainty"
        doubt = 0.1 * layers[v] if given is None else given
        layers[name] = velocity_uncertainty(name, doubt, len(layers))
    return layers


def _collect(tables: T.EventTables, stations: StationsLike):
    """
    The picks to use, their stations and their events, in the order of their
    codes and ids, so that the order of the catalog changes nothing. ``station``
    and ``event`` of a pick are rows of the other two, and ``first`` of an event
    is the row of its first pick; ``listed`` is its place in the catalog.
    """
    known = keys(tables.picks, "network", "station")
    places = first_channels(channel_table(stations), known)
    located = select.located_picks(tables, places)
    located.warn(sw.PickSkippedWarning, sw.MissingStationWarning)
    picks = located.picks.assign(uncertainty=np.nan_to_num(located.sigma))
    picks = select.first_picks(picks[located.usable])
    origins, usable, _ = select.usable_origins(tables)
    counts = np.bincount(picks["event"].to_numpy(np.int64), minlength=len(origins))
    enough = counts >= _velocity.MIN_PICKS
    ids = origins["event_id"]
    _warn.skip_events("without a time, latitude, longitude and depth", ids[~usable])
    few = f"with fewer than {_velocity.MIN_PICKS} usable P and S picks"
    _warn.skip_events(few, ids[usable & ~enough])
    picks = picks[(usable & enough)[picks["event"]]]
    if picks.empty:
        raise ValueError("catalog: no event has an origin and enough picks")
    picks = picks.sort_values(["event_id", "network", "station", "phase"])
    used = isin(keys(places, "network", "station"), keys(picks, "network", "station"))
    places = at_sea_level(places[used])
    places = places.sort_values(["network", "station"], ignore_index=True)
    first = np.flatnonzero(np.diff(picks["event"], prepend=-1))
    listed = picks["event"].to_numpy()[first]
    events = origins.iloc[listed].assign(first=first, listed=listed)
    codes = pd.Index(keys(places, "network", "station"))
    event = np.repeat(np.arange(len(first)), np.diff(np.append(first, len(picks))))
    picks = picks.assign(
        code=picks["station"],
        station=codes.get_indexer(keys(picks, "network", "station")),
        phase=select.phase_codes(picks["phase"]),
        time=seconds_since(picks["time"], events["time"].to_numpy()[event]),
        event=event,
    )
    return picks, places, events.reset_index(drop=True)


def _judge(model: pd.DataFrame) -> None:
    """Warn of a result that is not to be relied on."""
    if not model.attrs["converged"]:
        _warn.search_stopped("model", "fewer or thicker layers")
    far = [
        f"{v} at {depth:g} m"
        for v in ("vp", "vs")
        for depth in model["depth"][model[f"{v}_spread"] > model[f"{v}_uncertainty"]]
    ]
    what = "for which other start models ended further away than the uncertainty"
    _warn.warn_events(sw.PoorFitWarning, what, far, noun="velocity(ies)")


def _results(
    picks, places, events, out
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The new rows of the event tables, and the table of the fit."""
    n = len(events)
    event, station = picks["event"].to_numpy(), places.iloc[picks["station"]]
    distance, azimuth, _ = gps2dist_azimuth(
        out["latitude"][event],
        out["longitude"][event],
        station["latitude"].to_numpy(),
        station["longitude"].to_numpy(),
    )
    travel_time = picks["time"].to_numpy() - out["time"][event]
    residual = travel_time - out["predicted"]
    phase = np.array(["P", "S"], dtype=object)[picks["phase"]]
    fit = pd.DataFrame(
        {
            "event_id": picks["event_id"],
            "pick_id": picks["resource_id"],
            "network": picks["network"],
            "station": picks["code"],
            "phase": pd.array(phase, dtype="str"),
            "distance": distance,
            "travel_time": travel_time,
            "predicted": out["predicted"],
            "residual": residual,
            "uncertainty": out["uncertainty"],
        }
    )
    ids = np.asarray(T.new_ids(PROGRAM, "origin", n), dtype=object)
    covariance = out["covariance"]
    sigma = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    axes, directions = np.linalg.eigh(covariance[:, 1:3, 1:3])
    east, north = directions[:, 0, 1], directions[:, 1, 1]
    count = np.bincount(event).astype(np.float64)
    n_stations = picks.groupby("event")["station"].nunique().to_numpy(np.float64)
    delay = np.stack([out["p_delay"], out["s_delay"]])[picks["phase"], picks["station"]]
    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=events["event_id"],
        resource_id=ids,
        time=from_seconds(out["time"], events["time"].to_numpy()),
        time_uncertainty=sigma[:, 0],
        latitude=out["latitude"],
        latitude_uncertainty=metres_to_degrees(sigma[:, 2]),
        longitude=out["longitude"],
        longitude_uncertainty=metres_to_degrees(sigma[:, 1])
        / np.cos(np.radians(out["latitude"])),
        depth=out["depth"],
        depth_uncertainty=sigma[:, 3],
        depth_type="from location",
        max_horizontal_uncertainty=np.sqrt(axes[:, 1]),
        horizontal_uncertainty=np.sqrt(axes[:, 1]),
        min_horizontal_uncertainty=np.sqrt(axes[:, 0]),
        azimuth_max_horizontal_uncertainty=np.degrees(np.arctan2(east, north)) % 180.0,
        preferred_description="uncertainty ellipse",
        associated_phase_count=count,
        used_phase_count=count,
        associated_station_count=n_stations,
        used_station_count=n_stations,
        standard_error=np.sqrt(np.bincount(event, residual**2) / count),
        azimuthal_gap=azimuthal_gaps(event, azimuth, n),
        minimum_distance=metres_to_degrees(pd.Series(distance).groupby(event).min()),
    )
    # Events and picks in the order of the catalog.
    origins = origins.iloc[np.argsort(events["listed"])]
    order = np.argsort(picks["listed"].to_numpy(), kind="stable")
    arrivals = T.new_rows(
        "arrivals",
        PROGRAM,
        event_id=fit["event_id"].to_numpy(dtype=object)[order],
        origin_id=ids[event][order],
        pick_id=fit["pick_id"].to_numpy(dtype=object)[order],
        phase=phase[order],
        time_residual=residual[order],
        distance=metres_to_degrees(distance)[order],
        azimuth=azimuth[order],
        takeoff_angle=out["takeoff"][order],
        time_correction=np.where(delay != 0.0, delay, np.nan)[order],
    )
    fit = fit.iloc[order].reset_index(drop=True)
    return {"origins": origins, "arrivals": arrivals}, fit
