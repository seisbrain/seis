"""Helpers shared by the HASH tests."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from obspy.core.event import Arrival, QuantityError
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model
from seis.examples import radiation
from seis.test.reference._events import reference_origin


def _vectors(*mechanism) -> tuple[np.ndarray, np.ndarray]:
    """The fault normal and the slip (north, east, down) of a strike, dip and
    rake (Aki and Richards, 2002)."""
    (ss, sd, sr), (cs, cd, cr) = (f(np.radians(mechanism)) for f in (np.sin, np.cos))
    slip = [cr * cs + cd * sr * ss, cr * ss - cd * sr * cs, -sr * sd]
    return np.array([-sd * ss, sd * cs, -cd]), np.array(slip)


def rotation(a, b) -> float:
    """Smallest rotation (degrees) between two double couples (s, d, r)."""
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), (a, b)
    (n1, s1), (n2, s2) = _vectors(*a), _vectors(*b)
    f1 = np.column_stack([n1, s1, np.cross(n1, s1)])
    best = 180.0
    for n, s in ((n2, s2), (s2, n2), (-n2, -s2), (-s2, -n2)):
        f2 = np.column_stack([n, s, np.cross(n, s)])
        c = (np.trace(f2 @ f1.T) - 1.0) / 2.0
        assert math.isfinite(c), (a, b)
        best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return best


def preferred(event):
    """(strike, dip, rake) of an event's preferred focal mechanism."""
    fm = event.preferred_focal_mechanism()
    np1 = fm.nodal_planes.nodal_plane_1
    return np1.strike, np1.dip, np1.rake


def add_arrivals(dataset, sigma: float | None = None):
    """
    Give the preferred origin of every event arrivals with the azimuth,
    takeoff angle and distance of each P pick, computed in the dataset's
    model at the origin (as a location program would write them).
    """
    stations = {s.code: s for s in dataset.inventory[0]}
    events = []
    for event in dataset.catalog:
        origin = reference_origin(event)
        depth = origin.depth
        arrivals = list(origin.arrivals)
        for pick in event.picks:
            if pick.phase_hint != "P":
                continue
            sta = stations[pick.waveform_id.station_code]
            dist_m, az, _ = gps2dist_azimuth(
                origin.latitude, origin.longitude, sta.latitude, sta.longitude
            )
            _, takeoff = first_arrival(dataset.model, depth, dist_m, "P")
            arr = Arrival(
                pick_id=pick.resource_id,
                phase="P",
                azimuth=az,
                takeoff_angle=takeoff,
                distance=kilometers2degrees(dist_m / 1000.0),
                takeoff_angle_errors=QuantityError(uncertainty=sigma),
            )
            arrivals.append(arr)
        events.append(event.substitute(origin, origin.replace(arrivals=arrivals)))
    return dataclasses.replace(dataset, catalog=dataset.catalog.replace(events=events))


def sp_ratios(dataset, tensor, min_amplitude=0.05):
    """S/P amplitude ratios of the true mechanism at every station."""
    import pandas as pd

    rows = []
    stations = {s.code: s for s in dataset.inventory[0]}
    for event, truth in zip(
        dataset.catalog, dataset.truth.itertuples(index=False), strict=True
    ):
        for code, sta in stations.items():
            dist_m, az, _ = gps2dist_azimuth(
                truth.latitude, truth.longitude, sta.latitude, sta.longitude
            )
            _, takeoff = first_arrival(dataset.model, truth.depth, dist_m)
            p, s = radiation(tensor, az, takeoff)
            if abs(p) > min_amplitude and s > min_amplitude:
                rows.append((str(event.resource_id), "XX", code, s / abs(p)))
    return pd.DataFrame(rows, columns=["event_id", "network", "station", "sp_ratio"])


def true_origins(dataset):
    """Move every preferred origin to the true hypocenter."""
    events = []
    for event, truth in zip(
        dataset.catalog, dataset.truth.itertuples(index=False), strict=True
    ):
        origin = reference_origin(event)
        moved = origin.replace(
            latitude=truth.latitude, longitude=truth.longitude, depth=truth.depth
        )
        events.append(event.substitute(origin, moved))
    return dataclasses.replace(dataset, catalog=dataset.catalog.replace(events=events))


def shifted(model, metres):
    """``model`` with every layer ``metres`` deeper (negative: shallower)."""
    return layered_model(
        model.depth + metres, model.vp, model.vs, name=model.attrs["name"]
    )
