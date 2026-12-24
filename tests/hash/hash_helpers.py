"""Helpers shared by the HASH tests."""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from unittest import mock

from obspy.core.event import Arrival, QuantityError
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model
from seis.examples import radiation
from seis.source.hash import core
from seis.test.reference._events import reference_origin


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
    catalog = dataset.catalog.copy()
    for event in catalog:
        origin = reference_origin(event)
        depth = origin.depth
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
            origin.arrivals.append(arr)
    return dataclasses.replace(dataset, catalog=catalog)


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
    catalog = dataset.catalog.copy()
    for event, truth in zip(
        catalog, dataset.truth.itertuples(index=False), strict=True
    ):
        origin = reference_origin(event)
        origin.latitude, origin.longitude = truth.latitude, truth.longitude
        origin.depth = truth.depth
    return dataclasses.replace(dataset, catalog=catalog)


def shifted(model, metres):
    """``model`` with every layer ``metres`` deeper (negative: shallower)."""
    return layered_model(
        model.depth + metres, model.vp, model.vs, name=model.attrs["name"]
    )


@contextmanager
def engine_calls():
    """A list of the calls of the engine that `focal_mechanisms()` makes in the
    block: ``(arguments by name, columns)``."""
    calls = []
    names = ("azimuth", "distance", "polarity", "impulsive", "offsets")
    engine = core.engine

    def spy(*args, **kw):
        out = engine(*args, **kw)
        calls.append((dict(zip(names, args, strict=True)) | kw, out))
        return out

    with mock.patch.object(core, "engine", spy):
        yield calls
