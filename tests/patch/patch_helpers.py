"""Patches for the tests."""

from __future__ import annotations

import numpy as np

import seis

START = np.datetime64("2024-01-01T00:00:00", "ns")


def make_patch(n=100, stations=("ANMO", "COLA"), step=0.01, start=START, **attrs):
    """A ``(seed_id, time)`` patch of one 100 Hz channel at each station."""
    m = len(stations)
    data = np.arange(m * n, dtype=np.float32).reshape(m, n)
    coords = {
        "seed_id": [f"IU.{station}.00.BHZ" for station in stations],
        "time": seis.get_coord(start=start, step=step, shape=n),
        "network": ("seed_id", ["IU"] * m),
        "station": ("seed_id", list(stations)),
        "location": ("seed_id", ["00"] * m),
        "channel": ("seed_id", ["BHZ"] * m),
    }
    attrs.setdefault("tag", "IU.00.BHZ")
    return seis.Patch(data, coords, ("seed_id", "time"), attrs)


def numbered(patch, numbers=None):
    """The ``(channel, time)`` patch of these samples and stations, its
    channels numbered and without ids, as a cable's are."""
    coords = {
        "channel": np.arange(len(patch.data)) if numbers is None else numbers,
        "time": patch.coords["time"],
        "station": ("channel", patch.get_array("station")),
    }
    return seis.Patch(patch.data, coords, ("channel", "time"), patch.attrs)


def verticals(inventory):
    """The EHZ channels of BW.RJOB in ObsPy's example inventory, one for
    each of its epochs."""
    found = inventory.select(network="BW", station="RJOB", channel="EHZ")
    return [channel for network in found for station in network for channel in station]
