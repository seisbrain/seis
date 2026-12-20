"""Patches for the tests."""

from __future__ import annotations

import numpy as np

import seis

START = np.datetime64("2024-01-01T00:00:00", "ns")


def make_patch(n=100, stations=("ANMO", "COLA"), step=0.01, start=START, **attrs):
    """A ``(channel, time)`` patch of one 100 Hz channel at each station."""
    m = len(stations)
    data = np.arange(m * n, dtype=np.float32).reshape(m, n)
    coords = {
        "channel": np.arange(m),
        "time": seis.get_coord(start=start, step=step, shape=n),
        "network": ("channel", ["IU"] * m),
        "station": ("channel", list(stations)),
        "location": ("channel", ["00"] * m),
        "seed_channel": ("channel", ["BHZ"] * m),
    }
    attrs.setdefault("tag", "IU.00.BHZ")
    return seis.Patch(data, coords, ("channel", "time"), attrs)


def verticals(inventory):
    """The EHZ channels of BW.RJOB in ObsPy's example inventory, one for
    each of its epochs."""
    found = inventory.select(network="BW", station="RJOB", channel="EHZ")
    return [channel for network in found for station in network for channel in station]
