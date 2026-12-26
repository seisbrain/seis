"""
The planes of `seis.catalog.fault_planes()` against the made-up faults that
their events lie on, with its defaults: the numbers of "Depth errors" and of the
table of "Known faults" in ``docs/about/catalog.qmd``, which describes the
catalogs drawn.
"""

import itertools

import numpy as np
import pandas as pd

from seis import catalog

#: One fault with 300 events: its length and width (m), the dips, the location
#: errors (horizontal and depth, m), and `max_separation` for `event_planes`.
ONE_FAULT = [
    (600, 300, (40, 50, 60, 70, 80), [(5, 32)], 200),
    (300, 150, (40, 50, 60, 70, 80), [(5, 32)], 200),
    (2000, 1000, (30, 45, 60), [(50, 100), (50, 150), (50, 250)], 2000),
    (2000, 1000, (30, 45, 60), [(25, 250), (100, 300)], 2000),
]
#: Faults, events on each, scattered events (part), horizontal error (m), how
#: far the volume reaches to the north and the east (m), and catalogs.
KNOWN_FAULTS = [
    (1, (100, 500), 0.0, 50, 5e3, 300),
    (1, (100, 500), 0.1, 50, 5e3, 300),
    (1, (100, 500), 0.3, 50, 5e3, 300),
    (3, (100, 500), 0.1, 50, 5e3, 300),
    (3, (100, 500), 0.1, 200, 5e3, 300),
    (3, (100, 500), 0.3, 50, 5e3, 300),
    (6, (50, 500), 0.1, 50, 5e3, 300),
    (4, (30, 80), 0.1, 50, 5e3, 300),
    (8, (200, 1000), 0.2, 50, 20e3, 40),
]


def on_fault(rng, n, strike, dip, length, width):
    """Random points of a rectangle (m north, east and up of its middle)."""
    s, d = np.radians([strike, dip])
    along = np.array([np.cos(s), np.sin(s), 0.0])
    down = np.array([-np.sin(s) * np.cos(d), np.cos(s) * np.cos(d), -np.sin(d)])
    return rng.uniform(-0.5, 0.5, (n, 2)) * [length, width] @ [along, down]


def located(rng, points, errors, middle=(0.0, 0.0, 0.0)):
    """The events at points about a middle, moved by their location errors (one
    standard deviation to the north, to the east and up)."""
    latitude, longitude, depth = 46.0, 7.4, 8000.0
    moved = points + rng.normal(size=points.shape) * errors
    for north, east, up in (middle, moved.T):
        # The radii of WGS84 along the meridian and across it.
        w = 1 - 0.00669437999014 * np.sin(np.radians(latitude)) ** 2
        across = (6378137.0 / np.sqrt(w) - depth) * np.cos(np.radians(latitude))
        latitude = latitude + np.degrees(north / (6335439.327 / w**1.5 - depth))
        longitude = longitude + np.degrees(east / across)
        depth = depth - up
    return pd.DataFrame(
        {
            "latitude": latitude,
            "longitude": longitude,
            "depth": depth,
            "max_horizontal_uncertainty": errors[0],
            "min_horizontal_uncertainty": errors[1],
            "azimuth_max_horizontal_uncertainty": 0.0,
            "depth_uncertainty": errors[2],
        }
    )


def against(planes, strike, dip):
    """The planes, with the angle (degrees) of each to a known one."""
    turn, d = np.radians(planes["strike"] - strike), np.radians(planes["dip"])
    true = np.radians(dip)
    cosine = np.sin(d) * np.sin(true) * np.cos(turn) + np.cos(d) * np.cos(true)
    away = np.degrees(np.arccos(np.minimum(np.abs(cosine), 1.0)))
    return planes.assign(away=away, held=away <= planes["normal_uncertainty"])


def one_fault(length, width, dip, horizontal, depth, max_separation, n_catalogs=200):
    rng = np.random.default_rng(2026)
    of_events, of_faults = [], []
    for seed in range(n_catalogs):
        strike = rng.uniform(0, 360)
        points = on_fault(rng, 300, strike, dip, length, width)
        events = located(rng, points, (horizontal, horizontal, depth))
        planes = catalog.fault_planes(events, seed=seed).planes
        of_faults.append(against(planes, strike, dip))
        if seed < 10:
            planes = catalog.event_planes(events, max_separation=max_separation)
            of_events.append(against(planes.dropna(subset="dip"), strike, dip))
    print(f"{length} by {width} m, {dip} degrees, errors of {horizontal} and {depth} m")
    for name, planes in (("event_planes", of_events), ("fault_planes", of_faults)):
        every = pd.concat(planes)
        print(
            f"  {name}: {len(every)} planes in {len(planes)} catalogs,",
            f"dip {every['dip'].median():.1f},",
            f"cone {every['normal_uncertainty'].median():.1f},",
            f"holds the true normal of {every['held'].mean():.1%}",
        )


def no_fault(n, length, errors, max_separation, n_catalogs=100):
    """Events along a line of any direction, or of one source."""
    rng = np.random.default_rng(2026)
    n_events, n_planes = 0, 0
    for seed in range(n_catalogs):
        strike, plunge = rng.uniform(0, [360, 60])
        points = on_fault(rng, n, strike, plunge, 0, length)
        events = located(rng, points, errors)
        n_planes += len(catalog.fault_planes(events, seed=seed).planes) > 0
        if seed < 10:
            planes = catalog.event_planes(events, max_separation=max_separation)
            n_events += planes["dip"].notna().sum()
    print(
        f"{n} events along {length} m, errors of {errors} m:",
        f"event_planes at {n_events / n / 10:.0%} of the events,",
        f"fault_planes in {n_planes} of {n_catalogs} catalogs",
    )


def known_faults(n_faults, events_on_each, scattered, error, half, n_catalogs):
    rng = np.random.default_rng(2026)
    errors, reach = (error, error, 2 * error), np.array([half, half, 1500.0])
    of_faults, sizes, n_planes = [], [], 0
    for seed in range(n_catalogs):
        tables, truth = [], []
        for _ in range(n_faults):
            strike, dip = rng.uniform([0, 20], [360, 90])
            size = rng.uniform([3e3, 2e3], [9e3, 5e3])
            n = rng.integers(*events_on_each, endpoint=True)
            points = on_fault(rng, n, strike, dip, *size)
            tables.append(located(rng, points, errors, rng.uniform(-reach, reach)))
            truth.append((strike, dip, size))
        n = round(scattered * sum(map(len, tables)))
        tables.append(located(rng, rng.uniform(-reach, reach, (n, 3)), errors))
        fault = np.repeat(np.arange(n_faults + 1), [len(t) for t in tables])
        planes, members = catalog.fault_planes(pd.concat(tables), seed=seed)
        n_planes += len(planes)
        for i in range(len(planes)):
            on = np.bincount(fault[members["plane_id"] == i])
            k = on.argmax()
            if k < n_faults and on[k] > 0.8 * on.sum():
                strike, dip, size = truth[k]
                plane = against(planes.iloc[[i]], strike, dip)
                of_faults.append(plane.assign(fault=f"{seed} {k}"))
                sizes.append(plane[["length", "width"]].to_numpy()[0] / size)
    of_faults, sizes = pd.concat(of_faults), np.array(sizes)
    print(
        f"{n_faults} faults, {events_on_each} events, {scattered:.0%} scattered,",
        f"{error} m: found {of_faults['fault'].nunique() / n_faults / n_catalogs:.0%},",
        f"of one fault {len(of_faults) / n_planes:.0%} of the planes,",
        f"error {of_faults['away'].median():.1f},",
        f"cone {of_faults['normal_uncertainty'].median():.1f},",
        f"holds {of_faults['held'].mean():.1%},",
        f"length and width {np.median(sizes, axis=0).round(2)} of the true ones,",
        f"one in ten more than {np.quantile(sizes[:, 1], 0.9) - 1:.1%} too wide",
    )


if __name__ == "__main__":
    for length, width, dips, errors, max_separation in ONE_FAULT:
        for (horizontal, depth), dip in itertools.product(errors, dips):
            one_fault(length, width, dip, horizontal, depth, max_separation)
    for depth, n in itertools.product((10, 15, 32), (10, 20, 30, 50, 300)):
        no_fault(n, 400, (5, 5, depth), 200)
    no_fault(200, 0, (60, 20, 80), 200)
    for row in KNOWN_FAULTS:
        known_faults(*row)
