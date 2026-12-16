"""First-arrival travel times and takeoff angles in 1D layered models."""

from __future__ import annotations

import math

import numpy as np
import xarray as xr

from seis.core.velocity import _velocities, _velocity_at, check_layered_model


def _slabs(tops, vel, z_top, z_bottom):
    """Thicknesses and velocities of the layer pieces between two depths."""
    bounds = np.append(tops, np.inf)
    h, v = [], []
    for i in range(len(vel)):
        top = max(bounds[i], z_top)
        bot = min(bounds[i + 1], z_bottom)
        if bot > top:
            h.append(bot - top)
            v.append(vel[i])
    return np.array(h), np.array(v)


def _direct(h: np.ndarray, v: np.ndarray, distance: float) -> tuple[float, float]:
    """
    Ray parameter (s/m) and travel time (s) of the direct ray through
    slabs of thicknesses ``h`` and velocities ``v`` to ``distance`` m (> 0).
    The time is ``p * distance + tau(p)``, which is stationary in ``p`` and
    so accurate however closely ``p`` is solved; a distance beyond the
    rays the bisection resolves (a thin fastest slab) takes the limit
    ``p = 1 / max(v)``, the ray along the fastest slab.
    """
    vmax = float(v.max())

    def reach(p: float) -> float:
        return float(np.sum(h * p * v / np.sqrt(1.0 - (p * v) ** 2)))

    p_hi = (1.0 - 1e-12) / vmax
    if reach(p_hi) < distance:
        p = 1.0 / vmax
    else:
        lo, hi = 0.0, p_hi
        for _ in range(200):
            p = 0.5 * (lo + hi)
            if reach(p) < distance:
                lo = p
            else:
                hi = p
        p = 0.5 * (lo + hi)
    eta = np.sqrt(np.maximum(0.0, 1.0 - (p * v) ** 2))
    return p, p * distance + float(np.sum(h * eta / v))


def first_arrival(
    model: xr.Dataset,
    source_depth: float,
    distance: float,
    wave: str = "P",
    receiver_depth: float = 0.0,
) -> tuple[float, float]:
    """
    Return the first-arrival travel time (s) and takeoff angle (degrees).

    Rays are traced through the constant-velocity layers of ``model`` (a 1D
    model, `seis.core.velocity.layered_model()`) from a
    source at ``source_depth`` m to a receiver at ``receiver_depth`` m and
    epicentral ``distance`` m (flat earth). Direct waves and head waves
    along every faster interface at or below the source are considered,
    so the time is continuous in the source depth: a source exactly on an
    interface has the head wave along it. The takeoff angle follows
    QuakeML: degrees from the downward vertical, so upgoing rays have
    angles above 90.
    """
    model = check_layered_model(model)
    vel = _velocities(model, wave)
    tops = model["depth"].values
    if receiver_depth < tops[0] or source_depth < tops[0]:
        raise ValueError("source and receiver must be inside the model")
    if source_depth < receiver_depth:
        raise ValueError("source must not be above the receiver")
    distance = float(abs(distance))
    best_t, best_takeoff = math.inf, math.nan

    # Direct wave through the layers between receiver and source.
    h, v = _slabs(tops, vel, receiver_depth, source_depth)
    if len(h) == 0:  # source at receiver depth: straight horizontal ray
        # on an interface, along the faster side
        above = _velocity_at(model, np.nextafter(source_depth, -np.inf), wave)
        v_here = max(float(_velocity_at(model, source_depth, wave)), float(above))
        best_t, best_takeoff = distance / v_here, 90.0
    elif distance == 0.0:
        best_t, best_takeoff = float(np.sum(h / v)), 180.0
    else:
        p, best_t = _direct(h, v, distance)
        # leaving upward into the deepest slab
        best_takeoff = 180.0 - math.degrees(math.asin(min(1.0, p * v[-1])))

    # Head waves along the top of each faster layer at or below the source.
    for j in range(len(vel)):
        z_ref = tops[j]
        if z_ref < source_depth:
            continue
        v_ref = vel[j]
        h_down, v_down = _slabs(tops, vel, source_depth, z_ref)
        h_up, v_up = _slabs(tops, vel, receiver_depth, z_ref)
        if np.any(v_down >= v_ref) or np.any(v_up >= v_ref):
            continue
        p = 1.0 / v_ref
        hh = np.concatenate([h_down, h_up])
        vv = np.concatenate([v_down, v_up])
        cos = np.sqrt(1.0 - (p * vv) ** 2)
        x_crit = np.sum(hh * p * vv / cos)
        if distance < x_crit:
            continue
        t = distance * p + float(np.sum(hh * cos / vv))
        if t < best_t:
            best_t = t
            # leaving downward into the first slab below (along the
            # interface for a source on it)
            v_leave = v_down[0] if len(v_down) else v_ref
            best_takeoff = math.degrees(math.asin(p * v_leave))
    return best_t, best_takeoff
