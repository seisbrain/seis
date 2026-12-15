"""First-arrival travel times and takeoff angles in 1D layered models."""

from __future__ import annotations

import math

import numpy as np
import xarray as xr

from aseis.core.velocity import _velocities, _velocity_at, check_layered_model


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
    model, :func:`aseis.core.velocity.layered_model`) from a
    source at ``source_depth`` km to a receiver at ``receiver_depth`` km and
    epicentral ``distance`` km (flat earth). Direct waves and head waves
    along every faster interface below the source are considered. The
    takeoff angle follows QuakeML: degrees from the downward vertical, so
    upgoing rays have angles above 90.
    """
    model = check_layered_model(model)
    vel = _velocities(model, wave)
    tops = model["depth"].values
    if receiver_depth < tops[0] or source_depth < tops[0]:
        raise ValueError("source and receiver must be inside the model")
    if source_depth < receiver_depth:
        raise ValueError("source must not be above the receiver")
    distance = float(abs(distance))
    v_src = float(_velocity_at(model, source_depth, wave))
    best_t, best_takeoff = math.inf, math.nan

    # Direct wave through the layers between receiver and source.
    h, v = _slabs(tops, vel, receiver_depth, source_depth)
    if len(h) == 0:  # source at receiver depth: straight horizontal ray
        best_t, best_takeoff = distance / v_src, 90.0
    elif distance == 0.0:
        best_t, best_takeoff = float(np.sum(h / v)), 180.0
    else:
        p_hi = (1.0 - 1e-12) / v.max()
        lo, hi = 0.0, p_hi
        for _ in range(200):
            p = 0.5 * (lo + hi)
            x = np.sum(h * p * v / np.sqrt(1.0 - (p * v) ** 2))
            if x < distance:
                lo = p
            else:
                hi = p
        p = 0.5 * (lo + hi)
        best_t = float(np.sum(h / (v * np.sqrt(1.0 - (p * v) ** 2))))
        best_takeoff = 180.0 - math.degrees(math.asin(min(1.0, p * v_src)))

    # Head waves along the top of each faster layer below the source.
    for j in range(len(vel)):
        z_ref = tops[j]
        if z_ref <= source_depth:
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
            best_takeoff = math.degrees(math.asin(p * v_src))
    return best_t, best_takeoff
