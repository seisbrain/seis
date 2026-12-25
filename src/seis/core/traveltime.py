"""First-arrival travel times and takeoff angles in flat layers."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis.core.earth import LayeredModel, ModelLike, model_for


def _nodes(phases, depth, distance) -> pd.DataFrame:
    """The labels of a travel-time table: a row for each node, those of a phase
    depth by depth over the distances."""
    n = len(depth) * len(distance)
    return pd.DataFrame(
        {
            "phase": pd.Series(list(phases), dtype="str").repeat(n).array,
            "depth": np.tile(np.repeat(depth, len(distance)), len(phases)),
            "distance": np.tile(distance, len(depth) * len(phases)),
        }
    )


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


class FirstArrival(NamedTuple):
    """What `first_arrival()` gives."""

    #: Travel time (s).
    travel_time: float
    #: Degrees from the downward vertical.
    takeoff_angle: float


def first_arrival(
    velocity_model: ModelLike,
    source_depth: float,
    distance: float,
    phase: str = "P",
    receiver_depth: float = 0.0,
) -> FirstArrival:
    r"""
    Return the first-arrival travel time (s) and takeoff angle (degrees).

    Rays are traced through the layers of ``velocity_model`` from a
    source at ``source_depth`` m to a receiver at ``receiver_depth`` m and
    epicentral ``distance`` m (flat earth). Direct waves and head waves
    along every faster layer are considered (along its top at or below the
    source, or along its bottom at or above the receiver), so the time is
    continuous in the source and receiver depths: a source exactly on an
    interface has the head wave along it. The takeoff angle follows
    QuakeML: degrees from the downward vertical, so upgoing rays have
    angles above 90.

    Parameters
    ----------
    velocity_model : LayeredModel, pandas.DataFrame or path
        The [earth model](../user-guide/earth_models.qmd): layers with ``vs``.
    source_depth : float
        Source depth (m below sea level).
    distance : float
        Epicentral distance (m).
    phase : str, default "P"
        ``"P"`` (``vp``) or ``"S"`` (``vs``).
    receiver_depth : float, default 0.0
        Receiver depth (m below sea level; minus its elevation), not below
        the source. Above the model's first depth, the first layer reaches
        up to the receiver, as in NonLinLoc's travel-time grids.

    Returns
    -------
    travel_time : float
        Travel time (s).
    takeoff_angle : float
        Takeoff angle (degrees from the downward vertical).

    Raises
    ------
    ValueError
        If a depth or the distance is not finite, or the source is above
        the model's first depth or above the receiver.

    Notes
    -----
    Depths are on the model's depth axis (m below sea level); a receiver
    at elevation $e_r$ (that of its channel less the burial depth) is at
    ``receiver_depth`` $= -e_r$. The layers between receiver and source,
    cut at the two depths, have thicknesses $h_j$ (m) and velocities $v_j$
    (m/s). The direct wave's ray parameter $p$ (s/m) is found by bisection
    so that it reaches the epicentral distance $\Delta$:

    $$
    \Delta = \sum_j \frac{h_j\, p\, v_j}{\sqrt{1 - p^2 v_j^2}}, \qquad
    T = p\,\Delta + \sum_j h_j \frac{\sqrt{1 - p^2 v_j^2}}{v_j},
    $$

    with takeoff angle $180^\circ - \arcsin(p\, v_s)$, $v_s$ the velocity at
    the source. A head wave along a layer of velocity $v_n$, faster than
    every layer its legs cross, arrives at or beyond the critical distance
    $\sum_j h_j \tan i_j$ ($\sin i_j = v_j / v_n$) at

    $$
    T_n = \frac{\Delta}{v_n} + \sum_j h_j \sqrt{v_j^{-2} - v_n^{-2}},
    $$

    the sum running over the layer pieces of both legs, source to
    refractor and refractor to receiver (a layer above the source with
    the receiver at the surface counts twice, the usual $2 h_j$). It
    leaves the source at $\arcsin(v_s / v_n)$ downward or
    $180^\circ - \arcsin(v_s / v_n)$ upward. The smallest time wins. See
    [About the shared methods](../about/shared_methods.qmd).
    """
    model = model_for("first_arrival", velocity_model)
    return FirstArrival(
        *_first_arrival(model, source_depth, distance, phase, receiver_depth)
    )


def _first_arrival(
    model: LayeredModel,
    source_depth: float,
    distance: float,
    phase: str,
    receiver_depth: float = 0.0,
) -> tuple[float, float]:
    """`first_arrival()` in a model that is checked."""
    number = {"P": "vp", "S": "vs"}.get(phase.upper() if isinstance(phase, str) else "")
    if number is None:
        raise ValueError(f"phase: must be 'P' or 'S' (case-insensitive), got {phase!r}")
    vel = model._values(number)
    for name, value in (
        ("source_depth", source_depth),
        ("distance", distance),
        ("receiver_depth", receiver_depth),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name}: must be finite, got {value!r}")
    tops = model._values("depth_min").copy()
    if source_depth < tops[0]:
        raise ValueError(
            f"source_depth {source_depth} m is above the model's first depth "
            f"{tops[0]} m"
        )
    # a receiver above the model: its first layer reaches up to it, as in
    # NonLinLoc's grids
    tops[0] = min(tops[0], receiver_depth)
    if source_depth < receiver_depth:
        raise ValueError("source: must not be above the receiver")
    distance = float(abs(distance))
    best_t, best_takeoff = math.inf, math.nan

    # Direct wave through the layers between receiver and source.
    h, v = _slabs(tops, vel, receiver_depth, source_depth)
    if len(h) == 0:  # source at receiver depth: straight horizontal ray
        # on an interface, along the faster side
        sides = [np.nextafter(source_depth, -np.inf), source_depth]
        fastest = float(model.at(depth=sides)[number].max())
        best_t, best_takeoff = distance / fastest, 90.0
    elif distance == 0.0:
        best_t, best_takeoff = float(np.sum(h / v)), 180.0
    else:
        p, best_t = _direct(h, v, distance)
        # leaving upward into the deepest slab
        best_takeoff = 180.0 - math.degrees(math.asin(min(1.0, p * v[-1])))

    # Head waves along each layer faster than the layers its rays cross:
    # along its top, at or below the source, or along its bottom, at or
    # above the receiver (a buried receiver under a fast lid).
    bottoms = np.append(tops[1:], np.inf)
    for j in range(len(vel)):
        if tops[j] >= source_depth:
            z_ref, down = tops[j], True
        elif bottoms[j] <= receiver_depth:
            z_ref, down = bottoms[j], False
        else:
            continue
        v_ref = vel[j]
        h_src, v_src = _slabs(tops, vel, *sorted((source_depth, z_ref)))
        h_rec, v_rec = _slabs(tops, vel, *sorted((receiver_depth, z_ref)))
        if np.any(v_src >= v_ref) or np.any(v_rec >= v_ref):
            continue
        p = 1.0 / v_ref
        hh = np.concatenate([h_src, h_rec])
        vv = np.concatenate([v_src, v_rec])
        cos = np.sqrt(1.0 - (p * vv) ** 2)
        x_crit = np.sum(hh * p * vv / cos)
        if distance < x_crit:
            continue
        t = distance * p + float(np.sum(hh * cos / vv))
        if t < best_t:
            best_t = t
            # leaving the source into the slab next to it (along the
            # interface for a source on it), down or up
            if not len(v_src):
                best_takeoff = 90.0
            elif down:
                best_takeoff = math.degrees(math.asin(p * v_src[0]))
            else:
                best_takeoff = 180.0 - math.degrees(math.asin(p * v_src[-1]))
    return best_t, best_takeoff
