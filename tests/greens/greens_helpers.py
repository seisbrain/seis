"""Helpers of the seis.greens tests: an independent closed form of the
whole-space response (Aki and Richards, 2002, eqs. 4.23 and 4.29) and
small stores."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from seis import greens

MEDIUM = {"vp": 6000.0, "vs": 3464.0, "density": 2700.0}

# r up, t south, p east -> x north, y east, z down: x = -t, y = p, z = -r.
_RTP_TO_NED = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])


def tensor_ned(m_rtp) -> np.ndarray:
    """A moment tensor in ObsPy's order as a 3 x 3 matrix in north, east,
    down (by rotation, independent of the crate's conversion)."""
    rr, tt, pp, rt, rp, tp = m_rtp
    m = np.array([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])
    return _RTP_TO_NED @ m @ _RTP_TO_NED.T


def _power(s, n):
    """The ``n``-th integral of the step H(s)."""
    return np.where(s > 0, s**n, 0.0) / math.factorial(n)


def step_samples(dt):
    """A step as the whole-space store samples it: the history whose
    ``n``-th integral at ``s`` is the mean of the step's over ``[s - dt,
    s + dt]``, weighted by a triangle."""

    def integral(s, n):
        return (
            _power(s + dt, n + 2) - 2 * _power(s, n + 2) + _power(s - dt, n + 2)
        ) / dt**2

    return integral


def triangle(duration):
    """The history of a source with a triangular moment rate."""

    def integral(s, n):
        p = (_power(s - x * duration, n + 2) for x in (0.0, 0.5, 1.0))
        return 4 / duration**2 * (next(p) - 2 * next(p) + next(p))

    return integral


def boxcar(duration):
    """The history of a source with a constant moment rate."""

    def integral(s, n):
        return (_power(s, n + 1) - _power(s - duration, n + 1)) / duration

    return integral


def closed_form(
    offset_ned, times, history, *, moment=None, force=None, medium=MEDIUM, derivative=0
):
    """
    The displacement (north, east, down; rows) at ``times`` (s after the
    origin) of a moment tensor (3 x 3, north-east-down, N·m) or force
    (north, east, down, N) that grows as ``history``, or its time
    ``derivative``. ``history(s, n)`` is the ``n``-th integral of the
    source's history at ``s`` (s after the origin; the moment rate for
    ``n`` = -1).
    """
    a, b, rho = medium["vp"], medium["vs"], medium["density"]
    x = np.asarray(offset_ned, dtype=float)
    r = np.linalg.norm(x)
    g = x / r
    tp, ts = r / a, r / b
    t = np.asarray(times, dtype=float)

    def h(arrival, n):
        return history(t - arrival, n - derivative)

    # ∫ τ M(t - τ) dτ from tp to ts, by parts.
    near = tp * h(tp, 1) - ts * h(ts, 1) + h(tp, 2) - h(ts, 2)
    hp, hs = h(tp, 0), h(ts, 0)
    dp, ds = h(tp, -1), h(ts, -1)
    d = np.eye(3)
    k = 1 / (4 * np.pi * rho)
    out = np.zeros((3, len(t)))
    if moment is not None:
        ggg = np.einsum("n,p,q->npq", g, g, g)
        gd = np.einsum("n,pq->npq", g, d)  # γn δpq
        dg1 = np.einsum("p,nq->npq", g, d)  # γp δnq
        dg2 = np.einsum("q,np->npq", g, d)  # γq δnp
        an = 15 * ggg - 3 * gd - 3 * dg1 - 3 * dg2
        aip = 6 * ggg - gd - dg1 - dg2
        ais = 6 * ggg - gd - dg1 - 2 * dg2
        afs = ggg - dg2
        m = np.asarray(moment)
        c = [np.einsum("npq,pq->n", A, m) for A in (an, aip, ais, ggg, afs)]
        out += k * (
            np.outer(c[0], near) / r**4
            + np.outer(c[1], hp) / (a**2 * r**2)
            - np.outer(c[2], hs) / (b**2 * r**2)
            + np.outer(c[3], dp) / (a**3 * r)
            - np.outer(c[4], ds) / (b**3 * r)
        )
    if force is not None:
        f = np.asarray(force)
        gf = g @ f
        out += k * (
            np.outer(3 * g * gf - f, near) / r**3
            + np.outer(g * gf, hp) / (a**2 * r)
            - np.outer(g * gf - f, hs) / (b**2 * r)
        )
    return out


def stations(lat, lon, names=None) -> pd.DataFrame:
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    n = len(lat)
    return pd.DataFrame(
        {
            "network": ["XX"] * n,
            "station": names or [f"S{i}" for i in range(n)],
            "latitude": lat,
            "longitude": lon,
            "elevation": np.zeros(n),
        }
    )


def small_store(**kwargs) -> greens.Store:
    args = {
        **MEDIUM,
        "source_depths": [3000.0, 4000.0],
        "distances": [0.0, 2000.0, 4000.0],
        "sampling_rate": 50.0,
    }
    args.update(kwargs)
    return greens.wholespace.compute(**args)
