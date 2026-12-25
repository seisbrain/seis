"""Helpers of the seis.greens tests: an independent closed form of the
whole-space response (Aki and Richards, 2002, eqs. 4.23 and 4.29), small
stores, and the engines and the synthesis on plain arrays."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from seis._seis import hspec96 as _hspec96
from seis._seis import qseis as _qseis

from seis import greens
from seis.greens import _store, _synth

MEDIUM = {"velocity_p": 6000.0, "velocity_s": 3464.0, "density": 2700.0}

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
    a, b, rho = medium["velocity_p"], medium["velocity_s"], medium["density"]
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


def seismograms_arrays(
    store,
    *,
    source_depth,
    receiver_depth,
    distance,
    azimuth,
    back_azimuth=None,
    origin_time=None,
    moment_tensor=None,
    force=None,
    group=None,
    source_time_function=None,
    duration=None,
    source_sampling_rate=None,
    quantity="displacement",
    components="ZNE",
    sampling_rate=None,
    interpolation="linear",
) -> dict:
    """`greens.seismograms()` of source-receiver rows (or one value for all):
    depths and distance (m), azimuths (degrees), the origin time (s), the
    moment tensor and force. Rows of one ``group`` are summed. Returns ``data``
    (group, component, time), ``start`` (s), ``n`` and ``group``."""
    m_rows = None if moment_tensor is None else np.asarray(moment_tensor, float)
    f_rows = None if force is None else np.asarray(force, float)
    per_row = [source_depth, receiver_depth, distance, azimuth]
    per_row += [v for v in (back_azimuth, origin_time, group) if v is not None]
    lengths = [len(np.atleast_1d(v)) for v in per_row]
    lengths += [len(v) for v in (m_rows, f_rows) if v is not None and v.ndim == 2]
    n = max(lengths)
    sd = _synth._array(source_depth, "source_depth", n)
    rd = _synth._array(receiver_depth, "receiver_depth", n)
    dist = _synth._array(distance, "distance", n)
    az = _synth._array(azimuth, "azimuth", n)
    baz = (
        az + 180.0
        if back_azimuth is None
        else _synth._array(back_azimuth, "back_azimuth", n)
    )
    origin = (
        np.zeros(n)
        if origin_time is None
        else _synth._array(origin_time, "origin_time", n)
    )
    mt = None if m_rows is None else np.broadcast_to(m_rows, (n, 6))
    f = None if f_rows is None else np.broadcast_to(f_rows, (n, 3))
    labels = np.arange(n) if group is None else np.asarray(group)
    unique, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    sources = [
        _synth._row_source(
            None if mt is None else mt[i],
            None if f is None else f[i],
            source_time_function,
            duration,
            source_sampling_rate,
        )
        for i in order
    ]
    rows = {
        "source": np.arange(n),
        "origin": origin[order],
        "source_depth": sd[order],
        "receiver_depth": rd[order],
        "distance": dist[order],
        "azimuth": az[order],
        "back_azimuth": baz[order],
    }
    counts = np.bincount(inverse, minlength=len(unique))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rotate = (
        baz[order][offsets[:-1]]
        if components == "ZRT"
        else np.full(len(unique), np.nan)
    )
    out = _synth._run(
        store,
        sources,
        rows,
        offsets,
        rotate,
        quantity=quantity,
        sampling_rate=sampling_rate,
        interpolation=interpolation,
    )
    out["group"] = unique
    out["components"] = components
    return out


def check(store) -> None:
    """That a store is what the format says, its values included."""
    rows = []
    for i, block in enumerate(store):
        assert not _store._block_problems(block)
        assert all(np.isfinite(block.get_array(c)).all() for c in ("t0", "static"))
        assert np.isfinite(block.data).all()
        location = store._index["location"].iloc[i]
        rows.append(_store._index_row(store._handles[i], location))
    if rows:
        pd.testing.assert_frame_equal(_store._index(rows), store._index)
    manifest = store.manifest
    assert manifest["conventions"] == _store.CONVENTIONS and manifest["seis_version"]
    assert store.store_id == _store._store_id(store._index, store._model, manifest)


def _grid(source_depths, receiver_depths, distances) -> list[np.ndarray]:
    return [np.asarray(v, float) for v in (source_depths, receiver_depths, distances)]


def hspec96_arrays(
    model,
    *,
    source_depths,
    distances,
    receiver_depths=(0.0,),
    sampling_rate,
    duration,
    components=_hspec96.COMPONENTS,
    legacy=False,
    **params,
) -> dict:
    """hspec96 at one sampling rate; ``duration`` (s) is the length of the
    traces from their first sample."""
    layers = [model[c].to_numpy() for c in _store.MODEL_COLUMNS]
    grid = _grid(source_depths, receiver_depths, distances)
    n = round(duration * sampling_rate) + 1
    out = _hspec96.compute(
        *layers, *grid, 1 / sampling_rate, n, list(components), legacy, **params
    )
    return out | {"components": list(components)}


def qseis_arrays(
    model,
    *,
    source_depths,
    distances,
    receiver_depths=(0.0,),
    sampling_rate,
    duration,
    components=_qseis.COMPONENTS,
    t0=None,
    t_start=0.0,
    t_reduce=0.0,
    **params,
) -> dict:
    """QSEIS at one sampling rate, the traces ``duration`` (s) long and from
    ``t0`` on, or QSEIS's ``t_start + distance / t_reduce``. ``model`` has six
    arrays: the layers or, with ``layers=False``, QSEIS's nodes."""
    grid = _grid(source_depths, receiver_depths, distances)
    if t0 is None:
        t0 = t_start + (grid[2] / t_reduce if t_reduce else 0.0 * grid[2])
        t0 = np.broadcast_to(t0, [len(v) for v in grid])
    layers = [np.asarray(v, float) for v in model]
    n = round(duration * sampling_rate) + 1
    t0 = np.ascontiguousarray(t0, float)
    out = _qseis.compute(
        layers, *grid, list(components), 1 / sampling_rate, n, t0, **params
    )
    return out | {"components": list(components)}
