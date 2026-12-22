"""The least-squares inversion behind `seis.surface.invert_dispersion()`."""

from __future__ import annotations

from contextlib import suppress
from types import SimpleNamespace

import numpy as np

from seis._seis import surface as _surface
from seis.core._checks import require_columns
from seis.core.velocity import _DENSITY_FROM_VP, _VP_FROM_VS

#: The end: a full step would lower the objective by less than the first, or ten
#: did by less than the second and a full one would by less than the third.
TOLERANCE, STALLED, NEAR = 1e-6, 1e-4, 1e-2

COLUMNS = {
    "wave": "rayleigh or love",
    "velocity_type": "phase or group",
    **dict.fromkeys(("period", "velocity", "uncertainty"), "finite and positive"),
    "mode": "a whole number from 0 up",
}


def check_curves(curves) -> dict[str, np.ndarray]:
    """The columns of ``curves``; ``ValueError`` naming the first bad row."""
    require_columns(curves, [c for c in COLUMNS if c != "mode"], "curves")
    curves = curves if "mode" in curves else curves.assign(mode=0)
    if curves.empty:
        raise ValueError("curves: the table has no rows")
    data = {}
    for name, what in COLUMNS.items():
        if " or " in what:
            x = curves[name].to_numpy(dtype=object)
            good = np.isin(x, what.split(" or "))
        else:
            x = curves[name].to_numpy(dtype=np.float64, na_value=np.nan)
            good = (x >= 0) & (x % 1 == 0) if name == "mode" else (x > 0) & (x < np.inf)
        if not good.all():
            i = int(np.argmin(good))
            row = f"curves, row {curves.index[i]}"
            raise ValueError(f"{row}: {name} must be {what}, not {x[i]}")
        data[name] = x
    data["mode"] = data["mode"].astype(np.int64)
    return data


def brocher(vs) -> np.ndarray:
    """Vp and density by Brocher's relations, and their derivatives to Vs."""
    s = vs / 1000.0
    p, dp = _VP_FROM_VS(s), _VP_FROM_VS.deriv()(s)
    d, dd = _DENSITY_FROM_VP(p), _DENSITY_FROM_VP.deriv()(p) * dp
    return np.stack([1000.0 * p, 1000.0 * d, dp, dd])


def predict(top, vs, properties, data, spherical):
    """The data of the layers and their partial derivatives to ``vs``, NaN
    where they have no such mode; ``properties`` as of `brocher()`."""
    vp, density, dvp, ddensity = properties
    predicted = np.full(len(data["period"]), np.nan)
    partials = np.full((len(predicted), len(vs)), np.nan)
    for wave in set(data["wave"]):
        rows = np.flatnonzero(data["wave"] == wave)
        periods, column = np.unique(data["period"][rows], return_inverse=True)
        s = _surface.sensitivity(
            top, vp, vs, density, periods,
            wave=wave, n_modes=int(data["mode"][rows].max()) + 1, spherical=spherical,
        )  # fmt: skip
        for of in ("phase", "group"):
            chosen = data["velocity_type"][rows] == of
            i = rows[chosen]
            at = data["mode"][i], column[chosen]
            predicted[i] = s[f"{of}_velocity"][at]
            partials[i] = s[f"d{of}_dvs"][at] + (
                s[f"d{of}_dvp"][at] * dvp + s[f"d{of}_ddensity"][at] * ddensity
            )
    return predicted, partials


def prior_factor(top, uncertainty, smoothing_length) -> np.ndarray:
    """F with F Fᵀ the covariance of the start model's errors in ln Vs. From the
    eigenvectors, as layers may be too alike for a Cholesky factor."""
    z = np.append((top[1:] + top[:-1]) / 2.0, top[-1])
    correlation = np.exp(-np.abs(z[:, None] - z) / smoothing_length)
    values, vectors = np.linalg.eigh(correlation)
    return uncertainty[:, None] * vectors * np.sqrt(np.maximum(values, 0.0))


def invert(layers, data, factor, rule, spherical, max_iterations) -> SimpleNamespace:
    """
    The Vs that minimises the squared weighted residuals plus the squared
    change of ln Vs from the start model ``layers`` in its own uncertainties.

    ln Vs is ``ln(start) + factor @ x`` with x of unit variance. Levenberg and
    Marquardt's damping and ``scale`` shape the path only: data at full weight
    from the start often lead a poor start model to a wrong minimum.
    """
    top, vp, start, density = layers
    ratio = np.stack([vp, density]) / brocher(start)[:2]

    def trial(x):
        vs = start * np.exp(factor @ x)
        if rule == "fixed":
            properties = np.stack([vp, density, 0.0 * vs, 0.0 * vs])
        else:
            properties = brocher(vs) * np.concatenate([ratio, ratio])
        predicted, partials = predict(top, vs, properties, data, spherical)
        residual = (data["velocity"] - predicted) / data["uncertainty"]
        partials *= vs / data["uncertainty"][:, None]
        return SimpleNamespace(
            x=x, vs=vs, vp=properties[0], density=properties[1],
            predicted=predicted, residual=residual, partials=partials,
        )  # fmt: skip

    now, damping, iterations = trial(np.zeros(len(top))), 0.0, 0
    if np.isnan(now.residual).all():
        raise ValueError("curves: the start model has none of the modes")
    scale, falls = max(1.0, np.sqrt(np.nanmean(now.residual**2))), []
    while True:
        # data of modes that the model lacks wait until it has them
        used = np.isfinite(now.residual)
        a, r = now.partials[used] @ factor / scale, now.residual[used] / scale
        values, vectors = np.linalg.eigh(a.T @ a)
        values = 1.0 + np.maximum(values, 0.0)
        gradient = vectors.T @ (a.T @ r - now.x)
        left = np.sum(gradient**2 / values)
        stalled = len(falls) == 10 and sum(falls) < STALLED and left < NEAR
        now.converged = scale == 1.0 and (left < TOLERANCE or stalled)
        now.iterations = iterations
        if now.converged or iterations == max_iterations:
            break
        if left < TOLERANCE:
            scale = 1.0
            continue
        decrease = np.nan
        while not decrease > 0 and damping < 1e18:
            step = gradient / (values + damping)
            # refused: no such model (Vs above Vp), or NaN where a mode is lost
            with suppress(ValueError):
                new = trial(now.x + vectors @ step)
                rest = new.residual[used] / scale
                decrease = r @ r + now.x @ now.x - rest @ rest - new.x @ new.x
            if not decrease > 0:
                damping = max(4.0 * damping, 1.0)
        if not decrease > 0:
            break
        gain = decrease / (2.0 * gradient @ step - step**2 @ values)
        if gain > 0.5:
            damping = 0.0 if gain > 0.75 and damping <= 1.0 else damping / 4.0
        falls = [*falls[-9:], decrease] if scale == 1.0 else []
        now, iterations, scale = new, iterations + 1, max(1.0, scale / 2.0)
    g = now.partials[used]
    precision = np.eye(len(top)) + factor.T @ g.T @ g @ factor
    covariance = factor @ np.linalg.solve(precision, factor.T)
    now.uncertainty = now.vs * np.sqrt(np.maximum(np.diag(covariance), 0.0))
    now.resolution = covariance @ g.T @ g
    return now
