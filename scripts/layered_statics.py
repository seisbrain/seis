"""Static displacement above a buried source in layers, to many digits.

The reference values of ``crates/seis-hspec96/tests/soft_layer.rs``, which need
wavenumber kernels far more precise than double precision gives. It integrates
the motion-stress equations of P-SV waves (Aki and Richards, 2002, section 7.2)
with plain propagator matrices in 250 digits, so nothing is scaled or
approximated, at a frequency so low that the response is the static one.

Run with ``uv run --with mpmath --with numpy --with scipy scripts/layered_statics.py``
(some minutes). Its first line checks a half-space against the closed form of
an explosion (Mogi, 1958).
"""

from itertools import pairwise

import numpy as np
from mpmath import exp, expm, eye, lu_solve, matrix, mp, mpc, mpf, sqrt
from scipy.special import jv

mp.dps = 250
OMEGA = mpc("1e-6", "-1e-6")
NODES = 16

# thickness (km), vp, vs (km/s), density (g/cm3); the last is a half-space
HALF_SPACE = [("0", "6", "3.464", "2.7")]
CRUST = [("2", "4.5", "2.6", "2.4"), ("0", "5.8", "3.35", "2.65")]
SOFT_LAYER = [("0.03", "1.5", "0.25", "1.9"), ("0", "8", "4.5", "3.3")]


def system(k, vp, vs, rho):
    """The matrix of d/dz of (u_r, u_z, shear, normal traction)."""
    mu, p = rho * vs**2, rho * vp**2
    lam, inertia = p - 2 * mu, OMEGA**2 * rho
    return matrix(
        [
            [0, k, 1 / mu, 0],
            [-k * lam / p, 0, 0, 1 / p],
            [4 * k**2 * mu * (lam + mu) / p - inertia, 0, 0, k * lam / p],
            [0, -inertia, -k, 0],
        ]
    )


def motion(layers, k, depth, receiver):
    """(u_r, u_z) at ``receiver`` of a vertical and of a horizontal unit force."""
    above, below, to_receiver = eye(4), eye(4), eye(4)
    top = mpf(0)
    for d, vp, vs, rho in layers[:-1]:
        bottom = top + d
        a = system(k, vp, vs, rho)
        above = expm(a * max(min(bottom, depth) - top, 0)) * above
        below = expm(a * max(bottom - max(top, depth), 0)) * below
        to_receiver = expm(a * max(min(bottom, receiver) - top, 0)) * to_receiver
        top = bottom
    _, vp, vs, rho = layers[-1]
    base = system(k, vp, vs, rho)
    if depth > top:
        above = expm(base * (depth - top)) * above
    if receiver > top:
        to_receiver = expm(base * (receiver - top)) * to_receiver
    # no upgoing wave comes from below: two decaying solutions remain
    decaying = []
    for v in (vp, vs):
        a = base + sqrt(k**2 - (OMEGA / v) ** 2) * eye(4)
        x = lu_solve(a[:3, 1:], -a[:3, 0])
        decaying.append([mpf(1), *x])
    whole = below * above
    lhs = matrix(4, 4)
    for i in range(4):
        lhs[i, 0], lhs[i, 1] = whole[i, 0], whole[i, 1]
        lhs[i, 2], lhs[i, 3] = -decaying[0][i], -decaying[1][i]
    out = []
    for column in (3, 2):
        x = lu_solve(lhs, -below[:, column])
        u = to_receiver[:2, :2] * x[:2]
        out.append((u[0], u[1]))
    return out


def kernels(layers, k, depth, receiver):
    """Kernels of ZEX, REX, ZDD and RDD, times exp(k (depth - receiver))."""
    step = mpf(10) ** -70
    v0, h0 = motion(layers, k, depth, receiver)
    v1, _ = motion(layers, k, depth + step, receiver)
    out = []
    for factor, sign in ((1, 1), (2, -1)):
        for i in (1, 0):
            slope = factor * (v1[i] - v0[i]) / step
            out.append(
                complex((slope + sign * k * h0[i]) * exp(k * (depth - receiver))).real
            )
    return out


def displacement(layers, depth, r, receiver=0.0):
    """ZEX, REX, ZDD and RDD (m per N m, z up) at ``r`` km, above the source."""
    height = depth - receiver
    layers = [tuple(map(mpf, row)) for row in layers]
    x = np.cos(np.pi * (np.arange(NODES) + 0.5) / NODES)
    gx, gw = np.polynomial.legendre.leggauss(12)
    edges = np.r_[0, np.geomspace(1e-3, 60 / height, 45)]
    total = np.zeros(4)
    for a, b in pairwise(edges):
        nodes = 0.5 * (a + b) + 0.5 * (b - a) * x
        depths = mpf(str(depth)), mpf(str(receiver))
        values = [kernels(layers, mpf(float(k)), *depths) for k in nodes]
        fit = np.polynomial.chebyshev.chebfit(x, values, NODES - 1)
        cells = np.linspace(-1, 1, 1 + max(1, int(np.ceil((b - a) * r / 3))))
        half = 0.5 * (cells[1] - cells[0])
        t = (0.5 * (cells[1:] + cells[:-1])[:, None] + half * gx).ravel()
        k = 0.5 * (a + b) + 0.5 * (b - a) * t
        weight = np.tile(gw, len(cells) - 1) * half * 0.5 * (b - a)
        weight = weight * k * np.exp(-k * height) / (2 * np.pi)
        smooth = np.polynomial.chebyshev.chebval(t, fit)
        for i, order in enumerate((0, 1, 0, 1)):
            total[i] += (smooth[i] * jv(order, k * r) * weight).sum()
    return total * 1e-15 * np.array([1, -1, 1, -1])


if __name__ == "__main__":
    mogi = 0.75 / np.pi / 97.2 * 0.1 / np.hypot(2, 0.1) ** 3 * 1e-15
    nu = (36 - 2 * 3.464**2) / (2 * (36 - 3.464**2))
    mogi *= (1 - nu) / 0.75
    print("half-space ZEX over Mogi:", displacement(HALF_SPACE, 0.1, 2.0)[0] / mogi)
    for depth, r in (
        (0.031, 2.0),
        (0.031, 5.0),
        (0.03, 0.05),
        (0.03, 0.25),
        (0.005, 0.5),
        (0.005, 2.0),
    ):
        values = displacement(SOFT_LAYER, depth, r)
        print(f"soft layer, {depth} km deep, {r} km:", values)
    for depth, receiver, r in ((0.2, 0.1, 0.1), (0.2, 0.1, 0.5), (0.005, 0.0, 0.5)):
        values = displacement(HALF_SPACE, depth, r, receiver)
        print(f"half-space, {depth} to {receiver} km deep, {r} km:", values)
    for r in (2.0, 5.0):
        print(f"crust, 2 km deep, {r} km:", displacement(CRUST, 2.0, r))
