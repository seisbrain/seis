"""
Exact motion of a uniform half-space from a line source, for the tests of
`seis.synthetic`: Garvin's (an explosion) and Lamb's problem (a force) for P-SV
waves, and SH waves.

`half_space()` sums plane waves over wavenumber at complex frequencies;
`garvin()` is the closed form of one case, found by Cagniard's path (Garvin,
1956), with which the tests check the sum. `sh_half_space()` is the wave of a
line and its mirror image, and so is `fluid_half_space()`. Velocities may
depend on the frequency, as those of `constant_q()` do.

Here ``x`` is horizontal, depths are below the free surface, and the motion is
given along x and up.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "constant_q",
    "fluid_half_space",
    "garvin",
    "half_space",
    "ricker",
    "sh_cylinder",
    "sh_half_space",
]

#: The error of an integral over the size of what it adds up.
_CLOSE = 1e-10

#: What arrives after the end of the series, and would wrap around to its
#: start, is this small a part of itself.
_WRAP = 1e-9


def ricker(times, frequency: float) -> np.ndarray:
    """A Ricker wavelet with its peak of 1 at time 0."""
    a = (np.pi * frequency * np.asarray(times)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def constant_q(velocity: float, q: float, frequency: float):
    """
    A velocity with the same quality factor at every frequency
    (Kjartansson, 1979), as a function of the complex frequency s (1/s).

    Parameters
    ----------
    velocity : float
        The velocity (m/s) of which the square, times the density, is the real
        part of the modulus at ``frequency``.
    q : float
        The quality factor: the real part of the modulus over its imaginary
        part.
    frequency : float
        Where ``velocity`` holds (Hz).
    """
    power = np.arctan(1 / q) / np.pi

    def speed(s):
        ratio = s / (2 * np.pi * frequency)
        return velocity * ratio**power / np.sqrt(np.cos(np.pi * power))

    return speed


def _transform(series: np.ndarray, step: float):
    """The complex frequencies of the sum (s), the spectrum of a series at
    them, and what turns a spectrum back into a series."""
    n = 1 << int(np.ceil(np.log2(4 * len(series))))
    damping = -np.log(_WRAP) / (n * step)
    grow = np.exp(damping * np.arange(len(series)) * step)
    s = damping + 2j * np.pi * np.fft.rfftfreq(n, step)

    def back(spectrum):
        return np.fft.irfft(spectrum, n)[..., : len(series)] * grow

    return s, np.fft.rfft(series / grow, n), back


def _plane_waves(k, s, h, z, vp, vs, density, explosion):
    """Motion at depth ``z`` along x (over i) and down of a unit source at
    depth ``h``, for each wavenumber."""
    nu, eta = np.sqrt(k**2 + (s / vp) ** 2), np.sqrt(k**2 + (s / vs) ** 2)
    both = k**2 + eta**2
    d, side = abs(z - h), np.sign(z - h)
    # potentials of the waves that reach the surface, and the direct motion
    if explosion:
        phi = -1 / (density * vp**2) / (2 * nu)
        p_up, s_up = phi * np.exp(-nu * h), 0.0
        x = k * phi * np.exp(-nu * d)
        down = -side * nu * phi * np.exp(-nu * d)
    else:  # a force down
        scale = 1 / (density * s**2)
        p_up = 0.5 * scale * np.exp(-nu * h)
        s_up = 0.5 * scale * k / eta * np.exp(-eta * h)
        p, sv = np.exp(-nu * d), np.exp(-eta * d)
        x = 0.5 * scale * k * side * (sv - p)
        down = 0.5 * scale * (nu * p - k**2 / eta * sv)
    # what the surface without traction sends back
    a, b = -2 * k * nu, 2 * k * eta
    right_x, right_z = both * s_up + a * p_up, b * s_up - both * p_up
    det = a * b + both**2
    p_down = (right_x * b + both * right_z) / det
    s_down = (a * right_z - both * right_x) / det
    p, sv = np.exp(-nu * z), np.exp(-eta * z)
    return (
        x + k * p_down * p + eta * s_down * sv,
        down - nu * p_down * p - k * s_down * sv,
    )


def half_space(
    x,
    source_depth: float,
    receiver_depth: float,
    *,
    velocity_p,
    velocity_s,
    density: float,
    series,
    step: float,
    explosion: bool,
    point: bool = False,
    frequency_max: float,
) -> dict[str, np.ndarray]:
    """
    Displacement of a half-space from a line source: an explosion of 1 N·m or
    an upward force of 1 N for each m, times ``series``.

    Parameters
    ----------
    x : array_like
        Distances of the receivers along the section (m).
    source_depth, receiver_depth : float
        Depths (m), not the same.
    velocity_p, velocity_s : float or callable
        Velocities (m/s), or functions of the complex frequency s (1/s).
    density : float
        Density (kg/m³).
    series : array_like
        The source time function from the first sample on.
    step : float
        Time between samples (s).
    explosion : bool
        An explosion, else an upward force.
    point : bool, default False
        One point instead of a line (N·m or N); ``x`` is then the distance
        from it, and there is no ``strain``.
    frequency_max : float
        Frequencies (Hz) above it are left out.

    Returns
    -------
    dict of numpy.ndarray
        ``x`` and ``up`` (m), and ``strain``, the derivative of ``x`` along
        x, each ``(receiver, time)``.
    """
    from scipy.special import j0, j1

    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    s, spectrum, back = _transform(np.asarray(series, dtype=np.float64), step)
    end = 2 * np.pi / (s[1] - s[0]).imag
    speed = [v if callable(v) else (lambda _, v=v: v) for v in (velocity_p, velocity_s)]
    fast, slow = abs(speed[0](s[-1])), abs(speed[1](s[1]))
    # a sum over wavenumber repeats the source at this distance
    dk = np.pi / (fast * end + np.abs(x).max())
    out = {name: np.zeros((len(x), len(s)), complex) for name in ("x", "up", "strain")}
    gaps = [source_depth + receiver_depth, abs(source_depth - receiver_depth)]
    for n in np.flatnonzero(s.imag <= 2 * np.pi * frequency_max):
        top = s[n].imag / slow * 1.05 + 32 / min(gaps)
        k = (np.arange(int(top / dk) + 1) + 0.5) * dk
        args = (source_depth, receiver_depth, *(v(s[n]) for v in speed), density)
        ux, down = _plane_waves(k, s[n], *args, explosion)
        kx = np.outer(x, k)
        if point:
            f = dk / (2 * np.pi)
            # the sum of midpoints lacks dk²/24 of the slope at 0
            ends = _plane_waves(np.array([1e-9]), s[n], *args, explosion)[1][0]
            out["x"][:, n] = -f * (j1(kx) @ (k * ux))
            out["up"][:, n] = -f * (j0(kx) @ (k * down) - dk / 24 * ends)
        else:
            f = dk / np.pi
            out["x"][:, n] = -f * (np.sin(kx) @ ux)
            out["up"][:, n] = -f * (np.cos(kx) @ down)
            out["strain"][:, n] = -f * (np.cos(kx) @ (k * ux))
    if point:
        del out["strain"]
    sign = 1 if explosion else -1
    return {name: back(sign * u * spectrum) for name, u in out.items()}


def garvin(
    times,
    x: float,
    source_depth: float,
    *,
    velocity_p,
    velocity_s,
    density,
    frequency,
) -> dict[str, np.ndarray]:
    """
    Displacement of the surface of a half-space from an explosion of 1 N·m
    for each m of a line, times a Ricker wavelet with its peak at time 0.

    Parameters
    ----------
    times : array_like
        Times (s).
    x : float
        Distance of the receiver along the section (m).
    source_depth : float
        Depth of the line (m).
    velocity_p, velocity_s : float
        Velocities (m/s).
    density : float
        Density (kg/m³).
    frequency : float
        The wavelet's frequency (Hz).

    Returns
    -------
    dict of numpy.ndarray
        ``x`` and ``up`` (m) at the times.

    Raises
    ------
    ArithmeticError
        If an integral does not converge.
    """
    from scipy.integrate import quad_vec
    from scipy.optimize import brentq

    a, b, h = 1 / velocity_p, 1 / velocity_s, source_depth
    r = np.hypot(x, h)
    scale = 1 / (density * velocity_p**2) / (4 * np.pi * velocity_s**2)
    c = (np.pi * frequency) ** 2

    def motion(at, t):
        """What each place on Cagniard's path adds to the motion at ``t``."""
        p = a * (x * np.cosh(at) + 1j * h * np.sinh(at)) / r
        dp = a * (x * np.sinh(at) + 1j * h * np.cosh(at)) / r
        qa, qb = np.sqrt(a**2 - p**2), np.sqrt(b**2 - p**2)
        q = b**2 - 2 * p**2
        rayleigh = q**2 + 4 * p**2 * qa * qb
        late = t - r * a * np.cosh(at)
        rate = (4 * c**2 * late**3 - 6 * c * late) * np.exp(-c * late**2)
        both = np.array([4 * p * qb, 2 * q]) / rayleigh * dp
        return 2 * scale * rate * np.imag(both)

    # Under a shallow source the path passes close to the slowness of the S and
    # of the Rayleigh wave, near which the motion changes quickly.
    def surface(p):
        q = 4 * p**2 * np.sqrt((p**2 - a**2) * (p**2 - b**2))
        return (b**2 - 2 * p**2) ** 2 - q

    near = [b, brentq(surface, b, 2 * b)]
    close = [np.arccosh(p * r / (a * x)) for p in near if x > 0]
    out = np.zeros((2, len(times)))
    for n, t in enumerate(times):
        # the times at which the source still changes, on Cagniard's path
        low, high = max(r * a, t - 2.5 / frequency), t + 2.5 / frequency
        if high <= low:
            continue
        low, high = np.arccosh(low / (r * a)), np.arccosh(high / (r * a))
        # (the error is measured against the parts that add up)
        size = np.abs(motion(np.linspace(low, high, 201), t)).mean() * (high - low)
        out[:, n], error, info = quad_vec(
            motion, low, high, args=(t,), epsrel=0.0, epsabs=_CLOSE * size, norm="max",
            points=[p for p in close if low < p < high], full_output=True,
        )  # fmt: skip
        if not info.success:
            raise ArithmeticError(
                f"garvin: the integral at {t:g} s has an error of {error:g} m"
            )
    return dict(zip(("x", "up"), out, strict=True))


def sh_half_space(
    x,
    source_depth: float,
    receiver_depth: float,
    *,
    velocity_s,
    density,
    series,
    step,
) -> np.ndarray:
    """
    Displacement across the section, ``(receiver, time)``, of a half-space
    from a line force across it of 1 N for each m, times ``series``.

    Parameters
    ----------
    x : array_like
        Distances of the receivers along the section (m).
    source_depth, receiver_depth : float
        Depths (m).
    velocity_s : float or callable
        S velocity (m/s), or a function of the complex frequency s (1/s).
    density : float
        Density (kg/m³).
    series : array_like
        The source time function from the first sample on.
    step : float
        Time between samples (s).
    """
    from scipy.special import kv

    s, spectrum, back = _transform(np.asarray(series, dtype=np.float64), step)
    v = velocity_s(s) if callable(velocity_s) else velocity_s
    out = 0.0
    for h in (source_depth, -source_depth):
        r = np.hypot(np.atleast_1d(x), receiver_depth - h)[:, None]
        out = out + kv(0, s * r / v) / (2 * np.pi * density * v**2)
    return back(out * spectrum)


def fluid_half_space(
    x, source_depth: float, receiver_depth: float, *, velocity_p, series, step
) -> np.ndarray:
    """
    Pressure (Pa), ``(receiver, time)``, in a fluid half-space from an
    explosion of 1 N·m for each m of a line, times ``series``. The surface has
    no pressure.

    Parameters
    ----------
    x : array_like
        Distances of the receivers along the section (m).
    source_depth, receiver_depth : float
        Depths (m).
    velocity_p : float
        P velocity (m/s).
    series : array_like
        The source time function from the first sample on.
    step : float
        Time between samples (s).
    """
    from scipy.special import kv

    s, spectrum, back = _transform(np.asarray(series, dtype=np.float64), step)
    k = s / velocity_p
    out = 0.0
    for h, sign in ((source_depth, 1), (-source_depth, -1)):
        r = np.hypot(np.atleast_1d(x), receiver_depth - h)[:, None]
        out = out + sign * kv(0, s * r / velocity_p) * k**2 / (2 * np.pi)
    return back(out * spectrum)


def sh_cylinder(
    source, receivers, radius: float, *, velocity_s, density, series, step,
    inside=None, frequency_max: float,
) -> np.ndarray:  # fmt: skip
    """
    Displacement across the section, ``(receiver, time)``, from a line force
    of 1 N for each m beside a cylinder in a whole space, all across the
    section, with its middle at (0, 0).

    Parameters
    ----------
    source : (float, float)
        Where the line is (m), outside the cylinder.
    receivers : array_like
        Rows of x and z (m), outside the cylinder.
    radius : float
        Radius of the cylinder (m).
    velocity_s, density : float
        S velocity (m/s) and density (kg/m³) of the space.
    series : array_like
        The source time function from the first sample on.
    step : float
        Time between samples (s).
    inside : (float, float), optional
        S velocity and density of the cylinder; a cavity if None.
    frequency_max : float
        Frequencies (Hz) above it are left out.
    """
    from scipy.special import iv, ivp, kv, kvp

    s, spectrum, back = _transform(np.asarray(series, dtype=np.float64), step)
    use = s.imag <= 2 * np.pi * frequency_max
    k = (s[use] / velocity_s)[:, None]
    receivers = np.atleast_2d(np.asarray(receivers, dtype=np.float64))
    far, r = np.hypot(*source), np.hypot(*receivers.T)
    turn = np.arctan2(receivers[:, 1], receivers[:, 0]) - np.arctan2(*source[::-1])
    n = np.arange(int(1.5 * np.abs(k).max() * radius) + 12)
    mu = density * velocity_s**2
    top, bottom = -ivp(n, k * radius), kvp(n, k * radius)
    if inside is not None:
        # displacement and traction are the same on both sides
        k1, mu1 = k * velocity_s / inside[0], inside[1] * inside[0] ** 2
        i, slope = iv(n, k1 * radius), mu1 * k1 / (mu * k) * ivp(n, k1 * radius)
        top = slope * iv(n, k * radius) + top * i
        bottom = bottom * i - slope * kv(n, k * radius)
    parts = np.where(n > 0, 2, 1) * top / bottom * kv(n, k * far)
    out = np.zeros((len(r), len(s)), complex)
    for m, point in enumerate(receivers):
        direct = kv(0, k[:, 0] * np.hypot(*(point - source)))
        around = np.sum(parts * kv(n, k * r[m]) * np.cos(n * turn[m]), axis=1)
        out[m, use] = (direct + around) / (2 * np.pi * mu)
    return back(out * spectrum)
