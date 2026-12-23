"""Sources, receivers and the runs."""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._patch._convert import recorded
from seis._seis import specfem2d as _specfem2d
from seis.core._checks import positive, require_columns
from seis.core._params import Defaults
from seis.core.times import from_seconds
from seis.simulate.specfem2d._mesh import Mesh, frozen, is_sh

_log = logging.getLogger("seis.simulate")

DEFAULTS = Defaults(
    {
        "elements_per_wavelength": 1.5,
        "waves": "P-SV",
        "absorbing": ("left", "right", "bottom"),
        "azimuth": 90.0,
        "time": "1970-01-01",
        "max_memory": 4 * 2**30,
        "max_element_steps": 2e10,
        "channel_prefix": "XX",
    }
)
"""
Default values of the keyword parameters of `mesh()` and `simulate()` left ``None``
(read-only; ``dict(DEFAULTS)`` is a mutable copy). The defaults that depend on
the mesh are not in it: `simulate()` describes them.
"""

LIMITS = Defaults(dict(_specfem2d.LIMITS))
"""
Largest sizes of a run (read-only): ``max_elements`` of a mesh,
``max_channels`` of a cable, ``max_sources``, ``max_steps`` and ``max_values``
of an output or of all source time functions. `simulate()` stops earlier, at
its ``max_memory`` and ``max_element_steps``.
"""

#: The edges of a section, as the binding orders them.
EDGES = ("left", "right", "bottom", "top")

#: The largest time step over the shortest time a P wave takes between two
#: points of an element.
COURANT = 0.3

#: Units of the quantities at receivers and of those along a cable.
MOTION = {
    "displacement": "m",
    "velocity": "m/s",
    "acceleration": "m/s^2",
    "pressure": "Pa",
}
STRAIN = {"strain": "m/m", "strain_rate": "1/s"}

#: What is asked of the solver for each of `STRAIN`.
_OF_STRAIN = {"strain": "displacement", "strain_rate": "velocity"}

#: How long before its time a source begins, in periods of its frequency.
LEAD = 1.5

#: The highest frequency of a source over its ``frequency``.
BAND = 2.5

#: The most of its largest part a source's spectrum (of its rate) may have
#: above the highest frequency of the mesh. (The three pulses at a frequency of
#: 1 / `BAND` of the highest have 0.08 or less.)
LEAKAGE = 0.1

#: The most of its largest value a function may have when the run begins.
JUMP = 0.01

#: How far beyond the end of the run a function is looked at, in periods of the
#: highest frequency.
TAIL = LEAD * 2 * BAND

#: The quality factors hold from the middle frequency, which is the mesh's
#: highest over `BAND`, over this number to it times this number.
SPREAD = 10.0


def _ricker(t, f):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _gaussian(t, f):
    return np.exp(-((np.pi * f * t) ** 2))


def _step(t, f):
    from scipy.special import erf

    return 0.5 * (1 + erf(np.pi * f * t))


_PULSES = {"ricker": _ricker, "gaussian": _gaussian, "step": _step}


@dataclasses.dataclass(frozen=True, eq=False)
class Source:
    """
    A line source across a section, made by `source()`.

    Parameters
    ----------
    x : float
        Where it is along the section (m).
    depth : float
        Its depth (m below sea level).
    force : numpy.ndarray or None
        Force east, north and up (N per m of the line).
    moment_tensor : numpy.ndarray or None
        ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` (N·m per m of the line).
    source_time_function : str or callable
        ``"ricker"``, ``"gaussian"``, ``"step"`` or a function of time (s).
    frequency : float or None
        The frequency (Hz) of a named source time function.
    delay : float
        Time (s) at which the source time function has its time 0.
    """

    x: float
    depth: float
    force: np.ndarray | None
    moment_tensor: np.ndarray | None
    source_time_function: str | Callable[[np.ndarray], np.ndarray]
    frequency: float | None
    delay: float


def source(
    x: float,
    depth: float,
    *,
    force=None,
    moment_tensor=None,
    source_time_function: str | Callable[[np.ndarray], np.ndarray] = "ricker",
    frequency: float | None = None,
    delay: float = 0.0,
) -> Source:
    """
    A source in a section: a line across it, that pushes all along.

    Parameters
    ----------
    x : float
        Where it is along the section (m).
    depth : float
        Its depth (m below sea level). On an uneven surface,
        ``mesh.surface(x)`` is the depth of the ground.
    force : sequence of 3 floats, optional
        Force east, north and up, in N for each m of the line.
    moment_tensor : sequence of 6 floats, optional
        ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` with r up, t south, p east,
        in N·m for each m of the line. An explosion is
        ``(m, m, m, 0, 0, 0)``, the only source there can be in a fluid.
    source_time_function : str or callable, default "ricker"
        What the force or moment is multiplied with: ``"ricker"`` (a Ricker
        wavelet), ``"gaussian"`` (a bell), both with their peak of 1 at time
        0, ``"step"`` (a smooth rise from 0 to 1, as the moment of an
        earthquake), or a function that takes an array of times (s) and
        returns its values. Such a function must be 0 (1 % of its largest
        value at most) up to ``3.75 / max_frequency`` before its time 0,
        where the run may begin; shift one that starts earlier and give the
        shift as a negative ``delay``. To check its spectrum, it is called
        for times up to ``7.5 / max_frequency`` after the end of the run.
    frequency : float, optional
        The frequency (Hz) of a named source time function: the peak of the
        Ricker wavelet's spectrum. The spectra of all three fall as
        ``exp(-(f / frequency)**2)``. If None, the mesh's highest frequency
        over 2.5, the most it allows.
    delay : float, default 0.0
        Time (s) of the source time function's time 0.

    Returns
    -------
    Source
        The source, for `simulate()`.

    Raises
    ------
    ValueError
        Unless exactly one of ``force`` and ``moment_tensor`` is given, or for
        numbers that are not finite.

    Examples
    --------
    ```python
    import seis.simulate.specfem2d as sf2

    shot = sf2.source(500.0, 10.0, moment_tensor=[1e9, 1e9, 1e9, 0, 0, 0])
    weight = sf2.source(500.0, 0.0, force=[0.0, 0.0, -1e4], frequency=20.0)
    ```
    """
    if (force is None) == (moment_tensor is None):
        raise ValueError("give a force or a moment_tensor, and not both")
    given = {"x": float(x), "depth": float(depth), "delay": float(delay)}
    for name, value in given.items():
        if not math.isfinite(value):
            raise ValueError(f"{name}: must be finite, got {value}")
    vectors = {}
    for name, value, n in (("force", force, 3), ("moment_tensor", moment_tensor, 6)):
        if value is not None:
            value = frozen(value, np.float64)
            if value.shape != (n,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name}: must be {n} finite numbers, got {value}")
        vectors[name] = value
    named = isinstance(source_time_function, str)
    if isinstance(source_time_function, str) and source_time_function not in _PULSES:
        raise ValueError(
            f"source_time_function: must be {', '.join(_PULSES)} or a function, "
            f"got {source_time_function!r}"
        )
    if not named and not callable(source_time_function):
        raise ValueError("source_time_function: must be a name or a function")
    if frequency is not None:
        if not named:
            raise ValueError("frequency: a function of time has none of its own")
        frequency = positive("frequency", frequency)
    return Source(
        x=given["x"],
        depth=given["depth"],
        delay=given["delay"],
        force=vectors["force"],
        moment_tensor=vectors["moment_tensor"],
        source_time_function=source_time_function,
        frequency=frequency,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class Cable:
    """
    A fibre in a section, made by `cable()`.

    Parameters
    ----------
    x, depth : numpy.ndarray
        The points the fibre runs through (m, and m below sea level).
    spacing : float
        Distance between channels along the fibre (m).
    gauge_length : float
        Length (m) over which a channel takes the mean of the strain.
    """

    x: np.ndarray
    depth: np.ndarray
    spacing: float
    gauge_length: float

    @property
    def distance(self) -> np.ndarray:
        """Where the channels are along the fibre (m from its first point):
        the middles of all gauges that fit on it."""
        length = self._along()[-1]
        n = math.floor((length - self.gauge_length) / self.spacing * (1 + 1e-12)) + 1
        return 0.5 * self.gauge_length + self.spacing * np.arange(n)

    def _along(self) -> np.ndarray:
        steps = np.hypot(np.diff(self.x), np.diff(self.depth))
        return np.append(0.0, np.cumsum(steps))

    def positions(self, distance) -> tuple[np.ndarray, np.ndarray]:
        """
        Where points along the fibre are.

        Parameters
        ----------
        distance : array_like
            Distances from the first point along the fibre (m).

        Returns
        -------
        tuple of numpy.ndarray
            Their ``x`` (m) and ``depth`` (m below sea level).
        """
        s = self._along()
        return np.interp(distance, s, self.x), np.interp(distance, s, self.depth)

    def _terms(self) -> tuple[np.ndarray, np.ndarray]:
        """The rows of motion that add up to each channel's strain: the length
        each straight piece of the gauge gains, over the gauge length."""
        s, middle = self._along(), self.distance
        low = middle - self.gauge_length / 2
        high = np.minimum(middle + self.gauge_length / 2, s[-1])
        # the bends between the two ends of a gauge cut it into pieces
        first = np.searchsorted(s, low, "right")
        n = np.searchsorted(s, high, "left") - first + 1
        ends = np.append(0, np.cumsum(n))
        gauge = np.repeat(np.arange(len(middle)), n)
        k = np.arange(ends[-1]) - ends[gauge]
        after = first[gauge] + k
        start = np.where(k == 0, low[gauge], s[after - 1])
        stop = np.where(k == n[gauge] - 1, high[gauge], s[after])
        # (of a piece between two bends, not of the piece's own ends, which
        # may be the same number)
        way = np.array([np.diff(self.x), -np.diff(self.depth)]) / np.diff(s)
        way = way[:, after - 1] / self.gauge_length
        rows = np.zeros((2 * len(k), 5))
        for row, at, sign in ((rows[::2], start, -1), (rows[1::2], stop, 1)):
            x, depth = self.positions(at)
            row[:, 0], row[:, 1] = x, -depth
            row[:, 2], row[:, 4] = sign * way
        return rows, 2 * ends.astype(np.int64)


def cable(x, depth, *, spacing: float, gauge_length: float) -> Cable:
    """
    A fibre-optic cable in a section, which records strain along itself.

    Parameters
    ----------
    x : sequence of float
        Where the points the fibre runs through are along the section (m).
        Between them it is straight.
    depth : sequence of float
        Their depths (m below sea level); one number if it is level.
    spacing : float
        Distance between channels along the fibre (m).
    gauge_length : float
        Length over which each channel takes the mean of the strain (m).

    Returns
    -------
    Cable
        The fibre, for `simulate()`.

    Raises
    ------
    ValueError
        For fewer than two points or two points in one place, a gauge
        length that is longer than the fibre, or more channels than
        ``LIMITS["max_channels"]``.

    Examples
    --------
    ```python
    import seis.simulate.specfem2d as sf2

    fibre = sf2.cable([200.0, 1800.0], 1.0, spacing=5.0, gauge_length=10.0)
    ```
    """
    x = frozen(x, np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    depth = frozen(np.broadcast_to(depth, x.shape) if depth.ndim == 0 else depth, float)
    if x.ndim != 1 or len(x) < 2 or depth.shape != x.shape:
        raise ValueError("x and depth: must be at least two points, equally many")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(depth))):
        raise ValueError("x and depth: must be finite")
    out = Cable(
        x, depth, positive("spacing", spacing), positive("gauge_length", gauge_length)
    )
    along = out._along()
    if np.any(np.diff(along) <= 0):
        raise ValueError("x and depth: two neighbouring points must not be the same")
    if out.gauge_length > along[-1]:
        raise ValueError(
            f"gauge_length: must be at most the length of the fibre "
            f"({along[-1]:g} m), got {out.gauge_length:g}"
        )
    channels = (along[-1] - out.gauge_length) / out.spacing
    if channels >= LIMITS["max_channels"]:
        raise ValueError(
            f"spacing: must make at most {LIMITS['max_channels']} channels, "
            f"got about {channels:.4g}"
        )
    return out


def _in_section(s: Source, azimuth: float) -> list[float]:
    """A source's row for the binding: force x, y, z and moment xx, zz, xz,
    xy, yz, with x towards ``azimuth``, z up and y 90° anticlockwise of x
    seen from above."""
    a = math.radians(azimuth)
    e, n = math.sin(a), math.cos(a)
    f_east, f_north, f_up = (0.0,) * 3 if s.force is None else s.force
    rr, tt, pp, rt, rp, tp = (0.0,) * 6 if s.moment_tensor is None else s.moment_tensor
    # east, north, up from r up, t south, p east
    en, ez, nz = -tp, rp, -rt
    return [
        s.x,
        -s.depth,
        e * f_east + n * f_north,
        -n * f_east + e * f_north,
        f_up,
        # (so that an explosion stays one, whatever the azimuth)
        tt + e * e * (pp - tt) + 2 * e * n * en,
        rr,
        e * ez + n * nz,
        e * n * (tt - pp) + (e * e - n * n) * en,
        -n * ez + e * nz,
    ]


@dataclasses.dataclass(frozen=True, eq=False)
class _Plan:
    """Everything a run needs that is not in the mesh."""

    sources: np.ndarray
    #: The time function of a source, by its index, checked.
    series: Callable[[int], np.ndarray]
    #: The sources with a function of the caller's.
    own: list[int]
    terms: np.ndarray
    offsets: np.ndarray
    solve: dict
    start: float
    rate: float
    samples: int
    #: The patch's dimension across time, its coordinates and attributes.
    dims: tuple[str, str]
    coords: dict
    attrs: dict
    needs: dict


def _station_terms(
    mesh, receivers: pd.DataFrame, sh: bool, prefix: str, pressure: bool
):
    """The rows of motion of a table of receivers, and what labels them."""
    require_columns(receivers, ["x"], "receivers")
    if "depth" not in receivers:
        receivers = receivers.assign(depth=mesh.surface(receivers["x"]))
    x, depth = (receivers[c].to_numpy(dtype=np.float64) for c in ("x", "depth"))
    n = len(x)
    if not n:
        raise ValueError("receivers: must have at least one row")
    for name, values in (("x", x), ("depth", depth)):
        if len(bad := np.flatnonzero(~np.isfinite(values))):
            raise ValueError(
                f"receivers[{bad[0]}].{name}: must be finite, got {values[bad[0]]}"
            )
    codes = {
        "network": [""] * n,
        "station": [f"R{k:04d}" for k in range(n)],
        "location": [""] * n,
    }
    for c in codes:
        if c in receivers:  # (a missing code is an empty one)
            text = receivers[c].astype(object).where(receivers[c].notna(), "")
            codes[c] = text.astype(str).tolist()
    named = pd.DataFrame(codes)
    if (again := named.duplicated().to_numpy()).any():
        row = int(np.argmax(again))
        raise ValueError(
            f"receivers[{row}]: an earlier row has the same codes "
            f"({'.'.join(named.iloc[row])}); give each receiver its own station or "
            "location"
        )
    if pressure:
        ways = {"H": (1, 0, 0)}
    else:
        ways = {"Y": (0, 1, 0)} if sh else {"Z": (0, 0, 1), "X": (1, 0, 0)}
    m = len(ways)
    terms = np.empty((n * m, 5))
    terms[:, 0], terms[:, 1] = np.repeat(x, m), np.repeat(-depth, m)
    terms[:, 2:] = np.tile(np.array(list(ways.values()), dtype=float), (n, 1))
    ids = [
        [*station, prefix + way]
        for station in zip(*codes.values(), strict=True)
        for way in ways
    ]
    coords = recorded(ids)
    coords |= {
        "x": ("seed_id", np.repeat(x, m)),
        "depth": ("seed_id", np.repeat(depth, m)),
    }
    return terms, np.arange(n * m + 1, dtype=np.int64), coords


def _frequency(k: int, s: Source, fmax: float) -> float:
    """The frequency that says how long before its time 0 a source begins."""
    f = fmax / BAND if s.frequency is None else s.frequency
    if f > fmax / BAND * (1 + 1e-9):
        raise ValueError(
            f"sources[{k}].frequency: must be at most the mesh's max_frequency / "
            f"{BAND} ({fmax / BAND:g} Hz), got {f:g}"
        )
    return f


def _series(k: int, s: Source, times: np.ndarray, step: float, fmax: float):
    """The time function of source ``k`` at the steps. One of the caller's is
    checked; the spectrum of a named one follows from its frequency."""
    function = s.source_time_function
    if isinstance(function, str):
        return _PULSES[function](times - s.delay, _frequency(k, s, fmax))
    # What the end of the run cuts off is no part of the function, so it is
    # followed for a while longer, and fades out there.
    more = math.ceil(TAIL / fmax / step)
    times = np.append(times, times[-1] + step * np.arange(1, more + 1))
    values = np.asarray(function(times - s.delay), dtype=np.float64)
    name = f"sources[{k}].source_time_function"
    if values.shape != times.shape or not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: must return a finite value for every time")
    peak = np.abs(values).max()
    if abs(values[0]) > JUMP * peak:
        raise ValueError(
            f"{name}: must be 0 when the run begins, at its time "
            f"{times[0] - s.delay:.4g} s, got {values[0]:.4g} (its largest is "
            f"{peak:.4g}); shift it to later times and give the shift as a negative "
            "delay"
        )
    rate = np.diff(values, prepend=0.0)
    rate[-more:] *= np.cos(0.5 * np.pi * np.arange(1, more + 1) / more) ** 2
    spectrum = np.abs(np.fft.rfft(rate))
    high = np.fft.rfftfreq(len(rate), step) > fmax
    if high.any() and spectrum[high].max() > LEAKAGE * spectrum.max():
        raise ValueError(
            f"{name}: its spectrum above the mesh's max_frequency ({fmax:g} Hz) must "
            f"be below {LEAKAGE:g} of its peak, got "
            f"{spectrum[high].max() / spectrum.max():.2g}; use a finer mesh or a "
            "smoother function"
        )
    return values[:-more]


def _inside(mesh: Mesh, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Whether each point is in an element."""
    points = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, -depth))
    return _specfem2d.inside(*mesh._arrays(), *points)


def _plan(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable,
    *,
    duration: float,
    quantity: str | None,
    waves: str | None,
    sampling_rate: float | None,
    absorbing: Sequence[str] | None,
    azimuth: float | None,
    reference_frequency: float | None,
    channel_prefix: str | None,
) -> _Plan:
    if not isinstance(mesh, Mesh):
        raise TypeError(f"mesh: must be a Mesh, from mesh(), got {type(mesh).__name__}")
    waves = DEFAULTS.value("waves", waves)
    sh = is_sh(waves)
    edges = DEFAULTS.value("absorbing", absorbing)
    if isinstance(edges, str) or not set(edges) <= set(EDGES):
        raise ValueError(f"absorbing: must be some of {EDGES}, got {edges!r}")
    azimuth = float(DEFAULTS.value("azimuth", azimuth))
    if not math.isfinite(azimuth):
        raise ValueError(f"azimuth: must be finite, got {azimuth}")
    prefix = DEFAULTS.value("channel_prefix", channel_prefix)
    if not isinstance(prefix, str) or len(prefix) != 2:
        raise ValueError(f"channel_prefix: must be 2 characters, got {prefix!r}")
    duration = positive("duration", duration)
    fmax = mesh.max_frequency
    middle = fmax / BAND
    reference = middle
    if reference_frequency is not None:
        reference = positive("reference_frequency", reference_frequency)
    if not middle / SPREAD <= reference <= middle * SPREAD:
        raise ValueError(
            "reference_frequency: must be where the quality factors hold, from "
            f"{middle / SPREAD:g} to {middle * SPREAD:g} Hz, got {reference:g}"
        )
    rate = 10 * fmax
    if sampling_rate is not None:
        rate = positive("sampling_rate", sampling_rate)
    if rate < 2 * fmax:
        raise ValueError(
            "sampling_rate: must be at least twice the mesh's max_frequency "
            f"({2 * fmax:g} Hz), got {rate:g}"
        )

    sources = [sources] if isinstance(sources, Source) else list(sources)
    if not sources or not all(isinstance(s, Source) for s in sources):
        raise ValueError("sources: must be one or more source()s of this package")
    rows = np.array([_in_section(s, azimuth) for s in sources])
    # each kind of wave has its own part of a source; what rounding leaves of
    # the other is nothing
    mine = [3, 8, 9] if sh else [2, 4, 5, 6, 7]
    small = 1e-12 * np.abs(rows[:, 2:]).max(axis=1)
    for k, row in enumerate(rows):
        if not np.any(np.abs(row[mine]) > small[k]):
            raise ValueError(f"sources[{k}]: makes no {waves} waves in this section")
    rows[:, [c for c in range(2, 10) if c not in mine]] = 0.0
    here = _inside(mesh, rows[:, 0], -rows[:, 1])
    if len(bad := np.flatnonzero(~here)):
        s = sources[bad[0]]
        raise ValueError(
            f"sources[{bad[0]}]: x = {s.x:.10g}, depth = {s.depth:.10g} m is not "
            "inside the mesh"
        )

    if isinstance(receivers, Cable):
        units, quantity = STRAIN, "strain_rate" if quantity is None else quantity
    elif isinstance(receivers, pd.DataFrame):
        units, quantity = MOTION, "velocity" if quantity is None else quantity
    else:
        raise TypeError(
            "receivers: must be a table with the columns x and depth, or a cable(), "
            f"got {type(receivers).__name__}"
        )
    if quantity not in units:
        raise ValueError(f"quantity: must be {', '.join(units)}, got {quantity!r}")
    if isinstance(receivers, Cable):
        if sh:
            raise ValueError("waves: SH waves do not stretch a cable in the section")
        terms, offsets = receivers._terms()
        if len(bad := np.flatnonzero(~_inside(mesh, terms[:, 0], -terms[:, 1]))):
            raise ValueError(
                f"receivers: the cable is not inside the mesh at "
                f"x = {terms[bad[0], 0]:.10g}, depth = {-terms[bad[0], 1]:.10g} m"
            )
        distance = receivers.distance
        x, depth = receivers.positions(distance)
        dims = ("distance", "time")
        coords = {
            "distance": distance,
            "x": ("distance", x),
            "depth": ("distance", depth),
        }
        attrs: dict[str, object] = {"gauge_length": receivers.gauge_length}
    else:
        pressure = quantity == "pressure"
        if sh and pressure:
            raise ValueError("quantity: SH waves have no pressure")
        terms, offsets, coords = _station_terms(mesh, receivers, sh, prefix, pressure)
        # (a row of terms for each channel)
        channels = len(terms) // len(receivers)
        x, depth = terms[::channels, 0], -terms[::channels, 1]
        if len(bad := np.flatnonzero(~_inside(mesh, x, depth))):
            raise ValueError(
                f"receivers[{bad[0]}]: x = {x[bad[0]]:.10g}, "
                f"depth = {depth[bad[0]]:.10g} m is not inside the mesh"
            )
        dims, attrs = ("seed_id", "time"), {}
    attrs |= {"data_type": quantity, "data_units": units[quantity]}

    # whole samples before time 0, for the first source to begin
    size = mesh.check(waves=waves)
    every = max(math.ceil(1 / (rate * COURANT * size["crossing_time"]) - 1e-9), 1)
    first = min(s.delay - LEAD / _frequency(k, s, fmax) for k, s in enumerate(sources))
    most = LIMITS["max_steps"]
    if not (expected := (duration + max(-first, 0.0)) * rate * every) < most:
        raise ValueError(
            f"duration: the run, from {first:.4g} s on, must take at most {most} "
            f"steps, got about {expected:.4g}"
        )
    before = max(math.ceil(-first * rate - 1e-9), 0)
    samples = before + math.floor(duration * rate + 1e-9) + 1
    steps = (samples - 1) * every + 1
    dt = 1 / (rate * every)
    traces = len(offsets) - 1
    return _Plan(
        sources=rows,
        series=lambda k: _series(
            k, sources[k], (np.arange(steps) - before * every) * dt, dt, fmax
        ),
        own=[k for k, s in enumerate(sources) if callable(s.source_time_function)],
        terms=terms,
        offsets=offsets,
        solve={
            "quantity": _OF_STRAIN.get(quantity, quantity),
            "sh": sh,
            "dt": dt,
            "every": every,
            "absorbing": [e in edges for e in EDGES],
            "band": [middle / SPREAD, middle * SPREAD, reference],
        },
        start=-before / rate,
        rate=rate,
        samples=samples,
        dims=dims,
        coords=coords,
        attrs=attrs,
        needs={
            "elements": size["elements"],
            "steps": steps,
            "time_step": dt,
            "traces": traces,
            "samples": samples,
            "memory": size["memory"] + 8 * (len(sources) * steps + traces * samples),
            "element_steps": size["elements"] * steps,
        },
    )


def requirements(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable,
    *,
    duration: float,
    quantity: str | None = None,
    waves: str | None = None,
    sampling_rate: float | None = None,
    absorbing: Sequence[str] | None = None,
    azimuth: float | None = None,
    reference_frequency: float | None = None,
) -> dict:
    """
    What a run of `simulate()` with the same arguments takes.

    Parameters
    ----------
    mesh : Mesh
        As `simulate()` takes it, like all that follow.
    sources : Source or sequence of Source
        The sources.
    receivers : pandas.DataFrame or Cable
        The receivers.
    duration : float
        End of the run (s).
    quantity, waves : str, optional
        What is recorded, and of which waves.
    sampling_rate : float, optional
        Samples per second of the output (Hz).
    absorbing : sequence of str, optional
        The edges that let waves out.
    azimuth : float, optional
        The direction of x (degrees clockwise from north).
    reference_frequency : float, optional
        Where the velocities hold (Hz).

    Returns
    -------
    dict
        ``elements``, ``steps``, ``time_step`` (s), ``traces`` and
        ``samples`` of the output, ``memory`` (bytes, about) and
        ``element_steps``, their product. A core does roughly four million
        element steps in a second.

    Raises
    ------
    TypeError, ValueError
        For arguments `simulate()` refuses. Its ``max_memory`` and
        ``max_element_steps`` do not hold here.
    """
    plan = _plan(
        mesh,
        sources,
        receivers,
        duration=duration,
        quantity=quantity,
        waves=waves,
        sampling_rate=sampling_rate,
        absorbing=absorbing,
        azimuth=azimuth,
        reference_frequency=reference_frequency,
        channel_prefix=None,
    )
    for k in plan.own:
        plan.series(k)
    return plan.needs


def simulate(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable,
    *,
    duration: float,
    quantity: str | None = None,
    waves: str | None = None,
    sampling_rate: float | None = None,
    absorbing: Sequence[str] | None = None,
    azimuth: float | None = None,
    reference_frequency: float | None = None,
    time=None,
    channel_prefix: str | None = None,
    max_memory: float | None = None,
    max_element_steps: float | None = None,
) -> Patch:
    """
    Simulate the waves of sources in a section and record them.

    Before it starts, it logs what the run takes (`requirements()`, logger
    ``seis.simulate``, level INFO).

    Parameters
    ----------
    mesh : Mesh
        The elements, from `mesh()`.
    sources : Source or sequence of Source
        From `source()`. The waves of all are added.
    receivers : pandas.DataFrame or Cable
        A row for each receiver, with its ``x`` (m) and ``depth`` (m below
        sea level; on the surface if there is no such column) and maybe the
        codes ``network``, ``station`` and ``location``, no two rows the same;
        or a `cable()`, which records strain.
    duration : float
        End of the record (s after time 0).
    quantity : str, optional
        At receivers ``"velocity"`` (m/s, the default), ``"displacement"``
        (m), ``"acceleration"`` (m/s²) or, in a fluid, ``"pressure"`` (Pa,
        positive where it is squeezed; channel ``H``); along a cable ``"strain_rate"``
        (1/s, the default) or ``"strain"``, positive where it gets longer.
    waves : str, default "P-SV"
        ``"P-SV"``: P and S waves that move in the section, channels ending
        in ``Z`` (up) and ``X`` (along the section). ``"SH"``: S waves that
        move across it, channel ``Y``, 90° anticlockwise of x seen from
        above. Each takes its own part of a source. A fluid carries no SH
        waves.
    sampling_rate : float, optional
        Samples per second (Hz); 10 times the mesh's highest frequency if
        None. The time step divides it. The record is not filtered: what is
        above half this rate folds back, which is little for the default.
    absorbing : sequence of str, default ("left", "right", "bottom")
        The edges that let waves out, of ``"left"``, ``"right"``,
        ``"bottom"`` and ``"top"``. The others are free surfaces. An
        absorbing edge still reflects a part of the waves that reach it at a
        slant.
    azimuth : float, default 90.0
        The direction of x (degrees clockwise from north), for the forces and
        moment tensors.
    reference_frequency : float, optional
        The frequency (Hz) at which waves have the velocities of a model with
        ``qp`` and ``qs``, as attenuation makes the high frequencies faster.
        The default is the mesh's highest frequency over 2.5, the usual peak
        of a source. The quality factors hold from a tenth of that to ten
        times it.
    time : datetime-like, default "1970-01-01"
        The time of the sources' time 0 (UTC): text or a `datetime64`.
    channel_prefix : str, default "XX"
        Band and instrument codes of the channels.
    max_memory : float, default 4294967296
        A run that takes more memory (bytes) is refused.
    max_element_steps : float, default 2e10
        A run with more elements times steps is refused.

    Returns
    -------
    seis.Patch
        ``(seed_id, time)`` for receivers, a channel for each component, or
        ``(distance, time)`` along a cable, with the coordinates ``x`` and
        ``depth``. It begins before time 0, as the source time functions do.

    Raises
    ------
    TypeError
        If ``mesh`` is not a `Mesh` or ``receivers`` not one of the two kinds.
    ValueError
        For a bad argument, a source or receiver outside the mesh, a source
        with too much above the mesh's highest frequency, or a run beyond
        ``max_memory``, ``max_element_steps`` or `LIMITS`.

    Notes
    -----
    The time step is at most 0.3 of the shortest time a P wave takes between
    two points of an element. The run begins ``1.5 / frequency`` before the
    time 0 of the first source, with ``max_frequency / 2.5`` as the frequency
    of a function of your own. A source on the boundary of two layers acts in
    the lower one. Results do not depend on the number of threads.

    Examples
    --------
    ```python
    import pandas as pd
    import seis.simulate.specfem2d as sf2
    from seis.core import velocity

    model = velocity.layered_model([0.0], [3000.0], [1700.0], density=[2300.0])
    section = sf2.section(model, x=(0.0, 2000.0), bottom=1000.0)
    mesh = sf2.mesh(section, max_frequency=20.0)
    shot = sf2.source(800.0, 20.0, moment_tensor=[1e9, 1e9, 1e9, 0, 0, 0])
    receivers = pd.DataFrame({"x": [1000.0, 1200.0], "depth": 0.0})
    patch = sf2.simulate(mesh, shot, receivers, duration=0.5)
    ```
    """
    plan = _plan(
        mesh,
        sources,
        receivers,
        duration=duration,
        quantity=quantity,
        waves=waves,
        sampling_rate=sampling_rate,
        absorbing=absorbing,
        azimuth=azimuth,
        reference_frequency=reference_frequency,
        channel_prefix=channel_prefix,
    )
    needs = plan.needs
    summary = (
        f"{needs['elements']} elements, {needs['steps']} steps of "
        f"{needs['time_step']:.3g} s, {needs['memory'] / 1e6:.3g} MB"
    )
    for name, value in (
        ("max_memory", max_memory),
        ("max_element_steps", max_element_steps),
    ):
        most = positive(name, DEFAULTS.value(name, value))
        needed = needs[name.removeprefix("max_")]
        if needed > most:
            raise ValueError(
                f"{name}: must be at least {needed:.4g} for this run ({summary}), "
                f"got {most:.4g}"
            )
    series = np.empty((len(plan.sources), needs["steps"]))
    for k, row in enumerate(series):
        row[:] = plan.series(k)
    start = from_seconds(plan.start, DEFAULTS.value("time", time))[()]
    _log.info("SPECFEM2D: %s", summary)
    data = _specfem2d.simulate(
        *mesh._arrays(),
        plan.sources,
        series,
        plan.terms,
        plan.offsets,
        **plan.solve,
    )["data"]
    along = get_coord(start=start, step=1 / plan.rate, shape=plan.samples)
    return Patch(data, plan.coords | {"time": along}, plan.dims, plan.attrs)
