"""Sources, receivers and the runs."""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._patch._convert import recorded
from seis._seis import specfem2d as _specfem2d
from seis.core._checks import positive, require_columns
from seis.core._params import Defaults
from seis.core.times import to_datetime64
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
``max_terms``, two for each straight piece of each gauge or one for each
channel, ``max_steps`` and ``max_values`` of an output or
of all source time functions. `simulate()` stops earlier, at its
``max_memory`` and ``max_element_steps``.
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

#: The least sampling rate of a source time function over the mesh's highest
#: frequency.
SAMPLES = 4

#: The time function between samples is a sum of sinc functions, as of a signal
#: without anything above half the sampling rate, over so many samples on both
#: sides, under a Kaiser window of this parameter. Up to a quarter of the
#: sampling rate it is exact to 1e-7, and of the images of that part of the
#: spectrum above three quarters less is left. (Those of a cubic spline are
#: small too, but the ground answers them so well that they are up to 8 % of
#: a record.)
REACH, TAPER = 12, 18.0

#: Memory (bytes, measured) that a run takes for each step of a named source
#: time function, for each step or sample of the caller's own, and for each
#: source, trace and row of motion.
_OF_STEP, _OF_SAMPLE = 50, 200
_OF_SOURCE, _OF_TRACE, _OF_TERM = 3000, 700, 150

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
    source_time_function : str or numpy.ndarray
        ``"ricker"``, ``"gaussian"``, ``"step"`` or samples.
    frequency : float or None
        The frequency (Hz) of a named source time function.
    sampling_rate : float or None
        The sampling rate (Hz) of samples.
    start : float
        The time (s) of the first of them.
    delay : float
        Time (s) at which the source time function has its time 0.
    """

    x: float
    depth: float
    force: np.ndarray | None
    moment_tensor: np.ndarray | None
    source_time_function: str | np.ndarray
    frequency: float | None
    sampling_rate: float | None
    start: float
    delay: float


def source(
    x: float,
    depth: float,
    *,
    force=None,
    moment_tensor=None,
    source_time_function="ricker",
    frequency: float | None = None,
    sampling_rate: float | None = None,
    start: float = 0.0,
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
    source_time_function : str or array_like, default "ricker"
        What the force or moment is multiplied with: ``"ricker"`` (a Ricker
        wavelet), ``"gaussian"`` (a bell), both with their peak of 1 at time
        0, ``"step"`` (a smooth rise from 0 to 1, as the moment of an
        earthquake), or your own as samples at ``sampling_rate``, the first
        at ``start``. Before them it is 0 and after them it keeps the last
        value. `simulate()` wants at least 4 samples in a period of the mesh's
        highest frequency, and little above that frequency in the spectrum of
        all samples; a jump at the start counts.
    frequency : float, optional
        The frequency (Hz) of a named source time function: the peak of the
        Ricker wavelet's spectrum. The spectra of all three fall as
        ``exp(-(f / frequency)**2)``. If None, the mesh's highest frequency
        over 2.5, the most it allows.
    sampling_rate : float, optional
        The sampling rate (Hz) of samples.
    start : float, default 0.0
        The time (s) of the first sample, negative for a pulse with its
        middle at time 0.
    delay : float, default 0.0
        Time (s) of the source time function's time 0.

    Returns
    -------
    Source
        The source, for `simulate()`.

    Raises
    ------
    TypeError
        For a function as ``source_time_function``: give samples of it.
    ValueError
        Unless exactly one of ``force`` and ``moment_tensor`` is given, for
        numbers that are not finite, or samples without a ``sampling_rate``.

    Examples
    --------
    ```python
    import numpy as np
    import seis.simulate.specfem2d as sf2

    shot = sf2.source(500.0, 10.0, moment_tensor=[1e9, 1e9, 1e9, 0, 0, 0])
    weight = sf2.source(500.0, 0.0, force=[0.0, 0.0, -1e4], frequency=20.0)
    half_sine = np.sin(np.pi * np.arange(101) / 100)  # 0.1 s long
    push = sf2.source(
        500.0, 0.0, force=[0.0, 0.0, -1e4],
        source_time_function=half_sine, sampling_rate=1000.0,
    )
    ```
    """
    if (force is None) == (moment_tensor is None):
        raise ValueError("give a force or a moment_tensor, and not both")
    given = {"x": x, "depth": depth, "delay": delay, "start": start}
    given = {name: float(value) for name, value in given.items()}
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
    stf = source_time_function
    if callable(stf):
        raise TypeError(
            "source_time_function: must be a name or samples, got a function; give "
            "its values with their sampling_rate and the time of the first as start"
        )
    if isinstance(stf, str):
        if stf not in _PULSES:
            raise ValueError(
                f"source_time_function: must be {', '.join(_PULSES)} or samples, "
                f"got {stf!r}"
            )
        if sampling_rate is not None or given["start"] != 0:
            raise ValueError("sampling_rate and start: are for samples, not for a name")
        if frequency is not None:
            frequency = positive("frequency", frequency)
    else:
        stf = frozen(stf, np.float64)
        if stf.ndim != 1 or not np.any(stf) or not np.all(np.isfinite(stf)):
            raise ValueError(
                "source_time_function: must be a row of finite samples, not all 0"
            )
        if frequency is not None:
            raise ValueError("frequency: samples have none of their own")
        if sampling_rate is None:
            raise ValueError("source_time_function: samples need a sampling_rate")
        sampling_rate = positive("sampling_rate", sampling_rate)
    return Source(
        x=given["x"],
        depth=given["depth"],
        delay=given["delay"],
        start=given["start"],
        force=vectors["force"],
        moment_tensor=vectors["moment_tensor"],
        source_time_function=stf,
        frequency=frequency,
        sampling_rate=sampling_rate,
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
        return 0.5 * self.gauge_length + self.spacing * np.arange(self._channels())

    def _channels(self) -> int:
        room = self._along()[-1] - self.gauge_length + self._slack()
        return math.floor(room / self.spacing) + 1

    def _slack(self) -> float:
        """How far (m) the fibre may be longer than its length in numbers, as
        its points are rounded to what a number of their size can hold."""
        largest = max(np.abs(self.x).max(), np.abs(self.depth).max())
        return len(self.x) * float(np.spacing(largest)) + 1e-12 * self._along()[-1]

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

    def _gauges(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the gauges begin and end along the fibre."""
        middle, half = self.distance, self.gauge_length / 2
        return middle - half, np.minimum(middle + half, self._along()[-1])

    def _count(self) -> int:
        """How many straight pieces all gauges have, before they are made: one
        for each, and one more for each bend within."""
        bends = self._along()[1:-1]
        first = np.ceil((bends - self.gauge_length) / self.spacing).clip(0)
        last = np.floor(bends / self.spacing).clip(None, self._channels() - 1)
        return self._channels() + int(np.sum((last - first + 1).clip(0)))

    def _pieces(self, low, high):
        """The straight pieces from ``low`` to ``high`` along the fibre: how
        many the first ones have, of which one each is, its two ends along the
        fibre, and the number of the point after it."""
        s = self._along()
        first = np.searchsorted(s, low, "right")
        n = np.searchsorted(s, high, "left") - first + 1
        ends = np.append(0, np.cumsum(n)).astype(np.int64)
        of = np.repeat(np.arange(len(low)), n)
        k = np.arange(ends[-1]) - ends[of]
        after = first[of] + k
        start = np.where(k == 0, low[of], s[after - 1])
        stop = np.where(k == n[of] - 1, high[of], s[after])
        return ends, start, stop, after

    def _terms(self) -> tuple[np.ndarray, np.ndarray]:
        """The rows of motion that add up to each channel's strain: the length
        each straight piece of the gauge gains, over the gauge length."""
        ends, start, stop, after = self._pieces(*self._gauges())
        # (of a piece between two bends, not of the piece's own ends, which
        # may be the same number)
        way = np.array([np.diff(self.x), -np.diff(self.depth)])
        way = (way / np.diff(self._along()))[:, after - 1] / self.gauge_length
        rows = np.zeros((2 * len(start), 5))
        for row, at, sign in ((rows[::2], start, -1), (rows[1::2], stop, 1)):
            x, depth = self.positions(at)
            row[:, 0], row[:, 1] = x, -depth
            row[:, 2], row[:, 4] = sign * way
        return rows, 2 * ends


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
        length that is longer than the fibre.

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
    if out.gauge_length > along[-1] + out._slack():
        raise ValueError(
            f"gauge_length: must be at most the length of the fibre "
            f"({along[-1]:g} m), got {out.gauge_length:g}"
        )
    return out


@dataclasses.dataclass(frozen=True, eq=False)
class Grid:
    """Points of a section for pictures of its waves, made by `grid()`."""

    x: np.ndarray
    depth: np.ndarray
    component: str | None

    def _points(self) -> tuple[np.ndarray, np.ndarray]:
        """The x and depth of all, those of one depth after each other."""
        depth, x = np.meshgrid(self.depth, self.x, indexing="ij")
        return x.ravel(), depth.ravel()


def grid(x, depth, *, component: str | None = None) -> Grid:
    """
    A grid of points in a section, for pictures of the waves in it.

    Parameters
    ----------
    x : array_like
        The columns of the grid along the section (m), increasing.
    depth : array_like
        Its rows (m below sea level), increasing.
    component : str, optional
        ``"Z"`` (up, the default) or ``"X"`` (along the section) of P-SV
        waves, ``"Y"`` (across it, the default) of SH waves. Not for
        pressure.

    Returns
    -------
    Grid
        The points, for `simulate()`.

    Raises
    ------
    ValueError
        For an ``x`` or ``depth`` that is not finite or does not increase, and
        another component.

    Examples
    --------
    ```python
    import numpy as np
    import seis.simulate.specfem2d as sf2

    points = sf2.grid(np.arange(0.0, 2001.0, 10.0), np.arange(0.0, 1001.0, 10.0))
    ```
    """
    axes = {"x": frozen(x, np.float64), "depth": frozen(depth, np.float64)}
    for name, a in axes.items():
        if (
            a.ndim != 1
            or not len(a)
            or not np.isfinite(a).all()
            or (a[1:] <= a[:-1]).any()
        ):
            raise ValueError(f"{name}: must be finite numbers that increase")
    if component not in (None, "Z", "X", "Y"):
        raise ValueError(f"component: must be 'Z', 'X' or 'Y', got {component!r}")
    return Grid(**axes, component=component)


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
    #: The time functions of the sources at the steps.
    series: Callable[[], np.ndarray]
    #: The rows of motion that add up to the traces, and where each begins.
    terms: Callable[[], tuple[np.ndarray, np.ndarray]]
    solve: dict
    rate: float
    #: Samples before time 0, and all.
    before: int
    samples: int
    #: The patch's dimensions, its coordinates and attributes.
    dims: tuple[str, ...]
    coords: dict
    attrs: dict
    needs: dict
    #: For a grid, which of its points have no motion.
    empty: np.ndarray | None = None


#: The channels of a receiver, and the way each one looks (x, y, z).
_WAYS = {
    "P-SV": {"Z": (0, 0, 1), "X": (1, 0, 0)},
    "SH": {"Y": (0, 1, 0)},
    "pressure": {"H": (1, 0, 0)},
}


def _stations(receivers: pd.DataFrame, ways: dict, prefix: str) -> dict:
    """What labels the channels of a table of receivers."""
    x, depth = (receivers[c].to_numpy(dtype=np.float64) for c in ("x", "depth"))
    n = len(x)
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
    ids = [
        [*station, prefix + way]
        for station in zip(*codes.values(), strict=True)
        for way in ways
    ]
    return recorded(ids) | {
        "x": ("seed_id", np.repeat(x, len(ways))),
        "depth": ("seed_id", np.repeat(depth, len(ways))),
    }


def _station_terms(x: np.ndarray, depth: np.ndarray, looks: dict):
    """The rows of motion of the channels at some places."""
    ways = np.array(list(looks.values()), dtype=np.float64)
    n, m = len(x), len(ways)
    terms = np.empty((n * m, 5))
    terms[:, 0], terms[:, 1] = np.repeat(x, m), np.repeat(-depth, m)
    terms[:, 2:] = np.tile(ways, (n, 1))
    return terms, np.arange(n * m + 1, dtype=np.int64)


def _at_most(name: str, number: int, limit: str, what: str) -> None:
    if number > (most := LIMITS[limit]):
        raise ValueError(f"{name}: must make at most {most} {what}, got {number}")


def _begin(k: int, s: Source, fmax: float) -> float:
    """When a source begins (s), after a check of its frequency."""
    if not isinstance(s.source_time_function, str):
        return s.delay + s.start
    f = fmax / BAND if s.frequency is None else s.frequency
    if f > fmax / BAND * (1 + 1e-9):
        raise ValueError(
            f"sources[{k}].frequency: must be at most the mesh's max_frequency / "
            f"{BAND} ({fmax / BAND:g} Hz), got {f:g}"
        )
    return s.delay - LEAD / f


def _check_samples(k: int, s: Source, fmax: float) -> None:
    """Check the spectrum of a source's samples, all of them as they are."""
    from scipy.fft import next_fast_len, rfft

    if isinstance(s.source_time_function, str) or s.sampling_rate is None:
        return  # (that of a named one follows from its frequency)
    # (a hair less for a rate that is the quotient of two rounded numbers)
    if s.sampling_rate < SAMPLES * fmax * (1 - 1e-9):
        raise ValueError(
            f"sources[{k}].sampling_rate: must be at least {SAMPLES} times the "
            f"mesh's max_frequency ({SAMPLES * fmax:g} Hz), got {s.sampling_rate:g}"
        )
    rate = np.diff(s.source_time_function, prepend=0.0)
    n = next_fast_len(2 * len(rate), real=True)
    spectrum = np.abs(rfft(rate, n))
    above = math.floor(fmax * n / s.sampling_rate) + 1
    if (high := spectrum[above:].max()) > LEAKAGE * spectrum.max():
        raise ValueError(
            f"sources[{k}].source_time_function: its spectrum above the mesh's "
            f"max_frequency ({fmax:g} Hz) must be below {LEAKAGE:g} of its peak, got "
            f"{high / spectrum.max():.2g}; use a finer mesh, or smoother samples that "
            "begin near 0"
        )


def _series(s: Source, times: np.ndarray, fmax: float) -> np.ndarray:
    """The time function of a source at some times."""
    stf = s.source_time_function
    if isinstance(stf, str) or s.sampling_rate is None:
        f = fmax / BAND if s.frequency is None else s.frequency
        return _PULSES[str(stf)](times - s.delay, f)
    at = (times - s.delay - s.start) * s.sampling_rate
    before = np.floor(at).astype(np.int64)
    part = at - before
    out, total = np.zeros(len(at)), np.zeros(len(at))
    for k in range(1 - REACH, REACH + 1):
        off = k - part
        taper = np.sqrt(np.clip(1 - (off / REACH) ** 2, 0.0, None))
        weight = np.sinc(off) * np.i0(TAPER * taper)
        n = before + k
        out += weight * np.where(n < 0, 0.0, stf[n.clip(0, len(stf) - 1)])
        total += weight
    return out / total


def _inside(mesh: Mesh, x, depth, *, fluid: bool = False) -> np.ndarray:
    """Whether each point is in an element, or in one of a fluid."""
    points = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, -depth))
    corners_x, corners_z, material, *columns = mesh._arrays()
    if fluid:
        material = np.where(
            mesh.materials["vs"].to_numpy()[material] == 0, material, -1
        )
        if np.all(material < 0):
            return np.zeros(len(x), dtype=bool)
    return _specfem2d.inside(corners_x, corners_z, material, *columns, *points)


def _plan(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable | Grid,
    *,
    duration: float,
    quantity: str | None,
    waves: str | None,
    sampling_rate: float | None,
    absorbing: Sequence[str] | None,
    azimuth: float | None,
    reference_frequency: float | None,
    channel_prefix: str | None,
    limits: dict[str, float] | None = None,
) -> _Plan:
    """Check the arguments and count what the run takes before anything of
    that size is made. ``limits`` are the most of ``memory`` and
    ``element_steps``."""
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
    rate = fmax if isinstance(receivers, Grid) else 10 * fmax
    if sampling_rate is not None:
        rate = positive("sampling_rate", sampling_rate)
    if rate < 2 * fmax and not isinstance(receivers, Grid):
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
    small = [
        1e-12
        * max(np.abs(v).max() for v in (s.force, s.moment_tensor) if v is not None)
        for s in sources
    ]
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
    elif isinstance(receivers, pd.DataFrame | Grid):
        units, quantity = MOTION, "velocity" if quantity is None else quantity
    else:
        raise TypeError(
            "receivers: must be a table with the columns x and depth, a cable() or a "
            "grid(), "
            f"got {type(receivers).__name__}"
        )
    if quantity not in units:
        raise ValueError(f"quantity: must be {', '.join(units)}, got {quantity!r}")
    if isinstance(receivers, Cable):
        if sh:
            raise ValueError("waves: SH waves do not stretch a cable in the section")
        traces, terms, ways = receivers._channels(), 2 * receivers._count(), {}
    else:
        if sh and quantity == "pressure":
            raise ValueError("quantity: SH waves have no pressure")
        ways = _WAYS["pressure" if quantity == "pressure" else waves]
    if isinstance(receivers, Grid):
        component = receivers.component or next(iter(ways))
        if component not in ways:
            raise ValueError(
                f"component: must be {' or '.join(map(repr, ways))} for {waves} waves"
                f"{' and None for pressure' if quantity == 'pressure' else ''}, "
                f"got {component!r}"
            )
        ways = {component: ways[component]}
        traces = terms = len(receivers.x) * len(receivers.depth)
    elif isinstance(receivers, pd.DataFrame):
        require_columns(receivers, ["x"], "receivers")
        if "depth" not in receivers:
            receivers = receivers.assign(depth=mesh.surface(receivers["x"]))
        traces = terms = len(receivers) * len(ways)
        if not traces:
            raise ValueError("receivers: must have at least one row")
    _at_most("receivers", terms, "max_terms", "straight pieces of all gauges, twice")

    # whole samples before time 0, for the first source to begin
    size = mesh.check(waves=waves)
    every = max(math.ceil(1 / (rate * COURANT * size["crossing_time"]) - 1e-9), 1)
    first = min(_begin(k, s, fmax) for k, s in enumerate(sources))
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
    _at_most("duration", traces * samples, "max_values", "values in the output")
    _at_most("duration", len(sources) * steps, "max_values", "steps of all sources")
    own = [len(s.source_time_function) for s in sources if s.sampling_rate is not None]
    memory = size["memory"] + 8 * (len(sources) * steps + traces * samples)
    memory += _OF_SAMPLE * max(steps, *own) if own else _OF_STEP * steps
    memory += _OF_SOURCE * len(sources) + _OF_TRACE * traces + _OF_TERM * terms
    needs = {
        "elements": size["elements"],
        "steps": steps,
        "time_step": dt,
        "traces": traces,
        "samples": samples,
        "memory": memory,
        "element_steps": size["elements"] * steps,
    }
    for name, most in (limits or {}).items():
        if needs[name] > most:
            raise ValueError(
                f"max_{name}: must be at least {needs[name]:.4g} for this run "
                f"({_summary(needs)}), got {most:.4g}"
            )

    for k, s in enumerate(sources):
        _check_samples(k, s, fmax)
    empty = None
    if isinstance(receivers, Cable):
        # (a cavity or a valley is about an element wide at least)
        reach, bends = receivers._gauges()[1][-1], receivers._along()
        n = math.ceil(4 * reach / np.diff(mesh.x[0]).min()) + 1
        way = np.union1d(bends[bends < reach], np.linspace(0, reach, n))
        x, depth = receivers.positions(way)
        if len(bad := np.flatnonzero(~_inside(mesh, x, depth))):
            raise ValueError(
                f"receivers: the cable is not inside the mesh at "
                f"x = {x[bad[0]]:.10g}, depth = {depth[bad[0]]:.10g} m"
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
        motion = receivers._terms
    elif isinstance(receivers, Grid):
        x, depth = receivers._points()
        empty = ~_inside(mesh, x, depth, fluid=quantity == "pressure")
        dims = ("time", "depth", "distance")
        coords = {"depth": receivers.depth, "distance": receivers.x}
        attrs = {}
        look = next(iter(ways.values()))

        def motion() -> tuple[np.ndarray, np.ndarray]:
            rows = _station_terms(x[~empty], depth[~empty], {"": look})[0]
            return rows, np.append(0, np.cumsum(~empty, dtype=np.int64))

    else:
        coords = _stations(receivers, ways, prefix)
        x, depth = (receivers[c].to_numpy(dtype=np.float64) for c in ("x", "depth"))
        if len(bad := np.flatnonzero(~_inside(mesh, x, depth))):
            raise ValueError(
                f"receivers[{bad[0]}]: x = {x[bad[0]]:.10g}, "
                f"depth = {depth[bad[0]]:.10g} m is not inside the mesh"
            )
        dims, attrs = ("seed_id", "time"), {}
        motion = lambda: _station_terms(x, depth, ways)  # noqa: E731

    def series() -> np.ndarray:
        times = (np.arange(steps) - before * every) * dt
        out = np.empty((len(sources), steps))
        for row, s in zip(out, sources, strict=True):
            row[:] = _series(s, times, fmax)
        return out

    return _Plan(
        sources=rows,
        series=series,
        terms=motion,
        solve={
            "quantity": _OF_STRAIN.get(quantity, quantity),
            "sh": sh,
            "dt": dt,
            "every": every,
            "absorbing": [e in edges for e in EDGES],
            "band": [middle / SPREAD, middle * SPREAD, reference],
        },
        rate=rate,
        before=before,
        samples=samples,
        dims=dims,
        coords=coords,
        attrs=attrs | {"data_type": quantity, "data_units": units[quantity]},
        needs=needs,
        empty=empty,
    )


def _summary(needs: dict) -> str:
    return (
        f"{needs['elements']} elements, {needs['steps']} steps of "
        f"{needs['time_step']:.3g} s, {needs['memory'] / 1e6:.3g} MB"
    )


def requirements(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable | Grid,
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
    receivers : pandas.DataFrame, Cable or Grid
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
        ``element_steps``, elements times steps. A core does roughly four
        million element steps in a second.

    Raises
    ------
    TypeError, ValueError
        For arguments `simulate()` refuses, and a run beyond `LIMITS`. Its
        ``max_memory`` and ``max_element_steps`` do not hold here.
    """
    return _plan(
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
    ).needs


def simulate(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable | Grid,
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
    receivers : pandas.DataFrame, Cable or Grid
        A row for each receiver, with its ``x`` (m) and ``depth`` (m below
        sea level; on the surface if there is no such column) and maybe the
        codes ``network``, ``station`` and ``location``, no two rows the same;
        or a `cable()`, which records strain; or a `grid()`, for pictures of
        one component.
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
        None. Of a `grid()`, pictures per second, by default as many as that
        frequency. The time step divides it. The record is not filtered: what is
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
        ``depth``, or ``(time, depth, distance)`` of a grid, where ``distance``
        is x and points outside the ground (for pressure, outside fluids) are
        NaN. It begins before time 0, as the source time functions do.

    Raises
    ------
    TypeError
        If ``mesh`` is not a `Mesh` or ``receivers`` not one of the three kinds.
    ValueError
        For a bad argument, a source or receiver outside the mesh, a source
        with too much above the mesh's highest frequency, or a run beyond
        ``max_memory``, ``max_element_steps`` or `LIMITS`.

    Notes
    -----
    The time step is at most 0.3 of the shortest time a P wave takes between
    two points of an element. The run begins ``1.5 / frequency`` before the
    time 0 of the first source, or at the first sample of a time function of
    your own if that is earlier. One sample is at time 0. A source on the
    boundary of two layers acts in the lower one. Results do not depend on the
    number of threads.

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
    given = {"max_memory": max_memory, "max_element_steps": max_element_steps}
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
        limits={
            name.removeprefix("max_"): positive(name, DEFAULTS.value(name, value))
            for name, value in given.items()
        },
    )
    along = _times(DEFAULTS.value("time", time), plan)
    _log.info("SPECFEM2D: %s", _summary(plan.needs))
    data = _specfem2d.simulate(
        *mesh._arrays(), plan.sources, plan.series(), *plan.terms(), **plan.solve
    )["data"]
    if plan.empty is not None:
        data[plan.empty] = np.nan
        shape = [len(plan.coords[d]) for d in plan.dims[1:]]
        data = np.moveaxis(data.reshape(*shape, -1), -1, 0)
    return Patch(data, plan.coords | {"time": along}, plan.dims, plan.attrs)


def _times(zero, plan: _Plan):
    """The times of the samples: one is at ``zero`` itself. A sample between
    two nanoseconds has the one before or after it."""
    # (the fraction that a coordinate makes of the step)
    step = get_coord(start=zero, step=1 / plan.rate, shape=2).step_exact
    before = math.floor(plan.before * (step or Fraction(1 / plan.rate)) * 10**9)
    start = to_datetime64(zero) - np.timedelta64(before, "ns")
    return get_coord(start=start, step=step, shape=plan.samples)
