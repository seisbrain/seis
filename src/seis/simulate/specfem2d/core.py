"""Sources, receivers and the runs."""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._patch._convert import recorded
from seis._seis import specfem2d as _specfem2d
from seis.core._checks import code_text, positive, require_columns
from seis.core._params import Defaults, check_settings, takes_settings
from seis.core.times import to_datetime64
from seis.simulate.specfem2d._mesh import Mesh, frozen

_log = logging.getLogger("seis.simulate")

SETTINGS = Defaults(
    {"time": "1970-01-01", "channel_prefix": "XX", "max_memory": 4 * 2**30}
)
"""
The ``settings`` of `simulate()` and their defaults: ``time``, that of the
sources' time 0 (UTC; text or a ``datetime64``), ``channel_prefix``, the band and
instrument codes of the channels (for a table of receivers), and ``max_memory``:
a run that takes more (bytes) is refused.
"""

#: The edges of a section, as the binding orders them.
EDGES = ("left", "right", "bottom", "top")

#: The largest time step over the shortest time a P wave takes between two
#: points of an element, which the solver allows.
COURANT = _specfem2d.MAX_COURANT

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
#: frequency. With so many samples the cubic spline through them changes a
#: record by about 0.1 % at most (accelerations beside the source, less elsewhere);
#: with 8 the images of the spectrum around the sampling rate shake the elements.
SAMPLES = 10

#: Memory (bytes) of the points around a place: 25 in two directions, each a number
#: and a weight, and the row of motion itself.
_OF_PLACE = 1000

#: Memory (bytes) for everything small in a run.
_SMALL = 50_000_000

#: The velocities hold at the middle frequency, which is the mesh's highest over
#: `BAND`, and the quality factors from it over this number to it times this one.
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
        in N·m for each m of the line. The moment of an earthquake (N·m) may go
        in as it is, as amplitudes are not its own anyway. An explosion is
        ``(m, m, m, 0, 0, 0)``, the only source there can be in a fluid.
    source_time_function : str or array_like, default "ricker"
        What the force or moment is multiplied with: ``"ricker"`` (a Ricker
        wavelet), ``"gaussian"`` (a bell), both with their peak of 1 at time
        0, ``"step"`` (a smooth rise from 0 to 1, as the moment of an
        earthquake), or your own as samples at ``sampling_rate``, the first
        at ``start``. Before them it is 0 and after them it keeps the last
        value. `simulate()` wants at least 10 samples in a period of the mesh's
        highest frequency, and little above that frequency in the spectrum of
        its rate of change; a jump at the start counts. Between samples it is
        a cubic spline.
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


class Positions(NamedTuple):
    """Where points of a `Cable` are."""

    #: Along the section (m).
    x: np.ndarray
    #: Below sea level (m).
    depth: np.ndarray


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
        room = self._along()[-1] - self.gauge_length
        # (a hair more, as points at a large x are rounded)
        return math.floor(room / self.spacing + 1e-3) + 1

    def _along(self) -> np.ndarray:
        steps = np.hypot(np.diff(self.x), np.diff(self.depth))
        return np.append(0.0, np.cumsum(steps))

    def positions(self, distance) -> Positions:
        """
        Where points along the fibre are.

        Parameters
        ----------
        distance : array_like
            Distances from the first point along the fibre (m).

        Returns
        -------
        x : float or numpy.ndarray
            Along the section (m), of the shape of ``distance``.
        depth : float or numpy.ndarray
            Below sea level (m), likewise.
        """
        s = self._along()
        return Positions(
            np.interp(distance, s, self.x), np.interp(distance, s, self.depth)
        )

    def _coords(self) -> dict:
        """What labels its channels."""
        x, depth = self.positions(self.distance)
        return {
            "distance": self.distance,
            "x": ("distance", x),
            "depth": ("distance", depth),
        }

    def _gauges(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the gauges begin and end along the fibre."""
        middle, half = self.distance, self.gauge_length / 2
        return middle - half, np.minimum(middle + half, self._along()[-1])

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

    The first channel is half a gauge length from the first point, and
    ``distance`` counts along the fibre from that point.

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
    if out._channels() < 1:
        raise ValueError(
            f"gauge_length: must be at most the length of the fibre "
            f"({along[-1]:g} m), got {out.gauge_length:g}"
        )
    return out


@dataclasses.dataclass(frozen=True, eq=False)
class Grid:
    """
    Points of a section for pictures of its waves, made by `grid()`.

    Parameters
    ----------
    x, depth : numpy.ndarray
        Its columns (m) and rows (m below sea level).
    component : str or None
        ``"Z"``, ``"X"`` or ``"Y"``; None for pressure.
    """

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
        ``"Z"`` (up) or ``"X"`` (along the section) of P-SV waves, ``"Y"``
        (across it) of SH waves; None for pressure.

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

    x, depth = np.arange(0.0, 2001.0, 10.0), np.arange(0.0, 1001.0, 10.0)
    points = sf2.grid(x, depth, component="Z")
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
    coords: Callable[[], dict]
    attrs: dict
    needs: dict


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
        if c in receivers:
            codes[c] = code_text(receivers[c], f"receivers.{c}").tolist()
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


def _begin(k: int, s: Source, fmax: float) -> float:
    """When a source begins (s), after a check of its frequency."""
    if not isinstance(s.source_time_function, str):
        return s.delay + s.start
    f = fmax / BAND if s.frequency is None else s.frequency
    if f > fmax / BAND * (1 + 1e-9):
        raise ValueError(
            f"sources[{k}].frequency: must be at most the mesh's frequency_max / "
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
        got = f"{s.sampling_rate:g} Hz"
    else:
        rate = np.diff(s.source_time_function, prepend=0.0)
        # (so fine that no peak between two of its frequencies is missed)
        n = next_fast_len(8 * len(rate), real=True)
        spectrum = np.abs(rfft(rate, n))
        above = math.floor(fmax * n / s.sampling_rate) + 1
        turns = np.exp(-2j * np.pi * fmax / s.sampling_rate * np.arange(len(rate)))
        high = max(spectrum[above:].max(), abs(turns @ rate)) / spectrum.max()
        if high <= LEAKAGE:
            return
        got = f"{high:.2g} of it"
    raise ValueError(
        f"sources[{k}].source_time_function: samples need a rate of at least "
        f"{SAMPLES * fmax:g} Hz, {SAMPLES} times the mesh's frequency_max, and less "
        f"than {LEAKAGE:g} of the peak of the spectrum of their rate of change above "
        f"{fmax:g} Hz, got {got}; low-pass them (and resample them after it), as the "
        "guide shows"
    )


def _series(s: Source, times: np.ndarray, fmax: float) -> np.ndarray:
    """The time function of a source at some times."""
    stf = s.source_time_function
    if isinstance(stf, str) or s.sampling_rate is None:
        f = fmax / BAND if s.frequency is None else s.frequency
        return _PULSES[str(stf)](times - s.delay, f)
    from scipy.interpolate import CubicSpline

    at, last = (times - s.delay - s.start) * s.sampling_rate, len(stf) - 1
    between = CubicSpline(np.arange(last + 1), stf)(at.clip(0, last))
    return np.where(at < 0, 0.0, between)


def _inside(mesh: Mesh, x, depth, *, fluid: bool | None = None) -> np.ndarray:
    """Whether each point is in an element, or in one of a fluid or a solid. A
    point between them is in both."""
    points = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, -depth))
    return _specfem2d.inside(*mesh._arrays(), *points, fluid)


def _not_inside(what: str, mesh: Mesh, x: float, depth: float) -> ValueError:
    return ValueError(
        f"{what}: x = {x:.10g}, depth = {depth:.10g} m is not inside the mesh, which "
        f"goes from x = {mesh.x[0, 0]:.10g} to {mesh.x[0, -1]:.10g} m; its surface "
        f"there is at depth {float(mesh.surface(x)):.10g} m (mesh.surface())"
    )


def _outside(mesh: Mesh, x, depth) -> np.ndarray:
    """Points of the lines from point to point that are outside the ground, one
    of each part that is: the lines are cut where they cross the edges between
    elements and air, and the middles of the parts are looked at."""
    ground = np.pad(mesh.material >= 0, 1)
    corners = np.array([mesh.x, mesh.depth])
    level = ground[1:, 1:-1] != ground[:-1, 1:-1]
    upright = ground[1:-1, 1:] != ground[1:-1, :-1]
    a = np.hstack([corners[:, :, :-1][:, level], corners[:, :-1][:, upright]])
    b = np.hstack([corners[:, :, 1:][:, level], corners[:, 1:][:, upright]])
    line, edge = np.diff([x, depth]), b - a
    middles = []
    for start, way in zip(np.array([x, depth]).T[:-1], line.T, strict=True):
        off = a - start[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = way[0] * edge[1] - way[1] * edge[0]
            t = (off[0] * edge[1] - off[1] * edge[0]) / cross
            s = (off[0] * way[1] - off[1] * way[0]) / cross
        # (a hair more than the edge, so that none slips between two)
        met = (np.abs(s - 0.5) <= 0.5 + 1e-9) & (t > 0) & (t < 1)
        cuts = np.unique([0.0, *t[met], 1.0])
        middles.append(start[:, None] + way[:, None] * (cuts[1:] + cuts[:-1]) / 2)
    middles = np.hstack(middles)
    return middles[:, ~_inside(mesh, *middles)]


def _plan(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable | Grid,
    *,
    duration: float,
    quantity: str | None,
    waves: str,
    sampling_rate: float | None,
    absorbing: Sequence[str],
    azimuth: float,
    channel_prefix: str = SETTINGS["channel_prefix"],
    max_memory: float = math.inf,
) -> _Plan:
    """Check the arguments and count what the run takes before anything of
    that size is made."""
    if not isinstance(mesh, Mesh):
        raise TypeError(f"mesh: must be a Mesh, from mesh(), got {type(mesh).__name__}")
    if waves not in ("P-SV", "SH"):
        raise ValueError(f"waves: must be 'P-SV' or 'SH', got {waves!r}")
    sh = waves == "SH"
    if isinstance(absorbing, str) or not set(absorbing) <= set(EDGES):
        raise ValueError(f"absorbing: must be some of {EDGES}, got {absorbing!r}")
    azimuth = float(azimuth)
    if not math.isfinite(azimuth):
        raise ValueError(f"azimuth: must be finite, got {azimuth}")
    if not isinstance(channel_prefix, str) or len(channel_prefix) != 2:
        raise ValueError(
            f"channel_prefix: must be 2 characters, got {channel_prefix!r}"
        )
    duration = positive("duration", duration)
    fmax = mesh.frequency_max
    middle = fmax / BAND
    if isinstance(receivers, Grid) and sampling_rate is None:
        raise ValueError("sampling_rate: give the pictures per second of a grid()")
    rate = 10 * fmax
    if sampling_rate is not None:
        rate = positive("sampling_rate", sampling_rate)
    if rate < 2 * fmax and not isinstance(receivers, Grid):
        raise ValueError(
            "sampling_rate: must be at least twice the mesh's frequency_max "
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
        raise _not_inside(f"sources[{bad[0]}]", mesh, s.x, s.depth)
    for k in np.flatnonzero(~_inside(mesh, rows[:, 0], -rows[:, 1], fluid=False)):
        fx, _, fz, xx, zz, xz = rows[k, 2:8]
        if sh or fx or fz or xz or xx != zz:
            raise ValueError(
                f"sources[{k}]: is in water, which SH waves do not enter and where "
                "only an explosion can act: moment_tensor=[m, m, m, 0, 0, 0]"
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
        traces, ways = receivers._channels(), {}
        # two ends of each straight piece of a gauge, if bends are spread evenly
        part = receivers.gauge_length / receivers._along()[-1]
        terms = 2 * math.ceil(traces * (1 + len(receivers.x) * part))
    else:
        if sh and quantity == "pressure":
            raise ValueError("quantity: SH waves have no pressure")
        ways = _WAYS["pressure" if quantity == "pressure" else waves]
    if isinstance(receivers, Grid):
        names = [None] if quantity == "pressure" else list(ways)
        if (component := receivers.component) not in names:
            raise ValueError(
                f"component: must be {' or '.join(map(repr, names))} for the "
                f"{quantity} of {waves} waves, got {component!r}"
            )
        ways = {"": ways["H" if component is None else component]}
        traces = terms = len(receivers.x) * len(receivers.depth)
    elif isinstance(receivers, pd.DataFrame):
        codes = ("network", "station", "location")
        require_columns(receivers, ("x", "depth"), "receivers", codes)
        traces = terms = len(receivers) * len(ways)
        if not traces:
            raise ValueError("receivers: must have at least one row")

    # whole samples before time 0, for the first source to begin
    size = mesh._check(sh=sh)
    band = [middle / SPREAD, middle * SPREAD, middle]
    _specfem2d.check_quality(*mesh._arrays(), sh=sh, band=band)
    every = max(math.ceil(1 / (rate * COURANT * size["crossing_time"]) - 1e-9), 1)
    begins = [_begin(k, s, fmax) for k, s in enumerate(sources)]
    first = min(begins)
    if first >= duration:
        raise ValueError(
            f"duration: must be more than {first:g} s, where the first pulse begins "
            f"(that of sources[{begins.index(first)}]; delay and start are in s), "
            f"got {duration:g}"
        )
    before = max(math.ceil(-first * rate - 1e-9), 0)
    samples = before + math.floor(duration * rate + 1e-9) + 1
    steps = (samples - 1) * every + 1
    dt = 1 / (rate * every)
    own = [len(s.source_time_function) for s in sources if s.sampling_rate is not None]
    # the mesh with its motion, the output, the time functions (and six rows more
    # while one is made), the spectrum of samples, and the points of all places
    memory = size["memory"] + 8 * traces * samples
    memory += 8 * (len(sources) + 6) * steps + 8 * 28 * max(own, default=0)
    memory += _OF_PLACE * (len(sources) + terms) + _SMALL
    needs = {
        "elements": size["elements"],
        "steps": steps,
        "time_step": dt,
        "traces": traces,
        "samples": samples,
        "memory": memory,
    }
    if memory > max_memory:
        raise ValueError(
            f"max_memory: must be at least {memory:.4g} for this run "
            f"({_summary(needs)}), got {max_memory:.4g}"
        )

    for k, s in enumerate(sources):
        _check_samples(k, s, fmax)
    if isinstance(receivers, Cable):
        way = receivers.positions(receivers._along())
        if (bad := _outside(mesh, *way)).size:
            raise _not_inside("receivers: the cable", mesh, *bad[:, 0])
        dims = ("distance", "time")
        coords = receivers._coords
        attrs: dict[str, object] = {"gauge_length": receivers.gauge_length}
        motion = receivers._terms
    elif isinstance(receivers, Grid):
        dims, attrs = ("time", "depth", "distance"), {}
        coords = lambda: {"depth": receivers.depth, "distance": receivers.x}  # noqa: E731

        def motion() -> tuple[np.ndarray, np.ndarray]:
            x, depth = receivers._points()
            here = _inside(
                mesh, x, depth, fluid=True if quantity == "pressure" else None
            )
            rows = _station_terms(x[here], depth[here], ways)[0]
            return rows, np.append(0, np.cumsum(here, dtype=np.int64))

    else:
        labels = _stations(receivers, ways, channel_prefix)
        coords = lambda: labels  # noqa: E731
        x, depth = (receivers[c].to_numpy(dtype=np.float64) for c in ("x", "depth"))
        if len(bad := np.flatnonzero(~_inside(mesh, x, depth))):
            raise _not_inside(f"receivers[{bad[0]}]", mesh, x[bad[0]], depth[bad[0]])
        dry = ~_inside(mesh, x, depth, fluid=True)
        if quantity == "pressure" and len(bad := np.flatnonzero(dry)):
            raise ValueError(
                f"receivers[{bad[0]}]: x = {x[bad[0]]:.10g}, depth = "
                f"{depth[bad[0]]:.10g} m is in rock, and pressure is recorded in water"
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
            "absorbing": [e in absorbing for e in EDGES],
            "band": band,
        },
        rate=rate,
        before=before,
        samples=samples,
        dims=dims,
        coords=coords,
        attrs=attrs | {"data_type": quantity, "data_units": units[quantity]},
        needs=needs,
    )


def _summary(needs: dict) -> str:
    return (
        f"{needs['elements']} elements, {needs['steps']:.6g} steps of "
        f"{needs['time_step']:.3g} s, {needs['memory'] / 1e6:.3g} MB"
    )


def requirements(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable | Grid,
    *,
    duration: float,
    quantity: str | None = None,
    waves: str = "P-SV",
    sampling_rate: float | None = None,
    absorbing: Sequence[str] = ("left", "right", "bottom"),
    azimuth: float = 90.0,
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
        End of the run (s after time 0, which is not its beginning).
    quantity : str, optional
        What is recorded.
    waves : str, default "P-SV"
        Of which waves.
    sampling_rate : float, optional
        Samples per second of the output (Hz).
    absorbing : sequence of str, default ("left", "right", "bottom")
        The edges that let waves out.
    azimuth : float, default 90.0
        The direction of x (degrees clockwise from north).

    Returns
    -------
    dict
        ``elements``, ``steps``, ``time_step`` (s), ``traces`` and
        ``samples`` of the output, and ``memory`` (bytes, about; rather too
        much, but some 10 % too little with tens of thousands of sources; it
        takes the bends of a cable as spread evenly). A
        core does roughly four million elements times steps in a second.

    Raises
    ------
    TypeError, ValueError
        For arguments `simulate()` refuses. Its ``max_memory`` does not hold
        here.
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
    ).needs


@takes_settings(SETTINGS)
def simulate(
    mesh: Mesh,
    sources: Source | Sequence[Source],
    receivers: pd.DataFrame | Cable | Grid,
    *,
    duration: float,
    quantity: str | None = None,
    waves: str = "P-SV",
    sampling_rate: float | None = None,
    absorbing: Sequence[str] = ("left", "right", "bottom"),
    azimuth: float = 90.0,
    settings: Mapping | None = None,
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
        sea level; `Mesh.surface()` tells that of the ground) and maybe the
        codes ``network``, ``station`` and ``location``, no two rows the same;
        or a `cable()`, which records strain; or a `grid()`, for pictures of
        one component.
    duration : float
        End of the record (s after time 0). It begins earlier, with the first
        source's pulse, so it is longer than this.
    quantity : str, optional
        One for all receivers: ``"velocity"`` (m/s, the default),
        ``"displacement"`` (m), ``"acceleration"`` (m/s²) or, in a fluid,
        ``"pressure"`` (Pa, positive where it is squeezed; channel ``H``);
        along a cable ``"strain_rate"`` (1/s, the default) or ``"strain"``,
        positive where it gets longer.
    waves : str, default "P-SV"
        ``"P-SV"``: P and S waves that move in the section, channels ending
        in ``Z`` (up) and ``X`` (along the section). ``"SH"``: S waves that
        move across it, channel ``Y``, 90° anticlockwise of x seen from
        above. Each takes its own part of a source. A fluid carries no SH
        waves.
    sampling_rate : float, optional
        Samples per second (Hz); 10 times the mesh's highest frequency if
        None. Of a `grid()`, the pictures per second, which must be given. The
        time step divides it. The record is not filtered: what is
        above half this rate folds back, which is little for the default.
    absorbing : sequence of str, default ("left", "right", "bottom")
        The edges that let waves out, of ``"left"``, ``"right"``,
        ``"bottom"`` and ``"top"``. The others are free surfaces. An
        absorbing edge still reflects a part of the waves that reach it at a
        slant.
    azimuth : float, default 90.0
        The direction of x (degrees clockwise from north), for the forces and
        moment tensors.
    settings : dict, optional
        The rarely used parameters, only those you change:

        - ``time``, default "1970-01-01": The time of the sources' time 0 (UTC).
        - ``channel_prefix``, default "XX": The band and instrument codes of the
          channels: ``"GP"`` gives ``GPZ`` and ``GPX``. Only for a table of
          receivers.
        - ``max_memory``, default 4 GiB: A run that takes more memory (bytes) is
          refused.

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
        with too much above the mesh's highest frequency, a run that ends
        before the first pulse begins, or one beyond ``max_memory``.

    Notes
    -----
    Call `requirements()` before a large run: this one says nothing until it is
    done.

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
    section = sf2.section(model, x_min=0.0, x_max=2000.0, depth_max=1000.0)
    mesh = sf2.mesh(section, frequency_max=20.0)
    shot = sf2.source(800.0, 20.0, moment_tensor=[1e9, 1e9, 1e9, 0, 0, 0])
    receivers = pd.DataFrame({"x": [1000.0, 1200.0], "depth": 0.0})
    patch = sf2.simulate(mesh, shot, receivers, duration=0.5)
    ```
    """
    codes = isinstance(receivers, Cable | Grid)
    unused, given = ["channel_prefix"] if codes else [], "a cable() or a grid()"
    settings = SETTINGS | check_settings(settings, SETTINGS, unused, given)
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
        channel_prefix=settings["channel_prefix"],
        max_memory=positive("max_memory", settings["max_memory"]),
    )
    along = _times(settings["time"], plan)
    _log.info("SPECFEM2D: %s", _summary(plan.needs))
    terms, ends = plan.terms()
    data = _specfem2d.simulate(
        *mesh._arrays(), plan.sources, plan.series(), terms, ends, **plan.solve
    )["data"]
    if isinstance(receivers, Grid):
        data[np.diff(ends) == 0] = np.nan  # (points that are not in the ground)
        shape = len(receivers.depth), len(receivers.x), -1
        data = np.moveaxis(data.reshape(shape), -1, 0)
    return Patch(data, plan.coords() | {"time": along}, plan.dims, plan.attrs)


def _times(zero, plan: _Plan):
    """The times of the samples: one is at ``zero`` itself. A sample between
    two nanoseconds has the one before or after it."""
    # (the fraction that a coordinate makes of the step)
    step = get_coord(start=zero, step=1 / plan.rate, shape=2).step_exact
    before = math.floor(plan.before * (step or Fraction(1 / plan.rate)) * 10**9)
    start = to_datetime64(zero) - np.timedelta64(before, "ns")
    return get_coord(start=start, step=step, shape=plan.samples)
