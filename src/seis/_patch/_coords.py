"""The coordinates of a patch."""

from __future__ import annotations

import numbers
import operator
from collections.abc import Iterator, Mapping
from fractions import Fraction

import numpy as np

from seis._seis import patch as _bindings


class Coord:
    """
    The labels of a patch's dimension, or of samples along one.

    Made by `seis.get_coord()` and held by `seis.Patch.coords`. It cannot
    be changed. Evenly spaced labels are kept as their start, their exact
    step and their number, so a time coordinate of any length is small and
    does not drift.
    """

    __slots__ = ("_raw",)
    _raw: _bindings.Coord

    def __init__(self):
        raise TypeError("make a coordinate with seis.get_coord()")

    @classmethod
    def _of(cls, raw: _bindings.Coord) -> Coord:
        coord = object.__new__(cls)
        coord._raw = raw
        return coord

    @property
    def values(self):
        """
        The labels: a read-only numpy array, or for text a pyarrow string
        array. Times are ``datetime64[ns]``.
        """
        return self._raw.labels

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the labels."""
        return self._raw.shape

    @property
    def size(self) -> int:
        """The number of labels."""
        return self._raw.size

    @property
    def dtype(self):
        """The dtype of `values` (a pyarrow type for text)."""
        numbers = self._raw.dtype
        return self.values.type if numbers is None else np.dtype(numbers)

    @property
    def units(self) -> str | None:
        """The units, None where they are not known; ``"s"`` for times."""
        return self._raw.units

    @property
    def step(self):
        """
        The distance from one label to the next (``timedelta64[ns]`` for
        times), None where the labels are not evenly spaced. A step of
        times is rounded to the nanosecond; see `step_exact`.
        """
        return self._raw.step

    @property
    def step_exact(self) -> Fraction | None:
        """
        The exact step as a fraction (s, for times), None where there is
        none: 1/3 for samples taken every third of a second.
        """
        step = self._raw.step_exact
        return None if step is None else Fraction(*step)

    @property
    def evenly_sampled(self) -> bool:
        """Whether the labels are evenly spaced."""
        return self._raw.evenly_sampled

    @property
    def sorted(self) -> bool:
        """Whether the labels increase."""
        return self._raw.sorted

    @property
    def reverse_sorted(self) -> bool:
        """Whether the labels decrease."""
        return self._raw.reverse_sorted

    def min(self):
        """Return the least label."""
        return self._extremes()[0]

    def max(self):
        """Return the greatest label."""
        return self._extremes()[1]

    def _extremes(self):
        found = self._raw.extremes()
        if found is None:
            held = "text" if self._raw.is_text else "no labels"
            raise TypeError(f"a coordinate of {held} has no least or greatest label")
        return found

    def _request(self) -> dict:
        """The arguments of ``get_coord`` (seis's or DASCore's) that make
        this coordinate again, where it is not an exact grid."""
        raw = self._raw
        if raw.is_text:
            return {"data": np.array(raw.labels.to_pylist(), dtype=str)}
        if raw.is_blank:
            return {"shape": raw.shape, "step": self.step_exact, "units": raw.units}
        if self.evenly_sampled and self.size:
            even = {"start": self.values[0], "step": self.step, "shape": self.shape}
            if np.array_equal(get_coord(**even).values, self.values):
                return even | {"units": raw.units}
        units = None if _is_time(self.dtype) else raw.units
        return {"data": self.values, "units": units}

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array(self.values, dtype=dtype, copy=copy)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Coord):
            return NotImplemented
        return self._raw.equals(other._raw)

    __hash__ = None  # compares to rounding, so equal ones could not hash alike

    def __reduce__(self):
        if self._raw.grid is not None:
            return _of_grid, (self._raw.grid, self.dtype.str, self.units)
        return _unpickled, (self._request(),)

    def __repr__(self) -> str:
        return f"<seis.Coord {self._summary()}>"

    def _summary(self) -> str:
        """The labels in a few words."""
        raw = self._raw
        shape = "x".join(map(str, raw.shape)) or "1"
        units = "" if raw.units is None or raw.is_text else f" {raw.units}"
        if raw.is_blank or not raw.size:
            return f"{shape} without labels{units}"
        if raw.is_text or raw.size <= 3:
            shown = (
                [_shown(v) for v in self.values[:3].tolist()]
                if raw.is_text
                else [_shown(v) for v in self.values.ravel()]
            )
            more = ", ..." if raw.size > len(shown) else ""
            return f"{shape}: {', '.join(shown)}{more}{units}"
        low, high = self._extremes()
        step = f", step {_shown(raw.step)}" if raw.step is not None else ""
        return f"{shape}: {_shown(low)} to {_shown(high)}{step}{units}"


def _unpickled(request: dict) -> Coord:
    return get_coord(**request)


def _of_grid(grid: tuple, dtype: str, units: str | None) -> Coord:
    """
    The coordinate of an exact grid: origin, numerator and denominator of
    the step, count and phase, in nanoseconds for times. Label k is
    ``origin + (phase + k * numerator) // denominator``.
    """
    return Coord._of(_bindings.Coord.of_grid(grid, dtype, units))


def _is_time(dtype) -> bool:
    return getattr(dtype, "kind", "") in "mM"


def _shown(value) -> str:
    """A label as a repr shows it: times without trailing zeros,
    durations in seconds."""
    if isinstance(value, np.timedelta64):
        return f"{value / np.timedelta64(1, 's'):g}"
    if isinstance(value, np.datetime64):
        head, _, digits = str(value).partition(".")
        digits = digits.rstrip("0")
        return f"{head}.{digits}" if digits else head
    return str(value) if isinstance(value, str) else f"{value:g}"


class Coords(Mapping):
    """The coordinates of a patch by name, its dimensions first: a
    read-only mapping to `Coord`."""

    __slots__ = ("_coords", "_dim_map", "_dims")

    def __init__(self, raw_patch: _bindings.Patch):
        coords = raw_patch.coords()
        self._dims = raw_patch.dims
        self._dim_map = {name: dims for name, dims, _ in coords}
        self._coords = {name: Coord._of(coord) for name, _, coord in coords}

    @property
    def dims(self) -> tuple[str, ...]:
        """The dimensions of the patch."""
        return self._dims

    @property
    def dim_map(self) -> dict[str, tuple[str, ...]]:
        """The dimensions each coordinate lies along."""
        return dict(self._dim_map)

    def __getitem__(self, name: str) -> Coord:
        return self._coords[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._coords)

    def __len__(self) -> int:
        return len(self._coords)

    def __repr__(self) -> str:
        rows = [
            f"  {name} ({', '.join(self._dim_map[name])}) {coord._summary()}"
            for name, coord in self.items()
            if not name.startswith("_")  # (what an inverse transform needs)
        ]
        return "\n".join(["<coordinates>", *rows])


def get_coord(
    data=None, *, start=None, stop=None, step=None, shape=None, units=None
) -> Coord:
    """
    Make a coordinate from its labels, or from a start, a step and a number.

    Parameters
    ----------
    data : array_like, optional
        The labels: numbers, times or text. Evenly spaced ones are found
        and kept as their exact step. Times (``datetime64``, ``datetime``,
        ObsPy's ``UTCDateTime``) become ``datetime64[ns]``.
    start : number or time, optional
        The first label. Times may be text (``"2024-01-01T00:00:00"``).
    stop : number or time, optional
        The end of the labels, which is not itself one, as in
        ``numpy.arange``.
    step : number, fractions.Fraction or timedelta64, optional
        The distance from one label to the next; a number or a fraction of
        seconds where `start` or `stop` is a time.
    shape : int or tuple of int, optional
        The number of labels.
    units : str, optional
        The units of the labels; those of an xarray ``DataArray`` without
        it.

    Returns
    -------
    Coord
        The coordinate.

    Examples
    --------
    ```python
    import seis

    time = seis.get_coord(start="2024-01-01", step=0.01, shape=1000)
    distance = seis.get_coord([0.0, 10.0, 25.0], units="m")
    ```
    """
    if isinstance(data, Coord):
        return data
    if shape is not None:
        shape = (shape,) if np.ndim(shape) == 0 else tuple(shape)
        shape = [operator.index(n) for n in shape]
        if any(n < 0 for n in shape):
            raise ValueError(f"shape: {shape} has a negative number of labels")
    if data is not None:
        if units is None:  # (as xarray keeps them)
            units = getattr(data, "attrs", {}).get("units")
        data = _labels(data)
        if not isinstance(data, np.ndarray):
            return Coord._of(_bindings.Coord.text(data))
    raw = _bindings.Coord.make(
        data,
        start=start,
        stop=stop,
        step=step,
        shape=shape,
        units=None if units is None else str(units),
    )
    return Coord._of(raw)


def as_given(labels: np.ndarray) -> Coord:
    """
    The coordinate of numbers, which stay what they are. `get_coord` keeps
    evenly spaced ones as their start and step, and its labels can then differ
    from them in the last digit; here they have no step where they would.
    """
    even = get_coord(labels)
    if np.array_equal(even.values, labels):
        return even
    return Coord._of(_bindings.Coord.as_given(labels))


def _labels(data):
    """Labels as a numpy array of numbers or ``datetime64[ns]``, or as a
    list or an Arrow array of text."""
    if hasattr(data, "__arrow_c_array__") or hasattr(data, "__arrow_c_stream__"):
        kind = str(getattr(data, "type", getattr(data, "dtype", "")))
        if "str" in kind:  # (pandas holds numbers behind the same interface)
            return data
    if isinstance(data, np.ma.MaskedArray):
        raise ValueError("the labels of a coordinate must not be masked")
    array = np.asarray(data)
    kind = array.dtype.kind
    if kind in "UT" or (kind == "O" and all(isinstance(v, str) for v in array.flat)):
        if array.ndim != 1:
            raise ValueError(f"text labels lie along one dimension, not {array.ndim}")
        return array.tolist()
    if kind == "O":  # numbers are what they are; seconds are never guessed
        array = np.array(array.tolist())
        if any(isinstance(v, str) for v in array.flat):
            raise ValueError("text labels must not be missing or beside others")
        if array.dtype.kind == "O" and any(
            isinstance(v, numbers.Number) for v in array.flat
        ):
            raise ValueError("labels: numbers beside None or others; use NaN for None")
    if array.dtype.kind in "OM" and array.dtype != "M8[ns]":
        from seis.core.times import to_datetime64

        return to_datetime64(array)
    return array.astype("m8[ns]") if array.dtype.kind == "m" else array


def _places(name: str, values, text: bool = False):
    """
    Places along dimension `name` as the bindings take them: int64, float64
    or times of nanoseconds, the units of numbers, whether `values` is one
    and not a list, and None. None for None. With `text`, text is given as it
    is, and in place of the last None the times it reads as, if it does: the
    step tells from the labels of its dimension which are meant.
    """
    units = None
    if values is None:
        return None
    if hasattr(values, "as_py"):  # (one label of Arrow's, as of a patch)
        values = values.as_py()
    if isinstance(values, Coord):
        values, units = values.values, values.units
    elif (
        isinstance(values, tuple)
        and list(map(type, values[1:])) == [str]
        and isinstance(values[0], numbers.Number)
    ):  # (2.0, "km")
        values, units = values
    alone = np.ndim(values) == 0
    labels = _labels([values] if alone else values)
    if not isinstance(labels, np.ndarray):
        from seis.core.times import to_datetime64

        given = np.asarray(labels).tolist()
        try:
            labels = to_datetime64(labels)
        except ValueError as e:
            if text:
                return given, None, alone, None
            raise ValueError(f"{name}: {e}") from None
        if text:
            return given, None, alone, None if np.isnat(labels).any() else labels
    kind = labels.dtype.kind
    if labels.ndim != 1 or kind not in "iufmM":
        raise ValueError(f"{name}: {values!r} is not a list of numbers or times")
    if kind != "i" and not np.isfinite(labels).all():
        raise ValueError(f"{name}: a label is missing or not finite")
    if kind in "mM":  # (their units are their dtype's)
        return labels, None, alone, None
    whole = np.can_cast(labels.dtype, np.int64)
    return labels.astype(np.int64 if whole else np.float64), units, alone, None


def _named(coords, dims: tuple[str, ...], shape: tuple[int, ...]) -> list:
    """
    The coordinates ``coords`` gives as the bindings take them: each name,
    the dimensions it lies along (None for a dimension's own) and its raw
    coordinate. A dimension given none gets one without labels.
    """
    out = []
    for name, value in coords.items():
        on = None
        if isinstance(coords, Coords):
            on = coords._dim_map[name]
        elif isinstance(value, tuple) and len(value) == 2:
            on, value = value
            on = (on,) if isinstance(on, str) else tuple(on or ())
        elif name not in dims:
            raise ValueError(
                f"coords: {name!r} is not a dimension; give the dimension it lies "
                f"along, as {name!r}: ({dims[-1] if dims else 'time'!r}, values)"
            )
        on = None if on is None or on == (name,) else list(on)
        out.append((name, on, get_coord(value)._raw))
    given = {name for name, _, _ in out}
    for dim, size in zip(dims, shape, strict=False):
        if dim not in given:
            out.append((dim, None, get_coord(shape=size)._raw))
    return out
