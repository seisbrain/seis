"""Local slopes of the arrivals of a dense array (`local_slopes()`, in the
Rust crate ``seis-slopes``)."""

from __future__ import annotations

import math
import numbers
from typing import NamedTuple

import numpy as np

from seis._patch import Coord, Patch, Spool, spool
from seis._seis import patch as _patch
from seis._seis import slopes as _slopes
from seis.citations import cite
from seis.core import _warn
from seis.core._params import compiled_names
from seis.warnings import MissingWaveformWarning


class LocalSlopes(NamedTuple):
    """What `local_slopes()` finds, patches for a patch and else spools."""

    #: The slope at each sample (s/m).
    slopes: Patch | Spool
    #: How well the records agree along it.
    semblance: Patch | Spool


@cite("neidell1971")
@compiled_names(min_slope="slope_min", max_slope="slope_max")
def local_slopes(
    waveforms, slope_min: float, slope_max: float, *, samples: bool = False, **dim
) -> LocalSlopes:
    r"""
    Find the slope of the arrivals at each sample of a dense array, such as a
    DAS recording.

    Around each sample, the records of the channels nearby are lined up along
    each of a range of slopes. The slope is that whose records agree best,
    the one with the largest semblance.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        The records, filtered to the band of the arrivals, each patch of
        ``time`` and one other dimension, such as ``distance``, both evenly
        sampled. NaN marks missing samples and channels.
    slope_min, slope_max : float
        The range of slopes to try (s/m, one over the apparent velocity),
        positive where arrivals come later at larger distances. Take it
        wider than the slopes that you look for: where the best is the first
        or the last one tried, both results are NaN, since the end of a range
        is no measurement.
    samples : bool, default False
        Whether the windows are numbers of samples, odd ones.
    **dim
        The length of the window along each of the two dimensions, centred on
        each sample: in the units of the dimension (m along ``distance``, s
        along ``time``), or with its units, as ``(0.1, "km")``. It is rounded
        up to an odd number of samples; the distance takes at least 3.

    Returns
    -------
    slopes : Patch or Spool
        The slope at each sample (s/m, float64), with the coordinates of the
        input: a patch for a patch, else a spool.
    semblance : Patch or Spool
        How well the records agree along the best of the slopes tried, the
        one nearest to the slope given, from 0 to 1, where they are the same. Noise has
        about one over the number of channels on average, and more at the
        best of many slopes: use a slope only where the semblance is high.

    Raises
    ------
    ValueError
        For a patch of other dimensions, or not evenly sampled, a range or a
        window that does not fit it, a record too short for any whole window,
        and a scan that is too large: give fewer channels or a shorter record at a
        time.

    Notes
    -----
    Both results are NaN where there is nothing to measure:

    - at the start and the end of the record, over half of the time window
      and the time that the steepest slope of the range takes to the farthest
      channel of a window. Read a little more than you need;
    - where half of the channels of a window or more are missing, at half of
      its times or more, along any slope of the range. The first and the
      last channels and those beside a missing channel do have slopes, and
      so does the missing channel itself; they are of fewer channels, with
      which noise reaches a higher semblance;
    - where all samples of a window are zero. A dead channel of zeros counts
      as a record that agrees with no other: set it to NaN;
    - where the best slope is the first or the last one tried.

    The scan and its results take about 24 bytes a sample besides the patch,
    up to 16 more where samples are not float64 or are missing: 2.4 GB for
    1,000 channels of 100,000 samples. Give a long recording in parts, as
    `seis.Spool.chunk()` cuts them, that overlap by the time window and twice
    the time that the steepest slope takes to the farthest channel of a
    window; that is what the results of each part lack.

    With $d$ the samples and $M$ the channels of a window that have a sample,
    the semblance of the slope $p$ at the channel $x$ and the time $t$ is

    $$
    S(p) = \frac{\sum_{\tau} \big(\sum_{k} d(x + k, t + \tau + p k)\big)^2}
    {\sum_{\tau} M \sum_{k} d(x + k, t + \tau + p k)^2}
    $$

    with $k$ (m) and $\tau$ (s) over the window. The slopes tried are so
    close that the farthest channel of a window moves by a sample at most
    from one to the next; a parabola through the best and its two neighbours
    gives the slope between them.

    Samples between two are interpolated linearly, which weakens white noise
    most halfway between them. In records that are not filtered, slopes so
    lean towards half a sample per channel, by some tenths of a sample where
    the noise is strong; in records filtered to the band of the arrivals
    they do not.

    An arrival that moves by more than half a period from one channel to the
    next, $f\,|p|\,\Delta x > 1/2$ for the frequency $f$ and the channel
    spacing $\Delta x$, nearly fits a slope that is $1/(f \Delta x)$ less
    too, the better the narrower its band. Then only a range that holds one
    of the two tells which is right.

    Examples
    --------
    ```python
    import seis
    import seis.waveform as wf

    patch = seis.spool("das.h5")[0].pass_filter(time=(1.0, 4.0))
    found = wf.local_slopes(patch, -1e-3, 1e-3, distance=160.0, time=0.3)
    sure = found.slopes.data[found.semblance.data > 0.5]  # (s/m)
    ```
    """
    options = (slope_min, slope_max, samples, dim)
    if isinstance(waveforms, Patch):
        return LocalSlopes(*_of_patch(waveforms, *options))
    found = [_of_patch(patch, *options) for patch in spool(waveforms)]
    _warn.if_none(found, "waveforms: there are none", MissingWaveformWarning)
    slopes, semblance = (Spool([one[k] for one in found]) for k in (0, 1))
    return LocalSlopes(slopes, semblance)


def _of_patch(
    patch: Patch, slope_min: float, slope_max: float, samples: bool, dim: dict
) -> tuple[Patch, Patch]:
    """`local_slopes()` of one patch."""
    others = [name for name in patch.dims if name != "time"]
    if len(others) != 1 or patch.ndim != 2:
        raise ValueError(
            f"waveforms: its dimensions are {', '.join(patch.dims)}, not time and "
            "one other"
        )
    (across,) = others
    if set(dim) != {"time", across}:
        raise ValueError(
            f"local_slopes: give the window along {across} and time, as "
            f"{across}=..., time=..."
        )
    (dx, dt), (n_channels, n_samples) = zip(
        *(_window(patch, name, dim[name], samples) for name in (across, "time")),
        strict=True,
    )
    by_channel = patch.dims[0] == across
    slopes = float(slope_min), float(slope_max)
    scan = {
        "channel_step": dx,
        "sample_step": dt,
        "window_channels": n_channels,
        "window_samples": n_samples,
    }
    # (all that can be refused is, before a file is read)
    if patch.dtype.kind not in "fiu":
        raise ValueError(f"waveforms: samples of {patch.dtype}, not real numbers")
    shape = patch.shape if by_channel else patch.shape[::-1]
    _slopes.check_params(*shape, *slopes, **scan)
    data = np.asarray(patch.data if by_channel else patch.data.T)
    data = data.astype(np.float64, copy=False)
    found = _slopes.local_slopes(data, *slopes, **scan)
    slope, semblance = (
        _of(patch, found[name] if by_channel else found[name].T, units)
        for name, units in (("slope", "s/m"), ("semblance", None))
    )
    return slope, semblance


def _of(patch: Patch, data: np.ndarray, units: str | None) -> Patch:
    """What was measured at the samples of ``patch``, in ``units``."""
    # (these say what the samples there were)
    gone = ("data_id", "data_units", "data_type")
    attrs = {name: v for name, v in patch.attrs.items() if name not in gone}
    if units is not None:
        attrs["data_units"] = units
    return Patch(data, patch.coords, patch.dims, attrs)


def _window(patch: Patch, name: str, length, samples: bool) -> tuple[float, int]:
    """The step of a dimension (m or s) and the samples of a window along it."""
    coord = patch.get_coord(name)
    base = "s" if name == "time" else "m"
    step = _step(name, coord, base)
    size = patch.shape[patch.get_axis(name)]
    if samples:
        if not isinstance(length, numbers.Integral) or length % 2 == 0:
            raise ValueError(
                f"{name}: {length!r} is not an odd number of samples, which a "
                "window centred on one has"
            )
        count = int(length)
    else:
        number, units = length if isinstance(length, tuple | list) else (length, None)
        factor = _patch.scale(units or coord.units, base)
        if factor is None:
            raise ValueError(f"{name}: a window in {units}, not in {base}")
        # (a length of whole steps may be a rounding error above them)
        real = isinstance(number, numbers.Real)
        steps = number * factor / abs(step) if real else math.nan
        if not 0.0 < steps < math.inf:
            raise ValueError(f"{name}: {length!r} is not the length of a window")
        count = math.ceil(round(steps, 6))
        count += count % 2 == 0
    least = 1 if name == "time" else 3
    if not least <= count <= size:
        raise ValueError(
            f"{name}: a window of {length} is {count} samples, not {least} to the "
            f"{size} of the patch"
        )
    return step, count


def _step(name: str, coord: Coord, base: str) -> float:
    """That of an evenly sampled dimension, in ``base`` units."""
    if not coord.evenly_sampled:
        raise ValueError(
            f"waveforms: its {name} is not evenly spaced numbers; interpolate() makes "
            "records at uneven distances so"
        )
    factor = _patch.scale(coord.units, base)
    if factor is None:
        raise ValueError(f"waveforms: its {name} is in {coord.units}, not {base}")
    # (floats have no exact step)
    exact = coord.step_exact
    return factor * float(coord.step if exact is None else exact)
