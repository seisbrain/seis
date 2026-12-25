"""The ridges of dispersion images, behind `seis.surface.pick_dispersion()`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from seis._patch import spool
from seis._seis import patch as _bindings

#: The least height of a peak, as a part of the highest at its frequency: side
#: lobes of an even line reach 0.22.
LEAST = 0.3
#: How far a peak may lie from where its ridge leads: a part of the width of a
#: peak and of the slowness itself.
OF_WIDTH, OF_SLOWNESS = 0.5, 0.02
#: Frequencies a ridge may miss in a row, and what it needs of them.
MISSED, FEWEST, OCTAVES = 2, 4, 0.4
#: The wavelengths a line can tell: from so many times its spacing to this part
#: of its length.
SHORTEST, LONGEST = 2.0, 1.0 / 3.0
#: From this part of its mean height on, another ridge may as well be the curve.
RIVAL = 0.5
#: The error that the height doesn't tell, as a part of the width of a peak.
UNTOLD = 0.03

#: The columns of a curve, and their types.
COLUMNS = {
    **dict.fromkeys(("wave", "velocity_type"), "str"),
    "mode": np.int64,
    **dict.fromkeys(("period", "velocity", "uncertainty", "height"), np.float64),
    "n_wavelengths": np.float64,
}

#: Why a period has no velocity, as the warnings say it.
REASONS = {
    "short": "of waves shorter than {shortest:.3g} m (wavelength_min)",
    "long": "of waves longer than {longest:.3g} m (wavelength_max)",
    "low": "with no peak above {min_height:.3g} (min_height)",
    "none": "off the curve",
}


# --------------------------------------------------------------------- images


def read(given) -> SimpleNamespace | None:
    """
    The ``mean`` (frequency, slowness) of the images of a patch or of a spool's
    patches, with the ``length`` and ``spacing`` of the line (NaN where not
    stated), whether the values are ``coherent``, how well the channels agree,
    and the ``wave`` and ``velocity_type`` that are stated, or None. Frequencies
    and slownesses increase. None without a patch.
    """
    patches = spool(given)
    if not len(patches):
        return None
    first = patches[0]
    along = "period" if "period" in first.dims else "frequency"
    if not {along, "velocity"} <= set(first.dims):
        raise ValueError(
            "image: needs the dimensions velocity and frequency or period, got "
            f"{first.dims}"
        )
    to = {"velocity": "m/s", along: "s" if along == "period" else "Hz"}
    velocity, label = (_labels(first, name, unit) for name, unit in to.items())
    if not (velocity > 0).all():
        raise ValueError("image: its velocities must be positive")
    usable = np.flatnonzero((label > 0) & np.isfinite(label))
    frequency = label[usable] if along == "frequency" else 1.0 / label[usable]
    rising = np.argsort(frequency)
    if len(velocity) < 3 or len(usable) < FEWEST:
        raise ValueError(f"image: needs 3 velocities and {FEWEST} periods, or more")
    fast = np.argsort(velocity)[::-1]

    lengths, spacings = [], []
    for patch in patches:
        for name, expected in (("velocity", velocity), (along, label)):
            if name not in patch.dims or not (
                patch.get_coord(name).shape == expected.shape
                and np.allclose(_labels(patch, name, to[name]), expected, atol=0.0)
            ):
                raise ValueError(f"image: its patches must have the same {name}")
        lengths.append(patch.attrs.get("line_length") or np.nan)
        spacings.append(patch.attrs.get("line_spacing") or np.nan)
    stated = {}
    for name in ("wave", "velocity_type"):
        values = {patch.attrs.get(name) or None for patch in patches} - {None}
        if len(values) > 1:
            raise ValueError(f"image: its patches must have the same {name}")
        stated[name] = values.pop() if values else None
    # (DASCore's images state no coherence, but have a unit where it is none)
    coherent = all(
        patch.attrs.get("coherence", patch.attrs.get("data_units") == "dimensionless")
        for patch in patches
    )
    total, count = np.zeros((len(usable), len(fast))), 0
    for patch in patches:
        axes = [patch.get_axis(along), patch.get_axis("velocity")]
        data = np.moveaxis(patch.data, axes, [-2, -1])
        data = data.reshape(np.prod(data.shape[:-2], dtype=int), *data.shape[-2:])
        data = data[:, usable[rising]][:, :, fast]
        if np.iscomplexobj(data) or not np.isfinite(data).all():
            raise ValueError("image: its values must be finite and real")
        if not coherent:
            highest = data.max(axis=2, keepdims=True)
            data = data / np.where(highest > 0, highest, 1.0)
        total += data.sum(axis=0)
        count += len(data)
    if not count:
        raise ValueError("image: holds no images")
    return SimpleNamespace(
        mean=total / count,
        frequency=frequency[rising],
        slowness=1.0 / velocity[fast],
        length=float(np.min(lengths)),
        spacing=float(np.max(spacings)),
        coherent=coherent,
        **stated,
    )


def _labels(patch, name, to) -> np.ndarray:
    """The labels of a dimension of an image, in the unit ``to``."""
    x = np.asarray(patch.get_array(name))
    if x.dtype.kind not in "iuf":
        raise ValueError(f"image: {name} must hold numbers")
    units = patch.get_coord(name).units
    factor = _bindings.scale(units, to)
    if factor is None:
        raise ValueError(f"image: {name} must be in {to} or a like unit, not {units}")
    return x.astype(np.float64) * factor


def widths(image, slowness, found) -> np.ndarray:
    """The width of each peak, as a line of sensors has it (one over its length
    and the frequency): 0.8 of that at half its height."""
    out = np.empty(len(found.row))
    for n, (row, at, height) in enumerate(
        zip(found.row, found.at, found.height, strict=True)
    ):
        low = np.flatnonzero(image[row] < 0.5 * height)
        left = low[low < at].max(initial=0)
        right = low[low > at].min(initial=len(slowness) - 1)
        out[n] = 0.8 * (slowness[right] - slowness[left])
    return out


# --------------------------------------------------------------------- ridges


def peaks(image, slowness) -> SimpleNamespace:
    """The peaks of an image (frequency, slowness), in order of frequency: the
    ``row`` of each and the place ``at`` which it is highest, its ``slowness`` and
    its ``height``. These are of the parabola through the three values about it
    where they are evenly spaced, in velocity or slowness, or else of the highest."""
    low, y, high = image[:, :-2], image[:, 1:-1], image[:, 2:]
    least = LEAST * image.max(axis=1, keepdims=True)
    row, at = np.nonzero((y > low) & (y >= high) & (y >= least))
    at = at + 1
    before, after = np.diff(slowness)[[at - 1, at]]
    # (to a thousandth, as float32 labels are rounded)
    even = np.isclose(before, after, rtol=1e-3, atol=0.0)
    even |= np.isclose(*np.diff(1.0 / slowness)[[at - 1, at]], rtol=1e-3, atol=0.0)
    top = image[row, at]
    rise = (top - image[row, at - 1]) / before
    fall = (image[row, at + 1] - top) / after
    bend = (fall - rise) / (before + after)
    slope = rise + bend * before
    off = np.where(even, -slope / (2.0 * bend), 0.0)
    return SimpleNamespace(
        row=row, at=at, slowness=slowness[at] + off, height=top + 0.5 * slope * off
    )


def follow(found, frequency) -> list[np.ndarray]:
    """The ridges: rows of ``found`` that follow from frequency to frequency."""
    live, done = [], []
    first = np.searchsorted(found.row, np.arange(len(frequency) + 1))
    for j in range(len(frequency)):
        here = np.arange(first[j], first[j + 1])
        pairs = []
        for n, ridge in enumerate(live):
            guess = _ahead(found, ridge, frequency, j)
            off = np.abs(found.slowness[here] - guess)
            near = off < OF_WIDTH * found.width[here] + OF_SLOWNESS * guess
            pairs += [(off[k], n, here[k]) for k in np.flatnonzero(near)]
        grown, used = set(), set()
        for _, n, peak in sorted(pairs):
            if n not in grown and peak not in used:
                live[n].append(peak)
                grown.add(n)
                used.add(peak)
        gone = [j - found.row[ridge[-1]] > MISSED for ridge in live]
        done += [ridge for ridge, over in zip(live, gone, strict=True) if over]
        live = [ridge for ridge, over in zip(live, gone, strict=True) if not over]
        live += [[peak] for peak in here if peak not in used]
    ridges = [np.array(ridge) for ridge in done + live if len(ridge) >= FEWEST]
    ends = [frequency[found.row[ridge[[0, -1]]]] for ridge in ridges]
    return [r for r, (a, b) in zip(ridges, ends, strict=True) if b >= a * 2**OCTAVES]


def _ahead(found, ridge, frequency, j) -> float:
    """The slowness a ridge leads to at frequency ``j``: along its last four."""
    last = found.slowness[ridge[-1]]
    if len(ridge) < 4:
        return last
    back, end = frequency[found.row[[ridge[-4], ridge[-1]]]]
    ran = (frequency[j] - end) / (end - back)
    return last + (last - found.slowness[ridge[-4]]) * ran


def strongest(found, ridges, frequency) -> tuple[np.ndarray, np.ndarray | None]:
    """The ridge with the largest heights over the logarithm of the frequency,
    and the first of the others, in that order, that is at least half as high."""
    span = np.gradient(np.log(frequency))
    strength = np.array([np.sum(found.height[r] * span[found.row[r]]) for r in ridges])
    first, *others = (ridges[n] for n in np.argsort(-strength, kind="stable"))
    least = RIVAL * found.height[first].mean()
    return first, next((r for r in others if found.height[r].mean() >= least), None)


def through(found, ridges, frequency, points) -> tuple[np.ndarray, list]:
    """The peaks of the ridges that pass the ``points`` (period, velocity), the
    nearest first where two share a frequency, and the points that none passes."""
    passing, lost = [], []
    for period, velocity in points:
        f = 1.0 / period
        near = [(np.inf, -1, 0.0)]
        for n, ridge in enumerate(ridges):
            band = frequency[found.row[ridge]]
            if 0.95 * band[0] <= f <= 1.05 * band[-1]:
                at = np.interp(f, band, found.slowness[ridge])
                width = np.interp(f, band, found.width[ridge])
                near.append((abs(at * velocity - 1.0), n, width))
        off, n, width = min(near)
        if off < 0.05 + OF_WIDTH * width * velocity:
            passing.append((off, n))
        else:
            lost.append((period, velocity))
    curve = np.full(len(frequency), -1)
    for _, n in sorted(passing, reverse=True):
        curve[found.row[ridges[n]]] = ridges[n]
    return curve[curve >= 0], lost


# ---------------------------------------------------------------------- curve


def pick(images, options) -> SimpleNamespace:
    """
    The curve of the ``images`` of `read()`: its ``table``; ``why`` each period of
    the images has no velocity ("" for one); the points of the guide that are
    ``lost``; the middle (period, velocity) of a ``rival`` at least half as
    high, or None; and whether the image is too ``coarse`` for its peak at each
    row.
    """
    frequency, slowness = images.frequency, images.slowness
    found = peaks(images.mean, slowness)
    if np.isfinite(images.length):
        found.width = 1.0 / (images.length * frequency[found.row])
    else:
        found.width = widths(images.mean, slowness, found)
    wave = 1.0 / (found.slowness * frequency[found.row])
    why = np.full(len(wave), "none", dtype=object)
    why[found.height < options.min_height] = "low"
    why[wave > options.longest], why[wave < options.shortest] = "long", "short"
    left = np.full(len(frequency), "none", dtype=object)
    rising = np.argsort(found.height)
    left[found.row[rising]] = why[rising]  # (that of the highest peak stays)
    found = SimpleNamespace(**{k: x[why == "none"] for k, x in vars(found).items()})

    ridges, lost, rival = follow(found, frequency), [], None
    if options.guide is not None:
        at, lost = through(found, ridges, frequency, options.guide)
    elif ridges:
        at, other = strongest(found, ridges, frequency)
        if other is not None:
            middle = other[len(other) // 2]
            rival = 1.0 / frequency[found.row[middle]], 1.0 / found.slowness[middle]
    else:
        at = np.empty(0, dtype=np.int64)
    at = at[::-1]  # (periods increase)
    row, s, height = found.row[at], found.slowness[at], found.height[at]
    width = found.width[at]
    if images.coherent and np.isfinite(images.length + images.spacing):
        # that of a line's slope through phases whose variance is -2 ln(height)
        channels = 1.0 + images.length / images.spacing
        variance = -2.0 * np.log(np.clip(height, 1e-3, 1.0))
        error = width * np.sqrt(12.0 * variance / channels) / (2.0 * np.pi)
    else:
        error = width / 1.6  # (half of that at half its height)
    left[row] = ""
    table = pd.DataFrame(
        {
            "period": 1.0 / frequency[row],
            "velocity": 1.0 / s,
            "uncertainty": np.hypot(error, UNTOLD * width) / s**2,
            "height": height,
            "n_wavelengths": images.length * frequency[row] * s,
        }
    )
    apart = np.interp(s, slowness[1:], np.diff(slowness))
    coarse = apart > 0.5 * width
    return SimpleNamespace(table=table, why=left, lost=lost, rival=rival, coarse=coarse)
