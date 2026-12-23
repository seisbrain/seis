"""The ridges of dispersion images, behind `seis.surface.pick_dispersion()`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from seis._patch import spool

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
#: From this part of its strength on, another ridge may as well be the curve.
RIVAL = 0.5
#: Repeats are left out in turn from so many on, in at most so many groups.
REPEATS, GROUPS = 3, 20
#: The error that repeats have in common, as a part of the width of a peak.
SHARED = 0.03

#: Why a period has no velocity, as the warnings say it.
REASONS = {
    "short": "waves shorter than min_wavelength, {shortest:.3g} m",
    "long": "waves longer than max_wavelength, {longest:.3g} m",
    "low": "the highest peak is below min_height",
    "none": "no curve was followed there",
}


# --------------------------------------------------------------------- images


def read(given) -> SimpleNamespace:
    """
    The images of a patch or of a spool's patches: their sums in ``groups`` of
    neighbours (group, frequency, slowness), with the ``counts`` of these, the
    ``length`` and ``spacing`` of the line (NaN where not stated) and the
    ``attrs`` of the first. Frequencies and slownesses increase.
    """
    patches = spool(given)
    if not len(patches):
        raise ValueError("image: holds no patches")
    first = patches[0]
    along = "period" if "period" in first.dims else "frequency"
    if not {along, "velocity"} <= set(first.dims):
        raise ValueError(
            "image: needs the dimensions velocity and frequency or period, got "
            f"{first.dims}"
        )
    velocity, label = (_labels(first, name) for name in ("velocity", along))
    if not (velocity > 0).all():
        raise ValueError("image: its velocities must be positive")
    usable = np.flatnonzero((label > 0) & np.isfinite(label))
    frequency = label[usable] if along == "frequency" else 1.0 / label[usable]
    rising = np.argsort(frequency)
    if len(velocity) < 3 or len(usable) < FEWEST:
        raise ValueError(f"image: needs 3 velocities and {FEWEST} periods, or more")
    fast = np.argsort(velocity)[::-1]

    sizes, lengths, spacings = [], [], []
    for patch in patches:
        for name, expected in (("velocity", velocity), (along, label)):
            if name not in patch.dims or not np.array_equal(
                _labels(patch, name), expected
            ):
                raise ValueError(f"image: its patches must have the same {name}")
        sizes.append(patch.size // (len(velocity) * len(label)))
        lengths.append(patch.attrs.get("line_length") or np.nan)
        spacings.append(patch.attrs.get("line_spacing") or np.nan)
    total = sum(sizes)
    if not total:
        raise ValueError("image: holds no images")
    counts = np.zeros(min(total, GROUPS), dtype=np.int64)
    sums = np.zeros((len(counts), len(usable), len(fast)))
    done = 0
    for patch, size in zip(patches, sizes, strict=True):
        axes = [patch.get_axis(along), patch.get_axis("velocity")]
        data = np.moveaxis(patch.data, axes, [-2, -1])
        data = data.reshape(size, len(label), len(velocity))
        data = data[:, usable[rising]][:, :, fast]
        if np.iscomplexobj(data) or not np.isfinite(data).all():
            raise ValueError("image: its values must be finite and real")
        if patch.attrs.get("data_units") != "dimensionless":
            highest = data.max(axis=2, keepdims=True)
            data = data / np.where(highest > 0, highest, 1.0)
        for one in data:
            group = done * len(counts) // total
            sums[group] += one
            counts[group] += 1
            done += 1
    return SimpleNamespace(
        groups=sums,
        counts=counts,
        frequency=frequency[rising],
        slowness=1.0 / velocity[fast],
        length=float(np.min(lengths)),
        spacing=float(np.max(spacings)),
        attrs=dict(first.attrs),
    )


def _labels(patch, name) -> np.ndarray:
    """The labels of a dimension of an image."""
    x = np.asarray(patch.get_array(name))
    if x.dtype.kind not in "iuf":
        raise ValueError(f"image: {name} must hold numbers")
    return x.astype(np.float64)


def widths(image, slowness) -> np.ndarray:
    """The width of the highest peak of each frequency, as a line of sensors has
    it (one over its length and the frequency): 0.8 of that at half its height."""
    out = np.empty(len(image))
    for j, y in enumerate(image):
        at = np.argmax(y)
        low = np.flatnonzero(y < 0.5 * y[at])
        left = low[low < at].max(initial=0)
        right = low[low > at].min(initial=len(y) - 1)
        out[j] = 0.8 * (slowness[right] - slowness[left])
    return out


# --------------------------------------------------------------------- ridges


def peaks(image, slowness) -> SimpleNamespace:
    """The peaks of an image (frequency, slowness), in order of frequency: the
    ``row`` of each, its ``slowness`` and its ``height``, by the parabola through
    the three values about it."""
    low, y, high = image[:, :-2], image[:, 1:-1], image[:, 2:]
    least = LEAST * image.max(axis=1, keepdims=True)
    row, at = np.nonzero((y > low) & (y >= high) & (y >= least))
    at = at + 1
    before, after = np.diff(slowness)[[at - 1, at]]
    top = image[row, at]
    rise = (top - image[row, at - 1]) / before
    fall = (image[row, at + 1] - top) / after
    bend = (fall - rise) / (before + after)
    slope = rise + bend * before
    off = -slope / (2.0 * bend)
    return SimpleNamespace(
        row=row, slowness=slowness[at] + off, height=top + 0.5 * slope * off
    )


def follow(found, frequency, width) -> list[np.ndarray]:
    """The ridges: rows of ``found`` that follow from frequency to frequency.

    ``width`` is that of a peak of each frequency, in slowness."""
    live, done = [], []
    first = np.searchsorted(found.row, np.arange(len(frequency) + 1))
    for j in range(len(frequency)):
        here = np.arange(first[j], first[j + 1])
        pairs = []
        for n, ridge in enumerate(live):
            guess = _ahead(found, ridge, j)
            off = np.abs(found.slowness[here] - guess)
            near = off < OF_WIDTH * width[j] + OF_SLOWNESS * guess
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


def _ahead(found, ridge, j) -> float:
    """The slowness a ridge leads to at frequency ``j``: along its last four."""
    last = found.slowness[ridge[-1]]
    if len(ridge) < 4:
        return last
    back = ridge[-4]
    ran = found.row[ridge[-1]] - found.row[back]
    return last + (last - found.slowness[back]) / ran * (j - found.row[ridge[-1]])


def strongest(found, ridges, frequency) -> tuple[np.ndarray, np.ndarray | None]:
    """The ridge with the largest heights over the logarithm of the frequency,
    and the next one with half its frequencies or more in common with it, if that
    is at least half as strong."""
    span = np.gradient(np.log(frequency))
    strength = np.array([np.sum(found.height[r] * span[found.row[r]]) for r in ridges])
    first, *others = np.argsort(-strength, kind="stable")
    for n in others:
        if strength[n] < RIVAL * strength[first]:
            break
        if np.isin(found.row[ridges[n]], found.row[ridges[first]]).mean() >= 0.5:
            return ridges[first], ridges[n]
    return ridges[first], None


def through(found, ridges, frequency, width, points) -> tuple[np.ndarray, list]:
    """The peaks of the ridges that pass the ``points`` (period, velocity), the
    nearest first where two share a frequency, and the points that none passes."""
    passing, lost = [], []
    for period, velocity in points:
        f = 1.0 / period
        near = [(np.inf, -1)]
        for n, ridge in enumerate(ridges):
            band = frequency[found.row[ridge]]
            if 0.95 * band[0] <= f <= 1.05 * band[-1]:
                at = np.interp(f, band, found.slowness[ridge])
                near.append((abs(at * velocity - 1.0), n))
        off, n = min(near)
        if off < 0.05 + OF_WIDTH * np.interp(f, frequency, width) * velocity:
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
    The curve of the mean of the ``images`` of `read()`: its ``table``; ``why``
    each period of the images has no velocity ("" for one); the points of the
    guide that are ``lost``; the middle (period, velocity) of a ``rival`` at
    least half as strong, or None; and whether the image is too ``coarse`` for its
    peak at each row.
    """
    frequency, slowness = images.frequency, images.slowness
    sums, total = images.groups.sum(axis=0), images.counts.sum()
    mean = sums / total
    if np.isfinite(images.length):
        width = 1.0 / (images.length * frequency)
    else:
        width = widths(mean, slowness)
    found = peaks(mean, slowness)
    wave = 1.0 / (found.slowness * frequency[found.row])
    why = np.full(len(wave), "none", dtype=object)
    why[found.height < options.min_height] = "low"
    why[wave > options.longest], why[wave < options.shortest] = "long", "short"
    left = np.full(len(frequency), "none", dtype=object)
    rising = np.argsort(found.height)
    left[found.row[rising]] = why[rising]  # (that of the highest peak stays)
    found = SimpleNamespace(**{k: x[why == "none"] for k, x in vars(found).items()})

    ridges, lost, rival = follow(found, frequency, width), [], None
    if options.guide is not None:
        at, lost = through(found, ridges, frequency, width, options.guide)
    elif ridges:
        at, other = strongest(found, ridges, frequency)
        if other is not None:
            middle = other[len(other) // 2]
            rival = 1.0 / frequency[found.row[middle]], 1.0 / found.slowness[middle]
    else:
        at = np.empty(0, dtype=np.int64)
    at = at[::-1]  # (periods increase)
    row, s, height = found.row[at], found.slowness[at], found.height[at]
    width = width[row]
    if len(images.counts) >= REPEATS and len(row):
        error = _without_each(images, sums, row, s)
    elif np.isfinite(images.length + images.spacing):
        error = width * _of_phases(height, 1.0 + images.length / images.spacing)
    else:
        error = width / 1.6  # (half of that at half its height)
    left[row] = ""
    table = pd.DataFrame(
        {
            "period": 1.0 / frequency[row],
            "velocity": 1.0 / s,
            "uncertainty": np.hypot(error, SHARED * width) / s**2,
            "height": height,
            "n_wavelengths": images.length * frequency[row] * s,
        }
    )
    apart = np.interp(s, slowness[1:], np.diff(slowness))
    coarse = apart > 0.5 * width
    return SimpleNamespace(table=table, why=left, lost=lost, rival=rival, coarse=coarse)


def _of_phases(height, channels) -> np.ndarray:
    """The error of a peak, as a part of its width: that of the slope of a line
    through the phases of the channels, whose variance is -2 ln(height)."""
    variance = -2.0 * np.log(np.clip(height, 1e-3, 1.0))
    return np.sqrt(12.0 * variance / channels) / (2.0 * np.pi)


def _without_each(images, sums, row, slowness) -> np.ndarray:
    """The error of the picks by the jackknife: the peak nearest to each in the
    mean of the images without one group, for each group."""
    found = []
    for group, count in zip(images.groups, images.counts, strict=True):
        rest = peaks((sums - group) / (images.counts.sum() - count), images.slowness)
        off = rest.slowness - slowness[:, None]
        nearest = np.where(rest.row == row[:, None], np.abs(off), np.inf).argmin(axis=1)
        found.append(off[np.arange(len(row)), nearest])
    found, n = np.array(found), len(found)
    return np.sqrt((n - 1) / n * ((found - found.mean(axis=0)) ** 2).sum(axis=0))
