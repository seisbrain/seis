"""Interpolation that keeps the amplitudes (`seis._seis.waveform.lanczos_at`)."""

from __future__ import annotations

import numpy as np

from seis._patch._response import _each
from seis._seis import patch as _bindings
from seis._seis import waveform as _waveform


def interpolate(patches, at: dict) -> list:
    """Each patch (of a `Spool`, or of a list of one) at other labels of its
    dimensions, as `Processing.interpolate()` takes them."""

    def read(patch):
        for dim, places in at.items():
            patch = _along(patch, dim, places)
        return patch

    return _each(patches, read)


def _along(patch, dim: str, places: tuple | None):
    old = patch.get_array(dim)
    if len(old) < 2 or not patch.get_coord(dim).evenly_sampled:
        raise ValueError(
            f"interpolate: {dim} has no evenly spaced labels, which "
            "method='lanczos' needs"
        )
    # (the linear step, which never runs, has the labels and coordinates)
    step = _bindings.Step.interpolate({dim: places})
    like = patch.set_backend("lazy")._run(step)
    new = like.get_array(dim)
    x = (new - old[0]) / (old[-1] - old[0]) * (len(old) - 1.0)  # in samples
    if len(x) and not (x.min() >= -1e-6 and x.max() <= len(old) - 1 + 1e-6):
        raise ValueError(
            f"interpolate: {dim} goes from {new.min()} to {new.max()}, beyond the "
            f"labels there are ({old.min()} to {old.max()}), and method='lanczos' "
            "does not go on past the ends"
        )

    def run(data: np.ndarray) -> np.ndarray:
        rows = np.moveaxis(data, axis, -1)
        out = np.empty((*rows.shape[:-1], len(x)), dtype)
        for k in np.ndindex(rows.shape[:-1]):
            # (zeros are taken past the ends: without the mean they are no step)
            finite = rows[k][np.isfinite(rows[k])]
            mean = finite.mean(dtype=np.float64) if len(finite) else np.float64(0)
            out[k] = _waveform.lanczos_at(rows[k] - mean, x) + mean
        return np.moveaxis(out, -1, axis)

    axis, dtype = patch.get_axis(dim), str(like.dtype)
    attrs = dict(like.attrs)
    *before, last = attrs["history"]
    attrs["history"] = [*before, last.replace("'linear'", "'lanczos'", 1)]
    made = patch._raw.computed("interpolate", attrs, dtype, run, like._raw)
    return type(patch)._of(made)
