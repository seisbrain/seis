"""The response removal of a patch: each channel as a trace for
`seis.waveform._response`, found in the inventory by its codes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from seis._patch import _convert
from seis.exceptions import _Unrecognised

#: What each output is, where a channel records ground motion.
_OUTPUTS = {
    "DISP": ("m", "displacement"),
    "VEL": ("m/s", "velocity"),
    "ACC": ("m/s^2", "acceleration"),
}


def _check(zero_mean, taper, pre_filt):
    """Refuse by name what a trace's method gives to ObsPy's code."""
    for name, value in (("zero_mean", zero_mean), ("taper", taper)):
        if not isinstance(value, bool | np.bool_):
            raise TypeError(f"{name}: {value!r} is neither True nor False")
    if pre_filt is not None and np.shape(pre_filt) != (4,):
        raise ValueError(f"pre_filt: {pre_filt!r} is not four frequencies")


def remove_response(patch, inventory, output, *, stages, **options):
    from seis.waveform import _response

    _check(options["zero_mean"], options["taper"], options["pre_filt"])
    _response.check_inventory(inventory)
    if inventory is None:
        raise TypeError("remove_response: an inventory is needed, got None")
    if not patch.size:
        raise ValueError("remove_response: the patch has no samples")
    rows, codes, time = _convert.channels(patch, "remove_response")
    # (the interval of a trace of this patch, to the bit)
    stats = SimpleNamespace(
        starttime=_convert.start(time), delta=1.0 / float(1 / time.step_exact)
    )
    ids = map(".".join, zip(*(codes[c] for c in _convert.CODES), strict=True))
    traces = [
        SimpleNamespace(id=name, data=row, stats=stats)
        for name, row in zip(ids, rows, strict=True)
    ]
    try:
        out, motion = _response.deconvolved(
            traces, inventory, output, kwargs=stages, stacklevel=4, **options
        )
    except _Unrecognised:
        raise TypeError(
            "remove_response: water_level, pre_filt and taper_fraction are numbers, "
            "start_stage and end_stage whole ones, and the inventory one of ObsPy's "
            "or seis's"
        ) from None
    # (with stages left in, the result is in none of these units)
    whole = motion and stages.get("end_stage") is None
    units, kind = _OUTPUTS.get(output.upper(), ("", "")) if whole else ("", "")
    # (the samples are others: the id that names them goes)
    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    attrs |= {"data_units": units, "data_type": kind}
    given = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in given)
    attrs["history"] = [*(attrs.get("history") or ()), f"remove_response({call})"]
    axis = patch.get_axis("time")
    data = out[0] if patch.ndim == 1 else np.stack(out, axis=1 - axis)
    # (a polynomial response leaves float32 samples in float32)
    data = data.astype(np.float64, copy=False)
    return type(patch)(data, patch.coords, patch.dims, attrs)
