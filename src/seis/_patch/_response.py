"""The response removal of a patch: each channel as a trace for
`seis.waveform._response`, found in the inventory by its codes."""

from __future__ import annotations

from itertools import chain, islice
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


def remove_response(patches, inventory, output, *, stages, **options) -> list:
    """Each patch without the responses of its channels."""
    from seis.waveform import _response

    _check(options["zero_mean"], options["taper"], options["pre_filt"])
    _response.check_inventory(inventory)
    if inventory is None:
        raise TypeError("remove_response: an inventory is needed, got None")
    held = [_traces(patch) for patch in patches]
    traces = list(chain.from_iterable(held))
    try:
        out, motion = _response.deconvolved(
            traces, inventory, output, kwargs=stages, stacklevel=5, **options
        )
    except _Unrecognised:
        raise TypeError(
            "remove_response: water_level, pre_filt and taper_fraction are numbers, "
            "start_stage and end_stage whole ones, and the inventory one of ObsPy's "
            "or seis's"
        ) from None
    given = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in given)
    # (with stages left in, a result is in none of the units of an output)
    whole = stages.get("end_stage") is None
    named = _OUTPUTS.get(output.upper(), ("", "")) if whole else ("", "")
    made, found = [], iter(zip(out, motion, strict=True))
    for patch, own in zip(patches, held, strict=True):
        rows, ground = zip(*islice(found, len(own)), strict=True)
        units = named if all(ground) else ("", "")
        made.append(_made(patch, rows, units, f"remove_response({call})"))
    return made


def _traces(patch) -> list:
    """The channels of a patch, as `seis.waveform._response` takes them."""
    if not patch.size:
        raise ValueError("remove_response: the patch has no samples")
    rows, codes, time = _convert.channels(patch, "remove_response")
    # (the interval of a trace of this patch, to the bit)
    stats = SimpleNamespace(
        starttime=_convert.start(time), delta=1.0 / float(1 / time.step_exact)
    )
    ids = map(".".join, zip(*(codes[c] for c in _convert.CODES), strict=True))
    return [
        SimpleNamespace(id=name, data=row, stats=stats)
        for name, row in zip(ids, rows, strict=True)
    ]


def _made(patch, rows: tuple, named: tuple[str, str], call: str):
    """The patch of these channels, in the units and of the type ``named``."""
    # (the samples are others: the id that names them goes)
    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    attrs["data_units"], attrs["data_type"] = named
    attrs["history"] = [*(attrs.get("history") or ()), call]
    axis = patch.get_axis("time")
    data = rows[0] if patch.ndim == 1 else np.stack(rows, axis=1 - axis)
    # (a polynomial response leaves float32 samples in float32)
    data = data.astype(np.float64, copy=False)
    return type(patch)(data, patch.coords, patch.dims, attrs)
