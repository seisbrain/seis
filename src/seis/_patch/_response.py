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


def remove_response(patch, inventory, output, *, stages, **options):
    from seis.waveform import _response

    _response.check_inventory(inventory)
    if inventory is None:
        raise TypeError("remove_response: an inventory is needed, got None")
    if not patch.size:
        raise ValueError("remove_response: the patch has no samples")
    rows, codes, time = _convert.channels(patch, "remove_response")
    stats = SimpleNamespace(
        starttime=_convert.start(time), delta=float(time.step_exact)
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
            "remove_response: the inventory, water_level, pre_filt, taper_fraction "
            "or a stage is of a type it does not take"
        ) from None
    units, kind = _OUTPUTS.get(output.upper(), ("", "")) if motion else ("", "")
    # (the samples are others: the id that names them goes)
    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    attrs |= {"data_units": units, "data_type": kind}
    given = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in given)
    attrs["history"] = [*(attrs.get("history") or ()), f"remove_response({call})"]
    axis = patch.get_axis("time")
    data = out[0] if patch.ndim == 1 else np.stack(out, axis=1 - axis)
    return type(patch)(data, patch.coords, patch.dims, attrs)
