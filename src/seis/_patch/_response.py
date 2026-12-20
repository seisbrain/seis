"""The response removal of a patch: each channel as a trace for
`seis.waveform._response`, found in the inventory by its codes."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np

from seis._patch import _convert
from seis._seis import patch as _bindings
from seis.exceptions import _Unrecognised

#: What each output is, where a channel records ground motion.
_OUTPUTS = {
    "DISP": ("m", "displacement"),
    "VEL": ("m/s", "velocity"),
    "ACC": ("m/s^2", "acceleration"),
}


def _check(inventory, output, *, stages, **options):
    """Refuse what no patch is processed with, before one is read: by name
    what a trace's method gives to ObsPy's code."""
    from seis.waveform import _response

    for name in ("zero_mean", "taper"):
        if not isinstance(options[name], bool | np.bool_):
            raise TypeError(f"{name}: {options[name]!r} is neither True nor False")
    if (limits := options.pop("pre_filt")) is not None and np.shape(limits) != (4,):
        raise ValueError(f"pre_filt: {limits!r} is not four frequencies")
    del options["zero_mean"]
    _response._check(output, pre_filt=limits, kwargs=stages, **options)
    _response.check_inventory(inventory)
    if inventory is None:
        raise TypeError("remove_response: an inventory is needed, got None")


def remove_response(patches, inventory, output, *, stages, **options) -> list:
    """Each patch without the responses of its channels: of a `Spool`, or
    of a list with one. What cannot be taken of a spool names its patch. The
    responses are found now; the samples may wait, as those of every step."""
    from seis.waveform import _response

    try:
        _check(inventory, output, stages=stages, **options)
        held = []
        for k, patch in enumerate(patches):
            try:
                held.append(_traces(patch))
            except (OSError, TypeError, ValueError) as error:
                if isinstance(patches, list):
                    raise
                raise _bindings.of_patch(k, error) from None
        removal = _response.Removal(
            [trace for traces in held for trace in traces],
            inventory,
            output,
            kwargs=stages,
            stacklevel=5,
            **options,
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
    made, first = [], 0
    for patch, traces in zip(patches, held, strict=True):
        moves = all(removal.motion[first : first + len(traces)])
        run = partial(removal, first)
        made.append(
            _made(patch, run, named if moves else ("", ""), f"remove_response({call})")
        )
        first += len(traces)
    return made


def _traces(patch) -> list:
    """The channels of a patch, as `seis.waveform._response` takes them."""
    if not patch.size:
        raise ValueError("remove_response: the patch has no samples")
    codes, time = _convert.channels(patch, "remove_response")
    # (the interval of a trace of this patch, to the bit; that of the rate
    # which a file states, so files of one clock that drifts share a spectrum)
    stats = SimpleNamespace(
        starttime=_convert.start(time),
        delta=1.0 / patch._raw.rate,
        npts=len(time),
    )
    ids = map(".".join, zip(*(codes[c] for c in _convert.CODES), strict=True))
    return [SimpleNamespace(id=name, stats=stats) for name in ids]


def _made(patch, removal, named: tuple[str, str], call: str):
    """The patch of what ``removal`` makes of each channel, in the units and
    of the type ``named``."""
    # (the samples are others: the id that names them goes)
    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    attrs["data_units"], attrs["data_type"] = named
    attrs["history"] = [*(attrs.get("history") or ()), call]
    axis = patch.get_axis("time")

    def run(data: np.ndarray) -> np.ndarray:
        rows = removal(np.atleast_2d(data if axis == data.ndim - 1 else data.T))
        out = rows[0] if data.ndim == 1 else np.stack(rows, axis=1 - axis)
        # (a polynomial response leaves float32 samples in float32)
        return out.astype(np.float64, copy=False)

    return type(patch)._of(patch._raw.computed("remove_response", attrs, run))
