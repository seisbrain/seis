"""Processing along time under ObsPy's names: `patch.tr`."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from seis._patch._patch import Patch

_TRENDS = {"linear": "linear", "constant": "constant", "demean": "constant"}


class TraceMethods:
    """
    Methods of ObsPy's ``Trace`` on a patch, reached as ``patch.tr``.

    `Patch.tr` says what they do and how they differ from ObsPy's.
    """

    __slots__ = ("_patch",)

    def __init__(self, patch: Patch):
        self._patch = patch

    def filter(
        self,
        type: str,
        *,
        freqmin: float | None = None,
        freqmax: float | None = None,
        freq: float | None = None,
        corners: int = 4,
        zerophase: bool = False,
    ) -> Patch:
        """
        Filter with a Butterworth filter, which delays the signal.

        Parameters
        ----------
        type : {"bandpass", "lowpass", "highpass"}
            The band to keep. For one to take out, see
            `Patch.notch_filter()`.
        freqmin, freqmax : float
            The limits of ``"bandpass"`` (Hz).
        freq : float
            The limit of ``"lowpass"`` and ``"highpass"`` (Hz).
        corners : int, default 4
            The order of the filter.
        zerophase : False
            Nothing else is taken. `Patch.pass_filter()` runs forward and
            back; it differs from ObsPy near the ends, which it pads.

        Returns
        -------
        Patch
            The filtered samples.
        """
        if zerophase:
            raise ValueError(
                "zerophase: patch.tr.filter runs forward only; for a filter that "
                "shifts no phase use patch.pass_filter(time=(freqmin, freqmax))"
            )
        limits = {"freqmin": freqmin, "freqmax": freqmax, "freq": freq}
        given = {name for name, value in limits.items() if value is not None}
        for name in sorted(given):
            value = limits[name]
            if not (isinstance(value, Real) and math.isfinite(value)):
                raise ValueError(f"{name}: {value!r} is not a finite number")
        bands = {
            "bandpass": ({"freqmin", "freqmax"}, (freqmin, freqmax)),
            "lowpass": ({"freq"}, (None, freq)),
            "highpass": ({"freq"}, (freq, None)),
        }
        if type not in bands:
            raise ValueError(f"type: {type!r} is not one of {', '.join(bands)}")
        needed, band = bands[type]
        if given != needed:
            raise TypeError(f"filter: {type!r} takes {' and '.join(sorted(needed))}")
        if self._patch.get_coord("time").units:
            band = tuple(None if x is None else (x, "Hz") for x in band)
        return self._patch.pass_filter(corners, False, time=band)

    def detrend(self, type: str) -> Patch:
        """
        Take a trend out of each channel.

        Parameters
        ----------
        type : {"linear", "constant", "demean"}
            The least-squares line, or the mean (under either name). There
            is no default: ObsPy's, ``"simple"``, is not here.

        Returns
        -------
        Patch
            The samples without it.
        """
        if type not in _TRENDS:
            raise ValueError(f"type: {type!r} is not one of {', '.join(_TRENDS)}")
        return self._patch.detrend("time", _TRENDS[type])

    def normalize(self) -> Patch:
        """
        Divide each channel by its largest magnitude.

        Returns
        -------
        Patch
            Samples between -1 and 1.
        """
        return self._patch.normalize("time", norm="max")

    def integrate(self) -> Patch:
        """
        Integrate up to each sample with the trapezoidal rule.

        Returns
        -------
        Patch
            The integral, in the units of ``time``.
        """
        return self._patch.integrate("time")

    def __repr__(self) -> str:
        return f"{self._patch!r}.tr"
