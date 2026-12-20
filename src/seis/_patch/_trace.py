"""Processing along time under ObsPy's names: `patch.tr`."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

from seis._seis import patch as _bindings

if TYPE_CHECKING:
    from seis._patch._processing import Processing

_TRENDS = {"linear": "linear", "constant": "constant", "demean": "constant"}


class TraceMethods[P: Processing]:
    """
    Methods of ObsPy's ``Trace`` on a patch or every patch of a spool,
    reached as ``patch.tr``.

    `Patch.tr` says what they do and how they differ from ObsPy's.
    """

    __slots__ = ("_patch",)

    def __init__(self, patch: P):
        self._patch = patch

    @property
    def sampling_rate(self) -> float:
        """
        Samples per second along ``time`` (Hz), of a patch.

        The patches of a spool each have their own: ``spool[0].tr.sampling_rate``.
        """
        get_coord = getattr(self._patch, "get_coord", None)
        if get_coord is None:
            raise AttributeError(
                "sampling_rate: the patches of a spool each have their own, as in "
                "spool[0].tr.sampling_rate"
            )
        time = get_coord("time")
        if time.units and not _bindings.same_units(time.units, "s"):
            raise ValueError(f"sampling_rate: the times are in {time.units}, not in s")
        # (times as numbers have a float step only)
        step = time.step if time.step_exact is None else time.step_exact
        if not step:
            raise ValueError("sampling_rate: the times are not evenly spaced")
        return float(1 / step)

    def filter(
        self,
        type: str,
        *,
        freqmin: float | None = None,
        freqmax: float | None = None,
        freq: float | None = None,
        corners: int = 4,
        zerophase: bool = False,
    ) -> P:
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
        Patch or Spool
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
            number = isinstance(value, Real) and not isinstance(value, bool)
            if not (number and math.isfinite(value)):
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
        return self._patch._run(_bindings.Step.filter(*band, corners))

    def detrend(self, type: str) -> P:
        """
        Take a trend out of each channel.

        Parameters
        ----------
        type : {"linear", "constant", "demean"}
            The least-squares line, or the mean (under either name). There
            is no default: ObsPy's, ``"simple"``, is not here.

        Returns
        -------
        Patch or Spool
            The samples without it.
        """
        if type not in _TRENDS:
            raise ValueError(f"type: {type!r} is not one of {', '.join(_TRENDS)}")
        return self._patch.detrend("time", _TRENDS[type])

    def normalize(self) -> P:
        """
        Divide each channel by its largest magnitude.

        Returns
        -------
        Patch or Spool
            Samples between -1 and 1.
        """
        return self._patch.normalize("time", norm="max")

    def integrate(self) -> P:
        """
        Integrate up to each sample with the trapezoidal rule.

        Returns
        -------
        Patch or Spool
            The integral, in the units of ``time``.
        """
        return self._patch.integrate("time")

    def __repr__(self) -> str:
        return f"{self._patch!r}.tr"
