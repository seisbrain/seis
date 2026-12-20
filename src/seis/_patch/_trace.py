"""Processing along time under ObsPy's names: `patch.tr`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from seis._patch._patch import Patch

_TRENDS = {"linear": "linear", "constant": "constant", "demean": "constant"}


class TraceMethods:
    """
    Methods of ObsPy's ``Trace`` on a patch, reached as ``patch.tr``.

    Each works along ``time`` on every channel at once, with ObsPy's names
    and results. A method of which a patch has only another version is not
    here: `Patch` has it under a name of its own. They differ from ObsPy's
    in this:

    - Integers are computed in float64, so they do not overflow, and
      float32 samples stay float32.
    - Missing samples (NaN) are left out of a mean, a trend or a maximum,
      and stay missing.
    - The sampling interval is that of the patch to the nanosecond.
    - A filter's limit at or above the Nyquist frequency is an error;
      ObsPy warns and filters without it.

    Examples
    --------
    ```python
    band = patch.tr.filter("bandpass", freqmin=1.0, freqmax=10.0)
    level = patch.tr.detrend("demean")
    ```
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
    ) -> Patch:
        """
        Filter with a Butterworth filter, which delays the signal.

        A filter that does not is `Patch.pass_filter()`. It differs from
        ObsPy's ``zerophase=True`` near the ends, which it pads.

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

        Returns
        -------
        Patch
            The filtered samples.
        """
        limits = {"freqmin": freqmin, "freqmax": freqmax, "freq": freq}
        given = {name for name, value in limits.items() if value is not None}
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
            The integral, over seconds.
        """
        return self._patch.integrate("time")

    def __repr__(self) -> str:
        return f"{self._patch!r}.tr"
