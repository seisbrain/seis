"""The processing that `seis.Patch` and `seis.Spool` share."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Self

import numpy as np

from seis._patch import _lanczos, _response
from seis._patch._coords import _places
from seis._patch._trace import TraceMethods
from seis._seis import patch as _bindings
from seis.citations import cite
from seis.citations._bib import OBSPY


def _restored(cls: type[Processing], args: tuple, backend: str) -> Processing:
    """A pickled patch or spool."""
    return cls(*args).set_backend(backend)


class Processing(ABC):
    """
    The processing steps of a patch, or of every patch of a spool.

    Each method makes its step, which dasrust runs; a class says with
    ``_run`` on what.
    """

    __slots__ = ()
    _raw: _bindings.Patch | _bindings.Spool

    @abstractmethod
    def _run(self, step: _bindings.Step) -> Self:
        """What the step makes of this."""

    @classmethod
    @abstractmethod
    def _of(cls, raw) -> Self:
        """That of the binding's object."""

    @property
    def backend(self) -> str:
        """
        When the processing steps compute: ``"lazy"`` or ``"numpy"``.

        ``"numpy"`` computes a step when it is called. On ``"lazy"`` the call
        checks its arguments and returns at once, with the coordinates, attrs,
        shape and dtype of the result; the samples are computed when they are
        first used. A spool is lazy and so are its patches; a patch made in
        another way, such as by `seis.Patch()`, is not. `set_backend()`
        changes it.
        """
        return self._raw.backend

    def set_backend(self, backend: str) -> Self:
        """
        Choose when the next processing steps compute.

        Parameters
        ----------
        backend : {"lazy", "numpy"}
            When the samples are first used, or at the call (`backend`).

        Returns
        -------
        Patch or Spool
            The same samples. What waits already goes on waiting; `load()`
            computes it.

        Examples
        --------
        ```python
        waits = patch.set_backend("lazy").pass_filter(time=(1.0, 10.0))
        made = waits.load()
        ```
        """
        return self._of(self._raw.set_backend(backend))

    def _along(self, method: str, names) -> None:
        """Refuse a keyword that is no dimension, as an argument of DASCore's
        that seis does not have."""
        dims = self._raw.dims
        for name in names:
            if dims and name not in dims:  # (an empty spool has none)
                raise TypeError(
                    f"{method}: {name!r} is neither an argument nor a dimension of "
                    f"the {type(self).__name__.lower()} ({', '.join(dims)})"
                )

    @abstractmethod
    def _of_channels(self, step: Callable, *args, **kwargs) -> Self:
        """What ``step(patches, *args, **kwargs)`` (of `_response`) makes of
        the one patch or those of the spool."""

    def pass_filter(self, corners: int = 4, zerophase: bool = True, **dim) -> Self:
        """
        Keep a band of frequencies or wavenumbers, with a Butterworth filter.

        Parameters
        ----------
        corners : int, default 4
            The order of the filter.
        zerophase : bool, default True
            Whether the filter runs forward and back, so that it shifts no
            phase. It then applies twice.
        **dim
            The dimension, evenly sampled, and the band to keep as ``(low,
            high)``, None for an open end: in one over the units of the
            coordinate, which is Hz along dates and seconds. A limit with
            units, as ``(5.0, "Hz")`` or ``(0.1, "s")``, may be a period or a
            wavelength too.

        Returns
        -------
        Patch or Spool
            The filtered samples: float32 stays float32, integers become
            float64.

        Examples
        --------
        ```python
        band = patch.pass_filter(time=(1.0, 10.0))
        low = patch.pass_filter(time=(None, 10.0), corners=2, zerophase=False)
        long = patch.pass_filter(distance=((50.0, "m"), None))
        ```
        """
        self._along("pass_filter", dim)
        return self._run(_bindings.Step.pass_filter(dim, corners, zerophase))

    def notch_filter(self, q: float, **dims) -> Self:
        """
        Take one frequency or wavenumber out, such as the mains' 50 Hz.

        Parameters
        ----------
        q : float
            The quality factor: the frequency over the width of the band
            that goes with it. A higher one takes out less.
        **dims
            Each dimension and what to take out along it: a frequency or
            wavenumber in one over the units of the coordinate, which is Hz
            along dates and seconds. With units, as ``(5.0, "m")``, it may be
            a period or a wavelength.

        Returns
        -------
        Patch or Spool
            The samples, filtered forward and back.

        Examples
        --------
        ```python
        quiet = patch.notch_filter(q=30, time=50.0)
        ```
        """
        self._along("notch_filter", dims)
        return self._run(_bindings.Step.notch_filter(dims, q))

    def detrend(self, dim: str, type: str = "linear") -> Self:
        """
        Take a trend out along a dimension.

        Parameters
        ----------
        dim : str
            The dimension.
        type : {"linear", "constant"}
            The least-squares line of each channel, or its mean.

        Returns
        -------
        Patch or Spool
            The samples without it.
        """
        return self._run(_bindings.Step.detrend(dim, type))

    def demean(self, dim: str = "time") -> Self:
        """
        Take the mean out along a dimension.

        The mean of float32 samples is rounded, as NumPy's is: far from zero,
        as in raw records of millions of counts, a part of it can stay. Give
        such samples as float64.

        Parameters
        ----------
        dim : str, default "time"
            The dimension.

        Returns
        -------
        Patch or Spool
            The samples without it.
        """
        return self._run(_bindings.Step.demean(dim))

    def standardize(self, dim: str) -> Self:
        """
        Take the mean out along a dimension and divide by the standard
        deviation.

        Parameters
        ----------
        dim : str
            The dimension.

        Returns
        -------
        Patch or Spool
            Samples of mean zero and variance one.
        """
        return self._run(_bindings.Step.standardize(dim))

    def normalize(
        self, dim: str, norm: str = "l2", window=None, samples: bool = False
    ) -> Self:
        """
        Divide by a norm along a dimension, of all of it or of a moving
        window.

        Parameters
        ----------
        dim : str
            The dimension.
        norm : {"l1", "l2", "max", "bit"}
            The sum of the magnitudes, the root of the sum of the squares
            (over a window, their means), the largest magnitude, or each
            sample's own magnitude, which leaves its sign.
        window : float or tuple, optional
            The length of a window centred on each sample, whose norm
            divides it (automatic gain control): in the units of the
            coordinate (s along ``time``), or with its units, as ``(2.0,
            "s")``.
        samples : bool, default False
            Whether `window` is a number of samples, an odd one.

        Returns
        -------
        Patch or Spool
            The scaled samples. Those whose norm is zero are unchanged.
        """
        return self._run(_bindings.Step.normalize(dim, norm, window, samples))

    @cite("bensen2007")
    def whiten(
        self,
        smooth_size: float | None = None,
        water_level: float | None = None,
        **dim,
    ) -> Self:
        """
        Make the amplitudes of the spectrum even and keep its phases.

        The spectrum of each channel is divided by its amplitudes, so that
        no frequency where the noise is strong, such as those of the
        microseisms, rules a correlation.

        Parameters
        ----------
        smooth_size : float, optional
            Divide by the mean of the amplitudes over this width instead (Hz
            along dates, else one over the units of the coordinate). Peaks
            narrower than it stay.
        water_level : float, optional
            The least mean to divide by, as a fraction (0 to 1) of the largest
            of the patch, so that frequencies without a signal stay weak. The
            largest is that of the loudest channel: whiten channels of
            different gains before `seis.Spool.concatenate()` joins them, or
            leave it out. It needs `smooth_size`.
        **dim
            The dimension, evenly sampled, and the frequencies to keep, in the
            units of `smooth_size`: four, where the gain goes from 0 at the
            first to 1 at the second, and from 1 at the third to 0 at the
            last; two, where it rises from 0 at zero frequency and falls to 0
            at the highest one; or None for all.

        Returns
        -------
        Patch or Spool
            The samples, float32 or float64. Only their form has a meaning,
            not their size. A channel that is zero throughout or has a sample
            that is not finite is NaN, and changes no other.

        Examples
        --------
        ```python
        white = patch.whiten(smooth_size=0.05, time=(0.08, 0.1, 1.5, 1.7))
        ```
        """
        self._along("whiten", dim)
        if water_level is not None and smooth_size is None:
            raise ValueError(
                "water_level: needs the width to smooth over, as smooth_size=0.05"
            )
        return self._run(_bindings.Step.whiten(dim, smooth_size, water_level))

    def taper(self, window_type: str = "hann", **dim) -> Self:
        """
        Scale the ends of a dimension down with the edges of a window.

        Parameters
        ----------
        window_type : str, default "hann"
            The window whose edges the taper takes: ``"barthann"``,
            ``"bartlett"``, ``"blackman"``, ``"blackmanharris"``,
            ``"bohman"``, ``"boxcar"``, ``"hamming"``, ``"hann"``,
            ``"nuttall"``, ``"parzen"`` or ``"triang"``. Most start at zero;
            ``"hamming"`` starts at 0.08, and ``"boxcar"`` changes nothing.
        **dim
            The dimension and how much of each end to taper: a fraction of
            its length, or a length with its units, as ``(2.0, "s")``. Two
            of them, ``(start, stop)``, taper each end by its own; None
            leaves an end as it is.

        Returns
        -------
        Patch or Spool
            The tapered samples.

        Examples
        --------
        ```python
        both = patch.taper(time=0.05)
        start = patch.taper(time=((2.0, "s"), None))
        ```
        """
        self._along("taper", dim)
        return self._run(_bindings.Step.taper(dim, window_type))

    def differentiate(self, dim, *, step: int = 1) -> Self:
        """
        Differentiate along dimensions with central differences.

        They weaken high frequencies: by 6 % at a tenth of the sampling rate,
        24 % at a fifth and 50 % at three tenths. The peak acceleration of a
        local event so made of a velocity record at 100 Hz comes out 13 to
        25 % low (5 to 10 % at 200 Hz); `remove_response()` with
        ``output="ACC"`` and ``water_level=None`` loses nothing.

        Parameters
        ----------
        dim : str, sequence of str or None
            The dimension, several to work along in turn, or None for all.
        step : int, default 1
            How many samples to each side the differences reach.

        Returns
        -------
        Patch or Spool
            The derivative, by the units of the dimension (per second along a
            ``time`` of dates), with its units in ``data_units``.
        """
        return self._run(_bindings.Step.differentiate(dim, step))

    def integrate(self, dim, definite: bool = False) -> Self:
        """
        Integrate along dimensions with the trapezoidal rule.

        Parameters
        ----------
        dim : str, sequence of str or None
            The dimension, several to work along in turn, or None for all.
        definite : bool, default False
            Whether to integrate over the whole dimension, which leaves it
            one sample long, rather than up to each sample. Its label is the
            mean of those it had: a float where the mean of whole numbers is
            none, and in nanoseconds where that of coarser times lies between
            two of them.

        Returns
        -------
        Patch or Spool
            The integral, in the units of the dimension (over seconds along a
            ``time`` of dates), with its units in ``data_units``. Missing
            samples (NaN) add nothing: the integral goes on after a gap.
        """
        return self._run(_bindings.Step.integrate(dim, definite))

    def decimate(self, filter_type: str | None = "iir", **dim) -> Self:
        """
        Keep every nth sample along a dimension, after a filter against
        aliasing.

        Parameters
        ----------
        filter_type : {"iir", "fir", None}
            A Chebyshev low pass of order 8 run forward and back, a low pass
            of finite length, or no filter, which folds what lies above the
            new Nyquist frequency into the band below it.
        **dim
            The dimension and which samples to keep, as ``time=4`` for one
            of four.

        Returns
        -------
        Patch or Spool
            The samples at the lower rate, from the first one.

        Examples
        --------
        ```python
        slow = patch.decimate(time=4)
        ```
        """
        self._along("decimate", dim)
        return self._run(_bindings.Step.decimate(dim, filter_type))

    def resample(self, *, samples: bool = False, **dim) -> Self:
        """
        Change the sampling interval along an evenly sampled dimension, in
        the frequency domain.

        Where the new interval does not divide the length of the dimension,
        the samples are then interpolated linearly, which takes up to 5 % off
        a sinusoid of a tenth of the new rate and up to 19 % off one of a
        fifth. One sample too many is enough: a minute that `select()` cuts
        has both its ends, so 6001 samples at 100 Hz and not 6000. Use
        `decimate()` for a whole factor, which keeps the band.

        Parameters
        ----------
        samples : bool, default False
            Whether the number given is that of the samples to make.
        **dim
            The dimension and its new interval, in the units of the
            coordinate (s along ``time``), or with its units: ``(50.0,
            "Hz")`` is a rate.

        Returns
        -------
        Patch or Spool
            The samples from the first label on, in the units the labels had.
            The other coordinates along the dimension are left out.

        Examples
        --------
        ```python
        slow = patch.resample(time=0.02)
        slow = patch.resample(time=(50.0, "Hz"))
        ```
        """
        self._along("resample", dim)
        return self._run(_bindings.Step.resample(dim, samples))

    def interpolate(self, *, method: str = "linear", **dim) -> Self:
        """
        Sample a dimension at other positions, between its samples.

        ``"linear"`` weakens high frequencies, by an amount that differs with
        the fraction of a sample between the old and the new labels: up to
        5 % at a tenth of the sampling rate, 19 % at a fifth, 41 % at three
        tenths. Take ``"lanczos"`` before spectra and amplitudes are measured:
        it keeps them, to 1 % up to 0.45 of the sampling rate.

        Parameters
        ----------
        method : {"linear", "lanczos"}
            The line between the two samples around a label, or the Lanczos
            sum over the 20 samples to either side (ObsPy's ``"lanczos"`` with
            ``a=20``). That needs evenly spaced labels, and new ones within
            them. Near the ends, where samples are missing, it is less exact:
            go 20 samples beyond the part you need. A NaN makes the labels
            within 20 samples of it NaN. Neither filters: for a lower rate,
            filter first with `pass_filter()`.
        **dim
            The dimension and its new labels: a list, an array or a
            coordinate from `seis.get_coord()`, whose units are converted to
            those of the dimension. None for as many labels as there are,
            evenly spaced from the first to the last. Times are as in
            `select()`.

        Returns
        -------
        Patch or Spool
            The samples at those labels, in the units of the dimension. Past
            the ends, ``"linear"`` goes on along the line through the last two
            samples.

        Examples
        --------
        ```python
        even = patch.interpolate(time=None)
        start = patch.get_coord("time").min()
        time = seis.get_coord(start=start, step=0.004, shape=500)
        shifted = patch.interpolate(time=time, method="lanczos")
        ```
        """
        self._along("interpolate", dim)
        if method not in ("linear", "lanczos"):
            raise ValueError(f"method: must be 'linear' or 'lanczos', got {method!r}")
        at = {name: _places(name, values) for name, values in dim.items()}
        if method == "lanczos":
            return self._of_channels(_lanczos.interpolate, at)
        return self._run(_bindings.Step.interpolate(at))

    def dft(
        self, dim=None, *, real: str | bool | None = None, pad: bool = True
    ) -> Self:
        """
        Transform dimensions to the frequency or wavenumber domain.

        Parameters
        ----------
        dim : str or sequence of str, optional
            The dimension, evenly sampled, or several; all of them without
            it.
        real : str or bool, optional
            The dimension whose negative frequencies to leave out, since the
            samples are real; True for the last one of `dim`.
        pad : bool, default True
            Whether to pad each dimension with zeros to a length that is
            quick to transform.

        Returns
        -------
        Patch or Spool
            The spectrum, complex, multiplied by the sampling interval so
            that it is that of the signal and not of the samples. Dimension
            ``time`` becomes ``ft_time`` in ascending order: in Hz for dates,
            else in one over the units of ``time``.

        Examples
        --------
        ```python
        spectrum = patch.dft("time", real=True)
        amplitude = abs(spectrum.data)
        back = spectrum.idft()
        ```
        """
        return self._run(_bindings.Step.dft(dim, real, pad))

    def idft(self, dim=None) -> Self:
        """
        Transform back what `dft()` transformed.

        Parameters
        ----------
        dim : str or sequence of str, optional
            The dimension, as ``"time"`` or ``"ft_time"``, or several; every
            one transformed without it.

        Returns
        -------
        Patch or Spool
            The samples with their labels and units, without the padding.
            They are complex, unless the negative frequencies were left out
            (``real`` of `dft()`). The patch is a ``fourier_transform`` until
            the last dimension is transformed back, which gives it the
            ``data_type`` it had.

        Raises
        ------
        ValueError
            If the negative frequencies were left out by a selection and the
            samples were complex (as after `hilbert()`), which need them.
        """
        return self._run(_bindings.Step.idft(dim))

    def stft(
        self,
        taper_window: str = "hann",
        overlap=(50, "percent"),
        samples: bool = False,
        *,
        nfft=None,
        **dim,
    ) -> Self:
        """
        Transform windows along a dimension, for a spectrogram.

        Parameters
        ----------
        taper_window : str, default "hann"
            What each window is multiplied by: the names are those of
            `taper()`.
        overlap : float or tuple, optional
            How far each window reaches into the next, as the window is
            given, or ``(50.0, "percent")`` of it. None for windows that do
            not overlap.
        samples : bool, default False
            Whether the window and `overlap` are numbers of samples.
        nfft : int or tuple, optional
            The number of samples each window is padded to with zeros.
        **dim
            The dimension, evenly sampled, and the length of a window, in
            the units of the coordinate (s along ``time``).

        Returns
        -------
        Patch or Spool
            The spectra, complex, with the frequencies where the dimension
            was and the middles of the windows as the last one: ``(seed_id,
            ft_time, time)`` of ``(seed_id, time)``.

        Examples
        --------
        ```python
        spectra = patch.stft(time=10.0)
        power = abs(spectra.data) ** 2
        ```
        """
        self._along("stft", dim)
        step = _bindings.Step.stft(dim, taper_window, overlap, samples, nfft)
        return self._run(step)

    def istft(self) -> Self:
        """
        Transform back what `stft()` transformed.

        Returns
        -------
        Patch or Spool
            The samples with their labels and units.
        """
        return self._run(_bindings.Step.istft())

    def hilbert(self, dim: str) -> Self:
        """
        Compute the analytic signal along a dimension.

        Parameters
        ----------
        dim : str
            The dimension.

        Returns
        -------
        Patch or Spool
            Complex samples: the real part is the signal, the imaginary part
            its Hilbert transform.
        """
        return self._run(_bindings.Step.hilbert(dim))

    def envelope(self, dim: str) -> Self:
        """
        Compute the envelope along a dimension, the magnitude of the analytic
        signal.

        Parameters
        ----------
        dim : str
            The dimension.

        Returns
        -------
        Patch or Spool
            The envelope of each channel.
        """
        return self._run(_bindings.Step.envelope(dim))

    @cite("allen1978", "withers1998")
    def stalta(self, *, samples: bool = False, **dim) -> Self:
        """
        Divide the mean of a short window by that of a long one, both ending
        at each sample, to find onsets.

        The means are of the samples as they are: give it an `envelope()` or
        squares. `seis.pick` has ObsPy's triggers for traces.

        Parameters
        ----------
        samples : bool, default False
            Whether the windows are numbers of samples.
        **dim
            The dimension and the lengths of the windows as ``(short,
            long)``, in the units of the coordinate (s along ``time``).

        Returns
        -------
        Patch or Spool
            The ratio, NaN until the long window is full.

        Examples
        --------
        ```python
        ratio = patch.envelope("time").stalta(time=(0.5, 10.0))
        ```
        """
        self._along("stalta", dim)
        return self._run(_bindings.Step.stalta(dim, samples))

    def correlate(
        self,
        samples: bool = False,
        *,
        lag_dim: str | None = None,
        normalize: bool = False,
        max_lag=None,
        **dim,
    ) -> Self:
        """
        Correlate every channel with some of them.

        Parameters
        ----------
        samples : bool, default False
            Whether the sources are given by their positions along the
            dimension and not by their labels. The result then has the
            positions for labels, unless all are sources or the labels are
            text.
        lag_dim : str, optional
            The dimension to correlate along; a patch of more than two has
            to be told.
        normalize : bool, default False
            Whether to divide by the root of the product of the energies, so
            that the correlation is between -1 and 1.
        max_lag : float or tuple, optional
            The largest lag to compute and keep on both sides of zero: s along
            time, else in the units of the coordinate, or with its units, as
            ``(1.0, "min")``. All lags without it, which of long windows of
            many channels take much memory.
        **dim
            The dimension of the channels, and the sources to correlate with
            along it: one label, a list of them, or None for all. Give
            labels that the dimension has: for another number the next
            channel is taken, as in DASCore, and the result keeps the number
            given. Text, such as a SEED id, is a whole label and no pattern;
            a label of several channels is refused, as it does not say which.

        Returns
        -------
        Patch or Spool
            The correlations. Dimension ``time`` becomes ``lag_time``, zero
            in the middle and positive where the channel is later than the
            source, and the sources are a new last one:
            ``source_distance`` for ``distance``, and ``source_seed_id``, with
            the ids, for ``seed_id``. The dates of the first and the last sample
            that were correlated are the coordinates ``time_min`` and
            ``time_max``.

        See Also
        --------
        seis.waveform.stack : The mean of the correlations of many windows.

        Examples
        --------
        ```python
        lags = patch.correlate(seed_id="IU.ANMO.00.BHZ")
        pairs = patch.correlate(seed_id=None, normalize=True, max_lag=60.0)
        shot = fibre.correlate(distance=0.0)
        ```
        """
        self._along("correlate", dim)
        sources = {name: _places(name, at, text=True) for name, at in dim.items()}
        step = _bindings.Step.correlate(sources, samples, lag_dim, normalize, max_lag)
        return self._run(step)

    @cite("park1998")
    def dispersion_phase_shift(
        self,
        phase_velocities,
        approx_resolution: float | None = None,
        approx_freq: tuple[float, float] | None = None,
        time_dim: str | None = None,
        distance_dim: str = "distance",
        source_distance=None,
        normalize: str | None = "phase",
        *,
        direction: str = "increasing",
    ) -> Self:
        """
        Image the dispersion of the waves that travel along a line.

        Each value says how well the channels agree at a frequency once each
        is shifted by the time a wave of that velocity takes to it: 1 where
        all do. `seis.surface.pick_dispersion()` reads the curves from it.

        Parameters
        ----------
        phase_velocities : array_like of float
            The velocities to try (m/s), increasing.
        approx_resolution : float, optional
            About how far apart the frequencies of the image lie (Hz). By
            default one over the length of the record, which makes many: give
            a tenth or so of the lowest frequency.
        approx_freq : tuple of float, optional
            The lowest and highest frequency (Hz). By default all below half
            the sampling rate.
        time_dim : str, optional
            The dimension of times: ``time``, or ``lag_time`` where the patch
            has none.
        distance_dim : str, default "distance"
            The dimension along the line, in m where it has no units.
        source_distance : float or tuple, optional
            Where on the line the source is, in m where the line has no units,
            for channels on both sides of it: their distances from it then
            count.
        normalize : str or None, default "phase"
            ``"phase"`` counts every channel alike, by dividing its spectrum
            by its size. None stacks the spectra as they are; the values then
            have the size of these.
        direction : str, default "increasing"
            Which way the waves travel: to larger distances, to smaller ones
            (``"decreasing"``), or ``"both"``, the mean of the two images, for
            waves that come from either end.

        Returns
        -------
        Patch or Spool
            The image, on ``(velocity, frequency)``; further dimensions, as
            shots, stay in front of these, each with images of its own. Its
            attrs ``line_length`` and ``line_spacing`` (m), the median step
            from one channel to the next, tell which wavelengths it can hold,
            and ``coherence`` whether its values are how well the channels
            agree.

        Notes
        -----
        It is DASCore's image, by its arguments; ``direction`` and these
        attrs are not DASCore's.

        Only waves along the line have the velocities of the image. One that
        crosses it at an angle a looks faster by 1 / cos(a).

        Examples
        --------
        ```python
        speeds = np.arange(100.0, 700.0, 2.0)
        image = shot.dispersion_phase_shift(speeds, approx_freq=(5.0, 50.0))
        # one image for each half minute of a cable
        images = cable.chunk(time=30.0).dispersion_phase_shift(
            speeds, approx_resolution=0.2, approx_freq=(1.0, 20.0), direction="both"
        )
        ```
        """
        from seis.core._checks import numbers  # (it imports pandas)

        speeds = numbers("phase_velocities", phase_velocities)
        if (np.diff(speeds) <= 0).any():
            raise ValueError("phase_velocities: must be increasing")
        if normalize not in ("phase", None):
            raise ValueError(f"normalize: must be 'phase' or None, got {normalize!r}")
        step = _bindings.Step.dispersion_phase_shift(
            speeds,
            approx_resolution,
            approx_freq,
            time_dim,
            distance_dim,
            source_distance,
            normalize == "phase",
            direction,
        )
        return self._run(step)

    @cite(*OBSPY, "virtanen2020")
    def remove_response(
        self,
        inventory,
        output: str = "VEL",
        *,
        water_level: float | None = 60.0,
        pre_filt=None,
        zero_mean: bool = True,
        taper: bool = True,
        taper_fraction: float = 0.05,
        **stages,
    ) -> Self:
        r"""
        Deconvolve the response of each channel's instrument.

        The channels are found in the inventory by their codes (the
        coordinates or attrs ``network``, ``station``, ``location`` and
        ``channel``) at the start of the patch. The method is that of
        ObsPy's ``Trace.remove_response()``.

        Parameters
        ----------
        inventory : seis.Inventory, obspy.Inventory, Network or list
            The station metadata with the responses. ObsPy's is converted on
            each call, as far as the channels need it: before a loop, convert
            it once with `seis.Inventory.from_obspy()`.
        output : {"VEL", "DISP", "ACC", "DEF"}
            The result: ground velocity (m/s), displacement (m) or
            acceleration (m/s²), or what the response is for, such as
            pressure (``"DEF"``). Ground motion comes out in m, m/s or m/s²
            from ``"DEF"`` too, also where the response is for nm/s. For a
            sensor of something else ``"VEL"`` is ``"DEF"``. A polynomial
            response gives the units it is for.
        water_level : float or None, default 60
            The water level of the inverse spectrum (dB), None for none. 60,
            ObsPy's default, weakens the high frequencies of accelerations
            from a broadband sensor (above 12 Hz for one of 120 s), and the
            lowest of displacements. For these give None and a ``pre_filt``.
        pre_filt : sequence of float, optional
            Four corner frequencies (Hz), ``f1 < f2 <= f3 < f4``, of a cosine
            taper of the spectrum: one between ``f2`` and ``f3``, zero below
            ``f1`` and above ``f4``. The attr ``pre_filt`` of the result states
            them, and `seis.source.spectra()` warns of a band beyond them.
        zero_mean : bool, default True
            Whether to take the mean out first.
        taper : bool, default True
            Whether to taper the ends first.
        taper_fraction : float, default 0.05
            The fraction of the patch tapered, both ends together.
        **stages
            ``start_stage`` and ``end_stage`` (int), the first and the last
            stage of the response to remove, and
            ``hide_sensitivity_mismatch_warning`` (bool).

        Returns
        -------
        Patch or Spool
            The result in float64. Its ``data_units`` and ``data_type`` say
            what it is where every channel records ground motion: in m, m/s or
            m/s², whatever unit of length the response is for and however its
            metadata spells it (``NM/S``, ``um s^-1``; ObsPy scales some
            spellings only). They are empty otherwise, for ``"DEF"``, and
            where ``end_stage`` leaves stages in.

        Raises
        ------
        ValueError
            If a channel has no response in the inventory (the error names
            every such channel), the samples are ground motion already (m,
            m/s or m/s² in ``data_units``), an argument is out of its range,
            or ``"DISP"`` or ``"ACC"`` is asked of a sensor of something else
            than ground motion.
        TypeError
            For the path of an inventory, which `seis.read_inventory()` reads.

        Warns
        -----
        ResponseWarning
            Where several responses match a channel (the first is used),
            another response begins before the record ends (the one at its
            start is used to its end), the stages do not give the stated
            sensitivity, or a list of amplitudes is extrapolated.

        See Also
        --------
        remove_sensitivity : The same for frequencies at which the response
            is flat.

        Notes
        -----
        The samples, without their mean and tapered, are padded with zeros and
        Fourier transformed ($U(f)$), and the spectrum is divided by the
        response $H(f)$ (counts per unit of `output`) after the water level
        $w$ (dB) has raised its amplitude, keeping its phase, to at least

        $$
        h_w = 10^{-w/20} \max_f |H(f)|,
        $$

        giving $\tilde H(f)$. The spectrum of the result is
        $V(f) = T(f)\,U(f)/\tilde H(f)$, with the taper $T(f)$ of `pre_filt`.
        Where $H(f) = 0$ its inverse is 0 with a water level; without one only
        that of 0 Hz is. A sensor described by a polynomial has no spectrum:
        its polynomial is applied to the samples as they are. See
        [About instrument responses](../about/inventory.qmd#method).

        Examples
        --------
        ```python
        velocity = patch.remove_response(
            inventory, pre_filt=(0.05, 0.1, 30, 35), water_level=None
        )
        ```
        """
        return self._of_channels(
            _response.remove_response,
            inventory,
            output,
            water_level=water_level,
            pre_filt=pre_filt,
            zero_mean=zero_mean,
            taper=taper,
            taper_fraction=taper_fraction,
            stages=stages,
        )

    def remove_sensitivity(self, inventory) -> Self:
        """
        Divide each channel by the overall sensitivity of its instrument.

        That is the response at one frequency, so the result is ground motion
        where the response is flat. The channels are found in the inventory as
        by `remove_response()`.

        Parameters
        ----------
        inventory : seis.Inventory, obspy.Inventory, Network or list
            The station metadata with the responses.

        Returns
        -------
        Patch or Spool
            The samples in the units the sensitivity is for, ground motion in
            m, m/s or m/s², which ``data_units`` and ``data_type`` state where
            the channels of a patch record one kind. They are empty otherwise.
            float32 stays float32, integers become float64.

        Raises
        ------
        ValueError
            If a channel has no response in the inventory, or one whose
            sensitivity is missing, zero or not finite, or if the samples are
            ground motion already.
        TypeError
            For the path of an inventory, which `seis.read_inventory()` reads.

        Warns
        -----
        ResponseWarning
            Where several responses match a channel (the first is used), or
            another sensitivity begins before the record ends (the one at its
            start is used to its end).

        Examples
        --------
        ```python
        acceleration = strong_motion.remove_sensitivity(inventory)
        ```
        """
        return self._of_channels(_response.remove_sensitivity, inventory)

    @property
    def tr(self) -> TraceMethods[Self]:
        """
        Processing along ``time`` under the names of ObsPy's ``Trace``.

        Each method works on every channel at once and returns a new patch,
        or of a spool a new spool:

        - ``filter(type, freqmin=, freqmax=, freq=, corners=4)``: a
          Butterworth filter that runs forward only, with its limits in Hz.
          ``"bandpass"`` takes `freqmin` and `freqmax`, ``"lowpass"`` and
          ``"highpass"`` take `freq`.
        - ``detrend(type)``: ``"linear"`` takes out the least-squares line,
          ``"constant"`` or ``"demean"`` the mean.
        - ``normalize()``: divide each channel by its largest magnitude.
        - ``integrate()``: the integral up to each sample, by the
          trapezoidal rule.
        - ``sampling_rate``: samples per second (Hz), of a patch only.

        What has other results than ObsPy's is not here, and a method of the
        patch does it: `pass_filter()` for ``zerophase=True``,
        `notch_filter()` for ``"bandstop"`` and `differentiate()`. The
        methods differ from ObsPy's in this:

        - Integers are computed in float64, so they do not overflow, and
          float32 samples stay float32.
        - Missing samples (NaN) stay missing and are left out of a mean, a
          trend or a maximum. They add nothing to an integral, which goes on
          after a gap, where ObsPy's is missing to the end.
        - A filter's limit at or above the Nyquist frequency is an error;
          ObsPy warns and filters without it.

        Examples
        --------
        ```python
        band = patch.tr.filter("bandpass", freqmin=1.0, freqmax=10.0)
        level = patch.tr.detrend("demean")
        ```
        """
        return TraceMethods(self)
