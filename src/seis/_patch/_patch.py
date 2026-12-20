"""The patch."""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np

from seis._patch import _convert, _response
from seis._patch._coords import Coord, Coords, _named, _places
from seis._patch._trace import TraceMethods
from seis._seis import patch as _bindings
from seis.citations import cite
from seis.citations._bib import OBSPY

#: The attrs two patches must share to be equal, as DASCore's; one that a
#: patch lacks is empty. The units of the samples are compared as units.
_COMPARED = ("data_type", "data_category", "acquisition_key", "tag")


class Patch:
    """
    An array of samples with the coordinates that label its dimensions.

    A patch holds the recording of one or many sensors: a trace, a network
    over the same time window, a distributed acoustic sensing (DAS) array,
    or any number of dimensions. It has the names and the semantics of
    DASCore's ``Patch``. A patch never changes: each method returns a new
    one, which shares the samples where it can.

    Parameters
    ----------
    data : array_like
        The samples: float32, float64, an integer type, complex64 or
        complex128. A numpy array is read where it lies, without a copy and
        without changing its flags. The patch therefore sees every later
        change to the array. Do not
        change or resize it, or close the file or the shared memory it maps,
        while the patch or anything made from it is in use: what is then
        read may be wrong, or crash Python. Else give a copy
        (``x.copy()``).
    coords : mapping
        The coordinate of each dimension by name: its labels, or a
        coordinate from `seis.get_coord()`. A coordinate that lies along a
        dimension of another name is given with it, as ``"station":
        ("channel", ["ANMO", "COLA"])``. A dimension without a coordinate
        has no labels. Text comes back as pyarrow string arrays and times
        as ``datetime64[ns]``.
    dims : sequence of str
        The name of each axis of `data`.
    attrs : mapping, optional
        Metadata of the whole patch: text, numbers, bools, times, None and
        lists of them. ``data_units`` holds the units of the samples.

    Examples
    --------
    ```python
    import numpy as np
    import seis

    patch = seis.Patch(
        np.random.default_rng(0).normal(size=(2, 1000)),
        coords={
            "channel": [0, 1],
            "time": seis.get_coord(start="2024-01-01", step=0.01, shape=1000),
            "station": ("channel", ["ANMO", "COLA"]),
        },
        dims=("channel", "time"),
        attrs={"data_units": "m/s"},
    )
    one = patch.select(station="ANMO", time=("2024-01-01T00:00:02", None))
    ```
    """

    __slots__ = ("_coords", "_raw")
    _raw: _bindings.Patch
    _coords: Coords | None

    def __init__(self, data, coords, dims, attrs=None):
        if isinstance(data, np.ma.MaskedArray):
            raise ValueError("data: masked samples are not supported; fill them first")
        data = np.asarray(data)
        dims = (dims,) if isinstance(dims, str) else tuple(dims)
        if len(dims) != data.ndim:
            raise ValueError(f"dims: {len(dims)} names for {data.ndim} dimensions")
        if len(set(dims)) != len(dims):
            raise ValueError(f"dims: {dims} names one dimension twice")
        named = _named(coords or {}, dims, data.shape)
        self._raw = _bindings.Patch.make(data, list(dims), named, dict(attrs or {}))
        self._coords = None

    @classmethod
    def _of(cls, raw: _bindings.Patch) -> Patch:
        patch = object.__new__(cls)
        patch._raw = raw
        patch._coords = None
        return patch

    @property
    def data(self) -> np.ndarray:
        """The samples: a read-only numpy array over the patch's memory,
        read from the file where they were not yet."""
        return self._raw.data

    @property
    def dims(self) -> tuple[str, ...]:
        """The name of each axis."""
        return self._raw.dims

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of samples along each dimension."""
        return self._raw.shape

    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        return len(self._raw.dims)

    @property
    def size(self) -> int:
        """The number of samples."""
        return int(np.prod(self._raw.shape, dtype=np.int64))

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the samples."""
        return np.dtype(self._raw.dtype)

    @property
    def coords(self) -> Coords:
        """
        The coordinates by name, a read-only mapping. Its ``dim_map`` gives
        the dimensions each lies along.
        """
        if self._coords is None:
            self._coords = Coords(self._raw)
        return self._coords

    @property
    def attrs(self) -> Mapping:
        """The metadata of the whole patch, a read-only mapping."""
        return self._raw.attrs

    def get_coord(self, name: str) -> Coord:
        """
        Return a coordinate by name.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        Coord
            The coordinate.
        """
        return Coord._of(self._raw.coord(name))

    def get_array(self, name: str | None = None):
        """
        Return the labels of a coordinate, or the samples.

        Parameters
        ----------
        name : str, optional
            The coordinate; the samples without one.

        Returns
        -------
        numpy.ndarray or pyarrow.Array
            A read-only numpy array, or the pyarrow string array of text
            labels. Times are ``datetime64[ns]``.
        """
        return self.data if name is None else self._raw.coord(name).labels

    def get_axis(self, dim: str) -> int:
        """
        Return the axis of a dimension.

        Parameters
        ----------
        dim : str
            Its name.

        Returns
        -------
        int
            The axis of `data` it names.
        """
        if dim not in self.dims:
            raise ValueError(f"dim: {dim!r} is not one of {self.dims}")
        return self.dims.index(dim)

    def select(self, *, samples: bool = False, **queries) -> Patch:
        """
        Select the part of the patch within ranges of its coordinates.

        Parameters
        ----------
        samples : bool, default False
            Whether `queries` count samples (an int, or a ``(start, stop)``
            as a Python slice counts them) rather than labels.
        **queries
            What to keep of each coordinate by name. Numbers and times: a
            ``(start, stop)`` range with both ends kept, None for an open
            end; times as ``datetime64``, ``datetime``, ``UTCDateTime``,
            text or seconds since 1970. Text: a label, a pattern with
            ``*``, ``?`` or ``[...]``, or a list of them.

        Returns
        -------
        Patch
            The selection, over the same memory where it is one block.

        Examples
        --------
        ```python
        patch.select(time=("2024-01-01T00:00:02", "2024-01-01T00:00:04"))
        patch.select(station="AN*", channel=(0, 10))
        patch.select(time=(0, 100), samples=True)
        ```
        """
        return Patch._of(self._raw.select(queries, samples))

    def transpose(self, *dims: str) -> Patch:
        """
        Reorder the dimensions.

        Parameters
        ----------
        *dims : str
            The dimensions in their new order, ``...`` for those not named.
            Without any, their order is reversed.

        Returns
        -------
        Patch
            The same samples, not copied.
        """
        named = ["..." if d is ... else d for d in dims]
        return Patch._of(self._raw.transpose(named))

    def update_attrs(self, **attrs) -> Patch:
        """
        Set attrs, leaving the others.

        Parameters
        ----------
        **attrs
            The values by name.

        Returns
        -------
        Patch
            The patch with the new attrs, over the same samples.
        """
        return Patch._of(self._raw.update_attrs(attrs))

    def load(self) -> Patch:
        """
        Read the samples now and keep them, where the patch came from a
        file and has not read them yet.

        What is made of a patch that is not loaded (`select()`,
        `transpose()`) reads the file for itself and leaves the patch as it
        is. Load a patch first to use it several times.

        Returns
        -------
        Patch
            This patch.
        """
        self._raw.load()
        return self

    def _along(self, method: str, names) -> None:
        """Refuse a keyword that is no dimension, as an argument of DASCore's
        that seis does not have."""
        for name in names:
            if name not in self.dims:
                raise TypeError(
                    f"{method}: {name!r} is neither an argument nor a dimension of "
                    f"the patch ({', '.join(self.dims)})"
                )

    def _run(self, step: _bindings.Step) -> Patch:
        return Patch._of(self._raw.run(step))

    def pass_filter(self, corners: int = 4, zerophase: bool = True, **dim) -> Patch:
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
            high)``, None for an open end: in Hz along ``time``, else in one
            over the units of the coordinate. A limit with units, as ``(0.1,
            "s")``, may be a period or a wavelength too.

        Returns
        -------
        Patch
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

    def notch_filter(self, q: float, **dims) -> Patch:
        """
        Take one frequency or wavenumber out, such as the mains' 50 Hz.

        Parameters
        ----------
        q : float
            The quality factor: the frequency over the width of the band
            that goes with it. A higher one takes out less.
        **dims
            Each dimension and what to take out along it: a frequency in Hz
            along ``time``, else a wavenumber in one over the units of the
            coordinate. With units, as ``(5.0, "m")``, it may be a period
            or a wavelength.

        Returns
        -------
        Patch
            The samples, filtered forward and back.

        Examples
        --------
        ```python
        quiet = patch.notch_filter(q=30, time=50.0)
        ```
        """
        self._along("notch_filter", dims)
        return self._run(_bindings.Step.notch_filter(dims, q))

    def detrend(self, dim: str, type: str = "linear") -> Patch:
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
        Patch
            The samples without it.
        """
        return self._run(_bindings.Step.detrend(dim, type))

    def demean(self, dim: str = "time") -> Patch:
        """
        Take the mean out along a dimension.

        Parameters
        ----------
        dim : str, default "time"
            The dimension.

        Returns
        -------
        Patch
            The samples without it.
        """
        return self._run(_bindings.Step.demean(dim))

    def standardize(self, dim: str) -> Patch:
        """
        Take the mean out along a dimension and divide by the standard
        deviation.

        Parameters
        ----------
        dim : str
            The dimension.

        Returns
        -------
        Patch
            Samples of mean zero and variance one.
        """
        return self._run(_bindings.Step.standardize(dim))

    def normalize(
        self, dim: str, norm: str = "l2", window=None, samples: bool = False
    ) -> Patch:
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
        Patch
            The scaled samples. Those whose norm is zero are unchanged.
        """
        return self._run(_bindings.Step.normalize(dim, norm, window, samples))

    def taper(self, window_type: str = "hann", **dim) -> Patch:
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
        Patch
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

    def differentiate(self, dim, *, step: int = 1) -> Patch:
        """
        Differentiate along dimensions with central differences.

        Parameters
        ----------
        dim : str, sequence of str or None
            The dimension, several to work along in turn, or None for all.
        step : int, default 1
            How many samples to each side the differences reach.

        Returns
        -------
        Patch
            The derivative, by the units of the dimension (per second along a
            ``time`` of dates), with its units in ``data_units``.
        """
        return self._run(_bindings.Step.differentiate(dim, step))

    def integrate(self, dim, definite: bool = False) -> Patch:
        """
        Integrate along dimensions with the trapezoidal rule.

        Parameters
        ----------
        dim : str, sequence of str or None
            The dimension, several to work along in turn, or None for all.
        definite : bool, default False
            Whether to integrate over the whole dimension, which leaves it
            one sample long, rather than up to each sample.

        Returns
        -------
        Patch
            The integral, in the units of the dimension (over seconds along a
            ``time`` of dates), with its units in ``data_units``. Missing
            samples (NaN) add nothing: the integral goes on after a gap.
        """
        return self._run(_bindings.Step.integrate(dim, definite))

    def decimate(self, filter_type: str | None = "iir", **dim) -> Patch:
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
        Patch
            The samples at the lower rate, from the first one.

        Examples
        --------
        ```python
        slow = patch.decimate(time=4)
        ```
        """
        self._along("decimate", dim)
        return self._run(_bindings.Step.decimate(dim, filter_type))

    def resample(self, *, samples: bool = False, **dim) -> Patch:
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
        Patch
            The samples from the first label on. The other coordinates along
            the dimension are left out, and so are the units of its labels
            where they are numbers, as in DASCore.

        Examples
        --------
        ```python
        slow = patch.resample(time=0.02)
        slow = patch.resample(time=(50.0, "Hz"))
        ```
        """
        self._along("resample", dim)
        return self._run(_bindings.Step.resample(dim, samples))

    def interpolate(self, **dim) -> Patch:
        """
        Sample a dimension at other positions, linearly between the samples.

        Parameters
        ----------
        **dim
            The dimension and its new labels: a list, an array or a
            coordinate from `seis.get_coord()`, whose units are converted to
            those of the dimension. None for as many labels as there are,
            evenly spaced from the first to the last. Times are as in
            `select()`.

        Returns
        -------
        Patch
            The samples at those labels. Past the ends, the line through the
            last two samples goes on. Labels that are numbers lose their
            units, as in DASCore.

        Examples
        --------
        ```python
        even = patch.interpolate(time=None)
        start = patch.get_coord("time").min()
        time = seis.get_coord(start=start, step=0.004, shape=500)
        shifted = patch.interpolate(time=time)
        ```
        """
        self._along("interpolate", dim)
        at = {name: _places(name, values) for name, values in dim.items()}
        return self._run(_bindings.Step.interpolate(at))

    def dft(
        self, dim=None, *, real: str | bool | None = None, pad: bool = True
    ) -> Patch:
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
        Patch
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

    def idft(self, dim=None) -> Patch:
        """
        Transform back what `dft()` transformed.

        Parameters
        ----------
        dim : str or sequence of str, optional
            The dimension, as ``"time"`` or ``"ft_time"``, or several; every
            one transformed without it.

        Returns
        -------
        Patch
            The samples with their labels and units, without the padding.
            They are complex, unless the negative frequencies were left out
            (``real`` of `dft()`).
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
    ) -> Patch:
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
        Patch
            The spectra, complex, with the frequencies where the dimension
            was and the middles of the windows as the last one: ``(channel,
            ft_time, time)`` of ``(channel, time)``.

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

    def istft(self) -> Patch:
        """
        Transform back what `stft()` transformed.

        Returns
        -------
        Patch
            The samples with their labels and units.
        """
        return self._run(_bindings.Step.istft())

    def hilbert(self, dim: str) -> Patch:
        """
        Compute the analytic signal along a dimension.

        Parameters
        ----------
        dim : str
            The dimension.

        Returns
        -------
        Patch
            Complex samples: the real part is the signal, the imaginary part
            its Hilbert transform.
        """
        return self._run(_bindings.Step.hilbert(dim))

    def envelope(self, dim: str) -> Patch:
        """
        Compute the envelope along a dimension, the magnitude of the analytic
        signal.

        Parameters
        ----------
        dim : str
            The dimension.

        Returns
        -------
        Patch
            The envelope of each channel.
        """
        return self._run(_bindings.Step.envelope(dim))

    @cite("allen1978", "withers1998")
    def stalta(self, *, samples: bool = False, **dim) -> Patch:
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
        Patch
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
        **dim,
    ) -> Patch:
        """
        Correlate every channel with some of them.

        Parameters
        ----------
        samples : bool, default False
            Whether the sources are given by their positions along the
            dimension and not by their labels. The result then has the
            positions for labels.
        lag_dim : str, optional
            The dimension to correlate along; a patch of more than two has
            to be told.
        normalize : bool, default False
            Whether to divide by the root of the product of the energies, so
            that the correlation is between -1 and 1.
        **dim
            The dimension of the channels, and the sources to correlate with
            along it: one label, a list of them, or None for all. Give
            labels that the dimension has: for another one the next channel
            is taken, as in DASCore, and the result keeps the label given.

        Returns
        -------
        Patch
            The correlations. Dimension ``time`` becomes ``lag_time``, zero
            in the middle and positive where the channel is later than the
            source, and the sources are a new last one:
            ``source_distance`` for ``distance``.

        Examples
        --------
        ```python
        lags = patch.correlate(distance=0.0)
        pairs = patch.correlate(channel=None, normalize=True)
        ```
        """
        self._along("correlate", dim)
        sources = {name: _places(name, values) for name, values in dim.items()}
        step = _bindings.Step.correlate(sources, samples, lag_dim, normalize)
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
    ) -> Patch:
        """
        Deconvolve the response of each channel's instrument.

        The channels are found in the inventory by their codes (the
        coordinates or attrs ``network``, ``station``, ``location`` and
        ``seed_channel``) at the start of the patch. The method, its
        equations and its arguments are those of
        `seis.Trace.remove_response()`.

        Parameters
        ----------
        inventory : seis.Inventory, obspy.Inventory, Network or list
            The station metadata with the responses.
        output : {"VEL", "DISP", "ACC", "DEF"}
            The result: ground velocity (m/s), displacement (m) or
            acceleration (m/s²), or the response's own units.
        water_level : float or None, default 60
            The water level of the inverse spectrum (dB), None for none.
        pre_filt : sequence of float, optional
            Four corner frequencies (Hz) of a cosine taper of the spectrum.
        zero_mean : bool, default True
            Whether to take the mean out first.
        taper : bool, default True
            Whether to taper the ends first.
        taper_fraction : float, default 0.05
            The fraction of the patch tapered, both ends together.
        **stages
            ``start_stage``, ``end_stage`` (int) and
            ``hide_sensitivity_mismatch_warning`` (bool), as in
            `seis.Trace.remove_response()`.

        Returns
        -------
        Patch
            The result in float64. Its ``data_units`` and ``data_type`` say
            what it is where every channel records ground motion, in units
            that are taken to SI. They are empty otherwise, for ``"DEF"``,
            and where ``end_stage`` leaves stages in.

        Raises
        ------
        ValueError
            If a channel has no response in the inventory, or an argument
            is out of its range.

        Examples
        --------
        ```python
        velocity = patch.remove_response(inventory, pre_filt=(0.05, 0.1, 30, 35))
        ```
        """
        return _response.remove_response(
            self,
            inventory,
            output,
            water_level=water_level,
            pre_filt=pre_filt,
            zero_mean=zero_mean,
            taper=taper,
            taper_fraction=taper_fraction,
            stages=stages,
        )

    @property
    def tr(self) -> TraceMethods:
        """
        Processing along ``time`` under the names of ObsPy's ``Trace``.

        Each method works on every channel at once and returns a new patch:

        - ``filter(type, freqmin=, freqmax=, freq=, corners=4)``: a
          Butterworth filter that runs forward only, with its limits in Hz.
          ``"bandpass"`` takes `freqmin` and `freqmax`, ``"lowpass"`` and
          ``"highpass"`` take `freq`.
        - ``detrend(type)``: ``"linear"`` takes out the least-squares line,
          ``"constant"`` or ``"demean"`` the mean.
        - ``normalize()``: divide each channel by its largest magnitude.
        - ``integrate()``: the integral up to each sample, by the
          trapezoidal rule.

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

    def write(self, path, file_format: str, file_version=None, **options) -> None:
        """
        Write the patch to a miniSEED or SAC file.

        The file holds the samples, the times and the codes of the channels
        (``network``, ``station``, ``location``, ``seed_channel``), from the
        coordinates or the attrs of these names, and no other. What the
        format cannot hold as it is raises an error that says so, unless an
        option rounds it. A file that is there is replaced, only once the new
        one is complete.

        Parameters
        ----------
        path : str or path
            The file. For SAC, which holds one channel, also a folder: each
            channel goes to a file there named by its codes,
            ``NET.STA.LOC.CHA.sac``. Such a folder holds one record for each
            channel: the next record of one replaces it.
        file_format : {"MSEED", "SAC"}
            The format.
        file_version : int, optional
            2 (the default) or 3 for miniSEED, 6 (the default) or 7 for SAC.
            ObsPy reads the defaults only, `seis.spool()` all.
        **options
            For miniSEED ``encoding`` of integers (``"STEIM1"``,
            ``"STEIM2"``, ``"INT32"``; without it STEIM2, or INT32 where the
            samples differ by too much for that), ``record_length`` (bytes,
            4096 by default) and ``publication_version``. For SAC
            ``round_samples=True``, to round to float32 what it does not
            hold. For both
            ``round_times=True``, to round times that the version does not
            hold.

        Examples
        --------
        ```python
        patch.write("day.mseed", "MSEED", record_length=512)
        patch.write("folder", "SAC")
        ```
        """
        writer = _writer(file_format, file_version, options)
        self._raw.write(os.path.expanduser(path), writer)

    def to_dascore(self):
        """
        Convert to a DASCore patch, which needs DASCore installed.

        Returns
        -------
        dascore.Patch
            The patch, over the same samples.
        """
        return _convert.to_dascore(self)

    @classmethod
    def from_dascore(cls, patch) -> Patch:
        """
        Make a patch of a DASCore patch.

        Parameters
        ----------
        patch : dascore.Patch
            The patch.

        Returns
        -------
        Patch
            The same samples, coordinates and attrs.
        """
        return _convert.from_dascore(cls, patch)

    def to_xarray(self):
        """
        Convert to an xarray array.

        Returns
        -------
        xarray.DataArray
            The same samples (read-only), coordinates and attrs. Units are
            in the attribute ``units`` of the array and of each coordinate,
            ``data_units`` included. A coordinate there is its labels alone:
            back in seis, the step of times is found again from them, as
            closely as their nanoseconds tell. Labels that lie along no
            dimension, such as what `idft()` and `istft()` need, have no
            place there and are left out.
        """
        return _convert.to_xarray(self)

    @classmethod
    def from_xarray(cls, array) -> Patch:
        """
        Make a patch of an xarray array.

        Parameters
        ----------
        array : xarray.DataArray
            The array. Its samples are copied, unless they are read-only.
            Its ``units`` become ``data_units``, and text that labels the
            whole array, such as the station of ``array.isel(channel=0)``,
            becomes an attr.

        Returns
        -------
        Patch
            The patch.
        """
        return _convert.from_xarray(cls, array)

    def to_obspy(self):
        """
        Convert to an ObsPy stream, one trace for each channel.

        The patch needs an evenly sampled ``time`` and at most one other
        dimension. The codes are read from the coordinates ``network``,
        ``station``, ``location`` and ``seed_channel`` along that
        dimension, else from the attrs of those names. The labels of a
        ``distance`` dimension become ``stats.distance``, in metres. What
        `seis.waveform.trim_to()` gave a window (``reference_time`` and the
        labels with it) becomes ``stats.window``.

        Returns
        -------
        obspy.Stream
            Traces with their own copies of the samples.
        """
        return _convert.to_obspy(self)

    @classmethod
    def from_timeseries(
        cls,
        data,
        *,
        start,
        step,
        units=None,
        channel=None,
        distance=None,
        coords=None,
    ) -> Patch:
        """
        Make a patch of evenly sampled time series, one for each channel.

        Parameters
        ----------
        data : array_like
            The samples: a row for each channel and time along the rows, or
            one series. They are read where they lie: see `seis.Patch`.
        start : time
            The time of the first sample: text, ``datetime64``,
            ``datetime`` or ObsPy's ``UTCDateTime``.
        step : number, fractions.Fraction or timedelta64
            The time from one sample to the next, in seconds.
        units : str, optional
            The units of the samples, such as ``"m/s"``: the attr
            ``data_units``.
        channel : array_like, optional
            What the channels are called: numbers, names or ids. Ids of the
            form ``NET.STA.LOC.CHA``, if all are, become the coordinates
            ``network``, ``station``, ``location``, ``seed_channel`` and
            ``source_id``, as in a patch of a miniSEED file. Without it the
            channels are 0, 1, 2 and so on.
        distance : array_like, optional
            Where each channel lies along a fibre or a line (m), or a
            coordinate in units of its own (`seis.get_coord`).
        coords : mapping, optional
            Other coordinates of the channels by name, as in
            ``{"station": ["A", "B"], "depth": 10.0}``: a label for each, or
            one for all.

        Returns
        -------
        Patch
            The patch, of the dimensions ``channel`` and ``time``; or, where
            each channel has a ``distance`` and `channel` is not given,
            ``distance`` and ``time``, as patches of fibres have.

        Examples
        --------
        ```python
        import numpy as np
        import seis

        rng = np.random.default_rng(0)
        one = seis.Patch.from_timeseries(
            rng.normal(size=6000),
            start="2024-01-01",
            step=0.01,
            units="m/s",
            channel="IU.ANMO.00.BHZ",
        )
        fibre = seis.Patch.from_timeseries(
            rng.normal(size=(2000, 6000)),
            start="2024-01-01",
            step=0.001,
            distance=np.arange(2000),
        )
        ```
        """
        return _convert.from_timeseries(
            cls, data, start, step, units, channel, distance, coords
        )

    @classmethod
    def from_obspy(cls, trace) -> Patch:
        """
        Make a ``(channel, time)`` patch of an ObsPy trace.

        Parameters
        ----------
        trace : obspy.Trace or obspy.Stream
            The trace, or a stream whose traces all have the same start,
            sampling rate, number of samples and dtype. The samples are
            copied, unless one trace's are read-only (those of
            `seis.read()`).

        Returns
        -------
        Patch
            The patch, as miniSEED files are read: one channel for each
            trace, with the codes as the coordinates ``network``,
            ``station``, ``location``, ``seed_channel`` and ``source_id``.
            Times are rounded to the nanosecond as ObsPy's are; those of
            files and of `seis.get_coord()` are rounded down, as DASCore's.
            The labels of a window (``stats.window`` with a
            ``reference_time``, as `to_obspy()` writes) are coordinates too.
            Other header fields are not kept, nor is the start of a trace
            without samples.
        """
        return _convert.from_obspy(cls, trace)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array(self.data, dtype=dtype, copy=copy)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Patch):
            return NotImplemented
        return self._equals(other)

    def _equals(self, other: Patch, read: bool = True) -> bool:
        """Whether the two are equal. Without `read`, samples not read yet
        are compared by the id of what they are read from."""
        if not (
            self.dims == other.dims
            and self.shape == other.shape
            and self._raw.same_coords(other._raw)
            and self._same_attrs(other)
        ):
            return False
        ids = [p.attrs.get("data_id") for p in (self, other)]
        loaded = self._raw.is_loaded and other._raw.is_loaded
        if read or loaded or not any(ids):  # (what is read from a file has an id)
            return np.array_equal(self.data, other.data)
        return ids[0] == ids[1]

    def _same_attrs(self, other: Patch) -> bool:
        a, b = self.attrs, other.attrs
        units = (a.get("data_units"), b.get("data_units"))
        return all(
            (a.get(name) or "") == (b.get(name) or "") for name in _COMPARED
        ) and _bindings.same_units(*units)

    __hash__ = None  # holds arrays

    def __copy__(self) -> Patch:
        return self

    def __deepcopy__(self, memo) -> Patch:
        return self

    def __reduce__(self):
        coords = {
            name: (self.coords.dim_map[name], coord)
            for name, coord in self.coords.items()
        }
        return Patch, (np.array(self.data), coords, self.dims, dict(self.attrs))

    def __repr__(self) -> str:
        shape = ", ".join(
            f"{d}: {n}" for d, n in zip(self.dims, self.shape, strict=True)
        )
        rows = [f"<seis.Patch ({shape}) {self.dtype}>"]
        rows += [
            f"  {name}: {coord._summary()}"
            for name, coord in self.coords.items()
            if not name.startswith("_")
        ]
        hidden = ("history", "origin_id", "data_id")
        attrs = [
            f"{k}={v!r}"
            for k, v in self.attrs.items()
            if k not in hidden
            and not k.startswith("_")
            and v is not None
            and not (isinstance(v, str | tuple) and not v)
        ]
        if attrs:
            rows.append(f"  attrs: {', '.join(attrs)}")
        return "\n".join(rows)


def _writer(file_format: str, file_version, options: dict) -> _bindings.Writer:
    """The format to write and how."""
    formats = {"MSEED": _bindings.Writer.mseed, "SAC": _bindings.Writer.sac}
    make = formats.get(str(file_format).upper())
    if make is None:
        raise ValueError(
            f"file_format: {file_format!r} is not one of {', '.join(formats)}"
        )
    if file_version is not None:
        if not str(file_version).isdecimal():
            raise ValueError(f"file_version: {file_version!r} is no version")
        file_version = int(file_version)
    return make(file_version, **options)
