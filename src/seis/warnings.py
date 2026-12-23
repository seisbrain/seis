"""
The warnings of seis.

Every warning class of seis is defined here, whichever function gives it::

    import warnings

    import seis.warnings as sw

    warnings.simplefilter("error", sw.SeisWarning)  # every warning of seis
    warnings.simplefilter("ignore", sw.PickSkippedWarning)  # one kind

The classes form four groups, each with a base class to filter it by:

- `SkippedWarning`: input left out; the rest of the run goes on.
- `FailedWarning`: an item without a result.
- `AdjustedWarning`: a value seis replaced or chose.
- `QualityWarning`: a result kept, but suspect, or a risky setting.

Two kinds, `TimeOutOfRangeWarning` and `StationPositionWarning`, are of two
groups, as their data may be adjusted or left out.

A function gives one warning per call for each reason, which counts the items
it is about and names the first 20. To filter the warnings of one program only,
call it inside ``warnings.catch_warnings()``.
"""

from __future__ import annotations


class SeisWarning(UserWarning):
    """Base class of every warning of seis."""


# --------------------------------------------------------------------------
# Input left out
# --------------------------------------------------------------------------


class SkippedWarning(SeisWarning):
    """Input left out of a run; the rest of it goes on. Base class of the
    warnings of what is left out."""


class EventSkippedWarning(SkippedWarning):
    """
    Events left out of a run: no usable origin (a time, latitude, longitude
    and depth) or no usable picks or stations, or an event a program cannot
    use (the message gives the reason).
    """


class PickSkippedWarning(SkippedWarning):
    """
    Single picks left out of a run, the rest of their event used: no time,
    an invalid uncertainty, a phase the program does not use, a time outside
    its window, or no trace to measure (the message gives the reason).
    """


class DuplicatePickWarning(PickSkippedWarning):
    """Picks of the same station and phase in one event, all but one left out."""


class MissingStationWarning(SkippedWarning):
    """
    Data at stations without coordinates, left out: picks, polarities,
    amplitudes or differential times at a station that is not listed, or
    whose latitude or longitude is missing.
    """


class MissingWaveformWarning(SkippedWarning):
    """
    Data left out for lack of usable waveforms: no record of a station or
    channel, a window outside its record, missing components, records of
    different sampling rates, or samples that are not finite.
    """


class FileSkippedWarning(SkippedWarning):
    """
    Files of which `seis.spool()` has no patch: they are no waveforms, or,
    under a directory, of a format that seis's readers do not know. Given of
    a directory when it is indexed, and by `seis.Spool.update()` where it
    finds files that are new or changed.
    """


class PatchSkippedWarning(SkippedWarning):
    """
    Patches that `seis.Spool.write()` did not write to a folder: their file
    could not be read, a processing step refused them, or the format does
    not hold them. The others are written.
    """


class MissingWindowWarning(SkippedWarning):
    """
    Traces left out of `seis.waveform.trim_to()`: without a pick of the
    phase in their time span, with picks of more than one event in it, or
    with a window that reaches beyond their data.
    """


class MissingRayWarning(SkippedWarning):
    """
    Polarities and S/P ratios that `seis.source.hash` leaves out (without
    velocity models) because no arrival of their event's reference origin
    gives a ray at their station.
    """


class MissingModeWarning(SkippedWarning):
    """Dispersion data left out by an inversion: the model has no such mode."""


class PeriodSkippedWarning(SkippedWarning):
    """
    Periods at which `seis.surface.measure_dispersion()` or
    `seis.surface.pick_dispersion()` gives no velocity: too close to the source,
    below the noise, beyond a jump of the curve, or waves too short or too long
    for the line of sensors (the message gives the reason).
    """


class ModelDataSkippedWarning(SkippedWarning):
    """
    Parts of the waveforms that a picking model (`seis.pick.model_pick()`) does
    not annotate: fragments shorter than its window or misaligned, and
    overlapping traces of one channel that disagree (by channel, with the
    seconds that are missing).
    """


class StationSkippedWarning(SkippedWarning):
    """
    Stations `seis.pick.ar_aic()` leaves out: no vertical and two horizontals
    at the same time, or components of different sampling rates or sample
    times.
    """


class ChannelSkippedWarning(SkippedWarning):
    """
    Channels left out: those without a channel code by `seis.pick.trigger()`,
    `filterpicker()`, `baer()` and `model_pick()`, which pick by component, the
    last letter of the code; by `model_pick()` also those sampled at 2 Hz or
    less, and at each time all but one instrument where a station has several;
    by `seis.waveform.rotate()` those without the other components at the same
    times, or without an orientation; by `seis.source.local_magnitudes()` those
    that hardly stand above the noise; by `seis.waveform.reject_windows()` those
    out of the ordinary, in a window; by `seis.Spool.concatenate()` those whose
    samples lie between those of the others, which get patches of their own;
    and by `seis.spool()` those of a miniSEED
    file in an encoding that is not read, and, so by every function, the log
    channels (text, or a sampling rate of 0 Hz) of an ObsPy stream.
    """


class PhaseSkippedWarning(SkippedWarning):
    """
    Phases a `seis.taup` model cannot have (a reflection or conversion at a
    depth with no discontinuity, such as ``Pv410p`` in a crustal model or
    ``Pb`` without a Conrad, or a surface wave of no speed, ``0kmps``), or
    whose arrivals, ray paths or pierce points cannot be computed, left out.
    Or pairs of an event and a station without an arrival of any phase asked
    for (`seis.taup.travel_times()`).
    """


class DifferentialTimeSkippedWarning(SkippedWarning):
    """
    Differential times not used in a relocation: of events that are unknown
    or left out, larger than GrowClust's ``tdifmax``, or with a weight that
    HypoDD does not use (negative, or above 0 but below 1e-5).
    """


class RatioSkippedWarning(SkippedWarning):
    """
    S/P ratios that `seis.source.hash` leaves out: not positive numbers, or
    of no event in the catalog (one warning for each).
    """


class SpectrumSkippedWarning(SkippedWarning):
    """
    Windows without a spectrum (see `seis.source.SPECTRUM_STATUS`): more
    than a quarter outside the trace, too short, with NaN samples, or
    components that cannot be combined.
    """


class ClippedWarning(SkippedWarning):
    """
    Flat-topped (clipped) records left out: at least ``clip_samples``
    samples at their largest or smallest value, or on noisy plateaus near
    it (see `seis.source.clipped_traces()`).
    """


class DuplicateWarning(SkippedWarning):
    """
    Objects (picks, origins, magnitudes, focal mechanisms) that repeat a
    resource id within an event: the first is kept, the others are left out
    of the tables, and the event is kept. The message names the event, the
    kind and the id.
    """


# --------------------------------------------------------------------------
# Items without a result
# --------------------------------------------------------------------------


class FailedWarning(SeisWarning):
    """Items without a result: base class of the warnings of what failed."""


class LocationFailedWarning(FailedWarning):
    """
    Events a program did not locate or relocate, which keep their origins
    (the message gives the reason).
    """


class MechanismFailedWarning(FailedWarning):
    """Events for which HASH found no mechanism (quality E or F)."""


class FitFailedWarning(FailedWarning):
    """
    Spectra without a usable fit (see `seis.source.STATUS`); their rows
    are kept with the status and left out of the event averages. Or groups of
    events that look like a fault to `seis.catalog.fault_planes()`, but not in
    enough of its trials.
    """


class EnergyFailedWarning(FailedWarning):
    """
    Fits without a radiated energy (see `seis.source.ENERGY_STATUS`),
    most often because the noise energy is at least the signal energy;
    their energy, Me and apparent stress are NaN and left out of those
    averages, their other parameters kept.
    """


class MagnitudeFailedWarning(FailedWarning):
    """
    Events without a magnitude: no station value passed (no usable fit or
    amplitude).
    """


class GridFailedWarning(FailedWarning):
    """Stations whose travel-time grid NonLinLoc could not compute."""


class DvvFailedWarning(FailedWarning):
    """
    Current traces without a dv/v measurement (see
    `seis.waveform.DVV_STATUS`): non-finite samples, a trace constant in
    the lag window or not matching the reference, too few usable windows,
    a best stretch at the edge of the search or no positive correlation.
    Their rows stay in the table, NaN, with their ``status``.
    """


# --------------------------------------------------------------------------
# Values seis replaced or chose
# --------------------------------------------------------------------------


class AdjustedWarning(SeisWarning):
    """Values seis replaced or chose, the item kept: base class of the
    warnings of what was adjusted."""


class DepthClampedWarning(AdjustedWarning):
    """Source depths outside a model or table, moved to its edge."""


class TimeOutOfRangeWarning(SkippedWarning, AdjustedWarning):
    """
    Times outside the ``datetime64[ns]`` range (1677-09-21 to 2262-04-11).
    Those of fields a program does not need (creation times and the like)
    are stored as missing. A pick or origin time out of range leaves that
    pick or origin out of the tables (and an event whose reference origin it
    is, with an `EventSkippedWarning`), and an event GrowClust relocates to
    one is reported as not relocated.
    """


class MissingCorrelationWarning(AdjustedWarning):
    """
    Cross-correlation differential times without a coefficient (no ``cc``
    column, or ``cc`` NaN, as in a dt.cc file), given to a program that reads
    one (GrowClust's rxcor): it is taken as 1.0, which passes every
    ``min_cc`` cut.
    """


class MissingElevationWarning(AdjustedWarning):
    """Stations without an elevation, taken at sea level."""


class StationPositionWarning(SkippedWarning, AdjustedWarning):
    """
    Channels or epochs of one station at different positions where one
    position is needed (`seis.core.stations`): a pick whose candidate
    channels are at several positions (left without coordinates), rows of
    one channel epoch listed twice (the first kept), or a program with one
    position per station or label (the first listed used).
    """


class ModelPreprocessingWarning(AdjustedWarning):
    """
    A picking model's preprocessing adjusted to a trace: a band-pass that
    reaches the trace's Nyquist frequency, applied as a high-pass, or a
    resampling that leaves a single sample.
    """


# --------------------------------------------------------------------------
# Results kept, but suspect, and risky settings
# --------------------------------------------------------------------------


class QualityWarning(SeisWarning):
    """Results kept, but suspect, and risky settings: base class of the
    warnings of quality."""


class UnlinkedGroupsWarning(QualityWarning):
    """
    Groups of events that no differential time links, which HypoDD relocated as
    one cluster: their positions relative to each other mean nothing. Its
    clustering is off where ``min_obs_ct`` and ``min_obs_cc`` ask for no links.
    """


class SearchEdgeWarning(QualityWarning):
    """
    Events whose best solution is at an end of the search, which bounds it
    instead of the data: NonLinLoc's maximum-likelihood hypocentre on an
    edge of the search grid, the top especially, or much of its probability
    at a side; ISOLA's best trial source or time shift; or the bottom or top
    of the depths that Octo or REAL searches. Also a range of depths so small
    that it was probably meant in km.
    """


class LocalMinimumWarning(QualityWarning):
    """
    Events that Hypoinverse located at a depth where its iterations stopped,
    though they reach another one with a clearly lower RMS from another start,
    as they often do for shallow earthquakes.
    """


class PolarityCoverageWarning(QualityWarning):
    """
    Mechanisms whose polarities constrain little: almost all of one sign
    (a collapse or an explosion, not a double couple), or rays in a narrow
    ring of takeoff angles. The mechanisms are kept.
    """


class IllConditionedWarning(QualityWarning):
    """
    Moment tensors whose Gram matrix has a condition number above
    ``max_condition_number``: the stations constrain some elements of the
    tensor poorly (ISOLA's CN). Or focal mechanisms too alike to constrain
    the stress tensor (SATSI).
    """


class PoorFitWarning(QualityWarning):
    """
    Moment tensors whose variance reduction is below
    ``min_variance_reduction``, or whose misfit is far above the noise that their
    stated errors hold; NonLinLoc's locations with an RMS residual far
    above the pick and model errors; an inversion of dispersion curves that fits
    them badly; such an inversion, a velocity model from arrival times or a fit
    of `seis.catalog.fit_etas()` that stopped before its best model; such a fit
    with a ``branching_ratio`` or a ``tau`` that a wrong region gives; a velocity
    model that depends on the start model; S/P ratios that misfit their mechanism
    by far more than their noise; event averages of spectra with little more
    signal than noise; a fitted threshold of
    `seis.catalog.decluster_nearest_neighbors()` that may mean nothing, as the
    distances do not form two groups; or events whose depths were fixed, which
    `seis.catalog.event_planes()` and `seis.catalog.fault_planes()` find on a
    level plane that is no fault, and which, as those at the top of the velocity
    model, can have a wrong mechanism of a good grade in `seis.source.hash`.
    """


class SuspectPickWarning(QualityWarning):
    """
    Picks that are probably not what they say, which make wrong results: S picks
    at the time of a P (`seis.associate.octo.associate()`), P picks after
    the first motion (`seis.pick.polarity()`), or the one P and one S that
    `seis.pick.ar_aic()` gives for a long record.
    """


class FewStationsWarning(QualityWarning):
    """
    Local magnitudes of fewer than three stations, after others were left out
    as noise. Such a magnitude carries the sites of its stations: weak events
    keep those that read high, and come out too large.
    """


class PickUncertaintyWarning(QualityWarning):
    """
    `seis.pick.polarity()`: most picks are undecidable because of their own
    time uncertainties, which the default would decide (set
    ``pick_uncertainty=``, unless they are errors of the onset).
    """


class ModelComponentsWarning(QualityWarning):
    """
    Stations with both 1 and N (or 2 and E) components, which a picking
    model takes as one instrument. Select one, or pass
    ``flexible_horizontal_components=False``. Or stations with several
    instruments at the same time, which a SeisBench model takes as one.
    """


class CycleSkippingWarning(QualityWarning):
    """
    A WCC search bound wide enough to reach a correlation peak a whole
    period away (cycle skipping): in some window, ``max_dvv`` times its
    central lag exceeds half a period of the reference's dominant
    frequency there (see `seis.waveform.wcc()`). The measurement is made as
    asked; the default ``max_dvv`` lowers the risk. Or phase velocities whose
    number of cycles the velocity model does not settle
    (`seis.surface.measure_dispersion()`): longer periods, nearer stations or a
    better model do.
    """


class CurveWarning(QualityWarning):
    """
    Curves of `seis.surface.pick_dispersion()` that may be wrong: another one is
    at least half as strong, no ridge passes a point of ``guide``, or the image
    has too few velocities for the width of its peaks.
    """


class CoarseStoreWarning(QualityWarning):
    """
    Linear interpolation between grid nodes of a Green's-function store more
    than a tenth of the shortest S wavelength apart (at the store's
    ``max_frequency``, the one given to `seis.greens.seismograms()`, or the
    inverse of the shortest source duration, the lowest of them): the
    seismograms are approximate. Midway between nodes a tenth of
    a wavelength apart, a pulse of that frequency loses up to 5% of its
    amplitude. Use a finer store, or ``interpolation="nearest"``.
    """


class ShortWindowWarning(QualityWarning):
    """
    A window of records that ends before the S waves reach some of the stations
    (`seis.source.isola.moment_tensors()`), whose amplitudes and radiation then
    do not constrain the solution.
    """


class ShortSourceWarning(QualityWarning):
    """
    A triangle or boxcar shorter than 2/``max_frequency`` of the
    Green's-function store, or another source time function shorter than
    1/``max_frequency``: the seismograms hold frequencies the store does not.
    If you filter those out, give `seis.greens.seismograms()` the highest you
    use as ``max_frequency``.
    """


class WavenumberCapWarning(QualityWarning):
    """
    hspec96's low-frequency wavenumber cap ends the sum of a source and a
    receiver at one depth under a free surface, or near it with one of them
    on it, below the wavenumbers the static displacement needs: their static
    and late displacement may be off by tens of percent, or several times
    near the source. The cap rises with the damping ``alp`` over the FFT
    period: a larger ``alp``, or a shorter period (a shorter duration or a
    higher ``max_frequency``), raises it; larger distances need less.
    """


class ExtrapolationWarning(QualityWarning):
    """Velocities outside the range of `seis.core.velocity.vp_from_vs()` or
    `seis.core.velocity.density_from_vp()`, or far outside it in an inversion."""


class OutsideModelWarning(QualityWarning):
    """Events outside GrowClust's velocity model or travel-time grids."""


class GridSourceWarning(QualityWarning):
    """
    A travel-time grid given to GrowClust whose source is more than 1 m from
    its station (the grid of another station, or computed in another frame).
    The grid is used anyway.
    """


# --------------------------------------------------------------------------
# Others
# --------------------------------------------------------------------------


class ResponseWarning(QualityWarning):
    """
    A condition of instrument responses worth knowing about: several
    matching responses, a record that goes on after its channel's response
    changed, extrapolated response lists, polynomial offsets,
    sensitivities that differ from the stages, or a removal whose ``pre_filt``
    left less than the band of the spectra (the message names the channels).
    """


class CompatWarning(QualityWarning):
    """A note of a ``compat`` interface, where the original logs one."""


class CitationScanWarning(SkippedWarning):
    """Files or notebook cells `seis.citations.scan()` could not parse
    (a syntax error) and left out."""


__all__ = [
    "AdjustedWarning",
    "ChannelSkippedWarning",
    "CitationScanWarning",
    "ClippedWarning",
    "CoarseStoreWarning",
    "CompatWarning",
    "CurveWarning",
    "CycleSkippingWarning",
    "DepthClampedWarning",
    "DifferentialTimeSkippedWarning",
    "DuplicatePickWarning",
    "DuplicateWarning",
    "DvvFailedWarning",
    "EnergyFailedWarning",
    "EventSkippedWarning",
    "ExtrapolationWarning",
    "FailedWarning",
    "FewStationsWarning",
    "FileSkippedWarning",
    "FitFailedWarning",
    "GridFailedWarning",
    "GridSourceWarning",
    "IllConditionedWarning",
    "LocalMinimumWarning",
    "LocationFailedWarning",
    "MagnitudeFailedWarning",
    "MechanismFailedWarning",
    "MissingCorrelationWarning",
    "MissingElevationWarning",
    "MissingModeWarning",
    "MissingRayWarning",
    "MissingStationWarning",
    "MissingWaveformWarning",
    "MissingWindowWarning",
    "ModelComponentsWarning",
    "ModelDataSkippedWarning",
    "ModelPreprocessingWarning",
    "OutsideModelWarning",
    "PatchSkippedWarning",
    "PeriodSkippedWarning",
    "PhaseSkippedWarning",
    "PickSkippedWarning",
    "PickUncertaintyWarning",
    "PolarityCoverageWarning",
    "PoorFitWarning",
    "QualityWarning",
    "RatioSkippedWarning",
    "ResponseWarning",
    "SearchEdgeWarning",
    "SeisWarning",
    "ShortSourceWarning",
    "ShortWindowWarning",
    "SkippedWarning",
    "SpectrumSkippedWarning",
    "StationPositionWarning",
    "StationSkippedWarning",
    "SuspectPickWarning",
    "TimeOutOfRangeWarning",
    "UnlinkedGroupsWarning",
    "WavenumberCapWarning",
]
