"""
Multiple filter analysis of surface waves, behind
`seis.surface.measure_dispersion()` and `seis.surface.dispersion_energy()`:
which records are measured, over what distance, and the curve of each.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._patch import Spool, spool
from seis.core import _lanes, _warn
from seis.core._checks import one_or_each
from seis.core.geo import gps2dist_azimuth
from seis.core.select import NSLC, join_stations, usable_origins
from seis.core.tables import to_tables
from seis.core.times import epoch_ns

#: The last letter of the codes of the channels that each wave is measured on. The
#: radial one holds Rayleigh waves too, but also Love waves that left the great
#: circle, which are the larger ones where the source sends few Rayleigh waves.
COMPONENTS = {"rayleigh": "Z", "love": "T"}

#: The filters' centres are this many of their widths apart, so that an arrival
#: moves by less than half the width of its envelope from one to the next.
SPACING = 0.4

#: How much of a record, in periods, has to lie after the velocities searched to
#: tell the noise. With less there is no signal-to-noise ratio.
NOISE_PERIODS = 10.0

#: The curve ends where the squared width of the envelope is this share off that
#: of a single arrival.
MAX_ODD = 0.3

#: The error of an arrival time, in periods, that the source of an earthquake adds:
#: its phase changes with the period, most near the zeros of its radiation. With this
#: 95 % of the errors for random mechanisms are below twice the stated ones.
SOURCE_ERROR = 0.1

#: Why a period has no velocity, as the warnings say it.
REASONS = {
    "near": "fewer than min_wavelengths from the source",
    "weak": "with a wave below min_snr times the noise",
    "short": "with a record too short after the wave to tell the noise (take longer "
    "ones, or min_snr=0)",
    "jump": "beyond one whose envelope is not that of one wave",
}

#: What tells the number of cycles of a phase velocity: how far the S velocity of a
#: layer of the reference model may be off, by a share of it (one standard
#: deviation), with errors that are alike in layers whose depths have a ratio below
#: e to this power; and what that leaves out of the phase velocities.
MODEL_ERROR, ALIKE, REST = 0.05, 2.0, 0.003

#: The number of cycles is in doubt where the squared misfit to the reference model
#: is above the first, or that of another number less than the second larger.
FITS, CLEAR = 25.0, 9.0


# -------------------------------------------------------------------- records


def _by_source(waveforms) -> tuple[Spool, list[str], list[int]]:
    """The waveforms with one source of correlations to a patch, the id of
    that source ("" for other waveforms), and the patch each came from."""
    given = spool(waveforms)
    patches, sources, came_from = [], [], []
    for p, patch in enumerate(given):
        ids = [""]
        if "source_seed_id" in patch.coords:
            ids = np.atleast_1d(patch.coords["source_seed_id"].values).tolist()
        for i, name in enumerate(ids):
            if len(ids) > 1:
                one = patch.select(source_seed_id=(i, i + 1), samples=True)
            patches.append(one if len(ids) > 1 else patch)
            sources.append(name)
            came_from.append(p)
    return (given if len(patches) == len(given) else Spool(patches)), sources, came_from


def _positions(rows: pd.DataFrame, stations) -> np.ndarray:
    """Latitudes and longitudes of the channels ``rows``, NaN for those that
    ``stations`` lacks."""
    joined = join_stations(rows, stations, how="left")
    lost = joined["latitude"].isna().to_numpy()
    _warn.warn_events(
        sw.MissingStationWarning,
        "without coordinates left out",
        (rows["network"] + "." + rows["station"])[lost],
        noun="station(s)",
    )
    return joined[["latitude", "longitude"]].to_numpy(dtype=np.float64).T


def _covered(start, end, origin, distance, velocities) -> np.ndarray:
    """Whether records from ``start`` to ``end`` hold the arrivals of both
    ``velocities``, from a source at ``origin`` (all in ns) and ``distance``."""
    slowest, fastest = velocities
    return (start - origin <= 1e9 * distance / fastest) & (
        end - origin >= 1e9 * distance / slowest
    )


def _warn_short(what: str, names, held) -> None:
    """One warning of the records ``names`` that hold ``what``: not ``held``."""
    _warn.warn_events(
        sw.MissingWaveformWarning,
        f"hold {what}; they must reach from the arrival at velocity_max to that at "
        "velocity_min",
        np.asarray(names, dtype=object)[~held],
        noun=f"of {len(held)} record(s)",
        count=int((~held).sum()),
    )


def _catalog_sources(catalog, stations, lanes, chosen, velocities):
    """Of each event and record that holds its surface waves: the record, the
    number of the event, its id, the distance and the origin time."""
    origins, usable, _ = usable_origins(
        to_tables(catalog, read_picks=False), ("time", "latitude", "longitude")
    )
    _warn.skip_events(
        "without a reference origin with a time, latitude and longitude",
        origins["event_id"][~usable],
    )
    origins = origins[usable].reset_index(drop=True)
    time = epoch_ns(origins["time"])
    rows = pd.DataFrame(lanes.codes(chosen))
    begin, end = lanes.start[chosen], lanes.end[chosen]
    at = _positions(rows.assign(time=begin.view("datetime64[ns]")), stations)
    event = origins[["latitude", "longitude"]].to_numpy(dtype=np.float64).T
    far = gps2dist_azimuth(*event[:, :, None], *at[:, None, :])[0]
    held = _covered(begin, end, time[:, None], far, velocities)
    e, k = np.nonzero(held)
    _warn.skip_events(
        "whose surface waves no record holds", origins["event_id"].drop(np.unique(e))
    )
    known = np.isfinite(at).all(axis=0)
    names = np.array(lanes.ids)[chosen[known]]
    _warn_short("the surface waves of no event", names, held[:, known].any(axis=0))
    return chosen[k], e, origins["event_id"].to_numpy()[e], far[e, k], time[e]


def find_records(
    waveforms, wave, velocities, *, catalog, stations, distance
) -> tuple[pd.DataFrame, _lanes.Lanes]:
    """
    The records to measure, a row for each source and lane that holds the
    arrivals of both ``velocities``, and the lanes. The index numbers the pairs
    of event and lane, whatever is left out. ``start`` is the time from the
    source to the lane's first sample (s).
    """
    waveforms, sources, came_from = _by_source(waveforms)
    lanes = _lanes.given_lanes(waveforms, lags=True)
    lags = bool(lanes.lag.any())
    if lags and not lanes.lag.all():
        raise ValueError("waveforms: some have dates and some have lags")
    if not len(lanes):
        kinds = {
            "lane": np.int64,
            **dict.fromkeys(("event_id", "source_seed_id", "seed_id"), "str"),
            **dict.fromkeys(("distance", "start"), np.float64),
        }
        return pd.DataFrame(columns=list(kinds)).astype(kinds), lanes
    given = dict(catalog=catalog, stations=stations, distance=distance)
    given = {name for name, value in given.items() if value is not None}
    if given not in (
        [{"stations"}, {"distance"}] if lags else [{"catalog", "stations"}]
    ):
        raise ValueError(
            "say where the sources are: with catalog and stations for records with "
            "dates, with stations or distance for correlations"
        )

    source = np.array(sources, dtype=object)[lanes.patch]
    ids = np.array([i if i.strip(".") else "" for i in lanes.ids], dtype=object)
    letters = [c[-1:] for c in lanes.channel]
    of = COMPONENTS[wave]
    chosen = np.flatnonzero(
        [
            c in ("", of) and s[-1:] in ("", c)
            for c, s in zip(letters, source, strict=True)
        ]
    )
    if not len(chosen):
        how = (
            "; seis.waveform.rotate(waveforms, 'NE->RT', back_azimuth=...) makes it"
            if of == "T"
            else ""
        )
        raise ValueError(
            f"waveforms: no channel code ends in {of}, as {wave} waves need{how}"
        )
    event, event_id, origin = 0, "", 0
    if catalog is not None:
        chosen, event, event_id, far, origin = _catalog_sources(
            catalog, stations, lanes, chosen, velocities
        )
    elif distance is not None:
        far = one_or_each("distance", distance, len(lanes), "records")[chosen]
    else:
        if not all(source):
            raise ValueError(
                "waveforms: correlations without the id of their source "
                "(source_seed_id) need distance="
            )
        if (source == ids)[chosen].all():
            raise ValueError(
                "waveforms: correlations of channels with themselves only; put the "
                "channels into one patch before correlate(), as "
                "windows.concatenate(seed_id=None) does"
            )
        # of A with B and B with A in one patch the first, and not A with A
        pairs = zip(np.array(came_from)[lanes.patch], source, ids, strict=True)
        pairs = pd.Series([(p, *sorted(pair)) for p, *pair in pairs])[chosen]
        chosen = chosen[~pairs.duplicated() & (source != ids)[chosen]]
        ends = [i.split(".") for i in (*source[chosen], *ids[chosen])]
        ends = _positions(pd.DataFrame(ends, columns=list(NSLC)), stations)
        far = gps2dist_azimuth(*ends[:, : len(chosen)], *ends[:, len(chosen) :])[0]
        known = np.isfinite(far)
        chosen, far = chosen[known], far[known]
    table = pd.DataFrame(
        {
            "lane": chosen,
            "event_id": event_id,
            "source_seed_id": source[chosen],
            "seed_id": ids[chosen],
            "distance": far,
            "start": [
                -lanes.since(o, k)
                for o, k in zip(
                    np.broadcast_to(origin, len(chosen)).tolist(),
                    chosen.tolist(),
                    strict=True,
                )
            ],
        },
        index=chosen + len(lanes) * event,
    ).astype(dict.fromkeys(("event_id", "source_seed_id", "seed_id"), "str"))
    begin, end = lanes.start[chosen], lanes.end[chosen]
    if lags:  # (either side of a correlation will do)
        begin, end = np.maximum(begin, -end), np.maximum(end, -begin)
    held = _covered(begin, end, origin, far, velocities)
    names = [i or f"record {n}" for n, i in table["seed_id"].items()]
    _warn_short("no surface wave", names, held)
    return table[held], lanes


# -------------------------------------------------------------------- filters


def filter_width(alpha: float) -> float:
    """The width of a filter over its centre frequency: exp(-alpha (f/f0 - 1)²)
    is a Gaussian of this standard deviation in f/f0."""
    return 1.0 / np.sqrt(2.0 * alpha)


def shortest_period(step, alpha: float):
    """The shortest period (s) that records of samples ``step`` (s) apart can be
    measured at: twice the width above its last filter is still below the
    Nyquist frequency."""
    w = filter_width(alpha)
    return 2.0 * step * (1.0 + 2.0 * w) * (1.0 + 2.5 * w)


def centres(periods, alpha: float) -> np.ndarray:
    """The periods of the filters that measure ``periods``: they go further, as
    a sloping spectrum shifts the period of an arrival, and as the curvature at
    a period needs its neighbours."""
    w = filter_width(alpha)
    ends = (
        np.log(periods.min() / (1.0 + 2.5 * w)),
        np.log(periods.max() * (1.0 + 2.5 * w)),
    )
    n = int(np.ceil((ends[1] - ends[0]) / (SPACING * w))) + 1
    return np.exp(np.linspace(*ends, n))


def filtered(lanes, record, periods, velocities, alpha) -> SimpleNamespace | None:
    """
    A record through a Gaussian filter around each of ``periods``: the analytic
    signals (``samples``, a row for each), their times after the source (``time``,
    ``step`` apart), and which of the times after the ``window`` of the velocities
    tell the noise (``quiet``). None if a sample is not finite.
    """
    k, longest = int(record.lane), periods.max()
    step = 1.0 / float(lanes.rate[k])
    begin, end = (record.distance / v for v in reversed(velocities))
    margin = 1.5 * NOISE_PERIODS * longest
    x, start, count = None, record.start, int(lanes.npts[k])
    if lanes.lag[k]:
        x, start = _folded(lanes.samples(k), start / step, end / step)
        start, count = start * step, len(x)
    first = max(int((begin - margin - start) / step), 0)
    last = min(int((end + margin - start) / step) + 2, count)
    x = lanes.read([k], [first], [last - first])[0] if x is None else x[first:last]
    start += first * step
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        return None
    x = x - x.mean()
    # only what is outside the velocities is tapered, over a period at most
    time = start + step * np.arange(len(x))
    rise = np.clip(begin - time[0], step, longest)
    fall = np.clip(time[-1] - end, step, longest)
    ramp = np.minimum((time - time[0]) / rise, (time[-1] - time) / fall)
    x *= np.sin(0.5 * np.pi * np.clip(ramp, 0.0, 1.0)) ** 2

    # as many zeros as the longest filter rings, and at least four samples of the
    # shortest period
    room = len(x) + longest / filter_width(alpha) / step
    n = 1 << int(np.ceil(np.log2(room)))
    m = n
    while m > 2 and 8.0 * n * step / m <= periods.min():
        m //= 2
    frequency = np.fft.rfftfreq(n, step)[: m // 2]
    gain = 2.0 * np.exp(-alpha * (frequency * periods[:, None] - 1.0) ** 2)
    spectra = np.zeros((len(periods), m), dtype=np.complex128)
    spectra[:, : m // 2] = gain * np.fft.rfft(x, n)[: m // 2]
    samples = np.fft.ifft(spectra) * (m / n)
    time = start + step * (n // m) * np.arange(m)
    inside = time <= start + step * (len(x) - 1)
    time, samples = time[inside], samples[:, inside]
    quiet = (time > end) & (time < time[-1] - fall)
    return SimpleNamespace(
        time=time,
        step=step * (n // m),
        samples=samples,
        quiet=quiet,
        window=(begin, end),
    )


def _folded(x, first: float, last: float) -> tuple[np.ndarray, float]:
    """A correlation whose first sample is ``first`` samples after zero lag, the
    longer side at positive lags, and its own first. As far as it has both
    sides it is their mean, if both hold the wave (up to ``last``)."""
    if -first > first + len(x) - 1:
        x, first = x[::-1], -(first + len(x) - 1)
    middle = -round(2.0 * first) / 2.0  # (of a sample, or halfway between two)
    if middle < last:
        return x, first
    x = x.astype(np.float64)
    both = x[: round(2.0 * middle) + 1]
    both[:] = 0.5 * (both + both[::-1])
    return x, -middle


# --------------------------------------------------------------------- curves


def _arrivals(waves, periods, alpha) -> SimpleNamespace:
    """
    The maxima of the envelopes between the velocities searched, by filter:
    their time, angular frequency, phase, height and width (s), the filter's
    ``band`` (rad/s) and the signal-to-noise ratio, NaN where the record is too
    short to tell the noise. ``rows`` are the ends of each filter's.
    """
    time, step, z = waves.time, waves.step, waves.samples
    e = np.abs(z)
    inside = (time[1:-1] >= waves.window[0]) & (time[1:-1] <= waves.window[1])
    top = (e[:, 1:-1] > e[:, :-2]) & (e[:, 1:-1] >= e[:, 2:])
    # (products of two smaller samples, whose angle is the frequency, can be 0)
    heard = (e[:, :-2] > 1e-150) & (e[:, 2:] > 1e-150)
    row, k = np.nonzero(top & heard & inside)
    k += 1
    # a parabola through the logarithm of the envelope, exact for a Gaussian
    before, at, after = (np.log(e[row, k + i]) for i in (-1, 0, 1))
    bend = 2.0 * at - before - after
    # rounding errors of a silent record have maxima too, some of them flat
    row, k, before, at, after, bend = (
        v[bend > 0] for v in (row, k, before, at, after, bend)
    )
    offset = 0.5 * (after - before) / bend
    height = np.exp(at + 0.25 * (after - before) * offset)
    turn = [np.angle(z[row, k + i] * np.conj(z[row, k + i - 1])) for i in (0, 1)]
    speed, change = 0.5 * (turn[0] + turn[1]), turn[1] - turn[0]

    # the median of the envelope, which short arrivals hardly change
    noise = np.full(len(periods), np.nan)
    enough = waves.quiet.sum() * step >= NOISE_PERIODS * periods
    if enough.any():
        middle = np.median(e[np.ix_(enough, waves.quiet)], axis=1)
        noise[enough] = middle / np.sqrt(np.log(4.0))
    with np.errstate(divide="ignore"):
        snr = height / noise[row]
    return SimpleNamespace(
        rows=np.searchsorted(row, np.arange(len(periods) + 1)),
        row=row,
        time=time[k] + step * offset,
        omega=(speed + change * offset) / step,
        phase=np.angle(z[row, k]) + speed * offset + 0.5 * change * offset**2,
        height=height,
        width=step / np.sqrt(bend),
        band=2.0 * np.pi / periods[row] * filter_width(alpha),
        snr=snr,
    )


def _follow(found, at: int, direction: int) -> tuple[list[int], str]:
    """The arrivals after ``at`` towards longer (1) or shorter periods (-1),
    always the nearest one, and why they end."""
    chain, row = [at], int(found.row[at]) + direction
    while 0 <= row < len(found.rows) - 1:
        here = np.arange(found.rows[row], found.rows[row + 1])
        if not len(here):
            return chain, "jump"
        last = chain[-1]
        apart = np.abs(found.time[here] - found.time[last])
        new = here[np.argmin(apart)]
        slower = direction * (found.omega[last] - found.omega[new])
        if apart.min() > found.width[last] or slower <= 0:
            return chain, "jump"
        if found.fault[new]:
            return chain, found.fault[new]
        chain.append(new)
        row += direction
    return chain, "weak"


def _starts(found, periods, wanted, distance, options) -> tuple[list[int], np.ndarray]:
    """Arrivals to follow the curve from, best first, and why each filter has none
    (""): the one nearest to ``options.guide``, else the strongest at each period
    from the longest, where the higher modes are weakest. Those of an unknown
    signal-to-noise ratio (with a ``min_snr`` of 0) come last: they can be noise."""
    if options.guide is None:
        usable = periods <= 1.01 * wanted.max()
    else:
        off = np.abs(np.log(periods / options.guide[0, 0]))
        usable = off == off.min()
    starts, why = [], np.full(len(periods), "weak", dtype=object)
    for row in range(len(periods))[::-1]:
        here = np.arange(found.rows[row], found.rows[row + 1])
        far = here[found.time[here] >= options.min_wavelengths * periods[row]]
        if len(far):
            best = found.height[far]
            if options.guide is not None:
                best = -np.abs(found.time[far] - distance / options.guide[0, 1])
            at = far[np.argmax(best)]
            why[row] = found.fault[at]
            if usable[row] and not why[row]:
                starts.append(at)
        elif len(here):
            why[row] = "near"
    if options.guide is not None:
        why[:] = why[usable]
    return sorted(starts, key=lambda at: np.isnan(found.snr[at])), why


def _slope(x, y, reach) -> np.ndarray:
    """The slope of the curve ``y`` at each of the increasing ``x``, over
    ``reach`` to both sides or to the ends."""
    low, high = np.maximum(x - reach, x[0]), np.minimum(x + reach, x[-1])
    return (np.interp(high, x, y) - np.interp(low, x, y)) / (high - low)


def _curve(found, at: int) -> SimpleNamespace:
    """
    The arrivals of one wave around ``at`` (``chain``, by increasing frequency),
    why they end at long and at short periods (``ends``), and how far the
    envelope is off that of one arrival, as a share of its squared width
    (``odd``).

    The slope of the curve tells the width of a single arrival's envelope.
    Another wave shows where it is wider or narrower: at a zero of the source's
    spectrum, or where two modes overlap, the curve ends.
    """
    longer, end = _follow(found, at, 1)
    shorter, begin = _follow(found, at, -1)
    chain, start = np.array(longer[:0:-1] + shorter), len(longer) - 1
    omega, band = found.omega[chain], found.band[chain]
    if omega[-1] - omega[0] < band[0]:  # (what only overlapping filters see)
        return SimpleNamespace(chain=chain[:0], ends=(begin, begin))
    single = 1.0 + (_slope(omega, found.time[chain], band) * band**2) ** 2
    odd = (found.width[chain] * band) ** 2 / single - 1.0
    torn = np.abs(odd) > MAX_ODD
    if torn[start]:
        return SimpleNamespace(chain=chain[:0], ends=("jump", "jump"))
    before, after = np.flatnonzero(torn[:start]), start + np.flatnonzero(torn[start:])
    low, high = omega[0], omega[-1]
    # filters less than a width from a jump still see what makes it
    if len(before):
        low, end = omega[before[-1] + 1] + band[before[-1] + 1], "jump"
    if len(after):
        high, begin = omega[after[0] - 1] - band[after[0] - 1], "jump"
    part = slice(np.searchsorted(omega, low), np.searchsorted(omega, high, "right"))
    return SimpleNamespace(
        chain=chain[part], ends=(end, begin), odd=(odd / single)[part]
    )


def reference(layers, derivatives) -> SimpleNamespace:
    """
    What a model of ``layers`` says of the phase velocities: the ``velocity`` at
    each period and the ``covariance`` of their relative errors, if its S
    velocities are wrong as `MODEL_ERROR` has it. ``derivatives`` are the rows of
    `seis.surface.sensitivity()` for them.
    """
    top, vs = layers["depth"].to_numpy(), layers["vs"].to_numpy()
    top = top - top[0]
    by_layer = derivatives["dvelocity_dvs"].to_numpy().reshape(-1, len(top))
    velocity = derivatives["velocity"].to_numpy()[:: len(top)]
    middle = np.append(0.5 * (top[1:] + top[:-1]), 1.2 * top[-1])
    depth = np.log(np.maximum(middle, 1.0))
    alike = np.exp(-np.abs(np.subtract.outer(depth, depth)) / ALIKE)
    share = MODEL_ERROR * by_layer * vs / velocity[:, None]
    return SimpleNamespace(velocity=velocity, covariance=share @ alike @ share.T)


def measure(waves, periods, wanted, distance, options, reference) -> SimpleNamespace:
    """
    The curve of one record at the periods ``wanted``: ``why`` each has none
    (""), the ``velocity`` and its ``uncertainty``, a row for the group and one
    for the phase velocities, NaN where there is none, the ``snr`` and the
    ``n_wavelengths``. Phase velocities need a `reference()`; see `_phases()`.
    """
    found = _arrivals(waves, periods, options.alpha)
    found.fault = np.where(np.isnan(found.snr), "short", "weak")
    found.fault[np.nan_to_num(found.snr) >= options.min_snr] = ""
    starts, why = _starts(found, periods, wanted, distance, options)
    if not distance:  # (no wave travels between channels at one place)
        starts, why[:] = [], "near"
    why = why[np.searchsorted(periods, 1.01 * wanted, "right") - 1]
    out = SimpleNamespace(why=why, settled=True)
    for name in ("velocity", "uncertainty", "cycles_from_reference"):
        setattr(out, name, np.full((2, len(wanted)), np.nan))
    for name in ("snr", "n_wavelengths"):
        setattr(out, name, np.full(len(wanted), np.nan))
    for at in starts:
        curve = _curve(found, at)
        chain = curve.chain
        omega, time, band = found.omega[chain], found.time[chain], found.band[chain]
        reach = np.minimum(omega - omega[:1], omega[-1:] - omega)
        wide = reach >= band
        if wide.any():
            break
    else:
        if starts:
            why[why == ""] = curve.ends[1]
        return out
    ask = 2.0 * np.pi / wanted
    why[:] = ""
    why[ask < omega[0]], why[ask > omega[-1]] = curve.ends

    # Where the curve bends, the maximum of an envelope is late by half the curvature
    # over the envelope's squared width.
    reach, width = np.minimum(reach, 3.0 * band), found.width[chain]
    lower, upper = (np.interp(omega + s * reach, omega, time) for s in (-1, 1))
    late = 0.5 * (lower - 2.0 * time + upper)[wide] / (reach * width)[wide] ** 2
    late = np.interp(omega, omega[wide], late)

    # noise, or other waves, as a share of the wave
    near = np.abs(omega[:, None] - omega) <= band[:, None]
    other = np.sqrt(4.0 / 3.0 * (near @ curve.odd**2) / near.sum(axis=1))
    other = np.fmax(other, 1.0 / found.snr[chain])
    error = other * band * width**2 / np.sqrt(2.0)
    source = options.source_error * 2.0 * np.pi / omega
    error = np.sqrt(error**2 + late**2 + source**2)

    time_at = np.interp(ask, omega, time - late)
    out.velocity[0] = distance / time_at
    out.uncertainty[0] = out.velocity[0] * np.interp(ask, omega, error) / time_at
    out.snr = np.interp(ask, omega, found.snr[chain])
    out.n_wavelengths = time_at / wanted
    why[(why == "") & (out.n_wavelengths < options.min_wavelengths)] = "near"
    if reference is not None and (why == "").any():
        _phases(out, found, chain, other, ask, distance, reference, options)
    out.velocity[:, why != ""] = np.nan
    return out


def _phases(out, found, chain, other, ask, distance, reference, options) -> None:
    """Add to the curve ``out`` its phase velocities and how many cycles they are
    from the ``reference``, and whether that settles their number (``settled``)."""
    omega, time, band = found.omega[chain], found.time[chain], found.band[chain]
    # the phase k r, less the turn that the filter's band gives it, unwrapped
    turned = 0.5 * np.arctan(band**2 * _slope(omega, time, band))
    kr = omega * time - found.phase[chain] + options.source_phase - turned
    step = np.diff(kr) - 0.5 * (time[1:] + time[:-1]) * np.diff(omega)
    kr[1:] -= 2.0 * np.pi * np.cumsum(np.round(step / (2.0 * np.pi)))
    kr = np.interp(ask, omega, kr)
    error = np.hypot(np.interp(ask, omega, other), 0.1 * np.interp(ask, omega, turned))
    # One count of cycles for the curve: a wrong one adds the same phase at all
    # periods, and a wrong reference about the same share of the phase.
    expected = ask * distance / reference.velocity
    cycles = (expected - kr) / (2.0 * np.pi)
    use = np.flatnonzero(out.why == "")
    covariance = reference.covariance[np.ix_(use, use)]
    covariance = covariance + np.diag(REST**2 + (error[use] / expected[use]) ** 2)
    # With n more cycles the phases are off by a + b n, as a share of the expected
    # ones, so the misfit is a parabola in n. Its least value can lie outside the
    # numbers that suit single periods. The three whole numbers around it, or from the
    # lowest with a positive phase at all periods, hold the best and the second.
    a, b = kr[use] / expected[use] - 1.0, 2.0 * np.pi / expected[use]
    weighed = np.linalg.solve(covariance, b)
    least = np.round(-(weighed @ a) / (weighed @ b))
    lowest = np.floor(-kr[use].min() / (2.0 * np.pi)) + 1.0
    count = max(least - 1.0, lowest) + np.arange(3.0)
    off = a + b * count[:, None]
    misfit = (off * np.linalg.solve(covariance, off.T).T).sum(axis=1)
    best, second = np.argsort(misfit)[:2]
    out.settled = bool(misfit[best] < FITS and misfit[second] - misfit[best] > CLEAR)
    kr += 2.0 * np.pi * count[best]
    kr /= 1.0 + options.ahead / kr**2  # (less 1 / kr, but never negative)
    out.velocity[1] = ask * distance / kr
    out.uncertainty[1] = out.velocity[1] / kr * error
    out.cycles_from_reference[1] = cycles - count[best]


def result(records, wave: str, periods, curves) -> pd.DataFrame:
    """The table of the ``curves`` of ``records``, a row for each velocity."""
    v = {
        k: np.reshape([getattr(c, k) for c in curves], (-1, 2, len(periods)))
        for k in ("velocity", "uncertainty", "cycles_from_reference")
    }
    curve, kind, p = at = np.nonzero(np.isfinite(v["velocity"]))
    of_wave = {
        k: np.reshape([getattr(c, k) for c in curves], (-1, len(periods)))[curve, p]
        for k in ("snr", "n_wavelengths")
    }
    number = np.array([c.record for c in curves], dtype=np.int64)[curve]
    settled = np.array([c.settled for c in curves], dtype=bool)[curve]
    of = records.loc[number].reset_index(drop=True)
    return pd.DataFrame(
        {
            "record": number,
            **{k: of[k] for k in ("event_id", "source_seed_id", "seed_id")},
            "wave": wave,
            "velocity_type": np.array(["group", "phase"])[kind],
            "mode": 0,
            "period": periods[p],
            "velocity": v["velocity"][at],
            "uncertainty": v["uncertainty"][at],
            "distance": of["distance"],
            **of_wave,
            "cycles_from_reference": v["cycles_from_reference"][at],
            "cycles_settled": settled | (kind == 0),
        }
    )


def shared_waves(records, curves) -> list[str]:
    """The records in which one wave is measured for two events, with these: at one
    period it arrives less than a period apart."""
    rows = curves.drop_duplicates(["record", "period"])
    rows = rows.join(records[["lane", "start"]], on="record")
    rows["arrival"] = rows["distance"] / rows["velocity"] - rows["start"]
    rows = rows.sort_values(["lane", "period", "arrival"])
    by = rows.groupby(["lane", "period"])
    near = by["arrival"].diff() < rows["period"]
    first, second = by["event_id"].shift()[near], rows["event_id"][near]
    pairs = (sorted(ids) for ids in zip(first, second, strict=True))
    names = zip(rows["seed_id"][near], pairs, strict=True)
    return list(dict.fromkeys(f"{name} ({a}, {b})" for name, (a, b) in names))
