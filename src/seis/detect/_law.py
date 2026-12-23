"""How often noise gives a statistic: the law of its peaks, from theory or
fitted to records."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import optimize, signal, special

DAY = 86400.0

#: The peaks of noise that a law is fitted to: the largest, but for this share
#: of them at the top, which may be earthquakes.
PEAKS = 300
CENSORED = 0.1
#: The shares of the peaks of noise with earthquakes that these do not reach.
LOWER = 0.05, 0.3


class Law(NamedTuple):
    r"""
    The rate of peaks of the statistic from ``c`` on,
    $K c^{a - 1/2} (1 - c)^{b - 1/2}$ a day: the density of a beta
    distribution, that of the statistic of noise, times how fast it changes.
    """

    #: The natural logarithm of $K$.
    log_scale: float
    a: float
    b: float

    @property
    def commonest(self):
        """The statistic that noise has most often: the law is for larger ones."""
        return np.maximum((self.a - 0.5) / (self.a + self.b - 1.0), 1e-9)

    def log_rate(self, c):
        """The natural logarithm of the peaks a day from ``c`` on."""
        c = np.maximum(c, self.commonest)
        with np.errstate(divide="ignore"):  # (none are above 1)
            fall = (self.b - 0.5) * np.log1p(-c)
        return self.log_scale + (self.a - 0.5) * np.log(c) + fall

    def level(self, rate: float) -> float:
        """The statistic that has ``rate`` peaks a day from it on."""

        def above(c):
            return self.log_rate(c) - np.log(rate)

        if above(self.commonest) <= 0.0:
            return self.commonest
        return float(optimize.brentq(above, self.commonest, 1.0 - 1e-15, xtol=1e-12))


def theoretical(basis: np.ndarray, windows: np.ndarray, rate: float) -> Law:
    """
    The law for noise in the band of the events: Gaussian, and of the spectrum
    that their ``windows`` (event, channel, sample) have on each channel.

    Harris (2006) gives the distribution of the statistic, and Rice (1945) how
    often a process with a spectrum crosses a level.
    """
    d, _, size = basis.shape
    length = 2 * size
    omega = 2.0 * np.pi * np.fft.rfftfreq(length, 1.0 / rate) * DAY
    power = np.abs(np.fft.rfft(basis, length)) ** 2
    # (a smooth spectrum: that of a window has the peaks and holes of chance)
    segment = max(size // 8, 8)
    _at, noise = signal.welch(windows, rate, nperseg=segment, nfft=length, axis=-1)
    noise = noise.mean(axis=0)
    noise[:, 0] = 0.0  # (the mean of a window is taken off)
    seen = (power * noise).sum(axis=0)
    share = seen.sum() / d / (size * noise.sum())
    dimension = max(1.0 / share, d + 2.0)
    a, b = d / 2, (dimension - d) / 2
    inside = (seen * omega**2).sum() / seen.sum()
    return Law(
        0.5 * np.log(2.0 / np.pi * inside)
        + special.gammaln((dimension - 1) / 2)
        - special.gammaln(dimension / 2)
        - 0.5 * np.log(2.0)
        - special.betaln(a, b),
        a,
        b,
    )


def fitted(peaks: np.ndarray, per_day: float, dimensions: int) -> Law:
    """
    The law that the largest of ``peaks`` have (the largest statistic of each
    of as many pieces of noise, ``per_day`` of them a day), by maximum
    likelihood.
    """
    peaks = np.sort(peaks)
    n = len(peaks)
    used = min(PEAKS, n // 2)
    low = peaks[n - used - 1]
    top = int(np.ceil(CENSORED * used))
    x = peaks[n - used : n - top]
    a = dimensions / 2
    expected = -np.log1p(-used / n)  # (of a piece, above `low`)

    def law(b):
        rise = (a - 0.5) * np.log(low) + (b - 0.5) * np.log1p(-low)
        return Law(np.log(expected * per_day) - rise, a, b)

    def misfit(log_b):
        of = law(np.exp(log_b))
        slope = (of.b - 0.5) / (1.0 - x) - (a - 0.5) / x
        if (slope <= 0.0).any():
            return np.inf
        rate, last = np.exp(of.log_rate(x)) / per_day, np.exp(of.log_rate(x[-1]))
        return -(np.log(rate * slope) - rate).sum() - top * np.log(
            -np.expm1(-last / per_day)
        )

    # (that of an exponential distribution from `low` on)
    slope = 1.0 / max((x - low).mean(), 1e-9)
    guess = np.log(0.5 + (slope + (a - 0.5) / low) * (1.0 - low))
    bounds = guess - 1.5, guess + 1.5
    found = optimize.minimize_scalar(misfit, bounds=bounds, method="bounded")
    return law(float(np.exp(found.x)))


def lower(peaks: np.ndarray, per_day: float, dimensions: int) -> Law:
    """
    The law that has as many of the ``peaks`` of `fitted()` as there are below
    two small ones, whatever the larger ones are: some may be earthquakes.
    """
    shares, a = np.array(LOWER), dimensions / 2
    x, rate = np.quantile(peaks, shares), -np.log(shares)
    rise, fall = (a - 0.5) * np.log(x), np.log1p(-x)
    b = 0.5 + (np.log(rate) - rise) @ [1.0, -1.0] / (fall @ [1.0, -1.0])
    return Law(np.log(rate[0] * per_day) - rise[0] - (b - 0.5) * fall[0], a, b)
