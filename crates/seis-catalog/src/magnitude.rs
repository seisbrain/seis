//! The distribution of magnitudes: completeness magnitudes and b-values.
//!
//! The Gutenberg-Richter law, `log10 N(M) = a - b M` for the number `N(M)`
//! of events of magnitude `M` or larger, makes the magnitudes above a
//! completeness magnitude exponential, with the rate `beta = b ln 10`.
//!
//! Catalogs round magnitudes, so every function first groups them into bins
//! `magnitude_bin` wide, centred on its multiples, and uses the estimator
//! for grouped magnitudes. A rounded catalog and an unrounded one then give
//! the same answer. The arithmetic on bins is in integers, so the order of
//! the magnitudes does not matter to it.

use std::f64::consts::LN_10;

use seis_check::{CheckError, Result, each, finite, nonnegative, positive, require, within};

/// The part of a bin by which a magnitude may lie beside a bin's edge and
/// count as on it: 2.35 / 0.1 is not quite 23.5, least of all from a
/// 32-bit float.
const EDGE: f64 = 1e-4;

/// Magnitudes beyond this, up or down, are codes for a missing value
/// (-99, 99.9) rather than magnitudes.
pub const MAX_MAGNITUDE: f64 = 20.0;

/// The narrowest and the widest bin.
pub const MAGNITUDE_BINS: (f64, f64) = (0.01, 1.0);

/// Settings of the functions; each names those it reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Width of the magnitude bins; 0 takes the magnitudes as continuous.
    pub magnitude_bin: f64,
    /// What [`Method::MaximumCurvature`] adds to the fullest bin.
    pub correction: f64,
    /// The goodness of fit (%) that [`Method::GoodnessOfFit`] asks for.
    pub min_goodness: f64,
    /// The range of cutoffs over which [`Method::BValueStability`]
    /// averages the b-value.
    pub stability_range: f64,
    /// The smallest magnitude difference [`b_positive`] uses; `None` is one
    /// bin, or any difference above 0 for continuous magnitudes.
    pub min_difference: Option<f64>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            magnitude_bin: 0.1,
            correction: 0.2,
            min_goodness: 95.0,
            stability_range: 0.5,
            min_difference: None,
        }
    }
}

impl Params {
    /// Check the values.
    pub fn validate(&self) -> Result<()> {
        let (low, high) = MAGNITUDE_BINS;
        let bin = self.magnitude_bin;
        require(
            "magnitude_bin",
            bin,
            bin == 0.0 || (low <= bin && bin <= high),
            &format!("must be 0 or from {low} to {high}"),
        )?;
        nonnegative("correction", self.correction)?;
        within("min_goodness", self.min_goodness, 0.0, 100.0)?;
        positive("stability_range", self.stability_range)?;
        if let Some(d) = self.min_difference {
            nonnegative("min_difference", d)?;
        }
        Ok(())
    }

    /// Check the values for [`completeness_magnitude`] by `method`, which
    /// needs bins, and for [`Method::BValueStability`] more than one cutoff
    /// in `stability_range`. Returns their number, from the start of the
    /// range up to, not including, its end.
    pub fn validate_completeness(&self, method: Method) -> Result<usize> {
        self.validate()?;
        let bin = positive("magnitude_bin", self.magnitude_bin)?;
        let range = self.stability_range;
        let cutoffs = bin_from(range.min(2.0 * MAX_MAGNITUDE), bin).max(1) as usize;
        let enough = cutoffs > 1 || method != Method::BValueStability;
        let rule = "must be more than one magnitude bin";
        require("stability_range", range, enough, rule)?;
        Ok(cutoffs)
    }
}

/// How [`completeness_magnitude`] chooses the cutoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// The fullest bin, the point of maximum curvature of the cumulative
    /// distribution (Wiemer and Wyss, 2000), plus a correction. The lowest
    /// of several equally full bins.
    MaximumCurvature,
    /// The lowest cutoff above which the Gutenberg-Richter law fits the
    /// cumulative distribution well enough (Wiemer and Wyss, 2000).
    GoodnessOfFit,
    /// The lowest cutoff whose b-value is within its uncertainty of the mean
    /// over the cutoffs that follow (Cao and Gao, 2002; Woessner and Wiemer,
    /// 2005).
    BValueStability,
}

/// The result of [`completeness_magnitude`]: the completeness magnitude, and
/// for each cutoff (every bin from the smallest magnitude to the largest)
/// what the methods compare.
#[derive(Clone, Debug, PartialEq)]
pub struct Completeness {
    /// The completeness magnitude; NaN if no cutoff meets the criterion.
    pub completeness_magnitude: f64,
    /// The centre of each bin.
    pub cutoff: Vec<f64>,
    /// Events in the bin or above.
    pub n_events: Vec<i64>,
    /// Their b-value; NaN where fewer than two bins hold events.
    pub b_value: Vec<f64>,
    /// Its standard deviation.
    pub b_value_uncertainty: Vec<f64>,
    /// How well the Gutenberg-Richter law fits them (%): 100 less the
    /// summed misfit of the cumulative counts, over their sum.
    pub goodness_of_fit: Vec<f64>,
    /// The mean b-value of the cutoffs from this one on within
    /// `stability_range`; NaN where one of them has none.
    pub mean_b_value: Vec<f64>,
}

/// The result of [`b_value`].
#[derive(Clone, Debug, PartialEq)]
pub struct BValue {
    /// The slope of the Gutenberg-Richter law.
    pub b_value: f64,
    /// Its standard deviation.
    pub b_value_uncertainty: f64,
    /// log10 of the number of events of magnitude 0 or larger that the law
    /// gives for the time and region of the catalog.
    pub a_value: f64,
    /// The completeness magnitude used, the centre of a bin.
    pub completeness_magnitude: f64,
    /// Events at or above it.
    pub n_events: i64,
}

/// The result of [`b_positive`].
#[derive(Clone, Debug, PartialEq)]
pub struct BPositive {
    /// The slope of the Gutenberg-Richter law.
    pub b_value: f64,
    /// Its standard deviation.
    pub b_value_uncertainty: f64,
    /// The smallest difference used.
    pub min_difference: f64,
    /// Differences of at least that.
    pub n_differences: i64,
}

/// `x` without the noise of its last digits: 12 bins of 0.1 are 1.2, not
/// 1.2000000000000002.
fn tidy(x: f64) -> f64 {
    (x * 1e9).round() / 1e9
}

/// The bin of a magnitude. One on the edge between two is in the upper.
fn bin_of(magnitude: f64, width: f64) -> i64 {
    (magnitude / width + 0.5 + EDGE).floor() as i64
}

/// The lowest bin whose centre is not below `x`.
fn bin_from(x: f64, width: f64) -> i64 {
    (x / width - EDGE).ceil() as i64
}

/// The magnitude from which events are at or above a completeness magnitude:
/// the lower edge of the bin that it counts as.
pub(crate) fn lowest(completeness_magnitude: f64, params: &Params) -> Result<f64> {
    params.validate()?;
    let given = check_completeness(completeness_magnitude)?;
    let bin = params.magnitude_bin;
    Ok(if bin > 0.0 {
        tidy((bin_from(given, bin) as f64 - 0.5) * bin)
    } else {
        given
    })
}

fn check(magnitudes: &[f64], params: &Params) -> Result<()> {
    params.validate()?;
    check_magnitudes("magnitudes", magnitudes)
}

/// Check a completeness magnitude.
pub(crate) fn check_completeness(magnitude: f64) -> Result<f64> {
    let name = "completeness_magnitude";
    within(name, magnitude, -MAX_MAGNITUDE, MAX_MAGNITUDE)
}

/// Check magnitudes called `name`.
pub(crate) fn check_magnitudes(name: &str, magnitudes: &[f64]) -> Result<()> {
    let rule = format!("must be from -{MAX_MAGNITUDE} to {MAX_MAGNITUDE}");
    each(name, magnitudes, &rule, |m| m.abs() <= MAX_MAGNITUDE)
}

/// The b-value and its standard deviation of `n` magnitudes whose offsets
/// from the cutoff have the mean `mean` and the sum of squared deviations
/// `squares`; `None` for fewer than two or for equal ones.
///
/// For magnitudes in bins, the estimate of Tinti and Mulargia (1987),
/// `beta = ln(1 + bin / mean) / bin`; for continuous ones (`bin` 0), its
/// limit `1 / mean` (Aki, 1965). The standard deviation is that of Shi and
/// Bolt (1982): the standard error of the mean magnitude times the
/// derivative of the estimate, which is `ln 10 b^2` for `bin` 0.
fn estimate(n: f64, mean: f64, squares: f64, bin: f64) -> Option<(f64, f64)> {
    if n < 2.0 || squares <= 0.0 {
        return None;
    }
    let beta = if bin > 0.0 {
        (bin / mean).ln_1p() / bin
    } else {
        1.0 / mean
    };
    let error = (squares / (n * (n - 1.0))).sqrt();
    Some((beta / LN_10, error / (mean * (mean + bin)) / LN_10))
}

/// Sums over magnitudes in bins, as whole bins above a cutoff.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    n: u128,
    offsets: u128,
    squares: u128,
}

impl Sums {
    fn of(offsets: impl Iterator<Item = i64>) -> Self {
        offsets.fold(Self::default(), |s, k| {
            let k = u128::from(k.unsigned_abs());
            Self {
                n: s.n + 1,
                offsets: s.offsets + k,
                squares: s.squares + k * k,
            }
        })
    }

    /// The sums with the cutoff one bin lower, where `count` events are.
    fn lower(self, count: u64) -> Self {
        Self {
            n: self.n + u128::from(count),
            offsets: self.offsets + self.n,
            squares: self.squares + 2 * self.offsets + self.n,
        }
    }

    fn b_value(self, bin: f64) -> Option<(f64, f64)> {
        let n = self.n as f64;
        let mean = self.offsets as f64 / n * bin;
        let squares = (self.n * self.squares - self.offsets * self.offsets) as f64 / n;
        estimate(n, mean, squares * bin * bin, bin)
    }
}

/// The b-value and its standard deviation of continuous `offsets` from the
/// cutoff.
fn continuous(offsets: &[f64]) -> Option<(f64, f64)> {
    let n = offsets.len() as f64;
    let mean = offsets.iter().sum::<f64>() / n;
    let squares = offsets.iter().map(|x| (x - mean).powi(2)).sum();
    estimate(n, mean, squares, 0.0)
}

/// Why `n` values `what` have no b-value.
fn undetermined(n: usize, what: &str) -> CheckError {
    let equal = if n < 2 { "" } else { " equal ones" };
    let rule = format!("must have at least 2 different {what}, got {n}{equal}");
    CheckError::value("magnitudes", rule)
}

/// The b-value and the a-value of the magnitudes at or above
/// `completeness_magnitude`, by maximum likelihood (Aki, 1965; Utsu, 1966;
/// Tinti and Mulargia, 1987; the standard deviation of Shi and Bolt, 1982).
///
/// A completeness magnitude between two bins counts as the upper one. The
/// events of the lowest bin start half a bin below its centre (Utsu, 1966),
/// and there the a-value has them: `a = log10 n + b (Mc - bin / 2)`. Reads
/// `magnitude_bin`.
pub fn b_value(magnitudes: &[f64], completeness_magnitude: f64, params: &Params) -> Result<BValue> {
    check(magnitudes, params)?;
    finite("completeness_magnitude", completeness_magnitude)?;
    let given = check_completeness(completeness_magnitude)?;
    let bin = params.magnitude_bin;
    let (cutoff, n, fit) = if bin > 0.0 {
        let lowest = bin_from(given, bin);
        let above = magnitudes.iter().map(|&m| bin_of(m, bin) - lowest);
        let sums = Sums::of(above.filter(|&k| k >= 0));
        let cutoff = tidy(lowest as f64 * bin);
        (cutoff, sums.n as usize, sums.b_value(bin))
    } else {
        let above: Vec<f64> = magnitudes
            .iter()
            .map(|m| m - given)
            .filter(|&x| x >= 0.0)
            .collect();
        (given, above.len(), continuous(&above))
    };
    let what = format!("values at or above the completeness magnitude {cutoff}");
    let (b, uncertainty) = fit.ok_or_else(|| undetermined(n, &what))?;
    Ok(BValue {
        b_value: b,
        b_value_uncertainty: uncertainty,
        a_value: (n as f64).log10() + b * (cutoff - bin / 2.0),
        completeness_magnitude: cutoff,
        n_events: n as i64,
    })
}

/// The b-value of the positive differences between the magnitudes of
/// successive events, given in the order of time (van der Elst, 2021).
///
/// The differences follow the same exponential law as the magnitudes, and
/// a later event larger than the one before was large enough to be found,
/// so a completeness that changes with time matters little. Reads
/// `magnitude_bin` and `min_difference`, which is rounded up to a whole bin.
pub fn b_positive(magnitudes: &[f64], params: &Params) -> Result<BPositive> {
    check(magnitudes, params)?;
    let bin = params.magnitude_bin;
    let given = params.min_difference.unwrap_or(bin);
    let (smallest, n, fit) = if bin > 0.0 {
        let least = bin_from(given.min(2.0 * MAX_MAGNITUDE + 1.0), bin).max(1);
        let bins: Vec<i64> = magnitudes.iter().map(|&m| bin_of(m, bin)).collect();
        let above = bins.windows(2).map(|w| w[1] - w[0] - least);
        let sums = Sums::of(above.filter(|&k| k >= 0));
        let smallest = tidy(least as f64 * bin);
        (smallest, sums.n as usize, sums.b_value(bin))
    } else {
        let above: Vec<f64> = magnitudes
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&d| d > 0.0 && d >= given)
            .map(|d| d - given)
            .collect();
        (given, above.len(), continuous(&above))
    };
    let what = format!("positive differences of at least {smallest} between successive events");
    let (b, uncertainty) = fit.ok_or_else(|| undetermined(n, &what))?;
    Ok(BPositive {
        b_value: b,
        b_value_uncertainty: uncertainty,
        min_difference: smallest,
        n_differences: n as i64,
    })
}

/// The goodness of fit (Wiemer and Wyss, 2000) of the law of rate `beta` to
/// `n_events`, the numbers of events in each bin or above, from the first
/// bin on: `100 (1 - sum |observed - law| / sum observed)`.
fn goodness_of_fit(n_events: &[i64], beta: f64, bin: f64) -> f64 {
    if beta.is_nan() {
        return f64::NAN; // (the highest bin alone would fit perfectly)
    }
    let step = (-beta * bin).exp();
    let (mut law, mut misfit, mut total) = (n_events[0] as f64, 0.0, 0.0);
    for &n in n_events {
        misfit += (n as f64 - law).abs();
        total += n as f64;
        law *= step;
    }
    100.0 * (1.0 - misfit / total)
}

/// The completeness magnitude by `method`, with what each method compares
/// at every cutoff. Reads `magnitude_bin`, which must not be 0, and the
/// setting of the method.
pub fn completeness_magnitude(
    magnitudes: &[f64],
    method: Method,
    params: &Params,
) -> Result<Completeness> {
    let window = params.validate_completeness(method)?;
    check(magnitudes, params)?;
    let bin = params.magnitude_bin;
    let bins: Vec<i64> = magnitudes.iter().map(|&m| bin_of(m, bin)).collect();
    let (first, last) = match (bins.iter().min(), bins.iter().max()) {
        (Some(&first), Some(&last)) if first < last => (first, last),
        _ => return Err(undetermined(bins.len(), "values")),
    };
    let mut counts = vec![0u64; (last - first) as usize + 1];
    for k in bins {
        counts[(k - first) as usize] += 1;
    }

    let cutoff: Vec<f64> = (first..=last).map(|k| tidy(k as f64 * bin)).collect();
    let size = counts.len();
    let mut n_events = vec![0; size];
    let (mut b_value, mut uncertainty) = (vec![f64::NAN; size], vec![f64::NAN; size]);
    let mut sums = Sums::default();
    for i in (0..size).rev() {
        sums = sums.lower(counts[i]);
        n_events[i] = sums.n as i64;
        if let Some((b, error)) = sums.b_value(bin) {
            (b_value[i], uncertainty[i]) = (b, error);
        }
    }
    let goodness: Vec<f64> = (0..size)
        .map(|i| goodness_of_fit(&n_events[i..], b_value[i] * LN_10, bin))
        .collect();
    let mean_b_value: Vec<f64> = (0..size)
        .map(|i| match b_value.get(i..i + window) {
            Some(b) => b.iter().sum::<f64>() / window as f64,
            None => f64::NAN,
        })
        .collect();

    let chosen = match method {
        Method::MaximumCurvature => {
            let fullest = counts.iter().max();
            counts.iter().position(|n| Some(n) == fullest)
        }
        Method::GoodnessOfFit => goodness.iter().position(|&r| r >= params.min_goodness),
        Method::BValueStability => {
            (0..size).find(|&i| (mean_b_value[i] - b_value[i]).abs() <= uncertainty[i])
        }
    };
    let correction = match method {
        Method::MaximumCurvature => params.correction,
        Method::GoodnessOfFit | Method::BValueStability => 0.0,
    };
    Ok(Completeness {
        completeness_magnitude: chosen.map_or(f64::NAN, |i| tidy(cutoff[i] + correction)),
        cutoff,
        n_events,
        b_value,
        b_value_uncertainty: uncertainty,
        goodness_of_fit: goodness,
        mean_b_value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;
    use seis_core::rng::Rng;

    fn params(magnitude_bin: f64) -> Params {
        Params {
            magnitude_bin,
            ..Params::default()
        }
    }

    /// `n` magnitudes above `lowest` that follow the law of `b`.
    fn sample(rng: &mut Rng, n: usize, b: f64, lowest: f64) -> Vec<f64> {
        let mut next = || lowest - (1.0 - rng.uniform()).ln() / (b * LN_10);
        (0..n).map(|_| next()).collect()
    }

    fn rounded(magnitudes: &[f64], bin: f64) -> Vec<f64> {
        let round = |m: &f64| tidy((m / bin).round() * bin);
        magnitudes.iter().map(round).collect()
    }

    fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
        result.unwrap_err().to_string()
    }

    /// Aki (1965): b = log10 e / (mean - Mc); Shi and Bolt (1982):
    /// ln 10 b^2 times the standard error of the mean.
    #[test]
    fn continuous_magnitudes_by_hand() {
        let got = b_value(&[1.0, 1.5, 2.0, 0.5], 1.0, &params(0.0)).unwrap();
        let b = std::f64::consts::LOG10_E / 0.5;
        assert_relative_eq!(got.b_value, b, max_relative = 1e-14);
        let error = (0.5f64 / (3.0 * 2.0)).sqrt();
        assert_relative_eq!(
            got.b_value_uncertainty,
            LN_10 * b * b * error,
            max_relative = 1e-14
        );
        assert_relative_eq!(got.a_value, 3f64.log10() + b, max_relative = 1e-14);
        assert_eq!((got.n_events, got.completeness_magnitude), (3, 1.0));
    }

    /// Utsu (1966, table 1) gives the factor from his estimate, with the
    /// cutoff half a bin lower, to the true b-value.
    #[test]
    fn grouped_magnitudes_have_utsus_factor() {
        let table = [
            (0.1, 1.004),
            (0.3, 1.039),
            (0.5, 1.108),
            (0.8, 1.268),
            (1.0, 1.407),
        ];
        for (b, factor) in table {
            // The mean offset from the lowest bin's centre for b-value b, bin 1.
            let mean = 1.0 / (10f64.powf(b) - 1.0);
            let (got, _) = estimate(10.0, mean, 1.0, 1.0).unwrap();
            assert_relative_eq!(got, b, max_relative = 1e-12);
            let utsu = std::f64::consts::LOG10_E / (mean + 0.5);
            assert!((got / utsu - factor).abs() < 6e-4, "{b}: {}", got / utsu);
        }
    }

    /// Where the magnitudes follow the law, the standard deviation is the
    /// asymptotic one of Tinti and Mulargia (1987) as Marzocchi and Sandri
    /// (2003, eq. 3.11) give it.
    #[test]
    fn uncertainty_agrees_with_tinti_and_mulargia() {
        let (b, bin, n) = (1.0f64, 0.5, 1e6);
        let p = 10f64.powf(-b * bin);
        let mean = bin * p / (1.0 - p);
        let variance = bin * bin * p / (1.0 - p).powi(2);
        let (_, got) = estimate(n, mean, variance * (n - 1.0), bin).unwrap();
        let asymptotic = (1.0 - p) / (LN_10 * bin * (n * p).sqrt());
        assert_relative_eq!(got, asymptotic, max_relative = 1e-12);
    }

    #[test]
    fn grouping_and_rounding_do_not_matter() {
        let magnitudes = sample(&mut Rng::new(1), 200_000, 1.0, 0.95);
        let want = b_value(&magnitudes, 0.95, &params(0.0)).unwrap();
        for data in [magnitudes.clone(), rounded(&magnitudes, 0.1)] {
            let got = b_value(&data, 1.0, &Params::default()).unwrap();
            assert_eq!(got.n_events, 200_000);
            assert!((got.b_value - want.b_value).abs() < 2e-3, "{got:?}");
            assert!((got.a_value - want.a_value).abs() < 2e-3, "{got:?}");
        }
        // Rounded to 0.01: 1.05 is on an edge, and in the bin of 1.1.
        let got = b_value(&rounded(&magnitudes, 0.01), 1.1, &Params::default()).unwrap();
        assert!((got.b_value - want.b_value).abs() < 4e-3, "{got:?}");
    }

    #[test]
    fn edges_and_cutoffs() {
        for m in [2.35, 2.35 - 1e-9, f64::from(2.35f32)] {
            assert_eq!(bin_of(m, 0.1), 24, "{m}");
        }
        // Every edge of the narrowest bins, from a 32-bit float too.
        let narrowest = MAGNITUDE_BINS.0;
        for k in -2000..2000 {
            let edge = (k as f64 - 0.5) * narrowest;
            for m in [edge, f64::from(edge as f32)] {
                assert_eq!(bin_of(m, narrowest), k, "{m}");
            }
            let centre = (k as f64 * narrowest) as f32;
            assert_eq!(bin_from(f64::from(centre), narrowest), k, "{centre}");
        }
        assert_eq!(bin_of(-0.05, 0.1), 0);
        let magnitudes = [1.2, 1.3, 1.4, 1.5];
        for (given, used, n) in [(1.2, 1.2, 4), (1.2000000001, 1.2, 4), (1.22, 1.3, 3)] {
            let got = b_value(&magnitudes, given, &Params::default()).unwrap();
            assert_eq!((got.completeness_magnitude, got.n_events), (used, n));
        }
    }

    #[test]
    fn b_positive_by_hand() {
        // Differences 0.5, -1.0, 0.2, 0.1, 0.7, 0.0.
        let magnitudes = [2.0, 2.5, 1.5, 1.7, 1.8, 2.5, 2.5];
        let got = b_positive(&magnitudes, &Params::default()).unwrap();
        assert_eq!((got.min_difference, got.n_differences), (0.1, 4));
        let b = (1.0f64 + 0.1 / 0.275).log10() / 0.1;
        assert_relative_eq!(got.b_value, b, max_relative = 1e-12);
        let wider = Params {
            min_difference: Some(0.15),
            ..Params::default()
        };
        let got = b_positive(&magnitudes, &wider).unwrap();
        assert_eq!((got.min_difference, got.n_differences), (0.2, 3));
        let got = b_positive(&magnitudes, &params(0.0)).unwrap();
        assert_eq!((got.min_difference, got.n_differences), (0.0, 4));
        let b = std::f64::consts::LOG10_E / 0.375;
        assert_relative_eq!(got.b_value, b, max_relative = 1e-12);
    }

    /// The table of cutoffs against the definitions, one cutoff at a time.
    #[test]
    fn cutoffs_against_the_definitions() {
        let magnitudes = rounded(&sample(&mut Rng::new(2), 400, 0.9, 0.95), 0.1);
        let all = completeness_magnitude(&magnitudes, Method::MaximumCurvature, &Params::default())
            .unwrap();
        for (i, &cutoff) in all.cutoff.iter().enumerate() {
            let above = |m: f64| magnitudes.iter().filter(|&&x| x > m - 0.05).count();
            assert_eq!(all.n_events[i], above(cutoff) as i64);
            let next = all.b_value.get(i..i + 5).unwrap_or(&[f64::NAN]);
            let mean = next.iter().sum::<f64>() / 5.0;
            assert!((all.mean_b_value[i] - mean).abs() < 1e-12 || mean.is_nan());
            assert_eq!(all.mean_b_value[i].is_nan(), mean.is_nan());
            let Ok(fit) = b_value(&magnitudes, cutoff, &Params::default()) else {
                assert!(all.b_value[i].is_nan() && all.goodness_of_fit[i].is_nan());
                continue;
            };
            assert_relative_eq!(all.b_value[i], fit.b_value, max_relative = 1e-12);
            assert_relative_eq!(
                all.b_value_uncertainty[i],
                fit.b_value_uncertainty,
                max_relative = 1e-12
            );
            let (mut misfit, mut total) = (0.0, 0.0);
            for &m in &all.cutoff[i..] {
                let law = fit.n_events as f64 * 10f64.powf(-fit.b_value * (m - cutoff));
                misfit += (above(m) as f64 - law).abs();
                total += above(m) as f64;
            }
            let want = 100.0 - 100.0 * misfit / total;
            assert_relative_eq!(all.goodness_of_fit[i], want, max_relative = 1e-9);
        }
    }

    /// The mean b-value is over the cutoffs from the first up to, not
    /// including, the end of the range, whole number of bins or not.
    #[test]
    fn cutoffs_in_the_stability_range() {
        let magnitudes = rounded(&sample(&mut Rng::new(4), 5000, 1.0, 0.9), 0.1);
        for (bin, range, n) in [
            (0.1, 0.5, 5),
            (0.1, 0.24, 3),
            (0.1, 0.2, 2),
            (0.1, 0.11, 2),
            (0.2, 0.5, 3),
            (0.01, 0.07, 7),
        ] {
            let p = Params {
                stability_range: range,
                ..params(bin)
            };
            let all = completeness_magnitude(&magnitudes, Method::BValueStability, &p).unwrap();
            let mean = all.b_value[..n].iter().sum::<f64>() / n as f64;
            assert_relative_eq!(all.mean_b_value[0], mean, max_relative = 1e-12);
        }
    }

    #[test]
    fn completeness_of_a_thinned_catalog() {
        let mut rng = Rng::new(3);
        // Complete from the bin of 1.5; below it 1 of 4 events is found.
        let mut magnitudes = sample(&mut rng, 100_000, 1.0, 0.95);
        magnitudes.retain(|&m| m >= 1.45 || rng.uniform() < 0.25);
        let found = |magnitudes: &[f64], method, params: Params| {
            let got = completeness_magnitude(magnitudes, method, &params).unwrap();
            got.completeness_magnitude
        };
        let stable = found(&magnitudes, Method::BValueStability, Params::default());
        assert_eq!(stable, 1.5);
        let strict = Params {
            min_goodness: 98.0,
            ..Params::default()
        };
        assert_eq!(found(&magnitudes, Method::GoodnessOfFit, strict), 1.5);
        let impossible = Params {
            min_goodness: 100.0,
            ..Params::default()
        };
        assert!(found(&magnitudes, Method::GoodnessOfFit, impossible).is_nan());

        magnitudes.retain(|&m| m >= 1.45 || rng.uniform() < 0.25); // now 1 of 16
        let fullest = Params {
            correction: 0.0,
            ..Params::default()
        };
        assert_eq!(found(&magnitudes, Method::MaximumCurvature, fullest), 1.5);
        let corrected = found(&magnitudes, Method::MaximumCurvature, Params::default());
        assert_eq!(corrected, 1.7);
    }

    #[test]
    fn no_answer_is_an_error() {
        let p = Params::default();
        let all = |m: &[f64]| {
            [
                message(b_value(m, 1.0, &p)),
                message(b_positive(m, &p)),
                message(completeness_magnitude(m, Method::MaximumCurvature, &p)),
            ]
        };
        assert_eq!(
            all(&[]),
            [
                "magnitudes: must have at least 2 different values at or above the completeness \
                 magnitude 1, got 0",
                "magnitudes: must have at least 2 different positive differences of at least 0.1 \
                 between successive events, got 0",
                "magnitudes: must have at least 2 different values, got 0",
            ]
        );
        assert!(all(&[2.0]).iter().all(|m| m.contains("at least 2")));
        let equal = all(&[2.0; 3]);
        assert_eq!(
            equal[0],
            "magnitudes: must have at least 2 different values at or above the completeness magnitude \
             1, got 3 equal ones"
        );
        assert_eq!(
            equal[2],
            "magnitudes: must have at least 2 different values, got 3 equal ones"
        );
        for m in [f64::NAN, f64::INFINITY, -99.0, 99.9] {
            assert!(
                all(&[1.0, m])
                    .iter()
                    .all(|e| e.starts_with("magnitudes[1]: must be from"))
            );
        }
        assert!(b_value(&[1.0, 1.0], 1.0, &params(0.0)).is_err());
    }

    #[test]
    fn bad_settings() {
        let wrong = |change: fn(&mut Params)| {
            let mut p = Params::default();
            change(&mut p);
            message(p.validate())
        };
        assert_eq!(
            wrong(|p| p.magnitude_bin = 1e-5),
            "magnitude_bin: must be 0 or from 0.01 to 1, got 0.00001"
        );
        assert!(wrong(|p| p.magnitude_bin = f64::NAN).starts_with("magnitude_bin"));
        assert!(wrong(|p| p.correction = -0.1).starts_with("correction"));
        assert!(wrong(|p| p.min_goodness = 101.0).starts_with("min_goodness"));
        assert!(wrong(|p| p.stability_range = 0.0).starts_with("stability_range"));
        assert!(wrong(|p| p.min_difference = Some(-0.1)).starts_with("min_difference"));
        assert!(b_value(&[1.0, 2.0], f64::NAN, &Params::default()).is_err());
        let find = |p| completeness_magnitude(&[1.0, 2.0], Method::BValueStability, &p);
        assert!(message(find(params(0.0))).starts_with("magnitude_bin"));
        assert!(message(find(params(0.5))).starts_with("stability_range: must be more than"));
        // Methods that don't read the range work in wide bins.
        let method = Method::MaximumCurvature;
        let wide = completeness_magnitude(&[1.0, 1.0, 2.0], method, &params(0.5)).unwrap();
        assert_eq!(wide.completeness_magnitude, 1.2);
    }

    proptest! {
        #[test]
        fn results_are_sound(
            mut magnitudes in proptest::collection::vec(-3f64..8.0, 0..80),
            completeness in -3f64..8.0,
            bin in prop_oneof![Just(0.0), Just(0.1), 0.01f64..1.0],
        ) {
            let p = params(bin);
            let first = b_value(&magnitudes, completeness, &p);
            if let Ok(fit) = &first {
                prop_assert!(fit.b_value > 0.0 && fit.b_value.is_finite());
                prop_assert!(fit.b_value_uncertainty > 0.0);
                prop_assert!(fit.completeness_magnitude > completeness - 1e-3);
            }
            if let Ok(fit) = b_positive(&magnitudes, &p) {
                prop_assert!(fit.b_value > 0.0 && fit.b_value_uncertainty > 0.0);
            }
            // In bins the order of the events makes no difference at all.
            magnitudes.reverse();
            if bin > 0.0 {
                prop_assert_eq!(b_value(&magnitudes, completeness, &p), first);
            }
        }
    }
}
