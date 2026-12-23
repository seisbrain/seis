//! The statistic of a subspace detector (Harris, 2006, Subspace detectors:
//! theory, Lawrence Livermore National Laboratory, UCRL-TR-222758,
//! doi:10.2172/900081): how much of the energy of a window of a record is in
//! the space spanned by a few orthonormal waveforms, those that the events of
//! a group have in common.
//!
//! The channels of a station go together: a waveform is as many samples of
//! each of them. The mean of each channel over the window counts for nothing,
//! in the waveforms as in the record, so for one waveform of one channel the
//! statistic is the square of the correlation coefficient of
//! [`correlate::normalized`](crate::correlate::normalized). It is 0 for a
//! window without signal and 1 for one that is in the space.
//!
//! The record is transformed in blocks that overlap by the window
//! (overlap-save), counted from its first sample. Each value depends on its
//! block alone, so results are the same on any number of threads.

use ndarray::{Array2, ArrayView2, ArrayView3, Axis, s};
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use seis_slopes::window_sums;
use std::sync::Arc;

use crate::correlate::FLAT;
use crate::error::{Result, XcorrError};

/// A window with at most this share of the energy of its block (1e-8 in
/// amplitude) is looked at alone: of the block's transform it would have
/// rounding.
const FAINT: f64 = 1e-16;

/// How far the products of the waveforms may be from those of orthonormal
/// ones, and their means over a channel (times the root of the samples) from
/// 0.
const ORTHONORMAL: f64 = 1e-6;

/// The transform is of this many windows, rounded up to a power of two.
const WINDOWS: usize = 8;

/// The detectors that look at one record.
pub struct Detectors<'a> {
    /// (waveform, channel, sample)
    basis: ArrayView3<'a, f64>,
    /// Detector `i` has the waveforms `offsets[i]..offsets[i + 1]`.
    offsets: &'a [usize],
}

impl<'a> Detectors<'a> {
    /// Detectors of the waveforms `basis` (waveform, channel, sample), of
    /// which `i` has those from `offsets[i]` to before `offsets[i + 1]`.
    ///
    /// # Errors
    ///
    /// If there is no detector or one has none, or they are not orthonormal,
    /// or a channel of one has a mean.
    pub fn new(basis: ArrayView3<'a, f64>, offsets: &'a [usize]) -> Result<Self> {
        let (n, _, samples) = basis.dim();
        let ends = (offsets.first(), offsets.last());
        let rise = offsets.windows(2).all(|o| o[0] < o[1]);
        if n == 0 || ends != (Some(&0), Some(&n)) || !rise {
            let rule = format!("offsets: must rise from 0 to the {n} waveforms");
            return Err(XcorrError::invalid(rule));
        }
        for (i, o) in offsets.windows(2).enumerate() {
            for j in o[0]..o[1] {
                let one = basis.index_axis(Axis(0), j);
                let means = one.sum_axis(Axis(1)) / (samples as f64).sqrt();
                let level = means.iter().all(|m| m.abs() <= ORTHONORMAL);
                let right = (o[0]..=j).all(|k| {
                    let product = (&one * &basis.index_axis(Axis(0), k)).sum();
                    (product - f64::from(u8::from(j == k))).abs() <= ORTHONORMAL
                });
                if !(level && right) {
                    return Err(XcorrError::invalid(format!(
                        "detector {i}: its waveforms must be orthonormal, each channel of them \
                         without a mean"
                    )));
                }
            }
        }
        Ok(Self { basis, offsets })
    }

    /// The number of detectors.
    #[must_use]
    pub fn count(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Transforms `record` for them.
    fn blocks<'b>(&self, record: ArrayView2<'b, f64>) -> Result<Blocks<'b>> {
        let (_, channels, size) = self.basis.dim();
        if record.nrows() != channels || record.ncols() < size {
            return Err(XcorrError::invalid(format!(
                "the record: must have {channels} channels of at least {size} samples, got {} of {}",
                record.nrows(),
                record.ncols()
            )));
        }
        if let Some(((c, i), x)) = record.indexed_iter().find(|(_, x)| !x.is_finite()) {
            return Err(XcorrError::invalid(format!(
                "the record[{c}, {i}]: must be finite, got {x}"
            )));
        }
        Ok(Blocks::new(record, size))
    }

    /// `reduce` of the statistic of each detector over `record`, one value
    /// per place of the window.
    fn each<T: Send>(
        &self,
        record: ArrayView2<'_, f64>,
        reduce: impl Fn(usize, &[f64]) -> T + Sync,
    ) -> Result<Vec<T>> {
        let blocks = self.blocks(record)?;
        let work = (0..self.count()).into_par_iter();
        let work = work.map_init(Vec::new, |statistic, i| {
            let basis = self
                .basis
                .slice_axis(Axis(0), (self.offsets[i]..self.offsets[i + 1]).into());
            blocks.statistic(basis, statistic);
            reduce(i, statistic)
        });
        Ok(work.collect())
    }

    /// The statistic of each detector (a row) at each place of the window in
    /// `record` (channel, sample), from its start.
    ///
    /// # Errors
    ///
    /// If the record has other channels than the detectors, fewer samples
    /// than the window or one that is not finite.
    pub fn statistic(&self, record: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let rows = self.each(record, |_, statistic| statistic.to_vec())?;
        let shape = (rows.len(), record.ncols() + 1 - self.basis.dim().2);
        Ok(Array2::from_shape_vec(shape, rows.concat()).expect("rows of one length"))
    }

    /// The largest statistic of each detector (a row) in each `bin` places
    /// of the window, one after the other; what is left at the end has no
    /// bin.
    ///
    /// # Errors
    ///
    /// As [`Self::statistic`], and for a `bin` of 0.
    pub fn maxima(&self, record: ArrayView2<'_, f64>, bin: usize) -> Result<Array2<f64>> {
        if bin == 0 {
            return Err(XcorrError::invalid("bin: must be at least 1, got 0"));
        }
        let largest = |x: &[f64]| x.iter().fold(0.0, |a: f64, b| a.max(*b));
        let rows = self.each(record, |_, statistic| {
            statistic.chunks_exact(bin).map(largest).collect::<Vec<_>>()
        })?;
        let shape = (rows.len(), rows[0].len());
        Ok(Array2::from_shape_vec(shape, rows.concat()).expect("rows of one length"))
    }

    /// The places where the statistic of a detector is at least its value of
    /// `thresholds` and no smaller than those beside it, by detector and
    /// place.
    ///
    /// # Errors
    ///
    /// As [`Self::statistic`], and if there is not a threshold per detector.
    pub fn peaks(&self, record: ArrayView2<'_, f64>, thresholds: &[f64]) -> Result<Peaks> {
        if thresholds.len() != self.count() {
            return Err(XcorrError::invalid(format!(
                "thresholds: must have length {}, got {}",
                self.count(),
                thresholds.len()
            )));
        }
        let found = self.each(record, |i, x| {
            let peak = |&k: &usize| {
                x[k] >= thresholds[i]
                    && (k == 0 || x[k] > x[k - 1])
                    && x.get(k + 1).is_none_or(|next| x[k] >= *next)
            };
            let rows = (0..x.len())
                .filter(peak)
                .map(|k| (i as i64, k as i64, x[k]));
            rows.collect::<Vec<_>>()
        })?;
        let mut peaks = Peaks::default();
        for (detector, index, statistic) in found.into_iter().flatten() {
            peaks.detector.push(detector);
            peaks.index.push(index);
            peaks.statistic.push(statistic);
        }
        Ok(peaks)
    }
}

/// Places of the window where a statistic has a peak.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Peaks {
    /// The detector.
    pub detector: Vec<i64>,
    /// The sample that the window starts at.
    pub index: Vec<i64>,
    pub statistic: Vec<f64>,
}

/// A record, transformed.
struct Blocks<'a> {
    record: ArrayView2<'a, f64>,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    /// The places of the window that a block has.
    hop: usize,
    /// The spectrum of each channel of each block.
    spectra: Vec<Vec<Complex<f64>>>,
    /// The energy of each window about the means of its channels, 0 for one
    /// without signal and for the faint ones, whose places in each block
    /// these are.
    energy: Vec<f64>,
    faint: Vec<Vec<usize>>,
}

impl<'a> Blocks<'a> {
    fn new(record: ArrayView2<'a, f64>, size: usize) -> Self {
        let length = (WINDOWS * size).next_power_of_two();
        let hop = length - size + 1;
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(length);
        let mut energy = vec![0.0; record.ncols() + 1 - size];
        let (spectra, faint) = (energy.par_chunks_mut(hop).enumerate())
            .map(|(block, energy)| {
                let start = block * hop;
                let samples = start..record.ncols().min(start + length);
                let part = record.slice_axis(Axis(1), samples.into());
                transformed(part, size, &*forward, energy)
            })
            .unzip();
        Self {
            record,
            forward,
            inverse: planner.plan_fft_inverse(length),
            hop,
            spectra,
            energy,
            faint,
        }
    }

    /// The statistic of the detector with the waveforms `basis`, into `out`.
    fn statistic(&self, basis: ArrayView3<'_, f64>, out: &mut Vec<f64>) {
        let length = self.forward.len();
        let half = length / 2 + 1;
        let scale = 1.0 / length as f64;
        let mut real = self.forward.make_input_vec();
        let mut scratch = self.forward.make_scratch_vec();
        let mut waveforms = vec![Complex::default(); basis.dim().0 * basis.dim().1 * half];
        let channels = basis.rows().into_iter();
        for (channel, spectrum) in channels.zip(waveforms.chunks_mut(half)) {
            real.fill(0.0);
            real.iter_mut()
                .zip(channel)
                .for_each(|(r, x)| *r = x * scale);
            let done = self
                .forward
                .process_with_scratch(&mut real, spectrum, &mut scratch);
            done.expect("buffers of the plan's lengths");
        }
        out.clear();
        out.resize(self.energy.len(), 0.0);
        let blocks = out
            .par_chunks_mut(self.hop)
            .zip(self.energy.par_chunks(self.hop));
        let work = || {
            let spectrum = self.inverse.make_input_vec();
            (
                spectrum,
                self.inverse.make_output_vec(),
                self.inverse.make_scratch_vec(),
            )
        };
        let transformed = self.spectra.par_iter().zip(&self.faint).enumerate();
        blocks.zip(transformed).for_each_init(
            work,
            |(sum, real, scratch), ((out, energy), (block, (record, faint)))| {
                for waveform in waveforms.chunks(record.len()) {
                    sum.fill(Complex::default());
                    for (x, u) in record.chunks(half).zip(waveform.chunks(half)) {
                        for ((sum, x), u) in sum.iter_mut().zip(x).zip(u) {
                            *sum += x * u.conj();
                        }
                    }
                    // (real for a real record; rounding must not say otherwise)
                    sum[0].im = 0.0;
                    sum[half - 1].im = 0.0;
                    let done = self.inverse.process_with_scratch(sum, real, scratch);
                    done.expect("buffers of the plan's lengths");
                    out.iter_mut()
                        .zip(&*real)
                        .for_each(|(out, c)| *out += c * c);
                }
                for (out, energy) in out.iter_mut().zip(energy) {
                    *out = if *energy > 0.0 {
                        (*out / energy).min(1.0)
                    } else {
                        0.0
                    };
                }
                for &k in faint {
                    out[k] = alone(self.record, block * self.hop + k, basis);
                }
            },
        );
    }
}

/// The samples of the window at `start` over the largest of them, each
/// channel without its mean, and their energy; none for a constant.
fn window(record: ArrayView2<'_, f64>, start: usize, size: usize) -> Option<(Array2<f64>, f64)> {
    let mut x = record.slice(s![.., start..start + size]).to_owned();
    let peak = x.iter().fold(0.0, |a: f64, x| a.max(x.abs()));
    if peak == 0.0 {
        return None;
    }
    x /= peak;
    let energy = |x: &Array2<f64>| x.iter().map(|x| x * x).sum::<f64>();
    let raw = energy(&x);
    for mut channel in x.rows_mut() {
        let mean = channel.sum() / size as f64;
        channel -= mean;
    }
    let rest = energy(&x);
    (rest > FLAT * raw).then_some((x, rest))
}

/// The statistic of one window by its definition.
fn alone(record: ArrayView2<'_, f64>, start: usize, basis: ArrayView3<'_, f64>) -> f64 {
    window(record, start, basis.dim().2).map_or(0.0, |(x, energy)| {
        let part = |u: ArrayView2<'_, f64>| (&u * &x).sum().powi(2);
        (basis.outer_iter().map(part).sum::<f64>() / energy).min(1.0)
    })
}

/// The spectra of the channels of a block, one after the other, and into
/// `energy` that of each window of `size` samples. Both are of samples over
/// a power of two near the largest, less the mean of the block, so that no
/// square overflows and an offset costs no digits. Also the places of the
/// windows with signal that are too faint beside the rest.
fn transformed(
    block: ArrayView2<'_, f64>,
    size: usize,
    forward: &dyn RealToComplex<f64>,
    energy: &mut [f64],
) -> (Vec<Complex<f64>>, Vec<usize>) {
    let peak = block.iter().fold(0.0, |a: f64, x| a.max(x.abs()));
    // (in two steps, as one over the smallest numbers is infinite)
    let scale = (-peak.max(f64::MIN_POSITIVE).log2() / 2.0).round().exp2();
    let half = forward.len() / 2 + 1;
    let mut spectra = vec![Complex::default(); block.nrows() * half];
    let mut real = forward.make_input_vec();
    let mut scratch = forward.make_scratch_vec();
    let mut sums = vec![[0.0; 2]; energy.len()];
    let mut tails = Vec::new();
    let (mut total, mut raw) = (0.0, 0.0);
    for (channel, spectrum) in block.rows().into_iter().zip(spectra.chunks_mut(half)) {
        let mut values: Vec<[f64; 2]> = channel.iter().map(|x| [x * scale * scale, 0.0]).collect();
        let mean = values.iter().map(|v| v[0]).sum::<f64>() / values.len() as f64;
        for v in &mut values {
            raw += v[0] * v[0];
            let x = v[0] - mean;
            *v = [x, x * x];
            total += x * x;
        }
        window_sums(&values, size, &mut tails, &mut sums);
        for (energy, [sum, square]) in energy.iter_mut().zip(&sums) {
            *energy += square - sum * sum / size as f64;
        }
        real.fill(0.0);
        real.iter_mut().zip(&values).for_each(|(r, v)| *r = v[0]);
        let done = forward.process_with_scratch(&mut real, spectrum, &mut scratch);
        done.expect("buffers of the plan's lengths");
    }
    let mut faint = Vec::new();
    for (k, energy) in energy.iter_mut().enumerate() {
        if *energy <= FAINT * total + FLAT * raw {
            *energy = 0.0;
            // (nothing is faint in a constant block)
            if total > FLAT * raw && window(block, k, size).is_some() {
                faint.push(k);
            }
        }
    }
    (spectra, faint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlate::{Method, Plans, Workspace, normalized};
    use ndarray::{Array3, array};
    use proptest::prelude::*;

    /// Noise that is the same each time, from -0.5 to 0.5.
    fn noise(n: usize, mut seed: u64) -> Vec<f64> {
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..n).map(|_| next()).collect()
    }

    fn record(channels: usize, samples: usize, seed: u64) -> Array2<f64> {
        Array2::from_shape_vec((channels, samples), noise(channels * samples, seed)).unwrap()
    }

    /// Orthonormal waveforms whose channels have no mean (Gram-Schmidt).
    fn basis(shape: (usize, usize, usize), seed: u64) -> Array3<f64> {
        let values = noise(shape.0 * shape.1 * shape.2, seed);
        let mut basis = Array3::from_shape_vec(shape, values).unwrap();
        for i in 0..shape.0 {
            let (done, mut rest) = basis.view_mut().split_at(Axis(0), i);
            let mut one = rest.index_axis_mut(Axis(0), 0);
            for mut channel in one.rows_mut() {
                let mean = channel.mean().unwrap();
                channel -= mean;
            }
            for _ in 0..2 {
                for other in done.outer_iter() {
                    let product = (&one * &other).sum();
                    one.scaled_add(-product, &other);
                }
            }
            let norm = one.iter().map(|x| x * x).sum::<f64>().sqrt();
            one /= norm;
        }
        basis
    }

    /// The statistic from its definition.
    fn direct(record: &Array2<f64>, basis: ArrayView3<'_, f64>) -> Vec<f64> {
        let size = basis.dim().2;
        let place = |k: usize| {
            let mut window = record.slice(s![.., k..k + size]).to_owned();
            for mut channel in window.rows_mut() {
                let mean = channel.mean().unwrap();
                channel -= mean;
            }
            let part = |u: ArrayView2<'_, f64>| (&u * &window).sum().powi(2);
            basis.outer_iter().map(part).sum::<f64>() / window.iter().map(|x| x * x).sum::<f64>()
        };
        (0..=record.ncols() - size).map(place).collect()
    }

    fn close(a: &[f64], b: &[f64], tolerance: f64) {
        assert_eq!(a.len(), b.len());
        for (k, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() <= tolerance, "place {k}: {a} and {b}");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(40))]
        #[test]
        fn matches_its_definition(
            channels in 1usize..4,
            size in 8usize..40,
            more in 0usize..900,
            split in 1usize..4,
            seed in 0u64..1000,
        ) {
            let u = basis((4, channels, size), seed);
            let x = record(channels, size + more, seed + 1);
            let offsets = [0, split, 4];
            let detectors = Detectors::new(u.view(), &offsets).unwrap();
            let found = detectors.statistic(x.view()).unwrap();
            for (i, row) in found.rows().into_iter().enumerate() {
                let one = u.slice(s![offsets[i]..offsets[i + 1], .., ..]);
                close(row.as_slice().unwrap(), &direct(&x, one), 1e-12);
            }
        }
    }

    #[test]
    fn one_waveform_of_one_channel_is_the_squared_correlation() {
        let u = basis((1, 1, 50), 3);
        let x = record(1, 700, 4);
        let found = Detectors::new(u.view(), &[0, 1])
            .unwrap()
            .statistic(x.view())
            .unwrap();
        let (template, segment) = (u.as_slice().unwrap(), x.as_slice().unwrap());
        let mut cc = Vec::new();
        let (plans, mut ws) = (Plans::default(), Workspace::default());
        normalized(template, segment, Method::Direct, &plans, &mut ws, &mut cc).unwrap();
        let squared: Vec<f64> = cc.iter().map(|c| c * c).collect();
        close(found.as_slice().unwrap(), &squared, 1e-12);
    }

    #[test]
    fn amplitudes_offsets_and_loud_arrivals_change_nothing() {
        let u = basis((2, 2, 30), 5);
        let detectors = Detectors::new(u.view(), &[0, 2]).unwrap();
        let x = record(2, 900, 6);
        let quiet = detectors.statistic(x.view()).unwrap();
        for (scale, offset, tolerance) in
            [(1e200, 0.0, 1e-12), (1e-200, 0.0, 1e-12), (1.0, 1e6, 1e-8)]
        {
            let found = detectors.statistic((&x * scale + offset).view()).unwrap();
            close(
                found.as_slice().unwrap(),
                quiet.as_slice().unwrap(),
                tolerance,
            );
        }
        // (from after the arrival on, a million times as loud as the rest)
        let mut loud = x.clone();
        loud.slice_mut(s![.., 100..110]).mapv_inplace(|x| x * 1e6);
        let found = detectors.statistic(loud.view()).unwrap();
        let after = s![0, 110..];
        close(
            &found.slice(after).to_vec(),
            &quiet.slice(after).to_vec(),
            1e-8,
        );
    }

    #[test]
    fn a_spike_changes_no_window_that_does_not_hold_it() {
        let u = basis((2, 2, 30), 12);
        let detectors = Detectors::new(u.view(), &[0, 1, 2]).unwrap();
        let x = record(2, 900, 13);
        let quiet = detectors.statistic(x.view()).unwrap();
        for size in [1e5, 1e9, 1e12, 1e200] {
            let mut spiked = x.clone();
            spiked[[1, 400]] = size;
            let found = detectors.statistic(spiked.view()).unwrap();
            for part in [s![.., ..371], s![.., 401..]] {
                let (found, quiet) = (found.slice(part), quiet.slice(part));
                for (found, quiet) in found.rows().into_iter().zip(quiet.rows()) {
                    close(&found.to_vec(), &quiet.to_vec(), 1e-6);
                }
            }
        }
    }

    #[test]
    fn a_window_without_signal_has_none_and_one_in_the_space_all() {
        let u = basis((2, 2, 20), 7);
        // (0.1 is not a whole number of anything in binary: its mean is not it)
        let mut x = Array2::from_elem((2, 300), 0.1);
        let sum = &u.index_axis(Axis(0), 0) * 2.0 - u.index_axis(Axis(0), 1);
        x.slice_mut(s![.., 200..220]).scaled_add(5.0, &sum);
        let found = Detectors::new(u.view(), &[0, 2])
            .unwrap()
            .statistic(x.view())
            .unwrap();
        assert!((found[[0, 200]] - 1.0).abs() < 1e-12);
        assert!(found.iter().take(181).all(|&d| d == 0.0));
        let silent = Detectors::new(u.view(), &[0, 2])
            .unwrap()
            .statistic(Array2::from_elem((2, 30), 0.1).view());
        assert!(silent.unwrap().iter().all(|&d| d == 0.0));
    }

    #[test]
    fn peaks_and_maxima_are_those_of_the_statistic() {
        let u = basis((3, 1, 25), 8);
        let detectors = Detectors::new(u.view(), &[0, 1, 3]).unwrap();
        assert_eq!(detectors.count(), 2);
        let x = record(1, 1000, 9);
        let found = detectors.statistic(x.view()).unwrap();
        let bins = detectors.maxima(x.view(), 100).unwrap();
        assert_eq!(bins.dim(), (2, 9)); // (976 places)
        let largest = found
            .slice(s![1, 300..400])
            .iter()
            .fold(0.0, |a: f64, b| a.max(*b));
        assert_eq!(bins[[1, 3]], largest);
        let peaks = detectors.peaks(x.view(), &[0.3, 0.0]).unwrap();
        let first = peaks.detector.iter().filter(|d| **d == 0).count();
        assert!(first > 0 && peaks.statistic[..first].iter().all(|d| *d >= 0.3));
        assert!(peaks.detector.is_sorted() && peaks.index[first..].is_sorted());
        for ((&i, &k), &d) in peaks
            .detector
            .iter()
            .zip(&peaks.index)
            .zip(&peaks.statistic)
        {
            let (row, k) = (found.row(i as usize), k as usize);
            assert_eq!(row[k], d);
            assert!(k == 0 || row[k - 1] < d);
            assert!(k + 1 == row.len() || row[k + 1] <= d);
        }
        // (the first and the last place can be one)
        let ends = detectors.peaks(x.slice(s![.., ..25]), &[0.0, 0.0]).unwrap();
        assert_eq!((ends.detector, ends.index), (vec![0, 1], vec![0, 0]));
    }

    #[test]
    fn bad_input_is_refused() {
        let error = |r: Result<Array2<f64>>| r.unwrap_err().to_string();
        let u = basis((2, 2, 20), 10);
        let detectors = Detectors::new(u.view(), &[0, 2]).unwrap();
        let mut x = record(2, 60, 11);
        assert!(error(detectors.statistic(x.slice(s![..1, ..]))).contains("must have 2 channels"));
        assert!(error(detectors.statistic(x.slice(s![.., ..19]))).contains("at least 20 samples"));
        assert!(error(detectors.maxima(x.view(), 0)).contains("bin: must be at least 1"));
        let peaks = detectors.peaks(x.view(), &[]).unwrap_err().to_string();
        assert_eq!(peaks, "thresholds: must have length 1, got 0");
        x[[1, 7]] = f64::NAN;
        assert_eq!(
            error(detectors.statistic(x.view())),
            "the record[1, 7]: must be finite, got NaN"
        );
        for offsets in [&[][..], &[0], &[0, 1], &[1, 2], &[0, 1, 1, 2]] {
            assert!(Detectors::new(u.view(), offsets).is_err());
        }
        assert!(Detectors::new(u.slice(s![..0, .., ..]), &[0]).is_err());
        assert!(Detectors::new((&u * 1.1).view(), &[0, 2]).is_err());
        assert!(Detectors::new(array![[[0.6, 0.8]]].view(), &[0, 1]).is_err());
        let twice = ndarray::concatenate![Axis(0), u, u];
        assert!(Detectors::new(twice.view(), &[0, 4]).is_err());
        assert!(Detectors::new(twice.view(), &[0, 2, 4]).is_ok());
    }
}
