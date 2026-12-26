//! Local slopes of the arrivals that cross a dense array, such as a fibre
//! or a line of geophones, by a semblance scan.
//!
//! For each sample, the records of the channels around it are lined up
//! along each of a range of slopes (time per distance), and the slope is
//! kept whose records agree best: that of the largest semblance (Neidell
//! and Taner, 1971, Geophysics 36(3), 482-497, doi:10.1190/1.1440186), the
//! energy of the sum of the channels over the sum of their energies, over
//! the number of channels. It is 1 for channels that are the same and about
//! one over their number for noise.
//!
//! Written from the definition; there is no original program. The samples
//! between two are interpolated linearly. Each row of the result depends on
//! the records alone, so the results are the same on any number of threads.
//!
//! # What is not measured
//!
//! Slopes are compared over the same window, so it has to be whole for all
//! of them. The result is NaN
//!
//! * near the start and end of the record, where the window, moved along
//!   the steepest slope to its farthest channel, leaves it;
//! * where any slope finds too few samples: more than half of the channels
//!   must have one, at more than half of the times of the window. Beyond the
//!   first and last channel there are none, and samples that are not finite
//!   are missing ones;
//! * where all samples of the window are zero;
//! * where the best slope is the first or the last one tried: the largest
//!   semblance may then lie outside the range.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use seis_check::{CheckError, Result, check_size, finite, positive};

/// The most slopes that one scan tries.
pub const MAX_SLOPES: usize = 10_000;

/// The most samples that one scan lines up: those of the record, times the
/// channels of a window, times the slopes.
pub const MAX_WORK: u64 = 1_000_000_000_000;

/// Between a slope and the next, the farthest channel of a window moves by
/// at most this many samples; a parabola through the best semblance and its
/// neighbours finds the slope between them. `PORTING.md` has the errors with
/// other steps, and without the parabola.
const STEP: f64 = 1.0;

/// The fewest samples of a row that are computed at once.
const BLOCK: usize = 4096;

/// How to scan a record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// The range of slopes (s/m).
    pub slope_min: f64,
    pub slope_max: f64,
    /// From a channel to the next (m), negative where they are in falling
    /// order.
    pub channel_step: f64,
    /// From a sample to the next (s).
    pub sample_step: f64,
    /// The channels and samples of a window, both odd.
    pub window_channels: usize,
    pub window_samples: usize,
}

/// The slope at each sample (s/m, positive for later arrivals at larger
/// distances) and its semblance (0 to 1), NaN where there is none.
#[derive(Clone, Debug, PartialEq)]
pub struct Slopes {
    pub slope: Array2<f64>,
    pub semblance: Array2<f64>,
}

/// `value`, if it is a window of a record of `n`, at least `least`.
fn window(name: &str, value: usize, least: usize, n: usize) -> Result<usize> {
    let error = |rule: String| Err(CheckError::new(name, rule).got(value));
    if value < least || value.is_multiple_of(2) {
        return error(format!("must be an odd number of at least {least}"));
    }
    if value > n {
        return error(format!("must be at most the {n} of the record"));
    }
    Ok(value)
}

/// A shift of samples, a whole one where it is that but for rounding: it
/// then needs no sample beside its own.
fn snapped(shift: f64) -> f64 {
    let whole = shift.round();
    if (shift - whole).abs() < 1e-6 {
        whole
    } else {
        shift
    }
}

/// A checked scan, in samples.
struct Scan {
    /// The slopes tried (s/m), evenly spaced.
    slopes: Vec<f64>,
    /// Samples per channel of a slope of 1 s/m.
    scale: f64,
    /// The channels and samples to either side in a window.
    half_channels: usize,
    half_samples: usize,
    /// The samples that the steepest slope moves the farthest channel by.
    reach: usize,
}

impl Scan {
    fn new(shape: (usize, usize), p: &Params) -> Result<Scan> {
        let (low, high) = (
            finite("slope_min", p.slope_min)?,
            finite("slope_max", p.slope_max)?,
        );
        if low >= high {
            let rule = format!("must be above slope_min, {low}");
            return Err(CheckError::new("slope_max", rule).got(high));
        }
        let sample_step = positive("sample_step", p.sample_step)?;
        positive("channel_step", p.channel_step.abs())?;
        let half_channels = window("window_channels", p.window_channels, 3, shape.0)? / 2;
        let half_samples = window("window_samples", p.window_samples, 1, shape.1)? / 2;
        let scale = p.channel_step / sample_step;
        // (the farthest channel moves by these samples; huge ones saturate)
        let far = half_channels as f64 * scale.abs();
        let count = snapped((high - low) * far / STEP).ceil() as usize;
        // (three at least: the ends are no result)
        let n = check_size(
            "the number of slopes",
            count.max(2).saturating_add(1),
            MAX_SLOPES,
        )?;
        let work = [shape.0, shape.1, p.window_channels, n]
            .iter()
            .fold(1, |work: u64, &d| work.saturating_mul(d as u64));
        check_size("the number of samples to line up", work, MAX_WORK)?;
        let part = |i: usize| i as f64 / (n - 1) as f64;
        let slopes: Vec<f64> = (0..n).map(|i| low + (high - low) * part(i)).collect();
        let scan = Scan {
            slopes,
            scale,
            half_channels,
            half_samples,
            reach: 0,
        };
        // (of the shifts as `line_up` has them, to the last digit)
        let farthest = scan
            .slopes
            .iter()
            .map(|p| scan.shift(*p, half_channels as f64).abs());
        let reach = farthest.fold(0.0, f64::max).ceil() as usize;
        let need = reach.saturating_add(half_samples).saturating_mul(2);
        if need >= shape.1 {
            let rule =
                format!("must have more than {need} samples for these slopes and this window");
            return Err(CheckError::new("the record", rule).got(shape.1));
        }
        Ok(Scan { reach, ..scan })
    }

    /// The samples that a slope (s/m) moves the channel `channels` farther
    /// on by.
    fn shift(&self, slope: f64, channels: f64) -> f64 {
        snapped(slope * self.scale * channels)
    }

    /// Between two slopes (s/m).
    fn step(&self) -> f64 {
        self.slopes[1] - self.slopes[0]
    }

    /// The channels of the window around channel `c` of `n`.
    fn nearby(&self, c: usize, n: usize) -> std::ops::Range<usize> {
        c.saturating_sub(self.half_channels)..(c + self.half_channels + 1).min(n)
    }
}

/// A record with 0 for its missing samples.
struct Record {
    data: Array2<f64>,
    /// 1 for each sample that is there; None for a channel that has all.
    present: Vec<Option<Vec<f64>>>,
}

impl Record {
    /// The samples over a power of two near the largest, so that no square
    /// overflows, nor those of a record of small numbers vanish.
    fn new(data: ArrayView2<'_, f64>) -> Record {
        let largest = |a: f64, x: &f64| if x.is_finite() { a.max(x.abs()) } else { a };
        let peak = data.iter().fold(0.0, largest);
        // (in two steps, as one over the smallest numbers is infinite)
        let half = (-peak.max(f64::MIN_POSITIVE).log2() / 2.0).round().exp2();
        let present = data
            .rows()
            .into_iter()
            .map(|row| {
                let missing = row.iter().any(|x| !x.is_finite());
                missing.then(|| {
                    row.iter()
                        .map(|x| f64::from(u8::from(x.is_finite())))
                        .collect()
                })
            })
            .collect();
        let scaled = |&x: &f64| if x.is_finite() { x * half * half } else { 0.0 };
        let values = data.iter().map(scaled).collect(); // (row by row)
        Record {
            data: Array2::from_shape_vec(data.dim(), values).expect("as many samples"),
            present,
        }
    }
}

/// Sums over `size` values in a row, of two quantities at once. A sum adds
/// the end of one block of `size` values and the start of the next: nothing
/// is taken off again, so what a loud arrival adds does not stay behind as
/// rounding error in the quiet after it.
///
/// # Panics
///
/// If `out` has not a value for each window.
pub fn window_sums(
    values: &[[f64; 2]],
    size: usize,
    tails: &mut Vec<[f64; 2]>,
    out: &mut [[f64; 2]],
) {
    assert_eq!(out.len() + size, values.len() + 1);
    let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
    fill(tails, size + 1, [0.0; 2]);
    for (block, sums) in out.chunks_mut(size).enumerate() {
        let (values, next) = values[block * size..].split_at(size);
        for i in (0..size).rev() {
            tails[i] = add(tails[i + 1], values[i]);
        }
        let mut head = [0.0; 2];
        for (i, sum) in sums.iter_mut().enumerate() {
            *sum = add(tails[i], head);
            head = add(head, next.get(i).copied().unwrap_or_default());
        }
    }
}

/// `n` times `value` in the memory of `v`.
fn fill<T: Clone>(v: &mut Vec<T>, n: usize, value: T) {
    v.clear();
    v.resize(n, value);
}

/// The memory of a block's work, kept for the next one.
#[derive(Default)]
struct Work {
    /// For each row of samples lined up: their sum, the sum of their squares
    /// and how many there are.
    sum: Vec<f64>,
    energy: Vec<f64>,
    count: Vec<f64>,
    /// Two quantities of each row, and their sums over the windows.
    rows: Vec<[f64; 2]>,
    windows: Vec<[f64; 2]>,
    tails: Vec<[f64; 2]>,
    /// The semblances of the slope before, and of those on either side of
    /// the best.
    before: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
    /// Which slope is the best.
    best: Vec<usize>,
}

/// Line the samples of channel `c`'s neighbours up along `slope` (s/m) in
/// `w`, for the rows from `start` on.
fn line_up(record: &Record, scan: &Scan, c: usize, slope: f64, start: usize, w: &mut Work) {
    let rows = w.rows.len();
    let nearby = scan.nearby(c, record.present.len());
    let whole = nearby.clone().filter(|&k| record.present[k].is_none());
    fill(&mut w.sum, rows, 0.0);
    fill(&mut w.energy, rows, 0.0);
    fill(&mut w.count, rows, whole.count() as f64);
    for k in nearby {
        let shift = scan.shift(slope, k as f64 - c as f64);
        let part = shift - shift.floor();
        let at = (start as i64 + shift.floor() as i64) as usize;
        // (a whole shift may end at the last sample, which has no next)
        let next = at + usize::from(part > 0.0);
        let row = record.data.row(k);
        let row = row.as_slice().expect("rows in C order");
        let pairs = row[at..at + rows].iter().zip(&row[next..next + rows]);
        let sums = w.sum.iter_mut().zip(&mut w.energy);
        let lined = pairs.zip(sums);
        if let Some(there) = &record.present[k] {
            let there = there[at..].iter().zip(&there[next..]);
            for ((((a, b), (sum, energy)), (p, q)), n) in lined.zip(there).zip(&mut w.count) {
                let x = p * q * (a + part * (b - a));
                *sum += x;
                *energy += x * x;
                *n += p * q;
            }
        } else {
            for ((a, b), (sum, energy)) in lined {
                let x = a + part * (b - a);
                *sum += x;
                *energy += x * x;
            }
        }
    }
}

/// The slopes and semblances of channel `c` at the samples from `first` on,
/// whose windows are all in the record.
fn block(
    record: &Record,
    scan: &Scan,
    (c, first): (usize, usize),
    slope: &mut [f64],
    semblance: &mut [f64],
    w: &mut Work,
) {
    let n = slope.len();
    let size = 2 * scan.half_samples + 1;
    let nearby = scan.nearby(c, record.present.len());
    let gaps = nearby.clone().any(|k| record.present[k].is_some());
    fill(&mut w.rows, n + size - 1, [0.0; 2]);
    fill(&mut w.windows, n, [0.0; 2]);
    fill(&mut w.before, n, f64::NAN);
    fill(&mut w.left, n, f64::NAN);
    fill(&mut w.right, n, f64::NAN);
    fill(&mut w.best, n, 0);
    let mut short = vec![false; if gaps { n } else { 0 }];
    semblance.fill(-1.0);
    for (i, &p) in scan.slopes.iter().enumerate() {
        line_up(record, scan, c, p, first - scan.half_samples, w);
        // (a row with half of its channels or fewer says nothing of a slope)
        let half = scan.half_channels as f64 + 0.5;
        if gaps {
            for (row, &count) in w.rows.iter_mut().zip(&w.count) {
                *row = [f64::from(u8::from(count > half)), 0.0];
            }
            window_sums(&w.rows, size, &mut w.tails, &mut w.windows);
            for (short, [rows, _]) in short.iter_mut().zip(&w.windows) {
                *short |= 2.0 * rows <= size as f64;
            }
        }
        let sums = w.sum.iter().zip(&w.energy).zip(&w.count);
        for (row, ((sum, energy), &count)) in w.rows.iter_mut().zip(sums) {
            *row = match count > half {
                true => [sum * sum, count * energy],
                false => [0.0; 2],
            };
        }
        window_sums(&w.rows, size, &mut w.tails, &mut w.windows);
        for t in 0..n {
            let [stacked, all] = w.windows[t];
            let found = stacked / all; // (NaN for a silent window)
            if found > semblance[t] {
                (semblance[t], w.best[t]) = (found, i);
                (w.left[t], w.right[t]) = (w.before[t], f64::NAN);
            } else if i == w.best[t] + 1 {
                w.right[t] = found;
            }
            w.before[t] = found;
        }
    }
    let ends = [0, scan.slopes.len() - 1];
    for t in 0..n {
        let none = semblance[t] < 0.0 || ends.contains(&w.best[t]);
        if none || short.get(t).is_some_and(|&short| short) {
            semblance[t] = f64::NAN;
            continue;
        }
        let (left, top, right) = (w.left[t], semblance[t], w.right[t]);
        // (rounding can take channels that are the same just above 1)
        semblance[t] = top.min(1.0);
        slope[t] = scan.slopes[w.best[t]] + scan.step() * summit(left, top, right);
    }
}

/// How far the top of the parabola through three evenly spaced values is
/// from the middle one, the largest, in their spacing; 0 where one of the
/// others is NaN.
fn summit(left: f64, top: f64, right: f64) -> f64 {
    let bend = (top - left) + (top - right);
    if bend > 0.0 {
        0.5 * (right - left) / bend
    } else {
        0.0
    }
}

/// Whether [`local_slopes`] can scan a record of `shape` (channels, samples),
/// for a caller that would have to read it first.
///
/// # Errors
///
/// As [`local_slopes`].
pub fn check(shape: (usize, usize), params: &Params) -> Result<()> {
    Scan::new(shape, params).map(drop)
}

/// The slope at each sample of `data` (channel, sample) and its semblance.
///
/// # Errors
///
/// If a parameter or the shape of the record does not allow the scan.
pub fn local_slopes(data: ArrayView2<'_, f64>, params: &Params) -> Result<Slopes> {
    let shape = data.dim();
    let scan = Scan::new(shape, params)?;
    let record = Record::new(data);
    let mut slope = vec![f64::NAN; shape.0 * shape.1];
    let mut semblance = slope.clone();
    let margin = scan.reach + scan.half_samples;
    let whole = margin..shape.1 - margin;
    let size = BLOCK.max(2 * params.window_samples);
    let rows = slope.par_chunks_mut(shape.1);
    let rows = rows.zip(semblance.par_chunks_mut(shape.1)).enumerate();
    rows.for_each(|(c, (slope, semblance))| {
        let blocks = slope[whole.clone()].par_chunks_mut(size);
        let blocks = blocks.zip(semblance[whole.clone()].par_chunks_mut(size));
        let blocks = blocks.enumerate();
        blocks.for_each_init(Work::default, |work, (b, (slope, semblance))| {
            block(
                &record,
                &scan,
                (c, margin + b * size),
                slope,
                semblance,
                work,
            );
        });
    });
    let array = |values| Array2::from_shape_vec(shape, values).expect("a value for each sample");
    Ok(Slopes {
        slope: array(slope),
        semblance: array(semblance),
    })
}

#[cfg(test)]
mod tests;
