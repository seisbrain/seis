//! SeisBench's ``WaveformModel.annotate`` for array models (PhaseNet,
//! EQTransformer) with ``grouping="instrument"``: stream handling, groups,
//! windows, normalisation, the network, blinding, stacking and trimming.

use std::borrow::Cow;
use std::collections::VecDeque;

use ndarray::{Array2, Array3, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use seis_waveform::time;

use crate::error::{MlError, Result};
use crate::group::{self, Span, Stretch};
use crate::network::{Network, run_windows};
use crate::spec::{AnnotateParams, ModelSpec, Norm, NormAxes, Stacking};
use crate::stream::{self, Notes, Trace, TraceId};

/// EQTransformer's taper, ``0.5 * (1 + cos(linspace(pi, 2 pi, 6)))`` as
/// PyTorch computes it in float32 (a few units in the last place from the
/// correctly rounded values).
pub const TAPER: [f32; 6] = [
    f32::from_bits(0x0000_0000),
    f32::from_bits(0x3dc3_9110),
    f32::from_bits(0x3eb0_e442),
    f32::from_bits(0x3f27_8de0),
    f32::from_bits(0x3f67_8de0),
    f32::from_bits(0x3f80_0000),
];

/// One annotation trace: the probability of one class at one instrument
/// over one interval.
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
    /// A trace id of the instrument (index into the ids), for its network,
    /// station and location.
    pub id: usize,
    /// The class (network output row).
    pub label: usize,
    /// Start time (ns).
    pub start: i64,
    /// Sampling rate (Hz).
    pub sampling_rate: f64,
    /// The probabilities (NaN at the edges trimmed; NaN inside where no
    /// window gave a value).
    pub data: Vec<f32>,
}

/// The result of [`annotate`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Annotated {
    /// Annotation traces, by instrument and interval in SeisBench's order,
    /// then by class.
    pub annotations: Vec<Annotation>,
    /// What SeisBench would have warned about.
    pub notes: Notes,
}

/// The array of a stretch of `traces`, filled as ``stream_to_array`` does:
/// zeros where no trace has data, and later traces over earlier ones.
#[must_use]
pub fn fill(stretch: &Stretch, traces: &[Trace<'_>], channels: usize) -> Array2<f32> {
    let mut data = Array2::<f32>::zeros((channels, stretch.samples));
    for p in &stretch.parts {
        let from = &traces[p.trace].data[p.first..p.first + p.count];
        let mut row = data.row_mut(p.row);
        for (to, &v) in row.iter_mut().skip(p.at).zip(from) {
            *to = v as f32;
        }
    }
    data
}

/// ``_cut_fragments_array``: window starts every ``in_samples - overlap``
/// samples, plus one ending at the last sample; none if the data are
/// shorter than a window.
#[must_use]
pub fn window_offsets(n: usize, in_samples: usize, overlap: usize) -> Vec<usize> {
    let windows = Windows::new(n, in_samples, overlap);
    (0..windows.count).map(|k| windows.start(k)).collect()
}

/// The windows of an array, counted ([`window_offsets`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Windows {
    pub(crate) count: usize,
    in_samples: usize,
    step: usize,
    last: usize,
}

impl Windows {
    pub(crate) fn new(n: usize, in_samples: usize, overlap: usize) -> Self {
        let (count, last, step) = if n < in_samples || overlap >= in_samples {
            (0, 0, 1)
        } else {
            let (last, step) = (n - in_samples, in_samples - overlap);
            (last.div_ceil(step) + 1, last, step)
        };
        Self {
            count,
            in_samples,
            step,
            last,
        }
    }

    /// The first sample of window `k`.
    pub(crate) fn start(&self, k: usize) -> usize {
        (k * self.step).min(self.last)
    }

    /// How many windows have all their samples before sample `end`.
    pub(crate) fn before(&self, end: usize) -> usize {
        match end.checked_sub(self.in_samples) {
            None => 0,
            Some(start) if start >= self.last => self.count,
            Some(start) => start / self.step + 1,
        }
    }
}

/// ``annotate_batch_pre`` of one window ``(channels, samples)`` into
/// `out`: each component minus its mean, divided by the standard deviation
/// (per component or over the window) or the peak plus 1e-10, then
/// EQTransformer's taper. Bit for bit as PyTorch computes it in float32:
/// the mean is PyTorch's float32 sum ([`torch_sum`]) over the count, the
/// standard deviation accumulates in float64 as PyTorch's does.
pub fn normalise(w: ArrayView2<'_, f32>, mut out: ArrayViewMut2<'_, f32>, spec: &ModelSpec) {
    let n = w.ncols();
    for (src, mut dst) in w.outer_iter().zip(out.outer_iter_mut()) {
        let row = src
            .as_slice()
            .map_or_else(|| Cow::Owned(src.to_vec()), Cow::Borrowed);
        let mean = torch_sum(&row) / n as f32;
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d = v - mean;
        }
    }
    match (spec.norm, spec.norm_axes) {
        (Norm::Std, NormAxes::Channel) => {
            for mut row in out.outer_iter_mut() {
                let d = std(row.iter()) + 1e-10;
                row.mapv_inplace(|x| x / d);
            }
        }
        (Norm::Std, NormAxes::Window) => {
            let d = std(out.iter()) + 1e-10;
            out.mapv_inplace(|x| x / d);
        }
        (Norm::Peak, _) => {
            for mut row in out.outer_iter_mut() {
                // torch's max propagates NaN; the window is NaN then anyway.
                let peak = row.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
                let d = peak + 1e-10;
                row.mapv_inplace(|x| x / d);
            }
        }
    }
    if spec.taper {
        let k = TAPER.len();
        for mut row in out.outer_iter_mut() {
            for i in 0..k {
                row[i] *= TAPER[i];
                row[n - k + i] *= TAPER[k - 1 - i];
            }
        }
    }
}

/// Lanes of PyTorch's float32 vectors in its sum kernel (its AVX2, AVX-512
/// and default builds alike, as checked on x86-64).
const LANES: usize = 8;

/// PyTorch's float32 ``sum`` of a contiguous row on the CPU (``cascade_sum``
/// of ATen's ``SumKernel.cpp``): rows of fewer than 8 values summed four
/// accumulators at a time; longer rows as 8-lane vectors summed so, the
/// remainder and then the lanes added last. Each accumulator runs a cascade
/// of four levels. Equal bit for bit to PyTorch 2's sum and mean on any of
/// its CPU kernels (tested against PyTorch 2.16 with AVX2, AVX-512 and the
/// default kernel).
fn torch_sum(x: &[f32]) -> f32 {
    let n = x.len();
    let vectors = n / LANES;
    if vectors == 0 {
        return row_sum::<1>(|i| [x[i]], n)[0];
    }
    let lanes = row_sum::<LANES>(
        |i| {
            let mut v = [0.0; LANES];
            v.copy_from_slice(&x[i * LANES..(i + 1) * LANES]);
            v
        },
        vectors,
    );
    let mut total = 0.0_f32;
    for &v in &x[vectors * LANES..] {
        total += v;
    }
    for v in lanes {
        total += v;
    }
    total
}

fn add<const L: usize>(a: &mut [f32; L], b: [f32; L]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

/// ATen's ``row_sum``: `size` items of `load` as rows of four, then the
/// remainder into the first accumulator, then the four added in order.
fn row_sum<const L: usize>(load: impl Fn(usize) -> [f32; L], size: usize) -> [f32; L] {
    const ILP: usize = 4;
    let rows = size / ILP;
    let mut acc = multi_row_sum(&load, rows);
    for i in rows * ILP..size {
        add(&mut acc[0], load(i));
    }
    let [mut first, b, c, d] = acc;
    for v in [b, c, d] {
        add(&mut first, v);
    }
    first
}

/// ATen's ``multi_row_sum``: four accumulators over `rows` rows of four
/// items, each a cascade of four levels flushed every ``2**level_power``
/// rows.
fn multi_row_sum<const L: usize>(load: &impl Fn(usize) -> [f32; L], rows: usize) -> [[f32; L]; 4] {
    const LEVELS: usize = 4;
    // utils::CeilLog2: 1 up to 2, else the bits of x - 1.
    let ceil_log2 = if rows <= 2 {
        1
    } else {
        (usize::BITS - (rows - 1).leading_zeros()) as usize
    };
    let power = (ceil_log2 / LEVELS).max(4);
    let step = 1_usize << power;
    let mask = step - 1;
    let mut acc = [[[0.0_f32; L]; 4]; LEVELS];
    let mut i = 0;
    while i + step <= rows {
        for _ in 0..step {
            for (k, a) in acc[0].iter_mut().enumerate() {
                add(a, load(i * 4 + k));
            }
            i += 1;
        }
        for j in 1..LEVELS {
            for k in 0..4 {
                let lower = std::mem::replace(&mut acc[j - 1][k], [0.0; L]);
                add(&mut acc[j][k], lower);
            }
            if i & (mask << (j * power)) != 0 {
                break;
            }
        }
    }
    while i < rows {
        for (k, a) in acc[0].iter_mut().enumerate() {
            add(a, load(i * 4 + k));
        }
        i += 1;
    }
    for j in 1..LEVELS {
        for k in 0..4 {
            let upper = acc[j][k];
            add(&mut acc[0][k], upper);
        }
    }
    acc[0]
}

/// torch's ``std`` (one degree of freedom), in float64 over two passes,
/// rounded to float32.
fn std<'a>(x: impl Iterator<Item = &'a f32> + Clone) -> f32 {
    let (sum, n) = x
        .clone()
        .fold((0.0, 0_usize), |(s, n), &v| (s + f64::from(v), n + 1));
    let m = sum / n as f64;
    let ss: f64 = x.map(|&v| (f64::from(v) - m) * (f64::from(v) - m)).sum();
    (ss / (n - 1) as f64).sqrt() as f32
}

/// ``stack_windows`` of SeisBench's C extension, fed one window at a time
/// in order of offset: NaN-ignoring float32 sums and counts, or maxima.
#[derive(Debug, Clone)]
pub struct Stack {
    method: Stacking,
    classes: usize,
    values: Vec<f32>,
    counts: Vec<i32>,
}

impl Stack {
    /// A stack of `samples` samples and `classes` classes.
    #[must_use]
    pub fn new(method: Stacking, samples: usize, classes: usize) -> Self {
        let size = samples * classes;
        match method {
            Stacking::Avg => Self {
                method,
                classes,
                values: vec![0.0; size],
                counts: vec![0; size],
            },
            Stacking::Max => Self {
                method,
                classes,
                values: vec![f32::NAN; size],
                counts: Vec::new(),
            },
        }
    }

    /// Adds the prediction ``(classes, samples)`` of the window at
    /// `offset`, its first and last `blinding` samples NaN
    /// (``annotate_batch_post``).
    pub fn add(&mut self, pred: ArrayView2<'_, f32>, offset: usize, blinding: (usize, usize)) {
        let (k, n) = pred.dim();
        debug_assert_eq!(k, self.classes);
        let (pre, post) = blinding;
        for i in 0..n {
            let blind = i < pre || (post > 0 && i + post >= n);
            let base = (offset + i) * k;
            for c in 0..k {
                let v = if blind { f32::NAN } else { pred[[c, i]] };
                let j = base + c;
                match self.method {
                    Stacking::Avg => {
                        let valid = !v.is_nan();
                        self.values[j] += if valid { v } else { 0.0 };
                        self.counts[j] += i32::from(valid);
                    }
                    Stacking::Max => self.values[j] = v.max(self.values[j]),
                }
            }
        }
    }

    /// The stacked values of class `c` (NaN where no window counted).
    #[must_use]
    pub fn class(&self, c: usize) -> Vec<f32> {
        let k = self.classes;
        let n = self.values.len() / k;
        (0..n)
            .map(|i| {
                let j = i * k + c;
                match self.method {
                    Stacking::Avg if self.counts[j] > 0 => self.values[j] / self.counts[j] as f32,
                    Stacking::Avg => f32::NAN,
                    Stacking::Max => self.values[j],
                }
            })
            .collect()
    }
}

/// ``get_edge_indices`` with NaN edges: the first and one past the last
/// non-NaN sample, ``(0, 0)`` if all are NaN.
#[must_use]
pub fn edges(x: &[f32]) -> (usize, usize) {
    match x.iter().position(|v| !v.is_nan()) {
        Some(b) => (b, x.iter().rposition(|v| !v.is_nan()).map_or(0, |e| e + 1)),
        None => (0, 0),
    }
}

/// How many of the probabilities `values`, from sample `first` on, are NaN
/// where a window of `samples` at one of the `offsets` (ascending) gives one,
/// its blinded ends aside.
pub(crate) fn count_nan(
    values: &[f32],
    first: usize,
    offsets: &[usize],
    samples: usize,
    (pre, post): (usize, usize),
) -> usize {
    let given = |i: usize| {
        let begun = offsets.partition_point(|o| o + pre <= i);
        begun > 0 && i + post < offsets[begun - 1] + samples
    };
    (first..)
        .zip(values)
        .filter(|&(i, v)| v.is_nan() && given(i))
        .count()
}

/// One array in progress: its windows, stack and the next window to run.
struct Active {
    data: Array2<f32>,
    offsets: Vec<usize>,
    next: usize,
    stack: Stack,
}

/// Checks the traces and their ids.
pub(crate) fn check_traces(traces: &[Span], ids: &[TraceId]) -> Result<()> {
    for (i, t) in traces.iter().enumerate() {
        if t.id >= ids.len() {
            return Err(MlError::input(format!(
                "trace {i} has id {} of {} ids",
                t.id,
                ids.len()
            )));
        }
        if !(t.sampling_rate.is_finite() && t.sampling_rate > 0.0) {
            return Err(MlError::input(format!(
                "trace {i}: the sampling rate must be finite and positive, got {}",
                t.sampling_rate
            )));
        }
        if t.npts > crate::MAX_SAMPLES {
            return Err(MlError::input(format!(
                "trace {i} has {} samples, more than {}",
                t.npts,
                crate::MAX_SAMPLES
            )));
        }
    }
    Ok(())
}

/// Checks the parameters, and that the network takes the model's windows.
pub(crate) fn check_model(
    spec: &ModelSpec,
    params: &AnnotateParams,
    net: &dyn Network,
) -> Result<()> {
    spec.validate()?;
    params.validate(spec.in_samples)?;
    if net.channels() != spec.channels() || net.samples() != spec.in_samples {
        return Err(MlError::graph(format!(
            "the network takes ({}, {}) windows; the model needs ({}, {})",
            net.channels(),
            net.samples(),
            spec.channels(),
            spec.in_samples
        )));
    }
    Ok(())
}

/// SeisBench's ``annotate`` of `traces` (ids indexing `ids`) with the
/// network `net`: the class probabilities of each instrument and interval.
/// The result does not depend on the number of threads or on
/// ``params.batch_size``.
pub fn annotate(
    traces: Vec<Trace<'_>>,
    ids: &[TraceId],
    spec: &ModelSpec,
    params: &AnnotateParams,
    net: &dyn Network,
) -> Result<Annotated> {
    check_model(spec, params, net)?;
    let spans: Vec<Span> = traces.iter().map(Trace::span).collect();
    check_traces(&spans, ids)?;
    stream::check_bandpass(&spans, spec)?;
    let mut notes = Notes::default();
    let mut traces = stream::cleanup(traces, ids)?;
    stream::preprocess(&mut traces, spec, params.zerophase_resample, &mut notes)?;
    let traces = stream::sanitize(traces, ids, &mut notes)?;
    let spans: Vec<Span> = traces.iter().map(Trace::span).collect();
    let stretches = group::stretches(
        &spans,
        ids,
        spec,
        params.strict,
        params.flexible_horizontal_components,
        &mut notes,
    )?;
    let arrays = stretches.iter().map(|s| {
        let offsets = window_offsets(s.samples, spec.in_samples, params.overlap);
        (fill(s, &traces, spec.channels()), offsets)
    });
    let mut annotations = Vec::with_capacity(stretches.len() * net.classes());
    let mut done = stretches.iter();
    run(arrays, spec, params, net, |stack| {
        let of = done.next().expect("a stack for each stretch");
        let window = spec.in_samples;
        let offsets = window_offsets(of.samples, window, params.overlap);
        let nan = count_nan(&stack.class(0), 0, &offsets, window, params.blinding);
        notes.add_nan(&ids[of.id], nan, spec.sampling_rate);
        for label in 0..net.classes() {
            let values = stack.class(label);
            let (b, e) = edges(&values);
            // SeisBench's rate is the model's times the prediction samples
            // per input sample, 1 for these models.
            annotations.push(Annotation {
                id: of.id,
                label,
                start: time::add(of.start, b as f64 / spec.sampling_rate)?,
                sampling_rate: spec.sampling_rate,
                data: values[b..e].to_vec(),
            });
        }
        Ok(())
    })?;
    Ok(Annotated { annotations, notes })
}

/// Runs the windows of `arrays` (with the offsets of their windows) in
/// batches of ``params.batch_size`` (a batch may span arrays; each array and
/// stack live only while its windows run), stacks them in window order, and
/// hands the stack of each array to `done`, in their order.
pub(crate) fn run(
    mut arrays: impl Iterator<Item = (Array2<f32>, Vec<usize>)>,
    spec: &ModelSpec,
    params: &AnnotateParams,
    net: &dyn Network,
    mut done: impl FnMut(Stack) -> Result<()>,
) -> Result<()> {
    let (c, n) = (spec.channels(), spec.in_samples);
    let batch = params.batch_size;
    let mut active: VecDeque<Active> = VecDeque::new();
    loop {
        // Start arrays until a batch is full.
        let waiting =
            |a: &VecDeque<Active>| a.iter().map(|a| a.offsets.len() - a.next).sum::<usize>();
        while waiting(&active) < batch {
            let Some((data, offsets)) = arrays.next() else {
                break;
            };
            let last = *offsets.last().expect("an array has a window");
            active.push_back(Active {
                data,
                stack: Stack::new(params.stacking, last + n, net.classes()),
                offsets,
                next: 0,
            });
        }
        if active.is_empty() {
            return Ok(());
        }
        let mut take: Vec<(usize, usize)> = Vec::with_capacity(batch.min(waiting(&active)));
        'fill: for (ai, a) in active.iter().enumerate() {
            for w in a.next..a.offsets.len() {
                if take.len() == batch {
                    break 'fill;
                }
                take.push((ai, w));
            }
        }
        let mut x = Array3::<f32>::zeros((take.len(), c, n));
        x.as_slice_mut()
            .expect("a new array is contiguous")
            .par_chunks_mut(c * n)
            .zip(take.par_iter())
            .for_each(|(row, &(ai, w))| {
                let a = &active[ai];
                let o = a.offsets[w];
                let row = ArrayViewMut2::from_shape((c, n), row).expect("a window's shape");
                normalise(a.data.slice(s![.., o..o + n]), row, spec);
            });
        let y = run_windows(net, x.view())?;
        for (r, &(ai, w)) in take.iter().enumerate() {
            let a = &mut active[ai];
            a.stack
                .add(y.index_axis(Axis(0), r), a.offsets[w], params.blinding);
            a.next = w + 1;
        }
        while active.front().is_some_and(|a| a.next == a.offsets.len()) {
            done(active.pop_front().expect("a finished array").stack)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::{Sliced, stretch};
    use crate::stream::FLOAT64;
    use std::borrow::Cow;

    #[test]
    fn sums_as_pytorch() {
        // tests/data/torch_sums.txt: PyTorch's float32 sums and means.
        let text = include_str!("../tests/data/torch_sums.txt");
        let mut seen = 0;
        for line in text.lines().filter(|l| l.starts_with("sum ")) {
            let f: Vec<&str> = line.split(' ').collect();
            let n: usize = f[1].parse().unwrap();
            let off = f[2].parse::<f64>().unwrap() as f32;
            let scale = f[3].parse::<f64>().unwrap() as f32;
            let x: Vec<f32> = crate::template::tests::lcg(f[4].parse().unwrap(), n)
                .into_iter()
                .map(|u| off + scale * (2.0 * u - 1.0))
                .collect();
            let (total, mean): (f32, f32) = (f[5].parse().unwrap(), f[6].parse().unwrap());
            assert_eq!(torch_sum(&x).to_bits(), total.to_bits(), "{line}");
            assert_eq!(
                (torch_sum(&x) / n as f32).to_bits(),
                mean.to_bits(),
                "{line}"
            );
            seen += 1;
        }
        assert_eq!(seen, 52);
    }

    #[test]
    fn offsets_like_numpy_arange() {
        assert_eq!(window_offsets(10, 4, 2), [0, 2, 4, 6]);
        assert_eq!(window_offsets(11, 4, 2), [0, 2, 4, 6, 7]);
        assert_eq!(window_offsets(4, 4, 0), [0]);
        assert!(window_offsets(3, 4, 0).is_empty());
        assert!(window_offsets(30, 4, 4).is_empty());
        for (n, len, overlap) in [(10, 4, 2), (11, 4, 2), (4, 4, 0), (3, 4, 0), (29, 5, 1)] {
            let (o, w) = (
                window_offsets(n, len, overlap),
                Windows::new(n, len, overlap),
            );
            for end in 0..n + 3 {
                assert_eq!(w.before(end), o.iter().filter(|&o| o + len <= end).count());
            }
        }
    }

    #[test]
    fn edges_and_stacks() {
        assert_eq!(edges(&[f32::NAN, 1.0, f32::NAN, 2.0, f32::NAN]), (1, 4));
        assert_eq!(edges(&[f32::NAN; 3]), (0, 0));
        assert_eq!(edges(&[]), (0, 0));
        let w = |v: [f32; 4]| Array2::from_shape_vec((1, 4), v.to_vec()).unwrap();
        let mut s = Stack::new(Stacking::Avg, 6, 1);
        s.add(w([1.0, 2.0, 3.0, 4.0]).view(), 0, (0, 0));
        s.add(w([5.0, f32::NAN, 7.0, 8.0]).view(), 2, (0, 1));
        let got = s.class(0);
        assert_eq!(&got[..5], &[1.0, 2.0, 4.0, 4.0, 7.0]);
        assert!(got[5].is_nan());
        let mut s = Stack::new(Stacking::Max, 6, 1);
        s.add(w([1.0, 2.0, 3.0, 4.0]).view(), 0, (1, 0));
        s.add(w([5.0, f32::NAN, 1.0, 8.0]).view(), 2, (0, 0));
        let got = s.class(0);
        assert!(got[0].is_nan());
        assert_eq!(&got[1..], &[2.0, 5.0, 4.0, 1.0, 8.0]);
    }

    #[test]
    fn normalises_like_torch() {
        let mut spec = crate::tests::phasenet_spec();
        let w = Array2::from_shape_fn((3, 8), |(c, i)| (c * 10 + i * i) as f32);
        let mut out = Array2::<f32>::zeros((3, 8));
        normalise(w.view(), out.view_mut(), &spec);
        for row in out.outer_iter() {
            let m: f32 = row.iter().sum::<f32>() / 8.0;
            assert!(m.abs() < 1e-6);
            let v: f32 = row.iter().map(|x| x * x).sum::<f32>() / 7.0;
            assert!((v - 1.0).abs() < 1e-5);
        }
        spec.norm = Norm::Peak;
        normalise(w.view(), out.view_mut(), &spec);
        for row in out.outer_iter() {
            let p = row.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
            assert!((p - 1.0).abs() < 1e-6);
        }
        spec.norm = Norm::Std;
        spec.norm_axes = NormAxes::Window;
        spec.taper = true;
        let w = Array2::from_shape_fn((3, 12), |(c, i)| ((c + 1) * i) as f32);
        let mut out = Array2::<f32>::zeros((3, 12));
        normalise(w.view(), out.view_mut(), &spec);
        assert_eq!(out[[0, 0]], 0.0);
        assert_eq!(out[[1, 11]], 0.0);
        let mut plain = Array2::<f32>::zeros((3, 12));
        spec.taper = false;
        normalise(w.view(), plain.view_mut(), &spec);
        assert_eq!(out[[2, 1]], plain[[2, 1]] * TAPER[1]);
        assert_eq!(out[[2, 10]], plain[[2, 10]] * TAPER[1]);
        assert_eq!(out[[2, 6]], plain[[2, 6]]);
    }

    fn ids() -> Vec<TraceId> {
        ["HHZ", "HHN", "HHX"]
            .iter()
            .map(|c| TraceId {
                network: "XX".into(),
                station: "A".into(),
                location: String::new(),
                channel: (*c).into(),
            })
            .collect()
    }

    /// A trace of a group that is sliced whole.
    fn whole(trace: usize, start: i64, sampling_rate: f64, npts: usize, t_offset: f64) -> Sliced {
        Sliced {
            trace,
            first: 0,
            span: Span {
                id: trace,
                start,
                sampling_rate,
                npts,
                t_offset,
            },
        }
    }

    fn trace(id: usize, data: &[f64]) -> Trace<'_> {
        Trace {
            id,
            start: 0,
            sampling_rate: 1.0,
            data: Cow::Borrowed(data),
            dtype: FLOAT64,
            calib: 1.0,
        }
    }

    #[test]
    fn arrays_from_groups() {
        let ids = ids();
        let comp = group::comp_dict("ZNE", true);
        let g = [
            whole(2, 0, 1.0, 8, 0.5),
            whole(0, 1_000_000_000, 1.0, 4, 0.25),
            whole(1, 3_000_000_000, 1.0, 2, 0.75),
        ];
        let traces = [
            trace(0, &[1.0, 2.0, 3.0, 4.0]),
            trace(1, &[5.0, 6.0]),
            trace(2, &[9.0; 8]),
        ];
        let s = stretch(&g, &ids, &comp).unwrap().unwrap();
        // 0..7 s from the non-component trace, the last sample dropped.
        let a = fill(&s, &traces, 3);
        assert_eq!(a.dim(), (3, 8));
        assert_eq!(a.row(0).to_vec(), [0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0]);
        assert_eq!(a.row(1).to_vec(), [0.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 0.0]);
        assert_eq!(s.start, 500_000_000);
        assert!(stretch(&g[..1], &ids, &comp).unwrap().is_none());
        assert!(stretch(&[], &ids, &comp).unwrap().is_none());
    }

    #[test]
    fn cut_traces_are_refused() {
        // UTCDateTime differences round to microseconds: at 10 MHz the
        // group's extent (3012 samples) cuts its traces, where numpy fails
        // to broadcast.
        let comp = group::comp_dict("ZNE", true);
        let g = [whole(0, 0, 1e7, 3015, 0.0), whole(1, 600, 1e7, 3009, 0.0)];
        let e = stretch(&g, &ids(), &comp).unwrap_err();
        assert!(e.to_string().contains("does not fit"), "{e}");
    }

    #[test]
    fn checks_traces() {
        let ids = ids();
        let t = |id, sr| whole(id, 0, sr, 1, 0.0).span;
        check_traces(&[t(0, 1.0)], &ids).unwrap();
        assert!(check_traces(&[t(5, 1.0)], &ids).is_err());
        assert!(check_traces(&[t(0, 0.0)], &ids).is_err());
    }

    proptest::proptest! {
        /// Windows start at 0, advance by at most the step, stay inside the
        /// data and cover every sample.
        #[test]
        fn windows_cover_the_data(n in 0_usize..2000, len in 2_usize..300, overlap_frac in 0.0_f64..1.0) {
            let overlap = (overlap_frac * len as f64) as usize % len;
            let o = window_offsets(n, len, overlap);
            if n < len {
                proptest::prop_assert!(o.is_empty());
            } else {
                proptest::prop_assert_eq!(o[0], 0);
                proptest::prop_assert_eq!(*o.last().unwrap() + len, n);
                proptest::prop_assert!(o.windows(2).all(|w| w[0] < w[1] && w[1] - w[0] <= len - overlap));
            }
        }

        /// Stacking windows in offset order: the NaN-ignoring mean (or the
        /// maximum) of the windows over each sample, blinded samples left
        /// out.
        #[test]
        fn stacks_mean_and_max(
            n in 10_usize..120, len in 4_usize..30, overlap in 0_usize..4,
            pre in 0_usize..3, post in 0_usize..3, seed in 0_u64..1000,
        ) {
            let len = len.min(n);
            let overlap = overlap.min(len - 1);
            let offsets = window_offsets(n, len, overlap);
            let mut s = seed;
            let preds: Vec<Array2<f32>> = offsets
                .iter()
                .map(|_| {
                    Array2::from_shape_fn((2, len), |_| {
                        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        ((s >> 40) % 1000) as f32 / 1000.0
                    })
                })
                .collect();
            for method in [Stacking::Avg, Stacking::Max] {
                let mut st = Stack::new(method, n, 2);
                for (p, &o) in preds.iter().zip(&offsets) {
                    st.add(p.view(), o, (pre, post));
                }
                for c in 0..2 {
                    let got = st.class(c);
                    for (i, g) in got.iter().enumerate() {
                        let vals: Vec<f32> = preds
                            .iter()
                            .zip(&offsets)
                            .filter(|&(_, &o)| i >= o + pre && i + post < o + len)
                            .map(|(p, &o)| p[[c, i - o]])
                            .collect();
                        if vals.is_empty() {
                            proptest::prop_assert!(g.is_nan());
                        } else if method == Stacking::Max {
                            proptest::prop_assert_eq!(*g, vals.iter().copied().fold(f32::MIN, f32::max));
                        } else {
                            let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64;
                            proptest::prop_assert!((f64::from(*g) - mean).abs() < 1e-5);
                        }
                    }
                }
            }
        }
    }
}
