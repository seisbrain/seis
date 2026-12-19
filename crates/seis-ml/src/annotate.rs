//! SeisBench's ``WaveformModel.annotate`` for array models (PhaseNet,
//! EQTransformer) with ``grouping="instrument"``: stream handling, groups,
//! windows, normalisation, the network, blinding, stacking and trimming.

use std::borrow::Cow;
use std::collections::VecDeque;

use ndarray::{Array2, Array3, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use seis_waveform::time::{self, key};

use crate::error::{MlError, Result};
use crate::group::{self, CompDict, Sliced};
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

/// ``stream_to_array`` of one group: the components in network order from
/// the earliest start to the latest end, zeros where no trace has data
/// (later traces overwrite earlier ones), and the start time shifted by the
/// mean offset of the component traces. `None` when the group has no
/// component trace (SeisBench fails there).
pub fn to_array(
    group: &[Sliced<'_>],
    ids: &[TraceId],
    comp: &CompDict,
    channels: usize,
) -> Result<Option<(Array2<f32>, i64)>> {
    let Some(first) = group.first() else {
        return Ok(None);
    };
    let sr = first.sampling_rate;
    let mut t_start = first.start;
    let mut t_end = time::endtime(first.start, first.data.len(), sr)?;
    for g in &group[1..] {
        let end = time::endtime(g.start, g.data.len(), g.sampling_rate)?;
        // Python's min and max keep the first of equal values.
        if key(g.start) < key(t_start) {
            t_start = g.start;
        }
        if key(end) > key(t_end) {
            t_end = end;
        }
    }
    let n = (time::sub(t_end, t_start) * sr) as usize + 2;
    let mut data = Array2::<f32>::zeros((channels, n));
    let mut offsets = Vec::new();
    for g in group {
        let offset = (time::sub(g.start, t_start) * sr) as usize;
        let Some(&c) = comp.get(&ids[g.id].component()) else {
            continue;
        };
        // numpy fails to broadcast a trace that its rounded extent cuts.
        if !g.data.is_empty() && offset.saturating_add(g.data.len()) > n {
            return Err(MlError::input(format!(
                "{} starting {} ns after its group does not fit the group's {n} \
                 samples at {sr} Hz (SeisBench fails here too)",
                ids[g.id].dotted(),
                time::sub(g.start, t_start) * 1e9,
            )));
        }
        let mut row = data.row_mut(c);
        for (dst, &v) in row.iter_mut().skip(offset).zip(g.data.iter()) {
            *dst = v as f32;
        }
        offsets.push(g.t_offset);
    }
    if offsets.is_empty() {
        return Ok(None);
    }
    let t_start = time::add(t_start, seis_waveform::sum::mean(&offsets))?;
    data.slice_axis_inplace(Axis(1), (0..n - 1).into());
    Ok(Some((data, t_start)))
}

/// ``_cut_fragments_array``: window starts every ``in_samples - overlap``
/// samples, plus one ending at the last sample; none if the data are
/// shorter than a window.
#[must_use]
pub fn window_offsets(n: usize, in_samples: usize, overlap: usize) -> Vec<usize> {
    if n < in_samples || overlap >= in_samples {
        return Vec::new();
    }
    let mut o: Vec<usize> = (0..=n - in_samples).step_by(in_samples - overlap).collect();
    if o.last().is_some_and(|&last| last + in_samples < n) {
        o.push(n - in_samples);
    }
    o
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

/// One group in progress: its windows, stack and the next window to run.
struct Active {
    id: usize,
    data: Array2<f32>,
    start: i64,
    offsets: Vec<usize>,
    next: usize,
    stack: Stack,
}

/// A group of sliced traces waiting for its turn.
struct Job<'b> {
    id: usize,
    traces: Vec<Sliced<'b>>,
}

/// Checks the traces and their ids.
fn check_traces(traces: &[Trace<'_>], ids: &[TraceId]) -> Result<()> {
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
        if t.data.len() > crate::MAX_SAMPLES {
            return Err(MlError::input(format!(
                "trace {i} has {} samples, more than {}",
                t.data.len(),
                crate::MAX_SAMPLES
            )));
        }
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
    check_traces(&traces, ids)?;
    let mut notes = Notes::default();
    let mut traces = stream::cleanup(traces, ids)?;
    if traces.is_empty() {
        return Ok(Annotated::default());
    }
    stream::preprocess(&mut traces, spec, params.zerophase_resample, &mut notes)?;
    let traces = stream::sanitize(traces, ids, &mut notes)?;
    if traces.is_empty() {
        return Ok(Annotated {
            annotations: Vec::new(),
            notes,
        });
    }
    let flexible = params.flexible_horizontal_components;
    let comp = group::comp_dict(&spec.component_order, flexible);
    notes.both_horizontals = group::both_horizontals(&traces, ids, &comp, flexible);
    // The instruments' traces together, in order of first appearance.
    let order = group::instruments(&traces, ids);
    let mut slots: Vec<Option<Trace<'_>>> = traces.into_iter().map(Some).collect();
    let mut grouped = Vec::with_capacity(slots.len());
    let mut ranges = Vec::with_capacity(order.len());
    for members in &order {
        let a = grouped.len();
        grouped.extend(
            members
                .iter()
                .map(|&i| slots[i].take().expect("each trace once")),
        );
        ranges.push(a..grouped.len());
    }
    for t in &mut grouped {
        group::align(t)?;
    }
    let min_len = (spec.in_samples - 1) as f64 / spec.sampling_rate;
    let mut jobs: VecDeque<Job<'_>> = VecDeque::new();
    for r in ranges {
        let pre = &grouped[r];
        let Some(mut cov) = group::coverage(pre, ids, &comp, params.strict)? else {
            continue;
        };
        notes.short_fragments |= cov.merge_short(min_len)?;
        for iv in cov.intervals()? {
            jobs.push_back(Job {
                id: pre[0].id,
                traces: group::stream_slice(pre, iv.t0, iv.t1)?,
            });
        }
    }
    let annotations = run_jobs(jobs, ids, &comp, spec, params, net, &mut notes)?;
    Ok(Annotated { annotations, notes })
}

/// Runs the windows of the jobs in batches of ``params.batch_size`` (a
/// batch may span jobs; each job's array and stack live only while its
/// windows run) and stacks them in window order.
fn run_jobs(
    mut jobs: VecDeque<Job<'_>>,
    ids: &[TraceId],
    comp: &CompDict,
    spec: &ModelSpec,
    params: &AnnotateParams,
    net: &dyn Network,
    notes: &mut Notes,
) -> Result<Vec<Annotation>> {
    let (c, n) = (spec.channels(), spec.in_samples);
    let classes = net.classes();
    let batch = params.batch_size;
    let mut active: VecDeque<Active> = VecDeque::new();
    let mut out = Vec::new();
    loop {
        // Start jobs until a batch is full.
        let waiting =
            |a: &VecDeque<Active>| a.iter().map(|a| a.offsets.len() - a.next).sum::<usize>();
        while waiting(&active) < batch {
            let Some(job) = jobs.pop_front() else {
                break;
            };
            let Some((data, start)) = to_array(&job.traces, ids, comp, c)? else {
                continue;
            };
            let offsets = window_offsets(data.ncols(), n, params.overlap);
            let Some(&last) = offsets.last() else {
                notes.short_fragments = true;
                continue;
            };
            active.push_back(Active {
                id: job.id,
                stack: Stack::new(params.stacking, last + n, classes),
                data,
                start,
                offsets,
                next: 0,
            });
        }
        if active.is_empty() {
            return Ok(out);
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
            let a = active.pop_front().expect("a finished group");
            for label in 0..classes {
                let values = a.stack.class(label);
                let (b, e) = edges(&values);
                // SeisBench's rate is the model's times the prediction
                // samples per input sample, 1 for these models.
                out.push(Annotation {
                    id: a.id,
                    label,
                    start: time::add(a.start, b as f64 / spec.sampling_rate)?,
                    sampling_rate: spec.sampling_rate,
                    data: values[b..e].to_vec(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn arrays_from_groups() {
        let ids = ids();
        let comp = group::comp_dict("ZNE", true);
        let z = [1.0, 2.0, 3.0, 4.0];
        let n = [5.0, 6.0];
        let x = [9.0; 8];
        let g = [
            Sliced {
                id: 2,
                start: 0,
                sampling_rate: 1.0,
                data: &x,
                t_offset: 0.5,
            },
            Sliced {
                id: 0,
                start: 1_000_000_000,
                sampling_rate: 1.0,
                data: &z,
                t_offset: 0.25,
            },
            Sliced {
                id: 1,
                start: 3_000_000_000,
                sampling_rate: 1.0,
                data: &n,
                t_offset: 0.75,
            },
        ];
        let (a, t) = to_array(&g, &ids, &comp, 3).unwrap().unwrap();
        // 0..7 s from the non-component trace, the last sample dropped.
        assert_eq!(a.dim(), (3, 8));
        assert_eq!(a.row(0).to_vec(), [0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0]);
        assert_eq!(a.row(1).to_vec(), [0.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 0.0]);
        assert_eq!(t, 500_000_000);
        assert!(to_array(&g[..1], &ids, &comp, 3).unwrap().is_none());
        assert!(to_array(&[], &ids, &comp, 3).unwrap().is_none());
    }

    #[test]
    fn cut_traces_are_refused() {
        // UTCDateTime differences round to microseconds: at 10 MHz the
        // group's extent (3012 samples) cuts its traces, where numpy fails
        // to broadcast.
        let ids = ids();
        let comp = group::comp_dict("ZNE", true);
        let (z, n) = (vec![1.0; 3015], vec![1.0; 3009]);
        let g = [
            Sliced {
                id: 0,
                start: 0,
                sampling_rate: 1e7,
                data: &z,
                t_offset: 0.0,
            },
            Sliced {
                id: 1,
                start: 600,
                sampling_rate: 1e7,
                data: &n,
                t_offset: 0.0,
            },
        ];
        let e = to_array(&g, &ids, &comp, 3).unwrap_err();
        assert!(e.to_string().contains("does not fit"), "{e}");
    }

    #[test]
    fn checks_traces() {
        let ids = ids();
        let t = |id, sr| Trace {
            id,
            start: 0,
            sampling_rate: sr,
            data: Cow::Owned(vec![0.0]),
            dtype: FLOAT64,
            calib: 1.0,
            t_offset: 0.0,
        };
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
