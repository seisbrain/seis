//! The measurement: windows around picks, the optional filter, the
//! correlation of each row's windows, and the row's lag, coefficient and
//! differential time.

use std::borrow::Cow;

use aseis_waveform::filter::{Band, Butterworth, MAX_CORNERS, Sos, apply, design};
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::correlate::{self, Method, Plans, Workspace, interpolate, parabolic, peak, ramp};
use crate::error::{Result, XcorrError};

/// Most rows (pairs times components) of one call.
pub const MAX_ROWS: usize = 1 << 25;

/// Most samples the filtered windows of one call hold (8 bytes each).
pub const MAX_SAMPLES: usize = 1 << 27;

/// Periods of the lowest filter corner in the default padding.
pub const PADDING_PERIODS: f64 = 3.0;

/// How the components of a row (e.g. the two horizontals of an S pick)
/// make one measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combine {
    /// The mean of the components' correlation functions, whose peak gives
    /// the lag and the coefficient.
    Mean,
    /// The component with the largest peak coefficient.
    Best,
}

impl Combine {
    /// The names, as the bindings take them.
    pub const NAMES: [&'static str; 2] = ["mean", "best"];

    /// The rule named `name` ([`Combine::NAMES`]).
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "mean" => Ok(Self::Mean),
            "best" => Ok(Self::Best),
            _ => Err(XcorrError::invalid(format!(
                "combine must be one of {:?}, not {name:?}",
                Self::NAMES
            ))),
        }
    }

    /// The rule's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Best => "best",
        }
    }
}

/// Parameters of [`measure`]. Times are in seconds and become whole
/// samples at each trace's rate (rounded half away from zero).
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// Window start before the pick.
    pub pre: f64,
    /// Window end after the pick.
    pub post: f64,
    /// Largest lag searched, either way.
    pub max_lag: f64,
    /// Low corner (Hz) of the Butterworth filter: a bandpass with
    /// `freqmax`, else a highpass; `None` with `freqmax` `None`: no filter.
    pub freqmin: Option<f64>,
    /// High corner (Hz): a bandpass with `freqmin`, else a lowpass.
    pub freqmax: Option<f64>,
    /// Filter order.
    pub corners: usize,
    /// Filter forwards and backwards (zero phase).
    pub zerophase: bool,
    /// Data filtered with the windows on each side of what they need, then
    /// dropped; `None`: [`PADDING_PERIODS`] periods of the lowest corner.
    pub padding: Option<f64>,
    /// How the components of a row are combined.
    pub combine: Combine,
    /// Take the coefficient largest in size, negative or positive (else
    /// only the largest positive one).
    pub allow_negative: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            pre: 0.25,
            post: 1.0,
            max_lag: 0.3,
            freqmin: None,
            freqmax: None,
            corners: 4,
            zerophase: true,
            padding: None,
            combine: Combine::Mean,
            allow_negative: false,
        }
    }
}

impl Params {
    /// Checks the parameters on their own (a filter corner above a trace's
    /// Nyquist frequency is found by [`measure`]).
    pub fn validate(&self) -> Result<()> {
        let non_negative = |name: &str, v: f64| {
            if v.is_finite() && v >= 0.0 {
                Ok(())
            } else {
                Err(XcorrError::invalid(format!(
                    "{name} must be finite and not negative, not {v}"
                )))
            }
        };
        non_negative("pre", self.pre)?;
        non_negative("post", self.post)?;
        non_negative("max_lag", self.max_lag)?;
        if self.pre + self.post <= 0.0 {
            return Err(XcorrError::invalid("pre and post must not both be 0"));
        }
        if let Some(p) = self.padding {
            non_negative("padding", p)?;
        }
        for (name, f) in [("freqmin", self.freqmin), ("freqmax", self.freqmax)] {
            if let Some(f) = f
                && !(f.is_finite() && f > 0.0)
            {
                return Err(XcorrError::invalid(format!(
                    "{name} must be positive and finite, not {f}"
                )));
            }
        }
        if let (Some(lo), Some(hi)) = (self.freqmin, self.freqmax)
            && lo >= hi
        {
            return Err(XcorrError::invalid(format!(
                "freqmin ({lo}) must be below freqmax ({hi})"
            )));
        }
        if !(1..=MAX_CORNERS).contains(&self.corners) {
            return Err(XcorrError::invalid(format!(
                "corners must be 1 to {MAX_CORNERS}, not {}",
                self.corners
            )));
        }
        Ok(())
    }

    /// The filter, if any.
    #[must_use]
    pub fn filter(&self) -> Option<Butterworth> {
        let band = match (self.freqmin, self.freqmax) {
            (Some(lo), Some(hi)) => Band::Bandpass(lo, hi),
            (Some(lo), None) => Band::Highpass(lo),
            (None, Some(hi)) => Band::Lowpass(hi),
            (None, None) => return None,
        };
        Some(Butterworth {
            band,
            corners: self.corners,
            zerophase: self.zerophase,
        })
    }

    /// The padding (s): as given, else [`PADDING_PERIODS`] periods of the
    /// lowest filter corner, 0 without a filter.
    #[must_use]
    pub fn padding_seconds(&self) -> f64 {
        self.padding.unwrap_or_else(|| {
            let lowest = self.freqmin.or(self.freqmax);
            lowest.map_or(0.0, |f| PADDING_PERIODS / f)
        })
    }
}

/// The status of a row ([`Measurements::status`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i64)]
pub enum Status {
    /// Measured.
    Measured = 0,
    /// No component has a trace for both events.
    NoComponent = 1,
    /// A window (or the search span around it) is not within its trace, or
    /// a pick index is not finite.
    OutsideTrace = 2,
    /// The two traces have different sampling rates (or, with
    /// [`Combine::Mean`], the components do).
    RatesDiffer = 3,
    /// Non-finite samples in a window, or in its filtered padding.
    NotFinite = 4,
    /// A window holds constant data.
    Flat = 5,
    /// The correlation peak is at the largest lag searched.
    AtLagLimit = 6,
    /// No positive correlation (no correlation at all with
    /// `allow_negative`).
    NoPeak = 7,
    /// Both picks are on one trace, so close that the search would
    /// slide the second window onto the first window's own samples.
    SameSamples = 8,
}

/// Every status code with its meaning.
pub const STATUS: [(Status, &str); 9] = [
    (Status::Measured, "measured"),
    (
        Status::NoComponent,
        "no component with a trace for both events",
    ),
    (
        Status::OutsideTrace,
        "window or lag search span outside its trace",
    ),
    (Status::RatesDiffer, "sampling rates differ"),
    (Status::NotFinite, "non-finite samples in a window"),
    (Status::Flat, "constant data in a window"),
    (Status::AtLagLimit, "correlation peak at max_lag"),
    (Status::NoPeak, "no positive correlation"),
    (
        Status::SameSamples,
        "both windows on the same samples of one trace",
    ),
];

/// The rows to measure: `trace_k[[r, j]]` is the trace of event `k` of
/// row `r` for component `j` (-1: none), `index_k[[r, j]]` the pick's
/// sample position in it (fractional). All four have the same shape
/// (rows, components). `travel_time_k` (s, one per row; 0 when `None`)
/// are the picks' travel times, for [`Measurements::dt`].
#[derive(Debug, Clone)]
pub struct Rows<'a> {
    /// Traces of event 1.
    pub trace_1: ArrayView2<'a, i64>,
    /// Pick positions (samples) of event 1.
    pub index_1: ArrayView2<'a, f64>,
    /// Traces of event 2.
    pub trace_2: ArrayView2<'a, i64>,
    /// Pick positions (samples) of event 2.
    pub index_2: ArrayView2<'a, f64>,
    /// Travel times of the picks of event 1.
    pub travel_time_1: Option<ArrayView1<'a, f64>>,
    /// Travel times of the picks of event 2.
    pub travel_time_2: Option<ArrayView1<'a, f64>>,
}

/// One value per row; NaN (or -1) where `status` is not 0.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measurements {
    /// The time (s) to add to pick 2 to align it with pick 1: the
    /// waveform at event 2 arrives `lag` after its pick, relative to event
    /// 1's arrival at its pick.
    pub lag: Vec<f64>,
    /// The differential travel time (s), `travel_time_1 - travel_time_2 -
    /// lag`.
    pub dt: Vec<f64>,
    /// The peak correlation coefficient, in [-1, 1].
    pub cc: Vec<f64>,
    /// [`Status`] code.
    pub status: Vec<i64>,
    /// Components correlated (whose windows were usable).
    pub n_components: Vec<i64>,
    /// The component chosen by [`Combine::Best`] (-1 with
    /// [`Combine::Mean`] or a failed row).
    pub component: Vec<i64>,
}

/// Whole samples of `x` (rounded half away from zero), saturated far
/// beyond any trace length so that sums of a few never overflow.
fn samples(x: f64) -> i128 {
    const BIG: f64 = 4_611_686_018_427_387_904.0; // 2^62
    x.round().clamp(-BIG, BIG) as i128
}

/// The window and search geometry at one sampling rate, in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Geometry {
    before: i128,
    after: i128,
    lag: i128,
    pad: i128,
}

impl Geometry {
    fn new(p: &Params, rate: f64, padding: f64) -> Self {
        Self {
            before: samples(p.pre * rate),
            after: samples(p.post * rate),
            lag: samples(p.max_lag * rate),
            pad: samples(padding * rate),
        }
    }

    /// Samples of a window.
    fn n(&self) -> i128 {
        self.before + self.after + 1
    }
}

/// The nearest sample of a pick position, if finite and far from overflow.
fn center(index: f64) -> Option<i64> {
    (index.is_finite() && index.abs() < 1e18).then(|| index.round() as i64)
}

/// The data around one pick of one trace (a sample `c`): the window
/// `[c - before, c + after]` and the search span, `lag` more each side,
/// filtered (with `pad` more each side where the trace has it) or
/// borrowed.
struct Slot<'a> {
    /// The sample of the trace that `data[0]` is.
    start: i128,
    data: Cow<'a, [f64]>,
    /// The window lies within the trace and is finite.
    window: std::result::Result<(), Status>,
    /// The search span lies within the trace and is finite.
    search: std::result::Result<(), Status>,
}

/// Inputs shared by the slots and rows of one call.
struct Call<'a, T> {
    traces: &'a [T],
    rates: ArrayView1<'a, f64>,
    params: &'a Params,
    padding: f64,
    /// Filters by sampling rate (bits), sorted.
    filters: Vec<(u64, Sos)>,
}

impl<'a, T: AsRef<[f64]> + Sync> Call<'a, T> {
    fn geometry(&self, trace: usize) -> Geometry {
        Geometry::new(self.params, self.rates[trace], self.padding)
    }

    fn filter(&self, rate: f64) -> Option<&Sos> {
        let k = self.filters.binary_search_by_key(&rate.to_bits(), |f| f.0);
        k.ok().map(|k| &self.filters[k].1)
    }

    /// The span `[start, end]` of trace samples a slot keeps (empty when its
    /// window is outside the trace).
    fn span(&self, trace: usize, c: i64) -> (i128, i128) {
        let g = self.geometry(trace);
        let len = self.traces[trace].as_ref().len() as i128;
        let c = i128::from(c);
        let (w0, w1) = (c - g.before, c + g.after);
        if w0 < 0 || w1 >= len {
            return (0, -1);
        }
        let extra = if self.params.filter().is_some() {
            g.lag + g.pad
        } else {
            g.lag
        };
        ((w0 - extra).max(0), (w1 + extra).min(len - 1))
    }

    fn slot(&self, trace: usize, c: i64) -> Slot<'a> {
        let g = self.geometry(trace);
        let all = self.traces[trace].as_ref();
        let (start, end) = self.span(trace, c);
        if end < start {
            return Slot {
                start,
                data: Cow::Borrowed(&[]),
                window: Err(Status::OutsideTrace),
                search: Err(Status::OutsideTrace),
            };
        }
        let raw = &all[start as usize..=end as usize];
        let data = match self.filter(self.rates[trace]) {
            None => Cow::Borrowed(raw),
            Some(sos) => {
                let mut d = raw.to_vec();
                let c = i128::from(c);
                let left = ((c - g.before - g.lag) - start).clamp(0, g.pad) as usize;
                let right = (end - (c + g.after + g.lag)).clamp(0, g.pad) as usize;
                prepare(&mut d, left, right);
                apply(sos, &mut d, self.params.zerophase);
                Cow::Owned(d)
            }
        };
        let c = i128::from(c);
        let len = all.len() as i128;
        let check = |lo: i128, hi: i128| {
            if lo < 0 || hi >= len {
                Err(Status::OutsideTrace)
            } else if data[(lo - start) as usize..=(hi - start) as usize]
                .iter()
                .all(|v| v.is_finite())
            {
                Ok(())
            } else {
                Err(Status::NotFinite)
            }
        };
        let window = check(c - g.before, c + g.after);
        let search = check(c - g.before - g.lag, c + g.after + g.lag);
        Slot {
            start,
            data,
            window,
            search,
        }
    }
}

/// Demean `d`, then taper its first `left` and last `right` samples with
/// half-cosine ramps.
fn prepare(d: &mut [f64], left: usize, right: usize) {
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.iter_mut().for_each(|v| *v -= mean);
    for (k, v) in d[..left].iter_mut().enumerate() {
        *v *= ramp(k, left);
    }
    for (k, v) in d.iter_mut().rev().take(right).enumerate() {
        *v *= ramp(k, right);
    }
}

/// A correlation function of one component of a row.
struct Function {
    component: usize,
    rate: f64,
    lag: i128,
    /// `(index_1 - c_1) - (index_2 - c_2)`, samples.
    offset: f64,
    values: Vec<f64>,
}

/// Buffers of one thread.
#[derive(Default)]
struct RowWork {
    ws: Workspace,
    functions: Vec<Function>,
    spare: Vec<Vec<f64>>,
    mean: Vec<f64>,
}

/// The result of one row.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RowResult {
    lag: f64,
    cc: f64,
    status: Status,
    n_components: i64,
    component: i64,
}

impl RowResult {
    fn failed(status: Status, n_components: usize) -> Self {
        Self {
            lag: f64::NAN,
            cc: f64::NAN,
            status,
            n_components: n_components as i64,
            component: -1,
        }
    }
}

/// The lag (s) and coefficient at the peak of `f`.
fn pick(f: &Function, allow_negative: bool) -> std::result::Result<(f64, f64), Status> {
    let v = &f.values;
    let p = peak(v, allow_negative);
    let sign = if p.negative { -1.0 } else { 1.0 };
    let k = p.index;
    let y0 = sign * v[k];
    if y0 <= 0.0 {
        return Err(Status::NoPeak);
    }
    if f.lag == 0 {
        return Ok((f.offset / f.rate, sign * y0));
    }
    if k == 0 || k == v.len() - 1 {
        return Err(Status::AtLagLimit);
    }
    let (d, value) = refine(sign * v[k - 1], y0, sign * v[k + 1]);
    let lag = (k as f64 - f.lag as f64 + d + f.offset) / f.rate;
    Ok((lag, sign * value))
}

/// How far above 1 a refined peak coefficient may reach (then clamped to
/// 1): a near-perfect match whose correlation function is not exactly a
/// cosine overshoots by much less (1e-4 in the tests).
const OVERSHOOT: f64 = 0.01;

/// The subsample offset and value of the peak `y0` between `ym` and `yp`:
/// the cosine fit, else the parabola if the cosine's peak exceeds 1 by
/// more than [`OVERSHOOT`] (the three samples are then far from a
/// cosine), else the sample itself (`y0` at 1 is an exact match at its
/// lag).
fn refine(ym: f64, y0: f64, yp: f64) -> (f64, f64) {
    for fit in [interpolate, parabolic] {
        let (d, value) = fit(ym, y0, yp);
        if value <= 1.0 + OVERSHOOT {
            return (d, value.min(1.0));
        }
    }
    (0.0, y0.min(1.0))
}

struct Measure<'a, 'r, T> {
    call: Call<'a, T>,
    rows: &'a Rows<'r>,
    keys: Vec<(usize, i64)>,
    slots: Vec<Slot<'a>>,
    plans: Plans,
}

impl<T: AsRef<[f64]> + Sync> Measure<'_, '_, T> {
    fn slot(&self, trace: usize, c: i64) -> &Slot<'_> {
        let k = self.keys.binary_search(&(trace, c));
        &self.slots[k.expect("every key of a row has a slot")]
    }

    /// The correlation function of component `j` of row `r` into
    /// `work.functions`, or why there is none.
    fn component(&self, r: usize, j: usize, work: &mut RowWork) -> std::result::Result<(), Status> {
        let rows = self.rows;
        let (t1, t2) = (rows.trace_1[[r, j]] as usize, rows.trace_2[[r, j]] as usize);
        let rate = self.call.rates[t1];
        if self.call.rates[t2] != rate {
            return Err(Status::RatesDiffer);
        }
        let (i1, i2) = (rows.index_1[[r, j]], rows.index_2[[r, j]]);
        let (Some(c1), Some(c2)) = (center(i1), center(i2)) else {
            return Err(Status::OutsideTrace);
        };
        let (s1, s2) = (self.slot(t1, c1), self.slot(t2, c2));
        s1.window?;
        s2.search?;
        let g = self.call.geometry(t1);
        // On one trace, the search reaches the template's own samples at
        // the lag c1 - c2: a perfect, meaningless match.
        if t1 == t2 && i128::from(c1).abs_diff(i128::from(c2)) <= g.lag as u128 {
            return Err(Status::SameSamples);
        }
        let n = g.n() as usize;
        let at = |s: &Slot, c: i64, back: i128| (i128::from(c) - back - s.start) as usize;
        let template = &s1.data[at(s1, c1, g.before)..][..n];
        let segment = &s2.data[at(s2, c2, g.before + g.lag)..][..n + 2 * g.lag as usize];
        let mut values = work.spare.pop().unwrap_or_default();
        let r = correlate::normalized(
            template,
            segment,
            Method::Auto,
            &self.plans,
            &mut work.ws,
            &mut values,
        );
        if r.is_err() {
            work.spare.push(values);
            return Err(Status::Flat);
        }
        work.functions.push(Function {
            component: j,
            rate,
            lag: g.lag,
            offset: (i1 - c1 as f64) - (i2 - c2 as f64),
            values,
        });
        Ok(())
    }

    fn row(&self, r: usize, work: &mut RowWork) -> RowResult {
        let rows = self.rows;
        let mut failure = None;
        let mut any = false;
        while let Some(f) = work.functions.pop() {
            work.spare.push(f.values);
        }
        for j in 0..rows.trace_1.ncols() {
            if rows.trace_1[[r, j]] < 0 || rows.trace_2[[r, j]] < 0 {
                continue;
            }
            any = true;
            if let Err(s) = self.component(r, j, work) {
                failure.get_or_insert(s);
            }
        }
        let n = work.functions.len();
        if !any {
            return RowResult::failed(Status::NoComponent, 0);
        }
        let Some(first) = work.functions.first() else {
            return RowResult::failed(failure.unwrap_or(Status::NoComponent), 0);
        };
        let negative = self.call.params.allow_negative;
        match self.call.params.combine {
            Combine::Best => {
                let mut best: Option<(f64, f64, usize)> = None;
                let mut why = None;
                for f in &work.functions {
                    match pick(f, negative) {
                        Ok((lag, cc)) => {
                            if best.is_none_or(|b| cc.abs() > b.1.abs()) {
                                best = Some((lag, cc, f.component));
                            }
                        }
                        Err(s) => {
                            why.get_or_insert(s);
                        }
                    }
                }
                match best {
                    Some((lag, cc, j)) => RowResult {
                        lag,
                        cc,
                        status: Status::Measured,
                        n_components: n as i64,
                        component: j as i64,
                    },
                    None => RowResult::failed(why.unwrap_or(Status::NoPeak), n),
                }
            }
            Combine::Mean => {
                if work.functions.iter().any(|f| f.rate != first.rate) {
                    return RowResult::failed(Status::RatesDiffer, n);
                }
                let mut mean = std::mem::take(&mut work.mean);
                mean.clear();
                mean.resize(first.values.len(), 0.0);
                for f in &work.functions {
                    add_aligned(&mut mean, &f.values, f.offset - first.offset);
                }
                let scale = 1.0 / n as f64;
                mean.iter_mut().for_each(|m| *m *= scale);
                let stacked = Function {
                    component: 0,
                    rate: first.rate,
                    lag: first.lag,
                    offset: first.offset,
                    values: mean,
                };
                let out = match pick(&stacked, negative) {
                    Ok((lag, cc)) => RowResult {
                        lag,
                        cc,
                        status: Status::Measured,
                        n_components: n as i64,
                        component: -1,
                    },
                    Err(s) => RowResult::failed(s, n),
                };
                work.mean = stacked.values;
                out
            }
        }
    }
}

/// Adds `values` to `sum` on the lag grid of `sum`: `values[l]` is at lag
/// `l + shift` samples of `sum`'s grid (components whose rounded picks
/// fall differently between samples), so `sum[l]` gets `values` at
/// `l - shift`, linearly interpolated and held at the ends. A zero shift
/// adds the values as they are.
fn add_aligned(sum: &mut [f64], values: &[f64], shift: f64) {
    if shift == 0.0 {
        sum.iter_mut().zip(values).for_each(|(m, v)| *m += v);
        return;
    }
    let last = (values.len() - 1) as f64;
    for (l, m) in sum.iter_mut().enumerate() {
        let x = (l as f64 - shift).clamp(0.0, last);
        let i = (x.floor() as usize).min(values.len() - 1);
        let w = x - i as f64;
        let next = values[(i + 1).min(values.len() - 1)];
        *m += values[i] * (1.0 - w) + next * w;
    }
}

/// `Ok` if `kept` filtered samples are at most `max`.
fn check_samples(kept: usize, max: usize) -> Result<()> {
    if kept > max {
        return Err(XcorrError::invalid(format!(
            "the filtered windows hold {kept} samples, more than the limit of {max}; \
             measure fewer pairs per call"
        )));
    }
    Ok(())
}

/// Checks the shapes and indices of `rows` against `n_traces`; returns
/// the number of rows.
fn check_rows(rows: &Rows<'_>, n_traces: usize) -> Result<usize> {
    let shape = rows.trace_1.dim();
    for (name, s) in [
        ("index_1", rows.index_1.dim()),
        ("trace_2", rows.trace_2.dim()),
        ("index_2", rows.index_2.dim()),
    ] {
        if s != shape {
            return Err(XcorrError::invalid(format!(
                "{name} has shape {s:?} but trace_1 has {shape:?}"
            )));
        }
    }
    let (n, c) = shape;
    if n.saturating_mul(c.max(1)) > MAX_ROWS {
        return Err(XcorrError::invalid(format!(
            "{n} rows of {c} components are more than the limit of {MAX_ROWS}"
        )));
    }
    for (name, t) in [
        ("travel_time_1", &rows.travel_time_1),
        ("travel_time_2", &rows.travel_time_2),
    ] {
        if let Some(t) = t {
            if t.len() != n {
                return Err(XcorrError::invalid(format!(
                    "{name} has {} values but there are {n} rows",
                    t.len()
                )));
            }
            if let Some((r, v)) = t.indexed_iter().find(|(_, v)| !v.is_finite()) {
                return Err(XcorrError::invalid(format!(
                    "{name}[{r}] is {v}; travel times must be finite"
                )));
            }
        }
    }
    for (name, t) in [("trace_1", &rows.trace_1), ("trace_2", &rows.trace_2)] {
        if let Some(((r, j), v)) = t
            .indexed_iter()
            .find(|(_, v)| **v < -1 || **v >= n_traces as i64)
        {
            return Err(XcorrError::invalid(format!(
                "{name}[{r}, {j}] is {v}, not -1 or one of the {n_traces} traces"
            )));
        }
    }
    Ok(n)
}

/// Measures the differential times of `rows` on `traces` (`rates`: one
/// sampling rate per trace, Hz), in parallel on the current rayon pool;
/// the results do not depend on the number of threads.
///
/// For each component of a row whose two traces are given: the window
/// `[pre, post]` around pick 1 (the template) is correlated with every
/// equally long window of trace 2 within `max_lag` of pick 2, each
/// demeaned and normalized (Pearson's coefficient; [`correlate`]); with a
/// filter, each pick's data (padded by `padding` where the trace allows)
/// is demeaned, tapered over the padding and filtered first. The
/// components' functions are combined ([`Combine`]), the peak is refined
/// between samples ([`correlate::interpolate`]), and the lag includes the
/// picks' offsets from their nearest samples.
///
/// # Errors
///
/// Invalid parameters, shapes, trace indices or sampling rates, a filter
/// that cannot be designed at a trace's rate, or more than
/// [`MAX_SAMPLES`] filtered samples. Bad data fails its row only
/// ([`Status`]).
pub fn measure<T: AsRef<[f64]> + Sync>(
    traces: &[T],
    rates: ArrayView1<'_, f64>,
    rows: &Rows<'_>,
    params: &Params,
) -> Result<Measurements> {
    params.validate()?;
    if rates.len() != traces.len() {
        return Err(XcorrError::invalid(format!(
            "sampling_rate has {} values but there are {} traces",
            rates.len(),
            traces.len()
        )));
    }
    if let Some((i, r)) = rates
        .iter()
        .enumerate()
        .find(|(_, r)| !(r.is_finite() && **r > 0.0))
    {
        return Err(XcorrError::invalid(format!(
            "sampling_rate[{i}] must be positive and finite, not {r}"
        )));
    }
    let n = check_rows(rows, traces.len())?;
    let mut keys = Vec::new();
    for ((t, i), (u, k)) in rows
        .trace_1
        .iter()
        .zip(&rows.index_1)
        .zip(rows.trace_2.iter().zip(&rows.index_2))
    {
        if *t >= 0
            && *u >= 0
            && let (Some(a), Some(b)) = (center(*i), center(*k))
        {
            keys.push((*t as usize, a));
            keys.push((*u as usize, b));
        }
    }
    keys.par_sort_unstable();
    keys.dedup();
    let mut call = Call {
        traces,
        rates,
        params,
        padding: params.padding_seconds(),
        filters: Vec::new(),
    };
    if let Some(spec) = params.filter() {
        let mut used: Vec<u64> = keys.iter().map(|k| rates[k.0].to_bits()).collect();
        used.sort_unstable();
        used.dedup();
        for bits in used {
            let rate = f64::from_bits(bits);
            let d = design(&spec, rate).map_err(|e| {
                XcorrError::invalid(format!("filter at sampling rate {rate} Hz: {e}"))
            })?;
            call.filters.push((bits, d.sos));
        }
        let kept = keys.iter().fold(0usize, |acc, &(t, c)| {
            let (s, e) = call.span(t, c);
            acc.saturating_add((e - s + 1).max(0) as usize)
        });
        check_samples(kept, MAX_SAMPLES)?;
    }
    let slots: Vec<Slot<'_>> = keys.par_iter().map(|&(t, c)| call.slot(t, c)).collect();
    let mut lengths: Vec<usize> = keys
        .iter()
        .zip(&slots)
        .filter(|(_, s)| s.search.is_ok())
        .filter_map(|(&(t, _), _)| {
            let g = call.geometry(t);
            let (n, lags) = (g.n() as usize, 2 * g.lag as usize + 1);
            Method::Auto.fft(n, lags).then_some(n + lags - 1)
        })
        .collect();
    lengths.sort_unstable();
    lengths.dedup();
    let m = Measure {
        call,
        rows,
        keys,
        slots,
        plans: Plans::new(lengths),
    };
    let results: Vec<RowResult> = (0..n)
        .into_par_iter()
        .map_init(RowWork::default, |work, r| m.row(r, work))
        .collect();
    let mut out = Measurements::default();
    for (r, res) in results.iter().enumerate() {
        let tt = |t: &Option<ArrayView1<'_, f64>>| t.as_ref().map_or(0.0, |t| t[r]);
        out.lag.push(res.lag);
        out.dt
            .push(tt(&rows.travel_time_1) - tt(&rows.travel_time_2) - res.lag);
        out.cc.push(res.cc);
        out.status.push(res.status as i64);
        out.n_components.push(res.n_components);
        out.component.push(res.component);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2, array};
    use proptest::prelude::*;

    /// A Gabor wavelet of `freq` Hz centred at `t0` s, sampled at `rate`
    /// Hz for `n` samples, plus `noise` times a deterministic noise.
    fn wavelet(n: usize, rate: f64, t0: f64, freq: f64, noise: f64, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|k| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let r = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                let t = k as f64 / rate - t0;
                (-(t * freq / 0.6).powi(2)).exp() * (2.0 * std::f64::consts::PI * freq * t).cos()
                    + noise * r
            })
            .collect()
    }

    struct Case {
        traces: Vec<Vec<f64>>,
        rates: Vec<f64>,
        t1: Array2<i64>,
        i1: Array2<f64>,
        t2: Array2<i64>,
        i2: Array2<f64>,
        tt: Option<(Array1<f64>, Array1<f64>)>,
    }

    impl Case {
        /// One row pairing trace 0 (pick `i1`) with trace 1 (pick `i2`).
        fn pair(a: Vec<f64>, b: Vec<f64>, rate: f64, i1: f64, i2: f64) -> Self {
            Self {
                traces: vec![a, b],
                rates: vec![rate, rate],
                t1: array![[0]],
                i1: array![[i1]],
                t2: array![[1]],
                i2: array![[i2]],
                tt: None,
            }
        }

        fn rows(&self) -> Rows<'_> {
            Rows {
                trace_1: self.t1.view(),
                index_1: self.i1.view(),
                trace_2: self.t2.view(),
                index_2: self.i2.view(),
                travel_time_1: self.tt.as_ref().map(|t| t.0.view()),
                travel_time_2: self.tt.as_ref().map(|t| t.1.view()),
            }
        }

        fn run(&self, p: &Params) -> Result<Measurements> {
            measure(
                &self.traces,
                Array1::from(self.rates.clone()).view(),
                &self.rows(),
                p,
            )
        }
    }

    fn params() -> Params {
        Params {
            pre: 0.5,
            post: 0.5,
            max_lag: 0.2,
            ..Params::default()
        }
    }

    #[test]
    fn recovers_a_subsample_shift() {
        let rate = 100.0;
        // Event 2 arrives 0.0137 s (1.37 samples) after its pick.
        let a = wavelet(400, rate, 2.0, 5.0, 0.02, 1);
        let b = wavelet(400, rate, 2.0137, 5.0, 0.02, 2);
        let mut case = Case::pair(a, b, rate, 200.0, 200.0);
        case.tt = Some((array![3.0], array![2.5]));
        let m = case.run(&params()).unwrap();
        assert_eq!(m.status, vec![0]);
        assert!((m.lag[0] - 0.0137).abs() < 0.05 / rate, "{}", m.lag[0]);
        assert!(m.cc[0] > 0.99 && m.cc[0] <= 1.0);
        assert_relative_eq!(m.dt[0], 0.5 - m.lag[0], epsilon = 1e-12);
        assert_eq!((m.n_components[0], m.component[0]), (1, -1));
        // Fractional picks count: the same arrival, picked 0.3 sample later
        // at event 2, needs 0.3 sample less correction.
        case.i2[[0, 0]] = 200.3;
        let later = case.run(&params()).unwrap();
        assert_relative_eq!(later.lag[0], m.lag[0] - 0.3 / rate, epsilon = 1e-9);
        // The reverse pair gives the opposite lag.
        let swapped = Case::pair(
            case.traces[1].clone(),
            case.traces[0].clone(),
            rate,
            200.0,
            200.0,
        );
        let back = swapped.run(&params()).unwrap();
        assert!(
            (back.lag[0] + 0.0137).abs() < 0.05 / rate,
            "{}",
            back.lag[0]
        );
    }

    #[test]
    fn filtered_and_long_windows() {
        let rate = 100.0;
        let a = wavelet(3000, rate, 15.0, 4.0, 0.05, 3);
        let b = wavelet(3000, rate, 15.0 - 0.0421, 4.0, 0.05, 4);
        let case = Case::pair(a, b, rate, 1500.0, 1500.0);
        let filtered = Params {
            freqmin: Some(1.0),
            freqmax: Some(10.0),
            ..params()
        };
        let m = case.run(&filtered).unwrap();
        assert_eq!(m.status, vec![0]);
        assert!((m.lag[0] + 0.0421).abs() < 0.05 / rate, "{}", m.lag[0]);
        // Highpass, lowpass and causal filters, and long windows (the FFT:
        // 1201 samples times 401 lags).
        for p in [
            Params {
                freqmin: Some(1.0),
                ..params()
            },
            Params {
                freqmax: Some(10.0),
                zerophase: false,
                padding: Some(2.0),
                ..params()
            },
            Params {
                pre: 6.0,
                post: 6.0,
                max_lag: 2.0,
                ..params()
            },
        ] {
            let m = case.run(&p).unwrap();
            assert_eq!(m.status, vec![0], "{p:?}");
            assert!((m.lag[0] + 0.0421).abs() < 0.1 / rate, "{p:?} {}", m.lag[0]);
        }
        assert!(Method::Auto.fft(1201, 401));
    }

    #[test]
    fn components_mean_and_best() {
        let rate = 50.0;
        let clean = |t0, seed| wavelet(300, rate, t0, 3.0, 0.01, seed);
        let noise = |seed| wavelet(300, rate, -100.0, 3.0, 1.0, seed);
        // Component 0 clean, component 1 noise only, component 2 absent.
        let traces = vec![clean(3.0, 1), noise(2), clean(3.04, 3), noise(4)];
        let case = Case {
            traces,
            rates: vec![rate; 4],
            t1: array![[0, 1, -1]],
            i1: array![[150.0, 150.0, 150.0]],
            t2: array![[2, 3, 2]],
            i2: array![[150.0, 150.0, 150.0]],
            tt: None,
        };
        let mean = case.run(&params()).unwrap();
        let best = case
            .run(&Params {
                combine: Combine::Best,
                ..params()
            })
            .unwrap();
        assert_eq!((mean.status[0], best.status[0]), (0, 0));
        assert_eq!((mean.n_components[0], best.n_components[0]), (2, 2));
        assert_eq!((mean.component[0], best.component[0]), (-1, 0));
        assert!(
            best.cc[0] > 0.99 && mean.cc[0] < 0.75,
            "{} {}",
            best.cc[0],
            mean.cc[0]
        );
        assert!((best.lag[0] - 0.04).abs() < 0.05 / rate);
        // (The noise-only component drags the mean's peak by a fraction of
        // a sample.)
        assert!((mean.lag[0] - 0.04).abs() < 1.0 / rate);
    }

    #[test]
    fn refinement_stays_within_a_coefficient() {
        // A cosine through these overshoots 1 (1.17); the parabola is
        // used.
        assert!(interpolate(-0.474, 0.28, -0.078).1 > 1.1);
        let (d, v) = refine(-0.474, 0.28, -0.078);
        assert!(v < 0.3 && d.abs() <= 0.5, "{d} {v}");
        assert_eq!((d, v), parabolic(-0.474, 0.28, -0.078));
        // Both fits overshoot: an exact match stays at its sample.
        assert_eq!(refine(0.2, 1.0, 0.9), (0.0, 1.0));
        // A true cosine peak is kept as it is.
        let w = 0.3_f64;
        let y = |k: f64| (w * (k - 0.2)).cos() * 0.8;
        let (d, v) = refine(y(-1.0), y(0.0), y(1.0));
        assert!((d - 0.2).abs() < 1e-12 && (v - 0.8).abs() < 1e-12);
    }

    #[test]
    fn components_on_shifted_lag_grids() {
        // values[l] is at lag l + shift of the sum's grid.
        let values = [0.0, 1.0, 2.0, 3.0];
        let mut sum = [0.0; 4];
        add_aligned(&mut sum, &values, 0.5);
        assert_eq!(sum, [0.0, 0.5, 1.5, 2.5]);
        let mut sum = [0.0; 4];
        add_aligned(&mut sum, &values, -1.25);
        assert_eq!(sum, [1.25, 2.25, 3.0, 3.0]);
        // Components whose traces start 0.9 samples apart, so that the
        // same pick times round to different samples: the same 5 Hz
        // wavelet arrives 0.45 samples before the pick of event 1 and
        // 0.45 samples after that of event 2 on both components, which
        // therefore agree on a lag of 0.9 samples. Unaligned, their
        // correlation functions peak 1.8 samples apart.
        let rate = 100.0;
        let at = |t0| wavelet(400, rate, t0, 5.0, 0.0, 1);
        let case = Case {
            traces: vec![at(2.0), at(2.0), at(1.991), at(2.009)],
            rates: vec![rate; 4],
            t1: array![[0, 2]],
            i1: array![[200.45, 199.55]],
            t2: array![[1, 3]],
            i2: array![[199.55, 200.45]],
            tt: None,
        };
        let mean = case.run(&params()).unwrap();
        let best = case
            .run(&Params {
                combine: Combine::Best,
                ..params()
            })
            .unwrap();
        assert_eq!((mean.status[0], best.status[0]), (0, 0));
        assert!(mean.cc[0] > 0.99, "{}", mean.cc[0]);
        assert!((mean.lag[0] - 0.009).abs() < 0.05 / rate, "{}", mean.lag[0]);
        assert!((best.lag[0] - 0.009).abs() < 0.05 / rate, "{}", best.lag[0]);
    }

    #[test]
    fn statuses() {
        let rate = 20.0;
        let a = wavelet(200, rate, 5.0, 2.0, 0.01, 1);
        let b = wavelet(200, rate, 5.1, 2.0, 0.01, 2);
        let status = |case: &Case, p: &Params| case.run(p).unwrap().status[0];
        let p = params();
        let base = Case::pair(a.clone(), b.clone(), rate, 100.0, 100.0);
        assert_eq!(status(&base, &p), 0);
        // No component.
        let mut c = Case::pair(a.clone(), b.clone(), rate, 100.0, 100.0);
        c.t2[[0, 0]] = -1;
        assert_eq!(status(&c, &p), Status::NoComponent as i64);
        // Outside: the window, the search span, a NaN pick.
        for (i1, i2) in [
            (5.0, 100.0),
            (100.0, 197.0),
            (f64::NAN, 100.0),
            (1e30, 100.0),
        ] {
            let c = Case::pair(a.clone(), b.clone(), rate, i1, i2);
            assert_eq!(status(&c, &p), Status::OutsideTrace as i64, "{i1} {i2}");
        }
        // Rates differ.
        let mut c = Case::pair(a.clone(), b.clone(), rate, 100.0, 100.0);
        c.rates[1] = 2.0 * rate;
        assert_eq!(status(&c, &p), Status::RatesDiffer as i64);
        // NaN in the window; with a filter, NaN in the padding too.
        let mut nan = b.clone();
        nan[100] = f64::NAN;
        let c = Case::pair(a.clone(), nan, rate, 100.0, 100.0);
        assert_eq!(status(&c, &p), Status::NotFinite as i64);
        let mut nan = a.clone();
        nan[80] = f64::NAN;
        let c = Case::pair(nan.clone(), b.clone(), rate, 100.0, 100.0);
        assert_eq!(status(&c, &p), 0);
        let filtered = Params {
            freqmin: Some(1.0),
            ..params()
        };
        assert_eq!(status(&c, &filtered), Status::NotFinite as i64);
        let c = Case::pair(b.clone(), nan, rate, 100.0, 100.0);
        assert_eq!(status(&c, &filtered), Status::NotFinite as i64);
        // Flat.
        let c = Case::pair(vec![1.0; 200], b.clone(), rate, 100.0, 100.0);
        assert_eq!(status(&c, &p), Status::Flat as i64);
        // Peak at the lag limit (a 0.5 s shift, 0.2 s searched).
        let far = wavelet(200, rate, 5.25, 2.0, 0.01, 2);
        let c = Case::pair(a.clone(), far, rate, 100.0, 100.0);
        assert_eq!(status(&c, &p), Status::AtLagLimit as i64);
        // A reversed polarity: no positive peak within one sample, unless
        // negative peaks count.
        let tight = Params {
            max_lag: 0.05,
            ..params()
        };
        let flipped = flipped_wavelet(&a);
        let c = Case::pair(a.clone(), flipped.clone(), rate, 100.0, 100.0);
        assert_eq!(status(&c, &tight), Status::NoPeak as i64);
        let neg = c
            .run(&Params {
                allow_negative: true,
                ..tight.clone()
            })
            .unwrap();
        assert_eq!(neg.status[0], 0);
        assert!(neg.cc[0] < -0.99);
        assert!(neg.lag[0].abs() < 1e-3 / rate, "{}", neg.lag[0]);
        // Best of failing components: the first failure.
        let mut c = Case::pair(a.clone(), flipped, rate, 100.0, 100.0);
        c.traces.push(wavelet(200, rate, 5.25, 2.0, 0.01, 7));
        c.t1 = array![[0, 0]];
        c.i1 = array![[100.0, 100.0]];
        c.t2 = array![[1, 2]];
        c.i2 = array![[100.0, 100.0]];
        c.rates.push(rate);
        let best = Params {
            combine: Combine::Best,
            ..tight
        };
        assert_eq!(status(&c, &best), Status::NoPeak as i64);
        // Mean of components at different rates.
        c.traces.push(c.traces[2].clone());
        c.rates[2] = 2.0 * rate;
        c.rates.push(2.0 * rate);
        c.t1 = array![[0, 2]];
        c.t2 = array![[1, 3]];
        assert_eq!(status(&c, &p), Status::RatesDiffer as i64);
        // All components failing: the first component's reason.
        c.t1 = array![[0, 0]];
        c.i1 = array![[f64::NAN, 100.0]];
        assert_eq!(status(&c, &p), Status::OutsideTrace as i64);
        // Two picks on one trace, closer than the search: the second
        // window could slide onto the first's own samples.
        let mut one = Case::pair(a.clone(), a.clone(), rate, 100.0, 103.0);
        one.t2 = array![[0]];
        assert_eq!(status(&one, &p), Status::SameSamples as i64);
        let lag = p.max_lag * rate;
        one.i2 = array![[100.0 + lag + 1.0]];
        assert_ne!(status(&one, &p), Status::SameSamples as i64);
        assert_eq!(STATUS.len(), 9);
        for (k, (s, _)) in STATUS.iter().enumerate() {
            assert_eq!(*s as i64, k as i64);
        }
    }

    fn flipped_wavelet(b: &[f64]) -> Vec<f64> {
        b.iter().map(|v| -v).collect()
    }

    #[test]
    fn zero_max_lag_measures_at_the_picks() {
        let rate = 10.0;
        let a = wavelet(100, rate, 5.0, 1.0, 0.0, 1);
        let mut case = Case::pair(a.clone(), a, rate, 50.0, 50.2);
        let m = case
            .run(&Params {
                max_lag: 0.0,
                ..params()
            })
            .unwrap();
        assert_eq!(m.status, vec![0]);
        assert_relative_eq!(m.lag[0], -0.02, epsilon = 1e-12);
        assert_relative_eq!(m.cc[0], 1.0, epsilon = 1e-12);
        case.traces[1].iter_mut().for_each(|v| *v = -*v);
        let m = case
            .run(&Params {
                max_lag: 0.0,
                ..params()
            })
            .unwrap();
        assert_eq!(m.status, vec![Status::NoPeak as i64]);
    }

    #[test]
    fn same_results_for_any_thread_count() {
        let rate = 40.0;
        let traces: Vec<Vec<f64>> = (0..12)
            .map(|k| wavelet(600, rate, 7.0 + 0.01 * k as f64, 3.0, 0.2, k))
            .collect();
        let n = 200;
        let t1 = Array2::from_shape_fn((n, 2), |(r, j)| ((r + j) % 12) as i64);
        let t2 = Array2::from_shape_fn((n, 2), |(r, j)| ((r * 7 + j + 1) % 12) as i64);
        let i1 = Array2::from_shape_fn((n, 2), |(r, _)| 280.0 + (r % 3) as f64 * 0.3);
        let i2 = Array2::from_shape_fn((n, 2), |(r, _)| 281.0 - (r % 5) as f64 * 0.2);
        let case = Case {
            traces,
            rates: vec![rate; 12],
            t1,
            i1,
            t2,
            i2,
            tt: None,
        };
        let p = Params {
            freqmin: Some(1.0),
            freqmax: Some(8.0),
            ..params()
        };
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| case.run(&p).unwrap())
        };
        let one = run(1);
        assert!(one.status.iter().filter(|&&s| s == 0).count() > n / 2);
        for threads in [2, 4, 8] {
            let many = run(threads);
            assert_eq!(
                (one.lag.len(), one.status.clone(), one.component.clone()),
                (many.lag.len(), many.status.clone(), many.component.clone())
            );
            for (a, b) in one
                .lag
                .iter()
                .zip(&many.lag)
                .chain(one.cc.iter().zip(&many.cc))
            {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn errors() {
        let a = wavelet(100, 10.0, 5.0, 1.0, 0.0, 1);
        let case = Case::pair(a.clone(), a.clone(), 10.0, 50.0, 50.0);
        let err = |case: &Case, p: &Params| case.run(p).unwrap_err().to_string();
        for (p, msg) in [
            (
                Params {
                    pre: -1.0,
                    ..params()
                },
                "pre must be",
            ),
            (
                Params {
                    post: f64::NAN,
                    ..params()
                },
                "post must be",
            ),
            (
                Params {
                    max_lag: f64::INFINITY,
                    ..params()
                },
                "max_lag must be",
            ),
            (
                Params {
                    pre: 0.0,
                    post: 0.0,
                    ..params()
                },
                "not both be 0",
            ),
            (
                Params {
                    padding: Some(-1.0),
                    ..params()
                },
                "padding must be",
            ),
            (
                Params {
                    freqmin: Some(0.0),
                    ..params()
                },
                "freqmin must be",
            ),
            (
                Params {
                    freqmax: Some(f64::NAN),
                    ..params()
                },
                "freqmax must be",
            ),
            (
                Params {
                    freqmin: Some(3.0),
                    freqmax: Some(2.0),
                    ..params()
                },
                "must be below freqmax",
            ),
            (
                Params {
                    corners: 0,
                    ..params()
                },
                "corners must be",
            ),
            // Highpass above Nyquist at 10 Hz.
            (
                Params {
                    freqmin: Some(6.0),
                    ..params()
                },
                "filter at sampling rate 10 Hz",
            ),
        ] {
            assert!(err(&case, &p).contains(msg), "{msg}: {}", err(&case, &p));
        }
        let p = params();
        let mut c = Case::pair(a.clone(), a.clone(), 10.0, 50.0, 50.0);
        c.rates.pop();
        assert!(err(&c, &p).contains("sampling_rate has 1 values"));
        c.rates = vec![10.0, 0.0];
        assert!(err(&c, &p).contains("sampling_rate[1] must be positive"));
        let mut c = Case::pair(a.clone(), a.clone(), 10.0, 50.0, 50.0);
        c.i2 = array![[1.0, 2.0]];
        assert!(err(&c, &p).contains("index_2 has shape (1, 2)"));
        let mut c = Case::pair(a.clone(), a.clone(), 10.0, 50.0, 50.0);
        c.t2 = array![[2]];
        assert!(err(&c, &p).contains("trace_2[0, 0] is 2"));
        c.t2 = array![[-2]];
        assert!(err(&c, &p).contains("trace_2[0, 0] is -2"));
        let mut c = Case::pair(a.clone(), a, 10.0, 50.0, 50.0);
        c.tt = Some((array![1.0, 2.0], array![1.0, 2.0]));
        assert!(err(&c, &p).contains("travel_time_1 has 2 values"));
        assert!(
            check_samples(10, 9)
                .unwrap_err()
                .to_string()
                .contains("10 samples")
        );
        assert!(check_samples(9, 9).is_ok());
    }

    #[test]
    fn parameters() {
        let p = Params::default();
        assert!(p.validate().is_ok());
        assert_eq!(p.filter(), None);
        assert_relative_eq!(p.padding_seconds(), 0.0);
        let bp = Params {
            freqmin: Some(2.0),
            freqmax: Some(8.0),
            ..Params::default()
        };
        assert_relative_eq!(bp.padding_seconds(), 1.5);
        assert_eq!(bp.filter().unwrap().band, Band::Bandpass(2.0, 8.0));
        let lp = Params {
            freqmax: Some(4.0),
            padding: Some(0.1),
            ..Params::default()
        };
        assert_eq!(lp.filter().unwrap().band, Band::Lowpass(4.0));
        assert_relative_eq!(lp.padding_seconds(), 0.1);
        assert_relative_eq!(
            Params {
                freqmax: Some(4.0),
                ..Params::default()
            }
            .padding_seconds(),
            0.75
        );
        for name in Combine::NAMES {
            assert_eq!(Combine::from_name(name).unwrap().name(), name);
        }
        assert!(Combine::from_name("max").is_err());
        assert_eq!(samples(1e300), 1 << 62);
        assert_eq!(samples(-2.5), -3);
        assert_eq!(center(f64::INFINITY), None);
        assert_eq!(center(2.5), Some(3));
        let empty = Case {
            traces: Vec::<Vec<f64>>::new(),
            rates: vec![],
            t1: Array2::zeros((0, 1)),
            i1: Array2::zeros((0, 1)),
            t2: Array2::zeros((0, 1)),
            i2: Array2::zeros((0, 1)),
            tt: None,
        };
        assert_eq!(empty.run(&p).unwrap(), Measurements::default());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn shift_is_recovered(
            shift in -0.15..0.15f64,
            pick in -0.5..0.5f64,
            freq in 2.0..6.0f64,
            seed in 0u64..1000,
        ) {
            let rate = 100.0;
            let a = wavelet(500, rate, 2.5, freq, 0.01, seed);
            let b = wavelet(500, rate, 2.5 + shift, freq, 0.01, seed + 1);
            let case = Case::pair(a, b, rate, 250.0, 250.0 + pick);
            let m = case.run(&params()).unwrap();
            prop_assert_eq!(m.status[0], 0);
            let want = shift - pick / rate;
            prop_assert!((m.lag[0] - want).abs() < 0.05 / rate, "{} {}", m.lag[0], want);
        }

        #[test]
        fn any_input_gives_a_result_or_an_error(
            data in prop::collection::vec(prop_oneof![
                -1e6..1e6f64, Just(f64::NAN), Just(f64::INFINITY), Just(0.0)
            ], 0..80),
            rate in prop_oneof![0.5..200.0f64, Just(0.0), Just(f64::NAN)],
            i1 in prop_oneof![-10.0..90.0f64, Just(f64::NAN)],
            i2 in -10.0..90.0f64,
            pre in 0.0..2.0f64,
            max_lag in 0.0..1.0f64,
            filtered in any::<bool>(),
            combine in prop_oneof![Just(Combine::Mean), Just(Combine::Best)],
        ) {
            let case = Case::pair(data.clone(), data, rate, i1, i2);
            let p = Params {
                pre,
                post: 0.3,
                max_lag,
                freqmax: filtered.then_some(0.2 * rate),
                combine,
                ..Params::default()
            };
            if let Ok(m) = case.run(&p) {
                prop_assert_eq!(m.status.len(), 1);
                let ok = m.status[0] == 0;
                prop_assert_eq!(ok, m.cc[0].is_finite());
                prop_assert!(!ok || (m.cc[0].abs() <= 1.0 && m.lag[0].is_finite()));
            }
        }
    }
}
