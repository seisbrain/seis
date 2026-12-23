//! Differential tests against SeisBench 0.13.0: the cases of
//! `tests/data/seisbench_cases.txt` (written by `make_fixtures.py`) are
//! messy streams that SeisBench annotated and classified with a stand-in
//! network, `y = x^2 / (1 + x^2)` of input channel `k % channels` for class
//! `k`. The same network runs here, so every difference is the pipeline's.
//!
//! Tolerances: the times, lengths and number of annotations, and every pick
//! and detection, must be exact. Annotation values may differ by 2e-6: the
//! window means and standard deviations are accumulated in float64 here
//! and by PyTorch's own reductions there, which can round the normalised
//! samples (float32) one unit apart; resampling by Fourier transform runs
//! in float64 here where SciPy keeps float32 data in float32.

use std::borrow::Cow;
use std::collections::HashMap;

use ndarray::{Array3, ArrayView3};
use seis_ml::annotate::annotate;
use seis_ml::classify::{self, Kind, Rule};
use seis_ml::pieces::Picker;
use seis_ml::spec::{AnnotateParams, Bandpass, ModelSpec, Norm, NormAxes, Stacking};
use seis_ml::stream::{Trace, TraceId};
use seis_ml::{Network, Result};

/// The stand-in network of the fixtures.
struct Fake {
    channels: usize,
    samples: usize,
    classes: usize,
    parallel: bool,
}

impl Network for Fake {
    fn channels(&self) -> usize {
        self.channels
    }
    fn samples(&self) -> usize {
        self.samples
    }
    fn classes(&self) -> usize {
        self.classes
    }
    fn run(&self, x: ArrayView3<'_, f32>) -> Result<Array3<f32>> {
        let (b, _, n) = x.dim();
        Ok(Array3::from_shape_fn((b, self.classes, n), |(i, k, j)| {
            let v = x[[i, k % self.channels, j]];
            let y = v * v;
            y / (1.0 + y)
        }))
    }
    fn parallel(&self) -> bool {
        self.parallel
    }
    fn batch_size(&self) -> usize {
        3
    }
}

#[derive(Debug, Default)]
struct Case {
    name: String,
    labels: Vec<String>,
    classes: usize,
    spec: Option<ModelSpec>,
    params: Option<AnnotateParams>,
    notes: HashMap<String, bool>,
    ids: Vec<TraceId>,
    traces: Vec<(usize, i64, f64, i32, f64, Vec<f64>)>,
    annotations: Vec<(String, usize, i64, f64, Vec<f32>)>,
    rules: Vec<Rule>,
    picks: Vec<String>,
}

fn parse() -> Vec<Case> {
    let text = include_str!("data/seisbench_cases.txt");
    let mut cases: Vec<Case> = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let mut f = line.split(' ');
        let tag = f.next().unwrap();
        let f: Vec<&str> = f.collect();
        let loc = |s: &str| {
            if s == "-" {
                String::new()
            } else {
                s.to_string()
            }
        };
        if tag == "case" {
            cases.push(Case {
                name: f[0].into(),
                labels: f[2].split(',').map(str::to_string).collect(),
                classes: f[2].split(',').count(),
                ..Case::default()
            });
            continue;
        }
        let c = cases.last_mut().unwrap();
        match tag {
            "spec" => {
                c.spec = Some(ModelSpec {
                    component_order: f[0].into(),
                    in_samples: f[1].parse().unwrap(),
                    sampling_rate: f[2].parse().unwrap(),
                    norm: if f[3] == "std" { Norm::Std } else { Norm::Peak },
                    norm_axes: if f[4] == "window" {
                        NormAxes::Window
                    } else {
                        NormAxes::Channel
                    },
                    taper: f[5] == "1",
                    filter: (f[6] != "none").then(|| Bandpass {
                        freqmin: f[6].parse().unwrap(),
                        freqmax: f[7].parse().unwrap(),
                        corners: f[8].parse().unwrap(),
                        zerophase: f[9] == "1",
                    }),
                });
            }
            "params" => {
                let in_samples = c.spec.as_ref().unwrap().in_samples;
                c.params = Some(AnnotateParams {
                    overlap: AnnotateParams::overlap_samples(f[0].parse().unwrap(), in_samples)
                        .unwrap(),
                    blinding: (f[1].parse().unwrap(), f[2].parse().unwrap()),
                    stacking: Stacking::from_name(f[3]).unwrap(),
                    strict: f[4] == "1",
                    flexible_horizontal_components: f[5] == "1",
                    zerophase_resample: true,
                    batch_size: 4,
                });
            }
            "notes" => {
                for kv in f {
                    let (k, v) = kv.split_once('=').unwrap();
                    c.notes.insert(k.into(), v == "1");
                }
            }
            "trace" => {
                let id = TraceId {
                    network: f[0].into(),
                    station: f[1].into(),
                    location: loc(f[2]),
                    channel: f[3].into(),
                };
                let k = c.ids.iter().position(|i| *i == id).unwrap_or_else(|| {
                    c.ids.push(id);
                    c.ids.len() - 1
                });
                c.traces.push((
                    k,
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                    f[6].parse().unwrap(),
                    f[7].parse().unwrap(),
                    f[8..].iter().map(|v| v.parse().unwrap()).collect(),
                ));
            }
            "annotation" => {
                let n: usize = f[6].parse().unwrap();
                let data: Vec<f32> = f[7..].iter().map(|v| v.parse().unwrap()).collect();
                assert_eq!(data.len(), n);
                c.annotations.push((
                    format!("{}.{}.{}", f[0], f[1], loc(f[2])),
                    f[3].parse().unwrap(),
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                    data,
                ));
            }
            "rule" => c.rules.push(Rule {
                label: f[0].parse().unwrap(),
                threshold: f[1].parse().unwrap(),
                kind: if f[2] == "pick" {
                    Kind::Pick
                } else {
                    Kind::Detection
                },
            }),
            "pick" | "detection" => c.picks.push(line.to_string()),
            _ => panic!("unknown line {tag}"),
        }
    }
    cases
}

fn traces(c: &Case) -> Vec<Trace<'_>> {
    c.traces
        .iter()
        .map(|(id, start, sr, dtype, calib, data)| Trace {
            id: *id,
            start: *start,
            sampling_rate: *sr,
            data: Cow::Borrowed(data),
            dtype: *dtype,
            calib: *calib,
        })
        .collect()
}

/// A pick or detection: kind, instrument, phase, start, end, peak time
/// (start for detections), peak value.
type Row = (String, String, String, i64, i64, i64, f32);

fn sorted(mut rows: Vec<Row>) -> Vec<Row> {
    rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
    rows
}

fn expected(c: &Case) -> Vec<Row> {
    sorted(
        c.picks
            .iter()
            .map(|l| {
                let f: Vec<&str> = l.split(' ').collect();
                if f[0] == "pick" {
                    let n = |i: usize| f[i].parse::<i64>().unwrap();
                    (
                        "pick".into(),
                        f[1].into(),
                        f[2].into(),
                        n(3),
                        n(4),
                        n(5),
                        f[6].parse().unwrap(),
                    )
                } else {
                    let n = |i: usize| f[i].parse::<i64>().unwrap();
                    (
                        "detection".into(),
                        f[1].into(),
                        String::new(),
                        n(2),
                        n(3),
                        n(2),
                        f[4].parse().unwrap(),
                    )
                }
            })
            .collect(),
    )
}

fn found(c: &Case, ann: &[seis_ml::Annotation]) -> Vec<Row> {
    let views: Vec<classify::Trace<'_>> = ann
        .iter()
        .map(|a| classify::Trace {
            label: a.label,
            start: a.start,
            sampling_rate: a.sampling_rate,
            data: &a.data,
        })
        .collect();
    let found: Vec<classify::Found> = (classify::classify(&views, &c.rules).unwrap())
        .into_iter()
        .map(|f| classify::Found {
            trace: ann[f.trace].id,
            ..f
        })
        .collect();
    rows(c, &found)
}

/// What SeisBench's results name.
fn station(id: &TraceId) -> String {
    format!("{}.{}.{}", id.network, id.station, id.location)
}

/// Picks and detections, whose trace is the position of an id, as rows.
fn rows(c: &Case, found: &[classify::Found]) -> Vec<Row> {
    let rows = found
        .iter()
        .map(|f| {
            let inst = station(&c.ids[f.trace]);
            let r = c.rules[f.rule];
            match r.kind {
                Kind::Pick => {
                    let phase = c.labels[r.label].clone();
                    let row: Row = (
                        "pick".into(),
                        inst,
                        phase,
                        f.start,
                        f.end,
                        f.peak,
                        f.peak_value,
                    );
                    row
                }
                Kind::Detection => (
                    "detection".into(),
                    inst,
                    String::new(),
                    f.start,
                    f.end,
                    f.peak,
                    f.peak_value,
                ),
            }
        })
        .collect();
    sorted(rows)
}

fn check(c: &Case, parallel: bool) {
    let spec = c.spec.as_ref().unwrap();
    let params = c.params.as_ref().unwrap();
    let net = Fake {
        channels: spec.channels(),
        samples: spec.in_samples,
        classes: c.classes,
        parallel,
    };
    let out = annotate(traces(c), &c.ids, &[], spec, params, &net)
        .unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(
        out.annotations.len(),
        c.annotations.len(),
        "{}: number of annotations",
        c.name
    );
    for (k, (a, (inst, label, start, sr, data))) in
        out.annotations.iter().zip(&c.annotations).enumerate()
    {
        let what = format!("{} annotation {k}", c.name);
        assert_eq!(station(&c.ids[a.id]), *inst, "{what}");
        assert_eq!(a.label, *label, "{what}");
        assert_eq!(a.start, *start, "{what}: start");
        assert_eq!(a.sampling_rate, *sr, "{what}");
        assert_eq!(a.data.len(), data.len(), "{what}: length");
        for (i, (x, y)) in a.data.iter().zip(data).enumerate() {
            assert!(
                (x.is_nan() && y.is_nan()) || (x - y).abs() <= 2e-6,
                "{what} sample {i}: {x} vs {y}"
            );
        }
    }
    let notes = &out.notes;
    assert_eq!(notes.short_fragments, c.notes["short"], "{}: short", c.name);
    assert_eq!(
        !notes.mismatching_records.is_empty(),
        c.notes["mismatch"],
        "{}: mismatch",
        c.name
    );
    assert_eq!(notes.became_highpass, c.notes["highpass"], "{}", c.name);
    assert_eq!(
        !notes.both_horizontals.is_empty(),
        c.notes["both"],
        "{}: both",
        c.name
    );
    // Picks from SeisBench's own annotations, to test the trigger alone,
    // and from ours.
    let theirs: Vec<seis_ml::Annotation> = c
        .annotations
        .iter()
        .map(|(inst, label, start, sr, data)| seis_ml::Annotation {
            id: c.ids.iter().position(|i| station(i) == *inst).unwrap(),
            label: *label,
            start: *start,
            sampling_rate: *sr,
            data: data.clone(),
        })
        .collect();
    let want = expected(c);
    assert_eq!(found(c, &theirs), want, "{}: picks", c.name);
    assert_same(&found(c, &out.annotations), &want, &c.name);
}

/// The same times, and peak values within the annotations' tolerance.
fn assert_same(ours: &[Row], theirs: &[Row], case: &str) {
    let times = |r: &Row| (r.0.clone(), r.1.clone(), r.2.clone(), r.3, r.4, r.5);
    let of = |rows: &[Row]| rows.iter().map(times).collect::<Vec<_>>();
    assert_eq!(of(ours), of(theirs), "{case}");
    for (a, b) in ours.iter().zip(theirs) {
        assert!((a.6 - b.6).abs() <= 2e-6, "{case}: {a:?} vs {b:?}");
    }
}

#[test]
fn matches_seisbench() {
    let cases = parse();
    assert_eq!(cases.len(), 22);
    for c in &cases {
        check(c, true);
    }
}

/// SeisBench's picks come out of pieces of any size.
#[test]
fn pieces_match_too() {
    for c in parse() {
        let (spec, params) = (c.spec.as_ref().unwrap(), c.params.as_ref().unwrap());
        let net = Fake {
            channels: spec.channels(),
            samples: spec.in_samples,
            classes: c.classes,
            parallel: true,
        };
        let spans: Vec<_> = traces(&c).iter().map(Trace::span).collect();
        let dtypes: Vec<i32> = c.traces.iter().map(|t| t.3).collect();
        for longest in [1, 3 * spec.in_samples, usize::MAX] {
            let mut picker = Picker::new(
                spans.clone(),
                &dtypes,
                &c.ids,
                &[],
                spec,
                params,
                &c.rules,
                &net,
                longest,
            )
            .unwrap();
            while let Some(reads) = picker.next().unwrap() {
                let samples = (reads.iter())
                    .map(|r| Cow::Borrowed(&c.traces[r.trace].5[r.first..r.first + r.count]))
                    .collect();
                picker.give(samples).unwrap();
            }
            let (found, _) = picker.finish();
            assert_same(&rows(&c, &found), &expected(&c), &c.name);
        }
    }
}

#[test]
fn batched_engines_match_too() {
    for c in parse()
        .iter()
        .filter(|c| c.name.starts_with("eqt") || c.name == "gaps")
    {
        check(c, false);
    }
}

/// The annotations do not depend on the number of threads.
#[test]
fn any_number_of_threads_gives_the_same() {
    let cases = parse();
    let run = |threads: usize| -> Vec<String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            cases
                .iter()
                .map(|c| {
                    let spec = c.spec.as_ref().unwrap();
                    let net = Fake {
                        channels: spec.channels(),
                        samples: spec.in_samples,
                        classes: c.classes,
                        parallel: true,
                    };
                    let out = annotate(
                        traces(c),
                        &c.ids,
                        &[],
                        spec,
                        c.params.as_ref().unwrap(),
                        &net,
                    );
                    format!("{out:?}")
                })
                .collect()
        })
    };
    assert_eq!(run(1), run(5));
}
