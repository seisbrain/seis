//! ``Stream.merge`` over random segments: gaps, overlaps, misaligned and
//! masked traces, several ids, every method and fill, in two dtypes.

#![no_main]

mod common;

use aseis_waveform::merge::{Fill, MergeSpec, MergeTrace, Sample, merge};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

struct Seg<T> {
    data: Vec<T>,
    mask: Option<Vec<bool>>,
    masked: bool,
    start: i64,
    group: usize,
}

fn run<T: Sample>(b: &mut Bytes, segs: &[Seg<T>], rate: f64, fill_value: T) {
    let traces: Vec<MergeTrace<'_, T>> = segs
        .iter()
        .map(|s| MergeTrace {
            data: &s.data,
            mask: s.mask.as_deref(),
            masked_container: s.masked,
            start: s.start,
            sampling_rate: rate,
            group: s.group,
        })
        .collect();
    let fill = match b.below(4) {
        0 => Fill::Masked,
        1 => Fill::Latest,
        2 => Fill::Interpolate,
        _ => Fill::Value(fill_value),
    };
    let spec = MergeSpec {
        method: b.below(5) as i64 - 2,
        fill,
        interpolation_samples: b.below(12) as i64 - 3,
        misalignment_threshold: b.f64(-0.1, 0.6),
    };
    if let Ok(out) = merge(&traces, &spec) {
        for m in &out {
            assert!(m.source < segs.len());
            if let Some(mask) = &m.mask {
                assert_eq!(mask.len(), m.data.len());
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let rate = [1.0, 100.0, 0.3, 1000.0][b.below(4)];
    let n = b.below(8);
    let mut segs = Vec::with_capacity(n);
    for _ in 0..n {
        let len = b.below(30);
        let data = b.floats(len, -1e3, 1e3);
        let mask = b.bool().then(|| b.bools(len));
        segs.push(Seg {
            masked: mask.is_some() || b.bool(),
            mask,
            data,
            start: (b.below(60) as i64 - 10) * 1_000_000_000 / 1000 * 1000
                + (b.below(200) as i64 - 100) * 10_000_000,
            group: b.below(3),
        });
    }
    if b.bool() {
        run(&mut b, &segs, rate, 7.0);
    } else {
        let ints: Vec<Seg<i32>> = segs
            .into_iter()
            .map(|s| Seg {
                data: s.data.iter().map(|&v| if v.is_finite() { v as i32 } else { 0 }).collect(),
                mask: s.mask,
                masked: s.masked,
                start: s.start,
                group: s.group,
            })
            .collect();
        run(&mut b, &ints, rate, 7);
    }
});
