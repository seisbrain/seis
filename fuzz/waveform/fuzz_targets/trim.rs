//! ``Trace.trim`` plans for any start times, rates, bounds and options.

#![no_main]

mod common;

use aseis_waveform::trim::{Bound, Piece, Segment, TrimSpec, trim_plan};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fn bound(b: &mut Bytes) -> Option<Bound> {
    match b.below(4) {
        0 => None,
        1 => Some(Bound::At(b.i64())),
        2 => Some(Bound::At((b.below(400) as i64 - 100) * 10_000_000)),
        _ => Some(Bound::Offset(b.f64(-100.0, 100.0))),
    }
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let seg = Segment {
        start: if b.bool() { b.i64() } else { (b.below(200) as i64 - 100) * 10_000_000 },
        npts: b.below(2000),
        sampling_rate: b.f64(0.0, 1000.0),
    };
    let spec = TrimSpec {
        start: bound(&mut b),
        end: bound(&mut b),
        pad: b.bool(),
        nearest_sample: b.bool(),
    };
    if let Ok(plan) = trim_plan(&seg, b.bool(), &spec) {
        for p in &plan.pieces {
            if let Piece::Src(r) = p {
                assert!(r.start <= r.end && r.end <= seg.npts);
            }
        }
    }
});
