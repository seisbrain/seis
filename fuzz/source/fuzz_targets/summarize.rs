//! Group summaries of fuzzed values: an error or one summary per group.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;
use seis_source::stats::summarize_groups;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(30);
    let col = |b: &mut Bytes| Array1::from_iter((0..n).map(|_| b.f64(-10.0, 10.0)));
    let (v, lo, hi) = (col(&mut b), col(&mut b), col(&mut b));
    let mut offsets = vec![0i64];
    while (*offsets.last().unwrap() as usize) < n && offsets.len() < 8 {
        let next = offsets.last().unwrap() + b.below(n + 2) as i64 - 1;
        offsets.push(next);
    }
    let offsets = Array1::from(offsets);
    let k = b.bool().then(|| b.f64(-1.0, 5.0));
    if let Ok((sums, flags, weights)) =
        summarize_groups(v.view(), lo.view(), hi.view(), offsets.view(), b.bool(), k)
    {
        assert_eq!(sums.len() + 1, offsets.len());
        assert_eq!(flags.len(), n);
        assert_eq!(weights.len(), n);
        // Each count is of the values with a weight.
        for (g, s) in sums.iter().enumerate() {
            let (a, z) = (offsets[g] as usize, offsets[g + 1] as usize);
            assert_eq!(
                s.n as usize,
                weights[a..z].iter().filter(|&&w| w > 0.0).count()
            );
        }
    }
});
