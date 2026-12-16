//! Hierarchical clustering of random condensed distances (NaN, infinities
//! and negatives refused): `n - 1` merges of existing clusters, smaller id
//! first, counts that add up and distances in increasing order, which
//! `check` accepts.

#![no_main]

mod common;

use aseis_xcorr::linkage::{Method, check, linkage};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(40);
    let pairs = n * n.saturating_sub(1) / 2;
    let len = if b.below(16) == 0 {
        b.below(pairs + 2)
    } else {
        pairs
    };
    let d = b.floats(len, 0.0, 2.0);
    let method = Method::from_name(Method::NAMES[b.below(4)]).unwrap();
    let Ok(z) = linkage(&d, n, method) else {
        return;
    };
    assert_eq!(z.len(), n.saturating_sub(1));
    check(&z, n).unwrap();
    let mut size = vec![1usize; n];
    let mut used = vec![false; n];
    for (k, m) in z.iter().enumerate() {
        assert!(m.a < m.b && m.b < n + k && !used[m.a] && !used[m.b]);
        used[m.a] = true;
        used[m.b] = true;
        assert_eq!(m.count, size[m.a] + size[m.b]);
        size.push(m.count);
        used.push(false);
        // (Distances near f64::MAX may average to infinity, as in SciPy.)
        assert!(m.distance >= 0.0);
    }
    for w in z.windows(2) {
        assert!(w[0].distance <= w[1].distance);
    }
});
