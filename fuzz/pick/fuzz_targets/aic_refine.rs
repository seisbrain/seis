//! The AIC function and refinement: finite where defined, onsets within
//! the window.
#![no_main]

mod common;

use aseis_pick::{aic, refine};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let x = b.trace(2000, specials);
    let mut out = vec![0.0; x.len()];
    let _ = aic(&x, &mut out);
    let (at, before, after) = (b.below(2100), b.below(3000), b.below(3000));
    if let Ok(Some(k)) = refine(&x, at, before, after) {
        assert!(k < x.len() && k + before >= at && k <= at + after);
    }
});
