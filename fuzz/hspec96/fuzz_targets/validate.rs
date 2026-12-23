//! The checks of models and parameters on arbitrary values: a result,
//! never a panic; a model that passes has positive velocities and tops
//! that increase.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let mut model = b.model();
    if b.bool() {
        model.top.reverse();
    }
    if b.bool() {
        model.qs.pop();
    }
    if model.validate().is_ok() {
        assert!(model.top.windows(2).all(|w| w[0] < w[1]));
        assert!(
            model
                .vs
                .iter()
                .zip(&model.vp)
                .all(|(s, p)| 0.0 < *s && s < p)
        );
    }
    let _ = b.params().validate();
});
