//! Models from random nodes or layers: an error or a model, never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let _ = b.model();
});
