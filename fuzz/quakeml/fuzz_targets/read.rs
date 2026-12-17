//! Arbitrary bytes as a QuakeML document: an error or a store, the same
//! read sequentially and in parallel, never a panic; what reads writes and
//! reads back.
#![no_main]

use libfuzzer_sys::fuzz_target;

mod common;

fuzz_target!(|data: &[u8]| common::exercise(data));
