//! Arbitrary bytes as a StationXML document: an error or a document,
//! the same read sequentially and in parallel, never a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;

mod common;

fuzz_target!(|data: &[u8]| common::exercise(data));
