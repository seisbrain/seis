//! Arbitrary bytes as a StationXML document: an error or a document, never
//! a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;

mod common;

fuzz_target!(|data: &[u8]| common::exercise(data));
